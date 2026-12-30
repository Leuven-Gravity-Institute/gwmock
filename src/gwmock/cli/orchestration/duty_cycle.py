"""The duty cycle of a run: its state vectors, its segment files, and which injections were observed."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

from gwmock.cli.duty_cycle import LIGOLW_MAX_GPS, DutyCycle
from gwmock.cli.orchestration.base import OrchestrationBase, _NoiseTemplateProxy
from gwmock.cli.utils.config import OrchestrationConfig
from gwmock.noise.adapter import frame_channel_name
from gwmock.simulator.seeds import derive_seed
from gwmock.utils.errors import DeterministicRefusalError
from gwmock.utils.template import expand_template_variables


class DutyCycleOutput(OrchestrationBase):
    """Builds the run's duty cycle and writes what records it."""

    _active_duty_cycle_output_directory: Path
    _active_duty_cycle_output: Any

    def _duty_cycle_detectors(self) -> list[str]:
        """The interferometers a duty cycle covers: the noise's, or else the signal's."""
        return self.duty_cycle_detectors_of(self.orchestration_config, self.noise_arguments, self.detectors)

    @staticmethod
    def duty_cycle_detectors_of(
        orchestration_config: OrchestrationConfig, noise_arguments: dict[str, Any], detectors: Sequence[str]
    ) -> list[str]:
        """The interferometers a duty cycle covers, from resolved noise arguments and signal detectors.

        The noise's when the configuration has a noise section, or else the signal's. The load-time
        stream checks use it too, so they cannot drift from the run.
        """
        if orchestration_config.noise is not None:
            return list(noise_arguments.get("detectors", []))
        return list(detectors)

    def _build_duty_cycle(self) -> DutyCycle | None:
        """The run's duty cycle, over the whole span, or ``None`` when none is configured.

        Raises:
            DeterministicRefusalError: If there is neither a duty-cycle seed nor a noise seed to derive
                one from, since an unseeded draw would differ when a run is resumed; or if gwmock-noise
                refuses the model for this network, or a frame does not hold a whole number of
                state-vector samples.
        """
        config = self.orchestration_config.duty_cycle
        if config is None:
            return None
        seed = config.seed
        if seed is None:
            noise_seed = self.noise_arguments.get("seed")
            if noise_seed is None:
                raise DeterministicRefusalError(
                    "orchestration.duty-cycle needs a seed, or a noise seed to derive one from: a duty cycle "
                    "drawn without one would differ when the run is resumed."
                )
            seed = derive_seed(int(noise_seed), "duty-cycle")
        layout = self.segment_layout
        duty_cycle = DutyCycle(
            model=config.to_model(),
            detectors=tuple(self._duty_cycle_detectors()),
            start=float(layout.start_time),
            span=float(layout.span),
            seed=int(seed),
            sampling_frequency=float(config.sampling_frequency),
            mask_strain=bool(config.mask_strain),
        )
        if duty_cycle.start + duty_cycle.span > LIGOLW_MAX_GPS:
            raise DeterministicRefusalError(
                f"orchestration.duty-cycle: the run ends at GPS {duty_cycle.start + duty_cycle.span}, after "
                f"{LIGOLW_MAX_GPS}, the last time the LIGO_LW segment file's 32-bit columns can hold."
            )
        if self.signal_adapter is not None:
            uncovered = sorted(set(self.detectors) - set(duty_cycle.detectors))
            if uncovered:
                raise DeterministicRefusalError(
                    "orchestration.duty-cycle covers the noise's interferometers, "
                    f"{', '.join(duty_cycle.detectors)}, but the signal is also written for "
                    f"{', '.join(uncovered)}: their observing time would be unknown and their strain unmasked."
                )
        # What depends on the network or the frame -- whether a rotating schedule fits the network,
        # whether the correlated share is reachable, whether a frame holds whole state-vector
        # samples -- is checked here, before any batch writes, and refused rather than retried: the
        # same configuration fails the same way every time.
        try:
            duty_cycle.n_samples(float(self.duration.value))
            _ = duty_cycle.realization
        except ValueError as error:
            raise DeterministicRefusalError(f"orchestration.duty-cycle: {error}") from error
        return duty_cycle

    def _stale_segment_files(self) -> list[str]:
        """The segment files missing from the duty-cycle directory, or whose contents differ from this run's."""
        assert self.duty_cycle is not None  # noqa: S101 -- only called when a duty cycle is configured
        directory = self._active_duty_cycle_output_directory
        return [
            name
            for name, text in self.duty_cycle.segment_file_contents().items()
            if not (directory / name).is_file() or (directory / name).read_text(encoding="utf-8") != text
        ]

    def _check_duty_cycle_outputs(self) -> None:
        """Refuse the batch before it writes if its duty-cycle outputs cannot be written.

        Raises:
            DeterministicRefusalError: If the output format, arguments or templates are invalid.
            FileExistsError: Without overwrite, if a state-vector file of this batch already exists or a
                segment file on disk differs from the one this run would write -- the same rule the
                noise files follow.
        """
        self._duty_cycle_output_format()
        self.duty_cycle_channels()
        paths = self.duty_cycle_output_paths()
        directory = self._active_duty_cycle_output_directory
        self.before_writing([*paths.values(), *(directory / name for name in self._stale_segment_files())])
        if self._active_overwrite:
            return
        existing = [str(path) for path in paths.values() if path.exists()]
        existing += [str(directory / name) for name in self._stale_segment_files() if (directory / name).exists()]
        if existing:
            raise FileExistsError(
                f"Duty-cycle output(s) already exist: {', '.join(existing)}. Use overwrite=True to overwrite them."
            )

    def _write_duty_cycle_segments(self) -> list[Path]:
        """Write the run's segment files where missing or stale; return them for the batch to record.

        The first batch records them, and so does any batch that writes them -- a resumed run that
        finds them missing, say. A file already holding this run's realization is left as it is.
        """
        assert self.duty_cycle is not None  # noqa: S101 -- only called when a duty cycle is configured
        directory = self._active_duty_cycle_output_directory
        contents = self.duty_cycle.segment_file_contents()
        stale = self._stale_segment_files()
        if stale:
            directory.mkdir(parents=True, exist_ok=True)
            for name in stale:
                (directory / name).write_text(contents[name], encoding="utf-8")
        if stale or int(self.counter) == 0:
            return [directory / name for name in contents]
        return []

    def _duty_cycle_output(self) -> Any:
        """The duty-cycle output settings of the current batch, or of the configuration before one is set."""
        if self._active_duty_cycle_output is not None:
            return self._active_duty_cycle_output
        config = self.orchestration_config.duty_cycle
        assert config is not None  # noqa: S101 -- only called when a duty cycle is configured
        return config.output

    def duty_cycle_channels(self) -> dict[str, str]:
        """The state-vector channel of each interferometer."""
        config = self.orchestration_config.duty_cycle
        if config is None or self.duty_cycle is None:
            return {}
        detectors = list(self.duty_cycle.detectors)
        arguments = dict(
            expand_template_variables(
                dict(self._duty_cycle_output().arguments or {}), _NoiseTemplateProxy(self, detectors)
            )
        )
        channel = arguments.pop("channel", "STATE_VECTOR")
        if arguments:
            raise DeterministicRefusalError(
                f"Duty-cycle output arguments only support channel. Unsupported keys: {', '.join(sorted(arguments))}."
            )
        if isinstance(channel, list):
            if len(channel) != len(detectors):
                raise DeterministicRefusalError(
                    f"Duty-cycle channel list expanded to {len(channel)} entries "
                    f"but there are {len(detectors)} duty-cycle detectors."
                )
            names = [str(name) for name in channel]
        else:
            names = [str(channel)] * len(detectors)
        return {detector: frame_channel_name(detector, name) for detector, name in zip(detectors, names, strict=True)}

    def duty_cycle_output_paths(self) -> dict[str, Path]:
        """The state-vector file of each interferometer for the current batch."""
        config = self.orchestration_config.duty_cycle
        if config is None or self.duty_cycle is None:
            return {}
        detectors = list(self.duty_cycle.detectors)
        paths = self._expand_per_detector_paths(
            self._duty_cycle_output().file_name, detectors, self._active_duty_cycle_output_directory, "Duty-cycle"
        )
        return dict(zip(detectors, paths, strict=True))

    def _write_duty_cycle_batch(self) -> dict[str, Path]:
        """Write the state vector of every interferometer over the current batch's segment."""
        assert self.duty_cycle is not None  # noqa: S101 -- only called when a duty cycle is configured
        paths = self.duty_cycle_output_paths()
        self.duty_cycle.write_frame(
            paths,
            self.duty_cycle_channels(),
            float(self.start_time.value),
            float(self.duration.value),
            self._duty_cycle_output_format(),
        )
        return paths

    def _duty_cycle_output_format(self) -> Literal["gwf", "hdf5"]:
        """The state-vector files' format, from the extension of every ``file_name`` template.

        Raises:
            DeterministicRefusalError: If the templates do not all end with ``.gwf``, or all with
                ``.hdf5``/``.h5``.
        """
        file_name = self._duty_cycle_output().file_name
        names = file_name if isinstance(file_name, list) else [file_name]
        suffixes = {"hdf5" if (s := Path(name).suffix.lower().lstrip(".")) == "h5" else s for name in names}
        if len(suffixes) != 1 or not suffixes <= {"gwf", "hdf5"}:
            raise DeterministicRefusalError(
                "Duty-cycle output templates must all end with .gwf, or all with .hdf5/.h5."
            )
        return cast(Literal["gwf", "hdf5"], suffixes.pop())

    def _flag_observing_injections(self, injections: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each injected signal with whether each interferometer observed at its merger time."""
        if self.duty_cycle is None:
            return injections
        flagged = []
        for row in injections:
            time = (row.get("parameters") or {}).get("coa_time")
            if time is None:
                flagged.append(row)
                continue
            observing = {
                detector: self.duty_cycle.observing(detector, float(time)) for detector in self.duty_cycle.detectors
            }
            flagged.append({**row, "observing": observing})
        return flagged

    def _flag_observing_glitches(self, glitches: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """Each injected glitch with whether its interferometer observed at its peak."""
        if self.duty_cycle is None:
            return glitches
        return [
            {**row, "observing": self.duty_cycle.observing(str(row["detector"]), float(row["gps_peak_time"]))}
            for row in glitches
        ]
