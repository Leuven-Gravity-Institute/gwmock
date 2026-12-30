"""The noise of a batch: the stream it is taken from and the files it is written to."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from gwmock_data import TimeSeries as ChannelSeries
from gwmock_noise import SimulationResult
from gwmock_signal import DetectorStrainStack

from gwmock.cli.orchestration.base import OrchestrationBase
from gwmock.cli.utils.config import NoiseAdapterConfig
from gwmock.noise import NoiseAdapter
from gwmock.strain_schema import declare_strain_schema
from gwmock.utils.errors import DeterministicRefusalError, wraps_transient_failure


class NoiseGeneration(OrchestrationBase):
    """Takes the noise of each batch from one stream, and writes it with the signal added."""

    _active_noise_output_directory: Path
    _active_noise_output_arguments: dict[str, Any]
    _active_noise_file_name: str | list[str] | None
    _noise_stream: Iterator[dict[str, Any]] | None
    _noise_stream_position: int
    _pending_noise_chunk: dict[str, Any] | None
    _batch_glitches: list[dict[str, Any]]

    def _run_noise_batch(self) -> SimulationResult:
        # Source the file_name from the active per-batch context so that reproduction from
        # metadata (where each batch carries its own already-expanded literal file_name) writes
        # to the correct per-batch path instead of reusing the first batch's filenames. Falls
        # back to the instantiation-time config when no batch context has been set.
        file_name = (
            self._active_noise_file_name
            if self._active_noise_file_name is not None
            else cast(NoiseAdapterConfig, self.orchestration_config.noise).output.file_name
        )
        output_format = self._infer_noise_output_format(file_name)
        output_paths = self._expand_noise_output_paths(file_name)
        output_arguments = dict(self._active_noise_output_arguments)
        if "channel_prefix" in output_arguments:
            raise DeterministicRefusalError(
                "Noise output argument 'channel_prefix' is no longer supported. "
                "Rename it to 'channel' (e.g. channel: MOCK_NOISE)."
            )
        channel_raw = output_arguments.pop("channel", "MOCK_NOISE")
        gps_start = float(output_arguments.pop("gps_start", float(self.start_time.value)))
        if output_arguments:
            unsupported = ", ".join(sorted(output_arguments))
            raise DeterministicRefusalError(
                "Noise orchestration output arguments only support channel and gps_start. "
                f"Unsupported keys: {unsupported}."
            )

        noise_detectors = list(self.noise_arguments["detectors"])
        if isinstance(channel_raw, list):
            if len(channel_raw) != len(noise_detectors):
                raise DeterministicRefusalError(
                    f"Noise channel list expanded to {len(channel_raw)} entries "
                    f"but there are {len(noise_detectors)} noise detectors."
                )
            channels_dict: dict[str, str] | None = dict(
                zip(noise_detectors, [str(c) for c in channel_raw], strict=True)
            )
            first = str(channel_raw[0])
            channel_str = first.split(":", 1)[1] if ":" in first else first
        elif (
            len(noise_detectors) == 1
            and ":" in str(channel_raw)
            and noise_detectors[0] in str(channel_raw).partition(":")[0]
        ):
            # `{{ detectors }}:STRAIN` over a one-element detector list expands to a string rather
            # than a one-element list, and the string already carries a prefix, the detector's name
            # or one built from it such as `ET1_SITE:STRAIN`. Adding another would name the channel
            # `ET1:ET1:STRAIN`, unlike the signal file of the same run.
            channels_dict = {noise_detectors[0]: str(channel_raw)}
            channel_str = str(channel_raw).split(":", 1)[1]
        else:
            channel_str = str(channel_raw)
            channels_dict = None

        if not self._active_overwrite:
            existing = [path for path in dict.fromkeys(output_paths) if path.exists()]
            if existing:
                raise FileExistsError(
                    f"Noise adapter output(s) already exist: {', '.join(str(path) for path in existing)}. "
                    "Use overwrite=True to overwrite them."
                )
        self.before_writing(output_paths)

        # The batch's epoch reaches the injector before the chunk is drawn, so each glitch is
        # recorded against the GPS time of the frame it lands in rather than a time the injector
        # accumulated for itself. It has to be after `_ensure_noise_stream` has realigned the
        # stream -- a resumed run replays the chunks before this one, and each replay advances the
        # injector's epoch -- which is why `_next_noise_chunk` takes it rather than this function
        # setting it here.
        chunk = self._next_noise_chunk(gps_start=gps_start)
        output_paths_by_detector: dict[str, Path] = {}

        sample_rate = float(self.sampling_frequency.value)
        for i, detector in enumerate(noise_detectors):
            output_path = output_paths[i] if len(output_paths) > 1 else output_paths[0]
            output_path.parent.mkdir(parents=True, exist_ok=True)
            values = chunk[detector]
            if self.duty_cycle is not None and self.duty_cycle.mask_strain:
                values = self.duty_cycle.mask(detector, values, gps_start + np.arange(len(values)) / sample_rate)
            if output_format in {"gwf", "hdf5"}:
                channel_id = channels_dict[detector] if channels_dict is not None else f"{detector}:{channel_str}"
                channel_series = ChannelSeries(np.asarray(values, dtype=float), t0=gps_start, sample_rate=sample_rate)
                DetectorStrainStack.from_mapping([channel_id], {channel_id: channel_series}).write(
                    output_path, format=output_format
                )
            else:
                np.save(output_path, values)
            # Every strain artifact a run writes declares the contract it meets, whichever of the three
            # writers above produced it; the call is a no-op for the formats with no attribute space.
            declare_strain_schema(output_path)
            output_paths_by_detector[detector] = output_path

        self.noise_stream_committed_count = max(
            int(self.noise_stream_committed_count), int(self._noise_stream_position)
        )
        config = cast(NoiseAdapter, self.noise_adapter).build_config(
            detectors=noise_detectors,
            duration=float(self.duration.value),
            sampling_frequency=float(self.sampling_frequency.value),
            output_directory=self._active_noise_output_directory,
            output_prefix="",
            output_format=output_format,
            gps_start=gps_start,
            channel=channel_str,
            channels=channels_dict,
            seed=self._noise_stream_seed(),
            psd_file=self.noise_arguments.get("psd_file"),
            psd_schedule=self.noise_arguments.get("psd_schedule"),
            psd_files=self.noise_arguments.get("psd_files"),
            csd_files=self.noise_arguments.get("csd_files"),
            low_frequency_cutoff=self.noise_arguments.get("low_frequency_cutoff", 2.0),
            high_frequency_cutoff=self.noise_arguments.get("high_frequency_cutoff"),
            fill_below_cutoff=self.noise_arguments.get("fill_below_cutoff", False),
            spectral_lines=self.noise_arguments.get("spectral_lines"),
            glitches=self.noise_arguments.get("glitches"),
        )
        return SimulationResult(output_paths=output_paths_by_detector, config=config)

    def _infer_noise_output_format(self, file_name_template: str | list[str]) -> Literal["npy", "gwf", "hdf5"]:
        """Return the noise output format named by the file_name template's extension.

        `.h5` folds into `hdf5` here as it does on the signal side, so the two halves of one run answer
        the same question the same way: a template is not a different format for being spelled with the
        shorter extension.

        Args:
            file_name_template: The configured noise file_name, one template or one per detector.

        Returns:
            The format the extension names.

        Raises:
            ValueError: If the template list is empty, names an unsupported extension, or -- given one
                template per detector -- does not name a single format for all of them.
        """
        names = list(file_name_template) if isinstance(file_name_template, list) else [file_name_template]
        if not names:
            raise DeterministicRefusalError("Noise file_name list must contain at least one entry.")
        suffixes = {"hdf5" if (s := Path(name).suffix.lower().lstrip(".")) == "h5" else s for name in names}
        if not suffixes <= {"npy", "gwf", "hdf5"}:
            raise DeterministicRefusalError("Noise output templates must end with .npy, .gwf, .hdf5, or .h5.")
        if len(suffixes) != 1:
            raise DeterministicRefusalError(
                "All noise file_name entries must use the same format (.npy, .gwf, or .hdf5/.h5)."
            )
        return cast(Literal["npy", "gwf", "hdf5"], suffixes.pop())

    def _expand_noise_output_paths(self, file_name_template: str | list[str]) -> list[Path]:
        """Expand the noise file_name template to one output path per detector."""
        return self._expand_per_detector_paths(
            file_name_template, list(self.noise_arguments["detectors"]), self._active_noise_output_directory, "Noise"
        )

    def _next_noise_chunk(self, gps_start: float | None = None) -> dict[str, Any]:
        """Return the chunk for the current batch, reusing it across retries.

        Args:
            gps_start: GPS time of the chunk's first sample, handed to the glitch injector so
                its truth catalogue is timed against the frame this batch writes. Passed here
                rather than set by the caller because the stream may first be realigned to this
                batch by replaying earlier chunks, each of which advances the injector's own
                epoch. Omitted by callers that only need the samples.

        Returns:
            The chunk, one array per detector.
        """
        if self._pending_noise_chunk is not None:
            # Already drawn for this batch, so its rows are already recorded and its epoch was
            # applied when it was drawn.
            return self._pending_noise_chunk

        self._ensure_noise_stream()
        if self._noise_stream is None:
            raise RuntimeError("Noise stream was not initialized.")
        if gps_start is not None and self.noise_adapter is not None:
            self.noise_adapter.set_segment_gps_start(gps_start)
        try:
            self._pending_noise_chunk = next(self._noise_stream)
        except StopIteration as error:
            raise DeterministicRefusalError(
                "Noise stream ended before all orchestration batches were generated."
            ) from error
        self._noise_stream_position += 1
        self._batch_glitches = [] if self.noise_adapter is None else self.noise_adapter.segment_glitch_events()
        return self._pending_noise_chunk

    def _ensure_noise_stream(self) -> None:
        """Open or realign the shared upstream noise stream to the current batch index."""
        target_position = max(int(self.counter), int(self.noise_stream_committed_count))
        if self._noise_stream is not None and self._noise_stream_position == target_position:
            return

        if int(self.counter) > 0 and self._root_seed() is None:
            raise DeterministicRefusalError(
                "Cannot resume an unseeded noise stream from a non-zero batch index; "
                "the upstream stream is non-deterministic without a seed."
            )
        self._pending_noise_chunk = None

        try:
            self._noise_stream = self._open_noise_stream()
        except DeterministicRefusalError:
            raise
        except (ValueError, TypeError) as exc:
            # Opening the stream validates the noise configuration -- the PSDs, the CSD pairs, the
            # spectral lines and glitch models -- and resolves it into a generator. A ValueError or
            # TypeError there is the configuration's, and a retry of the batch would meet it again
            # -- unless it was raised from an I/O failure, such as a glitch population download a
            # library reported as a ValueError, which stays retryable.
            if wraps_transient_failure(exc):
                raise
            raise DeterministicRefusalError(f"{type(exc).__name__}: {exc}") from exc
        self._noise_stream_position = 0
        for _ in range(target_position):
            try:
                next(self._noise_stream)
            except StopIteration as error:
                raise DeterministicRefusalError(
                    "Noise stream ended before the saved orchestration state could be restored."
                ) from error
            self._noise_stream_position += 1

    def _open_noise_stream(self) -> Iterator[dict[str, Any]]:
        """Open the noise adapter's stream for this run's noise arguments."""
        # A noise backend counts a chunk's samples as round(duration * sampling_frequency), while the segment holds
        # `segment_sample_count` (truncated). For a duration that is not a whole number of samples (16.9 s at 64 Hz)
        # the two differ by one, so the stream is asked for the segment's own count of samples instead; any
        # duration that is a whole number of samples is passed through unchanged.
        duration = float(self.duration.value)
        sampling_frequency = float(self.sampling_frequency.value)
        if duration * sampling_frequency != self.segment_sample_count:
            duration = self.segment_sample_count / sampling_frequency
        return cast(NoiseAdapter, self.noise_adapter).open_stream(
            chunk_duration=duration,
            # The stream advances through the gaps as well, drawing their samples and discarding
            # them, so the PSD schedule's time axis stays locked to GPS and the noise after a gap
            # continues a detector that never stopped. See `TimeSeriesMixin.segment_gap`, which
            # states the choice and what the alternative would have cost.
            gap_duration=float(self.segment_gap.value),
            # The gaps are placed on the GPS layout, so they need the segment's own duration.
            segment_duration=float(self.duration.value),
            sampling_frequency=sampling_frequency,
            detectors=list(self.noise_arguments["detectors"]),
            seed=self._noise_stream_seed(),
            psd_file=self.noise_arguments.get("psd_file"),
            psd_schedule=self.noise_arguments.get("psd_schedule"),
            psd_files=self.noise_arguments.get("psd_files"),
            csd_files=self.noise_arguments.get("csd_files"),
            low_frequency_cutoff=self.noise_arguments.get("low_frequency_cutoff", 2.0),
            high_frequency_cutoff=self.noise_arguments.get("high_frequency_cutoff"),
            fill_below_cutoff=self.noise_arguments.get("fill_below_cutoff", False),
            spectral_lines=self.noise_arguments.get("spectral_lines"),
            glitches=self.noise_arguments.get("glitches"),
        )
