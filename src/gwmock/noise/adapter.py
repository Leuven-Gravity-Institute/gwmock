"""Adapter from gwmock orchestration to public ``gwmock_noise`` APIs."""

from __future__ import annotations

import math
import os
from collections.abc import Callable, Iterator, Mapping, Sequence
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal, TypeGuard
from urllib.parse import urlparse

import numpy as np
from gwmock_noise import (
    AddLines,
    BaseNoiseSimulator,
    ColoredNoiseSimulator,
    CorrelatedNoiseSimulator,
    DefaultNoiseSimulator,
    FrameWriter,
    InjectGlitches,
    NoiseComponentConfig,
    NoiseConfig,
    NoiseSimulator,
    OutputConfig,
    SimulationResult,
    SpectralLineSimulator,
)
from gwmock_noise import (
    open_stream as upstream_open_stream,
)
from gwmock_noise.gaussian import normalize_spectral_lines
from gwmock_noise.glitches import normalize_glitch_models
from gwmock_noise.output.frame import compose_frame_name, format_time_token

from gwmock.strain_schema import declare_strain_schema
from gwmock.utils.download import download_file
from gwmock.utils.errors import DeterministicRefusalError

_SUPPORTED_OUTPUT_FORMATS = {"npy", "gwf", "hdf5"}
_DETECTOR_PAIR_SIZE = 2


def frame_channel_name(detector: str, channel: str) -> str:
    """Return detector channel name used by gwmock-noise frame outputs.

    Args:
        detector: The detector name.
        channel: The channel name suffix.

    Returns:
        The detector channel name. A *channel* that already names *detector* as its prefix is
        returned unchanged, so a full channel name is never prefixed twice.
    """
    if channel.startswith(f"{detector}:"):
        return channel
    return f"{detector}:{channel}"


def _frame_artifact_name(
    *,
    detector: str,
    channel: str,
    prefix: str,
    gps_start: float,
    duration: float,
) -> str:
    """Return the GWF filename gwmock-noise's ``FrameWriter`` writes for one detector's chunk.

    Delegates rather than composing the name here. This used to hold its own copy of the rule, and the
    copy drifted twice at once: gwmock-noise now drops the channel's ``IFO:`` prefix from the name,
    because a colon made every frame unwritable on Windows, and it refuses a fractional second rather
    than encoding it as ``100p5``, because two epochs that round alike composed one name and the second
    run overwrote the first. Neither change reached this function, so it promised ``H-H1:MOCK_NOISE_...``
    for a file the backend wrote as ``H-H1_MOCK_NOISE_...`` -- a path that never existed.

    The point of the function is to say what the backend will write, so the backend's own composer is
    the only thing that can answer it.

    Args:
        detector: The detector name.
        channel: The full channel name (e.g. ``H1:MOCK_NOISE``).
        prefix: The prefix.
        gps_start: The GPS start time, which must be a whole second.
        duration: The duration, which must be a whole second.

    Returns:
        The GWF filename.

    Raises:
        ValueError: If the epoch or the duration is not a whole number of seconds.
    """
    return compose_frame_name(
        detector=detector,
        channel=channel,
        gps_start=gps_start,
        duration=duration,
        prefix=prefix,
    )


def _hdf5_artifact_name(*, detector: str, prefix: str, gps_start: float, duration: float) -> str:
    """Return the HDF5 filename gwmock-noise writes for one detector's chunk.

    Named for the detector rather than the channel -- ``H-H1_1000000000-4.hdf5`` -- because the dataset
    inside carries the channel, so one detector writes one file. That is gwmock-noise's rule, not a
    choice made here, and `expected_output_paths` has to agree with it or it would promise a path the
    backend does not write.

    The epoch and duration tokens come from gwmock-noise's own ``format_time_token`` for the same reason
    ``_frame_artifact_name`` above delegates: a second expression for one name drifts from the first, and
    the copy this module used to keep had already drifted. Upstream refuses a fractional second there,
    because encoding it to six decimals gave two epochs a microsecond apart the same token and the second
    run silently overwrote the first; calling upstream means this name cannot acquire that bug on its own.

    Only the template is written out here, because gwmock-noise composes the HDF5 name inside its
    simulator with no public function to call.

    Args:
        detector: The detector, whose first character is the site letter.
        prefix: The output prefix, or the empty string.
        gps_start: The epoch of the chunk, which must be a whole second.
        duration: The duration of the chunk, which must be a whole second.

    Returns:
        The HDF5 filename.

    Raises:
        ValueError: If the epoch or the duration is not a whole number of seconds.
    """
    name = f"{detector[0]}-{detector}_{format_time_token(gps_start)}-{format_time_token(duration)}.hdf5"
    return f"{prefix}_{name}" if prefix else name


def _coerce_path(value: str | Path | None) -> Path | None:
    """Normalize a path-like input.

    Args:
        value: The value to coerce.

    Returns:
        The coerced path.
    """
    if value is None:
        return None
    return Path(value)


def _coerce_path_mapping(values: dict[str, str | Path] | None) -> dict[str, str | Path] | None:
    """Normalize mapping values to ``Path`` objects.

    Args:
        values: The values to coerce.

    Returns:
        The coerced path mapping.
    """
    if values is None:
        return None
    return {key: Path(value) for key, value in values.items()}


def _coerce_path_schedule(values: list[tuple[float, str | Path]] | None) -> list[tuple[float, str | Path]] | None:
    """Normalize scheduled path values to ``Path`` objects.

    Args:
        values: The values to coerce.

    Returns:
        The coerced path schedule.
    """
    if values is None:
        return None
    return [(offset, Path(path)) for offset, path in values]


def _parse_csd_file_map(csd_files: dict[str, str | Path] | None) -> dict[tuple[str, str], str | Path]:
    """Convert ``DET1-DET2`` mapping keys into detector-pair tuples.

    Args:
        csd_files: The CSD files to parse.

    Returns:
        The parsed CSD file map.
    """
    if not csd_files:
        return {}

    parsed: dict[tuple[str, str], str | Path] = {}
    for pair_key, file_path in csd_files.items():
        detectors = pair_key.split("-")
        if len(detectors) != _DETECTOR_PAIR_SIZE or not all(detectors):
            raise ValueError("csd_files keys must use the 'DET1-DET2' format.")

        detector_a, detector_b = tuple(sorted(detectors))
        if detector_a == detector_b:
            raise ValueError("csd_files keys must reference two distinct detectors.")

        normalized_key = (detector_a, detector_b)
        if normalized_key in parsed:
            raise ValueError(f"Duplicate CSD file mapping for detector pair {detector_a}-{detector_b}.")
        parsed[normalized_key] = Path(file_path)
    return parsed


_REMOTE_GLITCH_FILE_KEYS = ("population_file", "psd_file")


def _is_remote_url(value: Any) -> TypeGuard[str]:
    """Return True if ``value`` is an ``http``/``https`` URL string.

    Args:
        value: The candidate file reference.

    Returns:
        Whether the value is a remote URL (named assets and local paths are not).
    """
    return isinstance(value, str) and urlparse(value).scheme in {"http", "https"}


def _glitch_population_cache_directory() -> Path:
    """Return the cache directory for downloaded glitch population/PSD files."""
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "gwmock" / "noise_glitches"


def _resolve_glitch_file_urls(glitches: list[Any] | None) -> list[Any] | None:
    """Download URL-valued glitch file references to a local cache.

    gwmock-noise glitch models (e.g. ``GengliBlipGlitch``) read ``population_file``
    and ``psd_file`` with ``Path``/``h5py``, which cannot handle URLs. Resolve any
    ``http(s)`` URL to a cached local path so remote files declared in configs work
    transparently. Named bundled assets (e.g. ``ET_10_full_cryo_psd``) and local
    paths are returned unchanged. The input list and its entries are not mutated.

    A ``population`` entry is returned unchanged too. Its ``psd_file`` is part of the population's
    digest, which the configuration may pin, so rewriting a URL to a cache path here would build a
    different population from the one the configuration was checked against. gwmock-noise reads a URL
    ``psd_file`` itself.

    Args:
        glitches: The raw glitch-model configuration entries.

    Returns:
        A copy of ``glitches`` with remote file references replaced by local paths.
    """
    if not glitches:
        return glitches

    resolved: list[Any] = []
    for entry in glitches:
        if not isinstance(entry, Mapping) or "population" in entry:
            resolved.append(entry)
            continue
        updated = dict(entry)
        for key in _REMOTE_GLITCH_FILE_KEYS:
            value = updated.get(key)
            if _is_remote_url(value):
                updated[key] = str(
                    download_file(
                        value,
                        outdir=_glitch_population_cache_directory(),
                        allow_existing=True,
                        dest_path_from_hashed_url=True,
                    )
                )
        resolved.append(updated)
    return resolved


def fetch_glitch_data(glitches: list[Any], sampling_frequency: float) -> None:
    """Download the data that glitch models take their waveforms from, so that later runs find it in the cache.

    Args:
        glitches: The raw glitch-model configuration entries.
        sampling_frequency: The run's own, since a model may refuse another.
    """
    for model in normalize_glitch_models(_resolve_glitch_file_urls(glitches) or []):
        # A model fetches its data with its first waveform, which is dropped here.
        model.generate_waveform(sampling_frequency, rng=np.random.default_rng(0))


def check_fill_below_cutoff(fill: Any, *, coloured: bool, correlated: bool) -> None:
    """Refuse ``fill_below_cutoff`` where nothing would come of it.

    Args:
        fill: The setting as given.
        coloured: Whether the noise has a PSD for all its detectors, ``psd_file`` or ``psd_schedule``.
        correlated: Whether it has ``psd_files`` or ``csd_files``, which take precedence.

    Raises:
        TypeError: If the setting is not a boolean.
        ValueError: If it is on for noise that gwmock-noise cannot fill.
    """
    if not isinstance(fill, bool):
        raise TypeError(f"fill_below_cutoff must be true or false, got {fill!r}.")
    if fill and (correlated or not coloured):
        raise ValueError(
            "fill_below_cutoff needs noise coloured with psd_file or psd_schedule; noise from psd_files or "
            "csd_files, or without a PSD, cannot be filled."
        )


def _build_components(
    *,
    psd_file: Path | None,
    psd_schedule: list[tuple[float, str | Path]] | None,
    psd_files: dict[str, str | Path] | None,
    csd_files: dict[str, str | Path] | None,
    low_frequency_cutoff: float,
    high_frequency_cutoff: float | None,
    fill_below_cutoff: bool,
    spectral_lines: list[Any] | None,
    glitches: list[Any] | None,
) -> list[NoiseComponentConfig]:
    """Translate legacy flat noise fields into the v0.3 component list."""
    check_fill_below_cutoff(
        fill_below_cutoff, coloured=bool(psd_file or psd_schedule), correlated=bool(psd_files or csd_files)
    )
    components: list[NoiseComponentConfig] = []

    if psd_files is not None or csd_files is not None:
        options: dict[str, Any] = {}
        if psd_files:
            options["psd_files"] = psd_files
        if csd_files:
            options["csd_files"] = csd_files
        options["low_frequency_cutoff"] = low_frequency_cutoff
        if high_frequency_cutoff is not None:
            options["high_frequency_cutoff"] = high_frequency_cutoff
        components.append(NoiseComponentConfig(simulator="correlated", options=options))
    elif psd_file is not None or psd_schedule is not None:
        options = {}
        if psd_file is not None:
            options["psd_file"] = psd_file
        if psd_schedule is not None:
            options["psd_schedule"] = psd_schedule
        options["low_frequency_cutoff"] = low_frequency_cutoff
        if high_frequency_cutoff is not None:
            options["high_frequency_cutoff"] = high_frequency_cutoff
        if fill_below_cutoff:
            options["fill_below_cutoff"] = True
        components.append(NoiseComponentConfig(simulator="colored", options=options))

    if spectral_lines:
        components.append(NoiseComponentConfig(simulator="spectral_lines", options={"lines": spectral_lines}))

    if glitches:
        components.append(NoiseComponentConfig(simulator="glitches", options={"models": glitches}))

    return components


class NoiseAdapter:
    """Bridge gwmock orchestration state to public ``gwmock_noise`` APIs."""

    def __init__(self, *, backend: Any) -> None:
        """Store the resolved public gwmock-noise backend.

        Args:
            backend: The backend to use.
        """
        self._backend = backend
        # Glitch models built for the active stream, retained so their resolved,
        # config-shaped state (e.g. a pinned dataset revision) can be reported
        # for replayable metadata. None until a stream with glitches is opened.
        self._glitch_models: list[Any] | None = None
        # The injector wrapping the active stream, retained so each batch can read
        # the truth catalogue of the chunk it is about to write and stamp it with
        # that chunk's GPS epoch. None until a stream with glitches is opened.
        self._glitch_injector: Any = None
        # Memoized resolved_config() payload for the active stream, so per-batch
        # metadata writes across one open_stream() reuse a single resolution
        # (and one pinned revision) instead of re-resolving every batch. Reset
        # whenever the stream is (re)configured.
        self._resolved_config_cache: dict[str, Any] | None = None
        # Whether the active stream draws a gap before each chunk after the first, and the epoch
        # :meth:`set_segment_gps_start` named for the next chunk of such a stream. The epoch is held
        # here until the gap is drawn: applied at once, the gap draw would run through the injector
        # after it and move it on by the gap, so the chunk's glitches would be timed a gap late.
        self._stream_is_gapped = False
        self._next_chunk_gps_start: float | None = None

    @classmethod
    def from_backend(cls, backend: BaseNoiseSimulator | NoiseSimulator | Any | None = None) -> NoiseAdapter:
        """Build an adapter from a public gwmock-noise backend.

        Args:
            backend: The backend to use.

        Returns:
            A NoiseAdapter instance.
        """
        if backend is None:
            resolved_backend = DefaultNoiseSimulator()
        elif isinstance(backend, (BaseNoiseSimulator, NoiseSimulator)) or callable(getattr(backend, "run", None)):
            resolved_backend = backend
        else:
            raise TypeError("backend must satisfy BaseNoiseSimulator or NoiseSimulator.")
        return cls(backend=resolved_backend)

    @property
    def backend(self) -> Any:
        """Return the public backend used by the adapter.

        Returns:
            The public backend used by the adapter.
        """
        return self._backend

    def run(  # noqa: PLR0913
        self,
        *,
        detectors: list[str],
        duration: float,
        sampling_frequency: float,
        output_directory: str | Path,
        output_prefix: str,
        output_format: Literal["npy", "gwf", "hdf5"],
        gps_start: float,
        channel: str = "MOCK_NOISE",
        channels: dict[str, str] | None = None,
        seed: int | None = None,
        psd_file: str | Path | None = None,
        psd_schedule: list[tuple[float, str | Path]] | None = None,
        psd_files: dict[str, str | Path] | None = None,
        csd_files: dict[str, str | Path] | None = None,
        low_frequency_cutoff: float = 2.0,
        high_frequency_cutoff: float | None = None,
        fill_below_cutoff: bool = False,
        spectral_lines: list[Any] | None = None,
        glitches: list[Any] | None = None,
    ) -> SimulationResult:
        """Run one noise batch through the public gwmock-noise boundary.

        Args:
            detectors: The detectors to use.
            duration: The duration.
            sampling_frequency: The sampling frequency.
            output_directory: The output directory.
            output_prefix: The output prefix.
            output_format: The output format.
            gps_start: The GPS start time.
            channel: The channel name suffix assembled as ``{detector}:{channel}``.
            channels: Optional per-detector full channel names, e.g. ``{"H1": "H1:STRAIN_NOISE"}``.
            seed: The seed.
            psd_file: The PSD file.
            psd_schedule: The PSD schedule.
            psd_files: The PSD files.
            csd_files: The CSD files.
            low_frequency_cutoff: The low frequency cutoff.
            high_frequency_cutoff: The high frequency cutoff.
            fill_below_cutoff: Whether coloured noise is generated below its low frequency cutoff too.
            spectral_lines: The spectral lines.
            glitches: The glitches.

        Returns:
            The simulation result.
        """
        config = self.build_config(
            detectors=detectors,
            duration=duration,
            sampling_frequency=sampling_frequency,
            output_directory=output_directory,
            output_prefix=output_prefix,
            output_format=output_format,
            gps_start=gps_start,
            channel=channel,
            channels=channels,
            seed=seed,
            psd_file=psd_file,
            psd_schedule=psd_schedule,
            psd_files=psd_files,
            csd_files=csd_files,
            low_frequency_cutoff=low_frequency_cutoff,
            high_frequency_cutoff=high_frequency_cutoff,
            fill_below_cutoff=fill_below_cutoff,
            spectral_lines=spectral_lines,
            glitches=glitches,
        )
        if callable(getattr(self._backend, "run", None)):
            return self._declare_backend_outputs(self._backend.run(config))

        if not isinstance(self._backend, NoiseSimulator):
            raise TypeError("Noise backend must expose run() or satisfy the gwmock_noise NoiseSimulator protocol.")

        chunk = self._backend.generate(
            duration=duration,
            sampling_frequency=sampling_frequency,
            detectors=list(detectors),
            seed=seed,
        )
        return self.write_chunk(config=config, chunk=chunk)

    def open_stream(  # noqa: PLR0913
        self,
        *,
        chunk_duration: float,
        sampling_frequency: float,
        detectors: Sequence[str],
        gap_duration: float = 0.0,
        segment_duration: float | None = None,
        seed: int | None = None,
        psd_file: str | Path | None = None,
        psd_schedule: list[tuple[float, str | Path]] | None = None,
        psd_files: dict[str, str | Path] | None = None,
        csd_files: dict[str, str | Path] | None = None,
        low_frequency_cutoff: float = 2.0,
        high_frequency_cutoff: float | None = None,
        fill_below_cutoff: bool = False,
        spectral_lines: list[Any] | None = None,
        glitches: list[Any] | None = None,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Open one stateful upstream stream and consume it chunk-by-chunk.

        Args:
            chunk_duration: The chunk duration.
            sampling_frequency: The sampling frequency.
            detectors: The detectors to use.
            gap_duration: Seconds of GPS time between one emitted chunk and the next, which the
                run writes to no frame. Non-zero makes this stream **generate those seconds
                anyway and throw them away**, so the simulator's own sample counter -- which is
                what a ``psd_schedule`` is interpolated against, and what a glitch model's Poisson
                process is advanced by -- keeps step with GPS across the gap instead of tracking
                analysed livetime. The cost is one extra ``gap_duration`` generated per chunk
                *after the first*, since a stream abandoned after its last chunk never pays for a
                trailing gap; the alternative would silently reinterpret every ``psd_schedule``
                offset as a livetime offset as soon as a run configured a gap.

                Each gap's discarded draw is sized so the stream's sample count at the start of
                chunk ``k`` is the number of whole samples in the GPS offset
                ``k * (segment_duration + gap_duration)``, counted in exact decimal arithmetic
                (16.9 s is 169/10 s), so the lock holds however long the run. A gap or segment that is not a whole
                number of samples therefore draws a varying count, and the stream stays within one
                sample of GPS instead of drifting by the rounding error of every gap. When both are
                whole numbers of samples every gap draws ``gap_duration * sampling_frequency``.
            segment_duration: Seconds of GPS time each emitted chunk's segment spans, used only to
                place the gaps. Defaults to ``chunk_duration``; a caller that asks for a
                ``chunk_duration`` other than its segment's duration (to get a different sample
                count) passes the segment's own duration here.
            seed: The seed.
            psd_file: The PSD file.
            psd_schedule: The PSD schedule.
            psd_files: The PSD files.
            csd_files: The CSD files.
            low_frequency_cutoff: The low frequency cutoff.
            high_frequency_cutoff: The high frequency cutoff.
            fill_below_cutoff: Whether coloured noise is generated below its low frequency cutoff too.
            spectral_lines: The spectral lines.
            glitches: The glitches.

        Returns:
            An iterator over the chunks. One chunk per analysed segment: the gap's samples never
            leave this iterator.

        Raises:
            ValueError: If ``gap_duration`` is not a finite, non-negative number of seconds,
                ``segment_duration`` is not a finite, positive number of seconds, or a gapped
                stream's chunk holds more samples than one ``segment_duration + gap_duration``.
        """
        # Finiteness first: `nan < 0` is False, so a NaN passes a bare range check, opens the
        # stream, and fails only on the *second* pull -- as "cannot convert float NaN to integer"
        # from inside a sample-count rounding, well away from the argument that was wrong.
        # Infinity takes the same deferred path with an OverflowError.
        if not np.isfinite(gap_duration) or gap_duration < 0:
            raise ValueError(f"gap_duration must be a finite, non-negative number of seconds; got {gap_duration}.")
        if segment_duration is None:
            segment_duration = chunk_duration
        elif not np.isfinite(segment_duration) or segment_duration <= 0:
            raise ValueError(f"segment_duration must be a finite, positive number of seconds; got {segment_duration}.")
        if gap_duration and round(chunk_duration * sampling_frequency) > math.floor(
            (_decimal(segment_duration) + _decimal(gap_duration)) * _decimal(sampling_frequency)
        ):
            # Each chunk would overrun the next segment's start, so no gap draw could bring the
            # stream back to the GPS layout.
            raise ValueError(
                f"chunk_duration {chunk_duration} s is longer than segment_duration + gap_duration "
                f"({segment_duration} s + {gap_duration} s) at {sampling_frequency} Hz."
            )
        simulator = self._resolve_stream_backend(
            chunk_duration=chunk_duration,
            sampling_frequency=sampling_frequency,
            detectors=list(detectors),
            seed=seed,
            psd_file=psd_file,
            psd_schedule=psd_schedule,
            psd_files=psd_files,
            csd_files=csd_files,
            low_frequency_cutoff=low_frequency_cutoff,
            high_frequency_cutoff=high_frequency_cutoff,
            fill_below_cutoff=fill_below_cutoff,
            spectral_lines=spectral_lines,
            glitches=glitches,
        )
        chunk_samples = round(chunk_duration * sampling_frequency)
        # The backend draws round(duration * rate) samples, but a stateful one -- the glitch
        # injector -- moves its clock on by the duration it was asked for. For a chunk that is not
        # a whole number of samples the two differ at every chunk, so such a chunk is asked for as
        # the samples it will hold. A whole-sample chunk is passed exactly as configured.
        upstream_chunk_duration = (
            chunk_duration
            if chunk_duration * sampling_frequency == chunk_samples
            else chunk_samples / sampling_frequency
        )
        stream = upstream_open_stream(
            simulator,
            chunk_duration=upstream_chunk_duration,
            sampling_frequency=sampling_frequency,
            detectors=list(detectors),
            seed=seed,
        )
        self._stream_is_gapped = bool(gap_duration)
        self._next_chunk_gps_start = None
        if not gap_duration:
            return stream
        return _gapped_stream(
            simulator,
            stream,
            gap_duration=gap_duration,
            segment_duration=segment_duration,
            chunk_samples=chunk_samples,
            sampling_frequency=sampling_frequency,
            detectors=list(detectors),
            before_chunk=self._apply_next_chunk_gps_start,
        )

    def build_config(  # noqa: PLR0913
        self,
        *,
        detectors: Sequence[str],
        duration: float,
        sampling_frequency: float,
        output_directory: str | Path,
        output_prefix: str,
        output_format: Literal["npy", "gwf", "hdf5"],
        gps_start: float,
        channel: str = "MOCK_NOISE",
        channels: dict[str, str] | None = None,
        seed: int | None = None,
        psd_file: str | Path | None = None,
        psd_schedule: list[tuple[float, str | Path]] | None = None,
        psd_files: dict[str, str | Path] | None = None,
        csd_files: dict[str, str | Path] | None = None,
        low_frequency_cutoff: float = 2.0,
        high_frequency_cutoff: float | None = None,
        fill_below_cutoff: bool = False,
        spectral_lines: list[Any] | None = None,
        glitches: list[Any] | None = None,
    ) -> NoiseConfig:
        """Construct the public gwmock-noise config model for one output chunk.

        Args:
            detectors: The detectors to use.
            duration: The duration.
            sampling_frequency: The sampling frequency.
            output_directory: The output directory.
            output_prefix: The output prefix.
            output_format: The output format.
            gps_start: The GPS start time.
            channel: The channel name suffix assembled as ``{detector}:{channel}``.
            channels: Optional per-detector full channel names, e.g. ``{"H1": "H1:STRAIN_NOISE"}``.
            seed: The seed.
            psd_file: The PSD file.
            psd_schedule: The PSD schedule.
            psd_files: The PSD files.
            csd_files: The CSD files.
            low_frequency_cutoff: The low frequency cutoff.
            high_frequency_cutoff: The high frequency cutoff.
            fill_below_cutoff: Whether coloured noise is generated below its low frequency cutoff too.
            spectral_lines: The spectral lines.
            glitches: The glitches.

        Returns:
            The noise config.
        """
        components = _build_components(
            psd_file=_coerce_path(psd_file),
            psd_schedule=_coerce_path_schedule(psd_schedule),
            psd_files=_coerce_path_mapping(psd_files),
            csd_files=_coerce_path_mapping(csd_files),
            low_frequency_cutoff=low_frequency_cutoff,
            high_frequency_cutoff=high_frequency_cutoff,
            fill_below_cutoff=fill_below_cutoff,
            spectral_lines=spectral_lines,
            glitches=glitches,
        )
        kwargs: dict[str, Any] = {
            "detectors": list(detectors),
            "duration": duration,
            "sampling_frequency": sampling_frequency,
            "output": OutputConfig(
                directory=Path(output_directory),
                prefix=output_prefix,
                format=output_format,
                gps_start=gps_start,
                channel=channel,
                channels=channels,
            ),
            "seed": seed,
        }
        if components:
            kwargs["components"] = components
        return NoiseConfig(**kwargs)

    def expected_output_paths(self, *, config: NoiseConfig) -> list[Path]:
        """Return the artifact paths gwmock will write for one chunk.

        Args:
            config: The noise config.

        Returns:
            The expected output paths.
        """
        if config.output.format == "npy":
            return [
                config.output.directory
                / (f"{config.output.prefix}_{detector}.npy" if config.output.prefix else f"{detector}.npy")
                for detector in config.detectors
            ]
        if config.output.format == "hdf5":
            return [
                config.output.directory
                / _hdf5_artifact_name(
                    detector=detector,
                    prefix=config.output.prefix,
                    gps_start=config.output.gps_start,
                    duration=config.duration,
                )
                for detector in config.detectors
            ]
        return [
            config.output.directory
            / _frame_artifact_name(
                detector=detector,
                channel=(
                    config.output.channels[detector]
                    if config.output.channels and detector in config.output.channels
                    else frame_channel_name(detector, config.output.channel)
                ),
                prefix=config.output.prefix,
                gps_start=config.output.gps_start,
                duration=config.duration,
            )
            for detector in config.detectors
        ]

    def write_chunk(self, *, config: NoiseConfig, chunk: Mapping[str, np.ndarray]) -> SimulationResult:
        """Write one chunk returned by ``open_stream`` to gwmock-owned outputs.

        Args:
            config: The noise config.
            chunk: The chunk to write.

        Returns:
            The simulation result.
        """
        chunk_by_detector = self._normalize_chunk(chunk=chunk, detectors=config.detectors)
        config.output.directory.mkdir(parents=True, exist_ok=True)
        if config.output.format == "gwf":
            output_paths = FrameWriter(
                _ChunkNoiseSimulator(chunk_by_detector),
                gps_start=config.output.gps_start,
                output_dir=config.output.directory,
                channel=config.output.channel,
                channels=config.output.channels,
                prefix=config.output.prefix,
            ).write(
                duration=config.duration,
                sampling_frequency=config.sampling_frequency,
                detectors=config.detectors,
                seed=None,
            )
        elif config.output.format == "hdf5":
            output_paths = self._write_hdf5_chunk(config=config, chunk_by_detector=chunk_by_detector)
        else:
            output_paths = {}
            for detector, strain in chunk_by_detector.items():
                file_name = f"{config.output.prefix}_{detector}.npy" if config.output.prefix else f"{detector}.npy"
                output_path = config.output.directory / file_name
                np.save(output_path, strain)
                output_paths[detector] = output_path
        return SimulationResult(output_paths=output_paths, config=config)

    def _write_hdf5_chunk(self, *, config: NoiseConfig, chunk_by_detector: dict[str, np.ndarray]) -> dict[str, Path]:
        """Write one chunk as HDF5, laid out as gwmock-noise's own HDF5 writer lays it out.

        One file per detector, holding one dataset named for the resolved channel, carrying the grid as
        the ``x0``/``dx`` attributes gwpy reads. The layout is copied deliberately rather than delegated:
        this method exists because the chunk is already in hand, so there is no backend run to delegate
        to -- but a file written here and a file written by the backend are the same artifact under the
        same name, so they have to be the same shape inside as well.

        Written uncompressed, as the backend writes it. Strain is Gaussian, so its mantissa is very close
        to incompressible and there is little to buy: measured over a 134 MB segment, gzip level 4 -- the
        level gwpy's own HDF5 writer applies unless told otherwise -- made the file 4.1% smaller and took
        39x as long to write (0.07 s to 2.74 s). Raising the level to 9 changed neither number.

        Args:
            config: The noise config, providing the epoch, the grid and the naming.
            chunk_by_detector: One strain array per detector.

        Returns:
            The path written for each detector.
        """
        from gwmock_data import hdf5  # noqa: PLC0415

        output_paths: dict[str, Path] = {}
        for detector, strain in chunk_by_detector.items():
            channel = (
                config.output.channels[detector]
                if config.output.channels and detector in config.output.channels
                else frame_channel_name(detector, config.output.channel)
            )
            output_path = config.output.directory / _hdf5_artifact_name(
                detector=detector,
                prefix=config.output.prefix,
                gps_start=config.output.gps_start,
                duration=config.duration,
            )
            attrs = {
                "x0": float(config.output.gps_start),
                "dx": 1.0 / float(config.sampling_frequency),
                "xunit": "s",
                "channel": channel,
                "name": channel,
                "unit": "strain",
            }
            hdf5.write(hdf5.Group({channel: hdf5.Dataset(np.asarray(strain, dtype=float), attrs)}), output_path)
            # Declared through the same call every other writer uses, rather than composed inline here:
            # one mechanism is one place for the layout to be decided, and gwmock writes this artifact
            # through three different libraries. See `gwmock.strain_schema`.
            declare_strain_schema(output_path)
            output_paths[detector] = output_path
        return output_paths

    @staticmethod
    def _declare_backend_outputs(result: SimulationResult) -> SimulationResult:
        """Declare the strain schema on artifacts the backend wrote, and return the result unchanged.

        `write_chunk` declares as it writes, but a backend that owns the whole run writes the file itself
        and knows nothing of gwmock's contract -- so the two paths would otherwise disagree about what a
        gwmock artifact carries, and `run()` is the path a real run takes. Formats with no attribute
        space are skipped by `declare_strain_schema` itself.

        Args:
            result: The result returned by the backend.

        Returns:
            The same result.
        """
        for output_path in result.output_paths.values():
            declare_strain_schema(output_path)
        return result

    def _normalize_chunk(self, *, chunk: Mapping[str, np.ndarray], detectors: Sequence[str]) -> dict[str, np.ndarray]:
        """Validate and normalize one upstream chunk.

        Args:
            chunk: The chunk to normalize.
            detectors: The detectors to use.

        Returns:
            The normalized chunk.
        """
        normalized: dict[str, np.ndarray] = {}
        for detector in detectors:
            if detector not in chunk:
                raise DeterministicRefusalError(f"Noise stream did not produce detector '{detector}'.")
            normalized[detector] = np.asarray(chunk[detector])
        return normalized

    def _resolve_stream_backend(  # noqa: PLR0913
        self,
        *,
        chunk_duration: float,
        sampling_frequency: float,
        detectors: list[str],
        seed: int | None,
        psd_file: str | Path | None,
        psd_schedule: list[tuple[float, str | Path]] | None,
        psd_files: dict[str, str | Path] | None,
        csd_files: dict[str, str | Path] | None,
        low_frequency_cutoff: float,
        high_frequency_cutoff: float | None,
        fill_below_cutoff: bool,
        spectral_lines: list[Any] | None,
        glitches: list[Any] | None,
    ) -> NoiseSimulator:
        """Return the protocol-compatible backend for ``open_stream``.

        Args:
            chunk_duration: The chunk duration.
            sampling_frequency: The sampling frequency.
            detectors: The detectors to use.
            seed: The seed.
            psd_file: The PSD file.
            psd_schedule: The PSD schedule.
            psd_files: The PSD files.
            csd_files: The CSD files.
            low_frequency_cutoff: The low frequency cutoff.
            high_frequency_cutoff: The high frequency cutoff.
            fill_below_cutoff: Whether coloured noise is generated below its low frequency cutoff too.
            spectral_lines: The spectral lines.
            glitches: The glitches.

        Returns:
            The protocol-compatible backend.
        """
        if isinstance(self._backend, DefaultNoiseSimulator):
            protocol_backend = self._configure_default_stream_backend(
                chunk_duration=chunk_duration,
                sampling_frequency=sampling_frequency,
                detectors=detectors,
                seed=seed,
                psd_file=psd_file,
                psd_schedule=psd_schedule,
                psd_files=psd_files,
                csd_files=csd_files,
                low_frequency_cutoff=low_frequency_cutoff,
                high_frequency_cutoff=high_frequency_cutoff,
                fill_below_cutoff=fill_below_cutoff,
                spectral_lines=spectral_lines,
                glitches=glitches,
            )
            if protocol_backend is not None:
                return protocol_backend

        if isinstance(self._backend, NoiseSimulator):
            return self._backend

        raise TypeError("Noise backend must satisfy the gwmock_noise NoiseSimulator protocol to open a stream.")

    def _configure_default_stream_backend(  # noqa: PLR0913
        self,
        *,
        chunk_duration: float,
        sampling_frequency: float,
        detectors: list[str],
        seed: int | None,
        psd_file: str | Path | None,
        psd_schedule: list[tuple[float, str | Path]] | None,
        psd_files: dict[str, str | Path] | None,
        csd_files: dict[str, str | Path] | None,
        low_frequency_cutoff: float,
        high_frequency_cutoff: float | None,
        fill_below_cutoff: bool,
        spectral_lines: list[Any] | None,
        glitches: list[Any] | None,
    ) -> NoiseSimulator | None:
        """Mirror the default gwmock-noise backend selection with protocol simulators.

        Args:
            chunk_duration: The chunk duration.
            sampling_frequency: The sampling frequency.
            detectors: The detectors to use.
            seed: The seed.
            psd_file: The PSD file.
            psd_schedule: The PSD schedule.
            psd_files: The PSD files.
            csd_files: The CSD files.
            low_frequency_cutoff: The low frequency cutoff.
            high_frequency_cutoff: The high frequency cutoff.
            fill_below_cutoff: Whether coloured noise is generated below its low frequency cutoff too.
            spectral_lines: The spectral lines.
            glitches: The glitches.

        Returns:
            The protocol-compatible backend.
        """
        # Reset any glitch models from a previous stream so resolved_config()
        # never reports stale models when this adapter is reused for a later
        # stream that has no glitches.
        self._glitch_models = None
        self._glitch_injector = None
        # A pending epoch belongs to the injector just cleared: drop it with it, so a previous
        # gapped stream pulled after a reopen that fails never applies it to a missing injector.
        self._next_chunk_gps_start = None
        self._resolved_config_cache = None

        normalized_psd_files = _coerce_path_mapping(psd_files)
        normalized_csd_files = _coerce_path_mapping(csd_files)
        normalized_psd_schedule = _coerce_path_schedule(psd_schedule)
        normalized_psd_file = _coerce_path(psd_file)

        check_fill_below_cutoff(
            fill_below_cutoff, coloured=bool(psd_file or psd_schedule), correlated=bool(psd_files or csd_files)
        )

        simulator: NoiseSimulator | None = None
        if normalized_psd_files is not None or normalized_csd_files is not None:
            simulator = CorrelatedNoiseSimulator(
                psd_files=normalized_psd_files or {},
                csd_files=_parse_csd_file_map(normalized_csd_files),
                detectors=detectors,
                duration=chunk_duration,
                sampling_frequency=sampling_frequency,
                seed=seed,
                low_frequency_cutoff=low_frequency_cutoff,
                high_frequency_cutoff=high_frequency_cutoff,
            )
        elif normalized_psd_file is not None or normalized_psd_schedule is not None:
            simulator = ColoredNoiseSimulator(
                psd_file=normalized_psd_file,
                psd_schedule=normalized_psd_schedule,
                detectors=detectors,
                duration=chunk_duration,
                sampling_frequency=sampling_frequency,
                seed=seed,
                low_frequency_cutoff=low_frequency_cutoff,
                high_frequency_cutoff=high_frequency_cutoff,
                fill_below_cutoff=fill_below_cutoff,
            )

        if spectral_lines is not None:
            if not spectral_lines:
                raise ValueError("spectral_lines must contain at least one spectral line.")
            normalized_lines = normalize_spectral_lines(spectral_lines)
            simulator = (
                SpectralLineSimulator(
                    lines=normalized_lines,
                    detectors=detectors,
                    duration=chunk_duration,
                    sampling_frequency=sampling_frequency,
                    seed=seed,
                )
                if simulator is None
                else AddLines(simulator, normalized_lines)
            )

        if glitches is not None:
            if not glitches:
                raise ValueError("glitches must contain at least one glitch model.")
            resolved_glitches = _resolve_glitch_file_urls(glitches)
            if simulator is None:
                simulator = _ZeroNoiseSimulator(
                    detectors=detectors,
                    duration=chunk_duration,
                    sampling_frequency=sampling_frequency,
                    seed=seed,
                )
            glitch_models = normalize_glitch_models(resolved_glitches)
            self._glitch_models = glitch_models
            simulator = InjectGlitches(simulator, glitch_models)
            self._glitch_injector = simulator

        return simulator

    def resolved_config(self) -> dict[str, Any]:
        """Return the runtime-resolved, config-shaped noise arguments.

        Currently reports the glitch models with every external, mutable
        dependency pinned to an immutable id (e.g. a DeepExtractor dataset
        pinned to a concrete Hugging Face commit). Each model is resolved and
        re-serialized, so the returned entries round-trip back through
        ``normalize_glitch_models`` on replay and reproduce the exact resources
        the run used. Returns an empty mapping when the active stream has no
        glitches, so a caller can treat "nothing resolved" uniformly. The result
        is memoized for the active stream so repeated per-batch metadata writes
        do not re-resolve.
        """
        if self._resolved_config_cache is not None:
            return self._resolved_config_cache
        if not self._glitch_models:
            return {}
        for model in self._glitch_models:
            model.resolve()
        self._resolved_config_cache = {"glitches": [model.serialize() for model in self._glitch_models]}
        return self._resolved_config_cache

    def set_segment_gps_start(self, gps_start: float) -> None:
        """Tell the active glitch injector where the next chunk sits in GPS time.

        gwmock owns the epoch of each batch -- it is what the frame's name, its ``t0``
        and its metadata record carry -- so the injector is handed that number rather
        than left to accumulate its own. Threading the one value through is what keeps
        a glitch's recorded time and the frame it was written into describing the same
        instant, including for a resumed run whose batches are not generated in order.

        In a gapped stream the epoch is held and handed over after the gap before the chunk has
        been drawn: the gap draw runs through the injector too, and would otherwise move it on by
        the gap.

        A no-op when the active stream has no glitches, and when the installed
        ``gwmock-noise`` predates the truth catalogue: the epoch is only consumed by the
        catalogue, so there is nothing to set and nothing to warn about here.

        Args:
            gps_start: GPS time of the first sample of the chunk generated next.
        """
        if self._glitch_injector is None or not hasattr(self._glitch_injector, "gps_start"):
            return
        if self._stream_is_gapped:
            # Applied by the stream once the gap before the chunk has been drawn.
            self._next_chunk_gps_start = float(gps_start)
            return
        self._label_next_chunk(float(gps_start))

    def _apply_next_chunk_gps_start(self) -> None:
        """Hand the injector the epoch named for the chunk about to be drawn, if one was named.

        Called by a gapped stream after it has drawn the gap before a chunk and before it draws the
        chunk. The epoch is used once: a caller that names none for a later chunk leaves the
        injector to continue from where its own draws, gaps included, have taken it.
        """
        if self._next_chunk_gps_start is None:
            return
        self._label_next_chunk(self._next_chunk_gps_start)
        self._next_chunk_gps_start = None

    def _label_next_chunk(self, gps_start: float) -> None:
        """Label the injector's next chunk with ``gps_start``, as data continuing the last chunk.

        Every chunk a stream yields continues the samples drawn before it, gaps and the replay of
        a resumed run included, so the label never marks a discontinuity. An epoch merely assigned
        to the injector is read as one when it lies half a sample or more from the injector's own
        clock, and the waveform tails still running there are dropped: a gap that is not a whole
        number of samples moves the label up to one sample off the sample grid, and a resumed run
        replays its earlier chunks unlabelled, from the injector's constructor epoch. Both lost
        tails an uninterrupted, labelled stream keeps. ``relabel_gps_start`` keeps them.
        """
        self._glitch_injector.relabel_gps_start(gps_start)

    def segment_glitch_events(self) -> list[dict[str, Any]]:
        """Return the glitches the most recently generated chunk injected.

        Read per batch rather than accumulated here, because the injector already keeps
        the run's catalogue and a second copy alongside it would be a second thing to
        keep correct. Each row describes a glitch the last chunk *started*, so a batch's
        rows are the events attributable to the frame(s) it is about to write.

        Returns:
            One mapping per injected glitch, in time order. Empty when the active stream
            has no glitches, when the last chunk fired none, or when the installed
            ``gwmock-noise`` is too old to report them -- see
            :meth:`glitch_catalogue_description`, which is what tells the last case apart
            from the first two.
        """
        if self._glitch_injector is None:
            return []
        events = getattr(self._glitch_injector, "segment_glitch_events", None)
        if events is None:
            return []
        return [dict(event) for event in events]

    def glitch_catalogue_description(self) -> dict[str, Any] | None:
        """Return the catalogue's schema version, time convention and column descriptions.

        Recorded beside the rows so a file says what its own columns mean -- in particular
        which of the two time columns is the waveform's start and which its peak, a
        distinction no column name carries on its own.

        Returns:
            The description reported by the active injector, or ``None`` when the stream
            has no glitches or the installed ``gwmock-noise`` predates the catalogue. A
            ``None`` here beside an empty row list is how a consumer tells "this run could
            not record its glitches" from "this run injected none".
        """
        if self._glitch_injector is None:
            return None
        catalogue = (self._glitch_injector.metadata.get("glitches") or {}).get("catalogue")
        if catalogue is None:
            return None
        return {key: value for key, value in catalogue.items() if key != "events"}


def _decimal(value: float) -> Fraction:
    """Return *value* as the exact rational of its shortest decimal form: 16.9 is 169/10.

    A configured duration is a decimal; its float differs from it in the last bit, and that
    difference, multiplied up by a long run, can move a sample count across an integer. The
    shortest decimal that reads back as the same float is the number the configuration wrote.
    """
    return Fraction(repr(float(value)))


def _gapped_stream(
    simulator: NoiseSimulator,
    stream: Iterator[dict[str, np.ndarray]],
    *,
    gap_duration: float,
    segment_duration: float,
    chunk_samples: int,
    sampling_frequency: float,
    detectors: Sequence[str],
    before_chunk: Callable[[], None],
) -> Iterator[dict[str, np.ndarray]]:
    """Yield the upstream stream's chunks, generating and discarding each gap in between.

    Wraps the upstream stream rather than calling ``generate`` for the chunks too, so the chunk
    draws keep upstream's own argument validation and seed handling -- a second expression of that
    contract here is a second thing to keep in step with it.

    The discarded draw is what keeps a stateful simulator's notion of elapsed time equal to elapsed
    GPS rather than to analysed livetime. It is taken *before* the chunk that follows it, not after
    the one that precedes it, for two reasons that both matter to callers: nothing is generated for
    a gap the run never reaches, so a stream stopped after its last segment has not paid for a
    trailing gap; and whatever per-segment state the simulator exposes after a chunk is yielded --
    the glitch rows gwmock reads off the injector, for instance -- still describes that chunk
    rather than a gap drawn behind the caller's back.

    The gap before chunk ``k`` draws however many samples bring the stream's count to the whole
    samples in chunk ``k``'s GPS offset, ``k * (segment_duration + gap_duration)``, counted in
    exact decimal arithmetic. Rounding each
    gap on its own would instead add every gap's rounding error to the stream's clock: at 64 Hz a
    0.03 s gap is 1.92 samples, and drawing 2 per gap puts the stream 0.08 sample further from GPS
    at every gap.

    Args:
        simulator: The upstream simulator backing *stream*, asked directly for the gaps.
        stream: The upstream chunk stream, opened on that simulator.
        gap_duration: Seconds of GPS time between consecutive emitted chunks.
        segment_duration: Seconds of GPS time each emitted chunk's segment spans.
        chunk_samples: Samples in each chunk *stream* yields.
        sampling_frequency: The sampling frequency.
        detectors: The detectors to generate.
        before_chunk: Called after the gap before each chunk is drawn and before the chunk is,
            so an epoch the caller named for that chunk is applied after the gap draw has moved
            the simulator's clock rather than before it.

    Yields:
        One chunk per analysed segment, one array per detector.
    """
    runtime_detectors = list(detectors)
    # Samples per stride, exact: index * stride_samples is then floored without any float error,
    # however long the run (a float product drifts by about one part in 1e16, which near 1e11
    # samples is enough to cross an integer).
    stride_samples = (_decimal(segment_duration) + _decimal(gap_duration)) * _decimal(sampling_frequency)
    index = 0
    drawn = 0
    while True:
        if index:
            # Never negative: `open_stream` refuses a chunk longer than the stride, and the whole
            # samples of consecutive offsets differ by at least floor(stride_samples).
            gap_samples = math.floor(index * stride_samples) - drawn
            if gap_samples:
                # Generated for its side effect on the stream's state, and dropped: the run writes
                # no frame covering these seconds. A backend counts round(duration * rate) samples,
                # and round((n / rate) * rate) == n. For a whole-sample gap, n / rate is the
                # configured gap duration itself, so such runs call the backend as before.
                simulator.generate(gap_samples / sampling_frequency, sampling_frequency, runtime_detectors, None)
                drawn += gap_samples
        before_chunk()
        try:
            chunk = next(stream)
        except StopIteration:
            # A `StopIteration` escaping a generator becomes a `RuntimeError` that names neither
            # this function nor the exhausted stream, so it is caught and ended cleanly here.
            return
        yield chunk
        drawn += chunk_samples
        index += 1


class _ChunkNoiseSimulator:
    """Protocol adapter that replays one already-generated chunk."""

    def __init__(self, chunk: Mapping[str, np.ndarray]) -> None:
        """Initialize the chunk noise simulator.

        Args:
            chunk: The chunk to replay.
        """
        self._chunk = {detector: np.asarray(strain) for detector, strain in chunk.items()}
        self.detectors = list(self._chunk)
        self.duration = 0.0
        self.sampling_frequency = 0.0
        self.seed = None

    def generate(
        self,
        duration: float,
        sampling_frequency: float,
        detectors: list[str],
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Return the stored chunk after validating the requested shape.

        Args:
            duration: The duration.
            sampling_frequency: The sampling frequency.
            detectors: The detectors to use.
            seed: The seed.

        Returns:
            The generated chunk.

        Raises:
            ValueError: If the noise stream did not produce the requested detector.
            ValueError: If the noise chunk for the requested detector has the wrong number of samples.
        """
        _ = seed
        expected_samples = round(duration * sampling_frequency)
        generated: dict[str, np.ndarray] = {}
        for detector in detectors:
            if detector not in self._chunk:
                raise DeterministicRefusalError(f"Noise stream did not produce detector '{detector}'.")
            strain = self._chunk[detector]
            if strain.shape[0] != expected_samples:
                raise DeterministicRefusalError(
                    f"Noise chunk for detector '{detector}' has {strain.shape[0]} samples; expected {expected_samples}."
                )
            generated[detector] = strain
        self.detectors = list(detectors)
        self.duration = duration
        self.sampling_frequency = sampling_frequency
        return generated

    def generate_stream(
        self,
        chunk_duration: float,
        sampling_frequency: float,
        detectors: list[str],
        seed: int | None = None,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Yield the stored chunk once.

        Args:
            chunk_duration: The chunk duration.
            sampling_frequency: The sampling frequency.
            detectors: The detectors to use.
            seed: The seed.

        Returns:
            An iterator over the generated chunk.
        """
        yield self.generate(chunk_duration, sampling_frequency, detectors, seed)

    @property
    def metadata(self) -> dict[str, Any]:
        """Return adapter metadata layered on the chunk replay backend.

        Returns:
            The adapter metadata.
        """
        return {"adapter": "chunk-replay"}


class _ZeroNoiseSimulator:
    """Protocol-compatible zero-noise backend used for glitches-only streams."""

    def __init__(
        self,
        *,
        detectors: list[str],
        duration: float,
        sampling_frequency: float,
        seed: int | None,
    ) -> None:
        """Initialize the zero noise simulator.

        Args:
            detectors: The detectors to use.
            duration: The duration.
            sampling_frequency: The sampling frequency.
            seed: The seed.
        """
        self.detectors = list(detectors)
        self.duration = duration
        self.sampling_frequency = sampling_frequency
        self.seed = seed

    def generate(
        self,
        duration: float,
        sampling_frequency: float,
        detectors: list[str],
        seed: int | None = None,
    ) -> dict[str, np.ndarray]:
        """Return zeros with the requested runtime shape.

        Args:
            duration: The duration.
            sampling_frequency: The sampling frequency.
            detectors: The detectors to use.
            seed: The seed.
        """
        _ = seed
        n_samples = round(duration * sampling_frequency)
        self.detectors = list(detectors)
        self.duration = duration
        self.sampling_frequency = sampling_frequency
        return {detector: np.zeros(n_samples, dtype=float) for detector in detectors}

    def generate_stream(
        self,
        chunk_duration: float,
        sampling_frequency: float,
        detectors: list[str],
        seed: int | None = None,
    ) -> Iterator[dict[str, np.ndarray]]:
        """Yield zero-noise chunks lazily.

        Args:
            chunk_duration: The chunk duration.
            sampling_frequency: The sampling frequency.
            detectors: The detectors to use.
            seed: The seed.

        Returns:
            An iterator over the generated chunk.
        """
        while True:
            yield self.generate(chunk_duration, sampling_frequency, detectors, seed)
            seed = None

    @property
    def metadata(self) -> dict[str, Any]:
        """Return metadata for the zero-noise helper backend.

        Returns:
            The metadata.
        """
        return {"kind": "zero-noise"}
