"""Adapter-backed orchestration for the primary gwmock CLI path."""

from __future__ import annotations

import hashlib
import json
import logging
import math
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from functools import cached_property
from itertools import accumulate, repeat
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from astropy.units import Quantity
from gwmock_data import TimeSeries as ChannelSeries
from gwmock_noise import SimulationResult
from gwmock_pop import GWPopSimulator
from gwmock_signal import DetectorStrainStack, Network, SamplingGrid
from gwmock_signal.projection import ProjectionEffects

from gwmock.cli.duty_cycle import LIGOLW_MAX_GPS, DutyCycle
from gwmock.cli.utils.backend_resolver import instantiate_backend, resolve_backend_class, validate_backend
from gwmock.cli.utils.config import (
    NoiseAdapterConfig,
    OrchestrationConfig,
    SignalConfig,
    check_default_noise_arguments,
)
from gwmock.cli.utils.config_resolution import resolve_timing
from gwmock.cli.utils.parts import more_parts_than_segments
from gwmock.data.time_series.time_series import TimeSeries
from gwmock.data.time_series.time_series_list import TimeSeriesList
from gwmock.mixin.time_series import TimeSeriesMixin
from gwmock.noise import NoiseAdapter
from gwmock.noise.adapter import frame_channel_name
from gwmock.population import PopulationAdapter
from gwmock.signal import SignalAdapter
from gwmock.signal.projection_backend import require_backend_accepts_projection_backend
from gwmock.simulator.base import Simulator
from gwmock.simulator.seeds import derive_seed
from gwmock.simulator.state import StateAttribute
from gwmock.strain_schema import declare_strain_schema
from gwmock.utils.errors import DeterministicRefusalError, wraps_transient_failure
from gwmock.utils.template import expand_template_variables


def _default_waveform_backend_name() -> str:
    """Waveform library used when a config gives ``waveform-backend-arguments`` but names no backend.

    It must be the library gwmock-signal's ``WaveformFactory`` defaults to, or supplying arguments would
    quietly change which library generates the waveforms. That default is decided in one place,
    gwmock-signal's ``default_waveform_backend`` -- LAL where lalsuite is installed, ripple where it is
    not -- so it is asked rather than restated: its warning when it falls back to ripple, and its error
    naming both remedies when neither is installed, reach this path too. The instance it builds is
    discarded; the backend is then constructed with the configured arguments.

    Returns:
        ``"ripple"`` if the default is the ripple backend, otherwise ``"lal"``.
    """
    from gwmock_signal.waveform.backends import RippleBackend  # noqa: PLC0415
    from gwmock_signal.waveform.factory import default_waveform_backend  # noqa: PLC0415

    return "ripple" if isinstance(default_waveform_backend(), RippleBackend) else "lal"


#: Sentinel recorded when a batched config needed ripple for its placement queries and could not
#: have it. Distinct from ``None`` -- which means nothing was substituted and the default genuinely
#: applies -- because the two must behave differently: one answers, the other must refuse.
_RIPPLE_UNAVAILABLE = "__ripple_unavailable__"

logger = logging.getLogger("gwmock")


def _placement_refusal(edge: str, parameters: Mapping[str, Any], cause: Exception) -> DeterministicRefusalError:
    """Return the error a failed placement query is raised as: the simulator's message, marked final.

    A placement query is arithmetic over the event's parameters and the configuration, so a retry of
    the batch would ask the same question and get the same refusal.

    Args:
        edge: ``"starts"`` or ``"ends"``, the side of the waveform the query sizes.
        parameters: The event's source parameters.
        cause: What the simulator raised.

    Returns:
        The refusal, carrying the simulator's message and a note naming the event.
    """
    refusal = DeterministicRefusalError(f"{type(cause).__name__}: {cause}")
    refusal.add_note(_placement_query_note(edge, parameters))
    return refusal


def _raise_placement_failure(edge: str, parameters: Mapping[str, Any], error: Exception) -> None:
    """Classify a failed placement query, as generation and the noise stream opening classify theirs.

    Every path notes the event the query was asked about. A refusal is raised as it is, and an error
    raised from an I/O failure stays retryable; the remaining ``ValueError`` or ``TypeError`` is the
    simulator refusing the event, and is raised as a :class:`DeterministicRefusalError`. Any other
    type -- a ``RuntimeError``, an ``ImportError``, an ``OSError`` -- is returned to the caller to
    re-raise unchanged.

    Args:
        edge: ``"starts"`` or ``"ends"``, the side of the waveform the query sizes.
        parameters: The event's source parameters.
        error: What the query raised.

    Raises:
        DeterministicRefusalError: For a ``ValueError`` or ``TypeError`` not raised from an I/O
            failure.
    """
    error.add_note(_placement_query_note(edge, parameters))
    if isinstance(error, DeterministicRefusalError) or wraps_transient_failure(error):
        return
    if isinstance(error, (ValueError, TypeError)):
        raise _placement_refusal(edge, parameters, error) from error


def _placement_query_note(edge: str, parameters: Mapping[str, Any]) -> str:
    """Return the note added to a failed placement query, naming the event it was asked about.

    Args:
        edge: ``"starts"`` or ``"ends"``, the side of the waveform the query sizes.
        parameters: The event's source parameters.

    Returns:
        One sentence for :meth:`BaseException.add_note`.
    """
    return (
        f"gwmock asked the signal simulator where the waveform of the event with "
        f"coa_time={parameters.get('coa_time')!r} {edge}, to place it in a segment, and the "
        "simulator refused. The run stops rather than guess a placement that could crop the signal."
    )


@dataclass(slots=True)
class AdapterOrchestrationResult:
    """Artifacts produced by one adapter-backed orchestration batch."""

    signal_segment: TimeSeries | None
    noise_result: SimulationResult | None
    #: State-vector file per interferometer, for a run with a duty cycle.
    duty_cycle_paths: dict[str, Path] | None = None
    #: The run's segment files, written by the batch that wrote them first.
    duty_cycle_segment_paths: list[Path] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class PartPlan:
    """What one part of a split signal stream generates: the segments from one index up to another.

    Attributes:
        events: Catalogue positions of the events that reach the part, in the order they are consumed.
        first_segment: Index of the first segment the part writes.
        next_first_segment: Index of the first segment the next part writes, or the run's number of
            segments for the last part.
        carry_from: Index of the segment from which the part repeats what the unsplit run carries into
            ``first_segment`` (:meth:`AdapterOrchestrator._carry_into_part`); ``first_segment`` if nothing.
        split_sha256: Digest of the segments of every part: equal for parts of one split only.
    """

    events: tuple[int, ...]
    first_segment: int
    next_first_segment: int
    carry_from: int
    split_sha256: str


def plain_value(value: Any) -> Any:
    """A numpy scalar as the Python number it holds, anything else unchanged."""
    return value.item() if isinstance(value, np.generic) else value


def _normalize_keys(values: dict[str, Any]) -> dict[str, Any]:
    """Convert YAML-style hyphenated keys into Python identifiers."""
    return {key.replace("-", "_"): value for key, value in values.items()}


def digest_events(events: Iterable[Mapping[str, Any]]) -> str:
    """SHA-256 of a list of events, equal for two draws of the same population."""
    digest = hashlib.sha256()
    for event in events:
        digest.update(repr(sorted((str(key), plain_value(value)) for key, value in event.items())).encode())
    return digest.hexdigest()


#: The sampled list that the runs inside ``using_events`` take their events from.
_SAMPLED_EVENTS: ContextVar[Sequence[Mapping[str, Any]] | None] = ContextVar("sampled_events", default=None)

# Processors round a sine or a logarithm differently, by less than a part in 1e12 where it was measured. The limit is
# relative to a parameter's largest value (1 s for a GPS time). What it lets through is replaced by the sampled numbers.
_ROUNDING = 1e-9


@contextmanager
def using_events(events: Sequence[Mapping[str, Any]]) -> Iterator[None]:
    """Give the runs inside the block exactly these events, sampled once from the population they are configured with.

    Every run still draws its population and refuses events that differ by more than rounding. Machines with
    different processors can disagree in the last digit, and then their files could not be told to hold the same events.
    """
    token = _SAMPLED_EVENTS.set(events)
    try:
        yield
    finally:
        _SAMPLED_EVENTS.reset(token)


def _as_sampled(drawn: Sequence[Mapping[str, Any]], sampled: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The drawn events with the numbers of the sampled ones."""
    scale: dict[str, float] = {}
    for event in sampled:
        for key, value in event.items():
            if isinstance(value, float) and math.isfinite(value):
                scale[key] = max(scale.get(key, 0.0), abs(value))

    def same(key: str, one: Any, other: Any) -> bool:
        if not (isinstance(one, float) and isinstance(other, float)):
            # As they are written: 9 and 9.0 are equal, but give the events another digest.
            return json.dumps(one, sort_keys=True) == json.dumps(other, sort_keys=True)
        return (math.isnan(one) and math.isnan(other)) or math.isclose(
            one, other, rel_tol=_ROUNDING, abs_tol=_ROUNDING * scale.get(key, 0.0)
        )

    events = []
    for one, other in zip(drawn, sampled, strict=False):
        if one.keys() != other.keys() or not all(same(key, plain_value(one[key]), other[key]) for key in one):
            break
        # In the type that was drawn, so that nothing else changes.
        events.append(
            {key: type(value)(other[key]) if isinstance(other[key], float) else value for key, value in one.items()}
        )
    if not len(events) == len(drawn) == len(sampled):
        raise DeterministicRefusalError(
            f"The population gives other events than the sampled ones ({len(drawn)} and {len(sampled)} events, the "
            f"first difference in number {len(events) + 1}). Are its catalogue and the versions of gwmock and "
            "gwmock-pop the same as when they were sampled?"
        )
    return events


class _NoiseTemplateProxy:
    """Forward attribute access to an orchestrator, substituting noise detectors.

    ``expand_template_variables`` resolves ``{{ detectors }}`` via ``getattr``.
    This proxy redirects that lookup to the noise detector list instead of the
    signal detector list stored on the real orchestrator.
    """

    __slots__ = ("_wrapped", "detectors")

    def __init__(self, wrapped: Any, noise_detectors: list[str]) -> None:
        object.__setattr__(self, "_wrapped", wrapped)
        object.__setattr__(self, "detectors", noise_detectors)

    def __getattr__(self, name: str) -> Any:
        return getattr(object.__getattribute__(self, "_wrapped"), name)


class AdapterOrchestrator(TimeSeriesMixin, Simulator):
    """Compose population, signal, and noise adapters inside gwmock."""

    population_index = StateAttribute(0)
    noise_stream_committed_count = StateAttribute(0)
    #: Catalogue positions of the consumed events generated one segment at a time (``needs_window`` on the
    #: signal adapter) whose waveforms continue past the segment last built, in the order they were claimed.
    #: A light binary from a low cutoff lasts days, longer than the signal backend projects in one piece,
    #: so it carries no tail: every segment it reaches generates its own window of it. Checkpointed, so a
    #: resumed run keeps generating the events it had claimed.
    windowed_event_ids = StateAttribute(default_factory=list)

    def __init__(  # noqa: PLR0913, PLR0915
        self,
        *,
        population_events: list[dict[str, Any]],
        population_metadata: dict[str, Any],
        source_type: str,
        source_detector_specs: list[str],
        detector_network: Network,
        detector_resolution: dict[str, Any],
        waveform_model: str | None,
        waveform_arguments: dict[str, Any],
        waveform_options: dict[str, Any],
        signal_parameters: dict[str, Any],
        detectors: list[str],
        duration: float,
        sampling_frequency: float,
        start_time: float,
        max_samples: int,
        minimum_frequency: float,
        effects: ProjectionEffects,
        noise_arguments: dict[str, Any],
        orchestration_config: OrchestrationConfig,
        segment_gap: float = 0.0,
        population_seed: int | None = None,
        signal_adapter: SignalAdapter | None = None,
        noise_adapter: NoiseAdapter | None = None,
        substituted_waveform_backend: str | None = None,
    ) -> None:
        self._population_events = tuple(population_events)
        self._population_metadata = dict(population_metadata)
        self._source_type = source_type
        self._configuration_checked = False
        self._source_detector_specs = tuple(source_detector_specs)
        self._signal_network = detector_network
        self._detector_resolution = detector_resolution
        self._population_seed = population_seed
        self.waveform_model = waveform_model
        self.waveform_arguments = waveform_arguments
        self.waveform_options = waveform_options
        self.signal_parameters = signal_parameters
        self.minimum_frequency = minimum_frequency
        self.effects = effects
        self.orchestration_config = orchestration_config
        if signal_adapter is not None:
            self.signal_adapter = signal_adapter
        elif orchestration_config.signal is not None:
            self.signal_adapter = SignalAdapter.from_source_type(
                source_type=source_type,
                waveform_model=waveform_model,
                backend_arguments={"duration": duration} if source_type == "sgwb" else None,
                network=detector_network,
            )
        else:
            self.signal_adapter = None
        self.detectors = (
            list(self.signal_adapter.detector_names) if self.signal_adapter is not None else list(detectors)
        )
        self.noise_arguments = noise_arguments
        if noise_adapter is not None:
            self.noise_adapter = noise_adapter
        elif orchestration_config.noise is not None:
            self.noise_adapter = NoiseAdapter.from_backend()
        else:
            self.noise_adapter = None
        self._active_signal_output_directory = Path("signal")
        self._active_noise_output_directory = Path("noise")
        self._active_noise_output_arguments: dict[str, Any] = {}
        self._active_noise_file_name: str | list[str] | None = None
        self._active_overwrite = False
        self._active_before_writing: Callable[[Iterable[Path]], None] | None = None
        self._noise_stream: Iterator[dict[str, Any]] | None = None
        self._noise_stream_position = 0
        # The glitch truth rows for the chunk this batch writes, read off the injector when
        # the chunk is generated. Per-batch and derived, like `_batch_injections`, so it is
        # not simulator state: a resumed run regenerates the chunk and reads them again.
        self._batch_glitches: list[dict[str, Any]] = []
        # Source parameters of the signals injected into the current batch, in
        # injection order: [{"event_id": <population index>, "parameters": {...}}].
        # An event is attributed to the batch whose segment its *waveform starts* in,
        # which for a compact binary is at or before the segment its coa_time falls in.
        # Recorded into per-batch metadata so a frame's sources are self-describing.
        self._batch_injections: list[dict[str, Any]] = []
        self._pending_noise_chunk: dict[str, Any] | None = None
        #: Library the run was switched to when the config named none -- ripple for a batched
        #: config, because that is what `execution: batched` generates with. `None` when nothing
        #: was substituted. Provenance reads this so it names the library that actually ran.
        self._substituted_waveform_backend = substituted_waveform_backend
        # Why a placement query could not be asked -- an adapter without it, or ripple missing for a
        # batched run -- warned at most once per distinct reason rather than once per event. A query
        # that is asked and raises is not recorded here: it fails the run.
        self._pre_coalescence_query_failures: set[str] = set()
        self._post_coalescence_query_failures: set[str] = set()
        #: How far the last batched walk traversed, set by `_events_for_this_segment` and consumed
        #: by `_commit_consumed_events`. `None` means no walk has happened since the last commit.
        self._traversed_this_batch: int | None = None
        # Consumption order, as positions into `_population_events`. Established lazily by
        # `_placement_order`, because it costs one query per event and the continuous-wave and
        # stochastic paths never consume the catalogue this way.
        self._placement_order_cache: tuple[int, ...] | None = None
        # The part of the stream this run generates, None for a whole one, and the part's layout,
        # established with the placement order (`_part_plan`).
        population_config = orchestration_config.population
        self.part = None if population_config is None else population_config.part
        self._part_plan_cache: PartPlan | None = None
        #: Whether a part is repeating segments before its own, for the signals it takes over from them.
        self._carrying = False
        #: Whether the run has been checked for a span that no event reaches. Once per orchestrator.
        self._empty_span_checked = False
        #: Whether the batched path has checked the catalogue's columns. Once per orchestrator.
        self._batched_population_columns_checked = False

        #: Events the catalogue holds that lie wholly inside a segment gap, recorded as the walk
        #: steps over them. Per batch, like `_batch_injections`: the record belongs to the batch
        #: that consumed the event, which is the only batch that had the chance to notice it.
        self._gap_excluded_events: list[dict[str, Any]] = []

        super().__init__(
            max_samples=max_samples,
            start_time=start_time,
            duration=duration,
            sampling_frequency=sampling_frequency,
            num_of_channels=len(self.detectors),
            segment_gap=segment_gap,
        )
        # The current batch's duty-cycle output directory and settings. A replay from metadata gives
        # each batch its own rendered file names, so they are read from the batch, as the noise
        # output's are.
        self._active_duty_cycle_output_directory, self._active_duty_cycle_output = Path("duty-cycle"), None
        self.duty_cycle = self._build_duty_cycle()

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

    @classmethod
    def from_config(
        cls,
        orchestration_config: OrchestrationConfig,
        global_simulator_arguments: dict[str, Any] | None = None,
    ) -> AdapterOrchestrator:
        """Instantiate the composite adapter-backed orchestration path."""
        global_args = _normalize_keys(global_simulator_arguments or {})
        timing = resolve_timing(global_args)
        sampling_frequency = timing["sampling_frequency"]

        has_population = orchestration_config.population is not None
        has_signal = orchestration_config.signal is not None

        noise_arguments, detector_network, detector_resolution, resolved_detectors = (
            cls._resolve_detectors_and_noise_args(orchestration_config, global_args)
        )
        top_level_seed = int(noise_arguments["seed"]) if noise_arguments.get("seed") is not None else None
        population_seed = derive_seed(top_level_seed, "population") if top_level_seed is not None else None

        population_events: list[dict[str, Any]] = []
        population_metadata: dict[str, Any] = {}
        source_type = ""
        source_detector_specs: list[str] = []
        waveform_model: str | None = None
        waveform_arguments: dict[str, Any] = {}
        waveform_options: dict[str, Any] = {}
        signal_parameters: dict[str, Any] = {}
        minimum_frequency = 5.0
        # gwmock-signal's default, every effect on; replaced by the configured ones when there is a
        # signal block, and unused when there is not.
        effects = ProjectionEffects()
        signal_adapter: SignalAdapter | None = None
        noise_adapter: NoiseAdapter | None = None

        if has_population:
            population_events, population_metadata, source_type = cls._build_population_context(
                orchestration_config.population,  # type: ignore[arg-type]
                population_seed,
            )
            if (sampled := _SAMPLED_EVENTS.get()) is not None:
                population_events = _as_sampled(population_events, sampled)
        elif has_signal:
            source_type = str(orchestration_config.signal.source_type)  # type: ignore[union-attr]

        substituted_waveform_backend: str | None = None
        if has_signal:
            signal_adapter, substituted_waveform_backend = cls._instantiate_signal_adapter(
                orchestration_config.signal,
                source_type=source_type,
                detector_network=detector_network,
                duration=timing["duration"],
            )
            source_detector_specs = list(orchestration_config.signal.detectors)  # type: ignore[union-attr]
            waveform_model = orchestration_config.signal.waveform_model  # type: ignore[union-attr]
            waveform_arguments = orchestration_config.signal.waveform_arguments  # type: ignore[union-attr]
            waveform_options = orchestration_config.signal.waveform_options  # type: ignore[union-attr]
            signal_parameters = orchestration_config.signal.parameters  # type: ignore[union-attr]
            minimum_frequency = orchestration_config.signal.minimum_frequency  # type: ignore[union-attr]
            effects = orchestration_config.signal.effects.to_projection_effects()  # type: ignore[union-attr]
            if orchestration_config.noise is None:
                noise_arguments["detectors"] = resolved_detectors

        if orchestration_config.noise is not None:
            noise_adapter = cls._instantiate_noise_adapter(orchestration_config.noise)

        return cls(
            population_events=population_events,
            population_metadata=population_metadata,
            source_type=source_type,
            source_detector_specs=source_detector_specs,
            detector_network=detector_network,
            detector_resolution=detector_resolution,
            waveform_model=waveform_model,
            waveform_arguments=waveform_arguments,
            waveform_options=waveform_options,
            signal_parameters=signal_parameters,
            detectors=resolved_detectors,
            duration=timing["duration"],
            sampling_frequency=sampling_frequency,
            start_time=timing["start_time"],
            max_samples=int(timing["max_samples"]),
            minimum_frequency=minimum_frequency,
            segment_gap=timing["segment_gap"],
            effects=effects,
            noise_arguments=noise_arguments,
            orchestration_config=orchestration_config,
            population_seed=population_seed,
            signal_adapter=signal_adapter,
            substituted_waveform_backend=substituted_waveform_backend,
            noise_adapter=noise_adapter,
        )

    @classmethod
    def _resolve_detectors_and_noise_args(
        cls,
        orchestration_config: OrchestrationConfig,
        global_args: dict[str, Any],
    ) -> tuple[dict[str, Any], Network | None, dict[str, Any], list[str]]:
        """Resolve noise arguments and detector lists for all active adapters."""
        has_noise = orchestration_config.noise is not None
        has_signal = orchestration_config.signal is not None

        noise_arguments: dict[str, Any] = (
            _normalize_keys(orchestration_config.noise.arguments)  # type: ignore[union-attr]
            if has_noise
            else {}
        )
        if has_noise and orchestration_config.noise.backend is None:  # type: ignore[union-attr]
            # Checked again here because a config object can be changed after it was loaded.
            check_default_noise_arguments(orchestration_config.noise.arguments)  # type: ignore[union-attr]
        if global_args.get("seed") is not None:
            noise_arguments.setdefault("seed", int(global_args["seed"]))

        detector_network: Network | None = None
        detector_resolution: dict[str, Any] = {}
        resolved_detectors: list[str] = []

        if has_signal:
            detector_network, detector_resolution = cls._resolve_detector_network(
                orchestration_config.signal.detectors  # type: ignore[union-attr]
            )
            resolved_detectors = cls._network_detector_names(detector_network)

        if has_noise:
            if "detectors" in noise_arguments:
                noise_network, _ = cls._resolve_detector_network(noise_arguments["detectors"])
                noise_arguments["detectors"] = cls._network_detector_names(noise_network)
                if not has_signal:
                    resolved_detectors = noise_arguments["detectors"]
            elif has_signal:
                noise_arguments["detectors"] = resolved_detectors
            else:
                raise ValueError(
                    "noise orchestration without a signal section must specify detectors under noise.arguments.detectors"
                )

        return noise_arguments, detector_network, detector_resolution, resolved_detectors

    @classmethod
    def draw_events(cls, population_config: Any, seed: int) -> list[dict[str, Any]]:
        """Draw the population of a run with this seed, in the order the run takes its events."""
        return cls._build_population_context(population_config, derive_seed(seed, "population"))[0]

    @classmethod
    def _build_population_context(
        cls,
        population_config: Any,
        population_seed: int | None,
    ) -> tuple[list[dict[str, Any]], dict[str, Any], str]:
        """Materialise population events and return (events, metadata, source_type)."""
        population_backend = cls._instantiate_population_backend(population_config)
        population_adapter = PopulationAdapter.from_backend(
            population_backend,
            n_samples=population_config.n_samples,
            **({"seed": population_seed} if population_seed is not None else {}),
        )
        population_events = list(population_adapter.iter_event_parameters())
        sort_key = population_config.sort_by
        if sort_key and population_events:
            missing = [sort_key not in event for event in population_events]
            explicit = "sort_by" in getattr(population_config, "model_fields_set", set())
            source_type = (population_config.source_type or "").lower()
            if all(missing) and not explicit and source_type == "cw":
                # The default key is `coa_time`, which only compact-binary catalogues carry. A
                # continuous-wave catalogue has no coalescence time and no ordering that means
                # anything -- every source contributes to every segment -- so the file's own order
                # stands.
                #
                # Gated on the source type, not merely on the key being absent everywhere. Without
                # that gate a compact-binary catalogue that lost its `coa_time` column, to a header
                # typo say, would stop raising and start running unsorted: the per-event loop never
                # breaks when `coa_time` is None, so every event would land in the first segment
                # and the output would look entirely reasonable with every coalescence time wrong.
                sort_key = None
            elif any(missing):
                raise ValueError(f"Population event ordering key '{sort_key}' is missing from one or more events.")
        if sort_key and population_events:
            population_events.sort(key=lambda event: event[sort_key])
        return population_events, population_adapter.metadata, population_adapter.source_type

    @staticmethod
    def _instantiate_population_backend(population_config) -> GWPopSimulator:
        backend_arguments = dict(population_config.arguments)
        if population_config.source_type is not None:
            backend_arguments.setdefault("source_type", population_config.source_type)

        return instantiate_backend(
            "population",
            population_config.backend,
            init_kwargs=backend_arguments,
        )

    @staticmethod
    def _instantiate_signal_adapter(
        signal_config,
        *,
        source_type: str,
        detector_network: Network,
        duration: float,
    ) -> tuple[SignalAdapter, str | None]:
        """Return the adapter and the backend name substituted for it, if any."""
        substituted: str | None = None
        backend_name = signal_config.backend or source_type
        backend_class = resolve_backend_class("signal", backend_name)
        backend_arguments = _normalize_keys(dict(signal_config.arguments))
        if source_type == "sgwb":
            backend_arguments.setdefault("duration", duration)

        # `waveform-backend` names a library; the simulator wants an instance. Resolved here so an
        # unknown name is reported against the setting, rather than reaching WaveformFactory as a
        # string and failing as an AttributeError about `str`.
        #
        # Arguments alone are enough to require this. Gating on the name would silently discard
        # `waveform-backend-arguments` from a config that only tunes the default library --
        # `f_ref` on LAL, say -- while the run metadata still recorded them as applied. So when
        # arguments are given without a name, the default is constructed explicitly; that is the
        # same class WaveformFactory would have built for itself, so nothing else changes.
        #
        # `is not None` rather than a truth test, so an empty configured name reaches the
        # resolver and is rejected there instead of being treated as absent.
        waveform_backend_name = getattr(signal_config, "waveform_backend", None)
        waveform_backend_arguments = _normalize_keys(dict(signal_config.waveform_backend_arguments))

        # `execution: batched` always generates with ripple -- `_batched_waveform_backend` refuses
        # any other library rather than substituting one. So when a batched config names no backend,
        # the adapter must be built on ripple too, or the *placement queries* answer for a LAL buffer
        # while generation produces a ripple one.
        #
        # That mismatch deletes signal, and not hypothetically. The two libraries round buffer
        # lengths onto different grids, so which tail is longer flips with mass and cutoff: measured
        # across 24 mass/cutoff combinations, 9 have ripple's tail longer than LAL's -- 1.4+1.35 at
        # 5 Hz answers 819.20 s against a generated 934.17 s, so an event up to 115 s of whose
        # content lands inside the segment is reported finished and skipped. Low cutoffs and low
        # masses are exactly the ET regime. Aligning the two here removes the whole class rather
        # than relying on which way the rounding happens to fall.
        batched = str(getattr(signal_config, "execution", "per-event")) == "batched"
        if waveform_backend_name is None and batched:
            # Not eager: a reviewer showed that instantiating ripple here breaks every caller that
            # only wants to *construct* an orchestrator without the [jax] extra -- config
            # validation, stubbed placement, the tests that pass waveform_backend=None -- and worse,
            # it masks a real configuration error behind "rippleGW is not installed".
            #
            # Falling back is safe precisely where it applies: without ripple the batched path
            # cannot generate at all, so no placement decision it might get wrong is ever acted on,
            # and generation raises the actionable install error instead of this one.
            try:
                backend_arguments["waveform_backend"] = instantiate_backend(
                    "waveform", "ripple", init_kwargs=waveform_backend_arguments
                )
                waveform_backend_name = "ripple"
                substituted = "ripple"
            except ImportError:
                # Construction still succeeds -- one reviewer showed that raising here breaks config
                # validation, stubbed placement and every caller that only builds an orchestrator.
                # But it must not proceed silently either: another reviewer then showed that a
                # LAL-backed adapter answers placement, skips an event ripple would still be
                # producing, and advances `population_index` -- and because the batched path returns
                # early on an empty batch, generation never runs and the install error never
                # surfaces. The event is consumed, never generated, and nothing is reported.
                #
                # So the failure is deferred to the first placement query instead of being dropped:
                # constructing is harmless, asking a question whose answer would be wrong is not.
                substituted = _RIPPLE_UNAVAILABLE
                logger.debug("ripple is unavailable; placement queries will refuse rather than answer.")

        if waveform_backend_name is not None or waveform_backend_arguments:
            backend_arguments["waveform_backend"] = instantiate_backend(
                "waveform",
                waveform_backend_name if waveform_backend_name is not None else _default_waveform_backend_name(),
                init_kwargs=waveform_backend_arguments,
            )
        # `projection-backend` reaches gwmock-signal as a constructor argument, and only when the
        # user set it. Passing the default explicitly would be a behaviour change rather than a
        # no-op: each simulator picks its own -- the host path for compact binaries, the device
        # path for continuous waves, where projection is 99% of a segment -- and forwarding
        # "numpy" everywhere would silently take the second one off it.
        projection_backend = getattr(signal_config, "projection_backend", None)
        if projection_backend is not None:
            require_backend_accepts_projection_backend(backend_class, projection_backend)
            backend_arguments["projection_backend"] = projection_backend

        backend_instance = SignalAdapter.instantiate_backend(
            backend_class,
            waveform_model=signal_config.waveform_model,
            backend_arguments=backend_arguments,
        )
        validate_backend("signal", backend_name, backend_class, backend_instance)
        adapter = SignalAdapter.from_backend(
            source_type=source_type,
            backend=backend_instance,
            network=detector_network,
        )
        return adapter, substituted

    @staticmethod
    def _instantiate_noise_adapter(noise_config) -> NoiseAdapter:
        if noise_config.backend is None:
            return NoiseAdapter.from_backend()
        backend_instance = instantiate_backend(
            "noise",
            noise_config.backend,
            init_kwargs=dict(noise_config.arguments),
        )
        return NoiseAdapter.from_backend(backend_instance)

    @property
    def state(self) -> dict[str, Any]:
        """The state to continue from; for a part it names the split its segments belong to."""
        state = Simulator.state.__get__(self)
        return state if self.part is None else {**state, "split_sha256": self._part_plan().split_sha256}

    @state.setter
    def state(self, state: dict[str, Any]) -> None:
        if self.part is not None:
            state = dict(state)
            if state.pop("split_sha256", None) != self._part_plan().split_sha256:
                raise ValueError(
                    "This part was saved by a version of gwmock or gwmock-signal that divided the run among the "
                    "parts differently, so its frames are not the ones this version would continue with. Use the "
                    "version that wrote it, or run every part of the stream again with this one, passing "
                    "--ignore-checkpoint and --overwrite."
                )
        Simulator.state.__set__(self, state)

    @property
    def metadata(self) -> dict[str, Any]:
        """Return orchestration metadata for reproducibility."""
        signal_segment_seed = self._signal_segment_seed()
        layout = self.segment_layout
        return {
            **super().metadata,
            "orchestration": {
                "source_type": self._source_type,
                "population_events_total": len(self._population_events),
                # "Remaining" counts events still to be consumed, which only means something for a
                # source consumed once. Every continuous-wave source is present in every segment,
                # so nothing is ever consumed and the count would read as the full catalogue
                # forever -- true but misleading. Reported as null there instead.
                "population_events_remaining": (
                    None
                    if self._source_type == "cw"
                    else (len(self._population_events) if self.part is None else len(self._part_plan().events))
                    - int(self.population_index)
                ),
                "population": {
                    "metadata": self._population_metadata,
                    "seed": self._population_seed,
                },
                "signal": {
                    "waveform_model": self.waveform_model,
                    # Which library generated the polarizations. Recorded because it changes the
                    # data: the same approximant from LAL and from ripple agree closely but not
                    # exactly, so without this two runs with materially different strain would
                    # carry identical provenance. Read from the config rather than stored
                    # separately, to keep one source of truth. ``None`` means none was requested
                    # *and* none was substituted, so gwmock-signal's own default (LAL) applied.
                    #
                    # A batched config naming no backend is such a substitution: the adapter is
                    # built on ripple, because that is what `execution: batched` generates with.
                    # Reading the raw key here would record ``None`` for a run that used ripple, so
                    # provenance and replay would name a different library than the one that
                    # produced the data -- and the note above is exactly why that matters.
                    "waveform_backend": self._effective_waveform_backend(),
                    "waveform_backend_arguments": self._configured_waveform_backend_arguments(),
                    "waveform_arguments": self.waveform_arguments,
                    "waveform_options": self.waveform_options,
                    "parameters": self.signal_parameters,
                    "minimum_frequency": self.minimum_frequency,
                    # Every projection effect, resolved, rather than only the configured ones: the
                    # defaults are gwmock-signal's and have changed before, so a record that left
                    # them implicit would not say which physics produced the data.
                    "effects": asdict(self.effects),
                    "detector_specs": list(self._source_detector_specs),
                    "detectors": self.detectors,
                    "network_resolution": self._detector_resolution,
                    "segment_seed": signal_segment_seed,
                    "injections": self._flag_observing_injections(self._segment_injections()),
                    # Catalogue events this batch consumed that lie wholly inside a segment gap, so
                    # they appear in no frame this run writes. Named alongside `injections` because
                    # it is the same kind of answer -- which signals are where -- and it is
                    # withheld from a released file by the same sanitiser.
                    "gap_excluded_injections": list(self._gap_excluded_events),
                    # Content of a carried-forward signal that the gap before this segment
                    # swallowed: the samples are written nowhere, and the rest of the signal is
                    # still placed at its true GPS time in this segment.
                    "gap_discarded_injections": list(getattr(self, "gap_discarded", [])),
                },
                "noise": {
                    "arguments": self.noise_arguments,
                    "stream_seed": self._noise_stream_seed(),
                    "state_model": "gwmock consumes one shared gwmock_noise.open_stream() iterator across batches.",
                    # The per-event glitch truth for this batch, and what its columns mean.
                    # `glitches` under `arguments` above is the configuration -- which models at
                    # which rates -- and this is what those models actually injected.
                    #
                    # Spelled `glitch_injections` here and in `noise.glitch_injections`, the same
                    # name at both depths, because that is the name a released file's sanitiser
                    # strips: this blob is copied verbatim into the record, so a second spelling
                    # would be a second copy of the truth that the strip did not reach -- which is
                    # exactly how the signal parameters once leaked.
                    "glitch_injections": self._flag_observing_glitches(list(self._batch_glitches)),
                    "glitch_catalogue": (
                        None if self.noise_adapter is None else self.noise_adapter.glitch_catalogue_description()
                    ),
                },
                "duty_cycle": None if self.duty_cycle is None else self.duty_cycle.metadata(),
                "segment_seeds": self.segment_seeds(),
                # The layout this batch's epoch comes from, recorded so a released frame set says
                # what its own discontinuity is rather than leaving a consumer to infer it from
                # the file names. `span` is `total-duration`; `analysed_livetime` is what the
                # frames actually cover, and the two differ by the gaps.
                "segment_layout": {
                    "run_start_time": layout.start_time,
                    "segment_index": int(self.counter),
                    "duration": layout.duration,
                    "segment_gap": layout.gap,
                    "n_segments": layout.count,
                    "span": layout.span,
                    "analysed_livetime": layout.livetime,
                    # Which axis a `noise.arguments.psd_schedule` offset is measured along. Always
                    # GPS, and recorded rather than left implicit because the stateful stream
                    # underneath measures in samples produced: gwmock generates each gap's samples
                    # and discards them so that the two agree. A consumer reading this key knows
                    # the schedule it sees was interpolated against elapsed GPS, gaps included.
                    "psd_schedule_time_axis": "gps",
                },
            },
        }

    def _configured_waveform_backend(self) -> str | None:
        """Return the requested waveform-backend name, or ``None`` if the default applied."""
        signal_config = self.orchestration_config.signal
        return None if signal_config is None else getattr(signal_config, "waveform_backend", None)

    def _effective_waveform_backend(self) -> str | None:
        """Return the waveform library this run actually used, not the one the config named.

        The two differ in exactly one case, and it is a case provenance must not misreport: a
        batched config naming no backend is built on ripple, because ``execution: batched``
        generates with ripple and the placement queries have to describe the buffer generation will
        produce. Recording the raw key would file such a run under the default library.

        Returns:
            The backend name, or ``None`` when none was requested and none was substituted.
        """
        configured = self._configured_waveform_backend()
        if configured is not None:
            return configured
        if self._substituted_waveform_backend == _RIPPLE_UNAVAILABLE:
            # Nothing was substituted, and nothing generated either -- such a run cannot get past
            # its first placement query. Reporting the sentinel as a library name would be worse
            # than reporting the truth, which is that the default applied.
            return None
        # Recorded by the code that made the substitution rather than recovered from the adapter.
        # The first version of this walked `_backend._waveform_factory` looking for a RippleBackend,
        # guessed the attribute name wrong, and silently returned None for every run -- reporting
        # the library correctly only by accident. Two private attributes across a package boundary
        # is what this codebase warns about elsewhere, and this is why.
        return self._substituted_waveform_backend

    def _configured_waveform_backend_arguments(self) -> dict[str, Any]:
        """Return the waveform-backend constructor arguments, empty when none were given."""
        signal_config = self.orchestration_config.signal
        if signal_config is None:
            return {}
        return dict(getattr(signal_config, "waveform_backend_arguments", {}) or {})

    def resolved_config(self) -> dict[str, Any]:
        """Return runtime-resolved config overrides, shaped like OrchestrationConfig.

        Aggregates each sub-adapter's ``resolved_config()`` (only noise today)
        into an ``OrchestrationConfig``-shaped fragment — e.g.
        ``{"noise": {"arguments": {"glitches": [...]}}}`` — that a caller deep-
        merges over the input config to obtain a fully-resolved, replayable
        config. Returns an empty mapping when nothing needed resolving, so
        callers can skip writing a resolved layer for a purely parametric run.
        """
        resolved: dict[str, Any] = {}
        noise_resolved = self.noise_adapter.resolved_config() if self.noise_adapter is not None else {}
        if noise_resolved:
            resolved["noise"] = {"arguments": noise_resolved}
        return resolved

    def set_batch_context(
        self,
        *,
        batch: Any,
        output_directory: Path,
        overwrite: bool,
        before_writing: Callable[[Iterable[Path]], None] | None = None,
    ) -> None:
        """Resolve per-batch output directories and runtime arguments."""
        if batch.simulator_config.signal is not None:
            signal_output = batch.simulator_config.signal.output
            self._active_signal_output_directory = self._resolve_output_directory(
                output_directory,
                signal_output.output_directory,
                fallback_subdir="signal",
            )
        if batch.simulator_config.noise is not None:
            noise_output = batch.simulator_config.noise.output
            self._active_noise_output_directory = self._resolve_output_directory(
                output_directory,
                noise_output.output_directory,
                fallback_subdir="noise",
            )
            noise_detectors = list(self.noise_arguments.get("detectors", []))
            proxy = _NoiseTemplateProxy(self, noise_detectors)
            self._active_noise_output_arguments = expand_template_variables(noise_output.arguments or {}, proxy)
            self._active_noise_file_name = noise_output.file_name
        duty_cycle_config = getattr(batch.simulator_config, "duty_cycle", None)
        if duty_cycle_config is not None:
            self._active_duty_cycle_output_directory = self._resolve_output_directory(
                output_directory,
                duty_cycle_config.output.output_directory,
                fallback_subdir="duty-cycle",
            )
            self._active_duty_cycle_output = duty_cycle_config.output
        self._active_overwrite = overwrite
        self._active_before_writing = before_writing

    def before_writing(self, files: Iterable[Path]) -> None:
        """Name the files about to be written to whoever asked for it, who may refuse them."""
        if self._active_before_writing is not None:
            self._active_before_writing(files)

    def simulate(self) -> AdapterOrchestrationResult:
        """Generate signal and/or noise for the current batch depending on active adapters."""
        if self.duty_cycle is not None:
            # Before anything is written, so a refused batch leaves no strain behind.
            self._check_duty_cycle_outputs()
        if self.part is not None:
            self._carry_into_part()
        signal_segment: TimeSeries | None = TimeSeriesMixin.simulate(self) if self.signal_adapter is not None else None
        noise_result = self._run_noise_batch() if self.noise_adapter is not None else None
        result = AdapterOrchestrationResult(signal_segment=signal_segment, noise_result=noise_result)
        if self.duty_cycle is not None:
            result.duty_cycle_paths = self._write_duty_cycle_batch()
            result.duty_cycle_segment_paths = self._write_duty_cycle_segments()
        return result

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

    def _simulate(self) -> TimeSeriesList:
        """Generate signal chunks for the current segment from population events."""
        return TimeSeriesList(list(self._new_chunks()))

    def _new_chunks(self) -> Iterable[TimeSeries]:
        """Generate this segment's signal chunks, one event at a time where generation allows it.

        The per-event path is a generator, so :meth:`~gwmock.mixin.time_series.TimeSeriesMixin.simulate`
        places each event -- and spills its tail -- before the next is generated. The batched,
        stationary and continuous-wave paths produce their chunks together and return them as a list.

        Returns:
            The chunks, in generation order.
        """
        # Ahead of the general check, which would otherwise answer a continuous-wave request for
        # the batched path by complaining that `signal.arguments` would be ignored. True, but not
        # the reason: the batched entry point generates coalescences from a catalogue of events,
        # and a continuous wave is not one. The specific message is the useful one.
        if self._source_type == "cw" and self._execution_mode() == "batched":
            raise DeterministicRefusalError(
                "execution: batched is not available for continuous waves. The batched entry point "
                "generates compact-binary events from a catalogue of coalescences; a continuous "
                "wave has no coalescence and is present in every segment. Use execution: per-event, "
                "which is the default."
            )
        self._require_configuration_supported()
        # Rebuilt per batch, and here rather than in `update_state` so a batch retried after a
        # failure records each excluded event once instead of appending to the previous attempt.
        self._gap_excluded_events = []

        if not self._population_events and self._source_type == "sgwb":
            return self._simulate_stationary_signal_segment()

        # Continuous waves fit neither branch above. They are stationary -- on for the whole run,
        # with no coalescence time and no spill-over into later segments -- but unlike a stochastic
        # background they have discrete sources, a catalogue of pulsars that must all be summed
        # into every segment. So the events are *not* consumed as the per-event loop consumes them:
        # `population_index` never advances, because every pulsar contributes to every segment.
        if self._source_type == "cw":
            return self._simulate_continuous_wave_segment()

        self._warn_if_no_event_reaches_the_run()

        if self._execution_mode() == "batched":
            if self.windowed_event_ids:
                # Restored from a per-event run: only the per-event loop generates the rest of these events, and
                # the batched path would leave them out of every later segment without a word.
                raise DeterministicRefusalError(
                    f"events {list(self.windowed_event_ids)} are being generated one segment at a time, which "
                    "only the per-event execution continues; resume this run with execution: per-event"
                )
            return self._simulate_batched_segment()
        return self._per_event_chunks()

    def _per_event_chunks(self) -> Iterator[TimeSeries]:
        """Yield this segment's chunks one event at a time, consuming each event as it is generated.

        Yields:
            Each generated event's chunk, in placement order.
        """
        self._batch_injections = []
        order = self._placement_order()
        grid = SamplingGrid(
            float(getattr(self.start_time, "value", self.start_time)), float(self.sampling_frequency.value)
        )
        # The events claimed in earlier segments that are generated one segment at a time: this segment's
        # window of each, first and in the order they were claimed, as carried tails are placed first.
        continuing = []
        for event_id in list(self.windowed_event_ids):
            parameters = dict(self._population_events[int(event_id)])
            if self._event_ended_before_segment_start(parameters):
                continue
            yield from self._windowed_chunks(int(event_id), parameters, grid)
            if self._event_continues_past_segment_end(parameters):
                continuing.append(int(event_id))
        self.windowed_event_ids = continuing
        while self.population_index < len(order):
            # `population_index` counts events consumed, and `order` turns that into the catalogue
            # position -- which is also the event id, so provenance keeps naming events by their
            # place in the loaded catalogue rather than by the order generation happened to take.
            event_id = int(order[int(self.population_index)])
            parameters = dict(self._population_events[event_id])
            if self._carrying and not self._event_starts_before_segment_end(parameters):
                break  # before the gap: the part's own first segment records the events inside it
            gap = self._gap_excluding_event(parameters)
            if gap is not None:
                # Consumed without being generated, and recorded: the run writes no frame covering
                # this signal, and a signal that is simply absent from every frame with nothing
                # said about it is indistinguishable from one the run failed to produce.
                self._record_gap_excluded_event(event_id, parameters, gap)
                self.population_index = cast(int, self.population_index) + 1
                continue
            if self._event_ended_before_segment_start(parameters):
                # Consumed without being generated, the same as in `_events_for_this_segment`, and
                # stepped over rather than breaking so the events behind it are still reached.
                self.population_index = cast(int, self.population_index) + 1
                continue
            if not self._event_starts_before_segment_end(parameters):
                break
            if self._needs_window(event_id, parameters):
                # Generated in windows: this segment's now, and every later segment it reaches
                # its own, from `windowed_event_ids` above.
                window = self._windowed_chunks(event_id, parameters, grid)
                self._batch_injections.append({"event_id": event_id, "parameters": dict(parameters)})
                self.population_index = cast(int, self.population_index) + 1
                if self._event_continues_past_segment_end(parameters):
                    self.windowed_event_ids = [*self.windowed_event_ids, event_id]
                yield from window
                continue
            strain = self.signal_adapter.simulate(
                parameters,
                sampling_frequency=float(self.sampling_frequency.value),
                minimum_frequency=self.minimum_frequency,
                waveform_arguments=self.waveform_arguments,
                waveform_options=self.waveform_options,
                effects=self.effects,
                # Projected onto this segment's lattice, as the batched path's `output_grid` is, so the
                # chunk is added by whole samples. Placed off it, a chunk is resampled a second time,
                # and that cannot reproduce what the polarizations' band-limited interpolant puts past
                # the ends of the projected buffer.
                output_grid=grid,
            )
            # `event_id` alongside the parameters, and both survive onto a tail, so a chunk that
            # crosses a segment boundary can still be attributed to its event in the next segment.
            strain.metadata.update({"injection_parameters": dict(parameters), "event_id": event_id})
            self._batch_injections.append({"event_id": event_id, "parameters": dict(parameters)})
            self.population_index = cast(int, self.population_index) + 1
            yield strain
            if strain.start_time >= self.end_time:
                break

    def _needs_window(self, event_id: int, parameters: Mapping[str, Any]) -> bool:
        """Return whether the signal adapter generates this event one segment at a time (see ``windowed_event_ids``).

        The adapter is told how long a segment is, so it can also choose windows for an event of hours, which it could
        generate whole at a higher cost.

        Without Earth rotation an event is always generated whole: the antenna pattern is fixed, so a buffer of
        any length is projected in one call, and a window is projected with Earth rotation only. The adapter is then
        asked only whether the event is too long to generate whole. One it would window, or raises about, is reported
        (:meth:`_warn_whole_long_event`), since its whole buffer may be too large to generate.

        Raises:
            DeterministicRefusalError: If the adapter refuses the event: one too long to generate whole, of a
                model that cannot be generated in windows, fails every retry the same way.
        """
        query = getattr(self.signal_adapter, "needs_window", None)
        if query is None:
            return False
        try:
            needs_window = bool(
                query(
                    parameters,
                    sampling_frequency=float(self.sampling_frequency.value),
                    minimum_frequency=self.minimum_frequency,
                    waveform_arguments=self._placement_waveform_arguments(),
                    waveform_options=self.waveform_options,
                    window_duration=float(self.duration.value) if self.effects.earth_rotation else None,
                )
            )
        except Exception as exc:
            if not self.effects.earth_rotation:
                # Generated whole whatever the adapter says, as before it was asked. A backend says an event is
                # too long to generate whole, of a model it cannot window, by raising: that is reported too, with
                # its reason, which names what would let the event be windowed.
                self._warn_whole_long_event(event_id, parameters, reason=f"{type(exc).__name__}: {exc}")
                return False
            if isinstance(exc, (ValueError, TypeError)):
                raise DeterministicRefusalError(f"{type(exc).__name__}: {exc}") from exc
            raise
        if needs_window and not self.effects.earth_rotation:
            self._warn_whole_long_event(event_id, parameters)
            return False
        return needs_window

    def _warn_whole_long_event(self, event_id: int, parameters: Mapping[str, Any], reason: str | None = None) -> None:
        """Warn that an event the adapter would window, or refused to window, is generated whole without Earth rotation.

        Its buffer is generated and projected in one call, which for an event lasting days is billions of samples
        per polarization. The event is still generated: one modestly over the limit fits in memory, and the
        warning changes nothing in the output.

        Args:
            event_id: The event's catalogue position.
            parameters: The event's source parameters.
            reason: The adapter's error when it raised instead of answering, or None when it said the event needs
                a window.
        """
        lead = self._pre_coalescence_duration(parameters)
        tail = self._post_coalescence_duration(parameters)
        sampling_frequency = float(self.sampling_frequency.value)
        if lead is None or tail is None:
            length = "of unknown length"
        else:
            duration = float(lead) + float(tail)
            length = (
                f"{duration:.6g} s long ({duration * sampling_frequency:.3g} samples per polarization at "
                f"{sampling_frequency:g} Hz)"
            )
        if reason is None:
            logger.warning(
                "Event %d (coa_time %s) is longer than the signal backend projects in one piece: its waveform "
                "buffer is %s. With effects: earth-rotation off it is generated whole, in one projection, which "
                "may not fit in memory. Set orchestration.signal.effects.earth-rotation: true to generate it one "
                "segment at a time.",
                event_id,
                parameters.get("coa_time"),
                length,
            )
        else:
            logger.warning(
                "Event %d (coa_time %s): the signal backend did not say whether it can be generated whole (%s). Its "
                "waveform buffer is %s. With effects: earth-rotation off it is generated whole, in one projection, "
                "which for a buffer longer than the backend projects in one piece may not fit in memory; a time "
                "window needs orchestration.signal.effects.earth-rotation: true and what the backend's message asks.",
                event_id,
                parameters.get("coa_time"),
                reason,
                length,
            )

    def _event_continues_past_segment_end(self, parameters: Mapping[str, Any]) -> bool:
        """Return whether this event's waveform has samples after the current segment ends.

        An unknown tail continues: the event is then generated for one segment more than it reaches, which
        costs a window of zeros and never drops signal.
        """
        tail = self._post_coalescence_duration(parameters)
        end_time_value = float(getattr(self.end_time, "value", self.end_time))
        return tail is None or float(parameters["coa_time"]) + float(tail) >= end_time_value

    def _windowed_chunks(
        self, event_id: int, parameters: Mapping[str, Any], grid: SamplingGrid
    ) -> tuple[TimeSeries, ...]:
        """The current segment's window of an event that is generated in windows, or nothing for a segment thrown away.

        A part throws away the segments it repeats from before its own (:meth:`_carry_into_part`), and a window leaves
        nothing for a later segment.
        """
        return () if self._carrying else (self._windowed_chunk(event_id, parameters, grid),)

    def _windowed_chunk(self, event_id: int, parameters: Mapping[str, Any], grid: SamplingGrid) -> TimeSeries:
        """Generate the current segment's window of an event that is generated in windows.

        The chunk covers the segment exactly, on its lattice, so it is added by whole samples and carries
        no tail. In a run with segment gaps, the part of such an event inside a gap is never generated.
        """
        start = float(getattr(self.start_time, "value", self.start_time))
        end = float(getattr(self.end_time, "value", self.end_time))
        strain = self.signal_adapter.simulate(
            parameters,
            sampling_frequency=float(self.sampling_frequency.value),
            minimum_frequency=self.minimum_frequency,
            waveform_arguments=self.waveform_arguments,
            waveform_options=self.waveform_options,
            effects=self.effects,
            output_grid=grid,
            window=(start, end),
        )
        # The producer counts the window's samples from GPS times, and at a GPS epoch near 1e9 an end that
        # float64 cannot hold exactly can round up by one sample (start + 0.2 s at 4000 Hz gives 801). Trimmed
        # by index to the segment's own count, so that sample is never carried into the next segment beside
        # the window that holds it. The count is the segment buffer's own (`segment_sample_count`), which for a
        # duration that is not a whole number of samples is not the rounded GPS interval.
        n_samples = self.segment_sample_count
        if strain.shape[1] > n_samples:
            trimmed = TimeSeries(
                np.stack([np.asarray(channel.data)[:n_samples] for channel in strain]),
                start_time=strain.start_time,
                sampling_frequency=strain.sampling_frequency,
            )
            trimmed.channels = list(strain.channels)
            trimmed.metadata = dict(strain.metadata)
            strain = trimmed
        strain.metadata.update({"injection_parameters": dict(parameters), "event_id": event_id})
        return strain

    def _warn_if_no_event_reaches_the_run(self) -> None:
        """Warn, once per orchestrator, when no event of the population reaches the requested span.

        A run whose span misses every event writes signal files holding only zeros and otherwise
        looks like a success -- the usual cause is shortening ``duration`` without moving
        ``start-time`` to bracket an event. The warning names the span and the nearest event, so
        the fix is obvious. It is a warning rather than an error, because a span with no events is
        also what a long population sliced into per-day jobs legitimately produces for a quiet day.

        An event reaches the span when its waveform does: its coalescence time lies in it, or its
        inspiral (``coa_time - lead``) or tail (``coa_time + tail``) crosses into it. Only the
        nearest event on each side is queried, so the check costs two queries however long the
        catalogue is. An unknown lead or tail counts as zero here, which is how placement treats an
        unknown lead too.
        """
        if self._empty_span_checked:
            return
        self._empty_span_checked = True
        coa_times = sorted(
            float(event["coa_time"]) for event in self._population_events if event.get("coa_time") is not None
        )
        if not coa_times or len(coa_times) != len(self._population_events):
            # No catalogue, or sources without a coalescence time, which belong to every segment.
            return
        layout = self.segment_layout
        run_start, run_end = layout.start_time, layout.end_time
        before = [coa for coa in coa_times if coa < run_start]
        after = [coa for coa in coa_times if coa >= run_end]
        if len(before) + len(after) < len(coa_times):
            return
        events_by_coa = {float(event["coa_time"]): event for event in self._population_events}
        if after:
            lead = self._pre_coalescence_duration(events_by_coa[after[0]]) or 0.0
            if after[0] - float(lead) < run_end:
                return
        if before:
            tail = self._post_coalescence_duration(events_by_coa[before[-1]]) or 0.0
            if before[-1] + float(tail) > run_start:
                return
        nearest = min(
            [*before[-1:], *after[:1]],
            key=lambda coa: run_start - coa if coa < run_start else coa - run_end,
        )
        logger.warning(
            "No event of the population (%d event(s)) reaches the requested span [%s, %s): the "
            "nearest coalescence time is %s. The signal output of this run will hold only zeros. To "
            "shorten a run, move start-time so that the span brackets an event.",
            len(coa_times),
            run_start,
            run_end,
            nearest,
        )

    def _placement_waveform_arguments(self) -> dict[str, Any]:
        """Return the fixed waveform arguments the placement queries should be given.

        The batched path hands the keys in ``BATCHED_BACKEND_ARGUMENTS`` (``f_ref``) to the backend
        constructor rather than to each waveform call, so they are left out of the mapping the
        per-event queries see; passing them would make the backend refuse a setting the batched
        path does apply.

        Returns:
            ``waveform_arguments``, less the backend-constructor keys in batched execution.
        """
        if self._execution_mode() != "batched":
            return self.waveform_arguments
        from gwmock.signal.device_chunks import BATCHED_BACKEND_ARGUMENTS  # noqa: PLC0415

        return {key: value for key, value in self.waveform_arguments.items() if key not in BATCHED_BACKEND_ARGUMENTS}

    def _execution_mode(self) -> str:
        """Return how this segment's events should be generated."""
        signal_config = self.orchestration_config.signal
        return "per-event" if signal_config is None else str(getattr(signal_config, "execution", "per-event"))

    def _require_configuration_supported(self) -> None:
        """Check the signal settings against what the chosen execution path actually reads.

        Runs before any events are consumed: ``population_index`` is checkpointed state, so failing
        after advancing it would make a resumed run skip the events this call rejected. Runs once
        per orchestrator rather than once per segment, so a warning is not repeated for every
        segment of a long run.
        """
        if self._configuration_checked or self.orchestration_config.signal is None:
            return

        from gwmock.signal.execution_support import require_execution_supports_configuration  # noqa: PLC0415

        require_execution_supports_configuration(
            self.orchestration_config.signal, self._execution_mode(), self._source_type
        )
        # Only after it passes. `retry_with_backoff` re-runs a failed batch on this same instance
        # and restores `state`, which this flag is not part of -- so setting it first would let the
        # retry sail past a configuration the first attempt refused.
        self._configuration_checked = True

    def _placement_order(self) -> tuple[int, ...]:
        """Return catalogue positions ordered by when each event's waveform starts.

        The loops consume the catalogue in order and stop at the first event that does not belong to
        the current segment. That is only sound if "belongs" is a prefix property, and under the
        waveform-start rule it is not for a ``coa_time``-sorted catalogue: the lead varies with the
        source, roughly 3 s for a heavy binary black hole against ~100 s for a binary neutron star at
        a low cutoff. So a long-lead event can sit *after* a short-lead one whose waveform start has
        already crossed the boundary::

            segment [100, 116):
              coa=117 lead=10 -> start 107   belongs
              coa=118 lead= 1 -> start 117   stops the walk
              coa=119 lead=20 -> start  99   belongs, but is never reached

        The third event would then be generated a segment late and cropped -- the very loss this rule
        exists to prevent, reintroduced by catalogue ordering alone. Sorting by the placement key
        makes the prefix property hold again, which keeps ``population_index`` meaning "every event
        before this one is consumed" -- the invariant resume depends on.

        Stable, so events sharing a start keep their catalogue order, and events with no ``coa_time``
        sort first because they belong to every segment. The key is ``coa_time - lead``, with the lead
        taken as zero when unknown, matching the fallback in
        :meth:`_event_starts_before_segment_end`.

        Computed once. It costs one query per event, which is arithmetic over the conditioning
        settings rather than a generation -- orders of magnitude below the cost of generating the same
        event, which the run is about to pay anyway.

        Returns:
            Catalogue positions in consumption order.
        """
        if self.part is not None:
            return self._part_plan().events
        return self._full_placement_order()

    def _full_placement_order(self) -> tuple[int, ...]:
        """The placement order of the whole catalogue, whichever part of the run this is."""
        if self._placement_order_cache is None:
            self._placement_order_cache = tuple(sorted(range(len(self._population_events)), key=self._placement_key))
        return self._placement_order_cache

    def _part_plan(self) -> PartPlan:
        """The segments of this part, and the events that reach them.

        The run's segments are cut into ``count`` blocks of consecutive segments that hold about the same length of
        signal (:meth:`_part_bounds`), so every segment is written by one part. An event that reaches several parts
        belongs to all of them: each generates its windows of a signal generated a segment at a time, and one
        generated whole is generated again.

        Every part works this out from the whole catalogue, so all of them agree without talking to each other.
        """
        if self._part_plan_cache is not None:
            return self._part_plan_cache
        if self.part is None:
            raise ValueError("this run is not a part of a split stream")
        layout = self.segment_layout
        index = self.part.index
        epochs = self._written_epochs()
        starts: list[float] | None = None
        order: tuple[int, ...] = tuple(range(len(self._population_events)))
        if self._source_type != "cw":  # whose sources are present in every segment
            order = self._full_placement_order()
            starts = [self._placement_key(position) for position in order]
        bounds = self._part_bounds(order, starts, epochs)
        first, following = bounds[index - 1 : index + 1]
        carry_from = first
        if starts is not None:
            # What has ended with the segment before is not carried into this part.
            begin = layout.start_time if first == 0 else epochs[first - 1] + layout.duration
            end = epochs[following - 1] + layout.duration
            reaching = [
                (position, start)
                for position, start in zip(order, starts, strict=True)
                if start < end and not self._event_ended_before(self._population_events[position], begin)
            ]
            order = tuple(position for position, _ in reaching)
            if first > 0:
                carry_from = self._first_carried(reaching, epochs, first)
        self._part_plan_cache = PartPlan(
            events=order,
            first_segment=first,
            next_first_segment=following,
            carry_from=carry_from,
            split_sha256=hashlib.sha256(json.dumps(["segments", bounds]).encode()).hexdigest(),
        )
        return self._part_plan_cache

    def _first_carried(self, reaching: Sequence[tuple[int, float]], epochs: Sequence[float], first: int) -> int:
        """The segment from which to repeat the unsplit run, for a part that begins at segment *first*.

        That is where the unsplit run generates the earliest signal, of those generated whole, that lasts into the
        part. Signals generated a segment at a time are only noted, for which the segment before the part does.

        Args:
            reaching: The catalogue position and start of each event that reaches the part, in order of start.
            epochs: The start of every segment of the run.
            first: The part's first segment.

        Returns:
            The segment's index, or *first* if no signal is under way when the part begins.
        """
        duration = self.segment_layout.duration
        ends = [epoch + duration for epoch in epochs[:first]]
        carried = [(position, start) for position, start in reaching if start < ends[-1]]
        if not carried:
            return first
        windowed = self._execution_mode() == "per-event" and self.effects.earth_rotation
        for position, start in carried:
            if not (windowed and self._needs_window(position, self._population_events[position])):
                # The rule that claims an event for a segment: the first one ending after the event starts.
                return bisect_right(ends, start)
        return first - 1

    def _part_bounds(self, order: Sequence[int], starts: Sequence[float] | None, epochs: Sequence[float]) -> list[int]:
        """The first segment of every part, and the number of segments at the end.

        The time a segment takes to generate grows with the signal inside it, and a run can begin with days of signal
        under way or hold hours without any. The bounds are therefore placed on the running total of the seconds of
        signal inside the segments, each segment counted with its own duration besides, for the work of writing it.
        Each bound is the one nearest to its share, so a part exceeds the mean by at most the largest segment. The
        totals are rounded, so that a last bit does not settle a tie differently in each part.

        Where a length is unknown, and for continuous waves, the parts have equal numbers of segments.

        Args:
            order: Catalogue positions of the events.
            starts: When the signal of each of them starts, or None for continuous waves.
            epochs: The start of every segment of the run.

        Returns:
            One more bound than there are parts, always rising.

        Raises:
            DeterministicRefusalError: If there are more parts than segments.
        """
        count = cast(Any, self.part).count
        n_segments = len(epochs)
        if count > n_segments:
            raise DeterministicRefusalError(more_parts_than_segments(count, n_segments))
        equal = [index * n_segments // count for index in range(count + 1)]
        if starts is None:
            return equal
        tails = [self._post_coalescence_duration(self._population_events[position]) for position in order]
        times = [self._population_events[position].get("coa_time") for position in order]
        if None in tails or None in times:
            return equal
        begins = np.array(starts, dtype=float)
        lengths = np.maximum(np.array(times, dtype=float) + np.array(tails, dtype=float) - begins, 0.0)
        duration = self.segment_layout.duration

        def signal_before(gps_time: float) -> float:
            return float(np.clip(gps_time - begins, 0.0, lengths).sum())

        inside = (signal_before(epoch + duration) - signal_before(epoch) for epoch in epochs)
        costs = list(accumulate((duration + signal for signal in inside), initial=0.0))
        total = [round(cost / costs[-1] * 2**30) for cost in costs]
        bounds = [0]
        for index in range(1, count):
            share = index * total[-1]  # both sides times the number of parts
            after = bisect_left(total, share, key=lambda cost: cost * count)
            nearest = after - 1 if share - total[after - 1] * count < total[after] * count - share else after
            # Every part has a segment, also where one segment holds the share of several.
            bounds.append(min(max(nearest, bounds[-1] + 1), n_segments - (count - index)))
        return [*bounds, n_segments]

    def _carry_into_part(self) -> None:
        """Bring a part that has not begun to the state in which the unsplit run reaches its first segment.

        The segments from ``PartPlan.carry_from`` on are repeated with the events that last into the part, and
        thrown away: what they leave is the carried tails and the list of events generated a segment at a time.
        The part's frames are then the unsplit run's, to the last bit where events are generated one by one.
        """
        plan = self._part_plan()
        begun = self.population_index or self.windowed_event_ids or self.cached_data_chunks
        if self.counter != plan.first_segment or plan.carry_from == plan.first_segment or begun:
            return
        epochs = self._written_epochs()
        logger.info("Generating the signals that are under way when this part begins.")
        self._carrying = True
        try:
            for segment in range(plan.carry_from, plan.first_segment):
                self.counter, self.start_time = segment, Quantity(epochs[segment], unit="s")
                TimeSeriesMixin.simulate(self)
        finally:
            self._carrying = False
            self.counter = plan.first_segment
            self.start_time = Quantity(epochs[plan.first_segment], unit="s")

    def _written_epochs(self) -> list[float]:
        """The start time of every segment, added up as ``update_state`` does.

        With a duration such as 0.2 s, ``segment_layout.epoch`` differs from these in the last bits. A part must
        claim the same events for the same segments, and name its frames the same, as the unsplit run.
        """
        layout = self.segment_layout
        return list(accumulate(repeat(layout.stride, layout.count - 1), initial=layout.start_time))

    def begin_part(self) -> int:
        """Move a fresh run of a part to the first segment it writes.

        Returns:
            That segment's index.
        """
        first = self._part_plan().first_segment
        self.counter = first
        self.start_time = Quantity(self._written_epochs()[first], unit="s")
        return first

    def part_ends_with(self, segment_index: int) -> bool:
        """Whether *segment_index*, the segment last generated, is the part's last."""
        return segment_index + 1 >= self._part_plan().next_first_segment

    def part_record(self) -> dict[str, Any] | None:
        """What a metadata record says about the part, for the merge to check the set of parts by.

        Read after the batch's segment is generated. None for a run that is not a part.
        """
        if self.part is None:
            return None
        plan = self._part_plan()
        segment = int(self.counter)
        return {
            "index": self.part.index,
            "count": self.part.count,
            "n_events": len(plan.events),
            "segment": segment,
            "first_segment": plan.first_segment,
            "last": self.part_ends_with(segment),
            "population_sha256": self.events_digest,
            "split_sha256": plan.split_sha256,
            "file_name": cast(SignalConfig, self.orchestration_config.signal).output.file_name,
        }

    @cached_property
    def events_digest(self) -> str:
        """SHA-256 of every event of the whole population, by which two runs prove they drew the same one."""
        return digest_events(self._population_events)

    def _placement_key(self, position: int) -> float:
        """Return the time the event at *position* starts, for ordering consumption.

        Args:
            position: Index into the catalogue as loaded.

        Returns:
            The waveform's start time, or ``-inf`` for an event with no coalescence time, which
            belongs to every segment and so must never delay one.
        """
        parameters = self._population_events[position]
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return float("-inf")
        lead = self._pre_coalescence_duration(parameters)
        return float(coa_time) if lead is None else float(coa_time) - float(lead)

    def _event_starts_before_segment_end(self, parameters: Mapping[str, Any]) -> bool:
        """Return whether this event's *waveform* begins before the current segment ends.

        The segment boundary rule, in one place because two loops apply it -- the per-event loop and
        :meth:`_events_for_this_segment` -- and a run that switches between execution modes mid-way
        must not skip or repeat an event because the two disagreed.

        The rule is the waveform's start, not ``coa_time``. A compact binary's buffer begins seconds
        before coalescence, so an event whose ``coa_time`` lands just past a boundary has content
        belonging to the segment before it. Claiming that event by ``coa_time`` puts its buffer start
        outside the claiming segment, where injection crops it and it is gone: the earlier segments
        are already written. Claiming it by its start instead places the whole waveform, and the
        forward overflow already carried between segments delivers the rest.

        ``None`` from the query means *unknown*, and unknown falls back to the ``coa_time`` rule --
        the previous behaviour, whose loss is reported by
        :meth:`~gwmock.data.time_series.time_series.TimeSeries._report_content_before_segment`.
        Treating unknown as zero would be the same fallback while looking like an answer.

        The query is arithmetic over the conditioning settings rather than a generation, so it is
        cheap enough to ask per candidate event; it is not cached, and the cost is one query per
        event plus one per segment for the event that ends it.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Whether the event belongs to this segment. Events without a ``coa_time`` always do,
            which is how non-coalescing sources reach the loop unchanged.
        """
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return True
        end_time_value = float(getattr(self.end_time, "value", self.end_time))
        lead = self._pre_coalescence_duration(parameters)
        start_time_value = float(coa_time) if lead is None else float(coa_time) - float(lead)
        return start_time_value < end_time_value

    @property
    def signal_adapter(self):
        """The adapter answering placement queries and generating signals."""
        return self._signal_adapter

    @signal_adapter.setter
    def signal_adapter(self, adapter) -> None:
        """Replace the adapter, and stop claiming a substitution that described the old one.

        ``_substituted_waveform_backend`` records which library `from_config` built the adapter on.
        Replacing the adapter -- which tests do routinely, and which library callers may do --
        invalidates that: a reviewer showed the recorded value survived the swap, so provenance
        reported ripple while a LAL-backed stand-in answered every query. Clearing it makes the
        record describe nothing rather than describe the wrong thing, and a caller who knows better
        can set it explicitly.
        """
        self._signal_adapter = adapter
        signal_config = getattr(getattr(self, "orchestration_config", None), "signal", None)
        if signal_config is not None and hasattr(adapter, "ignore_population_columns"):
            adapter.ignore_population_columns(getattr(signal_config, "ignored_population_columns", ()) or ())
        if signal_config is not None and hasattr(adapter, "configure_reference_frequency"):
            adapter.configure_reference_frequency(self._configured_reference_frequency())
        if getattr(self, "_substituted_waveform_backend", None) is not None:
            self._substituted_waveform_backend = None

    def _placement_backend_can_answer(self) -> bool:
        """Whether the tail query describes the buffer this run will actually generate.

        A batched config with no ``waveform-backend`` needs ripple, because that is what it
        generates with. When ripple is missing the adapter is left on the default library, whose
        tail is shorter than ripple's at some masses and cutoffs -- so *acting* on that answer can
        skip an event ripple would still be producing.

        Only the skip is dangerous, so only the skip is withheld: the tail reports *unknown*, which
        by this module's standing rule claims the event rather than dropping it. The batch is then
        non-empty, generation runs, and ripple's own install error surfaces where it belongs.
        Refusing to answer at all was tried and was too broad -- it made every batched unit test and
        every construct-and-inspect caller raise, in an environment where nothing was going to
        generate anyway.

        Returns:
            Whether the answering backend is the one that will generate.
        """
        return self._substituted_waveform_backend != _RIPPLE_UNAVAILABLE

    def _event_ended_before_segment_start(self, parameters: Mapping[str, Any]) -> bool:
        """Return whether this event's waveform has finished before the current segment begins.

        The lower bound, and the reason it exists: :meth:`_event_starts_before_segment_end` is
        one-sided. In a sequential run that is invisible, because the earlier segments have already
        consumed the earlier events. In a run whose ``start-time`` is later than its population's
        first event -- resuming a campaign mid-catalogue, or slicing a long population into per-day
        jobs -- nothing has consumed them, every one satisfies the upper bound, and the first
        segment claims the whole back catalogue. Measured on the shipped ET config: 126 events
        batched for a segment containing 13, refused by the preflight at an estimated 12.5 GiB.

        **This must not be folded into the upper-bound predicate.** Both loops ``break`` on the
        first event that does not belong, and ``population_index`` means "every event before this
        one is consumed". An early event answering "does not belong" would stop the walk at
        position 0, consume nothing, and repeat that on every following segment -- the run would
        stall permanently, which is worse than the over-batching being fixed. A finished event is
        *stepped over and consumed*, which is what the callers do with this answer.

        ``None`` means *unknown*, and unknown claims the event. The tail is a fixed fraction of the
        buffer rather than a physical ringdown -- 0.4 s for a 4 s binary-black-hole buffer, 25.6 s
        for a 256 s binary-neutron-star one -- so an event coalescing seconds before the segment
        may still be producing signal inside it. Reading an unknown tail as zero would conclude
        every such event finished at ``coa_time`` and discard it, silently and for a whole backend
        at a time; claiming it merely generates a waveform injection then crops.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Whether the event's content is wholly behind this segment. Events without a
            ``coa_time``, and events whose tail is unknown, are never reported as finished.
        """
        return self._event_ended_before(parameters, float(getattr(self.start_time, "value", self.start_time)))

    def _event_ended_before(self, parameters: Mapping[str, Any], gps_time: float) -> bool:
        """Return whether this event's waveform has finished before *gps_time*, False when that is unknown."""
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return False
        tail = self._post_coalescence_duration(parameters)
        if tail is None:
            return False
        # Strict, so an event ending exactly on the boundary is claimed: its final sample lands on
        # the segment's first sample. The upper bound is strict at its own end for the same reason.
        return float(coa_time) + float(tail) < gps_time

    def _post_coalescence_duration(self, parameters: Mapping[str, Any]) -> float | None:
        """Return the event's waveform tail in seconds, or ``None`` when the simulator cannot say.

        The complement of :meth:`_pre_coalescence_duration`, with the same split between *cannot
        say* and *refuses*. ``None`` -- a simulator without the query, or a waveform library that
        cannot size its buffer up front -- claims the event, which costs work that may be discarded
        but never drops signal. A query that raises fails the run with the simulator's own message:
        an event the simulator refuses to describe is one it will refuse, or place wrongly, when asked
        to generate it, and continuing on a guessed placement can crop signal while the run reports
        success. How the error is classified for the batch retry is :func:`_raise_placement_failure`'s.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Seconds after ``coa_time`` at which the waveform ends, or ``None`` for unknown.
        """
        if self.signal_adapter is None:
            return None
        if not self._placement_backend_can_answer():
            # Unknown, not zero: the caller claims the event and generation raises the real error.
            reason = "ripple is not installed, so the tail would describe a different library"
            if reason not in self._post_coalescence_query_failures:
                self._post_coalescence_query_failures.add(reason)
                logger.warning(
                    "Cannot establish how long after coalescence a waveform ends (%s). Every event "
                    "is claimed rather than skipped, which is the conservative direction; "
                    "generation will fail with the install instruction.",
                    reason,
                )
            return None
        query = self._placement_query(
            "post_coalescence_duration", "after coalescence a waveform ends", self._post_coalescence_query_failures
        )
        if query is None:
            return None
        try:
            return query(
                parameters,
                sampling_frequency=float(self.sampling_frequency.value),
                minimum_frequency=self.minimum_frequency,
                waveform_arguments=self._placement_waveform_arguments(),
                waveform_options=self.waveform_options,
            )
        except Exception as exc:
            _raise_placement_failure("ends", parameters, exc)
            raise

    def _pre_coalescence_duration(self, parameters: Mapping[str, Any]) -> float | None:
        """Return the event's waveform lead in seconds, or ``None`` when the simulator cannot say.

        ``None`` -- a simulator that does not implement the query, or a waveform library that
        cannot size its buffer up front -- falls back to placing the event by ``coa_time``, and any
        start cropped by that is reported per signal. A query that *raises* is different: the
        simulator has refused this event, for instance because its ``coa_time`` lies outside the
        span the simulator can place it in. That error fails the run with the simulator's own
        message. Falling back instead would crop the start of the waveform -- or place it wrongly --
        and the run would still exit successfully. How the error is classified for the batch retry
        is :func:`_raise_placement_failure`'s.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Seconds before ``coa_time`` at which the waveform starts, or ``None`` for unknown.
        """
        if self.signal_adapter is None:
            return None
        extra: dict[str, Any] = {}
        if self._execution_mode() == "per-event" and hasattr(self.signal_adapter, "strain_start_duration"):
            # Where the strain starts, which for a long signal is hours after its buffer does. Claimed by the buffer,
            # the event would cost every segment in between a frame that holds nothing of it.
            name, extra = "strain_start_duration", {"earth_rotation": self.effects.earth_rotation}
        else:
            name = "pre_coalescence_duration"
        query = self._placement_query(
            name, "before coalescence a waveform starts", self._pre_coalescence_query_failures
        )
        if query is None:
            return None
        try:
            return query(
                parameters,
                sampling_frequency=float(self.sampling_frequency.value),
                minimum_frequency=self.minimum_frequency,
                waveform_arguments=self._placement_waveform_arguments(),
                waveform_options=self.waveform_options,
                **extra,
            )
        except Exception as exc:
            _raise_placement_failure("starts", parameters, exc)
            raise

    def _placement_query(self, name: str, question: str, reported: set[str]) -> Callable[..., float | None] | None:
        """Return the signal adapter's placement query *name*, or ``None`` when it has none.

        An adapter without the query cannot say where a waveform starts or ends, which is the same
        *unknown* a simulator without the query reports through the adapter. Unlike a query that
        raises, that falls back -- but it says so once, because an unguarded ``getattr`` returning
        ``None`` in silence is how the lower bound once shipped as a no-op.

        Args:
            name: ``"strain_start_duration"``, ``"pre_coalescence_duration"`` or ``"post_coalescence_duration"``.
            question: What the query answers, for the warning.
            reported: The reasons already warned about for this query, updated in place.

        Returns:
            The bound query, or ``None`` when the adapter does not implement it.
        """
        query = getattr(self.signal_adapter, name, None)
        if query is not None:
            return query
        reason = f"{type(self.signal_adapter).__name__} has no {name}"
        if reason not in reported:
            reported.add(reason)
            logger.warning(
                "Cannot establish how long %s (%s). Events are placed by coa_time and claimed by "
                "every segment their coalescence precedes; any start this crops is reported per "
                "signal.",
                question,
                reason,
            )
        return None

    def _gap_excluding_event(self, parameters: Mapping[str, Any]) -> tuple[float, float] | None:
        """Return the segment gap that swallows this event whole, if one does.

        An event lying entirely inside a gap has nowhere to be written: the run produces no frame
        covering those seconds. Generating it anyway costs a waveform and then crops every sample
        of it, and -- worse -- leaves no record that a catalogue entry produced nothing. So it is
        identified here, before generation, from the same interval the placement rules use.

        Only the *whole* event counts. An event coalescing inside a gap whose inspiral reaches back
        into the previous segment, or whose ringdown reaches forward into the next one, is claimed
        and generated as usual; injection then drops its in-gap samples and places the rest at
        their true GPS times, which is the behaviour the gap is supposed to produce.

        ``None`` from the tail query means *unknown*, and unknown claims the event, matching
        :meth:`_event_ended_before_segment_start`: reading an unknown tail as zero would conclude a
        whole backend's events end at coalescence and exclude them wholesale.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            ``(gap_start, gap_end)`` of the enclosing gap, or ``None`` when the event reaches at
            least one analysed segment, has no coalescence time, or has an unknown tail.
        """
        if float(self.segment_gap.value) <= 0:
            return None
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return None
        tail = self._post_coalescence_duration(parameters)
        if tail is None:
            return None
        lead = self._pre_coalescence_duration(parameters)
        start_time_value = float(coa_time) if lead is None else float(coa_time) - float(lead)
        end_time_value = float(coa_time) + float(tail)
        layout = self.segment_layout
        if layout.intersects(start_time_value, end_time_value):
            return None
        gap = layout.gap_containing(start_time_value)
        if gap is None or end_time_value > gap[1]:
            return None
        return gap

    def _record_gap_excluded_event(
        self, event_id: int, parameters: Mapping[str, Any], gap: tuple[float, float]
    ) -> None:
        """Record, and say out loud, that a catalogue event falls in a gap and is written nowhere.

        Args:
            event_id: The event's position in the loaded catalogue.
            parameters: The event's source parameters.
            gap: ``(gap_start, gap_end)`` of the gap containing it.
        """
        self._gap_excluded_events.append(
            {
                "event_id": event_id,
                "parameters": dict(parameters),
                "gap_start": gap[0],
                "gap_end": gap[1],
            }
        )
        logger.warning(
            "Event %s lies entirely inside the configured segment gap [%s, %s) and is written to "
            "no frame. It is consumed and recorded under signal.gap_excluded_injections rather "
            "than generated.",
            event_id,
            gap[0],
            gap[1],
        )

    def _events_for_this_segment(self) -> tuple[list[int], list[dict[str, Any]]]:
        """Return the population events to generate for the current segment.

        Stops on :meth:`_event_starts_before_segment_end`, the same boundary the per-event loop
        applies. That matters for resume: ``population_index`` is checkpointed state, so a run
        switched between modes must not skip or repeat events.

        Events the walk *steps over* -- those :meth:`_event_ended_before_segment_start` reports as
        finished -- are consumed without being returned, so the count of events generated is not
        the distance the index must advance. The walk records that distance in
        ``_traversed_this_batch`` for :meth:`_commit_consumed_events`, which still does the
        advancing once generation has succeeded. The single exception is a batch in which
        *everything* was skipped: it advances here, because the caller returns early on an empty
        batch and never reaches the commit.

        One difference, stated rather than glossed: the per-event loop also breaks when a *generated*
        strain starts at or after ``end_time``, a condition that cannot be evaluated before
        generating. With the boundary now taken from the waveform's predicted start, reaching it
        requires the prediction to disagree with the buffer generation actually produces -- the two
        come from the same backend helpers, so the bundled waveforms do not reach it. This helper
        remains the weaker of the two rules where they could differ.

        Returns:
            The population indices and their parameter mappings, in consumption order -- which is
            :meth:`_placement_order`, so the indices need not be ascending.
        """
        event_ids: list[int] = []
        events: list[dict[str, Any]] = []

        # Read without advancing. `population_index` is checkpointed, and everything after this --
        # transposing to a struct-of-arrays, canonicalising, generating -- can still fail. Advancing
        # here would let a caller observe a consumed index after an exception, so the commit happens
        # in `_commit_consumed_events` once generation has succeeded. The CLI's retry wrapper
        # restores pre-batch state, so this is about direct library callers rather than the runner.
        order = self._placement_order()
        position = int(self.population_index)
        skipped = 0
        excluded_by_gap = 0
        while position < len(order):
            event_id = int(order[position])
            parameters = dict(self._population_events[event_id])
            if self._carrying and not self._event_starts_before_segment_end(parameters):
                break  # before the gap: the part's own first segment records the events inside it
            gap = self._gap_excluding_event(parameters)
            if gap is not None:
                # Counted apart from the skips below because the reason differs: this event is not
                # behind the segment, it is in a hole the run writes no frame for. One message per
                # reason, so neither is reported under the other's explanation.
                self._record_gap_excluded_event(event_id, parameters, gap)
                excluded_by_gap += 1
                skipped += 1
                position += 1
                continue
            if self._event_ended_before_segment_start(parameters):
                skipped += 1
                position += 1
                continue
            if not self._event_starts_before_segment_end(parameters):
                break
            event_ids.append(event_id)
            events.append(parameters)
            position += 1

        if skipped - excluded_by_gap:
            logger.info(
                "Skipped %d event(s) whose waveform ends before this segment starts; they belong "
                "to no segment this run writes.",
                skipped - excluded_by_gap,
            )

        # How far the walk got, which is what consumption has to advance by -- not the number of
        # events generated. Skipped and claimed events interleave: consumption is ordered by
        # waveform *start* while skipping is decided by waveform *end*, so a long event starting
        # early and overlapping the segment can be followed by a short one that starts later and
        # already finished. Advancing by the skip count alone would leave the index pointing past a
        # claimed event that had not been generated yet, and a direct caller retrying after a
        # generation failure would never generate it -- silently dropping a real event, which is
        # worse than the wasted work this change removes.
        self._traversed_this_batch = position - int(self.population_index)

        # The all-skipped batch is the one case that must advance here. Nothing can fail for events
        # that are never generated, and `_simulate_batched_segment` returns early on an empty
        # batch, so the commit never runs -- the next segment would reconsider the same events, and
        # every segment after it too.
        if not event_ids and skipped:
            self.population_index = cast(int, self.population_index) + skipped
            self._traversed_this_batch = 0
        return event_ids, events

    def _commit_consumed_events(self, event_ids: list[int]) -> None:
        """Advance the checkpointed index past events whose generation succeeded.

        Advances by *count*, not to ``max(event_ids) + 1``: the ids are catalogue positions and
        consumption follows :meth:`_placement_order`, so they need not be contiguous or ascending.

        The count is how far the walk *traversed*, not how many events it generated. Those differ
        once events can be skipped: a skipped event sitting between two claimed ones is consumed
        without being generated, and advancing by the generated count alone would leave the index
        short, so the next segment would re-walk -- and re-generate -- events already written.
        ``_traversed_this_batch`` is set by :meth:`_events_for_this_segment` and falls back to the
        generated count for any caller that commits without having walked.

        Args:
            event_ids: Catalogue positions of the events this batch generated.
        """
        if event_ids:
            traversed = self._traversed_this_batch
            advance = len(event_ids) if traversed is None else traversed
            self.population_index = cast(int, self.population_index) + advance
        self._traversed_this_batch = None

    def _segment_injections(self) -> list[dict[str, Any]]:
        """Return one record per signal present in the segment just built.

        Not the same list as ``_batch_injections``, and the difference is the whole point of
        `gwmock/per-event-provenance-on-segments`: that list holds what this batch *generated*, while
        a segment also contains the continuing part of any signal generated earlier. A 1.6+1.4
        binary from 30 Hz runs about 48 s, so across 32 s segments it appears in three frames and
        only one of them generated it -- and the frame holding the merger, the loudest part, was not
        that one.

        Ordered generated-first so the common case reads as it did before, then the carried ones.
        Deduplicated on ``event_id``, because a multi-detector batch emits one chunk per detector
        carrying the same record.

        Returns:
            Injection records for this segment, generated and carried alike.
        """
        from gwmock.mixin.time_series import _merge_injection_records  # noqa: PLC0415

        return _merge_injection_records(self._batch_injections, getattr(self, "carried_injections", []))

    def _batched_waveform_backend(self) -> Any:
        """Return the ripple backend the batched path should generate with.

        The batched entry point is ripple-only, and it takes a backend *instance*. Without passing
        one, ``waveform-backend-arguments`` -- ripple's ``taper_fraction``, ``f_ref``,
        ``ringdown_fraction`` -- are silently discarded and the run uses ripple's defaults while the
        configuration says otherwise. That is the same silent-drop this codebase already fixed once
        for the per-event path.

        A configuration asking for a library the batched path cannot provide is refused rather than
        quietly served with ripple, because the output of the wrong library looks entirely normal.

        Returns:
            A configured ``RippleBackend``, or ``None`` to let gwmock-signal build its default.

        Raises:
            ValueError: If the configuration selects a library other than ripple. Settings the path
                cannot apply at all are refused earlier, by
                :func:`~gwmock.signal.execution_support.require_execution_supports_configuration`.
        """
        signal_config = self.orchestration_config.signal
        if signal_config is None:
            return None

        requested = getattr(signal_config, "waveform_backend", None)
        if requested is not None and resolve_backend_class("waveform", requested).__name__ != "RippleBackend":
            raise DeterministicRefusalError(
                f"execution: batched always generates with ripple, but waveform-backend is "
                f"{requested!r}. Substituting ripple would produce a different waveform than the "
                f"configuration asks for. Use execution: per-event, or waveform-backend: ripple."
            )

        from gwmock.signal.device_chunks import BATCHED_BACKEND_ARGUMENTS  # noqa: PLC0415

        arguments = _normalize_keys(dict(getattr(signal_config, "waveform_backend_arguments", {}) or {}))

        # `f_ref` may be written under `waveform-arguments`, but gwmock-signal treats it as a
        # backend option -- its own reserved-argument table says "f_ref is configured on the
        # backend, not through waveform_arguments". Left in the parameter mapping it would reach
        # `simulate_cbc_batch` and do nothing. Routed to the constructor instead; the per-event
        # path refuses the same key there and points at `waveform-backend-arguments`, so neither
        # mode leaves it inert.
        for name in sorted(BATCHED_BACKEND_ARGUMENTS & set(self.waveform_arguments)):
            from_arguments = self.waveform_arguments[name]
            if name in arguments and arguments[name] != from_arguments:
                raise DeterministicRefusalError(
                    f"{name} is set to {from_arguments!r} in waveform-arguments and "
                    f"{arguments[name]!r} in waveform-backend-arguments. One value has to win and "
                    f"picking silently would make the waveform depend on which of two keys a reader "
                    f"happened to look at. Set it in one place."
                )
            arguments[name] = from_arguments

        if not arguments:
            return None
        return instantiate_backend("waveform", "ripple", init_kwargs=arguments)

    def _configured_reference_frequency(self) -> float | None:
        """Return ``f_ref`` as configured for the waveform backend, or ``None`` when unset.

        Read from ``waveform-backend-arguments``; in batched execution an ``f_ref`` under
        ``waveform-arguments`` reaches the backend constructor too (see
        :meth:`_batched_waveform_backend`). With none, the backends reference the spins to the
        low-frequency cutoff.
        """
        signal_config = getattr(getattr(self, "orchestration_config", None), "signal", None)
        if signal_config is None:
            return None
        arguments = _normalize_keys(dict(getattr(signal_config, "waveform_backend_arguments", {}) or {}))
        if "f_ref" in arguments and arguments["f_ref"] is not None:
            return float(arguments["f_ref"])
        if str(getattr(signal_config, "execution", "per-event")) == "batched":
            fixed = getattr(signal_config, "waveform_arguments", {}) or {}
            if fixed.get("f_ref") is not None:
                return float(fixed["f_ref"])
        return None

    def _require_batched_population_columns(self) -> None:
        """Refuse, once and before anything is generated, a population column the batched path ignores.

        The batched entry point reads a fixed set of parameters and ignores every other column
        without complaint, so a misspelt spin column would vanish there as it once did on the
        per-event path. The same rule applies as there -- see
        :mod:`gwmock.signal.population_columns` -- and checks the whole catalogue at once, which is
        possible here because the columns are known before the first segment.
        """
        if self._batched_population_columns_checked or not self._population_events:
            return
        from gwmock.signal.device_chunks import (  # noqa: PLC0415
            BATCHED_BACKEND_ARGUMENTS,
            BATCHED_PARAMETERS,
            canonicalise_parameters,
        )
        from gwmock.signal.population_columns import require_population_columns_read  # noqa: PLC0415

        # Checked as the device sees each event: the population merged with the fixed waveform
        # arguments, so the waveform's own copy of a value given there counts.
        fixed = {key: value for key, value in self.waveform_arguments.items() if key not in BATCHED_BACKEND_ARGUMENTS}
        events = [{**fixed, **dict(event)} for event in self._population_events]
        columns = set().union(*(canonicalise_parameters(dict(event)) for event in self._population_events))
        signal_config = self.orchestration_config.signal
        require_population_columns_read(
            columns - BATCHED_PARAMETERS,
            ignored=getattr(signal_config, "ignored_population_columns", ()) or (),
            reader="the batched path (execution: batched)",
            events=events,
            reference_frequency=(
                self._configured_reference_frequency()
                if self._configured_reference_frequency() is not None
                else float(self.minimum_frequency)
            ),
        )
        self._batched_population_columns_checked = True

    def _simulate_batched_segment(self) -> TimeSeriesList:
        """Generate this segment's events together, through gwmock-signal's batched path.

        The device produces one buffer per event, aligned to this segment's sample lattice, and
        gwmock's own assembler places them. Chunks stay per-event so ``inject_from_list`` keeps
        handling spill-over into later segments and provenance stays per-injection -- the batched
        path is a different way to *generate*, not a different way to assemble.

        Returns:
            One chunk per event, ready for injection, or an empty list if the segment has no events.
        """
        from gwmock_signal import SamplingGrid, simulate_cbc_batch  # noqa: PLC0415

        from gwmock.signal.device_chunks import (  # noqa: PLC0415
            BATCHED_BACKEND_ARGUMENTS,
            batched_strain_to_chunks,
            canonicalise_parameters,
            require_batched_parameters_supported,
        )

        # The per-key waveform-arguments check is separate from the whole-config one run by
        # `_require_configuration_supported`: that field *is* honoured, but only for the canonical
        # parameters the batched entry point reads.
        waveform_backend = self._batched_waveform_backend()
        require_batched_parameters_supported(canonicalise_parameters(dict(self.waveform_arguments)))
        self._require_batched_population_columns()

        event_ids, events = self._events_for_this_segment()
        self._batch_injections = []
        if not events:
            return TimeSeriesList()
        # Backend options are excluded: they went to the constructor in `_batched_waveform_backend`,
        # and leaving them here too would hand `simulate_cbc_batch` a key it does not read.
        fixed_arguments = {
            key: value for key, value in self.waveform_arguments.items() if key not in BATCHED_BACKEND_ARGUMENTS
        }
        parameters = canonicalise_parameters({**fixed_arguments, **SignalAdapter.events_to_struct_of_arrays(events)})
        sampling_frequency = float(self.sampling_frequency.value)

        # The grid is this segment's own lattice, so every buffer starts on a sample of it and
        # injection is an integer-offset add rather than a resample.
        grid = SamplingGrid(float(getattr(self.start_time, "value", self.start_time)), sampling_frequency)

        batch = simulate_cbc_batch(
            self.signal_adapter.device_approximant(),
            list(self._signal_network.detector_names),
            sampling_frequency=sampling_frequency,
            minimum_frequency=self.minimum_frequency,
            parameters=parameters,
            backend=waveform_backend,
            effects=self.effects,
            output_grid=grid,
        )

        chunks = batched_strain_to_chunks(batch, expected_detector_names=tuple(self.detectors))

        # Generation succeeded, so these events are now genuinely consumed.
        self._commit_consumed_events(event_ids)
        # Provenance records what the *catalogue* said, not the canonicalised and merged mapping
        # handed to the device, so the two execution modes describe an injection the same way. The
        # per-event path records `dict(parameters)` straight from the population.
        self._batch_injections = [
            {"event_id": int(event_id), "parameters": dict(event)}
            for event_id, event in zip(event_ids, events, strict=True)
        ]
        for chunk, record in zip(chunks, self._batch_injections, strict=True):
            chunk.metadata.update({"injection_parameters": dict(record["parameters"]), "event_id": record["event_id"]})
        return chunks

    def _simulate_continuous_wave_segment(self) -> TimeSeriesList:
        """Sum every pulsar in the catalogue into one chunk spanning this segment.

        Every source contributes to every segment, so this walks the whole catalogue each time and
        leaves ``population_index`` alone -- advancing it would drop pulsars from later segments.
        Each call adds to the running total by passing the previous result back as the background,
        which is how the backend composes sources.

        Returns:
            A single chunk covering the segment, or an empty list if there are no pulsars.
        """
        if self.signal_adapter is None or not self._population_events:
            return TimeSeriesList()

        n_samples = self.segment_sample_count
        epoch = float(self.start_time.value)
        sampling_frequency = float(self.sampling_frequency.value)
        total = {
            detector: ChannelSeries(
                np.zeros(n_samples, dtype=float),
                t0=epoch,
                sample_rate=sampling_frequency,
                unit="strain",
            )
            for detector in self.signal_adapter.detector_names
        }

        strain = None
        self._batch_injections = []
        for source_id, source in enumerate(self._population_events):
            parameters = {**self.waveform_arguments, **dict(source)}
            strain = self.signal_adapter.simulate(
                parameters,
                sampling_frequency=sampling_frequency,
                minimum_frequency=self.minimum_frequency,
                waveform_options=self.waveform_options,
                background=total,
                effects=self.effects,
            )
            # Feed the running total back in, so the next pulsar adds to it rather than to zeros.
            total = {
                detector: ChannelSeries(
                    np.asarray(strain[index], dtype=float),
                    t0=epoch,
                    sample_rate=sampling_frequency,
                    unit="strain",
                )
                for index, detector in enumerate(self.signal_adapter.detector_names)
            }
            # Recorded for every segment, not once: a continuous wave is present in all of them, so
            # attributing it to one frame the way a transient is attributed would be wrong.
            #
            # This used to be undone downstream: `update_signal_index` assigned rather than
            # merged, so the id fast path kept only the last frame written for each pulsar and
            # `gwmock find-signal --id N` named one frame where a continuous wave is in all of
            # them. The index now accumulates per batch, so appending here is what it looks like.
            self._batch_injections.append({"event_id": source_id, "parameters": dict(source)})

        total_strain = cast(TimeSeries, strain)  # there is a source
        total_strain.metadata.update({"continuous_wave_sources": len(self._population_events)})
        return TimeSeriesList([total_strain])

    def _simulate_stationary_signal_segment(self) -> TimeSeriesList:
        """Generate one stationary signal chunk spanning the active segment."""
        if self.signal_adapter is None:
            return TimeSeriesList()
        # A stationary (e.g. SGWB) segment has no discrete source events.
        self._batch_injections = []
        segment_seed = self._signal_segment_seed()
        self.signal_adapter.set_seed(segment_seed)
        n_samples = self.segment_sample_count
        background = {
            detector: ChannelSeries(
                np.zeros(n_samples, dtype=float),
                t0=float(self.start_time.value),
                sample_rate=float(self.sampling_frequency.value),
                unit="strain",
            )
            for detector in self.signal_adapter.detector_names
        }
        parameters = {**self.waveform_arguments, **self.signal_parameters}
        strain = self.signal_adapter.simulate(
            parameters,
            sampling_frequency=float(self.sampling_frequency.value),
            minimum_frequency=self.minimum_frequency,
            waveform_options=self.waveform_options,
            background=background,
            effects=self.effects,
        )
        strain.metadata.update({"signal_parameters": dict(parameters), "segment_seed": segment_seed})
        return TimeSeriesList([strain])

    def update_state(self) -> None:
        """Advance to the next segment.

        The epoch advances by ``duration + segment_gap``. With a non-zero gap the frames a run
        writes are therefore discontiguous in GPS, and the seconds in between appear in no frame
        at all. With the default gap of zero this is the contiguous advance it has always been.
        """
        self.noise_stream_committed_count = max(
            int(self.noise_stream_committed_count), int(self._noise_stream_position)
        )
        self.counter = cast(int, self.counter) + 1
        self.start_time += self.duration + self.segment_gap
        self._pending_noise_chunk = None
        # Cleared with the chunk they describe, so a batch that writes no noise cannot record the
        # previous batch's glitches as its own.
        self._batch_glitches = []

    def signal_output_directory(self) -> Path:
        """Return the active signal output directory."""
        return self._active_signal_output_directory

    def signal_output_arguments(self) -> dict[str, Any]:
        """Return the active signal output keyword arguments."""
        if self.orchestration_config.signal is None:
            return {}
        return dict(self.orchestration_config.signal.output.arguments or {})

    def _save_data(
        self,
        data: TimeSeries,
        file_name: str | Path | np.ndarray[Any, np.dtype[np.object_]],
        **kwargs,
    ) -> None:
        """Persist orchestration signal output through ``DetectorStrainStack.write``."""
        if not isinstance(data, TimeSeries):
            raise DeterministicRefusalError(
                f"AdapterOrchestrator can only save TimeSeries signal data, got {type(data)}."
            )

        if isinstance(file_name, list):
            file_name = np.asarray(file_name, dtype=object)

        channel_names = self._resolve_signal_channels(
            count=data.num_of_channels, channel_spec=kwargs.pop("channel", None)
        )
        if kwargs:
            unsupported = ", ".join(sorted(kwargs))
            raise DeterministicRefusalError(
                f"Signal orchestration output arguments only support channel. Unsupported keys: {unsupported}."
            )

        if isinstance(file_name, (str, Path)):
            output_path = Path(file_name)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self._build_signal_stack(data=data, channel_names=channel_names).write(
                output_path,
                format=self._infer_signal_output_format(output_path),
            )
            declare_strain_schema(output_path)
            return

        if len(file_name.shape) != 1 or file_name.shape[0] != data.num_of_channels:
            raise DeterministicRefusalError(
                "Resolved signal output paths must be a single path or a one-dimensional array "
                "matching the number of detector channels."
            )

        for index in range(data.num_of_channels):
            detector_name = self.detectors[index]
            output_path = Path(file_name[index])
            output_path.parent.mkdir(parents=True, exist_ok=True)
            self._build_signal_stack(
                data=data,
                detector_names=[detector_name],
                channel_names=channel_names[index : index + 1],
                indices=[index],
            ).write(
                output_path,
                format=self._infer_signal_output_format(output_path),
            )
            declare_strain_schema(output_path)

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

    def segment_seeds(self) -> list[int]:
        """Return the deterministic per-segment seeds derived locally by gwmock."""
        return [seed for seed in (self._signal_segment_seed(),) if seed is not None]

    def _root_seed(self) -> int | None:
        base_seed = self.noise_arguments.get("seed")
        if base_seed is None:
            return None
        return int(base_seed)

    def _signal_segment_seed(self) -> int | None:
        root_seed = self._root_seed()
        if root_seed is None:
            return None
        return derive_seed(root_seed, "signal", int(self.counter))

    def _noise_stream_seed(self) -> int | None:
        root_seed = self._root_seed()
        if root_seed is None:
            return None
        return derive_seed(root_seed, "noise", "stream")

    @staticmethod
    def _infer_signal_output_format(path: Path) -> Literal["gwf", "hdf5", "npy", "txt"]:
        suffix = path.suffix.lower().lstrip(".")
        if suffix == "h5":
            suffix = "hdf5"
        if suffix not in {"gwf", "hdf5", "npy", "txt"}:
            raise DeterministicRefusalError("Signal output files must end with .gwf, .hdf5, .h5, .npy, or .txt.")
        return cast(Literal["gwf", "hdf5", "npy", "txt"], suffix)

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

    def _expand_per_detector_paths(
        self, file_name_template: str | list[str], detectors: list[str], directory: Path, label: str
    ) -> list[Path]:
        """Expand a file_name template to one output path per detector, in ``directory``."""
        if isinstance(file_name_template, list):
            if len(file_name_template) != len(detectors):
                raise DeterministicRefusalError(
                    f"{label} file_name list has {len(file_name_template)} entries "
                    f"but there are {len(detectors)} {label.lower()} detectors."
                )
            paths = [directory / str(p) for p in file_name_template]
        else:
            proxy = _NoiseTemplateProxy(self, detectors)
            expanded = expand_template_variables(file_name_template, proxy)
            if isinstance(expanded, list):
                if len(expanded) != len(detectors):
                    raise DeterministicRefusalError(
                        f"{label} file_name template expanded to {len(expanded)} paths "
                        f"but there are {len(detectors)} {label.lower()} detectors."
                    )
                paths = [directory / str(p) for p in expanded]
            else:
                paths = [directory / str(expanded)] * len(detectors)
        if len(set(paths)) < len(paths):
            raise DeterministicRefusalError(
                f"{label} file_name template produces identical paths for multiple detectors. "
                "Include {{ detectors }} in the template to generate per-detector paths."
            )
        return paths

    @staticmethod
    def _resolve_output_directory(
        base_output_directory: Path, configured_directory: str | None, fallback_subdir: str
    ) -> Path:
        if configured_directory is None:
            return base_output_directory / fallback_subdir
        configured_path = Path(configured_directory)
        return configured_path if configured_path.is_absolute() else base_output_directory / configured_path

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

    @classmethod
    def _resolve_detector_network(cls, detector_specs: Sequence[str]) -> tuple[Network, dict[str, Any]]:
        resolved_detectors: list[str | Any] = []
        resolution_steps: list[dict[str, Any]] = []
        for detector_spec in detector_specs:
            resolved, resolution_step = SignalAdapter.resolve_detector_spec(str(detector_spec))
            resolved_detectors.extend(resolved)
            resolution_steps.append(resolution_step)

        network = Network.from_detectors(tuple(resolved_detectors))
        return network, {
            "inputs": [str(detector_spec) for detector_spec in detector_specs],
            "detector_names": cls._network_detector_names(network),
            "steps": resolution_steps,
        }

    @staticmethod
    def _network_detector_names(network: Network) -> list[str]:
        return [detector if isinstance(detector, str) else detector.name for detector in network.detector_names]

    def signal_file_channels(self, channel_spec: Any, file_count: int) -> list[list[str]]:
        """The names of the series in each of a batch's signal files, as :meth:`_save_data` writes them.

        Args:
            channel_spec: The signal output's ``channel`` argument, or None.
            file_count: How many files the batch writes: one per detector, or one for all of them.
        """
        channels = self._resolve_signal_channels(count=len(self.detectors), channel_spec=channel_spec)
        if file_count == 1:
            return [self._series_names(self.detectors, channels)]
        return [
            self._series_names([detector], [channel])
            for detector, channel in zip(self.detectors, channels, strict=True)
        ]

    @staticmethod
    def _series_names(detector_names: list[str], channel_names: list[str | None]) -> list[str]:
        """The name of each series in one file: its channel or, without one, its detector; a repeated name gets both."""
        names: list[str] = []
        for detector_name, channel_name in zip(detector_names, channel_names, strict=True):
            name = channel_name if channel_name is not None else detector_name
            names.append(f"{name}__{detector_name}" if name in names else name)
        return names

    def _resolve_signal_channels(self, *, count: int, channel_spec: Any) -> list[str | None]:
        if channel_spec is None:
            return [None] * count

        channel_value = expand_template_variables(channel_spec, self)
        if isinstance(channel_value, str):
            return [channel_value] * count

        channel_names: list[str | None] = [str(channel) for channel in list(channel_value)]
        if len(channel_names) != count:
            raise DeterministicRefusalError("Length of channel list must match number of channels in data.")
        return channel_names

    def _build_signal_stack(
        self,
        *,
        data: TimeSeries,
        channel_names: list[str | None],
        detector_names: list[str] | None = None,
        indices: list[int] | None = None,
    ) -> DetectorStrainStack:
        active_detector_names = self.detectors if detector_names is None else detector_names
        active_indices = list(range(data.num_of_channels)) if indices is None else indices
        if len(active_detector_names) != len(active_indices) or len(channel_names) != len(active_indices):
            raise DeterministicRefusalError("Signal detector, channel, and data selections must have matching lengths.")

        mapping = {}
        effective_names = self._series_names(active_detector_names, channel_names)
        for detector_name, effective_name, index in zip(
            active_detector_names, effective_names, active_indices, strict=True
        ):
            series = data[index]
            if self.duty_cycle is not None and self.duty_cycle.mask_strain:
                series = series.with_data(self.duty_cycle.mask(detector_name, series.value, series.times))
            mapping[effective_name] = series
        return DetectorStrainStack.from_mapping(effective_names, mapping)
