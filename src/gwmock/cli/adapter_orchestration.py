"""Adapter-backed orchestration for the primary gwmock CLI path."""

from __future__ import annotations

import json
import logging
import math
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, cast

from gwmock_noise import SimulationResult
from gwmock_pop import GWPopSimulator
from gwmock_signal import DetectorStrainStack, Network
from gwmock_signal.projection import ProjectionEffects

from gwmock.cli.orchestration.base import (
    _RIPPLE_UNAVAILABLE,
    _NoiseTemplateProxy,
    _normalize_keys,
    digest_events,
    plain_value,
)
from gwmock.cli.orchestration.duty_cycle import DutyCycleOutput
from gwmock.cli.orchestration.noise import NoiseGeneration
from gwmock.cli.orchestration.placement import PartPlan
from gwmock.cli.orchestration.segments import SegmentGeneration
from gwmock.cli.orchestration.signal_files import SignalFiles
from gwmock.cli.utils.backend_resolver import instantiate_backend, resolve_backend_class, validate_backend
from gwmock.cli.utils.config import OrchestrationConfig, check_default_noise_arguments
from gwmock.cli.utils.config_resolution import resolve_timing
from gwmock.data.time_series.time_series import TimeSeries
from gwmock.mixin.time_series import TimeSeriesMixin
from gwmock.noise import NoiseAdapter
from gwmock.population import PopulationAdapter
from gwmock.signal import SignalAdapter
from gwmock.signal.projection_backend import require_backend_accepts_projection_backend
from gwmock.simulator.base import Simulator
from gwmock.simulator.seeds import derive_seed
from gwmock.utils.errors import DeterministicRefusalError
from gwmock.utils.template import expand_template_variables

__all__ = [
    "AdapterOrchestrationResult",
    "AdapterOrchestrator",
    "DetectorStrainStack",
    "_default_waveform_backend_name",
    "_normalize_keys",
    "digest_events",
    "plain_value",
    "using_events",
]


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


logger = logging.getLogger("gwmock")


@dataclass(slots=True)
class AdapterOrchestrationResult:
    """Artifacts produced by one adapter-backed orchestration batch."""

    signal_segment: TimeSeries | None
    noise_result: SimulationResult | None
    #: State-vector file per interferometer, for a run with a duty cycle.
    duty_cycle_paths: dict[str, Path] | None = None
    #: The run's segment files, written by the batch that wrote them first.
    duty_cycle_segment_paths: list[Path] = field(default_factory=list)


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


class AdapterOrchestrator(SegmentGeneration, NoiseGeneration, DutyCycleOutput, SignalFiles):
    """Compose population, signal, and noise adapters inside gwmock."""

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

    def segment_seeds(self) -> list[int]:
        """Return the deterministic per-segment seeds derived locally by gwmock."""
        return [seed for seed in (self._signal_segment_seed(),) if seed is not None]

    @staticmethod
    def _resolve_output_directory(
        base_output_directory: Path, configured_directory: str | None, fallback_subdir: str
    ) -> Path:
        if configured_directory is None:
            return base_output_directory / fallback_subdir
        configured_path = Path(configured_directory)
        return configured_path if configured_path.is_absolute() else base_output_directory / configured_path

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
