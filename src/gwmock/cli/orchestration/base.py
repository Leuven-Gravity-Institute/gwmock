"""What every part of the orchestrator shares: its state, its attributes, its seeds and its signal adapter."""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
from gwmock_signal.projection import ProjectionEffects

from gwmock.cli.duty_cycle import DutyCycle
from gwmock.cli.utils.config import OrchestrationConfig, PopulationPart
from gwmock.mixin.time_series import TimeSeriesMixin
from gwmock.noise import NoiseAdapter
from gwmock.simulator.base import Simulator
from gwmock.simulator.seeds import derive_seed
from gwmock.simulator.state import StateAttribute
from gwmock.utils.errors import DeterministicRefusalError
from gwmock.utils.template import expand_template_variables

#: Sentinel recorded when a batched config needed ripple for its placement queries and could not
#: have it. Distinct from ``None`` -- which means nothing was substituted and the default genuinely
#: applies -- because the two must behave differently: one answers, the other must refuse.
_RIPPLE_UNAVAILABLE = "__ripple_unavailable__"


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


class OrchestrationBase(TimeSeriesMixin, Simulator):
    """The state and the helpers that more than one part of the orchestrator uses.

    ``AdapterOrchestrator`` sets the attributes declared here and in the classes derived from this one.
    """

    orchestration_config: OrchestrationConfig
    detectors: list[str]
    duty_cycle: DutyCycle | None
    part: PopulationPart | None
    effects: ProjectionEffects
    minimum_frequency: float
    waveform_arguments: dict[str, Any]
    waveform_options: dict[str, Any]
    noise_arguments: dict[str, Any]
    noise_adapter: NoiseAdapter | None
    _signal_adapter: Any
    _source_type: str
    _population_events: tuple[dict[str, Any], ...]
    _substituted_waveform_backend: str | None
    _gap_excluded_events: list[dict[str, Any]]
    _carrying: bool
    _active_overwrite: bool
    _active_before_writing: Callable[[Iterable[Path]], None] | None

    population_index = StateAttribute(0)
    noise_stream_committed_count = StateAttribute(0)
    #: Catalogue positions of the consumed events generated one segment at a time (``needs_window`` on the
    #: signal adapter) whose waveforms continue past the segment last built, in the order they were claimed.
    #: A light binary from a low cutoff lasts days, longer than the signal backend projects in one piece,
    #: so it carries no tail: every segment it reaches generates its own window of it. Checkpointed, so a
    #: resumed run keeps generating the events it had claimed.
    windowed_event_ids = StateAttribute(default_factory=list)

    def before_writing(self, files: Iterable[Path]) -> None:
        """Name the files about to be written to whoever asked for it, who may refuse them."""
        if self._active_before_writing is not None:
            self._active_before_writing(files)

    def _execution_mode(self) -> str:
        """Return how this segment's events should be generated."""
        signal_config = self.orchestration_config.signal
        return "per-event" if signal_config is None else str(getattr(signal_config, "execution", "per-event"))

    @cached_property
    def events_digest(self) -> str:
        """SHA-256 of every event of the whole population, by which two runs prove they drew the same one."""
        return digest_events(self._population_events)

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
