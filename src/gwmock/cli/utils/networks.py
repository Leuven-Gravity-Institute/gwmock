"""Configurations that declare sources once and let detector networks consume them.

A mock data challenge describes each class of source (its population and its signals) in one place, and each
detector network names the sources it sees::

    seed: 20250101                 # the master seed: every other seed is derived from it
    globals: {...}                 # shared by every component
    output: {...}                  # the name and channel of every frame file
    sources:
      bbh:
        population: {...}
        signal: {...}
    networks:
      triangle:
        detectors: [ET-Triangle-EMR]
        noise: {arguments: {...}}
        glitches: {models: [...]}
        sources: [bbh]

The file expands to the streams it stands for (see :mod:`gwmock.cli.utils.streams`): ``triangle-noise``,
``triangle-glitch`` and ``triangle-bbh``. Everything after the expansion treats them as streams.

A component's seed is derived from the master seed and the component's name, never from its position, so adding,
removing or reordering components leaves the data of the others unchanged. A source's seed does not depend on the
network, so every network that consumes a source sees the same events.
"""

from __future__ import annotations

import inspect
import logging
import math
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Any

from gwmock.cli.utils.backend_resolver import resolve_backend_class
from gwmock.cli.utils.config_resolution import resolve_max_samples, resolve_segment_gap
from gwmock.simulator.seeds import derive_seed

logger = logging.getLogger("gwmock")

NETWORKS_KEY = "networks"
SOURCES_KEY = "sources"
SEED_KEY = "seed"

#: Names of the streams a network generates itself, which a source therefore cannot take.
NOISE = "noise"
GLITCH = "glitch"

#: The keys that mark a configuration of this layout.
LAYOUT_KEYS = frozenset({NETWORKS_KEY, SOURCES_KEY})

#: The directory of a network's merged strain, which no source can take either.
STRAIN = "strain"
MERGE_KEY = "merge"

#: The section that has ``gwmock run`` seal the merged strain for a blind release.
SEAL_KEY = "seal"

_TOP_LEVEL_KEYS = frozenset({SEED_KEY, "globals", "output", MERGE_KEY, "batch", SOURCES_KEY, NETWORKS_KEY, SEAL_KEY})
_SEAL_KEYS = frozenset({"directory", "archive"})
_MERGE_KEYS = frozenset({"file_name", "channel"})
_SOURCE_KEYS = frozenset({SEED_KEY, "population", "signal", "batch"})
_NETWORK_KEYS = frozenset({"detectors", NOISE, "glitches", "duty-cycle", SOURCES_KEY, "batch"})
_NOISE_KEYS = frozenset({SEED_KEY, "backend", "arguments"})
_GLITCH_KEYS = frozenset({SEED_KEY, "models"})
_OUTPUT_KEYS = frozenset({"file_name", "arguments"})

#: What population backends call the start and the end of the span they draw events in.
_SPAN_ARGUMENTS = (("start_time", "gps_start"), ("end_time", "gps_end"))

#: Characters of a refused value that its message repeats.
_LONGEST_SHOWN = 60

_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_COMPONENT_VARIABLE = re.compile(r"\{\{\s*component\s*\}\}")
#: The component with the separator before it or, where it comes first in a name or after a colon, the one after it.
_COMPONENT_AND_SEPARATOR = re.compile(r"[-_.]\{\{\s*component\s*\}\}|\{\{\s*component\s*\}\}[-_.:]?")
_FRAME_SUFFIXES = (".gwf", ".hdf5", ".h5")
_VARIABLE = re.compile(r"\{\{\s*(\w+)\s*\}\}")

_DEFAULT_OUTPUT = {
    "file_name": "{{ detectors }}-{{ component }}-{{ start_time }}-{{ duration }}.hdf5",
    "arguments": {"channel": "{{ detectors }}:STRAIN"},
}


@dataclass(frozen=True)
class Component:
    """One seeded component of a configuration: a source, or a network's noise or glitches.

    Attributes:
        name: The name its seed is derived from, such as ``sources/bbh`` or ``networks/triangle/noise``.
        seed: Its seed.
        derived: Whether the seed was derived from the master seed; False when the file gives it.
        streams: The streams generated from it.
    """

    name: str
    seed: int
    derived: bool
    streams: tuple[str, ...]


@dataclass(frozen=True)
class NetworkStrain:
    """The strain of one network's detectors: the sum of its streams, with random offsets if it has noise.

    Attributes:
        streams: The streams that add up to it.
        directory: Where its files go, relative to the working directory.
        file_name: The template of their names, with ``detectors``, ``start_time`` and ``duration``.
        channel: The template of their channel.
    """

    streams: tuple[str, ...]
    directory: str
    file_name: str
    channel: str


def declares_networks(raw: Any) -> bool:
    """Whether a parsed configuration uses the ``sources`` and ``networks`` layout."""
    return isinstance(raw, Mapping) and not LAYOUT_KEYS.isdisjoint(raw)


def _section(value: Any, where: str, allowed: frozenset[str] | None = None) -> dict[str, Any]:
    """*value* as a mapping holding only *allowed* keys; None, an empty section, is an empty mapping."""
    if value is None:
        value = {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{where} must be a mapping, got {type(value).__name__}.")
    if allowed is not None:
        unknown = sorted(str(key) for key in value if key not in allowed)
        if unknown:
            raise ValueError(
                f"{where} has unrecognised key(s) {', '.join(unknown)}; it takes {', '.join(sorted(allowed))}."
            )
    return dict(value)


def _named_sections(raw: Mapping[str, Any], key: str) -> dict[str, Any]:
    """The non-empty mapping from component name to component under *key*."""
    sections = raw.get(key)
    if not isinstance(sections, Mapping) or not sections:
        raise ValueError(f"'{key}' must be a non-empty mapping from name to settings.")
    for name in sections:
        if not isinstance(name, str) or not _NAME.fullmatch(name):
            raise ValueError(
                f"The name {name!r} under '{key}' is not allowed: use letters, digits, '.', '_' and '-', starting "
                "with a letter or digit."
            )
    return dict(sections)


def _checked_seed(value: Any, where: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{where} must be a non-negative integer, got {value!r}.")
    return value


def _refuse_keys(settings: Mapping[str, Any], where: str, reasons: Mapping[str, str]) -> None:
    """Refuse a setting this layout fills in itself, saying where it belongs. ``-`` and ``_`` are one key."""
    for key in settings:
        reason = reasons.get(str(key).replace("_", "-"))
        if reason:
            raise ValueError(f"{where} sets '{key}': {reason}")


def _arguments(settings: Mapping[str, Any], where: str, seed_belongs: str) -> dict[str, Any]:
    arguments = _section(settings.get("arguments"), f"'arguments' of {where}")
    _refuse_keys(arguments, f"'arguments' of {where}", {SEED_KEY: seed_belongs})
    return arguments


def _seconds(value: Any, where: str) -> float:
    """*value* as a run reads it, with ``float``, so that text such as ``1e9``, which YAML does not read as a number, works.

    A whole number is returned as an integer.
    """
    try:
        number = math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError, OverflowError):
        number = math.nan
    if not math.isfinite(number):
        shown = repr(value) if len(str(value)) <= _LONGEST_SHOWN else f"{str(value)[:_LONGEST_SHOWN]}..."
        raise ValueError(f"{where} must be a number of seconds, got {shown}.")
    return int(number) if number.is_integer() else number


def _span(raw_globals: Mapping[str, Any]) -> tuple[float, float]:
    """GPS start and end of the run's data. A run without a start time starts at 0, so its span does."""
    given = next((value for key, value in raw_globals.items() if _folded(key) == "simulator_arguments"), None) or {}
    settings = {"start_time": 0, "duration": 4, **{_folded(key): value for key, value in given.items()}}
    for key in ("start_time", "duration"):
        settings[key] = _seconds(settings[key], f"'{key.replace('_', '-')}' in 'globals.simulator-arguments'")
    if settings["duration"] <= 0:
        raise ValueError(f"'duration' in 'globals.simulator-arguments' must be positive, got {settings['duration']!r}.")
    try:
        count = resolve_max_samples({}, settings)
        span = count * float(settings["duration"]) + (count - 1) * resolve_segment_gap({}, settings)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"'globals.simulator-arguments' does not give the span of the data: {error}") from error
    start = settings["start_time"]
    return start, start + (int(span) if span.is_integer() else span)


def _folded(key: Any) -> str:
    return str(key).replace("-", "_")


def _population(name: str, settings: dict[str, Any], seed: int, span: tuple[float, float]) -> dict[str, Any]:
    """The source's population, given the seed and the run's span where its backend takes them."""
    where = f"the population of source '{name}'"
    if not settings.get("backend"):
        raise ValueError(f"Source '{name}' needs a population with a 'backend'.")
    seed_belongs = f"give it as '{SOURCES_KEY}.{name}.{SEED_KEY}', beside 'population'."
    _refuse_keys(settings, f"'population' of source '{name}'", {SEED_KEY: seed_belongs})
    arguments = _arguments(settings, where, seed_belongs)
    try:
        accepted = inspect.signature(resolve_backend_class("population", settings["backend"])).parameters
    except (ImportError, AttributeError, TypeError, ValueError) as error:
        raise ValueError(f"The backend of {where} cannot be used: {error}") from error
    if SEED_KEY in accepted:
        arguments[SEED_KEY] = seed
    for names, value in zip(_SPAN_ARGUMENTS, span, strict=True):
        for key in names:
            if key in accepted:
                arguments.setdefault(key, value)
    return {**settings, "arguments": arguments}


def _without_component(value: Any, component: str) -> Any:
    """*value* with ``{{ component }}`` written out in every string."""
    if isinstance(value, str):
        return _COMPONENT_VARIABLE.sub(component.upper(), value)
    if isinstance(value, Mapping):
        return {key: _without_component(item, component) for key, item in value.items()}
    if isinstance(value, list):
        return [_without_component(item, component) for item in value]
    return value


class _Expansion:
    """The streams and components of one configuration, collected as its networks are read."""

    def __init__(self, raw: Mapping[str, Any]) -> None:
        self.master = _checked_seed(raw.get(SEED_KEY), "The master seed, 'seed' at the top level,")
        self.globals = _section(raw.get("globals"), "'globals'")
        self.output = {**_DEFAULT_OUTPUT, **_section(raw.get("output"), "'output'", _OUTPUT_KEYS)}
        self.batch = raw.get("batch")
        self.streams: dict[str, dict[str, Any]] = {}
        self._components: dict[str, Component] = {}
        for key, value in self.globals.items():
            if _folded(key) == "simulator_arguments":
                _refuse_keys(
                    _section(value, f"'globals.{key}'"),
                    f"'globals.{key}'",
                    {SEED_KEY: "the master seed is 'seed' at the top level."},
                )

    def directory(self, key: str) -> str:
        """The configured ``output`` or ``metadata`` directory of the whole run."""
        found = next((value for name, value in self.globals.items() if _folded(name) == f"{key}_directory"), None)
        return str(found or key)

    def seed(self, name: str, settings: Mapping[str, Any]) -> tuple[int, bool]:
        """The seed of the component *name*, and whether it was derived."""
        if settings.get(SEED_KEY) is not None:
            return _checked_seed(settings[SEED_KEY], f"The seed of {name}"), False
        return derive_seed(self.master, *name.split("/")), True

    def add(  # one stream's parts, named at each call
        self,
        *,
        network: str,
        component: str,
        name: str,
        seed: tuple[int, bool],
        orchestration: dict[str, Any],
        batch: Any,
        run_seed: bool = False,
    ) -> None:
        """Add the stream that *network* generates from the component *name*."""
        stream = f"{network}-{component}"
        if stream in self.streams:
            raise ValueError(
                f"Two components would both be the stream '{stream}': its name joins the network's and the "
                "source's. Rename one of them."
            )
        own_globals: dict[str, Any] = {
            "output-directory": f"{self.directory('output')}/{network}",
            "metadata-directory": f"{self.directory('metadata')}/{network}/{component}",
        }
        if run_seed:
            own_globals["simulator-arguments"] = {SEED_KEY: seed[0]}
        declared: dict[str, Any] = {"globals": own_globals, "orchestration": orchestration}
        if batch is not None:
            own = _section(batch, f"'batch' of {name}")
            _refuse_two_spellings(own, f"'batch' of {name}")
            declared["batch"] = _merged(_section(self.batch, "'batch'"), own)
        self.streams[stream] = declared
        known = self._components.get(name)
        self._components[name] = Component(name, *seed, streams=(*(known.streams if known else ()), stream))

    def frame_output(self, component: str) -> dict[str, Any]:
        """The output section of the frames of *component*."""
        return {"output_directory": component, **_without_component(self.output, component)}

    @property
    def components(self) -> tuple[Component, ...]:
        """Every component, in the order the networks use them."""
        return tuple(self._components.values())


def _refuse_two_spellings(batch: Mapping[str, Any], where: str) -> None:
    from gwmock.cli.utils.streams import refuse_two_spellings  # noqa: PLC0415  # streams imports this module

    refuse_two_spellings(batch, where, "")


def _merged(shared: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    from gwmock.cli.utils.streams import merge_globals  # noqa: PLC0415  # streams imports this module

    return merge_globals(shared, override)


def _read_network(expansion: _Expansion, name: str, network: dict[str, Any], sources: Mapping[str, Any]) -> list[str]:
    """Add every stream of one network, and return the sources it consumes."""
    detectors = network.get("detectors")
    if not isinstance(detectors, list) or not detectors:
        raise ValueError(f"Network '{name}' needs 'detectors', a non-empty list.")
    consumed = network.get(SOURCES_KEY)
    consumed = [] if consumed is None else consumed
    if not isinstance(consumed, list):
        raise ValueError(f"'sources' of network '{name}' must be a list of names from the top-level 'sources'.")
    if NOISE not in network and "glitches" not in network and not consumed:
        raise ValueError(f"Network '{name}' generates nothing: give it 'noise', 'glitches' or 'sources'.")
    batch = network.get("batch")
    owned = {"detectors": "the network's 'detectors' apply.", "output": "the top-level 'output' applies."}

    if NOISE in network:
        settings = _section(network[NOISE], f"'noise' of network '{name}'", _NOISE_KEYS)
        arguments = _arguments(
            settings, f"the noise of network '{name}'", f"give it as '{NETWORKS_KEY}.{name}.{NOISE}.{SEED_KEY}'."
        )
        _refuse_keys(arguments, f"The noise of network '{name}'", owned)
        if "glitches" in arguments:
            raise ValueError(f"The noise of network '{name}' sets 'glitches': give them as 'glitches' of the network.")
        component = f"{NETWORKS_KEY}/{name}/{NOISE}"
        seed = expansion.seed(component, settings)
        section = {
            **{key: value for key, value in settings.items() if key == "backend"},
            "arguments": {**arguments, "detectors": detectors, SEED_KEY: seed[0]},
            "output": expansion.frame_output(NOISE),
        }
        orchestration: dict[str, Any] = {NOISE: section}
        if network.get("duty-cycle") is not None:
            orchestration["duty-cycle"] = network["duty-cycle"]
        expansion.add(
            network=name, component=NOISE, name=component, seed=seed, orchestration=orchestration, batch=batch
        )
    elif network.get("duty-cycle") is not None:
        raise ValueError(f"The duty cycle of network '{name}' needs its 'noise', which it is written with.")

    if "glitches" in network:
        settings = _section(network["glitches"], f"'glitches' of network '{name}'", _GLITCH_KEYS)
        models = settings.get("models")
        if not isinstance(models, list) or not models:
            raise ValueError(f"'glitches' of network '{name}' needs 'models', a non-empty list of glitch models.")
        component = f"{NETWORKS_KEY}/{name}/{GLITCH}"
        seed = expansion.seed(component, settings)
        section = {
            "arguments": {"glitches": models, "detectors": detectors, SEED_KEY: seed[0]},
            "output": expansion.frame_output(GLITCH),
        }
        expansion.add(
            network=name, component=GLITCH, name=component, seed=seed, orchestration={NOISE: section}, batch=batch
        )

    span = _span(expansion.globals)
    for source in consumed:
        if not isinstance(source, str) or source not in sources:
            raise ValueError(
                f"Network '{name}' consumes the source {source!r}, which is not declared; the sources are "
                f"{', '.join(sources) or 'none'}."
            )
        settings = sources[source]
        if "signal" not in settings:
            raise ValueError(f"Source '{source}' needs a 'signal' section.")
        signal = _section(settings["signal"], f"'signal' of source '{source}'")
        _refuse_keys(signal, f"'signal' of source '{source}'", owned)
        population = _section(settings.get("population"), f"'population' of source '{source}'")
        component = f"{SOURCES_KEY}/{source}"
        seed = expansion.seed(component, settings)
        expansion.add(
            network=name,
            component=source,
            name=component,
            seed=seed,
            orchestration={
                "population": _population(source, population, seed[0], span),
                "signal": {**signal, "detectors": detectors, "output": expansion.frame_output(source)},
            },
            batch=settings.get("batch"),
            run_seed=True,
        )
    return consumed


def expand_networks(raw: Mapping[str, Any]) -> tuple[dict[str, Any], tuple[Component, ...]]:
    """Expand sources and networks into the multi-stream configuration they stand for.

    Args:
        raw: The configuration as parsed from YAML, with top-level ``sources`` or ``networks``.

    Returns:
        The configuration in the ``streams`` layout, and its seeded components.

    Raises:
        ValueError: If the file is malformed, naming the component.
    """
    unknown = sorted(str(key) for key in raw if key not in _TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(
            f"A configuration with 'networks' does not take {', '.join(repr(key) for key in unknown)} at the top level; "
            f"it takes {', '.join(sorted(_TOP_LEVEL_KEYS))}."
        )
    sources = _named_sections(raw, SOURCES_KEY) if SOURCES_KEY in raw else {}
    for reserved in (NOISE, GLITCH, STRAIN):
        if reserved in sources:
            raise ValueError(f"A source cannot be named '{reserved}': a network's own files have that name.")
    _section(raw.get(MERGE_KEY), f"'{MERGE_KEY}'", _MERGE_KEYS)
    seal_paths(raw)
    # Every source, also one that no network consumes: a misspelt key is refused before the source is used.
    sources = {name: _section(settings, f"Source '{name}'", _SOURCE_KEYS) for name, settings in sources.items()}
    expansion = _Expansion(raw)
    used: set[str] = set()
    for name, settings in _named_sections(raw, NETWORKS_KEY).items():
        used.update(_read_network(expansion, name, _section(settings, f"Network '{name}'", _NETWORK_KEYS), sources))
    unused = [name for name in sources if name not in used]
    if unused:
        logger.warning("No network consumes the source(s) %s, so they are not generated.", ", ".join(unused))
    expanded: dict[str, Any] = {"globals": expansion.globals, "streams": expansion.streams}
    if expansion.batch is not None:
        expanded["batch"] = expansion.batch
    return expanded, expansion.components


def seal_paths(raw: Mapping[str, Any]) -> tuple[str, str] | None:
    """The release directory and the archive of withheld files, or None for a file that does not ask for a seal.

    Raises:
        ValueError: If the section is malformed.
    """
    if SEAL_KEY not in raw:
        return None
    given = {"directory": "release", "archive": "withheld.tar", **_section(raw[SEAL_KEY], f"'{SEAL_KEY}'", _SEAL_KEYS)}
    for key, value in given.items():
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"'{key}' under '{SEAL_KEY}' must be a path, got {value!r}.")
    return given["directory"], given["archive"]


def network_strain(raw: Mapping[str, Any]) -> dict[str, NetworkStrain]:
    """What each network's merged strain is made of, and how its files are named.

    The name and channel are those of the streams without the component, unless ``merge`` gives them.

    Args:
        raw: A configuration that :func:`expand_networks` accepts.

    Raises:
        ValueError: If a name or channel uses a variable that merged strain does not have.
    """
    expansion = _Expansion(raw)
    given = _section(raw.get(MERGE_KEY), f"'{MERGE_KEY}'", _MERGE_KEYS)
    arguments = expansion.output["arguments"] or {}
    own = {
        "file_name": expansion.output["file_name"],
        "channel": arguments.get("channel") or _DEFAULT_OUTPUT["arguments"]["channel"],
    }
    for key, value in own.items():
        if not given.get(key) and not isinstance(value, str):
            raise ValueError(
                f"'{key}' under 'output' is a list, one entry per file, which gives the merged strain no name. Give "
                f"'{key}' under 'merge', with '{{{{ detectors }}}}' in it. The streams need not be run again."
            )
    file_name = given.get("file_name") or _COMPONENT_AND_SEPARATOR.sub("", own["file_name"])
    channel = given.get("channel") or _COMPONENT_AND_SEPARATOR.sub("", own["channel"])
    for key, value in (("file_name", file_name), ("channel", channel)):
        unknown = sorted(set(_VARIABLE.findall(value)) - {"detectors", "start_time", "duration"})
        if unknown:
            raise ValueError(
                f"The {key} of the merged strain, {value!r}, uses {', '.join(unknown)}; it can use detectors, "
                f"start_time and duration. Give '{key}' under 'merge'."
            )
    path = PurePosixPath(file_name)
    if path.is_absolute() or ".." in path.parts or path.suffix not in _FRAME_SUFFIXES:
        raise ValueError(
            f"The merged strain cannot be named {file_name!r}: it needs a name inside the network's 'strain' "
            f"directory that ends in {', '.join(_FRAME_SUFFIXES)}. Give 'file_name' under 'merge'."
        )
    if not all(part.strip() for part in channel.split(":")):
        raise ValueError(f"The merged strain cannot have the channel {channel!r}. Give 'channel' under 'merge'.")
    return {
        name: NetworkStrain(
            streams=tuple(
                f"{name}-{part}"
                for part, declared in (
                    (NOISE, NOISE in network),
                    (GLITCH, "glitches" in network),
                    *((source, True) for source in network.get(SOURCES_KEY) or []),
                )
                if declared
            ),
            directory=f"{expansion.directory('output')}/{name}/{STRAIN}",
            file_name=file_name,
            channel=channel,
        )
        for name, network in raw[NETWORKS_KEY].items()
    }
