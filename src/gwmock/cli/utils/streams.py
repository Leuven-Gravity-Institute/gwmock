"""Configurations that declare several streams in one file.

A mock data challenge is made of several independent streams: noise, glitches and each source class,
often for more than one detector geometry. Each stream is one ordinary gwmock run. A multi-stream
configuration names them all in one file::

    globals:                       # shared by every stream
      simulator-arguments: {sampling-frequency: 8192, duration: 2048, ...}
      working-directory: .
    streams:
      triangle-noise:
        globals:                   # merged over the shared globals, key by key
          output-directory: output/triangle
          metadata-directory: metadata/triangle/noise
        orchestration:
          noise: {...}
      triangle-bbh:
        globals: {...}
        orchestration:
          population: {...}
          signal: {...}

Each stream expands to the single-stream configuration it would have as a file of its own: the
shared ``globals`` with the stream's ``globals`` merged over them (mappings merge key by key, any
other value is replaced; ``-`` and ``_`` spell the same key), the stream's ``orchestration``, and
the stream's ``batch`` or else the shared one. A stream therefore runs exactly as that file would.
"""

from __future__ import annotations

import ast
import functools
import inspect
import itertools
import re
import textwrap
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path, PurePath
from typing import Any

import yaml
from pydantic import ValidationError

from gwmock.cli.duty_cycle import SEGMENTS_FILE, SEGMENTS_XML_FILE
from gwmock.cli.utils.config import ChunkConfig, Config
from gwmock.cli.utils.networks import (
    NETWORKS_KEY,
    SOURCES_KEY,
    Component,
    NetworkStrain,
    declares_networks,
    expand_networks,
    network_strain,
)

#: The key that marks a multi-stream configuration.
STREAMS_KEY = "streams"

_TOP_LEVEL_KEYS = frozenset({"globals", "batch", STREAMS_KEY})
_STREAM_KEYS = frozenset({"globals", "orchestration", "batch"})
_STREAM_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def is_multi_stream(raw: Any) -> bool:
    """Whether a parsed configuration declares streams.

    Args:
        raw: The configuration as parsed from YAML.

    Returns:
        True when it is a mapping with top-level ``streams``, or with ``sources`` or ``networks``, which
        expand to streams.
    """
    return isinstance(raw, Mapping) and (STREAMS_KEY in raw or declares_networks(raw))


def _same_key(key: Any) -> Any:
    return key.replace("_", "-") if isinstance(key, str) else key


def merge_globals(shared: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    """Merge a stream's globals over the shared ones.

    Mappings merge key by key, recursively; any other value in *override* replaces the shared one.
    Keys spelled with ``-`` and ``_`` are the same key, and the stream's spelling is kept.

    Args:
        shared: The shared globals.
        override: The stream's globals.

    Returns:
        A new mapping; neither argument is modified.
    """
    merged: dict[str, Any] = dict(shared)
    for key, value in override.items():
        existing = next((name for name in merged if _same_key(name) == _same_key(key)), None)
        base = merged.pop(existing) if existing is not None else None
        if isinstance(base, Mapping) and isinstance(value, Mapping):
            merged[key] = merge_globals(base, value)
        else:
            merged[key] = value
    return merged


#: Mappings whose keys gwmock hands on to a backend, waveform or scheduler: the names there are not gwmock's.
_KEYS_HANDED_ON = frozenset(
    {
        "arguments",
        "parameters",
        "waveform-arguments",
        "waveform-backend-arguments",
        "waveform-options",
        "resources",
        "submit",
    }
)

#: Those of them, by section, in which gwmock reads ``-`` as ``_`` first (``_normalize_keys``).
_KEYS_FOLDED = {"signal": {"arguments", "waveform-backend-arguments"}, "noise": {"arguments"}}


def refuse_two_spellings(mapping: Mapping[str, Any], where: str, section: str | None = None) -> None:
    """Refuse a mapping that spells one key with ``-`` and again with ``_``, at any depth.

    gwmock reads the two as one key and keeps one of the values. Where it hands the keys on as written they
    are two names, and both are kept. This looks at the parsed file, so a spelling that arrives through a
    YAML merge key counts like one written in place.

    Args:
        mapping: The mapping, as parsed.
        where: How messages name it.
        section: The orchestration section *mapping* is, ``""`` for another part of the file, or None for
            ``globals``, where :func:`merge_globals` reads every key both ways and no mapping is exempt.
    """
    spelt: dict[Any, Any] = {}
    for key in mapping:
        first = spelt.setdefault(_same_key(key), key)
        if first != key:
            raise ValueError(f"{where}: {first!r} and {key!r} are two spellings of one key; give only one of them.")
    for key, value in mapping.items():
        if not isinstance(value, Mapping):
            continue
        name = _same_key(key)
        if section is None or name not in _KEYS_HANDED_ON:
            refuse_two_spellings(value, f"{where}.{key}", None if section is None else "")
        elif name in _KEYS_FOLDED.get(section, ()):
            refuse_two_spellings(dict.fromkeys(value), f"{where}.{key}")


def _refuse_two_spellings_in_stream(stream: Mapping[str, Any]) -> None:
    for part, section in (("globals", None), ("batch", "")):
        if isinstance(stream.get(part), Mapping):
            refuse_two_spellings(stream[part], part, section)
    orchestration = stream["orchestration"]
    if not isinstance(orchestration, Mapping):
        return
    refuse_two_spellings(dict.fromkeys(orchestration), "orchestration")
    for section, settings in orchestration.items():
        if isinstance(settings, Mapping):
            refuse_two_spellings(settings, f"orchestration.{section}", _same_key(section))


def _mapping(value: Any, what: str) -> Mapping[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{what} must be a mapping, got {type(value).__name__}.")
    return value


def _resolved(working_directory: str, directory: str) -> Path:
    path = Path(directory)
    return path if path.is_absolute() else Path(working_directory) / path


#: The sections that write files, with the directory each falls back to when its output names none.
_WRITING_SECTIONS = (("signal", "signal"), ("noise", "noise"), ("duty_cycle", "duty-cycle"))

#: The files a duty-cycle section writes beside its state vectors, under fixed names (see
#: ``gwmock.cli.duty_cycle``): the segment lists, and one observing-segment file per interferometer.
_DUTY_CYCLE_FIXED_NAMES = (SEGMENTS_FILE, SEGMENTS_XML_FILE, "{{ detectors }}-observing-segments.txt")


@dataclass(frozen=True)
class _Variable:
    """What a template variable can render to, as a small automaton over characters.

    ``steps`` lists, for each state, the characters it takes and the state each leads to; ``None`` stands
    for any character but a path separator. State 0 is the start, and a value may end in ``ends``.
    """

    steps: tuple[tuple[tuple[str | None, int], ...], ...]
    ends: frozenset[int]

    def step(self, state: int, character: str) -> int | None:
        """The state after *character*, or None when the value cannot continue with it."""
        for characters, following in self.steps[state]:
            if character != "/" if characters is None else character in characters:
                return following
        return None

    def characters(self) -> str:
        """Every character named by a step."""
        return "".join(characters for step in self.steps for characters, _ in step if characters is not None)


def _one_or_more(characters: str | None) -> _Variable:
    return _Variable(steps=(((characters, 1),), ((characters, 1),)), ends=frozenset({1}))


_DIGITS = "0123456789"

#: A number as ``str`` writes it: an optional sign, digits, an optional fraction and an optional exponent
#: (``1000000000``, ``-1.5``, ``1e-05``). A dash elsewhere is not part of the number.
_NUMBER = _Variable(
    steps=(
        (("-", 1), (_DIGITS, 2)),
        ((_DIGITS, 2),),
        ((_DIGITS, 2), (".", 3), ("e", 5)),
        ((_DIGITS, 4),),
        ((_DIGITS, 4), ("e", 5)),
        (("+-", 6), (_DIGITS, 7)),
        ((_DIGITS, 7),),
        ((_DIGITS, 7),),
    ),
    ends=frozenset({2, 4, 7}),
)
_TOKEN = _one_or_more("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_")

#: What a template variable can render to, by name: times and counters are numbers, and a detector is
#: one interferometer token. A detector placeholder is replaced by the section's own tokens before names
#: are compared (``_with_detector_tokens``); its entry covers a section whose detectors could not be
#: resolved. Any other variable may render to anything but a path separator.
_VARIABLES = {
    "start_time": _NUMBER,
    "end_time": _NUMBER,
    "duration": _NUMBER,
    "counter": _one_or_more(_DIGITS),
    "detectors": _TOKEN,
}
_ANY_BUT_SEPARATOR = _one_or_more(None)
_TEMPLATE_VARIABLE = re.compile(r"\{\{\s*(\w+)\s*\}\}")


def _output_targets(config: Config) -> list[tuple[str, Path, str, bool]]:
    """The (section, directory, file name, whether it is a template) a stream writes, resolved as gwmock does.

    The base is the working directory joined with ``output-directory`` (``output`` when unset). Each
    section's directory is then resolved by the orchestrator's own rule, so the check cannot drift
    from where the files are written. A duty-cycle section also lists the files it writes under fixed names.
    """
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator  # noqa: PLC0415  # heavy; needed only here

    globals_config = config.globals
    base = _resolved(globals_config.working_directory or ".", globals_config.output_directory or "output")
    targets = []
    detectors = section_detectors(config)
    for section_name, fallback in _WRITING_SECTIONS:
        section = getattr(config.orchestration, section_name, None)
        if section is None:
            continue
        directory = AdapterOrchestrator._resolve_output_directory(base, section.output.output_directory, fallback)
        file_names = section.output.file_name
        # A list names one file per detector. The signal section expands each entry as a template; the
        # noise and duty-cycle sections write the entries as they are.
        is_template = isinstance(file_names, str) or section_name == "signal"
        names = [(str(name), is_template) for name in ([file_names] if isinstance(file_names, str) else file_names)]
        if section_name == "duty_cycle":
            names += [(name, True) for name in _DUTY_CYCLE_FIXED_NAMES]
        label = "duty-cycle" if section_name == "duty_cycle" else section_name
        tokens = detectors.get(section_name)
        for name, template in names:
            for rendered in _with_detector_tokens(name, tokens) if template else [name]:
                targets.append((label, directory, rendered, template))
    return targets


def output_directories(config: Config) -> dict[str, Path]:
    """The directory each kind of output file of a stream goes to: ``signal``, ``noise`` and ``duty-cycle``."""
    return {label: directory for label, directory, _, _ in _output_targets(config)}


def section_detectors(config: Config) -> dict[str, list[str]]:
    """The interferometer tokens each writing section names its files after, resolved as gwmock does.

    A network alias such as ``ET-Triangle-Sardinia`` becomes its tokens (``ET1_SARD``, ...). A section whose
    detectors cannot be resolved here is left out, and its detector placeholders stay variables.
    """
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator  # noqa: PLC0415  # heavy; needed only here

    try:
        noise_arguments, _, _, resolved = AdapterOrchestrator._resolve_detectors_and_noise_args(
            config.orchestration, {}
        )
    except Exception:  # the run reports a detector error; the check only loses precision
        return {}
    detectors = {"signal": list(resolved)} if config.orchestration.signal is not None else {}
    if config.orchestration.noise is not None:
        detectors["noise"] = list(noise_arguments.get("detectors", []))
    detectors["duty_cycle"] = AdapterOrchestrator.duty_cycle_detectors_of(
        config.orchestration, noise_arguments, resolved
    )
    return detectors


@functools.cache
def _template_variable_names() -> frozenset[str]:
    """The names a template placeholder can take: every attribute holding a value in a running orchestrator.

    gwmock fills ``{{ name }}`` with the orchestrator's attribute of that name (``expand_template_variables``),
    so the names are the class's attributes plus every ``self.<name>`` the classes it is built from assign.
    Methods are left out: one would be written into the name as ``<bound method ...>``.
    """
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator  # noqa: PLC0415  # heavy; needed only here

    names = {
        name
        for name in dir(AdapterOrchestrator)
        if not name.startswith("__")
        and not callable(attribute := inspect.getattr_static(AdapterOrchestrator, name))
        and not isinstance(attribute, classmethod)
    }
    for cls in AdapterOrchestrator.__mro__:
        try:
            source = textwrap.dedent(inspect.getsource(cls))
        except (OSError, TypeError):  # a built-in base has no source and assigns nothing on self
            continue
        names.update(
            node.attr
            for node in ast.walk(ast.parse(source))
            if isinstance(node, ast.Attribute)
            and isinstance(node.ctx, ast.Store)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
        )
    return frozenset(names)


def _strings(value: Any) -> list[str]:
    """Every string inside a configuration value, however deeply nested."""
    if isinstance(value, str):
        return [value]
    if isinstance(value, Mapping):
        return [text for item in value.values() for text in _strings(item)]
    if isinstance(value, list | tuple):
        return [text for item in value for text in _strings(item)]
    return []


def _refuse_unknown_template_variables(name: str, config: Config) -> None:
    """Refuse a placeholder gwmock cannot fill, before any stream runs.

    The run fills every placeholder in a stream's configuration when it writes that stream's metadata, and
    the file names when it writes frames; a name the orchestrator lacks fails there, after the streams
    before it have run.
    """
    known = _template_variable_names()
    for text in _strings(config.model_dump(by_alias=True, exclude_none=True)):
        for label in _TEMPLATE_VARIABLE.findall(text):
            if label not in known:
                raise ValueError(
                    f"Stream '{name}': the template variable '{label}' in {text!r} is not one gwmock can fill in."
                )


def _with_detector_tokens(file_name: str, tokens: list[str] | None) -> list[str]:
    """A template once per interferometer token, the token written where it names a detector.

    Each file is named after one interferometer, so every detector placeholder in one name takes the
    same token. Without tokens, or without a detector placeholder, the template is returned as it is.
    """
    placeholder = re.compile(r"\{\{\s*detectors\s*\}\}")
    if not tokens or not placeholder.search(file_name):
        return [file_name]
    return [placeholder.sub(token, file_name) for token in tokens]


def _same_directory_key(directory: Path) -> Path:
    """One key per directory, however it is spelt.

    Every stream runs from the same process directory, so two spellings name one directory when they
    resolve to the same absolute path: ``metadata/../metadata/noise`` and ``metadata/noise``, a path
    through a symbolic link and its target, or a relative and an absolute path. ``resolve`` does all
    of these without requiring the directory to exist yet.
    """
    return directory.resolve(strict=False)


def _name_pattern(file_name: str, is_template: bool = True) -> list[str | _Variable]:
    """A file name as a sequence of literal characters and variables."""
    if not is_template:
        return list(file_name)
    pattern: list[str | _Variable] = []
    position = 0
    for match in _TEMPLATE_VARIABLE.finditer(file_name):
        pattern.extend(file_name[position : match.start()])
        pattern.append(_VARIABLES.get(match.group(1), _ANY_BUT_SEPARATOR))
        position = match.end()
    pattern.extend(file_name[position:])
    return pattern


def _advance(pattern: list[str | _Variable], position: int, state: int, character: str) -> tuple[int, int] | None:
    """Where a pattern stands after producing one more character, or None when it cannot."""
    item = pattern[position]
    if isinstance(item, str):
        return (position + 1, 0) if item == character else None
    following = item.step(state, character)
    return None if following is None else (position, following)


def _can_leave(pattern: list[str | _Variable], position: int, state: int) -> bool:
    """Whether the pattern stands in a variable whose value may end here."""
    if position == len(pattern):
        return False
    item = pattern[position]
    return isinstance(item, _Variable) and state in item.ends


def _patterns_can_coincide(a: list[str | _Variable], b: list[str | _Variable]) -> bool:
    """Whether some name matches both patterns, decided over pairs of positions (and states within variables)."""
    # One stand-in serves for every character neither pattern names.
    alphabet = {"\0"}.union(*(item if isinstance(item, str) else item.characters() for item in a + b))
    start = ((0, 0), (0, 0))
    seen = {start}
    frontier = [start]
    while frontier:
        first, second = frontier.pop()
        if first[0] == len(a) and second[0] == len(b):
            return True
        moves = []
        if _can_leave(a, *first):
            moves.append(((first[0] + 1, 0), second))
        if _can_leave(b, *second):
            moves.append((first, (second[0] + 1, 0)))
        if first[0] < len(a) and second[0] < len(b):
            literal = next((item for item in (a[first[0]], b[second[0]]) if isinstance(item, str)), None)
            for character in alphabet if literal is None else literal:
                next_first, next_second = _advance(a, *first, character), _advance(b, *second, character)
                if next_first is not None and next_second is not None:
                    moves.append((next_first, next_second))
        for move in moves:
            if move not in seen:
                seen.add(move)
                frontier.append(move)
    return False


#: How many positions :func:`_can_render` tries before it stops; a long name with several repeated variables
#: has far more, and an ordinary one far fewer.
_MAX_POSITIONS = 100_000


def _can_render(template: str, text: str) -> bool:
    """Whether a template can render to *text* with each variable taking one value throughout.

    After :data:`_MAX_POSITIONS` positions without an answer it says yes, which can only refuse too much.
    """
    # Literals at even places, the variables between them at odd ones.
    parts = _TEMPLATE_VARIABLE.split(template)

    @functools.cache
    def fits(index: int, start: int, bound: frozenset[tuple[str, str]]) -> bool:
        """Whether ``parts[index:]`` can render to ``text[start:]``; *bound* holds the values used again."""
        if fits.cache_info().misses > _MAX_POSITIONS:
            return True
        if not text.startswith(parts[index], start):
            return False
        start += len(parts[index])
        if index == len(parts) - 1:
            return start == len(text)
        name, later = parts[index + 1], set(parts[index + 3 :: 2])
        kept = frozenset(item for item in bound if item[0] in later)
        value = dict(bound).get(name)
        if value is not None:
            return text.startswith(value, start) and fits(index + 2, start + len(value), kept)
        variable = _VARIABLES.get(name, _ANY_BUT_SEPARATOR)
        state: int | None = 0
        for end in range(start + 1, len(text) + 1):
            state = variable.step(state, text[end - 1])
            if state is None:
                break
            value = text[start:end]
            if name in later and text.find(value, end) < 0:
                break
            if state in variable.ends and fits(index + 2, end, kept | {(name, value)} if name in later else kept):
                return True
        return False

    return fits(0, 0, frozenset())


def _names_can_coincide(a: tuple[str, bool], b: tuple[str, bool]) -> bool:
    """Whether two file names, each given with whether it is a template, can be one name.

    A variable used twice in a template takes one value in both places. That is checked against a name
    without variables; between two templates each use counts on its own, which can only refuse too much.
    """
    if not _patterns_can_coincide(_name_pattern(*a), _name_pattern(*b)):
        return False
    for (template, is_template), (other, other_is_template) in ((a, b), (b, a)):
        used = _TEMPLATE_VARIABLE.findall(template) if is_template else []
        other_is_fixed = not (other_is_template and _TEMPLATE_VARIABLE.search(other))
        if len(used) != len(set(used)) and other_is_fixed:
            return _can_render(template, other)
    return True


def segment_timing(config: Config) -> dict[str, float]:
    from gwmock.cli.utils.config_resolution import resolve_timing  # noqa: PLC0415

    return resolve_timing({key.replace("-", "_"): value for key, value in config.globals.simulator_arguments.items()})


def segment_starts(config: Config) -> list[float]:
    """The GPS start of every segment of a stream, added up as the run does.

    With a duration such as 0.2 s, multiples of it differ from these in the last bits.
    """
    timing = segment_timing(config)
    steps = itertools.repeat(timing["duration"] + timing["segment_gap"], int(timing["max_samples"]) - 1)
    return list(itertools.accumulate(steps, initial=timing["start_time"]))


#: The template variables whose value in each segment follows from the configuration's timing alone.
_TIMING_VARIABLES = (
    "counter",
    "start_time",
    "end_time",
    "duration",
    "segment_gap",
    "sampling_frequency",
    "max_samples",
    "total_duration",
    "final_end_time",
    "analysed_livetime",
    "segment_sample_count",
)


def _values_by_segment(config: Config) -> Iterator[dict[str, str]]:
    """The text of every timing variable in each segment, from the class that gives a run its own."""
    from astropy.units import Quantity  # noqa: PLC0415

    from gwmock.cli.utils.template import expand_template_variables  # noqa: PLC0415
    from gwmock.mixin.time_series import TimeSeriesMixin  # noqa: PLC0415
    from gwmock.simulator.base import Simulator  # noqa: PLC0415

    class Timing(TimeSeriesMixin, Simulator):
        """The timing of a run, without what it generates."""

    timing: dict[str, Any] = {**segment_timing(config)}
    segment = Timing(**timing)
    for counter, start in enumerate(segment_starts(config)):
        segment.counter, segment.start_time = counter, Quantity(start, unit="s")
        yield {name: expand_template_variables(f"{{{{ {name} }}}}", segment) for name in _TIMING_VARIABLES}


def refuse_repeated_names(config: Config, merged: str | None = None) -> None:
    """Refuse file names that do not tell the segments of a stream apart, since each would replace the one before.

    Args:
        config: The stream's configuration.
        merged: The file name of the merged strain, to check it instead of the stream's own.

    Raises:
        ValueError: If two segments have one file name, whatever the detector.
    """
    targets = (
        [("merge", Path(), merged, True)] if merged is not None else _output_targets(config)
    )  # each with a detector's own name, so two of one segment were compared when the file was read
    # The segment lists cover the whole run, and are the same in every segment.
    lists = {
        name
        for fixed in _DUTY_CYCLE_FIXED_NAMES
        for name in _with_detector_tokens(fixed, section_detectors(config).get("duty_cycle"))
    }
    resolved = functools.cache(Path.resolve)  # one directory can be spelled in several ways
    owner: dict[Path, tuple[int, int]] = {}
    for segment, values in enumerate(_values_by_segment(config)):
        for index, (section, directory, name, is_template) in enumerate(targets):
            filled = name
            if is_template:
                filled = _TEMPLATE_VARIABLE.sub(lambda match, values=values: values.get(match[1], match[0]), name)
            path = directory / filled
            before = owner.setdefault(resolved(path.parent) / path.name, (segment, index))
            is_list = section == "duty-cycle" and name in lists
            if before[0] != segment and not (is_list and before[1] == index):
                raise ValueError(
                    f"The file name {name!r} is the same for several segments, or as {targets[before[1]][2]!r} in "
                    "another segment, so one file would replace the other. Put '{{ start_time }}' in it."
                )


def _coincide_in_a_segment(config: Config, a: tuple[str, bool], b: tuple[str, bool]) -> bool:
    """Whether two file names of one stream are one name in a segment of its run.

    Both have the segment's timing there. Any other variable may have any value, which can only refuse too much.
    """
    if not _names_can_coincide(a, b):
        return False

    def filled_in(name: tuple[str, bool], values: Mapping[str, str]) -> tuple[str, bool]:
        text, is_template = name
        if is_template:
            text = _TEMPLATE_VARIABLE.sub(lambda match: values.get(match.group(1), match.group()), text)
        return text, is_template

    try:
        for values in _values_by_segment(config):
            one, other = filled_in(a, values), filled_in(b, values)
            known = not any(is_template and _TEMPLATE_VARIABLE.search(text) for text, is_template in (one, other))
            if one[0] == other[0] if known else _names_can_coincide(one, other):
                return True
    except (TypeError, ValueError):
        return True  # timing that no run accepts
    return False


def _written_path(stream: str, directory: Path, file_name: str, is_template: bool) -> tuple[Path, str]:
    """The directory a file name lands in, resolved, and the name within it.

    The writers join the name to the directory, and a name may itself hold directories (``../b/x.gwf``)
    or be absolute. A directory that depends on a variable cannot be resolved before the run gives the
    variable its value (it may be, or hold, a symbolic link to another stream's), so it is refused.
    """
    name = PurePath(file_name)
    if is_template and _TEMPLATE_VARIABLE.search(str(name.parent)):
        raise ValueError(
            f"Stream '{stream}': {file_name!r} has a template variable in a directory. In a multi-stream file only "
            "'{{ detectors }}' may stand there; put the others in the file's own name, so that streams writing "
            "the same file can be told before they run."
        )
    return _directory_key(stream, directory / name.parent), name.name


def _refuse_shared_destinations(configs: Mapping[str, Config]) -> None:
    """Refuse streams that would write the same metadata records or output files.

    gwmock names a run's metadata records by batch number alone, so two streams with one metadata
    directory overwrite each other's records. Two streams overwrite each other's files when they
    write in one directory, any directories in the file name included, and their file-name templates can
    render to one name, whatever the variables' values: the check does not depend on the values these
    streams happen to give them.
    """
    metadata_owner: dict[Path, str] = {}
    written: dict[Path, list[tuple[str, str, Path, tuple[str, bool]]]] = {}
    for name, config in configs.items():
        globals_config = config.globals
        metadata_directory = _resolved(
            globals_config.working_directory or ".", globals_config.metadata_directory or "metadata"
        )
        key = _directory_key(name, metadata_directory)
        if key in metadata_owner:
            raise ValueError(
                f"Streams '{metadata_owner[key]}' and '{name}' share the metadata directory {metadata_directory}: "
                "gwmock names its metadata records by batch number, so one stream would overwrite the other's. "
                "Give each stream its own 'metadata-directory'."
            )
        metadata_owner[key] = name
        own: list[tuple[Path, tuple[str, bool]]] = []
        for section, directory, file_name, is_template in _output_targets(config):
            resolved, own_name = _written_path(name, directory, file_name, is_template)
            for other_path, other_name in own:
                if _coincide_in_a_segment(config, other_name, (own_name, is_template)):
                    raise ValueError(
                        f"Stream '{name}' would write two files of one name: {str(other_path)!r} and "
                        f"{str(directory / file_name)!r}. Its records tell files apart by their names, whatever their "
                        "directories, so the two could not be checked. Put '{{ detectors }}' in the file's own name."
                    )
            own.append((directory / file_name, (own_name, is_template)))
            in_directory = written.setdefault(resolved, [])
            for owner, owner_section, owner_path, owner_name in in_directory:
                if owner != name and _names_can_coincide(owner_name, (own_name, is_template)):
                    raise ValueError(
                        f"Streams '{owner}' ({owner_section}) and '{name}' ({section}) can both write the same "
                        f"file: {str(owner_path)!r} and {str(directory / file_name)!r} can name one file, so one "
                        "stream would overwrite the other's. Give each stream its own output directory or file name."
                    )
            in_directory.append((name, section, directory / file_name, (own_name, is_template)))


def refuse_override_into_sibling(
    configs: Mapping[str, Config], stream: str, output_directory: str | None, metadata_directory: str | None
) -> None:
    """Refuse directory overrides that send one stream onto the files of another stream of its file.

    The file's own directories are checked when it is loaded. An override given for one stream replaces
    that stream's, and another stream may have written, or may be writing, where it points.

    Args:
        configs: Every stream's configuration, by name.
        stream: The stream the overrides apply to.
        output_directory: The output directory given in place of the stream's own, or None.
        metadata_directory: The metadata directory given in place of the stream's own, or None.

    Raises:
        ValueError: If the stream would then write the same metadata records or files as another.
    """
    # An override is relative to the process's directory, not to the stream's working directory.
    overrides = {
        field: str(Path(directory).absolute())
        for field, directory in (("output_directory", output_directory), ("metadata_directory", metadata_directory))
        if directory
    }
    config = configs[stream]
    effective = config.model_copy(update={"globals": config.globals.model_copy(update=overrides)})
    _refuse_shared_destinations({**configs, stream: effective})


def _directory_key(stream: str, directory: Path) -> Path:
    """The directory as compared, naming the stream when the path cannot be resolved at all."""
    try:
        return _same_directory_key(directory)
    except (OSError, ValueError) as error:
        raise ValueError(f"Stream '{stream}': the directory {str(directory)!r} cannot be used: {error}") from error


def expand_streams(raw: Mapping[str, Any]) -> dict[str, Config]:
    """Expand a multi-stream configuration into one validated configuration per stream.

    Args:
        raw: The configuration as parsed from YAML, with a top-level ``streams`` key.

    Returns:
        Each stream's configuration, by stream name, in the order the file lists them.

    Raises:
        ValueError: If the file or any stream is malformed (naming the stream), or if two streams
            would write the same metadata records or output files.
    """
    unknown = sorted(str(key) for key in raw if key not in _TOP_LEVEL_KEYS)
    if unknown:
        raise ValueError(
            f"A multi-stream configuration takes only 'globals', 'batch' and 'streams' at the top level; "
            f"move {', '.join(repr(key) for key in unknown)} into the streams that use it."
        )
    shared_globals = _mapping(raw.get("globals"), "'globals'")
    shared_batch = raw.get("batch")
    _refuse_two_spellings_in_stream({"globals": shared_globals, "batch": shared_batch, "orchestration": None})
    streams = raw.get(STREAMS_KEY)
    if not isinstance(streams, Mapping) or not streams:
        raise ValueError("'streams' must be a non-empty mapping from stream name to stream.")

    configs: dict[str, Config] = {}
    for name, stream in streams.items():
        if not isinstance(name, str) or not _STREAM_NAME.fullmatch(name):
            raise ValueError(
                f"Stream name {name!r} is not allowed: use letters, digits, '.', '_' and '-', starting with "
                "a letter or digit."
            )
        if not isinstance(stream, Mapping):
            raise ValueError(f"Stream '{name}' must be a mapping, got {type(stream).__name__}.")
        unknown = sorted(str(key) for key in stream if key not in _STREAM_KEYS)
        if unknown:
            raise ValueError(
                f"Stream '{name}' has unrecognised key(s) {', '.join(unknown)}; a stream takes 'orchestration' "
                "and optionally 'globals' and 'batch'."
            )
        if "orchestration" not in stream:
            raise ValueError(f"Stream '{name}' has no 'orchestration' section.")
        try:
            own_globals = _mapping(stream.get("globals"), "'globals'")
            _refuse_two_spellings_in_stream(stream)
            stream_globals = merge_globals(shared_globals, own_globals)
            payload: dict[str, Any] = {"globals": stream_globals, "orchestration": stream["orchestration"]}
            batch = stream.get("batch", shared_batch)
            if batch is not None:
                payload["batch"] = batch
            configs[name] = Config(**payload)
        except (ValueError, ValidationError) as error:
            raise ValueError(f"Stream '{name}': {error}") from error
    for name, config in configs.items():
        _refuse_unknown_template_variables(name, config)
    _refuse_shared_destinations(configs)
    return configs


def _refuse_repeated_keys(node: yaml.Node | None) -> None:
    """Refuse a mapping that gives one key twice, anywhere in the document.

    YAML's loader keeps the last value, so a stream named twice would lose the first without a word.
    """
    seen: set[int] = set()
    frontier = [node]
    while frontier:
        current = frontier.pop()
        if current is None or id(current) in seen:  # an alias is the node it names
            continue
        seen.add(id(current))
        if isinstance(current, yaml.MappingNode):
            keys: set[tuple[str, str]] = set()
            for key, value in current.value:
                frontier += [key, value]
                if not isinstance(key, yaml.ScalarNode) or key.tag == "tag:yaml.org,2002:merge":
                    continue
                if (key.tag, key.value) in keys:
                    raise ValueError(
                        f"{key.value!r} is given twice in one mapping (line {key.start_mark.line + 1}); "
                        "only the last would be read. Rename or remove one."
                    )
                keys.add((key.tag, key.value))
        elif isinstance(current, yaml.SequenceNode):
            frontier += current.value


def select_streams(configs: Mapping[str, Config], names: list[str] | None) -> dict[str, Config]:
    """Return the streams named in *names*, in the file's order, or every stream when none are named.

    Args:
        configs: Every stream's configuration, by name.
        names: The stream names asked for, or None for all.

    Returns:
        The selected streams, by name.

    Raises:
        ValueError: If a name is not one of the file's streams.
    """
    if not names:
        return dict(configs)
    missing = [name for name in names if name not in configs]
    if missing:
        raise ValueError(
            f"No stream named {', '.join(repr(name) for name in missing)}; the file's streams are {', '.join(configs)}."
        )
    wanted = set(names)
    return {name: config for name, config in configs.items() if name in wanted}


def load_streams(file_name: Path, encoding: str = "utf-8") -> dict[str, Config] | None:
    """Read a multi-stream configuration file into one validated configuration per stream.

    See :func:`load_streams_and_components`, which also returns what the seeds belong to.
    """
    loaded = load_streams_and_components(file_name, encoding)
    return None if loaded is None else loaded[0]


def load_streams_and_components(
    file_name: Path, encoding: str = "utf-8"
) -> tuple[dict[str, Config], tuple[Component, ...]] | None:
    """Read a multi-stream configuration file into its streams and its seeded components.

    Args:
        file_name: The configuration file.
        encoding: Its encoding.

    Returns:
        Each stream's configuration by name, in the file's order, and the components of a file with
        ``networks`` (none for one with ``streams``). None when the file declares neither: it is then an
        ordinary configuration, read with ``load_config``.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If it cannot be parsed, or a stream is invalid (naming the stream).
    """
    if not file_name.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_name}")
    try:
        text = file_name.read_text(encoding=encoding)
        raw = yaml.safe_load(text)
    except yaml.YAMLError as error:
        raise ValueError(f"Failed to parse YAML configuration: {error}") from error
    if not is_multi_stream(raw):
        return None
    try:
        _refuse_repeated_keys(yaml.compose(text, Loader=yaml.SafeLoader))
        components: tuple[Component, ...] = ()
        if declares_networks(raw):
            raw, components = expand_networks(raw)
        return expand_streams(raw), components
    except ValueError as error:
        raise ValueError(f"Configuration validation failed: {error}") from error


def refuse_running_limits_without_effect(
    raw: Mapping[str, Any], configs: Mapping[str | None, Config] | Mapping[str, Config]
) -> None:
    """Refuse a 'max-running' that limits nothing, unless ``enabled: false`` keeps it for later.

    Only a stream of signals from a population of events can be split. A limit in the shared ``batch`` section is for
    those, so the other streams of the file may have it as well. It is a default: a stream may set another number, but
    at least one that can be split must have a limit.

    Args:
        raw: The configuration file as it is written.
        configs: The configuration of each of its streams by name, or its only one under None.

    Raises:
        ValueError: If a limit would have no effect.
    """

    def read(section: Any) -> ChunkConfig | None:
        """The chunks that *section* gives itself, if they have a limit."""
        chunks = ((section or {}).get("batch") or {}).get("chunks") or {}
        limited = any(_same_key(key) == "max-running" and value is not None for key, value in chunks.items())
        return ChunkConfig.model_validate(chunks) if limited else None

    def limits(chunks: ChunkConfig | None) -> bool:
        kept_for_later = chunks is not None and "enabled" in chunks.model_fields_set and not chunks.enabled
        return chunks is not None and chunks.max_running is not None and not kept_for_later

    networks = raw.get(NETWORKS_KEY) or {}
    # The section whose 'batch' is a stream's own: that of a source is merged over the shared one, that of an entry
    # of 'streams' replaces it.
    sections = dict(raw.get(STREAMS_KEY) or {})
    for network, settings in networks.items():
        sections |= {f"{network}-{name}": raw[SOURCES_KEY][name] for name in settings.get(SOURCES_KEY) or ()}
    split, unsplit = {}, {}
    for name, config in configs.items():
        signals = config.orchestration.noise is None and config.orchestration.population is not None
        (split if signals else unsplit)[name] = None if config.batch is None else config.batch.chunks

    shared = read(raw)
    taken = any(chunks is not None and chunks.max_running is not None for chunks in split.values())
    without_effect = [f"stream '{name}'" for name in unsplit if limits(read(sections.get(name)))]
    without_effect += [
        f"the noise and glitches of network '{network}'"
        for network, settings in networks.items()
        if read(settings) is not None
        and limits(ChunkConfig.model_validate(merge_globals(raw.get("batch") or {}, settings["batch"])["chunks"]))
    ]
    if limits(shared) and not taken:
        without_effect.append("the job" if None in configs else "any stream that takes the shared 'batch'")
    if without_effect:
        raise ValueError(
            f"'max-running' has no effect for {without_effect[0]}: only signals from a population of events and the "
            "merge can be split. Remove it, or add 'enabled: false' to keep it for later."
        )
    for name, chunks in split.items():
        if chunks is not None:
            chunks.refuse_limit_without_effect("the job" if name is None else f"stream '{name}'")


def load_network_strain(file_name: Path) -> tuple[dict[str, Config], dict[str, NetworkStrain]]:
    """Read a configuration with ``networks`` into its streams and what each network's merged strain is.

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If it is invalid or declares no networks.
    """
    streams = load_streams(file_name)
    raw = yaml.safe_load(file_name.read_text(encoding="utf-8"))
    if streams is None or not declares_networks(raw):
        raise ValueError(f"{file_name} declares no 'networks', so it does not say which streams to merge.")
    return streams, network_strain(raw)
