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
import re
import textwrap
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from gwmock.cli.duty_cycle import SEGMENTS_FILE, SEGMENTS_XML_FILE
from gwmock.cli.utils.config import Config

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
        True when it is a mapping with a top-level ``streams`` key.
    """
    return isinstance(raw, Mapping) and STREAMS_KEY in raw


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
        both_mappings = isinstance(base, Mapping) and isinstance(value, Mapping)
        merged[key] = merge_globals(base, value) if both_mappings else value
    return merged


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

#: What a template variable can render to, by name: times and counters are numbers, and a detector is
#: one interferometer token. A detector placeholder is replaced by the section's own tokens before names
#: are compared (``_with_detector_tokens``); this class covers a section whose detectors could not be
#: resolved. Any other variable may render to anything but a path separator.
_WORD = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_"
_VARIABLE_CHARACTERS = {
    "start_time": "0123456789.",
    "end_time": "0123456789.",
    "duration": "0123456789.",
    "counter": "0123456789",
    "detectors": _WORD,
    "detector": _WORD,
}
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
    detectors = _section_detectors(config)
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


def _section_detectors(config: Config) -> dict[str, list[str]]:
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
    """The names a template placeholder can take: every attribute a running orchestrator has.

    gwmock fills ``{{ name }}`` with the orchestrator's attribute of that name (``expand_template_variables``),
    so the names are the class's attributes plus every ``self.<name>`` the classes it is built from assign.
    """
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator  # noqa: PLC0415  # heavy; needed only here

    names = set(dir(AdapterOrchestrator))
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
    placeholder = re.compile(r"\{\{\s*detectors?\s*\}\}")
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


def _name_pattern(file_name: str, is_template: bool = True) -> list[str | frozenset[str]]:
    """A file name as a sequence of literal characters and variables (the characters each may take)."""
    if not is_template:
        return list(file_name)
    pattern: list[str | frozenset[str]] = []
    position = 0
    for match in _TEMPLATE_VARIABLE.finditer(file_name):
        pattern.extend(file_name[position : match.start()])
        variable = match.group(1)
        allowed = _VARIABLE_CHARACTERS.get(variable)
        pattern.append(frozenset(allowed) if allowed is not None else _ANY_BUT_SEPARATOR)
        position = match.end()
    pattern.extend(file_name[position:])
    return pattern


#: Stands for "any character but a path separator" in a variable that is not one of the known ones.
_ANY_BUT_SEPARATOR = frozenset({"<any>"})


def _accepts(item: str | frozenset[str], character: str) -> bool:
    """Whether one pattern item (a literal or a variable) can produce the character."""
    if isinstance(item, str):
        return item == character
    return character != "/" if item is _ANY_BUT_SEPARATOR else character in item


def _names_can_coincide(
    first: str, second: str, first_is_template: bool = True, second_is_template: bool = True
) -> bool:
    """Whether two file-name templates can render to the same name.

    Each variable renders to one or more of the characters it may take. The two names coincide when
    some name matches both patterns, which is decided over pairs of positions: a variable may stay
    where it is after consuming a character, or move on.
    """
    a, b = _name_pattern(first, first_is_template), _name_pattern(second, second_is_template)
    alphabet = {item for item in a + b if isinstance(item, str)}
    for item in a + b:
        if not isinstance(item, str):
            alphabet |= set(item) if item is not _ANY_BUT_SEPARATOR else {"\0"}
    # States: (i, j, entered_i, entered_j), where entered says the variable at i (or j) has consumed a
    # character already, so it may move on without consuming another.
    start = (0, 0, False, False)
    seen = {start}
    frontier = [start]
    while frontier:
        i, j, entered_i, entered_j = frontier.pop()
        if i == len(a) and j == len(b):
            return True
        # A variable that has consumed a character may finish without consuming a character.
        moves = []
        if entered_i:
            moves.append((i + 1, j, False, entered_j))
        if entered_j:
            moves.append((i, j + 1, entered_i, False))
        if i < len(a) and j < len(b):
            for character in alphabet:
                if _accepts(a[i], character) and _accepts(b[j], character):
                    next_i, next_entered_i = (i + 1, False) if isinstance(a[i], str) else (i, True)
                    next_j, next_entered_j = (j + 1, False) if isinstance(b[j], str) else (j, True)
                    moves.append((next_i, next_j, next_entered_i, next_entered_j))
        for state in moves:
            if state not in seen:
                seen.add(state)
                frontier.append(state)
    return False


def _refuse_shared_destinations(configs: Mapping[str, Config]) -> None:
    """Refuse streams that would write the same metadata records or output files.

    gwmock names a run's metadata records by batch number alone, so two streams with one metadata
    directory overwrite each other's records. Two streams writing in one directory overwrite each
    other's files when their file-name templates can render to one name, whatever the variables'
    values: the check does not depend on the values these streams happen to give them.
    """
    metadata_owner: dict[Path, str] = {}
    written: dict[Path, list[tuple[str, str, str, bool]]] = {}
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
        for section, directory, file_name, is_template in _output_targets(config):
            in_directory = written.setdefault(_directory_key(name, directory), [])
            for owner, owner_section, owner_name, owner_is_template in in_directory:
                if owner != name and _names_can_coincide(owner_name, file_name, owner_is_template, is_template):
                    raise ValueError(
                        f"Streams '{owner}' ({owner_section}) and '{name}' ({section}) can both write the same "
                        f"file in {directory}: {owner_name!r} and {file_name!r} can name one file, so one stream "
                        "would overwrite the other's. Give each stream its own output directory or file name."
                    )
            in_directory.append((name, section, file_name, is_template))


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
            stream_globals = merge_globals(shared_globals, _mapping(stream.get("globals"), "'globals'"))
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

    Args:
        file_name: The configuration file.
        encoding: Its encoding.

    Returns:
        Each stream's configuration by name, in the file's order; None when the file declares no
        streams (it is then an ordinary configuration, read with ``load_config``).

    Raises:
        FileNotFoundError: If the file does not exist.
        ValueError: If it cannot be parsed, or a stream is invalid (naming the stream).
    """
    if not file_name.exists():
        raise FileNotFoundError(f"Configuration file not found: {file_name}")
    try:
        with file_name.open(encoding=encoding) as handle:
            raw = yaml.safe_load(handle)
    except yaml.YAMLError as error:
        raise ValueError(f"Failed to parse YAML configuration: {error}") from error
    if not is_multi_stream(raw):
        return None
    try:
        return expand_streams(raw)
    except ValueError as error:
        raise ValueError(f"Configuration validation failed: {error}") from error
