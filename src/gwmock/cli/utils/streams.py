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

import re
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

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

#: Stands for every file in a directory: the duty cycle writes fixed names (the segment lists and the
#: observing-segment files) beside its state vectors, so two duty-cycle sections may not share a directory.
_WHOLE_DIRECTORY = "*"


def _output_targets(config: Config) -> list[tuple[str, Path, str]]:
    """The (section, directory, file-name template) pairs a stream writes, resolved as gwmock resolves them.

    The base is the working directory joined with ``output-directory`` (``output`` when unset). Each
    section's directory is then resolved by the orchestrator's own rule, so the check cannot drift
    from where the files are written. A duty-cycle section claims its whole directory.
    """
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator  # noqa: PLC0415  # heavy; needed only here

    globals_config = config.globals
    base = _resolved(globals_config.working_directory or ".", globals_config.output_directory or "output")
    targets = []
    for section_name, fallback in _WRITING_SECTIONS:
        section = getattr(config.orchestration, section_name, None)
        if section is None:
            continue
        directory = AdapterOrchestrator._resolve_output_directory(base, section.output.output_directory, fallback)
        if section_name == "duty_cycle":
            targets.append(("duty-cycle", directory, _WHOLE_DIRECTORY))
            continue
        file_names = section.output.file_name
        for file_name in [file_names] if isinstance(file_names, str) else list(file_names):
            targets.append((section_name, directory, str(file_name)))
    return targets


def _same_directory_key(directory: Path) -> Path:
    """One key per directory, however it is spelt.

    Every stream runs from the same process directory, so two spellings name one directory when they
    resolve to the same absolute path: ``metadata/../metadata/noise`` and ``metadata/noise``, a path
    through a symbolic link and its target, or a relative and an absolute path. ``resolve`` does all
    of these without requiring the directory to exist yet.
    """
    return directory.resolve(strict=False)


def _refuse_shared_destinations(configs: Mapping[str, Config]) -> None:
    """Refuse streams that would write the same metadata records or output files.

    gwmock names a run's metadata records by batch number alone, so two streams with one metadata
    directory overwrite each other's records; two streams with the same output directory and file
    name overwrite each other's frames.
    """
    metadata_owner: dict[Path, str] = {}
    output_owner: dict[tuple[Path, str], str] = {}
    for name, config in configs.items():
        globals_config = config.globals
        metadata_directory = _resolved(
            globals_config.working_directory or ".", globals_config.metadata_directory or "metadata"
        )
        key = _same_directory_key(metadata_directory)
        if key in metadata_owner:
            raise ValueError(
                f"Streams '{metadata_owner[key]}' and '{name}' share the metadata directory {metadata_directory}: "
                "gwmock names its metadata records by batch number, so one stream would overwrite the other's. "
                "Give each stream its own 'metadata-directory'."
            )
        metadata_owner[key] = name
        for section, directory, file_name in _output_targets(config):
            target = (_same_directory_key(directory), file_name)
            if target in output_owner:
                what = "duty-cycle files" if file_name == _WHOLE_DIRECTORY else repr(file_name)
                raise ValueError(
                    f"Streams '{output_owner[target]}' and '{name}' ({section}) both write {what} in "
                    f"{directory}, so one would overwrite the other's files. Give each stream its own output "
                    "directory or file name."
                )
            output_owner[target] = name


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
