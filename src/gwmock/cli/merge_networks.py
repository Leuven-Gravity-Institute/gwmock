# ruff: noqa PLC0415

"""Merge every network's streams into the strain its detectors record, as the configuration describes them.

A configuration with ``networks`` says which streams make up a network's data, and the streams' own records say
which files they wrote. Together they are enough to add up the parts of split sources and then sum noise, glitches
and sources into one file per detector and frame, with nothing named on the command line.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import typer

if TYPE_CHECKING:
    from gwmock.cli.utils.config import Config
    from gwmock.cli.utils.networks import NetworkStrain
    from gwmock.cli.utils.parts import SplitStream

_STATE_VECTOR = "duty-cycle"
_SEPARATOR = ":"


@dataclass
class _Frame:
    """One detector's data over one segment: the files that add up to it, each with its record."""

    detector: str
    channel: str
    t0: float
    duration: float
    files: list[tuple[Path, Path]] = field(default_factory=list)
    state_vectors: dict[str, tuple[Path, Path]] = field(default_factory=dict)


@dataclass(frozen=True)
class _Output:
    """One file of a stream, as its record describes it."""

    path: Path
    record: Path
    kind: str
    channel: str
    t0: float
    duration: float


def merge_networks(
    config: Path,
    *,
    networks: list[str] | None = None,
    part: str | None = None,
    overwrite: bool = False,
    options: dict[str, Any],
) -> None:
    """Write the combined strain of every network of a configuration, or of the ones named.

    Each network is checked before its first file is written: every stream must have written every frame. Files are
    compared with the hashes in their records as they are read.

    Args:
        config: The configuration the streams were run from.
        networks: The networks to merge, or None for all.
        part: ``k/n`` to merge the k-th of n shares of the frames, for a job array.
        overwrite: Whether to replace merged files that exist.
        options: The options of a merge that concern its record.

    Raises:
        ValueError: If the file declares no networks, a name is not one of them, or a stream is incomplete.
        FileExistsError: If a merged file exists and *overwrite* is off.
    """
    from gwmock.cli.utils.parts import parse_part
    from gwmock.cli.utils.streams import load_network_strain

    streams, strains = load_network_strain(config)
    unknown = [name for name in networks or [] if name not in strains]
    if unknown:
        raise ValueError(f"No network named {', '.join(map(repr, unknown))}; the file's are {', '.join(strains)}.")
    share = None if part is None else parse_part(part)
    for name, strain in strains.items():
        if networks and name not in networks:
            continue
        segments = _segments(streams[strain.streams[0]])
        chosen = segments
        if share is not None:
            low, high = ((share.index - 1 + shift) * len(segments) // share.count for shift in (0, 1))
            chosen = segments[low:high]
        _merge_network(name, strain, streams, segments, set(chosen), overwrite=overwrite, options=options)


def _segments(config: Config) -> list[float]:
    """The start times of the run's frames. Every stream of a file shares them."""
    from gwmock.cli.utils.config_resolution import resolve_max_samples, resolve_segment_gap

    settings = {key.replace("-", "_"): value for key, value in config.globals.simulator_arguments.items()}
    stride = float(settings.get("duration", 4)) + resolve_segment_gap({}, settings)
    return [float(settings.get("start_time", 0)) + index * stride for index in range(resolve_max_samples({}, settings))]


def _merge_network(
    name: str,
    strain: NetworkStrain,
    streams: Mapping[str, Config],
    segments: list[float],
    chosen: set[float],
    *,
    overwrite: bool,
    options: dict[str, Any],
) -> None:
    """Merge the *chosen* segments of a network, once every stream is found to have all of *segments*."""
    from gwmock.cli.merge import _merge_files
    from gwmock.cli.utils.metadata import private_metadata_path

    outputs = {}
    splits: dict[str, SplitStream] = {}
    for stream in strain.streams:
        outputs[stream], split = _stream_outputs(stream, streams[stream])
        if split is not None:
            splits[stream] = split
    frames = [frame for frame in _frames(name, outputs, segments) if float(frame.t0) in chosen]
    targets = {
        Path(streams[strain.streams[0]].globals.working_directory or ".")
        / strain.directory
        / _rendered(strain, frame)[0]: frame
        for frame in frames
    }
    if len(targets) < len(frames):
        raise ValueError(
            f"The merged files of network '{name}' would share a name: 'file_name' under 'merge' needs "
            "{{ detectors }} and {{ start_time }}."
        )
    written = {path for target in targets for path in (target, target.with_suffix(".metadata.yaml"))}
    if options["split_metadata"]:
        written |= {private_metadata_path(target.with_suffix(".metadata.yaml")) for target in targets}
    existing = sorted(str(path) for path in written if path.exists())
    if existing and not overwrite:
        raise FileExistsError(f"{len(existing)} merged file(s) exist, such as {existing[0]}. Use --overwrite.")

    for stream, split in splits.items():
        _merge_missing_parts(split, chosen, options=options)
        typer.echo(f"{stream}: the parts are added up.")
    for target, frame in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        channel = _rendered(strain, frame)[1]
        sources = [*frame.files, *dict.fromkeys(frame.state_vectors.values())]
        _merge_files(
            file_names=[path for path, _ in sources],
            channels=[frame.channel],
            output=str(target),
            output_channel=None if channel == frame.channel else channel,
            metadata=[str(record) for _, record in sources],
            copy_channel=list(frame.state_vectors),
            **options,
        )
    typer.echo(f"Network {name}: merged {len(strain.streams)} streams into {len(targets)} files.")


def _rendered(strain: NetworkStrain, frame: _Frame) -> tuple[str, str]:
    """The name and channel of a frame's merged file."""
    from gwmock.cli.utils.template import expand_template_variables

    values = SimpleNamespace(detectors=frame.detector, start_time=frame.t0, duration=frame.duration)
    return tuple(expand_template_variables(text, values) for text in (strain.file_name, strain.channel))


def _working_directory(record: Mapping[str, Any]) -> Path:
    return Path(((record.get("config") or {}).get("globals") or {}).get("working-directory") or ".")


def _record_outputs(file: Path, record: Mapping[str, Any]) -> list[_Output]:
    """The files one run record describes, but for those that hold no channel, such as segment lists."""
    outputs = []
    for entry in record.get("outputs") or []:
        channels = entry.get("channels") or []
        if not channels:
            continue
        path = Path(entry["path"])
        path = path if path.is_absolute() else _working_directory(record) / path
        if len(channels) > 1:
            raise ValueError(
                f"{path} holds {len(channels)} channels: the streams of a network can be merged when each detector has "
                "files of its own, with {{ detectors }} in 'file_name' and 'channel'."
            )
        outputs.append(_Output(path, file, entry["kind"], channels[0], entry["t0"], entry["duration"]))
    return outputs


def _stream_outputs(stream: str, config: Config) -> tuple[list[_Output], SplitStream | None]:
    """The files of one stream, those of a split stream as they are once its parts are added up."""
    from gwmock.cli.utils.metadata import with_private_details
    from gwmock.cli.utils.parts import PARTS_DIRECTORY, load_split_stream

    directory = Path(config.globals.working_directory or ".") / (config.globals.metadata_directory or "metadata")
    records = sorted(directory.glob("*.metadata.json"))
    if (directory / PARTS_DIRECTORY).is_dir():
        if records:
            raise ValueError(
                f"Stream '{stream}' was run both whole and in parts: {directory} holds records of both. Remove one, "
                "with its frames."
            )
        try:
            split = load_split_stream(directory)
        except ValueError as error:
            raise ValueError(f"Stream '{stream}': {error}") from error
        return [
            _Output(whole, whole.with_suffix(".metadata.yaml"), "signal", _only(whole, channels), *split.spans[whole])
            for whole, (channels, _) in split.frames.items()
        ], split
    if not records:
        raise ValueError(f"Stream '{stream}' has not been run: {directory} holds no record. Nothing was merged.")
    outputs = []
    for file in records:
        record = json.loads(file.read_text(encoding="utf-8"))
        outputs += _record_outputs(file, with_private_details(file, record))
    return outputs, None


def _only(path: Path, channels: list[str]) -> str:
    if len(channels) != 1:
        raise ValueError(f"{path} holds {len(channels)} channels; a network's merge needs one file per detector.")
    return channels[0]


def _frames(name: str, outputs: Mapping[str, list[_Output]], segments: list[float]) -> list[_Frame]:
    """Group a network's files by detector and segment, refusing a stream that lacks one of them."""
    frames: dict[tuple[str, float], _Frame] = {}
    held: dict[str, set[tuple[str, float]]] = {stream: set() for stream in outputs}
    wanted = set(segments)
    vectors: list[tuple[str, _Output]] = []
    for stream, files in outputs.items():
        for file in files:
            if float(file.t0) not in wanted:
                continue
            detector, separator, _ = file.channel.partition(_SEPARATOR)
            if not separator:
                raise ValueError(
                    f"{file.path} holds the channel {file.channel!r}, which names no detector: 'channel' must start "
                    "with '{{ detectors }}:'."
                )
            if file.kind == _STATE_VECTOR:
                vectors.append((detector, file))
                continue
            key = detector, float(file.t0)
            frame = frames.setdefault(key, _Frame(detector, file.channel, file.t0, file.duration))
            if frame.channel != file.channel or frame.duration != file.duration:
                raise ValueError(
                    f"Stream '{stream}' of network '{name}' wrote {file.channel} for {file.duration} s from {file.t0}; "
                    f"another stream wrote {frame.channel} for {frame.duration} s."
                )
            if key in held[stream]:
                raise ValueError(f"Stream '{stream}' has two records of {file.channel} from {file.t0}.")
            held[stream].add(key)
            frame.files.append((file.path, file.record))
    detectors = {detector for detector, _ in frames}
    expected = {(detector, start) for detector in detectors for start in segments}
    for stream, found in held.items():
        missing = sorted(expected - found, key=lambda key: key[::-1])
        if missing or not detectors:
            shown = ", ".join(f"{detector} from {start:.0f}" for detector, start in missing[:5])
            raise ValueError(
                f"Stream '{stream}' of network '{name}' has not finished: {len(missing)} frame(s) are missing"
                f"{', such as ' + shown if shown else ''}. Nothing was merged for this network."
            )
    for detector, file in vectors:
        if (detector, float(file.t0)) in frames:
            frames[detector, float(file.t0)].state_vectors[file.channel] = (file.path, file.record)
    return sorted(frames.values(), key=lambda frame: (frame.t0, frame.detector))


def _merge_missing_parts(split: SplitStream, segments: set[float], *, options: dict[str, Any]) -> None:
    """Add up the parts of the frames in *segments* that have no merged file made of these parts."""
    from gwmock.cli.merge import write_split_frames

    frames = {
        whole: sources
        for whole, sources in split.frames.items()
        if float(split.spans[whole][0]) in segments and not _is_merged(whole, sources[1])
    }
    if frames:
        write_split_frames({whole: whole for whole in frames}, frames, options=options)


def _is_merged(whole: Path, sources: list[tuple[Path, Path]]) -> bool:
    """Whether *whole* was made from the part files as they are now, by the hashes in its record and theirs."""
    import yaml

    record = whole.with_suffix(".metadata.yaml")
    if not (whole.is_file() and record.is_file()):
        return False
    recorded = [
        (source.get("file_hashes") or {}).get(whole.name)
        for source in (yaml.safe_load(record.read_text(encoding="utf-8")).get("source_files") or {}).values()
    ]
    current = [
        (json.loads(file.read_text(encoding="utf-8")).get("file_hashes") or {}).get(path.name) for path, file in sources
    ]
    return None not in recorded and sorted(recorded) == sorted(map(str, current))
