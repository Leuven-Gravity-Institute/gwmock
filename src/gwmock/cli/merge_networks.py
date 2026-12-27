# ruff: noqa PLC0415

"""Merge every network's streams into the strain its detectors record, as the configuration describes them.

A configuration with ``networks`` says which streams make up a network's data, and the streams' own records say
which files they wrote. Together they are enough to add up the parts of split sources and then sum noise, glitches
and sources into one file per detector and frame, with nothing named on the command line.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import typer

if TYPE_CHECKING:
    from gwmock.cli.utils.config import Config, NoiseAdapterConfig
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

    @property
    def sources(self) -> list[tuple[Path, Path]]:
        """Every file read for the frame, with its record."""
        return [*self.files, *dict.fromkeys(self.state_vectors.values())]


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
    events: Mapping[str, str] | None = None,
    before_writing: Callable[[set[Path]], None] | None = None,
    options: dict[str, Any],
) -> None:
    """Write the combined strain of every network of a configuration, or of the ones named.

    Each network is checked before its first file is written: every stream must have been run from this
    configuration and have written every frame, and every file that is read must be the one its record describes.

    Args:
        config: The configuration the streams were run from.
        networks: The networks to merge, or None for all.
        part: ``k/n`` to merge the k-th of n shares of the frames, for a job array.
        overwrite: Whether to replace merged files that exist.
        events: The digest of the event list each stream was to be made from, by stream, to refuse any other.
        before_writing: Called with the merged files and records of each network once its streams are found
            complete, before anything is written; it may raise to refuse them.
        options: The options of a merge that concern its record.

    Raises:
        ValueError: If the file declares no networks, a name is not one of them, or a stream is incomplete, was run
            from another configuration, or has a file that is not the recorded one.
        FileExistsError: If a merged file exists and *overwrite* is off.
    """
    from gwmock.cli.utils.parts import parse_part
    from gwmock.cli.utils.streams import load_network_strain, segment_starts

    streams, strains = load_network_strain(config)
    unknown = [name for name in networks or [] if name not in strains]
    if unknown:
        raise ValueError(f"No network named {', '.join(map(repr, unknown))}; the file's are {', '.join(strains)}.")
    share = None if part is None else parse_part(part)
    for name, strain in strains.items():
        if networks and name not in networks:
            continue
        segments = segment_starts(streams[strain.streams[0]])
        chosen = segments
        if share is not None:
            low, high = ((share.index - 1 + shift) * len(segments) // share.count for shift in (0, 1))
            chosen = segments[low:high]
        _merge_network(
            name,
            strain,
            streams,
            segments,
            set(chosen),
            overwrite=overwrite,
            events=events or {},
            before_writing=before_writing,
            options=options,
        )


def _merge_network(
    name: str,
    strain: NetworkStrain,
    streams: Mapping[str, Config],
    segments: list[float],
    chosen: set[float],
    *,
    overwrite: bool,
    events: Mapping[str, str],
    before_writing: Callable[[set[Path]], None] | None,
    options: dict[str, Any],
) -> None:
    """Merge the *chosen* segments of a network, once every stream is found to have all of *segments*."""
    from gwmock.cli.merge import _check_hashes, _merge_files, temporary_output, temporary_record, write_split_frames
    from gwmock.cli.utils.metadata import private_metadata_path
    from gwmock.cli.utils.networks import NOISE
    from gwmock.simulator.seeds import derive_seed

    targets, splits = _targets(name, strain, streams, segments, events)
    # Those of the other shares too, whose jobs would find a missing file only after this one has written.
    parts = {whole: sources for split in splits.values() for whole, (_, sources) in split.frames.items()}
    paths = {path for frame in targets.values() for path, _ in frame.sources}
    paths |= {path for whole, sources in parts.items() if not whole.is_file() for path, _ in sources}
    absent = sorted(str(path) for path in paths - set(parts) if not path.is_file())
    if absent:
        raise FileNotFoundError(
            f"{len(absent)} file(s) of network '{name}' are missing though their records are there, such as "
            f"{absent[0]}. Nothing was merged for this network."
        )
    targets = {target: frame for target, frame in targets.items() if float(frame.t0) in chosen}
    written = {path for target in targets for path in (target, target.with_suffix(".metadata.yaml"))}
    if options["split_metadata"]:
        written |= {private_metadata_path(target.with_suffix(".metadata.yaml")) for target in targets}
    existing = sorted(str(path) for path in written if path.exists())
    if existing and not overwrite:
        raise FileExistsError(f"{len(existing)} merged file(s) exist, such as {existing[0]}. Use --overwrite.")
    missing = {stream: _missing_frames(split, chosen) for stream, split in splits.items()}
    unwritten = {whole: parts for frames in missing.values() for whole, (_, parts) in frames.items()}
    sources = {
        source for frame in targets.values() for file in frame.sources for source in unwritten.get(file[0], [file])
    }
    typer.echo(f"Network {name}: checking the streams' files...")
    # All of them before anything is written, so a file that is refused leaves no half-merged network.
    _check_hashes([path for path, _ in sorted(sources)], [str(record) for _, record in sorted(sources)])
    if before_writing is not None:
        frames = {*targets, *unwritten}
        records = {frame.with_suffix(".metadata.yaml") for frame in frames}
        private = {private_metadata_path(record) for record in records} if options["split_metadata"] else set()
        temporary = {temporary_output(frame) for frame in frames} | {temporary_record(record) for record in records}
        before_writing(frames | records | private | temporary)
    for stream, frames_to_add in missing.items():
        if frames_to_add:
            write_split_frames({whole: whole for whole in frames_to_add}, frames_to_add, options=options, checked=True)
        typer.echo(f"{stream}: the parts are added up.")
    # The noise's own seed: it is withheld in a blind release, and merging again gives the same strain.
    noise = streams.get(f"{name}-{NOISE}")
    seed = None if noise is None else cast("NoiseAdapterConfig", noise.orchestration.noise).arguments["seed"]
    for target, frame in targets.items():
        target.parent.mkdir(parents=True, exist_ok=True)
        channel = _rendered(strain, frame)[1]
        _merge_files(
            file_names=[path for path, _ in frame.sources],
            channels=[frame.channel],
            output=str(target),
            output_channel=None if channel == frame.channel else channel,
            metadata=[str(record) for _, record in frame.sources],
            copy_channel=list(frame.state_vectors),
            checked=True,
            offset_seed=None if seed is None else derive_seed(seed, "offset", frame.detector, repr(float(frame.t0))),
            **options,
        )
    typer.echo(f"Network {name}: merged {len(strain.streams)} streams into {len(targets)} files.")


def _targets(
    name: str,
    strain: NetworkStrain,
    streams: Mapping[str, Config],
    segments: list[float],
    events: Mapping[str, str],
) -> tuple[dict[Path, _Frame], dict[str, SplitStream]]:
    """Every merged file of a network with the frame it holds, and the streams that were run in parts."""
    from gwmock.cli.utils.streams import section_detectors

    outputs = {}
    splits: dict[str, SplitStream] = {}
    for stream in strain.streams:
        outputs[stream], split = _stream_outputs(stream, streams[stream], events.get(stream))
        if split is not None:
            splits[stream] = split
    masked = [stream for stream in strain.streams if streams[stream].orchestration.duty_cycle is not None]
    frames = _frames(name, outputs, segments, masked=masked)
    found = {frame.detector for frame in frames}
    for stream in strain.streams:
        configured = {detector for names in section_detectors(streams[stream]).values() for detector in names}
        # By their number: a channel can call a detector by another name.
        if len(found) < len(configured):
            raise ValueError(
                f"The records of network '{name}' name only {', '.join(sorted(found))} of its detectors "
                f"{', '.join(sorted(configured))}. Nothing was merged for this network."
            )
    directory = Path(streams[strain.streams[0]].globals.working_directory or ".") / strain.directory
    targets = {directory / _rendered(strain, frame)[0]: frame for frame in frames}
    # Of every frame, not of this share's only: two jobs would otherwise write one file each after the other.
    if len(targets) < len(frames):
        raise ValueError(
            f"The merged files of network '{name}' would share a name: 'file_name' under 'merge' needs "
            "{{ detectors }} and {{ start_time }}."
        )
    return targets, splits


def merged_files(name: str, strain: NetworkStrain, streams: Mapping[str, Config]) -> list[Path]:
    """The merged files of a network whose streams have all been run."""
    from gwmock.cli.utils.streams import segment_starts

    return list(_targets(name, strain, streams, segment_starts(streams[strain.streams[0]]), {})[0])


def first_merged_names(strain: NetworkStrain, streams: Mapping[str, Config]) -> list[str]:
    """The names of a network's merged files in the first segment, before any stream has been run."""
    from gwmock.cli.utils.streams import segment_timing

    config = streams[strain.streams[0]]
    timing = segment_timing(config)
    t0, duration = (
        int(value) if float(value).is_integer() else value for value in (timing["start_time"], timing["duration"])
    )
    return [
        _rendered(strain, SimpleNamespace(detector=detector, t0=t0, duration=duration))[0]
        for detector in _channel_detectors(config)
    ]


def check_channel_names(network: str, strain: NetworkStrain, streams: Mapping[str, Config]) -> None:
    """Refuse channel names under which the files of a network's streams could not be merged.

    Raises:
        ValueError: If the names before the colon do not tell the detectors, if they use another template variable, or
            if the streams do not have the same channels.
    """
    first = strain.streams[0]
    for stream in strain.streams:
        try:
            _channel_detectors(streams[stream])
        except ValueError as error:
            raise ValueError(f"Network '{network}', stream '{stream}': {error}") from None
        one, other = (_channels(streams[name]) for name in (first, stream))
        if one != other:
            raise ValueError(
                f"Network '{network}': 'channel' under 'output' is {one[0]!r} in stream '{first}' but {other[0]!r} in "
                f"stream '{stream}'. It must be the same in all streams, or they could not be merged."
            )


def _channels(config: Config) -> list[Any]:
    """The different 'channel' settings of a stream's strain, one unless its sections disagree."""
    settings = (getattr(config.orchestration, section, None) for section in ("noise", "signal"))
    given = [section.output.arguments.get("channel") for section in settings if section is not None]
    return [channel for index, channel in enumerate(given) if channel not in given[:index]]


def _channel_detectors(config: Config) -> list[str]:
    """What a stream's channels call its detectors, which is what the merge names its files after.

    Raises:
        ValueError: If there is not one channel for each detector, with the detector before the colon, or if they use
            another template variable. Those can differ between the streams, parts or files that are merged.
    """
    from gwmock.cli.utils.streams import section_detectors
    from gwmock.utils.errors import UnknownTemplateVariableError
    from gwmock.utils.template import expand_template_variables

    found: set[str] = set()
    for section, detectors in section_detectors(config).items():
        settings = getattr(config.orchestration, section, None)
        if section == "duty_cycle" or settings is None:
            continue
        given = settings.output.arguments.get("channel")
        advice = (
            f"'channel' under 'output' is {given!r}, but needs the detector before the colon, as in "
            "'{{ detectors }}:STRAIN', or a list with one such name for each detector, in their order"
        )
        try:
            filled = expand_template_variables(given, SimpleNamespace(detectors=detectors))
            if "{{" in str(filled):  # a filter, as in '{{ detectors | lower }}', which gwmock does not have
                raise UnknownTemplateVariableError("it has a placeholder that is no variable's name")
        except UnknownTemplateVariableError as error:
            raise ValueError(f"{advice}. It takes no template variable but '{{{{ detectors }}}}': {error}") from None
        parts = [str(channel).partition(_SEPARATOR) for channel in (filled if isinstance(filled, list) else [filled])]
        names = [name for name, _, _ in parts]
        # Without the detector, the noise puts it in front of the name but the signal does not.
        complete = all(separator for _, separator, _ in parts) and len(set(names)) == len(names) == len(detectors)
        if not complete or not all(map(str.__contains__, names, detectors)):
            raise ValueError(f"{advice}.")
        if section == "noise" and any(_SEPARATOR in after for _, _, after in parts):
            raise ValueError(f"'channel' under 'output' is {given!r}, but noise channels take one colon.")
        found |= set(names)
    return sorted(found)


def _rendered(strain: NetworkStrain, frame: _Frame | SimpleNamespace) -> tuple[str, str]:
    """The name and channel of a frame's merged file."""
    from gwmock.utils.template import expand_template_variables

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


def _settings(config: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of a stream that decide its data: the simulator arguments and the orchestration.

    Not where its files go, which a record holds filled in for its own frames, nor which part of a split it is.
    """
    orchestration = json.loads(json.dumps(config.get("orchestration") or {}))
    for section in orchestration.values():
        if isinstance(section, dict):
            section.pop("output", None)
    (orchestration.get("population") or {}).pop("part", None)
    return {
        "simulator-arguments": (config.get("globals") or {}).get("simulator-arguments") or {},
        "orchestration": orchestration,
    }


def _difference(given: Any, recorded: Any, where: str = "") -> str | None:
    """The first setting that a configuration and a record do not share, or None."""
    if isinstance(given, dict) and isinstance(recorded, dict):
        for key in sorted({*given, *recorded}):
            place = f"{where}.{key}" if where else str(key)
            if found := _difference(given.get(key), recorded.get(key), place):
                return found
        return None
    if isinstance(given, list) and isinstance(recorded, list) and len(given) == len(recorded):
        pairs = enumerate(zip(given, recorded, strict=True))
        return next((found for i, (a, b) in pairs if (found := _difference(a, b, f"{where}.{i}"))), None)
    if given == recorded or (isinstance(given, str) and "{{" in given and "{{" not in str(recorded)):
        return None  # filled in; a record holds the template as well, which is compared first
    return where


def _recorded_settings(record: Mapping[str, Any]) -> Iterator[dict[str, Any]]:
    """The settings a record was made from: as the configuration wrote them, then with their templates filled in.

    Both read as this version reads them, so a default the record's version did not write is no difference.
    """
    from gwmock.cli.utils.config import OrchestrationConfig

    written = {"globals": record.get("globals_config"), "orchestration": record.get("simulator_config")}
    for config in (written, record.get("config") or {}):
        if not config.get("orchestration"):
            continue
        try:
            read = OrchestrationConfig.model_validate(config["orchestration"])
        except ValueError:
            yield _settings(config)
            continue
        yield _settings({**config, "orchestration": read.model_dump(mode="json", by_alias=True, exclude_none=True)})


def _check_configuration(stream: str, config: Config, records: Iterable[tuple[Mapping[str, Any], bool]]) -> None:
    """Refuse a stream whose records were made from other settings than the configuration gives it.

    Each record comes with whether its paths are the shortened ones, its private details being elsewhere. Those are
    compared with the configuration's paths shortened by the same rule, which cannot tell two files of one name
    outside the working directory apart.
    """
    from gwmock.cli.utils.metadata import split_metadata_record

    payload = config.model_dump(mode="json", by_alias=True, exclude_none=True)
    base = Path(config.globals.working_directory or ".").absolute()
    short = split_metadata_record({"config": payload}, base_directory=base, record_file_name="").shareable["config"]
    given = {False: _settings(payload), True: _settings(short)}
    seed = ((given[False]["orchestration"].get("noise") or {}).get("arguments") or {}).get("seed")
    seen: list[tuple[bool, dict[str, Any]]] = []
    for record, shortened in records:
        where = "seed" if None not in (seed, record.get("seed")) and record["seed"] != seed else None
        for recorded in _recorded_settings(record):
            if where is None and (shortened, recorded) not in seen:
                where = _difference(given[shortened], recorded)
                seen.append((shortened, recorded))
        if where:
            raise ValueError(
                f"Stream '{stream}' was run from another configuration: its records have another '{where}'. Merge it "
                "with the file it was run from, or run it again. Nothing was merged for this network."
            )


def _flat(names: Any) -> list[str]:
    """The file names of an output section: one, or lists of them in lists."""
    if isinstance(names, list):
        return [name for entry in names for name in _flat(entry)]
    return [] if names is None else [str(names)]


class _Records:
    """Reads the records of one stream, with the paths they were written with.

    From the private details where they are there. Without them a record's paths are shortened, and those of its
    directories and files are taken from the configuration instead.
    """

    def __init__(self, config: Config) -> None:
        self._config = config
        self._directories: dict[str, tuple[Config, dict[str, Path]]] = {}
        #: The records read whose other settings hold shortened paths still.
        self.shortened: set[Path] = set()
        #: The digests of the event lists the records read were made from.
        self.events: set[str | None] = set()

    def read(self, file: Path) -> dict[str, Any]:
        return self.complete(file, json.loads(file.read_text(encoding="utf-8")))

    def complete(self, file: Path, record: dict[str, Any]) -> dict[str, Any]:
        """The *record* of *file* with its paths."""
        from gwmock.cli.utils.metadata import load_private_metadata, with_private_details

        self.events.add((record.get("population") or {}).get("events_sha256"))
        if not record.get("private_metadata") or load_private_metadata(file, record) is not None:
            return with_private_details(file, record)
        self.shortened.add(file)
        return self._with_directories(record)

    def _with_directories(self, record: dict[str, Any]) -> dict[str, Any]:
        """A copy of *record* that names its directories as the configuration does."""
        copy = json.loads(json.dumps(record))
        recorded = copy.get("config") or {}
        sections = recorded.get("orchestration") or {}
        config, directories = self._written_to((sections.get("population") or {}).get("part"))
        settings = config.globals
        given = {"working-directory": settings.working_directory, "output-directory": settings.output_directory}
        recorded.setdefault("globals", {}).update({key: value for key, value in given.items() if value is not None})
        names: dict[str, list[str]] = {}
        for name in ("signal", "noise", "duty_cycle"):
            section = getattr(config.orchestration, name, None)
            output = (sections.get(name) or sections.get(name.replace("_", "-")) or {}).get("output")
            # Filled in, then as written: noise files named by a list keep a template as it is.
            written = (copy.get("simulator_config") or {}).get(name.replace("_", "-")) or {}
            names[name.replace("_", "-")] = [
                *_flat((output or {}).get("file_name")),
                *_flat((written.get("output") or {}).get("file_name")),
            ]
            if output and section is not None and section.output.output_directory is not None:
                output["output_directory"] = section.output.output_directory
        base = Path(settings.working_directory or ".")
        for output in copy.get("outputs") or []:
            kind = str(output.get("kind"))
            kind = _STATE_VECTOR if kind.startswith(_STATE_VECTOR) else kind
            directory = directories.get(kind)
            # Within the working directory the recorded path is relative to it; elsewhere, the file name alone,
            # which the recorded configuration has with any directories the name starts with.
            if directory is not None and not directory.is_relative_to(base):
                own = Path(output["path"]).name
                # A stream has no two files of one name; its configuration is refused before the run.
                output["path"] = str(directory / next((name for name in names[kind] if Path(name).name == own), own))
        return copy

    def _written_to(self, part: dict[str, Any] | None) -> tuple[Config, dict[str, Path]]:
        """The configuration of the whole stream or of one *part*, and the directory of each kind of file."""
        from gwmock.cli.utils.config import PopulationPart
        from gwmock.cli.utils.parts import config_for_part
        from gwmock.cli.utils.streams import output_directories

        key = json.dumps(part, sort_keys=True)
        if key not in self._directories:
            config = self._config if part is None else config_for_part(self._config, PopulationPart(**part))
            self._directories[key] = config, output_directories(config)
        return self._directories[key]


def _check_events(stream: str, found: set[str | None], events: str | None) -> None:
    """Refuse a stream made from another event list than the one with the digest *events*."""
    if events is not None and found != {events}:
        raise ValueError(
            f"Stream '{stream}' was made from another list of events than the one sampled for its source. Nothing was "
            "merged for this network. Remove the stream's frames and records and generate it again."
        )


def _stream_outputs(stream: str, config: Config, events: str | None = None) -> tuple[list[_Output], SplitStream | None]:
    """The files of one stream, those of a split stream as they are once its parts are added up."""
    from gwmock.cli.utils.parts import PARTS_DIRECTORY, load_split_stream

    directory = Path(config.globals.working_directory or ".") / (config.globals.metadata_directory or "metadata")
    reader = _Records(config)
    records = sorted(directory.glob("*.metadata.json"))
    if (directory / PARTS_DIRECTORY).is_dir():
        if records:
            raise ValueError(
                f"Stream '{stream}' was run both whole and in parts: {directory} holds records of both. Remove one, "
                "with its frames."
            )
        try:
            split = load_split_stream(directory, complete=reader.complete)
        except ValueError as error:
            raise ValueError(f"Stream '{stream}': {error}") from error
        _check_events(stream, reader.events, events)
        # The parts have been compared with each other, so one record speaks for all.
        first = next(record for _, sources in split.frames.values() for _, record in sources)
        _check_configuration(stream, config, [(reader.read(first), first in reader.shortened)])
        return [
            _Output(whole, whole.with_suffix(".metadata.yaml"), "signal", _only(whole, channels), *split.spans[whole])
            for whole, (channels, _) in split.frames.items()
        ], split
    if not records:
        raise ValueError(f"Stream '{stream}' has not been run: {directory} holds no record. Nothing was merged.")
    documents = {file: reader.read(file) for file in records}
    _check_events(stream, reader.events, events)
    _check_configuration(stream, config, ((document, file in reader.shortened) for file, document in documents.items()))
    return [output for file, document in documents.items() for output in _record_outputs(file, document)], None


def _only(path: Path, channels: list[str]) -> str:
    if len(channels) != 1:
        raise ValueError(f"{path} holds {len(channels)} channels; a network's merge needs one file per detector.")
    return channels[0]


def _frames(
    name: str, outputs: Mapping[str, list[_Output]], segments: list[float], *, masked: Sequence[str] = ()
) -> list[_Frame]:
    """Group a network's files by detector and segment, refusing a stream that lacks one of them.

    The *masked* streams have a duty cycle, so they must have a state vector for every frame too.
    """
    frames: dict[tuple[str, float], _Frame] = {}
    held: dict[str, set[tuple[str, float]]] = {stream: set() for stream in outputs}
    observed: dict[str, set[tuple[str, float]]] = {stream: set() for stream in outputs}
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
                observed[stream].add((detector, float(file.t0)))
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
    needed = [(stream, "frame", held[stream]) for stream in outputs]
    needed += [(stream, "state vector", observed[stream]) for stream in masked]
    for stream, what, found in needed:
        missing = sorted(expected - found, key=lambda key: key[::-1])
        if missing or not detectors:
            shown = ", ".join(f"{detector} from {start:.0f}" for detector, start in missing[:5])
            raise ValueError(
                f"Stream '{stream}' of network '{name}' has not finished: {len(missing)} {what}(s) are missing"
                f"{', such as ' + shown if shown else ''}. Nothing was merged for this network."
            )
    for detector, file in vectors:
        if (detector, float(file.t0)) in frames:
            frames[detector, float(file.t0)].state_vectors[file.channel] = (file.path, file.record)
    return sorted(frames.values(), key=lambda frame: (frame.t0, frame.detector))


def _missing_frames(split: SplitStream, segments: set[float]) -> dict[Path, tuple[list[str], list[tuple[Path, Path]]]]:
    """The frames in *segments* that have no file made by adding up these parts yet."""
    return {
        whole: sources
        for whole, sources in split.frames.items()
        if float(split.spans[whole][0]) in segments and not _is_merged(whole, sources[1])
    }


def _is_merged(whole: Path, sources: list[tuple[Path, Path]]) -> bool:
    """Whether *whole* was made from the part files as they are now, by the hashes in its record and theirs."""
    import yaml

    record = whole.with_suffix(".metadata.yaml")
    if not (whole.is_file() and record.is_file()):
        return False
    recorded: list[Any] = [
        (source.get("file_hashes") or {}).get(whole.name)
        for source in (yaml.safe_load(record.read_text(encoding="utf-8")).get("source_files") or {}).values()
    ]
    current = [
        (json.loads(file.read_text(encoding="utf-8")).get("file_hashes") or {}).get(path.name) for path, file in sources
    ]
    return None not in recorded and sorted(recorded) == sorted(map(str, current))
