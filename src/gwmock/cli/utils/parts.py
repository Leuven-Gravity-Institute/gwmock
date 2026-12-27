"""Splitting one signal stream into parts that run as separate jobs.

``gwmock simulate config.yaml --stream bns --part 3/100`` generates the third of a hundred blocks of the
stream's events. Every part draws the same population and generates only its own events, so a signal that
crosses a frame boundary is generated once. Splitting a run by time instead would generate it again in every
job whose span it reaches.

Each part writes under ``parts/0003-of-0100`` inside the directories the whole stream would use, and keeps a
checkpoint of its own, so parts run at the same time from one directory. ``gwmock merge --parts`` checks that
the set is complete and adds it up.
"""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from gwmock.cli.utils.config import Config, PopulationPart
from gwmock.cli.utils.metadata import with_private_details, withholds_record

logger = logging.getLogger("gwmock")

#: The directory, inside a stream's own ones, that holds its parts.
PARTS_DIRECTORY = "parts"

#: The endings of the files that ``gwmock merge`` reads and writes. It takes the format from the ending, as spelled here.
_MERGEABLE = frozenset({".gwf", ".hdf5", ".h5"})

_PART_OPTION = re.compile(r"(\d+)/(\d+)")
_PART_LABEL = re.compile(r"(\d+)-of-(\d+)")


_Complete = Callable[[Path, dict[str, Any]], dict[str, Any]]


def parse_part(text: str) -> PopulationPart:
    """Read a ``--part`` value.

    Args:
        text: ``k/n``, part *k* of *n*, counted from 1.

    Returns:
        The part.

    Raises:
        ValueError: If it is not two whole numbers with 1 <= k <= n.
    """
    match = _PART_OPTION.fullmatch(text.strip())
    if match is None:
        raise ValueError(f"--part takes k/n, part k of n counted from 1, such as 3/100; got {text!r}.")
    index, count = (int(number) for number in match.groups())
    if not 1 <= index <= count:
        raise ValueError(f"--part {text}: there is no part {index} of {count}; parts are numbered from 1 to n.")
    return PopulationPart(index=index, count=count)


def part_label(part: PopulationPart) -> str:
    """The name of a part's directories, ``0003-of-0100``."""
    return f"{part.index:04d}-of-{part.count:04d}"


def part_directory(directory: str | Path, part: PopulationPart) -> Path:
    """The directory of *part* inside a directory of the whole stream."""
    return Path(directory) / PARTS_DIRECTORY / part_label(part)


def _leads_out(file_name: str) -> bool:
    """Whether *file_name*, joined to a directory, names a file outside it."""
    return Path(file_name).is_absolute() or Path(os.path.normpath(file_name)).parts[:1] == ("..",)


def config_for_part(config: Config, part: PopulationPart) -> Config:
    """The configuration that runs one part of a signal stream, in directories of its own.

    Args:
        config: The whole stream's configuration.
        part: The part to run.

    Returns:
        A new configuration; *config* is unchanged.

    Raises:
        ValueError: If the configuration cannot be split: it generates noise, has no population, has a duty
            cycle or no seed, names an output file outside its directory or one that cannot be merged, or is
            itself a part.
    """
    orchestration = config.orchestration
    if orchestration.population is None or orchestration.signal is None:
        what = "noise or glitches" if orchestration.noise is not None else "no signal from a population of events"
        raise ValueError(
            f"--part splits a signal stream by its events, and this run generates {what}. A part of a noise "
            "stream would repeat or change the noise; run it as one job."
        )
    if orchestration.population.part is not None:
        raise ValueError("--part was given, but the configuration already sets orchestration.population.part.")
    output = orchestration.signal.output
    names = [output.file_name] if isinstance(output.file_name, str) else output.file_name
    outside = [str(name) for name in names if _leads_out(str(name))]
    if outside:
        raise ValueError(
            f"--part gives each part an output directory of its own, and the file name {outside[0]!r} leads out of "
            "it; every part would write the same file. Put the directory in 'output-directory'."
        )
    unmergeable = [str(name) for name in names if Path(name).suffix not in _MERGEABLE]
    if unmergeable:
        raise ValueError(
            "--part needs signal output files that end in .gwf, .hdf5 or .h5, in lower case: the parts are added up "
            f"afterwards, and 'gwmock merge' cannot do that with a file such as {unmergeable[0]!r}."
        )
    # Through the model again, so that its checks see the part.
    payload = config.model_dump(by_alias=True, exclude_unset=True)
    payload["orchestration"]["population"]["part"] = part.model_dump()
    payload["orchestration"]["signal"].setdefault("output", output.model_dump(by_alias=True))["output_directory"] = str(
        part_directory(output.output_directory or "signal", part)
    )
    payload.setdefault("globals", {}).pop("metadata_directory", None)
    payload["globals"]["metadata-directory"] = str(
        part_directory(config.globals.metadata_directory or "metadata", part)
    )
    return Config(**payload)


@dataclass
class SplitStream:
    """The checked records of every part of one split stream.

    Attributes:
        count: How many parts the stream was split into.
        frames: For each output file of the unsplit stream, by its path without the part's directories: the
            channels it holds, and the part files that add up to it with the record of each.
        spans: The start time and duration of each of those output files.
        withholds_record: Whether any part's run was told not to embed its record in its files.
    """

    count: int
    frames: dict[Path, tuple[list[str], list[tuple[Path, Path]]]] = field(default_factory=dict)
    spans: dict[Path, tuple[float, float]] = field(default_factory=dict)
    withholds_record: bool = False

    def check_frames(self, segment_files: Mapping[int, Mapping[str, frozenset[Path]]]) -> None:
        """Refuse a set in which a part that reaches a segment does not add to every one of its frames.

        Args:
            segment_files: For each segment, the unsplit stream's files that each part, by its label, adds to.
        """
        for segment, files in sorted(segment_files.items()):
            (label, expected), *others = files.items()
            for other, found in others:
                if found != expected:
                    raise ValueError(
                        f"Parts {label} and {other} wrote different files for segment {segment}: "
                        f"{', '.join(map(str, sorted(expected)))} and {', '.join(map(str, sorted(found)))}. Run every "
                        "part with the same output directory. Nothing was merged."
                    )


def _read_part_records(directory: Path, complete: _Complete) -> list[tuple[Path, dict[str, Any]]]:
    records = []
    for file in directory.glob("*.metadata.json"):
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
        except (OSError, ValueError) as error:
            raise ValueError(f"{file} cannot be read as a metadata record: {error}") from error
        records.append((file, complete(file, record)))
    return records


def _configuration_key(record: Mapping[str, Any]) -> str:
    """What must be the same in every part: the simulator arguments, the orchestration and where the files go."""
    config = record.get("config") or {}
    orchestration = json.loads(json.dumps(config.get("orchestration") or {}))
    part = (orchestration.get("population") or {}).pop("part")
    # The names are rendered for each batch, so the configured ones are compared, and the directory is the part's.
    output = orchestration["signal"]["output"]
    output["file_name"] = record["population"]["part"]["file_name"]
    label = part_label(PopulationPart(**part))
    output["output_directory"] = str(_without_part(Path(output["output_directory"]) / "file", label).parent)
    settings = config.get("globals") or {}
    return json.dumps(
        [settings.get("simulator-arguments"), settings.get("output-directory"), orchestration], sort_keys=True
    )


def _check_segments(label: str, parts: Mapping[int, Mapping[str, Any]]) -> None:
    """Refuse a part whose records do not run without a break from its first segment to its last."""
    first = next(iter(parts.values()))["first_segment"]
    ends = [segment for segment, part in parts.items() if part["last"]]
    if not ends:
        raise ValueError(
            f"Part {label} has not finished: its last record is of segment {max(parts)}, and its events reach "
            "further. Run it again; it resumes where it stopped."
        )
    missing = sorted(set(range(first, min(ends) + 1)) - set(parts))
    if missing:
        raise ValueError(f"Part {label} has no record of segment(s) {', '.join(map(str, missing))}. Run it again.")


def _part_directories(metadata_directory: Path) -> tuple[int, dict[int, Path]]:
    """The number of parts a stream was split into, and the metadata directory of each part found."""
    root = metadata_directory / PARTS_DIRECTORY
    labels: dict[tuple[int, int], Path] = {}
    for directory in sorted(root.iterdir()) if root.is_dir() else []:
        match = _PART_LABEL.fullmatch(directory.name)
        if match and directory.is_dir():
            labels[int(match.group(1)), int(match.group(2))] = directory
    if not labels:
        raise ValueError(
            f"{metadata_directory} holds no parts: give the metadata directory of a stream that was run with "
            f"'gwmock simulate --part', the one that contains '{PARTS_DIRECTORY}'."
        )
    counts = sorted({count for _, count in labels})
    if len(counts) > 1:
        raise ValueError(
            f"{root} holds parts of different splits, of {' and of '.join(map(str, counts))}: added together they "
            "would hold events twice. Move the parts of all but one split away."
        )
    return counts[0], {index: directory for (index, _), directory in labels.items()}


def _check_same_run(label: str, record: Mapping[str, Any], reference: tuple[str, Mapping[str, Any]]) -> None:
    """Refuse a record made from another population or configuration than the reference, a (label, record) pair."""
    other_label, other = reference
    if record["population"]["part"]["population_sha256"] != other["population"]["part"]["population_sha256"]:
        raise ValueError(
            f"Parts {other_label} and {label} drew different populations, so together they do not hold every event "
            "once. Run every part with the same population, seed and package versions."
        )
    if record["population"]["part"].get("split_sha256") != other["population"]["part"].get("split_sha256"):
        raise ValueError(
            f"Parts {other_label} and {label} divide the events differently, so together they would hold some twice "
            "and miss others. They were made with different versions of gwmock or gwmock-signal: run every part "
            "with the same ones. Nothing was merged."
        )
    if _configuration_key(record) != _configuration_key(other):
        raise ValueError(
            f"Parts {other_label} and {label} were run with different simulator arguments, orchestration settings or "
            "output files. "
            "Run every part from the same configuration."
        )


def load_split_stream(metadata_directory: Path, *, complete: _Complete = with_private_details) -> SplitStream:
    """Read the records of a split stream's parts and check that they are one complete set.

    Args:
        metadata_directory: The metadata directory of the whole stream, holding ``parts/``.
        complete: Gives a record its full paths, from the record's file and the record as read.

    Returns:
        The stream's output files, each with the part files that add up to it.

    Raises:
        ValueError: If there are no parts, parts of different splits, a part is missing or unfinished, or
            the parts were not made from one configuration and one population.
    """
    count, directories = _part_directories(metadata_directory)
    split = SplitStream(count=count)
    reference: tuple[str, dict[str, Any]] | None = None
    missing = sorted(set(range(1, count + 1)) - set(directories))
    covered: set[int] = set()
    versions: set[str] = set()
    segment_files: dict[int, dict[str, frozenset[Path]]] = {}
    for index, directory in directories.items():
        by_segment: dict[int, dict[str, Any]] = {}
        for file, record in _read_part_records(directory, complete):
            part = (record.get("population") or {}).get("part")
            if not part or (part["index"], part["count"]) != (index, count):
                raise ValueError(f"{file} is not a record of part {index} of {count}, the directory it is in.")
            reference = reference or (directory.name, record)
            _check_same_run(directory.name, record, reference)
            if part["segment"] in by_segment:
                raise ValueError(
                    f"Part {directory.name} has more than one record of segment {part['segment']}, {file} among them; "
                    "its frame would be added twice. Remove the copy."
                )
            by_segment[part["segment"]] = part
            split.withholds_record = split.withholds_record or withholds_record(record)
            segment_files.setdefault(part["segment"], {})[directory.name] = _add_outputs(
                split, file, record, directory.name
            )
            versions.add(json.dumps([record.get("gwmock_version"), record.get("subpackage_versions")]))
        if by_segment:
            _check_segments(directory.name, by_segment)
            covered.update(by_segment)
        else:
            missing.append(index)  # started, with nothing written yet

    if missing or reference is None:
        shown = ", ".join(map(str, sorted(missing)[:20])) + (", ..." if len(missing) > 20 else "")  # noqa: PLR2004
        raise ValueError(f"{len(missing)} of {count} parts are missing: {shown}. Nothing was merged.")
    n_segments = reference[1]["simulator_metadata"]["orchestration"]["segment_layout"]["n_segments"]
    uncovered = sorted(set(range(n_segments)) - covered)
    if uncovered:
        raise ValueError(f"No part wrote segment(s) {', '.join(map(str, uncovered))} of the run. Nothing was merged.")
    split.check_frames(segment_files)
    if len(versions) > 1:
        logger.warning("The parts were made with different package versions: %s", "; ".join(sorted(versions)))
    return split


def _add_outputs(split: SplitStream, file: Path, record: Mapping[str, Any], label: str) -> frozenset[Path]:
    """Add one record's output files to the frames of *split*, and return which frames those are."""
    frames = set()
    n_channels = 0
    working_directory = Path(((record.get("config") or {}).get("globals") or {}).get("working-directory") or ".")
    for output in record.get("outputs") or []:
        path = Path(output["path"])
        path = path if path.is_absolute() else working_directory / path
        whole = _without_part(path, label)
        channels = list(output.get("channels") or [])
        n_channels += len(channels)
        expected, sources = split.frames.setdefault(whole, (channels, []))
        if channels != expected:
            raise ValueError(f"{path} holds channels {channels}, and other parts of {whole.name} hold {expected}.")
        split.spans[whole] = output["t0"], output["duration"]
        sources.append((path, file))
        frames.add(whole)
    detectors = record["signal"]["detector_network"]
    if n_channels != len(detectors):
        raise ValueError(
            f"{file} names {n_channels} channel(s) for the {len(detectors)} detectors {', '.join(detectors)}. The record "
            "is incomplete; run the part again with --overwrite. Nothing was merged."
        )
    return frozenset(frames)


def _without_part(path: Path, label: str) -> Path:
    """The path the unsplit stream writes: *path* without its ``parts/<label>`` directories."""
    pieces = path.parts
    for position in range(len(pieces) - 2, 0, -1):
        if pieces[position - 1 : position + 1] == (PARTS_DIRECTORY, label):
            return Path(*pieces[: position - 1], *pieces[position + 1 :])
    raise ValueError(f"{path} is not in the '{PARTS_DIRECTORY}/{label}' directory its record belongs to.")
