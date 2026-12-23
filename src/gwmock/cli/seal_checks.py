# ruff: noqa: PLC0415
"""What :mod:`gwmock.cli.seal` checks in a blind release beyond file names: contents, streams and seeds.

A release gives its injections away if it holds one stream's own output (the noise alone subtracts from the
strain and leaves the signals), a description of the run under another name, or a file nobody looked into. And
no withholding helps if a seed can be found by trying: whoever knows one event's time can test a seed in
microseconds.
"""

from __future__ import annotations

import json
import re
import tarfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

#: Text files larger than this are not parsed: a configuration or a record is small, and parsing a large data
#: file in a text format would only cost time.
SCAN_LIMIT_BYTES = 16 * 1024 * 1024

#: Bits a master seed needs, and bits any other seed needs. Backends draw from seeds of at most 63 bits, so a
#: component's own seed cannot be asked for as many as the master seed.
MASTER_SEED_BITS = 64
SEED_BITS = 56

#: What a producer runs for a new master seed.
DRAW_MASTER_SEED = 'python -c "import secrets; print(secrets.randbits(128))"'

#: The first bytes of the compressed and archive formats a file's contents cannot be checked through.
_CONTAINERS = {
    b"\x1f\x8b": "gzip",
    b"BZh": "bzip2",
    b"\xfd7zXZ\x00": "xz",
    b"\x28\xb5\x2f\xfd": "Zstandard",
    b"\x04\x22\x4d\x18": "LZ4",
    b"PK\x03\x04": "zip",
    b"7z\xbc\xaf\x27\x1c": "7-Zip",
    b"Rar!\x1a\x07": "RAR",
}

#: A line of gwmock's own log: a level, and the gwmock module and line that wrote it.
_LOG_LINE = re.compile(r"\b(?:INFO|WARNING|ERROR|DEBUG)\b.*\b(?:simulate|simulate_utils|simulation_plan|merge)\.py:\d+")


def read_text(path: Path) -> str | None:
    """The text of a small text file, or None for a binary file or one over the scan limit."""
    if path.stat().st_size > SCAN_LIMIT_BYTES:
        return None
    data = path.read_bytes()
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


def parse_mapping(text: str) -> dict[Any, Any] | None:
    """The mapping a JSON or YAML text holds, or None if it holds none."""
    import yaml

    try:
        document = json.loads(text)
    except ValueError:
        try:
            # libyaml where it is built in: a merged record takes seconds in pure Python.
            document = yaml.load(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader))  # noqa: S506
        except (yaml.YAMLError, ValueError, RecursionError):
            return None
    return document if isinstance(document, dict) else None


def is_configuration(document: Mapping[Any, Any]) -> bool:
    """Whether a document is a gwmock configuration, by the sections one must have.

    That is an ``orchestration`` section, its own or a stream's; ``networks`` that name their detectors and what
    they generate; or ``sources`` whose population names its backend.
    """
    streams = document.get("streams")
    sections = [document, *(streams.values() if isinstance(streams, dict) else ())]
    if any(isinstance(section, dict) and "orchestration" in section for section in sections):
        return True
    networks, sources = (
        [component for component in section.values() if isinstance(component, dict)]
        if isinstance(section, dict)
        else []
        for section in (document.get("networks"), document.get("sources"))
    )
    # What every network and every source of the layout must have, so no valid configuration is missed.
    return any(
        "detectors" in network and not {"noise", "glitches", "sources"}.isdisjoint(network) for network in networks
    ) or any(isinstance(source.get("population"), dict) and "backend" in source["population"] for source in sources)


def _is_record(document: Mapping[Any, Any]) -> bool:
    """Whether a document is the metadata record of a run or of a merge."""
    if document.get("type") == "merged" and "source_files" in document:
        return True
    return isinstance(document.get("config"), dict) and not {"config_sha256", "output_files", "outputs"}.isdisjoint(
        document
    )


def _is_truth_index(document: Mapping[Any, Any]) -> bool:
    """Whether a document is a truth index: entries that name the frames an event lies in."""
    entry = next(iter(document.values()), None)
    batches = entry.get("batches") if isinstance(entry, dict) else None
    return isinstance(batches, list) and any(isinstance(batch, dict) and "frames" in batch for batch in batches)


def described_run_reason(path: Path) -> str | None:
    """Say why a text file describes a run whatever its name, or return None."""
    text = read_text(path)
    if text is None:
        return None
    if _LOG_LINE.search(text):
        return "a gwmock run log, which can name events and their times"
    document = parse_mapping(text) or {}
    kinds = (
        (is_configuration, "a gwmock configuration, which holds the seeds"),
        (_is_record, "a gwmock metadata record, which holds the configuration and the seeds"),
        (_is_truth_index, "a gwmock truth index, which lists the injections"),
    )
    return next((reason for matches, reason in kinds if matches(document)), None)


def container_reason(path: Path, salt_member: str) -> tuple[str, bool] | None:
    """Say why a file cannot be looked into, and whether it is an archive ``gwmock seal`` wrote; None if it can."""
    if tarfile.is_tarfile(path):
        with tarfile.open(path) as tar:
            first = tar.next()
        if first is not None:  # None for a file of zeros, which reads as an archive of nothing
            if first.name == salt_member:
                return "an archive written by gwmock seal, which holds the withheld files", True
            return "a tar archive, whose contents are not checked", False
    with path.open("rb") as handle:
        head = handle.read(8)
    kind = next((name for magic, name in _CONTAINERS.items() if head.startswith(magic)), None)
    return None if kind is None else (f"a {kind} file, whose contents are not checked", False)


def _withheld_documents(paths: Iterable[Path]) -> Iterator[tuple[Path, dict[Any, Any]]]:
    for path in paths:
        text = read_text(path)
        document = None if text is None else parse_mapping(text)
        if document is not None:
            yield path, document


def _contents(record: Mapping[Any, Any]) -> set[str]:
    """What a record's data hold: some of ``noise``, ``glitches`` and ``signal``; empty if it does not say."""
    if isinstance(sources := record.get("source_files"), dict):
        held = [_contents(source) if isinstance(source, dict) else set() for source in sources.values()]
        # A source that does not say what it holds could be anything, so the sum is unknown too.
        return set().union(*held) if held and all(held) else set()
    config = record.get("config")
    run = config.get("orchestration") if isinstance(config, dict) else None
    if not isinstance(run, dict):
        return set()
    contents = {"signal"} if run.get("signal") else set()
    if isinstance(noise := run.get("noise"), dict):
        arguments = noise.get("arguments")
        keys = {str(key).replace("-", "_") for key in arguments} if isinstance(arguments, dict) else set()
        if "glitches" in keys:
            contents.add("glitches")
        if noise.get("backend") or keys - {"glitches", "detectors", "seed", "low_frequency_cutoff"}:
            contents.add("noise")
    return contents


def _strain_digests(record: Mapping[Any, Any]) -> Iterator[tuple[str, set[str]]]:
    """The digests of the strain files a record lists, and what each file holds.

    A run lists its signal and its noise apart, and also its duty cycle: the times without data, which a release
    may well publish.
    """
    contents = _contents(record)
    outputs = record.get("outputs")
    kinds = {
        Path(str(output.get("path"))).name: str(output.get("kind"))
        for output in (outputs if isinstance(outputs, list) else ())
        if isinstance(output, dict)
    }
    for key in ("file_hashes", "content_hashes"):
        hashes = record.get(key)
        for name, digest in hashes.items() if isinstance(hashes, dict) else ():
            kind = kinds.get(Path(str(name)).name, "")
            if kind.startswith("duty-cycle"):
                continue
            held = {"signal": contents & {"signal"}, "noise": contents - {"signal"}}.get(kind, contents)
            if held:
                yield str(digest), held


def _records(record: Mapping[Any, Any]) -> Iterator[Mapping[Any, Any]]:
    """A record and the records of the files it was merged from."""
    yield record
    if isinstance(sources := record.get("source_files"), dict):
        for source in sources.values():
            if isinstance(source, dict):
                yield from _records(source)


class WithheldRun:
    """What the withheld files say about the run: which data are one stream's own, and the seeds."""

    def __init__(self, paths: Iterable[Path]) -> None:
        """Read the configurations and records among *paths*."""
        #: Digest of a stream's own output -> what it holds.
        self.streams: dict[str, str] = {}
        #: Digests of the merged files that hold signal and noise, which need no look at their contents.
        self.complete: set[str] = set()
        self.guessable: list[str] = []
        records: list[tuple[Path, dict[Any, Any]]] = []
        configured = False
        for path, document in _withheld_documents(paths):
            if is_configuration(document):
                configured = True
                self._check_seeds(path.name, document)
            elif _is_record(document):
                records.append((path, document))
        for path, document in records:
            self._add_streams(document)
            # The seeds of a record are those of its configuration, derived ones included; they are read only
            # when no configuration is withheld to read them from.
            if not configured and isinstance(document.get("config"), dict):
                self._check_seeds(path.name, document["config"])

    def _add_streams(self, document: Mapping[Any, Any]) -> None:
        for record in _records(document):
            # A run writes its signal and its noise to files of their own. Only a merge brings them together.
            merged = isinstance(record.get("source_files"), dict)
            for digest, contents in _strain_digests(record):
                if merged and {"signal", "noise"} <= contents:
                    self.complete.add(digest)
                else:
                    self.streams.setdefault(digest, " and ".join(sorted(contents)))

    def _check_seeds(self, name: str, document: Mapping[Any, Any]) -> None:
        layout = isinstance(document.get("networks"), dict) or isinstance(document.get("sources"), dict)
        for where, value in _seeds(document):
            needed = MASTER_SEED_BITS if layout and where == "seed" else SEED_BITS
            if value.bit_length() < needed:
                # The value is not shown: the message may end up in a log.
                self.guessable.append(f"{name}: '{where}' has {value.bit_length()} bits, fewer than {needed}")

    def stream_reason(self, path: Path, sha256: str) -> str | None:
        """Say why a file is one stream's own output, or return None."""
        if not self.streams or f"sha256:{sha256}" in self.complete:
            return None
        from gwmock.cli.utils.hash import compute_content_hash

        # The contents too: a frame written again, or copied through another tool, has other bytes.
        contents = self.streams.get(f"sha256:{sha256}") or self.streams.get(compute_content_hash(path) or "")
        if contents is None:
            return None
        return f"a stream's own output ({contents} alone); the strain minus it leaves the rest"


def _seeds(node: Any, where: Sequence[str] = ()) -> Iterator[tuple[str, int]]:
    """Every integer given under a key named ``seed``, with its place."""
    if isinstance(node, Mapping):
        for key, value in node.items():
            place = (*where, str(key))
            if key == "seed":
                if isinstance(value, str) and value.strip().isdecimal():
                    value = int(value)  # noqa: PLW2901
                if isinstance(value, int) and not isinstance(value, bool):
                    yield ".".join(place), value
            else:
                yield from _seeds(value, place)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            yield from _seeds(value, (*where, str(index)))
