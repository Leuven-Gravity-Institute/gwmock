# ruff: noqa: PLC0415
"""What :mod:`gwmock.cli.seal` checks in a blind release beyond file names: contents, streams and seeds.

A release gives its injections away if it holds one stream's own output (the noise alone subtracts from the
strain and leaves the signals), a description of the run under another name, or a file nobody looked into. And
no withholding helps if a seed can be found by trying: whoever knows one event's time can test a seed in
microseconds.
"""

from __future__ import annotations

import codecs
import functools
import itertools
import json
import logging
import os
import re
import tarfile
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

logger = logging.getLogger("gwmock")

#: Text files larger than this are not parsed: a configuration or a record is small, and parsing a large data
#: file in a text format would only cost time.
SCAN_LIMIT_BYTES = 16 * 1024 * 1024

#: Bits a master seed needs, and bits any other seed needs. Backends draw from seeds of at most 63 bits, so a
#: component's own seed cannot be asked for as many as the master seed.
MASTER_SEED_BITS = 64
SEED_BITS = 56
#: Bits a seed needs that gwmock derives from another. Of the 63 bits drawn for it the highest can be zero: one in 128
#: has fewer than 56, which nobody chose, and one in 32,768 fewer than 48.
DERIVED_SEED_BITS = 48
#: What a run derives from its own seed, by the section of its configuration that draws from it.
_SUBSTREAMS = {"population": ("population",), "noise": ("noise", "stream"), "duty_cycle": ("duty-cycle",)}
#: Bits the derived seed of a single segment needs. No other seed can be found from it, and it stands for one segment
#: only, so it need not withstand a search. A shorter one, which no run in practice derives, was set by hand.
SEGMENT_SEED_BITS = 32

#: What a file holds if its run wrote signal and noise apart and the record does not say which one this is.
_ONE_OF_BOTH = "signal or noise"

#: Most channels of a file whose data are looked for under other channel names: every pairing of data and names is
#: hashed, 24 of them for four channels. A file of more, as many as a stream's file has, must be a recorded merge.
MOST_CHANNELS = 4

#: What a producer runs for a new master seed, and for the seed of one component. The second always has 63 bits.
DRAW_MASTER_SEED = 'python -c "import secrets; print(secrets.randbits(128))"'
DRAW_SEED = 'python -c "import secrets; print(2**62 + secrets.randbits(62))"'

#: The first bytes of the compressed and archive formats a file's contents cannot be checked through. The list
#: names them for the message: a binary file of any format not in ``_DATA_FORMATS`` is refused all the same.
_CONTAINERS = {
    b"\x1f\x8b": "gzip",
    b"BZh": "bzip2",
    b"\xfd7zXZ\x00": "xz",
    b"\x28\xb5\x2f\xfd": "Zstandard",
    b"\x04\x22\x4d\x18": "LZ4",
    b"LZIP": "lzip",
    b"PK\x03\x04": "zip",
    b"PK\x05\x06": "zip",
    b"7z\xbc\xaf\x27\x1c": "7-Zip",
    b"Rar!\x1a\x07": "RAR",
}

#: The first bytes of the binary formats a release may hold, and the suffix its contents are read by, if they are.
_DATA_FORMATS = {
    b"\x89HDF\r\n\x1a\n": ".hdf5",
    b"IGWD\x00": ".gwf",
    b"\x93NUMPY": ".npy",
    b"SIMPLE  =": None,  # FITS
    b"\x89PNG\r\n\x1a\n": None,
    b"\xff\xd8\xff": None,  # JPEG
    b"%PDF-": None,
}

_READ_CHUNK = 1 << 20

#: How far before its end a GWF file of version 8 gives its length in bytes.
_GWF_END = 28

#: The endings of the frame files a truth index lists.
_FRAME_SUFFIXES = (".gwf", ".hdf5", ".h5")


_LEVEL = r"\b(?:DEBUG|INFO|WARNING|ERROR|CRITICAL)\b"
_LOG_LEVEL = re.compile(_LEVEL)
_LOG_NAME = re.compile(rf"\bgwmock {_LEVEL}|{_LEVEL}\s+gwmock:")


@functools.cache
def _log_module() -> re.Pattern[str]:
    """The gwmock module and line that wrote a line of gwmock's log.

    Only ``simulate``, ``merge`` and modules with a name of several words, which other programs hardly have; any
    program can have a ``config.py``.
    """
    package = Path(__file__).parents[1]
    stems = {path.stem for path in package.rglob("*.py")}
    modules = "|".join(sorted({stem for stem in stems if "_" in stem.strip("_")} | {"simulate", "merge"}))
    return re.compile(rf"\b(?:{modules})\.py:\d+")


def _is_log(text: str) -> bool:
    """Whether a text has a line of gwmock's own log: a level, with the logger's name or the module that wrote it."""
    if _LOG_NAME.search(text):
        return True
    module = _log_module()
    # The module is looked for once in a line, after the first level: a pattern of both takes the square of its length.
    return any((level := _LOG_LEVEL.search(line)) and module.search(line, level.end()) for line in text.split("\n"))


def is_hdf5(path: Path) -> bool:
    """Whether a file is HDF5, by its first bytes."""
    return _data_format(path)[1] == ".hdf5"


def is_text(path: Path) -> bool:
    """Whether a whole file is text: valid UTF-8 without a NUL byte. Reads a binary file only until that shows."""
    decoder = codecs.getincrementaldecoder("utf-8")()
    with path.open("rb") as handle:
        while block := handle.read(_READ_CHUNK):
            if b"\x00" in block:
                return False
            try:
                decoder.decode(block)
            except UnicodeDecodeError:
                return False
    try:
        decoder.decode(b"", final=True)
    except UnicodeDecodeError:
        return False  # ends inside a multi-byte sequence
    return True


def _is_blank(path: Path) -> bool:
    """Whether a file holds nothing but NUL bytes."""
    with path.open("rb") as handle:
        return not any(block.strip(b"\x00") for block in iter(lambda: handle.read(_READ_CHUNK), b""))


def _data_format(path: Path) -> tuple[bool, str | None]:
    """Whether a file starts as a data format does, and the suffix its contents are read by."""
    with path.open("rb") as handle:
        head = handle.read(16)
    return next(((True, suffix) for magic, suffix in _DATA_FORMATS.items() if head.startswith(magic)), (False, None))


def _is_cut_off(path: Path) -> bool:
    """Whether a GWF file is shorter or longer than it says at its end, as after a full disk.

    The frame library does not report such a file: it ends the process. Only version 8 of the format is known here,
    the one gwmock and its frame library write.
    """
    size = path.stat().st_size
    with path.open("rb") as handle:
        if handle.read(6)[5:] != b"\x08" or size < _GWF_END:
            return False
        handle.seek(-_GWF_END, os.SEEK_END)
        end = handle.read(8)
    return size not in (int.from_bytes(end, "little"), int.from_bytes(end, "big"))


def read_text(path: Path) -> str | None:
    """The text of a small text file, or None for a binary file or one over the scan limit."""
    if path.stat().st_size > SCAN_LIMIT_BYTES or not is_text(path):
        return None
    return path.read_text(encoding="utf-8")


def parse_document(text: str) -> Any:
    """What a JSON or YAML text holds, a list if it is several YAML documents, or None if it is neither."""
    import yaml

    try:
        return json.loads(text)
    except (ValueError, RecursionError):
        try:
            # libyaml where it is built in: a merged record takes seconds in pure Python.
            documents = list(yaml.load_all(text, Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)))
        except (yaml.YAMLError, ValueError, RecursionError):
            return None
    return documents[0] if len(documents) == 1 else documents


def _mappings(document: Any) -> Iterator[dict[Any, Any]]:
    """Every mapping in a document, the outer before the inner. One that YAML aliases repeat is given once."""
    level, seen = [document], set()
    while level:
        inner: list[Any] = []
        for node in level:
            if not isinstance(node, dict | list) or id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, dict):
                yield node
                inner.extend(node.values())
            else:
                inner.extend(node)
        level = inner


def is_configuration(document: Mapping[Any, Any]) -> bool:
    """Whether a document is a gwmock configuration, by the sections one must have.

    That is an ``orchestration`` section with noise, a population or a signal, its own or a stream's; ``networks``
    that name their detectors and what they generate; or ``sources`` whose population names its backend.
    """
    streams = document.get("streams")
    sections = [document, *(streams.values() if isinstance(streams, dict) else ())]
    if any(
        isinstance(section, dict)
        and isinstance(run := section.get("orchestration"), dict)
        and not {"noise", "population", "signal"}.isdisjoint(run)
        for section in sections
    ):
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
    config = document.get("config")
    return isinstance(config, dict) and (
        "config_sha256" in document
        or (is_configuration(config) and not {"output_files", "outputs"}.isdisjoint(document))
    )


def _is_private_details(document: Mapping[Any, Any]) -> bool:
    from gwmock.cli.utils.metadata import PRIVATE_METADATA_KIND

    return document.get("kind") == PRIVATE_METADATA_KIND


def _names_frames(document: Mapping[Any, Any]) -> bool:
    """Whether a mapping is part of a truth index: an event, or one batch of it, with the frame files it lies in."""
    frames = document.get("frames")
    return isinstance(frames, list) and any(str(frame).lower().endswith(_FRAME_SUFFIXES) for frame in frames)


def described_run_reason(path: Path) -> str | None:
    """Say why a text file describes a run whatever its name, or return None."""
    text = read_text(path)
    if text is None:
        return None
    if _is_log(text):
        return "a gwmock run log, which can name events and their times"
    kinds = (
        (_is_record, "a gwmock metadata record, which holds the configuration and the seeds"),
        (is_configuration, "a gwmock configuration, which holds the seeds"),
        (_is_private_details, "a gwmock private details file, which names the author and the host"),
        (_names_frames, "a gwmock truth index, which lists the injections"),
    )
    # At any depth: a record under a key of its own, or in a list of records, says as much.
    return next(
        (reason for part in _mappings(parse_document(text)) for matches, reason in kinds if matches(part)), None
    )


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
    if kind is not None:
        return f"a {kind} file, whose contents are not checked", False
    if _data_format(path)[0] or is_text(path) or _is_blank(path):
        return None
    # Any compressed or encrypted file is one of these, also those of formats that have no first bytes of their own.
    return "a binary file of an unknown format, whose contents are not checked", False


def _withheld_documents(paths: Iterable[Path]) -> Iterator[tuple[Path, dict[Any, Any]]]:
    for path in paths:
        # Whatever its size: one that is left out here has its seeds and its streams unchecked.
        document = parse_document(path.read_text(encoding="utf-8")) if is_text(path) else None
        for part in document if isinstance(document, list) else [document]:
            if isinstance(part, dict):
                yield path, part


#: Noise arguments that make no noise of their own.
_NOT_NOISE = {"glitches", "detectors", "seed", "low_frequency_cutoff", "high_frequency_cutoff", "fill_below_cutoff"}


def _contents(record: Mapping[Any, Any], above: tuple[int, ...] = ()) -> set[str]:
    """What a record's data hold: some of ``noise``, ``glitches`` and ``signal``; empty if it does not say.

    *above* are the records this one lies in, as a YAML alias can make a record its own source.
    """
    if id(record) in above:
        return set()
    if isinstance(sources := record.get("source_files"), dict):
        held = [
            _held_by(source, str(name), _contents(source, (*above, id(record)))) if isinstance(source, dict) else set()
            for name, source in sources.items()
            if not (isinstance(source, dict) and _is_duty_cycle(source, str(name)))
        ]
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
        # Glitches with nothing else that makes noise are written alone; without glitches it can only be noise.
        if "glitches" not in keys or noise.get("backend") or keys - _NOT_NOISE:
            contents.add("noise")
    return contents


def _output_kinds(record: Mapping[Any, Any]) -> dict[str, str]:
    """The kind of each output a run's record lists, by its file name; none for a name of two kinds."""
    outputs = record.get("outputs")
    kinds: dict[str, str] = {}
    for output in outputs if isinstance(outputs, list) else ():
        if isinstance(output, dict):
            name, kind = Path(str(output.get("path"))).name, str(output.get("kind"))
            kinds[name] = kind if kinds.get(name, kind) == kind else ""
    return kinds


def _is_duty_cycle(record: Mapping[Any, Any], name: str) -> bool:
    """Whether one file of a run's record says when there are data, and holds no strain."""
    return _output_kinds(record).get(Path(name).name, "").startswith("duty-cycle")


def _held_by(record: Mapping[Any, Any], name: str, contents: set[str]) -> set[str]:
    """What one file of a record holds, of all the *contents* the record speaks of.

    A run writes its signal and its noise apart, so one of its files has less than the run.
    """
    if isinstance(record.get("source_files"), dict) or "signal" not in contents or contents == {"signal"}:
        return contents
    kind = _output_kinds(record).get(Path(name).name, "")
    return {"signal": {"signal"}, "noise": contents - {"signal"}}.get(kind, {_ONE_OF_BOTH})


def _strain_digests(record: Mapping[Any, Any]) -> Iterator[tuple[str, set[str]]]:
    """The digests of the strain files a record lists, and what each file holds.

    A run lists its signal and its noise apart, and also its duty cycle: the times without data, which a release
    may well publish.
    """
    contents = _contents(record)
    for key in ("file_hashes", "content_hashes"):
        hashes = record.get(key)
        for name, digest in hashes.items() if isinstance(hashes, dict) else ():
            if _is_duty_cycle(record, str(name)):
                continue
            if held := _held_by(record, str(name), contents):
                yield str(digest), held


def _records(record: Mapping[Any, Any]) -> Iterator[Mapping[Any, Any]]:
    """A record and the records of the files it was merged from, each once."""
    left, seen = [record], set()
    while left:
        if id(record := left.pop()) in seen:
            continue
        seen.add(id(record))
        yield record
        if isinstance(sources := record.get("source_files"), dict):
            left.extend(source for source in sources.values() if isinstance(source, dict))


def _derived_seeds(document: Mapping[Any, Any]) -> dict[str, int]:
    """The seeds that a configuration's components get from its master seed, by component."""
    from gwmock.cli.utils.networks import expand_networks

    if not isinstance(document.get("networks"), dict):
        return {}
    try:
        components = expand_networks(document)[1]
    except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
        return {}  # no configuration that gwmock runs, so no record has its seeds
    return {component.name: component.seed for component in components if component.derived}


def _runs(document: Mapping[Any, Any]) -> Iterator[Mapping[Any, Any]]:
    """The configuration of each run that a configuration of any layout stands for."""
    from gwmock.cli.utils.networks import expand_networks
    from gwmock.cli.utils.streams import merge_globals

    if isinstance(document.get("networks"), dict):
        try:
            document = expand_networks(document)[0]
        except (ValueError, TypeError, KeyError, AttributeError, RecursionError):
            return  # no configuration that gwmock runs
    if not isinstance(streams := document.get("streams"), dict):
        yield document
        return
    for stream in streams.values():
        if isinstance(stream, dict):
            shared, own = (
                part if isinstance(part, dict) else {} for part in (document.get("globals"), stream.get("globals"))
            )
            yield {**stream, "globals": merge_globals(shared, own)}


def _folded(section: Any) -> dict[str, Any]:
    """A section with ``-`` in its keys read as ``_``, as gwmock does; empty for anything but a mapping."""
    return {str(key).replace("-", "_"): value for key, value in section.items()} if isinstance(section, dict) else {}


def _substreams(run: Mapping[Any, Any]) -> dict[str, int]:
    """The seeds that a run derives from its own and draws from, by what it draws."""
    from gwmock.simulator.seeds import derive_seed

    sections = _folded(run.get("orchestration"))
    shared = _folded(_folded(run.get("globals")).get("simulator_arguments")).get("seed")
    # A seed of null under the noise leaves the run without one, also beside a shared seed.
    given = _folded(_folded(sections.get("noise")).get("arguments")).get("seed", shared)
    if (seed := _integer(given)) is None:
        return {}
    return {
        "/".join(labels): derive_seed(seed, *labels)
        for section, labels in _SUBSTREAMS.items()
        if sections.get(section) is not None
        and (section != "duty_cycle" or _folded(sections[section]).get("seed") is None)
    }


class WithheldRun:
    """What the withheld files say about the run: which data are one stream's own, and the seeds."""

    def __init__(self, paths: Iterable[Path]) -> None:
        """Read the configurations and records among *paths*."""
        #: Digest of a stream's own output -> what it holds.
        self.streams: dict[str, str] = {}
        #: Digests of the merged files that hold signal and noise, which need no look at their contents.
        self.complete: set[str] = set()
        #: The channels each file of a stream holds, to recognise its data under other channel names.
        self.channels: set[tuple[str, ...]] = set()
        self.guessable: list[str] = []
        self._reported: set[int] = set()
        records: list[tuple[Path, dict[Any, Any]]] = []
        #: The seeds that the withheld configurations derive, which have been checked as such.
        self._derived: set[int] = set()
        for path, document in _withheld_documents(paths):
            if is_configuration(document):
                self._check_seeds(path.name, document)
            elif _is_record(document):
                records.append((path, document))
        for path, document in records:
            self._add_streams(document)
            for record in _records(document):
                self._check_seeds(path.name, {key: value for key, value in record.items() if key != "source_files"})

    def _add_streams(self, document: Mapping[Any, Any]) -> None:
        for record in _records(document):
            # A run writes its signal and its noise to files of their own. Only a merge brings them together.
            merged = isinstance(record.get("source_files"), dict)
            of_a_stream = False
            for digest, contents in _strain_digests(record):
                if merged and {"signal", "noise"} <= contents:
                    self.complete.add(digest)
                else:
                    of_a_stream = True
                    self.streams.setdefault(digest, " and ".join(sorted(contents)))
            outputs = record.get("outputs")
            for output in outputs if of_a_stream and isinstance(outputs, list) else ():
                if isinstance(output, dict) and isinstance(channels := output.get("channels"), list) and channels:
                    self.channels.add(tuple(sorted(set(map(str, channels)))))

    def _check_seeds(self, name: str, document: Mapping[Any, Any]) -> None:
        """Note the guessable seeds of a configuration or a record, and of those its runs derive to draw data."""
        config = document if is_configuration(document) else document.get("config")
        config = config if isinstance(config, dict) else {}
        derived = _derived_seeds(config)
        for component, seed in derived.items():
            self._check_seed(f"{name}: the seed derived for '{component}'", seed, DERIVED_SEED_BITS)
        for run in _runs(config):
            for what, seed in _substreams(run).items():
                self._check_seed(f"{name}: a component's derived '{what}' seed", seed, DERIVED_SEED_BITS)
        known = self._derived.union(derived.values())
        if config is document:
            self._derived = known
        else:
            known |= _all_substreams({*derived.values(), *_component_seeds({"config": config, **_own_seed(document)})})
        for where, value, needed in _seeds(document):
            if needed != SEED_BITS or value not in known:
                self._check_seed(f"{name}: '{where}'", value, needed)

    def _check_seed(self, what: str, value: int, needed: int) -> None:
        # Once for each seed: every record of a run repeats it.
        if value.bit_length() < needed and value not in self._reported:
            self._reported.add(value)
            # The value is not shown: the message may end up in a log.
            self.guessable.append(f"{what} has {value.bit_length()} bits, fewer than {needed}")

    def data_reason(self, path: Path, sha256: str, *, streams: bool = True, unread: bool = True) -> str | None:
        """Say why a data file cannot be published, or return None.

        Args:
            path: A file proposed for publication.
            sha256: The digest of its bytes.
            streams: Whether to refuse what is or may be one stream's own output.
            unread: Whether to refuse a data file that cannot be read.
        """
        streams = streams and bool(self.streams)
        if f"sha256:{sha256}" in self.complete or not (streams or unread):
            return None
        # The contents too: a frame written again, or copied through another tool, has other bytes.
        items = self._items(path)
        if streams and (reason := self._stream_reason(items, sha256)):
            return reason
        return "a data file that cannot be read, so what it holds is not known" if unread and items is None else None

    def _stream_reason(self, items: list[Any] | None, sha256: str) -> str | None:
        digests = itertools.chain([f"sha256:{sha256}"], self._content_digests(items or []))
        contents = next((self.streams[digest] for digest in digests if digest in self.streams), None)
        if contents is not None:
            return f"a stream's own output ({contents} alone); the strain minus it leaves the rest"
        if items and len(items) > MOST_CHANNELS and len(items) in map(len, self.channels):
            from gwmock.cli.utils.hash import hash_content_items

            if hash_content_items(items) not in self.complete:
                return (
                    f"a file of {len(items)} channels, as a stream's output has, too many to tell whether it is one with "
                    "its channels renamed; withhold the record of its merge if it is a merged file"
                )
        return None

    def _items(self, path: Path) -> list[Any] | None:
        """The channels of a data file, nothing for a file of another kind, or None for one that cannot be read."""
        from gwmock._optional import MissingExtraError
        from gwmock.cli.utils.hash import read_content_items

        # By the first bytes: a frame can have any name.
        _, suffix = _data_format(path)
        if suffix is None:
            return []
        if suffix == ".gwf" and _is_cut_off(path):
            return None
        try:
            return list(read_content_items(path, suffix) or [])
        except MissingExtraError:
            raise
        except Exception as error:
            logger.debug("Could not read %s: %s", path, error)
            return None

    def _content_digests(self, items: list[Any]) -> Iterator[str]:
        """The digests of the data, under their own channel names and under those of the streams' files."""
        from gwmock.cli.utils.hash import hash_content_items

        if not items:
            return
        yield hash_content_items(items)
        if len(items) > MOST_CHANNELS:
            return
        for channels in sorted(self.channels):
            if len(channels) != len(items):
                continue
            # Which of the data went by which name is not known, and the names decide the order that is hashed.
            for order in itertools.permutations(items):
                yield hash_content_items([(name, *item[1:]) for name, item in zip(channels, order, strict=True)])


def _own_seed(record: Mapping[Any, Any]) -> dict[str, Any]:
    return {"seed": record["seed"]} if "seed" in record else {}


def _component_seeds(document: Mapping[Any, Any]) -> set[int]:
    """The seeds that a document gives, but for master seeds."""
    return {value for _, value, needed in _seeds(document) if needed != MASTER_SEED_BITS}


def _all_substreams(seeds: Iterable[int]) -> set[int]:
    """What runs with these seeds derive for their data, whether they draw from it or only record it."""
    from gwmock.simulator.seeds import derive_seed

    return {derive_seed(seed, *labels) for seed in seeds for labels in _SUBSTREAMS.values()}


def _bits_needed(key: str) -> int | None:
    """The bits that a seed under this key needs, or None if the key names no seed.

    Such keys are ``seed``, ``segment_seeds``, ``random-seed`` or ``noiseSeed``.
    """
    name = "".join(filter(str.isalnum, key.lower())).removesuffix("s")
    if not name.endswith("seed"):
        return None
    return SEGMENT_SEED_BITS if name.endswith("segmentseed") else SEED_BITS


def _integer(value: Any) -> int | None:
    """What gwmock makes of a value given as a seed, such as ``7``, ``"+7"`` or ``7.0``, or None if it is no number."""
    try:
        return int(value) if isinstance(value, int | float | str) else None
    except (ValueError, OverflowError):
        return None


def _seeds(
    node: Any, where: Sequence[str] = (), seen: set[tuple[int, int | None]] | None = None, needed: int | None = None
) -> Iterator[tuple[str, int, int]]:
    """Every number given as a seed, with its place and the bits it needs.

    That is every number at any depth under a key that names seeds. A part that YAML aliases repeat is visited once for
    each number of bits that its places need.
    """
    # Only 'seed' itself: gwmock reads true there as 1, but under a name such as 'draw_seed' it is a switch.
    is_switch = isinstance(node, bool) and where[-1:] != ("seed",)
    if needed is not None and not is_switch and (seed := _integer(node)) is not None:
        yield ".".join(where), seed, needed
    if not isinstance(node, Mapping | list):
        return
    seen = set() if seen is None else seen
    if (id(node), needed) in seen:
        return
    seen.add((id(node), needed))
    if isinstance(node, list):
        for index, value in enumerate(node):
            yield from _seeds(value, (*where, str(index)), seen, needed)
        return
    layout = isinstance(node.get("networks"), dict) or isinstance(node.get("sources"), dict)
    for key, value in node.items():
        # The innermost key that names seeds tells the limit, but nothing within a master seed needs less than one.
        master = needed == MASTER_SEED_BITS or (layout and key == "seed")
        inner = MASTER_SEED_BITS if master else _bits_needed(str(key)) or needed
        yield from _seeds(value, (*where, str(key)), seen, inner)
