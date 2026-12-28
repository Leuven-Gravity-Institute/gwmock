"""What the indexes of a metadata directory hold: recording and withdrawing a batch, and rebuilding an index."""

from __future__ import annotations

import json
import logging
import os
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, NamedTuple, NoReturn, cast

import yaml

from gwmock.cli.utils.index_file import (
    INDEX_FILE_NAMES,
    METADATA_INDEX_FILE_NAME,
    IndexDigestNotRecordedError,
    StaleIndexReadError,
    _atomically_write_index,
    _CommittedIndex,
    _exclusive_index_lock,
    _index_digest,
    _index_lock_file,
    _note_flush_outcome,
    _record_digest,
    _recorded_digest,
)
from gwmock.cli.utils.truth_index import GLITCH_INDEX, SIGNAL_INDEX, TRUTH_INDEXES, IndexSpec

logger = logging.getLogger("gwmock")


class IndexRebuildError(RuntimeError):
    """A truth index could not be rebuilt from the batch metadata files.

    Raised instead of writing a partial index. A rebuild's whole value is that its result is
    complete -- it is the repair for an index that lost entries -- so a source file it cannot read
    has to stop it rather than quietly shrink what it produces.
    """


#: The name this error carried while the signal index was the only one. Kept because it is caught
#: by name outside this module.
SignalIndexRebuildError = IndexRebuildError


class PartialIndexRebuildError(RuntimeError):
    """Some truth indexes were rebuilt and at least one was not.

    A run writes one index per catalogue, and two files cannot be replaced as a single atomic
    act. The failure that *can* be removed is removed -- see :func:`rebuild_truth_indexes`,
    which validates every index's sources before publishing any of them -- so what reaches this
    is a write that failed part-way: a full disk, a revoked permission. Raised rather than
    letting the original error through unqualified, because "the command failed" and "the
    command failed after replacing one of the two indexes, and re-recording its digest" call for
    different next steps.

    Attributes:
        rebuilt: The indexes that were replaced, digest recorded, before the failure, in the
            order they were.
        committed_without_digest: The index that was replaced but whose digest could not be
            recorded, or ``None``. Reported apart from ``rebuilt`` because it needs a
            different repair: the index is current and correct, and the sidecar behind it
            refuses every later write until it is re-baselined. Treating it as "not written"
            tells an operator to expect previous contents that are gone.
    """

    def __init__(
        self,
        message: str,
        *,
        rebuilt: list[RebuiltIndex],
        committed_without_digest: Path | None = None,
    ) -> None:
        """Record what had already been written when the rebuild failed."""
        super().__init__(message)
        self.rebuilt = rebuilt
        self.committed_without_digest = committed_without_digest


def update_metadata_index(
    metadata_directory: Path,
    output_files: list[Path],
    metadata_file_name: str,
    encoding: str = "utf-8",
) -> None:
    """Update the central metadata index file.

    The index maps data file names to their corresponding metadata files,
    enabling O(1) lookup to find metadata for a given data file.

    Serialised and written atomically, for the reasons its sibling
    :func:`update_signal_index` was: an unlocked read-modify-write let two runs sharing a
    metadata directory lose one side's entries (measured at 4 losses in 20 concurrent trials),
    and the in-place truncating write turned one interrupted dump into the loss of *every* entry,
    because the loader above treats an unparsable index as "create a new index".

    **Deliberately weaker than :func:`update_signal_index`: there is no staleness digest here.**
    That guard's job is to refuse a write, and nothing in production reads ``index.yaml`` today,
    so aborting a run over it would cost more than it protects.

    **Be precise about what that costs, because it is not one entry.** On a shared filesystem a
    client can hold a stale *negative* view of this path -- measured: ``exists()`` answers False
    from a cached dentry, the loader starts from an empty mapping, and the write replaces the
    file, so ``{data-0, data-1}`` became ``{data-2}``. The residue is **whole-index loss**, the
    same catastrophic case the sibling's digest guard exists to catch, not a single dropped row.

    **Revisit when a reader-writer appears from another process**, not merely when a reader
    appears: a second reader alone is harmless, while a second *writer* on another host can
    discard everything recorded so far.

    Args:
        metadata_directory: Directory where metadata files are stored
        output_files: List of output data file Paths
        metadata_file_name: Name of the metadata file (e.g., "signal-0.metadata.yaml")
        encoding: File encoding for reading/writing the index file
    """
    index_file = metadata_directory / METADATA_INDEX_FILE_NAME
    with _exclusive_index_lock(index_file):
        # Load existing index or create new
        if index_file.exists():
            try:
                with index_file.open(encoding=encoding) as f:
                    index = yaml.safe_load(f) or {}
            except (OSError, yaml.YAMLError) as e:
                logger.warning("Failed to load metadata index: %s. Creating new index.", e)
                index = {}
        else:
            index = {}

        # A batch written again may have other files than whatever had its record's name before
        index = {name: record for name, record in index.items() if record != metadata_file_name}
        # Add entries for all output files
        for output_file in output_files:
            index[output_file.name] = metadata_file_name
            logger.debug("Index entry: %s -> %s", output_file.name, metadata_file_name)

        # Save updated index
        try:
            _atomically_write_index(index_file, index)
            logger.debug("Updated metadata index: %s", index_file)
        except (OSError, yaml.YAMLError) as e:
            logger.error("Failed to save metadata index: %s", e)
            raise


def _withdraw_batch(spec: IndexSpec, index: dict[str, Any], metadata_file_name: str) -> dict[str, Any]:
    """Return *index* with every contribution from *metadata_file_name* removed.

    Entries left with no contributions are dropped, so a re-run that injects nothing no longer
    leaves an id pointing at frames it did not write.

    Pre-1.5.0 signal entries carried a single ``metadata`` string and a flat ``frames`` list. They
    are migrated in passing rather than rejected: an index is a rebuildable cache, and refusing to
    read one written by an older gwmock would make an upgrade look like data loss.
    """
    migrated: dict[str, Any] = {}
    for event_id, entry in index.items():
        batches = entry.get("batches")
        if batches is None:
            batches = [{"metadata": entry.get("metadata"), "frames": entry.get("frames") or []}]
        kept = [batch for batch in batches if batch.get("metadata") != metadata_file_name]
        if not kept:
            continue
        migrated[event_id] = {"batches": kept, spec.time_key: entry.get(spec.time_key)}
    return migrated


def update_signal_index(
    metadata_directory: Path,
    metadata: dict[str, Any],
    metadata_file_name: str,
    encoding: str = "utf-8",
) -> None:
    """Update ``signal_index.yaml`` with this batch's injected signals.

    See :func:`_update_index`, which this and :func:`update_glitch_index` are both names for.

    Args:
        metadata_directory: Directory where metadata and the index live.
        metadata: The batch metadata record just written.
        metadata_file_name: File name of that batch metadata record.
        encoding: File encoding for reading/writing the index file.
    """
    _update_index(SIGNAL_INDEX, metadata_directory, metadata, metadata_file_name, encoding)


def update_glitch_index(
    metadata_directory: Path,
    metadata: dict[str, Any],
    metadata_file_name: str,
    encoding: str = "utf-8",
) -> None:
    """Update ``glitch_index.yaml`` with this batch's injected glitches.

    The glitch counterpart of :func:`update_signal_index`, answering "which frame holds glitch X"
    the way ``gwmock find-signal`` already answered it for signals. Same machinery, same failure
    modes, same repair (``gwmock reindex``); see :func:`_update_index`.

    Args:
        metadata_directory: Directory where metadata and the index live.
        metadata: The batch metadata record just written.
        metadata_file_name: File name of that batch metadata record.
        encoding: File encoding for reading/writing the index file.
    """
    _update_index(GLITCH_INDEX, metadata_directory, metadata, metadata_file_name, encoding)


def _update_index(
    spec: IndexSpec,
    metadata_directory: Path,
    metadata: dict[str, Any],
    metadata_file_name: str,
    encoding: str = "utf-8",
) -> None:
    """Update one truth index, mapping each injected event to its frame file(s).

    The index maps an event's ``event_id`` to the frame file(s) that contain it plus the batch
    metadata file, enabling O(1) event->frame lookup by id.

    **Safe against concurrent writers on one host, when the lock is taken**, which it was not before: the
    read-modify-write was unlocked, so two runs sharing a metadata directory lost one side's
    events -- reproduced deterministically with two processes and a barrier, where the loser's
    signals stayed in the frames while vanishing from the id lookup. The whole cycle now runs
    under an exclusive ``flock`` on a sidecar file, and the result is renamed into place rather
    than written over the live index, so a failed or interrupted write leaves the previous index
    intact instead of truncating it -- which mattered because the loader below treats an
    unparsable index as "create a new one", turning one bad write into the loss of every entry.

    .. warning::

        **Writers on different hosts can still lose each other's entries, even where the lock
        works.** Measured on an NFS home shared by two machines (2026-08-07): the lock excluded
        correctly -- the second writer blocked 26.7 s waiting for the first -- and the update was
        lost anyway. Acquiring the lock revalidates the *sidecar*, not ``signal_index.yaml``, so
        the second writer read its client's cached view of the index, found nothing, started from
        an empty mapping and wrote a file holding only its own event. The first writer's data was
        on the server throughout.

        The cause is not the lock. It is that ``_atomically_write_index`` replaces the index by
        rename, giving it a new inode, which a client holding a cached entry for the old path
        does not resolve to. Atomic replacement and cache coherence pull in opposite directions
        here, and the sidecar -- chosen so the lock survives the rename -- is the thing the
        filesystem revalidates instead of the index.

        **Until this is repaired, do not run concurrent writers against one metadata directory
        from more than one host.** Concurrent writers on a single host are safe *when the lock is
        actually taken* — one host has one cache, so the staleness above cannot arise. They are
        **not** safe on the two paths where :func:`_exclusive_index_lock` deliberately proceeds
        unlocked: no ``fcntl`` module, and a filesystem that rejects ``flock``. Both warn once
        and then race exactly as this function did before the lock existed.

        An index that has already lost entries to any of these is repairable without rerunning
        anything: :func:`rebuild_signal_index` (``gwmock reindex``) derives it again from the batch
        metadata files, which no race touches. That is a repair, not a second guarantee -- it fixes
        what was lost rather than stopping the loss.

    Parameter-based lookup reads the events recorded in the batch metadata files (their
    source of truth); this index is only the id shortcut. A batch that injected nothing
    writes nothing.

    Args:
        spec: Which index to update, and where its events come from.
        metadata_directory: Directory where metadata and the index live.
        metadata: The batch metadata record just written.
        metadata_file_name: File name of that batch metadata record.
        encoding: File encoding for reading/writing the index file.
    """
    injections = spec.events(metadata) or []
    index_file = metadata_directory / spec.index_file_name
    lock_file = _index_lock_file(index_file)
    with _exclusive_index_lock(index_file):
        # Taking the lock for a batch that turns out to have nothing to do is deliberate: the
        # decision below cannot be made without a trustworthy read, and only the lock provides
        # one. Measured at 0.049 s for 1000 no-op batches, and it leaves an empty sidecar in
        # directories that never gain an index -- harmless, since a later real write sees no
        # digest and takes the same permissive path as a fresh directory.
        #
        # Decided inside the lock, deliberately. Nothing read before it can be trusted: a stale
        # negative dentry -- the very fault this guards -- answers `exists()` for the index
        # without contacting the server, and the sidecar is created by the same first write, so a
        # client that probed the directory early caches a negative entry for *both*. An earlier
        # version returned here on an un-revalidated sidecar read, and a withdraw-only batch then
        # skipped its withdrawal exactly as before the fix. Taking the lock revalidates the
        # sidecar, which is the only one of the two whose reading can be believed.
        if not injections and not index_file.exists() and _recorded_digest(lock_file) is None:
            return
        _require_fresh_index_read(index_file, lock_file)
        committed = _update_index_locked(spec, index_file, injections, metadata, metadata_file_name, encoding)
        # Recorded whatever the flush managed, and this is a decision with a history. An earlier
        # version of this branch *withheld* the digest when the directory could not be flushed, on the
        # grounds that a digest describing a possibly-non-durable rename can wedge the directory after
        # a crash. Two reviewers showed that trade is inverted:
        #
        #   - An empty sidecar is the permissive legacy path, so a writer on another host with a stale
        #     cached view is *accepted* and its write discards the entries it could not see. That is
        #     silent loss on exactly the shared mounts this guard was added for, and it needs no crash.
        #   - The next batch would then warn "predates the staleness guard", which is a lie about an
        #     index written seconds earlier, and it fires per batch.
        #   - Withholding cannot even deliver its own invariant: the clear happens after the rename, so
        #     a crash between them leaves the sidecar's old digest against a possibly-new index, which
        #     refuses exactly as the state it was trying to avoid does.
        #
        # So the guard is kept and the durability gap is carried instead. A crash in that window leaves
        # the index and the sidecar disagreeing in one direction or the other, and either way the next
        # write refuses -- loud, and repaired by deleting the sidecar.
        #
        # Not "a rare window", which is what this comment claimed until a reviewer measured the class of
        # mount involved: an NFS client holds the rename until it sends the RPC, so on the filesystems
        # that refuse the flush the exposure is seconds rather than instants. The trade stands anyway --
        # a loud recoverable failure beats a silent one whatever its probability -- but it does not rest
        # on the window being small.
        _record_digest(lock_file, committed.digest)
        _note_flush_outcome(index_file.parent, committed.directory_flush, index_file, lock_file.name)


class RebuiltIndex(NamedTuple):
    """What a rebuild read and what it wrote."""

    index_file: Path
    """The index that was replaced."""

    batches: int
    """Batch metadata files that contributed at least one injection."""

    events: int
    """Distinct ``event_id`` values in the rebuilt index."""


#: The name this result carried while the signal index was the only one.
RebuiltSignalIndex = RebuiltIndex


def rebuild_signal_index(metadata_directory: Path, encoding: str = "utf-8") -> RebuiltIndex:
    """Rebuild ``signal_index.yaml`` from the batch metadata files, discarding what it held.

    See :func:`_rebuild_index`, which this and :func:`rebuild_glitch_index` are both names for.

    Args:
        metadata_directory: Directory holding ``*.metadata.json`` and the index.
        encoding: File encoding for reading the metadata files.

    Returns:
        The index written, and how much went into it.
    """
    return _rebuild_index(SIGNAL_INDEX, metadata_directory, encoding)


def rebuild_glitch_index(metadata_directory: Path, encoding: str = "utf-8") -> RebuiltIndex:
    """Rebuild ``glitch_index.yaml`` from the batch metadata files, discarding what it held.

    See :func:`_rebuild_index`. A directory whose runs injected no glitches rebuilds to an empty
    index rather than being refused: a run without glitches is an ordinary run, unlike a directory
    with no batch metadata files at all, which means the wrong path was given.

    Args:
        metadata_directory: Directory holding ``*.metadata.json`` and the index.
        encoding: File encoding for reading the metadata files.

    Returns:
        The index written, and how much went into it.
    """
    return _rebuild_index(GLITCH_INDEX, metadata_directory, encoding)


def rebuild_truth_indexes(metadata_directory: Path, encoding: str = "utf-8") -> list[RebuiltIndex]:
    """Rebuild every truth index from the batch metadata files, discarding what they held.

    One index per catalogue -- signals and glitches -- so this replaces two files, and two
    files cannot be replaced as a single atomic act. Rebuilding them one after the other
    naively means a failure on the second leaves the pair half rebuilt, with the first
    index replaced, its digest re-recorded, and a message that says only that the command
    failed.

    So the failure that *can* be avoided is avoided. Every index's sources are derived
    first, writing nothing, and a directory that cannot produce all of them is refused
    before any of them is touched. That covers the case a pair is actually exposed to:
    validation is per catalogue -- one index reads ``signal.injections`` and the other
    ``noise.glitch_injections`` -- so a record whose shape one accepts and the other
    refuses would otherwise pass the first rebuild and stop the second.

    The pre-pass is an extra read, not a substitute for the authoritative one. Each
    rebuild still scans the metadata files inside its own lock, which is load-bearing:
    a batch writes its metadata file and only then takes the lock to add its index entry,
    so a scan taken outside would miss a batch mid-update.

    What remains is a write that fails part-way -- a full disk, a revoked permission --
    which is reported rather than hidden: :class:`PartialIndexRebuildError` names the
    indexes that were rebuilt, so an operator knows which half of the pair is current.

    Args:
        metadata_directory: Directory holding ``*.metadata.json`` and the indexes.
        encoding: File encoding for reading the metadata files.

    Returns:
        One result per index, in the order they were rebuilt.

    Raises:
        IndexRebuildError: If the directory holds no batch metadata files, or one of them
            cannot be read, parsed, or decoded into the shape any index reads. Nothing has
            been written.
        PartialIndexRebuildError: If an index was written -- with or without its digest --
            and a later one was not. Its ``rebuilt`` and ``committed_without_digest``
            attributes say which is which, because the two need different repairs.
        IndexDigestNotRecordedError: If the last index was written but its digest could not
            be recorded, in which case every index is current and only a sidecar is behind.
        OSError: If the first index cannot be written.
    """
    for spec in TRUTH_INDEXES:
        # Read-only: builds the mapping each index would hold and throws it away. The point
        # is the validation it performs on the way.
        _index_from_batch_metadata(spec, metadata_directory, encoding)

    rebuilt: list[RebuiltIndex] = []
    for position, spec in enumerate(TRUTH_INDEXES):
        untouched = TRUTH_INDEXES[position + 1 :]
        try:
            rebuilt.append(_rebuild_index(spec, metadata_directory, encoding))
        except IndexDigestNotRecordedError as error:
            # A different outcome from the one below, and telling them apart is the whole
            # point of reporting: `_record_digest` runs *after* the index is committed, so
            # this index has been replaced. Saying it "still holds whatever it held before"
            # would send an operator looking for contents that no longer exist -- which is
            # what the first version of this reporting did say.
            if not untouched:
                # Nothing was skipped, so the error already describes the whole outcome, and
                # its message carries re-baselining advice this one could only restate.
                raise
            raise PartialIndexRebuildError(
                f"Replaced {spec.index_file_name}, but could not record its digest: {error} "
                f"That index is current and correct; its sidecar is behind it and will refuse "
                f"every later write until it is re-baselined, as the message above describes. "
                f"{', '.join(other.index_file_name for other in untouched)} was not rebuilt at "
                f"all and still holds whatever it held before, which may be what needed "
                f"repairing.",
                rebuilt=rebuilt,
                committed_without_digest=metadata_directory / spec.index_file_name,
            ) from error
        except (IndexRebuildError, OSError, yaml.YAMLError) as error:
            if not rebuilt:
                raise
            replaced = ", ".join(str(result.index_file) for result in rebuilt)
            remaining = ", ".join(other.index_file_name for other in TRUTH_INDEXES[position:])
            raise PartialIndexRebuildError(
                f"Rebuilt {replaced}, then could not rebuild {spec.index_file_name}: {error} "
                f"The indexes named first are current and their digests are recorded; "
                f"{remaining} still hold whatever they held before, which may be what needed "
                f"repairing. Fix the cause and run the command again -- a rebuild is idempotent, "
                f"so repeating it on the ones already done costs nothing.",
                rebuilt=rebuilt,
            ) from error
    return rebuilt


def _rebuild_index(spec: IndexSpec, metadata_directory: Path, encoding: str = "utf-8") -> RebuiltIndex:
    """Rebuild one truth index from the batch metadata files, discarding what it held.

    The index is a cache. The batch metadata files are the source of truth -- ``signal.injections``
    and the ``signal`` outputs of each batch -- so an index that has lost entries can be recovered
    exactly, without rerunning anything. That matters because :func:`update_signal_index` does not
    protect every case: it degrades to an unsynchronised write where ``fcntl`` is missing or the
    filesystem refuses ``flock``, and writers on different hosts are refused rather than merged
    (see :class:`StaleIndexReadError`). Each of those leaves a directory whose frames are right and
    whose id lookup is not, and this is what repairs it.

    Rebuilding also re-baselines the sidecar's digest, so the recovery previously written out as
    "delete the index's sidecar by hand" (the index's name plus :data:`INDEX_LOCK_SUFFIX`, see
    :func:`_index_lock_file`) is now a command that leaves the directory in a
    state the staleness guard accepts. Hand-editing the index and hand-deleting the sidecar remain
    possible and remain a way to get it wrong.

    Held under the same exclusive lock as an incremental update, so a rebuild and a running batch
    cannot interleave. **The metadata files are read inside the lock, not before it**, and that is
    load-bearing rather than tidy: a batch writes its metadata file and only then takes the lock to
    add its index entry, so a scan taken outside would miss a batch that is mid-update and the
    rebuild would overwrite the entry it went on to write. Scanning under the lock puts that batch
    on one side or the other -- either its file is already listed, or it has yet to touch the index
    and appends to the rebuilt one when it acquires the lock.

    The existing index is **not** read: a rebuild replaces it wholesale, so there is nothing for a
    stale read of it to corrupt -- which is why this works in the wedged states above, where an
    update refuses.

    .. warning::

        A rebuild is only as complete as the directory listing it gets, and the lock does not fix
        that across hosts any more than it does for an update. On a shared filesystem whose client
        caches directory entries, a batch metadata file written seconds ago by another host may not
        be listed yet, and the rebuilt index will not mention it -- silently, because a missing
        file and a directory that never held it look identical from here. Stop writers on other
        hosts and let the listing settle before rebuilding there.

    Batch order follows the metadata file names, sorted. An incremental index instead carries the
    order the runs happened in, so the two can list one event's batches differently while holding
    the same set. Nothing reads that order -- :func:`~gwmock.cli.utils.signal_lookup.find_signals`
    flattens and deduplicates the frames -- but a byte comparison of two indexes is not a valid
    equality test.

    Args:
        spec: Which index to rebuild, and where its events come from.
        metadata_directory: Directory holding ``*.metadata.json`` and the index.
        encoding: File encoding for reading the metadata files.

    Returns:
        The index written, and how much went into it.

    Raises:
        IndexRebuildError: If the directory holds no batch metadata files, or one of them
            cannot be read, cannot be parsed, or does not decode into the shape of a batch
            metadata record.
        IndexDigestNotRecordedError: If the index was written but its digest could not be
            recorded.
        OSError: If the index cannot be written.
    """
    # Checked before the lock as well as inside it, so a mistyped path fails without leaving a
    # stray sidecar in whatever directory it named. The check inside is the one that counts.
    _require_batch_metadata(metadata_directory)

    index_file = metadata_directory / spec.index_file_name
    lock_file = _index_lock_file(index_file)
    with _exclusive_index_lock(index_file):
        index, contributing = _index_from_batch_metadata(spec, metadata_directory, encoding)
        committed = _atomically_write_index(index_file, index)
        _record_digest(lock_file, committed.digest)
        _note_flush_outcome(index_file.parent, committed.directory_flush, index_file, lock_file.name)
    logger.info("Rebuilt %s from %d batch metadata file(s): %d event(s).", index_file, contributing, len(index))
    return RebuiltIndex(index_file=index_file, batches=contributing, events=len(index))


def _is_sidecar(file: Path) -> bool:
    """Whether *file* is what an index is locked through: a regular file with a digest, or nothing, in it."""
    if file.is_symlink() or not file.is_file():
        return False
    try:
        return re.fullmatch(r"\s*([0-9a-f]{64}|absent)?\s*", file.read_text(encoding="utf-8")) is not None
    except UnicodeDecodeError:
        return False


def restore_indexes(metadata_directory: Path, is_own: Callable[[Path], bool]) -> None:
    """Make the indexes of a stopped run again from its batch records, so that it can add to them.

    What is there may have been put there since, and need not even be an index, so it is moved aside. So is a record
    that is none, or that the run has not written.

    Args:
        metadata_directory: Directory holding ``*.metadata.json`` and the indexes.
        is_own: Says of a record whether the run has written it.
    """
    for name in INDEX_FILE_NAMES:
        lock_file = _index_lock_file(file := metadata_directory / name)
        if not (os.path.lexists(file) or os.path.lexists(lock_file)):
            continue
        if os.path.lexists(lock_file) and not _is_sidecar(lock_file):
            _set_aside(lock_file)
        # The sidecar itself stays: another writer can hold the lock on it, which a new one would not honour.
        with _exclusive_index_lock(file):
            if os.path.lexists(file):
                _set_aside(file)
            if lock_file.exists():
                os.truncate(lock_file, 0)  # the digest of the index that is gone
    index: dict[str, str] = {}
    for file in sorted(metadata_directory.glob("*.metadata.json")):
        if not is_own(file):
            _set_aside(file)
            continue
        try:
            record = json.loads(file.read_text(encoding="utf-8"))
            for spec in TRUTH_INDEXES:
                _validated_batch_metadata(spec, file, record)
            index |= {Path(output).name: file.name for output in record["output_files"]}
        except (OSError, ValueError, KeyError, TypeError, IndexRebuildError):
            _set_aside(file)
    if index:
        _atomically_write_index(metadata_directory / METADATA_INDEX_FILE_NAME, index)
        for spec in TRUTH_INDEXES:
            if _index_from_batch_metadata(spec, metadata_directory, "utf-8")[1]:
                _rebuild_index(spec, metadata_directory)


def _require_batch_metadata(metadata_directory: Path) -> list[Path]:
    """Return the batch metadata files in *metadata_directory*, refusing if there are none.

    Refused rather than treated as "a run that injected nothing". A metadata directory always
    holds the batch records that produced it, so an empty listing means the wrong directory --
    and writing an empty index there would replace a correct one on a mistyped path, which is
    the opposite of what a repair command is for.

    Args:
        metadata_directory: Directory holding ``*.metadata.json``.

    Returns:
        The metadata files, sorted by name.

    Raises:
        IndexRebuildError: If the directory holds none.
    """
    metadata_files = sorted(metadata_directory.glob("*.metadata.json"))
    if not metadata_files:
        raise IndexRebuildError(
            f"No batch metadata files (*.metadata.json) found in {metadata_directory}, so there is "
            "nothing to rebuild the index from. Check the path: rebuilding against the "
            "wrong directory would replace a correct index with an empty one."
        )
    return metadata_files


def _index_from_batch_metadata(spec: IndexSpec, metadata_directory: Path, encoding: str) -> tuple[dict[str, Any], int]:
    """Build the index a directory's batch metadata files describe, without writing it.

    Args:
        spec: Which index to build, and where its events come from.
        metadata_directory: Directory holding ``*.metadata.json``.
        encoding: File encoding for reading them.

    Returns:
        The index mapping, and how many batches contributed at least one injection.

    Raises:
        IndexRebuildError: If the directory holds no batch metadata files, or one of them
            cannot be read, cannot be parsed, or does not decode into the shape of a batch
            metadata record.
    """
    index: dict[str, Any] = {}
    contributing = 0
    for metadata_file in _require_batch_metadata(metadata_directory):
        try:
            decoded = json.loads(metadata_file.read_text(encoding=encoding))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            # Refused, where `find_signals` skips an unreadable file and carries on. The two are
            # answering different questions: a query returns what it can find, while a rebuild
            # replaces the index, so a file skipped here is an event silently deleted from the
            # lookup by the very command run to restore it.
            _refuse_metadata_file(metadata_file, f"could not be read ({error})", error)
        metadata, injections = _validated_batch_metadata(spec, metadata_file, decoded)
        if not injections:
            continue
        _record_batch_in_index(spec, index, injections, metadata, metadata_file.name)
        contributing += 1
    return index, contributing


def _refuse_metadata_file(metadata_file: Path, detail: str, cause: BaseException | None = None) -> NoReturn:
    """Refuse the whole rebuild because one batch metadata file cannot be used.

    One function for both refusals -- the file that will not decode and the file that decodes into
    the wrong shape -- so the reason a rebuild is all-or-nothing is stated once and cannot drift
    between them.

    Args:
        metadata_file: The file that stopped the rebuild.
        detail: What is wrong with it, as a clause completing "<name> ...".
        cause: The underlying error, when there was one.

    Raises:
        SignalIndexRebuildError: Always.
    """
    raise IndexRebuildError(
        f"Cannot rebuild the index: {metadata_file.name} {detail}. Every batch metadata "
        "file has to be usable, because an index built from the rest would be missing exactly the "
        "events this one recorded and would look complete. The existing index has not been "
        "touched."
    ) from cause


def _validated_batch_metadata(
    spec: IndexSpec, metadata_file: Path, decoded: Any
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Check that a decoded batch metadata record has the shape the rebuild reads, and return it.

    Parsing as JSON is not the same as being a batch metadata record, and the gap between the two
    is a real file on disk that this command is pointed at precisely when the directory is already
    in a bad state. ``[]``, ``null``, or a ``signal`` that is a string all decode cleanly and then
    fail at ``.get`` with an ``AttributeError`` -- a traceback where the docstring, the CLI help
    and the user guide all promise a refusal naming the file. Found in review.

    Every field the rebuild goes on to touch is checked here, including the nested ones:
    :func:`_record_batch_in_index` indexes into each injection and each output, so validating only
    the top level would move the traceback rather than remove it.

    Not applied to :func:`_update_index`, deliberately. Its record is built in-process by the
    run that is writing it, a few frames up the stack; there is no file, no decode, and nothing to
    distrust. Validating it would be a per-batch cost paid to guard against gwmock having
    constructed its own record wrongly, which is a bug for a test to catch rather than a shape for
    a hot path to re-check.

    ``outputs`` is normalised to a list on the returned record, so an explicit ``null`` is read the
    way an absent key already was rather than becoming a ``TypeError`` in the builder.

    Args:
        spec: Which index is being rebuilt, and which section of the record it reads.
        metadata_file: The file the record came from, named in any refusal.
        decoded: Whatever ``json.loads`` returned.

    Returns:
        The record, and its events (empty when it records none).

    Raises:
        IndexRebuildError: If any part of the record is not the shape the rebuild reads.
    """

    def refuse(field: str, value: Any, expected: str) -> NoReturn:
        _refuse_metadata_file(
            metadata_file,
            f"parsed as JSON but is not a usable batch metadata record: {field} is "
            f"{type(value).__name__}, not {expected}",
        )

    if not isinstance(decoded, dict):
        refuse("the top-level value", decoded, "an object")

    section = decoded.get(spec.section)
    if section is not None and not isinstance(section, dict):
        refuse(f"'{spec.section}'", section, "an object")

    injections = (section or {}).get(spec.events_key)
    if injections is not None and not isinstance(injections, list):
        refuse(f"'{spec.events_path}'", injections, "a list")

    for position, injection in enumerate(injections or []):
        if not isinstance(injection, dict):
            refuse(f"'{spec.events_path}[{position}]'", injection, "an object")
        event_id = injection.get("event_id")
        # `str(event_id)` is the index key, so anything it would stringify into nonsense has to
        # stop here: a mapping or a list would key the entry by its repr, and a float by a
        # spelling (`3.0`) that the integer lookup in `find_signals` never asks for. `bool` is an
        # `int` subclass and would key on `True`, so it is excluded by name.
        if event_id is not None and (isinstance(event_id, bool) or not isinstance(event_id, (int, str))):
            refuse(f"'{spec.events_path}[{position}].event_id'", event_id, "an integer or a string")
        if spec.parameters_key is not None:
            parameters = injection.get(spec.parameters_key)
            if parameters is not None and not isinstance(parameters, dict):
                refuse(f"'{spec.events_path}[{position}].{spec.parameters_key}'", parameters, "an object")

    outputs = decoded.get("outputs")
    if outputs is not None and not isinstance(outputs, list):
        refuse("'outputs'", outputs, "a list")
    for position, output in enumerate(outputs or []):
        if not isinstance(output, dict):
            refuse(f"'outputs[{position}]'", output, "an object")
        # Read off the builder's own inclusion test rather than restated beside it.
        # `_record_batch_in_index` records every matching output whose `path` key is *present*, so
        # every present key has to be a string. An earlier version restated the rule as
        # `path is not None`, which is a different condition: an explicit `"path": null` is present,
        # so the builder took it, and the rebuilt index carried `frames: [null]` -- which
        # `gwmock find-signal --id` then cannot join into its output. Found in review. Whatever the
        # builder includes, this validates; the two conditions are now the same sentence.
        if "path" in output and not isinstance(output["path"], str):
            refuse(f"'outputs[{position}].path'", output["path"], "a string")

    decoded["outputs"] = outputs or []
    # Every element was checked above, so the narrowing is a fact the loop established rather than
    # an assumption this line makes.
    return decoded, cast("list[dict[str, Any]]", injections or [])


def _require_fresh_index_read(index_file: Path, lock_file: Path) -> None:
    """Refuse to proceed when this process cannot see the index the sidecar says is current.

    Holding the lock does not make the read trustworthy across hosts: acquiring it revalidates
    the sidecar, not the index, so a client with a cached view reads an older index -- or none --
    and writing then discards everything it could not see. Measured on a shared NFS home, where
    the lock excluded correctly for 26.7 s and the update was lost anyway.

    The comparison is against the sidecar because that is the file the lock *does* make the
    filesystem revalidate, and it is written in place so it keeps its inode.

    A sidecar with no digest predates this guard and is accepted with a warning: refusing would
    break every in-flight run on upgrade, a certain cost against an uncertain one. The window is
    one unprotected write *per writer that has not yet recorded a digest* -- so on a directory
    shared by several hosts, each gets one pass before any of them records, and the original bug
    is reachable for exactly those writes. That acceptance should become a refusal once no index
    predates the release carrying this.

    Args:
        index_file: Path to the index file.
        lock_file: The sidecar holding the digest of the last committed index.

    Raises:
        StaleIndexReadError: If the index this process reads is not the one last committed.
    """
    recorded = _recorded_digest(lock_file)
    if recorded is None:
        if not index_file.exists():
            # A fresh directory, not a legacy one: the lock creates the sidecar empty, so the
            # first write into any new directory would otherwise warn that an index which does
            # not exist "predates the staleness guard". Warning on every clean run is how the
            # message that matters gets ignored. A directory whose runs have no glitches reaches
            # this on every batch, since the glitch index is never created there.
            return
        logger.warning(
            "The index at %s has no digest recorded in %s, so this write cannot verify it "
            "is reading the current index. Predates the staleness guard; accepted until a digest "
            "is recorded -- on a directory shared by several hosts each unprotected writer gets "
            "one such pass, so the first post-upgrade write is the one to run from a single host.",
            index_file,
            lock_file.name,
        )
        return
    seen = _index_digest(index_file)
    if seen == recorded:
        return
    raise StaleIndexReadError(
        f"This process reads {index_file} as {seen}, but {lock_file.name} records the last "
        f"committed index as {recorded}, so the read is stale and writing would discard entries "
        "this process cannot see. Causes, in the order worth checking: (1) a filesystem cache on "
        "a shared mount, where the lock is held correctly and the index is still read from an "
        "out-of-date view -- retry, and if it persists the writers are on different hosts and "
        "must be serialised outside gwmock; (2) the index was deleted or rebuilt by hand, which "
        "is legitimate -- it is a rebuildable cache -- but leaves the sidecar describing an index "
        f"that no longer exists; (3) a previous run could not record its digest. For (2) and (3) "
        f"the repair is `gwmock reindex --metadata-dir {index_file.parent}`, which rebuilds the "
        "index from the batch metadata files -- their injections are the source of truth -- and "
        "re-records the digest to match, so nothing is left resting on whichever index happens to "
        f"be on disk. Failing that, stop every writer against this directory and delete "
        f"{lock_file.name}, which re-baselines the digest on the next write against the index as "
        "it stands: that discards nothing the sidecar holds, but it also accepts an index that "
        "has already lost entries, which the rebuild does not. **Stop the writers first** -- "
        "removing it while another process holds the old inode lets a third create and lock a new "
        "one, so two writers hold different locks and are no longer serialised."
    )


def _record_batch_in_index(
    spec: IndexSpec,
    index: dict[str, Any],
    injections: list[dict[str, Any]],
    metadata: dict[str, Any],
    metadata_file_name: str,
) -> None:
    """Add one batch's contribution to *index*, in place.

    Shared by the incremental update and by the rebuild, deliberately. The two have to agree on
    what an entry looks like -- a rebuild that produced a subtly different shape would be a repair
    that corrupts -- and one implementation is the only way to say that which cannot drift. The
    rebuild test asserts the two paths produce the same mapping, so a change here that only suits
    one of them fails.

    Args:
        spec: Which index is being built, and how its entries are shaped.
        index: The index being built or updated; mutated in place.
        injections: The batch's events -- injected signals, or injected glitches.
        metadata: The batch metadata record.
        metadata_file_name: File name of that batch metadata record.
    """
    frames = [
        output["path"]
        for output in metadata.get("outputs", [])
        if output.get("kind") == spec.output_kind and "path" in output
    ]
    for injection in injections:
        event_id = injection.get("event_id")
        if event_id is None:
            continue
        # Appended, not assigned. A signal reaches every frame its samples land in, and each of those
        # frames belongs to a different batch writing this index in turn, so the previous
        # `index[event_id] = ...` kept whichever batch happened to write last. For a continuous wave
        # that is one frame out of every frame in the run; for a 48 s inspiral across 32 s segments it
        # was one of three, and not the one holding the merger.
        entry = index.setdefault(
            str(event_id),
            {"batches": [], spec.time_key: spec.event_time(injection)},
        )
        entry["batches"].append({"metadata": metadata_file_name, "frames": frames})


def _update_index_locked(
    spec: IndexSpec,
    index_file: Path,
    injections: list[dict[str, Any]],
    metadata: dict[str, Any],
    metadata_file_name: str,
    encoding: str,
) -> _CommittedIndex:
    """Do the read-modify-write, with the caller holding the index lock.

    Split out so the critical section is a single named span: the read, the withdrawal and the
    write must all be inside one lock, and a reader of :func:`_update_index` should not have
    to trace an indented block to confirm it.

    Args:
        spec: Which index is being updated.
        index_file: Path to the index file.
        injections: The batch's events.
        metadata: The batch metadata record just written.
        metadata_file_name: File name of that batch metadata record.
        encoding: File encoding for reading the index file.

    Returns:
        The committed index's digest and the durability of the rename that installed it, for the
        caller to record and, when the durability is unverifiable, to warn about.
    """
    if index_file.exists():
        try:
            with index_file.open(encoding=encoding) as f:
                index = yaml.safe_load(f) or {}
        except (OSError, yaml.YAMLError) as e:
            logger.warning("Failed to load %s: %s. Creating new index.", index_file.name, e)
            index = {}
    else:
        index = {}

    # Withdraw this batch's previous contribution, per event, so a re-run or overwrite (which may
    # now inject different or no events) cannot leave stale id -> frame rows the fast path would
    # trust. This used to drop whole entries whose `metadata` matched, which was equivalent only
    # while an entry belonged to exactly one batch -- and that is the assumption being removed here.
    index = _withdraw_batch(spec, index, metadata_file_name)

    _record_batch_in_index(spec, index, injections, metadata, metadata_file_name)

    try:
        return _atomically_write_index(index_file, index)
    except (OSError, yaml.YAMLError) as e:
        logger.error("Failed to save %s: %s", index_file.name, e)
        raise


def _set_aside(file: Path) -> None:
    """Rename *file* to a name beside it that nothing has, not even a broken link."""
    number = 1
    while os.path.lexists(target := file.with_name(f"{file.name}.interrupted-{number}")):
        number += 1
    file.rename(target)
    logger.warning("Moved %s, left by a run that was stopped, to %s.", file, target.name)
