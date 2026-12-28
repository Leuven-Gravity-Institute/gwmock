"""Reading and writing an index file safely: its lock, its recorded digest, the atomic replace and the flush to disk."""

from __future__ import annotations

import errno
import hashlib
import logging
import os
import stat
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from enum import Enum
from functools import cache
from pathlib import Path
from typing import Any, NamedTuple

import yaml

from gwmock.cli.utils.truth_index import TRUTH_INDEXES

logger = logging.getLogger("gwmock")

#: The metadata directory's index of batch records.
METADATA_INDEX_FILE_NAME = "index.yaml"

#: All the indexes of a records directory.
INDEX_FILE_NAMES = (METADATA_INDEX_FILE_NAME, *(spec.index_file_name for spec in TRUTH_INDEXES))

#: Suffix of the sidecar lock file an index is updated under.
INDEX_LOCK_SUFFIX = ".lock"


class StaleIndexReadError(RuntimeError):
    """The index this process read is not the one the sidecar says is current.

    Raised instead of writing, because writing is what discards the entries this process cannot
    see. The usual cause is a client cache on a shared filesystem: the lock is held correctly and
    the index is still read from a stale view, since acquiring the lock revalidates the sidecar
    rather than the index.
    """


class IndexDigestNotRecordedError(RuntimeError):
    """The index was committed but its digest could not be recorded.

    Distinct from :class:`StaleIndexReadError`: nothing is stale and no data is lost, but the
    sidecar is now behind the index, and every later write refuses until it is re-baselined.
    """


try:  # pragma: no cover - the except branch is unreachable on the supported platforms
    import fcntl
except ImportError:  # pragma: no cover - Windows, which the CI matrix does not cover
    fcntl = None  # type: ignore[assignment]


# `flock` errnos meaning "this filesystem cannot do advisory locks", as opposed to "you may not".
# Only these fall back to an unlocked write; a refusal such as EACCES still raises.
_LOCKING_UNSUPPORTED = frozenset(
    getattr(errno, name) for name in ("EOPNOTSUPP", "ENOLCK", "ENOSYS", "ENOTSUP") if hasattr(errno, name)
)


@cache
def _warn_unlocked_once() -> None:
    """Say once per process that the index is being updated without a lock.

    Cached rather than flagged so the "warns once" claim is enforced by the decorator instead of
    by a global nobody re-checks.
    """
    logger.warning("fcntl unavailable: the truth indexes are updated without a lock, so concurrent runs can race.")


@contextmanager
def _exclusive_index_lock(index_file: Path) -> Iterator[None]:
    """Hold an exclusive cross-process lock for the whole read-modify-write of the index.

    A lock is needed rather than a thread lock because the writers are separate *runs* sharing a
    metadata directory, in separate interpreters. The lock lives in a sidecar file rather than on
    the index itself: the index is replaced by :func:`_atomically_write_index`, and a lock held on
    a replaced inode protects nothing once the rename lands.

    The sidecar is created and left in place, never unlinked. Deleting it on release would let a
    second process hold a lock on an unlinked inode while a third creates a fresh one and takes a
    lock nobody else can see -- the classic unlink race. An empty stray file is the cheaper cost.

    **The sidecar is never tighter than the index**, which is not cosmetic: ``flock`` needs a
    writable descriptor, so whoever may write the index must be able to open the sidecar for
    append. Leaving the sidecar at the umask default while the index is group-writable gives a
    second account read access to the index and a ``PermissionError`` at the lock -- the
    multi-account case this locking exists to serve, broken at the gate. Alignment only ever
    widens; see :func:`_align_lock_mode`.

    Where ``fcntl`` is unavailable (Windows, which this project does not test) the body runs
    unlocked and says so once, rather than failing at import: an unsynchronised index is what the
    caller had before, while an ImportError would take out a working single-writer run.

    Args:
        index_file: Path to the index file; the sidecar sits beside it.

    Yields:
        Nothing. The lock is held for the duration of the block.
    """
    # No `# pragma: no cover` any more, and that is the point: this branch broke three times in one
    # day while it was excluded, each time caught by a reviewer reading rather than by a failure.
    # `tests/cli/test_signal_index_without_locking.py` makes it reachable by setting `fcntl` to
    # `None`, and tripwires `os.fchmod` and `os.fchown` so a return of those two names to this path
    # fails a test. It does **not** simulate Windows -- nothing here does, and the real differences
    # that remain are tracked rather than tested.
    if fcntl is None:
        _warn_unlocked_once()
        yield
        return

    lock_file = _index_lock_file(index_file)
    lock_file.parent.mkdir(parents=True, exist_ok=True)
    try:
        handle = lock_file.open("a+")
    except PermissionError as error:
        # This, not the chmod below, is where a second account actually fails: `flock` needs a
        # writable descriptor, so a sidecar tighter than the index stops a writer at the gate with
        # a bare Errno 13 that says nothing about locks. Name the cause and the repair.
        raise PermissionError(
            f"Cannot open the signal-index lock at {lock_file} for writing, so this run cannot "
            f"safely update {index_file.name}. Taking the lock needs write access to the sidecar; "
            "have its owner widen it to match the index (the owner's next gwmock run does this "
            "automatically)."
        ) from error
    with handle:
        # After the open, so the very first run aligns its own sidecar rather than leaving it at
        # the umask default for the next one to repair.
        _align_lock_mode(lock_file, index_file)
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        except OSError as error:
            if error.errno not in _LOCKING_UNSUPPORTED:
                raise
            # The filesystem does not implement advisory locks. Failing here would break a write
            # that succeeds -- and did succeed before locking existed -- on exactly the shared
            # filesystems this feature is aimed at. Degrade to the previous unsynchronised
            # behaviour and say so, the same trade as a missing `fcntl` module.
            _warn_unlocked_once()
            yield
            return
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _index_lock_file(index_file: Path) -> Path:
    """Return the sidecar *index_file* is locked through and its digest is recorded in.

    The one place the sidecar is named: the lock taker and every writer that records a digest call
    this, so the file they lock and the file they record into cannot drift apart, and seal's refusal
    pattern (built from :data:`INDEX_LOCK_SUFFIX`) names the file they write.

    Args:
        index_file: The index the sidecar sits beside.

    Returns:
        ``index_file`` with :data:`INDEX_LOCK_SUFFIX` appended to its name.
    """
    return index_file.with_name(index_file.name + INDEX_LOCK_SUFFIX)


def _align_lock_mode(lock_file: Path, index_file: Path) -> None:
    """Widen the sidecar so everyone who may write the index can take the lock. Best effort.

    **Widen only.** Matching the index exactly would also *narrow*, and a sidecar is a permission
    surface in its own right: an operator may deliberately open it to an account that takes locks
    without writing the index. Silently pulling that back on the owner's next run would remove a
    capability with no signal and no opt-out, to fix a problem nobody had. Too-tight sidecars are
    the failure this repairs; too-loose ones are somebody's decision.

    Only the file's owner may ``chmod``, so this cannot be an invariant every caller restores.
    The owner's next run repairs a sidecar written before this behaviour existed.

    Args:
        lock_file: The sidecar; may not exist yet.
        index_file: The index whose access the sidecar must not be tighter than.
    """
    desired = _existing_index_mode(index_file)
    current = _existing_index_mode(lock_file)
    if desired is None or current is None:
        return
    widened = current | desired
    if widened == current:
        return
    try:
        os.chmod(lock_file, widened)
    except (FileNotFoundError, PermissionError):
        return
    logger.debug("Widened %s from %s to %s to match the index.", lock_file, oct(current), oct(widened))


def _index_digest(index_file: Path) -> str:
    """Return a digest of the index's bytes, or the marker for "no index".

    Bytes rather than the parsed mapping: the point is to detect that *this read* differs from
    what the last writer committed, and a re-serialisation could mask a difference the reader
    would then act on.

    Args:
        index_file: Path to the index file.

    Returns:
        Hex digest, or ``"absent"`` when the file does not exist.
    """
    try:
        return hashlib.sha256(index_file.read_bytes()).hexdigest()
    except FileNotFoundError:
        return "absent"


def _recorded_digest(lock_file: Path) -> str | None:
    """Return the digest the sidecar records, or ``None`` when it records none.

    ``None`` means an index predating this guard, not a mismatch.

    Args:
        lock_file: The sidecar beside the index.

    Returns:
        The recorded hex digest or ``"absent"`` marker, or ``None`` if unrecorded.
    """
    try:
        recorded = lock_file.read_text(encoding="utf-8").strip()
    except FileNotFoundError:
        return None
    except (OSError, UnicodeDecodeError) as error:
        # `None` means "no digest yet", which is the permissive legacy path. A sidecar that
        # exists and cannot be read is not that: it is a sidecar whose digest we are unable to
        # check, and treating it as absent would silently disable the guard on a corrupt or
        # unreadable file. Refuse instead.
        raise StaleIndexReadError(
            f"The index sidecar {lock_file} exists but could not be read ({error}), so "
            "this write cannot verify it is reading the current index. Stop all writers against "
            f"this metadata directory, then delete {lock_file.name} to re-baseline the digest; "
            "it holds only the digest and the lock, no data."
        ) from error
    return recorded or None


def _record_digest(lock_file: Path, digest: str) -> None:
    """Write the digest of the index just committed into the sidecar.

    Written in place, deliberately: the sidecar keeps its inode so the lock and this record stay
    on the file the lock made the filesystem revalidate. Replacing it by rename -- as the index
    is -- would reintroduce the cached-dentry problem this exists to detect.

    Written *after* the index, so a failure in between leaves the sidecar behind rather than
    ahead: ahead would promise an index that was never committed, which is silent. Behind is
    loud — but **not self-correcting**, and an earlier version of this docstring wrongly called
    it "recoverable". Nothing advances the recorded digest except this function, which runs only
    after a successful update, which the guard is by then refusing; the directory wedges until
    the sidecar is removed. That is why a failure here is raised rather than logged and dropped:
    the operator learns at the point of the fault, with the index intact, instead of meeting a
    permanent refusal on the next batch.

    Args:
        lock_file: The sidecar beside the index.
        digest: Digest of the index as committed.
    """
    try:
        # "r+" with a create fallback. The sidecar is normally created when the lock is taken,
        # but the `fcntl is None` branch yields without creating it, and plain "r+" would then
        # raise FileNotFoundError on every update -- telling the operator to delete a file that
        # does not exist, on the platform the lock deliberately degrades for.
        #
        # Not "a+": that sets O_APPEND, so writes go to the end whatever the seek position, and
        # the digest would accumulate rather than replace. Caught by the digest tests.
        try:
            handle = lock_file.open("r+", encoding="utf-8")
        except FileNotFoundError:
            handle = lock_file.open("w", encoding="utf-8")
        with handle:
            handle.write(digest)
            handle.truncate()
            handle.flush()
            os.fsync(handle.fileno())
    except OSError as error:
        # Being able to take the lock does not mean the write will land: fsync can still fail
        # with EIO or ENOSPC. Swallowing it would leave the index committed and the sidecar
        # behind, which is the permanent wedge described above -- discovered by whoever runs the
        # next batch, with a message blaming a cache that is not the cause.
        logger.error("Could not record the index digest in %s: %s", lock_file, error)
        raise IndexDigestNotRecordedError(
            f"The index was committed, but its digest could not be recorded in "
            f"{lock_file.name} ({error}). The index itself is intact and correct. Until the "
            f"digest is re-synced every later write will refuse as stale. Stop every writer "
            f"against this directory, then delete {lock_file.name} to re-baseline it -- it holds "
            "only the digest and the lock, no data. Deleting it while a writer is running lets "
            "two processes lock different inodes and stop being serialised."
        ) from error


class _CommittedIndex(NamedTuple):
    """An index that has been installed, and what is known about the durability of its name."""

    digest: str
    """The sha256 of the bytes committed."""

    directory_flush: _DirectoryFlush
    """Whether the rename that installed those bytes was made durable."""


# The backoff between attempts at the rename that installs the index, in seconds, one entry per
# retry. Windows refuses `MoveFileEx` onto a destination another process holds open, and a *reader* is
# enough: `find_signals` and the CLI's own lookups open the index, so on Windows an update fails with
# `PermissionError` for as long as any consumer has it open. POSIX permits the rename regardless. The
# two ways to close that were to make the writer wait, or to document that consumers must not hold the
# index open; the writer waits, because the second pushes a constraint onto every reader of a file
# whose whole purpose is being read.
#
# Written out rather than derived from a factor and a count so both bounds are readable at once: five
# retries after the first attempt -- six attempts -- and 0.62 s of sleeping if every one of them is
# refused. Both bounds matter. The caller is a per-batch loop under an exclusive lock, so a rename that
# cannot be made to happen must fail soon rather than stall the run holding the lock; 0.62 s covers the
# open-read-close of a lookup, which is the contention this can actually wait out, and deliberately not
# a consumer that keeps the index open across seconds, which is a configuration to fix rather than a
# transient to absorb.
#
# No jitter. Jitter de-correlates contenders that collide on a resource, and the writers here do not
# collide on this one: they are serialised by the index's `flock` well before the rename, and what this
# waits for is a *reader* closing a handle. Adding it would buy nothing, and would cost the schedule
# the property its tests assert against: a bound that can be read off the tuple.
_INDEX_RENAME_BACKOFF_SECONDS: tuple[float, ...] = (0.02, 0.04, 0.08, 0.16, 0.32)


def _replace_index_with_retry(temporary: Path, index_file: Path) -> None:
    """Rename *temporary* onto *index_file*, retrying a refusal a reader can be holding it open for.

    Only ``PermissionError`` is retried, and that is the whole of the transient case: the Windows
    refusals this exists for -- ``ERROR_SHARING_VIOLATION`` from a handle on the destination and
    ``ERROR_ACCESS_DENIED`` -- both reach Python as ``PermissionError``. Every other ``OSError`` is
    raised on the first attempt: a cross-device rename, a full disk or a vanished directory does not
    become possible by being asked again, and spending the backoff window on one would delay a real
    error while looking like resilience.

    **Not gated to Windows**, deliberately. Gating would put the only code path that matters on the one
    platform no host in this project can execute, which is how untested platform code passes review and
    fails in the field -- the same argument :func:`_fsync_directory` records for leaving its Windows
    branch out. The symptom is not exclusively Windows' either: an index on a CIFS/SMB mount carries the
    server's sharing semantics to a POSIX client. What the ungated version costs on POSIX is bounded and
    paid only on failure -- a genuine ``EACCES`` from the directory's permissions is raised after five
    pointless attempts and 0.62 s of sleeping, unchanged in every other respect.

    The atomicity contract is untouched: this retries the *same* rename of the *same* temporary, which
    either happens or does not. A reader sees the old index or the new one at every point.

    Args:
        temporary: The sibling temporary holding the new bytes.
        index_file: Destination the temporary is renamed onto.

    Raises:
        OSError: If the rename fails for any reason other than a refusal, or is still refused after
            every attempt. The error raised is the last attempt's own, unwrapped -- the caller unlinks
            the temporary and records no digest, exactly as it did when there was no retry at all.
    """
    for attempt, delay in enumerate(_INDEX_RENAME_BACKOFF_SECONDS, start=1):
        try:
            os.replace(temporary, index_file)
        except PermissionError as error:
            logger.debug(
                "Attempt %d of %d to rename the new index onto %s was refused (%s); retrying in %.2f s.",
                attempt,
                len(_INDEX_RENAME_BACKOFF_SECONDS) + 1,
                index_file,
                error,
                delay,
            )
            time.sleep(delay)
        else:
            if attempt > 1:
                logger.debug("The new index was renamed onto %s on attempt %d.", index_file, attempt)
            return
    # The last attempt, outside the loop because its failure is the caller's rather than something to
    # sleep after. Kept as a bare `os.replace` so the error the caller sees is the one the filesystem
    # raised, with its own errno and message, and not this function's paraphrase of it.
    try:
        os.replace(temporary, index_file)
    except PermissionError:
        # Warned rather than left to the traceback because the errno alone names the wrong repair. A
        # bare `[WinError 5] Access is denied` reads as a permissions problem, and the fix is to close
        # whatever is reading the index. Only reached once the whole window has been spent, so it is
        # not a per-attempt log, and the update fails immediately after it.
        logger.warning(
            "The new index could not be renamed onto %s: the rename was refused on all %d attempts "
            "over %.2f s. On Windows this is what another process holding %s open looks like -- a "
            "reader is enough, and `gwmock find-signal` and any other consumer of the index hold it "
            "open -- so close those and run the batch again. Elsewhere it is more likely to be the "
            "permissions of the directory the index lives in. The index and its digest are unchanged: "
            "the temporary is removed, nothing was recorded, and the previous index is intact.",
            index_file,
            len(_INDEX_RENAME_BACKOFF_SECONDS) + 1,
            sum(_INDEX_RENAME_BACKOFF_SECONDS),
            index_file.name,
        )
        raise


def _atomically_write_index(index_file: Path, index: dict[str, Any]) -> _CommittedIndex:
    """Write the index so a reader sees either the old file or the new one, never a fragment.

    ``open(path, "w")`` truncates in place, so a crash or a full disk part-way through the dump
    leaves an unparsable file -- and the loader in :func:`update_signal_index` treats an
    unparsable index as "create a new one", which turns one failed write into the silent loss of
    every entry the index already held. Writing a sibling temporary and renaming makes the
    replacement atomic within the directory, so a failure leaves the previous index untouched.

    The temporary is created in the destination directory because ``os.replace`` is only atomic
    within a filesystem, and ``/tmp`` is routinely a different one.

    The rename goes through :func:`_replace_index_with_retry` rather than ``os.replace`` directly,
    because Windows refuses it while any process -- a reader included -- holds the destination open.
    That is a bounded wait on the same rename, not a second way of installing the file: the atomicity
    above is exactly as it was.

    Args:
        index_file: Destination path.
        index: The index mapping to serialise.

    Returns:
        The sha256 of the bytes committed, and whether the rename that installed them was made
        durable. The digest is returned rather than re-read afterwards: the whole defect this guards
        is that reading ``index_file`` can be served from a stale client cache, so digesting a re-read
        could record the digest of this client's *stale view* — and a later client with the same stale
        view would then match it and overwrite silently, which is the bug rather than the fix. The
        flush outcome travels with it so the caller can *report* a rename whose durability is
        unverifiable. It is not a gate on recording the digest: an earlier version of this function made
        it one, and that turned a rare loud failure into a routine silent one -- see the decision comment
        in :func:`update_signal_index`.

    Raises:
        OSError: If the file cannot be written or renamed.
        yaml.YAMLError: If the index cannot be serialised.
    """
    # `os.replace` carries the temporary's mode to the destination, so the temporary must be
    # created the way the destination should end up. `tempfile.mkstemp` is wrong here: it forces
    # 0600 and ignores the umask, which would quietly tighten a 0644 index and lock a second
    # account out of `find-signal` on the shared metadata directory this locking exists for.
    # Opening with an explicit 0o666 lets the kernel apply the umask and any default ACLs exactly
    # as a plain `open(..., "w")` would have -- no process-global umask read, which would race
    # with any other thread creating a file (gwmock runs a resource monitor thread).
    # Serialise first. Doing it after the temporary exists would leak both the file and its
    # descriptor when serialisation fails, because the cleanup below is scoped to the write.
    payload = yaml.safe_dump(index, default_flow_style=False, sort_keys=True).encode("utf-8")
    digest = hashlib.sha256(payload).hexdigest()
    existing_mode = _existing_index_mode(index_file)
    temporary = index_file.with_name(f"{index_file.name}.{uuid.uuid4().hex}.tmp")
    descriptor = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        # Adopt the raw descriptor immediately. Anything that raises between `os.open` and
        # `os.fdopen` -- the chmod below used to sit there -- leaves a descriptor that the
        # cleanup path unlinks the file for but never closes, and this runs once per batch.
        # Binary, so the bytes written are the bytes hashed. A text handle translates newlines
        # on Windows, and the recorded digest would then never match the file -- refusing every
        # update after the first on exactly the platform the lock already degrades for.
        handle = os.fdopen(descriptor, "wb")
    except BaseException:
        os.close(descriptor)
        temporary.unlink(missing_ok=True)
        raise
    try:
        if existing_mode is not None:
            # An index that already exists keeps whatever mode it was given, so a deliberately
            # group-writable index survives an update.
            #
            # `os.chmod` on the path, not `os.fchmod` on the descriptor: `fchmod` does not exist
            # on Windows, and this line runs on every update once an index exists -- it would
            # break the second write on exactly the platform the lock is written to degrade
            # gracefully for. The path is a uuid4 name we just created in a directory we hold,
            # so there is no meaningful window for it to be swapped.
            os.chmod(temporary, existing_mode)
        with handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        _replace_index_with_retry(temporary, index_file)
        # The rename itself has to reach the disk before the digest describing it does. `os.replace`
        # is atomic with respect to readers, which is what the comment above is about, but atomicity
        # is not durability: the directory entry can still be in the page cache when
        # `_record_digest` writes the sidecar. A crash in that window leaves the *old* index with the
        # *new* digest, and every later write then refuses as stale against a perfectly good file --
        # loud and recoverable by deleting the sidecar, never a silent blessing of wrong bytes, but
        # it needs an operator.
        flush = _fsync_directory(index_file.parent)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    return _CommittedIndex(digest, flush)


# What is currently known to be degraded, so the warning is not repeated per batch. Entries are
# `(scope, key)`: a device number for a filesystem that refuses the flush, a directory for one that
# cannot be opened. Both are cleared when a flush there succeeds, so an episode that ends and returns
# is reported again -- a permanent cache went silent after the first episode of an intermittent mount.
#
# The two scopes exist because the two faults have different extents and different repairs. An fsync
# the filesystem rejects is a property of the mount, so keying it per index warned once per metadata
# directory: a run over twenty of them emitted twenty copies of a multi-line warning and kept twenty
# entries for the life of the process. A directory that cannot be *opened* is a property of that
# directory's permissions, and keying it by device hid the second such directory on a filesystem
# entirely -- its own repair never shown. The directory scope keys on the *absolute* path rather than
# the spelling it was given: one relative path used from two working directories is two different
# directories, and suppressing the second one's warning is the failure direction that costs an operator
# a repair. Two spellings of one directory -- through a symlink, or a bind mount -- still warn twice,
# which is the harmless direction and not worth a `resolve()` that can fail on the directory being
# reported. Spelling was never a key for the filesystem scope, where it warned once for what were two
# different mounts.
#
# `st_dev` is the best filesystem identity `os.stat` offers, and it is not perfect: Linux allocates
# device numbers for NFS, tmpfs, FUSE and overlay from a pool and reuses them after unmount, so a
# still-degraded number inherited by a new mount suppresses that mount's first warning. The mount id
# that would distinguish them (`STATX_MNT_ID`) is not exposed through `os.stat`, and clearing on
# success already covers the case where the new mount works. Accepted, and recorded here rather than
# left for the next reader to rediscover.
#
# Not synchronised, and the reason is narrower than this comment used to claim. Callers hold the index's
# `flock` *when locking is available*: `_exclusive_index_lock` deliberately yields **unlocked** when
# `fcntl` is missing, and when `flock` fails with a locking-unsupported errno such as `ENOLCK` or
# `EOPNOTSUPP` -- on those filesystems two hosts reach this set with nothing serialising them. Within one
# process the writer is still a sequential batch loop and the resource-monitor thread never touches it.
#
# The check-then-add is therefore formally racy in more situations than "not at all", and it stays
# unsynchronised anyway: a 64-thread stress probe produced exactly one warning, and the worst case in
# every case is a duplicated or missing *warning*, never a correctness path. Stated properly because the
# false version of it -- "every production caller holds the lock" -- is what a future reader would rely
# on when deciding whether a lock is needed here.
_DEGRADED_TARGETS: set[tuple[str, object]] = set()


def _note_flush_outcome(directory: Path, flush: _DirectoryFlush, index_file: Path, sidecar_name: str) -> None:
    """Warn on entering a degraded episode, once per affected scope rather than once per batch.

    At ``WARNING`` deliberately. The CLI logs at ``INFO`` by default, so the ``logger.debug`` lines
    inside :func:`_fsync_directory` produce nothing an operator sees, and a degradation with no signal
    is indistinguishable from a guarantee. Once per *episode* per process: a scheduler invoking gwmock
    repeatedly against a degraded mount is told every time, which is the right way round for a condition
    an operator can act on.

    ``UNSUPPORTED`` says nothing. It is a permanent property of the platform rather than a fault, and a
    warning on every run about a gap nobody can close is how the ones that can be acted on get ignored.

    Args:
        directory: The directory whose flush was attempted.
        flush: What :func:`_fsync_directory` managed.
        index_file: The index whose rename could not be made durable.
        sidecar_name: File name of the sidecar recording its digest.
    """
    if flush is _DirectoryFlush.UNSUPPORTED:
        return
    try:
        device: object = directory.stat().st_dev
    except OSError:
        # Unidentifiable is its own key rather than a reason to skip: losing the device number must not
        # lose the warning.
        device = None
    if flush is _DirectoryFlush.FLUSHED:
        # Both scopes clear: whichever fault was recorded for this directory, a flush that succeeds here
        # ends its episode.
        _DEGRADED_TARGETS.discard(("filesystem", device))
        _DEGRADED_TARGETS.discard(("directory", os.path.abspath(directory)))
        return
    if flush is _DirectoryFlush.UNAVAILABLE:
        target = ("directory", os.path.abspath(directory))
        message = (
            "%s could not be opened to flush its entries, so the rename that installed this update is "
            "not known to have reached stable storage. The index and its digest are correct and "
            "complete, and the staleness guard is intact. No repair can be named from here -- the "
            "causes range from a directory removed under the run to a process out of file descriptors "
            "-- so the specific error is in the debug log. What is not covered until it is fixed: a "
            "crash before the directory entry reaches the disk can reboot to the previous index while "
            "%s describes this one, and every later write refuses as stale against a good file -- "
            "recovered from by stopping the writers and deleting that sidecar, which holds only the "
            "digest and the lock. Warned once per directory while the condition lasts, and again if it "
            "clears and returns."
        )
    elif flush is _DirectoryFlush.UNREADABLE:
        target = ("directory", os.path.abspath(directory))
        message = (
            "%s could not be opened to flush its entries, so the rename that installed this update is "
            "not known to have reached stable storage. The index and its digest are correct and "
            "complete, and the staleness guard is intact. This is a property of this directory rather "
            "than of the filesystem -- most often its permissions: flushing needs to open it for "
            "reading, which a write-only directory refuses. Repair it by making the directory readable "
            "by the account running gwmock; deleting the sidecar does not help, because the next write "
            "cannot flush it either. What is not covered until then: a crash before the directory entry "
            "reaches the disk can reboot to the previous index while %s describes this one, and every "
            "later write refuses as stale against a good file -- recovered from by stopping the writers "
            "and deleting that sidecar, which holds only the digest and the lock. Warned once per "
            "directory while the condition lasts, and again if it clears and returns."
        )
    else:
        target = ("filesystem", device)
        message = (
            "The filesystem holding %s refused to flush the directory, so the rename that installed "
            "this update is not known to have reached stable storage. The index and its digest are "
            "correct and complete, and the staleness guard is intact. Nothing on this mount repairs "
            "it -- a filesystem that rejects the call offers no way to make a rename durable -- so the "
            "choice is to accept the exposure or to put the metadata directory on a filesystem that "
            "supports the flush. What is not covered meanwhile: a crash before the directory entry "
            "reaches the disk can reboot to the previous index while %s describes this one, and every "
            "later write refuses as stale against a good file -- recovered from by stopping the writers "
            "and deleting that sidecar, which holds only the digest and the lock. On a network mount "
            "that window lasts until the client sends the rename, which is seconds rather than "
            "instants. Warned once per filesystem while the condition lasts, and again if it clears "
            "and returns."
        )
    if target in _DEGRADED_TARGETS:
        return
    _DEGRADED_TARGETS.add(target)
    logger.warning(message, index_file, sidecar_name)


class _DirectoryFlush(Enum):
    """Whether a rename was made durable, and if not, how that is reported.

    Not a gate on recording the digest -- the digest is recorded whatever this says. An earlier version
    of this branch made it one; see the decision comment in :func:`update_signal_index` for why that was
    reversed.
    """

    FLUSHED = "flushed"
    """The directory's entries reached stable storage: the digest describes a durable name."""

    UNSUPPORTED = "unsupported"
    """This platform offers no way to flush a directory here. Durability is unverifiable."""

    REFUSED = "refused"
    """The filesystem rejected the flush itself. Unverifiable, unexpected, and true of the whole mount."""

    UNREADABLE = "unreadable"
    """This directory refused to be opened for reading. Its own permissions, and repairable as such."""

    UNAVAILABLE = "unavailable"
    """This directory could not be opened for some other reason. No repair can be prescribed."""


def _fsync_directory(directory: Path) -> _DirectoryFlush:
    """Flush *directory*'s entries, so a rename inside it survives a crash.

    POSIX only, and deliberately not emulated elsewhere. Windows cannot open a directory with
    ``os.open``, and the equivalent there would be a ``FlushFileBuffers`` call through ``ctypes`` on a
    handle obtained with ``CreateFileW`` -- code no host in this project can execute. A reviewer
    proposed exactly that; it is left out, because untested platform code that looks like protection
    is worse than a documented gap. NTFS journals metadata, so the exposure there is smaller in any
    case.

    Reports its outcome rather than raising. The index is already committed by the time this runs, so
    raising would turn a landed update into an error. But the outcome cannot be *dropped* either: the
    caller records a digest next, and a digest recorded for a rename that never reached the disk is
    precisely the wedge this function exists to prevent. :func:`update_signal_index` decides what to
    do with each outcome; the three failures are kept distinct because they warrant different answers --
    an unreadable directory names a repair, an unsupported platform names none, and a refusing filesystem
    names a different one.

    Args:
        directory: Directory whose entries should be flushed.

    Returns:
        Which of the five outcomes occurred: flushed, unsupported by the platform, refused by the
        filesystem, a directory that refused to be opened, or one that could not be opened for another
        reason.
    """
    # No `pragma: no cover`. Every branch here is reached by
    # `tests/cli/test_index_directory_durability.py` -- this one by deleting the attribute, the two
    # failures by an unopenable directory and a refusing fsync. A pragma claiming an executed branch
    # cannot run is how a break in it still reports green, which this file has already paid for once.
    if not hasattr(os, "O_DIRECTORY"):
        return _DirectoryFlush.UNSUPPORTED
    try:
        descriptor = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    except PermissionError as error:
        logger.debug("Not permitted to open %s to flush its entries: %s", directory, error)
        return _DirectoryFlush.UNREADABLE
    except OSError as error:
        # Everything else the open can fail with -- `EMFILE`/`ENFILE` from an exhausted descriptor
        # table, `ENOENT` from a directory removed under the run, `EIO` from the device. Kept apart from
        # the permission case because that one's warning names a repair -- widen the mode -- which none
        # of these are fixed by, and a message that prescribes the wrong repair is worse than a generic
        # one. The specific errno reaches the debug log rather than the warning, which stays stable
        # enough to grep for.
        logger.debug("Could not open %s to flush its entries: %s", directory, error)
        return _DirectoryFlush.UNAVAILABLE
    try:
        os.fsync(descriptor)
    except OSError as error:
        logger.debug("Could not flush the entries of %s: %s", directory, error)
        return _DirectoryFlush.REFUSED
    finally:
        os.close(descriptor)
    return _DirectoryFlush.FLUSHED


def _existing_index_mode(index_file: Path) -> int | None:
    """Return the index's current permission bits, or ``None`` when it does not exist yet.

    Args:
        index_file: The index being replaced.

    Returns:
        Permission bits to preserve, or ``None`` to let the umask decide.
    """
    try:
        return stat.S_IMODE(index_file.stat().st_mode)
    except FileNotFoundError:
        return None
