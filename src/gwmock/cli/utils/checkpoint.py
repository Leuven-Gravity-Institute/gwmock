"""Checkpoint management for simulation recovery."""

from __future__ import annotations

import contextlib
import hashlib
import json
import logging
import shutil
from collections.abc import Iterable, Mapping
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import IO, Any
from urllib.parse import urlparse

from gwmock.data.serialize.decoder import Decoder
from gwmock.data.serialize.encoder import Encoder
from gwmock.data.time_series.spilled import SPILLED_TYPE, MissingSpilledTailError, SpilledTimeSeries

logger = logging.getLogger("gwmock")

#: The checkpoint file; its temporary and backup copies add ``.tmp`` and ``.bak``.
CHECKPOINT_FILE_NAME = "simulation.checkpoint.json"


def spilled_tail_files(simulator_tails: Mapping[str, Any]) -> set[Path]:
    """The files the spilled tails in *simulator_tails* read their samples from.

    Args:
        simulator_tails: Tails keyed by simulator name, as :meth:`CheckpointManager.save_checkpoint`
            takes them.

    Returns:
        Every file a spilled chunk of any simulator's spillover maps, resolved.
    """
    files: set[Path] = set()
    for tail in simulator_tails.values():
        for chunk in (tail or {}).get("spillover") or []:
            if isinstance(chunk, SpilledTimeSeries):
                files.add(chunk.spill_path.resolve())
    return files


def _recorded_tail_files(document: Any) -> set[Path]:
    """The files the spilled tails recorded anywhere in a checkpoint's undecoded JSON map."""
    files: set[Path] = set()
    if isinstance(document, dict):
        if document.get("__type__") == SPILLED_TYPE and isinstance(document.get("path"), str):
            files.add(Path(document["path"]).resolve())
        for value in document.values():
            files |= _recorded_tail_files(value)
    elif isinstance(document, list):
        for value in document:
            files |= _recorded_tail_files(value)
    return files


def run_fingerprint(
    config_hashes: Iterable[str | None],
    output_directory: Path,
    metadata_directory: Path,
    referenced_inputs: Iterable[Path | str] = (),
    resolved_settings: Iterable[str] = (),
) -> str:
    """Identify a run by everything that decides where its outputs go, not just its config file.

    The config file hash alone is not the run. Two invocations of the *same* file with different
    ``--output-dir`` produce identical hashes, so a checkpoint from the first is accepted by the
    second, which then skips the batches it records and writes nothing for them into the new
    directory -- measured at 2 frames where a clean run writes 3. That is the bug the fingerprint
    exists to stop, arriving through a different door.

    The output and metadata directories are resolved, so ``./out`` and an absolute path to the same
    place are one run rather than two, and a relative path is not mistaken for a different one when
    the working directory changes.

    Every batch's config hash goes in, not the first: a plan assembled from several metadata records
    can mix configurations, and taking one of them would let the rest through unchecked.

    **Two things it does not cover, both verified in review rather than assumed.** (Neither does it
    cover the code that wrote the run: the package versions are recorded and compared apart from it,
    by :func:`require_matching_versions`, so a refusal can name them.)

    *Cosmetic edits refuse a valid resume.* The hash is over config bytes, so adding a comment or
    reindenting changes it and a legitimate resume is turned away. Annoying, and the safe direction;
    ``--ignore-checkpoint`` is the way out.

    **The population file is covered by content, not just by name.** A config names its catalogue by
    path, so replacing that file's bytes left every part of this identity unchanged: the checkpoint was
    accepted and the batches it recorded were skipped, giving one run some batches from the old
    catalogue and the rest from the new one. Measured before fixing -- a 3-batch run interrupted after
    the first batch and resumed over a rewritten CSV kept mass 30 in batch 0 while batches 1 and 2
    carried 81 and 82, exit code 0. Hashing it costs 18 ms for a 45 MB million-row catalogue, against a
    run measured in minutes.

    **Remote inputs are not covered at all, and the marker is not coverage.** A URL contributes a fixed
    marker, which adds nothing the config hash did not already carry: hashing the bytes would mean
    downloading the catalogue a second time purely to identify the run, and hashing the loader's cache
    would refuse every legitimate resume, because the first run computes this before any cache exists.
    So a re-fetch that returns different bytes between an interrupt and a resume -- ``refresh: true``, a
    cleared cache, a mutable URL -- mixes catalogues exactly as a local swap used to, undetected.
    :func:`report_unverified_inputs` says so at the point it matters instead of leaving the
    docstring to carry it. Pinning the URL to an immutable revision, as the examples do, is the practical
    answer.

    *Only the population file is covered*, deliberately -- the input this was found through. Other paths
    a config can name (PSD files, waveform tables) remain invisible, and would need the same treatment
    if one of them ever bites.

    Args:
        config_hashes: Per-batch ``config_sha256`` values, in plan order. ``None`` entries are kept
            as a literal marker rather than dropped, so a plan with an unhashed batch does not
            fingerprint the same as one without that batch.
        output_directory: Where this run writes its data.
        metadata_directory: Where this run writes its metadata and index.
        referenced_inputs: Files whose *content* is part of this run's identity. Duplicates and order
            are normalised away: every batch carries the population config, so a three-batch plan
            presents the same path three times, and adding a batch must not change the input part of
            the identity. A path that cannot be read contributes a marker naming it, which still
            differs from the same path read successfully -- so a run that could not hash its input is
            never mistaken for one that did.
        resolved_settings: Settings as the run resolved them, in plan order, for those whose value a
            configuration can leave to a default that lives outside it. The config hash covers what
            the file says, not what an omitted key meant: the projection effects default to every
            effect on, which is not what an older gwmock projected with, so a checkpoint written under
            one default must not be resumed under another with the same file. Empty adds nothing, which keeps
            the identity of a run without such settings what it was.

    Returns:
        A hex digest identifying the run.
    """
    parts = [hash_value if hash_value is not None else "<none>" for hash_value in config_hashes]
    parts.append(str(Path(output_directory).resolve()))
    parts.append(str(Path(metadata_directory).resolve()))
    # Sorted and de-duplicated, so the identity depends on which inputs a run reads and not on how many
    # batches happen to name them.
    for reference in sorted({str(reference) for reference in referenced_inputs}):
        parts.append(f"{reference}={_input_digest(reference)}")
    parts.extend(f"setting:{setting}" for setting in resolved_settings)
    return hashlib.sha256("\x00".join(parts).encode("utf-8")).hexdigest()


# Schemes the population loader fetches rather than opens. Mirrors `gwmock_pop`'s own predicate
# (`loaders._fetch.is_population_url`) rather than testing for "://", which disagreed with it in both
# directions: a relative path under a directory named `data:` is local to the loader and was remote
# here, so its content went unhashed. Duplicated rather than imported because that helper is private;
# `test_run_identity_covers_the_population_file.py` compares the two whenever it can be imported, so
# drift is caught rather than assumed away.
_REMOTE_SCHEMES = frozenset({"http", "https", "s3", "zenodo"})


def _is_remote(reference: str) -> bool:
    """Whether the population loader would fetch *reference* instead of opening it."""
    return urlparse(reference).scheme.lower() in _REMOTE_SCHEMES


def _input_digest(reference: str) -> str:
    """Digest the content behind *reference*, or say why not.

    ``~`` is expanded, because the loader expands it before reading. Without that, a config naming
    ``~/population.csv`` failed to open here and recorded the same "could not hash" marker whatever the
    file held -- so the guard silently did nothing for exactly the paths people write by hand. Found in
    review, and the reason this function does not simply take a ``Path``.

    **For a CSV**, line endings are normalised and trailing blank lines dropped before hashing. The run
    consumes the *parsed* catalogue, so a regenerated file differing only in CRLF/LF or a trailing newline
    yields an identical population -- and refusing that resume costs a long run for no reason. Population
    files are machine-generated, so same-content regeneration is a normal workflow rather than a rare
    edit. This is not full parsing: a reordered or reformatted CSV still refuses, the safe direction.

    **For anything else** -- ``.hdf5``, ``.h5`` -- the bytes are hashed exactly as they are. In a binary
    catalogue ``\r`` and ``\n`` are values, and normalising them made two different populations hash
    alike, which is the failure this guard exists to prevent.

    A remote reference is a marker rather than a fetch: identifying the run is not worth downloading the
    catalogue twice. **This means remote populations get no content coverage at all** -- the marker adds
    nothing the config hash did not already carry, and a re-fetch that returns different bytes between an
    interrupt and a resume is undetected. :func:`report_unverified_inputs`, called from the resume path, says so at
    ``INFO`` -- it cannot tell a pinned URL from a mutable one, so it informs rather than warns.

    An unreadable reference is a marker too, not an exception. This runs before the plan executes, so a
    population staged later or a path typo has to reach its own error rather than a traceback from the
    identity check -- and the marker still differs from a successful digest, so "could not hash" is never
    confused with "hashed".
    """
    if _is_remote(reference):
        return "<remote>"
    path = Path(reference)
    try:
        # Inside the try, and catching `RuntimeError`: `expanduser` raises that -- not `OSError` -- when
        # the home directory cannot be resolved at all (no `HOME`, no passwd entry), which a container or
        # a stripped service account can produce. Outside, it escaped and took the run down instead of
        # degrading to a marker, which is the opposite of what every other failure here does.
        path = path.expanduser()
        with path.open("rb") as handle:
            # Text normalisation on a binary catalogue is not harmless, it is a false negative: an HDF5
            # dataset holding int8 13 (`\r`) and one holding 10 (`\n`) normalise to the same bytes, so two
            # different populations hash identically and the resume they should refuse goes through. Found
            # in review. Only what the loader parses as text is normalised; everything else is hashed raw.
            if _is_text_catalogue(path):
                return _digest_normalised(handle)
            return _digest_raw(handle)
    except (OSError, RuntimeError) as error:
        logger.debug("Could not hash the run input %s: %s", path, error)
        return "<unhashed>"


# Suffixes the population loader parses as text. Mirrors `gwmock_pop`'s
# `loaders.file_loader.infer_population_file_format`, which maps `.csv` to "csv" and `.hdf5`/`.h5` to
# "hdf5". Duplicated rather than imported because it is private, and compared against it in the tests
# whenever it can be imported -- the same arrangement as the URL predicate, for the same reason.
_TEXT_CATALOGUE_SUFFIXES = frozenset({".csv"})


def _is_text_catalogue(path: Path) -> bool:
    """Whether the loader would parse *path* as text, and line endings therefore carry no content."""
    return path.suffix.lower() in _TEXT_CATALOGUE_SUFFIXES


def _digest_raw(handle: IO[bytes]) -> str:
    """sha256 of *handle*'s bytes exactly as they are.

    For a binary catalogue, where every byte is content and `\r`/`\n` are values rather than line
    endings.

    Args:
        handle: An open binary handle positioned at the start.

    Returns:
        The hex digest of the bytes.
    """
    digest = hashlib.sha256()
    for chunk in iter(lambda: handle.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()


def _digest_normalised(handle: IO[bytes]) -> str:
    """sha256 of *handle*'s bytes with line endings unified and trailing newlines dropped.

    Chunked because a catalogue can be hundreds of megabytes; measured at ~2.5 GB/s, which is 18 ms for a
    45 MB million-row file.

    Two normalisations, both aimed at the same false refusal: a machine regenerating a catalogue with
    identical rows must not turn a resume away. ``\r\n`` becomes ``\n``, and any run of trailing newlines
    -- or a trailing ``\r`` -- is dropped, so "no final newline", "one", and "three blank lines" agree.
    An *interior* lone ``\r`` is content and stays: inside a quoted field it is data, and collapsing it
    would let two different catalogues hash alike.
    Nothing else is touched -- a reordered or reformatted catalogue is still a different input, which is
    the safe direction and has its own test. And nothing at all is touched for a binary catalogue: this
    runs only for the suffixes the loader parses as text, because in an HDF5 dataset `\r` and `\n` are
    values.

    Two ways this was wrong before review caught them: the previous version's carry-byte loop never
    terminated on a file ending in a lone ``\r`` (the byte was re-prepended to an empty read forever,
    hanging the run), and the docstring claimed trailing blank lines were dropped while nothing dropped
    them.

    Args:
        handle: An open binary handle positioned at the start.

    Returns:
        The hex digest of the normalised bytes.
    """
    digest = hashlib.sha256()
    # Held back rather than hashed: a trailing newline run must vanish, but one in the middle must not,
    # and only the next read can tell them apart.
    pending = b""
    # A `\r` at a chunk boundary may be the first half of a `\r\n`. Kept out of the digest until the next
    # read resolves it -- and dropped at end of file, where it is a line terminator like any other.
    split_carriage_return = b""
    while True:
        block = handle.read(1 << 20)
        if not block:
            break
        chunk = (split_carriage_return + block).replace(b"\r\n", b"\n")
        if chunk.endswith(b"\r"):
            chunk, split_carriage_return = chunk[:-1], b"\r"
        else:
            split_carriage_return = b""
        # Interior lone `\r` is left alone, deliberately: inside a quoted CSV field it is content, and
        # rewriting it would make two different catalogues hash the same -- the false-negative direction,
        # which is the one that matters. An earlier version of this rewrote every `\r` despite the round-2
        # note saying it must not, and a reviewer caught the contradiction. The cost is that a
        # classic-Mac-terminated file no longer matches its LF twin: a false refusal, the safe direction.
        chunk = pending + chunk
        without_trailing_newlines = chunk.rstrip(b"\n")
        pending = chunk[len(without_trailing_newlines) :]
        digest.update(without_trailing_newlines)
    return digest.hexdigest()


def report_unverified_inputs(referenced_inputs: Iterable[Path | str], resuming: bool) -> None:
    """Say, on a resume, which populations this run's identity could not verify -- at two levels.

    The guard's value is that a resume across two catalogues stops. Where the digest is a marker it
    cannot: the fingerprints match whatever the bytes were. A gap an operator cannot see is
    indistinguishable from a guarantee, so it is stated -- but the two kinds of gap deserve different
    volumes, which a reviewer had to point out.

    *A local file that could not be read* warns. It is specific, actionable, and unexpected: stage the
    file, or fix its permissions, and the check works.

    *A remote population* is logged at ``INFO``, which the CLI shows by default. This cannot distinguish a
    commit-pinned URL -- the practical answer, and what the examples use -- from a mutable one, so at
    ``WARNING`` it would fire on every remote resume including the ones where mixing cannot occur, and
    following its own advice would not silence it. That is exactly how the message that matters gets
    ignored, which this module already refuses to do elsewhere.

    Only on a resume: a first run has nothing to be inconsistent with.

    Args:
        referenced_inputs: The population sources this run's identity was built from.
        resuming: Whether a checkpoint is being resumed from.
    """
    if not resuming:
        return
    remote = sorted({str(reference) for reference in referenced_inputs if _is_remote(str(reference))})
    unreadable = sorted(
        {
            str(reference)
            for reference in referenced_inputs
            if not _is_remote(str(reference)) and _is_marker(_input_digest(str(reference)))
        }
    )
    if unreadable:
        logger.warning(
            "This resume could not read the population it is continuing from: %s. Its content is "
            "therefore not part of the run's identity, so if those bytes changed since the interrupted "
            "run, this resume mixes two catalogues and nothing here will refuse it. Stage the file, or fix "
            "its permissions, to get the check.",
            ", ".join(unreadable),
        )
    if remote:
        logger.info(
            "The population this run continues from is remote (%s), so its content is not part of the "
            "run's identity -- identifying a run does not fetch the catalogue again. If that URL can serve "
            "different bytes than the interrupted run received, this resume mixes two catalogues without "
            "refusing. Pinning it to an immutable revision, as the examples do, removes the risk; this "
            "message cannot tell a pinned URL from a mutable one, so it is said once per resume either way.",
            ", ".join(remote),
        )


def _is_marker(digest: str) -> bool:
    """Whether :func:`_input_digest` gave up rather than hashing.

    Markers are bracketed and a sha256 hex digest never is, so this cannot mistake one for the other --
    which is also why the marker's exact spelling is not part of any contract.
    """
    return digest.startswith("<")


class ForeignCheckpointError(RuntimeError):
    """A checkpoint in this directory was not shown to be the one this configuration wrote.

    Either it names a different configuration, or it predates the field that names one at all.
    """


def require_matching_config(saved_sha256: str | None, plan_sha256: str | None, checkpoint_file: Path) -> None:
    """Refuse to resume from a checkpoint this configuration cannot be shown to have written.

    **Why this refuses instead of quietly starting fresh.** Silently ignoring the checkpoint would
    fix the data loss and hide its cause: the user would be left with a stale checkpoint in the
    directory, no idea it was there, and a full re-run they did not ask for. Refusing says which two
    things collided and lets them choose. It is also the safer default -- deleting someone's
    checkpoint on their behalf is not recoverable, and stopping is.

    **What went wrong without it,** measured: two configs run from one working directory, the first
    interrupted after two batches. The second loaded the first's checkpoint, skipped those batches as
    already complete, and wrote one frame where a clean run writes three. Exit code 0, no warning.
    `_batch_outputs_present` does not catch it because it looks up
    ``{simulator_name}-{batch_index}.metadata.json`` -- a name with nothing config-specific in it --
    and then verifies the outputs *that file* records, so the first run's metadata satisfies the
    check on the second run's behalf.

    A checkpoint written before this field existed has ``None`` and is refused too. It was once
    accepted with a warning, because refusing would have broken a legitimate resume for anyone who
    upgraded mid-run -- a certain cost against an uncertain one while that population still existed.
    It has since aged out -- releases have shipped past the one that added the field, and a mid-run
    upgrade spans a single interrupted run, not several releases. Accepting left every
    pre-fingerprint checkpoint exactly as exposed as before, and interrupted runs are precisely the
    population that resumes, so refusing closes the last way the silent-skip bug stays reachable.
    A warning did not: it is emitted where the data loss is invisible and the run continues anyway.

    ``--ignore-checkpoint`` exists because refusing is otherwise a dead end for anything that cannot
    answer a prompt.

    Args:
        saved_sha256: ``config_sha256`` from the checkpoint, or ``None`` if it predates the field.
        plan_sha256: Hash of the configuration about to run, or ``None`` if unavailable.
        checkpoint_file: Path named in the error, so the message says what to delete or move.

    Raises:
        ForeignCheckpointError: If the checkpoint carries no fingerprint, or if both hashes are known
            and they differ.
    """
    if saved_sha256 is None:
        raise ForeignCheckpointError(
            f"The checkpoint at {checkpoint_file} predates configuration fingerprinting, so there is "
            f"nothing recording which configuration wrote it. Resuming from it would skip the batches "
            f"it records as complete and never produce their outputs if a different configuration "
            f"wrote them. Delete or move the checkpoint, or pass --ignore-checkpoint, to start this "
            f"configuration fresh."
        )
    if plan_sha256 is None or saved_sha256 == plan_sha256:
        return
    raise ForeignCheckpointError(
        f"The checkpoint at {checkpoint_file} was written by a different configuration "
        f"(checkpoint {saved_sha256[:12]}, this run {plan_sha256[:12]}). Resuming from it would "
        f"skip the batches it records as complete and never produce their outputs. Delete or move "
        f"the checkpoint to start this configuration fresh, or run it from its own directory."
    )


#: The packages whose versions decide what a run writes. A checkpoint records them, and a resume under
#: different ones is refused: the batches it records as complete were written by one version and the
#: rest would be written by another, which can draw different samples from the same seed.
RUN_PACKAGES = ("gwmock", "gwmock-noise", "gwmock-signal", "gwmock-pop")


def package_versions() -> dict[str, str | None]:
    """Return the installed version of each package in :data:`RUN_PACKAGES`, ``None`` where absent."""

    versions: dict[str, str | None] = {}
    for package in RUN_PACKAGES:
        try:
            versions[package] = version(package)
        except PackageNotFoundError:
            versions[package] = None
    return versions


# Under another name for ``CheckpointManager.save_checkpoint``, whose ``package_versions`` argument
# shadows the function.
_installed_versions = package_versions


def require_matching_versions(
    saved_versions: Mapping[str, str | None] | None,
    current_versions: Mapping[str, str | None],
    checkpoint_file: Path | str,
) -> None:
    """Refuse a resume whose checkpoint was written under different package versions.

    The run fingerprint says which configuration a checkpoint belongs to, not which code wrote it. A
    run interrupted on one release and resumed on another keeps the batches the first wrote and
    generates the rest with the second, so when the two draw differently from the same seed -- one
    release sizing noise chunks, or placing the draws between gapped segments, differently from the
    other -- the run holds two streams with nothing to show where one ends. The resume replays the
    saved chunk count under the running version's rules, so it cannot reproduce the first version's
    state either.

    A checkpoint that records no versions was written by a gwmock that did not record them, which is
    a different version from this one, and is refused for the same reason.

    Args:
        saved_versions: The ``package_versions`` the checkpoint recorded, or ``None``.
        current_versions: The versions installed now, as :func:`package_versions` returns them.
        checkpoint_file: Path named in the error.

    Raises:
        ForeignCheckpointError: If the checkpoint records no versions, or any of them differ.
    """
    remedy = (
        "Resume with the versions that wrote it, start the run fresh with --ignore-checkpoint (or in a "
        "new directory), or pass --allow-version-change to resume anyway if you know the change does "
        "not alter what the run writes."
    )
    if not saved_versions:
        raise ForeignCheckpointError(
            f"The checkpoint at {checkpoint_file} records no package versions, so it was written by a "
            f"gwmock older than this one ({_describe_versions(current_versions)}). Resuming would keep "
            f"the batches that version wrote and write the rest with this one. {remedy}"
        )
    differing = {
        package: (saved_versions.get(package), current_versions.get(package))
        for package in RUN_PACKAGES
        if saved_versions.get(package) != current_versions.get(package)
    }
    if not differing:
        return
    changes = ", ".join(f"{package} {old} -> {new}" for package, (old, new) in differing.items())
    raise ForeignCheckpointError(
        f"The checkpoint at {checkpoint_file} was written under different package versions ({changes}). "
        f"Resuming would keep the batches the old versions wrote and write the rest with the new ones. "
        f"{remedy}"
    )


def _describe_versions(versions: Mapping[str, str | None]) -> str:
    return ", ".join(f"{package} {versions.get(package)}" for package in RUN_PACKAGES)


def spillover_applies(
    saved_simulator_name: str | None,
    saved_batch_index: int | None,
    simulator_name: str | None,
    batch_index: int | None,
) -> bool:
    """Whether spillover saved by one batch may be given to another.

    Its one caller is :func:`resume_tail`, which both the checkpoint getter and ``execute_plan``
    go through -- ``execute_plan`` cannot simply call the getter, because each load decodes the whole
    file, spillover included, and it has the tails in hand already. Kept as its own function because
    the rule is worth stating and testing on its own.

    Both conditions guard against a *wrongly accepted* tail, which is worse than a rejected one: it
    is real strain of the right shape placed at the wrong time, in the wrong simulator's segment,
    and nothing downstream would flag it.

    ``None`` for either caller-supplied value skips that check, for callers that have already
    established it.

    **Not checked, and it cannot be from here:** whether the checkpoint belongs to *this plan* at
    all. Nothing in a checkpoint identifies the config that produced it, so reusing a checkpoint
    directory across two different runs with the same simulator name and batch numbering will pass
    both tests below. That predates spillover -- ``last_simulator_state`` was never scoped either --
    but spillover makes the consequence bigger. Tracked as
    ``gwmock/checkpoint-has-no-plan-identity``.

    Args:
        saved_simulator_name: ``last_simulator_name`` from the checkpoint.
        saved_batch_index: ``last_completed_batch_index`` from the checkpoint.
        simulator_name: The simulator about to run, or ``None`` to skip the check.
        batch_index: The batch about to run, or ``None`` to skip the check.

    Returns:
        ``True`` if the saved spillover belongs to this simulator and batch.
    """
    if simulator_name is not None and saved_simulator_name != simulator_name:
        return False
    # Spillover belongs to the batch immediately after the one that produced it. A plan whose batch
    # indices are not contiguous therefore rejects spillover it could have used -- which loses a
    # tail rather than misplacing one, the safe direction, and no such plan exists today.
    return not (batch_index is not None and saved_batch_index != batch_index - 1)


def _tails_from_checkpoint(checkpoint: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Read the per-simulator tails out of a checkpoint, whichever layout wrote it.

    A checkpoint written before ``simulator_tails`` existed carries one tail, spread across
    ``last_simulator_name``/``last_completed_batch_index``/``last_simulator_state``/
    ``last_simulator_spillover``; it becomes a single entry here, so an upgrade mid-run resumes
    instead of losing the state it had. Entries that are not name-to-mapping are dropped rather than
    trusted: a hand-edited or truncated checkpoint must not hand a simulator something shaped wrong.

    Args:
        checkpoint: A decoded checkpoint dict.

    Returns:
        Tails keyed by simulator name, empty if the checkpoint records none.
    """
    raw = checkpoint.get("simulator_tails")
    if isinstance(raw, dict):
        return {name: tail for name, tail in raw.items() if isinstance(name, str) and isinstance(tail, dict)}
    simulator_name = checkpoint.get("last_simulator_name")
    if not isinstance(simulator_name, str):
        return {}
    return {
        simulator_name: {
            "batch_index": checkpoint.get("last_completed_batch_index"),
            "state": checkpoint.get("last_simulator_state"),
            "spillover": checkpoint.get("last_simulator_spillover"),
        }
    }


def resume_tail(
    simulator_tails: Mapping[str, Any],
    simulator_name: str | None,
    batch_index: int | None = None,
) -> tuple[dict[str, Any] | None, Any]:
    """Return the state and spillover a given batch may resume from.

    The lookup is by simulator name, which is what keeps one simulator's tail out of another's
    segment: the state carries the RNG stream, and the spillover is real strain of the right shape,
    so either of them arriving in the wrong simulator's data is a corruption nothing downstream
    would flag.

    **Both halves are gated on adjacency, not just the spillover.** A tail describes the simulator as
    it stood after one particular batch, so it belongs to the batch immediately after that one and to
    no other. Returning the state for a non-adjacent batch while withholding the spillover would hand
    back half of a resume point: the RNG stream continued, the signal tail that goes with it dropped.

    Args:
        simulator_tails: Tails keyed by simulator name, as :meth:`CheckpointManager.load_checkpoint`
            returns them.
        simulator_name: The simulator about to run, or ``None`` for callers that have no name to
            match -- which finds nothing, since every tail is keyed by one.
        batch_index: The batch about to run, or ``None`` to skip the adjacency check, for callers
            asking what a simulator last left behind rather than what a given batch may resume from.

    Returns:
        ``(state, spillover)``, either of which is ``None`` when this batch may not have it.
    """
    tail = simulator_tails.get(simulator_name) if simulator_name is not None else None
    if not isinstance(tail, dict):
        return None, None
    state = tail.get("state")
    state = state if isinstance(state, dict) else None
    # The name half of the predicate is already satisfied by the lookup above -- it is passed on both
    # sides deliberately, so the adjacency rule lives in `spillover_applies` alone and cannot drift
    # from a second copy here.
    if not spillover_applies(simulator_name, tail.get("batch_index"), simulator_name, batch_index):
        return None, None
    return state, tail.get("spillover")


class CheckpointManager:
    """Manages checkpoint files for simulation recovery.

    A checkpoint is created after each successfully completed batch,
    allowing resumption from that point if the simulation is interrupted.

    Checkpoint file format:
    {
        "completed_batch_indices": [0, 1, 2, ...],
        "last_simulator_name": "signal",
        "last_completed_batch_index": 2,
        "simulator_tails": {           # one entry per simulator that has completed a batch
            "signal": {
                "batch_index": 2,
                "state": {...},
                "spillover": ...       # chunks continuing into the next segment, or null
            }
        },
        "config_sha256": "...",  # which configuration produced this run; a resume refuses a null
        "package_versions": {...}  # which releases wrote it; a resume under others is refused
    }

    **One tail per simulator, not one per checkpoint.** A plan can execute several simulators, and a
    single ``last_simulator_state``/``last_simulator_spillover`` pair holds whichever of them
    finished last: the earlier simulator's state, and the tail of any signal crossing its final
    segment boundary, were overwritten and gone. Scoping the hand-over stops that tail reaching the
    *wrong* simulator, but nothing can recover a tail the file never kept. Those two keys are
    therefore no longer written; :meth:`load_checkpoint` rebuilds them from the tail of
    ``last_simulator_name`` so callers asking for "the last one" keep working, and reads them back
    as a single tail when a checkpoint written by an older gwmock has no ``simulator_tails``.

    The checkpoint is written atomically:
    1. Write to .tmp file
    2. Backup existing checkpoint to .bak
    3. Rename .tmp to checkpoint file
    This ensures we never have a corrupted checkpoint.
    """

    def __init__(self, checkpoint_directory: Path):
        """Initialize checkpoint manager.

        Args:
            checkpoint_directory: Directory to store checkpoint files
        """
        self.checkpoint_directory = Path(checkpoint_directory)
        self.checkpoint_directory.mkdir(parents=True, exist_ok=True)
        self.checkpoint_file = self.checkpoint_directory / CHECKPOINT_FILE_NAME
        self.checkpoint_tmp = self.checkpoint_directory / f"{CHECKPOINT_FILE_NAME}.tmp"
        self.checkpoint_backup = self.checkpoint_directory / f"{CHECKPOINT_FILE_NAME}.bak"

    def load_checkpoint(self) -> dict[str, Any] | None:
        """Load checkpoint from file if it exists.

        Returns:
            Checkpoint dict with keys:
            - completed_batch_indices: List of completed batch indices
            - last_simulator_name: Name of last simulator
            - last_completed_batch_index: Index of last completed batch
            - simulator_tails: ``{simulator_name: {batch_index, state, spillover}}``, one entry per
              simulator that completed a batch, normalised so a caller never has to know which
              layout wrote the file
            - last_simulator_state, last_simulator_spillover: the tail of ``last_simulator_name``,
              rebuilt from ``simulator_tails`` for callers that want only the last one
            None if no checkpoint exists or checkpoint is corrupted
        """
        # Try to restore from backup if checkpoint doesn't exist but backup does
        if not self.checkpoint_file.exists() and self.checkpoint_backup.exists():
            logger.warning("Checkpoint file missing but backup exists. Restoring from backup...")
            try:
                self.checkpoint_backup.rename(self.checkpoint_file)
                logger.info("Checkpoint restored from backup")
            except OSError as e:
                logger.error("Failed to restore checkpoint from backup: %s", e)
                return None

        if not self.checkpoint_file.exists():
            logger.debug("No checkpoint file found")
            return None

        try:
            with self.checkpoint_file.open("r") as f:
                checkpoint = json.load(f, cls=Decoder)
            # Normalised once, here, so no caller has to know whether the file it read holds one
            # tail per simulator or the single pre-``simulator_tails`` one.
            tails = _tails_from_checkpoint(checkpoint)
            checkpoint["simulator_tails"] = tails
            last_tail = tails.get(checkpoint.get("last_simulator_name"))
            checkpoint["last_simulator_state"] = last_tail.get("state") if last_tail else None
            checkpoint["last_simulator_spillover"] = last_tail.get("spillover") if last_tail else None
            logger.debug(
                "Loaded checkpoint: last_batch=%s, completed=%d batches",
                checkpoint.get("last_completed_batch_index"),
                len(checkpoint.get("completed_batch_indices", [])),
            )
            return checkpoint
        except MissingSpilledTailError:
            # Not a damaged checkpoint: a sound one whose tail was removed. Starting fresh would discard
            # the run's progress, and resuming would drop the signal; both are the user's call.
            raise
        except (OSError, json.JSONDecodeError) as e:
            logger.error("Failed to load checkpoint: %s", e)
            return None

    def save_checkpoint(
        self,
        completed_batch_indices: list[int],
        last_simulator_name: str,
        last_completed_batch_index: int,
        last_simulator_state: dict[str, Any],
        last_simulator_spillover: Any = None,
        config_sha256: str | None = None,
        simulator_tails: Mapping[str, Any] | None = None,
        package_versions: Mapping[str, str | None] | None = None,
    ) -> None:
        """Save checkpoint after completing a batch.

        Args:
            completed_batch_indices: List of all completed batch indices so far
            last_simulator_name: Name of the simulator that completed the batch
            last_completed_batch_index: Index of the batch that just completed
            last_simulator_state: State dict of the simulator after completion
            last_simulator_spillover: Chunks that extend past the completed segment and belong to
                the next one -- the tail of any signal crossing the boundary.

                Carried **beside** the state rather than in it, deliberately. ``state`` is also
                serialized into every batch metadata record, and those are provenance documents
                meant to stay small and readable; spillover is samples -- a tail held in memory is
                written out in full, and only a tail spilled to disk is recorded by its file. Putting
                it in ``state`` would bloat every metadata record and, since those are written with
                plain ``json``, fail outright on a ``TimeSeriesList``.

                Without this a resumed run starts with no spillover, so the tail is never placed and
                the segment after the resume point silently loses that content: a measured peak of
                8.6e-22 became 0.0, with the merger simply absent.

            config_sha256: Hash of the configuration that produced this run, so a resume can tell
                whether the checkpoint belongs to it. Without this a second config run from the same
                working directory resumes from the first's checkpoint and *skips its batches*:
                measured at 1 frame written where a clean run writes 3, exit code 0, no warning.

            simulator_tails: Tails already recorded for the *other* simulators of this run, carried
                forward so completing a batch of one simulator does not erase another's. The entry
                for ``last_simulator_name`` is rebuilt from the four arguments above, so a caller may
                pass the whole mapping it accumulates rather than having to exclude the current one.

                Without this the file holds one tail: a plan running simulator A then B keeps only
                B's, so A's state and the tail of any signal crossing A's last boundary are gone --
                and unlike a *misapplied* tail, which scoping refuses, nothing can recover one that
                was never written.

            package_versions: The versions of the packages that wrote the run, so a resume under
                other versions can be refused (:func:`require_matching_versions`). Defaults to the
                versions installed now, which are the ones writing this checkpoint.

        Raises:
            OSError: If checkpoint cannot be written
        """
        # Entries that are not name-to-mapping are dropped rather than written back out.
        tails = {
            name: tail
            for name, tail in (simulator_tails or {}).items()
            if isinstance(name, str) and isinstance(tail, dict)
        }
        tails[last_simulator_name] = {
            "batch_index": last_completed_batch_index,
            "state": last_simulator_state,
            "spillover": last_simulator_spillover,
        }
        # `last_simulator_state`/`last_simulator_spillover` are not written beside this: they are the
        # entry for `last_simulator_name`, and duplicating them would write any in-memory spillover's
        # samples twice per batch. `load_checkpoint` rebuilds them for callers that want them.
        checkpoint = {
            "completed_batch_indices": completed_batch_indices,
            "last_simulator_name": last_simulator_name,
            "last_completed_batch_index": last_completed_batch_index,
            "simulator_tails": tails,
            "config_sha256": config_sha256,
            "package_versions": dict(package_versions if package_versions is not None else _installed_versions()),
        }
        self._write(checkpoint)
        logger.debug(
            "Checkpoint saved: batch_index=%d, completed=%d batches",
            last_completed_batch_index,
            len(completed_batch_indices),
        )

    def mark_started(
        self, config_sha256: str, package_versions: Mapping[str, str | None], files: Iterable[Path]
    ) -> None:
        """Save a checkpoint with no completed batch, before the first one of a run is written.

        It names the files the run is about to write, none of which existed. Found again, they were left by that
        interrupted run, so running it again may replace them, and no others.

        Args:
            config_sha256: Fingerprint of the run, as in :meth:`save_checkpoint`.
            package_versions: The versions of the packages running it.
            files: The first batch's output files.

        Raises:
            OSError: If the checkpoint cannot be written.
        """
        self._write(
            {
                "completed_batch_indices": [],
                "first_files": sorted(str(file.absolute()) for file in files),
                "simulator_tails": {},
                "config_sha256": config_sha256,
                "package_versions": dict(package_versions),
            }
        )

    def _write(self, checkpoint: Mapping[str, Any]) -> None:
        """Replace the checkpoint file with *checkpoint*, keeping the one before as a backup."""
        # Write to temp file first (atomic write pattern)
        try:
            with self.checkpoint_tmp.open("w") as f:
                json.dump(checkpoint, f, indent=2, cls=Encoder)

            # Backup existing checkpoint if it exists
            if self.checkpoint_file.exists():
                try:
                    # Remove old backup if it exists (to avoid rename conflicts)
                    if self.checkpoint_backup.exists():
                        self.checkpoint_backup.unlink()
                    self.checkpoint_file.rename(self.checkpoint_backup)
                except OSError as e:
                    logger.warning("Failed to backup previous checkpoint: %s", e)

            # Move temp to final checkpoint
            self.checkpoint_tmp.rename(self.checkpoint_file)
        except OSError as e:
            logger.error("Failed to save checkpoint: %s", e)
            # Clean up temp file if it exists
            if self.checkpoint_tmp.exists():
                with contextlib.suppress(OSError):
                    self.checkpoint_tmp.unlink()
            raise

    @property
    def tail_directory(self) -> Path:
        """Where the run spills signal tails: beside the checkpoint that references them."""
        return self.checkpoint_directory / "tails"

    def recorded_tail_files(self) -> set[Path] | None:
        """The spilled-tail files the checkpoint, its backup and any half-written checkpoint reference.

        Read from the files on disk, as plain JSON: a checkpoint is decoded only to resume from it, and
        decoding maps every tail. Whatever is on disk is what a resume -- from the checkpoint, or from
        the backup a damaged checkpoint is restored from -- can need, however this process came to
        start, and whether or not it read the checkpoint.

        Returns:
            The files, resolved; ``None`` if one of those checkpoint files exists but cannot be read,
            in which case no tail can be shown to be unneeded.
        """
        files: set[Path] = set()
        for path in (self.checkpoint_file, self.checkpoint_backup, self.checkpoint_tmp):
            if not path.exists():
                continue
            try:
                with path.open("r") as handle:
                    files |= _recorded_tail_files(json.load(handle))
            except (OSError, json.JSONDecodeError) as error:
                logger.warning("Keeping every spilled signal tail: %s could not be read (%s).", path, error)
                return None
        return files

    def remove_unreferenced_tails(self, in_use: Iterable[Path] = ()) -> None:
        """Delete every spilled-tail file in :attr:`tail_directory` that nothing can need any more.

        A file is kept while the checkpoint or its backup on disk references it (see
        :meth:`recorded_tail_files`) or the caller names it in *in_use* -- the tails a simulator holds
        right now, in case the checkpoint that should reference them failed to be written. Everything
        else is a tail consumed by the run, or written by a batch attempt that failed and was retried.
        Nothing is deleted when a checkpoint file cannot be read.

        A file that cannot be removed -- on Windows, one still mapped -- is left and tried again at the
        next call; :meth:`cleanup` removes the directory at the end of the run.

        Args:
            in_use: Files to keep besides those the checkpoints reference.
        """
        if not self.tail_directory.is_dir():
            return
        recorded = self.recorded_tail_files()
        if recorded is None:
            return
        kept = recorded | {Path(path).resolve() for path in in_use}
        for path in self.tail_directory.rglob("*"):
            if not path.is_file() or path.resolve() in kept:
                continue
            try:
                path.unlink()
            except OSError as error:
                logger.debug("Could not remove the spilled tail %s yet: %s", path, error)

    def cleanup(self) -> None:
        """Clean up checkpoint files after successful completion."""
        # Remove both checkpoint and backup after successful completion
        try:
            if self.checkpoint_file.exists():
                self.checkpoint_file.unlink()
                logger.debug("Cleaned up checkpoint file")
            if self.checkpoint_backup.exists():
                self.checkpoint_backup.unlink()
                logger.debug("Cleaned up checkpoint backup file")
        except OSError as e:
            logger.warning("Failed to clean up checkpoint files: %s", e)
        # Every batch is done, so no tail is needed any more.
        if self.tail_directory.exists():
            shutil.rmtree(self.tail_directory, ignore_errors=True)
            if self.tail_directory.exists():
                logger.warning("Could not remove every spilled signal tail in %s.", self.tail_directory)

    def get_completed_batch_indices(self) -> set[int]:
        """Get set of completed batch indices from checkpoint.

        Returns:
            Set of batch indices that have already been completed
        """
        checkpoint = self.load_checkpoint()
        if checkpoint is None:
            return set()
        return set(checkpoint.get("completed_batch_indices", []))

    def get_last_simulator_state(self, simulator_name: str | None = None) -> dict[str, Any] | None:
        """Get the state a simulator left behind, from the checkpoint.

        Args:
            simulator_name: Whose state to return. Scoped for the same reason the spillover beside it
                is: the state carries the RNG stream, so another simulator's state resumes a segment
                behind a stream that never produced it. ``None`` means the simulator that completed
                the last batch.

        Returns:
            State dict of that simulator, or None if unavailable
        """
        checkpoint = self.load_checkpoint()
        if checkpoint is None:
            return None
        name = simulator_name if simulator_name is not None else checkpoint.get("last_simulator_name")
        state, _ = resume_tail(checkpoint.get("simulator_tails") or {}, name)
        return state

    def get_last_simulator_spillover(self, simulator_name: str | None = None, batch_index: int | None = None) -> Any:
        """Return the spillover chunks saved with the last completed batch, if any.

        ``None`` both when the checkpoint predates this field and when the last segment had no
        spillover, which are the same thing to a caller: there is nothing to carry in.

        Args:
            simulator_name: Whose spillover to return. The checkpoint keeps one tail per simulator,
                and handing one simulator's tail to another places real strain of the right shape in
                the wrong segment. ``None`` means the simulator that completed the last batch, which
                is what a single-simulator caller means by "the last spillover".
            batch_index: The batch about to run. Spillover is only valid for the batch immediately
                following the one that produced it. ``None`` skips that check.

        Returns:
            The chunks that belong to the next segment, or ``None``.
        """
        checkpoint = self.load_checkpoint()
        if checkpoint is None:
            return None
        name = simulator_name if simulator_name is not None else checkpoint.get("last_simulator_name")
        _, spillover = resume_tail(checkpoint.get("simulator_tails") or {}, name, batch_index)
        return spillover

    def should_skip_batch(self, batch_index: int) -> bool:
        """Check if a batch has already been completed.

        Args:
            batch_index: Index of batch to check

        Returns:
            True if batch was already completed, False otherwise
        """
        return batch_index in self.get_completed_batch_indices()
