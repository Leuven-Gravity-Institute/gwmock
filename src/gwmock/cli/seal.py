# ruff: noqa: PLC0415
"""Seal a blind data release, and open the sealed archive once the truths are revealed.

A blind mock data challenge publishes its data files and withholds everything that says what is in
them: the configurations, the metadata records, the saved random-number state and the truth indexes.
Publishing a checksum of each withheld file would let anyone check them later, but it would also let
anyone confirm a guess: the withheld files follow from the configuration and its seeds, so whoever can
guess a seed (a small integer, a date) can rebuild a file and compare its digest with the published one.

``gwmock seal`` closes that gap by packing every withheld file into one tar archive whose first member
is a random 256-bit salt, and publishing the archive's SHA-256 beside the data files' own. A guess can
no longer be checked against the published digest without the salt, which is only released with the
archive. ``gwmock unseal`` checks a revealed archive against the published digest and extracts it.
"""

from __future__ import annotations

import fnmatch
import functools
import hashlib
import io
import os
import secrets
import tarfile
import tempfile
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Annotated

import typer

from gwmock.cli import seal_checks

#: The archive's first member: the salt, as 64 hexadecimal digits and a newline.
SALT_MEMBER = "SALT"

#: Bytes of randomness in the salt: 256 bits.
SALT_BYTES = 32

#: The default name of the checksum file written into the release directory.
DEFAULT_SUMS_NAME = "SHA256SUMS"


@functools.cache
def bookkeeping_patterns() -> tuple[str, ...]:
    """Name patterns of the files gwmock writes beside its outputs to describe or manage a run.

    Any of them among the published files tells participants what the data holds, or lets them
    regenerate it. Each name comes from the module that writes the file, so a new truth index or a
    renamed artifact is refused without a change here; the metadata and private record suffixes are
    the naming convention every reader of those records globs for.

    Returns:
        ``fnmatch`` patterns matched against a file's name.
    """
    # Imported here: ``gwmock --help`` and every other command import this module at start-up.
    from gwmock.cli.simulate import RESOURCE_USAGE_SUMMARY_FILE_NAME, STREAM_RESOURCE_USAGE_SUMMARY_FILE_NAME
    from gwmock.cli.simulate_utils import INDEX_LOCK_SUFFIX, METADATA_INDEX_FILE_NAME
    from gwmock.cli.utils.checkpoint import CHECKPOINT_FILE_NAME
    from gwmock.cli.utils.metadata import STATE_FILE_INFIX
    from gwmock.cli.utils.truth_index import TRUTH_INDEXES

    return (
        "*.metadata.json",
        "*.metadata.yaml",
        "*.metadata.yml",
        "*.private.*",
        f"*{STATE_FILE_INFIX}*.npy",
        METADATA_INDEX_FILE_NAME,
        *(spec.index_file_name for spec in TRUTH_INDEXES),
        f"{CHECKPOINT_FILE_NAME}*",
        RESOURCE_USAGE_SUMMARY_FILE_NAME,
        STREAM_RESOURCE_USAGE_SUMMARY_FILE_NAME.format(stream="*"),
        f"*{INDEX_LOCK_SUFFIX}",
        "*.tmp",
    )


_READ_CHUNK = 1 << 20

#: Hexadecimal digits in a SHA-256 digest.
_SHA256_HEX_DIGITS = 64


class SealError(ValueError):
    """A release that cannot be sealed, or an archive that cannot be opened, as given."""


@dataclass(frozen=True)
class SealResult:
    """What :func:`seal_release` wrote."""

    archive: Path
    sums_file: Path
    archive_sha256: str
    public_files: tuple[str, ...]
    withheld_files: tuple[str, ...]
    skipped_private: tuple[str, ...] = ()


def file_sha256(path: Path) -> str:
    """Return the SHA-256 of a file's bytes, read in chunks."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(_READ_CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_inside(path: Path, directory: Path) -> bool:
    return path == directory or directory in path.parents


def _check_listable_name(name: str) -> None:
    # sha256sum escapes a name holding a backslash or a newline, and `sha256sum -c` would then read a
    # line this module wrote differently from how it was meant; refusing them keeps the file plain.
    if "\n" in name or "\r" in name or "\\" in name:
        raise SealError(f"{name!r}: a file name holding a newline or a backslash cannot be listed in a checksum file.")


def _check_member_names(names: Sequence[str], archive_name: str) -> None:
    """Refuse member names `gwmock unseal` would not extract, so sealing never writes an archive its reader refuses.

    The salt's name is reserved as a whole subtree, a name holding a backslash is refused as unseal refuses
    it, and no file may share its name with a directory that another member needs (``metadata`` beside
    ``metadata/x``), which extraction could not create.
    """
    files = set(names)
    for name in names:
        path = PurePosixPath(name)
        if path.parts and path.parts[0] == SALT_MEMBER:
            raise SealError(f"{archive_name}: member {name!r} lies under {SALT_MEMBER!r}, the archive's salt member.")
        if "\\" in name:
            raise SealError(f"{archive_name}: member {name!r} holds a backslash, which unseal refuses.")
        for parent in path.parents:
            if parent.as_posix() in files:
                raise SealError(
                    f"{archive_name}: member {name!r} needs a directory {parent.as_posix()!r}, but another "
                    "withheld file has that name."
                )


def _public_files(release_dir: Path, sums_name: str) -> list[Path]:
    files: list[Path] = []
    for path in sorted(release_dir.rglob("*")):
        if path.is_symlink():
            raise SealError(
                f"{path}: the release directory holds a symbolic link. Copy the file it points to into the "
                "release instead, so the published checksum is of the bytes participants download."
            )
        if path.is_file() and path.relative_to(release_dir).as_posix() != sums_name:
            files.append(path)
    return files


#: Private details files (author, host name, absolute paths). The archive is published at the reveal, so
#: they are left out of it unless asked for; the shareable record needs none of them.
PRIVATE_PATTERN = "*.private.*"


def _withheld_files(
    withheld: Sequence[Path], *, include_private: bool, withhold_if: Callable[[Path], bool] | None = None
) -> tuple[list[tuple[Path, str]], list[str]]:
    """Expand the withheld paths into (file, archive member name) pairs, and the private files left out.

    A file keeps its own name; a directory keeps its name and its layout beneath it, so
    ``--withhold run/metadata`` packs ``metadata/...``.
    """
    members: dict[str, Path] = {}
    skipped: list[str] = []
    for given in withheld:
        if given.is_symlink():
            raise SealError(f"{given}: a withheld path is a symbolic link; give the file or directory it points to.")
        if given.is_file():
            pairs = [(given, given.name)]
        elif given.is_dir():
            pairs = []
            for path in sorted(path for path in given.rglob("*") if withhold_if is None or withhold_if(path)):
                if path.is_symlink():
                    raise SealError(f"{path}: a withheld directory holds a symbolic link; replace it by the file.")
                if path.is_file():
                    pairs.append((path, (Path(given.name) / path.relative_to(given)).as_posix()))
        else:
            raise SealError(f"{given}: no such file or directory to withhold.")
        for path, name in pairs:
            if not include_private and fnmatch.fnmatch(path.name, PRIVATE_PATTERN):
                skipped.append(name)
                continue
            if PurePosixPath(name).parts[0] == SALT_MEMBER:
                raise SealError(f"{path}: a withheld file cannot be named {SALT_MEMBER}, the archive's salt member.")
            if name in members and members[name].resolve() != path.resolve():
                raise SealError(f"{path} and {members[name]} would both be packed as {name!r}.")
            members[name] = path
    _check_member_names(list(members), "the archive")
    return [(path, name) for name, path in sorted(members.items())], sorted(skipped)


def unchecked_text_reason(path: Path) -> str | None:
    """Say why a text file too large to check for a configuration must not be published unasked, or return None.

    A configuration is recognised by parsing it, which a file over the scan limit is not; and padded with
    comments, or written as one line of JSON, a configuration can be that large. Such a file is refused
    unless the producer passes ``--allow-large-text``. A large file counts as text by the rule that decides
    what a small file could be (:func:`gwmock.cli.seal_checks.is_text`): no NUL byte and valid UTF-8, here over
    the whole file. So a binary file whose first block happens to be text (a FITS image behind a long
    ASCII header) is not refused; its first byte that is NUL or not UTF-8 ends the read, so a binary file
    is rarely read far, and a text file is read once.

    Args:
        path: A file proposed for publication.

    Returns:
        A short reason, or None.
    """
    if path.stat().st_size <= seal_checks.SCAN_LIMIT_BYTES:
        return None
    if not seal_checks.is_text(path):
        return None
    return f"a text file over {seal_checks.SCAN_LIMIT_BYTES // (1024 * 1024)} MiB, too large to check for a gwmock configuration"


def bookkeeping_reason(path: Path) -> str | None:
    """Say why a file must not be published with blind data, or return None if it may be.

    Args:
        path: A file proposed for publication.

    Returns:
        A short reason naming what the file is, or None.
    """
    return _bookkeeping_name(path.name) or seal_checks.described_run_reason(path)


def _bookkeeping_name(name: str) -> str | None:
    """Say whether a file has the name of one that gwmock writes to describe a run."""
    pattern = next((pattern for pattern in bookkeeping_patterns() if fnmatch.fnmatch(name, pattern)), None)
    return None if pattern is None else f"a gwmock bookkeeping file (matches {pattern!r})"


def refuse_file_names(names: Iterable[str]) -> None:
    """Refuse names that sealing would refuse, for files that are to be published but not written yet.

    Raises:
        SealError: Naming the first one.
    """
    for name in names:
        _check_listable_name(name)
        if reason := _bookkeeping_name(PurePosixPath(name).name):
            raise SealError(f"{name}: it would be taken for {reason}. Give the file another name.")


def embedded_record_reason(path: Path) -> str | None:
    """Say whether an HDF5 data file carries its run's record, which holds the configuration and seeds.

    Args:
        path: A file proposed for publication.

    Returns:
        A short reason, or None when the file carries no record (or cannot carry one).
    """
    from gwmock_data import hdf5

    from gwmock.strain_schema import RUN_METADATA_ATTRIBUTE, carries_strain_schema

    # By its first bytes too: a renamed file is read all the same.
    if not (carries_strain_schema(path) or seal_checks.is_hdf5(path)):
        return None
    try:
        attributes = hdf5.read(path, members=[], data=False).attrs
    except (OSError, ValueError) as exc:  # the second for an attribute that is not UTF-8
        raise SealError(f"{path}: cannot be read as HDF5 to check for an embedded run record: {exc}") from exc
    if RUN_METADATA_ATTRIBUTE not in attributes:
        return None
    return (
        "an HDF5 file carrying its run's record (configuration and seeds); write it with "
        "`globals.metadata.embed: false` or `gwmock merge --no-embed-metadata`"
    )


def _reset_member_owner(info: tarfile.TarInfo) -> tarfile.TarInfo:
    # The archive is published at the reveal: carry no user or group name, and no modification time,
    # which say who produced the data and when, for nothing a participant needs.
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.mtime = 0
    info.mode = 0o644
    return info


def _write_archive(archive: Path, members: Iterable[tuple[Path, str]], salt: str) -> None:
    archive.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{archive.name}.", suffix=".tmp", dir=archive.parent)
    try:
        # Created 0600 by mkstemp: the archive is the secret until the reveal.
        with (
            os.fdopen(descriptor, "wb") as handle,
            tarfile.open(fileobj=handle, mode="w", format=tarfile.PAX_FORMAT) as tar,
        ):
            payload = (salt + "\n").encode("ascii")
            info = _reset_member_owner(tarfile.TarInfo(SALT_MEMBER))
            info.size = len(payload)
            tar.addfile(info, io.BytesIO(payload))
            for path, name in members:
                # A regular member whatever the inode: tarfile writes a second path to an inode it has already
                # stored as a hard link, which unseal refuses.
                info = _reset_member_owner(tarfile.TarInfo(name))
                info.size = path.stat().st_size
                with path.open("rb") as source:
                    tar.addfile(info, source)
        os.replace(temporary, archive)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def _check_locations(
    release_dir: Path, withheld: Sequence[Path], archive: Path, sums_name: str, *, overwrite: bool
) -> Path:
    """Refuse a layout that would publish the withheld files, and return the checksum file's path."""
    if not release_dir.is_dir():
        raise SealError(f"{release_dir}: the release directory does not exist.")
    _check_listable_name(sums_name)
    if "/" in sums_name or sums_name in ("", ".", ".."):
        raise SealError(f"{sums_name!r}: the checksum file is named by a plain file name.")
    if _is_inside(archive, release_dir):
        raise SealError(
            f"{archive}: the archive must be written outside the release directory, and kept back until the "
            "reveal; publishing it with the data would publish the answers."
        )
    for given in withheld:
        resolved = given.resolve()
        if _is_inside(resolved, release_dir) or _is_inside(release_dir, resolved):
            raise SealError(
                f"{given}: a withheld path overlaps the release directory, so it would be published too. "
                "Keep the withheld files outside the directory you publish."
            )
    sums_file = release_dir / sums_name
    for target in (archive, sums_file):
        if target.exists() and not overwrite:
            raise SealError(f"{target} exists; pass --overwrite to replace it.")
    return sums_file


def _same_as_withheld(
    public: Sequence[Path], digests: Sequence[str], members: Sequence[tuple[Path, str]]
) -> dict[Path, str]:
    """Published files whose bytes are a withheld file's, and that file's name. Empty files tell nothing."""
    sizes = {path.stat().st_size for path in public} - {0}
    withheld = {file_sha256(path): name for path, name in members if path.stat().st_size in sizes}
    return {path: withheld[digest] for path, digest in zip(public, digests, strict=True) if digest in withheld}


def _refuse_leaks(
    public: Sequence[Path],
    names: Sequence[str],
    digests: Sequence[str],
    members: Sequence[tuple[Path, str]],
    run: seal_checks.WithheldRun,
    *,
    allow_bookkeeping: bool,
    allow_embedded_record: bool,
    allow_large_text: bool,
    allow_stream_output: bool,
    allow_unchecked: bool,
) -> None:
    """Refuse public files that would tell participants what the data holds."""
    leaks: list[str] = []
    copies = {} if allow_bookkeeping else _same_as_withheld(public, digests, members)
    for path, name, digest in zip(public, names, digests, strict=True):
        if not allow_bookkeeping:
            if reason := bookkeeping_reason(path):
                leaks.append(f"{name}: {reason}")
            elif path in copies:
                leaks.append(f"{name}: the same bytes as the withheld {copies[path]}")
        if container := seal_checks.container_reason(path, SALT_MEMBER):
            reason, sealed = container
            if not (allow_bookkeeping if sealed else allow_unchecked):
                leaks.append(f"{name}: {reason}")
        if reason := run.data_reason(path, digest, streams=not allow_stream_output, unread=not allow_unchecked):
            leaks.append(f"{name}: {reason}")
        if not allow_embedded_record and (reason := embedded_record_reason(path)):
            leaks.append(f"{name}: {reason}")
        if not allow_large_text and (reason := unchecked_text_reason(path)):
            leaks.append(f"{name}: {reason}")
    if leaks:
        raise SealError(
            "These files would tell participants what the data holds; move them out of the release "
            "directory (and withhold them), or override with --allow-bookkeeping, --allow-embedded-record, "
            "--allow-large-text, --allow-stream-output or --allow-unchecked if they are meant to be published:\n  "
            + "\n  ".join(leaks)
        )


def _refuse_guessable_seeds(run: seal_checks.WithheldRun) -> None:
    if run.guessable:
        raise SealError(
            "Whoever knows one event can find these seeds by trying, and rebuild every injection from them. Draw "
            f"a master seed with\n  {seal_checks.DRAW_MASTER_SEED}\nand generate the data again: a new seed in the "
            "file alone changes nothing. A seed set for one component can be left out, to be derived from the "
            "master seed, or be drawn with\n  "
            f"{seal_checks.DRAW_SEED}\nOverride with --allow-guessable-seed:\n  " + "\n  ".join(run.guessable)
        )


def refuse_guessable_seeds(paths: Iterable[Path]) -> None:
    """Refuse configurations with a seed that can be found by trying, as sealing them would.

    Raises:
        SealError: Naming the seeds.
    """
    _refuse_guessable_seeds(seal_checks.WithheldRun(paths))


def _write_sums(sums_file: Path, lines: Sequence[str]) -> None:
    descriptor, temporary = tempfile.mkstemp(prefix=f".{sums_file.name}.", suffix=".tmp", dir=sums_file.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as handle:
            handle.writelines(lines)
        os.chmod(temporary, 0o644)
        os.replace(temporary, sums_file)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def seal_release(  # noqa: PLR0913
    release_dir: Path,
    withheld: Sequence[Path],
    archive: Path,
    *,
    sums_name: str = DEFAULT_SUMS_NAME,
    overwrite: bool = False,
    allow_bookkeeping: bool = False,
    allow_embedded_record: bool = False,
    allow_large_text: bool = False,
    allow_stream_output: bool = False,
    allow_unchecked: bool = False,
    allow_guessable_seed: bool = False,
    include_private: bool = False,
    withhold_if: Callable[[Path], bool] | None = None,
) -> SealResult:
    """Seal a blind release: pack the withheld files with a salt and write the published checksums.

    Args:
        release_dir: The directory to publish. Every file in it is a public file.
        withheld: Files and directories withheld until the reveal.
        archive: Where to write the sealed archive. It must lie outside ``release_dir``, and is copied
            into it at the reveal; its name is the one ``SHA256SUMS`` lists.
        sums_name: Name of the checksum file written into ``release_dir``.
        overwrite: Replace an existing archive or checksum file.
        allow_bookkeeping: Publish files that describe the run found in ``release_dir``: bookkeeping files,
            configurations, records and logs under any name, copies of withheld files and sealed archives.
        allow_embedded_record: Publish HDF5 files that carry their run's record.
        allow_large_text: Publish text files too large to check for a configuration.
        allow_stream_output: Publish files that the withheld records list as one stream's own output.
        allow_unchecked: Publish files whose contents cannot be checked: damaged, compressed, archived, or of an unknown format.
        allow_guessable_seed: Seal although a withheld configuration has a seed that can be found by trying.
        include_private: Pack the private details files (``*.private.*``: author, host name, absolute
            paths) found among the withheld files. Left out by default, since the archive is published
            at the reveal.
        withhold_if: Says of each file in a withheld directory whether to pack it. All of them by default.

    Returns:
        What was written.

    Raises:
        SealError: If the release cannot be sealed as given. Nothing is written in that case.
    """
    release_dir = release_dir.resolve()
    archive = archive.resolve()
    sums_file = _check_locations(release_dir, withheld, archive, sums_name, overwrite=overwrite)

    public = _public_files(release_dir, sums_name)
    if not public:
        raise SealError(f"{release_dir}: the release directory holds no files to publish.")
    if not withheld:
        raise SealError("Nothing is withheld: give the configurations and metadata with --withhold.")
    members, skipped_private = _withheld_files(withheld, include_private=include_private, withhold_if=withhold_if)
    if not members:
        raise SealError("The withheld directories hold no files.")

    names = [path.relative_to(release_dir).as_posix() for path in public]
    for name in names:
        _check_listable_name(name)
    _check_listable_name(archive.name)
    if archive.name in names or archive.name in (sums_name, DEFAULT_SUMS_NAME) or (release_dir / archive.name).exists():
        raise SealError(
            f"{archive.name}: the archive would take the name of a published file, directory or checksum file "
            "when it is published beside the data at the reveal."
        )

    run = seal_checks.WithheldRun(path for path, _ in members)
    digests = [file_sha256(path) for path in public]
    _refuse_leaks(
        public,
        names,
        digests,
        members,
        run,
        allow_bookkeeping=allow_bookkeeping,
        allow_embedded_record=allow_embedded_record,
        allow_large_text=allow_large_text,
        allow_stream_output=allow_stream_output,
        allow_unchecked=allow_unchecked,
    )
    if not allow_guessable_seed:
        _refuse_guessable_seeds(run)

    salt = secrets.token_hex(SALT_BYTES)
    _write_archive(archive, members, salt)
    archive_sha256 = file_sha256(archive)

    lines = [f"{digest}  {name}\n" for digest, name in zip(digests, names, strict=True)]
    lines.append(f"{archive_sha256}  {archive.name}\n")
    _write_sums(sums_file, lines)

    return SealResult(
        archive=archive,
        sums_file=sums_file,
        archive_sha256=archive_sha256,
        public_files=tuple(names),
        withheld_files=tuple(name for _, name in members),
        skipped_private=tuple(skipped_private),
    )


def read_sums(sums_file: Path) -> dict[str, str]:
    """Read a checksum file in the format ``sha256sum`` writes: ``<digest>  <name>`` per line.

    Args:
        sums_file: The checksum file.

    Returns:
        The digest of each listed name.

    Raises:
        SealError: If a line is not in that format.
    """
    digests: dict[str, str] = {}
    for number, line in enumerate(sums_file.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        digest, separator, name = line.partition(" ")
        if name.startswith("*") or name.startswith(" "):  # sha256sum's binary-mode marker
            name = name[1:]
        if (
            not separator
            or len(digest) != _SHA256_HEX_DIGITS
            or any(c not in "0123456789abcdefABCDEF" for c in digest)
            or not name
        ):
            raise SealError(f"{sums_file}:{number}: not a sha256sum line: {line!r}")
        digests[name] = digest.lower()
    return digests


def unseal_archive(archive: Path, sums_file: Path, output_dir: Path) -> str:
    """Check a revealed archive against the published checksums, then extract it.

    Args:
        archive: The revealed archive.
        sums_file: The checksum file published with the data.
        output_dir: Where to extract; it must not exist or be empty.

    Returns:
        The salt the archive carries.

    Raises:
        SealError: If the archive is not the one the checksum file lists, is not a sealed archive, or
            holds a member that would land outside ``output_dir``. Nothing is extracted in that case.
    """
    published = read_sums(sums_file).get(archive.name)
    if published is None:
        raise SealError(f"{sums_file} lists no file named {archive.name}; it does not commit to this archive.")
    actual = file_sha256(archive)
    if actual != published:
        raise SealError(
            f"{archive.name}: SHA-256 {actual} differs from the published {published}. This is not the archive "
            "that was sealed when the data were released."
        )
    if output_dir.exists() and (not output_dir.is_dir() or any(output_dir.iterdir())):
        raise SealError(f"{output_dir}: extract into a new or empty directory.")

    try:
        with tarfile.open(archive, mode="r:") as tar:
            salt = _check_members(tar, archive.name, output_dir)
            output_dir.mkdir(parents=True, exist_ok=True)
            tar.extractall(output_dir, filter="data")
    except (tarfile.ReadError, EOFError) as exc:
        raise SealError(f"{archive.name}: not a readable uncompressed tar archive ({exc}).") from exc
    return salt


def _check_members(tar: tarfile.TarFile, archive_name: str, output_dir: Path) -> str:
    """Check every member of a revealed archive before anything is extracted; return its salt."""
    members = tar.getmembers()
    if not members or members[0].name != SALT_MEMBER or not members[0].isfile():
        raise SealError(f"{archive_name}: its first member is not {SALT_MEMBER}; it is not a sealed archive.")
    salt_file = tar.extractfile(members[0])
    salt = salt_file.read().decode("ascii", errors="replace").strip() if salt_file else ""
    if len(salt) != 2 * SALT_BYTES or any(c not in "0123456789abcdef" for c in salt):
        raise SealError(f"{archive_name}: its {SALT_MEMBER} member is not a 256-bit hexadecimal salt.")
    for member in members:
        if not (member.isfile() or member.isdir()):
            raise SealError(f"{archive_name}: member {member.name!r} is not a regular file; nothing extracted.")
        # The data filter would strip a leading "/" and extract the member anyway; a sealed archive
        # never holds such a name, nor an empty one, so one that does was not written by `gwmock seal`.
        path = PurePosixPath(member.name)
        if not path.parts or path.is_absolute() or ".." in path.parts or "\\" in member.name:
            raise SealError(f"{archive_name}: member {member.name!r} is not a relative path; nothing extracted.")
        try:
            tarfile.data_filter(member, str(output_dir.resolve()))
        except tarfile.FilterError as exc:
            raise SealError(f"{archive_name}: member {member.name!r} is refused: {exc}; nothing extracted.") from exc
    # The same name rules `gwmock seal` applies: nothing under SALT, no file where another member needs a
    # directory. Checked here so such an archive is refused before extraction leaves a partial output.
    kinds: dict[str, bool] = {}
    for member in members:
        name = PurePosixPath(member.name).as_posix()
        if kinds.setdefault(name, member.isdir()) != member.isdir():
            raise SealError(
                f"{archive_name}: {member.name!r} is both a directory and a file member; nothing extracted."
            )
    try:
        _check_member_names([member.name for member in members[1:] if member.isfile()], archive_name)
    except SealError as exc:
        raise SealError(f"{exc} Nothing extracted.") from exc
    return salt


def seal_command(  # noqa: PLR0913, PLR0917
    release_dir: Annotated[Path, typer.Argument(help="Directory to publish: every file in it is a public file.")],
    withhold: Annotated[
        list[Path],
        typer.Option("--withhold", help="File or directory withheld until the reveal (repeatable)."),
    ],
    archive: Annotated[
        Path,
        typer.Option("--archive", help="Sealed archive to write, outside the release directory."),
    ] = Path("withheld.tar"),
    sums_name: Annotated[
        str, typer.Option("--sums-name", help="Name of the checksum file written into the release directory.")
    ] = DEFAULT_SUMS_NAME,
    overwrite: Annotated[
        bool, typer.Option("--overwrite", help="Replace an existing archive or checksum file.")
    ] = False,
    allow_bookkeeping: Annotated[
        bool,
        typer.Option(
            "--allow-bookkeeping",
            help="Publish files that describe the run: metadata, indexes, saved state, configurations, logs, "
            "copies of withheld files or sealed archives.",
        ),
    ] = False,
    allow_embedded_record: Annotated[
        bool,
        typer.Option("--allow-embedded-record", help="Publish HDF5 files that carry their run's record."),
    ] = False,
    allow_large_text: Annotated[
        bool,
        typer.Option(
            "--allow-large-text",
            help="Publish text files over 16 MiB, too large to check for a gwmock configuration.",
        ),
    ] = False,
    allow_stream_output: Annotated[
        bool,
        typer.Option(
            "--allow-stream-output",
            help="Publish files the withheld records list as one stream's own output, such as the noise alone.",
        ),
    ] = False,
    allow_unchecked: Annotated[
        bool,
        typer.Option(
            "--allow-unchecked",
            help="Publish files whose contents cannot be checked: damaged, compressed, archived, or of an unknown format.",
        ),
    ] = False,
    allow_guessable_seed: Annotated[
        bool,
        typer.Option("--allow-guessable-seed", help="Seal although a withheld seed can be found by trying."),
    ] = False,
    include_private: Annotated[
        bool,
        typer.Option(
            "--include-private",
            help="Pack the private details files (author, host name, paths) found among the withheld files.",
        ),
    ] = False,
) -> None:
    """Seal a blind data release.

    Packs every withheld file (configurations, metadata records, saved random-number state, truth
    indexes) into one tar archive whose first member is a fresh random 256-bit salt, and writes
    ``SHA256SUMS`` into the release directory listing every public file and the archive. Publish the
    release directory; keep the archive back until the truths are revealed, then publish it beside the
    data. Anyone can then check every file with ``sha256sum -c SHA256SUMS`` and open the archive with
    ``gwmock unseal``.

    The salt is what makes the published digest safe: the withheld files follow from the seeds, and
    without it a guessed seed could be confirmed by rebuilding a file and comparing digests.

    Sealing refuses a release that would leak the answers by mistake: files that describe the run (metadata,
    private files, saved state, truth indexes, checkpoints, configurations, logs), one stream's own output,
    HDF5 data files carrying their run's record, and compressed files it cannot look into. It also refuses a
    withheld configuration whose seed can be found by trying. Private details files (``*.private.*``) among the withheld files
    are left out of the archive, which is published at the reveal, unless ``--include-private`` is given.
    """
    try:
        result = seal_release(
            release_dir,
            withhold,
            archive,
            sums_name=sums_name,
            overwrite=overwrite,
            allow_bookkeeping=allow_bookkeeping,
            allow_embedded_record=allow_embedded_record,
            allow_large_text=allow_large_text,
            allow_stream_output=allow_stream_output,
            allow_unchecked=allow_unchecked,
            allow_guessable_seed=allow_guessable_seed,
            include_private=include_private,
        )
    except SealError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"Sealed {len(result.withheld_files)} withheld file(s) into {result.archive} "
        f"(SHA-256 {result.archive_sha256}).\n"
        f"Wrote {result.sums_file} listing {len(result.public_files)} public file(s) and the archive.\n"
        f"Publish {result.sums_file.parent}; keep {result.archive.name} back until the reveal."
    )
    if result.skipped_private:
        typer.echo(
            f"Left out {len(result.skipped_private)} private details file(s) (author, host name, paths); "
            "pass --include-private to pack them."
        )


def unseal_command(
    archive: Annotated[Path, typer.Argument(help="The revealed archive.")],
    sums: Annotated[Path, typer.Option("--sums", help="The checksum file published with the data.")],
    output: Annotated[Path, typer.Option("--output", "-o", help="New or empty directory to extract into.")],
) -> None:
    """Check a revealed archive against the published checksums, then extract it.

    Refuses an archive whose SHA-256 differs from the one published with the data, and any member that
    would land outside the output directory. After extracting, check the data files against the revealed
    metadata with ``gwmock validate``.
    """
    try:
        salt = unseal_archive(archive, sums, output)
    except SealError as error:
        typer.echo(f"Error: {error}", err=True)
        raise typer.Exit(code=1) from error
    typer.echo(
        f"{archive.name} matches {sums.name}; extracted into {output} (salt {salt}).\n"
        f"Check the data files against the revealed metadata with: gwmock validate <data files> "
        f"--metadata-paths {output}"
    )


__all__ = [
    "SALT_MEMBER",
    "SealError",
    "SealResult",
    "bookkeeping_patterns",
    "bookkeeping_reason",
    "embedded_record_reason",
    "read_sums",
    "seal_release",
    "unseal_archive",
]
