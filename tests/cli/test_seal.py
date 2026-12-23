"""Sealing a blind release, and opening the sealed archive at the reveal."""

from __future__ import annotations

import gzip
import hashlib
import io
import json
import shutil
import subprocess
import tarfile
from pathlib import Path

import numpy as np
import pytest
import yaml
from gwmock_data import hdf5
from typer.testing import CliRunner

from gwmock.cli.main import app
from gwmock.cli.seal import (
    DEFAULT_SUMS_NAME,
    SALT_MEMBER,
    SealError,
    bookkeeping_reason,
    read_sums,
    seal_release,
    unseal_archive,
)
from gwmock.cli.simulate import RESOURCE_USAGE_SUMMARY_FILE_NAME, STREAM_RESOURCE_USAGE_SUMMARY_FILE_NAME
from gwmock.cli.simulate_utils import INDEX_LOCK_SUFFIX, METADATA_INDEX_FILE_NAME
from gwmock.cli.utils.checkpoint import CheckpointManager
from gwmock.cli.utils.metadata import _extract_external_state, embed_metadata_record
from gwmock.cli.utils.truth_index import TRUTH_INDEXES

runner = CliRunner()

#: coreutils sha256sum, which participants check a release with.
SHA256SUM = shutil.which("sha256sum")

#: A seed nobody finds by trying.
_SEED = 0x5D3A_91C7_E2B8_4F61


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_strain(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    hdf5.write(hdf5.Group({"E1:STRAIN": hdf5.Dataset(np.arange(8.0), {"t0": 100.0, "dt": 0.25})}), str(path))
    return path


@pytest.fixture
def layout(tmp_path: Path) -> dict[str, Path]:
    """A release directory of data files, and a run's withheld files outside it."""
    release = tmp_path / "release"
    (release / "E1").mkdir(parents=True)
    (release / "E1" / "E1-STRAIN-1000-4096.gwf").write_bytes(b"frame bytes one")
    (release / "E2-STRAIN-1000-4096.gwf").write_bytes(b"frame bytes two")
    _write_strain(release / "E3-STRAIN-1000-4096.hdf5")

    run = tmp_path / "run"
    metadata = run / "metadata"
    metadata.mkdir(parents=True)
    (metadata / "orchestration-0.metadata.json").write_text(json.dumps({"config": {"seed": _SEED}, "output_files": []}))
    (metadata / "orchestration-0_state_key.npy").write_bytes(b"\x93NUMPY state")
    (metadata / "signal_index.yaml").write_text("events: []\n")
    (metadata / "orchestration-0.private.json").write_text('{"author": "someone", "hostname": "box"}\n')
    config = run / "config.yaml"
    config.write_text(f"globals: {{}}\norchestration:\n  population:\n    seed: {_SEED}\n")
    return {"tmp": tmp_path, "release": release, "metadata": metadata, "config": config}


def _seal(layout: dict[str, Path], archive_name: str = "withheld.tar", **kwargs):
    return seal_release(
        layout["release"], [layout["config"], layout["metadata"]], layout["tmp"] / archive_name, **kwargs
    )


class TestSeal:
    def test_the_archive_starts_with_a_256_bit_salt_and_holds_every_withheld_file(self, layout):
        result = _seal(layout)
        with tarfile.open(result.archive) as tar:
            members = tar.getmembers()
            assert members[0].name == SALT_MEMBER
            salt = tar.extractfile(members[0]).read().decode()
            names = [member.name for member in members[1:]]
            config_bytes = tar.extractfile("config.yaml").read()
        assert len(salt.strip()) == 64
        int(salt.strip(), 16)
        assert names == [
            "config.yaml",
            "metadata/orchestration-0.metadata.json",
            "metadata/orchestration-0_state_key.npy",
            "metadata/signal_index.yaml",
        ]
        assert config_bytes == layout["config"].read_bytes()

    def test_private_details_are_left_out_unless_asked_for(self, layout):
        result = _seal(layout)
        assert result.skipped_private == ("metadata/orchestration-0.private.json",)
        with tarfile.open(result.archive) as tar:
            assert "metadata/orchestration-0.private.json" not in tar.getnames()
        included = _seal(layout, "with-private.tar", overwrite=True, include_private=True)
        assert included.skipped_private == ()
        assert "metadata/orchestration-0.private.json" in included.withheld_files

    def test_the_archive_names_no_owner_and_is_private_until_the_reveal(self, layout):
        result = _seal(layout)
        with tarfile.open(result.archive) as tar:
            for member in tar.getmembers():
                assert (member.uname, member.gname, member.uid, member.gid, member.mtime) == ("", "", 0, 0, 0)
        assert result.archive.stat().st_mode & 0o077 == 0

    def test_sha256sums_lists_every_public_file_and_the_archive(self, layout):
        result = _seal(layout)
        listed = read_sums(result.sums_file)
        release = layout["release"]
        assert listed == {
            "E1/E1-STRAIN-1000-4096.gwf": _sha256(release / "E1" / "E1-STRAIN-1000-4096.gwf"),
            "E2-STRAIN-1000-4096.gwf": _sha256(release / "E2-STRAIN-1000-4096.gwf"),
            "E3-STRAIN-1000-4096.hdf5": _sha256(release / "E3-STRAIN-1000-4096.hdf5"),
            "withheld.tar": _sha256(result.archive),
        }

    @pytest.mark.skipif(SHA256SUM is None, reason="needs coreutils sha256sum")
    def test_sha256sum_checks_the_release_before_and_after_the_reveal(self, layout):
        result = _seal(layout)
        release = layout["release"]
        before = subprocess.run(  # noqa: S603  # fixed arguments, no shell
            [SHA256SUM, "--check", "--ignore-missing", result.sums_file.name],
            check=False,
            cwd=release,
            capture_output=True,
        )
        assert before.returncode == 0, before.stdout + before.stderr
        shutil.copy(result.archive, release / result.archive.name)
        after = subprocess.run(  # noqa: S603  # fixed arguments, no shell
            [SHA256SUM, "--check", result.sums_file.name], check=False, cwd=release, capture_output=True
        )
        assert after.returncode == 0, after.stdout + after.stderr
        assert after.stdout.count(b": OK") == 4

    def test_two_seals_of_the_same_files_have_different_digests(self, layout):
        first = _seal(layout, "first.tar")
        second = _seal(layout, "second.tar", overwrite=True)
        assert first.archive_sha256 != second.archive_sha256

    def test_without_the_salt_the_digest_does_not_confirm_a_guess(self, layout):
        """Rebuilding every withheld file exactly still does not reproduce the published digest."""
        result = _seal(layout)
        rebuilt = io.BytesIO()
        with (
            tarfile.open(result.archive) as source,
            tarfile.open(fileobj=rebuilt, mode="w", format=tarfile.PAX_FORMAT) as tar,
        ):
            for member in source.getmembers():
                payload = source.extractfile(member).read()
                if member.name == SALT_MEMBER:
                    payload = b"0" * 64 + b"\n"  # everything right but the salt
                tar.addfile(member, io.BytesIO(payload))
        assert hashlib.sha256(rebuilt.getvalue()).hexdigest() != result.archive_sha256


class TestSealRefusals:
    @pytest.mark.parametrize(
        "name",
        [
            "orchestration-0.metadata.json",
            "merged.metadata.yaml",
            "orchestration-0.private.json",
            "orchestration-0_state_bit_generator.npy",
            "signal_index.yaml",
            "glitch_index.yaml",
            "index.yaml",
            "simulation.checkpoint.json",
            "resource_usage_summary.json",
            "resource_usage_summary.triangle-bbh.json",
            "signal_index.yaml.lock",
        ],
    )
    def test_a_bookkeeping_file_among_the_public_files_is_refused(self, layout, name):
        (layout["release"] / name).write_text("{}")
        with pytest.raises(SealError, match="bookkeeping"):
            _seal(layout)
        assert not (layout["tmp"] / "withheld.tar").exists()
        assert not (layout["release"] / "SHA256SUMS").exists()

    def test_the_refused_names_follow_the_modules_that_write_them(self, tmp_path):
        # Every truth index, with the lock file it is updated under, whatever catalogues exist.
        for spec in TRUTH_INDEXES:
            assert bookkeeping_reason(Path(spec.index_file_name)), spec.index_file_name
            assert bookkeeping_reason(Path(spec.index_file_name + INDEX_LOCK_SUFFIX))
        assert bookkeeping_reason(Path(METADATA_INDEX_FILE_NAME))
        assert bookkeeping_reason(Path(METADATA_INDEX_FILE_NAME + INDEX_LOCK_SUFFIX))
        assert bookkeeping_reason(Path(RESOURCE_USAGE_SUMMARY_FILE_NAME))
        assert bookkeeping_reason(Path(STREAM_RESOURCE_USAGE_SUMMARY_FILE_NAME.format(stream="triangle-bbh")))
        # The checkpoint files the checkpoint manager writes.
        manager = CheckpointManager(tmp_path / "work")
        for path in (manager.checkpoint_file, manager.checkpoint_tmp, manager.checkpoint_backup):
            assert bookkeeping_reason(path), path.name
        # A saved random-number state file, as the metadata writer names it.
        record = tmp_path / "meta" / "orchestration-0.metadata.json"
        record.parent.mkdir()
        _extract_external_state({"pre_batch_state": {"bit_generator": np.arange(3)}}, record, record.parent)
        (state_file,) = record.parent.glob("*.npy")
        assert bookkeeping_reason(state_file), state_file.name

    @pytest.mark.parametrize("name", ["challenge.yml", "challenge", "config.txt", "run.json.bak"])
    def test_a_configuration_among_the_public_files_is_refused_whatever_its_name(self, layout, name):
        shutil.copy(layout["config"], layout["release"] / name)
        with pytest.raises(SealError, match="configuration"):
            _seal(layout)

    def test_a_configuration_written_as_json_is_refused(self, layout):
        document = yaml.safe_load(layout["config"].read_text())
        (layout["release"] / "notes").write_text(json.dumps(document))
        with pytest.raises(SealError, match="configuration"):
            _seal(layout)

    @pytest.mark.parametrize("name", ["mdc.yaml", "mdc.json"])
    def test_a_multi_stream_configuration_is_refused(self, layout, name):
        """Its orchestration sections sit inside the streams, and hold the seeds just the same."""
        document = {"globals": {}, "streams": {"noise": {"orchestration": {"noise": {"arguments": {"seed": 7}}}}}}
        text = json.dumps(document) if name.endswith(".json") else yaml.safe_dump(document)
        (layout["release"] / name).write_text(text)
        with pytest.raises(SealError, match="configuration"):
            _seal(layout)

    def test_a_file_that_lists_other_streams_is_published(self, layout):
        (layout["release"] / "channels.yaml").write_text("streams: {H1: {rate: 4096}, L1: null}\n")
        assert "channels.yaml" in _seal(layout).public_files

    def test_a_binary_file_is_not_parsed_as_a_configuration(self, layout):
        (layout["release"] / "blob.dat").write_bytes(b"orchestration: {}\n\x00")
        assert "blob.dat" in _seal(layout, allow_unchecked=True).public_files

    def test_a_yaml_file_that_is_not_a_configuration_is_published(self, layout):
        (layout["release"] / "segments.yaml").write_text("segments: [[1000, 5096]]\n")
        assert "segments.yaml" in _seal(layout).public_files

    def test_the_override_publishes_bookkeeping_files(self, layout):
        (layout["release"] / "signal_index.yaml").write_text("events: []\n")
        result = _seal(layout, allow_bookkeeping=True)
        assert "signal_index.yaml" in result.public_files

    def test_an_hdf5_file_carrying_its_run_record_is_refused(self, layout):
        embed_metadata_record(layout["release"] / "E3-STRAIN-1000-4096.hdf5", {"config": {"seed": 7}})
        with pytest.raises(SealError, match="run's record"):
            _seal(layout)
        assert "E3-STRAIN-1000-4096.hdf5" in _seal(layout, allow_embedded_record=True).public_files

    def test_an_empty_release_is_refused(self, layout):
        shutil.rmtree(layout["release"])
        layout["release"].mkdir()
        with pytest.raises(SealError, match="no files to publish"):
            _seal(layout)

    def test_withholding_nothing_is_refused(self, layout):
        with pytest.raises(SealError, match="Nothing is withheld"):
            seal_release(layout["release"], [], layout["tmp"] / "withheld.tar")
        empty = layout["tmp"] / "empty"
        empty.mkdir()
        with pytest.raises(SealError, match="hold no files"):
            seal_release(layout["release"], [empty], layout["tmp"] / "withheld.tar")

    def test_a_withheld_path_inside_the_release_is_refused(self, layout):
        inside = layout["release"] / "metadata"
        shutil.copytree(layout["metadata"], inside)
        with pytest.raises(SealError, match="overlaps the release directory"):
            seal_release(layout["release"], [inside], layout["tmp"] / "withheld.tar")
        with pytest.raises(SealError, match="overlaps the release directory"):
            seal_release(layout["release"], [layout["tmp"]], layout["tmp"] / "withheld.tar")

    def test_an_archive_inside_the_release_is_refused(self, layout):
        with pytest.raises(SealError, match="outside the release directory"):
            seal_release(layout["release"], [layout["config"]], layout["release"] / "withheld.tar")

    def test_an_existing_archive_is_kept_without_overwrite(self, layout):
        _seal(layout)
        before = _sha256(layout["tmp"] / "withheld.tar")
        with pytest.raises(SealError, match="exists"):
            _seal(layout)
        assert _sha256(layout["tmp"] / "withheld.tar") == before

    def test_a_symbolic_link_in_the_release_is_refused(self, layout):
        (layout["release"] / "link.gwf").symlink_to(layout["release"] / "E2-STRAIN-1000-4096.gwf")
        with pytest.raises(SealError, match="symbolic link"):
            _seal(layout)


class TestUnseal:
    def test_a_revealed_archive_is_checked_and_extracted(self, layout):
        result = _seal(layout)
        out = layout["tmp"] / "revealed"
        salt = unseal_archive(result.archive, result.sums_file, out)
        assert len(salt) == 64
        assert (out / "config.yaml").read_bytes() == layout["config"].read_bytes()
        assert (out / "metadata" / "signal_index.yaml").read_text() == "events: []\n"
        assert (out / SALT_MEMBER).read_text().strip() == salt

    def test_an_archive_that_differs_from_the_published_digest_is_refused(self, layout):
        result = _seal(layout)
        tampered = layout["tmp"] / "tampered" / result.archive.name
        tampered.parent.mkdir()
        data = bytearray(result.archive.read_bytes())
        data[-1] ^= 1
        tampered.write_bytes(bytes(data))
        out = layout["tmp"] / "revealed"
        with pytest.raises(SealError, match="differs from the published"):
            unseal_archive(tampered, result.sums_file, out)
        assert not out.exists()

    def test_an_archive_the_checksums_do_not_list_is_refused(self, layout):
        result = _seal(layout)
        renamed = result.archive.with_name("other.tar")
        result.archive.rename(renamed)
        with pytest.raises(SealError, match=r"lists no file named other\.tar"):
            unseal_archive(renamed, result.sums_file, layout["tmp"] / "revealed")

    def test_a_non_empty_output_directory_is_refused(self, layout):
        result = _seal(layout)
        out = layout["tmp"] / "revealed"
        out.mkdir()
        (out / "keep.txt").write_text("x")
        with pytest.raises(SealError, match="new or empty directory"):
            unseal_archive(result.archive, result.sums_file, out)

    @pytest.mark.parametrize(
        ("name", "kind"),
        [
            ("../escape.txt", tarfile.REGTYPE),
            ("/abs/escape.txt", tarfile.REGTYPE),
            ("link", tarfile.SYMTYPE),
            ("hard", tarfile.LNKTYPE),
        ],
    )
    def test_a_member_that_would_leave_the_output_is_refused(self, layout, name, kind):
        archive = layout["tmp"] / "evil.tar"
        with tarfile.open(archive, mode="w", format=tarfile.PAX_FORMAT) as tar:
            salt = b"a" * 64 + b"\n"
            info = tarfile.TarInfo(SALT_MEMBER)
            info.size = len(salt)
            tar.addfile(info, io.BytesIO(salt))
            info = tarfile.TarInfo(name)
            info.type = kind
            if kind == tarfile.REGTYPE:
                info.size = 1
                tar.addfile(info, io.BytesIO(b"x"))
            else:
                info.linkname = "/etc/passwd"
                tar.addfile(info)
        sums = layout["tmp"] / "SHA256SUMS"
        sums.write_text(f"{_sha256(archive)}  evil.tar\n")
        out = layout["tmp"] / "revealed"
        with pytest.raises(SealError, match="nothing extracted"):
            unseal_archive(archive, sums, out)
        assert not out.exists()
        assert not (layout["tmp"] / "escape.txt").exists()

    def test_a_member_with_an_empty_name_is_refused(self, layout):
        archive = layout["tmp"] / "empty-name.tar"
        with tarfile.open(archive, mode="w", format=tarfile.PAX_FORMAT) as tar:
            salt = b"a" * 64 + b"\n"
            info = tarfile.TarInfo(SALT_MEMBER)
            info.size = len(salt)
            tar.addfile(info, io.BytesIO(salt))
            info = tarfile.TarInfo("")
            info.size = 1
            tar.addfile(info, io.BytesIO(b"x"))
        sums = layout["tmp"] / "SHA256SUMS"
        sums.write_text(f"{_sha256(archive)}  empty-name.tar\n")
        out = layout["tmp"] / "revealed"
        with pytest.raises(SealError, match="not a relative path"):
            unseal_archive(archive, sums, out)
        assert not out.exists()

    @pytest.mark.parametrize("damage", ["gzip", "truncated", "garbage"])
    def test_an_archive_that_is_not_a_readable_tar_is_refused(self, layout, damage):
        result = _seal(layout)
        data = result.archive.read_bytes()
        if damage == "gzip":
            data = gzip.compress(data)
        elif damage == "truncated":
            data = data[:700]
        else:
            data = b"not a tar archive" * 64
        result.archive.write_bytes(data)
        sums = layout["tmp"] / "SHA256SUMS"
        sums.write_text(f"{_sha256(result.archive)}  {result.archive.name}\n")
        with pytest.raises(SealError, match=r"tar archive|not a sealed archive"):
            unseal_archive(result.archive, sums, layout["tmp"] / "revealed")

    def test_an_archive_without_a_salt_is_refused(self, layout):
        archive = layout["tmp"] / "plain.tar"
        with tarfile.open(archive, mode="w") as tar:
            tar.add(layout["config"], arcname="config.yaml")
        sums = layout["tmp"] / "SHA256SUMS"
        sums.write_text(f"{_sha256(archive)} *plain.tar\n")
        with pytest.raises(SealError, match="not a sealed archive"):
            unseal_archive(archive, sums, layout["tmp"] / "revealed")


class TestCommands:
    def test_seal_and_unseal_from_the_command_line(self, layout):
        archive = layout["tmp"] / "withheld.tar"
        sealed = runner.invoke(
            app,
            [
                "seal",
                str(layout["release"]),
                "--withhold",
                str(layout["config"]),
                "--withhold",
                str(layout["metadata"]),
                "--archive",
                str(archive),
            ],
        )
        assert sealed.exit_code == 0, sealed.output
        assert "keep withheld.tar back until the reveal" in sealed.output
        out = layout["tmp"] / "revealed"
        opened = runner.invoke(
            app, ["unseal", str(archive), "--sums", str(layout["release"] / "SHA256SUMS"), "--output", str(out)]
        )
        assert opened.exit_code == 0, opened.output
        assert (out / "config.yaml").exists()

    def test_a_refusal_exits_non_zero_with_the_reason(self, layout):
        (layout["release"] / "signal_index.yaml").write_text("events: []\n")
        result = runner.invoke(
            app,
            [
                "seal",
                str(layout["release"]),
                "--withhold",
                str(layout["config"]),
                "--archive",
                str(layout["tmp"] / "w.tar"),
            ],
        )
        assert result.exit_code == 1
        assert "signal_index.yaml" in result.output


def _tree(root: Path) -> set[tuple[str, int]]:
    """Every path under *root*, with its size, so a refused call can be shown to have changed nothing."""
    return {
        (path.relative_to(root).as_posix(), path.stat().st_size if path.is_file() else -1) for path in root.rglob("*")
    }


class TestWithheldPathRefusals:
    def test_a_missing_withheld_path_is_refused(self, layout):
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="no such file or directory"):
            seal_release(layout["release"], [layout["tmp"] / "absent"], layout["tmp"] / "withheld.tar")
        assert _tree(layout["tmp"]) == before

    def test_a_withheld_symbolic_link_is_refused(self, layout):
        link = layout["tmp"] / "config-link.yaml"
        link.symlink_to(layout["config"])
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="withheld path is a symbolic link"):
            seal_release(layout["release"], [link], layout["tmp"] / "withheld.tar")
        assert _tree(layout["tmp"]) == before

    def test_a_symbolic_link_inside_a_withheld_directory_is_refused(self, layout):
        (layout["metadata"] / "link.json").symlink_to(layout["config"])
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="withheld directory holds a symbolic link"):
            _seal(layout)
        assert _tree(layout["tmp"]) == before

    def test_a_withheld_file_named_like_the_salt_is_refused(self, layout):
        salt_named = layout["tmp"] / "other" / SALT_MEMBER
        salt_named.parent.mkdir()
        salt_named.write_text("not a salt\n")
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="the archive's salt member"):
            seal_release(layout["release"], [salt_named], layout["tmp"] / "withheld.tar")
        assert _tree(layout["tmp"]) == before

    def test_two_withheld_files_that_would_share_a_name_are_refused(self, layout):
        twin = layout["tmp"] / "elsewhere" / layout["config"].name
        twin.parent.mkdir()
        twin.write_text("orchestration: {}\n")
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="would both be packed"):
            seal_release(layout["release"], [layout["config"], twin], layout["tmp"] / "withheld.tar")
        assert _tree(layout["tmp"]) == before

    def test_a_checksum_file_name_with_a_directory_is_refused(self, layout):
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="plain file name"):
            _seal(layout, sums_name=f"sub/{DEFAULT_SUMS_NAME}")
        assert _tree(layout["tmp"]) == before

    def test_a_public_file_name_with_a_backslash_is_refused(self, layout):
        (layout["release"] / "odd\\name.gwf").write_bytes(b"frame")
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="cannot be listed in a checksum file"):
            _seal(layout)
        assert _tree(layout["tmp"]) == before


class TestReadSums:
    def test_blank_lines_and_the_binary_marker_are_read(self, tmp_path):
        sums = tmp_path / "SHA256SUMS"
        sums.write_text(f"{'a' * 64}  plain.gwf\n\n{'b' * 64} *binary.tar\n")
        assert read_sums(sums) == {"plain.gwf": "a" * 64, "binary.tar": "b" * 64}


class TestUnsealSalt:
    def test_a_salt_that_is_not_hexadecimal_is_refused(self, layout):
        archive = layout["tmp"] / "badsalt.tar"
        with tarfile.open(archive, mode="w", format=tarfile.PAX_FORMAT) as tar:
            salt = b"z" * 64 + b"\n"
            info = tarfile.TarInfo(SALT_MEMBER)
            info.size = len(salt)
            tar.addfile(info, io.BytesIO(salt))
        sums = layout["tmp"] / "SHA256SUMS"
        sums.write_text(f"{_sha256(archive)}  badsalt.tar\n")
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="not a 256-bit hexadecimal salt"):
            unseal_archive(archive, sums, layout["tmp"] / "revealed")
        assert _tree(layout["tmp"]) == before


class TestCommandMessages:
    def test_seal_says_it_left_private_files_out(self, layout):
        (layout["metadata"] / "orchestration-0.private.json").write_text("{}\n")
        archive = layout["tmp"] / "withheld.tar"
        result = runner.invoke(
            app, ["seal", str(layout["release"]), "--withhold", str(layout["metadata"]), "--archive", str(archive)]
        )
        assert result.exit_code == 0, result.output
        assert "Left out 1 private details file(s)" in result.output

    def test_unseal_reports_a_refusal_and_exits_non_zero(self, layout):
        result = _seal(layout)
        result.archive.write_bytes(result.archive.read_bytes() + b"\0")
        out = runner.invoke(
            app, ["unseal", str(result.archive), "--sums", str(result.sums_file), "--output", str(layout["tmp"] / "r")]
        )
        assert out.exit_code == 1
        assert "differs from the published" in out.output


class TestArchiveNamesUnsealCanExtract:
    """Seal refuses, before writing anything, an archive its own `unseal` would refuse or break on."""

    def test_a_withheld_directory_named_like_the_salt_is_refused(self, layout):
        salt_dir = layout["tmp"] / "other" / SALT_MEMBER
        salt_dir.mkdir(parents=True)
        (salt_dir / "x.yaml").write_text("events: []\n")
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="the archive's salt member"):
            seal_release(layout["release"], [salt_dir], layout["tmp"] / "withheld.tar")
        assert _tree(layout["tmp"]) == before

    def test_a_withheld_file_named_like_a_withheld_directory_is_refused(self, layout):
        clash = layout["tmp"] / "elsewhere" / layout["metadata"].name
        clash.parent.mkdir()
        clash.write_text("not a directory\n")
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="needs a directory 'metadata'"):
            seal_release(layout["release"], [layout["metadata"], clash], layout["tmp"] / "withheld.tar")
        assert _tree(layout["tmp"]) == before

    def test_a_withheld_name_with_a_backslash_is_refused(self, layout):
        odd = layout["tmp"] / "truth\\copy.json"
        odd.write_text("{}\n")
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="holds a backslash"):
            seal_release(layout["release"], [odd], layout["tmp"] / "withheld.tar")
        assert _tree(layout["tmp"]) == before

    def test_hard_linked_withheld_files_are_packed_as_regular_files(self, layout):
        twin = layout["tmp"] / "twin" / "config-copy.yaml"
        twin.parent.mkdir()
        twin.hardlink_to(layout["config"])
        result = seal_release(layout["release"], [layout["config"], twin], layout["tmp"] / "withheld.tar")
        with tarfile.open(result.archive) as tar:
            assert all(member.isfile() for member in tar.getmembers())
        out = layout["tmp"] / "revealed"
        unseal_archive(result.archive, result.sums_file, out)
        assert (out / "config-copy.yaml").read_bytes() == layout["config"].read_bytes()

    @pytest.mark.parametrize("name", [DEFAULT_SUMS_NAME, "E1"])
    def test_an_archive_named_like_an_entry_of_the_release_is_refused(self, layout, name):
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="when it is published beside the data"):
            _seal(layout, archive_name=name)
        assert _tree(layout["tmp"]) == before

    def test_an_archive_name_with_a_line_separator_is_listed_and_read_back(self, layout):
        name = f"with{chr(0x2028)}held.tar"  # U+2028 LINE SEPARATOR, a str.splitlines() boundary
        result = _seal(layout, archive_name=name)
        assert read_sums(result.sums_file)[name] == result.archive_sha256


class TestUnsealRefusesNamesSealWouldNot:
    def _archive(self, layout, names):
        archive = layout["tmp"] / "odd.tar"
        with tarfile.open(archive, mode="w", format=tarfile.PAX_FORMAT) as tar:
            for name, payload in [(SALT_MEMBER, b"a" * 64 + b"\n"), *[(n, b"x") for n in names]]:
                info = tarfile.TarInfo(name)
                info.size = len(payload)
                tar.addfile(info, io.BytesIO(payload))
        sums = layout["tmp"] / "SHA256SUMS"
        sums.write_text(f"{_sha256(archive)}  odd.tar\n")
        return archive, sums

    @pytest.mark.parametrize("names", [["SALT/x"], ["metadata", "metadata/x"]])
    def test_a_member_extraction_could_not_place_is_refused_before_anything_is_written(self, layout, names):
        archive, sums = self._archive(layout, names)
        out = layout["tmp"] / "revealed"
        with pytest.raises(SealError, match="Nothing extracted"):
            unseal_archive(archive, sums, out)
        assert not out.exists()


class TestLargeTextFiles:
    """A text file too large to parse for a configuration is published only when the producer says so."""

    @pytest.fixture(autouse=True)
    def _small_limit(self, monkeypatch):
        import gwmock.cli.seal as seal_module

        monkeypatch.setattr(seal_module.seal_checks, "SCAN_LIMIT_BYTES", 64)

    @pytest.mark.parametrize(
        ("name", "text"),
        [
            ("challenge.yaml", "# padding\n" * 20 + "globals: {}\norchestration:\n  population:\n    seed: 7\n"),
            ("notes", json.dumps({"globals": {"pad": "x" * 200}, "orchestration": {"population": {"seed": 7}}})),
            ("events.csv", "time,value\n" + "1,2\n" * 100),
        ],
    )
    def test_a_text_file_over_the_limit_is_refused_whatever_it_holds(self, layout, name, text):
        # A padded configuration, a configuration written as one line of JSON, and plain data alike.
        (layout["release"] / name).write_text(text)
        before = _tree(layout["tmp"])
        with pytest.raises(SealError, match="too large to check for a gwmock configuration"):
            _seal(layout)
        assert _tree(layout["tmp"]) == before

    def test_the_override_publishes_a_large_text_file(self, layout):
        (layout["release"] / "events.csv").write_text("time,value\n" + "1,2\n" * 100)
        assert "events.csv" in _seal(layout, allow_large_text=True).public_files

    def test_a_large_binary_file_is_published_without_the_override(self, layout):
        (layout["release"] / "frames.bin").write_bytes(b"\x00binary" * 100)
        assert "frames.bin" in _seal(layout, allow_unchecked=True).public_files


class TestLargeFilesAtTheRealLimits:
    """The text-or-binary decision for a file over the 16 MiB scan limit, at the real limit and block size."""

    @staticmethod
    def _fits_like(header_bytes: int, payload: bytes) -> bytes:
        # A FITS-shaped file: 80-character ASCII header cards in 2880-byte blocks, then binary data.
        card = b"COMMENT " + b"x" * 72
        header = b"SIMPLE  =".ljust(29) + b"T".ljust(51) + card * (header_bytes // 80) + b"END".ljust(80)
        header += b" " * (-len(header) % 2880)
        return header + payload

    def test_a_binary_file_behind_a_long_ascii_header_is_published_without_the_override(self, layout):
        # No NUL anywhere, and the first 1 MiB is ASCII: only its later bytes show it is binary.
        rng = np.random.default_rng(1676)
        payload = rng.integers(1, 256, size=16 * 1024 * 1024, dtype=np.uint8).tobytes()
        data = self._fits_like(3 * 1024 * 1024 // 2, payload)
        assert b"\x00" not in data
        assert len(data) > 16 * 1024 * 1024
        data[: 1 << 20].decode("ascii")  # the first block alone reads as text
        (layout["release"] / "image.fits").write_bytes(data)
        assert "image.fits" in _seal(layout).public_files

    def test_a_binary_file_whose_first_nul_comes_after_the_first_block_is_published(self, layout):
        data = self._fits_like(3 * 1024 * 1024 // 2, np.zeros(4 * 1024 * 1024, dtype=">f4").tobytes())
        assert len(data) > 16 * 1024 * 1024
        assert b"\x00" not in data[: 1 << 20]
        (layout["release"] / "zeros.fits").write_bytes(data)
        assert "zeros.fits" in _seal(layout).public_files

    @pytest.mark.parametrize(
        ("name", "tail"),
        [("events.csv", "1,2\n"), ("notes.txt", "naïve résumé ✓\n")],  # ASCII, and multi-byte UTF-8
    )
    def test_a_utf8_text_file_over_the_limit_is_still_refused(self, layout, name, tail):
        text = "time,value\n" + tail * (17 * 1024 * 1024 // len(tail.encode()) + 1)
        (layout["release"] / name).write_text(text, encoding="utf-8")
        with pytest.raises(SealError, match="too large to check for a gwmock configuration"):
            _seal(layout)

    def test_a_text_file_that_ends_inside_a_multibyte_character_is_not_text(self, layout):
        # Valid UTF-8 up to a final cut character: what a UTF-8 parser would refuse, so it cannot be a configuration.
        data = ("a" * (17 * 1024 * 1024)).encode() + "✓".encode()[:2]
        (layout["release"] / "cut.txt").write_bytes(data)
        assert "cut.txt" in _seal(layout, allow_unchecked=True).public_files


class TestMoreArchiveNames:
    def test_an_archive_named_like_a_checksum_file_is_refused_under_another_sums_name(self, layout):
        with pytest.raises(SealError, match="when it is published beside the data"):
            _seal(layout, archive_name=DEFAULT_SUMS_NAME, sums_name="SUMS")

    def test_unseal_refuses_a_directory_and_a_file_member_of_one_name(self, layout):
        archive = layout["tmp"] / "clash.tar"
        with tarfile.open(archive, mode="w", format=tarfile.PAX_FORMAT) as tar:
            salt = tarfile.TarInfo(SALT_MEMBER)
            salt.size = 65
            tar.addfile(salt, io.BytesIO(b"a" * 64 + b"\n"))
            directory = tarfile.TarInfo("d")
            directory.type = tarfile.DIRTYPE
            tar.addfile(directory)
            clash = tarfile.TarInfo("d")
            clash.size = 1
            tar.addfile(clash, io.BytesIO(b"x"))
        sums = layout["tmp"] / "SHA256SUMS"
        sums.write_text(f"{_sha256(archive)}  clash.tar\n")
        out = layout["tmp"] / "revealed"
        with pytest.raises(SealError, match="both a directory and a file member"):
            unseal_archive(archive, sums, out)
        assert not out.exists()
