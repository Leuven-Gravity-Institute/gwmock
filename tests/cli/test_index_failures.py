# Copyright (C) 2026 Leuven Gravity Institute
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.

"""What the metadata indexes do when a file is damaged, refused or missing."""

from __future__ import annotations

import errno
import hashlib
import inspect
import json
import os
import stat
from pathlib import Path
from typing import Any

import pytest
import yaml

from gwmock.cli.simulate_utils import (
    _exclusive_index_lock,
    rebuild_truth_indexes,
    restore_indexes,
    update_metadata_index,
    update_signal_index,
)

LOCK_MODULE = inspect.getmodule(_exclusive_index_lock)
RECORD = "orchestration-0.metadata.json"
DAMAGED = b"entry: [never closed\n"

pytestmark = pytest.mark.unit

needs_locks = pytest.mark.skipif(LOCK_MODULE.fcntl is None, reason="the index is locked only where fcntl exists")


def _metadata(*event_ids: int | None) -> dict[str, Any]:
    return {
        "signal": {"injections": [{"event_id": e, "parameters": {"coa_time": 100.0}} for e in event_ids]},
        "outputs": [{"kind": "signal", "path": "signal/signal-0.gwf"}],
        "output_files": ["signal-0.gwf"],
    }


def _load(file: Path) -> dict[str, Any]:
    return yaml.safe_load(file.read_text(encoding="utf-8"))


def test_a_damaged_metadata_index_is_replaced_with_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "index.yaml").write_bytes(DAMAGED)
    update_metadata_index(tmp_path, [Path("signal-0.gwf")], RECORD)
    assert _load(tmp_path / "index.yaml") == {"signal-0.gwf": RECORD}
    assert "Failed to load metadata index" in caplog.text


def test_a_damaged_signal_index_is_replaced_with_a_warning(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    (tmp_path / "signal_index.yaml").write_bytes(DAMAGED)
    (tmp_path / "signal_index.yaml.lock").write_text(hashlib.sha256(DAMAGED).hexdigest(), encoding="utf-8")
    update_signal_index(tmp_path, _metadata(4), RECORD)
    assert list(_load(tmp_path / "signal_index.yaml")) == ["4"]
    assert "Failed to load signal_index.yaml" in caplog.text


def test_an_event_without_an_id_is_not_indexed(tmp_path: Path) -> None:
    update_signal_index(tmp_path, _metadata(None, 4), RECORD)
    assert list(_load(tmp_path / "signal_index.yaml")) == ["4"]


@needs_locks
def test_a_lock_that_cannot_be_opened_names_the_file_and_the_repair(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    real_open = Path.open

    def _refuse_the_lock(self: Path, *args: Any, **kwargs: Any) -> Any:
        if self.name.endswith(".lock"):
            raise PermissionError(13, "Permission denied")
        return real_open(self, *args, **kwargs)

    monkeypatch.setattr(Path, "open", _refuse_the_lock)
    with pytest.raises(PermissionError, match=r"signal_index\.yaml\.lock.*have its owner widen it"):
        update_signal_index(tmp_path, _metadata(4), RECORD)
    assert not (tmp_path / "signal_index.yaml").exists()


@needs_locks
def test_a_lock_that_another_account_owns_does_not_stop_the_update(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    update_signal_index(tmp_path, _metadata(4), RECORD)
    lock_file = tmp_path / "signal_index.yaml.lock"
    lock_file.chmod(0o600)
    (tmp_path / "signal_index.yaml").chmod(0o666)
    real_chmod = os.chmod
    refused: list[Path] = []

    def _refuse_the_lock(path: Any, mode: int, **kwargs: Any) -> None:
        if Path(path) == lock_file:
            refused.append(Path(path))
            raise PermissionError(1, "Operation not permitted")
        real_chmod(path, mode, **kwargs)

    monkeypatch.setattr(os, "chmod", _refuse_the_lock)
    update_signal_index(tmp_path, _metadata(5), "orchestration-1.metadata.json")
    assert refused
    assert sorted(_load(tmp_path / "signal_index.yaml")) == ["4", "5"]
    assert stat.S_IMODE(lock_file.stat().st_mode) == 0o600


def test_a_write_that_cannot_start_leaves_no_file_and_no_descriptor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    descriptors: list[int] = []

    def _refuse(descriptor: int, *args: Any, **kwargs: Any) -> None:
        descriptors.append(descriptor)
        raise MemoryError

    with monkeypatch.context() as patch:
        patch.setattr(os, "fdopen", _refuse)
        with pytest.raises(MemoryError):
            update_metadata_index(tmp_path, [Path("signal-0.gwf")], RECORD)
    assert len(descriptors) == 1
    with pytest.raises(OSError, match="Bad file descriptor"):
        os.fstat(descriptors[0])
    assert not list(tmp_path.glob("*.tmp"))


def test_a_rebuild_that_replaced_nothing_reports_the_cause_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / RECORD).write_text(json.dumps(_metadata(4)), encoding="utf-8")

    def _full(*args: Any, **kwargs: Any) -> None:
        raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(os, "replace", _full)
    with pytest.raises(OSError, match="No space left on device"):
        rebuild_truth_indexes(tmp_path)
    assert not (tmp_path / "signal_index.yaml").exists()


def test_a_lock_file_that_is_not_text_is_set_aside(tmp_path: Path) -> None:
    content = b"\xff\xfe\x00 not a digest"
    (tmp_path / "signal_index.yaml.lock").write_bytes(content)
    restore_indexes(tmp_path, lambda file: True)
    assert [file.read_bytes() for file in tmp_path.iterdir() if file.name != "signal_index.yaml.lock"] == [content]


def test_indexes_are_restored_where_files_cannot_be_locked(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(LOCK_MODULE, "fcntl", None)
    (tmp_path / "index.yaml").write_bytes(DAMAGED)
    (tmp_path / RECORD).write_text(json.dumps(_metadata(4)), encoding="utf-8")
    restore_indexes(tmp_path, lambda file: True)
    assert _load(tmp_path / "index.yaml") == {"signal-0.gwf": RECORD}
    assert not (tmp_path / "index.yaml.lock").exists()
