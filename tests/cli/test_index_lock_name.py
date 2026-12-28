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

"""The truth-index sidecar is named in one place, so the lock and the recorded digest share a file.

Each index is updated under an exclusive lock on a sidecar, and the writer records the digest of the
index it committed in that same sidecar; seal refuses the sidecar by a pattern built from
``INDEX_LOCK_SUFFIX``. If a writer named the sidecar itself, a change of the suffix would leave the
lock on one file and the digest in another, and seal would stop refusing the file the digest is in.
These tests change the suffix and require every writer to record into the file the lock taker locks.
"""

from __future__ import annotations

import hashlib
import inspect
import json
from pathlib import Path
from typing import Any

import pytest

from gwmock.cli.simulate_utils import (
    _exclusive_index_lock,
    _index_lock_file,
    rebuild_signal_index,
    update_signal_index,
)

LOCK_MODULE = inspect.getmodule(_exclusive_index_lock)

SUFFIX = ".guard"


def _batch(events: list[tuple[int, float]]) -> dict[str, Any]:
    return {
        "signal": {"injections": [{"event_id": e, "parameters": {"coa_time": t, "mass_1": 30.0}} for e, t in events]},
        "outputs": [{"kind": "signal", "path": "signal/signal-0.gwf"}],
    }


@pytest.fixture
def locked(monkeypatch: pytest.MonkeyPatch) -> list[Path]:
    """Change the suffix, and collect the sidecars the lock taker locks."""
    monkeypatch.setattr(inspect.getmodule(_index_lock_file), "INDEX_LOCK_SUFFIX", SUFFIX)
    seen: list[Path] = []
    align = LOCK_MODULE._align_lock_mode

    def spy(lock_file: Path, index_file: Path) -> None:
        seen.append(lock_file)
        align(lock_file, index_file)

    monkeypatch.setattr(LOCK_MODULE, "_align_lock_mode", spy)
    return seen


def _assert_recorded_beside_the_lock(directory: Path, locked: list[Path]) -> None:
    index_file = directory / "signal_index.yaml"
    sidecar = directory / f"signal_index.yaml{SUFFIX}"
    assert locked, "the lock taker locked nothing"
    assert set(locked) == {sidecar}, locked
    assert sidecar.read_text(encoding="utf-8").strip() == hashlib.sha256(index_file.read_bytes()).hexdigest()
    assert sorted(p.name for p in directory.iterdir() if p.name.startswith("signal_index.yaml")) == [
        "signal_index.yaml",
        f"signal_index.yaml{SUFFIX}",
    ]


@pytest.mark.skipif(LOCK_MODULE.fcntl is None, reason="the index is locked only where fcntl exists")
def test_an_update_records_its_digest_in_the_sidecar_it_locks(tmp_path: Path, locked: list[Path]) -> None:
    metadata = _batch([(11, 111.0)])
    (tmp_path / "orchestration-0.metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    update_signal_index(tmp_path, metadata, "orchestration-0.metadata.json")
    _assert_recorded_beside_the_lock(tmp_path, locked)


@pytest.mark.skipif(LOCK_MODULE.fcntl is None, reason="the index is locked only where fcntl exists")
def test_a_rebuild_records_its_digest_in_the_sidecar_it_locks(tmp_path: Path, locked: list[Path]) -> None:
    (tmp_path / "orchestration-0.metadata.json").write_text(json.dumps(_batch([(11, 111.0)])), encoding="utf-8")
    rebuild_signal_index(tmp_path)
    _assert_recorded_beside_the_lock(tmp_path, locked)
