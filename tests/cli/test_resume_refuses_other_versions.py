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

"""A resume must not mix batches written by two releases into one run.

The run fingerprint identifies the configuration, not the code. A run interrupted on one release and
resumed on another kept the batches the first wrote and generated the rest with the second, with no
refusal -- and releases do change what a seeded run draws (the sample count of a fractional-sample
noise chunk, where the draws between gapped segments fall). The checkpoint now records the versions of
the packages that write a run, and a resume under others is refused unless the user says otherwise.
"""

from __future__ import annotations

import inspect
import json
import logging
from importlib.metadata import PackageNotFoundError
from pathlib import Path

import pytest

from gwmock.cli import simulate_utils
from gwmock.cli.simulate_utils import execute_plan, save_batch_metadata
from gwmock.cli.utils import checkpoint
from gwmock.cli.utils.checkpoint import (
    RUN_PACKAGES,
    ForeignCheckpointError,
    package_versions,
    require_matching_versions,
)
from gwmock.cli.utils.config import GlobalsConfig, SimulatorConfig, SimulatorOutputConfig
from gwmock.cli.utils.simulation_plan import SimulationBatch, SimulationPlan

pytestmark = pytest.mark.unit


def _plan(checkpoint_directory: Path, batches: int = 3) -> SimulationPlan:
    plan = SimulationPlan(checkpoint_directory=checkpoint_directory)
    for index in range(batches):
        plan.add_batch(
            SimulationBatch(
                simulator_name="mock",
                simulator_config=SimulatorConfig(
                    class_="tests.cli.test_cli_simulate.MockSimulator",
                    arguments={"seed": 42},
                    output=SimulatorOutputConfig(file_name=f"batch_{index}.json"),
                ),
                globals_config=GlobalsConfig(),
                batch_index=index,
            )
        )
    return plan


@pytest.fixture
def interrupted_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """A run interrupted on its last batch, leaving a checkpoint written by the real code."""
    paths = {
        "output": tmp_path / "output",
        "metadata": tmp_path / "metadata",
        "checkpoints": tmp_path / "checkpoints",
    }
    record_module = inspect.getmodule(save_batch_metadata)
    real_save = record_module.save_metadata_record

    def _fail_on_the_last_batch(*args, **kwargs):
        record = args[0] if args else kwargs.get("record")
        if "mock-2" in str(kwargs.get("metadata_file", "")) or "mock-2" in str(record):
            raise RuntimeError("interrupted")
        return real_save(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(record_module, "save_metadata_record", _fail_on_the_last_batch)
        with pytest.raises(RuntimeError, match="interrupted"):
            execute_plan(_plan(paths["checkpoints"]), paths["output"], paths["metadata"], overwrite=True)
    saved = json.loads((paths["checkpoints"] / "simulation.checkpoint.json").read_text())
    assert saved["completed_batch_indices"], "the interrupted run left no completed batches to skip"
    return paths


def _resume(paths: dict[str, Path], **kwargs) -> None:
    execute_plan(_plan(paths["checkpoints"]), paths["output"], paths["metadata"], overwrite=True, **kwargs)


def _newer_noise(monkeypatch: pytest.MonkeyPatch) -> dict[str, str | None]:
    """Make the resume run under a different gwmock-noise from the one that wrote the checkpoint."""
    newer = {**package_versions(), "gwmock-noise": "999.0.0"}
    monkeypatch.setattr(simulate_utils, "package_versions", lambda: dict(newer))
    return newer


def test_the_checkpoint_records_the_versions_that_wrote_it(interrupted_run):
    saved = json.loads((interrupted_run["checkpoints"] / "simulation.checkpoint.json").read_text())
    assert saved["package_versions"] == package_versions()
    assert set(saved["package_versions"]) == set(RUN_PACKAGES)


def test_a_resume_under_the_same_versions_completes(interrupted_run):
    _resume(interrupted_run)
    assert sorted(path.name for path in interrupted_run["output"].iterdir()) == [
        "batch_0.json",
        "batch_1.json",
        "batch_2.json",
    ]


def test_a_resume_under_another_version_is_refused_naming_both(interrupted_run, monkeypatch):
    """Fails on the code before the fix by not raising: the resume keeps the old batches."""
    old = package_versions()["gwmock-noise"]
    checkpoint_file = interrupted_run["checkpoints"] / "simulation.checkpoint.json"
    before = checkpoint_file.read_bytes()
    _newer_noise(monkeypatch)
    with pytest.raises(ForeignCheckpointError) as refusal:
        _resume(interrupted_run)
    assert f"gwmock-noise {old} -> 999.0.0" in str(refusal.value)
    assert "--allow-version-change" in str(refusal.value)
    # Refused before any batch ran: the checkpoint is as the interrupted run left it.
    assert checkpoint_file.read_bytes() == before


def test_allow_version_change_resumes_and_says_so(interrupted_run, monkeypatch, caplog):
    _newer_noise(monkeypatch)
    with caplog.at_level(logging.WARNING, logger="gwmock"):
        _resume(interrupted_run, allow_version_change=True)
    assert (interrupted_run["output"] / "batch_2.json").exists()
    assert any(
        "--allow-version-change" in record.getMessage() and "999.0.0" in record.getMessage()
        for record in caplog.records
    )


def test_a_checkpoint_recording_no_versions_is_refused(interrupted_run):
    """One written by a gwmock that did not record versions is from an older release than this one."""
    checkpoint_file = interrupted_run["checkpoints"] / "simulation.checkpoint.json"
    saved = json.loads(checkpoint_file.read_text())
    del saved["package_versions"]
    checkpoint_file.write_text(json.dumps(saved))
    with pytest.raises(ForeignCheckpointError, match="records no package versions"):
        _resume(interrupted_run)


def test_a_checkpoint_whose_batches_are_all_gone_is_regenerated_under_another_version(interrupted_run, monkeypatch):
    """With every checkpointed output and metadata file gone, nothing the old version wrote is kept.

    Reconciliation regenerates every batch, so the run is wholly this version's and is not refused.
    """
    for directory in (interrupted_run["output"], interrupted_run["metadata"]):
        for path in directory.iterdir():
            path.unlink()
    _newer_noise(monkeypatch)
    _resume(interrupted_run)
    assert sorted(path.name for path in interrupted_run["output"].iterdir()) == [
        "batch_0.json",
        "batch_1.json",
        "batch_2.json",
    ]


def test_ignore_checkpoint_still_starts_fresh_under_another_version(interrupted_run, monkeypatch):
    _newer_noise(monkeypatch)
    _resume(interrupted_run, ignore_checkpoint=True)
    assert (interrupted_run["output"] / "batch_2.json").exists()


def test_a_package_that_is_not_installed_is_recorded_as_none(monkeypatch):
    def fake_version(package: str) -> str:
        if package == "gwmock-pop":
            raise PackageNotFoundError(package)
        return "1.0.0"

    monkeypatch.setattr(checkpoint, "version", fake_version)
    assert package_versions() == {**dict.fromkeys(RUN_PACKAGES, "1.0.0"), "gwmock-pop": None}


class TestRequireMatchingVersions:
    def test_matching_versions_pass(self):
        versions = dict.fromkeys(RUN_PACKAGES, "1.0.0")
        require_matching_versions(versions, versions, "ckpt.json")

    def test_every_differing_package_is_named(self):
        saved = dict.fromkeys(RUN_PACKAGES, "1.0.0")
        current = {**saved, "gwmock": "1.1.0", "gwmock-signal": None}
        with pytest.raises(ForeignCheckpointError) as refusal:
            require_matching_versions(saved, current, "ckpt.json")
        assert "gwmock 1.0.0 -> 1.1.0" in str(refusal.value)
        assert "gwmock-signal 1.0.0 -> None" in str(refusal.value)
        assert "gwmock-noise" not in str(refusal.value)

    @pytest.mark.parametrize("saved", [None, {}])
    def test_no_recorded_versions_are_refused(self, saved):
        with pytest.raises(ForeignCheckpointError, match="records no package versions"):
            require_matching_versions(saved, dict.fromkeys(RUN_PACKAGES, "1.0.0"), "ckpt.json")
