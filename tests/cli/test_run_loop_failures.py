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

"""What the run loop refuses, reports or starts again when a batch or a checkpoint is not as it expects."""

from __future__ import annotations

import json
import signal
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import Mock

import pytest
from gwmock_noise import SimulationResult

from gwmock.cli import simulate_utils
from gwmock.cli.adapter_orchestration import AdapterOrchestrationResult
from gwmock.cli.simulate_utils import (
    execute_plan,
    process_batch,
    reconcile_completed_batches,
    restore_batch_state,
    setup_signal_handlers,
    validate_plan,
)
from gwmock.cli.utils.checkpoint import CheckpointManager
from gwmock.cli.utils.config import GlobalsConfig, OrchestrationConfig, SimulatorConfig, SimulatorOutputConfig
from gwmock.cli.utils.simulation_plan import SimulationBatch, SimulationPlan
from gwmock.utils.errors import DeterministicRefusalError
from tests.cli.test_cli_simulate import MockSimulator

pytestmark = pytest.mark.unit


def _batch(index: int = 0, **changes: Any) -> SimulationBatch:
    values = {
        "simulator_name": "mock",
        "simulator_config": SimulatorConfig(
            class_="tests.cli.test_cli_simulate.MockSimulator",
            output=SimulatorOutputConfig(file_name=f"batch_{index}.json"),
        ),
        "globals_config": GlobalsConfig(),
        "batch_index": index,
    }
    return SimulationBatch(**(values | changes))


def _plan(checkpoints: Path | None, *batches: SimulationBatch) -> SimulationPlan:
    plan = SimulationPlan(checkpoint_directory=checkpoints)
    for batch in batches:
        plan.add_batch(batch)
    return plan


def _stream(file_name: str) -> SimpleNamespace:
    return SimpleNamespace(output=SimpleNamespace(file_name=file_name))


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"simulator_name": ""}, "empty simulator name"),
        ({"batch_index": -1}, "Batch -1 has invalid index"),
        (
            {"simulator_config": OrchestrationConfig.model_construct(signal=_stream(""), noise=None)},
            "missing signal output file_name",
        ),
        (
            {"simulator_config": OrchestrationConfig.model_construct(signal=None, noise=_stream(""))},
            "missing noise output file_name",
        ),
    ],
    ids=["name", "index", "signal", "noise"],
)
def test_a_plan_with_an_incomplete_batch_is_refused(changes: dict[str, Any], message: str) -> None:
    batch = _batch()
    for name, value in changes.items():
        setattr(batch, name, value)  # afterwards, since a batch made with some of these is refused already
    with pytest.raises(ValueError, match=message):
        validate_plan(_plan(None, batch))


@pytest.mark.parametrize("source", ["record", "checkpoint"])
def test_a_state_that_cannot_be_read_is_reported_as_a_read_failure(source: str) -> None:
    class _Unreadable:
        counter = 0
        state = property(lambda self: {}, lambda self, value: self._fail())

        def _fail(self) -> None:
            raise FileNotFoundError("the state's file is gone")

    if source == "record":
        arguments: dict[str, Any] = {"batch": _batch(pre_batch_state={"counter": 0})}
    else:
        arguments = {"batch": _batch(), "last_simulator_state": {"counter": 0}}
    with pytest.raises(FileNotFoundError, match="the state's file is gone"):
        restore_batch_state(_Unreadable(), **arguments)


def test_adapter_results_need_an_orchestration_batch(tmp_path: Path) -> None:
    with pytest.raises(DeterministicRefusalError, match="require an OrchestrationConfig batch"):
        process_batch(MockSimulator(), AdapterOrchestrationResult(None, None), _batch(), tmp_path, overwrite=False)


def test_files_a_backend_wrote_itself_are_the_batch_s_files(tmp_path: Path) -> None:
    frame = tmp_path / "H1.gwf"
    frame.touch()
    result = SimulationResult({"H1": frame}, None)
    assert process_batch(MockSimulator(), result, _batch(), tmp_path, overwrite=False) == [frame]


@pytest.mark.parametrize("wrapped", [False, True], ids=["backend", "adapter"])
def test_files_a_backend_reports_but_did_not_write_stop_the_batch(tmp_path: Path, wrapped: bool) -> None:
    result: Any = SimulationResult({"H1": tmp_path / "H1.gwf"}, None)
    batch = _batch()
    if wrapped:
        result = AdapterOrchestrationResult(None, result)
        batch = _batch(simulator_config=OrchestrationConfig.model_construct(signal=None, noise=_stream("n.gwf")))
    with pytest.raises(FileNotFoundError, match=r"do not exist: .*H1\.gwf"):
        process_batch(MockSimulator(), result, batch, tmp_path, overwrite=False)


def test_a_file_name_for_each_detector_gives_one_file_each(tmp_path: Path) -> None:
    simulator = SimpleNamespace(counter=0, detectors=["H1", "L1"], save_data=lambda **kwargs: None)
    config = SimulatorConfig(class_="Mock", output=SimulatorOutputConfig(file_name="{{ detectors }}.json"))
    files = process_batch(simulator, 1, _batch(simulator_config=config), tmp_path, overwrite=False)
    assert files == [tmp_path / "H1.json", tmp_path / "L1.json"]


def test_an_interrupted_run_removes_its_backup_files(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    at_exit: list[Callable[[], None]] = []
    handled: list[int] = []
    monkeypatch.setattr("atexit.register", at_exit.append)
    monkeypatch.setattr("signal.signal", lambda number, handler: handled.append(number))
    setup_signal_handlers([tmp_path])
    assert handled == [signal.SIGINT, signal.SIGTERM]

    backup, checkpoint, undeletable = tmp_path / "a.bak", tmp_path / "a.json", tmp_path / "b.bak"
    backup.touch()
    checkpoint.touch()
    undeletable.mkdir()
    at_exit[0]()
    assert not backup.exists()
    assert checkpoint.exists()
    assert "Failed to clean up backup file" in caplog.text


@pytest.mark.parametrize(
    ("record", "kept"),
    [("{not json", set()), ("{}", {0}), ('{"outputs": [{"kind": "signal"}]}', {0})],
    ids=["damaged", "no outputs", "output without a path"],
)
def test_a_completed_batch_is_kept_unless_its_record_is_damaged(tmp_path: Path, record: str, kept: set[int]) -> None:
    (tmp_path / "mock-0.metadata.json").write_text(record, encoding="utf-8")
    assert reconcile_completed_batches(_plan(None, _batch()), tmp_path, {0}) == kept


def test_a_completed_batch_the_plan_does_not_have_is_dropped_with_those_after_it(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    for index in (0, 2):
        (tmp_path / f"mock-{index}.metadata.json").write_text("{}", encoding="utf-8")
    assert reconcile_completed_batches(_plan(None, _batch(0), _batch(2)), tmp_path, {0, 1, 2}) == {0}
    assert "Checkpoint references unknown batch 1" in caplog.text


def test_a_start_marked_by_another_configuration_is_forgotten_once_its_files_are_gone(tmp_path: Path) -> None:
    CheckpointManager(tmp_path / "checkpoints").mark_started("another configuration", {}, [tmp_path / "gone.gwf"])
    execute_plan(_plan(tmp_path / "checkpoints", _batch()), tmp_path / "output", tmp_path / "metadata", overwrite=False)
    assert json.loads((tmp_path / "output" / "batch_0.json").read_text(encoding="utf-8"))["counter"] == 0


def test_a_part_with_overwrite_and_no_earlier_record_only_names_its_files(tmp_path: Path) -> None:
    frame, record = tmp_path / "frame.gwf", tmp_path / "mock-0.metadata.json"
    frame.write_text("another run's", encoding="utf-8")
    record.write_text("{}", encoding="utf-8")
    saved: list[list[Path]] = []
    first = simulate_utils._FirstFiles([str(frame.absolute())], [record], saved.append, recorded=False, overwrite=True)
    first.prepare([frame])
    assert record.exists()
    assert frame.read_text(encoding="utf-8") == "another run's"
    assert saved == []


def test_a_retry_count_that_allows_no_attempt_is_an_error():
    """Returning nothing would pass for the result of a batch that never ran."""
    batch = Mock()
    with pytest.raises(RuntimeError, match="Unexpected retry failure"):
        simulate_utils.retry_with_backoff(batch, max_retries=-1)
    batch.assert_not_called()
