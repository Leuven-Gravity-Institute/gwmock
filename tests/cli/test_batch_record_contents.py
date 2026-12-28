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

"""What a batch record says for inputs that the runs in the other tests do not have."""

from __future__ import annotations

import json
from importlib import metadata as stdlib_metadata
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
from gwmock_noise import SimulationResult

from gwmock.cli.adapter_orchestration import AdapterOrchestrator
from gwmock.cli.simulate_utils import (
    _build_noise_section,
    _build_resolved_config,
    _extract_git_sha_from_direct_url,
    _flatten_to_strings,
    _get_distribution_git_sha,
    _resolve_seed,
    _to_path_string,
    _to_plain_number,
    save_batch_metadata,
)
from gwmock.cli.utils.config import GlobalsConfig, SimulatorConfig
from gwmock.cli.utils.simulation_plan import SimulationBatch
from tests.cli.test_cli_simulate import MockSimulator

pytestmark = pytest.mark.unit


def _batch(**globals_config: Any) -> SimulationBatch:
    return SimulationBatch(
        simulator_name="mock",
        simulator_config=SimulatorConfig(class_="tests.cli.test_cli_simulate.MockSimulator"),
        globals_config=GlobalsConfig(**globals_config),
        batch_index=0,
    )


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (None, []),
        ("H1:STRAIN", ["H1:STRAIN"]),
        (np.array([["H1", "L1"], ["V1", "K1"]]), ["H1", "L1", "V1", "K1"]),
        (["H1", ("L1", [2])], ["H1", "L1", "2"]),
        (3, ["3"]),
    ],
)
def test_expanded_values_become_one_ordered_list_of_strings(value: Any, expected: list[str]) -> None:
    assert _flatten_to_strings(value) == expected


def test_a_path_is_kept_whole_without_a_working_directory() -> None:
    assert _to_path_string(Path("/data/run/signal.gwf"), None) == str(Path("/data/run/signal.gwf"))


@pytest.mark.parametrize(
    ("value", "expected", "kind"),
    [
        (SimpleNamespace(value=np.float64(4.0)), 4, int),
        (np.int64(7), 7, int),
        (7, 7, int),
        (0.25, 0.25, float),
        ("unknown", "unknown", str),
    ],
)
def test_quantities_and_numpy_scalars_become_native_numbers(value: Any, expected: Any, kind: type) -> None:
    number = _to_plain_number(value)
    assert number == expected
    assert type(number) is kind


def test_unreadable_package_metadata_gives_no_commit(monkeypatch: pytest.MonkeyPatch) -> None:
    def _unreadable(name: str) -> None:
        raise OSError("damaged installation")

    monkeypatch.setattr(stdlib_metadata, "distribution", _unreadable)
    assert _get_distribution_git_sha() is None


@pytest.mark.parametrize("direct_url", ["{not json", json.dumps({"vcs_info": {"commit_id": 12}})])
def test_a_direct_url_without_a_usable_commit_gives_none(direct_url: str) -> None:
    assert _extract_git_sha_from_direct_url(direct_url) is None


def test_resolved_values_without_an_orchestration_block_leave_the_config_alone() -> None:
    simulator = SimpleNamespace(resolved_config=lambda: {"noise": {"revision": "abc"}})
    assert _build_resolved_config(simulator, {"simulators": {}}) == (None, True)


def test_the_global_seed_is_recorded_for_a_simulator_without_one() -> None:
    assert _resolve_seed(SimpleNamespace(), _batch(simulator_arguments={"seed": "31"})) == 31


def test_a_noise_run_with_one_psd_per_detector_says_so() -> None:
    simulator = MagicMock(spec=AdapterOrchestrator)
    simulator.metadata = {"orchestration": {"noise": {}}}
    simulator.noise_adapter = SimpleNamespace(backend=MockSimulator)
    simulator.noise_arguments = {"psd_files": {"H1": "h1.txt", "L1": "l1.txt"}}
    batch = SimpleNamespace(simulator_config=SimpleNamespace(noise=object()))
    assert _build_noise_section(simulator, batch)["psd"] == "multiple"


def test_files_a_backend_wrote_itself_are_recorded_by_detector(tmp_path: Path) -> None:
    frames = {name: tmp_path / f"{name}.json" for name in ("H1", "L1")}
    for frame in frames.values():
        frame.write_text("{}", encoding="utf-8")
    batch = _batch(working_directory=str(tmp_path))
    save_batch_metadata(
        MockSimulator(), batch, tmp_path / "metadata", SimulationResult(frames, None), list(frames.values())
    )
    record = json.loads((tmp_path / "metadata" / "mock-0.metadata.json").read_text(encoding="utf-8"))
    assert [(output["path"], output["channels"]) for output in record["outputs"]] == [
        ("H1.json", ["H1:MOCK"]),
        ("L1.json", ["L1:MOCK"]),
    ]


def test_a_file_that_cannot_be_hashed_is_left_out_of_the_hashes(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    written, missing = tmp_path / "written.json", tmp_path / "missing.json"
    written.write_text("{}", encoding="utf-8")
    batch = _batch(working_directory=str(tmp_path), metadata={"embed": False})
    save_batch_metadata(
        MockSimulator(), batch, tmp_path / "metadata", SimulationResult({"H1": written}, None), [written, missing]
    )
    record = json.loads((tmp_path / "metadata" / "mock-0.metadata.json").read_text(encoding="utf-8"))
    assert list(record["file_hashes"]) == ["written.json"]
    assert "Failed to compute hash for missing.json" in caplog.text
