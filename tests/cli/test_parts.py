"""One signal stream split into parts that run as separate jobs, and added up again.

``gwmock simulate --part k/n`` generates one block of a stream's segments, and ``gwmock merge --parts`` puts the
blocks together. The reference throughout is the same configuration run whole, with real waveforms: the split must
give its frames back to the rounding of the additions, with signals that cross frame boundaries and frames that hold none.
"""

from __future__ import annotations

import copy
import csv
import itertools
import json
import re
import shutil
import subprocess
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import typer
import yaml
from gwmock_data.io import read_hdf5
from typer.testing import CliRunner

from gwmock.cli import simulate_utils
from gwmock.cli.adapter_orchestration import AdapterOrchestrator
from gwmock.cli.batch import _batch_command_impl
from gwmock.cli.main import app
from gwmock.cli.utils.config import Config, PopulationPart
from gwmock.cli.utils.parts import (
    _stream_directory,
    config_for_part,
    load_split_stream,
    parse_part,
)
from gwmock.cli.utils.simulation_plan import _dedupe_metadata_files_prefer_json
from gwmock.simulator.base import Simulator
from gwmock.strain_schema import read_run_metadata
from tests.cli.test_continuous_wave_orchestration import _config as continuous_wave_config

_START = 1577491296
_DURATION = 8
_SEGMENTS = 6
#: Seconds after the run's start. The first two merge just after a boundary, so their inspirals begin in the
#: frame before; the third and fourth overlap; none reaches the last frame. The event long before the run and
#: the one after it reach no part.
_COALESCENCES = (-500.0, 8.4, 16.3, 28.0, 28.7, 900.0)
_IN_THE_RUN = 4


def _population(path: Path, coalescences: tuple[float, ...] = _COALESCENCES) -> None:
    rows = [
        {
            "detector_frame_mass_1": 30.0 + index,
            "detector_frame_mass_2": 25.0,
            "coa_time": _START + offset,
            "distance": 400.0 + 50 * index,
            "declination": 0.3,
            "right_ascension": 1.1 + index,
            "polarization_angle": 0.2,
            "inclination": 0.5,
        }
        for index, offset in enumerate(coalescences)
    ]
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _config(tag: str = "run") -> dict[str, Any]:
    return {
        "globals": {
            "working-directory": ".",
            "output-directory": f"output-{tag}",
            "metadata-directory": f"metadata-{tag}",
            "simulator-arguments": {
                "seed": 7,
                "sampling-frequency": 1024,
                "duration": _DURATION,
                "total-duration": _DURATION * _SEGMENTS,
                "start-time": _START,
            },
        },
        "orchestration": {
            "population": {
                "backend": "FilePopulationLoader",
                "source-type": "bbh",
                "arguments": {"path": "population.csv"},
            },
            "signal": {
                "detectors": ["E1", "E2"],
                "waveform-model": "IMRPhenomD",
                "minimum-frequency": 20,
                "output": {
                    "file_name": "{{ detectors }}-{{ start_time }}-{{ duration }}.hdf5",
                    "output_directory": "signal",
                    "arguments": {"channel": "{{ detectors }}:STRAIN"},
                },
            },
        },
    }


def _noise_orchestration() -> dict[str, Any]:
    return {
        "noise": {
            "arguments": {"detectors": ["E1"], "psd_file": "ET_10_full_cryo_psd"},
            "output": {"file_name": "noise.hdf5", "output_directory": "noise"},
        }
    }


def _run(*arguments: str) -> None:
    result = CliRunner().invoke(app, list(arguments))
    assert result.exit_code == 0, f"{arguments}: {result.output}\n{result.exception!r}"


def _fails(caplog: pytest.LogCaptureFixture, *arguments: str) -> str:
    caplog.clear()
    result = CliRunner().invoke(app, list(arguments))
    assert result.exit_code != 0
    return " ".join([result.output, repr(result.exception), caplog.text])


def _write(name: str, config: dict[str, Any]) -> str:
    Path(name).write_text(yaml.safe_dump(config, sort_keys=False))
    return name


def _strain(directory: Path) -> dict[str, np.ndarray]:
    """Every channel of every frame, by ``<file>:<channel>``."""
    return {
        f"{path.name}:{channel}": np.asarray(series)
        for path in sorted(directory.glob("*.hdf5"))
        for channel, series in read_hdf5(path).items()
    }


def _assert_same_frames(directory: Path, reference: dict[str, np.ndarray]) -> None:
    """Every sample equal to the rounding of the additions, for events added in another order."""
    frames = _strain(directory)
    assert frames.keys() == reference.keys()
    peak = max(np.abs(strain).max() for strain in reference.values())
    for name, expected in reference.items():
        difference = np.abs(frames[name] - expected).max()
        assert difference <= _IN_THE_RUN * np.finfo(float).eps * peak, name
        np.testing.assert_array_equal(frames[name] == 0.0, expected == 0.0, err_msg=name)


def _part_records(metadata: Path) -> dict[str, list[dict[str, Any]]]:
    return {
        directory.name: sorted(
            (json.loads(file.read_text()) for file in directory.glob("*.metadata.json")),
            key=lambda record: record["batch_index"],
        )
        for directory in sorted((metadata / "parts").iterdir())
    }


@pytest.fixture(scope="module")
def runs(tmp_path_factory) -> Path:
    """A directory holding the run made whole, and the same run made in three parts, not yet added up."""
    directory = tmp_path_factory.mktemp("parts")
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(directory)
        _population(Path("population.csv"))
        _run("simulate", _write("whole.yaml", _config("whole")))
        split = _write("split.yaml", _config("split"))
        for index in (3, 1, 2):  # in any order
            _run("simulate", split, "--part", f"{index}/3")
    return directory


@pytest.fixture
def workspace(runs, tmp_path, monkeypatch) -> Path:
    """A copy of :func:`runs` that a test may change, as the current directory."""
    shutil.copytree(runs, tmp_path, dirs_exist_ok=True)
    monkeypatch.chdir(tmp_path)
    return tmp_path


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_the_parts_added_up_are_the_whole_run(workspace):
    reference = _strain(Path("output-whole/signal"))
    assert len(reference) == 2 * _SEGMENTS
    assert sum(np.any(strain) for strain in reference.values()) >= 6  # the comparison has signals to compare

    _run("merge", "--parts", "metadata-split")

    _assert_same_frames(Path("output-split/signal"), reference)


@pytest.mark.requires_lalsuite
def test_each_frame_is_written_by_one_part_with_the_events_in_it(workspace):
    records = _part_records(Path("metadata-split"))
    assert list(records) == ["0001-of-0003", "0002-of-0003", "0003-of-0003"]
    whole = [json.loads(Path(f"metadata-whole/orchestration-{k}.metadata.json").read_text()) for k in range(_SEGMENTS)]
    segments = []
    for part in records.values():
        assert [record["population"]["part"]["last"] for record in part] == [False] * (len(part) - 1) + [True]
        for record in part:
            segment = record["population"]["part"]["segment"]
            segments.append(segment)
            assert record["signal"]["injections"] == whole[segment]["signal"]["injections"]
    assert segments == list(range(_SEGMENTS))
    events = {event["event_id"] for record in whole for event in record["signal"]["injections"]}
    assert events == set(range(1, _IN_THE_RUN + 1))  # places in the catalogue


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_a_merged_frame_s_record_names_the_parts_it_is_made_of(workspace):
    _run("merge", "--parts", "metadata-split", "--output-dir", "together")

    record = yaml.safe_load(Path(f"together/E1-{_START}-{_DURATION}.metadata.yaml").read_text())
    parts = [source["population"]["part"]["index"] for source in record["source_files"].values()]
    assert parts == sorted(set(parts))
    assert not list(Path("output-split/signal").glob("*.hdf5"))


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_a_part_for_every_frame(workspace):
    config = _write("many.yaml", _config("many"))
    for index in range(1, _SEGMENTS + 1):
        _run("simulate", config, "--part", f"{index}/{_SEGMENTS}")

    assert [len(part) for part in _part_records(Path("metadata-many")).values()] == [1] * _SEGMENTS
    _run("merge", "--parts", "metadata-many")
    _assert_same_frames(Path("output-many/signal"), _strain(Path("output-whole/signal")))


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_parts_of_a_run_that_generates_events_in_batches(tmp_path, monkeypatch):
    """A part generates the signals under way at its start in a batch of other events than the whole run does."""
    pytest.importorskip("ripplegw", reason="the [jax] extra is not installed")
    monkeypatch.chdir(tmp_path)
    _population(Path("population.csv"), (6.0, 8.4))  # the second is under way in both frames
    for tag in ("whole", "split"):
        config = _config(tag)
        config["globals"]["simulator-arguments"]["total-duration"] = 2 * _DURATION
        config["orchestration"]["signal"].update({"execution": "batched", "waveform-backend": "ripple"})
        _write(f"{tag}.yaml", config)
    _run("simulate", "whole.yaml")
    for index in (1, 2):
        _run("simulate", "split.yaml", "--part", f"{index}/2")
    records = [record for part in _part_records(Path("metadata-split")).values() for record in part]
    assert [record["population"]["part"]["segment"] for record in records] == [0, 1]
    _run("merge", "--parts", "metadata-split")
    frames, reference = _strain(Path("output-split/signal")), _strain(Path("output-whole/signal"))
    assert frames.keys() == reference.keys()
    peak = max(np.abs(strain).max() for strain in reference.values())
    for name, expected in reference.items():
        np.testing.assert_allclose(frames[name], expected, rtol=0.0, atol=1e-3 * peak, err_msg=name)


def test_more_parts_than_frames_are_refused_before_anything_is_written(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    _population(Path("population.csv"))
    config = _config()
    config["batch"] = {"job-name": "many", "chunks": {"enabled": True, "n-chunks": _SEGMENTS + 1}}
    file = _write("many.yaml", config)
    message = "6 segment(s), so it cannot be split into 7 parts"
    assert message in " ".join(_fails(caplog, "simulate", file, "--part", "1/7").split())
    with pytest.raises(ValueError, match=re.escape(message)):
        _batch(Path(file))
    assert sorted(str(path) for path in Path().rglob("*") if path.is_file()) == ["many.yaml", "population.csv"]


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_long_signals_under_way_at_the_start_are_shared_out(tmp_path, monkeypatch):
    """Two signals of half a minute that began before the run, and six of a second, in three parts."""
    monkeypatch.chdir(tmp_path)
    _population(Path("population.csv"), (6.0, 7.0, 10.0, 18.0, 26.0, 30.0, 34.0, 42.0))
    with Path("population.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows[:2]:
        row["detector_frame_mass_1"], row["detector_frame_mass_2"] = "4.0", "3.5"
    with Path("population.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    _run("simulate", _write("whole.yaml", _config("whole")))
    split = _write("split.yaml", _config("split"))
    for index in (1, 2, 3):
        _run("simulate", split, "--part", f"{index}/3")

    parts = _part_records(Path("metadata-split")).values()
    assert [len(part) for part in parts] == [2, 1, 3]  # 66, 32 and 65 s of signal and frames
    assert len({part[0]["population"]["part"]["split_sha256"] for part in parts}) == 1
    _run("merge", "--parts", "metadata-split")
    frames, reference = _strain(Path("output-split/signal")), _strain(Path("output-whole/signal"))
    assert frames.keys() == reference.keys()
    peak = max(np.abs(strain).max() for strain in reference.values())
    for name, expected in reference.items():
        np.testing.assert_allclose(frames[name], expected, rtol=0.0, atol=len(rows) * np.finfo(float).eps * peak)


def _as_of_the_old_split(part: Path) -> None:
    """Rewrite a part's records as a version that divided the events among the parts wrote them."""
    for file in part.glob("*.metadata.json"):
        text, found = re.subn(r'"split_sha256": "[0-9a-f]{64}"', '"split_sha256": null', file.read_text())
        assert found
        file.write_text(text)


@pytest.mark.requires_lalsuite
def test_parts_of_the_old_split_are_not_added_to_those_of_the_new(workspace, caplog):
    _as_of_the_old_split(Path("metadata-split/parts/0002-of-0003"))
    message = _fails(caplog, "merge", "--parts", "metadata-split")
    assert "divide the run differently" in message
    assert not list(Path("output-split/signal").glob("*.hdf5"))


@pytest.mark.requires_lalsuite
def test_a_part_of_the_old_split_is_not_continued(workspace, monkeypatch, caplog):
    """Also when the change of version itself was allowed."""
    config = _write("old.yaml", _config("old"))
    save = simulate_utils.save_batch_metadata

    def stop_after_one(simulator, batch, *arguments, **keywords):
        if list(Path("metadata-old").glob("parts/*/*.metadata.json")):
            raise _Stopped
        return save(simulator, batch, *arguments, **keywords)

    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "save_batch_metadata", stop_after_one)
        patch.setattr(AdapterOrchestrator, "state", Simulator.state)  # as before parts named their split
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", config, "--part", "1/3"], catch_exceptions=False)

    before = {path: path.read_bytes() for path in Path("metadata-old").glob("**/*") if path.is_file()}
    message = _fails(caplog, "simulate", config, "--part", "1/3", "--allow-version-change")
    assert "--ignore-checkpoint" in message
    assert "divided the run among the parts differently" in " ".join(message.replace("\\n", " ").split())
    assert before == {path: path.read_bytes() for path in Path("metadata-old").glob("**/*") if path.is_file()}
    _run("simulate", config, "--part", "1/3", "--overwrite", "--ignore-checkpoint")  # what the message advises


class _Stopped(BaseException):
    """The process is killed here."""


def _stop(*_arguments: Any, **_keywords: Any) -> None:
    raise _Stopped


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_an_interrupted_part_resumes_on_its_own(workspace, monkeypatch):
    """Stopped with a signal still to be carried into the next frame, while another part is unfinished too."""
    config = _write("stopped.yaml", _config("stopped"))
    save = simulate_utils.save_batch_metadata

    def stop_after_one(simulator, batch, *arguments, **keywords):
        if stop_after_one.saved == 1:
            raise _Stopped
        stop_after_one.saved += 1
        return save(simulator, batch, *arguments, **keywords)

    for index in (1, 2):
        stop_after_one.saved = 0
        with monkeypatch.context() as patch:
            patch.setattr(simulate_utils, "save_batch_metadata", stop_after_one)
            with pytest.raises(_Stopped):
                CliRunner().invoke(app, ["simulate", config, "--part", f"{index}/2"], catch_exceptions=False)
    checkpoints = sorted(path.parent.name for path in Path(".gwmock_checkpoints/parts").glob("*/*.json"))
    assert set(checkpoints) == {"0001-of-0002", "0002-of-0002"}
    with pytest.raises(ValueError, match="has not finished"):
        load_split_stream(Path("metadata-stopped"))

    generated: list[int] = []
    with monkeypatch.context() as patch:
        patch.setattr(
            simulate_utils,
            "save_batch_metadata",
            lambda simulator, batch, *a, **k: (generated.append(batch.batch_index), save(simulator, batch, *a, **k)),
        )
        for index in (1, 2):
            _run("simulate", config, "--part", f"{index}/2")
    assert len(generated) == _SEGMENTS - 2  # the two frames written before the stops are not written again
    _run("merge", "--parts", "metadata-stopped")
    _assert_same_frames(Path("output-stopped/signal"), _strain(Path("output-whole/signal")))


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("step", ["save_batch_metadata", "_checkpoint"])
def test_a_part_stopped_in_its_first_frame_starts_again_by_itself(workspace, monkeypatch, step):
    """Stopped once the frame is written and its record is not, or once both are and the checkpoint is not."""
    config = _write("first.yaml", _config("first"))

    with monkeypatch.context() as patch:
        if step == "_checkpoint":
            patch.setattr(simulate_utils.CheckpointManager, "save_checkpoint", _stop)
        else:
            patch.setattr(simulate_utils, step, _stop)
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", config, "--part", "1/3"], catch_exceptions=False)
    assert list(Path("output-first/signal/parts/0001-of-0003").glob("*.hdf5"))

    for index in (1, 2, 3):
        _run("simulate", config, "--part", f"{index}/3")
    _run("merge", "--parts", "metadata-first")
    _assert_same_frames(Path("output-first/signal"), _strain(Path("output-whole/signal")))


@pytest.mark.requires_lalsuite
def test_a_finished_part_is_not_replaced_unless_asked(workspace, monkeypatch, caplog):
    """Neither a refused run nor one that was asked to and stopped at once lets the next run through."""
    for _ in range(2):
        assert "already exists" in _fails(caplog, "simulate", "split.yaml", "--part", "1/3")
    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "process_batch", _stop)
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", "split.yaml", "--part", "1/3", "--overwrite"], catch_exceptions=False)
    assert "already exists" in _fails(caplog, "simulate", "split.yaml", "--part", "1/3")
    _run("simulate", "split.yaml", "--part", "1/3", "--overwrite")


@pytest.mark.requires_lalsuite
def test_a_part_that_failed_at_once_can_be_run_with_a_corrected_configuration(workspace, monkeypatch):
    config = _config("corrected")
    config["orchestration"]["signal"]["minimum-frequency"] = 25
    file = _write("corrected.yaml", config)
    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "process_batch", _stop)
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", file, "--part", "1/3"], catch_exceptions=False)
    _run("simulate", _write("corrected.yaml", _config("corrected")), "--part", "1/3")


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("step", ["save_batch_metadata", "_checkpoint"])
def test_two_configurations_do_not_mix_in_one_part(workspace, monkeypatch, caplog, step):
    """The first stops with a frame written; the second would write files of other names beside it."""
    owner = simulate_utils.CheckpointManager if step == "_checkpoint" else simulate_utils
    with monkeypatch.context() as patch:
        patch.setattr(owner, "save_checkpoint" if step == "_checkpoint" else step, _stop)
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", _write("a.yaml", _config("mixed")), "--part", "1/3"])
    config = _config("mixed")
    config["orchestration"]["signal"]["output"]["file_name"] = "other-{{ detectors }}-{{ start_time }}.hdf5"
    before = {path: path.read_bytes() for path in Path().glob("*-mixed/**/*") if path.is_file()}
    assert "configuration" in _fails(caplog, "simulate", _write("b.yaml", config), "--part", "1/3")
    assert before == {path: path.read_bytes() for path in Path().glob("*-mixed/**/*") if path.is_file()}


@pytest.mark.requires_lalsuite
def test_a_finished_part_is_not_joined_by_files_of_another_name(workspace, caplog):
    config = _config("split")
    config["orchestration"]["signal"]["output"]["file_name"] = "other-{{ detectors }}-{{ start_time }}.hdf5"
    assert "already exists" in _fails(caplog, "simulate", _write("other.yaml", config), "--part", "1/3")
    assert not list(Path("output-split").rglob("other-*"))


@pytest.mark.requires_lalsuite
def test_a_file_the_part_did_not_write_is_not_replaced_when_it_starts_again(workspace, monkeypatch, caplog):
    """Put where the first frame goes, after the part was stopped before writing it."""
    config = _write("own.yaml", _config("own"))
    frames = Path("output-own/signal/parts/0001-of-0003")
    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "process_batch", _stop)
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", config, "--part", "1/3"], catch_exceptions=False)
    first = _part_records(Path("metadata-split"))["0001-of-0003"][0]["outputs"][0]["path"]
    frames.mkdir(parents=True, exist_ok=True)
    (frames / Path(first).name).write_bytes(b"not a frame")
    assert "already exists" in _fails(caplog, "simulate", config, "--part", "1/3")
    assert (frames / Path(first).name).read_bytes() == b"not a frame"


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_files_found_when_a_part_starts_again_are_moved_aside(workspace, monkeypatch):
    """The part stopped after it named its first files, and before it wrote them; someone else then did."""
    config = _write("aside.yaml", _config("aside"))
    with monkeypatch.context() as patch:
        patch.setattr(AdapterOrchestrator, "_save_data", _stop)
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", config, "--part", "1/3"], catch_exceptions=False)
    (checkpoint,) = Path(".gwmock_checkpoints/parts/0001-of-0003").glob("*.json")
    named = [Path(file) for file in json.loads(checkpoint.read_text())["first_files"]]
    assert {file.suffix for file in named} == {".hdf5", ".json"}
    for file in named:
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(file.name)

    for index in (1, 2, 3):
        _run("simulate", config, "--part", f"{index}/3")
    assert [file.with_name(f"{file.name}.interrupted-1").read_text() for file in named] == [file.name for file in named]
    _run("merge", "--parts", "metadata-aside")
    _assert_same_frames(Path("output-aside/signal"), _strain(Path("output-whole/signal")))


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("step", ["save_batch_metadata", "_checkpoint"])
def test_a_part_starts_again_beside_another_stream_s_files(workspace, monkeypatch, step):
    """Two streams that write differently named files to one directory; the second stops in its first frame."""
    second = _config("beside")
    second["globals"]["output-directory"] = "output-split"
    second["orchestration"]["signal"]["output"]["file_name"] = "beside-{{ detectors }}-{{ start_time }}.hdf5"
    file = _write("beside.yaml", second)
    owner = simulate_utils.CheckpointManager if step == "_checkpoint" else simulate_utils
    with monkeypatch.context() as patch:
        patch.setattr(owner, "save_checkpoint" if step == "_checkpoint" else step, _stop)
        with pytest.raises(_Stopped):
            CliRunner().invoke(app, ["simulate", file, "--part", "1/3"], catch_exceptions=False)
    assert list(Path("output-split/signal/parts/0001-of-0003").glob("beside-*"))
    _run("simulate", file, "--part", "1/3")


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("channel", ["{{ detectors }}:STRAIN", "STRAIN", None])
def test_parts_that_write_every_detector_to_one_file_add_up(workspace, channel):
    """Also when the channels share a name, or have none, and the file tells them apart by the detector's."""
    for tag in ("shared-whole", "shared-split"):
        config = _config(tag)
        output = config["orchestration"]["signal"]["output"]
        output["file_name"] = "strain-{{ start_time }}-{{ duration }}.hdf5"
        output["arguments"] = {} if channel is None else {"channel": channel}
        _write(f"{tag}.yaml", config)
    _run("simulate", "shared-whole.yaml")
    for index in (1, 2, 3):
        _run("simulate", "shared-split.yaml", "--part", f"{index}/3")
    _run("merge", "--parts", "metadata-shared-split")
    whole = _strain(Path("output-shared-whole/signal"))
    assert len(whole) == 2 * _SEGMENTS
    _assert_same_frames(Path("output-shared-split/signal"), whole)


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_parts_of_a_continuous_wave_stream_in_one_gwf_file_add_up(tmp_path, monkeypatch):
    """Every part writes a frame, with both detectors in it."""
    from gwpy.timeseries import TimeSeries

    monkeypatch.chdir(tmp_path)
    for tag in ("whole", "split"):
        config = continuous_wave_config(tmp_path, duration=16, total=32)
        config["globals"] |= {"output-directory": f"output-{tag}", "metadata-directory": f"metadata-{tag}"}
        config["orchestration"]["signal"]["output"]["file_name"] = "cw-{{ start_time }}.gwf"
        _write(f"{tag}.yaml", config)
    _run("simulate", "whole.yaml")
    for index in (1, 2):
        _run("simulate", "split.yaml", "--part", f"{index}/2")
    _run("merge", "--parts", "metadata-split")
    frames = sorted(Path("output-whole/signal").glob("*.gwf"))
    assert len(frames) == 2
    channels = json.loads(next(Path("metadata-whole").glob("*-0.metadata.json")).read_text())["outputs"][0]["channels"]
    assert len(channels) == 2
    for frame in frames:
        for channel in channels:
            expected = TimeSeries.read(frame, channel).value
            merged = TimeSeries.read(Path("output-split/signal") / frame.name, channel).value
            assert np.abs(expected).max() > 0
            np.testing.assert_allclose(merged, expected, rtol=0, atol=4 * np.finfo(float).eps * np.abs(expected).max())


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("shared", [True, False], ids=["one file", "a file per detector"])
@pytest.mark.parametrize("channel", ["{{ detectors }}:STRAIN", "STRAIN", None])
def test_the_record_names_the_channels_that_are_in_each_file(workspace, shared, channel):
    config = _config("channels")
    output = config["orchestration"]["signal"]["output"]
    if shared:
        output["file_name"] = "strain-{{ start_time }}-{{ duration }}.hdf5"
    if channel is None:
        del output["arguments"]
    else:
        output["arguments"]["channel"] = channel
    _run("simulate", _write("channels.yaml", config), *([] if shared else ["--part", "1/3"]))
    records = [
        json.loads(path.read_text()) for path in Path("metadata-channels").rglob("orchestration-*.metadata.json")
    ]
    outputs = [output for record in records for output in record["outputs"]]
    assert outputs
    for output in outputs:
        assert output["channels"] == list(read_hdf5(Path(output["path"])))


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_parts_of_short_frames_are_the_whole_run(tmp_path, monkeypatch):
    """Frames of 0.2 s: added up frame by frame, the start times differ in the last bit from start + index * 0.2."""
    monkeypatch.chdir(tmp_path)
    _population(Path("population.csv"), (5.0, 7.0))
    for tag in ("whole", "split"):
        config = _config(tag)
        config["globals"]["simulator-arguments"].update(
            {"duration": 0.2, "total-duration": 7.2, "sampling-frequency": 4000}
        )
        config["orchestration"]["signal"]["minimum-frequency"] = 60
        _write(f"{tag}.yaml", config)
    _run("simulate", "whole.yaml")
    for index in (1, 2):
        _run("simulate", "split.yaml", "--part", f"{index}/2")
    first, second = _part_records(Path("metadata-split")).values()
    assert min(record["batch_index"] for record in second) >= 3  # where the two ways of adding up differ
    under_way = {event["event_id"] for event in first[-1]["signal"]["injections"]}
    assert under_way & {event["event_id"] for event in second[0]["signal"]["injections"]}
    _run("merge", "--parts", "metadata-split")
    _assert_same_frames(Path("output-split/signal"), _strain(Path("output-whole/signal")))


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("boundary", [1000, 1001])
def test_a_part_has_the_events_the_whole_run_gives_its_frames(boundary, tmp_path, monkeypatch):
    """The event starts between the end of a frame as the run adds it up and as start + index * 0.2.

    1000 is a boundary inside the run and 1001 its end, up to which events belong to the run.
    """
    monkeypatch.chdir(tmp_path)
    end = float(_START)
    for _ in range(boundary):
        end += 0.2
    direct = _START + boundary * 0.2
    assert end - direct > 2e-5
    _population(Path("population.csv"), (5.0, (end + direct) / 2 - _START))
    config = _config("fine")
    config["globals"]["simulator-arguments"].update({"duration": 0.2, "total-duration": 1001 * 0.2})
    config["orchestration"]["population"]["part"] = {"index": boundary, "count": 1001}
    monkeypatch.setattr(AdapterOrchestrator, "_pre_coalescence_duration", lambda *_: 0.0)
    checked = Config(**config)
    part = AdapterOrchestrator.from_config(checked.orchestration, checked.globals.simulator_arguments)

    assert part.begin_part() == boundary - 1
    assert part._part_plan().events == (1,)
    assert part._part_plan().carry_from == boundary - 1  # the event is not under way before
    assert part.start_time.value < (end + direct) / 2 < part.end_time.value


@pytest.mark.requires_lalsuite
def test_a_part_generated_again_leaves_no_record_of_the_run_it_replaces(tmp_path, monkeypatch):
    """The second run is shorter, so it has no record of the last frames to replace the old one with."""
    monkeypatch.chdir(tmp_path)
    _population(Path("population.csv"))
    config = _config("again")
    _run("simulate", _write("again.yaml", config), "--part", "1/1")
    directory = Path("metadata-again/parts/0001-of-0001")
    # Files the run did not write, named like its own.
    kept = {"notes.private.json", "orchestration-notes.metadata.yaml", "my_index.yaml", "orchestration-0_state_x.npy"}
    for name in kept:
        (directory / name).write_text("{}")
    config["globals"]["simulator-arguments"]["total-duration"] = _DURATION * (_SEGMENTS - 2)
    _run("simulate", _write("again.yaml", config), "--part", "1/1", "--overwrite")
    assert kept <= {file.name for file in directory.iterdir()}
    (records,) = _part_records(Path("metadata-again")).values()
    assert [record["batch_index"] for record in records] == list(range(_SEGMENTS - 2))
    assert len(load_split_stream(Path("metadata-again")).frames) == 2 * (_SEGMENTS - 2)


@pytest.mark.requires_lalsuite
def test_two_parts_that_hold_one_frame_are_refused(workspace, caplog):
    """The records name the part that wrote them, which here says it wrote a frame of the next one too."""
    first, second = (Path(f"metadata-split/parts/000{index}-of-0003") for index in (1, 2))
    last = max(first.glob("orchestration-*.metadata.json"), key=lambda path: int(path.name.split("-")[1].split(".")[0]))
    records = {file: json.loads(file.read_text()) for file in second.glob("orchestration-*.metadata.json")}
    segment = json.loads(last.read_text())["population"]["part"]["segment"]
    for file, record in records.items():
        record["population"]["part"]["segment"] -= 1
        record["population"]["part"]["first_segment"] = segment
        file.write_text(json.dumps(record))
    assert f"both hold segment {segment}" in _fails(caplog, "merge", "--parts", "metadata-split")
    assert not list(Path("output-split/signal").glob("*.hdf5"))


def test_a_json_and_a_yaml_record_of_one_batch_are_refused_only_from_different_directories(tmp_path):
    """In one directory they are one batch's record in both formats; in two, records of different parts."""
    one = tmp_path / "parts/0001-of-0002/orchestration-0.metadata.json"
    assert _dedupe_metadata_files_prefer_json([one, one.with_suffix(".yaml")]) == [one]
    with pytest.raises(ValueError, match="one at a time"):
        _dedupe_metadata_files_prefer_json([one, tmp_path / "parts/0002-of-0002/orchestration-0.metadata.yaml"])
    assert _dedupe_metadata_files_prefer_json([one, one]) == [one]
    with pytest.raises(ValueError, match="one at a time"):
        _dedupe_metadata_files_prefer_json([one, one.with_name("orchestration-00.metadata.json")])


@pytest.mark.requires_lalsuite
def test_a_part_s_frame_is_reproduced_from_its_record(workspace):
    record = Path("metadata-split/parts/0002-of-0003")
    first = min(record.glob("*.metadata.json"), key=lambda file: json.loads(file.read_text())["batch_index"])
    _run("simulate", str(first), "--output-dir", "again")

    again = _strain(Path("again/signal/parts/0002-of-0003"))
    original = _strain(Path("output-split/signal/parts/0002-of-0003"))
    assert len(again) == 2
    for name, strain in again.items():
        np.testing.assert_array_equal(strain, original[name])


@pytest.mark.requires_lalsuite
def test_records_of_different_parts_are_not_reproduced_together(workspace, caplog):
    """One simulator reproduces them all, so the second record's saved state would be read against the first part."""
    first, last = (Path(f"metadata-split/parts/000{index}-of-0003") for index in (1, 3))
    records = [first / "orchestration-0.metadata.json", max(last.glob("*.metadata.json"))]
    assert records[0].name != records[1].name
    message = _fails(caplog, "simulate", *map(str, records), "--output-dir", "again")
    assert "Reproduce one part at a time" in message
    assert not Path("again").exists()


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_a_merge_does_not_replace_the_files_of_a_part(workspace, caplog):
    directory = Path("output-split/signal/parts/0002-of-0003")
    before = {file: file.read_bytes() for file in directory.iterdir()}
    Path("link").symlink_to(directory.resolve())
    for output in (str(directory), "link"):
        message = _fails(caplog, "merge", "--parts", "metadata-split", "--output-dir", output, "--overwrite")
        assert "replace a part's own file" in " ".join(message.split())
    assert {file: file.read_bytes() for file in directory.iterdir()} == before


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_merged_files_that_would_share_a_metadata_record_are_refused(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    _population(Path("population.csv"))
    config = _config("stem")
    config["orchestration"]["signal"]["output"]["file_name"] = ["{{ counter }}.h5", "{{ counter }}.hdf5"]
    _run("simulate", _write("stem.yaml", config), "--part", "1/1")
    assert "share one metadata record" in _fails(caplog, "merge", "--parts", "metadata-stem")
    assert not list(Path("output-stem/signal").glob("*.*"))


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_a_stream_of_a_multi_stream_file_is_split_inside_its_own_directories(workspace):
    config = _config("multi")
    streams = {
        "bbh": {"orchestration": config["orchestration"]},
        "noise": {"globals": {"metadata-directory": "metadata-noise"}, "orchestration": _noise_orchestration()},
    }
    file = _write("multi.yaml", {"globals": config["globals"], "streams": streams})
    for index in (1, 2):
        _run("simulate", file, "--stream", "bbh", "--part", f"{index}/2")

    _run("merge", "--parts", "metadata-multi")
    _assert_same_frames(Path("output-multi/signal"), _strain(Path("output-whole/signal")))


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("text", ["0/3", "4/3", "1/0", "2", "a/b", "-1/3", "1.5/3", ""])
def test_a_part_that_does_not_exist_is_refused(text):
    with pytest.raises(ValueError, match="--part"):
        parse_part(text)


def _without_seed(config: dict[str, Any]) -> None:
    del config["globals"]["simulator-arguments"]["seed"]


def _with_noise(config: dict[str, Any]) -> None:
    config["orchestration"].update(_noise_orchestration())


def _only_noise(config: dict[str, Any]) -> None:
    config["orchestration"] = _noise_orchestration()


def _with_a_duty_cycle(config: dict[str, Any]) -> None:
    config["orchestration"]["duty-cycle"] = {
        "mean-uptime": 20.0,
        "mean-downtime": 10.0,
        "output": {"file_name": "{{ detectors }}-DQ-{{ start_time }}.hdf5"},
    }


def _with_an_absolute_file_name(config: dict[str, Any]) -> None:
    config["orchestration"]["signal"]["output"]["file_name"] = "/data/{{ detectors }}-{{ start_time }}.hdf5"


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_without_seed, "same population"),
        (_with_noise, "noise"),
        (_only_noise, "would repeat or change the noise"),
        (_with_a_duty_cycle, "duty cycle"),
        (_with_an_absolute_file_name, "leads out of it"),
    ],
)
def test_a_run_whose_parts_could_not_add_up_is_refused(change, reason):
    config = _config()
    change(config)
    whole = Config(**config)  # valid as it is; only splitting it is refused
    with pytest.raises(ValueError, match=reason):
        config_for_part(whole, PopulationPart(index=1, count=2))


@pytest.mark.parametrize("suffix", ["npy", "txt", "csv", "GWF", "HDF5", "H5"])
def test_an_output_format_that_cannot_be_merged_is_refused(suffix):
    config = _config()
    config["orchestration"]["signal"]["output"]["file_name"] = f"{{{{ detectors }}}}-{{{{ start_time }}}}.{suffix}"
    with pytest.raises(ValueError, match=r"end in \.gwf, \.hdf5 or \.h5"):
        config_for_part(Config(**config), PopulationPart(index=1, count=2))


@pytest.mark.parametrize("name", ["../shared-{{ counter }}.hdf5", "a/../../shared.hdf5", "/shared.hdf5"])
def test_a_file_name_that_leads_out_of_the_part_s_directory_is_refused(name):
    config = _config()
    config["orchestration"]["signal"]["output"]["file_name"] = name
    with pytest.raises(ValueError, match="leads out of it"):
        config_for_part(Config(**config), PopulationPart(index=1, count=2))


@pytest.mark.parametrize("name", ["frame-{{ counter }}.hdf5", "a/../frame.hdf5", "a/b/../../..frame.hdf5"])
def test_a_file_name_that_stays_in_the_part_s_directory_is_accepted(name):
    config = _config()
    config["orchestration"]["signal"]["output"]["file_name"] = name
    part = config_for_part(Config(**config), PopulationPart(index=1, count=2))
    assert part.orchestration.signal.output.file_name == name


def test_a_stream_without_an_output_section_is_split():
    """The section has defaults, so a configuration may leave it out."""
    config = _config()
    del config["orchestration"]["signal"]["output"]
    whole = Config(**config).orchestration.signal.output
    output = config_for_part(Config(**config), PopulationPart(index=1, count=2)).orchestration.signal.output
    assert output.output_directory == "signal/parts/0001-of-0002"
    assert (output.file_name, output.arguments) == (whole.file_name, whole.arguments)


def test_a_configuration_that_sets_the_part_itself_is_refused(workspace, caplog):
    """Without --part it would write one part's events where the whole stream goes."""
    config = _config("own-part")
    config["orchestration"]["population"]["part"] = {"index": 1, "count": 3}
    assert "use --part" in _fails(caplog, "simulate", _write("own-part.yaml", config))
    assert not Path("output-own-part").exists()


@pytest.mark.requires_lalsuite
def test_the_record_of_a_run_that_is_not_split_says_so(workspace):
    record = json.loads(next(Path("metadata-whole").glob("*.metadata.json")).read_text())
    assert record["population"]["part"] is None


def test_part_is_refused_without_one_stream_or_the_records(workspace, caplog):
    config = _config("multi")
    second = copy.deepcopy(config)
    second["globals"] = {"metadata-directory": "metadata-b", "output-directory": "output-b"}
    streams = {"a": {"orchestration": config["orchestration"]}, "b": second}
    file = _write("multi.yaml", {"globals": config["globals"], "streams": streams})

    assert "splits one stream" in _fails(caplog, "simulate", file, "--part", "1/2")
    record = next(Path("metadata-split/parts/0001-of-0003").glob("*.metadata.json"))
    assert "already names" in _fails(caplog, "simulate", str(record), "--part", "1/2")


def _remove_a_part(metadata: Path) -> None:
    shutil.rmtree(metadata / "parts/0002-of-0003")


def _remove_the_last_record(metadata: Path) -> None:
    last = _part_records(metadata)["0001-of-0003"][-1]["batch_index"]
    (metadata / f"parts/0001-of-0003/orchestration-{last}.metadata.json").unlink()


def _remove_the_first_record(metadata: Path) -> None:
    first = _part_records(metadata)["0001-of-0003"][0]["batch_index"]
    (metadata / f"parts/0001-of-0003/orchestration-{first}.metadata.json").unlink()


def _add_a_part_of_another_split(metadata: Path) -> None:
    (metadata / "parts/0001-of-0004").mkdir()


def _repeat_a_part(metadata: Path) -> None:
    shutil.rmtree(metadata / "parts/0002-of-0003")
    shutil.copytree(metadata / "parts/0001-of-0003", metadata / "parts/0002-of-0003")


def _repeat_a_record(metadata: Path) -> None:
    record = next((metadata / "parts/0001-of-0003").glob("*.metadata.json"))
    shutil.copy(record, record.with_name("copy.metadata.json"))


def _drop_an_output(metadata: Path) -> None:
    """From the last segment, which only the last part reaches."""
    record = Path(metadata / f"parts/0003-of-0003/orchestration-{_SEGMENTS - 1}.metadata.json")
    content = json.loads(record.read_text())
    content["outputs"].pop()
    record.write_text(json.dumps(content))


def _swap_the_files(metadata: Path) -> None:
    record = Path(metadata / f"parts/0003-of-0003/orchestration-{_SEGMENTS - 1}.metadata.json")
    content = json.loads(record.read_text())
    content["outputs"].reverse()
    record.write_text(json.dumps(content))


def _name_a_file_twice(metadata: Path) -> None:
    """In place of the one of the other detector, so that the number of channels is right."""
    record = Path(metadata / f"parts/0003-of-0003/orchestration-{_SEGMENTS - 1}.metadata.json")
    content = json.loads(record.read_text())
    content["outputs"] = [content["outputs"][0]] * 2
    names = content["config"]["orchestration"]["signal"]["output"]["file_name"]
    names[1] = names[0]
    record.write_text(json.dumps(content))


def _cut_a_record_short(metadata: Path) -> None:
    record = next((metadata / "parts/0002-of-0003").glob("orchestration-*.metadata.json"))
    record.write_text(record.read_text()[:100])


def _name_a_file_of_another_part(metadata: Path) -> None:
    record = Path(metadata / f"parts/0003-of-0003/orchestration-{_SEGMENTS - 1}.metadata.json")
    content = json.loads(record.read_text())
    content["outputs"][0]["path"] = content["outputs"][0]["path"].replace("0003-of-0003", "0001-of-0003")
    record.write_text(json.dumps(content))


def _configure_everywhere(metadata: Path, directory: str) -> None:
    for record in metadata.glob("parts/*/orchestration-*.metadata.json"):
        content = json.loads(record.read_text())
        output = content["config"]["orchestration"]["signal"]["output"]
        output["output_directory"] = directory.format(part=record.parent.name)
        record.write_text(json.dumps(content))


def _configure_another_directory(metadata: Path) -> None:
    for record in (metadata / "parts/0002-of-0003").glob("orchestration-*.metadata.json"):
        content = json.loads(record.read_text())
        content["config"]["orchestration"]["signal"]["output"]["output_directory"] += "/below"
        record.write_text(json.dumps(content))


def _drop_an_output_everywhere(metadata: Path) -> None:
    for record in metadata.glob("parts/*/orchestration-*.metadata.json"):
        content = json.loads(record.read_text())
        content["outputs"].pop()
        record.write_text(json.dumps(content))


def _remove_everything(metadata: Path) -> None:
    shutil.rmtree(metadata / "parts")


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize(
    ("change", "reason"),
    [
        (_remove_a_part, r"1 of 3 parts are missing: 2"),
        (_remove_the_last_record, "has not finished"),
        (_remove_the_first_record, "has no record of segment"),
        (_add_a_part_of_another_split, "different splits, of 3 and of 4"),
        (_repeat_a_part, "is not a record of part 2 of 3"),
        (_repeat_a_record, "more than one record of segment"),
        (_drop_an_output, r"names 1 channel\(s\) for the 2 detectors"),
        (_drop_an_output_everywhere, r"names 1 channel\(s\) for the 2 detectors"),
        (_name_a_file_twice, "more than once"),
        (_swap_the_files, "is not the file E1-"),
        (_configure_another_directory, "output files"),
        (partial(_configure_everywhere, directory="signal"), "in the 'parts/0001-of-0003' directory"),
        (partial(_configure_everywhere, directory="other/parts/{part}"), "in the 'parts/0001-of-0003' directory"),
        (_cut_a_record_short, "cannot be read as a metadata record"),
        (_name_a_file_of_another_part, "in the 'parts/0003-of-0003' directory"),
        (_remove_everything, "holds no parts"),
    ],
)
def test_a_set_of_parts_that_is_not_complete_is_refused_and_nothing_is_written(workspace, caplog, change, reason):
    change(Path("metadata-split"))

    with pytest.raises(ValueError, match=reason):
        load_split_stream(Path("metadata-split"))
    _fails(caplog, "merge", "--parts", "metadata-split")
    assert not list(Path("output-split/signal").glob("*.hdf5"))


@pytest.mark.requires_lalsuite
def test_parts_of_another_population_or_configuration_are_refused(workspace):
    frequency, name = _config("split"), _config("split")
    frequency["orchestration"]["signal"]["minimum-frequency"] = 25
    output = name["orchestration"]["signal"]["output"]
    output["file_name"] = f"other-{output['file_name']}"
    for config in (frequency, name):
        shutil.rmtree("output-split/signal/parts/0002-of-0003")
        shutil.rmtree("metadata-split/parts/0002-of-0003")
        _run("simulate", _write("changed.yaml", config), "--part", "2/3")
        with pytest.raises(ValueError, match="different simulator arguments, orchestration settings or output files"):
            load_split_stream(Path("metadata-split"))

    _population(Path("population.csv"), (*_COALESCENCES[:-1], 901.0))
    shutil.rmtree("output-split/signal/parts/0002-of-0003")
    shutil.rmtree("metadata-split/parts/0002-of-0003")
    _run("simulate", "split.yaml", "--part", "2/3")
    with pytest.raises(ValueError, match="drew different populations"):
        load_split_stream(Path("metadata-split"))


@pytest.mark.requires_lalsuite
def test_a_part_written_to_another_output_directory_is_refused(workspace, caplog):
    """Given on the command line, the directory is in no record's configuration."""
    shutil.rmtree("output-split/signal/parts/0002-of-0003")
    shutil.rmtree("metadata-split/parts/0002-of-0003")
    _run("simulate", "split.yaml", "--part", "2/3", "--output-dir", "elsewhere")
    assert "written to different directories" in _fails(caplog, "merge", "--parts", "metadata-split")
    assert not list(Path("output-split/signal").glob("*.hdf5"))
    assert not list(Path("elsewhere/signal").glob("*.hdf5"))


@pytest.mark.requires_lalsuite
def test_the_directory_is_compared_also_where_the_names_hold_directories(workspace, caplog):
    config = _config("nested")
    config["orchestration"]["signal"]["output"]["file_name"] = [
        "E1-{{ start_time }}.hdf5",
        "{{ start_time }}/E2-{{ start_time }}.hdf5",
    ]
    _write("nested.yaml", config)
    _run("simulate", "nested.yaml", "--part", "1/2")
    _run("simulate", "nested.yaml", "--part", "2/2", "--output-dir", "elsewhere")
    message = _fails(caplog, "merge", "--parts", "metadata-nested")
    assert "written to different directories: output-nested/signal and elsewhere/signal." in message
    shutil.rmtree("metadata-nested/parts/0002-of-0002")
    _run("simulate", "nested.yaml", "--part", "2/2")
    assert len(load_split_stream(Path("metadata-nested")).frames) == 2 * _SEGMENTS


def test_the_directory_of_the_stream_is_found_whatever_the_other_directories_are_named():
    """Every path of up to three directories above the part's and up to three below, of the names that could mislead."""
    pieces = ("signal", "parts", "0001-of-0002", "0002-of-0002")
    paths = [Path(*names) for length in range(4) for names in itertools.product(pieces, repeat=length)]
    assert len(paths) == 85
    for above, below, label in itertools.product(paths, paths, pieces[2:]):
        part, name = above / "parts" / label, below / "E1.hdf5"
        assert _stream_directory(part / name, name, part, label) == above


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize(
    "output_directory",
    [
        "runs/parts/0001-of-0002",
        "runs/signal",
        "signal/parts/0001-of-0002",
        "parts/0002-of-0002/signal/parts/0002-of-0002",
    ],
)
def test_other_directories_can_be_named_like_those_of_the_parts(workspace, output_directory):
    config = _config("alike")
    config["globals"]["output-directory"] = output_directory
    names = ["parts/0001-of-0002/E1-{{ start_time }}.hdf5", "a/signal/parts/0002-of-0002/E2-{{ start_time }}.hdf5"]
    config["orchestration"]["signal"]["output"]["file_name"] = names
    _write("alike.yaml", config)
    for index in (1, 2):
        _run("simulate", "alike.yaml", "--part", f"{index}/2")
    assert load_split_stream(Path("metadata-alike")).frames.keys() == {
        Path(output_directory, "signal", name.replace("{{ start_time }}", str(int(_START + _DURATION * segment))))
        for name in names
        for segment in range(_SEGMENTS)
    }


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize(
    "directories", [("runs", "runs/signal/parts/0002-of-0002"), ("a/parts/0001-of-0002", "a/parts/0002-of-0002")]
)
def test_other_output_directories_named_like_those_of_the_parts_are_told_apart(workspace, caplog, directories):
    _write("apart.yaml", _config("apart"))
    for index, directory in enumerate(directories, start=1):
        _run("simulate", "apart.yaml", "--part", f"{index}/2", "--output-dir", directory)
    message = _fails(caplog, "merge", "--parts", "metadata-apart")
    assert f"different directories: {directories[0]}/signal and {directories[1]}/signal." in message


@pytest.mark.requires_lalsuite
def test_a_single_part_keeps_a_directory_named_like_its_own_in_the_file_names(workspace):
    config = _config("single")
    config["orchestration"]["signal"]["output"]["file_name"] = "a/parts/0001-of-0001/{{ detectors }}-{{ counter }}.hdf5"
    _write("single.yaml", config)
    _run("simulate", "single.yaml", "--part", "1/1")
    frames = load_split_stream(Path("metadata-single")).frames
    assert {path.parent for path in frames} == {Path("output-single/signal/a/parts/0001-of-0001")}


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("above", ["", "../beside/"])
def test_parts_in_an_absolute_output_directory_are_read_with_and_without_the_private_details(workspace, above):
    config = _config("absolute")
    directory = Path.cwd() / f"{above}signal"
    config["orchestration"]["signal"]["output"]["output_directory"] = str(directory)
    _write("absolute.yaml", config)
    for index in (1, 2):
        _run("simulate", "absolute.yaml", "--part", f"{index}/2")
    whole = load_split_stream(Path("metadata-absolute"))
    assert {path.parent for path in whole.frames} == {directory}
    without = load_split_stream(Path("metadata-absolute"), complete=lambda _, record: record)
    assert {path.parent for path in without.frames} == {Path(f"{above}signal")}


@pytest.mark.requires_lalsuite
def test_a_missing_part_file_is_found_before_anything_is_written(workspace, caplog):
    sorted(Path("output-split/signal/parts").rglob("*.hdf5"))[-1].unlink()
    assert "are missing" in _fails(caplog, "merge", "--parts", "metadata-split")
    assert not list(Path("output-split/signal").glob("*.hdf5"))


@pytest.mark.requires_lalsuite
def test_a_changed_part_file_is_found_before_anything_is_written(workspace, caplog):
    """The file of the last frame, so that every other frame would be merged first."""
    last = max(Path("output-split/signal/parts").rglob("*.hdf5"), key=lambda file: file.name)
    last.write_bytes(last.read_bytes() + b"x")
    assert "Hash mismatch" in _fails(caplog, "merge", "--parts", "metadata-split")
    assert not list(Path("output-split/signal").glob("*.hdf5"))


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_merged_files_are_replaced_only_when_asked(workspace, caplog):
    _run("merge", "--parts", "metadata-split")
    assert "--overwrite" in _fails(caplog, "merge", "--parts", "metadata-split")
    _run("merge", "--parts", "metadata-split", "--overwrite")


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_the_records_of_merged_files_are_replaced_only_when_asked(workspace, caplog):
    """They are kept when the frames are moved away, and still describe them."""
    _run("merge", "--parts", "metadata-split")
    for frame in Path("output-split/signal").glob("*.hdf5"):
        frame.unlink()
    records = list(Path("output-split/signal").glob("*.metadata.yaml"))
    assert "--overwrite" in _fails(caplog, "merge", "--parts", "metadata-split")
    for record in records:
        record.unlink()  # which leaves the private details
    assert "--overwrite" in _fails(caplog, "merge", "--parts", "metadata-split")
    assert not list(Path("output-split/signal").glob("*.hdf5"))
    private = {file: file.read_bytes() for file in Path("output-split/signal").glob("*.private.yaml")}
    assert private
    _run("merge", "--parts", "metadata-split", "--no-split-metadata")  # which writes no private details
    assert {file: file.read_bytes() for file in Path("output-split/signal").glob("*.private.yaml")} == private


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_the_parts_of_a_run_that_embeds_no_record_are_merged_without_one(workspace):
    """The record holds the seed and the configuration, from which a blind population can be drawn again."""
    config = _config("blind")
    config["globals"]["metadata"] = {"embed": False}
    _run("simulate", _write("blind.yaml", config), "--part", "1/1")
    for metadata, options, embedded in (
        ("metadata-blind", (), False),
        ("metadata-blind", ("--embed-metadata", "--overwrite"), True),
        ("metadata-split", (), True),
    ):
        _run("merge", "--parts", metadata, *options)
        frames = list(Path(metadata.replace("metadata", "output"), "signal").glob("*.hdf5"))
        assert len(frames) == 2 * _SEGMENTS
        assert {read_run_metadata(frame) is not None for frame in frames} == {embedded}


@pytest.mark.requires_gwpy
@pytest.mark.requires_lalsuite
def test_one_part_that_embeds_no_record_keeps_it_out_of_every_merged_file(workspace):
    """Also out of the frames that this part does not reach."""
    part = Path("metadata-split/parts/0001-of-0003")
    written = set()
    for file in part.glob("*.metadata.json"):
        record = json.loads(file.read_text())
        record["config"]["globals"]["metadata"] = {"embed": False}
        file.write_text(json.dumps(record))
        written |= {Path(output["path"]).name for output in record["outputs"]}

    _run("merge", "--parts", "metadata-split")

    frames = list(Path("output-split/signal").glob("*.hdf5"))
    assert {frame.name for frame in frames} - written
    assert not any(read_run_metadata(frame) for frame in frames)


# --- gwmock batch ----------------------------------------------------------


def _batch(config: Path, **options: Any) -> None:
    _batch_command_impl(
        config=config,
        get=None,
        scheduler="slurm",
        job_name="gwmock_job",
        account=None,
        cluster=None,
        time=None,
        extra_lines=None,
        output=Path("config.yaml"),
        **{"submit": False, "overwrite": False, **options},
    )


def _background_orchestration() -> dict[str, Any]:
    return {
        "signal": {
            "source-type": "sgwb",
            "detectors": ["E1", "E2"],
            "arguments": {"omega_ref": 1.0e-9},
            "output": {"file_name": "background-{{ counter }}.hdf5", "output_directory": "background"},
        }
    }


def _executed_command(script: Path, *arguments: str, **environment: str) -> list[str]:
    """Run a generated script with a stand-in ``gwmock`` and return the arguments it was given."""
    tools = Path("tools")
    tools.mkdir(exist_ok=True)
    (tools / "gwmock").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
    (tools / "gwmock").chmod(0o755)
    path = f"{tools.resolve()}:/usr/bin:/bin"
    done = subprocess.run(  # noqa: S603
        ["/bin/bash", str(script), *arguments],
        env={"PATH": path, **environment},
        capture_output=True,
        text=True,
        check=True,
    )
    return done.stdout.splitlines()


@pytest.mark.parametrize("scheduler", ["slurm", "htcondor"])
def test_batch_writes_a_job_per_stream_and_an_array_per_split_stream(tmp_path, monkeypatch, scheduler):
    monkeypatch.chdir(tmp_path)
    config = _config()
    batch = {
        "scheduler": scheduler,
        "job-name": "mdc",
        "resources": {"mem": "16GB"},
        "extra_lines": ["set -- replaced"],
        "chunks": {"enabled": True, "n-chunks": 6},
    }
    file = Path(
        _write(
            "a file.yaml",
            {
                "globals": config["globals"],
                "batch": batch,
                "streams": {
                    "bbh": {"orchestration": config["orchestration"]},
                    "noise": {
                        "globals": {"metadata-directory": "metadata-noise"},
                        "orchestration": _noise_orchestration(),
                    },
                    "background": {
                        "globals": {"metadata-directory": "metadata-background"},
                        "orchestration": _background_orchestration(),
                    },
                },
            },
        )
    )

    _batch(file)

    submit = tmp_path / scheduler / "submit"
    whole = ["simulate", str(file.resolve()), "--stream", "noise"]
    fifth = ["simulate", str(file.resolve()), "--stream", "bbh", "--part", "5/6"]
    if scheduler == "slurm":
        assert sorted(path.name for path in submit.iterdir()) == [
            "mdc-background.submit",
            "mdc-bbh.submit",
            "mdc-noise.submit",
        ]
        assert "--part" not in (submit / "mdc-background.submit").read_text()
        array = (submit / "mdc-bbh.submit").read_text().splitlines()
        assert "#SBATCH --array=1-6" in array
        assert f"#SBATCH --output={tmp_path}/slurm/output/mdc-bbh-%a.output" in array
        assert "--array" not in (submit / "mdc-noise.submit").read_text()
        assert _executed_command(submit / "mdc-bbh.submit", SLURM_ARRAY_TASK_ID="5") == fifth
        assert _executed_command(submit / "mdc-noise.submit") == whole
    else:
        array = (submit / "mdc-bbh.sub").read_text().splitlines()
        assert array[-1] == "queue 6"
        assert "arguments = $(Process)" in array
        assert f"output = {tmp_path}/htcondor/output/mdc-bbh-$(Process).output" in array
        assert (submit / "mdc-noise.sub").read_text().splitlines()[-1] == "queue"
        assert _executed_command(submit / "mdc-bbh.sh", "4") == fifth  # processes are counted from 0
        assert _executed_command(submit / "mdc-noise.sh") == whole


def test_a_working_directory_with_a_space_is_one_path_to_each_scheduler(tmp_path, monkeypatch):
    """Slurm splits a directive at spaces unless they are quoted; HTCondor takes the line, quotes included."""
    monkeypatch.chdir(tmp_path)
    config = _config()
    config["globals"]["working-directory"] = "work dir"
    for scheduler in ("slurm", "htcondor"):
        config["batch"] = {"scheduler": scheduler, "job-name": "job"}
        _batch(Path(_write(f"{scheduler}.yaml", config)))

    directory = tmp_path / "work dir"
    script = (directory / "slurm/submit/job.submit").read_text().splitlines()
    assert f"#SBATCH --output='{directory}/slurm/output/job.output'" in script
    assert f"#SBATCH --error='{directory}/slurm/error/job.error'" in script
    description = (directory / "htcondor/submit/job.sub").read_text().splitlines()
    assert f"executable = {directory}/htcondor/submit/job.sh" in description
    assert f"output = {directory}/htcondor/output/job.output" in description


def test_an_array_given_for_the_scheduler_replaces_the_generated_one(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _config()
    config["batch"] = {
        "job-name": "few",
        "submit": {"array": "1-6%3"},
        "chunks": {"enabled": True, "n-chunks": 6},
    }

    _batch(Path(_write("config.yaml", config)))

    script = Path("slurm/submit/few.submit").read_text().splitlines()
    assert [line for line in script if "--array" in line] == ["#SBATCH --array=1-6%3"]


@pytest.mark.parametrize(
    ("scheduler", "file", "expected"),
    [
        ("slurm", "slurm/submit/few.submit", ["#SBATCH --array=1-6%3"]),
        ("htcondor", "htcondor/submit/few.sub", ["max_materialize = 3", "queue 6"]),
    ],
)
def test_batch_limits_the_parts_that_run_at_once(tmp_path, monkeypatch, scheduler, file, expected):
    monkeypatch.chdir(tmp_path)
    config = _config()
    config["batch"] = {
        "scheduler": scheduler,
        "job-name": "few",
        "chunks": {"enabled": True, "n-chunks": 6, "max-running": 3},
    }

    _batch(Path(_write("config.yaml", config)))

    script = Path(file).read_text().splitlines()
    assert [line for line in script if re.search("--array|max_materialize|^queue", line)] == expected


@pytest.mark.parametrize(
    ("scheduler", "chunks", "submit", "message"),
    [
        ("slurm", {"max-running": 3}, {}, "not 'enabled'"),
        ("slurm", {"enabled": True, "n-chunks": 6, "max-running": 3, "parallel": False}, {}, "makes it one job"),
        ("slurm", {"enabled": True, "n-chunks": 6, "max-running": 3}, {"array": "1-6%3"}, "both 'array'"),
        ("htcondor", {"enabled": True, "n-chunks": 6, "max-running": 3}, {"max_materialize": 3}, "'max_materialize'"),
        ("htcondor", {"enabled": True, "n-chunks": 6, "max-running": 3}, {"MAX_Materialize": 3}, "'MAX_Materialize'"),
    ],
)
def test_batch_refuses_a_limit_without_effect(tmp_path, monkeypatch, scheduler, chunks, submit, message):
    monkeypatch.chdir(tmp_path)
    config = _config()
    config["batch"] = {"scheduler": scheduler, "job-name": "few", "chunks": chunks, "submit": submit}
    with pytest.raises(ValueError, match=message):
        _batch(Path(_write("config.yaml", config)))
    assert not Path(scheduler).exists()


@pytest.mark.parametrize("scheduler", ["slurm", "htcondor"])
def test_chunks_that_are_not_to_run_in_parallel_give_one_job(tmp_path, monkeypatch, scheduler):
    monkeypatch.chdir(tmp_path)
    config = _config()
    config["batch"] = {
        "scheduler": scheduler,
        "job-name": "one",
        "submit": {"array": "1-6%3"} if scheduler == "slurm" else {},
        "chunks": {"enabled": True, "n-chunks": 6, "parallel": False},
    }

    _batch(Path(_write("config.yaml", config)))

    for file in Path(scheduler, "submit").iterdir():
        text = file.read_text()
        assert "--part" not in text
        assert "--array" not in text
        assert "queue 6" not in text


@pytest.mark.parametrize("section", ["submit", "resources"])
def test_an_array_for_the_split_stream_does_not_repeat_the_noise(tmp_path, monkeypatch, section):
    """Both streams use one ``batch`` section. Each task of a noise array would write the same noise."""
    monkeypatch.chdir(tmp_path)
    config = _config()
    batch = {
        "job-name": "mdc",
        section: {"array": "1-6%3", "time": "1:00"},
        "chunks": {"enabled": True, "n-chunks": 6},
    }
    noise = {"globals": {"metadata-directory": "metadata-noise"}, "orchestration": _noise_orchestration()}
    streams = {"bbh": {"orchestration": config["orchestration"]}, "noise": noise}

    _batch(Path(_write("jobs.yaml", {"globals": config["globals"], "batch": batch, "streams": streams})))

    split = Path("slurm/submit/mdc-bbh.submit").read_text().splitlines()
    assert [line for line in split if "--array" in line] == ["#SBATCH --array=1-6%3"]
    script = Path("slurm/submit/mdc-noise.submit").read_text()
    assert "--array" not in script
    assert "#SBATCH --time=1:00" in script.splitlines()


_LIMITS = [{"max-running": 2}, {"enabled": True, "n-chunks": 6, "max-running": 2}]


@pytest.mark.parametrize("chunks", [*_LIMITS, {**_LIMITS[1], "parallel": False}])
@pytest.mark.parametrize("orchestration", [_noise_orchestration, _background_orchestration])
def test_batch_refuses_a_limit_where_nothing_can_be_split(tmp_path, monkeypatch, orchestration, chunks):
    monkeypatch.chdir(tmp_path)
    config = {**_config(), "orchestration": orchestration(), "batch": {"chunks": chunks}}
    with pytest.raises(ValueError, match="no effect for the job: only signals"):
        _batch(Path(_write("config.yaml", config)))
    assert not Path("slurm").exists()

    config["batch"]["chunks"] = {**chunks, "enabled": False}
    _batch(Path(_write("config.yaml", config)))


def test_a_limit_for_all_streams_is_for_those_that_can_be_split(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _config()
    batch = {"job-name": "mdc", "chunks": _LIMITS[1]}
    signals = {"orchestration": config["orchestration"]}
    noise = {"globals": {"metadata-directory": "metadata-noise"}, "orchestration": _noise_orchestration()}
    shared = {"globals": config["globals"], "batch": batch}
    _batch(Path(_write("jobs.yaml", {**shared, "streams": {"bbh": signals, "noise": noise}})))
    assert "#SBATCH --array=1-6%2\n" in Path("slurm/submit/mdc-bbh.submit").read_text()
    assert "--array" not in Path("slurm/submit/mdc-noise.submit").read_text()

    limited = {"job-name": "mdc", "chunks": {**_LIMITS[1], "max-running": 3}}
    streams = {"bbh": {**signals, "batch": limited}, "noise": noise}
    _batch(Path(_write("default.yaml", {**shared, "streams": streams})), overwrite=True)
    assert "#SBATCH --array=1-6%3\n" in Path("slurm/submit/mdc-bbh.submit").read_text()

    # The noise has a limit of its own, or no signals have one.
    unlimited = {"job-name": "mdc", "chunks": {"enabled": True, "n-chunks": 6}}
    for streams, message in (
        ({"bbh": signals, "noise": {**noise, "batch": batch}}, "stream 'noise'"),
        ({"bbh": {**signals, "batch": unlimited}, "noise": noise}, "any stream that takes the shared 'batch'"),
        ({"bbh": {**signals, "batch": unlimited}}, "any stream that takes the shared 'batch'"),
    ):
        with pytest.raises(ValueError, match=f"no effect for {message}"):
            _batch(Path(_write("refused.yaml", {**shared, "streams": streams})), overwrite=True)

    shared["batch"] = {**batch, "chunks": {**_LIMITS[1], "enabled": False}}
    _batch(Path(_write("later.yaml", {**shared, "streams": {"bbh": {**signals, "batch": unlimited}}})), overwrite=True)


def _batch_two_streams(jobs: dict[str, str], scheduler: str = "slurm", n_chunks: int = 0) -> None:
    """Write the jobs of two streams, given as stream name to job name, the first split into *n_chunks* parts."""
    config = _config()
    streams = {
        name: {
            "batch": {"scheduler": scheduler, "job-name": job, "resources": {}},
            "globals": {"metadata-directory": f"metadata-{name}", "output-directory": f"output-{name}"},
            "orchestration": config["orchestration"],
        }
        for name, job in jobs.items()
    }
    if n_chunks:
        next(iter(streams.values()))["batch"]["chunks"] = {"enabled": True, "n-chunks": n_chunks}
    _batch(Path(_write("jobs.yaml", {"globals": config["globals"], "streams": streams})))


def test_a_refused_submission_says_which_jobs_were_submitted(tmp_path, monkeypatch, caplog):
    """Submitting them all again would run the first job twice."""
    monkeypatch.chdir(tmp_path)
    _batch_two_streams({"a": "x", "b": "x", "c": "x"})
    files = iter((0, 1))
    monkeypatch.setattr(
        subprocess, "run", lambda command, **_: subprocess.CompletedProcess(command, next(files), "", "queue is full")
    )
    with pytest.raises(typer.Exit):
        _batch(Path("jobs.yaml"), submit=True, overwrite=True)
    messages = [record.getMessage() for record in caplog.records]
    assert "Already submitted: x-a." in messages
    assert any(message.startswith("Not submitted: ") and message.endswith("x-c.submit.") for message in messages)


def test_a_missing_submission_command_is_reported_with_the_jobs_left(tmp_path, monkeypatch, caplog):
    monkeypatch.chdir(tmp_path)
    _batch_two_streams({"a": "x", "b": "x"})
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.raises(typer.Exit):
        _batch(Path("jobs.yaml"), submit=True, overwrite=True)
    messages = [record.getMessage() for record in caplog.records]
    assert any("'sbatch' could not be run for x-a" in message for message in messages)
    assert any(message.startswith("Not submitted: ") and message.endswith("x-b.submit.") for message in messages)


def test_streams_whose_jobs_would_have_one_name_are_refused(tmp_path, monkeypatch):
    """Both would be a-b-c: the second submit file would replace the first."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="b-c and c would both write"):
        _batch_two_streams({"b-c": "a", "c": "a-b"})
    assert not Path("slurm").exists()


@pytest.mark.parametrize(("scheduler", "task", "free"), [("slurm", 3, 0), ("htcondor", 0, 3)])
def test_a_stream_named_like_an_array_task_of_another_is_refused(scheduler, task, free, tmp_path, monkeypatch):
    """Task 3 of bns and the job of bns-3 would print to one file. Slurm numbers three tasks from 1, HTCondor from 0."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match=f"bns and bns-{task} would both write .*bns-{task}.output"):
        _batch_two_streams({"bns": "mdc", f"bns-{task}": "mdc"}, scheduler, n_chunks=3)
    assert not Path(scheduler).exists()
    _batch_two_streams({"bns": "mdc", f"bns-{free}": "mdc"}, scheduler, n_chunks=3)


@pytest.mark.parametrize(
    ("scheduler", "link"), [("slurm", "error/x-c.error"), ("htcondor", "error/x-c.error"), ("htcondor", "log/x-c.log")]
)
def test_a_log_that_is_a_link_to_another_job_s_is_refused(scheduler, link, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path(scheduler, link)
    path.parent.mkdir(parents=True)
    path.symlink_to(tmp_path / scheduler / "output/y-d.output")
    with pytest.raises(ValueError, match="c and d would both write"):
        _batch_two_streams({"c": "x", "d": "y"}, scheduler)
    assert not Path(scheduler, "submit").exists()


@pytest.mark.parametrize("link", ["output/mdc-bns-1.output", "output/mdc-bns-2.output", "error/mdc-bns-1.error"])
def test_two_logs_of_one_array_that_are_one_file_are_refused(link, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    path = Path("slurm", link)
    path.parent.mkdir(parents=True)
    path.symlink_to(tmp_path / "slurm/output/mdc-bns-3.output")
    with pytest.raises(ValueError, match="mdc-bns would write two of its files"):
        _batch_two_streams({"bns": "mdc", "bbh": "mdc"}, n_chunks=3)
    assert not Path("slurm/submit").exists()


@pytest.mark.parametrize("job_name", ["../submit/a", "../output/x", "/a"])
def test_a_job_name_that_holds_a_path_is_refused(job_name, tmp_path, monkeypatch):
    """Its files would be outside the job directories, where two jobs can share a submit file or a log."""
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="cannot hold a path"):
        _batch_two_streams({"c": "x-b", "b-c": job_name})
    assert not Path("slurm").exists()


def test_batch_refuses_a_split_the_jobs_would_refuse_and_writes_nothing(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    config = _config()
    _without_seed(config)
    config["batch"] = {"chunks": {"enabled": True, "n-chunks": 2}}

    with pytest.raises(ValueError, match="same population"):
        _batch(Path(_write("config.yaml", config)))
    assert not Path("slurm").exists()
