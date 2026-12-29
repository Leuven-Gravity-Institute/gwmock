"""``gwmock run``: a data challenge from one configuration to merged, sealed strain."""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import numpy as np
import pytest
import typer
import yaml
from typer.testing import CliRunner

from gwmock.cli import simulate_utils
from gwmock.cli.main import app
from gwmock.cli.pipeline import Pipeline, PipelineError, _ranges
from gwmock.cli.utils.checkpoint import CheckpointManager
from gwmock.utils.errors import DeterministicRefusalError

pytestmark = pytest.mark.requires_gwpy

#: 128 bits, as the seal wants it.
_SEED = 0xD1CEB0075C0FFEE5EED5EED5EED5EED1

CHALLENGE: dict[str, Any] = {
    "seed": _SEED,
    "globals": {
        "simulator-arguments": {
            "sampling-frequency": 256,
            "duration": 8,
            "total-duration": 16,
            "start-time": 1_000_000_000,
        },
    },
    "output": {
        "file_name": "E-{{ detectors }}_STRAIN_{{ component }}-{{ start_time }}-{{ duration }}.hdf5",
        "arguments": {"channel": "{{ detectors }}:RAW"},
    },
    "sources": {
        "burst": {
            "population": {
                "backend": "gwmock_pop.simulators:StandardCandleBurstPopulation",
                "arguments": {
                    "energy": 1.0e-6,
                    "components": [
                        {
                            "family": {"burst_model": "sine_gaussian", "frequency": 36.0, "quality_factor": 9.0},
                            "rate_density": 3.0e13,
                            "max_distance": 5.0,
                        }
                    ],
                },
            },
            "signal": {"backend": "burst", "minimum-frequency": 10},
        },
    },
    "networks": {
        "one": {
            "detectors": ["H1"],
            "noise": {"arguments": {"psd_file": "ET_10_full_cryo_psd", "fill_below_cutoff": True}},
            "sources": ["burst"],
        },
        "two": {
            "detectors": ["V1"],
            "noise": {"arguments": {"psd_file": "ET_10_full_cryo_psd", "fill_below_cutoff": True}},
            "sources": ["burst"],
        },
    },
}
_BLIP = {
    "kind": "blip",
    "rate": 0.2,
    "amplitude_distribution": {"distribution": "lognormal", "mean": 1.0e-21, "std": 0.0},
    "width": 0.01,
}
_BATCH = {
    "slurm": {"scheduler": "slurm", "job-name": "mdc", "resources": {"mem": "4GB"}, "submit": {"time": "1:00:00"}},
    "htcondor": {"scheduler": "htcondor", "job-name": "mdc", "resources": {"request_memory": "4GB"}},
}


@pytest.fixture
def challenge(tmp_path, monkeypatch) -> dict[str, Any]:
    monkeypatch.chdir(tmp_path)
    return copy.deepcopy(CHALLENGE)


def _write(challenge: dict[str, Any]) -> Path:
    path = Path("mdc.yaml")
    path.write_text(yaml.safe_dump(challenge, sort_keys=False))
    return path


def _run(*arguments: str, code: int = 0) -> str:
    result = CliRunner().invoke(app, ["run", "mdc.yaml", *arguments])
    assert result.exit_code == code, result.output
    return result.output


def _with_batch(challenge: dict[str, Any], scheduler: str) -> dict[str, Any]:
    challenge["batch"] = {
        **copy.deepcopy(_BATCH[scheduler]),
        "stages": {"merge": {"chunks": {"enabled": True, "n-chunks": 2}}},
    }
    challenge["sources"]["burst"]["batch"] = {"chunks": {"enabled": True, "n-chunks": 3}}
    challenge["seal"] = {}
    challenge["globals"]["simulator-arguments"]["total-duration"] = 32  # a run has at least a segment for each part
    return challenge


def _done(pipeline: Pipeline, *tasks: str) -> None:
    for task in tasks:
        marker = pipeline._marker(task)
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text("{}")


def _strain(path: Path) -> np.ndarray:
    import h5py  # not on every Python version that the tests run on

    values = []
    with h5py.File(path) as file:
        file.visititems(lambda _, item: values.append(item[()]) if isinstance(item, h5py.Dataset) else None)
    return np.concatenate([np.ravel(value) for value in values if np.issubdtype(np.asarray(value).dtype, np.floating)])


# ----- on this machine


def test_a_configuration_becomes_merged_strain_and_a_sealed_release(challenge):
    challenge["seal"] = {}
    _write(challenge)
    _run()
    frames = {f"{n}/E-{d}_STRAIN-{t}-8.hdf5" for n, d in (("one", "H1"), ("two", "V1")) for t in (10**9, 10**9 + 8)}
    released = {str(p.relative_to("release")) for p in Path("release").rglob("*") if p.is_file()}
    assert released == {*frames, "SHA256SUMS"}
    with tarfile.open("withheld.tar") as tar:
        names = set(tar.getnames())
    assert {"mdc.yaml", "events/burst.json", "SALT"} <= names
    assert {f"strain-records/{Path(frame).with_suffix('.metadata.yaml')}" for frame in frames} <= names
    assert any(re.fullmatch(r"metadata/two/burst/.*\.metadata\.json", name) for name in names)
    assert not any(name.endswith((".hdf5", ".gwf")) for name in names)
    # Everything is done: nothing is run or sealed again.
    archive = Path("withheld.tar").read_bytes()
    assert "Everything has finished" in _run()
    assert Path("withheld.tar").read_bytes() == archive


def test_without_a_seal_section_nothing_is_released(challenge):
    _write(challenge)
    _run()
    assert len(list(Path("output").glob("*/strain/*.hdf5"))) == 4
    assert not Path("release").exists()
    assert not Path("withheld.tar").exists()


def test_the_sampled_events_are_those_in_the_records(challenge):
    _write(challenge)
    _run()
    sampled = json.loads(Path("pipeline/events/burst.json").read_text())
    assert sampled["n_events"] == len(sampled["events"]) > 0
    for network in ("one", "two"):
        for record in Path(f"metadata/{network}/burst").glob("*.metadata.json"):
            assert json.loads(record.read_text())["population"]["events_sha256"] == sampled["events_sha256"]


def _drawing(monkeypatch, change):
    """Let every machine after the one that samples draw its events with *change* applied to the numbers."""
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator

    build = AdapterOrchestrator._build_population_context.__func__

    def changed(cls, *arguments):
        events, *others = build(cls, *arguments)
        events = [{k: change(v) if isinstance(v, float) else v for k, v in event.items()} for event in events]
        return events, *others

    monkeypatch.setattr(AdapterOrchestrator, "_build_population_context", classmethod(changed))


def test_processors_that_round_differently_give_the_same_events(challenge, monkeypatch):
    _write(_with_batch(challenge, "slurm"))
    _run("--task", "sample")
    sampled = json.loads(Path("pipeline/events/burst.json").read_text())
    assert sampled["n_events"] > 1
    with monkeypatch.context() as other_machine:
        _drawing(other_machine, lambda value: math.nextafter(value, math.inf))
        _run("--task", "generate:one-burst:1/3")
    _run("--local")
    records = [json.loads(p.read_text()) for p in Path("metadata").rglob("*.metadata.json")]
    digests = {r["population"]["events_sha256"] for r in records if (r.get("population") or {}).get("events_sha256")}
    assert digests == {sampled["events_sha256"]}


def test_a_population_that_changed_after_the_sampling_is_refused(challenge, monkeypatch):
    _write(challenge)
    _run("--task", "sample")
    _drawing(monkeypatch, lambda value: value * (1 + 1e-6))
    assert "other events than the sampled ones" in " ".join(_run("--task", "generate:two-burst", code=1).split())
    assert not Path("output/two/burst").exists()


def test_a_whole_number_in_place_of_a_float_is_refused(challenge, monkeypatch):
    """They are equal, but the records would give another digest and the merge refuse them after all jobs."""
    _write(challenge)
    _run("--task", "sample")
    _drawing(monkeypatch, lambda value: int(value) if value == 9 else value)  # the quality factor
    assert "other events than the sampled ones" in " ".join(_run("--task", "generate:two-burst", code=1).split())


@pytest.mark.parametrize("task", ["generate:two-burst", "merge:two"])
def test_other_events_than_the_sampled_ones_are_refused(challenge, task):
    _write(challenge)
    _run("--task", "sample")
    if task.startswith("merge"):
        _run("--task", "generate:two-noise")
        _run("--task", "generate:two-burst")
    file = Path("pipeline/events/burst.json")
    file.write_text(json.dumps({**json.loads(file.read_text()), "events_sha256": "0" * 64}))
    assert "burst" in _run("--task", task, code=1)
    assert not Path("output/two/strain").exists()
    assert Path("output/two/burst").exists() == task.startswith("merge")


def test_the_same_command_goes_on_after_a_failure(challenge, monkeypatch):
    import gwmock.cli.simulate as simulate_module

    _write(challenge)
    ran: list[str] = []
    simulate = simulate_module._simulate_impl

    def failing_once(config, *, streams, **options):
        ran.append(streams[0])
        if streams == ["one-burst"] and ran.count("one-burst") == 1:
            raise simulate_module.typer.Exit(1)
        simulate(config, streams=streams, **options)

    monkeypatch.setattr(simulate_module, "_simulate_impl", failing_once)
    assert "generate:one-burst failed" in _run(code=1)
    _run()
    assert ran == ["one-noise", "one-burst", "one-burst", "two-noise", "two-burst"]
    assert len(list(Path("output").glob("*/strain/*.hdf5"))) == 4


# ----- a configuration that changes, or cannot work


def test_a_changed_configuration_is_refused_unless_only_its_jobs_differ(challenge):
    _write(challenge)
    _run("--task", "sample")
    challenge["batch"] = _BATCH["slurm"]
    _write(challenge)
    _run("--dry-run")
    challenge["seed"] += 1
    _write(challenge)
    assert "was changed" in _run("--dry-run", code=1)
    assert "was changed" in _run("--task", "generate:two-burst", code=1)


def test_a_configuration_can_change_while_nothing_is_done(challenge):
    pipeline = Pipeline(_write(challenge))
    pipeline._start()
    challenge["seed"] += 1
    _write(challenge)
    _run("--dry-run")


def test_another_number_of_parts_is_refused_once_a_stream_has_begun(challenge):
    _with_batch(challenge, "slurm")
    pipeline = Pipeline(_write(challenge))
    pipeline._start()
    _done(pipeline, "sample")
    challenge["sources"]["burst"]["batch"]["chunks"]["n-chunks"] = 4
    _write(challenge)
    _run("--dry-run")  # sampled, but no part has begun
    _done(pipeline, "generate:one-burst:2/3")
    assert "'one-burst' was started in 3 part(s)" in _run("--dry-run", code=1)


def _of_the_earlier_version(pipeline: Pipeline) -> None:
    """Take the note of the split out of the state, which an earlier version did not write."""
    state = json.loads(pipeline._state_file.read_text())
    assert state.pop("split") == "time"
    pipeline._state_file.write_text(json.dumps(state))


def test_a_stream_that_an_earlier_version_left_unfinished_is_refused(challenge):
    """Its parts hold events, and the ones to come would hold time."""
    _with_batch(challenge, "slurm")
    pipeline = Pipeline(_write(challenge))
    pipeline._start()
    _done(pipeline, "sample", "generate:one-burst:2/3")
    _run("--dry-run")
    _of_the_earlier_version(pipeline)
    for arguments in (("--dry-run",), ("--local",), ("--task", "generate:one-burst:1/3")):
        assert "'one-burst' was started by an earlier version of gwmock" in _run(*arguments, code=1)
    _done(pipeline, "generate:one-burst:1/3", "generate:one-burst:3/3")
    _run("--dry-run")  # all its parts are of one version


def test_a_stream_that_an_earlier_version_did_not_begin_is_split_by_time(challenge):
    _with_batch(challenge, "slurm")
    pipeline = Pipeline(_write(challenge))
    _run("--task", "sample")
    _of_the_earlier_version(pipeline)
    for index in (1, 2, 3):
        _run("--task", f"generate:one-burst:{index}/3")


@pytest.mark.parametrize("earlier", [False, True])
def test_the_number_of_parts_can_change_until_the_first_task_given_by_hand(challenge, earlier):
    _with_batch(challenge, "slurm")
    pipeline = Pipeline(_write(challenge))
    _run("--task", "sample")
    if earlier:
        _of_the_earlier_version(pipeline)
    challenge["sources"]["burst"]["batch"]["chunks"]["n-chunks"] = 2
    _write(challenge)
    _run("--task", "generate:one-burst:1/2")
    _run("--dry-run")
    _run("--task", "generate:one-burst:2/2")


def test_a_seed_that_can_be_guessed_is_refused_before_any_work(challenge):
    challenge["seal"] = {}
    challenge["seed"] = 20250101
    _write(challenge)
    assert "seed" in _run(code=1)
    assert not Path("output").exists()


@pytest.mark.parametrize(
    ("seal", "message"),
    [
        ({"directory": "used"}, "not merged strain, such as notes.txt"),
        ({"archive": "used/notes.txt"}, "exists already"),
        ({"directory": "new", "archive": "new/withheld.tar"}, "outside the release directory"),
        ({"dir": "x"}, "dir"),
        ({"archive": ""}, "must be a path"),
        ({"archive": "SHA256SUMS"}, "cannot be named 'SHA256SUMS'"),
        ({"archive": "kept/one"}, "cannot be named 'one'"),
        ({"archive": "pipeline/withheld.tar"}, "overlaps"),
        ({"archive": "output"}, "overlaps"),
        ({"archive": "metadata"}, "overlaps"),
        ({"archive": "output/one/withheld.tar"}, "overlaps"),
        ({"directory": "sealing/release", "archive": "sealing"}, "cannot be inside the archive"),
        ({"directory": "."}, "outside the release directory"),
        ({"directory": "metadata/release"}, "overlaps"),
        ({"directory": "output/one"}, "overlaps"),
        ({"directory": "sealed"}, "not merged strain, such as SHA256SUMS"),
        ({"directory": "folders"}, "not merged strain, such as empty"),
        ({"directory": "used/notes.txt"}, "notes.txt is not a directory you can write to"),
        ({"directory": "used/notes.txt/release"}, "notes.txt is not a directory you can write to"),
        ({"archive": "used/notes.txt/withheld.tar"}, "notes.txt is not a directory you can write to"),
        ({"directory": "locked/release"}, "locked is not a directory you can write to"),
    ],
)
def test_a_seal_that_would_be_refused_is_refused_before_any_work(challenge, seal, message):
    Path("used").mkdir()
    Path("used/notes.txt").write_text("mine")
    Path("folders/empty").mkdir(parents=True)
    Path("sealed").mkdir()
    Path("sealed/SHA256SUMS").touch()
    Path("locked").mkdir(mode=0o500)
    challenge["seal"] = seal
    _write(challenge)
    assert message in _run(code=1).replace("\n", " ")
    assert not Path("output").exists()


@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("E-{{ detectors }}.private.{{ start_time }}.hdf5", "one/E-H1.private.1000000000.hdf5: it would be taken for"),
        ("E-{{ detectors }}\\{{ start_time }}.hdf5", "a newline or a backslash"),
    ],
)
def test_a_name_that_the_seal_refuses_is_refused_before_any_work(challenge, name, message):
    challenge["merge"] = {"file_name": name}
    challenge["seal"] = {}
    _write(challenge)
    assert message in " ".join(_run(code=1).split())
    assert not Path("output").exists()
    del challenge["seal"]
    _write(challenge)
    _run("--dry-run")


def test_a_network_named_as_the_checksum_file_is_not_sealed(challenge):
    challenge["seal"] = {}
    challenge["networks"]["SHA256SUMS"] = challenge["networks"].pop("one")
    _write(challenge)
    assert "cannot be named 'SHA256SUMS'" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


@pytest.mark.parametrize("channel", ["{{ detectors }}.private.X:RAW", ["H1.private.X:RAW", "V1.private.X:RAW"]])
def test_a_detector_name_in_the_channel_is_checked_for_the_seal(challenge, channel):
    """The merged files are named after what the channels call the detectors."""
    challenge["seal"] = {}
    challenge["output"]["arguments"]["channel"] = channel
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    for network in challenge["networks"].values():
        network["detectors"] = ["H1", "V1"]
    _write(challenge)
    assert "one/E-H1.private.X_STRAIN-1000000000-8.hdf5: it would be taken for" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


@pytest.mark.parametrize("sealed", [True, False])
@pytest.mark.parametrize("detectors", [["H1"], ["H1", "V1"]])
@pytest.mark.parametrize("channel", ["{{ num_of_channels }}.private.X:RAW", "{{ counter }}:RAW", "MOCK:RAW"])
def test_a_channel_that_does_not_tell_its_detector_is_refused(challenge, channel, detectors, sealed):
    challenge["output"]["arguments"]["channel"] = channel
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    challenge["networks"]["one"]["detectors"] = detectors
    if sealed:
        challenge["seal"] = {}
    _write(challenge)
    assert "needs the detector before the colon, as in '{{ detectors }}:STRAIN'" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


@pytest.mark.parametrize(
    ("channel", "detectors"),
    [
        *(
            (channel, detectors)
            for detectors in (["H1"], ["H1", "V1"])
            for channel in (
                None,
                "",
                5,
                [],
                "RAW",
                ":RAW",
                "{{ detectors }}",
                "{{ detectors }}_RAW",
                ["RAW"],
                ["H1_RAW"],
            )
        ),
        (["V1:RAW"], ["H1"]),  # another detector
        (["H1:RAW", "V1:RAW"], ["H1"]),
        (["H1:RAW"], ["H1", "V1"]),
        (["H1:RAW", "H1:RAW"], ["H1", "V1"]),
        (["V1:RAW", "H1:RAW"], ["H1", "V1"]),  # another order
        (["H1V1:RAW", "H1V1:RAW"], ["H1", "V1"]),
        (["H1:RAW", "V1_RAW"], ["H1", "V1"]),
        ("H1:RAW", ["H1", "V1"]),
    ],
)
def test_channels_without_one_name_for_each_detector_are_refused(challenge, channel, detectors):
    """They made a stream's job, or the merge after all of them, fail, or gave data another detector's name."""
    challenge["output"]["arguments"]["channel"] = channel
    if channel is None:
        del challenge["output"]["arguments"]["channel"]
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    challenge["networks"]["one"]["detectors"] = detectors
    del challenge["networks"]["two"]
    _write(challenge)
    assert "one such name for each detector" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


@pytest.mark.parametrize("stream", ["noise", "sources"])
@pytest.mark.parametrize("channel", ["V1:RAW", "MOCK:RAW", "RAW"])
def test_the_channel_of_a_network_with_one_stream_is_checked(challenge, stream, channel):
    """The merge would give the data of H1 the name of V1."""
    challenge["output"]["arguments"]["channel"] = channel
    challenge["networks"] = {"one": {"detectors": ["H1"], stream: challenge["networks"]["one"][stream]}}
    _write(challenge)
    assert "one such name for each detector" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


@pytest.mark.parametrize("detectors", [["H1"], ["H1", "V1"]])
@pytest.mark.parametrize("channel", ["{{ component }}_{{ detectors }}:RAW", "{{ detectors }}:RAW_{{ component }}"])
def test_streams_with_different_channels_are_refused(challenge, channel, detectors):
    """The merge refused them, after all jobs."""
    challenge["output"]["arguments"]["channel"] = channel
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    challenge["networks"]["one"]["detectors"] = detectors
    _write(challenge)
    output = " ".join(_run(code=1).split())
    for component in ("NOISE", "BURST"):
        assert channel.replace("{{ component }}", component) in output
    assert "must be the same in all streams" in output
    assert not Path("output").exists()


@pytest.mark.parametrize(
    "variable",
    [
        "start_time",
        "duration",
        "sampling_frequency",
        "counter",
        "minimum_frequency",
        "_source_type",
        "_population_seed",
    ],
)
@pytest.mark.parametrize("template", ["{{ detectors }}_{{ %s }}:RAW", "{{ detectors }}:RAW_{{ %s }}"])
@pytest.mark.parametrize("listed", [False, True])
def test_a_channel_with_another_variable_is_refused(challenge, template, variable, listed):
    """Its value can differ between streams, parts or files, which the merge refused after all jobs."""
    channel = template % variable
    challenge["output"]["arguments"]["channel"] = [channel.replace("{{ detectors }}", "H1")] if listed else channel
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    _write(challenge)
    output = " ".join(_run(code=1).split())
    assert "takes no template variable but '{{ detectors }}'" in output
    assert f"'{variable}' not found" in output
    assert not Path("output").exists()


@pytest.mark.parametrize("channel", ["{{ detectors }}:{{ component | lower }}", ["H1:{{ component | lower }}"]])
def test_a_filter_in_a_channel_is_refused(challenge, channel):
    """The noise job failed on it, and its retry on the files that the first attempt had left."""
    challenge["output"]["arguments"]["channel"] = channel
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    _write(challenge)
    assert "has a placeholder that is no variable's name" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


@pytest.mark.parametrize("detectors", [["H1"], ["H1", "V1"]])
@pytest.mark.parametrize("listed", [False, True])
def test_a_second_colon_in_a_noise_channel_is_refused(challenge, detectors, listed):
    """The noise backend refuses it, in the job."""
    channel = [f"{detector}:A:B" for detector in detectors] if listed else "{{ detectors }}:A:B"
    challenge["output"]["arguments"]["channel"] = channel
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    challenge["networks"]["one"]["detectors"] = detectors
    del challenge["networks"]["two"]
    _write(challenge)
    assert "noise channels take one colon" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


@pytest.mark.parametrize("channel", ["{{ detectors }}:RAW", ["H1:RAW_A", "V1:RAW_B"], "{{ detectors }}_SITE:RAW"])
def test_channels_with_one_name_for_each_detector_are_merged(challenge, channel):
    challenge["output"]["arguments"]["channel"] = channel
    challenge["merge"] = {"channel": "{{ detectors }}:STRAIN"}
    challenge["networks"]["one"]["detectors"] = ["H1", "V1"]
    del challenge["networks"]["two"]
    _write(challenge)
    _run("--local")
    assert len(list(Path("output/one/strain").glob("*.hdf5"))) == 4  # two detectors, two segments


@pytest.mark.parametrize(
    ("channel", "written"),
    [
        ("MOCK:NOISE", "H1:MOCK:NOISE"),
        ("{{ detectors }}_SITE:NOISE", "H1_SITE:NOISE"),
        ("{{ detectors }}_NOISE", "H1:H1_NOISE"),
    ],
)
def test_the_noise_channel_of_a_single_detector_has_its_name_once(challenge, channel, written):
    challenge["output"]["arguments"]["channel"] = channel
    del challenge["networks"]["one"]["sources"], challenge["networks"]["two"]
    result = CliRunner().invoke(app, ["simulate", str(_write(challenge))])  # 'gwmock run' takes only the second one
    assert result.exit_code == 0, result.output
    record = json.loads(next(Path("metadata").rglob("*-0.metadata.json")).read_text())
    assert [output["channels"] for output in record["outputs"]] == [[written]]
    import h5py

    names: list[str] = []
    with h5py.File(record["outputs"][0]["path"]) as file:
        file.visit(names.append)
    assert any(name.split("/")[0] == written for name in names), names


@pytest.mark.parametrize("detectors", [["H1"], ["H1", "V1"]])
def test_the_names_checked_for_the_seal_are_those_of_the_merged_files(challenge, detectors):
    from gwmock.cli.merge_networks import first_merged_names

    challenge["output"]["arguments"]["channel"] = "{{ detectors }}_SITE:RAW"
    challenge["networks"]["one"]["detectors"] = detectors
    pipeline = Pipeline(_write(challenge))
    _run("--local")
    for network, strain in pipeline.strains.items():
        written = {path.name for path in Path(f"output/{network}/strain").glob("*-1000000000-*.hdf5")}
        assert written == set(first_merged_names(strain, pipeline.streams)) != set()


@pytest.mark.parametrize("where", ["here", "dry run", "scheduler"])
def test_noise_that_is_silent_below_its_cutoff_is_not_sealed(challenge, monkeypatch, where):
    del _with_batch(challenge, "slurm")["networks"]["two"]["noise"]["arguments"]["fill_below_cutoff"]
    _write(challenge)
    monkeypatch.setattr(Pipeline, "_check_scheduler", lambda _: None)
    monkeypatch.setattr(Pipeline, "_submit_slurm", lambda *_: pytest.fail("it was submitted"))
    options = {"here": ["--local"], "dry run": ["--dry-run"], "scheduler": []}[where]
    shown = " ".join(_run(*options, code=1).split())
    assert "network 'two' would be almost silent below 2 Hz" in shown
    assert "'fill_below_cutoff: true' in networks.two.noise.arguments" in shown
    assert not Path("pipeline/events").exists()


@pytest.mark.parametrize(
    "arguments",
    [
        {"fill_below_cutoff": True},
        {"fill-below-cutoff": True},
        {"fill_below_cutoff": False},
        {"low_frequency_cutoff": 0},
    ],
)
def test_noise_whose_low_band_was_decided_on_is_sealed(challenge, arguments):
    challenge["seal"] = {}
    challenge["networks"]["two"]["noise"]["arguments"] = {"psd_file": "ET_10_full_cryo_psd", **arguments}
    Pipeline(_write(challenge))._check_seal()


def test_the_noise_that_a_configuration_fills_reaches_below_its_cutoff(challenge):
    """Both networks have the cutoff; only the first has the fill."""
    for name, fill in (("one", True), ("two", False)):
        challenge["networks"][name] = {
            "detectors": ["H1"],
            "noise": {
                "arguments": {"psd_file": "ET_10_full_cryo_psd", "low_frequency_cutoff": 30, "fill_below_cutoff": fill}
            },
        }
    del challenge["sources"]
    _write(challenge)
    _run()

    def low_part(network: str) -> float:
        """The amplitude below 15 Hz relative to that at 40 to 60 Hz."""
        (path,) = Path(f"output/{network}/strain").glob("*-1000000000-8.hdf5")
        strain = _strain(path)[: 8 * 256]
        amplitude = np.abs(np.fft.rfft(strain * np.hanning(strain.size)))
        return amplitude[8:120].mean() / amplitude[320:480].mean()

    assert low_part("one") > 0.3
    assert low_part("two") < 0.03


def test_unfilled_noise_is_not_refused_without_a_seal(challenge):
    del challenge["networks"]["two"]["noise"]["arguments"]["fill_below_cutoff"]
    Pipeline(_write(challenge))._check_seal()


@pytest.mark.parametrize(("without", "left"), [("noise", "one-burst"), ("sources", "one-noise")])
def test_a_network_that_would_show_one_component_is_not_sealed(challenge, without, left):
    challenge["seal"] = {}
    del challenge["networks"]["one"][without]
    _write(challenge)
    assert f"released as {left} alone" in _run(code=1).replace("\n", " ")
    assert not Path("output").exists()


def test_a_task_waits_for_the_ones_it_needs(challenge):
    _write(challenge)
    assert "needs sample" in _run("--task", "generate:one-noise", code=1)
    assert "There is no task 'merge:three'" in _run("--task", "merge:three", code=1)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda c: c.pop("batch") and c["sources"]["burst"].update(batch=_BATCH["slurm"]), "Give 'batch' at the top"),
        (lambda c: c["sources"]["burst"]["batch"].update(scheduler="htcondor"), "the same for all jobs"),
        (lambda c: c["batch"]["stages"].update(generate={}), "does not take generate"),
    ],
)
def test_batch_settings_that_cannot_work_are_refused(challenge, change, message):
    _with_batch(challenge, "slurm")
    change(challenge)
    _write(challenge)
    assert message in _run("--dry-run", code=1).replace("\n", " ")


# ----- schedulers


@pytest.fixture
def programs(tmp_path_factory, monkeypatch):
    """Stand-ins for the schedulers' programs, which log their calls and answer from files."""
    directory = tmp_path_factory.mktemp("bin")
    log = directory / "calls"
    log.touch()

    def add(name: str, body: str) -> None:
        file = directory / name
        file.write_text(f'#!/bin/bash\necho "{name} $*" >> {log}\n{body}\n')
        file.chmod(file.stat().st_mode | stat.S_IXUSR)

    add("squeue", f"cat {directory}/running 2>/dev/null; exit 0")
    add(
        "sbatch",
        f'[ ! -e {directory}/refuse ] || ! grep -q "$(cat {directory}/refuse)" <<<"$*" || exit 1\n'
        f"echo $((100 + $(grep -c ^sbatch {log})))",
    )
    add("scancel", "")
    add("condor_ping", f"[ ! -e {directory}/refuse ] || {{ echo no ticket; exit 1; }}")
    add("condor_submit_dag", 'touch "$1.dagman.log"; echo "1 job(s) submitted to cluster 77."')
    monkeypatch.setenv("PATH", f"{directory}:/usr/bin:/bin")
    return directory


def _calls(programs: Path, name: str) -> list[str]:
    return [line for line in (programs / "calls").read_text().splitlines() if line.startswith(f"{name} ")]


def test_slurm_jobs_wait_for_the_ones_they_need(challenge, programs):
    _write(_with_batch(challenge, "slurm"))
    _run()
    calls = [(Path(call.split()[-1]).stem, re.findall(r"afterok:(\S+)", call)) for call in _calls(programs, "sbatch")]
    assert calls == [
        ("sample", []),  # 101
        ("generate-one-noise", ["101"]),
        ("generate-one-burst", ["101"]),
        ("generate-two-noise", ["101"]),
        ("generate-two-burst", ["101"]),
        ("merge-one", ["102:103"]),
        ("merge-two", ["104:105"]),
        ("seal", ["106:107"]),
    ]
    assert all("--kill-on-invalid-dep=yes" in call for call in _calls(programs, "sbatch")[1:])
    script = Path("pipeline/jobs/0001/generate-one-burst.submit").read_text()
    assert "#SBATCH --array=1-3\n" in script
    assert "#SBATCH --mem=4GB\n" in script
    assert f'run {Path("mdc.yaml").resolve()} --task "generate:one-burst:${{SLURM_ARRAY_TASK_ID}}/3"' in script
    assert f"\ncd {Path.cwd()} || exit 1\n" in script
    assert "#SBATCH --array=1-2\n" in Path("pipeline/jobs/0001/merge-one.submit").read_text()
    assert "--array" not in Path("pipeline/jobs/0001/sample.submit").read_text()


def test_nothing_is_submitted_while_slurm_does_not_answer(challenge, programs):
    """The jobs of an earlier submission could still be running."""
    (programs / "squeue").write_text("#!/bin/bash\necho controller is down >&2; exit 1\n")
    _write(_with_batch(challenge, "slurm"))
    message = " ".join(_run(code=1).split())
    assert "Slurm does not say which jobs are running: controller is down" in message
    assert not _calls(programs, "sbatch")


def test_only_what_has_not_finished_is_submitted_again(challenge, programs):
    path = _write(_with_batch(challenge, "slurm"))
    _run()
    pipeline = Pipeline(path)
    _done(pipeline, "sample", "generate:one-noise", "generate:one-burst:1/3", "generate:one-burst:3/3")
    _done(pipeline, "generate:two-noise", *(f"generate:two-burst:{k}/3" for k in (1, 2, 3)))
    (programs / "running").write_text("105\n")
    assert "have not ended: 105" in _run(code=1).replace("\n", " ")
    (programs / "running").write_text("999\n")
    (programs / "calls").write_text("")
    _run()
    calls = [(Path(c.split()[-1]).stem, re.findall(r"afterok:(\S+)", c)) for c in _calls(programs, "sbatch")]
    assert calls == [("generate-one-burst", []), ("merge-one", ["101"]), ("merge-two", []), ("seal", ["102:103"])]
    assert "#SBATCH --array=2\n" in Path("pipeline/jobs/0002/generate-one-burst.submit").read_text()


def test_jobs_on_another_cluster_of_the_site_are_found_and_cancelled_there(challenge, programs):
    _with_batch(challenge, "slurm")["batch"]["submit"]["clusters"] = "far"
    _write(challenge)
    (programs / "refuse").write_text("generate-two-burst")
    _run(code=1)
    assert _calls(programs, "scancel") == ["scancel --clusters=far 101 102 103 104"]
    (programs / "refuse").unlink()
    _run()
    (programs / "running").write_text("108\n")
    assert "scancel --clusters=far 108" in _run(code=1).replace("\n", " ")
    assert all(call.endswith("--clusters=far") for call in _calls(programs, "squeue"))


def test_the_cluster_slurm_chose_is_asked_for_its_jobs(challenge, programs):
    sbatch = programs / "sbatch"
    sbatch.write_text(re.sub(r"echo (\$\(\(.*\)\))$", r'echo "\1;far"', sbatch.read_text(), flags=re.M))
    _write(_with_batch(challenge, "slurm"))
    _run()
    assert "afterok:101 " in _calls(programs, "sbatch")[1]
    (programs / "running").write_text("101\n")
    assert "scancel --clusters=far 101" in _run(code=1).replace("\n", " ")


@pytest.mark.parametrize(("shared", "burst"), [("near", "far"), (None, "far"), ("near,far", None)])
def test_jobs_on_several_clusters_are_refused(challenge, programs, shared, burst):
    _with_batch(challenge, "slurm")
    if shared:
        challenge["batch"]["submit"]["clusters"] = shared
    if burst:
        challenge["sources"]["burst"]["batch"]["submit"] = {"clusters": burst}
    _write(challenge)
    assert "one Slurm cluster" in _run(code=1).replace("\n", " ")
    assert "one Slurm cluster" in _run("--dry-run", code=1).replace("\n", " ")
    assert not _calls(programs, "sbatch")


def test_a_limit_on_running_tasks_is_kept(challenge, programs):
    _with_batch(challenge, "slurm")["sources"]["burst"]["batch"]["submit"] = {"array": "1-3%2"}
    _write(challenge)
    _run("--dry-run")
    script = Path("pipeline/dry-run/generate-one-burst.submit").read_text()
    assert re.findall("--array=.*", script) == ["--array=1-3%2"]


def _limited(challenge: dict[str, Any], scheduler: str) -> dict[str, Any]:
    config = _with_batch(challenge, scheduler)
    config["sources"]["burst"]["batch"]["chunks"]["max-running"] = 2
    config["batch"]["stages"]["merge"]["chunks"]["max-running"] = 1
    return config


def test_no_more_parts_run_at_once_than_max_running_on_slurm(challenge, programs):
    path = _write(_limited(challenge, "slurm"))
    _run()
    jobs = Path("pipeline/jobs/0001")
    arrays = {file.stem: re.findall("--array=(.*)", file.read_text()) for file in jobs.glob("*.submit")}
    assert {name: found for name, found in arrays.items() if found} == {
        **{f"generate-{network}-burst": ["1-3%2"] for network in ("one", "two")},
        **{f"merge-{network}": ["1-2%1"] for network in ("one", "two")},
    }

    # The limit can change between two submissions.
    _done(Pipeline(path), "sample", "generate:one-burst:2/3")
    challenge["sources"]["burst"]["batch"]["chunks"]["max-running"] = 5
    _write(challenge)
    _run()
    assert "--array=1,3%5\n" in Path("pipeline/jobs/0002/generate-one-burst.submit").read_text()


def test_no_more_parts_run_at_once_than_max_running_on_htcondor(challenge, programs):
    _write(_limited(challenge, "htcondor"))
    _run()
    text = Path("pipeline/jobs/0001/pipeline.dag").read_text()
    limits = dict(re.findall(r"^MAXJOBS (\S+) (\d+)$", text, re.M))
    parts: dict[str, set[str]] = {}
    for node, category in re.findall(r"^CATEGORY (\S+) (\S+)$", text, re.M):
        parts.setdefault(category, set()).add(re.sub(r"^job\d+-", "", node))
    assert set(limits) == set(parts)
    assert sorted((sorted(nodes), limits[category]) for category, nodes in parts.items()) == [
        *((sorted(f"generate-{network}-burst-{part}" for part in (1, 2, 3)), "2") for network in ("one", "two")),
        *((sorted(f"merge-{network}-{part}" for part in (1, 2)), "1") for network in ("one", "two")),
    ]


def test_the_graph_has_no_categories_without_a_limit(challenge, programs):
    _write(_with_batch(challenge, "htcondor"))
    _run("--dry-run")
    assert not re.findall("CATEGORY|MAXJOBS", Path("pipeline/dry-run/pipeline.dag").read_text())


@pytest.mark.parametrize(
    ("batch", "message"),
    [
        ({"chunks": {"enabled": True, "n-chunks": 3, "max-running": 0}}, "greater than or equal to 1"),
        ({"chunks": {"max-running": 2}}, "has 'max-running' but not 'enabled'"),
        ({"chunks": {"enabled": True, "n-chunks": 3, "max-running": 2, "parallel": False}}, "makes it one job"),
        (
            {"chunks": {"enabled": True, "n-chunks": 3, "max-running": 2}, "submit": {"array": "1-3%2"}},
            "both 'array' and 'max-running'",
        ),
    ],
)
def test_a_limit_without_effect_is_refused(challenge, batch, message):
    config = _with_batch(challenge, "slurm")
    config["sources"]["burst"]["batch"] = batch
    _write(config)
    assert message in " ".join(_run("--dry-run", code=1).split())


@pytest.mark.parametrize("chunks", [{"max-running": 2}, {"enabled": True, "n-chunks": 3, "max-running": 2}])
def test_a_limit_for_a_file_without_sources_is_refused(challenge, chunks):
    config = _with_batch(challenge, "slurm")
    del config["sources"], config["seal"]
    for network in config["networks"].values():
        del network["sources"]
    config["batch"]["chunks"] = chunks
    _write(config)
    assert "'max-running' has no effect for any stream that takes the shared 'batch'" in " ".join(
        _run("--dry-run", code=1).split()
    )
    config["batch"]["chunks"] = {**chunks, "enabled": False}
    _write(config)
    _run("--dry-run")


def test_a_shared_limit_that_no_source_takes_is_refused(challenge):
    config = _with_batch(challenge, "slurm")
    config["batch"]["chunks"] = {"enabled": True, "n-chunks": 3, "max-running": 2}
    for source in config["sources"].values():
        source["batch"] = {"chunks": None}
    _write(config)
    output = " ".join(_run("--dry-run", code=1).split())
    assert "'max-running' has no effect for any stream that takes the shared 'batch'" in output


@pytest.mark.parametrize(
    ("chunks", "array"),
    [
        ({}, "1-3%2"),
        ({"max-running": 1}, "1-3%1"),
        ({"max-running": 2}, "1-3%2"),
        ({"max_running": 1, "n_chunks": 4}, "1-4%1"),
        ({"enabled": False}, None),
        ({"enabled": False, "parallel": False}, None),
    ],
)
def test_a_shared_limit_is_a_default_for_the_sources(challenge, chunks, array):
    """A source may set another number, or say that it is not to be split, which keeps the limit for later."""
    config = _with_batch(challenge, "slurm")
    config["batch"]["chunks"] = {"enabled": True, "n-chunks": 3, "max-running": 2}
    config["sources"]["burst"]["batch"] = {"chunks": chunks}
    _write(config)
    _run("--dry-run")
    script = next(Path("pipeline/dry-run").rglob("generate-one-burst*")).read_text()
    assert (f"--array={array}" in script) if array else ("--array" not in script)


def test_a_limit_can_be_kept_for_later(challenge):
    config = _with_batch(challenge, "slurm")
    config["sources"]["burst"]["batch"] = {"chunks": {"enabled": False, "n-chunks": 3, "max-running": 2}}
    _write(config)
    _run("--dry-run")
    assert "--array" not in Path("pipeline/dry-run/generate-one-burst.submit").read_text()


def test_jobs_submitted_before_a_refused_one_are_cancelled(challenge, programs):
    (programs / "refuse").write_text("generate-two-burst")
    _write(_with_batch(challenge, "slurm"))
    assert "were cancelled" in _run(code=1)
    assert _calls(programs, "scancel") == ["scancel 101 102 103 104"]

    # Slurm may need a moment to end them; until then they can still write.
    (programs / "refuse").unlink()
    (programs / "running").write_text("103\n")
    assert "have not ended: 103" in _run(code=1)
    (programs / "running").unlink()
    _run()
    assert json.loads(Path("pipeline/submission.json").read_text())["jobs"][0] == "106"


def test_jobs_that_could_not_be_cancelled_are_not_submitted_again(challenge, programs):
    (programs / "refuse").write_text("generate-two-burst")
    (programs / "scancel").write_text("#!/bin/bash\necho no answer >&2; exit 1\n")
    _write(_with_batch(challenge, "slurm"))
    message = " ".join(_run(code=1).split())
    assert "could not be cancelled: no answer. Cancel them with 'scancel 101 102 103 104'" in message
    (programs / "refuse").unlink()
    (programs / "running").write_text("101\n102\n")
    assert "have not ended: 101, 102" in _run(code=1)
    assert len(_calls(programs, "sbatch")) == 5


def test_a_task_is_not_run_by_hand_while_jobs_are_running(challenge, programs):
    path = _write(_with_batch(challenge, "slurm"))
    _run()
    _done(Pipeline(path), "sample")
    (programs / "running").write_text("102\n")
    assert "have not ended: 102" in _run("--task", "generate:one-burst:1/3", code=1)
    assert not Path("output").exists()


def _graph(file: Path) -> tuple[dict[str, tuple[str, str]], dict[str, set[str]]]:
    """Each node's submit file and task number, and the nodes it waits for."""
    text = re.sub(r"\bjob\d+-", "", file.read_text())  # which keeps the nodes' names apart
    numbers = dict(re.findall(r'^VARS (\S+) part="(\d+)"$', text, re.M))
    nodes = {node: (Path(script).stem, numbers[node]) for node, script in re.findall(r"^JOB (\S+) (\S+)$", text, re.M)}
    waits: dict[str, set[str]] = {node: set() for node in nodes}
    for parents, children in re.findall(r"^PARENT (.*) CHILD (.*)$", text, re.M):
        for child in children.split():
            waits[child].update(parents.split())
    return nodes, waits


def test_the_htcondor_graph_has_every_task_waiting_for_the_ones_it_needs(challenge, programs):
    path = _write(_with_batch(challenge, "htcondor"))
    _run()
    nodes, waits = _graph(Path("pipeline/jobs/0001/pipeline.dag"))
    bursts = {n: {f"generate-{n}-burst-{k}" for k in (1, 2, 3)} for n in ("one", "two")}
    merges = {n: {f"merge-{n}-{k}" for k in (1, 2)} for n in ("one", "two")}
    assert nodes["generate-one-burst-3"] == ("generate-one-burst", "3")
    assert waits == {
        "sample": set(),
        "generate-one-noise": {"sample"},
        "generate-two-noise": {"sample"},
        **{node: {"sample"} for node in bursts["one"] | bursts["two"]},
        **{node: {"generate-one-noise", *bursts["one"]} for node in merges["one"]},
        **{node: {"generate-two-noise", *bursts["two"]} for node in merges["two"]},
        "seal": merges["one"] | merges["two"],
    }
    submit = Path("pipeline/jobs/0001/generate-one-burst.sub").read_text()
    assert f"\ninitialdir = {Path.cwd()}\n" in submit
    assert "\nrequest_memory = 4GB\n" in submit
    wrapper = Path("pipeline/jobs/0001/generate-one-burst.sh")
    assert wrapper.stat().st_mode & stat.S_IXUSR
    assert '--task "generate:one-burst:${part}/3"' in wrapper.read_text()

    # Given again: refused until HTCondor's log says that the graph has ended.
    assert "condor_rm 77" in _run(code=1).replace("\n", " ")
    Path("pipeline/jobs/0001/pipeline.dag.dagman.log").write_text("000 (77.0) submitted\n005 (077.000.000) ended\n")
    _done(Pipeline(path), "sample", "generate:one-burst:2/3")
    _run()
    nodes, waits = _graph(Path("pipeline/jobs/0002/pipeline.dag"))
    assert not {"sample", "generate-one-burst-2"} & set(nodes)
    assert waits["merge-one-1"] == {"generate-one-noise", "generate-one-burst-1", "generate-one-burst-3"}
    assert waits["generate-one-burst-1"] == set()


def test_names_that_look_alike_are_different_nodes(challenge, programs):
    """HTCondor takes no dot in a node's name, and a split job's nodes end in a number as a stream's name can."""
    burst = challenge["sources"]["burst"]
    challenge["sources"].update({"x.y": burst, "x_y": burst, "x-dot-y": burst, "burst-1": burst})
    challenge["networks"]["one"]["sources"] = ["burst", "x.y", "x_y", "x-dot-y", "burst-1"]
    config = _with_batch(challenge, "htcondor")
    config["sources"]["burst"] = {**burst, "batch": {"chunks": {"enabled": True, "n-chunks": 3}}}
    path = _write(config)
    _run("--dry-run")
    text = Path("pipeline/dry-run/pipeline.dag").read_text()
    nodes = re.findall(r"^JOB (\S+) ", text, re.M)
    assert len(nodes) == len(set(nodes)) == sum(len(job.indices) for job in Pipeline(path).jobs.values())
    assert not any("." in node for node in nodes)


def test_a_scheduler_that_refuses_the_user_is_reported_before_anything_is_submitted(challenge, programs):
    (programs / "refuse").touch()
    _write(_with_batch(challenge, "htcondor"))
    assert "no ticket" in _run(code=1)
    assert not _calls(programs, "condor_submit_dag")
    assert not Path("pipeline/jobs").exists()


@pytest.mark.parametrize("scheduler", ["slurm", "htcondor"])
def test_a_dry_run_shows_the_jobs_and_submits_none(challenge, programs, scheduler):
    _write(_with_batch(challenge, scheduler))
    shown = _run("--dry-run")
    assert "generate-one-burst: 3 tasks, after sample" in shown
    assert "seal: 1 task, after merge-one, merge-two" in shown
    assert (programs / "calls").read_text() == ""
    assert {path.stem for path in Path("pipeline/dry-run").glob("*.sub*")} == {
        "sample", "generate-one-noise", "generate-one-burst", "generate-two-noise", "generate-two-burst", "merge-one", "merge-two", "seal",
    }  # fmt: skip
    assert not Path("pipeline/submission.json").exists()


def test_the_written_scripts_do_the_whole_challenge(challenge, programs):
    """Run each node's script as the scheduler would, in the graph's order."""
    import subprocess

    _write(_with_batch(challenge, "htcondor"))
    _run()
    nodes, waits = _graph(Path("pipeline/jobs/0001/pipeline.dag"))
    done: set[str] = set()
    while len(done) < len(nodes):
        ready = [node for node in nodes if node not in done and waits[node] <= done]
        running = [
            subprocess.Popen(  # noqa: S603
                [f"pipeline/jobs/0001/{nodes[node][0]}.sh", nodes[node][1]],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
            )
            for node in ready
        ]
        for node, process in zip(ready, running, strict=True):
            output, _ = process.communicate(timeout=100)
            assert process.returncode == 0, f"{node}: {output[-2000:]}"
        done.update(ready)
    assert len(list(Path("release").rglob("*.hdf5"))) == 8
    assert Path("withheld.tar").exists()


def test_one_task_does_not_run_twice_at_the_same_time(challenge, monkeypatch):
    """A task given by hand while a submitted job runs it would write the same frames."""
    pipeline = Pipeline(_write(challenge))
    refused = []

    def sample(self):
        with pytest.raises(PipelineError, match="sample is running already"):
            Pipeline(Path("mdc.yaml")).run_task("sample")
        refused.append(self)

    monkeypatch.setattr(Pipeline, "_sample", sample)
    pipeline.run_task("sample")
    assert refused == [pipeline]
    pipeline.run_task("sample")  # finished, so the body does not run again
    assert refused == [pipeline]


@pytest.mark.parametrize("on_the_node", [False, True])
@pytest.mark.parametrize("has_its_own", [False, True])
def test_a_job_whose_set_up_brings_no_gwmock_uses_the_one_that_submitted_it(
    challenge, programs, monkeypatch, tmp_path, has_its_own, on_the_node
):
    submitting, own, node = (tmp_path / name for name in ("submitting", "own", "node"))
    for directory in (submitting, own, node):
        directory.mkdir()
        (directory / "gwmock").write_text(f"#!/bin/sh\necho {directory.name}\n")
        (directory / "gwmock").chmod(0o755)
    monkeypatch.setattr("sys.executable", str(submitting / "python"))
    challenge = _with_batch(challenge, "slurm")
    challenge["batch"]["extra_lines"] = [f'export PATH="{own}:$PATH"' if has_its_own else f". {tmp_path}/missing"]
    pipeline = Pipeline(_write(challenge))
    script = "\n".join(pipeline._script(pipeline.jobs["sample"], "1"))
    path = f"{node}:/usr/bin:/bin" if on_the_node else "/usr/bin:/bin"
    done = subprocess.run(  # noqa: S603
        ["/bin/bash", "-c", script], capture_output=True, text=True, check=True, env={"PATH": path}
    )
    assert done.stdout.split() == ["own" if has_its_own else "submitting"]


def test_a_stream_is_split_into_no_more_parts_than_segments(challenge):
    """A large 'n-chunks' for a short span must give the same strain, without a job for a part that has no segment."""
    challenge["seal"] = {}
    challenge["globals"]["simulator-arguments"]["total-duration"] = 32
    _write(challenge)
    _run("--local")
    whole = {path: _strain(path) for path in sorted(Path("output").rglob("strain/*.hdf5"))}
    for directory in ("output", "metadata", "pipeline", "release"):
        shutil.rmtree(directory)
    Path("withheld.tar").unlink()
    challenge = _with_batch(challenge, "slurm")
    challenge["sources"]["burst"]["batch"]["chunks"]["n-chunks"] = 40
    _write(challenge)
    _run("--local")
    arguments = challenge["globals"]["simulator-arguments"]
    n_segments = arguments["total-duration"] // arguments["duration"]
    parts = {path.name for path in Path("output").rglob("parts/*")}
    assert parts == {f"{k:04d}-of-{n_segments:04d}" for k in range(1, n_segments + 1)}
    assert whole
    for path, strain in whole.items():
        np.testing.assert_allclose(_strain(path), strain, rtol=1e-12, atol=0.0)


def test_a_source_without_events_still_gives_every_frame(challenge):
    challenge = _with_batch(challenge, "slurm")
    challenge["sources"]["burst"]["population"]["arguments"]["components"][0]["rate_density"] = 1e-9
    _write(challenge)
    _run("--local")
    assert json.loads(Path("pipeline/events/burst.json").read_text())["n_events"] == 0
    assert {path.name for path in Path("output").rglob("parts/*")} == {f"{k:04d}-of-0003" for k in (1, 2, 3)}
    assert len(list(Path("release").rglob("*.hdf5"))) == 8


def _source(chunks):
    return lambda c: c["sources"]["burst"].update(batch={"chunks": chunks})


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_source({"enabled": True}), "without a number of parts"),
        (_source({"n-chunks": 3}), "has 'n-chunks' but not 'enabled'"),
        (_source({"enabled": True, "nchunks": 3}), "does not take nchunks"),
        (lambda c: c["networks"]["one"].update(batch={"chunks": {"enabled": True, "n-chunks": 3}}), "cannot be split"),
        (lambda c: c["batch"]["stages"].update(sample={"chunks": {"enabled": True, "n-chunks": 3}}), "cannot be split"),
        (lambda c: c["batch"]["stages"].update(seal={"chunks": {"enabled": True, "n-chunks": 3}}), "cannot be split"),
        (lambda c: c["batch"]["stages"].update(merge={"chunks": {"enabled": True}}), "without a number of parts"),
    ],
)
def test_a_split_that_would_not_happen_is_refused(challenge, change, message):
    challenge = _with_batch(challenge, "slurm")
    change(challenge)
    _write(challenge)
    assert message in " ".join(_run("--dry-run", code=1).split())


@pytest.mark.parametrize(
    ("shared", "own", "tasks"),
    [
        ({"enabled": True}, {"n-chunks": 4}, "4 tasks"),
        ({"enabled": True, "n-chunks": 4}, {"enabled": False}, "1 task"),
        ({"enabled": True, "n-chunks": 4}, None, "4 tasks"),
    ],
)
def test_a_source_completes_the_shared_split(challenge, shared, own, tasks):
    challenge = _with_batch(challenge, "slurm")
    challenge["batch"]["chunks"] = shared
    challenge["sources"]["burst"]["batch"] = {"chunks": own} if own else {}
    _write(challenge)
    assert f"generate-one-burst: {tasks}, " in _run("--dry-run")


def test_the_number_of_tasks_is_shown_when_they_are_submitted(challenge, programs):
    _write(_with_batch(challenge, "slurm"))
    # sample, 2 noise, 2 x 3 parts, 2 x 2 merges, seal
    assert "with 14 task(s) in all" in " ".join(_run().split())


@pytest.mark.parametrize("name", ["two words", "it's", "a$HOME"])
def test_a_path_htcondor_cannot_name_is_refused(challenge, programs, monkeypatch, tmp_path, name):
    (tmp_path / name).mkdir()
    monkeypatch.chdir(tmp_path / name)
    _write(_with_batch(challenge, "htcondor"))
    for arguments in ([], ["--dry-run"]):
        assert "without spaces" in " ".join(_run(*arguments, code=1).split())
    assert not _calls(programs, "condor_submit_dag")


def test_two_commands_do_not_work_on_one_pipeline(challenge):
    pipeline = Pipeline(_write(challenge))
    with pipeline._alone(), pytest.raises(PipelineError, match="Another"), Pipeline(Path("mdc.yaml"))._alone():
        pass


# ----- going on after a stop at a bad moment


@pytest.mark.parametrize("split", [False, True])
def test_a_stopped_stream_resumes_after_its_job_settings_changed(challenge, monkeypatch, split):
    _with_batch(challenge, "slurm")
    if not split:
        challenge["sources"]["burst"]["batch"] = {}
    whole = copy.deepcopy(challenge)
    whole["globals"]["working-directory"] = "whole"
    _write(whole)
    _run("--local")

    _write(challenge)
    _run("--task", "sample")
    task = "generate:one-burst" + (":1/3" if split else "")

    save = CheckpointManager.save_checkpoint

    def stop(self, **state):
        save(self, **state)
        raise RuntimeError("time limit")

    with monkeypatch.context() as patch:
        patch.setattr(CheckpointManager, "save_checkpoint", stop)
        assert "time limit" in _run("--task", task, code=1)

    assert len(list(Path("output/one/burst").rglob("*.hdf5"))) == 1
    challenge["batch"]["submit"]["time"] = "72:00:00"
    challenge["sources"]["burst"].setdefault("batch", {})["resources"] = {"mem": "64GB"}
    _write(challenge)
    _run("--local")
    for file in Path("output/one/strain").glob("*.hdf5"):
        np.testing.assert_array_equal(_strain(file), _strain(Path("whole") / file))


def _files(directory: str) -> dict[Path, float]:
    return {file: file.stat().st_mtime_ns for file in Path(directory).rglob("*") if file.is_file()}


@pytest.mark.parametrize("task", ["generate:one-noise", "generate:one-burst", "generate:one-burst:2/3"])
@pytest.mark.parametrize("moment", ["first frame", "marker", "checkpoint"])
def test_a_stream_stopped_at_any_moment_goes_on(challenge, monkeypatch, task, moment):
    from gwmock.cli import simulate_utils

    _with_batch(challenge, "slurm")
    if not task.endswith("/3"):
        challenge["sources"]["burst"]["batch"] = {}
    whole = copy.deepcopy(challenge)
    whole["globals"]["working-directory"] = "whole"
    _write(whole)
    _run("--local")
    path = _write(challenge)
    _run("--task", "sample")

    def stop(*_, **__):
        raise KeyboardInterrupt

    for job in Pipeline(path).jobs.values():  # the files of other streams and parts are there already
        for index in job.indices if job.stage == "generate" else []:
            if job.task(index) != task:
                Pipeline(path).run_task(job.task(index))
    before = _files("output/one")
    with monkeypatch.context() as patch:
        patch.setattr(
            *{
                "first frame": (simulate_utils, "save_batch_metadata"),
                "marker": (Pipeline, "_finish"),
                "checkpoint": (CheckpointManager, "cleanup"),
            }[moment],
            stop,
        )
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_task(task)
    frames = _files("output/one")
    assert len(frames) > len(before)
    assert Pipeline(path)._marker(task).exists() == (moment == "checkpoint")
    _run("--task", task)
    if moment != "first frame":
        assert _files("output/one") == frames  # nothing was generated again
    _run("--local")
    for network in ("one", "two"):
        names = {file.name for file in Path(f"whole/output/{network}/strain").glob("*.hdf5")}
        assert {file.name for file in Path(f"output/{network}/strain").glob("*.hdf5")} == names
        for name in names:
            np.testing.assert_array_equal(
                _strain(Path(f"output/{network}/strain/{name}")), _strain(Path(f"whole/output/{network}/strain/{name}"))
            )
    assert not list(Path("pipeline/begun").iterdir())
    # What a stopped attempt left without having finished it is moved aside, never deleted.
    assert bool(list(Path("output").rglob("*.interrupted-*"))) == (moment == "first frame")


@pytest.mark.parametrize("stream", ["noise", "burst"])
@pytest.mark.parametrize("start", [1000000000, 1000000008])
@pytest.mark.parametrize("link", [False, True])
def test_files_that_were_there_before_a_stream_began_are_kept(challenge, monkeypatch, stream, start, link):
    path = _write(challenge)
    _run("--task", "sample")
    foreign = Path(f"output/one/{stream}/E-H1_STRAIN_{stream.upper()}-{start}-8.hdf5")
    foreign.parent.mkdir(parents=True)
    target = Path("elsewhere.hdf5") if link else foreign
    target.write_text("of another run")
    if link:
        foreign.symlink_to(target.absolute())
    failures = Mock(wraps=simulate_utils._is_not_worth_retrying)  # sees the error of each attempt
    monkeypatch.setattr(simulate_utils, "_is_not_worth_retrying", failures)
    for runs in range(1, 4):  # also once the frames before it are written, and the stream goes on from them
        with pytest.raises(typer.Exit) as stopped:
            Pipeline(path).run_task(f"generate:one-{stream}")
        assert isinstance(stopped.value.__cause__, DeterministicRefusalError)
        assert re.search(rf"{re.escape(str(foreign))} exists already.*Move it away", str(stopped.value.__cause__))
        assert len({call.args[0] for call in failures.call_args_list}) == runs  # refused at once, not tried again
        assert target.read_text() == "of another run"
    foreign.unlink()
    _run()


@pytest.mark.parametrize(
    "name", ["H1-{{ start_time }}-{{ _active_signal_output_directory }}.hdf5", "E-{{ detectors }}-{{ counter }}.hdf5"]
)
def test_only_the_names_a_stream_writes_count_as_its_own(challenge, monkeypatch, name):
    """Neither its template nor its directory tells: a value can hold a '/', and a like name be of another run."""
    from gwmock.cli import simulate_utils

    challenge["output"]["file_name" if "file_name" in challenge["output"] else "file-name"] = name
    challenge["merge"] = {"file_name": "{{ detectors }}-{{ start_time }}.hdf5"}
    path = _write(challenge)
    _run("--task", "sample")
    like = Path("output/one/burst/E-H1-123.hdf5")
    like.parent.mkdir(parents=True)
    like.write_text("of another run")

    def stop(*_, **__):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "save_batch_metadata", stop)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_task("generate:one-burst")
    noted = json.loads(Path("pipeline/begun/generate=one-burst.json").read_text())["files"]
    written = {Path("pipeline", file).resolve() for file in noted if "metadata/" not in file}
    assert written == {file.resolve() for file in _files("output/one/burst")} - {like.resolve()}
    if "counter" in name:
        Pipeline(path).run_task("generate:one-burst")
    assert like.read_text() == "of another run"


@pytest.mark.parametrize("section", ["output", "merge"])
def test_a_file_name_that_every_segment_would_share_is_refused(challenge, section):
    challenge[section] = {**challenge.get(section, {}), "file_name": "E-{{ detectors }}-{{ component }}.hdf5"}
    if section == "merge":
        challenge[section]["file_name"] = "E-{{ detectors }}-{{ duration }}.hdf5"
    _write(challenge)
    assert "the same for several segments" in " ".join(_run("--dry-run", code=1).split())


@pytest.mark.parametrize("directory", ["noise", "noise/../noise"])
@pytest.mark.parametrize(
    ("name", "refused"),
    [
        ("out-{{ start_time }}.hdf5", "in another segment"),
        ("dq-duty-cycle-segments.json", "the same for several segments"),
        ("dq-{{ start_time }}.hdf5", None),
    ],
)
def test_two_sections_do_not_share_a_name_in_different_segments(challenge, name, refused, directory):
    from gwmock.cli.utils.config import Config
    from gwmock.cli.utils.streams import refuse_repeated_names

    config = Pipeline(_write(challenge)).streams["one-noise"].model_dump(by_alias=True, exclude_none=True)
    config["globals"]["simulator-arguments"] |= {"start-time": 1, "duration": 1, "total-duration": 2}
    config["orchestration"]["noise"]["output"] |= {"file_name": "out-{{ counter }}.hdf5"}
    config["orchestration"]["duty-cycle"] = {
        "mean-uptime": 100.0,
        "mean-downtime": 10.0,
        "output": {"file_name": name, "output_directory": directory},
    }
    config = Config.model_validate(config)
    if refused:
        with pytest.raises(ValueError, match=refused):
            refuse_repeated_names(config)
    else:
        refuse_repeated_names(config)


def test_records_of_another_run_are_kept(challenge):
    path = _write(challenge)
    _run("--task", "sample")
    record = Path("metadata/one/noise/one-noise-0.metadata.json")
    record.parent.mkdir(parents=True)
    record.write_text("of another run")
    usage = Path("resource_usage_summary.one-noise.json")
    usage.write_text("of another run")
    for _ in range(2):
        with pytest.raises(PipelineError, match="there are records of its stream already"):
            Pipeline(path).run_task("generate:one-noise")
    record.unlink()
    Pipeline(path).run_task("generate:one-noise")
    assert usage.read_text() == "of another run"
    assert Path("pipeline/usage/generate=one-noise.json").is_file()


def test_a_frame_that_changed_after_a_stopped_seal_is_not_published(challenge, monkeypatch):
    import gwmock.cli.pipeline as pipeline_module

    challenge["seal"] = {}
    _write(challenge)
    remove = shutil.rmtree

    def stop(path, *args, **options):
        if not options and Path(path).name == "withheld":
            raise KeyboardInterrupt
        remove(path, *args, **options)

    with monkeypatch.context() as patch:
        patch.setattr(pipeline_module.shutil, "rmtree", stop)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(Path("mdc.yaml")).run_here()
    frame = min(Path("release/one").glob("*.hdf5"))
    whole = frame.read_bytes()
    frame.unlink()
    frame.write_bytes(whole + b"changed")
    assert "has changed since the seal" in " ".join(_run(code=1).split())
    frame.write_bytes(whole)
    _run()


def _stop(*_, **__):
    raise KeyboardInterrupt


def _until_the_seal(path):
    """Run all other tasks, and return the arguments of a command that has nothing left to do."""
    pipeline = Pipeline(path)
    for job in pipeline.jobs.values():
        for index in [] if job.stage == "seal" else pipeline.left(job):
            pipeline.run_task(job.task(index))
    return ("--dry-run",)


def test_an_archive_name_that_a_stopped_seal_took_is_used(challenge, monkeypatch):
    import gwmock.cli.pipeline as pipeline_module

    challenge["seal"] = {}
    _write(challenge)

    def no_link(source, target):
        if Path(target).name == "withheld.tar":
            raise OSError(1, "Operation not permitted")
        shutil.copy2(source, target)

    monkeypatch.setattr(pipeline_module.os, "link", no_link)
    replace = os.replace
    with monkeypatch.context() as patch:
        patch.setattr(
            pipeline_module.os,
            "replace",
            lambda a, b: _stop() if Path(b) == Path("withheld.tar").resolve() else replace(a, b),
        )
        with pytest.raises(KeyboardInterrupt):
            Pipeline(Path("mdc.yaml")).run_here()
    archive = Path("withheld.tar")
    assert archive.stat().st_size == 0
    _run()
    assert Path("withheld.tar.interrupted-1").stat().st_size == 0  # nothing tells it from an empty file of another
    sums = dict(reversed(line.split("  ")) for line in Path("release/SHA256SUMS").read_text().splitlines())
    assert sums["withheld.tar"] == hashlib.sha256(archive.read_bytes()).hexdigest()


@pytest.mark.parametrize("where", ["frame", "record", "private", "state", "link"])
@pytest.mark.parametrize("task", ["generate:one-noise", "generate:one-burst:1/3"])
def test_a_file_put_there_after_a_stop_is_kept(challenge, monkeypatch, where, task):
    """Also where the stopped task had named it, but not written it yet."""
    from gwmock.cli import simulate_utils

    _with_batch(challenge, "slurm")
    path = _write(challenge)
    _run("--task", "sample")
    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "save_batch_metadata", _stop)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_task(task)
    noted = json.loads(Path(f"pipeline/begun/{task.replace(':', '=').replace('/', '-of-')}.json").read_text())["files"]
    named = {
        "record": next(name for name in noted if name.endswith(".metadata.json")),
        "private": next(name for name in noted if name.endswith(".private.json")),
        "frame": next(name for name in noted if name.endswith(".hdf5")),
    }
    file = Path("pipeline", named["record" if where == "state" else "frame" if where == "link" else where])
    if where == "state":
        file = file.with_name(f"{file.stem}_state_x.npy")
    file.unlink(missing_ok=True)
    file.parent.mkdir(parents=True, exist_ok=True)
    target = Path("elsewhere") if where == "link" else file
    target.write_text("of another run")
    if where == "link":
        file.symlink_to(target.absolute())
    Pipeline(path).run_task(task)
    kept = target if where == "link" else file.with_name(f"{file.name}.interrupted-1")
    assert kept.read_text() == "of another run"


@pytest.mark.parametrize(
    "beside",
    [
        "burst/E-H1_STRAIN_BURST-1000000000-8.metadata.yaml",
        "burst/E-H1_STRAIN_BURST-1000000000-8.metadata.tmp",
        "strain/E-H1_STRAIN-1000000000-8.metadata.tmp",
    ],
)
def test_a_merge_keeps_what_was_put_beside_the_frames_it_adds_up(challenge, beside):
    _with_batch(challenge, "slurm")
    _write(challenge)
    pipeline = Pipeline(Path("mdc.yaml"))
    pipeline.run_task("sample")
    for job in pipeline.jobs.values():
        for index in job.indices if job.stage == "generate" else []:
            pipeline.run_task(job.task(index))
    record = Path("output/one", beside)
    record.parent.mkdir(parents=True, exist_ok=True)
    record.write_text("of another run")
    assert "has not written it" in " ".join(_run("--local", code=1).split())
    assert record.read_text() == "of another run"
    record.unlink()
    _run("--local")


@pytest.mark.parametrize("foreign", ["keep: value\n", "[1", "link"])
@pytest.mark.parametrize("name", ["index.yaml", "signal_index.yaml", "signal_index.yaml.lock"])
@pytest.mark.parametrize("batch", [0, 1])
def test_an_index_put_there_after_a_stop_is_kept(challenge, monkeypatch, name, batch, foreign):
    from gwmock.cli import simulate_utils

    path = _write(challenge)
    _run()
    records = Path("metadata/one/burst")
    names = ("index.yaml", "signal_index.yaml")
    indexes = {name: yaml.safe_load(Path(records, name).read_text()) for name in names}
    for directory in ("output", "metadata", "pipeline"):
        shutil.rmtree(directory)
    _run("--task", "sample")
    save, count = simulate_utils.save_batch_metadata, itertools.count()
    with monkeypatch.context() as patch:
        patch.setattr(
            simulate_utils, "save_batch_metadata", lambda *a, **k: _stop() if next(count) == batch else save(*a, **k)
        )
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_task("generate:one-burst")
    index = records / name
    index.parent.mkdir(parents=True, exist_ok=True)
    index.unlink(missing_ok=True)
    if foreign == "link":
        Path("elsewhere.yaml").write_text(foreign)
        index.symlink_to(Path("elsewhere.yaml").absolute())
    else:
        index.write_text(foreign)
    Pipeline(path).run_task("generate:one-burst")
    assert index.with_name(f"{name}.interrupted-1").read_text() == foreign
    assert {name: yaml.safe_load(Path(records, name).read_text()) for name in names} == indexes


def test_a_batch_tried_again_after_its_note_failed_is_noted(challenge, monkeypatch):
    import gwmock.cli.pipeline as pipeline_module

    path = _write(challenge)
    _run("--task", "sample")
    write, failed = pipeline_module._write, []

    def fail_once(file, content):
        if content.get("files") and not failed:
            failed.append(file)
            raise OSError(28, "No space left on device")
        write(file, content)

    monkeypatch.setattr(pipeline_module, "_write", fail_once)
    Pipeline(path).run_task("generate:one-burst")
    assert failed
    noted = json.loads(Path("pipeline/done/generate=one-burst.json").read_text())["files"]
    assert {Path("pipeline", name).resolve() for name in noted} >= set(Path("output/one/burst").resolve().glob("*"))


def test_only_the_records_of_this_run_are_sealed(challenge, monkeypatch):
    """What was moved aside, a link among it, neither gets into the archive nor stops the seal."""
    from gwmock.cli import simulate_utils

    challenge["seal"] = {}
    path = _write(challenge)
    _run("--task", "sample")
    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "save_batch_metadata", _stop)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_task("generate:one-burst")
    (elsewhere := Path("elsewhere")).write_text("of another run")
    for link in ("index.yaml", "orchestration-0.metadata.json"):
        Path("metadata/one/burst").mkdir(parents=True, exist_ok=True)
        Path("metadata/one/burst", link).symlink_to(elsewhere.absolute())
    _run(*_until_the_seal(path))
    for other in ("another/bbh/orchestration-0", "one/burst/another-99", "one/burst/another/orchestration-0"):
        (record := Path("metadata", f"{other}.metadata.json")).parent.mkdir(parents=True, exist_ok=True)
        own = json.loads(Path("metadata/one/burst/orchestration-0.metadata.json").read_text())
        record.write_text(json.dumps(own | {"outputs": [], "output_files": ["ghost.hdf5"]}))
    Path("metadata/one/burst/index.yaml").write_text("another: another-99.metadata.json")
    _run()
    assert len(list(Path("metadata").rglob("*.interrupted-1"))) >= 2
    with tarfile.open("withheld.tar") as tar:
        names = set(tar.getnames())
        index = yaml.safe_load(tar.extractfile("metadata/one/burst/index.yaml").read())
    assert {name for name in names if name.endswith(".metadata.json")} == {
        f"metadata/{network}/{stream}/orchestration-{batch}.metadata.json"
        for network in ("one", "two")
        for stream in ("burst", "noise")
        for batch in (0, 1)
    }
    assert set(index) == {file.name for file in Path("output/one/burst").glob("*.hdf5")}
    assert not [name for name in names if "interrupted" in name or "another" in name or name.endswith(".lock")]


@pytest.mark.parametrize(
    ("root", "link"), [("records", "records/one"), ("records", "records"), ("records", None), ("records/custom", None)]
)
def test_records_are_sealed_wherever_their_directory_is(challenge, root, link):
    challenge["seal"] = {}
    challenge["globals"]["metadata-directory"] = root
    _with_batch(challenge, "slurm")
    _write(challenge)
    if link:
        Path("real").mkdir()
        Path(link).parent.mkdir(exist_ok=True)
        Path(link).symlink_to(Path("real").absolute())
    _run("--local")
    with tarfile.open("withheld.tar") as tar:
        names = {name for name in tar.getnames() if name.endswith(".metadata.json")}
    files = [Path(folder, name) for folder, _, found in os.walk("records", followlinks=True) for name in found]
    assert names == {file.as_posix() for file in files if file.name.endswith(".metadata.json")}
    assert any("/parts/" in name for name in names)
    assert any(name.startswith(f"{root}/one/noise/") for name in names)


def _with_a_state_file(monkeypatch):
    """Let each batch's record name an array of its state in a file beside it."""
    from gwmock.cli import simulate_utils

    save = simulate_utils.save_batch_metadata

    def saved(*args, **kwargs):
        save(*args, **kwargs)
        for record in Path("metadata").rglob("*.metadata.json"):
            state = record.with_name(f"{record.stem}_state_x.npy")
            if not state.exists():
                np.save(state, np.arange(3))
                entry = {"_external_file": True, "file": state.name}
                record.write_text(json.dumps(json.loads(record.read_text()) | {"pre_batch_state": {"x": entry}}))

    monkeypatch.setattr(simulate_utils, "save_batch_metadata", saved)


@pytest.mark.parametrize("change", ["other", "gone", "link"])
@pytest.mark.parametrize(
    ("file", "writer"),
    [
        ("metadata/one/burst/orchestration-0.metadata.json", "stream 'one-burst'"),
        ("metadata/one/burst/orchestration-0.metadata_state_x.npy", "stream 'one-burst'"),
        ("output/one/strain/E-H1_STRAIN-1000000000-8.metadata.yaml", "the merge of 'one'"),
        ("output/one/strain/E-H1_STRAIN-1000000000-8.hdf5", "the merge of 'one'"),
    ],
)
def test_only_what_the_tasks_have_written_is_sealed(challenge, monkeypatch, file, writer, change):
    """Not a file of another run in its place, also where both are valid."""
    challenge["seal"] = {}
    _with_a_state_file(monkeypatch)
    path = _write(challenge)
    _run(*_until_the_seal(path))
    file, kept = Path(file), Path("kept")
    file.rename(kept)
    if change == "other":
        shutil.copy(str(file).replace("one", "two").replace("H1", "V1"), file)
        if file.suffix == ".npy":
            np.save(file, np.arange(4))
    elif change == "link":
        file.symlink_to(kept.absolute())
    output = " ".join(_run(code=1).split())
    assert f"{file.absolute()} is not the file that {writer} wrote" in output  # not what a link leads to
    assert not Path("withheld.tar").exists()
    assert not Path("release/SHA256SUMS").exists()
    file.unlink(missing_ok=True)
    kept.rename(file)
    _run()
    with tarfile.open("withheld.tar") as tar:
        assert "metadata/one/burst/orchestration-0.metadata_state_x.npy" in tar.getnames()
    released = Path("release/one/E-H1_STRAIN-1000000000-8.hdf5")
    assert released.read_bytes() == Path("output/one/strain", released.name).read_bytes()


def test_a_merge_that_is_refused_keeps_the_frames_it_would_replace(challenge):
    path = _write(challenge)
    _run()
    for directory in ("output/one/burst", "metadata/one/burst"):
        shutil.rmtree(directory)
    Pipeline(path)._marker("generate:one-burst").unlink()
    _run("--task", "generate:one-burst")
    before = {file: file.read_bytes() for file in _files("output/one/strain")}
    source = min(Path("output/one/burst").glob("*.hdf5"))
    source.write_bytes(source.read_bytes() + b"x")
    _run("--task", "merge:one", code=1)
    assert {file: file.read_bytes() for file in _files("output/one/strain")} == before


@pytest.mark.parametrize("where", ["beside", "unwritten", "link"])
def test_a_record_put_there_after_a_stop_is_not_taken_for_the_streams_own(challenge, monkeypatch, where):
    from gwmock.cli import simulate_utils

    path = _write(challenge)
    _run("--task", "sample")
    save, count = simulate_utils.save_batch_metadata, itertools.count()
    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "save_batch_metadata", lambda *a, **k: _stop() if next(count) else save(*a, **k))
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_task("generate:one-burst")
    own = Path("metadata/one/burst/orchestration-0.metadata.json")
    # The second batch's record is noted, but the task was stopped before it wrote that.
    foreign = own.with_name(f"orchestration-{99 if where == 'beside' else 1}.metadata.json")
    file = Path("elsewhere.json").absolute() if where == "link" else foreign
    file.write_text(json.dumps(json.loads(own.read_text()) | {"output_files": ["ghost.hdf5"]}))
    if where == "link":
        foreign.symlink_to(file)
    _run()
    assert foreign.exists() == (where != "beside")
    assert not foreign.is_symlink()
    assert "ghost.hdf5" in foreign.with_name(f"{foreign.name}.interrupted-1").read_text()
    assert set(yaml.safe_load(own.with_name("index.yaml").read_text())) == {
        file.name for file in Path("output/one/burst").glob("*.hdf5")
    }


def test_the_lock_of_an_index_stays_the_same_file(challenge, monkeypatch):
    """Or whoever holds it would keep out nobody."""
    from gwmock.cli import simulate_utils

    path = _write(challenge)
    _run("--task", "sample")
    save, count = simulate_utils.save_batch_metadata, itertools.count()
    with monkeypatch.context() as patch:
        patch.setattr(simulate_utils, "save_batch_metadata", lambda *a, **k: _stop() if next(count) else save(*a, **k))
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_task("generate:one-burst")
    before = {file: file.stat().st_ino for file in Path("metadata/one/burst").glob("*.lock")}
    assert before
    Pipeline(path).run_task("generate:one-burst")
    assert {file: file.stat().st_ino for file in before} == before


def test_a_file_like_a_finished_one_in_size_and_time_is_kept(challenge):
    path = _write(challenge)
    _run()
    frame = Path("output/one/strain/E-H1_STRAIN-1000000000-8.hdf5")
    status = frame.stat()
    frame.write_bytes(b"X" * status.st_size)
    os.utime(frame, ns=(status.st_atime_ns, status.st_mtime_ns))
    for directory in ("output/one/burst", "metadata/one/burst"):
        shutil.rmtree(directory)
    Pipeline(path)._marker("generate:one-burst").unlink()
    _run()
    kept = frame.with_name(f"{frame.name}.interrupted-1")
    assert set(kept.read_bytes()) == {ord("X")}
    assert not list(frame.parent.glob("*.interrupted-2"))
    assert len(list(frame.parent.glob("*.interrupted-*"))) == 1  # the finished files are replaced


def test_a_broken_link_is_not_taken_for_a_free_name(tmp_path):
    from gwmock.cli.simulate_utils import _set_aside

    (file := tmp_path / "frame").write_text("ours")
    (taken := tmp_path / "frame.interrupted-1").symlink_to("nowhere")
    _set_aside(file)
    assert taken.is_symlink()
    assert (tmp_path / "frame.interrupted-2").read_text() == "ours"


@pytest.mark.parametrize(("same", "taken"), [(False, None), (True, None), (False, "file"), (False, "link")])
def test_a_release_file_put_there_after_a_stop_is_kept(challenge, monkeypatch, same, taken):
    import gwmock.cli.seal as seal_module

    challenge["seal"] = {}
    path = _write(challenge)
    with monkeypatch.context() as patch:
        patch.setattr(seal_module, "seal_release", _stop)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_here()
    frame = Path("release/one/E-H1_STRAIN-1000000000-8.hdf5")
    ours = frame.read_bytes()
    frame.unlink()
    frame.write_bytes(ours if same else b"of another run")
    if taken == "file":
        Path("release.interrupted-1").write_text("taken")
    elif taken == "link":
        Path("elsewhere").mkdir()
        Path("release.interrupted-1").symlink_to("elsewhere")
    _run()
    assert frame.read_bytes() == ours
    aside = Path("release.interrupted-2" if taken else "release.interrupted-1", "one", frame.name)
    assert not taken or not list(Path("elsewhere").glob("*"))
    assert aside.exists() is not same
    assert same or aside.read_bytes() == b"of another run"
    assert not list(Path("release").rglob("*.interrupted-*"))  # nothing but strain is published


@pytest.mark.parametrize("split", [False, True])
def test_a_merge_that_was_killed_while_it_wrote_goes_on(challenge, monkeypatch, split):
    """Killed, it cannot remove the frame it was writing."""
    from gwmock import strain_schema

    if split:
        _with_batch(challenge, "slurm")
    _write(challenge)
    killed = []
    declare = strain_schema.declare_strain_schema

    def kill(file, *args, **options):
        if killed or ".tmp" not in Path(file).name:
            return declare(file, *args, **options)
        killed.append(Path(file))
        file.write_bytes(file.read_bytes()[:100])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(strain_schema, "declare_strain_schema", kill)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(Path("mdc.yaml")).run_here()
    assert killed[0].exists()
    _run("--local")
    assert not killed[0].exists()


def test_a_release_that_was_moved_away_stays_as_it_was_sealed(challenge):
    """Its frames can be hard links to the merged ones, which are made again."""
    challenge["seal"] = {}
    path = _write(challenge)
    _run()
    Path("release").rename("earlier")
    Path("withheld.tar").rename("earlier.tar")
    before = {file: file.read_bytes() for file in _files("earlier")}
    for directory in ("output/one/burst", "metadata/one/burst"):
        shutil.rmtree(directory)
    Pipeline(path)._marker("generate:one-burst").unlink()
    _run()
    assert {file: file.read_bytes() for file in _files("earlier")} == before
    for new in Path("release/one").glob("*.hdf5"):
        assert not new.samefile(Path("earlier/one") / new.name)
    assert not list(Path("output").rglob("*.interrupted-*"))  # finished files are replaced


def test_a_stream_stopped_once_it_had_finished_can_be_generated_again(challenge, monkeypatch):
    """Its checkpoint was left, though nothing is unfinished."""
    path = _write(challenge)
    _run("--task", "sample")
    with monkeypatch.context() as patch:
        patch.setattr(CheckpointManager, "cleanup", lambda self: None)
        Pipeline(path).run_task("generate:one-noise")
    frames = {file: _strain(file) for file in Path("output/one/noise").glob("*.hdf5")}
    for directory in ("output/one/noise", "metadata/one/noise"):
        shutil.rmtree(directory)
    Pipeline(path)._marker("generate:one-noise").unlink()
    _run("--task", "generate:one-noise")
    assert frames
    for file, strain in frames.items():
        np.testing.assert_array_equal(_strain(file), strain)


def test_a_seal_stopped_once_it_had_finished_leaves_later_archives_alone(challenge, monkeypatch):
    challenge["seal"] = {}
    path = _write(challenge)
    finish = Pipeline._finish

    def stop(self, task):
        finish(self, task)
        if task == "seal":
            raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(Pipeline, "_finish", stop)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_here()
    Pipeline(path)._marker("seal").unlink()
    shutil.rmtree("release")
    Path("withheld.tar").write_text("of another challenge")
    assert "exists already" in " ".join(_run(code=1).split())
    assert Path("withheld.tar").read_text() == "of another challenge"


def test_merges_split_otherwise_before_a_stream_was_generated_again_do_not_count(challenge):
    _with_batch(challenge, "slurm")
    challenge["sources"]["burst"]["batch"] = {}
    path = _write(challenge)
    _run("--local")
    Path("output/one/burst").rename("earlier-frames")
    Path("metadata/one/burst").rename("earlier-records")
    Path("release").rename("earlier-release")
    Path("withheld.tar").rename("earlier.tar")
    Pipeline(path)._marker("generate:one-burst").unlink()
    chunks = challenge["batch"]["stages"]["merge"]["chunks"]
    chunks["n-chunks"] = 1
    _write(challenge)
    _run("--task", "generate:one-burst")
    chunks["n-chunks"] = 2
    pipeline = Pipeline(_write(challenge))
    assert {name: pipeline.left(job) for name, job in pipeline.jobs.items() if pipeline.left(job)} == {
        "merge-one": [1, 2],
        "seal": [1],
    }


def test_a_release_is_offered_for_publication_only_once_it_will_not_be_made_again(challenge, monkeypatch, capsys):
    challenge["seal"] = {}
    path = _write(challenge)
    finish = Pipeline._finish

    def stop(self, task):
        if task == "seal":
            raise KeyboardInterrupt
        finish(self, task)

    with monkeypatch.context() as patch:
        patch.setattr(Pipeline, "_finish", stop)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(path).run_here()
    assert Path("withheld.tar").exists()
    assert "Publish" not in capsys.readouterr().out
    assert "Publish" in _run()


def test_the_files_of_a_pipeline_have_names_that_every_system_takes(challenge):
    _with_batch(challenge, "slurm")
    _write(challenge)
    _run("--local")
    names = [path.name for path in Path("pipeline").rglob("*")]
    assert "generate=one-burst=1-of-3.json" in names
    assert not [name for name in names if set(name) & set('<>:"|?*\\')]


def test_glitch_data_is_fetched_at_the_sampling_frequency_of_the_run(challenge, monkeypatch):
    """A model may refuse another, below twice its highest frequency for example."""
    import gwmock.noise.adapter as noise_adapter

    asked = []

    class Model:
        def generate_waveform(self, sampling_frequency, *, rng):
            asked.append(sampling_frequency)

    challenge["networks"]["one"]["glitches"] = {"models": [_BLIP]}
    pipeline = Pipeline(_write(challenge))
    monkeypatch.setattr(noise_adapter, "normalize_glitch_models", lambda _: [Model()])
    pipeline._sample()
    assert asked == [256.0]


@pytest.mark.parametrize("delays", [True, False])
def test_the_ephemeris_tables_are_there_before_the_jobs_start(challenge, monkeypatch, delays):
    from gwmock_signal.projection import solar_system

    asked = []
    monkeypatch.setattr(solar_system, "resolve_table", asked.append)
    if not delays:
        challenge["sources"]["burst"]["signal"]["effects"] = {
            "roemer-delay": False,
            "einstein-delay": False,
            "shapiro-delay": False,
        }
    Pipeline(_write(challenge))._sample()
    tables = {solar_system.DEFAULT_EARTH_EPHEMERIS, solar_system.DEFAULT_SUN_EPHEMERIS}
    assert set(asked) == (tables if delays else set())


@pytest.mark.parametrize("separator", ["-", "_"])
def test_ephemeris_tables_of_ones_own_are_the_ones_looked_up(challenge, monkeypatch, separator):
    from gwmock_signal.projection import solar_system

    asked = []
    monkeypatch.setattr(solar_system, "resolve_table", asked.append)
    tables = {f"{body}{separator}ephemeris": f"tables/{body}.dat" for body in ("earth", "sun")}
    challenge["sources"]["burst"]["signal"]["arguments"] = tables
    Pipeline(_write(challenge))._sample()
    assert set(asked) == {"tables/earth.dat", "tables/sun.dat"}


def test_a_configuration_can_be_named_like_a_metadata_file(challenge):
    Path("metadata-challenge.yaml").write_text(yaml.safe_dump(challenge))
    result = CliRunner().invoke(app, ["run", "metadata-challenge.yaml"])
    assert result.exit_code == 0, result.output
    assert len(list(Path("output").glob("*/strain/*.hdf5"))) == 4


def test_a_working_directory_that_is_a_link_is_sealed(challenge):
    Path("disk").mkdir()
    Path("work").symlink_to("disk")
    challenge["globals"]["working-directory"] = "work"
    challenge["seal"] = {}
    _write(challenge)
    _run()
    assert sorted(path.name for path in Path("disk/release").iterdir()) == ["SHA256SUMS", "one", "two"]


def test_noise_and_glitches_without_a_source_are_not_sealed(challenge):
    """The seal takes them for a stream's own output, but only once everything has been generated."""
    challenge["networks"]["one"]["glitches"] = {"models": [_BLIP]}
    del challenge["networks"]["one"]["sources"]
    challenge["seal"] = {}
    _write(challenge)
    assert "noise and a source in every network" in " ".join(_run(code=1).split())
    assert not Path("output").exists()


def test_the_event_directory_is_there_without_a_population(challenge):
    """The seal withholds it; a source such as a stochastic background has no events."""
    pipeline = Pipeline(_write(challenge))
    pipeline.components = []
    pipeline._sample()
    assert Path("pipeline/events").is_dir()


@pytest.mark.parametrize("stopped_in", ["_write_archive", "_write_sums", "_put_in_place", "rmtree"])
def test_a_seal_that_was_stopped_goes_on_and_replaces_no_other_archive(challenge, monkeypatch, stopped_in):
    import gwmock.cli.pipeline as pipeline_module
    import gwmock.cli.seal as seal_module

    challenge["seal"] = {}
    path = _write(challenge)
    _run("--task", "sample")
    pipeline = Pipeline(path)
    for job in pipeline.jobs.values():
        if job.stage != "seal":
            pipeline.run_task(job.task(1))

    def stop(*_, **options):
        if not options:  # the first removal of what is withheld ignores errors
            raise KeyboardInterrupt

    module = {"_put_in_place": pipeline_module, "rmtree": pipeline_module.shutil}.get(stopped_in, seal_module)
    with monkeypatch.context() as patch:
        patch.setattr(module, stopped_in, stop)
        with pytest.raises(KeyboardInterrupt):
            pipeline.run_task("seal")

    archive = Path("withheld.tar")
    assert archive.exists() == (stopped_in == "rmtree")
    own = archive.read_bytes() if archive.exists() else None
    archive.write_text("of another challenge")
    assert "exists already" in " ".join(_run(code=1).split())
    assert archive.read_text() == "of another challenge"
    if own is None:
        archive.rename("another.tar")
    else:
        archive.write_bytes(own)
    _run()
    assert own is None or archive.read_bytes() == own  # it was finished, so it is not made again
    sums = dict(reversed(line.split("  ")) for line in Path("release/SHA256SUMS").read_text().splitlines())
    assert sums["withheld.tar"] == hashlib.sha256(archive.read_bytes()).hexdigest()
    assert not list(Path("pipeline/begun").iterdir())
    assert not Path("pipeline/sealing").exists()


def test_a_seal_killed_while_it_wrote_the_checksums_goes_on(challenge, monkeypatch):
    import gwmock.cli.seal as seal_module

    challenge["seal"] = {}
    _write(challenge)

    def killed(sums_file, lines):
        (sums_file.parent / ".SHA256SUMS.abc.tmp").write_text("".join(lines)[:70])
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(seal_module, "_write_sums", killed)
        with pytest.raises(KeyboardInterrupt):
            Pipeline(Path("mdc.yaml")).run_here()
    _run()
    assert {path.name for path in Path("release").iterdir()} == {"one", "two", "SHA256SUMS"}


@pytest.mark.parametrize("links", ["on the other side", "nowhere"])
@pytest.mark.parametrize("taken", ["no", "before", "during"])
def test_an_archive_on_another_file_system_is_copied_whole(challenge, monkeypatch, taken, links):
    import gwmock.cli.pipeline as pipeline_module

    staged, archive = Path("staged.tar"), Path("disk/withheld.tar")
    staged.write_text("ours")
    archive.parent.mkdir()
    if taken == "before":
        archive.write_text("another")
    link, copy = os.link, shutil.copyfileobj

    def link_within(source, target):
        if Path(source) == staged or links == "nowhere":
            raise OSError(18, "Invalid cross-device link")
        link(source, target)

    def watched(source, target):
        assert os.fstat(target.fileno()).st_mode & 0o077 == 0  # nobody else can read it while it is written
        copy(source, target)
        if taken == "during":
            archive.write_text("another")

    monkeypatch.setattr(pipeline_module.os, "link", link_within)
    monkeypatch.setattr(pipeline_module.shutil, "copyfileobj", watched)
    if taken == "no":
        pipeline_module._put_in_place(staged, archive)
        assert archive.stat().st_mode & 0o077 == 0
    else:
        with pytest.raises(PipelineError, match="exists already"):
            pipeline_module._put_in_place(staged, archive)
    assert archive.read_text() == ("ours" if taken == "no" else "another")
    assert [path.name for path in archive.parent.iterdir()] == ["withheld.tar"]


@pytest.mark.parametrize("frame", ["first", "last"])
def test_merged_files_of_another_run_are_kept(challenge, frame):
    path = _write(challenge)
    _run()
    names = sorted(Path("output/one/strain").glob("*.hdf5"))
    strain = names[0 if frame == "first" else -1]
    shutil.move("pipeline", "elsewhere")
    for name in _files("output"):
        if name != strain:
            name.unlink()
    shutil.rmtree("metadata")
    before = strain.read_bytes()
    for _ in range(2):  # the second attempt too: a refusal is not a merge that began
        assert "has not written it" in " ".join(_run(code=1).split())
        assert strain.read_bytes() == before
    assert Path("metadata").exists() == (frame == "last")  # the first is found before any work
    strain.unlink()
    _run()
    assert Pipeline(path).left_before_seal() is False


def test_a_task_run_by_hand_keeps_the_note_of_jobs_submitted_meanwhile(challenge, monkeypatch):
    pipeline = Pipeline(_write(challenge))
    pipeline._submission_file.parent.mkdir(parents=True, exist_ok=True)
    pipeline._submission_file.write_text(json.dumps({"scheduler": "slurm", "cluster": "", "jobs": ["1"]}))
    newer = json.dumps({"scheduler": "slurm", "cluster": "", "jobs": ["2"]})

    def submitted_meanwhile(*_):
        pipeline._submission_file.write_text(newer)
        return {}

    monkeypatch.setattr(pipeline, "_slurm_jobs", submitted_meanwhile)
    pipeline.run_by_hand("sample")
    assert pipeline._submission_file.read_text() == newer


def test_a_finished_task_does_not_fail_for_its_resource_usage(challenge, monkeypatch):
    from gwmock.monitor.resource import ResourceMonitor

    def full(*_, **__):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(ResourceMonitor, "save_metrics", full)
    pipeline = Pipeline(_write(challenge))
    pipeline.run_task("sample")
    pipeline.run_task("generate:one-noise")
    assert Path("pipeline/done/generate=one-noise.json").exists()


def test_a_seal_that_was_refused_leaves_later_archives_alone(challenge, monkeypatch):
    import gwmock.cli.seal as seal_module

    challenge["seal"] = {}
    _write(challenge)

    def refuse(*_, **__):
        raise ValueError("a leak")

    with monkeypatch.context() as patch:
        patch.setattr(seal_module, "_refuse_leaks", refuse)
        assert "a leak" in _run(code=1)
    Path("withheld.tar").write_text("of another challenge")
    assert "exists already" in " ".join(_run(code=1).split())
    assert Path("withheld.tar").read_text() == "of another challenge"


def test_a_stream_generated_again_is_merged_and_sealed_again(challenge):
    challenge["seal"] = {}
    path = _write(challenge)
    _run()
    pipeline = Pipeline(path)
    for file in Path("output/one/burst").glob("*"):
        file.unlink()
    for file in Path("metadata/one/burst").glob("*"):
        file.unlink()
    pipeline._marker("generate:one-burst").unlink()
    assert {name: len(pipeline.left(job)) for name, job in pipeline.jobs.items() if pipeline.left(job)} == {
        "generate-one-burst": 1,
        "merge-one": 1,
        "seal": 1,
    }
    assert "exists already" in " ".join(_run(code=1).split())  # the sealed release is of the earlier data
    Path("withheld.tar").rename("earlier.tar")
    Path("release").rename("earlier")
    pipeline.run_task("generate:one-burst")
    assert not pipeline._marker("merge:one").exists()
    assert pipeline._marker("merge:two").exists()
    _run()
    assert Path("release/SHA256SUMS").exists()


@pytest.mark.parametrize("number", [1, 3])
def test_a_job_slurm_took_without_answering_is_found_by_its_script(challenge, programs, monkeypatch, number):
    """Submitting it again would run its task twice."""
    import gwmock.cli.pipeline as pipeline_module

    _write(_with_batch(challenge, "slurm"))
    command = Pipeline._command

    def stopped(self, *arguments, **options):
        result = command(self, *arguments, **options)
        if arguments[0] == "sbatch" and len(_calls(programs, "sbatch")) == number:
            raise pipeline_module.PipelineError("'sbatch' did not answer within 300 s.")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Pipeline, "_command", stopped)
        assert "did not answer" in _run(code=1)
    script = _calls(programs, "sbatch")[-1].split()[-1]
    (programs / "running").write_text(f"{100 + number} {script}\n7 /elsewhere/seal.submit\n")
    message = " ".join(_run(code=1).split())
    assert f"have not ended: {100 + number}. Wait" in message
    (programs / "running").unlink()
    _run()
    assert len(_calls(programs, "sbatch")) == number + 8


def test_a_graph_htcondor_took_without_answering_is_not_submitted_again(challenge, programs, monkeypatch):
    import gwmock.cli.pipeline as pipeline_module

    _write(_with_batch(challenge, "htcondor"))
    command = Pipeline._command

    def stopped(self, *arguments, **options):
        result = command(self, *arguments, **options)
        if arguments[0] == "condor_submit_dag":
            raise pipeline_module.PipelineError("'condor_submit_dag' did not answer within 300 s.")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(Pipeline, "_command", stopped)
        _run(code=1)
    message = " ".join(_run(code=1).split())
    assert "have not ended" in message
    assert "condor_q" in message
    assert len(_calls(programs, "condor_submit_dag")) == 1


def test_a_graph_htcondor_refused_can_be_submitted_again(challenge, programs):
    _write(_with_batch(challenge, "htcondor"))
    answer = (programs / "condor_submit_dag").read_text()
    (programs / "condor_submit_dag").write_text("#!/bin/bash\necho no >&2; exit 1\n")
    assert "HTCondor refused" in _run(code=1)
    (programs / "condor_submit_dag").write_text(answer)
    _run()
    assert json.loads(Path("pipeline/submission.json").read_text())["jobs"] == ["77"]


def test_a_cluster_set_in_the_environment_is_asked_for_its_jobs(challenge, programs, monkeypatch):
    monkeypatch.setenv("SBATCH_CLUSTERS", "far")
    _write(_with_batch(challenge, "slurm"))
    _run()
    assert all(call.endswith("--clusters=far") for call in _calls(programs, "squeue"))


def test_a_system_without_file_locks_runs_the_challenge(challenge, monkeypatch):
    monkeypatch.setitem(sys.modules, "fcntl", None)
    _write(challenge)
    _run("--task", "sample")


def test_ranges():
    assert _ranges([1, 2, 3, 7, 9, 10]) == "1-3,7,9-10"


@pytest.mark.parametrize("part", ["0/2", "3/2", "1/3", "1"])
def test_a_part_that_a_job_does_not_have_is_refused(challenge, part):
    _write(_with_batch(challenge, "slurm"))
    message = " ".join(_run("--task", f"merge:one:{part}", code=1).split())
    assert f"There is no task 'merge:one:{part}'" in message
    assert "merge:one:K/2" in message


def test_a_stage_whose_settings_are_not_a_section_is_refused(challenge):
    _with_batch(challenge, "slurm")["batch"]["stages"] = {"merge": 2}
    with pytest.raises(ValueError, match="'stages' under 'batch' must be a mapping of stages to their settings"):
        Pipeline(_write(challenge))


def test_a_scheduler_that_does_not_answer_in_time_is_reported(challenge, programs):
    (programs / "squeue").write_text("#!/bin/bash\nexec sleep 30\n")
    pipeline = Pipeline(_write(_with_batch(challenge, "slurm")))
    with pytest.raises(PipelineError, match="'squeue' did not answer within 1 s"):
        pipeline._command("squeue", timeout=1)


def _uninstall(programs: Path, monkeypatch: pytest.MonkeyPatch, name: str) -> None:
    """Take the program *name* away, the one that this computer may have as well: it must not be reached from a test."""
    (programs / name).unlink()
    for tool in ("cat", "grep", "touch"):  # what the stand-ins call
        found = shutil.which(tool)
        assert found is not None
        (programs / tool).symlink_to(found)
    monkeypatch.setenv("PATH", str(programs))


def test_a_missing_scancel_is_reported_with_the_jobs_to_cancel(challenge, programs, monkeypatch):
    (programs / "refuse").write_text("generate-two-burst")
    _uninstall(programs, monkeypatch, "scancel")
    _write(_with_batch(challenge, "slurm"))
    message = " ".join(_run(code=1).split())
    assert "could not be cancelled: 'scancel' could not be run" in message
    assert "Cancel them with 'scancel 101 102 103 104'" in message


def test_htcondor_without_condor_ping_takes_the_jobs(challenge, programs, monkeypatch):
    _uninstall(programs, monkeypatch, "condor_ping")
    _write(_with_batch(challenge, "htcondor"))
    _run()
    assert len(_calls(programs, "condor_submit_dag")) == 1
