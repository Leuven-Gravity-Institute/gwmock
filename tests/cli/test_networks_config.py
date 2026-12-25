"""One configuration declaring sources once and the detector networks that consume them.

The layout expands to the streams it stands for, with every seed derived from one master seed. These tests
hold the expansion to the ``streams`` file one would write by hand, the seeds to the components' names, and two
networks to the same events, and refuse the files that cannot mean one thing.
"""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from gwmock.cli.adapter_orchestration import AdapterOrchestrator
from gwmock.cli.batch import batch_command
from gwmock.cli.merge import merge_command
from gwmock.cli.seal import bookkeeping_reason
from gwmock.cli.simulate import _simulate_impl
from gwmock.cli.utils.config import load_config
from gwmock.cli.utils.networks import expand_networks
from gwmock.cli.utils.streams import expand_streams, load_streams, load_streams_and_components
from gwmock.simulator.seeds import derive_seed

_START = 1_000_000_000
_DURATION = 8
_SEGMENTS = 3
_MASTER = 20250101

_BURSTS = {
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
}
_GLITCH_MODEL = {
    "kind": "scattered_light",
    "rate": 1.0,
    "amplitude_distribution": {"distribution": "lognormal", "mean": 1e-21, "std": 0.0},
    "duration": 2.0,
    "peak_frequency": 10.0,
}
_FILE_NAME = "E-{{ detectors }}_STRAIN_{{ component }}-{{ start_time }}-{{ duration }}.gwf"

CHALLENGE: dict[str, Any] = {
    "seed": _MASTER,
    "globals": {
        "simulator-arguments": {
            "sampling-frequency": 256,
            "duration": _DURATION,
            "total-duration": _SEGMENTS * _DURATION,
            "start-time": _START,
        },
    },
    "output": {"file_name": _FILE_NAME, "arguments": {"channel": "{{ detectors }}:STRAIN"}},
    "sources": {
        "burst": {"population": _BURSTS, "signal": {"backend": "burst", "minimum-frequency": 10}},
        "bbh": {
            "population": {"backend": "file", "source-type": "bbh", "arguments": {"path": "bbh.csv"}},
            "signal": {"waveform-model": "IMRPhenomD", "waveform-backend": "lal", "minimum-frequency": 20},
        },
    },
    "networks": {
        "triangle": {
            "detectors": ["ET-Triangle-Sardinia"],
            "noise": {"arguments": {"psd_file": "ET_10_full_cryo_psd"}},
            "glitches": {"models": [_GLITCH_MODEL]},
            "sources": ["burst", "bbh"],
        },
        "hanford": {
            "detectors": ["H1"],
            "noise": {"arguments": {"psd_file": "ET_10_full_cryo_psd"}},
            "sources": ["burst"],
        },
    },
}

_POPULATION = (
    "detector_frame_mass_1,detector_frame_mass_2,coa_time,distance,declination,right_ascension,"
    "polarization_angle,inclination\n"
    f"36.0,29.0,{_START + 5.0},400.0,0.3,1.1,0.2,0.5\n"
    f"30.0,25.0,{_START + 17.5},600.0,-0.4,2.1,1.2,2.5\n"
)


@pytest.fixture
def challenge() -> dict[str, Any]:
    return copy.deepcopy(CHALLENGE)


def _streams(raw: dict[str, Any]):
    return expand_streams(expand_networks(raw)[0])


def _seeds(raw: dict[str, Any]) -> dict[str, int]:
    return {component.name: component.seed for component in expand_networks(raw)[1]}


def _by_hand() -> dict[str, Any]:
    """The ``streams`` file that says the same as ``CHALLENGE``."""

    def output(component: str) -> dict[str, Any]:
        return {
            "output_directory": component,
            "file_name": _FILE_NAME.replace("{{ component }}", component.upper()),
            "arguments": {"channel": "{{ detectors }}:STRAIN"},
        }

    def stream(network: str, component: str, orchestration: dict[str, Any], seed: int | None = None) -> dict[str, Any]:
        own: dict[str, Any] = {
            "output-directory": f"output/{network}",
            "metadata-directory": f"metadata/{network}/{component}",
        }
        if seed is not None:
            own["simulator-arguments"] = {"seed": seed}
        return {"globals": own, "orchestration": orchestration}

    def noise(network: str, detectors: list[str]) -> dict[str, Any]:
        arguments = {
            "psd_file": "ET_10_full_cryo_psd",
            "detectors": detectors,
            "seed": derive_seed(_MASTER, "networks", network, "noise"),
        }
        return stream(network, "noise", {"noise": {"arguments": arguments, "output": output("noise")}})

    def burst(network: str, detectors: list[str]) -> dict[str, Any]:
        seed = derive_seed(_MASTER, "sources", "burst")
        population = copy.deepcopy(_BURSTS)
        population["arguments"] |= {
            "seed": seed,
            "start_time": _START,
            "end_time": _START + _SEGMENTS * _DURATION,
        }
        signal = {"backend": "burst", "minimum-frequency": 10, "detectors": detectors, "output": output("burst")}
        return stream(network, "burst", {"population": population, "signal": signal}, seed)

    triangle = ["ET-Triangle-Sardinia"]
    glitches = {
        "arguments": {
            "glitches": [_GLITCH_MODEL],
            "detectors": triangle,
            "seed": derive_seed(_MASTER, "networks", "triangle", "glitch"),
        },
        "output": output("glitch"),
    }
    bbh = {
        "population": {"backend": "file", "source-type": "bbh", "arguments": {"path": "bbh.csv"}},
        "signal": {
            "waveform-model": "IMRPhenomD",
            "waveform-backend": "lal",
            "minimum-frequency": 20,
            "detectors": triangle,
            "output": output("bbh"),
        },
    }
    return {
        "globals": copy.deepcopy(CHALLENGE["globals"]),
        "streams": {
            "triangle-noise": noise("triangle", triangle),
            "triangle-glitch": stream("triangle", "glitch", {"noise": glitches}),
            "triangle-burst": burst("triangle", triangle),
            "triangle-bbh": stream("triangle", "bbh", bbh, derive_seed(_MASTER, "sources", "bbh")),
            "hanford-noise": noise("hanford", ["H1"]),
            "hanford-burst": burst("hanford", ["H1"]),
        },
    }


# ---------------------------------------------------------------- expansion


def test_the_layout_expands_to_the_streams_written_by_hand(challenge):
    expanded = _streams(challenge)
    by_hand = expand_streams(_by_hand())
    assert list(expanded) == list(by_hand)
    for name, config in expanded.items():
        assert config.model_dump(by_alias=True) == by_hand[name].model_dump(by_alias=True), name


def test_the_expansion_does_not_change_the_configuration_it_reads(challenge):
    expand_networks(challenge)
    assert challenge == CHALLENGE


def test_a_component_s_batch_section_is_merged_over_the_shared_one(challenge):
    """A source asks for parts without repeating the scheduler, and a network's section is for its own streams."""
    challenge["batch"] = {"scheduler": "slurm", "job-name": "mdc", "submit": {"account": "a", "time": "1:00:00"}}
    challenge["sources"]["burst"]["batch"] = {
        "submit": {"time": "9:00:00"},
        "chunks": {"enabled": True, "n-chunks": 4},
    }
    challenge["networks"]["triangle"]["batch"] = {"submit": {"time": "5:00:00"}}
    streams = _streams(challenge)
    submit = {name: config.batch.submit for name, config in streams.items()}
    assert submit["triangle-burst"] == submit["hanford-burst"] == {"account": "a", "time": "9:00:00"}
    assert submit["triangle-noise"] == submit["triangle-glitch"] == {"account": "a", "time": "5:00:00"}
    assert submit["triangle-bbh"] == submit["hanford-noise"] == {"account": "a", "time": "1:00:00"}
    assert streams["triangle-burst"].batch.chunks.n_chunks == 4
    assert streams["triangle-noise"].batch.chunks is None


def test_configured_directories_hold_one_directory_per_network(challenge):
    challenge["globals"] |= {"output_directory": "frames", "metadata-directory": "records"}
    settings = _streams(challenge)["hanford-burst"].globals
    assert settings.output_directory == "frames/hanford"
    assert settings.metadata_directory == "records/hanford/burst"


def test_the_duty_cycle_goes_with_the_network_s_noise(challenge):
    challenge["networks"]["triangle"]["duty-cycle"] = {"mean-uptime": 1000.0}
    streams = _streams(challenge)
    assert [name for name, config in streams.items() if config.orchestration.duty_cycle] == ["triangle-noise"]


def test_a_source_no_network_consumes_is_named_in_a_warning(challenge, caplog):
    challenge["networks"]["triangle"]["sources"] = ["burst"]
    with caplog.at_level(logging.WARNING, logger="gwmock"):
        assert "triangle-bbh" not in _streams(challenge)
    assert "No network consumes the source(s) bbh" in caplog.text


# ---------------------------------------------------------------- the span


def test_a_population_takes_the_span_of_the_data(challenge):
    arguments = _streams(challenge)["triangle-burst"].orchestration.population.arguments
    assert (arguments["start_time"], arguments["end_time"]) == (_START, _START + _SEGMENTS * _DURATION)


def test_the_span_covers_the_gaps_and_reads_durations_in_words(challenge):
    challenge["globals"]["simulator-arguments"] |= {"total-duration": "1 minute", "segment-gap": 18}
    arguments = _streams(challenge)["triangle-burst"].orchestration.population.arguments
    # 60 s = 3 segments of 8 s and 2 gaps of 18 s.
    assert arguments["end_time"] == _START + 60


def test_a_run_without_a_start_time_starts_at_zero_and_so_does_the_population(challenge):
    del challenge["globals"]["simulator-arguments"]["start-time"]
    arguments = _streams(challenge)["triangle-burst"].orchestration.population.arguments
    assert (arguments["start_time"], arguments["end_time"]) == (0, _SEGMENTS * _DURATION)


def test_numbers_that_yaml_reads_as_text_give_the_span_the_run_covers(tmp_path, challenge):
    """YAML reads ``1e9`` as text. A run converts it, so the population's span must be that of the run's data."""
    challenge["globals"]["simulator-arguments"] |= {"start-time": "1e9", "duration": "8"}
    path = tmp_path / "mdc.yaml"
    path.write_text(yaml.safe_dump(challenge).replace("'1e9'", "1e9"))
    config = load_streams(path)["triangle-burst"]
    assert config.globals.simulator_arguments["start-time"] == "1e9"
    arguments = config.orchestration.population.arguments
    run = AdapterOrchestrator.from_config(config.orchestration, config.globals.simulator_arguments)
    assert float(run.start_time.value) == arguments["start_time"] == _START
    assert arguments["end_time"] == _START + _SEGMENTS * _DURATION


@pytest.mark.parametrize("empty", [{}, None])
def test_an_empty_signal_section_means_the_defaults(challenge, empty):
    challenge["sources"]["burst"]["signal"] = empty
    streams, by_hand = _streams(challenge), _by_hand()
    for name in ("triangle-burst", "hanford-burst"):
        signal = by_hand["streams"][name]["orchestration"]["signal"]
        by_hand["streams"][name]["orchestration"]["signal"] = {key: signal[key] for key in ("detectors", "output")}
        expected = expand_streams(by_hand)[name]
        assert streams[name].model_dump(by_alias=True) == expected.model_dump(by_alias=True)


def test_a_span_the_population_gives_itself_is_kept_and_one_it_cannot_take_is_not_given(challenge):
    challenge["sources"]["burst"]["population"]["arguments"]["end_time"] = _START + 4
    streams = _streams(challenge)
    arguments = streams["triangle-burst"].orchestration.population.arguments
    assert (arguments["start_time"], arguments["end_time"]) == (_START, _START + 4)
    assert streams["triangle-bbh"].orchestration.population.arguments == {"path": "bbh.csv"}


def test_a_backend_that_calls_its_span_gps_start_and_gps_end_is_given_it(challenge):
    challenge["sources"]["bbh"]["population"] = {"backend": "cbc_prior", "source-type": "bbh", "n-samples": 3}
    arguments = _streams(challenge)["triangle-bbh"].orchestration.population.arguments
    assert (arguments["gps_start"], arguments["gps_end"]) == (_START, _START + _SEGMENTS * _DURATION)
    assert "start_time" not in arguments


# ---------------------------------------------------------------- seeds


def test_no_two_components_share_a_seed(challenge):
    challenge["networks"]["triangle"]["sources"] = ["burst", "bbh"]
    seeds = _seeds(challenge)
    assert set(seeds) == {
        "networks/triangle/noise",
        "networks/triangle/glitch",
        "networks/hanford/noise",
        "sources/burst",
        "sources/bbh",
    }
    assert len(set(seeds.values())) == len(seeds)


def test_adding_removing_or_reordering_components_leaves_the_other_seeds(challenge):
    before = _seeds(challenge)
    changed = copy.deepcopy(challenge)
    changed["sources"] = {"extra": changed["sources"]["burst"], **dict(reversed(changed["sources"].items()))}
    del changed["networks"]["triangle"]["glitches"]
    changed["networks"]["triangle"]["sources"] = ["bbh", "extra", "burst"]
    changed["networks"] = {"new": changed["networks"]["hanford"], "triangle": changed["networks"]["triangle"]}
    after = _seeds(changed)
    kept = before.keys() & after.keys()
    assert kept == {"networks/triangle/noise", "sources/burst", "sources/bbh"}
    assert {name: after[name] for name in kept} == {name: before[name] for name in kept}


def test_another_master_seed_changes_every_seed(challenge):
    before = _seeds(challenge)
    challenge["seed"] += 1
    after = _seeds(challenge)
    assert not set(before.values()) & set(after.values())


def test_a_given_seed_is_used_as_given_and_changes_no_other(challenge):
    before = _seeds(challenge)
    challenge["sources"]["burst"]["seed"] = 5
    challenge["networks"]["triangle"]["noise"]["seed"] = 6
    challenge["networks"]["triangle"]["glitches"]["seed"] = 0
    given = {"sources/burst": 5, "networks/triangle/noise": 6, "networks/triangle/glitch": 0}
    assert _seeds(challenge) == before | given
    streams = _streams(challenge)
    for name in ("triangle-burst", "hanford-burst"):
        assert streams[name].orchestration.population.arguments["seed"] == 5
        assert streams[name].globals.simulator_arguments["seed"] == 5
    assert streams["triangle-noise"].orchestration.noise.arguments["seed"] == 6
    assert streams["triangle-glitch"].orchestration.noise.arguments["seed"] == 0


# ---------------------------------------------------------------- refusals


def _set(path: str, value: Any):
    def change(raw: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        for key in parents:
            raw = raw[key]
        raw[last] = value

    return change


def _drop(path: str):
    def change(raw: dict[str, Any]) -> None:
        *parents, last = path.split(".")
        for key in parents:
            raw = raw[key]
        del raw[last]

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_drop("seed"), "master seed.*got None"),
        (_set("seed", -1), "master seed.*got -1"),
        (_set("seed", True), "master seed.*got True"),
        (_set("seed", "20250101"), "master seed.*got '20250101'"),
        (_set("sources.burst.seed", -3), "seed of sources/burst.*got -3"),
        (_set("globals.simulator-arguments.seed", 1), "the master seed is 'seed' at the top level"),
        (_set("networks.hanford.sources", ["bns"]), "'hanford' consumes the source 'bns'.*sources are burst, bbh"),
        (_set("networks.hanford.sources", [{"burst": None}]), "'hanford' consumes the source {'burst': None}"),
        (_set("sources.unused", {"waveform": 1}), r"Source 'unused' has unrecognised key\(s\) waveform"),
        (_set("networks.hanford.sources", "burst"), "'sources' of network 'hanford' must be a list"),
        *(
            (_set("networks.hanford.sources", empty), "'sources' of network 'hanford' must be a list")
            for empty in ("", {}, 0, False)
        ),
        (_set("globals.simulator-arguments.start-time", "soon"), "'start-time' .*a number of seconds, got 'soon'"),
        (_set("globals.simulator-arguments.start-time", True), "'start-time' .*a number of seconds, got True"),
        (_set("globals.simulator-arguments.start-time", float("nan")), "'start-time' .*a number of seconds, got nan"),
        *(
            (_set(f"globals.simulator-arguments.{key}", 10**400), message)
            for key, message in {
                "start-time": r"'start-time' .*a number of seconds, got 10+\.\.\.",
                "duration": r"'duration' .*a number of seconds, got 10+\.\.\.",
                "total-duration": "'globals.simulator-arguments' does not give the span",
            }.items()
        ),
        (_set("globals.simulator-arguments.start-time", None), "'start-time' .*a number of seconds, got None"),
        (_set("globals.simulator-arguments.duration", None), "'duration' .*a number of seconds, got None"),
        (_set("globals.simulator-arguments.duration", [8]), r"'duration' .*a number of seconds, got \[8\]"),
        (_set("globals.simulator-arguments.duration", 0), "'duration' .* must be positive, got 0"),
        (
            _set("globals.simulator-arguments.total-duration", [1]),
            "'globals.simulator-arguments' does not give the span",
        ),
        (_set("sources.burst.population.seed", 1), "'population' of source 'burst' sets 'seed'.*'sources.burst.seed'"),
        (_set("networks.hanford.sources", ["burst", "burst"]), "both be the stream 'hanford-burst'"),
        (_set("sources.noise", {}), "cannot be named 'noise'"),
        (_set("sources.glitch", {}), "cannot be named 'glitch'"),
        (_set("sources", {"a/b": {}}), "'a/b' under 'sources' is not allowed"),
        (_set("networks", {}), "'networks' must be a non-empty mapping"),
        (_drop("networks"), "'networks' must be a non-empty mapping"),
        (_set("streams", {}), "does not take 'streams'"),
        (_set("orchestration", {}), "does not take 'orchestration'"),
        (_set("networks.hanford.psd", 1), r"Network 'hanford' has unrecognised key\(s\) psd"),
        (_set("sources.burst.waveform", 1), r"Source 'burst' has unrecognised key\(s\) waveform"),
        (
            _set("networks.hanford.noise.psd_file", 1),
            r"'noise' of network 'hanford' has unrecognised key\(s\) psd_file",
        ),
        (_set("output.format", "gwf"), r"'output' has unrecognised key\(s\) format"),
        (_set("networks.hanford.detectors", []), "Network 'hanford' needs 'detectors'"),
        (_set("networks.hanford", {"detectors": ["H1"]}), "Network 'hanford' generates nothing"),
        (_set("networks.hanford.duty-cycle", {}), None),
        (_set("networks.triangle.glitches", {"models": []}), "'glitches' of network 'triangle' needs 'models'"),
        (_set("networks.triangle.noise.arguments.seed", 1), "noise of network 'triangle' sets 'seed'"),
        (_set("networks.triangle.noise.arguments.detectors", ["H1"]), "noise of network 'triangle' sets 'detectors'"),
        (_set("networks.triangle.noise.arguments.glitches", []), "noise of network 'triangle' sets 'glitches'"),
        (
            _set("sources.burst.population.arguments.seed", 1),
            "population of source 'burst' sets 'seed'.*'sources.burst.seed', beside",
        ),
        (_set("sources.burst.signal.detectors", ["H1"]), "'signal' of source 'burst' sets 'detectors'"),
        (_set("sources.burst.signal.output", {}), "'signal' of source 'burst' sets 'output'"),
        (_drop("sources.burst.signal"), "Source 'burst' needs a 'signal' section"),
        (_drop("sources.burst.population"), "Source 'burst' needs a population"),
        (
            _set("sources.burst.batch", {"job-name": "first", "job_name": "second"}),
            "'batch' of sources/burst: 'job-name' and 'job_name' are two spellings of one key",
        ),
        (_set("sources.burst.population.backend", "no_such"), "backend of the population of source 'burst'"),
    ],
)
def test_a_malformed_file_is_refused_naming_the_component(tmp_path, challenge, change, message):
    change(challenge)
    path = tmp_path / "mdc.yaml"
    path.write_text(yaml.safe_dump(challenge, sort_keys=False))
    if message is None:
        assert load_streams(path)
        return
    with pytest.raises(ValueError, match=f"(?s)Configuration validation failed: .*{message}"):
        load_streams(path)


def test_two_components_that_would_be_one_stream_are_refused(challenge):
    challenge["sources"]["b-burst"] = challenge["sources"]["burst"]
    challenge["networks"] = {
        "a": {"detectors": ["H1"], "sources": ["b-burst"]},
        "a-b": {"detectors": ["L1"], "sources": ["burst"]},
    }
    with pytest.raises(ValueError, match="both be the stream 'a-b-burst'"):
        expand_networks(challenge)


def test_a_duty_cycle_without_noise_is_refused(challenge):
    del challenge["networks"]["triangle"]["noise"]
    challenge["networks"]["triangle"]["duty-cycle"] = {}
    streams = _streams(
        {**challenge, "networks": {"triangle": {**challenge["networks"]["triangle"], "duty-cycle": None}}}
    )
    assert "triangle-noise" not in streams
    with pytest.raises(ValueError, match="duty cycle of network 'triangle' needs its 'noise'"):
        expand_networks(challenge)


def test_the_single_run_loader_points_to_the_multi_stream_one(tmp_path, challenge):
    path = tmp_path / "mdc.yaml"
    path.write_text(yaml.safe_dump(challenge))
    with pytest.raises(ValueError, match="declares several streams"):
        load_config(path)


@pytest.mark.parametrize("kept", [("sources", "networks"), ("sources",), ("networks",)])
def test_seal_recognises_the_layout_as_a_configuration(tmp_path, challenge, kept):
    path = tmp_path / "notes.txt"
    path.write_text(yaml.safe_dump({key: challenge[key] for key in kept}))
    assert "configuration" in bookkeeping_reason(path)


@pytest.mark.parametrize(
    "unrelated",
    [
        {"sources": {"a": "b"}, "networks": ["H1"]},
        {"sources": {"census": {"population": 100}}},
        {"sources": {"census": {"population": {"year": 2020}}}},
        {"networks": {"triangle": {"detectors": ["ET1", "ET2", "ET3"]}}},
    ],
)
def test_seal_leaves_unrelated_files_with_the_same_keys_alone(tmp_path, unrelated):
    path = tmp_path / "notes.txt"
    path.write_text(yaml.safe_dump(unrelated))
    assert bookkeeping_reason(path) is None


# ---------------------------------------------------------------- running it


def _write(tmp_path: Path, name: str, raw: dict[str, Any]) -> Path:
    directory = tmp_path / name
    directory.mkdir()
    (directory / "bbh.csv").write_text(_POPULATION)
    path = directory / "mdc.yaml"
    path.write_text(yaml.safe_dump(raw, sort_keys=False))
    return path


def _strain(root: Path) -> dict[str, np.ndarray]:
    from gwpy.io.gwf import iter_channel_names
    from gwpy.timeseries import TimeSeries

    frames = {}
    for path in sorted((root / "output").rglob("*.gwf")):
        if "parts" in path.parts:
            continue
        for channel in iter_channel_names(str(path)):
            frames[f"{path.relative_to(root)}:{channel}"] = TimeSeries.read(path, channel).value
    return frames


def _population_record(root: Path, stream: str, index: int = 0) -> dict[str, Any]:
    record = root / "metadata" / stream / f"orchestration-{index}.metadata.json"
    return json.loads(record.read_text())


@pytest.mark.requires_gwpy
@pytest.mark.integration
@pytest.mark.slow
def test_a_run_equals_the_streams_written_by_hand_and_both_networks_see_the_same_events(tmp_path, monkeypatch):
    challenge = _write(tmp_path, "challenge", CHALLENGE)
    by_hand = _write(tmp_path, "by_hand", _by_hand())
    for path in (challenge, by_hand):
        monkeypatch.chdir(path.parent)
        _simulate_impl(str(path))
    ours, theirs = _strain(challenge.parent), _strain(by_hand.parent)
    assert ours.keys() == theirs.keys()
    assert len(ours) == _SEGMENTS * (4 * 3 + 2)
    assert all(np.array_equal(ours[name], theirs[name]) for name in ours)
    assert any(np.any(values) for name, values in ours.items() if "BURST" in name)

    injected = []
    digests = set()
    for stream in ("triangle/burst", "hanford/burst"):
        records = [_population_record(challenge.parent, stream, index) for index in range(_SEGMENTS)]
        injected.append([injection["parameters"] for record in records for injection in record["signal"]["injections"]])
        digests |= {record["population"]["events_sha256"] for record in records}
    assert injected[0]
    assert injected[0] == injected[1]
    assert len(digests) == 1
    assert _population_record(challenge.parent, "triangle/bbh")["population"]["events_sha256"] not in digests


@pytest.mark.requires_gwpy
@pytest.mark.integration
@pytest.mark.slow
def test_merged_parts_equal_those_of_the_streams_file_and_add_up_to_the_unsplit_stream(tmp_path, monkeypatch):
    whole = _write(tmp_path, "whole", CHALLENGE)
    monkeypatch.chdir(whole.parent)
    _simulate_impl(str(whole), streams=["triangle-burst"])
    split, by_hand = _write(tmp_path, "split", CHALLENGE), _write(tmp_path, "by_hand", _by_hand())
    for path in (split, by_hand):
        monkeypatch.chdir(path.parent)
        for part in ("1/2", "2/2"):
            _simulate_impl(str(path), streams=["triangle-burst"], part=part)
        merge_command(parts=Path("metadata/triangle/burst"))
    unsplit, merged, by_hand_merged = (_strain(path.parent) for path in (whole, split, by_hand))
    assert merged.keys() == by_hand_merged.keys()
    assert all(np.array_equal(merged[name], by_hand_merged[name]) for name in merged)
    assert unsplit.keys() == merged.keys()
    for name, values in unsplit.items():
        np.testing.assert_allclose(merged[name], values, rtol=0.0, atol=1e-14 * max(np.abs(values).max(), 1e-300))


def test_batch_writes_one_job_per_stream_and_an_array_for_a_split_source(tmp_path, monkeypatch, challenge):
    challenge["batch"] = {"scheduler": "slurm", "job-name": "mdc"}
    challenge["sources"]["burst"]["batch"] = {"chunks": {"enabled": True, "n-chunks": 4}}
    path = _write(tmp_path, "batch", challenge)
    monkeypatch.chdir(path.parent)
    batch_command(config=path)
    jobs = {job.stem: job.read_text() for job in Path("slurm/submit").iterdir()}
    assert set(jobs) == {f"mdc-{stream}" for stream in _streams(challenge)}
    assert {name for name, text in jobs.items() if "--array=1-4" in text} == {"mdc-triangle-burst", "mdc-hanford-burst"}


def test_batch_refuses_a_limit_for_the_noise_and_glitches_of_a_network(tmp_path, monkeypatch, challenge):
    """A limit for all is for the sources, but one that a network gives itself has nothing to limit."""
    split = {"enabled": True, "n-chunks": 4, "max-running": 2}
    challenge["batch"] = {"scheduler": "slurm", "job-name": "mdc", "chunks": split}
    path = _write(tmp_path, "shared", challenge)
    monkeypatch.chdir(path.parent)
    batch_command(config=path)
    assert "--array=1-4%2\n" in Path("slurm/submit/mdc-triangle-burst.submit").read_text()

    challenge["networks"]["triangle"]["batch"] = {"chunks": {"max-running": 3}}
    path = _write(tmp_path, "own", challenge)
    monkeypatch.chdir(path.parent)
    with pytest.raises(ValueError, match="no effect for the noise and glitches of network 'triangle'"):
        batch_command(config=path)
    assert not Path("slurm").exists()


def test_a_dry_run_lists_every_component_with_its_seed_and_its_events(tmp_path, monkeypatch, caplog, challenge):
    challenge["networks"]["hanford"]["noise"]["seed"] = 7
    path = _write(tmp_path, "dry", challenge)
    monkeypatch.chdir(path.parent)
    with caplog.at_level(logging.INFO, logger="gwmock"):
        _simulate_impl(str(path), dry_run=True)
    lines = [record.getMessage() for record in caplog.records if ": seed " in record.getMessage()]
    seeds = {component.name: component.seed for component in load_streams_and_components(path)[1]}
    assert [line.split(":")[0] for line in lines] == list(seeds)
    text = "\n".join(lines)
    assert f"sources/bbh: seed {seeds['sources/bbh']} (derived), 2 events, for triangle-bbh" in text
    assert f"networks/triangle/noise: seed {seeds['networks/triangle/noise']} (derived), for triangle-noise" in text
    assert "networks/hanford/noise: seed 7 (given), for hanford-noise" in text
    assert "events, for triangle-burst, hanford-burst" in text
    assert not Path("output").exists()

    caplog.clear()
    with caplog.at_level(logging.INFO, logger="gwmock"):
        _simulate_impl(str(path), dry_run=True, streams=["hanford-burst"])
    lines = [record.getMessage() for record in caplog.records if ": seed " in record.getMessage()]
    assert len(lines) == 1
    assert lines[0].endswith("events, for hanford-burst")
