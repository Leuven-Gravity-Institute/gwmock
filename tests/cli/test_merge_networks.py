"""``gwmock merge --config``: every network's streams added up into the strain its detectors record."""

from __future__ import annotations

import copy
import json
import shutil
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml

from gwmock.cli.adapter_orchestration import AdapterOrchestrator
from gwmock.cli.merge import merge_command
from gwmock.cli.simulate import _simulate_impl
from gwmock.cli.utils import streams as streams_module
from gwmock.cli.utils.networks import network_strain
from gwmock.cli.utils.streams import load_network_strain, load_streams, segment_starts
from gwmock.utils.template import expand_template_variables

pytestmark = pytest.mark.requires_gwpy

_START = 1_000_000_000
_DURATION = 8
_SEGMENTS = 3

CHALLENGE: dict[str, Any] = {
    "seed": 7,
    "globals": {
        "simulator-arguments": {
            "sampling-frequency": 256,
            "duration": _DURATION,
            "total-duration": _SEGMENTS * _DURATION,
            "start-time": _START,
        },
    },
    "output": {
        "file_name": "E-{{ detectors }}_STRAIN_{{ component }}-{{ start_time }}-{{ duration }}.gwf",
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
        "pair": {
            "detectors": ["H1", "L1"],
            "noise": {"arguments": {"psd_file": "ET_10_full_cryo_psd"}},
            "duty-cycle": {
                "mean-uptime": 9.0,
                "mean-downtime": 4.0,
                "correlated-downtime-fraction": 0.0,
                "maintenance": {"strategy": "none"},
            },
            "glitches": {
                "models": [
                    {
                        "kind": "scattered_light",
                        "rate": 1.0,
                        "amplitude_distribution": {"distribution": "lognormal", "mean": 1e-21, "std": 0.0},
                        "duration": 2.0,
                        "peak_frequency": 10.0,
                    }
                ]
            },
            "sources": ["burst"],
        },
        "single": {
            "detectors": ["V1"],
            "noise": {"arguments": {"psd_file": "ET_10_full_cryo_psd"}},
            "sources": ["burst"],
        },
    },
}
_PARTS = 2
#: Most that a merge may change a sample of the sum, relative to its rms.
_OFFSET = 1e-13
_LISTED = "one name for each detector"


@pytest.fixture(scope="module")
def generated(tmp_path_factory) -> Path:
    """The streams of ``CHALLENGE``, with the pair's bursts in parts and those of the single detector whole."""
    root = tmp_path_factory.mktemp("generated")
    (root / "mdc.yaml").write_text(yaml.safe_dump(CHALLENGE, sort_keys=False))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        whole = [name for name in load_streams(Path("mdc.yaml")) if name != "pair-burst"]
        _simulate_impl("mdc.yaml", streams=whole)
        for part in range(1, _PARTS + 1):
            _simulate_impl("mdc.yaml", streams=["pair-burst"], part=f"{part}/{_PARTS}")
    return root


@pytest.fixture
def run(generated, tmp_path, monkeypatch) -> Path:
    shutil.copytree(generated, tmp_path / "run")
    monkeypatch.chdir(tmp_path / "run")
    return Path("mdc.yaml")


def _read(path: Path, channel: str) -> np.ndarray:
    from gwpy.timeseries import TimeSeries

    return TimeSeries.read(path, channel).value


def _strain(network: str) -> dict[str, np.ndarray]:
    files = sorted(Path("output", network, "strain").glob("*.gwf"))
    return {file.name: _read(file, f"{file.name[2:4]}:RAW") for file in files}


def _names(detectors: list[str], segments=range(_SEGMENTS)) -> list[str]:
    return sorted(f"E-{d}_STRAIN-{_START + i * _DURATION}-{_DURATION}.gwf" for d in detectors for i in segments)


def test_the_strain_is_the_sum_of_the_streams(run):
    merge_command(config=run)
    assert list(_strain("pair")) == _names(["H1", "L1"])
    assert list(_strain("single")) == _names(["V1"])
    observed = 0
    for network, components in {"pair": ["noise", "glitch"], "single": ["noise", "burst"]}.items():
        for name, strain in _strain(network).items():
            channel = f"{name[2:4]}:RAW"
            file = name.replace("STRAIN-", "STRAIN_{}-")
            total = sum(_read(Path("output", network, c, file.format(c.upper())), channel) for c in components)
            if network == "pair":
                parts = list(Path("output/pair/burst/parts").rglob(file.format("BURST")))
                assert parts
                total = total + sum(_read(part, channel) for part in parts)
            changed = np.abs(strain - total)[np.isfinite(strain)]
            np.testing.assert_array_equal(np.isnan(strain), np.isnan(total))
            assert 0 < changed.max() < _OFFSET * np.sqrt(np.nanmean(total**2))
            observed += np.isfinite(strain).sum()
    assert observed


def _coloured_noise(samples: int, sampling_frequency: int) -> np.ndarray:
    from gwmock_noise.simulators.colored import ColoredNoiseSimulator

    duration = samples / sampling_frequency
    simulator = ColoredNoiseSimulator(
        psd_file="ET_10_full_cryo_psd",
        detectors=["V1"],
        duration=duration,
        sampling_frequency=sampling_frequency,
        seed=3,
    )
    data = simulator.generate(duration, sampling_frequency, ["V1"], seed=3)
    return np.asarray(data["V1"])


def test_the_last_bits_do_not_show_where_a_signal_is_zero(tmp_path, monkeypatch):
    """A sum has evenly spread last bits and the noise alone has not, so they must be hidden where nothing is added."""
    from gwpy.timeseries import TimeSeries

    from gwmock.cli.merge import _merge_files

    monkeypatch.chdir(tmp_path)
    samples = 2**20
    noise = _coloured_noise(samples, 8192)
    signal = 1e-3 * noise.std() * np.sin(0.1 * np.arange(samples))
    signal[samples // 2 :] = 0.0
    for name, values in {"noise": noise, "signal": signal}.items():
        TimeSeries(values, t0=_START, sample_rate=8192, name="V1:RAW", channel="V1:RAW").write(f"{name}.gwf")
    _merge_files(
        file_names=[Path("noise.gwf"), Path("signal.gwf")],
        channels=["V1:RAW"],
        output="strain.gwf",
        metadata=None,
        author=None,
        email=None,
        include_injection_parameters=False,
        split_metadata=False,
        embed_metadata=False,
        force=True,
        offset_seed=11,
    )
    strain = _read(Path("strain.gwf"), "V1:RAW")
    zeros = (strain.view(np.uint64) & 0b1111) == 0
    with_signal, without = zeros[: samples // 2].mean(), zeros[samples // 2 :].mean()
    sigma = np.sqrt(2 * (1 / 16) * (15 / 16) / (samples // 2))
    assert abs(with_signal - without) < 5 * sigma


def test_merging_again_gives_the_same_strain_and_another_seed_another(generated, tmp_path, monkeypatch):
    offsets = {}
    for seed in (CHALLENGE["seed"], CHALLENGE["seed"] + 1):
        folder = tmp_path / str(seed)
        shutil.copytree(generated, folder)
        monkeypatch.chdir(folder)
        run = Path("mdc.yaml")
        if seed != CHALLENGE["seed"]:
            shutil.rmtree("output")
            shutil.rmtree("metadata")
            run.write_text(yaml.safe_dump({**CHALLENGE, "seed": seed}, sort_keys=False))
            _simulate_impl("mdc.yaml", streams=["single-noise", "single-burst"])
        strains = []
        for _ in range(2):
            merge_command(config=run, network=["single"], overwrite=True)
            strains.append(_strain("single"))
        assert all(np.array_equal(strains[0][name], strains[1][name]) for name in strains[0])
        offsets[seed] = []
        for name, strain in strains[0].items():
            file = name.replace("STRAIN-", "STRAIN_{}-")
            streams = [_read(Path("output/single", c, file.format(c.upper())), "V1:RAW") for c in ("noise", "burst")]
            total = sum(streams)
            offsets[seed].append((strain - total) / np.sqrt(np.mean(total**2)))
    first, second = offsets.values()
    drawn = [*first, *second]
    correlations = np.corrcoef(drawn)[np.triu_indices(len(drawn), 1)]
    assert np.abs(correlations).max() < 5 / np.sqrt(_DURATION * 256)  # every frame and seed has offsets of its own


def test_a_network_without_noise_is_the_exact_sum(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    challenge = copy.deepcopy(CHALLENGE)
    challenge["networks"] = {"single": {"detectors": ["V1"], "sources": ["burst", "more"]}}
    challenge["sources"]["more"] = copy.deepcopy(challenge["sources"]["burst"])
    Path("mdc.yaml").write_text(yaml.safe_dump(challenge, sort_keys=False))
    _simulate_impl("mdc.yaml")
    merge_command(config=Path("mdc.yaml"))
    for name, strain in _strain("single").items():
        file = name.replace("STRAIN-", "STRAIN_{}-")
        parts = [_read(Path("output/single", c, file.format(c.upper())), "V1:RAW") for c in ("burst", "more")]
        np.testing.assert_array_equal(strain, sum(parts))


def test_the_signals_reach_the_merged_strain(run):
    """The noise is far larger than the bursts, so that the sum above holds them is shown on their own."""
    raw = yaml.safe_load(run.read_text())
    noise = {}
    merge_command(config=run, network=["single"])
    for name, strain in _strain("single").items():
        file = Path("output/single/noise", name.replace("STRAIN-", "STRAIN_NOISE-"))
        noise[name] = strain - _read(file, "V1:RAW")
    assert raw["networks"]["single"]["sources"] == ["burst"]
    assert any(np.abs(values).max() > 0 for values in noise.values())


def test_a_duty_cycle_stays_in_the_merged_strain(run):
    merge_command(config=run, network=["pair"])
    masked = 0
    for name, strain in _strain("pair").items():
        noise = _read(Path("output/pair/noise", name.replace("STRAIN-", "STRAIN_NOISE-")), f"{name[2:4]}:RAW")
        np.testing.assert_array_equal(np.isnan(strain), np.isnan(noise))
        masked += np.isnan(strain).sum()
        state = f"{name[2:4]}:STATE_VECTOR"
        index = (int(name.split("-")[2]) - _START) // _DURATION
        (vector,) = Path("output/pair").rglob(f"duty-cycle-{name[2:4]}-{index}.hdf5")
        np.testing.assert_array_equal(_read(Path("output/pair/strain", name), state), _read(vector, state))
    assert masked


def test_the_shares_of_the_frames_equal_the_whole_merge(run):
    merge_command(config=run)
    whole = {**_strain("pair"), **_strain("single")}
    for network in ("pair", "single"):
        shutil.rmtree(Path("output", network, "strain"))
    written = []
    for part in range(1, 5):  # more shares than frames: one of them has nothing to do
        merge_command(config=run, part=f"{part}/4")
        now = {*_strain("pair"), *_strain("single")}
        written.append(len(now) - sum(written))
    assert sorted(written) == [0, 3, 3, 3]
    shares = {**_strain("pair"), **_strain("single")}
    assert shares.keys() == whole.keys()
    assert all(np.array_equal(shares[name], whole[name], equal_nan=True) for name in whole)


def test_parts_are_added_up_once(run):
    """A second merge leaves the added-up frames alone, unless a part has been made again since."""
    merge_command(config=run, network=["pair"])
    frames = sorted(Path("output/pair/burst").glob("*.gwf"))
    assert len(frames) == 2 * _SEGMENTS
    before = {file: file.stat().st_mtime_ns for file in frames}
    merge_command(config=run, network=["pair"], overwrite=True)
    assert {file: file.stat().st_mtime_ns for file in frames} == before

    record = frames[0].with_suffix(".metadata.yaml")
    changed = yaml.safe_load(record.read_text())
    source = next(iter(changed["source_files"].values()))
    source["file_hashes"] = dict.fromkeys(source["file_hashes"], "sha256:0")
    record.write_text(yaml.safe_dump(changed))
    merge_command(config=run, network=["pair"], overwrite=True)
    assert frames[0].stat().st_mtime_ns > before[frames[0]]
    assert frames[1].stat().st_mtime_ns == before[frames[1]]


def test_each_file_has_a_record_of_its_sources(run):
    merge_command(config=run, network=["pair"])
    name = _names(["H1"])[0]
    record = yaml.safe_load(Path("output/pair/strain", name).with_suffix(".metadata.yaml").read_text())
    kinds = {Path(source).parent.name for source in record["source_files"]}
    assert kinds == {"noise", "glitch", "burst", "duty-cycle"}
    assert list(record["file_hashes"]) == [name]
    assert record["relative_offset"] == 5e-14


def _remove(pattern: str):
    def change() -> None:
        files = sorted(Path().glob(pattern))
        assert files
        files[-1].unlink()

    return change


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (_remove("metadata/pair/noise/*.metadata.json"), r"'pair-noise' of network 'pair' has not finished: 2 frame"),
        (_remove("metadata/pair/burst/parts/0002-of-0002/*.metadata.json"), "'pair-burst'.*(0002-of-0002|missing: 2)"),
        (lambda: shutil.rmtree("metadata/pair/glitch"), "'pair-glitch' has not been run"),
        (lambda: shutil.rmtree("metadata/pair/burst/parts/0001-of-0002"), "'pair-burst': 1 of 2 parts are missing"),
        (lambda: shutil.copytree("metadata/single/burst", "metadata/pair/burst", dirs_exist_ok=True), "whole and in"),
    ],
)
def test_an_incomplete_stream_is_refused_before_anything_is_written(run, change, message):
    change()
    with pytest.raises(ValueError, match=message):
        merge_command(config=run, network=["pair"])
    assert not Path("output/pair/strain").exists()
    assert not list(Path("output/pair/burst").glob("*.gwf"))


def test_a_share_is_refused_while_another_share_s_frames_are_missing(run):
    _remove("metadata/pair/noise/*.metadata.json")()
    with pytest.raises(ValueError, match="'pair-noise' of network 'pair' has not finished"):
        merge_command(config=run, network=["pair"], part=f"1/{_SEGMENTS}")


@pytest.mark.parametrize("pattern", ["noise/*.gwf", "burst/parts/0002-of-0002/*.gwf", "duty-cycle/*.hdf5"])
def test_a_share_is_refused_while_another_share_s_file_is_missing(run, pattern):
    _remove(f"output/pair/{pattern}")()
    with pytest.raises(FileNotFoundError, match="are missing though their records are there"):
        merge_command(config=run, network=["pair"], part=f"1/{_SEGMENTS}")
    assert not Path("output/pair/strain").exists()


def test_parts_can_be_deleted_once_they_are_added_up(run):
    merge_command(config=run, network=["pair"])
    before = _strain("pair")
    for file in Path("output/pair/burst/parts").rglob("*.gwf"):
        file.unlink()
    merge_command(config=run, network=["pair"], overwrite=True)
    after = _strain("pair")
    assert all(np.array_equal(after[name], strain, equal_nan=True) for name, strain in before.items())


def test_records_that_leave_a_detector_out_are_refused(run):
    """With one stream there is no other to miss the detector in."""
    challenge = yaml.safe_load(run.read_text())
    for key in ("sources", "glitches"):
        del challenge["networks"]["pair"][key]
    run.write_text(yaml.safe_dump(challenge, sort_keys=False))
    for file in Path("metadata/pair/noise").glob("*.metadata.json"):
        record = json.loads(file.read_text())
        record["outputs"] = [output for output in record["outputs"] if output.get("channels") != ["H1:RAW"]]
        file.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="name only L1 of its detectors H1, L1"):
        merge_command(config=run, network=["pair"])
    assert not Path("output/pair/strain").exists()


def test_a_file_that_is_not_the_recorded_one_is_refused(run):
    name = _names(["V1"])[0].replace("STRAIN-", "STRAIN_NOISE-")
    other = _names(["V1"])[1].replace("STRAIN-", "STRAIN_NOISE-")
    shutil.copy(Path("output/single/noise", other), Path("output/single/noise", name))
    with pytest.raises(ValueError, match=f"Hash mismatch for file {name}"):
        merge_command(config=run, network=["single"])
    assert not _strain("single")


@pytest.mark.parametrize("network", ["single", "pair"])
def test_a_wrong_file_of_a_later_frame_leaves_nothing_written(run, network):
    """The last frame's noise, and in the pair the last part of a split source, checked after everything else."""
    pattern = "burst/parts/0002-of-0002/*.gwf" if network == "pair" else "noise/*.gwf"
    files = sorted(Path("output", network).glob(pattern))
    shutil.copy(files[0], files[-1])
    with pytest.raises(ValueError, match=f"Hash mismatch for file {files[-1].name}"):
        merge_command(config=run, network=[network])
    assert not Path("output", network, "strain").exists()
    assert not list(Path("output/pair/burst").glob("*.gwf"))


def _change_record(pattern: str, *place: str, value: Any = None) -> None:
    """Set one entry of a record, or remove it."""
    record = sorted(Path("metadata").glob(pattern))[0]
    document = json.loads(record.read_text())
    node = document
    for key in place[:-1]:
        node = node[key]
    if value is None:
        del node[place[-1]]
    else:
        node[place[-1]] = value
    record.write_text(json.dumps(document))


_SIMULATOR = ("config", "globals", "simulator-arguments")


@pytest.mark.parametrize(
    ("pattern", "place", "value"),
    [
        ("single/noise/*.metadata.json", ("config", "orchestration", "noise", "arguments", "seed"), 999999),
        ("single/noise/*.metadata.json", ("config", "orchestration", "noise", "arguments", "psd_file"), "other"),
        ("single/burst/*.metadata.json", ("config", "orchestration", "signal", "minimum-frequency"), 20.0),
        ("single/burst/*.metadata.json", (*_SIMULATOR, "sampling-frequency"), 512),
        ("single/burst/*.metadata.json", ("simulator_config", "signal", "minimum-frequency"), 20.0),
        ("single/noise/*.metadata.json", ("seed",), 999999),
    ],
)
def test_a_stream_run_from_other_settings_is_refused(run, pattern, place, value):
    _change_record(pattern, *place, value=value)
    stream, setting = pattern.split("/")[1], place[-1]
    with pytest.raises(ValueError, match=rf"'single-{stream}' was run from another configuration.*{setting}'"):
        merge_command(config=run, network=["single"])
    assert not Path("output/single/strain").exists()


@pytest.fixture(scope="module")
def with_paths(tmp_path_factory) -> Path:
    """The single detector's streams, run with settings that name paths and one that is a template."""
    root = tmp_path_factory.mktemp("paths")
    challenge = json.loads(json.dumps(CHALLENGE))
    del challenge["networks"]["pair"]
    challenge["globals"]["simulator-arguments"] |= {
        "home": "~/data/file.txt",
        "outside": "/elsewhere/data/file.txt",
        "inside": str(root / "data" / "file.txt"),
        "note": "made with ~/data/file.txt",
        "template": "{{ detectors }}.txt",
    }
    (root / "mdc.yaml").write_text(yaml.safe_dump(challenge, sort_keys=False))
    with pytest.MonkeyPatch.context() as patch:
        patch.chdir(root)
        _simulate_impl("mdc.yaml")
    return root


@pytest.fixture(params=["private details there", "private details gone"])
def paths(with_paths, request, monkeypatch) -> bool:
    """In a run whose settings name paths; whether its records have the shortened ones only."""
    monkeypatch.chdir(with_paths)
    shutil.rmtree("output/single/strain", ignore_errors=True)
    private = sorted(Path("metadata").rglob("*private*"))
    assert private
    gone = request.param.endswith("gone")
    if gone:
        for file in private:
            file.rename(f"{file}.away")
    yield gone
    if gone:
        for file in private:
            Path(f"{file}.away").rename(file)


def test_a_run_whose_settings_name_paths_is_merged(paths):
    merge_command(config=Path("mdc.yaml"))
    assert list(_strain("single")) == _names(["V1"])


@pytest.mark.parametrize(
    ("setting", "value", "told_when_shortened"),
    [
        ("home", "~/data/other.txt", True),
        ("outside", "/elsewhere/data/other.txt", True),
        ("inside", "/another/data/file.txt", True),
        ("template", "{{ start_time }}.txt", True),
        ("template", "V1.txt", True),
        ("home", "~/other/file.txt", False),
        ("outside", "/another/data/file.txt", False),
    ],
)
def test_a_changed_path_or_template_is_refused(paths, tmp_path, setting, value, told_when_shortened):
    """Unless the record holds only the file name, which stays the same."""
    challenge = yaml.safe_load(Path("mdc.yaml").read_text())
    challenge["globals"]["simulator-arguments"][setting] = value
    changed = tmp_path / "changed.yaml"
    changed.write_text(yaml.safe_dump(challenge, sort_keys=False))
    if paths and not told_when_shortened:
        merge_command(config=changed)
        return
    with pytest.raises(ValueError, match=f"run from another configuration.*{setting}'"):
        merge_command(config=changed)
    assert not Path("output/single/strain").exists()


@pytest.mark.parametrize(
    ("directory", "folder"),
    [
        ("working-directory", ""),
        ("output-directory", ""),
        ("output-directory", "{{ detectors }}/data/"),
        ("output-directory", _LISTED),
    ],
)
def test_a_run_in_an_absolute_directory_is_merged_without_its_private_details(tmp_path, monkeypatch, directory, folder):
    """Run and merged from another directory, with a source in parts and a duty cycle; records hold no full path."""
    segments = 2
    root = tmp_path / "elsewhere"
    root.mkdir()
    challenge = json.loads(json.dumps(CHALLENGE))
    del challenge["networks"]["single"]
    challenge["globals"][directory] = str(root)
    challenge["output"]["file_name"] = folder + challenge["output"]["file_name"]
    if folder == _LISTED:
        name = "E-{}_STRAIN_{{{{ component }}}}-{{{{ start_time }}}}-8.gwf"
        challenge["output"]["file_name"] = [f"of_{detector}/{name.format(detector)}" for detector in ("H1", "L1")]
        challenge["merge"] = {"file_name": CHALLENGE["output"]["file_name"].replace("_{{ component }}", "")}
        # Noise files named by a list keep their template, so each frame would be written over the last.
        segments = 1
    challenge["globals"]["simulator-arguments"]["total-duration"] = segments * _DURATION
    here = tmp_path / "here"
    here.mkdir()
    monkeypatch.chdir(here)
    Path("mdc.yaml").write_text(yaml.safe_dump(challenge, sort_keys=False))
    _simulate_impl("mdc.yaml", streams=[name for name in load_streams(Path("mdc.yaml")) if name != "pair-burst"])
    parts = min(_PARTS, segments)
    for part in range(1, parts + 1):
        _simulate_impl("mdc.yaml", streams=["pair-burst"], part=f"{part}/{parts}")
    merge_command(config=Path("mdc.yaml"))
    strain = next(root.rglob("strain"))
    expected = {file.name: _read(file, f"{file.name[2:4]}:RAW") for file in sorted(strain.rglob("*.gwf"))}
    assert sorted(expected) == _names(["H1", "L1"], range(segments))
    for whole in [strain, *root.rglob("pair/burst"), *here.rglob("pair/burst")]:
        for file in whole.rglob("*") if "metadata" not in str(whole.relative_to(tmp_path)) else ():
            if file.is_file() and "parts" not in file.parts:
                file.unlink()
    private = [file for file in tmp_path.rglob("*private*") if file.is_file()]
    assert private
    for file in private:
        file.unlink()
    merge_command(config=Path("mdc.yaml"))
    for file in strain.rglob("*.gwf"):
        np.testing.assert_array_equal(_read(file, f"{file.name[2:4]}:RAW"), expected.pop(file.name))
    assert not expected


@pytest.mark.parametrize("key", ["file_name", "channel"])
def test_a_list_in_output_needs_a_name_under_merge(run, key):
    raw = yaml.safe_load(run.read_text())
    output = raw["output"] if key == "file_name" else raw["output"]["arguments"]
    output[key] = [output[key].replace("{{ detectors }}", detector) for detector in ("H1", "L1")]
    del raw["networks"]["single"]
    run.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match=f"'{key}' under 'output' is a list.*Give '{key}' under 'merge'"):
        merge_command(config=run)


@pytest.mark.parametrize(
    "names",
    [
        "{{ detectors }}/E-{{ component }}-{{ start_time }}.gwf",
        ["a/E-{{ duration }}.gwf", "b/E-8.gwf"],
        # In the second segment, from 8 s.
        ["by_start/E-{{ start_time }}.gwf", "by_duration/E-{{ duration }}.gwf"],
        ["a/E-{{ start_time }}.gwf", "a/E-{{start_time}}.gwf"],
        ["a/E-{{ counter }}.gwf", "b/E-2.gwf"],
        ["a/E-{{ end_time }}.gwf", "b/E-24.gwf"],
        ["E.gwf", "E.gwf"],
    ],
)
def test_two_files_of_one_name_are_refused_before_the_run(tmp_path, monkeypatch, names):
    """A record holds one hash per file name."""
    monkeypatch.chdir(tmp_path)
    challenge = json.loads(json.dumps(CHALLENGE))
    challenge["output"]["file_name"] = names
    challenge["globals"]["simulator-arguments"]["start-time"] = 0
    Path("mdc.yaml").write_text(yaml.safe_dump(challenge))
    with pytest.raises(ValueError, match=r"'pair-(noise|burst)' would write two files of one name"):
        load_streams(Path("mdc.yaml"))
    del challenge["networks"]["pair"]
    if isinstance(names, list):
        challenge["output"]["file_name"] = names[:1]
    Path("mdc.yaml").write_text(yaml.safe_dump(challenge))
    assert list(load_streams(Path("mdc.yaml"))) == ["single-noise", "single-burst"]


@pytest.mark.parametrize(
    "names",
    [
        ["a/E-{{ duration }}.gwf", "b/E-9.gwf"],
        ["a/E-{{ start_time }}.gwf", "b/E-{{ duration }}.gwf"],
        ["a/E-{{ start_time }}.gwf", "b/E-1000000001.gwf"],
        ["a/E-{{ counter }}.gwf", "b/E-3.gwf"],
        ["a/E-{{ end_time }}.gwf", "b/E-1000000000.gwf"],
        ["a/E-{{ sampling_frequency }}.gwf", "b/E-255.gwf"],
    ],
)
def test_names_that_no_segment_makes_equal_are_accepted(tmp_path, names):
    challenge = json.loads(json.dumps(CHALLENGE))
    challenge["output"]["file_name"] = names
    (tmp_path / "mdc.yaml").write_text(yaml.safe_dump(challenge))
    assert "pair-burst" in load_streams(tmp_path / "mdc.yaml")


def test_a_number_written_as_text_is_compared_as_the_run_writes_it(tmp_path):
    challenge = json.loads(json.dumps(CHALLENGE))
    challenge["globals"]["simulator-arguments"] |= {"sampling-frequency": "256", "duration": "8.0"}
    path = tmp_path / "mdc.yaml"
    for other, refused in (("255-8", False), ("256-8.0", False), ("256-8", True)):
        challenge["output"]["file_name"] = [
            "a/E-{{ sampling_frequency }}-{{ duration }}.gwf",
            f"b/E-{other}.gwf",
        ]
        path.write_text(yaml.safe_dump(challenge))
        with pytest.raises(ValueError, match="two files of one name") if refused else nullcontext():
            load_streams(path)


@pytest.mark.parametrize("gap", [0, 0.1])
def test_names_are_compared_with_the_values_a_run_has(tmp_path, gap):
    challenge = json.loads(json.dumps(CHALLENGE))
    challenge["globals"]["simulator-arguments"] |= {"segment-gap": gap, "total-duration": 24 + 2 * gap}
    (tmp_path / "mdc.yaml").write_text(yaml.safe_dump(challenge))
    config = load_streams(tmp_path / "mdc.yaml")["single-noise"]
    run = AdapterOrchestrator.from_config(config.orchestration, config.globals.simulator_arguments)
    compared = list(streams_module._values_by_segment(config))
    assert len(compared) == run.max_samples == 3
    for values in compared:
        assert values == {name: expand_template_variables(f"{{{{ {name} }}}}", run) for name in values}
        run.update_state()


def test_segments_of_a_fraction_of_a_second_start_where_the_run_puts_them(tmp_path, monkeypatch):
    """Added up, 0.2 s after 0.2 s; multiples of it differ in the last bits and would find frames missing."""
    monkeypatch.chdir(tmp_path)
    challenge = json.loads(json.dumps(CHALLENGE))
    del challenge["networks"]["pair"]
    del challenge["networks"]["single"]["noise"]  # which takes whole seconds only
    challenge["output"]["file_name"] = challenge["output"]["file_name"].replace(".gwf", ".hdf5")
    challenge["globals"]["simulator-arguments"] |= {
        "sampling-frequency": 250,
        "duration": 0.2,
        "total-duration": 2.0,
    }
    Path("mdc.yaml").write_text(yaml.safe_dump(challenge))
    _simulate_impl("mdc.yaml")
    records = sorted(Path("metadata/single/burst").glob("*.metadata.json"))
    written = sorted(json.loads(record.read_text())["outputs"][0]["t0"] for record in records)
    config = load_streams(Path("mdc.yaml"))["single-burst"]
    assert segment_starts(config) == written
    assert written != [_START + index * 0.2 for index in range(10)]
    merge_command(config=Path("mdc.yaml"))
    assert len(list(Path("output/single/strain").glob("*.hdf5"))) == len(written)


def test_another_seed_in_the_configuration_is_refused(run):
    """Of a stream run whole, and of one run in parts."""
    raw = yaml.safe_load(run.read_text())
    run.write_text(yaml.safe_dump({**raw, "seed": 8}))
    with pytest.raises(ValueError, match="'single-noise' was run from another configuration"):
        merge_command(config=run, network=["single"])
    raw["sources"]["burst"]["seed"] = 8
    run.write_text(yaml.safe_dump(raw))
    with pytest.raises(ValueError, match="'pair-burst' was run from another configuration"):
        merge_command(config=run, network=["pair"])


def test_settings_that_do_not_change_the_data_can_change(run):
    """Names of the merged files, the batch system, and a default that an older version did not record."""
    raw = yaml.safe_load(run.read_text())
    run.write_text(
        yaml.safe_dump({**raw, "merge": {"channel": "{{ detectors }}:DATA"}, "batch": {"scheduler": "slurm"}})
    )
    _change_record("single/noise/*.metadata.json", "config", "orchestration", "include-injection-parameters")
    merge_command(config=run, network=["single"])
    assert len(list(Path("output/single/strain").glob("*.gwf"))) == _SEGMENTS


def test_a_missing_state_vector_is_refused(run):
    (record, *_) = sorted(Path("metadata/pair/noise").glob("*.metadata.json"))
    document = json.loads(record.read_text())
    document["outputs"] = [entry for entry in document["outputs"] if entry["channels"] != ["H1:STATE_VECTOR"]]
    record.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=rf"'pair-noise'.* 1 state vector\(s\) are missing, such as H1 from {_START}"):
        merge_command(config=run, network=["pair"])
    assert not Path("output/pair/strain").exists()


def test_a_share_refuses_a_name_that_another_share_s_frames_would_take(run):
    raw = yaml.safe_load(run.read_text())
    run.write_text(yaml.safe_dump({**raw, "merge": {"file_name": "{{ detectors }}.gwf"}}))
    with pytest.raises(ValueError, match="would share a name"):
        merge_command(config=run, network=["single"], part=f"1/{_SEGMENTS}")


def test_merged_files_are_replaced_only_when_asked(run):
    merge_command(config=run, network=["single"])
    with pytest.raises(FileExistsError, match="--overwrite"):
        merge_command(config=run, network=["single"])
    merge_command(config=run, network=["single"], overwrite=True)


def test_the_name_and_channel_can_be_given(run):
    raw = yaml.safe_load(run.read_text())
    raw["merge"] = {"file_name": "{{ detectors }}-DATA-{{ start_time }}.hdf5", "channel": "{{ detectors }}:STRAIN"}
    run.write_text(yaml.safe_dump(raw))
    merge_command(config=run, network=["single"])
    files = sorted(Path("output/single/strain").glob("*.hdf5"))
    assert [file.name for file in files] == [f"V1-DATA-{_START + i * _DURATION}.hdf5" for i in range(_SEGMENTS)]
    assert np.isfinite(_read(files[0], "V1:STRAIN")).all()


@pytest.mark.parametrize(
    ("file_name", "expected"),
    [
        (
            "E-{{ detectors }}_STRAIN_{{ component }}-{{ start_time }}.gwf",
            "E-{{ detectors }}_STRAIN-{{ start_time }}.gwf",
        ),
        ("{{ component }}-{{ detectors }}-{{ start_time }}.gwf", "{{ detectors }}-{{ start_time }}.gwf"),
        ("{{ component }}{{ start_time }}.gwf", "{{ start_time }}.gwf"),
        ("{{ detectors }}-{{ start_time }}.gwf", "{{ detectors }}-{{ start_time }}.gwf"),
    ],
)
def test_the_component_is_left_out_of_the_name(file_name, expected):
    raw = copy.deepcopy(CHALLENGE)
    raw["output"]["file_name"] = file_name
    assert network_strain(raw)["pair"].file_name == expected


@pytest.mark.parametrize(
    ("channel", "expected"),
    [
        ("{{ detectors }}:{{ component }}:STRAIN", "{{ detectors }}:STRAIN"),
        ("{{ detectors }}:{{ component }}_STRAIN", "{{ detectors }}:STRAIN"),
        ("{{ detectors }}:STRAIN_{{ component }}", "{{ detectors }}:STRAIN"),
    ],
)
def test_the_component_is_left_out_of_the_channel(channel, expected):
    raw = copy.deepcopy(CHALLENGE)
    raw["output"]["arguments"]["channel"] = channel
    assert network_strain(raw)["pair"].channel == expected


@pytest.mark.parametrize("file_name", ["{{ component }}.gwf", "{{ component }}"])
def test_a_name_that_is_only_the_component_needs_one_of_its_own(file_name):
    raw = copy.deepcopy(CHALLENGE)
    raw["output"]["file_name"] = file_name
    with pytest.raises(ValueError, match=r"cannot be named .*Give 'file_name' under 'merge'"):
        network_strain(raw)
    network_strain({**raw, "merge": {"file_name": "{{ detectors }}-{{ start_time }}.gwf"}})


@pytest.mark.parametrize("channel", ["{{ detectors }}:{{ component }}", "{{ component }}"])
def test_a_channel_that_is_only_the_component_needs_one_of_its_own(channel):
    raw = copy.deepcopy(CHALLENGE)
    raw["output"]["arguments"]["channel"] = channel
    with pytest.raises(ValueError, match=r"cannot have the channel .*Give 'channel' under 'merge'"):
        network_strain(raw)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"merge": {"file_name": "../{{ start_time }}.gwf"}}, "cannot be named"),
        ({"merge": {"file_name": "/data/{{ start_time }}.gwf"}}, "cannot be named"),
        ({"merge": {"file_name": ".gwf"}}, "cannot be named"),
        ({"merge": {"file_name": "{{ start_time }}.txt"}}, "cannot be named"),
        ({"merge": {"channel": "{{ detectors }}:"}}, "cannot have the channel"),
        ({"merge": {"name": "x"}}, "'merge' has unrecognised"),
        ({"merge": {"file_name": "{{ counter }}.gwf"}}, "file_name of the merged strain.*uses counter"),
    ],
)
def test_a_malformed_merge_section_is_refused(tmp_path, change, message):
    path = tmp_path / "mdc.yaml"
    path.write_text(yaml.safe_dump({**CHALLENGE, **change}))
    with pytest.raises(ValueError, match=message):
        load_network_strain(path)


def test_options_that_do_not_go_together_are_refused(run):
    with pytest.raises(ValueError, match="--config finds the files"):
        merge_command(config=run, parts=Path("metadata/pair/burst"))
    with pytest.raises(ValueError, match="go with --config"):
        merge_command(part="1/2")
    with pytest.raises(ValueError, match="No network named 'triple'"):
        merge_command(config=run, network=["triple"])
    run.write_text(yaml.safe_dump({"globals": {}, "streams": {}}))
    with pytest.raises(ValueError, match="streams"):
        merge_command(config=run)
