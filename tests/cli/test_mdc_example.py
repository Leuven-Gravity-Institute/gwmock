"""The multi-stream MDC example declares what its README says it does."""

from __future__ import annotations

import re

import pytest
from typer.testing import CliRunner

from gwmock.cli.main import app
from gwmock.cli.utils.config import get_examples_dir
from gwmock.cli.utils.streams import load_streams

_EXAMPLE = get_examples_dir() / "mdc" / "et_triangle_and_2l" / "config.yaml"
_DESIGNS = {
    "triangle": ("ET-Triangle-EMR", "ET2026a_10km_psd"),
    "2l": ("ET-2L-Misaligned", "ET2026a_15km_psd"),
}
_SIGNALS = ("bns", "bbh", "nsbh", "burst")


@pytest.fixture(scope="module")
def streams():
    return load_streams(_EXAMPLE)


def test_both_designs_have_the_six_streams(streams):
    assert list(streams) == [
        f"{design}-{stream}" for design in _DESIGNS for stream in ("noise", "glitch", "bns", "bbh", "nsbh", "burst")
    ]


@pytest.mark.parametrize("design", _DESIGNS)
def test_every_stream_of_a_design_uses_its_detectors_and_noise_curve(streams, design):
    detectors, psd = _DESIGNS[design]
    noise = streams[f"{design}-noise"].orchestration.noise.arguments
    glitch = streams[f"{design}-glitch"].orchestration.noise.arguments
    assert noise["detectors"] == glitch["detectors"] == [detectors]
    assert noise["psd_file"] == glitch["glitches"][0]["psd_file"] == psd
    assert noise["fill_below_cutoff"] is True
    for signal in _SIGNALS:
        assert streams[f"{design}-{signal}"].orchestration.signal.detectors == [detectors]


@pytest.mark.parametrize("signal", _SIGNALS)
def test_both_designs_see_the_same_sources(streams, signal):
    triangle, two_l = (streams[f"{design}-{signal}"].orchestration.population for design in _DESIGNS)
    assert triangle == two_l


def test_the_populations_cover_the_span(streams):
    for name, config in streams.items():
        population = config.orchestration.population
        if population is None:
            continue
        span = config.globals.simulator_arguments
        assert population.arguments["start_time"] == span["start-time"], name
        assert population.arguments["end_time"] == span["start-time"] + span["total-duration"], name


def test_each_source_has_a_seed_and_catalogues_of_its_own(streams):
    draws = [streams[f"triangle-{signal}"].orchestration.population.arguments for signal in ("bns", "bbh", "nsbh")]
    assert len({draw["seed"] for draw in draws}) == len(draws)
    files = [entry["file"] for draw in draws for entry in draw["catalogues"]]
    assert len(files) == len(set(files)) == 5


def test_the_black_holes_are_pop_i_ii_pop_iii_and_primordial(streams):
    for design in ("triangle", "2l"):
        entries = streams[f"{design}-bbh"].orchestration.population.arguments["catalogues"]
        assert [(entry["doi"], entry["file"]) for entry in entries] == [
            ("10.5281/zenodo.21682194", "injections/BBHs.h5"),
            ("10.5281/zenodo.21682194", "injections/BBHs_from_POP3.hdf5"),
            ("10.5281/zenodo.25008073", "PBHs_rate_x0.43.h5"),
        ]


def _with(text: str, scheduler: str) -> str:
    """The file as its user sets it up: a master seed of their own, and the lines of their scheduler."""
    text = text.replace("seed: 20250101\n", f"seed: {0x9F3C5A7721E84B06D5A2C49E1B7F6038}\n")
    if scheduler == "slurm":
        text = re.sub(r"^( *)(\S.*# HTCondor)$", r"\1# \2", text, flags=re.M)
        text = re.sub(r"^( *)# (.*) # Slurm$", r"\1\2", text, flags=re.M)
    return text


def _submit_files(tmp_path, monkeypatch, scheduler: str) -> dict[str, str]:
    monkeypatch.chdir(tmp_path)
    (tmp_path / "mdc.yaml").write_text(_with(_EXAMPLE.read_text(encoding="utf-8"), scheduler), encoding="utf-8")
    result = CliRunner().invoke(app, ["run", "mdc.yaml", "--dry-run"])
    assert result.exit_code == 0, result.output
    suffix = "sub" if scheduler == "htcondor" else "submit"
    return {file.stem: file.read_text() for file in (tmp_path / "pipeline/dry-run").glob(f"*.{suffix}")}


def test_only_the_seed_is_missing_for_a_sealed_run_on_htcondor(tmp_path, monkeypatch):
    files = _submit_files(tmp_path, monkeypatch, "htcondor")
    memory = {name: re.findall(r"^request_memory = (\S+)$", text, re.M) for name, text in files.items()}
    assert len(files) == 1 + 12 + 2 + 1
    for name, found in memory.items():
        source = name.rpartition("-")[2]
        assert found == [{"bns": "12GB", "bbh": "12GB", "nsbh": "16GB"}.get(source, "8GB")], name
    graph = (tmp_path / "pipeline/dry-run/pipeline.dag").read_text()
    assert len(re.findall("^JOB ", graph, re.M)) == 1 + 2 * (200 + 200 + 100 + 3) + 2 * 50 + 1
    assert re.findall(r"^MAXJOBS \S+ (\d+)$", graph, re.M) == ["50"] * 6


def test_the_lines_marked_slurm_are_a_whole_configuration(tmp_path, monkeypatch):
    files = _submit_files(tmp_path, monkeypatch, "slurm")
    assert len(files) == 1 + 12 + 2 + 1
    for name, text in files.items():
        assert "request_" not in text, name
        assert "#SBATCH --time=72:00:00\n" in text, name
    assert "#SBATCH --mem=12GB\n" in files["generate-2l-bns"]
    assert "#SBATCH --array=1-200%50\n" in files["generate-2l-bns"]


def test_the_public_seed_of_the_example_is_refused(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["run", str(_EXAMPLE), "--dry-run"])
    assert result.exit_code == 1
    assert "seed" in result.output
