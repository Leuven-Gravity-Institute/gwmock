"""The multi-stream MDC example declares what its README says it does."""

from __future__ import annotations

import pytest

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
