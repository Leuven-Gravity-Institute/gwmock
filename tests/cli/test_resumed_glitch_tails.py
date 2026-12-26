"""A resumed run keeps the glitch tails an uninterrupted run carries into its first resumed segment.

A resumed run reopens the noise stream and replays the chunks before the resume point without naming
their epochs, so the glitch injector's clock runs from its constructor epoch through the replay. The
first resumed segment then names its GPS epoch, and an injector merely assigned that epoch reads the
jump as a gap and drops the tails of waveforms still running there. The uninterrupted run named
every epoch contiguously and kept them, so the two runs' first resumed frames differed by exactly the
carried tail -- in ungapped runs as well as gapped ones.
"""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import DEFAULT, Mock

import numpy as np
import pytest
import typer
import yaml

try:
    from gwpy.timeseries import TimeSeries as GWpyTimeSeries
except ModuleNotFoundError as exc:  # Python 3.15: GWpy does not install yet; its tests are skipped
    if exc.name != "gwpy":
        raise
    GWpyTimeSeries = None

from gwmock.cli.simulate import _simulate_impl

pytestmark = pytest.mark.slow

_START = 1000000000.0
_DURATION = 8.0
_N_SEGMENTS = 4
_SAMPLING_FREQUENCY = 128.0
_RESUME_AT = 2

#: Long scattered-light arches at a rate that leaves one running across nearly every boundary.
_GLITCHES = [
    {
        "kind": "scattered_light",
        "rate": 3.0,
        "amplitude_distribution": {"distribution": "lognormal", "mean": 1e-21, "std": 0.0},
        "duration": 2.0,
        "peak_frequency": 10.0,
    }
]


def _write_config(path: Path, working_directory: Path, gap: float) -> None:
    span = _N_SEGMENTS * _DURATION + (_N_SEGMENTS - 1) * gap
    config = {
        "globals": {
            "working-directory": str(working_directory),
            "output-directory": "output",
            "metadata-directory": "metadata",
            "simulator-arguments": {
                "sampling-frequency": _SAMPLING_FREQUENCY,
                "duration": _DURATION,
                "segment-gap": gap,
                "total-duration": span,
                "start-time": _START,
                "seed": 20261220,
            },
        },
        "orchestration": {
            "noise": {
                # A PSD-backed simulator: the white-noise backend reseeds from entropy after its first
                # chunk, which would make the comparison below assert nothing.
                "arguments": {"detectors": ["H1"], "psd_file": "ET_10_full_cryo_psd", "glitches": _GLITCHES},
                "output": {
                    "output_directory": "noise",
                    "file_name": "E-{{ detectors }}_NOISE-{{ start_time }}-{{ duration }}.gwf",
                    "arguments": {"channel": "{{ detectors }}:STRAIN_NOISE"},
                },
            },
        },
    }
    path.write_text(yaml.safe_dump(config, sort_keys=False))


def _run(work: Path, gap: float) -> Path:
    work.mkdir(parents=True, exist_ok=True)
    config_path = work / "run.yaml"
    _write_config(config_path, work, gap)
    _simulate_impl(str(config_path), overwrite=True, metadata=True)
    return work


def _frames(work: Path) -> dict[float, np.ndarray]:
    samples = {}
    for path in sorted((work / "output" / "noise").glob("E-H1_NOISE-*.gwf")):
        series = GWpyTimeSeries.read(str(path), channel="H1:STRAIN_NOISE")
        samples[float(series.t0.value)] = np.asarray(series.value, dtype=float)
    return samples


def _glitch_rows(work: Path) -> dict[str, list[dict]]:
    rows = {}
    for path in sorted((work / "metadata").glob("*.metadata.json")):
        record = json.loads(path.read_text())
        rows[path.name] = record.get("noise", {}).get("glitch_injections", [])
    return rows


def _fresh(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


@pytest.mark.requires_gwpy
@pytest.mark.parametrize("gap", [0.0, 1.0], ids=["ungapped", "gapped"])
def test_a_resumed_run_equals_an_uninterrupted_one_glitch_tails_included(tmp_path, monkeypatch, gap):
    from gwmock.cli import simulate_utils

    monkeypatch.chdir(_fresh(tmp_path / "cwd-a"))
    reference_work = _run(tmp_path / "uninterrupted", gap)
    reference = _frames(reference_work)
    reference_rows = _glitch_rows(reference_work)
    assert len(reference) == _N_SEGMENTS

    # Vacuity guard: a glitch the uninterrupted run started before the resume point must still be
    # running into the first resumed segment, or there is no tail for the resume to drop.
    resume_epoch = _START + _RESUME_AT * (_DURATION + gap)
    before = [row for name, rows in reference_rows.items() for row in rows]
    assert any(
        row["gps_start_time"] < resume_epoch < row["gps_start_time"] + row["n_samples"] / _SAMPLING_FREQUENCY
        and row["gps_start_time"] >= resume_epoch - _DURATION - gap
        for row in before
    ), "test is vacuous: no glitch runs into the first resumed segment"

    interrupted = tmp_path / "interrupted"
    checkpoint_cwd = _fresh(tmp_path / "cwd-b")
    monkeypatch.chdir(checkpoint_cwd)
    real_process_batch = simulate_utils.process_batch

    def fail_from_the_resume_point(*, batch, **_):
        if batch.batch_index >= _RESUME_AT:
            raise RuntimeError("interrupted")
        return DEFAULT  # go on to the real function, with whatever arguments it was given

    monkeypatch.setattr(
        simulate_utils, "process_batch", Mock(wraps=real_process_batch, side_effect=fail_from_the_resume_point)
    )
    with pytest.raises(typer.Exit):
        _run(interrupted, gap)
    checkpoint = json.loads((checkpoint_cwd / ".gwmock_checkpoints" / "simulation.checkpoint.json").read_text())
    assert sorted(checkpoint["completed_batch_indices"]) == list(range(_RESUME_AT))

    monkeypatch.setattr(simulate_utils, "process_batch", real_process_batch)
    resumed_work = _run(interrupted, gap)
    resumed = _frames(resumed_work)

    assert sorted(resumed) == sorted(reference)
    for epoch in sorted(reference):
        np.testing.assert_array_equal(resumed[epoch], reference[epoch], err_msg=f"frame at {epoch} differs")
    assert _glitch_rows(resumed_work) == reference_rows
