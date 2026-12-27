"""Windowed generation against whole generation, with gwmock-signal's LAL backend.

``tests/cli/test_windowed_events.py`` stands a stub in for the backend, whose window and whole paths evaluate
one analytic function, so it checks which samples the per-event loop asks for and where it puts them, never
the waveform. Here the real backend generates one binary both ways. The event is short enough to generate
whole; ``needs_window`` is forced on for the windowed runs, so the backend's own window path is compared with
its whole path on the same lattice.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from gwmock.cli.utils.config import Config

_START = 1577491296.0
_SAMPLING_FREQUENCY = 2048.0
_TOTAL_DURATION = 32.0
#: Bounds on the largest difference over the samples above 1e-3 of the whole strain's peak, as a fraction of
#: that peak: windowed against whole generation, and two windowed segmentations against each other.
_WHOLE_TOLERANCE = 2e-5
_SEGMENTATION_TOLERANCE = 4e-6
#: A 15 + 12 Msun binary from 10 Hz, merging 25 s into the run: its waveform starts before the run and is loud
#: in every segment of both segmentations, so each windowed run generates it in several windows, one through
#: the merger.
_EVENT = {
    "detector_frame_mass_1": 15.0,
    "detector_frame_mass_2": 12.0,
    "coa_time": _START + 25.0,
    "distance": 400.0,
    "declination": 0.3,
    "right_ascension": 1.1,
    "polarization_angle": 0.2,
    "inclination": 0.5,
}


def _orchestrator(
    working_directory: Path,
    segment_duration: float,
    *,
    windowed: bool,
    minimum_frequency: float = 10,
    total_duration: float = _TOTAL_DURATION,
):
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator

    working_directory.mkdir(parents=True)
    population = working_directory / "population.csv"
    population.write_text(",".join(_EVENT) + "\n" + ",".join(str(value) for value in _EVENT.values()) + "\n")
    config = Config.model_validate(
        {
            "globals": {
                "simulator-arguments": {
                    "sampling-frequency": _SAMPLING_FREQUENCY,
                    "duration": segment_duration,
                    "total-duration": total_duration,
                    "start-time": _START,
                    "seed": 20261219,
                },
                "working-directory": str(working_directory),
                "output-directory": "output",
                "metadata-directory": "metadata",
            },
            "orchestration": {
                "population": {
                    "backend": "FilePopulationLoader",
                    "source-type": "bbh",
                    "n-samples": 1,
                    "arguments": {"path": str(population)},
                },
                "signal": {
                    "source-type": "bbh",
                    "waveform-model": "IMRPhenomXPHM",
                    "minimum-frequency": minimum_frequency,
                    # A window is the model the whole buffer is only with multibanding off; the whole run uses
                    # the same arguments, so both generate one model.
                    "waveform-options": {"PhenomXPHMThresholdMband": 0, "PhenomXHMThresholdMband": 0},
                    "detectors": ["ET-Triangle-Sardinia"],
                    "output": {
                        "output_directory": "signal",
                        "file_name": "sig-{{ detectors }}.gwf",
                        "arguments": {"channel": "{{ detectors }}:STRAIN"},
                    },
                },
            },
        }
    )
    orchestrator = AdapterOrchestrator.from_config(
        config.orchestration, global_simulator_arguments=dict(config.globals.simulator_arguments)
    )
    adapter = orchestrator.signal_adapter
    if windowed:
        adapter.needs_window = lambda *_, **__: True
    else:
        assert not adapter.needs_window(
            _EVENT,
            sampling_frequency=_SAMPLING_FREQUENCY,
            minimum_frequency=minimum_frequency,
            waveform_options=orchestrator.waveform_options,
        ), "the event must be short enough to generate whole"
    return orchestrator


def _strain(working_directory: Path, segment_duration: float, *, windowed: bool) -> np.ndarray:
    orchestrator = _orchestrator(working_directory, segment_duration, windowed=windowed)
    segments = []
    for _ in range(round(_TOTAL_DURATION / segment_duration)):
        segment = orchestrator.simulate()
        segments.append(np.asarray([channel.value for channel in segment.signal_segment]))
        orchestrator.update_state()
    return np.concatenate(segments, axis=1)


@pytest.mark.requires_lalsuite
def test_windowed_generation_matches_whole_generation_with_the_lal_backend(tmp_path):
    whole = _strain(tmp_path / "whole", 16.0, windowed=False)
    windowed = _strain(tmp_path / "windowed-16", 16.0, windowed=True)
    windowed_8 = _strain(tmp_path / "windowed-8", 8.0, windowed=True)
    peak = np.max(np.abs(whole))
    loud = np.abs(whole) > 1e-3 * peak

    def error(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.max(np.abs(a - b)[loud]) / peak)

    # Measured 5.7e-6 of peak for both segmentations, the largest just past the 16 s boundary. Part of it is
    # the backend's own window error on the polarizations (gwmock-signal bounds that at 1e-6 of their peak
    # for its test binary), scaled by the antenna pattern; the rest is the window's projection against the
    # whole buffer's.
    assert error(windowed, whole) < _WHOLE_TOLERANCE
    assert error(windowed_8, whole) < _WHOLE_TOLERANCE
    # Measured 1.3e-6: two segmentations share the window projection and differ only in where the windows
    # fall, so they agree more closely with each other than either does with whole generation.
    assert error(windowed_8, windowed) < _SEGMENTATION_TOLERANCE


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize(("segment_duration", "expected"), [(2048.0, True), (16.0, False)])
def test_a_signal_of_two_hours_is_windowed_only_for_long_segments(tmp_path, segment_duration, expected):
    # From 2.5 Hz the event's buffer is 8192 s, which the backend can also generate whole: ``windowed=False``
    # checks that it does not ask for windows when it is not told the segment duration.
    orchestrator = _orchestrator(
        tmp_path / "run",
        segment_duration,
        windowed=False,
        minimum_frequency=2.5,
        total_duration=segment_duration,
    )
    assert orchestrator._needs_window(0, _EVENT) is expected
