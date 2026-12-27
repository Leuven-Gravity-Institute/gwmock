"""Long events are generated one segment at a time.

A light binary from a low cutoff lasts days, longer than the signal backend projects in one piece, and an event
of hours costs less in windows. The signal adapter says when an event is generated in windows
(``needs_window``), and the per-event loop then generates each segment's window of the event instead of the
whole waveform and its tail. These tests stand a stub adapter in for the backend: its strain is an analytic
function of GPS time over each event's span, so the segments the run builds can be compared with the
function sample by sample. ``test_windowed_events_real_backend.py`` compares the real backend's windows with
its whole generation.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import yaml
from gwmock_data.multichannel_series import ON_GRID_EPOCH_METADATA_KEY, ON_GRID_METADATA_KEY

from gwmock.cli.utils.config import Config, PopulationPart
from gwmock.data.time_series.time_series import TimeSeries
from gwmock.utils.errors import DeterministicRefusalError

_START = 1577491296.0
_SAMPLING_FREQUENCY = 64.0
_SEGMENT_DURATION = 16.0
_N_SEGMENTS = 4
_POPULATION_CSV = Path(__file__).resolve().parents[2] / "examples" / "signal" / "bbh_population.csv"

#: Coalescing in segment 3, its waveform starting before the run: generated in windows.
_LONG = {"coa_time": _START + 40.0, "lead": 100.0, "tail": 2.0, "frequency": 0.73, "windowed": True}
#: Inside segment 1: generated whole.
_SHORT = {"coa_time": _START + 20.0, "lead": 3.0, "tail": 1.0, "frequency": 2.1, "windowed": False}


def _strain(event: Mapping[str, Any], times: np.ndarray) -> np.ndarray:
    inside = (times >= event["coa_time"] - event["lead"]) & (times <= event["coa_time"] + event["tail"])
    return np.where(inside, np.sin(2 * np.pi * event["frequency"] * (times - _START)), 0.0)


class _AnalyticAdapter:
    """A signal adapter whose strain is :func:`_strain`, generated whole or over a window."""

    detector_names = ("E1",)

    def __init__(self, refuse: bool = False, extra_sample: bool = False, error: type[Exception] = ValueError) -> None:
        self.windows: list[tuple[float, float, float]] = []
        self.whole: list[float] = []
        self.told: list[float | None] = []
        self._refuse = refuse
        self._error = error
        self._extra_sample = extra_sample

    def pre_coalescence_duration(self, parameters: Mapping[str, Any], **_: Any) -> float:
        return parameters["lead"]

    def post_coalescence_duration(self, parameters: Mapping[str, Any], **_: Any) -> float:
        return parameters["tail"]

    def needs_window(self, parameters: Mapping[str, Any], *, window_duration: float | None = None, **_: Any) -> bool:
        self.told.append(window_duration)
        if self._refuse and parameters["windowed"]:
            raise self._error("cannot be generated in time windows")
        return bool(parameters["windowed"])

    def simulate(self, parameters, *, sampling_frequency, output_grid, window=None, **_: Any) -> TimeSeries:
        if window is None:
            self.whole.append(parameters["coa_time"])
            start = (
                output_grid.epoch
                + np.floor((parameters["coa_time"] - parameters["lead"] - output_grid.epoch) * sampling_frequency)
                / sampling_frequency
            )
            n = int(np.ceil((parameters["lead"] + parameters["tail"]) * sampling_frequency)) + 2
        else:
            self.windows.append((parameters["coa_time"], *window))
            # One sample too many when asked, as the real producer returns for an end it rounds up.
            start, n = window[0], round((window[1] - window[0]) * sampling_frequency) + int(self._extra_sample)
        times = start + np.arange(n) / sampling_frequency
        chunk = TimeSeries(
            data=_strain(parameters, times)[np.newaxis, :], start_time=start, sampling_frequency=sampling_frequency
        )
        chunk.metadata[ON_GRID_METADATA_KEY] = True
        chunk.metadata[ON_GRID_EPOCH_METADATA_KEY] = float(output_grid.epoch)
        return chunk


def _orchestrator(
    working_directory: Path,
    adapter: _AnalyticAdapter,
    events: list[dict[str, Any]],
    segment_duration: float = _SEGMENT_DURATION,
):
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator

    working_directory.mkdir(parents=True, exist_ok=True)
    config = Config.model_validate(
        {
            "globals": {
                "simulator-arguments": {
                    "sampling-frequency": _SAMPLING_FREQUENCY,
                    "duration": segment_duration,
                    "total-duration": _N_SEGMENTS * segment_duration,
                    "start-time": _START,
                    "seed": 20261212,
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
                    "arguments": {"path": str(_POPULATION_CSV)},
                },
                "signal": {
                    "source-type": "bbh",
                    "waveform-model": "IMRPhenomD",
                    "minimum-frequency": 30,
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
    orchestrator.signal_adapter = adapter
    orchestrator.detectors = ["E1"]
    orchestrator.num_of_channels = 1
    orchestrator._population_events = tuple(events)
    orchestrator._placement_order_cache = None
    return orchestrator


def _run(orchestrator, n_segments: int = _N_SEGMENTS) -> list[tuple[np.ndarray, list[int]]]:
    segments = []
    for _ in range(n_segments):
        segment = orchestrator.simulate()
        ids = sorted({int(record["event_id"]) for record in orchestrator._segment_injections()})
        segments.append((np.asarray(segment.signal_segment[0].value), ids))
        orchestrator.update_state()
    return segments


@pytest.mark.requires_lalsuite
def test_a_long_event_is_generated_segment_by_segment_and_a_short_one_whole(tmp_path):
    adapter = _AnalyticAdapter()
    events = [_SHORT, _LONG]
    segments = _run(_orchestrator(tmp_path, adapter, events))
    times = _START + np.arange(round(_N_SEGMENTS * _SEGMENT_DURATION * _SAMPLING_FREQUENCY)) / _SAMPLING_FREQUENCY
    expected = _strain(_SHORT, times) + _strain(_LONG, times)
    np.testing.assert_allclose(np.concatenate([data for data, _ in segments]), expected, rtol=0.0, atol=1e-12)
    # One window per segment the long event reaches (it ends at 42 s, in segment 2), each the whole segment.
    assert adapter.windows == [
        (_LONG["coa_time"], _START + k * _SEGMENT_DURATION, _START + (k + 1) * _SEGMENT_DURATION) for k in range(3)
    ]
    assert adapter.whole == [_SHORT["coa_time"]]
    # Provenance: each frame names the events in it; the long event is position 1, the short one 0.
    assert [ids for _, ids in segments] == [[1], [0, 1], [1], []]


@pytest.mark.requires_lalsuite
def test_a_long_event_continues_after_a_resume(tmp_path):
    adapter = _AnalyticAdapter()
    first = _orchestrator(tmp_path / "a", adapter, [_LONG])
    _run(first, 1)
    assert first.windowed_event_ids == [0]
    resumed = _orchestrator(tmp_path / "b", adapter, [_LONG])
    resumed.state = yaml.safe_load(yaml.safe_dump(first.state))  # as a checkpoint carries it
    data, ids = _run(resumed, 1)[0]
    times = _START + _SEGMENT_DURATION + np.arange(round(_SEGMENT_DURATION * _SAMPLING_FREQUENCY)) / _SAMPLING_FREQUENCY
    np.testing.assert_allclose(data, _strain(_LONG, times), rtol=0.0, atol=1e-12)
    assert ids == [0]


@pytest.mark.requires_lalsuite
def test_an_event_the_adapter_cannot_window_fails_the_batch(tmp_path):
    orchestrator = _orchestrator(tmp_path, _AnalyticAdapter(refuse=True), [_LONG])
    with pytest.raises(DeterministicRefusalError, match="cannot be generated in time windows"):
        orchestrator.simulate()


def _without_earth_rotation(orchestrator):
    from gwmock_signal.projection.effects import ProjectionEffects

    orchestrator.effects = ProjectionEffects(earth_rotation=False)
    return orchestrator


@pytest.mark.requires_lalsuite
def test_the_adapter_is_told_the_segment_duration_only_with_earth_rotation(tmp_path):
    adapter = _AnalyticAdapter()
    _run(_orchestrator(tmp_path / "on", adapter, [_LONG]), 1)
    assert set(adapter.told) == {_SEGMENT_DURATION}
    adapter = _AnalyticAdapter()
    _run(_without_earth_rotation(_orchestrator(tmp_path / "off", adapter, [_LONG])), 1)
    assert set(adapter.told) == {None}


@pytest.mark.requires_lalsuite
def test_without_earth_rotation_a_long_event_is_generated_whole_and_reported(tmp_path, caplog):
    adapter = _AnalyticAdapter()
    orchestrator = _without_earth_rotation(_orchestrator(tmp_path, adapter, [_SHORT, _LONG]))
    with caplog.at_level(logging.WARNING, logger="gwmock"):
        segments = _run(orchestrator)
    times = _START + np.arange(round(_N_SEGMENTS * _SEGMENT_DURATION * _SAMPLING_FREQUENCY)) / _SAMPLING_FREQUENCY
    np.testing.assert_allclose(
        np.concatenate([data for data, _ in segments]),
        _strain(_SHORT, times) + _strain(_LONG, times),
        rtol=0.0,
        atol=1e-12,
    )
    assert adapter.windows == []
    assert adapter.whole == [_LONG["coa_time"], _SHORT["coa_time"]]
    # Reported once, for the long event only (position 1), with its buffer's length: 100 s before coalescence
    # and 2 s after, 6528 samples at 64 Hz, and the setting that would window it.
    reports = [record.getMessage() for record in caplog.records if "projects in one piece" in record.getMessage()]
    assert len(reports) == 1
    assert reports[0].startswith("Event 1 ")
    assert "102 s long (6.53e+03 samples per polarization at 64 Hz)" in reports[0]
    assert "effects.earth-rotation: true" in reports[0]


@pytest.mark.requires_lalsuite
def test_without_earth_rotation_the_report_changes_nothing_in_the_output(tmp_path, caplog):
    # The same run with the report silenced writes the same strain, sample for sample.
    reported = _run(_without_earth_rotation(_orchestrator(tmp_path / "a", _AnalyticAdapter(), [_SHORT, _LONG])))
    silent = _without_earth_rotation(_orchestrator(tmp_path / "b", _AnalyticAdapter(), [_SHORT, _LONG]))
    silent._warn_whole_long_event = lambda *_: None
    for (data, ids), (other, other_ids) in zip(reported, _run(silent), strict=True):
        np.testing.assert_array_equal(data, other)
        assert ids == other_ids


@pytest.mark.requires_lalsuite
def test_without_earth_rotation_an_event_that_fits_is_not_reported(tmp_path, caplog):
    with caplog.at_level(logging.WARNING, logger="gwmock"):
        _run(_without_earth_rotation(_orchestrator(tmp_path, _AnalyticAdapter(), [_SHORT])))
    assert not [record for record in caplog.records if "projects in one piece" in record.getMessage()]


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_without_earth_rotation_an_adapter_refusing_a_window_generates_the_event_whole_and_reports_it(
    tmp_path, caplog, error
):
    # A backend says an event is too long to generate whole, of a model it cannot window, by raising. Without
    # Earth rotation no window is asked for, so the event is generated whole as before, and reported with the
    # backend's reason and its buffer's length.
    adapter = _AnalyticAdapter(refuse=True, error=error)
    with caplog.at_level(logging.WARNING, logger="gwmock"):
        segments = _run(_without_earth_rotation(_orchestrator(tmp_path, adapter, [_LONG])))
    times = _START + np.arange(round(_N_SEGMENTS * _SEGMENT_DURATION * _SAMPLING_FREQUENCY)) / _SAMPLING_FREQUENCY
    np.testing.assert_allclose(
        np.concatenate([data for data, _ in segments]), _strain(_LONG, times), rtol=0.0, atol=1e-12
    )
    assert adapter.whole == [_LONG["coa_time"]]
    reports = [record.getMessage() for record in caplog.records if "did not say whether" in record.getMessage()]
    assert len(reports) == 1
    assert reports[0].startswith("Event 0 ")
    assert f"({error.__name__}: cannot be generated in time windows)" in reports[0]
    assert "102 s long (6.53e+03 samples per polarization at 64 Hz)" in reports[0]
    assert "effects.earth-rotation: true" in reports[0]


@pytest.mark.requires_lalsuite
def test_with_earth_rotation_an_adapter_raising_another_error_still_fails_the_run(tmp_path):
    orchestrator = _orchestrator(tmp_path, _AnalyticAdapter(refuse=True, error=RuntimeError), [_LONG])
    with pytest.raises(RuntimeError, match="cannot be generated in time windows"):
        orchestrator.simulate()


@pytest.mark.requires_lalsuite
def test_without_earth_rotation_the_lal_backend_refusing_a_day_long_event_is_reported(tmp_path, caplog):
    # The user guide's light binary, 2.46 + 0.45 Msun from 2.5 Hz, lasts about 1.05e6 s. IMRPhenomXPHM with its
    # default multibanding cannot be windowed, so the LAL backend raises when asked; only the query runs here,
    # never the day-long generation.
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator

    config = Config.model_validate(
        {
            "globals": {
                "simulator-arguments": {
                    "sampling-frequency": _SAMPLING_FREQUENCY,
                    "duration": _SEGMENT_DURATION,
                    "total-duration": _N_SEGMENTS * _SEGMENT_DURATION,
                    "start-time": _START,
                    "seed": 20261219,
                },
                "working-directory": str(tmp_path),
                "output-directory": "output",
                "metadata-directory": "metadata",
            },
            "orchestration": {
                "population": {
                    "backend": "FilePopulationLoader",
                    "source-type": "bbh",
                    "n-samples": 1,
                    "arguments": {"path": str(_POPULATION_CSV)},
                },
                "signal": {
                    "source-type": "bbh",
                    "waveform-model": "IMRPhenomXPHM",
                    "minimum-frequency": 2.5,
                    "detectors": ["ET-Triangle-Sardinia"],
                    "effects": {"earth-rotation": False},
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
    event = {
        "detector_frame_mass_1": 2.46,
        "detector_frame_mass_2": 0.45,
        "coa_time": _START + 40.0,
        "distance": 400.0,
        "declination": 0.3,
        "right_ascension": 1.1,
        "polarization_angle": 0.2,
        "inclination": 0.5,
    }
    with caplog.at_level(logging.WARNING, logger="gwmock"):
        assert orchestrator._needs_window(7, event) is False
    reports = [record.getMessage() for record in caplog.records if "did not say whether" in record.getMessage()]
    assert len(reports) == 1
    assert reports[0].startswith("Event 7 ")
    assert "must be generated in time windows" in reports[0]
    assert "1.04858e+06 s long" in reports[0]
    assert "effects.earth-rotation: true" in reports[0]


@pytest.mark.requires_lalsuite
def test_a_batched_resume_refuses_events_still_generated_in_windows(tmp_path, monkeypatch):
    adapter = _AnalyticAdapter()
    first = _orchestrator(tmp_path / "a", adapter, [_LONG])
    _run(first, 1)
    assert first.windowed_event_ids == [0]
    resumed = _orchestrator(tmp_path / "b", adapter, [_LONG])
    resumed.state = yaml.safe_load(yaml.safe_dump(first.state))
    monkeypatch.setattr(resumed, "_execution_mode", lambda: "batched")
    with pytest.raises(DeterministicRefusalError, match="only the per-event execution continues"):
        resumed.simulate()


@pytest.mark.requires_lalsuite
def test_a_windowed_event_ending_in_its_first_segment_is_not_continued(tmp_path):
    # Starts before the run and ends inside the first segment: one window, and nothing left to continue.
    event = {**_LONG, "coa_time": _START + 5.0}
    adapter = _AnalyticAdapter()
    orchestrator = _orchestrator(tmp_path, adapter, [event])
    segments = _run(orchestrator, 2)
    assert adapter.windows == [(event["coa_time"], _START, _START + _SEGMENT_DURATION)]
    assert orchestrator.windowed_event_ids == []
    assert [ids for _, ids in segments] == [[0], []]


@pytest.mark.requires_lalsuite
def test_a_restored_windowed_event_that_has_already_ended_is_dropped(tmp_path):
    # A checkpoint can name an event that ends before the segment it resumes at (a run with gaps does):
    # it is generated no more and leaves the list.
    ended = {**_LONG, "coa_time": _START - 10.0}
    adapter = _AnalyticAdapter()
    orchestrator = _orchestrator(tmp_path, adapter, [ended])
    orchestrator.windowed_event_ids = [0]
    _run(orchestrator, 1)
    assert adapter.windows == []
    assert orchestrator.windowed_event_ids == []


@pytest.mark.requires_lalsuite
def test_a_window_one_sample_too_long_is_trimmed_to_its_segment(tmp_path):
    # A producer that rounds the window's end up returns one sample past the segment. Kept, it would be
    # carried into the next segment and added beside that segment's own first sample.
    adapter = _AnalyticAdapter(extra_sample=True)
    segments = _run(_orchestrator(tmp_path, adapter, [_LONG]))
    times = _START + np.arange(round(_N_SEGMENTS * _SEGMENT_DURATION * _SAMPLING_FREQUENCY)) / _SAMPLING_FREQUENCY
    np.testing.assert_allclose(
        np.concatenate([data for data, _ in segments]), _strain(_LONG, times), rtol=0.0, atol=1e-12
    )


@pytest.mark.requires_lalsuite
def test_a_window_is_trimmed_to_a_segment_that_is_not_a_whole_number_of_samples(tmp_path):
    # 16.9 s at 64 Hz is 1081.6 samples: the segment holds int() of that, 1081, while the window's rounded GPS
    # interval is 1082. Trimmed to the latter, one sample would be carried into the next segment.
    duration = 16.9
    adapter = _AnalyticAdapter()
    orchestrator = _orchestrator(tmp_path, adapter, [_LONG], segment_duration=duration)
    for _ in range(3):
        segment = orchestrator.simulate()
        data = np.asarray(segment.signal_segment[0].value)
        start = float(getattr(orchestrator.start_time, "value", orchestrator.start_time))
        times = start + np.arange(data.size) / _SAMPLING_FREQUENCY
        assert data.size == int(duration * _SAMPLING_FREQUENCY)
        np.testing.assert_allclose(data, _strain(_LONG, times), rtol=0.0, atol=1e-12)
        assert not orchestrator.cached_data_chunks
        orchestrator.update_state()


@pytest.mark.requires_lalsuite
def test_a_long_event_split_from_the_others_ends_its_part_with_its_last_window(tmp_path):
    """A part goes on for as long as an event generated in windows does, and its frames add up to the whole run."""
    events = [_SHORT, _LONG]
    whole = [data for data, _ in _run(_orchestrator(tmp_path / "whole", _AnalyticAdapter(), events))]
    total = np.zeros_like(np.stack(whole))
    written = {}
    for index in (1, 2):
        part = _orchestrator(tmp_path / str(index), _AnalyticAdapter(), events)
        part.part = PopulationPart(index=index, count=2)
        segment = part.begin_part()
        written[index] = []
        while not written[index] or not part.part_ends_with(segment - 1):
            written[index].append(segment)
            total[segment] += _run(part, 1)[0][0]
            segment += 1
    # Part 1 holds the long event, which starts first and ends in segment 2; part 2 the short one, in segment 1,
    # and as the last part it goes on to the end of the run.
    assert written == {1: [0, 1, 2], 2: [1, 2, 3]}
    np.testing.assert_allclose(total, np.stack(whole), rtol=0.0, atol=1e-12)


def _balance_population() -> list[dict[str, Any]]:
    """Twenty short signals over the run, and four of 40 to 60 s, two of them under way when it starts."""
    short = [
        {"coa_time": _START + 3.0 * k + 2.0, "lead": 1.0, "tail": 0.5, "frequency": 1.0 + 0.1 * k, "windowed": False}
        for k in range(20)
    ]
    long = [
        {"coa_time": _START + end, "lead": lead, "tail": 1.0, "frequency": 0.4 + 0.1 * k, "windowed": False}
        for k, (end, lead) in enumerate([(5.0, 50.0), (9.0, 45.0), (55.0, 40.0), (62.0, 60.0)])
    ]
    return [*short, *long]


def _parts(tmp_path: Path, adapter: type[_AnalyticAdapter], events: list[dict[str, Any]], count: int) -> list[Any]:
    parts = []
    for index in range(1, count + 1):
        part = _orchestrator(tmp_path / f"{count}-{index}", adapter(), events)
        part.part = PopulationPart(index=index, count=count)
        parts.append(part)
    return parts


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("count", [2, 3, 5, 40])
def test_parts_hold_blocks_of_equal_signal_length(tmp_path, count):
    events = _balance_population()
    plans = [part._part_plan() for part in _parts(tmp_path, _AnalyticAdapter, events, count)]

    assert sorted(event for plan in plans for event in plan.events) == list(range(len(events)))
    assert len({plan.split_sha256 for plan in plans}) == 1
    lengths = [event["lead"] + event["tail"] for event in events]
    work = [sum(lengths[event] for event in plan.events) for plan in plans]
    assert max(work) <= sum(work) / count + max(lengths)
    if count == 3:  # equal event counts, 8 each, give the first part 109 s and the last 12 s
        assert max(work) < 1.6 * sum(work) / count


@pytest.mark.requires_lalsuite
def test_a_long_event_counts_for_the_segments_generated_of_it(tmp_path):
    """Generated a segment at a time, an event costs nothing outside the run; generated whole, it does."""
    for windowed, expected in ((True, 42), (False, 1002)):
        event = {**_LONG, "lead": 1000.0, "windowed": windowed}
        part = _parts(tmp_path / str(windowed), _AnalyticAdapter, [event], 1)[0]
        run = (_START, _START + _N_SEGMENTS * _SEGMENT_DURATION)
        assert part._generated_length(0, run) == expected


@pytest.mark.requires_lalsuite
@pytest.mark.parametrize("lengths", [[0.49] * 3 + [1.0], [0.00149] * 100 + [0.00151] * 50])
def test_very_short_signals_are_balanced_too(tmp_path, lengths):
    """Rounded to a second, or to a millisecond, each would count for too much or too little."""
    events = [
        {**_SHORT, "coa_time": _START + 0.25 * k, "lead": length / 2, "tail": length / 2}
        for k, length in enumerate(lengths, start=1)
    ]
    plans = [part._part_plan() for part in _parts(tmp_path, _AnalyticAdapter, events, 2)]
    work = [sum(lengths[event] for event in plan.events) for plan in plans]
    assert max(work) <= sum(work) / 2 + max(lengths)


@pytest.mark.requires_lalsuite
def test_the_segments_are_listed_once_for_all_events(tmp_path, monkeypatch):
    """A long run has as many segments as events, and a list of the first for each of the second takes minutes."""
    part = _parts(tmp_path, _AnalyticAdapter, _balance_population(), 3)[1]
    listed, written = [], type(part)._written_epochs
    monkeypatch.setattr(type(part), "_written_epochs", lambda self: listed.append(0) or written(self))
    part._part_plan()
    assert len(listed) == 1


class _SaysWhereTheStrainStarts(_AnalyticAdapter):
    """Its buffer starts 30 s before the strain, as that of a long signal does."""

    def pre_coalescence_duration(self, parameters: Mapping[str, Any], **_: Any) -> float:
        return parameters["lead"] + 30.0

    def strain_start_duration(self, parameters: Mapping[str, Any], *, earth_rotation: bool, **_: Any) -> float:
        assert earth_rotation
        return parameters["lead"]


@pytest.mark.requires_lalsuite
def test_an_event_is_claimed_where_its_strain_starts(tmp_path):
    """The frames between the start of the buffer and that of the strain hold nothing of the event."""
    event = {**_SHORT, "coa_time": _START + 52.0}
    adapter = _SaysWhereTheStrainStarts()
    segments = _run(_orchestrator(tmp_path, adapter, [event]))
    assert [ids for _, ids in segments] == [[], [], [], [0]]
    times = _START + np.arange(round(_N_SEGMENTS * _SEGMENT_DURATION * _SAMPLING_FREQUENCY)) / _SAMPLING_FREQUENCY
    np.testing.assert_allclose(np.concatenate([d for d, _ in segments]), _strain(event, times), rtol=0.0, atol=1e-12)

    parts = _parts(tmp_path / "parts", _SaysWhereTheStrainStarts, [_SHORT, event], 2)
    assert parts[1]._part_plan().first_segment == 3


@pytest.mark.requires_lalsuite
def test_a_part_does_not_continue_the_state_of_another_split(tmp_path):
    events = _balance_population()
    part = _parts(tmp_path, _AnalyticAdapter, events, 3)[1]
    part.begin_part()
    state = part.state
    part.state = state
    assert part.state == state

    without = {key: value for key, value in state.items() if key != "split_sha256"}  # as versions before wrote it
    for foreign in (without, {**state, "split_sha256": "0" * 64}):
        with pytest.raises(ValueError, match="divided the events among the parts differently"):
            part.state = foreign
    assert "split_sha256" not in _orchestrator(tmp_path / "whole", _AnalyticAdapter(), events).state
