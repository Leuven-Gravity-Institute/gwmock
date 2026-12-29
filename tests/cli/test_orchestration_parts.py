"""Settings that the parts of the orchestrator refuse, and the batched generation of a segment without a device."""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from gwmock.cli.adapter_orchestration import AdapterOrchestrator
from gwmock.cli.utils.config import load_config
from gwmock.data.time_series.time_series import TimeSeries
from gwmock.utils.errors import DeterministicRefusalError
from tests.cli import test_device_execution as device
from tests.cli import test_duty_cycle as duty_cycle
from tests.cli import test_gapped_segments as gapped
from tests.cli.test_cli_orchestration import _fake_orchestration_config


@pytest.fixture
def orchestrator(tmp_path: Path) -> AdapterOrchestrator:
    """Signal and noise for H1, from stand-ins for the backends."""
    config = _fake_orchestration_config(tmp_path, source_type="bbh")
    return AdapterOrchestrator.from_config(config.orchestration, config.globals.simulator_arguments)


@pytest.fixture
def with_duty_cycle(tmp_path: Path) -> AdapterOrchestrator:
    """Noise for the three interferometers of a triangle, with a duty cycle."""
    config = load_config(duty_cycle._config(tmp_path))
    return AdapterOrchestrator.from_config(config.orchestration, config.globals.simulator_arguments)


def _strain(channels: int = 1) -> TimeSeries:
    return TimeSeries(np.ones((channels, 16)), start_time=100, sampling_frequency=4)


# The names of the output files


@pytest.mark.parametrize("template", [["a.gwf", "b.gwf", "c.gwf"], "{{ names }}.gwf"])
def test_a_file_name_for_more_detectors_than_there_are_is_refused(template):
    owner: Any = SimpleNamespace(names=["a", "b", "c"])
    with pytest.raises(DeterministicRefusalError, match=r"3 .*but there are 2 noise detectors"):
        AdapterOrchestrator._expand_per_detector_paths(owner, template, ["H1", "L1"], Path(), "Noise")


# The files of the signal


def test_something_other_than_a_time_series_is_not_saved(orchestrator, tmp_path):
    with pytest.raises(DeterministicRefusalError, match="can only save TimeSeries"):
        orchestrator._save_data(np.ones(4), tmp_path / "signal.gwf")


def test_an_unknown_signal_output_argument_is_refused(orchestrator, tmp_path):
    with pytest.raises(DeterministicRefusalError, match="Unsupported keys: label"):
        orchestrator._save_data(_strain(), tmp_path / "signal.gwf", label="H1:STRAIN")


def test_signal_files_for_more_detectors_than_there_are_are_refused(orchestrator, tmp_path):
    with pytest.raises(DeterministicRefusalError, match="matching the number of detector channels"):
        orchestrator._save_data(_strain(), [tmp_path / "a.gwf", tmp_path / "b.gwf"])
    assert not list(tmp_path.glob("*.gwf"))


def test_channels_for_more_detectors_than_there_are_are_refused(orchestrator, tmp_path):
    with pytest.raises(DeterministicRefusalError, match="Length of channel list"):
        orchestrator._save_data(_strain(), tmp_path / "signal.gwf", channel=["A", "B"])


def test_a_signal_file_of_an_unknown_format_is_refused(orchestrator, tmp_path):
    with pytest.raises(DeterministicRefusalError, match=re.escape("must end with .gwf, .hdf5, .h5, .npy, or .txt")):
        orchestrator._save_data(_strain(), tmp_path / "signal.wav")


# The noise


def test_an_unknown_noise_output_argument_is_refused(orchestrator, tmp_path):
    orchestrator._active_noise_output_directory = tmp_path
    orchestrator._active_noise_output_arguments = {"label": "MOCK"}
    with pytest.raises(DeterministicRefusalError, match="Unsupported keys: label"):
        orchestrator._run_noise_batch()


def test_a_noise_stream_that_ends_during_the_run_is_refused(orchestrator, monkeypatch):
    monkeypatch.setattr(orchestrator.noise_adapter, "open_stream", lambda **_: iter(()))
    with pytest.raises(DeterministicRefusalError, match="ended before all orchestration batches"):
        orchestrator._next_noise_chunk()


def test_a_noise_stream_that_ends_before_the_batch_to_resume_is_refused(orchestrator, monkeypatch):
    monkeypatch.setattr(orchestrator.noise_adapter, "open_stream", lambda **_: iter([{}]))
    orchestrator.counter = 2
    with pytest.raises(DeterministicRefusalError, match="before the saved orchestration state"):
        orchestrator._next_noise_chunk()


def test_noise_without_a_seed_is_not_resumed(orchestrator):
    del orchestrator.noise_arguments["seed"]
    orchestrator.counter = 1
    with pytest.raises(DeterministicRefusalError, match="Cannot resume an unseeded noise stream"):
        orchestrator._next_noise_chunk()


# The duty cycle


def test_a_run_without_a_duty_cycle_has_no_state_vector(orchestrator):
    assert orchestrator.duty_cycle_channels() == {}
    assert orchestrator.duty_cycle_output_paths() == {}


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"label": "STATE"}, "Unsupported keys: label"),
        ({"channel": "{{ names }}"}, "expanded to 2 entries but there are 3 duty-cycle detectors"),
    ],
)
def test_a_state_vector_channel_that_does_not_fit_is_refused(with_duty_cycle, arguments, message):
    with_duty_cycle.names = ["A", "B"]
    with_duty_cycle.orchestration_config.duty_cycle.output.arguments = arguments
    with pytest.raises(DeterministicRefusalError, match=message):
        with_duty_cycle.duty_cycle_channels()


# The events of a segment


def test_a_whole_run_has_no_layout_of_parts(orchestrator):
    with pytest.raises(ValueError, match="not a part of a split stream"):
        orchestrator._part_plan()


@pytest.mark.requires_lalsuite
def test_batched_generation_steps_over_an_event_inside_a_gap(tmp_path):
    """It is recorded and consumed by the segment before the gap, and the event behind it by the segment after."""
    orchestrator = gapped._orchestrator(tmp_path)
    orchestrator.signal_adapter = gapped._StubAdapter()
    end = float(orchestrator.end_time.value)
    orchestrator._population_events = tuple({"coa_time": end + after} for after in (4.0, 12.0))  # the gap has 8 s

    claimed, _ = orchestrator._events_for_this_segment()
    orchestrator._commit_consumed_events(claimed)
    assert (claimed, orchestrator.population_index) == ([], 1)
    assert [record["event_id"] for record in orchestrator._gap_excluded_events] == [0]

    orchestrator.update_state()
    claimed, _ = orchestrator._events_for_this_segment()
    orchestrator._commit_consumed_events(claimed)
    assert (claimed, orchestrator.population_index) == ([1], 2)


@pytest.mark.requires_lalsuite
def test_a_segment_generated_in_one_batch_keeps_its_events_apart(tmp_path, monkeypatch):
    """What the device is asked for, and what becomes of its answer. The device itself is replaced: it needs JAX."""
    orchestrator = device._orchestrator(
        tmp_path, "batched", waveform_backend=None, **{"waveform-arguments": {"spin1z": 0.5}}
    )
    start, rate = float(orchestrator.start_time.value), float(orchestrator.sampling_frequency.value)
    events = [{**device._COMPLETE_EVENT, "coa_time": start + after} for after in (4.0, 9.0)]
    orchestrator._population_events = tuple(events)
    asked = []

    def simulate_cbc_batch(approximant, detectors, **settings):
        names = tuple(detector.name for detector in detectors)
        asked.append((names, settings))
        return SimpleNamespace(
            strain=np.stack([np.full((len(names), 8), value) for value in (1.0, 2.0)]),
            start_index=np.array([4096, 9216]),
            detector_names=names,
            sampling_frequency=settings["sampling_frequency"],
            grid=settings["output_grid"],
        )

    monkeypatch.setattr("gwmock_signal.simulate_cbc_batch", simulate_cbc_batch)
    monkeypatch.setattr(orchestrator.signal_adapter, "device_approximant", lambda: "IMRPhenomD")

    chunks = orchestrator._simulate()

    ((names, settings),) = asked
    assert names == tuple(orchestrator.detectors)
    assert (settings["minimum_frequency"], settings["output_grid"].epoch) == (30, start)
    assert settings["parameters"]["spin_1z"] == 0.5
    np.testing.assert_array_equal(settings["parameters"]["coa_time"], [event["coa_time"] for event in events])
    assert [float(chunk.start_time.value) - start for chunk in chunks] == [4096 / rate, 9216 / rate]
    assert [float(np.asarray(chunk)[0, 0]) for chunk in chunks] == [1.0, 2.0]
    assert [chunk.metadata["event_id"] for chunk in chunks] == [0, 1]
    assert orchestrator._batch_injections == [{"event_id": n, "parameters": event} for n, event in enumerate(events)]

    # Both are consumed: the next batch has no event, and does not ask the device.
    assert len(orchestrator._simulate()) == 0
    assert len(asked) == 1


# The reference frequency


@pytest.mark.requires_lalsuite
def test_the_reference_frequency_of_a_batched_run_may_stand_among_the_waveform_arguments(tmp_path):
    def configured(name: str, execution: str, **settings: Any) -> float | None:
        orchestrator = device._orchestrator(tmp_path / name, execution, waveform_backend=None, **settings)
        return orchestrator._configured_reference_frequency()

    assert configured("batched", "batched", **{"waveform-arguments": {"f_ref": 25}}) == 25.0
    assert configured("without", "batched") is None


def test_a_run_without_a_signal_has_no_reference_frequency(with_duty_cycle):
    with_duty_cycle.orchestration_config.signal = None
    assert with_duty_cycle._configured_reference_frequency() is None
