"""Which segment claims a compact binary, when its waveform starts before its coalescence.

A compact binary's buffer begins seconds before ``coa_time``. A segment chosen from ``coa_time``
alone therefore starts *after* the waveform does, and injection crops the difference away with
nowhere to put it: the earlier segments are already written. The loss is not marginal -- for a 30+25
solar-mass binary at 1024 Hz from 30 Hz the lead is 6.8 s with gwmock-signal 0.21.2 (3.6 s before
it), so an event landing 1 s into a 16-second segment loses 5.8 s of its buffer.

The rule these tests pin is that a segment claims the events whose *waveform* starts before it ends,
taken from :meth:`SignalAdapter.pre_coalescence_duration`. Two loops apply it -- per-event and
batched -- and both are checked, because ``population_index`` is checkpointed state and a run
switched between modes must not skip or repeat an event because the two disagreed.

The rule alone is not enough, which is what ``TestConsumptionOrderDoesNotStrandEvents`` covers: both
loops stop at the first event that does not belong, so the catalogue has to be consumed in
waveform-start order rather than in ``coa_time`` order, or a long-lead event sitting behind a
short-lead one is never reached and is cropped exactly as before.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from gwmock_data.resampling import OVERSAMPLING_FACTOR, oversample_fourier, resample_uniform_sinc

from gwmock.cli.utils.config import Config
from gwmock.signal.adapter import SignalAdapter

_POPULATION_CSV = Path(__file__).resolve().parents[2] / "examples" / "signal" / "bbh_population.csv"
_START = 1577491296.0
_SAMPLING_FREQUENCY = 1024.0
_SEGMENT_DURATION = 16.0

#: A complete BBH parameter set, so the query can actually answer. Underspecified events are the
#: subject of their own test below rather than an accident of this one.
_COMPLETE_EVENT: dict[str, Any] = {
    "detector_frame_mass_1": 30.0,
    "detector_frame_mass_2": 25.0,
    "distance": 400.0,
    "right_ascension": 1.0,
    "declination": 0.5,
    "polarization_angle": 0.2,
    "inclination": 0.3,
}


def _config(working_directory: Path, execution: str, total_duration: float = _SEGMENT_DURATION) -> dict[str, Any]:
    """Return a one-segment BBH config in the given execution mode.

    No ``waveform-backend`` key, so the default LAL library is used: naming ripple would make
    *constructing* the orchestrator instantiate ``RippleBackend``, which needs the ``[jax]`` extra
    long before any generation happens, and these tests are about placement rather than a library.
    """
    return {
        "globals": {
            "simulator-arguments": {
                "sampling-frequency": _SAMPLING_FREQUENCY,
                "duration": _SEGMENT_DURATION,
                "total-duration": total_duration,
                "start-time": _START,
                "seed": 20260804,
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
                "execution": execution,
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


def _orchestrator(working_directory: Path, execution: str = "per-event", total_duration: float = _SEGMENT_DURATION):
    from gwmock.cli.adapter_orchestration import AdapterOrchestrator

    working_directory.mkdir(parents=True, exist_ok=True)
    config = Config.model_validate(_config(working_directory, execution, total_duration))
    return AdapterOrchestrator.from_config(
        config.orchestration,
        global_simulator_arguments=dict(config.globals.simulator_arguments),
    )


class _StubAdapter:
    """A signal adapter that answers the placement query however the test needs.

    Stands in for the real adapter so the boundary rule can be tested without generating a waveform
    per case, and so *unknown* and *failing* answers can be produced at all -- neither is reachable
    from the bundled backends with complete parameters.
    """

    def __init__(
        self,
        lead: float | None = None,
        error: Exception | None = None,
        leads_by_coa_time: Mapping[float, float] | None = None,
        errors_by_coa_time: Mapping[float, Exception] | None = None,
    ) -> None:
        self._lead = lead
        self._error = error
        # Per-event answers, so a catalogue can be given leads that vary the way real ones do -- a
        # heavy binary black hole against a binary neutron star differ by an order of magnitude.
        self._leads_by_coa_time = dict(leads_by_coa_time or {})
        self._errors_by_coa_time = dict(errors_by_coa_time or {})
        self.detector_names = ("E1",)

    def pre_coalescence_duration(self, parameters: Mapping[str, Any], **_: Any) -> float | None:
        coa_time = parameters.get("coa_time")
        per_event_error = self._errors_by_coa_time.get(coa_time)
        if per_event_error is not None:
            raise per_event_error
        if self._error is not None and not self._errors_by_coa_time:
            raise self._error
        if coa_time in self._leads_by_coa_time:
            return self._leads_by_coa_time[coa_time]
        return self._lead


def _end_time(orchestrator) -> float:
    return float(getattr(orchestrator.end_time, "value", orchestrator.end_time))


class TestTheBoundaryRule:
    """The rule itself, with the lead supplied rather than generated."""

    @pytest.mark.requires_lalsuite
    def test_an_event_coalescing_after_the_segment_is_claimed_when_its_waveform_starts_inside(self, tmp_path):
        """This is the defect. Its ``coa_time`` is past the boundary; 3.6 s of its inspiral is not.

        Under the previous ``coa_time`` rule this event was left to the next segment, whose start is
        after the waveform's -- so the lead was cropped and could never be placed, because by then
        this segment had been written.
        """
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = _StubAdapter(lead=3.6)
        end_time = _end_time(orchestrator)

        assert orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 1.0}), (
            "an event whose waveform begins 2.6 s before the boundary belongs to this segment"
        )

    @pytest.mark.requires_lalsuite
    def test_an_event_whose_waveform_also_starts_later_is_left_for_the_next_segment(self, tmp_path):
        """The rule must still end the segment, or every remaining event would be pulled forward."""
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = _StubAdapter(lead=3.6)
        end_time = _end_time(orchestrator)

        assert not orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 10.0})

    @pytest.mark.requires_lalsuite
    def test_the_boundary_is_the_waveform_start_and_not_the_coalescence(self, tmp_path):
        """Pins which quantity is compared, by making the two answers differ.

        With a lead of 5 s an event coalescing 4 s past the boundary is claimed and one coalescing
        6 s past it is not, so the comparison cannot be against ``coa_time``.
        """
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = _StubAdapter(lead=5.0)
        end_time = _end_time(orchestrator)

        assert orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 4.0})
        assert not orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 6.0})

    @pytest.mark.requires_lalsuite
    def test_a_waveform_starting_exactly_on_the_boundary_goes_to_the_next_segment(self, tmp_path):
        """The comparison is strict, and which way it resolves matters rather than being arbitrary.

        A waveform starting exactly where the next segment starts loses nothing by being claimed
        there: that segment's start *is* the waveform's start, so injection crops zero samples.
        Claiming it here would generate it a segment early for no gain.
        """
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = _StubAdapter(lead=4.0)
        end_time = _end_time(orchestrator)

        assert not orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 4.0})

    @pytest.mark.requires_lalsuite
    def test_an_event_without_a_coalescence_time_always_belongs(self, tmp_path):
        """Non-coalescing sources reach the loop unchanged; there is nothing to place them by."""
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = _StubAdapter(lead=3.6)

        assert orchestrator._event_starts_before_segment_end({"frequency": 100.0})


class TestWhenTheLeadIsNotAvailable:
    """Unknown must mean unknown. Reading it as zero would drop the whole inspiral silently."""

    @pytest.mark.requires_lalsuite
    def test_an_unknown_lead_falls_back_to_the_coalescence_time(self, tmp_path):
        """``None`` restores the previous behaviour rather than claiming the waveform starts at tc.

        A backend that cannot say (PyCBC) and an installed gwmock-signal predating the query both
        arrive here. Treating ``None`` as ``0.0`` would look like an answer and behave like the bug.
        """
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = _StubAdapter(lead=None)
        end_time = _end_time(orchestrator)

        assert orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time - 0.5})
        assert not orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 0.5}), (
            "without a lead the only rule available is coa_time, which is where this started"
        )

    @pytest.mark.requires_lalsuite
    def test_a_query_that_raises_fails_the_run_with_the_simulators_message(self, tmp_path):
        """A refusal is not *unknown*: placing the event by ``coa_time`` anyway can crop it silently.

        The simulator raising means it will not describe this event -- for a burst whose
        ``coa_time`` lies outside the span the simulator can place it in, it refuses generation too.
        Falling back used to crop the part of the waveform before the claiming segment and exit 0.
        """
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = _StubAdapter(error=ValueError("coa_time lies outside the placement span"))
        end_time = _end_time(orchestrator)

        with pytest.raises(ValueError, match="coa_time lies outside the placement span") as excinfo:
            orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time - 0.5})

        notes = " ".join(getattr(excinfo.value, "__notes__", []))
        assert repr(end_time - 0.5) in notes, "the error must name the event it was asked about"

    @pytest.mark.requires_lalsuite
    def test_a_refusal_from_the_real_adapter_is_not_swallowed(self, tmp_path):
        """The same, through the real ``SignalAdapter`` wrapping a simulator that refuses.

        The adapter's own retry handles only unsupported-parameter complaints; any other
        ``ValueError`` from the simulator's query must reach the run unchanged.
        """

        class _RefusingSimulator:
            waveform_model = "SineGaussian"
            required_params = frozenset({"coa_time"})

            def pre_coalescence_duration(self, params, **_):
                raise ValueError(f"coa_time {params['coa_time']} is outside the simulator's span")

        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = SignalAdapter.from_backend(
            source_type="burst", backend=_RefusingSimulator(), detectors=["E1"]
        )
        end_time = _end_time(orchestrator)

        with pytest.raises(ValueError, match="outside the simulator's span"):
            orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time - 0.5})

    @pytest.mark.requires_lalsuite
    def test_a_simulator_without_the_query_still_falls_back(self, tmp_path):
        """*Cannot say* keeps the ``coa_time`` fallback: that is a simulator without the query at all."""

        class _SimulatorWithoutTheQuery:
            waveform_model = "SineGaussian"
            required_params = frozenset({"coa_time"})

        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = SignalAdapter.from_backend(
            source_type="burst", backend=_SimulatorWithoutTheQuery(), detectors=["E1"]
        )
        end_time = _end_time(orchestrator)

        assert orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time - 0.5})
        assert not orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 0.5})

    @pytest.mark.requires_lalsuite
    def test_a_run_without_a_signal_adapter_still_walks_the_catalogue(self, tmp_path):
        """Noise-only orchestration reaches this helper through shared code paths."""
        orchestrator = _orchestrator(tmp_path)
        orchestrator.signal_adapter = None
        end_time = _end_time(orchestrator)

        assert orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time - 0.5})
        assert not orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + 0.5})


class TestConsumptionOrderDoesNotStrandEvents:
    """A long-lead event behind a short-lead one must still be claimed by the segment it starts in.

    Both loops walk the catalogue and stop at the first event that does not belong, which is sound
    only if "belongs" is a prefix property. It was, under the ``coa_time`` rule. Under the
    waveform-start rule it is not for a ``coa_time``-sorted catalogue, because the lead varies with
    the source -- roughly 3 s for a heavy binary black hole against ~100 s for a binary neutron star.
    Consumption is therefore ordered by the placement key instead.

    Without that ordering the third event below is never reached, is generated a segment late, and is
    cropped -- the exact loss this rule exists to prevent, reintroduced by catalogue order alone.
    """

    def _catalogue(self, end_time: float):
        """Return a catalogue whose waveform-start order differs from its coa_time order."""
        return (
            {**_COMPLETE_EVENT, "coa_time": end_time + 1.0},  # start end-9   belongs
            {**_COMPLETE_EVENT, "coa_time": end_time + 2.0},  # start end+1   does not
            {**_COMPLETE_EVENT, "coa_time": end_time + 3.0},  # start end-17  belongs, sorts last
        )

    def _leads(self, end_time: float) -> dict[float, float]:
        return {end_time + 1.0: 10.0, end_time + 2.0: 1.0, end_time + 3.0: 20.0}

    @pytest.mark.requires_lalsuite
    def test_the_batched_walk_reaches_the_long_lead_event_behind_a_short_lead_one(self, tmp_path):
        orchestrator = _orchestrator(tmp_path, "batched")
        end_time = _end_time(orchestrator)
        orchestrator.signal_adapter = _StubAdapter(leads_by_coa_time=self._leads(end_time))
        orchestrator._population_events = self._catalogue(end_time)

        event_ids, events = orchestrator._events_for_this_segment()

        assert sorted(event_ids) == [0, 2], (
            "event 2 starts 17 s before the boundary; stopping at event 1 would strand it and crop it"
        )
        assert len(events) == 2
        assert 1 not in event_ids, "event 1's waveform starts after this segment ends"

    @pytest.mark.requires_lalsuite
    def test_the_per_event_loop_reaches_it_too(self, tmp_path):
        """The two loops must agree, or a mode switch mid-run changes which events exist where."""
        orchestrator = _orchestrator(tmp_path, "per-event")
        end_time = _end_time(orchestrator)
        orchestrator.signal_adapter = _StubAdapter(leads_by_coa_time=self._leads(end_time))
        orchestrator._population_events = self._catalogue(end_time)

        order = orchestrator._placement_order()
        claimed = []
        for position in order:
            if not orchestrator._event_starts_before_segment_end(orchestrator._population_events[position]):
                break
            claimed.append(position)

        assert sorted(claimed) == [0, 2]

    @pytest.mark.requires_lalsuite
    def test_the_deferred_event_is_picked_up_by_the_next_segment(self, tmp_path):
        """Consuming out of catalogue order must not skip or repeat the event left behind.

        ``population_index`` counts events consumed rather than naming a catalogue position, so this
        is the assertion that the count and the order stay consistent with each other.
        """
        orchestrator = _orchestrator(tmp_path, "batched")
        end_time = _end_time(orchestrator)
        orchestrator.signal_adapter = _StubAdapter(leads_by_coa_time=self._leads(end_time))
        orchestrator._population_events = self._catalogue(end_time)

        first_ids, _ = orchestrator._events_for_this_segment()
        orchestrator._commit_consumed_events(first_ids)

        assert int(orchestrator.population_index) == 2, "two events consumed, whatever their positions"

        orchestrator.update_state()
        second_ids, _ = orchestrator._events_for_this_segment()

        assert second_ids == [1], "the deferred event, exactly once"
        orchestrator._commit_consumed_events(second_ids)
        assert int(orchestrator.population_index) == 3
        assert sorted(first_ids + second_ids) == [0, 1, 2], "every event claimed exactly once"

    @pytest.mark.requires_lalsuite
    def test_events_without_a_coalescence_time_are_never_left_behind(self, tmp_path):
        """They belong to every segment, so they must not sit behind an event that ends the walk."""
        orchestrator = _orchestrator(tmp_path, "batched")
        end_time = _end_time(orchestrator)
        orchestrator.signal_adapter = _StubAdapter(lead=1.0)
        orchestrator._population_events = (
            {**_COMPLETE_EVENT, "coa_time": end_time + 100.0},
            {"frequency": 100.0},
        )

        event_ids, _ = orchestrator._events_for_this_segment()

        assert event_ids == [1]

    @pytest.mark.requires_lalsuite
    def test_the_order_is_stable_for_events_sharing_a_start(self, tmp_path):
        """Equal keys keep catalogue order, so provenance and injection order stay reproducible."""
        orchestrator = _orchestrator(tmp_path, "batched")
        end_time = _end_time(orchestrator)
        orchestrator.signal_adapter = _StubAdapter(lead=2.0)
        orchestrator._population_events = tuple({**_COMPLETE_EVENT, "coa_time": end_time - 5.0} for _ in range(4))

        assert orchestrator._placement_order() == (0, 1, 2, 3)


class TestBothLoopsAgree:
    """``population_index`` is checkpointed, so the two execution modes must claim the same events."""

    @pytest.mark.requires_lalsuite
    def test_the_batched_walk_claims_the_same_events_as_the_rule(self, tmp_path):
        """``_events_for_this_segment`` must apply the boundary rule, not its own copy of one."""
        orchestrator = _orchestrator(tmp_path, "batched")
        orchestrator.signal_adapter = _StubAdapter(lead=3.6)
        end_time = _end_time(orchestrator)
        orchestrator._population_events = (
            {**_COMPLETE_EVENT, "coa_time": end_time - 1.0},
            {**_COMPLETE_EVENT, "coa_time": end_time + 1.0},  # coalesces later, starts inside
            {**_COMPLETE_EVENT, "coa_time": end_time + 10.0},
        )

        event_ids, events = orchestrator._events_for_this_segment()

        assert event_ids == [0, 1], "the event coalescing just past the boundary starts inside it"
        assert len(events) == 2
        assert int(orchestrator.population_index) == 0, "reading must not advance the checkpointed index"

    @pytest.mark.requires_lalsuite
    def test_the_per_event_loop_claims_the_same_events(self, tmp_path):
        """The same catalogue through the other loop, so a mode switch cannot skip or repeat."""
        orchestrator = _orchestrator(tmp_path, "batched")
        orchestrator.signal_adapter = _StubAdapter(lead=3.6)
        end_time = _end_time(orchestrator)
        events = (
            {**_COMPLETE_EVENT, "coa_time": end_time - 1.0},
            {**_COMPLETE_EVENT, "coa_time": end_time + 1.0},
            {**_COMPLETE_EVENT, "coa_time": end_time + 10.0},
        )
        orchestrator._population_events = events
        batched_ids, _ = orchestrator._events_for_this_segment()

        per_event = _orchestrator(tmp_path / "per", "per-event")
        per_event.signal_adapter = _StubAdapter(lead=3.6)
        per_event._population_events = events
        claimed = [
            index for index, parameters in enumerate(events) if per_event._event_starts_before_segment_end(parameters)
        ]

        assert claimed == batched_ids, (
            "the two modes must agree on the boundary; population_index is checkpointed across them"
        )


class TestNothingIsDiscarded:
    """The point of the rule, measured on assembled segments rather than argued from the boundary."""

    def _run_two_segments(self, orchestrator, coa_time: float):
        """Assemble two consecutive segments containing one event, and return them."""
        orchestrator._population_events = ({**_COMPLETE_EVENT, "coa_time": coa_time},)
        first = orchestrator.simulate().signal_segment
        orchestrator.update_state()
        second = orchestrator.simulate().signal_segment
        return first, second

    @pytest.mark.requires_lalsuite
    def test_a_waveform_straddling_the_boundary_keeps_all_of_its_energy(self, tmp_path, caplog):
        """No sample is dropped, and the check is the strain itself rather than the absence of a log.

        The event coalesces 0.5 s into the *second* segment, so its buffer starts 6.3 s before that
        segment begins. Claimed by ``coa_time`` it would be generated during the second segment, and
        injection would crop those 6.3 s -- 77% of its samples -- because the first segment is
        already written by then.

        This offset is deliberately the *mild* case. **At this module's 30 Hz cutoff, on the
        ET-Triangle-Sardinia network it configures, with gwmock-signal 0.21.2**, the unweighted
        strain-squared energy lost runs 0.34% at 0.5 s past the boundary, 21.4% at 0.25 s, 54.6% at
        0.1 s and 100% at 1 ms, because a compact binary's energy is concentrated in the last fraction
        of a second before merger. Testing the mild case makes the assertion depend on placement rather
        than on that concentration: 0.34% is a loss no energy-fraction tolerance would forgive, and a
        test pinned at the catastrophic end would still pass if placement were only approximately
        right. It is not milder still because the buffer's first seconds are the taper below the
        cutoff and carry almost nothing: at 1 s past the boundary the loss is 6.7e-7.

        The cutoff has to be stated, because it moves these numbers by two orders of magnitude. The
        same binary and network at a 20 Hz cutoff -- the one a real ET configuration uses -- leads by
        13.8 s rather than 6.8 s and loses 37.5% at 0.5 s past the boundary against 0.34% here at
        30 Hz, because only the lower cutoff puts real signal in the samples just before the boundary.
        See ``WaveformBackend.pre_coalescence_duration`` in gwmock-signal for how the buffer is sized
        across cutoffs, masses and backends.

        Summed squares across the two assembled segments are compared against the same waveform
        generated on its own, which is the quantity that must survive placement.
        """
        orchestrator = _orchestrator(tmp_path, "per-event", total_duration=2 * _SEGMENT_DURATION)
        adapter = orchestrator.signal_adapter
        assert adapter is not None
        coa_time = _START + _SEGMENT_DURATION + 0.5
        standalone = adapter.simulate(
            {**_COMPLETE_EVENT, "coa_time": coa_time},
            sampling_frequency=_SAMPLING_FREQUENCY,
            minimum_frequency=30.0,
        )
        expected_energy = float(np.sum(np.square(np.atleast_2d(np.asarray(standalone, dtype=float)))))

        with caplog.at_level(logging.WARNING, logger="gwmock"):
            first, second = self._run_two_segments(orchestrator, coa_time)

        placed_energy = sum(
            float(np.sum(np.square(np.atleast_2d(np.asarray(segment, dtype=float))))) for segment in (first, second)
        )

        assert "Discarding" not in caplog.text, caplog.text
        # atol=0.0 because strain-squared energies are ~1e-45: the default atol would make any two
        # such numbers compare equal and the assertion could not fail.
        assert placed_energy == pytest.approx(expected_energy, rel=1e-9, abs=0.0), (
            f"placed {placed_energy} of {expected_energy}; the boundary lost "
            f"{100.0 * (1.0 - placed_energy / expected_energy):.2f}% of the waveform"
        )

    @pytest.mark.requires_lalsuite
    def test_the_event_is_attributed_to_the_segment_its_waveform_starts_in(self, tmp_path):
        """Provenance follows placement: the frame listing the event is the one its data begins in.

        Stated rather than assumed, because it is a change -- an event used to be listed against the
        frame containing its coalescence, and a reader of the metadata needs to know which.

        About ``_batch_injections``, which is what each batch *generated*. That is deliberately not
        what reaches the metadata: a signal crossing a boundary is present in both frames, so
        ``_segment_injections`` cross-lists it, and
        ``test_provenance_across_segments.py`` pins that. The two used to be the same list, and
        conflating them is what made `gwmock find-signal` name one frame out of three.
        """
        orchestrator = _orchestrator(tmp_path, "per-event", total_duration=2 * _SEGMENT_DURATION)
        coa_time = _START + _SEGMENT_DURATION + 1.0

        orchestrator._population_events = ({**_COMPLETE_EVENT, "coa_time": coa_time},)
        orchestrator.simulate()
        first_segment_injections = list(orchestrator._batch_injections)
        orchestrator.update_state()
        orchestrator.simulate()
        second_segment_injections = list(orchestrator._batch_injections)

        assert [entry["event_id"] for entry in first_segment_injections] == [0], (
            "the event belongs to the first segment, where its waveform starts"
        )
        assert second_segment_injections == [], (
            "and the second segment generated nothing -- `_batch_injections` is what this batch "
            "produced, which is the attribution #311 changed"
        )


class TestWhatAConsumerSees:
    """The attribution change reaches serialized metadata and the lookup, so it is checked there."""

    @pytest.mark.requires_lalsuite
    def test_a_signal_crossing_a_boundary_is_recorded_against_both_segments(self, tmp_path):
        """The metadata a consumer reads must name every frame the signal is in, not only the first.

        Goes through the orchestrator rather than the helpers because the defect was in the *wiring*:
        `_contributing_injections` can be perfectly correct while nothing calls it before the chunks
        are injected, and after injection the attribution is gone -- chunks are summed into shared
        channels. Reproduced end to end before the fix, this second segment recorded ``injections:
        []`` while holding the merger.
        """
        orchestrator = _orchestrator(tmp_path, "per-event", total_duration=2 * _SEGMENT_DURATION)
        coa_time = _START + _SEGMENT_DURATION + 1.0

        orchestrator._population_events = ({**_COMPLETE_EVENT, "coa_time": coa_time},)
        orchestrator.simulate()
        first = [entry["event_id"] for entry in orchestrator._segment_injections()]
        orchestrator.update_state()
        orchestrator.simulate()
        second = [entry["event_id"] for entry in orchestrator._segment_injections()]

        assert first == [0], "the segment its waveform starts in must record it"
        assert second == [0], (
            "the segment holding the rest of the signal -- including the coalescence -- recorded "
            "nothing, so `find-signal` names one frame out of two"
        )

    def test_the_schema_version_records_that_the_attribution_changed(self):
        """No field was added or removed, so nothing but the version tells the conventions apart.

        Four changes now ride on this version, and the first two are invisible in the shape of a
        record. 1.4.0: ``injections`` lists an event against the frame its waveform *starts* in
        rather than the frame holding its coalescence. 1.5.0: ``injections`` lists every event
        *present* in the frame, including one generated for an earlier segment, and
        ``signal_index.yaml`` stores contributions per batch so one event can name the frames of
        several. 1.6.0: ``noise.glitch_injections`` records the per-event glitch truth, which an
        older record simply lacks -- and lacking the key is not the same fact as having injected no
        glitches. 1.7.0: segment epochs may advance by ``duration + segment-gap``, so consecutive
        frames need no longer be adjacent in GPS; the layout and what the gaps cost the injections
        are recorded, and an older record lacking those keys is not the same fact as a contiguous
        run. 1.8.0: the record that travels with the data is the shareable one, without ``author``
        or absolute paths, and its private details are written to a separate file. 1.9.0: ``host``
        records the processor model and the host name of the machine that wrote the record, the
        shareable record withholding the host name. 1.10.0: the record describes the run's duty
        cycle, and flags each injection and glitch with whether its interferometers observed. 1.11.0:
        the record says which part of a split signal stream it belongs to. 1.12.0: it carries the
        digest of its population's event list. 1.13.0: a part's record carries the digest of the split.

        A consumer reading an old record and a new one sees the same shape while ``injections``
        means something different in each. The version is the only signal available, so it has to
        move.
        """
        from gwmock.cli.utils.metadata import SCHEMA_VERSION

        assert SCHEMA_VERSION == "1.13.0"

    def test_an_older_record_still_loads(self):
        """Bumping the minor must not orphan archived runs: the major is what gates parsing."""
        from gwmock.cli.utils.metadata import MetadataRecord

        record = MetadataRecord.model_validate(
            {
                "schema_version": "1.3.0",
                "subpackage_versions": {},
                "config": {},
                "config_sha256": "0" * 64,
                "host": {"platform": "linux", "python": "3.12", "cpu": "x86_64"},
            }
        )

        assert record.schema_version == "1.3.0"

    def test_the_lookup_reports_the_frame_the_injection_was_recorded_against(self, tmp_path):
        """``find_signal`` reads ``signal.injections`` generically, so it follows placement.

        Pinned because it is the user-visible consequence: an event is reported against the frame its
        waveform starts in, which for a large lead can be a frame holding mostly quiet lead-in rather
        than the merger. The lookup itself needs no change; this is here so that stays true.
        """
        import json

        from gwmock.cli.utils.signal_lookup import find_signals

        metadata_directory = tmp_path / "metadata"
        metadata_directory.mkdir()
        (metadata_directory / "orchestration-0.metadata.json").write_text(
            json.dumps(
                {
                    "schema_version": "1.5.0",
                    "subpackage_versions": {},
                    "config": {},
                    "config_sha256": "0" * 64,
                    "host": {"platform": "linux", "python": "3.12", "cpu": "x86_64"},
                    "signal": {
                        "backend": "stub",
                        "injections": [{"event_id": 7, "parameters": {"coa_time": 1000.0}}],
                    },
                    "outputs": [{"kind": "signal", "path": "signal/sig-0.gwf"}],
                }
            )
        )

        results = find_signals(metadata_directory, param_filters=[("coa_time", "==", 1000.0)])

        assert [entry["event_id"] for entry in results] == [7]
        assert results[0]["frames"] == ["signal/sig-0.gwf"], (
            "the frame listed is the one the injection was recorded against, which is now the frame "
            "the waveform starts in"
        )


class TestAgainstRealGeneration:
    """The predicted lead has to be the lead generation actually produces, or placement is wrong."""

    @pytest.mark.requires_lalsuite
    def test_the_predicted_lead_matches_the_generated_buffer(self, tmp_path):
        """Measured against the produced ``TimeSeries``, not against another prediction.

        This is what makes the rule safe: if the query said less than generation produces, a segment
        chosen from it would still crop the start.
        """
        orchestrator = _orchestrator(tmp_path)
        adapter = orchestrator.signal_adapter
        assert adapter is not None
        coa_time = _START + 8.0
        parameters = {**_COMPLETE_EVENT, "coa_time": coa_time}

        predicted = adapter.pre_coalescence_duration(
            parameters,
            sampling_frequency=_SAMPLING_FREQUENCY,
            minimum_frequency=30.0,
        )
        strain = adapter.simulate(parameters, sampling_frequency=_SAMPLING_FREQUENCY, minimum_frequency=30.0)
        measured = coa_time - float(strain.start_time.value)

        assert predicted is not None, "LAL can answer this; a None here would disable the fix silently"
        assert predicted == pytest.approx(measured, abs=0.5 / _SAMPLING_FREQUENCY), (
            f"predicted lead {predicted} s but generation starts {measured} s before coalescence"
        )

    @pytest.mark.requires_lalsuite
    def test_an_event_just_past_the_boundary_is_claimed_using_the_real_query(self, tmp_path):
        """End to end through the real adapter: no stub, no supplied lead.

        The lead is read from the adapter rather than written here, because it is the waveform
        library's buffer and changes with its conditioning (a 30+25 binary at 1024 Hz from 30 Hz
        leads coalescence by 6.8 s with gwmock-signal 0.21.2, by 3.6 s before it). An orchestrator
        that ignored it and claimed by ``coa_time`` fails the first assertion.
        """
        orchestrator = _orchestrator(tmp_path)
        end_time = _end_time(orchestrator)
        adapter = orchestrator.signal_adapter
        assert adapter is not None
        lead = adapter.pre_coalescence_duration(
            {**_COMPLETE_EVENT, "coa_time": end_time},
            sampling_frequency=_SAMPLING_FREQUENCY,
            minimum_frequency=30.0,
        )
        assert lead is not None
        assert lead > 2.0, f"a lead of {lead} s leaves no room for the margins below to discriminate"

        assert orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + lead - 1.0}), (
            f"the waveform leads coalescence by {lead} s, so this event starts in this segment"
        )
        assert not orchestrator._event_starts_before_segment_end({**_COMPLETE_EVENT, "coa_time": end_time + lead + 1.0})


class TestAnOffGridCoalescenceTime:
    """A real waveform whose buffer starts between grid samples, assembled across a segment boundary.

    The end-to-end matrix cannot reach this: its fixture event coalesces on a whole second and its
    runs start on a 16-second boundary, so every chunk arrives on the segment grid and the
    off-grid branch of ``TimeSeries.inject`` is never taken there.
    """

    #: Sub-sample offset of the off-grid run. 0.375 samples at 1024 Hz is 3 * 2**-13 s, exactly
    #: representable beside the epoch, so the offset injection measures is the nominal one.
    _OFFSET_SAMPLES = 0.375

    def _assemble(self, working_directory: Path, offset_samples: float) -> np.ndarray:
        orchestrator = _orchestrator(working_directory, total_duration=2 * _SEGMENT_DURATION)
        self.places_on_grid = orchestrator.signal_adapter.places_on_grid()
        coa_time = _START + _SEGMENT_DURATION + 1.0 + offset_samples / _SAMPLING_FREQUENCY
        orchestrator._population_events = ({**_COMPLETE_EVENT, "coa_time": coa_time},)
        first = orchestrator.simulate().signal_segment
        orchestrator.update_state()
        second = orchestrator.simulate().signal_segment
        return np.concatenate([np.asarray(first), np.asarray(second)], axis=1)

    @pytest.mark.requires_lalsuite
    def test_the_off_grid_run_is_the_on_grid_run_sinc_shifted(self, tmp_path, caplog):
        """Equal, across the seam, to the on-grid run resampled by the same sub-sample shift.

        Shifting ``coa_time`` by a fraction of a sample shifts the waveform and nothing else of
        consequence, so the off-grid strain must be the on-grid strain evaluated
        ``offset_samples`` earlier. With a gwmock-signal that takes ``output_grid``, the off-grid
        chunk is projected onto the segment's lattice and assembled without being resampled; with
        one that does not, it is resampled once, as a whole, when injected. The reference is the
        on-grid run shifted after it was projected. Both agree with it to the level of the
        waveform's own weak dependence on ``coa_time``, about 4e-7 of peak. On the lattice path
        the agreement is up to 1.5e-6 at the first compared samples, decaying to about 5e-7 within
        a few hundred: almost all of that excess is at the band edge, where shifting a finished,
        cut buffer cannot reproduce the polarizations' band-limited interpolant (the lattice
        projection itself is checked against analytic strain in gwmock-signal). At 2048 Hz and
        above the two paths agree to three digits. Linear interpolation leaves ~0.27, and
        resampling segment by segment leaves the seam broken.

        The chunk's first and last kernel half-width are excluded: positions just outside a chunk
        evaluate to zero there by contract, while the reference resamples across them.
        """
        on_grid = self._assemble(tmp_path / "on", 0.0)
        with caplog.at_level(logging.WARNING, logger="gwmock"):
            off_grid = self._assemble(tmp_path / "off", self._OFFSET_SAMPLES)

        # Projected onto the segment's lattice when the installed gwmock-signal can, so no chunk is
        # resampled at assembly; otherwise resampled once, as a whole, in the first segment, and the
        # second receives an on-grid tail.
        assert caplog.text.count("Chunk time grid does not align") == (0 if self.places_on_grid else 1)

        indices = np.arange(on_grid.shape[1])
        support = np.flatnonzero(np.any(on_grid != 0.0, axis=0))
        half_width = 64
        compared = (indices > support[0] + half_width) & (indices < support[-1] - half_width)
        seam = int(_SEGMENT_DURATION * _SAMPLING_FREQUENCY)
        assert compared[seam - half_width : seam + half_width].all(), "the seam must lie inside the comparison"

        for channel in range(on_grid.shape[0]):
            expected = resample_uniform_sinc(
                oversample_fourier(on_grid[channel]), OVERSAMPLING_FACTOR * (indices - self._OFFSET_SAMPLES)
            )
            error = np.abs(off_grid[channel] - expected)[compared] / np.max(np.abs(on_grid[channel]))
            assert np.max(error) < 1e-5, f"channel {channel}: off-grid strain differs by {np.max(error):.3g} of peak"
