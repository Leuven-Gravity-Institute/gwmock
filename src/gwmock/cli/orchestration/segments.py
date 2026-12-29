"""The signals of one segment, event by event, batched, or for a source that is always present."""

from __future__ import annotations

import logging
from abc import abstractmethod
from collections.abc import Iterable, Iterator, Mapping
from typing import Any, cast

import numpy as np
from gwmock_data import TimeSeries as ChannelSeries
from gwmock_signal import Network, SamplingGrid

from gwmock.cli.orchestration.placement import EventPlacement
from gwmock.data.time_series.time_series import TimeSeries
from gwmock.data.time_series.time_series_list import TimeSeriesList
from gwmock.signal import SignalAdapter
from gwmock.utils.errors import DeterministicRefusalError

logger = logging.getLogger("gwmock")


class SegmentGeneration(EventPlacement):
    """Generates the signals of the current segment and notes which events they come from."""

    signal_parameters: dict[str, Any]
    _signal_network: Network
    _batch_injections: list[dict[str, Any]]
    _traversed_this_batch: int | None
    _configuration_checked: bool
    _batched_population_columns_checked: bool

    @abstractmethod
    def _batched_waveform_backend(self) -> Any:
        """The ripple backend that the batched path generates with, or None for the default one."""

    def _simulate(self) -> TimeSeriesList:
        """Generate signal chunks for the current segment from population events."""
        return TimeSeriesList(list(self._new_chunks()))

    def _new_chunks(self) -> Iterable[TimeSeries]:
        """Generate this segment's signal chunks, one event at a time where generation allows it.

        The per-event path is a generator, so :meth:`~gwmock.mixin.time_series.TimeSeriesMixin.simulate`
        places each event -- and spills its tail -- before the next is generated. The batched,
        stationary and continuous-wave paths produce their chunks together and return them as a list.

        Returns:
            The chunks, in generation order.
        """
        # Ahead of the general check, which would otherwise answer a continuous-wave request for
        # the batched path by complaining that `signal.arguments` would be ignored. True, but not
        # the reason: the batched entry point generates coalescences from a catalogue of events,
        # and a continuous wave is not one. The specific message is the useful one.
        if self._source_type == "cw" and self._execution_mode() == "batched":
            raise DeterministicRefusalError(
                "execution: batched is not available for continuous waves. The batched entry point "
                "generates compact-binary events from a catalogue of coalescences; a continuous "
                "wave has no coalescence and is present in every segment. Use execution: per-event, "
                "which is the default."
            )
        self._require_configuration_supported()
        # Rebuilt per batch, and here rather than in `update_state` so a batch retried after a
        # failure records each excluded event once instead of appending to the previous attempt.
        self._gap_excluded_events = []

        if not self._population_events and self._source_type == "sgwb":
            return self._simulate_stationary_signal_segment()

        # Continuous waves fit neither branch above. They are stationary -- on for the whole run,
        # with no coalescence time and no spill-over into later segments -- but unlike a stochastic
        # background they have discrete sources, a catalogue of pulsars that must all be summed
        # into every segment. So the events are *not* consumed as the per-event loop consumes them:
        # `population_index` never advances, because every pulsar contributes to every segment.
        if self._source_type == "cw":
            return self._simulate_continuous_wave_segment()

        self._warn_if_no_event_reaches_the_run()

        if self._execution_mode() == "batched":
            if self.windowed_event_ids:
                # Restored from a per-event run: only the per-event loop generates the rest of these events, and
                # the batched path would leave them out of every later segment without a word.
                raise DeterministicRefusalError(
                    f"events {list(self.windowed_event_ids)} are being generated one segment at a time, which "
                    "only the per-event execution continues; resume this run with execution: per-event"
                )
            return self._simulate_batched_segment()
        return self._per_event_chunks()

    def _per_event_chunks(self) -> Iterator[TimeSeries]:
        """Yield this segment's chunks one event at a time, consuming each event as it is generated.

        Yields:
            Each generated event's chunk, in placement order.
        """
        self._batch_injections = []
        order = self._placement_order()
        grid = SamplingGrid(
            float(getattr(self.start_time, "value", self.start_time)), float(self.sampling_frequency.value)
        )
        # The events claimed in earlier segments that are generated one segment at a time: this segment's
        # window of each, first and in the order they were claimed, as carried tails are placed first.
        continuing = []
        for event_id in list(self.windowed_event_ids):
            parameters = dict(self._population_events[int(event_id)])
            if self._event_ended_before_segment_start(parameters):
                continue
            yield from self._windowed_chunks(int(event_id), parameters, grid)
            if self._event_continues_past_segment_end(parameters):
                continuing.append(int(event_id))
        self.windowed_event_ids = continuing
        while self.population_index < len(order):
            # `population_index` counts events consumed, and `order` turns that into the catalogue
            # position -- which is also the event id, so provenance keeps naming events by their
            # place in the loaded catalogue rather than by the order generation happened to take.
            event_id = int(order[int(self.population_index)])
            parameters = dict(self._population_events[event_id])
            if self._carrying and not self._event_starts_before_segment_end(parameters):
                break  # before the gap: the part's own first segment records the events inside it
            gap = self._gap_excluding_event(parameters)
            if gap is not None:
                # Consumed without being generated, and recorded: the run writes no frame covering
                # this signal, and a signal that is simply absent from every frame with nothing
                # said about it is indistinguishable from one the run failed to produce.
                self._record_gap_excluded_event(event_id, parameters, gap)
                self.population_index = cast(int, self.population_index) + 1
                continue
            if self._event_ended_before_segment_start(parameters):
                # Consumed without being generated, the same as in `_events_for_this_segment`, and
                # stepped over rather than breaking so the events behind it are still reached.
                self.population_index = cast(int, self.population_index) + 1
                continue
            if not self._event_starts_before_segment_end(parameters):
                break
            if self._needs_window(event_id, parameters):
                # Generated in windows: this segment's now, and every later segment it reaches
                # its own, from `windowed_event_ids` above.
                window = self._windowed_chunks(event_id, parameters, grid)
                self._batch_injections.append({"event_id": event_id, "parameters": dict(parameters)})
                self.population_index = cast(int, self.population_index) + 1
                if self._event_continues_past_segment_end(parameters):
                    self.windowed_event_ids = [*self.windowed_event_ids, event_id]
                yield from window
                continue
            strain = self.signal_adapter.simulate(
                parameters,
                sampling_frequency=float(self.sampling_frequency.value),
                minimum_frequency=self.minimum_frequency,
                waveform_arguments=self.waveform_arguments,
                waveform_options=self.waveform_options,
                effects=self.effects,
                # Projected onto this segment's lattice, as the batched path's `output_grid` is, so the
                # chunk is added by whole samples. Placed off it, a chunk is resampled a second time,
                # and that cannot reproduce what the polarizations' band-limited interpolant puts past
                # the ends of the projected buffer.
                output_grid=grid,
            )
            # `event_id` alongside the parameters, and both survive onto a tail, so a chunk that
            # crosses a segment boundary can still be attributed to its event in the next segment.
            strain.metadata.update({"injection_parameters": dict(parameters), "event_id": event_id})
            self._batch_injections.append({"event_id": event_id, "parameters": dict(parameters)})
            self.population_index = cast(int, self.population_index) + 1
            yield strain
            if strain.start_time >= self.end_time:
                break

    def _windowed_chunks(
        self, event_id: int, parameters: Mapping[str, Any], grid: SamplingGrid
    ) -> tuple[TimeSeries, ...]:
        """The current segment's window of an event that is generated in windows, or nothing for a segment thrown away.

        A part throws away the segments it repeats from before its own (:meth:`_carry_into_part`), and a window leaves
        nothing for a later segment.
        """
        return () if self._carrying else (self._windowed_chunk(event_id, parameters, grid),)

    def _windowed_chunk(self, event_id: int, parameters: Mapping[str, Any], grid: SamplingGrid) -> TimeSeries:
        """Generate the current segment's window of an event that is generated in windows.

        The chunk covers the segment exactly, on its lattice, so it is added by whole samples and carries
        no tail. In a run with segment gaps, the part of such an event inside a gap is never generated.
        """
        start = float(getattr(self.start_time, "value", self.start_time))
        end = float(getattr(self.end_time, "value", self.end_time))
        strain = self.signal_adapter.simulate(
            parameters,
            sampling_frequency=float(self.sampling_frequency.value),
            minimum_frequency=self.minimum_frequency,
            waveform_arguments=self.waveform_arguments,
            waveform_options=self.waveform_options,
            effects=self.effects,
            output_grid=grid,
            window=(start, end),
        )
        # The producer counts the window's samples from GPS times, and at a GPS epoch near 1e9 an end that
        # float64 cannot hold exactly can round up by one sample (start + 0.2 s at 4000 Hz gives 801). Trimmed
        # by index to the segment's own count, so that sample is never carried into the next segment beside
        # the window that holds it. The count is the segment buffer's own (`segment_sample_count`), which for a
        # duration that is not a whole number of samples is not the rounded GPS interval.
        n_samples = self.segment_sample_count
        if strain.shape[1] > n_samples:
            trimmed = TimeSeries(
                np.stack([np.asarray(channel.data)[:n_samples] for channel in strain]),
                start_time=strain.start_time,
                sampling_frequency=strain.sampling_frequency,
            )
            trimmed.channels = list(strain.channels)
            trimmed.metadata = dict(strain.metadata)
            strain = trimmed
        strain.metadata.update({"injection_parameters": dict(parameters), "event_id": event_id})
        return strain

    def _require_configuration_supported(self) -> None:
        """Check the signal settings against what the chosen execution path actually reads.

        Runs before any events are consumed: ``population_index`` is checkpointed state, so failing
        after advancing it would make a resumed run skip the events this call rejected. Runs once
        per orchestrator rather than once per segment, so a warning is not repeated for every
        segment of a long run.
        """
        if self._configuration_checked or self.orchestration_config.signal is None:
            return

        from gwmock.signal.execution_support import require_execution_supports_configuration  # noqa: PLC0415

        require_execution_supports_configuration(
            self.orchestration_config.signal, self._execution_mode(), self._source_type
        )
        # Only after it passes. `retry_with_backoff` re-runs a failed batch on this same instance
        # and restores `state`, which this flag is not part of -- so setting it first would let the
        # retry sail past a configuration the first attempt refused.
        self._configuration_checked = True

    def _events_for_this_segment(self) -> tuple[list[int], list[dict[str, Any]]]:
        """Return the population events to generate for the current segment.

        Stops on :meth:`_event_starts_before_segment_end`, the same boundary the per-event loop
        applies. That matters for resume: ``population_index`` is checkpointed state, so a run
        switched between modes must not skip or repeat events.

        Events the walk *steps over* -- those :meth:`_event_ended_before_segment_start` reports as
        finished -- are consumed without being returned, so the count of events generated is not
        the distance the index must advance. The walk records that distance in
        ``_traversed_this_batch`` for :meth:`_commit_consumed_events`, which still does the
        advancing once generation has succeeded. The single exception is a batch in which
        *everything* was skipped: it advances here, because the caller returns early on an empty
        batch and never reaches the commit.

        One difference, stated rather than glossed: the per-event loop also breaks when a *generated*
        strain starts at or after ``end_time``, a condition that cannot be evaluated before
        generating. With the boundary now taken from the waveform's predicted start, reaching it
        requires the prediction to disagree with the buffer generation actually produces -- the two
        come from the same backend helpers, so the bundled waveforms do not reach it. This helper
        remains the weaker of the two rules where they could differ.

        Returns:
            The population indices and their parameter mappings, in consumption order -- which is
            :meth:`_placement_order`, so the indices need not be ascending.
        """
        event_ids: list[int] = []
        events: list[dict[str, Any]] = []

        # Read without advancing. `population_index` is checkpointed, and everything after this --
        # transposing to a struct-of-arrays, canonicalising, generating -- can still fail. Advancing
        # here would let a caller observe a consumed index after an exception, so the commit happens
        # in `_commit_consumed_events` once generation has succeeded. The CLI's retry wrapper
        # restores pre-batch state, so this is about direct library callers rather than the runner.
        order = self._placement_order()
        position = int(self.population_index)
        skipped = 0
        excluded_by_gap = 0
        while position < len(order):
            event_id = int(order[position])
            parameters = dict(self._population_events[event_id])
            if self._carrying and not self._event_starts_before_segment_end(parameters):
                break  # before the gap: the part's own first segment records the events inside it
            gap = self._gap_excluding_event(parameters)
            if gap is not None:
                # Counted apart from the skips below because the reason differs: this event is not
                # behind the segment, it is in a hole the run writes no frame for. One message per
                # reason, so neither is reported under the other's explanation.
                self._record_gap_excluded_event(event_id, parameters, gap)
                excluded_by_gap += 1
                skipped += 1
                position += 1
                continue
            if self._event_ended_before_segment_start(parameters):
                skipped += 1
                position += 1
                continue
            if not self._event_starts_before_segment_end(parameters):
                break
            event_ids.append(event_id)
            events.append(parameters)
            position += 1

        if skipped - excluded_by_gap:
            logger.info(
                "Skipped %d event(s) whose waveform ends before this segment starts; they belong "
                "to no segment this run writes.",
                skipped - excluded_by_gap,
            )

        # How far the walk got, which is what consumption has to advance by -- not the number of
        # events generated. Skipped and claimed events interleave: consumption is ordered by
        # waveform *start* while skipping is decided by waveform *end*, so a long event starting
        # early and overlapping the segment can be followed by a short one that starts later and
        # already finished. Advancing by the skip count alone would leave the index pointing past a
        # claimed event that had not been generated yet, and a direct caller retrying after a
        # generation failure would never generate it -- silently dropping a real event, which is
        # worse than the wasted work this change removes.
        self._traversed_this_batch = position - int(self.population_index)

        # The all-skipped batch is the one case that must advance here. Nothing can fail for events
        # that are never generated, and `_simulate_batched_segment` returns early on an empty
        # batch, so the commit never runs -- the next segment would reconsider the same events, and
        # every segment after it too.
        if not event_ids and skipped:
            self.population_index = cast(int, self.population_index) + skipped
            self._traversed_this_batch = 0
        return event_ids, events

    def _commit_consumed_events(self, event_ids: list[int]) -> None:
        """Advance the checkpointed index past events whose generation succeeded.

        Advances by *count*, not to ``max(event_ids) + 1``: the ids are catalogue positions and
        consumption follows :meth:`_placement_order`, so they need not be contiguous or ascending.

        The count is how far the walk *traversed*, not how many events it generated. Those differ
        once events can be skipped: a skipped event sitting between two claimed ones is consumed
        without being generated, and advancing by the generated count alone would leave the index
        short, so the next segment would re-walk -- and re-generate -- events already written.
        ``_traversed_this_batch`` is set by :meth:`_events_for_this_segment` and falls back to the
        generated count for any caller that commits without having walked.

        Args:
            event_ids: Catalogue positions of the events this batch generated.
        """
        if event_ids:
            traversed = self._traversed_this_batch
            advance = len(event_ids) if traversed is None else traversed
            self.population_index = cast(int, self.population_index) + advance
        self._traversed_this_batch = None

    def _segment_injections(self) -> list[dict[str, Any]]:
        """Return one record per signal present in the segment just built.

        Not the same list as ``_batch_injections``, and the difference is the whole point of
        `gwmock/per-event-provenance-on-segments`: that list holds what this batch *generated*, while
        a segment also contains the continuing part of any signal generated earlier. A 1.6+1.4
        binary from 30 Hz runs about 48 s, so across 32 s segments it appears in three frames and
        only one of them generated it -- and the frame holding the merger, the loudest part, was not
        that one.

        Ordered generated-first so the common case reads as it did before, then the carried ones.
        Deduplicated on ``event_id``, because a multi-detector batch emits one chunk per detector
        carrying the same record.

        Returns:
            Injection records for this segment, generated and carried alike.
        """
        from gwmock.mixin.time_series import _merge_injection_records  # noqa: PLC0415

        return _merge_injection_records(self._batch_injections, getattr(self, "carried_injections", []))

    def _require_batched_population_columns(self) -> None:
        """Refuse, once and before anything is generated, a population column the batched path ignores.

        The batched entry point reads a fixed set of parameters and ignores every other column
        without complaint, so a misspelt spin column would vanish there as it once did on the
        per-event path. The same rule applies as there -- see
        :mod:`gwmock.signal.population_columns` -- and checks the whole catalogue at once, which is
        possible here because the columns are known before the first segment.
        """
        if self._batched_population_columns_checked or not self._population_events:
            return
        from gwmock.signal.device_chunks import (  # noqa: PLC0415
            BATCHED_BACKEND_ARGUMENTS,
            BATCHED_PARAMETERS,
            canonicalise_parameters,
        )
        from gwmock.signal.population_columns import require_population_columns_read  # noqa: PLC0415

        # Checked as the device sees each event: the population merged with the fixed waveform
        # arguments, so the waveform's own copy of a value given there counts.
        fixed = {key: value for key, value in self.waveform_arguments.items() if key not in BATCHED_BACKEND_ARGUMENTS}
        events = [{**fixed, **dict(event)} for event in self._population_events]
        columns = set().union(*(canonicalise_parameters(dict(event)) for event in self._population_events))
        signal_config = self.orchestration_config.signal
        require_population_columns_read(
            columns - BATCHED_PARAMETERS,
            ignored=getattr(signal_config, "ignored_population_columns", ()) or (),
            reader="the batched path (execution: batched)",
            events=events,
            reference_frequency=(
                self._configured_reference_frequency()
                if self._configured_reference_frequency() is not None
                else float(self.minimum_frequency)
            ),
        )
        self._batched_population_columns_checked = True

    def _simulate_batched_segment(self) -> TimeSeriesList:
        """Generate this segment's events together, through gwmock-signal's batched path.

        The device produces one buffer per event, aligned to this segment's sample lattice, and
        gwmock's own assembler places them. Chunks stay per-event so ``inject_from_list`` keeps
        handling spill-over into later segments and provenance stays per-injection -- the batched
        path is a different way to *generate*, not a different way to assemble.

        Returns:
            One chunk per event, ready for injection, or an empty list if the segment has no events.
        """
        from gwmock_signal import SamplingGrid, simulate_cbc_batch  # noqa: PLC0415

        from gwmock.signal.device_chunks import (  # noqa: PLC0415
            BATCHED_BACKEND_ARGUMENTS,
            batched_strain_to_chunks,
            canonicalise_parameters,
            require_batched_parameters_supported,
        )

        # The per-key waveform-arguments check is separate from the whole-config one run by
        # `_require_configuration_supported`: that field *is* honoured, but only for the canonical
        # parameters the batched entry point reads.
        waveform_backend = self._batched_waveform_backend()
        require_batched_parameters_supported(canonicalise_parameters(dict(self.waveform_arguments)))
        self._require_batched_population_columns()

        event_ids, events = self._events_for_this_segment()
        self._batch_injections = []
        if not events:
            return TimeSeriesList()
        # Backend options are excluded: they went to the constructor in `_batched_waveform_backend`,
        # and leaving them here too would hand `simulate_cbc_batch` a key it does not read.
        fixed_arguments = {
            key: value for key, value in self.waveform_arguments.items() if key not in BATCHED_BACKEND_ARGUMENTS
        }
        parameters = canonicalise_parameters({**fixed_arguments, **SignalAdapter.events_to_struct_of_arrays(events)})
        sampling_frequency = float(self.sampling_frequency.value)

        # The grid is this segment's own lattice, so every buffer starts on a sample of it and
        # injection is an integer-offset add rather than a resample.
        grid = SamplingGrid(float(getattr(self.start_time, "value", self.start_time)), sampling_frequency)

        batch = simulate_cbc_batch(
            self.signal_adapter.device_approximant(),
            list(self._signal_network.detector_names),
            sampling_frequency=sampling_frequency,
            minimum_frequency=self.minimum_frequency,
            parameters=parameters,
            backend=waveform_backend,
            effects=self.effects,
            output_grid=grid,
        )

        chunks = batched_strain_to_chunks(batch, expected_detector_names=tuple(self.detectors))

        # Generation succeeded, so these events are now genuinely consumed.
        self._commit_consumed_events(event_ids)
        # Provenance records what the *catalogue* said, not the canonicalised and merged mapping
        # handed to the device, so the two execution modes describe an injection the same way. The
        # per-event path records `dict(parameters)` straight from the population.
        self._batch_injections = [
            {"event_id": int(event_id), "parameters": dict(event)}
            for event_id, event in zip(event_ids, events, strict=True)
        ]
        for chunk, record in zip(chunks, self._batch_injections, strict=True):
            chunk.metadata.update({"injection_parameters": dict(record["parameters"]), "event_id": record["event_id"]})
        return chunks

    def _simulate_continuous_wave_segment(self) -> TimeSeriesList:
        """Sum every pulsar in the catalogue into one chunk spanning this segment.

        Every source contributes to every segment, so this walks the whole catalogue each time and
        leaves ``population_index`` alone -- advancing it would drop pulsars from later segments.
        Each call adds to the running total by passing the previous result back as the background,
        which is how the backend composes sources.

        Returns:
            A single chunk covering the segment, or an empty list if there are no pulsars.
        """
        if self.signal_adapter is None or not self._population_events:
            return TimeSeriesList()

        n_samples = self.segment_sample_count
        epoch = float(self.start_time.value)
        sampling_frequency = float(self.sampling_frequency.value)
        total = {
            detector: ChannelSeries(
                np.zeros(n_samples, dtype=float),
                t0=epoch,
                sample_rate=sampling_frequency,
                unit="strain",
            )
            for detector in self.signal_adapter.detector_names
        }

        strain = None
        self._batch_injections = []
        for source_id, source in enumerate(self._population_events):
            parameters = {**self.waveform_arguments, **dict(source)}
            strain = self.signal_adapter.simulate(
                parameters,
                sampling_frequency=sampling_frequency,
                minimum_frequency=self.minimum_frequency,
                waveform_options=self.waveform_options,
                background=total,
                effects=self.effects,
            )
            # Feed the running total back in, so the next pulsar adds to it rather than to zeros.
            total = {
                detector: ChannelSeries(
                    np.asarray(strain[index], dtype=float),
                    t0=epoch,
                    sample_rate=sampling_frequency,
                    unit="strain",
                )
                for index, detector in enumerate(self.signal_adapter.detector_names)
            }
            # Recorded for every segment, not once: a continuous wave is present in all of them, so
            # attributing it to one frame the way a transient is attributed would be wrong.
            #
            # This used to be undone downstream: `update_signal_index` assigned rather than
            # merged, so the id fast path kept only the last frame written for each pulsar and
            # `gwmock find-signal --id N` named one frame where a continuous wave is in all of
            # them. The index now accumulates per batch, so appending here is what it looks like.
            self._batch_injections.append({"event_id": source_id, "parameters": dict(source)})

        total_strain = cast(TimeSeries, strain)  # there is a source
        total_strain.metadata.update({"continuous_wave_sources": len(self._population_events)})
        return TimeSeriesList([total_strain])

    def _simulate_stationary_signal_segment(self) -> TimeSeriesList:
        """Generate one stationary signal chunk spanning the active segment."""
        if self.signal_adapter is None:
            return TimeSeriesList()
        # A stationary (e.g. SGWB) segment has no discrete source events.
        self._batch_injections = []
        segment_seed = self._signal_segment_seed()
        self.signal_adapter.set_seed(segment_seed)
        n_samples = self.segment_sample_count
        background = {
            detector: ChannelSeries(
                np.zeros(n_samples, dtype=float),
                t0=float(self.start_time.value),
                sample_rate=float(self.sampling_frequency.value),
                unit="strain",
            )
            for detector in self.signal_adapter.detector_names
        }
        parameters = {**self.waveform_arguments, **self.signal_parameters}
        strain = self.signal_adapter.simulate(
            parameters,
            sampling_frequency=float(self.sampling_frequency.value),
            minimum_frequency=self.minimum_frequency,
            waveform_options=self.waveform_options,
            background=background,
            effects=self.effects,
        )
        strain.metadata.update({"signal_parameters": dict(parameters), "segment_seed": segment_seed})
        return TimeSeriesList([strain])
