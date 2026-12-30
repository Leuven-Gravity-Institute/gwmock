"""Which events belong to a segment: when their waveforms start and end, and how a stream is split into parts."""

from __future__ import annotations

import hashlib
import json
import logging
from bisect import bisect_left, bisect_right
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import accumulate, repeat
from typing import Any, cast

import numpy as np
from astropy.units import Quantity

from gwmock.cli.orchestration.base import _RIPPLE_UNAVAILABLE, OrchestrationBase
from gwmock.cli.utils.config import SignalConfig
from gwmock.cli.utils.parts import more_parts_than_segments
from gwmock.mixin.time_series import TimeSeriesMixin
from gwmock.utils.errors import DeterministicRefusalError, wraps_transient_failure

logger = logging.getLogger("gwmock")


def _placement_refusal(edge: str, parameters: Mapping[str, Any], cause: Exception) -> DeterministicRefusalError:
    """Return the error a failed placement query is raised as: the simulator's message, marked final.

    A placement query is arithmetic over the event's parameters and the configuration, so a retry of
    the batch would ask the same question and get the same refusal.

    Args:
        edge: ``"starts"`` or ``"ends"``, the side of the waveform the query sizes.
        parameters: The event's source parameters.
        cause: What the simulator raised.

    Returns:
        The refusal, carrying the simulator's message and a note naming the event.
    """
    refusal = DeterministicRefusalError(f"{type(cause).__name__}: {cause}")
    refusal.add_note(_placement_query_note(edge, parameters))
    return refusal


def _raise_placement_failure(edge: str, parameters: Mapping[str, Any], error: Exception) -> None:
    """Classify a failed placement query, as generation and the noise stream opening classify theirs.

    Every path notes the event the query was asked about. A refusal is raised as it is, and an error
    raised from an I/O failure stays retryable; the remaining ``ValueError`` or ``TypeError`` is the
    simulator refusing the event, and is raised as a :class:`DeterministicRefusalError`. Any other
    type -- a ``RuntimeError``, an ``ImportError``, an ``OSError`` -- is returned to the caller to
    re-raise unchanged.

    Args:
        edge: ``"starts"`` or ``"ends"``, the side of the waveform the query sizes.
        parameters: The event's source parameters.
        error: What the query raised.

    Raises:
        DeterministicRefusalError: For a ``ValueError`` or ``TypeError`` not raised from an I/O
            failure.
    """
    error.add_note(_placement_query_note(edge, parameters))
    if isinstance(error, DeterministicRefusalError) or wraps_transient_failure(error):
        return
    if isinstance(error, (ValueError, TypeError)):
        raise _placement_refusal(edge, parameters, error) from error


def _placement_query_note(edge: str, parameters: Mapping[str, Any]) -> str:
    """Return the note added to a failed placement query, naming the event it was asked about.

    Args:
        edge: ``"starts"`` or ``"ends"``, the side of the waveform the query sizes.
        parameters: The event's source parameters.

    Returns:
        One sentence for :meth:`BaseException.add_note`.
    """
    return (
        f"gwmock asked the signal simulator where the waveform of the event with "
        f"coa_time={parameters.get('coa_time')!r} {edge}, to place it in a segment, and the "
        "simulator refused. The run stops rather than guess a placement that could crop the signal."
    )


@dataclass(frozen=True, slots=True)
class PartPlan:
    """What one part of a split signal stream generates: the segments from one index up to another.

    Attributes:
        events: Catalogue positions of the events that reach the part, in the order they are consumed.
        first_segment: Index of the first segment the part writes.
        next_first_segment: Index of the first segment the next part writes, or the run's number of
            segments for the last part.
        carry_from: Index of the segment from which the part repeats what the unsplit run carries into
            ``first_segment`` (:meth:`AdapterOrchestrator._carry_into_part`); ``first_segment`` if nothing.
        split_sha256: Digest of the segments of every part: equal for parts of one split only.
    """

    events: tuple[int, ...]
    first_segment: int
    next_first_segment: int
    carry_from: int
    split_sha256: str


class EventPlacement(OrchestrationBase):
    """Places the events of the catalogue on the segments of the run, and the segments on its parts."""

    _placement_order_cache: tuple[int, ...] | None
    _part_plan_cache: PartPlan | None
    _pre_coalescence_query_failures: set[str]
    _post_coalescence_query_failures: set[str]
    _empty_span_checked: bool

    def _needs_window(self, event_id: int, parameters: Mapping[str, Any]) -> bool:
        """Return whether the signal adapter generates this event one segment at a time (see ``windowed_event_ids``).

        The adapter is told how long a segment is, so it can also choose windows for an event of hours, which it could
        generate whole at a higher cost.

        Without Earth rotation an event is always generated whole: the antenna pattern is fixed, so a buffer of
        any length is projected in one call, and a window is projected with Earth rotation only. The adapter is then
        asked only whether the event is too long to generate whole. One it would window, or raises about, is reported
        (:meth:`_warn_whole_long_event`), since its whole buffer may be too large to generate.

        Raises:
            DeterministicRefusalError: If the adapter refuses the event: one too long to generate whole, of a
                model that cannot be generated in windows, fails every retry the same way.
        """
        query = getattr(self.signal_adapter, "needs_window", None)
        if query is None:
            return False
        try:
            needs_window = bool(
                query(
                    parameters,
                    sampling_frequency=float(self.sampling_frequency.value),
                    minimum_frequency=self.minimum_frequency,
                    waveform_arguments=self._placement_waveform_arguments(),
                    waveform_options=self.waveform_options,
                    window_duration=float(self.duration.value) if self.effects.earth_rotation else None,
                )
            )
        except Exception as exc:
            if not self.effects.earth_rotation:
                # Generated whole whatever the adapter says, as before it was asked. A backend says an event is
                # too long to generate whole, of a model it cannot window, by raising: that is reported too, with
                # its reason, which names what would let the event be windowed.
                self._warn_whole_long_event(event_id, parameters, reason=f"{type(exc).__name__}: {exc}")
                return False
            if isinstance(exc, (ValueError, TypeError)):
                raise DeterministicRefusalError(f"{type(exc).__name__}: {exc}") from exc
            raise
        if needs_window and not self.effects.earth_rotation:
            self._warn_whole_long_event(event_id, parameters)
            return False
        return needs_window

    def _warn_whole_long_event(self, event_id: int, parameters: Mapping[str, Any], reason: str | None = None) -> None:
        """Warn that an event the adapter would window, or refused to window, is generated whole without Earth rotation.

        Its buffer is generated and projected in one call, which for an event lasting days is billions of samples
        per polarization. The event is still generated: one modestly over the limit fits in memory, and the
        warning changes nothing in the output.

        Args:
            event_id: The event's catalogue position.
            parameters: The event's source parameters.
            reason: The adapter's error when it raised instead of answering, or None when it said the event needs
                a window.
        """
        lead = self._pre_coalescence_duration(parameters)
        tail = self._post_coalescence_duration(parameters)
        sampling_frequency = float(self.sampling_frequency.value)
        if lead is None or tail is None:
            length = "of unknown length"
        else:
            duration = float(lead) + float(tail)
            length = (
                f"{duration:.6g} s long ({duration * sampling_frequency:.3g} samples per polarization at "
                f"{sampling_frequency:g} Hz)"
            )
        if reason is None:
            logger.warning(
                "Event %d (coa_time %s) is longer than the signal backend projects in one piece: its waveform "
                "buffer is %s. With effects: earth-rotation off it is generated whole, in one projection, which "
                "may not fit in memory. Set orchestration.signal.effects.earth-rotation: true to generate it one "
                "segment at a time.",
                event_id,
                parameters.get("coa_time"),
                length,
            )
        else:
            logger.warning(
                "Event %d (coa_time %s): the signal backend did not say whether it can be generated whole (%s). Its "
                "waveform buffer is %s. With effects: earth-rotation off it is generated whole, in one projection, "
                "which for a buffer longer than the backend projects in one piece may not fit in memory; a time "
                "window needs orchestration.signal.effects.earth-rotation: true and what the backend's message asks.",
                event_id,
                parameters.get("coa_time"),
                reason,
                length,
            )

    def _event_continues_past_segment_end(self, parameters: Mapping[str, Any]) -> bool:
        """Return whether this event's waveform has samples after the current segment ends.

        An unknown tail continues: the event is then generated for one segment more than it reaches, which
        costs a window of zeros and never drops signal.
        """
        tail = self._post_coalescence_duration(parameters)
        end_time_value = float(getattr(self.end_time, "value", self.end_time))
        return tail is None or float(parameters["coa_time"]) + float(tail) >= end_time_value

    def _warn_if_no_event_reaches_the_run(self) -> None:
        """Warn, once per orchestrator, when no event of the population reaches the requested span.

        A run whose span misses every event writes signal files holding only zeros and otherwise
        looks like a success -- the usual cause is shortening ``duration`` without moving
        ``start-time`` to bracket an event. The warning names the span and the nearest event, so
        the fix is obvious. It is a warning rather than an error, because a span with no events is
        also what a long population sliced into per-day jobs legitimately produces for a quiet day.

        An event reaches the span when its waveform does: its coalescence time lies in it, or its
        inspiral (``coa_time - lead``) or tail (``coa_time + tail``) crosses into it. Only the
        nearest event on each side is queried, so the check costs two queries however long the
        catalogue is. An unknown lead or tail counts as zero here, which is how placement treats an
        unknown lead too.
        """
        if self._empty_span_checked:
            return
        self._empty_span_checked = True
        coa_times = sorted(
            float(event["coa_time"]) for event in self._population_events if event.get("coa_time") is not None
        )
        if not coa_times or len(coa_times) != len(self._population_events):
            # No catalogue, or sources without a coalescence time, which belong to every segment.
            return
        layout = self.segment_layout
        run_start, run_end = layout.start_time, layout.end_time
        before = [coa for coa in coa_times if coa < run_start]
        after = [coa for coa in coa_times if coa >= run_end]
        if len(before) + len(after) < len(coa_times):
            return
        events_by_coa = {float(event["coa_time"]): event for event in self._population_events}
        if after:
            lead = self._pre_coalescence_duration(events_by_coa[after[0]]) or 0.0
            if after[0] - float(lead) < run_end:
                return
        if before:
            tail = self._post_coalescence_duration(events_by_coa[before[-1]]) or 0.0
            if before[-1] + float(tail) > run_start:
                return
        nearest = min(
            [*before[-1:], *after[:1]],
            key=lambda coa: run_start - coa if coa < run_start else coa - run_end,
        )
        logger.warning(
            "No event of the population (%d event(s)) reaches the requested span [%s, %s): the "
            "nearest coalescence time is %s. The signal output of this run will hold only zeros. To "
            "shorten a run, move start-time so that the span brackets an event.",
            len(coa_times),
            run_start,
            run_end,
            nearest,
        )

    def _placement_waveform_arguments(self) -> dict[str, Any]:
        """Return the fixed waveform arguments the placement queries should be given.

        The batched path hands the keys in ``BATCHED_BACKEND_ARGUMENTS`` (``f_ref``) to the backend
        constructor rather than to each waveform call, so they are left out of the mapping the
        per-event queries see; passing them would make the backend refuse a setting the batched
        path does apply.

        Returns:
            ``waveform_arguments``, less the backend-constructor keys in batched execution.
        """
        if self._execution_mode() != "batched":
            return self.waveform_arguments
        from gwmock.signal.device_chunks import BATCHED_BACKEND_ARGUMENTS  # noqa: PLC0415

        return {key: value for key, value in self.waveform_arguments.items() if key not in BATCHED_BACKEND_ARGUMENTS}

    def _placement_order(self) -> tuple[int, ...]:
        """Return catalogue positions ordered by when each event's waveform starts.

        The loops consume the catalogue in order and stop at the first event that does not belong to
        the current segment. That is only sound if "belongs" is a prefix property, and under the
        waveform-start rule it is not for a ``coa_time``-sorted catalogue: the lead varies with the
        source, roughly 3 s for a heavy binary black hole against ~100 s for a binary neutron star at
        a low cutoff. So a long-lead event can sit *after* a short-lead one whose waveform start has
        already crossed the boundary::

            segment [100, 116):
              coa=117 lead=10 -> start 107   belongs
              coa=118 lead= 1 -> start 117   stops the walk
              coa=119 lead=20 -> start  99   belongs, but is never reached

        The third event would then be generated a segment late and cropped -- the very loss this rule
        exists to prevent, reintroduced by catalogue ordering alone. Sorting by the placement key
        makes the prefix property hold again, which keeps ``population_index`` meaning "every event
        before this one is consumed" -- the invariant resume depends on.

        Stable, so events sharing a start keep their catalogue order, and events with no ``coa_time``
        sort first because they belong to every segment. The key is ``coa_time - lead``, with the lead
        taken as zero when unknown, matching the fallback in
        :meth:`_event_starts_before_segment_end`.

        Computed once. It costs one query per event, which is arithmetic over the conditioning
        settings rather than a generation -- orders of magnitude below the cost of generating the same
        event, which the run is about to pay anyway.

        Returns:
            Catalogue positions in consumption order.
        """
        if self.part is not None:
            return self._part_plan().events
        return self._full_placement_order()

    def _full_placement_order(self) -> tuple[int, ...]:
        """The placement order of the whole catalogue, whichever part of the run this is."""
        if self._placement_order_cache is None:
            self._placement_order_cache = tuple(sorted(range(len(self._population_events)), key=self._placement_key))
        return self._placement_order_cache

    def _part_plan(self) -> PartPlan:
        """The segments of this part, and the events that reach them.

        The run's segments are cut into ``count`` blocks of consecutive segments that hold about the same length of
        signal (:meth:`_part_bounds`), so every segment is written by one part. An event that reaches several parts
        belongs to all of them: each generates its windows of a signal generated a segment at a time, and one
        generated whole is generated again.

        Every part works this out from the whole catalogue, so all of them agree without talking to each other.
        """
        if self._part_plan_cache is not None:
            return self._part_plan_cache
        if self.part is None:
            raise ValueError("this run is not a part of a split stream")
        layout = self.segment_layout
        index = self.part.index
        epochs = self._written_epochs()
        starts: list[float] | None = None
        order: tuple[int, ...] = tuple(range(len(self._population_events)))
        if self._source_type != "cw":  # whose sources are present in every segment
            order = self._full_placement_order()
            starts = [self._placement_key(position) for position in order]
        bounds = self._part_bounds(order, starts, epochs)
        first, following = bounds[index - 1 : index + 1]
        carry_from = first
        if starts is not None:
            # What has ended with the segment before is not carried into this part.
            begin = layout.start_time if first == 0 else epochs[first - 1] + layout.duration
            end = epochs[following - 1] + layout.duration
            reaching = [
                (position, start)
                for position, start in zip(order, starts, strict=True)
                if start < end and not self._event_ended_before(self._population_events[position], begin)
            ]
            order = tuple(position for position, _ in reaching)
            if first > 0:
                carry_from = self._first_carried(reaching, epochs, first)
        self._part_plan_cache = PartPlan(
            events=order,
            first_segment=first,
            next_first_segment=following,
            carry_from=carry_from,
            split_sha256=hashlib.sha256(json.dumps(["segments", bounds]).encode()).hexdigest(),
        )
        return self._part_plan_cache

    def _first_carried(self, reaching: Sequence[tuple[int, float]], epochs: Sequence[float], first: int) -> int:
        """The segment from which to repeat the unsplit run, for a part that begins at segment *first*.

        That is where the unsplit run generates the earliest signal, of those generated whole, that lasts into the
        part. Signals generated a segment at a time are only noted, for which the segment before the part does.

        Args:
            reaching: The catalogue position and start of each event that reaches the part, in order of start.
            epochs: The start of every segment of the run.
            first: The part's first segment.

        Returns:
            The segment's index, or *first* if no signal is under way when the part begins.
        """
        duration = self.segment_layout.duration
        ends = [epoch + duration for epoch in epochs[:first]]
        carried = [(position, start) for position, start in reaching if start < ends[-1]]
        if not carried:
            return first
        windowed = self._execution_mode() == "per-event" and self.effects.earth_rotation
        for position, start in carried:
            if not (windowed and self._needs_window(position, self._population_events[position])):
                # The rule that claims an event for a segment: the first one ending after the event starts.
                return bisect_right(ends, start)
        return first - 1

    def _part_bounds(self, order: Sequence[int], starts: Sequence[float] | None, epochs: Sequence[float]) -> list[int]:
        """The first segment of every part, and the number of segments at the end.

        The time a segment takes to generate grows with the signal inside it, and a run can begin with days of signal
        under way or hold hours without any. The bounds are therefore placed on the running total of the seconds of
        signal inside the segments, each segment counted with its own duration besides, for the work of writing it.
        Each bound is the one nearest to its share, so a part exceeds the mean by at most the largest segment. The
        totals are rounded, so that a last bit does not settle a tie differently in each part.

        Where a length is unknown, and for continuous waves, the parts have equal numbers of segments.

        Args:
            order: Catalogue positions of the events.
            starts: When the signal of each of them starts, or None for continuous waves.
            epochs: The start of every segment of the run.

        Returns:
            One more bound than there are parts, always rising.

        Raises:
            DeterministicRefusalError: If there are more parts than segments.
        """
        count = cast(Any, self.part).count
        n_segments = len(epochs)
        if count > n_segments:
            raise DeterministicRefusalError(more_parts_than_segments(count, n_segments))
        equal = [index * n_segments // count for index in range(count + 1)]
        if starts is None:
            return equal
        tails = [self._post_coalescence_duration(self._population_events[position]) for position in order]
        times = [self._population_events[position].get("coa_time") for position in order]
        if None in tails or None in times:
            return equal
        begins = np.array(starts, dtype=float)
        lengths = np.maximum(np.array(times, dtype=float) + np.array(tails, dtype=float) - begins, 0.0)
        duration = self.segment_layout.duration

        def signal_before(gps_time: float) -> float:
            return float(np.clip(gps_time - begins, 0.0, lengths).sum())

        inside = (signal_before(epoch + duration) - signal_before(epoch) for epoch in epochs)
        costs = list(accumulate((duration + signal for signal in inside), initial=0.0))
        total = [round(cost / costs[-1] * 2**30) for cost in costs]
        bounds = [0]
        for index in range(1, count):
            share = index * total[-1]  # both sides times the number of parts
            after = bisect_left(total, share, key=lambda cost: cost * count)
            nearest = after - 1 if share - total[after - 1] * count < total[after] * count - share else after
            # Every part has a segment, also where one segment holds the share of several.
            bounds.append(min(max(nearest, bounds[-1] + 1), n_segments - (count - index)))
        return [*bounds, n_segments]

    def _carry_into_part(self) -> None:
        """Bring a part that has not begun to the state in which the unsplit run reaches its first segment.

        The segments from ``PartPlan.carry_from`` on are repeated with the events that last into the part, and
        thrown away: what they leave is the carried tails and the list of events generated a segment at a time.
        The part's frames are then the unsplit run's, to the last bit where events are generated one by one.
        """
        plan = self._part_plan()
        begun = self.population_index or self.windowed_event_ids or self.cached_data_chunks
        if self.counter != plan.first_segment or plan.carry_from == plan.first_segment or begun:
            return
        epochs = self._written_epochs()
        logger.info("Generating the signals that are under way when this part begins.")
        self._carrying = True
        try:
            for segment in range(plan.carry_from, plan.first_segment):
                self.counter, self.start_time = segment, Quantity(epochs[segment], unit="s")
                TimeSeriesMixin.simulate(self)
        finally:
            self._carrying = False
            self.counter = plan.first_segment
            self.start_time = Quantity(epochs[plan.first_segment], unit="s")

    def _written_epochs(self) -> list[float]:
        """The start time of every segment, added up as ``update_state`` does.

        With a duration such as 0.2 s, ``segment_layout.epoch`` differs from these in the last bits. A part must
        claim the same events for the same segments, and name its frames the same, as the unsplit run.
        """
        layout = self.segment_layout
        return list(accumulate(repeat(layout.stride, layout.count - 1), initial=layout.start_time))

    def begin_part(self) -> int:
        """Move a fresh run of a part to the first segment it writes.

        Returns:
            That segment's index.
        """
        first = self._part_plan().first_segment
        self.counter = first
        self.start_time = Quantity(self._written_epochs()[first], unit="s")
        return first

    def part_ends_with(self, segment_index: int) -> bool:
        """Whether *segment_index*, the segment last generated, is the part's last."""
        return segment_index + 1 >= self._part_plan().next_first_segment

    def part_record(self) -> dict[str, Any] | None:
        """What a metadata record says about the part, for the merge to check the set of parts by.

        Read after the batch's segment is generated. None for a run that is not a part.
        """
        if self.part is None:
            return None
        plan = self._part_plan()
        segment = int(self.counter)
        return {
            "index": self.part.index,
            "count": self.part.count,
            "n_events": len(plan.events),
            "segment": segment,
            "first_segment": plan.first_segment,
            "last": self.part_ends_with(segment),
            "population_sha256": self.events_digest,
            "split_sha256": plan.split_sha256,
            "file_name": cast(SignalConfig, self.orchestration_config.signal).output.file_name,
        }

    def _placement_key(self, position: int) -> float:
        """Return the time the event at *position* starts, for ordering consumption.

        Args:
            position: Index into the catalogue as loaded.

        Returns:
            The waveform's start time, or ``-inf`` for an event with no coalescence time, which
            belongs to every segment and so must never delay one.
        """
        parameters = self._population_events[position]
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return float("-inf")
        lead = self._pre_coalescence_duration(parameters)
        return float(coa_time) if lead is None else float(coa_time) - float(lead)

    def _event_starts_before_segment_end(self, parameters: Mapping[str, Any]) -> bool:
        """Return whether this event's *waveform* begins before the current segment ends.

        The segment boundary rule, in one place because two loops apply it -- the per-event loop and
        :meth:`_events_for_this_segment` -- and a run that switches between execution modes mid-way
        must not skip or repeat an event because the two disagreed.

        The rule is the waveform's start, not ``coa_time``. A compact binary's buffer begins seconds
        before coalescence, so an event whose ``coa_time`` lands just past a boundary has content
        belonging to the segment before it. Claiming that event by ``coa_time`` puts its buffer start
        outside the claiming segment, where injection crops it and it is gone: the earlier segments
        are already written. Claiming it by its start instead places the whole waveform, and the
        forward overflow already carried between segments delivers the rest.

        ``None`` from the query means *unknown*, and unknown falls back to the ``coa_time`` rule --
        the previous behaviour, whose loss is reported by
        :meth:`~gwmock.data.time_series.time_series.TimeSeries._report_content_before_segment`.
        Treating unknown as zero would be the same fallback while looking like an answer.

        The query is arithmetic over the conditioning settings rather than a generation, so it is
        cheap enough to ask per candidate event; it is not cached, and the cost is one query per
        event plus one per segment for the event that ends it.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Whether the event belongs to this segment. Events without a ``coa_time`` always do,
            which is how non-coalescing sources reach the loop unchanged.
        """
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return True
        end_time_value = float(getattr(self.end_time, "value", self.end_time))
        lead = self._pre_coalescence_duration(parameters)
        start_time_value = float(coa_time) if lead is None else float(coa_time) - float(lead)
        return start_time_value < end_time_value

    def _placement_backend_can_answer(self) -> bool:
        """Whether the tail query describes the buffer this run will actually generate.

        A batched config with no ``waveform-backend`` needs ripple, because that is what it
        generates with. When ripple is missing the adapter is left on the default library, whose
        tail is shorter than ripple's at some masses and cutoffs -- so *acting* on that answer can
        skip an event ripple would still be producing.

        Only the skip is dangerous, so only the skip is withheld: the tail reports *unknown*, which
        by this module's standing rule claims the event rather than dropping it. The batch is then
        non-empty, generation runs, and ripple's own install error surfaces where it belongs.
        Refusing to answer at all was tried and was too broad -- it made every batched unit test and
        every construct-and-inspect caller raise, in an environment where nothing was going to
        generate anyway.

        Returns:
            Whether the answering backend is the one that will generate.
        """
        return self._substituted_waveform_backend != _RIPPLE_UNAVAILABLE

    def _event_ended_before_segment_start(self, parameters: Mapping[str, Any]) -> bool:
        """Return whether this event's waveform has finished before the current segment begins.

        The lower bound, and the reason it exists: :meth:`_event_starts_before_segment_end` is
        one-sided. In a sequential run that is invisible, because the earlier segments have already
        consumed the earlier events. In a run whose ``start-time`` is later than its population's
        first event -- resuming a campaign mid-catalogue, or slicing a long population into per-day
        jobs -- nothing has consumed them, every one satisfies the upper bound, and the first
        segment claims the whole back catalogue. Measured on the shipped ET config: 126 events
        batched for a segment containing 13, refused by the preflight at an estimated 12.5 GiB.

        **This must not be folded into the upper-bound predicate.** Both loops ``break`` on the
        first event that does not belong, and ``population_index`` means "every event before this
        one is consumed". An early event answering "does not belong" would stop the walk at
        position 0, consume nothing, and repeat that on every following segment -- the run would
        stall permanently, which is worse than the over-batching being fixed. A finished event is
        *stepped over and consumed*, which is what the callers do with this answer.

        ``None`` means *unknown*, and unknown claims the event. The tail is a fixed fraction of the
        buffer rather than a physical ringdown -- 0.4 s for a 4 s binary-black-hole buffer, 25.6 s
        for a 256 s binary-neutron-star one -- so an event coalescing seconds before the segment
        may still be producing signal inside it. Reading an unknown tail as zero would conclude
        every such event finished at ``coa_time`` and discard it, silently and for a whole backend
        at a time; claiming it merely generates a waveform injection then crops.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Whether the event's content is wholly behind this segment. Events without a
            ``coa_time``, and events whose tail is unknown, are never reported as finished.
        """
        return self._event_ended_before(parameters, float(getattr(self.start_time, "value", self.start_time)))

    def _event_ended_before(self, parameters: Mapping[str, Any], gps_time: float) -> bool:
        """Return whether this event's waveform has finished before *gps_time*, False when that is unknown."""
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return False
        tail = self._post_coalescence_duration(parameters)
        if tail is None:
            return False
        # Strict, so an event ending exactly on the boundary is claimed: its final sample lands on
        # the segment's first sample. The upper bound is strict at its own end for the same reason.
        return float(coa_time) + float(tail) < gps_time

    def _post_coalescence_duration(self, parameters: Mapping[str, Any]) -> float | None:
        """Return the event's waveform tail in seconds, or ``None`` when the simulator cannot say.

        The complement of :meth:`_pre_coalescence_duration`, with the same split between *cannot
        say* and *refuses*. ``None`` -- a simulator without the query, or a waveform library that
        cannot size its buffer up front -- claims the event, which costs work that may be discarded
        but never drops signal. A query that raises fails the run with the simulator's own message:
        an event the simulator refuses to describe is one it will refuse, or place wrongly, when asked
        to generate it, and continuing on a guessed placement can crop signal while the run reports
        success. How the error is classified for the batch retry is :func:`_raise_placement_failure`'s.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Seconds after ``coa_time`` at which the waveform ends, or ``None`` for unknown.
        """
        if self.signal_adapter is None:
            return None
        if not self._placement_backend_can_answer():
            # Unknown, not zero: the caller claims the event and generation raises the real error.
            reason = "ripple is not installed, so the tail would describe a different library"
            if reason not in self._post_coalescence_query_failures:
                self._post_coalescence_query_failures.add(reason)
                logger.warning(
                    "Cannot establish how long after coalescence a waveform ends (%s). Every event "
                    "is claimed rather than skipped, which is the conservative direction; "
                    "generation will fail with the install instruction.",
                    reason,
                )
            return None
        query = self._placement_query(
            "post_coalescence_duration", "after coalescence a waveform ends", self._post_coalescence_query_failures
        )
        if query is None:
            return None
        try:
            return query(
                parameters,
                sampling_frequency=float(self.sampling_frequency.value),
                minimum_frequency=self.minimum_frequency,
                waveform_arguments=self._placement_waveform_arguments(),
                waveform_options=self.waveform_options,
            )
        except Exception as exc:
            _raise_placement_failure("ends", parameters, exc)
            raise

    def _pre_coalescence_duration(self, parameters: Mapping[str, Any]) -> float | None:
        """Return the event's waveform lead in seconds, or ``None`` when the simulator cannot say.

        ``None`` -- a simulator that does not implement the query, or a waveform library that
        cannot size its buffer up front -- falls back to placing the event by ``coa_time``, and any
        start cropped by that is reported per signal. A query that *raises* is different: the
        simulator has refused this event, for instance because its ``coa_time`` lies outside the
        span the simulator can place it in. That error fails the run with the simulator's own
        message. Falling back instead would crop the start of the waveform -- or place it wrongly --
        and the run would still exit successfully. How the error is classified for the batch retry
        is :func:`_raise_placement_failure`'s.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            Seconds before ``coa_time`` at which the waveform starts, or ``None`` for unknown.
        """
        if self.signal_adapter is None:
            return None
        extra: dict[str, Any] = {}
        if self._execution_mode() == "per-event" and hasattr(self.signal_adapter, "strain_start_duration"):
            # Where the strain starts, which for a long signal is hours after its buffer does. Claimed by the buffer,
            # the event would cost every segment in between a frame that holds nothing of it.
            name, extra = "strain_start_duration", {"earth_rotation": self.effects.earth_rotation}
        else:
            name = "pre_coalescence_duration"
        query = self._placement_query(
            name, "before coalescence a waveform starts", self._pre_coalescence_query_failures
        )
        if query is None:
            return None
        try:
            return query(
                parameters,
                sampling_frequency=float(self.sampling_frequency.value),
                minimum_frequency=self.minimum_frequency,
                waveform_arguments=self._placement_waveform_arguments(),
                waveform_options=self.waveform_options,
                **extra,
            )
        except Exception as exc:
            _raise_placement_failure("starts", parameters, exc)
            raise

    def _placement_query(self, name: str, question: str, reported: set[str]) -> Callable[..., float | None] | None:
        """Return the signal adapter's placement query *name*, or ``None`` when it has none.

        An adapter without the query cannot say where a waveform starts or ends, which is the same
        *unknown* a simulator without the query reports through the adapter. Unlike a query that
        raises, that falls back -- but it says so once, because an unguarded ``getattr`` returning
        ``None`` in silence is how the lower bound once shipped as a no-op.

        Args:
            name: ``"strain_start_duration"``, ``"pre_coalescence_duration"`` or ``"post_coalescence_duration"``.
            question: What the query answers, for the warning.
            reported: The reasons already warned about for this query, updated in place.

        Returns:
            The bound query, or ``None`` when the adapter does not implement it.
        """
        query = getattr(self.signal_adapter, name, None)
        if query is not None:
            return query
        reason = f"{type(self.signal_adapter).__name__} has no {name}"
        if reason not in reported:
            reported.add(reason)
            logger.warning(
                "Cannot establish how long %s (%s). Events are placed by coa_time and claimed by "
                "every segment their coalescence precedes; any start this crops is reported per "
                "signal.",
                question,
                reason,
            )
        return None

    def _gap_excluding_event(self, parameters: Mapping[str, Any]) -> tuple[float, float] | None:
        """Return the segment gap that swallows this event whole, if one does.

        An event lying entirely inside a gap has nowhere to be written: the run produces no frame
        covering those seconds. Generating it anyway costs a waveform and then crops every sample
        of it, and -- worse -- leaves no record that a catalogue entry produced nothing. So it is
        identified here, before generation, from the same interval the placement rules use.

        Only the *whole* event counts. An event coalescing inside a gap whose inspiral reaches back
        into the previous segment, or whose ringdown reaches forward into the next one, is claimed
        and generated as usual; injection then drops its in-gap samples and places the rest at
        their true GPS times, which is the behaviour the gap is supposed to produce.

        ``None`` from the tail query means *unknown*, and unknown claims the event, matching
        :meth:`_event_ended_before_segment_start`: reading an unknown tail as zero would conclude a
        whole backend's events end at coalescence and exclude them wholesale.

        Args:
            parameters: The candidate event's source parameters.

        Returns:
            ``(gap_start, gap_end)`` of the enclosing gap, or ``None`` when the event reaches at
            least one analysed segment, has no coalescence time, or has an unknown tail.
        """
        if float(self.segment_gap.value) <= 0:
            return None
        coa_time = parameters.get("coa_time")
        if coa_time is None:
            return None
        tail = self._post_coalescence_duration(parameters)
        if tail is None:
            return None
        lead = self._pre_coalescence_duration(parameters)
        start_time_value = float(coa_time) if lead is None else float(coa_time) - float(lead)
        end_time_value = float(coa_time) + float(tail)
        layout = self.segment_layout
        if layout.intersects(start_time_value, end_time_value):
            return None
        gap = layout.gap_containing(start_time_value)
        if gap is None or end_time_value > gap[1]:
            return None
        return gap

    def _record_gap_excluded_event(
        self, event_id: int, parameters: Mapping[str, Any], gap: tuple[float, float]
    ) -> None:
        """Record, and say out loud, that a catalogue event falls in a gap and is written nowhere.

        Args:
            event_id: The event's position in the loaded catalogue.
            parameters: The event's source parameters.
            gap: ``(gap_start, gap_end)`` of the gap containing it.
        """
        self._gap_excluded_events.append(
            {
                "event_id": event_id,
                "parameters": dict(parameters),
                "gap_start": gap[0],
                "gap_end": gap[1],
            }
        )
        logger.warning(
            "Event %s lies entirely inside the configured segment gap [%s, %s) and is written to "
            "no frame. It is consumed and recorded under signal.gap_excluded_injections rather "
            "than generated.",
            event_id,
            gap[0],
            gap[1],
        )
