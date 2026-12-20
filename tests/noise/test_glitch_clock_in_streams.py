"""The glitch injector's clock in gapped and fractional-sample noise streams.

Two ways the injector's epoch could part from the samples a stream yields:

* In a gapped run the orchestrator names each chunk's GPS start before pulling it, and the gap
  drawn and discarded before the chunk then ran through the injector after that, moving its epoch
  on by the gap: every segment after the first recorded its glitches up to one gap late, past the
  end of the segment they were written into.
* A caller asking for a chunk that is not a whole number of samples got ``round(duration * rate)``
  samples, while the injector moved its epoch on by the duration asked for, so the two drifted
  apart by the rounding at every chunk.
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pytest

from gwmock.noise.adapter import NoiseAdapter

T0 = 1_000_000_000.0


def _blips(rate: float = 5.0) -> list[dict[str, object]]:
    return [
        {
            "kind": "blip",
            "rate": rate,
            "amplitude_distribution": {"distribution": "lognormal", "mean": 1e-21, "std": 0.0},
            "width": 0.01,
        }
    ]


def _layout_epoch(index: int, duration: float, gap: float) -> float:
    """GPS start of segment ``index``, as the orchestrator's layout computes it."""
    return T0 + index * (duration + gap)


@pytest.mark.parametrize(
    ("duration", "gap", "fs"),
    [
        (4.0, 2.0, 256.0),  # whole-sample gaps
        (4.0, 0.03, 64.0),  # a gap of 1.92 samples
    ],
)
def test_each_segments_glitches_are_timed_inside_that_segment(duration, gap, fs):
    """Every row a gapped segment records lies in its own GPS span, as the orchestrator calls it."""
    adapter = NoiseAdapter.from_backend()
    stream = adapter.open_stream(
        chunk_duration=duration,
        gap_duration=gap,
        sampling_frequency=fs,
        detectors=["H1"],
        seed=11,
        glitches=_blips(),
    )
    later_rows = 0
    for index in range(5):
        epoch = _layout_epoch(index, duration, gap)
        adapter.set_segment_gps_start(epoch)
        next(stream)
        rows = adapter.segment_glitch_events()
        assert rows, f"segment {index} drew no glitches, so it tests nothing"
        if index:
            later_rows += len(rows)
        offsets = [row["gps_start_time"] - epoch for row in rows]
        assert min(offsets) >= 0.0, (index, min(offsets))
        assert max(offsets) < duration, (index, max(offsets))
    assert later_rows


def test_a_glitch_tail_crossing_into_the_next_segment_is_kept_without_gaps():
    """An ungapped stream's epochs are still applied as given: the fix does not defer them."""
    adapter = NoiseAdapter.from_backend()
    stream = adapter.open_stream(
        chunk_duration=4.0, sampling_frequency=256.0, detectors=["H1"], seed=11, glitches=_blips()
    )
    for index in range(3):
        epoch = T0 + 4.0 * index
        adapter.set_segment_gps_start(epoch)
        next(stream)
        offsets = [row["gps_start_time"] - epoch for row in adapter.segment_glitch_events()]
        assert offsets
        assert min(offsets) >= 0.0
        assert max(offsets) < 4.0


@pytest.mark.parametrize(
    ("duration", "gap", "fs"),
    [
        (16.9, 0.0, 64.0),  # 1081.6 samples a chunk, no gaps
        (16.9, 0.03, 64.0),  # and with fractional gaps
        (0.1, 0.0, 4096.0),  # 409.6 samples
    ],
)
def test_the_injector_clock_advances_by_the_samples_each_draw_generates(duration, gap, fs):
    """A direct caller's injector clock follows the samples drawn, chunks and gaps alike."""
    adapter = NoiseAdapter.from_backend()
    stream = adapter.open_stream(
        chunk_duration=duration,
        gap_duration=gap,
        sampling_frequency=fs,
        detectors=["H1"],
        seed=11,
        glitches=_blips(rate=0.5),
    )
    injector = adapter._glitch_injector
    start = injector.gps_start
    chunk_samples = round(duration * fs)
    stride = (Fraction(repr(duration)) + Fraction(repr(gap))) * Fraction(repr(fs))
    for index in range(12):
        chunk = next(stream)
        assert chunk["H1"].size == chunk_samples
        # Samples drawn so far: every chunk's offset is the whole samples of its GPS offset.
        drawn = (int(index * stride) if gap else index * chunk_samples) + chunk_samples
        assert injector.gps_start == pytest.approx(start + drawn / fs, abs=1e-6), index


def test_a_whole_sample_chunk_is_requested_upstream_as_configured(monkeypatch):
    """A chunk that is a whole number of samples reaches the backend with its duration unchanged."""
    import gwmock.noise.adapter as adapter_module

    seen = {}
    real = adapter_module.upstream_open_stream

    def spy(simulator, **kwargs):
        seen.update(kwargs)
        return real(simulator, **kwargs)

    monkeypatch.setattr(adapter_module, "upstream_open_stream", spy)
    NoiseAdapter.from_backend().open_stream(chunk_duration=0.3, sampling_frequency=10.0, detectors=["H1"], seed=1)
    assert seen["chunk_duration"] == 0.3
    NoiseAdapter.from_backend().open_stream(chunk_duration=16.9, sampling_frequency=64.0, detectors=["H1"], seed=1)
    assert seen["chunk_duration"] == 1082 / 64.0


def test_a_failed_reopen_leaves_the_previous_gapped_stream_drawable():
    """An open_stream that raises after clearing the injector must not strand a pending epoch."""
    adapter = NoiseAdapter.from_backend()
    stream = adapter.open_stream(
        chunk_duration=4.0, gap_duration=2.0, sampling_frequency=256.0, detectors=["H1"], seed=11, glitches=_blips()
    )
    next(stream)
    adapter.set_segment_gps_start(_layout_epoch(1, 4.0, 2.0))
    with pytest.raises(ValueError, match="at least one glitch model"):
        adapter.open_stream(chunk_duration=4.0, sampling_frequency=256.0, detectors=["H1"], seed=11, glitches=[])
    assert next(stream)["H1"].shape == (1024,)


def _scattered_light() -> list[dict[str, object]]:
    return [
        {
            "kind": "scattered_light",
            "rate": 3.0,
            "amplitude_distribution": {"distribution": "lognormal", "mean": 1e-21, "std": 0.0},
            "duration": 1.0,
            "peak_frequency": 10.0,
        }
    ]


def test_a_fractional_sample_gap_keeps_the_glitch_tails_of_a_labelled_stream():
    """Labelling each chunk with its exact epoch keeps the tails an unlabelled stream carries.

    A 0.03 s gap at 64 Hz is 1.92 samples, drawn on the floored sample grid, so a chunk's exact
    epoch lies up to one sample from where the injector's clock has reached. An epoch merely
    assigned to the injector half a sample or more from its clock read as a gap and dropped the
    waveform tails running into the chunk, though the drawn samples run on unbroken. The labelled
    stream must therefore yield exactly the unlabelled stream's samples.
    """
    duration, gap, fs, n_chunks = 4.0, 0.03, 64.0, 8
    stride = Fraction(403, 100) * 64  # (duration + gap) * fs = 257.92 samples, exactly

    def chunks(labelled: bool):
        adapter = NoiseAdapter.from_backend()
        stream = adapter.open_stream(
            chunk_duration=duration,
            gap_duration=gap,
            sampling_frequency=fs,
            detectors=["H1"],
            seed=11,
            glitches=_scattered_light(),
        )
        drawn = []
        for index in range(n_chunks):
            if labelled:
                adapter.set_segment_gps_start(_layout_epoch(index, duration, gap))
            drawn.append(next(stream)["H1"])
        return drawn

    # Vacuity guard: some boundary must move the label half a sample or more off the clock.
    fractions = [index * stride - (index * stride).__floor__() for index in range(n_chunks)]
    assert any(abs(fractions[k - 1] - fractions[k]) >= Fraction(1, 2) for k in range(1, n_chunks))

    unlabelled, labelled = chunks(False), chunks(True)
    for index, (expected, actual) in enumerate(zip(unlabelled, labelled, strict=True)):
        assert np.array_equal(actual, expected), f"chunk {index} lost samples a label should not change"


class _InjectorWithoutRelabel:
    """An injector from a ``gwmock-noise`` that predates ``relabel_gps_start``."""

    gps_start = 0.0


def test_an_injector_without_relabel_is_assigned_the_epoch():
    """An older ``gwmock-noise`` keeps working: the epoch is assigned as before."""
    adapter = NoiseAdapter.from_backend()
    adapter._glitch_injector = _InjectorWithoutRelabel()
    adapter._stream_is_gapped = False
    adapter.set_segment_gps_start(T0 + 8.0)
    assert adapter._glitch_injector.gps_start == T0 + 8.0
