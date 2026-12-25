"""``fill_below_cutoff``: noise below the cutoff, where a filter would otherwise show the times of weak glitches."""

from __future__ import annotations

import numpy as np
import pytest
from gwmock_noise import ColoredNoiseSimulator
from scipy.signal import butter, sosfiltfilt, welch

from gwmock.cli.utils.config import NoiseAdapterConfig
from gwmock.noise.adapter import NoiseAdapter

_PSD = "ET_10_full_cryo_psd"
_RATE = 256.0
_CUTOFF = 2.5
_DURATION = 512.0


def _noise(**options) -> np.ndarray:
    stream = NoiseAdapter.from_backend().open_stream(
        chunk_duration=_DURATION,
        sampling_frequency=_RATE,
        detectors=["E1"],
        seed=11,
        psd_file=_PSD,
        low_frequency_cutoff=_CUTOFF,
        **options,
    )
    return np.asarray(next(iter(stream))["E1"])


def _direct(**options) -> np.ndarray:
    simulator = ColoredNoiseSimulator(
        psd_file=_PSD,
        detectors=["E1"],
        duration=_DURATION,
        sampling_frequency=_RATE,
        seed=11,
        low_frequency_cutoff=_CUTOFF,
        **options,
    )
    stream = simulator.generate_stream(chunk_duration=_DURATION, sampling_frequency=_RATE, detectors=["E1"], seed=11)
    return np.asarray(next(iter(stream))["E1"])


def test_the_filled_noise_is_that_of_the_simulator():
    np.testing.assert_array_equal(_noise(fill_below_cutoff=True), _direct(fill_below_cutoff=True))


def test_noise_without_the_setting_is_as_before():
    """``_direct()`` does not pass the setting at all."""
    unset = _noise()
    np.testing.assert_array_equal(unset, _direct())
    np.testing.assert_array_equal(unset, _noise(fill_below_cutoff=False))
    assert not np.array_equal(unset, _noise(fill_below_cutoff=True))


def _snr(waveform: np.ndarray, noise: np.ndarray) -> float:
    """The optimal SNR above the cutoff, with the PSD measured on the noise."""
    frequencies, psd = welch(noise, _RATE, nperseg=int(16 * _RATE))
    spectrum = np.interp(frequencies, np.fft.rfftfreq(waveform.size, 1 / _RATE), np.abs(np.fft.rfft(waveform)) / _RATE)
    band = (frequencies >= _CUTOFF + 1) & (frequencies < _RATE / 2 - 1)
    return float(np.sqrt(4 * np.trapezoid(spectrum[band] ** 2 / psd[band], frequencies[band])))


@pytest.mark.parametrize("fill", [False, True])
def test_a_low_pass_filter_finds_a_glitch_only_without_the_fill(fill):
    """A glitch of SNR 10 stands out of 0.2 to 1.8 Hz by far where that band is empty."""
    time = np.arange(int(_DURATION * _RATE)) / _RATE - _DURATION / 2
    glitch = np.exp(-((time / 0.05) ** 2))
    noise = _noise(fill_below_cutoff=fill)
    strain = noise + glitch * 10.0 / _snr(glitch, noise)

    low = sosfiltfilt(butter(4, (0.2, 1.8), "bandpass", fs=_RATE, output="sos"), strain)
    envelope = np.sqrt(np.convolve(low**2, np.ones(int(_RATE)) / _RATE, "same"))
    loudness = envelope[np.abs(time) < 1.5].max() / np.median(envelope)

    assert bool(loudness < 8) == fill, loudness


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"psd_files": {"E1": _PSD}}, "cannot be filled"),
        ({"psd_file": _PSD, "csd_files": {"E1-E2": "x"}}, "cannot be filled"),
        ({"glitches": [{"kind": "blip", "rate": 1.0}]}, "cannot be filled"),
        ({"psd_file": _PSD, "fill_below_cutoff": "yes"}, "must be true or false"),
    ],
)
def test_a_setting_without_effect_is_refused_when_the_configuration_is_read(arguments, message):
    with pytest.raises(ValueError, match=f"fill_below_cutoff.*{message}"):
        NoiseAdapterConfig(arguments={"fill_below_cutoff": True, **arguments})


@pytest.mark.parametrize("arguments", [{"psd_files": {"E1": _PSD}}, {"psd_file": None}])
def test_the_adapter_refuses_it_too(arguments):
    options = {"psd_file": _PSD, **arguments}
    if "psd_files" in arguments:
        options.pop("psd_file")
    with pytest.raises(ValueError, match="cannot be filled"):
        NoiseAdapter.from_backend().open_stream(
            chunk_duration=8.0, sampling_frequency=_RATE, detectors=["E1"], fill_below_cutoff=True, **options
        )


@pytest.mark.parametrize("spelling", ["fill_below_cutoff", "fill-below-cutoff"])
def test_the_configuration_takes_it_for_noise_with_one_psd(spelling):
    for psd in ({"psd_file": _PSD}, {"psd_schedule": [(0.0, _PSD)]}):
        NoiseAdapterConfig(arguments={spelling: True, **psd})
    NoiseAdapterConfig(arguments={spelling: False, "psd_files": {"E1": _PSD}})
