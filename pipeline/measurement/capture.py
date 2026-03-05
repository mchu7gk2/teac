"""Impulse response extraction and multi-position measurement."""

import numpy as np
from numpy.typing import NDArray
from scipy import signal as sig

from .signals import log_sweep, inverse_sweep_filter


def extract_impulse_response(
    recorded: NDArray[np.float64],
    sweep: NDArray[np.float64],
    sample_rate: int,
    freq_start: float = 20.0,
    freq_end: float = 20000.0,
) -> NDArray[np.float64]:
    """Extract impulse response by deconvolving the sweep from the recording.

    Uses frequency-domain division with the inverse sweep filter.
    """
    inv = inverse_sweep_filter(sweep, sample_rate, freq_start, freq_end)
    # Convolve recording with inverse filter
    ir = sig.fftconvolve(recorded, inv, mode="full")
    # Find the main peak and trim
    peak_idx = np.argmax(np.abs(ir))
    # Keep some pre-peak samples and a generous tail
    pre_samples = min(peak_idx, int(0.01 * sample_rate))
    post_samples = min(len(ir) - peak_idx, int(2.0 * sample_rate))
    ir = ir[peak_idx - pre_samples : peak_idx + post_samples]
    # Normalize
    ir /= np.max(np.abs(ir))
    return ir


def compute_frequency_response(
    ir: NDArray[np.float64],
    sample_rate: int,
    n_fft: int = 8192,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the frequency response magnitude from an impulse response."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    spectrum = np.fft.rfft(ir, n=n_fft)
    magnitude_db = 20.0 * np.log10(np.abs(spectrum) + 1e-12)
    return freqs, magnitude_db


def spatial_average(
    impulse_responses: list[NDArray[np.float64]],
    weights: NDArray[np.float64] | None = None,
) -> NDArray[np.float64]:
    """Compute spatially-averaged impulse response from multiple positions.

    Uses complex averaging in the frequency domain to preserve phase
    information at low frequencies while averaging out position-dependent
    variations at higher frequencies.
    """
    if weights is None:
        weights = np.ones(len(impulse_responses)) / len(impulse_responses)
    else:
        weights = weights / np.sum(weights)

    max_len = max(len(ir) for ir in impulse_responses)
    avg_spectrum = np.zeros(max_len // 2 + 1, dtype=np.complex128)

    for ir, w in zip(impulse_responses, weights):
        padded = np.zeros(max_len)
        padded[: len(ir)] = ir
        avg_spectrum += w * np.fft.rfft(padded)

    return np.fft.irfft(avg_spectrum, n=max_len)


def position_variance(
    impulse_responses: list[NDArray[np.float64]],
    sample_rate: int,
    n_fft: int = 8192,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute per-frequency variance across measurement positions.

    High variance at a given frequency indicates mode-dominated behaviour
    where correction at that frequency may help one seat while worsening another.
    """
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    magnitudes = []
    for ir in impulse_responses:
        spectrum = np.fft.rfft(ir, n=n_fft)
        magnitudes.append(20.0 * np.log10(np.abs(spectrum) + 1e-12))
    magnitudes = np.array(magnitudes)
    variance_db = np.var(magnitudes, axis=0)
    return freqs, variance_db


def cumulative_spectral_decay(
    ir: NDArray[np.float64],
    sample_rate: int,
    n_fft: int = 2048,
    n_time_slices: int = 50,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Compute cumulative spectral decay (waterfall plot).

    Shows how energy at each frequency decays over time after the initial
    impulse. Reveals resonances that ring longer than they should.
    """
    peak_idx = np.argmax(np.abs(ir))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
    time_ms = np.linspace(0, (n_time_slices * n_fft / 2) / sample_rate * 1000, n_time_slices)

    decay = np.zeros((n_time_slices, len(freqs)))
    for i in range(n_time_slices):
        start = peak_idx + i * (n_fft // 2)
        end = start + n_fft
        if end > len(ir):
            break
        windowed = ir[start:end] * np.hanning(n_fft)
        spectrum = np.fft.rfft(windowed)
        decay[i, :] = 20.0 * np.log10(np.abs(spectrum) + 1e-12)

    return freqs, time_ms, decay


def schroeder_frequency(
    room_volume_m3: float,
    rt60_s: float,
) -> float:
    """Estimate the Schroeder frequency for a room.

    Below this frequency, individual room modes dominate.
    Above it, the modal density is high enough for statistical treatment.
    """
    return 2000.0 * np.sqrt(rt60_s / room_volume_m3)


def estimate_rt60(
    ir: NDArray[np.float64],
    sample_rate: int,
) -> float:
    """Estimate RT60 from an impulse response using Schroeder integration."""
    # Schroeder backward integration
    energy = ir[::-1] ** 2
    cumulative = np.cumsum(energy)[::-1]
    cumulative_db = 10.0 * np.log10(cumulative / cumulative[0] + 1e-12)

    # Find -5 dB and -35 dB points for T30 extrapolation
    idx_5 = np.argmax(cumulative_db < -5.0)
    idx_35 = np.argmax(cumulative_db < -35.0)

    if idx_35 <= idx_5:
        return 0.5  # fallback estimate

    t_5 = idx_5 / sample_rate
    t_35 = idx_35 / sample_rate
    # Extrapolate to -60 dB
    rt60 = 2.0 * (t_35 - t_5)
    return rt60
