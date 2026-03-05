"""Test signal generation for measurement sweeps."""

import numpy as np
from numpy.typing import NDArray


def log_sweep(
    duration_s: float,
    sample_rate: int,
    freq_start: float = 20.0,
    freq_end: float = 20000.0,
    amplitude: float = 0.8,
) -> NDArray[np.float64]:
    """Generate a logarithmic sine sweep (chirp).

    This is the standard signal for impulse response measurement via
    deconvolution. The log sweep has constant energy per octave, which
    gives better SNR at low frequencies compared to a linear sweep.
    """
    n_samples = int(duration_s * sample_rate)
    t = np.arange(n_samples) / sample_rate
    # Logarithmic sweep: instantaneous frequency increases exponentially
    k = duration_s / np.log(freq_end / freq_start)
    phase = 2.0 * np.pi * freq_start * k * (
        np.exp(t / k) - 1.0
    )
    return amplitude * np.sin(phase)


def inverse_sweep_filter(
    sweep: NDArray[np.float64],
    sample_rate: int,
    freq_start: float = 20.0,
    freq_end: float = 20000.0,
) -> NDArray[np.float64]:
    """Compute the inverse filter for deconvolution of a log sweep.

    The inverse filter is the time-reversed sweep with an amplitude
    envelope that compensates for the sweep's spectral shape.
    """
    n = len(sweep)
    duration_s = n / sample_rate
    t = np.arange(n) / sample_rate
    # Amplitude envelope: decaying exponential to compensate log sweep energy
    k = duration_s / np.log(freq_end / freq_start)
    envelope = np.exp(-t / k)
    inverse = sweep[::-1] * envelope
    # Normalize
    inverse /= np.max(np.abs(inverse))
    return inverse


def pink_noise(
    duration_s: float,
    sample_rate: int,
    amplitude: float = 0.5,
    seed: int = 42,
) -> NDArray[np.float64]:
    """Generate pink noise (1/f spectrum) using the Voss-McCartney algorithm."""
    rng = np.random.default_rng(seed)
    n_samples = int(duration_s * sample_rate)
    # Spectral shaping approach: generate white noise, shape in frequency domain
    white = rng.standard_normal(n_samples)
    spectrum = np.fft.rfft(white)
    freqs = np.fft.rfftfreq(n_samples, d=1.0 / sample_rate)
    # Avoid division by zero at DC
    freqs[0] = 1.0
    # 1/sqrt(f) amplitude scaling -> 1/f power spectrum
    spectrum /= np.sqrt(freqs)
    pink = np.fft.irfft(spectrum, n=n_samples)
    pink = amplitude * pink / np.max(np.abs(pink))
    return pink


def mls(order: int = 16, repetitions: int = 2) -> NDArray[np.float64]:
    """Generate a Maximum Length Sequence for impulse response measurement.

    MLS offers excellent SNR but is more sensitive to non-linearities
    than the log sweep method.
    """
    n = 2**order - 1
    # Linear feedback shift register
    register = np.ones(order, dtype=np.int8)
    seq = np.zeros(n, dtype=np.float64)
    for i in range(n):
        seq[i] = register[-1]
        # XOR taps (standard primitive polynomial taps for common orders)
        feedback = register[-1] ^ register[-2]
        register[1:] = register[:-1]
        register[0] = feedback
    # Convert to bipolar
    seq = 2.0 * seq - 1.0
    # Repeat for averaging
    return np.tile(seq, repetitions)
