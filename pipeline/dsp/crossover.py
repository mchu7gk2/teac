"""Crossover filter implementations.

Provides Butterworth and Linkwitz-Riley crossover filters for
subwoofer integration and multi-way speaker management.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfilt

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def linkwitz_riley_sos(
    fc: float, order: int, sample_rate: int, btype: str = "low"
) -> NDArray[np.float64]:
    """Create Linkwitz-Riley crossover filter as cascaded SOS.

    Linkwitz-Riley is two cascaded Butterworth filters of the same order,
    giving -6 dB at crossover and a flat sum with the complementary filter.
    """
    half_order = order // 2
    sos = butter(half_order, fc, btype=btype, fs=sample_rate, output="sos")
    # LR = two cascaded Butterworth
    return np.vstack([sos, sos])


class CrossoverFilter:
    """Two-way crossover splitting signal into low and high bands."""

    def __init__(self, fc: float, order: int, sample_rate: int):
        self.fc = fc
        self.order = order
        self.sample_rate = sample_rate
        self.sos_low = linkwitz_riley_sos(fc, order, sample_rate, "low")
        self.sos_high = linkwitz_riley_sos(fc, order, sample_rate, "high")

    def process(
        self, audio: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Split audio into low and high frequency bands."""
        low = sosfilt(self.sos_low, audio)
        high = sosfilt(self.sos_high, audio)
        return low, high


class SubwooferIntegration:
    """Subwoofer crossover with level and delay alignment."""

    def __init__(
        self,
        crossover_freq: float,
        crossover_order: int,
        sample_rate: int,
        sub_delay_ms: float = 0.0,
        sub_level_db: float = 0.0,
    ):
        self.crossover = CrossoverFilter(crossover_freq, crossover_order, sample_rate)
        self.sample_rate = sample_rate
        self.sub_delay_ms = sub_delay_ms
        self.sub_level_db = sub_level_db

    def process(
        self, audio: NDArray[np.float64]
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Split and align subwoofer and main outputs."""
        low, high = self.crossover.process(audio)

        # Apply subwoofer level adjustment
        level_linear = 10.0 ** (self.sub_level_db / 20.0)
        low = low * level_linear

        # Apply subwoofer delay
        delay_samples = int(self.sub_delay_ms * self.sample_rate / 1000.0)
        if delay_samples > 0:
            low = np.concatenate([np.zeros(delay_samples), low[:-delay_samples]])

        return low, high


if HAS_TORCH:

    class DifferentiableCrossover(nn.Module):
        """Differentiable crossover for gradient-based optimisation of
        crossover frequency, subwoofer delay, and level."""

        def __init__(self, init_fc: float, sample_rate: int):
            super().__init__()
            self.sample_rate = sample_rate
            self.log_fc = nn.Parameter(
                torch.tensor(np.log(init_fc), dtype=torch.float32)
            )
            self.sub_delay_ms = nn.Parameter(
                torch.tensor(0.0, dtype=torch.float32)
            )
            self.sub_level_db = nn.Parameter(
                torch.tensor(0.0, dtype=torch.float32)
            )

        def forward(
            self, x: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            """Split signal into low/high using frequency-domain filtering."""
            fc = torch.exp(self.log_fc)
            n_fft = x.shape[-1]
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate)

            # Approximate LR4 magnitude response
            # |H_low|^2 = 1 / (1 + (f/fc)^8) for LR4
            ratio = freqs / (fc + 1e-6)
            low_mag = 1.0 / torch.sqrt(1.0 + ratio**8 + 1e-10)
            high_mag = torch.sqrt(1.0 - low_mag**2 + 1e-10)

            X = torch.fft.rfft(x)
            low = torch.fft.irfft(X * low_mag, n=n_fft)
            high = torch.fft.irfft(X * high_mag, n=n_fft)

            # Apply level and delay to sub
            level = 10.0 ** (self.sub_level_db / 20.0)
            low = low * level

            # Fractional delay via phase shift
            delay_s = torch.clamp(self.sub_delay_ms, 0.0, 15.0) / 1000.0
            phase_shift = torch.exp(-1j * 2 * np.pi * freqs * delay_s)
            low_fft = torch.fft.rfft(low)
            low = torch.fft.irfft(low_fft * phase_shift, n=n_fft)

            return low, high
