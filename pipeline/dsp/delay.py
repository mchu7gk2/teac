"""Fractional delay lines for driver time alignment."""

import numpy as np
from numpy.typing import NDArray

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def sinc_fractional_delay(
    audio: NDArray[np.float64],
    delay_samples: float,
    kernel_size: int = 31,
) -> NDArray[np.float64]:
    """Apply fractional delay using windowed sinc interpolation.

    Sub-sample precision delay for driver time alignment.
    """
    half = kernel_size // 2
    n = np.arange(kernel_size) - half
    # Sinc kernel centered at the fractional delay
    kernel = np.sinc(n - delay_samples)
    # Hann window to limit kernel
    kernel *= np.hanning(kernel_size)
    kernel /= np.sum(kernel)
    return np.convolve(audio, kernel, mode="same")


def delay_ms_to_samples(delay_ms: float, sample_rate: int) -> float:
    return delay_ms * sample_rate / 1000.0


if HAS_TORCH:

    class DifferentiableDelay(nn.Module):
        """Differentiable fractional delay using frequency-domain phase shift."""

        def __init__(self, init_delay_ms: float, sample_rate: int):
            super().__init__()
            self.sample_rate = sample_rate
            self.delay_ms = nn.Parameter(
                torch.tensor(init_delay_ms, dtype=torch.float32)
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            n_fft = x.shape[-1]
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate)
            delay_s = self.delay_ms / 1000.0
            phase_shift = torch.exp(-1j * 2 * np.pi * freqs * delay_s)
            X = torch.fft.rfft(x)
            return torch.fft.irfft(X * phase_shift, n=n_fft)
