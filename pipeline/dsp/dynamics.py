"""Multiband dynamics processing for Stage 5.

Feed-forward compressor/limiter with differentiable implementation
for gradient-based parameter optimisation.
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


class MultibandCompressor:
    """Numpy multiband compressor for offline processing."""

    def __init__(
        self,
        crossover_freqs: list[float],
        sample_rate: int,
        thresholds_db: list[float] | None = None,
        ratios: list[float] | None = None,
        attack_ms: list[float] | None = None,
        release_ms: list[float] | None = None,
    ):
        self.sample_rate = sample_rate
        self.crossover_freqs = crossover_freqs
        n_bands = len(crossover_freqs) + 1

        self.thresholds_db = thresholds_db or [-20.0] * n_bands
        self.ratios = ratios or [4.0] * n_bands
        self.attack_ms = attack_ms or [10.0] * n_bands
        self.release_ms = release_ms or [100.0] * n_bands

        # Build crossover filter bank
        self._build_filters()

    def _build_filters(self):
        """Build bandpass filter bank from crossover frequencies."""
        self.filters = []
        freqs = self.crossover_freqs
        sr = self.sample_rate

        # First band: lowpass
        sos = butter(4, freqs[0], btype="low", fs=sr, output="sos")
        self.filters.append(sos)

        # Middle bands: bandpass
        for i in range(len(freqs) - 1):
            sos = butter(4, [freqs[i], freqs[i + 1]], btype="band", fs=sr, output="sos")
            self.filters.append(sos)

        # Last band: highpass
        sos = butter(4, freqs[-1], btype="high", fs=sr, output="sos")
        self.filters.append(sos)

    def _compress_band(
        self,
        band: NDArray[np.float64],
        threshold_db: float,
        ratio: float,
        attack_ms: float,
        release_ms: float,
    ) -> NDArray[np.float64]:
        """Apply feed-forward compression to a single band."""
        attack_coeff = np.exp(-1.0 / (attack_ms * self.sample_rate / 1000.0))
        release_coeff = np.exp(-1.0 / (release_ms * self.sample_rate / 1000.0))

        env = np.zeros_like(band)
        # Envelope follower
        for i in range(1, len(band)):
            abs_val = abs(band[i])
            if abs_val > env[i - 1]:
                env[i] = attack_coeff * env[i - 1] + (1 - attack_coeff) * abs_val
            else:
                env[i] = release_coeff * env[i - 1]

        # Gain computation
        env_db = 20.0 * np.log10(env + 1e-12)
        gain_db = np.where(
            env_db > threshold_db,
            threshold_db + (env_db - threshold_db) / ratio - env_db,
            0.0,
        )
        gain_linear = 10.0 ** (gain_db / 20.0)
        return band * gain_linear

    def process(self, audio: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply multiband compression."""
        output = np.zeros_like(audio)
        for i, sos in enumerate(self.filters):
            band = sosfilt(sos, audio)
            compressed = self._compress_band(
                band,
                self.thresholds_db[i],
                self.ratios[i],
                self.attack_ms[i],
                self.release_ms[i],
            )
            output += compressed
        return output


def equal_loudness_compensation(
    level_db: float,
    freqs: NDArray[np.float64],
    reference_level_db: float = 83.0,
) -> NDArray[np.float64]:
    """Compute equal-loudness compensation curve.

    Approximates ISO 226 equal-loudness contours to compensate for
    the Fletcher-Munson effect at different listening levels.

    Returns gain adjustment in dB at each frequency.
    """
    # Simplified Robinson-Dadson approximation
    # At lower levels, bass and treble need boosting relative to reference
    level_diff = reference_level_db - level_db

    if abs(level_diff) < 1.0:
        return np.zeros_like(freqs)

    # Approximate bass and treble boost needed
    bass_boost = np.zeros_like(freqs)
    treble_boost = np.zeros_like(freqs)

    # Bass: boost below 200 Hz, increasing below 80 Hz
    bass_mask = freqs < 200.0
    if np.any(bass_mask):
        bass_boost[bass_mask] = level_diff * 0.15 * (1.0 - freqs[bass_mask] / 200.0)

    # Treble: mild boost above 8 kHz
    treble_mask = freqs > 8000.0
    if np.any(treble_mask):
        treble_boost[treble_mask] = level_diff * 0.05 * (
            (freqs[treble_mask] - 8000.0) / 12000.0
        )

    return bass_boost + treble_boost


if HAS_TORCH:

    class DifferentiableCompressor(nn.Module):
        """Differentiable single-band compressor for optimisation."""

        def __init__(self, sample_rate: int):
            super().__init__()
            self.sample_rate = sample_rate
            self.threshold_db = nn.Parameter(torch.tensor(-20.0))
            self.ratio = nn.Parameter(torch.tensor(4.0))
            self.attack_ms = nn.Parameter(torch.tensor(10.0))
            self.release_ms = nn.Parameter(torch.tensor(100.0))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Differentiable feed-forward compression (simplified).

            Uses smooth approximation for the envelope and gain curve
            to maintain differentiability.
            """
            # RMS envelope (differentiable)
            frame_size = max(1, int(self.sample_rate * 0.01))
            n_frames = x.shape[-1] // frame_size
            if n_frames == 0:
                return x
            trimmed = x[..., : n_frames * frame_size]
            frames = trimmed.reshape(*x.shape[:-1], n_frames, frame_size)
            rms = torch.sqrt(torch.mean(frames**2, dim=-1) + 1e-10)
            rms_db = 20.0 * torch.log10(rms + 1e-10)

            # Soft-knee compression (differentiable)
            ratio = torch.clamp(self.ratio, 1.0, 20.0)
            over = rms_db - self.threshold_db
            # Soft transition using softplus
            gain_reduction = torch.nn.functional.softplus(over) * (1.0 - 1.0 / ratio)
            gain_db = -gain_reduction
            gain_linear = 10.0 ** (gain_db / 20.0)

            # Expand gain to sample level
            gain_expanded = gain_linear.unsqueeze(-1).expand_as(frames)
            output = frames * gain_expanded
            result = output.reshape_as(trimmed)

            # Handle remaining samples
            if x.shape[-1] > trimmed.shape[-1]:
                remainder = x[..., trimmed.shape[-1]:]
                result = torch.cat([result, remainder], dim=-1)
            return result
