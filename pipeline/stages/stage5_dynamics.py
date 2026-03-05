"""Stage 5: Dynamic Range and Loudness Management.

Addresses level-dependent behaviour:
- Multiband compression/limiting for driver protection
- Equal-loudness compensation (Fletcher-Munson)
- Maintains perceptual quality across listening levels
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import Stage5Config
from ..dsp.dynamics import MultibandCompressor, equal_loudness_compensation
from ..perceptual.metrics import MultiScaleSpectralLoss
from .base import PipelineStage


class Stage5DynamicsManagement(PipelineStage):
    """Dynamic range and loudness management."""

    def __init__(self, config: Stage5Config, sample_rate: int):
        self.config = config
        self.sample_rate = sample_rate
        self.spectral_loss = MultiScaleSpectralLoss()

    @property
    def name(self) -> str:
        return "Stage 5: Dynamics Management"

    def assess(
        self,
        reference: NDArray[np.float64],
        measured: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, float]:
        loss = self.spectral_loss.score(reference, measured, sample_rate)
        # RMS level comparison
        ref_rms = np.sqrt(np.mean(reference**2))
        meas_rms = np.sqrt(np.mean(measured**2))
        level_diff_db = 20.0 * np.log10(meas_rms / (ref_rms + 1e-12) + 1e-12)
        return {
            "dynamics_spectral_loss": loss,
            "level_diff_db": level_diff_db,
        }

    def correct(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute dynamics processing parameters."""
        cfg = self.config
        n_bands = len(cfg.crossover_freqs) + 1

        # Analyse the signal to set thresholds
        rms = np.sqrt(np.mean(reference**2))
        rms_db = 20.0 * np.log10(rms + 1e-12)

        # Set thresholds relative to RMS level
        thresholds = [rms_db + 6.0] * n_bands  # 6 dB above RMS
        ratios = [3.0] * n_bands
        attack_ms = [5.0, 5.0, 2.0, 1.0][:n_bands]
        release_ms = [100.0, 80.0, 50.0, 30.0][:n_bands]

        # Equal loudness compensation curve at a nominal 75 dB SPL
        n_fft = 8192
        freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        loudness_curve = equal_loudness_compensation(75.0, freqs)

        return {
            "crossover_freqs": cfg.crossover_freqs,
            "thresholds_db": thresholds,
            "ratios": ratios,
            "attack_ms": attack_ms,
            "release_ms": release_ms,
            "loudness_compensation": loudness_curve.tolist(),
            "loudness_freqs": freqs.tolist(),
            "iterations": 0,
        }

    def apply(
        self,
        audio: NDArray[np.float64],
        params: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Apply dynamics processing and loudness compensation."""
        result = audio.copy()

        # 1. Multiband compression
        compressor = MultibandCompressor(
            crossover_freqs=params["crossover_freqs"],
            sample_rate=self.sample_rate,
            thresholds_db=params["thresholds_db"],
            ratios=params["ratios"],
            attack_ms=params["attack_ms"],
            release_ms=params["release_ms"],
        )
        result = compressor.process(result)

        # 2. Equal-loudness compensation
        if self.config.loudness_compensation and "loudness_compensation" in params:
            loudness_curve = np.array(params["loudness_compensation"])
            # Apply as frequency-domain EQ
            n_fft = len(result)
            spectrum = np.fft.rfft(result, n=n_fft)
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate)
            # Interpolate curve to match FFT bins
            src_freqs = np.array(params["loudness_freqs"])
            gain_db = np.interp(freqs, src_freqs, loudness_curve)
            gain_linear = 10.0 ** (gain_db / 20.0)
            spectrum *= gain_linear
            result = np.fft.irfft(spectrum, n=n_fft)

        return result
