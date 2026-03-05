"""Stage 4: Room Interaction and Early Reflections.

Addresses the room's contribution to the sound. DSP correction is
limited here — acoustic treatment is more effective. This stage:
- Analyses early reflections and computes clarity metrics (C50, C80)
- Applies gentle frequency-dependent compensation for average reflection effects
- Generates acoustic treatment recommendations
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..config import Stage4Config
from ..measurement.capture import compute_frequency_response
from ..perceptual.metrics import MultiScaleSpectralLoss
from .base import PipelineStage


def compute_clarity(
    ir: NDArray[np.float64],
    sample_rate: int,
    boundary_ms: float = 50.0,
) -> float:
    """Compute clarity metric (C50 or C80).

    Ratio of early energy to late energy in dB.
    C50: boundary at 50ms (speech), C80: boundary at 80ms (music).
    """
    boundary_samples = int(boundary_ms * sample_rate / 1000.0)
    peak_idx = np.argmax(np.abs(ir))

    early_end = min(peak_idx + boundary_samples, len(ir))
    early_energy = np.sum(ir[peak_idx:early_end] ** 2)
    late_energy = np.sum(ir[early_end:] ** 2)

    if late_energy < 1e-12:
        return 50.0  # essentially no late energy

    return 10.0 * np.log10(early_energy / late_energy)


def detect_early_reflections(
    ir: NDArray[np.float64],
    sample_rate: int,
    window_ms: float = 15.0,
    threshold_db: float = -15.0,
) -> list[dict[str, float]]:
    """Detect early reflections in the impulse response.

    Returns list of reflections with time of arrival and relative level.
    """
    peak_idx = np.argmax(np.abs(ir))
    peak_val = np.abs(ir[peak_idx])
    window_samples = int(window_ms * sample_rate / 1000.0)

    reflections = []
    search_end = min(peak_idx + window_samples, len(ir) - 1)
    abs_ir = np.abs(ir)

    # Skip the direct sound peak region
    min_gap = int(0.5 * sample_rate / 1000.0)  # at least 0.5ms after direct

    for i in range(peak_idx + min_gap, search_end):
        if abs_ir[i] > abs_ir[i - 1] and abs_ir[i] > abs_ir[i + 1]:
            level_db = 20.0 * np.log10(abs_ir[i] / peak_val + 1e-12)
            if level_db > threshold_db:
                time_ms = (i - peak_idx) * 1000.0 / sample_rate
                reflections.append({
                    "time_ms": float(time_ms),
                    "level_db": float(level_db),
                    "sample_idx": int(i),
                })

    return reflections


class Stage4RoomInteraction(PipelineStage):
    """Room interaction analysis and limited DSP correction."""

    def __init__(self, config: Stage4Config, sample_rate: int):
        self.config = config
        self.sample_rate = sample_rate
        self.spectral_loss = MultiScaleSpectralLoss()

    @property
    def name(self) -> str:
        return "Stage 4: Room Interaction"

    def assess(
        self,
        reference: NDArray[np.float64],
        measured: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, float]:
        loss = self.spectral_loss.score(reference, measured, sample_rate)
        return {"room_spectral_loss": loss}

    def analyse_room(
        self,
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Full room analysis: reflections, clarity, treatment recommendations."""
        c50 = compute_clarity(impulse_response, sample_rate, 50.0)
        c80 = compute_clarity(impulse_response, sample_rate, 80.0)
        reflections = detect_early_reflections(
            impulse_response, sample_rate, self.config.early_reflection_window_ms
        )

        recommendations = []
        if c50 < self.config.target_c50_db:
            recommendations.append(
                f"C50 is {c50:.1f} dB (target: {self.config.target_c50_db:.1f} dB). "
                "Consider absorption at first reflection points to improve speech clarity."
            )
        if c80 < self.config.target_c80_db:
            recommendations.append(
                f"C80 is {c80:.1f} dB (target: {self.config.target_c80_db:.1f} dB). "
                "Consider diffusion/absorption to improve musical clarity."
            )

        for ref in reflections:
            if ref["level_db"] > -10.0:
                # Strong early reflection
                distance_m = ref["time_ms"] * 0.343 / 2.0  # speed of sound / 2
                recommendations.append(
                    f"Strong reflection at {ref['time_ms']:.1f} ms "
                    f"({ref['level_db']:.1f} dB). Surface ~{distance_m:.2f} m away. "
                    "Place absorber/diffuser at the reflection point."
                )

        return {
            "c50_db": c50,
            "c80_db": c80,
            "early_reflections": reflections,
            "recommendations": recommendations,
        }

    def correct(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute room correction — limited to gentle tonal compensation."""
        analysis = self.analyse_room(impulse_response, sample_rate)

        # Compute frequency-dependent compensation for average reflection effects
        freqs, mag_db = compute_frequency_response(
            impulse_response, sample_rate, n_fft=8192
        )

        # Only apply gentle correction: reduce peaks caused by constructive
        # interference from reflections, but limit to 3 dB max
        from scipy.ndimage import uniform_filter1d
        smoothed = uniform_filter1d(mag_db, size=50)
        correction = np.clip(smoothed - mag_db, -3.0, 3.0)

        # Build correction as FIR filter
        correction_linear = 10.0 ** (correction / 20.0)
        n_fft = (len(correction_linear) - 1) * 2
        correction_spectrum = correction_linear * np.exp(
            -1j * np.linspace(0, np.pi, len(correction_linear))
            * n_fft / 2  # linear phase
        )
        correction_fir = np.fft.irfft(correction_spectrum, n=n_fft)
        # Window
        correction_fir *= np.hanning(n_fft)

        return {
            "analysis": analysis,
            "correction_fir": correction_fir,
            "iterations": 0,
        }

    def apply(
        self,
        audio: NDArray[np.float64],
        params: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Apply gentle room compensation."""
        if "correction_fir" in params:
            return np.convolve(audio, params["correction_fir"], mode="same")
        return audio.copy()
