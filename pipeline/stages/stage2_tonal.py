"""Stage 2: Tonal Correction (Frequency Response Equalisation).

With bass under control, this stage addresses the broadband tonal
character. Correction includes:
- Broadband parametric EQ toward target curve
- Shelf filters for tilt correction
- Presence region weighting (1-5 kHz)
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import sosfilt

from ..config import Stage2Config
from ..dsp.biquad import ParametricEQ
from ..measurement.capture import compute_frequency_response
from ..perceptual.metrics import MultiScaleSpectralLoss
from .base import PipelineStage


def harman_target_curve(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Approximate the Harman target curve.

    A gentle downward slope from bass to treble with a slight
    presence region dip around 2-4 kHz. Based on the Harman research
    by Sean Olive et al.
    """
    target = np.zeros_like(freqs)
    # Bass shelf: +3 dB below 200 Hz, rolling off gently
    bass_mask = freqs < 200.0
    target[bass_mask] = 3.0

    # Transition 200-1000 Hz: gentle slope to 0
    mid_mask = (freqs >= 200.0) & (freqs < 1000.0)
    target[mid_mask] = 3.0 * (1.0 - (np.log10(freqs[mid_mask]) - np.log10(200.0))
                                / (np.log10(1000.0) - np.log10(200.0)))

    # Presence dip around 2-4 kHz: -1 dB
    presence_mask = (freqs >= 2000.0) & (freqs <= 4000.0)
    target[presence_mask] = -1.0

    # High frequency rolloff above 6 kHz
    hf_mask = freqs > 6000.0
    target[hf_mask] = -0.5 * np.log2(freqs[hf_mask] / 6000.0)

    return target


def flat_target_curve(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.zeros_like(freqs)


class Stage2TonalCorrection(PipelineStage):
    """Broadband tonal correction toward a target curve."""

    def __init__(self, config: Stage2Config, sample_rate: int):
        self.config = config
        self.sample_rate = sample_rate
        self.spectral_loss = MultiScaleSpectralLoss()

    @property
    def name(self) -> str:
        return "Stage 2: Tonal Correction"

    def _get_target_curve(
        self, freqs: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        if self.config.target_curve == "harman":
            return harman_target_curve(freqs)
        elif self.config.target_curve == "flat":
            return flat_target_curve(freqs)
        elif self.config.target_curve == "custom" and self.config.custom_target_file:
            data = np.loadtxt(self.config.custom_target_file)
            return np.interp(freqs, data[:, 0], data[:, 1])
        return flat_target_curve(freqs)

    def assess(
        self,
        reference: NDArray[np.float64],
        measured: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, float]:
        """Assess tonal quality across the full bandwidth."""
        full_loss = self.spectral_loss.score(reference, measured, sample_rate)
        presence_loss = self.spectral_loss.score(
            reference, measured, sample_rate, freq_range=(1000.0, 5000.0)
        )
        return {
            "tonal_spectral_loss": full_loss,
            "presence_spectral_loss": presence_loss,
        }

    def correct(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute tonal EQ by comparing measured response to target curve."""
        freqs, mag_db = compute_frequency_response(
            impulse_response, sample_rate, n_fft=8192
        )
        target = self._get_target_curve(freqs)

        # Error = target - measured (how much correction needed)
        error_db = target - mag_db

        # Focus on the configured frequency range
        mask = (freqs >= self.config.min_freq) & (freqs <= self.config.max_freq)
        eq_freqs = freqs[mask]
        eq_error = error_db[mask]

        # Clamp correction to max_correction_db
        eq_error = np.clip(eq_error, -self.config.max_correction_db, self.config.max_correction_db)

        # Sample at log-spaced bands
        band_freqs = np.logspace(
            np.log10(self.config.min_freq),
            np.log10(self.config.max_freq),
            self.config.num_eq_bands,
        )

        eq = ParametricEQ(sample_rate)
        bands = []
        for fc in band_freqs:
            # Interpolate error at this frequency
            gain_db = float(np.interp(fc, eq_freqs, eq_error))
            # Q: wider for broadband correction
            q = 1.0
            eq.add_band(fc, gain_db, q, "peaking")
            bands.append({"fc": float(fc), "gain_db": gain_db, "q": q})

        return {
            "eq_bands": bands,
            "eq_sos": eq.get_sos(),
            "target_curve": self.config.target_curve,
            "iterations": 0,
        }

    def apply(
        self,
        audio: NDArray[np.float64],
        params: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Apply tonal correction EQ."""
        if "eq_sos" in params and len(params["eq_sos"]) > 0:
            return sosfilt(params["eq_sos"], audio)
        return audio.copy()

    def correct_optimised(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Gradient-based tonal correction with CDPAM-weighted loss."""
        try:
            import torch
            from ..dsp.biquad import DifferentiableParametricEQ
        except ImportError:
            return self.correct(reference, impulse_response, sample_rate)

        cfg = self.config
        init_freqs = np.logspace(
            np.log10(cfg.min_freq), np.log10(cfg.max_freq), cfg.num_eq_bands
        ).tolist()

        eq = DifferentiableParametricEQ(
            num_bands=cfg.num_eq_bands,
            sample_rate=sample_rate,
            init_freqs=init_freqs,
            cuts_only=False,
        )
        optimizer = torch.optim.Adam(eq.parameters(), lr=cfg.learning_rate)

        ref_t = torch.tensor(reference, dtype=torch.float32)
        ir_t = torch.tensor(impulse_response, dtype=torch.float32)

        # Target curve for frequency-domain comparison
        n_fft = len(reference)
        freqs_t = torch.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
        target = torch.tensor(
            self._get_target_curve(freqs_t.numpy()), dtype=torch.float32
        )

        # Presence region weighting
        weight = torch.ones_like(freqs_t)
        presence_mask = (freqs_t >= 1000.0) & (freqs_t <= 5000.0)
        weight[presence_mask] = cfg.presence_weight

        best_loss = float("inf")
        best_params = None

        for _ in range(cfg.max_iterations):
            optimizer.zero_grad()

            corrected = eq(ref_t)
            n_conv = corrected.shape[-1] + ir_t.shape[-1] - 1
            corrected_in_room = torch.fft.irfft(
                torch.fft.rfft(corrected, n=n_conv)
                * torch.fft.rfft(ir_t, n=n_conv),
                n=n_conv,
            )[: len(reference)]

            # Spectral error relative to target
            spec_cor = torch.abs(torch.fft.rfft(corrected_in_room))
            spec_ref = torch.abs(torch.fft.rfft(ref_t))
            # Error in dB relative to target curve
            cor_db = 20 * torch.log10(spec_cor + 1e-7)
            ref_db = 20 * torch.log10(spec_ref + 1e-7) + target
            loss = torch.mean(weight * (cor_db - ref_db) ** 2)

            loss.backward()
            optimizer.step()

            if float(loss) < best_loss:
                best_loss = float(loss)
                best_params = eq.get_params_summary()

        peq = ParametricEQ(sample_rate)
        for band in best_params:
            gain = np.clip(band["gain_db"], -cfg.max_correction_db, cfg.max_correction_db)
            peq.add_band(band["fc_hz"], gain, band["q"], "peaking")

        return {
            "eq_bands": best_params,
            "eq_sos": peq.get_sos(),
            "target_curve": cfg.target_curve,
            "iterations": cfg.max_iterations,
            "final_loss": best_loss,
        }
