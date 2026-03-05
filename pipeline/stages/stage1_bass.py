"""Stage 1: Low-Frequency / Bass Management.

Tackles bass problems first because they are the most energetic,
most room-dependent, and most likely to mask deficiencies at higher
frequencies. Correction includes:
- Modal peak reduction (parametric EQ, cuts only)
- Subwoofer integration (level, delay, crossover)
- Subsonic protection (highpass filter)
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import sosfilt

from ..config import Stage1Config
from ..dsp.biquad import (
    ParametricEQ,
    biquad_peaking_coeffs,
    butterworth_highpass_sos,
)
from ..dsp.crossover import SubwooferIntegration
from ..measurement.capture import compute_frequency_response
from ..perceptual.metrics import MultiScaleSpectralLoss
from .base import PipelineStage


class Stage1BassManagement(PipelineStage):
    """Low-frequency correction: modal EQ, subwoofer alignment, HP filter."""

    def __init__(self, config: Stage1Config, sample_rate: int):
        self.config = config
        self.sample_rate = sample_rate
        self.spectral_loss = MultiScaleSpectralLoss(fft_sizes=[4096, 2048, 1024])

    @property
    def name(self) -> str:
        return "Stage 1: Bass Management"

    def assess(
        self,
        reference: NDArray[np.float64],
        measured: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, float]:
        """Assess bass quality using spectral loss in the LF region."""
        loss = self.spectral_loss.score(
            reference, measured, sample_rate, freq_range=(20.0, 300.0)
        )
        return {"lf_spectral_loss": loss}

    def _detect_modes(
        self,
        impulse_response: NDArray[np.float64],
    ) -> list[dict[str, float]]:
        """Detect room modes as spectral peaks in the low-frequency region."""
        freqs, mag_db = compute_frequency_response(
            impulse_response, self.sample_rate, n_fft=8192
        )

        # Focus on LF region
        mask = (freqs >= self.config.min_freq) & (freqs <= self.config.max_freq)
        lf_freqs = freqs[mask]
        lf_mag = mag_db[mask]

        # Smooth the response for peak detection
        from scipy.ndimage import uniform_filter1d
        smoothed = uniform_filter1d(lf_mag, size=10)

        # Find peaks (modes) that exceed the smoothed response
        peaks = []
        for i in range(1, len(lf_mag) - 1):
            if (
                lf_mag[i] > lf_mag[i - 1]
                and lf_mag[i] > lf_mag[i + 1]
                and lf_mag[i] - smoothed[i] > 3.0  # at least 3 dB above smoothed
            ):
                peak_gain = -(lf_mag[i] - smoothed[i])  # negative = cut
                # Estimate Q from peak width
                half_power = lf_mag[i] - 3.0
                left = right = i
                while left > 0 and lf_mag[left] > half_power:
                    left -= 1
                while right < len(lf_mag) - 1 and lf_mag[right] > half_power:
                    right += 1
                bandwidth = lf_freqs[right] - lf_freqs[left]
                q = lf_freqs[i] / max(bandwidth, 1.0)
                q = np.clip(q, *self.config.q_range)

                peaks.append({
                    "fc": float(lf_freqs[i]),
                    "gain_db": float(np.clip(peak_gain, self.config.max_cut_db, 0.0)),
                    "q": float(q),
                })

        # Keep only the strongest peaks up to num_eq_bands
        peaks.sort(key=lambda p: p["gain_db"])
        return peaks[: self.config.num_eq_bands]

    def correct(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute bass correction parameters."""
        modes = self._detect_modes(impulse_response)

        # Build parametric EQ
        eq = ParametricEQ(self.sample_rate)
        for mode in modes:
            eq.add_band(mode["fc"], mode["gain_db"], mode["q"], "peaking")

        # Highpass protection filter
        hp_sos = butterworth_highpass_sos(
            self.config.highpass_freq, self.config.highpass_order, self.sample_rate
        )

        return {
            "eq_bands": modes,
            "eq_sos": eq.get_sos(),
            "hp_sos": hp_sos,
            "iterations": 0,
        }

    def apply(
        self,
        audio: NDArray[np.float64],
        params: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Apply bass management DSP chain."""
        result = audio.copy()

        # 1. Highpass protection filter
        if "hp_sos" in params and len(params["hp_sos"]) > 0:
            result = sosfilt(params["hp_sos"], result)

        # 2. Modal EQ (cuts)
        if "eq_sos" in params and len(params["eq_sos"]) > 0:
            result = sosfilt(params["eq_sos"], result)

        return result

    def correct_optimised(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Gradient-based optimisation of bass EQ using differentiable biquads.

        Requires PyTorch. Falls back to mode detection if unavailable.
        """
        try:
            import torch
            from ..dsp.biquad import DifferentiableParametricEQ
        except ImportError:
            return self.correct(reference, impulse_response, sample_rate)

        cfg = self.config
        # Initial frequencies: log-spaced in bass region
        init_freqs = np.logspace(
            np.log10(cfg.min_freq), np.log10(cfg.max_freq), cfg.num_eq_bands
        ).tolist()

        eq = DifferentiableParametricEQ(
            num_bands=cfg.num_eq_bands,
            sample_rate=sample_rate,
            init_freqs=init_freqs,
            cuts_only=True,
        )
        optimizer = torch.optim.Adam(eq.parameters(), lr=cfg.learning_rate)

        ref_t = torch.tensor(reference, dtype=torch.float32)
        ir_t = torch.tensor(impulse_response, dtype=torch.float32)

        best_loss = float("inf")
        best_params = None

        for iteration in range(cfg.max_iterations):
            optimizer.zero_grad()

            # Apply EQ then convolve with room IR
            corrected = eq(ref_t)
            # Frequency-domain convolution with IR
            n_fft = corrected.shape[-1] + ir_t.shape[-1] - 1
            corrected_in_room = torch.fft.irfft(
                torch.fft.rfft(corrected, n=n_fft)
                * torch.fft.rfft(ir_t, n=n_fft),
                n=n_fft,
            )[: len(reference)]

            # Multi-scale spectral loss in LF region
            loss = torch.tensor(0.0)
            for fft_size in [4096, 2048, 1024]:
                hop = fft_size // 4
                n_frames = (len(reference) - fft_size) // hop
                if n_frames <= 0:
                    continue
                window = torch.hann_window(fft_size)
                for f in range(min(n_frames, 10)):
                    start = f * hop
                    ref_frame = ref_t[start : start + fft_size] * window
                    cor_frame = corrected_in_room[start : start + fft_size] * window

                    ref_spec = torch.abs(torch.fft.rfft(ref_frame))
                    cor_spec = torch.abs(torch.fft.rfft(cor_frame))

                    # Mask to LF only
                    freqs = torch.fft.rfftfreq(fft_size, d=1.0 / sample_rate)
                    lf_mask = freqs <= 300.0
                    loss += torch.mean(
                        torch.abs(
                            torch.log(cor_spec[lf_mask] + 1e-7)
                            - torch.log(ref_spec[lf_mask] + 1e-7)
                        )
                    )

            loss.backward()
            optimizer.step()

            if float(loss) < best_loss:
                best_loss = float(loss)
                best_params = eq.get_params_summary()

        # Convert to numpy SOS for application
        peq = ParametricEQ(sample_rate)
        for band in best_params:
            peq.add_band(band["fc_hz"], band["gain_db"], band["q"], "peaking")

        hp_sos = butterworth_highpass_sos(
            cfg.highpass_freq, cfg.highpass_order, sample_rate
        )

        return {
            "eq_bands": best_params,
            "eq_sos": peq.get_sos(),
            "hp_sos": hp_sos,
            "iterations": cfg.max_iterations,
            "final_loss": best_loss,
        }
