"""Stage 3: Temporal and Phase Correction.

Addresses time-domain issues that commercial systems often handle poorly:
- Driver time alignment (fractional delay)
- Group delay variations from crossovers
- Excess phase correction (mixed-phase FIR)
- Resonance damping (high-Q notch filters)
"""

from typing import Any

import numpy as np
from numpy.typing import NDArray
from scipy.signal import sosfilt, group_delay

from ..config import Stage3Config
from ..dsp.biquad import ParametricEQ, biquad_peaking_coeffs
from ..dsp.delay import sinc_fractional_delay
from ..measurement.capture import (
    compute_frequency_response,
    cumulative_spectral_decay,
)
from ..perceptual.metrics import MultiScaleSpectralLoss
from .base import PipelineStage


class Stage3TemporalCorrection(PipelineStage):
    """Temporal and phase correction: delay alignment, resonance damping."""

    def __init__(self, config: Stage3Config, sample_rate: int):
        self.config = config
        self.sample_rate = sample_rate
        self.spectral_loss = MultiScaleSpectralLoss()

    @property
    def name(self) -> str:
        return "Stage 3: Temporal Correction"

    def assess(
        self,
        reference: NDArray[np.float64],
        measured: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, float]:
        """Assess temporal quality using IR shape comparison."""
        loss = self.spectral_loss.score(reference, measured, sample_rate)
        return {"temporal_spectral_loss": loss}

    def _detect_resonances(
        self,
        impulse_response: NDArray[np.float64],
    ) -> list[dict[str, float]]:
        """Detect resonances from the cumulative spectral decay (waterfall).

        Resonances appear as frequencies where energy decays slowly
        compared to surrounding frequencies.
        """
        freqs, time_ms, decay = cumulative_spectral_decay(
            impulse_response, self.sample_rate
        )

        resonances = []
        if len(time_ms) < 3:
            return resonances

        # Compare energy at t=0 vs t=2 (third time slice)
        initial = decay[0, :]
        later = decay[min(2, len(decay) - 1), :]
        decay_rate = initial - later  # higher = faster decay (good)

        # Find frequencies with slow decay (potential resonances)
        median_decay = np.median(decay_rate)
        for i in range(1, len(freqs) - 1):
            if freqs[i] < 100 or freqs[i] > 15000:
                continue
            # Resonance: decays slower than median by > 6 dB
            if decay_rate[i] < median_decay - 6.0:
                # Notch filter to damp this resonance
                excess_db = median_decay - decay_rate[i]
                gain_db = -min(excess_db, 12.0)
                q = max(self.config.notch_q_range[0], freqs[i] / 50.0)
                q = min(q, self.config.notch_q_range[1])
                resonances.append({
                    "fc": float(freqs[i]),
                    "gain_db": float(gain_db),
                    "q": float(q),
                })

        # Keep strongest
        resonances.sort(key=lambda r: r["gain_db"])
        return resonances[: self.config.max_notch_bands]

    def _estimate_driver_delay(
        self,
        impulse_response: NDArray[np.float64],
    ) -> float:
        """Estimate optimal driver delay from the impulse response.

        Looks for the time offset between the main peak and any
        secondary peak that indicates a physically offset driver.
        """
        peak_idx = np.argmax(np.abs(impulse_response))
        # Look for secondary peak within the delay range
        max_delay_samples = int(
            self.config.max_driver_delay_ms * self.sample_rate / 1000.0
        )
        search_region = impulse_response[
            peak_idx : peak_idx + max_delay_samples
        ]
        if len(search_region) < 2:
            return 0.0

        # Use the autocorrelation to find alignment
        abs_ir = np.abs(search_region)
        # Find significant secondary peaks
        threshold = 0.3 * abs_ir[0]
        secondary_peaks = []
        for i in range(1, len(abs_ir) - 1):
            if (
                abs_ir[i] > abs_ir[i - 1]
                and abs_ir[i] > abs_ir[i + 1]
                and abs_ir[i] > threshold
            ):
                secondary_peaks.append(i)

        if not secondary_peaks:
            return 0.0

        # Return delay to align with the first significant secondary peak
        delay_samples = secondary_peaks[0]
        return delay_samples * 1000.0 / self.sample_rate

    def correct(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute temporal correction parameters."""
        # Detect resonances for notch filtering
        resonances = self._detect_resonances(impulse_response)

        # Build notch EQ
        eq = ParametricEQ(sample_rate)
        for res in resonances:
            eq.add_band(res["fc"], res["gain_db"], res["q"], "peaking")

        # Estimate driver delay
        driver_delay_ms = self._estimate_driver_delay(impulse_response)

        # Compute excess phase correction FIR (if enabled)
        params: dict[str, Any] = {
            "resonances": resonances,
            "notch_sos": eq.get_sos(),
            "driver_delay_ms": driver_delay_ms,
            "iterations": 0,
        }
        if self.config.excess_phase_correction:
            params["excess_phase_fir"] = self._compute_excess_phase_fir(
                impulse_response
            )

        return params

    def _compute_excess_phase_fir(
        self,
        impulse_response: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Compute a short FIR filter to correct excess (non-minimum) phase.

        Decomposes the IR into minimum-phase and excess-phase components,
        then creates a correction filter for the excess phase only.
        Uses the cepstral method: the minimum-phase spectrum shares the
        measured magnitude but has phase = -imag(hilbert(log|H|)).
        """
        n_fft = max(len(impulse_response), 2048)
        # Ensure power-of-2 for clean cepstral windowing
        n_fft = int(2 ** np.ceil(np.log2(n_fft)))

        spectrum = np.fft.rfft(impulse_response, n=n_fft)
        magnitude = np.abs(spectrum)
        phase = np.angle(spectrum)

        # Minimum phase via cepstral method on the full (two-sided) log spectrum.
        # Build a full-length log-magnitude spectrum so irfft gives a real cepstrum.
        log_mag = np.log(np.maximum(magnitude, 1e-12))

        # Reconstruct real cepstrum from the one-sided log magnitude
        cepstrum = np.fft.irfft(log_mag, n=n_fft)

        # Causal window: keep n=0 as-is, double the causal half, zero the anti-causal
        causal_window = np.zeros(n_fft)
        causal_window[0] = 1.0
        causal_window[1 : n_fft // 2] = 2.0
        causal_window[n_fft // 2] = 1.0

        # The minimum-phase is the imaginary part of rfft(causal_cepstrum)
        analytic_spec = np.fft.rfft(cepstrum * causal_window, n=n_fft)
        min_phase = -np.imag(analytic_spec)

        # Excess phase = total phase - minimum phase
        excess_phase = phase - min_phase

        # Unwrap to avoid 2*pi jumps that inflate the correction filter
        excess_phase = np.unwrap(excess_phase)

        # Only correct moderate excess phase; clip extremes to limit artefacts
        excess_phase = np.clip(excess_phase, -np.pi, np.pi)

        # Create all-pass correction filter (unit magnitude, conjugate phase)
        correction_spectrum = np.exp(-1j * excess_phase)
        correction_ir = np.fft.irfft(correction_spectrum, n=n_fft)

        # The correction IR is an all-pass with its energy spread around index 0.
        # Roll so the peak sits at the centre of our extraction window.
        n_taps = self.config.fir_taps
        half_taps = n_taps // 2
        fir = np.roll(correction_ir, half_taps)[:n_taps]

        # Apply a raised-cosine window to taper the edges cleanly
        fir *= np.hanning(n_taps)

        # Normalise to unit DC gain (sum of coefficients = 1) so the
        # filter doesn't change the overall level of the signal.
        dc_gain = np.sum(fir)
        if abs(dc_gain) > 1e-12:
            fir /= dc_gain

        return fir

    def apply(
        self,
        audio: NDArray[np.float64],
        params: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Apply temporal corrections."""
        result = audio.copy()

        # 1. Driver delay alignment
        if params.get("driver_delay_ms", 0.0) > 0.01:
            delay_samples = params["driver_delay_ms"] * self.sample_rate / 1000.0
            result = sinc_fractional_delay(result, delay_samples)

        # 2. Excess phase correction FIR
        if "excess_phase_fir" in params:
            fir = params["excess_phase_fir"]
            result = np.convolve(result, fir, mode="same")

        # 3. Resonance damping notch filters
        if "notch_sos" in params and len(params["notch_sos"]) > 0:
            result = sosfilt(params["notch_sos"], result)

        return result
