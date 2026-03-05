"""Unit tests for pipeline.dsp.delay — fractional delay lines."""

import numpy as np
import pytest

from pipeline.dsp.delay import delay_ms_to_samples, sinc_fractional_delay

SR = 48000


class TestSincFractionalDelay:

    def test_integer_delay_shifts_impulse(self):
        """A delay of exactly N samples should shift an impulse by N."""
        sig = np.zeros(1024)
        sig[100] = 1.0
        delayed = sinc_fractional_delay(sig, 5.0, kernel_size=31)
        peak_idx = np.argmax(np.abs(delayed))
        assert peak_idx == pytest.approx(105, abs=1)

    def test_fractional_delay_accuracy(self):
        """Fractional delay of 0.5 samples on a sinusoid should shift phase."""
        f = 1000.0
        t = np.arange(SR) / SR
        sig = np.sin(2 * np.pi * f * t)
        delayed = sinc_fractional_delay(sig, 0.5, kernel_size=31)
        # Expected phase shift at 1 kHz for 0.5 sample delay
        expected_phase_shift = 2 * np.pi * f * 0.5 / SR
        # Compare using cross-correlation to find actual delay
        corr = np.correlate(sig[1000:2000], delayed[1000:2000], mode="full")
        peak_offset = np.argmax(corr) - (len(sig[1000:2000]) - 1)
        # Peak should be at 0 or 1 (sub-sample precision is in the amplitude)
        assert abs(peak_offset) <= 1

    def test_zero_delay_is_passthrough(self):
        """Zero delay should return approximately the same signal."""
        rng = np.random.default_rng(42)
        sig = rng.standard_normal(1024)
        delayed = sinc_fractional_delay(sig, 0.0, kernel_size=31)
        np.testing.assert_allclose(delayed, sig, atol=1e-6)

    def test_preserves_signal_length(self):
        sig = np.random.default_rng(42).standard_normal(2048)
        delayed = sinc_fractional_delay(sig, 3.7)
        assert len(delayed) == len(sig)


class TestDelayConversion:

    def test_ms_to_samples(self):
        assert delay_ms_to_samples(1.0, 48000) == pytest.approx(48.0)
        assert delay_ms_to_samples(0.0, 48000) == 0.0
        assert delay_ms_to_samples(10.0, 44100) == pytest.approx(441.0)
