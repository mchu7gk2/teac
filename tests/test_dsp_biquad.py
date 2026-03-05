"""Unit tests for pipeline.dsp.biquad — parametric EQ filters."""

import numpy as np
import pytest
from scipy.signal import sosfreqz

from pipeline.dsp.biquad import (
    ParametricEQ,
    biquad_highpass_coeffs,
    biquad_highshelf_coeffs,
    biquad_lowshelf_coeffs,
    biquad_peaking_coeffs,
    butterworth_highpass_sos,
)

SR = 48000


class TestPeakingFilter:
    """Verify peaking EQ boosts/cuts at the correct frequency."""

    def test_boost_at_center_frequency(self):
        fc, gain_db, q = 1000.0, 6.0, 2.0
        sos = biquad_peaking_coeffs(fc, gain_db, q, SR).reshape(1, 6)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
        idx_fc = np.argmin(np.abs(w - fc))
        assert mag_db[idx_fc] == pytest.approx(gain_db, abs=0.5)

    def test_cut_at_center_frequency(self):
        fc, gain_db, q = 4000.0, -10.0, 4.0
        sos = biquad_peaking_coeffs(fc, gain_db, q, SR).reshape(1, 6)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
        idx_fc = np.argmin(np.abs(w - fc))
        assert mag_db[idx_fc] == pytest.approx(gain_db, abs=0.5)

    def test_unity_at_dc(self):
        sos = biquad_peaking_coeffs(1000.0, 6.0, 2.0, SR).reshape(1, 6)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        assert 20.0 * np.log10(np.abs(h[0]) + 1e-12) == pytest.approx(0.0, abs=0.1)

    def test_zero_gain_is_passthrough(self):
        sos = biquad_peaking_coeffs(1000.0, 0.0, 2.0, SR).reshape(1, 6)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
        np.testing.assert_allclose(mag_db, 0.0, atol=1e-6)


class TestShelfFilters:

    def test_lowshelf_boosts_below_fc(self):
        sos = biquad_lowshelf_coeffs(200.0, 6.0, 0.707, SR).reshape(1, 6)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
        # Well below fc should approach gain_db
        idx_low = np.argmin(np.abs(w - 50.0))
        assert mag_db[idx_low] > 4.0

    def test_highshelf_boosts_above_fc(self):
        sos = biquad_highshelf_coeffs(8000.0, 6.0, 0.707, SR).reshape(1, 6)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
        idx_high = np.argmin(np.abs(w - 18000.0))
        assert mag_db[idx_high] > 4.0


class TestHighpass:

    def test_attenuates_below_fc(self):
        sos = biquad_highpass_coeffs(100.0, 0.707, SR).reshape(1, 6)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
        idx_50 = np.argmin(np.abs(w - 50.0))
        assert mag_db[idx_50] < -3.0

    def test_butterworth_highpass(self):
        sos = butterworth_highpass_sos(100.0, 4, SR)
        w, h = sosfreqz(sos, worN=8192, fs=SR)
        mag_db = 20.0 * np.log10(np.abs(h) + 1e-12)
        idx_fc = np.argmin(np.abs(w - 100.0))
        # Butterworth is -3 dB at fc
        assert mag_db[idx_fc] == pytest.approx(-3.0, abs=0.5)


class TestParametricEQ:

    def test_empty_eq_is_passthrough(self):
        eq = ParametricEQ(SR)
        sig = np.random.default_rng(42).standard_normal(SR)
        out = eq.process(sig)
        np.testing.assert_allclose(out, sig)

    def test_process_applies_bands(self):
        eq = ParametricEQ(SR)
        eq.add_band(1000.0, 6.0, 2.0, "peaking")
        sig = np.random.default_rng(42).standard_normal(SR)
        out = eq.process(sig)
        # Output should differ from input
        assert not np.allclose(out, sig)

    def test_frequency_response_shape(self):
        eq = ParametricEQ(SR)
        eq.add_band(1000.0, 6.0, 2.0, "peaking")
        freqs, mag_db = eq.frequency_response(n_fft=8192)
        assert len(freqs) == 8192 // 2 + 1
        assert len(mag_db) == len(freqs)
        idx_fc = np.argmin(np.abs(freqs - 1000.0))
        assert mag_db[idx_fc] == pytest.approx(6.0, abs=0.5)
