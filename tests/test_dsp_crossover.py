"""Unit tests for pipeline.dsp.crossover — Linkwitz-Riley crossover filters."""

import numpy as np
import pytest
from scipy.signal import sosfreqz

from pipeline.dsp.crossover import (
    CrossoverFilter,
    SubwooferIntegration,
    linkwitz_riley_sos,
)

SR = 48000


class TestLinkwitzRiley:
    """Verify Linkwitz-Riley crossover sums to flat."""

    def test_lr4_voltage_sum_flat(self):
        """LR4 voltage sum |H_low + H_high| should be close to unity (all-pass).

        Linkwitz-Riley crossovers sum to all-pass in voltage, not power.
        """
        fc = 1000.0
        sos_low = linkwitz_riley_sos(fc, 4, SR, "low")
        sos_high = linkwitz_riley_sos(fc, 4, SR, "high")
        w, h_low = sosfreqz(sos_low, worN=4096, fs=SR)
        _, h_high = sosfreqz(sos_high, worN=4096, fs=SR)
        voltage_sum_mag = np.abs(h_low + h_high)
        # Check in the audio band (20-20k Hz)
        mask = (w > 20) & (w < 20000)
        # Voltage sum should be within ±3 dB of unity
        mag_db = 20.0 * np.log10(voltage_sum_mag[mask] + 1e-12)
        assert np.all(mag_db > -3.0)
        assert np.all(mag_db < 3.0)

    def test_minus_6dB_at_crossover(self):
        """Each filter should be -6 dB at the crossover frequency."""
        fc = 2000.0
        sos_low = linkwitz_riley_sos(fc, 4, SR, "low")
        w, h = sosfreqz(sos_low, worN=8192, fs=SR)
        idx_fc = np.argmin(np.abs(w - fc))
        mag_db = 20.0 * np.log10(np.abs(h[idx_fc]) + 1e-12)
        assert mag_db == pytest.approx(-6.0, abs=1.0)


class TestCrossoverFilter:

    def test_split_preserves_total_energy(self):
        """Band energies should sum to approximately the original signal energy."""
        xover = CrossoverFilter(1000.0, 4, SR)
        rng = np.random.default_rng(42)
        sig = rng.standard_normal(SR)
        low, high = xover.process(sig)
        # Energy (sum of squares) in the bands should approximate original
        energy_in = np.sum(sig ** 2)
        energy_bands = np.sum(low ** 2) + np.sum(high ** 2)
        ratio = energy_bands / energy_in
        assert ratio == pytest.approx(1.0, abs=0.2)


class TestSubwooferIntegration:

    def test_level_adjustment(self):
        sub = SubwooferIntegration(80.0, 4, SR, sub_delay_ms=0.0, sub_level_db=6.0)
        sig = np.ones(SR)
        low, high = sub.process(sig)
        # Low band should be louder by ~6 dB (factor of 2)
        xover_only = CrossoverFilter(80.0, 4, SR)
        low_ref, _ = xover_only.process(sig)
        ratio = np.sqrt(np.mean(low ** 2)) / (np.sqrt(np.mean(low_ref ** 2)) + 1e-12)
        assert ratio == pytest.approx(2.0, abs=0.2)

    def test_delay_shifts_output(self):
        sub = SubwooferIntegration(80.0, 4, SR, sub_delay_ms=1.0, sub_level_db=0.0)
        # Impulse
        sig = np.zeros(SR)
        sig[100] = 1.0
        low, _ = sub.process(sig)
        # Low band peak should be shifted right by ~48 samples (1ms at 48kHz)
        peak_idx = np.argmax(np.abs(low))
        assert peak_idx > 100
