"""Unit tests for pipeline.dsp.dynamics — compressor and loudness compensation."""

import numpy as np
import pytest

from pipeline.dsp.dynamics import MultibandCompressor, equal_loudness_compensation

SR = 48000


class TestMultibandCompressor:

    def test_below_threshold_untouched(self):
        """Signal well below threshold should pass through mostly unchanged."""
        comp = MultibandCompressor(
            crossover_freqs=[200.0, 1000.0, 5000.0],
            sample_rate=SR,
            thresholds_db=[0.0, 0.0, 0.0, 0.0],  # 0 dBFS threshold
            ratios=[4.0, 4.0, 4.0, 4.0],
            attack_ms=[5.0, 5.0, 5.0, 5.0],
            release_ms=[50.0, 50.0, 50.0, 50.0],
        )
        # Very quiet signal (-60 dBFS)
        rng = np.random.default_rng(42)
        sig = rng.standard_normal(SR) * 0.001
        out = comp.process(sig)
        # RMS should be approximately preserved
        rms_in = np.sqrt(np.mean(sig ** 2))
        rms_out = np.sqrt(np.mean(out ** 2))
        assert rms_out / rms_in == pytest.approx(1.0, abs=0.3)

    def test_above_threshold_reduces_gain(self):
        """Signal above threshold should have reduced RMS."""
        comp = MultibandCompressor(
            crossover_freqs=[200.0, 1000.0, 5000.0],
            sample_rate=SR,
            thresholds_db=[-30.0, -30.0, -30.0, -30.0],
            ratios=[8.0, 8.0, 8.0, 8.0],
            attack_ms=[1.0, 1.0, 1.0, 1.0],
            release_ms=[20.0, 20.0, 20.0, 20.0],
        )
        # Loud signal
        rng = np.random.default_rng(42)
        sig = rng.standard_normal(SR * 2) * 0.5
        out = comp.process(sig)
        rms_in = np.sqrt(np.mean(sig ** 2))
        rms_out = np.sqrt(np.mean(out ** 2))
        # Output should be quieter
        assert rms_out < rms_in

    def test_preserves_length(self):
        comp = MultibandCompressor([1000.0], SR)
        sig = np.random.default_rng(42).standard_normal(SR)
        out = comp.process(sig)
        assert len(out) == len(sig)


class TestEqualLoudnessCompensation:

    def test_no_compensation_at_reference_level(self):
        freqs = np.array([50.0, 200.0, 1000.0, 8000.0, 16000.0])
        gain = equal_loudness_compensation(83.0, freqs, reference_level_db=83.0)
        np.testing.assert_allclose(gain, 0.0, atol=1e-10)

    def test_bass_boost_at_low_level(self):
        freqs = np.array([50.0, 100.0, 150.0, 199.0])
        gain = equal_loudness_compensation(60.0, freqs, reference_level_db=83.0)
        # Should boost bass frequencies below 200 Hz
        assert np.all(gain > 0.0)

    def test_treble_boost_at_low_level(self):
        freqs = np.array([10000.0, 15000.0, 20000.0])
        gain = equal_loudness_compensation(60.0, freqs, reference_level_db=83.0)
        assert np.all(gain > 0.0)

    def test_monotonic_bass_boost(self):
        """Lower frequencies should get more boost."""
        freqs = np.array([30.0, 60.0, 100.0, 150.0])
        gain = equal_loudness_compensation(60.0, freqs, reference_level_db=83.0)
        # Gain should decrease as frequency increases toward 200 Hz
        for i in range(len(gain) - 1):
            assert gain[i] >= gain[i + 1]
