"""Regression test: Stage 3 should not worsen spectral loss.

Validates the fix for the excess-phase FIR regression described in TOMORROW.md.
With excess_phase_correction disabled (default), Stage 3 should improve or at
least not regress the spectral loss.
"""

import numpy as np
import pytest

from pipeline.config import Stage3Config
from pipeline.perceptual.metrics import MultiScaleSpectralLoss
from pipeline.stages.stage3_temporal import Stage3TemporalCorrection

SR = 48000


def _synthetic_ir(sr: int = SR, duration_s: float = 0.3) -> np.ndarray:
    """Create a synthetic IR with a resonance for Stage 3 to fix."""
    n = int(sr * duration_s)
    ir = np.zeros(n)
    # Direct sound
    ir[0] = 1.0
    # Early reflection
    ir[int(0.003 * sr)] = 0.4
    # Resonance at 3 kHz (damped sinusoid)
    t = np.arange(n) / sr
    ir += 0.15 * np.sin(2 * np.pi * 3000 * t) * np.exp(-t / 0.02)
    # Decay tail
    ir += 0.05 * np.random.default_rng(42).standard_normal(n) * np.exp(-t / 0.1)
    return ir


class TestStage3NoRegression:

    def test_bypass_excess_phase_no_regression(self):
        """With excess_phase_correction=False, applying Stage 3 should not
        increase spectral loss on a synthetic IR."""
        config = Stage3Config(excess_phase_correction=False)
        stage = Stage3TemporalCorrection(config, SR)

        ir = _synthetic_ir()
        rng = np.random.default_rng(99)
        ref = rng.standard_normal(SR * 2)

        # Simulate room
        measured = np.convolve(ref, ir, mode="full")[: len(ref)]

        loss_before = MultiScaleSpectralLoss().score(ref, measured, SR)

        params = stage.correct(ref, ir, SR)
        corrected = stage.apply(ref, params)
        corrected_measured = np.convolve(corrected, ir, mode="full")[: len(corrected)]

        loss_after = MultiScaleSpectralLoss().score(ref, corrected_measured, SR)

        # Should not regress (small tolerance for numerical noise)
        assert loss_after <= loss_before + 0.05, (
            f"Stage 3 regressed: {loss_before:.4f} -> {loss_after:.4f}"
        )

    def test_excess_phase_fir_unit_dc_gain(self):
        """The excess-phase FIR should have unit DC gain."""
        config = Stage3Config(excess_phase_correction=True)
        stage = Stage3TemporalCorrection(config, SR)
        ir = _synthetic_ir()
        fir = stage._compute_excess_phase_fir(ir)
        dc_gain = np.sum(fir)
        assert dc_gain == pytest.approx(1.0, abs=0.05)
