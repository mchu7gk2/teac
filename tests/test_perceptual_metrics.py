"""Unit tests for perceptual metrics using test_vectors/perceptual_pairs.

Validates:
- identical pair scores zero/perfect on spectral loss
- Degradation ordering: noise_6dB worse than noise_20dB
- Tonal degradations worse than identical but better than heavy noise
- Temporal smear is detectable by spectral loss
"""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from pipeline.perceptual.metrics import MultiScaleSpectralLoss

PAIRS_DIR = Path(__file__).resolve().parent.parent / "test_vectors" / "perceptual_pairs"
SPECTRAL = MultiScaleSpectralLoss()
SR = 48000


def load_pair(name: str):
    ref_path = PAIRS_DIR / name / "reference.wav"
    deg_path = PAIRS_DIR / name / "degraded.wav"
    if not ref_path.exists():
        pytest.skip(f"Test vector {name} not generated; run 'make vectors'")
    ref, sr_ref = sf.read(ref_path, dtype="float64")
    deg, sr_deg = sf.read(deg_path, dtype="float64")
    return ref, deg, sr_ref


class TestIdenticalPair:
    """Identical pair should score zero (or near-zero) spectral loss."""

    def test_identical_loss_near_zero(self):
        ref, deg, sr = load_pair("identical")
        loss = SPECTRAL.score(ref, deg, sr)
        assert loss < 0.01, f"identical pair loss = {loss:.4f}, expected ~0"


class TestNoiseOrdering:
    """noise_6dB should score worse (higher loss) than noise_20dB."""

    def test_noise_6dB_worse_than_noise_20dB(self):
        ref_20, deg_20, sr = load_pair("noise_20dB")
        ref_6, deg_6, _ = load_pair("noise_6dB")
        loss_20 = SPECTRAL.score(ref_20, deg_20, sr)
        loss_6 = SPECTRAL.score(ref_6, deg_6, sr)
        assert loss_6 > loss_20, (
            f"noise_6dB loss ({loss_6:.4f}) should exceed noise_20dB ({loss_20:.4f})"
        )


class TestTonalDegradations:
    """Tonal changes should be detectable but less severe than heavy noise."""

    def test_bass_boost_worse_than_identical(self):
        ref_id, deg_id, sr = load_pair("identical")
        ref_bb, deg_bb, _ = load_pair("bass_boost_10dB")
        loss_id = SPECTRAL.score(ref_id, deg_id, sr)
        loss_bb = SPECTRAL.score(ref_bb, deg_bb, sr)
        assert loss_bb > loss_id

    def test_treble_cut_worse_than_identical(self):
        ref_id, deg_id, sr = load_pair("identical")
        ref_tc, deg_tc, _ = load_pair("treble_cut_8dB")
        loss_id = SPECTRAL.score(ref_id, deg_id, sr)
        loss_tc = SPECTRAL.score(ref_tc, deg_tc, sr)
        assert loss_tc > loss_id

    def test_tonal_better_than_heavy_noise(self):
        ref_bb, deg_bb, sr = load_pair("bass_boost_10dB")
        ref_6, deg_6, _ = load_pair("noise_6dB")
        loss_bb = SPECTRAL.score(ref_bb, deg_bb, sr)
        loss_6 = SPECTRAL.score(ref_6, deg_6, sr)
        assert loss_bb < loss_6, (
            f"bass_boost ({loss_bb:.4f}) should be less severe than noise_6dB ({loss_6:.4f})"
        )


class TestTemporalDegradations:
    """Temporal smear should be detectable by spectral loss."""

    def test_temporal_smear_worse_than_identical(self):
        ref_id, deg_id, sr = load_pair("identical")
        ref_ts, deg_ts, _ = load_pair("temporal_smear")
        loss_id = SPECTRAL.score(ref_id, deg_id, sr)
        loss_ts = SPECTRAL.score(ref_ts, deg_ts, sr)
        assert loss_ts > loss_id

    def test_comb_filtering_detectable(self):
        ref_id, deg_id, sr = load_pair("identical")
        ref_c, deg_c, _ = load_pair("comb_5ms")
        loss_id = SPECTRAL.score(ref_id, deg_id, sr)
        loss_c = SPECTRAL.score(ref_c, deg_c, sr)
        assert loss_c > loss_id


class TestRoomDegradation:
    """Room convolution should worsen spectral loss."""

    def test_room_worse_than_identical(self):
        ref_id, deg_id, sr = load_pair("identical")
        ref_r, deg_r, _ = load_pair("room_small")
        loss_id = SPECTRAL.score(ref_id, deg_id, sr)
        loss_r = SPECTRAL.score(ref_r, deg_r, sr)
        assert loss_r > loss_id


class TestDynamicDegradation:

    def test_clipping_detectable(self):
        ref_id, deg_id, sr = load_pair("identical")
        ref_cl, deg_cl, _ = load_pair("clipped_50pct")
        loss_id = SPECTRAL.score(ref_id, deg_id, sr)
        loss_cl = SPECTRAL.score(ref_cl, deg_cl, sr)
        assert loss_cl > loss_id
