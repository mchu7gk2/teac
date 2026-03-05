"""Predefined target curves for tonal correction."""

import numpy as np
from numpy.typing import NDArray


def harman_2019_over_ear(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Harman 2019 target curve for over-ear headphones.

    Based on Olive, Welti, McMullin (2013, 2015) and updates.
    Adapted here as a speaker target by removing HRTF-related features.
    """
    from ..stages.stage2_tonal import harman_target_curve
    return harman_target_curve(freqs)


def bk_house_curve(freqs: NDArray[np.float64]) -> NDArray[np.float64]:
    """Brüel & Kjær house curve (classic gentle slope).

    Traditional studio monitoring target: flat to 2 kHz,
    then -1 dB/octave above.
    """
    target = np.zeros_like(freqs)
    mask = freqs > 2000.0
    target[mask] = -3.32 * np.log10(freqs[mask] / 2000.0)  # -1 dB/octave ≈ -3.32*log10
    return target


def flat_with_bass_tilt(
    freqs: NDArray[np.float64], bass_boost_db: float = 3.0
) -> NDArray[np.float64]:
    """Flat response with adjustable bass tilt."""
    target = np.zeros_like(freqs)
    mask = freqs < 200.0
    target[mask] = bass_boost_db * (1.0 - freqs[mask] / 200.0)
    return target
