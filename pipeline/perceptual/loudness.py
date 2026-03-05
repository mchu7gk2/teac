"""Zwicker loudness and sharpness via MoSQITo.

Wraps vendor/mosqito to provide:
- Zwicker specific loudness (sones/Bark) for bass assessment (Stage 1)
- Sharpness (acum) for tonal balance assessment
- Overall loudness (sones) for dynamics/loudness compensation (Stage 5)
"""

import numpy as np
from numpy.typing import NDArray


def _check_mosqito():
    """Check if mosqito is importable."""
    try:
        import mosqito  # noqa: F401
        return True
    except ImportError:
        return False


HAS_MOSQITO = _check_mosqito()


class ZwickerLoudness:
    """Zwicker loudness model using MoSQITo.

    Computes time-varying specific loudness (sones per Bark band)
    and overall loudness according to ISO 532-1.
    """

    def __init__(self, field_type: str = "free"):
        """
        Args:
            field_type: "free" for free-field (loudspeaker) or "diffuse"
                       for diffuse-field (room) conditions.
        """
        self.field_type = field_type
        if not HAS_MOSQITO:
            raise ImportError(
                "mosqito not installed. Install via: pip install mosqito "
                "or use vendor/mosqito."
            )

    def loudness(
        self,
        signal: NDArray[np.float64],
        sample_rate: int = 48000,
    ) -> dict[str, float | NDArray[np.float64]]:
        """Compute Zwicker loudness for a stationary signal.

        Returns:
            dict with keys:
                - 'loudness_sones': overall loudness in sones
                - 'specific_loudness': specific loudness per Bark band (array)
                - 'bark_axis': Bark band center frequencies
        """
        from mosqito.sq_metrics import loudness_zwtv

        # mosqito expects mono float array
        sig = np.asarray(signal, dtype=np.float64)
        if sig.ndim > 1:
            sig = sig[:, 0]

        N, N_specific, bark_axis, time_axis = loudness_zwtv(
            sig, sample_rate, field_type=self.field_type
        )

        return {
            "loudness_sones": float(np.mean(N)),
            "loudness_max_sones": float(np.max(N)),
            "specific_loudness": np.mean(N_specific, axis=0) if N_specific.ndim > 1 else N_specific,
            "bark_axis": bark_axis,
            "loudness_vs_time": N,
            "time_axis": time_axis,
        }

    def sharpness(
        self,
        signal: NDArray[np.float64],
        sample_rate: int = 48000,
    ) -> float:
        """Compute Zwicker sharpness in acum.

        Sharpness quantifies the high-frequency content weighting.
        Useful for tonal balance assessment.
        """
        from mosqito.sq_metrics import sharpness_din_tv

        sig = np.asarray(signal, dtype=np.float64)
        if sig.ndim > 1:
            sig = sig[:, 0]

        S, time_axis = sharpness_din_tv(sig, sample_rate, field_type=self.field_type)
        return float(np.mean(S))


def assess_bass_loudness(
    reference: NDArray[np.float64],
    measured: NDArray[np.float64],
    sample_rate: int = 48000,
) -> dict[str, float]:
    """Assess low-frequency loudness balance for Stage 1.

    Compares specific loudness in the bass region (Bark 1-5, roughly 20-500 Hz)
    between reference and measured signals.

    Returns:
        dict with bass loudness metrics.
    """
    if not HAS_MOSQITO:
        return {"error": "mosqito not available", "bass_loudness_diff": float("nan")}

    zl = ZwickerLoudness()

    ref_result = zl.loudness(reference, sample_rate)
    meas_result = zl.loudness(measured, sample_rate)

    # Compare specific loudness in bass Bark bands (1-5)
    bass_bands = min(5, len(ref_result["specific_loudness"]))
    ref_bass = np.sum(ref_result["specific_loudness"][:bass_bands])
    meas_bass = np.sum(meas_result["specific_loudness"][:bass_bands])

    return {
        "ref_loudness_sones": ref_result["loudness_sones"],
        "meas_loudness_sones": meas_result["loudness_sones"],
        "ref_bass_loudness": float(ref_bass),
        "meas_bass_loudness": float(meas_bass),
        "bass_loudness_diff": float(meas_bass - ref_bass),
        "ref_sharpness": zl.sharpness(reference, sample_rate),
        "meas_sharpness": zl.sharpness(measured, sample_rate),
    }


def compute_loudness_compensation(
    signal: NDArray[np.float64],
    target_loudness_sones: float,
    sample_rate: int = 48000,
) -> float:
    """Compute the gain (dB) needed to reach a target loudness for Stage 5.

    Returns the estimated dB adjustment needed.
    """
    if not HAS_MOSQITO:
        return 0.0

    zl = ZwickerLoudness()
    result = zl.loudness(signal, sample_rate)
    current = result["loudness_sones"]

    if current < 1e-6:
        return 0.0

    # Loudness is approximately proportional to intensity^0.3 (Stevens' law)
    # So to change loudness by ratio r, we need intensity change r^(1/0.3)
    ratio = target_loudness_sones / current
    if ratio <= 0:
        return 0.0
    gain_db = 10.0 * np.log10(ratio ** (1.0 / 0.3))
    return float(np.clip(gain_db, -20.0, 20.0))
