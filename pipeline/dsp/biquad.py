"""Differentiable biquad filter implementations.

Provides both numpy (for offline use) and torch (for gradient-based
optimisation) implementations of parametric EQ filters.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import sosfilt

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def biquad_peaking_coeffs(
    fc: float, gain_db: float, q: float, sample_rate: int
) -> NDArray[np.float64]:
    """Compute biquad coefficients for a peaking EQ filter.

    Returns second-order section [b0, b1, b2, a0, a1, a2] normalised by a0.
    """
    w0 = 2.0 * np.pi * fc / sample_rate
    A = 10.0 ** (gain_db / 40.0)
    alpha = np.sin(w0) / (2.0 * q)

    b0 = 1.0 + alpha * A
    b1 = -2.0 * np.cos(w0)
    b2 = 1.0 - alpha * A
    a0 = 1.0 + alpha / A
    a1 = -2.0 * np.cos(w0)
    a2 = 1.0 - alpha / A

    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def biquad_lowshelf_coeffs(
    fc: float, gain_db: float, q: float, sample_rate: int
) -> NDArray[np.float64]:
    """Compute biquad coefficients for a low shelf filter."""
    w0 = 2.0 * np.pi * fc / sample_rate
    A = 10.0 ** (gain_db / 40.0)
    alpha = np.sin(w0) / (2.0 * q)

    b0 = A * ((A + 1) - (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha)
    b1 = 2 * A * ((A - 1) - (A + 1) * np.cos(w0))
    b2 = A * ((A + 1) - (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha)
    a0 = (A + 1) + (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha
    a1 = -2 * ((A - 1) + (A + 1) * np.cos(w0))
    a2 = (A + 1) + (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha

    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def biquad_highshelf_coeffs(
    fc: float, gain_db: float, q: float, sample_rate: int
) -> NDArray[np.float64]:
    """Compute biquad coefficients for a high shelf filter."""
    w0 = 2.0 * np.pi * fc / sample_rate
    A = 10.0 ** (gain_db / 40.0)
    alpha = np.sin(w0) / (2.0 * q)

    b0 = A * ((A + 1) + (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha)
    b1 = -2 * A * ((A - 1) + (A + 1) * np.cos(w0))
    b2 = A * ((A + 1) + (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha)
    a0 = (A + 1) - (A - 1) * np.cos(w0) + 2 * np.sqrt(A) * alpha
    a1 = 2 * ((A - 1) - (A + 1) * np.cos(w0))
    a2 = (A + 1) - (A - 1) * np.cos(w0) - 2 * np.sqrt(A) * alpha

    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def biquad_highpass_coeffs(
    fc: float, q: float, sample_rate: int
) -> NDArray[np.float64]:
    """Compute biquad coefficients for a highpass filter."""
    w0 = 2.0 * np.pi * fc / sample_rate
    alpha = np.sin(w0) / (2.0 * q)

    b0 = (1 + np.cos(w0)) / 2
    b1 = -(1 + np.cos(w0))
    b2 = (1 + np.cos(w0)) / 2
    a0 = 1 + alpha
    a1 = -2 * np.cos(w0)
    a2 = 1 - alpha

    return np.array([b0 / a0, b1 / a0, b2 / a0, 1.0, a1 / a0, a2 / a0])


def butterworth_highpass_sos(
    fc: float, order: int, sample_rate: int
) -> NDArray[np.float64]:
    """Build a Butterworth highpass as cascaded biquad SOS sections."""
    from scipy.signal import butter
    return butter(order, fc, btype="high", fs=sample_rate, output="sos")


class ParametricEQ:
    """Numpy-based parametric EQ: a cascade of biquad peaking filters."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.bands: list[dict] = []

    def add_band(
        self,
        fc: float,
        gain_db: float,
        q: float,
        filter_type: str = "peaking",
    ):
        self.bands.append({
            "fc": fc, "gain_db": gain_db, "q": q, "type": filter_type
        })

    def get_sos(self) -> NDArray[np.float64]:
        """Return the full filter as a stacked SOS array."""
        sections = []
        for band in self.bands:
            if band["type"] == "peaking":
                sos = biquad_peaking_coeffs(
                    band["fc"], band["gain_db"], band["q"], self.sample_rate
                )
            elif band["type"] == "lowshelf":
                sos = biquad_lowshelf_coeffs(
                    band["fc"], band["gain_db"], band["q"], self.sample_rate
                )
            elif band["type"] == "highshelf":
                sos = biquad_highshelf_coeffs(
                    band["fc"], band["gain_db"], band["q"], self.sample_rate
                )
            else:
                raise ValueError(f"Unknown filter type: {band['type']}")
            sections.append(sos)
        return np.array(sections)

    def process(self, audio: NDArray[np.float64]) -> NDArray[np.float64]:
        """Apply the parametric EQ to an audio signal."""
        sos = self.get_sos()
        if len(sos) == 0:
            return audio.copy()
        return sosfilt(sos, audio)

    def frequency_response(
        self, n_fft: int = 8192
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Compute the combined frequency response of all bands."""
        from scipy.signal import sosfreqz
        sos = self.get_sos()
        if len(sos) == 0:
            freqs = np.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate)
            return freqs, np.zeros_like(freqs)
        w, h = sosfreqz(sos, worN=n_fft // 2 + 1, fs=self.sample_rate)
        return w, 20.0 * np.log10(np.abs(h) + 1e-12)


if HAS_TORCH:

    class DifferentiableBiquad(nn.Module):
        """A single differentiable biquad peaking EQ filter for gradient-based optimisation."""

        def __init__(
            self,
            init_fc: float,
            init_gain_db: float,
            init_q: float,
            sample_rate: int,
            cuts_only: bool = False,
        ):
            super().__init__()
            self.sample_rate = sample_rate
            self.cuts_only = cuts_only
            # Learnable parameters in unconstrained space
            self.log_fc = nn.Parameter(torch.tensor(np.log(init_fc), dtype=torch.float32))
            self.gain_db = nn.Parameter(torch.tensor(init_gain_db, dtype=torch.float32))
            self.log_q = nn.Parameter(torch.tensor(np.log(init_q), dtype=torch.float32))

        def get_coeffs(self) -> tuple[torch.Tensor, torch.Tensor]:
            """Compute biquad coefficients as differentiable tensors."""
            fc = torch.exp(self.log_fc)
            q = torch.exp(self.log_q)
            gain = self.gain_db
            if self.cuts_only:
                gain = -torch.abs(gain)  # force negative

            w0 = 2.0 * np.pi * fc / self.sample_rate
            A = 10.0 ** (gain / 40.0)
            alpha = torch.sin(w0) / (2.0 * q)

            b0 = 1.0 + alpha * A
            b1 = -2.0 * torch.cos(w0)
            b2 = 1.0 - alpha * A
            a0 = 1.0 + alpha / A
            a1 = -2.0 * torch.cos(w0)
            a2 = 1.0 - alpha / A

            b = torch.stack([b0 / a0, b1 / a0, b2 / a0])
            a = torch.stack([torch.ones_like(a0), a1 / a0, a2 / a0])
            return b, a

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            """Apply the biquad filter using frequency-domain multiplication."""
            b, a = self.get_coeffs()
            n_fft = x.shape[-1]
            # Frequency-domain filtering
            freqs = torch.fft.rfftfreq(n_fft, d=1.0 / self.sample_rate)
            z = torch.exp(1j * 2 * np.pi * freqs / self.sample_rate)
            # H(z) = (b0 + b1*z^-1 + b2*z^-2) / (1 + a1*z^-1 + a2*z^-2)
            z_inv = 1.0 / (z + 1e-10)
            num = b[0] + b[1] * z_inv + b[2] * z_inv**2
            den = a[0] + a[1] * z_inv + a[2] * z_inv**2
            H = num / (den + 1e-10)

            X = torch.fft.rfft(x)
            Y = X * H
            return torch.fft.irfft(Y, n=n_fft)

    class DifferentiableParametricEQ(nn.Module):
        """Cascade of differentiable biquad filters for optimisation."""

        def __init__(
            self,
            num_bands: int,
            sample_rate: int,
            init_freqs: list[float] | None = None,
            cuts_only: bool = False,
        ):
            super().__init__()
            self.sample_rate = sample_rate
            if init_freqs is None:
                # Log-spaced default initialisation
                init_freqs = np.logspace(
                    np.log10(30), np.log10(16000), num_bands
                ).tolist()
            self.bands = nn.ModuleList([
                DifferentiableBiquad(
                    init_fc=f,
                    init_gain_db=0.0,
                    init_q=2.0,
                    sample_rate=sample_rate,
                    cuts_only=cuts_only,
                )
                for f in init_freqs
            ])

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            for band in self.bands:
                x = band(x)
            return x

        def get_params_summary(self) -> list[dict]:
            """Return current filter parameters for inspection."""
            summary = []
            for band in self.bands:
                fc = float(torch.exp(band.log_fc))
                q = float(torch.exp(band.log_q))
                gain = float(band.gain_db)
                if band.cuts_only:
                    gain = -abs(gain)
                summary.append({"fc_hz": fc, "gain_db": gain, "q": q})
            return summary
