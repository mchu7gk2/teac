"""Perceptual assessment metrics.

Wraps CDPAM, ViSQOL, PEAQ MOVs, STOI, and spectral losses into a
unified interface. Each metric takes a reference and degraded signal
and returns a score (or dict of scores).
"""

import numpy as np
from numpy.typing import NDArray


class CDPAMMetric:
    """Contrastive Deep Perceptual Audio Metric.

    Wraps pranaymanocha/PerceptualAudio. Trained on human JND judgments.
    Lower distance = more similar. Operates at 22050 Hz.
    """

    def __init__(self, device: str = "cpu"):
        self._device = device
        self._model = None

    def _load(self):
        if self._model is not None:
            return
        try:
            import cdpam
            self._model = cdpam.CDPAM(dev=self._device)
        except ImportError:
            raise ImportError(
                "cdpam not installed. Run: pip install cdpam"
            )

    def score(
        self,
        reference: NDArray[np.float64],
        degraded: NDArray[np.float64],
        sample_rate: int = 22050,
    ) -> float:
        """Compute CDPAM distance between reference and degraded signals."""
        import torch
        from scipy.signal import resample

        self._load()
        target_sr = 22050
        if sample_rate != target_sr:
            n_ref = int(len(reference) * target_sr / sample_rate)
            n_deg = int(len(degraded) * target_sr / sample_rate)
            reference = resample(reference, n_ref)
            degraded = resample(degraded, n_deg)

        min_len = min(len(reference), len(degraded))
        ref_t = torch.tensor(reference[:min_len], dtype=torch.float32).unsqueeze(0)
        deg_t = torch.tensor(degraded[:min_len], dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            dist = self._model.forward(ref_t, deg_t)
        return float(dist)


class ViSQOLMetric:
    """Virtual Speech Quality Objective Listener.

    Wraps google/visqol. Returns MOS-like score (1-5).
    Higher = better quality.
    """

    def __init__(self, mode: str = "audio"):
        self._mode = mode
        self._api = None

    def _load(self):
        if self._api is not None:
            return
        try:
            from visqol import visqol_lib_py
            from visqol.pb2 import visqol_config_pb2, similarity_result_pb2
            config = visqol_config_pb2.VisqolConfig()
            if self._mode == "audio":
                config.audio.sample_rate = 48000
                config.options.use_speech_scoring = False
                svr_model = "libsvm_nu_svr_model.txt"
            else:
                config.audio.sample_rate = 16000
                config.options.use_speech_scoring = True
                svr_model = "lattice_tcditugenmeetpackhref_ls2_nl60_lr12_bs2048_learn.005_ep2400_train1_7_raw.tflite"
            config.options.svr_model_path = svr_model
            self._api = visqol_lib_py.VisqolApi()
            self._api.Create(config)
        except ImportError:
            raise ImportError(
                "visqol not installed. Build from vendor/visqol."
            )

    def score(
        self,
        reference: NDArray[np.float64],
        degraded: NDArray[np.float64],
        sample_rate: int = 48000,
    ) -> float:
        """Compute ViSQOL MOS-LQO score."""
        self._load()
        result = self._api.Measure(
            reference.astype(np.float64),
            degraded.astype(np.float64),
            sample_rate,
            sample_rate,
        )
        return result.moslqo


class STOIMetric:
    """Short-Time Objective Intelligibility metric.

    Useful for speech content; captures temporal smearing effects.
    Score in [0, 1], higher = better intelligibility.
    """

    def score(
        self,
        reference: NDArray[np.float64],
        degraded: NDArray[np.float64],
        sample_rate: int = 16000,
    ) -> float:
        try:
            from pystoi import stoi
        except ImportError:
            raise ImportError("pystoi not installed. Run: pip install pystoi")

        min_len = min(len(reference), len(degraded))
        return stoi(
            reference[:min_len],
            degraded[:min_len],
            sample_rate,
            extended=True,
        )


class MultiScaleSpectralLoss:
    """Multi-scale spectral loss as used in DDSP.

    L1 distance on log-magnitude STFTs at multiple resolutions.
    Differentiable when used with torch tensors. This numpy version
    is for offline evaluation.
    """

    def __init__(self, fft_sizes: list[int] | None = None):
        self.fft_sizes = fft_sizes or [2048, 1024, 512, 256, 128]

    def score(
        self,
        reference: NDArray[np.float64],
        degraded: NDArray[np.float64],
        sample_rate: int = 48000,
        freq_range: tuple[float, float] | None = None,
    ) -> float:
        """Compute multi-scale spectral loss. Lower = more similar."""
        min_len = min(len(reference), len(degraded))
        ref = reference[:min_len]
        deg = degraded[:min_len]

        total_loss = 0.0
        for n_fft in self.fft_sizes:
            hop = n_fft // 4
            ref_spec = self._stft_mag(ref, n_fft, hop)
            deg_spec = self._stft_mag(deg, n_fft, hop)

            if freq_range is not None:
                freqs = np.fft.rfftfreq(n_fft, d=1.0 / sample_rate)
                mask = (freqs >= freq_range[0]) & (freqs <= freq_range[1])
                ref_spec = ref_spec[:, mask]
                deg_spec = deg_spec[:, mask]

            # L1 on log magnitude
            ref_log = np.log(ref_spec + 1e-7)
            deg_log = np.log(deg_spec + 1e-7)
            total_loss += np.mean(np.abs(ref_log - deg_log))

        return total_loss / len(self.fft_sizes)

    @staticmethod
    def _stft_mag(
        x: NDArray[np.float64], n_fft: int, hop: int
    ) -> NDArray[np.float64]:
        n_frames = (len(x) - n_fft) // hop + 1
        window = np.hanning(n_fft)
        frames = np.array([
            x[i * hop : i * hop + n_fft] * window
            for i in range(n_frames)
        ])
        return np.abs(np.fft.rfft(frames, n=n_fft, axis=1))


class PerceptualAssessment:
    """Unified interface for running all perceptual metrics."""

    def __init__(self, device: str = "cpu"):
        self.cdpam = CDPAMMetric(device=device)
        self.spectral = MultiScaleSpectralLoss()
        self._visqol = None
        self._stoi = None

    @property
    def visqol(self) -> ViSQOLMetric:
        if self._visqol is None:
            self._visqol = ViSQOLMetric()
        return self._visqol

    @property
    def stoi(self) -> STOIMetric:
        if self._stoi is None:
            self._stoi = STOIMetric()
        return self._stoi

    def full_assessment(
        self,
        reference: NDArray[np.float64],
        degraded: NDArray[np.float64],
        sample_rate: int = 48000,
    ) -> dict[str, float]:
        """Run all available metrics and return a score dictionary."""
        scores: dict[str, float] = {}

        scores["spectral_loss"] = self.spectral.score(reference, degraded, sample_rate)

        try:
            scores["cdpam"] = self.cdpam.score(reference, degraded, sample_rate)
        except (ImportError, Exception) as e:
            scores["cdpam"] = float("nan")
            scores["cdpam_error"] = str(e)

        try:
            scores["visqol"] = self.visqol.score(reference, degraded, sample_rate)
        except (ImportError, Exception) as e:
            scores["visqol"] = float("nan")

        return scores
