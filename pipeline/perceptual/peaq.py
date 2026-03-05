"""PEAQ Model Output Variable (MOV) diagnostics.

Wraps GstPEAQ (vendor/gstpeaq) which is a GStreamer plugin implementing
ITU-R BS.1387 Perceptual Evaluation of Audio Quality.

Provides per-MOV scores: NMR (Noise-to-Mask Ratio), ADB (Average Distorted
Block), and ModDiff (Modulation Difference).
"""

import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# MOVs most useful per pipeline stage
STAGE_MOV_MAP: dict[str, list[str]] = {
    "stage1_bass": ["BandwidthRefB", "BandwidthTestB", "ADBB", "MFPDB"],
    "stage2_tonal": ["ADBB", "EHSB", "AvgModDiffGradeB"],
    "stage3_temporal": ["AvgModDiffGradeB", "SegmentalNMRB", "MFPDB"],
    "stage4_room": ["SegmentalNMRB", "ADBB", "RelDistFramesB"],
    "stage5_dynamics": ["ADBB", "MFPDB", "AvgModDiffGradeB"],
}


def _find_gstpeaq() -> str | None:
    """Locate the peaqb GStreamer element or the gstpeaq binary."""
    # Check if gst-launch-1.0 is available with peaq plugin
    if shutil.which("gst-launch-1.0"):
        try:
            result = subprocess.run(
                ["gst-inspect-1.0", "peaq"],
                capture_output=True,
                text=True,
                timeout=5,
            )
            if result.returncode == 0:
                return "gstreamer"
        except (subprocess.TimeoutExpired, FileNotFoundError):
            pass

    # Check vendor path
    vendor_path = Path(__file__).resolve().parent.parent.parent / "vendor" / "gstpeaq"
    if (vendor_path / "src").exists():
        return str(vendor_path)

    return None


def _write_temp_wav(
    signal: NDArray[np.float64], sample_rate: int, path: Path
) -> None:
    """Write a signal to a temporary WAV file."""
    import soundfile as sf

    sf.write(str(path), signal.astype(np.float64), sample_rate, subtype="FLOAT")


def _parse_peaq_output(stdout: str) -> dict[str, float]:
    """Parse GstPEAQ stdout into a dict of MOV name -> value."""
    movs: dict[str, float] = {}
    for line in stdout.splitlines():
        # GstPEAQ outputs lines like: "  ADBB: -1.234"
        match = re.match(r"\s*(\w+)\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", line)
        if match:
            movs[match.group(1)] = float(match.group(2))
    # Also look for the ODG (Objective Difference Grade)
    odg_match = re.search(r"ODG\s*[:=]\s*([-+]?\d*\.?\d+)", stdout)
    if odg_match:
        movs["ODG"] = float(odg_match.group(1))
    return movs


class PEAQMetric:
    """Wrapper around GstPEAQ for PEAQ MOV diagnostics.

    Calls gstpeaq via subprocess, parses the per-MOV output.
    """

    def __init__(self) -> None:
        self._backend = _find_gstpeaq()

    @property
    def available(self) -> bool:
        return self._backend is not None

    def score(
        self,
        reference: NDArray[np.float64],
        degraded: NDArray[np.float64],
        sample_rate: int = 48000,
    ) -> dict[str, float]:
        """Compute PEAQ MOVs between reference and degraded signals.

        Returns a dict of MOV names to values. If GstPEAQ is not available,
        returns an empty dict with an 'error' key.
        """
        if not self.available:
            return {"error": "GstPEAQ not available", "ODG": float("nan")}

        min_len = min(len(reference), len(degraded))
        ref = reference[:min_len]
        deg = degraded[:min_len]

        with tempfile.TemporaryDirectory() as tmpdir:
            ref_path = Path(tmpdir) / "reference.wav"
            deg_path = Path(tmpdir) / "degraded.wav"
            _write_temp_wav(ref, sample_rate, ref_path)
            _write_temp_wav(deg, sample_rate, deg_path)

            if self._backend == "gstreamer":
                return self._run_gstreamer(ref_path, deg_path)
            else:
                return self._run_vendor(ref_path, deg_path)

    def _run_gstreamer(
        self, ref_path: Path, deg_path: Path
    ) -> dict[str, float]:
        """Run via gst-launch-1.0 pipeline."""
        cmd = [
            "gst-launch-1.0",
            "filesrc", f"location={ref_path}", "!", "wavparse", "!", "audioconvert",
            "!", "peaq", f"ref={ref_path}",
            "filesrc", f"location={deg_path}", "!", "wavparse", "!", "audioconvert",
            "!", "peaq", "name=peaq",
        ]
        try:
            result = subprocess.run(
                cmd, capture_output=True, text=True, timeout=30
            )
            return _parse_peaq_output(result.stdout + result.stderr)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            return {"error": str(e), "ODG": float("nan")}

    def _run_vendor(
        self, ref_path: Path, deg_path: Path
    ) -> dict[str, float]:
        """Run via vendor/gstpeaq build."""
        vendor_dir = Path(self._backend)
        # Look for the peaq CLI tool that some builds provide
        peaq_bin = vendor_dir / "src" / "peaq"
        if not peaq_bin.exists():
            peaq_bin = vendor_dir / "build" / "peaq"

        if not peaq_bin.exists():
            return {
                "error": "gstpeaq binary not found; build vendor/gstpeaq first",
                "ODG": float("nan"),
            }

        try:
            result = subprocess.run(
                [str(peaq_bin), "--basic", str(ref_path), str(deg_path)],
                capture_output=True,
                text=True,
                timeout=30,
            )
            return _parse_peaq_output(result.stdout + result.stderr)
        except (subprocess.TimeoutExpired, FileNotFoundError) as e:
            return {"error": str(e), "ODG": float("nan")}

    def stage_movs(
        self,
        reference: NDArray[np.float64],
        degraded: NDArray[np.float64],
        stage_name: str,
        sample_rate: int = 48000,
    ) -> dict[str, float]:
        """Return only the MOVs relevant to a specific pipeline stage."""
        all_movs = self.score(reference, degraded, sample_rate)
        relevant_keys = STAGE_MOV_MAP.get(stage_name, [])
        return {k: v for k, v in all_movs.items() if k in relevant_keys or k == "ODG"}
