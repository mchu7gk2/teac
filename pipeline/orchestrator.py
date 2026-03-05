"""Pipeline orchestrator: runs all stages in sequence with validation.

Implements the full closed-loop tuning pipeline as described in the
architecture document, including:
- Sequential stage execution
- Per-stage validation with regression detection
- Multi-pass iteration support
- Result serialisation
"""

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from .config import PipelineConfig
from .measurement.capture import (
    compute_frequency_response,
    extract_impulse_response,
    spatial_average,
)
from .measurement.signals import log_sweep, pink_noise
from .perceptual.metrics import PerceptualAssessment
from .stages.base import StageResult
from .stages.stage1_bass import Stage1BassManagement
from .stages.stage2_tonal import Stage2TonalCorrection
from .stages.stage3_temporal import Stage3TemporalCorrection
from .stages.stage4_room import Stage4RoomInteraction
from .stages.stage5_dynamics import Stage5DynamicsManagement

logger = logging.getLogger(__name__)


class TuningPipeline:
    """Full perceptually-driven speaker tuning pipeline.

    Processing order (matches section 9.1 of the design doc):
    1. HP protection + LF modal EQ + sub alignment (Stage 1)
    2. Broadband tonal EQ (Stage 2)
    3. Driver delay + excess phase FIR + resonance notches (Stage 3)
    4. Room compensation (Stage 4)
    5. Multiband dynamics + loudness compensation (Stage 5)
    """

    def __init__(self, config: PipelineConfig | None = None):
        self.config = config or PipelineConfig()
        sr = self.config.sample_rate

        self.stages = [
            Stage1BassManagement(self.config.stage1, sr),
            Stage2TonalCorrection(self.config.stage2, sr),
            Stage3TemporalCorrection(self.config.stage3, sr),
            Stage4RoomInteraction(self.config.stage4, sr),
            Stage5DynamicsManagement(self.config.stage5, sr),
        ]
        self.assessment = PerceptualAssessment()
        self.stage_params: list[dict[str, Any]] = [{}] * len(self.stages)
        self.results: list[StageResult] = []

    def run_stage(
        self,
        stage_index: int,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        use_optimiser: bool = False,
    ) -> StageResult:
        """Run a single stage of the pipeline."""
        stage = self.stages[stage_index]
        sr = self.config.sample_rate

        logger.info(f"Running {stage.name}...")

        # Simulate measurement: convolve reference with room IR
        measured = np.convolve(reference, impulse_response, mode="full")[
            : len(reference)
        ]

        # Assess before correction
        scores_before = stage.assess(reference, measured, sr)
        logger.info(f"  Before: {scores_before}")

        # Compute correction
        if use_optimiser and hasattr(stage, "correct_optimised"):
            params = stage.correct_optimised(reference, impulse_response, sr)
        else:
            params = stage.correct(reference, impulse_response, sr)

        self.stage_params[stage_index] = params

        # Apply correction, then re-measure
        corrected = stage.apply(reference, params)
        corrected_measured = np.convolve(
            corrected, impulse_response, mode="full"
        )[: len(corrected)]

        # Validate
        scores_after = stage.assess(reference, corrected_measured, sr)
        logger.info(f"  After:  {scores_after}")

        result = StageResult(
            stage_name=stage.name,
            scores_before=scores_before,
            scores_after=scores_after,
            dsp_params={k: v for k, v in params.items()
                        if not isinstance(v, np.ndarray)},
            converged=True,
            iterations=params.get("iterations", 0),
        )
        self.results.append(result)
        return result

    def run_all(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        use_optimiser: bool = False,
    ) -> list[StageResult]:
        """Run all stages sequentially."""
        results = []
        current_audio = reference.copy()

        for i, stage in enumerate(self.stages):
            result = self.run_stage(i, current_audio, impulse_response, use_optimiser)
            results.append(result)
            # Apply this stage's correction for the next stage
            current_audio = stage.apply(current_audio, self.stage_params[i])

        return results

    def apply_all(
        self,
        audio: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        """Apply the full correction chain to audio."""
        result = audio.copy()
        for i, stage in enumerate(self.stages):
            if self.stage_params[i]:
                result = stage.apply(result, self.stage_params[i])
        return result

    def validate(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
    ) -> dict[str, Any]:
        """Run the final validation protocol (section 9.2).

        Compare corrected vs uncorrected using all perceptual metrics.
        """
        sr = self.config.sample_rate

        # Uncorrected measurement
        uncorrected = np.convolve(reference, impulse_response, mode="full")[
            : len(reference)
        ]

        # Corrected measurement
        corrected_audio = self.apply_all(reference)
        corrected = np.convolve(corrected_audio, impulse_response, mode="full")[
            : len(corrected_audio)
        ]

        # Full perceptual assessment
        scores_uncorrected = self.assessment.full_assessment(
            reference, uncorrected, sr
        )
        scores_corrected = self.assessment.full_assessment(
            reference, corrected, sr
        )

        # Check for regression
        regressions = {}
        for metric, before in scores_uncorrected.items():
            if metric.endswith("_error"):
                continue
            after = scores_corrected.get(metric, float("nan"))
            if np.isnan(before) or np.isnan(after):
                continue
            # For spectral_loss and cdpam: lower is better
            # For visqol: higher is better
            if metric == "visqol":
                if after < before - self.config.regression_threshold:
                    regressions[metric] = {
                        "before": before,
                        "after": after,
                        "delta": after - before,
                    }
            else:
                if after > before + self.config.regression_threshold:
                    regressions[metric] = {
                        "before": before,
                        "after": after,
                        "delta": after - before,
                    }

        return {
            "uncorrected_scores": scores_uncorrected,
            "corrected_scores": scores_corrected,
            "regressions": regressions,
            "passed": len(regressions) == 0,
        }

    def check_regression(
        self,
        stage_index: int,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
    ) -> dict[str, bool]:
        """Check if a stage change has regressed earlier corrections."""
        sr = self.config.sample_rate
        regressions = {}

        corrected = self.apply_all(reference)
        measured = np.convolve(corrected, impulse_response, mode="full")[
            : len(corrected)
        ]

        for i in range(stage_index):
            stage = self.stages[i]
            scores = stage.assess(reference, measured, sr)
            # Compare with original scores
            if i < len(self.results):
                orig = self.results[i].scores_after
                for metric, val in scores.items():
                    orig_val = orig.get(metric, val)
                    if abs(val - orig_val) > self.config.regression_threshold:
                        regressions[f"{stage.name}/{metric}"] = False

        return regressions

    def save_results(self, output_dir: Path | None = None):
        """Save pipeline results and DSP parameters to disk."""
        out = output_dir or self.config.output_dir
        out.mkdir(parents=True, exist_ok=True)

        # Save stage results
        results_data = []
        for result in self.results:
            results_data.append({
                "stage": result.stage_name,
                "scores_before": result.scores_before,
                "scores_after": result.scores_after,
                "converged": result.converged,
                "iterations": result.iterations,
            })

        with open(out / "pipeline_results.json", "w") as f:
            json.dump(results_data, f, indent=2, default=str)

        # Save DSP parameters (non-array values)
        params_data = []
        for i, params in enumerate(self.stage_params):
            serialisable = {}
            for k, v in params.items():
                if isinstance(v, np.ndarray):
                    serialisable[k] = v.tolist()
                else:
                    serialisable[k] = v
            params_data.append({
                "stage": self.stages[i].name,
                "params": serialisable,
            })

        with open(out / "dsp_params.json", "w") as f:
            json.dump(params_data, f, indent=2, default=str)

        logger.info(f"Results saved to {out}")

    def generate_report(self) -> str:
        """Generate a human-readable summary report."""
        lines = [
            "=" * 60,
            "PERCEPTUAL SPEAKER TUNING PIPELINE REPORT",
            "=" * 60,
            "",
        ]

        for result in self.results:
            lines.append(f"--- {result.stage_name} ---")
            lines.append(f"  Converged: {result.converged}")
            lines.append(f"  Iterations: {result.iterations}")
            lines.append("  Scores before:")
            for k, v in result.scores_before.items():
                lines.append(f"    {k}: {v:.4f}")
            lines.append("  Scores after:")
            for k, v in result.scores_after.items():
                lines.append(f"    {k}: {v:.4f}")

            # Improvement
            for k in result.scores_before:
                before = result.scores_before[k]
                after = result.scores_after.get(k, before)
                delta = after - before
                direction = "improved" if delta < 0 else "regressed"
                lines.append(f"    {k} delta: {delta:+.4f} ({direction})")
            lines.append("")

        # Room analysis report (Stage 4)
        if len(self.stage_params) > 3:
            stage4_params = self.stage_params[3]
            if "analysis" in stage4_params:
                analysis = stage4_params["analysis"]
                lines.append("--- Acoustic Treatment Recommendations ---")
                lines.append(f"  C50: {analysis.get('c50_db', 'N/A'):.1f} dB")
                lines.append(f"  C80: {analysis.get('c80_db', 'N/A'):.1f} dB")
                for rec in analysis.get("recommendations", []):
                    lines.append(f"  * {rec}")
                lines.append("")

        lines.append("=" * 60)
        return "\n".join(lines)
