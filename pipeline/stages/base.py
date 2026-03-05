"""Base class for pipeline stages."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray


@dataclass
class StageResult:
    """Result from running a pipeline stage."""
    stage_name: str
    scores_before: dict[str, float]
    scores_after: dict[str, float]
    dsp_params: dict[str, Any]
    converged: bool
    iterations: int


class PipelineStage(ABC):
    """Abstract base for all correction stages.

    Each stage follows the closed-loop pattern:
    Measure -> Assess -> Correct -> Re-measure -> Validate
    """

    @property
    @abstractmethod
    def name(self) -> str:
        ...

    @abstractmethod
    def assess(
        self,
        reference: NDArray[np.float64],
        measured: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, float]:
        """Assess the current state using perceptual metrics."""
        ...

    @abstractmethod
    def correct(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> dict[str, Any]:
        """Compute DSP correction parameters."""
        ...

    @abstractmethod
    def apply(
        self,
        audio: NDArray[np.float64],
        params: dict[str, Any],
    ) -> NDArray[np.float64]:
        """Apply the correction DSP to audio."""
        ...

    def run(
        self,
        reference: NDArray[np.float64],
        impulse_response: NDArray[np.float64],
        sample_rate: int,
    ) -> StageResult:
        """Execute the full closed-loop correction for this stage."""
        # Simulate room effect (convolve with IR)
        measured = np.convolve(reference, impulse_response, mode="full")[: len(reference)]

        # Assess before correction
        scores_before = self.assess(reference, measured, sample_rate)

        # Compute correction
        params = self.correct(reference, impulse_response, sample_rate)

        # Apply correction and re-measure
        corrected = self.apply(reference, params)
        corrected_measured = np.convolve(corrected, impulse_response, mode="full")[
            : len(corrected)
        ]

        # Validate
        scores_after = self.assess(reference, corrected_measured, sample_rate)

        return StageResult(
            stage_name=self.name,
            scores_before=scores_before,
            scores_after=scores_after,
            dsp_params=params,
            converged=True,
            iterations=params.get("iterations", 0),
        )
