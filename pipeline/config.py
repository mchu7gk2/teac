"""Pipeline configuration dataclasses."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


@dataclass
class MicConfig:
    """Calibrated measurement microphone configuration."""
    calibration_file: Optional[Path] = None
    sample_rate: int = 48000
    channels: int = 1


@dataclass
class MeasurementConfig:
    """Configuration for the measurement/capture stage."""
    mic: MicConfig = field(default_factory=MicConfig)
    sweep_duration_s: float = 5.0
    sweep_freq_start: float = 20.0
    sweep_freq_end: float = 20000.0
    num_positions: int = 5
    pre_silence_s: float = 0.5
    post_silence_s: float = 1.0


@dataclass
class Stage1Config:
    """Low-frequency / bass management configuration."""
    num_eq_bands: int = 8
    min_freq: float = 20.0
    max_freq: float = 300.0
    q_range: tuple[float, float] = (1.0, 15.0)
    max_cut_db: float = -20.0  # cuts only
    max_boost_db: float = 0.0
    highpass_freq: float = 25.0
    highpass_order: int = 4
    sub_crossover_freq: float = 80.0
    sub_delay_range_ms: tuple[float, float] = (0.0, 15.0)
    sub_level_range_db: tuple[float, float] = (-6.0, 6.0)
    learning_rate: float = 0.01
    max_iterations: int = 500


@dataclass
class Stage2Config:
    """Tonal correction configuration."""
    num_eq_bands: int = 10
    min_freq: float = 200.0
    max_freq: float = 20000.0
    q_range: tuple[float, float] = (0.3, 2.0)
    max_correction_db: float = 6.0
    target_curve: str = "harman"  # "harman", "flat", "custom"
    custom_target_file: Optional[Path] = None
    presence_weight: float = 2.0  # extra weight for 1-5 kHz
    learning_rate: float = 0.005
    max_iterations: int = 500


@dataclass
class Stage3Config:
    """Temporal and phase correction configuration."""
    max_driver_delay_ms: float = 2.0
    fir_taps: int = 128
    notch_q_range: tuple[float, float] = (10.0, 50.0)
    max_notch_bands: int = 5
    excess_phase_correction: bool = False  # disabled until validated
    learning_rate: float = 0.001
    max_iterations: int = 300


@dataclass
class Stage4Config:
    """Room interaction configuration."""
    early_reflection_window_ms: float = 15.0
    target_c50_db: float = 3.0
    target_c80_db: float = 5.0
    multi_sub: bool = False
    num_subs: int = 1


@dataclass
class Stage5Config:
    """Dynamic range and loudness management configuration."""
    num_bands: int = 4
    crossover_freqs: list[float] = field(default_factory=lambda: [200.0, 1000.0, 5000.0])
    threshold_range_db: tuple[float, float] = (-40.0, 0.0)
    ratio_range: tuple[float, float] = (1.0, 10.0)
    attack_range_ms: tuple[float, float] = (1.0, 100.0)
    release_range_ms: tuple[float, float] = (10.0, 1000.0)
    loudness_compensation: bool = True
    learning_rate: float = 0.005
    max_iterations: int = 300


@dataclass
class PipelineConfig:
    """Top-level configuration for the full tuning pipeline."""
    sample_rate: int = 48000
    measurement: MeasurementConfig = field(default_factory=MeasurementConfig)
    stage1: Stage1Config = field(default_factory=Stage1Config)
    stage2: Stage2Config = field(default_factory=Stage2Config)
    stage3: Stage3Config = field(default_factory=Stage3Config)
    stage4: Stage4Config = field(default_factory=Stage4Config)
    stage5: Stage5Config = field(default_factory=Stage5Config)
    output_dir: Path = Path("./output")
    validation_tracks_dir: Optional[Path] = None
    num_validation_tracks: int = 10
    regression_threshold: float = 0.05  # max allowed CDPAM regression
