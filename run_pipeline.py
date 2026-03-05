#!/usr/bin/env python3
"""Entry point for the perceptual speaker tuning pipeline.

Usage:
    # With a measured impulse response WAV file:
    python run_pipeline.py --ir room_ir.wav

    # With synthetic test (no hardware needed):
    python run_pipeline.py --demo

    # With gradient-based optimisation:
    python run_pipeline.py --ir room_ir.wav --optimise
"""

import argparse
import logging
import sys

import numpy as np

from pipeline.config import PipelineConfig
from pipeline.measurement.signals import pink_noise
from pipeline.orchestrator import TuningPipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def synthetic_room_ir(sample_rate: int = 48000) -> np.ndarray:
    """Generate a synthetic room impulse response for testing.

    Simulates:
    - Direct sound
    - A few early reflections (1-15ms)
    - Exponential decay tail
    - Room modes at 63 Hz and 125 Hz
    """
    duration_s = 0.5
    n = int(duration_s * sample_rate)
    ir = np.zeros(n)

    # Direct sound
    ir[0] = 1.0

    # Early reflections
    reflections = [
        (0.003, 0.5),   # 3ms, -6dB
        (0.007, 0.3),   # 7ms, -10dB
        (0.012, 0.2),   # 12ms, -14dB
    ]
    for delay_s, amplitude in reflections:
        idx = int(delay_s * sample_rate)
        if idx < n:
            ir[idx] = amplitude

    # Exponential decay (reverb tail)
    rt60 = 0.4  # seconds
    t = np.arange(n) / sample_rate
    decay = np.exp(-6.9 * t / rt60)  # -60dB at RT60
    noise = np.random.default_rng(42).standard_normal(n)
    ir += 0.01 * noise * decay

    # Room modes (resonances)
    mode_freqs = [63.0, 125.0]
    mode_qs = [8.0, 5.0]
    mode_gains = [0.4, 0.25]
    for freq, q, gain in zip(mode_freqs, mode_qs, mode_gains):
        w0 = 2 * np.pi * freq / sample_rate
        # Damped sinusoid
        damping = w0 / (2 * q)
        mode = gain * np.exp(-damping * np.arange(n)) * np.sin(
            w0 * np.arange(n)
        )
        ir += mode

    # Normalize
    ir /= np.max(np.abs(ir))
    return ir


def main():
    parser = argparse.ArgumentParser(
        description="Perceptually-driven speaker tuning pipeline"
    )
    parser.add_argument(
        "--ir", type=str, help="Path to room impulse response WAV file"
    )
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Run with synthetic room IR (no hardware needed)",
    )
    parser.add_argument(
        "--optimise",
        action="store_true",
        help="Use gradient-based optimisation (requires PyTorch)",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="harman",
        choices=["harman", "flat"],
        help="Target curve for tonal correction",
    )
    parser.add_argument(
        "--output", type=str, default="./output", help="Output directory"
    )
    parser.add_argument(
        "--sample-rate", type=int, default=48000, help="Sample rate"
    )
    args = parser.parse_args()

    if not args.ir and not args.demo:
        parser.print_help()
        print("\nError: specify --ir <file.wav> or --demo")
        sys.exit(1)

    # Configure pipeline
    config = PipelineConfig(
        sample_rate=args.sample_rate,
        output_dir=args.output,
    )
    config.stage2.target_curve = args.target

    # Load or generate impulse response
    if args.demo:
        logger.info("Running in demo mode with synthetic room IR")
        ir = synthetic_room_ir(args.sample_rate)
    else:
        import soundfile as sf
        ir, ir_sr = sf.read(args.ir)
        if ir_sr != args.sample_rate:
            from scipy.signal import resample
            ir = resample(ir, int(len(ir) * args.sample_rate / ir_sr))
        if ir.ndim > 1:
            ir = ir[:, 0]  # mono

    # Generate test signal
    logger.info("Generating pink noise test signal...")
    test_signal = pink_noise(5.0, args.sample_rate)

    # Run pipeline
    pipeline = TuningPipeline(config)
    logger.info("Running all pipeline stages...")
    results = pipeline.run_all(test_signal, ir, use_optimiser=args.optimise)

    # Validate
    logger.info("Running validation...")
    validation = pipeline.validate(test_signal, ir)

    # Report
    report = pipeline.generate_report()
    print(report)

    if validation["passed"]:
        logger.info("Validation PASSED: no regressions detected")
    else:
        logger.warning(
            f"Validation found regressions: {validation['regressions']}"
        )

    # Save
    from pathlib import Path
    pipeline.save_results(Path(args.output))
    logger.info(f"Results saved to {args.output}/")


if __name__ == "__main__":
    main()
