# Next Development Steps

## Completed (2026-03-05)

### ~~1. Fix Stage 3 regression~~ DONE
Fixed cepstral minimum-phase decomposition (sign correction on `min_phase`,
unwrap/clip of excess phase, DC-gain normalisation instead of abs-sum).
Added `Stage3Config.excess_phase_correction` bypass flag (default `False`).
Regression test confirms Stage 3 no longer worsens spectral loss.

### ~~2. Add unit tests for DSP primitives~~ DONE
39 tests across `tests/test_dsp_biquad.py`, `tests/test_dsp_crossover.py`,
`tests/test_dsp_delay.py`, `tests/test_dsp_dynamics.py`. All passing.

### ~~3. Add unit tests for perceptual metrics~~ DONE
`tests/test_perceptual_metrics.py` validates degradation ordering using all
12 perceptual pairs. Confirms identical≈0, noise_6dB > noise_20dB,
tonal < heavy noise, and temporal/room/dynamic degradations detectable.

### ~~4. Wire up PEAQ MOV diagnostics~~ DONE
`pipeline/perceptual/peaq.py` wraps GstPEAQ via subprocess with per-stage
MOV mapping (STAGE_MOV_MAP). Gracefully returns NaN if GstPEAQ unavailable.

### ~~5. Integrate mosqito for Zwicker loudness~~ DONE
`pipeline/perceptual/loudness.py` provides `ZwickerLoudness` class,
`assess_bass_loudness()` for Stage 1, and `compute_loudness_compensation()`
for Stage 5. Requires mosqito >= 1.0.

## Immediate priorities

## Medium-term

### 6. Gradient-based optimiser end-to-end test
Run `python run_pipeline.py --demo --optimise` and verify that the torch
optimisation path converges to a lower loss than the heuristic path for
Stage 1 and Stage 2. Currently wired up but not validated.

### 7. Multi-position measurement support
The doc calls for 5–17 measurement positions. Extend `run_pipeline.py` to
accept a directory of IR WAV files, compute the spatial average and
position variance, and pass those to the pipeline. The measurement module
(`capture.py`) already has `spatial_average()` and `position_variance()`.

### 8. Real hardware loopback capture
Add a `pipeline/measurement/loopback.py` module that uses `sounddevice` or
`pyaudio` to:
- Play the log sweep out of a selected output device.
- Simultaneously record from the calibrated mic input.
- Apply the mic calibration file.
- Extract the impulse response.

This closes the loop from software to hardware.

### 9. Export DSP parameters to hardware targets
Write exporters for common DSP targets:
- **MiniDSP**: output a `.xml` config file.
- **CamillaDSP**: output a `camilladsp.yml` config.
- **REW EQ filters**: output an AutoEQ-compatible `.txt`.
- **PulseAudio / PipeWire**: output `module-equalizer-sink` parameters.

### 10. Visualisation / reporting
Add matplotlib plots saved alongside the pipeline results:
- Per-stage before/after frequency response overlay.
- Waterfall (CSD) plot before/after Stage 3.
- Target curve overlay on the corrected response.
- Perceptual score comparison bar chart.

## Stretch goals

- Binaural / stereo imaging metrics (IACC).
- Personal preference curve calibration loop.
- Web UI for interactive A/B comparison.
- Real-time DSP preview using JACK or PipeWire.
