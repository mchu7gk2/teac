# Next Development Steps

## Immediate priorities

### 1. Fix Stage 3 regression
The excess-phase FIR correction in `pipeline/stages/stage3_temporal.py` currently
regresses the spectral loss in demo mode. The cepstral minimum-phase decomposition
needs debugging — likely the causal windowing or the FIR truncation is introducing
artifacts. Add a bypass flag and unit test the decomposition against a known
minimum-phase system before re-enabling.

### 2. Add unit tests for DSP primitives
Every module in `pipeline/dsp/` needs basic round-trip tests:
- `biquad.py`: verify peaking filter boosts/cuts at the correct frequency,
  confirm the differentiable (torch) version matches the numpy version within
  tolerance.
- `crossover.py`: verify Linkwitz-Riley sums to flat (0 dB) at all frequencies.
- `delay.py`: verify fractional delay accuracy against the analytic sinc result.
- `dynamics.py`: verify the compressor reduces gain above threshold and leaves
  signal below threshold untouched.

Use the test vectors in `test_vectors/excitation_signals/` as inputs.

### 3. Add unit tests for perceptual metrics
Use the 12 perceptual pairs in `test_vectors/perceptual_pairs/` to verify:
- `identical/` pair scores zero (or perfect MOS) on every metric.
- Degradation ordering: `noise_6dB` should score worse than `noise_20dB`.
- Tonal degradations (`bass_boost_10dB`, `treble_cut_8dB`) should score worse
  than `identical` but better than `noise_6dB` on spectral loss.
- `temporal_smear` should move the PEAQ modulation MOVs more than tonal changes.

### 4. Wire up PEAQ MOV diagnostics
The doc specifies PEAQ MOVs (NMR, ADB, ModDiff) as the per-stage diagnostic
metrics. GstPEAQ is checked out at `vendor/gstpeaq` but not yet integrated.
Write a `pipeline/perceptual/peaq.py` wrapper that:
- Calls gstpeaq via subprocess (it's a GStreamer plugin).
- Parses the per-MOV output into a dict.
- Maps each MOV to the relevant pipeline stage.

### 5. Integrate mosqito for Zwicker loudness
The Zwicker specific-loudness model from `vendor/mosqito` is referenced in
Stage 1 (bass assessment) and Stage 5 (loudness compensation) but not yet
called. Add `pipeline/perceptual/loudness.py` wrapping `mosqito.sq_loudness`
and `mosqito.sharpness`.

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
