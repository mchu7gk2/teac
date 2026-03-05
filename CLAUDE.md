# CLAUDE.md — Perceptual Speaker Tuning Pipeline

## What this is

A 5-stage closed-loop DSP correction pipeline that uses perceptual audio
metrics (CDPAM, ViSQOL, PEAQ, STOI) as optimisation targets instead of raw
spectral flatness. Based on the architecture in
`perceptual_speaker_tuning_pipeline.docx`.

## Quick start

```bash
# Set up the Python environment
make env

# Run the pipeline with a synthetic room (no hardware needed)
make demo

# Regenerate test vectors
make vectors

# Run with a real impulse response
.venv/bin/python run_pipeline.py --ir path/to/room_ir.wav

# Run with gradient-based optimisation (needs PyTorch + GPU recommended)
.venv/bin/python run_pipeline.py --ir path/to/room_ir.wav --optimise
```

## Makefile targets

| Target            | What it does                                       |
|-------------------|----------------------------------------------------|
| `make env`        | Create `.venv` and install `requirements.txt`      |
| `make env-dev`    | Also install pytest, black, ruff                   |
| `make demo`       | Run pipeline in demo mode (synthetic room IR)      |
| `make demo-optimise` | Demo with gradient-based optimiser              |
| `make vectors`    | (Re)generate all test vectors under `test_vectors/`|
| `make vectors-list` | List what vectors would be generated             |
| `make test`       | Run pytest test suite                              |
| `make lint`       | Lint with ruff                                     |
| `make format`     | Format with black                                  |
| `make clean`      | Remove venv, caches, output                        |
| `make clean-vectors` | Remove generated test vector files              |

## Repository layout

```
pipeline/
  config.py              # Dataclass configs for all stages
  orchestrator.py         # Runs stages in sequence, validates, reports
  measurement/
    signals.py            # Sweep, pink noise, MLS generation
    capture.py            # IR extraction, spatial averaging, CSD, RT60
  perceptual/
    metrics.py            # CDPAM, ViSQOL, STOI, multi-scale spectral loss
    peaq.py               # GstPEAQ MOV diagnostics (NMR, ADB, ModDiff)
    loudness.py           # Zwicker loudness & sharpness via MoSQITo
  dsp/
    biquad.py             # Parametric EQ (numpy + differentiable torch)
    crossover.py          # Linkwitz-Riley crossover, sub integration
    delay.py              # Fractional delay (sinc + differentiable)
    dynamics.py           # Multiband compressor, equal-loudness curves
  stages/
    base.py               # Abstract stage with closed-loop pattern
    stage1_bass.py        # LF modal EQ, HP filter, sub alignment
    stage2_tonal.py       # Broadband EQ toward Harman/flat target
    stage3_temporal.py    # Driver delay, excess phase FIR, notch filters
    stage4_room.py        # Clarity metrics, reflection analysis, treatment recs
    stage5_dynamics.py    # Multiband compression, Fletcher-Munson
  utils/
    target_curves.py      # Harman, B&K house, custom targets
test_vectors/
  generate.py             # Deterministic generator script (source of truth)
  manifest.json           # Metadata for all generated files
  impulse_responses/      # 4 synthetic room IRs (LFS-tracked WAV)
  excitation_signals/     # Sweep, pink noise, impulse, multitone, speech-like
  perceptual_pairs/       # 12 ref/degraded pairs for metric validation
  target_curves/          # Harman, B&K, bass-tilt as .npy
vendor/                   # Git submodules
  visqol/                 # google/visqol — MOS-like quality scoring
  PerceptualAudio/        # pranaymanocha/PerceptualAudio (CDPAM)
  gstpeaq/                # HSU-ANT/gstpeaq — PEAQ MOV diagnostics
  torchcomp/              # yoyololicon/torchcomp — differentiable compressor
  mosqito/                # Eomys/MoSQITo — Zwicker loudness
  ddsp/                   # magenta/ddsp — differentiable DSP framework
```

## Current status (2026-03-05)

### Done
- Full 5-stage pipeline architecture implemented and runnable.
- Heuristic (non-optimised) correction path works end-to-end.
- Gradient-based optimisation path wired up for Stages 1 and 2.
- 39 test vector files generated with git-LFS tracking.
- 12 perceptual ref/degraded pairs covering noise, tonal, temporal,
  dynamic, and room degradation types.
- Demo mode validated: Stage 1 (bass) and Stage 4 (room) show measurable
  improvement on synthetic IR.
- **Stage 3 excess-phase FIR bug fixed**: cepstral method corrected
  (sign of min-phase, unwrap/clip of excess phase, DC-gain normalisation).
  Excess-phase correction now gated behind `Stage3Config.excess_phase_correction`
  (default `False`) until fully validated.
- **39 unit tests passing** across DSP primitives and perceptual metrics.
- **PEAQ MOV diagnostics** wired up via `pipeline/perceptual/peaq.py`
  (subprocess wrapper for GstPEAQ with per-stage MOV mapping).
- **Zwicker loudness** integrated via `pipeline/perceptual/loudness.py`
  (wraps mosqito for specific loudness, sharpness, bass assessment).

### Known issues
- GstPEAQ and mosqito are optional runtime dependencies; tests skip
  gracefully if they are unavailable.
- Gradient-based optimiser end-to-end convergence not yet validated.

### Next steps
See `TOMORROW.md` for the prioritised development roadmap.

## Working with test vectors

Test vectors are WAV and NPY files (~18 MB total) stored as regular git
objects. The generation script `test_vectors/generate.py` is deterministic
(fixed seeds, analytic formulae) so re-running it produces identical output.
The script is the source of truth — if you need to change a test vector,
edit the generator and re-run `make vectors`.

LFS tracking patterns are prepared in `.gitattributes` (commented out) for
when a remote with LFS support is available.

## Git workflow

- Development branch: see the branch you're on (`git branch`).
- Submodules: run `git submodule update --init` after cloning.
