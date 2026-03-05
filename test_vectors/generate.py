#!/usr/bin/env python3
"""Generate deterministic test vectors for the perceptual tuning pipeline.

All signals are generated from fixed seeds / analytic formulae so they can
be regenerated identically. The WAV files are tracked with git-LFS and
committed for convenience, but this script is the source of truth.

Usage:
    python test_vectors/generate.py          # generate everything
    python test_vectors/generate.py --list   # show what would be generated
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfilt, fftconvolve

ROOT = Path(__file__).parent
SR_48 = 48000
SR_22 = 22050  # CDPAM native rate

# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def write_wav(path: Path, data: np.ndarray, sr: int):
    """Write a 32-bit float WAV, creating parent dirs as needed."""
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), data.astype(np.float32), sr, subtype="FLOAT")


def write_npy(path: Path, data: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(path), data)


# ---------------------------------------------------------------------------
# 1. Impulse responses — synthetic rooms with known characteristics
# ---------------------------------------------------------------------------

def make_ir_anechoic(sr: int = SR_48) -> np.ndarray:
    """Perfect Dirac delta — anechoic 'room' (identity system)."""
    ir = np.zeros(int(0.1 * sr))
    ir[0] = 1.0
    return ir


def make_ir_small_room(sr: int = SR_48) -> np.ndarray:
    """Small domestic room (~30 m^3).

    Characteristics:
    - RT60 ≈ 0.35 s
    - Strong axial mode at 57 Hz (room length ~3 m)
    - Tangential mode at 113 Hz
    - Early reflections at 2.9, 4.4, 5.8, 8.7 ms
    """
    n = int(0.6 * sr)
    ir = np.zeros(n)
    t = np.arange(n) / sr

    # Direct sound
    ir[0] = 1.0

    # Early reflections (distance / 343 m/s, with sign flips for phase)
    for delay_ms, amp in [(2.9, -0.45), (4.4, 0.35), (5.8, -0.28),
                          (8.7, 0.22), (11.6, -0.15)]:
        idx = int(delay_ms * sr / 1000)
        if idx < n:
            ir[idx] += amp

    # Diffuse tail
    rt60 = 0.35
    decay = np.exp(-6.9 * t / rt60)
    rng = np.random.default_rng(100)
    ir += 0.008 * rng.standard_normal(n) * decay

    # Room modes
    for freq, q, gain in [(57.0, 10.0, 0.50), (113.0, 7.0, 0.30),
                          (170.0, 5.0, 0.15)]:
        w = 2 * np.pi * freq / sr
        damp = w / (2 * q)
        ir += gain * np.exp(-damp * np.arange(n)) * np.sin(w * np.arange(n))

    ir /= np.max(np.abs(ir))
    return ir


def make_ir_large_room(sr: int = SR_48) -> np.ndarray:
    """Larger listening room (~80 m^3).

    Characteristics:
    - RT60 ≈ 0.55 s
    - Fundamental mode at 35 Hz
    - Denser early reflections
    """
    n = int(1.0 * sr)
    ir = np.zeros(n)
    t = np.arange(n) / sr

    ir[0] = 1.0
    for delay_ms, amp in [(4.1, -0.40), (6.7, 0.32), (8.2, -0.25),
                          (10.5, 0.20), (13.9, -0.18), (17.4, 0.12)]:
        idx = int(delay_ms * sr / 1000)
        if idx < n:
            ir[idx] += amp

    rt60 = 0.55
    decay = np.exp(-6.9 * t / rt60)
    rng = np.random.default_rng(200)
    ir += 0.006 * rng.standard_normal(n) * decay

    for freq, q, gain in [(35.0, 12.0, 0.55), (70.0, 8.0, 0.35),
                          (105.0, 6.0, 0.20), (140.0, 5.0, 0.12)]:
        w = 2 * np.pi * freq / sr
        damp = w / (2 * q)
        ir += gain * np.exp(-damp * np.arange(n)) * np.sin(w * np.arange(n))

    ir /= np.max(np.abs(ir))
    return ir


def make_ir_problematic(sr: int = SR_48) -> np.ndarray:
    """Worst-case room: heavy mode, strong flutter echo, long ringing.

    Useful as a stress test for every pipeline stage.
    """
    n = int(1.0 * sr)
    ir = np.zeros(n)
    t = np.arange(n) / sr

    ir[0] = 1.0
    # Flutter echo (regular repeats every ~6 ms from parallel walls)
    for k in range(1, 25):
        idx = int(k * 5.8 * sr / 1000)
        if idx < n:
            ir[idx] += 0.5 * (0.85 ** k) * ((-1) ** k)

    rt60 = 0.7
    decay = np.exp(-6.9 * t / rt60)
    rng = np.random.default_rng(300)
    ir += 0.010 * rng.standard_normal(n) * decay

    # Severe room modes
    for freq, q, gain in [(42.0, 15.0, 0.70), (84.0, 12.0, 0.45),
                          (126.0, 10.0, 0.30), (3200.0, 30.0, 0.20)]:
        w = 2 * np.pi * freq / sr
        damp = w / (2 * q)
        ir += gain * np.exp(-damp * np.arange(n)) * np.sin(w * np.arange(n))

    ir /= np.max(np.abs(ir))
    return ir


# ---------------------------------------------------------------------------
# 2. Excitation / test signals
# ---------------------------------------------------------------------------

def make_log_sweep(sr: int = SR_48) -> np.ndarray:
    """5-second log sweep 20-20k Hz."""
    from pipeline.measurement.signals import log_sweep
    return log_sweep(5.0, sr)


def make_pink_noise(sr: int = SR_48) -> np.ndarray:
    """5-second deterministic pink noise."""
    from pipeline.measurement.signals import pink_noise
    return pink_noise(5.0, sr, seed=42)


def make_impulse(sr: int = SR_48) -> np.ndarray:
    """Single-sample impulse (Dirac delta)."""
    sig = np.zeros(sr)  # 1 second
    sig[0] = 1.0
    return sig


def make_multitone(sr: int = SR_48) -> np.ndarray:
    """Multi-tone test: simultaneous sinusoids at octave centres.

    Useful for verifying EQ behaviour at specific frequencies.
    """
    duration = 3.0
    n = int(duration * sr)
    t = np.arange(n) / sr
    freqs = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    sig = np.zeros(n)
    for f in freqs:
        if f < sr / 2:
            sig += 0.1 * np.sin(2 * np.pi * f * t)
    sig /= np.max(np.abs(sig)) + 1e-12
    sig *= 0.7
    return sig


def make_speech_like(sr: int = SR_48) -> np.ndarray:
    """Synthetic speech-like signal: modulated filtered noise.

    Simulates speech temporal envelope (4-5 Hz modulation) with formant-like
    spectral shaping. Useful for STOI metric evaluation without needing
    real speech recordings.
    """
    duration = 4.0
    n = int(duration * sr)
    t = np.arange(n) / sr
    rng = np.random.default_rng(77)

    # Broadband excitation
    excitation = rng.standard_normal(n)

    # Formant-like bandpass filters (F1≈500, F2≈1500, F3≈2500 Hz)
    shaped = np.zeros(n)
    for fc, bw, gain in [(500, 100, 1.0), (1500, 150, 0.7), (2500, 200, 0.4)]:
        low = max(fc - bw, 20)
        high = min(fc + bw, sr / 2 - 1)
        sos = butter(2, [low, high], btype="band", fs=sr, output="sos")
        shaped += gain * sosfilt(sos, excitation)

    # Speech-like amplitude modulation (~4 Hz syllable rate)
    envelope = 0.5 * (1.0 + np.sin(2 * np.pi * 4.0 * t))
    # Add some randomness to envelope
    env_noise = np.abs(rng.standard_normal(n))
    sos_lp = butter(2, 8, btype="low", fs=sr, output="sos")
    env_noise = sosfilt(sos_lp, env_noise)
    env_noise /= np.max(env_noise) + 1e-12
    envelope *= env_noise

    sig = shaped * envelope
    sig /= np.max(np.abs(sig)) + 1e-12
    sig *= 0.6
    return sig


# ---------------------------------------------------------------------------
# 3. Perceptual reference/degraded pairs for metric validation
# ---------------------------------------------------------------------------

def make_perceptual_pairs(sr: int = SR_48) -> list[tuple[str, np.ndarray, np.ndarray, str]]:
    """Generate reference/degraded pairs with known degradation types.

    Returns list of (name, reference, degraded, description).
    Each pair exercises a different perceptual dimension that the
    pipeline metrics should detect.
    """
    pairs = []

    # Base signal: pink noise for broadband tests
    ref_pink = make_pink_noise(sr)[:sr * 3]  # 3 seconds
    # Base signal: speech-like for intelligibility tests
    ref_speech = make_speech_like(sr)[:sr * 3]

    # --- Pair 1: Identical (sanity check — distance should be ~0) ---
    pairs.append(("identical", ref_pink, ref_pink.copy(),
                  "Identical signals. All metrics should report zero/perfect."))

    # --- Pair 2: Added white noise at -20 dB SNR ---
    rng = np.random.default_rng(500)
    noise_level = np.sqrt(np.mean(ref_pink ** 2)) * 0.1  # -20 dB
    noisy = ref_pink + noise_level * rng.standard_normal(len(ref_pink))
    pairs.append(("noise_20dB", ref_pink, noisy,
                  "White noise at -20 dB SNR. Mild degradation."))

    # --- Pair 3: Added white noise at -6 dB SNR ---
    noise_level_6 = np.sqrt(np.mean(ref_pink ** 2)) * 0.5
    noisy_6 = ref_pink + noise_level_6 * rng.standard_normal(len(ref_pink))
    pairs.append(("noise_6dB", ref_pink, noisy_6,
                  "White noise at -6 dB SNR. Severe degradation."))

    # --- Pair 4: Bass boost (+10 dB shelf below 200 Hz) ---
    from pipeline.dsp.biquad import biquad_lowshelf_coeffs
    sos_bass = biquad_lowshelf_coeffs(200.0, 10.0, 0.7, sr).reshape(1, 6)
    bass_boosted = sosfilt(sos_bass, ref_pink)
    pairs.append(("bass_boost_10dB", ref_pink, bass_boosted,
                  "+10 dB low shelf at 200 Hz. Tonal imbalance — boomy."))

    # --- Pair 5: Treble cut (-8 dB shelf above 4 kHz) ---
    from pipeline.dsp.biquad import biquad_highshelf_coeffs
    sos_treble = biquad_highshelf_coeffs(4000.0, -8.0, 0.7, sr).reshape(1, 6)
    treble_cut = sosfilt(sos_treble, ref_pink)
    pairs.append(("treble_cut_8dB", ref_pink, treble_cut,
                  "-8 dB high shelf at 4 kHz. Dull/muffled."))

    # --- Pair 6: Narrow resonance at 3 kHz (ringing) ---
    from pipeline.dsp.biquad import biquad_peaking_coeffs
    sos_ring = biquad_peaking_coeffs(3000.0, 12.0, 20.0, sr).reshape(1, 6)
    ringing = sosfilt(sos_ring, ref_pink)
    pairs.append(("resonance_3kHz", ref_pink, ringing,
                  "+12 dB Q=20 peak at 3 kHz. Audible ringing on transients."))

    # --- Pair 7: Comb filtering (simulating a strong early reflection) ---
    delay_samples = int(0.005 * sr)  # 5 ms reflection
    delayed = np.zeros_like(ref_pink)
    delayed[delay_samples:] = ref_pink[:-delay_samples]
    combed = ref_pink + 0.6 * delayed
    combed /= np.max(np.abs(combed)) + 1e-12
    combed *= np.max(np.abs(ref_pink))
    pairs.append(("comb_5ms", ref_pink, combed,
                  "Comb filter from 5 ms reflection at -4.4 dB. Colouration."))

    # --- Pair 8: Temporal smearing (convolution with wide Gaussian) ---
    smear_kernel = np.exp(-0.5 * ((np.arange(201) - 100) / 15) ** 2)
    smear_kernel /= smear_kernel.sum()
    smeared = fftconvolve(ref_pink, smear_kernel, mode="same")
    pairs.append(("temporal_smear", ref_pink, smeared,
                  "Gaussian temporal smearing (σ=15 samples). Loss of transients."))

    # --- Pair 9: Clipping at 50% amplitude (dynamic range) ---
    clipped = np.clip(ref_pink, -0.5 * np.max(np.abs(ref_pink)),
                      0.5 * np.max(np.abs(ref_pink)))
    pairs.append(("clipped_50pct", ref_pink, clipped,
                  "Hard clipping at 50% peak. Harmonic distortion."))

    # --- Pair 10: Room-convolved vs anechoic (small room) ---
    ir_small = make_ir_small_room(sr)
    room_conv = fftconvolve(ref_pink, ir_small, mode="full")[:len(ref_pink)]
    room_conv /= np.max(np.abs(room_conv)) + 1e-12
    room_conv *= np.max(np.abs(ref_pink))
    pairs.append(("room_small", ref_pink, room_conv,
                  "Convolution with small-room IR. Combined tonal+temporal+spatial."))

    # --- Pair 11: Speech-like with temporal smearing (STOI-relevant) ---
    smeared_speech = fftconvolve(ref_speech, smear_kernel, mode="same")
    pairs.append(("speech_smeared", ref_speech, smeared_speech,
                  "Speech-like signal with temporal smearing. STOI should detect."))

    # --- Pair 12: Speech-like with room convolution ---
    room_speech = fftconvolve(ref_speech, ir_small, mode="full")[:len(ref_speech)]
    room_speech /= np.max(np.abs(room_speech)) + 1e-12
    room_speech *= np.max(np.abs(ref_speech))
    pairs.append(("speech_room", ref_speech, room_speech,
                  "Speech-like in small room. Tests intelligibility degradation."))

    return pairs


# ---------------------------------------------------------------------------
# 4. Target curves as numpy arrays
# ---------------------------------------------------------------------------

def make_target_curves(sr: int = SR_48, n_fft: int = 8192):
    """Generate target curve data files."""
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / sr)

    curves = {}

    # Harman
    from pipeline.stages.stage2_tonal import harman_target_curve
    curves["harman"] = harman_target_curve(freqs)

    # B&K house curve
    from pipeline.utils.target_curves import bk_house_curve, flat_with_bass_tilt
    curves["bk_house"] = bk_house_curve(freqs)

    # Flat with bass tilt (3 dB and 6 dB)
    curves["bass_tilt_3dB"] = flat_with_bass_tilt(freqs, 3.0)
    curves["bass_tilt_6dB"] = flat_with_bass_tilt(freqs, 6.0)

    return freqs, curves


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def generate_all():
    manifest = {"sample_rate_48k": SR_48, "sample_rate_22k": SR_22, "files": []}

    # --- Impulse responses ---
    print("Generating impulse responses...")
    ir_specs = [
        ("anechoic", make_ir_anechoic, "Dirac delta — identity system"),
        ("small_room", make_ir_small_room, "Small domestic room, RT60≈0.35s, modes at 57/113/170 Hz"),
        ("large_room", make_ir_large_room, "Large room, RT60≈0.55s, modes at 35/70/105/140 Hz"),
        ("problematic", make_ir_problematic, "Worst-case: flutter echo, heavy modes, resonance at 3.2 kHz"),
    ]
    for name, fn, desc in ir_specs:
        ir = fn(SR_48)
        path = ROOT / "impulse_responses" / f"{name}.wav"
        write_wav(path, ir, SR_48)
        manifest["files"].append({
            "path": str(path.relative_to(ROOT)),
            "type": "impulse_response",
            "name": name,
            "description": desc,
            "sample_rate": SR_48,
            "duration_s": round(len(ir) / SR_48, 3),
            "peak_db": round(20 * np.log10(np.max(np.abs(ir)) + 1e-12), 1),
        })
        print(f"  {path.name}  ({len(ir)/SR_48:.2f}s)")

    # --- Excitation signals ---
    print("Generating excitation signals...")
    exc_specs = [
        ("log_sweep_20_20k", make_log_sweep,
         "Log sweep 20-20kHz, 5s. Standard measurement signal."),
        ("pink_noise", make_pink_noise,
         "Pink noise, 5s, seed=42. Broadband test signal."),
        ("impulse", make_impulse,
         "Single-sample impulse. System identification."),
        ("multitone_octaves", make_multitone,
         "Simultaneous sinusoids at ISO octave centres. EQ verification."),
        ("speech_like", make_speech_like,
         "Synthetic speech envelope with formant shaping. STOI evaluation."),
    ]
    for name, fn, desc in exc_specs:
        sig = fn(SR_48)
        path = ROOT / "excitation_signals" / f"{name}.wav"
        write_wav(path, sig, SR_48)
        manifest["files"].append({
            "path": str(path.relative_to(ROOT)),
            "type": "excitation_signal",
            "name": name,
            "description": desc,
            "sample_rate": SR_48,
            "duration_s": round(len(sig) / SR_48, 3),
        })
        print(f"  {path.name}  ({len(sig)/SR_48:.2f}s)")

    # Also generate pink noise at 22050 Hz for CDPAM
    sig_22 = make_pink_noise.__wrapped__(SR_22) if hasattr(make_pink_noise, '__wrapped__') else None
    # Just resample
    from scipy.signal import resample
    pink48 = make_pink_noise(SR_48)[:SR_48 * 3]
    pink22 = resample(pink48, int(len(pink48) * SR_22 / SR_48))
    path = ROOT / "excitation_signals" / "pink_noise_22k.wav"
    write_wav(path, pink22, SR_22)
    manifest["files"].append({
        "path": str(path.relative_to(ROOT)),
        "type": "excitation_signal",
        "name": "pink_noise_22k",
        "description": "Pink noise at 22050 Hz (CDPAM native rate).",
        "sample_rate": SR_22,
        "duration_s": round(len(pink22) / SR_22, 3),
    })
    print(f"  pink_noise_22k.wav  ({len(pink22)/SR_22:.2f}s)")

    # --- Perceptual reference/degraded pairs ---
    print("Generating perceptual pairs...")
    pairs = make_perceptual_pairs(SR_48)
    for name, ref, deg, desc in pairs:
        ref_path = ROOT / "perceptual_pairs" / name / "reference.wav"
        deg_path = ROOT / "perceptual_pairs" / name / "degraded.wav"
        write_wav(ref_path, ref, SR_48)
        write_wav(deg_path, deg, SR_48)
        manifest["files"].append({
            "path": str(ref_path.relative_to(ROOT)),
            "type": "perceptual_pair_reference",
            "pair_name": name,
            "description": desc,
            "sample_rate": SR_48,
            "duration_s": round(len(ref) / SR_48, 3),
        })
        manifest["files"].append({
            "path": str(deg_path.relative_to(ROOT)),
            "type": "perceptual_pair_degraded",
            "pair_name": name,
            "description": desc,
            "sample_rate": SR_48,
            "duration_s": round(len(deg) / SR_48, 3),
        })
        print(f"  {name}/  ref+deg ({len(ref)/SR_48:.1f}s) — {desc[:60]}")

    # --- Target curves as .npy ---
    print("Generating target curves...")
    freqs, curves = make_target_curves(SR_48)
    freq_path = ROOT / "target_curves" / "frequencies.npy"
    write_npy(freq_path, freqs)
    manifest["files"].append({
        "path": str(freq_path.relative_to(ROOT)),
        "type": "target_curve_frequencies",
        "description": "Frequency axis for all target curves.",
        "n_fft": 8192,
        "sample_rate": SR_48,
    })
    for name, curve in curves.items():
        curve_path = ROOT / "target_curves" / f"{name}.npy"
        write_npy(curve_path, curve)
        manifest["files"].append({
            "path": str(curve_path.relative_to(ROOT)),
            "type": "target_curve",
            "name": name,
            "description": f"{name} target curve (dB relative to flat).",
        })
        print(f"  {name}.npy")

    # --- Write manifest ---
    manifest_path = ROOT / "manifest.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nManifest written to {manifest_path}")
    print(f"Total files: {len(manifest['files'])}")


def list_all():
    """Print what would be generated without generating."""
    print("Impulse responses:")
    for name in ["anechoic", "small_room", "large_room", "problematic"]:
        print(f"  impulse_responses/{name}.wav")

    print("\nExcitation signals:")
    for name in ["log_sweep_20_20k", "pink_noise", "impulse",
                 "multitone_octaves", "speech_like", "pink_noise_22k"]:
        print(f"  excitation_signals/{name}.wav")

    print("\nPerceptual pairs (reference.wav + degraded.wav each):")
    pair_names = ["identical", "noise_20dB", "noise_6dB", "bass_boost_10dB",
                  "treble_cut_8dB", "resonance_3kHz", "comb_5ms",
                  "temporal_smear", "clipped_50pct", "room_small",
                  "speech_smeared", "speech_room"]
    for name in pair_names:
        print(f"  perceptual_pairs/{name}/")

    print("\nTarget curves (.npy):")
    for name in ["frequencies", "harman", "bk_house", "bass_tilt_3dB", "bass_tilt_6dB"]:
        print(f"  target_curves/{name}.npy")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate test vectors")
    parser.add_argument("--list", action="store_true", help="List files without generating")
    args = parser.parse_args()

    if args.list:
        list_all()
    else:
        # Ensure pipeline is importable
        sys.path.insert(0, str(ROOT.parent))
        generate_all()
