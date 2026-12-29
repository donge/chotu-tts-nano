"""Spectral comparison of dumped PCM outputs (phase-insensitive).

The neural vocoder is phase-sensitive: tiny weight changes decorrelate the raw
waveform even when the audio sounds the same. Compare log-magnitude STFT frames
instead.

Usage: .venv/bin/python scripts/compare_pcm.py
"""

from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PCM = ROOT / "results" / "pcm"
N_FFT, HOP = 512, 300


def load(p: Path) -> np.ndarray:
    return np.fromfile(p, dtype="<f4")


def stft_mag(x: np.ndarray) -> np.ndarray:
    win = np.hanning(N_FFT + 1)[:N_FFT].astype(np.float64)
    n = 1 + max(0, (len(x) - N_FFT) // HOP)
    frames = np.lib.stride_tricks.as_strided(
        x, shape=(n, N_FFT), strides=(x.strides[0] * HOP, x.strides[0])
    ).astype(np.float64) * win
    return np.abs(np.fft.rfft(frames, axis=1))


def compare(ref: np.ndarray, x: np.ndarray) -> dict:
    a = stft_mag(ref)
    b = stft_mag(x)
    n = min(len(a), len(b))
    a, b = a[:n], b[:n]
    la, lb = np.log1p(a), np.log1p(b)
    corr = np.corrcoef(la.ravel(), lb.ravel())[0, 1]
    sc = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)
    # per-frame energy envelope correlation
    ea, eb = a.sum(1), b.sum(1)
    env = np.corrcoef(ea, eb)[0, 1]
    return {"frames": n, "logmag_corr": corr, "spectral_conv": sc, "energy_env_corr": env}


def main():
    files = sorted(PCM.glob("*.f32"))
    if not files:
        raise SystemExit("no PCM dumps; run the quality example first")
    data = {p.stem: load(p) for p in files}
    ref_name = next(k for k in data if "fp32" in k)
    ref = data[ref_name]
    print(f"reference: {ref_name} ({len(ref)} samples, {len(ref)/24000:.2f}s)\n")
    print(f"{'variant':<32} {'frames':>6} {'logmag':>8} {'specConv':>9} {'envCorr':>8}")
    for name, x in data.items():
        if name == ref_name:
            continue
        m = compare(ref, x)
        print(f"{name:<32} {m['frames']:>6} {m['logmag_corr']:>8.4f} "
              f"{m['spectral_conv']:>9.4f} {m['energy_env_corr']:>8.4f}")


if __name__ == "__main__":
    main()
