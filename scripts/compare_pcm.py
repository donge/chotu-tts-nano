"""Perceptual-ish comparison of dumped PCM outputs + WAV export for listening.

- writes 16-bit 24 kHz WAVs to results/wav/
- log-mel spectral distance (dB)
- MFCC-based mel-cepstral distortion (MCD, dB)
- pairwise against fp32 and against the shipped INT8 model

Usage: .venv/bin/python scripts/compare_pcm.py
"""

import struct
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
PCM = ROOT / "results" / "pcm"
WAV = ROOT / "results" / "wav"
SR, N_FFT, HOP = 24000, 512, 300
N_MELS, N_MFCC = 80, 13


def load(p: Path) -> np.ndarray:
    return np.fromfile(p, dtype="<f4")


def write_wav(path: Path, x: np.ndarray):
    y = np.clip(x, -1.0, 1.0)
    pcm = (y * 32767.0).astype("<i2").tobytes()
    hdr = b"RIFF" + struct.pack("<I", 36 + len(pcm)) + b"WAVEfmt "
    hdr += struct.pack("<IHHIIHH", 16, 1, 1, SR, SR * 2, 2, 16)
    hdr += b"data" + struct.pack("<I", len(pcm))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(hdr + pcm)


def frames(x: np.ndarray) -> np.ndarray:
    win = np.hanning(N_FFT + 1)[:N_FFT]
    n = 1 + max(0, (len(x) - N_FFT) // HOP)
    s = np.lib.stride_tricks.as_strided(
        x, shape=(n, N_FFT), strides=(x.strides[0] * HOP, x.strides[0])
    )
    return s * win


def mel_fb() -> np.ndarray:
    def hz2mel(f):
        return 2595.0 * np.log10(1.0 + f / 700.0)

    def mel2hz(m):
        return 700.0 * (10.0 ** (m / 2595.0) - 1.0)

    mels = np.linspace(hz2mel(0), hz2mel(SR / 2), N_MELS + 2)
    hz = mel2hz(mels)
    bins = np.floor((N_FFT + 1) * hz / SR).astype(int)
    fb = np.zeros((N_MELS, N_FFT // 2 + 1))
    for m in range(1, N_MELS + 1):
        l, c, r = bins[m - 1], bins[m], bins[m + 1]
        for k in range(l, c):
            fb[m - 1, k] = (k - l) / max(c - l, 1)
        for k in range(c, r):
            fb[m - 1, k] = (r - k) / max(r - c, 1)
    return fb


FB = mel_fb()
_K = np.arange(N_MFCC)
_NORM = np.where(_K == 0, np.sqrt(1.0 / N_MELS), np.sqrt(2.0 / N_MELS))
DCT = _NORM[:, None] * np.cos(
    np.pi / N_MELS * (np.arange(N_MELS) + 0.5)[None, :] * _K[:, None]
)


def logmel(x: np.ndarray) -> np.ndarray:
    mag = np.abs(np.fft.rfft(frames(x), axis=1)) ** 2
    mel = mag @ FB.T
    return 10.0 * np.log10(np.maximum(mel, 1e-10))


def mfcc(x: np.ndarray) -> np.ndarray:
    return logmel(x) @ DCT.T


def metrics(ref: np.ndarray, x: np.ndarray) -> dict:
    lm_a, lm_b = logmel(ref), logmel(x)
    n = min(len(lm_a), len(lm_b))
    lm_a, lm_b = lm_a[:n], lm_b[:n]
    diff = lm_a - lm_b
    mcd = (10.0 / np.log(10)) * np.sqrt(2.0 * np.sum((mfcc(ref)[:n] - mfcc(x)[:n])[:, 1:] ** 2, axis=1)).mean()
    return {
        "frames": n,
        "logmel_mae_db": float(np.mean(np.abs(diff))),
        "logmel_rmse_db": float(np.sqrt(np.mean(diff ** 2))),
        "logmel_corr": float(np.corrcoef(lm_a.ravel(), lm_b.ravel())[0, 1]),
        "mcd_db": float(mcd),
    }


def main():
    files = sorted(PCM.glob("*.f32"))
    if not files:
        raise SystemExit("no PCM dumps; run the quality example first")
    data = {p.stem: load(p) for p in files}
    for name, x in data.items():
        write_wav(WAV / f"{name}.wav", x)
    ref_name = next(k for k in data if "fp32" in k)
    i8_name = next(k for k in data if "i8" in k)
    ref = data[ref_name]

    print(f"WAVs written to {WAV}\n")
    print(f"{'variant':<32} {'frames':>6} {'logmelMAE':>10} {'logmelRMSE':>11} {'logmelCorr':>11} {'MCD dB':>8}")
    for name, x in data.items():
        if name == ref_name:
            continue
        m = metrics(ref, x)
        print(f"{name:<32} {m['frames']:>6} {m['logmel_mae_db']:>10.2f} {m['logmel_rmse_db']:>11.2f} "
              f"{m['logmel_corr']:>11.4f} {m['mcd_db']:>8.2f}")

    print(f"\npairwise vs shipped INT8 ({i8_name}):")
    print(f"{'variant':<32} {'logmelMAE':>10} {'logmelRMSE':>11} {'logmelCorr':>11} {'MCD dB':>8}")
    for name, x in data.items():
        if name == i8_name:
            continue
        m = metrics(data[i8_name], x)
        print(f"{name:<32} {m['logmel_mae_db']:>10.2f} {m['logmel_rmse_db']:>11.2f} "
              f"{m['logmel_corr']:>11.4f} {m['mcd_db']:>8.2f}")


if __name__ == "__main__":
    main()
