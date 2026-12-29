"""Re-quantize a `.ctts` blob's matrices from INT8/FP32 to group-wise INT4.

Writes a v1-compatible blob with FLAG_MATRIX_I4 and a `u32` group size stored
right after the flags word. Non-matrix payloads are copied verbatim.

Usage:
  .venv/bin/python scripts/requantize.py \
      --input models/chotu_v0_3_stream_i8.ctts \
      --output models/chotu_v0_3_stream_i4g64.ctts --group 64
"""

import argparse
import struct
from pathlib import Path

import numpy as np

import ctts

FLAG_MATRIX_I4 = 1 << 4
FLAG_MATRIX_I8 = 1 << 0


def matrix_values(c: ctts.Ctts, e: ctts.Entry) -> np.ndarray:
    if e.kind == "f32_matrix":
        return np.frombuffer(c.data, dtype="<f4", count=e.n, offset=e.raw_off).astype(np.float64)
    if e.kind == "i4_matrix":
        scales = np.frombuffer(c.data, dtype="<f2", count=e.scale_len // 2,
                               offset=e.scale_off).astype(np.float64)
        packed = np.frombuffer(c.data, dtype=np.uint8, count=e.raw_len, offset=e.raw_off)
        nib = np.empty(e.raw_len * 2, dtype=np.uint8)
        nib[0::2] = packed & 0x0F
        nib[1::2] = packed >> 4
        q = nib[: e.n].astype(np.int16) - 8
        return q.astype(np.float64) * np.repeat(scales, e.group)[: e.n]
    scales = np.frombuffer(c.data, dtype="<f4", count=e.rows, offset=e.scale_off)
    raw = np.frombuffer(c.data, dtype=np.int8, count=e.n, offset=e.raw_off).reshape(e.rows, e.cols)
    return raw.astype(np.float64) * scales[:, None]


def quantize_i4(vals: np.ndarray, group: int) -> tuple[bytes, bytes]:
    """Returns (f16 scales, packed nibbles) for flat group-wise symmetric INT4."""
    flat = np.asarray(vals, dtype=np.float64).reshape(-1)
    n = flat.size
    n_groups = (n + group - 1) // group
    pad = n_groups * group - n
    blocks = np.concatenate([flat, np.zeros(pad)]).reshape(n_groups, group)
    amax = np.max(np.abs(blocks), axis=1)
    scale = np.where(amax > 0, amax / 7.0, 1e-30)
    q = np.clip(np.rint(blocks / scale[:, None]), -8, 7).astype(np.int8)
    q = q.reshape(-1)[:n]
    nib = (q + 8).astype(np.uint8)
    packed = np.zeros((n + 1) // 2, dtype=np.uint8)
    packed[: n // 2] = nib[0 : 2 * (n // 2) : 2] | (nib[1 : 2 * (n // 2) : 2] << 4)
    if n % 2:
        packed[-1] = nib[-1]
    return scale.astype("<f2").tobytes(), packed.tobytes()


def requantize(buf: bytes, group: int, vec_f16: bool = True) -> bytes:
    c = ctts.parse(buf)
    flags = (c.flags & ~FLAG_MATRIX_I8) | FLAG_MATRIX_I4
    if vec_f16:
        flags |= ctts.FLAG_VEC_F16

    out = bytearray()
    last = 0
    first = True
    for e in c.entries:
        start = e.scale_off if e.scale_off >= 0 else e.raw_off
        end = max(e.raw_off + e.raw_len, e.scale_off + e.scale_len if e.scale_off >= 0 else 0)

        gap = c.data[last:start]
        if first:
            # header: magic(4) version(4) flags(4) [group(4)] lf0_mean(4) lf0_std(4)
            out += c.data[0:8]
            out += struct.pack("<I", flags)
            out += struct.pack("<I", group)
            out += c.data[12:start]
            first = False
        else:
            out += gap

        if e.kind == "i8_matrix":
            vals = matrix_values(c, e)
            scales, packed = quantize_i4(vals, group)
            out += scales
            out += packed
        elif e.kind == "f32_matrix":
            vals = matrix_values(c, e)
            scales, packed = quantize_i4(vals, group)
            out += scales
            out += packed
        elif e.kind in ("f32_vec", "norm") and vec_f16:
            vals = np.frombuffer(c.data, dtype="<f4", count=e.n, offset=e.raw_off)
            if np.max(np.abs(vals)) >= 65504:
                raise ValueError(f"{e.name}: value out of f16 range")
            out += vals.astype("<f2").tobytes()
        else:
            out += c.data[start:end]
        last = end
    out += c.data[last:]

    # validate round-trip structure
    res = ctts.parse(bytes(out))
    assert res.flags & FLAG_MATRIX_I4
    return bytes(out)


def weight_error(orig: bytes, requant: bytes) -> float:
    """Relative RMS error of the requantized matrices vs the original blob."""
    a = ctts.parse(orig)
    b = ctts.parse(requant)
    eb = {e.name: e for e in b.entries}
    num = den = 0.0
    for e in a.entries:
        if e.kind not in ("i8_matrix", "f32_matrix"):
            continue
        x = matrix_values(a, e).reshape(-1)
        y = matrix_values(b, eb[e.name]).reshape(-1)
        num += float(np.sum((x - y) ** 2))
        den += float(np.sum(x * x))
    return float(np.sqrt(num / den))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--group", type=int, default=64)
    ap.add_argument("--keep-vec-f32", action="store_true",
                    help="do not convert vec_f32/norm payloads to f16")
    args = ap.parse_args()

    src = Path(args.input).read_bytes()
    dst = requantize(src, args.group, vec_f16=not args.keep_vec_f32)
    Path(args.output).write_bytes(dst)
    print(f"{args.input}: {len(src):,} B")
    print(f"{args.output}: {len(dst):,} B ({len(dst)/1024:.1f} KiB), group={args.group}")
    print(f"matrix rel-RMS error: {weight_error(src, dst):.5f}")


if __name__ == "__main__":
    main()
