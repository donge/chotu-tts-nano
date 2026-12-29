"""Size / compressibility / quantization experiments for the Chotu-TTS weights.

Goal: what does the 500 KB (wasm + weights) budget look like?

Run: python3 scripts/analyze.py
"""

import bz2
import json
import lzma
import math
import struct
import zlib
from collections import Counter, defaultdict
from pathlib import Path

import ctts

ROOT = Path(__file__).resolve().parent.parent
I8 = ROOT / "models" / "chotu_v0_3_stream_i8.ctts"
FP32 = ROOT / "models" / "chotu_v0_3_stream_fp32.ctts"


def fmt(n: float) -> str:
    return f"{n / 1024:,.1f} KiB"


def entropy_bits(data: bytes) -> float:
    if not data:
        return 0.0
    c = Counter(data)
    n = len(data)
    return -sum((v / n) * math.log2(v / n) for v in c.values())


def rms(xs) -> float:
    return math.sqrt(sum(x * x for x in xs) / max(1, len(xs)))


def main():
    c8 = ctts.parse(I8.read_bytes())
    cf = ctts.parse(FP32.read_bytes())
    print(f"i8   flags=0b{c8.flags:04b}  size={len(c8.data):,} B ({fmt(len(c8.data))})  entries={len(c8.entries)}")
    print(f"fp32 flags=0b{cf.flags:04b}  size={len(cf.data):,} B ({fmt(len(cf.data))})  entries={len(cf.entries)}")

    # ---------- 1. size breakdown ----------
    by_kind = defaultdict(lambda: [0, 0])
    for e in c8.entries:
        by_kind[e.kind][0] += 1
        by_kind[e.kind][1] += e.payload_len
    print("\n== i8 container breakdown ==")
    for k, (cnt, size) in sorted(by_kind.items(), key=lambda kv: -kv[1][1]):
        print(f"  {k:<10} {cnt:>4} tensors {size:>10,} B ({fmt(size)})")

    mat_n = sum(e.n for e in c8.entries if e.kind == "i8_matrix")
    mat_raw = sum(e.raw_len for e in c8.entries if e.kind == "i8_matrix")
    mat_scale = sum(e.scale_len for e in c8.entries if e.kind == "i8_matrix")
    print(f"  matrices: {mat_n:,} weights, raw {mat_raw:,} B, scales {mat_scale:,} B "
          f"({mat_scale / mat_n:.4f} B/weight)")

    # ---------- 2. lossless compression ----------
    print("\n== lossless compression of the i8 blob ==")
    data = c8.data
    variants = {
        "zlib -9": zlib.compress(data, 9),
        "bz2 -9": bz2.compress(data, 9),
        "lzma (xz) -9e": lzma.compress(data, preset=9 | lzma.PRESET_EXTREME),
    }
    for name, packed in variants.items():
        print(f"  {name:<14} {len(packed):>10,} B ({fmt(len(packed))})  ratio {len(packed)/len(data):.3f}")

    # per-section entropy
    print("\n== entropy of matrix payloads (i8) ==")
    tot_bits = 0.0
    for e in c8.entries:
        if e.kind != "i8_matrix":
            continue
        raw = c8.data[e.raw_off:e.raw_off + e.raw_len]
        tot_bits += entropy_bits(raw) * len(raw)
    print(f"  ideal entropy-coded matrix payload: {tot_bits/8:,.0f} B ({fmt(tot_bits/8)})")
    scales_bytes = sum(e.scale_len for e in c8.entries if e.kind == "i8_matrix")
    print(f"  + scales {scales_bytes:,} B -> {fmt(tot_bits/8 + scales_bytes)}")

    # ---------- 3. quantization error vs fp32 ----------
    ref = {e.name: e for e in cf.entries}
    rows = []
    for e in c8.entries:
        if e.kind != "i8_matrix":
            continue
        r = ref[e.name]
        q = ctts.dequant_matrix(c8, e)
        f = ctts.dequant_matrix(cf, r)
        assert len(q) == len(f)

        def rel(err_sum, ref_sum):
            return math.sqrt(err_sum / ref_sum) if ref_sum else 0.0

        ref_ss = sum(x * x for x in f)
        base_ss = sum((a - b) ** 2 for a, b in zip(q, f))

        def quant_err(bits, group):
            err = 0.0
            levels = 2 ** (bits - 1) - 1  # symmetric
            for start in range(0, len(q), group):
                block = q[start:start + group]
                amax = max(abs(x) for x in block) or 1e-30
                s = amax / levels
                for x, y in zip(block, f[start:start + group]):
                    xi = max(-levels - 1, min(levels, round(x / s)))
                    d = xi * s - y
                    err += d * d
            return rel(err, ref_ss)

        rows.append({
            "name": e.name,
            "n": e.n,
            "rows": e.rows,
            "cols": e.cols,
            "i8_rel": rel(base_ss, ref_ss),
            "q4_row": quant_err(4, e.cols),
            "q4_g32": quant_err(4, 32),
            "q4_g64": quant_err(4, 64),
            "q3_g32": quant_err(3, 32),
            "q2_g32": quant_err(2, 32),
        })

    print("\n== relative RMS weight error vs fp32 (lower is better) ==")
    print(f"  {'i8 baseline':<12} {'4b/row':<10} {'4b/g32':<10} {'4b/g64':<10} {'3b/g32':<10} {'2b/g32':<10}")
    agg = {}
    # aggregate weighted by reference energy per tensor
    energies = []
    for e in c8.entries:
        if e.kind != "i8_matrix":
            continue
        f = ctts.dequant_matrix(cf, ref[e.name])
        energies.append(sum(x * x for x in f))
    for key in ("i8_rel", "q4_row", "q4_g32", "q4_g64", "q3_g32", "q2_g32"):
        num = sum((r[key] ** 2) * en for r, en in zip(rows, energies))
        agg[key] = math.sqrt(num / sum(energies))
    print(f"  {agg['i8_rel']:<12.5f} {agg['q4_row']:<10.5f} {agg['q4_g32']:<10.5f} "
          f"{agg['q4_g64']:<10.5f} {agg['q3_g32']:<10.5f} {agg['q2_g32']:<10.5f}")
    print("  per-tensor i8 vs 4b/g32 (worst 8 by 4-bit error):")
    for r in sorted(rows, key=lambda r: -r["q4_g32"])[:8]:
        print(f"    {r['name']:<22} n={r['n']:>7,}  i8={r['i8_rel']:.4f}  4b/g32={r['q4_g32']:.4f}  3b/g32={r['q3_g32']:.4f}")

    # ---------- 4. projected sizes ----------
    def size_for(bits_fn, group=32, scale_bytes=2):
        total = 0
        for e in c8.entries:
            if e.kind == "i8_matrix":
                bits = bits_fn(e)
                total += math.ceil(e.n * bits / 8)
                total += math.ceil(e.n / group) * scale_bytes
            else:
                total += e.payload_len
        return total

    non_mat = len(c8.data) - mat_raw - mat_scale
    print("\n== projected model blob size (non-matrix payload preserved) ==")
    print(f"  non-matrix payload: {non_mat:,} B ({fmt(non_mat)})")
    for label, bits, group in [
        ("4-bit / group32 f16", lambda e: 4, 32),
        ("4-bit / group64 f16", lambda e: 4, 64),
        ("3-bit / group32 f16", lambda e: 3, 32),
        ("2-bit / group32 f16", lambda e: 2, 32),
    ]:
        s = size_for(bits, group)
        print(f"  {label:<22} {s:>10,} B ({fmt(s)})   +50 KB wasm = {fmt(s + 50 * 1024)}")

    out = {
        "i8_size": len(c8.data),
        "fp32_size": len(cf.data),
        "compression": {k: len(v) for k, v in variants.items()},
        "breakdown": {k: v[1] for k, v in by_kind.items()},
        "matrix_weights": mat_n,
        "matrix_raw": mat_raw,
        "matrix_scales": mat_scale,
        "aggregate_rel_error": agg,
        "per_tensor": rows,
    }
    (ROOT / "results" / "analysis.json").write_text(json.dumps(out, indent=2))
    print(f"\nwrote {ROOT / 'results' / 'analysis.json'}")


if __name__ == "__main__":
    main()
