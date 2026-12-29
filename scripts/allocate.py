"""Mixed-precision bit allocation under a byte budget.

Uses per-tensor weight error vs the fp32 checkpoint as a proxy for quality.
Run with the project venv: .venv/bin/python scripts/allocate.py
"""

import json
import math
from pathlib import Path

import numpy as np

import ctts

ROOT = Path(__file__).resolve().parent.parent
I8 = ROOT / "models" / "chotu_v0_3_stream_i8.ctts"
FP32 = ROOT / "models" / "chotu_v0_3_stream_fp32.ctts"
WASM = 48 * 1024
TARGET = 500 * 1024


def quant_mse(x: np.ndarray, bits: int, group: int) -> float:
    levels = 2 ** (bits - 1) - 1
    err = 0.0
    for start in range(0, len(x), group):
        block = x[start:start + group]
        amax = float(np.max(np.abs(block))) if len(block) else 0.0
        s = amax / levels if amax > 0 else 1e-30
        q = np.clip(np.round(block / s), -levels - 1, levels)
        d = q * s - block
        err += float(np.dot(d, d))
    return err


def main():
    c8 = ctts.parse(I8.read_bytes())
    cf = ctts.parse(FP32.read_bytes())
    ref = {e.name: e for e in cf.entries}

    tensors = []
    non_mat = 0
    for e in c8.entries:
        if e.kind != "i8_matrix":
            non_mat += e.payload_len
            continue
        q = np.asarray(ctts.dequant_matrix(c8, e), dtype=np.float64)
        f = np.asarray(ctts.dequant_matrix(cf, ref[e.name]), dtype=np.float64)
        assert len(q) == len(f)
        ref_ss = float(np.dot(f, f))
        cand = {}
        for group in (32, 64, 128):
            for bits in (2, 3, 4, 5, 6, 8):
                if bits == 8:
                    mse = float(np.dot(q - f, q - f))  # keep the i8 itself
                    cost = e.n + math.ceil(e.n / group) * 2
                else:
                    mse = quant_mse(q, bits, group)
                    cost = math.ceil(e.n * bits / 8) + math.ceil(e.n / group) * 2
                cand[(bits, group)] = (mse, cost)
        tensors.append({"name": e.name, "n": e.n, "ref_ss": ref_ss, "cand": cand})

    total_ref = sum(t["ref_ss"] for t in tensors)
    print(f"non-matrix payload: {non_mat:,} B ({non_mat/1024:.1f} KiB)")
    print(f"500 KiB target: wasm {WASM/1024:.1f} KiB -> matrix budget "
          f"{(TARGET - WASM - non_mat)/1024:.1f} KiB")

    def evaluate(choice):
        mse = sum(t["cand"][choice[t["name"]]][0] for t in tensors)
        size = sum(t["cand"][choice[t["name"]]][1] for t in tensors)
        return mse, size

    for group in (32, 64, 128):
        budget = TARGET - WASM - non_mat
        # start at 2-bit, greedily upgrade the tensor with best error drop per byte
        choice = {t["name"]: (2, group) for t in tensors}
        used = sum(t["cand"][(2, group)][1] for t in tensors)
        while True:
            best = None
            for t in tensors:
                cur = choice[t["name"]]
                cur_mse = t["cand"][cur][0]
                cur_cost = t["cand"][cur][1]
                for bits in (3, 4, 5, 6, 8):
                    nxt = (bits, group)
                    nm, nc = t["cand"][nxt]
                    gain = cur_mse - nm
                    extra = nc - cur_cost
                    if extra <= 0 and gain <= 0:
                        continue
                    if used + extra > budget:
                        continue
                    score = gain / extra if extra > 0 else float("inf")
                    if gain > 0 and (best is None or score > best[0]):
                        best = (score, t["name"], nxt, extra, gain)
            if best is None:
                break
            _, name, nxt, extra, _ = best
            t = next(t for t in tensors if t["name"] == name)
            choice[name] = nxt
            used += extra
        mse, size = evaluate(choice)
        rel = math.sqrt(mse / total_ref)
        hist = {}
        for v in choice.values():
            hist[v[0]] = hist.get(v[0], 0) + 1
        total = size + non_mat + WASM
        print(f"group {group:>3}: matrix {size/1024:6.1f} KiB  model {(size+non_mat)/1024:6.1f} KiB"
              f"  +wasm {total/1024:6.1f} KiB  relRMS {rel:.4f}  bits {dict(sorted(hist.items()))}")

    # what uniform 4-bit gives for reference
    for group in (32, 64, 128):
        mse = sum(t["cand"][(4, group)][0] for t in tensors)
        size = sum(t["cand"][(4, group)][1] for t in tensors)
        print(f"uniform 4b/g{group}: matrix {size/1024:6.1f} KiB  +nonmat {((size+non_mat)/1024):6.1f}"
              f"  +wasm {((size+non_mat+WASM)/1024):6.1f} KiB  relRMS {math.sqrt(mse/total_ref):.4f}")

    (ROOT / "results" / "allocation.json").write_text(json.dumps({"note": "see stdout"}, indent=2))


if __name__ == "__main__":
    main()
