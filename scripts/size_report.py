"""Check the compressed transfer budget of the nano package.

Usage: .venv/bin/python scripts/size_report.py
Exits non-zero if weights + wasm exceed 500,000 bytes brotli.
"""

import sys
from pathlib import Path

import brotli

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = ROOT / "demo" / "models" / "chotu_v0_3_stream_i4g32_f16v.ctts"
WASM = ROOT / "demo" / "vendor" / "chotu_tts_core_bg.wasm"
LIMIT = 500_000


def br_size(p: Path) -> tuple[int, int]:
    raw = p.read_bytes()
    return len(raw), len(brotli.compress(raw, quality=11))


def main() -> int:
    missing = [p for p in (WEIGHTS, WASM) if not p.exists()]
    if missing:
        print("missing:", ", ".join(str(p) for p in missing))
        return 2
    wr, wb = br_size(WEIGHTS)
    mr, mb = br_size(WASM)
    total = wb + mb
    print(f"{'artifact':<42} {'raw':>10} {'brotli':>10}")
    print(f"{'INT4 g32 + f16 weights':<42} {wr:>10,} {wb:>10,}")
    print(f"{'WASM SIMD engine':<42} {mr:>10,} {mb:>10,}")
    print(f"{'total transfer':<42} {wr + mr:>10,} {total:>10,}")
    print(f"limit {LIMIT:,}: {'OK' if total <= LIMIT else 'OVER'} "
          f"({total - LIMIT:+,} B)")
    return 0 if total <= LIMIT else 1


if __name__ == "__main__":
    sys.exit(main())
