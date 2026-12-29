"""Text -> Chotu-TTS phoneme IDs using the Mandarin G2P, written as a u32 list.

Usage: .venv/bin/python scripts/make_ids.py "文本" assets/ids.txt
"""

import json
import sys
from pathlib import Path

from misaki import zh

ROOT = Path(__file__).resolve().parent.parent


def main():
    text = sys.argv[1]
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "assets" / "ids.txt"
    vocab = json.loads((ROOT / "assets" / "vocab.json").read_text())

    g2p = zh.ZHG2P()
    ipa, _ = g2p(text)
    ids, unknown = [], set()
    for ch in ipa:
        if ch in vocab:
            ids.append(vocab[ch])
        elif ch != " ":
            unknown.add(ch)
    if unknown:
        print(f"warning: skipped symbols not in vocab: {sorted(unknown)}")
    out.write_text(" ".join(str(i) for i in ids) + "\n")
    print(f"ipa: {ipa}")
    print(f"{len(ids)} phoneme ids -> {out}")


if __name__ == "__main__":
    main()
