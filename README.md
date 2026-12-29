# chotu-tts-nano

**Can Chotu-TTS v0.3 fit in 500 KB (model + wasm engine)?**

Short answer (measured, not guessed): **yes as compressed download size, with 4-bit weights at
group size 32 and the Zig WASM engine** (461,920 B weights brotli + 14,072 B wasm brotli =
**475,992 B, 464.8 KiB**). That quality was accepted on listening test; g64/g128 were rejected.
Uncompressed runtime artifacts are still ~580 KB, and near-i8 quality at 500 KB needs a smaller
architecture (distillation/pruning + retraining), not better packing or a different engine
language.

> 中文 TL;DR：500 KB **按 brotli 传输体积算可以做到**（4-bit g32 + f16 小参数 +
> Zig 重写的 WASM 引擎：权重 461,920 B + wasm 14,072 B = 475,992 B，464.8 KiB）。
> g32 音质经试听可接受，g64/g128 不可接受。若要求未压缩制品 500 KB 或保持 i8 音质，
> 则做不到，需要更小的模型并重训。

## Baseline

| artifact | size |
| :--- | ---: |
| `chotu-tts-core` wasm (published, Rust, wasm-bindgen + wasm-opt) | 63.6 KB |
| wasm rebuilt here in Rust (wasm-bindgen + wasm-opt, pre-Zig demo build) | 66,877 B (65.3 KiB), brotli 26,417 B |
| wasm rebuilt here in Rust (Rust 1.101, wasm-opt 134, no wasm-bindgen CLI) | 79,688 B (77.8 KiB), SIMD128 81,041 B |
| **wasm rewritten in Zig (`zig/src/main.zig`, raw ABI, no wasm-bindgen)** | **40,658 B (39.7 KiB), brotli 14,072 B** |
| JS glue (`zig/chotu_tts_core.js`) | 4,005 B (wasm-bindgen glue was 10,228 B) |
| `.ctts` INT8 weights | 931,304 B (909.5 KiB) |
| `.ctts` FP32 weights | 3,414,672 B (3.33 MiB) |
| INT8 weights brotli / xz / zstd | 842,886 / 854,640 / 867,452 B |

The published 63.6 KB wasm includes the wasm-bindgen post-pass, which is not installed here;
the 79,688 B / 81,041 B numbers are the pre-bindgen upper bounds. The Zig rewrite removes
wasm-bindgen entirely and lands at 40,658 B raw / 14,072 B brotli, a 39.2% raw reduction
against the 66,877 B Rust + wasm-bindgen demo build. The weight budget still dominates the
500 KB target.

## Where the 909.5 KiB goes

Parsed with `scripts/ctts.py` (mirrors `weights.rs::from_bytes`):

| section | bytes |
| :--- | ---: |
| 25 INT8 matrices (778,032 weights + 30,040 B row scales) | 808,072 |
| 4 noise/creak spectrum banks (INT8) | 49,360 |
| f32 vectors | 32,684 |
| f16 vectors | 31,296 |
| norms | 9,856 |

Lossless compression of the whole blob tops out at ~8%: brotli `842,886 B`, xz `854,640 B`,
zlib `861,800 B`. The INT8 matrix payload has ~7.35 bits/weight of entropy, so entropy coding
alone cannot reach 500 KB.

## INT4: implemented and measured

This repo forks `chotu-tts-core` and adds an INT4 matrix format:

- flag `FLAG_MATRIX_I4` (`1 << 4`), `u32` group size after the header flags;
- per-group symmetric INT4 with FP16 scales, packed two weights per byte;
- dequantized to f32 at load time (load stays ~1.3 ms), so the inference hot path is unchanged.

`scripts/requantize.py` converts an existing `.ctts` blob:

| variant | model blob | brotli | + Zig wasm brotli (14,072 B) |
| :--- | ---: | ---: | ---: |
| INT8 (current) | 931,304 B (909.5 KiB) | 842,886 B | 856,958 B |
| INT4 g32 | 560,880 B (547.7 KiB) | 482,580 B | 496,652 B |
| **INT4 g32 + f16 vectors** | **539,610 B (527.0 KiB)** | **461,920 B** | **475,992 B (464.8 KiB)** |
| INT4 g64 | 536,568 B (524.0 KiB) | 449,452 B | 463,524 B |
| INT4 g128 | 524,414 B (512.1 KiB) | 426,574 B | 440,646 B |

With the earlier 66,877 B Rust + wasm-bindgen build the wasm brotli was 26,417 B, so each
INT4 g32 + f16 total was 488,337 B (476.9 KiB); the Zig rewrite saves 12,345 B of transfer.

`FLAG_VEC_F16` stores all `vec_f32`/norm payloads as FP16: -21,270 B uncompressed and
-20,660 B brotli, with no measurable quality change (log-mel MAE 11.25 dB vs 11.42 dB).

### Quality vs the FP32 checkpoint

Same engine, same phoneme sequence/voice, PCM compared by STFT log-magnitude correlation,
spectral convergence (lower is better) and energy-envelope correlation
(`cargo run --release -p chotu-tts-core --example quality -- ...` then
`.venv/bin/python scripts/compare_pcm.py`):

| weights | log-mag corr | spectral conv. | env corr |
| :--- | ---: | ---: | ---: |
| INT8 (reference quality) | 0.9844 | 0.1232 | 0.9774 |
| INT4 g32 | 0.9317 | 0.3154 | 0.9187 |
| INT4 g64 | 0.8891 | 0.4037 | 0.7534 |
| INT4 g128 | 0.8693 | 0.4865 | 0.8632 |

Raw waveform correlation is useless here (even INT8 vs FP32 is ~0): the vocoder is
phase-sensitive, so only spectral metrics are meaningful. These are weight/output proxies on a
synthetic phoneme sequence, not listening tests.

Log-mel / MFCC distances against the FP32 reference on a 10 s Mandarin sentence
(`assets/ids_zh.txt`, 228 phonemes), with the shipped INT8 model as the quality anchor:

| weights | log-mel MAE | log-mel corr | vs INT8: log-mel MAE |
| :--- | ---: | ---: | ---: |
| INT8 (shipped) | 3.49 dB | 0.9716 | — |
| INT4 g32 | 11.42 dB | 0.7928 | 11.06 dB |
| INT4 g32 + f16 vectors | 11.25 dB | 0.7950 | 10.90 dB |
| INT4 g64 | 13.26 dB | 0.7295 | 13.42 dB |
| INT4 g128 | 13.27 dB | 0.7216 | 13.32 dB |

On a short repeated phrase the numbers looked milder (~2x the INT8 error); over a 10 s
sentence the error compounds and 4-bit is ~3-4x worse than INT8. `scripts/compare_pcm.py`
writes 24 kHz WAVs for every variant to `results/wav/` (gitignored) for listening.
Listening verdict: **g32 acceptable, g64/g128 rejected**.

## The 500 KB budget

Target: 500 KB.

| interpretation | best result | verdict |
| :--- | :--- | :--- |
| **compressed download** (weights brotli + Zig wasm brotli) | INT4 g32 + f16 vectors: 461,920 + 14,072 = **475,992 B (464.8 KiB)** | **yes**, with g32 quality |
| **uncompressed runtime artifact** | INT4 g32 + f16 vectors: 539,610 + 40,658 = 580,268 B | no |
| uncompressed at 500 KiB with the 40 KB Zig wasm | weights ≤ 471 KB | worse than g128 quality |
| best mixed-precision allocation at 500 KiB uncompressed | rel-RMS weight error 0.14–0.16 | worse than uniform 4-bit (0.10 at 596 KiB) |
| low-rank instead of quantization | SVD 95% energy, fp16: 1,494.8 KiB | far worse than 4-bit (427.4 KiB) |

Notes:

- 500 KB is met as transfer size (brotli), not as runtime memory/disk size: the i4 model is
  expanded to f32 at load and needs the same ~3.4 MB of working weights.
- The INT8 checkpoint is already close to FP32 (weight rel-RMS 0.0069), so the gap is entirely
  introduced by going below 8 bits.
- The 909 KB model is the entire problem. The Zig rewrite is now 40,658 B raw (14,072 B
  brotli); further wasm shrinking buys < 27 KB, not the ~450 KB needed.
- To get 500 KB uncompressed or near-i8 quality, the route is a smaller model:
  width/head pruning or distillation, then QAT. That is a training project, not a packaging one.

## Zig WASM engine

The demo engine is a full Zig port of `crates/chotu-tts-core`, built as a freestanding
`wasm32` module with SIMD128 and a raw ABI (no wasm-bindgen, no JS imports):

- `zig/src/simd.zig` — 4×4 register-tiled `f32x4` GEMM microkernel and compact transcendentals
- `zig/src/fft.zig` — 512-point RFFT / IRFFT
- `zig/src/weights.zig` — `.ctts` v1 loader (INT8 / INT4 group / f16) + DSP table synthesis
- `zig/src/engine.zig` — 4-loop streaming encoder/decoder, ConvNeXt vocoder, harmonic/noise synthesis
- `zig/src/main.zig` — raw exports: `chotu_alloc`, `chotu_engine_new`, `chotu_engine_reset`,
  `chotu_engine_step`, `chotu_pcm_ptr`, `chotu_engine_is_simd_enabled`
- `zig/chotu_tts_core.js` — 4,005 B hand-written glue exposing the same `initWasm` /
  `WasmChotuEngine` API used by `demo/worker.js`
- `zig/test_runner.zig` — native runner used to A/B the Zig and Rust engines

Build with `make wasm` (tested with Zig 0.17.1; the Rust + wasm-bindgen path is kept as
`make wasm-rust`). Output: **40,658 B raw / 14,072 B brotli**, vs 66,877 B / 26,417 B for the
Rust + wasm-bindgen demo build and 81,041 B pre-bindgen. Parity was checked step-by-step on the
10 s / 228-phoneme Mandarin sample (chunk 8, lookahead 8) and several other chunking modes:
**0 differing samples** vs the Rust wasm. The browser demo reaches `就绪 · 浏览器本地实时合成`
and synthesizes at ~37× realtime in headless Chrome.

## Browser demo (GitHub Pages)

`demo/` is a static page that runs the INT4 model entirely in the browser, with the same
bilingual G2P, 10 voices, streaming playback, waveform view and WAV export:

- local: `make serve` → <http://localhost:8787>
- build engine: `make wasm` (Zig; `make wasm-rust` for the legacy Rust build)
- deploy: `.github/workflows/pages.yml` (GitHub Pages, `demo/` as the artifact)
- live: <https://donge.github.io/chotu-tts-nano/> (301 → <http://donge.org/chotu-tts-nano/>,
  the Pages custom domain configured on the `donge` account)
- budget check: `make size` (weights + Zig wasm brotli, fails above 500,000 B)
- cache-busting: `?v=2` on the app / worker / glue / wasm URLs, so a browser with the old
  wasm-bindgen glue cached (GitHub Pages sends `Cache-Control: max-age=14400` for JS) cannot
  mix it with the new Zig wasm

## Repo layout

```text
crates/chotu-tts-core/   # Rust reference engine with INT4 group quantization + quality example
zig/                     # Zig WASM engine (raw ABI) + hand-written JS glue + native test runner
demo/                    # static browser demo (Zig wasm, INT4 weights, G2P, voices)
scripts/ctts.py          # .ctts v1 parser (i8/i4/fp32)
scripts/analyze.py       # size breakdown, lossless compression, quant error
scripts/allocate.py      # mixed-precision bit allocation under a byte budget
scripts/requantize.py    # INT8/FP32 -> INT4 group-quantized blob
scripts/compare_pcm.py   # spectral/perceptual comparison + WAV export
scripts/make_ids.py      # text -> phoneme IDs via the Mandarin G2P
scripts/size_report.py   # compressed transfer-budget check
assets/                  # vocab + one 224-d voice vector
results/                 # measured outputs (PCM dumps, WAVs and wasm artifacts are gitignored)
```

## Reproduction

```bash
# weights (public checkpoint)
mkdir -p models && curl -fsSL -o models/chotu_v0_3_stream_i8.ctts \
  https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_i8.ctts
# fp32 for the quality reference
curl -fsSL -o models/chotu_v0_3_stream_fp32.ctts \
  https://huggingface.co/mlpupil/chotu-v03-bilingual-ckpt/resolve/main/wasm/chotu_v0_3_stream_fp32.ctts

python3 -m venv .venv && .venv/bin/pip install numpy brotli zstandard
.venv/bin/python scripts/analyze.py
.venv/bin/python scripts/requantize.py --input models/chotu_v0_3_stream_i8.ctts \
    --output models/chotu_v0_3_stream_i4g32.ctts --group 32

cargo run --release -p chotu-tts-core --example quality -- \
    assets/voice_zf_wenjing.bin assets/ids_zh.txt models/chotu_v0_3_stream_fp32.ctts \
    models/chotu_v0_3_stream_i8.ctts models/chotu_v0_3_stream_i4g32.ctts
.venv/bin/python scripts/compare_pcm.py
```

`assets/ids_zh.txt` is generated with the Mandarin G2P:

```bash
.venv/bin/python scripts/make_ids.py "这是一个更长的试听测试。" assets/ids_zh.txt
```

## License

Derived from [`tyrchen/chotu-tts-rs`](https://github.com/tyrchen/chotu-tts-rs); see
[LICENSE](./LICENSE) and [NOTICE](./NOTICE).
