# chotu-tts-nano

**Can Chotu-TTS v0.3 fit in 500 KB (model + wasm engine)?**

Short answer (measured, not guessed): **not at i8-level quality.** 500 KiB is reachable only
as *compressed download size* with 4-bit weights, and that already costs measurable quality.
Getting there uncompressed needs ~3.5 bits/weight, which is clearly worse. A near-i8-quality
500 KB build requires a smaller architecture (distillation/pruning + retraining), not just
better packing or a different engine language.

> 中文 TL;DR：500 KB **不计压缩、且要保持 i8 音质**：做不到。只有“按 brotli 传输体积”算，
> 4-bit（group 32）权重 + wasm 才勉强压到 500 KiB 以内，但频谱误差明显变大。
> 想真正到 500 KB 且音质可接受，需要更小的模型（蒸馏/剪枝+重训），换 Zig 只能省十几 KB。

## Baseline

| artifact | size |
| :--- | ---: |
| `chotu-tts-core` wasm (published, wasm-bindgen + wasm-opt) | 63.6 KB |
| wasm rebuilt here (Rust 1.101, wasm-opt 134, no wasm-bindgen CLI) | 79,688 B (77.8 KiB), SIMD128 81,041 B |
| wasm brotli | 26,417 B |
| `.ctts` INT8 weights | 931,304 B (909.5 KiB) |
| `.ctts` FP32 weights | 3,414,672 B (3.33 MiB) |
| INT8 weights brotli / xz / zstd | 842,886 / 854,640 / 867,452 B |

The published 63.6 KB wasm includes the wasm-bindgen post-pass, which is not installed here;
the rebuilt number is the pre-bindgen upper bound. Even at 63.6 KB the conclusion below is
unchanged (it moves the weight budget by < 20 KB).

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

| variant | model blob | brotli | + wasm brotli |
| :--- | ---: | ---: | ---: |
| INT8 (current) | 931,304 B (909.5 KiB) | 842,886 B | 869,303 B |
| INT4 g32 | 560,880 B (547.7 KiB) | 482,580 B | **508,997 B (497.1 KiB)** |
| INT4 g64 | 536,568 B (524.0 KiB) | 449,452 B | 475,869 B |
| INT4 g128 | 524,414 B (512.1 KiB) | 426,574 B | 452,991 B |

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
| INT4 g64 | 13.26 dB | 0.7295 | 13.42 dB |
| INT4 g128 | 13.27 dB | 0.7216 | 13.32 dB |

On a short repeated phrase the numbers looked milder (~2x the INT8 error); over a 10 s
sentence the error compounds and 4-bit is ~3-4x worse than INT8. `scripts/compare_pcm.py`
writes 24 kHz WAVs for every variant to `results/wav/` (gitignored) for listening.
Verdict: **drop it**.

## The 500 KB budget

Target: 500 KiB = 512,000 B.

| interpretation | best result | verdict |
| :--- | :--- | :--- |
| **compressed download** (weights brotli + wasm brotli) | INT4 g32: 508,997 B | fits 500 KiB, misses 500,000 B; quality already degraded |
| **uncompressed runtime artifact** | INT4 g32: 560,880 + 81,041 = 641,921 B | no |
| uncompressed at 500 KiB with an 81 KB wasm | weights ≤ 431 KB ≈ 3.4 bit/weight | worse than g128 quality |
| best mixed-precision allocation at 500 KiB uncompressed | rel-RMS weight error 0.14–0.16 | worse than uniform 4-bit (0.10 at 596 KiB) |
| low-rank instead of quantization | SVD 95% energy, fp16: 1,494.8 KiB | far worse than 4-bit (427.4 KiB) |

Notes:

- The INT8 checkpoint is already close to FP32 (weight rel-RMS 0.0069), so the gap is entirely
  introduced by going below 8 bits.
- The 909 KB model is the entire problem. A 40–50 KB wasm floor (Rust `no_std` + raw exports,
  or a Zig rewrite) buys ~20 KB, not the ~450 KB needed.
- The realistic route to 500 KB at good quality is a smaller model: width/head pruning or
  distillation, then QAT. That is a training project, not a packaging one.

## Repo layout

```text
crates/chotu-tts-core/   # forked engine with INT4 group quantization + quality example
scripts/ctts.py          # .ctts v1 parser (i8/i4/fp32)
scripts/analyze.py       # size breakdown, lossless compression, quant error
scripts/allocate.py      # mixed-precision bit allocation under a byte budget
scripts/requantize.py    # INT8/FP32 -> INT4 group-quantized blob
scripts/compare_pcm.py   # spectral comparison of dumped PCM
assets/                  # vocab + one 224-d voice vector
results/                 # measured outputs (PCM dumps and wasm artifacts are gitignored)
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
