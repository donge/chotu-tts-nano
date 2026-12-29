"""Minimal parser for the Chotu-TTS `.ctts` v1 weight container.

Mirrors `crates/chotu-tts-core/src/weights.rs::ChotuWeights::from_bytes` so we can
inspect / re-quantize a blob without a Rust toolchain.
"""

import struct
from dataclasses import dataclass, field

MAGIC = b"CTTS"
VERSION = 1

FLAG_MATRIX_I8 = 1 << 0
FLAG_SMALL_F16 = 1 << 1
FLAG_CREAK_32 = 1 << 2
FLAG_NOISE_I8 = 1 << 3
FLAG_MATRIX_I4 = 1 << 4
FLAG_VEC_F16 = 1 << 5

N_MCEP = 48
VOCAB = 179
ENC_DIM = 96
ENC_HEADS = 4
ENC_LOOPS = 4
DEC_DIM = 160
DEC_SPK = 128
DEC_HEADS = 4
DEC_LOOPS = 4
NUM_SINKS = 2
N_POS = 6
FILM_HIDDEN = 16
VOC_IN = 88
VOC_DIM = 120
VOC_MID = 240
VOC_HEAD_MID = 48
N_BINS = 257
NOISE_FRAMES = 64


@dataclass
class Entry:
    name: str
    kind: str  # i8_matrix | f32_matrix | f16_vec | f32_vec | f32_scalar | i8_noise | f32_noise | norm
    n: int = 0  # number of logical elements
    rows: int = 0
    cols: int = 0
    raw_off: int = 0
    raw_len: int = 0
    scale_off: int = -1
    scale_len: int = 0
    group: int = 0

    @property
    def payload_len(self) -> int:
        return self.raw_len + self.scale_len


@dataclass
class Ctts:
    data: bytes
    flags: int = 0
    entries: list = field(default_factory=list)


class Reader:
    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0
        self.i4 = False
        self.group = 0
        self.vec_f16 = False

    def take(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise ValueError(f"EOF at {self.pos}+{n} > {len(self.buf)}")
        b = self.buf[self.pos:self.pos + n]
        self.pos += n
        return b

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def f32(self) -> float:
        return struct.unpack("<f", self.take(4))[0]


def _vec(r: Reader, out: list, name: str, n: int, f16: bool):
    if f16 or r.vec_f16:
        off = r.pos
        raw = r.take(n * 2)
        out.append(Entry(name, "f16_vec", n=n, raw_off=off, raw_len=len(raw)))
    else:
        off = r.pos
        raw = r.take(n * 4)
        out.append(Entry(name, "f32_vec", n=n, raw_off=off, raw_len=len(raw)))


def _matrix(r: Reader, out: list, name: str, rows: int, cols: int, i8: bool):
    n = rows * cols
    if r.i4:
        group = r.group
        ng = (n + group - 1) // group
        soff = r.pos
        r.take(ng * 2)  # f16 scales
        roff = r.pos
        r.take((n + 1) // 2)  # packed nibbles
        out.append(Entry(name, "i4_matrix", n=n, rows=rows, cols=cols,
                         raw_off=roff, raw_len=(n + 1) // 2,
                         scale_off=soff, scale_len=ng * 2, group=group))
        return
    if not i8:
        off = r.pos
        raw = r.take(rows * cols * 4)
        out.append(Entry(name, "f32_matrix", n=rows * cols, rows=rows, cols=cols,
                         raw_off=off, raw_len=len(raw)))
        return
    soff = r.pos
    r.take(rows * 4)  # scales
    roff = r.pos
    r.take(rows * cols)
    out.append(Entry(name, "i8_matrix", n=rows * cols, rows=rows, cols=cols,
                     raw_off=roff, raw_len=rows * cols, scale_off=soff, scale_len=rows * 4))


def _noise(r: Reader, out: list, name: str, n: int, i8: bool):
    if not i8:
        off = r.pos
        raw = r.take(n * 4)
        out.append(Entry(name, "f32_noise", n=n, raw_off=off, raw_len=len(raw)))
        return
    soff = r.pos
    r.take(4)
    roff = r.pos
    r.take(n)
    out.append(Entry(name, "i8_noise", n=n, raw_off=roff, raw_len=n,
                     scale_off=soff, scale_len=4))


def _norm(r: Reader, out: list, name: str, dim: int):
    off = r.pos
    nbytes = dim * 4 if r.vec_f16 else dim * 8
    r.take(nbytes)
    out.append(Entry(name, "norm", n=2 * dim, raw_off=off, raw_len=nbytes))


def _looped(r: Reader, out: list, prefix: str, dim: int, heads: int, loops: int,
            i8: bool, f16: bool):
    hd = dim // heads
    sink_n = loops * heads * NUM_SINKS * hd
    _vec(r, out, f"{prefix}.loop_emb", loops * dim, f16)
    _vec(r, out, f"{prefix}.sink_k", sink_n, f16)
    _vec(r, out, f"{prefix}.sink_v", sink_n, f16)
    _norm(r, out, f"{prefix}.norm1", dim)
    _matrix(r, out, f"{prefix}.qkv_w", 3 * dim, dim, i8)
    _vec(r, out, f"{prefix}.qkv_b", 3 * dim, False)
    _matrix(r, out, f"{prefix}.out_w", dim, dim, i8)
    _vec(r, out, f"{prefix}.out_b", dim, False)
    _norm(r, out, f"{prefix}.norm2", dim)
    _matrix(r, out, f"{prefix}.ffn_gu_w", 4 * dim, dim, i8)
    _vec(r, out, f"{prefix}.ffn_gu_b", 4 * dim, False)
    _matrix(r, out, f"{prefix}.ffn_dn_w", dim, 2 * dim, i8)
    _vec(r, out, f"{prefix}.ffn_dn_b", dim, False)


def _convnext(r: Reader, out: list, prefix: str, i8: bool, f16: bool):
    _vec(r, out, f"{prefix}.dw_w", 7 * VOC_DIM, f16)
    _vec(r, out, f"{prefix}.dw_b", VOC_DIM, False)
    _norm(r, out, f"{prefix}.norm", VOC_DIM)
    _matrix(r, out, f"{prefix}.pw1_w", VOC_MID, VOC_DIM, i8)
    _vec(r, out, f"{prefix}.pw1_b", VOC_MID, False)
    _matrix(r, out, f"{prefix}.pw2_w", VOC_DIM, VOC_MID, i8)
    _vec(r, out, f"{prefix}.pw2_b", VOC_DIM, False)


def parse(buf: bytes) -> Ctts:
    r = Reader(buf)
    assert r.take(4) == MAGIC, "bad magic"
    assert r.u32() == VERSION, "bad version"
    flags = r.u32()
    mat_i8 = bool(flags & FLAG_MATRIX_I8)
    r.i4 = bool(flags & FLAG_MATRIX_I4)
    if r.i4:
        r.group = r.u32()
    small_f16 = bool(flags & FLAG_SMALL_F16)
    r.vec_f16 = bool(flags & FLAG_VEC_F16)
    creak_frames = 32 if flags & FLAG_CREAK_32 else NOISE_FRAMES
    noise_i8 = bool(flags & FLAG_NOISE_I8)

    out: list[Entry] = []
    r.f32(); r.f32()
    _vec(r, out, "mcep_mean", N_MCEP, False)
    _vec(r, out, "mcep_std", N_MCEP, False)

    _matrix(r, out, "emb", VOCAB, ENC_DIM, mat_i8)
    _looped(r, out, "enc", ENC_DIM, ENC_HEADS, ENC_LOOPS, mat_i8, small_f16)
    _vec(r, out, "dur0_w", 32 * ENC_DIM, small_f16)
    _vec(r, out, "dur0_b", 32, False)
    _vec(r, out, "dur1_w", 32, False)
    r.f32()

    _matrix(r, out, "dec_in_w", DEC_DIM, ENC_DIM + N_POS, mat_i8)
    _vec(r, out, "dec_in_b", DEC_DIM, False)
    _matrix(r, out, "dec_spk_w", DEC_DIM, DEC_SPK, mat_i8)
    _vec(r, out, "dec_spk_b", DEC_DIM, False)
    _vec(r, out, "dec_film0_w", FILM_HIDDEN * DEC_SPK, small_f16)
    _vec(r, out, "dec_film0_b", FILM_HIDDEN, False)
    _matrix(r, out, "dec_film1_w", DEC_LOOPS * 2 * DEC_DIM, FILM_HIDDEN, mat_i8)
    _vec(r, out, "dec_film1_b", DEC_LOOPS * 2 * DEC_DIM, False)
    _looped(r, out, "dec", DEC_DIM, DEC_HEADS, DEC_LOOPS, mat_i8, small_f16)
    _matrix(r, out, "out_head_w", VOC_IN, DEC_DIM, mat_i8)
    _vec(r, out, "out_head_b", VOC_IN, False)

    _matrix(r, out, "stem_w", VOC_DIM, VOC_IN * 5, mat_i8)
    _vec(r, out, "stem_b", VOC_DIM, False)
    _norm(r, out, "stem_norm", VOC_DIM)
    for b in range(4):
        _convnext(r, out, f"blk{b}", mat_i8, small_f16)
    _vec(r, out, "voc_film0_w", FILM_HIDDEN * DEC_SPK, small_f16)
    _vec(r, out, "voc_film0_b", FILM_HIDDEN, False)
    _matrix(r, out, "voc_film1_w", 4 * 2 * VOC_DIM, FILM_HIDDEN, mat_i8)
    _vec(r, out, "voc_film1_b", 4 * 2 * VOC_DIM, False)
    _norm(r, out, "out_norm", VOC_DIM)
    _vec(r, out, "tilt_w", VOC_DIM, False)
    r.f32()
    _matrix(r, out, "head0_w", VOC_HEAD_MID, VOC_DIM, mat_i8)
    _vec(r, out, "head0_b", VOC_HEAD_MID, False)
    _vec(r, out, "creak_w", VOC_HEAD_MID, False)
    r.f32()
    _matrix(r, out, "head2_w", 3 * N_BINS, VOC_HEAD_MID, mat_i8)
    _vec(r, out, "head2_b", 3 * N_BINS, False)
    r.f32()  # min_phase_scale

    _noise(r, out, "noise_re", NOISE_FRAMES * N_BINS, noise_i8)
    _noise(r, out, "noise_im", NOISE_FRAMES * N_BINS, noise_i8)
    _noise(r, out, "creak_re", creak_frames * N_BINS, noise_i8)
    _noise(r, out, "creak_im", creak_frames * N_BINS, noise_i8)

    assert r.pos == len(buf), f"trailing bytes: {r.pos} != {len(buf)}"
    return Ctts(buf, flags, out)


def dequant_matrix(c: Ctts, e: Entry) -> list[float]:
    """Return the matrix as f32 values (i8 dequantized, or raw f32)."""
    if e.kind == "f32_matrix":
        return list(struct.unpack(f"<{e.n}f", c.data[e.raw_off:e.raw_off + e.raw_len]))
    scales = struct.unpack(f"<{e.rows}f", c.data[e.scale_off:e.scale_off + e.scale_len])
    raw = c.data[e.raw_off:e.raw_off + e.raw_len]
    vals = [0.0] * e.n
    for r in range(e.rows):
        s = scales[r]
        base = r * e.cols
        for j in range(e.cols):
            b = raw[base + j]
            if b >= 128:
                b -= 256
            vals[base + j] = b * s
    return vals
