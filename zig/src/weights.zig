//! Compact .ctts v1 binary weights loader + deterministic DSP table synthesis.
//! Ported from crates/chotu-tts-core/src/weights.rs.

const std = @import("std");
const simd = @import("simd.zig");
const fft_mod = @import("fft.zig");
const Fft512 = fft_mod.Fft512;
const N_FFT = fft_mod.N_FFT;
const N_BINS = fft_mod.N_BINS;

const pi: f32 = 3.1415927410125732;

pub const CTTS_MAGIC = [4]u8{ 'C', 'T', 'T', 'S' };
pub const CTTS_VERSION: u32 = 1;

pub const FLAG_MATRIX_I8: u32 = 1 << 0;
pub const FLAG_MATRIX_I4: u32 = 1 << 4;
pub const FLAG_VEC_F16: u32 = 1 << 5;
pub const FLAG_SMALL_F16: u32 = 1 << 1;
pub const FLAG_CREAK_32: u32 = 1 << 2;
pub const FLAG_NOISE_I8: u32 = 1 << 3;

pub const FS: f32 = 24000.0;
pub const HOP_80HZ: usize = 300;
pub const OLA_TAIL: usize = N_FFT - HOP_80HZ;
pub const VOCAB_SIZE: usize = 179;
pub const PAD_ID: usize = 178;
pub const VOICE_DIM: usize = 224;
pub const ENC_DIM: usize = 96;
pub const ENC_HEADS: usize = 4;
pub const ENC_HEAD_DIM: usize = ENC_DIM / ENC_HEADS;
pub const ENC_LOOPS: usize = 4;
pub const ENC_WINDOW: usize = 60;
pub const ENC_LOOKAHEAD: usize = 2;
pub const DEC_SPK_DIM: usize = 128;
pub const DEC_DIM: usize = 160;
pub const DEC_HEADS: usize = 4;
pub const DEC_HEAD_DIM: usize = DEC_DIM / DEC_HEADS;
pub const DEC_LOOPS: usize = 4;
pub const DEC_WINDOW: usize = 122;
pub const DEC_LOOKAHEAD: usize = 4;
pub const NUM_SINKS: usize = 2;
pub const N_POS_FEAT: usize = 6;
pub const N_MCEP: usize = 48;
pub const N_BAP: usize = 5;
pub const N_LATENT: usize = 32;
pub const VOC_IN_DIM: usize = 88;
pub const VOC_DIM: usize = 120;
pub const VOC_MID_DIM: usize = 240;
pub const VOC_HEAD_MID: usize = 48;
pub const FILM_HIDDEN: usize = 16;
pub const STEM_PAD_LEFT: usize = 3;
pub const BLK_DILATIONS: [4]usize = .{ 1, 2, 4, 8 };
pub const BLK_PADS: [4]usize = .{ 6, 12, 24, 48 };
pub const CONV_BUF_LEN: usize = 90;
pub const NOISE_FRAMES: usize = 64;

pub const WeightError = error{
    OffsetOverflow,
    UnexpectedEof,
    InvalidMagic,
    UnsupportedVersion,
    MatrixFlagsExclusive,
    InvalidGroupSize,
    TrailingBytes,
    OutOfMemory,
};

pub const NormWeights = struct {
    w: []f32,
    b: []f32,
};

pub const LoopedBlockWeights = struct {
    loop_emb: []f32,
    sink_k: []f32,
    sink_v: []f32,
    norm1: NormWeights,
    qkv_w: []f32,
    qkv_b: []f32,
    out_w: []f32,
    out_b: []f32,
    norm2: NormWeights,
    ffn_gu_w: []f32,
    ffn_gu_b: []f32,
    ffn_dn_w: []f32,
    ffn_dn_b: []f32,
};

pub const ConvNeXtBlockWeights = struct {
    dw_w: []f32,
    dw_b: []f32,
    norm: NormWeights,
    pw1_w: []f32,
    pw1_b: []f32,
    pw2_w: []f32,
    pw2_b: []f32,
};

pub const ChotuWeights = struct {
    lf0_mean: f32,
    lf0_std: f32,
    mcep_mean: [N_MCEP]f32,
    mcep_std: [N_MCEP]f32,

    emb: []f32,
    encoder: LoopedBlockWeights,
    dur0_w: []f32,
    dur0_b: []f32,
    dur1_w: []f32,
    dur1_b: f32,

    dec_in_w: []f32,
    dec_in_b: []f32,
    dec_spk_w: []f32,
    dec_spk_b: []f32,
    dec_film0_w: []f32,
    dec_film0_b: []f32,
    dec_film1_w: []f32,
    dec_film1_b: []f32,
    decoder: LoopedBlockWeights,
    out_head_w: []f32,
    out_head_b: []f32,

    stem_w: []f32,
    stem_b: []f32,
    stem_norm: NormWeights,
    blocks: [4]ConvNeXtBlockWeights,
    voc_film0_w: []f32,
    voc_film0_b: []f32,
    voc_film1_w: []f32,
    voc_film1_b: []f32,
    out_norm: NormWeights,
    tilt_w: []f32,
    tilt_b: f32,
    head0_w: []f32,
    head0_b: []f32,
    creak_w: []f32,
    creak_b: f32,
    head2_w: []f32,
    head2_b: []f32,
    min_phase_scale: f32,

    noise_re: []f32,
    noise_im: []f32,
    creak_frames: usize,
    creak_re: []f32,
    creak_im: []f32,

    w_sqrt: [N_FFT]f32,
    phi_fused: []f32,
    bap_mat: []f32,
    enc_inv_freq: [ENC_HEAD_DIM / 2]f32,
    dec_inv_freq: [DEC_HEAD_DIM / 2]f32,
    fft: Fft512,
};

const Reader = struct {
    buf: []const u8,
    pos: usize = 0,
    i4: bool = false,
    i4_group: usize = 0,
    vec_f16: bool = false,

    fn take(self: *Reader, n: usize) WeightError![]const u8 {
        const end = std.math.add(usize, self.pos, n) catch return error.OffsetOverflow;
        if (end > self.buf.len) return error.UnexpectedEof;
        const s = self.buf[self.pos..end];
        self.pos = end;
        return s;
    }

    fn u32le(self: *Reader) WeightError!u32 {
        const b = try self.take(4);
        return std.mem.readInt(u32, b[0..4], .little);
    }

    fn f32le(self: *Reader) WeightError!f32 {
        const b = try self.take(4);
        return @bitCast(std.mem.readInt(u32, b[0..4], .little));
    }

    fn vecF32(self: *Reader, allocator: std.mem.Allocator, n: usize) WeightError![]f32 {
        if (self.vec_f16) {
            const bytes = try self.take(n * 2);
            const out = try allocator.alloc(f32, n);
            for (0..n) |i| {
                out[i] = simd.f16ToF32(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little));
            }
            return out;
        }
        const bytes = try self.take(n * 4);
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            out[i] = @bitCast(std.mem.readInt(u32, bytes[i * 4 ..][0..4], .little));
        }
        return out;
    }

    fn vecSmall(self: *Reader, allocator: std.mem.Allocator, n: usize, small_f16: bool) WeightError![]f32 {
        if (!small_f16) return self.vecF32(allocator, n);
        const bytes = try self.take(n * 2);
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            out[i] = simd.f16ToF32(std.mem.readInt(u16, bytes[i * 2 ..][0..2], .little));
        }
        return out;
    }

    fn matrix(self: *Reader, allocator: std.mem.Allocator, rows: usize, cols: usize, i8_mode: bool) WeightError![]f32 {
        const n = rows * cols;
        if (self.i4) {
            const group = if (self.i4_group < 1) 1 else self.i4_group;
            const n_groups = (n + group - 1) / group;
            const scale_bytes = try self.take(n_groups * 2);
            const scales = try allocator.alloc(f32, n_groups);
            defer allocator.free(scales);
            for (0..n_groups) |i| {
                scales[i] = simd.f16ToF32(std.mem.readInt(u16, scale_bytes[i * 2 ..][0..2], .little));
            }
            const packed_bytes = try self.take((n + 1) / 2);
            const out = try allocator.alloc(f32, n);
            for (0..n) |i| {
                const byte = packed_bytes[i >> 1];
                const nib: u8 = if ((i & 1) == 0) byte & 0x0f else byte >> 4;
                out[i] = @as(f32, @floatFromInt(@as(i32, nib) - 8)) * scales[i / group];
            }
            return out;
        }
        if (!i8_mode) {
            return self.vecF32(allocator, rows * cols);
        }
        const scales = try self.vecF32(allocator, rows);
        defer allocator.free(scales);
        const raw = try self.take(rows * cols);
        const out = try allocator.alloc(f32, n);
        for (0..rows) |r| {
            const scale = scales[r];
            const row = raw[r * cols .. (r + 1) * cols];
            for (0..cols) |c| {
                out[r * cols + c] = @as(f32, @floatFromInt(@as(i8, @bitCast(row[c])))) * scale;
            }
        }
        return out;
    }

    fn noiseBank(self: *Reader, allocator: std.mem.Allocator, n: usize, i8_mode: bool) WeightError![]f32 {
        if (!i8_mode) return self.vecF32(allocator, n);
        const scale = try self.f32le();
        const raw = try self.take(n);
        const out = try allocator.alloc(f32, n);
        for (0..n) |i| {
            out[i] = @as(f32, @floatFromInt(@as(i8, @bitCast(raw[i])))) * scale;
        }
        return out;
    }

    fn norm(self: *Reader, allocator: std.mem.Allocator, dim: usize) WeightError!NormWeights {
        const w = try self.vecF32(allocator, dim);
        const b = try self.vecF32(allocator, dim);
        return .{ .w = w, .b = b };
    }

    fn loopedBlock(
        self: *Reader,
        allocator: std.mem.Allocator,
        dim: usize,
        heads: usize,
        loops: usize,
        mat_i8: bool,
        small_f16: bool,
    ) WeightError!LoopedBlockWeights {
        const head_dim = dim / heads;
        const sink_n = loops * heads * NUM_SINKS * head_dim;
        return .{
            .loop_emb = try self.vecSmall(allocator, loops * dim, small_f16),
            .sink_k = try self.vecSmall(allocator, sink_n, small_f16),
            .sink_v = try self.vecSmall(allocator, sink_n, small_f16),
            .norm1 = try self.norm(allocator, dim),
            .qkv_w = try self.matrix(allocator, 3 * dim, dim, mat_i8),
            .qkv_b = try self.vecF32(allocator, 3 * dim),
            .out_w = try self.matrix(allocator, dim, dim, mat_i8),
            .out_b = try self.vecF32(allocator, dim),
            .norm2 = try self.norm(allocator, dim),
            .ffn_gu_w = try self.matrix(allocator, 4 * dim, dim, mat_i8),
            .ffn_gu_b = try self.vecF32(allocator, 4 * dim),
            .ffn_dn_w = try self.matrix(allocator, dim, 2 * dim, mat_i8),
            .ffn_dn_b = try self.vecF32(allocator, dim),
        };
    }

    fn convnextBlock(self: *Reader, allocator: std.mem.Allocator, mat_i8: bool, small_f16: bool) WeightError!ConvNeXtBlockWeights {
        return .{
            .dw_w = try self.vecSmall(allocator, 7 * VOC_DIM, small_f16),
            .dw_b = try self.vecF32(allocator, VOC_DIM),
            .norm = try self.norm(allocator, VOC_DIM),
            .pw1_w = try self.matrix(allocator, VOC_MID_DIM, VOC_DIM, mat_i8),
            .pw1_b = try self.vecF32(allocator, VOC_MID_DIM),
            .pw2_w = try self.matrix(allocator, VOC_DIM, VOC_MID_DIM, mat_i8),
            .pw2_b = try self.vecF32(allocator, VOC_DIM),
        };
    }
};

pub fn fromBytes(allocator: std.mem.Allocator, bytes: []const u8) WeightError!ChotuWeights {
    var r = Reader{ .buf = bytes };

    const magic = try r.take(4);
    if (!std.mem.eql(u8, magic, &CTTS_MAGIC)) return error.InvalidMagic;
    const version = try r.u32le();
    if (version != CTTS_VERSION) return error.UnsupportedVersion;
    const flags = try r.u32le();
    const mat_i8 = (flags & FLAG_MATRIX_I8) != 0;
    const mat_i4 = (flags & FLAG_MATRIX_I4) != 0;
    if (mat_i8 and mat_i4) return error.MatrixFlagsExclusive;
    if (mat_i4) {
        const group: usize = try r.u32le();
        if (group == 0 or group > (1 << 20)) return error.InvalidGroupSize;
        r.i4 = true;
        r.i4_group = group;
    }
    const small_f16 = (flags & FLAG_SMALL_F16) != 0;
    r.vec_f16 = (flags & FLAG_VEC_F16) != 0;
    const creak_frames: usize = if ((flags & FLAG_CREAK_32) != 0) 32 else NOISE_FRAMES;
    const noise_i8 = (flags & FLAG_NOISE_I8) != 0;

    const lf0_mean = try r.f32le();
    const lf0_std = try r.f32le();
    const mcep_mean_v = try r.vecF32(allocator, N_MCEP);
    defer allocator.free(mcep_mean_v);
    const mcep_std_v = try r.vecF32(allocator, N_MCEP);
    defer allocator.free(mcep_std_v);
    var mcep_mean: [N_MCEP]f32 = undefined;
    var mcep_std: [N_MCEP]f32 = undefined;
    @memcpy(&mcep_mean, mcep_mean_v);
    @memcpy(&mcep_std, mcep_std_v);

    const emb = try r.matrix(allocator, VOCAB_SIZE, ENC_DIM, mat_i8);
    const encoder = try r.loopedBlock(allocator, ENC_DIM, ENC_HEADS, ENC_LOOPS, mat_i8, small_f16);
    const dur0_w = try r.vecSmall(allocator, 32 * ENC_DIM, small_f16);
    const dur0_b = try r.vecF32(allocator, 32);
    const dur1_w = try r.vecF32(allocator, 32);
    const dur1_b = try r.f32le();

    const dec_in_w = try r.matrix(allocator, DEC_DIM, ENC_DIM + N_POS_FEAT, mat_i8);
    const dec_in_b = try r.vecF32(allocator, DEC_DIM);
    const dec_spk_w = try r.matrix(allocator, DEC_DIM, DEC_SPK_DIM, mat_i8);
    const dec_spk_b = try r.vecF32(allocator, DEC_DIM);
    const dec_film0_w = try r.vecSmall(allocator, FILM_HIDDEN * DEC_SPK_DIM, small_f16);
    const dec_film0_b = try r.vecF32(allocator, FILM_HIDDEN);
    const dec_film1_w = try r.matrix(allocator, DEC_LOOPS * 2 * DEC_DIM, FILM_HIDDEN, mat_i8);
    const dec_film1_b = try r.vecF32(allocator, DEC_LOOPS * 2 * DEC_DIM);
    const decoder = try r.loopedBlock(allocator, DEC_DIM, DEC_HEADS, DEC_LOOPS, mat_i8, small_f16);
    const out_head_w = try r.matrix(allocator, VOC_IN_DIM, DEC_DIM, mat_i8);
    const out_head_b = try r.vecF32(allocator, VOC_IN_DIM);

    const stem_w = try r.matrix(allocator, VOC_DIM, VOC_IN_DIM * 5, mat_i8);
    const stem_b = try r.vecF32(allocator, VOC_DIM);
    const stem_norm = try r.norm(allocator, VOC_DIM);
    const b0 = try r.convnextBlock(allocator, mat_i8, small_f16);
    const b1 = try r.convnextBlock(allocator, mat_i8, small_f16);
    const b2 = try r.convnextBlock(allocator, mat_i8, small_f16);
    const b3 = try r.convnextBlock(allocator, mat_i8, small_f16);
    const voc_film0_w = try r.vecSmall(allocator, FILM_HIDDEN * DEC_SPK_DIM, small_f16);
    const voc_film0_b = try r.vecF32(allocator, FILM_HIDDEN);
    const voc_film1_w = try r.matrix(allocator, 4 * 2 * VOC_DIM, FILM_HIDDEN, mat_i8);
    const voc_film1_b = try r.vecF32(allocator, 4 * 2 * VOC_DIM);
    const out_norm = try r.norm(allocator, VOC_DIM);
    const tilt_w = try r.vecF32(allocator, VOC_DIM);
    const tilt_b = try r.f32le();
    const head0_w = try r.matrix(allocator, VOC_HEAD_MID, VOC_DIM, mat_i8);
    const head0_b = try r.vecF32(allocator, VOC_HEAD_MID);
    const creak_w = try r.vecF32(allocator, VOC_HEAD_MID);
    const creak_b = try r.f32le();
    const head2_w = try r.matrix(allocator, 3 * N_BINS, VOC_HEAD_MID, mat_i8);
    const head2_b = try r.vecF32(allocator, 3 * N_BINS);
    const min_phase_scale = try r.f32le();

    const noise_re = try r.noiseBank(allocator, NOISE_FRAMES * N_BINS, noise_i8);
    const noise_im = try r.noiseBank(allocator, NOISE_FRAMES * N_BINS, noise_i8);
    const creak_re = try r.noiseBank(allocator, creak_frames * N_BINS, noise_i8);
    const creak_im = try r.noiseBank(allocator, creak_frames * N_BINS, noise_i8);

    if (r.pos != bytes.len) return error.TrailingBytes;

    const fft = Fft512.init();
    const w_sqrt = makeWSqrt();
    const phi_fused = try makePhiFused(allocator, &fft);
    const bap_mat = try makeBapMatrix(allocator);
    const ln_10k = simd.lnFast(10000.0);
    var enc_inv_freq: [ENC_HEAD_DIM / 2]f32 = undefined;
    for (0..ENC_HEAD_DIM / 2) |i| {
        enc_inv_freq[i] = simd.expFast(-ln_10k * (@as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(ENC_HEAD_DIM))));
    }
    var dec_inv_freq: [DEC_HEAD_DIM / 2]f32 = undefined;
    for (0..DEC_HEAD_DIM / 2) |i| {
        dec_inv_freq[i] = simd.expFast(-ln_10k * (@as(f32, @floatFromInt(2 * i)) / @as(f32, @floatFromInt(DEC_HEAD_DIM))));
    }

    return .{
        .lf0_mean = lf0_mean,
        .lf0_std = lf0_std,
        .mcep_mean = mcep_mean,
        .mcep_std = mcep_std,
        .emb = emb,
        .encoder = encoder,
        .dur0_w = dur0_w,
        .dur0_b = dur0_b,
        .dur1_w = dur1_w,
        .dur1_b = dur1_b,
        .dec_in_w = dec_in_w,
        .dec_in_b = dec_in_b,
        .dec_spk_w = dec_spk_w,
        .dec_spk_b = dec_spk_b,
        .dec_film0_w = dec_film0_w,
        .dec_film0_b = dec_film0_b,
        .dec_film1_w = dec_film1_w,
        .dec_film1_b = dec_film1_b,
        .decoder = decoder,
        .out_head_w = out_head_w,
        .out_head_b = out_head_b,
        .stem_w = stem_w,
        .stem_b = stem_b,
        .stem_norm = stem_norm,
        .blocks = .{ b0, b1, b2, b3 },
        .voc_film0_w = voc_film0_w,
        .voc_film0_b = voc_film0_b,
        .voc_film1_w = voc_film1_w,
        .voc_film1_b = voc_film1_b,
        .out_norm = out_norm,
        .tilt_w = tilt_w,
        .tilt_b = tilt_b,
        .head0_w = head0_w,
        .head0_b = head0_b,
        .creak_w = creak_w,
        .creak_b = creak_b,
        .head2_w = head2_w,
        .head2_b = head2_b,
        .min_phase_scale = min_phase_scale,
        .noise_re = noise_re,
        .noise_im = noise_im,
        .creak_frames = creak_frames,
        .creak_re = creak_re,
        .creak_im = creak_im,
        .w_sqrt = w_sqrt,
        .phi_fused = phi_fused,
        .bap_mat = bap_mat,
        .enc_inv_freq = enc_inv_freq,
        .dec_inv_freq = dec_inv_freq,
        .fft = fft,
    };
}

fn makeWSqrt() [N_FFT]f32 {
    var w: [N_FFT]f32 = @splat(1.0);
    for (0..OLA_TAIL) |i| {
        const sc = simd.sinCosFast(pi * (@as(f32, @floatFromInt(i)) + 0.5) / @as(f32, @floatFromInt(OLA_TAIL)));
        const ramp = 0.5 * (1.0 - sc.c);
        w[i] = ramp;
        w[N_FFT - 1 - i] = ramp;
    }
    for (&w) |*v| v.* = @sqrt(v.*);
    return w;
}

fn hzToMel(hz: f32) f32 {
    return 2595.0 * simd.log10Fast(1.0 + hz / 700.0);
}

fn makePhiFused(allocator: std.mem.Allocator, fft: *const Fft512) WeightError![]f32 {
    const out = try allocator.alloc(f32, N_MCEP * 2 * N_BINS);
    const nyq = FS * 0.5;
    const mel_max = hzToMel(nyq);
    var u: [N_BINS]f32 = undefined;
    for (0..N_BINS) |k| {
        const hz = nyq * @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(N_BINS - 1));
        u[k] = hzToMel(hz) / mel_max;
    }

    var row_re: [N_BINS]f32 = undefined;
    const zero_im: [N_BINS]f32 = @splat(0.0);
    var ceps: [N_FFT]f32 = undefined;
    var spec_re: [N_BINS]f32 = undefined;
    var spec_im: [N_BINS]f32 = undefined;

    for (0..N_MCEP) |m| {
        for (0..N_BINS) |k| {
            const sc = simd.sinCosFast(pi * @as(f32, @floatFromInt(m)) * u[k]);
            row_re[k] = sc.c;
        }
        fft.irfft(&row_re, &zero_im, &ceps);
        for (1..(N_FFT / 2)) |i| ceps[i] *= 2.0;
        for ((N_FFT / 2 + 1)..N_FFT) |i| ceps[i] = 0.0;
        fft.rfft(&ceps, &spec_re, &spec_im);
        const dst = out[m * (2 * N_BINS) .. (m + 1) * (2 * N_BINS)];
        @memcpy(dst[0..N_BINS], &row_re);
        for (0..N_BINS) |k| dst[N_BINS + k] = -spec_im[k];
    }
    return out;
}

fn makeBapMatrix(allocator: std.mem.Allocator) WeightError![]f32 {
    const nyq: f64 = 24000.0 * 0.5;
    const edges = [6]f64{ 0.0, 1000.0, 2000.0, 4000.0, 8000.0, nyq };
    var centers: [N_BAP]f64 = undefined;
    for (0..N_BAP) |i| centers[i] = 0.5 * (edges[i] + edges[i + 1]);

    var mat: [N_BAP * N_BINS]f64 = @splat(0.0);
    var col_sum: [N_BINS]f64 = @splat(0.0);
    for (0..N_BAP) |i| {
        const left: f64 = if (i > 0) centers[i - 1] else -1.0;
        const mid = centers[i];
        const right: f64 = if (i + 1 < N_BAP) centers[i + 1] else 24000.0;
        for (0..N_BINS) |k| {
            const f = nyq * @as(f64, @floatFromInt(k)) / @as(f64, @floatFromInt(N_BINS - 1));
            const up: f64 = if (i == 0) 1.0 else clampF64((f - left) / @max(mid - left, 1e-8), 0.0, 1.0);
            const dn: f64 = if (i == N_BAP - 1) 1.0 else clampF64((right - f) / @max(right - mid, 1e-8), 0.0, 1.0);
            const v = @min(up, dn);
            mat[i * N_BINS + k] = v;
            col_sum[k] += v;
        }
    }
    const out = try allocator.alloc(f32, N_BAP * N_BINS);
    for (0..N_BAP) |i| {
        for (0..N_BINS) |k| {
            out[i * N_BINS + k] = @floatCast(mat[i * N_BINS + k] / @max(col_sum[k], 1e-8));
        }
    }
    return out;
}

inline fn clampF64(x: f64, lo: f64, hi: f64) f64 {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}
