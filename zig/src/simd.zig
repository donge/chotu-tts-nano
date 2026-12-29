//! Zig port of the pure-Rust SIMD math kernels: 4x4 register-tiled f32x4 microkernel plus
//! compact transcendental functions matching crates/chotu-tts-core/src/simd.rs.

const std = @import("std");
const builtin = @import("builtin");

const Vec4 = @Vector(4, f32);

const FRAC_1_SQRT_2: f32 = 0.7071067811865476;
const FRAC_2_PI: f32 = 0.6366197723675814;
const LN_2: f32 = 0.6931471805599453;
const LOG2_E: f32 = 1.4426950408889634;
const LOG10_E: f32 = 0.4342944819032518;

pub const simd_enabled: bool =
    builtin.cpu.arch == .wasm32 and std.Target.wasm.featureSetHas(builtin.cpu.features, .simd128);

inline fn clampF32(x: f32, lo: f32, hi: f32) f32 {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

/// Round to nearest, ties to even (matches Rust f32::round_ties_even).
pub inline fn roundTiesEven(x: f32) f32 {
    const f = @floor(x);
    const d = x - f;
    if (d < 0.5) return f;
    if (d > 0.5) return f + 1.0;
    const half = @floor(f * 0.5);
    return if (f == half * 2.0) f else f + 1.0;
}

/// Compact exp(x) accurate to < 5e-7 without linking libm::expf.
pub inline fn expFast(x: f32) f32 {
    const xc = clampF32(x, -88.0, 88.0);
    const kf = roundTiesEven(xc * LOG2_E);
    const k: i32 = @intFromFloat(kf);
    const r = (xc - kf * 0.69311523) - kf * 3.1946183e-5;
    const poly = 1.0 +
        r * (1.0 +
        r * (0.5 +
        r * (0.16666667 +
        r * (0.041666668 + r * (0.008333334 + r * 0.0013888889)))));
    const bits: u32 = @as(u32, @bitCast(k + 127)) << 23;
    const pow2: f32 = @bitCast(bits);
    return poly * pow2;
}

/// Compact ln(x) for x > 0 accurate to < 2e-7 without linking libm::logf.
pub inline fn lnFast(x: f32) f32 {
    const bits: u32 = @bitCast(x);
    var e: i32 = @as(i32, @intCast((bits >> 23) & 0xff)) - 127;
    var m: f32 = @bitCast((bits & 0x007fffff) | 0x3f800000);
    if (m > @as(f32, @floatCast(std.math.sqrt2))) {
        m *= 0.5;
        e += 1;
    }
    const t = (m - 1.0) / (m + 1.0);
    const t2 = t * t;
    const poly = 2.0 * t *
        (1.0 + t2 * (0.33333334 + t2 * (0.2 + t2 * (0.14285715 + t2 * 0.11111111))));
    return @as(f32, @floatFromInt(e)) * LN_2 + poly;
}

/// Compact log10(x) for x > 0.
pub inline fn log10Fast(x: f32) f32 {
    return lnFast(x) * LOG10_E;
}

/// Compact tanh(x) accurate to < 5e-7.
pub inline fn tanhFast(x: f32) f32 {
    const xc = clampF32(x, -9.0, 9.0);
    const e2 = expFast(2.0 * xc);
    return (e2 - 1.0) / (e2 + 1.0);
}

/// Fast non-negative integer power via binary exponentiation.
pub inline fn powiFast(base_in: f32, exp_in: u32) f32 {
    var base = base_in;
    var exp = exp_in;
    var acc: f32 = 1.0;
    while (exp > 0) {
        if ((exp & 1) != 0) acc *= base;
        base *= base;
        exp >>= 1;
    }
    return acc;
}

/// Compact (sin(x), cos(x)) accurate to < 2e-7 via pi/2 quadrant reduction.
pub inline fn sinCosFast(x: f32) struct { s: f32, c: f32 } {
    const qf = roundTiesEven(x * FRAC_2_PI);
    const q: i32 = @intFromFloat(qf);
    const r = (x - qf * 1.5707964) + qf * 4.371139e-8;
    const r2 = r * r;
    const s = r * (1.0 + r2 * (-0.16666667 + r2 * (0.008333334 - r2 * 0.0001984127)));
    const c = 1.0 + r2 * (-0.5 + r2 * (0.041666668 + r2 * (-0.0013888889 + r2 * 2.4801587e-5)));
    const quad: u32 = @as(u32, @bitCast(q)) & 3;
    return switch (quad) {
        0 => .{ .s = s, .c = c },
        1 => .{ .s = c, .c = -s },
        2 => .{ .s = -s, .c = -c },
        else => .{ .s = -c, .c = s },
    };
}

inline fn hsum(v: Vec4) f32 {
    return v[0] + v[1] + v[2] + v[3];
}

/// 4-wide SIMD dot product of two f32 slices of equal length.
pub fn dotF32(a: []const f32, b: []const f32) f32 {
    const n = @min(a.len, b.len);
    var acc: Vec4 = @splat(0.0);
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        const va: Vec4 = a[i..][0..4].*;
        const vb: Vec4 = b[i..][0..4].*;
        acc += va * vb;
    }
    var sum: f32 = hsum(acc);
    while (i < n) : (i += 1) {
        sum += a[i] * b[i];
    }
    return sum;
}

/// 4-frame x 4-row register-tiled microkernel: 16 dot products simultaneously.
inline fn dot4x4(ws: *const [4][]const f32, xs: *const [4][]const f32) [4][4]f32 {
    const n = ws[0].len;
    const m = n / 4;
    var acc: [4][4]Vec4 = undefined;
    for (0..4) |r| {
        for (0..4) |f| acc[r][f] = @splat(0.0);
    }

    var bi: usize = 0;
    while (bi < m) : (bi += 1) {
        const off = bi * 4;
        const x0: Vec4 = xs[0][off..][0..4].*;
        const x1: Vec4 = xs[1][off..][0..4].*;
        const x2: Vec4 = xs[2][off..][0..4].*;
        const x3: Vec4 = xs[3][off..][0..4].*;

        const w0: Vec4 = ws[0][off..][0..4].*;
        acc[0][0] += w0 * x0;
        acc[0][1] += w0 * x1;
        acc[0][2] += w0 * x2;
        acc[0][3] += w0 * x3;

        const w1: Vec4 = ws[1][off..][0..4].*;
        acc[1][0] += w1 * x0;
        acc[1][1] += w1 * x1;
        acc[1][2] += w1 * x2;
        acc[1][3] += w1 * x3;

        const w2: Vec4 = ws[2][off..][0..4].*;
        acc[2][0] += w2 * x0;
        acc[2][1] += w2 * x1;
        acc[2][2] += w2 * x2;
        acc[2][3] += w2 * x3;

        const w3: Vec4 = ws[3][off..][0..4].*;
        acc[3][0] += w3 * x0;
        acc[3][1] += w3 * x1;
        acc[3][2] += w3 * x2;
        acc[3][3] += w3 * x3;
    }

    var out: [4][4]f32 = undefined;
    for (0..4) |r| {
        for (0..4) |f| out[r][f] = hsum(acc[r][f]);
    }

    const rem_start = m * 4;
    var i = rem_start;
    while (i < n) : (i += 1) {
        const x0 = xs[0][i];
        const x1 = xs[1][i];
        const x2 = xs[2][i];
        const x3 = xs[3][i];
        for (0..4) |r| {
            const rw = ws[r][i];
            out[r][0] += rw * x0;
            out[r][1] += rw * x1;
            out[r][2] += rw * x2;
            out[r][3] += rw * x3;
        }
    }
    return out;
}

/// 4-frame x 4-row batch GEMM: out[t, r] = dot(x[t], w[r]) + bias[r] (or += when accumulate).
pub fn linearBatch(
    x: []const f32,
    x_stride: usize,
    t_len: usize,
    in_dim: usize,
    w: []const f32,
    out_dim: usize,
    bias: []const f32,
    out: []f32,
    accumulate: bool,
) void {
    var t: usize = 0;
    while (t + 4 <= t_len) : (t += 4) {
        const xs = [4][]const f32{
            x[t * x_stride .. t * x_stride + in_dim],
            x[(t + 1) * x_stride .. (t + 1) * x_stride + in_dim],
            x[(t + 2) * x_stride .. (t + 2) * x_stride + in_dim],
            x[(t + 3) * x_stride .. (t + 3) * x_stride + in_dim],
        };
        const o0 = t * out_dim;
        const o1 = (t + 1) * out_dim;
        const o2 = (t + 2) * out_dim;
        const o3 = (t + 3) * out_dim;

        var r: usize = 0;
        while (r + 4 <= out_dim) : (r += 4) {
            const ws = [4][]const f32{
                w[r * in_dim .. (r + 1) * in_dim],
                w[(r + 1) * in_dim .. (r + 2) * in_dim],
                w[(r + 2) * in_dim .. (r + 3) * in_dim],
                w[(r + 3) * in_dim .. (r + 4) * in_dim],
            };
            const s = dot4x4(&ws, &xs);
            for (0..4) |dr| {
                const rr = r + dr;
                const b = bias[rr];
                if (accumulate) {
                    out[o0 + rr] += s[dr][0] + b;
                    out[o1 + rr] += s[dr][1] + b;
                    out[o2 + rr] += s[dr][2] + b;
                    out[o3 + rr] += s[dr][3] + b;
                } else {
                    out[o0 + rr] = s[dr][0] + b;
                    out[o1 + rr] = s[dr][1] + b;
                    out[o2 + rr] = s[dr][2] + b;
                    out[o3 + rr] = s[dr][3] + b;
                }
            }
        }
        while (r < out_dim) : (r += 1) {
            const wr = w[r * in_dim .. (r + 1) * in_dim];
            const b = bias[r];
            const v0 = dotF32(wr, xs[0]) + b;
            const v1 = dotF32(wr, xs[1]) + b;
            const v2 = dotF32(wr, xs[2]) + b;
            const v3 = dotF32(wr, xs[3]) + b;
            if (accumulate) {
                out[o0 + r] += v0;
                out[o1 + r] += v1;
                out[o2 + r] += v2;
                out[o3 + r] += v3;
            } else {
                out[o0 + r] = v0;
                out[o1 + r] = v1;
                out[o2 + r] = v2;
                out[o3 + r] = v3;
            }
        }
    }
    while (t < t_len) : (t += 1) {
        const xt = x[t * x_stride .. t * x_stride + in_dim];
        const ot = t * out_dim;
        var r: usize = 0;
        while (r < out_dim) : (r += 1) {
            const v = dotF32(w[r * in_dim .. (r + 1) * in_dim], xt) + bias[r];
            if (accumulate) {
                out[ot + r] += v;
            } else {
                out[ot + r] = v;
            }
        }
    }
}

/// Single-vector linear layer.
pub fn linearVec(x: []const f32, in_dim: usize, w: []const f32, out_dim: usize, bias: []const f32, out: []f32) void {
    var r: usize = 0;
    while (r < out_dim) : (r += 1) {
        out[r] = dotF32(w[r * in_dim .. (r + 1) * in_dim], x) + bias[r];
    }
}

/// Vector fused multiply-add: dst[i] += alpha * src[i].
pub fn axpyF32(dst: []f32, src: []const f32, alpha: f32) void {
    const n = @min(dst.len, src.len);
    const av: Vec4 = @splat(alpha);
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        var dv: Vec4 = dst[i..][0..4].*;
        const sv: Vec4 = src[i..][0..4].*;
        dv += av * sv;
        dst[i..][0..4].* = dv;
    }
    while (i < n) : (i += 1) {
        dst[i] += alpha * src[i];
    }
}

/// Elementwise multiply-add: dst[i] += a[i] * b[i].
pub fn fmaSlice(dst: []f32, a: []const f32, b: []const f32) void {
    const n = @min(@min(dst.len, a.len), b.len);
    var i: usize = 0;
    while (i + 4 <= n) : (i += 4) {
        var dv: Vec4 = dst[i..][0..4].*;
        const av: Vec4 = a[i..][0..4].*;
        const bv: Vec4 = b[i..][0..4].*;
        dv += av * bv;
        dst[i..][0..4].* = dv;
    }
    while (i < n) : (i += 1) {
        dst[i] += a[i] * b[i];
    }
}

/// In-place LayerNorm (mean + var, eps = 1e-5) matching torch.nn.LayerNorm / ChannelNorm1d.
pub fn layerNormInplace(x: []f32, w: []const f32, b: []const f32, eps: f32) void {
    const n = x.len;
    if (n == 0) return;
    const inv_n = 1.0 / @as(f32, @floatFromInt(n));
    var sum: f32 = 0.0;
    for (x) |v| sum += v;
    const mean = sum * inv_n;
    var var_sum: f32 = 0.0;
    for (x) |v| {
        const d = v - mean;
        var_sum += d * d;
    }
    const inv_std = 1.0 / @sqrt(var_sum * inv_n + eps);
    for (0..n) |i| {
        x[i] = (x[i] - mean) * inv_std * w[i] + b[i];
    }
}

/// Exact logistic sigmoid.
pub inline fn sigmoid(x: f32) f32 {
    return 1.0 / (1.0 + expFast(-x));
}

/// SiLU / Swish activation.
pub inline fn silu(x: f32) f32 {
    return x * sigmoid(x);
}

fn erfF32(x: f32) f32 {
    const sign: f32 = if (x < 0.0) -1.0 else 1.0;
    const ax = @abs(x);
    const t = 1.0 / (1.0 + 0.3275911 * ax);
    const y = 1.0 -
        (((((1.0614054 * t - 1.4531521) * t) + 1.4214137) * t - 0.28449672) * t + 0.2548296) *
        t * expFast(-ax * ax);
    return sign * y;
}

/// Exact erf-based GELU.
pub inline fn geluExact(x: f32) f32 {
    const z = x * FRAC_1_SQRT_2;
    return 0.5 * x * (1.0 + erfF32(z));
}

/// IEEE 754 binary16 (u16) to f32 decoder.
pub inline fn f16ToF32(bits: u16) f32 {
    const sign: u32 = @as(u32, bits >> 15) << 31;
    const exp: u32 = (bits >> 10) & 0x1f;
    const mant: u32 = bits & 0x03ff;
    const f_bits: u32 = if (exp == 0) blk: {
        if (mant == 0) break :blk sign;
        var m: u32 = mant;
        var e: i32 = -14;
        while ((m & 0x0400) == 0) {
            m <<= 1;
            e -= 1;
        }
        m &= 0x03ff;
        break :blk sign | (@as(u32, @intCast(e + 127)) << 23) | (m << 13);
    } else if (exp == 31) sign | 0x7f800000 | (mant << 13) else sign | ((exp + 112) << 23) | (mant << 13);
    return @bitCast(f_bits);
}
