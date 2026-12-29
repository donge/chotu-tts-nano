//! Exact 512-point radix-2 Cooley-Tukey RFFT / IRFFT, ported from fft.rs.

const std = @import("std");
const simd = @import("simd.zig");
const pi: f32 = 3.1415927410125732;

pub const N_FFT: usize = 512;
pub const N_BINS: usize = N_FFT / 2 + 1;

pub const Fft512 = struct {
    bitrev: [N_FFT]u16,
    tw_re: [N_FFT / 2]f32,
    tw_im: [N_FFT / 2]f32,

    pub fn init() Fft512 {
        var self: Fft512 = undefined;
        for (0..N_FFT) |i| {
            var x = i;
            var r: usize = 0;
            for (0..9) |_| {
                r = (r << 1) | (x & 1);
                x >>= 1;
            }
            self.bitrev[i] = @intCast(r);
        }
        for (0..(N_FFT / 2)) |k| {
            const ang = -2.0 * pi * @as(f32, @floatFromInt(k)) / @as(f32, @floatFromInt(N_FFT));
            const sc = simd.sinCosFast(ang);
            self.tw_re[k] = sc.c;
            self.tw_im[k] = sc.s;
        }
        return self;
    }

    fn fftInplace(self: *const Fft512, re: *[N_FFT]f32, im: *[N_FFT]f32, inverse: bool) void {
        for (0..N_FFT) |i| {
            const j: usize = self.bitrev[i];
            if (i < j) {
                std.mem.swap(f32, &re[i], &re[j]);
                std.mem.swap(f32, &im[i], &im[j]);
            }
        }
        const im_sign: f32 = if (inverse) -1.0 else 1.0;
        var len: usize = 2;
        while (len <= N_FFT) : (len <<= 1) {
            const half = len >> 1;
            const step = N_FFT / len;
            var start: usize = 0;
            while (start < N_FFT) : (start += len) {
                var tw_idx: usize = 0;
                for (0..half) |j| {
                    const wr = self.tw_re[tw_idx];
                    const wi = self.tw_im[tw_idx] * im_sign;
                    const u_idx = start + j;
                    const v_idx = u_idx + half;
                    const vr = re[v_idx];
                    const vi = im[v_idx];
                    const tr = wr * vr - wi * vi;
                    const ti = wr * vi + wi * vr;
                    const ur = re[u_idx];
                    const ui = im[u_idx];
                    re[u_idx] = ur + tr;
                    im[u_idx] = ui + ti;
                    re[v_idx] = ur - tr;
                    im[v_idx] = ui - ti;
                    tw_idx += step;
                }
            }
        }
        if (inverse) {
            const inv_n = 1.0 / @as(f32, @floatFromInt(N_FFT));
            for (0..N_FFT) |i| {
                re[i] *= inv_n;
                im[i] *= inv_n;
            }
        }
    }

    pub fn rfft(self: *const Fft512, input: *const [N_FFT]f32, out_re: *[N_BINS]f32, out_im: *[N_BINS]f32) void {
        var re: [N_FFT]f32 = input.*;
        var im: [N_FFT]f32 = @splat(0.0);
        self.fftInplace(&re, &im, false);
        @memcpy(out_re, re[0..N_BINS]);
        @memcpy(out_im, im[0..N_BINS]);
    }

    pub fn irfft(self: *const Fft512, in_re: *const [N_BINS]f32, in_im: *const [N_BINS]f32, output: *[N_FFT]f32) void {
        var re: [N_FFT]f32 = @splat(0.0);
        var im: [N_FFT]f32 = @splat(0.0);
        @memcpy(re[0..N_BINS], in_re);
        @memcpy(im[0..N_BINS], in_im);
        for (1..(N_FFT / 2)) |k| {
            re[N_FFT - k] = in_re[k];
            im[N_FFT - k] = -in_im[k];
        }
        self.fftInplace(&re, &im, true);
        output.* = re;
    }
};
