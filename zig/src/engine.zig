//! Stateful streaming Chotu-TTS v0.3 inference engine, ported from
//! crates/chotu-tts-core/src/engine.rs.

const std = @import("std");
const simd = @import("simd.zig");
const weights = @import("weights.zig");
const fft_mod = @import("fft.zig");

const N_FFT = fft_mod.N_FFT;
const N_BINS = fft_mod.N_BINS;

const TAU: f32 = 6.2831854820251465;
const LN_EPS: f32 = 1e-5;
const SILENCE_GATE_THRESH: f32 = -9.0;
const SILENCE_GATE_SLOPE: f32 = 1.5;

const ENC_LOOPS = weights.ENC_LOOPS;
const ENC_HEADS = weights.ENC_HEADS;
const ENC_WINDOW = weights.ENC_WINDOW;
const ENC_HEAD_DIM = weights.ENC_HEAD_DIM;
const ENC_DIM = weights.ENC_DIM;
const ENC_LOOKAHEAD = weights.ENC_LOOKAHEAD;
const DEC_LOOPS = weights.DEC_LOOPS;
const DEC_HEADS = weights.DEC_HEADS;
const DEC_WINDOW = weights.DEC_WINDOW;
const DEC_HEAD_DIM = weights.DEC_HEAD_DIM;
const DEC_DIM = weights.DEC_DIM;
const DEC_LOOKAHEAD = weights.DEC_LOOKAHEAD;
const DEC_SPK_DIM = weights.DEC_SPK_DIM;
const NUM_SINKS = weights.NUM_SINKS;
const N_POS_FEAT = weights.N_POS_FEAT;
const N_MCEP = weights.N_MCEP;
const N_BAP = weights.N_BAP;
const N_LATENT = weights.N_LATENT;
const VOC_IN_DIM = weights.VOC_IN_DIM;
const VOC_DIM = weights.VOC_DIM;
const VOC_MID_DIM = weights.VOC_MID_DIM;
const VOC_HEAD_MID = weights.VOC_HEAD_MID;
const FILM_HIDDEN = weights.FILM_HIDDEN;
const STEM_PAD_LEFT = weights.STEM_PAD_LEFT;
const BLK_DILATIONS = weights.BLK_DILATIONS;
const BLK_PADS = weights.BLK_PADS;
const CONV_BUF_LEN = weights.CONV_BUF_LEN;
const NOISE_FRAMES = weights.NOISE_FRAMES;
const FS = weights.FS;
const HOP_80HZ = weights.HOP_80HZ;
const OLA_TAIL = weights.OLA_TAIL;
const PAD_ID = weights.PAD_ID;
const VOICE_DIM = weights.VOICE_DIM;
const VOCAB_SIZE = weights.VOCAB_SIZE;

inline fn clampF32(x: f32, lo: f32, hi: f32) f32 {
    if (x < lo) return lo;
    if (x > hi) return hi;
    return x;
}

fn allocZeroF32(allocator: std.mem.Allocator, n: usize) ![]f32 {
    const s = try allocator.alloc(f32, n);
    @memset(s, 0.0);
    return s;
}

pub const StreamState = struct {
    enc_kv: []f32,
    dec_kv: []f32,
    enc_pos: i64 = 0,
    dec_pos: i64 = 0,
    stem_buf: [STEM_PAD_LEFT * VOC_IN_DIM]f32,
    conv_buf: []f32,
    phase_state: f32 = 0.0,
    ola_tail: [OLA_TAIL]f32,
    noise_pos: u64 = 0,

    pub fn init(allocator: std.mem.Allocator) !StreamState {
        const enc_kv = try allocZeroF32(allocator, ENC_LOOPS * 2 * ENC_HEADS * ENC_WINDOW * ENC_HEAD_DIM);
        const dec_kv = try allocZeroF32(allocator, DEC_LOOPS * 2 * DEC_HEADS * DEC_WINDOW * DEC_HEAD_DIM);
        const conv_buf = try allocZeroF32(allocator, CONV_BUF_LEN * VOC_DIM);
        return .{
            .enc_kv = enc_kv,
            .dec_kv = dec_kv,
            .stem_buf = @splat(0.0),
            .conv_buf = conv_buf,
            .ola_tail = @splat(0.0),
        };
    }

    pub fn reset(self: *StreamState) void {
        @memset(self.enc_kv, 0.0);
        @memset(self.dec_kv, 0.0);
        self.enc_pos = 0;
        self.dec_pos = 0;
        @memset(&self.stem_buf, 0.0);
        @memset(self.conv_buf, 0.0);
        self.phase_state = 0.0;
        @memset(&self.ola_tail, 0.0);
        self.noise_pos = 0;
    }
};

pub const Engine = struct {
    allocator: std.mem.Allocator,
    w: weights.ChotuWeights,
    st: StreamState,

    pub fn init(allocator: std.mem.Allocator, bytes: []const u8) !Engine {
        const w = try weights.fromBytes(allocator, bytes);
        const st = try StreamState.init(allocator);
        return .{ .allocator = allocator, .w = w, .st = st };
    }

    pub fn reset(self: *Engine) void {
        self.st.reset();
    }

    pub fn step(
        self: *Engine,
        phoneme_chunk: []const u32,
        voice_vec: []const f32,
        commit_len: usize,
        out: *std.ArrayList(f32),
    ) !void {
        const allocator = self.allocator;
        if (phoneme_chunk.len == 0) return error.EmptyPhonemeChunk;
        if (commit_len == 0 or commit_len > phoneme_chunk.len) return error.CommitLenOutOfBounds;
        if (voice_vec.len != VOICE_DIM) return error.InvalidVoiceLength;

        const enc_spk = voice_vec[0..ENC_DIM];
        const dec_spk = voice_vec[ENC_DIM..];
        const chunk_len = phoneme_chunk.len;

        // 1. Phoneme embedding + encoder speaker vector -> 4-loop streaming encoder.
        const x_enc = try allocator.alloc(f32, chunk_len * ENC_DIM);
        defer allocator.free(x_enc);
        for (0..chunk_len) |ti| {
            const tok: usize = phoneme_chunk[ti];
            const id = @min(tok, PAD_ID);
            const src = self.w.emb[id * ENC_DIM .. (id + 1) * ENC_DIM];
            const dst = x_enc[ti * ENC_DIM .. (ti + 1) * ENC_DIM];
            for (0..ENC_DIM) |c| dst[c] = src[c] + enc_spk[c];
        }

        try runLoopedBlockStep(
            allocator,
            &self.w.encoder,
            &self.w.enc_inv_freq,
            ENC_DIM,
            ENC_HEADS,
            ENC_LOOPS,
            ENC_WINDOW,
            ENC_LOOKAHEAD,
            x_enc,
            chunk_len,
            self.st.enc_kv,
            &self.st.enc_pos,
            commit_len,
            null,
        );

        // 2. Duration head -> integer 80 Hz frame counts.
        const durs = try allocator.alloc(usize, chunk_len);
        defer allocator.free(durs);
        var t_all: usize = 0;
        var t_commit: usize = 0;
        var dur_hid: [32]f32 = undefined;
        for (0..chunk_len) |ti| {
            const h = x_enc[ti * ENC_DIM .. (ti + 1) * ENC_DIM];
            simd.linearVec(h, ENC_DIM, self.w.dur0_w, 32, self.w.dur0_b, &dur_hid);
            for (&dur_hid) |*v| v.* = simd.silu(v.*);
            const log_dur = simd.dotF32(self.w.dur1_w, &dur_hid) + self.w.dur1_b;
            const d_f: f32 = @max(simd.roundTiesEven(simd.expFast(clampF32(log_dur, 0.0, 4.5))), 1.0);
            const d: usize = @intFromFloat(d_f);
            durs[ti] = d;
            t_all += d;
            if (ti < commit_len) t_commit += d;
        }

        // 3. Decoder speaker bias & per-loop FiLM [DEC_LOOPS, 2, DEC_DIM].
        var dec_spk_bias: [DEC_DIM]f32 = undefined;
        simd.linearVec(dec_spk, DEC_SPK_DIM, self.w.dec_spk_w, DEC_DIM, self.w.dec_spk_b, &dec_spk_bias);
        var film_hid: [FILM_HIDDEN]f32 = undefined;
        simd.linearVec(dec_spk, DEC_SPK_DIM, self.w.dec_film0_w, FILM_HIDDEN, self.w.dec_film0_b, &film_hid);
        for (&film_hid) |*v| v.* = simd.silu(v.*);
        const dec_film = try allocator.alloc(f32, DEC_LOOPS * 2 * DEC_DIM);
        defer allocator.free(dec_film);
        simd.linearVec(&film_hid, FILM_HIDDEN, self.w.dec_film1_w, DEC_LOOPS * 2 * DEC_DIM, self.w.dec_film1_b, dec_film);

        // Expand encoder states + 6 positional features -> batch dec_in.
        const dec_in_dim = ENC_DIM + N_POS_FEAT;
        const dec_in_all = try allocator.alloc(f32, t_all * dec_in_dim);
        defer allocator.free(dec_in_all);
        var f_idx: usize = 0;
        for (0..chunk_len) |pi_| {
            const d = durs[pi_];
            const enc_row = x_enc[pi_ * ENC_DIM .. (pi_ + 1) * ENC_DIM];
            const dur_f: f32 = @floatFromInt(d);
            const log_d = simd.lnFast(dur_f);
            const inv_dm1: f32 = if (d > 1) 1.0 / (dur_f - 1.0) else 0.0;
            for (0..d) |j| {
                const jf: f32 = @floatFromInt(j);
                const frac: f32 = if (d > 1) jf * inv_dm1 else 0.5;
                const pos_start = @min(jf, 10.0) * 0.1;
                const pos_end = @min(dur_f - 1.0 - jf, 10.0) * 0.1;
                const t_abs = @as(f32, @floatFromInt(f_idx)) + @as(f32, @floatFromInt(self.st.dec_pos));
                const stream_pos = simd.tanhFast(t_abs / 300.0);

                const dst = dec_in_all[f_idx * dec_in_dim .. (f_idx + 1) * dec_in_dim];
                @memcpy(dst[0..ENC_DIM], enc_row);
                dst[ENC_DIM] = frac;
                dst[ENC_DIM + 1] = frac * frac;
                dst[ENC_DIM + 2] = pos_start;
                dst[ENC_DIM + 3] = pos_end;
                dst[ENC_DIM + 4] = log_d;
                dst[ENC_DIM + 5] = stream_pos;
                f_idx += 1;
            }
        }
        var dec_in_bias: [DEC_DIM]f32 = undefined;
        for (0..DEC_DIM) |c| dec_in_bias[c] = self.w.dec_in_b[c] + dec_spk_bias[c];
        const h_dec = try allocZeroF32(allocator, t_all * DEC_DIM);
        defer allocator.free(h_dec);
        simd.linearBatch(dec_in_all, dec_in_dim, t_all, dec_in_dim, self.w.dec_in_w, DEC_DIM, &dec_in_bias, h_dec, false);

        // 4. 4-loop streaming frame decoder.
        try runLoopedBlockStep(
            allocator,
            &self.w.decoder,
            &self.w.dec_inv_freq,
            DEC_DIM,
            DEC_HEADS,
            DEC_LOOPS,
            DEC_WINDOW,
            DEC_LOOKAHEAD,
            h_dec,
            t_all,
            self.st.dec_kv,
            &self.st.dec_pos,
            t_commit,
            dec_film,
        );

        // 5. Batch out_head for need_frames = min(t_commit + 1, t_all).
        const need_frames = @min(t_commit + 1, t_all);
        const raw_all = try allocZeroF32(allocator, need_frames * VOC_IN_DIM);
        defer allocator.free(raw_all);
        simd.linearBatch(h_dec, DEC_DIM, need_frames, DEC_DIM, self.w.out_head_w, VOC_IN_DIM, self.w.out_head_b, raw_all, false);

        const lf0 = try allocator.alloc(f32, t_commit);
        defer allocator.free(lf0);
        const voi = try allocator.alloc(f32, t_commit);
        defer allocator.free(voi);
        const mcep = try allocator.alloc(f32, t_commit * N_MCEP);
        defer allocator.free(mcep);
        const bap = try allocator.alloc(f32, t_commit * N_BAP);
        defer allocator.free(bap);

        const s_cat = try allocZeroF32(allocator, (STEM_PAD_LEFT + t_commit + 1) * VOC_IN_DIM);
        defer allocator.free(s_cat);
        @memcpy(s_cat[0 .. STEM_PAD_LEFT * VOC_IN_DIM], &self.st.stem_buf);

        for (0..need_frames) |t| {
            const raw_out = raw_all[t * VOC_IN_DIM .. (t + 1) * VOC_IN_DIM];
            const lf0_v = clampF32(raw_out[0] * self.w.lf0_std + self.w.lf0_mean, 3.85, 6.2);
            const voi_v = clampF32(simd.sigmoid(raw_out[1]), 0.0, 1.0);
            const dst_feat = s_cat[(STEM_PAD_LEFT + t) * VOC_IN_DIM .. (STEM_PAD_LEFT + t + 1) * VOC_IN_DIM];
            dst_feat[0] = (lf0_v - 5.2) * 2.5;
            dst_feat[1] = voi_v;

            for (0..N_MCEP) |m| {
                const mv = raw_out[2 + m] * self.w.mcep_std[m] + self.w.mcep_mean[m];
                dst_feat[2 + m] = mv * 0.25;
                if (t < t_commit) mcep[t * N_MCEP + m] = mv;
            }
            for (0..N_BAP) |b| {
                const bv = 0.03 + 0.97 * simd.sigmoid(raw_out[2 + N_MCEP + b]);
                dst_feat[2 + N_MCEP + b] = bv;
                if (t < t_commit) bap[t * N_BAP + b] = bv;
            }
            const lat_off = 2 + N_MCEP + N_BAP;
            @memcpy(dst_feat[lat_off .. lat_off + N_LATENT], raw_out[lat_off .. lat_off + N_LATENT]);
            dst_feat[VOC_IN_DIM - 1] = raw_out[VOC_IN_DIM - 1];

            if (t < t_commit) {
                lf0[t] = lf0_v;
                voi[t] = voi_v;
            }
        }

        const new_stem_start = t_commit * VOC_IN_DIM;
        @memcpy(&self.st.stem_buf, s_cat[new_stem_start .. new_stem_start + STEM_PAD_LEFT * VOC_IN_DIM]);

        const audio = try self.runVocoderStream(allocator, t_commit, s_cat, lf0, voi, mcep, bap, dec_spk);
        defer allocator.free(audio);
        try out.appendSlice(allocator, audio);
    }

    fn runVocoderStream(
        self: *Engine,
        allocator: std.mem.Allocator,
        t_syn: usize,
        s_cat: []const f32,
        lf0: []const f32,
        voi: []const f32,
        mcep: []const f32,
        bap: []const f32,
        dec_spk: []const f32,
    ) ![]f32 {
        // 1. Batch zero-copy unfolded Stem Conv1d(88->120, k=5) + ChannelNorm1d.
        const h = try allocZeroF32(allocator, t_syn * VOC_DIM);
        defer allocator.free(h);
        simd.linearBatch(s_cat, VOC_IN_DIM, t_syn, 5 * VOC_IN_DIM, self.w.stem_w, VOC_DIM, self.w.stem_b, h, false);
        for (0..t_syn) |t| {
            simd.layerNormInplace(h[t * VOC_DIM .. (t + 1) * VOC_DIM], self.w.stem_norm.w, self.w.stem_norm.b, LN_EPS);
        }

        // 2. Vocoder FiLM [4, 2, VOC_DIM].
        var vfilm_hid: [FILM_HIDDEN]f32 = undefined;
        simd.linearVec(dec_spk, DEC_SPK_DIM, self.w.voc_film0_w, FILM_HIDDEN, self.w.voc_film0_b, &vfilm_hid);
        for (&vfilm_hid) |*v| v.* = simd.silu(v.*);
        const voc_film = try allocator.alloc(f32, 4 * 2 * VOC_DIM);
        defer allocator.free(voc_film);
        simd.linearVec(&vfilm_hid, FILM_HIDDEN, self.w.voc_film1_w, 4 * 2 * VOC_DIM, self.w.voc_film1_b, voc_film);

        // 3. 4 CausalConvNeXt1dBlockFiLM blocks with batch pw1 and pw2.
        const x_cat = try allocator.alloc(f32, (48 + t_syn) * VOC_DIM);
        defer allocator.free(x_cat);
        const dw_all = try allocZeroF32(allocator, t_syn * VOC_DIM);
        defer allocator.free(dw_all);
        const mid_all = try allocZeroF32(allocator, t_syn * VOC_MID_DIM);
        defer allocator.free(mid_all);
        var buf_off: usize = 0;

        for (0..4) |bi| {
            const blk = &self.w.blocks[bi];
            const dil = BLK_DILATIONS[bi];
            const pad_l = BLK_PADS[bi];
            const sc = voc_film[(bi * 2) * VOC_DIM .. (bi * 2 + 1) * VOC_DIM];
            const sh = voc_film[(bi * 2 + 1) * VOC_DIM .. (bi * 2 + 2) * VOC_DIM];

            @memcpy(x_cat[0 .. pad_l * VOC_DIM], self.st.conv_buf[buf_off * VOC_DIM .. (buf_off + pad_l) * VOC_DIM]);
            @memcpy(x_cat[pad_l * VOC_DIM .. (pad_l + t_syn) * VOC_DIM], h);

            const new_buf_start = t_syn * VOC_DIM;
            @memcpy(self.st.conv_buf[buf_off * VOC_DIM .. (buf_off + pad_l) * VOC_DIM], x_cat[new_buf_start .. new_buf_start + pad_l * VOC_DIM]);
            buf_off += pad_l;

            for (0..t_syn) |t| {
                const dst = dw_all[t * VOC_DIM .. (t + 1) * VOC_DIM];
                @memcpy(dst, blk.dw_b);
                for (0..7) |k| {
                    const src = x_cat[(t + k * dil) * VOC_DIM .. (t + k * dil + 1) * VOC_DIM];
                    const kw = blk.dw_w[k * VOC_DIM .. (k + 1) * VOC_DIM];
                    simd.fmaSlice(dst, src, kw);
                }
                simd.layerNormInplace(dst, blk.norm.w, blk.norm.b, LN_EPS);
                for (0..VOC_DIM) |c| dst[c] = dst[c] * (1.0 + sc[c]) + sh[c];
            }

            simd.linearBatch(dw_all, VOC_DIM, t_syn, VOC_DIM, blk.pw1_w, VOC_MID_DIM, blk.pw1_b, mid_all, false);
            for (mid_all) |*v| v.* = simd.silu(v.*);
            simd.linearBatch(mid_all, VOC_MID_DIM, t_syn, VOC_MID_DIM, blk.pw2_w, VOC_DIM, blk.pw2_b, h, true);
        }

        // 4. Out norm + batch head0 + GELU + batch head2.
        for (0..t_syn) |t| {
            simd.layerNormInplace(h[t * VOC_DIM .. (t + 1) * VOC_DIM], self.w.out_norm.w, self.w.out_norm.b, LN_EPS);
        }
        const h48_all = try allocZeroF32(allocator, t_syn * VOC_HEAD_MID);
        defer allocator.free(h48_all);
        simd.linearBatch(h, VOC_DIM, t_syn, VOC_DIM, self.w.head0_w, VOC_HEAD_MID, self.w.head0_b, h48_all, false);
        for (h48_all) |*v| v.* = simd.geluExact(v.*);
        const head2_all = try allocZeroF32(allocator, t_syn * 3 * N_BINS);
        defer allocator.free(head2_all);
        simd.linearBatch(h48_all, VOC_HEAD_MID, t_syn, VOC_HEAD_MID, self.w.head2_w, 3 * N_BINS, self.w.head2_b, head2_all, false);

        // 5. DSP harmonic + noise synthesis + 512-pt RFFT/IRFFT + continuous overlap-add.
        const audio = try allocator.alloc(f32, t_syn * HOP_80HZ);
        var h_frame: [N_FFT]f32 = undefined;
        var xh_re: [N_BINS]f32 = undefined;
        var xh_im: [N_BINS]f32 = undefined;
        var mcep_proj: [2 * N_BINS]f32 = undefined;
        var aper: [N_BINS]f32 = undefined;
        var y_re: [N_BINS]f32 = undefined;
        var y_im: [N_BINS]f32 = undefined;
        var y_frame: [N_FFT]f32 = undefined;

        var phase = self.st.phase_state;
        var prev_tail = self.st.ola_tail;

        for (0..t_syn) |t| {
            const h_t = h[t * VOC_DIM .. (t + 1) * VOC_DIM];
            const h48 = h48_all[t * VOC_HEAD_MID .. (t + 1) * VOC_HEAD_MID];
            const head2_out = head2_all[t * 3 * N_BINS .. (t + 1) * 3 * N_BINS];
            const raw_r = simd.dotF32(self.w.tilt_w, h_t) + self.w.tilt_b;
            const creak_logit = simd.dotF32(self.w.creak_w, h48) + self.w.creak_b;

            const f0_s = simd.expFast(clampF32(lf0[t], 3.85, 6.2));
            const v_c = clampF32(voi[t], 0.0, 1.0);
            const p_start = phase - TAU * @floor(phase / TAU);
            const dphi_raw = (TAU / FS) * f0_s * @as(f32, @floatFromInt(HOP_80HZ));
            const dphi = dphi_raw - TAU * @floor(dphi_raw / TAU);
            phase = p_start + dphi;

            const omega = (TAU / FS) * f0_s;
            const k_nyq = @max(@floor((0.45 * FS) / f0_s), 1.0);
            const kp1 = k_nyq + 1.0;
            const r = 0.55 + 0.435 * simd.sigmoid(raw_r + 1.5);
            const r2 = r * r;
            const rk = simd.powiFast(r, @intFromFloat(k_nyq));
            const rms = @sqrt(0.5 * r2 * (1.0 - rk * rk) / (1.0 - r2) + 1e-8);
            const v_over_rms = v_c / rms;
            const rk_r = rk * r;
            const rk_r2 = rk * r2;

            const sc1 = simd.sinCosFast(omega);
            const sw1 = sc1.s;
            const cw1 = sc1.c;
            const sck = simd.sinCosFast(k_nyq * omega);
            const swk = sck.s;
            const cwk = sck.c;
            const scp = simd.sinCosFast(kp1 * omega);
            const swp = scp.s;
            const cwp = scp.c;

            var blk_start: usize = 0;
            while (blk_start < N_FFT) : (blk_start += 64) {
                const th0 = p_start + omega * @as(f32, @floatFromInt(blk_start));
                const sc_1 = simd.sinCosFast(th0);
                var s1 = sc_1.s;
                var c1 = sc_1.c;
                const sck0 = simd.sinCosFast(k_nyq * th0);
                var sk = sck0.s;
                var ck = sck0.c;
                const scp0 = simd.sinCosFast(kp1 * th0);
                var sp = scp0.s;
                var cp = scp0.c;
                for (0..64) |j| {
                    const n = blk_start + j;
                    const num = r * c1 - r2 - rk_r * cp + rk_r2 * ck;
                    const denom = 1.0 - 2.0 * r * c1 + r2;
                    h_frame[n] = (num / denom) * v_over_rms * self.w.w_sqrt[n];

                    const nc1 = c1 * cw1 - s1 * sw1;
                    s1 = s1 * cw1 + c1 * sw1;
                    c1 = nc1;

                    const nck = ck * cwk - sk * swk;
                    sk = sk * cwk + ck * swk;
                    ck = nck;

                    const ncp = cp * cwp - sp * swp;
                    sp = sp * cwp + cp * swp;
                    cp = ncp;
                }
            }

            self.w.fft.rfft(&h_frame, &xh_re, &xh_im);

            const base_idx = (self.st.noise_pos + @as(u64, @intCast(t))) * 7;
            const n_idx: usize = @intCast(base_idx % NOISE_FRAMES);
            const c_idx: usize = @intCast(base_idx % self.w.creak_frames);
            const xn_re = self.w.noise_re[n_idx * N_BINS .. (n_idx + 1) * N_BINS];
            const xn_im = self.w.noise_im[n_idx * N_BINS .. (n_idx + 1) * N_BINS];
            const creak_g = 0.15 * simd.sigmoid(creak_logit) * v_c;
            if (creak_g > 0.0) {
                const cr_re = self.w.creak_re[c_idx * N_BINS .. (c_idx + 1) * N_BINS];
                const cr_im = self.w.creak_im[c_idx * N_BINS .. (c_idx + 1) * N_BINS];
                simd.axpyF32(&xh_re, cr_re, creak_g);
                simd.axpyF32(&xh_im, cr_im, creak_g);
            }

            @memset(mcep_proj[0..], 0.0);
            const m_row = mcep[t * N_MCEP .. (t + 1) * N_MCEP];
            for (0..N_MCEP) |m| {
                const basis = self.w.phi_fused[m * (2 * N_BINS) .. (m + 1) * (2 * N_BINS)];
                simd.axpyF32(&mcep_proj, basis, m_row[m]);
            }
            const gate = simd.sigmoid((m_row[0] - SILENCE_GATE_THRESH) * SILENCE_GATE_SLOPE);

            @memset(aper[0..], 0.0);
            const b_row = bap[t * N_BAP .. (t + 1) * N_BAP];
            for (0..N_BAP) |b| {
                const brow = self.w.bap_mat[b * N_BINS .. (b + 1) * N_BINS];
                simd.axpyF32(&aper, brow, b_row[b]);
            }

            const g_re_d = head2_out[0..N_BINS];
            const g_im_d = head2_out[N_BINS .. 2 * N_BINS];
            const log_n_d = head2_out[2 * N_BINS ..];
            const mp_scale = self.w.min_phase_scale;

            for (0..N_BINS) |k| {
                const env_mag = simd.expFast(clampF32(mcep_proj[k], -12.0, 6.0)) * gate;
                const phi_min = mcep_proj[N_BINS + k] * mp_scale;
                const gr0 = env_mag * (1.0 + g_re_d[k]);
                const gi0 = env_mag * g_im_d[k];
                const sc = simd.sinCosFast(phi_min);
                const sp = sc.s;
                const cp = sc.c;
                const g_re = gr0 * cp - gi0 * sp;
                const g_im = gr0 * sp + gi0 * cp;

                const ap = clampF32(aper[k], 0.03, 1.0);
                const n_mag = env_mag * (1.0 - v_c * (1.0 - ap)) * simd.expFast(clampF32(log_n_d[k], -4.0, 3.0));

                y_re[k] = xh_re[k] * g_re - xh_im[k] * g_im + xn_re[k] * n_mag;
                y_im[k] = xh_re[k] * g_im + xh_im[k] * g_re + xn_im[k] * n_mag;
            }

            self.w.fft.irfft(&y_re, &y_im, &y_frame);
            for (0..N_FFT) |n| y_frame[n] *= self.w.w_sqrt[n];

            const out_slice = audio[t * HOP_80HZ .. (t + 1) * HOP_80HZ];
            for (0..OLA_TAIL) |n| out_slice[n] = clampF32(y_frame[n] + prev_tail[n], -0.99, 0.99);
            for (OLA_TAIL..HOP_80HZ) |n| out_slice[n] = clampF32(y_frame[n], -0.99, 0.99);
            @memcpy(&prev_tail, y_frame[HOP_80HZ..N_FFT]);
        }

        self.st.phase_state = phase - TAU * @floor(phase / TAU);
        self.st.ola_tail = prev_tail;
        self.st.noise_pos += @as(u64, @intCast(t_syn));
        return audio;
    }
};

fn runLoopedBlockStep(
    allocator: std.mem.Allocator,
    blk: *const weights.LoopedBlockWeights,
    inv_freq: []const f32,
    dim: usize,
    heads: usize,
    loops: usize,
    window: usize,
    lookahead: usize,
    h: []f32,
    chunk_len: usize,
    kv_cache: []f32,
    pos_offset: *i64,
    commit_len: usize,
    film: ?[]const f32,
) !void {
    const head_dim = dim / heads;
    const half_hd = head_dim / 2;
    const scale = 1.0 / @sqrt(@as(f32, @floatFromInt(head_dim)));
    const pos_off = pos_offset.*;
    const hidden = 2 * dim;

    const cos_tab = try allocator.alloc(f32, chunk_len * half_hd);
    defer allocator.free(cos_tab);
    const sin_tab = try allocator.alloc(f32, chunk_len * half_hd);
    defer allocator.free(sin_tab);
    for (0..chunk_len) |t| {
        const p: f32 = @floatFromInt(pos_off + @as(i64, @intCast(t)));
        for (0..half_hd) |i| {
            const sc = simd.sinCosFast(p * inv_freq[i]);
            cos_tab[t * half_hd + i] = sc.c;
            sin_tab[t * half_hd + i] = sc.s;
        }
    }

    const kv_len = NUM_SINKS + window + chunk_len;
    const h_in_all = try allocZeroF32(allocator, chunk_len * dim);
    defer allocator.free(h_in_all);
    const qkv_all = try allocZeroF32(allocator, chunk_len * 3 * dim);
    defer allocator.free(qkv_all);
    const q_buf = try allocZeroF32(allocator, heads * chunk_len * head_dim);
    defer allocator.free(q_buf);
    const k_buf = try allocZeroF32(allocator, heads * chunk_len * head_dim);
    defer allocator.free(k_buf);
    const v_buf = try allocZeroF32(allocator, heads * chunk_len * head_dim);
    defer allocator.free(v_buf);
    const scores = try allocZeroF32(allocator, kv_len);
    defer allocator.free(scores);
    var y_head: [DEC_HEAD_DIM]f32 = undefined;
    const z_all = try allocZeroF32(allocator, chunk_len * dim);
    defer allocator.free(z_all);
    const gu_all = try allocZeroF32(allocator, chunk_len * 4 * dim);
    defer allocator.free(gu_all);
    const swiglu_all = try allocZeroF32(allocator, chunk_len * hidden);
    defer allocator.free(swiglu_all);

    const cache_layer_stride = 2 * heads * window * head_dim;
    const cache_kv_stride = heads * window * head_dim;
    const cache_head_stride = window * head_dim;
    const sink_layer_stride = heads * NUM_SINKS * head_dim;

    for (0..loops) |loop_idx| {
        const loop_emb = blk.loop_emb[loop_idx * dim .. (loop_idx + 1) * dim];
        const film_sc: ?[]const f32 = if (film) |f| f[(loop_idx * 2) * dim .. (loop_idx * 2 + 1) * dim] else null;
        const film_sh: ?[]const f32 = if (film) |f| f[(loop_idx * 2 + 1) * dim .. (loop_idx * 2 + 2) * dim] else null;

        // 1. Pre-norm + loop embedding + FiLM -> batch QKV GEMM -> RoPE.
        for (0..chunk_len) |t| {
            const h_t = h[t * dim .. (t + 1) * dim];
            const dst = h_in_all[t * dim .. (t + 1) * dim];
            for (0..dim) |c| dst[c] = h_t[c] + loop_emb[c];
            simd.layerNormInplace(dst, blk.norm1.w, blk.norm1.b, LN_EPS);
            if (film_sc != null and film_sh != null) {
                for (0..dim) |c| dst[c] = dst[c] * (1.0 + film_sc.?[c]) + film_sh.?[c];
            }
        }
        simd.linearBatch(h_in_all, dim, chunk_len, dim, blk.qkv_w, 3 * dim, blk.qkv_b, qkv_all, false);

        for (0..chunk_len) |t| {
            const qkv_row = qkv_all[t * 3 * dim .. (t + 1) * 3 * dim];
            const cos_t = cos_tab[t * half_hd .. (t + 1) * half_hd];
            const sin_t = sin_tab[t * half_hd .. (t + 1) * half_hd];
            for (0..heads) |hd| {
                const q_src = qkv_row[hd * head_dim .. (hd + 1) * head_dim];
                const k_src = qkv_row[dim + hd * head_dim .. dim + (hd + 1) * head_dim];
                const v_src = qkv_row[2 * dim + hd * head_dim .. 2 * dim + (hd + 1) * head_dim];
                const dst_off = (hd * chunk_len + t) * head_dim;
                for (0..half_hd) |i| {
                    const c = cos_t[i];
                    const s = sin_t[i];
                    const q1 = q_src[i];
                    const q2 = q_src[i + half_hd];
                    q_buf[dst_off + i] = q1 * c - q2 * s;
                    q_buf[dst_off + i + half_hd] = q1 * s + q2 * c;

                    const k1 = k_src[i];
                    const k2 = k_src[i + half_hd];
                    k_buf[dst_off + i] = k1 * c - k2 * s;
                    k_buf[dst_off + i + half_hd] = k1 * s + k2 * c;
                }
                @memcpy(v_buf[dst_off .. dst_off + head_dim], v_src);
            }
        }

        // 2. Sliding-window + 2-sink attention + XSA projection.
        const layer_base = loop_idx * cache_layer_stride;
        for (0..heads) |hd| {
            const sk_base = loop_idx * sink_layer_stride + hd * NUM_SINKS * head_dim;
            const kc_base = layer_base + hd * cache_head_stride;
            const vc_base = layer_base + cache_kv_stride + hd * cache_head_stride;

            for (0..chunk_len) |t| {
                const q_pos = pos_off + @as(i64, @intCast(t));
                const min_pos = q_pos - @as(i64, @intCast(window)) + 1;
                const max_pos = q_pos + @as(i64, @intCast(lookahead));
                const q_vec = q_buf[(hd * chunk_len + t) * head_dim .. (hd * chunk_len + t + 1) * head_dim];

                var max_s: f32 = -std.math.inf(f32);
                for (0..NUM_SINKS) |s_i| {
                    const k_s = blk.sink_k[sk_base + s_i * head_dim .. sk_base + (s_i + 1) * head_dim];
                    const sc = simd.dotF32(q_vec, k_s) * scale;
                    scores[s_i] = sc;
                    if (sc > max_s) max_s = sc;
                }
                for (0..window) |j| {
                    const kp = pos_off - @as(i64, @intCast(window)) + @as(i64, @intCast(j));
                    const idx = NUM_SINKS + j;
                    if (kp >= 0 and kp >= min_pos and kp <= max_pos) {
                        const k_c = kv_cache[kc_base + j * head_dim .. kc_base + (j + 1) * head_dim];
                        const sc = simd.dotF32(q_vec, k_c) * scale;
                        scores[idx] = sc;
                        if (sc > max_s) max_s = sc;
                    } else {
                        scores[idx] = -1e9;
                    }
                }
                for (0..chunk_len) |j| {
                    const kp = pos_off + @as(i64, @intCast(j));
                    const idx = NUM_SINKS + window + j;
                    if (kp >= min_pos and kp <= max_pos) {
                        const k_n = k_buf[(hd * chunk_len + j) * head_dim .. (hd * chunk_len + j + 1) * head_dim];
                        const sc = simd.dotF32(q_vec, k_n) * scale;
                        scores[idx] = sc;
                        if (sc > max_s) max_s = sc;
                    } else {
                        scores[idx] = -1e9;
                    }
                }

                var sum_exp: f32 = 0.0;
                for (scores) |*sc| {
                    if (sc.* <= -1e8) {
                        sc.* = 0.0;
                    } else {
                        const e = simd.expFast(sc.* - max_s);
                        sc.* = e;
                        sum_exp += e;
                    }
                }
                const inv_sum: f32 = if (sum_exp > 0.0) 1.0 / sum_exp else 0.0;

                @memset(y_head[0..head_dim], 0.0);
                for (0..NUM_SINKS) |s_i| {
                    const w_a = scores[s_i] * inv_sum;
                    if (w_a > 0.0) {
                        const v_s = blk.sink_v[sk_base + s_i * head_dim .. sk_base + (s_i + 1) * head_dim];
                        simd.axpyF32(y_head[0..head_dim], v_s, w_a);
                    }
                }
                for (0..window) |j| {
                    const w_a = scores[NUM_SINKS + j] * inv_sum;
                    if (w_a > 0.0) {
                        const v_c = kv_cache[vc_base + j * head_dim .. vc_base + (j + 1) * head_dim];
                        simd.axpyF32(y_head[0..head_dim], v_c, w_a);
                    }
                }
                for (0..chunk_len) |j| {
                    const w_a = scores[NUM_SINKS + window + j] * inv_sum;
                    if (w_a > 0.0) {
                        const v_n = v_buf[(hd * chunk_len + j) * head_dim .. (hd * chunk_len + j + 1) * head_dim];
                        simd.axpyF32(y_head[0..head_dim], v_n, w_a);
                    }
                }

                const v_self = v_buf[(hd * chunk_len + t) * head_dim .. (hd * chunk_len + t + 1) * head_dim];
                const v_norm = @sqrt(simd.dotF32(v_self, v_self)) + 1e-6;
                const coef = simd.dotF32(y_head[0..head_dim], v_self) / (v_norm * v_norm);
                const z_dst = z_all[t * dim + hd * head_dim .. t * dim + (hd + 1) * head_dim];
                for (0..head_dim) |i| z_dst[i] = y_head[i] - coef * v_self[i];
            }
        }

        // 3. Batch output projection residual + LayerNorm + batch SwiGLU FFN residual.
        simd.linearBatch(z_all, dim, chunk_len, dim, blk.out_w, dim, blk.out_b, h, true);
        @memcpy(h_in_all, h);
        for (0..chunk_len) |t| {
            simd.layerNormInplace(h_in_all[t * dim .. (t + 1) * dim], blk.norm2.w, blk.norm2.b, LN_EPS);
        }
        simd.linearBatch(h_in_all, dim, chunk_len, dim, blk.ffn_gu_w, 4 * dim, blk.ffn_gu_b, gu_all, false);
        for (0..chunk_len) |t| {
            const gu = gu_all[t * 4 * dim .. (t + 1) * 4 * dim];
            const sw = swiglu_all[t * hidden .. (t + 1) * hidden];
            for (0..hidden) |i| sw[i] = simd.silu(gu[i]) * gu[hidden + i];
        }
        simd.linearBatch(swiglu_all, hidden, chunk_len, hidden, blk.ffn_dn_w, dim, blk.ffn_dn_b, h, true);

        // 4. Update sliding KV cache for committed slice 0..commit_len.
        for (0..heads) |hd| {
            const kc_base = layer_base + hd * cache_head_stride;
            const vc_base = layer_base + cache_kv_stride + hd * cache_head_stride;
            const kb_base = hd * chunk_len * head_dim;
            if (commit_len >= window) {
                const src_start = (commit_len - window) * head_dim;
                @memcpy(kv_cache[kc_base .. kc_base + cache_head_stride], k_buf[kb_base + src_start .. kb_base + src_start + cache_head_stride]);
                @memcpy(kv_cache[vc_base .. vc_base + cache_head_stride], v_buf[kb_base + src_start .. kb_base + src_start + cache_head_stride]);
            } else {
                const shift = commit_len * head_dim;
                const keep = (window - commit_len) * head_dim;
                std.mem.copyForwards(f32, kv_cache[kc_base .. kc_base + keep], kv_cache[kc_base + shift .. kc_base + cache_head_stride]);
                @memcpy(kv_cache[kc_base + keep .. kc_base + cache_head_stride], k_buf[kb_base .. kb_base + shift]);
                std.mem.copyForwards(f32, kv_cache[vc_base .. vc_base + keep], kv_cache[vc_base + shift .. vc_base + cache_head_stride]);
                @memcpy(kv_cache[vc_base + keep .. vc_base + cache_head_stride], v_buf[kb_base .. kb_base + shift]);
            }
        }
    }

    pos_offset.* += @as(i64, @intCast(commit_len));
}
