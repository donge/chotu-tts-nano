//! Raw WebAssembly ABI for the Zig Chotu-TTS v0.3 engine.
//! No imports, no wasm-bindgen: JS copies weights / inputs into linear memory and reads PCM back.

const std = @import("std");
const simd = @import("simd.zig");
const weights = @import("weights.zig");
const engine_mod = @import("engine.zig");

const allocator = std.heap.wasm_allocator;

var engine: ?engine_mod.Engine = null;
var pcm_out: std.ArrayList(f32) = .empty;

pub const ERR_OFFSET_OVERFLOW: i32 = 1;
pub const ERR_UNEXPECTED_EOF: i32 = 2;
pub const ERR_INVALID_MAGIC: i32 = 3;
pub const ERR_UNSUPPORTED_VERSION: i32 = 4;
pub const ERR_MATRIX_FLAGS: i32 = 5;
pub const ERR_INVALID_GROUP: i32 = 6;
pub const ERR_TRAILING_BYTES: i32 = 7;
pub const ERR_OUT_OF_MEMORY: i32 = 8;
pub const ERR_EMPTY_CHUNK: i32 = 9;
pub const ERR_COMMIT_LEN: i32 = 10;
pub const ERR_VOICE_LEN: i32 = 11;
pub const ERR_NO_ENGINE: i32 = 12;
pub const ERR_UNKNOWN: i32 = 13;

fn weightErrorCode(e: weights.WeightError) i32 {
    return switch (e) {
        error.OffsetOverflow => ERR_OFFSET_OVERFLOW,
        error.UnexpectedEof => ERR_UNEXPECTED_EOF,
        error.InvalidMagic => ERR_INVALID_MAGIC,
        error.UnsupportedVersion => ERR_UNSUPPORTED_VERSION,
        error.MatrixFlagsExclusive => ERR_MATRIX_FLAGS,
        error.InvalidGroupSize => ERR_INVALID_GROUP,
        error.TrailingBytes => ERR_TRAILING_BYTES,
        error.OutOfMemory => ERR_OUT_OF_MEMORY,
    };
}

fn stepErrorCode(e: anyerror) i32 {
    return switch (e) {
        error.EmptyPhonemeChunk => ERR_EMPTY_CHUNK,
        error.CommitLenOutOfBounds => ERR_COMMIT_LEN,
        error.InvalidVoiceLength => ERR_VOICE_LEN,
        error.OutOfMemory => ERR_OUT_OF_MEMORY,
        else => ERR_UNKNOWN,
    };
}

/// Allocate a 4-byte-aligned scratch region in wasm linear memory. Memory is owned by the module.
export fn chotu_alloc(len: usize) usize {
    if (len == 0) return 0;
    const n = (len + 3) / 4;
    const mem = allocator.alloc(f32, n) catch return 0;
    return @intFromPtr(mem.ptr);
}

/// Parse a `.ctts` v1 weight blob at `ptr[0..len]`. Returns 0 on success, negative error code otherwise.
export fn chotu_engine_new(ptr: [*]const u8, len: usize) i32 {
    const new_engine = engine_mod.Engine.init(allocator, ptr[0..len]) catch |e| {
        return switch (e) {
            error.OffsetOverflow, error.UnexpectedEof, error.InvalidMagic, error.UnsupportedVersion, error.MatrixFlagsExclusive, error.InvalidGroupSize, error.TrailingBytes => -weightErrorCode(e),
            error.OutOfMemory => -ERR_OUT_OF_MEMORY,
        };
    };
    engine = new_engine;
    return 0;
}

export fn chotu_engine_reset() void {
    if (engine) |*e| e.reset();
}

export fn chotu_engine_is_simd_enabled() i32 {
    return if (simd.simd_enabled) 1 else 0;
}

/// Runs one streaming step. Returns PCM sample count (>= 0) or a negative error code.
/// PCM floats are available at `chotu_pcm_ptr()` until the next call.
export fn chotu_engine_step(
    phoneme_ptr: [*]const u32,
    phoneme_len: usize,
    voice_ptr: [*]const f32,
    commit_len: usize,
) i32 {
    const eng = if (engine) |*e| e else return -ERR_NO_ENGINE;
    pcm_out.clearRetainingCapacity();
    eng.step(phoneme_ptr[0..phoneme_len], voice_ptr[0..weights.VOICE_DIM], commit_len, &pcm_out) catch |e| {
        return -stepErrorCode(e);
    };
    if (pcm_out.items.len > std.math.maxInt(i32)) return -ERR_OUT_OF_MEMORY;
    return @intCast(pcm_out.items.len);
}

export fn chotu_pcm_ptr() usize {
    return @intFromPtr(pcm_out.items.ptr);
}
