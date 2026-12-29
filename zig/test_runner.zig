//! Native test runner: mirrors crates/chotu-tts-core/examples/quality.rs output.
//! Usage: test_runner <voice.bin> <ids.txt> <weights.ctts> <out.f32> [chunk] [lookahead]

const std = @import("std");
const engine_mod = @import("src/engine.zig");

pub fn main(init: std.process.Init) !void {
    const argv = init.minimal.args.vector;
    if (argv.len < 5) {
        std.debug.print("usage: test_runner <voice.bin> <ids.txt> <weights.ctts> <out.f32> [chunk] [lookahead]\n", .{});
        return;
    }
    const allocator = init.arena.allocator();
    const io = init.io;
    const dir = std.Io.Dir.cwd();
    const chunk: usize = if (argv.len > 5) try std.fmt.parseInt(usize, std.mem.span(argv[5]), 10) else 8;
    const look: usize = if (argv.len > 6) try std.fmt.parseInt(usize, std.mem.span(argv[6]), 10) else 8;

    const voice_bytes = try dir.readFileAlloc(io, std.mem.span(argv[1]), allocator, .limited(1 << 20));
    if (voice_bytes.len != 224 * 4) {
        std.debug.print("voice size {} != 896\n", .{voice_bytes.len});
        return error.BadVoice;
    }
    const voice = try allocator.alloc(f32, 224);
    for (0..224) |i| {
        voice[i] = @bitCast(std.mem.readInt(u32, voice_bytes[i * 4 ..][0..4], .little));
    }

    const ids_text = try dir.readFileAlloc(io, std.mem.span(argv[2]), allocator, .limited(1 << 20));
    var ids: std.ArrayList(u32) = .empty;
    var it = std.mem.tokenizeAny(u8, ids_text, " \t\r\n");
    while (it.next()) |tok| {
        try ids.append(allocator, try std.fmt.parseInt(u32, tok, 10));
    }

    const weights_bytes = try dir.readFileAlloc(io, std.mem.span(argv[3]), allocator, .limited(16 << 20));
    var eng = try engine_mod.Engine.init(allocator, weights_bytes);
    eng.reset();

    var pcm: std.ArrayList(f32) = .empty;
    var pos: usize = 0;
    while (pos < ids.items.len) {
        const commit = @min(chunk, ids.items.len - pos);
        const end = @min(ids.items.len, pos + commit + look);
        try eng.step(ids.items[pos..end], voice, commit, &pcm);
        pos += commit;
    }

    const out_bytes = try allocator.alloc(u8, pcm.items.len * 4);
    for (pcm.items, 0..) |v, i| {
        std.mem.writeInt(u32, out_bytes[i * 4 ..][0..4], @bitCast(v), .little);
    }
    try dir.writeFile(io, .{ .sub_path = std.mem.span(argv[4]), .data = out_bytes });
    std.debug.print("samples={} sec={d:.3}\n", .{ pcm.items.len, @as(f32, @floatFromInt(pcm.items.len)) / 24000.0 });
}
