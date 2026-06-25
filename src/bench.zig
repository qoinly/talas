//! Engine benchmark. Reports end-to-end run() latency (tokenize + parse +
//! compile + execute, fresh each call) and the exact scratch-arena footprint per
//! script, plus a hot-loop execute throughput. Built ReleaseFast via
//! `zig build bench`. min-of-N with consumed results; no chunk caching.

const std = @import("std");
const Engine = @import("engine.zig").Engine;

const warmup_iters: u64 = 2_000;
// Each measured workload runs `trials` times; we report the minimum (the least
// noise-contaminated estimate of true compute time) alongside the average.
const trials: u64 = 5;

const script_small =
    \\var token = "abc";
    \\var combined = token + "_suffix";
    \\var count = 1 + 2;
    \\var label = combined + ":" + count;
    \\console.log(label);
;

// Object churn: 200 arrays created and dropped per run. Unlike the immediate-only
// loops, this stresses the refcount alloc/dup/drop/free path the GC added.
const script_gc =
    \\var sum = 0;
    \\for (var i = 0; i < 200; i = i + 1) {
    \\  var a = [i, i + 1, i + 2];
    \\  sum = sum + a[0] + a[2];
    \\}
    \\console.log(sum);
;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = std.heap.smp_allocator;

    std.debug.print("talas engine bench (ReleaseFast, min of {d} trials)\n\n", .{trials});

    try bench_one(io, gpa, "small 5-stmt", script_small, 500_000);

    const script_big = try build_big(gpa, 200);
    defer gpa.free(script_big);
    try bench_one(io, gpa, "big 200-stmt", script_big, 50_000);

    try bench_one(io, gpa, "xbench script", @embedFile("xbench_script.js"), 200_000);

    try bench_one(io, gpa, "gc-churn", script_gc, 50_000);

    // loop_n must match the iteration count baked into xbench_loop.js.
    try bench_hot(io, gpa, @embedFile("xbench_loop.js"), 500_000);
}

fn bench_hot(io: std.Io, gpa: std.mem.Allocator, source: []const u8, loop_n: u64) !void {
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    var w: u64 = 0;
    while (w < 3) : (w += 1) try engine.run(source);
    var min_ns: u64 = std.math.maxInt(u64);
    var sink: u64 = 0;
    var t: u64 = 0;
    while (t < 5) : (t += 1) {
        const start = std.Io.Clock.now(.awake, io);
        try engine.run(source);
        const elapsed: u64 = @intCast(start.untilNow(io, .awake).nanoseconds);
        min_ns = @min(min_ns, elapsed);
        sink +%= engine.scratch_used;
    }
    std.mem.doNotOptimizeAway(sink);
    std.debug.print(
        "hot-loop       iters={d:>7}  min={d:>6} ns/iter  (compile+execute per run)\n",
        .{ loop_n, min_ns / loop_n },
    );
}

fn build_big(gpa: std.mem.Allocator, count: u32) ![]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const line = try std.fmt.allocPrint(gpa, "var k{d} = {d} + 1;\n", .{ i, i });
        defer gpa.free(line);
        try buf.appendSlice(gpa, line);
    }
    return buf.toOwnedSlice(gpa);
}

fn bench_one(
    io: std.Io,
    gpa: std.mem.Allocator,
    name: []const u8,
    source: []const u8,
    iters: u64,
) !void {
    var engine = try Engine.init(gpa);
    defer engine.deinit();

    var w: u64 = 0;
    while (w < warmup_iters) : (w += 1) try engine.run(source);
    const scratch_bytes = engine.scratch_used;

    var min_ns: u64 = std.math.maxInt(u64);
    var sum_ns: u64 = 0;
    var sink: u64 = 0;
    var t: u64 = 0;
    while (t < trials) : (t += 1) {
        const start = std.Io.Clock.now(.awake, io);
        var n: u64 = 0;
        while (n < iters) : (n += 1) {
            try engine.run(source);
            // Consume the run's result so the optimizer cannot elide the work.
            sink +%= engine.scratch_used;
        }
        const elapsed: u64 = @intCast(start.untilNow(io, .awake).nanoseconds);
        min_ns = @min(min_ns, elapsed);
        sum_ns += elapsed;
    }
    std.mem.doNotOptimizeAway(sink);

    const min_per_op = min_ns / iters;
    const avg_per_op = (sum_ns / trials) / iters;
    std.debug.print(
        "{s:<14} iters={d:>7}  min={d:>6} ns/op  avg={d:>6} ns/op  scratch={d} B\n",
        .{ name, iters, min_per_op, avg_per_op, scratch_bytes },
    );
}
