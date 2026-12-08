//! Engine benchmark. Reports end-to-end run() latency (tokenize + parse +
//! compile + execute, fresh each call), the per-script scratch-arena footprint,
//! and the GC-heap high-water (so memory that moved from the arena onto the heap
//! is visible), plus a hot-loop execute throughput. Built ReleaseFast via
//! `zig build bench`. min-of-N with consumed results; no chunk caching.

const std = @import("std");
const Engine = @import("talas").Engine;
const register_console = @import("talas").register_console;
const register_std = @import("talas").register_std;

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

// The same arithmetic loop as xbench_loop.js, but the counter and accumulator are
// FUNCTION LOCALS (load_local/store_local) rather than top-level globals. This is
// the realistic hot path - real loops live in functions - and it is unaffected by
// persistent global scope. The async wrapper runs synchronously (no await) so the
// 500k local-variable iterations dominate its one-time setup. Pairs with the
// top-level loop below to make the global-access cost visible, not hidden.
const script_loop_local =
    \\var run = async function() {
    \\  var sum = 0;
    \\  for (var i = 0; i < 500000; i = i + 1) sum = sum + i;
    \\  console.log(sum);
    \\};
    \\run();
;

// The regexp matcher hot loop: each iteration runs a literal, a class-plus-
// quantifier, and an alternation pattern against one subject through the Pike
// VM (compiled once at construction, cached on the instance). 3 x 20000 execs;
// ns/iter is the per-exec cost.
const script_regexp =
    \\var literal = RegExp('abc');
    \\var classq = RegExp('[a-z]+[0-9]{2,4}');
    \\var alts = RegExp('foo|bar|baz');
    \\var subject = 'zz abc yy foo1234 quux';
    \\var hits = 0;
    \\for (var i = 0; i < 20000; i = i + 1) {
    \\  if (literal.test(subject)) hits = hits + 1;
    \\  if (classq.test(subject)) hits = hits + 1;
    \\  if (alts.test(subject)) hits = hits + 1;
    \\}
    \\console.log(hits);
;

// Hot calls in a function: a plain call, a method call (this = the receiver) and an arrow call
// (this kept from its maker), 500k each. The per-call frame entry is what they measure.
const script_call_plain =
    \\var run = function () {
    \\  function f(x) { return x + 1; }
    \\  var s = 0;
    \\  for (var i = 0; i < 500000; i = i + 1) s = f(s);
    \\  console.log(s);
    \\};
    \\run();
;
const script_call_method =
    \\var run = function () {
    \\  var o = { v: 1, m: function (x) { return x + this.v; } };
    \\  var s = 0;
    \\  for (var i = 0; i < 500000; i = i + 1) s = o.m(s);
    \\  console.log(s);
    \\};
    \\run();
;
const script_call_arrow =
    \\var o = { v: 1, run: function () {
    \\  var f = (x) => x + this.v;
    \\  var s = 0;
    \\  for (var i = 0; i < 500000; i = i + 1) s = f(s);
    \\  console.log(s);
    \\} };
    \\o.run();
;

// A for-of over an array and over an iterator object in a function, 100k steps each: the
// per-iteration cost of the loop's machinery (stepping, binding, and the throw guard).
const script_forof =
    \\var run = function () {
    \\  var a = []; for (var i = 0; i < 1000; i = i + 1) a.push(i);
    \\  var s = 0;
    \\  for (var r = 0; r < 100; r = r + 1) { for (var x of a) s = s + x; }
    \\  var n = 0; var it = { next: function () { n = n + 1; return { value: n, done: n > 50000 }; } };
    \\  var o = {}; o[Symbol.iterator] = function () { return it; };
    \\  for (var y of o) s = s + y;
    \\  console.log(s);
    \\};
    \\run();
;

// A million iterations of the natives that build strings in the run scratch arena (join,
// replace, toFixed, concatenation, computed keys, and every 4th: Date text and regexp exec).
// Before per-call scratch reclaiming this ran out of the 4 MB arena near 46k iterations.
const script_string_natives =
    \\var s = 0, o = {}, d = new Date(86400000), re = /(\d+)-(\w+)/, t;
    \\for (var i = 0; i < 1000000; i++) {
    \\  s += [1.5, i].join().length + 'a-b-c'.replace('b', 'xy').length + 'a1b2'.replace(/\d/g, '#').length;
    \\  s += (i * 1.5).toFixed(2).length;
    \\  t = 'k' + (i % 100); o[t] = i; if (t == i) s++;
    \\  if (i % 4 === 0) { s += d.toISOString().length + String(d).length + re.exec('12-ab 34-cd')[2].length; }
    \\}
    \\console.log(s);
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

    // Two 500k-iteration loops, side by side. The in-function one keeps its
    // counter/accumulator as locals (the realistic hot path, unaffected by
    // persistent global scope); the top-level one resolves them as globals, whose
    // uncached hashmap access is the VM-perf phase's global-inline-cache target.
    // loop_n must match the iteration count baked into each script.
    try bench_hot(io, gpa, "hot-loop (in-fn)", script_loop_local, 500_000);
    try bench_hot(io, gpa, "hot-loop (global)", @embedFile("xbench_loop.js"), 500_000);
    try bench_regexp(io, gpa, "regexp (3 execs)", script_regexp, 60_000);
    try bench_long(io, gpa, "string natives 1M", script_string_natives, 1_000_000);
    try bench_forof(io, gpa, "for-of (150k steps)", script_forof, 150_000);
    try bench_hot(io, gpa, "call (plain)", script_call_plain, 500_000);
    try bench_hot(io, gpa, "call (method)", script_call_method, 500_000);
    try bench_hot(io, gpa, "call (arrow)", script_call_arrow, 500_000);
    // JSON round-trips: the data is built once, then each timed run stringifies and parses it.
    try bench_json(io, gpa, "json rt 200KB", 1_800);
    try bench_json(io, gpa, "json rt 1MB", 9_000);
    try @import("talas").register_spike_compare(gpa, io);
}

fn bench_hot(
    io: std.Io,
    gpa: std.mem.Allocator,
    name: []const u8,
    source: []const u8,
    loop_n: u64,
) !void {
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    try register_console(&engine);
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
        "{s:<18} iters={d:>7}  min={d:>6} ns/iter  (compile+execute per run)\n",
        .{ name, loop_n, min_ns / loop_n },
    );
}

// Like bench_hot, but with the full std bundle registered (RegExp needs its
// constructor and error classes) and the GC-heap high-water reported, so the
// matcher's memory behavior is measured alongside its speed.
fn bench_regexp(
    io: std.Io,
    gpa: std.mem.Allocator,
    name: []const u8,
    source: []const u8,
    exec_n: u64,
) !void {
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    try register_std(&engine);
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
        "{s:<18} iters={d:>7}  min={d:>6} ns/exec  gc-heap={d} B\n",
        .{ name, exec_n, min_ns / exec_n, engine.gc_heap_peak() },
    );
}

// Like bench_hot with the std bundle (Symbol.iterator, Array.prototype.push).
fn bench_forof(io: std.Io, gpa: std.mem.Allocator, name: []const u8, source: []const u8, steps: u64) !void {
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    try register_std(&engine);
    var w: u64 = 0;
    while (w < 3) : (w += 1) try engine.run(source);
    var min_ns: u64 = std.math.maxInt(u64);
    var t: u64 = 0;
    while (t < trials) : (t += 1) {
        const start = std.Io.Clock.now(.awake, io);
        try engine.run(source);
        const elapsed: u64 = @intCast(start.untilNow(io, .awake).nanoseconds);
        min_ns = @min(min_ns, elapsed);
    }
    std.debug.print("{s:<18} iters={d:>7}  min={d:>6} ns/step\n", .{ name, steps, min_ns / steps });
}

// One JSON round-trip of an array of `count` records (~115 B of JSON each): stringify, parse,
// and a length check, timed per run (min of `trials`), with the text size and throughput.
fn bench_json(io: std.Io, gpa: std.mem.Allocator, name: []const u8, count: u32) !void {
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    try register_std(&engine);
    const setup = try std.fmt.allocPrint(gpa,
        \\var pad = 'x'.repeat(60), data = [];
        \\for (var i = 0; i < {d}; i++) data.push({{ id: i, name: 'item ' + i, pad: pad, tags: ['a', 'b'], v: i * 1.5 }});
        \\var bytes = JSON.stringify(data).length;
    , .{count});
    defer gpa.free(setup);
    try engine.run(setup);
    const round_trip = "var back = JSON.parse(JSON.stringify(data)); if (back.length !== data.length) throw 1;";
    var w: u64 = 0;
    while (w < 2) : (w += 1) try engine.run(round_trip);
    try engine.run("bytes");
    const bytes: u64 = @intFromFloat(engine.completion().as_number());
    var min_ns: u64 = std.math.maxInt(u64);
    var t: u64 = 0;
    while (t < trials) : (t += 1) {
        const start = std.Io.Clock.now(.awake, io);
        try engine.run(round_trip);
        const elapsed: u64 = @intCast(start.untilNow(io, .awake).nanoseconds);
        min_ns = @min(min_ns, elapsed);
    }
    std.debug.print(
        "{s:<18} bytes={d:>8}  min={d:>6} us/round-trip  {d} MB/s\n",
        .{ name, bytes, min_ns / 1000, bytes * 1000 / @max(min_ns, 1) },
    );
}

// A long loop with the std bundle and a raised instruction budget (as a host running long
// scripts sets it): ns per iteration and the run's scratch-arena high-water.
fn bench_long(io: std.Io, gpa: std.mem.Allocator, name: []const u8, source: []const u8, iters: u64) !void {
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    try register_std(&engine);
    engine.budget = 1 << 34;
    try engine.run(source);
    var min_ns: u64 = std.math.maxInt(u64);
    var t: u64 = 0;
    while (t < 3) : (t += 1) {
        const start = std.Io.Clock.now(.awake, io);
        try engine.run(source);
        const elapsed: u64 = @intCast(start.untilNow(io, .awake).nanoseconds);
        min_ns = @min(min_ns, elapsed);
    }
    std.debug.print("{s:<18} iters={d:>7}  min={d:>6} ns/iter  scratch={d} B\n", .{ name, iters, min_ns / iters, engine.scratch_used });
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
    try register_console(&engine);

    var w: u64 = 0;
    while (w < warmup_iters) : (w += 1) try engine.run(source);
    const scratch_bytes = engine.scratch_used;
    // The GC-heap high-water over the warmed-up identical runs = the per-run peak.
    const gc_peak = engine.gc_heap_peak();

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
        "{s:<14} iters={d:>7}  min={d:>6} ns/op  avg={d:>6} ns/op  scratch={d} B  gc-heap={d} B\n",
        .{ name, iters, min_per_op, avg_per_op, scratch_bytes, gc_peak },
    );
}
