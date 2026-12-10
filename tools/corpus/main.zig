//! The request-script corpus runner: runs every `*.js` under a corpus directory on the
//! backend this build selects (-Dregister_vm), one fresh engine each at default budgets, after
//! a stand-in Postman-style host (prelude.js), and prints one line per script plus a summary.
//! A script that ends, jobs drained, is `ok`; one that reaches for a library the stand-in does
//! not provide (CryptoJS, lodash, require(...)) is `missing`; one that runs out of a budget is
//! `budget`; anything else is an `error` with the engine's message, to be triaged as a script
//! bug or an engine gap. A failed pm.test assertion is not an error: the stand-in's response
//! is one fixed body, so the line only counts them.
//!
//! tools/corpus/run.sh builds it for both backends, runs both and reports where they differ.
//! (One binary cannot run both: Engine.run_register in a stack build has no job drain of its
//! own, and run_pending_jobs would run its closures on the stack VM.)

const std = @import("std");
const talas = @import("talas");
const build_options = @import("build_options");

const assert = std.debug.assert;

const prelude = @embedFile("prelude.js");
const epilogue = @embedFile("epilogue.js");
const file_read_max: usize = 1 << 20;
const scripts_max: usize = 4096;

// Globals a script reads that come from a library the stand-in does not provide: reading one
// is `missing`, not an engine error.
const library_globals = [_][]const u8{
    "CryptoJS",        "_",          "moment",   "cheerio", "tv4",    "xml2Js",    "uuid",  "Ajv",
    "chai",            "Buffer",     "atob",     "btoa",    "sjcl",   "jsrsasign", "KJUR",  "forge",
    "URLSearchParams", "postmanBDD", "describe", "it",      "lodash", "faker",     "dayjs",
};

const Verdict = enum { ok, missing, budget, @"error" };

const Outcome = struct {
    verdict: Verdict,
    detail: []const u8 = "", // the engine's message for missing/error
    tests: u32 = 0,
    passed: u32 = 0,
    why: []const u8 = "", // one "failed: <message>" line per failed pm.test
};

fn classify(msg: []const u8) Verdict {
    if (std.mem.indexOf(u8, msg, "corpus: library not available") != null) return .missing;
    for ([_][]const u8{ "FuelExhausted", "budget", "too many", "exceeds", "Invalid string length", "Maximum call stack" }) |b| {
        if (std.mem.indexOf(u8, msg, b) != null) return .budget;
    }
    for (library_globals) |g| {
        // The engine names an unbound global as "<name> is not defined".
        var buf: [64]u8 = undefined;
        const needle = std.fmt.bufPrint(&buf, "{s} is not defined", .{g}) catch continue;
        if (std.mem.indexOf(u8, msg, needle) != null) return .missing;
    }
    return .@"error";
}

fn run_one(gpa: std.mem.Allocator, arena: std.mem.Allocator, src: []const u8) Outcome {
    var engine = talas.Engine.init(gpa) catch return .{ .verdict = .@"error", .detail = "engine init: out of memory" };
    defer engine.deinit();
    engine.set_random_seed(0);
    engine.set_time(1_767_225_600_000); // 2026-01-01T00:00:00Z: a fixed clock, so runs repeat
    talas.register_std(&engine) catch return .{ .verdict = .@"error", .detail = "register_std: out of memory" };
    const ran = engine.run_script(src);
    const failed: ?anyerror = if (ran) |_| blk: {
        engine.run_pending_jobs() catch |e| break :blk e;
        break :blk null;
    } else |e| e;
    if (failed) |e| {
        const msg = arena.dupe(u8, engine.err_message orelse @errorName(e)) catch @errorName(e);
        return .{ .verdict = classify(msg), .detail = msg };
    }
    var out: Outcome = .{ .verdict = .ok };
    var why: std.ArrayList(u8) = .empty;
    for (engine.console.items) |line| {
        if (std.mem.startsWith(u8, line, "__why ")) {
            why.appendSlice(arena, "\n  failed: ") catch {};
            why.appendSlice(arena, line["__why ".len..]) catch {};
            continue;
        }
        if (!std.mem.startsWith(u8, line, "__corpus ")) continue;
        var it = std.mem.tokenizeScalar(u8, line["__corpus ".len..], ' ');
        out.tests = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0;
        out.passed = std.fmt.parseInt(u32, it.next() orelse "0", 10) catch 0;
    }
    out.why = why.items;
    return out;
}

fn print(io: std.Io, comptime fmt: []const u8, args: anytype) void {
    var buf: [4096]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    std.Io.File.stdout().writeStreamingAll(io, s) catch {};
}

fn first_line(s: []const u8) []const u8 {
    const end = std.mem.indexOfScalar(u8, s, '\n') orelse s.len;
    return s[0..@min(end, 160)];
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;
    const arena = init.arena.allocator();
    var dir_path: []const u8 = "";
    {
        var it = init.minimal.args.iterateAllocator(gpa) catch return error.OutOfMemory;
        defer it.deinit();
        _ = it.next();
        if (it.next()) |a| dir_path = try arena.dupe(u8, a);
    }
    if (dir_path.len == 0) {
        print(io, "usage: corpus DIR  (runs DIR/*.js on this build's backend)\n", .{});
        std.process.exit(2);
    }
    var dir = std.Io.Dir.cwd().openDir(io, dir_path, .{ .iterate = true }) catch {
        print(io, "corpus: cannot open {s}\n", .{dir_path});
        std.process.exit(1);
    };
    defer dir.close(io);

    var names: std.ArrayList([]const u8) = .empty;
    var walker = dir.iterate();
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file or !std.mem.endsWith(u8, entry.name, ".js")) continue;
        if (names.items.len >= scripts_max) break;
        try names.append(arena, try arena.dupe(u8, entry.name));
    }
    std.mem.sort([]const u8, names.items, {}, struct {
        fn lt(_: void, a: []const u8, b: []const u8) bool {
            return std.mem.order(u8, a, b) == .lt;
        }
    }.lt);

    const backend = if (build_options.register_vm) "register" else "stack";
    var counts: [4]u32 = .{ 0, 0, 0, 0 };
    for (names.items) |name| {
        const body = dir.readFileAlloc(io, name, gpa, .limited(file_read_max)) catch {
            print(io, "{s} unreadable\n", .{name});
            continue;
        };
        defer gpa.free(body);
        // A request script runs as a function body (a top-level `return` is legal in one).
        const src = try std.mem.concat(gpa, u8, &.{ prelude, "\n;(function () {\n", body, "\n}).call(this);\n", epilogue });
        defer gpa.free(src);
        const o = run_one(gpa, arena, src);
        counts[@backingInt(o.verdict)] += 1;
        print(io, "{s} {t} tests={d}/{d}", .{ name, o.verdict, o.passed, o.tests });
        if (o.verdict != .ok) print(io, " [{s}]", .{first_line(o.detail)});
        print(io, "{s}\n", .{o.why});
    }
    print(io, "corpus ({s}): {d} scripts; ok={d} missing={d} budget={d} error={d}\n", .{
        backend, names.items.len, counts[0], counts[1], counts[2], counts[3],
    });
    std.process.exit(if (counts[3] == 0) 0 else 1);
}
