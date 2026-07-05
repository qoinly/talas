//! Bounded argv parser for the CLI host. It produces exactly one Command and
//! holds no engine import - a host touches only the `talas` module.

const std = @import("std");
const assert = std.debug.assert;

pub const Command = union(enum) {
    run_file: []const u8,
    run_module: []const u8,
    eval: []const u8,
    repl,
    stdin_script,
    version,
    help,
    usage_error: []const u8,
};

/// A hostile or accidental argv fails fast against this ceiling rather than
/// looping unbounded.
pub const max_args = 256;

/// Classifies the arguments after argv[0] into exactly one Command. `arena` is
/// used only to format a dynamic usage message; the returned slices alias the
/// input. `stdin_is_tty` decides the no-argument case (interactive REPL vs piped
/// script). At most one of {file, --module, -e, -i} may be given.
pub fn classify(args: []const []const u8, arena: std.mem.Allocator, stdin_is_tty: bool) Command {
    var file: ?[]const u8 = null;
    var module: ?[]const u8 = null;
    var eval: ?[]const u8 = null;
    var force_repl = false;

    var i: usize = 0;
    while (i < args.len) : (i += 1) {
        const arg = args[i];
        if (eql(arg, "-h") or eql(arg, "--help")) return .help;
        if (eql(arg, "--version")) return .version;
        if (eql(arg, "-i") or eql(arg, "--interactive")) {
            force_repl = true;
        } else if (eql(arg, "-e") or eql(arg, "--eval")) {
            if (eval != null) return .{ .usage_error = "-e given more than once" };
            i += 1;
            if (i >= args.len) return .{ .usage_error = "-e needs an expression" };
            eval = args[i];
        } else if (eql(arg, "--module")) {
            if (module != null) return .{ .usage_error = "--module given more than once" };
            i += 1;
            if (i >= args.len) return .{ .usage_error = "--module needs a file" };
            module = args[i];
        } else if (arg.len > 0 and arg[0] == '-') {
            const fmt = std.fmt.allocPrint(arena, "unknown option: {s}", .{arg});
            return .{ .usage_error = fmt catch "unknown option" };
        } else {
            if (file != null) return .{ .usage_error = "more than one input file" };
            file = arg;
        }
    }

    var modes: u32 = 0;
    if (file != null) modes += 1;
    if (module != null) modes += 1;
    if (eval != null) modes += 1;
    if (force_repl) modes += 1;
    if (modes > 1) return .{ .usage_error = "give at most one of a file, --module, -e, or -i" };
    assert(modes <= 1);

    if (module) |m| return .{ .run_module = m };
    if (eval) |e| return .{ .eval = e };
    if (file) |f| return .{ .run_file = f };
    if (force_repl) return .repl;
    return if (stdin_is_tty) .repl else .stdin_script;
}

/// Drains the platform argv (skipping argv[0] without asserting it exists - an
/// empty argv is legal on WASI) into a bounded, arena-owned buffer, then
/// classifies it. `gpa` drives the cross-platform iterator (wasi/windows
/// allocate; posix does not); the kept strings live in `arena` for the process.
pub fn parse(
    argv: std.process.Args,
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    stdin_is_tty: bool,
) Command {
    var it = argv.iterateAllocator(gpa) catch return .{ .usage_error = "cannot read arguments" };
    defer it.deinit();
    _ = it.next();

    var buf: [max_args][]const u8 = undefined;
    var n: usize = 0;
    while (it.next()) |arg| {
        if (n >= max_args) return .{ .usage_error = "too many arguments" };
        buf[n] = arena.dupe(u8, arg) catch return .{ .usage_error = "out of memory" };
        n += 1;
    }
    assert(n <= max_args);
    return classify(buf[0..n], arena, stdin_is_tty);
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

test "classify maps each argument shape to one command" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expect(classify(&.{}, a, true) == .repl);
    try std.testing.expect(classify(&.{}, a, false) == .stdin_script);
    try std.testing.expectEqualStrings("app.js", classify(&.{"app.js"}, a, false).run_file);
    try std.testing.expectEqualStrings(
        "app.js",
        classify(&.{ "--module", "app.js" }, a, false).run_module,
    );
    try std.testing.expectEqualStrings("1 + 1", classify(&.{ "-e", "1 + 1" }, a, false).eval);
    try std.testing.expect(classify(&.{"--version"}, a, false) == .version);
    try std.testing.expect(classify(&.{"-h"}, a, false) == .help);
    try std.testing.expect(classify(&.{"-i"}, a, true) == .repl);
}

test "classify rejects bad usage" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expect(classify(&.{"--bogus"}, a, false) == .usage_error);
    try std.testing.expect(classify(&.{ "a.js", "b.js" }, a, false) == .usage_error);
    try std.testing.expect(classify(&.{ "--module", "a.js", "b.js" }, a, false) == .usage_error);
    try std.testing.expect(classify(&.{ "--module", "a.js", "-e", "1" }, a, false) == .usage_error);
    try std.testing.expect(classify(&.{ "--module", "a.js", "-i" }, a, false) == .usage_error);
    try std.testing.expect(classify(&.{"--module"}, a, false) == .usage_error);
    try std.testing.expect(
        classify(&.{ "--module", "a.js", "--module", "b.js" }, a, false) == .usage_error,
    );
    try std.testing.expect(classify(&.{ "-e", "1", "f.js" }, a, false) == .usage_error);
    try std.testing.expect(classify(&.{"-e"}, a, false) == .usage_error);
    try std.testing.expect(classify(&.{ "-e", "1", "-e", "2" }, a, false) == .usage_error);
}
