//! The talas CLI host: a file runner, `-e` eval, piped-stdin, and a REPL. It
//! imports the `talas` module ONLY - it never reaches an engine-core file.

const std = @import("std");
const talas = @import("talas");
const args = @import("args.zig");
const module_files = @import("module_files.zig");
const repl = @import("repl.zig");

// Restore the terminal to cooked mode before a crash dump, so a panic while the
// REPL holds raw mode never leaves the user's terminal wedged.
pub const panic = std.debug.FullPanic(on_panic);

fn on_panic(msg: []const u8, first_trace_addr: ?usize) noreturn {
    repl.restore_tty();
    std.debug.defaultPanic(msg, first_trace_addr);
}

const version_line = "talas 0.0.0\n";
const usage =
    \\usage:
    \\  talas <file.js>     run a file as top-level
    \\  talas --module F.js run F.js as an ES module
    \\  talas -e EXPR       evaluate EXPR
    \\  talas -i            start the REPL
    \\  talas               REPL on a tty, else run piped stdin
    \\  talas --version     print the version
    \\  talas -h, --help    print this help
    \\
;

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const stdin_tty = std.Io.File.stdin().isTty(io) catch false;
    const cmd = args.parse(init.minimal.args, init.gpa, init.arena.allocator(), stdin_tty);
    const code: u8 = switch (cmd) {
        .version => write_ok(io, version_line),
        .help => write_ok(io, usage),
        .usage_error => |msg| usage_error(io, msg),
        .run_file => |path| run_file(init, path),
        .run_module => |path| run_module_file(init, path),
        .eval => |expr| run_source(init, expr),
        .stdin_script => run_stdin(init),
        .repl => repl.run(init),
    };
    std.process.exit(code);
}

fn write(io: std.Io, file: std.Io.File, bytes: []const u8) void {
    file.writeStreamingAll(io, bytes) catch {};
}

fn write_ok(io: std.Io, bytes: []const u8) u8 {
    write(io, std.Io.File.stdout(), bytes);
    return 0;
}

fn err_line(io: std.Io, detail: []const u8) void {
    const e = std.Io.File.stderr();
    write(io, e, "talas: ");
    write(io, e, detail);
    write(io, e, "\n");
}

fn usage_error(io: std.Io, msg: []const u8) u8 {
    err_line(io, msg);
    return 2;
}

fn run_file(init: std.process.Init, path: []const u8) u8 {
    const io = init.io;
    const src = std.Io.Dir.cwd().readFileAlloc(
        io,
        path,
        init.gpa,
        .limited(module_files.source_max),
    ) catch {
        err_line(io, path);
        return 1;
    };
    defer init.gpa.free(src);
    return run_source(init, src);
}

fn run_stdin(init: std.process.Init) u8 {
    const io = init.io;
    var buf: [4096]u8 = undefined;
    var fr = std.Io.File.stdin().reader(io, &buf);
    const src = fr.interface.allocRemaining(init.gpa, .limited(module_files.source_max)) catch {
        err_line(io, "cannot read stdin");
        return 1;
    };
    defer init.gpa.free(src);
    return run_source(init, src);
}

fn run_module_file(init: std.process.Init, path: []const u8) u8 {
    const io = init.io;
    var engine = talas.Engine.init(init.gpa) catch {
        err_line(io, "out of memory");
        return 1;
    };
    defer engine.deinit();
    repl.seed_random(io, &engine);
    talas.register_std(&engine) catch {
        err_line(io, "out of memory");
        return 1;
    };
    var files = module_files.ModuleFiles{ .io = io, .gpa = init.gpa };
    defer files.deinit();
    engine.set_module_resolver(module_files.ModuleFiles.resolve, @ptrCast(&files));
    engine.run_module(path) catch |e| return report(io, &engine, e);
    engine.run_pending_jobs() catch |e| return report(io, &engine, e);
    print_console(io, &engine);
    return 0;
}

/// The flat host drain: run, then drain the microtask queue once. run_pending_
/// jobs drains to completion internally, so there is no outer loop until the host
/// owns macrotasks (timers).
fn run_source(init: std.process.Init, src: []const u8) u8 {
    const io = init.io;
    var engine = talas.Engine.init(init.gpa) catch {
        err_line(io, "out of memory");
        return 1;
    };
    defer engine.deinit();
    repl.seed_random(io, &engine);
    talas.register_std(&engine) catch {
        err_line(io, "out of memory");
        return 1;
    };
    engine.run_script(src) catch |e| return report(io, &engine, e);
    engine.run_pending_jobs() catch |e| return report(io, &engine, e);
    print_console(io, &engine);
    return 0;
}

fn print_console(io: std.Io, engine: *talas.Engine) void {
    const out = std.Io.File.stdout();
    for (engine.console.items) |line| {
        write(io, out, line);
        write(io, out, "\n");
    }
}

fn report(io: std.Io, engine: *talas.Engine, e: talas.RunError) u8 {
    print_console(io, engine); // surface whatever ran before the error
    err_line(io, engine.err_message orelse @errorName(e));
    return 1;
}
