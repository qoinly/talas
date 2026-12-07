//! The REPL host. On an interactive Unix tty it takes raw mode and drives the
//! line editor (arrow keys, history, in-line editing); everywhere else - piped
//! input, wasm, windows, a non-ansi terminal - it uses a line-buffered fallback.
//! The raw-mode termios sits behind a comptime os-tag guard so it never compiles
//! into a target that cannot run it. Multiline needs an engine incomplete-input
//! signal, so there is no brace scanner here.

const std = @import("std");
const builtin = @import("builtin");
const talas = @import("talas");
const LineEditor = @import("line_editor.zig").Editor;

const assert = std.debug.assert;
const prompt = "talas> ";
// The fallback reader's line buffer; a longer line is reported, not run.
const fallback_line_max = 4096;

// The interactive banner and help, built from the read-only facade info. CRLF
// line endings so they render correctly in raw mode (OPOST is off) and remain
// correct in the cooked fallback.
const banner = std.fmt.comptimePrint(
    "talas {s}  ({d} MiB scratch, {d} instr fuel/run)\r\n" ++
        "  .help for commands  -  Ctrl-D to exit\r\n",
    .{ talas.info.version, talas.info.arena_bytes >> 20, talas.info.instruction_budget },
);
const help_text =
    "  .help          show this help\r\n" ++
    "  .clear         clear the screen\r\n" ++
    "  .load <file>   run a file in this session\r\n" ++
    "  .tokens EXPR   show the lexer's tokens for EXPR\r\n" ++
    "  .cost          toggle the per-line fuel/scratch/gc meter\r\n" ++
    "  .exit          leave the repl (or Ctrl-D)\r\n";

// Tab-completion sets: language keywords + built-in globals, and the dot-commands.
const keywords = [_][]const u8{
    "var", "function", "async", "await", "yield", "for",       "while",
    "if",  "else",     "true",  "false", "null",  "undefined", "console",
};
const dot_command_names =
    [_][]const u8{ ".help", ".clear", ".exit", ".load", ".tokens", ".cost" };

// Multiline continuation: an incomplete line (error.UnexpectedEof) accumulates
// here until it parses or errors for real. Both caps are asserted at the append
// site so a runaway entry cannot grow without bound.
const continuation_prompt = "... ";
const repl_multiline_bytes_max = 16 * 1024;
const repl_continuation_max = 64;
// The .tokens x-ray caps its span dump; a longer line is truncated, not unbounded.
const tokens_span_max = 256;

// History file: the interactive REPL persists typed lines here across sessions.
// The whole-file read is bounded so a hostile file cannot exhaust memory; the
// editor re-caps each individual line.
const history_env = "TALAS_REPL_HISTORY";
const history_basename = ".talas_repl_history";
const history_bytes_max = 256 * 1024;

// Targets whose std exposes POSIX termios; everything else takes the fallback,
// which keeps wasm and windows compiling and running.
const tty_capable = switch (builtin.os.tag) {
    .linux, .macos, .freebsd, .netbsd, .openbsd, .dragonfly => true,
    else => false,
};

/// Seeds the engine's Math.random from the OS random source, so no two runs repeat a sequence.
pub fn seed_random(io: std.Io, engine: *talas.Engine) void {
    var bytes: [8]u8 = undefined;
    io.random(&bytes);
    engine.set_random_seed(std.mem.readInt(u64, &bytes, .little));
    std.debug.assert(engine.random_seeded);
}

pub fn run(init: std.process.Init) u8 {
    const io = init.io;
    var engine = talas.Engine.init(init.gpa) catch {
        write(io, std.Io.File.stderr(), "talas: out of memory\n");
        return 1;
    };
    defer engine.deinit();
    seed_random(io, &engine);
    talas.register_std(&engine) catch {
        write(io, std.Io.File.stderr(), "talas: out of memory\n");
        return 1;
    };

    if (comptime tty_capable) {
        if (want_raw(init)) return raw_repl(init, &engine);
    }
    return buffered_repl(init, &engine);
}

// Take raw mode only for an interactive ansi tty: stdin isTty and TERM is not a
// known non-ansi terminal. (No termios here, so this compiles on every target.)
fn want_raw(init: std.process.Init) bool {
    if (!(std.Io.File.stdin().isTty(init.io) catch false)) return false;
    const term = init.environ_map.get("TERM") orelse return true;
    return !(eql(term, "dumb") or eql(term, "cons25") or eql(term, "emacs"));
}

// --- the line-buffered fallback (every non-raw path) ---

fn buffered_repl(init: std.process.Init, engine: *talas.Engine) u8 {
    const io = init.io;
    const out = std.Io.File.stdout();
    var buf: [fallback_line_max]u8 = undefined;
    var fr = std.Io.File.stdin().reader(io, &buf);
    var ml: Multiline = .{};

    while (true) {
        write(io, out, if (ml.active()) continuation_prompt else prompt);
        const maybe = fr.interface.takeDelimiter('\n') catch |e| switch (e) {
            error.StreamTooLong => {
                write(io, std.Io.File.stderr(), "talas: line too long\n");
                return 1;
            },
            error.ReadFailed => return 1,
        };
        const line = maybe orelse {
            write(io, out, "\n"); // EOF: a newline after the dangling prompt
            return 0;
        };
        if (ml.feed(init, engine, line, "\n", false)) return 0; // fallback: no color
    }
}

// --- the raw-mode editor (Unix tty only; behind comptime tty_capable) ---

// The active terminal, file-scope so the signal and panic restore paths can
// reach it (a signal handler takes no context). Set on enable, cleared on
// restore - so restore runs exactly once per enable.
const ActiveTty = struct { fd: std.posix.fd_t, orig: std.posix.termios };
var active_tty: ?ActiveTty = null;

/// Restores the terminal to cooked mode if raw mode is active. Idempotent. Safe
/// to call from the panic hook on any target - it is a no-op where termios does
/// not exist.
pub fn restore_tty() void {
    if (comptime !tty_capable) return;
    if (active_tty) |a| {
        assert(a.fd == std.posix.STDIN_FILENO); // raw mode is only ever taken on stdin
        active_tty = null;
        std.posix.tcsetattr(a.fd, .FLUSH, a.orig) catch {};
    }
}

fn on_signal(sig: std.posix.SIG) callconv(.c) void {
    restore_tty();
    std.process.exit(128 +| @as(u8, @truncate(@intFromEnum(sig))));
}

fn raw_repl(init: std.process.Init, engine: *talas.Engine) u8 {
    const io = init.io;
    const fd = std.posix.STDIN_FILENO;
    const orig = std.posix.tcgetattr(fd) catch return buffered_repl(init, engine);

    var raw = orig;
    raw.lflag.ECHO = false;
    raw.lflag.ICANON = false;
    raw.lflag.ISIG = false;
    raw.lflag.IEXTEN = false;
    raw.iflag.IXON = false;
    raw.iflag.ICRNL = false;
    raw.iflag.BRKINT = false;
    raw.iflag.INPCK = false;
    raw.iflag.ISTRIP = false;
    raw.oflag.OPOST = false;
    raw.cc[@intFromEnum(std.posix.V.MIN)] = 1;
    raw.cc[@intFromEnum(std.posix.V.TIME)] = 0;
    std.posix.tcsetattr(fd, .FLUSH, raw) catch return buffered_repl(init, engine);

    assert(active_tty == null); // raw mode is entered once; restore clears it
    active_tty = .{ .fd = fd, .orig = orig };
    install_signal_handlers();
    defer restore_tty();

    var inbuf: [64]u8 = undefined;
    var fr = std.Io.File.stdin().reader(io, &inbuf);
    var outbuf: [256]u8 = undefined;
    var ow = std.Io.File.stdout().writer(io, &outbuf);
    var editor = LineEditor.init(&fr.interface, &ow.interface, init.gpa);
    editor.header = banner;
    editor.keywords = &keywords;
    editor.dot_commands = &dot_command_names;
    // raw_repl is reached only on a tty (want_raw), so color needs just the
    // NO_COLOR opt-out; the line-buffered fallback never colors.
    editor.color = init.environ_map.get("NO_COLOR") == null;
    defer editor.deinit();

    const hist_path = history_path(init);
    if (hist_path) |p| load_history_file(init, p, &editor);

    write(io, std.Io.File.stdout(), banner);

    var ml: Multiline = .{};
    while (true) {
        const p = if (ml.active()) continuation_prompt else prompt;
        const line = editor.read_line(p) orelse return 0; // EOF / Ctrl-D
        if (hist_path) |hp| append_history(io, hp, line); // crash-safe: record before eval
        if (ml.feed(init, engine, line, "\r\n", editor.color)) return 0;
    }
}

fn install_signal_handlers() void {
    const act = std.posix.Sigaction{
        .handler = .{ .handler = on_signal },
        .mask = std.posix.sigemptyset(),
        .flags = 0,
    };
    std.posix.sigaction(.HUP, &act, null);
    std.posix.sigaction(.TERM, &act, null);
    std.posix.sigaction(.QUIT, &act, null);
}

// Resolves the history file path (arena-owned, process-lived): the
// TALAS_REPL_HISTORY override, else $HOME/.talas_repl_history. Null if neither.
fn history_path(init: std.process.Init) ?[]const u8 {
    if (init.environ_map.get(history_env)) |p| {
        if (p.len > 0) return p;
    }
    const home = init.environ_map.get("HOME") orelse return null;
    if (home.len == 0) return null;
    const arena = init.arena.allocator();
    return std.fmt.allocPrint(arena, "{s}/{s}", .{ home, history_basename }) catch null;
}

// Loads the history file into the editor at startup. Best-effort: a missing or
// unreadable file is fine. The whole-file read is bounded, and the editor's
// push_history re-caps each line, so a hostile file cannot blow the buffers.
fn load_history_file(init: std.process.Init, path: []const u8, editor: *LineEditor) void {
    const cwd = std.Io.Dir.cwd();
    const limit: std.Io.Limit = .limited(history_bytes_max);
    const data = cwd.readFileAlloc(init.io, path, init.gpa, limit) catch return;
    defer init.gpa.free(data);
    assert(data.len <= history_bytes_max);
    editor.load_history_lines(data);
}

// Appends a typed line to the history file BEFORE it is evaluated, so a crash
// mid-eval still records what was typed. Best-effort: any error is skipped, and
// the open+stat+write is non-atomic, so two REPLs sharing a file may interleave a
// line - benign for a personal history.
fn append_history(io: std.Io, path: []const u8, line: []const u8) void {
    if (line.len == 0) return;
    var file = std.Io.Dir.cwd().createFile(io, path, .{ .truncate = false }) catch return;
    defer file.close(io);
    const end = (file.stat(io) catch return).size;
    file.writePositionalAll(io, line, end) catch return;
    file.writePositionalAll(io, "\n", end + line.len) catch {};
}

// --- shared per-line evaluation ---

// Accumulates typed lines into one source until it is complete. A line that
// parses to error.UnexpectedEof (an open bracket, a trailing operator) is held
// for the next line; anything else runs/reports and resets. A dot-command is
// honored only on a fresh line, never mid-continuation.
const Multiline = struct {
    buf: [repl_multiline_bytes_max]u8 = undefined,
    len: usize = 0,
    lines: u32 = 0,
    // The .cost meter toggle, persisting across lines in one session (default off,
    // so the common loop adds no measurement work).
    cost: bool = false,

    fn active(self: *const Multiline) bool {
        return self.len > 0;
    }

    fn reset(self: *Multiline) void {
        self.len = 0;
        self.lines = 0;
    }

    // Feeds one typed line; returns true to exit the REPL (only via .exit).
    fn feed(
        self: *Multiline,
        init: std.process.Init,
        engine: *talas.Engine,
        line: []const u8,
        nl: []const u8,
        color: bool,
    ) bool {
        const io = init.io;
        assert(self.len <= repl_multiline_bytes_max); // the buffer never exceeds the cap
        if (!self.active()) {
            if (line.len == 0) return false; // empty fresh line: nothing to do
            if (line[0] == '.') {
                // A dot-command that returns a code wants to exit (only .exit does).
                if (handle_dot(init, engine, line, nl, &self.cost)) |_| return true;
                return false;
            }
        }
        if (!self.append(io, line, nl)) return false; // capped: reported + reset
        const gc_before = engine.gc_object_count();
        engine.run(self.buf[0..self.len]) catch |err| {
            if (err == error.UnexpectedEof) return false; // incomplete: keep reading
            report(io, engine, nl);
            engine.run_pending_jobs() catch {}; // clear the queue for the next entry
            self.reset();
            return false;
        };
        engine.run_pending_jobs() catch {
            report(io, engine, nl);
            self.reset();
            return false;
        };
        print_console(io, engine, nl);
        echo_completion(io, engine, nl, color);
        engine.bind_completion() catch {}; // best-effort `_`; an OOM just skips it
        if (self.cost) print_cost(io, engine, gc_before, nl);
        self.reset();
        return false;
    }

    fn append(self: *Multiline, io: std.Io, line: []const u8, nl: []const u8) bool {
        if (self.lines >= repl_continuation_max or
            self.len + line.len + 1 > repl_multiline_bytes_max)
        {
            const e = std.Io.File.stderr();
            write(io, e, "talas: input too long");
            write(io, e, nl);
            self.reset();
            return false;
        }
        @memcpy(self.buf[self.len..][0..line.len], line);
        self.len += line.len;
        self.buf[self.len] = '\n';
        self.len += 1;
        self.lines += 1;
        assert(self.len <= repl_multiline_bytes_max);
        assert(self.lines <= repl_continuation_max);
        return true;
    }
};

// A REPL meta-command, dispatched instead of evaluated. Returns an exit code only
// for .exit; every other command returns null (keep looping).
fn handle_dot(
    init: std.process.Init,
    engine: *talas.Engine,
    line: []const u8,
    nl: []const u8,
    cost: *bool,
) ?u8 {
    const io = init.io;
    const out = std.Io.File.stdout();
    const sp = std.mem.indexOfScalar(u8, line, ' ');
    const cmd = if (sp) |i| line[0..i] else line;
    const arg = if (sp) |i| std.mem.trim(u8, line[i + 1 ..], " ") else "";
    if (eql(cmd, ".exit")) return 0;
    if (eql(cmd, ".cost")) {
        cost.* = !cost.*;
        write(io, out, if (cost.*) "cost meter on" else "cost meter off");
        write(io, out, nl);
        return null;
    }
    if (eql(cmd, ".help")) {
        write(io, out, help_text);
        return null;
    }
    if (eql(cmd, ".clear")) {
        write(io, out, "\x1b[2J\x1b[H");
        write(io, out, banner);
        return null;
    }
    if (eql(cmd, ".load")) {
        load_file(init, engine, arg, nl);
        return null;
    }
    if (eql(cmd, ".tokens")) {
        print_tokens(io, arg, nl);
        return null;
    }
    const e = std.Io.File.stderr();
    write(io, e, "unknown command (try .help)");
    write(io, e, nl);
    return null;
}

// The engine x-ray: print the lexer's own token kind and source slice for each
// token in EXPR, riding the same span pass the highlighter uses.
fn print_tokens(io: std.Io, source: []const u8, nl: []const u8) void {
    const out = std.Io.File.stdout();
    var spans: [tokens_span_max]talas.Span = undefined;
    const n = talas.tokenize_spans(source, &spans);
    assert(n <= tokens_span_max);
    for (spans[0..n]) |s| {
        write(io, out, @tagName(s.kind));
        write(io, out, "  ");
        write(io, out, source[s.start .. s.start + s.len]);
        write(io, out, nl);
    }
}

fn load_file(init: std.process.Init, engine: *talas.Engine, path: []const u8, nl: []const u8) void {
    const io = init.io;
    const e = std.Io.File.stderr();
    if (path.len == 0) {
        write(io, e, "usage: .load <file>");
        write(io, e, nl);
        return;
    }
    const src = std.Io.Dir.cwd().readFileAlloc(io, path, init.gpa, .limited(1 << 20)) catch {
        write(io, e, "cannot read ");
        write(io, e, path);
        write(io, e, nl);
        return;
    };
    defer init.gpa.free(src);
    run_and_print(init, engine, src, nl);
}

// The flat drain shared by a typed line and .load: run, drain microtasks once,
// then print the console tail (or the error).
fn run_and_print(
    init: std.process.Init,
    engine: *talas.Engine,
    src: []const u8,
    nl: []const u8,
) void {
    const io = init.io;
    engine.run(src) catch {
        report(io, engine, nl);
        engine.run_pending_jobs() catch {}; // clear the queue for the next line
        return;
    };
    engine.run_pending_jobs() catch {
        report(io, engine, nl);
        return;
    };
    print_console(io, engine, nl);
}

fn print_console(io: std.Io, engine: *talas.Engine, nl: []const u8) void {
    const out = std.Io.File.stdout();
    for (engine.console.items) |item| {
        write(io, out, item);
        write(io, out, nl);
    }
}

// SGR for the dimmed `undefined` echo; both are plain bytes, safe on every target.
const sgr_dim = "\x1b[2m";
const sgr_reset = "\x1b[0m";

// Echo the run's completion value as the REPL result line, after the console
// tail. The engine's bounded inspector renders it (quoted strings, bracketed
// arrays - never a coercion); an undefined result is dimmed when color is on.
fn echo_completion(io: std.Io, engine: *talas.Engine, nl: []const u8, color: bool) void {
    const out = std.Io.File.stdout();
    var buf: [talas.inspect_bytes_max]u8 = undefined;
    const v = engine.completion();
    const n = talas.render(&buf, v);
    assert(n <= buf.len);
    if (color and v.is(.undef)) {
        write(io, out, sgr_dim);
        write(io, out, buf[0..n]);
        write(io, out, sgr_reset);
    } else {
        write(io, out, buf[0..n]);
    }
    write(io, out, nl);
}

// The per-line resource meter (the .cost dot-command): deterministic fuel as the
// headline, the run's scratch bytes, and the net live GC-object delta this line
// produced. Off by default; a thin formatted print, no allocation.
fn print_cost(io: std.Io, engine: *talas.Engine, gc_before: u32, nl: []const u8) void {
    const out = std.Io.File.stdout();
    const gc_delta = @as(i64, engine.gc_object_count()) - @as(i64, gc_before);
    var buf: [128]u8 = undefined;
    const text = std.fmt.bufPrint(&buf, "cost: fuel={d} scratch={d} B gc={d}", .{
        engine.fuel_used(), engine.scratch_used, gc_delta,
    }) catch return;
    write(io, out, text);
    write(io, out, nl);
}

fn report(io: std.Io, engine: *talas.Engine, nl: []const u8) void {
    const e = std.Io.File.stderr();
    write(io, e, "talas: ");
    write(io, e, engine.err_message orelse "error");
    write(io, e, nl);
}

fn write(io: std.Io, file: std.Io.File, bytes: []const u8) void {
    file.writeStreamingAll(io, bytes) catch {};
}

fn eql(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}
