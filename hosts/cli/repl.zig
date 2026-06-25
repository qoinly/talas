//! Line-buffered single-line REPL: the portable fallback that runs on every
//! target, including the no-tty wasm and windows builds. One persistent engine
//! across lines, so globals and the heap accumulate (run resets only the scratch
//! arena and the console). Multiline needs an engine incomplete-input signal, so
//! there is no brace scanner here.

const std = @import("std");
const talas = @import("talas");

const prompt = "talas> ";
// A line longer than this is reported, not run - the reader buffer bounds it.
const line_max = 4096;

/// Reads a line, runs it, prints the console tail; EOF exits. Each iteration
/// consumes a line or reaches EOF, so the read loop always makes progress.
pub fn run(init: std.process.Init) u8 {
    const io = init.io;
    const out = std.Io.File.stdout();
    var engine = talas.Engine.init(init.gpa) catch {
        write(io, std.Io.File.stderr(), "talas: out of memory\n");
        return 1;
    };
    defer engine.deinit();

    var buf: [line_max]u8 = undefined;
    var fr = std.Io.File.stdin().reader(io, &buf);

    while (true) {
        write(io, out, prompt);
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
        if (line.len == 0) continue; // a blank line; EOF is the null case above
        engine.run(line) catch {
            report(io, &engine);
            engine.run_pending_jobs() catch {}; // clear the queue for the next line
            continue;
        };
        engine.run_pending_jobs() catch {
            report(io, &engine);
            continue;
        };
        print_console(io, &engine);
    }
}

fn write(io: std.Io, file: std.Io.File, bytes: []const u8) void {
    file.writeStreamingAll(io, bytes) catch {};
}

fn print_console(io: std.Io, engine: *talas.Engine) void {
    const out = std.Io.File.stdout();
    for (engine.console.items) |line| {
        write(io, out, line);
        write(io, out, "\n");
    }
}

fn report(io: std.Io, engine: *talas.Engine) void {
    const e = std.Io.File.stderr();
    write(io, e, "talas: ");
    write(io, e, engine.err_message orelse "error");
    write(io, e, "\n");
}
