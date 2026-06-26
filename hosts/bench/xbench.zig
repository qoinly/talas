//! Cross-engine bench runner: runs the shared script once and prints its console
//! output, so an external timer (hyperfine) can measure a compiled binary the
//! same way it measures the other engines.

const std = @import("std");
const Engine = @import("talas").Engine;
const register_console = @import("talas").register_console;

const script = @embedFile("xbench_script.js");

pub fn main(init: std.process.Init) !void {
    _ = init;
    const gpa = std.heap.page_allocator;
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    try register_console(&engine);
    engine.run(script) catch |err| {
        std.debug.print("error: {s}\n", .{@errorName(err)});
        return;
    };
    for (engine.console.items) |line| {
        std.debug.print("{s}\n", .{line});
    }
}
