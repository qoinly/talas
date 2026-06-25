//! Demo harness exercised by `zig build run`. Shows the public facade: build an
//! engine, register a native, run a script, read back the console output.

const std = @import("std");
const talas = @import("talas");

const demo_script =
    \\var nums = [3, 4, 5];
    \\var total = sum(nums[0], nums[1], nums[2]);
    \\console.log("total is " + total);
;

fn native_sum(ctx: *anyopaque, args: []const talas.Value) talas.Value {
    _ = ctx;
    var total: f64 = 0;
    for (args) |arg| {
        if (arg == .number) total += arg.number;
    }
    return .{ .number = total };
}

pub fn main(init: std.process.Init) !void {
    _ = init;

    var gpa_state = std.heap.DebugAllocator(.{}){};
    defer _ = gpa_state.deinit();
    const gpa = gpa_state.allocator();

    var engine = try talas.Engine.init(gpa);
    defer engine.deinit();
    try engine.define_native("sum", &native_sum);

    engine.run(demo_script) catch |err| {
        std.debug.print("script error: {s}: {s}\n", .{
            @errorName(err),
            engine.err_message orelse "",
        });
        return;
    };

    for (engine.console.items) |line| std.debug.print("{s}\n", .{line});
}
