//! The `console` host global (console.log). The capture buffer lives on the engine; the
//! native appends to it through the Host context. Opt-in, like every host global.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

/// console.log: coerce each argument to a string, join with spaces, and append
/// the line to the captured console output. The line is owned by the persistent
/// allocator so it survives the per-run arena reset; the coercions use a call-local arena on
/// it, freed on return, so a long-running script's logging costs no run-arena space.
pub fn console_log(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    var temp = std.heap.ArenaAllocator.init(host.persist);
    defer temp.deinit();
    const a = temp.allocator();
    var line: std.ArrayList(u8) = .empty;
    for (args, 0..) |arg, i| {
        if (i > 0) line.append(a, ' ') catch return Value.undef;
        const text = value.to_string(a, arg) catch return Value.undef;
        line.appendSlice(a, text) catch return Value.undef;
    }
    const kept = bounded_line(host, a, line.items) orelse return Value.undef;
    const owned = host.persist.dupe(u8, kept) catch return Value.undef;
    host.console.append(host.persist, owned) catch {
        host.persist.free(owned);
        return Value.undef;
    };
    return Value.undef;
}

// The line as the run's console budget lets it be kept: a line over the per-line bound keeps
// its head and a note of what was cut; once the run's bound is reached, one marker line is
// kept and nothing after it (null). `temp` holds a cut line's text for the call.
fn bounded_line(host: *Host, temp: std.mem.Allocator, line: []const u8) ?[]const u8 {
    const budget = host.console_budget orelse return line;
    if (budget.full) return null;
    var kept = line;
    if (kept.len > budget.line_max) {
        kept = std.fmt.allocPrint(temp, "{s}... [truncated {d} bytes]", .{
            line[0..budget.line_max],
            line.len - budget.line_max,
        }) catch return null;
    }
    if (budget.used + kept.len > budget.max) {
        budget.full = true;
        return "... [console output truncated: this run logged more than its limit]";
    }
    budget.used += kept.len;
    return kept;
}

/// Builds the persistent console object (`console.log`) on the GC heap. The
/// engine holds one reference across runs and drops it at teardown.
pub fn build_console(heap: *gc.Heap) gc.Error!*Object {
    const console_obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(console_obj));
    try console_obj.set_named(heap, "log", Value.from_native(&console_log));
    assert(console_obj.shape.prop_count == 1);
    return console_obj;
}

/// Registers the `console` global (console.log appends to the engine's capture
/// buffer). Opt-in, like every host global.
pub fn register_console(globals: *Globals, heap: *gc.Heap) !void {
    const console = try build_console(heap);
    try host_iface.define_global(globals, heap, "console", Value.ref(console));
}
