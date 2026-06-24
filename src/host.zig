//! The host surface: a registry of named globals the VM resolves, plus a
//! minimal console used by tests. Native functions register under a global name
//! and receive the Host as their opaque context. No embedding-specific bindings
//! are built in; the embedder registers its own.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const limits = @import("limits.zig");
const Vm = @import("vm.zig").Vm;

const Value = value.Value;
const Object = value.Object;

pub const NativeFn = value.NativeFn;

pub const Host = struct {
    globals: *const std.StringHashMapUnmanaged(Value),
    console: *std.ArrayList([]const u8),
    persist: std.mem.Allocator,
    arena: std.mem.Allocator,
    vm: *Vm = undefined,

    pub fn global(self: *const Host, name: []const u8) ?Value {
        assert(name.len > 0);
        return self.globals.get(name);
    }
};

/// console.log: coerce each argument to a string, join with spaces, and append
/// the line to the captured console output. The line is owned by the persistent
/// allocator so it survives the per-run arena reset.
pub fn console_log(ctx: *anyopaque, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    var line: std.ArrayList(u8) = .empty;
    for (args, 0..) |arg, i| {
        if (i > 0) line.append(host.arena, ' ') catch return .undef;
        const text = value.to_string(host.arena, arg) catch return .undef;
        line.appendSlice(host.arena, text) catch return .undef;
    }
    const owned = host.persist.dupe(u8, line.items) catch return .undef;
    host.console.append(host.persist, owned) catch return .undef;
    return .undef;
}

/// Builds the console object (`console.log`) in a persistent allocator. The
/// engine registers it once and shares it across runs.
pub fn build_console(gpa: std.mem.Allocator) !*Object {
    const console_obj = try gpa.create(Object);
    console_obj.* = .{};
    try console_obj.set(gpa, "log", .{ .native = &console_log });
    assert(console_obj.props.count() == 1);
    return console_obj;
}

pub fn free_console(gpa: std.mem.Allocator, console_obj: *Object) void {
    assert(console_obj.props.count() == 1);
    console_obj.props.deinit(gpa);
    gpa.destroy(console_obj);
}
