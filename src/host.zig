//! The host surface: a registry of named globals the VM resolves, plus a
//! minimal console used by tests. Native functions register under a global name
//! and receive the Host as their opaque context. No embedding-specific bindings
//! are built in; the embedder registers its own.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const job = @import("job.zig");
const limits = @import("limits.zig");
const Vm = @import("vm.zig").Vm;

const Value = value.Value;
const Object = value.Object;

pub const NativeFn = value.NativeFn;

pub const Host = struct {
    globals: *std.StringHashMapUnmanaged(Value),
    console: *std.ArrayList([]const u8),
    heap: *gc.Heap,
    jobs: *job.Queue,
    persist: std.mem.Allocator,
    arena: std.mem.Allocator,
    vm: *Vm = undefined,

    pub fn global(self: *const Host, name: []const u8) ?Value {
        assert(name.len > 0);
        return self.globals.get(name);
    }

    /// Stores `v` under a global name (a top-level `var` or assignment). The
    /// engine owns a persistent copy of the name; the value's ref is transferred
    /// in, the previous value (if any) is dropped, and `v` is dropped on the
    /// allocation-failure paths so ownership never leaks.
    pub fn set_global(self: *Host, name: []const u8, v: Value) !void {
        assert(name.len > 0);
        const gop = self.globals.getOrPut(self.persist, name) catch |err| {
            gc.drop(self.heap, v);
            return err;
        };
        if (gop.found_existing) {
            gc.drop(self.heap, gop.value_ptr.*);
            gop.value_ptr.* = v;
            return;
        }
        const owned = self.persist.dupe(u8, name) catch |err| {
            _ = self.globals.remove(name);
            gc.drop(self.heap, v);
            return err;
        };
        gop.key_ptr.* = owned;
        gop.value_ptr.* = v;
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

/// Builds the persistent console object (`console.log`) on the GC heap. The
/// engine holds one reference across runs and drops it at teardown.
pub fn build_console(heap: *gc.Heap) gc.Error!*Object {
    const console_obj = try value.new_object(heap);
    errdefer gc.drop(heap, .{ .object = console_obj });
    try console_obj.set(heap.gpa, "log", .{ .native = &console_log });
    assert(console_obj.props.count() == 1);
    return console_obj;
}
