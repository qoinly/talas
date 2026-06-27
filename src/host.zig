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

/// The persistent global registry. Names resolve to stable integer SLOTS, and the
/// values live in a flat slot-indexed array. A slot, once assigned, never moves or
/// is reused (the subset has no `delete`), so the VM caches the resolved slot per
/// access site (a global inline cache) and skips the name hash on the hot path.
pub const Globals = struct {
    slots: std.StringHashMapUnmanaged(u32) = .{},
    values: std.ArrayListUnmanaged(Value) = .empty,

    /// The value bound to `name`, or null if no global by that name exists.
    pub fn get(self: *const Globals, name: []const u8) ?Value {
        assert(name.len > 0);
        const s = self.slots.get(name) orelse return null;
        return self.values.items[s];
    }

    /// The stable slot for `name` (for an inline cache to resolve once), or null.
    pub fn slot(self: *const Globals, name: []const u8) ?u32 {
        assert(name.len > 0);
        return self.slots.get(name);
    }

    /// The value in slot `s`, the inline-cache fast path.
    pub fn at(self: *const Globals, s: u32) Value {
        assert(s < self.values.items.len);
        return self.values.items[s];
    }

    /// Resolves `name` to its slot, allocating a new one (value undefined) if it is
    /// absent; the registry owns a persistent copy of the name. On allocation
    /// failure the half-built entry is rolled back so the map keeps no borrowed key.
    pub fn intern(self: *Globals, persist: std.mem.Allocator, name: []const u8) !u32 {
        assert(name.len > 0);
        const gop = try self.slots.getOrPut(persist, name);
        if (gop.found_existing) return gop.value_ptr.*;
        const owned = persist.dupe(u8, name) catch |err| {
            _ = self.slots.remove(name);
            return err;
        };
        // The new slot is the current length; keep it below the inline cache's
        // unresolved sentinel (maxInt(u32)) so a slot never reads as "uncached".
        assert(self.values.items.len < std.math.maxInt(u32));
        self.values.append(persist, Value.undef) catch |err| {
            _ = self.slots.remove(name);
            persist.free(owned);
            return err;
        };
        gop.key_ptr.* = owned;
        gop.value_ptr.* = @intCast(self.values.items.len - 1);
        return gop.value_ptr.*;
    }

    /// Writes `v` into slot `s`, dropping the previous occupant (refcount-correct);
    /// `v`'s ref is transferred in. The inline-cache store fast path.
    pub fn set_at(self: *Globals, heap: *gc.Heap, s: u32, v: Value) void {
        assert(s < self.values.items.len);
        gc.drop(heap, self.values.items[s]);
        self.values.items[s] = v;
    }

    /// Resolve-or-create the slot for `name` and store `v` (transferring its ref);
    /// `v` is dropped on the allocation-failure path so ownership never leaks.
    pub fn set(
        self: *Globals,
        persist: std.mem.Allocator,
        heap: *gc.Heap,
        name: []const u8,
        v: Value,
    ) !void {
        const s = self.intern(persist, name) catch |err| {
            gc.drop(heap, v);
            return err;
        };
        self.set_at(heap, s, v);
    }

    pub fn deinit(self: *Globals, persist: std.mem.Allocator, heap: *gc.Heap) void {
        for (self.values.items) |v| gc.drop(heap, v);
        self.values.deinit(persist);
        var it = self.slots.iterator();
        while (it.next()) |entry| persist.free(entry.key_ptr.*);
        self.slots.deinit(persist);
    }
};

pub const Host = struct {
    globals: *Globals,
    console: *std.ArrayList([]const u8),
    heap: *gc.Heap,
    jobs: *job.Queue,
    persist: std.mem.Allocator,
    arena: std.mem.Allocator,
    vm: *Vm = undefined,

    pub fn global(self: *const Host, name: []const u8) ?Value {
        return self.globals.get(name);
    }

    /// Stores `v` under a global name (a top-level `var` or assignment, off the
    /// inline-cache path); see Globals.set for the ownership contract.
    pub fn set_global(self: *Host, name: []const u8, v: Value) !void {
        return self.globals.set(self.persist, self.heap, name, v);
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
        if (i > 0) line.append(host.arena, ' ') catch return Value.undef;
        const text = value.to_string(host.arena, arg) catch return Value.undef;
        line.appendSlice(host.arena, text) catch return Value.undef;
    }
    const owned = host.persist.dupe(u8, line.items) catch return Value.undef;
    host.console.append(host.persist, owned) catch return Value.undef;
    return Value.undef;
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

// The argument to a 1-ary Math native, coerced through JS ToNumber; a missing
// argument is undefined, which ToNumber maps to NaN.
fn math_arg(args: []const Value, i: usize) f64 {
    return value.to_number(if (i < args.len) args[i] else Value.undef);
}

fn math_floor(_: *anyopaque, args: []const Value) Value {
    return Value.num(@floor(math_arg(args, 0)));
}
fn math_ceil(_: *anyopaque, args: []const Value) Value {
    return Value.num(@ceil(math_arg(args, 0)));
}
fn math_round(_: *anyopaque, args: []const Value) Value {
    // JS rounds a .5 toward +Infinity (floor(x + 0.5)), unlike @round which rounds
    // half away from zero.
    return Value.num(@floor(math_arg(args, 0) + 0.5));
}
fn math_abs(_: *anyopaque, args: []const Value) Value {
    return Value.num(@abs(math_arg(args, 0)));
}
fn math_sqrt(_: *anyopaque, args: []const Value) Value {
    return Value.num(@sqrt(math_arg(args, 0)));
}
fn math_pow(_: *anyopaque, args: []const Value) Value {
    return Value.num(std.math.pow(f64, math_arg(args, 0), math_arg(args, 1)));
}

// Math.min()/max() are variadic; with no argument they are +/-Infinity, and any
// NaN argument makes the result NaN.
fn math_min(_: *anyopaque, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    var m: f64 = std.math.inf(f64);
    for (args) |a| {
        const x = value.to_number(a);
        if (std.math.isNan(x)) return Value.num(std.math.nan(f64));
        if (x < m) m = x;
    }
    return Value.num(m);
}
fn math_max(_: *anyopaque, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    var m: f64 = -std.math.inf(f64);
    for (args) |a| {
        const x = value.to_number(a);
        if (std.math.isNan(x)) return Value.num(std.math.nan(f64));
        if (x > m) m = x;
    }
    return Value.num(m);
}

/// Builds the `Math` namespace object (floor/ceil/round/abs/sqrt/pow/min/max) on the
/// GC heap, structurally like the console object: native functions under named
/// properties, no prototype model.
pub fn build_math(heap: *gc.Heap) gc.Error!*Object {
    const math = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(math));
    try math.set_named(heap, "floor", Value.from_native(&math_floor));
    try math.set_named(heap, "ceil", Value.from_native(&math_ceil));
    try math.set_named(heap, "round", Value.from_native(&math_round));
    try math.set_named(heap, "abs", Value.from_native(&math_abs));
    try math.set_named(heap, "sqrt", Value.from_native(&math_sqrt));
    try math.set_named(heap, "pow", Value.from_native(&math_pow));
    try math.set_named(heap, "min", Value.from_native(&math_min));
    try math.set_named(heap, "max", Value.from_native(&math_max));
    assert(math.shape.prop_count == 8);
    return math;
}
