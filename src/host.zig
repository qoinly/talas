//! The host surface: a registry of named globals the VM resolves, plus a
//! minimal console used by tests. Native functions register under a global name
//! and receive the Host as their opaque context. No embedding-specific bindings
//! are built in; the embedder registers its own.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const job = @import("job.zig");
const json = @import("json.zig");
const limits = @import("limits.zig");
const Vm = @import("vm.zig").Vm;
const VmReg = @import("vm_reg.zig").VmReg;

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
    // The active stack VM, set when a stack-backend run drives this host; a native that
    // re-enters the VM (call_value / resume_coroutine) uses it.
    vm: *Vm = undefined,
    // The active register VM, set ONLY by a register-backend run (run_register and the
    // register coroutine job-drain), else null. A re-entrant native checks this first to
    // route to the register VM; the stack path leaves it null and uses `vm`.
    vm_reg: ?*VmReg = null,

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
pub fn console_log(ctx: *anyopaque, _: Value, args: []const Value) Value {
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

fn math_floor(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@floor(math_arg(args, 0)));
}
fn math_ceil(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@ceil(math_arg(args, 0)));
}
fn math_round(_: *anyopaque, _: Value, args: []const Value) Value {
    // JS rounds a .5 toward +Infinity (floor(x + 0.5)), unlike @round which rounds
    // half away from zero.
    return Value.num(@floor(math_arg(args, 0) + 0.5));
}
fn math_abs(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@abs(math_arg(args, 0)));
}
fn math_sqrt(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@sqrt(math_arg(args, 0)));
}
fn math_pow(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.pow(f64, math_arg(args, 0), math_arg(args, 1)));
}

// Math.min()/max() are variadic; with no argument they are +/-Infinity, and any
// NaN argument makes the result NaN.
fn math_min(_: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    var m: f64 = std.math.inf(f64);
    for (args) |a| {
        const x = value.to_number(a);
        if (std.math.isNan(x)) return Value.num(std.math.nan(f64));
        if (x < m) m = x;
    }
    return Value.num(m);
}
fn math_max(_: *anyopaque, _: Value, args: []const Value) Value {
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

// ---- intrinsic prototypes (opt-in, like console/Math) ----
// Each method borrows `this` (the VM owns and drops the receiver). A method that keeps
// or returns a reference dups/transfers it; a fresh result is a new owned reference.

fn object_has_own(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object) or args.len < 1 or !args[0].is(.string)) return Value.from_bool(false);
    // lookup (not intern): a never-seen key is a property of no object, and an
    // adversarial computed key must not grow the atom table.
    const key = host.heap.atoms.lookup(args[0].as(value.String).bytes) orelse
        return Value.from_bool(false);
    return Value.from_bool(this.as(Object).shape.find_slot(key) != null);
}

fn object_to_string(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const s = value.new_string(host.heap, "[object Object]") catch return Value.undef;
    return Value.ref(s);
}

pub fn build_object_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "hasOwnProperty", Value.from_native(&object_has_own));
    try p.set_named(heap, "toString", Value.from_native(&object_to_string));
    assert(p.shape.prop_count == 2);
    return p;
}

fn array_push(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(value.Array);
    const old = arr.items.len;
    if (old + args.len > limits.array_len_max) return Value.undef;
    // Array items are not GC-charged (new_array/free_cell bill only the cell), so the
    // realloc must not account either.
    const grown = host.heap.gpa.realloc(arr.items, old + args.len) catch return Value.undef;
    arr.items = grown;
    for (args, 0..) |a, i| {
        gc.dup(a); // the array's new slot owns its own ref
        grown[old + i] = a;
    }
    return Value.num(@floatFromInt(arr.items.len));
}

fn array_pop(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(value.Array);
    if (arr.items.len == 0) return Value.undef;
    const n = arr.items.len - 1;
    const last = arr.items[n]; // its ref transfers out to the caller
    arr.items[n] = Value.undef; // remove it from the array first, so no slot still owns it
    // Shrink to fit (a shrink realloc keeps the live length exact for free_cell). If the
    // allocator declines - which std allocators never do for a shrink - the array keeps
    // its length with a trailing undef, which is memory-safe (the popped ref is out).
    if (host.heap.gpa.realloc(arr.items, n)) |shrunk| arr.items = shrunk else |_| {}
    return last;
}

pub fn build_array_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "push", Value.from_native(&array_push));
    try p.set_named(heap, "pop", Value.from_native(&array_pop));
    assert(p.shape.prop_count == 2);
    return p;
}

fn string_to_upper(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.string)) return Value.undef;
    const src = this.as(value.String).bytes;
    const buf = host.arena.alloc(u8, src.len) catch return Value.undef; // scratch
    for (src, 0..) |c, i| buf[i] = std.ascii.toUpper(c);
    const s = value.new_string(host.heap, buf) catch return Value.undef; // copies to the heap
    return Value.ref(s);
}

fn string_char_at(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.string)) return Value.undef;
    const bytes = this.as(value.String).bytes;
    const idx = if (args.len > 0) value.to_number(args[0]) else 0;
    const in_range = idx >= 0 and @floor(idx) == idx and idx < @as(f64, @floatFromInt(bytes.len));
    const slice: []const u8 = if (in_range) bytes[@intFromFloat(idx)..][0..1] else "";
    const s = value.new_string(host.heap, slice) catch return Value.undef;
    return Value.ref(s);
}

fn string_index_of(_: *anyopaque, this: Value, args: []const Value) Value {
    if (!this.is(.string) or args.len < 1 or !args[0].is(.string)) return Value.num(-1);
    const pos = std.mem.indexOf(u8, this.as(value.String).bytes, args[0].as(value.String).bytes);
    return Value.num(if (pos) |p| @floatFromInt(p) else -1);
}

pub fn build_string_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "toUpperCase", Value.from_native(&string_to_upper));
    try p.set_named(heap, "charAt", Value.from_native(&string_char_at));
    try p.set_named(heap, "indexOf", Value.from_native(&string_index_of));
    assert(p.shape.prop_count == 3);
    return p;
}

// ---- the String() and JSON stdlib globals (opt-in, like Math) ----

/// The `String` global called as a plain function (this is undefined): String(x) coerces x
/// to a primitive string. With no argument it is the empty string. The arguments are
/// BORROWED (the VM drops them), so the already-a-string fast path DUPs rather than reallocs;
/// every other value coerces through value.to_string into a fresh owned heap string. (This
/// does not invoke a user toString - an object becomes "[object Object]".)
pub fn js_string(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len == 0) {
        const s = value.new_string(host.heap, "") catch return Value.undef;
        return Value.ref(s);
    }
    if (args[0].is(.string)) {
        gc.dup(args[0]); // the borrowed arg's ref is dropped by the VM; own a copy to return
        return args[0];
    }
    const text = value.to_string(host.arena, args[0]) catch return Value.undef; // arena scratch
    const s = value.new_string(host.heap, text) catch return Value.undef; // a fresh owned rc1
    return Value.ref(s);
}

/// JSON.stringify(x): the JSON text of x as a fresh heap string. A top-level undefined or
/// function has no JSON form and yields undefined (NOT a string), matching the spec; every
/// other value serializes via json.stringify (arena bytes, no retained reference).
pub fn json_stringify(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const v: Value = if (args.len > 0) args[0] else Value.undef;
    if (v.is(.undef) or v.is(.native) or v.is(.closure)) return Value.undef;
    const text = json.stringify(host.arena, &host.heap.atoms, v) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

/// JSON.parse(s): the value tree of the JSON text s, via the audited json.parse. A non-string
/// argument or malformed text yields undefined.
pub fn json_parse(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.string)) return Value.undef;
    return json.parse(host.heap, host.arena, args[0].as(value.String).bytes) catch Value.undef;
}

/// Builds the `JSON` namespace object (stringify/parse) on the GC heap, like Math: native
/// functions under named properties, no prototype model.
pub fn build_json(heap: *gc.Heap) gc.Error!*Object {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    try obj.set_named(heap, "stringify", Value.from_native(&json_stringify));
    try obj.set_named(heap, "parse", Value.from_native(&json_parse));
    assert(obj.shape.prop_count == 2);
    return obj;
}
