//! The host surface: a registry of named globals the VM resolves, the Host context handed
//! to every native, and the narrow registration helpers the built-in registrars share. The
//! actual built-ins (console, Math, Object, Array, String, Number, JSON) live in
//! src/builtins/ and import this file as their contract. No embedding-specific bindings are
//! built in; the embedder registers its own.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const job = @import("job.zig");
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
    // Host-injected wall-clock in milliseconds since the Unix epoch, read by Date.now (the
    // engine never calls the OS clock - that would break determinism + the sandbox wedge).
    // Default 0 (the epoch); a host that wants real time sets it via Engine.set_time.
    time_ms: i64 = 0,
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

    /// Re-enter the active backend to invoke `callee` with `args` - the VM re-entry a
    /// callback built-in (Array.prototype.map/forEach/...) drives. Routes to the register VM
    /// when a register-backend run set vm_reg, else the stack VM (vm is set whenever a stack
    /// run is live). `args` are BORROWED (call_value dups what it keeps); the returned Value
    /// is OWNED by the caller. An error (a thrown callback, OOM, a non-callable callee)
    /// propagates; the thrown value was already released at the call_value boundary.
    pub fn call_value(self: *Host, callee: Value, args: []const Value) !Value {
        if (self.vm_reg) |vr| return vr.call_value(callee, args);
        return self.vm.call_value(callee, args);
    }

    /// Like call_value, but binds an EXPLICIT `this` into the callee's frame (the
    /// Function.prototype.call/apply/bind re-entry) instead of undefined. `this_val` and `args`
    /// are BORROWED (call_with_this dups what it keeps, exactly as call_value does); the returned
    /// Value is OWNED by the caller. A thrown callee / OOM / non-callable callee propagates.
    pub fn call_with_this(self: *Host, callee: Value, this_val: Value, args: []const Value) !Value {
        if (self.vm_reg) |vr| return vr.call_with_this(callee, this_val, args);
        return self.vm.call_with_this(callee, this_val, args);
    }
};

// ---- the built-in registration surface ----
// A built-in registrar takes only the narrow pieces it needs - the global registry and the
// GC heap - never the whole Engine, so a built-in file never imports engine.zig (the engine
// imports the built-ins, so the reverse edge would be an import cycle). heap.gpa is the
// engine's persistent allocator, which owns the duped global name.

/// Bind `name` to `v` in the global registry (the value's ref transfers in; a prior binding
/// is dropped, and `v` is dropped on the allocation-failure path).
pub fn define_global(globals: *Globals, heap: *gc.Heap, name: []const u8, v: Value) !void {
    try globals.set(heap.gpa, heap, name, v);
}

/// Bind `name` to a native-function global.
pub fn define_native(
    globals: *Globals,
    heap: *gc.Heap,
    name: []const u8,
    function: NativeFn,
) !void {
    try define_global(globals, heap, name, Value.from_native(function));
}

/// Install `p` as kind `k`'s intrinsic prototype, dropping any prior occupant (a re-register
/// replaces rather than leaks). heap.kind_proto OWNS the stored ref (dropped at deinit).
pub fn set_kind_proto(heap: *gc.Heap, k: value.Kind, p: *Object) void {
    const slot = &heap.kind_proto[@intFromEnum(k)];
    if (slot.*) |old| gc.drop(heap, Value.ref(old));
    slot.* = p;
}
