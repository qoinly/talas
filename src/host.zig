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
const limits = @import("limits.zig");
const Vm = @import("vm.zig").Vm;
const VmReg = @import("vm_reg.zig").VmReg;

const Value = value.Value;
const Object = value.Object;

pub const NativeFn = value.NativeFn;

/// The persistent global registry. Names resolve to stable integer slots, and the
/// values live in a flat slot-indexed array. A slot, once assigned, never moves or
/// is reused, so the VM caches the resolved slot per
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

/// The console's output budget for one run: what has been kept and the bounds (see
/// limits.console_bytes_max). `full` is set once a line was dropped for want of room.
pub const ConsoleBudget = struct {
    used: usize = 0,
    max: usize = limits.console_bytes_max,
    line_max: usize = limits.console_line_bytes_max,
    full: bool = false,
};

pub const Host = struct {
    globals: *Globals,
    console: *std.ArrayList([]const u8),
    heap: *gc.Heap,
    jobs: *job.Queue,
    persist: std.mem.Allocator,
    arena: std.mem.Allocator,
    // Host-injected wall-clock in milliseconds since the Unix epoch, read by Date.now (the
    // engine never calls the OS clock: that would break determinism and the sandbox).
    // Default 0 (the epoch); a host that wants real time sets it via Engine.set_time.
    time_ms: i64 = 0,
    random_prng: *std.Random.DefaultPrng = undefined,
    random_seeded: bool = false,
    // The active stack VM, set when a stack-backend run drives this host; a native that
    // re-enters the VM (call_value / resume_coroutine) uses it.
    vm: *Vm = undefined,
    // The active register VM, set only by a register-backend run (run_register and the
    // register coroutine job-drain), else null. A re-entrant native checks this first to
    // route to the register VM; the stack path leaves it null and uses `vm`.
    vm_reg: ?*VmReg = null,
    // The stack VM's fuel, set when it runs (the register VM's is reached through vm_reg).
    stack_fuel: ?*u64 = null,
    // The native throw channel: a JS Error object a native staged with throw_error, .undef when
    // no native throw is in flight. Owned while set. A native that needs to throw stages the
    // matching Error here and returns Value.undef; the VM drains this after every native dispatch
    // (the call op's native/object arms, exec_new's construct handler, call_value/call_with_this)
    // and re-raises it as a catchable exception. Drained into the VM's pending_exception at the
    // dispatch loop (where the handler stack unwinds), or dropped at a teardown boundary.
    pending_error: Value = Value.undef,
    // Whether a throw is staged: the thrown value may itself be undefined.
    pending_set: bool = false,
    // The run scratch arena behind `arena`, for call-scoped reclaiming (scratch_mark /
    // scratch_trim); null when the host has no such arena (then both are no-ops).
    scratch: ?*std.heap.FixedBufferAllocator = null,
    // Set when an allocation from the scratch arena failed (the engine's mark); null on a bare
    // test host.
    scratch_exhausted: ?*bool = null,
    // The console output bounds for the run; null keeps every line whole (a bare test host).
    console_budget: ?*ConsoleBudget = null,
    // The native stack bound: the lowest frame address native recursion may reach (0 =
    // unchecked, a bare test host). The stack grows down.
    stack_floor: usize = 0,
    // The fuel a caught throw costs, and each frame its unwind pops (Engine.set_catch_fuel).
    catch_fuel: u64 = limits.fuel_per_throw,
    catch_frame_fuel: u64 = limits.fuel_per_unwound_frame,

    /// Whether native recursion went past the run's stack bound.
    pub inline fn stack_exceeded(self: *const Host) bool {
        return @frameAddress() < self.stack_floor;
    }

    /// The stack check a recursive native makes before going deeper: false with the
    /// RangeError staged once the run's native stack bound is reached.
    pub fn stack_ok(self: *Host) bool {
        if (!self.stack_exceeded()) return true;
        if (!self.pending_set) self.throw_error(.range_error, "Maximum call stack size exceeded");
        return false;
    }

    /// The scratch arena's current fill: what a native call (or a VM helper) starts from.
    pub inline fn scratch_mark(self: *const Host) usize {
        const fba = self.scratch orelse return 0;
        return fba.end_index;
    }

    /// Give back the scratch arena above `mark` once the work that started there is done: a
    /// native call's temporaries (its results are heap Values) or a VM helper's. `keep` is the
    /// VM's error message: one made inside the scope outlives it, so then nothing is given back.
    /// Scopes nest like a stack, so an outer scope's data below `mark` is never touched.
    pub inline fn scratch_trim(self: *const Host, mark: usize, keep: ?[]const u8) void {
        const fba = self.scratch orelse return;
        if (fba.end_index <= mark) return;
        if (keep) |k| {
            const base = @intFromPtr(fba.buffer.ptr);
            const p = @intFromPtr(k.ptr);
            if (p >= base + mark and p < base + fba.end_index) return;
        }
        fba.end_index = mark;
    }

    /// The message of the run limit behind an out-of-memory just met (a string past its length
    /// bound, the heap budget, or a spent scratch arena), clearing its mark; null when no limit
    /// was met (a real out-of-memory, which stays the run's fault).
    pub fn take_limit_message(self: *Host) ?[]const u8 {
        if (self.heap.take_refusal()) |msg| return msg;
        const ex = self.scratch_exhausted orelse return null;
        if (!ex.*) return null;
        ex.* = false;
        return "Out of memory: the scratch arena is spent";
    }

    /// After a native returns: a limit it met is the script's RangeError, whatever the native
    /// answered (unless it staged its own throw).
    pub inline fn settle_native_limits(self: *Host) void {
        // The common case, no limit met, is a few flag reads, inline after every native.
        const h = self.heap;
        const scratch_hit = if (self.scratch_exhausted) |ex| ex.* else false;
        if (!h.string_refused and !h.budget_refused and h.atoms.refused == null and
            h.count_refused == null and !scratch_hit) return;
        self.settle_native_limits_slow();
    }

    noinline fn settle_native_limits_slow(self: *Host) void {
        const msg = self.take_limit_message() orelse return;
        if (!self.pending_set) self.throw_error(.range_error, msg);
    }

    /// Charge a heavy native's work to the running VM's instruction budget (limits.native_work_*
    /// give the rates): the VM's next fuel check then ends a script that loops over big natives,
    /// as it ends one that loops over instructions.
    pub fn charge_work(self: *Host, units: u64) void {
        if (self.vm_reg) |vr| {
            vr.fuel -|= units;
        } else if (self.stack_fuel) |f| {
            f.* -|= units;
        }
    }

    pub fn global(self: *const Host, name: []const u8) ?Value {
        return self.globals.get(name);
    }

    /// The standard Error classes a native or the engine can mint and throw. Each names a
    /// registered global constructor; an embedder that did not register the Error built-ins
    /// cannot mint one (make_error returns null), so the matching engine fault stays fatal.
    pub const ErrorKind = enum {
        plain,
        type_error,
        range_error,
        reference_error,
        uri_error,

        /// The registered global constructor name minting consults.
        pub fn global_name(self: ErrorKind) []const u8 {
            return switch (self) {
                .plain => "Error",
                .type_error => "TypeError",
                .range_error => "RangeError",
                .reference_error => "ReferenceError",
                .uri_error => "URIError",
            };
        }

        /// The message used when a fault site supplied none.
        pub fn default_message(self: ErrorKind) []const u8 {
            return switch (self) {
                .plain => "error",
                .type_error => "type error",
                .range_error => "range error",
                .reference_error => "reference error",
                .uri_error => "URI malformed",
            };
        }
    };

    /// Mint a fresh JS Error object of `kind` carrying `msg`, by invoking the registered
    /// constructor's call handler (the same path `new TypeError(msg)` takes) so the instance has
    /// the right prototype, name, and message. The returned Value is owned by the caller. Null
    /// when the matching Error global is not registered (a sandboxed host) or the build failed
    /// (OOM): the caller then keeps the underlying engine error fatal. `msg` is borrowed; the
    /// instance copies it into its own `message` string.
    pub fn make_error(self: *Host, kind: ErrorKind, msg: []const u8) ?Value {
        // The error is built even at the heap budget (within its grace): it is often the report
        // of that very budget.
        const was = self.heap.budget_grace;
        self.heap.budget_grace = true;
        defer self.heap.budget_grace = was;
        const ctor = self.globals.get(kind.global_name()) orelse return null;
        if (!ctor.is(.object)) return null;
        const handler = value.object_call_handler(ctor.as(Object), &self.heap.atoms) orelse
            return null;
        const msg_str = value.new_string(self.heap, msg) catch return null;
        defer gc.drop(self.heap, Value.ref(msg_str)); // the handler borrows it; drop our ref
        const args = [_]Value{Value.ref(msg_str)};
        const ctx: *anyopaque = @ptrCast(self);
        const built = handler(ctx, Value.undef, &args);
        // The constructor never uses the throw channel; an undefined result means the build
        // failed (OOM), reported as a mint failure so no half-built object escapes.
        if (built.is(.undef)) return null;
        return built;
    }

    /// Mint a fresh JS string Value carrying `bytes` (copied into the heap), owned by the caller:
    /// the return value of a native builder that produces text (a hash, a uuid, an encoding). Null
    /// on OOM. The string counterpart to make_error.
    pub fn make_string(self: *Host, bytes: []const u8) ?Value {
        const s = value.new_string(self.heap, bytes) catch return null;
        return Value.ref(s);
    }

    /// Stage a JS Error of `kind` (`msg`) in the native throw channel, then the native returns
    /// Value.undef; the VM drains the channel and re-raises it as a catchable exception. A no-op
    /// throw (the channel stays clear) when the Error built-ins are not registered, so a sandboxed
    /// host degrades to an undefined result rather than a fabricated object.
    pub fn throw_error(self: *Host, kind: ErrorKind, msg: []const u8) void {
        assert(!self.pending_set); // one staged native throw at a time
        self.stage_error(self.make_error(kind, msg) orelse return);
    }

    /// Stage `v` (owned, any value, undefined included) as the native throw.
    pub fn stage_error(self: *Host, v: Value) void {
        assert(!self.pending_set); // one staged native throw at a time
        self.pending_error = v;
        self.pending_set = true;
    }

    /// Take the staged throw's value (owned), clearing the channel.
    pub fn take_error(self: *Host) Value {
        assert(self.pending_set);
        const v = self.pending_error;
        self.pending_error = Value.undef;
        self.pending_set = false;
        return v;
    }

    /// Drop and clear a staged native throw abandoned at a teardown boundary (a job handler
    /// native that threw, with no enclosing dispatch frame to drain the channel). A no-op when
    /// the channel is already clear.
    pub fn drop_pending_error(self: *Host) void {
        gc.drop(self.heap, self.pending_error);
        self.pending_error = Value.undef;
        self.pending_set = false;
    }

    /// Stores `v` under a global name (a top-level `var` or assignment, off the
    /// inline-cache path); see Globals.set for the ownership contract.
    pub fn set_global(self: *Host, name: []const u8, v: Value) !void {
        return self.globals.set(self.persist, self.heap, name, v);
    }

    /// Re-enter the active backend to invoke `callee` with `args`: the VM re-entry a
    /// callback built-in (Array.prototype.map/forEach/...) drives. Routes to the register VM
    /// when a register-backend run set vm_reg, else the stack VM (vm is set whenever a stack
    /// run is live). `args` are borrowed (call_value dups what it keeps); the returned Value
    /// is owned by the caller. An error (a thrown callback, OOM, a non-callable callee)
    /// propagates; the thrown value was already released at the call_value boundary.
    pub fn call_value(self: *Host, callee: Value, args: []const Value) !Value {
        return self.call_with_this(callee, Value.undef, args);
    }

    /// The outcome of one generator resume, backend-neutral (both VMs declare the
    /// identical pair). `value` is owned by the caller.
    pub const ResumeOutcome = struct { value: Value, done: bool };

    /// Resume a suspended generator coroutine on the active backend, `send`
    /// becoming the suspending yield's value (the resume consumes it). A throw
    /// out of the body is staged like every re-entrant surface and propagates.
    pub fn resume_generator(self: *Host, coro: *value.Coroutine, send: Value) !ResumeOutcome {
        if (!self.stack_ok()) return error.Thrown;
        if (self.vm_reg) |vr| {
            const r = vr.resume_coroutine(coro, send) catch |e| {
                self.stage_thrown(e);
                return e;
            };
            return .{ .value = r.value, .done = r.done };
        }
        const r = self.vm.resume_coroutine(coro, send) catch |e| {
            self.stage_thrown(e);
            return e;
        };
        return .{ .value = r.value, .done = r.done };
    }

    /// Throw `thrown` (consumed) into a generator suspended at a yield, on the register
    /// backend: a try open at that yield catches it or runs its finally, as the spec's
    /// generator.throw() does. False when the active backend has no throw resume (the stack VM),
    /// and then nothing is consumed.
    pub fn throw_generator(self: *Host, coro: *value.Coroutine, thrown: Value) !?ResumeOutcome {
        const vr = self.vm_reg orelse return null;
        if (!self.stack_ok()) {
            gc.drop(self.heap, thrown);
            return error.Thrown;
        }
        const r = vr.resume_coroutine_throw(coro, thrown) catch |e| {
            self.stage_thrown(e);
            return e;
        };
        return .{ .value = r.value, .done = r.done };
    }

    /// Like call_value, but binds an explicit `this` into the callee's frame (the
    /// Function.prototype.call/apply/bind re-entry) instead of undefined. `this_val` and `args`
    /// are borrowed; the returned Value is owned by the caller. A throw out of the callee is staged
    /// on the native channel with its value (see stage_thrown), so a native that stops at the
    /// error and returns has the caller's dispatch rethrow it; an engine fault (OOM, depth, fuel)
    /// propagates as the error alone.
    pub fn call_with_this(self: *Host, callee: Value, this_val: Value, args: []const Value) !Value {
        // A native calling back into the VM goes one native level deeper each time.
        if (!self.stack_ok()) return error.Thrown;
        const r = if (self.vm_reg) |vr|
            vr.call_with_this(callee, this_val, args)
        else
            self.vm.call_with_this(callee, this_val, args);
        if (r) |val| return val else |e| {
            self.stage_thrown(e);
            return e;
        }
    }

    /// The promise resolve function's steps (27.2.1.3.2) for `p` and `val` (borrowed): a promise
    /// resolved with itself rejects with a TypeError, another promise is adopted, an object whose
    /// `then` is callable is adopted through a PromiseResolveThenableJob, and anything else
    /// fulfills. A throwing `then` getter rejects with its value. A no-op once `p` settled. An
    /// engine fault in the getter (nothing staged) leaves `p` pending: the run is ending.
    pub fn resolve_promise(self: *Host, p: *value.Promise, val: Value) job.Error!void {
        if (p.state != .pending) return;
        if (val.is(.promise) and val.as(value.Promise) == p) {
            const err = self.make_error(.type_error, "Chaining cycle detected for promise") orelse
                return error.OutOfMemory;
            defer gc.drop(self.heap, err);
            return job.reject(self.heap, self.jobs, p, err);
        }
        // A primitive fulfills. Every object (a native promise included, as the spec has it)
        // goes through its `then`: a promise is adopted by a PromiseResolveThenableJob that calls
        // its then, two ticks later than adopting it in place (the order node and V8 show).
        if (!value.is_object_like(val.kind())) {
            return job.resolve(self.heap, self.jobs, p, val);
        }
        // No object can have a `then` before the atom exists.
        const then_atom = self.heap.atoms.lookup("then") orelse
            return job.fulfill(self.heap, self.jobs, p, val);
        const then_fn = self.get_property(val, then_atom) catch {
            if (!self.pending_set) return;
            const reason = self.take_error();
            defer gc.drop(self.heap, reason);
            return job.reject(self.heap, self.jobs, p, reason);
        };
        defer gc.drop(self.heap, then_fn);
        if (!value.is_callable(then_fn, &self.heap.atoms)) return job.fulfill(self.heap, self.jobs, p, val);
        gc.dup(then_fn);
        gc.dup(val);
        gc.dup(Value.ref(p));
        self.jobs.enqueue(self.heap.gpa, .{
            .handler = then_fn,
            .argument = val,
            .result = p,
            .thenable = true,
            .is_rejection = false,
        }) catch |err| {
            gc.drop(self.heap, then_fn);
            gc.drop(self.heap, val);
            gc.drop(self.heap, Value.ref(p));
            return err;
        };
    }

    /// await `awaited` (borrowed) in `coro`: a promise is awaited as it is; any other object goes
    /// through a fresh promise resolved with it, so a thenable is adopted (Await's PromiseResolve).
    pub fn await_value(self: *Host, awaited: Value, coro: *value.Coroutine) job.Error!void {
        if (awaited.is(.promise) or !value.is_object_like(awaited.kind())) {
            return job.await_on(self.heap, self.jobs, awaited, coro);
        }
        const p = try value.new_promise(self.heap);
        defer gc.drop(self.heap, Value.ref(p));
        try self.resolve_promise(p, awaited);
        return job.await_on(self.heap, self.jobs, Value.ref(p), coro);
    }

    /// ToPrimitive(v, hint) routed to the active backend's re-entrant coercion: it runs a user
    /// valueOf/toString in spec order and preserves a thrown value (a throwing valueOf propagates
    /// its value, not a generic error). The returned primitive is owned by the caller. This is the
    /// substrate the sec.7.1 abstract operations are built on.
    pub fn to_primitive(self: *Host, v: Value, hint: value.ToPrimitiveHint) !Value {
        if (!self.stack_ok()) return error.Thrown;
        const r = if (self.vm_reg) |vr|
            vr.to_primitive(v, hint)
        else
            self.vm.to_primitive(v, hint);
        if (r) |val| return val else |e| {
            self.stage_thrown(e);
            return e;
        }
    }

    /// OrdinaryToPrimitive(o, hint) on an object, skipping @@toPrimitive (Date's own
    /// @@toPrimitive is built on it); the same thrown-value contract as to_primitive.
    pub fn ordinary_to_primitive(self: *Host, o: Value, hint: value.ToPrimitiveHint) !Value {
        if (!self.stack_ok()) return error.Thrown;
        const r = if (self.vm_reg) |vr|
            vr.ordinary_to_primitive(o, hint)
        else
            self.vm.ordinary_to_primitive(o, hint);
        if (r) |val| return val else |e| {
            self.stage_thrown(e);
            return e;
        }
    }

    /// OrdinaryGet(O, P) routed to the active backend's kind-aware property read: own slot, the
    /// prototype chain, and accessor getters (which re-enter, with a thrown getter value bridged
    /// onto the native channel). `atom` is the resolved property key; the result is owned.
    pub fn get_property(self: *Host, obj: Value, atom: u32) !Value {
        const r = if (self.vm_reg) |vr|
            vr.get_property(obj, atom)
        else
            self.vm.get_property(obj, atom);
        if (r) |val| return val else |e| {
            self.stage_thrown(e);
            return e;
        }
    }

    /// Read a previously resolved ordinary-object property slot, preserving the backend's
    /// accessor dispatch and throw bridging. The caller supplies the original receiver for
    /// getter `this`.
    pub fn get_known_object_property(
        self: *Host,
        hit: value.ProtoHit,
        receiver: Value,
    ) !Value {
        const r = if (self.vm_reg) |vr|
            vr.proto_get(hit, receiver)
        else
            self.vm.proto_get(hit, receiver);
        if (r) |val| return val else |e| {
            self.stage_thrown(e);
            return e;
        }
    }

    /// Move a propagating user throw (left in the active backend's pending_exception by a coercion
    /// re-entry that ran a user valueOf/toString) onto the native throw channel, so a native that
    /// swallows the Zig error while coercing an argument still re-raises the real value when it
    /// returns. Only a catchable throw is bridged; a determinism or OOM error stays fatal.
    fn stage_thrown(self: *Host, e: anyerror) void {
        if (self.pending_set) return; // a native throw is already staged; keep it
        const msg = if (self.vm_reg) |vr| &vr.err_message else &self.vm.err_message;
        const kind: ErrorKind = switch (e) {
            error.Thrown => {
                // error.Thrown is the mark that pending_exception holds the value (maybe undefined).
                const pending = if (self.vm_reg) |vr| &vr.pending_exception else &self.vm.pending_exception;
                self.stage_error(pending.*);
                pending.* = Value.undef;
                return;
            },
            error.TypeError, error.NotCallable => .type_error,
            error.ReferenceError => .reference_error,
            error.CallDepthExceeded, error.LocalsOverflow, error.StackOverflow, error.HandlerOverflow => {
                if (!self.pending_set) self.throw_error(.range_error, "Maximum call stack size exceeded");
                return;
            },
            error.OutOfMemory, error.TooManyObjects, error.TooManyAtoms => {
                // A run limit's refusal is the RangeError a script catches; a real one stays fatal.
                if (self.take_limit_message()) |m| self.throw_error(.range_error, m);
                return;
            },
            else => return,
        };
        // A semantic fault in the callee is the TypeError/ReferenceError a script would catch.
        self.stage_error(self.make_error(kind, msg.* orelse kind.default_message()) orelse return);
        msg.* = null;
    }
};

// The built-in registration surface. A built-in registrar takes only the narrow pieces it
// needs (the global registry and the GC heap), never the whole Engine, so a built-in file never imports engine.zig (the engine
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
/// replaces rather than leaks). heap.kind_proto owns the stored ref (dropped at deinit).
pub fn set_kind_proto(heap: *gc.Heap, k: value.Kind, p: *Object) void {
    const slot = &heap.kind_proto[@intFromEnum(k)];
    if (slot.*) |old| gc.drop(heap, Value.ref(old));
    slot.* = p;
}

test "scratch_trim gives back a scope's scratch, keeps an error message made inside it, and nests" {
    var buf: [256]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    var host: Host = undefined;
    host.scratch = &fba;
    const a = fba.allocator();
    _ = try a.alloc(u8, 10); // the caller's own data, below every mark
    const outer = host.scratch_mark();
    _ = try a.alloc(u8, 20);
    const inner = host.scratch_mark();
    _ = try a.alloc(u8, 30);
    host.scratch_trim(inner, null); // a nested call ends: back to its mark only
    try std.testing.expectEqual(inner, fba.end_index);
    const msg = try a.dupe(u8, "cannot read 'x' of undefined");
    host.scratch_trim(outer, msg); // a message made in the scope outlives it: nothing given back
    try std.testing.expect(fba.end_index > outer);
    host.scratch_trim(outer, "a static message");
    try std.testing.expectEqual(outer, fba.end_index);
    host.scratch_trim(outer + 5, null); // never raises the fill
    try std.testing.expectEqual(outer, fba.end_index);
    host.scratch = null;
    try std.testing.expectEqual(@as(usize, 0), host.scratch_mark()); // no arena: both are no-ops
    host.scratch_trim(0, null);
}
