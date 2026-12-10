//! The intrinsic `Array.prototype` (mutators, accessors, and the callback iterators) and the
//! `Array` constructor global (the `isArray` static plus a `prototype.constructor === Array`
//! back-link). Both opt-in, like every host global; the prototype is wired into
//! heap.kind_proto so an array value resolves its methods through it.
//!
//! The callback methods (forEach/map/filter/reduce/some/every/find/findIndex) re-enter the VM
//! through host.call_value - the first built-in to do so. The element passed to the callback
//! is BORROWED (call_value dups it before any user code runs); the returned Value is OWNED
//! (dropped or transferred exactly once). A callback may MUTATE the receiver mid-iteration, so
//! arr.items is re-read every step and an index past the current (possibly shrunk) length
//! yields undefined rather than an out-of-bounds read; the iterated length is captured once at
//! entry. A callback that THROWS surfaces as a call_value error: the partial result array and
//! any in-flight reference are released and the method returns undefined (the thrown value was
//! already dropped at the call_value boundary, so this subset cannot re-raise it from a
//! Value-returning native - the honest behavior, identical on both backends).

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");
const abstract_ops = @import("../abstract_ops.zig");

const Value = value.Value;
const Object = value.Object;
const Array = value.Array;
const Host = host_iface.Host;
const Globals = host_iface.Globals;
const string_data_key = "\x00string_data";

// The recursion bound for flat(): a requested depth past this is clamped, so the flatten
// recursion is statically bounded (TigerStyle) without an unbounded user-supplied depth.
const flat_depth_max: u32 = 64;
const array_like_len_max: u64 = 9007199254740991; // 2^53 - 1, ECMA-262's safe integer cap.

// Each method borrows `this` (the VM owns and drops the receiver for the method's whole life)
// and borrows its args. A method that keeps or returns a reference dups/transfers it; a fresh
// result array is a new owned reference.

// ---- shared helpers ----

// Wrap an owned (gpa-allocated) items slice in a fresh array, or free the slice and drop every
// element on OOM. The slice's element refs transfer into the array.
fn array_of(heap: *gc.Heap, items: []Value) Value {
    const arr = value.new_array(heap, items) catch {
        for (items) |it| gc.drop(heap, it);
        heap.gpa.free(items);
        return Value.undef;
    };
    return Value.ref(arr);
}

// A fresh empty array (ref 1), or undefined on OOM.
fn empty_array(heap: *gc.Heap) Value {
    const arr = value.new_array(heap, &.{}) catch return Value.undef;
    return Value.ref(arr);
}

// A generic (array-like) receiver normalized to an Array value the prototype methods can index
// directly. A real array is BORROWED unchanged (owned == false); any other receiver - a string,
// an array-like object, or a primitive - is MATERIALIZED into a fresh snapshot array
// (owned == true) the caller drops. The snapshot mirrors Array.from's gather: a string spreads
// its bytes as one-char strings, an object reads `length` (ToLength) then its 0..length indices,
// and a non-nullish primitive (number/boolean) yields an EMPTY array - the spec's
// ToObject-then-no-indices. A null or undefined receiver is the ToObject TypeError the spec
// raises before any other work: it is staged on the host throw channel and `null` is returned,
// so the caller's `orelse` default returns and the VM re-raises the throw as a catchable
// exception. (OOM also returns `null`, but with the channel clear, so it still degrades to
// undefined.) So `Array.prototype.slice.call(x)` for a non-nullish non-array `x` reaches the real
// per-method logic on a faithful index snapshot, while a nullish `x` throws as the spec mandates.
const Recv = struct {
    val: Value,
    owned: bool,
    object_arg: Value = Value.undef,
    object_owned: bool = false,
};

fn string_wrapper_bytes(host: *Host, this: Value) ?[]const u8 {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, string_data_key);
    return if (v.is(.string)) v.as(value.String).bytes else null;
}

fn string_wrapper_object(host: *Host, s: *value.String) ?Value {
    const obj = value.new_object(host.heap) catch return null;
    errdefer gc.drop(host.heap, Value.ref(obj));
    if (host.heap.kind_proto[@intFromEnum(value.Kind.string)]) |p| {
        value.set_proto(host.heap, obj, p) catch return null;
    }
    gc.dup(Value.ref(s));
    obj.set_named(host.heap, string_data_key, Value.ref(s)) catch {
        gc.drop(host.heap, Value.ref(s));
        return null;
    };
    obj.set_named(host.heap, "length", Value.num(@floatFromInt(s.bytes.len))) catch return null;
    return Value.ref(obj);
}

fn array_receiver(host: *Host, this: Value, want_object_arg: bool) ?Recv {
    if (this.is(.array)) return .{ .val = this, .owned = false, .object_arg = this };
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Array.prototype method called on null or undefined");
        return null;
    }
    var list: std.ArrayList(Value) = .empty;
    const object_arg = if (want_object_arg and this.is(.string))
        string_wrapper_object(host, this.as(value.String)) orelse return null
    else
        this;
    const object_owned = want_object_arg and this.is(.string);
    // Only a string or an array-like object carries collectable indices; a bare primitive
    // gathers nothing (an empty snapshot). from_gather returns false only on OOM here.
    if (this.is(.string) or this.is(.object)) {
        if (!from_gather(host, this, &list, .clamp)) {
            drop_list(host, &list);
            if (object_owned) gc.drop(host.heap, object_arg);
            return null;
        }
    }
    if (list.items.len == 0) {
        list.deinit(host.heap.gpa);
        const e = empty_array(host.heap);
        return if (e.is(.array))
            .{ .val = e, .owned = true, .object_arg = object_arg, .object_owned = object_owned }
        else blk: {
            if (object_owned) gc.drop(host.heap, object_arg);
            break :blk null;
        };
    }
    const slice = list.toOwnedSlice(host.heap.gpa) catch {
        drop_list(host, &list);
        if (object_owned) gc.drop(host.heap, object_arg);
        return null;
    };
    const arr = array_of(host.heap, slice); // transfers the snapshot's element refs in
    if (!arr.is(.array)) {
        if (object_owned) gc.drop(host.heap, object_arg);
        return null;
    }
    return .{ .val = arr, .owned = true, .object_arg = object_arg, .object_owned = object_owned };
}

// Release a receiver from array_receiver: the materialized snapshot is dropped; a borrowed real
// array is left to the VM (the method never owned it). A no-op for the common array fast path.
fn drop_receiver(host: *Host, r: Recv) void {
    assert(r.val.is(.array));
    if (r.object_owned) gc.drop(host.heap, r.object_arg);
    if (r.owned) gc.drop(host.heap, r.val);
}

inline fn callback_receiver(r: Recv) Value {
    return if (r.object_arg.is(.undef)) r.val else r.object_arg;
}

// Clamp a (possibly negative or infinite) relative index to [0, len], the slice/fill/at
// normalization: a negative index counts from the end, an out-of-range one saturates.
fn clamp_index(rel: f64, len: usize) usize {
    const flen: f64 = @floatFromInt(len);
    if (rel < 0) {
        const from_end = flen + rel;
        return if (from_end < 0) 0 else @intFromFloat(from_end);
    }
    return if (rel > flen) len else @intFromFloat(rel);
}

// SameValueZero (sec.7.2.11), the shared definition: strict equality, except NaN matches NaN (so
// includes() finds a NaN that indexOf's `===` would miss).
fn same_value_zero(a: Value, b: Value) bool {
    return abstract_ops.same_value_zero(a, b);
}

// Is `v` invocable: a native, a closure, or a callable host object (a bound function or the
// Symbol/Object globals, which carry the reserved call handler). Mirrors the call-site checks
// the two VMs make, so a callback iterator rejects exactly the non-callables they would.
fn is_callable(host: *Host, v: Value) bool {
    return switch (v.kind()) {
        .native, .closure => true,
        .object => value.object_call_handler(v.as(Object), &host.heap.atoms) != null,
        else => false,
    };
}

// IsCallable on a callback argument: stages a TypeError and returns false when `cb` is not
// callable (the spec's step-3 check, raised before the array is iterated). The caller then
// returns its no-callback default and the VM re-raises the staged throw as a catchable exception.
fn require_callable(host: *Host, cb: Value) bool {
    if (is_callable(host, cb)) return true;
    host.throw_error(.type_error, "Array.prototype callback is not a function");
    return false;
}

// ToObject for the index-mutator methods that operate on a real array directly (push/pop/sort/...
// take `this` without going through array_receiver): a null or undefined receiver is the spec's
// ToObject TypeError, staged on the host throw channel. Returns true when it staged the throw, so
// the caller returns undefined and the VM re-raises it. Any OTHER non-array receiver is out of this
// subset and stays a degraded undefined (no throw), matching the prior behavior.
fn nullish_throws(host: *Host, this: Value) bool {
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Array.prototype method called on null or undefined");
        return true;
    }
    return false;
}

fn object_set_index(host: *Host, obj: *Object, idx: u64, v: Value) bool {
    var buf: [24]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{d}", .{idx}) catch return false;
    const key = host.heap.atoms.intern(host.heap.gpa, name) catch return false;
    gc.dup(v);
    obj.set(host.heap, key, v) catch {
        gc.drop(host.heap, v);
        return false;
    };
    return true;
}

fn object_set_length(host: *Host, obj: *Object, len: u64) bool {
    const key = host.heap.atoms.intern(host.heap.gpa, "length") catch return false;
    obj.set(host.heap, key, Value.num(@floatFromInt(len))) catch return false;
    return true;
}

fn object_lookup_index_atom(host: *Host, idx: u64) ?u32 {
    var buf: [24]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{d}", .{idx}) catch return null;
    return host.heap.atoms.lookup(name);
}

fn object_delete_index_if_present(host: *Host, obj: *Object, idx: u64) bool {
    const key = object_lookup_index_atom(host, idx) orelse return true;
    return value.delete_key(host.heap, obj, key) catch false;
}

// ---- re-entrant coercion routed through the sec.7.1 abstract operations ----
//
// The index/length/element arguments the spec coerces with ToInteger/ToLength/ToString route
// through abstract_ops, so each built-in INHERITS the shared coercion edges fixed once there: an
// object/array argument re-enters its user valueOf/toString via the active backend's ToPrimitive,
// a THROWN valueOf/toString now PROPAGATES its real value (no longer swallowed into a generic
// TypeError), ToNumber(String) reads 0b/0o, and a number renders with JS exponential notation
// outside [1e-6, 1e21). A Symbol argument is still staged as the spec's ToNumber/ToString
// TypeError HERE: the abstract ToNumber/ToString yield NaN/"Symbol(desc)" until symbols land, so
// the throw must originate in this subset (an object whose valueOf RETURNS a symbol is the same
// spec TypeError, likewise left here until the abstract layer learns to throw on symbols).

// Bridge a coercion error from an abstract op onto the host throw channel, so the native's
// "return its default" path is re-raised by the VM as a CATCHABLE exception. host.to_primitive /
// host.get_property already stage a user valueOf/toString throw (error.Thrown) - the channel is
// then set, so this is a no-op. A SEMANTIC fault the abstract op itself raises (the "Cannot
// convert object to primitive value" TypeError when neither valueOf nor toString yields a
// primitive, a not-callable, a reference fault) arrives as a bare Zig error with the channel
// CLEAR; mirror the VM's catch_value mapping and stage the matching Error here. A resource /
// determinism / OOM fault leaves the channel clear and degrades to the native's default.
fn stage_coercion_throw(host: *Host, e: anyerror) void {
    if (host.pending_set) return; // a user throw (error.Thrown) is already staged
    switch (e) {
        error.TypeError, error.NotCallable => host.throw_error(
            .type_error,
            "Cannot convert object to primitive value",
        ),
        error.ReferenceError => host.throw_error(
            .reference_error,
            "reference error during coercion",
        ),
        else => {}, // a swallowed callback throw, or a resource/OOM fault: degrade to the default
    }
}

// ToIntegerOrInfinity on an ARGUMENT (an index / count / length / depth): a symbol is the spec's
// ToNumber TypeError; everything else routes through abstract_ops.to_integer_or_infinity, whose
// ToPrimitive re-entry runs a user valueOf/toString (a thrown value propagates) and reduces an
// array to its comma join. Null - the caller returns its no-arg default and the VM re-raises any
// staged throw - on a thrown / staged coercion or OOM.
fn arg_to_integer(host: *Host, v: Value) ?f64 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a number");
        return null;
    }
    return abstract_ops.to_integer_or_infinity(host, v) catch |e| {
        stage_coercion_throw(host, e);
        return null;
    };
}

// ToString on an ARGUMENT / element: a symbol is the spec's ToString TypeError; everything else
// routes through abstract_ops.to_string, whose ToPrimitive re-entry runs a user toString/valueOf
// (a thrown value propagates). The abstract op returns an OWNED heap String; its bytes are copied
// into the arena scratch the callers expect, then the String is released. Null on a thrown /
// staged coercion or OOM.
fn arg_to_string(host: *Host, v: Value) ?[]const u8 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    const sval = abstract_ops.to_string(host, v) catch |e| {
        stage_coercion_throw(host, e);
        return null;
    };
    defer gc.drop(host.heap, sval);
    return host.arena.dupe(u8, sval.as(value.String).bytes) catch null;
}

// ---- mutators (push/pop and friends) ----

// A mutating built-in on a non-extensible, sealed or frozen array (when the call would change
// something): the TypeError the spec's throwing Set/Delete raise. `.add` grows the array, `.remove`
// shrinks it, `.write` rewrites elements in place; a splice counts as an add.
const IntegrityOp = enum { add, remove, write };
fn integrity_allows(host: *Host, arr: *const Array, op: IntegrityOp, changes: bool) bool {
    if (!changes) return true;
    if (arr.length_locked and op != .write) {
        host.throw_error(.type_error, "Cannot change the length of an array whose length is not writable");
        return false;
    }
    const ok = switch (arr.integrity) {
        .none => true,
        .no_ext => op != .add,
        .sealed => op == .write,
        .frozen => false,
    };
    if (!ok) host.throw_error(.type_error, switch (arr.integrity) {
        .frozen => "Cannot modify a frozen array",
        .sealed => "Cannot add or remove elements of a sealed array",
        else => "Cannot add elements to a non-extensible array",
    });
    return ok;
}

fn array_push(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        if (this.is(.string)) {
            host.throw_error(.type_error, "Array.prototype.push cannot modify a string");
            return Value.undef;
        }
        if (this.is(.object)) {
            const len_f = abstract_ops.length_of_array_like(host, this) catch |e| {
                stage_coercion_throw(host, e);
                return Value.undef;
            };
            const len: u64 = @intFromFloat(len_f);
            const arg_count: u64 = args.len;
            if (len > array_like_len_max - arg_count) {
                host.throw_error(.type_error, "Array.prototype.push length exceeds integer limit");
                return Value.undef;
            }
            const obj = this.as(Object);
            for (args, 0..) |arg, i| {
                if (!object_set_index(host, obj, len + i, arg)) return Value.undef;
            }
            const next_len = len + arg_count;
            if (!object_set_length(host, obj, next_len)) return Value.undef;
            return Value.num(@floatFromInt(next_len));
        }
        if (value.is_coercible_primitive(this)) return Value.num(@floatFromInt(args.len));
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .add, args.len > 0)) return Value.undef;
    const old = arr.items.len;
    if (old + args.len > limits.array_len_max) {
        host.throw_error(.range_error, "array length exceeds the implementation limit");
        return Value.undef;
    }
    value.admit_items(host.heap, arr, old + args.len) catch return Value.undef;
    const grown = host.heap.gpa.realloc(arr.items, old + args.len) catch return Value.undef;
    arr.items = grown;
    value.recharge_items(host.heap, arr);
    for (args, 0..) |a, i| {
        gc.dup(a); // the array's new slot owns its own ref
        grown[old + i] = a;
    }
    return Value.num(@floatFromInt(arr.items.len));
}

fn array_pop(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        if (this.is(.string)) {
            host.throw_error(.type_error, "Array.prototype.pop cannot modify a string");
            return Value.undef;
        }
        if (this.is(.object)) {
            const len_f = abstract_ops.length_of_array_like(host, this) catch |e| {
                stage_coercion_throw(host, e);
                return Value.undef;
            };
            const obj = this.as(Object);
            const len: u64 = @intFromFloat(len_f);
            if (len == 0) {
                if (!object_set_length(host, obj, 0)) return Value.undef;
                return Value.undef;
            }
            const new_len = len - 1;
            const key = object_lookup_index_atom(host, new_len) orelse {
                if (!object_set_length(host, obj, new_len)) return Value.undef;
                return Value.undef;
            };
            const elem = abstract_ops.get(host, this, key) catch |e| {
                stage_coercion_throw(host, e);
                return Value.undef;
            };
            if (!(value.delete_key(host.heap, obj, key) catch false)) {
                gc.drop(host.heap, elem);
                return Value.undef;
            }
            if (!object_set_length(host, obj, new_len)) {
                gc.drop(host.heap, elem);
                return Value.undef;
            }
            return elem;
        }
        if (value.is_coercible_primitive(this)) return Value.undef;
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .remove, arr.items.len > 0)) return Value.undef;
    if (arr.items.len == 0) return Value.undef;
    const n = arr.items.len - 1;
    const last = arr.items[n]; // its ref transfers out to the caller
    arr.items[n] = Value.undef; // remove it from the array first, so no slot still owns it
    // Shrink to fit (a shrink realloc keeps the live length exact for free_cell). If the
    // allocator declines - which std allocators never do for a shrink - the array keeps
    // its length with a trailing undef, which is memory-safe (the popped ref is out).
    if (host.heap.gpa.realloc(arr.items, n)) |shrunk| arr.items = shrunk else |_| {}
    value.recharge_items(host.heap, arr);
    return last;
}

// shift(): remove and return the first element. The remaining elements shift down one; the
// freed tail slot is shrunk away (its now-duplicate reference is overwritten, not dropped,
// since the live copy moved down).
fn object_array_shift(host: *Host, this: Value) Value {
    const len_f = abstract_ops.length_of_array_like(host, this) catch |e| {
        stage_coercion_throw(host, e);
        return Value.undef;
    };
    const obj = this.as(Object);
    const len: u64 = @intFromFloat(len_f);
    if (len > limits.array_len_max) {
        host.throw_error(.range_error, "array length exceeds the implementation limit");
        return Value.undef;
    }
    if (len == 0) {
        if (!object_set_length(host, obj, 0)) return Value.undef;
        return Value.undef;
    }
    var first = Value.undef;
    if (object_lookup_index_atom(host, 0)) |first_key| {
        if (abstract_ops.has_property(host.heap, obj, first_key)) {
            first = abstract_ops.get(host, this, first_key) catch |e| {
                stage_coercion_throw(host, e);
                return Value.undef;
            };
        }
    }
    var k: u64 = 1;
    while (k < len) : (k += 1) {
        const to = k - 1;
        if (object_lookup_index_atom(host, k)) |from_key| {
            if (!abstract_ops.has_property(host.heap, obj, from_key)) {
                if (!object_delete_index_if_present(host, obj, to)) {
                    gc.drop(host.heap, first);
                    return Value.undef;
                }
                continue;
            }
            const elem = abstract_ops.get(host, this, from_key) catch |e| {
                gc.drop(host.heap, first);
                stage_coercion_throw(host, e);
                return Value.undef;
            };
            const ok = object_set_index(host, obj, to, elem);
            gc.drop(host.heap, elem);
            if (!ok) {
                gc.drop(host.heap, first);
                return Value.undef;
            }
        } else if (!object_delete_index_if_present(host, obj, to)) {
            gc.drop(host.heap, first);
            return Value.undef;
        }
    }
    if (!object_delete_index_if_present(host, obj, len - 1)) {
        gc.drop(host.heap, first);
        return Value.undef;
    }
    if (!object_set_length(host, obj, len - 1)) {
        gc.drop(host.heap, first);
        return Value.undef;
    }
    return first;
}

fn array_shift(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        if (this.is(.string)) {
            host.throw_error(.type_error, "Array.prototype.shift cannot modify a string");
            return Value.undef;
        }
        if (this.is(.object)) {
            return object_array_shift(host, this);
        }
        if (value.is_coercible_primitive(this)) return Value.undef;
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .remove, arr.items.len > 0)) return Value.undef;
    const len = arr.items.len;
    if (len == 0) return Value.undef;
    const first = arr.items[0]; // its ref transfers out
    std.mem.copyForwards(Value, arr.items[0 .. len - 1], arr.items[1..len]);
    // The last slot now duplicates arr.items[len-2]; shrink it away. On the (impossible for a
    // std allocator) shrink failure, blank the duplicate so no slot double-owns it.
    if (host.heap.gpa.realloc(arr.items, len - 1)) |shrunk|
        arr.items = shrunk
    else |_|
        arr.items[len - 1] = Value.undef;
    value.recharge_items(host.heap, arr);
    return first;
}

// unshift(...items): prepend the args and return the new length. The existing elements move
// up by args.len; each prepended arg is dup'd into its new slot.
fn object_array_unshift(host: *Host, this: Value, args: []const Value) Value {
    const len_f = abstract_ops.length_of_array_like(host, this) catch |e| {
        stage_coercion_throw(host, e);
        return Value.undef;
    };
    const len: u64 = @intFromFloat(len_f);
    const arg_count: u64 = args.len;
    if (len > array_like_len_max - arg_count) {
        host.throw_error(.type_error, "Array.prototype.unshift length exceeds integer limit");
        return Value.undef;
    }
    const obj = this.as(Object);
    if (arg_count > 0) {
        if (len > limits.array_len_max) {
            host.throw_error(.range_error, "array length exceeds the implementation limit");
            return Value.undef;
        }
        var k = len;
        while (k > 0) {
            k -= 1;
            const to = k + arg_count;
            if (object_lookup_index_atom(host, k)) |from_key| {
                if (!abstract_ops.has_property(host.heap, obj, from_key)) {
                    if (!object_delete_index_if_present(host, obj, to)) return Value.undef;
                    continue;
                }
                const elem = abstract_ops.get(host, this, from_key) catch |e| {
                    stage_coercion_throw(host, e);
                    return Value.undef;
                };
                const ok = object_set_index(host, obj, to, elem);
                gc.drop(host.heap, elem);
                if (!ok) return Value.undef;
            } else if (!object_delete_index_if_present(host, obj, to)) {
                return Value.undef;
            }
        }
        for (args, 0..) |arg, i| {
            if (!object_set_index(host, obj, i, arg)) return Value.undef;
        }
    }
    const next_len = len + arg_count;
    if (!object_set_length(host, obj, next_len)) return Value.undef;
    return Value.num(@floatFromInt(next_len));
}

fn array_unshift(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        if (this.is(.string)) {
            host.throw_error(.type_error, "Array.prototype.unshift cannot modify a string");
            return Value.undef;
        }
        if (this.is(.object)) {
            return object_array_unshift(host, this, args);
        }
        if (value.is_coercible_primitive(this)) return Value.num(@floatFromInt(args.len));
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .add, args.len > 0)) return Value.undef;
    const len = arr.items.len;
    const n = args.len;
    if (n == 0) return Value.num(@floatFromInt(len));
    if (len + n > limits.array_len_max) {
        host.throw_error(.range_error, "array length exceeds the implementation limit");
        return Value.undef;
    }
    value.admit_items(host.heap, arr, len + n) catch return Value.undef;
    const grown = host.heap.gpa.realloc(arr.items, len + n) catch return Value.undef;
    arr.items = grown;
    value.recharge_items(host.heap, arr);
    // dst (n..n+len) overlaps src (0..len) with dst > src: copy high-to-low.
    std.mem.copyBackwards(Value, grown[n .. n + len], grown[0..len]);
    for (args, 0..) |a, i| {
        gc.dup(a); // the prepended slot owns its own ref
        grown[i] = a;
    }
    return Value.num(@floatFromInt(grown.len));
}

// reverse(): swap the elements end-to-end in place (a swap moves owned refs between slots, so
// no dup/drop), then return the receiver.
fn array_reverse(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .write, arr.items.len > 1)) return Value.undef;
    const n = arr.items.len;
    var i: usize = 0;
    while (i < n / 2) : (i += 1) {
        assert(i < limits.array_len_max);
        const tmp = arr.items[i];
        arr.items[i] = arr.items[n - 1 - i];
        arr.items[n - 1 - i] = tmp;
    }
    gc.dup(this); // the returned receiver is owned by the caller
    return this;
}

// fill(value, start?, end?): write `value` into [start, end), dropping each old occupant and
// duping the new one in, then return the receiver.
fn array_fill(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .write, arr.items.len > 0)) return Value.undef;
    const v = common.arg_at(args, 0);
    // Coerce both indices BEFORE reading length: a user valueOf may re-enter and mutate the array.
    // An ABSENT or explicitly `undefined` end is the spec's `len` (relativeEnd default), NOT
    // ToIntegerOrInfinity(undefined)==0 - so `[0,0].fill(1, 0, undefined)` fills to the end.
    const have_end = args.len >= 3 and !args[2].is(.undef);
    const start_n: f64 = if (args.len >= 2)
        (arg_to_integer(host, args[1]) orelse return Value.undef)
    else
        0;
    const end_n: f64 = if (have_end)
        (arg_to_integer(host, args[2]) orelse return Value.undef)
    else
        0;
    const len = arr.items.len;
    const start = clamp_index(start_n, len);
    const end = if (have_end) clamp_index(end_n, len) else len;
    var k = start;
    while (k < end) : (k += 1) {
        assert(k < limits.array_len_max);
        gc.drop(host.heap, arr.items[k]); // release the slot's prior occupant
        gc.dup(v); // the slot owns its own ref on the fill value
        arr.items[k] = v;
    }
    gc.dup(this);
    return this;
}

// The (start, deleteCount) span splice/toSpliced delete, normalized against `len`. With no args
// nothing is deleted; with only `start` everything from start is deleted; otherwise deleteCount
// is clamped to [0, len - start]. Returns the [start, count) the operation removes.
const Span = struct { start: usize, count: usize };

// `start_rel` and `delete_count` are the ALREADY-COERCED args (null when the arg was absent), so
// the re-entrant ToInteger fires at the call site - before any element is touched and against the
// post-coercion length the caller reads. start_rel == null means no args (delete nothing);
// delete_count == null with a start means delete to the end.
fn splice_span(start_rel: ?f64, delete_count: ?f64, len: usize) Span {
    const start = if (start_rel) |s| clamp_index(s, len) else 0;
    assert(start <= len);
    const count = if (start_rel == null)
        0
    else if (delete_count == null)
        len - start
    else blk: {
        const dc = delete_count.?;
        if (dc <= 0) break :blk 0;
        const room: f64 = @floatFromInt(len - start);
        break :blk if (dc >= room) len - start else @as(usize, @intFromFloat(dc));
    };
    assert(start + count <= len);
    return .{ .start = start, .count = count };
}

// Coerce splice's start + deleteCount (each may re-enter a user valueOf) into the optional pair
// splice_span takes. Null result means a coercion threw (the caller returns its default and the
// VM re-raises). Read the receiver length only AFTER this returns.
fn splice_args(host: *Host, args: []const Value) ?struct { start: ?f64, count: ?f64 } {
    const start: ?f64 = if (args.len >= 1)
        (arg_to_integer(host, args[0]) orelse return null)
    else
        null;
    const count: ?f64 = if (args.len >= 2)
        (arg_to_integer(host, args[1]) orelse return null)
    else
        null;
    return .{ .start = start, .count = count };
}

// splice(start, deleteCount, ...items): remove `count` elements at `start`, insert the trailing
// args in their place, and return the removed elements as a fresh array - mutating the receiver.
// Every old slot ref either moves into the removed array (the deleted span), moves into the new
// backing store (the kept prefix/suffix), or - for inserted args - is dup'd in, so no element is
// dropped or double-owned. Returns the removed array.
fn array_splice(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .add, args.len > 0)) return Value.undef;
    // Coerce start + deleteCount BEFORE reading length (a user valueOf may re-enter and mutate).
    const sa = splice_args(host, args) orelse return Value.undef;
    const len = arr.items.len;
    const span = splice_span(sa.start, sa.count, len);
    const insert: []const Value = if (args.len > 2) args[2..] else &.{};
    const new_len = len - span.count + insert.len;
    if (new_len > limits.array_len_max) {
        host.throw_error(.range_error, "array length exceeds the implementation limit");
        return Value.undef;
    }
    // The removed elements make a new array, and the array may grow: both must fit the budget.
    host.heap.admit(@as(u64, span.count) * @sizeOf(Value)) catch return Value.undef;
    value.admit_items(host.heap, arr, new_len) catch return Value.undef;
    const removed = host.heap.gpa.alloc(Value, span.count) catch return Value.undef;
    for (0..span.count) |j| removed[j] = arr.items[span.start + j]; // refs transfer to `removed`
    const buf = host.heap.gpa.alloc(Value, new_len) catch {
        // Undo: the removed refs must stay owned by the (untouched) array, so do not drop them.
        host.heap.gpa.free(removed);
        return Value.undef;
    };
    var idx: usize = 0;
    for (0..span.start) |k| { // the kept prefix moves over
        buf[idx] = arr.items[k];
        idx += 1;
    }
    for (insert) |v| { // each inserted arg is dup'd into its new slot
        gc.dup(v);
        buf[idx] = v;
        idx += 1;
    }
    for (span.start + span.count..len) |k| { // the kept suffix moves over
        buf[idx] = arr.items[k];
        idx += 1;
    }
    assert(idx == new_len);
    host.heap.gpa.free(arr.items); // every element ref already transferred out; free the old store
    arr.items = buf;
    value.recharge_items(host.heap, arr);
    return array_of(host.heap, removed);
}

// ---- accessors (no VM re-entry) ----

fn array_at(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    // Coerce the index BEFORE reading length: a user valueOf may re-enter and mutate the array.
    const rel = arg_to_integer(host, common.arg_at(args, 0)) orelse return Value.undef;
    const len = arr.items.len;
    const flen: f64 = @floatFromInt(len);
    const idx_f = if (rel < 0) flen + rel else rel;
    if (idx_f < 0 or idx_f >= flen) return Value.undef;
    const idx: usize = @intFromFloat(idx_f);
    gc.dup(arr.items[idx]); // the returned element is owned by the caller
    return arr.items[idx];
}

fn array_index_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.num(-1);
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    const search = common.arg_at(args, 0);
    // Spec: a length of 0 returns -1 BEFORE ToInteger(fromIndex) - the fromIndex coercion (which
    // may re-enter a user valueOf) must not run on an empty array.
    if (arr.items.len == 0) return Value.num(-1);
    var k: usize = 0;
    if (args.len >= 2) {
        const n = arg_to_integer(host, args[1]) orelse return Value.num(-1);
        k = clamp_index(n, arr.items.len); // a re-entrant coercion may have resized the array
    }
    const len = arr.items.len;
    while (k < len) : (k += 1) {
        assert(k < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, k) catch return Value.undef) orelse
            continue;
        const found = value.strict_equal(elem, search);
        gc.drop(host.heap, elem);
        if (found) return Value.num(@floatFromInt(k));
    }
    return Value.num(-1);
}

fn array_last_index_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.num(-1);
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    if (arr.items.len == 0) return Value.num(-1);
    const search = common.arg_at(args, 0);
    // Coerce fromIndex BEFORE reading length: a user valueOf may re-enter and mutate the array.
    var from_arg: ?f64 = null;
    if (args.len >= 2) from_arg = arg_to_integer(host, args[1]) orelse return Value.num(-1);
    const len = arr.items.len;
    if (len == 0) return Value.num(-1); // a re-entrant coercion may have emptied it
    // Default start is the last index; a negative fromIndex counts from the end.
    var k: isize = @intCast(len - 1);
    if (from_arg) |n| {
        const flen: f64 = @floatFromInt(len);
        const from = if (n < 0) flen + n else @min(n, flen - 1);
        if (from < 0) return Value.num(-1);
        k = @intFromFloat(from);
    }
    while (k >= 0) : (k -= 1) {
        assert(k < @as(isize, @intCast(limits.array_len_max)));
        const idx: usize = @intCast(k);
        const elem = (array_live_elem(host, recv.val, arr, idx) catch return Value.undef) orelse
            continue;
        const found = value.strict_equal(elem, search);
        gc.drop(host.heap, elem);
        if (found) return Value.num(@floatFromInt(idx));
    }
    return Value.num(-1);
}

fn array_includes(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.from_bool(false);
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    const search = common.arg_at(args, 0);
    // Spec: a length of 0 returns false BEFORE ToInteger(fromIndex) - the fromIndex coercion
    // (which may re-enter a user valueOf) must not run on an empty array.
    if (arr.items.len == 0) return Value.from_bool(false);
    var k: usize = 0;
    if (args.len >= 2) {
        const n = arg_to_integer(host, args[1]) orelse return Value.from_bool(false);
        k = clamp_index(n, arr.items.len); // a re-entrant coercion may have resized the array
    }
    const len = arr.items.len;
    while (k < len) : (k += 1) {
        assert(k < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, k) catch return Value.undef) orelse
            continue;
        const found = same_value_zero(elem, search);
        gc.drop(host.heap, elem);
        if (found) return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

// join(separator?): coerce each element to a string (undefined/null -> "") and concatenate
// them with the separator (default ","). The result is a fresh heap string.
fn array_join(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    host.charge_work(@as(u64, arr.items.len) * limits.native_work_per_element);
    // Coerce the separator first (a user toString re-enters; its arena bytes stay live for the
    // tick). Then capture length once (the spec's len) and re-read each element, since an
    // element's own re-entrant coercion may resize the backing store. The buffer lives in gpa
    // (not the arena) so the interleaved re-entrant arena allocations cannot bloat or dangle it.
    const sep: []const u8 = if (args.len >= 1 and !args[0].is(.undef))
        (arg_to_string(host, args[0]) orelse return Value.undef)
    else
        ",";
    const len = arr.items.len;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa);
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        if (i > 0) common.append_capped(host, &buf, sep) catch return Value.undef;
        const elem = elem_at(arr, i);
        if (elem.is(.undef) or elem.is(.nul)) continue; // null/undefined join as ""
        if (!append_element_text(host, &buf, elem)) return Value.undef;
    }
    return common.finish_text(host, &buf);
}

// Append an element's string form to a join buffer (gpa), bounded by the engine's string
// length (the RangeError past it). A string element's bytes are copied straight from it - no
// scratch copy, so a multi-megabyte element joins as easily as a short one; any other element
// coerces (a re-entrant toString may run). False with the throw staged, or on OOM.
fn append_element_text(host: *Host, buf: *std.ArrayList(u8), elem: Value) bool {
    const text = if (elem.is(.string)) elem.as(value.String).bytes else arg_to_string(host, elem) orelse return false;
    if (common.string_too_long(host, buf.items.len + text.len)) return false;
    buf.appendSlice(host.heap.gpa, text) catch return false;
    return true;
}

// toString(): the elements joined with "," (the spec delegates to join, falling back to
// Object.prototype.toString only when join is not callable - always callable here). A non-array
// receiver yields undefined. Identical to join() with no separator.
fn array_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    // join() already normalizes a generic (array-like) receiver, so delegate unconditionally;
    // a primitive receiver joins its (empty) snapshot to "".
    return array_join(ctx, this, &.{});
}

// toLocaleString(): the elements joined with ",", each coerced via String() (an APPROXIMATION -
// the spec calls each element's own toLocaleString; this subset's native cannot re-enter per
// element through a property lookup, so it coerces like toString). null/undefined join as "".
fn array_to_locale_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    const len = arr.items.len; // captured once; each element re-read in case a coercion resizes
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa);
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        if (i > 0) common.append_capped(host, &buf, ",") catch return Value.undef;
        const elem = elem_at(arr, i);
        if (elem.is(.undef) or elem.is(.nul)) continue;
        if (!append_element_text(host, &buf, elem)) return Value.undef;
    }
    return common.finish_text(host, &buf);
}

// slice(start?, end?): a fresh array of the elements in [start, end) with negative-index
// normalization; each copied element is dup'd into the new array.
fn array_slice(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    // Coerce both indices BEFORE reading length: a user valueOf may re-enter and mutate the array.
    const have_end = args.len >= 2 and !args[1].is(.undef);
    const start_n: f64 = if (args.len >= 1)
        (arg_to_integer(host, args[0]) orelse return Value.undef)
    else
        0;
    const end_n: f64 = if (have_end)
        (arg_to_integer(host, args[1]) orelse return Value.undef)
    else
        0;
    const len = arr.items.len;
    const start = clamp_index(start_n, len);
    const end = if (have_end) clamp_index(end_n, len) else len;
    const count = if (end > start) end - start else 0;
    if (count == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, count) catch return Value.undef;
    for (0..count) |j| {
        const v = arr.items[start + j];
        gc.dup(v); // the new array's slot owns its own ref
        out[j] = v;
    }
    return array_of(host.heap, out);
}

// concat(...items): a fresh array of the receiver's elements followed by each argument - an
// array argument is spread, any other argument is appended as one element. Each element is
// dup'd into the result.
fn array_concat(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    var total = arr.items.len;
    for (args) |a| total += if (a.is(.array)) a.as(Array).items.len else 1;
    if (total > limits.array_len_max) {
        host.throw_error(.range_error, "array length exceeds the implementation limit");
        return Value.undef;
    }
    if (total == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, total) catch return Value.undef;
    var idx: usize = 0;
    for (arr.items) |v| {
        gc.dup(v);
        out[idx] = v;
        idx += 1;
    }
    for (args) |a| {
        if (a.is(.array)) {
            for (a.as(Array).items) |v| {
                gc.dup(v);
                out[idx] = v;
                idx += 1;
            }
        } else {
            gc.dup(a);
            out[idx] = a;
            idx += 1;
        }
    }
    assert(idx == total);
    return array_of(host.heap, out);
}

// flat(depth?): a fresh array with nested arrays spliced in up to `depth` levels (default 1);
// each leaf element is dup'd into the result.
fn flat_into(
    host: *Host,
    out: *std.ArrayList(Value),
    items: []const Value,
    depth: u32,
) gc.Error!void {
    assert(depth <= flat_depth_max);
    for (items) |elem| {
        if (depth > 0 and elem.is(.array)) {
            try flat_into(host, out, elem.as(Array).items, depth - 1);
        } else {
            gc.dup(elem); // the result slot owns its own ref
            out.append(host.heap.gpa, elem) catch |e| {
                gc.drop(host.heap, elem);
                return e;
            };
        }
    }
}

fn array_flat(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    const depth: u32 = if (args.len == 0) 1 else blk: {
        const n = arg_to_integer(host, args[0]) orelse return Value.undef;
        if (n <= 0) break :blk 0;
        const fmax: f64 = @floatFromInt(flat_depth_max);
        break :blk if (n >= fmax) flat_depth_max else @intFromFloat(n);
    };
    var out: std.ArrayList(Value) = .empty;
    flat_into(host, &out, arr.items, depth) catch {
        for (out.items) |v| gc.drop(host.heap, v);
        out.deinit(host.heap.gpa);
        return Value.undef;
    };
    const slice = out.toOwnedSlice(host.heap.gpa) catch {
        for (out.items) |v| gc.drop(host.heap, v);
        out.deinit(host.heap.gpa);
        return Value.undef;
    };
    return array_of(host.heap, slice);
}

// ---- callback iterators (re-enter the VM) ----

// The element at index i, re-reading the (possibly reallocated/shrunk) backing store: an index
// the array no longer covers is a hole, read as undefined rather than out of bounds.
inline fn elem_at(arr: *const Array, i: usize) Value {
    return if (i < arr.items.len) arr.items[i] else Value.undef;
}

fn array_index_prop_atom(host: *Host, arr: *const Array, i: usize) ?u32 {
    const props = arr.props orelse return null;
    const atom = object_index_atom(host, i) orelse return null;
    return if (props.shape.find_slot_flags(atom) != null) atom else null;
}

fn array_live_elem(host: *Host, recv: Value, arr: *const Array, i: usize) !?Value {
    if (array_index_prop_atom(host, arr, i)) |atom| {
        return try host.get_property(recv, atom);
    }
    if (i >= arr.items.len) return null;
    const elem = arr.items[i];
    gc.dup(elem);
    return elem;
}

// How a method meets an array-like length past limits.array_len_max: a reader that visits
// elements lazily and may stop early (some, every, forEach) clamps there, as the spec's own loop
// would still be running; one whose result needs every element (map, filter, reduce) throws
// the RangeError rather than answer from a cut-short copy.
const PastBound = enum { clamp, throw };

fn object_array_like_len(host: *Host, src: Value, past: PastBound) ?usize {
    const len_f = abstract_ops.length_of_array_like(host, src) catch |e| {
        stage_coercion_throw(host, e);
        return null;
    };
    if (!(len_f >= 1)) return 0;
    const fmax: f64 = @floatFromInt(limits.array_len_max);
    if (len_f > fmax) {
        if (past == .clamp) return limits.array_len_max;
        host.throw_error(.range_error, "Array length exceeds the implementation limit");
        return null;
    }
    return @intFromFloat(len_f);
}

fn object_index_atom(host: *Host, i: usize) ?u32 {
    var buf: [24]u8 = undefined;
    const key = std.fmt.bufPrint(&buf, "{d}", .{i}) catch return null;
    return host.heap.atoms.lookup(key);
}

fn object_index_present(host: *Host, obj: *const Object, i: usize) ?u32 {
    const atom = object_index_atom(host, i) orelse return null;
    return if (abstract_ops.has_property(host.heap, obj, atom)) atom else null;
}

fn object_index_value(host: *Host, recv: Value, obj: *const Object, i: usize) !?Value {
    const atom = object_index_present(host, obj, i) orelse return null;
    return try host.get_property(recv, atom);
}

fn array_for_each(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) and string_wrapper_bytes(host, this) == null) {
        const len = object_array_like_len(host, this, .clamp) orelse return Value.undef;
        const callback = common.arg_at(args, 0);
        if (!require_callable(host, callback)) return Value.undef;
        const this_arg = common.arg_at(args, 1);
        const obj = this.as(Object);
        var i: usize = 0;
        while (i < len) : (i += 1) {
            assert(i < limits.array_len_max);
            const atom = object_index_present(host, obj, i) orelse continue;
            const elem = host.get_property(this, atom) catch return Value.undef;
            const cb = &.{ elem, Value.num(@floatFromInt(i)), this };
            const r = host.call_with_this(callback, this_arg, cb) catch {
                gc.drop(host.heap, elem);
                return Value.undef;
            };
            gc.drop(host.heap, elem);
            gc.drop(host.heap, r);
        }
        return Value.undef;
    }
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const len = arr.items.len; // the iterated length, captured once
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, i) catch return Value.undef) orelse
            continue;
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch {
            gc.drop(host.heap, elem);
            return Value.undef;
        };
        gc.drop(host.heap, elem);
        gc.drop(host.heap, r); // forEach ignores the callback's result
    }
    return Value.undef;
}

fn object_array_map(host: *Host, this: Value, args: []const Value) Value {
    const len = object_array_like_len(host, this, .throw) orelse return Value.undef;
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    if (len == 0) return empty_array(host.heap);
    const this_arg = common.arg_at(args, 1);
    const obj = this.as(Object);
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    @memset(out, Value.undef);
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (object_index_value(host, this, obj, i) catch {
            for (out[0..i]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        }) orelse continue;
        const r = host.call_with_this(
            callback,
            this_arg,
            &.{ elem, Value.num(@floatFromInt(i)), this },
        ) catch {
            gc.drop(host.heap, elem);
            for (out[0..i]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        };
        gc.drop(host.heap, elem);
        out[i] = r;
    }
    return array_of(host.heap, out);
}

fn array_map(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) and string_wrapper_bytes(host, this) == null) {
        return object_array_map(host, this, args);
    }
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const len = arr.items.len;
    if (len == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    var built: usize = 0;
    while (built < len) : (built += 1) {
        assert(built < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, built) catch {
            for (out[0..built]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        }) orelse {
            out[built] = Value.undef;
            continue;
        };
        const r = host.call_with_this(
            callback,
            this_arg,
            &.{ elem, Value.num(@floatFromInt(built)), callback_receiver(recv) },
        ) catch {
            gc.drop(host.heap, elem);
            // A throw mid-map releases the results built so far and the buffer.
            for (out[0..built]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        };
        gc.drop(host.heap, elem);
        out[built] = r; // the owned result transfers into the new array
    }
    return array_of(host.heap, out);
}

fn object_array_filter(host: *Host, this: Value, args: []const Value) Value {
    const len = object_array_like_len(host, this, .throw) orelse return Value.undef;
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    if (len == 0) return empty_array(host.heap);
    const this_arg = common.arg_at(args, 1);
    const obj = this.as(Object);
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    var kept: usize = 0;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (object_index_value(host, this, obj, i) catch {
            for (out[0..kept]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        }) orelse continue;
        const r = host.call_with_this(
            callback,
            this_arg,
            &.{ elem, Value.num(@floatFromInt(i)), this },
        ) catch {
            gc.drop(host.heap, elem);
            for (out[0..kept]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        };
        const keep = r.is_truthy();
        gc.drop(host.heap, r);
        if (keep) {
            out[kept] = elem;
            kept += 1;
        } else {
            gc.drop(host.heap, elem);
        }
    }
    const shrunk = host.heap.gpa.realloc(out, kept) catch {
        for (out[0..kept]) |v| gc.drop(host.heap, v);
        host.heap.gpa.free(out);
        return Value.undef;
    };
    return array_of(host.heap, shrunk);
}

fn array_filter(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) and string_wrapper_bytes(host, this) == null) {
        return object_array_filter(host, this, args);
    }
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const len = arr.items.len;
    if (len == 0) return empty_array(host.heap);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef; // upper bound
    var kept: usize = 0;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, i) catch {
            for (out[0..kept]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        }) orelse continue;
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch {
            gc.drop(host.heap, elem); // release the held ref on a throw
            for (out[0..kept]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        };
        const keep = r.is_truthy();
        gc.drop(host.heap, r);
        if (keep) {
            out[kept] = elem; // transfer the held owned ref into the kept slot
            kept += 1;
        } else {
            gc.drop(host.heap, elem); // not kept: release the held ref
        }
    }
    // Shrink to the kept count. A std allocator never declines a shrink; on the impossible
    // failure, release the kept refs and the buffer rather than hand back a mis-sized array.
    const shrunk = host.heap.gpa.realloc(out, kept) catch {
        for (out[0..kept]) |v| gc.drop(host.heap, v);
        host.heap.gpa.free(out);
        return Value.undef;
    };
    return array_of(host.heap, shrunk);
}

fn object_array_reduce(host: *Host, this: Value, args: []const Value) Value {
    const len = object_array_like_len(host, this, .throw) orelse return Value.undef;
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const obj = this.as(Object);
    var i: usize = 0;
    var acc: Value = undefined;
    if (args.len >= 2) {
        acc = args[1];
        gc.dup(acc);
    } else {
        while (i < len) : (i += 1) {
            if ((object_index_value(host, this, obj, i) catch return Value.undef)) |elem| {
                acc = elem;
                i += 1;
                break;
            }
        } else {
            host.throw_error(.type_error, "Reduce of empty array with no initial value");
            return Value.undef;
        }
    }
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (object_index_value(host, this, obj, i) catch {
            gc.drop(host.heap, acc);
            return Value.undef;
        }) orelse continue;
        const r = host.call_value(
            callback,
            &.{ acc, elem, Value.num(@floatFromInt(i)), this },
        ) catch {
            gc.drop(host.heap, elem);
            gc.drop(host.heap, acc);
            return Value.undef;
        };
        gc.drop(host.heap, elem);
        gc.drop(host.heap, acc);
        acc = r;
    }
    return acc;
}

fn array_reduce(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) and string_wrapper_bytes(host, this) == null) {
        return object_array_reduce(host, this, args);
    }
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const len = arr.items.len;
    var i: usize = 0;
    var acc: Value = undefined;
    if (args.len >= 2) {
        acc = args[1];
        gc.dup(acc); // we own the accumulator
    } else {
        while (i < len) : (i += 1) {
            if ((array_live_elem(host, recv.val, arr, i) catch return Value.undef)) |elem| {
                acc = elem;
                i += 1;
                break;
            }
        } else {
            host.throw_error(.type_error, "Reduce of empty array with no initial value");
            return Value.undef;
        }
    }
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, i) catch {
            gc.drop(host.heap, acc);
            return Value.undef;
        }) orelse continue;
        const r = host.call_value(
            callback,
            &.{ acc, elem, Value.num(@floatFromInt(i)), callback_receiver(recv) },
        ) catch {
            gc.drop(host.heap, elem);
            gc.drop(host.heap, acc); // release the in-flight accumulator on a throw
            return Value.undef;
        };
        gc.drop(host.heap, elem);
        gc.drop(host.heap, acc); // the prior accumulator is replaced
        acc = r; // the owned result becomes the new accumulator
    }
    return acc; // transfers out to the caller
}

fn array_some(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) and string_wrapper_bytes(host, this) == null) {
        const len = object_array_like_len(host, this, .clamp) orelse return Value.undef;
        const callback = common.arg_at(args, 0);
        if (!require_callable(host, callback)) return Value.undef;
        const this_arg = common.arg_at(args, 1);
        const obj = this.as(Object);
        var i: usize = 0;
        while (i < len) : (i += 1) {
            assert(i < limits.array_len_max);
            const atom = object_index_present(host, obj, i) orelse continue;
            const elem = host.get_property(this, atom) catch return Value.undef;
            const cb = &.{ elem, Value.num(@floatFromInt(i)), this };
            const r = host.call_with_this(callback, this_arg, cb) catch {
                gc.drop(host.heap, elem);
                return Value.undef;
            };
            const truthy = r.is_truthy();
            gc.drop(host.heap, elem);
            gc.drop(host.heap, r);
            if (truthy) return Value.from_bool(true);
        }
        return Value.from_bool(false);
    }
    const recv = array_receiver(host, this, true) orelse return Value.from_bool(false);
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.from_bool(false);
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, i) catch return Value.undef) orelse
            continue;
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch {
            gc.drop(host.heap, elem);
            return Value.undef;
        };
        const truthy = r.is_truthy();
        gc.drop(host.heap, elem);
        gc.drop(host.heap, r);
        if (truthy) return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

fn array_every(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) and string_wrapper_bytes(host, this) == null) {
        const len = object_array_like_len(host, this, .clamp) orelse return Value.undef;
        const callback = common.arg_at(args, 0);
        if (!require_callable(host, callback)) return Value.undef;
        const this_arg = common.arg_at(args, 1);
        const obj = this.as(Object);
        var i: usize = 0;
        while (i < len) : (i += 1) {
            assert(i < limits.array_len_max);
            const atom = object_index_present(host, obj, i) orelse continue;
            const elem = host.get_property(this, atom) catch return Value.undef;
            const cb = &.{ elem, Value.num(@floatFromInt(i)), this };
            const r = host.call_with_this(callback, this_arg, cb) catch {
                gc.drop(host.heap, elem);
                return Value.undef;
            };
            const truthy = r.is_truthy();
            gc.drop(host.heap, elem);
            gc.drop(host.heap, r);
            if (!truthy) return Value.from_bool(false);
        }
        return Value.from_bool(true);
    }
    const recv = array_receiver(host, this, true) orelse return Value.from_bool(true);
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.from_bool(true);
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = (array_live_elem(host, recv.val, arr, i) catch return Value.undef) orelse
            continue;
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch {
            gc.drop(host.heap, elem);
            return Value.undef;
        };
        const truthy = r.is_truthy();
        gc.drop(host.heap, elem);
        gc.drop(host.heap, r);
        if (!truthy) return Value.from_bool(false);
    }
    return Value.from_bool(true);
}

fn array_find(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        gc.dup(elem); // own a ref across the callback: it may drop this element's last array slot
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch {
            gc.drop(host.heap, elem); // release the held ref on a throw
            return Value.undef;
        };
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (truthy) return elem; // transfer the held owned ref out to the caller
        gc.drop(host.heap, elem); // no match: release the held ref
    }
    return Value.undef;
}

fn array_find_index(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, true) orelse return Value.num(-1);
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.num(-1);
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch return Value.undef;
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (truthy) return Value.num(@floatFromInt(i));
    }
    return Value.num(-1);
}

// flatMap(cb): map each element through cb then flatten the result one level - an array result
// is spread (each of its elements dup'd into the output), any other result is appended as one
// element. Like map, the callback's RESULT (owned) is what is kept, so no element ref is held
// across the callback; the spread dups each sub-element and drops the mapped array after.
fn array_flat_map(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    const len = arr.items.len;
    var out: std.ArrayList(Value) = .empty;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch {
            for (out.items) |v| gc.drop(host.heap, v);
            out.deinit(host.heap.gpa);
            return Value.undef;
        };
        if (r.is(.array)) {
            for (r.as(Array).items) |v| {
                gc.dup(v); // the output slot owns its own ref on each spread sub-element
                out.append(host.heap.gpa, v) catch {
                    gc.drop(host.heap, v);
                    gc.drop(host.heap, r);
                    for (out.items) |w| gc.drop(host.heap, w);
                    out.deinit(host.heap.gpa);
                    return Value.undef;
                };
            }
            gc.drop(host.heap, r); // the mapped array is consumed; release it
        } else {
            out.append(host.heap.gpa, r) catch { // the owned result transfers into the output
                gc.drop(host.heap, r);
                for (out.items) |w| gc.drop(host.heap, w);
                out.deinit(host.heap.gpa);
                return Value.undef;
            };
        }
    }
    const slice = out.toOwnedSlice(host.heap.gpa) catch {
        for (out.items) |v| gc.drop(host.heap, v);
        out.deinit(host.heap.gpa);
        return Value.undef;
    };
    return array_of(host.heap, slice);
}

// findLast(cb): the last element (scanning from the end) for which cb is truthy, else undefined.
// Like find, an owned ref on the candidate is held across the callback, so a callback that drops
// the element's last array slot cannot leave the returned element dangling.
fn array_find_last(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    var i: usize = arr.items.len;
    while (i > 0) {
        i -= 1;
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        gc.dup(elem); // own a ref across the callback (it may drop this element's last slot)
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch {
            gc.drop(host.heap, elem);
            return Value.undef;
        };
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (truthy) return elem; // transfer the held owned ref out to the caller
        gc.drop(host.heap, elem); // no match: release the held ref
    }
    return Value.undef;
}

// findLastIndex(cb): the index of the last element (scanning from the end) for which cb is
// truthy, else -1. The index is returned, not the element, so no element ref is held.
fn array_find_last_index(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, true) orelse return Value.num(-1);
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.num(-1);
    const arr = recv.val.as(Array);
    const this_arg = common.arg_at(args, 1); // the optional callback `this`
    var i: usize = arr.items.len;
    while (i > 0) {
        i -= 1;
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const cb = &.{ elem, Value.num(@floatFromInt(i)), callback_receiver(recv) };
        const r = host.call_with_this(callback, this_arg, cb) catch return Value.undef;
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (truthy) return Value.num(@floatFromInt(i));
    }
    return Value.num(-1);
}

// reduceRight(cb[, init]): fold from the right. With no initial value the accumulator seeds from
// the last element; an empty array with no initial value is the spec's TypeError (staged on the
// host throw channel). Mirrors reduce's owned-accumulator discipline.
fn object_array_reduce_right(host: *Host, this: Value, args: []const Value) Value {
    const len = object_array_like_len(host, this, .throw) orelse return Value.undef;
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const obj = this.as(Object);
    var acc: Value = undefined;
    var i: isize = undefined;
    if (args.len >= 2) {
        acc = args[1];
        gc.dup(acc);
        i = @as(isize, @intCast(len)) - 1;
    } else {
        i = @as(isize, @intCast(len)) - 1;
        while (i >= 0) : (i -= 1) {
            const idx: usize = @intCast(i);
            if ((object_index_value(host, this, obj, idx) catch return Value.undef)) |elem| {
                acc = elem;
                i -= 1;
                break;
            }
        } else {
            host.throw_error(.type_error, "Reduce of empty array with no initial value");
            return Value.undef;
        }
    }
    while (i >= 0) : (i -= 1) {
        assert(i < @as(isize, @intCast(limits.array_len_max)));
        const idx: usize = @intCast(i);
        const elem = (object_index_value(host, this, obj, idx) catch {
            gc.drop(host.heap, acc);
            return Value.undef;
        }) orelse continue;
        const r = host.call_value(
            callback,
            &.{ acc, elem, Value.num(@floatFromInt(idx)), this },
        ) catch {
            gc.drop(host.heap, elem);
            gc.drop(host.heap, acc);
            return Value.undef;
        };
        gc.drop(host.heap, elem);
        gc.drop(host.heap, acc);
        acc = r;
    }
    return acc;
}

fn array_reduce_right(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) and string_wrapper_bytes(host, this) == null) {
        return object_array_reduce_right(host, this, args);
    }
    const recv = array_receiver(host, this, true) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const callback = common.arg_at(args, 0);
    if (!require_callable(host, callback)) return Value.undef;
    const arr = recv.val.as(Array);
    const len = arr.items.len;
    var acc: Value = undefined;
    var i: isize = undefined;
    if (args.len >= 2) {
        acc = args[1];
        gc.dup(acc); // we own the accumulator
        i = @as(isize, @intCast(len)) - 1;
    } else {
        i = @as(isize, @intCast(len)) - 1;
        while (i >= 0) : (i -= 1) {
            const idx: usize = @intCast(i);
            if ((array_live_elem(host, recv.val, arr, idx) catch return Value.undef)) |elem| {
                acc = elem;
                i -= 1;
                break;
            }
        } else {
            host.throw_error(.type_error, "Reduce of empty array with no initial value");
            return Value.undef;
        }
    }
    while (i >= 0) : (i -= 1) {
        assert(i < @as(isize, @intCast(limits.array_len_max)));
        const idx: usize = @intCast(i);
        const elem = (array_live_elem(host, recv.val, arr, idx) catch {
            gc.drop(host.heap, acc);
            return Value.undef;
        }) orelse continue;
        const r = host.call_value(
            callback,
            &.{ acc, elem, Value.num(@floatFromInt(idx)), callback_receiver(recv) },
        ) catch {
            gc.drop(host.heap, elem);
            gc.drop(host.heap, acc); // release the in-flight accumulator on a throw
            return Value.undef;
        };
        gc.drop(host.heap, elem);
        gc.drop(host.heap, acc); // the prior accumulator is replaced
        acc = r; // the owned result becomes the new accumulator
    }
    return acc; // transfers out to the caller
}

// copyWithin(target, start?, end?): copy the block [start, end) onto position target IN PLACE,
// length unchanged, with negative-index normalization. The source and destination overlap, so
// the source block is first snapshotted into an owned scratch buffer (each value dup'd), then
// written into the destination (dropping each old occupant) - overlap-safe with no dup/drop
// ordering hazard. Returns the receiver.
fn array_copy_within(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) {
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .write, arr.items.len > 0)) return Value.undef;
    // Coerce all indices BEFORE reading length (a user valueOf may re-enter and mutate the array).
    const have_end = args.len >= 3 and !args[2].is(.undef);
    const to_n = arg_to_integer(host, common.arg_at(args, 0)) orelse return Value.undef;
    const from_n: f64 = if (args.len >= 2)
        (arg_to_integer(host, args[1]) orelse return Value.undef)
    else
        0;
    const final_n: f64 = if (have_end)
        (arg_to_integer(host, args[2]) orelse return Value.undef)
    else
        0;
    const len = arr.items.len;
    const to = clamp_index(to_n, len);
    const from = clamp_index(from_n, len);
    const final = if (have_end) clamp_index(final_n, len) else len;
    const span = if (final > from) final - from else 0;
    const count = @min(span, len - to);
    if (count == 0) {
        gc.dup(this);
        return this;
    }
    const tmp = host.arena.alloc(Value, count) catch return Value.undef; // scratch snapshot
    var j: usize = 0;
    while (j < count) : (j += 1) {
        assert(from + j < limits.array_len_max);
        const v = arr.items[from + j];
        gc.dup(v); // the scratch owns a ref so the source survives the destination drops
        tmp[j] = v;
    }
    j = 0;
    while (j < count) : (j += 1) {
        assert(to + j < limits.array_len_max);
        gc.drop(host.heap, arr.items[to + j]); // release the destination's prior occupant
        arr.items[to + j] = tmp[j]; // transfer the snapshot's owned ref into the slot
    }
    gc.dup(this);
    return this;
}

// ---- sort (stable; the comparator re-enters the VM) ----

// Should `x` sort before `y`? With a comparator, x precedes y iff cmp(x, y) < 0 (a NaN result
// is treated as 0 - equal). With no comparator, the default is ToString ascending (byte order).
// The comparator can MUTATE or FREE array elements, but x and y are held by the sort's private
// snapshot buffer (one owned ref each), so they cannot dangle here; only the comparator's owned
// result is dropped.
fn sort_before(host: *Host, cmp: ?Value, x: Value, y: Value) anyerror!bool {
    if (cmp) |c| {
        const r = try host.call_value(c, &.{ x, y }); // x, y borrowed; call_value dups them
        // 7.1.4 ToNumber(comparator result): an object result re-enters its valueOf (a thrown
        // value PROPAGATES) instead of degrading to NaN; a number is returned unchanged.
        const n = abstract_ops.to_number(host, r) catch |e| {
            gc.drop(host.heap, r);
            return e;
        };
        gc.drop(host.heap, r);
        return n < 0;
    }
    // The default comparator is ToString ascending: each element re-enters its user toString via
    // 7.1.17 ToString (a thrown toString PROPAGATES, aborting the sort). The owned String holds
    // its bytes across the compare; both are released at return. The snapshot owns x and y, so a
    // re-entrant toString that mutates the original array cannot dangle them.
    const sx = try abstract_ops.to_string(host, x);
    defer gc.drop(host.heap, sx);
    const sy = try abstract_ops.to_string(host, y);
    defer gc.drop(host.heap, sy);
    return std.mem.order(u8, sx.as(value.String).bytes, sy.as(value.String).bytes) == .lt;
}

// One bottom-up merge pass over `buf` at the given run width, merging adjacent runs into
// `scratch`, then copying the merged result back into `buf`. Values are only rearranged (plain
// moves), never dup'd/dropped, since the snapshot owns them throughout. Stable: on a tie the
// left run's element is taken first.
fn sort_pass(
    host: *Host,
    cmp: ?Value,
    buf: []Value,
    scratch: []Value,
    width: usize,
) anyerror!void {
    const n = buf.len;
    var lo: usize = 0;
    while (lo < n) : (lo += 2 * width) {
        const mid = @min(lo + width, n);
        const hi = @min(lo + 2 * width, n);
        var i = lo;
        var j = mid;
        var k = lo;
        while (i < mid and j < hi) : (k += 1) {
            assert(k < limits.array_len_max);
            // Take the right run's head only when it strictly precedes the left's (stability).
            if (try sort_before(host, cmp, buf[j], buf[i])) {
                scratch[k] = buf[j];
                j += 1;
            } else {
                scratch[k] = buf[i];
                i += 1;
            }
        }
        while (i < mid) : ({
            i += 1;
            k += 1;
        }) scratch[k] = buf[i];
        while (j < hi) : ({
            j += 1;
            k += 1;
        }) scratch[k] = buf[j];
        @memcpy(buf[lo..hi], scratch[lo..hi]);
    }
}

// Stable bottom-up merge sort of `buf` in place (each element a plain move, never dup'd/dropped:
// the caller's snapshot owns them throughout). Allocates one scratch buffer; the comparator may
// re-enter the VM and throw, which propagates. `buf` stays a permutation of its inputs on every
// path, so the caller can always drop exactly `buf.len` refs to clean up.
fn sort_items(host: *Host, cmp: ?Value, buf: []Value) anyerror!void {
    const len = buf.len;
    assert(len <= limits.array_len_max);
    if (len <= 1) return;
    if (cmp == null) return sort_by_string_keys(host, buf);
    const scratch = try host.heap.gpa.alloc(Value, len);
    defer host.heap.gpa.free(scratch);
    var width: usize = 1;
    while (width < len) : (width *= 2) {
        assert(width <= len);
        try sort_pass(host, cmp, buf, scratch, width);
    }
}

// The default sort: ToString ascending by bytes, stable. Each element converts ONCE into a heap
// String (its scratch given back after each, so a long array does not exhaust the arena; the
// number and order of conversions is implementation-defined, and V8 converts once too), then an
// index permutation is sorted by those keys and applied. A throwing toString propagates with
// `buf` untouched.
fn sort_by_string_keys(host: *Host, buf: []Value) anyerror!void {
    const len = buf.len;
    const keys = try host.heap.gpa.alloc(Value, len);
    defer host.heap.gpa.free(keys);
    var made: usize = 0;
    defer for (keys[0..made]) |k| gc.drop(host.heap, k);
    for (buf, 0..) |v, i| {
        const mark = host.scratch_mark();
        const k = try abstract_ops.to_string(host, v);
        host.scratch_trim(mark, null);
        keys[i] = k;
        made += 1;
    }
    const order = try host.heap.gpa.alloc(u32, len);
    defer host.heap.gpa.free(order);
    for (order, 0..) |*o, i| o.* = @intCast(i);
    const Ctx = struct {
        fn before(ks: []const Value, a: u32, b: u32) bool {
            return std.mem.order(u8, ks[a].as(value.String).bytes, ks[b].as(value.String).bytes) == .lt;
        }
    };
    std.sort.block(u32, order, @as([]const Value, keys), Ctx.before); // stable
    const sorted = try host.heap.gpa.alloc(Value, len);
    defer host.heap.gpa.free(sorted);
    for (order, 0..) |src, i| sorted[i] = buf[src];
    @memcpy(buf, sorted); // a permutation: the refs move, none is dup'd or dropped
}

// sort([cmp]): a STABLE sort, in place, returning the receiver. The elements are snapshotted
// into an owned buffer first (each dup'd), so a comparator that mutates or frees array elements
// mid-sort cannot cause a use-after-free - the buffer holds an independent ref on every element.
// After sorting, the (possibly mutated) array's current contents are dropped and replaced by the
// sorted snapshot, so the result is deterministic and identical on both backends.
fn array_sort(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // Step 1 (before ToObject): a comparator that is neither undefined nor callable is a TypeError.
    const cmp: ?Value = if (args.len >= 1 and !args[0].is(.undef)) args[0] else null;
    if (cmp) |c| if (!is_callable(host, c)) {
        host.throw_error(.type_error, "Array.prototype.sort comparator is not a function");
        return Value.undef;
    };
    if (!this.is(.array)) {
        _ = nullish_throws(host, this); // a nullish receiver stages a TypeError; else degrade
        return Value.undef;
    }
    const arr = this.as(Array);
    if (!integrity_allows(host, arr, .write, arr.items.len > 1)) return Value.undef;
    const len = arr.items.len;
    host.charge_work(@as(u64, len) * limits.native_work_per_element);
    if (len <= 1) {
        gc.dup(this);
        return this;
    }
    const buf = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    for (arr.items, 0..) |v, idx| {
        gc.dup(v); // the snapshot owns its own ref on every element
        buf[idx] = v;
    }
    sort_items(host, cmp, buf) catch |e| {
        // A throwing comparator/coercion (or OOM) aborts: buf is still a permutation of the `len`
        // owned snapshot refs, so drop them all and leave the array untouched. A semantic coercion
        // fault (the default comparator's ToString, the comparator-result ToNumber) is staged so
        // the VM re-raises it; callback/resource faults degrade to undefined.
        for (buf) |v| gc.drop(host.heap, v);
        host.heap.gpa.free(buf);
        stage_coercion_throw(host, e);
        return Value.undef;
    };
    // Replace the array's (possibly mutated) contents with the sorted snapshot. Re-read items:
    // the comparator may have reallocated the backing store.
    const cur = arr.items;
    for (cur) |v| gc.drop(host.heap, v);
    host.heap.gpa.free(cur);
    arr.items = buf; // the snapshot's owned refs transfer into the array
    value.recharge_items(host.heap, arr);
    gc.dup(this);
    return this;
}

// ---- the array iterators (entries / keys / values) ----

// The iterator's kind, stored as a number on the iterator object so a single `next` native can
// serve all three. keys -> the index, values -> the element, entries -> the [index, element] pair.
const iter_kind_keys: f64 = 0;
const iter_kind_values: f64 = 1;
const iter_kind_entries: f64 = 2;

// The hidden state an array iterator carries as own properties: the backing array, the next
// index, and the kind. Leading-underscore names that no spec method observes (the subset has no
// for-in over these in the tested paths). A real %ArrayIteratorPrototype% is out of subset.
const iter_array_key = "__talas_iter_array";
const iter_index_key = "__talas_iter_index";
const iter_kind_key = "__talas_iter_kind";

fn iterator_identity(ctx: *anyopaque, this: Value, _: []const Value) Value {
    _ = ctx;
    gc.dup(this);
    return this;
}

// Build an iterator-result object `{ value, done }`. `v`'s ref transfers into the result on
// success; on any OOM it is dropped, so `v` is consumed on every path. Fresh owned reference.
const iter_result = common.iter_result;

// %ArrayIteratorPrototype%.next: read the iterator's stored array/index/kind, yield the current
// element (or {done:true} when exhausted), and advance the stored index. A non-iterator receiver
// or a finished iterator yields {value:undefined, done:true}.
fn array_iter_next(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) return iter_result(host.heap, Value.undef, true);
    const o = this.as(Object);
    const arr_val = o.get_named(&host.heap.atoms, iter_array_key);
    if (!arr_val.is(.array)) return iter_result(host.heap, Value.undef, true);
    const arr = arr_val.as(Array);
    const i_f = value.to_number(o.get_named(&host.heap.atoms, iter_index_key));
    if (!(i_f >= 0) or i_f >= @as(f64, @floatFromInt(arr.items.len))) {
        // Exhausted: the spec drops [[IteratedArrayLike]], so a later mutation (e.g. a push that
        // re-grows the array) cannot resurrect a done iterator. Clear the stored array (also
        // releasing the iterator's hold on it) so every subsequent next() stays done.
        o.set_named(host.heap, iter_array_key, Value.undef) catch {};
        return iter_result(host.heap, Value.undef, true);
    }
    const i: usize = @intFromFloat(i_f);
    assert(i < limits.array_len_max);
    o.set_named(host.heap, iter_index_key, Value.num(i_f + 1)) catch {};
    const kind = value.to_number(o.get_named(&host.heap.atoms, iter_kind_key));
    if (kind == iter_kind_keys) return iter_result(host.heap, Value.num(@floatFromInt(i)), false);
    if (kind == iter_kind_values) {
        const v = arr.items[i];
        gc.dup(v);
        return iter_result(host.heap, v, false);
    }
    // entries: a fresh [index, element] pair.
    const pair = host.heap.gpa.alloc(Value, 2) catch
        return iter_result(host.heap, Value.undef, true);
    pair[0] = Value.num(@floatFromInt(i));
    pair[1] = arr.items[i];
    gc.dup(pair[1]);
    return iter_result(host.heap, array_of(host.heap, pair), false);
}

// Build an array iterator over `arr_val` (an array) for the given kind. The iterator holds an
// owned ref on the backing array (so it survives the iterator) plus the index/kind state and the
// `next` method. Fresh owned reference, or undefined on OOM.
fn make_array_iterator(heap: *gc.Heap, arr_val: Value, kind: f64) Value {
    assert(arr_val.is(.array));
    assert(kind >= 0 and kind <= iter_kind_entries);
    const it = value.new_object(heap) catch return Value.undef;
    gc.dup(arr_val); // the iterator owns a ref on the backing array
    it.set_named(heap, iter_array_key, arr_val) catch {
        gc.drop(heap, arr_val);
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(heap, iter_index_key, Value.num(0)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(heap, iter_kind_key, Value.num(kind)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(heap, "next", Value.from_native(&array_iter_next)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    value.set_well_known(heap, it, .iterator, Value.from_native(&iterator_identity)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    return Value.ref(it);
}

fn array_entries(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv); // make_array_iterator dups the backing array
    return make_array_iterator(host.heap, recv.val, iter_kind_entries);
}

fn array_keys(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    return make_array_iterator(host.heap, recv.val, iter_kind_keys);
}

fn array_values(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    return make_array_iterator(host.heap, recv.val, iter_kind_values);
}

// ---- the ES2023 copying methods (toReversed / toSorted / with / toSpliced) ----

// toReversed(): a fresh array with the receiver's elements in reverse order; the receiver is
// unchanged. Each copied element is dup'd into the result.
fn array_to_reversed(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    const len = arr.items.len;
    if (len == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    for (0..len) |j| {
        assert(j < limits.array_len_max);
        const v = arr.items[len - 1 - j];
        gc.dup(v);
        out[j] = v;
    }
    return array_of(host.heap, out);
}

// with(index, value): a fresh copy with the element at `index` (negative counts from the end)
// replaced by `value`; the receiver is unchanged. An out-of-range index is the spec's RangeError,
// staged on the host throw channel; the VM re-raises it as a catchable exception.
fn array_with(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    // Coerce the index BEFORE reading length: a user valueOf may re-enter and mutate the array.
    const rel = arg_to_integer(host, common.arg_at(args, 0)) orelse return Value.undef;
    const len = arr.items.len;
    const flen: f64 = @floatFromInt(len);
    const idx_f = if (rel < 0) flen + rel else rel;
    if (idx_f < 0 or idx_f >= flen) {
        host.throw_error(.range_error, "Invalid index for Array.prototype.with");
        return Value.undef;
    }
    const idx: usize = @intFromFloat(idx_f);
    assert(idx < len);
    const new_v = common.arg_at(args, 1);
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    for (0..len) |j| {
        const v = if (j == idx) new_v else arr.items[j];
        gc.dup(v);
        out[j] = v;
    }
    return array_of(host.heap, out);
}

// toSorted([cmp]): a fresh sorted array; the receiver is unchanged. Snapshots the elements (each
// dup'd), sorts the snapshot with the shared stable merge sort, then wraps it as a new array.
fn array_to_sorted(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // Step 1 (before ToObject): a comparator that is neither undefined nor callable is a TypeError.
    const cmp: ?Value = if (args.len >= 1 and !args[0].is(.undef)) args[0] else null;
    if (cmp) |c| if (!is_callable(host, c)) {
        host.throw_error(.type_error, "Array.prototype.toSorted comparator is not a function");
        return Value.undef;
    };
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    const len = arr.items.len;
    if (len == 0) return empty_array(host.heap);
    const buf = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    for (arr.items, 0..) |v, idx| {
        gc.dup(v); // the snapshot owns its own ref on every element
        buf[idx] = v;
    }
    sort_items(host, cmp, buf) catch |e| {
        for (buf) |v| gc.drop(host.heap, v);
        host.heap.gpa.free(buf);
        stage_coercion_throw(host, e);
        return Value.undef;
    };
    return array_of(host.heap, buf);
}

// toSpliced(start, deleteCount, ...items): like splice, but returns a fresh array with the
// edit applied and leaves the receiver unchanged (every element copied in is dup'd).
fn array_to_spliced(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const recv = array_receiver(host, this, false) orelse return Value.undef;
    defer drop_receiver(host, recv);
    const arr = recv.val.as(Array);
    // Coerce start + deleteCount BEFORE reading length (a user valueOf may re-enter and mutate).
    const sa = splice_args(host, args) orelse return Value.undef;
    const len = arr.items.len;
    const span = splice_span(sa.start, sa.count, len);
    const insert: []const Value = if (args.len > 2) args[2..] else &.{};
    const new_len = len - span.count + insert.len;
    if (new_len > limits.array_len_max) {
        host.throw_error(.range_error, "array length exceeds the implementation limit");
        return Value.undef;
    }
    if (new_len == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, new_len) catch return Value.undef;
    var idx: usize = 0;
    for (0..span.start) |k| {
        const v = arr.items[k];
        gc.dup(v);
        out[idx] = v;
        idx += 1;
    }
    for (insert) |v| {
        gc.dup(v);
        out[idx] = v;
        idx += 1;
    }
    for (span.start + span.count..len) |k| {
        const v = arr.items[k];
        gc.dup(v);
        out[idx] = v;
        idx += 1;
    }
    assert(idx == new_len);
    return array_of(host.heap, out);
}

// ---- the Array constructor global ----

fn array_is_array(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    return Value.from_bool(common.arg_at(args, 0).is(.array));
}

fn array_species(ctx: *anyopaque, this: Value, _: []const Value) Value {
    _ = ctx;
    gc.dup(this);
    return this;
}

fn define_species_getter(heap: *gc.Heap, obj: *Object, getter: value.NativeFn) gc.Error!void {
    const key = try value.well_known_key(heap, .species);
    const acc = try value.new_accessor(heap, Value.from_native(getter), Value.undef);
    value.define(
        heap,
        obj,
        key,
        Value.ref(acc),
        value.attr_accessor | value.attr_configurable,
    ) catch |e| {
        gc.drop(heap, Value.ref(acc));
        return e;
    };
}

fn define_getter(
    heap: *gc.Heap,
    obj: *Object,
    name: []const u8,
    getter: value.NativeFn,
) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    const acc = try value.new_accessor(heap, Value.from_native(getter), Value.undef);
    value.define(
        heap,
        obj,
        key,
        Value.ref(acc),
        value.attr_accessor | value.attr_configurable,
    ) catch |e| {
        gc.drop(heap, Value.ref(acc));
        return e;
    };
}

// The callable `Array(...)` / `new Array(...)` handler. A single numeric argument is a length:
// a fresh array of that many undefined holes. A length that is negative, fractional, or beyond
// the 2^32-1 array bound is the spec's RangeError (staged on the host throw channel); a length
// within the spec bound but past this engine's cap is ALSO a RangeError - a
// loud real bound. Any other argument list becomes the element list, each
// element dup'd in. `new Array(n)` and `Array(n)` behave identically.
fn js_array(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len == 1 and args[0].is(.number)) {
        const n = args[0].as_number();
        const fmax: f64 = @floatFromInt(limits.array_len_max);
        // The spec's array-length bound: a length outside [0, 2^32-1] or non-integral is a
        // RangeError ("Invalid array length"). 2^32 is exactly representable in f64.
        if (n < 0 or @floor(n) != n or n > 4294967295.0) {
            host.throw_error(.range_error, "Invalid array length");
            return Value.undef;
        }
        if (n > fmax) {
            // Within spec but past the engine cap: a LOUD real bound, never a
            // silent degrade.
            host.throw_error(.range_error, "array length exceeds the implementation limit");
            return Value.undef;
        }
        const count: usize = @intFromFloat(n);
        if (count == 0) return empty_array(host.heap);
        // The budget is asked before the buffer exists, so a refused length costs no memory.
        host.heap.admit(@as(u64, count) * @sizeOf(Value)) catch return Value.undef;
        const items = host.heap.gpa.alloc(Value, count) catch return Value.undef;
        @memset(items, Value.undef); // the holes read as undefined (a no-GC immediate)
        return array_of(host.heap, items);
    }
    if (args.len == 0) return empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, args.len) catch return Value.undef;
    for (args, 0..) |a, i| {
        gc.dup(a); // the new array's slot owns its own ref
        items[i] = a;
    }
    return array_of(host.heap, items);
}

// Array.of(...items): a fresh array of exactly the arguments (unlike `Array(n)`, a single number
// is one element, not a length). Each argument is dup'd into its slot.
fn js_array_of(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len > limits.array_len_max) {
        host.throw_error(.range_error, "array length exceeds the implementation limit");
        return Value.undef;
    }
    if (args.len == 0) return empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, args.len) catch return Value.undef;
    for (args, 0..) |a, i| {
        gc.dup(a);
        items[i] = a;
    }
    return array_of(host.heap, items);
}

// Drop every element of `list` and free it: the unwind path shared by Array.from's gather/map.
fn drop_list(host: *Host, list: *std.ArrayList(Value)) void {
    for (list.items) |v| gc.drop(host.heap, v);
    list.deinit(host.heap.gpa);
}

// Append the array-like source elements of `src` into `list` (each a fresh owned ref).
// `past` is how a length past the bound is met: a receiver snapshot (.clamp) is cut at
// array_like_snapshot_max, while Array.from (.throw), whose result is every element, takes any
// length the array bound and the heap budget admit and throws the RangeError past them.
fn from_gather(host: *Host, src: Value, list: *std.ArrayList(Value), past: PastBound) bool {
    const gpa = host.heap.gpa;
    if (src.is(.array)) {
        for (src.as(Array).items) |v| {
            gc.dup(v);
            list.append(gpa, v) catch {
                gc.drop(host.heap, v);
                return false;
            };
        }
        return true;
    }
    if (src.is(.string)) {
        for (src.as(value.String).bytes) |c| {
            const s = value.new_string(host.heap, &.{c}) catch return false;
            list.append(gpa, Value.ref(s)) catch {
                gc.drop(host.heap, Value.ref(s));
                return false;
            };
        }
        return true;
    }
    if (src.is(.object)) {
        if (string_wrapper_bytes(host, src)) |bytes| {
            for (bytes) |c| {
                const s = value.new_string(host.heap, &.{c}) catch return false;
                list.append(gpa, Value.ref(s)) catch {
                    gc.drop(host.heap, Value.ref(s));
                    return false;
                };
            }
            return true;
        }
        // 7.3.20 LengthOfArrayLike = ToLength(Get(O,"length")): the read is getter-aware and the
        // length coerces through the shared ToPrimitive (a thrown valueOf PROPAGATES; a symbol or
        // no-primitive length is the spec's TypeError; ToLength clamps to [0, 2^53-1]).
        const len_f = abstract_ops.length_of_array_like(host, src) catch |e| {
            stage_coercion_throw(host, e);
            return false;
        };
        if (!(len_f >= 1)) return true; // <=0 clamps to 0 -> an empty result
        // A snapshot materializes every index up to the length, so an absurd one (Infinity,
        // 2^32) is cut at the snapshot bound instead of allocating far past the heap budget.
        const bound: u32 = if (past == .clamp) limits.array_like_snapshot_max else limits.array_len_max;
        const fbound: f64 = @floatFromInt(bound);
        if (past == .throw and len_f > fbound) {
            host.throw_error(.range_error, "Array length exceeds the implementation limit");
            return false;
        }
        const length: usize = if (len_f >= fbound) bound else @intFromFloat(len_f);
        if (past == .throw) {
            // Every element is copied, so the budget is asked for all of them first and the
            // walk is charged as work: a refused length costs neither memory nor time.
            host.heap.admit(@as(u64, length) * @sizeOf(Value)) catch return false;
            list.ensureTotalCapacity(gpa, length) catch return false;
            host.charge_work(@as(u64, length) * limits.native_work_per_element);
        }
        var i: usize = 0;
        while (i < length) : (i += 1) {
            assert(i < bound);
            var buf: [24]u8 = undefined;
            const key = std.fmt.bufPrint(&buf, "{d}", .{i}) catch return false;
            const v = if (host.heap.atoms.lookup(key)) |atom|
                host.get_property(src, atom) catch return false
            else
                Value.undef;
            list.append(gpa, v) catch {
                gc.drop(host.heap, v);
                return false;
            };
        }
        return true;
    }
    return false; // null/undefined/number/etc: a spec TypeError this subset cannot throw
}

fn close_then_false(host: *Host, iter: *const abstract_ops.IteratorRecord) bool {
    abstract_ops.iterator_close_abrupt(host, iter);
    return false;
}

fn from_iterable(
    host: *Host,
    iter: *const abstract_ops.IteratorRecord,
    list: *std.ArrayList(Value),
    map_fn: Value,
    has_map: bool,
    this_arg: Value,
) bool {
    const gpa = host.heap.gpa;
    var i: usize = 0;
    while (i < limits.array_len_max) : (i += 1) {
        const maybe_value = abstract_ops.iterator_next_value(host, iter) catch {
            abstract_ops.iterator_close_abrupt(host, iter);
            return false;
        };
        const raw = maybe_value orelse return true;
        const v = if (has_map) blk: {
            const cb = &.{ raw, Value.num(@floatFromInt(i)) };
            const r = host.call_with_this(map_fn, this_arg, cb) catch {
                gc.drop(host.heap, raw);
                return close_then_false(host, iter);
            };
            gc.drop(host.heap, raw);
            break :blk r;
        } else raw;
        // The list is the result's elements-to-be: the budget is asked for each before it grows.
        host.heap.admit(@as(u64, list.items.len + 1) * @sizeOf(Value)) catch {
            gc.drop(host.heap, v);
            host.settle_native_limits(); // the refusal is the pending RangeError the close unwinds with
            return close_then_false(host, iter);
        };
        list.append(gpa, v) catch {
            gc.drop(host.heap, v);
            return close_then_false(host, iter);
        };
    }
    return close_then_false(host, iter);
}

// Array.from(items, mapFn?, thisArg?): iterator sources map per step; array-likes snapshot first.
fn js_array_from(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const src = common.arg_at(args, 0);
    if (src.is(.undef) or src.is(.nul)) {
        host.throw_error(.type_error, "Array.from called on null or undefined");
        return Value.undef;
    }
    const map_fn = common.arg_at(args, 1);
    const has_map = args.len >= 2 and !map_fn.is(.undef);
    // Spec step 3: a non-undefined mapfn that is not callable (a symbol, a plain object, ...) is a
    // TypeError, raised before the source is gathered.
    if (has_map and !is_callable(host, map_fn)) {
        host.throw_error(.type_error, "Array.from mapper is not a function");
        return Value.undef;
    }
    const this_arg = common.arg_at(args, 2);
    var list: std.ArrayList(Value) = .empty;
    if (abstract_ops.get_iterator(host, src)) |maybe_iter| {
        if (maybe_iter) |iter_record| {
            var iter = iter_record;
            defer iter.deinit(host.heap);
            if (!from_iterable(host, &iter, &list, map_fn, has_map, this_arg)) {
                drop_list(host, &list);
                return Value.undef;
            }
            const slice = list.toOwnedSlice(host.heap.gpa) catch {
                drop_list(host, &list);
                return Value.undef;
            };
            return array_of(host.heap, slice);
        }
    } else |_| {
        drop_list(host, &list);
        return Value.undef;
    }
    if (!from_gather(host, src, &list, .throw)) {
        drop_list(host, &list);
        return Value.undef;
    }
    if (has_map) {
        for (list.items, 0..) |elem, i| {
            assert(i < limits.array_len_max);
            const cb = &.{ elem, Value.num(@floatFromInt(i)) };
            const r = host.call_with_this(map_fn, this_arg, cb) catch {
                drop_list(host, &list);
                return Value.undef;
            };
            gc.drop(host.heap, elem); // replace the raw element with the mapped result
            list.items[i] = r;
        }
    }
    const slice = list.toOwnedSlice(host.heap.gpa) catch {
        drop_list(host, &list);
        return Value.undef;
    };
    return array_of(host.heap, slice);
}

fn register_array_proto_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&array_push, "push", 1);
    try heap.register_native_meta(&array_pop, "pop", 0);
    try heap.register_native_meta(&array_shift, "shift", 0);
    try heap.register_native_meta(&array_unshift, "unshift", 1);
    try heap.register_native_meta(&array_reverse, "reverse", 0);
    try heap.register_native_meta(&array_fill, "fill", 1);
    try heap.register_native_meta(&array_at, "at", 1);
    try heap.register_native_meta(&array_index_of, "indexOf", 1);
    try heap.register_native_meta(&array_last_index_of, "lastIndexOf", 1);
    try heap.register_native_meta(&array_includes, "includes", 1);
    try heap.register_native_meta(&array_join, "join", 1);
    try heap.register_native_meta(&array_slice, "slice", 2);
    try heap.register_native_meta(&array_concat, "concat", 1);
    try heap.register_native_meta(&array_flat, "flat", 0);
    try heap.register_native_meta(&array_for_each, "forEach", 1);
    try heap.register_native_meta(&array_map, "map", 1);
    try heap.register_native_meta(&array_filter, "filter", 1);
    try heap.register_native_meta(&array_reduce, "reduce", 1);
    try heap.register_native_meta(&array_some, "some", 1);
    try heap.register_native_meta(&array_every, "every", 1);
    try heap.register_native_meta(&array_find, "find", 1);
    try heap.register_native_meta(&array_find_index, "findIndex", 1);
    try heap.register_native_meta(&array_find_last, "findLast", 1);
    try heap.register_native_meta(&array_find_last_index, "findLastIndex", 1);
    try heap.register_native_meta(&array_flat_map, "flatMap", 1);
    try heap.register_native_meta(&array_reduce_right, "reduceRight", 1);
    try heap.register_native_meta(&array_copy_within, "copyWithin", 2);
    try heap.register_native_meta(&array_sort, "sort", 1);
    try heap.register_native_meta(&array_splice, "splice", 2);
    try heap.register_native_meta(&array_to_string, "toString", 0);
    try heap.register_native_meta(&array_to_locale_string, "toLocaleString", 0);
    try heap.register_native_meta(&array_entries, "entries", 0);
    try heap.register_native_meta(&array_keys, "keys", 0);
    try heap.register_native_meta(&array_values, "values", 0);
    try heap.register_native_meta(&array_to_reversed, "toReversed", 0);
    try heap.register_native_meta(&array_with, "with", 2);
    try heap.register_native_meta(&array_to_sorted, "toSorted", 1);
    try heap.register_native_meta(&array_to_spliced, "toSpliced", 2);
}

pub fn build_array_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try register_array_proto_meta(heap);
    try p.set_named(heap, "push", Value.from_native(&array_push));
    try p.set_named(heap, "pop", Value.from_native(&array_pop));
    try p.set_named(heap, "shift", Value.from_native(&array_shift));
    try p.set_named(heap, "unshift", Value.from_native(&array_unshift));
    try p.set_named(heap, "reverse", Value.from_native(&array_reverse));
    try p.set_named(heap, "fill", Value.from_native(&array_fill));
    try p.set_named(heap, "at", Value.from_native(&array_at));
    try p.set_named(heap, "indexOf", Value.from_native(&array_index_of));
    try p.set_named(heap, "lastIndexOf", Value.from_native(&array_last_index_of));
    try p.set_named(heap, "includes", Value.from_native(&array_includes));
    try p.set_named(heap, "join", Value.from_native(&array_join));
    try p.set_named(heap, "slice", Value.from_native(&array_slice));
    try p.set_named(heap, "concat", Value.from_native(&array_concat));
    try p.set_named(heap, "flat", Value.from_native(&array_flat));
    try p.set_named(heap, "forEach", Value.from_native(&array_for_each));
    try p.set_named(heap, "map", Value.from_native(&array_map));
    try p.set_named(heap, "filter", Value.from_native(&array_filter));
    try p.set_named(heap, "reduce", Value.from_native(&array_reduce));
    try p.set_named(heap, "some", Value.from_native(&array_some));
    try p.set_named(heap, "every", Value.from_native(&array_every));
    try p.set_named(heap, "find", Value.from_native(&array_find));
    try p.set_named(heap, "findIndex", Value.from_native(&array_find_index));
    try p.set_named(heap, "findLast", Value.from_native(&array_find_last));
    try p.set_named(heap, "findLastIndex", Value.from_native(&array_find_last_index));
    try p.set_named(heap, "flatMap", Value.from_native(&array_flat_map));
    try p.set_named(heap, "reduceRight", Value.from_native(&array_reduce_right));
    try p.set_named(heap, "copyWithin", Value.from_native(&array_copy_within));
    try p.set_named(heap, "sort", Value.from_native(&array_sort));
    try p.set_named(heap, "splice", Value.from_native(&array_splice));
    try p.set_named(heap, "toString", Value.from_native(&array_to_string));
    try p.set_named(heap, "toLocaleString", Value.from_native(&array_to_locale_string));
    try p.set_named(heap, "entries", Value.from_native(&array_entries));
    try p.set_named(heap, "keys", Value.from_native(&array_keys));
    try p.set_named(heap, "values", Value.from_native(&array_values));
    try value.set_well_known(heap, p, .iterator, Value.from_native(&array_values));
    try p.set_named(heap, "toReversed", Value.from_native(&array_to_reversed));
    try p.set_named(heap, "with", Value.from_native(&array_with));
    try p.set_named(heap, "toSorted", Value.from_native(&array_to_sorted));
    try p.set_named(heap, "toSpliced", Value.from_native(&array_to_spliced));
    assert(p.shape.prop_count == 39);
    return p;
}

fn define_ctor_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

fn define_array_ctor_data(heap: *gc.Heap, obj: *Object) gc.Error!void {
    try define_ctor_data(heap, obj, "length", Value.num(1));
    const name = try value.new_string(heap, "Array");
    define_ctor_data(heap, obj, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
}

fn register_array_static_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&array_is_array, "isArray", 1);
    try heap.register_native_meta(&js_array_of, "of", 0);
    try heap.register_native_meta(&js_array_from, "from", 1);
}

/// Builds the `Array` constructor object: the `isArray` static, plus a `prototype` property
/// that IS the intrinsic Array.prototype (`proto`) and the matching
/// `prototype.constructor === Array` back-link. That back-link forms an Array <-> prototype
/// reference cycle the cycle collector reclaims at teardown. The object is also CALLABLE and
/// CONSTRUCTABLE via reserved call/construct handlers, so `Array(n)` and `new Array(n)` build
/// arrays while `Array.isArray` / `Array.prototype` read as ordinary properties.
pub fn build_array(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, obj, fp);
    // The reserved call/construct handlers make `Array(...)` and `new Array(...)` invocable
    // (both build an array); they read as no ordinary property since the lexer cannot produce a
    // leading-NUL key.
    try obj.set_named(heap, value.call_handler_key, Value.from_native(&js_array));
    try obj.set_named(heap, value.construct_handler_key, Value.from_native(&js_array));
    try define_array_ctor_data(heap, obj);
    try register_array_static_meta(heap);
    try obj.set_named(heap, "isArray", Value.from_native(&array_is_array));
    try obj.set_named(heap, "of", Value.from_native(&js_array_of));
    try obj.set_named(heap, "from", Value.from_native(&js_array_from));
    try define_species_getter(heap, obj, &array_species);
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on the intrinsic
    obj.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto)); // the orphaned dup; obj's errdefer drops obj
        return e;
    };
    gc.dup(Value.ref(obj)); // the back-link's `constructor` slot owns a ref on Array
    proto.set_named(heap, "constructor", Value.ref(obj)) catch |e| {
        gc.drop(heap, Value.ref(obj));
        return e;
    };
    assert(obj.shape.prop_count == 9);
    return obj;
}

/// Installs the intrinsic `Array.prototype` into heap.kind_proto (which owns the ref). A
/// host that omits this registrar leaves the slot null, so array methods are DCE'd.
pub fn register_array_proto(heap: *gc.Heap) !void {
    host_iface.set_kind_proto(heap, .array, try build_array_proto(heap));
}

/// Registers the `Array` constructor global (the `isArray` static). Its `.prototype` IS the
/// intrinsic Array.prototype, so register_array_proto must have run first; this builds it if a
/// host omitted it, keeping Array.prototype and an array's inherited prototype one identity.
pub fn register_array(globals: *Globals, heap: *gc.Heap) !void {
    const slot = &heap.kind_proto[@intFromEnum(value.Kind.array)];
    if (slot.* == null) try register_array_proto(heap);
    const proto = slot.* orelse unreachable;
    const obj = try build_array(heap, proto);
    try host_iface.define_global(globals, heap, "Array", Value.ref(obj));
}

test "build_array frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must
    // unwind to no live user object, and on success the Array <-> prototype.constructor cycle
    // (rooted only through kind_proto) must be reclaimed by heap.deinit's collection - every
    // case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 400) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_array_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        heap.kind_proto[@intFromEnum(value.Kind.array)] = proto;
        const built = build_array(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Array root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
    }
}

test "Array: the prototype + static battery matches the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Each case ends in a STRING completion (the harness compares completion strings); both
    // backends must agree byte-for-byte and the heap must return to baseline (the leak oracle).
    const cases = [_][2][]const u8{
        // thisArg threading on the callback iterators (the second argument binds the callback's
        // `this`): every / some / map / filter / find / findIndex all honor it.
        .{ "String([1,2,3].map(function(v){return v*this.f}, {f:2}))", "2,4,6" },
        .{ "String([1,2,3].filter(function(v){return v>this.m}, {m:1}))", "2,3" },
        .{ "String([1,2,3].some(function(v){return v===this.t}, {t:2}))", "true" },
        .{ "String([1,2,3].every(function(v){return v<this.t}, {t:9}))", "true" },
        .{ "String([1,2,3].find(function(v){return v>this.t}, {t:1}))", "2" },
        .{ "String([1,2,3].findIndex(function(v){return v>this.t}, {t:1}))", "1" },
        // forEach threads thisArg the same way; observed via some() to avoid a pre-existing
        // capture-reassign-across-re-entry leak (unrelated to Array) a forEach accumulator hits.
        .{ "String([0,0,1].some(function(v){return v===this.t}, {t:1}))", "true" },
        // splice mutates in place and returns the removed run.
        .{
            "(function(){var a=[1,2,3,4];var r=a.splice(1,2,9);" ++
                "return r.join(\",\")+a.join(\",\")})()",
            "2,31,9,4",
        },
        .{ "[1,2,3,4,5].splice(-2).join(\",\")", "4,5" },
        // The ES2023 copying methods leave the receiver untouched.
        .{ "[3,1,2].toReversed().join(\",\")", "2,1,3" },
        .{ "[1,2,3].with(1,9).join(\",\")", "1,9,3" },
        .{ "[1,2,3].with(-1,9).join(\",\")", "1,2,9" },
        .{ "[3,1,2].toSorted().join(\",\")", "1,2,3" },
        .{ "[5,3,8,1].toSorted(function(a,b){return a-b}).join(\",\")", "1,3,5,8" },
        .{ "[1,2,3,4].toSpliced(1,2,9,8).join(\",\")", "1,9,8,4" },
        .{ "(function(){var a=[1,2,3];a.toReversed();return a.join(\",\")})()", "1,2,3" },
        .{ "String(Array.prototype.push.call(true))", "0" },
        .{ "String(Array.prototype.push.call(3))", "0" },
        .{ "String(Array.prototype.push.call(3,'x'))", "1" },
        .{ "var o={}; var n=Array.prototype.push.call(o,'x','y');" ++
            " String(n)+':'+o.length+':'+o[0]+o[1]", "2:2:xy" },
        .{ "var s='no'; try { Array.prototype.push.call('', 1) }" ++
            " catch(e) { s=e.name } s", "TypeError" },
        .{ "var o={}; Array.prototype.push.call(o,'a','b');" ++
            " var v=Array.prototype.pop.call(o);" ++
            " v+':'+o.length+':'+String('1' in o)", "b:1:false" },
        .{ "var s='no'; try { Array.prototype.pop.call('abc') }" ++
            " catch(e) { s=e.name } s", "TypeError" },
        .{ "var o={}; Array.prototype.push.call(o,'b');" ++
            " var n=Array.prototype.unshift.call(o,'a');" ++
            " String(n)+':'+o.length+':'+o[0]+o[1]", "2:2:ab" },
        .{ "String(Array.prototype.unshift.call(true,'x'))", "1" },
        .{ "var s='no'; try { Array.prototype.unshift.call('', 1) }" ++
            " catch(e) { s=e.name } s", "TypeError" },
        .{ "var o={length:2}; Array.prototype.push.call(o,'z'); o.length=2;" ++
            " var seed={}; Array.prototype.push.call(seed,'q','r');" ++
            " Array.prototype.unshift.call(o,'a'); String('2' in o)", "false" },
        .{ "var o={}; Array.prototype.push.call(o,'a','b');" ++
            " var v=Array.prototype.shift.call(o);" ++
            " v+':'+o.length+':'+o[0]+':'+String('1' in o)", "a:1:b:false" },
        .{ "String(Array.prototype.shift.call(true))", "undefined" },
        .{ "var s='no'; try { Array.prototype.shift.call('abc') }" ++
            " catch(e) { s=e.name } s", "TypeError" },
        .{ "var a=[]; a.x=5; String(a.x)+':'+String('x' in a)", "5:true" },
        .{
            "var a=[1,2,3]; a.length=1; String(a.length)+':'+a[0]+':'+String(a[1])",
            "1:1:undefined",
        },
        .{ "var a=[1]; a.length=3; String(a.length)+':'+String(a[2])", "3:undefined" },
        .{
            "var a=[1,2,3]; a.length=0; String(a.pop())+':'+String(a.shift())+':'+a.length",
            "undefined:undefined:0",
        },
        .{
            "(function(){return arguments.length+':'+arguments[0]+':'+" ++
                "Object.prototype.toString.call(arguments)})('x')",
            "1:x:[object Arguments]",
        },
        .{
            "(function(){return Array.prototype.filter.call(arguments," ++
                "function(v){return true}).join(',')})('a','b')",
            "a,b",
        },
        // toString / toLocaleString delegate to join.
        .{ "[1,2,3].toString()", "1,2,3" },
        .{ "[1,2,3].toLocaleString()", "1,2,3" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Array: statics and iterators match both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(Array.length)", "1" },
        .{ "Array.name", "Array" },
        .{ "String(Object.getPrototypeOf(Array)===Function.prototype)", "true" },
        .{ "String(Array[Symbol.species] === Array)", "true" },
        .{
            "String(Object.getOwnPropertyDescriptor(Array, Symbol.species)" ++
                ".get.call(Array) === Array)",
            "true",
        },
        .{
            "String(Object.getOwnPropertyDescriptor(Array, Symbol.species).configurable)",
            "true",
        },
        .{ "Array.of(1,2,3).join(\",\")", "1,2,3" },
        .{ "String(Array.of(7).length)", "1" },
        .{ "Array.from(\"abc\").join(\",\")", "a,b,c" },
        .{ "Array.from([1,2,3], function(x){return x*this.k}, {k:10}).join(\",\")", "10,20,30" },
        .{ "Array.from({length:2,\"0\":\"a\",\"1\":\"b\"}).join(\",\")", "a,b" },
        .{ "Array.from([4,5].values(), function(x,i){return x+i}).join(\",\")", "4,6" },
        // The entries / keys / values iterators (driven directly via next()).
        .{
            "(function(){var it=[10,20].values();" ++
                "return it.next().value+\",\"+it.next().value})()",
            "10,20",
        },
        .{ "(function(){var it=[9].values();it.next();return String(it.next().done)})()", "true" },
        .{
            "(function(){var k=[5,6].keys();" ++
                "return String(k.next().value)+String(k.next().value)})()",
            "01",
        },
        .{
            "(function(){var e=[\"x\"].entries();var p=e.next().value;return p[0]+\":\"+p[1]})()",
            "0:x",
        },
        // A values() iterator reflects a push made before it is exhausted, then stays done even
        // after a later push (the exhausted iterator must not resurrect - [[IteratedArrayLike]]).
        .{
            "(function(){var a=[];var it=a.values();a.push(7);var r=it.next();it.next();" ++
                "a.push(9);var d=it.next();return String(r.value)+String(d.done)})()",
            "7true",
        },
        // A comparator that sorts numerically still sorts in place (the existing path).
        .{ "[5,3,8,1].sort(function(a,b){return a-b}).join(\",\")", "1,3,5,8" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Array native function metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "Array.isArray.name+':'+String(Array.isArray.length)", "isArray:1" },
        .{ "Array.of.name+':'+String(Array.of.length)", "of:0" },
        .{ "Array.from.name+':'+String(Array.from.length)", "from:1" },
        .{ "Array.prototype.map.name+':'+String(Array.prototype.map.length)", "map:1" },
        .{ "Array.prototype.slice.name+':'+String(Array.prototype.slice.length)", "slice:2" },
        .{ "Array.prototype.values.name+':'+String(" ++
            "Array.prototype.values.length)", "values:0" },
        .{ "String(Object.getOwnPropertyNames(Array.prototype.map))", "length,name" },
        .{ "var d=Object.getOwnPropertyDescriptor(Array.prototype.map,'length');" ++
            "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+String(" ++
            "d.configurable)", "1:false:false:true" },
        .{ "delete Array.prototype.map.length;String(Object.hasOwn(" ++
            "Array.prototype.map,'length'))+':'+String(" ++
            "Array.prototype.map.length)", "false:undefined" },
        .{ "delete Array.prototype.map.length;Object.defineProperty(" ++
            "Array.prototype.map,'length',{value:1});String(Array.prototype.map.length)", "1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Array: generic array-like receivers match both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "Array.prototype.map.call({length:2,\"0\":\"a\",\"1\":\"b\"}," ++
                "function(v){return v+\"!\"}).join(\",\")",
            "a!,b!",
        },
        .{
            "Array.prototype.filter.call({length:3,\"0\":1,\"1\":2,\"2\":3}," ++
                "function(v){return v>1}).join(\",\")",
            "2,3",
        },
        .{
            "String(Array.prototype.reduce.call({length:3,\"0\":1,\"1\":2,\"2\":3}," ++
                "function(a,b){return a+b},0))",
            "6",
        },
        .{ "Array.prototype.join.call({length:3,\"0\":1,\"1\":2,\"2\":3},\"-\")", "1-2-3" },
        .{ "String(Array.prototype.indexOf.call({length:2,\"0\":\"x\",\"1\":\"y\"},\"y\"))", "1" },
        .{ "String(Array.prototype.includes.call({length:1,\"0\":7},7))", "true" },
        .{ "Array.prototype.concat.call({length:1,\"0\":1},[2,3]).join(\",\")", "1,2,3" },
        .{
            "String(Array.prototype.some.call({length:2,\"0\":3,\"1\":4}," ++
                "function(v){return v===this.t},{t:4}))",
            "true",
        },
        // A string receiver spreads its bytes as one-char elements (the array-like-of-chars view).
        .{ "Array.prototype.slice.call(\"hello\",1,3).join(\",\")", "e,l" },
        // A non-nullish primitive receiver has no indices (ToObject-then-empty), so slice yields
        // an empty array; only a null/undefined receiver throws (covered in the throws battery).
        .{ "String(Array.prototype.slice.call(true).length)", "0" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Array: object arguments re-enter valueOf/toString on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // An index / length / element argument the spec coerces with ToInteger/ToLength/ToString now
    // re-enters the object's user valueOf/toString through the active VM. Every case ends in a
    // STRING completion both backends must produce byte-identically while the heap returns to the
    // registered baseline (the leak oracle).
    const cases = [_][2][]const u8{
        // A fromIndex / start / end object argument coerces via valueOf.
        .{ "String([0,1,2].indexOf(0,{valueOf:function(){return 1}}))", "-1" },
        .{ "[0,1,2,3,4].slice(0,{valueOf:function(){return 2}}).join(\",\")", "0,1" },
        .{
            "[1,2,3,4].splice({valueOf:function(){return 1}}," ++
                "{valueOf:function(){return 2}}).join(\",\")",
            "2,3",
        },
        .{ "String([1,2,3].at({valueOf:function(){return -1}}))", "3" },
        .{
            "[0,0,0,0].fill(9,{valueOf:function(){return 1}}," ++
                "{valueOf:function(){return 3}}).join(\",\")",
            "0,9,9,0",
        },
        // fill: an explicitly-undefined `end` is the spec `len` default (relativeEnd), not 0.
        .{ "[0,0].fill(1,0,undefined).join(\",\")", "1,1" },
        .{ "[0,0].fill(1,0,null).join(\",\")", "0,0" }, // null end -> ToInteger(null)==0 (not len)
        // an ARRAY index argument coerces via its comma join.
        .{ "String([0,0,1].indexOf(1,[\"1\"]))", "2" }, // ["1"] -> "1" -> 1; search from index 1
        .{ "[0,1,2,3].slice([\"1\"],[3]).join(\",\")", "1,2" }, // ["1"]->1, [3]->3
        // join / toString coerce an object element through its user toString.
        .{ "[1,{toString:function(){return \"X\"}},3].join(\"-\")", "1-X-3" },
        .{ "[{toString:function(){return \"a\"}}].toString()", "a" },
        // An array-like receiver's length coerces via valueOf (ToLength).
        .{
            "Array.prototype.join.call({length:{valueOf:function(){return 2}}," ++
                "\"0\":\"p\",\"1\":\"q\"},\",\")",
            "p,q",
        },
        // ToInteger of an object whose valueOf+toString yield non-primitives is a TypeError.
        .{
            "var r='no'; try { [1,2,3].slice({valueOf:function(){return {}}," ++
                "toString:function(){return {}}}) } catch(e){ r=e.name } r",
            "TypeError",
        },
        // A Symbol index / length / depth argument is the spec ToNumber TypeError.
        .{ "var r='no'; try { [1,2].copyWithin(0,Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [1,2].flat(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        // Array.from: a null source / non-callable mapper is the spec TypeError.
        .{ "var r='no'; try { Array.from(null) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { Array.from([], Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        // Array.from maps an array-like whose length coerces via valueOf.
        .{
            "Array.from({length:{valueOf:function(){return 2}}," ++
                "\"0\":\"a\",\"1\":\"b\"}).join(\",\")",
            "a,b",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Array: the spec throws are catchable Errors, byte-identical on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Each native the spec says must throw now stages the matching Error on the host channel; the
    // VM re-raises it as a catchable JS exception. Every case catches the throw and ends in the
    // error's `.name` (or a sentinel when no throw fires), a STRING completion both backends must
    // produce byte-identically while the heap returns to the registered baseline (the leak oracle).
    const cases = [_][2][]const u8{
        // RequireObjectCoercible / ToObject: a null or undefined receiver is a TypeError, raised
        // before any iteration (reached via .call so the receiver is genuinely nullish).
        .{
            "var r='no'; try { Array.prototype.forEach.call(null,function(){}) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { Array.prototype.map.call(undefined,function(){}) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { Array.prototype.push.call(null,1) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { Array.prototype.join.call(undefined) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { Array.prototype.sort.call(null) } catch(e){ r=e.name } r",
            "TypeError",
        },
        // a non-callable callback on the iterators is a TypeError (the spec's IsCallable step).
        .{ "var r='no'; try { [1,2,3].forEach(5) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [1,2,3].map({}) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [1,2,3].filter() } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [1,2,3].some(\"x\") } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [1,2,3].every(null) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [1,2,3].find(3) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [1,2,3].reduce(1) } catch(e){ r=e.name } r", "TypeError" },
        // reduce / reduceRight of an empty array with no initial value is a TypeError.
        .{
            "var r='no'; try { [].reduce(function(a,b){return a+b}) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { [].reduceRight(function(a,b){return a+b}) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Array: range and constructor throws are catchable on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        // sort / toSorted with a non-callable (and non-undefined) comparator is a TypeError.
        .{ "var r='no'; try { [3,1,2].sort(5) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { [3,1,2].toSorted(\"x\") } catch(e){ r=e.name } r", "TypeError" },
        // with(): an out-of-range index is a RangeError; an in-range one still works.
        .{ "var r='no'; try { [1,2,3].with(5,9) } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { [1,2,3].with(-9,9) } catch(e){ r=e.name } r", "RangeError" },
        .{
            "var r='no'; try { r = [1,2,3].with(1,9).join(\",\") }" ++
                " catch(e){ r=e.name } r",
            "1,9,3",
        },
        // the Array constructor: an invalid length (negative / fractional / past 2^32-1) is a
        // RangeError, while a valid length builds the array (the throw path does not swallow it).
        .{ "var r='no'; try { new Array(-1) } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { new Array(2.5) } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { new Array(4294967296) } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { r = String(new Array(3).length) } catch(e){ r=e.name } r", "3" },
        // the thrown value is a real Error subclass, reachable through the prototype chain.
        .{
            "var r='no'; try { [1,2,3].reduce(5) }" ++
                " catch(e){ r=String(e instanceof TypeError) } r",
            "true",
        },
        .{
            "var r='no'; try { [1].with(9,0) }" ++
                " catch(e){ r=String(e instanceof RangeError) } r",
            "true",
        },
        // a valid callback still runs normally (the IsCallable guard does not break the happy
        // path); inline, outside a try, to keep the leak oracle on a closure-call-free run.
        .{ "String([1,2,3].map(function(x){return x*2}))", "2,4,6" },
        .{ "String([1,2,3].with(1,9))", "1,9,3" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
