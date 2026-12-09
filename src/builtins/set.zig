//! The `Set` global: the constructable `new Set([iterable])` and Set.prototype (add/has/delete/
//! clear/size/forEach). A Set instance is a plain object whose elements live in an ordered Array
//! under a reserved leading-NUL key the lexer cannot produce, with its prototype set to
//! Set.prototype. Opt-in, like Math.
//!
//! Element identity is SameValueZero (NaN matches NaN, -0 is stored as +0), and insertion order
//! is preserved (the backing Array). `Set(...)` without `new` is rejected (NotCallable) since
//! the constructor carries no call handler, and `s instanceof Set` is false (op_instanceof needs
//! a closure right-hand side) - the same core gaps Date has.
//!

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

const arg_at = common.arg_at;

// The elements Array lives under this reserved key (a leading NUL the lexer cannot produce, so it
// reads as no ordinary property), like Date's time-value key and the call/construct handler keys.
const set_data_key = "\x00set";

// The spec stores -0 as +0 (so a later has(+0) finds it and forEach yields +0). Any other value
// passes through unchanged. The result is borrowed (an immediate or the caller's value).
fn normalize_key(v: Value) Value {
    if (v.is(.number) and v.as_number() == 0) return Value.num(0);
    return v;
}

// The elements Array of a Set instance, or null when `this` is not a Set (no reserved data slot).
fn data_array(host: *Host, this: Value) ?*Array {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, set_data_key);
    return if (v.is(.array)) v.as(Array) else null;
}

// The elements Array of a Set instance, or a staged TypeError: the spec's RequireInternalSlot,
// so a Set.prototype method called on a non-Set `this` (a primitive, a plain object, a Map, or
// Set.prototype itself) is a TypeError rather than a silent undefined. The caller threads the
// null through `orelse return Value.undef` after the throw is staged.
fn data_array_or_throw(host: *Host, this: Value) ?*Array {
    return data_array(host, this) orelse {
        host.throw_error(.type_error, "Set.prototype method called on an incompatible receiver");
        return null;
    };
}

// The index of `key` in `arr` under SameValueZero (the shared sec.7.2.11 abstract op: NaN matches
// NaN, +0 and -0 are equal), or null if absent. A bounded linear scan.
fn index_of(arr: *const Array, key: Value) ?usize {
    for (arr.items, 0..) |elem, i| {
        assert(i < limits.array_len_max);
        if (abstract_ops.same_value_zero(elem, key)) return i;
    }
    return null;
}

// Append `v` (dup'd into its new slot) to `arr`, growing the gpa-owned backing store by one (the
// growth is charged to the heap's byte total, admitted against its budget first).
fn arr_push(heap: *gc.Heap, arr: *Array, v: Value) gc.Error!void {
    const old = arr.items.len;
    if (old + 1 > limits.array_len_max) return error.OutOfMemory;
    try value.admit_items(heap, arr, old + 1);
    const grown = try heap.gpa.realloc(arr.items, old + 1);
    arr.items = grown;
    value.recharge_items(heap, arr);
    gc.dup(v); // the new slot owns its own ref
    grown[old] = v;
}

// Remove index `i` from `arr`, dropping its occupant and shifting the tail down one, then shrink.
// A std allocator never declines a shrink; on the impossible failure the duplicate tail slot is
// blanked so no slot double-owns its value.
fn arr_remove(heap: *gc.Heap, arr: *Array, i: usize) void {
    const len = arr.items.len;
    assert(i < len);
    gc.drop(heap, arr.items[i]);
    std.mem.copyForwards(Value, arr.items[i .. len - 1], arr.items[i + 1 .. len]);
    if (heap.gpa.realloc(arr.items, len - 1)) |shrunk|
        arr.items = shrunk
    else |_|
        arr.items[len - 1] = Value.undef;
    value.recharge_items(heap, arr);
}

// Drop every element and reset `arr` to empty (freeing the backing store). Allocator.free is a
// no-op on the zero-length slice a fresh/cleared array carries, so this is always safe.
fn arr_clear(heap: *gc.Heap, arr: *Array) void {
    for (arr.items) |v| gc.drop(heap, v);
    heap.gpa.free(arr.items);
    arr.items = &.{};
    value.recharge_items(heap, arr);
}

// Set.prototype.add(value): insert `value` if absent (SameValueZero), preserving insertion order,
// and return the receiver. A non-Set receiver is undefined (a spec TypeError this subset cannot
// throw).
fn set_add(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    const key = normalize_key(arg_at(args, 0));
    if (index_of(arr, key) == null) arr_push(host.heap, arr, key) catch return Value.undef;
    gc.dup(this); // the returned receiver is owned by the caller
    return this;
}

// Set.prototype.has(value): whether `value` is an element (SameValueZero).
fn set_has(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    return Value.from_bool(index_of(arr, arg_at(args, 0)) != null);
}

// Set.prototype.delete(value): remove `value` if present, returning whether it was there.
fn set_delete(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    if (index_of(arr, arg_at(args, 0))) |i| {
        assert(i < arr.items.len);
        arr_remove(host.heap, arr, i);
        return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

// Set.prototype.clear(): remove every element. Returns undefined.
fn set_clear(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    arr_clear(host.heap, arr);
    return Value.undef;
}

// Set.prototype.size accessor: the element count.
fn set_size(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    assert(arr.items.len <= limits.array_len_max);
    return Value.num(@floatFromInt(arr.items.len));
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

fn define_data(
    heap: *gc.Heap,
    obj: *Object,
    name: []const u8,
    v: Value,
) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

// Set.prototype.forEach(cb[, thisArg]): call cb(value, value, set) for each element in insertion
// order, re-entering the VM through call_with_this. The iterated index re-reads the (possibly
// mutated) backing store each step, so an element added during iteration is visited and a removed
// one shifts the cursor - the honest array semantics, identical on both backends. A callback that
// THROWS stops iteration (the held element ref is released). For Set, the key equals the value, so
// the second callback argument repeats the first.
const iter_target_key = "__talas_set_iter_target";
const iter_index_key = "__talas_set_iter_index";
const iter_kind_key = "__talas_set_iter_kind";
const iter_kind_values: f64 = 0;
const iter_kind_entries: f64 = 1;

// %SetIteratorPrototype%.next: reads the live backing array each call, index-based
// like the array iterator. keys() is values() per spec; entries yields [v, v].
fn set_iter_next(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const heap = host.heap;
    if (!this.is(.object)) return common.iter_result(heap, Value.undef, true);
    const it = this.as(Object);
    const target = it.get_named(&heap.atoms, iter_target_key);
    if (!target.is(.object)) return common.iter_result(heap, Value.undef, true);
    const arr = data_array(host, target) orelse
        return common.iter_result(heap, Value.undef, true);
    const i_f = value.to_number(it.get_named(&heap.atoms, iter_index_key));
    if (i_f < 0 or i_f >= @as(f64, @floatFromInt(arr.items.len))) {
        it.set_named(heap, iter_target_key, Value.undef) catch {};
        return common.iter_result(heap, Value.undef, true);
    }
    const i: u32 = @intFromFloat(i_f);
    assert(i < arr.items.len);
    assert(i < limits.array_len_max);
    it.set_named(heap, iter_index_key, Value.num(i_f + 1)) catch {};
    const kind = value.to_number(it.get_named(&heap.atoms, iter_kind_key));
    const v = arr.items[i];
    if (kind == iter_kind_values) {
        gc.dup(v);
        return common.iter_result(heap, v, false);
    }
    const pair = heap.gpa.alloc(Value, 2) catch
        return common.iter_result(heap, Value.undef, true);
    gc.dup(v);
    gc.dup(v);
    pair[0] = v;
    pair[1] = v;
    const out = value.new_array(heap, pair) catch {
        gc.drop(heap, v);
        gc.drop(heap, v);
        heap.gpa.free(pair);
        return common.iter_result(heap, Value.undef, true);
    };
    return common.iter_result(heap, Value.ref(out), false);
}

// Build a Set iterator over `target` (a Set instance) for `kind`. The iterator
// owns a ref on the Set; fresh owned reference, or undefined on OOM.
fn make_set_iterator(heap: *gc.Heap, target: Value, kind: f64) Value {
    assert(target.is(.object));
    assert(kind >= iter_kind_values);
    assert(kind <= iter_kind_entries);
    const it = value.new_object(heap) catch return Value.undef;
    gc.dup(target);
    it.set_named(heap, iter_target_key, target) catch {
        gc.drop(heap, target);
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
    it.set_named(heap, "next", Value.from_native(&set_iter_next)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    value.set_well_known(heap, it, .iterator, Value.from_native(&common.iter_identity)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    return Value.ref(it);
}

fn set_values(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = data_array_or_throw(host, this) orelse return Value.undef;
    return make_set_iterator(host.heap, this, iter_kind_values);
}

fn set_entries(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = data_array_or_throw(host, this) orelse return Value.undef;
    return make_set_iterator(host.heap, this, iter_kind_entries);
}

fn set_for_each(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    const cb = arg_at(args, 0);
    if (!value.is_callable(cb, &host.heap.atoms)) {
        host.throw_error(.type_error, "Set.prototype.forEach callback is not callable");
        return Value.undef;
    }
    const this_arg = arg_at(args, 1);
    var i: usize = 0;
    while (i < arr.items.len) : (i += 1) {
        assert(i < limits.array_len_max);
        const v = arr.items[i];
        gc.dup(v); // own a ref across the callback (it may delete this element's slot)
        const r = host.call_with_this(cb, this_arg, &.{ v, v, this }) catch {
            gc.drop(host.heap, v);
            return Value.undef;
        };
        gc.drop(host.heap, r); // forEach ignores the callback's result
        gc.drop(host.heap, v); // release the held element ref
    }
    return Value.undef;
}

// Re-root `obj` onto Set.prototype, found via the registered global (set_proto dups it). A missing
// Set global leaves the instance prototype-less; it still carries its data array.
fn set_instance_proto(host: *Host, obj: *Object) gc.Error!void {
    const ctor = host.global("Set") orelse return;
    if (!ctor.is(.object)) return;
    const proto_v = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
    if (proto_v.is(.object)) try value.set_proto(host.heap, obj, proto_v.as(Object));
}

fn set_seed_iterable(host: *Host, set: Value, iterable: Value) bool {
    const add_atom = host.heap.atoms.intern(host.heap.gpa, "add") catch return false;
    const adder = abstract_ops.get(host, set, add_atom) catch return false;
    defer gc.drop(host.heap, adder);
    if (!value.is_callable(adder, &host.heap.atoms)) {
        host.throw_error(.type_error, "Set adder is not callable");
        return false;
    }
    var iter = (abstract_ops.get_iterator(host, iterable) catch return false) orelse {
        host.throw_error(.type_error, "Set constructor source is not iterable");
        return false;
    };
    defer iter.deinit(host.heap);
    const direct = adder.is(.native) and adder.as_native() == &set_add;
    const arr = if (direct) data_array(host, set) orelse return false else null;
    var i: usize = 0;
    while (i < limits.array_len_max) : (i += 1) {
        const maybe_value = abstract_ops.iterator_next_value(host, &iter) catch {
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        const v = maybe_value orelse return true;
        if (arr) |a| {
            const key = normalize_key(v);
            if (index_of(a, key) == null) {
                arr_push(host.heap, a, key) catch {
                    gc.drop(host.heap, v);
                    abstract_ops.iterator_close_abrupt(host, &iter);
                    return false;
                };
            }
            gc.drop(host.heap, v);
            continue;
        }
        const r = host.call_with_this(adder, set, &.{v}) catch {
            gc.drop(host.heap, v);
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        gc.drop(host.heap, r);
        gc.drop(host.heap, v);
    }
    abstract_ops.iterator_close_abrupt(host, &iter);
    return false;
}

fn js_set_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const obj = value.new_object(host.heap) catch return Value.undef;
    set_instance_proto(host, obj) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    const arr = value.new_array(host.heap, &.{}) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    obj.set_named(host.heap, set_data_key, Value.ref(arr)) catch {
        gc.drop(host.heap, Value.ref(arr));
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    if (args.len >= 1 and !args[0].is(.undef)) {
        if (!set_seed_iterable(host, Value.ref(obj), args[0])) {
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        }
    }
    return Value.ref(obj);
}

// ---- the ES2025 set operations (union/intersection/difference/...) ----

// The spec's GetSetRecord: the argument must be an object exposing a numeric
// `size`, a callable `has`, and a callable `keys`. Field values are OWNED.
const SetLike = struct { size: f64, has: Value, keys: Value };

fn get_set_record(host: *Host, other: Value) ?SetLike {
    if (!other.is(.object) and !other.is(.array)) {
        host.throw_error(.type_error, "set operation argument is not set-like");
        return null;
    }
    const atoms = &host.heap.atoms;
    const size_atom = atoms.intern(host.heap.gpa, "size") catch return null;
    const size_v = host.get_property(other, size_atom) catch return null;
    defer gc.drop(host.heap, size_v);
    const size = value.to_number(size_v);
    if (std.math.isNan(size) or size < 0) {
        host.throw_error(.type_error, "set-like size is not a non-negative number");
        return null;
    }
    const has_atom = atoms.intern(host.heap.gpa, "has") catch return null;
    const has = host.get_property(other, has_atom) catch return null;
    if (!value.is_callable(has, atoms)) {
        gc.drop(host.heap, has);
        host.throw_error(.type_error, "set-like has is not callable");
        return null;
    }
    const keys_atom = atoms.intern(host.heap.gpa, "keys") catch return null;
    const keys = host.get_property(other, keys_atom) catch {
        gc.drop(host.heap, has);
        return null;
    };
    if (!value.is_callable(keys, atoms)) {
        gc.drop(host.heap, has);
        gc.drop(host.heap, keys);
        host.throw_error(.type_error, "set-like keys is not callable");
        return null;
    }
    return .{ .size = size, .has = has, .keys = keys };
}

fn drop_set_record(host: *Host, rec: SetLike) void {
    gc.drop(host.heap, rec.has);
    gc.drop(host.heap, rec.keys);
}

// A fresh empty Set instance plus its backing array (borrowed from its slot).
fn make_result_set(host: *Host) ?struct { obj: *Object, arr: *Array } {
    const obj = value.new_object(host.heap) catch return null;
    set_instance_proto(host, obj) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    const arr = value.new_array(host.heap, &.{}) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    obj.set_named(host.heap, set_data_key, Value.ref(arr)) catch {
        gc.drop(host.heap, Value.ref(arr));
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    return .{ .obj = obj, .arr = arr };
}

// Call the record's keys() and wrap the returned iterator for stepping. The
// record fields stay owned by the caller.
fn open_keys_iterator(host: *Host, other: Value, rec: *const SetLike) ?abstract_ops.IteratorRecord {
    const it = host.call_with_this(rec.keys, other, &.{}) catch return null;
    if (value.is_primitive(it)) {
        gc.drop(host.heap, it);
        host.throw_error(.type_error, "set-like keys did not return an iterator");
        return null;
    }
    const next_atom = host.heap.atoms.intern(host.heap.gpa, "next") catch {
        gc.drop(host.heap, it);
        return null;
    };
    const next = host.get_property(it, next_atom) catch {
        gc.drop(host.heap, it);
        return null;
    };
    return .{ .iterator = it, .next = next };
}

// True when other.has(element) is truthy; null when the call threw.
fn setlike_has(host: *Host, other: Value, rec: *const SetLike, element: Value) ?bool {
    const r = host.call_with_this(rec.has, other, &.{element}) catch return null;
    defer gc.drop(host.heap, r);
    return r.is_truthy();
}

fn set_union(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ours = data_array_or_throw(host, this) orelse return Value.undef;
    const rec = get_set_record(host, arg_at(args, 0)) orelse return Value.undef;
    defer drop_set_record(host, rec);
    const out = make_result_set(host) orelse return Value.undef;
    for (ours.items) |element| {
        arr_push(host.heap, out.arr, element) catch {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
    }
    var iter = open_keys_iterator(host, arg_at(args, 0), &rec) orelse {
        gc.drop(host.heap, Value.ref(out.obj));
        return Value.undef;
    };
    defer iter.deinit(host.heap);
    var count: u32 = 0;
    while (count < limits.array_len_max) : (count += 1) {
        const step = abstract_ops.iterator_next_value(host, &iter) catch {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
        const element = step orelse return Value.ref(out.obj);
        defer gc.drop(host.heap, element);
        const canon = normalize_key(element);
        if (index_of(out.arr, canon) == null) {
            arr_push(host.heap, out.arr, canon) catch {
                gc.drop(host.heap, Value.ref(out.obj));
                return Value.undef;
            };
        }
    }
    gc.drop(host.heap, Value.ref(out.obj));
    host.throw_error(.range_error, "set operation exceeds the array length limit");
    return Value.undef;
}

fn set_intersection(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ours = data_array_or_throw(host, this) orelse return Value.undef;
    const rec = get_set_record(host, arg_at(args, 0)) orelse return Value.undef;
    defer drop_set_record(host, rec);
    const out = make_result_set(host) orelse return Value.undef;
    for (ours.items) |element| {
        const keep = setlike_has(host, arg_at(args, 0), &rec, element) orelse {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
        if (!keep) continue;
        arr_push(host.heap, out.arr, element) catch {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
    }
    return Value.ref(out.obj);
}

fn set_difference(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ours = data_array_or_throw(host, this) orelse return Value.undef;
    const rec = get_set_record(host, arg_at(args, 0)) orelse return Value.undef;
    defer drop_set_record(host, rec);
    const out = make_result_set(host) orelse return Value.undef;
    for (ours.items) |element| {
        const drop_it = setlike_has(host, arg_at(args, 0), &rec, element) orelse {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
        if (drop_it) continue;
        arr_push(host.heap, out.arr, element) catch {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
    }
    return Value.ref(out.obj);
}

fn set_symmetric_difference(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ours = data_array_or_throw(host, this) orelse return Value.undef;
    const rec = get_set_record(host, arg_at(args, 0)) orelse return Value.undef;
    defer drop_set_record(host, rec);
    const out = make_result_set(host) orelse return Value.undef;
    for (ours.items) |element| {
        arr_push(host.heap, out.arr, element) catch {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
    }
    var iter = open_keys_iterator(host, arg_at(args, 0), &rec) orelse {
        gc.drop(host.heap, Value.ref(out.obj));
        return Value.undef;
    };
    defer iter.deinit(host.heap);
    var count: u32 = 0;
    while (count < limits.array_len_max) : (count += 1) {
        const step = abstract_ops.iterator_next_value(host, &iter) catch {
            gc.drop(host.heap, Value.ref(out.obj));
            return Value.undef;
        };
        const element = step orelse return Value.ref(out.obj);
        defer gc.drop(host.heap, element);
        const canon = normalize_key(element);
        if (index_of(out.arr, canon)) |at| {
            if (index_of(ours, canon) != null) arr_remove(host.heap, out.arr, at);
        } else {
            arr_push(host.heap, out.arr, canon) catch {
                gc.drop(host.heap, Value.ref(out.obj));
                return Value.undef;
            };
        }
    }
    gc.drop(host.heap, Value.ref(out.obj));
    host.throw_error(.range_error, "set operation exceeds the array length limit");
    return Value.undef;
}

fn set_is_subset_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ours = data_array_or_throw(host, this) orelse return Value.undef;
    const rec = get_set_record(host, arg_at(args, 0)) orelse return Value.undef;
    defer drop_set_record(host, rec);
    if (@as(f64, @floatFromInt(ours.items.len)) > rec.size) return Value.from_bool(false);
    for (ours.items) |element| {
        const inside = setlike_has(host, arg_at(args, 0), &rec, element) orelse
            return Value.undef;
        if (!inside) return Value.from_bool(false);
    }
    return Value.from_bool(true);
}

fn set_is_superset_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ours = data_array_or_throw(host, this) orelse return Value.undef;
    const rec = get_set_record(host, arg_at(args, 0)) orelse return Value.undef;
    defer drop_set_record(host, rec);
    if (@as(f64, @floatFromInt(ours.items.len)) < rec.size) return Value.from_bool(false);
    var iter = open_keys_iterator(host, arg_at(args, 0), &rec) orelse return Value.undef;
    defer iter.deinit(host.heap);
    var count: u32 = 0;
    while (count < limits.array_len_max) : (count += 1) {
        const step = abstract_ops.iterator_next_value(host, &iter) catch return Value.undef;
        const element = step orelse return Value.from_bool(true);
        defer gc.drop(host.heap, element);
        if (index_of(ours, normalize_key(element)) == null) return Value.from_bool(false);
    }
    host.throw_error(.range_error, "set operation exceeds the array length limit");
    return Value.undef;
}

fn set_is_disjoint_from(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ours = data_array_or_throw(host, this) orelse return Value.undef;
    const rec = get_set_record(host, arg_at(args, 0)) orelse return Value.undef;
    defer drop_set_record(host, rec);
    var iter = open_keys_iterator(host, arg_at(args, 0), &rec) orelse return Value.undef;
    defer iter.deinit(host.heap);
    var count: u32 = 0;
    while (count < limits.array_len_max) : (count += 1) {
        const step = abstract_ops.iterator_next_value(host, &iter) catch return Value.undef;
        const element = step orelse return Value.from_bool(true);
        defer gc.drop(host.heap, element);
        if (index_of(ours, normalize_key(element)) != null) return Value.from_bool(false);
    }
    host.throw_error(.range_error, "set operation exceeds the array length limit");
    return Value.undef;
}

pub fn build_set_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "add", Value.from_native(&set_add));
    try p.set_named(heap, "has", Value.from_native(&set_has));
    try p.set_named(heap, "delete", Value.from_native(&set_delete));
    try p.set_named(heap, "clear", Value.from_native(&set_clear));
    try define_getter(heap, p, "size", &set_size);
    try p.set_named(heap, "forEach", Value.from_native(&set_for_each));
    try p.set_named(heap, "values", Value.from_native(&set_values));
    try p.set_named(heap, "keys", Value.from_native(&set_values));
    try p.set_named(heap, "entries", Value.from_native(&set_entries));
    try p.set_named(heap, "union", Value.from_native(&set_union));
    try p.set_named(heap, "intersection", Value.from_native(&set_intersection));
    try p.set_named(heap, "difference", Value.from_native(&set_difference));
    try p.set_named(heap, "symmetricDifference", Value.from_native(&set_symmetric_difference));
    try p.set_named(heap, "isSubsetOf", Value.from_native(&set_is_subset_of));
    try p.set_named(heap, "isSupersetOf", Value.from_native(&set_is_superset_of));
    try p.set_named(heap, "isDisjointFrom", Value.from_native(&set_is_disjoint_from));
    try value.set_well_known(heap, p, .iterator, Value.from_native(&set_values));
    assert(p.shape.prop_count == 17);
    return p;
}

/// Builds the `Set` constructor object: the reserved construct handler (so `new Set(...)` builds
/// an instance), a `prototype` property (Set.prototype), and the `prototype.constructor === Set`
/// back-link (a cycle the collector reclaims). NOT callable: no call handler, so `Set()` without
/// `new` is rejected (NotCallable), as the spec's TypeError approximation.
pub fn build_set(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&js_set_construct));
    try define_data(heap, o, "length", Value.num(0));
    const name = try value.new_string(heap, "Set");
    define_data(heap, o, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on Set.prototype
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o)); // the back-link's `constructor` slot owns a ref on Set
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    assert(o.shape.prop_count == 4);
    return o;
}

/// Registers the `Set` global (the constructable surface and Set.prototype). Opt-in, like Math.
pub fn register_set(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_set_proto(heap); // rc1; the Set object's prototype slot takes a dup
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_set(heap, proto);
    try host_iface.define_global(globals, heap, "Set", Value.ref(obj));
    gc.drop(heap, Value.ref(proto)); // the prototype slot holds its own dup; drop the builder ref
}

test "build_set frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object, and on success the Set <-> prototype.constructor cycle (rooted only
    // through the dropped builder refs) must be reclaimed by heap.deinit's collection - every case
    // is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 80) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_set_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_set(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Set root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "Set: the constructor + core methods match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The function-free surface (no forEach): construction, add/has/delete/clear/size, the
    // SameValueZero identity (NaN matches NaN, -0 stored as +0), and array-seeded construction.
    // Each case ends in a string; both backends must agree and the heap returns to baseline.
    const cases = [_][2][]const u8{
        .{ "String(typeof new Set())", "object" },
        .{ "typeof Set", "function" },
        .{ "Set.name", "Set" },
        .{ "String(Set.length)", "0" },
        .{ "String(Object.getPrototypeOf(Set)===Function.prototype)", "true" },
        .{ "var s=new Set(); String(s.size)", "0" },
        .{ "var s=new Set(); s.add(1); s.add(2); String(s.size)", "2" },
        .{ "var s=new Set(); s.add(1); s.add(1); String(s.size)", "1" }, // dedup
        .{ "var s=new Set(); s.add(1); String(s.has(1))", "true" },
        .{ "var s=new Set(); String(s.has(1))", "false" },
        .{ "var s=new Set(); s.add(1); String(s.delete(1))", "true" },
        .{ "var s=new Set(); String(s.delete(1))", "false" },
        .{ "var s=new Set(); s.add(1); s.delete(1); String(s.size)", "0" },
        .{ "var s=new Set(); s.add(1); s.add(2); s.clear(); String(s.size)", "0" },
        // add returns the receiver, so calls chain.
        .{ "var s=new Set(); String(s.add(1)===s)", "true" },
        // NaN matches NaN under SameValueZero; -0 is stored and found as +0.
        .{ "var s=new Set(); s.add(Number.NaN); s.add(Number.NaN); String(s.size)", "1" },
        .{ "var s=new Set(); s.add(Number.NaN); String(s.has(Number.NaN))", "true" },
        .{ "var s=new Set(); s.add(-0); String(s.has(0))", "true" },
        // objects compare by identity.
        .{ "var o={}; var s=new Set(); s.add(o); s.add(o); String(s.size)", "1" },
        .{ "var s=new Set(); s.add({}); s.add({}); String(s.size)", "2" },
        // an array argument seeds the set (with dedup).
        .{ "String(new Set([1,2,2,3]).size)", "3" },
        .{ "String(new Set([1,2,3]).has(2))", "true" },
        .{
            "(function(){var c=0;var a=Set.prototype.add;" ++
                "Set.prototype.add=function(v){c=c+1;return a.call(this,v)};" ++
                "new Set([1,2]);Set.prototype.add=a;return String(c)})()",
            "2",
        },
        // strings are distinct from numbers (===).
        .{ "var s=new Set(); s.add(1); String(s.has(\"1\"))", "false" },
        .{ "String(Set.prototype.constructor===Set)", "true" },
        // a re-add after delete works (the slot was reusable).
        .{ "var s=new Set(); s.add(1); s.delete(1); s.add(1); String(s.has(1))", "true" },
        // add returns the receiver, so the calls chain.
        .{ "String(new Set().add(1).add(2).add(2).size)", "2" },
        // generic receivers via Function.prototype.call on the now-first-class native methods:
        // a prototype method invoked with an explicit Set `this` (Set.prototype.add.call(s, v)).
        .{ "var s=new Set(); Set.prototype.add.call(s,1); String(s.has(1))", "true" },
        .{ "var s=new Set([1,2,3]); String(Set.prototype.has.call(s,2))", "true" },
        .{ "var s=new Set([1,2,3]); Set.prototype.delete.call(s,2); String(s.size)", "2" },
        .{ "var s=new Set([1,2,3]); String(s.size)", "3" },
        // bind fixes the Set receiver, so the bound method mutates it on a later bare call.
        .{ "var s=new Set(); var add=s.add.bind(s); add(7); String(s.has(7))", "true" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Set.prototype.forEach matches the stack oracle on both backends" {
    const ta = std.testing.allocator;
    const engine_mod = @import("../engine.zig");
    // forEach re-enters the VM through call_with_this. Each script ends in a NUMBER so the public
    // expect_fn_num drives both backends and compares the completions; the per-engine deinit's
    // live_count assert is the leak oracle (a per-run ref leak would fail teardown).
    const cases = [_]struct { src: []const u8, want: f64 }{
        // sum 1+2+3 in insertion order -> 6
        .{
            .src = "var s=new Set();s.add(1);s.add(2);s.add(3);var t=0;s.forEach((v)=>{t=t+v;});t",
            .want = 6,
        },
        // the callback receives (value, key, set) with key === value for a Set -> 10
        .{
            .src = "var s=new Set();s.add(5);var r=0;s.forEach((v,k)=>{r=v+k;});r",
            .want = 10,
        },
        // the third argument is the set itself -> 1
        .{
            .src = "var s=new Set();s.add(1);var ok=0;s.forEach((v,k,c)=>{ok=(c===s)?1:0;});ok",
            .want = 1,
        },
        // thisArg binds into the callback -> 9
        .{
            .src = "var s=new Set();s.add(9);var r=0;s.forEach(function(v){r=this.n;},{n:9});r",
            .want = 9,
        },
        // an empty set never calls back -> 0
        .{ .src = "var s=new Set();var c=0;s.forEach((v)=>{c=c+1;});c", .want = 0 },
        // forEach reached generically via Function.prototype.call (explicit Set this) -> 3
        .{
            .src = "var s=new Set();s.add(1);s.add(2);var t=0;" ++
                "Set.prototype.forEach.call(s,function(v){t=t+v;});t",
            .want = 3,
        },
        // deleting the current element shifts the cursor past its successor (honest array
        // semantics): visiting 1 then 2 (which deletes 2) ends iteration -> 3, never reaching 3
        .{
            .src = "var s=new Set();s.add(1);s.add(2);s.add(3);var t=0;" ++
                "s.forEach((v)=>{if(v===2)s.delete(2);t=t+v;});t",
            .want = 3,
        },
    };
    for (cases) |c| try engine_mod.expect_fn_num(ta, c.src, c.want);
}

test "Set: iterators walk values in insertion order on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var it=new Set([7,8]).values(); String(it.next().value)", "7" },
        .{ "var it=new Set([7,8]).keys(); it.next(); String(it.next().value)", "8" },
        .{ "var e=new Set([9]).entries().next().value; String(e[0])+','+String(e[1])", "9,9" },
        .{ "var it=new Set([7]).values(); it.next(); String(it.next().done)", "true" },
        .{ "var s=new Set([5]); String(s[Symbol.iterator]().next().value)", "5" },
        .{ "String(new Set(new Set([1,2,2])).size)", "2" },
        .{ "var s='no'; try { new Set().values.call(5) } catch(e) { s=e.name } s", "TypeError" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Set: the ES2025 set operations combine and compare set-likes" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String([...new Set([1,2]).union(new Set([2,3]))])", "1,2,3" },
        .{ "String([...new Set([1,2,3]).difference(new Set([2]))])", "1,3" },
        .{ "String([...new Set([1,2]).intersection(new Set([2,3]))])", "2" },
        .{ "String([...new Set([1,2]).symmetricDifference(new Set([2,3]))])", "1,3" },
        .{ "String(new Set([1]).isSubsetOf(new Set([1,2])))", "true" },
        .{ "String(new Set([1,2]).isSupersetOf(new Set([1])))", "true" },
        .{ "String(new Set([1]).isDisjointFrom(new Set([2])))", "true" },
        .{ "String(new Set([1]).isDisjointFrom(new Set([1])))", "false" },
        .{ "String(new Set([1]).union(new Set([1])).size)", "1" },
        .{ "var s='no'; try { new Set([1]).union(5) } catch(e) { s=e.name } s", "TypeError" },
        .{
            "var s='no'; try { new Set([1]).union({size:NaN,has:function(){}," ++
                "keys:function(){}}) } catch(e) { s=e.name } s",
            "TypeError",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
