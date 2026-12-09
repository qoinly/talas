//! The `Map` global: the constructable `new Map([entries])` and Map.prototype (set/get/has/
//! delete/clear/size/forEach). A Map instance is a plain object whose keys and values live in two
//! PARALLEL ordered Arrays under reserved leading-NUL keys the lexer cannot produce, with its
//! prototype set to Map.prototype. Opt-in, like Math.
//!
//! Key identity is SameValueZero (NaN matches NaN, -0 is stored as +0), and insertion order is
//! preserved. `Map(...)` without `new` is rejected (NotCallable) since the constructor carries
//! no call handler, and `m instanceof Map` is false (op_instanceof needs a closure right-hand
//! side) - the same core gaps Date has.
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

// The keys and values Arrays live under these reserved keys (leading NULs the lexer cannot
// produce). Kept strictly parallel: index i of the keys array pairs with index i of the values
// array, so every mutation touches both.
const map_keys_key = "\x00mapk";
const map_vals_key = "\x00mapv";

// The spec stores -0 as +0 (so a later get(+0) finds it and forEach yields +0). Any other value
// passes through unchanged. The result is borrowed (an immediate or the caller's value).
fn normalize_key(v: Value) Value {
    if (v.is(.number) and v.as_number() == 0) return Value.num(0);
    return v;
}

// The Array stored under `key` on a Map instance, or null when `this` is not a Map (no slot).
fn data_array(host: *Host, this: Value, key: []const u8) ?*Array {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, key);
    return if (v.is(.array)) v.as(Array) else null;
}

// The keys Array of a Map instance, or a staged TypeError: the spec's RequireInternalSlot, so a
// Map.prototype method on a non-Map `this` (a primitive, a plain object, a Set, or Map.prototype
// itself) is a TypeError rather than a silent undefined. The values Array is a sibling slot set
// in lockstep, so a present keys slot guarantees a present values slot. The caller threads the
// null through `orelse return Value.undef` after the throw is staged.
fn keys_or_throw(host: *Host, this: Value) ?*Array {
    return data_array(host, this, map_keys_key) orelse {
        host.throw_error(.type_error, "Map.prototype method called on an incompatible receiver");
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

// Insert or update the (key, val) entry, keeping the keys/values arrays parallel: an existing key
// (SameValueZero) overwrites its value in place; a new key appends to both arrays. On an append
// OOM the half-added key is rolled back so the two arrays never desynchronize. `key` and `val` are
// borrowed (dup'd into their slots here).
fn map_put(heap: *gc.Heap, ka: *Array, va: *Array, key: Value, val: Value) gc.Error!void {
    assert(ka.items.len == va.items.len); // the parallel-array invariant
    if (index_of(ka, key)) |i| {
        assert(i < va.items.len);
        gc.dup(val); // the slot owns its own ref on the new value
        const old = va.items[i];
        va.items[i] = val;
        gc.drop(heap, old); // release the replaced value
        return;
    }
    try arr_push(heap, ka, key);
    arr_push(heap, va, val) catch |e| {
        arr_remove(heap, ka, ka.items.len - 1); // undo the key push to stay parallel
        return e;
    };
    assert(ka.items.len == va.items.len);
}

// Map.prototype.set(key, value): insert or update the entry and return the receiver. A non-Map
// receiver is undefined (a spec TypeError this subset cannot throw).
fn map_set(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, map_vals_key) orelse return Value.undef;
    const key = normalize_key(arg_at(args, 0));
    map_put(host.heap, ka, va, key, arg_at(args, 1)) catch return Value.undef;
    gc.dup(this); // the returned receiver is owned by the caller
    return this;
}

// Map.prototype.get(key): the value for `key` (SameValueZero), or undefined if absent. The
// returned value is dup'd (owned by the caller).
fn map_get(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, map_vals_key) orelse return Value.undef;
    if (index_of(ka, arg_at(args, 0))) |i| {
        assert(i < va.items.len);
        gc.dup(va.items[i]);
        return va.items[i];
    }
    return Value.undef;
}

// Map.prototype.has(key): whether an entry with `key` exists (SameValueZero).
fn map_has(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    return Value.from_bool(index_of(ka, arg_at(args, 0)) != null);
}

// Map.prototype.delete(key): remove the entry if present, returning whether it was there. Both
// parallel arrays drop their index-i slot, preserving the invariant.
fn map_delete(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, map_vals_key) orelse return Value.undef;
    if (index_of(ka, arg_at(args, 0))) |i| {
        assert(i < va.items.len);
        arr_remove(host.heap, ka, i);
        arr_remove(host.heap, va, i);
        return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

// Map.prototype.clear(): remove every entry. Returns undefined.
fn map_clear(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, map_vals_key) orelse return Value.undef;
    arr_clear(host.heap, ka);
    arr_clear(host.heap, va);
    return Value.undef;
}

// Map.prototype.size accessor: the entry count.
fn map_size(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    assert(ka.items.len <= limits.array_len_max);
    return Value.num(@floatFromInt(ka.items.len));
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

// Map.prototype.forEach(cb[, thisArg]): call cb(value, key, map) for each entry in insertion
// order, re-entering the VM through call_with_this. The iterated index re-reads the (possibly
// mutated) parallel arrays each step - the honest array semantics, identical on both backends. A
// callback that THROWS stops iteration (the held key/value refs are released).
const iter_target_key = "__talas_map_iter_target";
const iter_index_key = "__talas_map_iter_index";
const iter_kind_key = "__talas_map_iter_kind";
const iter_kind_keys: f64 = 0;
const iter_kind_values: f64 = 1;
const iter_kind_entries: f64 = 2;

// %MapIteratorPrototype%.next: read the live backing arrays each call, so entries
// added or removed mid-iteration behave like the array iterator (index-based).
fn map_iter_next(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const heap = host.heap;
    if (!this.is(.object)) return common.iter_result(heap, Value.undef, true);
    const it = this.as(Object);
    const target = it.get_named(&heap.atoms, iter_target_key);
    if (!target.is(.object)) return common.iter_result(heap, Value.undef, true);
    const ka = data_array(host, target, map_keys_key) orelse
        return common.iter_result(heap, Value.undef, true);
    const va = data_array(host, target, map_vals_key) orelse
        return common.iter_result(heap, Value.undef, true);
    const i_f = value.to_number(it.get_named(&heap.atoms, iter_index_key));
    if (i_f < 0 or i_f >= @as(f64, @floatFromInt(ka.items.len))) {
        it.set_named(heap, iter_target_key, Value.undef) catch {};
        return common.iter_result(heap, Value.undef, true);
    }
    const i: u32 = @intFromFloat(i_f);
    assert(i < ka.items.len);
    assert(i < limits.array_len_max);
    it.set_named(heap, iter_index_key, Value.num(i_f + 1)) catch {};
    const kind = value.to_number(it.get_named(&heap.atoms, iter_kind_key));
    const k = ka.items[i];
    const v = if (i < va.items.len) va.items[i] else Value.undef;
    if (kind == iter_kind_keys) {
        gc.dup(k);
        return common.iter_result(heap, k, false);
    }
    if (kind == iter_kind_values) {
        gc.dup(v);
        return common.iter_result(heap, v, false);
    }
    const pair = heap.gpa.alloc(Value, 2) catch
        return common.iter_result(heap, Value.undef, true);
    gc.dup(k);
    gc.dup(v);
    pair[0] = k;
    pair[1] = v;
    const arr = value.new_array(heap, pair) catch {
        gc.drop(heap, k);
        gc.drop(heap, v);
        heap.gpa.free(pair);
        return common.iter_result(heap, Value.undef, true);
    };
    return common.iter_result(heap, Value.ref(arr), false);
}

// Build a Map iterator over `target` (a Map instance) for `kind`. The iterator
// owns a ref on the Map; fresh owned reference, or undefined on OOM.
fn make_map_iterator(heap: *gc.Heap, target: Value, kind: f64) Value {
    assert(target.is(.object));
    assert(kind >= iter_kind_keys);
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
    it.set_named(heap, "next", Value.from_native(&map_iter_next)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    value.set_well_known(heap, it, .iterator, Value.from_native(&common.iter_identity)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    return Value.ref(it);
}

fn map_keys(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = keys_or_throw(host, this) orelse return Value.undef;
    return make_map_iterator(host.heap, this, iter_kind_keys);
}

fn map_values(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = keys_or_throw(host, this) orelse return Value.undef;
    return make_map_iterator(host.heap, this, iter_kind_values);
}

fn map_entries(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = keys_or_throw(host, this) orelse return Value.undef;
    return make_map_iterator(host.heap, this, iter_kind_entries);
}

fn map_for_each(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, map_vals_key) orelse return Value.undef;
    const cb = arg_at(args, 0);
    if (!value.is_callable(cb, &host.heap.atoms)) {
        host.throw_error(.type_error, "Map.prototype.forEach callback is not callable");
        return Value.undef;
    }
    const this_arg = arg_at(args, 1);
    var i: usize = 0;
    while (i < ka.items.len) : (i += 1) {
        assert(i < limits.array_len_max);
        const k = ka.items[i];
        const v = if (i < va.items.len) va.items[i] else Value.undef;
        gc.dup(k); // own refs across the callback (it may delete this entry's slots)
        gc.dup(v);
        const r = host.call_with_this(cb, this_arg, &.{ v, k, this }) catch {
            gc.drop(host.heap, v);
            gc.drop(host.heap, k);
            return Value.undef;
        };
        gc.drop(host.heap, r); // forEach ignores the callback's result
        gc.drop(host.heap, v);
        gc.drop(host.heap, k);
    }
    return Value.undef;
}

// Re-root `obj` onto Map.prototype, found via the registered global (set_proto dups it). A missing
// Map global leaves the instance prototype-less; it still carries its data arrays.
fn map_instance_proto(host: *Host, obj: *Object) gc.Error!void {
    const ctor = host.global("Map") orelse return;
    if (!ctor.is(.object)) return;
    const proto_v = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
    if (proto_v.is(.object)) try value.set_proto(host.heap, obj, proto_v.as(Object));
}

// Attach a fresh empty Array under `key` on `obj` (its ref transferred into the slot). Returns the
// Array for the caller to populate; on any failure obj is dropped and null returned.
fn attach_array(host: *Host, obj: *Object, key: []const u8) ?*Array {
    const arr = value.new_array(host.heap, &.{}) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    obj.set_named(host.heap, key, Value.ref(arr)) catch {
        gc.drop(host.heap, Value.ref(arr));
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    return arr;
}

fn entry_index_value(host: *Host, entry: Value, index: u8) ?Value {
    if (value.is_primitive(entry)) {
        host.throw_error(.type_error, "Map iterator value is not an object");
        return null;
    }
    if (entry.is(.array)) {
        const items = entry.as(Array).items;
        const i: usize = index;
        if (i < items.len) {
            const v = items[i];
            gc.dup(v);
            return v;
        }
        return Value.undef;
    }
    var buf: [1]u8 = undefined;
    buf[0] = '0' + index;
    const key = host.heap.atoms.intern(host.heap.gpa, buf[0..]) catch return null;
    return abstract_ops.get(host, entry, key) catch return null;
}

fn map_seed_iterable(host: *Host, map: Value, iterable: Value) bool {
    const set_atom = host.heap.atoms.intern(host.heap.gpa, "set") catch return false;
    const adder = abstract_ops.get(host, map, set_atom) catch return false;
    defer gc.drop(host.heap, adder);
    if (!value.is_callable(adder, &host.heap.atoms)) {
        host.throw_error(.type_error, "Map setter is not callable");
        return false;
    }
    var iter = (abstract_ops.get_iterator(host, iterable) catch return false) orelse {
        host.throw_error(.type_error, "Map constructor source is not iterable");
        return false;
    };
    defer iter.deinit(host.heap);
    const direct = adder.is(.native) and adder.as_native() == &map_set;
    const direct_keys = if (direct)
        data_array(host, map, map_keys_key) orelse return false
    else
        null;
    const direct_vals = if (direct)
        data_array(host, map, map_vals_key) orelse return false
    else
        null;
    var i: usize = 0;
    while (i < limits.array_len_max) : (i += 1) {
        const maybe_entry = abstract_ops.iterator_next_value(host, &iter) catch {
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        const entry = maybe_entry orelse return true;
        const key = entry_index_value(host, entry, 0) orelse {
            gc.drop(host.heap, entry);
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        const val = entry_index_value(host, entry, 1) orelse {
            gc.drop(host.heap, key);
            gc.drop(host.heap, entry);
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        if (direct_keys) |ka| {
            const va = direct_vals.?;
            map_put(host.heap, ka, va, normalize_key(key), val) catch {
                gc.drop(host.heap, val);
                gc.drop(host.heap, key);
                gc.drop(host.heap, entry);
                abstract_ops.iterator_close_abrupt(host, &iter);
                return false;
            };
            gc.drop(host.heap, val);
            gc.drop(host.heap, key);
            gc.drop(host.heap, entry);
            continue;
        }
        const r = host.call_with_this(adder, map, &.{ key, val }) catch {
            gc.drop(host.heap, val);
            gc.drop(host.heap, key);
            gc.drop(host.heap, entry);
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        gc.drop(host.heap, r);
        gc.drop(host.heap, val);
        gc.drop(host.heap, key);
        gc.drop(host.heap, entry);
    }
    abstract_ops.iterator_close_abrupt(host, &iter);
    return false;
}

fn js_map_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const obj = value.new_object(host.heap) catch return Value.undef;
    map_instance_proto(host, obj) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    const ka = attach_array(host, obj, map_keys_key) orelse return Value.undef;
    const va = attach_array(host, obj, map_vals_key) orelse return Value.undef;
    _ = ka;
    _ = va;
    if (args.len >= 1 and !args[0].is(.undef) and
        !map_seed_iterable(host, Value.ref(obj), args[0]))
    {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    }
    return Value.ref(obj);
}

pub fn build_map_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "set", Value.from_native(&map_set));
    try p.set_named(heap, "get", Value.from_native(&map_get));
    try p.set_named(heap, "has", Value.from_native(&map_has));
    try p.set_named(heap, "delete", Value.from_native(&map_delete));
    try p.set_named(heap, "clear", Value.from_native(&map_clear));
    try define_getter(heap, p, "size", &map_size);
    try p.set_named(heap, "forEach", Value.from_native(&map_for_each));
    try p.set_named(heap, "keys", Value.from_native(&map_keys));
    try p.set_named(heap, "values", Value.from_native(&map_values));
    try p.set_named(heap, "entries", Value.from_native(&map_entries));
    try value.set_well_known(heap, p, .iterator, Value.from_native(&map_entries));
    assert(p.shape.prop_count == 11);
    return p;
}

/// Builds the `Map` constructor object: the reserved construct handler (so `new Map(...)` builds
/// an instance), a `prototype` property (Map.prototype), and the `prototype.constructor === Map`
/// back-link (a cycle the collector reclaims). NOT callable: no call handler, so `Map()` without
/// `new` is rejected (NotCallable), as the spec's TypeError approximation.
pub fn build_map(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&js_map_construct));
    try define_data(heap, o, "length", Value.num(0));
    const name = try value.new_string(heap, "Map");
    define_data(heap, o, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on Map.prototype
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o)); // the back-link's `constructor` slot owns a ref on Map
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    assert(o.shape.prop_count == 4);
    return o;
}

/// Registers the `Map` global (the constructable surface and Map.prototype). Opt-in, like Math.
pub fn register_map(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_map_proto(heap); // rc1; the Map object's prototype slot takes a dup
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_map(heap, proto);
    try host_iface.define_global(globals, heap, "Map", Value.ref(obj));
    gc.drop(heap, Value.ref(proto)); // the prototype slot holds its own dup; drop the builder ref
}

test "build_map frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object, and on success the Map <-> prototype.constructor cycle (rooted only
    // through the dropped builder refs) must be reclaimed by heap.deinit's collection - every case
    // is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 90) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_map_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_map(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Map root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "Map: the constructor + core methods match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The function-free surface (no forEach): construction, set/get/has/delete/clear/size, the
    // SameValueZero identity, value replacement, and entry-seeded construction. Each case ends in
    // a string; both backends must agree and the heap returns to baseline.
    const cases = [_][2][]const u8{
        .{ "String(typeof new Map())", "object" },
        .{ "typeof Map", "function" },
        .{ "Map.name", "Map" },
        .{ "String(Map.length)", "0" },
        .{ "String(Object.getPrototypeOf(Map)===Function.prototype)", "true" },
        .{ "var m=new Map(); String(m.size)", "0" },
        .{ "var m=new Map(); m.set(1,2); String(m.get(1))", "2" },
        .{ "var m=new Map(); m.set(1,2); m.set(3,4); String(m.size)", "2" },
        .{ "var m=new Map(); String(m.get(9))", "undefined" }, // absent key
        .{ "var m=new Map(); m.set(1,2); String(m.has(1))", "true" },
        .{ "var m=new Map(); String(m.has(1))", "false" },
        // set replaces the value for an existing key (no new entry).
        .{ "var m=new Map(); m.set(1,2); m.set(1,9); String(m.get(1))", "9" },
        .{ "var m=new Map(); m.set(1,2); m.set(1,9); String(m.size)", "1" },
        .{ "var m=new Map(); m.set(1,2); String(m.delete(1))", "true" },
        .{ "var m=new Map(); String(m.delete(1))", "false" },
        .{ "var m=new Map(); m.set(1,2); m.delete(1); String(m.has(1))", "false" },
        .{ "var m=new Map(); m.set(1,2); m.set(3,4); m.clear(); String(m.size)", "0" },
        // set returns the receiver, so calls chain.
        .{ "var m=new Map(); String(m.set(1,2)===m)", "true" },
        // NaN matches NaN under SameValueZero; -0 and +0 are the same key.
        .{ "var m=new Map(); m.set(Number.NaN,1); String(m.get(Number.NaN))", "1" },
        .{ "var m=new Map(); m.set(-0,7); String(m.get(0))", "7" },
        // object keys compare by identity.
        .{ "var o={}; var m=new Map(); m.set(o,5); String(m.get(o))", "5" },
        .{ "var m=new Map(); m.set({},5); String(m.get({}))", "undefined" },
        // string vs number keys are distinct (===).
        .{ "var m=new Map(); m.set(1,2); String(m.has(\"1\"))", "false" },
        // an array of [k,v] pairs seeds the map; later duplicate keys win.
        .{ "String(new Map([[1,10],[2,20]]).get(2))", "20" },
        .{ "String(new Map([[1,10],[1,99]]).get(1))", "99" },
        .{ "String(new Map([[1,10],[2,20]]).size)", "2" },
        .{
            "(function(){var c=0;var s=Map.prototype.set;" ++
                "Map.prototype.set=function(k,v){c=c+1;return s.call(this,k,v)};" ++
                "new Map([[1,10],[2,20]]);Map.prototype.set=s;return String(c)})()",
            "2",
        },
        .{ "String(Map.prototype.constructor===Map)", "true" },
        // a re-set after delete re-establishes the entry.
        .{ "var m=new Map(); m.set(1,2); m.delete(1); m.set(1,9); String(m.get(1))", "9" },
        // set returns the receiver, so the calls chain.
        .{ "String(new Map().set(1,2).set(3,4).size)", "2" },
        .{ "String(new Map().set(1,2).set(1,9).get(1))", "9" }, // chained replace
        // generic receivers via Function.prototype.call on the now-first-class native methods:
        // a prototype method invoked with an explicit Map `this` (Map.prototype.set.call(m, k, v)).
        .{ "var m=new Map(); Map.prototype.set.call(m,1,2); String(m.get(1))", "2" },
        .{ "var m=new Map([[1,10]]); String(Map.prototype.get.call(m,1))", "10" },
        .{ "var m=new Map([[1,10],[2,20]]); String(Map.prototype.has.call(m,2))", "true" },
        .{ "var m=new Map([[1,10],[2,20]]); String(m.size)", "2" },
        // bind fixes the Map receiver, so the bound method mutates it on a later bare call.
        .{ "var m=new Map(); var set=m.set.bind(m); set(5,50); String(m.get(5))", "50" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Map.prototype.forEach matches the stack oracle on both backends" {
    const ta = std.testing.allocator;
    const engine_mod = @import("../engine.zig");
    // forEach re-enters the VM through call_with_this. Each script ends in a NUMBER so the public
    // expect_fn_num drives both backends and compares the completions; the per-engine deinit's
    // live_count assert is the leak oracle (a per-run ref leak would fail teardown).
    const cases = [_]struct { src: []const u8, want: f64 }{
        // sum the values in insertion order -> 60
        .{
            .src = "var m=new Map();m.set(1,10);m.set(2,20);m.set(3,30);" ++
                "var t=0;m.forEach((v)=>{t=t+v;});t",
            .want = 60,
        },
        // the callback receives (value, key, map): sum keys -> 6
        .{
            .src = "var m=new Map();m.set(1,10);m.set(2,20);m.set(3,30);" ++
                "var t=0;m.forEach((v,k)=>{t=t+k;});t",
            .want = 6,
        },
        // the third argument is the map itself -> 1
        .{
            .src = "var m=new Map();m.set(1,2);var ok=0;m.forEach((v,k,c)=>{ok=(c===m)?1:0;});ok",
            .want = 1,
        },
        // thisArg binds into the callback -> 9
        .{
            .src = "var m=new Map();m.set(1,2);var r=0;m.forEach(function(v){r=this.n;},{n:9});r",
            .want = 9,
        },
        // an empty map never calls back -> 0
        .{ .src = "var m=new Map();var c=0;m.forEach((v)=>{c=c+1;});c", .want = 0 },
        // forEach reached generically via Function.prototype.call (explicit Map this) -> 30
        .{
            .src = "var m=new Map();m.set(1,10);m.set(2,20);var t=0;" ++
                "Map.prototype.forEach.call(m,function(v){t=t+v;});t",
            .want = 30,
        },
    };
    for (cases) |c| try engine_mod.expect_fn_num(ta, c.src, c.want);
}

test "Map: iterators walk entries in insertion order on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var it=new Map([[1,2],[3,4]]).keys(); String(it.next().value)", "1" },
        .{ "var it=new Map([[1,2],[3,4]]).values(); it.next(); String(it.next().value)", "4" },
        .{ "var e=new Map([[1,2]]).entries().next().value; String(e[0])+','+String(e[1])", "1,2" },
        .{ "var it=new Map([[1,2]]).keys(); it.next(); String(it.next().done)", "true" },
        .{ "var m=new Map([[1,2]]); String(m[Symbol.iterator]().next().value[1])", "2" },
        .{ "String(new Map(new Map([[1,2],[3,4]])).size)", "2" },
        .{ "var s='no'; try { new Map().keys.call({}) } catch(e) { s=e.name } s", "TypeError" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
