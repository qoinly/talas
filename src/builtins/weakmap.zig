//! The `WeakMap` global: the constructable `new WeakMap([entries])` and WeakMap.prototype (set/get/
//! has/delete). A WeakMap instance is a plain object whose keys and values live in two PARALLEL
//! ordered Arrays under reserved leading-NUL keys the lexer cannot produce, with its prototype set
//! to WeakMap.prototype. Opt-in, like Map.
//!
//! A WeakMap key MUST be able to be held weakly (an object-like value or symbol); any other
//! primitive key is the defining invariant violation and `set` throws a TypeError.
//!
//! The backing is a STRONG reference (the keys array owns each key), so this models the API surface
//! and the throws, not true weakness: GC-driven key collection needs collector integration and is
//! deferred. Key identity is reference identity (objects compare by header), and insertion order is
//! preserved. `WeakMap(...)` without `new` is rejected (NotCallable) since the constructor carries
//! no call handler - the same core gap Map/Set/Date have.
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

// The keys and values Arrays live under reserved keys distinct from Map's, kept parallel.
const wm_keys_key = "\x00wmk";
const wm_vals_key = "\x00wmv";

fn can_be_held_weakly(v: Value) bool {
    return value.is_object_like(v.kind()) or v.is(.symbol);
}

// The Array stored under `key` on a WeakMap instance, or null when `this` is not a WeakMap (no
// slot). Keys are objects compared by identity, so no SameValueZero normalization is needed.
fn data_array(host: *Host, this: Value, key: []const u8) ?*Array {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, key);
    return if (v.is(.array)) v.as(Array) else null;
}

// The keys Array of a WeakMap instance, or a staged TypeError.
fn keys_or_throw(host: *Host, this: Value) ?*Array {
    return data_array(host, this, wm_keys_key) orelse {
        host.throw_error(
            .type_error,
            "WeakMap.prototype method called on an incompatible receiver",
        );
        return null;
    };
}

// The index of `key` in `arr` by reference identity, or null if absent. A bounded linear scan; a
// primitive `key` matches no stored object, so it threads through as "absent" (the silent-degrade
// path get/has/delete rely on).
fn index_of(arr: *const Array, key: Value) ?usize {
    for (arr.items, 0..) |elem, i| {
        assert(i < limits.array_len_max);
        if (value.strict_equal(elem, key)) return i;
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

// Insert or update the (key, val) entry, keeping the keys/values arrays parallel: an existing key
// (identity) overwrites its value in place; a new key appends to both arrays. On an append OOM the
// half-added key is rolled back so the two arrays never desynchronize. The caller has already
// proven `key` can be held weakly. `key` and `val` are borrowed (dup'd into their slots here).
fn wm_put(heap: *gc.Heap, ka: *Array, va: *Array, key: Value, val: Value) gc.Error!void {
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

// WeakMap.prototype.set(key, value): a non-object key is the invariant violation (TypeError);
// otherwise insert or update the entry and return the receiver.
fn wm_set(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, wm_vals_key) orelse return Value.undef;
    const key = arg_at(args, 0);
    if (!can_be_held_weakly(key)) {
        host.throw_error(.type_error, "Invalid value used as WeakMap key");
        return Value.undef;
    }
    wm_put(host.heap, ka, va, key, arg_at(args, 1)) catch return Value.undef;
    gc.dup(this); // the returned receiver is owned by the caller
    return this;
}

// WeakMap.prototype.get(key): the value for `key` (identity), or undefined if absent (or the key
// cannot be held weakly - a primitive matches no stored object). The returned value is dup'd.
fn wm_get(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, wm_vals_key) orelse return Value.undef;
    if (index_of(ka, arg_at(args, 0))) |i| {
        assert(i < va.items.len);
        gc.dup(va.items[i]);
        return va.items[i];
    }
    return Value.undef;
}

// WeakMap.prototype.has(key): whether an entry with `key` exists (identity). A key that cannot be
// held weakly matches nothing, so this returns false rather than throwing.
fn wm_has(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    return Value.from_bool(index_of(ka, arg_at(args, 0)) != null);
}

// WeakMap.prototype.delete(key): remove the entry if present, returning whether it was there. Both
// parallel arrays drop their index-i slot, preserving the invariant. A key that cannot be held
// weakly matches nothing, so this returns false rather than throwing.
fn wm_delete(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const ka = keys_or_throw(host, this) orelse return Value.undef;
    const va = data_array(host, this, wm_vals_key) orelse return Value.undef;
    if (index_of(ka, arg_at(args, 0))) |i| {
        assert(i < va.items.len);
        arr_remove(host.heap, ka, i);
        arr_remove(host.heap, va, i);
        return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

// Re-root `obj` onto WeakMap.prototype, found via the registered global (set_proto dups it). A
// missing WeakMap global leaves the instance prototype-less; it still carries its data arrays.
fn wm_instance_proto(host: *Host, obj: *Object) gc.Error!void {
    const ctor = host.global("WeakMap") orelse return;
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
        host.throw_error(.type_error, "WeakMap iterator value is not an object");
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

fn weakmap_apply_entry(
    host: *Host,
    map: Value,
    adder: Value,
    direct_keys: ?*Array,
    direct_vals: ?*Array,
    entry: Value,
) bool {
    const key = entry_index_value(host, entry, 0) orelse {
        gc.drop(host.heap, entry);
        return false;
    };
    const val = entry_index_value(host, entry, 1) orelse {
        gc.drop(host.heap, key);
        gc.drop(host.heap, entry);
        return false;
    };
    if (direct_keys) |ka| {
        const va = direct_vals.?;
        if (!can_be_held_weakly(key)) {
            gc.drop(host.heap, val);
            gc.drop(host.heap, key);
            gc.drop(host.heap, entry);
            host.throw_error(.type_error, "Invalid value used as WeakMap key");
            return false;
        }
        wm_put(host.heap, ka, va, key, val) catch {
            gc.drop(host.heap, val);
            gc.drop(host.heap, key);
            gc.drop(host.heap, entry);
            return false;
        };
    } else {
        const r = host.call_with_this(adder, map, &.{ key, val }) catch {
            gc.drop(host.heap, val);
            gc.drop(host.heap, key);
            gc.drop(host.heap, entry);
            return false;
        };
        gc.drop(host.heap, r);
    }
    gc.drop(host.heap, val);
    gc.drop(host.heap, key);
    gc.drop(host.heap, entry);
    return true;
}

fn weakmap_seed_iterable(host: *Host, map: Value, iterable: Value) bool {
    const set_atom = host.heap.atoms.intern(host.heap.gpa, "set") catch return false;
    const adder = abstract_ops.get(host, map, set_atom) catch return false;
    defer gc.drop(host.heap, adder);
    if (!value.is_callable(adder, &host.heap.atoms)) {
        host.throw_error(.type_error, "WeakMap setter is not callable");
        return false;
    }
    var iter = (abstract_ops.get_iterator(host, iterable) catch return false) orelse {
        host.throw_error(.type_error, "WeakMap constructor source is not iterable");
        return false;
    };
    defer iter.deinit(host.heap);
    const direct = adder.is(.native) and adder.as_native() == &wm_set;
    const direct_keys = if (direct)
        data_array(host, map, wm_keys_key) orelse return false
    else
        null;
    const direct_vals = if (direct)
        data_array(host, map, wm_vals_key) orelse return false
    else
        null;
    var i: usize = 0;
    while (i < limits.array_len_max) : (i += 1) {
        const maybe_entry = abstract_ops.iterator_next_value(host, &iter) catch {
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        const entry = maybe_entry orelse return true;
        if (!weakmap_apply_entry(host, map, adder, direct_keys, direct_vals, entry)) {
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        }
    }
    const extra = abstract_ops.iterator_next_value(host, &iter) catch {
        abstract_ops.iterator_close_abrupt(host, &iter);
        return false;
    };
    if (extra == null) return true;
    gc.drop(host.heap, extra.?);
    host.throw_error(.range_error, "WeakMap constructor source exceeds the element limit");
    abstract_ops.iterator_close_abrupt(host, &iter);
    return false;
}

fn js_weakmap_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const obj = value.new_object(host.heap) catch return Value.undef;
    wm_instance_proto(host, obj) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    const ka = attach_array(host, obj, wm_keys_key) orelse return Value.undef;
    const va = attach_array(host, obj, wm_vals_key) orelse return Value.undef;
    _ = ka;
    _ = va;
    if (args.len >= 1 and !args[0].is(.undef) and !args[0].is(.nul) and
        !weakmap_seed_iterable(host, Value.ref(obj), args[0]))
    {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    }
    return Value.ref(obj);
}

fn define_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

pub fn build_weakmap_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "set", Value.from_native(&wm_set));
    try p.set_named(heap, "get", Value.from_native(&wm_get));
    try p.set_named(heap, "has", Value.from_native(&wm_has));
    try p.set_named(heap, "delete", Value.from_native(&wm_delete));
    assert(p.shape.prop_count == 4);
    return p;
}

/// Builds the `WeakMap` constructor object: the reserved construct handler (so `new WeakMap(...)`
/// builds an instance), a `prototype` property (WeakMap.prototype), and the
/// `prototype.constructor === WeakMap` back-link (a cycle the collector reclaims). NOT callable: no
/// call handler, so `WeakMap()` without `new` is rejected (NotCallable), as the spec's TypeError
/// approximation.
pub fn build_weakmap(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&js_weakmap_construct));
    try define_data(heap, o, "length", Value.num(0));
    const name = try value.new_string(heap, "WeakMap");
    define_data(heap, o, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on WeakMap.prototype
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o)); // the back-link's `constructor` slot owns a ref on WeakMap
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    assert(o.shape.prop_count == 4);
    return o;
}

/// Registers the `WeakMap` global (the constructable surface and WeakMap.prototype). Opt-in, like
/// Map.
pub fn register_weakmap(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_weakmap_proto(heap); // rc1; the WeakMap object's prototype slot dups it
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_weakmap(heap, proto);
    try host_iface.define_global(globals, heap, "WeakMap", Value.ref(obj));
    gc.drop(heap, Value.ref(proto)); // the prototype slot holds its own dup; drop the builder ref
}

test "build_weakmap frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object, and on success the WeakMap <-> prototype.constructor cycle (rooted
    // only through the dropped builder refs) must be reclaimed by heap.deinit's collection - every
    // case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 80) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_weakmap_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_weakmap(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the WeakMap root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "WeakMap: the constructor + core methods match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Construction, set/get/has/delete, object-key identity, value replacement, the non-object-key
    // TypeError, the incompatible-receiver TypeError, and entry-seeded construction. Each case ends
    // in a string; both backends must agree and the heap returns to baseline.
    const cases = [_][2][]const u8{
        .{ "String(typeof new WeakMap())", "object" },
        .{ "typeof WeakMap", "function" },
        .{ "WeakMap.name", "WeakMap" },
        .{ "String(WeakMap.length)", "0" },
        .{ "String(Object.getPrototypeOf(WeakMap)===Function.prototype)", "true" },
        .{ "String(new WeakMap(null).has({}))", "false" },
        .{ "var k={}; var m=new WeakMap(); m.set(k,2); String(m.get(k))", "2" },
        .{ "var m=new WeakMap(); String(m.get({}))", "undefined" }, // absent key
        .{ "var k={}; var m=new WeakMap(); m.set(k,2); String(m.has(k))", "true" },
        .{ "var m=new WeakMap(); String(m.has({}))", "false" },
        // set replaces the value for an existing key (no new entry).
        .{ "var k={}; var m=new WeakMap(); m.set(k,2); m.set(k,9); String(m.get(k))", "9" },
        .{ "var k={}; var m=new WeakMap(); m.set(k,2); String(m.delete(k))", "true" },
        .{ "var m=new WeakMap(); String(m.delete({}))", "false" },
        .{ "var k={}; var m=new WeakMap(); m.set(k,2); m.delete(k); String(m.has(k))", "false" },
        // set returns the receiver, so calls chain.
        .{ "var k={}; var m=new WeakMap(); String(m.set(k,2)===m)", "true" },
        // distinct object keys do not collide.
        .{ "var m=new WeakMap(); m.set({},1); String(m.get({}))", "undefined" },
        // an array (an object) is a valid key.
        .{ "var k=[1]; var m=new WeakMap(); m.set(k,7); String(m.get(k))", "7" },
        // a non-object key throws a TypeError, caught here.
        .{ "var m=new WeakMap(); var e=0; try{m.set(1,2);}catch(x){e=1;} String(e)", "1" },
        .{ "var m=new WeakMap(); var e=0; try{m.set('s',2);}catch(x){e=1;} String(e)", "1" },
        .{ "var m=new WeakMap(); var e=0; try{m.set(null,2);}catch(x){e=1;} String(e)", "1" },
        // get/has/delete with a non-object key degrade quietly (no throw).
        .{ "var m=new WeakMap(); String(m.has(1))", "false" },
        .{ "var m=new WeakMap(); String(m.delete(1))", "false" },
        .{ "var m=new WeakMap(); String(m.get(1))", "undefined" },
        // a method on an incompatible receiver throws a TypeError, caught here.
        .{ "var e=0; try{WeakMap.prototype.set.call(0,{},1);}catch(x){e=1;} String(e)", "1" },
        .{ "var e=0; try{WeakMap.prototype.get.call(0,{});}catch(x){e=1;} String(e)", "1" },
        .{ "String(WeakMap.prototype.constructor===WeakMap)", "true" },
        // an array of [k,v] pairs seeds the map; later duplicate keys win.
        .{ "var k={}; String(new WeakMap([[k,10]]).get(k))", "10" },
        .{ "var k={}; String(new WeakMap([[k,10],[k,99]]).get(k))", "99" },
        .{
            "(function(){var k={};var c=0;var s=WeakMap.prototype.set;" ++
                "WeakMap.prototype.set=function(a,b){c=c+1;return s.call(this,a,b)};" ++
                "new WeakMap([[k,10]]);WeakMap.prototype.set=s;return String(c)})()",
            "1",
        },
        .{ "var k=Symbol(); String(new WeakMap([[k,10]]).get(k))", "10" },
        // a seed entry with a non-object key throws, caught here.
        .{ "var e=0; try{new WeakMap([[1,2]]);}catch(x){e=1;} String(e)", "1" },
        // generic receivers via Function.prototype.call on the first-class native methods.
        .{
            "var k={}; var m=new WeakMap();" ++
                "WeakMap.prototype.set.call(m,k,2); String(m.get(k))",
            "2",
        },
        .{ "var k={}; var m=new WeakMap([[k,10]]); String(WeakMap.prototype.get.call(m,k))", "10" },
        // bind fixes the WeakMap receiver, so the bound method mutates it on a later bare call.
        .{
            "var k={}; var m=new WeakMap();" ++
                "var set=m.set.bind(m); set(k,50); String(m.get(k))",
            "50",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
