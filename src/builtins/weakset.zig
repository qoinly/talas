//! The `WeakSet` global: the constructable `new WeakSet([iterable])` and WeakSet.prototype
//! (add/has/delete). A WeakSet instance is a plain object whose elements live in an ordered Array
//! under a reserved leading-NUL key the lexer cannot produce, with its prototype set to
//! WeakSet.prototype.
//! Opt-in, like Set.
//!
//! A WeakSet value MUST be able to be held weakly (an object-like value or symbol); other
//! primitives throw in `add` and degrade to absent in `has`/`delete`.
//!
//! The backing is a STRONG reference (the elements array owns each value), so this models the API
//! surface and the throws, not true weakness: GC-driven collection needs collector integration and
//! is deferred. Element identity is reference identity (objects compare by header), and insertion
//! order is preserved. `WeakSet(...)` without `new` is rejected (NotCallable) since the constructor
//! carries no call handler - the same core gap Set/Map/Date have.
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

// The elements Array lives under a reserved key distinct from Set's.
const ws_data_key = "\x00wsd";

fn can_be_held_weakly(v: Value) bool {
    return value.is_object_like(v.kind()) or v.is(.symbol);
}

// The elements Array of a WeakSet instance, or null when `this` is not a WeakSet.
fn data_array(host: *Host, this: Value) ?*Array {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, ws_data_key);
    return if (v.is(.array)) v.as(Array) else null;
}

// The elements Array of a WeakSet instance, or a staged TypeError: the spec's RequireInternalSlot,
// so a WeakSet.prototype method on a non-WeakSet `this` (a primitive, a plain object, a Set, a Map,
// or WeakSet.prototype itself) is a TypeError rather than a silent undefined.
fn data_array_or_throw(host: *Host, this: Value) ?*Array {
    return data_array(host, this) orelse {
        host.throw_error(
            .type_error,
            "WeakSet.prototype method called on an incompatible receiver",
        );
        return null;
    };
}

// The index of `key` in `arr` by reference identity, or null if absent. A bounded linear scan; a
// primitive `key` matches no stored object, so it threads through as "absent" (the silent-degrade
// path has/delete rely on).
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

// WeakSet.prototype.add(value): a non-object value is the invariant violation (TypeError);
// otherwise insert `value` if absent (identity), preserving insertion order, and return the
// receiver.
fn ws_add(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    const v = arg_at(args, 0);
    if (!can_be_held_weakly(v)) {
        host.throw_error(.type_error, "Invalid value used in WeakSet");
        return Value.undef;
    }
    if (index_of(arr, v) == null) arr_push(host.heap, arr, v) catch return Value.undef;
    gc.dup(this); // the returned receiver is owned by the caller
    return this;
}

// WeakSet.prototype.has(value): whether `value` is an element (identity). A value that cannot be
// held weakly matches nothing, so this returns false rather than throwing.
fn ws_has(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    return Value.from_bool(index_of(arr, arg_at(args, 0)) != null);
}

// WeakSet.prototype.delete(value): remove `value` if present, returning whether it was there. A
// value that cannot be held weakly matches nothing, so this returns false rather than throwing.
fn ws_delete(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arr = data_array_or_throw(host, this) orelse return Value.undef;
    if (index_of(arr, arg_at(args, 0))) |i| {
        assert(i < arr.items.len);
        arr_remove(host.heap, arr, i);
        return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

// Re-root `obj` onto WeakSet.prototype, found via the registered global (set_proto dups it). A
// missing WeakSet global leaves the instance prototype-less; it still carries its data array.
fn ws_instance_proto(host: *Host, obj: *Object) gc.Error!void {
    const ctor = host.global("WeakSet") orelse return;
    if (!ctor.is(.object)) return;
    const proto_v = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
    if (proto_v.is(.object)) try value.set_proto(host.heap, obj, proto_v.as(Object));
}

fn weakset_seed_iterable(host: *Host, set: Value, iterable: Value) bool {
    const add_atom = host.heap.atoms.intern(host.heap.gpa, "add") catch return false;
    const adder = abstract_ops.get(host, set, add_atom) catch return false;
    defer gc.drop(host.heap, adder);
    if (!value.is_callable(adder, &host.heap.atoms)) {
        host.throw_error(.type_error, "WeakSet adder is not callable");
        return false;
    }
    var iter = (abstract_ops.get_iterator(host, iterable) catch return false) orelse {
        host.throw_error(.type_error, "WeakSet constructor source is not iterable");
        return false;
    };
    defer iter.deinit(host.heap);
    const direct = adder.is(.native) and adder.as_native() == &ws_add;
    const arr = if (direct) data_array(host, set) orelse return false else null;
    var i: usize = 0;
    while (i < limits.array_len_max) : (i += 1) {
        const maybe_value = abstract_ops.iterator_next_value(host, &iter) catch {
            abstract_ops.iterator_close_abrupt(host, &iter);
            return false;
        };
        const v = maybe_value orelse return true;
        if (arr) |a| {
            if (!can_be_held_weakly(v)) {
                gc.drop(host.heap, v);
                host.throw_error(.type_error, "Invalid value used in WeakSet");
                abstract_ops.iterator_close_abrupt(host, &iter);
                return false;
            }
            if (index_of(a, v) == null) {
                arr_push(host.heap, a, v) catch {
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
    const extra = abstract_ops.iterator_next_value(host, &iter) catch {
        abstract_ops.iterator_close_abrupt(host, &iter);
        return false;
    };
    if (extra == null) return true;
    gc.drop(host.heap, extra.?);
    host.throw_error(.range_error, "WeakSet constructor source exceeds the element limit");
    abstract_ops.iterator_close_abrupt(host, &iter);
    return false;
}

fn js_weakset_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const obj = value.new_object(host.heap) catch return Value.undef;
    ws_instance_proto(host, obj) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    const arr = value.new_array(host.heap, &.{}) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    obj.set_named(host.heap, ws_data_key, Value.ref(arr)) catch {
        gc.drop(host.heap, Value.ref(arr));
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    if (args.len >= 1 and !args[0].is(.undef) and !args[0].is(.nul)) {
        if (!weakset_seed_iterable(host, Value.ref(obj), args[0])) {
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        }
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

pub fn build_weakset_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "add", Value.from_native(&ws_add));
    try p.set_named(heap, "has", Value.from_native(&ws_has));
    try p.set_named(heap, "delete", Value.from_native(&ws_delete));
    assert(p.shape.prop_count == 3);
    return p;
}

/// Builds the `WeakSet` constructor object: the reserved construct handler (so `new WeakSet(...)`
/// builds an instance), a `prototype` property (WeakSet.prototype), and the
/// `prototype.constructor === WeakSet` back-link (a cycle the collector reclaims). NOT callable: no
/// call handler, so `WeakSet()` without `new` is rejected (NotCallable), as the spec's TypeError
/// approximation.
pub fn build_weakset(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&js_weakset_construct));
    try define_data(heap, o, "length", Value.num(0));
    const name = try value.new_string(heap, "WeakSet");
    define_data(heap, o, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on WeakSet.prototype
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o)); // the back-link's `constructor` slot owns a ref on WeakSet
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    assert(o.shape.prop_count == 4);
    return o;
}

/// Registers the `WeakSet` global (the constructable surface and WeakSet.prototype). Opt-in, like
/// Set.
pub fn register_weakset(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_weakset_proto(heap); // rc1; the WeakSet object's prototype slot dups it
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_weakset(heap, proto);
    try host_iface.define_global(globals, heap, "WeakSet", Value.ref(obj));
    gc.drop(heap, Value.ref(proto)); // the prototype slot holds its own dup; drop the builder ref
}

test "build_weakset frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object, and on success the WeakSet <-> prototype.constructor cycle (rooted
    // only through the dropped builder refs) must be reclaimed by heap.deinit's collection - every
    // case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 70) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_weakset_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_weakset(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the WeakSet root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "WeakSet: the constructor + core methods match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Construction, add/has/delete, object identity, the non-object-value TypeError, the
    // incompatible-receiver TypeError, and array-seeded construction. Each case ends in a string;
    // both backends must agree and the heap returns to baseline.
    const cases = [_][2][]const u8{
        .{ "String(typeof new WeakSet())", "object" },
        .{ "typeof WeakSet", "function" },
        .{ "WeakSet.name", "WeakSet" },
        .{ "String(WeakSet.length)", "0" },
        .{ "String(Object.getPrototypeOf(WeakSet)===Function.prototype)", "true" },
        .{ "String(new WeakSet(null).has({}))", "false" },
        .{ "var o={}; var s=new WeakSet(); s.add(o); String(s.has(o))", "true" },
        .{ "var s=new WeakSet(); String(s.has({}))", "false" },
        .{ "var o={}; var s=new WeakSet(); s.add(o); String(s.delete(o))", "true" },
        .{ "var s=new WeakSet(); String(s.delete({}))", "false" },
        .{ "var o={}; var s=new WeakSet(); s.add(o); s.delete(o); String(s.has(o))", "false" },
        // add returns the receiver, so calls chain.
        .{ "var o={}; var s=new WeakSet(); String(s.add(o)===s)", "true" },
        // adding the same object twice is a no-op (dedup by identity).
        .{ "var o={}; var s=new WeakSet(); s.add(o); s.add(o); String(s.has(o))", "true" },
        // distinct objects do not collide.
        .{ "var s=new WeakSet(); s.add({}); String(s.has({}))", "false" },
        // an array (an object) is a valid element.
        .{ "var a=[1]; var s=new WeakSet(); s.add(a); String(s.has(a))", "true" },
        // a non-object value throws a TypeError, caught here.
        .{ "var s=new WeakSet(); var e=0; try{s.add(1);}catch(x){e=1;} String(e)", "1" },
        .{ "var s=new WeakSet(); var e=0; try{s.add('s');}catch(x){e=1;} String(e)", "1" },
        .{ "var s=new WeakSet(); var e=0; try{s.add(null);}catch(x){e=1;} String(e)", "1" },
        // has/delete with a non-object value degrade quietly (no throw).
        .{ "var s=new WeakSet(); String(s.has(1))", "false" },
        .{ "var s=new WeakSet(); String(s.delete(1))", "false" },
        // a method on an incompatible receiver throws a TypeError, caught here.
        .{ "var e=0; try{WeakSet.prototype.add.call(0,{});}catch(x){e=1;} String(e)", "1" },
        .{ "var e=0; try{WeakSet.prototype.has.call(0,{});}catch(x){e=1;} String(e)", "1" },
        .{ "String(WeakSet.prototype.constructor===WeakSet)", "true" },
        // an array of objects seeds the set.
        .{ "var o={}; String(new WeakSet([o]).has(o))", "true" },
        .{
            "(function(){var o={};var c=0;var a=WeakSet.prototype.add;" ++
                "WeakSet.prototype.add=function(v){c=c+1;return a.call(this,v)};" ++
                "new WeakSet([o]);WeakSet.prototype.add=a;return String(c)})()",
            "1",
        },
        .{ "var k=Symbol(); String(new WeakSet([k]).has(k))", "true" },
        // a seed entry that cannot be held weakly throws, caught here.
        .{ "var e=0; try{new WeakSet([1]);}catch(x){e=1;} String(e)", "1" },
        // generic receivers via Function.prototype.call on the first-class native methods.
        .{
            "var o={}; var s=new WeakSet();" ++
                "WeakSet.prototype.add.call(s,o); String(s.has(o))",
            "true",
        },
        .{ "var o={}; var s=new WeakSet([o]); String(WeakSet.prototype.has.call(s,o))", "true" },
        // bind fixes the WeakSet receiver, so the bound method mutates it on a later bare call.
        .{
            "var o={}; var s=new WeakSet();" ++
                "var add=s.add.bind(s); add(o); String(s.has(o))",
            "true",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
