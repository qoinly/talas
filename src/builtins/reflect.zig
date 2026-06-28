//! The `Reflect` namespace global: a thin reflective layer over the object model. Each
//! method forwards to the same value.zig primitives the `Object` statics use (own_atoms,
//! set_proto, object_proto_lookup), so Reflect adds no new object semantics - only the
//! method-style surface. Opt-in, like Math/JSON. NOT callable and carries no prototype.
//!
//! apply/construct/deleteProperty are not provided: a native cannot bind a custom `this`
//! on a call re-entry (call_value binds undefined), cannot trigger [[Construct]], and the
//! add-only shape model has no property deletion.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

// The interned atom for a string key argument, or null when the argument is not a string
// or its name was never interned (so it is a property of no object). A lookup, never an
// intern: an adversarial computed key must not grow the atom table on a read.
fn read_key(host: *Host, key_val: Value) ?u32 {
    if (!key_val.is(.string)) return null;
    return host.heap.atoms.lookup(key_val.as(value.String).bytes);
}

// Reflect.get(target, key): the ordinary [[Get]] - own property, else the prototype chain,
// else undefined. The optional receiver argument only matters for accessors, which this
// subset does not model, so it is ignored. A non-object target is undefined (a TypeError in
// the spec, which a native cannot throw).
fn reflect_get(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 2 or !args[0].is(.object)) return Value.undef;
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const key = read_key(host, args[1]) orelse return Value.undef;
    if (obj.shape.find_slot(key)) |slot| {
        assert(slot < obj.slots.len);
        const v = obj.slots[slot];
        gc.dup(v); // the returned reference is owned by the caller
        return v;
    }
    if (value.object_proto_lookup(host.heap, obj, key)) |hit| {
        assert(hit.slot < hit.holder.slots.len);
        const v = hit.holder.slots[hit.slot];
        gc.dup(v);
        return v;
    }
    return Value.undef;
}

// Reflect.set(target, key, value): the ordinary [[Set]] of an own data property; returns the
// boolean success. A non-object target or a non-string key is false (no symbol keys here).
fn reflect_set(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 3 or !args[0].is(.object) or !args[1].is(.string)) return Value.from_bool(false);
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const key = host.heap.atoms.intern(host.heap.gpa, args[1].as(value.String).bytes) catch
        return Value.from_bool(false);
    const v = args[2];
    gc.dup(v); // obj's slot owns its own ref; set transfers it in
    obj.set(host.heap, key, v) catch {
        gc.drop(host.heap, v); // set failed before moving v in: release our ref
        return Value.from_bool(false);
    };
    return Value.from_bool(true);
}

// Reflect.has(target, key): the `in` operator - own property or anywhere on the prototype
// chain. A non-object target is false.
fn reflect_has(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 2 or !args[0].is(.object)) return Value.from_bool(false);
    const obj = args[0].as(Object);
    const key = read_key(host, args[1]) orelse return Value.from_bool(false);
    if (obj.shape.find_slot(key) != null) return Value.from_bool(true);
    return Value.from_bool(value.object_proto_lookup(host.heap, obj, key) != null);
}

// Drop the first `built` elements of a partly-filled items slice and free it, returning
// undefined - the OOM unwind for the ownKeys array builder.
fn unwind_items(heap: *gc.Heap, items: []Value, built: u32) Value {
    var i: u32 = 0;
    while (i < built) : (i += 1) gc.drop(heap, items[i]);
    heap.gpa.free(items);
    return Value.undef;
}

fn empty_array(heap: *gc.Heap) Value {
    const arr = value.new_array(heap, &.{}) catch return Value.undef;
    return Value.ref(arr);
}

// Reflect.ownKeys(target): the own string keys in insertion order as an array of fresh heap
// strings. No symbol keys in this subset, so this equals Object.getOwnPropertyNames. A
// non-object target yields an empty array (a TypeError in the spec, which a native cannot
// throw).
fn reflect_own_keys(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) return empty_array(host.heap);
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const n = obj.shape.prop_count;
    if (n == 0) return empty_array(host.heap);
    assert(n <= limits.property_count_max);
    const atoms = host.arena.alloc(u32, n) catch return Value.undef; // slot-order scratch
    _ = value.own_atoms(obj, atoms);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var built: u32 = 0;
    for (atoms, 0..) |a, i| {
        const s = value.new_string(host.heap, host.heap.atoms.name(a)) catch
            return unwind_items(host.heap, items, built);
        items[i] = Value.ref(s);
        built += 1;
    }
    const arr = value.new_array(host.heap, items) catch
        return unwind_items(host.heap, items, built);
    return Value.ref(arr);
}

// Reflect.getPrototypeOf(target): a plain object's shape carries no proto (it inherits the
// intrinsic Object.prototype via the kind table), so a null shape.proto reports that
// intrinsic. A non-object target is null (no primitive boxing here).
fn reflect_get_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) return Value.nul;
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const proto = obj.shape.proto orelse host.heap.kind_proto[@intFromEnum(value.Kind.object)];
    if (proto) |p| {
        gc.dup(Value.ref(p)); // the returned reference is owned by the caller
        return Value.ref(p);
    }
    return Value.nul;
}

// Reflect.setPrototypeOf(target, proto): re-root target's shape chain onto proto (an object
// or null); returns the boolean success. A non-object target, a non-object/non-null proto,
// or an OOM is false.
fn reflect_set_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 2 or !args[0].is(.object)) return Value.from_bool(false);
    const obj = args[0].as(Object);
    const new_proto: ?*Object = if (args[1].is(.object))
        args[1].as(Object)
    else if (args[1].is(.nul))
        null
    else
        return Value.from_bool(false);
    value.set_proto(host.heap, obj, new_proto) catch return Value.from_bool(false);
    return Value.from_bool(true);
}

// Reflect.defineProperty(target, key, desc): store desc.value under key (a data property) and
// return the boolean success. The attribute flags and any get/set accessor are ignored (not
// modelled). A descriptor without an own `value` leaves an existing key untouched and creates
// a missing key as undefined.
fn reflect_define_property(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 3 or !args[0].is(.object) or !args[1].is(.string)) return Value.from_bool(false);
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const key = host.heap.atoms.intern(host.heap.gpa, args[1].as(value.String).bytes) catch
        return Value.from_bool(false);
    const desc = args[2];
    const value_atom = host.heap.atoms.intern(host.heap.gpa, "value") catch
        return Value.from_bool(false);
    const has_value = desc.is(.object) and desc.as(Object).shape.find_slot(value_atom) != null;
    if (has_value) {
        const v = desc.as(Object).get(value_atom);
        gc.dup(v);
        obj.set(host.heap, key, v) catch {
            gc.drop(host.heap, v);
            return Value.from_bool(false);
        };
    } else if (obj.shape.find_slot(key) == null) {
        obj.set(host.heap, key, Value.undef) catch return Value.from_bool(false);
    }
    return Value.from_bool(true);
}

/// Builds the `Reflect` namespace object on the GC heap, like Math/JSON: native functions
/// under named properties, no prototype model and not callable.
pub fn build_reflect(heap: *gc.Heap) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    try o.set_named(heap, "get", Value.from_native(&reflect_get));
    try o.set_named(heap, "set", Value.from_native(&reflect_set));
    try o.set_named(heap, "has", Value.from_native(&reflect_has));
    try o.set_named(heap, "ownKeys", Value.from_native(&reflect_own_keys));
    try o.set_named(heap, "getPrototypeOf", Value.from_native(&reflect_get_proto));
    try o.set_named(heap, "setPrototypeOf", Value.from_native(&reflect_set_proto));
    try o.set_named(heap, "defineProperty", Value.from_native(&reflect_define_property));
    assert(o.shape.prop_count == 7);
    return o;
}

/// Registers the `Reflect` global (a namespace object). Opt-in, like Math.
pub fn register_reflect(globals: *Globals, heap: *gc.Heap) !void {
    const o = try build_reflect(heap);
    try host_iface.define_global(globals, heap, "Reflect", Value.ref(o));
}

test "Reflect: the reflection battery matches the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // get/set/has/ownKeys/getPrototypeOf/setPrototypeOf/defineProperty over the object model.
    // Every case ends in a string (booleans/arrays wrapped through String()) so both backends'
    // completions compare byte-for-byte and the heap returns to the registered baseline.
    const cases = [_][2][]const u8{
        .{ "String(Reflect.has({a: 1}, \"a\"))", "true" },
        .{ "String(Reflect.has({a: 1}, \"b\"))", "false" },
        .{ "String(Reflect.has({}, \"toString\"))", "true" }, // inherited from Object.prototype
        .{ "String(Reflect.get({a: 5}, \"a\"))", "5" },
        .{ "String(Reflect.get({a: 5}, \"b\"))", "undefined" },
        .{ "String(Reflect.get({}, \"toString\") === Object.prototype.toString)", "true" },
        .{ "var o = {}; String(Reflect.set(o, \"x\", 9)) + \":\" + String(o.x)", "true:9" },
        .{ "String(Reflect.set(5, \"x\", 9))", "false" }, // a non-object target fails
        .{ "String(Reflect.ownKeys({a: 1, b: 2}))", "a,b" },
        .{ "String(Reflect.ownKeys({a: 1, b: 2}).length)", "2" },
        .{ "String(Reflect.ownKeys({}).length)", "0" },
        .{ "String(Reflect.getPrototypeOf({}) === Object.prototype)", "true" },
        // setPrototypeOf re-roots onto a real object, observable through identity + inherited get.
        .{ "var p = {t: 1}; var o = {}; Reflect.setPrototypeOf(o, p);" ++
            " String(Reflect.getPrototypeOf(o) === p)", "true" },
        .{ "var p = {t: 1}; var o = {}; Reflect.setPrototypeOf(o, p);" ++
            " String(Reflect.get(o, \"t\"))", "1" },
        .{ "String(Reflect.setPrototypeOf({}, null))", "true" },
        .{ "var o = {}; String(Reflect.defineProperty(o, \"k\", {value: 7}))" ++
            " + \":\" + String(o.k)", "true:7" },
        .{ "String(Reflect.defineProperty(5, \"k\", {value: 7}))", "false" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
