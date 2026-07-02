//! The `Reflect` namespace global: a thin reflective layer over the object model. Each
//! method forwards to the same value.zig primitives the `Object` statics use (own_atoms,
//! set_proto, object_proto_lookup), so Reflect adds no new object semantics - only the
//! method-style surface. Opt-in, like Math/JSON. NOT callable and carries no prototype.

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
const Host = host_iface.Host;
const Globals = host_iface.Globals;

// ToPropertyKey(key_val) resolved to an interned atom for a READ. The shared sec.7.1.19 abstract
// op coerces the key first (so `Reflect.get(o, 0)` reads o["0"] and a key's user toString/valueOf
// runs, with a throw PROPAGATED), then the string arm is LOOKED UP - never interned - so an
// adversarial computed key cannot grow the atom table on a read. Null when the key names no
// existing atom, when it coerces to a symbol (no string atom in this subset, so it indexes
// nothing), or when the coercion threw (the staged throw re-raises) / OOM'd.
fn read_key(host: *Host, key_val: Value) ?u32 {
    const key = abstract_ops.to_property_key(host, key_val) catch |e| {
        // A non-coercible key object is the spec's ToPrimitive TypeError; the VM's error.TypeError
        // is not bridged by the host (it bridges only a user error.Thrown), so stage it here. A
        // user throw is already staged; an OOM / resource bound degrades to undefined.
        if (e == error.TypeError and host.pending_error.is(.undef))
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return null;
    };
    defer gc.drop(host.heap, key);
    if (!key.is(.string)) return null; // a symbol property key indexes nothing here
    return host.heap.atoms.lookup(key.as(value.String).bytes);
}

// ToPropertyKey(key_val) resolved to an interned atom for a WRITE (set/defineProperty): like
// read_key, but the coerced string arm is INTERNED, since a write legitimately introduces a new
// key. Null on a symbol key (unsupported - the caller rejects with false), a thrown coercion, or
// OOM.
fn write_key(host: *Host, key_val: Value) ?u32 {
    const key = abstract_ops.to_property_key(host, key_val) catch |e| {
        // A non-coercible key object is the spec's ToPrimitive TypeError; stage it (the host
        // bridges only a user error.Thrown). An OOM / resource bound degrades to undefined.
        if (e == error.TypeError and host.pending_error.is(.undef))
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return null;
    };
    defer gc.drop(host.heap, key);
    if (!key.is(.string)) return null; // a symbol property key has no string atom here
    return host.heap.atoms.intern(host.heap.gpa, key.as(value.String).bytes) catch return null;
}

// Reflect.get(target, key): the ordinary [[Get]] - own property, else the prototype chain,
// else undefined. The optional receiver argument only matters for accessors, which this
// subset does not model, so it is ignored. A non-object target is a TypeError (now raised
// natively).
fn reflect_get(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.get called on non-object");
        return Value.undef;
    }
    if (args.len < 2) return Value.undef;
    const key = read_key(host, args[1]) orelse return Value.undef;
    // OrdinaryGet via the shared sec.7.3.2 abstract op: own slot, prototype chain, and accessor
    // getters - which the direct slot read here previously skipped, returning the raw accessor
    // slot instead of invoking the getter. A throwing getter now propagates.
    return abstract_ops.get(host, args[0], key) catch return Value.undef;
}

// The [[Writable]] of `key` as `obj` resolves it - its own slot, else the first holder on the
// prototype chain, else (no such property anywhere) the default true. The data-property half of
// OrdinarySet's ownDesc lookup; accessor descriptors are unmodelled, so every resolved key reads
// as a data property.
fn resolved_writable(heap: *gc.Heap, obj: *const Object, key: u32) bool {
    if (obj.shape.find_slot_flags(key)) |sf| return sf.flags & value.attr_writable != 0;
    if (value.object_proto_lookup(heap, obj, key)) |hit| {
        if (hit.holder.shape.find_slot_flags(key)) |hsf| {
            return hsf.flags & value.attr_writable != 0;
        }
    }
    return true;
}

// Reflect.set(target, key, value[, receiver]): the ordinary [[Set]] of a data property, returning
// the boolean success. A non-object target is a TypeError (raised natively); a non-string key is
// false (no symbol keys here). OrdinarySetWithOwnDescriptor for the data subset: a non-writable
// resolved property on the target is rejected; otherwise the write lands on the RECEIVER (the 4th
// argument, defaulting to the target) - a non-object receiver, an existing non-writable own
// property on it, or a new key on a non-extensible receiver each reject (false). Accessor (setter)
// descriptors are out of subset.
fn reflect_set(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.set called on non-object");
        return Value.undef;
    }
    if (args.len < 3) return Value.from_bool(false);
    const target = args[0].as(Object);
    assert(target.slots.len >= target.shape.prop_count);
    // ToPropertyKey(args[1]) via the shared sec.7.1.19 op (so Reflect.set(o,0,v) writes o["0"]);
    // a symbol key (no string atom here) rejects with false.
    const key = write_key(host, args[1]) orelse return Value.from_bool(false);
    // The target's resolved data descriptor: a non-writable property cannot be set.
    if (!resolved_writable(host.heap, target, key)) return Value.from_bool(false);
    // The receiver (4th arg, else the target itself) takes the write; it must be an object.
    const receiver = if (args.len > 3) args[3] else args[0];
    if (!receiver.is(.object)) return Value.from_bool(false);
    const recv = receiver.as(Object);
    if (recv.shape.find_slot_flags(key)) |esf| {
        // An existing own property on the receiver: a non-writable one rejects the write.
        if (esf.flags & value.attr_writable == 0) return Value.from_bool(false);
    } else if (!recv.extensible) {
        return Value.from_bool(false); // CreateDataProperty on a non-extensible receiver fails
    }
    const v = args[2];
    gc.dup(v); // recv's slot owns its own ref; set transfers it in
    recv.set(host.heap, key, v) catch {
        gc.drop(host.heap, v); // set failed before moving v in: release our ref
        return Value.from_bool(false);
    };
    return Value.from_bool(true);
}

// Reflect.has(target, key): the `in` operator - own property or anywhere on the prototype
// chain. A non-object target is a TypeError (now raised natively).
fn reflect_has(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.has called on non-object");
        return Value.undef;
    }
    if (args.len < 2) return Value.from_bool(false);
    const obj = args[0].as(Object);
    const key = read_key(host, args[1]) orelse return Value.from_bool(false);
    return Value.from_bool(abstract_ops.has_property(host.heap, obj, key)); // sec.7.3.12
}

// Reflect.deleteProperty(target, key): ordinary [[Delete]] over own string-named properties. A
// non-object target is a TypeError; an absent key, including an unsupported symbol key, succeeds.
fn reflect_delete_property(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.deleteProperty called on non-object");
        return Value.undef;
    }
    if (args.len < 2) return Value.from_bool(true);
    const key = read_key(host, args[1]) orelse {
        if (!host.pending_error.is(.undef)) return Value.undef;
        return Value.from_bool(true);
    };
    return Value.from_bool(value.delete_key(host.heap, args[0].as(Object), key) catch false);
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
// non-object target is a TypeError (now raised natively).
fn reflect_own_keys(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.ownKeys called on non-object");
        return Value.undef;
    }
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const n = obj.shape.prop_count;
    if (n == 0) return empty_array(host.heap);
    assert(n <= limits.property_count_max);
    const atoms = host.arena.alloc(u32, n) catch return Value.undef; // slot-order scratch
    const raw = value.own_atoms(obj, atoms);
    // String keys only: symbol keys and the NUL-prefixed engine-internal
    // sentinels are not valid string property names here.
    var count: u32 = 0;
    for (atoms[0..raw]) |a| {
        if (value.is_symbol_key(a)) continue;
        const nm = host.heap.atoms.name(a);
        if (nm.len != 0 and nm[0] == 0) continue;
        atoms[count] = a;
        count += 1;
    }
    if (count == 0) return empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, count) catch return Value.undef;
    var built: u32 = 0;
    for (atoms[0..count], 0..) |a, i| {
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
// intrinsic. A non-object target is a TypeError (now raised natively).
fn reflect_get_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.getPrototypeOf called on non-object");
        return Value.undef;
    }
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const intrinsic = host.heap.kind_proto[@intFromEnum(value.Kind.object)];
    const proto = if (intrinsic != null and obj == intrinsic.?)
        null
    else
        value.object_prototype(host.heap, obj);
    if (proto) |p| {
        gc.dup(Value.ref(p)); // the returned reference is owned by the caller
        return Value.ref(p);
    }
    return Value.nul;
}

// Reflect.setPrototypeOf(target, proto): re-root target's shape chain onto proto (an object
// or null); returns the boolean success. A non-object target, or a proto that is neither an
// object nor null, is a TypeError (now raised natively); an OOM is false.
fn reflect_set_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.setPrototypeOf called on non-object");
        return Value.undef;
    }
    const obj = args[0].as(Object);
    const proto_arg = common.arg_at(args, 1);
    const new_proto: ?*Object = if (proto_arg.is(.object))
        proto_arg.as(Object)
    else if (proto_arg.is(.nul))
        null
    else {
        host.throw_error(
            .type_error,
            "Reflect.setPrototypeOf: prototype must be an object or null",
        );
        return Value.undef;
    };
    // Object.prototype is an immutable-prototype exotic object (spec 9.4.7.1): its [[Prototype]] is
    // null and cannot change. SameValue(V, null) returns true; any other V returns false WITHOUT
    // re-rooting it (re-rooting forms an intrinsic-fall-through cycle that unbounds later prototype
    // walks). object_set_proto throws here; Reflect.setPrototypeOf returns the boolean.
    const intrinsic_obj_proto = host.heap.kind_proto[@intFromEnum(value.Kind.object)];
    if (intrinsic_obj_proto != null and obj == intrinsic_obj_proto.?) {
        return Value.from_bool(new_proto == null);
    }
    const cur = value.object_prototype(host.heap, obj);
    if (new_proto == cur) return Value.from_bool(true);
    if (!obj.extensible) return Value.from_bool(false);
    // OrdinarySetPrototypeOf: re-rooting onto a prototype whose chain already passes through obj
    // forms a cycle, which returns false (and must not be applied, or later proto walks loop).
    if (new_proto) |np| {
        if (value.proto_chain_contains(host.heap, np, obj)) return Value.from_bool(false);
    }
    value.set_proto(host.heap, obj, new_proto) catch return Value.from_bool(false);
    return Value.from_bool(true);
}

// Reflect.defineProperty returns false for descriptor rejection, but invalid descriptors throw.
fn reflect_define_property(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.defineProperty called on non-object");
        return Value.undef;
    }
    if (args.len < 3) return Value.from_bool(false);
    if (value.is_primitive(args[2])) {
        host.throw_error(.type_error, "Property description must be an object");
        return Value.undef;
    }
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    // ToPropertyKey(args[1]) via the shared sec.7.1.19 op; a symbol key (no string atom here)
    // rejects with false.
    const key = write_key(host, args[1]) orelse return Value.from_bool(false);
    const dd = common.to_property_descriptor(host, args[2]) catch return Value.from_bool(false);
    defer common.drop_descriptor(host.heap, dd);
    if (!common.validate_property_descriptor(host, dd)) return Value.undef;
    const ok = common.validate_and_apply_descriptor(host.heap, obj, key, dd) catch
        return Value.from_bool(false);
    return Value.from_bool(ok);
}

// A fresh data-property descriptor {value, writable, enumerable, configurable} for `v` with the
// three attribute bits read from `flags`, in the spec's FromPropertyDescriptor key order (so
// Object.getOwnPropertyNames(desc) reads value,writable,enumerable,configurable). Returns ref 1;
// errdefer unwinds on any allocation failure. Mirrors Object's object_descriptor_of so the two
// reflective surfaces report a key's attributes identically.
fn descriptor_of(host: *Host, v: Value, flags: u8) gc.Error!Value {
    return common.from_property_descriptor(host, v, flags);
}

// Reflect.getOwnPropertyDescriptor(target, key): for an own data property, a fresh descriptor
// {value, writable, enumerable, configurable} reporting the key's real attribute bits; undefined
// when the key is not an own property. A non-object target is a TypeError (raised natively). Only
// own (not inherited) keys, like the spec's [[GetOwnProperty]].
fn reflect_get_own_descriptor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) {
        host.throw_error(.type_error, "Reflect.getOwnPropertyDescriptor called on non-object");
        return Value.undef;
    }
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const key = read_key(host, common.arg_at(args, 1)) orelse return Value.undef;
    const sf = obj.shape.find_slot_flags(key) orelse return Value.undef;
    assert(sf.slot < obj.slots.len);
    return descriptor_of(host, obj.slots[sf.slot], sf.flags) catch Value.undef;
}

// Reflect.apply(target, thisArgument, argumentsList): invoke target's [[Call]] with the given
// `this` and the argumentsList spread as the arguments, returning the call result (owned). A
// non-callable target, or an argumentsList that is not an array (the subset's only array-like),
// is a TypeError (raised natively).
fn reflect_apply(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const target = common.arg_at(args, 0);
    if (!value.is_callable(target, &host.heap.atoms)) {
        host.throw_error(.type_error, "Reflect.apply target is not callable");
        return Value.undef;
    }
    const this_arg = common.arg_at(args, 1);
    const list = common.arg_at(args, 2);
    if (!list.is(.array)) {
        host.throw_error(.type_error, "Reflect.apply argumentsList is not array-like");
        return Value.undef;
    }
    const items = list.as(value.Array).items;
    if (items.len > limits.call_args_max) {
        host.throw_error(.range_error, "Reflect.apply argument count exceeds the limit");
        return Value.undef;
    }
    return host.call_with_this(target, this_arg, items) catch Value.undef;
}

fn is_constructor(host: *Host, v: Value) bool {
    return switch (v.kind()) {
        .closure => blk: {
            const proto = v.as(value.Closure).proto;
            break :blk !proto.is_async and !proto.is_generator;
        },
        .object => value.object_construct_handler(v.as(Object), &host.heap.atoms) != null,
        else => false,
    };
}

fn constructor_prototype(host: *Host, ctor: Value) gc.Error!?*Object {
    if (ctor.is(.closure)) return try value.closure_prototype(host.heap, ctor.as(value.Closure));
    if (ctor.is(.object)) {
        const proto = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
        if (proto.is(.object)) return proto.as(Object);
    }
    return host.heap.kind_proto[@intFromEnum(value.Kind.object)];
}

fn construct_closure(host: *Host, target: Value, new_target: Value, argv: []const Value) Value {
    const obj = value.construct_object(host.heap, target.as(value.Closure)) catch
        return Value.undef;
    const proto_or_null = constructor_prototype(host, new_target) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    if (proto_or_null) |proto| {
        value.set_proto(host.heap, obj, proto) catch {
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        };
    }
    const this_val = Value.ref(obj);
    const result = host.call_with_this_preserve_throw(target, this_val, argv) catch {
        gc.drop(host.heap, this_val);
        return Value.undef;
    };
    if (value.is_object_like(result.kind())) {
        gc.drop(host.heap, this_val);
        return result;
    }
    gc.drop(host.heap, result);
    return this_val;
}

// Reflect.construct(target, argumentsList[, newTarget]): construct a closure or host constructor.
// The subset accepts a real Array as argumentsList (its only array-like representation) and caps
// the spread at the VM call-argument bound. newTarget affects the instance prototype for closures;
// host constructors keep their own native allocation path.
fn reflect_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const target = common.arg_at(args, 0);
    if (!is_constructor(host, target)) {
        host.throw_error(.type_error, "Reflect.construct target is not a constructor");
        return Value.undef;
    }
    const list = common.arg_at(args, 1);
    if (!list.is(.array)) {
        host.throw_error(.type_error, "Reflect.construct argumentsList is not array-like");
        return Value.undef;
    }
    const new_target = if (args.len > 2) args[2] else target;
    if (!is_constructor(host, new_target)) {
        host.throw_error(.type_error, "Reflect.construct newTarget is not a constructor");
        return Value.undef;
    }
    const argv = list.as(value.Array).items;
    if (argv.len > limits.call_args_max) {
        host.throw_error(.range_error, "Reflect.construct argument count exceeds the limit");
        return Value.undef;
    }
    if (target.is(.object)) {
        const handler = value.object_construct_handler(target.as(Object), &host.heap.atoms).?;
        const result = handler(@ptrCast(host), Value.undef, argv);
        return result;
    }
    return construct_closure(host, target, new_target, argv);
}

// Reflect.isExtensible(target): the target's extensibility bit. A non-object target is a TypeError
// (raised natively); an array is always extensible in this model.
fn reflect_is_extensible(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const target = common.arg_at(args, 0);
    if (target.is(.array)) return Value.from_bool(true);
    if (!target.is(.object)) {
        host.throw_error(.type_error, "Reflect.isExtensible called on non-object");
        return Value.undef;
    }
    return Value.from_bool(target.as(Object).extensible);
}

// Reflect.preventExtensions(target): mark the target non-extensible (its set path then rejects a
// new key) and return true. A non-object target is a TypeError (raised natively).
fn reflect_prevent_extensions(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const target = common.arg_at(args, 0);
    if (!target.is(.object)) {
        host.throw_error(.type_error, "Reflect.preventExtensions called on non-object");
        return Value.undef;
    }
    target.as(Object).extensible = false;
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
    try o.set_named(heap, "deleteProperty", Value.from_native(&reflect_delete_property));
    try o.set_named(heap, "ownKeys", Value.from_native(&reflect_own_keys));
    try o.set_named(heap, "getPrototypeOf", Value.from_native(&reflect_get_proto));
    try o.set_named(heap, "setPrototypeOf", Value.from_native(&reflect_set_proto));
    try o.set_named(heap, "defineProperty", Value.from_native(&reflect_define_property));
    try o.set_named(
        heap,
        "getOwnPropertyDescriptor",
        Value.from_native(&reflect_get_own_descriptor),
    );
    try o.set_named(heap, "apply", Value.from_native(&reflect_apply));
    try o.set_named(heap, "construct", Value.from_native(&reflect_construct));
    try o.set_named(heap, "isExtensible", Value.from_native(&reflect_is_extensible));
    try o.set_named(heap, "preventExtensions", Value.from_native(&reflect_prevent_extensions));
    assert(o.shape.prop_count == 13);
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
        .{ "var o = {a: 1}; String(Reflect.deleteProperty(o, \"a\"))" ++
            " + \":\" + String(\"a\" in o)", "true:false" },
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
        .{ "String(Reflect.construct(Array, [3]).length)", "3" },
        .{ "String(Reflect.construct(Object, [{a: 1}]).a)", "1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Reflect.construct calls script constructors on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_]struct { src: []const u8, want: f64 }{
        .{ .src = "function F(a){this.x=a} Reflect.construct(F, [7]).x", .want = 7 },
        .{
            .src = "function F(){return 3} Reflect.construct(F, []).constructor===F ? 1 : 0",
            .want = 1,
        },
        .{ .src = "function F(){return {x:9}} Reflect.construct(F, []).x", .want = 9 },
        .{ .src = "function F(){return [4]} Reflect.construct(F, [])[0]", .want = 4 },
        .{
            .src = "var r=0; try{ Reflect.construct(function(){throw 5}, []) }" ++
                " catch(e){ r=e } r",
            .want = 5,
        },
    };
    for (cases) |c| try engine_mod.expect_fn_num(ta, c.src, c.want);
}

test "Reflect: a non-object target (or bad proto) is a catchable TypeError on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Every Reflect method requires an object target; a primitive target is a TypeError, as is a
    // setPrototypeOf proto that is neither object nor null. Each is caught and its `name` taken
    // (a string completion), so both backends agree and the heap returns to baseline.
    const cases = [_][2][]const u8{
        .{ "var r=''; try { Reflect.get(5, \"x\") } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { Reflect.set(5, \"x\", 9) } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { Reflect.has(5, \"x\") } catch(e){ r = e.name } r", "TypeError" },
        .{
            "var r=''; try { Reflect.deleteProperty(5, \"x\") } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{ "var r=''; try { Reflect.ownKeys(5) } catch(e){ r = e.name } r", "TypeError" },
        .{
            "var r=''; try { Reflect.getPrototypeOf(\"x\") } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Reflect.setPrototypeOf(5, null) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Reflect.defineProperty(5, \"k\", {value: 7}) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        // a proto argument that is neither an object nor null -> TypeError.
        .{
            "var r=''; try { Reflect.setPrototypeOf({}, 5) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Reflect.setPrototypeOf({}, undefined) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        // a genuine instance, not just a name match.
        .{
            "var r=false; try { Reflect.ownKeys(true) }" ++
                " catch(e){ r = e instanceof TypeError } String(r)",
            "true",
        },
        // a valid call still works (no throw shadows the success path).
        .{
            "var r=''; try { r = String(Reflect.has({a:1}, \"a\")) }" ++
                " catch(e){ r = e.name } r",
            "true",
        },
        .{ "String(Reflect.setPrototypeOf({}, null))", "true" }, // null proto is valid
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
