//! The sliver of JS coercion logic the `string` and `number` built-ins both reuse:
//! argument access, ToIntegerOrInfinity, and the ASCII whitespace set. Not a built-in
//! itself - just the shared helpers, single-sourced so the two files agree exactly.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");

const Value = value.Value;

/// A data property descriptor read from a defineProperty descriptor object: whether it carries a
/// `value` (and that value, borrowed - the caller dups before storing), `present` (which attribute
/// bits the descriptor actually specifies), and `flags` (the truthiness of those specified bits).
/// The present/flags split lets a redefine PRESERVE an unspecified attribute instead of clearing
/// it. Accessor (get/set) descriptors are out of subset, so only the data half is read.
pub const DataDescriptor = struct { has_value: bool, value: Value, present: u8, flags: u8 };

// `obj`'s `name` property by the ordinary [[Get]] (own slot, else the prototype chain), or null
// when no object on the chain carries it. Looked up (never interned), so a descriptor missing a
// key never grows the atom table. An accessor-defined key reads as its data slot (undefined here,
// since accessors are not modelled), so a getter-supplied attribute cannot be invoked.
fn descriptor_get(heap: *gc.Heap, obj: *const value.Object, name: []const u8) ?Value {
    const a = heap.atoms.lookup(name) orelse return null;
    if (obj.shape.find_slot(a)) |slot| return obj.slots[slot];
    if (value.object_proto_lookup(heap, obj, a)) |hit| return hit.holder.slots[hit.slot];
    return null;
}

// Record attribute `bit` from `name`: present when the key resolves ([[Get]] own or inherited),
// its flag set when that value is truthy.
fn read_attr(
    heap: *gc.Heap,
    obj: *const value.Object,
    name: []const u8,
    bit: u8,
    d: *DataDescriptor,
) void {
    if (descriptor_get(heap, obj, name)) |v| {
        d.present |= bit;
        if (v.is_truthy()) d.flags |= bit;
    }
}

/// Read a defineProperty data descriptor: its `value` (own or inherited, if present) and the
/// writable/enumerable/configurable bits, each resolved by [[Get]] (own slot or prototype chain).
/// A non-object descriptor specifies nothing.
pub fn read_data_descriptor(heap: *gc.Heap, desc: Value) DataDescriptor {
    var d = DataDescriptor{ .has_value = false, .value = Value.undef, .present = 0, .flags = 0 };
    if (!desc.is(.object)) return d;
    const o = desc.as(value.Object);
    if (descriptor_get(heap, o, "value")) |v| {
        d.has_value = true;
        d.value = v;
    }
    read_attr(heap, o, "writable", value.attr_writable, &d);
    read_attr(heap, o, "enumerable", value.attr_enumerable, &d);
    read_attr(heap, o, "configurable", value.attr_configurable, &d);
    return d;
}

/// Apply descriptor `dd` to `obj`'s `key` as a data property, returning whether it was applied.
/// A new key takes the specified attributes (an unspecified one is false) and the specified value
/// (else undefined); adding a new key to a non-extensible object is rejected (returns false). A
/// redefine keeps each UNSPECIFIED attribute and value as they were, overriding only what the
/// descriptor states - the spec's ValidateAndApplyPropertyDescriptor for data properties (sloppy:
/// the non-configurable/non-writable redefinition rejections this subset cannot throw are not
/// enforced here).
pub fn apply_descriptor(
    heap: *gc.Heap,
    obj: *value.Object,
    key: u32,
    dd: DataDescriptor,
) gc.Error!bool {
    const existing = obj.shape.find_slot_flags(key);
    if (existing == null and !obj.extensible) return false; // no new key on a non-extensible object
    const base: u8 = if (existing) |sf| sf.flags else 0;
    const flags = (base & ~dd.present) | dd.flags;
    const v = if (dd.has_value)
        dd.value
    else if (existing) |sf|
        obj.slots[sf.slot]
    else
        Value.undef;
    gc.dup(v); // obj's slot owns its own ref; define transfers it in
    value.define(heap, obj, key, v, flags) catch |e| {
        gc.drop(heap, v); // define failed before moving v in: release our ref
        return e;
    };
    return true;
}

// JS WhiteSpace + LineTerminator, the ASCII subset (the engine is byte-oriented, so the
// non-ASCII space code points are out of subset). Shared by trim/parseInt/parseFloat.
pub const js_ws = " \t\n\r" ++ [_]u8{ 0x0b, 0x0c };

pub fn arg_at(args: []const Value, i: usize) Value {
    return if (i < args.len) args[i] else Value.undef;
}

// ToIntegerOrInfinity: ToNumber, then truncate toward zero with NaN mapped to 0. The
// index coercion every String.prototype method shares; the infinities pass through.
pub fn str_to_integer(v: Value) f64 {
    const n = value.to_number(v);
    if (std.math.isNan(n)) return 0;
    const out = @trunc(n);
    assert(!std.math.isNan(out));
    return out;
}
