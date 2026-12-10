//! The sliver of JS coercion logic the `string` and `number` built-ins both reuse:
//! argument access, ToIntegerOrInfinity, and the ASCII whitespace set. Not a built-in
//! itself - just the shared helpers, single-sourced so the two files agree exactly.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const host_iface = @import("../host.zig");
const abstract_ops = @import("../abstract_ops.zig");
const limits = @import("../limits.zig");

const Value = value.Value;
const Host = host_iface.Host;

/// A property descriptor read from a defineProperty descriptor object. The DATA half: whether it
/// carries a `value`, `present` (which of writable/enumerable/configurable it specifies), and
/// `flags` (the truthiness of those specified bits). The ACCESSOR half records present `get`/`set`
/// values. `to_property_descriptor` returns owned field values the caller drops.
/// The present/flags split lets a redefine preserve an unspecified attribute instead of clearing
/// it. A descriptor with any get/set is an ACCESSOR descriptor, mutually exclusive per spec with
/// value/writable; the caller enforces that exclusion and get/set callability.
pub const DataDescriptor = struct {
    has_value: bool,
    value: Value,
    present: u8,
    flags: u8,
    has_get: bool = false,
    get: Value = Value.undef,
    has_set: bool = false,
    set: Value = Value.undef,
};

const DescriptorKind = enum { generic, data, accessor };

const descriptor_names = [_][]const u8{
    "enumerable",
    "configurable",
    "value",
    "writable",
    "get",
    "set",
};

/// Whether `d` is an ACCESSOR descriptor: it specifies a `get` or a `set`. Such a descriptor
/// stores an Accessor cell (attr_accessor) rather than a data value.
pub fn descriptor_is_accessor(d: DataDescriptor) bool {
    return d.has_get or d.has_set;
}

fn descriptor_kind(d: DataDescriptor) DescriptorKind {
    if (d.has_get or d.has_set) return .accessor;
    if (d.has_value or d.present & value.attr_writable != 0) return .data;
    return .generic;
}

fn descriptor_has_fields(d: DataDescriptor) bool {
    if (d.has_value) return true;
    if (d.has_get) return true;
    if (d.has_set) return true;
    return d.present != 0;
}

pub fn drop_descriptor(heap: *gc.Heap, d: DataDescriptor) void {
    if (d.has_value) gc.drop(heap, d.value);
    if (d.has_get) gc.drop(heap, d.get);
    if (d.has_set) gc.drop(heap, d.set);
}

fn descriptor_proto_field(proto: ?*value.Object, atom: u32) ?value.ProtoHit {
    var holder = proto orelse return null;
    var depth: u32 = 0;
    while (true) {
        if (depth >= limits.proto_chain_max) return null;
        depth += 1;
        if (holder.shape.find_slot_flags(atom)) |sf|
            return .{ .holder = holder, .slot = sf.slot, .flags = sf.flags };
        holder = holder.shape.proto orelse return null;
    }
}

fn descriptor_field(host: *Host, desc: Value, name: []const u8) !?Value {
    assert(name.len > 0);
    assert(name.len <= "configurable".len);
    const atom = host.heap.atoms.lookup(name) orelse return null;
    if (desc.is(.object)) {
        const obj = desc.as(value.Object);
        if (obj.shape.find_slot_flags(atom)) |sf| {
            return try host.get_known_object_property(
                .{ .holder = obj, .slot = sf.slot, .flags = sf.flags },
                desc,
            );
        }
        if (value.object_proto_lookup(host.heap, obj, atom)) |hit| {
            return try host.get_known_object_property(hit, desc);
        }
        return null;
    }
    if (desc.is(.array)) {
        const arr = desc.as(value.Array);
        if (arr.props) |props| if (props.shape.find_slot_flags(atom)) |sf| {
            return try host.get_known_object_property(
                .{ .holder = props, .slot = sf.slot, .flags = sf.flags },
                desc,
            );
        };
        const proto = host.heap.kind_proto[@intFromEnum(value.Kind.array)];
        if (descriptor_proto_field(proto, atom)) |hit| {
            return try host.get_known_object_property(hit, desc);
        }
        return null;
    }
    if (desc.is(.closure)) {
        const clo = desc.as(value.Closure);
        if (clo.props) |props| if (props.shape.find_slot_flags(atom)) |sf| {
            return try host.get_known_object_property(
                .{ .holder = props, .slot = sf.slot, .flags = sf.flags },
                desc,
            );
        };
        const proto = host.heap.kind_proto[@intFromEnum(value.Kind.closure)];
        if (descriptor_proto_field(proto, atom)) |hit| {
            return try host.get_known_object_property(hit, desc);
        }
        return null;
    }
    if (desc.is(.native)) {
        const proto = host.heap.kind_proto[@intFromEnum(value.Kind.native)];
        if (descriptor_proto_field(proto, atom)) |hit| {
            return try host.get_known_object_property(hit, desc);
        }
        return null;
    }
    if (value.is_primitive(desc)) return null;
    const boxed = try host.get_property(desc, atom);
    if (!boxed.is(.undef)) return boxed;
    gc.drop(host.heap, boxed);
    return null;
}

fn read_descriptor_attr(
    host: *Host,
    desc: Value,
    name: []const u8,
    bit: u8,
) !DataDescriptor {
    assert(bit != 0);
    assert(bit & value.attr_default != 0);
    var d = DataDescriptor{ .has_value = false, .value = Value.undef, .present = bit, .flags = 0 };
    const field = try descriptor_field(host, desc, name) orelse {
        d.present = 0;
        return d;
    };
    defer gc.drop(host.heap, field);
    if (field.is_truthy()) d.flags = bit;
    return d;
}

pub fn to_property_descriptor(host: *Host, desc: Value) !DataDescriptor {
    assert(descriptor_names.len == 6);
    assert(value.attr_default == 7);
    var d = DataDescriptor{ .has_value = false, .value = Value.undef, .present = 0, .flags = 0 };
    errdefer drop_descriptor(host.heap, d);
    const enumerable =
        try read_descriptor_attr(host, desc, descriptor_names[0], value.attr_enumerable);
    d.present |= enumerable.present;
    d.flags |= enumerable.flags;
    const configurable =
        try read_descriptor_attr(host, desc, descriptor_names[1], value.attr_configurable);
    d.present |= configurable.present;
    d.flags |= configurable.flags;
    if (try descriptor_field(host, desc, descriptor_names[2])) |v| {
        d.has_value = true;
        d.value = v;
    }
    const writable = try read_descriptor_attr(host, desc, descriptor_names[3], value.attr_writable);
    d.present |= writable.present;
    d.flags |= writable.flags;
    if (try descriptor_field(host, desc, descriptor_names[4])) |g| {
        d.has_get = true;
        d.get = g;
    }
    if (try descriptor_field(host, desc, descriptor_names[5])) |s| {
        d.has_set = true;
        d.set = s;
    }
    return d;
}

fn attr_bool(flags: u8, bit: u8) Value {
    assert(bit != 0);
    assert(bit & ~(@as(u8, value.attr_default | value.attr_accessor)) == 0);
    return Value.from_bool(flags & bit != 0);
}

pub fn from_property_descriptor(host: *Host, v: Value, flags: u8) gc.Error!Value {
    assert(flags & value.attr_accessor == 0 or flags & value.attr_writable == 0);
    assert(flags & ~(@as(u8, value.attr_default | value.attr_accessor)) == 0);
    const desc = try value.new_object(host.heap);
    errdefer gc.drop(host.heap, Value.ref(desc));
    if (flags & value.attr_accessor != 0) {
        const acc = v.as(value.Accessor);
        gc.dup(acc.get);
        desc.set_named(host.heap, "get", acc.get) catch |e| {
            gc.drop(host.heap, acc.get);
            return e;
        };
        gc.dup(acc.set);
        desc.set_named(host.heap, "set", acc.set) catch |e| {
            gc.drop(host.heap, acc.set);
            return e;
        };
        try desc.set_named(host.heap, "enumerable", attr_bool(flags, value.attr_enumerable));
        try desc.set_named(host.heap, "configurable", attr_bool(flags, value.attr_configurable));
        return Value.ref(desc);
    }
    gc.dup(v);
    desc.set_named(host.heap, "value", v) catch |e| {
        gc.drop(host.heap, v);
        return e;
    };
    try desc.set_named(host.heap, "writable", attr_bool(flags, value.attr_writable));
    try desc.set_named(host.heap, "enumerable", attr_bool(flags, value.attr_enumerable));
    try desc.set_named(host.heap, "configurable", attr_bool(flags, value.attr_configurable));
    return Value.ref(desc);
}

pub fn validate_property_descriptor(host: *Host, d: DataDescriptor) bool {
    assert(d.present & ~value.attr_default == 0);
    assert(value.attr_accessor & value.attr_default == 0);
    if (!descriptor_is_accessor(d)) return true;
    if (d.has_value or d.present & value.attr_writable != 0) {
        host.throw_error(
            .type_error,
            "Cannot both specify accessors and a value or writable attribute",
        );
        return false;
    }
    if (d.has_get and !d.get.is(.undef) and !value.is_callable(d.get, &host.heap.atoms)) {
        host.throw_error(.type_error, "Getter must be a function");
        return false;
    }
    if (d.has_set and !d.set.is(.undef) and !value.is_callable(d.set, &host.heap.atoms)) {
        host.throw_error(.type_error, "Setter must be a function");
        return false;
    }
    return true;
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
    return switch (descriptor_kind(dd)) {
        .generic => apply_generic(heap, obj, key, dd, existing),
        .data => apply_data(heap, obj, key, dd, existing),
        .accessor => apply_accessor(heap, obj, key, dd, existing),
    };
}

fn descriptor_flags(base: u8, dd: DataDescriptor) u8 {
    assert(base & ~(@as(u8, value.attr_default | value.attr_accessor)) == 0);
    assert(dd.present & ~value.attr_default == 0);
    return (base & ~dd.present) | dd.flags;
}

fn apply_generic(
    heap: *gc.Heap,
    obj: *value.Object,
    key: u32,
    dd: DataDescriptor,
    existing: ?value.SlotFlags,
) gc.Error!bool {
    assert(obj.slots.len >= obj.shape.prop_count);
    assert(dd.present & ~value.attr_default == 0);
    if (existing) |sf| {
        assert(sf.slot < obj.slots.len);
        const flags = descriptor_flags(sf.flags, dd);
        const v = obj.slots[sf.slot];
        gc.dup(v);
        value.define(heap, obj, key, v, flags) catch |e| {
            gc.drop(heap, v);
            return e;
        };
        return true;
    }
    gc.dup(Value.undef);
    value.define(heap, obj, key, Value.undef, dd.flags & value.attr_default) catch |e| {
        gc.drop(heap, Value.undef);
        return e;
    };
    return true;
}

fn apply_data(
    heap: *gc.Heap,
    obj: *value.Object,
    key: u32,
    dd: DataDescriptor,
    existing: ?value.SlotFlags,
) gc.Error!bool {
    assert(obj.slots.len >= obj.shape.prop_count);
    assert(dd.present & ~value.attr_default == 0);
    const base_raw: u8 = if (existing) |sf| sf.flags else 0;
    const was_accessor = base_raw & value.attr_accessor != 0;
    const base = if (was_accessor) base_raw & ~value.attr_accessor else base_raw;
    const flags = descriptor_flags(base, dd);
    const v = if (dd.has_value)
        dd.value
    else if (existing) |sf|
        (if (was_accessor) Value.undef else obj.slots[sf.slot])
    else
        Value.undef;
    gc.dup(v); // obj's slot owns its own ref; define transfers it in
    value.define(heap, obj, key, v, flags) catch |e| {
        gc.drop(heap, v); // define failed before moving v in: release our ref
        return e;
    };
    return true;
}

/// Apply an ACCESSOR descriptor to `obj`'s `key`: store a fresh Accessor cell (attr_accessor)
/// holding the getter/setter, with enumerable/configurable from the descriptor (an unspecified one
/// defaults false on a new key, else preserves the existing). Redefining an accessor MERGES: an
/// unspecified get/set keeps the old accessor's; converting a data key drops its value. The
/// Accessor cell owns its own dup'd get/set refs; define drops the old slot value (the old
/// accessor cell or data value).
fn apply_accessor(
    heap: *gc.Heap,
    obj: *value.Object,
    key: u32,
    dd: DataDescriptor,
    existing: ?value.SlotFlags,
) gc.Error!bool {
    assert(obj.slots.len >= obj.shape.prop_count);
    assert(dd.has_get or dd.has_set);
    const base: u8 = if (existing) |sf| sf.flags else 0;
    // An accessor carries no writable bit; only enumerable/configurable ride its flags.
    const ec_mask = value.attr_enumerable | value.attr_configurable;
    const ec = ((base & ~dd.present) | dd.flags) & ec_mask;
    const flags = value.attr_accessor | ec;
    var get = Value.undef;
    var set = Value.undef;
    if (existing) |sf| {
        if (sf.flags & value.attr_accessor != 0) {
            const old = obj.slots[sf.slot].as(value.Accessor);
            get = old.get; // borrowed from the old cell; dup'd into the new one below
            set = old.set;
        }
    }
    if (dd.has_get) get = dd.get;
    if (dd.has_set) set = dd.set;
    gc.dup(get); // the new Accessor cell owns its own ref on each child
    gc.dup(set);
    const acc = value.new_accessor(heap, get, set) catch |e| {
        gc.drop(heap, get);
        gc.drop(heap, set);
        return e;
    };
    value.define(heap, obj, key, Value.ref(acc), flags) catch |e| {
        gc.drop(heap, Value.ref(acc)); // define failed before moving it in: release our ref
        return e;
    };
    return true;
}

pub fn validate_and_apply_descriptor(
    heap: *gc.Heap,
    obj: *value.Object,
    key: u32,
    dd: DataDescriptor,
) gc.Error!bool {
    assert(obj.slots.len >= obj.shape.prop_count);
    assert(dd.present & ~value.attr_default == 0);
    const current = obj.shape.find_slot_flags(key) orelse
        return apply_descriptor(heap, obj, key, dd);
    if (!descriptor_has_fields(dd)) return true;
    if (current.flags & value.attr_configurable == 0) {
        if (dd.present & value.attr_configurable != 0 and
            dd.flags & value.attr_configurable != 0) return false;
        if (dd.present & value.attr_enumerable != 0 and
            (dd.flags & value.attr_enumerable) != (current.flags & value.attr_enumerable))
            return false;
        const current_accessor = current.flags & value.attr_accessor != 0;
        switch (descriptor_kind(dd)) {
            .generic => {},
            .data => if (current_accessor) return false,
            .accessor => if (!current_accessor) return false,
        }
        if (current_accessor) {
            assert(current.slot < obj.slots.len);
            const acc = obj.slots[current.slot].as(value.Accessor);
            if (dd.has_get and !abstract_ops.same_value(dd.get, acc.get)) return false;
            if (dd.has_set and !abstract_ops.same_value(dd.set, acc.set)) return false;
        } else if (current.flags & value.attr_writable == 0) {
            assert(current.slot < obj.slots.len);
            if (dd.present & value.attr_writable != 0 and
                dd.flags & value.attr_writable != 0) return false;
            if (dd.has_value and !abstract_ops.same_value(dd.value, obj.slots[current.slot])) {
                return false;
            }
        }
    }
    return apply_descriptor(heap, obj, key, dd);
}

// JS WhiteSpace + LineTerminator, the ASCII subset (the engine is byte-oriented, so the
// non-ASCII space code points are out of subset). Shared by trim/parseInt/parseFloat.
pub const js_ws = " \t\n\r" ++ [_]u8{ 0x0b, 0x0c };

/// A string a native is about to build would be `len` bytes: past the engine's string bound it
/// is the script's RangeError ("Invalid string length"), staged here before anything is
/// allocated (true). Builders check as they grow, so a runaway result stops within one piece.
pub fn string_too_long(host: *Host, len: usize) bool {
    if (len <= host.heap.string_bytes_max) return false;
    if (!host.pending_set) host.throw_error(.range_error, "Invalid string length");
    return true;
}

/// Append `piece` to a native's growing text unless that takes it past the string bound, which
/// is the staged RangeError (error.StringTooLong) before anything is allocated: one expansion
/// that repeats a large piece ("$1" many times over a long capture) stops at the bound instead
/// of growing a buffer far past it.
pub fn append_capped(host: *Host, buf: *std.ArrayList(u8), piece: []const u8) error{ OutOfMemory, StringTooLong }!void {
    if (string_too_long(host, buf.items.len + piece.len)) return error.StringTooLong;
    try buf.appendSlice(host.heap.gpa, piece);
}

/// A native's finished text (a heap.gpa ArrayList) as a fresh String that adopts its buffer;
/// the list is left empty. Undefined past the string bound (new_string_adopt refuses it, and the
/// VM turns that into the RangeError after the native returns) or on OOM.
pub fn finish_text(host: *Host, buf: *std.ArrayList(u8)) Value {
    const owned = buf.toOwnedSlice(host.heap.gpa) catch return Value.undef;
    const s = value.new_string_adopt(host.heap, owned) catch return Value.undef;
    return Value.ref(s);
}

pub fn arg_at(args: []const Value, i: usize) Value {
    return if (i < args.len) args[i] else Value.undef;
}

/// The [Symbol.iterator] of every intrinsic iterator: return the receiver
/// itself (a fresh owned ref), so an iterator is its own iterable.
pub fn iter_identity(ctx: *anyopaque, this: Value, _: []const Value) Value {
    _ = ctx;
    if (!this.is(.object)) return Value.undef;
    gc.dup(this);
    return this;
}

/// An IteratorResult object {value, done} - the shape every iterator's next()
/// yields. Takes ownership of `v` (dropped on every failure path).
pub fn iter_result(heap: *gc.Heap, v: Value, done: bool) Value {
    const o = value.new_object(heap) catch {
        gc.drop(heap, v);
        return Value.undef;
    };
    o.set_named(heap, "value", v) catch {
        gc.drop(heap, v); // set keeps the caller's ref on its error path
        gc.drop(heap, Value.ref(o));
        return Value.undef;
    };
    o.set_named(heap, "done", Value.from_bool(done)) catch {
        gc.drop(heap, Value.ref(o)); // v already transferred into o
        return Value.undef;
    };
    return Value.ref(o);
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
