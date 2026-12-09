//! The intrinsic `Object.prototype` (hasOwnProperty/toString) and the `Object` constructor
//! global (the static reflection methods). The constructor's `.prototype` IS the intrinsic
//! prototype, with a `prototype.constructor === Object` back-link (a reference cycle the
//! cycle collector reclaims at teardown). Both opt-in.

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

// ---- intrinsic Object.prototype (opt-in, like console/Math) ----
// Each method borrows `this` (the VM owns and drops the receiver). A method that keeps
// or returns a reference dups/transfers it; a fresh result is a new owned reference.

// ToObject for the READ paths of the reflection methods: the property-bearing Object behind a
// value. A plain object is itself; a function (closure) exposes its lazily-built own-property
// object when one exists (null before its first own write); any other kind - a primitive box, an
// array's index storage - has no readable named-property Object here.
fn reflect_object(v: Value) ?*Object {
    return switch (v.kind()) {
        .object => v.as(Object),
        .closure, .promise, .coroutine => value.side_props_peek(v),
        else => null,
    };
}

// reflect_object for a reflection static: a function's own-property object is made first (it
// carries the function's own length and name keys), so a function with none yet still reports
// them.
fn reflect_object_v(host: *Host, v: Value) ?*Object {
    if (v.is(.closure)) return value.closure_props(host.heap, v.as(value.Closure)) catch null;
    return reflect_object(v);
}

fn array_has_own_key(host: *Host, arr: *const value.Array, key: CoercedKey) bool {
    switch (key) {
        .name => |name| {
            if (std.mem.eql(u8, name, "length")) return true;
            if (canonical_index(name)) |idx| return idx < arr.items.len;
            const atom = host.heap.atoms.lookup(name) orelse return false;
            const props = arr.props orelse return false;
            return props.shape.find_slot(atom) != null;
        },
        .id => |id| {
            assert(value.is_symbol_key(id));
            const props = arr.props orelse return false;
            return props.shape.find_slot(id) != null;
        },
    }
}

/// A coerced property key: a symbol resolves straight to its (tagged) key id, so
/// no symbol pointer outlives its owning Value; everything else is its string
/// form (which array paths also classify as an index).
const CoercedKey = union(enum) { name: []const u8, id: u32 };

/// ToPropertyKey. `mint` on define paths (a fresh symbol key is created);
/// lookup-only paths pass false and read null for a never-keyed symbol - the
/// property of nothing, so the caller returns its miss default.
fn to_property_key(host: *Host, key: Value, mint: bool) !?CoercedKey {
    if (key.is(.symbol)) return try symbol_coerced_key(host, key.as(value.Symbol), mint);
    if (value.is_primitive(key)) return .{ .name = try value.to_string(host.arena, key) };
    const prop = abstract_ops.to_property_key(host, key) catch |e| {
        if (e == error.TypeError and !host.pending_set)
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return e;
    };
    defer gc.drop(host.heap, prop);
    if (prop.is(.symbol)) return try symbol_coerced_key(host, prop.as(value.Symbol), mint);
    const s = try value.to_string(host.arena, prop);
    return .{ .name = try host.arena.dupe(u8, s) };
}

fn symbol_coerced_key(host: *Host, sym: *value.Symbol, mint: bool) !?CoercedKey {
    if (mint) {
        const id = try host.heap.symbol_keys.intern(host.heap.gpa, sym);
        assert(value.is_symbol_key(id));
        return .{ .id = id };
    }
    const id = host.heap.symbol_keys.lookup(sym) orelse return null;
    assert(value.is_symbol_key(id));
    return .{ .id = id };
}

/// Resolve a coerced key to its shape key id: a symbol key already is one; a
/// name goes through the atom table, minting only on define paths.
fn coerced_key_id(host: *Host, key: CoercedKey, mint: bool) !?u32 {
    switch (key) {
        .id => |id| return id,
        .name => |name| {
            if (mint) return try host.heap.atoms.intern_data(host.heap.gpa, name);
            return host.heap.atoms.lookup(name);
        },
    }
}

fn object_has_own(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // ToObject(this): a null/undefined receiver is the spec TypeError (reachable via
    // hasOwnProperty.call(undefined, ...)); a primitive boxes to a wrapper with no own key here.
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(
            .type_error,
            "Object.prototype.hasOwnProperty called on null or undefined",
        );
        return Value.undef;
    }
    // ToPropertyKey: coerce a non-string key to its string form. lookup (not intern): a
    // never-seen key is a property of no object, and an adversarial computed key must not grow
    // the atom table.
    const ck = (to_property_key(host, common.arg_at(args, 0), false) catch
        return Value.from_bool(false)) orelse return Value.from_bool(false);
    if (this.is(.native)) return Value.from_bool(native_virtual_key(host, this.as_native(), ck));
    if (this.is(.array)) {
        return Value.from_bool(array_has_own_key(host, this.as(value.Array), ck));
    }
    const obj = reflect_object_v(host, this) orelse return Value.from_bool(false);
    const key = (coerced_key_id(host, ck, false) catch
        return Value.from_bool(false)) orelse return Value.from_bool(false);
    return Value.from_bool(abstract_ops.has_own_property(obj, key)); // sec.7.3.13
}

fn native_virtual_key(host: *Host, fn_ptr: value.NativeFn, key: CoercedKey) bool {
    const prop = switch (key) {
        .id => return false,
        .name => |name| gc.Heap.native_prop_from_name(name) orelse return false,
    };
    return host.heap.native_prop_present(fn_ptr, prop);
}

// The `[object Tag]` body of Object.prototype.toString for `this`. The builtin tag is read
// from the value's kind: undefined/null have dedicated tags, an array is "Array", a callable
// (closure/native, or a callable host object carrying a reserved call handler) is "Function",
// and a boxed primitive reports its wrapper tag ("Number"/"Boolean"/"String"). A
// Symbol.toStringTag override is NOT honored - property keys are string atoms, so an object
// cannot carry the well-known symbol key, and the default tag stands.
fn object_tag(host: *Host, this: Value) []const u8 {
    return switch (this.kind()) {
        .undef => "[object Undefined]",
        .nul => "[object Null]",
        .array => "[object Array]",
        .number => "[object Number]",
        .boolean => "[object Boolean]",
        .string => "[object String]",
        .closure, .native => "[object Function]",
        .object => object_brand_tag(host, this.as(Object)),
        else => "[object Object]", // symbol/promise/... box to a plain object tag here
    };
}

// Whether `o` carries a reserved internal slot named `key` (a NUL-prefixed brand a built-in stores
// on its instances). Looked up, never interned: if the brand was never minted no instance has it.
fn has_internal_slot(host: *Host, o: *const Object, key: []const u8) bool {
    const a = host.heap.atoms.lookup(key) orelse return false;
    return o.shape.find_slot(a) != null;
}

// The builtinTag of a plain-object receiver for Object.prototype.toString, per the spec's [[Class]]
// detection by internal slot: a callable host object is Function; a boxed primitive, Date,
// RegExp, or Arguments reports its brand via the reserved data slot the built-in stores.
// [[ErrorData]] carries no detectable slot here, so Error falls through to the default Object tag.
fn object_brand_tag(host: *Host, o: *const Object) []const u8 {
    if (value.object_call_handler(o, &host.heap.atoms) != null) return "[object Function]";
    if (has_internal_slot(host, o, "\x00boolean_data")) return "[object Boolean]";
    if (has_internal_slot(host, o, "\x00number_data")) return "[object Number]";
    if (has_internal_slot(host, o, "\x00string_data")) return "[object String]";
    if (has_internal_slot(host, o, "\x00date")) return "[object Date]";
    if (has_internal_slot(host, o, "\x00regexp")) return "[object RegExp]";
    if (has_internal_slot(host, o, value.arguments_data_key)) return "[object Arguments]";
    return "[object Object]";
}

fn object_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const s = value.new_string(host.heap, object_tag(host, this)) catch return Value.undef;
    return Value.ref(s);
}

/// Object.prototype.toLocaleString(): the spec default invokes this.toString(); with no
/// locale machinery this yields the same builtin tag as toString for the receiver.
fn object_to_locale_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // The spec body is `this.toString()`: a null/undefined receiver reads `toString` off
    // undefined - a TypeError (reachable via toLocaleString.call(undefined)).
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(
            .type_error,
            "Object.prototype.toLocaleString called on null or undefined",
        );
        return Value.undef;
    }
    const s = value.new_string(host.heap, object_tag(host, this)) catch return Value.undef;
    return Value.ref(s);
}

/// Object.prototype.valueOf(): ToObject(this). An object/array receiver passes through (a new
/// owned ref); a primitive would box to its wrapper, which this subset cannot build, so a fresh
/// empty object stands in.
fn object_value_of(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // ToObject(this): null/undefined throw (reachable via valueOf.call(undefined)).
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Object.prototype.valueOf called on null or undefined");
        return Value.undef;
    }
    if (this.is(.object) or this.is(.array)) {
        gc.dup(this); // the returned reference is owned by the caller
        return this;
    }
    const obj = value.new_object(host.heap) catch return Value.undef;
    return Value.ref(obj);
}

/// Object.prototype.isPrototypeOf(v): is `this` anywhere on v's prototype chain? Uses the shared
/// kind-aware chain walker, so arrays/functions/promises start at their intrinsic prototypes just
/// like property lookup and `instanceof`. A primitive `v` is false (no boxing here).
fn object_is_prototype_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // Spec order: a non-object argument V short-circuits to false BEFORE ToObject(this), so
    // isPrototypeOf.call(null, primitive) is false (not a throw); only an object V reaches the
    // ToObject(this) step, where a null/undefined receiver is the TypeError.
    const v = common.arg_at(args, 0);
    if (value.is_primitive(v)) return Value.from_bool(false);
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Object.prototype.isPrototypeOf called on null or undefined");
        return Value.undef;
    }
    if (!this.is(.object)) return Value.from_bool(false);
    return Value.from_bool(value.instance_of(host.heap, v, this.as(Object)));
}

/// Object.prototype.propertyIsEnumerable(key): is `key` an OWN enumerable property of `this`?
/// Reads the key's real enumerable bit (a non-enumerable own key, or an absent key, is false).
/// The key is coerced to a string then looked up (not interned), so an adversarial computed key
/// never grows the atom table. A non-object receiver is false.
fn object_property_is_enumerable(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // ToObject(this): null/undefined throw (reachable via .call(undefined, key)).
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(
            .type_error,
            "Object.prototype.propertyIsEnumerable called on null or undefined",
        );
        return Value.undef;
    }
    if (this.is(.native)) {
        const ck = (to_property_key(host, common.arg_at(args, 0), false) catch
            return Value.from_bool(false)) orelse return Value.from_bool(false);
        const name = switch (ck) {
            .id => return Value.from_bool(false),
            .name => |n| n,
        };
        const prop = gc.Heap.native_prop_from_name(name) orelse return Value.from_bool(false);
        const own = host.heap.native_override(this.as_native(), prop) orelse
            return Value.from_bool(false);
        return Value.from_bool(own.flags & value.attr_enumerable != 0);
    }
    const obj = reflect_object_v(host, this) orelse return Value.from_bool(false);
    const ck = (to_property_key(host, common.arg_at(args, 0), false) catch
        return Value.from_bool(false)) orelse return Value.from_bool(false);
    const key = (coerced_key_id(host, ck, false) catch
        return Value.from_bool(false)) orelse return Value.from_bool(false);
    const sf = obj.shape.find_slot_flags(key) orelse return Value.from_bool(false);
    return Value.from_bool(sf.flags & value.attr_enumerable != 0);
}

fn annex_define_accessor(
    host: *Host,
    this: Value,
    key_v: Value,
    func: Value,
    is_getter: bool,
) Value {
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Object.prototype accessor helper called on null");
        return Value.undef;
    }
    if (!value.is_callable(func, &host.heap.atoms)) {
        host.throw_error(.type_error, "accessor must be callable");
        return Value.undef;
    }
    const obj = if (this.is(.closure))
        value.closure_props(host.heap, this.as(value.Closure)) catch return Value.undef
    else
        reflect_object_v(host, this) orelse return Value.undef;
    const ck = (to_property_key(host, key_v, true) catch return Value.undef) orelse
        return Value.undef;
    const key = ((coerced_key_id(host, ck, true) catch return Value.undef) orelse
        return Value.undef);
    gc.dup(func);
    var dd = common.DataDescriptor{
        .has_value = false,
        .value = Value.undef,
        .present = value.attr_enumerable | value.attr_configurable,
        .flags = value.attr_enumerable | value.attr_configurable,
    };
    if (is_getter) {
        dd.has_get = true;
        dd.get = func;
    } else {
        dd.has_set = true;
        dd.set = func;
    }
    defer common.drop_descriptor(host.heap, dd);
    const ok = common.validate_and_apply_descriptor(host.heap, obj, key, dd) catch
        return Value.undef;
    if (!ok) {
        host.throw_error(.type_error, "Cannot define accessor");
        return Value.undef;
    }
    return Value.undef;
}

fn object_define_getter(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return annex_define_accessor(
        host,
        this,
        common.arg_at(args, 0),
        common.arg_at(args, 1),
        true,
    );
}

fn object_define_setter(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return annex_define_accessor(
        host,
        this,
        common.arg_at(args, 0),
        common.arg_at(args, 1),
        false,
    );
}

fn lookup_accessor_in_hit(hit: value.ProtoHit, want_getter: bool) Value {
    if (hit.flags & value.attr_accessor == 0) return Value.undef;
    const acc = hit.holder.slots[hit.slot].as(value.Accessor);
    const out = if (want_getter) acc.get else acc.set;
    gc.dup(out);
    return out;
}

fn lookup_accessor_from_proto(
    heap: *gc.Heap,
    start: ?*Object,
    key: u32,
    want_getter: bool,
) Value {
    const intrinsic = heap.kind_proto[@intFromEnum(value.Kind.object)];
    var holder = start orelse return Value.undef;
    var depth: u32 = 0;
    while (true) {
        if (depth >= limits.proto_chain_max) return Value.undef;
        depth += 1;
        if (holder.shape.find_slot_flags(key)) |sf| {
            const hit = value.ProtoHit{ .holder = holder, .slot = sf.slot, .flags = sf.flags };
            return lookup_accessor_in_hit(hit, want_getter);
        }
        if (holder.shape.proto) |next| {
            holder = next;
        } else if (intrinsic) |obj_proto| {
            if (holder == obj_proto) return Value.undef;
            holder = obj_proto;
        } else return Value.undef;
    }
}

fn annex_lookup_accessor(
    host: *Host,
    this: Value,
    key_v: Value,
    want_getter: bool,
) Value {
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Object.prototype accessor lookup called on null");
        return Value.undef;
    }
    const ck = (to_property_key(host, key_v, false) catch return Value.undef) orelse
        return Value.undef;
    const key = (coerced_key_id(host, ck, false) catch return Value.undef) orelse
        return Value.undef;
    if (this.is(.closure)) {
        if (this.as(value.Closure).props) |props| {
            if (props.shape.find_slot_flags(key)) |sf| {
                const hit = value.ProtoHit{ .holder = props, .slot = sf.slot, .flags = sf.flags };
                return lookup_accessor_in_hit(hit, want_getter);
            }
        }
        return lookup_accessor_from_proto(
            host.heap,
            host.heap.kind_proto[@intFromEnum(value.Kind.closure)],
            key,
            want_getter,
        );
    }
    if (this.is(.native)) {
        return lookup_accessor_from_proto(
            host.heap,
            host.heap.kind_proto[@intFromEnum(value.Kind.closure)],
            key,
            want_getter,
        );
    }
    const obj = reflect_object_v(host, this) orelse return Value.undef;
    if (obj.shape.find_slot_flags(key)) |sf| {
        const hit = value.ProtoHit{ .holder = obj, .slot = sf.slot, .flags = sf.flags };
        return lookup_accessor_in_hit(hit, want_getter);
    }
    const hit = value.object_proto_lookup(host.heap, obj, key) orelse return Value.undef;
    return lookup_accessor_in_hit(hit, want_getter);
}

fn object_lookup_getter(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return annex_lookup_accessor(host, this, common.arg_at(args, 0), true);
}

fn object_lookup_setter(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return annex_lookup_accessor(host, this, common.arg_at(args, 0), false);
}

pub fn build_object_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try heap.register_native_meta(&object_has_own, "hasOwnProperty", 1);
    try heap.register_native_meta(&object_to_string, "toString", 0);
    try heap.register_native_meta(&object_to_locale_string, "toLocaleString", 0);
    try heap.register_native_meta(&object_value_of, "valueOf", 0);
    try heap.register_native_meta(&object_is_prototype_of, "isPrototypeOf", 1);
    try heap.register_native_meta(&object_property_is_enumerable, "propertyIsEnumerable", 1);
    try heap.register_native_meta(&object_define_getter, "__defineGetter__", 2);
    try heap.register_native_meta(&object_define_setter, "__defineSetter__", 2);
    try heap.register_native_meta(&object_lookup_getter, "__lookupGetter__", 1);
    try heap.register_native_meta(&object_lookup_setter, "__lookupSetter__", 1);
    try p.set_named(heap, "hasOwnProperty", Value.from_native(&object_has_own));
    try p.set_named(heap, "toString", Value.from_native(&object_to_string));
    try p.set_named(heap, "toLocaleString", Value.from_native(&object_to_locale_string));
    try p.set_named(heap, "valueOf", Value.from_native(&object_value_of));
    try p.set_named(heap, "isPrototypeOf", Value.from_native(&object_is_prototype_of));
    try p.set_named(
        heap,
        "propertyIsEnumerable",
        Value.from_native(&object_property_is_enumerable),
    );
    try p.set_named(heap, "__defineGetter__", Value.from_native(&object_define_getter));
    try p.set_named(heap, "__defineSetter__", Value.from_native(&object_define_setter));
    try p.set_named(heap, "__lookupGetter__", Value.from_native(&object_lookup_getter));
    try p.set_named(heap, "__lookupSetter__", Value.from_native(&object_lookup_setter));
    try define_accessor(
        heap,
        p,
        "__proto__",
        Value.from_native(&object_proto_get),
        Value.from_native(&object_proto_set),
    );
    assert(p.shape.prop_count == 11);
    return p;
}

// ---- the Object constructor global (Object.keys/values/entries/assign/...) ----
//
// PROPERTY ATTRIBUTES ARE MODELLED as data-property bits (value.attr_writable/enumerable/
// configurable) riding each shape transition. A plain assignment or object-literal key is
// writable + enumerable + configurable; Object.defineProperty sets explicit flags (an omitted
// attribute defaults to false). The VM set_prop honors writable (a non-writable data key is a
// sloppy no-op), delete honors configurable (a non-configurable key cannot be removed), and the
// enumerators split: keys/values/entries/JSON expose enumerable own keys only, while
// getOwnPropertyNames/getOwnPropertyDescriptors report every own key. ACCESSOR (get/set)
// descriptors are NOT modelled: a slot holds a data value, not a {get, set} pair, so
// defineProperty with a getter/setter is out of subset (data descriptors only).
//
// EXTENSIBILITY is modelled too: each Object carries a plain `extensible` bool (default true),
// and each VM's set_prop add path rejects a NEW key on a non-extensible object. Object.freeze
// clears writable + configurable on every own key and marks the object non-extensible;
// Object.seal clears configurable and marks it non-extensible; isFrozen/isSealed test those.

/// A fresh empty array (ref 1, owned by the caller), or undefined on OOM.
fn object_empty_array(heap: *gc.Heap) Value {
    const arr = value.new_array(heap, &.{}) catch return Value.undef;
    return Value.ref(arr);
}

/// Wrap an owned (gpa-allocated) items slice in a fresh array, or free the slice and drop
/// every element on OOM. The slice's element refs transfer into the array.
fn object_array_of(heap: *gc.Heap, items: []Value) Value {
    const arr = value.new_array(heap, items) catch {
        for (items) |it| gc.drop(heap, it);
        heap.gpa.free(items);
        return Value.undef;
    };
    return Value.ref(arr);
}

fn native_virtual_names(host: *Host, fn_ptr: value.NativeFn) Value {
    const has_length: u32 = @intFromBool(host.heap.native_prop_present(fn_ptr, .length));
    const has_name: u32 = @intFromBool(host.heap.native_prop_present(fn_ptr, .name));
    const n = has_length + has_name;
    if (n == 0) return object_empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var built: u32 = 0;
    const props = native_ordered_props(host, fn_ptr);
    for (props) |p| {
        if (native_append_name(host, fn_ptr, p.prop, p.name, items, &built) == null)
            return object_unwind(host.heap, items, built);
    }
    assert(built == n);
    return object_array_of(host.heap, items);
}

const NativeNamedProp = struct {
    prop: gc.NativeProp,
    name: []const u8,
};

fn native_prop_order(host: *Host, fn_ptr: value.NativeFn, prop: gc.NativeProp) u64 {
    if (host.heap.native_override(fn_ptr, prop)) |own| return own.order;
    return switch (prop) {
        .length => 0,
        .name => 1,
    };
}

fn native_ordered_props(host: *Host, fn_ptr: value.NativeFn) [2]NativeNamedProp {
    const length = NativeNamedProp{ .prop = .length, .name = "length" };
    const name = NativeNamedProp{ .prop = .name, .name = "name" };
    if (native_prop_order(host, fn_ptr, .length) <= native_prop_order(host, fn_ptr, .name))
        return .{ length, name };
    return .{ name, length };
}

fn native_enum_count(host: *Host, fn_ptr: value.NativeFn) u32 {
    var n: u32 = 0;
    if (host.heap.native_override(fn_ptr, .length)) |own|
        n += @intFromBool(own.flags & value.attr_enumerable != 0);
    if (host.heap.native_override(fn_ptr, .name)) |own|
        n += @intFromBool(own.flags & value.attr_enumerable != 0);
    return n;
}

fn native_enum_names(host: *Host, fn_ptr: value.NativeFn) Value {
    const n = native_enum_count(host, fn_ptr);
    if (n == 0) return object_empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var built: u32 = 0;
    const props = native_ordered_props(host, fn_ptr);
    for (props) |p| {
        if (native_enum_name(host, fn_ptr, p.prop, p.name, items, &built) == null)
            return object_unwind(host.heap, items, built);
    }
    assert(built == n);
    return object_array_of(host.heap, items);
}

fn native_enum_name(
    host: *Host,
    fn_ptr: value.NativeFn,
    prop: gc.NativeProp,
    name: []const u8,
    items: []Value,
    built: *u32,
) ?void {
    const own = host.heap.native_override(fn_ptr, prop) orelse return;
    if (own.flags & value.attr_enumerable == 0) return;
    const s = value.new_string(host.heap, name) catch return null;
    items[built.*] = Value.ref(s);
    built.* += 1;
}

fn native_enum_values(host: *Host, fn_ptr: value.NativeFn) Value {
    const n = native_enum_count(host, fn_ptr);
    if (n == 0) return object_empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var built: u32 = 0;
    const props = native_ordered_props(host, fn_ptr);
    for (props) |p| native_enum_value(host, fn_ptr, p.prop, items, &built);
    assert(built == n);
    return object_array_of(host.heap, items);
}

fn native_enum_value(
    host: *Host,
    fn_ptr: value.NativeFn,
    prop: gc.NativeProp,
    items: []Value,
    built: *u32,
) void {
    const own = host.heap.native_override(fn_ptr, prop) orelse return;
    if (own.flags & value.attr_enumerable == 0) return;
    gc.dup(own.value);
    items[built.*] = own.value;
    built.* += 1;
}

fn native_enum_entries(host: *Host, fn_ptr: value.NativeFn) Value {
    const n = native_enum_count(host, fn_ptr);
    if (n == 0) return object_empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var built: u32 = 0;
    const props = native_ordered_props(host, fn_ptr);
    for (props) |p| {
        if (native_enum_entry(host, fn_ptr, p.prop, p.name, items, &built) == null)
            return object_unwind(host.heap, items, built);
    }
    assert(built == n);
    return object_array_of(host.heap, items);
}

fn native_enum_entry(
    host: *Host,
    fn_ptr: value.NativeFn,
    prop: gc.NativeProp,
    name: []const u8,
    items: []Value,
    built: *u32,
) ?void {
    const own = host.heap.native_override(fn_ptr, prop) orelse return;
    if (own.flags & value.attr_enumerable == 0) return;
    items[built.*] = object_entry_pair(host, name, own.value) orelse return null;
    built.* += 1;
}

fn native_append_name(
    host: *Host,
    fn_ptr: value.NativeFn,
    prop: gc.NativeProp,
    name: []const u8,
    items: []Value,
    built: *u32,
) ?void {
    if (!host.heap.native_prop_present(fn_ptr, prop)) return;
    const s = value.new_string(host.heap, name) catch return null;
    items[built.*] = Value.ref(s);
    built.* += 1;
}

// Drop the first `built` elements of a partly-filled items slice and free it, returning
// undefined - the OOM unwind for the key/entry builders.
fn object_unwind(heap: *gc.Heap, items: []Value, built: u32) Value {
    var i: u32 = 0;
    while (i < built) : (i += 1) gc.drop(heap, items[i]);
    heap.gpa.free(items);
    return Value.undef;
}

// The own enumerable INDEX count of an "indexed primitive" receiver: an array's element count,
// or a string's byte length (ToObject of a primitive string exposes one index per char). Null
// for any other value, which takes the plain-object shape path (or yields nothing). The
// Object.keys/values/entries family shares this so an array, a string, and an object enumerate
// from one code path.
fn object_indexed_len(v: Value) ?usize {
    return switch (v.kind()) {
        .array => v.as(value.Array).items.len,
        .string => v.as(value.String).bytes.len,
        else => null,
    };
}

// The i-th own enumerable value of an indexed receiver as a fresh owned reference: an array's
// element (dup'd), or a string's i-th byte as a one-char heap string. Null only on OOM building
// the char string. `i` must be in range (the caller bounds it by object_indexed_len).
fn object_indexed_value(host: *Host, v: Value, i: usize) ?Value {
    switch (v.kind()) {
        .array => {
            const items = v.as(value.Array).items;
            assert(i < items.len);
            gc.dup(items[i]); // the new array's slot owns its own ref
            return items[i];
        },
        .string => {
            const bytes = v.as(value.String).bytes;
            assert(i < bytes.len);
            const s = value.new_string(host.heap, bytes[i .. i + 1]) catch return null;
            return Value.ref(s);
        },
        else => unreachable, // object_indexed_len already screened the kind
    }
}

// If `name` is a canonical array index - a decimal string with no leading zeros for an integer
// in [0, 2^32-1) - its numeric value, else null. The ordering predicate for OwnPropertyKeys
// (an "array index" sorts ahead of a plain string key). Pure.
fn canonical_index(name: []const u8) ?u32 {
    if (name.len == 0 or name.len > 10) return null; // "4294967294" is the 10-digit max
    if (name[0] == '0') return if (name.len == 1) 0 else null; // "0" only; "01"/"0x" are not
    var v: u64 = 0;
    for (name) |c| {
        if (c < '0' or c > '9') return null;
        v = v * 10 + (c - '0');
    }
    if (v >= 0xffff_ffff) return null; // a valid array index is strictly below 2^32-1
    return @intCast(v);
}

// Reorder `atoms` (filled by own_atoms in insertion order) in place into spec OwnPropertyKeys
// order: canonical array-index keys first in ascending numeric order, then the remaining string
// keys in insertion order. Best-effort: if the scratch allocation fails the insertion order
// stands (a benign divergence, never a leak). `n == atoms.len`.
fn object_order_keys(host: *Host, atoms: []u32) void {
    const n = atoms.len;
    assert(n <= limits.property_count_max);
    if (n < 2) return;
    const IdxKey = struct { val: u32, atom: u32 };
    // A shared-shape object's keys sort on the stack (a hot Object.keys or JSON.stringify loop
    // must not spend the run's scratch arena); a dictionary-mode object's sort space is
    // allocated, and a failed allocation leaves insertion order.
    const stack_max = 1024;
    var idx_buf: [stack_max]IdxKey = undefined;
    var rest_buf: [stack_max]u32 = undefined;
    const gpa = host.heap.gpa;
    const big = n > stack_max;
    const idx = if (big) gpa.alloc(IdxKey, n) catch return else idx_buf[0..n];
    defer if (big) gpa.free(idx);
    const rest = if (big) gpa.alloc(u32, n) catch return else rest_buf[0..n];
    defer if (big) gpa.free(rest);
    var n_idx: u32 = 0;
    var n_rest: u32 = 0;
    for (atoms) |a| {
        if (canonical_index(host.heap.atoms.name(a))) |v| {
            idx[n_idx] = .{ .val = v, .atom = a };
            n_idx += 1;
        } else {
            rest[n_rest] = a;
            n_rest += 1;
        }
    }
    assert(n_idx + n_rest == n);
    if (n_idx == 0) return; // no array indices: insertion order is already correct
    const less = struct {
        fn lt(_: void, x: IdxKey, y: IdxKey) bool {
            return x.val < y.val;
        }
    }.lt;
    std.mem.sort(IdxKey, idx[0..n_idx], {}, less);
    var i: u32 = 0;
    while (i < n_idx) : (i += 1) atoms[i] = idx[i].atom;
    var j: u32 = 0;
    while (j < n_rest) : (j += 1) atoms[n_idx + j] = rest[j];
}

// Own string keys of `arg` as an array of fresh heap strings in spec OwnPropertyKeys order. When
// `enumerable_only`, non-enumerable keys are dropped (Object.keys); otherwise every own key is
// reported (Object.getOwnPropertyNames). A non-object yields an empty array.
// Drop reserved internal keys (NUL-prefixed sentinels - a callable object's call/construct handler,
// a boxed primitive's backing data slot) from a collected atom array in place, returning the
// surviving count. These keys are engine internals, never valid JS property names, so the
// reflection statics (keys/values/entries/getOwnPropertyNames/getOwnPropertyDescriptors) must not
// report them.
fn strip_internal_atoms(host: *Host, atoms: []u32) usize {
    var n: usize = 0;
    for (atoms) |a| {
        if (value.is_symbol_key(a)) continue; // string-key reflection only
        const nm = host.heap.atoms.name(a);
        if (nm.len != 0 and nm[0] == 0) continue;
        atoms[n] = a;
        n += 1;
    }
    return n;
}

/// The own enumerable string keys of `obj` in spec order (indices ascending, then insertion order),
/// as atoms in a slice allocated with `gpa` that the caller frees; null on OOM. The key list JSON.stringify and a JSON.parse reviver walk.
pub fn enumerable_own_keys(host: *Host, gpa: std.mem.Allocator, obj: *const Object) ?[]u32 {
    const n = obj.shape.prop_count;
    assert(n <= limits.property_count_max);
    const scratch = gpa.alloc(u32, n) catch return null;
    const raw = value.own_enum_atoms(obj, scratch);
    const count = strip_internal_atoms(host, scratch[0..raw]);
    object_order_keys(host, scratch[0..count]);
    assert(count <= n);
    return gpa.realloc(scratch, count) catch {
        gpa.free(scratch);
        return null;
    };
}

fn object_own_keys(host: *Host, arg: Value, enumerable_only: bool) Value {
    const obj = reflect_object_v(host, arg) orelse return object_empty_array(host.heap);
    const n = obj.shape.prop_count;
    if (n == 0) return object_empty_array(host.heap);
    assert(n <= limits.property_count_max);
    const scratch = host.arena.alloc(u32, n) catch return Value.undef; // slot-order scratch
    const raw = if (enumerable_only)
        value.own_enum_atoms(obj, scratch)
    else
        value.own_atoms(obj, scratch);
    const count = strip_internal_atoms(host, scratch[0..raw]);
    if (count == 0) return object_empty_array(host.heap);
    const atoms = scratch[0..count];
    object_order_keys(host, atoms);
    const items = host.heap.gpa.alloc(Value, count) catch return Value.undef;
    var built: u32 = 0;
    for (atoms, 0..) |a, i| {
        const s = value.new_string(host.heap, host.heap.atoms.name(a)) catch
            return object_unwind(host.heap, items, built);
        items[i] = Value.ref(s);
        built += 1;
    }
    return object_array_of(host.heap, items);
}

// Object.keys / Object.getOwnPropertyNames over any receiver. A plain object enumerates its own
// string keys in spec order. An array or string (ToObject of a primitive) enumerates "0".."n-1"
// in order, plus a trailing "length" when `with_length` - getOwnPropertyNames reports the
// non-enumerable length, keys does not. Any other value yields an empty array.
fn object_string_keys(host: *Host, arg: Value, with_length: bool) Value {
    // getOwnPropertyNames (with_length) reports every own key; keys reports enumerable only. A
    // plain object or a function (its own-property object) takes the named-key path.
    if (reflect_object_v(host, arg) != null) return object_own_keys(host, arg, !with_length);
    if (arg.is(.native)) {
        if (with_length) return native_virtual_names(host, arg.as_native());
        return native_enum_names(host, arg.as_native());
    }
    const indexed = object_indexed_len(arg) orelse return object_empty_array(host.heap);
    if (indexed > limits.property_count_max) return Value.undef; // bound the enumeration
    const n: u32 = @intCast(indexed);
    const total: u32 = n + @intFromBool(with_length);
    if (total == 0) return object_empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, total) catch return Value.undef;
    var built: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable; // <= 10 digits
        const s = value.new_string(host.heap, name) catch
            return object_unwind(host.heap, items, built);
        items[i] = Value.ref(s);
        built += 1;
    }
    if (with_length) {
        const s = value.new_string(host.heap, "length") catch
            return object_unwind(host.heap, items, built);
        items[n] = Value.ref(s);
        built += 1;
    }
    return object_array_of(host.heap, items);
}

fn object_keys(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const a = common.arg_at(args, 0);
    if (a.is(.undef) or a.is(.nul)) {
        host.throw_error(.type_error, "Object.keys called on null or undefined");
        return Value.undef;
    }
    return object_string_keys(host, a, false);
}

fn object_get_own_names(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const a = common.arg_at(args, 0);
    if (a.is(.undef) or a.is(.nul)) {
        host.throw_error(.type_error, "Object.getOwnPropertyNames called on null or undefined");
        return Value.undef;
    }
    return object_string_keys(host, a, true);
}

/// Object.values: own enumerable values in spec OwnPropertyKeys order (array indices ascending,
/// then string keys in insertion order). Each value is found by its key's slot and dup'd into
/// the new array.
fn object_values(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arg = common.arg_at(args, 0);
    if (arg.is(.undef) or arg.is(.nul)) {
        host.throw_error(.type_error, "Object.values called on null or undefined");
        return Value.undef;
    }
    const obj = reflect_object_v(host, arg) orelse {
        if (arg.is(.native)) return native_enum_values(host, arg.as_native());
        const indexed = object_indexed_len(arg) orelse return object_empty_array(host.heap);
        if (indexed > limits.property_count_max) return Value.undef; // bound the enumeration
        const n: u32 = @intCast(indexed);
        if (n == 0) return object_empty_array(host.heap);
        const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
        var built: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            items[i] = object_indexed_value(host, arg, i) orelse
                return object_unwind(host.heap, items, built);
            built += 1;
        }
        return object_array_of(host.heap, items);
    };
    const n = obj.shape.prop_count;
    if (n == 0) return object_empty_array(host.heap);
    assert(n <= limits.property_count_max);
    assert(obj.slots.len >= n);
    const scratch = host.arena.alloc(u32, n) catch return Value.undef;
    const raw = value.own_enum_atoms(obj, scratch); // enumerable own keys only
    const count = strip_internal_atoms(host, scratch[0..raw]);
    if (count == 0) return object_empty_array(host.heap);
    const atoms = scratch[0..count];
    object_order_keys(host, atoms);
    const items = host.heap.gpa.alloc(Value, count) catch return Value.undef;
    for (atoms, 0..) |a, i| {
        const slot = obj.shape.find_slot(a).?;
        assert(slot < obj.slots.len);
        const v = obj.slots[slot];
        gc.dup(v); // the new array's slot owns its own ref
        items[i] = v;
    }
    return object_array_of(host.heap, items);
}

// A fresh [key, value] pair array (ref 1), or null on OOM (the caller unwinds). The key is
// a new heap string; the value is dup'd in.
fn object_entry_pair(host: *Host, key_name: []const u8, val: Value) ?Value {
    const pair = host.heap.gpa.alloc(Value, 2) catch return null;
    const k = value.new_string(host.heap, key_name) catch {
        host.heap.gpa.free(pair);
        return null;
    };
    gc.dup(val);
    pair[0] = Value.ref(k);
    pair[1] = val;
    const arr = value.new_array(host.heap, pair) catch {
        gc.drop(host.heap, Value.ref(k));
        gc.drop(host.heap, val);
        host.heap.gpa.free(pair);
        return null;
    };
    return Value.ref(arr);
}

// A fresh [decimal(i), value] pair array (ref 1) for the i-th element of an indexed receiver,
// or null on OOM (the caller unwinds). The value's owned ref transfers into the pair.
fn object_indexed_entry(host: *Host, v: Value, i: usize) ?Value {
    var buf: [16]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable; // <= 10 digits
    const val = object_indexed_value(host, v, i) orelse return null; // owned ref
    const pair = host.heap.gpa.alloc(Value, 2) catch {
        gc.drop(host.heap, val);
        return null;
    };
    const k = value.new_string(host.heap, name) catch {
        host.heap.gpa.free(pair);
        gc.drop(host.heap, val);
        return null;
    };
    pair[0] = Value.ref(k);
    pair[1] = val; // transfer the owned ref into the pair
    const arr = value.new_array(host.heap, pair) catch {
        gc.drop(host.heap, Value.ref(k));
        gc.drop(host.heap, val);
        host.heap.gpa.free(pair);
        return null;
    };
    return Value.ref(arr);
}

/// Object.entries: own enumerable [key, value] pairs in spec OwnPropertyKeys order (array
/// indices ascending, then string keys in insertion order). An array or string receiver
/// enumerates its indices in order.
fn object_entries(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arg = common.arg_at(args, 0);
    if (arg.is(.undef) or arg.is(.nul)) {
        host.throw_error(.type_error, "Object.entries called on null or undefined");
        return Value.undef;
    }
    const obj = reflect_object_v(host, arg) orelse {
        if (arg.is(.native)) return native_enum_entries(host, arg.as_native());
        const indexed = object_indexed_len(arg) orelse return object_empty_array(host.heap);
        if (indexed > limits.property_count_max) return Value.undef; // bound the enumeration
        const n: u32 = @intCast(indexed);
        if (n == 0) return object_empty_array(host.heap);
        const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
        var built: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            items[i] = object_indexed_entry(host, arg, i) orelse
                return object_unwind(host.heap, items, built);
            built += 1;
        }
        return object_array_of(host.heap, items);
    };
    const n = obj.shape.prop_count;
    if (n == 0) return object_empty_array(host.heap);
    assert(n <= limits.property_count_max);
    assert(obj.slots.len >= n);
    const scratch = host.arena.alloc(u32, n) catch return Value.undef;
    const raw = value.own_enum_atoms(obj, scratch); // enumerable own keys only
    const count = strip_internal_atoms(host, scratch[0..raw]);
    if (count == 0) return object_empty_array(host.heap);
    const atoms = scratch[0..count];
    object_order_keys(host, atoms);
    const items = host.heap.gpa.alloc(Value, count) catch return Value.undef;
    var built: u32 = 0;
    for (atoms, 0..) |a, i| {
        const slot = obj.shape.find_slot(a).?;
        const pair = object_entry_pair(host, host.heap.atoms.name(a), obj.slots[slot]) orelse
            return object_unwind(host.heap, items, built);
        items[i] = pair;
        built += 1;
    }
    return object_array_of(host.heap, items);
}

/// Object.getPrototypeOf(o): the [[Prototype]] of ToObject(o). A plain object's shape carries no
/// proto (it inherits the intrinsic Object.prototype via the kind table), so a null shape.proto
/// reports that intrinsic. An array, a function, or a boxed primitive (string/number/boolean/
/// symbol) reports its kind's intrinsic prototype - the ToObject wrapper's [[Prototype]]. Only
/// undefined and null (which the spec rejects with a TypeError this native cannot raise) yield
/// null.
fn object_get_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const a = common.arg_at(args, 0);
    if (a.is(.undef) or a.is(.nul)) {
        host.throw_error(.type_error, "Object.getPrototypeOf called on null or undefined");
        return Value.undef;
    }
    const kp = host.heap.kind_proto;
    const proto: ?*Object = switch (a.kind()) {
        .object => blk: {
            const obj = a.as(Object);
            assert(obj.slots.len >= obj.shape.prop_count);
            if (obj.shape.proto) |p| break :blk p;
            // No explicit [[Prototype]] link. The intrinsic Object.prototype is itself the top of
            // every chain (its [[Prototype]] is null); a callable host object - a constructor like
            // Object/Array/Date, or a bound function - inherits Function.prototype; any other plain
            // object inherits the intrinsic Object.prototype.
            if (obj == kp[@intFromEnum(value.Kind.object)]) break :blk null;
            if (value.object_call_handler(obj, &host.heap.atoms) != null)
                break :blk kp[@intFromEnum(value.Kind.closure)];
            break :blk value.object_prototype(host.heap, obj);
        },
        .array => kp[@intFromEnum(value.Kind.array)],
        .string => kp[@intFromEnum(value.Kind.string)],
        .number => kp[@intFromEnum(value.Kind.number)],
        .boolean => kp[@intFromEnum(value.Kind.boolean)],
        .symbol => kp[@intFromEnum(value.Kind.symbol)],
        .closure, .native => kp[@intFromEnum(value.Kind.closure)],
        else => null, // undefined/null (a spec TypeError) and proto-less host kinds
    };
    if (proto) |p| {
        gc.dup(Value.ref(p)); // the returned reference is owned by the caller
        return Value.ref(p);
    }
    return Value.nul;
}

// Return args[0] with an owned ref (the VM borrows the args), or undefined when absent -
// the "return the receiver unchanged" tail shared by the mutators.
fn object_return_self(args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    if (args.len == 0) return Value.undef;
    gc.dup(args[0]);
    return args[0];
}

// Does `target` lie on `start`'s prototype chain (start included)? The cycle guard for
// setPrototypeOf - re-rooting `obj` onto a `start` whose chain already passes through `obj` would
// form a loop, which the spec [[SetPrototypeOf]] rejects. Walks the same intrinsic fall-through as
// a property lookup, bounded by proto_chain_max.
fn proto_chain_contains(heap: *gc.Heap, start: *Object, target: *Object) bool {
    const intrinsic = heap.kind_proto[@intFromEnum(value.Kind.object)];
    var holder: *Object = start;
    var depth: u32 = 0;
    while (true) {
        if (holder == target) return true;
        depth += 1;
        if (depth >= limits.proto_chain_max) return false;
        if (holder.shape.proto) |next| {
            holder = next;
        } else if (intrinsic) |i| {
            if (holder == i) return false; // reached Object.prototype: the chain ends
            holder = i;
        } else return false;
    }
}

/// Object.setPrototypeOf(o, p): p must be an object or null. Re-roots o's shape chain onto p.
/// A non-extensible o whose [[Prototype]] would actually change is a TypeError, as is a change
/// that would make o's chain cyclic; setting the SAME prototype is always allowed.
fn object_set_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const o = common.arg_at(args, 0);
    // RequireObjectCoercible(O): null/undefined throw before anything else is examined.
    if (o.is(.undef) or o.is(.nul)) {
        host.throw_error(.type_error, "Object.setPrototypeOf called on null or undefined");
        return Value.undef;
    }
    // The prototype must be an object or null (checked before the O-is-object early return, per
    // spec order); any other value - including an absent argument (undefined) - is a TypeError.
    const p = common.arg_at(args, 1);
    const new_proto: ?*Object = if (p.is(.object))
        p.as(Object)
    else if (p.is(.nul))
        null
    else {
        host.throw_error(.type_error, "Object prototype may only be an Object or null");
        return Value.undef;
    };
    if (!o.is(.object)) return object_return_self(args); // a coercible primitive O is a no-op
    const obj = o.as(Object);
    // Object.prototype is an immutable-prototype exotic object (spec 9.4.7.1 / 19.1.3): its
    // [[Prototype]] is null and cannot change. SameValue(V, null) is a no-op success; any other V
    // makes [[SetPrototypeOf]] return false, so Object.setPrototypeOf throws. Re-rooting it onto a
    // plain object forms an intrinsic-fall-through cycle that unbounds subsequent walks.
    const intrinsic_obj_proto = host.heap.kind_proto[@intFromEnum(value.Kind.object)];
    if (intrinsic_obj_proto != null and obj == intrinsic_obj_proto.?) {
        if (new_proto == null) return object_return_self(args);
        host.throw_error(.type_error, "Immutable prototype object's prototype cannot be changed");
        return Value.undef;
    }
    // SameValue(new_proto, current [[Prototype]]): a no-op (allowed even on a non-extensible o). A
    // plain object's null shape.proto means it inherits the intrinsic Object.prototype.
    const cur: ?*Object = value.object_prototype(host.heap, obj);
    if (new_proto == cur) return object_return_self(args);
    if (!obj.extensible) {
        host.throw_error(.type_error, "Object is not extensible");
        return Value.undef;
    }
    if (new_proto) |np| if (proto_chain_contains(host.heap, np, obj)) {
        host.throw_error(.type_error, "Cyclic prototype value");
        return Value.undef;
    };
    value.set_proto(host.heap, obj, new_proto) catch {};
    return object_return_self(args);
}

fn object_proto_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return object_get_proto(ctx, Value.undef, &.{this});
}

fn object_proto_set(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Object.prototype.__proto__ setter called on null");
        return Value.undef;
    }
    const p = common.arg_at(args, 0);
    const new_proto: ?*Object = if (p.is(.object))
        p.as(Object)
    else if (p.is(.nul))
        null
    else
        return Value.undef;
    if (!this.is(.object)) return Value.undef;
    const obj = this.as(Object);
    const intrinsic_obj_proto = host.heap.kind_proto[@intFromEnum(value.Kind.object)];
    if (intrinsic_obj_proto != null and obj == intrinsic_obj_proto.?) {
        if (new_proto == null) return Value.undef;
        host.throw_error(.type_error, "Immutable prototype object's prototype cannot be changed");
        return Value.undef;
    }
    const cur: ?*Object = value.object_prototype(host.heap, obj);
    if (new_proto == cur) return Value.undef;
    if (!obj.extensible) {
        host.throw_error(.type_error, "Object is not extensible");
        return Value.undef;
    }
    if (new_proto) |np| if (proto_chain_contains(host.heap, np, obj)) {
        host.throw_error(.type_error, "Cyclic prototype value");
        return Value.undef;
    };
    value.set_proto(host.heap, obj, new_proto) catch {};
    return Value.undef;
}

// Copy each own enumerable property of `src` into `target`, dup'ing the value (the source
// keeps its own ref). On OOM the partial copy stands and the error surfaces to the caller.
fn object_copy_into(host: *Host, target: *Object, src: *const Object) gc.Error!void {
    const n = src.shape.prop_count;
    if (n == 0) return;
    assert(n <= limits.property_count_max);
    assert(src.slots.len >= n);
    const scratch = host.arena.alloc(u32, n) catch return error.OutOfMemory;
    const raw = value.own_enum_atoms(src, scratch); // assign copies enumerable own keys only
    const count = strip_internal_atoms(host, scratch[0..raw]);
    for (scratch[0..count]) |a| {
        const slot = src.shape.find_slot(a).?;
        const v = src.slots[slot];
        // Object.assign performs Set(target, key, value, Throw=true): writing a non-writable
        // existing data key, or adding a NEW key to a non-extensible target, fails and the whole
        // assign throws a TypeError. (error.OutOfMemory is the stop signal here; the staged
        // TypeError in the host channel is the value the VM actually re-raises.)
        if (target.shape.find_slot_flags(a)) |sf| {
            if (sf.flags & value.attr_writable == 0) {
                host.throw_error(.type_error, "Cannot assign to read only property");
                return error.OutOfMemory;
            }
        } else if (!target.extensible) {
            host.throw_error(.type_error, "Cannot add property, object is not extensible");
            return error.OutOfMemory;
        }
        gc.dup(v); // target's slot owns its own ref; set transfers it in
        target.set(host.heap, a, v) catch |e| {
            gc.drop(host.heap, v); // set failed before moving v in: release our ref
            return e;
        };
    }
}

// Copy each own enumerable index of an indexed source (an array's elements, or a string's chars
// keyed "0".."n-1") into `target`. The companion of object_copy_into for a non-object source
// that ToObject still exposes index properties for. On OOM the partial copy stands.
fn object_copy_indexed_into(host: *Host, target: *Object, src: Value) gc.Error!void {
    const indexed = object_indexed_len(src) orelse return;
    if (indexed > limits.property_count_max) return error.OutOfMemory; // bound the copy
    const n: u32 = @intCast(indexed);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable; // <= 10 digits
        const key = try host.heap.atoms.intern(host.heap.gpa, name);
        const val = object_indexed_value(host, src, i) orelse return error.OutOfMemory;
        target.set(host.heap, key, val) catch |e| {
            gc.drop(host.heap, val); // set failed before moving val in: release our ref
            return e;
        };
    }
}

/// Object.assign(target, ...sources): copy own enumerable props from each source into target
/// (subsequent sources win), skipping null/undefined, and return target. An object source copies
/// its own keys; an array or string source copies its index properties (ToObject of the primitive);
/// a number/boolean/symbol source has no own enumerable property and is skipped. Values are
/// dup'd (target owns its copies).
fn object_assign(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const t = common.arg_at(args, 0);
    // ToObject(target): null/undefined throw; a primitive target boxes (passed through here).
    if (t.is(.undef) or t.is(.nul)) {
        host.throw_error(.type_error, "Object.assign target is null or undefined");
        return Value.undef;
    }
    // A function, promise or generator target takes the keys on its props object.
    if (is_side_object(t)) {
        const props = (value.side_props(host.heap, t) catch return Value.undef).?;
        assign_sources(host, props, args) catch |err| {
            abstract_ops.throw_if_property_flood(host, err);
            return Value.undef;
        };
        return object_return_self(args);
    }
    // ToObject(target): a primitive target boxes into its wrapper; assign copies into the box and
    // returns IT (a fresh owned object), not the original primitive.
    if (!t.is(.object)) {
        const box = box_primitive(host, ctx, t);
        if (!box.is(.object)) return box; // a fresh plain object (undefined/null wrapper) or OOM
        assign_sources(host, box.as(Object), args) catch |err| {
            gc.drop(host.heap, box);
            abstract_ops.throw_if_property_flood(host, err);
            return Value.undef;
        };
        return box; // owned, transferred to the caller
    }
    assign_sources(host, t.as(Object), args) catch |err| {
        abstract_ops.throw_if_property_flood(host, err);
        return Value.undef;
    };
    return object_return_self(args);
}

// Copy every source (args[1..]) into `target` per Object.assign: an object source copies its own
// enumerable keys, an array/string source its indices (ToObject of the primitive), every other
// source is skipped. A non-writable target key or a non-extensible add stages a TypeError and
// surfaces as an error (the stop signal); on OOM the partial copy stands.
fn assign_sources(host: *Host, target: *Object, args: []const Value) gc.Error!void {
    var si: u32 = 1;
    while (si < args.len) : (si += 1) {
        const src = args[si];
        if (src.is(.object)) {
            try object_copy_into(host, target, src.as(Object));
        } else if (is_side_object(src)) {
            // A function's, promise's or generator's own enumerable keys are on its props.
            if (value.side_props_peek(src)) |props| try object_copy_into(host, target, props);
        } else if (object_indexed_len(src) != null) {
            try object_copy_indexed_into(host, target, src);
        } else if (src.is(.native)) {
            // A native's own enumerables are exactly its overrides.
            const keys = abstract_ops.native_enum_keys(host, src.as_native());
            for (keys.props[0..keys.count]) |prop| {
                const own = host.heap.native_override(src.as_native(), prop).?;
                // Intern BEFORE the dup, so no fallible step sits between the
                // dup and the ownership transfer.
                const atom_id = try prop_atom(host, prop);
                gc.dup(own.value);
                target.set(host.heap, atom_id, own.value) catch |e| {
                    gc.drop(host.heap, own.value);
                    return e;
                };
            }
        }
    }
}

fn prop_atom(host: *Host, prop: gc.NativeProp) gc.Error!u32 {
    const name = switch (prop) {
        .length => "length",
        .name => "name",
    };
    return host.heap.atoms.intern(host.heap.gpa, name);
}

const StagedDescriptor = struct {
    key: u32,
    descriptor: common.DataDescriptor,
};

fn drop_staged_descriptors(host: *Host, staged: []const StagedDescriptor) void {
    for (staged) |s| common.drop_descriptor(host.heap, s.descriptor);
}

// Read every own enumerable descriptor before defining any key. A throwing getter in a subsequent
// descriptor must leave `target` unchanged; a define failure may leave preceding defines.
fn object_define_from(host: *Host, target: Value, descs: *Object) !void {
    const n = descs.shape.prop_count;
    if (n == 0) return;
    assert(target.is(.object) or target.is(.array));
    assert(n <= limits.property_count_max);
    assert(descs.slots.len >= n);
    const scratch = host.arena.alloc(u32, n) catch return error.OutOfMemory;
    const raw = value.own_enum_atoms(descs, scratch);
    const count = strip_internal_atoms(host, scratch[0..raw]);
    const staged = host.arena.alloc(StagedDescriptor, count) catch return error.OutOfMemory;
    var staged_count: u32 = 0;
    defer drop_staged_descriptors(host, staged[0..staged_count]);
    for (scratch[0..count]) |a| {
        const desc = abstract_ops.get(host, Value.ref(descs), a) catch return;
        if (is_primitive(desc)) {
            gc.drop(host.heap, desc);
            host.throw_error(.type_error, "Property description must be an object");
            return;
        }
        const dd = common.to_property_descriptor(host, desc) catch {
            gc.drop(host.heap, desc);
            return;
        };
        gc.drop(host.heap, desc);
        if (!validate_descriptor(host, dd)) {
            common.drop_descriptor(host.heap, dd);
            return;
        }
        staged[staged_count] = .{ .key = a, .descriptor = dd };
        staged_count += 1;
    }
    for (staged[0..staged_count]) |s| {
        const staged_key: CoercedKey = if (value.is_symbol_key(s.key))
            .{ .id = s.key }
        else
            .{ .name = host.heap.atoms.name(s.key) };
        const ok = if (target.is(.array))
            try array_define_property(
                host,
                target.as(value.Array),
                staged_key,
                s.descriptor,
            )
        else
            try common.validate_and_apply_descriptor(
                host.heap,
                target.as(Object),
                s.key,
                s.descriptor,
            );
        if (!ok) {
            host.throw_error(.type_error, "Cannot define property");
            return;
        }
    }
}

/// Object.create(proto[, props]): a fresh object whose prototype is proto (an object or
/// null), with props applied as data descriptors best-effort. A non-object, non-null proto
/// is a TypeError (staged in the native throw channel).
fn object_create(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const proto: ?*Object = if (args.len >= 1 and args[0].is(.object))
        args[0].as(Object)
    else if (args.len >= 1 and args[0].is(.nul))
        null
    else {
        host.throw_error(.type_error, "Object prototype may only be an Object or null");
        return Value.undef;
    };
    const obj = value.new_object(host.heap) catch return Value.undef;
    // A Value-returning native cannot use errdefer (no error propagates out), so each
    // failure drops the half-built object explicitly.
    value.set_proto(host.heap, obj, proto) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    // ObjectDefineProperties(obj, Properties) runs only when Properties is supplied.
    // ToObject(Properties) throws on null; a primitive boxes to a wrapper with no own keys.
    const props = common.arg_at(args, 1);
    if (args.len >= 2 and !props.is(.undef)) {
        if (props.is(.nul)) {
            gc.drop(host.heap, Value.ref(obj));
            host.throw_error(.type_error, "Cannot convert undefined or null to object");
            return Value.undef;
        }
        if (props.is(.object)) {
            object_define_from(host, Value.ref(obj), props.as(Object)) catch {
                gc.drop(host.heap, Value.ref(obj));
                return Value.undef;
            };
        }
    }
    assert(obj.header.ref_count == 1);
    return Value.ref(obj);
}

// Is `v` a primitive (the values ToObject rejects with a TypeError)? Everything else - a plain
// object, an array, a function (closure/native), a promise, or another exotic heap object - is an
// object for the reflection statics, even though only a plain `.object` carries definable slots.
fn is_primitive(v: Value) bool {
    return switch (v.kind()) {
        .undef, .nul, .number, .boolean, .string, .symbol => true,
        else => false,
    };
}

fn array_descriptor_length(host: *Host, v: Value) !usize {
    const n = try abstract_ops.to_number(host, v);
    if (!std.math.isFinite(n) or n < 0 or @trunc(n) != n or n > 4294967295.0) {
        host.throw_error(.range_error, "Invalid array length");
        return error.InvalidArrayLength;
    }
    if (n > @as(f64, @floatFromInt(limits.array_len_max))) {
        host.throw_error(.range_error, "Array length exceeds implementation limit");
        return error.InvalidArrayLength;
    }
    return @intFromFloat(n);
}

fn array_define_property(
    host: *Host,
    arr: *value.Array,
    key: CoercedKey,
    dd: common.DataDescriptor,
) !bool {
    const name = switch (key) {
        .id => |id| {
            const props = try value.array_props(host.heap, arr);
            return common.validate_and_apply_descriptor(host.heap, props, id, dd);
        },
        .name => |n| n,
    };
    if (std.mem.eql(u8, name, "length")) {
        if (common.descriptor_is_accessor(dd)) return false;
        // The new value converts first (ArraySetLength), so a bad one is its RangeError or its
        // valueOf's throw even when the length is locked.
        const new_len: ?usize = if (dd.has_value) try array_descriptor_length(host, dd.value) else null;
        const fixed = arr.length_locked or arr.integrity == .frozen;
        // A locked length takes no new value and cannot be made writable again.
        if (fixed and dd.present & value.attr_writable != 0 and dd.flags & value.attr_writable != 0) return false;
        if (new_len) |n| {
            if (fixed and n != arr.items.len) return false;
            if (!value.array_length_writable(arr, n)) return false;
            try value.resize_array(host.heap, arr, n);
        }
        if (dd.present & value.attr_writable != 0 and dd.flags & value.attr_writable == 0) arr.length_locked = true;
        return true;
    }
    if (canonical_index(name)) |idx| {
        if (common.descriptor_is_accessor(dd) and
            (dd.present & value.attr_configurable == 0 or
                dd.flags & value.attr_configurable == 0)) return false;
        if (idx >= limits.array_len_max) {
            host.throw_error(.range_error, "Array length exceeds implementation limit");
            return error.InvalidArrayLength;
        }
        if (idx >= arr.items.len) try value.resize_array(host.heap, arr, idx + 1);
        if (common.descriptor_is_accessor(dd)) {
            const props = try value.array_props(host.heap, arr);
            const atom = try host.heap.atoms.intern(host.heap.gpa, name);
            return common.validate_and_apply_descriptor(host.heap, props, atom, dd);
        }
        const v = if (dd.has_value) dd.value else Value.undef;
        gc.dup(v);
        const old = arr.items[idx];
        arr.items[idx] = v;
        gc.drop(host.heap, old);
        return true;
    }
    const props = try value.array_props(host.heap, arr);
    const atom = try host.heap.atoms.intern(host.heap.gpa, name);
    return common.validate_and_apply_descriptor(host.heap, props, atom, dd);
}

/// Object.defineProperty(o, key, desc): define `key` as a data property from `desc` (its value
/// plus the writable/enumerable/configurable bits). For a NEW key an unspecified attribute is
/// false; a REDEFINE keeps each unspecified attribute (and value) as it was. Accessor (get/set)
/// descriptors are out of subset.
fn object_define_property(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const o = common.arg_at(args, 0);
    // O must be an object: a primitive is the spec TypeError.
    if (is_primitive(o)) {
        host.throw_error(.type_error, "Object.defineProperty called on non-object");
        return Value.undef;
    }
    // ToPropertyDescriptor: the descriptor must be an object (an array is one too); a primitive
    // descriptor is a TypeError.
    const desc_v = common.arg_at(args, 2);
    if (is_primitive(desc_v)) {
        host.throw_error(.type_error, "Property description must be an object");
        return Value.undef;
    }
    // ToPropertyKey: coerce a non-string key (number/boolean/object via toString...) to its form.
    const ck = (to_property_key(host, common.arg_at(args, 1), true) catch
        return Value.undef) orelse return Value.undef;
    const dd = common.to_property_descriptor(host, desc_v) catch return Value.undef;
    defer common.drop_descriptor(host.heap, dd);
    if (!validate_descriptor(host, dd)) return Value.undef; // staged a TypeError
    if (o.is(.array)) {
        const ok = array_define_property(host, o.as(value.Array), ck, dd) catch
            return Value.undef;
        if (!ok) {
            host.throw_error(.type_error, "Cannot redefine property");
            return Value.undef;
        }
        return object_return_self(args);
    }
    if (o.is(.native)) {
        if (!define_on_native(host, o.as_native(), ck, dd)) {
            host.throw_error(.type_error, "Cannot redefine property");
            return Value.undef;
        }
        return object_return_self(args);
    }
    // The definable property object behind O: a plain object is itself; a function defines on its
    // own-property object (vivified here); any other kind carries no definable named slots in this
    // subset, so it is a no-op.
    const obj: *Object = if (o.is(.object))
        o.as(Object)
    else if (o.is(.closure) or o.is(.promise) or o.is(.coroutine))
        (value.side_props(host.heap, o) catch return Value.undef).?
    else
        return object_return_self(args);
    assert(obj.slots.len >= obj.shape.prop_count);
    const key = ((coerced_key_id(host, ck, true) catch return Value.undef) orelse
        return Value.undef);
    const ok = common.validate_and_apply_descriptor(host.heap, obj, key, dd) catch |err| {
        abstract_ops.throw_if_property_flood(host, err);
        return Value.undef;
    };
    if (!ok) {
        host.throw_error(.type_error, "Cannot redefine property");
        return Value.undef;
    }
    return object_return_self(args);
}

// Object.defineProperty on a NATIVE function: a live override redefines under
// its own flags; a tombstoned or never-registered virtual defines fresh; a
// still-virtual name/length only accepts a descriptor compatible with the
// default virtual shape (then restores it). Reports success; the caller
// throws on false. A non-virtual key on a native is a silent no-op (true).
fn define_on_native(
    host: *Host,
    fn_ptr: value.NativeFn,
    ck: CoercedKey,
    dd: common.DataDescriptor,
) bool {
    assert(!host.pending_set);
    const prop = switch (ck) {
        .id => null,
        .name => |name| gc.Heap.native_prop_from_name(name),
    } orelse return true;
    if (host.heap.native_override(fn_ptr, prop)) |own| {
        return native_define_override(host, fn_ptr, prop, own, dd);
    }
    if (!host.heap.native_prop_present(fn_ptr, prop)) {
        return native_define_override(host, fn_ptr, prop, null, dd);
    }
    if (!native_descriptor_compatible(host, fn_ptr, prop, dd)) return false;
    host.heap.restore_native_prop(fn_ptr, prop);
    return true;
}

// ToPropertyDescriptor's well-formedness checks for the accessor case: a descriptor that
// specifies a `get` or `set` may not also specify `value` or `writable` (the spec's "cannot both
// specify accessors and a value or writable attribute" TypeError), and each `get`/`set` must be
// callable or undefined. Stages the TypeError and returns false on a violation; true when the
// descriptor is well-formed (a pure data descriptor always passes). Mirror this in any other
// defineProperty surface so the two agree.
fn validate_descriptor(host: *Host, dd: common.DataDescriptor) bool {
    return common.validate_property_descriptor(host, dd);
}

fn native_descriptor_compatible(
    host: *Host,
    fn_ptr: value.NativeFn,
    prop: gc.NativeProp,
    dd: common.DataDescriptor,
) bool {
    if (dd.has_get or dd.has_set) return false;
    if (dd.present & value.attr_writable != 0 and dd.flags & value.attr_writable != 0)
        return false;
    if (dd.present & value.attr_enumerable != 0 and dd.flags & value.attr_enumerable != 0)
        return false;
    if (dd.present & value.attr_configurable != 0 and dd.flags & value.attr_configurable == 0)
        return false;
    if (!dd.has_value) return host.heap.native_prop_present(fn_ptr, prop);
    const meta = host.heap.native_metadata(fn_ptr);
    return switch (prop) {
        .length => dd.value.is(.number) and
            dd.value.as_number() == (if (meta) |m| m.length else 0),
        .name => blk: {
            if (!dd.value.is(.string)) break :blk false;
            const want = if (meta) |m| m.name else "";
            break :blk std.mem.eql(u8, dd.value.as(value.String).bytes, want);
        },
    };
}

fn native_override_flags(base: u8, dd: common.DataDescriptor) u8 {
    assert(dd.present & ~value.attr_default == 0);
    return (base & ~dd.present) | dd.flags;
}

fn native_define_override(
    host: *Host,
    fn_ptr: value.NativeFn,
    prop: gc.NativeProp,
    existing: ?gc.NativeOverride,
    dd: common.DataDescriptor,
) bool {
    if (common.descriptor_is_accessor(dd)) return false;
    if (existing) |own| {
        const current_configurable = own.flags & value.attr_configurable != 0;
        if (!current_configurable) {
            if (dd.present & value.attr_configurable != 0 and
                dd.flags & value.attr_configurable != 0) return false;
            if (dd.present & value.attr_enumerable != 0 and
                (dd.flags ^ own.flags) & value.attr_enumerable != 0) return false;
            const current_writable = own.flags & value.attr_writable != 0;
            if (!current_writable) {
                if (dd.present & value.attr_writable != 0 and
                    dd.flags & value.attr_writable != 0) return false;
                if (dd.has_value and !abstract_ops.same_value(dd.value, own.value)) return false;
            }
        }
    }
    const base_flags = if (existing) |own| own.flags else 0;
    const flags = native_override_flags(base_flags, dd);
    const v = if (dd.has_value) dd.value else if (existing) |own| own.value else Value.undef;
    host.heap.set_native_override(fn_ptr, prop, v, flags) catch return false;
    return true;
}

// A fresh property descriptor for the slot value `v` with attribute bits `flags`. An ACCESSOR key
// (attr_accessor: `v` is the Accessor cell) yields {get, set, enumerable, configurable}; a data key
// yields {value, writable, enumerable, configurable}. Returns ref 1; errdefer unwinds on any
// allocation failure (this helper returns an error union, unlike the Value-returning native).
fn object_descriptor_of(host: *Host, v: Value, flags: u8) gc.Error!Value {
    return common.from_property_descriptor(host, v, flags);
}

fn array_descriptor_of(host: *Host, arr: *value.Array, key: CoercedKey) gc.Error!?Value {
    const name = switch (key) {
        .id => |id| {
            const props = arr.props orelse return null;
            const sf = props.shape.find_slot_flags(id) orelse return null;
            assert(sf.slot < props.slots.len);
            return try object_descriptor_of(host, props.slots[sf.slot], sf.flags);
        },
        .name => |n| n,
    };
    if (std.mem.eql(u8, name, "length")) {
        const locked = arr.length_locked or arr.integrity == .frozen;
        return try object_descriptor_of(
            host,
            Value.num(@floatFromInt(arr.items.len)),
            if (locked) 0 else value.attr_writable,
        );
    }
    if (canonical_index(name)) |idx| {
        if (idx >= arr.items.len) return null;
        // A sealed element is no longer configurable, a frozen one no longer writable.
        const flags: u8 = switch (arr.integrity) {
            .none, .no_ext => value.attr_default,
            .sealed => value.attr_writable | value.attr_enumerable,
            .frozen => value.attr_enumerable,
        };
        return try object_descriptor_of(host, arr.items[idx], flags);
    }
    const props = arr.props orelse return null;
    const atom = host.heap.atoms.lookup(name) orelse return null;
    const sf = props.shape.find_slot_flags(atom) orelse return null;
    assert(sf.slot < props.slots.len);
    return try object_descriptor_of(host, props.slots[sf.slot], sf.flags);
}

fn string_descriptor_of(host: *Host, s: *value.String, key: CoercedKey) gc.Error!?Value {
    const name = switch (key) {
        .id => return null, // a string carries no symbol-keyed own properties
        .name => |n| n,
    };
    if (std.mem.eql(u8, name, "length")) {
        return try object_descriptor_of(
            host,
            Value.num(@floatFromInt(s.bytes.len)),
            0,
        );
    }
    if (canonical_index(name)) |idx| {
        if (idx >= s.bytes.len) return null;
        const ch = try value.new_string(host.heap, s.bytes[idx .. idx + 1]);
        defer gc.drop(host.heap, Value.ref(ch));
        return try object_descriptor_of(host, Value.ref(ch), value.attr_enumerable);
    }
    return null;
}

fn set_descriptor_value(host: *Host, out: *Object, key: u32, desc: Value) gc.Error!void {
    out.set(host.heap, key, desc) catch |e| {
        gc.drop(host.heap, desc);
        return e;
    };
}

fn string_own_descriptors(host: *Host, s: *value.String) Value {
    const out = value.new_object(host.heap) catch return Value.undef;
    if (s.bytes.len + 1 > limits.property_count_max) {
        gc.drop(host.heap, Value.ref(out));
        return Value.undef;
    }
    var buf: [20]u8 = undefined;
    for (s.bytes, 0..) |_, i| {
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch {
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
        const key = host.heap.atoms.intern(host.heap.gpa, name) catch {
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
        const desc = string_descriptor_of(host, s, .{ .name = name }) catch {
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
        set_descriptor_value(host, out, key, desc.?) catch {
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
    }
    const len_key = host.heap.atoms.intern(host.heap.gpa, "length") catch {
        gc.drop(host.heap, Value.ref(out));
        return Value.undef;
    };
    const len_desc = string_descriptor_of(host, s, .{ .name = "length" }) catch {
        gc.drop(host.heap, Value.ref(out));
        return Value.undef;
    };
    set_descriptor_value(host, out, len_key, len_desc.?) catch {
        gc.drop(host.heap, Value.ref(out));
        return Value.undef;
    };
    return Value.ref(out);
}

fn native_virtual_descriptor(host: *Host, fn_ptr: value.NativeFn, key: CoercedKey) gc.Error!?Value {
    const name = switch (key) {
        .id => return null,
        .name => |n| n,
    };
    const prop = gc.Heap.native_prop_from_name(name) orelse return null;
    if (host.heap.native_override(fn_ptr, prop)) |own| {
        return try object_descriptor_of(host, own.value, own.flags);
    }
    if (!host.heap.native_prop_present(fn_ptr, prop)) return null;
    if (prop == .length) {
        const meta = host.heap.native_metadata(fn_ptr);
        return try object_descriptor_of(
            host,
            Value.num(if (meta) |m| m.length else 0),
            value.attr_configurable,
        );
    }
    if (prop == .name) {
        const meta = host.heap.native_metadata(fn_ptr);
        const text = if (meta) |m| m.name else "";
        const s = try value.new_string(host.heap, text);
        const desc = object_descriptor_of(host, Value.ref(s), value.attr_configurable) catch |err| {
            gc.drop(host.heap, Value.ref(s));
            return err;
        };
        gc.drop(host.heap, Value.ref(s));
        return desc;
    }
    unreachable;
}

fn native_virtual_descriptors(host: *Host, fn_ptr: value.NativeFn) Value {
    const out = value.new_object(host.heap) catch return Value.undef;
    if (!native_set_descriptor(host, out, fn_ptr, "length")) return Value.undef;
    if (!native_set_descriptor(host, out, fn_ptr, "name")) return Value.undef;
    assert(out.header.ref_count == 1);
    return Value.ref(out);
}

fn native_set_descriptor(host: *Host, out: *Object, fn_ptr: value.NativeFn, name: []const u8) bool {
    const ck: CoercedKey = .{ .name = name };
    const desc = (native_virtual_descriptor(host, fn_ptr, ck) catch {
        gc.drop(host.heap, Value.ref(out));
        return false;
    }) orelse return true;
    const key = host.heap.atoms.intern(host.heap.gpa, name) catch {
        gc.drop(host.heap, desc);
        gc.drop(host.heap, Value.ref(out));
        return false;
    };
    out.set(host.heap, key, desc) catch {
        gc.drop(host.heap, desc);
        gc.drop(host.heap, Value.ref(out));
        return false;
    };
    return true;
}

/// Object.getOwnPropertyDescriptor(o, key): for an own data property, a fresh descriptor
/// {value, writable, enumerable, configurable} reporting the key's real attribute bits;
/// undefined when the key is not an own property.
fn object_get_own_descriptor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const o = common.arg_at(args, 0);
    if (o.is(.nul)) {
        host.throw_error(.type_error, "Object.getOwnPropertyDescriptor called on null");
        return Value.undef;
    }
    // An `undefined` receiver is the spec ToObject TypeError, but it is ALSO how this subset
    // spells top-level `this` (no global object exists, so `this` is undefined). Reporting "no
    // such own property" (undefined) rather than throwing keeps
    // Object.getOwnPropertyDescriptor(this, k) working at top level; once a global object lands,
    // this should rejoin the null branch and throw. A primitive likewise boxes to a wrapper with
    // no readable own DATA property here (string index slots are unmodelled): undefined.
    // ToPropertyKey: coerce a non-string key (object via toString...) to its string form.
    const ck = (to_property_key(host, common.arg_at(args, 1), false) catch
        return Value.undef) orelse return Value.undef;
    if (o.is(.array)) {
        const desc = array_descriptor_of(host, o.as(value.Array), ck) catch return Value.undef;
        return desc orelse Value.undef;
    }
    if (o.is(.string)) {
        const desc = string_descriptor_of(host, o.as(value.String), ck) catch return Value.undef;
        return desc orelse Value.undef;
    }
    if (o.is(.native)) {
        const desc = native_virtual_descriptor(host, o.as_native(), ck) catch return Value.undef;
        return desc orelse Value.undef;
    }
    // ToObject for the read: a plain object reads its own slots, a function its own-property
    // object; a primitive (or undefined top-level `this`) has no readable own data property here.
    const obj = reflect_object_v(host, o) orelse return Value.undef;
    const key = (coerced_key_id(host, ck, false) catch return Value.undef) orelse
        return Value.undef;
    const sf = obj.shape.find_slot_flags(key) orelse return Value.undef;
    assert(sf.slot < obj.slots.len);
    return object_descriptor_of(host, obj.slots[sf.slot], sf.flags) catch Value.undef;
}

/// Object.getOwnPropertyDescriptors(o): a fresh object mapping each own key (enumerable or not)
/// to its data descriptor {value, writable, enumerable, configurable} reporting the key's real
/// attribute bits, mirroring the single getOwnPropertyDescriptor per key. A non-object yields a
/// fresh empty object.
fn object_get_own_descriptors(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const a0 = common.arg_at(args, 0);
    if (a0.is(.undef) or a0.is(.nul)) {
        host.throw_error(
            .type_error,
            "Object.getOwnPropertyDescriptors called on null or undefined",
        );
        return Value.undef;
    }
    if (a0.is(.string)) return string_own_descriptors(host, a0.as(value.String));
    if (a0.is(.native)) return native_virtual_descriptors(host, a0.as_native());
    if (!a0.is(.object)) {
        const empty = value.new_object(host.heap) catch return Value.undef;
        return Value.ref(empty);
    }
    const obj = a0.as(Object);
    const out = value.new_object(host.heap) catch return Value.undef;
    const n = obj.shape.prop_count;
    if (n == 0) {
        assert(out.header.ref_count == 1);
        return Value.ref(out);
    }
    assert(n <= limits.property_count_max);
    assert(obj.slots.len >= n);
    const scratch = host.arena.alloc(u32, n) catch {
        gc.drop(host.heap, Value.ref(out));
        return Value.undef;
    };
    const raw = value.own_atoms(obj, scratch);
    const atoms = scratch[0..strip_internal_atoms(host, scratch[0..raw])];
    object_order_keys(host, atoms);
    for (atoms) |a| {
        const sf = obj.shape.find_slot_flags(a).?;
        // A fresh descriptor (ref 1) whose ref transfers into `out`'s slot via set.
        const desc = object_descriptor_of(host, obj.slots[sf.slot], sf.flags) catch {
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
        out.set(host.heap, a, desc) catch {
            gc.drop(host.heap, desc);
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
    }
    assert(out.header.ref_count == 1);
    return Value.ref(out);
}

/// Object.hasOwn(o, key): true iff `o` has `key` as an OWN property (the static form of
/// Object.prototype.hasOwnProperty). A non-object receiver or non-string key is false; the key
/// is looked up (not interned), since a never-seen key is a property of no object and an
/// adversarial computed key must not grow the atom table.
fn object_has_own_static(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const o = common.arg_at(args, 0);
    // ToObject(O): null/undefined throw; a primitive boxes to a wrapper with no own key here.
    if (o.is(.undef) or o.is(.nul)) {
        host.throw_error(.type_error, "Object.hasOwn called on null or undefined");
        return Value.undef;
    }
    // ToPropertyKey: coerce a non-string key (object via toString...); looked up, never interned.
    const ck = (to_property_key(host, common.arg_at(args, 1), false) catch
        return Value.from_bool(false)) orelse return Value.from_bool(false);
    if (o.is(.array)) return Value.from_bool(array_has_own_key(host, o.as(value.Array), ck));
    if (o.is(.native)) return Value.from_bool(native_virtual_key(host, o.as_native(), ck));
    const obj = reflect_object_v(host, o) orelse return Value.from_bool(false);
    const key = (coerced_key_id(host, ck, false) catch
        return Value.from_bool(false)) orelse return Value.from_bool(false);
    return Value.from_bool(obj.shape.find_slot(key) != null);
}

/// Object.preventExtensions(o): mark `o` non-extensible so its set_prop add path rejects every
/// NEW key (existing keys still update), then return o. A non-object passes through unchanged.
fn object_prevent_extensions(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len >= 1 and args[0].is(.object)) args[0].as(Object).extensible = false;
    if (args.len >= 1 and args[0].is(.array)) _ = lock_array(host, args[0].as(value.Array), .no_ext);
    if (args.len >= 1 and is_side_object(args[0]) and !lock_side_object(host, args[0], .no_ext, "Cannot prevent extensions")) return Value.undef;
    return object_return_self(args);
}

// A function, promise or generator: its own keys live in a props object (value.side_props).
fn is_side_object(v: Value) bool {
    return v.is(.closure) or v.is(.promise) or v.is(.coroutine);
}

// The props object a function, promise or generator locks for preventExtensions, seal and
// freeze, made on demand; a function's carries its length, name and prototype first, so they
// lock with the rest.
fn integrity_props(host: *Host, v: Value) gc.Error!*Object {
    assert(is_side_object(v));
    if (v.is(.closure)) _ = try value.closure_prototype(host.heap, v.as(value.Closure));
    return (try value.side_props(host.heap, v)).?;
}

// Lock a function's, promise's or generator's own keys to `level`; false with the TypeError
// staged when a key would not lock, or on OOM.
fn lock_side_object(host: *Host, v: Value, level: value.Integrity, what: []const u8) bool {
    const props = integrity_props(host, v) catch return false;
    if (level == .no_ext) {
        props.extensible = false;
        return true;
    }
    const ok = set_integrity_level(host, props, level == .frozen) catch return false;
    if (!ok and !host.pending_set) host.throw_error(.type_error, what);
    return ok;
}

// TestIntegrityLevel for a function, promise or generator: none of them starts locked, so
// one with no props object yet is extensible.
fn side_object_at_level(v: Value, level: value.Integrity) bool {
    const props = value.side_props_peek(v) orelse return false;
    if (props.extensible) return false;
    return switch (level) {
        .none, .no_ext => true,
        .sealed => all_keys_locked(props, false),
        .frozen => all_keys_locked(props, true),
    };
}

// Raise an array's integrity level (never lower it), its named keys with it. False (with the
// error staged) when locking the named keys failed.
fn lock_array(host: *Host, arr: *value.Array, level: value.Integrity) bool {
    if (!arr.integrity.at_least(level)) arr.integrity = level;
    if (arr.props) |props| {
        props.extensible = false;
        if (level != .no_ext) {
            const ok = set_integrity_level(host, props, level == .frozen) catch return false;
            if (!ok) return false;
        }
    }
    return true;
}

// TestIntegrityLevel for an array: its own level, and its named keys locked to match.
fn array_at_level(arr: *const value.Array, level: value.Integrity) bool {
    if (!arr.integrity.at_least(level)) return false;
    const props = arr.props orelse return true;
    return level == .no_ext or all_keys_locked(props, level == .frozen);
}

/// Object.isExtensible(o): the object's extensible bit. A non-object is not extensible (false),
/// matching the spec's ES2015+ behaviour for a primitive argument.
fn object_is_extensible(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    const a = common.arg_at(args, 0);
    if (a.is(.array)) return Value.from_bool(a.as(value.Array).integrity == .none);
    // A function, promise or generator keeps the bit on its props object (extensible until one
    // is made and locked).
    if (is_side_object(a)) return Value.from_bool(!side_object_at_level(a, .no_ext));
    if (!a.is(.object)) return Value.from_bool(false);
    return Value.from_bool(a.as(Object).extensible);
}

/// Object.getOwnPropertySymbols(o): the own symbol-keyed property names of `o`. Property keys
/// are string atoms in this subset, so NO object ever carries a symbol key, and the answer is
/// always a fresh empty array (spec-correct here, not backed by stored symbol keys). A non-object
/// yields an empty array too (the spec ToObject of a primitive likewise has no symbol keys).
fn object_get_own_symbols(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return object_empty_array(host.heap);
}

fn define_accessor(
    heap: *gc.Heap,
    obj: *Object,
    name: []const u8,
    get: Value,
    set: Value,
) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    const acc = value.new_accessor(heap, get, set) catch |e| {
        gc.drop(heap, get);
        gc.drop(heap, set);
        return e;
    };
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

fn set_integrity_level(host: *Host, obj: *Object, freeze: bool) gc.Error!bool {
    const n = obj.shape.prop_count;
    assert(n <= limits.property_count_max);
    assert(obj.slots.len >= n);
    if (n == 0) {
        obj.extensible = false;
        return true;
    }
    const keys = try host.arena.alloc(u32, n);
    const flags = try host.arena.alloc(u8, n);
    _ = value.own_atoms_flags(obj, keys, flags);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var dd = common.DataDescriptor{
            .has_value = false,
            .value = Value.undef,
            .present = value.attr_configurable,
            .flags = 0,
        };
        if (freeze and flags[i] & value.attr_accessor == 0) {
            dd.present |= value.attr_writable;
        }
        if (!try common.validate_and_apply_descriptor(host.heap, obj, keys[i], dd)) return false;
    }
    obj.extensible = false;
    return true;
}

/// Object.seal(o): SetIntegrityLevel(sealed) clears every own key's configurable bit and marks
/// `o` non-extensible (rejecting new keys), then returns o. A non-object passes through unchanged
/// (the spec's pass-through since ES2015).
fn object_seal(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len >= 1 and args[0].is(.object)) {
        const o = args[0].as(Object);
        const ok = set_integrity_level(host, o, false) catch return Value.undef;
        if (!ok) {
            host.throw_error(.type_error, "Cannot seal object");
            return Value.undef;
        }
    }
    if (args.len >= 1 and args[0].is(.array) and !lock_array(host, args[0].as(value.Array), .sealed)) {
        if (!host.pending_set) host.throw_error(.type_error, "Cannot seal object");
        return Value.undef;
    }
    if (args.len >= 1 and is_side_object(args[0]) and !lock_side_object(host, args[0], .sealed, "Cannot seal object")) return Value.undef;
    return object_return_self(args);
}

/// Object.freeze(o): SetIntegrityLevel(frozen) clears every own key's writable AND configurable
/// bit and marks `o` non-extensible, then returns o. A non-object passes through unchanged.
fn object_freeze(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len >= 1 and args[0].is(.object)) {
        const o = args[0].as(Object);
        const ok = set_integrity_level(host, o, true) catch return Value.undef;
        if (!ok) {
            host.throw_error(.type_error, "Cannot freeze object");
            return Value.undef;
        }
    }
    if (args.len >= 1 and args[0].is(.array) and !lock_array(host, args[0].as(value.Array), .frozen)) {
        if (!host.pending_set) host.throw_error(.type_error, "Cannot freeze object");
        return Value.undef;
    }
    if (args.len >= 1 and is_side_object(args[0]) and !lock_side_object(host, args[0], .frozen, "Cannot freeze object")) return Value.undef;
    return object_return_self(args);
}

// Is every own key of `o` non-configurable (and, when `also_non_writable`, non-writable)? The
// per-key half of TestIntegrityLevel, an alloc-free walk of the shape chain. Vacuously true for
// an object with no own keys.
fn all_keys_locked(o: *const Object, also_non_writable: bool) bool {
    if (o.shape.dict) |dk| {
        for (dk.flags.items) |f| {
            if (f & value.attr_configurable != 0) return false;
            if (also_non_writable and f & value.attr_writable != 0) return false;
        }
        return true;
    }
    var cur: ?*const value.Shape = o.shape;
    var depth: u32 = 0;
    while (cur) |s| : (cur = s.parent) {
        if (s.parent == null) break; // the root carries no key
        assert(depth < limits.shape_depth_max);
        depth += 1;
        if (s.key_flags & value.attr_configurable != 0) return false;
        if (also_non_writable and s.key_flags & value.attr_writable != 0) return false;
    }
    return true;
}

/// Object.isSealed(o): TestIntegrityLevel(sealed). A non-object is sealed (true) - a primitive
/// has no own properties to reconfigure. An object is sealed iff it is non-extensible and every
/// own key is non-configurable (an empty non-extensible object is vacuously sealed).
fn object_is_sealed(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    const a = common.arg_at(args, 0);
    if (a.is(.array)) return Value.from_bool(array_at_level(a.as(value.Array), .sealed));
    if (is_side_object(a)) return Value.from_bool(side_object_at_level(a, .sealed));
    if (!a.is(.object)) return Value.from_bool(true);
    const o = a.as(Object);
    return Value.from_bool(!o.extensible and all_keys_locked(o, false));
}

/// Object.isFrozen(o): TestIntegrityLevel(frozen). A non-object is frozen (true). An object is
/// frozen iff it is non-extensible and every own key is non-configurable AND non-writable (an
/// empty non-extensible object is vacuously frozen).
fn object_is_frozen(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    const a = common.arg_at(args, 0);
    if (a.is(.array)) return Value.from_bool(array_at_level(a.as(value.Array), .frozen));
    if (is_side_object(a)) return Value.from_bool(side_object_at_level(a, .frozen));
    if (!a.is(.object)) return Value.from_bool(true);
    const o = a.as(Object);
    return Value.from_bool(!o.extensible and all_keys_locked(o, true));
}

// SameValue(a, b): like `===`, except NaN equals NaN and +0 does NOT equal -0. Pure.
fn same_value(a: Value, b: Value) bool {
    return abstract_ops.same_value(a, b); // sec.7.2.10, the shared definition
}

/// Object.is(a, b): the SameValue comparison (=== plus NaN===NaN and +0!==-0).
fn object_is(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    return Value.from_bool(same_value(common.arg_at(args, 0), common.arg_at(args, 1)));
}

fn entry_index_value(host: *Host, entry: Value, index: u8) ?Value {
    if (value.is_primitive(entry)) {
        host.throw_error(.type_error, "Object.fromEntries iterator value is not an object");
        return null;
    }
    if (entry.is(.array)) {
        const items = entry.as(value.Array).items;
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

fn add_from_entry(host: *Host, obj: *Object, entry: Value) bool {
    const keyv = entry_index_value(host, entry, 0) orelse return false;
    defer gc.drop(host.heap, keyv);
    const valv = entry_index_value(host, entry, 1) orelse return false;
    defer gc.drop(host.heap, valv);
    const ck = (to_property_key(host, keyv, true) catch return false) orelse return false;
    const key = ((coerced_key_id(host, ck, true) catch return false) orelse return false);
    gc.dup(valv); // the object's slot owns its own ref; set transfers it in
    obj.set(host.heap, key, valv) catch {
        gc.drop(host.heap, valv);
        return false;
    };
    return true;
}

fn add_array_entries(host: *Host, obj: *Object, entries: *value.Array) bool {
    for (entries.items) |entry| {
        if (!add_from_entry(host, obj, entry)) return false;
    }
    return true;
}

fn close_entries_iterator(host: *Host, iter: *const abstract_ops.IteratorRecord) void {
    abstract_ops.iterator_close_abrupt(host, iter);
}

fn object_from_entries(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arg = common.arg_at(args, 0);
    // GetIterator(iterable): a null/undefined source throws (so does `fromEntries()` with no arg).
    if (arg.is(.undef) or arg.is(.nul)) {
        host.throw_error(.type_error, "Object.fromEntries called on null or undefined");
        return Value.undef;
    }
    const obj = value.new_object(host.heap) catch return Value.undef;
    if (abstract_ops.get_iterator(host, arg)) |maybe_iter| {
        if (maybe_iter) |iter_record| {
            var iter = iter_record;
            defer iter.deinit(host.heap);
            var i: usize = 0;
            while (i < limits.array_len_max) : (i += 1) {
                const maybe_entry = abstract_ops.iterator_next_value(host, &iter) catch {
                    close_entries_iterator(host, &iter);
                    gc.drop(host.heap, Value.ref(obj));
                    return Value.undef;
                };
                const entry = maybe_entry orelse {
                    assert(obj.header.ref_count == 1);
                    return Value.ref(obj);
                };
                if (!add_from_entry(host, obj, entry)) {
                    gc.drop(host.heap, entry);
                    close_entries_iterator(host, &iter);
                    gc.drop(host.heap, Value.ref(obj));
                    return Value.undef;
                }
                gc.drop(host.heap, entry);
            }
            close_entries_iterator(host, &iter);
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        }
    } else |_| {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    }
    if (arg.is(.array)) {
        if (!add_array_entries(host, obj, arg.as(value.Array))) {
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        }
    } else {
        host.throw_error(.type_error, "Object.fromEntries source is not iterable");
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    }
    assert(obj.header.ref_count == 1);
    return Value.ref(obj);
}

/// Object.defineProperties(o, descs): apply each own property of `descs` to `o` as a data
/// descriptor (only the `value` is honored - attributes are not modelled), then return o.
fn object_define_properties(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const o = common.arg_at(args, 0);
    // O must be an object: a primitive is the spec TypeError.
    if (is_primitive(o)) {
        host.throw_error(.type_error, "Object.defineProperties called on non-object");
        return Value.undef;
    }
    // ToObject(Properties): null/undefined throw; a non-object, non-null map has no own keys.
    const props = common.arg_at(args, 1);
    if (props.is(.undef) or props.is(.nul)) {
        host.throw_error(.type_error, "Cannot convert undefined or null to object");
        return Value.undef;
    }
    const target: Value = if (o.is(.object))
        o
    else if (o.is(.array))
        o
    else if (o.is(.closure) or o.is(.promise) or o.is(.coroutine))
        Value.ref((value.side_props(host.heap, o) catch return Value.undef).?)
    else
        return object_return_self(args);
    if (props.is(.object)) {
        object_define_from(host, target, props.as(Object)) catch return Value.undef;
    }
    return object_return_self(args);
}

// The wrapper constructor that boxes a primitive of kind `k` (ToObject), or null when the kind has
// no boxing wrapper (undefined/null yield a fresh plain object).
fn box_ctor_name(k: value.Kind) ?[]const u8 {
    return switch (k) {
        .boolean => "Boolean",
        .number => "Number",
        .string => "String",
        else => null,
    };
}

// ToObject(v) for a value that is NOT already object-like: box a boolean/number/string primitive
// into its wrapper by invoking the registered Boolean/Number/String [[Construct]] handler (so the
// box has the right brand, prototype, and valueOf), else (undefined/null, or an unregistered
// wrapper) a fresh plain object. The returned value is OWNED (ref 1), or undefined on OOM. `ctx` is
// the *Host pointer the wrapper constructor expects.
fn box_primitive(host: *Host, ctx: *anyopaque, v: Value) Value {
    if (box_ctor_name(v.kind())) |name| {
        if (host.global(name)) |ctor| if (ctor.is(.object)) {
            if (value.object_construct_handler(ctor.as(Object), &host.heap.atoms)) |handler| {
                // The wrapper constructor borrows the primitive and returns a fresh box (ref 1).
                const arg = [_]Value{v};
                const box = handler(ctx, Value.undef, &arg);
                if (!box.is(.undef)) return box;
            }
        };
    }
    const obj = value.new_object(host.heap) catch return Value.undef;
    return Value.ref(obj);
}

/// The callable `Object(x)` handler (ToObject): an object-like argument (object/array/function/...)
/// passes through (a new owned ref); a boolean/number/string primitive boxes into its wrapper;
/// undefined/null (and a primitive whose wrapper is not registered) yield a fresh empty object.
/// Shared by `Object(x)` and `new Object(x)`.
fn js_object(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const a = common.arg_at(args, 0);
    if (!is_primitive(a)) {
        gc.dup(a); // an existing object is returned unchanged; the ref is owned by the caller
        return a;
    }
    return box_primitive(host, ctx, a);
}

fn define_ctor_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

fn define_object_ctor_data(heap: *gc.Heap, obj: *Object) gc.Error!void {
    try define_ctor_data(heap, obj, "length", Value.num(1));
    const name = try value.new_string(heap, "Object");
    define_ctor_data(heap, obj, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
}

fn register_object_static_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&object_is, "is", 2);
    try heap.register_native_meta(&object_from_entries, "fromEntries", 1);
    try heap.register_native_meta(&object_define_properties, "defineProperties", 2);
    try heap.register_native_meta(&object_keys, "keys", 1);
    try heap.register_native_meta(&object_values, "values", 1);
    try heap.register_native_meta(&object_entries, "entries", 1);
    try heap.register_native_meta(&object_assign, "assign", 2);
    try heap.register_native_meta(&object_create, "create", 2);
    try heap.register_native_meta(&object_get_proto, "getPrototypeOf", 1);
    try heap.register_native_meta(&object_set_proto, "setPrototypeOf", 2);
    try heap.register_native_meta(&object_get_own_names, "getOwnPropertyNames", 1);
    try heap.register_native_meta(&object_define_property, "defineProperty", 3);
    try heap.register_native_meta(&object_get_own_descriptor, "getOwnPropertyDescriptor", 2);
    try heap.register_native_meta(&object_get_own_descriptors, "getOwnPropertyDescriptors", 1);
    try heap.register_native_meta(&object_has_own_static, "hasOwn", 2);
    try heap.register_native_meta(&object_prevent_extensions, "preventExtensions", 1);
    try heap.register_native_meta(&object_is_extensible, "isExtensible", 1);
    try heap.register_native_meta(&object_get_own_symbols, "getOwnPropertySymbols", 1);
    try heap.register_native_meta(&object_seal, "seal", 1);
    try heap.register_native_meta(&object_freeze, "freeze", 1);
    try heap.register_native_meta(&object_is_sealed, "isSealed", 1);
    try heap.register_native_meta(&object_is_frozen, "isFrozen", 1);
}

/// Builds the `Object` constructor object on the GC heap: the static reflection methods as
/// natives, plus a `prototype` property that IS the intrinsic Object.prototype (`proto`) and
/// the matching `prototype.constructor === Object` back-link. That back-link forms an
/// Object <-> prototype reference cycle the cycle collector reclaims at teardown.
pub fn build_object(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, obj, fp);
    // The reserved call/construct handlers make `Object(x)` and `new Object(x)` invocable
    // (both dispatch to ToObject); they read as no ordinary property since the lexer cannot
    // produce a leading-NUL key.
    try obj.set_named(heap, value.call_handler_key, Value.from_native(&js_object));
    try obj.set_named(heap, value.construct_handler_key, Value.from_native(&js_object));
    try define_object_ctor_data(heap, obj);
    try register_object_static_meta(heap);
    try obj.set_named(heap, "is", Value.from_native(&object_is));
    try obj.set_named(heap, "fromEntries", Value.from_native(&object_from_entries));
    try obj.set_named(heap, "defineProperties", Value.from_native(&object_define_properties));
    try obj.set_named(heap, "keys", Value.from_native(&object_keys));
    try obj.set_named(heap, "values", Value.from_native(&object_values));
    try obj.set_named(heap, "entries", Value.from_native(&object_entries));
    try obj.set_named(heap, "assign", Value.from_native(&object_assign));
    try obj.set_named(heap, "create", Value.from_native(&object_create));
    try obj.set_named(heap, "getPrototypeOf", Value.from_native(&object_get_proto));
    try obj.set_named(heap, "setPrototypeOf", Value.from_native(&object_set_proto));
    try obj.set_named(heap, "getOwnPropertyNames", Value.from_native(&object_get_own_names));
    try obj.set_named(heap, "defineProperty", Value.from_native(&object_define_property));
    try obj.set_named(
        heap,
        "getOwnPropertyDescriptor",
        Value.from_native(&object_get_own_descriptor),
    );
    try obj.set_named(
        heap,
        "getOwnPropertyDescriptors",
        Value.from_native(&object_get_own_descriptors),
    );
    try obj.set_named(heap, "hasOwn", Value.from_native(&object_has_own_static));
    try obj.set_named(heap, "preventExtensions", Value.from_native(&object_prevent_extensions));
    try obj.set_named(heap, "isExtensible", Value.from_native(&object_is_extensible));
    try obj.set_named(
        heap,
        "getOwnPropertySymbols",
        Value.from_native(&object_get_own_symbols),
    );
    try obj.set_named(heap, "seal", Value.from_native(&object_seal));
    try obj.set_named(heap, "freeze", Value.from_native(&object_freeze));
    try obj.set_named(heap, "isSealed", Value.from_native(&object_is_sealed));
    try obj.set_named(heap, "isFrozen", Value.from_native(&object_is_frozen));
    // `Object.prototype` is a non-writable, non-enumerable, non-configurable data property of the
    // constructor (per spec), so getOwnPropertyDescriptor(Object, "prototype") reports all-false.
    const proto_key = try heap.atoms.intern(heap.gpa, "prototype");
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on the intrinsic
    value.define(heap, obj, proto_key, Value.ref(proto), 0) catch |e| {
        gc.drop(heap, Value.ref(proto)); // the orphaned dup; obj's errdefer drops obj
        return e;
    };
    // The `prototype.constructor` back-link is writable + configurable but NON-enumerable.
    const ctor_key = try heap.atoms.intern(heap.gpa, "constructor");
    gc.dup(Value.ref(obj)); // the back-link's `constructor` slot owns a ref on Object
    value.define(
        heap,
        proto,
        ctor_key,
        Value.ref(obj),
        value.attr_writable | value.attr_configurable,
    ) catch |e| {
        gc.drop(heap, Value.ref(obj));
        return e;
    };
    assert(obj.shape.prop_count == 27);
    return obj;
}

/// Installs the intrinsic `Object.prototype` into heap.kind_proto (which owns the ref). A
/// host that omits this registrar leaves the slot null, so object methods are DCE'd.
pub fn register_object_proto(heap: *gc.Heap) !void {
    host_iface.set_kind_proto(heap, .object, try build_object_proto(heap));
}

/// Registers the `Object` constructor global (keys/values/entries/assign/create/...). Its
/// `.prototype` IS the intrinsic Object.prototype, so register_object_proto must have run
/// first; this builds it if a host omitted it, keeping Object.prototype and `o`'s inherited
/// prototype one identity.
pub fn register_object(globals: *Globals, heap: *gc.Heap) !void {
    const slot = &heap.kind_proto[@intFromEnum(value.Kind.object)];
    if (slot.* == null) try register_object_proto(heap);
    const proto = slot.* orelse unreachable;
    const obj = try build_object(heap, proto);
    try host_iface.define_global(globals, heap, "Object", Value.ref(obj));
}

test "build_object frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must
    // unwind to no live user object, and on success the Object <-> prototype.constructor
    // cycle (rooted only through kind_proto) must be reclaimed by heap.deinit's collection -
    // every case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 200) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_object_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize); // the teardown must not hit the OOM
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        // The kind table owns the intrinsic proto's ref (as register_object wires it).
        heap.kind_proto[@intFromEnum(value.Kind.object)] = proto;
        const built = build_object(&heap, proto);
        // The build is over; let the teardown (kind_proto drop + cycle collection) allocate
        // freely. A leak from the build itself still trips heap.deinit's live_count assert.
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Object root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
    }
}

test "engine: the Object constructor global - reflection, prototype, and cycle teardown" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    var engine = try engine_mod.Engine.init(ta);
    defer engine.deinit(); // asserts the Object <-> prototype constructor cycle is reclaimed
    try engine_mod.register_std(&engine);
    try engine.run("typeof Object;");
    try std.testing.expectEqualStrings("function", engine.completion().as(value.String).bytes);
    try engine.run("Object.name;");
    try std.testing.expectEqualStrings("Object", engine.completion().as(value.String).bytes);
    try engine.run("Object.length;");
    try std.testing.expectEqual(@as(f64, 1), engine.completion().as_number());
    try engine.run("Object.getPrototypeOf(Object) === Function.prototype;");
    try std.testing.expect(engine.completion().as_bool());
    // keys/values/entries enumerate own enumerable props in insertion order.
    try engine.run("JSON.stringify(Object.keys({a:1,b:2,c:3}));");
    const keys = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("[\"a\",\"b\",\"c\"]", keys);
    try engine.run("JSON.stringify(Object.values({a:1,b:2}));");
    try std.testing.expectEqualStrings("[1,2]", engine.completion().as(value.String).bytes);
    try engine.run("JSON.stringify(Object.entries({a:1,b:2}));");
    const entries = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("[[\"a\",1],[\"b\",2]]", entries);
    // assign copies own enumerable props left-to-right; subsequent sources win.
    try engine.run("JSON.stringify(Object.assign({}, {a:1}, {a:9, b:2}));");
    const merged = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("{\"a\":9,\"b\":2}", merged);
    // create sets the prototype; getPrototypeOf reads it back by identity.
    try engine.run("var p = {tag: 7}; Object.getPrototypeOf(Object.create(p)) === p;");
    try std.testing.expect(engine.completion().as_bool());
    // a created object inherits through its prototype but reports only OWN keys.
    try engine.run("var pp = {inh: 1}; var ch = Object.create(pp); ch.own = 2; ch.inh;");
    try std.testing.expectEqual(@as(f64, 1), engine.completion().as_number());
    try engine.run("JSON.stringify(Object.keys(ch));");
    try std.testing.expectEqualStrings("[\"own\"]", engine.completion().as(value.String).bytes);
    // defineProperty stores the data value; getOwnPropertyDescriptor reads it back.
    try engine.run("var o = {}; Object.defineProperty(o, \"x\", {value: 42}); o.x;");
    try std.testing.expectEqual(@as(f64, 42), engine.completion().as_number());
    try engine.run("Object.getOwnPropertyDescriptor({a: 5}, \"a\").value;");
    try std.testing.expectEqual(@as(f64, 5), engine.completion().as_number());
    // a missing own property has no descriptor.
    try engine.run("Object.getOwnPropertyDescriptor({a: 5}, \"z\");");
    try std.testing.expect(engine.completion().is(.undef));
    // Object.prototype.constructor === Object (the back-link identity).
    try engine.run("Object.prototype.constructor === Object;");
    try std.testing.expect(engine.completion().as_bool());
    // setPrototypeOf re-roots but preserves the object's own slots.
    try engine.run("var s = {k: 3}; Object.setPrototypeOf(s, {m: 4}); s.k + s.m;");
    try std.testing.expectEqual(@as(f64, 7), engine.completion().as_number());
    // empty enumeration is an empty array, not undefined.
    try engine.run("JSON.stringify(Object.keys({}));");
    try std.testing.expectEqualStrings("[]", engine.completion().as(value.String).bytes);
}

test "engine: Object prototype methods, key ordering, symbols, and integrity" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    var engine = try engine_mod.Engine.init(ta);
    defer engine.deinit();
    try engine_mod.register_std(&engine);
    const S = struct {
        fn str(e: *engine_mod.Engine) []const u8 {
            return e.completion().as(value.String).bytes;
        }
    };
    // toString/toLocaleString report the builtin tag for the receiver (a plain object here;
    // the non-object tags need Function.prototype.call on a native, which this subset's native
    // values do not yet inherit, so they are exercised by the unit logic only).
    try engine.run("({}).toString();");
    try std.testing.expectEqualStrings("[object Object]", S.str(&engine));
    try engine.run("({}).toLocaleString();");
    try std.testing.expectEqualStrings("[object Object]", S.str(&engine));
    // isPrototypeOf walks the chain, including the intrinsic Object.prototype.
    try engine.run("var p = {}; var c = Object.create(p); p.isPrototypeOf(c);");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.prototype.isPrototypeOf({});");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("({}).isPrototypeOf({});");
    try std.testing.expect(!engine.completion().as_bool());
    // propertyIsEnumerable: own data properties are enumerable; absent keys are not.
    try engine.run("({a: 1}).propertyIsEnumerable('a');");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("({a: 1}).propertyIsEnumerable('z');");
    try std.testing.expect(!engine.completion().as_bool());
    // getOwnPropertySymbols is always empty (property keys are string atoms).
    try engine.run("Object.getOwnPropertySymbols({a: 1}).length;");
    try std.testing.expectEqual(@as(f64, 0), engine.completion().as_number());
    // Integrity on the extensibility model: empty + non-extensible reads sealed/frozen.
    try engine.run("Object.isExtensible(Object.seal({}));");
    try std.testing.expect(!engine.completion().as_bool());
    try engine.run("Object.isFrozen(Object.freeze({}));");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.isFrozen({});");
    try std.testing.expect(!engine.completion().as_bool());
    try engine.run("Object.isSealed(42);");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.isExtensible([]);");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.isFrozen([]);");
    try std.testing.expect(!engine.completion().as_bool());
    // Canonical key order: array-index keys ascending, then string keys in insertion order.
    try engine.run(
        "JSON.stringify(Object.keys(Object.fromEntries(" ++
            "[['2','a'],['0','b'],['10','c'],['1','d'],['x','e']])));",
    );
    try std.testing.expectEqualStrings("[\"0\",\"1\",\"2\",\"10\",\"x\"]", S.str(&engine));
    // Array and string receivers enumerate their indices.
    try engine.run("JSON.stringify(Object.keys([10, 20]));");
    try std.testing.expectEqualStrings("[\"0\",\"1\"]", S.str(&engine));
    try engine.run("JSON.stringify(Object.getOwnPropertyNames([10, 20]));");
    try std.testing.expectEqualStrings("[\"0\",\"1\",\"length\"]", S.str(&engine));
    try engine.run("JSON.stringify(Object.values('abc'));");
    try std.testing.expectEqualStrings("[\"a\",\"b\",\"c\"]", S.str(&engine));
    try engine.run("JSON.stringify(Object.entries('ab'));");
    try std.testing.expectEqualStrings("[[\"0\",\"a\"],[\"1\",\"b\"]]", S.str(&engine));
    // assign copies a string source's chars by index.
    try engine.run("JSON.stringify(Object.assign({}, 'xy'));");
    try std.testing.expectEqualStrings("{\"0\":\"x\",\"1\":\"y\"}", S.str(&engine));
    // getPrototypeOf reports each kind's intrinsic prototype (the ToObject wrapper proto).
    // (The String global is a bare coercion native with no reachable `.prototype` here, so the
    // string case is covered by the unit logic rather than an in-engine identity comparison.)
    try engine.run("Object.getPrototypeOf([]) === Array.prototype;");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.getPrototypeOf(0) === Number.prototype;");
    try std.testing.expect(engine.completion().as_bool());
}

test "property attributes: the defineProperty/freeze/seal battery matches the oracle dual" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // A non-writable, non-enumerable, non-configurable data property and its consequences across
    // the reflection surface, then freeze/seal integrity. Each case ends in a string so both
    // backends' completions compare byte-for-byte and the heap returns to the registered baseline.
    const def = "var o={};Object.defineProperty(o,\"x\"," ++
        "{value:5,writable:false,enumerable:false,configurable:false});";
    const cases = [_][2][]const u8{
        .{ def ++ "String(o.x)", "5" }, // the descriptor value is read back
        .{ def ++ "o.x=9;String(o.x)", "5" }, // a non-writable data key: the write is a no-op
        .{ def ++ "String(Object.keys(o).length)", "0" }, // non-enumerable: keys omits it
        .{ def ++ "String(Object.getOwnPropertyNames(o))", "x" }, // names reports it
        .{ def ++ "var d=Object.getOwnPropertyDescriptor(o,\"x\");" ++
            "String(d.value)+\",\"+String(d.writable)+\",\"+" ++
            "String(d.enumerable)+\",\"+String(d.configurable)", "5,false,false,false" },
        .{ def ++ "String(delete o.x)+\":\"+String(o.x)", "false:5" }, // non-configurable: stays
        // a plain property is writable + enumerable + configurable.
        .{ "var d=Object.getOwnPropertyDescriptor({a:1},\"a\");" ++
            "String(d.writable&&d.enumerable&&d.configurable)", "true" },
        .{ "var o2={a:1};Object.freeze(o2);String(Object.isFrozen(o2))", "true" },
        .{ "var o2={a:1};Object.freeze(o2);o2.a=9;String(o2.a)", "1" }, // frozen: write no-op
        .{ "var o3={a:1};Object.seal(o3);String(Object.isSealed(o3))", "true" },
        .{ "var o3={a:1};Object.seal(o3);String(Object.isFrozen(o3))", "false" }, // stays writable
        .{ "var o3={a:1};Object.seal(o3);o3.a=9;String(o3.a)", "9" }, // sealed: a write still lands
        // JSON.stringify serializes only enumerable own keys.
        .{ "var o={};Object.defineProperty(o,\"x\",{value:5,enumerable:false});" ++
            "o.y=7;JSON.stringify(o)", "{\"y\":7}" },
        // a non-writable inherited data property blocks the set; a writable one shadows.
        .{ "var p={};Object.defineProperty(p,\"x\",{value:1,writable:false});" ++
            "var o=Object.create(p);o.x=2;String(o.x)", "1" },
        .{ "var p={};p.x=1;var o=Object.create(p);o.x=2;String(o.x)+\",\"+String(p.x)", "2,1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object prototype native function metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "Object.prototype.propertyIsEnumerable.name", "propertyIsEnumerable" },
        .{ "String(Object.prototype.propertyIsEnumerable.length)", "1" },
        .{ "String(Object.prototype.toString.name)+':'+" ++
            "String(Object.prototype.toString.length)", "toString:0" },
        .{ "String(Object.prototype.propertyIsEnumerable.hasOwnProperty('length'))", "true" },
        .{ "String(Object.hasOwn(Object.prototype.propertyIsEnumerable,'length'))", "true" },
        .{ "String(Object.prototype.propertyIsEnumerable." ++
            "propertyIsEnumerable('length'))", "false" },
        .{ "String('length' in Object.prototype.propertyIsEnumerable)+':'+String(" ++
            "'name' in Object.prototype.propertyIsEnumerable)", "true:true" },
        .{ "String('call' in Object.prototype.propertyIsEnumerable)", "true" },
        .{ "String(Symbol.hasInstance in Object.prototype.propertyIsEnumerable)", "true" },
        .{ "String(Object.keys(Object.prototype.propertyIsEnumerable).length)", "0" },
        .{ "String(Object.getOwnPropertyNames(" ++
            "Object.prototype.propertyIsEnumerable))", "length,name" },
        .{ "var d=Object.getOwnPropertyDescriptor(" ++
            "Object.prototype.propertyIsEnumerable,'length');" ++
            "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+String(" ++
            "d.configurable)", "1:false:false:true" },
        .{ "var d=Object.getOwnPropertyDescriptor(" ++
            "Object.prototype.propertyIsEnumerable,'name');" ++
            "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+String(" ++
            "d.configurable)", "propertyIsEnumerable:false:false:true" },
        .{ "var ds=Object.getOwnPropertyDescriptors(Object.prototype.propertyIsEnumerable);" ++
            "String(ds.length.value)+':'+String(ds.name.value)", "1:propertyIsEnumerable" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object static native function metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "Object.assign.name+':'+String(Object.assign.length)", "assign:2" },
        .{ "Object.values.name+':'+String(Object.values.length)", "values:1" },
        .{ "Object.defineProperty.name+':'+String(" ++
            "Object.defineProperty.length)", "defineProperty:3" },
        .{ "String(Object.hasOwn(Object.assign,'length'))+':'+String(" ++
            "Object.assign.propertyIsEnumerable('length'))", "true:false" },
        .{ "String('call' in Object.assign)+':'+String(" ++
            "Symbol.hasInstance in Object.assign)", "true:true" },
        .{ "String(Object.getOwnPropertyNames(Object.assign))", "length,name" },
        .{ "var d=Object.getOwnPropertyDescriptor(Object.assign,'length');" ++
            "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+String(" ++
            "d.configurable)", "2:false:false:true" },
        .{ "delete Object.assign.length;String(Object.hasOwn(" ++
            "Object.assign,'length'))+':'+String(" ++
            "Object.assign.length)", "false:undefined" },
        .{ "delete Object.assign.length;Object.defineProperty(Object.assign,'length',{value:2});" ++
            "String(Object.hasOwn(Object.assign,'length'))+':'+String(" ++
            "Object.assign.length)", "true:2" },
        .{ "var ok=false;try{Object.defineProperty(Object.assign,'length',{" ++
            "configurable:false})}catch(e){ok=e instanceof TypeError}String(ok)", "true" },
        .{ "delete Object.assign.name;Object.defineProperty(Object.assign,'name',{" ++
            "value:'assign',configurable:true});Object.assign.name", "assign" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object.prototype Annex B accessor helpers match both backends" {
    const engine_mod = @import("../engine.zig");
    const build_options = @import("build_options");
    const ta = std.testing.allocator;
    const T = struct {
        fn expect(src: []const u8, want: []const u8) !void {
            var oracle = try engine_mod.Engine.init(ta);
            defer oracle.deinit();
            try engine_mod.register_std(&oracle);
            if (build_options.register_vm) {
                try oracle.run_register(src);
            } else {
                try oracle.run_script(src);
            }
            var reg = try engine_mod.Engine.init(ta);
            defer reg.deinit();
            try engine_mod.register_std(&reg);
            try reg.run_register(src);
            try std.testing.expectEqualStrings(
                oracle.completion().as(value.String).bytes,
                reg.completion().as(value.String).bytes,
            );
            try std.testing.expectEqualStrings(want, reg.completion().as(value.String).bytes);
        }
    };
    const cases = [_][2][]const u8{
        .{
            "var o={};o.__defineGetter__('x',function(){return 7;});String(o.x)",
            "7",
        },
        .{
            "var o={v:1};o.__defineSetter__('x',function(n){this.v=n;});o.x=9;String(o.v)",
            "9",
        },
        .{
            "var o={};function g(){return 1;}o.__defineGetter__('x',g);" ++
                "String(o.__lookupGetter__('x')===g)",
            "true",
        },
        .{
            "function f(){} Object.prototype.__defineGetter__.call(f,'x'," ++
                "function(){return 3;});String(f.x)",
            "3",
        },
        .{
            "function g(){return 4;}Object.defineProperty(Function.prototype,'q'," ++
                "{get:g,configurable:true});" ++
                "String(Object.prototype.__lookupGetter__.call(function(){},'q')===g)",
            "true",
        },
        .{
            "var p={};function s(v){}p.__defineSetter__('x',s);" ++
                "var o=Object.create(p);String(o.__lookupSetter__('x')===s)",
            "true",
        },
        .{
            "var o={x:1};String(o.__lookupGetter__('x'))",
            "undefined",
        },
        .{
            "var r='';try{({}).__defineGetter__('x', 1)}catch(e){r=e.name}r",
            "TypeError",
        },
    };
    for (cases) |c| try T.expect(c[0], c[1]);
}

test "Object statics throw a catchable TypeError where the spec demands one (both backends)" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Each snippet must raise a TypeError the VM re-raises as a catchable JS exception (the
    // host.throw_error channel). The wrapper records whether the staged throw is an `instanceof
    // TypeError`, so the completion is "true" iff the right error reached the catch on BOTH
    // backends byte-for-byte. A non-throwing native would leave ok false and fail the case.
    const W = struct {
        fn wrap(comptime body: []const u8) []const u8 {
            return "var ok=false;try{" ++ body ++
                ";}catch(e){ok=(e instanceof TypeError);}String(ok)";
        }
    };
    const throwers = [_][]const u8{
        W.wrap("Object.keys(null)"),
        W.wrap("Object.keys(undefined)"),
        W.wrap("Object.values(null)"),
        W.wrap("Object.entries(undefined)"),
        W.wrap("Object.getOwnPropertyNames(null)"),
        W.wrap("Object.getOwnPropertyDescriptors(undefined)"),
        W.wrap("Object.getPrototypeOf(null)"),
        W.wrap("Object.getOwnPropertyDescriptor(null,'x')"),
        W.wrap("Object.assign(null,{a:1})"),
        W.wrap("Object.create(5)"), // a primitive prototype
        W.wrap("Object.defineProperty(5,'x',{value:1})"), // a primitive target
        W.wrap("Object.defineProperty({},'x',5)"), // a primitive descriptor
        W.wrap("Object.defineProperties(5,{})"), // a primitive target
        W.wrap("Object.setPrototypeOf(null,{})"), // null receiver (RequireObjectCoercible)
        W.wrap("Object.setPrototypeOf({},1)"), // a non-object, non-null prototype
        W.wrap("Object.setPrototypeOf({})"), // a missing (undefined) prototype
        // a non-configurable, non-writable data key cannot be redefined with a new value.
        W.wrap("var o={};Object.defineProperty(o,'x',{value:1});" ++
            "Object.defineProperty(o,'x',{value:2})"),
    };
    for (throwers) |src| try engine_mod.expect_str_method(ta, src, "true");

    // Cases that must NOT throw: a redefine that changes nothing, key coercion to a string, and a
    // primitive receiver that ToObject merely coerces (keys/values of a number -> empty).
    const ok_cases = [_][2][]const u8{
        .{ "var o={};Object.defineProperty(o,'x',{value:1});" ++
            "Object.defineProperty(o,'x',{value:1});String(o.x)", "1" },
        // a NUMBER key coerces to its string form for the lookup ("1" own property).
        .{ "String(Object.getOwnPropertyDescriptor({\"1\":7},1).value)", "7" },
        .{ "String(Object.keys(42).length)", "0" }, // a primitive coerces, does not throw
        .{ "var o={a:1};String(Object.hasOwn(o,'a'))+String(Object.hasOwn(o,'b'))", "truefalse" },
    };
    for (ok_cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "ToPropertyDescriptor reads descriptor fields in spec order" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const src =
        "(function(){var log='';var d={};" ++
        "Object.defineProperty(d,'enumerable',{get:function(){log=log+'e';return true;}});" ++
        "Object.defineProperty(d,'configurable',{get:function(){log=log+'c';return true;}});" ++
        "Object.defineProperty(d,'value',{get:function(){log=log+'v';return 3;}});" ++
        "Object.defineProperty(d,'writable',{get:function(){log=log+'w';return true;}});" ++
        "var o={};Object.defineProperty(o,'x',d);return log+String(o.x);})()";
    try engine_mod.expect_str_method(ta, src, "ecvw3");
}

test "ToPropertyDescriptor reads function descriptor objects" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "(function(){Function.prototype.configurable=true;" ++
                "function d(){} d.value=3; var o={};Object.defineProperty(o,'x',d);" ++
                "var r=String(o.x)+':'+String(delete o.x);" ++
                "delete Function.prototype.configurable;return r;})()",
            "3:true",
        },
        .{
            "(function(){Function.prototype.set=function(v){this.hit=v};" ++
                "function d(){} var o={};Object.defineProperty(o,'x',d);o.x=8;" ++
                "var r=String(o.hit);delete Function.prototype.set;return r;})()",
            "8",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object.defineProperty handles array length and index storage" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var a=[0,1];Object.defineProperty(a,'length',{value:3});String(a.length)",
            "3",
        },
        .{
            "var a=[0,1];Object.defineProperty(a,'length',{value:1});" ++
                "String(a.length)+':'+String(a.hasOwnProperty('1'))",
            "1:false",
        },
        .{
            "var a=[];Object.defineProperty(a,'1',{value:7});" ++
                "String(a.length)+':'+String(a[1])+':'+String(Object.hasOwn(a,'1'))",
            "2:7:true",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object.defineProperties handles array length and index storage" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var a=[0,1];Object.defineProperties(a,{length:{value:1}});" ++
                "String(a.length)+':'+String(a.hasOwnProperty('1'))",
            "1:false",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object.getOwnPropertyDescriptor reports array storage" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var d=Object.getOwnPropertyDescriptor([1,2],'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)",
            "2:true:false",
        },
        .{
            "var d=Object.getOwnPropertyDescriptor([4],'0');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+" ++
                "':'+String(d.configurable)",
            "4:true:true:true",
        },
        .{
            "var a=[];Object.defineProperty(a,'x',{value:5,enumerable:false});" ++
                "var d=Object.getOwnPropertyDescriptor(a,'x');" ++
                "String(d.value)+':'+String(d.enumerable)",
            "5:false",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object.getOwnPropertyDescriptor reports string exotic storage" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var d=Object.getOwnPropertyDescriptor('foo','0');" ++
                "d.value+':'+String(d.writable)+':'+String(d.enumerable)+" ++
                "':'+String(d.configurable)",
            "f:false:true:false",
        },
        .{
            "var d=Object.getOwnPropertyDescriptor('foo','length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+" ++
                "':'+String(d.configurable)",
            "3:false:false:false",
        },
        .{
            "var d=Object.getOwnPropertyDescriptor(new String('abc'),'length');" ++
                "String(d.writable)+':'+String(d.enumerable)+':'+String(d.configurable)",
            "false:false:false",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object.getOwnPropertyDescriptors reports string exotic storage" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var r=Object.getOwnPropertyDescriptors('a');" ++
                "Object.keys(r).join(',')+':'+r[0].value+':'+String(r.length.value)",
            "0,length:a:1",
        },
        .{
            "var r=Object.getOwnPropertyDescriptors('a');" ++
                "String(r[0].writable)+':'+String(r[0].enumerable)+':'+String(r[0].configurable)",
            "false:true:false",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Object.defineProperties stages descriptors before applying" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const src =
        "(function(){var o={};var p={};p.a={value:1};var d={};" ++
        "Object.defineProperty(d,'value',{get:function(){throw 42;}});" ++
        "p.b=d;var caught=0;try{Object.defineProperties(o,p);}catch(e){caught=e;}" ++
        "return String(o.a)+':'+String(caught);})()";
    try engine_mod.expect_str_method(ta, src, "undefined:42");
}

test "ValidateAndApplyPropertyDescriptor handles generic and kind changes" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "(function(){var o={};Object.defineProperty(o,'x'," ++
                "{get:function(){return 9},configurable:false});" ++
                "Object.defineProperty(o,'x',{enumerable:false});return String(o.x);})()",
            "9",
        },
        .{
            "(function(){var o={};Object.defineProperty(o,'x',{value:1,configurable:true});" ++
                "Object.defineProperty(o,'x',{get:function(){return 4}});return String(o.x);})()",
            "4",
        },
        .{
            "(function(){var o={};Object.defineProperty(o,'x'," ++
                "{get:function(){return 4},configurable:true});" ++
                "Object.defineProperty(o,'x',{value:6});return String(o.x);})()",
            "6",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
    const thrower =
        "(function(){var ok=false;var o={};Object.defineProperty(o,'x'," ++
        "{get:function(){return 1},configurable:false});try{Object.defineProperty(o,'x'," ++
        "{get:function(){return 2}});}catch(e){ok=e instanceof TypeError;}return String(ok);})()";
    try engine_mod.expect_str_method(ta, thrower, "true");
}
