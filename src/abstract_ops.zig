//! ECMA-262 section 7 abstract operations: the spec-named coercion/testing layer that every
//! built-in is written on top of, so one correct operation fixes the same coercion edge
//! (an object operand, a throwing valueOf, a length clamp, the coercion ORDER) across many tests
//! at once instead of each built-in re-deriving it ad hoc. Each function mirrors its spec steps;
//! the order and side-effect timing are the point.
//!
//! A re-entrant operation takes the Host, whose to_primitive runs a user valueOf/toString on the
//! active backend and PRESERVES a thrown value - so both VM backends share one implementation and
//! stay byte-identical. The pure primitive conversions live in value.zig and are reused here.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const limits = @import("limits.zig");
const host_mod = @import("host.zig");

const Value = value.Value;
const Host = host_mod.Host;

// 2^53 - 1: the maximum array length and the largest exactly-representable safe integer, the
// clamp shared by ToLength and the ToIndex range check.
const max_safe_integer: f64 = 9007199254740991.0;

/// 7.1.4 ToNumber(argument): a non-primitive first goes through ToPrimitive(number) - which may
/// run a user valueOf/toString whose thrown value propagates - then the resulting primitive is
/// converted. A Symbol (given, or what a valueOf returned) is the TypeError, staged here.
pub fn to_number(host: *Host, v: Value) !f64 {
    const prim = try host.to_primitive(v, .number);
    defer gc.drop(host.heap, prim);
    if (prim.is(.symbol)) {
        if (!host.pending_set) host.throw_error(.type_error, "Cannot convert a Symbol value to a number");
        return error.TypeError;
    }
    return value.to_number(prim);
}

/// 7.1.17 ToString(argument): a non-object value converts directly; an object first goes through
/// ToPrimitive(string) (running a user toString/valueOf, whose thrown value propagates). Returns
/// an OWNED String. (A Symbol is a spec TypeError; it renders as "Symbol(desc)" until F4.)
pub fn to_string(host: *Host, v: Value) !Value {
    if (v.is(.string)) {
        gc.dup(v);
        return v;
    }
    const prim = try host.to_primitive(v, .string);
    defer gc.drop(host.heap, prim);
    const bytes = value.to_string(host.arena, prim) catch return error.OutOfMemory;
    return Value.ref(try value.new_string(host.heap, bytes));
}

/// 7.1.19 ToPropertyKey(argument): ToPrimitive(string), then a Symbol key is returned as the key
/// itself; any other value is ToString'd. Returns an OWNED String (the string arm) or the Symbol.
/// The caller interns the string arm to a property atom; the symbol arm awaits F4.
pub fn to_property_key(host: *Host, v: Value) !Value {
    const key = try host.to_primitive(v, .string);
    if (key.is(.symbol)) return key; // owned; a symbol is its own property key
    defer gc.drop(host.heap, key);
    const bytes = value.to_string(host.arena, key) catch return error.OutOfMemory;
    return Value.ref(try value.new_string(host.heap, bytes));
}

/// 7.1.5 ToIntegerOrInfinity(argument): ToNumber, then NaN becomes 0, the infinities pass
/// through, and a finite number truncates toward zero.
pub fn to_integer_or_infinity(host: *Host, v: Value) !f64 {
    const n = try to_number(host, v);
    if (std.math.isNan(n)) return 0;
    if (std.math.isInf(n)) return n;
    return @trunc(n);
}

/// 7.1.20 ToLength(argument): ToIntegerOrInfinity clamped to [0, 2^53 - 1].
pub fn to_length(host: *Host, v: Value) !f64 {
    const n = try to_integer_or_infinity(host, v);
    if (n <= 0) return 0;
    return if (n > max_safe_integer) max_safe_integer else n;
}

/// 7.1.22 ToIndex(argument): ToIntegerOrInfinity, a RangeError unless it lands in [0, 2^53 - 1].
/// The thrown error is staged on the host (the caller propagates error.Thrown).
pub fn to_index(host: *Host, v: Value) !f64 {
    const n = try to_integer_or_infinity(host, v);
    if (n < 0 or n > max_safe_integer) {
        host.throw_error(.range_error, "invalid index");
        return error.Thrown;
    }
    return n;
}

// ---- section 7.2: testing and comparison operations ----

/// 7.2.1 RequireObjectCoercible(argument): a TypeError for null or undefined, otherwise a no-op
/// (the value is usable as a property bag). The error is staged on the host.
pub fn require_object_coercible(host: *Host, v: Value) !void {
    if (v.is(.nul) or v.is(.undef)) {
        host.throw_error(.type_error, "Cannot convert null or undefined to an object");
        return error.Thrown;
    }
}

/// 7.2.3 IsCallable(argument): a function (native or closure) or a callable host object.
pub fn is_callable(host: *Host, v: Value) bool {
    return value.is_callable(v, &host.heap.atoms);
}

/// 7.2.4 IsConstructor(argument): a value with a [[Construct]] internal method - a plain closure
/// (a generator/async function or an arrow has none), or a host object carrying a construct handler. A bare
/// native is callable but not a constructor.
pub fn is_constructor(host: *Host, v: Value) bool {
    return switch (v.kind()) {
        .closure => blk: {
            const proto = v.as(value.Closure).proto;
            break :blk !proto.is_async and !proto.is_generator and !proto.is_arrow;
        },
        .object => value.object_construct_handler(v.as(value.Object), &host.heap.atoms) != null,
        else => false,
    };
}

/// 7.2.10 SameValue(x, y): the === relation, except NaN equals NaN and +0 is distinct from -0.
pub fn same_value(a: Value, b: Value) bool {
    if (a.is(.number) and b.is(.number)) {
        const x = a.as_number();
        const y = b.as_number();
        if (std.math.isNan(x) and std.math.isNan(y)) return true;
        // +0 == -0 numerically, so split on the sign bit when both are zero.
        if (x == 0 and y == 0) return std.math.signbit(x) == std.math.signbit(y);
        return x == y;
    }
    return value.strict_equal(a, b);
}

/// 7.2.11 SameValueZero(x, y): SameValue but +0 and -0 are equal (used by Array includes/Map/Set).
pub fn same_value_zero(a: Value, b: Value) bool {
    if (value.strict_equal(a, b)) return true;
    if (a.is(.number) and b.is(.number)) {
        return std.math.isNan(a.as_number()) and std.math.isNan(b.as_number());
    }
    return false;
}

/// 7.2.16 IsStrictlyEqual(x, y): the === relation.
pub fn is_strictly_equal(a: Value, b: Value) bool {
    return value.strict_equal(a, b);
}

/// 7.2.15 IsLooselyEqual(x, y): the == relation, via the shared value.abstract_equal. (That path
/// coerces an object operand WITHOUT a user valueOf/toString - the re-entrant == is the VM
/// operator; `arena` holds any scratch coercion string.)
pub fn is_loosely_equal(arena: std.mem.Allocator, a: Value, b: Value) !bool {
    return value.abstract_equal(arena, a, b);
}

// ---- section 7.3: operations on objects ----

/// 7.3.2 Get(O, P): the property read at the resolved key `atom` (own slot, prototype chain, or an
/// accessor getter), returning an OWNED value; a getter's thrown value propagates.
pub fn get(host: *Host, obj: Value, atom: u32) !Value {
    return host.get_property(obj, atom);
}

/// 7.3.11 GetMethod(O, P): Get(O, P), where undefined or null yields no method (undefined), a
/// present non-callable is a TypeError, and a callable is the method (OWNED).
pub fn get_method(host: *Host, obj: Value, atom: u32) !Value {
    const m = try host.get_property(obj, atom);
    if (m.is(.undef) or m.is(.nul)) {
        gc.drop(host.heap, m);
        return Value.undef;
    }
    if (!value.is_callable(m, &host.heap.atoms)) {
        gc.drop(host.heap, m);
        host.throw_error(.type_error, "property is not a function");
        return error.Thrown;
    }
    return m;
}

/// 7.3.20 LengthOfArrayLike(O): ToLength(Get(O, "length")).
pub fn length_of_array_like(host: *Host, obj: Value) !f64 {
    const len_atom = try host.heap.atoms.intern(host.heap.gpa, "length");
    const len = try host.get_property(obj, len_atom);
    defer gc.drop(host.heap, len);
    return to_length(host, len);
}

/// 7.3.14 Call(F, thisArgument, argumentsList): F.[[Call]] with an explicit `this`. A non-callable
/// F surfaces as the backend's not-callable error; the result is OWNED.
pub fn call(host: *Host, f: Value, this_arg: Value, args: []const Value) !Value {
    return host.call_with_this(f, this_arg, args);
}

/// 7.3.18 CreateListFromArrayLike(obj): the values at indices 0..length of an array or an
/// array-like object (an `arguments` object, `{ length: 2, 0: a, 1: b }`), written OWNED into
/// `buf`; the caller drops each. Null with the throw staged: a TypeError for a non-object, a
/// RangeError past `buf`'s room, or the throw of a getter or a length's valueOf.
pub fn create_list_from_array_like(host: *Host, obj: Value, buf: []Value) ?[]Value {
    if (obj.is(.array)) {
        const items = obj.as(value.Array).items;
        if (items.len > buf.len) {
            host.throw_error(.range_error, "too many call arguments");
            return null;
        }
        for (items, 0..) |v, i| {
            gc.dup(v);
            buf[i] = v;
        }
        return buf[0..items.len];
    }
    if (!value.is_object_like(obj.kind())) {
        host.throw_error(.type_error, "arguments list is not an object");
        return null;
    }
    const len_f = length_of_array_like(host, obj) catch return null;
    if (len_f > @as(f64, @floatFromInt(buf.len))) {
        host.throw_error(.range_error, "too many call arguments");
        return null;
    }
    const len: usize = @intFromFloat(len_f);
    var n: usize = 0;
    while (n < len) : (n += 1) {
        var key_buf: [24]u8 = undefined;
        const key = std.fmt.bufPrint(&key_buf, "{d}", .{n}) catch unreachable;
        // An index no key was ever made for can't be on the object: undefined, as Get gives.
        const atom = host.heap.atoms.lookup(key) orelse {
            buf[n] = Value.undef;
            continue;
        };
        buf[n] = host.get_property(obj, atom) catch {
            for (buf[0..n]) |v| gc.drop(host.heap, v);
            return null;
        };
    }
    assert(n == len);
    return buf[0..len];
}

pub const IteratorRecord = struct {
    iterator: Value,
    next: Value,

    pub fn deinit(self: *IteratorRecord, heap: *gc.Heap) void {
        gc.drop(heap, self.next);
        gc.drop(heap, self.iterator);
        self.* = undefined;
    }
};

pub fn get_iterator(host: *Host, obj: Value) !?IteratorRecord {
    const iter_atom = try value.well_known_key(host.heap, .iterator);
    const method = try get_method(host, obj, iter_atom);
    if (method.is(.undef)) return null;
    defer gc.drop(host.heap, method);

    const iterator = try host.call_with_this(method, obj, &.{});
    if (value.is_primitive(iterator)) {
        gc.drop(host.heap, iterator);
        host.throw_error(.type_error, "iterator method returned a non-object");
        return error.Thrown;
    }
    errdefer gc.drop(host.heap, iterator);

    const next_atom = try host.heap.atoms.intern(host.heap.gpa, "next");
    const next = try get_method(host, iterator, next_atom);
    return .{ .iterator = iterator, .next = next };
}

pub fn iterator_next_value(host: *Host, iter: *const IteratorRecord) !?Value {
    const result = try host.call_with_this(iter.next, iter.iterator, &.{});
    if (value.is_primitive(result)) {
        gc.drop(host.heap, result);
        host.throw_error(.type_error, "iterator next returned a non-object");
        return error.Thrown;
    }
    defer gc.drop(host.heap, result);

    const done_atom = try host.heap.atoms.intern(host.heap.gpa, "done");
    const done = try get(host, result, done_atom);
    defer gc.drop(host.heap, done);
    if (done.is_truthy()) return null;

    const value_atom = try host.heap.atoms.intern(host.heap.gpa, "value");
    return try get(host, result, value_atom);
}

/// The computed-member store `target[key] = v`, shared by both backends (the
/// named set_prop op keeps its own inline-cache path; computed stores resolve
/// the key each time). Mirrors the named store's semantics per kind: an array
/// index grows the array (capped), "length" resizes, an own or inherited
/// ACCESSOR dispatches its setter, a non-writable slot is a silent sloppy-mode
/// no-op, anything else stores as a plain data property. Errors are staged and
/// nothing returned - the assignment's result value is `v`, which the caller
/// already holds.
pub fn set_computed(host: *Host, target: Value, key: Value, v: Value) void {
    assert(!host.pending_set);
    if (target.is(.array)) {
        if (array_index_of(key)) |idx| {
            store_array_index(host, target.as(value.Array), idx, v);
            return;
        }
        if (array_index_overflows(key)) {
            host.throw_error(.range_error, "array index exceeds the implementation limit");
            return;
        }
    }
    switch (target.kind()) {
        .string, .number, .boolean, .symbol => return store_primitive_keyed(host, target, key, v),
        else => {},
    }
    const key_id = computed_key_id(host, key) orelse return;
    switch (target.kind()) {
        .object => store_object_keyed(host, target, key_id, v),
        .array => store_props_keyed(host, target, value.Kind.array, key_id, v),
        .closure => store_props_keyed(host, target, value.Kind.closure, key_id, v),
        .promise => store_props_keyed(host, target, value.Kind.promise, key_id, v),
        .coroutine => store_props_keyed(host, target, value.Kind.coroutine, key_id, v),
        .native => store_native_keyed(host, target.as_native(), key_id, v),
        else => {
            host.throw_error(.type_error, "cannot set a property of this value");
        },
    }
}

/// An object literal's computed data entry: DEFINE target[key] = v with default
/// attributes (never a setter dispatch - CreateDataPropertyOrThrow). The target
/// is always the literal under construction (an ordinary object).
pub fn define_computed(host: *Host, target: Value, key: Value, v: Value) void {
    assert(!host.pending_set);
    if (!target.is(.object)) {
        host.throw_error(.type_error, "literal define target is not an object");
        return;
    }
    const key_id = computed_key_id(host, key) orelse return;
    gc.dup(v);
    value.define(host.heap, target.as(value.Object), key_id, v, value.attr_default) catch |err| {
        gc.drop(host.heap, v);
        throw_if_property_flood(host, err);
        return;
    };
}

/// A dropped write past the property cap must be LOUD: the store paths and
/// the property-building builtins route their cap failure here instead of
/// silently no-oping (other failures keep each site's standing degrade).
pub fn throw_if_property_flood(host: *Host, err: anyerror) void {
    if (host.pending_set) return;
    // A store that could not happen is the script's RangeError, never a dropped write.
    const msg: []const u8 = switch (err) {
        error.PropertyCountExceeded => "too many properties on one object",
        error.TooManyShapes => "Too many object shapes",
        else => host.take_limit_message() orelse "Out of memory",
    };
    host.throw_error(.range_error, msg);
}

/// Wire a derived class onto its parent: C.prototype.[[Prototype]] becomes
/// parent.prototype (null for `extends null`), and the parent is stashed on the
/// constructor for super() dispatch. A non-constructor parent is the spec
/// TypeError. The proto re-rooting walks bounded shape chains only.
pub fn class_wire_heritage(host: *Host, ctor: Value, parent: Value) void {
    assert(!host.pending_set);
    if (!ctor.is(.closure)) {
        host.throw_error(.type_error, "class constructor is not a function");
        return;
    }
    const clo = ctor.as(value.Closure);
    if (parent.is(.nul)) {
        const cp = value.closure_prototype(host.heap, clo) catch return;
        value.set_proto(host.heap, cp, null) catch return;
        stash_super(host, clo, Value.nul);
        return;
    }
    if (!parent.is(.closure) or !is_constructor(host, parent)) {
        host.throw_error(.type_error, "Class extends value is not a constructor");
        return;
    }
    const cp = value.closure_prototype(host.heap, clo) catch return;
    const pp = value.closure_prototype(host.heap, parent.as(value.Closure)) catch return;
    value.set_proto(host.heap, cp, pp) catch return;
    stash_super(host, clo, parent);
}

/// The arguments object's elements as a BORROWED slice (each value still owned
/// by the object), clamped to the call cap - the default derived constructor's
/// forwarding source. A non-arguments value forwards nothing.
pub fn arguments_element_slice(
    atoms: *const @import("atom.zig").AtomTable,
    args_obj: Value,
    out: *[limits.call_args_max]Value,
) u32 {
    if (!args_obj.is(.object)) return 0;
    const obj = args_obj.as(value.Object);
    const raw = value.to_number(obj.get_named(atoms, "length"));
    const capf: f64 = @floatFromInt(limits.call_args_max);
    const n: u32 = if (raw > 0) @intFromFloat(@min(raw, capf)) else 0;
    assert(n <= limits.call_args_max);
    var buf: [24]u8 = undefined;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch return i;
        out[i] = obj.get_named(atoms, name);
    }
    return n;
}

/// No-throw private-name resolution on a receiver: a FIELD or a STATIC is an
/// OWN key of the receiver (an object, or a class constructor's props); a
/// METHOD/accessor found up the prototype chain counts only when the receiver
/// itself carries the class's brand MARKER (an own hidden key the constructor
/// defines) - so an object merely SHARING the prototype (Object.create) is not
/// branded. Returns the key's atom, or null when the receiver is unbranded.
pub fn private_lookup(host: *Host, obj: Value, key: Value) ?u32 {
    assert(key.is(.string));
    const bytes = key.as(value.String).bytes;
    assert(bytes.len > 2); // parser-mangled "\x00#N:name"
    assert(bytes[0] == 0);
    const holder: *value.Object = switch (obj.kind()) {
        .object => obj.as(value.Object),
        .closure => obj.as(value.Closure).props orelse return null,
        else => return null,
    };
    const atom = host.heap.atoms.lookup(bytes) orelse return null;
    if (holder.shape.find_slot(atom) != null) return atom;
    if (value.object_proto_lookup(host.heap, holder, atom) == null) return null;
    const colon = std.mem.indexOfScalar(u8, bytes, ':') orelse return null;
    const marker = host.heap.atoms.lookup(bytes[0 .. colon + 1]) orelse return null;
    if (holder.shape.find_slot(marker) == null) return null;
    return atom;
}

/// The brand test `#name in obj`: never a throw.
pub fn private_has(host: *Host, obj: Value, key: Value) bool {
    assert(key.is(.string));
    assert(!host.pending_set);
    return private_lookup(host, obj, key) != null;
}

/// The private-member brand CHECK: an unbranded receiver stages a REAL
/// TypeError and returns null.
pub fn private_brand(host: *Host, obj: Value, key: Value) ?u32 {
    assert(key.is(.string));
    assert(!host.pending_set);
    return private_lookup(host, obj, key) orelse {
        host.throw_error(
            .type_error,
            "cannot access a private member on an object whose class did not declare it",
        );
        return null;
    };
}

fn stash_super(host: *Host, clo: *value.Closure, parent: Value) void {
    assert(parent.is(.closure) or parent.is(.nul)); // wire_heritage vetted it
    const props = value.closure_props(host.heap, clo) catch return;
    assert(props.slots.len >= props.shape.prop_count);
    gc.dup(parent);
    const key = host.heap.atoms.intern(host.heap.gpa, value.super_class_key) catch {
        gc.drop(host.heap, parent);
        return;
    };
    value.define(host.heap, props, key, parent, 0) catch {
        gc.drop(host.heap, parent);
        return;
    };
}

// A defined class-body member remembers its HOME - the prototype (instance
// members) or the constructor (statics) - so `super.name` inside its body can
// read one level up the chain. A hidden slot; a non-closure member (never
// produced by the class lowering) is a no-op, as is an OOM (super.name then
// reports the missing home as a TypeError, the graceful degradation).
fn stash_home(host: *Host, member: Value, target: Value) void {
    assert(!target.is(.undef));
    if (!member.is(.closure)) return;
    const props = value.closure_props(host.heap, member.as(value.Closure)) catch return;
    gc.dup(target);
    const key = host.heap.atoms.intern(host.heap.gpa, value.home_object_key) catch {
        gc.drop(host.heap, target);
        return;
    };
    value.define(host.heap, props, key, target, 0) catch {
        gc.drop(host.heap, target);
        return;
    };
}

pub const ClassMemberKind = enum { method, getter, setter };

/// Define one class-body member on its target - the prototype object (instance
/// members) or the constructor closure (statics) - NON-enumerable per spec:
/// a method is {writable, configurable}, an accessor half merges into one
/// {configurable} Accessor cell.
pub fn define_class_member(
    host: *Host,
    target: Value,
    key: Value,
    member: Value,
    kind: ClassMemberKind,
) void {
    assert(!host.pending_set);
    const obj: *value.Object = switch (target.kind()) {
        .object => target.as(value.Object),
        .closure => value.closure_props(host.heap, target.as(value.Closure)) catch return,
        else => {
            host.throw_error(.type_error, "class member target is not an object");
            return;
        },
    };
    const key_id = computed_key_id(host, key) orelse return;
    stash_home(host, member, target);
    if (kind == .method) {
        gc.dup(member);
        const flags = value.attr_writable | value.attr_configurable;
        value.define(host.heap, obj, key_id, member, flags) catch {
            gc.drop(host.heap, member);
            return;
        };
        return;
    }
    var getter = Value.undef;
    var setter = Value.undef;
    if (obj.shape.find_slot_flags(key_id)) |sf| {
        if (sf.flags & value.attr_accessor != 0) {
            const old = obj.slots[sf.slot].as(value.Accessor);
            getter = old.get; // borrowed; the fresh cell dups its own refs below
            setter = old.set;
        }
    }
    if (kind == .setter) setter = member else getter = member;
    gc.dup(getter);
    gc.dup(setter);
    const cell = value.new_accessor(host.heap, getter, setter) catch {
        gc.drop(host.heap, getter);
        gc.drop(host.heap, setter);
        return;
    };
    const flags = value.attr_accessor | value.attr_configurable;
    value.define(host.heap, obj, key_id, Value.ref(cell), flags) catch {
        gc.drop(host.heap, Value.ref(cell));
        return;
    };
}

/// CopyDataProperties: define every own ENUMERABLE property of `source` (symbol
/// keys included) onto the literal under construction. An object copies its
/// slots; an array contributes its elements as index keys plus its named
/// enumerables; a string its characters; null/undefined and other primitives
/// contribute nothing, per spec.
/// A native function's own ENUMERABLE keys, in creation order: only its
/// name/length OVERRIDES qualify (the virgin virtuals are non-enumerable).
/// At most two entries; `count` says how many are filled.
pub const NativeEnumKeys = struct {
    props: [2]gc.NativeProp = undefined,
    count: u32 = 0,
};

pub fn native_enum_keys(host: *const Host, fn_ptr: value.NativeFn) NativeEnumKeys {
    var out: NativeEnumKeys = .{};
    var orders: [2]u64 = undefined;
    for ([_]gc.NativeProp{ .length, .name }) |prop| {
        const own = host.heap.native_override(fn_ptr, prop) orelse continue;
        if (own.flags & value.attr_enumerable == 0) continue;
        out.props[out.count] = prop;
        orders[out.count] = own.order;
        out.count += 1;
    }
    if (out.count == 2 and orders[0] > orders[1]) {
        std.mem.swap(gc.NativeProp, &out.props[0], &out.props[1]);
    }
    assert(out.count <= 2);
    return out;
}

fn native_prop_name(prop: gc.NativeProp) []const u8 {
    return switch (prop) {
        .length => "length",
        .name => "name",
    };
}

pub fn copy_data_properties(host: *Host, target: Value, source: Value) void {
    assert(!host.pending_set);
    if (!target.is(.object)) {
        host.throw_error(.type_error, "literal spread target is not an object");
        return;
    }
    const out = target.as(value.Object);
    if (source.is(.object)) {
        copy_enumerable_slots(host, out, source.as(value.Object), source);
        return;
    }
    switch (source.kind()) {
        // A function's, promise's or generator's own enumerable keys are on its props.
        .closure, .promise, .coroutine => {
            if (value.side_props_peek(source)) |props| copy_enumerable_slots(host, out, props, source);
            return;
        },
        else => {},
    }
    if (source.is(.native)) {
        const keys = native_enum_keys(host, source.as_native());
        for (keys.props[0..keys.count]) |prop| {
            const own = host.heap.native_override(source.as_native(), prop).?;
            const key_id = host.heap.atoms.intern(host.heap.gpa, native_prop_name(prop)) catch
                return;
            gc.dup(own.value);
            value.define(host.heap, out, key_id, own.value, value.attr_default) catch |err| {
                gc.drop(host.heap, own.value);
                throw_if_property_flood(host, err);
                return;
            };
        }
        return;
    }
    if (source.is(.array)) {
        const arr = source.as(value.Array);
        assert(arr.items.len <= limits.array_len_max);
        var buf: [24]u8 = undefined;
        for (arr.items, 0..) |element, i| {
            const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch return;
            const key_id = host.heap.atoms.intern_data(host.heap.gpa, name) catch return;
            gc.dup(element);
            value.define(host.heap, out, key_id, element, value.attr_default) catch |err| {
                gc.drop(host.heap, element);
                throw_if_property_flood(host, err);
                return;
            };
        }
        if (arr.props) |props| copy_enumerable_slots(host, out, props, source);
        return;
    }
    if (source.is(.string)) {
        const bytes = source.as(value.String).bytes;
        if (bytes.len > limits.property_count_max) {
            host.throw_error(.range_error, "spread source exceeds the property limit");
            return;
        }
        var buf: [24]u8 = undefined;
        for (0..bytes.len) |i| {
            const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch return;
            const key_id = host.heap.atoms.intern_data(host.heap.gpa, name) catch return;
            const ch = value.new_string(host.heap, bytes[i .. i + 1]) catch return;
            value.define(host.heap, out, key_id, Value.ref(ch), value.attr_default) catch |err| {
                gc.drop(host.heap, Value.ref(ch));
                throw_if_property_flood(host, err);
                return;
            };
        }
        return;
    }
    // null / undefined / the remaining primitives contribute nothing.
}

// Copy `src`'s own enumerable slots onto `out`, reading each through [[Get]]
// semantics: an accessor slot invokes its getter with `receiver` as this.
fn copy_enumerable_slots(
    host: *Host,
    out: *value.Object,
    src: *const value.Object,
    receiver: Value,
) void {
    const n = src.shape.prop_count;
    assert(n <= limits.property_count_max);
    // Transient snapshot on the gpa, freed here: spread inside a loop must
    // not consume run-arena memory per iteration.
    const keys = host.heap.gpa.alloc(u32, n) catch return;
    defer host.heap.gpa.free(keys);
    const count = value.own_enum_atoms(src, keys);
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        // The reserved NUL-keyed internal slots are not data properties.
        if (!value.is_symbol_key(keys[i])) {
            const nm = host.heap.atoms.name(keys[i]);
            if (nm.len != 0 and nm[0] == 0) continue;
        }
        const sf = src.shape.find_slot_flags(keys[i]) orelse continue;
        var v: Value = undefined;
        if (sf.flags & value.attr_accessor != 0) {
            const getter = src.slots[sf.slot].as(value.Accessor).get;
            if (getter.is(.undef)) {
                v = Value.undef;
            } else {
                v = host.call_with_this(getter, receiver, &.{}) catch return;
            }
        } else {
            v = src.slots[sf.slot];
            gc.dup(v);
        }
        value.define(host.heap, out, keys[i], v, value.attr_default) catch |err| {
            gc.drop(host.heap, v);
            throw_if_property_flood(host, err);
            return;
        };
    }
}

/// An object literal's accessor entry: merge `accessor_fn` into the getter or
/// setter half at target[key] (a get x / set x pair share one Accessor cell),
/// enumerable and configurable per spec.
pub fn define_literal_accessor(
    host: *Host,
    target: Value,
    key: Value,
    accessor_fn: Value,
    is_setter: bool,
) void {
    assert(!host.pending_set);
    if (!target.is(.object)) {
        host.throw_error(.type_error, "literal define target is not an object");
        return;
    }
    const o = target.as(value.Object);
    const key_id = computed_key_id(host, key) orelse return;
    var getter = Value.undef;
    var setter = Value.undef;
    if (o.shape.find_slot_flags(key_id)) |sf| {
        if (sf.flags & value.attr_accessor != 0) {
            const old = o.slots[sf.slot].as(value.Accessor);
            getter = old.get; // borrowed; the fresh cell dups its own refs below
            setter = old.set;
        }
    }
    if (is_setter) setter = accessor_fn else getter = accessor_fn;
    gc.dup(getter);
    gc.dup(setter);
    const cell = value.new_accessor(host.heap, getter, setter) catch {
        gc.drop(host.heap, getter);
        gc.drop(host.heap, setter);
        return;
    };
    const flags = value.attr_accessor | value.attr_enumerable | value.attr_configurable;
    value.define(host.heap, o, key_id, Value.ref(cell), flags) catch {
        gc.drop(host.heap, Value.ref(cell));
        return;
    };
}

// A non-negative integral number key (the array element fast path), else null.
fn array_index_of(key: Value) ?u32 {
    if (!key.is(.number)) return null;
    const n = key.as_number();
    if (!(n >= 0) or n != @floor(n)) return null;
    if (n >= @as(f64, @floatFromInt(limits.array_len_max))) return null;
    assert(n == @floor(n)); // both float comparisons rejected NaN above
    const idx: u32 = @intFromFloat(n);
    assert(idx < limits.array_len_max);
    return idx;
}

// An integral index at or past the cap: storing it would silently demote the
// element to a named property, so the store throws instead - a REAL bound.
fn array_index_overflows(key: Value) bool {
    if (!key.is(.number)) return false;
    const n = key.as_number();
    if (!(n >= 0) or n != @floor(n)) return false;
    return n >= @as(f64, @floatFromInt(limits.array_len_max));
}

fn store_array_index(host: *Host, arr: *value.Array, idx: u32, v: Value) void {
    assert(idx < limits.array_len_max);
    if (!value.array_index_writable(arr, idx)) return; // sloppy: a frozen element stays
    if (idx >= arr.items.len) {
        value.resize_array(host.heap, arr, idx + 1) catch {
            // A limit that refused the growth is taken here, as the one RangeError: left
            // marked, it would be thrown a second time by the next native to settle.
            host.throw_error(.range_error, host.take_limit_message() orelse "array allocation failed");
            return;
        };
    }
    assert(idx < arr.items.len);
    const old = arr.items[idx];
    gc.dup(v);
    arr.items[idx] = v;
    gc.drop(host.heap, old);
}

// Resolve a computed key to a shape key id, MINTING (a store creates the
// property): a string interns its atom, a symbol its identity key, anything
// else coerces through its string form.
fn computed_key_id(host: *Host, key: Value) ?u32 {
    if (key.is(.string)) {
        const bytes = key.as(value.String).bytes;
        const id = host.heap.atoms.intern_data(host.heap.gpa, bytes) catch return key_refused(host);
        assert(id & value.symbol_key_bit == 0); // a string key stays in the atom half
        return id;
    }
    if (key.is(.symbol)) {
        const id = host.heap.symbol_keys.intern(host.heap.gpa, key.as(value.Symbol)) catch
            return null;
        assert(id & value.symbol_key_bit != 0); // a symbol key carries the tag bit
        return id;
    }
    const s = value.to_string(host.arena, key) catch return null;
    const id = host.heap.atoms.intern_data(host.heap.gpa, s) catch return key_refused(host);
    assert(id & value.symbol_key_bit == 0);
    return id;
}

// A primitive's computed write (sloppy) lands on a throwaway wrapper: an inherited setter runs
// with the primitive as this, anything else is dropped ('abc'[0] = 'z' leaves 'abc'). The key
// is only looked up: a key no atom names has no setter, so nothing is minted for it.
fn store_primitive_keyed(host: *Host, target: Value, key: Value, v: Value) void {
    const key_id: u32 = blk: {
        if (key.is(.symbol)) break :blk host.heap.symbol_keys.lookup(key.as(value.Symbol)) orelse return;
        if (key.is(.string)) break :blk host.heap.atoms.lookup(key.as(value.String).bytes) orelse return;
        const s = value.to_string(host.arena, key) catch return;
        break :blk host.heap.atoms.lookup(s) orelse return;
    };
    const proto = host.heap.kind_proto[@intFromEnum(target.kind())] orelse return;
    const hit: value.ProtoHit = if (proto.shape.find_slot_flags(key_id)) |sf|
        .{ .holder = proto, .slot = sf.slot, .flags = sf.flags }
    else
        value.object_proto_lookup(host.heap, proto, key_id) orelse return;
    if (hit.flags & value.attr_accessor == 0) return;
    dispatch_setter(host, hit.holder.slots[hit.slot], target, v);
}

// A key the atom table refused (too long, or the table full) is the script's RangeError, staged
// here so the store reports it instead of silently not happening.
fn key_refused(host: *Host) ?u32 {
    if (host.take_limit_message()) |msg| {
        if (!host.pending_set) host.throw_error(.range_error, msg);
    }
    return null;
}

fn store_native_keyed(host: *Host, fn_ptr: value.NativeFn, key_id: u32, v: Value) void {
    const prop = gc.Heap.native_prop_from_name(host.heap.atoms.name(key_id)) orelse {
        host.throw_error(.type_error, "cannot set a property of this value");
        return;
    };
    if (host.heap.native_override(fn_ptr, prop)) |own| {
        if (own.flags & value.attr_writable != 0)
            host.heap.set_native_override(fn_ptr, prop, v, own.flags) catch return;
        return;
    }
    if (host.heap.native_prop_present(fn_ptr, prop)) return;
    host.heap.set_native_override(fn_ptr, prop, v, value.attr_default) catch return;
}

fn store_object_keyed(host: *Host, target: Value, key_id: u32, v: Value) void {
    const o = target.as(value.Object);
    if (o.shape.find_slot_flags(key_id)) |sf| {
        if (sf.flags & value.attr_accessor != 0) {
            dispatch_setter(host, o.slots[sf.slot], target, v);
            return;
        }
        if (sf.flags & value.attr_writable == 0) return; // sloppy: a silent no-op
        assert(sf.slot < o.slots.len);
        const old = o.slots[sf.slot];
        gc.dup(v);
        o.slots[sf.slot] = v;
        gc.drop(host.heap, old);
        return;
    }
    if (value.object_proto_lookup(host.heap, o, key_id)) |hit| {
        if (hit.flags & value.attr_accessor != 0) {
            dispatch_setter(host, hit.holder.slots[hit.slot], target, v);
            return;
        }
        if (hit.flags & value.attr_writable == 0) return;
    }
    if (!o.extensible) return; // sloppy: adding to a sealed object is a no-op
    gc.dup(v);
    o.set(host.heap, key_id, v) catch |err| {
        gc.drop(host.heap, v);
        throw_if_property_flood(host, err);
        return;
    };
}

// The named-props side store of an array or closure target (its non-index
// keys), with the same accessor dispatch as the named path.
fn store_props_keyed(
    host: *Host,
    target: Value,
    comptime kind: value.Kind,
    key_id: u32,
    v: Value,
) void {
    assert(target.is(kind)); // the caller dispatched on the target's kind
    const props = switch (kind) {
        .array => value.array_props(host.heap, target.as(value.Array)) catch return,
        .closure => value.closure_props(host.heap, target.as(value.Closure)) catch return,
        .promise, .coroutine => (value.side_props(host.heap, target) catch return).?,
        else => unreachable,
    };
    assert(props.slots.len >= props.shape.prop_count);
    if (props.shape.find_slot_flags(key_id)) |sf| {
        if (sf.flags & value.attr_accessor != 0) {
            dispatch_setter(host, props.slots[sf.slot], target, v);
            return;
        }
        if (sf.flags & value.attr_writable == 0) return;
    } else if (!props.extensible) return; // sloppy: no new key on a non-extensible target
    gc.dup(v);
    props.set(host.heap, key_id, v) catch |err| {
        gc.drop(host.heap, v);
        throw_if_property_flood(host, err);
        return;
    };
}

// An Accessor slot's setter, called with the ORIGINAL receiver as this; a
// missing setter is the sloppy silent no-op.
fn dispatch_setter(host: *Host, slot: Value, receiver: Value, v: Value) void {
    assert(slot.is(.accessor));
    const setter = slot.as(value.Accessor).set;
    if (setter.is(.undef)) return;
    const r = host.call_with_this(setter, receiver, &.{v}) catch return;
    gc.drop(host.heap, r);
}

// The lazy array-destructuring state over a non-indexed source: a fresh engine
// object carrying the iterator, its cached next method, the step position, and
// the done flag under reserved NUL keys (unreachable from any script name).
const dstr_it_key = "\x00dstr_it";
const dstr_next_key = "\x00dstr_next";
const dstr_pos_key = "\x00dstr_pos";
const dstr_done_key = "\x00dstr_done";

/// Open an array-destructuring source. Arrays and strings pass through (a fresh
/// ref - the element reads index them directly); the arguments object
/// materializes its index properties; anything else resolves its iterator (per
/// spec, even for an empty pattern) into a hidden stepping state. Errors are
/// staged on the host throw channel and undefined returned, like a native.
/// Stage the TypeError for iterating what is not iterable, naming the value: "undefined is not
/// iterable", "5 is not iterable", "object is not iterable".
fn throw_not_iterable(host: *Host, v: Value) void {
    var buf: [64]u8 = undefined;
    const what: []const u8 = switch (v.kind()) {
        .undef => "undefined",
        .nul => "null",
        .boolean => if (v.is_truthy()) "true" else "false",
        .number => std.fmt.bufPrint(&buf, "{d}", .{v.as_number()}) catch "number",
        .symbol => "symbol",
        .closure, .native => "function",
        else => "object",
    };
    var msg: [96]u8 = undefined;
    host.throw_error(.type_error, std.fmt.bufPrint(&msg, "{s} is not iterable", .{what}) catch "value is not iterable");
}

pub fn destructure_open(host: *Host, v: Value) Value {
    if (v.is(.array) or v.is(.string)) {
        gc.dup(v);
        return v;
    }
    if (v.is(.object)) {
        if (arguments_to_array(host, v.as(value.Object))) |out| return out;
    }
    var iter = (get_iterator(host, v) catch {
        if (!host.pending_set) {
            throw_not_iterable(host, v);
        }
        return Value.undef;
    }) orelse {
        if (!host.pending_set) {
            throw_not_iterable(host, v);
        }
        return Value.undef;
    };
    return wrap_iterator(host, &iter);
}

// Wrap an iterator record into the hidden stepping-state object; the record's
// refs MOVE into the state slots (on failure whatever remains ours is dropped).
fn wrap_iterator(host: *Host, iter: *IteratorRecord) Value {
    const state = value.new_object(host.heap) catch {
        iter.deinit(host.heap);
        return Value.undef;
    };
    state.set_named(host.heap, dstr_it_key, iter.iterator) catch {
        iter.deinit(host.heap);
        gc.drop(host.heap, Value.ref(state));
        return Value.undef;
    };
    state.set_named(host.heap, dstr_next_key, iter.next) catch {
        gc.drop(host.heap, iter.next);
        gc.drop(host.heap, Value.ref(state));
        return Value.undef;
    };
    state.set_named(host.heap, dstr_pos_key, Value.num(0)) catch {
        gc.drop(host.heap, Value.ref(state));
        return Value.undef;
    };
    state.set_named(host.heap, dstr_done_key, Value.from_bool(false)) catch {
        gc.drop(host.heap, Value.ref(state));
        return Value.undef;
    };
    return Value.ref(state);
}

// The stepping state behind an opened non-indexed source, or null when `state`
// is an indexed one (an array or string handled by direct reads).
fn dstr_state_of(host: *Host, state: Value) ?*value.Object {
    if (!state.is(.object)) return null;
    const obj = state.as(value.Object);
    const brand = host.heap.atoms.lookup(dstr_it_key) orelse return null;
    if (obj.shape.find_slot(brand) == null) return null;
    return obj;
}

/// The idx-th element of an opened destructuring source: an indexed read for an
/// array or string, iterator steps up to idx otherwise (holes were skipped by
/// the desugaring, so stepping catches up - a hole still consumes its step, per
/// spec). Reads past done yield undefined without stepping again.
pub fn destructure_element(host: *Host, state: Value, idx: u32) Value {
    assert(idx < limits.array_len_max);
    if (state.is(.array)) {
        const items = state.as(value.Array).items;
        if (idx >= items.len) return Value.undef;
        gc.dup(items[idx]);
        return items[idx];
    }
    if (state.is(.string)) {
        const bytes = state.as(value.String).bytes;
        if (idx >= bytes.len) return Value.undef;
        const s = value.new_string(host.heap, bytes[idx .. idx + 1]) catch return Value.undef;
        return Value.ref(s);
    }
    const obj = dstr_state_of(host, state) orelse {
        if (!host.pending_set) {
            throw_not_iterable(host, state);
        }
        return Value.undef;
    };
    var out = Value.undef;
    var pos: u32 = step_pos(host, obj);
    while (pos <= idx) : (pos += 1) {
        gc.drop(host.heap, out);
        out = dstr_step(host, obj) orelse return Value.undef;
        if (obj.get_named(&host.heap.atoms, dstr_done_key).is_truthy()) break;
    }
    set_step_pos(host, obj, idx + 1);
    return out;
}

/// The rest of an opened source from idx: a slice copy for an array, the byte
/// tail (one one-byte string per element) for a string, a bounded drain of the
/// remaining steps otherwise. The result is a fresh Array.
pub fn destructure_rest(host: *Host, state: Value, idx: u32) Value {
    assert(idx < limits.array_len_max);
    if (state.is(.array)) {
        const arr = value.array_rest(host.heap, state.as(value.Array), idx) catch
            return Value.undef;
        return Value.ref(arr);
    }
    if (state.is(.string)) return string_rest(host, state.as(value.String).bytes, idx);
    const obj = dstr_state_of(host, state) orelse {
        if (!host.pending_set) {
            throw_not_iterable(host, state);
        }
        return Value.undef;
    };
    var pos: u32 = step_pos(host, obj);
    while (pos < idx) : (pos += 1) {
        const skipped = dstr_step(host, obj) orelse return Value.undef;
        gc.drop(host.heap, skipped);
        if (obj.get_named(&host.heap.atoms, dstr_done_key).is_truthy()) break;
    }
    set_step_pos(host, obj, idx);
    var items: std.ArrayList(Value) = .empty;
    var count: u32 = 0;
    while (count <= limits.array_len_max) : (count += 1) {
        if (obj.get_named(&host.heap.atoms, dstr_done_key).is_truthy()) break;
        if (count == limits.array_len_max) {
            unwind_values(host.heap, &items);
            if (!host.pending_set) {
                host.throw_error(.range_error, "iterable exceeds the array length limit");
            }
            return Value.undef;
        }
        const element = dstr_step(host, obj) orelse {
            unwind_values(host.heap, &items);
            return Value.undef;
        };
        if (obj.get_named(&host.heap.atoms, dstr_done_key).is_truthy()) {
            gc.drop(host.heap, element);
            break;
        }
        items.append(host.heap.gpa, element) catch {
            gc.drop(host.heap, element);
            unwind_values(host.heap, &items);
            return Value.undef;
        };
    }
    assert(count <= limits.array_len_max);
    const owned = items.toOwnedSlice(host.heap.gpa) catch {
        unwind_values(host.heap, &items);
        return Value.undef;
    };
    const arr = value.new_array(host.heap, owned) catch {
        for (owned) |x| gc.drop(host.heap, x);
        host.heap.gpa.free(owned);
        return Value.undef;
    };
    return Value.ref(arr);
}

/// One for-of step of an opened source at `index_v` (the desugared loop's
/// counter): a fresh {value, done} result object whatever the mode - an indexed
/// read for an array/string, one protocol step otherwise. Errors are staged and
/// undefined returned, like a native.
pub fn iterate_step(host: *Host, state: Value, index_v: Value) Value {
    const raw = value.to_number(index_v);
    assert(!(raw < 0)); // the desugared counter only counts up from zero
    if (state.is(.array)) {
        const items = state.as(value.Array).items;
        const len: f64 = @floatFromInt(items.len);
        if (!(raw < len)) return step_result(host, Value.undef, true);
        const element = items[@intFromFloat(raw)];
        gc.dup(element);
        return step_result(host, element, false);
    }
    if (state.is(.string)) {
        const bytes = state.as(value.String).bytes;
        const len: f64 = @floatFromInt(bytes.len);
        if (!(raw < len)) return step_result(host, Value.undef, true);
        const i: usize = @intFromFloat(raw);
        const s = value.new_string(host.heap, bytes[i .. i + 1]) catch return Value.undef;
        return step_result(host, Value.ref(s), false);
    }
    const obj = dstr_state_of(host, state) orelse {
        if (!host.pending_set) {
            throw_not_iterable(host, state);
        }
        return Value.undef;
    };
    const element = dstr_step(host, obj) orelse return Value.undef;
    const done = obj.get_named(&host.heap.atoms, dstr_done_key).is_truthy();
    return step_result(host, element, done);
}

const KeyList = std.ArrayList(u32);

const KeyFlag = struct {
    atom: u32,
    flags: u8,
};

fn canonical_index(name: []const u8) ?u32 {
    if (name.len == 0 or name.len > 10) return null;
    if (name[0] == '0') return if (name.len == 1) 0 else null;
    var v: u64 = 0;
    for (name) |c| {
        if (c < '0' or c > '9') return null;
        v = v * 10 + (c - '0');
    }
    if (v >= 0xffff_ffff) return null;
    return @intCast(v);
}

fn for_in_entry_less(host: *Host, left: KeyFlag, right: KeyFlag) bool {
    const li = canonical_index(host.heap.atoms.name(left.atom));
    const ri = canonical_index(host.heap.atoms.name(right.atom));
    if (li) |lv| {
        if (ri) |rv| return lv < rv;
        return true;
    }
    return false;
}

fn order_for_in_entries(host: *Host, entries: []KeyFlag) void {
    const n = entries.len;
    assert(n <= limits.property_count_max);
    if (n < 2) return;
    var i: usize = 1;
    while (i < n) : (i += 1) {
        const entry = entries[i];
        var j = i;
        while (j > 0 and for_in_entry_less(host, entry, entries[j - 1])) : (j -= 1) {
            entries[j] = entries[j - 1];
        }
        entries[j] = entry;
    }
}

fn key_seen(keys: []const u32, key: u32) bool {
    for (keys) |k| if (k == key) return true;
    return false;
}

fn append_for_in_atom(
    host: *Host,
    seen: *KeyList,
    keys: *KeyList,
    key: u32,
    enumerable: bool,
) gc.Error!bool {
    assert(seen.items.len <= limits.property_count_max);
    assert(seen.items.len >= keys.items.len);
    if (value.is_symbol_key(key)) return true;
    const name = host.heap.atoms.name(key);
    if (name.len != 0 and name[0] == 0) return true;
    if (key_seen(seen.items, key)) return true;
    if (seen.items.len >= limits.property_count_max) {
        host.throw_error(.range_error, "for-in key count exceeds implementation limit");
        return false;
    }
    seen.append(host.heap.gpa, key) catch return error.OutOfMemory;
    if (!enumerable) return true;
    assert(keys.items.len <= seen.items.len);
    if (keys.items.len >= limits.property_count_max) {
        host.throw_error(.range_error, "for-in key count exceeds implementation limit");
        return false;
    }
    keys.append(host.heap.gpa, key) catch return error.OutOfMemory;
    return true;
}

fn append_for_in_indices(host: *Host, seen: *KeyList, keys: *KeyList, len: usize) gc.Error!bool {
    assert(seen.items.len >= keys.items.len); // every visible key was seen first
    if (len > limits.property_count_max) {
        host.throw_error(.range_error, "for-in key count exceeds implementation limit");
        return false;
    }
    var i: usize = 0;
    while (i < len) : (i += 1) {
        var buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch return false;
        const key = try host.heap.atoms.intern(host.heap.gpa, name);
        if (!try append_for_in_atom(host, seen, keys, key, true)) return false;
    }
    return true;
}

fn append_for_in_object(
    host: *Host,
    seen: *KeyList,
    keys: *KeyList,
    obj: *const value.Object,
) gc.Error!bool {
    const n = obj.shape.prop_count;
    assert(n <= limits.property_count_max);
    if (n == 0) return true;
    const scratch = host.heap.gpa.alloc(u32, n) catch return error.OutOfMemory;
    defer host.heap.gpa.free(scratch);
    const flags = host.heap.gpa.alloc(u8, n) catch return error.OutOfMemory;
    defer host.heap.gpa.free(flags);
    const raw = value.own_atoms_flags(obj, scratch, flags);
    const entries = host.heap.gpa.alloc(KeyFlag, raw) catch return error.OutOfMemory;
    defer host.heap.gpa.free(entries);
    var count: u32 = 0;
    for (scratch[0..raw], flags[0..raw]) |atom, attr| {
        if (value.is_symbol_key(atom)) continue;
        const name = host.heap.atoms.name(atom);
        if (name.len != 0 and name[0] == 0) continue;
        entries[count] = .{ .atom = atom, .flags = attr };
        count += 1;
    }
    order_for_in_entries(host, entries[0..count]);
    for (entries[0..count]) |entry| {
        const enumerable = entry.flags & value.attr_enumerable != 0;
        if (!try append_for_in_atom(host, seen, keys, entry.atom, enumerable)) return false;
    }
    return true;
}

fn for_in_own_object(v: Value) ?*value.Object {
    return switch (v.kind()) {
        .object => v.as(value.Object),
        .array => if (v.as(value.Array).props) |p| p else null,
        .closure => if (v.as(value.Closure).props) |p| p else null,
        else => null,
    };
}

fn for_in_proto_start(host: *Host, v: Value) ?*value.Object {
    return switch (v.kind()) {
        .object => v.as(value.Object).shape.proto orelse
            host.heap.kind_proto[@intFromEnum(value.Kind.object)],
        .array => host.heap.kind_proto[@intFromEnum(value.Kind.array)],
        .string => host.heap.kind_proto[@intFromEnum(value.Kind.string)],
        .number => host.heap.kind_proto[@intFromEnum(value.Kind.number)],
        .boolean => host.heap.kind_proto[@intFromEnum(value.Kind.boolean)],
        .symbol => host.heap.kind_proto[@intFromEnum(value.Kind.symbol)],
        .closure, .native => host.heap.kind_proto[@intFromEnum(value.Kind.closure)],
        .promise => host.heap.kind_proto[@intFromEnum(value.Kind.promise)],
        else => null,
    };
}

fn append_for_in_proto(
    host: *Host,
    seen: *KeyList,
    keys: *KeyList,
    start: ?*value.Object,
) gc.Error!bool {
    const intrinsic = host.heap.kind_proto[@intFromEnum(value.Kind.object)];
    var holder = start orelse return true;
    var depth: u32 = 0;
    while (true) {
        if (depth >= limits.proto_chain_max) return true;
        depth += 1;
        if (!try append_for_in_object(host, seen, keys, holder)) return false;
        if (holder.shape.proto) |next| {
            holder = next;
        } else if (intrinsic) |obj_proto| {
            if (holder == obj_proto) return true;
            holder = obj_proto;
        } else return true;
    }
}

fn for_in_array(host: *Host, keys: []const u32) gc.Error!Value {
    assert(keys.len <= limits.property_count_max); // append_for_in_atom's real cap
    if (keys.len == 0) {
        return Value.ref(try value.new_array(host.heap, &.{}));
    }
    const items = try host.heap.gpa.alloc(Value, keys.len);
    var built: usize = 0;
    for (keys, 0..) |key, i| {
        const s = value.new_string(host.heap, host.heap.atoms.name(key)) catch |e| {
            for (items[0..built]) |item| gc.drop(host.heap, item);
            host.heap.gpa.free(items);
            return e;
        };
        items[i] = Value.ref(s);
        built += 1;
    }
    const arr = value.new_array(host.heap, items) catch |e| {
        for (items[0..built]) |item| gc.drop(host.heap, item);
        host.heap.gpa.free(items);
        return e;
    };
    return Value.ref(arr);
}

pub fn for_in_keys(host: *Host, source: Value) gc.Error!Value {
    assert(!host.pending_set);
    if (source.is(.undef) or source.is(.nul)) return try for_in_array(host, &.{});
    // The key lists are TRANSIENT: they live on the gpa and free here, never
    // on the run arena - a for-in inside a loop must not consume arena per
    // iteration (the leak this replaces exhausted 4MB in ~20k iterations).
    var seen: KeyList = .empty;
    defer seen.deinit(host.heap.gpa);
    var keys: KeyList = .empty;
    defer keys.deinit(host.heap.gpa);
    if (source.is(.array)) {
        const len = source.as(value.Array).items.len;
        if (!try append_for_in_indices(host, &seen, &keys, len)) return Value.undef;
    } else if (source.is(.string)) {
        const len = source.as(value.String).bytes.len;
        if (!try append_for_in_indices(host, &seen, &keys, len)) return Value.undef;
    }
    if (source.is(.native)) {
        const enum_keys = native_enum_keys(host, source.as_native());
        for (enum_keys.props[0..enum_keys.count]) |prop| {
            const key = try host.heap.atoms.intern(host.heap.gpa, native_prop_name(prop));
            if (!try append_for_in_atom(host, &seen, &keys, key, true)) return Value.undef;
        }
    }
    if (for_in_own_object(source)) |obj| {
        if (!try append_for_in_object(host, &seen, &keys, obj)) return Value.undef;
    }
    const start = for_in_proto_start(host, source);
    if (!try append_for_in_proto(host, &seen, &keys, start)) return Value.undef;
    return try for_in_array(host, keys.items);
}

/// Splice `iterable`'s elements onto `arr_v` (an array literal under
/// construction): arrays and strings copy their elements, anything else drains
/// its iterator; the combined length is capped by array_len_max as a real
/// check. Errors staged like a native; on error the array keeps what was
/// appended so far (the literal build then unwinds it whole).
pub fn array_extend(host: *Host, arr_v: Value, iterable: Value) void {
    array_extend_unsettled(host, arr_v, iterable);
    // A limit that refused the growth is the spread's own RangeError: left marked, the literal
    // came out empty and the error was thrown by the next native to settle.
    host.settle_native_limits();
}

fn array_extend_unsettled(host: *Host, arr_v: Value, iterable: Value) void {
    if (!arr_v.is(.array)) {
        if (!host.pending_set) {
            host.throw_error(.type_error, "spread target is not an array");
        }
        return;
    }
    const arr = arr_v.as(value.Array);
    const opened = destructure_open(host, iterable);
    defer gc.drop(host.heap, opened);
    if (host.pending_set) return;
    if (opened.is(.array)) {
        const src = opened.as(value.Array);
        if (!extend_capacity(host, arr, src.items.len)) return;
        const base = arr.items.len - src.items.len;
        for (src.items, 0..) |element, i| {
            gc.dup(element);
            arr.items[base + i] = element;
        }
        return;
    }
    if (opened.is(.string)) {
        const bytes = opened.as(value.String).bytes;
        if (!extend_capacity(host, arr, bytes.len)) return;
        const base = arr.items.len - bytes.len;
        for (0..bytes.len) |i| {
            const s = value.new_string(host.heap, bytes[i .. i + 1]) catch return;
            arr.items[base + i] = Value.ref(s);
        }
        return;
    }
    const obj = dstr_state_of(host, opened) orelse {
        if (!host.pending_set) {
            throw_not_iterable(host, iterable);
        }
        return;
    };
    var count: u32 = 0;
    while (count <= limits.array_len_max) : (count += 1) {
        const element = dstr_step(host, obj) orelse return;
        if (obj.get_named(&host.heap.atoms, dstr_done_key).is_truthy()) {
            gc.drop(host.heap, element);
            return;
        }
        if (arr.items.len >= limits.array_len_max) {
            gc.drop(host.heap, element);
            host.throw_error(.range_error, "iterable exceeds the array length limit");
            return;
        }
        value.resize_array(host.heap, arr, arr.items.len + 1) catch {
            gc.drop(host.heap, element);
            return;
        };
        arr.items[arr.items.len - 1] = element;
    }
    assert(count > limits.array_len_max); // the cap check above always fires first
    host.throw_error(.range_error, "iterable exceeds the array length limit");
}

// Grow `arr` by `extra` slots (undef-filled) under the array cap; false with a
// RangeError staged past it.
fn extend_capacity(host: *Host, arr: *value.Array, extra: usize) bool {
    if (arr.items.len + extra > limits.array_len_max) {
        if (!host.pending_set) {
            host.throw_error(.range_error, "iterable exceeds the array length limit");
        }
        return false;
    }
    value.resize_array(host.heap, arr, arr.items.len + extra) catch return false;
    return true;
}

// A fresh {value, done} result object; takes ownership of `v` on every path.
fn step_result(host: *Host, v: Value, done: bool) Value {
    const o = value.new_object(host.heap) catch {
        gc.drop(host.heap, v);
        return Value.undef;
    };
    o.set_named(host.heap, "value", v) catch {
        gc.drop(host.heap, v); // set keeps the caller's ref on its error path
        gc.drop(host.heap, Value.ref(o));
        return Value.undef;
    };
    o.set_named(host.heap, "done", Value.from_bool(done)) catch {
        gc.drop(host.heap, Value.ref(o)); // v already transferred into o
        return Value.undef;
    };
    return Value.ref(o);
}

/// Open a yield* delegate: ALWAYS through the iterator protocol (an array or
/// string resolves its own [Symbol.iterator]; the arguments object materializes
/// first), yielding the hidden stepping state. Errors staged like a native.
pub fn delegate_open(host: *Host, v: Value) Value {
    var subject = v;
    var materialized = Value.undef;
    defer gc.drop(host.heap, materialized);
    if (v.is(.object)) {
        if (arguments_to_array(host, v.as(value.Object))) |arr| {
            materialized = arr;
            subject = arr;
        }
    }
    var iter = (get_iterator(host, subject) catch {
        if (!host.pending_set) {
            throw_not_iterable(host, v);
        }
        return Value.undef;
    }) orelse {
        if (!host.pending_set) {
            throw_not_iterable(host, v);
        }
        return Value.undef;
    };
    return wrap_iterator(host, &iter);
}

/// One yield* step: a {value, done} result where the done step KEEPS the
/// delegate's return value (unlike destructuring, which discards it).
pub fn delegate_step(host: *Host, state: Value) Value {
    const obj = dstr_state_of(host, state) orelse {
        if (!host.pending_set) {
            throw_not_iterable(host, state);
        }
        return Value.undef;
    };
    const atoms = &host.heap.atoms;
    if (obj.get_named(atoms, dstr_done_key).is_truthy()) {
        return step_result(host, Value.undef, true);
    }
    const it = obj.get_named(atoms, dstr_it_key);
    const next = obj.get_named(atoms, dstr_next_key);
    const result = host.call_with_this(next, it, &.{}) catch {
        if (!host.pending_set) {
            host.throw_error(.type_error, "iterator next is not callable");
        }
        return Value.undef;
    };
    defer gc.drop(host.heap, result);
    if (value.is_primitive(result)) {
        if (!host.pending_set) {
            host.throw_error(.type_error, "iterator next returned a non-object");
        }
        return Value.undef;
    }
    const done_atom = host.heap.atoms.intern(host.heap.gpa, "done") catch return Value.undef;
    const done_v = host.get_property(result, done_atom) catch return Value.undef;
    const is_done = done_v.is_truthy();
    gc.drop(host.heap, done_v);
    if (is_done) obj.set_named(host.heap, dstr_done_key, Value.from_bool(true)) catch {};
    const value_atom = host.heap.atoms.intern(host.heap.gpa, "value") catch return Value.undef;
    const out = host.get_property(result, value_atom) catch return Value.undef;
    return step_result(host, out, is_done);
}

// One iterator step against the state: calls the cached next, requires an
// object result, records done, and returns the OWNED step value (undefined at
// done). Null when the call or a read threw (already staged).
fn dstr_step(host: *Host, obj: *value.Object) ?Value {
    const atoms = &host.heap.atoms;
    if (obj.get_named(atoms, dstr_done_key).is_truthy()) return Value.undef;
    const it = obj.get_named(atoms, dstr_it_key);
    const next = obj.get_named(atoms, dstr_next_key);
    const result = host.call_with_this(next, it, &.{}) catch {
        if (!host.pending_set) {
            host.throw_error(.type_error, "iterator next is not callable");
        }
        return null;
    };
    defer gc.drop(host.heap, result);
    if (value.is_primitive(result)) {
        if (!host.pending_set) {
            host.throw_error(.type_error, "iterator next returned a non-object");
        }
        return null;
    }
    const done_atom = host.heap.atoms.intern(host.heap.gpa, "done") catch return null;
    const done_v = host.get_property(result, done_atom) catch {
        if (!host.pending_set) {
            host.throw_error(.type_error, "iterator result is unreadable");
        }
        return null;
    };
    const is_done = done_v.is_truthy();
    gc.drop(host.heap, done_v);
    if (is_done) {
        obj.set_named(host.heap, dstr_done_key, Value.from_bool(true)) catch {};
        return Value.undef;
    }
    const value_atom = host.heap.atoms.intern(host.heap.gpa, "value") catch return null;
    return host.get_property(result, value_atom) catch {
        if (!host.pending_set) {
            host.throw_error(.type_error, "iterator result is unreadable");
        }
        return null;
    };
}

fn step_pos(host: *Host, obj: *value.Object) u32 {
    const raw = value.to_number(obj.get_named(&host.heap.atoms, dstr_pos_key));
    if (!(raw >= 0)) return 0;
    const capf: f64 = @floatFromInt(limits.array_len_max);
    return @intFromFloat(@min(raw, capf));
}

fn set_step_pos(host: *Host, obj: *value.Object, pos: u32) void {
    assert(pos <= limits.array_len_max);
    // In-place write on a slot the open created; a hypothetical add-path
    // failure degrades to a stale position, never memory unsafety.
    obj.set_named(host.heap, dstr_pos_key, Value.num(@floatFromInt(pos))) catch {};
}

fn string_rest(host: *Host, bytes: []const u8, idx: u32) Value {
    if (idx >= bytes.len) {
        const arr = value.new_array(host.heap, &.{}) catch return Value.undef;
        return Value.ref(arr);
    }
    const rest_len = bytes.len - idx;
    if (rest_len > limits.array_len_max) {
        host.throw_error(.range_error, "iterable exceeds the array length limit");
        return Value.undef;
    }
    const items = host.heap.gpa.alloc(Value, rest_len) catch return Value.undef;
    for (0..rest_len) |i| {
        const s = value.new_string(host.heap, bytes[idx + i ..][0..1]) catch {
            var j: usize = 0;
            while (j < i) : (j += 1) gc.drop(host.heap, items[j]);
            host.heap.gpa.free(items);
            return Value.undef;
        };
        items[i] = Value.ref(s);
    }
    const arr = value.new_array(host.heap, items) catch {
        for (items) |x| gc.drop(host.heap, x);
        host.heap.gpa.free(items);
        return Value.undef;
    };
    return Value.ref(arr);
}

// The arguments object predates its own [Symbol.iterator]; its brand slot marks
// it, so destructuring materializes it from its index properties - what the
// spec's %Array.prototype.values% would yield. Null when `obj` is not one.
fn arguments_to_array(host: *Host, obj: *value.Object) ?Value {
    const brand = host.heap.atoms.lookup(value.arguments_data_key) orelse return null;
    if (obj.shape.find_slot(brand) == null) return null;
    const len_raw = value.to_number(obj.get_named(&host.heap.atoms, "length"));
    const capf: f64 = @floatFromInt(limits.array_len_max);
    const n: u32 = if (len_raw > 0) @intFromFloat(@min(len_raw, capf)) else 0;
    assert(n <= limits.array_len_max);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var buf: [24]u8 = undefined;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable;
        const element = obj.get_named(&host.heap.atoms, name);
        gc.dup(element);
        items[i] = element;
    }
    const arr = value.new_array(host.heap, items) catch {
        var j: u32 = 0;
        while (j < n) : (j += 1) gc.drop(host.heap, items[j]);
        host.heap.gpa.free(items);
        return Value.undef;
    };
    return Value.ref(arr);
}

fn unwind_values(heap: *gc.Heap, items: *std.ArrayList(Value)) void {
    for (items.items) |x| gc.drop(heap, x);
    items.deinit(heap.gpa);
}

pub fn iterator_close(host: *Host, iter: *const IteratorRecord) !void {
    const return_atom = try host.heap.atoms.intern(host.heap.gpa, "return");
    const ret = try get_method(host, iter.iterator, return_atom);
    if (ret.is(.undef)) return;
    defer gc.drop(host.heap, ret);

    const result = try host.call_with_this(ret, iter.iterator, &.{});
    defer gc.drop(host.heap, result);
    if (value.is_primitive(result)) {
        host.throw_error(.type_error, "iterator return returned a non-object");
        return error.Thrown;
    }
}

/// IteratorClose with a normal completion for a for-of loop left by break, continue or return:
/// `state` is the loop's opened source. An array or string source (stepped by index) has no
/// iterator to close. (A finished iterator never gets here: the loop's own test exits it.) A
/// throw from return(), or a non-object answer, is staged on the host channel for the caller.
pub fn for_of_close(host: *Host, state: Value) void {
    if (!state.is(.object)) return;
    const obj = dstr_state_of(host, state) orelse return;
    const iter: IteratorRecord = .{
        .iterator = obj.get_named(&host.heap.atoms, dstr_it_key),
        .next = Value.undef,
    };
    iterator_close(host, &iter) catch return;
}

/// IteratorClose with a throw completion for a for-of loop whose body threw: `state` is the
/// loop's opened source. return() runs if there is one, and whatever its lookup or call throws
/// (or a non-object answer) is dropped, so the body's throw is what propagates. Never stages.
pub fn for_of_close_abrupt(host: *Host, state: Value) void {
    assert(!host.pending_set);
    defer host.drop_pending_error();
    if (!state.is(.object)) return;
    const obj = dstr_state_of(host, state) orelse return;
    const iterator = obj.get_named(&host.heap.atoms, dstr_it_key);
    const return_atom = host.heap.atoms.intern(host.heap.gpa, "return") catch return;
    const ret = host.get_property(iterator, return_atom) catch return;
    defer gc.drop(host.heap, ret);
    if (!value.is_callable(ret, &host.heap.atoms)) return;
    const result = host.call_with_this(ret, iterator, &.{}) catch return;
    gc.drop(host.heap, result);
}

/// IteratorClose for a throw completion: the iterator's return() runs with the native channel
/// clear, and whatever it throws is dropped, so the throw already staged is what propagates.
pub fn iterator_close_abrupt(host: *Host, iter: *const IteratorRecord) void {
    // An abrupt end with nothing staged is not a throw but the run itself ending (its fuel is
    // spent, or a real out-of-memory): no user return() runs then, and there is no error to keep.
    if (!host.pending_set) return;
    const staged = host.take_error();
    defer {
        host.drop_pending_error();
        host.stage_error(staged);
    }
    const return_atom = host.heap.atoms.intern(host.heap.gpa, "return") catch return;
    const ret = host.get_property(iter.iterator, return_atom) catch return;
    defer gc.drop(host.heap, ret);
    if (ret.is(.undef) or ret.is(.nul)) return;
    if (!value.is_callable(ret, &host.heap.atoms)) return;

    const result = host.call_with_this(ret, iter.iterator, &.{}) catch return;
    defer gc.drop(host.heap, result);
}

/// 7.3.12 HasProperty(O, P): the `in` relation - O carries P as an own or inherited property.
/// (This is the ordinary-object path; the `in` operator additionally checks an array's exotic
/// integer indices.)
pub fn has_property(heap: *gc.Heap, o: *const value.Object, atom: u32) bool {
    return value.has_property(heap, o, atom);
}

/// 7.3.13 HasOwnProperty(O, P): O carries P as an OWN property (not inherited).
pub fn has_own_property(o: *const value.Object, atom: u32) bool {
    return o.shape.find_slot(atom) != null;
}
