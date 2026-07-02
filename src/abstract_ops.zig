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
const value = @import("value.zig");
const gc = @import("gc.zig");
const host_mod = @import("host.zig");

const Value = value.Value;
const Host = host_mod.Host;

// 2^53 - 1: the maximum array length and the largest exactly-representable safe integer, the
// clamp shared by ToLength and the ToIndex range check.
const max_safe_integer: f64 = 9007199254740991.0;

/// 7.1.4 ToNumber(argument): a non-primitive first goes through ToPrimitive(number) - which may
/// run a user valueOf/toString whose thrown value propagates - then the resulting primitive is
/// converted. (A Symbol is a spec TypeError; value.to_number yields NaN until Symbols land.)
pub fn to_number(host: *Host, v: Value) !f64 {
    const prim = try host.to_primitive(v, .number);
    defer gc.drop(host.heap, prim);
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
/// (a generator/async function has none), or a host object carrying a construct handler. A bare
/// native is callable but not a constructor.
pub fn is_constructor(host: *Host, v: Value) bool {
    return switch (v.kind()) {
        .closure => !v.as(value.Closure).proto.is_async and !v.as(value.Closure).proto.is_generator,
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
    const iter_atom = try host.heap.atoms.intern(host.heap.gpa, "Symbol.iterator");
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

pub fn iterator_close_abrupt(host: *Host, iter: *const IteratorRecord) void {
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
