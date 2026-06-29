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
