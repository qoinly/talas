//! The sliver of JS coercion logic the `string` and `number` built-ins both reuse:
//! argument access, ToIntegerOrInfinity, and the ASCII whitespace set. Not a built-in
//! itself - just the shared helpers, single-sourced so the two files agree exactly.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");

const Value = value.Value;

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
