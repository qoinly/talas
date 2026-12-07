//! The `Math` namespace global (floor/ceil/round/abs/sqrt/pow/min/max). A native namespace
//! object like console: opt-in, no prototype model, dead-stripped when unused.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const abstract_ops = @import("../abstract_ops.zig");

const Value = value.Value;
const Object = value.Object;
const Globals = host_iface.Globals;

const Host = host_iface.Host;

// The argument to a Math native, coerced through the shared sec.7.1.4 ToNumber abstract op so an
// OBJECT/array operand routes through ToPrimitive (running a user valueOf/toString in spec order)
// and a throwing coercion propagates - the native's ctx IS the Host. A missing argument is
// undefined, which ToNumber maps to NaN. A thrown coercion stages its value on the host; this
// returns NaN and the calling native sees the pending throw after it returns and propagates it.
fn math_arg(ctx: *anyopaque, args: []const Value, i: usize) f64 {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return coerce_number(host, if (i < args.len) args[i] else Value.undef);
}

// ToPrimitive(obj, number) for a heap OBJECT receiver: probe valueOf then toString (the number
// hint order), invoking the first callable one through the host's VM re-entry and returning its
// result when it is a primitive. A non-primitive (or non-callable) result falls through to the
// next method; if neither yields a primitive the value is undefined (the spec's TypeError, which
// this Value-returning coercion cannot raise). A method that THROWS is swallowed by the call
// boundary (this subset cannot re-raise a callback throw), so it reads as undefined too.
// ECMAScript ToNumber via the shared sec.7.1.4 abstract operation: an object OR array routes
// through ToPrimitive (running a user valueOf/toString in spec order), then the primitive is
// converted. A thrown coercion stages its value on the host - this returns NaN, and the calling
// native sees the pending throw after it returns and propagates it (instead of swallowing it).
fn coerce_number(host: *Host, v: Value) f64 {
    return abstract_ops.to_number(host, v) catch std.math.nan(f64);
}

fn math_random(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(host.random_seeded); // the host must seed Math.random (Engine.set_random_seed)
    const x = host.random_prng.random().float(f64);
    assert(x >= 0);
    assert(x < 1);
    return Value.num(x);
}

fn math_floor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@floor(math_arg(ctx, args, 0)));
}
fn math_ceil(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@ceil(math_arg(ctx, args, 0)));
}
fn math_round(ctx: *anyopaque, _: Value, args: []const Value) Value {
    // JS rounds to the closest integer with ties going toward +Infinity. The naive `floor(x+0.5)`
    // is WRONG at the precision edges: for x just below 0.5 the sum rounds up to 1.0 (round-half-
    // to-even on the add), and for a large integral x the +0.5 perturbs it - so compute the
    // fraction against `floor(x)` directly instead. NaN, the infinities, and +/-0 pass through
    // unchanged (Math.round(-0) stays -0); an already-integral x returns itself; an x in (-0.5, 0)
    // rounds to -0 (the general fold would yield +0, losing the sign).
    const x = math_arg(ctx, args, 0);
    if (std.math.isNan(x) or std.math.isInf(x) or x == 0) return Value.num(x);
    if (@floor(x) == x) return Value.num(x);
    if (x < 0 and x >= -0.5) return Value.num(-0.0);
    const lower = @floor(x);
    return Value.num(if (x - lower >= 0.5) lower + 1 else lower);
}
fn math_abs(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@abs(math_arg(ctx, args, 0)));
}
fn math_sqrt(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@sqrt(math_arg(ctx, args, 0)));
}
fn math_pow(ctx: *anyopaque, _: Value, args: []const Value) Value {
    // ToNumber(base) then ToNumber(exponent): Zig evaluates call arguments left-to-right, so the
    // base's valueOf runs before the exponent's (the spec's coercion order).
    return Value.num(std.math.pow(f64, math_arg(ctx, args, 0), math_arg(ctx, args, 1)));
}

// The transcendental 1-ary natives. Each delegates to the LLVM intrinsic / std.math, which
// already follow the IEEE-754 + ECMAScript edge cases (NaN -> NaN, +/-0 preserved, the +/-
// Infinity and out-of-domain results), so no special-casing is needed here.
fn math_sin(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@sin(math_arg(ctx, args, 0)));
}
fn math_cos(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@cos(math_arg(ctx, args, 0)));
}
fn math_tan(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.tan(math_arg(ctx, args, 0)));
}
fn math_asin(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.asin(math_arg(ctx, args, 0)));
}
fn math_acos(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.acos(math_arg(ctx, args, 0)));
}
fn math_atan(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.atan(math_arg(ctx, args, 0)));
}
fn math_atan2(ctx: *anyopaque, _: Value, args: []const Value) Value {
    // JS order is atan2(y, x); std.math.atan2(y, x) matches, and Zig coerces y before x.
    return Value.num(std.math.atan2(math_arg(ctx, args, 0), math_arg(ctx, args, 1)));
}
fn math_sinh(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.sinh(math_arg(ctx, args, 0)));
}
fn math_cosh(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.cosh(math_arg(ctx, args, 0)));
}
fn math_tanh(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.tanh(math_arg(ctx, args, 0)));
}
fn math_asinh(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.asinh(math_arg(ctx, args, 0)));
}
fn math_acosh(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.acosh(math_arg(ctx, args, 0)));
}
fn math_atanh(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.atanh(math_arg(ctx, args, 0)));
}
fn math_exp(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@exp(math_arg(ctx, args, 0)));
}
fn math_expm1(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.expm1(math_arg(ctx, args, 0)));
}
fn math_log(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@log(math_arg(ctx, args, 0)));
}
fn math_log2(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@log2(math_arg(ctx, args, 0)));
}
fn math_log10(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@log10(math_arg(ctx, args, 0)));
}
fn math_log1p(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.log1p(math_arg(ctx, args, 0)));
}
fn math_cbrt(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.cbrt(math_arg(ctx, args, 0)));
}
fn math_trunc(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@trunc(math_arg(ctx, args, 0)));
}

// Math.fround: round to the nearest single-precision value, then widen back. @floatCast uses
// round-to-nearest-even and propagates NaN, the signed zeros, and an out-of-f32-range magnitude
// to +/-Infinity - exactly the spec result.
fn math_fround(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const x = math_arg(ctx, args, 0);
    const narrowed: f32 = @floatCast(x);
    return Value.num(@as(f64, narrowed));
}

// Math.sign: +1 for a positive, -1 for a negative, and the input itself for NaN/+0/-0 so the
// signed zero and NaN are preserved.
fn math_sign(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const x = math_arg(ctx, args, 0);
    if (std.math.isNan(x)) return Value.num(x);
    if (x > 0) return Value.num(1);
    if (x < 0) return Value.num(-1);
    assert(x == 0); // only +0 / -0 remain; return x to keep the sign
    return Value.num(x);
}

// ECMAScript ToUint32: NaN, +/-0, and +/-Infinity map to 0; otherwise truncate toward zero and
// reduce modulo 2^32 into [0, 2^32). @mod's result carries the (positive) divisor's sign, which
// is the spec's unsigned wrap.
fn to_uint32(n: f64) u32 {
    if (!std.math.isFinite(n) or n == 0) return 0;
    const truncated = @trunc(n);
    const wrapped = @mod(truncated, 4294967296.0);
    assert(wrapped >= 0);
    assert(wrapped < 4294967296.0);
    return @intFromFloat(wrapped);
}

// Math.clz32: the count of leading zero bits in ToUint32(x); @clz(0) is 32.
fn math_clz32(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const bits = to_uint32(math_arg(ctx, args, 0));
    const leading: u32 = @clz(bits);
    assert(leading <= 32);
    assert(bits != 0 or leading == 32);
    return Value.num(@floatFromInt(leading));
}

// Math.imul: the low 32 bits of the product of ToUint32 of each argument, reinterpreted as a
// signed 32-bit integer.
fn math_imul(ctx: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    const a = to_uint32(math_arg(ctx, args, 0));
    const b = to_uint32(math_arg(ctx, args, 1));
    const product: u32 = a *% b; // wraps modulo 2^32
    const signed: i32 = @bitCast(product);
    return Value.num(@floatFromInt(signed));
}

// Math.hypot(...values): sqrt of the sum of squares. Per spec a +/-Infinity argument wins
// (returns +Infinity even alongside a NaN), then a NaN yields NaN; all-zero yields +0. The sum
// is scaled by the largest magnitude so a large or tiny set neither overflows nor underflows.
fn math_hypot(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    var coerced: [limits.call_args_max]f64 = undefined;
    var any_inf = false;
    var any_nan = false;
    var max: f64 = 0;
    for (args, 0..) |a, i| {
        // ToNumber each argument IN ORDER through the shared abstract op (an object re-enters
        // valueOf/toString); a throwing coercion stages on the host and propagates after return.
        const x = coerce_number(host, a);
        coerced[i] = x;
        if (std.math.isInf(x)) any_inf = true;
        if (std.math.isNan(x)) any_nan = true;
        const magnitude = @abs(x);
        if (magnitude > max) max = magnitude;
    }
    if (any_inf) return Value.num(std.math.inf(f64));
    if (any_nan) return Value.num(std.math.nan(f64));
    if (max == 0) return Value.num(0); // every argument was +/-0
    var sum: f64 = 0;
    for (coerced[0..args.len]) |x| {
        const ratio = x / max;
        sum += ratio * ratio;
    }
    assert(sum >= 0);
    return Value.num(max * @sqrt(sum));
}

// Math.min()/max() are variadic; with no argument they are +/-Infinity, and any NaN argument
// makes the result NaN. Per spec EVERY argument is ToNumber-coerced FIRST (in order, so a user
// valueOf runs even after a NaN is seen), then the extremum is folded - a coercion abruptly
// completing is out of subset (a callback throw is swallowed at the re-entry boundary). The
// signed zero is honored: min treats -0 as below +0, max treats +0 as above -0.
fn math_min(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    var coerced: [limits.call_args_max]f64 = undefined;
    for (args, 0..) |a, i| coerced[i] = coerce_number(host, a);
    var m: f64 = std.math.inf(f64);
    for (coerced[0..args.len]) |x| {
        if (std.math.isNan(x)) return Value.num(std.math.nan(f64));
        if (x == 0 and m == 0) {
            if (std.math.signbit(x)) m = x; // a -0 wins over a +0 lowest
        } else if (x < m) m = x;
    }
    return Value.num(m);
}
fn math_max(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    var coerced: [limits.call_args_max]f64 = undefined;
    for (args, 0..) |a, i| coerced[i] = coerce_number(host, a);
    var m: f64 = -std.math.inf(f64);
    for (coerced[0..args.len]) |x| {
        if (std.math.isNan(x)) return Value.num(std.math.nan(f64));
        if (x == 0 and m == 0) {
            if (!std.math.signbit(x)) m = x; // a +0 wins over a -0 highest
        } else if (x > m) m = x;
    }
    return Value.num(m);
}

fn define_math_data(
    heap: *gc.Heap,
    obj: *Object,
    name: []const u8,
    v: Value,
    flags: u8,
) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    value.define(heap, obj, key, v, flags) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

fn register_math_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&math_floor, "floor", 1);
    try heap.register_native_meta(&math_ceil, "ceil", 1);
    try heap.register_native_meta(&math_round, "round", 1);
    try heap.register_native_meta(&math_abs, "abs", 1);
    try heap.register_native_meta(&math_sqrt, "sqrt", 1);
    try heap.register_native_meta(&math_pow, "pow", 2);
    try heap.register_native_meta(&math_min, "min", 2);
    try heap.register_native_meta(&math_max, "max", 2);
    try heap.register_native_meta(&math_sin, "sin", 1);
    try heap.register_native_meta(&math_cos, "cos", 1);
    try heap.register_native_meta(&math_tan, "tan", 1);
    try heap.register_native_meta(&math_asin, "asin", 1);
    try heap.register_native_meta(&math_acos, "acos", 1);
    try heap.register_native_meta(&math_atan, "atan", 1);
    try heap.register_native_meta(&math_atan2, "atan2", 2);
    try heap.register_native_meta(&math_sinh, "sinh", 1);
    try heap.register_native_meta(&math_cosh, "cosh", 1);
    try heap.register_native_meta(&math_tanh, "tanh", 1);
    try heap.register_native_meta(&math_asinh, "asinh", 1);
    try heap.register_native_meta(&math_acosh, "acosh", 1);
    try heap.register_native_meta(&math_atanh, "atanh", 1);
    try heap.register_native_meta(&math_exp, "exp", 1);
    try heap.register_native_meta(&math_expm1, "expm1", 1);
    try heap.register_native_meta(&math_log, "log", 1);
    try heap.register_native_meta(&math_log2, "log2", 1);
    try heap.register_native_meta(&math_log10, "log10", 1);
    try heap.register_native_meta(&math_log1p, "log1p", 1);
    try heap.register_native_meta(&math_cbrt, "cbrt", 1);
    try heap.register_native_meta(&math_hypot, "hypot", 2);
    try heap.register_native_meta(&math_sign, "sign", 1);
    try heap.register_native_meta(&math_trunc, "trunc", 1);
    try heap.register_native_meta(&math_fround, "fround", 1);
    try heap.register_native_meta(&math_clz32, "clz32", 1);
    try heap.register_native_meta(&math_imul, "imul", 2);
    try heap.register_native_meta(&math_random, "random", 0);
}

/// Builds the `Math` namespace object (floor/ceil/round/abs/sqrt/pow/min/max) on the
/// GC heap, structurally like the console object: native functions under named
/// properties, no prototype model.
pub fn build_math(heap: *gc.Heap) gc.Error!*Object {
    try register_math_meta(heap);
    const math = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(math));
    try math.set_named(heap, "floor", Value.from_native(&math_floor));
    try math.set_named(heap, "ceil", Value.from_native(&math_ceil));
    try math.set_named(heap, "round", Value.from_native(&math_round));
    try math.set_named(heap, "abs", Value.from_native(&math_abs));
    try math.set_named(heap, "sqrt", Value.from_native(&math_sqrt));
    try math.set_named(heap, "pow", Value.from_native(&math_pow));
    try math.set_named(heap, "min", Value.from_native(&math_min));
    try math.set_named(heap, "max", Value.from_native(&math_max));
    try math.set_named(heap, "sin", Value.from_native(&math_sin));
    try math.set_named(heap, "cos", Value.from_native(&math_cos));
    try math.set_named(heap, "tan", Value.from_native(&math_tan));
    try math.set_named(heap, "asin", Value.from_native(&math_asin));
    try math.set_named(heap, "acos", Value.from_native(&math_acos));
    try math.set_named(heap, "atan", Value.from_native(&math_atan));
    try math.set_named(heap, "atan2", Value.from_native(&math_atan2));
    try math.set_named(heap, "sinh", Value.from_native(&math_sinh));
    try math.set_named(heap, "cosh", Value.from_native(&math_cosh));
    try math.set_named(heap, "tanh", Value.from_native(&math_tanh));
    try math.set_named(heap, "asinh", Value.from_native(&math_asinh));
    try math.set_named(heap, "acosh", Value.from_native(&math_acosh));
    try math.set_named(heap, "atanh", Value.from_native(&math_atanh));
    try math.set_named(heap, "exp", Value.from_native(&math_exp));
    try math.set_named(heap, "expm1", Value.from_native(&math_expm1));
    try math.set_named(heap, "log", Value.from_native(&math_log));
    try math.set_named(heap, "log2", Value.from_native(&math_log2));
    try math.set_named(heap, "log10", Value.from_native(&math_log10));
    try math.set_named(heap, "log1p", Value.from_native(&math_log1p));
    try math.set_named(heap, "cbrt", Value.from_native(&math_cbrt));
    try math.set_named(heap, "hypot", Value.from_native(&math_hypot));
    try math.set_named(heap, "sign", Value.from_native(&math_sign));
    try math.set_named(heap, "trunc", Value.from_native(&math_trunc));
    try math.set_named(heap, "fround", Value.from_native(&math_fround));
    try math.set_named(heap, "clz32", Value.from_native(&math_clz32));
    try math.set_named(heap, "imul", Value.from_native(&math_imul));
    try math.set_named(heap, "random", Value.from_native(&math_random));
    try define_math_data(heap, math, "E", Value.num(std.math.e), 0);
    try define_math_data(heap, math, "PI", Value.num(std.math.pi), 0);
    try define_math_data(heap, math, "LN2", Value.num(std.math.ln2), 0);
    try define_math_data(heap, math, "LN10", Value.num(std.math.ln10), 0);
    try define_math_data(heap, math, "LOG2E", Value.num(std.math.log2e), 0);
    try define_math_data(heap, math, "LOG10E", Value.num(std.math.log10e), 0);
    try define_math_data(heap, math, "SQRT2", Value.num(std.math.sqrt2), 0);
    try define_math_data(heap, math, "SQRT1_2", Value.num(std.math.sqrt1_2), 0);
    assert(math.shape.prop_count == 43);
    return math;
}

/// Registers the `Math` namespace as a global - a native namespace object, like console:
/// opt-in, so a host pays for it only when it asks (a bare engine builds no globals).
pub fn register_math(globals: *Globals, heap: *gc.Heap) !void {
    const math = try build_math(heap);
    try host_iface.define_global(globals, heap, "Math", Value.ref(math));
}

test "engine: Math namespace functions" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    var engine = try engine_mod.Engine.init(ta);
    defer engine.deinit();
    try engine_mod.register_math(&engine);
    const Case = struct { src: []const u8, want: f64 };
    const cases = [_]Case{
        .{ .src = "Math.floor(2.7);", .want = 2 },
        .{ .src = "Math.ceil(2.1);", .want = 3 },
        .{ .src = "Math.round(2.5);", .want = 3 }, // half rounds toward +Infinity
        .{ .src = "Math.round(-2.5);", .want = -2 },
        .{ .src = "Math.abs(-4);", .want = 4 },
        .{ .src = "Math.sqrt(9);", .want = 3 },
        .{ .src = "Math.pow(2, 10);", .want = 1024 },
        .{ .src = "Math.min(3, 1, 2);", .want = 1 },
        .{ .src = "Math.max(3, 1, 2);", .want = 3 },
    };
    for (cases) |c| {
        try engine.run(c.src);
        try std.testing.expectEqual(c.want, engine.completion().as_number());
    }
    // A missing argument is undefined -> NaN.
    try engine.run("Math.floor();");
    try std.testing.expect(std.math.isNan(engine.completion().as_number()));
}

test "Math native metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "Math.floor.name + ':' + String(Math.floor.length)", "floor:1" },
        .{ "Math.pow.name + ':' + String(Math.pow.length)", "pow:2" },
        .{ "Math.min.name + ':' + String(Math.min.length)", "min:2" },
        .{ "Math.max.name + ':' + String(Math.max.length)", "max:2" },
        .{ "Math.hypot.name + ':' + String(Math.hypot.length)", "hypot:2" },
        .{ "Math.imul.name + ':' + String(Math.imul.length)", "imul:2" },
        .{ "Math.clz32.name + ':' + String(Math.clz32.length)", "clz32:1" },
        .{
            "var d=Object.getOwnPropertyDescriptor(Math.atan2,'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+ " ++
                "String(d.configurable)",
            "2:false:false:true",
        },
        .{
            "Math.sin.length='x'; Math.sin.name='y';" ++
                "Math.sin.name+':'+String(Math.sin.length)",
            "sin:1",
        },
        .{
            "delete Math.cos.length; Math.cos.length='x'; Math.cos.length='y';" ++
                "String(Math.cos.length)+':'+String(Object.keys(Math.cos))",
            "y:length",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Math: the extended numeric battery matches the stack oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // expect_fn_num drives the register backend AND the stack oracle and asserts byte-identical
    // completions; NaN is compared by predicate. Each case has an EXACT rational result so the
    // assertion is precision-independent.
    const Case = struct { src: []const u8, want: f64 };
    const cases = [_]Case{
        .{ .src = "Math.sin(0)", .want = 0 },
        .{ .src = "Math.cos(0)", .want = 1 },
        .{ .src = "Math.tan(0)", .want = 0 },
        .{ .src = "Math.asin(0)", .want = 0 },
        .{ .src = "Math.acos(1)", .want = 0 },
        .{ .src = "Math.atan(0)", .want = 0 },
        .{ .src = "Math.atan2(0, -1)", .want = std.math.pi },
        .{ .src = "Math.sinh(0)", .want = 0 },
        .{ .src = "Math.cosh(0)", .want = 1 },
        .{ .src = "Math.tanh(0)", .want = 0 },
        .{ .src = "Math.asinh(0)", .want = 0 },
        .{ .src = "Math.acosh(1)", .want = 0 },
        .{ .src = "Math.atanh(0)", .want = 0 },
        .{ .src = "Math.exp(0)", .want = 1 },
        .{ .src = "Math.expm1(0)", .want = 0 },
        .{ .src = "Math.log(1)", .want = 0 },
        .{ .src = "Math.log2(8)", .want = 3 },
        .{ .src = "Math.log10(1000)", .want = 3 },
        .{ .src = "Math.log1p(0)", .want = 0 },
        .{ .src = "Math.cbrt(27)", .want = 3 },
        .{ .src = "Math.cbrt(-8)", .want = -2 },
        .{ .src = "Math.hypot(3, 4)", .want = 5 },
        .{ .src = "Math.hypot(3, 4, 12)", .want = 13 },
        .{ .src = "Math.hypot()", .want = 0 },
        .{ .src = "Math.sign(5)", .want = 1 },
        .{ .src = "Math.sign(-3)", .want = -1 },
        .{ .src = "Math.sign(0)", .want = 0 },
        .{ .src = "Math.trunc(4.7)", .want = 4 },
        .{ .src = "Math.trunc(-4.7)", .want = -4 },
        .{ .src = "Math.fround(1.5)", .want = 1.5 },
        .{ .src = "Math.clz32(1)", .want = 31 },
        .{ .src = "Math.clz32(0)", .want = 32 },
        .{ .src = "Math.imul(3, 4)", .want = 12 },
        .{ .src = "Math.imul(-1, 8)", .want = -8 },
        // Out-of-domain and the +/-Infinity edges return NaN / +/-Infinity.
        .{ .src = "Math.acos(2)", .want = std.math.nan(f64) },
        .{ .src = "Math.asin(2)", .want = std.math.nan(f64) },
        .{ .src = "Math.log(-1)", .want = std.math.nan(f64) },
        .{ .src = "Math.atanh(2)", .want = std.math.nan(f64) },
        .{ .src = "Math.log(0)", .want = -std.math.inf(f64) },
        // Hypot with an Infinity wins over a NaN argument.
        .{ .src = "Math.hypot(Infinity, NaN)", .want = std.math.inf(f64) },
        // The constants.
        .{ .src = "Math.E", .want = std.math.e },
        .{ .src = "Math.PI", .want = std.math.pi },
        .{ .src = "Math.LN2", .want = std.math.ln2 },
        .{ .src = "Math.LN10", .want = std.math.ln10 },
        .{ .src = "Math.LOG2E", .want = std.math.log2e },
        .{ .src = "Math.LOG10E", .want = std.math.log10e },
        .{ .src = "Math.SQRT2", .want = std.math.sqrt2 },
        .{ .src = "Math.SQRT1_2", .want = std.math.sqrt1_2 },
    };
    for (cases) |c| try engine_mod.expect_fn_num(ta, c.src, c.want);
}

test "Math: the signed-zero, NaN, and Infinity edges render identically on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // String(...) is byte-compared across the two backends, so these pin the exact -0 / NaN /
    // Infinity results the spec mandates (a -0 is observed through 1 / x -> -Infinity).
    const cases = [_][2][]const u8{
        .{ "String(Math.sign(-0))", "0" }, // -0 stringifies to "0"
        .{ "String(1 / Math.sign(-0))", "-Infinity" }, // ...but it is truly -0
        .{ "String(1 / Math.trunc(-0))", "-Infinity" },
        .{ "String(1 / Math.cbrt(-0))", "-Infinity" },
        .{ "String(1 / Math.sin(-0))", "-Infinity" },
        .{ "String(1 / Math.atan(-0))", "-Infinity" },
        .{ "String(Math.cos(0))", "1" },
        .{ "String(Math.sqrt(-1))", "NaN" },
        .{ "String(Math.acos(2))", "NaN" },
        .{ "String(Math.log(0))", "-Infinity" },
        .{ "String(Math.exp(-Infinity))", "0" },
        .{ "String(Math.atanh(1))", "Infinity" },
        .{ "String(Math.sign(Infinity))", "1" },
        .{ "String(Math.fround(Number.MAX_VALUE))", "Infinity" },
        .{ "String(Math.hypot(3, 4, 12))", "13" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Math: random draws from the host-seeded generator" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    var draws: [2][3]f64 = undefined;
    const seeds = [_]u64{ 7, 7 };
    for (seeds, 0..) |seed, i| {
        var engine = try engine_mod.Engine.init(ta);
        defer engine.deinit();
        try engine_mod.register_math(&engine);
        engine.set_random_seed(seed);
        for (&draws[i]) |*d| {
            try engine.run("Math.random();");
            d.* = engine.completion().as_number();
            try std.testing.expect(d.* >= 0 and d.* < 1);
        }
    }
    try std.testing.expectEqualSlices(f64, &draws[0], &draws[1]);
    try std.testing.expect(draws[0][0] != draws[0][1]);
    var other = try engine_mod.Engine.init(ta);
    defer other.deinit();
    try engine_mod.register_math(&other);
    other.set_random_seed(8);
    try other.run("Math.random();");
    try std.testing.expect(other.completion().as_number() != draws[0][0]);
}
