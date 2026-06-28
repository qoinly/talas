//! The `Math` namespace global (floor/ceil/round/abs/sqrt/pow/min/max). A native namespace
//! object like console: opt-in, no prototype model, dead-stripped when unused.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Globals = host_iface.Globals;

// The argument to a 1-ary Math native, coerced through JS ToNumber; a missing
// argument is undefined, which ToNumber maps to NaN.
fn math_arg(args: []const Value, i: usize) f64 {
    return value.to_number(if (i < args.len) args[i] else Value.undef);
}

fn math_floor(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@floor(math_arg(args, 0)));
}
fn math_ceil(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@ceil(math_arg(args, 0)));
}
fn math_round(_: *anyopaque, _: Value, args: []const Value) Value {
    // JS rounds a .5 toward +Infinity (floor(x + 0.5)), unlike @round which rounds
    // half away from zero.
    return Value.num(@floor(math_arg(args, 0) + 0.5));
}
fn math_abs(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@abs(math_arg(args, 0)));
}
fn math_sqrt(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(@sqrt(math_arg(args, 0)));
}
fn math_pow(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(std.math.pow(f64, math_arg(args, 0), math_arg(args, 1)));
}

// Math.min()/max() are variadic; with no argument they are +/-Infinity, and any
// NaN argument makes the result NaN.
fn math_min(_: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    var m: f64 = std.math.inf(f64);
    for (args) |a| {
        const x = value.to_number(a);
        if (std.math.isNan(x)) return Value.num(std.math.nan(f64));
        if (x < m) m = x;
    }
    return Value.num(m);
}
fn math_max(_: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    var m: f64 = -std.math.inf(f64);
    for (args) |a| {
        const x = value.to_number(a);
        if (std.math.isNan(x)) return Value.num(std.math.nan(f64));
        if (x > m) m = x;
    }
    return Value.num(m);
}

/// Builds the `Math` namespace object (floor/ceil/round/abs/sqrt/pow/min/max) on the
/// GC heap, structurally like the console object: native functions under named
/// properties, no prototype model.
pub fn build_math(heap: *gc.Heap) gc.Error!*Object {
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
    assert(math.shape.prop_count == 8);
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
