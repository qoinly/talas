//! The `Number` global (predicates + constants + parsing), the bare numeric globals
//! (parseInt/parseFloat/isNaN/isFinite), and the intrinsic `Number.prototype`
//! (toString/toFixed/valueOf), wired into heap.kind_proto. Opt-in, like Math.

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

const js_ws = common.js_ws;
const arg_at = common.arg_at;

const number_max_safe: f64 = 9007199254740991; // 2^53 - 1

// The reserved own key (leading NUL, unreachable from any lexer identifier) under which a Number
// wrapper object (`new Number(x)`, and Number.prototype itself) stores its boxed [[NumberData]].
const number_data_key = "\x00number_data";

// thisNumberValue: a primitive number is itself; a Number wrapper object unboxes its data slot;
// anything else has no number value (null). The Number.prototype methods coerce through this so
// they work both on a primitive receiver and on a `new Number(x)` / Number.prototype receiver.
fn this_number(host: *Host, this: Value) ?f64 {
    if (this.is(.number)) return this.as_number();
    if (this.is(.object)) {
        const v = this.as(Object).get_named(&host.heap.atoms, number_data_key);
        if (v.is(.number)) return v.as_number();
    }
    return null;
}

// thisNumberValue or a staged TypeError: a Number.prototype method requires a Number receiver
// (a primitive or a `new Number(x)` wrapper); a foreign `this` is a TypeError in the spec, now
// raised natively. The caller threads the null through `orelse return Value.undef`, and the VM
// re-raises the staged error after the native returns.
fn this_number_or_throw(host: *Host, this: Value) ?f64 {
    return this_number(host, this) orelse {
        host.throw_error(.type_error, "Number.prototype method called on a non-number");
        return null;
    };
}

// Surface an aborted coercion onto the native throw channel. A user valueOf/toString that THREW
// leaves its value in the backend's pending_exception, which host.to_primitive already bridged
// to pending_error - so it is left untouched. The abstract op's OWN "Cannot convert object to
// primitive value" abort, though, surfaces as a bare error.TypeError (a message, no JS object),
// so stage that spec TypeError natively when nothing is pending yet. A genuine OOM /
// determinism error stays unstaged for the VM's fatal path.
fn stage_coercion_abort(host: *Host, e: anyerror) void {
    if (e == error.TypeError and host.pending_error.is(.undef)) {
        host.throw_error(.type_error, "Cannot convert object to primitive value");
    }
}

// Re-entrant ToNumber routed through the shared sec.7.1.4 abstract op: a non-primitive goes through
// ToPrimitive(number), running a user valueOf/toString in spec order (a throwing one propagates its
// value), then the primitive is converted - so one correct operation fixes the object/array operand
// and throwing-coercion edges for every Number coercion at once. The abstract op DEFERS
// ToNumber(Symbol) to NaN (a documented F1 gap), so a DIRECT Symbol argument is given its spec
// TypeError here; a Symbol produced by a user valueOf still funnels to NaN, the same gap the op
// carries. Returns null to ABORT - a staged throw the VM re-raises after the native returns.
fn to_number_arg(host: *Host, v: Value) ?f64 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a number");
        return null;
    }
    return abstract_ops.to_number(host, v) catch |e| {
        stage_coercion_abort(host, e);
        return null;
    };
}

// Re-entrant ToIntegerOrInfinity routed through the shared sec.7.1.5 abstract op (ToNumber,
// then NaN -> 0, the infinities pass through, a finite number truncates toward zero), with the same
// DIRECT-Symbol TypeError guard. The radix of toString and the digit argument of
// toFixed/toExponential/toPrecision share this.
fn to_integer_arg(host: *Host, v: Value) ?f64 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a number");
        return null;
    }
    return abstract_ops.to_integer_or_infinity(host, v) catch |e| {
        stage_coercion_abort(host, e);
        return null;
    };
}

// The Number.isX predicates do NOT coerce: a non-number argument is always false. (The
// bare-global isNaN/isFinite below DO coerce through ToNumber - a separate contract.)
fn number_is_finite(_: *anyopaque, _: Value, args: []const Value) Value {
    const v = arg_at(args, 0);
    return Value.from_bool(v.is(.number) and std.math.isFinite(v.as_number()));
}

fn number_is_nan(_: *anyopaque, _: Value, args: []const Value) Value {
    const v = arg_at(args, 0);
    return Value.from_bool(v.is(.number) and std.math.isNan(v.as_number()));
}

fn number_is_integer(_: *anyopaque, _: Value, args: []const Value) Value {
    const v = arg_at(args, 0);
    if (!v.is(.number)) return Value.from_bool(false);
    const n = v.as_number();
    return Value.from_bool(std.math.isFinite(n) and @floor(n) == n);
}

fn number_is_safe_integer(_: *anyopaque, _: Value, args: []const Value) Value {
    const v = arg_at(args, 0);
    if (!v.is(.number)) return Value.from_bool(false);
    const n = v.as_number();
    return Value.from_bool(std.math.isFinite(n) and @floor(n) == n and @abs(n) <= number_max_safe);
}

// The bare global isNaN / isFinite coerce their argument through ToNumber first.
pub fn global_is_nan(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.from_bool(std.math.isNan(value.to_number(arg_at(args, 0))));
}

pub fn global_is_finite(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.from_bool(std.math.isFinite(value.to_number(arg_at(args, 0))));
}

fn digit_value(c: u8) u32 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'z' => c - 'a' + 10,
        'A'...'Z' => c - 'A' + 10,
        else => 99, // not a base-36 digit: >= any radix, so it ends the scan
    };
}

// JS parseInt: leading whitespace, an optional sign, an optional 0x prefix, then the run of
// digits valid in the radix; the first invalid character ends the scan. No valid digit is NaN.
fn parse_int_impl(text: []const u8, radix_arg: f64) f64 {
    var s = std.mem.trimStart(u8, text, js_ws);
    var negative = false;
    if (s.len > 0 and (s[0] == '+' or s[0] == '-')) {
        negative = s[0] == '-';
        s = s[1..];
    }
    var radix: u32 = 0;
    if (radix_arg != 0) {
        if (radix_arg < 2 or radix_arg > 36) return std.math.nan(f64);
        radix = @intFromFloat(radix_arg);
    }
    const hex_prefix = (radix == 0 or radix == 16) and s.len >= 2 and s[0] == '0';
    if (hex_prefix and (s[1] == 'x' or s[1] == 'X')) {
        s = s[2..];
        radix = 16;
    }
    if (radix == 0) radix = 10;
    assert(radix >= 2);
    assert(radix <= 36);
    var any = false;
    var acc: f64 = 0;
    const radf: f64 = @floatFromInt(radix);
    for (s) |c| {
        if (digit_value(c) >= radix) break;
        acc = acc * radf + @as(f64, @floatFromInt(digit_value(c)));
        any = true;
    }
    if (!any) return std.math.nan(f64);
    return if (negative) -acc else acc;
}

// The length of the longest leading decimal-literal prefix (sign, digits, fraction,
// exponent) or an Infinity word; 0 if the start is not a number.
fn scan_float_prefix(s: []const u8) usize {
    var i: usize = 0;
    if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
    if (std.mem.startsWith(u8, s[i..], "Infinity")) return i + "Infinity".len;
    var saw_digit = false;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) saw_digit = true;
    if (i < s.len and s[i] == '.') {
        i += 1;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) saw_digit = true;
    }
    if (!saw_digit) return 0;
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        var j = i + 1;
        if (j < s.len and (s[j] == '+' or s[j] == '-')) j += 1;
        var exp_digit = false;
        while (j < s.len and s[j] >= '0' and s[j] <= '9') : (j += 1) exp_digit = true;
        if (exp_digit) i = j; // an exponent counts only when it carries digits
    }
    return i;
}

fn parse_float_impl(text: []const u8) f64 {
    const s = std.mem.trimStart(u8, text, js_ws);
    const prefix = scan_float_prefix(s);
    if (prefix == 0) return std.math.nan(f64);
    assert(prefix <= s.len);
    return std.fmt.parseFloat(f64, s[0..prefix]) catch std.math.nan(f64);
}

// parseInt(string, radix): ToString(string) FIRST (spec order), then ToIntegerOrInfinity(radix),
// both routed through the shared abstract ops so an OBJECT argument re-enters valueOf/toString
// and a throwing coercion propagates (a staged throw the VM re-raises). The owned coerced string is
// released after the scan.
pub fn js_parse_int(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const str_val = abstract_ops.to_string(host, arg_at(args, 0)) catch |e| {
        stage_coercion_abort(host, e);
        return Value.num(std.math.nan(f64));
    };
    defer gc.drop(host.heap, str_val);
    const radix = to_integer_arg(host, arg_at(args, 1)) orelse return Value.undef;
    return Value.num(parse_int_impl(str_val.as(value.String).bytes, radix));
}

// parseFloat(string): ToString(string) routed through the shared abstract op (an OBJECT re-enters
// valueOf/toString, a throwing coercion propagates). The owned coerced string is released after.
pub fn js_parse_float(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const str_val = abstract_ops.to_string(host, arg_at(args, 0)) catch |e| {
        stage_coercion_abort(host, e);
        return Value.num(std.math.nan(f64));
    };
    defer gc.drop(host.heap, str_val);
    return Value.num(parse_float_impl(str_val.as(value.String).bytes));
}

fn number_value_of(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const n = this_number_or_throw(host, this) orelse return Value.undef;
    return Value.num(n); // a number is an immediate - no refcount to balance
}

const radix_digits = "0123456789abcdefghijklmnopqrstuvwxyz";

// Number.prototype.toString in a base other than 10. NaN / Infinity keep their words; the
// integer part is built MSB-last in a fixed buffer, the fraction is a bounded expansion.
fn number_to_radix(arena: std.mem.Allocator, n: f64, radix: u8) std.mem.Allocator.Error![]const u8 {
    assert(radix >= 2);
    assert(radix <= 36);
    if (std.math.isNan(n)) return "NaN";
    if (std.math.isInf(n)) return if (n < 0) "-Infinity" else "Infinity";
    var buf: std.ArrayList(u8) = .empty;
    var x = n;
    if (x < 0) {
        try buf.append(arena, '-');
        x = -x;
    }
    const radf: f64 = @floatFromInt(radix);
    var int_part = @floor(x);
    var tmp: [1100]u8 = undefined; // bounds the integer digit count for any f64 / radix >= 2
    var len: usize = 0;
    if (int_part == 0) {
        tmp[0] = '0';
        len = 1;
    }
    while (int_part >= 1 and len < tmp.len) : (len += 1) {
        const d: usize = @intFromFloat(@mod(int_part, radf));
        assert(d < radix);
        tmp[len] = radix_digits[d];
        int_part = @floor(int_part / radf);
    }
    var k = len;
    while (k > 0) : (k -= 1) try buf.append(arena, tmp[k - 1]);
    var frac = x - @floor(x);
    if (frac > 0) {
        try buf.append(arena, '.');
        var count: usize = 0;
        while (frac > 0 and count < 52) : (count += 1) {
            frac *= radf;
            const d: usize = @intFromFloat(@floor(frac));
            assert(d < radix);
            try buf.append(arena, radix_digits[d]);
            frac -= @floor(frac);
        }
    }
    return buf.items;
}

fn number_to_string_method(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const n = this_number_or_throw(host, this) orelse return Value.undef;
    const radix_arg = arg_at(args, 0);
    if (radix_arg.is(.undef)) {
        const text = value.number_to_string(host.arena, n) catch return Value.undef;
        const s = value.new_string(host.heap, text) catch return Value.undef;
        return Value.ref(s);
    }
    const r = to_integer_arg(host, radix_arg) orelse return Value.undef; // object re-enters
    if (r < 2 or r > 36) { // spec: a radix outside [2, 36] is a RangeError
        host.throw_error(.range_error, "toString() radix must be between 2 and 36");
        return Value.undef;
    }
    assert(r >= 2);
    assert(r <= 36);
    const radix: u8 = @intFromFloat(r);
    const text = if (radix == 10)
        value.number_to_string(host.arena, n) catch return Value.undef
    else
        number_to_radix(host.arena, n, radix) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Number.prototype.toFixed(digits): fixed-point text with `digits` fractional places.
// Magnitudes at or above 1e21 fall back to ToString, matching the spec.
fn number_to_fixed(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw_n = this_number_or_throw(host, this) orelse return Value.undef;
    const n = if (raw_n == 0) @as(f64, 0) else raw_n; // -0 prints without a sign (x < 0 is false)
    const digits_f = to_integer_arg(host, arg_at(args, 0)) orelse return Value.undef;
    if (digits_f < 0 or digits_f > 100) { // spec: digits outside [0, 100] is a RangeError
        host.throw_error(.range_error, "toFixed() digits argument must be between 0 and 100");
        return Value.undef;
    }
    assert(digits_f >= 0);
    assert(digits_f <= 100);
    const digits: usize = @intFromFloat(digits_f);
    const text = if (std.math.isNan(n) or @abs(n) >= 1e21)
        value.number_to_string(host.arena, n) catch return Value.undef
    else
        std.fmt.allocPrint(host.arena, "{d:.[1]}", .{ n, digits }) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// JS spells a non-negative exponent with an explicit '+', which Zig's {e} omits; insert it so
// the text matches (e.g. Zig "1.5e3" -> "1.5e+3"). A negative exponent already carries its '-'.
fn fix_exponent_sign(arena: std.mem.Allocator, s: []const u8) std.mem.Allocator.Error![]const u8 {
    const e = std.mem.indexOfScalar(u8, s, 'e') orelse return s;
    if (e + 1 < s.len and (s[e + 1] == '+' or s[e + 1] == '-')) return s;
    var buf: std.ArrayList(u8) = .empty;
    try buf.appendSlice(arena, s[0 .. e + 1]);
    try buf.append(arena, '+');
    try buf.appendSlice(arena, s[e + 1 ..]);
    return buf.items;
}

// Number.prototype.toExponential(digits): exponential notation with `digits` fractional digits,
// or as many as needed when the argument is absent. NaN / Infinity keep their words.
fn number_to_exponential(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw_n = this_number_or_throw(host, this) orelse return Value.undef;
    const n = if (raw_n == 0) @as(f64, 0) else raw_n; // -0 prints without a sign (x < 0 is false)
    // spec step 2: ToIntegerOrInfinity(fractionDigits) runs BEFORE the NaN/Infinity short-circuit,
    // so a Symbol/abrupt fractionDigits throws even on a NaN or Infinity receiver. The coercion is
    // hoisted above the finite check (and re-checked there only to skip the digit count).
    const digits_arg = arg_at(args, 0);
    const has_digits = !digits_arg.is(.undef);
    const d = if (has_digits) (to_integer_arg(host, digits_arg) orelse return Value.undef) else 0;
    if (has_digits and (d < 0 or d > 100)) {
        host.throw_error(.range_error, "toExponential() argument must be between 0 and 100");
        return Value.undef;
    }
    if (!std.math.isFinite(n)) {
        const text = value.number_to_string(host.arena, n) catch return Value.undef;
        const s = value.new_string(host.heap, text) catch return Value.undef;
        return Value.ref(s);
    }
    const raw = if (!has_digits)
        std.fmt.allocPrint(host.arena, "{e}", .{n}) catch return Value.undef
    else raw: {
        assert(d >= 0);
        assert(d <= 100);
        const dn: usize = @intFromFloat(d);
        break :raw std.fmt.allocPrint(host.arena, "{e:.[1]}", .{ n, dn }) catch return Value.undef;
    };
    const text = fix_exponent_sign(host.arena, raw) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Number.prototype.toLocaleString: this engine carries no locale data, so it formats like
// toString (base 10) - no digit grouping.
fn number_to_locale_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const n = this_number_or_throw(host, this) orelse return Value.undef;
    const text = value.number_to_string(host.arena, n) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Render finite `x` with exactly `p` significant digits, choosing exponential notation when
// the decimal exponent e < -6 or e >= p and fixed notation otherwise (the spec's e/p split).
// Zig's `{e:.[p-1]}` does the p-significant-digit rounding for us; its mantissa digits and
// exponent ARE the spec's digit run and e, so the rest is pure placement of the decimal point.
fn format_precision(
    arena: std.mem.Allocator,
    x_in: f64,
    p: usize,
) std.mem.Allocator.Error![]const u8 {
    assert(p >= 1);
    assert(p <= 100);
    var buf: std.ArrayList(u8) = .empty;
    var x = x_in;
    if (x < 0) {
        try buf.append(arena, '-');
        x = -x;
    }
    const raw = try std.fmt.allocPrint(arena, "{e:.[1]}", .{ x, p - 1 });
    const e_idx = std.mem.indexOfScalar(u8, raw, 'e') orelse raw.len;
    assert(e_idx < raw.len);
    const exp = std.fmt.parseInt(i32, raw[e_idx + 1 ..], 10) catch 0;
    // The p significant digits are the mantissa with its '.' removed (one leading digit).
    var digits: [101]u8 = undefined;
    var nd: usize = 0;
    for (raw[0..e_idx]) |c| if (c >= '0' and c <= '9') {
        assert(nd < digits.len);
        digits[nd] = c;
        nd += 1;
    };
    assert(nd == p);
    const e: i32 = exp;
    const pi: i32 = @intCast(p);
    if (e < -6 or e >= pi) {
        try buf.append(arena, digits[0]);
        if (p > 1) {
            try buf.append(arena, '.');
            try buf.appendSlice(arena, digits[1..p]);
        }
        try buf.append(arena, 'e');
        try buf.append(arena, if (e >= 0) '+' else '-');
        const mag: u32 = @intCast(if (e >= 0) e else -e);
        const tail = try std.fmt.allocPrint(arena, "{d}", .{mag});
        try buf.appendSlice(arena, tail);
    } else if (e >= 0) {
        const int_len: usize = @intCast(e + 1);
        assert(int_len <= p);
        try buf.appendSlice(arena, digits[0..int_len]);
        if (int_len < p) {
            try buf.append(arena, '.');
            try buf.appendSlice(arena, digits[int_len..p]);
        }
    } else {
        try buf.appendSlice(arena, "0.");
        var zeros: i32 = -e - 1;
        assert(zeros >= 0);
        while (zeros > 0) : (zeros -= 1) try buf.append(arena, '0');
        try buf.appendSlice(arena, digits[0..p]);
    }
    return buf.items;
}

// Number.prototype.toPrecision(precision): `precision` significant digits, in fixed or
// exponential form. An absent precision is ToString; NaN/Infinity keep their words; a
// precision outside [1,100] is a RangeError (now raised natively).
fn number_to_precision(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const n = this_number_or_throw(host, this) orelse return Value.undef;
    const prec_arg = arg_at(args, 0);
    if (prec_arg.is(.undef)) { // spec step 2: an absent precision is ToString(x)
        const text = value.number_to_string(host.arena, n) catch return Value.undef;
        const s = value.new_string(host.heap, text) catch return Value.undef;
        return Value.ref(s);
    }
    // spec step 3: ToInteger(precision) runs BEFORE the NaN/Infinity check and the range check, so
    // a present precision's valueOf is observed even on a NaN receiver (an object re-enters).
    const p_f = to_integer_arg(host, prec_arg) orelse return Value.undef;
    if (!std.math.isFinite(n)) { // spec step 4: NaN/Infinity is ToString, after the coercion
        const text = value.number_to_string(host.arena, n) catch return Value.undef;
        const s = value.new_string(host.heap, text) catch return Value.undef;
        return Value.ref(s);
    }
    if (p_f < 1 or p_f > 100) { // spec: precision outside [1, 100] is a RangeError
        host.throw_error(.range_error, "toPrecision() argument must be between 1 and 100");
        return Value.undef;
    }
    assert(p_f >= 1);
    assert(p_f <= 100);
    const p: usize = @intFromFloat(p_f);
    const text = format_precision(host.arena, n, p) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// The `Number` global called as a plain function: Number(x) coerces x to a number through
// ToNumber; with no argument it is +0. An OBJECT re-enters valueOf/toString, a Symbol or a failed
// ToPrimitive is a TypeError (staged natively, the native then returns undefined and the VM raises
// it). A number is an immediate, so nothing is refcounted.
fn js_number(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len == 0) return Value.num(0);
    const n = to_number_arg(host, args[0]) orelse return Value.undef;
    return Value.num(n);
}

// new Number(x): a Number wrapper object whose prototype is Number.prototype and whose reserved
// data slot boxes ToNumber(x) (or +0 with no argument). this_number unboxes it, so a
// Number.prototype method called on the wrapper sees the boxed primitive.
fn number_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const heap = host.heap;
    // ToNumber(x) FIRST (an object re-enters; a throw aborts before the wrapper is built).
    const n = if (args.len == 0) 0 else (to_number_arg(host, args[0]) orelse return Value.undef);
    const obj = value.new_object(heap) catch return Value.undef; // ref 1, returned to the VM
    if (heap.kind_proto[@intFromEnum(value.Kind.number)]) |p| {
        value.set_proto(heap, obj, p) catch {
            gc.drop(heap, Value.ref(obj));
            return Value.undef;
        };
    }
    obj.set_named(heap, number_data_key, Value.num(n)) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    return Value.ref(obj);
}

fn register_number_proto_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&number_to_string_method, "toString", 1);
    try heap.register_native_meta(&number_to_fixed, "toFixed", 1);
    try heap.register_native_meta(&number_to_precision, "toPrecision", 1);
    try heap.register_native_meta(&number_to_exponential, "toExponential", 1);
    try heap.register_native_meta(&number_to_locale_string, "toLocaleString", 0);
    try heap.register_native_meta(&number_value_of, "valueOf", 0);
}

pub fn build_number_proto(heap: *gc.Heap) gc.Error!*Object {
    try register_number_proto_meta(heap);
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "toString", Value.from_native(&number_to_string_method));
    try p.set_named(heap, "toFixed", Value.from_native(&number_to_fixed));
    try p.set_named(heap, "toPrecision", Value.from_native(&number_to_precision));
    try p.set_named(heap, "toExponential", Value.from_native(&number_to_exponential));
    try p.set_named(heap, "toLocaleString", Value.from_native(&number_to_locale_string));
    try p.set_named(heap, "valueOf", Value.from_native(&number_value_of));
    // Number.prototype is itself a Number exotic with [[NumberData]] +0, so a bare
    // Number.prototype.toString() / valueOf() resolves through this_number to "0" / 0.
    try p.set_named(heap, number_data_key, Value.num(0));
    assert(p.shape.prop_count == 7);
    return p;
}

fn define_ctor_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

fn define_number_ctor_data(heap: *gc.Heap, obj: *Object) gc.Error!void {
    try define_ctor_data(heap, obj, "length", Value.num(1));
    const name = try value.new_string(heap, "Number");
    define_ctor_data(heap, obj, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
}

fn define_number_constant(heap: *gc.Heap, obj: *Object, name: []const u8, n: f64) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    try value.define(heap, obj, key, Value.num(n), 0);
}

fn register_number_static_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&number_is_finite, "isFinite", 1);
    try heap.register_native_meta(&number_is_nan, "isNaN", 1);
    try heap.register_native_meta(&number_is_integer, "isInteger", 1);
    try heap.register_native_meta(&number_is_safe_integer, "isSafeInteger", 1);
    try heap.register_native_meta(&js_parse_int, "parseInt", 2);
    try heap.register_native_meta(&js_parse_float, "parseFloat", 1);
    try heap.register_native_meta(&global_is_nan, "isNaN", 1);
    try heap.register_native_meta(&global_is_finite, "isFinite", 1);
}

// Builds the `Number` namespace object: the static predicates/parsers, the numeric
// constants, and a `prototype` link to `proto` (which it dups - the kind_proto table owns
// the other ref). Structurally like Math, with number-valued properties added.
pub fn build_number(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    try register_number_static_meta(heap);
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    // The reserved call/construct handlers make `Number(x)` a ToNumber coercion and
    // `new Number(x)` a Number wrapper object (the data slot boxes [[NumberData]]).
    try o.set_named(heap, value.call_handler_key, Value.from_native(&js_number));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&number_construct));
    try define_number_ctor_data(heap, o);
    try o.set_named(heap, "isFinite", Value.from_native(&number_is_finite));
    try o.set_named(heap, "isNaN", Value.from_native(&number_is_nan));
    try o.set_named(heap, "isInteger", Value.from_native(&number_is_integer));
    try o.set_named(heap, "isSafeInteger", Value.from_native(&number_is_safe_integer));
    try o.set_named(heap, "parseInt", Value.from_native(&js_parse_int));
    try o.set_named(heap, "parseFloat", Value.from_native(&js_parse_float));
    try define_number_constant(heap, o, "MAX_SAFE_INTEGER", number_max_safe);
    try define_number_constant(heap, o, "MIN_SAFE_INTEGER", -number_max_safe);
    try define_number_constant(heap, o, "MAX_VALUE", std.math.floatMax(f64));
    try define_number_constant(heap, o, "MIN_VALUE", std.math.floatTrueMin(f64));
    try define_number_constant(heap, o, "EPSILON", std.math.floatEps(f64));
    try define_number_constant(heap, o, "POSITIVE_INFINITY", std.math.inf(f64));
    try define_number_constant(heap, o, "NEGATIVE_INFINITY", -std.math.inf(f64));
    try define_number_constant(heap, o, "NaN", std.math.nan(f64));
    gc.dup(Value.ref(proto));
    o.set_named(heap, "prototype", Value.ref(proto)) catch |err| {
        gc.drop(heap, Value.ref(proto)); // set keeps the caller's ref on its error path
        return err;
    };
    // The prototype.constructor back-link (a Number.prototype <-> Number reference cycle the
    // collector reclaims). The slot owns its own ref on the constructor object.
    gc.dup(Value.ref(o));
    proto.set_named(heap, "constructor", Value.ref(o)) catch |err| {
        gc.drop(heap, Value.ref(o));
        return err;
    };
    assert(o.shape.prop_count == 19);
    return o;
}

/// Registers the `Number` global: the namespace object (the isX predicates, the parsers, the
/// numeric constants) plus its `prototype` (toString/toFixed/valueOf), wired into kind_proto so
/// a primitive number resolves its methods. It also installs the bare numeric globals, which
/// the spec defines as the same functions (parseInt === Number.parseInt). Opt-in, like Math.
pub fn register_number(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_number_proto(heap); // rc1; kind_proto takes this ref at the end
    // Covers every fallible step below; on success set_kind_proto consumes the ref and no
    // error follows, so it never fires. number_obj keeps its own dup of proto alive.
    errdefer gc.drop(heap, Value.ref(proto));
    const number_obj = try build_number(heap, proto);
    try host_iface.define_global(globals, heap, "Number", Value.ref(number_obj));
    try host_iface.define_native(globals, heap, "parseInt", &js_parse_int);
    try host_iface.define_native(globals, heap, "parseFloat", &js_parse_float);
    try host_iface.define_native(globals, heap, "isNaN", &global_is_nan);
    try host_iface.define_native(globals, heap, "isFinite", &global_is_finite);
    // The numeric value-property globals (spec 19.1): bare `Infinity` and `NaN`. Both are
    // immediates (no refcount), distinct from the Number.POSITIVE_INFINITY / Number.NaN slots.
    try host_iface.define_global(globals, heap, "Infinity", Value.num(std.math.inf(f64)));
    try host_iface.define_global(globals, heap, "NaN", Value.num(std.math.nan(f64)));
    host_iface.set_kind_proto(heap, .number, proto);
}

test "Number: static predicates, constants, and parsers match both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Predicates, constants (compared, not formatted), and parsers. Every case ends in a string;
    // both backends must agree and the heap must return to baseline.
    const cases = [_][2][]const u8{
        // Number.isX do not coerce.
        .{ "String(Number.isInteger(5))", "true" },
        .{ "String(Number.isInteger(5.5))", "false" },
        .{ "String(Number.isInteger(\"5\"))", "false" },
        .{ "String(Number.isNaN(Number.NaN))", "true" },
        .{ "String(Number.isNaN(5))", "false" },
        .{ "String(Number.isFinite(5))", "true" },
        .{ "String(Number.isFinite(Number.POSITIVE_INFINITY))", "false" },
        .{ "String(Number.isSafeInteger(100))", "true" },
        .{ "String(Number.isSafeInteger(9007199254740992))", "false" },
        // Constants by comparison (no float formatting in the assertion).
        .{ "String(Number.MAX_SAFE_INTEGER === 9007199254740991)", "true" },
        .{ "String(Number.MAX_VALUE > Number.MAX_SAFE_INTEGER)", "true" },
        .{ "String(Number.EPSILON > 0)", "true" },
        .{ "String(Number.MIN_VALUE > 0)", "true" },
        .{ "String(Number.NEGATIVE_INFINITY < 0)", "true" },
        .{ "String(Number.POSITIVE_INFINITY > Number.MAX_VALUE)", "true" },
        // The bare global isNaN / isFinite DO coerce.
        .{ "String(isNaN(\"abc\"))", "true" },
        .{ "String(isFinite(\"10\"))", "true" },
        // parseInt / parseFloat (Number.* and the bare globals share the same function).
        .{ "String(Number.parseInt(\"42\"))", "42" },
        .{ "String(Number.parseInt(\"0xff\"))", "255" },
        .{ "String(Number.parseInt(\"101\", 2))", "5" },
        .{ "String(Number.parseInt(\"  -17px\"))", "-17" },
        .{ "String(Number.parseInt(\"xyz\"))", "NaN" },
        .{ "String(parseInt(\"100\"))", "100" },
        .{ "String(Number.parseFloat(\"3.14\"))", "3.14" },
        .{ "String(Number.parseFloat(\"  1.5e3abc\"))", "1500" },
        .{ "String(parseFloat(\".5\"))", "0.5" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Number native metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "Number.isFinite.name + ':' + String(Number.isFinite.length)", "isFinite:1" },
        .{ "Number.isNaN.name + ':' + String(Number.isNaN.length)", "isNaN:1" },
        .{ "Number.isInteger.name + ':' + String(Number.isInteger.length)", "isInteger:1" },
        .{
            "Number.isSafeInteger.name + ':' + String(Number.isSafeInteger.length)",
            "isSafeInteger:1",
        },
        .{ "Number.parseInt.name + ':' + String(Number.parseInt.length)", "parseInt:2" },
        .{ "Number.parseFloat.name + ':' + String(Number.parseFloat.length)", "parseFloat:1" },
        .{ "parseInt.name + ':' + String(parseInt.length)", "parseInt:2" },
        .{ "parseFloat.name + ':' + String(parseFloat.length)", "parseFloat:1" },
        .{ "isNaN.name + ':' + String(isNaN.length)", "isNaN:1" },
        .{ "isFinite.name + ':' + String(isFinite.length)", "isFinite:1" },
        .{
            "Number.prototype.toString.name + ':' +" ++
                " String(Number.prototype.toString.length)",
            "toString:1",
        },
        .{
            "Number.prototype.toLocaleString.name + ':' +" ++
                " String(Number.prototype.toLocaleString.length)",
            "toLocaleString:0",
        },
        .{
            "Number.prototype.toExponential.name + ':' +" ++
                " String(Number.prototype.toExponential.length)",
            "toExponential:1",
        },
        .{
            "Number.prototype.toFixed.name + ':' +" ++
                " String(Number.prototype.toFixed.length)",
            "toFixed:1",
        },
        .{
            "Number.prototype.toPrecision.name + ':' +" ++
                " String(Number.prototype.toPrecision.length)",
            "toPrecision:1",
        },
        .{
            "Number.prototype.valueOf.name + ':' +" ++
                " String(Number.prototype.valueOf.length)",
            "valueOf:0",
        },
        .{
            "var d=Object.getOwnPropertyDescriptor(Number.isSafeInteger,'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+ " ++
                "String(d.configurable)",
            "1:false:false:true",
        },
        .{
            "delete Number.isInteger.length; Number.isInteger.length='x';" ++
                "Number.isInteger.length='y'; String(Number.isInteger.length)+':'+ " ++
                "String(Object.keys(Number.isInteger))",
            "y:length",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Number: prototype formatting and constructor shape match both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "(255).toString(16)", "ff" },
        .{ "(255).toString(2)", "11111111" },
        .{ "(8).toString(8)", "10" },
        .{ "(3.5).toString(2)", "11.1" },
        .{ "(42).toString()", "42" },
        .{ "(2).toFixed(2)", "2.00" },
        .{ "(3.14159).toFixed(2)", "3.14" },
        .{ "(0).toFixed(0)", "0" },
        .{ "(123.456).toExponential(2)", "1.23e+2" },
        .{ "(123.456).toExponential()", "1.23456e+2" },
        .{ "(0.001).toExponential(2)", "1.00e-3" },
        .{ "(5).toExponential(0)", "5e+0" },
        .{ "(255).toLocaleString()", "255" },
        .{ "String((42).valueOf())", "42" },
        // toPrecision: the e/p split picks exponential (e < -6 or e >= p) vs fixed notation.
        .{ "(123.456).toPrecision(1)", "1e+2" }, // e(2) >= p(1) -> exponential
        .{ "(123.456).toPrecision(2)", "1.2e+2" },
        .{ "(123.456).toPrecision(5)", "123.46" }, // fixed, decimal after e+1 digits
        .{ "(0.0123).toPrecision(2)", "0.012" }, // e < 0 -> "0." + zeros + digits
        .{ "(0).toPrecision(3)", "0.00" },
        .{ "(9.99).toPrecision(2)", "10" }, // rounding bumps e: 9.99 -> 1.0e1 -> "10"
        .{ "(-12.34).toPrecision(3)", "-12.3" },
        .{ "(5).toPrecision()", "5" }, // absent precision is ToString
        .{ "(123.456).toPrecision([2])", "1.2e+2" }, // an array arg coerces via its join ("2" -> 2)
        .{ "String(Number(\"42\"))", "42" },
        .{ "String(Number(true))", "1" },
        .{ "String(Number())", "0" },
        .{ "String(Number([5]))", "5" },
        .{ "String(Number([]))", "0" }, // [] -> "" -> 0
        .{ "String(Number([1,2]))", "NaN" }, // "1,2" is not a numeric string
        .{ "String(Number(\"  3.5  \"))", "3.5" }, // ToNumber trims and parses
        .{ "new Number(255).toString(16)", "ff" },
        .{ "new Number(-1).toString()", "-1" },
        .{ "String(new Number(42).valueOf())", "42" },
        .{ "String(typeof new Number(1))", "object" }, // a wrapper is an object
        .{ "Number.prototype.toString()", "0" }, // the proto boxes +0
        .{ "new Number(Number.NaN).toString()", "NaN" },
        .{ "String(new Number(5).constructor === Number)", "true" }, // the back-link
        .{ "String((42).constructor === Number)", "true" }, // resolved via the proto chain
        .{ "String(Number.length)", "1" }, // the constructor's arity
        .{ "Number.name", "Number" },
        .{ "String(Object.getPrototypeOf(Number)===Function.prototype)", "true" },
        // toString radix edges: zero, a negative magnitude, and the top base-36 digit.
        .{ "(0).toString(2)", "0" },
        .{ "(1).toString(2)", "1" },
        .{ "(-255).toString(16)", "-ff" },
        .{ "(35).toString(36)", "z" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Number: generic prototype receivers match both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "Number.prototype.toString.call(255, 16)", "ff" },
        .{ "Number.prototype.toString.call(255)", "255" },
        .{ "String(Number.prototype.valueOf.call(42))", "42" },
        .{ "Number.prototype.toFixed.call(3.14159, 2)", "3.14" },
        .{ "Number.prototype.toString.call(new Number(255), 16)", "ff" }, // wrapper receiver
        .{ "var f=(255).toString.bind(255); f(16)", "ff" }, // bind fixes the primitive receiver
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Number: the spec throw cases surface as catchable JS errors on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The out-of-range digit/radix arguments are RangeErrors and a foreign `this` is a TypeError;
    // each is caught and its `name` taken (a string completion), so both backends agree and the
    // heap returns to baseline (the catch binding + thrown error drop on the frame unwind).
    const cases = [_][2][]const u8{
        // toFixed / toPrecision / toExponential with out-of-range digits -> RangeError.
        .{ "var r=''; try { (1).toFixed(101) } catch(e){ r = e.name } r", "RangeError" },
        .{ "var r=''; try { (1).toFixed(-1) } catch(e){ r = e.name } r", "RangeError" },
        .{ "var r=''; try { (1).toPrecision(0) } catch(e){ r = e.name } r", "RangeError" },
        .{ "var r=''; try { (1).toPrecision(101) } catch(e){ r = e.name } r", "RangeError" },
        .{ "var r=''; try { (1).toExponential(101) } catch(e){ r = e.name } r", "RangeError" },
        // toString with a bad radix -> RangeError.
        .{ "var r=''; try { (1).toString(1) } catch(e){ r = e.name } r", "RangeError" },
        .{ "var r=''; try { (1).toString(37) } catch(e){ r = e.name } r", "RangeError" },
        .{ "var r=''; try { (1).toString(0) } catch(e){ r = e.name } r", "RangeError" },
        // a prototype method on a non-Number `this` -> TypeError.
        .{
            "var r=''; try { Number.prototype.toString.call({}) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Number.prototype.valueOf.call(\"x\") }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Number.prototype.toFixed.call(true, 2) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        // the RangeError is a genuine catchable instance, not just a name match.
        .{
            "var r=false; try { (1).toFixed(101) }" ++
                " catch(e){ r = e instanceof RangeError } String(r)",
            "true",
        },
        .{
            "var r=false; try { Number.prototype.valueOf.call({}) }" ++
                " catch(e){ r = e instanceof TypeError } String(r)",
            "true",
        },
        // a valid in-range call still works (the throw path does not shadow the success path).
        .{ "var r=''; try { r = (255).toString(16) } catch(e){ r = e.name } r", "ff" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Number: an object argument re-enters ToNumber/ToInteger on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Number(obj) / new Number(obj) coerce through a re-entrant ToNumber, and the radix of
    // toString plus the digit argument of toFixed/toExponential/toPrecision through a re-entrant
    // ToInteger - the user's valueOf (then toString) runs via host.call_with_this. A valueOf that
    // yields a non-primitive falls through to toString; an object that yields no primitive, or a
    // Symbol, is a TypeError staged natively. Each case reduces to a NUMBER (a string match folds
    // to 0/1), so expect_fn_num compares the completion on BOTH backends and the per-engine deinit
    // collector is the leak oracle (it reclaims the valueOf closures' prototype cycles).
    const cases = [_]struct { src: []const u8, want: f64 }{
        // Number(obj): ToPrimitive(number) - valueOf wins when it yields a primitive.
        .{ .src = "Number({valueOf:function(){return 5;}})", .want = 5 },
        // valueOf yielding a non-primitive falls through to toString (the spec's order).
        .{
            .src = "Number({toString:function(){return \"1\";}," ++
                "valueOf:function(){return {};}})",
            .want = 1,
        },
        // new Number(obj) boxes the coerced primitive.
        .{ .src = "new Number({valueOf:function(){return 7;}}).valueOf()", .want = 7 },
        // an object whose valueOf AND toString yield non-primitives is a ToPrimitive TypeError.
        .{
            .src = "var r=0; try { Number({valueOf:function(){return {};}," ++
                "toString:function(){return {};}}) } catch(e){" ++
                " r = (e instanceof TypeError)?1:0 } r",
            .want = 1,
        },
        // ToNumber(Symbol) is a TypeError.
        .{
            .src = "var r=0; try { Number(Symbol()) } catch(e){" ++
                " r = (e instanceof TypeError)?1:0 } r",
            .want = 1,
        },
        // the radix of toString and the digit argument of toFixed re-enter ToInteger.
        .{ .src = "(255).toString({valueOf:function(){return 16;}})===\"ff\"?1:0", .want = 1 },
        .{ .src = "(3.14159).toFixed({valueOf:function(){return 2;}})===\"3.14\"?1:0", .want = 1 },
        .{
            .src = "(123.456).toExponential({valueOf:function(){return 2;}})" ++
                "===\"1.23e+2\"?1:0",
            .want = 1,
        },
        // toPrecision coerces its precision through ToInteger BEFORE the NaN check, so a NaN
        // receiver still observes the argument's valueOf and then returns "NaN".
        .{ .src = "NaN.toPrecision({valueOf:function(){return 5;}})===\"NaN\"?1:0", .want = 1 },
        .{
            .src = "(123.456).toPrecision({valueOf:function(){return 2;}})" ++
                "===\"1.2e+2\"?1:0",
            .want = 1,
        },
    };
    for (cases) |c| try engine_mod.expect_fn_num(ta, c.src, c.want);
}
