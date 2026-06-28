//! The `Date` global: the statics (now/UTC/parse), the callable/constructable `Date(...)` /
//! `new Date(...)`, and Date.prototype (getTime/valueOf, the field getters, toISOString,
//! getTimezoneOffset, setTime). Date.now reads the host-injected time, never the OS clock, so a
//! run stays deterministic and sandboxed. Opt-in, like Math.
//!
//! A Date instance is a plain object whose time value (epoch ms) lives under a reserved
//! leading-NUL key the lexer cannot produce, with its prototype set to Date.prototype. There is
//! no local time zone, so the local getters equal the UTC getters and getTimezoneOffset is 0;
//! `new Date(fields)` therefore interprets the fields as UTC. The field SETTERS beyond setTime
//! (setFullYear/setMonth/...) are not provided. `d instanceof Date` is false: op_instanceof
//! requires a closure right-hand side, so an object constructor does not satisfy it (a core gap).

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const arg_at = common.arg_at;

const ms_per_day: f64 = 86400000.0;
const ms_per_hour: f64 = 3600000.0;
const ms_per_min: f64 = 60000.0;
const ms_per_sec: f64 = 1000.0;
// The TimeClip range: a Date holds at most 100,000,000 days either side of the epoch.
const time_value_max: f64 = 8.64e15;
// A calendar year far outside the TimeClip range; bounding the year here keeps the civil-date
// @intFromFloat in i64 range before TimeClip rejects the result.
const year_abs_max: f64 = 300000.0;

// Days from 1970-01-01 to the civil date y/m/d (m in 1..12). Howard Hinnant's algorithm,
// branch-light and exact across the whole Date range.
fn days_from_civil(y_in: i64, m: i64, d: i64) i64 {
    assert(m >= 1);
    assert(m <= 12);
    const y = if (m <= 2) y_in - 1 else y_in;
    // @divFloor already floors, so this is floor(y/400) directly - no truncating-division
    // adjustment (Hinnant's `y - 399` trick is for languages whose `/` truncates).
    const era = @divFloor(y, 400);
    const yoe = y - era * 400;
    assert(yoe >= 0);
    assert(yoe <= 399);
    const mp = if (m > 2) m - 3 else m + 9; // a March-based month index in [0, 11]
    const doy = @divTrunc(153 * mp + 2, 5) + d - 1;
    const doe = yoe * 365 + @divTrunc(yoe, 4) - @divTrunc(yoe, 100) + doy;
    return era * 146097 + doe - 719468;
}

// TimeClip: a non-finite or out-of-range time is NaN; otherwise truncate toward zero (and
// normalize a -0 result to +0).
fn time_clip(t: f64) f64 {
    if (!std.math.isFinite(t)) return std.math.nan(f64);
    if (@abs(t) > time_value_max) return std.math.nan(f64);
    const out = @trunc(t);
    return if (out == 0) 0 else out;
}

// The i-th Date.UTC field: ToNumber of a present argument (so a present `undefined` is NaN),
// or `default` when the argument is absent.
fn field(args: []const Value, i: usize, default: f64) f64 {
    if (i >= args.len) return default;
    return value.to_number(args[i]);
}

/// Date.now(): the host-injected wall-clock in epoch milliseconds (0 by default). The engine
/// never reads the OS clock; the host sets the value via Engine.set_time.
fn date_now(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return Value.num(@floatFromInt(host.time_ms));
}

// The epoch ms for a set of UTC calendar fields (month 0-based). A two-digit year (0..99) maps
// to 1900+year. Any NaN field, or a year past the Date range, yields NaN. Shared by Date.UTC and
// the multi-argument `new Date(...)`.
fn fields_to_ms(
    year: f64,
    month: f64,
    day: f64,
    hours: f64,
    minutes: f64,
    seconds: f64,
    millis: f64,
) f64 {
    // NaN propagates through the sum, so one probe rejects any NaN field.
    if (std.math.isNan(year + month + day + hours + minutes + seconds + millis)) {
        return std.math.nan(f64);
    }
    var y = @trunc(year);
    if (y >= 0 and y <= 99) y = 1900 + y;
    const mo = @trunc(month);
    const ym = y + @floor(mo / 12.0);
    const month_index = mo - @floor(mo / 12.0) * 12.0;
    if (@abs(ym) > year_abs_max) return std.math.nan(f64);
    assert(@abs(ym) <= year_abs_max); // keeps the civil-year cast in i64 range
    assert(month_index >= 0);
    assert(month_index <= 11);
    const days = days_from_civil(@intFromFloat(ym), @as(i64, @intFromFloat(month_index)) + 1, 1);
    const t = @as(f64, @floatFromInt(days)) * ms_per_day +
        (@trunc(day) - 1) * ms_per_day +
        @trunc(hours) * ms_per_hour +
        @trunc(minutes) * ms_per_min +
        @trunc(seconds) * ms_per_sec +
        @trunc(millis);
    return time_clip(t);
}

/// Date.UTC(year, month, day, hours, minutes, seconds, ms): the epoch ms for the UTC calendar
/// fields. month is 0-based and defaults to 0, day defaults to 1, the rest to 0.
fn date_utc(_: *anyopaque, _: Value, args: []const Value) Value {
    return Value.num(fields_to_ms(
        field(args, 0, std.math.nan(f64)),
        field(args, 1, 0),
        field(args, 2, 1),
        field(args, 3, 0),
        field(args, 4, 0),
        field(args, 5, 0),
        field(args, 6, 0),
    ));
}

// Parse exactly `width` ASCII digits at s[i.*], advancing i; null if fewer digits are present.
fn parse_digits(s: []const u8, i: *usize, width: usize) ?i64 {
    assert(i.* <= s.len);
    assert(width >= 1);
    if (i.* + width > s.len) return null;
    var v: i64 = 0;
    var k: usize = 0;
    while (k < width) : (k += 1) {
        const c = s[i.* + k];
        if (c < '0' or c > '9') return null;
        v = v * 10 + (c - '0');
    }
    i.* += width;
    return v;
}

// The fractional-second field: 1..3 digits after the dot, scaled to milliseconds (".5" -> 500).
// Returns the ms and advances i, or null if no digit follows the dot.
fn parse_fraction(s: []const u8, i: *usize) ?i64 {
    assert(i.* <= s.len);
    var v: i64 = 0;
    var count: usize = 0;
    while (count < 3 and i.* < s.len and s[i.*] >= '0' and s[i.*] <= '9') : (count += 1) {
        v = v * 10 + (s[i.*] - '0');
        i.* += 1;
    }
    if (count == 0) return null;
    while (i.* < s.len and s[i.*] >= '0' and s[i.*] <= '9') i.* += 1; // ignore extra precision
    var k = count;
    while (k < 3) : (k += 1) v *= 10; // scale to milliseconds
    return v;
}

// A strict ISO 8601 parse (date, optional time, optional Z / +-HH:mm offset) to epoch ms, or
// NaN on anything off-format. A date with no zone is treated as UTC (the engine has no local
// time zone), and trailing characters reject.
fn date_parse_impl(text: []const u8) f64 {
    const s = std.mem.trim(u8, text, common.js_ws);
    var i: usize = 0;
    const year = parse_digits(s, &i, 4) orelse return std.math.nan(f64);
    assert(year >= 0); // a 4-digit parse, so days_from_civil(year, ...) stays in range
    assert(year <= 9999);
    var month: i64 = 1;
    var day: i64 = 1;
    if (i < s.len and s[i] == '-') {
        i += 1;
        month = parse_digits(s, &i, 2) orelse return std.math.nan(f64);
        if (i < s.len and s[i] == '-') {
            i += 1;
            day = parse_digits(s, &i, 2) orelse return std.math.nan(f64);
        }
    }
    var hours: i64 = 0;
    var minutes: i64 = 0;
    var seconds: i64 = 0;
    var millis: i64 = 0;
    var offset_min: i64 = 0;
    if (i < s.len and (s[i] == 'T' or s[i] == ' ')) {
        i += 1;
        hours = parse_digits(s, &i, 2) orelse return std.math.nan(f64);
        if (i >= s.len or s[i] != ':') return std.math.nan(f64);
        i += 1;
        minutes = parse_digits(s, &i, 2) orelse return std.math.nan(f64);
        if (i < s.len and s[i] == ':') {
            i += 1;
            seconds = parse_digits(s, &i, 2) orelse return std.math.nan(f64);
            if (i < s.len and s[i] == '.') {
                i += 1;
                millis = parse_fraction(s, &i) orelse return std.math.nan(f64);
            }
        }
        offset_min = parse_zone(s, &i) orelse return std.math.nan(f64);
    }
    if (i != s.len) return std.math.nan(f64); // trailing garbage rejects
    if (month < 1 or month > 12 or day < 1 or day > 31) return std.math.nan(f64);
    if (hours > 23 or minutes > 59 or seconds > 59) return std.math.nan(f64);
    const days = days_from_civil(year, month, day);
    const t = @as(f64, @floatFromInt(days)) * ms_per_day +
        @as(f64, @floatFromInt(hours)) * ms_per_hour +
        @as(f64, @floatFromInt(minutes)) * ms_per_min +
        @as(f64, @floatFromInt(seconds)) * ms_per_sec +
        @as(f64, @floatFromInt(millis)) -
        @as(f64, @floatFromInt(offset_min)) * ms_per_min;
    return time_clip(t);
}

// The optional time-zone suffix: Z, or +-HH:mm (the colon optional), as a signed minute
// offset. An absent suffix is 0 (UTC); a malformed suffix is null (the parse rejects).
fn parse_zone(s: []const u8, i: *usize) ?i64 {
    if (i.* >= s.len) return 0;
    if (s[i.*] == 'Z') {
        i.* += 1;
        return 0;
    }
    if (s[i.*] != '+' and s[i.*] != '-') return 0;
    const sign: i64 = if (s[i.*] == '-') -1 else 1;
    i.* += 1;
    const oh = parse_digits(s, i, 2) orelse return null;
    if (i.* < s.len and s[i.*] == ':') i.* += 1;
    const om = parse_digits(s, i, 2) orelse return null;
    if (oh > 23 or om > 59) return null;
    return sign * (oh * 60 + om);
}

fn date_parse(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const a = arg_at(args, 0);
    if (!a.is(.string)) {
        const text = value.to_string(host.arena, a) catch return Value.num(std.math.nan(f64));
        return Value.num(date_parse_impl(text));
    }
    return Value.num(date_parse_impl(a.as(value.String).bytes));
}

// The instance time value lives under this reserved key (a leading NUL the lexer cannot
// produce, so it reads as no ordinary property), like the call/construct handler keys.
const date_value_key = "\x00date";

const Civil = struct { y: i64, m: i64, d: i64 };

// The civil date (year, month 1..12, day) for a day count since 1970-01-01. The inverse of
// days_from_civil (Howard Hinnant), exact across the whole Date range.
fn civil_from_days(z_in: i64) Civil {
    const z = z_in + 719468;
    const era = @divFloor(z, 146097); // @divFloor floors directly - no truncating adjustment
    const doe = z - era * 146097;
    assert(doe >= 0);
    assert(doe <= 146096);
    const doe_adj = doe - @divTrunc(doe, 1460) + @divTrunc(doe, 36524) - @divTrunc(doe, 146096);
    const yoe = @divTrunc(doe_adj, 365); // the year of the era, in [0, 399]
    const y = yoe + era * 400;
    const doy = doe - (365 * yoe + @divTrunc(yoe, 4) - @divTrunc(yoe, 100));
    assert(doy >= 0);
    assert(doy <= 365);
    const mp = @divTrunc(5 * doy + 2, 153);
    const d = doy - @divTrunc(153 * mp + 2, 5) + 1;
    const m = if (mp < 10) mp + 3 else mp - 9;
    return .{ .y = if (m <= 2) y + 1 else y, .m = m, .d = d };
}

const Fields = struct {
    year: i64,
    month: i64, // 0-based
    day: i64,
    weekday: i64, // 0 = Sunday
    hours: i64,
    minutes: i64,
    seconds: i64,
    millis: i64,
};

// Decompose an epoch-ms time into UTC calendar fields. `t` is a finite Date time value (already
// in the TimeClip range), so the day/time-of-day split and civil decomposition stay in range.
fn decompose(t: i64) Fields {
    const day_ms: i64 = 86400000;
    const days = @divFloor(t, day_ms);
    const tod = t - days * day_ms; // time-of-day, in [0, day_ms) since divFloor floors
    assert(tod >= 0);
    assert(tod < day_ms);
    const c = civil_from_days(days);
    return .{
        .year = c.y,
        .month = c.m - 1,
        .day = c.d,
        .weekday = @mod(days + 4, 7), // the epoch (day 0) was a Thursday (4)
        .hours = @divTrunc(tod, 3600000),
        .minutes = @divTrunc(@mod(tod, 3600000), 60000),
        .seconds = @divTrunc(@mod(tod, 60000), 1000),
        .millis = @mod(tod, 1000),
    };
}

// The finite epoch-ms of a Date instance as an i64, or null when `this` is not a Date instance
// or holds an invalid (NaN) time. The stored value is TimeClip-bounded, so the cast is in range.
fn instance_time(host: *Host, this: Value) ?i64 {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, date_value_key);
    if (!v.is(.number)) return null;
    const t = v.as_number();
    if (!std.math.isFinite(t)) return null;
    assert(@abs(t) <= time_value_max);
    return @intFromFloat(t);
}

// getTime / valueOf: the raw stored time value (a number, NaN for an invalid Date), or undefined
// when `this` is not a Date instance.
fn date_get_time(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) return Value.undef;
    const v = this.as(Object).get_named(&host.heap.atoms, date_value_key);
    return if (v.is(.number)) v else Value.undef;
}

fn date_get_full_year(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).year));
}

fn date_get_month(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).month));
}

fn date_get_date(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).day));
}

fn date_get_day(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).weekday));
}

fn date_get_hours(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).hours));
}

fn date_get_minutes(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).minutes));
}

fn date_get_seconds(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).seconds));
}

fn date_get_millis(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(t).millis));
}

// getTimezoneOffset: the engine has no local time zone, so the offset is 0 (NaN for an invalid
// Date).
fn date_get_tz_offset(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = instance_time(host, this) orelse return Value.num(std.math.nan(f64));
    return Value.num(0);
}

// setTime(ms): store TimeClip(ms) as the instance's time and return it. A non-Date receiver is
// undefined (a spec TypeError this subset cannot throw).
fn date_set_time(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) return Value.undef;
    const t = time_clip(value.to_number(arg_at(args, 0)));
    this.as(Object).set_named(host.heap, date_value_key, Value.num(t)) catch return Value.undef;
    return Value.num(t);
}

// The ISO 8601 text for an instance time. The year is 4 zero-padded digits in 0..9999, else the
// extended +-6-digit form. Each field is cast to an unsigned integer for zero-padding, since
// Zig's "{d:0>N}" forces a sign on a signed value.
fn format_iso(arena: std.mem.Allocator, t: i64) std.mem.Allocator.Error![]const u8 {
    const f = decompose(t);
    const year_str = if (f.year >= 0 and f.year <= 9999)
        try std.fmt.allocPrint(arena, "{d:0>4}", .{@as(u64, @intCast(f.year))})
    else year: {
        const mag: u64 = @intCast(if (f.year < 0) -f.year else f.year);
        const sign: []const u8 = if (f.year < 0) "-" else "+";
        break :year try std.fmt.allocPrint(arena, "{s}{d:0>6}", .{ sign, mag });
    };
    return std.fmt.allocPrint(arena, "{s}-{d:0>2}-{d:0>2}T{d:0>2}:{d:0>2}:{d:0>2}.{d:0>3}Z", .{
        year_str,
        @as(u64, @intCast(f.month + 1)),
        @as(u64, @intCast(f.day)),
        @as(u64, @intCast(f.hours)),
        @as(u64, @intCast(f.minutes)),
        @as(u64, @intCast(f.seconds)),
        @as(u64, @intCast(f.millis)),
    });
}

// toISOString(): the instance time as "YYYY-MM-DDTHH:mm:ss.sssZ". An invalid Date is a RangeError
// in the spec; a native cannot throw, so it yields undefined.
fn date_to_iso_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse return Value.undef;
    const text = format_iso(host.arena, t) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// The epoch ms for `new Date(...)`: no args is the host clock; one string parses; one Date copies
// its time; any other single value is ToNumber + TimeClip; two or more are UTC calendar fields.
fn construct_time(host: *Host, args: []const Value) f64 {
    // TimeClip the host clock too: set_time takes any i64, so a far-future value must clamp to
    // NaN rather than be stored unclipped (instance_time asserts the stored value is in range).
    if (args.len == 0) return time_clip(@floatFromInt(host.time_ms));
    if (args.len == 1) {
        const a = args[0];
        if (a.is(.string)) return date_parse_impl(a.as(value.String).bytes);
        if (a.is(.object)) {
            const v = a.as(Object).get_named(&host.heap.atoms, date_value_key);
            if (v.is(.number)) return time_clip(v.as_number());
        }
        return time_clip(value.to_number(a));
    }
    return fields_to_ms(
        value.to_number(args[0]),
        value.to_number(args[1]),
        if (args.len > 2) value.to_number(args[2]) else 1,
        if (args.len > 3) value.to_number(args[3]) else 0,
        if (args.len > 4) value.to_number(args[4]) else 0,
        if (args.len > 5) value.to_number(args[5]) else 0,
        if (args.len > 6) value.to_number(args[6]) else 0,
    );
}

// Re-root `obj` onto Date.prototype, found via the registered global (set_proto dups it). A
// missing Date global leaves the instance prototype-less; it still carries its time value.
fn set_date_proto(host: *Host, obj: *Object) gc.Error!void {
    const ctor = host.global("Date") orelse return;
    if (!ctor.is(.object)) return;
    const proto_v = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
    if (proto_v.is(.object)) try value.set_proto(host.heap, obj, proto_v.as(Object));
}

// `new Date(...)`: a fresh instance carrying its computed time under the reserved key, with its
// prototype set to Date.prototype.
fn js_date_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = construct_time(host, args);
    const obj = value.new_object(host.heap) catch return Value.undef;
    set_date_proto(host, obj) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    obj.set_named(host.heap, date_value_key, Value.num(t)) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    return Value.ref(obj);
}

// `Date(...)` called as a function (no new): the spec ignores the arguments and returns a string
// for the current time. This subset returns the ISO text of the host clock.
fn js_date_call(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const text = format_iso(host.arena, host.time_ms) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

pub fn build_date_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "getTime", Value.from_native(&date_get_time));
    try p.set_named(heap, "valueOf", Value.from_native(&date_get_time));
    try p.set_named(heap, "toISOString", Value.from_native(&date_to_iso_string));
    try p.set_named(heap, "toJSON", Value.from_native(&date_to_iso_string));
    try p.set_named(heap, "getTimezoneOffset", Value.from_native(&date_get_tz_offset));
    try p.set_named(heap, "setTime", Value.from_native(&date_set_time));
    // No local time zone, so each local getter equals its UTC counterpart.
    try p.set_named(heap, "getFullYear", Value.from_native(&date_get_full_year));
    try p.set_named(heap, "getUTCFullYear", Value.from_native(&date_get_full_year));
    try p.set_named(heap, "getMonth", Value.from_native(&date_get_month));
    try p.set_named(heap, "getUTCMonth", Value.from_native(&date_get_month));
    try p.set_named(heap, "getDate", Value.from_native(&date_get_date));
    try p.set_named(heap, "getUTCDate", Value.from_native(&date_get_date));
    try p.set_named(heap, "getDay", Value.from_native(&date_get_day));
    try p.set_named(heap, "getUTCDay", Value.from_native(&date_get_day));
    try p.set_named(heap, "getHours", Value.from_native(&date_get_hours));
    try p.set_named(heap, "getUTCHours", Value.from_native(&date_get_hours));
    try p.set_named(heap, "getMinutes", Value.from_native(&date_get_minutes));
    try p.set_named(heap, "getUTCMinutes", Value.from_native(&date_get_minutes));
    try p.set_named(heap, "getSeconds", Value.from_native(&date_get_seconds));
    try p.set_named(heap, "getUTCSeconds", Value.from_native(&date_get_seconds));
    try p.set_named(heap, "getMilliseconds", Value.from_native(&date_get_millis));
    try p.set_named(heap, "getUTCMilliseconds", Value.from_native(&date_get_millis));
    assert(p.shape.prop_count == 22);
    return p;
}

/// Builds the `Date` object: the statics (now/parse/UTC), the reserved call/construct handlers
/// that make `Date(...)` / `new Date(...)` invocable, a `prototype` property (Date.prototype),
/// and the `prototype.constructor === Date` back-link (a cycle the collector reclaims).
pub fn build_date(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    try o.set_named(heap, value.call_handler_key, Value.from_native(&js_date_call));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&js_date_construct));
    try o.set_named(heap, "now", Value.from_native(&date_now));
    try o.set_named(heap, "parse", Value.from_native(&date_parse));
    try o.set_named(heap, "UTC", Value.from_native(&date_utc));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on Date.prototype
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o)); // the back-link's `constructor` slot owns a ref on Date
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    assert(o.shape.prop_count == 6);
    return o;
}

/// Registers the `Date` global (the statics plus the callable/constructable surface and
/// Date.prototype). Opt-in, like Math.
pub fn register_date(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_date_proto(heap); // rc1; the Date object's prototype slot takes a dup
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_date(heap, proto);
    try host_iface.define_global(globals, heap, "Date", Value.ref(obj));
    gc.drop(heap, Value.ref(proto)); // the prototype slot holds its own dup; drop the builder ref
}

test "build_date frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object, and on success the Date <-> prototype.constructor cycle (rooted only
    // through the dropped builder refs) must be reclaimed by heap.deinit's collection - every case
    // is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 220) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_date_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_date(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Date root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "Date: the static UTC/parse battery matches the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The pure statics (no clock): Date.UTC field math (including the 2-digit-year and NaN
    // cases) and the strict ISO 8601 Date.parse (Z, fractional seconds, offsets). Date.now is
    // tested separately because it reads the host clock. Every case ends in a string.
    const cases = [_][2][]const u8{
        .{ "String(Date.UTC(1970, 0, 1))", "0" },
        .{ "String(Date.UTC(1970, 0, 2))", "86400000" },
        .{ "String(Date.UTC(2000, 0, 1))", "946684800000" },
        .{ "String(Date.UTC(1969, 11, 31))", "-86400000" },
        .{ "String(Date.UTC(-1, 0, 1))", "-62198755200000" }, // a negative year (the era floor)
        .{ "String(Date.UTC(70, 0, 1))", "0" }, // a two-digit year maps to 1900+year
        .{ "String(Date.UTC())", "NaN" }, // an absent year is NaN
        .{ "String(Date.parse(\"1970-01-01\"))", "0" },
        .{ "String(Date.parse(\"1970-01-02\"))", "86400000" },
        .{ "String(Date.parse(\"2000-01-01T00:00:00Z\"))", "946684800000" },
        .{ "String(Date.parse(\"1970-01-01T00:00:00.500Z\"))", "500" },
        .{ "String(Date.parse(\"2000-01-01T01:00:00+01:00\"))", "946684800000" },
        .{ "String(Date.parse(\"garbage\"))", "NaN" },
        .{ "String(typeof Date.now())", "number" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Date.prototype: instances + getters + toISOString match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // new Date(...) builds an instance carrying its epoch ms; the getters decompose it and
    // toISOString formats it. Every case ends in a string; both backends must agree and the heap
    // returns to baseline.
    const cases = [_][2][]const u8{
        .{ "String(typeof new Date(0))", "object" },
        .{ "String(new Date(0).getTime())", "0" },
        .{ "String(new Date(946684800000).getUTCFullYear())", "2000" },
        .{ "String(new Date(946684800000).getUTCMonth())", "0" },
        .{ "String(new Date(946684800000).getUTCDate())", "1" },
        .{ "String(new Date(0).getUTCDay())", "4" }, // the epoch was a Thursday
        .{ "String(new Date(86400000).getUTCDate())", "2" },
        .{ "String(new Date(3661123).getUTCHours())", "1" },
        .{ "String(new Date(3661123).getUTCMinutes())", "1" },
        .{ "String(new Date(3661123).getUTCSeconds())", "1" },
        .{ "String(new Date(3661123).getUTCMilliseconds())", "123" },
        .{ "new Date(0).toISOString()", "1970-01-01T00:00:00.000Z" },
        .{ "new Date(1700000000123).toISOString()", "2023-11-14T22:13:20.123Z" },
        .{ "String(new Date(\"2000-01-01T00:00:00.000Z\").getTime())", "946684800000" },
        .{ "String(new Date(2000, 0, 1).getUTCFullYear())", "2000" }, // fields are UTC here
        .{ "String(new Date(0).getTimezoneOffset())", "0" },
        .{ "String(new Date(Number.NaN).getTime())", "NaN" },
        // setTime mutates the instance, observable through getTime.
        .{ "var d = new Date(0); d.setTime(1000); String(d.getTime())", "1000" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Date.now reports the host-injected time, never the OS clock" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    var e = try engine_mod.Engine.init(ta);
    defer e.deinit();
    try engine_mod.register_std(&e);
    // Unset, the clock is the epoch (deterministic).
    try e.run("Date.now()");
    try std.testing.expectEqual(@as(f64, 0), e.completion().as_number());
    // set_time injects the value Date.now reports, identically on both backends.
    e.set_time(1700000000000);
    try e.run("Date.now()");
    try std.testing.expectEqual(@as(f64, 1700000000000), e.completion().as_number());
    try e.run_register("Date.now()");
    try std.testing.expectEqual(@as(f64, 1700000000000), e.completion().as_number());
    // A far-future host time past the TimeClip range makes `new Date()` an invalid Date (NaN),
    // not a crash: construct_time clips the host clock before storing it.
    e.set_time(9000000000000000); // > 8.64e15
    try e.run("new Date().getTime()");
    try std.testing.expect(std.math.isNan(e.completion().as_number()));
}
