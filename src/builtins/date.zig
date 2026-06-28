//! The `Date` global - the static, clock-or-pure functions: Date.now (reads the host-injected
//! time, never the OS clock, so a run stays deterministic and sandboxed), Date.UTC (calendar
//! fields -> epoch milliseconds), and Date.parse (ISO 8601 -> epoch ms, NaN otherwise). Opt-in,
//! like Math.
//!
//! Date instances (new Date(), the getters, toISOString) are not provided: `new` constructs
//! only a closure in this engine, so a native Date cannot build an instance.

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

/// Date.UTC(year, month, day, hours, minutes, seconds, ms): the epoch ms for the UTC calendar
/// fields. month is 0-based and defaults to 0, day defaults to 1, the rest to 0. A two-digit
/// year (0..99) maps to 1900+year. Any NaN field, or a year past the Date range, yields NaN.
fn date_utc(_: *anyopaque, _: Value, args: []const Value) Value {
    const year = field(args, 0, std.math.nan(f64));
    const month = field(args, 1, 0);
    const day = field(args, 2, 1);
    const hours = field(args, 3, 0);
    const minutes = field(args, 4, 0);
    const seconds = field(args, 5, 0);
    const millis = field(args, 6, 0);
    // NaN propagates through the sum, so one probe rejects any NaN field.
    if (std.math.isNan(year + month + day + hours + minutes + seconds + millis)) {
        return Value.num(std.math.nan(f64));
    }
    var y = @trunc(year);
    if (y >= 0 and y <= 99) y = 1900 + y;
    const mo = @trunc(month);
    const ym = y + @floor(mo / 12.0);
    const month_index = mo - @floor(mo / 12.0) * 12.0;
    if (@abs(ym) > year_abs_max) return Value.num(std.math.nan(f64));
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
    return Value.num(time_clip(t));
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

/// Builds the `Date` namespace object (now/parse/UTC) on the GC heap, like Math: native
/// functions under named properties, no instance model.
pub fn build_date(heap: *gc.Heap) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    try o.set_named(heap, "now", Value.from_native(&date_now));
    try o.set_named(heap, "parse", Value.from_native(&date_parse));
    try o.set_named(heap, "UTC", Value.from_native(&date_utc));
    assert(o.shape.prop_count == 3);
    return o;
}

/// Registers the `Date` global (the static functions). Opt-in, like Math.
pub fn register_date(globals: *Globals, heap: *gc.Heap) !void {
    const o = try build_date(heap);
    try host_iface.define_global(globals, heap, "Date", Value.ref(o));
}
