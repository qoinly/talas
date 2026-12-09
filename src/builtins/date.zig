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
const abstract_ops = @import("../abstract_ops.zig");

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

/// Date.now(): the host-injected wall-clock in epoch milliseconds (0 by default). The engine
/// never reads the OS clock; the host sets the value via Engine.set_time.
fn date_now(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return Value.num(@floatFromInt(host.time_ms));
}

// i64 field -> f64, the cast every setter spells when feeding a current field back into
// make_time_value. A free function keeps the call sites under the column bound.
fn fi(n: i64) f64 {
    assert(n >= -8_700_000_000);
    assert(n <= 8_700_000_000);
    return @floatFromInt(n);
}

// Surface an aborted coercion onto the native throw channel: a user valueOf/toString that THREW
// was already bridged to pending_error by host.to_primitive, so it is left untouched. The
// abstract op's OWN no-primitive abort surfaces as a bare error.TypeError, so stage that spec
// TypeError natively when nothing is pending yet. A genuine OOM / determinism error stays fatal.
fn stage_coercion_abort(host: *Host, e: anyerror) void {
    if (e == error.TypeError and !host.pending_set) {
        host.throw_error(.type_error, "Cannot convert object to primitive value");
    }
}

// Re-entrant ToNumber routed through the shared sec.7.1.4 abstract op - the coercion every
// Date.UTC / `new Date` field / setter argument begins with. A non-primitive goes through
// ToPrimitive(number), then the primitive is converted. Returns null to ABORT.
fn arg_to_number(host: *Host, v: Value) ?f64 {
    return abstract_ops.to_number(host, v) catch |e| {
        stage_coercion_abort(host, e);
        return null;
    };
}

// The epoch ms for a set of UTC calendar fields (month 0-based, year taken literally - NO
// two-digit remap). Any NaN field, or a year past the Date range, yields NaN. The shared core
// of fields_to_ms (Date.UTC / new Date) and every field SETTER (which must NOT remap the year).
fn make_time_value(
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
    const y = @trunc(year);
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

// The epoch ms for a set of UTC calendar fields (month 0-based). A two-digit year (0..99) maps
// to 1900+year, then make_time_value does the civil math. Shared by Date.UTC and the
// multi-argument `new Date(...)`; the setters bypass this remap and call make_time_value.
fn fields_to_ms(
    year: f64,
    month: f64,
    day: f64,
    hours: f64,
    minutes: f64,
    seconds: f64,
    millis: f64,
) f64 {
    var y = @trunc(year);
    if (y >= 0 and y <= 99) y = 1900 + y;
    return make_time_value(y, month, day, hours, minutes, seconds, millis);
}

/// Date.UTC(year, month, day, hours, minutes, seconds, ms): the epoch ms for the UTC calendar
/// fields. month is 0-based and defaults to 0, day defaults to 1, the rest to 0.
fn date_utc(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // ToNumber each PRESENT argument IN ORDER (objects re-enter; a throwing coercion aborts to
    // undefined and the VM re-raises any staged throw). An absent field takes its default: an
    // absent year is NaN (an invalid Date), month 0, day 1, and the time fields 0.
    var f = [7]f64{ std.math.nan(f64), 0, 1, 0, 0, 0, 0 };
    for (0..7) |i| {
        if (i >= args.len) break; // the remaining fields keep their defaults
        f[i] = arg_to_number(host, args[i]) orelse return Value.undef;
    }
    return Value.num(fields_to_ms(f[0], f[1], f[2], f[3], f[4], f[5], f[6]));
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
    // The year: the basic 4-digit form, or the extended +-6-digit form (a mandatory sign before
    // exactly six digits, e.g. "-271821" / "+275760"). "-000000" is disallowed (a negative zero
    // year is a RangeError -> NaN). days_from_civil handles any signed year.
    var year: i64 = undefined;
    if (i < s.len and (s[i] == '+' or s[i] == '-')) {
        const neg = s[i] == '-';
        i += 1;
        const mag = parse_digits(s, &i, 6) orelse return std.math.nan(f64);
        if (neg and mag == 0) return std.math.nan(f64); // "-000000" rejects
        year = if (neg) -mag else mag;
    } else {
        year = parse_digits(s, &i, 4) orelse return std.math.nan(f64);
    }
    // A 6-digit year can exceed the Date range (e.g. "+999999"); time_clip below folds any
    // out-of-range result to NaN, so days_from_civil (i64, no overflow) needs no year bound here.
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
    // ToString(arg) routed through the shared abstract op (an OBJECT re-enters valueOf/toString, a
    // throwing coercion propagates). A string argument is dup'd through, so the parse path is one.
    const str_val = abstract_ops.to_string(host, arg_at(args, 0)) catch |e| {
        stage_coercion_abort(host, e);
        return Value.num(std.math.nan(f64));
    };
    defer gc.drop(host.heap, str_val);
    return Value.num(date_parse_impl(str_val.as(value.String).bytes));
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

// thisTimeValue or a staged TypeError: the RAW stored time (NaN included) of a Date instance,
// or null after staging a TypeError when `this` is not a Date (a primitive, or a plain object
// with no [[DateValue]] slot - e.g. Date.prototype itself). Every Date.prototype method begins
// with this abstract op; the caller threads null through `orelse return Value.undef` and the VM
// re-raises the staged error after the native returns.
fn this_time_or_throw(host: *Host, this: Value) ?f64 {
    if (date_time_raw(host, this)) |raw| return raw;
    host.throw_error(.type_error, "Date.prototype method called on a non-Date");
    return null;
}

// getTime / valueOf: the raw stored time value (a number, NaN for an invalid Date). A non-Date
// receiver is a TypeError (thisTimeValue), now raised natively.
fn date_get_time(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = this_time_or_throw(host, this) orelse return Value.undef;
    return Value.num(t);
}

// A UTC calendar-field getter: thisTimeValue (a TypeError on a non-Date receiver), then NaN for
// an invalid Date, else the named field of the decomposed time. The one shared body keeps every
// getter to a single line and routes each through the spec's thisTimeValue throw.
fn getter_field(host: *Host, this: Value, comptime field_name: []const u8) Value {
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    if (!std.math.isFinite(raw)) return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(@field(decompose(@intFromFloat(raw)), field_name)));
}

fn date_get_full_year(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "year");
}

fn date_get_month(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "month");
}

fn date_get_date(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "day");
}

fn date_get_day(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "weekday");
}

fn date_get_hours(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "hours");
}

fn date_get_minutes(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "minutes");
}

fn date_get_seconds(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "seconds");
}

fn date_get_millis(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return getter_field(@ptrCast(@alignCast(ctx)), this, "millis");
}

// getTimezoneOffset: the engine has no local time zone, so the offset is 0 (NaN for an invalid
// Date). A non-Date receiver is a TypeError (thisTimeValue), now raised natively.
fn date_get_tz_offset(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    if (!std.math.isFinite(raw)) return Value.num(std.math.nan(f64));
    return Value.num(0);
}

// setTime(ms): store TimeClip(ms) as the instance's time and return it. thisTimeValue validates
// the receiver FIRST (a non-Date is a TypeError, now raised natively), before coercing the
// argument - so the validation precedes any input coercion.
fn date_set_time(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = this_time_or_throw(host, this) orelse return Value.undef;
    const ms = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef; // object re-enters
    const t = time_clip(ms);
    this.as(Object).set_named(host.heap, date_value_key, Value.num(t)) catch return Value.undef;
    return Value.num(t);
}

// The RAW stored time value of a Date instance as an f64 (NaN included), or null when `this`
// is not a Date instance (no reserved time slot). Unlike instance_time, an invalid (NaN) Date
// is NOT folded into null - the setters must distinguish "not a Date" from "a Date holding NaN".
fn date_time_raw(host: *Host, this: Value) ?f64 {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, date_value_key);
    return if (v.is(.number)) v.as_number() else null;
}

// Store `t` (already TimeClip'd by make_time_value) as the instance's time and return it as a
// number. A failed store yields undefined (the spec cannot run out of memory here).
fn store_time(host: *Host, this: Value, t: f64) Value {
    assert(this.is(.object));
    assert(std.math.isNan(t) or @abs(t) <= time_value_max);
    this.as(Object).set_named(host.heap, date_value_key, Value.num(t)) catch return Value.undef;
    return Value.num(t);
}

// A setter's current calendar fields as f64, captured ONCE from the receiver's stored time before
// any argument coercion (a re-entering valueOf must not observe a partially-updated Date). A finite
// Date decomposes into its real fields. An invalid (NaN) Date is all-NaN for a non-reviving setter,
// so any KEPT field forces make_time_value back to NaN (the Date stays invalid); a reviving setter
// (setFullYear/setYear, `revive` true) instead seeds the kept fields from the epoch, so a year
// argument alone resurrects the Date.
const Cur = struct {
    year: f64,
    month: f64,
    day: f64,
    hours: f64,
    minutes: f64,
    seconds: f64,
    millis: f64,
};

fn current_fields(raw: f64, revive: bool) Cur {
    if (!std.math.isFinite(raw)) {
        if (!revive) {
            const nan = std.math.nan(f64);
            return .{
                .year = nan,
                .month = nan,
                .day = nan,
                .hours = nan,
                .minutes = nan,
                .seconds = nan,
                .millis = nan,
            };
        }
        return cur_from(decompose(0)); // +0: a reviving setter seeds the kept fields from the epoch
    }
    assert(@abs(raw) <= time_value_max);
    return cur_from(decompose(@intFromFloat(raw)));
}

fn cur_from(f: Fields) Cur {
    return .{
        .year = fi(f.year),
        .month = fi(f.month),
        .day = fi(f.day),
        .hours = fi(f.hours),
        .minutes = fi(f.minutes),
        .seconds = fi(f.seconds),
        .millis = fi(f.millis),
    };
}

// setFullYear(year[, month[, date]]) / setUTCFullYear (no local zone, so identical): replace the
// year (and optionally month/date), keeping the time-of-day, and revive an invalid Date from the
// epoch. A non-Date receiver is a TypeError (thisTimeValue), now raised natively.
fn date_set_full_year(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, true); // setFullYear revives an invalid Date from the epoch
    // ToNumber the PROVIDED args in order (objects re-enter; a throwing coercion aborts to
    // undefined and the VM re-raises). An absent month/date keeps the current (or epoch) field.
    const y = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    const mo = if (args.len > 1)
        (arg_to_number(host, args[1]) orelse return Value.undef)
    else
        cur.month;
    const d = if (args.len > 2)
        (arg_to_number(host, args[2]) orelse return Value.undef)
    else
        cur.day;
    return store_time(
        host,
        this,
        make_time_value(y, mo, d, cur.hours, cur.minutes, cur.seconds, cur.millis),
    );
}

// setMonth(month[, date]): replace the month (and optionally date). An invalid Date stays invalid,
// but its arguments are still coerced (in order) before the NaN result is decided.
fn date_set_month(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, false);
    const mo = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    const d = if (args.len > 1)
        (arg_to_number(host, args[1]) orelse return Value.undef)
    else
        cur.day;
    return store_time(
        host,
        this,
        make_time_value(cur.year, mo, d, cur.hours, cur.minutes, cur.seconds, cur.millis),
    );
}

// setDate(date): replace the day of the month. An invalid Date stays invalid.
fn date_set_date(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, false);
    const d = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    return store_time(
        host,
        this,
        make_time_value(cur.year, cur.month, d, cur.hours, cur.minutes, cur.seconds, cur.millis),
    );
}

// setHours(hours[, min[, sec[, ms]]]): replace the time-of-day fields from hours onward, each
// trailing field defaulting to the current value. An invalid Date stays invalid.
fn date_set_hours(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, false);
    const h = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    const mi = if (args.len > 1)
        (arg_to_number(host, args[1]) orelse return Value.undef)
    else
        cur.minutes;
    const s = if (args.len > 2)
        (arg_to_number(host, args[2]) orelse return Value.undef)
    else
        cur.seconds;
    const ms = if (args.len > 3)
        (arg_to_number(host, args[3]) orelse return Value.undef)
    else
        cur.millis;
    return store_time(host, this, make_time_value(cur.year, cur.month, cur.day, h, mi, s, ms));
}

// setMinutes(min[, sec[, ms]]): replace the minutes (and optionally seconds/ms), keeping hours.
fn date_set_minutes(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, false);
    const mi = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    const s = if (args.len > 1)
        (arg_to_number(host, args[1]) orelse return Value.undef)
    else
        cur.seconds;
    const ms = if (args.len > 2)
        (arg_to_number(host, args[2]) orelse return Value.undef)
    else
        cur.millis;
    return store_time(
        host,
        this,
        make_time_value(cur.year, cur.month, cur.day, cur.hours, mi, s, ms),
    );
}

// setSeconds(sec[, ms]): replace the seconds (and optionally ms), keeping hours and minutes.
fn date_set_seconds(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, false);
    const s = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    const ms = if (args.len > 1)
        (arg_to_number(host, args[1]) orelse return Value.undef)
    else
        cur.millis;
    return store_time(
        host,
        this,
        make_time_value(cur.year, cur.month, cur.day, cur.hours, cur.minutes, s, ms),
    );
}

// setMilliseconds(ms): replace the millisecond field, keeping every other field.
fn date_set_millis(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, false);
    const ms = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    return store_time(
        host,
        this,
        make_time_value(cur.year, cur.month, cur.day, cur.hours, cur.minutes, cur.seconds, ms),
    );
}

// getYear() (Annex B): YearFromTime - 1900 for the instance, NaN for an invalid Date, a TypeError
// (thisTimeValue) on a non-Date receiver. Distinct from getFullYear, which returns the full year.
fn date_get_year(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    if (!std.math.isFinite(raw)) return Value.num(std.math.nan(f64));
    return Value.num(@floatFromInt(decompose(@intFromFloat(raw)).year - 1900));
}

// setYear(year) (Annex B): like setFullYear with one argument, but a year in 0..99 maps to
// 1900+year. Revives an invalid Date from the epoch; a NaN year argument stores NaN.
fn date_set_year(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = this_time_or_throw(host, this) orelse return Value.undef;
    const cur = current_fields(raw, true); // setYear revives an invalid Date from the epoch
    const yn = arg_to_number(host, arg_at(args, 0)) orelse return Value.undef;
    if (std.math.isNan(yn)) return store_time(host, this, std.math.nan(f64));
    const yt = @trunc(yn);
    const y = if (yt >= 0 and yt <= 99) 1900 + yt else yt;
    return store_time(
        host,
        this,
        make_time_value(y, cur.month, cur.day, cur.hours, cur.minutes, cur.seconds, cur.millis),
    );
}

// The 3-letter weekday abbreviation for a UTC weekday index (0 = Sunday), for the toString family.
fn weekday_name(w: i64) []const u8 {
    assert(w >= 0 and w <= 6);
    const names = [_][]const u8{ "Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat" };
    return names[@intCast(w)];
}

// The 3-letter month abbreviation for a 0-based month index, for the toString family.
fn month_name(m: i64) []const u8 {
    assert(m >= 0 and m <= 11);
    const names = [_][]const u8{
        "Jan", "Feb", "Mar", "Apr", "May", "Jun",
        "Jul", "Aug", "Sep", "Oct", "Nov", "Dec",
    };
    return names[@intCast(m)];
}

// The signed year, zero-padded to at least 4 digits ("1970", "0001", "-0044", "275760"), the
// DateString/toUTCString year form. The magnitude is cast unsigned so "{d:0>4}" omits the sign.
fn format_year(arena: std.mem.Allocator, year: i64) std.mem.Allocator.Error![]const u8 {
    assert(@abs(year) <= year_abs_max);
    const sign: []const u8 = if (year < 0) "-" else "";
    const mag: u64 = @intCast(if (year < 0) -year else year);
    return std.fmt.allocPrint(arena, "{s}{d:0>4}", .{ sign, mag });
}

// "Www Mmm DD YYYY" (e.g. "Thu Jan 01 1970"), the DateString of the toString/toDateString family.
fn format_date_part(arena: std.mem.Allocator, f: Fields) std.mem.Allocator.Error![]const u8 {
    const yr = try format_year(arena, f.year);
    return std.fmt.allocPrint(arena, "{s} {s} {d:0>2} {s}", .{
        weekday_name(f.weekday), month_name(f.month), @as(u64, @intCast(f.day)), yr,
    });
}

// "HH:mm:ss GMT", the TimeString of the toString/toTimeString family (UTC, so no offset here).
fn format_time_part(arena: std.mem.Allocator, f: Fields) std.mem.Allocator.Error![]const u8 {
    return std.fmt.allocPrint(arena, "{d:0>2}:{d:0>2}:{d:0>2} GMT", .{
        @as(u64, @intCast(f.hours)), @as(u64, @intCast(f.minutes)), @as(u64, @intCast(f.seconds)),
    });
}

// The engine has no local time zone, so the zone suffix is always UTC's.
const tz_suffix = "+0000 (Coordinated Universal Time)";

// Hand a freshly formatted string back as an owned Value (undefined on OOM).
fn string_result(host: *Host, text: []const u8) Value {
    assert(text.len > 0);
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// toString(): "Www Mmm DD YYYY HH:mm:ss GMT+0000 (Coordinated Universal Time)", or "Invalid Date".
fn date_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse {
        _ = this_time_or_throw(host, this) orelse return Value.undef; // non-Date -> TypeError
        return string_result(host, "Invalid Date");
    };
    const f = decompose(t);
    const date_part = format_date_part(host.arena, f) catch return Value.undef;
    const time_part = format_time_part(host.arena, f) catch return Value.undef;
    const text = std.fmt.allocPrint(
        host.arena,
        "{s} {s}{s}",
        .{ date_part, time_part, tz_suffix },
    ) catch return Value.undef;
    return string_result(host, text);
}

// toDateString(): the DateString only ("Www Mmm DD YYYY"), or "Invalid Date".
fn date_to_date_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse {
        _ = this_time_or_throw(host, this) orelse return Value.undef; // non-Date -> TypeError
        return string_result(host, "Invalid Date");
    };
    const text = format_date_part(host.arena, decompose(t)) catch return Value.undef;
    return string_result(host, text);
}

// toTimeString(): the TimeString + zone ("HH:mm:ss GMT+0000 (...)"), or "Invalid Date".
fn date_to_time_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse {
        _ = this_time_or_throw(host, this) orelse return Value.undef; // non-Date -> TypeError
        return string_result(host, "Invalid Date");
    };
    const time_part = format_time_part(host.arena, decompose(t)) catch return Value.undef;
    const text = std.fmt.allocPrint(
        host.arena,
        "{s}{s}",
        .{ time_part, tz_suffix },
    ) catch return Value.undef;
    return string_result(host, text);
}

// toUTCString(): "Www, DD Mmm YYYY HH:mm:ss GMT", or "Invalid Date".
fn date_to_utc_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = instance_time(host, this) orelse {
        _ = this_time_or_throw(host, this) orelse return Value.undef; // non-Date -> TypeError
        return string_result(host, "Invalid Date");
    };
    const f = decompose(t);
    const yr = format_year(host.arena, f.year) catch return Value.undef;
    const time_part = format_time_part(host.arena, f) catch return Value.undef;
    const text = std.fmt.allocPrint(host.arena, "{s}, {d:0>2} {s} {s} {s}", .{
        weekday_name(f.weekday), @as(u64, @intCast(f.day)), month_name(f.month), yr, time_part,
    }) catch return Value.undef;
    return string_result(host, text);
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

// toISOString(): the instance time as "YYYY-MM-DDTHH:mm:ss.sssZ". A non-Date receiver is a
// TypeError (thisTimeValue) and an invalid (NaN) Date is a RangeError - both now raised natively.
fn date_to_iso_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const raw = date_time_raw(host, this) orelse {
        host.throw_error(.type_error, "Date.prototype.toISOString called on a non-Date");
        return Value.undef;
    };
    if (!std.math.isFinite(raw)) { // an invalid (NaN/non-finite) Date has no ISO form
        host.throw_error(.range_error, "Invalid time value");
        return Value.undef;
    }
    assert(@abs(raw) <= time_value_max);
    const t: i64 = @intFromFloat(raw);
    const text = format_iso(host.arena, t) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// toJSON(key): the spec-GENERIC serializer. It ToPrimitive(this, number)s for a non-finite time
// value (which serializes as JSON null) and otherwise returns Invoke(this, "toISOString") - so it
// works on ANY object carrying a callable toISOString, not just a Date. A nullish receiver, or one
// whose toISOString is absent/non-callable, is the spec TypeError.
fn date_to_json(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    // 1-2. O = ToObject(this): a nullish receiver is a TypeError before any coercion.
    if (this.is(.undef) or this.is(.nul)) {
        host.throw_error(.type_error, "Date.prototype.toJSON called on null or undefined");
        return Value.undef;
    }
    // 3. tv = ToPrimitive(O, number); 4. a non-finite Number time value serializes as JSON null.
    const tv = host.to_primitive(this, .number) catch |e| {
        stage_coercion_abort(host, e);
        return Value.undef;
    };
    const non_finite = tv.is(.number) and !std.math.isFinite(tv.as_number());
    gc.drop(host.heap, tv);
    if (non_finite) return Value.nul;
    // 5. return Invoke(O, "toISOString"). A boxed-primitive receiver (this subset does not box) has
    // no toISOString, so a non-object receiver is the spec's eventual Invoke TypeError.
    if (!this.is(.object)) {
        host.throw_error(.type_error, "Date.prototype.toJSON: receiver has no toISOString method");
        return Value.undef;
    }
    const key = host.heap.atoms.intern(host.heap.gpa, "toISOString") catch return Value.undef;
    const method = value.get_method(host.heap, this.as(Object), key);
    if (!value.is_callable(method, &host.heap.atoms)) {
        host.throw_error(.type_error, "Date.prototype.toJSON: toISOString is not callable");
        return Value.undef;
    }
    return host.call_with_this(method, this, &.{}) catch return Value.undef;
}

// The epoch ms for `new Date(...)`: no args is the host clock; one string parses; one Date copies
// its time; any other single value is ToPrimitive then (string -> parse, else ToNumber) + TimeClip;
// two or more are UTC calendar fields coerced in order. Returns null to ABORT when an argument's
// coercion throws (the caller returns undefined and the VM re-raises the staged throw).
fn construct_time(host: *Host, args: []const Value) ?f64 {
    // TimeClip the host clock too: set_time takes any i64, so a far-future value must clamp to
    // NaN rather than be stored unclipped (instance_time asserts the stored value is in range).
    if (args.len == 0) return time_clip(@floatFromInt(host.time_ms));
    if (args.len == 1) {
        const a = args[0];
        // A Date instance copies its stored time directly (no ToPrimitive); any other value is
        // ToPrimitive(default == number), then a String parses and anything else is ToNumber.
        if (a.is(.object)) {
            const v = a.as(Object).get_named(&host.heap.atoms, date_value_key);
            if (v.is(.number)) return time_clip(v.as_number());
        }
        // ToPrimitive(a, number) through the shared substrate (an object/array re-enters
        // valueOf/toString; a throwing coercion is bridged and propagates). A String result is
        // PARSED as a date; anything else is ToNumber'd.
        const prim = host.to_primitive(a, .number) catch |e| {
            stage_coercion_abort(host, e);
            return null;
        };
        defer gc.drop(host.heap, prim);
        if (prim.is(.string)) return date_parse_impl(prim.as(value.String).bytes);
        return time_clip(value.to_number(prim));
    }
    // ToNumber each field IN ORDER (objects re-enter; a throwing coercion aborts). An absent date
    // defaults to 1, the absent time fields to 0.
    const y = arg_to_number(host, args[0]) orelse return null;
    const mo = arg_to_number(host, args[1]) orelse return null;
    const d = if (args.len > 2) (arg_to_number(host, args[2]) orelse return null) else 1;
    const h = if (args.len > 3) (arg_to_number(host, args[3]) orelse return null) else 0;
    const mi = if (args.len > 4) (arg_to_number(host, args[4]) orelse return null) else 0;
    const s = if (args.len > 5) (arg_to_number(host, args[5]) orelse return null) else 0;
    const ms = if (args.len > 6) (arg_to_number(host, args[6]) orelse return null) else 0;
    return fields_to_ms(y, mo, d, h, mi, s, ms);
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
    const t = construct_time(host, args) orelse return Value.undef; // a throwing arg aborts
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

// `Date(...)` called as a function (no new): the spec ignores the arguments and returns the
// toString text for the current host clock (the "Www Mmm DD YYYY HH:mm:ss GMT..." form).
fn js_date_call(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const t = time_clip(@floatFromInt(host.time_ms));
    if (!std.math.isFinite(t)) return string_result(host, "Invalid Date");
    assert(@abs(t) <= time_value_max);
    const f = decompose(@intFromFloat(t));
    const date_part = format_date_part(host.arena, f) catch return Value.undef;
    const time_part = format_time_part(host.arena, f) catch return Value.undef;
    const text = std.fmt.allocPrint(
        host.arena,
        "{s} {s}{s}",
        .{ date_part, time_part, tz_suffix },
    ) catch return Value.undef;
    return string_result(host, text);
}

// Date.prototype[@@toPrimitive](hint): "string" or "default" tries toString first, "number"
// valueOf first (so `date + ''` is the date's string); any other hint, or a non-object
// receiver, is the TypeError.
fn date_to_primitive(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (value.is_primitive(this)) {
        host.throw_error(.type_error, "Date.prototype[Symbol.toPrimitive] called on a non-object");
        return Value.undef;
    }
    const hint_arg = if (args.len > 0) args[0] else Value.undef;
    const hint: value.ToPrimitiveHint = blk: {
        if (hint_arg.is(.string)) {
            const h = hint_arg.as(value.String).bytes;
            if (std.mem.eql(u8, h, "string") or std.mem.eql(u8, h, "default")) break :blk .string;
            if (std.mem.eql(u8, h, "number")) break :blk .number;
        }
        host.throw_error(.type_error, "Invalid hint for Date.prototype[Symbol.toPrimitive]");
        return Value.undef;
    };
    return host.ordinary_to_primitive(this, hint) catch |e| {
        stage_coercion_abort(host, e);
        return Value.undef;
    };
}

pub fn build_date_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "getTime", Value.from_native(&date_get_time));
    try p.set_named(heap, "valueOf", Value.from_native(&date_get_time));
    try p.set_named(heap, "toISOString", Value.from_native(&date_to_iso_string));
    try p.set_named(heap, "toJSON", Value.from_native(&date_to_json));
    try value.set_well_known(heap, p, .to_primitive, Value.from_native(&date_to_primitive));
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
    // The field SETTERS. No local time zone, so each local setter equals its UTC counterpart.
    try p.set_named(heap, "setFullYear", Value.from_native(&date_set_full_year));
    try p.set_named(heap, "setUTCFullYear", Value.from_native(&date_set_full_year));
    try p.set_named(heap, "setMonth", Value.from_native(&date_set_month));
    try p.set_named(heap, "setUTCMonth", Value.from_native(&date_set_month));
    try p.set_named(heap, "setDate", Value.from_native(&date_set_date));
    try p.set_named(heap, "setUTCDate", Value.from_native(&date_set_date));
    try p.set_named(heap, "setHours", Value.from_native(&date_set_hours));
    try p.set_named(heap, "setUTCHours", Value.from_native(&date_set_hours));
    try p.set_named(heap, "setMinutes", Value.from_native(&date_set_minutes));
    try p.set_named(heap, "setUTCMinutes", Value.from_native(&date_set_minutes));
    try p.set_named(heap, "setSeconds", Value.from_native(&date_set_seconds));
    try p.set_named(heap, "setUTCSeconds", Value.from_native(&date_set_seconds));
    try p.set_named(heap, "setMilliseconds", Value.from_native(&date_set_millis));
    try p.set_named(heap, "setUTCMilliseconds", Value.from_native(&date_set_millis));
    // Annex B getYear/setYear (1900-relative year).
    try p.set_named(heap, "getYear", Value.from_native(&date_get_year));
    try p.set_named(heap, "setYear", Value.from_native(&date_set_year));
    // The human-readable string forms (all UTC, the engine's only zone).
    try p.set_named(heap, "toString", Value.from_native(&date_to_string));
    try p.set_named(heap, "toDateString", Value.from_native(&date_to_date_string));
    try p.set_named(heap, "toTimeString", Value.from_native(&date_to_time_string));
    try p.set_named(heap, "toUTCString", Value.from_native(&date_to_utc_string));
    try p.set_named(heap, "toGMTString", Value.from_native(&date_to_utc_string)); // Annex B alias
    try p.set_named(heap, "toLocaleString", Value.from_native(&date_to_string));
    try p.set_named(heap, "toLocaleDateString", Value.from_native(&date_to_date_string));
    try p.set_named(heap, "toLocaleTimeString", Value.from_native(&date_to_time_string));
    assert(p.shape.prop_count == 47);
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

fn define_date_ctor_data(heap: *gc.Heap, obj: *Object) gc.Error!void {
    try define_ctor_data(heap, obj, "length", Value.num(7));
    const name = try value.new_string(heap, "Date");
    define_ctor_data(heap, obj, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
}

/// Builds the `Date` object: the statics (now/parse/UTC), the reserved call/construct handlers
/// that make `Date(...)` / `new Date(...)` invocable, a `prototype` property (Date.prototype),
/// and the `prototype.constructor === Date` back-link (a cycle the collector reclaims).
pub fn build_date(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&js_date_call));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&js_date_construct));
    try define_date_ctor_data(heap, o);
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
    assert(o.shape.prop_count == 8);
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
    while (fail_index < 360) : (fail_index += 1) {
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
        .{ "String(Date.length)", "7" },
        .{ "Date.name", "Date" },
        .{ "String(Object.getPrototypeOf(Date)===Function.prototype)", "true" },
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
        // The extended +-6-digit year (ISO 8601), at and beyond the TimeClip range. The
        // round-trip with toISOString (which emits the same extended form) must close.
        .{ "String(Date.parse(\"-271821-04-20T00:00:00.000Z\"))", "-8640000000000000" },
        .{ "String(Date.parse(\"+275760-09-13T00:00:00.000Z\"))", "8640000000000000" },
        // one ms past either bound TimeClips to NaN, and "-000000" is a disallowed negative zero.
        .{ "String(Date.parse(\"-271821-04-19T23:59:59.999Z\"))", "NaN" },
        .{ "String(Date.parse(\"+275760-09-13T00:00:00.001Z\"))", "NaN" },
        .{ "String(Date.parse(\"-000000-01-01T00:00:00.000Z\"))", "NaN" },
        // negative extended-year date-only string parses and decomposes through getUTCFullYear.
        .{ "String(new Date(\"-000001-07-01T00:00Z\").getUTCFullYear())", "-1" },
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
        // toJSON mirrors toISOString for a finite Date, but serializes an invalid Date as null
        // (where toISOString is a RangeError).
        .{ "new Date(0).toJSON()", "1970-01-01T00:00:00.000Z" },
        .{ "String(new Date(Number.NaN).toJSON())", "null" },
        // toJSON is GENERIC: it invokes the receiver's own toISOString (any object, not just Date).
        .{ "Date.prototype.toJSON.call({toISOString:function(){return \"X\";}})", "X" },
        .{
            "var r=''; try { Date.prototype.toJSON.call(undefined) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.toJSON.call({}) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{ "String(typeof new Date(0).toISOString())", "string" },
        // toISOString on an invalid (NaN) Date -> RangeError; on a non-Date receiver -> TypeError.
        .{
            "var r=''; try { new Date(Number.NaN).toISOString() }" ++
                " catch(e){ r = e.name } r",
            "RangeError",
        },
        .{
            "var r=''; try { Date.prototype.toISOString.call({}) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=false; try { new Date(NaN).toISOString() }" ++
                " catch(e){ r = e instanceof RangeError } String(r)",
            "true",
        },
        .{ "String(new Date(\"2000-01-01T00:00:00.000Z\").getTime())", "946684800000" },
        .{ "String(new Date(2000, 0, 1).getUTCFullYear())", "2000" }, // fields are UTC here
        .{ "String(new Date(0).getTimezoneOffset())", "0" },
        .{ "String(new Date(Number.NaN).getTime())", "NaN" },
        // setTime mutates the instance, observable through getTime.
        .{ "var d = new Date(0); d.setTime(1000); String(d.getTime())", "1000" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Date.prototype: the field SETTERS match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Each setter mutates the instance and returns the new time value; a getter or toISOString
    // then observes it. The receiver is a function-free frame local, so the heap returns to
    // baseline. The UTC and local setter are one and the same here (no local time zone).
    const cases = [_][2][]const u8{
        // setFullYear with one/two/three args; the trailing fields keep their current values.
        .{ "var d=new Date(0); d.setFullYear(2000); String(d.getUTCFullYear())", "2000" },
        .{ "var d=new Date(0); d.setFullYear(2000,5); String(d.getUTCMonth())", "5" },
        .{
            "var d=new Date(0); d.setFullYear(2000,5,15); d.toISOString()",
            "2000-06-15T00:00:00.000Z",
        },
        // setFullYear returns the new time value (the epoch ms).
        .{ "String(new Date(0).setFullYear(1970))", "0" },
        // a two-digit year is taken LITERALLY by setFullYear (no 1900 remap).
        .{ "var d=new Date(0); d.setFullYear(99); String(d.getUTCFullYear())", "99" },
        // setMonth rolls over into the next year; setDate past the month length rolls forward.
        .{
            "var d=new Date(946684800000); d.setMonth(13); d.toISOString()",
            "2001-02-01T00:00:00.000Z",
        },
        .{ "var d=new Date(0); d.setDate(32); d.toISOString()", "1970-02-01T00:00:00.000Z" },
        // setHours/Minutes/Seconds/Milliseconds, including the multi-arg setHours form.
        .{ "var d=new Date(0); d.setHours(1,2,3,4); d.toISOString()", "1970-01-01T01:02:03.004Z" },
        .{ "var d=new Date(0); d.setMinutes(30); String(d.getUTCMinutes())", "30" },
        .{ "var d=new Date(0); d.setSeconds(45); String(d.getUTCSeconds())", "45" },
        .{ "var d=new Date(0); d.setMilliseconds(123); String(d.getUTCMilliseconds())", "123" },
        // the UTC variants resolve to the same native (no local zone).
        .{ "var d=new Date(0); d.setUTCFullYear(2010); String(d.getUTCFullYear())", "2010" },
        // setFullYear REVIVES an invalid Date from the epoch; setMonth on a NaN Date stays NaN.
        .{
            "var d=new Date(Number.NaN); d.setFullYear(1999); d.toISOString()",
            "1999-01-01T00:00:00.000Z",
        },
        .{ "var d=new Date(Number.NaN); d.setMonth(5); String(d.getTime())", "NaN" },
        // a NaN argument poisons the result.
        .{ "var d=new Date(0); d.setHours(Number.NaN); String(d.getTime())", "NaN" },
        // Annex B getYear/setYear (1900-relative; 0..99 remaps to 1900+year).
        .{ "String(new Date(0).getYear())", "70" },
        .{ "var d=new Date(0); d.setYear(99); String(d.getUTCFullYear())", "1999" },
        .{ "var d=new Date(0); d.setYear(2025); String(d.getUTCFullYear())", "2025" },
        // setFullYear is not inherited by a number (its proto is Number.prototype, not Date).
        .{ "String((5).setFullYear)", "undefined" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Date: an object argument re-enters ToNumber/ToPrimitive on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // An OBJECT argument to Date.UTC / new Date / a setter re-enters the active backend through
    // ToPrimitive(number) - the user's valueOf (then toString) runs and its primitive result flows
    // into the field math. Each case reduces to a NUMBER, so expect_fn_num compares the completion
    // format-independently on BOTH backends and the per-engine deinit collector is the leak oracle
    // (it reclaims the valueOf closures' prototype cycles). The spec's
    // left-to-right coercion ORDER is covered by the built-ins/Date *coercion-order* conformance
    // tests; each case here pins the coerced VALUE that flowed through the re-entry.
    const cases = [_]struct { src: []const u8, want: f64 }{
        // Date.UTC coerces each object field (1970-01-02 -> one day past the epoch).
        .{
            .src = "Date.UTC({valueOf:function(){return 1970;}}," ++
                "{valueOf:function(){return 0;}},{valueOf:function(){return 2;}})",
            .want = 86400000,
        },
        // new Date(fields...) coerces its object fields.
        .{
            .src = "new Date({valueOf:function(){return 2000;}}," ++
                "{valueOf:function(){return 0;}}).getUTCFullYear()",
            .want = 2000,
        },
        // a setter coerces each provided object argument, then applies it.
        .{
            .src = "var d=new Date(0); d.setFullYear({valueOf:function(){return 2001;}}," ++
                "{valueOf:function(){return 2;}}); d.getUTCMonth()",
            .want = 2,
        },
        .{
            .src = "var d=new Date(0); d.setMonth({valueOf:function(){return 5;}});" ++
                " d.getUTCMonth()",
            .want = 5,
        },
        // an invalid Date still coerces every provided argument before staying NaN.
        .{
            .src = "var d=new Date(Number.NaN);" ++
                " d.setHours({valueOf:function(){return 1;}}," ++
                "{valueOf:function(){return 2;}}); d.getTime()",
            .want = std.math.nan(f64),
        },
        // new Date(obj): ToPrimitive(number) - valueOf wins when it yields a primitive number.
        .{ .src = "new Date({valueOf:function(){return 0;}}).getTime()", .want = 0 },
        // when valueOf yields a non-primitive (inherited Object.prototype.valueOf -> the object),
        // toString wins; a String result is PARSED as a date rather than ToNumber'd.
        .{
            .src = "new Date({toString:function(){return \"1970-01-01\";}}).getTime()",
            .want = 0,
        },
        // setTime coerces its object argument through valueOf too.
        .{
            .src = "var d=new Date(0); d.setTime({valueOf:function(){return 1000;}});" ++
                " d.getTime()",
            .want = 1000,
        },
    };
    for (cases) |c| try engine_mod.expect_fn_num(ta, c.src, c.want);
}

test "Date.prototype: the human-readable string forms match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // toString/toDateString/toTimeString/toUTCString in the engine's only (UTC) zone, plus the
    // "Invalid Date" sentinel. Every case ends in a string; both backends must agree.
    const cases = [_][2][]const u8{
        .{
            "new Date(0).toString()",
            "Thu Jan 01 1970 00:00:00 GMT+0000 (Coordinated Universal Time)",
        },
        .{ "new Date(0).toDateString()", "Thu Jan 01 1970" },
        .{ "new Date(0).toTimeString()", "00:00:00 GMT+0000 (Coordinated Universal Time)" },
        .{ "new Date(0).toUTCString()", "Thu, 01 Jan 1970 00:00:00 GMT" },
        .{ "new Date(0).toGMTString()", "Thu, 01 Jan 1970 00:00:00 GMT" },
        .{ "new Date(1700000000123).toUTCString()", "Tue, 14 Nov 2023 22:13:20 GMT" },
        .{ "new Date(1700000000123).toDateString()", "Tue Nov 14 2023" },
        .{ "new Date(Number.NaN).toString()", "Invalid Date" },
        .{ "new Date(Number.NaN).toUTCString()", "Invalid Date" },
        // toLocale* alias the plain forms (no Intl in subset).
        .{ "new Date(0).toLocaleDateString()", "Thu Jan 01 1970" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Date.prototype: thisTimeValue throws a TypeError on a non-Date receiver on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Every Date.prototype method begins with thisTimeValue: a primitive receiver, or a plain
    // object / Date.prototype itself (no [[DateValue]] slot), is a TypeError. Each is caught and
    // its `name` taken (a string completion), so both backends agree byte-for-byte and the heap
    // returns to baseline. An INVALID (NaN) Date is still a Date, so its getters yield NaN and its
    // string forms yield "Invalid Date" (no throw) - the throw is reserved for a foreign `this`.
    const cases = [_][2][]const u8{
        // getters reached through the first-class native via .call on a primitive `this`.
        .{
            "var r=''; try { Date.prototype.getTime.call(0) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.getFullYear.call(null) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.getUTCHours.call(\"x\") }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.getTimezoneOffset.call(true) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        // a plain object and Date.prototype itself have no [[DateValue]] slot.
        .{
            "var r=''; try { Date.prototype.getTime.call({}) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{ "var r=''; try { Date.prototype.getTime() } catch(e){ r = e.name } r", "TypeError" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Date.prototype: setter/string receiver throws match both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        // setters validate the receiver before any input coercion.
        .{
            "var r=''; try { Date.prototype.setTime.call(0, 1) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.setFullYear.call(undefined, 2000) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.setMonth.call({}, 5) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.toString.call(0) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Date.prototype.toUTCString.call({}) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        // a genuine instance, not just a name match.
        .{
            "var r=false; try { Date.prototype.getTime.call(0) }" ++
                " catch(e){ r = e instanceof TypeError } String(r)",
            "true",
        },
        // an invalid (NaN) Date is still a Date, not a throw.
        .{ "String(new Date(Number.NaN).getUTCFullYear())", "NaN" },
        .{ "new Date(Number.NaN).toString()", "Invalid Date" },
        // a valid receiver still works (the throw path does not shadow the success path).
        .{ "String(new Date(0).getUTCFullYear())", "1970" },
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
