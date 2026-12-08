//! The intrinsic `String.prototype` (the method battery) plus the `String()` coercion
//! global. The prototype is wired into heap.kind_proto so a primitive string resolves its
//! methods through it; String(x) is a plain coercion function. Both opt-in.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");
const abstract_ops = @import("../abstract_ops.zig");
const regexp = @import("regexp.zig");

const Value = value.Value;
const Object = value.Object;
const Array = value.Array;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const arg_at = common.arg_at;

// slice-style relative index: a negative counts from the end (len + rel), clamped to
// [0, len]. +/-Infinity saturate to len / 0. The clamp keeps @intFromFloat in range.
fn str_clamp_rel(rel: f64, len: usize) usize {
    const lenf: f64 = @floatFromInt(len);
    const out: usize = if (rel < 0)
        (if (lenf + rel < 0) 0 else @intFromFloat(lenf + rel))
    else
        (if (rel >= lenf) len else @intFromFloat(rel));
    assert(out <= len);
    return out;
}

// substring-style absolute index: clamp to [0, len] with no negative wraparound.
fn str_clamp_abs(n: f64, len: usize) usize {
    const lenf: f64 = @floatFromInt(len);
    const out: usize = if (n < 0) 0 else if (n >= lenf) len else @intFromFloat(n);
    assert(out <= len);
    return out;
}

// The reserved own key (leading NUL, unreachable from any lexer identifier) under which a String
// wrapper object (`new String(x)`, and String.prototype itself) stores its boxed [[StringData]].
const string_data_key = "\x00string_data";
const string_iter_data_key = "\x00string_iter_data";
const string_iter_index_key = "\x00string_iter_index";

// The boxed primitive of a String wrapper (an object carrying the reserved string-data slot),
// or null for any other object. Lets a String.prototype method unbox a `new String(x)` receiver.
fn wrapper_bytes(host: *Host, o: *Object) ?[]const u8 {
    const v = o.get_named(&host.heap.atoms, string_data_key);
    return if (v.is(.string)) v.as(value.String).bytes else null;
}

// The method receiver as a byte string: RequireObjectCoercible + ToString (sec.7.2.1 + 7.1.17),
// routed through the shared abstract operations so the receiver inherits their fixed edges - a
// plain object coerces through its user toString/valueOf (re-entering the active VM), and a
// throwing valueOf/toString now PROPAGATES its exact thrown value onto the native channel (rather
// than collapsing to a generic TypeError). A primitive string borrows its own bytes (the hot
// path, no allocation); a String wrapper unboxes its [[StringData]] slot directly (no re-entry).
// A null or undefined receiver is the RequireObjectCoercible TypeError, and a symbol is the
// ToString-of-Symbol TypeError (a string.zig spec-correctness kept ahead of the value layer's F4
// deferral, where ToString(symbol) renders "Symbol(desc)"): each is staged on the host throw
// channel and `null` is returned, so the caller's `orelse` default returns and the VM re-raises
// the throw as a catchable exception. Returns null on the OOM scratch path too (channel clear,
// degrading to the no-receiver default). The coerced bytes live in arena scratch.
fn this_string(host: *Host, this: Value) ?[]const u8 {
    if (this.is(.string)) return this.as(value.String).bytes; // hot path: borrow the bytes
    abstract_ops.require_object_coercible(host, this) catch return null;
    if (this.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    if (this.is(.object)) {
        if (wrapper_bytes(host, this.as(Object))) |b| return b; // unbox without re-entry
    }
    return coerce_to_bytes(host, this);
}

// ToString on an ARGUMENT the spec coerces with ToString (a search string, a replacement, a
// separator, a fill, ...), routed through sec.7.1.17 so an object argument re-enters its user
// toString/valueOf (a throwing one propagates its exact thrown value) and an array reduces to its
// comma join (Array.prototype.toString). A symbol is the spec's ToString-of-Symbol TypeError (kept
// ahead of the value layer's F4 deferral, where it renders "Symbol(desc)"). A primitive string
// borrows its own bytes (the hot path - the VM owns the argument for the call). Returns null on a
// thrown / staged coercion (the caller returns its default and the VM re-raises) or on OOM (channel
// clear). The coerced bytes live in arena scratch. NOT used by the String()/new String()
// coercions, where String(symbol) -> "Symbol(desc)" is the valid explicit coercion.
fn arg_string(host: *Host, v: Value) ?[]const u8 {
    if (v.is(.string)) return v.as(value.String).bytes; // hot path: borrow (the VM owns it)
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    return coerce_to_bytes(host, v);
}

// The shared ToString-into-arena tail of this_string / arg_string: sec.7.1.17 yields an OWNED heap
// String; copy its bytes into arena scratch (so they outlive the temporary once the owned ref is
// released) and map a failure to the null convention. The caller has already rejected a bare
// symbol, so the only ToString throw reaching here is a re-entrant valueOf/toString fault.
fn coerce_to_bytes(host: *Host, v: Value) ?[]const u8 {
    const owned = abstract_ops.to_string(host, v) catch |e| {
        coercion_failed(host, e);
        return null;
    };
    defer gc.drop(host.heap, owned); // owned primitive String: released once the bytes are copied
    return host.arena.dupe(u8, owned.as(value.String).bytes) catch null;
}

// ToIntegerOrInfinity on an ARGUMENT (a position / count / length), routed through sec.7.1.5: an
// object re-enters its user valueOf/toString via ToPrimitive(number) (a throwing one propagates),
// an array reduces to its comma join, and any other value truncates toward zero. A symbol is the
// spec's ToNumber-of-Symbol TypeError (ahead of the value layer's F4 deferral, where it NaNs to 0).
// Returns null (the caller's `orelse` default returns and the VM re-raises) on a thrown / staged
// coercion.
fn arg_integer(host: *Host, v: Value) ?f64 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a number");
        return null;
    }
    return abstract_ops.to_integer_or_infinity(host, v) catch |e| {
        coercion_failed(host, e);
        return null;
    };
}

// ToNumber on an ARGUMENT (the RAW number, NOT truncated - fromCharCode's ToUint16 and
// fromCodePoint's integral/range checks need the fractional value), routed through sec.7.1.4: an
// object re-enters its user valueOf/toString via ToPrimitive(number) (a throwing one propagates).
// A symbol is the spec's ToNumber-of-Symbol TypeError. Null on a thrown / staged coercion.
fn arg_number(host: *Host, v: Value) ?f64 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a number");
        return null;
    }
    return abstract_ops.to_number(host, v) catch |e| {
        coercion_failed(host, e);
        return null;
    };
}

// Map a re-entrant abstract-operation failure to the native helpers' null convention, ensuring a
// catchable throw is staged so the caller's `orelse` default + the VM re-raise surface a real
// exception. error.Thrown already bridged the user's EXACT thrown value onto the host channel
// (host.to_primitive's stage_thrown), so the channel is set - leave it untouched. A semantic VM
// fault (a ToPrimitive that found no primitive valueOf/toString) arrives with the channel still
// clear, so stage the matching "cannot convert to primitive" TypeError, as the ad-hoc coercion
// did. OOM degrades silently (channel clear), matching the prior contract.
fn coercion_failed(host: *Host, e: anyerror) void {
    if (e == error.OutOfMemory) return;
    if (!host.pending_set)
        host.throw_error(.type_error, "Cannot convert object to primitive value");
}

fn string_to_upper(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const src = this_string(host, this) orelse return Value.undef;
    const buf = host.heap.gpa.alloc(u8, src.len) catch return Value.undef; // adopted below
    for (src, 0..) |c, i| buf[i] = std.ascii.toUpper(c);
    const s = value.new_string_adopt(host.heap, buf) catch return Value.undef;
    return Value.ref(s);
}

fn string_to_locale_upper(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return string_to_upper(ctx, this, args);
}

fn string_to_lower(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const src = this_string(host, this) orelse return Value.undef;
    const buf = host.heap.gpa.alloc(u8, src.len) catch return Value.undef; // adopted below
    for (src, 0..) |c, i| buf[i] = std.ascii.toLower(c);
    const s = value.new_string_adopt(host.heap, buf) catch return Value.undef;
    return Value.ref(s);
}

fn string_to_locale_lower(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return string_to_lower(ctx, this, args);
}

fn string_char_at(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const idx = arg_integer(host, arg_at(args, 0)) orelse return Value.undef;
    const in_range = idx >= 0 and idx < @as(f64, @floatFromInt(bytes.len));
    const slice: []const u8 = if (in_range) bytes[@intFromFloat(idx)..][0..1] else "";
    const s = value.new_string(host.heap, slice) catch return Value.undef;
    return Value.ref(s);
}

// String.prototype.at: like charAt but a negative index counts from the end and an
// out-of-range index is undefined (not "").
fn string_at(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const rel = arg_integer(host, arg_at(args, 0)) orelse return Value.undef;
    const lenf: f64 = @floatFromInt(bytes.len);
    const k = if (rel < 0) lenf + rel else rel;
    if (k < 0 or k >= lenf) return Value.undef;
    const idx: usize = @intFromFloat(k);
    assert(idx < bytes.len);
    const s = value.new_string(host.heap, bytes[idx..][0..1]) catch return Value.undef;
    return Value.ref(s);
}

fn string_char_code_at(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.num(std.math.nan(f64));
    const pos = arg_integer(host, arg_at(args, 0)) orelse return Value.num(std.math.nan(f64));
    if (pos < 0 or pos >= @as(f64, @floatFromInt(bytes.len))) return Value.num(std.math.nan(f64));
    const idx: usize = @intFromFloat(pos);
    assert(idx < bytes.len);
    return Value.num(@floatFromInt(bytes[idx]));
}

// String.prototype.codePointAt: like charCodeAt over the ASCII subset, but an
// out-of-range index is undefined rather than NaN.
fn string_code_point_at(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const pos = arg_integer(host, arg_at(args, 0)) orelse return Value.undef;
    if (pos < 0 or pos >= @as(f64, @floatFromInt(bytes.len))) return Value.undef;
    const idx: usize = @intFromFloat(pos);
    assert(idx < bytes.len);
    return Value.num(@floatFromInt(bytes[idx]));
}

fn string_slice(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const from = str_clamp_rel(
        arg_integer(host, arg_at(args, 0)) orelse return Value.undef,
        bytes.len,
    );
    const end_arg = arg_at(args, 1);
    const to = if (end_arg.is(.undef))
        bytes.len
    else
        str_clamp_rel(arg_integer(host, end_arg) orelse return Value.undef, bytes.len);
    const hi = if (to > from) to else from;
    assert(from <= bytes.len);
    assert(hi <= bytes.len);
    const s = value.new_string(host.heap, bytes[from..hi]) catch return Value.undef;
    return Value.ref(s);
}

fn string_substring(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const a = str_clamp_abs(
        arg_integer(host, arg_at(args, 0)) orelse return Value.undef,
        bytes.len,
    );
    const end_arg = arg_at(args, 1);
    const b = if (end_arg.is(.undef))
        bytes.len
    else
        str_clamp_abs(arg_integer(host, end_arg) orelse return Value.undef, bytes.len);
    const lo = if (a < b) a else b;
    const hi = if (a < b) b else a;
    assert(lo <= hi);
    assert(hi <= bytes.len);
    const s = value.new_string(host.heap, bytes[lo..hi]) catch return Value.undef;
    return Value.ref(s);
}

// String.prototype.substr (Annex B): start (negative counts from the end) plus a length.
fn string_substr(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const lenf: f64 = @floatFromInt(bytes.len);
    const start_i = arg_integer(host, arg_at(args, 0)) orelse return Value.undef;
    const from: usize = if (start_i < 0)
        (if (lenf + start_i < 0) 0 else @intFromFloat(lenf + start_i))
    else
        (if (start_i >= lenf) bytes.len else @intFromFloat(start_i));
    const len_arg = arg_at(args, 1);
    const want = if (len_arg.is(.undef))
        lenf
    else
        arg_integer(host, len_arg) orelse return Value.undef;
    const avail = bytes.len - from;
    const availf: f64 = @floatFromInt(avail);
    const take: usize = if (want <= 0) 0 else if (want >= availf) avail else @intFromFloat(want);
    assert(from + take <= bytes.len);
    const s = value.new_string(host.heap, bytes[from .. from + take]) catch return Value.undef;
    return Value.ref(s);
}

fn string_index_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.num(-1);
    const search = arg_string(host, arg_at(args, 0)) orelse return Value.num(-1);
    const pos = str_clamp_abs(
        arg_integer(host, arg_at(args, 1)) orelse return Value.num(-1),
        bytes.len,
    );
    const found = std.mem.indexOfPos(u8, bytes, pos, search);
    return Value.num(if (found) |p| @floatFromInt(p) else -1);
}

fn string_last_index_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.num(-1);
    const search = arg_string(host, arg_at(args, 0)) orelse return Value.num(-1);
    const found = std.mem.lastIndexOf(u8, bytes, search);
    return Value.num(if (found) |p| @floatFromInt(p) else -1);
}

fn string_includes(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.from_bool(false);
    const search = arg_string(host, arg_at(args, 0)) orelse return Value.from_bool(false);
    const pos = str_clamp_abs(
        arg_integer(host, arg_at(args, 1)) orelse return Value.from_bool(false),
        bytes.len,
    );
    return Value.from_bool(std.mem.indexOfPos(u8, bytes, pos, search) != null);
}

fn string_starts_with(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.from_bool(false);
    const search = arg_string(host, arg_at(args, 0)) orelse return Value.from_bool(false);
    const pos = str_clamp_abs(
        arg_integer(host, arg_at(args, 1)) orelse return Value.from_bool(false),
        bytes.len,
    );
    const fits = bytes.len - pos >= search.len;
    return Value.from_bool(fits and std.mem.startsWith(u8, bytes[pos..], search));
}

fn string_ends_with(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.from_bool(false);
    const search = arg_string(host, arg_at(args, 0)) orelse return Value.from_bool(false);
    const end_arg = arg_at(args, 1);
    const endp = if (end_arg.is(.undef))
        bytes.len
    else
        str_clamp_abs(arg_integer(host, end_arg) orelse return Value.from_bool(false), bytes.len);
    const fits = endp >= search.len;
    return Value.from_bool(fits and std.mem.endsWith(u8, bytes[0..endp], search));
}

// GetMethod(arg, @@name): the callable hook to delegate a String.prototype
// method to (RegExp.prototype carries them), null when the argument has none,
// error.Thrown when the property read throws or the value is not callable (the
// error is staged). The returned hook is OWNED.
fn pattern_hook(host: *Host, arg: Value, which: value.WellKnown) error{Thrown}!?Value {
    if (!arg.is(.object) and !arg.is(.array) and !arg.is(.closure)) return null;
    const atom = value.well_known_key_lookup(host.heap, which) orelse return null;
    assert(value.is_symbol_key(atom));
    const v = host.get_property(arg, atom) catch return error.Thrown;
    if (v.is(.undef) or v.is(.nul)) {
        gc.drop(host.heap, v);
        return null;
    }
    if (!value.is_callable(v, &host.heap.atoms)) {
        gc.drop(host.heap, v);
        if (!host.pending_set) {
            host.throw_error(.type_error, "pattern method is not callable");
        }
        return error.Thrown;
    }
    return v;
}

// The shared @@-dispatch of String.prototype match/search: delegate to the
// argument's hook when it has one (a RegExp, or any object overriding it), else
// coerce the argument into a fresh RegExp and run `fallback` on it directly.
fn dispatch_pattern_method(
    ctx: *anyopaque,
    this: Value,
    args: []const Value,
    which: value.WellKnown,
    comptime fallback: fn (host: *Host, re: *Object, input: []const u8) Value,
) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const arg = arg_at(args, 0);
    const hook = pattern_hook(host, arg, which) catch return Value.undef;
    if (hook) |h| {
        defer gc.drop(host.heap, h);
        const out = host.call_with_this(h, arg, &.{this}) catch return Value.undef;
        return out;
    }
    const src = this_string(host, this) orelse return Value.undef;
    const re_v = regexp.construct_for(host, arg) orelse return Value.undef;
    defer gc.drop(host.heap, re_v);
    return fallback(host, re_v.as(Object), src);
}

fn string_search(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return dispatch_pattern_method(ctx, this, args, .search, regexp.search_impl);
}

fn string_match(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return dispatch_pattern_method(ctx, this, args, .match, regexp.match_impl);
}

// String.prototype.matchAll: a regexp argument must be global (the spec
// TypeError), then its @@matchAll hook runs; a non-regexp argument becomes a
// fresh global RegExp iterated the same way.
fn string_match_all(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const pattern = arg_at(args, 0);
    if (regexp.is_regexp(host, pattern)) {
        if (!regexp.has_global_flag(host, pattern.as(Object))) {
            host.throw_error(.type_error, "matchAll must be called with a global RegExp");
            return Value.undef;
        }
    }
    if (delegate_to_hook(host, this, args, pattern, .match_all) catch
        return Value.undef) |out|
    {
        return out;
    }
    const src = this_string(host, this) orelse return Value.undef;
    const re_v = regexp.construct_with_flags(host, pattern, "g") orelse return Value.undef;
    defer gc.drop(host.heap, re_v);
    return regexp.match_all_impl(host, re_v.as(Object), src);
}

// Is `cp` a JS WhiteSpace or LineTerminator code point? The ASCII set (tab/LF/VT/FF/CR/space)
// plus every Space_Separator (Zs) code point - NBSP, OGHAM SPACE, the U+2000-block spaces, the
// narrow/medium-math spaces, the ideographic space - the two line/paragraph separators, and the
// BOM/ZWNBSP. Notably EXCLUDES near-spaces the spec does not strip (U+0085 NEL, U+200B ZWSP,
// U+180E). The single source of truth for trim/trimStart/trimEnd over the full Unicode set.
fn ws_code_point(cp: u21) bool {
    return switch (cp) {
        0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20 => true,
        0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF => true,
        0x2000...0x200A => true,
        else => false,
    };
}

// The code point at `bytes[i..]` decoded from UTF-8: its byte length and whether it is JS
// whitespace. Invalid/truncated UTF-8 is treated as a single non-whitespace byte so trim never
// stalls or reads past the slice (Talas strings are byte-oriented; a lone continuation byte is not
// whitespace anyway). `i` MUST be < bytes.len.
const CodePoint = struct { len: usize, ws: bool };
fn decode_cp(bytes: []const u8, i: usize) CodePoint {
    assert(i < bytes.len);
    const c = bytes[i];
    if (c < 0x80) return .{ .len = 1, .ws = ws_code_point(c) };
    const len = std.unicode.utf8ByteSequenceLength(c) catch return .{ .len = 1, .ws = false };
    if (i + len > bytes.len) return .{ .len = 1, .ws = false };
    const cp = std.unicode.utf8Decode(bytes[i..][0..len]) catch return .{ .len = 1, .ws = false };
    return .{ .len = len, .ws = ws_code_point(cp) };
}

// The [start, end) slice of `bytes` with leading (when `left`) and trailing (when `right`) JS
// whitespace code points removed - the shared core of trim/trimStart/trimEnd. The trailing trim is
// a forward scan (UTF-8 is not seekable backward without re-decoding) tracking the byte index just
// past the last non-whitespace code point.
fn js_trim(bytes: []const u8, left: bool, right: bool) []const u8 {
    var start: usize = 0;
    if (left) {
        while (start < bytes.len) {
            const cp = decode_cp(bytes, start);
            if (!cp.ws) break;
            start += cp.len;
        }
    }
    var end: usize = bytes.len;
    if (right) {
        var i: usize = start;
        end = start;
        while (i < bytes.len) {
            const cp = decode_cp(bytes, i);
            i += cp.len;
            if (!cp.ws) end = i;
        }
    }
    assert(start <= end and end <= bytes.len);
    return bytes[start..end];
}

fn string_trim(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const s = value.new_string(host.heap, js_trim(bytes, true, true)) catch return Value.undef;
    return Value.ref(s);
}

fn string_trim_start(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const s = value.new_string(host.heap, js_trim(bytes, true, false)) catch return Value.undef;
    return Value.ref(s);
}

fn string_trim_end(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const s = value.new_string(host.heap, js_trim(bytes, false, true)) catch return Value.undef;
    return Value.ref(s);
}

// String.prototype.repeat. A negative or infinite count is the spec's RangeError, staged on the
// host throw channel (the VM re-raises it). The product is bounded by the source cap so a huge
// finite count cannot exhaust memory: a finite count whose result would exceed that cap degrades
// to undefined (an engine limitation - the spec would build the long string, not throw here).
fn string_repeat(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const count_f = arg_integer(host, arg_at(args, 0)) orelse return Value.undef;
    if (count_f < 0 or std.math.isInf(count_f)) {
        host.throw_error(.range_error, "Invalid count value for String.prototype.repeat");
        return Value.undef;
    }
    // An empty receiver repeats to "" for any finite count, decided before the cast so a
    // huge count never reaches @intFromFloat (out-of-range there is illegal behavior).
    if (bytes.len == 0) {
        const empty = value.new_string(host.heap, "") catch return Value.undef;
        return Value.ref(empty);
    }
    // Bound the result against the engine's string length BEFORE the cast or any allocation:
    // past it is the RangeError a script can catch (an adversarial count cannot blow up).
    if (count_f * @as(f64, @floatFromInt(bytes.len)) > @as(f64, @floatFromInt(host.heap.string_bytes_max))) {
        _ = common.string_too_long(host, std.math.maxInt(usize));
        return Value.undef;
    }
    const count: usize = @intFromFloat(count_f);
    if (count == 0) {
        const empty = value.new_string(host.heap, "") catch return Value.undef;
        return Value.ref(empty);
    }
    const total = bytes.len * count;
    assert(total <= host.heap.string_bytes_max);
    const buf = host.heap.gpa.alloc(u8, total) catch return Value.undef;
    var i: usize = 0;
    while (i < count) : (i += 1) @memcpy(buf[i * bytes.len ..][0..bytes.len], bytes);
    const s = value.new_string_adopt(host.heap, buf) catch return Value.undef;
    return Value.ref(s);
}

fn string_concat(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const bytes = this_string(host, this) orelse return Value.undef;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa); // the text is built on gpa: a large one needs no scratch arena
    buf.appendSlice(host.heap.gpa, bytes) catch return Value.undef;
    for (args) |a| {
        const text = arg_string(host, a) orelse return Value.undef;
        buf.appendSlice(host.heap.gpa, text) catch return Value.undef;
    }
    return common.finish_text(host, &buf);
}

// The shared padStart/padEnd body: pad `bytes` with a cycled filler up to a target length,
// on the start or the end. A target at or below the length, or an empty filler, returns a
// copy unchanged.
fn string_pad(host: *Host, bytes: []const u8, args: []const Value, at_start: bool) Value {
    const target_f = arg_integer(host, arg_at(args, 0)) orelse return Value.undef;
    if (target_f <= @as(f64, @floatFromInt(bytes.len))) {
        const s = value.new_string(host.heap, bytes) catch return Value.undef;
        return Value.ref(s);
    }
    const fill_arg = arg_at(args, 1);
    const filler = if (fill_arg.is(.undef))
        " "
    else
        arg_string(host, fill_arg) orelse return Value.undef;
    if (filler.len == 0) {
        const s = value.new_string(host.heap, bytes) catch return Value.undef;
        return Value.ref(s);
    }
    // A target past the engine's string length is the RangeError, checked before the cast.
    if (target_f > @as(f64, @floatFromInt(host.heap.string_bytes_max))) {
        _ = common.string_too_long(host, std.math.maxInt(usize));
        return Value.undef;
    }
    const target: usize = @intFromFloat(target_f);
    assert(target > bytes.len);
    const pad_len = target - bytes.len;
    const buf = host.heap.gpa.alloc(u8, target) catch return Value.undef;
    const pad_off: usize = if (at_start) 0 else bytes.len;
    const body_off: usize = if (at_start) pad_len else 0;
    var i: usize = 0;
    while (i < pad_len) : (i += 1) buf[pad_off + i] = filler[i % filler.len];
    @memcpy(buf[body_off..][0..bytes.len], bytes);
    const s = value.new_string_adopt(host.heap, buf) catch return Value.undef;
    return Value.ref(s);
}

fn string_pad_start(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    return string_pad(host, bytes, args, true);
}

fn string_pad_end(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    return string_pad(host, bytes, args, false);
}

// String.prototype.toString / valueOf: a primitive string receiver returns itself; a String
// wrapper returns its boxed primitive. The result is borrowed by the VM, so own a copy on the
// way out. A non-String receiver is a TypeError in the spec (returned as undefined here).
fn string_value_of(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.string)) {
        gc.dup(this);
        return this;
    }
    if (this.is(.object)) {
        const v = this.as(Object).get_named(&host.heap.atoms, string_data_key);
        if (v.is(.string)) {
            gc.dup(v);
            return v;
        }
    }
    return Value.undef;
}

fn string_to_string(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return string_value_of(ctx, this, args);
}

fn utf8_char_len(first: u8) usize {
    if (first < 0x80) return 1;
    if (first & 0xe0 == 0xc0) return 2;
    if (first & 0xf0 == 0xe0) return 3;
    if (first & 0xf8 == 0xf0) return 4;
    return 1;
}

fn string_iter_result(heap: *gc.Heap, v: Value, done: bool) Value {
    const o = value.new_object(heap) catch {
        gc.drop(heap, v);
        return Value.undef;
    };
    o.set_named(heap, "value", v) catch {
        gc.drop(heap, v);
        gc.drop(heap, Value.ref(o));
        return Value.undef;
    };
    o.set_named(heap, "done", Value.from_bool(done)) catch {
        gc.drop(heap, Value.ref(o));
        return Value.undef;
    };
    return Value.ref(o);
}

fn string_iterator_identity(ctx: *anyopaque, this: Value, _: []const Value) Value {
    _ = ctx;
    gc.dup(this);
    return this;
}

fn string_iter_next(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) return string_iter_result(host.heap, Value.undef, true);
    const obj = this.as(Object);
    const data = obj.get_named(&host.heap.atoms, string_iter_data_key);
    if (!data.is(.string)) return string_iter_result(host.heap, Value.undef, true);
    const bytes = data.as(value.String).bytes;
    const pos_f = value.to_number(obj.get_named(&host.heap.atoms, string_iter_index_key));
    if (!(pos_f >= 0) or pos_f >= @as(f64, @floatFromInt(bytes.len))) {
        obj.set_named(host.heap, string_iter_data_key, Value.undef) catch {};
        return string_iter_result(host.heap, Value.undef, true);
    }
    const pos: usize = @intFromFloat(pos_f);
    assert(pos < bytes.len);
    const width = utf8_char_len(bytes[pos]);
    const next = if (pos + width <= bytes.len) pos + width else pos + 1;
    assert(next > pos);
    assert(next <= bytes.len);
    obj.set_named(host.heap, string_iter_index_key, Value.num(@floatFromInt(next))) catch {};
    const out = value.new_string(host.heap, bytes[pos..next]) catch
        return string_iter_result(host.heap, Value.undef, true);
    return string_iter_result(host.heap, Value.ref(out), false);
}

fn string_iterator(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const it = value.new_object(host.heap) catch return Value.undef;
    const data = value.new_string(host.heap, bytes) catch {
        gc.drop(host.heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(host.heap, string_iter_data_key, Value.ref(data)) catch {
        gc.drop(host.heap, Value.ref(data));
        gc.drop(host.heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(host.heap, string_iter_index_key, Value.num(0)) catch {
        gc.drop(host.heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(host.heap, "next", Value.from_native(&string_iter_next)) catch {
        gc.drop(host.heap, Value.ref(it));
        return Value.undef;
    };
    const identity = Value.from_native(&string_iterator_identity);
    value.set_well_known(host.heap, it, .iterator, identity) catch {
        gc.drop(host.heap, Value.ref(it));
        return Value.undef;
    };
    return Value.ref(it);
}

// String.prototype.localeCompare: this engine carries no locale data, so it orders by raw byte
// value (a total order that is symmetric and transitive). Returns -1 / 0 / +1 - the sign is the
// only part the generic tests assert; ToString coerces the comparand.
fn string_locale_compare(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const a = this_string(host, this) orelse return Value.num(0);
    const b = arg_string(host, arg_at(args, 0)) orelse return Value.num(0);
    const out: f64 = switch (std.mem.order(u8, a, b)) {
        .lt => -1,
        .eq => 0,
        .gt => 1,
    };
    assert(out >= -1 and out <= 1);
    return Value.num(out);
}

// ToUint16: the code-unit coercion String.fromCharCode applies to each argument. A non-finite
// number is 0; otherwise truncate toward zero and reduce modulo 2^16 into [0, 65535].
fn to_uint16(n: f64) u16 {
    if (!std.math.isFinite(n)) return 0;
    const m = @mod(@trunc(n), 65536.0);
    assert(m >= 0);
    assert(m < 65536.0);
    return @intFromFloat(m);
}

// String.fromCharCode(...units): build a string from UTF-16 code units. The byte model stores
// only units < 256 as a single byte; a larger unit keeps its low byte (the high half is
// unrepresentable), so the ASCII/Latin-1 range round-trips through charCodeAt exactly.
fn string_from_char_code(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const buf = host.arena.alloc(u8, args.len) catch return Value.undef;
    // ToNumber each unit re-entrant (a symbol throws; an object coerces via valueOf/toString),
    // then ToUint16; the byte model keeps the low byte (units >= 256 lose their high half).
    for (args, 0..) |a, i| {
        buf[i] = @truncate(to_uint16(arg_number(host, a) orelse return Value.undef));
    }
    assert(buf.len == args.len);
    const s = value.new_string(host.heap, buf) catch return Value.undef;
    return Value.ref(s);
}

// String.fromCodePoint(...points): build a string from Unicode code points, UTF-8 encoded. Each
// point is ToNumber'd re-entrant (a symbol throws TypeError; an object coerces via valueOf/
// toString); a non-integral, negative, or > U+10FFFF point is the spec's RangeError (steps 2b/2c).
// A code point that cannot be UTF-8 encoded (a lone surrogate) yields undefined - the byte model
// cannot represent it (an engine limitation, not a spec throw). The buffer lives in gpa so the
// interleaved re-entrant arena allocations cannot bloat or dangle it.
fn string_from_code_point(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa);
    for (args) |a| {
        const n = arg_number(host, a) orelse return Value.undef; // a symbol / thrown coercion
        if (!std.math.isFinite(n) or @trunc(n) != n or n < 0 or n > 0x10FFFF) {
            host.throw_error(.range_error, "Invalid code point");
            return Value.undef;
        }
        const cp: u21 = @intFromFloat(n);
        var tmp: [4]u8 = undefined;
        const len = std.unicode.utf8Encode(cp, &tmp) catch return Value.undef;
        assert(len >= 1 and len <= 4);
        buf.appendSlice(host.heap.gpa, tmp[0..len]) catch return Value.undef;
    }
    const s = value.new_string(host.heap, buf.items) catch return Value.undef;
    return Value.ref(s);
}

// String.prototype.isWellFormed: a well-formed string has no lone UTF-16 surrogate. The engine
// stores strings as byte sequences with no surrogate code units, so every string is well-formed.
fn string_is_well_formed(_: *anyopaque, this: Value, _: []const Value) Value {
    return Value.from_bool(this.is(.string));
}

// String.prototype.toWellFormed: replace each lone surrogate with U+FFFD. There are none in the
// byte model, so this returns a copy of the receiver unchanged.
fn string_to_well_formed(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const s = value.new_string(host.heap, bytes) catch return Value.undef;
    return Value.ref(s);
}

// String.prototype.normalize: the engine is ASCII/byte-oriented and ASCII is already in
// canonical form under every NFC/NFD/NFKC/NFKD normalization, so this returns a copy of the
// receiver unchanged. A form argument other than undefined / "NFC" / "NFD" / "NFKC" / "NFKD" is
// the spec's RangeError, staged on the host throw channel (the VM re-raises it).
fn string_normalize(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const bytes = this_string(host, this) orelse return Value.undef;
    const form_arg = arg_at(args, 0);
    if (!form_arg.is(.undef)) {
        const form = arg_string(host, form_arg) orelse return Value.undef; // ToString re-entrant
        const valid = std.mem.eql(u8, form, "NFC") or std.mem.eql(u8, form, "NFD") or
            std.mem.eql(u8, form, "NFKC") or std.mem.eql(u8, form, "NFKD");
        if (!valid) {
            host.throw_error(
                .range_error,
                "The normalization form should be one of NFC, NFD, NFKC, NFKD.",
            );
            return Value.undef;
        }
    }
    const s = value.new_string(host.heap, bytes) catch return Value.undef;
    return Value.ref(s);
}

// Expand a string replacement template into `buf` for the match `src[start..end]`. Any $x
// other than $$ / $& / $` / $' stays literal: there are no capture groups without a regex.
fn append_replacement(
    buf: *std.ArrayList(u8),
    arena: std.mem.Allocator,
    src: []const u8,
    start: usize,
    end: usize,
    repl: []const u8,
) std.mem.Allocator.Error!void {
    assert(start <= end);
    assert(end <= src.len);
    var i: usize = 0;
    while (i < repl.len) {
        if (repl[i] == '$' and i + 1 < repl.len) {
            switch (repl[i + 1]) {
                '$' => try buf.append(arena, '$'),
                '&' => try buf.appendSlice(arena, src[start..end]),
                '`' => try buf.appendSlice(arena, src[0..start]),
                '\'' => try buf.appendSlice(arena, src[end..]),
                else => {
                    try buf.append(arena, '$');
                    i += 1;
                    continue;
                },
            }
            i += 2;
        } else {
            try buf.append(arena, repl[i]);
            i += 1;
        }
    }
}

// Dispatch to the pattern argument's @@replace/@@split hook when it has one
// (a RegExp, or a user object): the hook is called as (pattern, string, extra)
// per spec. Null when the argument carries no hook (the literal path follows);
// error when the probe or the hook call itself failed (already staged).
fn delegate_to_hook(
    host: *Host,
    this: Value,
    args: []const Value,
    arg: Value,
    which: value.WellKnown,
) error{Thrown}!?Value {
    assert(args.len <= limits.call_args_max);
    const hook = try pattern_hook(host, arg, which);
    const h = hook orelse return null;
    defer gc.drop(host.heap, h);
    const call_args = [_]Value{ this, arg_at(args, 1) };
    const out = host.call_with_this(h, arg, &call_args) catch
        return error.Thrown;
    return out;
}

// A string pattern's replacement: a function called for each match, or a pattern whose $ forms
// expand ($&, $`, $', $$).
const Replacement = union(enum) {
    call: Value,
    text: []const u8,

    // Null with the throw staged when a non-function replacement can't be made a string.
    fn of(host: *Host, v: Value) ?Replacement {
        if (value.is_callable(v, &host.heap.atoms)) return .{ .call = v };
        return .{ .text = arg_string(host, v) orelse return null };
    }

    // Append the replacement for src[start..end]. A function gets (matched, position, string) and
    // its answer is made a string; false when it, or that, threw (staged) or on OOM.
    fn append(r: Replacement, host: *Host, buf: *std.ArrayList(u8), src: []const u8, start: usize, end: usize) bool {
        assert(start <= end and end <= src.len);
        const f = switch (r) {
            .text => |t| {
                append_replacement(buf, host.heap.gpa, src, start, end, t) catch return false;
                return true;
            },
            .call => |f| f,
        };
        const matched = value.new_string(host.heap, src[start..end]) catch return false;
        defer gc.drop(host.heap, Value.ref(matched));
        const whole = value.new_string(host.heap, src) catch return false;
        defer gc.drop(host.heap, Value.ref(whole));
        const call_args = [_]Value{ Value.ref(matched), Value.num(@floatFromInt(start)), Value.ref(whole) };
        const out = host.call_with_this(f, Value.undef, &call_args) catch return false;
        defer gc.drop(host.heap, out);
        const text = abstract_ops.to_string(host, out) catch return false;
        defer gc.drop(host.heap, text);
        buf.appendSlice(host.heap.gpa, text.as(value.String).bytes) catch return false;
        return true;
    }
};

// String.prototype.replace: a pattern with an @@replace hook (a RegExp)
// delegates to it; a string pattern replaces the FIRST literal occurrence with
// $-pattern expansion, or with what a replacement function answers.
fn string_replace(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const pattern = arg_at(args, 0);
    if (delegate_to_hook(host, this, args, pattern, .replace) catch
        return Value.undef) |out|
    {
        return out;
    }
    const src = this_string(host, this) orelse return Value.undef;
    const search = arg_string(host, arg_at(args, 0)) orelse return Value.undef;
    const repl = Replacement.of(host, arg_at(args, 1)) orelse return Value.undef;
    const pos = std.mem.indexOf(u8, src, search) orelse {
        const s = value.new_string(host.heap, src) catch return Value.undef;
        return Value.ref(s);
    };
    assert(pos + search.len <= src.len);
    // The text is built on gpa (a large receiver must not need the run's scratch arena) and
    // bounded by the engine's string length as it grows.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa);
    buf.appendSlice(host.heap.gpa, src[0..pos]) catch return Value.undef;
    if (!repl.append(host, &buf, src, pos, pos + search.len)) return Value.undef;
    if (common.string_too_long(host, buf.items.len + (src.len - pos - search.len))) return Value.undef;
    buf.appendSlice(host.heap.gpa, src[pos + search.len ..]) catch return Value.undef;
    return common.finish_text(host, &buf);
}

// String.prototype.replaceAll: a global-RegExp pattern delegates to @@replace (a
// non-global one is the spec TypeError); a string pattern replaces EVERY
// non-overlapping occurrence. An empty search inserts the replacement between
// every character and at both ends, matching the spec's empty-pattern splitter.
// The advance-by-match loop is bounded by the source length.
fn string_replace_all(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const pattern = arg_at(args, 0);
    if (regexp.is_regexp(host, pattern)) {
        if (!regexp.has_global_flag(host, pattern.as(Object))) {
            host.throw_error(.type_error, "replaceAll must be called with a global RegExp");
            return Value.undef;
        }
    }
    if (delegate_to_hook(host, this, args, pattern, .replace) catch
        return Value.undef) |out|
    {
        return out;
    }
    const src = this_string(host, this) orelse return Value.undef;
    const search = arg_string(host, arg_at(args, 0)) orelse return Value.undef;
    const repl = Replacement.of(host, arg_at(args, 1)) orelse return Value.undef;
    // Built on gpa and bounded as it grows: a replacement repeated per match stops at the
    // engine's string length with the RangeError, within one replacement of it.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa);
    if (search.len == 0) {
        var k: usize = 0;
        while (k <= src.len) : (k += 1) {
            if (!repl.append(host, &buf, src, k, k)) return Value.undef;
            if (common.string_too_long(host, buf.items.len)) return Value.undef;
            if (k < src.len) buf.append(host.heap.gpa, src[k]) catch return Value.undef;
        }
    } else {
        var i: usize = 0;
        while (i <= src.len) {
            const rel = std.mem.indexOfPos(u8, src, i, search);
            const p = rel orelse {
                buf.appendSlice(host.heap.gpa, src[i..]) catch return Value.undef;
                break;
            };
            assert(i <= p);
            assert(p + search.len <= src.len);
            buf.appendSlice(host.heap.gpa, src[i..p]) catch return Value.undef;
            if (!repl.append(host, &buf, src, p, p + search.len)) return Value.undef;
            if (common.string_too_long(host, buf.items.len)) return Value.undef;
            i = p + search.len;
        }
    }
    return common.finish_text(host, &buf);
}

// Materialize a list of byte slices as a fresh heap array of strings (each a new owned String).
// On any OOM the partially built array is unwound and undefined returned.
fn strings_to_array(host: *Host, parts: []const []const u8) Value {
    assert(parts.len <= limits.array_len_max);
    if (parts.len == 0) {
        const arr = value.new_array(host.heap, &.{}) catch return Value.undef;
        return Value.ref(arr);
    }
    const items = host.heap.gpa.alloc(Value, parts.len) catch return Value.undef;
    var built: u32 = 0;
    for (parts, 0..) |part, i| {
        const s = value.new_string(host.heap, part) catch {
            var j: u32 = 0;
            while (j < built) : (j += 1) gc.drop(host.heap, items[j]);
            host.heap.gpa.free(items);
            return Value.undef;
        };
        items[i] = Value.ref(s);
        built += 1;
    }
    assert(built == items.len);
    const arr = value.new_array(host.heap, items) catch {
        var j: u32 = 0;
        while (j < built) : (j += 1) gc.drop(host.heap, items[j]);
        host.heap.gpa.free(items);
        return Value.undef;
    };
    return Value.ref(arr);
}

// String.prototype.split: a separator with an @@split hook (a RegExp) delegates
// to it. Otherwise: an undefined separator yields a single-element array of the
// whole string; an empty separator splits into characters; otherwise on each
// occurrence. The result is capped at the array length limit and the optional
// `limit` argument. The part-collecting loops are bounded by the source length
// (each advances past its match).
fn string_split(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const separator = arg_at(args, 0);
    if (delegate_to_hook(host, this, args, separator, .split) catch
        return Value.undef) |out|
    {
        return out;
    }
    const src = this_string(host, this) orelse return Value.undef;
    const limit_arg = arg_at(args, 1);
    const limit: usize = if (limit_arg.is(.undef)) limits.array_len_max else blk: {
        const l = arg_integer(host, limit_arg) orelse return Value.undef;
        if (l <= 0) break :blk 0;
        if (l >= @as(f64, @floatFromInt(limits.array_len_max))) break :blk limits.array_len_max;
        break :blk @intFromFloat(l);
    };
    assert(limit <= limits.array_len_max);
    var parts: std.ArrayList([]const u8) = .empty;
    const sep_arg = arg_at(args, 0);
    if (sep_arg.is(.undef)) {
        if (limit > 0) parts.append(host.arena, src) catch return Value.undef;
    } else {
        const sep = arg_string(host, sep_arg) orelse return Value.undef;
        if (sep.len == 0) {
            var k: usize = 0;
            while (k < src.len and parts.items.len < limit) : (k += 1) {
                parts.append(host.arena, src[k .. k + 1]) catch return Value.undef;
            }
        } else {
            var i: usize = 0;
            while (parts.items.len < limit) {
                const rel = std.mem.indexOfPos(u8, src, i, sep);
                const p = rel orelse {
                    parts.append(host.arena, src[i..]) catch return Value.undef;
                    break;
                };
                assert(i <= p);
                assert(p + sep.len <= src.len);
                parts.append(host.arena, src[i..p]) catch return Value.undef;
                i = p + sep.len;
            }
        }
    }
    return strings_to_array(host, parts.items);
}

// ToLength of a raw `length`: a NaN or non-positive value is 0; otherwise floor, then bound to
// the array length cap so an adversarial length cannot drive an unbounded segment loop.
fn raw_length(n: f64) usize {
    if (std.math.isNan(n) or n <= 0) return 0;
    const capf: f64 = @floatFromInt(limits.array_len_max);
    const out: usize = if (n >= capf) limits.array_len_max else @intFromFloat(@floor(n));
    assert(out <= limits.array_len_max);
    return out;
}

// The i-th raw segment, whether `raw` is an array (a direct element) or an ordinary object
// (an indexed own property read; a missing index reads undefined, ToString'd to "undefined").
fn raw_segment(atoms: *const @import("../atom.zig").AtomTable, raw: Value, i: usize) Value {
    assert(raw.is(.array) or raw.is(.object));
    if (raw.is(.array)) {
        const items = raw.as(Array).items;
        return if (i < items.len) items[i] else Value.undef;
    }
    var kb: [20]u8 = undefined;
    const ks = std.fmt.bufPrint(&kb, "{d}", .{i}) catch return Value.undef;
    return raw.as(Object).get_named(atoms, ks);
}

// String.raw(template, ...substitutions): the tag-function form of a template literal. Reads
// template.raw, then concatenates each raw segment (ToString'd) interleaved with the
// substitutions (ToString'd, "" past the last). A non-object template or a non-object
// template.raw is a TypeError in the spec (a native cannot throw), so it yields "".
fn string_raw(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const atoms = &host.heap.atoms;
    const tmpl = arg_at(args, 0);
    const raw = if (tmpl.is(.object)) tmpl.as(Object).get_named(atoms, "raw") else Value.undef;
    const count: usize = if (raw.is(.array))
        @min(raw.as(Array).items.len, limits.array_len_max)
    else if (raw.is(.object))
        raw_length(value.to_number(raw.as(Object).get_named(atoms, "length")))
    else
        0;
    assert(count <= limits.array_len_max);
    const num_subs = if (args.len > 0) args.len - 1 else 0;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa); // the text is built on gpa: a large one needs no scratch arena
    var i: usize = 0;
    while (i < count) : (i += 1) {
        const seg = value.to_string(
            host.arena,
            raw_segment(atoms, raw, i),
        ) catch return Value.undef;
        buf.appendSlice(host.heap.gpa, seg) catch return Value.undef;
        if (i + 1 == count) break;
        if (i < num_subs) {
            const sub = arg_string(host, args[i + 1]) orelse return Value.undef;
            buf.appendSlice(host.heap.gpa, sub) catch return Value.undef;
        }
    }
    return common.finish_text(host, &buf);
}

// new String(x): a String wrapper object whose prototype is the intrinsic String.prototype and
// whose reserved data slot owns the boxed primitive ToString(x) (or "" with no argument).
// this_string unboxes it, so a String.prototype method called on the wrapper sees the primitive.
fn string_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const heap = host.heap;
    // The boxed [[StringData]]: ToString(arg) via the shared sec.7.1.17 op so an object argument
    // re-enters its user toString/valueOf and a throwing one PROPAGATES its exact thrown value onto
    // the native channel (the old ad-hoc value.to_string rendered "[object Object]" and swallowed
    // the throw). No argument boxes "". String(symbol) -> "Symbol(desc)" stays the valid explicit
    // coercion here (to_string renders it, no throw). Returns an OWNED heap String the slot takes.
    const data = if (args.len == 0)
        value.new_string(heap, "") catch return Value.undef // rc1; the slot owns it
    else
        (abstract_ops.to_string(host, args[0]) catch |e| {
            coercion_failed(host, e);
            return Value.undef;
        }).as(value.String);
    const text = data.bytes;
    const obj = value.new_object(heap) catch {
        gc.drop(heap, Value.ref(data));
        return Value.undef;
    };
    if (heap.kind_proto[@intFromEnum(value.Kind.string)]) |p| {
        value.set_proto(heap, obj, p) catch {
            gc.drop(heap, Value.ref(data));
            gc.drop(heap, Value.ref(obj));
            return Value.undef;
        };
    }
    obj.set_named(heap, string_data_key, Value.ref(data)) catch {
        gc.drop(heap, Value.ref(data)); // set did not consume the ref on its error path
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    // The own `length` of a String wrapper is the boxed string's byte length with all attributes
    // false. Integer-indexed character slots are omitted because computed reads resolve them from
    // the boxed string data directly, so storing duplicate slots would be dead weight.
    const len_key = heap.atoms.intern(heap.gpa, "length") catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    value.define(heap, obj, len_key, Value.num(@floatFromInt(text.len)), 0) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    return Value.ref(obj);
}

// Annex B B.2.3 CreateHTML: wrap the receiver string in an HTML element, optionally carrying a
// single attribute whose value is ToString'd with each '"' escaped to &quot;. The receiver is
// RequireObjectCoercible + ToString via this_string (a null/undefined receiver is a TypeError in
// the spec, which a native cannot raise, so it renders "null"/"undefined"); an empty `attribute`
// omits the attribute clause. The whole document is assembled in arena scratch, then copied to a
// fresh owned heap string.
fn string_create_html(
    host: *Host,
    this: Value,
    tag: []const u8,
    attribute: []const u8,
    value_arg: Value,
) Value {
    const s = this_string(host, this) orelse return Value.undef;
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa); // the text is built on gpa: a large one needs no scratch arena
    buf.append(host.heap.gpa, '<') catch return Value.undef;
    buf.appendSlice(host.heap.gpa, tag) catch return Value.undef;
    if (attribute.len != 0) {
        // ToString(value) via the shared sec.7.1.17 op (an object re-enters its user toString/
        // valueOf, a throwing one propagates); a symbol still renders "Symbol(desc)" here, as the
        // ad-hoc value.to_string did. coerce_to_bytes copies the result into arena scratch.
        const v = coerce_to_bytes(host, value_arg) orelse return Value.undef;
        buf.append(host.heap.gpa, ' ') catch return Value.undef;
        buf.appendSlice(host.heap.gpa, attribute) catch return Value.undef;
        buf.appendSlice(host.heap.gpa, "=\"") catch return Value.undef;
        // Escape the attribute value's double quotes so the rendered attribute stays well-formed.
        for (v) |c| {
            if (c == '"')
                buf.appendSlice(host.heap.gpa, "&quot;") catch return Value.undef
            else
                buf.append(host.heap.gpa, c) catch return Value.undef;
        }
        buf.append(host.heap.gpa, '"') catch return Value.undef;
    }
    buf.append(host.heap.gpa, '>') catch return Value.undef;
    buf.appendSlice(host.heap.gpa, s) catch return Value.undef;
    buf.appendSlice(host.heap.gpa, "</") catch return Value.undef;
    buf.appendSlice(host.heap.gpa, tag) catch return Value.undef;
    buf.append(host.heap.gpa, '>') catch return Value.undef;
    return common.finish_text(host, &buf);
}

fn string_anchor(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "a", "name", arg_at(args, 0));
}

fn string_link(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "a", "href", arg_at(args, 0));
}

fn string_fontcolor(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "font", "color", arg_at(args, 0));
}

fn string_fontsize(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "font", "size", arg_at(args, 0));
}

fn string_big(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "big", "", Value.undef);
}

fn string_blink(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "blink", "", Value.undef);
}

fn string_bold(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "b", "", Value.undef);
}

fn string_fixed(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "tt", "", Value.undef);
}

fn string_italics(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "i", "", Value.undef);
}

fn string_small(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "small", "", Value.undef);
}

fn string_strike(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "strike", "", Value.undef);
}

fn string_sub_html(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "sub", "", Value.undef);
}

fn string_sup(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return string_create_html(host, this, "sup", "", Value.undef);
}

fn register_string_proto_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&string_to_upper, "toUpperCase", 0);
    try heap.register_native_meta(&string_to_locale_upper, "toLocaleUpperCase", 0);
    try heap.register_native_meta(&string_to_lower, "toLowerCase", 0);
    try heap.register_native_meta(&string_to_locale_lower, "toLocaleLowerCase", 0);
    try heap.register_native_meta(&string_char_at, "charAt", 1);
    try heap.register_native_meta(&string_at, "at", 1);
    try heap.register_native_meta(&string_char_code_at, "charCodeAt", 1);
    try heap.register_native_meta(&string_code_point_at, "codePointAt", 1);
    try heap.register_native_meta(&string_slice, "slice", 2);
    try heap.register_native_meta(&string_substring, "substring", 2);
    try heap.register_native_meta(&string_substr, "substr", 2);
    try heap.register_native_meta(&string_index_of, "indexOf", 1);
    try heap.register_native_meta(&string_last_index_of, "lastIndexOf", 1);
    try heap.register_native_meta(&string_includes, "includes", 1);
    try heap.register_native_meta(&string_starts_with, "startsWith", 1);
    try heap.register_native_meta(&string_ends_with, "endsWith", 1);
    try heap.register_native_meta(&string_trim, "trim", 0);
    try heap.register_native_meta(&string_trim_start, "trimStart", 0);
    try heap.register_native_meta(&string_trim_end, "trimEnd", 0);
    try heap.register_native_meta(&string_repeat, "repeat", 1);
    try heap.register_native_meta(&string_concat, "concat", 1);
    try heap.register_native_meta(&string_pad_start, "padStart", 1);
    try heap.register_native_meta(&string_pad_end, "padEnd", 1);
    try heap.register_native_meta(&string_normalize, "normalize", 0);
    try heap.register_native_meta(&string_replace, "replace", 2);
    try heap.register_native_meta(&string_replace_all, "replaceAll", 2);
    try heap.register_native_meta(&string_split, "split", 2);
    try register_string_proto_meta_tail(heap);
}

fn register_string_proto_meta_tail(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&string_search, "search", 1);
    try heap.register_native_meta(&string_match, "match", 1);
    try heap.register_native_meta(&string_match_all, "matchAll", 1);
    try heap.register_native_meta(&string_is_well_formed, "isWellFormed", 0);
    try heap.register_native_meta(&string_to_well_formed, "toWellFormed", 0);
    try heap.register_native_meta(&string_locale_compare, "localeCompare", 1);
    try heap.register_native_meta(&string_to_string, "toString", 0);
    try heap.register_native_meta(&string_value_of, "valueOf", 0);
    try heap.register_native_meta(&string_iterator, "[Symbol.iterator]", 0);
    try heap.register_native_meta(&string_iter_next, "next", 0);
    try heap.register_native_meta(&string_iterator_identity, "[Symbol.iterator]", 0);
    try heap.register_native_meta(&string_anchor, "anchor", 1);
    try heap.register_native_meta(&string_link, "link", 1);
    try heap.register_native_meta(&string_fontcolor, "fontcolor", 1);
    try heap.register_native_meta(&string_fontsize, "fontsize", 1);
    try heap.register_native_meta(&string_big, "big", 0);
    try heap.register_native_meta(&string_blink, "blink", 0);
    try heap.register_native_meta(&string_bold, "bold", 0);
    try heap.register_native_meta(&string_fixed, "fixed", 0);
    try heap.register_native_meta(&string_italics, "italics", 0);
    try heap.register_native_meta(&string_small, "small", 0);
    try heap.register_native_meta(&string_strike, "strike", 0);
    try heap.register_native_meta(&string_sub_html, "sub", 0);
    try heap.register_native_meta(&string_sup, "sup", 0);
}

pub fn build_string_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "toUpperCase", Value.from_native(&string_to_upper));
    try p.set_named(heap, "toLowerCase", Value.from_native(&string_to_lower));
    try p.set_named(heap, "charAt", Value.from_native(&string_char_at));
    try p.set_named(heap, "at", Value.from_native(&string_at));
    try p.set_named(heap, "charCodeAt", Value.from_native(&string_char_code_at));
    try p.set_named(heap, "codePointAt", Value.from_native(&string_code_point_at));
    try p.set_named(heap, "slice", Value.from_native(&string_slice));
    try p.set_named(heap, "substring", Value.from_native(&string_substring));
    try p.set_named(heap, "substr", Value.from_native(&string_substr));
    try p.set_named(heap, "indexOf", Value.from_native(&string_index_of));
    try p.set_named(heap, "lastIndexOf", Value.from_native(&string_last_index_of));
    try p.set_named(heap, "includes", Value.from_native(&string_includes));
    try p.set_named(heap, "startsWith", Value.from_native(&string_starts_with));
    try p.set_named(heap, "endsWith", Value.from_native(&string_ends_with));
    try p.set_named(heap, "trim", Value.from_native(&string_trim));
    try p.set_named(heap, "trimStart", Value.from_native(&string_trim_start));
    try p.set_named(heap, "trimEnd", Value.from_native(&string_trim_end));
    // trimLeft/trimRight (Annex B) ARE the trimStart/trimEnd function objects: a native value is
    // identified by its function pointer (value.same_value), so registering the same native here
    // makes `String.prototype.trimLeft === String.prototype.trimStart` hold, as the spec requires.
    try p.set_named(heap, "trimLeft", Value.from_native(&string_trim_start));
    try p.set_named(heap, "trimRight", Value.from_native(&string_trim_end));
    try p.set_named(heap, "repeat", Value.from_native(&string_repeat));
    try p.set_named(heap, "concat", Value.from_native(&string_concat));
    try p.set_named(heap, "padStart", Value.from_native(&string_pad_start));
    try p.set_named(heap, "padEnd", Value.from_native(&string_pad_end));
    try p.set_named(heap, "normalize", Value.from_native(&string_normalize));
    try p.set_named(heap, "replace", Value.from_native(&string_replace));
    try p.set_named(heap, "replaceAll", Value.from_native(&string_replace_all));
    try p.set_named(heap, "split", Value.from_native(&string_split));
    try p.set_named(heap, "search", Value.from_native(&string_search));
    try p.set_named(heap, "match", Value.from_native(&string_match));
    try p.set_named(heap, "matchAll", Value.from_native(&string_match_all));
    // toLocale{Upper,Lower}Case have no locale data here, so they delegate to the ASCII casers.
    try p.set_named(heap, "toLocaleUpperCase", Value.from_native(&string_to_locale_upper));
    try p.set_named(heap, "toLocaleLowerCase", Value.from_native(&string_to_locale_lower));
    try p.set_named(heap, "isWellFormed", Value.from_native(&string_is_well_formed));
    try p.set_named(heap, "toWellFormed", Value.from_native(&string_to_well_formed));
    try p.set_named(heap, "localeCompare", Value.from_native(&string_locale_compare));
    try p.set_named(heap, "toString", Value.from_native(&string_to_string));
    try p.set_named(heap, "valueOf", Value.from_native(&string_value_of));
    try value.set_well_known(heap, p, .iterator, Value.from_native(&string_iterator));
    // Annex B B.2.3 HTML wrapper methods: each returns a string of HTML wrapping the receiver.
    try p.set_named(heap, "anchor", Value.from_native(&string_anchor));
    try p.set_named(heap, "link", Value.from_native(&string_link));
    try p.set_named(heap, "fontcolor", Value.from_native(&string_fontcolor));
    try p.set_named(heap, "fontsize", Value.from_native(&string_fontsize));
    try p.set_named(heap, "big", Value.from_native(&string_big));
    try p.set_named(heap, "blink", Value.from_native(&string_blink));
    try p.set_named(heap, "bold", Value.from_native(&string_bold));
    try p.set_named(heap, "fixed", Value.from_native(&string_fixed));
    try p.set_named(heap, "italics", Value.from_native(&string_italics));
    try p.set_named(heap, "small", Value.from_native(&string_small));
    try p.set_named(heap, "strike", Value.from_native(&string_strike));
    try p.set_named(heap, "sub", Value.from_native(&string_sub_html));
    try p.set_named(heap, "sup", Value.from_native(&string_sup));
    // String.prototype is itself a String exotic with [[StringData]] "", so a bare
    // String.prototype.toString() / charAt(0) resolves through this_string to "".
    const empty = try value.new_string(heap, "");
    p.set_named(heap, string_data_key, Value.ref(empty)) catch |err| {
        gc.drop(heap, Value.ref(empty));
        return err;
    };
    assert(p.shape.prop_count == 52);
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

fn define_string_ctor_data(heap: *gc.Heap, obj: *Object) gc.Error!void {
    try define_ctor_data(heap, obj, "length", Value.num(1));
    const name = try value.new_string(heap, "String");
    define_ctor_data(heap, obj, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
}

// Builds the `String` constructor object: a callable object (the reserved call handler makes
// `String(x)` a ToString coercion), carrying the static factories and a `prototype` link to the
// intrinsic string prototype (which it dups - heap.kind_proto owns the other ref). String is
// not constructable here (a `new String(x)` wrapper needs an internal-slot box this subset does
// not model), so no construct handler is installed.
pub fn build_string(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&js_string));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&string_construct));
    try o.set_named(heap, "fromCharCode", Value.from_native(&string_from_char_code));
    try o.set_named(heap, "fromCodePoint", Value.from_native(&string_from_code_point));
    try o.set_named(heap, "raw", Value.from_native(&string_raw));
    try define_string_ctor_data(heap, o);
    gc.dup(Value.ref(proto)); // the `prototype` slot owns its own ref
    o.set_named(heap, "prototype", Value.ref(proto)) catch |err| {
        gc.drop(heap, Value.ref(proto));
        return err;
    };
    // The prototype.constructor back-link (a String.prototype <-> String reference cycle the
    // collector reclaims). The slot owns its own ref on the constructor object.
    gc.dup(Value.ref(o));
    proto.set_named(heap, "constructor", Value.ref(o)) catch |err| {
        gc.drop(heap, Value.ref(o));
        return err;
    };
    assert(o.shape.prop_count == 8);
    return o;
}

fn register_string_static_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&string_from_char_code, "fromCharCode", 1);
    try heap.register_native_meta(&string_from_code_point, "fromCodePoint", 1);
    try heap.register_native_meta(&string_raw, "raw", 1);
}

/// The `String` global called as a plain function (this is undefined): String(x) coerces x
/// to a primitive string. With no argument it is the empty string. The arguments are
/// BORROWED (the VM drops them), so the already-a-string fast path DUPs rather than reallocs;
/// an object re-enters its user toString/valueOf via ToPrimitive(string) (so
/// `String({toString(){return "x"}})` is "x"); a symbol renders "Symbol(desc)" (the explicit
/// coercion the spec permits, unlike implicit ToString); every other value coerces through
/// value.to_string into a fresh owned heap string.
pub fn js_string(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len == 0) {
        const s = value.new_string(host.heap, "") catch return Value.undef;
        return Value.ref(s);
    }
    // ToString via the shared sec.7.1.17 abstract operation: an object coerces through
    // ToPrimitive(string) running a user toString/valueOf, whose thrown value now propagates
    // (instead of becoming undefined). A symbol still renders as "Symbol(desc)" here, the String
    // function's deliberate allowance, since the shared ToString uses value.to_string.
    return abstract_ops.to_string(host, args[0]) catch return Value.undef;
}

/// Installs the intrinsic `String.prototype` into heap.kind_proto (which owns the ref). A
/// host that omits this registrar leaves the slot null, so string methods are DCE'd.
pub fn register_string_proto(heap: *gc.Heap) !void {
    try register_string_proto_meta(heap);
    host_iface.set_kind_proto(heap, .string, try build_string_proto(heap));
}

/// Registers the `String` global - a callable constructor object: `String(x)` coerces through
/// the reserved call handler, `String.prototype` exposes the intrinsic prototype, and the
/// static factories (fromCharCode/fromCodePoint) hang off it. The intrinsic prototype must
/// already be wired (register_string_proto, ordered before this in the std bundle); without it
/// the global is a bare callable carrying no `prototype` slot.
pub fn register_string(globals: *Globals, heap: *gc.Heap) !void {
    const proto = heap.kind_proto[@intFromEnum(value.Kind.string)] orelse {
        try host_iface.define_native(globals, heap, "String", &js_string);
        return;
    };
    try register_string_static_meta(heap);
    const obj = try build_string(heap, proto);
    try host_iface.define_global(globals, heap, "String", Value.ref(obj));
}

test "String static and method native metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "String.fromCharCode.name + ':' + String(String.fromCharCode.length)",
            "fromCharCode:1",
        },
        .{
            "String.fromCodePoint.name + ':' + String(String.fromCodePoint.length)",
            "fromCodePoint:1",
        },
        .{ "String.raw.name + ':' + String(String.raw.length)", "raw:1" },
        .{
            "String.prototype.charAt.name + ':' + String(String.prototype.charAt.length)",
            "charAt:1",
        },
        .{
            "String.prototype.slice.name + ':' + String(String.prototype.slice.length)",
            "slice:2",
        },
        .{
            "String.prototype.replace.name + ':' + String(String.prototype.replace.length)",
            "replace:2",
        },
        .{
            "String.prototype.matchAll.name + ':' + String(String.prototype.matchAll.length)",
            "matchAll:1",
        },
        .{
            "String.prototype.toString.name + ':' + String(String.prototype.toString.length)",
            "toString:0",
        },
        .{
            "String.prototype.valueOf.name + ':' + String(String.prototype.valueOf.length)",
            "valueOf:0",
        },
        .{
            "String.prototype[Symbol.iterator].name + ':' +" ++
                " String(String.prototype[Symbol.iterator].length)",
            "[Symbol.iterator]:0",
        },
        .{
            "var d=Object.getOwnPropertyDescriptor(String.prototype.slice,'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+ " ++
                "String(d.configurable)",
            "2:false:false:true",
        },
        .{
            "delete String.prototype.charAt.length; String.prototype.charAt.length='x';" ++
                "String(String.prototype.charAt.length)+':'+ " ++
                "String(Object.keys(String.prototype.charAt))",
            "x:length",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String native alias metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "String.prototype.toLocaleUpperCase.name + ':' +" ++
                " String(String.prototype.toLocaleUpperCase.length)",
            "toLocaleUpperCase:0",
        },
        .{
            "String.prototype.toLocaleLowerCase.name + ':' +" ++
                " String(String.prototype.toLocaleLowerCase.length)",
            "toLocaleLowerCase:0",
        },
        .{
            "String.prototype.trimLeft === String.prototype.trimStart ? " ++
                "String.prototype.trimLeft.name : 'bad'",
            "trimStart",
        },
        .{
            "String.prototype.trimRight === String.prototype.trimEnd ? " ++
                "String.prototype.trimRight.name : 'bad'",
            "trimEnd",
        },
        .{
            "String.prototype.bold.name + ':' + String(String.prototype.bold.length)",
            "bold:0",
        },
        .{
            "String.prototype.fontcolor.name + ':' +" ++
                " String(String.prototype.fontcolor.length)",
            "fontcolor:1",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype: the expanded method battery matches the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Every case ends in a primitive string (numbers/bools are wrapped through String() so the
    // completion is uniformly a string to compare). Each runs on BOTH backends with a byte-
    // identical completion and returns the heap to baseline - native correctness + dual-backend
    // identity + the leak oracle in one pass.
    const cases = [_][2][]const u8{
        .{ "\"Hello\".toUpperCase()", "HELLO" },
        .{ "\"Hello\".toLowerCase()", "hello" },
        .{ "\"abcdef\".slice(1, 3)", "bc" },
        .{ "\"abcdef\".slice(-2)", "ef" },
        .{ "\"abcdef\".substring(4, 1)", "bcd" }, // start > end swaps
        .{ "\"abcdef\".substr(2, 2)", "cd" },
        .{ "\"abcdef\".charAt(2)", "c" },
        .{ "\"abcdef\".at(-1)", "f" },
        .{ "String(\"abc\".charCodeAt(0))", "97" },
        .{ "String(\"xyz\".codePointAt(1))", "121" },
        .{ "String(\"abcabc\".indexOf(\"bc\"))", "1" },
        .{ "String(\"abcabc\".lastIndexOf(\"bc\"))", "4" },
        .{ "String(\"abc\".indexOf(\"zz\"))", "-1" },
        .{ "String(\"abcabc\".includes(\"ca\"))", "true" },
        .{ "String(\"abc\".startsWith(\"ab\"))", "true" },
        .{ "String(\"abc\".endsWith(\"bc\"))", "true" },
        .{ "String(\"abc\".endsWith(\"ab\"))", "false" },
        .{ "\"  hi  \".trim()", "hi" },
        .{ "\"  hi  \".trimStart()", "hi  " },
        .{ "\"  hi  \".trimEnd()", "  hi" },
        // trim strips the FULL Unicode WhiteSpace + LineTerminator set, not just ASCII: NBSP, the
        // U+2000-block spaces, the line/paragraph separators, the ideographic space, the BOM. The
        // JS source carries the literal UTF-8 bytes (Zig \u{...}); the engine is byte-oriented, so
        // trim decodes the code points it scans.
        .{ "\"\u{00a0}\u{2028}x\u{2029}\u{3000}\".trim()", "x" },
        .{ "\"\u{feff}\u{2003}x\t\".trimStart()", "x\t" },
        .{ "\"\tx\u{205f}\u{1680}\".trimEnd()", "\tx" },
        .{ "\"\u{2028}\u{00a0}\u{3000}\".trim()", "" }, // all-whitespace collapses to empty
        // a non-whitespace near-space (U+200B ZWSP, U+0085 NEL) is NOT stripped.
        .{ "\"\u{200b}x\u{0085}\".trim()", "\u{200b}x\u{0085}" },
        .{ "\"ab\".repeat(3)", "ababab" },
        .{ "\"ab\".repeat(0)", "" },
        // repeat's adversarial bounds: a huge FINITE count (and a finite count whose product
        // overflows the source cap) degrade to undefined, never a crash - an engine limitation,
        // not the spec RangeError (covered as a throw in the dedicated throws battery below). The
        // huge-count case is the @intFromFloat-out-of-range regression.
        .{ "var r='no'; try { \"ab\".repeat(1000000000000000000000) } catch(e){ r=e.name } r", "RangeError" }, // past the string bound
        .{ "String(\"\".repeat(1000000000000000000000))", "" },
        .{ "String(\"abcd\".repeat(20000).length)", "80000" }, // no 64 KiB cap: only the string bound
        .{ "\"ab\".concat(\"cd\", \"ef\")", "abcdef" },
        .{ "\"5\".padStart(3, \"0\")", "005" },
        .{ "\"5\".padEnd(3, \"x\")", "5xx" },
        .{ "\"abc\".padStart(2)", "abc" }, // target <= length is unchanged
        .{ "\"abc\".toString()", "abc" },
        .{ "\"abc\".valueOf()", "abc" },
        .{ "String(\"abc\".length)", "3" }, // the exotic own length needs no prototype
        .{ "\"abc\"[Symbol.iterator]().next().value", "a" },
        .{
            "(function(){var it=\"ab\"[Symbol.iterator]();it.next();" ++
                "return it.next().value})()",
            "b",
        },
        .{
            "(function(){var it=\"a\"[Symbol.iterator]();it.next();" ++
                "return String(it.next().done)})()",
            "true",
        },
        .{ "String(String.fromCharCode(192)[Symbol.iterator]().next().value.length)", "1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype: replace/replaceAll/split/normalize match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The methods added this round. split returns an array (compared via its comma toString and
    // length); the rest return strings. Every case runs on both backends with a byte-identical
    // completion and returns the heap to the registered baseline.
    const cases = [_][2][]const u8{
        .{ "\"abcabc\".replace(\"bc\", \"X\")", "aXabc" }, // first occurrence only
        .{ "\"abc\".replace(\"z\", \"X\")", "abc" }, // no match -> unchanged
        .{ "\"a-b\".replace(\"-\", \"[$&]\")", "a[-]b" }, // $& is the match
        .{ "\"a.b.c\".replace(\".\", \"$$\")", "a$b.c" }, // $$ is a literal dollar
        .{ "\"abcabc\".replaceAll(\"bc\", \"X\")", "aXaX" }, // every occurrence
        .{ "\"abc\".replaceAll(\"\", \"-\")", "-a-b-c-" }, // empty search splits every gap
        .{ "String(\"a,b,c\".split(\",\"))", "a,b,c" }, // array joins with comma
        .{ "String(\"a,b,c\".split(\",\").length)", "3" },
        .{ "String(\"abc\".split(\"\").length)", "3" }, // split into chars
        .{ "String(\"a,b,c\".split(\",\", 2).length)", "2" }, // limit
        .{ "String(\"abc\".split(\"x\").length)", "1" }, // no separator found -> whole string
        .{ "String(\"abc\".split().length)", "1" }, // undefined separator -> [whole]
        .{ "\"abc\".normalize()", "abc" }, // ASCII is unchanged
        .{ "\"abc\".toLocaleUpperCase()", "ABC" },
        .{ "String(\"abc\".isWellFormed())", "true" }, // byte strings are always well-formed
        .{ "\"abc\".toWellFormed()", "abc" },
        // localeCompare orders by byte value here (no locale data): -1 / 0 / +1.
        .{ "String(\"a\".localeCompare(\"b\"))", "-1" },
        .{ "String(\"b\".localeCompare(\"a\"))", "1" },
        .{ "String(\"a\".localeCompare(\"a\"))", "0" },
        // The String constructor object: prototype exposure plus the static factories.
        .{ "String(typeof String.prototype)", "object" },
        .{ "String(typeof String.prototype.slice)", "function" },
        .{ "String.fromCharCode(72, 105)", "Hi" }, // code units 0..255 round-trip
        .{ "String(String.fromCharCode().length)", "0" }, // no args -> ""
        .{ "String.fromCodePoint(72, 105)", "Hi" },
        // String.raw: raw segments interleaved with substitutions; "" past the last sub.
        .{ "String.raw({raw: [\"a\", \"b\", \"c\"]}, 1, 2)", "a1b2c" },
        .{ "String.raw({raw: [\"a\", \"b\", \"c\"]}, 1)", "a1bc" }, // missing sub -> ""
        .{ "String(String.raw({raw: []}).length)", "0" }, // empty raw -> ""
        .{ "String.raw({raw: {length: 2, \"0\": \"x\", \"1\": \"y\"}}, \"-\")", "x-y" },
        // this coercion: a non-string receiver is ToString'd (RequireObjectCoercible). The
        // method is borrowed onto a number/boolean prototype, then called on the primitive.
        .{ "Number.prototype.cc = String.prototype.concat; (12).cc(\"y\")", "12y" },
        .{ "Boolean.prototype.up = String.prototype.toUpperCase; (true).up()", "TRUE" },
        .{ "Number.prototype.sub = String.prototype.substring; (98765).sub(1, 3)", "87" },
        // new String(x): a wrapper object whose methods unbox the boxed [[StringData]].
        .{ "new String(\"this is a string\").substring(0, 4)", "this" },
        .{ "new String(\"hi\").toUpperCase()", "HI" },
        .{ "new String(\"abc\").valueOf()", "abc" },
        .{ "new String(\"abc\").toString()", "abc" },
        .{ "String(typeof new String(\"x\"))", "object" }, // a wrapper is an object
        .{ "String(String.prototype.charAt(0).length)", "0" }, // the proto boxes ""
        .{ "String(new String(\"abcdef\").length)", "6" }, // the wrapper's own length
        .{ "String(new String().length)", "0" },
        .{ "String(new String(\"x\").constructor === String)", "true" }, // the back-link
        .{ "String(\"abc\".constructor === String)", "true" }, // resolved via the proto chain
        .{ "String(String.length)", "1" }, // the constructor's arity
        .{ "String.name", "String" },
        .{ "String(Object.getPrototypeOf(String)===Function.prototype)", "true" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype: Annex B trim aliases + HTML wrappers match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The Annex B surface: trimLeft/trimRight are the SAME function objects as trimStart/trimEnd
    // (a native is identified by its function pointer), and the CreateHTML wrappers fold the
    // receiver into a single HTML element. Every case ends in a primitive string, runs on both
    // backends byte-identically, and returns the heap to the registered baseline.
    const cases = [_][2][]const u8{
        // trimLeft/trimRight: behavior of, and identity with, trimStart/trimEnd.
        .{ "\"  hi  \".trimLeft()", "hi  " },
        .{ "\"  hi  \".trimRight()", "  hi" },
        .{ "String(String.prototype.trimLeft === String.prototype.trimStart)", "true" },
        .{ "String(String.prototype.trimRight === String.prototype.trimEnd)", "true" },
        // CreateHTML, no attribute: the element name per Annex B (bold -> b, fixed -> tt, etc).
        .{ "\"_\".bold()", "<b>_</b>" },
        .{ "\"<\".bold()", "<b><</b>" }, // the receiver is NOT escaped, only the attribute value
        .{ "\"x\".italics()", "<i>x</i>" },
        .{ "\"x\".fixed()", "<tt>x</tt>" },
        .{ "\"x\".big()", "<big>x</big>" },
        .{ "\"x\".blink()", "<blink>x</blink>" },
        .{ "\"x\".small()", "<small>x</small>" },
        .{ "\"x\".strike()", "<strike>x</strike>" },
        .{ "\"x\".sub()", "<sub>x</sub>" },
        .{ "\"x\".sup()", "<sup>x</sup>" },
        // CreateHTML, with an attribute: the value is ToString'd into the quoted attribute.
        .{ "\"hi\".anchor(\"nm\")", "<a name=\"nm\">hi</a>" },
        .{ "\"hi\".link(\"url\")", "<a href=\"url\">hi</a>" },
        .{ "\"hi\".fontcolor(\"red\")", "<font color=\"red\">hi</font>" },
        .{ "\"hi\".fontsize(3)", "<font size=\"3\">hi</font>" }, // a number argument coerces
        // The attribute value's double quotes escape to &quot; (the single-quoted JS string
        // carries a literal double quote into the attribute).
        .{ "\"x\".anchor('q\"r')", "<a name=\"q&quot;r\">x</a>" },
        // CreateHTML coerces a generic receiver: borrowed onto a Number/Boolean prototype.
        .{ "Number.prototype.bd = String.prototype.bold; (42).bd()", "<b>42</b>" },
        .{ "Boolean.prototype.it = String.prototype.italics; (true).it()", "<i>true</i>" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype: nullish and receiver throws are catchable on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Every case catches the throw and ends in a string completion both backends must share.
    const cases = [_][2][]const u8{
        // RequireObjectCoercible: a null or undefined receiver is a TypeError (reached via .call so
        // the receiver is genuinely nullish, not the global `this`).
        .{
            "var r='no'; try { String.prototype.toUpperCase.call(null) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { String.prototype.slice.call(undefined) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { String.prototype.indexOf.call(null,'x') }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{
            "var r='no'; try { String.prototype.charAt.call(undefined,0) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        // ToString(Symbol) on the receiver is a TypeError (symbols cannot coerce to a string here).
        .{
            "var r='no'; try { String.prototype.toUpperCase.call(Symbol()) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        // String() / new String() still COERCE a symbol, not throw.
        .{ "String(Symbol())", "Symbol()" },
        .{ "new String(Symbol()).valueOf()", "Symbol()" },
        // thrown values are real Error subclasses.
        .{
            "var r='no'; try { String.prototype.trim.call(null) }" ++
                " catch(e){ r=String(e instanceof TypeError) } r",
            "true",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype: argument throws are catchable on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        // repeat: a negative or infinite count is a RangeError.
        .{ "var r='no'; try { \"ab\".repeat(-1) } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { \"ab\".repeat(Infinity) } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { \"ab\".repeat(-1/0) } catch(e){ r=e.name } r", "RangeError" },
        // a valid count still works (the throw path does not swallow the normal result).
        .{ "var r='no'; try { r = \"ab\".repeat(2) } catch(e){ r=e.name } r", "abab" },
        // normalize: a form outside {NFC,NFD,NFKC,NFKD} is a RangeError; a valid form is fine.
        .{ "var r='no'; try { \"abc\".normalize(\"BAD\") } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { r = \"abc\".normalize(\"NFC\") } catch(e){ r=e.name } r", "abc" },
        .{ "var r='no'; try { r = \"abc\".normalize() } catch(e){ r=e.name } r", "abc" },
        // ToString of a Symbol ARGUMENT (a search string / separator / replacement / fill) is a
        // TypeError, and ToNumber of a Symbol position/count argument is too.
        .{ "var r='no'; try { \"abc\".indexOf(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { \"abc\".includes(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        .{
            "var r='no'; try { \"abc\".includes(\"a\", Symbol()) }" ++
                " catch(e){ r=e.name } r",
            "TypeError",
        },
        .{ "var r='no'; try { \"abc\".concat(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { \"abc\".split(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        .{
            "var r='no'; try { \"abc\".replace(Symbol(),\"x\") } catch(e){ r=e.name } r",
            "TypeError",
        },
        .{ "var r='no'; try { \"abc\".charAt(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { \"abc\".repeat(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        .{ "var r='no'; try { \"abc\".padStart(Symbol()) } catch(e){ r=e.name } r", "TypeError" },
        // the thrown RangeError is a real Error subclass.
        .{
            "var r='no'; try { \"a\".repeat(-1) }" ++
                " catch(e){ r=String(e instanceof RangeError) } r",
            "true",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String: object arguments + receivers re-enter valueOf/toString on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // A String method's object argument / receiver now coerces through the object's user
    // valueOf/toString (re-entering the active VM), so the result matches the spec's ToString /
    // ToInteger. Every case ends in a STRING completion both backends must produce byte-identically
    // while the heap returns to the registered baseline (the leak oracle).
    const cases = [_][2][]const u8{
        // A search/position object argument coerces via toString / valueOf.
        .{ "String(\"abcabc\".indexOf({toString:function(){return \"c\"}}))", "2" },
        // An ARRAY position argument coerces via its comma join.
        .{ "String(\"aaaa\".indexOf(\"aa\", [\"1\"]))", "1" }, // ["1"] -> "1" -> 1
        .{ "String(\"aaaa\".indexOf(\"aa\", [\"2\"]))", "2" },
        .{
            "\"abcdef\".slice({valueOf:function(){return 1}}," ++
                " {valueOf:function(){return 3}})",
            "bc",
        },
        .{ "String(\"abcdef\".charAt({valueOf:function(){return 2}}))", "c" },
        .{ "String(\"abcde\".includes(\"d\", {valueOf:function(){return 4}}))", "false" },
        // A plain-object receiver ToString's through its user toString (an IIFE keeps `o` a local,
        // off the persistent global table, so the leak oracle holds).
        .{
            "(function(){var o={toString:function(){return \"hello\"}};" ++
                "o.up=String.prototype.toUpperCase; return o.up()})()",
            "HELLO",
        },
        // String() coerces an object through its user toString (not "[object Object]").
        .{ "String({toString:function(){return \"x\"}})", "x" },
        // String() uses the string hint: toString is tried before valueOf.
        .{ "String({toString:function(){return \"T\"},valueOf:function(){return 9}})", "T" },
        // An object whose valueOf AND toString yield non-primitives is the ToPrimitive TypeError.
        .{
            "var r='no'; try { \"ab\".charAt({valueOf:function(){return {}}," ++
                "toString:function(){return {}}}) } catch(e){ r=e.name } r",
            "TypeError",
        },
        // fromCharCode / fromCodePoint ToNumber each unit; a wrapper object round-trips.
        .{ "String(String.fromCharCode(new Number(65)))", "A" },
        .{ "String(String.fromCodePoint(new Number(66)))", "B" },
        // fromCodePoint: a non-integral / out-of-range / Symbol code point is the spec throw.
        .{ "var r='no'; try { String.fromCodePoint(3.14) } catch(e){ r=e.name } r", "RangeError" },
        .{ "var r='no'; try { String.fromCodePoint(-1) } catch(e){ r=e.name } r", "RangeError" },
        .{
            "var r='no'; try { String.fromCodePoint(Symbol()) } catch(e){ r=e.name } r",
            "TypeError",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
