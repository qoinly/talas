//! The bare global URI functions (spec 19.2.6): encodeURI / decodeURI and the *Component
//! variants. These are byte-oriented: the engine stores strings as UTF-8 bytes, and the spec's
//! Encode/Decode operations percent-encode the UTF-8 of each code point, so iterating bytes and
//! escaping the non-unescaped ones reproduces the spec result for well-formed UTF-8 input.
//!
//! LIMITATION: a malformed escape (or a reserved byte the strict algorithm rejects) is a
//! URIError in the spec; a Value-returning native cannot throw in this subset, so those inputs
//! yield `undefined` instead. The happy path (and the encode/decode round-trip) is exact.
//!
//! parseFloat / isNaN / isFinite / parseInt already ship as bare globals from number.zig, so
//! they are NOT re-registered here. globalThis needs the global object exposed as a Value, which
//! the host surface does not reach without a core change, so it is deferred (see the report).

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");
const abstract_ops = @import("../abstract_ops.zig");

const Value = value.Value;
const Host = host_iface.Host;
const Globals = host_iface.Globals;
const arg_at = common.arg_at;

const upper_hex = "0123456789ABCDEF";

// uriAlpha + DecimalDigit: the ASCII letters and digits, never escaped.
fn is_alpha_num(c: u8) bool {
    return (c >= 'a' and c <= 'z') or (c >= 'A' and c <= 'Z') or (c >= '0' and c <= '9');
}

// uriMark "-_.!~*'()": always-unescaped punctuation, shared by both encoders.
fn is_uri_mark(c: u8) bool {
    return switch (c) {
        '-', '_', '.', '!', '~', '*', '\'', '(', ')' => true,
        else => false,
    };
}

// The unescaped set common to encodeURI and encodeURIComponent.
fn is_always_unescaped(c: u8) bool {
    return is_alpha_num(c) or is_uri_mark(c);
}

// uriReserved ";/?:@&=+$," plus "#": the extra bytes encodeURI leaves intact and decodeURI
// keeps as escapes. Every member is a single ASCII byte, so a UTF-8 lead/continuation byte
// (>= 0x80) can never collide with the set.
fn is_uri_reserved(c: u8) bool {
    return switch (c) {
        ';', '/', '?', ':', '@', '&', '=', '+', '$', ',', '#' => true,
        else => false,
    };
}

// The hex digit's value, or -1 when `c` is not a hex digit. i16 holds the sentinel.
fn hex_value(c: u8) i16 {
    return switch (c) {
        '0'...'9' => @as(i16, c - '0'),
        'a'...'f' => @as(i16, c - 'a') + 10,
        'A'...'F' => @as(i16, c - 'A') + 10,
        else => -1,
    };
}

// Encode `text` into `out`: keep a byte that is in the unescaped set (plus the reserved set
// when `full_uri`), else emit "%XY" in uppercase. A byte >= 0x80 is always escaped, which
// percent-encodes the UTF-8 of the original code point exactly as the spec requires. A lone
// surrogate (stored as its WTF-8 ED A0..BF xx) has no UTF-8: false, the URIError.
fn encode_into(
    out: *std.ArrayList(u8),
    arena: std.mem.Allocator,
    text: []const u8,
    full_uri: bool,
) std.mem.Allocator.Error!bool {
    assert(out.items.len == 0);
    for (text, 0..) |c, i| {
        if (c == 0xED and i + 1 < text.len and text[i + 1] >= 0xA0 and text[i + 1] <= 0xBF) return false;
        const keep = is_always_unescaped(c) or (full_uri and is_uri_reserved(c));
        if (keep) {
            try out.append(arena, c);
        } else {
            try out.append(arena, '%');
            try out.append(arena, upper_hex[c >> 4]);
            try out.append(arena, upper_hex[c & 0x0f]);
        }
    }
    assert(out.items.len >= text.len);
    return true;
}

// Shared encoder body: ToString(arg 0) via the shared sec.7.1.17 abstract op (so an object
// argument runs its user toString/valueOf in spec order and a throwing one PROPAGATES, where the
// old direct value.to_string rendered "[object Object]"), encode, mint a String. On a staged
// throw or OOM the channel/return degrade to undefined and the VM re-raises any staged error.
fn do_encode(ctx: *anyopaque, args: []const Value, full_uri: bool) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const str = abstract_ops.to_string(host, arg_at(args, 0)) catch |e| {
        // A non-coercible object is the spec's ToPrimitive TypeError; stage it (the host bridges
        // only a user error.Thrown). OOM / a resource bound degrades to undefined.
        if (e == error.TypeError and !host.pending_set)
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return Value.undef;
    };
    defer gc.drop(host.heap, str); // the owned coercion string; its bytes copy into `out` below
    var out: std.ArrayList(u8) = .empty;
    const ok = encode_into(&out, host.arena, str.as(value.String).bytes, full_uri) catch return Value.undef;
    if (!ok) {
        host.throw_error(.uri_error, "URI malformed");
        return Value.undef;
    }
    const s = value.new_string(host.heap, out.items) catch return Value.undef;
    return Value.ref(s);
}

// Decode `text` into `out`: pass a literal byte through, and for "%XY" decode the byte. When
// `keep_reserved`, a decoded byte in the reserved set is re-emitted as its original escape so
// decodeURI does not split a reserved delimiter. A byte >= 0x80 must lead a whole UTF-8
// sequence of escapes (its continuation bytes each a "%XY"), and the code point must be valid:
// not overlong, no surrogate, at most U+10FFFF. Anything malformed returns false, the URIError.
fn decode_into(
    out: *std.ArrayList(u8),
    arena: std.mem.Allocator,
    text: []const u8,
    keep_reserved: bool,
) std.mem.Allocator.Error!bool {
    assert(out.items.len == 0);
    var i: usize = 0;
    while (i < text.len) {
        const c = text[i];
        if (c != '%') {
            try out.append(arena, c);
            i += 1;
            continue;
        }
        if (i + 3 > text.len) return false; // "%" without two trailing hex digits
        const hi = hex_value(text[i + 1]);
        const lo = hex_value(text[i + 2]);
        if (hi < 0 or lo < 0) return false;
        assert(hi >= 0 and hi <= 15);
        assert(lo >= 0 and lo <= 15);
        const b: u8 = @intCast(hi * 16 + lo);
        if (b >= 0x80) {
            const n: usize = std.unicode.utf8ByteSequenceLength(b) catch return false;
            var seq: [4]u8 = undefined;
            seq[0] = b;
            var k: usize = 1;
            while (k < n) : (k += 1) {
                const at = i + 3 * k;
                if (at + 3 > text.len or text[at] != '%') return false;
                const h = hex_value(text[at + 1]);
                const l = hex_value(text[at + 2]);
                if (h < 0 or l < 0) return false;
                seq[k] = @intCast(h * 16 + l); // utf8Decode below rejects a non-continuation byte
            }
            _ = std.unicode.utf8Decode(seq[0..n]) catch return false; // overlong, surrogate, range
            try out.appendSlice(arena, seq[0..n]);
            i += 3 * n;
            continue;
        }
        if (keep_reserved and is_uri_reserved(b)) {
            try out.appendSlice(arena, text[i .. i + 3]); // keep the escape verbatim
        } else {
            try out.append(arena, b);
        }
        i += 3;
    }
    return true;
}

// Shared decoder body: ToString(arg 0) via the shared sec.7.1.17 abstract op (an object runs its
// user toString/valueOf in spec order, a throwing one propagates), decode, mint a String. A
// malformed escape or sequence is the URIError.
fn do_decode(ctx: *anyopaque, args: []const Value, keep_reserved: bool) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const str = abstract_ops.to_string(host, arg_at(args, 0)) catch |e| {
        // A non-coercible object is the spec's ToPrimitive TypeError; stage it (the host bridges
        // only a user error.Thrown). OOM / a resource bound degrades to undefined.
        if (e == error.TypeError and !host.pending_set)
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return Value.undef;
    };
    defer gc.drop(host.heap, str); // the owned coercion string; decode_into reads its bytes below
    var out: std.ArrayList(u8) = .empty;
    const ok = decode_into(&out, host.arena, str.as(value.String).bytes, keep_reserved) catch
        return Value.undef;
    if (!ok) {
        host.throw_error(.uri_error, "URI malformed");
        return Value.undef;
    }
    const s = value.new_string(host.heap, out.items) catch return Value.undef;
    return Value.ref(s);
}

fn js_encode_uri(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return do_encode(ctx, args, true);
}
fn js_encode_uri_component(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return do_encode(ctx, args, false);
}
fn js_decode_uri(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return do_decode(ctx, args, true);
}
fn js_decode_uri_component(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return do_decode(ctx, args, false);
}

/// Installs the four URI globals (encodeURI/decodeURI/encodeURIComponent/decodeURIComponent).
/// Opt-in, like Math; a host that never registers it links none of this code.
pub fn register_globals(globals: *Globals, heap: *gc.Heap) !void {
    try host_iface.define_native(globals, heap, "encodeURI", &js_encode_uri);
    try host_iface.define_native(globals, heap, "decodeURI", &js_decode_uri);
    try host_iface.define_native(globals, heap, "encodeURIComponent", &js_encode_uri_component);
    try host_iface.define_native(globals, heap, "decodeURIComponent", &js_decode_uri_component);
}

test "globals: the URI encode/decode battery matches the stack oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // String(...) results are byte-compared across the register backend and the stack oracle.
    const cases = [_][2][]const u8{
        // encodeURIComponent escapes the reserved delimiters; encodeURI keeps them.
        .{ "encodeURIComponent(\"a b\")", "a%20b" },
        .{ "encodeURIComponent(\"a/b?c=d\")", "a%2Fb%3Fc%3Dd" },
        .{ "encodeURI(\"a/b?c=d\")", "a/b?c=d" },
        .{ "encodeURI(\"a b\")", "a%20b" },
        .{ "encodeURIComponent(\"-_.!~*'()\")", "-_.!~*'()" }, // uriMark is never escaped
        .{ "encodeURIComponent(\"#\")", "%23" },
        .{ "encodeURI(\"#frag\")", "#frag" },
        // decode reverses the escapes; decodeURI keeps reserved escapes intact.
        .{ "decodeURIComponent(\"a%20b\")", "a b" },
        .{ "decodeURIComponent(\"a%2Fb\")", "a/b" },
        .{ "decodeURI(\"a%2Fb\")", "a%2Fb" }, // "/" is reserved: kept as the escape
        .{ "decodeURI(\"a%20b\")", "a b" }, // space is not reserved: decoded
        // Round-trips through the component pair.
        .{ "decodeURIComponent(encodeURIComponent(\"x y/z?#\"))", "x y/z?#" },
        // A malformed escape is the URIError.
        .{ "(function () { try { decodeURIComponent(\"%\"); } catch (e) { return e.name; } })()", "URIError" },
        .{ "(function () { try { decodeURIComponent(\"%zz\"); } catch (e) { return e.name; } })()", "URIError" },
        .{ "(function () { try { decodeURIComponent(\"%2\"); } catch (e) { return e.name; } })()", "URIError" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
