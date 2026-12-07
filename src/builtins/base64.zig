//! The bare atob / btoa globals (HTML spec, forgiving-base64). Strings are UTF-8 bytes in the
//! engine, so btoa reads code points and takes each one <= U+00FF as a byte, and atob returns
//! each decoded byte as the code point of the same value, re-encoded as UTF-8.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");
const abstract_ops = @import("../abstract_ops.zig");

const Value = value.Value;
const Host = host_iface.Host;
const Globals = host_iface.Globals;
const arg_at = common.arg_at;

const encoder = std.base64.standard.Encoder;

const decode_table: [256]u8 = blk: {
    var t: [256]u8 = @splat(0xff);
    for (std.base64.standard_alphabet_chars, 0..) |c, i| t[c] = @intCast(i);
    break :blk t;
};

const Error = error{ InvalidCharacter, OutOfMemory };

fn encode(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) Error!void {
    assert(text.len <= limits.base64_input_max);
    assert(out.items.len == 0);
    try out.ensureTotalCapacity(gpa, encoder.calcSize(text.len));
    var chunk: [3]u8 = undefined;
    var n: usize = 0;
    var it = (std.unicode.Utf8View.init(text) catch return error.InvalidCharacter).iterator();
    while (it.nextCodepoint()) |cp| {
        if (cp > 0xff) return error.InvalidCharacter;
        chunk[n] = @intCast(cp);
        n += 1;
        if (n < 3) continue;
        _ = encoder.encode(out.addManyAsArrayAssumeCapacity(4), &chunk);
        n = 0;
    }
    if (n > 0) _ = encoder.encode(out.addManyAsSliceAssumeCapacity(4), chunk[0..n]);
    assert(out.items.len % 4 == 0);
}

fn is_ascii_space(c: u8) bool {
    return switch (c) {
        '\t', '\n', 0x0c, '\r', ' ' => true,
        else => false,
    };
}

// How many leading non-whitespace characters of `text` carry data: the spec drops one or two
// trailing '=' when the count is a multiple of 4, and a remainder of 1 cannot be base64.
fn data_len(text: []const u8) Error!usize {
    var count: usize = 0;
    for (text) |c| count += @intFromBool(!is_ascii_space(c));
    assert(count <= text.len);
    if (count % 4 == 0) {
        var pad: usize = 0;
        var i = text.len;
        while (i > 0 and pad < 2) {
            i -= 1;
            if (is_ascii_space(text[i])) continue;
            if (text[i] != '=') break;
            pad += 1;
        }
        count -= pad;
    }
    if (count % 4 == 1) return error.InvalidCharacter;
    assert(count % 4 != 1);
    return count;
}

fn decode(gpa: std.mem.Allocator, text: []const u8, out: *std.ArrayList(u8)) Error!void {
    assert(text.len <= limits.base64_input_max);
    assert(out.items.len == 0);
    const len = try data_len(text);
    try out.ensureTotalCapacity(gpa, (len / 4 * 3 + 2) * 2);
    var acc: u32 = 0;
    var bits: u5 = 0;
    var seen: usize = 0;
    for (text) |c| {
        if (seen == len) break;
        if (is_ascii_space(c)) continue;
        seen += 1;
        const six = decode_table[c];
        if (six == 0xff) return error.InvalidCharacter;
        acc = (acc << 6) | six;
        bits += 6;
        if (bits < 8) continue;
        bits -= 8;
        const byte: u8 = @truncate(acc >> bits);
        acc &= (@as(u32, 1) << bits) - 1;
        if (byte < 0x80) {
            out.appendAssumeCapacity(byte);
        } else {
            out.appendSliceAssumeCapacity(&.{ 0xc0 | (byte >> 6), 0x80 | (byte & 0x3f) });
        }
    }
    assert(seen == len);
    assert(bits < 8);
}

fn transcode(ctx: *anyopaque, args: []const Value, comptime decoding: bool) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(host.pending_error.is(.undef));
    if (args.len == 0) {
        const name = if (decoding) "atob" else "btoa";
        const msg = "Failed to execute '" ++ name ++ "': 1 argument required, but only 0 present.";
        host.throw_error(.type_error, msg);
        return Value.undef;
    }
    const str = abstract_ops.to_string(host, arg_at(args, 0)) catch |e| {
        if (e == error.TypeError and host.pending_error.is(.undef))
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return Value.undef;
    };
    defer gc.drop(host.heap, str);
    const text = str.as(value.String).bytes;
    if (text.len > limits.base64_input_max) {
        host.throw_error(.range_error, "Invalid string length");
        return Value.undef;
    }
    const gpa = host.heap.gpa;
    var out: std.ArrayList(u8) = .empty;
    defer out.deinit(gpa);
    const done = if (decoding) decode(gpa, text, &out) else encode(gpa, text, &out);
    done catch |e| {
        if (e == error.InvalidCharacter) throw_invalid_character(host, decoding);
        return Value.undef;
    };
    assert(decoding or out.items.len % 4 == 0);
    const s = value.new_string(host.heap, out.items) catch return Value.undef;
    return Value.ref(s);
}

// The spec's DOMException "InvalidCharacterError"; the engine has no DOMException, so this is
// an Error with that name, which a script reads back as e.name.
fn throw_invalid_character(host: *Host, decoding: bool) void {
    assert(host.pending_error.is(.undef));
    const msg = if (decoding)
        "The string to be decoded is not correctly encoded."
    else
        "The string to be encoded contains characters outside of the Latin1 range.";
    const err = host.make_error(.plain, msg) orelse return;
    assert(err.is(.object));
    const name = value.new_string(host.heap, "InvalidCharacterError") catch {
        gc.drop(host.heap, err);
        return;
    };
    err.as(value.Object).set_named(host.heap, "name", Value.ref(name)) catch {
        gc.drop(host.heap, Value.ref(name));
    };
    host.pending_error = err;
}

fn js_atob(ctx: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    return transcode(ctx, args, true);
}

fn js_btoa(ctx: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    return transcode(ctx, args, false);
}

// The InvalidCharacterError is built with the Error constructor (Host.make_error), so Error must
// be registered first; register_std's order does that.
pub fn register_base64(globals: *Globals, heap: *gc.Heap) !void {
    assert(globals.get("Error") != null);
    try heap.register_native_meta(&js_atob, "atob", 1);
    try heap.register_native_meta(&js_btoa, "btoa", 1);
    try host_iface.define_native(globals, heap, "atob", &js_atob);
    try host_iface.define_native(globals, heap, "btoa", &js_btoa);
    assert(globals.get("atob") != null);
    assert(globals.get("btoa") != null);
}

fn throwing(comptime call: []const u8) []const u8 {
    const shape = "(function () {{ try {{ {s}; return \"no\"; }} " ++
        "catch (e) {{ return e.name; }} }})()";
    return std.fmt.comptimePrint(shape, .{call});
}

// 200 round trips of a 60 KB string: the buffers are freed per call, not held for the run.
const round_trip_loop = "(function () { var s = \"\\u00e9x\".repeat(20000), r; " ++
    "for (var i = 0; i < 200; i++) r = atob(btoa(s)); return r === s ? \"ok\" : \"no\"; })()";

test "base64: btoa and atob follow the HTML spec" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const bad = "InvalidCharacterError";
    const cases = [_][2][]const u8{
        .{ "btoa(\"hello\")", "aGVsbG8=" },
        .{ "btoa(\"\")", "" },
        .{ "btoa(\"ab\")", "YWI=" },
        .{ "btoa(\"\\u00ff\\u00e9\")", "/+k=" },
        .{ "atob(\"aGVsbG8=\")", "hello" },
        .{ "atob(\"aGVsbG8\")", "hello" },
        .{ "atob(\" aGVs\\nbG8= \")", "hello" },
        .{ "atob(\"YQ = = \")", "a" },
        .{ "atob(\"YR==\")", "a" },
        .{ "atob(\"\")", "" },
        .{ "atob(\"/+k=\") === \"\\u00ff\\u00e9\" ? \"ok\" : \"no\"", "ok" },
        .{ "atob(btoa(\"Dover!\"))", "Dover!" },
        .{ throwing("btoa(\"\\u0100\")"), bad },
        .{ throwing("btoa(\"\\ud800\")"), bad },
        .{ throwing("atob(\"a\")"), bad },
        .{ throwing("atob(\"ab=c\")"), bad },
        .{ throwing("atob(\"ab=\")"), bad },
        .{ throwing("atob(\"====\")"), bad },
        .{ throwing("atob(\"a*bc\")"), bad },
        .{ throwing("atob(\"ab\\u00a0c\")"), bad },
        .{ round_trip_loop, "ok" },
        .{ "atob.name + btoa.name + atob.length + btoa.length", "atobbtoa11" },
        .{ "(function () { try { atob(); } catch (e) { return e.name; } })()", "TypeError" },
        .{ "(function () { try { btoa(); } catch (e) { return e.name; } })()", "TypeError" },
        .{ "btoa(undefined)", "dW5kZWZpbmVk" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
