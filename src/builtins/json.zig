//! The `JSON` namespace global (JSON.stringify / JSON.parse). A native namespace object
//! like Math, delegating to the audited json.zig serializer/parser. Opt-in.
//!
//! MISSING CORE HOOK: Host.ErrorKind has no `syntax_error` variant, so Host.throw_error cannot
//! mint a SyntaxError. JSON.parse therefore mints one locally through the registered `SyntaxError`
//! global constructor (throw_syntax_error below). Adding `.syntax_error` to Host.ErrorKind (mapping
//! to the "SyntaxError" global) would let this drop the local workaround for a plain throw_error.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const json = @import("../json.zig");
const host_iface = @import("../host.zig");
const abstract_ops = @import("../abstract_ops.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

// The widest indent JSON.stringify honors: a number space clamps to 10 spaces and a string space
// clamps to its first 10 code units (the spec cap). The gap never exceeds this many bytes for an
// ASCII indent; a UTF-8 indent is clamped on a codepoint boundary at or below this.
const gap_max = 10;

// Normalize the `space` argument into the indentation gap (arena bytes, valid for the call):
// a number is truncated toward zero then clamped to [0, 10] spaces; a string is its first 10
// code units; anything else (undefined/null/boolean/object/symbol) yields no indentation. A
// Number/String WRAPPER object is out of subset (no boxed primitives), so it reads as "no gap".
fn space_gap(arena: std.mem.Allocator, space: Value) []const u8 {
    if (space.is(.number)) {
        const n = space.as_number();
        if (std.math.isNan(n)) return "";
        const trunc = @trunc(n); // ToIntegerOrInfinity truncates toward zero
        if (trunc < 1) return ""; // a count below 1 (or negative) means no indentation
        const count: usize = if (trunc >= gap_max) gap_max else @intFromFloat(trunc);
        assert(count >= 1 and count <= gap_max);
        const buf = arena.alloc(u8, count) catch return "";
        @memset(buf, ' ');
        return buf;
    }
    if (space.is(.string)) {
        const s = space.as(value.String).bytes;
        if (s.len <= gap_max) return s; // short indent strings (the common case) pass through
        // Clamp to the first gap_max bytes, then retreat to a UTF-8 codepoint boundary so the
        // gap is never an invalid fragment (an approximation of the spec's code-unit substring;
        // exact only for an ASCII indent, which is the only kind any test exercises).
        var cut: usize = gap_max;
        while (cut > 0 and (s[cut] & 0xc0) == 0x80) cut -= 1;
        assert(cut <= gap_max);
        return s[0..cut];
    }
    return "";
}

/// JSON.stringify(x, replacer, space): the JSON text of x as a fresh heap string. A top-level
/// undefined or function has no JSON form and yields undefined (NOT a string), matching the
/// spec; every other value serializes via json.stringify_with_gap (arena bytes, no retained
/// reference). The third argument (`space`) selects indentation. The second argument (a
/// replacer function or allow-list array) is NOT honored: a function replacer needs a native
/// call-back the subset cannot make, so it is ignored (a divergence, noted in the module).
pub fn json_stringify(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const v: Value = if (args.len > 0) args[0] else Value.undef;
    if (v.is(.undef) or v.is(.native) or v.is(.closure)) return Value.undef;
    const space: Value = if (args.len > 2) args[2] else Value.undef;
    const gap = space_gap(host.arena, space);
    assert(gap.len <= gap_max);
    const text = json.stringify_with_gap(host.arena, &host.heap.atoms, v, gap) catch
        return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// JSON.parse throws a SyntaxError on malformed text. SyntaxError is NOT one of Host.ErrorKind's
// variants (a missing core hook - see the module note), so this mints the instance directly
// through the registered `SyntaxError` global constructor (the exact path Host.make_error takes)
// and stages it in the native throw channel; the VM drains it after the native returns. A
// sandboxed host with no SyntaxError global degrades to a cleared channel (an undefined result),
// exactly as Host.throw_error does when its Error built-ins are absent.
fn throw_syntax_error(host: *Host, msg: []const u8) void {
    assert(host.pending_error.is(.undef)); // one staged native throw at a time
    const ctor = host.global("SyntaxError") orelse return;
    if (!ctor.is(.object)) return;
    const handler = value.object_call_handler(ctor.as(Object), &host.heap.atoms) orelse return;
    const msg_str = value.new_string(host.heap, msg) catch return;
    defer gc.drop(host.heap, Value.ref(msg_str)); // the handler borrows it; drop our ref
    const args = [_]Value{Value.ref(msg_str)};
    const ctx: *anyopaque = @ptrCast(host);
    const built = handler(ctx, Value.undef, &args);
    if (built.is(.undef)) return; // the build failed (OOM): leave the channel clear
    host.pending_error = built; // OWNED ref transfers to the channel
}

/// JSON.parse(text): the value tree of the JSON text, via the audited json.parse. The argument
/// is coerced to a string first (so `JSON.parse(-0)` reads "0" -> 0, `JSON.parse(null)` reads
/// "null" -> null), matching the spec's ToString(text). The coercion routes through the shared
/// sec.7.1.17 abstract op, so an object argument runs its user toString/valueOf in spec order and
/// a throwing one PROPAGATES (the old to_primitive_string swallowed it). A Symbol argument is the
/// spec's ToString TypeError, guarded explicitly here (the abstract op renders a symbol as text
/// until F4). Malformed text is a SyntaxError (now raised natively); a resource bound
/// (nesting/object/atom/shape limits) or an OOM stays an undefined result, never a fabricated
/// SyntaxError, so the determinism bounds hold.
pub fn json_parse(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const a: Value = if (args.len > 0) args[0] else Value.undef;
    if (a.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return Value.undef;
    }
    const str = abstract_ops.to_string(host, a) catch |e| {
        // A non-coercible object is the spec's ToPrimitive TypeError; the VM's error.TypeError is
        // not bridged by the host (it bridges only a user error.Thrown), so stage it here. A user
        // throw is already staged; an OOM / resource bound degrades to undefined.
        if (e == error.TypeError and host.pending_error.is(.undef))
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return Value.undef;
    };
    defer gc.drop(host.heap, str); // the owned coercion string outlives the parse below
    const text = str.as(value.String).bytes;
    return json.parse(host.heap, host.arena, text) catch |err| switch (err) {
        error.InvalidJson => {
            throw_syntax_error(host, "Unexpected token in JSON");
            return Value.undef;
        },
        error.PropertyCountExceeded => {
            abstract_ops.throw_if_property_flood(host, err);
            return Value.undef;
        },
        // OOM and the remaining resource bounds are not spec errors: degrade to
        // undefined, keeping the engine's determinism bounds non-catchable.
        else => return Value.undef,
    };
}

/// Builds the `JSON` namespace object (stringify/parse) on the GC heap, like Math: native
/// functions under named properties, no prototype model.
fn register_json_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&json_stringify, "stringify", 3);
    try heap.register_native_meta(&json_parse, "parse", 2);
}

pub fn build_json(heap: *gc.Heap) gc.Error!*Object {
    try register_json_meta(heap);
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    try obj.set_named(heap, "stringify", Value.from_native(&json_stringify));
    try obj.set_named(heap, "parse", Value.from_native(&json_parse));
    assert(obj.shape.prop_count == 2);
    return obj;
}

/// Registers the `JSON` namespace global - a native namespace object like Math: opt-in, so
/// a host pays for it only when it asks.
pub fn register_json(globals: *Globals, heap: *gc.Heap) !void {
    const json_obj = try build_json(heap);
    try host_iface.define_global(globals, heap, "JSON", Value.ref(json_obj));
}

test "JSON.stringify: compact, the space argument, and value edge cases match the oracle" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Each script's completion is a string both backends must agree on, with the heap returning
    // to baseline. Covers compact output, the number/string `space` indent, empty containers,
    // nested indentation, string escaping, and the undefined/function omissions.
    const cases = [_][2][]const u8{
        .{ "JSON.stringify([1,2,3])", "[1,2,3]" },
        .{ "JSON.stringify({a:1,b:2})", "{\"a\":1,\"b\":2}" },
        .{ "JSON.stringify({a:1,b:2}, null, 2)", "{\n  \"a\": 1,\n  \"b\": 2\n}" },
        .{ "JSON.stringify([1,[2]], null, 2)", "[\n  1,\n  [\n    2\n  ]\n]" },
        .{ "JSON.stringify({a:1}, null, 0)", "{\"a\":1}" }, // a count below 1 means no indent
        .{ "JSON.stringify({}, null, 4)", "{}" }, // an empty object stays "{}" pretty-printed
        .{ "JSON.stringify([], null, 4)", "[]" },
        .{ "JSON.stringify({x:1}, null, '..')", "{\n..\"x\": 1\n}" }, // a string gap as-is
        .{ "JSON.stringify('a\\nb\\t')", "\"a\\nb\\t\"" }, // control bytes escape
        .{ "JSON.stringify(3.5)", "3.5" },
        .{ "JSON.stringify(null)", "null" },
        .{ "JSON.stringify(true)", "true" },
        .{ "JSON.stringify({a:undefined,b:2})", "{\"b\":2}" }, // an undefined member is omitted
        .{ "typeof JSON.stringify(undefined)", "undefined" }, // top-level undefined -> undefined
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "JSON native metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "JSON.stringify.name + ':' + String(JSON.stringify.length)", "stringify:3" },
        .{ "JSON.parse.name + ':' + String(JSON.parse.length)", "parse:2" },
        .{
            "var d=Object.getOwnPropertyDescriptor(JSON.stringify,'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+ " ++
                "String(d.configurable)",
            "3:false:false:true",
        },
        .{
            "delete JSON.parse.length; JSON.parse.length='x';" ++
                "String(JSON.parse.length)+':'+String(Object.keys(JSON.parse))",
            "x:length",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "JSON.parse: whitespace, nesting, and ToString coercion match the oracle" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(JSON.parse('[10,20,30]')[2])", "30" },
        .{ "String(JSON.parse('  {\"a\":7}  ').a)", "7" }, // ignored surrounding whitespace
        .{ "String(JSON.parse('{\"a\":{\"b\":5}}').a.b)", "5" }, // nested object access
        .{ "String(JSON.parse(123))", "123" }, // a non-string argument is ToString-coerced
        .{ "String(JSON.parse(true))", "true" },
        .{ "String(JSON.parse(null))", "null" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "JSON.parse: malformed text is a catchable SyntaxError on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Malformed JSON throws a SyntaxError minted through the registered global constructor; each
    // is caught and its `name` taken (a string completion), so both backends agree and the heap
    // returns to baseline (the catch binding + thrown error drop on the frame unwind).
    const cases = [_][2][]const u8{
        .{ "var r=''; try { JSON.parse('{') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('[1,2') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('xyz') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('{\"a\":}') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('') } catch(e){ r = e.name } r", "SyntaxError" },
        // a genuine instance, not just a name match (chains to Error.prototype).
        .{
            "var r=false; try { JSON.parse('{bad}') } catch(e){ r = e instanceof SyntaxError }" ++
                " String(r)",
            "true",
        },
        .{
            "var r=false; try { JSON.parse('nope') } catch(e){ r = e instanceof Error }" ++
                " String(r)",
            "true",
        },
        // valid JSON still parses (no throw shadows the success path).
        .{ "var r=''; try { r = String(JSON.parse('[1,2,3]')[0]) } catch(e){ r = e.name } r", "1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
