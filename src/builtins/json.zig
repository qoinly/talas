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

// ToPrimitive(obj, string) for a heap OBJECT receiver: probe toString then valueOf (the string
// hint order), invoking the first callable one through the host's VM re-entry and returning its
// result when it is a primitive. A non-primitive (or non-callable) result falls through to the
// next method; if neither yields a primitive the value is undefined (the spec's TypeError, which
// this path cannot raise). A method that THROWS is swallowed at the re-entry boundary, reading as
// undefined.
fn to_primitive_string(host: *Host, obj_val: Value) Value {
    const obj = obj_val.as(Object);
    const names = value.to_primitive_methods(.string); // {"toString", "valueOf"}
    for (names) |name| {
        const key = host.heap.atoms.lookup(name) orelse continue;
        const method = value.get_method(host.heap, obj, key);
        if (!value.is_callable(method, &host.heap.atoms)) continue;
        const r = host.call_with_this(method, obj_val, &.{}) catch Value.undef;
        if (!r.is(.object) and !r.is(.array)) return r; // a primitive result wins
        gc.drop(host.heap, r); // a non-primitive: release it and try the next method
    }
    return Value.undef;
}

// ToString(text) for JSON.parse's argument, into arena bytes valid for the call: a string passes
// through; an object goes through ToPrimitive(string) (which may run a user toString/valueOf) and
// the resulting primitive is ToString'd; a symbol (here or as a ToPrimitive result) is the spec's
// ToString TypeError, raised natively (returns null). Every other primitive uses value.to_string.
fn parse_text(host: *Host, a: Value) ?[]const u8 {
    if (a.is(.string)) return a.as(value.String).bytes;
    if (a.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    if (a.is(.object)) {
        const prim = to_primitive_string(host, a);
        defer gc.drop(host.heap, prim);
        if (prim.is(.symbol)) {
            host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
            return null;
        }
        return value.to_string(host.arena, prim) catch null;
    }
    return value.to_string(host.arena, a) catch null;
}

/// JSON.parse(text): the value tree of the JSON text, via the audited json.parse. The argument
/// is coerced to a string first (so `JSON.parse(-0)` reads "0" -> 0, `JSON.parse(null)` reads
/// "null" -> null), matching the spec's ToString(text); a Symbol argument is the ToString
/// TypeError. Malformed text is a SyntaxError (now raised natively); a resource bound
/// (nesting/object/atom/shape limits) or an OOM stays an undefined result, never a fabricated
/// SyntaxError, so the determinism bounds hold.
pub fn json_parse(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const a: Value = if (args.len > 0) args[0] else Value.undef;
    const text = parse_text(host, a) orelse return Value.undef;
    return json.parse(host.heap, host.arena, text) catch |err| switch (err) {
        error.InvalidJson => {
            throw_syntax_error(host, "Unexpected token in JSON");
            return Value.undef;
        },
        // A resource limit or OOM is not a spec SyntaxError: degrade to undefined (the prior
        // behavior), keeping the engine's determinism/resource bounds non-catchable.
        else => return Value.undef,
    };
}

/// Builds the `JSON` namespace object (stringify/parse) on the GC heap, like Math: native
/// functions under named properties, no prototype model.
pub fn build_json(heap: *gc.Heap) gc.Error!*Object {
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
        .{ "var r=false; try { JSON.parse('{bad}') } catch(e){ r = e instanceof SyntaxError } String(r)", "true" },
        .{ "var r=false; try { JSON.parse('nope') } catch(e){ r = e instanceof Error } String(r)", "true" },
        // valid JSON still parses (no throw shadows the success path).
        .{ "var r=''; try { r = String(JSON.parse('[1,2,3]')[0]) } catch(e){ r = e.name } r", "1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
