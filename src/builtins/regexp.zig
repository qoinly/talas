//! Minimal RegExp constructor surface: `RegExp()` / `new RegExp()` produce a plain object with
//! RegExp.prototype in its prototype chain. Pattern matching is intentionally out of subset.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const regexp_data_key = "\x00regexp";
const lower_hex = "0123456789abcdef";

fn regexp_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    const host: *Host = @ptrCast(@alignCast(ctx));
    const heap = host.heap;
    const obj = value.new_object(heap) catch return Value.undef;
    if (host.globals.get("RegExp")) |ctor| {
        if (ctor.is(.object)) {
            const proto = ctor.as(Object).get_named(&heap.atoms, "prototype");
            if (proto.is(.object)) {
                value.set_proto(heap, obj, proto.as(Object)) catch {
                    gc.drop(heap, Value.ref(obj));
                    return Value.undef;
                };
            }
        }
    }
    obj.set_named(heap, regexp_data_key, Value.undef) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    return Value.ref(obj);
}

fn regexp_call(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return regexp_construct(ctx, this, args);
}

fn append_hex2(out: *std.ArrayList(u8), arena: std.mem.Allocator, c: u8) !void {
    try out.appendSlice(arena, "\\x");
    try out.append(arena, lower_hex[c >> 4]);
    try out.append(arena, lower_hex[c & 0x0f]);
}

fn append_hex4(out: *std.ArrayList(u8), arena: std.mem.Allocator, cp: u21) !void {
    assert(cp <= 0xffff);
    try out.appendSlice(arena, "\\u");
    try out.append(arena, lower_hex[@as(u4, @intCast((cp >> 12) & 0x0f))]);
    try out.append(arena, lower_hex[@as(u4, @intCast((cp >> 8) & 0x0f))]);
    try out.append(arena, lower_hex[@as(u4, @intCast((cp >> 4) & 0x0f))]);
    try out.append(arena, lower_hex[@as(u4, @intCast(cp & 0x0f))]);
}

fn is_ascii_alnum(c: u8) bool {
    return (c >= '0' and c <= '9') or
        (c >= 'A' and c <= 'Z') or
        (c >= 'a' and c <= 'z');
}

fn is_syntax_char(c: u8) bool {
    return switch (c) {
        '^', '$', '\\', '.', '*', '+', '?', '(', ')', '[', ']', '{', '}', '|', '/' => true,
        else => false,
    };
}

fn is_other_punctuator(c: u8) bool {
    return switch (c) {
        ',', '-', '=', '<', '>', '#', '&', '!', '%', ':', ';', '@', '~', '\'', '`', '"' => true,
        else => false,
    };
}

fn control_escape(c: u8) ?u8 {
    return switch (c) {
        '\t' => 't',
        '\n' => 'n',
        0x0b => 'v',
        0x0c => 'f',
        '\r' => 'r',
        else => null,
    };
}

fn is_unicode_ws_or_line(cp: u21) bool {
    return switch (cp) {
        0x00a0, 0x1680, 0x2000...0x200a, 0x2028, 0x2029, 0x202f, 0x205f, 0x3000, 0xfeff => true,
        else => false,
    };
}

fn escape_codepoint(
    out: *std.ArrayList(u8),
    arena: std.mem.Allocator,
    text: []const u8,
    start: usize,
    width: usize,
    cp: u21,
) !void {
    assert(width >= 1);
    if (start == 0 and width == 1 and is_ascii_alnum(text[start])) {
        return append_hex2(out, arena, text[start]);
    }
    if (width == 1) {
        const c = text[start];
        if (is_syntax_char(c)) {
            try out.append(arena, '\\');
            return out.append(arena, c);
        }
        if (control_escape(c)) |esc| {
            try out.append(arena, '\\');
            return out.append(arena, esc);
        }
        if (c == ' ' or is_other_punctuator(c)) return append_hex2(out, arena, c);
        return out.append(arena, c);
    }
    if (is_unicode_ws_or_line(cp) or (cp >= 0xd800 and cp <= 0xdfff)) {
        if (cp <= 0xff) return append_hex2(out, arena, @intCast(cp));
        return append_hex4(out, arena, cp);
    }
    return out.appendSlice(arena, text[start .. start + width]);
}

fn regexp_escape(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arg = if (args.len > 0) args[0] else Value.undef;
    if (!arg.is(.string)) {
        host.throw_error(.type_error, "RegExp.escape requires a string");
        return Value.undef;
    }
    const text = arg.as(value.String).bytes;
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const width = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        if (width == 1 or i + width > text.len) {
            escape_codepoint(&out, host.arena, text, i, 1, text[i]) catch return Value.undef;
            i += 1;
            continue;
        }
        const cp = std.unicode.utf8Decode(text[i .. i + width]) catch {
            escape_codepoint(&out, host.arena, text, i, 1, text[i]) catch return Value.undef;
            i += 1;
            continue;
        };
        escape_codepoint(&out, host.arena, text, i, width, cp) catch return Value.undef;
        i += width;
    }
    const s = value.new_string(host.heap, out.items) catch return Value.undef;
    return Value.ref(s);
}

pub fn build_regexp_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, regexp_data_key, Value.undef);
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

pub fn build_regexp(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&regexp_call));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&regexp_construct));
    try define_ctor_data(heap, o, "length", Value.num(2));
    const name = try value.new_string(heap, "RegExp");
    define_ctor_data(heap, o, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
    try o.set_named(heap, "escape", Value.from_native(&regexp_escape));
    gc.dup(Value.ref(proto));
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o));
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    return o;
}

pub fn register_regexp(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_regexp_proto(heap);
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_regexp(heap, proto);
    try host_iface.define_global(globals, heap, "RegExp", Value.ref(obj));
    gc.drop(heap, Value.ref(proto));
}

test "RegExp: minimal constructor behaves as an object on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(typeof RegExp)", "function" },
        .{ "String(typeof new RegExp())", "object" },
        .{ "String(RegExp() instanceof RegExp)", "true" },
        .{ "Object.prototype.toString.call(new RegExp())", "[object RegExp]" },
        .{
            "String((function(r){ return [1].some(function(){ return this === r; }, r); })" ++
                "(new RegExp()))",
            "true",
        },
        .{ "String([1].filter(function(){ return new RegExp(); }).length)", "1" },
        .{ "RegExp.escape('a+b/c')", "\\x61\\+b\\/c" },
        .{ "RegExp.escape('\\t\\n\\v\\f\\r')", "\\t\\n\\v\\f\\r" },
        .{
            "RegExp.escape(',-=<>#&!%:;@~\\'`\"')",
            "\\x2c\\x2d\\x3d\\x3c\\x3e\\x23\\x26\\x21" ++
                "\\x25\\x3a\\x3b\\x40\\x7e\\x27\\x60\\x22",
        },
        .{ "RegExp.escape('_hello')", "_hello" },
        .{ "var s='no'; try { RegExp.escape(1) } catch(e) { s=e.name } s", "TypeError" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
