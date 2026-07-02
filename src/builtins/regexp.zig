//! Minimal RegExp constructor and prototype surface.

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

const regexp_data_key = "\x00regexp";
const regexp_pattern_key = "\x00regexp_pattern";
const regexp_source_key = "\x00regexp_source";
const regexp_flags_key = "\x00regexp_flags";
const lower_hex = "0123456789abcdef";

fn throw_matcher_not_implemented(host: *Host) void {
    assert(host.pending_error.is(.undef));
    host.throw_error(.type_error, "RegExp matching is not implemented for this pattern");
}

fn throw_syntax_error(host: *Host, msg: []const u8) void {
    assert(host.pending_error.is(.undef));
    assert(msg.len > 0);
    assert(msg.len <= limits.source_bytes_max);
    const ctor = host.global("SyntaxError") orelse return;
    if (!ctor.is(.object)) return;
    const handler = value.object_call_handler(ctor.as(Object), &host.heap.atoms) orelse return;
    const msg_str = value.new_string(host.heap, msg) catch return;
    defer gc.drop(host.heap, Value.ref(msg_str));
    const args = [_]Value{Value.ref(msg_str)};
    const built = handler(@ptrCast(host), Value.undef, &args);
    if (built.is(.undef)) return;
    host.pending_error = built;
}

fn to_string_arg(host: *Host, v: Value) ?[]const u8 {
    assert(host.pending_error.is(.undef));
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    const s = abstract_ops.to_string(host, v) catch |e| {
        if (e == error.TypeError and host.pending_error.is(.undef))
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return null;
    };
    assert(s.is(.string));
    defer gc.drop(host.heap, s);
    const bytes = s.as(value.String).bytes;
    const copy = host.arena.dupe(u8, bytes) catch return null;
    assert(copy.len == bytes.len);
    return copy;
}

fn escape_source(host: *Host, raw: []const u8) ?[]const u8 {
    assert(raw.len <= limits.source_bytes_max);
    if (raw.len == 0) return "(?:)";
    assert(raw.len > 0);
    var out: std.ArrayList(u8) = .empty;
    for (raw) |c| {
        switch (c) {
            '/' => out.appendSlice(host.arena, "\\/") catch return null,
            '\n' => out.appendSlice(host.arena, "\\n") catch return null,
            '\r' => out.appendSlice(host.arena, "\\r") catch return null,
            else => out.append(host.arena, c) catch return null,
        }
        assert(out.items.len <= raw.len * 2);
    }
    assert(out.items.len >= raw.len);
    assert(out.items.len <= raw.len * 2);
    return out.items;
}

fn canonical_flags(host: *Host, raw: []const u8) ?[]const u8 {
    assert(raw.len <= limits.source_bytes_max);
    var seen: u8 = 0;
    for (raw) |c| {
        const bit: u8 = switch (c) {
            'd' => 1 << 0,
            'g' => 1 << 1,
            'i' => 1 << 2,
            'm' => 1 << 3,
            's' => 1 << 4,
            'u' => 1 << 5,
            'v' => 1 << 6,
            'y' => 1 << 7,
            else => {
                throw_syntax_error(host, "Invalid regular expression flags");
                return null;
            },
        };
        assert(bit & (bit - 1) == 0);
        if (seen & bit != 0) {
            throw_syntax_error(host, "Duplicate regular expression flag");
            return null;
        }
        assert(seen & bit == 0);
        assert(bit != 0);
        seen |= bit;
    }
    if ((seen & (1 << 5)) != 0 and (seen & (1 << 6)) != 0) {
        throw_syntax_error(host, "Invalid regular expression flags");
        return null;
    }
    var buf: [8]u8 = undefined;
    var n: usize = 0;
    for ("dgimsuvy") |c| {
        assert(n <= buf.len);
        const bit: u8 = switch (c) {
            'd' => 1 << 0,
            'g' => 1 << 1,
            'i' => 1 << 2,
            'm' => 1 << 3,
            's' => 1 << 4,
            'u' => 1 << 5,
            'v' => 1 << 6,
            'y' => 1 << 7,
            else => unreachable,
        };
        if (seen & bit != 0) {
            buf[n] = c;
            n += 1;
        }
    }
    assert(n <= buf.len);
    assert(n <= raw.len);
    assert(n == @popCount(seen));
    return host.arena.dupe(u8, buf[0..n]) catch null;
}

fn is_decimal(c: u8) bool {
    return c >= '0' and c <= '9';
}

fn literal_pattern(pattern: []const u8, flags: []const u8) bool {
    assert(flags.len <= 8);
    assert(pattern.len <= limits.source_bytes_max);
    if (flags.len != 0) return false;
    for (pattern) |c| {
        if (c == '\\' or is_syntax_char(c)) return false;
    }
    return true;
}

fn validate_pattern(host: *Host, pattern: []const u8, flags: []const u8) bool {
    assert(pattern.len <= limits.source_bytes_max);
    assert(flags.len <= 8);
    const unicode_mode = flag_has(flags, 'u') or flag_has(flags, 'v');
    var i: usize = 0;
    var escaped = false;
    while (i < pattern.len) : (i += 1) {
        const c = pattern[i];
        if (escaped) {
            escaped = false;
            continue;
        }
        if (c == '\\') {
            escaped = true;
            continue;
        }
        if (i + 2 < pattern.len and c == '(' and pattern[i + 1] == '?') {
            switch (pattern[i + 2]) {
                ':', '=', '!', '<' => {},
                else => {
                    var j = i + 2;
                    while (j < pattern.len and pattern[j] != ')') : (j += 1) {
                        assert(j >= i + 2);
                        assert(j < pattern.len);
                        if (pattern[j] == ':') {
                            throw_syntax_error(host, "Invalid regular expression modifiers");
                            return false;
                        }
                    }
                    i = j;
                    continue;
                },
            }
        }
        if (unicode_mode and i == 0) {
            if (c == '*' or c == '+' or c == '?' or (c == '{' and i + 1 < pattern.len and
                is_decimal(pattern[i + 1])))
            {
                throw_syntax_error(host, "Invalid regular expression quantifier");
                return false;
            }
        }
    }
    return true;
}

fn define_hidden_string(
    heap: *gc.Heap,
    obj: *Object,
    name: []const u8,
    bytes: []const u8,
) gc.Error!void {
    assert(name.len > 0);
    assert(bytes.len <= limits.source_bytes_max);
    const s = try value.new_string(heap, bytes);
    defer gc.drop(heap, Value.ref(s));
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(Value.ref(s));
    value.define(heap, obj, key, Value.ref(s), value.attr_configurable) catch |e| {
        gc.drop(heap, Value.ref(s));
        return e;
    };
    const stored = obj.get_named(&heap.atoms, name);
    assert(stored.is(.string));
    assert(stored.as(value.String).bytes.len == bytes.len);
}

fn regexp_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    const host: *Host = @ptrCast(@alignCast(ctx));
    const heap = host.heap;
    const raw_pattern = if (common.arg_at(args, 0).is(.undef))
        ""
    else
        to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    const raw_flags = if (common.arg_at(args, 1).is(.undef))
        ""
    else
        to_string_arg(host, common.arg_at(args, 1)) orelse return Value.undef;
    if (raw_pattern.len > limits.source_bytes_max or raw_flags.len > limits.source_bytes_max) {
        host.throw_error(.type_error, "RegExp input exceeds implementation limit");
        return Value.undef;
    }
    assert(raw_pattern.len <= limits.source_bytes_max);
    assert(raw_flags.len <= limits.source_bytes_max);
    const source = escape_source(host, raw_pattern) orelse return Value.undef;
    const flags = canonical_flags(host, raw_flags) orelse return Value.undef;
    assert(source.len <= limits.source_bytes_max * 2);
    assert(flags.len <= 8);
    if (!validate_pattern(host, raw_pattern, flags)) return Value.undef;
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
    define_hidden_string(heap, obj, regexp_pattern_key, raw_pattern) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    define_hidden_string(heap, obj, regexp_source_key, source) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    define_hidden_string(heap, obj, regexp_flags_key, flags) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    const stored_pattern = obj.get_named(&heap.atoms, regexp_pattern_key).as(value.String).bytes;
    assert(stored_pattern.len == raw_pattern.len);
    assert(obj.get_named(&heap.atoms, regexp_source_key).as(value.String).bytes.len == source.len);
    assert(obj.get_named(&heap.atoms, regexp_flags_key).as(value.String).bytes.len == flags.len);
    return Value.ref(obj);
}

fn regexp_call(ctx: *anyopaque, this: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    return regexp_construct(ctx, this, args);
}

fn append_hex2(out: *std.ArrayList(u8), arena: std.mem.Allocator, c: u8) !void {
    const before = out.items.len;
    assert((c >> 4) < lower_hex.len);
    assert((c & 0x0f) < lower_hex.len);
    try out.appendSlice(arena, "\\x");
    try out.append(arena, lower_hex[c >> 4]);
    try out.append(arena, lower_hex[c & 0x0f]);
    assert(out.items.len == before + 4);
}

fn append_hex4(out: *std.ArrayList(u8), arena: std.mem.Allocator, cp: u21) !void {
    assert(cp <= 0xffff);
    const before = out.items.len;
    try out.appendSlice(arena, "\\u");
    try out.append(arena, lower_hex[@as(u4, @intCast((cp >> 12) & 0x0f))]);
    try out.append(arena, lower_hex[@as(u4, @intCast((cp >> 8) & 0x0f))]);
    try out.append(arena, lower_hex[@as(u4, @intCast((cp >> 4) & 0x0f))]);
    try out.append(arena, lower_hex[@as(u4, @intCast(cp & 0x0f))]);
    assert(out.items.len == before + 6);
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
    assert(width <= 4);
    assert(start < text.len);
    assert(start + width <= text.len);
    assert(cp <= 0x10ffff);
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
    assert(args.len <= limits.call_args_max);
    const arg = if (args.len > 0) args[0] else Value.undef;
    if (!arg.is(.string)) {
        host.throw_error(.type_error, "RegExp.escape requires a string");
        return Value.undef;
    }
    const text = arg.as(value.String).bytes;
    if (text.len > limits.source_bytes_max) {
        host.throw_error(.type_error, "RegExp.escape input exceeds implementation limit");
        return Value.undef;
    }
    assert(text.len <= limits.source_bytes_max);
    var out: std.ArrayList(u8) = .empty;
    var i: usize = 0;
    while (i < text.len) {
        const width = std.unicode.utf8ByteSequenceLength(text[i]) catch 1;
        assert(width >= 1);
        assert(width <= 4);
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
    assert(out.items.len <= text.len * 6);
    const s = value.new_string(host.heap, out.items) catch return Value.undef;
    return Value.ref(s);
}

fn regexp_string_slot(host: *Host, this: Value, key: []const u8) ?Value {
    assert(key.len > 0);
    if (!this.is(.object)) {
        host.throw_error(.type_error, "RegExp method called on non-object");
        return null;
    }
    const out = this.as(Object).get_named(&host.heap.atoms, key);
    if (!out.is(.string)) {
        host.throw_error(.type_error, "RegExp method called on incompatible receiver");
        return null;
    }
    gc.dup(out);
    return out;
}

pub fn pattern_bytes(host: *Host, re: Value) ?[]const u8 {
    assert(host.pending_error.is(.undef));
    if (!re.is(.object)) return null;
    const obj = re.as(Object);
    const pattern = obj.get_named(&host.heap.atoms, regexp_pattern_key);
    const flags = obj.get_named(&host.heap.atoms, regexp_flags_key);
    if (!pattern.is(.string) or !flags.is(.string)) return null;
    const pattern_bytes_out = pattern.as(value.String).bytes;
    const flags_bytes = flags.as(value.String).bytes;
    assert(pattern_bytes_out.len <= limits.source_bytes_max);
    assert(flags_bytes.len <= 8);
    if (!literal_pattern(pattern_bytes_out, flags_bytes)) {
        throw_matcher_not_implemented(host);
        return null;
    }
    return pattern_bytes_out;
}

fn flag_has(flags: []const u8, c: u8) bool {
    assert(flags.len <= 8);
    assert(c != 0);
    return std.mem.indexOfScalar(u8, flags, c) != null;
}

fn regexp_source_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const out = regexp_string_slot(host, this, regexp_source_key) orelse Value.undef;
    return out;
}

fn flag_get(ctx: *anyopaque, this: Value, c: u8) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(c != 0);
    const flags_v = regexp_string_slot(host, this, regexp_flags_key) orelse return Value.undef;
    defer gc.drop(host.heap, flags_v);
    assert(flags_v.as(value.String).bytes.len <= 8);
    return Value.from_bool(flag_has(flags_v.as(value.String).bytes, c));
}

fn regexp_global_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 'g');
}
fn regexp_ignore_case_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 'i');
}
fn regexp_multiline_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 'm');
}
fn regexp_dot_all_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 's');
}
fn regexp_unicode_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 'u');
}
fn regexp_unicode_sets_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 'v');
}
fn regexp_sticky_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 'y');
}
fn regexp_has_indices_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    return flag_get(ctx, this, 'd');
}

fn get_named_property(host: *Host, this: Value, name: []const u8) ?Value {
    assert(name.len > 0);
    const atom = host.heap.atoms.lookup(name) orelse return null;
    return host.get_property(this, atom) catch null;
}

fn regexp_flags_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(host.pending_error.is(.undef));
    if (!this.is(.object)) {
        host.throw_error(.type_error, "RegExp.prototype.flags called on non-object");
        return Value.undef;
    }
    var buf: [8]u8 = undefined;
    var n: usize = 0;
    const names = [_]struct { []const u8, u8 }{
        .{ "hasIndices", 'd' },
        .{ "global", 'g' },
        .{ "ignoreCase", 'i' },
        .{ "multiline", 'm' },
        .{ "dotAll", 's' },
        .{ "unicode", 'u' },
        .{ "unicodeSets", 'v' },
        .{ "sticky", 'y' },
    };
    for (names) |entry| {
        const v = get_named_property(host, this, entry[0]) orelse return Value.undef;
        const yes = v.is_truthy();
        gc.drop(host.heap, v);
        if (yes) {
            assert(n < buf.len);
            buf[n] = entry[1];
            n += 1;
        }
    }
    assert(n <= buf.len);
    const s = value.new_string(host.heap, buf[0..n]) catch return Value.undef;
    assert(s.bytes.len == n);
    assert(s.bytes.len <= buf.len);
    return Value.ref(s);
}

fn regexp_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(host.pending_error.is(.undef));
    const source = get_named_property(host, this, "source") orelse return Value.undef;
    defer gc.drop(host.heap, source);
    const flags = get_named_property(host, this, "flags") orelse return Value.undef;
    defer gc.drop(host.heap, flags);
    const source_s = to_string_arg(host, source) orelse return Value.undef;
    const flags_s = to_string_arg(host, flags) orelse return Value.undef;
    const out = std.fmt.allocPrint(
        host.arena,
        "/{s}/{s}",
        .{ source_s, flags_s },
    ) catch return Value.undef;
    assert(out.len >= 2);
    assert(out.len == source_s.len + flags_s.len + 2);
    assert(out[0] == '/');
    assert(out[source_s.len + 1] == '/');
    const s = value.new_string(host.heap, out) catch return Value.undef;
    return Value.ref(s);
}

fn regexp_test(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const pattern = regexp_string_slot(host, this, regexp_pattern_key) orelse return Value.undef;
    defer gc.drop(host.heap, pattern);
    const flags = regexp_string_slot(host, this, regexp_flags_key) orelse return Value.undef;
    defer gc.drop(host.heap, flags);
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    const pat = pattern.as(value.String).bytes;
    const flag_bytes = flags.as(value.String).bytes;
    assert(pat.len <= limits.source_bytes_max);
    assert(flag_bytes.len <= 8);
    if (!literal_pattern(pat, flag_bytes)) {
        throw_matcher_not_implemented(host);
        return Value.undef;
    }
    return Value.from_bool(pat.len == 0 or std.mem.indexOf(u8, input, pat) != null);
}

fn regexp_exec(ctx: *anyopaque, this: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    const matched = regexp_test(ctx, this, args);
    if (!matched.is(.boolean)) return Value.undef;
    if (!matched.as_bool()) return Value.nul;
    const host: *Host = @ptrCast(@alignCast(ctx));
    const pattern = regexp_string_slot(host, this, regexp_pattern_key) orelse return Value.undef;
    defer gc.drop(host.heap, pattern);
    gc.dup(pattern);
    const items = host.heap.gpa.alloc(Value, 1) catch {
        gc.drop(host.heap, pattern);
        return Value.undef;
    };
    items[0] = pattern;
    const arr = value.new_array(host.heap, items) catch {
        gc.drop(host.heap, pattern);
        host.heap.gpa.free(items);
        return Value.undef;
    };
    assert(arr.items.len == 1);
    assert(arr.items[0].is(.string));
    return Value.ref(arr);
}

fn define_accessor(heap: *gc.Heap, obj: *Object, name: []const u8, get: Value) gc.Error!void {
    assert(name.len > 0);
    assert(get.is(.native));
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(get);
    gc.dup(Value.undef);
    const acc = value.new_accessor(heap, get, Value.undef) catch |e| {
        gc.drop(heap, get);
        gc.drop(heap, Value.undef);
        return e;
    };
    value.define(
        heap,
        obj,
        key,
        Value.ref(acc),
        value.attr_accessor | value.attr_configurable,
    ) catch |e| {
        gc.drop(heap, Value.ref(acc));
        return e;
    };
    assert(obj.shape.find_slot(key) != null);
}

pub fn build_regexp_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "exec", Value.from_native(&regexp_exec));
    try p.set_named(heap, "test", Value.from_native(&regexp_test));
    try p.set_named(heap, "toString", Value.from_native(&regexp_to_string));
    try define_accessor(heap, p, "source", Value.from_native(&regexp_source_get));
    try define_accessor(heap, p, "flags", Value.from_native(&regexp_flags_get));
    try define_accessor(heap, p, "global", Value.from_native(&regexp_global_get));
    try define_accessor(heap, p, "ignoreCase", Value.from_native(&regexp_ignore_case_get));
    try define_accessor(heap, p, "multiline", Value.from_native(&regexp_multiline_get));
    try define_accessor(heap, p, "dotAll", Value.from_native(&regexp_dot_all_get));
    try define_accessor(heap, p, "unicode", Value.from_native(&regexp_unicode_get));
    try define_accessor(heap, p, "unicodeSets", Value.from_native(&regexp_unicode_sets_get));
    try define_accessor(heap, p, "sticky", Value.from_native(&regexp_sticky_get));
    try define_accessor(heap, p, "hasIndices", Value.from_native(&regexp_has_indices_get));
    assert(p.shape.prop_count == 13);
    return p;
}

fn define_ctor_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    assert(name.len > 0);
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
    assert(obj.shape.find_slot(key) != null);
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
    assert(proto.get_named(&heap.atoms, "constructor").is(.object));
    assert(o.shape.prop_count == 6);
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
        .{ "String(RegExp('ab').test('xxabyy'))", "true" },
        .{ "String(RegExp('ab').exec('xxabyy')[0])", "ab" },
        .{ "var s='no'; try { RegExp('a+b').test('xa+bx') } catch(e) { s=e.name } s", "TypeError" },
        .{
            "var s='no'; try { 'xa+bx'.search(RegExp('a+b')) }" ++
                " catch(e) { s=e.name } s",
            "TypeError",
        },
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
