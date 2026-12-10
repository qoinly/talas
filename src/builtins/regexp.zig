//! The RegExp constructor and prototype surface. A pattern is parsed and
//! compiled ONCE at construction (a SyntaxError surfaces there, per spec) into a
//! flat NFA program cached on the instance in a hidden byte-buffer slot;
//! test/exec run it through the Pike VM in src/regexp.zig.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");
const abstract_ops = @import("../abstract_ops.zig");
const regexp = @import("../regexp.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const regexp_data_key = "\x00regexp";
const regexp_pattern_key = "\x00regexp_pattern";
const regexp_source_key = "\x00regexp_source";
const regexp_flags_key = "\x00regexp_flags";
pub const regexp_intrinsic_key = "\x00RegExp";
const lower_hex = "0123456789abcdef";

fn throw_syntax_error(host: *Host, msg: []const u8) void {
    assert(!host.pending_set);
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
    host.stage_error(built);
}

fn to_string_arg(host: *Host, v: Value) ?[]const u8 {
    // A string borrows its own bytes (every caller holds `v` while it uses them): a
    // multi-megabyte input needs no scratch copy.
    if (v.is(.string)) return v.as(value.String).bytes;
    assert(!host.pending_set);
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    const s = abstract_ops.to_string(host, v) catch |e| {
        if (e == error.TypeError and !host.pending_set)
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

/// Parse and compile `pattern`, attach the serialized program to `obj` in the
/// hidden non-enumerable data slot, and give the instance its writable
/// lastIndex. False (with the SyntaxError staged) when the pattern is rejected.
fn compile_and_attach(host: *Host, obj: *Object, pattern: []const u8, flags: []const u8) bool {
    assert(pattern.len <= limits.source_bytes_max);
    assert(flags.len <= 8);
    if (pattern.len > limits.regexp_pattern_max) {
        throw_syntax_error(host, "Regular expression too large");
        return false;
    }
    const parse_flags = regexp.flags_from_bytes(flags);
    const prog_bytes = compile_pattern(host, pattern, parse_flags) orelse return false;
    // The one FULL validation of the program's instructions, as a real runtime
    // check: every later exec re-reads the buffer through the header-only view.
    if (regexp.view(prog_bytes) == null) {
        throw_syntax_error(host, "Invalid regular expression");
        return false;
    }
    const heap = host.heap;
    const buffer = value.new_byte_buffer(heap, prog_bytes.len) catch return false;
    @memcpy(buffer.bytes, prog_bytes);
    const data_key = heap.atoms.intern(heap.gpa, regexp_data_key) catch {
        gc.drop(heap, Value.ref(buffer));
        return false;
    };
    value.define(heap, obj, data_key, Value.ref(buffer), 0) catch {
        gc.drop(heap, Value.ref(buffer));
        return false;
    };
    const last_index_key = heap.atoms.intern(heap.gpa, "lastIndex") catch return false;
    value.define(heap, obj, last_index_key, Value.num(0), value.attr_writable) catch return false;
    assert(obj.get_named(&heap.atoms, regexp_data_key).is(.byte_buffer));
    assert(obj.get_named(&heap.atoms, "lastIndex").is(.number));
    return true;
}

fn compile_pattern(host: *Host, pattern: []const u8, flags: regexp.Flags) ?[]const u8 {
    assert(pattern.len <= limits.regexp_pattern_max);
    const bytes = parse_and_compile(host.arena, pattern, flags) catch |e| {
        switch (e) {
            error.OutOfMemory => {},
            error.Syntax => throw_syntax_error(host, "Invalid regular expression"),
            error.Unsupported => throw_syntax_error(
                host,
                "Unsupported regular expression construct",
            ),
            error.TooLarge => throw_syntax_error(host, "Regular expression too large"),
        }
        return null;
    };
    assert(bytes.len >= regexp.prog_header_bytes);
    return bytes;
}

fn parse_and_compile(
    arena: std.mem.Allocator,
    pattern: []const u8,
    flags: regexp.Flags,
) regexp.Error![]const u8 {
    assert(pattern.len <= limits.regexp_pattern_max);
    const parsed = try regexp.parse(arena, pattern, flags);
    assert(parsed.nodes.len >= 1);
    return try regexp.compile(arena, &parsed);
}

/// The compiled program cached on a RegExp instance, or null when `re` is not
/// one (a foreign receiver). The header-only view suffices here: the buffer was
/// fully validated at construction and its hidden slot is non-writable.
fn compiled_program(host: *Host, re: *const Object) ?regexp.Program {
    const data = re.get_named(&host.heap.atoms, regexp_data_key);
    if (!data.is(.byte_buffer)) return null;
    return regexp.view_header(data.as(value.ByteBuffer).bytes);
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

const SourceArgs = struct { pattern: []const u8, flags: []const u8 };

/// The (pattern, flags) pair for construction. An existing RegExp argument
/// contributes its own pattern (and, absent an explicit override, its flags);
/// anything else coerces through ToString, with undefined reading as "".
fn construct_args(host: *Host, args: []const Value) ?SourceArgs {
    assert(args.len <= limits.call_args_max);
    const pattern_arg = common.arg_at(args, 0);
    const flags_arg = common.arg_at(args, 1);
    if (pattern_arg.is(.object)) {
        const other = pattern_arg.as(Object);
        const pattern = other.get_named(&host.heap.atoms, regexp_pattern_key);
        if (pattern.is(.string)) {
            const own_flags = other.get_named(&host.heap.atoms, regexp_flags_key);
            assert(pattern.as(value.String).bytes.len <= limits.source_bytes_max);
            const pattern_copy =
                host.arena.dupe(u8, pattern.as(value.String).bytes) catch return null;
            const flags_copy = if (!flags_arg.is(.undef))
                to_string_arg(host, flags_arg) orelse return null
            else if (own_flags.is(.string))
                host.arena.dupe(u8, own_flags.as(value.String).bytes) catch return null
            else
                "";
            return .{ .pattern = pattern_copy, .flags = flags_copy };
        }
    }
    const pattern = if (pattern_arg.is(.undef))
        ""
    else
        to_string_arg(host, pattern_arg) orelse return null;
    const flags = if (flags_arg.is(.undef))
        ""
    else
        to_string_arg(host, flags_arg) orelse return null;
    return .{ .pattern = pattern, .flags = flags };
}

fn regexp_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    const host: *Host = @ptrCast(@alignCast(ctx));
    const heap = host.heap;
    const src = construct_args(host, args) orelse return Value.undef;
    if (src.pattern.len > limits.source_bytes_max or src.flags.len > limits.source_bytes_max) {
        host.throw_error(.type_error, "RegExp input exceeds implementation limit");
        return Value.undef;
    }
    assert(src.pattern.len <= limits.source_bytes_max);
    assert(src.flags.len <= limits.source_bytes_max);
    const source = escape_source(host, src.pattern) orelse return Value.undef;
    const flags = canonical_flags(host, src.flags) orelse return Value.undef;
    assert(source.len <= limits.source_bytes_max * 2);
    assert(flags.len <= 8);
    const obj = value.new_object(heap) catch return Value.undef;
    if (host.globals.get(regexp_intrinsic_key) orelse host.globals.get("RegExp")) |ctor| {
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
    define_hidden_string(heap, obj, regexp_pattern_key, src.pattern) catch {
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
    if (!compile_and_attach(host, obj, src.pattern, flags)) {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    }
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
    assert(!host.pending_set);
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
    assert(!host.pending_set);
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

/// The outcome of one driver run: fail = a JS error is staged (the native
/// returns undefined), none = no match, hit = the capture slots (arena bytes).
pub const RunStatus = union(enum) { fail, none, hit: []const u32 };

const Compiled = struct { prog: regexp.Program, flags: regexp.Flags };

fn compiled_of(host: *Host, re: *const Object) ?Compiled {
    const prog = compiled_program(host, re) orelse return null;
    const flags_v = re.get_named(&host.heap.atoms, regexp_flags_key);
    if (!flags_v.is(.string)) return null;
    assert(flags_v.as(value.String).bytes.len <= 8);
    return .{ .prog = prog, .flags = regexp.flags_from_bytes(flags_v.as(value.String).bytes) };
}

/// Whether `v` carries a compiled pattern (the IsRegExp test the String
/// methods use to pick their fast path).
pub fn is_regexp(host: *Host, v: Value) bool {
    if (!v.is(.object)) return false;
    return compiled_of(host, v.as(Object)) != null;
}

fn throw_incompatible(host: *Host) RunStatus {
    assert(!host.pending_set);
    host.throw_error(.type_error, "RegExp method called on incompatible receiver");
    return .fail;
}

/// Run `re` against `input` from `start` with no lastIndex read or write (the
/// @@search protocol: observable lastIndex stays untouched). Sticky still
/// anchors at `start`.
pub fn run_at(host: *Host, re: *Object, input: []const u8, start: u32) RunStatus {
    assert(start <= input.len);
    const c = compiled_of(host, re) orelse return throw_incompatible(host);
    return run_prog(host, &c.prog, c.flags.sticky, input, start, null);
}

/// Like run_at but never anchored, whatever the pattern's own flags: the @@split
/// stepper, where "the next separator at or after q" replaces the spec's
/// one-position-at-a-time sticky loop with an identical outcome.
fn run_search(
    host: *Host,
    re: *Object,
    input: []const u8,
    start: u32,
    scratch: ?[]u32,
) RunStatus {
    assert(start <= input.len);
    const c = compiled_of(host, re) orelse return throw_incompatible(host);
    return run_prog(host, &c.prog, false, input, start, scratch);
}

/// RegExpBuiltinExec's shared driver: read lastIndex under g/y, run the Pike VM
/// from there (sticky anchors it), and write lastIndex back - the match end on a
/// hit, zero on a miss. `scratch` (sized by regexp.scratch_words) lets a global
/// loop reuse one slab across its runs.
pub fn run_compiled(host: *Host, re: *Object, input: []const u8, scratch: ?[]u32) RunStatus {
    assert(!host.pending_set);
    const c = compiled_of(host, re) orelse return throw_incompatible(host);
    const track = c.flags.global or c.flags.sticky;
    var start: u32 = 0;
    if (track) {
        const raw = value.to_number(re.get_named(&host.heap.atoms, "lastIndex"));
        if (raw > @as(f64, @floatFromInt(input.len))) {
            set_last_index(host, re, 0);
            return .none;
        }
        if (raw > 0) start = @intFromFloat(raw);
    }
    assert(start <= input.len);
    const outcome = run_prog(host, &c.prog, c.flags.sticky, input, start, scratch);
    switch (outcome) {
        .fail => {},
        .none => if (track) set_last_index(host, re, 0),
        .hit => |caps| if (track) set_last_index(host, re, @floatFromInt(caps[1])),
    }
    return outcome;
}

fn run_prog(
    host: *Host,
    prog: *const regexp.Program,
    sticky: bool,
    input: []const u8,
    start: u32,
    scratch: ?[]u32,
) RunStatus {
    assert(start <= input.len);
    const caps = host.arena.alloc(u32, prog.nsave) catch return .fail;
    const matched = regexp.run(
        host.heap.gpa,
        prog,
        input,
        start,
        sticky,
        caps,
        scratch,
    ) catch |e| {
        switch (e) {
            error.OutOfMemory => {},
            error.InputTooLarge => host.throw_error(
                .range_error,
                "RegExp input exceeds implementation limit",
            ),
            error.Budget => host.throw_error(.range_error, "RegExp match too complex"),
        }
        return .fail;
    };
    if (!matched) return .none;
    assert(caps[0] != regexp.cap_none);
    assert(caps[1] <= input.len);
    return .{ .hit = caps };
}

/// One matcher slab for a global loop over `re`, freed by the caller (gpa, so a
/// re-entrant callback in the loop body cannot alias it).
fn loop_scratch(host: *Host, c: *const Compiled) ?[]u32 {
    const words = regexp.scratch_words(&c.prog);
    assert(words > 0);
    return host.heap.gpa.alloc(u32, words) catch null;
}

fn set_last_index(host: *Host, re: *Object, n: f64) void {
    assert(n >= 0);
    const key = host.heap.atoms.intern(host.heap.gpa, "lastIndex") catch return;
    // The slot exists on every constructed RegExp, so this writes in place; the
    // add path only runs for a foreign receiver and may silently stay stale.
    re.set(host.heap, key, Value.num(n)) catch {};
}

/// The exec result: [whole, group1, ...] plus index/input/groups, per spec. An
/// unmatched group reads undefined.
fn build_match_array(host: *Host, input: []const u8, caps: []const u32) Value {
    const heap = host.heap;
    const count = caps.len / 2;
    assert(count >= 1);
    assert(count <= limits.regexp_group_max + 1);
    const items = heap.gpa.alloc(Value, count) catch return Value.undef;
    var built: u32 = 0;
    for (0..count) |i| {
        const s = caps[2 * i];
        const e = caps[2 * i + 1];
        if (s == regexp.cap_none or e == regexp.cap_none) {
            items[i] = Value.undef;
            continue;
        }
        assert(s <= e);
        assert(e <= input.len);
        const str = value.new_string(heap, input[s..e]) catch {
            unwind_items(heap, items, built);
            return Value.undef;
        };
        items[i] = Value.ref(str);
        built = @intCast(i + 1);
    }
    const arr = value.new_array(heap, items) catch {
        unwind_items(heap, items, built);
        return Value.undef;
    };
    match_array_props(host, arr, input, caps[0]) catch {
        gc.drop(heap, Value.ref(arr));
        return Value.undef;
    };
    return Value.ref(arr);
}

fn unwind_items(heap: *gc.Heap, items: []Value, built: u32) void {
    assert(built <= items.len);
    var j: u32 = 0;
    while (j < built) : (j += 1) gc.drop(heap, items[j]);
    heap.gpa.free(items);
}

fn match_array_props(host: *Host, arr: *value.Array, input: []const u8, index: u32) gc.Error!void {
    assert(index <= input.len);
    const heap = host.heap;
    const props = try value.array_props(heap, arr);
    try props.set_named(heap, "index", Value.num(@floatFromInt(index)));
    const input_str = try value.new_string(heap, input);
    props.set_named(heap, "input", Value.ref(input_str)) catch |e| {
        gc.drop(heap, Value.ref(input_str));
        return e;
    };
    try props.set_named(heap, "groups", Value.undef);
    assert(props.get_named(&heap.atoms, "index").is(.number));
}

/// The object receiver for a RegExp.prototype method, or null with the
/// TypeError staged.
fn this_regexp(host: *Host, this: Value) ?*Object {
    assert(!host.pending_set);
    if (!this.is(.object)) {
        host.throw_error(.type_error, "RegExp method called on non-object");
        return null;
    }
    return this.as(Object);
}

fn regexp_test(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const re = this_regexp(host, this) orelse return Value.undef;
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    return switch (run_compiled(host, re, input, null)) {
        .fail => Value.undef,
        .none => Value.from_bool(false),
        .hit => Value.from_bool(true),
    };
}

fn regexp_exec(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const re = this_regexp(host, this) orelse return Value.undef;
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    return switch (run_compiled(host, re, input, null)) {
        .fail => Value.undef,
        .none => Value.nul,
        .hit => |caps| build_match_array(host, input, caps),
    };
}

/// Construct a RegExp instance from a String-method pattern argument (the
/// "new RegExp(arg)" fallback when the argument is not already one). The
/// returned Value is OWNED; null means an error is staged (or OOM).
pub fn construct_for(host: *Host, pattern_arg: Value) ?Value {
    assert(!host.pending_set);
    const args = [_]Value{pattern_arg};
    const built = regexp_construct(@ptrCast(host), Value.undef, &args);
    if (built.is(.undef)) return null;
    assert(built.is(.object));
    return built;
}

/// One byte past the code point at `at`: the empty-match advance of the global
/// loops. Stepping a whole UTF-8 sequence (not one spec code unit) keeps the
/// byte-oriented scan off mid-sequence positions.
fn advance_index(input: []const u8, at: u32) u32 {
    assert(at < input.len);
    const width = std.unicode.utf8ByteSequenceLength(input[at]) catch 1;
    assert(width >= 1);
    assert(width <= 4);
    const next = at + @min(width, @as(u32, @intCast(input.len - at)));
    assert(next > at);
    return next;
}

/// String.prototype.match with a non-global regexp: one exec. With g: collect
/// every matched substring from lastIndex 0, advancing over empty matches, into
/// an array (null when there is none), per the @@match algorithm. Iterations and
/// the result are hard-capped, so a hostile pattern cannot loop or grow
/// unboundedly.
pub fn match_impl(host: *Host, re: *Object, input: []const u8) Value {
    const c = compiled_of(host, re) orelse {
        _ = throw_incompatible(host);
        return Value.undef;
    };
    if (!c.flags.global) {
        return switch (run_compiled(host, re, input, null)) {
            .fail => Value.undef,
            .none => Value.nul,
            .hit => |caps| build_match_array(host, input, caps),
        };
    }
    const heap = host.heap;
    set_last_index(host, re, 0);
    const scratch = loop_scratch(host, &c) orelse return Value.undef;
    defer heap.gpa.free(scratch);
    var items: std.ArrayList(Value) = .empty;
    var rounds: u32 = 0;
    while (rounds <= input.len and items.items.len < limits.array_len_max) : (rounds += 1) {
        const caps = switch (run_compiled(host, re, input, scratch)) {
            .fail => {
                unwind_list(heap, &items);
                return Value.undef;
            },
            .none => break,
            .hit => |caps| caps,
        };
        assert(caps[1] >= caps[0]);
        const piece = value.new_string(heap, input[caps[0]..caps[1]]) catch {
            unwind_list(heap, &items);
            return Value.undef;
        };
        items.append(heap.gpa, Value.ref(piece)) catch {
            gc.drop(heap, Value.ref(piece));
            unwind_list(heap, &items);
            return Value.undef;
        };
        if (caps[1] == caps[0]) {
            if (caps[1] >= input.len) break;
            set_last_index(host, re, @floatFromInt(advance_index(input, caps[1])));
        }
    }
    assert(rounds <= input.len + 1);
    if (items.items.len == 0) {
        items.deinit(heap.gpa);
        return Value.nul;
    }
    const owned = items.toOwnedSlice(heap.gpa) catch {
        unwind_list(heap, &items);
        return Value.undef;
    };
    const arr = value.new_array(heap, owned) catch {
        unwind_items(heap, owned, @intCast(owned.len));
        return Value.undef;
    };
    return Value.ref(arr);
}

fn unwind_list(heap: *gc.Heap, items: *std.ArrayList(Value)) void {
    assert(items.items.len <= limits.array_len_max);
    for (items.items) |v| gc.drop(heap, v);
    items.deinit(heap.gpa);
}

/// String.prototype.search: match from 0 with lastIndex untouched; the match
/// index or -1.
pub fn search_impl(host: *Host, re: *Object, input: []const u8) Value {
    assert(!host.pending_set);
    return switch (run_at(host, re, input, 0)) {
        .fail => Value.undef,
        .none => Value.num(-1),
        .hit => |caps| Value.num(@floatFromInt(caps[0])),
    };
}

/// Drain `items` into a fresh array (the list is emptied either way; on failure
/// its values are dropped and undefined returned).
fn list_to_array(heap: *gc.Heap, items: *std.ArrayList(Value)) Value {
    assert(items.items.len <= limits.array_len_max);
    const owned = items.toOwnedSlice(heap.gpa) catch {
        unwind_list(heap, items);
        return Value.undef;
    };
    assert(items.items.len == 0);
    const arr = value.new_array(heap, owned) catch {
        unwind_items(heap, owned, @intCast(owned.len));
        return Value.undef;
    };
    return Value.ref(arr);
}

fn append_owned(host: *Host, items: *std.ArrayList(Value), v: Value) bool {
    assert(items.items.len < limits.array_len_max);
    items.append(host.heap.gpa, v) catch {
        gc.drop(host.heap, v);
        unwind_list(host.heap, items);
        return false;
    };
    return true;
}

fn append_slice_string(host: *Host, items: *std.ArrayList(Value), bytes: []const u8) bool {
    assert(items.items.len < limits.array_len_max);
    const s = value.new_string(host.heap, bytes) catch {
        unwind_list(host.heap, items);
        return false;
    };
    return append_owned(host, items, Value.ref(s));
}

/// String.prototype.split with a regexp separator, per the @@split algorithm:
/// each separator match splices a piece plus every capture into the result. The
/// scan advances q past degenerate matches, so iterations are bounded by the
/// input length; the result is capped by `limit` and the engine array cap.
pub fn split_impl(host: *Host, re: *Object, input: []const u8, limit: u32) Value {
    assert(limit <= limits.array_len_max);
    const heap = host.heap;
    var items: std.ArrayList(Value) = .empty;
    if (limit == 0) return list_to_array(heap, &items);
    if (input.len == 0) {
        switch (run_search(host, re, input, 0, null)) {
            .fail => return Value.undef,
            .hit => {},
            .none => if (!append_slice_string(host, &items, "")) return Value.undef,
        }
        return list_to_array(heap, &items);
    }
    const c = compiled_of(host, re) orelse {
        _ = throw_incompatible(host);
        return Value.undef;
    };
    const scratch = loop_scratch(host, &c) orelse return Value.undef;
    defer heap.gpa.free(scratch);
    var piece_start: u32 = 0;
    var q: u32 = 0;
    var rounds: u32 = 0;
    while (q < input.len) {
        if (rounds >= 2 * input.len + 4) break; // structurally unreachable; a real stop
        rounds += 1;
        const caps = switch (run_search(host, re, input, q, scratch)) {
            .fail => {
                unwind_list(heap, &items);
                return Value.undef;
            },
            .none => break,
            .hit => |caps| caps,
        };
        assert(caps[0] >= q);
        assert(caps[1] <= input.len);
        if (caps[1] == piece_start) {
            q = caps[0] + 1; // a degenerate separator right at the piece start splits nothing
            continue;
        }
        if (!append_slice_string(host, &items, input[piece_start..caps[0]])) return Value.undef;
        if (items.items.len >= limit) return list_to_array(heap, &items);
        var group: u32 = 1;
        while (2 * group + 1 < caps.len) : (group += 1) {
            const s = caps[2 * group];
            const e = caps[2 * group + 1];
            if (s == regexp.cap_none or e == regexp.cap_none) {
                if (!append_owned(host, &items, Value.undef)) return Value.undef;
            } else {
                if (!append_slice_string(host, &items, input[s..e])) return Value.undef;
            }
            if (items.items.len >= limit) return list_to_array(heap, &items);
        }
        piece_start = caps[1];
        q = if (caps[1] > caps[0]) caps[1] else caps[0] + 1;
    }
    assert(piece_start <= input.len);
    if (!append_slice_string(host, &items, input[piece_start..])) return Value.undef;
    return list_to_array(heap, &items);
}

/// GetSubstitution: expand $$ $& $` $' and $n / $nn into `buf`. A dollar form
/// that names no group (or $<, with named groups unsupported) copies literally.
fn append_substitution(
    host: *Host,
    buf: *std.ArrayList(u8),
    input: []const u8,
    caps: []const u32,
    repl: []const u8,
) error{ OutOfMemory, StringTooLong }!void {
    assert(caps.len >= 2);
    assert(caps[1] <= input.len);
    const group_count: u32 = @intCast(caps.len / 2 - 1);
    var i: u32 = 0;
    while (i < repl.len) {
        const c = repl[i];
        if (c != '$' or i + 1 >= repl.len) {
            try buf.append(host.heap.gpa, c);
            i += 1;
            continue;
        }
        const next = repl[i + 1];
        switch (next) {
            '$' => {
                try buf.append(host.heap.gpa, '$');
                i += 2;
            },
            '&' => {
                try common.append_capped(host, buf, input[caps[0]..caps[1]]);
                i += 2;
            },
            '`' => {
                try common.append_capped(host, buf, input[0..caps[0]]);
                i += 2;
            },
            '\'' => {
                try common.append_capped(host, buf, input[caps[1]..]);
                i += 2;
            },
            '0'...'9' => {
                var n: u32 = next - '0';
                var used: u32 = 2;
                if (i + 2 < repl.len and repl[i + 2] >= '0' and repl[i + 2] <= '9') {
                    const two = n * 10 + (repl[i + 2] - '0');
                    if (two >= 1 and two <= group_count) {
                        n = two; // the spec prefers the two-digit group when it exists
                        used = 3;
                    }
                }
                if (n >= 1 and n <= group_count) {
                    const s = caps[2 * n];
                    const e = caps[2 * n + 1];
                    if (s != regexp.cap_none and e != regexp.cap_none) {
                        try common.append_capped(host, buf, input[s..e]);
                    }
                } else {
                    try common.append_capped(host, buf, repl[i .. i + used]);
                }
                i += used;
            },
            else => {
                try buf.append(host.heap.gpa, '$');
                i += 1;
            },
        }
    }
    assert(i == repl.len);
}

/// Call a functional replacer with (matched, captures..., index, input); the
/// coerced result is appended. Arguments past the VM call cap are dropped (a
/// pattern that deep keeps its front groups).
fn append_replacer_call(
    host: *Host,
    buf: *std.ArrayList(u8),
    input: []const u8,
    caps: []const u32,
    replacer: Value,
) bool {
    assert(caps.len >= 2);
    assert(value.is_callable(replacer, &host.heap.atoms));
    const heap = host.heap;
    const group_count: u32 = @intCast(caps.len / 2 - 1);
    const passed_groups = @min(group_count, limits.call_args_max - 3);
    var call_args: [limits.call_args_max]Value = undefined;
    var arg_count: u32 = 0;
    var ok = true;
    for (0..passed_groups + 1) |g| {
        const s = caps[2 * g];
        const e = caps[2 * g + 1];
        if (s == regexp.cap_none or e == regexp.cap_none) {
            call_args[arg_count] = Value.undef;
        } else {
            const str = value.new_string(heap, input[s..e]) catch {
                ok = false;
                break;
            };
            call_args[arg_count] = Value.ref(str);
        }
        arg_count += 1;
    }
    if (ok) {
        call_args[arg_count] = Value.num(@floatFromInt(caps[0]));
        arg_count += 1;
        const input_str = value.new_string(heap, input) catch null;
        if (input_str) |s| {
            call_args[arg_count] = Value.ref(s);
            arg_count += 1;
        } else ok = false;
    }
    const out: ?Value = if (ok)
        host.call_with_this(replacer, Value.undef, call_args[0..arg_count]) catch
            null
    else
        null;
    var j: u32 = 0;
    while (j < arg_count) : (j += 1) gc.drop(heap, call_args[j]);
    const result = out orelse return false;
    defer gc.drop(heap, result);
    const bytes = to_string_arg(host, result) orelse return false;
    buf.appendSlice(host.heap.gpa, bytes) catch return false;
    return true;
}

/// String.prototype.replace/replaceAll with a regexp pattern, per @@replace:
/// non-global replaces the first match; global loops with the empty-match
/// advance. `replacer` is either a callable or an already-coerced $-template.
pub fn replace_impl(
    host: *Host,
    re: *Object,
    input: []const u8,
    replacer: Value,
    template: ?[]const u8,
) Value {
    const c = compiled_of(host, re) orelse {
        _ = throw_incompatible(host);
        return Value.undef;
    };
    if (c.flags.global) set_last_index(host, re, 0);
    const scratch = loop_scratch(host, &c) orelse return Value.undef;
    defer host.heap.gpa.free(scratch);
    // The text is built on gpa (a large input must not need the run's scratch arena) and
    // bounded by the engine's string length as it grows.
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(host.heap.gpa);
    var copied: u32 = 0;
    var rounds: u32 = 0;
    while (rounds <= input.len) : (rounds += 1) {
        // A match's captures are scratch only until the next match: give them back each round.
        const round_mark = host.scratch_mark();
        defer host.scratch_trim(round_mark, null);
        const caps = switch (run_compiled(host, re, input, scratch)) {
            .fail => return Value.undef,
            .none => break,
            .hit => |caps| caps,
        };
        assert(caps[1] >= caps[0]);
        // A replacer can rewind lastIndex mid-loop; the spec skips a match that
        // starts before the copied front (nextSourcePosition).
        if (caps[0] >= copied) {
            buf.appendSlice(host.heap.gpa, input[copied..caps[0]]) catch return Value.undef;
            if (template) |t| {
                append_substitution(host, &buf, input, caps, t) catch return Value.undef;
            } else {
                if (!append_replacer_call(host, &buf, input, caps, replacer)) return Value.undef;
            }
            copied = caps[1];
            if (common.string_too_long(host, buf.items.len)) return Value.undef;
        }
        if (!c.flags.global) break;
        if (caps[1] == caps[0]) {
            if (caps[1] >= input.len) break;
            set_last_index(host, re, @floatFromInt(advance_index(input, caps[1])));
        }
    }
    assert(rounds <= input.len + 1);
    assert(copied <= input.len);
    if (common.string_too_long(host, buf.items.len + (input.len - copied))) return Value.undef;
    buf.appendSlice(host.heap.gpa, input[copied..]) catch return Value.undef;
    return common.finish_text(host, &buf);
}

/// Whether `re`'s flags include g (String.prototype.replaceAll's precondition).
pub fn has_global_flag(host: *Host, re: *Object) bool {
    const c = compiled_of(host, re) orelse return false;
    return c.flags.global;
}

fn regexp_symbol_match(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const re = this_regexp(host, this) orelse return Value.undef;
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    return match_impl(host, re, input);
}

fn regexp_symbol_search(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const re = this_regexp(host, this) orelse return Value.undef;
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    return search_impl(host, re, input);
}

/// ToUint32-style limit for @@split, folded onto the engine array cap (the same
/// clamp the string-separator path applies).
pub fn split_limit(host: *Host, v: Value) ?u32 {
    if (v.is(.undef)) return limits.array_len_max;
    const n = abstract_ops.to_integer_or_infinity(host, v) catch return null;
    if (n <= 0) return 0;
    if (n >= @as(f64, @floatFromInt(limits.array_len_max))) return limits.array_len_max;
    return @intFromFloat(n);
}

fn regexp_symbol_split(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const re = this_regexp(host, this) orelse return Value.undef;
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    const limit = split_limit(host, common.arg_at(args, 1)) orelse return Value.undef;
    assert(limit <= limits.array_len_max);
    return split_impl(host, re, input, limit);
}

fn regexp_symbol_replace(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const re = this_regexp(host, this) orelse return Value.undef;
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    const replacer = common.arg_at(args, 1);
    if (value.is_callable(replacer, &host.heap.atoms)) {
        return replace_impl(host, re, input, replacer, null);
    }
    const template = to_string_arg(host, replacer) orelse return Value.undef;
    return replace_impl(host, re, input, replacer, template);
}

const iter_regexp_key = "__talas_regexp_iter_re";
const iter_string_key = "__talas_regexp_iter_str";
const iter_done_key = "__talas_regexp_iter_done";

fn regexp_iter_identity(ctx: *anyopaque, this: Value, _: []const Value) Value {
    _ = ctx;
    if (!this.is(.object)) return Value.undef;
    gc.dup(this);
    return this;
}

const iter_result = common.iter_result;

fn iter_finish(host: *Host, it: *Object) Value {
    it.set_named(host.heap, iter_done_key, Value.from_bool(true)) catch {};
    return iter_result(host.heap, Value.undef, true);
}

/// %RegExpStringIterator%.next: run the iterator's own regexp clone against its
/// stored string. A non-global clone yields its first match then closes; a
/// global one advances lastIndex (past empty matches by a whole code point).
fn regexp_iter_next(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) return iter_result(host.heap, Value.undef, true);
    const it = this.as(Object);
    const atoms = &host.heap.atoms;
    if (it.get_named(atoms, iter_done_key).is_truthy()) {
        return iter_result(host.heap, Value.undef, true);
    }
    const re_v = it.get_named(atoms, iter_regexp_key);
    const str_v = it.get_named(atoms, iter_string_key);
    if (!re_v.is(.object) or !str_v.is(.string)) return iter_finish(host, it);
    const re = re_v.as(Object);
    const input = str_v.as(value.String).bytes;
    const caps = switch (run_compiled(host, re, input, null)) {
        .fail => return Value.undef,
        .none => return iter_finish(host, it),
        .hit => |caps| caps,
    };
    assert(caps[1] >= caps[0]);
    assert(caps[1] <= input.len);
    const arr = build_match_array(host, input, caps);
    if (arr.is(.undef)) return Value.undef;
    if (!has_global_flag(host, re)) {
        it.set_named(host.heap, iter_done_key, Value.from_bool(true)) catch {};
    } else if (caps[1] == caps[0] and caps[1] < input.len) {
        set_last_index(host, re, @floatFromInt(advance_index(input, caps[1])));
    }
    return iter_result(host.heap, arr, false);
}

/// The @@matchAll algorithm: iterate a CLONE of `re` (same pattern and flags,
/// lastIndex carried over) so stepping the iterator never mutates the original.
pub fn match_all_impl(host: *Host, re: *Object, input: []const u8) Value {
    assert(!host.pending_set);
    const heap = host.heap;
    const clone_v = construct_for(host, Value.ref(re)) orelse return Value.undef;
    assert(clone_v.is(.object));
    const last = value.to_number(re.get_named(&heap.atoms, "lastIndex"));
    if (last > 0) set_last_index(host, clone_v.as(Object), last);
    const it = value.new_object(heap) catch {
        gc.drop(heap, clone_v);
        return Value.undef;
    };
    it.set_named(heap, iter_regexp_key, clone_v) catch {
        gc.drop(heap, clone_v);
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    const str = value.new_string(heap, input) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(heap, iter_string_key, Value.ref(str)) catch {
        gc.drop(heap, Value.ref(str));
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(heap, iter_done_key, Value.from_bool(false)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    it.set_named(heap, "next", Value.from_native(&regexp_iter_next)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    value.set_well_known(heap, it, .iterator, Value.from_native(&regexp_iter_identity)) catch {
        gc.drop(heap, Value.ref(it));
        return Value.undef;
    };
    return Value.ref(it);
}

fn regexp_symbol_match_all(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const re = this_regexp(host, this) orelse return Value.undef;
    const input = to_string_arg(host, common.arg_at(args, 0)) orelse return Value.undef;
    return match_all_impl(host, re, input);
}

/// Construct RegExp(pattern_arg, flags) for the String.prototype.matchAll
/// fallback, which forces the g flag onto a non-regexp pattern.
pub fn construct_with_flags(host: *Host, pattern_arg: Value, flags: []const u8) ?Value {
    assert(!host.pending_set);
    assert(flags.len <= 8);
    const flags_str = value.new_string(host.heap, flags) catch return null;
    defer gc.drop(host.heap, Value.ref(flags_str));
    const args = [_]Value{ pattern_arg, Value.ref(flags_str) };
    const built = regexp_construct(@ptrCast(host), Value.undef, &args);
    if (built.is(.undef)) return null;
    assert(built.is(.object));
    return built;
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
    try value.set_well_known(heap, p, .match, Value.from_native(&regexp_symbol_match));
    try value.set_well_known(heap, p, .search, Value.from_native(&regexp_symbol_search));
    try value.set_well_known(heap, p, .split, Value.from_native(&regexp_symbol_split));
    try value.set_well_known(heap, p, .replace, Value.from_native(&regexp_symbol_replace));
    try value.set_well_known(heap, p, .match_all, Value.from_native(&regexp_symbol_match_all));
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
    assert(p.shape.prop_count == 18);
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
    gc.dup(Value.ref(obj));
    host_iface.define_global(globals, heap, regexp_intrinsic_key, Value.ref(obj)) catch |e| {
        gc.drop(heap, Value.ref(obj));
        return e;
    };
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
        .{ "String(RegExp('a+b').test('xaaab'))", "true" },
        .{ "String('xa+bx'.search(RegExp('a+b')))", "-1" },
        .{ "String('xaaab'.search(RegExp('a+b')))", "1" },
        .{ "String(/a+b/.test('xa+bx'))", "false" },
        .{ "String(/a+b/.test('xaaab'))", "true" },
        .{ "String(/a\\/b/i.test('XA/B'))", "true" },
        .{ "String((6 / 3) + (/x/.test('x') ? 1 : 0))", "3" },
        .{
            "RegExp = function(){ return {test:function(){return false}} };" ++
                " String(/x/.test('x'))",
            "true",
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

test "RegExp: the pike vm drives test and exec on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(RegExp('^a+$').test('aaa'))", "true" },
        .{ "String(RegExp('^a+$').test('aab'))", "false" },
        .{ "RegExp('(a+)(b)').exec('xaab')[0]", "aab" },
        .{ "RegExp('(a+)(b)').exec('xaab')[1]", "aa" },
        .{ "String(RegExp('(x)?a').exec('a')[1])", "undefined" },
        .{ "String(RegExp('ab').exec('xxabyy').index)", "2" },
        .{ "RegExp('ab').exec('xxabyy').input", "xxabyy" },
        .{ "String(RegExp('ab').exec('xxabyy').length)", "1" },
        .{ "String(RegExp('zz').exec('xxabyy'))", "null" },
        .{ "RegExp('a|ab').exec('ab')[0]", "a" },
        .{ "RegExp('a+?').exec('aaa')[0]", "a" },
        .{ "String(RegExp('a','g').lastIndex)", "0" },
        .{ "var r=RegExp('a','g'); r.exec('banana'); String(r.lastIndex)", "2" },
        .{ "var r=RegExp('a','g'); r.exec('banana'); r.exec('banana'); String(r.lastIndex)", "4" },
        .{ "var r=RegExp('a','g'); r.lastIndex=99; String(r.exec('aaa'))", "null" },
        .{ "var r=RegExp('a','g'); r.lastIndex=99; r.exec('aaa'); String(r.lastIndex)", "0" },
        .{ "String(RegExp('an','y').test('banana'))", "false" },
        .{ "var r=RegExp('an','y'); r.lastIndex=1; String(r.test('banana'))", "true" },
        .{ "String(RegExp('.').test('\\n'))", "false" },
        .{ "String(RegExp('.','s').test('\\n'))", "true" },
        .{ "String(RegExp('^b','m').test('a\\nb'))", "true" },
        .{ "String(RegExp('^b').test('a\\nb'))", "false" },
        .{ "String(RegExp('AB','i').test('xxabyy'))", "true" },
        .{ "RegExp('\\\\d+').exec('abc123')[0]", "123" },
        .{ "RegExp('[a-c]+').exec('zzabcaz')[0]", "abca" },
        .{ "String(RegExp('\\\\bfoo\\\\b').test('a foo b'))", "true" },
        .{ "String(RegExp('\\\\bfoo\\\\b').test('afoob'))", "false" },
        .{ "var r=RegExp(RegExp('ab','g')); r.source + ':' + String(r.global)", "ab:true" },
        .{ "var s='no'; try { RegExp('(') } catch(e) { s=e.name } s", "SyntaxError" },
        .{ "var s='no'; try { RegExp('a{2,1}') } catch(e) { s=e.name } s", "SyntaxError" },
        .{ "var s='no'; try { RegExp('(a)\\\\1') } catch(e) { s=e.name } s", "SyntaxError" },
        .{ "var s='no'; try { RegExp('(?=a)') } catch(e) { s=e.name } s", "SyntaxError" },
        .{ "var s='no'; try { RegExp('(?<n>a)') } catch(e) { s=e.name } s", "SyntaxError" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype.match and search route through the regexp hooks" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "'abc'.match(RegExp('b'))[0]", "b" },
        .{ "String('abc'.match(RegExp('b')).index)", "1" },
        .{ "'a1b2c3'.match(RegExp('\\\\d', 'g')).join('-')", "1-2-3" },
        .{ "String('abc'.match(RegExp('z', 'g')))", "null" },
        .{ "String('abc'.match(RegExp('z')))", "null" },
        .{ "'aa'.match(RegExp('a*', 'g')).length + ''", "2" },
        .{ "'xaby'.match('b')[0]", "b" },
        .{ "String(''.match().index)", "0" },
        .{ "String('abc'.search(RegExp('c')))", "2" },
        .{ "String('abc'.search('z'))", "-1" },
        .{ "String('a.c'.search('.'))", "0" },
        .{ "var r=RegExp('b','g'); r.lastIndex=9; 'abc'.search(r); String(r.lastIndex)", "9" },
        .{ "var m='abcabc'.match(RegExp('(b)(c)')); m[1]+m[2]+m.index", "bc1" },
        .{
            "var o={}; Object.defineProperty(o, Symbol.search," ++
                " {value: function(s){ return s.length; }}); String('hello'.search(o))",
            "5",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype.replace and split route through the regexp hooks" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "'a-b-c'.replace(RegExp('-'), '+')", "a+b-c" },
        .{ "'a-b-c'.replace(RegExp('-','g'), '+')", "a+b+c" },
        .{ "'John Smith'.replace(RegExp('(\\\\w+) (\\\\w+)'), '$2 $1')", "Smith John" },
        .{ "'abc'.replace(RegExp('b'), '[$&]')", "a[b]c" },
        .{ "'abc'.replace(RegExp('b'), \"$`|$'\")", "aa|cc" },
        .{ "'abc'.replace(RegExp('z'), 'x')", "abc" },
        .{ "'abc'.replace(RegExp('','g'), '-')", "-a-b-c-" },
        .{ "'a1b2'.replace(RegExp('\\\\d','g'), function(m){ return '<'+m+'>'; })", "a<1>b<2>" },
        .{
            "'xabcy'.replace(RegExp('(b)(c)')," ++
                " function(m,p1,p2,i,s){ return m+p1+p2+i+s.length; })",
            "xabcbc25y",
        },
        .{ "'aaa'.replaceAll(RegExp('a','g'), 'b')", "bbb" },
        .{
            "var s='no'; try { 'aaa'.replaceAll(RegExp('a'), 'b') } catch(e) { s=e.name } s",
            "TypeError",
        },
        .{ "'a,b,c'.split(RegExp(',')).join('|')", "a|b|c" },
        .{ "'a1b2c'.split(RegExp('(\\\\d)')).join('|')", "a|1|b|2|c" },
        .{ "'ab'.split(RegExp('')).join('|')", "a|b" },
        .{ "'a,b,c'.split(RegExp(','), 2).join('|')", "a|b" },
        .{ "String('test'.split(RegExp('x')).length)", "1" },
        .{ "String(''.split(RegExp(',')).length)", "1" },
        .{ "String(''.split(RegExp('')).length)", "0" },
        .{ "String('ab'.split(RegExp('b|(z)'))[1])", "undefined" },
        .{ "'a,b'.split(',').join('|')", "a|b" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "String.prototype.matchAll yields a match iterator on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var it='a1b2'.matchAll(RegExp('\\\\d','g')); it.next().value[0]", "1" },
        .{
            "var it='a1b2'.matchAll(RegExp('\\\\d','g')); it.next(); it.next().value[0]",
            "2",
        },
        .{
            "var it='a1b2'.matchAll(RegExp('\\\\d','g'));" ++
                " it.next(); it.next(); String(it.next().done)",
            "true",
        },
        .{ "var it='xaby'.matchAll(RegExp('(a)(b)','g')); var m=it.next().value; m[1]+m[2]", "ab" },
        .{ "var it='xaby'.matchAll(RegExp('ab','g')); String(it.next().value.index)", "1" },
        .{ "var it='abc'.matchAll('b'); it.next().value[0]", "b" },
        .{
            "var r=RegExp('a','g'); r.lastIndex=5; var it='aaa'.matchAll(r);" ++
                " it.next(); String(r.lastIndex)",
            "5",
        },
        .{
            "var s='no'; try { 'aaa'.matchAll(RegExp('a')) } catch(e) { s=e.name } s",
            "TypeError",
        },
        .{
            "var out=''; var it=''.matchAll(RegExp('a','g'));" ++
                " out=out+String(it.next().done); out",
            "true",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "RegExp: the pathological nested quantifier returns fast through the builtin" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The determinism-wedge gate: linear in the Pike VM, exponential under
    // backtracking. Must return (false), never hang, in every build mode.
    try engine_mod.expect_str_method(
        ta,
        "String(RegExp('(a+)+$').test('aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!'))",
        "false",
    );
}
