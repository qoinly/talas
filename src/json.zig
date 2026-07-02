//! A hand-rolled JSON parser that builds the engine's Value tree in an arena.
//! Zero-dependency, recursion bounded by json_depth_max; malformed input is an
//! error the caller surfaces.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const atom = @import("atom.zig");
const limits = @import("limits.zig");

const Value = value.Value;
const Object = value.Object;

pub const Error = error{
    InvalidJson,
    NestingTooDeep,
    TooManyObjects,
    TooManyAtoms,
    PropertyCountExceeded,
    TooManyShapes,
    TooManySymbolKeys,
    OutOfMemory,
};

// Objects and arrays are built on the GC heap (so a script can hold them); their
// payloads (slots, items) use heap.gpa so the collector frees them. A string value
// is a refcounted heap String (it may be stored and outlive the arena); object keys
// are interned to engine-durable atoms (set_named), so the parsed object owns no
// borrowed key once the arena resets. A parse failure drops whatever subtree was built.
const Parser = struct {
    src: []const u8,
    pos: usize = 0,
    heap: *gc.Heap,
    arena: std.mem.Allocator,

    fn peek(self: *const Parser) u8 {
        if (self.pos >= self.src.len) return 0;
        return self.src[self.pos];
    }

    fn skip_ws(self: *Parser) void {
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                ' ', '\t', '\n', '\r' => self.pos += 1,
                else => break,
            }
        }
    }

    fn parse_value(self: *Parser, depth: u32) Error!Value {
        if (depth >= limits.json_depth_max) return error.NestingTooDeep;
        self.skip_ws();
        return switch (self.peek()) {
            '{' => self.parse_object(depth),
            '[' => self.parse_array(depth),
            '"' => Value.ref(try value.new_string(self.heap, try self.parse_string())),
            't' => self.parse_literal("true", Value.from_bool(true)),
            'f' => self.parse_literal("false", Value.from_bool(false)),
            'n' => self.parse_literal("null", Value.nul),
            else => self.parse_number(),
        };
    }

    fn parse_literal(self: *Parser, word: []const u8, v: Value) Error!Value {
        if (self.pos + word.len > self.src.len) return error.InvalidJson;
        const slice = self.src[self.pos .. self.pos + word.len];
        if (!std.mem.eql(u8, slice, word)) return error.InvalidJson;
        self.pos += word.len;
        return v;
    }

    fn parse_object(self: *Parser, depth: u32) Error!Value {
        assert(self.peek() == '{');
        self.pos += 1;
        const obj = try value.new_object(self.heap);
        errdefer gc.drop(self.heap, Value.ref(obj));
        self.skip_ws();
        if (self.peek() == '}') {
            self.pos += 1;
            return Value.ref(obj);
        }
        while (true) {
            self.skip_ws();
            if (self.peek() != '"') return error.InvalidJson;
            const key = try self.parse_string();
            self.skip_ws();
            if (self.peek() != ':') return error.InvalidJson;
            self.pos += 1;
            const child = try self.parse_value(depth + 1);
            // set MOVES child into obj; drop it only if the transfer itself fails.
            // An errdefer would double-drop once a separator error follows the move.
            obj.set_named(self.heap, key, child) catch |err| {
                gc.drop(self.heap, child);
                return err;
            };
            self.skip_ws();
            switch (self.peek()) {
                ',' => self.pos += 1,
                '}' => {
                    self.pos += 1;
                    return Value.ref(obj);
                },
                else => return error.InvalidJson,
            }
        }
    }

    fn parse_array(self: *Parser, depth: u32) Error!Value {
        assert(self.peek() == '[');
        self.pos += 1;
        var items: std.ArrayList(Value) = .empty;
        errdefer {
            for (items.items) |elem| gc.drop(self.heap, elem);
            items.deinit(self.heap.gpa);
        }
        self.skip_ws();
        if (self.peek() != ']') {
            while (true) {
                const elem = try self.parse_value(depth + 1);
                // append takes ownership; drop elem if it fails, else the
                // freshly-parsed value leaks before items owns it.
                items.append(self.heap.gpa, elem) catch |err| {
                    gc.drop(self.heap, elem);
                    return err;
                };
                self.skip_ws();
                switch (self.peek()) {
                    ',' => self.pos += 1,
                    ']' => break,
                    else => return error.InvalidJson,
                }
            }
        }
        self.pos += 1;
        const owned = try items.toOwnedSlice(self.heap.gpa);
        errdefer {
            for (owned) |elem| gc.drop(self.heap, elem);
            self.heap.gpa.free(owned);
        }
        const arr = try value.new_array(self.heap, owned);
        return Value.ref(arr);
    }

    fn parse_string(self: *Parser) Error![]const u8 {
        assert(self.peek() == '"');
        self.pos += 1;
        var buf: std.ArrayList(u8) = .empty;
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '"') {
                self.pos += 1;
                return buf.items;
            }
            if (c == '\\') {
                try self.parse_escape(&buf);
                continue;
            }
            try buf.append(self.arena, c);
            self.pos += 1;
        }
        return error.InvalidJson;
    }

    fn parse_escape(self: *Parser, buf: *std.ArrayList(u8)) Error!void {
        assert(self.src[self.pos] == '\\');
        self.pos += 1;
        if (self.pos >= self.src.len) return error.InvalidJson;
        const e = self.src[self.pos];
        const simple: ?u8 = switch (e) {
            '"' => '"',
            '\\' => '\\',
            '/' => '/',
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            'b' => 0x08,
            'f' => 0x0c,
            else => null,
        };
        if (simple) |byte| {
            try buf.append(self.arena, byte);
            self.pos += 1;
            return;
        }
        if (e != 'u') return error.InvalidJson;
        if (self.pos + 5 > self.src.len) return error.InvalidJson;
        const hex = self.src[self.pos + 1 .. self.pos + 5];
        const code = std.fmt.parseInt(u21, hex, 16) catch return error.InvalidJson;
        var utf8: [4]u8 = undefined;
        const n = std.unicode.utf8Encode(code, &utf8) catch return error.InvalidJson;
        try buf.appendSlice(self.arena, utf8[0..n]);
        self.pos += 5;
    }

    fn parse_number(self: *Parser) Error!Value {
        const start = self.pos;
        if (self.peek() == '-') self.pos += 1;
        while (self.pos < self.src.len) {
            switch (self.src[self.pos]) {
                '0'...'9', '.', 'e', 'E', '+', '-' => self.pos += 1,
                else => break,
            }
        }
        const token = self.src[start..self.pos];
        if (token.len == 0) return error.InvalidJson;
        const n = std.fmt.parseFloat(f64, token) catch return error.InvalidJson;
        return Value.num(n);
    }
};

pub fn parse(heap: *gc.Heap, arena: std.mem.Allocator, source: []const u8) Error!Value {
    var parser = Parser{ .src = source, .heap = heap, .arena = arena };
    const v = try parser.parse_value(0);
    errdefer gc.drop(heap, v);
    parser.skip_ws();
    if (parser.pos != source.len) return error.InvalidJson;
    return v;
}

// The serializer touches the GC heap only for reads (borrowed values); the text it builds
// lives in the caller's arena. Recursion is bounded by json_depth_max.
pub const StringifyError = error{ NestingTooDeep, OutOfMemory };

/// Serialize `v` to a compact JSON text in `arena` (no whitespace). A thin wrapper over the
/// indented form with an empty gap. Object keys read their names from `atoms`.
pub fn stringify(
    arena: std.mem.Allocator,
    atoms: *const atom.AtomTable,
    v: Value,
) StringifyError![]const u8 {
    return stringify_with_gap(arena, atoms, v, "");
}

/// Serialize `v` to a JSON text in `arena` (arena bytes only - it retains no GC reference),
/// indenting each nesting level by `gap`. An empty `gap` yields the compact form (no newline,
/// no space after a key's colon); a non-empty `gap` is the JSON.stringify `space` argument
/// already normalized (a number's count of spaces, or a clamped indent string). The caller
/// filters a top-level undefined/function to undefined; here those serialize to "null" (the
/// value they take inside an array).
pub fn stringify_with_gap(
    arena: std.mem.Allocator,
    atoms: *const atom.AtomTable,
    v: Value,
    gap: []const u8,
) StringifyError![]const u8 {
    assert(gap.len <= json_gap_max);
    var buf: std.ArrayList(u8) = .empty;
    try write_value(arena, atoms, &buf, v, 0, gap);
    return buf.items;
}

// The widest gap the space argument can produce: a 10-character indent string, the spec cap.
const json_gap_max = 10;

// Write a newline then `gap` repeated `level` times - the indentation that precedes a member at
// nesting depth `level`. Only called when `gap` is non-empty (pretty-printing).
fn write_indent(
    arena: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    gap: []const u8,
    level: u32,
) StringifyError!void {
    assert(gap.len > 0);
    assert(level <= limits.json_depth_max);
    try buf.append(arena, '\n');
    var i: u32 = 0;
    while (i < level) : (i += 1) try buf.appendSlice(arena, gap);
}

fn write_value(
    arena: std.mem.Allocator,
    atoms: *const atom.AtomTable,
    buf: *std.ArrayList(u8),
    v: Value,
    depth: u32,
    gap: []const u8,
) StringifyError!void {
    if (depth >= limits.json_depth_max) return error.NestingTooDeep;
    switch (v.kind()) {
        .boolean => try buf.appendSlice(arena, if (v.as_bool()) "true" else "false"),
        .number => {
            const n = v.as_number();
            // A non-finite number has no JSON form; the spec serializes it as null.
            if (!std.math.isFinite(n)) {
                try buf.appendSlice(arena, "null");
            } else {
                try buf.appendSlice(arena, try value.number_to_string(arena, n));
            }
        },
        .string => try write_string(arena, buf, v.as(value.String).bytes),
        .array => try write_array(arena, atoms, buf, v.as(value.Array).items, depth, gap),
        .object => try write_object(arena, atoms, buf, v.as(Object), depth, gap),
        // null, undefined, functions, and every other reference kind serialize to null (an
        // undefined/function element takes this value; a top-level one the caller filtered).
        else => try buf.appendSlice(arena, "null"),
    }
}

fn write_array(
    arena: std.mem.Allocator,
    atoms: *const atom.AtomTable,
    buf: *std.ArrayList(u8),
    items: []const Value,
    depth: u32,
    gap: []const u8,
) StringifyError!void {
    try buf.append(arena, '[');
    for (items, 0..) |elem, i| {
        if (i > 0) try buf.append(arena, ',');
        if (gap.len > 0) try write_indent(arena, buf, gap, depth + 1);
        // An undefined/function element serializes to null (write_value maps it).
        try write_value(arena, atoms, buf, elem, depth + 1, gap);
    }
    // A non-empty pretty array closes its bracket on a fresh line at the parent's indent; an
    // empty array stays "[]" (no inner whitespace).
    if (gap.len > 0 and items.len > 0) try write_indent(arena, buf, gap, depth);
    try buf.append(arena, ']');
}

fn write_object(
    arena: std.mem.Allocator,
    atoms: *const atom.AtomTable,
    buf: *std.ArrayList(u8),
    obj: *const Object,
    depth: u32,
    gap: []const u8,
) StringifyError!void {
    try buf.append(arena, '{');
    // Own keys in insertion order: slot_index IS the insertion order (add-only subset). Snapshot
    // each key and its attribute flags by slot, then emit slots in order, skipping the
    // non-enumerable ones (JSON.stringify serializes only enumerable own properties).
    const n = obj.shape.prop_count;
    assert(obj.slots.len >= n);
    const keys = try arena.alloc(u32, n);
    const flags = try arena.alloc(u8, n);
    _ = value.own_atoms_flags(obj, keys, flags);
    var emitted: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (flags[i] & value.attr_enumerable == 0) continue; // non-enumerable: omitted
        if (value.is_symbol_key(keys[i])) continue; // symbol-keyed: omitted per spec
        const val = obj.slots[i];
        // An undefined or function-valued own property is omitted (spec behavior).
        if (val.is(.undef) or val.is(.native) or val.is(.closure)) continue;
        if (emitted > 0) try buf.append(arena, ',');
        if (gap.len > 0) try write_indent(arena, buf, gap, depth + 1);
        try write_string(arena, buf, atoms.name(keys[i]));
        try buf.append(arena, ':');
        // A pretty member separates the key from its value with a single space after the colon.
        if (gap.len > 0) try buf.append(arena, ' ');
        try write_value(arena, atoms, buf, val, depth + 1, gap);
        emitted += 1;
    }
    // Close on a fresh line at the parent indent only when at least one member was emitted.
    if (gap.len > 0 and emitted > 0) try write_indent(arena, buf, gap, depth);
    try buf.append(arena, '}');
}

// Emit a JSON string literal: wrap in quotes and escape the control set the parser reads
// back (", \, the named C0 escapes, and \u00XX for any other control byte).
fn write_string(
    arena: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    s: []const u8,
) StringifyError!void {
    const hex = "0123456789abcdef";
    try buf.append(arena, '"');
    for (s) |c| switch (c) {
        '"' => try buf.appendSlice(arena, "\\\""),
        '\\' => try buf.appendSlice(arena, "\\\\"),
        '\n' => try buf.appendSlice(arena, "\\n"),
        '\t' => try buf.appendSlice(arena, "\\t"),
        '\r' => try buf.appendSlice(arena, "\\r"),
        0x08 => try buf.appendSlice(arena, "\\b"),
        0x0c => try buf.appendSlice(arena, "\\f"),
        else => {
            if (c < 0x20) {
                try buf.appendSlice(arena, "\\u00");
                try buf.append(arena, hex[(c >> 4) & 0xf]);
                try buf.append(arena, hex[c & 0xf]);
            } else {
                try buf.append(arena, c);
            }
        },
    };
    try buf.append(arena, '"');
}

test "json parses a nested object and array" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const src = "{\"items\":[{\"id\":1,\"name\":\"alice\"}],\"ok\":true}";
    const v = try parse(&heap, arena.allocator(), src);
    defer gc.drop(&heap, v);
    try std.testing.expect(v.is(.object));
    const atoms = &heap.atoms;
    const items = v.as(value.Object).get_named(atoms, "items");
    try std.testing.expect(items.is(.array));
    try std.testing.expectEqual(@as(usize, 1), items.as(value.Array).items.len);
    const first = items.as(value.Array).items[0].as(value.Object);
    try std.testing.expectEqual(@as(f64, 1), first.get_named(atoms, "id").as_number());
    const name = first.get_named(atoms, "name");
    try std.testing.expectEqualStrings("alice", name.as(value.String).bytes);
    try std.testing.expect(v.as(value.Object).get_named(atoms, "ok").as_bool());
}

test "json rejects malformed input and leaks nothing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = arena.allocator();
    try std.testing.expectError(error.InvalidJson, parse(&heap, a, "{\"a\":}"));
    try std.testing.expectError(error.InvalidJson, parse(&heap, a, "[1,2"));
    try std.testing.expectError(error.InvalidJson, parse(&heap, a, "[{\"a\":1},2"));
    // A GC child set into an object, then a bad separator: the child must be
    // dropped exactly once (by the object), never twice.
    try std.testing.expectError(error.InvalidJson, parse(&heap, a, "{\"a\":{} 2}"));
    try std.testing.expectError(error.InvalidJson, parse(&heap, a, "{\"a\":[1] 3}"));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "json enforces a depth cap and leaks nothing" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = arena.allocator();
    var src: std.ArrayList(u8) = .empty;
    const depth = limits.json_depth_max + 5;
    var i: u32 = 0;
    while (i < depth) : (i += 1) try src.append(a, '[');
    try src.append(a, '1');
    i = 0;
    while (i < depth) : (i += 1) try src.append(a, ']');
    try std.testing.expectError(error.NestingTooDeep, parse(&heap, a, src.items));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "json stringifies primitives, arrays, and nested objects" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // Primitives via a borrowed value (the serializer retains nothing).
    try std.testing.expectEqualStrings("42", try stringify(a, &heap.atoms, Value.num(42)));
    const yes = try stringify(a, &heap.atoms, Value.from_bool(true));
    try std.testing.expectEqualStrings("true", yes);
    try std.testing.expectEqualStrings("null", try stringify(a, &heap.atoms, Value.nul));
    // A non-finite number serializes to null.
    try std.testing.expectEqualStrings(
        "null",
        try stringify(a, &heap.atoms, Value.num(std.math.inf(f64))),
    );
    // A round trip through parse: stringify(parse(src)) reproduces the canonical text.
    const src = "{\"id\":1,\"tags\":[\"x\",\"y\"],\"ok\":true}";
    const v = try parse(&heap, a, src);
    defer gc.drop(&heap, v);
    try std.testing.expectEqualStrings(src, try stringify(a, &heap.atoms, v));
    // An object value that is undefined or a function is omitted.
    const obj = try value.new_object(&heap);
    defer gc.drop(&heap, Value.ref(obj));
    try obj.set_named(&heap, "keep", Value.num(7));
    try obj.set_named(&heap, "skip", Value.undef);
    const kept = try stringify(a, &heap.atoms, Value.ref(obj));
    try std.testing.expectEqualStrings("{\"keep\":7}", kept);
}

test "json stringify indents nested arrays and objects by the gap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // A two-space gap pretty-prints with a newline per member, the parent indent on the closing
    // bracket, and a single space after each key's colon. Round-trips a compact source so the
    // expected text is unambiguous.
    const src = "{\"a\":1,\"b\":[2,3]}";
    const v = try parse(&heap, a, src);
    defer gc.drop(&heap, v);
    const pretty = try stringify_with_gap(a, &heap.atoms, v, "  ");
    const want =
        "{\n  \"a\": 1,\n  \"b\": [\n    2,\n    3\n  ]\n}";
    try std.testing.expectEqualStrings(want, pretty);
    // An empty gap is byte-identical to the compact form.
    try std.testing.expectEqualStrings(src, try stringify_with_gap(a, &heap.atoms, v, ""));
    // An empty array/object keeps its brackets together even when pretty-printing.
    const empties = try parse(&heap, a, "{\"x\":[],\"y\":{}}");
    defer gc.drop(&heap, empties);
    try std.testing.expectEqualStrings(
        "{\n  \"x\": [],\n  \"y\": {}\n}",
        try stringify_with_gap(a, &heap.atoms, empties, "  "),
    );
    // A tab gap indents with tabs, one level deep here.
    const flat = try parse(&heap, a, "{\"k\":1}");
    defer gc.drop(&heap, flat);
    try std.testing.expectEqualStrings(
        "{\n\t\"k\": 1\n}",
        try stringify_with_gap(a, &heap.atoms, flat, "\t"),
    );
}

test "json parses whitespace, escapes, and deeply nested input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // Leading/trailing/interior whitespace around tokens is ignored.
    const v = try parse(&heap, a, "  {  \"a\" : [ 1 , 2 ] , \"b\" : null }  ");
    defer gc.drop(&heap, v);
    try std.testing.expect(v.is(.object));
    const arr = v.as(Object).get_named(&heap.atoms, "a");
    try std.testing.expectEqual(@as(usize, 2), arr.as(value.Array).items.len);
    try std.testing.expect(v.as(Object).get_named(&heap.atoms, "b").is(.nul));
    // String escapes decode: \n \t \" \\ and a \u escape.
    const s = try parse(&heap, a, "\"a\\nb\\t\\\"\\\\\\u0041\"");
    defer gc.drop(&heap, s);
    try std.testing.expectEqualStrings("a\nb\t\"\\A", s.as(value.String).bytes);
}

test "json frees a partial tree when a heap allocation fails mid-build" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const src = "[{\"x\":1},{\"y\":2},{\"z\":3}]";
    var fail_index: usize = 0;
    while (fail_index < 32) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        if (parse(&heap, a, src)) |v| {
            gc.drop(&heap, v);
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
        heap.deinit();
    }
}
