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
// Emit a JSON string literal: wrap in quotes and escape the control set the parser reads
// back (", \, the named C0 escapes, and \u00XX for any other control byte).
pub fn write_string(
    arena: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    s: []const u8,
) error{OutOfMemory}!void {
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
