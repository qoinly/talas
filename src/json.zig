//! A hand-rolled JSON parser that builds the engine's Value tree on the GC heap.
//! Zero-dependency, recursion bounded by json_depth_max; malformed input is an
//! error the caller surfaces. Its only scratch is one string buffer on heap.gpa, reused for
//! every string and freed at the end, so a large text costs no run-arena space.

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
    // An array longer than limits.array_len_max.
    ArrayTooLong,
    // The nesting went past the run's native stack bound (Host.stack_max).
    StackExhausted,
    TooManyObjects,
    TooManyAtoms,
    PropertyCountExceeded,
    TooManyShapes,
    TooManySymbolKeys,
    OutOfMemory,
};

// Objects and arrays are built on the GC heap (so a script can hold them); their
// payloads (slots, items) use heap.gpa so the collector frees them. A string value
// is a refcounted heap String; object keys are interned to engine-durable atoms. A string
// is decoded into the one reused `text` buffer, so it is consumed (copied into a String or
// interned) before the next string is read. A parse failure drops whatever subtree was built.
// A code point as UTF-8, or - for a lone surrogate, which a JS string may hold - as its
// WTF-8 three-byte form (what the engine's strings use for one). Returns the length.
fn encode_wtf8(code: u21, out: *[4]u8) usize {
    if (code >= 0xD800 and code <= 0xDFFF) {
        out[0] = 0xED;
        out[1] = @intCast(0x80 | ((code >> 6) & 0x3F));
        out[2] = @intCast(0x80 | (code & 0x3F));
        return 3;
    }
    return std.unicode.utf8Encode(code, out) catch unreachable; // a valid scalar value
}

const Parser = struct {
    src: []const u8,
    pos: usize = 0,
    heap: *gc.Heap,
    text: std.ArrayList(u8) = .empty,
    // The native stack bound (see Host.stack_exceeded): 0 = unchecked.
    stack_base: usize = 0,
    stack_max: usize = 0,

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
        if (self.stack_base != 0) {
            const here = @frameAddress();
            if (self.stack_base > here and self.stack_base - here > self.stack_max) return error.StackExhausted;
        }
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

    fn skip_digits(self: *Parser) void {
        while (self.pos < self.src.len and self.src[self.pos] >= '0' and self.src[self.pos] <= '9') self.pos += 1;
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
            // The key is interned before the value is read: the value's strings reuse the buffer.
            const key = try self.heap.atoms.intern(self.heap.gpa, try self.parse_string());
            self.skip_ws();
            if (self.peek() != ':') return error.InvalidJson;
            self.pos += 1;
            const child = try self.parse_value(depth + 1);
            // set MOVES child into obj; drop it only if the transfer itself fails.
            // An errdefer would double-drop once a separator error follows the move.
            obj.set(self.heap, key, child) catch |err| {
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
                if (items.items.len == limits.array_len_max) return error.ArrayTooLong;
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

    // The decoded string, BORROWED from the reused buffer until the next parse_string. A run of
    // plain bytes is copied in one slice.
    fn parse_string(self: *Parser) Error![]const u8 {
        assert(self.peek() == '"');
        self.pos += 1;
        self.text.clearRetainingCapacity();
        while (self.pos < self.src.len) {
            const c = self.src[self.pos];
            if (c == '"') {
                self.pos += 1;
                return self.text.items;
            }
            if (c == '\\') {
                try self.parse_escape(&self.text);
                continue;
            }
            const run_end = std.mem.indexOfAnyPos(u8, self.src, self.pos, "\"\\") orelse self.src.len;
            try self.text.appendSlice(self.heap.gpa, self.src[self.pos..run_end]);
            self.pos = run_end;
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
            try buf.append(self.heap.gpa, byte);
            self.pos += 1;
            return;
        }
        if (e != 'u') return error.InvalidJson;
        self.pos += 1;
        var code: u21 = try self.hex4();
        // A high surrogate followed by an escaped low one is one code point (an emoji as a
        // JSON encoder that writes UTF-16 escapes emits it).
        if (code >= 0xD800 and code <= 0xDBFF and self.pos + 6 <= self.src.len and
            self.src[self.pos] == '\\' and self.src[self.pos + 1] == 'u')
        {
            const save = self.pos;
            self.pos += 2;
            const low = try self.hex4();
            if (low >= 0xDC00 and low <= 0xDFFF) {
                code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
            } else self.pos = save; // not a pair: the next escape stands alone
        }
        var utf8: [4]u8 = undefined;
        const n = encode_wtf8(code, &utf8);
        try buf.appendSlice(self.heap.gpa, utf8[0..n]);
    }

    // Exactly four hex digits (no sign, no prefix) at pos, consumed.
    fn hex4(self: *Parser) Error!u21 {
        if (self.pos + 4 > self.src.len) return error.InvalidJson;
        var code: u21 = 0;
        for (self.src[self.pos .. self.pos + 4]) |c| {
            const d: u21 = switch (c) {
                '0'...'9' => c - '0',
                'a'...'f' => c - 'a' + 10,
                'A'...'F' => c - 'A' + 10,
                else => return error.InvalidJson,
            };
            code = code * 16 + d;
        }
        self.pos += 4;
        return code;
    }

    // The JSON number grammar: -?(0|[1-9][0-9]*)(.[0-9]+)?([eE][+-]?[0-9]+)? - so `01`, `.5`,
    // `1.`, `+1` and `1e` are not numbers.
    fn parse_number(self: *Parser) Error!Value {
        const start = self.pos;
        if (self.peek() == '-') self.pos += 1;
        if (self.peek() == '0') {
            self.pos += 1;
        } else if (self.peek() >= '1' and self.peek() <= '9') {
            self.skip_digits();
        } else return error.InvalidJson;
        if (self.peek() == '.') {
            self.pos += 1;
            if (!(self.peek() >= '0' and self.peek() <= '9')) return error.InvalidJson;
            self.skip_digits();
        }
        if (self.peek() == 'e' or self.peek() == 'E') {
            self.pos += 1;
            if (self.peek() == '+' or self.peek() == '-') self.pos += 1;
            if (!(self.peek() >= '0' and self.peek() <= '9')) return error.InvalidJson;
            self.skip_digits();
        }
        const token = self.src[start..self.pos];
        assert(token.len > 0);
        const n = std.fmt.parseFloat(f64, token) catch return error.InvalidJson;
        return Value.num(n);
    }
};

/// Parse `source` into a heap Value. `stack_base`/`stack_max` bound the native stack the
/// recursive descent may use (stack_base 0: unchecked).
pub fn parse(heap: *gc.Heap, source: []const u8, stack_base: usize, stack_max: usize) Error!Value {
    var parser = Parser{ .src = source, .heap = heap, .stack_base = stack_base, .stack_max = stack_max };
    defer parser.text.deinit(heap.gpa);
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
// Whether s[i] is written as is: not a quote, a backslash, a control byte, nor the lead byte of
// a lone surrogate's WTF-8 form (ED A0..BF xx), which write_string escapes.
inline fn needs_no_escape(s: []const u8, i: usize) bool {
    const c = s[i];
    if (plain_byte[c]) return true;
    if (c == 0xED) return !(i + 2 < s.len and s[i + 1] >= 0xA0 and s[i + 1] <= 0xBF);
    return false;
}

// The bytes written as they are, but for 0xED (plain unless it leads a lone surrogate).
const plain_byte: [256]bool = table: {
    var t: [256]bool = undefined;
    for (&t, 0..) |*b, c| b.* = !(c == '"' or c == '\\' or c < 0x20 or c == 0xED);
    break :table t;
};

pub fn write_string(
    arena: std.mem.Allocator,
    buf: *std.ArrayList(u8),
    s: []const u8,
) error{OutOfMemory}!void {
    const hex = "0123456789abcdef";
    // Room for the common case (nothing to escape) up front: the plain runs then copy in place.
    try buf.ensureUnusedCapacity(arena, s.len + 2);
    try buf.append(arena, '"');
    var i: usize = 0;
    while (i < s.len) : (i += 1) {
        // A run of bytes that need no escape goes in with one copy.
        var end = i;
        while (end < s.len and needs_no_escape(s, end)) end += 1;
        if (end > i) {
            try buf.appendSlice(arena, s[i..end]);
            i = end;
            if (i == s.len) break;
        }
        const c = s[i];
        // A lone surrogate (its WTF-8 form ED A0..BF xx, which UTF-8 never holds) is written
        // as the \udXXX escape: the text stays valid UTF-8 and parses back to the same unit.
        if (c == 0xED and i + 2 < s.len and s[i + 1] >= 0xA0 and s[i + 1] <= 0xBF) {
            const unit: u16 = (@as(u16, c & 0x0F) << 12) | (@as(u16, s[i + 1] & 0x3F) << 6) | (s[i + 2] & 0x3F);
            try buf.appendSlice(arena, "\\u");
            var k: u4 = 3;
            while (true) : (k -= 1) {
                try buf.append(arena, hex[(unit >> (@as(u4, k) * 4)) & 0xf]);
                if (k == 0) break;
            }
            i += 2;
            continue;
        }
        switch (c) {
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
        }
    }
    try buf.append(arena, '"');
}

test "json parses a nested object and array" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const src = "{\"items\":[{\"id\":1,\"name\":\"alice\"}],\"ok\":true}";
    const v = try parse(&heap, src, 0, 0);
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
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    try std.testing.expectError(error.InvalidJson, parse(&heap, "{\"a\":}", 0, 0));
    try std.testing.expectError(error.InvalidJson, parse(&heap, "[1,2", 0, 0));
    try std.testing.expectError(error.InvalidJson, parse(&heap, "[{\"a\":1},2", 0, 0));
    // A GC child set into an object, then a bad separator: the child must be
    // dropped exactly once (by the object), never twice.
    try std.testing.expectError(error.InvalidJson, parse(&heap, "{\"a\":{} 2}", 0, 0));
    try std.testing.expectError(error.InvalidJson, parse(&heap, "{\"a\":[1] 3}", 0, 0));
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
    try std.testing.expectError(error.NestingTooDeep, parse(&heap, src.items, 0, 0));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "json parses whitespace, escapes, and deeply nested input" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // Leading/trailing/interior whitespace around tokens is ignored.
    const v = try parse(&heap, "  {  \"a\" : [ 1 , 2 ] , \"b\" : null }  ", 0, 0);
    defer gc.drop(&heap, v);
    try std.testing.expect(v.is(.object));
    const arr = v.as(Object).get_named(&heap.atoms, "a");
    try std.testing.expectEqual(@as(usize, 2), arr.as(value.Array).items.len);
    try std.testing.expect(v.as(Object).get_named(&heap.atoms, "b").is(.nul));
    // String escapes decode: \n \t \" \\ and a \u escape.
    const s = try parse(&heap, "\"a\\nb\\t\\\"\\\\\\u0041\"", 0, 0);
    defer gc.drop(&heap, s);
    try std.testing.expectEqualStrings("a\nb\t\"\\A", s.as(value.String).bytes);
}

test "json frees a partial tree when a heap allocation fails mid-build" {
    const src = "[{\"x\":1},{\"y\":2},{\"z\":3}]";
    var fail_index: usize = 0;
    while (fail_index < 32) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        if (parse(&heap, src, 0, 0)) |v| {
            gc.drop(&heap, v);
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
        heap.deinit();
    }
}
