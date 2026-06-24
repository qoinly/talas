//! A hand-rolled JSON parser that builds the engine's Value tree in an arena.
//! Zero-dependency, recursion bounded by json_depth_max; malformed input is an
//! error the caller surfaces.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const limits = @import("limits.zig");

const Value = value.Value;
const Object = value.Object;

pub const Error = error{
    InvalidJson,
    NestingTooDeep,
    OutOfMemory,
};

const Parser = struct {
    src: []const u8,
    pos: usize = 0,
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
            '"' => .{ .string = try self.parse_string() },
            't' => self.parse_literal("true", .{ .boolean = true }),
            'f' => self.parse_literal("false", .{ .boolean = false }),
            'n' => self.parse_literal("null", .nul),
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
        const obj = try self.arena.create(Object);
        obj.* = .{};
        self.skip_ws();
        if (self.peek() == '}') {
            self.pos += 1;
            return .{ .object = obj };
        }
        while (true) {
            self.skip_ws();
            if (self.peek() != '"') return error.InvalidJson;
            const key = try self.parse_string();
            self.skip_ws();
            if (self.peek() != ':') return error.InvalidJson;
            self.pos += 1;
            try obj.set(self.arena, key, try self.parse_value(depth + 1));
            self.skip_ws();
            switch (self.peek()) {
                ',' => self.pos += 1,
                '}' => {
                    self.pos += 1;
                    return .{ .object = obj };
                },
                else => return error.InvalidJson,
            }
        }
    }

    fn parse_array(self: *Parser, depth: u32) Error!Value {
        assert(self.peek() == '[');
        self.pos += 1;
        var items: std.ArrayList(Value) = .empty;
        self.skip_ws();
        if (self.peek() == ']') {
            self.pos += 1;
            return .{ .array = items.items };
        }
        while (true) {
            try items.append(self.arena, try self.parse_value(depth + 1));
            self.skip_ws();
            switch (self.peek()) {
                ',' => self.pos += 1,
                ']' => {
                    self.pos += 1;
                    return .{ .array = items.items };
                },
                else => return error.InvalidJson,
            }
        }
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
        return .{ .number = n };
    }
};

pub fn parse(arena: std.mem.Allocator, source: []const u8) Error!Value {
    var parser = Parser{ .src = source, .arena = arena };
    const v = try parser.parse_value(0);
    parser.skip_ws();
    if (parser.pos != source.len) return error.InvalidJson;
    return v;
}

test "json parses a nested object and array" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const src = "{\"items\":[{\"id\":1,\"name\":\"alice\"}],\"ok\":true}";
    const v = try parse(arena.allocator(), src);
    try std.testing.expect(v == .object);
    const items = v.object.get("items");
    try std.testing.expect(items == .array);
    try std.testing.expectEqual(@as(usize, 1), items.array.len);
    const first = items.array[0];
    try std.testing.expectEqual(@as(f64, 1), first.object.get("id").number);
    try std.testing.expectEqualStrings("alice", first.object.get("name").string);
    try std.testing.expect(v.object.get("ok").boolean);
}

test "json rejects malformed input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectError(error.InvalidJson, parse(arena.allocator(), "{\"a\":}"));
    try std.testing.expectError(error.InvalidJson, parse(arena.allocator(), "[1,2"));
}

test "json enforces a depth cap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var src: std.ArrayList(u8) = .empty;
    const depth = limits.json_depth_max + 5;
    var i: u32 = 0;
    while (i < depth) : (i += 1) try src.append(a, '[');
    try src.append(a, '1');
    i = 0;
    while (i < depth) : (i += 1) try src.append(a, ']');
    try std.testing.expectError(error.NestingTooDeep, parse(a, src.items));
}
