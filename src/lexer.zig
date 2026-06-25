//! Tokenizer. Source bytes -> a flat token slice, bounded by token_count_max;
//! the caller guarantees the source fits source_bytes_max.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");

pub const Error = error{
    UnexpectedChar,
    UnterminatedString,
    TooManyTokens,
    OutOfMemory,
};

pub const TokenKind = enum {
    ident,
    number,
    string,
    kw_var,
    kw_while,
    kw_for,
    kw_if,
    kw_else,
    kw_function,
    kw_yield,
    kw_async,
    kw_await,
    plus,
    star,
    or_or,
    and_and,
    bang,
    lt,
    gt,
    le,
    ge,
    eq,
    ne,
    assign,
    arrow,
    dot,
    lparen,
    rparen,
    lbracket,
    rbracket,
    lbrace,
    rbrace,
    comma,
    semicolon,
    eof,
};

pub const Token = struct {
    kind: TokenKind,
    text: []const u8 = "",
    number: f64 = 0,
};

const Lexer = struct {
    source: []const u8,
    len: u32,
    pos: u32 = 0,
    arena: std.mem.Allocator,

    fn is_ident_start(c: u8) bool {
        return std.ascii.isAlphabetic(c) or c == '_' or c == '$';
    }

    fn is_ident_part(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_' or c == '$';
    }

    fn next(self: *Lexer) Error!Token {
        self.skip_trivia();
        if (self.pos >= self.len) return .{ .kind = .eof };
        const c = self.source[self.pos];
        switch (c) {
            '+' => return self.punct(.plus),
            '*' => return self.punct(.star),
            '=' => return self.read_eq(),
            '.' => return self.punct(.dot),
            '(' => return self.punct(.lparen),
            ')' => return self.punct(.rparen),
            '[' => return self.punct(.lbracket),
            ']' => return self.punct(.rbracket),
            '{' => return self.punct(.lbrace),
            '}' => return self.punct(.rbrace),
            ',' => return self.punct(.comma),
            ';' => return self.punct(.semicolon),
            '|' => return self.read_or(),
            '&' => return self.read_and(),
            '<' => return self.read_cmp(.lt, .le),
            '>' => return self.read_cmp(.gt, .ge),
            '!' => return self.read_bang(),
            '"', '\'' => return self.read_string(c),
            else => {},
        }
        if (std.ascii.isDigit(c)) return self.read_number();
        if (is_ident_start(c)) return self.read_ident();
        return error.UnexpectedChar;
    }

    fn punct(self: *Lexer, kind: TokenKind) Token {
        assert(self.pos < self.len);
        self.pos += 1;
        return .{ .kind = kind };
    }

    fn skip_trivia(self: *Lexer) void {
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                self.pos += 1;
                continue;
            }
            if (c == '/' and self.pos + 1 < self.len and self.source[self.pos + 1] == '/') {
                while (self.pos < self.len and self.source[self.pos] != '\n') self.pos += 1;
                continue;
            }
            break;
        }
    }

    fn read_eq(self: *Lexer) Token {
        assert(self.source[self.pos] == '=');
        const next1 = if (self.pos + 1 < self.len) self.source[self.pos + 1] else 0;
        if (next1 == '>') {
            self.pos += 2;
            return .{ .kind = .arrow };
        }
        if (next1 == '=') {
            // == and === both map to strict equality in this subset.
            const next2 = if (self.pos + 2 < self.len) self.source[self.pos + 2] else 0;
            self.pos += if (next2 == '=') 3 else 2;
            return .{ .kind = .eq };
        }
        self.pos += 1;
        return .{ .kind = .assign };
    }

    fn read_bang(self: *Lexer) Token {
        assert(self.source[self.pos] == '!');
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '=') {
            const next2 = if (self.pos + 2 < self.len) self.source[self.pos + 2] else 0;
            self.pos += if (next2 == '=') 3 else 2;
            return .{ .kind = .ne };
        }
        self.pos += 1;
        return .{ .kind = .bang };
    }

    fn read_cmp(self: *Lexer, single: TokenKind, with_eq: TokenKind) Token {
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '=') {
            self.pos += 2;
            return .{ .kind = with_eq };
        }
        self.pos += 1;
        return .{ .kind = single };
    }

    fn read_and(self: *Lexer) Error!Token {
        assert(self.source[self.pos] == '&');
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '&') {
            self.pos += 2;
            return .{ .kind = .and_and };
        }
        return error.UnexpectedChar;
    }

    fn read_or(self: *Lexer) Error!Token {
        assert(self.source[self.pos] == '|');
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '|') {
            self.pos += 2;
            return .{ .kind = .or_or };
        }
        return error.UnexpectedChar;
    }

    fn read_ident(self: *Lexer) Token {
        const start = self.pos;
        while (self.pos < self.len and is_ident_part(self.source[self.pos])) self.pos += 1;
        const text = self.source[start..self.pos];
        assert(text.len > 0);
        return .{ .kind = keyword_kind(text), .text = text };
    }

    // Keywords are matched by length first, so an identifier whose length matches
    // no keyword (the common case) skips every string compare.
    fn keyword_kind(text: []const u8) TokenKind {
        const eql = std.mem.eql;
        return switch (text.len) {
            2 => if (eql(u8, text, "if")) .kw_if else .ident,
            3 => if (eql(u8, text, "var"))
                .kw_var
            else if (eql(u8, text, "for"))
                .kw_for
            else
                .ident,
            4 => if (eql(u8, text, "else")) .kw_else else .ident,
            // Four length-5 keywords; dispatch on the first byte so a non-keyword
            // identifier (the common case) does at most one full compare.
            5 => switch (text[0]) {
                'w' => if (eql(u8, text, "while")) .kw_while else .ident,
                'y' => if (eql(u8, text, "yield")) .kw_yield else .ident,
                'a' => if (eql(u8, text, "async"))
                    .kw_async
                else if (eql(u8, text, "await"))
                    .kw_await
                else
                    .ident,
                else => .ident,
            },
            8 => if (eql(u8, text, "function")) .kw_function else .ident,
            else => .ident,
        };
    }

    fn read_number(self: *Lexer) Token {
        const start = self.pos;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (!std.ascii.isDigit(c) and c != '.') break;
            self.pos += 1;
        }
        const text = self.source[start..self.pos];
        assert(text.len > 0);
        const n = std.fmt.parseFloat(f64, text) catch 0;
        return .{ .kind = .number, .text = text, .number = n };
    }

    fn read_string(self: *Lexer, quote: u8) Error!Token {
        assert(quote == '"' or quote == '\'');
        self.pos += 1;
        var buf: std.ArrayList(u8) = .empty;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == quote) {
                self.pos += 1;
                return .{ .kind = .string, .text = buf.items };
            }
            if (c == '\\' and self.pos + 1 < self.len) {
                self.pos += 1;
                try buf.append(self.arena, decode_escape(self.source[self.pos]));
                self.pos += 1;
                continue;
            }
            try buf.append(self.arena, c);
            self.pos += 1;
        }
        return error.UnterminatedString;
    }

    fn decode_escape(e: u8) u8 {
        return switch (e) {
            'n' => '\n',
            't' => '\t',
            'r' => '\r',
            else => e,
        };
    }
};

pub fn tokenize(arena: std.mem.Allocator, source: []const u8) Error![]Token {
    assert(source.len <= limits.source_bytes_max);
    var lexer = Lexer{ .source = source, .len = @intCast(source.len), .arena = arena };
    var tokens: std.ArrayList(Token) = .empty;
    // Pre-size once so the bump arena keeps no doubled-then-abandoned buffers.
    try tokens.ensureTotalCapacityPrecise(arena, @min(lexer.len / 2 + 16, limits.token_count_max));
    while (true) {
        if (tokens.items.len >= limits.token_count_max) return error.TooManyTokens;
        const token = try lexer.next();
        try tokens.append(arena, token);
        if (token.kind == .eof) break;
    }
    assert(tokens.items.len > 0);
    return tokens.items;
}

test "tokenize maps punctuation and keywords" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokens = try tokenize(arena.allocator(), "var x = 1 + 2;");
    const want = [_]TokenKind{
        .kw_var, .ident, .assign, .number, .plus, .number, .semicolon, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
}

test "tokenize treats || as one token and rejects a lone |" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "x || y");
    try std.testing.expectEqual(TokenKind.or_or, tokens[1].kind);
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "x | y"));
}

test "tokenize decodes string escapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokens = try tokenize(arena.allocator(), "\"a\\nb\"");
    try std.testing.expectEqual(TokenKind.string, tokens[0].kind);
    try std.testing.expectEqualStrings("a\nb", tokens[0].text);
}

test "tokenize maps brackets" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokens = try tokenize(arena.allocator(), "a[0]");
    const want = [_]TokenKind{ .ident, .lbracket, .number, .rbracket, .eof };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
}
