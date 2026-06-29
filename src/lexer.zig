//! Tokenizer. Source bytes -> a flat token slice, bounded by token_count_max;
//! the caller guarantees the source fits source_bytes_max.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");

pub const Error = error{
    UnexpectedChar,
    // Input ended inside a token (an unclosed string). The REPL reads this as
    // "incomplete, ask for more" rather than a syntax error.
    UnexpectedEof,
    TooManyTokens,
    OutOfMemory,
};

/// A token's kind and its byte span in the ORIGINAL source. Produced by the
/// best-effort tokenize_spans pass for syntax highlighting and `.tokens`.
pub const Span = struct { kind: TokenKind, start: u32, len: u32 };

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
    kw_true,
    kw_false,
    kw_null,
    kw_undefined,
    kw_const,
    kw_let,
    kw_typeof,
    kw_return,
    kw_this,
    kw_new,
    kw_instanceof,
    kw_throw,
    kw_try,
    kw_catch,
    kw_finally,
    kw_switch,
    kw_case,
    kw_default,
    kw_break,
    kw_continue,
    kw_do,
    kw_in,
    kw_delete,
    kw_void,
    plus,
    minus,
    star,
    star_star, // ** (exponent)
    slash,
    percent,
    plus_eq,
    minus_eq,
    star_eq,
    slash_eq,
    percent_eq,
    plus_plus,
    minus_minus,
    or_or,
    and_and,
    bang,
    lt,
    gt,
    le,
    ge,
    eq, // == (abstract equality)
    ne, // != (abstract inequality)
    strict_eq, // === (strict equality)
    strict_ne, // !== (strict inequality)
    assign,
    arrow,
    dot,
    // `...` - the rest/spread marker (a destructuring rest element `[a, ...r]` / `{...r}`).
    dotdotdot,
    lparen,
    rparen,
    lbracket,
    rbracket,
    lbrace,
    rbrace,
    comma,
    semicolon,
    question,
    colon,
    eof,
};

/// Whether `kind` is a reserved-word token (the contiguous kw_var..kw_void range). A
/// reserved word is not an identifier, but it IS a valid property name after `.` (so
/// `Symbol.for` / `o.default` parse), where the parser consults this.
pub fn is_keyword(kind: TokenKind) bool {
    return @intFromEnum(kind) >= @intFromEnum(TokenKind.kw_var) and
        @intFromEnum(kind) <= @intFromEnum(TokenKind.kw_void);
}

pub const Token = struct {
    kind: TokenKind,
    text: []const u8 = "",
    number: f64 = 0,
    // Byte offset of the token's start in the original source, for error positions.
    pos: u32 = 0,
};

/// Where a tokenize/parse run failed: a byte offset into the original source. The
/// run path passes one to tokenize_diag/parse_diag so the engine can report WHERE
/// in its error message; it is left untouched on success.
/// Front-end output metadata: the offending token's source offset (for a
/// positioned error), and whether the program defines any function (an arrow or
/// `function`). The engine uses has_functions to decide whether the run needs a
/// durable Program (closures escaping the per-run arena) or the fast scratch path.
pub const Diagnostic = struct { pos: u32 = 0, has_functions: bool = false };

const Lexer = struct {
    source: []const u8,
    len: u32,
    pos: u32 = 0,
    arena: std.mem.Allocator,
    // The span pass scans strings without decoding (zero allocation), so the
    // per-keystroke highlighter never touches an allocator.
    scan_only: bool = false,

    fn is_ident_start(c: u8) bool {
        return std.ascii.isAlphabetic(c) or c == '_' or c == '$';
    }

    fn is_ident_part(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_' or c == '$';
    }

    fn next(self: *Lexer) Error!Token {
        self.skip_trivia();
        const start = self.pos;
        if (self.pos >= self.len) return .{ .kind = .eof, .pos = start };
        var tok = try self.scan_token();
        tok.pos = start;
        return tok;
    }

    // Reads the token at the current position (skip_trivia already ran); next()
    // stamps it with its start offset. On a bad byte the lexer position is left at
    // the offending char so tokenize_diag can report where the run failed.
    fn scan_token(self: *Lexer) Error!Token {
        const c = self.source[self.pos];
        switch (c) {
            // `+`/`-` each fan out to three: the operator, its `=` compound form,
            // and its doubled `++`/`--`. The others only take a trailing `=`.
            '+' => return self.read_plus_minus('+', .plus, .plus_eq, .plus_plus),
            '-' => return self.read_plus_minus('-', .minus, .minus_eq, .minus_minus),
            '*' => return self.read_star(),
            // A `//` comment was already consumed by skip_trivia, so a `/` here
            // is the division operator (or `/=`).
            '/' => return self.read_op_eq(.slash, .slash_eq),
            '%' => return self.read_op_eq(.percent, .percent_eq),
            '=' => return self.read_eq(),
            '.' => return self.read_dot(),
            '(' => return self.punct(.lparen),
            ')' => return self.punct(.rparen),
            '[' => return self.punct(.lbracket),
            ']' => return self.punct(.rbracket),
            '{' => return self.punct(.lbrace),
            '}' => return self.punct(.rbrace),
            ',' => return self.punct(.comma),
            ';' => return self.punct(.semicolon),
            '?' => return self.punct(.question),
            ':' => return self.punct(.colon),
            '|' => return self.read_or(),
            '&' => return self.read_and(),
            '<' => return self.read_op_eq(.lt, .le),
            '>' => return self.read_op_eq(.gt, .ge),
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

    // `.`: the bare member dot, or `...` (the rest/spread marker). `...` is matched as one
    // token so a destructuring rest `[a, ...r]` reads cleanly; a lone `.` stays the dot.
    fn read_dot(self: *Lexer) Token {
        assert(self.source[self.pos] == '.');
        if (self.pos + 2 < self.len and
            self.source[self.pos + 1] == '.' and self.source[self.pos + 2] == '.')
        {
            self.pos += 3;
            return .{ .kind = .dotdotdot };
        }
        return self.punct(.dot);
    }

    fn read_eq(self: *Lexer) Token {
        assert(self.source[self.pos] == '=');
        const next1 = if (self.pos + 1 < self.len) self.source[self.pos + 1] else 0;
        if (next1 == '>') {
            self.pos += 2;
            return .{ .kind = .arrow };
        }
        if (next1 == '=') {
            // `===` is strict equality; `==` is abstract equality (a distinct token/op).
            const next2 = if (self.pos + 2 < self.len) self.source[self.pos + 2] else 0;
            const strict = next2 == '=';
            self.pos += if (strict) 3 else 2;
            return .{ .kind = if (strict) .strict_eq else .eq };
        }
        self.pos += 1;
        return .{ .kind = .assign };
    }

    fn read_bang(self: *Lexer) Token {
        assert(self.source[self.pos] == '!');
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '=') {
            // `!==` is strict inequality; `!=` is abstract inequality (a distinct token/op).
            const next2 = if (self.pos + 2 < self.len) self.source[self.pos + 2] else 0;
            const strict = next2 == '=';
            self.pos += if (strict) 3 else 2;
            return .{ .kind = if (strict) .strict_ne else .ne };
        }
        self.pos += 1;
        return .{ .kind = .bang };
    }

    // `*`: the bare operator, the `**` exponent, or the `*=` compound form. `**` is matched
    // before `*=`, so `**` never reads as two `*` tokens.
    fn read_star(self: *Lexer) Token {
        const next1 = if (self.pos + 1 < self.len) self.source[self.pos + 1] else 0;
        if (next1 == '*') {
            self.pos += 2;
            return .{ .kind = .star_star };
        }
        if (next1 == '=') {
            self.pos += 2;
            return .{ .kind = .star_eq };
        }
        self.pos += 1;
        return .{ .kind = .star };
    }

    fn read_op_eq(self: *Lexer, single: TokenKind, with_eq: TokenKind) Token {
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '=') {
            self.pos += 2;
            return .{ .kind = with_eq };
        }
        self.pos += 1;
        return .{ .kind = single };
    }

    // `+` / `-`: the bare operator, the `=` compound form, or the doubled `++`/`--`.
    fn read_plus_minus(
        self: *Lexer,
        ch: u8,
        single: TokenKind,
        with_eq: TokenKind,
        doubled: TokenKind,
    ) Token {
        const next1 = if (self.pos + 1 < self.len) self.source[self.pos + 1] else 0;
        if (next1 == '=') {
            self.pos += 2;
            return .{ .kind = with_eq };
        }
        if (next1 == ch) {
            self.pos += 2;
            return .{ .kind = doubled };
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
            2 => if (eql(u8, text, "if"))
                .kw_if
            else if (eql(u8, text, "in"))
                .kw_in
            else if (eql(u8, text, "do"))
                .kw_do
            else
                .ident,
            3 => if (eql(u8, text, "var"))
                .kw_var
            else if (eql(u8, text, "for"))
                .kw_for
            else if (eql(u8, text, "let"))
                .kw_let
            else if (eql(u8, text, "new"))
                .kw_new
            else if (eql(u8, text, "try"))
                .kw_try
            else
                .ident,
            4 => switch (text[0]) {
                'e' => if (eql(u8, text, "else")) .kw_else else .ident,
                // `true` and `this` share the first byte; both need a full compare.
                't' => if (eql(u8, text, "true"))
                    .kw_true
                else if (eql(u8, text, "this"))
                    .kw_this
                else
                    .ident,
                'n' => if (eql(u8, text, "null")) .kw_null else .ident,
                'c' => if (eql(u8, text, "case")) .kw_case else .ident,
                'v' => if (eql(u8, text, "void")) .kw_void else .ident,
                else => .ident,
            },
            // Length-5 keywords; dispatch on the first byte so a non-keyword
            // identifier (the common case) does at most one full compare.
            5 => switch (text[0]) {
                'w' => if (eql(u8, text, "while")) .kw_while else .ident,
                'y' => if (eql(u8, text, "yield")) .kw_yield else .ident,
                'f' => if (eql(u8, text, "false")) .kw_false else .ident,
                // `const` and `catch` share the first byte; both need a full compare.
                'c' => if (eql(u8, text, "const"))
                    .kw_const
                else if (eql(u8, text, "catch"))
                    .kw_catch
                else
                    .ident,
                'a' => if (eql(u8, text, "async"))
                    .kw_async
                else if (eql(u8, text, "await"))
                    .kw_await
                else
                    .ident,
                'b' => if (eql(u8, text, "break")) .kw_break else .ident,
                't' => if (eql(u8, text, "throw")) .kw_throw else .ident,
                else => .ident,
            },
            6 => switch (text[0]) {
                't' => if (eql(u8, text, "typeof")) .kw_typeof else .ident,
                'r' => if (eql(u8, text, "return")) .kw_return else .ident,
                's' => if (eql(u8, text, "switch")) .kw_switch else .ident,
                'd' => if (eql(u8, text, "delete")) .kw_delete else .ident,
                else => .ident,
            },
            7 => switch (text[0]) {
                'd' => if (eql(u8, text, "default")) .kw_default else .ident,
                'f' => if (eql(u8, text, "finally")) .kw_finally else .ident,
                else => .ident,
            },
            8 => if (eql(u8, text, "function"))
                .kw_function
            else if (eql(u8, text, "continue"))
                .kw_continue
            else
                .ident,
            9 => if (eql(u8, text, "undefined")) .kw_undefined else .ident,
            10 => if (eql(u8, text, "instanceof")) .kw_instanceof else .ident,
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
        if (self.scan_only) {
            while (self.pos < self.len) {
                const c = self.source[self.pos];
                if (c == quote) {
                    self.pos += 1;
                    return .{ .kind = .string };
                }
                self.pos += if (c == '\\' and self.pos + 1 < self.len) 2 else 1;
            }
            return error.UnexpectedEof;
        }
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
        return error.UnexpectedEof;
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
    var diag: Diagnostic = .{};
    return tokenize_diag(arena, source, &diag);
}

/// As `tokenize`, but records the byte offset of a lexer failure into `diag` so
/// the caller can report WHERE the run failed; `diag` is untouched on success.
pub fn tokenize_diag(
    arena: std.mem.Allocator,
    source: []const u8,
    diag: *Diagnostic,
) Error![]Token {
    assert(source.len <= limits.source_bytes_max);
    var lexer = Lexer{ .source = source, .len = @intCast(source.len), .arena = arena };
    var tokens: std.ArrayList(Token) = .empty;
    // Pre-size once so the bump arena keeps no doubled-then-abandoned buffers.
    try tokens.ensureTotalCapacityPrecise(arena, @min(lexer.len / 2 + 16, limits.token_count_max));
    while (true) {
        if (tokens.items.len >= limits.token_count_max) {
            diag.pos = lexer.pos;
            return error.TooManyTokens;
        }
        const token = lexer.next() catch |err| {
            diag.pos = lexer.pos;
            return err;
        };
        try tokens.append(arena, token);
        if (token.kind == .eof) break;
    }
    assert(tokens.items.len > 0);
    return tokens.items;
}

/// Best-effort token spans over the ORIGINAL source, allocation-free, into the
/// caller's buffer; returns the count (<= out.len). An open string yields an
/// in-progress span instead of an error, and an unexpected byte is skipped (a gap
/// the caller renders in the default color). REPL-only (highlighting, `.tokens`);
/// the run() path uses `tokenize`, which decodes and rejects bad input.
pub fn tokenize_spans(source: []const u8, out: []Span) usize {
    assert(source.len <= limits.source_bytes_max);
    var lexer = Lexer{
        .source = source,
        .len = @intCast(source.len),
        .arena = undefined, // scan_only never allocates
        .scan_only = true,
    };
    var n: usize = 0;
    while (n < out.len) {
        lexer.skip_trivia();
        const start = lexer.pos;
        if (start >= lexer.len) break;
        const tok = lexer.next() catch |err| switch (err) {
            error.UnexpectedEof => {
                // An open string: emit the in-progress span (quote to EOF), done.
                out[n] = .{ .kind = .string, .start = start, .len = lexer.len - start };
                n += 1;
                break;
            },
            else => {
                lexer.pos = start + 1; // skip the unexpected byte; no span for it
                continue;
            },
        };
        if (tok.kind == .eof) break;
        assert(lexer.pos > start);
        out[n] = .{ .kind = tok.kind, .start = start, .len = lexer.pos - start };
        n += 1;
    }
    return n;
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

test "tokenize maps the exception/oop/switch keywords, and this vs true" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const src = "this new instanceof throw try catch finally switch case default break";
    const tokens = try tokenize(a, src);
    const want = [_]TokenKind{
        .kw_this,    .kw_new,    .kw_instanceof, .kw_throw,   .kw_try,   .kw_catch,
        .kw_finally, .kw_switch, .kw_case,       .kw_default, .kw_break, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
    // The first-byte collisions stay distinct: `this`/`true`, `catch`/`const`.
    const pairs = try tokenize(a, "this true catch const newish thrower");
    try std.testing.expectEqual(TokenKind.kw_this, pairs[0].kind);
    try std.testing.expectEqual(TokenKind.kw_true, pairs[1].kind);
    try std.testing.expectEqual(TokenKind.kw_catch, pairs[2].kind);
    try std.testing.expectEqual(TokenKind.kw_const, pairs[3].kind);
    // A longer identifier that merely starts with a keyword stays an identifier.
    try std.testing.expectEqual(TokenKind.ident, pairs[4].kind);
    try std.testing.expectEqual(TokenKind.ident, pairs[5].kind);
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

test "an unterminated string is UnexpectedEof, not a syntax error" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectError(error.UnexpectedEof, tokenize(arena.allocator(), "\"abc"));
}

test "tokenize_spans records byte spans best-effort, no allocation" {
    var buf: [16]Span = undefined;
    const n = tokenize_spans("var x = 12;", &buf);
    try std.testing.expectEqual(@as(usize, 5), n);
    try std.testing.expectEqual(TokenKind.kw_var, buf[0].kind);
    try std.testing.expectEqual(@as(u32, 0), buf[0].start);
    try std.testing.expectEqual(@as(u32, 3), buf[0].len);
    try std.testing.expectEqual(TokenKind.number, buf[3].kind);
    try std.testing.expectEqual(@as(u32, 8), buf[3].start);
    try std.testing.expectEqual(@as(u32, 2), buf[3].len);
}

test "tokenize_spans yields an in-progress span for an open string" {
    var buf: [16]Span = undefined;
    const n = tokenize_spans("x + \"abc", &buf); // the string is never closed
    try std.testing.expectEqual(@as(usize, 3), n);
    try std.testing.expectEqual(TokenKind.string, buf[2].kind);
    try std.testing.expectEqual(@as(u32, 4), buf[2].start);
    try std.testing.expectEqual(@as(u32, 4), buf[2].len);
}
