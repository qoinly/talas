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
    // Template interpolations nested past the lexer's bounded `${` stack - a REAL
    // check (the parser reports the same name for its own nesting cap).
    NestingTooDeep,
    OutOfMemory,
};

/// A token's kind and its byte span in the ORIGINAL source. Produced by the
/// best-effort tokenize_spans pass for syntax highlighting and `.tokens`.
pub const Span = struct { kind: TokenKind, start: u32, len: u32 };

pub const TokenKind = enum {
    ident,
    // A `#name` private identifier (a class-body private member reference).
    private_name,
    number,
    string,
    // Template literal chunks, emitted by the mode-aware scanner: `t` (full),
    // `t${ (head), }t${ (middle), }t` (tail). The text is the COOKED chunk.
    template_full,
    template_head,
    template_middle,
    template_tail,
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
    kw_class,
    kw_super,
    kw_extends,
    kw_case,
    kw_default,
    kw_break,
    kw_continue,
    kw_do,
    kw_in,
    kw_delete,
    kw_import,
    kw_export,
    kw_void,
    regex,
    plus,
    minus,
    star,
    star_star, // ** (exponent)
    slash,
    percent,
    star_star_eq,
    plus_eq,
    minus_eq,
    star_eq,
    slash_eq,
    percent_eq,
    amp,
    pipe,
    caret,
    tilde,
    amp_eq,
    pipe_eq,
    caret_eq,
    lt_lt,
    gt_gt,
    gt_gt_gt,
    lt_lt_eq,
    gt_gt_eq,
    gt_gt_gt_eq,
    plus_plus,
    minus_minus,
    or_or,
    and_and,
    or_or_eq,
    and_and_eq,
    question_question_eq,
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
    question_question,
    question_dot,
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
    // A regex token's flag-run length; the letters sit in the source right
    // after `text` and its closing slash, so a LENGTH recovers them without
    // widening every token by another slice (16 bytes on the hot lex path).
    flags_len: u8 = 0,
    line_before: bool = false,

    pub fn regex_flags(self: Token) []const u8 {
        assert(self.kind == .regex);
        assert(self.text.len > 0 or self.flags_len == 0); // an empty regex has no flags
        return (self.text.ptr + self.text.len + 1)[0..self.flags_len];
    }
};

// Real regex flags are at most a handful of letters; the cap keeps the token's
// u8 length honest as a REAL check (a longer run is malformed input).
pub const regex_flags_max: u32 = 255;

/// Where a tokenize/parse run failed: a byte offset into the original source. The
/// run path passes one to tokenize_diag/parse_diag so the engine can report WHERE
/// in its error message; it is left untouched on success.
/// Front-end output metadata: the offending token's source offset (for a
/// positioned error), and whether the program defines any function (an arrow or
/// `function`). The engine uses has_functions to decide whether the run needs a
/// durable Program (closures escaping the per-run arena) or the fast scratch path.
pub const Diagnostic = struct { pos: u32 = 0, has_functions: bool = false };

const Lexer = struct {
    const PendingBody = struct { after_close: bool, paren_depth: u32 };

    source: []const u8,
    len: u32,
    pos: u32 = 0,
    arena: std.mem.Allocator,
    // The span pass scans strings without decoding (zero allocation), so the
    // per-keystroke highlighter never touches an allocator.
    scan_only: bool = false,
    regex_allowed: bool = true,
    prev_kind: ?TokenKind = null,
    paren_is_control: [limits.parse_depth_max]bool = undefined,
    paren_depth: u32 = 0,
    brace_is_block: [limits.parse_depth_max]bool = undefined,
    brace_depth: u32 = 0,
    pending_bodies: [limits.parse_depth_max]PendingBody = undefined,
    pending_body_count: u32 = 0,
    // Open template literals awaiting their next chunk: each entry is the brace
    // depth at its `${`, so the matching `}` resumes template scanning instead of
    // closing a block. Overflow is a REAL error (push_template), not a wrap.
    template_braces: [limits.parse_depth_max]u32 = undefined,
    template_depth: u32 = 0,
    pending_async_decl: ?bool = null,
    pending_function_decl: ?bool = null,

    fn is_line_terminator(c: u8) bool {
        return c == '\n' or c == '\r';
    }

    fn is_ident_start(c: u8) bool {
        return std.ascii.isAlphabetic(c) or c == '_' or c == '$' or is_non_ascii_ident_byte(c);
    }

    fn is_ident_part(c: u8) bool {
        return std.ascii.isAlphanumeric(c) or c == '_' or c == '$' or is_non_ascii_ident_byte(c);
    }

    fn is_non_ascii_ident_byte(c: u8) bool {
        return c >= 0x80;
    }

    const UniSpace = struct { len: u32, terminator: bool };

    // The multi-byte trivia the spec separates from identifiers: the common Zs
    // spaces (NBSP is ubiquitous in web-pasted source), the BOM, and the two
    // Unicode line terminators. Everything else >= 0x80 stays an identifier
    // byte (the pragmatic v1 documented in the arc report).
    fn unicode_space(self: *const Lexer) UniSpace {
        assert(self.pos < self.len);
        const s = self.source[self.pos..];
        assert(s[0] >= 0x80);
        if (s.len >= 2 and s[0] == 0xC2 and s[1] == 0xA0) {
            return .{ .len = 2, .terminator = false };
        }
        if (s.len >= 3 and s[0] == 0xE2 and s[1] == 0x80) {
            if (s[2] == 0xA8 or s[2] == 0xA9) return .{ .len = 3, .terminator = true };
            if ((s[2] >= 0x80 and s[2] <= 0x8A) or s[2] == 0xAF) {
                return .{ .len = 3, .terminator = false };
            }
        }
        if (s.len >= 3 and s[0] == 0xE2 and s[1] == 0x81 and s[2] == 0x9F) {
            return .{ .len = 3, .terminator = false };
        }
        if (s.len >= 3 and s[0] == 0xE3 and s[1] == 0x80 and s[2] == 0x80) {
            return .{ .len = 3, .terminator = false };
        }
        if (s.len >= 3 and s[0] == 0xEF and s[1] == 0xBB and s[2] == 0xBF) {
            return .{ .len = 3, .terminator = false };
        }
        return .{ .len = 0, .terminator = false };
    }

    fn next(self: *Lexer) Error!Token {
        const line_before = try self.skip_trivia();
        const start = self.pos;
        if (self.pos >= self.len) {
            return .{ .kind = .eof, .pos = start, .line_before = line_before };
        }
        var tok = try self.scan_token();
        tok.pos = start;
        tok.line_before = line_before;
        self.regex_allowed = self.regex_allowed_after(tok.kind);
        self.prev_kind = tok.kind;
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
            '/' => return if (self.regex_allowed)
                self.read_regex()
            else
                self.read_op_eq(.slash, .slash_eq),
            '%' => return self.read_op_eq(.percent, .percent_eq),
            '=' => return self.read_eq(),
            '.' => return self.read_dot(),
            '(' => return self.punct(.lparen),
            ')' => return self.punct(.rparen),
            '[' => return self.punct(.lbracket),
            ']' => return self.punct(.rbracket),
            '{' => return self.punct(.lbrace),
            '}' => {
                // Inside an open `${ }` whose inner braces are balanced, the `}`
                // resumes the suspended template instead of closing a block.
                if (self.template_depth > 0 and
                    self.template_braces[self.template_depth - 1] == self.brace_depth)
                {
                    self.template_depth -= 1;
                    self.pos += 1;
                    return self.read_template_chunk(false);
                }
                return self.punct(.rbrace);
            },
            ',' => return self.punct(.comma),
            ';' => return self.punct(.semicolon),
            '?' => return self.read_question(),
            ':' => return self.punct(.colon),
            '|' => return self.read_or(),
            '&' => return self.read_and(),
            '^' => return self.read_op_eq(.caret, .caret_eq),
            '~' => return self.punct(.tilde),
            '<' => return self.read_lt(),
            '>' => return self.read_gt(),
            '!' => return self.read_bang(),
            '"', '\'' => return self.read_string(c),
            '`' => return self.read_template_chunk(true),
            '#' => return self.read_private(),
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

    fn skip_trivia(self: *Lexer) Error!bool {
        var line_before = false;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == ' ' or c == '\t' or c == '\r' or c == '\n') {
                line_before = line_before or is_line_terminator(c);
                self.pos += 1;
                continue;
            }
            if (c >= 0x80) {
                const w = self.unicode_space();
                if (w.len == 0) break;
                line_before = line_before or w.terminator;
                self.pos += w.len;
                continue;
            }
            if (c == '/' and self.pos + 1 < self.len and self.source[self.pos + 1] == '/') {
                while (self.pos < self.len and !is_line_terminator(self.source[self.pos])) {
                    self.pos += 1;
                }
                continue;
            }
            if (c == '/' and self.pos + 1 < self.len and self.source[self.pos + 1] == '*') {
                const block_has_line = try self.skip_block_comment();
                line_before = line_before or block_has_line;
                continue;
            }
            break;
        }
        return line_before;
    }

    fn skip_block_comment(self: *Lexer) Error!bool {
        assert(self.pos + 1 < self.len);
        assert(self.source[self.pos] == '/');
        assert(self.source[self.pos + 1] == '*');
        const start = self.pos;
        var has_line = false;
        self.pos += 2;
        while (self.pos + 1 < self.len) {
            assert(self.pos <= self.len);
            if (self.source[self.pos] == '*' and self.source[self.pos + 1] == '/') {
                self.pos += 2;
                assert(self.pos <= self.len);
                return has_line;
            }
            has_line = has_line or is_line_terminator(self.source[self.pos]);
            self.pos += 1;
        }
        // More input CAN complete a block comment, so the REPL's
        // keep-reading category applies (the regex case is the opposite).
        self.pos = start;
        return error.UnexpectedEof;
    }

    // `.`: the bare member dot, `...` rest/spread, or a leading-dot number like `.5`.
    fn read_dot(self: *Lexer) Error!Token {
        assert(self.source[self.pos] == '.');
        if (self.pos + 2 < self.len and
            self.source[self.pos + 1] == '.' and self.source[self.pos + 2] == '.')
        {
            self.pos += 3;
            return .{ .kind = .dotdotdot };
        }
        if (self.pos + 1 < self.len and std.ascii.isDigit(self.source[self.pos + 1])) {
            return self.read_leading_dot_number();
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

    // `*`: the bare operator, `**` exponent, `*=` or `**=` compound forms. Longest matches
    // win, so `**=` never splits as `**` then `=`.
    fn read_star(self: *Lexer) Token {
        const next1 = if (self.pos + 1 < self.len) self.source[self.pos + 1] else 0;
        if (next1 == '*') {
            if (self.pos + 2 < self.len and self.source[self.pos + 2] == '=') {
                self.pos += 3;
                return .{ .kind = .star_star_eq };
            }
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

    fn read_lt(self: *Lexer) Token {
        assert(self.source[self.pos] == '<');
        const next1 = if (self.pos + 1 < self.len) self.source[self.pos + 1] else 0;
        if (next1 == '<') {
            if (self.pos + 2 < self.len and self.source[self.pos + 2] == '=') {
                self.pos += 3;
                return .{ .kind = .lt_lt_eq };
            }
            self.pos += 2;
            return .{ .kind = .lt_lt };
        }
        if (next1 == '=') {
            self.pos += 2;
            return .{ .kind = .le };
        }
        self.pos += 1;
        return .{ .kind = .lt };
    }

    fn read_gt(self: *Lexer) Token {
        assert(self.source[self.pos] == '>');
        const next1 = if (self.pos + 1 < self.len) self.source[self.pos + 1] else 0;
        if (next1 == '>') {
            const next2 = if (self.pos + 2 < self.len) self.source[self.pos + 2] else 0;
            if (next2 == '>') {
                if (self.pos + 3 < self.len and self.source[self.pos + 3] == '=') {
                    self.pos += 4;
                    return .{ .kind = .gt_gt_gt_eq };
                }
                self.pos += 3;
                return .{ .kind = .gt_gt_gt };
            }
            if (next2 == '=') {
                self.pos += 3;
                return .{ .kind = .gt_gt_eq };
            }
            self.pos += 2;
            return .{ .kind = .gt_gt };
        }
        if (next1 == '=') {
            self.pos += 2;
            return .{ .kind = .ge };
        }
        self.pos += 1;
        return .{ .kind = .gt };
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
            return self.trailing_eq(.and_and, .and_and_eq);
        }
        return self.read_op_eq(.amp, .amp_eq);
    }

    fn read_or(self: *Lexer) Error!Token {
        assert(self.source[self.pos] == '|');
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '|') {
            self.pos += 2;
            return self.trailing_eq(.or_or, .or_or_eq);
        }
        return self.read_op_eq(.pipe, .pipe_eq);
    }

    // A template literal chunk: from just past the opening backtick (or the `}` that
    // resumed an interpolation) to the closing backtick (full/tail) or the next `${`
    // (head/middle). Cooked like a string (escapes decode); a literal <CR>/<CRLF>
    // normalizes to <LF> per spec. The raw form is not kept - tagged templates,
    // the only consumer of raw chunks, reject at parse.
    fn read_template_chunk(self: *Lexer, opening: bool) Error!Token {
        if (opening) {
            assert(self.pos < self.len);
            assert(self.source[self.pos] == '`');
            self.pos += 1;
        }
        if (self.scan_only) return self.scan_template_chunk(opening);
        var buf: std.ArrayList(u8) = .empty;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == '`') {
                self.pos += 1;
                const kind: TokenKind = if (opening) .template_full else .template_tail;
                return .{ .kind = kind, .text = buf.items };
            }
            if (c == '$' and self.pos + 1 < self.len and self.source[self.pos + 1] == '{') {
                try self.push_template();
                self.pos += 2;
                const kind: TokenKind = if (opening) .template_head else .template_middle;
                return .{ .kind = kind, .text = buf.items };
            }
            if (c == '\\') {
                try self.read_escape(&buf);
                continue;
            }
            if (c == '\r') {
                try buf.append(self.arena, '\n');
                const crlf = self.pos + 1 < self.len and self.source[self.pos + 1] == '\n';
                self.pos += if (crlf) 2 else 1;
                continue;
            }
            try buf.append(self.arena, c);
            self.pos += 1;
        }
        return error.UnexpectedEof;
    }

    // The span-pass twin of read_template_chunk: walk to the chunk's terminator
    // without decoding or allocating, keeping the `${` stack in step so the `}`
    // interception works for the highlighter too.
    fn scan_template_chunk(self: *Lexer, opening: bool) Error!Token {
        assert(self.scan_only);
        assert(self.pos <= self.len);
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == '`') {
                self.pos += 1;
                return .{ .kind = if (opening) .template_full else .template_tail };
            }
            if (c == '$' and self.pos + 1 < self.len and self.source[self.pos + 1] == '{') {
                try self.push_template();
                self.pos += 2;
                return .{ .kind = if (opening) .template_head else .template_middle };
            }
            self.pos += if (c == '\\' and self.pos + 1 < self.len) 2 else 1;
        }
        return error.UnexpectedEof;
    }

    // Record the `${` so the matching `}` resumes the template instead of closing a
    // block. The cap is a REAL check: deeper nesting is a loud syntax error.
    fn push_template(self: *Lexer) Error!void {
        assert(self.pos + 1 < self.len);
        assert(self.source[self.pos] == '$');
        assert(self.source[self.pos + 1] == '{');
        if (self.template_depth >= limits.parse_depth_max) return error.NestingTooDeep;
        self.template_braces[self.template_depth] = self.brace_depth;
        self.template_depth += 1;
    }

    fn read_question(self: *Lexer) Error!Token {
        assert(self.source[self.pos] == '?');
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '?') {
            self.pos += 2;
            return self.trailing_eq(.question_question, .question_question_eq);
        }
        // `?.` is optional chaining UNLESS a digit follows: `x?.5:y` stays the
        // ternary with the number .5, per spec.
        if (self.pos + 1 < self.len and self.source[self.pos + 1] == '.' and
            (self.pos + 2 >= self.len or !std.ascii.isDigit(self.source[self.pos + 2])))
        {
            self.pos += 2;
            return .{ .kind = .question_dot };
        }
        return self.punct(.question);
    }

    // A doubled short-circuit operator already consumed; a trailing `=` upgrades it
    // to its logical-assignment form (`&&=` / `||=` / `??=`).
    fn trailing_eq(self: *Lexer, bare: TokenKind, with_eq: TokenKind) Token {
        assert(self.pos >= 2);
        assert(self.source[self.pos - 1] == self.source[self.pos - 2]);
        if (self.pos < self.len and self.source[self.pos] == '=') {
            self.pos += 1;
            return .{ .kind = with_eq };
        }
        return .{ .kind = bare };
    }

    fn read_regex(self: *Lexer) Error!Token {
        assert(self.source[self.pos] == '/');
        const pattern_start = self.pos + 1;
        self.pos += 1;
        var in_class = false;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            // A regex can never span lines, so a terminator is a HARD error
            // (UnexpectedEof would trap the REPL in can-never-complete reads);
            // the Unicode terminators count too.
            if (is_line_terminator(c) or
                (c >= 0x80 and self.unicode_space().terminator))
            {
                self.pos = pattern_start - 1;
                return error.UnexpectedChar;
            }
            if (c == '\\') {
                if (self.pos + 1 >= self.len) return error.UnexpectedEof;
                if (is_line_terminator(self.source[self.pos + 1])) return error.UnexpectedChar;
                self.pos += 2;
                continue;
            }
            if (c == '[') in_class = true;
            if (c == ']') in_class = false;
            if (c == '/' and !in_class) {
                const pattern = self.source[pattern_start..self.pos];
                self.pos += 1;
                const flags_start = self.pos;
                while (self.pos < self.len and is_ident_part(self.source[self.pos])) self.pos += 1;
                if (self.pos - flags_start > regex_flags_max) return error.UnexpectedChar;
                return .{
                    .kind = .regex,
                    .text = pattern,
                    .flags_len = @intCast(self.pos - flags_start),
                };
            }
            self.pos += 1;
        }
        self.pos = pattern_start - 1;
        return error.UnexpectedEof;
    }

    // Comptime lookup: one array read per token on the hot lex path, instead
    // of a switch (the disambiguation runs for EVERY token).
    const regex_allowed_table = blk: {
        var table = [_]bool{true} ** @typeInfo(TokenKind).@"enum".fields.len;
        for ([_]TokenKind{
            .ident,         .private_name,  .number,  .string,       .regex,
            .kw_true,       .kw_false,      .kw_null, .kw_undefined, .kw_this,
            .rparen,        .rbracket,      .rbrace,  .plus_plus,    .minus_minus,
            // A closed template is a value; an open head/middle stays expression position.
            .template_full, .template_tail,
        }) |k| table[@intFromEnum(k)] = false;
        break :blk table;
    };

    fn token_allows_regex_after(kind: TokenKind) bool {
        return regex_allowed_table[@intFromEnum(kind)];
    }

    fn regex_allowed_after(self: *Lexer, kind: TokenKind) bool {
        var allowed = token_allows_regex_after(kind);
        switch (kind) {
            .kw_async => self.pending_async_decl = is_declaration_context(self.prev_kind),
            .kw_function => {
                self.pending_function_decl = if (self.prev_kind == .kw_async)
                    (self.pending_async_decl orelse false)
                else
                    is_declaration_context(self.prev_kind);
                self.pending_async_decl = null;
            },
            .kw_class => self.push_pending_body(is_declaration_context(self.prev_kind)),
            .lparen => {
                self.maybe_push_function_body();
                self.push_paren(is_control_head(self.prev_kind));
            },
            .rparen => {
                if (self.pop_paren()) allowed = true;
            },
            .lbrace => {
                if (self.pop_pending_body()) |after_close| {
                    self.push_brace(after_close);
                } else {
                    self.push_brace(self.is_statement_block(self.prev_kind, self.regex_allowed));
                }
            },
            .rbrace => {
                if (self.pop_brace()) allowed = true;
            },
            else => {},
        }
        return allowed;
    }

    fn push_paren(self: *Lexer, is_control: bool) void {
        if (self.paren_depth >= limits.parse_depth_max) return;
        self.paren_is_control[self.paren_depth] = is_control;
        self.paren_depth += 1;
    }

    fn pop_paren(self: *Lexer) bool {
        if (self.paren_depth == 0) return false;
        self.paren_depth -= 1;
        return self.paren_is_control[self.paren_depth];
    }

    fn push_brace(self: *Lexer, is_block: bool) void {
        if (self.brace_depth >= limits.parse_depth_max) return;
        self.brace_is_block[self.brace_depth] = is_block;
        self.brace_depth += 1;
    }

    fn pop_brace(self: *Lexer) bool {
        if (self.brace_depth == 0) return false;
        self.brace_depth -= 1;
        return self.brace_is_block[self.brace_depth];
    }

    fn push_pending_body(self: *Lexer, after_close: bool) void {
        if (self.pending_body_count >= limits.parse_depth_max) return;
        self.pending_bodies[self.pending_body_count] = .{
            .after_close = after_close,
            .paren_depth = self.paren_depth,
        };
        self.pending_body_count += 1;
    }

    fn maybe_push_function_body(self: *Lexer) void {
        const decl = self.pending_function_decl orelse return;
        const named = self.prev_kind == .ident;
        const anonymous = self.prev_kind == .kw_function or self.prev_kind == .star;
        if (!named and !anonymous) return;
        self.push_pending_body(named and decl);
        self.pending_function_decl = null;
    }

    fn pop_pending_body(self: *Lexer) ?bool {
        if (self.pending_body_count == 0) return null;
        const i = self.pending_body_count - 1;
        if (self.pending_bodies[i].paren_depth != self.paren_depth) return null;
        self.pending_body_count = i;
        return self.pending_bodies[i].after_close;
    }

    fn is_control_head(kind: ?TokenKind) bool {
        const k = kind orelse return false;
        return k == .kw_if or k == .kw_while or k == .kw_for or
            k == .kw_switch or k == .kw_catch;
    }

    fn is_declaration_context(prev: ?TokenKind) bool {
        const k = prev orelse return true;
        // export prefixes declarations: the pending-body bookkeeping must see them.
        return k == .semicolon or k == .lbrace or k == .rbrace or k == .kw_else or
            k == .kw_case or k == .kw_default or k == .rparen or k == .kw_export;
    }

    fn is_statement_block(self: *const Lexer, prev: ?TokenKind, expression_start: bool) bool {
        if (!expression_start) return false;
        const k = prev orelse return true;
        return switch (k) {
            // After a value-position token an opening brace is an object
            // literal: assignment-ish, grouping, and every binary/unary
            // operator (`c ? {} : x`, `1 + {} / 2`).
            .assign, .comma, .lparen, .lbracket, .kw_return, .kw_throw => false,
            .question, .plus, .minus, .star, .star_star, .slash, .percent => false,
            .amp, .pipe, .caret, .tilde, .bang => false,
            .lt, .gt, .le, .ge, .eq, .ne, .strict_eq, .strict_ne => false,
            .and_and, .or_or, .question_question, .lt_lt, .gt_gt, .gt_gt_gt => false,
            .plus_eq, .minus_eq, .star_eq, .slash_eq, .percent_eq => false,
            .star_star_eq, .amp_eq, .pipe_eq, .caret_eq => false,
            .and_and_eq, .or_or_eq, .question_question_eq => false,
            // Just past a `${` the brace opens an object literal, not a block.
            .template_head, .template_middle => false,
            .lt_lt_eq, .gt_gt_eq, .gt_gt_gt_eq => false,
            // A colon inside an OBJECT brace introduces a property value; in a
            // block context it closes a case/label, so a brace after it opens
            // a statement block.
            .colon => self.brace_depth == 0 or self.brace_is_block[self.brace_depth - 1],
            else => true,
        };
    }

    // `#name`: a private identifier; the token text is the bare name (no `#`).
    fn read_private(self: *Lexer) Error!Token {
        assert(self.source[self.pos] == '#');
        self.pos += 1;
        if (self.pos >= self.len or !is_ident_start(self.source[self.pos])) {
            return error.UnexpectedChar;
        }
        const start = self.pos;
        while (self.pos < self.len and is_ident_part(self.source[self.pos])) self.pos += 1;
        assert(self.pos > start);
        return .{ .kind = .private_name, .text = self.source[start..self.pos] };
    }

    fn read_ident(self: *Lexer) Token {
        const start = self.pos;
        while (self.pos < self.len and is_ident_part(self.source[self.pos])) {
            if (self.source[self.pos] >= 0x80 and self.unicode_space().len > 0) break;
            self.pos += 1;
        }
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
            5 => keyword_kind_len5(text),
            6 => keyword_kind_len6(text),
            7 => switch (text[0]) {
                'd' => if (eql(u8, text, "default")) .kw_default else .ident,
                'f' => if (eql(u8, text, "finally")) .kw_finally else .ident,
                'e' => if (eql(u8, text, "extends")) .kw_extends else .ident,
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

    // Length-5 keywords; dispatch on the first byte so a non-keyword identifier
    // does at most one full compare.
    fn keyword_kind_len5(text: []const u8) TokenKind {
        const eql = std.mem.eql;
        assert(text.len == 5);
        assert(is_ident_start(text[0]));
        return switch (text[0]) {
            'w' => if (eql(u8, text, "while")) .kw_while else .ident,
            's' => if (eql(u8, text, "super")) .kw_super else .ident,
            'y' => if (eql(u8, text, "yield")) .kw_yield else .ident,
            'f' => if (eql(u8, text, "false")) .kw_false else .ident,
            // `const` and `catch` share the first byte; both need a full compare.
            'c' => if (eql(u8, text, "const"))
                .kw_const
            else if (eql(u8, text, "catch"))
                .kw_catch
            else if (eql(u8, text, "class"))
                .kw_class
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
        };
    }

    fn keyword_kind_len6(text: []const u8) TokenKind {
        const eql = std.mem.eql;
        assert(text.len == 6);
        assert(is_ident_start(text[0]));
        return switch (text[0]) {
            't' => if (eql(u8, text, "typeof")) .kw_typeof else .ident,
            'r' => if (eql(u8, text, "return")) .kw_return else .ident,
            's' => if (eql(u8, text, "switch")) .kw_switch else .ident,
            'd' => if (eql(u8, text, "delete")) .kw_delete else .ident,
            'i' => if (eql(u8, text, "import")) .kw_import else .ident,
            'e' => if (eql(u8, text, "export")) .kw_export else .ident,
            else => .ident,
        };
    }

    fn digit_in_radix(c: u8, radix: u8) ?u8 {
        assert(radix == 2 or radix == 8 or radix == 10 or radix == 16);
        const d: u8 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'f' => c - 'a' + 10,
            'A'...'F' => c - 'A' + 10,
            else => return null,
        };
        return if (d < radix) d else null;
    }

    fn read_radix_number(self: *Lexer, radix: u8, prefix_len: u32) Error!Token {
        const start = self.pos;
        assert(self.pos + prefix_len <= self.len);
        assert(radix == 2 or radix == 8 or radix == 16);
        self.pos += prefix_len;
        // The value accumulates EXACTLY in a u128 window; once a literal outgrows
        // it, later digits only scale the window by 2^bits (the radix is a power
        // of two) and any dropped nonzero digit collapses into a sticky low bit,
        // so the single conversion below still rounds correctly. Per-digit f64
        // accumulation (the bug this replaces) rounded on every step.
        var acc: u128 = 0;
        var tail_bits: u32 = 0;
        var sticky = false;
        var digits: u32 = 0;
        const bits: u5 = switch (radix) {
            16 => 4,
            8 => 3,
            else => 1,
        };
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == '_') {
                if (digits == 0) return error.UnexpectedChar;
                if (self.pos + 1 >= self.len) return error.UnexpectedChar;
                if (digit_in_radix(self.source[self.pos + 1], radix) == null) {
                    return error.UnexpectedChar;
                }
                self.pos += 1;
                continue;
            }
            const d = digit_in_radix(c, radix) orelse {
                if (std.ascii.isDigit(c)) return error.UnexpectedChar;
                break;
            };
            if (tail_bits == 0 and (acc >> @intCast(128 - @as(u32, bits))) == 0) {
                acc = (acc << bits) | d;
            } else {
                tail_bits += bits;
                if (d != 0) sticky = true;
            }
            digits += 1;
            self.pos += 1;
        }
        if (digits == 0) return error.UnexpectedChar;
        if (sticky) acc |= 1; // acc >= 2^123 here, so bit 0 only steers rounding
        const mag: f64 = @floatFromInt(acc);
        const n: f64 = if (tail_bits == 0) mag else std.math.ldexp(mag, @intCast(tail_bits));
        if (self.pos < self.len and is_ident_start(self.source[self.pos])) {
            return error.UnexpectedChar;
        }
        const text = self.source[start..self.pos];
        assert(text.len > 0);
        assert(digits > 0);
        return .{ .kind = .number, .text = text, .number = n };
    }

    // Walk one digit run, enforcing the separator rules; the VALUE is not
    // computed here - the whole literal text converts once at the end
    // (decimal_value), so rounding happens exactly once.
    fn read_decimal_digits(self: *Lexer) Error!u32 {
        var digits: u32 = 0;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == '_') {
                if (digits == 0) return error.UnexpectedChar;
                if (self.pos + 1 >= self.len or !std.ascii.isDigit(self.source[self.pos + 1])) {
                    return error.UnexpectedChar;
                }
                self.pos += 1;
                continue;
            }
            if (!std.ascii.isDigit(c)) break;
            digits += 1;
            self.pos += 1;
        }
        return digits;
    }

    // The literal's f64 value via std.fmt.parseFloat - the ONLY correctly
    // rounded route (per-digit accumulation was 1 ulp off on 0.3). Separators
    // strip into a stack buffer (arena for the rare oversized literal); a bare
    // leading/trailing dot normalizes so parseFloat always sees a full form.
    fn decimal_value(self: *Lexer, text: []const u8) Error!f64 {
        assert(text.len > 0);
        // The overwhelming majority of literals are small integers: below 16
        // digits every integer sits under 2^53, so the accumulate IS the one
        // correct rounding and parseFloat's general path is skipped.
        if (text.len <= 15) short: {
            var n: u64 = 0;
            for (text) |c| {
                if (c < '0' or c > '9') break :short;
                n = n * 10 + (c - '0');
            }
            assert(n < (1 << 53));
            return @floatFromInt(n);
        }
        const plain = std.mem.indexOfScalar(u8, text, '_') == null and
            text[0] != '.' and text[text.len - 1] != '.';
        if (plain) return std.fmt.parseFloat(f64, text) catch error.UnexpectedChar;
        var stack_buf: [256]u8 = undefined;
        const buf = if (text.len + 2 <= stack_buf.len)
            stack_buf[0..]
        else
            try self.arena.alloc(u8, text.len + 2);
        var used: usize = 0;
        if (text[0] == '.') {
            buf[used] = '0';
            used += 1;
        }
        for (text) |c| {
            if (c == '_') continue;
            buf[used] = c;
            used += 1;
        }
        if (buf[used - 1] == '.') {
            buf[used] = '0';
            used += 1;
        }
        assert(used <= buf.len);
        return std.fmt.parseFloat(f64, buf[0..used]) catch error.UnexpectedChar;
    }

    fn read_exponent(self: *Lexer) Error!void {
        assert(self.pos < self.len);
        assert(self.source[self.pos] == 'e' or self.source[self.pos] == 'E');
        self.pos += 1;
        if (self.pos < self.len and
            (self.source[self.pos] == '+' or self.source[self.pos] == '-'))
        {
            self.pos += 1;
        }
        const digits = try self.read_decimal_digits();
        if (digits == 0) return error.UnexpectedChar;
    }

    fn read_decimal_number(self: *Lexer, leading_dot: bool) Error!Token {
        const start = self.pos;
        const int_digits: u32 = if (leading_dot)
            0
        else
            try self.read_decimal_digits();
        if (self.pos < self.len and self.source[self.pos] == '.') {
            self.pos += 1;
            _ = try self.read_decimal_digits();
        }
        if (int_digits == 0 and !leading_dot) return error.UnexpectedChar;
        if (self.pos < self.len and
            (self.source[self.pos] == 'e' or self.source[self.pos] == 'E'))
        {
            try self.read_exponent();
        }
        if (self.pos + 1 < self.len and
            self.source[self.pos] == '.' and std.ascii.isDigit(self.source[self.pos + 1]))
        {
            return error.UnexpectedChar;
        }
        if (self.pos < self.len and is_ident_start(self.source[self.pos])) {
            return error.UnexpectedChar;
        }
        const text = self.source[start..self.pos];
        assert(text.len > 0);
        const n: f64 = if (self.scan_only) 0 else try self.decimal_value(text);
        return .{ .kind = .number, .text = text, .number = n };
    }

    fn read_number(self: *Lexer) Error!Token {
        assert(std.ascii.isDigit(self.source[self.pos]));
        if (self.source[self.pos] == '0' and self.pos + 1 < self.len) {
            return switch (self.source[self.pos + 1]) {
                'x', 'X' => self.read_radix_number(16, 2),
                'b', 'B' => self.read_radix_number(2, 2),
                'o', 'O' => self.read_radix_number(8, 2),
                else => self.read_decimal_number(false),
            };
        }
        return self.read_decimal_number(false);
    }

    fn read_leading_dot_number(self: *Lexer) Error!Token {
        const start = self.pos;
        assert(self.source[start] == '.');
        assert(start + 1 < self.len);
        assert(std.ascii.isDigit(self.source[start + 1]));
        return self.read_decimal_number(true);
    }

    fn read_string(self: *Lexer, quote: u8) Error!Token {
        assert(quote == '"' or quote == '\'');
        assert(self.pos < self.len);
        self.pos += 1;
        if (self.scan_only) return self.scan_string(quote);
        var buf: std.ArrayList(u8) = .empty;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == quote) {
                self.pos += 1;
                return .{ .kind = .string, .text = buf.items };
            }
            if (c == '\\') {
                try self.read_escape(&buf);
                continue;
            }
            try buf.append(self.arena, c);
            self.pos += 1;
        }
        return error.UnexpectedEof;
    }

    // The span-pass scan: walk to the closing quote without decoding or allocating.
    // A backslash always escapes the next byte (so `\"` is not a close), matching the
    // decode path's boundary exactly; an unclosed string is UnexpectedEof (the
    // highlighter renders that as an in-progress span, not a syntax error).
    fn scan_string(self: *Lexer, quote: u8) Error!Token {
        assert(quote == '"' or quote == '\'');
        assert(self.scan_only);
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

    // Decode the escape sequence at self.pos (which points AT the backslash),
    // appending its decoded UTF-8 bytes to `buf` and advancing past the sequence.
    // A spec-invalid escape (bad \x / \u / out-of-range code point) is a syntax error
    // (UnexpectedChar); a source that ends mid-escape is UnexpectedEof (incomplete).
    fn read_escape(self: *Lexer, buf: *std.ArrayList(u8)) Error!void {
        assert(self.source[self.pos] == '\\');
        assert(self.pos < self.len);
        self.pos += 1; // consume the backslash
        if (self.pos >= self.len) return error.UnexpectedEof; // dangling backslash
        const e = self.source[self.pos];
        self.pos += 1; // consume the escape char (single-char/marker escapes are done)
        switch (e) {
            'n' => try buf.append(self.arena, '\n'),
            't' => try buf.append(self.arena, '\t'),
            'r' => try buf.append(self.arena, '\r'),
            'b' => try buf.append(self.arena, 0x08), // backspace
            'f' => try buf.append(self.arena, 0x0c), // form feed
            'v' => try buf.append(self.arena, 0x0b), // vertical tab
            '0' => {
                // `\0` is NUL only when it is not the start of a legacy octal escape
                // (i.e. not followed by a decimal digit). Followed by a digit it is
                // legacy octal, which - being mode-dependent - is left as the prior
                // pass-through ('0') rather than decoded or hard-rejected here.
                if (self.pos < self.len and std.ascii.isDigit(self.source[self.pos])) {
                    try buf.append(self.arena, '0');
                } else {
                    try buf.append(self.arena, 0x00);
                }
            },
            'x' => {
                const cp = try self.read_fixed_hex(2);
                assert(cp <= 0xff);
                try append_codepoint(self.arena, buf, cp);
            },
            'u' => try self.read_unicode_escape(buf),
            '\n' => {}, // LineContinuation: backslash + LF -> nothing
            '\r' => {
                // LineContinuation: backslash + CR (or CRLF) -> nothing; swallow a
                // trailing LF so CRLF counts as one line terminator.
                if (self.pos < self.len and self.source[self.pos] == '\n') self.pos += 1;
            },
            else => {
                // The Unicode line terminators U+2028 / U+2029 (UTF-8 E2 80 A8/A9) also
                // form a LineContinuation: backslash + terminator -> nothing.
                if (e == 0xe2 and self.pos + 1 < self.len and
                    self.source[self.pos] == 0x80 and
                    (self.source[self.pos + 1] == 0xa8 or self.source[self.pos + 1] == 0xa9))
                {
                    self.pos += 2; // consume the two trailing bytes of the terminator
                } else {
                    // NonEscapeCharacter (incl. `\\` `\'` `\"`): the char itself. A
                    // multi-byte UTF-8 char keeps its continuation bytes as ordinary
                    // content, copied unchanged on the following loop iterations.
                    try buf.append(self.arena, e);
                }
            },
        }
    }

    // Decode a `\u` escape whose backslash and `u` are already consumed: either the
    // braced `\u{H..H}` form (1+ hex, code point <= 0x10FFFF) or `\uHHHH` (4 hex).
    fn read_unicode_escape(self: *Lexer, buf: *std.ArrayList(u8)) Error!void {
        assert(self.source[self.pos - 1] == 'u');
        assert(self.pos <= self.len);
        if (self.pos < self.len and self.source[self.pos] == '{') {
            self.pos += 1; // consume the '{'
            const cp = try self.read_braced_hex();
            assert(cp <= 0x10ffff);
            return append_codepoint(self.arena, buf, cp);
        }
        const cp = try self.read_fixed_hex(4);
        assert(cp <= 0xffff);
        return append_codepoint(self.arena, buf, cp);
    }

    // Read exactly `n` hex digits (n is 2 for `\xHH`, 4 for `\uHHHH`) into a value.
    // Too-few digits before the close quote is a syntax error; running off the end of
    // the source mid-escape is UnexpectedEof.
    fn read_fixed_hex(self: *Lexer, n: u32) Error!u32 {
        assert(n == 2 or n == 4);
        var value: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            if (self.pos >= self.len) return error.UnexpectedEof;
            const d = hex_value(self.source[self.pos]) orelse return error.UnexpectedChar;
            value = value * 16 + d;
            self.pos += 1;
        }
        assert(i == n);
        assert(value <= 0xffff);
        return value;
    }

    // Read the `H..H}` tail of a `\u{...}` escape (the `{` already consumed): 1+ hex
    // digits then `}`, value <= 0x10FFFF. Empty braces, a non-hex byte, or an
    // out-of-range value is a syntax error; an unterminated tail is UnexpectedEof.
    fn read_braced_hex(self: *Lexer) Error!u32 {
        assert(self.source[self.pos - 1] == '{');
        var value: u32 = 0;
        var digits: u32 = 0;
        while (self.pos < self.len) {
            const c = self.source[self.pos];
            if (c == '}') {
                self.pos += 1;
                if (digits == 0) return error.UnexpectedChar; // `\u{}` is invalid
                assert(value <= 0x10ffff);
                return value;
            }
            const d = hex_value(c) orelse return error.UnexpectedChar;
            value = value * 16 + d;
            digits += 1;
            if (value > 0x10ffff) return error.UnexpectedChar; // code point out of range
            self.pos += 1;
        }
        assert(self.pos >= self.len);
        return error.UnexpectedEof; // ran out before the closing `}`
    }

    fn hex_value(c: u8) ?u4 {
        return switch (c) {
            '0'...'9' => @intCast(c - '0'),
            'a'...'f' => @intCast(c - 'a' + 10),
            'A'...'F' => @intCast(c - 'A' + 10),
            else => null,
        };
    }

    // Append the WTF-8 encoding of code point `cp` to `buf`. WTF-8 (not strict UTF-8)
    // so a lone surrogate from `\uD800` encodes to its 3-byte form instead of erroring -
    // `"\uD800"` is a valid string literal. The <= 0x10FFFF bound (asserted) is the
    // only thing wtf8Encode rejects, so the encode itself cannot fail here.
    fn append_codepoint(arena: std.mem.Allocator, buf: *std.ArrayList(u8), cp: u32) Error!void {
        assert(cp <= 0x10ffff);
        var tmp: [4]u8 = undefined;
        const n = std.unicode.wtf8Encode(@intCast(cp), &tmp) catch unreachable;
        assert(n >= 1 and n <= 4);
        try buf.appendSlice(arena, tmp[0..n]);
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

/// PROBE ONLY (experiment/fused-lexer-probe, uncommitted): runs the exact same
/// per-token lexing work as tokenize_diag but never materializes the token array.
/// The gap between this and tokenize measures the write-side cost a fused lexer
/// erases. doNotOptimizeAway keeps every token field live, matching what an
/// array append forces, so the comparison stays honest.
pub fn tokenize_scan(arena: std.mem.Allocator, source: []const u8) Error!u32 {
    assert(source.len <= limits.source_bytes_max);
    var lexer = Lexer{ .source = source, .len = @intCast(source.len), .arena = arena };
    var count: u32 = 0;
    while (true) {
        if (count >= limits.token_count_max) return error.TooManyTokens;
        const token = try lexer.next();
        count += 1;
        std.mem.doNotOptimizeAway(token);
        if (token.kind == .eof) break;
    }
    assert(count > 0);
    return count;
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
        _ = lexer.skip_trivia() catch |err| switch (err) {
            error.UnexpectedChar => {
                lexer.pos += 1;
                continue;
            },
            else => break,
        };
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

test "tokenize reserves import and export as keywords" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "import a from 'x'; export default b");
    const want = [_]TokenKind{
        .kw_import, .ident,      .ident, .string, .semicolon,
        .kw_export, .kw_default, .ident, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
    // `from` stays a contextual identifier; only the parser gives it meaning.
    try std.testing.expectEqualStrings("from", tokens[2].text);
}

test "tokenize keeps export-prefixed declarations in declaration context" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "export function f() {} /x/");
    const want = [_]TokenKind{
        .kw_export, .kw_function, .ident, .lparen, .rparen,
        .lbrace,    .rbrace,      .regex, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
    try std.testing.expectEqualStrings("x", tokens[7].text);
}

test "tokenize accepts non-ascii identifier bytes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "var \xc2\xb5s = 1; \xe2\x84\x98 = \xc2\xb5s;");
    const want = [_]TokenKind{
        .kw_var, .ident, .assign, .number, .semicolon, .ident, .assign, .ident, .semicolon, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
    try std.testing.expectEqualStrings("\xc2\xb5s", tokens[1].text);
    try std.testing.expectEqualStrings("\xe2\x84\x98", tokens[5].text);
}

test "tokenize regex literals with flags escapes and division chains" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const regex = try tokenize(a, "var r = /a\\/b/i; r.test('A/B');");
    const want_regex = [_]TokenKind{
        .kw_var, .ident,  .assign, .regex,     .semicolon, .ident, .dot, .ident,
        .lparen, .string, .rparen, .semicolon, .eof,
    };
    try std.testing.expectEqual(want_regex.len, regex.len);
    for (want_regex, 0..) |kind, i| try std.testing.expectEqual(kind, regex[i].kind);
    try std.testing.expectEqualStrings("a\\/b", regex[3].text);
    try std.testing.expectEqualStrings("i", regex[3].regex_flags());

    const div = try tokenize(a, "x / 2 / y");
    const want_div = [_]TokenKind{ .ident, .slash, .number, .slash, .ident, .eof };
    try std.testing.expectEqual(want_div.len, div.len);
    for (want_div, 0..) |kind, i| try std.testing.expectEqual(kind, div[i].kind);
}

test "tokenize regex after control heads blocks and declarations" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const after_head = try tokenize(a, "if (ok) /x/.test(s); ({}) / 2;");
    const want_after_head = [_]TokenKind{
        .kw_if,  .lparen,    .ident,     .rparen, .regex,  .dot,    .ident,  .lparen,
        .ident,  .rparen,    .semicolon, .lparen, .lbrace, .rbrace, .rparen, .slash,
        .number, .semicolon, .eof,
    };
    try std.testing.expectEqual(want_after_head.len, after_head.len);
    for (want_after_head, 0..) |kind, i| {
        try std.testing.expectEqual(kind, after_head[i].kind);
    }

    const after_block = try tokenize(a, "{} /x/.test(s); var o = {} / 2;");
    const want_after_block = [_]TokenKind{
        .lbrace, .rbrace, .regex,  .dot,    .ident,  .lparen, .ident,  .rparen,    .semicolon,
        .kw_var, .ident,  .assign, .lbrace, .rbrace, .slash,  .number, .semicolon, .eof,
    };
    try std.testing.expectEqual(want_after_block.len, after_block.len);
    for (want_after_block, 0..) |kind, i| {
        try std.testing.expectEqual(kind, after_block[i].kind);
    }

    const after_decl = try tokenize(a, "function f(){} /x/.test(s); class C{} /y/.test(s);");
    const want_after_decl = [_]TokenKind{
        .kw_function, .ident,  .lparen, .rparen, .lbrace,    .rbrace,   .regex,  .dot,
        .ident,       .lparen, .ident,  .rparen, .semicolon, .kw_class, .ident,  .lbrace,
        .rbrace,      .regex,  .dot,    .ident,  .lparen,    .ident,    .rparen, .semicolon,
        .eof,
    };
    try std.testing.expectEqual(want_after_decl.len, after_decl.len);
    for (want_after_decl, 0..) |kind, i| {
        try std.testing.expectEqual(kind, after_decl[i].kind);
    }
}

test "tokenize regex around expression bodies" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const expr_bodies = try tokenize(a, "var f = function(){} / 2; var C = class C{} / 3;");
    const want_expr_bodies = [_]TokenKind{
        .kw_var, .ident,  .assign,    .kw_function, .lparen,    .rparen, .lbrace,   .rbrace,
        .slash,  .number, .semicolon, .kw_var,      .ident,     .assign, .kw_class, .ident,
        .lbrace, .rbrace, .slash,     .number,      .semicolon, .eof,
    };
    try std.testing.expectEqual(want_expr_bodies.len, expr_bodies.len);
    for (want_expr_bodies, 0..) |kind, i| {
        try std.testing.expectEqual(kind, expr_bodies[i].kind);
    }

    const param_braces = try tokenize(a, "function f({a}){} /x/.test(s); function g(a = {} / 2){}");
    const want_param_braces = [_]TokenKind{
        .kw_function, .ident,  .lparen, .lbrace, .ident,  .rbrace, .rparen, .lbrace,
        .rbrace,      .regex,  .dot,    .ident,  .lparen, .ident,  .rparen, .semicolon,
        .kw_function, .ident,  .lparen, .ident,  .assign, .lbrace, .rbrace, .slash,
        .number,      .rparen, .lbrace, .rbrace, .eof,
    };
    try std.testing.expectEqual(want_param_braces.len, param_braces.len);
    for (want_param_braces, 0..) |kind, i| {
        try std.testing.expectEqual(kind, param_braces[i].kind);
    }

    const async_decl = try tokenize(a, "async function f(){} /x/.test(s);");
    const want_async_decl = [_]TokenKind{
        .kw_async, .kw_function, .ident,  .lparen, .rparen, .lbrace,    .rbrace, .regex,
        .dot,      .ident,       .lparen, .ident,  .rparen, .semicolon, .eof,
    };
    try std.testing.expectEqual(want_async_decl.len, async_decl.len);
    for (want_async_decl, 0..) |kind, i| {
        try std.testing.expectEqual(kind, async_decl[i].kind);
    }

    const nested_before_body = try tokenize(a, "function f(a = function(){}){} /x/.test(s);");
    const want_nested_before_body = [_]TokenKind{
        .kw_function, .ident,  .lparen, .ident,  .assign, .kw_function, .lparen,
        .rparen,      .lbrace, .rbrace, .rparen, .lbrace, .rbrace,      .regex,
        .dot,         .ident,  .lparen, .ident,  .rparen, .semicolon,   .eof,
    };
    try std.testing.expectEqual(want_nested_before_body.len, nested_before_body.len);
    for (want_nested_before_body, 0..) |kind, i| {
        try std.testing.expectEqual(kind, nested_before_body[i].kind);
    }
}

test "tokenize regex around nested braces and params" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const nested_class = try tokenize(a, "class C extends (class {}) {} /x/.test(s);");
    const want_nested_class = [_]TokenKind{
        .kw_class, .ident,  .kw_extends, .lparen, .kw_class, .lbrace, .rbrace,
        .rparen,   .lbrace, .rbrace,     .regex,  .dot,      .ident,  .lparen,
        .ident,    .rparen, .semicolon,  .eof,
    };
    try std.testing.expectEqual(want_nested_class.len, nested_class.len);
    for (want_nested_class, 0..) |kind, i| {
        try std.testing.expectEqual(kind, nested_class[i].kind);
    }

    const anonymous_exprs = try tokenize(a, "function(){} / 2; async function(){} / 3;");
    const want_anonymous_exprs = [_]TokenKind{
        .kw_function, .lparen,      .rparen, .lbrace, .rbrace, .slash,  .number, .semicolon,
        .kw_async,    .kw_function, .lparen, .rparen, .lbrace, .rbrace, .slash,  .number,
        .semicolon,   .eof,
    };
    try std.testing.expectEqual(want_anonymous_exprs.len, anonymous_exprs.len);
    for (want_anonymous_exprs, 0..) |kind, i| {
        try std.testing.expectEqual(kind, anonymous_exprs[i].kind);
    }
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

test "tokenize treats logical and bitwise operators distinctly" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "x || y | z & q ^ r << 1 >> 2 >>>= 3 ~n");
    const want = [_]TokenKind{
        .ident, .or_or, .ident,  .pipe,  .ident,  .amp,         .ident,  .caret,
        .ident, .lt_lt, .number, .gt_gt, .number, .gt_gt_gt_eq, .number, .tilde,
        .ident, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
}

test "tokenize reads nullish coalescing as one token" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "a ?? b ? c : d");
    const want = [_]TokenKind{
        .ident, .question_question, .ident, .question, .ident, .colon, .ident, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
}

test "tokenize reads optional chaining but keeps the ternary dot-number" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "a?.b x?.5:y");
    const want = [_]TokenKind{
        .ident,  .question_dot, .ident, .ident, .question,
        .number, .colon,        .ident, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
}

test "tokenize splits logical assignment from its bare operator" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "a &&= b ||= c ??= d && e ?? f");
    const want = [_]TokenKind{
        .ident,                .and_and_eq, .ident,   .or_or_eq, .ident,
        .question_question_eq, .ident,      .and_and, .ident,    .question_question,
        .ident,                .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
}

test "tokenize exponent assignment and leading-dot numbers" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tokens = try tokenize(a, "x **= .5; o.x ...r");
    const want = [_]TokenKind{
        .ident, .star_star_eq, .number, .semicolon, .ident, .dot, .ident, .dotdotdot, .ident, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
    try std.testing.expectEqual(@as(f64, 0.5), tokens[2].number);

    try std.testing.expectError(error.UnexpectedChar, tokenize(a, ".5.6"));
}

test "tokenize numeric literal forms" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tokens = try tokenize(a, "1e5 5.9e-8 1E+3 .5e2 0xf 0b11 0o17 1_000 0xFF_FF");
    const want = [_]f64{ 100000, 0.000000059, 1000, 50, 15, 3, 15, 1000, 65535 };
    for (want, 0..) |n, i| {
        try std.testing.expectEqual(TokenKind.number, tokens[i].kind);
        try std.testing.expectApproxEqRel(n, tokens[i].number, 0.000000001);
    }
    try std.testing.expectEqual(TokenKind.eof, tokens[want.len].kind);

    const huge = try tokenize(a, "1e999999");
    try std.testing.expect(std.math.isInf(huge[0].number));
}

test "tokenize rejects malformed numeric literals" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "1e"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "1e+"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "0x"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "0b2"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "0b102"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "0o18"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "0xFG"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "1_"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "1__0"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "1_.0"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "1e_1"));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "1n"));
}

test "tokenize a very long radix literal terminates" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var src: [60002]u8 = undefined;
    src[0] = '0';
    src[1] = 'x';
    @memset(src[2..], 'F');

    const tokens = try tokenize(arena.allocator(), &src);
    try std.testing.expectEqual(TokenKind.number, tokens[0].kind);
    try std.testing.expect(std.math.isInf(tokens[0].number));
    try std.testing.expectEqual(TokenKind.eof, tokens[1].kind);
}

test "tokenize skips block comments" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tokens = try tokenize(a, "/*x*/ 1 + 1");
    const want = [_]TokenKind{ .number, .plus, .number, .eof };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
    try std.testing.expect(!tokens[0].line_before);

    const multiline = try tokenize(a, "var a = 1 /*\n c \n*/ + 2");
    const want_multiline = [_]TokenKind{
        .kw_var, .ident, .assign, .number, .plus, .number, .eof,
    };
    try std.testing.expectEqual(want_multiline.len, multiline.len);
    for (want_multiline, 0..) |kind, i| try std.testing.expectEqual(kind, multiline[i].kind);
    try std.testing.expect(multiline[4].line_before);

    const line_comment_cr = try tokenize(a, "yield // c\r1");
    try std.testing.expectEqual(TokenKind.kw_yield, line_comment_cr[0].kind);
    try std.testing.expectEqual(TokenKind.number, line_comment_cr[1].kind);
    try std.testing.expect(line_comment_cr[1].line_before);

    const non_nested = try tokenize(a, "/* * / */ 3");
    try std.testing.expectEqual(TokenKind.number, non_nested[0].kind);
    try std.testing.expectEqual(@as(f64, 3), non_nested[0].number);
}

test "tokenize reports unterminated block comments as completable input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var diag: Diagnostic = .{};
    // UnexpectedEof is the REPL's keep-reading category: more input CAN
    // complete a block comment (a regex, which cannot span lines, is the
    // opposite and stays a hard error).
    try std.testing.expectError(
        error.UnexpectedEof,
        tokenize_diag(arena.allocator(), "var a = 1; /*", &diag),
    );
    try std.testing.expectEqual(@as(u32, 11), diag.pos);
}

test "tokenize decodes string escapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokens = try tokenize(arena.allocator(), "\"a\\nb\"");
    try std.testing.expectEqual(TokenKind.string, tokens[0].kind);
    try std.testing.expectEqualStrings("a\nb", tokens[0].text);
}

// Decode every single-character escape plus the escaped quotes/backslash. `\0`
// here is followed by `\`, so it is NUL (not the legacy-octal form).
test "tokenize decodes the single-char and quote escapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const src = "\"\\b\\t\\n\\v\\f\\r\\0\\\\\\'\\\"\"";
    const tokens = try tokenize(arena.allocator(), src);
    try std.testing.expectEqual(TokenKind.string, tokens[0].kind);
    try std.testing.expectEqualStrings("\x08\t\n\x0b\x0c\r\x00\\'\"", tokens[0].text);
}

// `\0` is NUL only when not followed by a digit; `\01` keeps the legacy pass-through.
test "tokenize decodes the null escape and leaves legacy octal alone" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const nul = try tokenize(a, "\"\\0\"");
    try std.testing.expectEqualStrings("\x00", nul[0].text);
    const octal = try tokenize(a, "\"\\01\"");
    try std.testing.expectEqualStrings("01", octal[0].text);
}

// `\xHH` decodes to the code point (UTF-8 encoded): \x41 -> 'A', \xff -> U+00FF.
test "tokenize decodes hex escapes as UTF-8 code points" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokens = try tokenize(arena.allocator(), "\"\\x41\\xff\"");
    try std.testing.expectEqualStrings("A\u{ff}", tokens[0].text);
}

// `\uHHHH` (4 hex) and the braced `\u{...}` form both encode the code point as UTF-8.
test "tokenize decodes unicode escapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const bmp = try tokenize(a, "\"\\u00e9\"");
    try std.testing.expectEqualStrings("\u{e9}", bmp[0].text);
    const braced = try tokenize(a, "\"\\u{41}\"");
    try std.testing.expectEqualStrings("A", braced[0].text);
    const astral = try tokenize(a, "\"\\u{1F600}\"");
    try std.testing.expectEqualStrings("\u{1f600}", astral[0].text);
}

// A lone surrogate is a valid string literal; it encodes to its 3-byte WTF-8 form
// instead of erroring (`"\uD800"` must not be a syntax error).
test "tokenize encodes a lone surrogate as WTF-8" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokens = try tokenize(arena.allocator(), "\"\\uD800\"");
    try std.testing.expectEqualStrings("\xed\xa0\x80", tokens[0].text);
}

// A backslash before a line terminator (LF, CRLF, or U+2028) is a LineContinuation:
// it and the terminator decode to nothing.
test "tokenize folds away line continuations" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lf = try tokenize(a, "\"a\\\nb\"");
    try std.testing.expectEqualStrings("ab", lf[0].text);
    const crlf = try tokenize(a, "\"a\\\r\nb\"");
    try std.testing.expectEqualStrings("ab", crlf[0].text);
    const ls = try tokenize(a, "\"a\\\u{2028}b\"");
    try std.testing.expectEqualStrings("ab", ls[0].text);
}

// A NonEscapeCharacter (a backslash before an ordinary char) decodes to the char.
test "tokenize passes through non-escape characters" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const tokens = try tokenize(arena.allocator(), "\"\\q\\$\"");
    try std.testing.expectEqualStrings("q$", tokens[0].text);
}

// A spec-invalid escape is a lexer syntax error (UnexpectedChar): a non-hex digit
// after \x or \u, too-few hex digits, an empty or out-of-range \u{...}.
test "tokenize rejects invalid hex and unicode escapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "\"\\xG1\""));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "\"\\x1\""));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "\"\\uZ123\""));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "\"\\u{}\""));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "\"\\u{110000}\""));
    try std.testing.expectError(error.UnexpectedChar, tokenize(a, "\"\\u{41\""));
}

// A source that ends on a backslash is incomplete (UnexpectedEof), like an open
// string, so the REPL asks for more rather than reporting a syntax error.
test "a dangling backslash at end of source is UnexpectedEof" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    try std.testing.expectError(error.UnexpectedEof, tokenize(arena.allocator(), "\"\\"));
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

test "tokenize reads template literals as mode-aware chunks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try tokenize(a, "`a${x}b${ {c: 1} }d` + `plain`");
    const want = [_]TokenKind{
        .template_head, .ident,  .template_middle, .lbrace, .ident,         .colon,
        .number,        .rbrace, .template_tail,   .plus,   .template_full, .eof,
    };
    try std.testing.expectEqual(want.len, tokens.len);
    for (want, 0..) |kind, i| try std.testing.expectEqual(kind, tokens[i].kind);
    try std.testing.expectEqualStrings("a", tokens[0].text);
    try std.testing.expectEqualStrings("b", tokens[2].text);
    try std.testing.expectEqualStrings("d", tokens[8].text);
    try std.testing.expectEqualStrings("plain", tokens[10].text);
}

test "tokenize_spans walks a template without decoding or crashing" {
    var buf: [16]Span = undefined;
    const n = tokenize_spans("x = `a${y}b`;", &buf);
    try std.testing.expectEqual(@as(usize, 6), n);
    try std.testing.expectEqual(TokenKind.template_head, buf[2].kind);
    try std.testing.expectEqual(TokenKind.template_tail, buf[4].kind);
}

test "tokenize_spans yields an in-progress span for an open string" {
    var buf: [16]Span = undefined;
    const n = tokenize_spans("x + \"abc", &buf); // the string is never closed
    try std.testing.expectEqual(@as(usize, 3), n);
    try std.testing.expectEqual(TokenKind.string, buf[2].kind);
    try std.testing.expectEqual(@as(u32, 4), buf[2].start);
    try std.testing.expectEqual(@as(u32, 4), buf[2].len);
}
