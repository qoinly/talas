//! The regular-expression engine: pattern -> AST (parse) -> a flat NFA program
//! (compile) -> a Pike VM (run). The matcher advances all alternatives in lockstep,
//! one input byte at a time, so matching is linear in program size times input
//! length and can never backtrack - a pathological pattern cannot hang the engine.
//! Constructs that force backtracking (backreferences, lookaround) are rejected at
//! parse with a clear error instead of being approximated.
//!
//! The automaton is byte-level over UTF-8: every consuming instruction eats exactly
//! one byte. `.` and negated classes match a multi-byte code point as a chained
//! byte sequence, so code-point semantics hold on well-formed text; class atoms are
//! restricted to ASCII by design.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");

pub const Error = error{
    OutOfMemory,
    /// Malformed pattern (a JS SyntaxError).
    Syntax,
    /// Valid JS the engine rejects by design: backreferences, lookaround, named
    /// groups, and \p classes all force a backtracking matcher.
    Unsupported,
    /// A hard cap hit: pattern bytes, nesting depth, groups, classes, repeat
    /// counts, or emitted program size.
    TooLarge,
};

pub const Flags = struct {
    global: bool = false,
    ignore_case: bool = false,
    multiline: bool = false,
    dot_all: bool = false,
    unicode: bool = false,
    sticky: bool = false,
};

/// Decode a canonical flags string ("dgimsuvy" order, already validated by the
/// constructor) into the matcher-relevant switches. `v` implies unicode rules.
pub fn flags_from_bytes(bytes: []const u8) Flags {
    assert(bytes.len <= 8);
    var f = Flags{};
    for (bytes) |c| {
        assert(std.mem.indexOfScalar(u8, "dgimsuvy", c) != null);
        switch (c) {
            'g' => f.global = true,
            'i' => f.ignore_case = true,
            'm' => f.multiline = true,
            's' => f.dot_all = true,
            'u', 'v' => f.unicode = true,
            'y' => f.sticky = true,
            else => {},
        }
    }
    return f;
}

pub const NodeIndex = u32;
pub const repeat_unbounded: u16 = std.math.maxInt(u16);

pub const Assertion = enum(u8) { begin, end, line_begin, line_end, word, not_word };

pub const Node = union(enum) {
    empty,
    /// An exact byte sequence: one code point, UTF-8 encoded (1-4 bytes).
    bytes: Bytes,
    /// One byte that is either of two values (a case-folded ASCII letter).
    byte_pair: BytePair,
    /// An index into the class table.
    class: u16,
    concat: Pair,
    alt: Pair,
    repeat: Repeat,
    group: GroupBody,
    assertion: Assertion,

    pub const Bytes = struct { data: [4]u8, len: u8 };
    pub const BytePair = struct { a: u8, b: u8 };
    pub const Pair = struct { left: NodeIndex, right: NodeIndex };
    pub const Repeat = struct { child: NodeIndex, min: u16, max: u16, greedy: bool };
    pub const GroupBody = struct { child: NodeIndex, index: u16 };
};

/// A character class lowered to byte level: `bits` holds ASCII membership with any
/// negation already applied; `multibyte` widens the class to every well-formed
/// multi-byte UTF-8 sequence (a negated class matches any non-ASCII code point).
pub const ClassSet = struct {
    bits: [32]u8,
    multibyte: bool,

    fn has(self: *const ClassSet, c: u8) bool {
        return self.bits[c >> 3] & (@as(u8, 1) << @intCast(c & 7)) != 0;
    }

    fn set(self: *ClassSet, c: u8) void {
        assert(c <= 0x7f);
        self.bits[c >> 3] |= @as(u8, 1) << @intCast(c & 7);
    }

    fn set_range(self: *ClassSet, lo: u8, hi: u8) void {
        assert(lo <= hi);
        assert(hi <= 0x7f);
        var c: u32 = lo;
        while (c <= hi) : (c += 1) self.set(@intCast(c));
    }

    /// Mirror each ASCII letter's bit onto its other case, before any negation.
    fn fold_ascii_case(self: *ClassSet) void {
        var c: u8 = 'a';
        while (c <= 'z') : (c += 1) {
            assert(c - 32 >= 'A');
            if (self.has(c)) self.set(c - 32);
            if (self.has(c - 32)) self.set(c);
        }
    }

    /// Complement the class: ASCII bits flip, and the multibyte side flips with
    /// them (the model keeps non-ASCII all-or-nothing, so this stays exact).
    fn negate(self: *ClassSet) void {
        for (&self.bits, 0..) |*b, i| {
            if (i < 16) b.* = ~b.*; // bytes 0x00-0x7f; the high half stays byte-empty
        }
        self.multibyte = !self.multibyte;
    }
};

pub const Parsed = struct {
    nodes: []const Node,
    root: NodeIndex,
    classes: []const ClassSet,
    group_count: u32,
};

// Every node is anchored to at least one pattern byte (empty alternation branches
// ride their '|' or '()'), so twice the pattern cap plus the two wrapper nodes
// bounds the tree; TooLarge fires before the list can outgrow it.
const node_count_max: u32 = 2 * limits.regexp_pattern_max + 2;

/// Parse `pattern` under `flags` into an arena-allocated AST. Fails fast against
/// the regexp_* caps; never reads past the pattern; never recurses deeper than
/// regexp_depth_max (a real check, since a hostile pattern drives this).
pub fn parse(arena: std.mem.Allocator, pattern: []const u8, flags: Flags) Error!Parsed {
    if (pattern.len > limits.regexp_pattern_max) return error.TooLarge;
    assert(pattern.len <= limits.regexp_pattern_max);
    var p = Parser{
        .arena = arena,
        .pattern = pattern,
        .flags = flags,
        .total_groups = prescan_group_count(pattern),
    };
    const root = try p.parse_disjunction();
    if (p.pos != pattern.len) return error.Syntax; // a stray ')'
    assert(p.depth == 0);
    assert(p.group_count <= limits.regexp_group_max);
    return .{
        .nodes = p.nodes.items,
        .root = root,
        .classes = p.classes.items,
        .group_count = p.group_count,
    };
}

/// Count capturing '(' in one bounded scan, skipping classes and escapes, so the
/// parser can tell a backreference from a legacy octal escape before it reaches
/// the group that defines it.
fn prescan_group_count(pattern: []const u8) u32 {
    assert(pattern.len <= limits.regexp_pattern_max);
    var count: u32 = 0;
    var in_class = false;
    var i: u32 = 0;
    while (i < pattern.len) : (i += 1) {
        const c = pattern[i];
        if (c == '\\') {
            i += 1;
            continue;
        }
        if (in_class) {
            if (c == ']') in_class = false;
            continue;
        }
        if (c == '[') {
            in_class = true;
            continue;
        }
        if (c == '(') {
            const capturing = i + 1 >= pattern.len or pattern[i + 1] != '?';
            if (capturing) count += 1;
        }
    }
    assert(i == pattern.len or i == pattern.len + 1); // a trailing '\\' skips one past
    return count;
}

const Parser = struct {
    arena: std.mem.Allocator,
    pattern: []const u8,
    flags: Flags,
    pos: u32 = 0,
    nodes: std.ArrayList(Node) = .empty,
    classes: std.ArrayList(ClassSet) = .empty,
    group_count: u32 = 0,
    total_groups: u32 = 0,
    depth: u32 = 0,

    fn peek(self: *const Parser) ?u8 {
        if (self.pos >= self.pattern.len) return null;
        return self.pattern[self.pos];
    }

    fn peek_at(self: *const Parser, ahead: u32) ?u8 {
        if (self.pos + ahead >= self.pattern.len) return null;
        return self.pattern[self.pos + ahead];
    }

    fn take(self: *Parser) u8 {
        assert(self.pos < self.pattern.len);
        const c = self.pattern[self.pos];
        self.pos += 1;
        return c;
    }

    fn add_node(self: *Parser, node: Node) Error!NodeIndex {
        if (self.nodes.items.len >= node_count_max) return error.TooLarge;
        assert(self.nodes.items.len < node_count_max);
        try self.nodes.append(self.arena, node);
        return @intCast(self.nodes.items.len - 1);
    }

    /// Intern `set` into the class table, reusing an identical entry so a repeated
    /// \d or \w never eats a second slot of the bounded table.
    fn add_class(self: *Parser, set: ClassSet) Error!u16 {
        for (self.classes.items, 0..) |existing, i| {
            assert(i < limits.regexp_class_max);
            const same_bits = std.mem.eql(u8, &existing.bits, &set.bits);
            if (same_bits and existing.multibyte == set.multibyte) return @intCast(i);
        }
        if (self.classes.items.len >= limits.regexp_class_max) return error.TooLarge;
        try self.classes.append(self.arena, set);
        return @intCast(self.classes.items.len - 1);
    }

    fn parse_disjunction(self: *Parser) Error!NodeIndex {
        assert(self.depth <= limits.regexp_depth_max);
        var left = try self.parse_sequence();
        var arms: u32 = 0;
        while (self.peek() == '|') {
            if (arms >= limits.regexp_pattern_max) return error.TooLarge;
            arms += 1;
            _ = self.take();
            const right = try self.parse_sequence();
            left = try self.add_node(.{ .alt = .{ .left = left, .right = right } });
        }
        assert(arms <= limits.regexp_pattern_max);
        return left;
    }

    fn parse_sequence(self: *Parser) Error!NodeIndex {
        var left: ?NodeIndex = null;
        var terms: u32 = 0;
        while (self.peek()) |c| {
            if (c == '|' or c == ')') break;
            if (terms >= limits.regexp_pattern_max) return error.TooLarge;
            terms += 1;
            const term = try self.parse_term();
            left = if (left) |l|
                try self.add_node(.{ .concat = .{ .left = l, .right = term } })
            else
                term;
        }
        assert(terms <= limits.regexp_pattern_max);
        if (left) |l| return l;
        return try self.add_node(.empty);
    }

    fn parse_term(self: *Parser) Error!NodeIndex {
        const atom = try self.parse_atom();
        const quant = try self.parse_quantifier() orelse return atom;
        // A quantifier needs a quantifiable atom: repeating a zero-width assertion
        // is tolerated in legacy syntax (it collapses in the closure) but is an
        // error in unicode mode, matching the strict grammar.
        if (self.nodes.items[atom] == .assertion and self.flags.unicode) return error.Syntax;
        assert(quant.min <= quant.max);
        return try self.add_node(.{ .repeat = .{
            .child = atom,
            .min = quant.min,
            .max = quant.max,
            .greedy = quant.greedy,
        } });
    }

    const Quantifier = struct { min: u16, max: u16, greedy: bool };

    /// The optional quantifier after an atom: * + ? or {n} {n,} {n,m}, each with a
    /// lazy '?' suffix. A '{' that is not a valid bound is a literal in legacy
    /// syntax, so the caller sees null and re-reads it as an atom.
    fn parse_quantifier(self: *Parser) Error!?Quantifier {
        const c = self.peek() orelse return null;
        var q: Quantifier = switch (c) {
            '*' => .{ .min = 0, .max = repeat_unbounded, .greedy = true },
            '+' => .{ .min = 1, .max = repeat_unbounded, .greedy = true },
            '?' => .{ .min = 0, .max = 1, .greedy = true },
            '{' => blk: {
                const bounds = try self.parse_repeat_bounds() orelse return null;
                break :blk .{ .min = bounds.min, .max = bounds.max, .greedy = true };
            },
            else => return null,
        };
        if (c != '{') _ = self.take();
        if (self.peek() == '?') {
            _ = self.take();
            q.greedy = false;
        }
        assert(q.min <= q.max);
        assert(q.max == repeat_unbounded or q.max <= limits.regexp_repeat_max);
        return q;
    }

    const RepeatBounds = struct { min: u16, max: u16 };

    /// Parse "{n}" / "{n,}" / "{n,m}" starting at '{', consuming it only when the
    /// braces really are a bound. Counts above regexp_repeat_max are TooLarge (the
    /// compiler unrolls bounded repeats, so the cap is a program-size guard).
    fn parse_repeat_bounds(self: *Parser) Error!?RepeatBounds {
        assert(self.peek() == '{');
        const start = self.pos;
        _ = self.take();
        const min = self.parse_decimal() orelse return self.repeat_bounds_bail(start);
        var max: u64 = min;
        if (self.peek() == ',') {
            _ = self.take();
            if (self.peek() == '}') {
                max = repeat_unbounded;
            } else {
                max = self.parse_decimal() orelse return self.repeat_bounds_bail(start);
            }
        }
        if (self.peek() != '}') return self.repeat_bounds_bail(start);
        _ = self.take();
        if (max != repeat_unbounded and min > max) return error.Syntax;
        if (min > limits.regexp_repeat_max) return error.TooLarge;
        if (max != repeat_unbounded and max > limits.regexp_repeat_max) return error.TooLarge;
        assert(min <= limits.regexp_repeat_max);
        return .{ .min = @intCast(min), .max = @intCast(max) };
    }

    /// An invalid bound: legacy syntax re-reads the '{' as a literal atom (the
    /// caller sees null); unicode mode rejects it outright.
    fn repeat_bounds_bail(self: *Parser, start: u32) Error!?RepeatBounds {
        assert(start < self.pattern.len);
        assert(self.pattern[start] == '{');
        if (self.flags.unicode) return error.Syntax;
        self.pos = start;
        return null;
    }

    /// A bounded run of decimal digits as a value clamped detection-safe: null when
    /// no digit is present; values past the repeat cap saturate (the caller's cap
    /// check turns them into TooLarge).
    fn parse_decimal(self: *Parser) ?u64 {
        var n: u64 = 0;
        var digits: u32 = 0;
        while (self.peek()) |c| {
            if (c < '0' or c > '9') break;
            _ = self.take();
            digits += 1;
            if (n <= limits.regexp_repeat_max) n = n * 10 + (c - '0');
        }
        assert(digits <= self.pattern.len);
        if (digits == 0) return null;
        return n;
    }

    fn parse_atom(self: *Parser) Error!NodeIndex {
        const c = self.peek() orelse return error.Syntax;
        switch (c) {
            '^' => {
                _ = self.take();
                const kind: Assertion = if (self.flags.multiline) .line_begin else .begin;
                return try self.add_node(.{ .assertion = kind });
            },
            '$' => {
                _ = self.take();
                const kind: Assertion = if (self.flags.multiline) .line_end else .end;
                return try self.add_node(.{ .assertion = kind });
            },
            '.' => {
                _ = self.take();
                return try self.add_node(.{ .class = try self.dot_class() });
            },
            '(' => return try self.parse_group(),
            '[' => return try self.parse_class(),
            '\\' => return try self.parse_atom_escape(),
            '*', '+', '?', ')' => return error.Syntax, // nothing to repeat / stray ')'
            ']', '{', '}' => {
                if (self.flags.unicode) return error.Syntax; // lone brace or bracket
                _ = self.take();
                return try self.literal_byte_node(c);
            },
            else => {
                const bytes = self.take_code_point();
                assert(bytes.len >= 1);
                if (bytes.len == 1) return try self.literal_byte_node(bytes.data[0]);
                return try self.add_node(.{ .bytes = bytes });
            },
        }
    }

    /// One literal input byte, case-folded to a byte pair for an ASCII letter
    /// under the i flag.
    fn literal_byte_node(self: *Parser, c: u8) Error!NodeIndex {
        assert(c < 0x80);
        if (self.flags.ignore_case) {
            const lower = std.ascii.toLower(c);
            const upper = std.ascii.toUpper(c);
            if (lower != upper) {
                return try self.add_node(.{ .byte_pair = .{ .a = lower, .b = upper } });
            }
        }
        return try self.add_node(.{ .bytes = .{ .data = .{ c, 0, 0, 0 }, .len = 1 } });
    }

    /// Consume one code point's worth of pattern bytes: a whole UTF-8 sequence so
    /// a quantifier binds the full character, or a single byte on invalid UTF-8.
    fn take_code_point(self: *Parser) Node.Bytes {
        assert(self.pos < self.pattern.len);
        const first = self.pattern[self.pos];
        const width = std.unicode.utf8ByteSequenceLength(first) catch 1;
        assert(width >= 1);
        assert(width <= 4);
        if (self.pos + width > self.pattern.len) {
            _ = self.take();
            return .{ .data = .{ first, 0, 0, 0 }, .len = 1 };
        }
        var out = Node.Bytes{ .data = .{ 0, 0, 0, 0 }, .len = @intCast(width) };
        for (0..width) |i| out.data[i] = self.take();
        return out;
    }

    /// The class matching '.': every code point except the line terminators the
    /// dot excludes (none under the s flag). Non-ASCII rides the multibyte side.
    fn dot_class(self: *Parser) Error!u16 {
        var set = ClassSet{ .bits = @splat(0), .multibyte = true };
        set.set_range(0x00, 0x7f);
        if (!self.flags.dot_all) {
            set.bits['\n' >> 3] &= ~(@as(u8, 1) << ('\n' & 7));
            set.bits['\r' >> 3] &= ~(@as(u8, 1) << ('\r' & 7));
            assert(!set.has('\n'));
            assert(!set.has('\r'));
        }
        return try self.add_class(set);
    }

    fn parse_group(self: *Parser) Error!NodeIndex {
        assert(self.peek() == '(');
        _ = self.take();
        var capture_index: ?u16 = null;
        if (self.peek() == '?') {
            _ = self.take();
            const kind = self.peek() orelse return error.Syntax;
            switch (kind) {
                ':' => _ = self.take(),
                '=', '!' => return error.Unsupported, // lookahead
                '<' => return error.Unsupported, // lookbehind or a named group
                else => return error.Syntax, // (?i:..) modifiers and the like
            }
        } else {
            if (self.group_count >= limits.regexp_group_max) return error.TooLarge;
            self.group_count += 1;
            capture_index = @intCast(self.group_count);
        }
        if (self.depth >= limits.regexp_depth_max) return error.TooLarge;
        self.depth += 1;
        const body = try self.parse_disjunction();
        assert(self.depth > 0);
        self.depth -= 1;
        if (self.peek() != ')') return error.Syntax;
        _ = self.take();
        if (capture_index) |idx| {
            return try self.add_node(.{ .group = .{ .child = body, .index = idx } });
        }
        return body;
    }

    fn parse_atom_escape(self: *Parser) Error!NodeIndex {
        assert(self.peek() == '\\');
        _ = self.take();
        const c = self.peek() orelse return error.Syntax;
        switch (c) {
            'b' => {
                _ = self.take();
                return try self.add_node(.{ .assertion = .word });
            },
            'B' => {
                _ = self.take();
                return try self.add_node(.{ .assertion = .not_word });
            },
            'd', 'D', 'w', 'W', 's', 'S' => {
                _ = self.take();
                var set = ClassSet{ .bits = @splat(0), .multibyte = false };
                fill_class_kind(&set, c);
                if (self.flags.ignore_case) set.fold_ascii_case();
                if (c == 'D' or c == 'W' or c == 'S') set.negate();
                return try self.add_node(.{ .class = try self.add_class(set) });
            },
            '1'...'9' => return try self.parse_decimal_escape(),
            else => {
                const cp = try self.parse_character_escape(false);
                return try self.code_point_node(cp);
            },
        }
    }

    /// \1..\9 and beyond: a backreference when the pattern defines that many
    /// groups (rejected - it forces backtracking), else the legacy octal or
    /// identity fallback.
    fn parse_decimal_escape(self: *Parser) Error!NodeIndex {
        const first = self.peek() orelse return error.Syntax;
        assert(first >= '1');
        assert(first <= '9');
        const start = self.pos;
        const n = self.parse_decimal() orelse return error.Syntax;
        if (n <= self.total_groups) return error.Unsupported; // backreference
        if (self.flags.unicode) return error.Syntax;
        // Legacy fallback: re-read the digits as an octal escape (\8 \9 identity).
        self.pos = start;
        if (first == '8' or first == '9') {
            const d = self.take();
            return try self.literal_byte_node(d);
        }
        return try self.code_point_node(self.parse_octal_legacy());
    }

    /// Up to three octal digits, value clamped below 0x100 (the third digit only
    /// joins when it fits), matching the legacy octal escape rules.
    fn parse_octal_legacy(self: *Parser) u21 {
        var v: u21 = 0;
        var taken: u32 = 0;
        while (taken < 3) : (taken += 1) {
            const c = self.peek() orelse break;
            if (c < '0' or c > '7') break;
            const next = v * 8 + (c - '0');
            if (next > 0xff) break;
            v = next;
            _ = self.take();
        }
        assert(v <= 0xff);
        assert(taken <= 3);
        return v;
    }

    /// A CharacterEscape after '\': control letters, hex, unicode, the single-
    /// character escapes, and the identity fallback (strict in unicode mode,
    /// permissive in legacy). `in_class` admits '\b' as backspace.
    fn parse_character_escape(self: *Parser, in_class: bool) Error!u21 {
        const c = self.peek() orelse return error.Syntax;
        switch (c) {
            'f' => return self.take_as(0x0c),
            'n' => return self.take_as('\n'),
            'r' => return self.take_as('\r'),
            't' => return self.take_as('\t'),
            'v' => return self.take_as(0x0b),
            'b' => {
                assert(in_class); // outside a class \b is an assertion, handled earlier
                return self.take_as(0x08);
            },
            '0' => {
                _ = self.take();
                const next = self.peek() orelse return 0;
                if (next >= '0' and next <= '9') {
                    if (self.flags.unicode) return error.Syntax;
                    self.pos -= 1;
                    return self.parse_octal_legacy();
                }
                return 0;
            },
            '1'...'9' => {
                assert(in_class); // atom position handles decimals as backref/octal
                if (self.flags.unicode) return error.Syntax;
                if (c == '8' or c == '9') return self.take_as(c);
                return self.parse_octal_legacy();
            },
            'c' => return try self.parse_control_escape(),
            'x' => return try self.parse_hex_escape(2, 'x'),
            'u' => return try self.parse_unicode_escape(),
            'p', 'P' => {
                if (self.flags.unicode) return error.Unsupported; // \p{...} classes
                return self.take_as(c);
            },
            'k' => {
                if (self.flags.unicode) return error.Syntax; // \k<name> backreference
                return self.take_as(c);
            },
            else => {
                if (self.flags.unicode and !is_syntax_char(c) and c != '/' and c != '-') {
                    return error.Syntax; // unicode mode allows only listed escapes
                }
                if (c >= 0x80) return error.Syntax; // \ before a multi-byte sequence
                return self.take_as(c);
            },
        }
    }

    fn take_as(self: *Parser, cp: u21) u21 {
        assert(self.pos < self.pattern.len);
        _ = self.take();
        return cp;
    }

    /// \cX with X an ASCII letter is a control character; legacy syntax reads a
    /// bad \c as a literal backslash and re-parses the 'c'.
    fn parse_control_escape(self: *Parser) Error!u21 {
        assert(self.peek() == 'c');
        const letter = self.peek_at(1) orelse 0;
        const is_letter = (letter >= 'a' and letter <= 'z') or
            (letter >= 'A' and letter <= 'Z');
        if (is_letter) {
            _ = self.take();
            _ = self.take();
            return letter % 32;
        }
        if (self.flags.unicode) return error.Syntax;
        return '\\'; // the 'c' stays unconsumed and re-parses as a literal
    }

    /// \xHH (or the \uHHHH body): exactly `count` hex digits, else the legacy
    /// identity fallback on the marker character.
    fn parse_hex_escape(self: *Parser, count: u32, marker: u8) Error!u21 {
        assert(self.peek() == marker);
        assert(count == 2 or count == 4);
        var v: u21 = 0;
        var i: u32 = 0;
        while (i < count) : (i += 1) {
            const c = self.peek_at(1 + i) orelse break;
            const d = hex_digit(c) orelse break;
            v = v * 16 + d;
        }
        if (i < count) {
            if (self.flags.unicode) return error.Syntax;
            return self.take_as(marker); // identity: \x matches 'x'
        }
        self.pos += 1 + count;
        assert(v <= 0xffff);
        return v;
    }

    /// \uHHHH, plus \u{H..H} and lead/trail surrogate pairing in unicode mode.
    fn parse_unicode_escape(self: *Parser) Error!u21 {
        assert(self.peek() == 'u');
        if (self.flags.unicode and self.peek_at(1) == '{') {
            self.pos += 2;
            var v: u32 = 0;
            var digits: u32 = 0;
            while (self.peek()) |c| {
                const d = hex_digit(c) orelse break;
                digits += 1;
                if (digits > 6) return error.Syntax;
                v = v * 16 + d;
                _ = self.take();
            }
            if (digits == 0 or self.peek() != '}') return error.Syntax;
            _ = self.take();
            if (v > 0x10ffff) return error.Syntax;
            return @intCast(v);
        }
        const lead = try self.parse_hex_escape(4, 'u');
        const lead_is_high = lead >= 0xd800 and lead <= 0xdbff;
        if (self.flags.unicode and lead_is_high) {
            if (self.peek() == '\\' and self.peek_at(1) == 'u') {
                const mark = self.pos;
                self.pos += 1;
                const trail = try self.parse_hex_escape(4, 'u');
                if (trail >= 0xdc00 and trail <= 0xdfff) {
                    return 0x10000 + ((lead - 0xd800) << 10) + (trail - 0xdc00);
                }
                self.pos = mark; // not a pair; the trail escape stands alone
            }
        }
        return lead;
    }

    /// A code point as a literal node, UTF-8 encoded; lone surrogates use the
    /// same three-byte formula so a legacy \uD800 still round-trips as bytes.
    fn code_point_node(self: *Parser, cp: u21) Error!NodeIndex {
        assert(cp <= 0x10ffff);
        if (cp < 0x80) return try self.literal_byte_node(@intCast(cp));
        var out = Node.Bytes{ .data = .{ 0, 0, 0, 0 }, .len = 0 };
        out.len = encode_utf8(cp, &out.data);
        assert(out.len >= 2);
        return try self.add_node(.{ .bytes = out });
    }

    fn parse_class(self: *Parser) Error!NodeIndex {
        assert(self.peek() == '[');
        _ = self.take();
        var negated = false;
        if (self.peek() == '^') {
            _ = self.take();
            negated = true;
        }
        var set = ClassSet{ .bits = @splat(0), .multibyte = false };
        var members: u32 = 0;
        while (true) {
            const c = self.peek() orelse return error.Syntax; // unterminated class
            if (c == ']') break;
            if (members >= limits.regexp_pattern_max) return error.TooLarge;
            members += 1;
            try self.parse_class_member(&set);
        }
        assert(self.peek() == ']');
        _ = self.take();
        if (self.flags.ignore_case) set.fold_ascii_case();
        if (negated) set.negate();
        return try self.add_node(.{ .class = try self.add_class(set) });
    }

    /// One class member: an atom, a predefined class escape, or a range. Merges
    /// into `set`; class atoms above ASCII are rejected (the byte-level class
    /// cannot hold half a UTF-8 sequence).
    fn parse_class_member(self: *Parser, set: *ClassSet) Error!void {
        assert(self.peek() != null);
        assert(self.peek() != ']');
        const lo = try self.parse_class_atom(set) orelse return;
        const dash = self.peek() orelse return error.Syntax;
        if (dash != '-' or self.peek_at(1) == ']' or self.peek_at(1) == null) {
            set.set(lo);
            return;
        }
        _ = self.take();
        var probe = set.*;
        const hi = try self.parse_class_atom(&probe) orelse {
            // A class escape as a range bound: legacy reads the '-' literally.
            if (self.flags.unicode) return error.Syntax;
            set.* = probe;
            set.set(lo);
            set.set('-');
            return;
        };
        if (lo > hi) return error.Syntax; // range out of order
        set.set_range(lo, hi);
    }

    /// One class atom as an ASCII byte, or null after merging a predefined class
    /// escape (\d \w \s and negations) directly into `set`.
    fn parse_class_atom(self: *Parser, set: *ClassSet) Error!?u8 {
        const c = self.peek() orelse return error.Syntax;
        assert(c != ']');
        if (c == '\\') {
            _ = self.take();
            const esc = self.peek() orelse return error.Syntax;
            switch (esc) {
                'd', 'D', 'w', 'W', 's', 'S' => {
                    _ = self.take();
                    var kind_set = ClassSet{ .bits = @splat(0), .multibyte = false };
                    fill_class_kind(&kind_set, esc);
                    if (esc == 'D' or esc == 'W' or esc == 'S') kind_set.negate();
                    for (&set.bits, kind_set.bits) |*b, kb| b.* |= kb;
                    set.multibyte = set.multibyte or kind_set.multibyte;
                    return null;
                },
                'p', 'P' => {
                    if (self.flags.unicode) return error.Unsupported;
                    _ = self.take();
                    return esc;
                },
                else => {
                    const cp = try self.parse_character_escape(true);
                    if (cp > 0x7f) return error.Unsupported; // non-ASCII class atom
                    return @intCast(cp);
                },
            }
        }
        if (c >= 0x80) return error.Unsupported; // non-ASCII class atom
        _ = self.take();
        return c;
    }
};

fn hex_digit(c: u8) ?u21 {
    return switch (c) {
        '0'...'9' => c - '0',
        'a'...'f' => c - 'a' + 10,
        'A'...'F' => c - 'A' + 10,
        else => null,
    };
}

fn is_syntax_char(c: u8) bool {
    return switch (c) {
        '^', '$', '\\', '.', '*', '+', '?', '(', ')', '[', ']', '{', '}', '|' => true,
        else => false,
    };
}

/// Fill `set` with the positive form of a predefined class (\d \w \s); the caller
/// negates for the uppercase variants. \s is the ASCII whitespace set (the
/// non-ASCII space code points live outside the byte-level class model).
fn fill_class_kind(set: *ClassSet, kind: u8) void {
    assert(!set.multibyte);
    switch (kind) {
        'd', 'D' => set.set_range('0', '9'),
        'w', 'W' => {
            set.set_range('0', '9');
            set.set_range('A', 'Z');
            set.set_range('a', 'z');
            set.set('_');
        },
        's', 'S' => {
            set.set('\t');
            set.set('\n');
            set.set(0x0b);
            set.set(0x0c);
            set.set('\r');
            set.set(' ');
        },
        else => unreachable,
    }
    assert(set.has(if (kind == 's' or kind == 'S') ' ' else '0'));
}

/// UTF-8 encode `cp` into `out`, returning the width. Surrogates use the plain
/// three-byte formula so legacy lone-surrogate escapes stay representable.
fn encode_utf8(cp: u21, out: *[4]u8) u8 {
    assert(cp <= 0x10ffff);
    if (cp < 0x80) {
        out[0] = @intCast(cp);
        return 1;
    }
    if (cp < 0x800) {
        out[0] = @intCast(0xc0 | (cp >> 6));
        out[1] = @intCast(0x80 | (cp & 0x3f));
        return 2;
    }
    if (cp < 0x10000) {
        out[0] = @intCast(0xe0 | (cp >> 12));
        out[1] = @intCast(0x80 | ((cp >> 6) & 0x3f));
        out[2] = @intCast(0x80 | (cp & 0x3f));
        return 3;
    }
    out[0] = @intCast(0xf0 | (cp >> 18));
    out[1] = @intCast(0x80 | ((cp >> 12) & 0x3f));
    out[2] = @intCast(0x80 | ((cp >> 6) & 0x3f));
    out[3] = @intCast(0x80 | (cp & 0x3f));
    return 4;
}

// ---- tests ----

const testing = std.testing;

test "parse: literals, quantifiers, alternation, groups build a bounded tree" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const p = try parse(arena, "a(bc|d)*e?", .{});
    try testing.expect(p.nodes.len > 0);
    try testing.expectEqual(@as(u32, 1), p.group_count);
    const q = try parse(arena, "^\\d{2,4}[a-z]$", .{});
    try testing.expectEqual(@as(u32, 0), q.group_count);
    try testing.expectEqual(@as(usize, 2), q.classes.len);
}

test "parse: malformed patterns are Syntax errors, never panics" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const bad = [_][]const u8{ "(", ")", "a)", "[a", "*", "+a", "?", "a{2,1}", "(?", "(?i:a)" };
    for (bad) |pattern| {
        try testing.expectError(error.Syntax, parse(arena, pattern, .{}));
    }
    try testing.expectError(error.Syntax, parse(arena, "a{1", .{ .unicode = true }));
    try testing.expectError(error.Syntax, parse(arena, "]", .{ .unicode = true }));
}

test "parse: backtracking constructs are rejected as Unsupported" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    try testing.expectError(error.Unsupported, parse(arena, "(a)\\1", .{}));
    try testing.expectError(error.Unsupported, parse(arena, "(?=a)", .{}));
    try testing.expectError(error.Unsupported, parse(arena, "(?!a)", .{}));
    try testing.expectError(error.Unsupported, parse(arena, "(?<=a)b", .{}));
    try testing.expectError(error.Unsupported, parse(arena, "(?<name>a)", .{}));
    try testing.expectError(error.Unsupported, parse(arena, "\\p{L}", .{ .unicode = true }));
}

test "parse: legacy fallbacks keep annex-b patterns parseable" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    _ = try parse(arena, "\\2", .{}); // octal escape: no groups defined
    _ = try parse(arena, "a{,2}", .{}); // literal braces
    _ = try parse(arena, "]", .{}); // literal bracket
    _ = try parse(arena, "\\p", .{}); // identity escape
    _ = try parse(arena, "[\\d-x]", .{}); // class-escape range bound reads '-' literally
    _ = try parse(arena, "^*", .{}); // quantified assertion tolerated in legacy
    try testing.expectError(error.Syntax, parse(arena, "^*", .{ .unicode = true }));
}

test "parse: every cap is a real runtime check" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const big = try arena.alloc(u8, limits.regexp_pattern_max + 1);
    @memset(big, 'a');
    try testing.expectError(error.TooLarge, parse(arena, big, .{}));
    try testing.expectError(error.TooLarge, parse(arena, "a{999}", .{}));
    var deep: std.ArrayList(u8) = .empty;
    for (0..limits.regexp_depth_max + 1) |_| try deep.append(arena, '(');
    for (0..limits.regexp_depth_max + 1) |_| try deep.append(arena, ')');
    try testing.expectError(error.TooLarge, parse(arena, deep.items, .{}));
    var many_groups: std.ArrayList(u8) = .empty;
    for (0..limits.regexp_group_max + 1) |_| try many_groups.appendSlice(arena, "(a)");
    try testing.expectError(error.TooLarge, parse(arena, many_groups.items, .{}));
}

test "parse: case folding and dot lower into classes and byte pairs" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const p = try parse(arena, "a.", .{ .ignore_case = true });
    var saw_pair = false;
    var saw_class = false;
    for (p.nodes) |n| {
        switch (n) {
            .byte_pair => |bp| {
                try testing.expectEqual(@as(u8, 'a'), bp.a);
                try testing.expectEqual(@as(u8, 'A'), bp.b);
                saw_pair = true;
            },
            .class => |idx| {
                const set = p.classes[idx];
                try testing.expect(set.multibyte);
                try testing.expect(set.has('x'));
                try testing.expect(!set.has('\n'));
                saw_class = true;
            },
            else => {},
        }
    }
    try testing.expect(saw_pair);
    try testing.expect(saw_class);
}
