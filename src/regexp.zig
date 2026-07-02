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

// ---- the NFA program ----

/// One matcher instruction packed into a u64 word: op(8) | a(8) | b(16) | x(32).
/// The consuming ops (byte/byte2/range/class) each eat exactly one input byte, so
/// the Pike VM advances every live thread in lockstep; the rest are zero-width.
pub const Op = enum(u8) {
    /// Consume the byte `a`.
    byte,
    /// Consume `a` or the low byte of `b` (a case-folded letter).
    byte2,
    /// Consume one byte in [a, low(b)] inclusive (a UTF-8 sequence arm).
    range,
    /// Consume one byte the class bitmap `b` admits.
    class,
    /// Fork: try pc `b` first (preferred), then pc `x`.
    split,
    /// Continue at pc `x`.
    jump,
    /// Record the current position into capture slot `a`; b=1 clears the slot
    /// instead (the per-iteration capture reset of a quantified group).
    save,
    /// Zero-width assertion `a` (an Assertion value): anchors and \b \B.
    check,
    /// The whole pattern matched.
    match,
};

pub const Inst = struct { op: Op, a: u8, b: u16, x: u32 };

pub const prog_header_bytes: u32 = 16;
pub const inst_bytes: u32 = 8;
pub const class_bytes: u32 = 32;

/// The capture-slot value meaning "not set" (input is capped well below it).
pub const cap_none: u32 = std.math.maxInt(u32);

fn make_inst(op: Op, a: u8, b: u16, x: u32) u64 {
    assert(x <= limits.regexp_prog_max or x == 0);
    return @as(u64, @intFromEnum(op)) |
        (@as(u64, a) << 8) |
        (@as(u64, b) << 16) |
        (@as(u64, x) << 32);
}

fn unpack_inst(word: u64) Inst {
    const op_raw: u8 = @truncate(word);
    assert(op_raw <= @intFromEnum(Op.match));
    return .{
        .op = @enumFromInt(op_raw),
        .a = @truncate(word >> 8),
        .b = @truncate(word >> 16),
        .x = @truncate(word >> 32),
    };
}

/// A decoded view over a serialized program: header fields plus the instruction
/// and class regions. Byte offsets only - valid for any alignment.
pub const Program = struct {
    insts: []const u8,
    classes: []const u8,
    inst_count: u32,
    nsave: u32,

    pub fn inst_at(self: *const Program, pc: u32) Inst {
        assert(pc < self.inst_count);
        const word = std.mem.readInt(u64, self.insts[pc * inst_bytes ..][0..inst_bytes], .little);
        return unpack_inst(word);
    }

    fn class_has(self: *const Program, index: u16, c: u8) bool {
        assert(@as(u32, index) * class_bytes < self.classes.len);
        const bits = self.classes[@as(u32, index) * class_bytes ..][0..class_bytes];
        return bits[c >> 3] & (@as(u8, 1) << @intCast(c & 7)) != 0;
    }
};

/// Compile a parsed pattern into a serialized program: a 16-byte header, then the
/// instruction words, then the class bitmaps. Emission is capped by
/// regexp_prog_max (a real check - bounded {n,m} unrolling multiplies nodes), so
/// a huge pattern fails fast instead of growing without bound.
pub fn compile(arena: std.mem.Allocator, parsed: *const Parsed) Error![]const u8 {
    assert(parsed.group_count <= limits.regexp_group_max);
    assert(parsed.classes.len <= limits.regexp_class_max);
    var e = Emitter{ .arena = arena, .parsed = parsed };
    const nsave: u32 = 2 * (parsed.group_count + 1);
    _ = try e.emit_inst(.save, 0, 0, 0);
    try e.emit_node(parsed.root);
    _ = try e.emit_inst(.save, 1, 0, 0);
    _ = try e.emit_inst(.match, 0, 0, 0);
    const inst_count: u32 = @intCast(e.words.items.len);
    assert(inst_count >= 3);
    const class_count: u32 = @intCast(parsed.classes.len);
    const total = prog_header_bytes + inst_count * inst_bytes + class_count * class_bytes;
    const bytes = try arena.alloc(u8, total);
    std.mem.writeInt(u32, bytes[0..4], inst_count, .little);
    std.mem.writeInt(u32, bytes[4..8], nsave, .little);
    std.mem.writeInt(u32, bytes[8..12], class_count, .little);
    std.mem.writeInt(u32, bytes[12..16], 0, .little);
    for (e.words.items, 0..) |word, i| {
        const at = prog_header_bytes + i * inst_bytes;
        std.mem.writeInt(u64, bytes[at..][0..inst_bytes], word, .little);
    }
    const class_base = prog_header_bytes + inst_count * inst_bytes;
    for (parsed.classes, 0..) |set, i| {
        const at = class_base + i * class_bytes;
        @memcpy(bytes[at..][0..class_bytes], &set.bits);
    }
    return bytes;
}

/// Decode and validate a serialized program. Null on any inconsistency - length
/// mismatches, out-of-range opcodes, jump targets, save slots, or class indices -
/// so the matcher can trust every instruction it fetches.
pub fn view(bytes: []const u8) ?Program {
    const prog = view_header(bytes) orelse return null;
    const class_count: u32 = @intCast(prog.classes.len / class_bytes);
    var pc: u32 = 0;
    while (pc < prog.inst_count) : (pc += 1) {
        if (!inst_valid(&prog, pc, class_count)) return null;
    }
    assert(prog.inst_count >= 1);
    return prog;
}

/// Decode a program with header and length checks only, skipping the
/// per-instruction walk. For re-reading an instance's cached program on every
/// exec: the buffer passed full view() validation once at construction and
/// lives in a non-writable hidden slot no script key can name, so its
/// instructions cannot have changed since.
pub fn view_header(bytes: []const u8) ?Program {
    if (bytes.len < prog_header_bytes) return null;
    const inst_count = std.mem.readInt(u32, bytes[0..4], .little);
    const nsave = std.mem.readInt(u32, bytes[4..8], .little);
    const class_count = std.mem.readInt(u32, bytes[8..12], .little);
    if (inst_count == 0 or inst_count > limits.regexp_prog_max) return null;
    if (nsave < 2 or nsave > 2 * (limits.regexp_group_max + 1)) return null;
    if (nsave % 2 != 0) return null;
    if (class_count > limits.regexp_class_max) return null;
    const want = prog_header_bytes + inst_count * inst_bytes + class_count * class_bytes;
    if (bytes.len != want) return null;
    assert(bytes.len >= prog_header_bytes);
    return .{
        .insts = bytes[prog_header_bytes .. prog_header_bytes + inst_count * inst_bytes],
        .classes = bytes[prog_header_bytes + inst_count * inst_bytes ..],
        .inst_count = inst_count,
        .nsave = nsave,
    };
}

fn inst_valid(prog: *const Program, pc: u32, class_count: u32) bool {
    assert(pc < prog.inst_count);
    const word = std.mem.readInt(u64, prog.insts[pc * inst_bytes ..][0..inst_bytes], .little);
    const op_raw: u8 = @truncate(word);
    if (op_raw > @intFromEnum(Op.match)) return false;
    const inst = unpack_inst(word);
    return switch (inst.op) {
        .byte, .byte2, .match => true,
        .range => inst.a <= inst.b and inst.b <= 0xff,
        .class => inst.b < class_count,
        .split => inst.b < prog.inst_count and inst.x < prog.inst_count,
        .jump => inst.x < prog.inst_count,
        .save => inst.a < prog.nsave and inst.b <= 1,
        .check => inst.a <= @intFromEnum(Assertion.not_word),
    };
}

const Emitter = struct {
    arena: std.mem.Allocator,
    parsed: *const Parsed,
    words: std.ArrayList(u64) = .empty,

    fn here(self: *const Emitter) u32 {
        return @intCast(self.words.items.len);
    }

    fn emit_inst(self: *Emitter, op: Op, a: u8, b: u16, x: u32) Error!u32 {
        if (self.words.items.len >= limits.regexp_prog_max) return error.TooLarge;
        assert(self.words.items.len < limits.regexp_prog_max);
        try self.words.append(self.arena, make_inst(op, a, b, x));
        return @intCast(self.words.items.len - 1);
    }

    fn patch_b(self: *Emitter, at: u32, target: u32) void {
        assert(at < self.words.items.len);
        assert(target <= self.words.items.len);
        const word = self.words.items[at] & ~(@as(u64, 0xffff) << 16);
        self.words.items[at] = word | (@as(u64, @as(u16, @intCast(target))) << 16);
    }

    fn patch_x(self: *Emitter, at: u32, target: u32) void {
        assert(at < self.words.items.len);
        assert(target <= self.words.items.len);
        const word = self.words.items[at] & 0xffffffff;
        self.words.items[at] = word | (@as(u64, target) << 32);
    }

    /// Emit `index`'s subtree. Concat and alt chains are walked iteratively along
    /// their left spines (a long pattern builds a deep chain, which must not
    /// become native recursion); recursion happens only through group and repeat
    /// nesting, already depth-capped by the parser.
    fn emit_node(self: *Emitter, index: NodeIndex) Error!void {
        assert(index < self.parsed.nodes.len);
        switch (self.parsed.nodes[index]) {
            .empty => {},
            .bytes => |b| {
                assert(b.len >= 1);
                assert(b.len <= 4);
                for (b.data[0..b.len]) |c| _ = try self.emit_inst(.byte, c, 0, 0);
            },
            .byte_pair => |bp| _ = try self.emit_inst(.byte2, bp.a, bp.b, 0),
            .class => |idx| try self.emit_class_ref(idx),
            .concat => try self.emit_concat_spine(index),
            .alt => try self.emit_alt_spine(index),
            .repeat => |r| try self.emit_repeat(r),
            .group => |g| {
                assert(g.index >= 1);
                assert(2 * g.index + 1 < 2 * (limits.regexp_group_max + 1));
                _ = try self.emit_inst(.save, @intCast(2 * g.index), 0, 0);
                try self.emit_node(g.child);
                _ = try self.emit_inst(.save, @intCast(2 * g.index + 1), 0, 0);
            },
            .assertion => |kind| _ = try self.emit_inst(.check, @intFromEnum(kind), 0, 0),
        }
    }

    /// Children are appended before their parents, so walking down any child edge
    /// strictly decreases the index - the spine loops below terminate within
    /// nodes.len steps by construction.
    fn emit_concat_spine(self: *Emitter, index: NodeIndex) Error!void {
        assert(self.parsed.nodes[index] == .concat);
        var rights: std.ArrayList(NodeIndex) = .empty;
        var cur = index;
        while (self.parsed.nodes[cur] == .concat) {
            const pair = self.parsed.nodes[cur].concat;
            assert(pair.left < cur);
            assert(pair.right < cur);
            try rights.append(self.arena, pair.right);
            cur = pair.left;
        }
        try self.emit_node(cur);
        var i = rights.items.len;
        while (i > 0) {
            i -= 1;
            try self.emit_node(rights.items[i]);
        }
    }

    fn emit_alt_spine(self: *Emitter, index: NodeIndex) Error!void {
        assert(self.parsed.nodes[index] == .alt);
        var rights: std.ArrayList(NodeIndex) = .empty;
        var cur = index;
        while (self.parsed.nodes[cur] == .alt) {
            const pair = self.parsed.nodes[cur].alt;
            assert(pair.left < cur);
            assert(pair.right < cur);
            try rights.append(self.arena, pair.right);
            cur = pair.left;
        }
        var jumps: std.ArrayList(u32) = .empty;
        var arm = cur;
        var remaining = rights.items.len;
        while (remaining > 0) : (remaining -= 1) {
            const s = try self.emit_inst(.split, 0, 0, 0);
            self.patch_b(s, s + 1);
            try self.emit_node(arm);
            try jumps.append(self.arena, try self.emit_inst(.jump, 0, 0, 0));
            self.patch_x(s, self.here());
            arm = rights.items[remaining - 1];
        }
        try self.emit_node(arm);
        for (jumps.items) |j| self.patch_x(j, self.here());
        assert(jumps.items.len == rights.items.len);
    }

    /// A class reference: one class instruction for the ASCII bitmap, plus the
    /// multi-byte UTF-8 alternation when the class includes every non-ASCII code
    /// point (dot and negated classes), keeping each op a one-byte consumer.
    fn emit_class_ref(self: *Emitter, idx: u16) Error!void {
        assert(idx < self.parsed.classes.len);
        const set = self.parsed.classes[idx];
        if (!set.multibyte) {
            _ = try self.emit_inst(.class, 0, idx, 0);
            return;
        }
        const s = try self.emit_inst(.split, 0, 0, 0);
        self.patch_b(s, s + 1);
        _ = try self.emit_inst(.class, 0, idx, 0);
        const j = try self.emit_inst(.jump, 0, 0, 0);
        self.patch_x(s, self.here());
        try self.emit_multibyte();
        self.patch_x(j, self.here());
    }

    /// One well-formed multi-byte UTF-8 sequence as three range-chain arms
    /// (2-, 3-, then 4-byte forms). Overlong and truncated sequences stay
    /// unmatched, so a negated class can never split a character.
    fn emit_multibyte(self: *Emitter) Error!void {
        const s1 = try self.emit_inst(.split, 0, 0, 0);
        self.patch_b(s1, s1 + 1);
        _ = try self.emit_inst(.range, 0xc2, 0xdf, 0);
        _ = try self.emit_inst(.range, 0x80, 0xbf, 0);
        const j1 = try self.emit_inst(.jump, 0, 0, 0);
        self.patch_x(s1, self.here());
        const s2 = try self.emit_inst(.split, 0, 0, 0);
        self.patch_b(s2, s2 + 1);
        _ = try self.emit_inst(.range, 0xe0, 0xef, 0);
        _ = try self.emit_inst(.range, 0x80, 0xbf, 0);
        _ = try self.emit_inst(.range, 0x80, 0xbf, 0);
        const j2 = try self.emit_inst(.jump, 0, 0, 0);
        self.patch_x(s2, self.here());
        _ = try self.emit_inst(.range, 0xf0, 0xf4, 0);
        _ = try self.emit_inst(.range, 0x80, 0xbf, 0);
        _ = try self.emit_inst(.range, 0x80, 0xbf, 0);
        _ = try self.emit_inst(.range, 0x80, 0xbf, 0);
        self.patch_x(j1, self.here());
        self.patch_x(j2, self.here());
    }

    /// Bounded unrolling: `min` mandatory copies, then either a split loop (no
    /// upper bound) or `max - min` optional copies that each may bail to the end.
    /// Every copy re-emits the child, so the emit_inst cap is the real guard
    /// against multiplied growth. Each iteration first clears the captures of
    /// every group inside the body, matching the spec's per-iteration reset.
    fn emit_repeat(self: *Emitter, r: Node.Repeat) Error!void {
        assert(r.min <= r.max);
        assert(r.max == repeat_unbounded or r.max <= limits.regexp_repeat_max);
        const clears = try self.collect_group_slots(r.child);
        var i: u32 = 0;
        while (i < r.min) : (i += 1) {
            try self.emit_clears(clears);
            try self.emit_node(r.child);
        }
        if (r.max == repeat_unbounded) {
            const loop = self.here();
            const s = try self.emit_inst(.split, 0, 0, 0);
            try self.emit_clears(clears);
            try self.emit_node(r.child);
            const j = try self.emit_inst(.jump, 0, 0, 0);
            self.patch_x(j, loop);
            const done = self.here();
            if (r.greedy) {
                self.patch_b(s, s + 1);
                self.patch_x(s, done);
            } else {
                self.patch_b(s, done);
                self.patch_x(s, s + 1);
            }
            return;
        }
        var bails: std.ArrayList(u32) = .empty;
        var extra: u32 = r.min;
        while (extra < r.max) : (extra += 1) {
            const s = try self.emit_inst(.split, 0, 0, 0);
            if (r.greedy) self.patch_b(s, s + 1);
            try bails.append(self.arena, s);
            try self.emit_clears(clears);
            try self.emit_node(r.child);
        }
        const done = self.here();
        for (bails.items) |s| {
            if (r.greedy) self.patch_x(s, done) else {
                self.patch_b(s, done);
                self.patch_x(s, s + 1);
            }
        }
        assert(bails.items.len == r.max - r.min);
    }

    fn emit_clears(self: *Emitter, slots: []const u8) Error!void {
        assert(slots.len <= 2 * limits.regexp_group_max);
        assert(slots.len % 2 == 0);
        for (slots) |slot| _ = try self.emit_inst(.save, slot, 1, 0);
    }

    /// The capture slots of every group inside `index`'s subtree, walked with an
    /// explicit stack (child indices strictly decrease, so nodes.len bounds it).
    fn collect_group_slots(self: *Emitter, index: NodeIndex) Error![]const u8 {
        assert(index < self.parsed.nodes.len);
        var slots: std.ArrayList(u8) = .empty;
        var stack: std.ArrayList(NodeIndex) = .empty;
        try stack.append(self.arena, index);
        var visited: u32 = 0;
        while (stack.items.len > 0) {
            if (visited >= node_count_max) return error.TooLarge;
            visited += 1;
            const cur = stack.pop() orelse break;
            switch (self.parsed.nodes[cur]) {
                .empty, .bytes, .byte_pair, .class, .assertion => {},
                .concat => |p| {
                    try stack.append(self.arena, p.left);
                    try stack.append(self.arena, p.right);
                },
                .alt => |p| {
                    try stack.append(self.arena, p.left);
                    try stack.append(self.arena, p.right);
                },
                .repeat => |rep| try stack.append(self.arena, rep.child),
                .group => |g| {
                    assert(2 * g.index + 1 <= 0xff);
                    try slots.append(self.arena, @intCast(2 * g.index));
                    try slots.append(self.arena, @intCast(2 * g.index + 1));
                    try stack.append(self.arena, g.child);
                },
            }
        }
        assert(visited <= node_count_max);
        return slots.items;
    }
};

// ---- the Pike VM ----

pub const RunError = error{
    OutOfMemory,
    /// The input string is over regexp_input_max.
    InputTooLarge,
    /// The weighted visit budget ran out (a defensive ceiling on the already
    /// linear program-times-input work product).
    Budget,
};

/// The u32 count of one matcher scratch slab for `prog`: thread lists, capture
/// rows, seen stamps, the capture scratch, and the closure stack. A caller
/// looping over one program (a global match) allocates this once and hands it
/// to every run.
pub fn scratch_words(prog: *const Program) u32 {
    assert(prog.inst_count >= 1);
    assert(prog.nsave >= 2);
    const n: u32 = prog.inst_count;
    const k: u32 = prog.nsave;
    const stack_cap: u32 = 3 * n + 8;
    return 2 * n + 2 * n * k + 2 * n + k + 2 * stack_cap;
}

/// Match `prog` against `input` from byte offset `start`: unanchored (each
/// position seeds a lowest-priority thread) unless `sticky`. On a match, returns
/// true with `caps_out` (length prog.nsave) holding byte offsets - slots 0/1 are
/// the whole match, 2i/2i+1 group i, cap_none where a group did not participate.
///
/// All alternatives advance in lockstep one byte at a time; a pc joins a thread
/// list at most once per position (the seen stamp), so total work is bounded by
/// program size times input length with no backtracking - a pathological pattern
/// returns fast instead of hanging. Scratch is `scratch` when provided (sized by
/// scratch_words, reusable across runs) or one allocation freed on return; the
/// per-byte loop allocates nothing either way.
pub fn run(
    gpa: std.mem.Allocator,
    prog: *const Program,
    input: []const u8,
    start: u32,
    sticky: bool,
    caps_out: []u32,
    scratch: ?[]u32,
) RunError!bool {
    if (input.len > limits.regexp_input_max) return error.InputTooLarge;
    if (start > input.len) return false;
    assert(caps_out.len == prog.nsave);
    assert(prog.inst_count >= 1);
    const n: u32 = prog.inst_count;
    const k: u32 = prog.nsave;
    const stack_cap: u32 = 3 * n + 8;
    const slab_words: u32 = scratch_words(prog);
    if (scratch) |s| {
        if (s.len < slab_words) return error.OutOfMemory;
    }
    const slab = if (scratch) |s| s[0..slab_words] else try gpa.alloc(u32, slab_words);
    defer if (scratch == null) gpa.free(slab);
    var at: u32 = 0;
    var a = List{
        .pcs = carve(slab, &at, n),
        .caps = carve(slab, &at, n * k),
        .seen = carve(slab, &at, n),
        .gen = 1,
    };
    var b = List{
        .pcs = carve(slab, &at, n),
        .caps = carve(slab, &at, n * k),
        .seen = carve(slab, &at, n),
        .gen = 2,
    };
    var m = Matcher{
        .prog = prog,
        .input = input,
        .cur_caps = carve(slab, &at, k),
        .stack = carve(slab, &at, 2 * stack_cap),
        .stack_cap = stack_cap,
        .visit_cost = 1 + k / 8,
    };
    assert(at == slab_words);
    @memset(a.seen, 0);
    @memset(b.seen, 0);
    return m.match_loop(&a, &b, start, sticky, caps_out);
}

fn carve(slab: []u32, at: *u32, len: u32) []u32 {
    assert(at.* + len <= slab.len);
    const out = slab[at.*..][0..len];
    at.* += len;
    return out;
}

const List = struct {
    pcs: []u32,
    caps: []u32,
    seen: []u32,
    gen: u32,
    count: u32 = 0,
};

const closure_restore_bit: u32 = 1 << 31;

const Matcher = struct {
    prog: *const Program,
    input: []const u8,
    cur_caps: []u32,
    stack: []u32,
    stack_cap: u32,
    visit_cost: u64,
    budget: u64 = 0,

    /// The position loop: seed, scan the current list, swap. Iterations are
    /// bounded by the input length; each position's work is bounded by the
    /// closure's once-per-pc stamp.
    fn match_loop(
        self: *Matcher,
        clist: *List,
        nlist: *List,
        start: u32,
        sticky: bool,
        caps_out: []u32,
    ) RunError!bool {
        assert(start <= self.input.len);
        const len: u32 = @intCast(self.input.len);
        var matched = false;
        var next_gen: u32 = 3;
        var pos = start;
        while (true) {
            assert(pos <= len);
            const seed = !matched and (pos == start or !sticky);
            if (seed) {
                @memset(self.cur_caps, cap_none);
                try self.add_thread(clist, 0, pos);
            }
            if (try self.scan_list(clist, nlist, pos, caps_out)) matched = true;
            if (pos >= len) break;
            if (nlist.count == 0 and (matched or sticky)) break;
            const spent = clist.*;
            clist.* = nlist.*;
            nlist.* = spent;
            nlist.count = 0;
            nlist.gen = next_gen;
            next_gen += 1;
            pos += 1;
        }
        assert(pos <= len);
        return matched;
    }

    /// Advance every thread over the byte at `pos`, in priority order. A match
    /// thread records its captures and cuts the lower-priority rest of the list;
    /// higher-priority continuations already in `nlist` may still override it on
    /// a later position.
    fn scan_list(
        self: *Matcher,
        clist: *const List,
        nlist: *List,
        pos: u32,
        caps_out: []u32,
    ) RunError!bool {
        assert(clist.count <= self.prog.inst_count);
        const k = self.prog.nsave;
        const c: u8 = if (pos < self.input.len) self.input[pos] else 0;
        var i: u32 = 0;
        while (i < clist.count) : (i += 1) {
            const pc = clist.pcs[i];
            const inst = self.prog.inst_at(pc);
            const eat = switch (inst.op) {
                .byte => pos < self.input.len and c == inst.a,
                .byte2 => pos < self.input.len and (c == inst.a or c == @as(u8, @truncate(inst.b))),
                .range => pos < self.input.len and c >= inst.a and c <= @as(u8, @truncate(inst.b)),
                .class => pos < self.input.len and self.prog.class_has(inst.b, c),
                .match => {
                    @memcpy(caps_out, clist.caps[i * k ..][0..k]);
                    return true;
                },
                // The closure appends only consuming or match instructions.
                .split, .jump, .save, .check => no_eat: {
                    assert(false);
                    break :no_eat false;
                },
            };
            if (!eat) continue;
            @memcpy(self.cur_caps, clist.caps[i * k ..][0..k]);
            try self.add_thread(nlist, pc + 1, pos + 1);
        }
        return false;
    }

    /// The epsilon closure from `start_pc` at `pos`, appending each reachable
    /// consuming/match pc to `list` with a copy of the capture context. An
    /// explicit stack with save-undo entries replaces recursion; the per-list
    /// generation stamp admits a pc once, which both keeps priority order (the
    /// first, most-preferred path wins) and bounds the closure to program size.
    fn add_thread(self: *Matcher, list: *List, start_pc: u32, pos: u32) RunError!void {
        assert(start_pc < self.prog.inst_count);
        assert(pos <= self.input.len);
        const k = self.prog.nsave;
        var sp: u32 = 0;
        try self.closure_push(&sp, start_pc, 0);
        while (sp > 0) {
            sp -= 1;
            const tag = self.stack[2 * sp];
            const val = self.stack[2 * sp + 1];
            if (tag & closure_restore_bit != 0) {
                const slot = tag & ~closure_restore_bit;
                assert(slot < k);
                self.cur_caps[slot] = val;
                continue;
            }
            const pc = tag;
            if (list.seen[pc] == list.gen) continue;
            list.seen[pc] = list.gen;
            self.budget += self.visit_cost;
            if (self.budget > limits.regexp_steps_max) return error.Budget;
            const inst = self.prog.inst_at(pc);
            switch (inst.op) {
                .jump => try self.closure_push(&sp, inst.x, 0),
                .split => {
                    try self.closure_push(&sp, inst.x, 0);
                    try self.closure_push(&sp, inst.b, 0); // pops first: the preferred arm
                },
                .save => {
                    const slot: u32 = inst.a;
                    assert(slot < k);
                    try self.closure_push(&sp, slot | closure_restore_bit, self.cur_caps[slot]);
                    self.cur_caps[slot] = if (inst.b == 1) cap_none else pos;
                    try self.closure_push(&sp, pc + 1, 0);
                },
                .check => {
                    if (self.assertion_holds(@enumFromInt(inst.a), pos)) {
                        try self.closure_push(&sp, pc + 1, 0);
                    }
                },
                .byte, .byte2, .range, .class, .match => {
                    assert(list.count < self.prog.inst_count);
                    list.pcs[list.count] = pc;
                    @memcpy(list.caps[list.count * k ..][0..k], self.cur_caps);
                    list.count += 1;
                },
            }
        }
        assert(sp == 0);
    }

    /// A push over the closure stack's structural bound (3 per visited pc) means
    /// a broken invariant; failing with Budget keeps it a real runtime stop.
    fn closure_push(self: *Matcher, sp: *u32, tag: u32, value: u32) RunError!void {
        assert(sp.* <= self.stack_cap);
        if (sp.* >= self.stack_cap) return error.Budget;
        self.stack[2 * sp.*] = tag;
        self.stack[2 * sp.* + 1] = value;
        sp.* += 1;
    }

    fn assertion_holds(self: *const Matcher, kind: Assertion, pos: u32) bool {
        assert(pos <= self.input.len);
        const len = self.input.len;
        return switch (kind) {
            .begin => pos == 0,
            .end => pos == len,
            .line_begin => pos == 0 or is_line_break(self.input[pos - 1]),
            .line_end => pos == len or is_line_break(self.input[pos]),
            .word => self.word_before(pos) != self.word_at(pos),
            .not_word => self.word_before(pos) == self.word_at(pos),
        };
    }

    fn word_before(self: *const Matcher, pos: u32) bool {
        assert(pos <= self.input.len);
        if (pos == 0) return false;
        return is_word_byte(self.input[pos - 1]);
    }

    fn word_at(self: *const Matcher, pos: u32) bool {
        assert(pos <= self.input.len);
        if (pos >= self.input.len) return false;
        return is_word_byte(self.input[pos]);
    }
};

fn is_line_break(c: u8) bool {
    return c == '\n' or c == '\r';
}

fn is_word_byte(c: u8) bool {
    return (c >= '0' and c <= '9') or
        (c >= 'A' and c <= 'Z') or
        (c >= 'a' and c <= 'z') or
        c == '_';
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

fn compile_pattern(arena: std.mem.Allocator, pattern: []const u8, flags: Flags) Error!Program {
    const parsed = try parse(arena, pattern, flags);
    const bytes = try compile(arena, &parsed);
    return view(bytes) orelse error.Syntax;
}

test "compile: programs serialize, validate, and stay within the cap" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const prog = try compile_pattern(arena, "a(bc|d)*e?", .{});
    try testing.expect(prog.inst_count >= 10);
    try testing.expectEqual(@as(u32, 4), prog.nsave);
    try testing.expectEqual(Op.save, prog.inst_at(0).op);
    try testing.expectEqual(Op.match, prog.inst_at(prog.inst_count - 1).op);
    const dot = try compile_pattern(arena, ".", .{});
    try testing.expect(dot.inst_count > 13); // the class arm plus the UTF-8 alternation
    try testing.expectEqual(@as(usize, class_bytes), dot.classes.len);
}

test "compile: bounded unrolling hits the program cap as TooLarge" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    // 256 * 256 unrolled copies overflow regexp_prog_max long before overflowing memory.
    try testing.expectError(error.TooLarge, compile_pattern(arena, "(?:a{256}){256}", .{}));
    const ok = try compile_pattern(arena, "a{2,4}", .{});
    try testing.expect(ok.inst_count >= 8);
}

const TestMatch = struct { ok: bool, caps: [8]u32 };

fn run_pattern(pattern: []const u8, flags: Flags, input: []const u8) !TestMatch {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const prog = try compile_pattern(arena, pattern, flags);
    const caps = try arena.alloc(u32, prog.nsave);
    const ok = try run(testing.allocator, &prog, input, 0, flags.sticky, caps, null);
    var out = TestMatch{ .ok = ok, .caps = @splat(cap_none) };
    for (caps, 0..) |v, i| {
        if (i < out.caps.len) out.caps[i] = v;
    }
    return out;
}

test "run: literals, quantifiers, and alternation follow leftmost-first order" {
    const hit = try run_pattern("ab", .{}, "xxabyy");
    try testing.expect(hit.ok);
    try testing.expectEqual(@as(u32, 2), hit.caps[0]);
    try testing.expectEqual(@as(u32, 4), hit.caps[1]);
    const greedy = try run_pattern("a+", .{}, "baaa");
    try testing.expectEqual(@as(u32, 4), greedy.caps[1]);
    const lazy = try run_pattern("a+?", .{}, "baaa");
    try testing.expectEqual(@as(u32, 2), lazy.caps[1]);
    const first_arm = try run_pattern("a|ab", .{}, "ab");
    try testing.expectEqual(@as(u32, 1), first_arm.caps[1]); // "a" wins by arm order
    const miss = try run_pattern("zz", .{}, "xxabyy");
    try testing.expect(!miss.ok);
}

test "run: captures record group spans and loop iterations reset them" {
    const two = try run_pattern("(a+)(b*)", .{}, "xaab");
    try testing.expect(two.ok);
    try testing.expectEqual(@as(u32, 1), two.caps[2]);
    try testing.expectEqual(@as(u32, 3), two.caps[3]);
    try testing.expectEqual(@as(u32, 3), two.caps[4]);
    try testing.expectEqual(@as(u32, 4), two.caps[5]);
    // The spec clears a quantified group's captures each iteration: after the
    // final 'b' arm, group 1 must read as unset.
    const cleared = try run_pattern("(?:(a)|b)*", .{}, "ab");
    try testing.expect(cleared.ok);
    try testing.expectEqual(@as(u32, 2), cleared.caps[1]);
    try testing.expectEqual(cap_none, cleared.caps[2]);
    try testing.expectEqual(cap_none, cleared.caps[3]);
    const empty_loop = try run_pattern("(a?)*", .{}, "b");
    try testing.expect(empty_loop.ok);
    try testing.expectEqual(@as(u32, 0), empty_loop.caps[1]);
}

test "run: anchors, boundaries, and flags" {
    try testing.expect((try run_pattern("^ab$", .{}, "ab")).ok);
    try testing.expect(!(try run_pattern("^ab$", .{}, "xab")).ok);
    const multi = try run_pattern("^b", .{ .multiline = true }, "a\nb");
    try testing.expect(multi.ok);
    try testing.expectEqual(@as(u32, 2), multi.caps[0]);
    try testing.expect(!(try run_pattern("^b", .{}, "a\nb")).ok);
    const word = try run_pattern("\\bfoo\\b", .{}, "a foo b");
    try testing.expectEqual(@as(u32, 2), word.caps[0]);
    try testing.expect(!(try run_pattern("\\bfoo\\b", .{}, "afoob")).ok);
    const fold = try run_pattern("aB", .{ .ignore_case = true }, "Ab");
    try testing.expect(fold.ok);
    const sticky_hit = try run_pattern("b", .{ .sticky = true }, "ba");
    try testing.expect(sticky_hit.ok);
    try testing.expect(!(try run_pattern("b", .{ .sticky = true }, "ab")).ok);
}

test "run: dot is a code point, not a byte" {
    const two_wide = try run_pattern("^..$", .{}, "a\xc3\xa9"); // "a" + U+00E9
    try testing.expect(two_wide.ok);
    try testing.expect(!(try run_pattern("^.$", .{}, "a\xc3\xa9")).ok);
    try testing.expect(!(try run_pattern(".", .{}, "\n")).ok);
    try testing.expect((try run_pattern(".", .{ .dot_all = true }, "\n")).ok);
    const negated = try run_pattern("^[^a]$", .{}, "\xc3\xa9");
    try testing.expect(negated.ok); // a negated class spans the whole sequence
}

test "run: the pathological nested quantifier stays linear and returns" {
    // The determinism-wedge gate: a backtracking matcher goes exponential here.
    const input = "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa!";
    const miss = try run_pattern("(a+)+$", .{}, input);
    try testing.expect(!miss.ok);
    const hit = try run_pattern("(a+)+$", .{}, "aaaa");
    try testing.expect(hit.ok);
    try testing.expectEqual(@as(u32, 4), hit.caps[1]);
}

test "run: the input cap is a real runtime check" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const prog = try compile_pattern(arena, "a", .{});
    const caps = try arena.alloc(u32, prog.nsave);
    const big = try testing.allocator.alloc(u8, limits.regexp_input_max + 1);
    defer testing.allocator.free(big);
    @memset(big, 'b');
    try testing.expectError(
        error.InputTooLarge,
        run(testing.allocator, &prog, big, 0, false, caps, null),
    );
    const ok =
        try run(testing.allocator, &prog, big[0..limits.regexp_input_max], 0, false, caps, null);
    try testing.expect(!ok);
}

test "compile: view rejects a corrupted program" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const parsed = try parse(arena, "a|b", .{});
    const bytes = try compile(arena, &parsed);
    try testing.expect(view(bytes) != null);
    try testing.expect(view(bytes[0 .. bytes.len - 1]) == null); // truncated
    const mangled = try arena.dupe(u8, bytes);
    mangled[prog_header_bytes] = 0xff; // an invalid opcode
    try testing.expect(view(mangled) == null);
    try testing.expect(view(bytes[0..8]) == null); // short header
    try testing.expect(view_header(bytes) != null);
    try testing.expect(view_header(bytes[0 .. bytes.len - 1]) == null); // truncated
    try testing.expect(view_header(bytes[0..8]) == null); // short header
}

test "run: a reused scratch slab matches fresh-allocation results" {
    var arena_state = std.heap.ArenaAllocator.init(testing.allocator);
    defer arena_state.deinit();
    const arena = arena_state.allocator();
    const prog = try compile_pattern(arena, "(a+)b", .{});
    const caps = try arena.alloc(u32, prog.nsave);
    const scratch = try testing.allocator.alloc(u32, scratch_words(&prog));
    defer testing.allocator.free(scratch);
    // Two runs over one dirty slab: stale stamps from the first must not leak
    // into the second, and results must equal the allocate-per-run path.
    try testing.expect(try run(testing.allocator, &prog, "xxaab", 0, false, caps, scratch));
    try testing.expectEqual(@as(u32, 2), caps[0]);
    try testing.expect(try run(testing.allocator, &prog, "ab", 0, false, caps, scratch));
    try testing.expectEqual(@as(u32, 0), caps[0]);
    try testing.expectEqual(@as(u32, 2), caps[1]);
    try testing.expect(!try run(testing.allocator, &prog, "zzz", 0, false, caps, scratch));
    const short = try testing.allocator.alloc(u32, scratch_words(&prog) - 1);
    defer testing.allocator.free(short);
    try testing.expectError(
        error.OutOfMemory,
        run(testing.allocator, &prog, "ab", 0, false, caps, short),
    );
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
