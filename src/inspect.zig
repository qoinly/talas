//! A bounded, non-coercive value renderer for the REPL completion echo. Unlike
//! value.to_string (which coerces to bare text), this quotes strings, brackets
//! arrays, and labels functions, walking nested arrays through an EXPLICIT work
//! stack - never native recursion. Every axis is capped (nesting depth, elements
//! per array, output bytes), so a deep, wide, or huge value can never overrun the
//! caller's fixed buffer or the work stack. Output is ASCII only.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const limits = @import("limits.zig");

const Value = value.Value;

// One open array on the current render path. The stack of these IS the path, so a
// repeat pointer among them is a cycle (arrays cannot form one in the script
// subset, but a host could build one through the GC API).
const Frame = struct {
    arr: *const value.Array,
    index: u32 = 0,
    depth: u32,
};

// Appends bytes into buf[len..], advancing len, never past buf.len. A full buffer
// silently drops the tail: the caller's cap is the hard ceiling on output.
fn put(buf: []u8, len: *usize, bytes: []const u8) void {
    assert(len.* <= buf.len);
    const room = buf.len - len.*;
    const n = @min(room, bytes.len);
    @memcpy(buf[len.*..][0..n], bytes[0..n]);
    len.* += n;
}

fn put_number(buf: []u8, len: *usize, n: f64) void {
    // JS spells the non-finite values Infinity / -Infinity / NaN (matching
    // number_to_string so the echo agrees with console.log).
    if (std.math.isNan(n)) return put(buf, len, "NaN");
    if (std.math.isInf(n)) return put(buf, len, if (n < 0) "-Infinity" else "Infinity");
    // Sized to the worst-case f64 decimal width (a tiny subnormal is ~326 bytes),
    // so every finite value's full form fits and the catch below is a true no-op;
    // render's own put still caps total output at buf.len.
    var tmp: [std.fmt.float.bufferSize(.decimal, f64)]u8 = undefined;
    // Whole numbers in i64 range render without a decimal point, matching the
    // engine's own number_to_string so the echo agrees with console.log.
    const integral = std.math.isFinite(n) and @floor(n) == n and @abs(n) < 1e15;
    const text = if (integral)
        std.fmt.bufPrint(&tmp, "{d}", .{@as(i64, @intFromFloat(n))}) catch return
    else
        std.fmt.bufPrint(&tmp, "{d}", .{n}) catch return;
    put(buf, len, text);
}

// Writes a single-quoted, ASCII-safe rendering of a string: the quote, backslash,
// and control bytes escape; any non-printable or non-ASCII byte becomes \xNN.
fn put_quoted(buf: []u8, len: *usize, bytes: []const u8) void {
    assert(len.* <= buf.len);
    const hex = "0123456789abcdef";
    put(buf, len, "'");
    for (bytes) |c| {
        if (len.* >= buf.len) break;
        switch (c) {
            '\'' => put(buf, len, "\\'"),
            '\\' => put(buf, len, "\\\\"),
            '\n' => put(buf, len, "\\n"),
            '\t' => put(buf, len, "\\t"),
            '\r' => put(buf, len, "\\r"),
            0x20...0x26, 0x28...0x5b, 0x5d...0x7e => {
                buf[len.*] = c;
                len.* += 1;
            },
            else => put(buf, len, &.{ '\\', 'x', hex[c >> 4], hex[c & 0x0f] }),
        }
    }
    put(buf, len, "'");
}

// Renders a scalar inline, or for a non-empty array either opens it (writes the
// open bracket and pushes a frame) or, at the depth cap / on a cycle, writes a
// placeholder. Mutates len and the stack.
fn open(buf: []u8, len: *usize, v: Value, depth: u32, stack: []Frame, sp: *usize) void {
    switch (v.kind()) {
        .undef => put(buf, len, "undefined"),
        .nul => put(buf, len, "null"),
        .boolean => put(buf, len, if (v.as_bool()) "true" else "false"),
        .number => put_number(buf, len, v.as_number()),
        .string => put_quoted(buf, len, v.as(value.String).bytes),
        .native, .closure => put(buf, len, "[Function]"),
        .array => {
            const a = v.as(value.Array);
            if (a.items.len == 0) return put(buf, len, "[]");
            if (depth >= limits.inspect_depth_max) return put(buf, len, "[Array]");
            var i: usize = 0;
            while (i < sp.*) : (i += 1) {
                if (stack[i].arr == a) return put(buf, len, "[Circular]");
            }
            put(buf, len, "[ ");
            assert(sp.* < limits.inspect_depth_max);
            stack[sp.*] = .{ .arr = a, .depth = depth };
            sp.* += 1;
        },
        // The console namespace is an object, and a JSON-parsed object can be a
        // completion value too; the other reference kinds (promise/coroutine and
        // the async machinery) are not reachable as one in the current subset. A
        // stable label beats a coercion that would leak engine internals.
        else => put(buf, len, "[object]"),
    }
}

/// Renders `v` into `buf` (ASCII), returning the byte count written. Never
/// allocates, never recurses, never writes past buf.len.
pub fn render(buf: []u8, v: Value) usize {
    assert(buf.len > 0);
    var len: usize = 0;
    var stack: [limits.inspect_depth_max]Frame = undefined;
    var sp: usize = 0;
    var visited: u32 = 0;
    open(buf, &len, v, 0, &stack, &sp);
    while (sp > 0) {
        // A shared (non-cyclic) array DAG can re-reference a sub-array as a sibling
        // the ancestor guard does not catch, so the depth and item caps alone bound
        // work only exponentially. Stop once the buffer is full: nothing more can be
        // shown, and since every iteration writes at least one byte until then, this
        // bounds total work to the buffer size (inspect_nodes_max is the backstop).
        if (len >= buf.len) break;
        visited += 1;
        assert(visited <= limits.inspect_nodes_max);
        assert(sp <= limits.inspect_depth_max);
        const frame = &stack[sp - 1];
        if (frame.index >= frame.arr.items.len or frame.index >= limits.inspect_items_max) {
            if (frame.index < frame.arr.items.len) put(buf, &len, ", ...");
            put(buf, &len, " ]");
            sp -= 1;
            continue;
        }
        if (frame.index > 0) put(buf, &len, ", ");
        const elem = frame.arr.items[frame.index];
        frame.index += 1;
        open(buf, &len, elem, frame.depth + 1, &stack, &sp);
    }
    assert(len <= buf.len);
    return len;
}

fn expect_render(expected: []const u8, v: Value) !void {
    var buf: [limits.inspect_bytes_max]u8 = undefined;
    const n = render(&buf, v);
    try std.testing.expectEqualStrings(expected, buf[0..n]);
}

test "inspect renders scalars distinctly from coercion" {
    try expect_render("42", Value.num(42));
    try expect_render("-3.5", Value.num(-3.5));
    try expect_render("true", Value.from_bool(true));
    try expect_render("false", Value.from_bool(false));
    try expect_render("null", Value.nul);
    try expect_render("undefined", Value.undef);
    var s = value.String{ .header = value.test_header(.string), .bytes = "hi" };
    try expect_render("'hi'", Value.ref(&s));
}

test "inspect renders a large-magnitude number in full, not blank" {
    // 1e32 exceeds the i64-integral cutoff; its decimal form is ~33 chars, which
    // overran the old fixed scratch buffer and rendered blank. It must render full.
    var buf: [limits.inspect_bytes_max]u8 = undefined;
    const n = render(&buf, Value.num(1e32));
    try std.testing.expect(n >= 33);
    try std.testing.expectEqual(@as(u8, '1'), buf[0]);
}

test "inspect quotes and escapes strings for ascii safety" {
    var s = value.String{ .header = value.test_header(.string), .bytes = "a'b\\c\n\x01" };
    try expect_render("'a\\'b\\\\c\\n\\x01'", Value.ref(&s));
}

test "inspect brackets arrays and quotes their string elements" {
    var s = value.String{ .header = value.test_header(.string), .bytes = "a" };
    var items = [_]Value{ Value.num(1), Value.ref(&s), Value.num(2) };
    var arr = value.Array{ .header = value.test_header(.array), .items = &items };
    try expect_render("[ 1, 'a', 2 ]", Value.ref(&arr));
    var empty = value.Array{ .header = value.test_header(.array), .items = &.{} };
    try expect_render("[]", Value.ref(&empty));
}

test "inspect nests arrays through the work stack" {
    var inner_items = [_]Value{ Value.num(1), Value.num(2) };
    var inner = value.Array{ .header = value.test_header(.array), .items = &inner_items };
    var outer_items = [_]Value{ Value.ref(&inner), Value.from_bool(true) };
    var outer = value.Array{ .header = value.test_header(.array), .items = &outer_items };
    try expect_render("[ [ 1, 2 ], true ]", Value.ref(&outer));
}

test "inspect caps array elements with an ellipsis" {
    var items: [limits.inspect_items_max + 5]Value = undefined;
    for (&items, 0..) |*it, i| it.* = Value.num(@floatFromInt(i));
    var arr = value.Array{ .header = value.test_header(.array), .items = &items };
    var buf: [limits.inspect_bytes_max]u8 = undefined;
    const n = render(&buf, Value.ref(&arr));
    try std.testing.expect(std.mem.endsWith(u8, buf[0..n], ", ... ]"));
}

test "inspect bounds a shared array DAG instead of expanding it exponentially" {
    const w = limits.inspect_items_max;
    // inspect_depth_max layers, each w-wide and referencing the layer below - a
    // shared DAG, not a cycle. A naive walk would visit w^depth (~1e16) nodes; the
    // render must terminate within the byte cap (the node-cap assert is the backstop
    // that turns any regression into a fast panic, never a hang).
    var bottom_items = [_]Value{Value.num(0)};
    var bottom = value.Array{ .header = value.test_header(.array), .items = &bottom_items };
    var layers: [limits.inspect_depth_max]value.Array = undefined;
    var slots: [limits.inspect_depth_max][w]Value = undefined;
    var below: *value.Array = &bottom;
    for (0..limits.inspect_depth_max) |i| {
        for (&slots[i]) |*s| s.* = Value.ref(below);
        layers[i] = .{ .header = value.test_header(.array), .items = &slots[i] };
        below = &layers[i];
    }
    var buf: [limits.inspect_bytes_max]u8 = undefined;
    const n = render(&buf, Value.ref(below));
    try std.testing.expect(n <= buf.len);
}

test "inspect a function is labelled, not called" {
    const Dummy = struct {
        fn f(_: *anyopaque, _: Value, _: []const Value) Value {
            return Value.undef;
        }
    };
    try expect_render("[Function]", Value.from_native(&Dummy.f));
}
