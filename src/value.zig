//! The runtime value model shared by the compiler, VM, and host bindings.

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");

/// A host function callable from script. `ctx` is an opaque pointer the VM
/// passes through (the host casts it back to its own type), so this file stays
/// free of any VM or host import cycle.
pub const NativeFn = *const fn (ctx: *anyopaque, args: []const Value) Value;

pub const Value = union(enum) {
    undef,
    nul,
    boolean: bool,
    number: f64,
    string: []const u8,
    array: []const Value,
    object: *Object,
    native: NativeFn,
    closure: *bc.Closure,

    pub fn type_name(self: Value) []const u8 {
        return switch (self) {
            .undef => "undefined",
            .nul => "null",
            .boolean => "boolean",
            .number => "number",
            .string => "string",
            .array => "object",
            .object => "object",
            .native, .closure => "function",
        };
    }

    pub fn is_truthy(self: Value) bool {
        return switch (self) {
            .undef, .nul => false,
            .boolean => |b| b,
            .number => |n| n != 0 and !std.math.isNan(n),
            .string => |s| s.len != 0,
            .array, .object, .native, .closure => true,
        };
    }

    /// The reference kinds the GC manages, as opposed to immediates that are
    /// copied by value and never refcounted. `native` is a bare function
    /// pointer, not a heap object, so it is an immediate.
    pub fn is_gc(self: Value) bool {
        return switch (self) {
            .object, .array, .string, .closure => true,
            .undef, .nul, .boolean, .number, .native => false,
        };
    }
};

pub const Object = struct {
    props: std.StringHashMapUnmanaged(Value) = .{},

    pub fn get(self: *const Object, name: []const u8) Value {
        assert(name.len > 0);
        return self.props.get(name) orelse .undef;
    }

    pub fn set(self: *Object, gpa: std.mem.Allocator, name: []const u8, v: Value) !void {
        assert(name.len > 0);
        try self.props.put(gpa, name, v);
    }
};

/// Coerce to a string with JS-ish rules. Allocates in `arena` only for numbers
/// and arrays; the other cases return borrowed or static text.
pub fn to_string(arena: std.mem.Allocator, v: Value) std.mem.Allocator.Error![]const u8 {
    return switch (v) {
        .string => |s| s,
        .array => |items| try array_to_string(arena, items),
        .number => |n| try number_to_string(arena, n),
        .boolean => |b| if (b) "true" else "false",
        .nul => "null",
        .undef => "undefined",
        .object => "[object Object]",
        .native, .closure => "function",
    };
}

fn array_to_string(
    arena: std.mem.Allocator,
    items: []const Value,
) std.mem.Allocator.Error![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    for (items, 0..) |elem, i| {
        if (i > 0) try buf.append(arena, ',');
        try buf.appendSlice(arena, try to_string(arena, elem));
    }
    assert(buf.items.len + 1 >= items.len);
    return buf.items;
}

// JS prints integral, in-range floats without a trailing ".0".
fn number_to_string(arena: std.mem.Allocator, n: f64) std.mem.Allocator.Error![]const u8 {
    const integral = std.math.isFinite(n) and @floor(n) == n and @abs(n) < 1e15;
    if (integral) return std.fmt.allocPrint(arena, "{d}", .{@as(i64, @intFromFloat(n))});
    return std.fmt.allocPrint(arena, "{d}", .{n});
}

/// JS `===`: same tag, value-equal for primitives, reference-equal for objects.
pub fn strict_equal(a: Value, b: Value) bool {
    if (std.meta.activeTag(a) != std.meta.activeTag(b)) return false;
    assert(std.meta.activeTag(a) == std.meta.activeTag(b));
    return switch (a) {
        .undef, .nul => true,
        .boolean => a.boolean == b.boolean,
        .number => a.number == b.number,
        .string => std.mem.eql(u8, a.string, b.string),
        .array => a.array.ptr == b.array.ptr,
        .object => a.object == b.object,
        .native => a.native == b.native,
        .closure => a.closure == b.closure,
    };
}

/// Ordering for `<` `>` `<=` `>=`. Defined only for number/number and
/// string/string; anything else returns null (callers treat null as false).
pub fn compare(a: Value, b: Value) ?std.math.Order {
    if (a == .number and b == .number) return std.math.order(a.number, b.number);
    if (a == .string and b == .string) return std.mem.order(u8, a.string, b.string);
    return null;
}

test "to_string formats integral and fractional numbers" {
    const ta = std.testing.allocator;
    const whole = try to_string(ta, .{ .number = 3 });
    defer ta.free(whole);
    try std.testing.expectEqualStrings("3", whole);
    const frac = try to_string(ta, .{ .number = 3.5 });
    defer ta.free(frac);
    try std.testing.expectEqualStrings("3.5", frac);
}

test "is_truthy follows JS truthiness" {
    const undef: Value = .undef;
    const zero: Value = .{ .number = 0 };
    const one: Value = .{ .number = 1 };
    const empty: Value = .{ .string = "" };
    const text: Value = .{ .string = "x" };
    try std.testing.expect(!undef.is_truthy());
    try std.testing.expect(!zero.is_truthy());
    try std.testing.expect(one.is_truthy());
    try std.testing.expect(!empty.is_truthy());
    try std.testing.expect(text.is_truthy());
}

test "is_gc separates heap references from immediates" {
    try std.testing.expect((Value{ .object = undefined }).is_gc());
    try std.testing.expect((Value{ .array = &.{} }).is_gc());
    try std.testing.expect((Value{ .string = "x" }).is_gc());
    try std.testing.expect(!(Value{ .number = 1 }).is_gc());
    try std.testing.expect(!(@as(Value, .undef)).is_gc());
    try std.testing.expect(!(Value{ .boolean = true }).is_gc());
}

test "array to_string joins with commas and is truthy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const items = [_]Value{ .{ .number = 1 }, .{ .string = "a" }, .{ .number = 2 } };
    const s = try to_string(arena.allocator(), .{ .array = &items });
    try std.testing.expectEqualStrings("1,a,2", s);
    const arr: Value = .{ .array = &items };
    try std.testing.expect(arr.is_truthy());
}
