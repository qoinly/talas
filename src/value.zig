//! The runtime value model shared by the compiler, VM, and host bindings. The
//! reference kinds (String, Array, Object, Closure) each embed a GCHeader as their
//! first field so the heap can thread and refcount them. A string is a GC-managed
//! leaf (no GC children) so one stored in a global or array survives the per-run
//! scratch-arena reset, freed by refcount like the other reference kinds.

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");
const gc = @import("gc.zig");

/// A host function callable from script. `ctx` is an opaque pointer the VM
/// passes through (the host casts it back to its own type), so this file stays
/// free of any VM or host import cycle.
pub const NativeFn = *const fn (ctx: *anyopaque, args: []const Value) Value;

/// Each object over-aligns its `header` to the widest value alignment so Zig's
/// field-reordering layout keeps it at offset 0 (which @fieldParentPtr and the
/// intrusive list require). On a 32-bit target a bare GCHeader (4-byte pointers)
/// would otherwise sort after an 8-byte Value field; on 64-bit this is a no-op.
const header_align = @alignOf(Value);

pub const Value = union(enum) {
    undef,
    nul,
    boolean: bool,
    number: f64,
    native: NativeFn,
    // The GC reference kinds are kept last and contiguous so header()/is_gc reduce
    // to a tag range check; the comptime block below locks that layout. A string is
    // GC-managed (heap-allocated + refcounted) so one stored in a global or array
    // survives the per-run scratch-arena reset, freed by refcount.
    string: *String,
    array: *Array,
    object: *Object,
    closure: *Closure,
    weak_ref: *WeakRef,
    promise: *Promise,
    coroutine: *Coroutine,
    combinator: *CombinatorState,
    finalization_registry: *FinalizationRegistry,

    pub fn type_name(self: Value) []const u8 {
        return switch (self) {
            .undef => "undefined",
            .nul => "null",
            .boolean => "boolean",
            .number => "number",
            .string => "string",
            .array, .object, .weak_ref, .promise => "object",
            .coroutine, .combinator, .finalization_registry => "object",
            .native, .closure => "function",
        };
    }

    pub fn is_truthy(self: Value) bool {
        return switch (self) {
            .undef, .nul => false,
            .boolean => |b| b,
            .number => |n| n != 0 and !std.math.isNan(n),
            .string => |s| s.bytes.len != 0,
            .array, .object, .native, .closure => true,
            .weak_ref, .promise, .coroutine, .combinator, .finalization_registry => true,
        };
    }

    /// The reference kinds the GC manages. A string is now heap-allocated +
    /// refcounted; only `native` (a bare function pointer) and the scalars are
    /// immediates here.
    pub fn is_gc(self: Value) bool {
        return switch (self) {
            .string, .object, .array, .closure, .weak_ref, .promise => true,
            .coroutine, .combinator, .finalization_registry => true,
            .undef, .nul, .boolean, .number, .native => false,
        };
    }

    /// The shared header behind a GC value, or null for an immediate. The header
    /// is field 0 of each reference kind, so this aliases the object itself.
    pub fn header(self: Value) ?*gc.GCHeader {
        return switch (self) {
            .string => |s| &s.header,
            .object => |o| &o.header,
            .array => |a| &a.header,
            .closure => |c| &c.header,
            .weak_ref => |w| &w.header,
            .promise => |p| &p.header,
            .coroutine => |c| &c.header,
            .combinator => |c| &c.header,
            .finalization_registry => |f| &f.header,
            else => null,
        };
    }
};

comptime {
    // header()/is_gc compile to a tag range check only while the GC reference
    // kinds stay the last contiguous tags of the union.
    const Tag = std.meta.Tag(Value);
    assert(@intFromEnum(Tag.string) + 1 == @intFromEnum(Tag.array));
    assert(@intFromEnum(Tag.array) + 1 == @intFromEnum(Tag.object));
    assert(@intFromEnum(Tag.object) + 1 == @intFromEnum(Tag.closure));
    assert(@intFromEnum(Tag.closure) + 1 == @intFromEnum(Tag.weak_ref));
    assert(@intFromEnum(Tag.weak_ref) + 1 == @intFromEnum(Tag.promise));
    assert(@intFromEnum(Tag.promise) + 1 == @intFromEnum(Tag.coroutine));
    assert(@intFromEnum(Tag.coroutine) + 1 == @intFromEnum(Tag.combinator));
    assert(@intFromEnum(Tag.combinator) + 1 == @intFromEnum(Tag.finalization_registry));
    assert(@intFromEnum(Tag.finalization_registry) + 1 == std.meta.fields(Value).len);
}

/// A heap-allocated, refcounted string. `bytes` is owned (gpa-allocated) and
/// freed with the cell. A string holds no GC child, so the collector treats it
/// as a leaf.
pub const String = struct {
    header: gc.GCHeader align(header_align),
    bytes: []const u8 = &.{},
};

pub const Object = struct {
    header: gc.GCHeader align(header_align),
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

pub const Array = struct {
    header: gc.GCHeader align(header_align),
    items: []Value = &.{},
};

pub const Closure = struct {
    header: gc.GCHeader align(header_align),
    proto: *const bc.FnProto,
    captures: []Value = &.{},
};

pub const PromiseState = enum { pending, fulfilled, rejected };

/// One reaction parked on a promise. A then() reaction runs its handlers and
/// settles `result` with their outcome. An await reaction (coro != null) instead
/// resumes a suspended async coroutine when the promise settles, with no chained
/// result. Each owned reference is held until the reaction becomes a job.
pub const Reaction = struct {
    on_fulfilled: Value,
    on_rejected: Value,
    result: ?*Promise,
    coro: ?*Coroutine = null,
    // A combinator reaction updates a shared combinator state at this input index
    // when the promise settles (Promise.all/race/allSettled/any).
    combinator: ?*CombinatorState = null,
    combinator_index: u32 = 0,
};

/// A Promise: state + the fulfillment value or rejection reason + the reactions
/// awaiting settlement (cleared once settled - they become microtask jobs). All
/// of result and the reactions' values are owned (GC) references, so the cycle
/// collector walks them; Promise graphs commonly form cycles.
pub const Promise = struct {
    header: gc.GCHeader align(header_align),
    state: PromiseState = .pending,
    result: Value = .undef,
    reactions: std.ArrayListUnmanaged(Reaction) = .empty,
    // Set once any reaction is registered. A promise that rejects while still
    // unhandled is reported to the host's unhandled-rejection hook.
    handled: bool = false,
};

pub const CoroStatus = enum { suspended_start, suspended, running, completed };

/// A suspended generator's saved frame: the closure it runs, the saved ip, and -
/// while suspended - the owned locals window and value-stack segment copied off
/// the shared VM stacks. While running these slices are emptied (the live state
/// is back on the VM). The collector walks the closure and both saved slices.
pub const Coroutine = struct {
    header: gc.GCHeader align(header_align),
    closure: *Closure,
    status: CoroStatus = .suspended_start,
    ip: u32 = 0,
    saved_locals: []Value = &.{},
    saved_stack: []Value = &.{},
    // For an async function: the promise its call returned, resolved when the
    // coroutine completes and rejected if an awaited promise rejects. Null for a
    // plain generator. The coroutine owns this reference.
    result_promise: ?*Promise = null,
};

pub const CombinatorKind = enum { all, race, all_settled, any };

/// Shared state for a Promise combinator (all/race/allSettled/any): the result
/// promise it settles, a slots buffer collecting per-input values/reasons, the
/// count still pending, and whether it has already settled (race/any/first-
/// reject settle once). The collector walks result and the slots.
pub const CombinatorState = struct {
    header: gc.GCHeader align(header_align),
    kind: CombinatorKind,
    result: *Promise,
    slots: []Value = &.{},
    remaining: u32 = 0,
    settled: bool = false,
};

/// One registration in a FinalizationRegistry: a WEAK reference to a target (a
/// bare header, non-owning, like WeakRef.target) plus an owned held value handed
/// to the cleanup callback. `target` is nulled once the target dies - on fire or
/// when a collection reclaims it - so a reused address can never re-match it.
pub const FinCell = struct {
    target: ?*gc.GCHeader,
    held: Value,
};

/// A FinalizationRegistry: a cleanup callback plus the cells it watches. When a
/// cell's target is freed, the cell fires (its held value is queued for the
/// callback) - the heap threads every registry on its fin_list, mirroring how the
/// weak_list watches WeakRef targets. The collector walks cleanup and each held
/// value (owned); targets are weak and not walked.
pub const FinalizationRegistry = struct {
    header: gc.GCHeader align(header_align),
    cleanup: Value,
    cells: std.ArrayListUnmanaged(FinCell) = .empty,
    next_fin: ?*FinalizationRegistry = null,
    prev_fin: ?*FinalizationRegistry = null,
};

/// A weak reference: it points at a target GC object WITHOUT owning a ref, and is
/// nulled when that target is freed. next_weak/prev_weak thread the heap's weak
/// list so a target's free can reach every WeakRef pointing at it. The cycle
/// collector treats the target edge as non-owning (it neither decrefs nor marks
/// through it).
pub const WeakRef = struct {
    header: gc.GCHeader align(header_align),
    target: ?*gc.GCHeader = null,
    next_weak: ?*WeakRef = null,
    prev_weak: ?*WeakRef = null,

    /// The live target, or undefined once it has been collected.
    pub fn deref(self: *const WeakRef) Value {
        const target = self.target orelse return .undef;
        return switch (target.kind()) {
            .string => .{ .string = gc.parent_of(String, target) },
            .object => .{ .object = gc.parent_of(Object, target) },
            .array => .{ .array = gc.parent_of(Array, target) },
            .closure => .{ .closure = gc.parent_of(Closure, target) },
            .weak_ref => .{ .weak_ref = gc.parent_of(WeakRef, target) },
            .promise => .{ .promise = gc.parent_of(Promise, target) },
            .coroutine => .{ .coroutine = gc.parent_of(Coroutine, target) },
            .combinator => .{ .combinator = gc.parent_of(CombinatorState, target) },
            .finalization_registry => .{
                .finalization_registry = gc.parent_of(FinalizationRegistry, target),
            },
        };
    }
};

// create() only initializes the header, so each constructor sets the payload.
// A fresh object enters at ref_count 1, owned by the caller.

pub fn new_object(heap: *gc.Heap) gc.Error!*Object {
    const obj = try heap.create(Object, .object);
    obj.props = .{};
    assert(obj.header.ref_count == 1);
    return obj;
}

pub fn new_array(heap: *gc.Heap, items: []Value) gc.Error!*Array {
    const arr = try heap.create(Array, .array);
    arr.items = items;
    assert(arr.header.ref_count == 1);
    return arr;
}

/// A fresh heap String owning a copy of `bytes` (refcount 1). The source may be
/// freed afterwards; the String keeps its own gpa-owned copy.
pub fn new_string(heap: *gc.Heap, bytes: []const u8) gc.Error!*String {
    const owned = try heap.gpa.dupe(u8, bytes);
    errdefer heap.gpa.free(owned);
    const s = try heap.create(String, .string);
    s.bytes = owned;
    // create charged the cell; charge the owned byte payload too so the GC-heap
    // high-water reflects the real string memory (freed symmetrically in free_cell).
    heap.account_alloc(owned.len);
    assert(s.header.ref_count == 1);
    return s;
}

pub fn new_closure(heap: *gc.Heap, proto: *const bc.FnProto, captures: []Value) gc.Error!*Closure {
    const clo = try heap.create(Closure, .closure);
    clo.proto = proto;
    clo.captures = captures;
    assert(clo.header.ref_count == 1);
    return clo;
}

pub fn new_weak_ref(heap: *gc.Heap, target: Value) gc.Error!*WeakRef {
    assert(target.is_gc());
    const wr = try heap.create(WeakRef, .weak_ref);
    wr.target = target.header();
    heap.register_weak(wr);
    assert(wr.header.ref_count == 1);
    return wr;
}

pub fn new_promise(heap: *gc.Heap) gc.Error!*Promise {
    const p = try heap.create(Promise, .promise);
    p.state = .pending;
    p.result = .undef;
    p.reactions = .empty;
    p.handled = false;
    assert(p.header.ref_count == 1);
    return p;
}

/// A fresh coroutine that owns `closure` and `saved_locals` (the param window).
/// It enters suspended at the start; the first resume runs the body from ip 0.
pub fn new_coroutine(heap: *gc.Heap, closure: *Closure, saved_locals: []Value) gc.Error!*Coroutine {
    const coro = try heap.create(Coroutine, .coroutine);
    coro.closure = closure;
    coro.status = .suspended_start;
    coro.ip = 0;
    coro.saved_locals = saved_locals;
    coro.saved_stack = &.{};
    coro.result_promise = null;
    assert(coro.header.ref_count == 1);
    return coro;
}

/// A fresh combinator state owning `result` and the `slots` buffer (sized to the
/// input count). remaining starts at the slot count; the caller registers a
/// reaction per input.
pub fn new_combinator(
    heap: *gc.Heap,
    kind: CombinatorKind,
    result: *Promise,
    slots: []Value,
) gc.Error!*CombinatorState {
    const c = try heap.create(CombinatorState, .combinator);
    c.kind = kind;
    c.result = result;
    c.slots = slots;
    c.remaining = @intCast(slots.len);
    c.settled = false;
    assert(c.header.ref_count == 1);
    return c;
}

/// A fresh FinalizationRegistry owning `cleanup` (the callback). It enters the
/// heap's fin_list so a freed target can find and fire its cells.
pub fn new_finalization_registry(heap: *gc.Heap, cleanup: Value) gc.Error!*FinalizationRegistry {
    const reg = try heap.create(FinalizationRegistry, .finalization_registry);
    reg.cleanup = cleanup;
    reg.cells = .empty;
    reg.next_fin = null;
    reg.prev_fin = null;
    heap.register_fin(reg);
    assert(reg.header.ref_count == 1);
    return reg;
}

/// Coerce to a string with JS-ish rules. Allocates in `arena` only for numbers
/// and arrays; the other cases return borrowed or static text.
pub fn to_string(arena: std.mem.Allocator, v: Value) std.mem.Allocator.Error![]const u8 {
    return switch (v) {
        .string => |s| s.bytes,
        .array => |a| try array_to_string(arena, a.items),
        .number => |n| try number_to_string(arena, n),
        .boolean => |b| if (b) "true" else "false",
        .nul => "null",
        .undef => "undefined",
        .object, .weak_ref => "[object Object]",
        .promise => "[object Promise]",
        .coroutine => "[object Generator]",
        .combinator => "[object Object]",
        .finalization_registry => "[object FinalizationRegistry]",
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
    // JS spells the non-finite values Infinity / -Infinity / NaN, not Zig's
    // inf / nan; match it so arithmetic results (x/0, 0/0) print as a script expects.
    if (std.math.isNan(n)) return "NaN";
    if (std.math.isInf(n)) return if (n < 0) "-Infinity" else "Infinity";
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
        .string => std.mem.eql(u8, a.string.bytes, b.string.bytes),
        .array => a.array == b.array,
        .object => a.object == b.object,
        .native => a.native == b.native,
        .closure => a.closure == b.closure,
        .weak_ref => a.weak_ref == b.weak_ref,
        .promise => a.promise == b.promise,
        .coroutine => a.coroutine == b.coroutine,
        .combinator => a.combinator == b.combinator,
        .finalization_registry => a.finalization_registry == b.finalization_registry,
    };
}

/// Ordering for `<` `>` `<=` `>=`. Defined only for number/number and
/// string/string; anything else returns null (callers treat null as false).
pub fn compare(a: Value, b: Value) ?std.math.Order {
    if (a == .number and b == .number) return std.math.order(a.number, b.number);
    if (a == .string and b == .string) return std.mem.order(u8, a.string.bytes, b.string.bytes);
    return null;
}

/// JS ToNumber, used by the numeric operators (`-` `*` `/` `%` and unary minus,
/// which coerce rather than concatenate like `+`). A number is itself; a boolean
/// is 1/0; null is 0; a string parses (blank is 0, non-numeric is NaN - an
/// approximation of the JS grammar, see string_to_number); undefined and every
/// reference kind are NaN (an array's exotic 0/element coercion is out of subset).
pub fn to_number(v: Value) f64 {
    return switch (v) {
        .number => |n| n,
        .boolean => |b| if (b) 1 else 0,
        .nul => 0,
        .string => |s| string_to_number(s.bytes),
        .undef, .native, .array, .object, .closure => std.math.nan(f64),
        .weak_ref, .promise, .coroutine, .combinator, .finalization_registry => std.math.nan(f64),
    };
}

fn string_to_number(bytes: []const u8) f64 {
    const trimmed = std.mem.trim(u8, bytes, " \t\r\n");
    if (trimmed.len == 0) return 0;
    // Zig's parseFloat accepts forms JS ToNumber rejects: `_` digit separators
    // ("1_000" is NaN in JS) and the lowercase inf/infinity/nan words (only the
    // capitalized "Infinity" is a numeric string in JS). Reject those so a
    // plausible-looking string NaNs the way JS does. The full StringNumericLiteral
    // grammar (hex p-exponents, 0b/0o, the exotic whitespace set) stays best-effort.
    if (std.mem.indexOfScalar(u8, trimmed, '_') != null) return std.math.nan(f64);
    const n = std.fmt.parseFloat(f64, trimmed) catch return std.math.nan(f64);
    if (!std.math.isFinite(n) and !is_infinity_word(trimmed)) return std.math.nan(f64);
    return n;
}

fn is_infinity_word(s: []const u8) bool {
    const body = if (s.len > 0 and (s[0] == '+' or s[0] == '-')) s[1..] else s;
    return std.mem.eql(u8, body, "Infinity");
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
    var empty_str = String{ .header = undefined, .bytes = "" };
    var text_str = String{ .header = undefined, .bytes = "x" };
    const empty: Value = .{ .string = &empty_str };
    const text: Value = .{ .string = &text_str };
    try std.testing.expect(!undef.is_truthy());
    try std.testing.expect(!zero.is_truthy());
    try std.testing.expect(one.is_truthy());
    try std.testing.expect(!empty.is_truthy());
    try std.testing.expect(text.is_truthy());
}

test "is_gc separates heap references from immediates" {
    try std.testing.expect((Value{ .object = undefined }).is_gc());
    try std.testing.expect((Value{ .array = undefined }).is_gc());
    try std.testing.expect((Value{ .closure = undefined }).is_gc());
    try std.testing.expect((Value{ .string = undefined }).is_gc());
    try std.testing.expect(!(Value{ .number = 1 }).is_gc());
    try std.testing.expect(!(@as(Value, .undef)).is_gc());
}

test "array to_string joins with commas and is truthy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var a_str = String{ .header = undefined, .bytes = "a" };
    var items = [_]Value{ .{ .number = 1 }, .{ .string = &a_str }, .{ .number = 2 } };
    var array = Array{ .header = undefined, .items = &items };
    const s = try to_string(arena.allocator(), .{ .array = &array });
    try std.testing.expectEqualStrings("1,a,2", s);
    try std.testing.expect((Value{ .array = &array }).is_truthy());
}
