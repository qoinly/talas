//! The GC heap primitive: the GCHeader every managed object embeds, one intrusive
//! list threading all live objects, and a Heap that links new objects on, tracks
//! the live count and bytes allocated, and bounds the object count. Reference
//! counting (dup/drop) and the cycle collector are built on this primitive.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");
const value = @import("value.zig");

const Value = value.Value;

/// Per-object state the cycle collector cycles through during trial deletion.
pub const Color = enum(u2) { white, gray, black, purple };

/// Up to 64 managed object kinds; the kind tells free_object which type to cast
/// a bare *GCHeader back to.
pub const ObjKind = enum(u6) { object, array, string, closure };

pub const Flags = packed struct(u8) {
    color: Color,
    kind: ObjKind,
};

pub const GCHeader = struct {
    ref_count: u32,
    flags: Flags,
    next: ?*GCHeader = null,
    prev: ?*GCHeader = null,

    pub fn color(self: *const GCHeader) Color {
        return self.flags.color;
    }

    pub fn kind(self: *const GCHeader) ObjKind {
        return self.flags.kind;
    }

    pub fn set_color(self: *GCHeader, c: Color) void {
        self.flags.color = c;
    }
};

comptime {
    assert(@bitSizeOf(Flags) == 8);
    assert(@sizeOf(GCHeader) <= 24);
}

pub const Error = error{
    TooManyObjects,
    OutOfMemory,
};

pub const Heap = struct {
    gpa: std.mem.Allocator,
    list: ?*GCHeader = null,
    live_count: u32 = 0,
    bytes_allocated: u64 = 0,

    pub fn init(gpa: std.mem.Allocator) Heap {
        return .{ .gpa = gpa };
    }

    /// A non-empty list at teardown is a leaked object - a missing drop.
    pub fn deinit(self: *Heap) void {
        assert(self.list == null);
        assert(self.live_count == 0);
        assert(self.bytes_allocated == 0);
    }

    /// A new object enters at ref_count 1 (the creating reference) and at the
    /// list head. T's first field must be `header`, so a bare *GCHeader from the
    /// list recovers it. bytes_allocated counts the cell only, not its payload.
    pub fn create(self: *Heap, comptime T: type, obj_kind: ObjKind) Error!*T {
        comptime assert_headered(T);
        if (self.live_count >= limits.gc_object_max) return error.TooManyObjects;
        const obj = try self.gpa.create(T);
        obj.header = .{
            .ref_count = 1,
            .flags = .{ .color = .white, .kind = obj_kind },
            .next = self.list,
            .prev = null,
        };
        if (self.list) |head| head.prev = &obj.header;
        self.list = &obj.header;
        self.live_count += 1;
        self.bytes_allocated += @sizeOf(T);
        assert(obj.header.ref_count == 1);
        assert(self.list == &obj.header);
        assert(self.live_count <= limits.gc_object_max);
        return obj;
    }

    // Typed cell free for the header-list mechanism tests; the production free
    // path is drop -> free_subgraph -> free_cell, kind-dispatched off the header.
    fn destroy(self: *Heap, comptime T: type, obj: *T) void {
        comptime assert_headered(T);
        assert(self.live_count > 0);
        assert(self.bytes_allocated >= @sizeOf(T));
        self.unlink(&obj.header);
        self.live_count -= 1;
        self.bytes_allocated -= @sizeOf(T);
        self.gpa.destroy(obj);
    }

    fn unlink(self: *Heap, header: *GCHeader) void {
        assert(header != header.next);
        assert(header != header.prev);
        if (header.prev) |p| {
            p.next = header.next;
        } else {
            assert(self.list == header);
            self.list = header.next;
        }
        if (header.next) |n| n.prev = header.prev;
        // Detach the links so the iterative free walk cannot follow a stale edge.
        header.next = null;
        header.prev = null;
    }

    /// Frees a cell's payload and the cell itself. The caller has already
    /// unlinked it and decremented its children; this only reclaims memory.
    fn free_cell(self: *Heap, header: *GCHeader) void {
        assert(self.live_count > 0);
        switch (header.kind()) {
            .object => {
                const obj: *value.Object = @fieldParentPtr("header", header);
                obj.props.deinit(self.gpa);
                assert(self.bytes_allocated >= @sizeOf(value.Object));
                self.bytes_allocated -= @sizeOf(value.Object);
                self.gpa.destroy(obj);
            },
            .array => {
                const arr: *value.Array = @fieldParentPtr("header", header);
                self.gpa.free(arr.items);
                assert(self.bytes_allocated >= @sizeOf(value.Array));
                self.bytes_allocated -= @sizeOf(value.Array);
                self.gpa.destroy(arr);
            },
            .closure => {
                const clo: *value.Closure = @fieldParentPtr("header", header);
                self.gpa.free(clo.captures);
                assert(self.bytes_allocated >= @sizeOf(value.Closure));
                self.bytes_allocated -= @sizeOf(value.Closure);
                self.gpa.destroy(clo);
            },
            .string => unreachable,
        }
        self.live_count -= 1;
    }
};

/// Increment a GC value's refcount; a no-op for an immediate.
pub fn dup(v: Value) void {
    if (v.header()) |header| {
        assert(header.ref_count < std.math.maxInt(u32));
        header.ref_count += 1;
    }
}

/// Decrement a GC value's refcount; at zero, free it and the subgraph it solely
/// owns. A no-op for an immediate.
pub fn drop(heap: *Heap, v: Value) void {
    const header = v.header() orelse return;
    assert(header.ref_count > 0);
    header.ref_count -= 1;
    if (header.ref_count == 0) free_subgraph(heap, header);
}

// Frees root and every descendant whose refcount reaches zero, iteratively: the
// pending-free cells are threaded through header.next (free, since they are off
// the live list), so the object graph is walked with no native recursion.
fn free_subgraph(heap: *Heap, root: *GCHeader) void {
    assert(root.ref_count == 0);
    heap.unlink(root);
    const live_before = heap.live_count;
    var freed: u32 = 0;
    var pending: ?*GCHeader = root;
    while (pending) |header| {
        pending = header.next;
        drop_children(heap, header, &pending);
        heap.free_cell(header);
        freed += 1;
        assert(freed <= live_before);
    }
}

fn drop_children(heap: *Heap, header: *GCHeader, pending: *?*GCHeader) void {
    assert(header.ref_count == 0);
    switch (header.kind()) {
        .object => {
            const obj: *value.Object = @fieldParentPtr("header", header);
            var it = obj.props.valueIterator();
            while (it.next()) |child| decref_child(heap, child.*, pending);
        },
        .array => {
            const arr: *value.Array = @fieldParentPtr("header", header);
            for (arr.items) |child| decref_child(heap, child, pending);
        },
        .closure => {
            const clo: *value.Closure = @fieldParentPtr("header", header);
            for (clo.captures) |child| decref_child(heap, child, pending);
        },
        .string => unreachable,
    }
}

fn decref_child(heap: *Heap, child: Value, pending: *?*GCHeader) void {
    const header = child.header() orelse return;
    assert(header.ref_count > 0);
    header.ref_count -= 1;
    if (header.ref_count == 0) {
        // Off the live list, then spliced onto the pending-free stack via next.
        heap.unlink(header);
        header.next = pending.*;
        pending.* = header;
    }
}

fn assert_headered(comptime T: type) void {
    comptime assert(@offsetOf(T, "header") == 0);
    comptime assert(@FieldType(T, "header") == GCHeader);
}

const TestObj = struct { header: GCHeader, value: u32 };

fn list_len(heap: *const Heap) u32 {
    var n: u32 = 0;
    var node = heap.list;
    while (node) |header| : (node = header.next) {
        n += 1;
        assert(n <= heap.live_count);
    }
    return n;
}

test "create threads objects onto the list and tracks counters" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();

    const a = try heap.create(TestObj, .object);
    const b = try heap.create(TestObj, .array);
    const c = try heap.create(TestObj, .string);
    try std.testing.expectEqual(@as(u32, 3), heap.live_count);
    try std.testing.expectEqual(@as(u64, 3 * @sizeOf(TestObj)), heap.bytes_allocated);
    try std.testing.expectEqual(@as(u32, 3), list_len(&heap));
    // create pushes to the front, so the newest is the head.
    try std.testing.expect(heap.list == &c.header);
    try std.testing.expectEqual(ObjKind.object, a.header.kind());
    try std.testing.expectEqual(Color.white, b.header.color());
    try std.testing.expectEqual(@as(u32, 1), c.header.ref_count);

    heap.destroy(TestObj, a);
    heap.destroy(TestObj, b);
    heap.destroy(TestObj, c);
}

test "destroy unlinks the middle node and keeps the list intact" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();

    const a = try heap.create(TestObj, .object);
    const b = try heap.create(TestObj, .object);
    const c = try heap.create(TestObj, .object);
    heap.destroy(TestObj, b);
    try std.testing.expectEqual(@as(u32, 2), heap.live_count);
    try std.testing.expectEqual(@as(u32, 2), list_len(&heap));

    heap.destroy(TestObj, c);
    heap.destroy(TestObj, a);
    try std.testing.expect(heap.list == null);
    try std.testing.expectEqual(@as(u32, 0), heap.live_count);
    try std.testing.expectEqual(@as(u64, 0), heap.bytes_allocated);
}

test "create fails fast past the object cap and touches no accounting" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    heap.live_count = limits.gc_object_max;
    try std.testing.expectError(error.TooManyObjects, heap.create(TestObj, .object));
    try std.testing.expectEqual(@as(u64, 0), heap.bytes_allocated);
    try std.testing.expect(heap.list == null);
    heap.live_count = 0;
}

test "color and kind round-trip through the packed header" {
    var header = GCHeader{ .ref_count = 1, .flags = .{ .color = .white, .kind = .closure } };
    try std.testing.expectEqual(Color.white, header.color());
    try std.testing.expectEqual(ObjKind.closure, header.kind());
    header.set_color(.black);
    try std.testing.expectEqual(Color.black, header.color());
    try std.testing.expectEqual(ObjKind.closure, header.kind());
}

test "dup and drop balance an object's refcount" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const obj = try value.new_object(&heap);
    try std.testing.expectEqual(@as(u32, 1), heap.live_count);
    dup(.{ .object = obj });
    try std.testing.expectEqual(@as(u32, 2), obj.header.ref_count);
    drop(&heap, .{ .object = obj });
    try std.testing.expectEqual(@as(u32, 1), heap.live_count);
    drop(&heap, .{ .object = obj });
    try std.testing.expectEqual(@as(u32, 0), heap.live_count);
}

test "drop is a no-op for immediates" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    drop(&heap, .{ .number = 7 });
    drop(&heap, .{ .string = "x" });
    dup(.{ .boolean = true });
    try std.testing.expectEqual(@as(u32, 0), heap.live_count);
}

test "dropping a parent cascades through object and array children" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const child = try value.new_object(&heap);
    const items = try std.testing.allocator.alloc(Value, 1);
    items[0] = .{ .object = child };
    const arr = try value.new_array(&heap, items);
    const parent = try value.new_object(&heap);
    try parent.set(heap.gpa, "list", .{ .array = arr });
    try std.testing.expectEqual(@as(u32, 3), heap.live_count);

    // parent solely owns arr, arr solely owns child; one drop frees all three.
    drop(&heap, .{ .object = parent });
    try std.testing.expectEqual(@as(u32, 0), heap.live_count);
    try std.testing.expect(heap.list == null);
    try std.testing.expectEqual(@as(u64, 0), heap.bytes_allocated);
}
