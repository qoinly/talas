//! The GC heap primitive: the GCHeader every managed object embeds, one intrusive
//! list threading all live objects, and a Heap that links new objects on, tracks
//! the live count and bytes allocated, and bounds the object count. Reference
//! counting (dup/drop) and the cycle collector are built on this primitive.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");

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

    /// The caller has already finalized the object (dropped its children); this
    /// only unlinks it and reclaims the cell.
    pub fn destroy(self: *Heap, comptime T: type, obj: *T) void {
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
};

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
