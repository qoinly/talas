//! The intrinsic `Array.prototype` (push/pop). Opt-in, like every host global; wired into
//! heap.kind_proto so an array value resolves its methods through it.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;

// Each method borrows `this` (the VM owns and drops the receiver). A method that keeps
// or returns a reference dups/transfers it; a fresh result is a new owned reference.

fn array_push(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(value.Array);
    const old = arr.items.len;
    if (old + args.len > limits.array_len_max) return Value.undef;
    // Array items are not GC-charged (new_array/free_cell bill only the cell), so the
    // realloc must not account either.
    const grown = host.heap.gpa.realloc(arr.items, old + args.len) catch return Value.undef;
    arr.items = grown;
    for (args, 0..) |a, i| {
        gc.dup(a); // the array's new slot owns its own ref
        grown[old + i] = a;
    }
    return Value.num(@floatFromInt(arr.items.len));
}

fn array_pop(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(value.Array);
    if (arr.items.len == 0) return Value.undef;
    const n = arr.items.len - 1;
    const last = arr.items[n]; // its ref transfers out to the caller
    arr.items[n] = Value.undef; // remove it from the array first, so no slot still owns it
    // Shrink to fit (a shrink realloc keeps the live length exact for free_cell). If the
    // allocator declines - which std allocators never do for a shrink - the array keeps
    // its length with a trailing undef, which is memory-safe (the popped ref is out).
    if (host.heap.gpa.realloc(arr.items, n)) |shrunk| arr.items = shrunk else |_| {}
    return last;
}

pub fn build_array_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "push", Value.from_native(&array_push));
    try p.set_named(heap, "pop", Value.from_native(&array_pop));
    assert(p.shape.prop_count == 2);
    return p;
}

/// Installs the intrinsic `Array.prototype` into heap.kind_proto (which owns the ref). A
/// host that omits this registrar leaves the slot null, so array methods are DCE'd.
pub fn register_array_proto(heap: *gc.Heap) !void {
    host_iface.set_kind_proto(heap, .array, try build_array_proto(heap));
}
