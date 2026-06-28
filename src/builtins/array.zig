//! The intrinsic `Array.prototype` (mutators, accessors, and the callback iterators) and the
//! `Array` constructor global (the `isArray` static plus a `prototype.constructor === Array`
//! back-link). Both opt-in, like every host global; the prototype is wired into
//! heap.kind_proto so an array value resolves its methods through it.
//!
//! The callback methods (forEach/map/filter/reduce/some/every/find/findIndex) re-enter the VM
//! through host.call_value - the first built-in to do so. The element passed to the callback
//! is BORROWED (call_value dups it before any user code runs); the returned Value is OWNED
//! (dropped or transferred exactly once). A callback may MUTATE the receiver mid-iteration, so
//! arr.items is re-read every step and an index past the current (possibly shrunk) length
//! yields undefined rather than an out-of-bounds read; the iterated length is captured once at
//! entry. A callback that THROWS surfaces as a call_value error: the partial result array and
//! any in-flight reference are released and the method returns undefined (the thrown value was
//! already dropped at the call_value boundary, so this subset cannot re-raise it from a
//! Value-returning native - the honest behavior, identical on both backends).

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");

const Value = value.Value;
const Object = value.Object;
const Array = value.Array;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

// The recursion bound for flat(): a requested depth past this is clamped, so the flatten
// recursion is statically bounded (TigerStyle) without an unbounded user-supplied depth.
const flat_depth_max: u32 = 64;

// Each method borrows `this` (the VM owns and drops the receiver for the method's whole life)
// and borrows its args. A method that keeps or returns a reference dups/transfers it; a fresh
// result array is a new owned reference.

// ---- shared helpers ----

// Wrap an owned (gpa-allocated) items slice in a fresh array, or free the slice and drop every
// element on OOM. The slice's element refs transfer into the array.
fn array_of(heap: *gc.Heap, items: []Value) Value {
    const arr = value.new_array(heap, items) catch {
        for (items) |it| gc.drop(heap, it);
        heap.gpa.free(items);
        return Value.undef;
    };
    return Value.ref(arr);
}

// A fresh empty array (ref 1), or undefined on OOM.
fn empty_array(heap: *gc.Heap) Value {
    const arr = value.new_array(heap, &.{}) catch return Value.undef;
    return Value.ref(arr);
}

// Clamp a (possibly negative or infinite) relative index to [0, len], the slice/fill/at
// normalization: a negative index counts from the end, an out-of-range one saturates.
fn clamp_index(rel: f64, len: usize) usize {
    const flen: f64 = @floatFromInt(len);
    if (rel < 0) {
        const from_end = flen + rel;
        return if (from_end < 0) 0 else @intFromFloat(from_end);
    }
    return if (rel > flen) len else @intFromFloat(rel);
}

// SameValueZero: strict equality, except NaN matches NaN (so includes() finds a NaN that
// indexOf's `===` would miss).
fn same_value_zero(a: Value, b: Value) bool {
    if (value.strict_equal(a, b)) return true;
    if (a.is(.number) and b.is(.number)) {
        return std.math.isNan(a.as_number()) and std.math.isNan(b.as_number());
    }
    return false;
}

// ---- mutators (push/pop and friends) ----

fn array_push(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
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
    const arr = this.as(Array);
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

// shift(): remove and return the first element. The remaining elements shift down one; the
// freed tail slot is shrunk away (its now-duplicate reference is overwritten, not dropped,
// since the live copy moved down).
fn array_shift(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    if (len == 0) return Value.undef;
    const first = arr.items[0]; // its ref transfers out
    std.mem.copyForwards(Value, arr.items[0 .. len - 1], arr.items[1..len]);
    // The last slot now duplicates arr.items[len-2]; shrink it away. On the (impossible for a
    // std allocator) shrink failure, blank the duplicate so no slot double-owns it.
    if (host.heap.gpa.realloc(arr.items, len - 1)) |shrunk|
        arr.items = shrunk
    else |_|
        arr.items[len - 1] = Value.undef;
    return first;
}

// unshift(...items): prepend the args and return the new length. The existing elements move
// up by args.len; each prepended arg is dup'd into its new slot.
fn array_unshift(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    const n = args.len;
    if (n == 0) return Value.num(@floatFromInt(len));
    if (len + n > limits.array_len_max) return Value.undef;
    const grown = host.heap.gpa.realloc(arr.items, len + n) catch return Value.undef;
    arr.items = grown;
    // dst (n..n+len) overlaps src (0..len) with dst > src: copy high-to-low.
    std.mem.copyBackwards(Value, grown[n .. n + len], grown[0..len]);
    for (args, 0..) |a, i| {
        gc.dup(a); // the prepended slot owns its own ref
        grown[i] = a;
    }
    return Value.num(@floatFromInt(grown.len));
}

// reverse(): swap the elements end-to-end in place (a swap moves owned refs between slots, so
// no dup/drop), then return the receiver.
fn array_reverse(ctx: *anyopaque, this: Value, _: []const Value) Value {
    _ = ctx;
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const n = arr.items.len;
    var i: usize = 0;
    while (i < n / 2) : (i += 1) {
        assert(i < limits.array_len_max);
        const tmp = arr.items[i];
        arr.items[i] = arr.items[n - 1 - i];
        arr.items[n - 1 - i] = tmp;
    }
    gc.dup(this); // the returned receiver is owned by the caller
    return this;
}

// fill(value, start?, end?): write `value` into [start, end), dropping each old occupant and
// duping the new one in, then return the receiver.
fn array_fill(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    const v = common.arg_at(args, 0);
    const start = if (args.len >= 2) clamp_index(common.str_to_integer(args[1]), len) else 0;
    const end = if (args.len >= 3) clamp_index(common.str_to_integer(args[2]), len) else len;
    var k = start;
    while (k < end) : (k += 1) {
        assert(k < limits.array_len_max);
        gc.drop(host.heap, arr.items[k]); // release the slot's prior occupant
        gc.dup(v); // the slot owns its own ref on the fill value
        arr.items[k] = v;
    }
    gc.dup(this);
    return this;
}

// ---- accessors (no VM re-entry) ----

fn array_at(ctx: *anyopaque, this: Value, args: []const Value) Value {
    _ = ctx;
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    const rel = common.str_to_integer(common.arg_at(args, 0));
    const flen: f64 = @floatFromInt(len);
    const idx_f = if (rel < 0) flen + rel else rel;
    if (idx_f < 0 or idx_f >= flen) return Value.undef;
    const idx: usize = @intFromFloat(idx_f);
    gc.dup(arr.items[idx]); // the returned element is owned by the caller
    return arr.items[idx];
}

fn array_index_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    _ = ctx;
    if (!this.is(.array)) return Value.num(-1);
    const arr = this.as(Array);
    const len = arr.items.len;
    const search = common.arg_at(args, 0);
    var k = if (args.len >= 2) clamp_index(common.str_to_integer(args[1]), len) else 0;
    while (k < len) : (k += 1) {
        assert(k < limits.array_len_max);
        if (value.strict_equal(arr.items[k], search)) return Value.num(@floatFromInt(k));
    }
    return Value.num(-1);
}

fn array_last_index_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    _ = ctx;
    if (!this.is(.array)) return Value.num(-1);
    const arr = this.as(Array);
    const len = arr.items.len;
    if (len == 0) return Value.num(-1);
    const search = common.arg_at(args, 0);
    // Default start is the last index; a negative fromIndex counts from the end.
    var k: isize = @intCast(len - 1);
    if (args.len >= 2) {
        const n = common.str_to_integer(args[1]);
        const flen: f64 = @floatFromInt(len);
        const from = if (n < 0) flen + n else @min(n, flen - 1);
        if (from < 0) return Value.num(-1);
        k = @intFromFloat(from);
    }
    while (k >= 0) : (k -= 1) {
        assert(k < @as(isize, @intCast(limits.array_len_max)));
        const idx: usize = @intCast(k);
        if (value.strict_equal(arr.items[idx], search)) return Value.num(@floatFromInt(idx));
    }
    return Value.num(-1);
}

fn array_includes(ctx: *anyopaque, this: Value, args: []const Value) Value {
    _ = ctx;
    if (!this.is(.array)) return Value.from_bool(false);
    const arr = this.as(Array);
    const len = arr.items.len;
    const search = common.arg_at(args, 0);
    var k = if (args.len >= 2) clamp_index(common.str_to_integer(args[1]), len) else 0;
    while (k < len) : (k += 1) {
        assert(k < limits.array_len_max);
        if (same_value_zero(arr.items[k], search)) return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

// join(separator?): coerce each element to a string (undefined/null -> "") and concatenate
// them with the separator (default ","). The result is a fresh heap string.
fn array_join(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const sep: []const u8 = if (args.len >= 1 and !args[0].is(.undef))
        value.to_string(host.arena, args[0]) catch return Value.undef
    else
        ",";
    var buf: std.ArrayList(u8) = .empty;
    for (arr.items, 0..) |elem, i| {
        assert(i < limits.array_len_max);
        if (i > 0) buf.appendSlice(host.arena, sep) catch return Value.undef;
        if (elem.is(.undef) or elem.is(.nul)) continue; // null/undefined join as ""
        const s = value.to_string(host.arena, elem) catch return Value.undef;
        buf.appendSlice(host.arena, s) catch return Value.undef;
    }
    const out = value.new_string(host.heap, buf.items) catch return Value.undef;
    return Value.ref(out);
}

// slice(start?, end?): a fresh array of the elements in [start, end) with negative-index
// normalization; each copied element is dup'd into the new array.
fn array_slice(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    const start = if (args.len >= 1) clamp_index(common.str_to_integer(args[0]), len) else 0;
    const end = if (args.len >= 2 and !args[1].is(.undef))
        clamp_index(common.str_to_integer(args[1]), len)
    else
        len;
    const count = if (end > start) end - start else 0;
    if (count == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, count) catch return Value.undef;
    for (0..count) |j| {
        const v = arr.items[start + j];
        gc.dup(v); // the new array's slot owns its own ref
        out[j] = v;
    }
    return array_of(host.heap, out);
}

// concat(...items): a fresh array of the receiver's elements followed by each argument - an
// array argument is spread, any other argument is appended as one element. Each element is
// dup'd into the result.
fn array_concat(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    var total = arr.items.len;
    for (args) |a| total += if (a.is(.array)) a.as(Array).items.len else 1;
    if (total > limits.array_len_max) return Value.undef;
    if (total == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, total) catch return Value.undef;
    var idx: usize = 0;
    for (arr.items) |v| {
        gc.dup(v);
        out[idx] = v;
        idx += 1;
    }
    for (args) |a| {
        if (a.is(.array)) {
            for (a.as(Array).items) |v| {
                gc.dup(v);
                out[idx] = v;
                idx += 1;
            }
        } else {
            gc.dup(a);
            out[idx] = a;
            idx += 1;
        }
    }
    assert(idx == total);
    return array_of(host.heap, out);
}

// flat(depth?): a fresh array with nested arrays spliced in up to `depth` levels (default 1);
// each leaf element is dup'd into the result.
fn flat_into(
    host: *Host,
    out: *std.ArrayList(Value),
    items: []const Value,
    depth: u32,
) gc.Error!void {
    assert(depth <= flat_depth_max);
    for (items) |elem| {
        if (depth > 0 and elem.is(.array)) {
            try flat_into(host, out, elem.as(Array).items, depth - 1);
        } else {
            gc.dup(elem); // the result slot owns its own ref
            out.append(host.heap.gpa, elem) catch |e| {
                gc.drop(host.heap, elem);
                return e;
            };
        }
    }
}

fn array_flat(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array)) return Value.undef;
    const arr = this.as(Array);
    const depth: u32 = if (args.len == 0) 1 else blk: {
        const n = common.str_to_integer(args[0]);
        if (n <= 0) break :blk 0;
        const fmax: f64 = @floatFromInt(flat_depth_max);
        break :blk if (n >= fmax) flat_depth_max else @intFromFloat(n);
    };
    var out: std.ArrayList(Value) = .empty;
    flat_into(host, &out, arr.items, depth) catch {
        for (out.items) |v| gc.drop(host.heap, v);
        out.deinit(host.heap.gpa);
        return Value.undef;
    };
    const slice = out.toOwnedSlice(host.heap.gpa) catch {
        for (out.items) |v| gc.drop(host.heap, v);
        out.deinit(host.heap.gpa);
        return Value.undef;
    };
    return array_of(host.heap, slice);
}

// ---- callback iterators (re-enter the VM) ----

// The element at index i, re-reading the (possibly reallocated/shrunk) backing store: an index
// the array no longer covers is a hole, read as undefined rather than out of bounds.
inline fn elem_at(arr: *const Array, i: usize) Value {
    return if (i < arr.items.len) arr.items[i] else Value.undef;
}

fn array_for_each(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len; // the iterated length, captured once
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const r = host.call_value(args[0], &.{ elem, Value.num(@floatFromInt(i)), this }) catch
            return Value.undef; // a throw stops iteration; nothing partial to release
        gc.drop(host.heap, r); // forEach ignores the callback's result
    }
    return Value.undef;
}

fn array_map(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    if (len == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef;
    var built: usize = 0;
    while (built < len) : (built += 1) {
        assert(built < limits.array_len_max);
        const elem = elem_at(arr, built);
        const r = host.call_value(
            args[0],
            &.{ elem, Value.num(@floatFromInt(built)), this },
        ) catch {
            // A throw mid-map releases the results built so far and the buffer.
            for (out[0..built]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        };
        out[built] = r; // the owned result transfers into the new array
    }
    return array_of(host.heap, out);
}

fn array_filter(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    if (len == 0) return empty_array(host.heap);
    const out = host.heap.gpa.alloc(Value, len) catch return Value.undef; // upper bound
    var kept: usize = 0;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        gc.dup(elem); // own a ref across the callback: it may drop this element's last array slot
        const r = host.call_value(args[0], &.{ elem, Value.num(@floatFromInt(i)), this }) catch {
            gc.drop(host.heap, elem); // release the held ref on a throw
            for (out[0..kept]) |v| gc.drop(host.heap, v);
            host.heap.gpa.free(out);
            return Value.undef;
        };
        const keep = r.is_truthy();
        gc.drop(host.heap, r);
        if (keep) {
            out[kept] = elem; // transfer the held owned ref into the kept slot
            kept += 1;
        } else {
            gc.drop(host.heap, elem); // not kept: release the held ref
        }
    }
    // Shrink to the kept count. A std allocator never declines a shrink; on the impossible
    // failure, release the kept refs and the buffer rather than hand back a mis-sized array.
    const shrunk = host.heap.gpa.realloc(out, kept) catch {
        for (out[0..kept]) |v| gc.drop(host.heap, v);
        host.heap.gpa.free(out);
        return Value.undef;
    };
    return array_of(host.heap, shrunk);
}

fn array_reduce(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    var i: usize = 0;
    var acc: Value = undefined;
    if (args.len >= 2) {
        acc = args[1];
        gc.dup(acc); // we own the accumulator
    } else {
        // No initial value: the accumulator seeds from the first element. An empty array with
        // no initial value is a spec TypeError; this subset returns undefined (cannot throw
        // from a Value-returning native).
        if (len == 0) return Value.undef;
        acc = arr.items[0];
        gc.dup(acc);
        i = 1;
    }
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const r = host.call_value(
            args[0],
            &.{ acc, elem, Value.num(@floatFromInt(i)), this },
        ) catch {
            gc.drop(host.heap, acc); // release the in-flight accumulator on a throw
            return Value.undef;
        };
        gc.drop(host.heap, acc); // the prior accumulator is replaced
        acc = r; // the owned result becomes the new accumulator
    }
    return acc; // transfers out to the caller
}

fn array_some(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.from_bool(false);
    const arr = this.as(Array);
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const r = host.call_value(args[0], &.{ elem, Value.num(@floatFromInt(i)), this }) catch
            return Value.undef;
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (truthy) return Value.from_bool(true);
    }
    return Value.from_bool(false);
}

fn array_every(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.from_bool(true);
    const arr = this.as(Array);
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const r = host.call_value(args[0], &.{ elem, Value.num(@floatFromInt(i)), this }) catch
            return Value.undef;
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (!truthy) return Value.from_bool(false);
    }
    return Value.from_bool(true);
}

fn array_find(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.undef;
    const arr = this.as(Array);
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        gc.dup(elem); // own a ref across the callback: it may drop this element's last array slot
        const r = host.call_value(args[0], &.{ elem, Value.num(@floatFromInt(i)), this }) catch {
            gc.drop(host.heap, elem); // release the held ref on a throw
            return Value.undef;
        };
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (truthy) return elem; // transfer the held owned ref out to the caller
        gc.drop(host.heap, elem); // no match: release the held ref
    }
    return Value.undef;
}

fn array_find_index(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.array) or args.len < 1) return Value.num(-1);
    const arr = this.as(Array);
    const len = arr.items.len;
    var i: usize = 0;
    while (i < len) : (i += 1) {
        assert(i < limits.array_len_max);
        const elem = elem_at(arr, i);
        const r = host.call_value(args[0], &.{ elem, Value.num(@floatFromInt(i)), this }) catch
            return Value.undef;
        const truthy = r.is_truthy();
        gc.drop(host.heap, r);
        if (truthy) return Value.num(@floatFromInt(i));
    }
    return Value.num(-1);
}

// ---- the Array constructor global ----

fn array_is_array(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    return Value.from_bool(common.arg_at(args, 0).is(.array));
}

pub fn build_array_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "push", Value.from_native(&array_push));
    try p.set_named(heap, "pop", Value.from_native(&array_pop));
    try p.set_named(heap, "shift", Value.from_native(&array_shift));
    try p.set_named(heap, "unshift", Value.from_native(&array_unshift));
    try p.set_named(heap, "reverse", Value.from_native(&array_reverse));
    try p.set_named(heap, "fill", Value.from_native(&array_fill));
    try p.set_named(heap, "at", Value.from_native(&array_at));
    try p.set_named(heap, "indexOf", Value.from_native(&array_index_of));
    try p.set_named(heap, "lastIndexOf", Value.from_native(&array_last_index_of));
    try p.set_named(heap, "includes", Value.from_native(&array_includes));
    try p.set_named(heap, "join", Value.from_native(&array_join));
    try p.set_named(heap, "slice", Value.from_native(&array_slice));
    try p.set_named(heap, "concat", Value.from_native(&array_concat));
    try p.set_named(heap, "flat", Value.from_native(&array_flat));
    try p.set_named(heap, "forEach", Value.from_native(&array_for_each));
    try p.set_named(heap, "map", Value.from_native(&array_map));
    try p.set_named(heap, "filter", Value.from_native(&array_filter));
    try p.set_named(heap, "reduce", Value.from_native(&array_reduce));
    try p.set_named(heap, "some", Value.from_native(&array_some));
    try p.set_named(heap, "every", Value.from_native(&array_every));
    try p.set_named(heap, "find", Value.from_native(&array_find));
    try p.set_named(heap, "findIndex", Value.from_native(&array_find_index));
    assert(p.shape.prop_count == 22);
    return p;
}

/// Builds the `Array` constructor object: the `isArray` static, plus a `prototype` property
/// that IS the intrinsic Array.prototype (`proto`) and the matching
/// `prototype.constructor === Array` back-link. That back-link forms an Array <-> prototype
/// reference cycle the cycle collector reclaims at teardown. Calling/constructing the object
/// (`Array(n)` / `new Array(n)`) is not provided - the VM constructs only closures and calls
/// only closures/natives, and this subset has no callable-object with own properties, so the
/// Array <-> isArray statics representation cannot also be a constructor (the Object built-in
/// hit the same limit).
pub fn build_array(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    try obj.set_named(heap, "isArray", Value.from_native(&array_is_array));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on the intrinsic
    obj.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto)); // the orphaned dup; obj's errdefer drops obj
        return e;
    };
    gc.dup(Value.ref(obj)); // the back-link's `constructor` slot owns a ref on Array
    proto.set_named(heap, "constructor", Value.ref(obj)) catch |e| {
        gc.drop(heap, Value.ref(obj));
        return e;
    };
    assert(obj.shape.prop_count == 2);
    return obj;
}

/// Installs the intrinsic `Array.prototype` into heap.kind_proto (which owns the ref). A
/// host that omits this registrar leaves the slot null, so array methods are DCE'd.
pub fn register_array_proto(heap: *gc.Heap) !void {
    host_iface.set_kind_proto(heap, .array, try build_array_proto(heap));
}

/// Registers the `Array` constructor global (the `isArray` static). Its `.prototype` IS the
/// intrinsic Array.prototype, so register_array_proto must have run first; this builds it if a
/// host omitted it, keeping Array.prototype and an array's inherited prototype one identity.
pub fn register_array(globals: *Globals, heap: *gc.Heap) !void {
    const slot = &heap.kind_proto[@intFromEnum(value.Kind.array)];
    if (slot.* == null) try register_array_proto(heap);
    const proto = slot.* orelse unreachable;
    const obj = try build_array(heap, proto);
    try host_iface.define_global(globals, heap, "Array", Value.ref(obj));
}

test "build_array frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must
    // unwind to no live user object, and on success the Array <-> prototype.constructor cycle
    // (rooted only through kind_proto) must be reclaimed by heap.deinit's collection - every
    // case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 160) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_array_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        heap.kind_proto[@intFromEnum(value.Kind.array)] = proto;
        const built = build_array(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Array root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
    }
}
