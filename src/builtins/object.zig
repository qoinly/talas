//! The intrinsic `Object.prototype` (hasOwnProperty/toString) and the `Object` constructor
//! global (the static reflection methods). The constructor's `.prototype` IS the intrinsic
//! prototype, with a `prototype.constructor === Object` back-link (a reference cycle the
//! cycle collector reclaims at teardown). Both opt-in.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

// ---- intrinsic Object.prototype (opt-in, like console/Math) ----
// Each method borrows `this` (the VM owns and drops the receiver). A method that keeps
// or returns a reference dups/transfers it; a fresh result is a new owned reference.

fn object_has_own(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object) or args.len < 1 or !args[0].is(.string)) return Value.from_bool(false);
    // lookup (not intern): a never-seen key is a property of no object, and an
    // adversarial computed key must not grow the atom table.
    const key = host.heap.atoms.lookup(args[0].as(value.String).bytes) orelse
        return Value.from_bool(false);
    return Value.from_bool(this.as(Object).shape.find_slot(key) != null);
}

// The `[object Tag]` body of Object.prototype.toString for `this`. The builtin tag is read
// from the value's kind: undefined/null have dedicated tags, an array is "Array", a callable
// (closure/native, or a callable host object carrying a reserved call handler) is "Function",
// and a boxed primitive reports its wrapper tag ("Number"/"Boolean"/"String"). A
// Symbol.toStringTag override is NOT honored - property keys are string atoms, so an object
// cannot carry the well-known symbol key, and the default tag stands.
fn object_tag(host: *Host, this: Value) []const u8 {
    return switch (this.kind()) {
        .undef => "[object Undefined]",
        .nul => "[object Null]",
        .array => "[object Array]",
        .number => "[object Number]",
        .boolean => "[object Boolean]",
        .string => "[object String]",
        .closure, .native => "[object Function]",
        .object => if (value.object_call_handler(this.as(Object), &host.heap.atoms) != null)
            "[object Function]"
        else
            "[object Object]",
        else => "[object Object]", // symbol/promise/... box to a plain object tag here
    };
}

fn object_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const s = value.new_string(host.heap, object_tag(host, this)) catch return Value.undef;
    return Value.ref(s);
}

/// Object.prototype.toLocaleString(): the spec default invokes this.toString(); with no
/// locale machinery this yields the same builtin tag as toString for the receiver.
fn object_to_locale_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const s = value.new_string(host.heap, object_tag(host, this)) catch return Value.undef;
    return Value.ref(s);
}

/// Object.prototype.valueOf(): ToObject(this). An object/array receiver passes through (a new
/// owned ref); a primitive would box to its wrapper, which this subset cannot build, so a fresh
/// empty object stands in.
fn object_value_of(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (this.is(.object) or this.is(.array)) {
        gc.dup(this); // the returned reference is owned by the caller
        return this;
    }
    const obj = value.new_object(host.heap) catch return Value.undef;
    return Value.ref(obj);
}

/// Object.prototype.isPrototypeOf(v): is `this` anywhere on v's prototype chain? Walks v's
/// `shape.proto` links with the same intrinsic-Object.prototype fall-through as a normal
/// property lookup (value.object_proto_lookup), bounded by proto_chain_max. A non-object `this`
/// or `v` is false (no boxing, no chain).
fn object_is_prototype_of(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) return Value.from_bool(false);
    const target = this.as(Object);
    const v = common.arg_at(args, 0);
    if (!v.is(.object)) return Value.from_bool(false);
    const intrinsic = host.heap.kind_proto[@intFromEnum(value.Kind.object)];
    var holder = v.as(Object).shape.proto orelse intrinsic orelse return Value.from_bool(false);
    var depth: u32 = 0;
    while (true) {
        assert(depth < limits.proto_chain_max);
        depth += 1;
        if (holder == target) return Value.from_bool(true);
        if (holder.shape.proto) |next| {
            holder = next;
        } else if (intrinsic) |i| {
            if (holder == i) return Value.from_bool(false); // chain ended at Object.prototype
            holder = i; // end of the user chain -> consult Object.prototype once
        } else return Value.from_bool(false);
    }
}

/// Object.prototype.propertyIsEnumerable(key): is `key` an OWN enumerable property of `this`?
/// Every own property is enumerable in this subset, so this reduces to an own-property test.
/// The key is coerced to a string then looked up (not interned), so an adversarial computed
/// key never grows the atom table. A non-object receiver is false.
fn object_property_is_enumerable(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) return Value.from_bool(false);
    const name = value.to_string(host.arena, common.arg_at(args, 0)) catch
        return Value.from_bool(false);
    const key = host.heap.atoms.lookup(name) orelse return Value.from_bool(false);
    return Value.from_bool(this.as(Object).shape.find_slot(key) != null);
}

pub fn build_object_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "hasOwnProperty", Value.from_native(&object_has_own));
    try p.set_named(heap, "toString", Value.from_native(&object_to_string));
    try p.set_named(heap, "toLocaleString", Value.from_native(&object_to_locale_string));
    try p.set_named(heap, "valueOf", Value.from_native(&object_value_of));
    try p.set_named(heap, "isPrototypeOf", Value.from_native(&object_is_prototype_of));
    try p.set_named(
        heap,
        "propertyIsEnumerable",
        Value.from_native(&object_property_is_enumerable),
    );
    assert(p.shape.prop_count == 6);
    return p;
}

// ---- the Object constructor global (Object.keys/values/entries/assign/...) ----
//
// PROPERTY ATTRIBUTES ARE NOT MODELLED (PropKey.flags / Shape.key_flags are always 0), so
// every own property is treated as enumerable, writable, and configurable. Consequences,
// stated honestly: getOwnPropertyNames equals keys; getOwnPropertyDescriptor(s) always report
// writable/enumerable/configurable true; defineProperty/defineProperties store desc.value and
// ignore the attribute flags and any get/set accessor.
//
// EXTENSIBILITY is modelled: each Object carries a plain `extensible` bool (default true), and
// each VM's set_prop add path rejects a NEW key on a non-extensible object (existing keys still
// update). So preventExtensions/isExtensible are REAL. freeze/seal/isFrozen/isSealed are not
// provided: they additionally need per-property non-writable/non-configurable enforcement (a
// per-property flag threaded through the shape transitions, get/set/delete, the property IC,
// and every enumerator on both VMs), which this subset does not model.

/// A fresh empty array (ref 1, owned by the caller), or undefined on OOM.
fn object_empty_array(heap: *gc.Heap) Value {
    const arr = value.new_array(heap, &.{}) catch return Value.undef;
    return Value.ref(arr);
}

/// Wrap an owned (gpa-allocated) items slice in a fresh array, or free the slice and drop
/// every element on OOM. The slice's element refs transfer into the array.
fn object_array_of(heap: *gc.Heap, items: []Value) Value {
    const arr = value.new_array(heap, items) catch {
        for (items) |it| gc.drop(heap, it);
        heap.gpa.free(items);
        return Value.undef;
    };
    return Value.ref(arr);
}

// Drop the first `built` elements of a partly-filled items slice and free it, returning
// undefined - the OOM unwind for the key/entry builders.
fn object_unwind(heap: *gc.Heap, items: []Value, built: u32) Value {
    var i: u32 = 0;
    while (i < built) : (i += 1) gc.drop(heap, items[i]);
    heap.gpa.free(items);
    return Value.undef;
}

// The own enumerable INDEX count of an "indexed primitive" receiver: an array's element count,
// or a string's byte length (ToObject of a primitive string exposes one index per char). Null
// for any other value, which takes the plain-object shape path (or yields nothing). The
// Object.keys/values/entries family shares this so an array, a string, and an object enumerate
// from one code path.
fn object_indexed_len(v: Value) ?usize {
    return switch (v.kind()) {
        .array => v.as(value.Array).items.len,
        .string => v.as(value.String).bytes.len,
        else => null,
    };
}

// The i-th own enumerable value of an indexed receiver as a fresh owned reference: an array's
// element (dup'd), or a string's i-th byte as a one-char heap string. Null only on OOM building
// the char string. `i` must be in range (the caller bounds it by object_indexed_len).
fn object_indexed_value(host: *Host, v: Value, i: usize) ?Value {
    switch (v.kind()) {
        .array => {
            const items = v.as(value.Array).items;
            assert(i < items.len);
            gc.dup(items[i]); // the new array's slot owns its own ref
            return items[i];
        },
        .string => {
            const bytes = v.as(value.String).bytes;
            assert(i < bytes.len);
            const s = value.new_string(host.heap, bytes[i .. i + 1]) catch return null;
            return Value.ref(s);
        },
        else => unreachable, // object_indexed_len already screened the kind
    }
}

// If `name` is a canonical array index - a decimal string with no leading zeros for an integer
// in [0, 2^32-1) - its numeric value, else null. The ordering predicate for OwnPropertyKeys
// (an "array index" sorts ahead of a plain string key). Pure.
fn canonical_index(name: []const u8) ?u32 {
    if (name.len == 0 or name.len > 10) return null; // "4294967294" is the 10-digit max
    if (name[0] == '0') return if (name.len == 1) 0 else null; // "0" only; "01"/"0x" are not
    var v: u64 = 0;
    for (name) |c| {
        if (c < '0' or c > '9') return null;
        v = v * 10 + (c - '0');
    }
    if (v >= 0xffff_ffff) return null; // a valid array index is strictly below 2^32-1
    return @intCast(v);
}

// Reorder `atoms` (filled by own_atoms in insertion order) in place into spec OwnPropertyKeys
// order: canonical array-index keys first in ascending numeric order, then the remaining string
// keys in insertion order. Best-effort: if the scratch allocation fails the insertion order
// stands (a benign divergence, never a leak). `n == atoms.len`.
fn object_order_keys(host: *Host, atoms: []u32) void {
    const n = atoms.len;
    assert(n <= limits.property_count_max);
    if (n < 2) return;
    const IdxKey = struct { val: u32, atom: u32 };
    const idx = host.arena.alloc(IdxKey, n) catch return;
    const rest = host.arena.alloc(u32, n) catch return;
    var n_idx: u32 = 0;
    var n_rest: u32 = 0;
    for (atoms) |a| {
        if (canonical_index(host.heap.atoms.name(a))) |v| {
            idx[n_idx] = .{ .val = v, .atom = a };
            n_idx += 1;
        } else {
            rest[n_rest] = a;
            n_rest += 1;
        }
    }
    assert(n_idx + n_rest == n);
    if (n_idx == 0) return; // no array indices: insertion order is already correct
    const less = struct {
        fn lt(_: void, x: IdxKey, y: IdxKey) bool {
            return x.val < y.val;
        }
    }.lt;
    std.mem.sort(IdxKey, idx[0..n_idx], {}, less);
    var i: u32 = 0;
    while (i < n_idx) : (i += 1) atoms[i] = idx[i].atom;
    var j: u32 = 0;
    while (j < n_rest) : (j += 1) atoms[n_idx + j] = rest[j];
}

// Own enumerable string keys of `arg` as an array of fresh heap strings in spec OwnPropertyKeys
// order (the shared implementation of Object.keys and Object.getOwnPropertyNames - identical
// here because no property is non-enumerable). A non-object yields an empty array.
fn object_own_keys(host: *Host, arg: Value) Value {
    if (!arg.is(.object)) return object_empty_array(host.heap);
    const obj = arg.as(Object);
    const n = obj.shape.prop_count;
    if (n == 0) return object_empty_array(host.heap);
    assert(n <= limits.property_count_max);
    const atoms = host.arena.alloc(u32, n) catch return Value.undef; // slot-order scratch
    _ = value.own_atoms(obj, atoms);
    object_order_keys(host, atoms);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var built: u32 = 0;
    for (atoms, 0..) |a, i| {
        const s = value.new_string(host.heap, host.heap.atoms.name(a)) catch
            return object_unwind(host.heap, items, built);
        items[i] = Value.ref(s);
        built += 1;
    }
    return object_array_of(host.heap, items);
}

// Object.keys / Object.getOwnPropertyNames over any receiver. A plain object enumerates its own
// string keys in spec order. An array or string (ToObject of a primitive) enumerates "0".."n-1"
// in order, plus a trailing "length" when `with_length` - getOwnPropertyNames reports the
// non-enumerable length, keys does not. Any other value yields an empty array.
fn object_string_keys(host: *Host, arg: Value, with_length: bool) Value {
    if (arg.is(.object)) return object_own_keys(host, arg);
    const indexed = object_indexed_len(arg) orelse return object_empty_array(host.heap);
    if (indexed > limits.property_count_max) return Value.undef; // bound the enumeration
    const n: u32 = @intCast(indexed);
    const total: u32 = n + @intFromBool(with_length);
    if (total == 0) return object_empty_array(host.heap);
    const items = host.heap.gpa.alloc(Value, total) catch return Value.undef;
    var built: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable; // <= 10 digits
        const s = value.new_string(host.heap, name) catch
            return object_unwind(host.heap, items, built);
        items[i] = Value.ref(s);
        built += 1;
    }
    if (with_length) {
        const s = value.new_string(host.heap, "length") catch
            return object_unwind(host.heap, items, built);
        items[n] = Value.ref(s);
        built += 1;
    }
    return object_array_of(host.heap, items);
}

fn object_keys(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return object_string_keys(host, common.arg_at(args, 0), false);
}

fn object_get_own_names(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return object_string_keys(host, common.arg_at(args, 0), true);
}

/// Object.values: own enumerable values in spec OwnPropertyKeys order (array indices ascending,
/// then string keys in insertion order). Each value is found by its key's slot and dup'd into
/// the new array.
fn object_values(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arg = common.arg_at(args, 0);
    if (!arg.is(.object)) {
        const indexed = object_indexed_len(arg) orelse return object_empty_array(host.heap);
        if (indexed > limits.property_count_max) return Value.undef; // bound the enumeration
        const n: u32 = @intCast(indexed);
        if (n == 0) return object_empty_array(host.heap);
        const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
        var built: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            items[i] = object_indexed_value(host, arg, i) orelse
                return object_unwind(host.heap, items, built);
            built += 1;
        }
        return object_array_of(host.heap, items);
    }
    const obj = arg.as(Object);
    const n = obj.shape.prop_count;
    if (n == 0) return object_empty_array(host.heap);
    assert(n <= limits.property_count_max);
    assert(obj.slots.len >= n);
    const atoms = host.arena.alloc(u32, n) catch return Value.undef;
    _ = value.own_atoms(obj, atoms);
    object_order_keys(host, atoms);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    for (atoms, 0..) |a, i| {
        const slot = obj.shape.find_slot(a).?;
        assert(slot < obj.slots.len);
        const v = obj.slots[slot];
        gc.dup(v); // the new array's slot owns its own ref
        items[i] = v;
    }
    return object_array_of(host.heap, items);
}

// A fresh [key, value] pair array (ref 1), or null on OOM (the caller unwinds). The key is
// a new heap string; the value is dup'd in.
fn object_entry_pair(host: *Host, key_name: []const u8, val: Value) ?Value {
    const pair = host.heap.gpa.alloc(Value, 2) catch return null;
    const k = value.new_string(host.heap, key_name) catch {
        host.heap.gpa.free(pair);
        return null;
    };
    gc.dup(val);
    pair[0] = Value.ref(k);
    pair[1] = val;
    const arr = value.new_array(host.heap, pair) catch {
        gc.drop(host.heap, Value.ref(k));
        gc.drop(host.heap, val);
        host.heap.gpa.free(pair);
        return null;
    };
    return Value.ref(arr);
}

// A fresh [decimal(i), value] pair array (ref 1) for the i-th element of an indexed receiver,
// or null on OOM (the caller unwinds). The value's owned ref transfers into the pair.
fn object_indexed_entry(host: *Host, v: Value, i: usize) ?Value {
    var buf: [16]u8 = undefined;
    const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable; // <= 10 digits
    const val = object_indexed_value(host, v, i) orelse return null; // owned ref
    const pair = host.heap.gpa.alloc(Value, 2) catch {
        gc.drop(host.heap, val);
        return null;
    };
    const k = value.new_string(host.heap, name) catch {
        host.heap.gpa.free(pair);
        gc.drop(host.heap, val);
        return null;
    };
    pair[0] = Value.ref(k);
    pair[1] = val; // transfer the owned ref into the pair
    const arr = value.new_array(host.heap, pair) catch {
        gc.drop(host.heap, Value.ref(k));
        gc.drop(host.heap, val);
        host.heap.gpa.free(pair);
        return null;
    };
    return Value.ref(arr);
}

/// Object.entries: own enumerable [key, value] pairs in spec OwnPropertyKeys order (array
/// indices ascending, then string keys in insertion order). An array or string receiver
/// enumerates its indices in order.
fn object_entries(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const arg = common.arg_at(args, 0);
    if (!arg.is(.object)) {
        const indexed = object_indexed_len(arg) orelse return object_empty_array(host.heap);
        if (indexed > limits.property_count_max) return Value.undef; // bound the enumeration
        const n: u32 = @intCast(indexed);
        if (n == 0) return object_empty_array(host.heap);
        const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
        var built: u32 = 0;
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            items[i] = object_indexed_entry(host, arg, i) orelse
                return object_unwind(host.heap, items, built);
            built += 1;
        }
        return object_array_of(host.heap, items);
    }
    const obj = arg.as(Object);
    const n = obj.shape.prop_count;
    if (n == 0) return object_empty_array(host.heap);
    assert(n <= limits.property_count_max);
    assert(obj.slots.len >= n);
    const atoms = host.arena.alloc(u32, n) catch return Value.undef;
    _ = value.own_atoms(obj, atoms);
    object_order_keys(host, atoms);
    const items = host.heap.gpa.alloc(Value, n) catch return Value.undef;
    var built: u32 = 0;
    for (atoms, 0..) |a, i| {
        const slot = obj.shape.find_slot(a).?;
        const pair = object_entry_pair(host, host.heap.atoms.name(a), obj.slots[slot]) orelse
            return object_unwind(host.heap, items, built);
        items[i] = pair;
        built += 1;
    }
    return object_array_of(host.heap, items);
}

/// Object.getPrototypeOf(o): the [[Prototype]] of ToObject(o). A plain object's shape carries no
/// proto (it inherits the intrinsic Object.prototype via the kind table), so a null shape.proto
/// reports that intrinsic. An array, a function, or a boxed primitive (string/number/boolean/
/// symbol) reports its kind's intrinsic prototype - the ToObject wrapper's [[Prototype]]. Only
/// undefined and null (which the spec rejects with a TypeError this native cannot raise) yield
/// null.
fn object_get_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const a = common.arg_at(args, 0);
    const kp = host.heap.kind_proto;
    const proto: ?*Object = switch (a.kind()) {
        .object => blk: {
            const obj = a.as(Object);
            assert(obj.slots.len >= obj.shape.prop_count);
            break :blk obj.shape.proto orelse kp[@intFromEnum(value.Kind.object)];
        },
        .array => kp[@intFromEnum(value.Kind.array)],
        .string => kp[@intFromEnum(value.Kind.string)],
        .number => kp[@intFromEnum(value.Kind.number)],
        .boolean => kp[@intFromEnum(value.Kind.boolean)],
        .symbol => kp[@intFromEnum(value.Kind.symbol)],
        .closure, .native => kp[@intFromEnum(value.Kind.closure)],
        else => null, // undefined/null (a spec TypeError) and proto-less host kinds
    };
    if (proto) |p| {
        gc.dup(Value.ref(p)); // the returned reference is owned by the caller
        return Value.ref(p);
    }
    return Value.nul;
}

// Return args[0] with an owned ref (the VM borrows the args), or undefined when absent -
// the "return the receiver unchanged" tail shared by the mutators.
fn object_return_self(args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    if (args.len == 0) return Value.undef;
    gc.dup(args[0]);
    return args[0];
}

/// Object.setPrototypeOf(o, p): p must be an object or null, else o is returned unchanged.
/// Re-roots o's shape chain onto p (see value.set_proto); on OOM o is left unchanged.
fn object_set_proto(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or !args[0].is(.object)) return object_return_self(args);
    const obj = args[0].as(Object);
    const new_proto: ?*Object = if (args.len >= 2 and args[1].is(.object))
        args[1].as(Object)
    else if (args.len >= 2 and args[1].is(.nul))
        null
    else
        return object_return_self(args); // a non-object, non-null prototype is a no-op
    value.set_proto(host.heap, obj, new_proto) catch {};
    return object_return_self(args);
}

// Copy each own enumerable property of `src` into `target`, dup'ing the value (the source
// keeps its own ref). On OOM the partial copy stands and the error surfaces to the caller.
fn object_copy_into(host: *Host, target: *Object, src: *const Object) gc.Error!void {
    const n = src.shape.prop_count;
    if (n == 0) return;
    assert(n <= limits.property_count_max);
    assert(src.slots.len >= n);
    const atoms = host.arena.alloc(u32, n) catch return error.OutOfMemory;
    _ = value.own_atoms(src, atoms);
    for (atoms, 0..) |a, i| {
        const v = src.slots[i];
        gc.dup(v); // target's slot owns its own ref; set transfers it in
        target.set(host.heap, a, v) catch |e| {
            gc.drop(host.heap, v); // set failed before moving v in: release our ref
            return e;
        };
    }
}

// Copy each own enumerable index of an indexed source (an array's elements, or a string's chars
// keyed "0".."n-1") into `target`. The companion of object_copy_into for a non-object source
// that ToObject still exposes index properties for. On OOM the partial copy stands.
fn object_copy_indexed_into(host: *Host, target: *Object, src: Value) gc.Error!void {
    const indexed = object_indexed_len(src) orelse return;
    if (indexed > limits.property_count_max) return error.OutOfMemory; // bound the copy
    const n: u32 = @intCast(indexed);
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable; // <= 10 digits
        const key = try host.heap.atoms.intern(host.heap.gpa, name);
        const val = object_indexed_value(host, src, i) orelse return error.OutOfMemory;
        target.set(host.heap, key, val) catch |e| {
            gc.drop(host.heap, val); // set failed before moving val in: release our ref
            return e;
        };
    }
}

/// Object.assign(target, ...sources): copy own enumerable props from each source into target
/// (later sources win), skipping null/undefined, and return target. An object source copies its
/// own keys; an array or string source copies its index properties (ToObject of the primitive);
/// a number/boolean/symbol source has no own enumerable property and is skipped. Values are
/// dup'd (target owns its copies).
fn object_assign(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.object)) return object_return_self(args);
    const target = args[0].as(Object);
    var si: u32 = 1;
    while (si < args.len) : (si += 1) {
        const src = args[si];
        if (src.is(.object)) {
            object_copy_into(host, target, src.as(Object)) catch return Value.undef;
        } else if (object_indexed_len(src) != null) {
            object_copy_indexed_into(host, target, src) catch return Value.undef;
        }
    }
    return object_return_self(args);
}

// Read each own property of the descriptor map `descs` as a property descriptor and define
// it on `target` (best-effort: only the data `value` is honored). For Object.create's second
// argument.
fn object_define_from(host: *Host, target: *Object, descs: *const Object) gc.Error!void {
    const n = descs.shape.prop_count;
    if (n == 0) return;
    assert(n <= limits.property_count_max);
    assert(descs.slots.len >= n);
    const value_atom = try host.heap.atoms.intern(host.heap.gpa, "value");
    const atoms = host.arena.alloc(u32, n) catch return error.OutOfMemory;
    _ = value.own_atoms(descs, atoms);
    for (atoms, 0..) |a, i| {
        const desc = descs.slots[i];
        const v = if (desc.is(.object)) desc.as(Object).get(value_atom) else Value.undef;
        gc.dup(v);
        target.set(host.heap, a, v) catch |e| {
            gc.drop(host.heap, v);
            return e;
        };
    }
}

/// Object.create(proto[, props]): a fresh object whose prototype is proto (an object or
/// null), with props applied as data descriptors best-effort. A non-object, non-null proto
/// yields undefined (the spec's TypeError, which this subset cannot throw from a native).
fn object_create(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const proto: ?*Object = if (args.len >= 1 and args[0].is(.object))
        args[0].as(Object)
    else if (args.len >= 1 and args[0].is(.nul))
        null
    else
        return Value.undef;
    const obj = value.new_object(host.heap) catch return Value.undef;
    // A Value-returning native cannot use errdefer (no error propagates out), so each
    // failure drops the half-built object explicitly.
    if (proto) |p| value.set_proto(host.heap, obj, p) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    if (args.len >= 2 and args[1].is(.object)) {
        object_define_from(host, obj, args[1].as(Object)) catch {
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        };
    }
    assert(obj.header.ref_count == 1);
    return Value.ref(obj);
}

/// Object.defineProperty(o, key, desc): store desc.value under key (a data property) and
/// return o. The attribute flags (writable/enumerable/configurable) and any get/set accessor
/// are ignored - not modelled. A descriptor without an own `value` leaves an existing key
/// untouched and creates a missing key as undefined.
fn object_define_property(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 3 or !args[0].is(.object) or !args[1].is(.string))
        return object_return_self(args);
    const obj = args[0].as(Object);
    assert(obj.slots.len >= obj.shape.prop_count);
    const key = host.heap.atoms.intern(host.heap.gpa, args[1].as(value.String).bytes) catch
        return Value.undef;
    const desc = args[2];
    const value_atom = host.heap.atoms.intern(host.heap.gpa, "value") catch return Value.undef;
    const has_value = desc.is(.object) and desc.as(Object).shape.find_slot(value_atom) != null;
    if (has_value) {
        const v = desc.as(Object).get(value_atom);
        gc.dup(v);
        obj.set(host.heap, key, v) catch {
            gc.drop(host.heap, v);
            return Value.undef;
        };
    } else if (obj.shape.find_slot(key) == null) {
        obj.set(host.heap, key, Value.undef) catch return Value.undef;
    }
    return object_return_self(args);
}

// A fresh data-property descriptor {value, writable, enumerable, configurable} for `v`. The
// three attribute flags are hard-coded true since attributes are not modelled. Returns ref 1;
// errdefer unwinds on any allocation failure (this helper returns an error union, unlike the
// Value-returning native that calls it).
fn object_descriptor_of(host: *Host, v: Value) gc.Error!Value {
    const desc = try value.new_object(host.heap);
    errdefer gc.drop(host.heap, Value.ref(desc));
    gc.dup(v); // the descriptor's `value` slot owns its own ref
    desc.set_named(host.heap, "value", v) catch |e| {
        gc.drop(host.heap, v); // set failed before moving v in: release our ref
        return e;
    };
    try desc.set_named(host.heap, "writable", Value.from_bool(true));
    try desc.set_named(host.heap, "enumerable", Value.from_bool(true));
    try desc.set_named(host.heap, "configurable", Value.from_bool(true));
    return Value.ref(desc);
}

/// Object.getOwnPropertyDescriptor(o, key): for an own data property, a fresh descriptor
/// {value, writable, enumerable, configurable} with the three flags hard-coded true (not
/// modelled); undefined when the key is not an own property.
fn object_get_own_descriptor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 2 or !args[0].is(.object) or !args[1].is(.string)) return Value.undef;
    const obj = args[0].as(Object);
    const key = host.heap.atoms.lookup(args[1].as(value.String).bytes) orelse return Value.undef;
    const slot = obj.shape.find_slot(key) orelse return Value.undef;
    assert(slot < obj.slots.len);
    return object_descriptor_of(host, obj.slots[slot]) catch Value.undef;
}

/// Object.getOwnPropertyDescriptors(o): a fresh object mapping each own key to its data
/// descriptor {value, writable, enumerable, configurable} (the three flags hard-coded true -
/// not modelled), mirroring the single getOwnPropertyDescriptor per key. A non-object yields a
/// fresh empty object.
fn object_get_own_descriptors(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or !args[0].is(.object)) {
        const empty = value.new_object(host.heap) catch return Value.undef;
        return Value.ref(empty);
    }
    const obj = args[0].as(Object);
    const out = value.new_object(host.heap) catch return Value.undef;
    const n = obj.shape.prop_count;
    if (n == 0) {
        assert(out.header.ref_count == 1);
        return Value.ref(out);
    }
    assert(n <= limits.property_count_max);
    assert(obj.slots.len >= n);
    const atoms = host.arena.alloc(u32, n) catch {
        gc.drop(host.heap, Value.ref(out));
        return Value.undef;
    };
    _ = value.own_atoms(obj, atoms);
    object_order_keys(host, atoms);
    for (atoms) |a| {
        const slot = obj.shape.find_slot(a).?;
        // A fresh descriptor (ref 1) whose ref transfers into `out`'s slot via set.
        const desc = object_descriptor_of(host, obj.slots[slot]) catch {
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
        out.set(host.heap, a, desc) catch {
            gc.drop(host.heap, desc);
            gc.drop(host.heap, Value.ref(out));
            return Value.undef;
        };
    }
    assert(out.header.ref_count == 1);
    return Value.ref(out);
}

/// Object.hasOwn(o, key): true iff `o` has `key` as an OWN property (the static form of
/// Object.prototype.hasOwnProperty). A non-object receiver or non-string key is false; the key
/// is looked up (not interned), since a never-seen key is a property of no object and an
/// adversarial computed key must not grow the atom table.
fn object_has_own_static(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 2 or !args[0].is(.object) or !args[1].is(.string))
        return Value.from_bool(false);
    const key = host.heap.atoms.lookup(args[1].as(value.String).bytes) orelse
        return Value.from_bool(false);
    return Value.from_bool(args[0].as(Object).shape.find_slot(key) != null);
}

/// Object.preventExtensions(o): mark `o` non-extensible so its set_prop add path rejects every
/// NEW key (existing keys still update), then return o. A non-object passes through unchanged.
fn object_prevent_extensions(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    if (args.len >= 1 and args[0].is(.object)) args[0].as(Object).extensible = false;
    return object_return_self(args);
}

/// Object.isExtensible(o): the object's extensible bit. A non-object is not extensible (false),
/// matching the spec's ES2015+ behaviour for a primitive argument.
fn object_is_extensible(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    const a = common.arg_at(args, 0);
    if (a.is(.array)) return Value.from_bool(true); // arrays carry no extensible bit here
    if (!a.is(.object)) return Value.from_bool(false);
    return Value.from_bool(a.as(Object).extensible);
}

/// Object.getOwnPropertySymbols(o): the own symbol-keyed property names of `o`. Property keys
/// are string atoms in this subset, so NO object ever carries a symbol key, and the answer is
/// always a fresh empty array (spec-correct here, not a stub). A non-object yields an empty
/// array too (the spec ToObject of a primitive likewise has no symbol keys).
fn object_get_own_symbols(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return object_empty_array(host.heap);
}

/// Object.seal(o) / Object.freeze(o): SetIntegrityLevel marks `o` non-extensible (rejecting new
/// keys) and would additionally clear every own property's configurable (seal) plus writable
/// (freeze) bit. Per-property attributes are not modelled here, so only the extensibility half
/// is enforced; the integrity-level reporting follows the same approximation (see isSealed).
/// Returns `o` unchanged for a non-object argument (the spec's pass-through since ES2015).
fn object_set_integrity(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    if (args.len >= 1 and args[0].is(.object)) args[0].as(Object).extensible = false;
    return object_return_self(args);
}

/// Object.isSealed(o) / Object.isFrozen(o): TestIntegrityLevel. A non-object is sealed and
/// frozen (true) - a primitive has no own properties to reconfigure. For an object: an
/// extensible object is never sealed/frozen; a non-extensible one is reported sealed/frozen iff
/// it carries NO own property (an empty non-extensible object is vacuously both). A non-empty
/// object cannot be reported reliably without per-property configurable/writable bits, which
/// this subset does not model, so it conservatively reports false there.
fn object_is_integrity(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    const a = common.arg_at(args, 0);
    if (a.is(.array)) return Value.from_bool(false); // an array stays extensible in this model
    if (!a.is(.object)) return Value.from_bool(true);
    const obj = a.as(Object);
    return Value.from_bool(!obj.extensible and obj.shape.prop_count == 0);
}

// SameValue(a, b): like `===`, except NaN equals NaN and +0 does NOT equal -0. Pure.
fn same_value(a: Value, b: Value) bool {
    if (a.is(.number) and b.is(.number)) {
        const x = a.as_number();
        const y = b.as_number();
        if (std.math.isNan(x) and std.math.isNan(y)) return true;
        // Distinguish +0 from -0 by sign bit (x == y is true for them, so guard on it).
        if (x == 0 and y == 0) return std.math.signbit(x) == std.math.signbit(y);
        return x == y;
    }
    return value.strict_equal(a, b);
}

/// Object.is(a, b): the SameValue comparison (=== plus NaN===NaN and +0!==-0).
fn object_is(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    return Value.from_bool(same_value(common.arg_at(args, 0), common.arg_at(args, 1)));
}

/// Object.fromEntries(entries): an object built from an array of [key, value] pairs. Each pair
/// is itself an array; its first element is coerced to a string key, its second is dup'd in as
/// the value (a missing element reads undefined). A non-array argument or non-array pair yields
/// undefined / is skipped (the spec iterates any iterable and throws on a non-object entry,
/// neither of which a Value-returning native can do in this subset).
fn object_from_entries(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or !args[0].is(.array)) return Value.undef;
    const entries = args[0].as(value.Array);
    const obj = value.new_object(host.heap) catch return Value.undef;
    for (entries.items) |pair| {
        if (!pair.is(.array)) continue; // a non-pair entry is skipped (spec: a TypeError)
        const p = pair.as(value.Array);
        const keyv = if (p.items.len >= 1) p.items[0] else Value.undef;
        const valv = if (p.items.len >= 2) p.items[1] else Value.undef;
        const name = value.to_string(host.arena, keyv) catch {
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        };
        const key = host.heap.atoms.intern(host.heap.gpa, name) catch {
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        };
        gc.dup(valv); // the object's slot owns its own ref; set transfers it in
        obj.set(host.heap, key, valv) catch {
            gc.drop(host.heap, valv);
            gc.drop(host.heap, Value.ref(obj));
            return Value.undef;
        };
    }
    assert(obj.header.ref_count == 1);
    return Value.ref(obj);
}

/// Object.defineProperties(o, descs): apply each own property of `descs` to `o` as a data
/// descriptor (only the `value` is honored - attributes are not modelled), then return o.
fn object_define_properties(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 2 or !args[0].is(.object)) return object_return_self(args);
    if (args[1].is(.object)) {
        object_define_from(host, args[0].as(Object), args[1].as(Object)) catch return Value.undef;
    }
    return object_return_self(args);
}

/// The callable `Object(x)` handler (ToObject): an object/array argument passes through (a new
/// owned ref), and everything else - undefined, null, or a primitive this subset cannot box -
/// yields a fresh empty object. Shared by `Object(x)` and `new Object(x)`.
fn js_object(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const a = common.arg_at(args, 0);
    if (a.is(.object) or a.is(.array)) {
        gc.dup(a); // the returned reference is owned by the caller
        return a;
    }
    const obj = value.new_object(host.heap) catch return Value.undef;
    return Value.ref(obj);
}

/// Builds the `Object` constructor object on the GC heap: the static reflection methods as
/// natives, plus a `prototype` property that IS the intrinsic Object.prototype (`proto`) and
/// the matching `prototype.constructor === Object` back-link. That back-link forms an
/// Object <-> prototype reference cycle the cycle collector reclaims at teardown.
pub fn build_object(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    // The reserved call/construct handlers make `Object(x)` and `new Object(x)` invocable
    // (both dispatch to ToObject); they read as no ordinary property since the lexer cannot
    // produce a leading-NUL key.
    try obj.set_named(heap, value.call_handler_key, Value.from_native(&js_object));
    try obj.set_named(heap, value.construct_handler_key, Value.from_native(&js_object));
    try obj.set_named(heap, "is", Value.from_native(&object_is));
    try obj.set_named(heap, "fromEntries", Value.from_native(&object_from_entries));
    try obj.set_named(heap, "defineProperties", Value.from_native(&object_define_properties));
    try obj.set_named(heap, "keys", Value.from_native(&object_keys));
    try obj.set_named(heap, "values", Value.from_native(&object_values));
    try obj.set_named(heap, "entries", Value.from_native(&object_entries));
    try obj.set_named(heap, "assign", Value.from_native(&object_assign));
    try obj.set_named(heap, "create", Value.from_native(&object_create));
    try obj.set_named(heap, "getPrototypeOf", Value.from_native(&object_get_proto));
    try obj.set_named(heap, "setPrototypeOf", Value.from_native(&object_set_proto));
    try obj.set_named(heap, "getOwnPropertyNames", Value.from_native(&object_get_own_names));
    try obj.set_named(heap, "defineProperty", Value.from_native(&object_define_property));
    try obj.set_named(
        heap,
        "getOwnPropertyDescriptor",
        Value.from_native(&object_get_own_descriptor),
    );
    try obj.set_named(
        heap,
        "getOwnPropertyDescriptors",
        Value.from_native(&object_get_own_descriptors),
    );
    try obj.set_named(heap, "hasOwn", Value.from_native(&object_has_own_static));
    try obj.set_named(heap, "preventExtensions", Value.from_native(&object_prevent_extensions));
    try obj.set_named(heap, "isExtensible", Value.from_native(&object_is_extensible));
    try obj.set_named(
        heap,
        "getOwnPropertySymbols",
        Value.from_native(&object_get_own_symbols),
    );
    try obj.set_named(heap, "seal", Value.from_native(&object_set_integrity));
    try obj.set_named(heap, "freeze", Value.from_native(&object_set_integrity));
    try obj.set_named(heap, "isSealed", Value.from_native(&object_is_integrity));
    try obj.set_named(heap, "isFrozen", Value.from_native(&object_is_integrity));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on the intrinsic
    obj.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto)); // the orphaned dup; obj's errdefer drops obj
        return e;
    };
    gc.dup(Value.ref(obj)); // the back-link's `constructor` slot owns a ref on Object
    proto.set_named(heap, "constructor", Value.ref(obj)) catch |e| {
        gc.drop(heap, Value.ref(obj));
        return e;
    };
    assert(obj.shape.prop_count == 25);
    return obj;
}

/// Installs the intrinsic `Object.prototype` into heap.kind_proto (which owns the ref). A
/// host that omits this registrar leaves the slot null, so object methods are DCE'd.
pub fn register_object_proto(heap: *gc.Heap) !void {
    host_iface.set_kind_proto(heap, .object, try build_object_proto(heap));
}

/// Registers the `Object` constructor global (keys/values/entries/assign/create/...). Its
/// `.prototype` IS the intrinsic Object.prototype, so register_object_proto must have run
/// first; this builds it if a host omitted it, keeping Object.prototype and `o`'s inherited
/// prototype one identity.
pub fn register_object(globals: *Globals, heap: *gc.Heap) !void {
    const slot = &heap.kind_proto[@intFromEnum(value.Kind.object)];
    if (slot.* == null) try register_object_proto(heap);
    const proto = slot.* orelse unreachable;
    const obj = try build_object(heap, proto);
    try host_iface.define_global(globals, heap, "Object", Value.ref(obj));
}

test "build_object frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must
    // unwind to no live user object, and on success the Object <-> prototype.constructor
    // cycle (rooted only through kind_proto) must be reclaimed by heap.deinit's collection -
    // every case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 200) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_object_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize); // the teardown must not hit the OOM
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        // The kind table owns the intrinsic proto's ref (as register_object wires it).
        heap.kind_proto[@intFromEnum(value.Kind.object)] = proto;
        const built = build_object(&heap, proto);
        // The build is over; let the teardown (kind_proto drop + cycle collection) allocate
        // freely. A leak from the build itself still trips heap.deinit's live_count assert.
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Object root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
    }
}

test "engine: the Object constructor global - reflection, prototype, and cycle teardown" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    var engine = try engine_mod.Engine.init(ta);
    defer engine.deinit(); // asserts the Object <-> prototype constructor cycle is reclaimed
    try engine_mod.register_std(&engine);
    // keys/values/entries enumerate own enumerable props in insertion order.
    try engine.run("JSON.stringify(Object.keys({a:1,b:2,c:3}));");
    const keys = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("[\"a\",\"b\",\"c\"]", keys);
    try engine.run("JSON.stringify(Object.values({a:1,b:2}));");
    try std.testing.expectEqualStrings("[1,2]", engine.completion().as(value.String).bytes);
    try engine.run("JSON.stringify(Object.entries({a:1,b:2}));");
    const entries = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("[[\"a\",1],[\"b\",2]]", entries);
    // assign copies own enumerable props left-to-right; later sources win.
    try engine.run("JSON.stringify(Object.assign({}, {a:1}, {a:9, b:2}));");
    const merged = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("{\"a\":9,\"b\":2}", merged);
    // create sets the prototype; getPrototypeOf reads it back by identity.
    try engine.run("var p = {tag: 7}; Object.getPrototypeOf(Object.create(p)) === p;");
    try std.testing.expect(engine.completion().as_bool());
    // a created object inherits through its prototype but reports only OWN keys.
    try engine.run("var pp = {inh: 1}; var ch = Object.create(pp); ch.own = 2; ch.inh;");
    try std.testing.expectEqual(@as(f64, 1), engine.completion().as_number());
    try engine.run("JSON.stringify(Object.keys(ch));");
    try std.testing.expectEqualStrings("[\"own\"]", engine.completion().as(value.String).bytes);
    // defineProperty stores the data value; getOwnPropertyDescriptor reads it back.
    try engine.run("var o = {}; Object.defineProperty(o, \"x\", {value: 42}); o.x;");
    try std.testing.expectEqual(@as(f64, 42), engine.completion().as_number());
    try engine.run("Object.getOwnPropertyDescriptor({a: 5}, \"a\").value;");
    try std.testing.expectEqual(@as(f64, 5), engine.completion().as_number());
    // a missing own property has no descriptor.
    try engine.run("Object.getOwnPropertyDescriptor({a: 5}, \"z\");");
    try std.testing.expect(engine.completion().is(.undef));
    // Object.prototype.constructor === Object (the back-link identity).
    try engine.run("Object.prototype.constructor === Object;");
    try std.testing.expect(engine.completion().as_bool());
    // setPrototypeOf re-roots but preserves the object's own slots.
    try engine.run("var s = {k: 3}; Object.setPrototypeOf(s, {m: 4}); s.k + s.m;");
    try std.testing.expectEqual(@as(f64, 7), engine.completion().as_number());
    // empty enumeration is an empty array, not undefined.
    try engine.run("JSON.stringify(Object.keys({}));");
    try std.testing.expectEqualStrings("[]", engine.completion().as(value.String).bytes);
}

test "engine: Object prototype methods, key ordering, symbols, and integrity" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    var engine = try engine_mod.Engine.init(ta);
    defer engine.deinit();
    try engine_mod.register_std(&engine);
    const S = struct {
        fn str(e: *engine_mod.Engine) []const u8 {
            return e.completion().as(value.String).bytes;
        }
    };
    // toString/toLocaleString report the builtin tag for the receiver (a plain object here;
    // the non-object tags need Function.prototype.call on a native, which this subset's native
    // values do not yet inherit, so they are exercised by the unit logic only).
    try engine.run("({}).toString();");
    try std.testing.expectEqualStrings("[object Object]", S.str(&engine));
    try engine.run("({}).toLocaleString();");
    try std.testing.expectEqualStrings("[object Object]", S.str(&engine));
    // isPrototypeOf walks the chain, including the intrinsic Object.prototype.
    try engine.run("var p = {}; var c = Object.create(p); p.isPrototypeOf(c);");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.prototype.isPrototypeOf({});");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("({}).isPrototypeOf({});");
    try std.testing.expect(!engine.completion().as_bool());
    // propertyIsEnumerable: own data properties are enumerable; absent keys are not.
    try engine.run("({a: 1}).propertyIsEnumerable('a');");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("({a: 1}).propertyIsEnumerable('z');");
    try std.testing.expect(!engine.completion().as_bool());
    // getOwnPropertySymbols is always empty (property keys are string atoms).
    try engine.run("Object.getOwnPropertySymbols({a: 1}).length;");
    try std.testing.expectEqual(@as(f64, 0), engine.completion().as_number());
    // Integrity on the extensibility model: empty + non-extensible reads sealed/frozen.
    try engine.run("Object.isExtensible(Object.seal({}));");
    try std.testing.expect(!engine.completion().as_bool());
    try engine.run("Object.isFrozen(Object.freeze({}));");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.isFrozen({});");
    try std.testing.expect(!engine.completion().as_bool());
    try engine.run("Object.isSealed(42);");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.isExtensible([]);");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.isFrozen([]);");
    try std.testing.expect(!engine.completion().as_bool());
    // Canonical key order: array-index keys ascending, then string keys in insertion order.
    try engine.run(
        "JSON.stringify(Object.keys(Object.fromEntries(" ++
            "[['2','a'],['0','b'],['10','c'],['1','d'],['x','e']])));",
    );
    try std.testing.expectEqualStrings("[\"0\",\"1\",\"2\",\"10\",\"x\"]", S.str(&engine));
    // Array and string receivers enumerate their indices.
    try engine.run("JSON.stringify(Object.keys([10, 20]));");
    try std.testing.expectEqualStrings("[\"0\",\"1\"]", S.str(&engine));
    try engine.run("JSON.stringify(Object.getOwnPropertyNames([10, 20]));");
    try std.testing.expectEqualStrings("[\"0\",\"1\",\"length\"]", S.str(&engine));
    try engine.run("JSON.stringify(Object.values('abc'));");
    try std.testing.expectEqualStrings("[\"a\",\"b\",\"c\"]", S.str(&engine));
    try engine.run("JSON.stringify(Object.entries('ab'));");
    try std.testing.expectEqualStrings("[[\"0\",\"a\"],[\"1\",\"b\"]]", S.str(&engine));
    // assign copies a string source's chars by index.
    try engine.run("JSON.stringify(Object.assign({}, 'xy'));");
    try std.testing.expectEqualStrings("{\"0\":\"x\",\"1\":\"y\"}", S.str(&engine));
    // getPrototypeOf reports each kind's intrinsic prototype (the ToObject wrapper proto).
    // (The String global is a bare coercion native with no reachable `.prototype` here, so the
    // string case is covered by the unit logic rather than an in-engine identity comparison.)
    try engine.run("Object.getPrototypeOf([]) === Array.prototype;");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("Object.getPrototypeOf(0) === Number.prototype;");
    try std.testing.expect(engine.completion().as_bool());
}
