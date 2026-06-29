//! The `WeakRef` global: the constructable `new WeakRef(target)` and WeakRef.prototype (deref). A
//! WeakRef instance is a plain object holding its target under a reserved leading-NUL key the lexer
//! cannot produce, with its prototype set to WeakRef.prototype. Opt-in, like Set/Map.
//!
//! A WeakRef target MUST be able to be held weakly (an object, in this subset); a primitive target
//! is the defining invariant violation and the constructor throws a TypeError (the spec's
//! CanBeHeldWeakly gate, which also rejects an absent argument).
//!
//! The backing is a STRONG reference (the reserved slot owns the target), so this models the API
//! surface and the throws, not true weakness: a real WeakRef would let the collector clear the
//! target and deref then yield undefined. GC-driven clearing needs collector integration and is
//! deferred, so deref always returns the live target. `WeakRef(...)` without `new` is rejected
//! (NotCallable) since the constructor carries no call handler - the same core gap Set/Map/Date
//! have.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const arg_at = common.arg_at;

// The target lives under this reserved key (a leading NUL the lexer cannot produce), like the Set/
// Map data slots. A real WeakRef always stores an object-like target here, never a primitive, so a
// non-object-like read of this slot means the receiver is not a WeakRef at all.
const wref_target_key = "\x00wref";

// CanBeHeldWeakly: whether `v` may be a WeakRef target - an object-like reference (object, array,
// function/closure, native), never a primitive (number/string/boolean/null/undefined/symbol). The
// defining WeakRef invariant; the constructor throws on a false here.
fn can_be_held_weakly(v: Value) bool {
    return value.is_object_like(v.kind());
}

// The target of a WeakRef instance, or a staged TypeError: the spec's RequireInternalSlot ([[Target]]
// in this subset), so WeakRef.prototype.deref on a non-WeakRef `this` (a primitive, a plain object,
// a Set, a Map, or WeakRef.prototype itself) is a TypeError. The slot only ever holds an object-like
// target, so a non-object-like read means the slot is absent.
fn target_or_throw(host: *Host, this: Value) ?Value {
    if (this.is(.object)) {
        const t = this.as(Object).get_named(&host.heap.atoms, wref_target_key);
        if (can_be_held_weakly(t)) return t;
    }
    host.throw_error(.type_error, "WeakRef.prototype.deref called on an incompatible receiver");
    return null;
}

// WeakRef.prototype.deref(): the target (always live in this strong-backed subset). The returned
// value is dup'd (owned by the caller); a non-WeakRef receiver throws a TypeError.
fn wref_deref(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const target = target_or_throw(host, this) orelse return Value.undef;
    gc.dup(target); // the returned target is owned by the caller
    return target;
}

// Re-root `obj` onto WeakRef.prototype, found via the registered global (set_proto dups it). A
// missing WeakRef global leaves the instance prototype-less; it still carries its target slot.
fn wref_instance_proto(host: *Host, obj: *Object) gc.Error!void {
    const ctor = host.global("WeakRef") orelse return;
    if (!ctor.is(.object)) return;
    const proto_v = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
    if (proto_v.is(.object)) try value.set_proto(host.heap, obj, proto_v.as(Object));
}

// `new WeakRef(target)`: a fresh instance holding `target` under the reserved slot, prototype set to
// WeakRef.prototype. A target that cannot be held weakly (or an absent argument) throws a TypeError.
fn js_weakref_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const target = arg_at(args, 0);
    if (!can_be_held_weakly(target)) {
        host.throw_error(.type_error, "WeakRef target must be an object");
        return Value.undef;
    }
    const obj = value.new_object(host.heap) catch return Value.undef;
    wref_instance_proto(host, obj) catch {
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    gc.dup(target); // the target slot owns its own ref on the target
    obj.set_named(host.heap, wref_target_key, target) catch {
        gc.drop(host.heap, target);
        gc.drop(host.heap, Value.ref(obj));
        return Value.undef;
    };
    return Value.ref(obj);
}

pub fn build_weakref_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "deref", Value.from_native(&wref_deref));
    assert(p.shape.prop_count == 1);
    return p;
}

/// Builds the `WeakRef` constructor object: the reserved construct handler (so `new WeakRef(...)`
/// builds an instance), a `prototype` property (WeakRef.prototype), and the
/// `prototype.constructor === WeakRef` back-link (a cycle the collector reclaims). NOT callable: no
/// call handler, so `WeakRef()` without `new` is rejected (NotCallable), as the spec's TypeError
/// approximation.
pub fn build_weakref(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&js_weakref_construct));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on WeakRef.prototype
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o)); // the back-link's `constructor` slot owns a ref on WeakRef
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    assert(o.shape.prop_count == 2);
    return o;
}

/// Registers the `WeakRef` global (the constructable surface and WeakRef.prototype). Opt-in, like
/// Set/Map.
pub fn register_weakref(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_weakref_proto(heap); // rc1; the WeakRef object's prototype slot dups it
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_weakref(heap, proto);
    try host_iface.define_global(globals, heap, "WeakRef", Value.ref(obj));
    gc.drop(heap, Value.ref(proto)); // the prototype slot holds its own dup; drop the builder ref
}

test "build_weakref frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object, and on success the WeakRef <-> prototype.constructor cycle (rooted
    // only through the dropped builder refs) must be reclaimed by heap.deinit's collection - every
    // case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 60) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_weakref_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_weakref(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the WeakRef root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "WeakRef: the constructor + deref match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Construction, deref identity (a strong-backed target is always live), the non-object-target
    // TypeError, and the incompatible-receiver TypeError. Each case ends in a string; both backends
    // must agree and the heap returns to baseline.
    const cases = [_][2][]const u8{
        .{ "String(typeof new WeakRef({}))", "object" },
        // deref returns the same target object (identity preserved across calls).
        .{ "var o={}; var r=new WeakRef(o); String(r.deref()===o)", "true" },
        .{ "var o={}; var r=new WeakRef(o); r.deref(); String(r.deref()===o)", "true" },
        // an array (an object) is a valid target.
        .{ "var a=[1]; var r=new WeakRef(a); String(r.deref()===a)", "true" },
        // a non-object target throws a TypeError, caught here.
        .{ "var e=0; try{new WeakRef(1);}catch(x){e=1;} String(e)", "1" },
        .{ "var e=0; try{new WeakRef('s');}catch(x){e=1;} String(e)", "1" },
        .{ "var e=0; try{new WeakRef(null);}catch(x){e=1;} String(e)", "1" },
        .{ "var e=0; try{new WeakRef();}catch(x){e=1;} String(e)", "1" }, // absent argument
        // deref on an incompatible receiver throws a TypeError, caught here.
        .{ "var e=0; try{WeakRef.prototype.deref.call(0);}catch(x){e=1;} String(e)", "1" },
        .{ "var e=0; try{WeakRef.prototype.deref.call({});}catch(x){e=1;} String(e)", "1" },
        .{ "String(WeakRef.prototype.constructor===WeakRef)", "true" },
        // deref reached generically via Function.prototype.call (explicit WeakRef this).
        .{ "var o={}; var r=new WeakRef(o); String(WeakRef.prototype.deref.call(r)===o)", "true" },
        // bind fixes the WeakRef receiver, so the bound method derefs it on a later bare call.
        .{ "var o={}; var r=new WeakRef(o); var d=r.deref.bind(r); String(d()===o)", "true" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
