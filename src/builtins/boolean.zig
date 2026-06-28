//! The `Boolean` global (a namespace object that carries only `prototype` - Boolean has no
//! static methods) and the intrinsic `Boolean.prototype` (toString/valueOf), wired into
//! heap.kind_proto so a primitive boolean resolves its methods. Opt-in, like Math.
//!
//! NOT callable: a callable object that also carries properties is not modelled, so the
//! Boolean(x) coercion call is not provided - only the prototype surface.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

// Boolean.prototype.toString: "true" / "false" for a boolean receiver. A non-boolean is
// undefined (a TypeError in the spec, which a native cannot throw).
fn boolean_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.boolean)) return Value.undef;
    const text: []const u8 = if (this.as_bool()) "true" else "false";
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Boolean.prototype.valueOf: the primitive boolean receiver itself (an immediate, so there
// is no refcount to balance).
fn boolean_value_of(_: *anyopaque, this: Value, _: []const Value) Value {
    if (!this.is(.boolean)) return Value.undef;
    return this;
}

pub fn build_boolean_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "toString", Value.from_native(&boolean_to_string));
    try p.set_named(heap, "valueOf", Value.from_native(&boolean_value_of));
    assert(p.shape.prop_count == 2);
    return p;
}

// Builds the `Boolean` namespace object. It carries only `prototype` (Boolean has no static
// methods), dup'ing proto for its slot - the kind_proto table owns the other ref.
pub fn build_boolean(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns its own ref
    o.set_named(heap, "prototype", Value.ref(proto)) catch |err| {
        gc.drop(heap, Value.ref(proto)); // set keeps the caller's ref on its error path
        return err;
    };
    assert(o.shape.prop_count == 1);
    return o;
}

/// Registers the `Boolean` global plus Boolean.prototype (wired into kind_proto so a
/// primitive boolean resolves its methods). Opt-in, like Math.
pub fn register_boolean(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_boolean_proto(heap); // rc1; kind_proto takes this ref at the end
    // Covers every fallible step below; set_kind_proto consumes the ref last and infallibly,
    // so this never fires on success. boolean_obj keeps its own dup of proto alive.
    errdefer gc.drop(heap, Value.ref(proto));
    const boolean_obj = try build_boolean(heap, proto);
    try host_iface.define_global(globals, heap, "Boolean", Value.ref(boolean_obj));
    host_iface.set_kind_proto(heap, .boolean, proto);
}
