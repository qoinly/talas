//! The `JSON` namespace global (JSON.stringify / JSON.parse). A native namespace object
//! like Math, delegating to the audited json.zig serializer/parser. Opt-in.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const json = @import("../json.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

/// JSON.stringify(x): the JSON text of x as a fresh heap string. A top-level undefined or
/// function has no JSON form and yields undefined (NOT a string), matching the spec; every
/// other value serializes via json.stringify (arena bytes, no retained reference).
pub fn json_stringify(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const v: Value = if (args.len > 0) args[0] else Value.undef;
    if (v.is(.undef) or v.is(.native) or v.is(.closure)) return Value.undef;
    const text = json.stringify(host.arena, &host.heap.atoms, v) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

/// JSON.parse(s): the value tree of the JSON text s, via the audited json.parse. A non-string
/// argument or malformed text yields undefined.
pub fn json_parse(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    if (args.len < 1 or !args[0].is(.string)) return Value.undef;
    return json.parse(host.heap, host.arena, args[0].as(value.String).bytes) catch Value.undef;
}

/// Builds the `JSON` namespace object (stringify/parse) on the GC heap, like Math: native
/// functions under named properties, no prototype model.
pub fn build_json(heap: *gc.Heap) gc.Error!*Object {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    try obj.set_named(heap, "stringify", Value.from_native(&json_stringify));
    try obj.set_named(heap, "parse", Value.from_native(&json_parse));
    assert(obj.shape.prop_count == 2);
    return obj;
}

/// Registers the `JSON` namespace global - a native namespace object like Math: opt-in, so
/// a host pays for it only when it asks.
pub fn register_json(globals: *Globals, heap: *gc.Heap) !void {
    const json_obj = try build_json(heap);
    try host_iface.define_global(globals, heap, "JSON", Value.ref(json_obj));
}
