//! The `Boolean` global: the callable `Boolean(x)` ToBoolean coercion, the constructable
//! `new Boolean(x)` wrapper object, and the intrinsic `Boolean.prototype` (toString/valueOf),
//! wired into heap.kind_proto so a primitive boolean resolves its methods. Opt-in, like Math.
//!
//! `Boolean(x)` returns the primitive boolean ToBoolean(x); `new Boolean(x)` builds a wrapper
//! object whose reserved data slot boxes that primitive (this_boolean unboxes it), so a
//! Boolean.prototype method works on a primitive receiver, on a `new Boolean(x)` wrapper, and on
//! Boolean.prototype itself (which boxes false). Structurally like the Number namespace.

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

const arg_at = common.arg_at;

// The reserved own key (leading NUL, unreachable from any lexer identifier) under which a Boolean
// wrapper object (`new Boolean(x)`, and Boolean.prototype itself) stores its boxed [[BooleanData]].
const boolean_data_key = "\x00boolean_data";

// thisBooleanValue: a primitive boolean is itself; a Boolean wrapper object (or Boolean.prototype)
// unboxes its reserved data slot; anything else has no boolean value (null). The prototype methods
// coerce through this so they work on a primitive receiver AND on a `new Boolean(x)` wrapper.
fn this_boolean(host: *Host, this: Value) ?bool {
    if (this.is(.boolean)) return this.as_bool();
    if (this.is(.object)) {
        const v = this.as(Object).get_named(&host.heap.atoms, boolean_data_key);
        if (v.is(.boolean)) return v.as_bool();
    }
    return null;
}

// thisBooleanValue or a staged TypeError: a Boolean.prototype method requires a Boolean receiver
// (a primitive or a `new Boolean(x)` wrapper); a foreign `this` is a TypeError in the spec, now
// raised natively. The caller threads the null through `orelse return Value.undef`.
fn this_boolean_or_throw(host: *Host, this: Value) ?bool {
    return this_boolean(host, this) orelse {
        host.throw_error(.type_error, "Boolean.prototype method called on a non-boolean");
        return null;
    };
}

// Boolean.prototype.toString: "true" / "false" for a boolean receiver (primitive or wrapper). A
// non-boolean receiver is a TypeError (now raised natively).
fn boolean_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const b = this_boolean_or_throw(host, this) orelse return Value.undef;
    const text: []const u8 = if (b) "true" else "false";
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Boolean.prototype.valueOf: the primitive boolean of the receiver (a primitive returns itself; a
// wrapper unboxes its data slot). A non-boolean receiver is a TypeError (now raised natively).
fn boolean_value_of(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const b = this_boolean_or_throw(host, this) orelse return Value.undef;
    return Value.from_bool(b);
}

// The `Boolean` global called as a plain function: Boolean(x) coerces x to a primitive boolean
// through ToBoolean; with no argument it is false. A boolean is an immediate (no refcount).
fn js_boolean(_: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    return Value.from_bool(arg_at(args, 0).is_truthy());
}

// new Boolean(x): a Boolean wrapper object whose prototype is Boolean.prototype and whose reserved
// data slot boxes ToBoolean(x) (false with no argument). this_boolean unboxes it, so a
// Boolean.prototype method called on the wrapper sees the boxed primitive.
fn boolean_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const heap = host.heap;
    const b = if (args.len == 0) false else args[0].is_truthy();
    const obj = value.new_object(heap) catch return Value.undef; // ref 1, returned to the VM
    if (heap.kind_proto[@intFromEnum(value.Kind.boolean)]) |p| {
        value.set_proto(heap, obj, p) catch {
            gc.drop(heap, Value.ref(obj));
            return Value.undef;
        };
    }
    obj.set_named(heap, boolean_data_key, Value.from_bool(b)) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    return Value.ref(obj);
}

fn register_boolean_proto_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&boolean_to_string, "toString", 0);
    try heap.register_native_meta(&boolean_value_of, "valueOf", 0);
}

pub fn build_boolean_proto(heap: *gc.Heap) gc.Error!*Object {
    try register_boolean_proto_meta(heap);
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "toString", Value.from_native(&boolean_to_string));
    try p.set_named(heap, "valueOf", Value.from_native(&boolean_value_of));
    // Boolean.prototype is itself a Boolean exotic with [[BooleanData]] false, so a bare
    // Boolean.prototype.toString() / valueOf() resolves through this_boolean to "false" / false.
    try p.set_named(heap, boolean_data_key, Value.from_bool(false));
    assert(p.shape.prop_count == 3);
    return p;
}

fn define_ctor_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

fn define_boolean_ctor_data(heap: *gc.Heap, obj: *Object) gc.Error!void {
    try define_ctor_data(heap, obj, "length", Value.num(1));
    const name = try value.new_string(heap, "Boolean");
    define_ctor_data(heap, obj, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
}

// Builds the `Boolean` namespace object: the reserved call/construct handlers (so `Boolean(x)`
// is a ToBoolean coercion and `new Boolean(x)` a wrapper object), the constructor arity, a
// `prototype` link to `proto` (dup'd - kind_proto owns the other ref), and the
// `prototype.constructor` back-link (a cycle the collector reclaims). Like the Number namespace.
pub fn build_boolean(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&js_boolean));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&boolean_construct));
    try define_boolean_ctor_data(heap, o);
    gc.dup(Value.ref(proto)); // the `prototype` slot owns its own ref
    o.set_named(heap, "prototype", Value.ref(proto)) catch |err| {
        gc.drop(heap, Value.ref(proto)); // set keeps the caller's ref on its error path
        return err;
    };
    // Boolean.prototype.constructor === Boolean: the back-link completes the constructor/prototype
    // cycle (the collector reclaims it; both ends are rooted only via the globals + kind_proto).
    gc.dup(Value.ref(o)); // the `constructor` slot owns its own ref on the Boolean object
    proto.set_named(heap, "constructor", Value.ref(o)) catch |err| {
        gc.drop(heap, Value.ref(o));
        return err;
    };
    assert(o.shape.prop_count == 5);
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

test "build_boolean frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object, and on success the Boolean <-> prototype.constructor cycle (rooted
    // only through the dropped builder refs) must be reclaimed by heap.deinit's collection - every
    // case is the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 40) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_boolean_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_boolean(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Boolean root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "Boolean: the callable/constructable/prototype battery matches the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Boolean.prototype.toString/valueOf reached through the primitive-boolean get_prop dispatch
    // AND through wrapper receivers, the `Boolean(x)` ToBoolean coercion, the `new Boolean(x)`
    // wrapper, generic receivers via call, and the constructor back-link. Every case ends in a
    // string; both backends must agree byte-for-byte and the heap returns to the baseline.
    const cases = [_][2][]const u8{
        .{ "(true).toString()", "true" },
        .{ "(false).toString()", "false" },
        .{ "String((true).valueOf())", "true" },
        .{ "String((false).valueOf())", "false" },
        .{ "String(typeof Boolean.prototype)", "object" },
        .{ "String(typeof Boolean.prototype.toString)", "function" },
        // a missing property on a primitive boolean reads undefined (not a TypeError).
        .{ "String((true).nope)", "undefined" },
        // Boolean(x) as a plain function: ToBoolean coercion; no argument is false.
        .{ "String(Boolean(1))", "true" },
        .{ "String(Boolean(0))", "false" },
        .{ "String(Boolean(\"\"))", "false" },
        .{ "String(Boolean(\"x\"))", "true" },
        .{ "String(Boolean())", "false" },
        .{ "String(Boolean(null))", "false" },
        .{ "String(Boolean(undefined))", "false" },
        .{ "String(Boolean({}))", "true" },
        .{ "typeof Boolean(1)", "boolean" }, // the coercion yields a primitive
        // new Boolean(x): a wrapper object whose methods unbox the boxed [[BooleanData]].
        .{ "String(typeof new Boolean())", "object" }, // a wrapper is an object
        .{ "new Boolean().toString()", "false" },
        .{ "new Boolean(1).toString()", "true" },
        .{ "new Boolean(0).toString()", "false" },
        .{ "String(new Boolean(1).valueOf())", "true" },
        .{ "String(new Boolean(0).valueOf())", "false" },
        .{ "String(new Boolean({}).valueOf())", "true" },
        // Boolean.prototype is itself a Boolean exotic boxing false.
        .{ "Boolean.prototype.toString()", "false" },
        .{ "String(Boolean.prototype.valueOf())", "false" },
        // generic receivers reached through Function.prototype.call on the native methods.
        .{ "Boolean.prototype.toString.call(true)", "true" },
        .{ "Boolean.prototype.toString.call(false)", "false" },
        .{ "String(Boolean.prototype.valueOf.call(true))", "true" },
        // the constructor back-link, both directly and through the proto chain.
        .{ "String(Boolean.prototype.constructor === Boolean)", "true" },
        .{ "String(new Boolean(true).constructor === Boolean)", "true" },
        .{ "String((true).constructor === Boolean)", "true" },
        .{ "String(Boolean.length)", "1" }, // the constructor's arity
        .{ "Boolean.name", "Boolean" },
        .{ "String(Object.getPrototypeOf(Boolean)===Function.prototype)", "true" },
        // a prototype method on a non-Boolean `this` is a catchable TypeError.
        .{
            "var r=''; try { Boolean.prototype.toString.call({}) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Boolean.prototype.valueOf.call(5) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=false; try { Boolean.prototype.valueOf.call(\"x\") }" ++
                " catch(e){ r = e instanceof TypeError } String(r)",
            "true",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Boolean native metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "Boolean.prototype.toString.name + ':' +" ++
                " String(Boolean.prototype.toString.length)",
            "toString:0",
        },
        .{
            "Boolean.prototype.valueOf.name + ':' +" ++
                " String(Boolean.prototype.valueOf.length)",
            "valueOf:0",
        },
        .{
            "var d=Object.getOwnPropertyDescriptor(Boolean.prototype.valueOf,'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+ " ++
                "String(d.configurable)",
            "0:false:false:true",
        },
        .{
            "delete Boolean.prototype.toString.length;" ++
                "Boolean.prototype.toString.length='x';" ++
                "String(Boolean.prototype.toString.length)+':'+ " ++
                "String(Object.keys(Boolean.prototype.toString))",
            "x:length",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
