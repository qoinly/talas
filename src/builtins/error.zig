//! The `Error` constructor and Error.prototype (name/message/toString), plus the standard
//! NativeError subclasses (TypeError/RangeError/SyntaxError/ReferenceError/EvalError/URIError).
//! Each is a callable+constructable host object (reserved call/construct handlers); an instance
//! is a plain object whose prototype is the type's prototype, with an own `message` set from the
//! first argument. A subclass prototype chains to Error.prototype (inheriting toString), and each
//! constructor has a `prototype.constructor` back-link. Opt-in, like Math.
//!
//! `e instanceof Error` is false: op_instanceof requires a closure right-hand side, so an object
//! constructor does not satisfy it (a core gap, shared with Object/Array/Date). The engine's
//! internal throw values are not these Error objects either (that mapping is core).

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

// An own-or-inherited property value (borrowed) of `obj`: own slot first, then the prototype
// chain. For reading the inherited name/message in toString.
fn get_in_chain(host: *Host, obj: *Object, name: []const u8) Value {
    const key = host.heap.atoms.lookup(name) orelse return Value.undef;
    if (obj.shape.find_slot(key)) |slot| {
        assert(slot < obj.slots.len);
        return obj.slots[slot];
    }
    if (value.object_proto_lookup(host.heap, obj, key)) |hit| {
        assert(hit.slot < hit.holder.slots.len);
        return hit.holder.slots[hit.slot];
    }
    return Value.undef;
}

// HasProperty(obj, name): does `obj` carry `name` as an own or inherited property? Distinct from
// get_in_chain, which cannot tell a present-but-undefined property from an absent one - the
// `cause` option must be honored even when its value is undefined (`{ cause: undefined }`).
fn has_in_chain(host: *Host, obj: *Object, name: []const u8) bool {
    const key = host.heap.atoms.lookup(name) orelse return false;
    if (obj.shape.find_slot(key) != null) return true;
    return value.object_proto_lookup(host.heap, obj, key) != null;
}

// OrdinaryToPrimitive on an OBJECT, re-entering its user valueOf/toString through the active VM
// (host.call_with_this), so an Error's name/message (or a constructor's message argument) coerces
// to spec. `hint` orders the probe; the first callable method whose result is a primitive wins
// (returned OWNED). Null when the coercion FAILS (a method threw - the native channel stays set and
// re-raises when this native returns; or neither method yielded a primitive - a staged TypeError;
// or OOM). `v` MUST be an object.
fn to_primitive(host: *Host, v: Value, hint: value.ToPrimitiveHint) ?Value {
    assert(v.is(.object));
    const obj = v.as(Object);
    for (value.to_primitive_methods(hint)) |name| {
        const key = host.heap.atoms.intern(host.heap.gpa, name) catch return null;
        const method = value.get_method(host.heap, obj, key);
        if (!value.is_callable(method, &host.heap.atoms)) continue;
        const r = host.call_with_this(method, v, &.{}) catch {
            if (host.pending_error.is(.undef))
                host.throw_error(.type_error, "Cannot convert object to primitive value");
            return null;
        };
        if (value.is_primitive(r)) return r; // owned
        gc.drop(host.heap, r); // an object result: try the next probe method
    }
    host.throw_error(.type_error, "Cannot convert object to primitive value");
    return null;
}

// ToString on a value the spec coerces with ToString (the Error message, the toString name/message):
// a symbol is the spec's TypeError; an object re-enters its user toString/valueOf via
// ToPrimitive(string); any other value coerces into arena scratch. Returns null on a thrown / staged
// coercion (the caller propagates its default and the VM re-raises) or on OOM. The bytes are arena
// scratch - copy them onto the heap before the next coercion can reset the arena.
fn coerce_to_string(host: *Host, v: Value) ?[]const u8 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    if (!v.is(.object)) return value.to_string(host.arena, v) catch null;
    const prim = to_primitive(host, v, .string) orelse return null;
    defer gc.drop(host.heap, prim); // owned primitive: released once the bytes are copied out
    if (prim.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return null;
    }
    const s = value.to_string(host.arena, prim) catch return null;
    // `s` borrows prim's String bytes when prim is a string; copy them before the deferred drop.
    return if (prim.is(.string)) (host.arena.dupe(u8, s) catch null) else s;
}

// Error.prototype.toString: "name", "message", or "name: message" (name defaults to "Error",
// message to ""). name and message are read through the prototype chain and run through ToString
// (which throws a TypeError on a symbol or an un-coercible object).
fn error_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) {
        host.throw_error(.type_error, "Error.prototype.toString called on non-object");
        return Value.undef;
    }
    const obj = this.as(Object);
    const name_v = get_in_chain(host, obj, "name");
    const msg_v = get_in_chain(host, obj, "message");
    const name = if (name_v.is(.undef)) "Error" else coerce_to_string(host, name_v) orelse
        return Value.undef;
    const msg = if (msg_v.is(.undef)) "" else coerce_to_string(host, msg_v) orelse
        return Value.undef;
    const text = if (msg.len == 0)
        name
    else if (name.len == 0)
        msg
    else
        std.fmt.allocPrint(host.arena, "{s}: {s}", .{ name, msg }) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Set an own `key` on `obj` to a fresh heap String of `text`, transferring the string's ref into
// the slot. On any failure the string is dropped; `obj` is the caller's to unwind.
fn set_own_string(host: *Host, obj: *Object, key: []const u8, text: []const u8) gc.Error!void {
    const s = try value.new_string(host.heap, text);
    obj.set_named(host.heap, key, Value.ref(s)) catch |e| {
        gc.drop(host.heap, Value.ref(s));
        return e;
    };
}

// Build an error instance: a fresh object whose prototype is `<type_name>.prototype` (found via
// the registered global; set_proto dups it), an own `message` when the first argument is defined,
// an own `cause` when the options argument (args[1]) carries one, and an own `stack` string. A
// single errdefer unwinds the partial instance on any failure. Shared by every type's handler.
fn build_instance(host: *Host, type_name: []const u8, args: []const Value) gc.Error!?*Object {
    assert(args.len <= limits.call_args_max);
    const obj = try value.new_object(host.heap);
    errdefer gc.drop(host.heap, Value.ref(obj));
    if (host.global(type_name)) |ctor| {
        if (ctor.is(.object)) {
            const proto_v = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
            if (proto_v.is(.object)) try value.set_proto(host.heap, obj, proto_v.as(Object));
        }
    }
    const a = arg_at(args, 0);
    if (!a.is(.undef)) {
        // ToString(message) - a symbol or an un-coercible object is the spec's TypeError; on a
        // staged throw, drop the partial instance (errdefer fires only on an error return, not this
        // normal null return) and report it so the VM re-raises the staged error.
        const msg = coerce_to_string(host, a) orelse {
            gc.drop(host.heap, Value.ref(obj));
            return null;
        };
        try set_own_string(host, obj, "message", msg);
    }
    // The `cause` option (`new Error(msg, { cause })`): honored when args[1] is an object that
    // HAS a `cause` property, even if its value is undefined. The value is moved into the slot.
    const opts = arg_at(args, 1);
    if (opts.is(.object) and has_in_chain(host, opts.as(Object), "cause")) {
        const cause = get_in_chain(host, opts.as(Object), "cause");
        gc.dup(cause); // the slot owns its own ref on the cause value
        obj.set_named(host.heap, "cause", cause) catch |e| {
            gc.drop(host.heap, cause);
            return e;
        };
    }
    // An own `stack` string (the spec leaves its content implementation-defined): the instance's
    // header line, matching toString, so `typeof e.stack === "string"` and it leads with the name.
    const name_v = get_in_chain(host, obj, "name");
    const msg_v = get_in_chain(host, obj, "message");
    const nm = if (name_v.is(.undef)) "Error" else try value.to_string(host.arena, name_v);
    const ms = if (msg_v.is(.undef)) "" else try value.to_string(host.arena, msg_v);
    const stack = if (ms.len == 0)
        nm
    else
        try std.fmt.allocPrint(host.arena, "{s}: {s}", .{ nm, ms });
    try set_own_string(host, obj, "stack", stack);
    return obj;
}

fn make_error(host: *Host, type_name: []const u8, args: []const Value) Value {
    const obj = (build_instance(host, type_name, args) catch return Value.undef) orelse
        return Value.undef; // a staged coercion throw: the VM re-raises on return
    assert(obj.header.ref_count == 1); // the fresh instance carries exactly the returned ref
    return Value.ref(obj);
}

// One call/construct handler per type: a distinct native is needed so make_error can recover the
// type's prototype (the handler carries no other identity).
fn error_ctor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_error(@ptrCast(@alignCast(ctx)), "Error", args);
}
fn type_error_ctor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_error(@ptrCast(@alignCast(ctx)), "TypeError", args);
}
fn range_error_ctor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_error(@ptrCast(@alignCast(ctx)), "RangeError", args);
}
fn syntax_error_ctor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_error(@ptrCast(@alignCast(ctx)), "SyntaxError", args);
}
fn reference_error_ctor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_error(@ptrCast(@alignCast(ctx)), "ReferenceError", args);
}
fn eval_error_ctor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_error(@ptrCast(@alignCast(ctx)), "EvalError", args);
}
fn uri_error_ctor(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_error(@ptrCast(@alignCast(ctx)), "URIError", args);
}

// Build a type's prototype: own `name` and `message` ("" ), and - on the base Error.prototype
// only (parent == null) - `toString`, which the subclass prototypes inherit through `parent`.
fn build_error_proto(heap: *gc.Heap, name: []const u8, parent: ?*Object) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    if (parent) |par| try value.set_proto(heap, p, par); // chain a subclass to Error.prototype
    const name_s = try value.new_string(heap, name);
    p.set_named(heap, "name", Value.ref(name_s)) catch |e| {
        gc.drop(heap, Value.ref(name_s));
        return e;
    };
    const msg_s = try value.new_string(heap, "");
    p.set_named(heap, "message", Value.ref(msg_s)) catch |e| {
        gc.drop(heap, Value.ref(msg_s));
        return e;
    };
    if (parent == null) try p.set_named(heap, "toString", Value.from_native(&error_to_string));
    // The base prototype owns name + message + toString; a subclass owns only name + message.
    assert(p.shape.prop_count == if (parent == null) @as(u32, 3) else 2);
    return p;
}

// Build a type's constructor object: the reserved call/construct handlers, an own `name`, a
// `prototype` property (a dup of `proto`), and the `prototype.constructor` back-link (a cycle the
// collector reclaims).
fn build_error_ctor(
    heap: *gc.Heap,
    handler: value.NativeFn,
    proto: *Object,
    name: []const u8,
) gc.Error!*Object {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    try obj.set_named(heap, value.call_handler_key, Value.from_native(handler));
    try obj.set_named(heap, value.construct_handler_key, Value.from_native(handler));
    const name_s = try value.new_string(heap, name);
    obj.set_named(heap, "name", Value.ref(name_s)) catch |e| {
        gc.drop(heap, Value.ref(name_s));
        return e;
    };
    // Every Error constructor reports `length` 1 (it declares the single `message` parameter).
    try obj.set_named(heap, "length", Value.num(1));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns a ref on proto
    obj.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(obj)); // the back-link's `constructor` slot owns a ref on obj
    proto.set_named(heap, "constructor", Value.ref(obj)) catch |e| {
        gc.drop(heap, Value.ref(obj));
        return e;
    };
    // call/construct handlers + name + length + prototype (constructor lives on proto, not here).
    assert(obj.shape.prop_count == 5);
    return obj;
}

// Build the constructor for one error class (dup'ing `proto` for its prototype slot) and bind it
// as a global (which consumes the constructor's ref). Returns the constructor object, borrowed -
// the global keeps the live reference - so a subclass can chain its [[Prototype]] to it.
fn define_error_class(
    globals: *Globals,
    heap: *gc.Heap,
    name: []const u8,
    handler: value.NativeFn,
    proto: *Object,
) !*Object {
    const obj = try build_error_ctor(heap, handler, proto, name);
    try host_iface.define_global(globals, heap, name, Value.ref(obj));
    return obj;
}

const Subclass = struct { name: []const u8, handler: value.NativeFn };
const subclasses = [_]Subclass{
    .{ .name = "TypeError", .handler = &type_error_ctor },
    .{ .name = "RangeError", .handler = &range_error_ctor },
    .{ .name = "SyntaxError", .handler = &syntax_error_ctor },
    .{ .name = "ReferenceError", .handler = &reference_error_ctor },
    .{ .name = "EvalError", .handler = &eval_error_ctor },
    .{ .name = "URIError", .handler = &uri_error_ctor },
};

/// Registers `Error` and the six NativeError subclasses as global constructors. Each subclass
/// prototype chains to Error.prototype. Opt-in, like Math.
pub fn register_error(globals: *Globals, heap: *gc.Heap) !void {
    const error_proto = try build_error_proto(heap, "Error", null); // rc1 builder ref
    // Covers every fallible step; the Error constructor's prototype slot holds an independent dup,
    // so dropping this builder ref once (below, or on error here) never double-frees.
    errdefer gc.drop(heap, Value.ref(error_proto));
    // The Error constructor is alive via its global; a subclass constructor chains its
    // [[Prototype]] to it so `Object.getPrototypeOf(TypeError) === Error`.
    const error_ctor_obj = try define_error_class(globals, heap, "Error", &error_ctor, error_proto);
    inline for (subclasses) |sub| {
        // The subclass prototype chains to Error.prototype.
        const sub_proto = try build_error_proto(heap, sub.name, error_proto);
        // The class's prototype slot dups sub_proto, so its builder ref drops at iteration end on
        // both success and a define failure.
        defer gc.drop(heap, Value.ref(sub_proto));
        const sub_ctor = try define_error_class(globals, heap, sub.name, sub.handler, sub_proto);
        // A constructor inherits the constructor it subclasses; best-effort (an OOM here just
        // leaves the default [[Prototype]], never a leak - set_proto unwinds itself on failure).
        value.set_proto(heap, sub_ctor, error_ctor_obj) catch {};
    }
    // Drop the Error.prototype builder ref; the Error constructor's prototype slot kept a dup.
    gc.drop(heap, Value.ref(error_proto));
}

test "build_error_ctor frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the base Error proto+ctor build. Each partial
    // build must unwind to no live user object, and on success the Error <-> prototype.constructor
    // cycle (rooted only through the dropped builder refs) is reclaimed by heap.deinit's
    // collection - the leak oracle (heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 96) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_error_proto(&heap, "Error", null) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_error_ctor(&heap, &error_ctor, proto, "Error");
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the ctor root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}

test "build_error subclass proto+ctor frees every partial allocation under OOM" {
    // Sweep injected OOM across a SUBCLASS build (a prototype chained to a base Error.prototype
    // via set_proto, plus its constructor). The base is built failure-free first so the subclass
    // has a parent; the injected failure then sweeps the subclass path. Each partial build unwinds
    // to no live user object, and the surviving cycles are reclaimed by heap.deinit's collection.
    var fail_index: usize = 0;
    while (fail_index < 96) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = std.math.maxInt(usize) },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const base = build_error_proto(&heap, "Error", null) catch unreachable;
        failing.fail_index = fail_index; // inject failure only into the subclass build below
        const sub_proto = build_error_proto(&heap, "TypeError", base) catch {
            failing.fail_index = std.math.maxInt(usize);
            gc.drop(&heap, Value.ref(base));
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_error_ctor(&heap, &type_error_ctor, sub_proto, "TypeError");
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj));
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(sub_proto));
        gc.drop(&heap, Value.ref(base)); // the collector reclaims any surviving cycle at deinit
    }
}

test "Error: the constructor + subclass battery matches the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // new Error / new TypeError(...) build instances with an own message and an inherited name;
    // toString joins them; subclass prototypes chain to Error.prototype. Every case ends in a
    // string; both backends must agree and the heap returns to baseline.
    const cases = [_][2][]const u8{
        .{ "new Error(\"boom\").message", "boom" },
        .{ "new Error(\"boom\").name", "Error" }, // inherited from Error.prototype
        .{ "new Error(\"boom\").toString()", "Error: boom" },
        .{ "new Error().message", "" }, // no argument -> inherited empty message
        .{ "new Error().toString()", "Error" },
        .{ "new TypeError(\"x\").name", "TypeError" },
        .{ "new TypeError(\"x\").toString()", "TypeError: x" },
        .{ "new RangeError(\"y\").message", "y" },
        .{ "new ReferenceError(\"r\").toString()", "ReferenceError: r" },
        .{ "new SyntaxError(\"s\").toString()", "SyntaxError: s" },
        .{ "new EvalError(\"e\").name", "EvalError" },
        .{ "new URIError(\"u\").name", "URIError" },
        .{ "TypeError(\"z\").message", "z" }, // callable without new
        .{ "Error.prototype.name", "Error" },
        .{ "TypeError.prototype.name", "TypeError" },
        .{ "String(typeof new TypeError())", "object" },
        // the subclass prototype chains to Error.prototype.
        .{ "String(Object.getPrototypeOf(TypeError.prototype) === Error.prototype)", "true" },
        // a subclass constructor inherits from the Error constructor.
        .{ "String(Object.getPrototypeOf(TypeError) === Error)", "true" },
        .{ "String(Object.getPrototypeOf(RangeError) === Error)", "true" },
        .{ "String(Object.getPrototypeOf(URIError) === Error)", "true" },
        // every constructor reports length 1 (the declared `message` parameter).
        .{ "String(Error.length)", "1" },
        .{ "String(SyntaxError.length)", "1" },
        // the `cause` option installs an own `cause` property.
        .{ "String(new Error(\"m\", {cause: 42}).cause)", "42" },
        .{ "String(new TypeError(\"t\", {cause: \"why\"}).cause)", "why" },
        // an own `stack` string, leading with the toString header line.
        .{ "typeof new Error(\"boom\").stack", "string" },
        .{ "new Error(\"boom\").stack", "Error: boom" },
        .{ "new RangeError().stack", "RangeError" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
