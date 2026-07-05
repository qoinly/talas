//! The intrinsic `Function.prototype` (call/apply/bind/toString), wired into heap.kind_proto for
//! both the closure and the native kinds so a script closure AND a bare host native resolve these
//! methods through the function-prototype fall-through both VMs share, plus a minimal non-callable
//! `Function` namespace object carrying that prototype.
//!
//! call/apply re-enter the active backend through host.call_with_this - the explicit-this
//! re-entry sibling of host.call_value - threading the script-supplied thisArg into the
//! callee's frame. bind returns a BOUND FUNCTION represented WITHOUT a new value-kind: a
//! plain callable Object (the call_handler bridge makes any object invocable) carrying the
//! {target, boundThis, boundArgs} in reserved own slots. Its slots are ordinary property
//! values, so the GC object-children walk reclaims them with no new collector arm.
//!
//! A callback that THROWS surfaces as a call_with_this error; a Value-returning native cannot
//! re-raise it in this subset (the thrown value was already released at the re-entry boundary),
//! so call/apply/the bound dispatch return undefined - identical on both backends.
//!
//! A bound function is callable but not constructable (`new boundF()` does not route to the
//! target's construct path). It DOES carry the two derived own slots the spec mandates: a
//! `length` of max(0, targetLength - boundArgsCount) and a `name` of "bound " ++ targetName.
//! These are plain own slots (this subset does not model their non-enumerable descriptor), and
//! a bare native target reports length 0 / name "" (it has no per-native arity or name), so a
//! native's bound function is length 0, name "bound "; binding another bound function reads
//! that bound function's own length/name slots and chains them.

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

// Reserved own keys of a bound function (leading NUL, unreachable from any lexer identifier,
// like call_handler_key) holding the bind internals. The object OWNS each as a slot value.
const bound_target_key = "\x00bound_target";
const bound_this_key = "\x00bound_this";
const bound_args_key = "\x00bound_args";

// Is `v` invocable: a native, a closure, or a callable host object (one carrying the reserved
// call handler - the Symbol/Object globals and a bound function). Mirrors the call-site checks
// the two VMs make before dispatching, so call/apply/bind reject exactly the non-callables.
fn is_callable(host: *Host, v: Value) bool {
    return switch (v.kind()) {
        .native, .closure => true,
        .object => value.object_call_handler(v.as(Object), &host.heap.atoms) != null,
        else => false,
    };
}

// Function.prototype.call(thisArg, ...args): invoke `this` (the function) with `thisArg` as
// its `this` and the trailing arguments. A non-callable receiver is a TypeError (now raised
// natively). A thrown callee yields undefined (a Value-returning native cannot re-raise it).
fn function_call(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!is_callable(host, this)) {
        host.throw_error(.type_error, "Function.prototype.call called on a non-callable");
        return Value.undef;
    }
    const this_arg = common.arg_at(args, 0);
    const rest = if (args.len > 1) args[1..] else &.{};
    return host.call_with_this(this, this_arg, rest) catch Value.undef;
}

// Function.prototype.apply(thisArg, argsArray): invoke `this` with `thisArg` and the elements
// of argsArray (an array; null/undefined or an unsupported array-like object means no arguments).
// A non-callable receiver, or a PRIMITIVE argsArray, is a TypeError (now raised natively). An
// argument list past the call-path bound (call_args_max) is a REAL RangeError - dropping
// arguments would be a silent lie.
fn function_apply(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!is_callable(host, this)) {
        host.throw_error(.type_error, "Function.prototype.apply called on a non-callable");
        return Value.undef;
    }
    const this_arg = common.arg_at(args, 0);
    const arr = common.arg_at(args, 1);
    if (arr.is(.array)) {
        const items = arr.as(Array).items;
        if (items.len > limits.call_args_max) {
            host.throw_error(.range_error, "too many call arguments");
            return Value.undef;
        }
        return host.call_with_this(this, this_arg, items) catch Value.undef;
    }
    // null/undefined means no arguments, and an array-like object is unsupported here (treated as
    // no arguments); but a PRIMITIVE argument list is a TypeError (CreateListFromArrayLike).
    if (!arr.is(.undef) and !arr.is(.nul) and !arr.is(.object)) {
        host.throw_error(.type_error, "Function.prototype.apply: arguments list is not an object");
        return Value.undef;
    }
    return host.call_with_this(this, this_arg, &.{}) catch Value.undef;
}

// The bound function's call handler: `this` is the bound-function object itself (the call
// bridge passes the callable object as `this`), so it reads its own reserved slots and invokes
// the target with the fixed boundThis and boundArgs ++ callArgs. A combined argument count
// past call_args_max (the call path's bound) is a REAL RangeError - dropping arguments would
// be a silent lie.
fn bound_call(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(this.is(.object)); // a bound function is always invoked with its own object as this
    const o = this.as(Object);
    const atoms = &host.heap.atoms;
    const target = o.get_named(atoms, bound_target_key);
    const bound_this = o.get_named(atoms, bound_this_key);
    const bound_args = o.get_named(atoms, bound_args_key);
    var buf: [limits.call_args_max]Value = undefined;
    var n: u32 = 0;
    if (bound_args.is(.array)) {
        for (bound_args.as(Array).items) |a| {
            if (n >= limits.call_args_max) {
                host.throw_error(.range_error, "too many call arguments");
                return Value.undef;
            }
            buf[n] = a;
            n += 1;
        }
    }
    for (args) |a| {
        if (n >= limits.call_args_max) {
            host.throw_error(.range_error, "too many call arguments");
            return Value.undef;
        }
        buf[n] = a;
        n += 1;
    }
    return host.call_with_this(target, bound_this, buf[0..n]) catch Value.undef;
}

// The target function's own `length` as an f64 (the unbound arity), used to derive a bound
// function's `length`. A bare native has no per-native arity, so it reads 0; a callable object
// (a nested bound function) carries its own numeric `length` slot. Anything else is 0.
fn target_length(host: *Host, target: Value) f64 {
    if (target.is(.object)) {
        const v = target.as(Object).get_named(&host.heap.atoms, "length");
        if (v.is(.number)) return v.as_number();
    }
    return 0;
}

// The target function's own `name` bytes, used to derive a bound function's "bound X" name. A
// bare native has no per-native name, so it reads "" (yielding "bound "); a callable object (a
// nested bound function) carries its own string `name` slot. Anything else is "".
fn target_name(host: *Host, target: Value) []const u8 {
    if (target.is(.object)) {
        const v = target.as(Object).get_named(&host.heap.atoms, "name");
        if (v.is(.string)) return v.as(value.String).bytes;
    }
    return "";
}

// Build the bound-function object (ref 1): a callable object whose reserved slots own `target`,
// `bound_this`, and a fresh array of the partially-applied `bound` arguments. Its prototype is
// Function.prototype so call/apply/bind/toString resolve on the bound function itself (e.g. a
// nested bind). errdefer drops the half-built object, whose object-children walk releases every
// slot already stored; the orphaned dup on a set failure is released before unwinding.
fn make_bound(
    host: *Host,
    target: Value,
    bound_this: Value,
    bound: []const Value,
) gc.Error!*Object {
    const heap = host.heap;
    assert(bound.len <= limits.call_args_max);
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    try obj.set_named(heap, value.call_handler_key, Value.from_native(&bound_call));
    gc.dup(target); // the reserved slot owns a ref on the target function
    obj.set_named(heap, bound_target_key, target) catch |e| {
        gc.drop(heap, target);
        return e;
    };
    gc.dup(bound_this); // and on the fixed `this`
    obj.set_named(heap, bound_this_key, bound_this) catch |e| {
        gc.drop(heap, bound_this);
        return e;
    };
    const items = try heap.gpa.alloc(Value, bound.len);
    for (bound, 0..) |a, i| {
        gc.dup(a); // the array element owns its own ref
        items[i] = a;
    }
    const arr = value.new_array(heap, items) catch |e| {
        for (items) |it| gc.drop(heap, it);
        heap.gpa.free(items);
        return e;
    };
    obj.set_named(heap, bound_args_key, Value.ref(arr)) catch |e| {
        gc.drop(heap, Value.ref(arr)); // drops the array and its elements
        return e;
    };
    // The two derived own slots: length = max(0, targetLength - boundArgsCount) (a number, so
    // no orphan to release on a set failure - errdefer's object-children walk frees the rest),
    // and name = "bound " ++ targetName (a fresh String dropped on its own set failure).
    const blen = @max(0.0, target_length(host, target) - @as(f64, @floatFromInt(bound.len)));
    try obj.set_named(heap, "length", Value.num(blen));
    const name_text = try std.fmt.allocPrint(host.arena, "bound {s}", .{target_name(host, target)});
    const name_str = try value.new_string(heap, name_text);
    obj.set_named(heap, "name", Value.ref(name_str)) catch |e| {
        gc.drop(heap, Value.ref(name_str)); // the fresh String is not yet owned by a slot
        return e;
    };
    // Re-root onto Function.prototype so call/apply/bind/toString resolve on the bound object;
    // the intrinsic is live (bind is only reachable through it), so the slot is non-null.
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, obj, fp);
    return obj;
}

// Function.prototype.bind(thisArg, ...boundArgs): a bound function fixing `this`'s receiver to
// thisArg and prepending boundArgs. A non-callable receiver is a TypeError (now raised natively).
fn function_bind(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!is_callable(host, this)) {
        host.throw_error(.type_error, "Function.prototype.bind called on a non-callable");
        return Value.undef;
    }
    const this_arg = common.arg_at(args, 0);
    const bound = if (args.len > 1) args[1..] else &.{};
    const obj = make_bound(host, this, this_arg, bound) catch return Value.undef;
    return Value.ref(obj);
}

// Function.prototype.toString: the native-function rendering (no source is retained for a
// script function in this subset, so every function reports the [native code] form). It is NOT
// generic - a non-callable `this` (a primitive, or a plain object with no [[Call]]) is a TypeError,
// now raised natively.
fn function_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!is_callable(host, this)) {
        host.throw_error(.type_error, "Function.prototype.toString called on a non-callable");
        return Value.undef;
    }
    const s = value.new_string(host.heap, "function () { [native code] }") catch return Value.undef;
    return Value.ref(s);
}

fn closure_prototype_for_has_instance(host: *Host, clo: *value.Closure) ?*Object {
    if (clo.props) |props| {
        if (host.heap.atoms.lookup("prototype")) |key| {
            if (props.shape.find_slot(key)) |slot| {
                const proto = props.slots[slot];
                if (proto.is(.object)) return proto.as(Object);
                host.throw_error(.type_error, "Function prototype is not an object");
                return null;
            }
        }
    }
    return value.closure_prototype(host.heap, clo) catch null;
}

fn is_instance_object_like(v: Value) bool {
    return switch (v.kind()) {
        .object, .array, .native, .closure, .promise => true,
        else => false,
    };
}

fn ordinary_has_instance(host: *Host, f: Value, v: Value) Value {
    var target = f;
    var depth: u32 = 0;
    while (target.is(.object)) {
        if (depth >= limits.call_depth_max) return Value.from_bool(false);
        depth += 1;
        const o = target.as(Object);
        if (value.object_call_handler(o, &host.heap.atoms) == null) break;
        const next = o.get_named(&host.heap.atoms, bound_target_key);
        if (next.is(.undef)) break;
        target = next;
    }
    if (!is_callable(host, target)) return Value.from_bool(false);
    if (!is_instance_object_like(v)) return Value.from_bool(false);
    if (target.is(.object)) {
        const o = target.as(Object);
        const proto = o.get_named(&host.heap.atoms, "prototype");
        if (!proto.is(.object)) {
            host.throw_error(.type_error, "Function prototype is not an object");
            return Value.undef;
        }
        return Value.from_bool(value.instance_of(host.heap, v, proto.as(Object)));
    }
    if (target.is(.closure)) {
        const proto = closure_prototype_for_has_instance(host, target.as(value.Closure)) orelse
            return Value.undef;
        return Value.from_bool(value.instance_of(host.heap, v, proto));
    }
    return Value.from_bool(false);
}

fn function_has_instance(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return ordinary_has_instance(host, this, common.arg_at(args, 0));
}

fn register_function_proto_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&function_call, "call", 1);
    try heap.register_native_meta(&function_apply, "apply", 2);
    try heap.register_native_meta(&function_bind, "bind", 1);
    try heap.register_native_meta(&function_to_string, "toString", 0);
    try heap.register_native_meta(&function_has_instance, "[Symbol.hasInstance]", 1);
}

pub fn build_function_proto(heap: *gc.Heap) gc.Error!*Object {
    try register_function_proto_meta(heap);
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "call", Value.from_native(&function_call));
    try p.set_named(heap, "apply", Value.from_native(&function_apply));
    try p.set_named(heap, "bind", Value.from_native(&function_bind));
    try p.set_named(heap, "toString", Value.from_native(&function_to_string));
    const has_instance = try value.well_known_key(heap, .has_instance);
    try value.define(heap, p, has_instance, Value.from_native(&function_has_instance), 0);
    assert(p.shape.prop_count == 5);
    return p;
}

// The `Function` namespace object: it carries only `prototype` (the `new Function(src)`
// dynamic-code constructor is out of subset), dup'ing proto for its slot - kind_proto owns the
// other ref. Not callable, like the Boolean namespace object.
//
// NOTE: the spec's `Function.prototype.constructor === Function` back-link is deliberately NOT
// wired. This subset cannot mark it non-enumerable, so an enumerable own `constructor` on the
// shared function prototype leaks into for-in / Object.keys over every function and REGRESSES
// the conformance corpus - a net loss until the engine models property descriptors (core).
pub fn build_function(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns its own ref
    o.set_named(heap, "prototype", Value.ref(proto)) catch |err| {
        gc.drop(heap, Value.ref(proto));
        return err;
    };
    assert(o.shape.prop_count == 1);
    return o;
}

/// Registers the `Function` global plus Function.prototype, wired into kind_proto for BOTH
/// .closure and .native so a closure AND a bare native resolve call/apply/bind/toString through
/// the one intrinsic. The prototype is built first and handed to the namespace object's
/// `prototype` slot and to both kind-table slots (each owns its own ref).
pub fn register_function(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_function_proto(heap); // rc1; the two kind_proto slots take refs last
    // Covers every fallible step below; the dup + two set_kind_proto calls are infallible, so
    // this never fires on success. function_obj keeps its own dup of proto alive.
    errdefer gc.drop(heap, Value.ref(proto));
    const function_obj = try build_function(heap, proto);
    try value.set_proto(heap, function_obj, proto);
    try host_iface.define_global(globals, heap, "Function", Value.ref(function_obj));
    gc.dup(Value.ref(proto)); // a second owned ref: kind_proto[.native] shares the one intrinsic
    host_iface.set_kind_proto(heap, .closure, proto); // consumes the build ref
    host_iface.set_kind_proto(heap, .native, proto); // consumes the dup'd ref
}

test "Function.prototype call/apply/bind match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The explicit-this re-entry (call/apply), partial application (bind), the no-thisArg
    // (this=undefined) and primitive-thisArg paths, a throwing bound target (swallowed to
    // undefined, identical on both backends), and nested bind. Every case reduces to a number so
    // the completion compares format-independently; each runs on BOTH backends byte-identically,
    // and the deinit leak oracle proves the re-entry + bound slots free cleanly.
    const f = "function f(a){return this.v+a} var o={v:10}; ";
    const add2 = "function add2(a,b){return this.v+a+b} var o={v:10}; ";
    const cases = [_]struct { src: []const u8, want: f64 }{
        .{ .src = f ++ "f.call(o,5)", .want = 15 }, // call: explicit this + one arg
        .{ .src = f ++ "f.apply(o,[7])", .want = 17 }, // apply: this + array args
        // apply with no argsArray -> no arguments.
        .{ .src = "function fv(){return this.v} var o={v:10}; fv.apply(o)", .want = 10 },
        .{ .src = f ++ "var g=f.bind(o,3); g()", .want = 13 }, // bind: this + partial arg
        .{ .src = f ++ "var g2=f.bind(o); g2(8)", .want = 18 }, // bind: this only, call arg
        .{ .src = add2 ++ "var h=add2.bind(o,3); h(4)", .want = 17 }, // bind partial ++ call concat
        .{ .src = "function h(){return this===undefined?1:0} h.call()", .want = 1 }, // no thisArg
        .{ .src = "function h(){return this===undefined?1:0} h.apply()", .want = 1 }, // apply none
        .{ .src = "function p(){return this} p.call(5)", .want = 5 }, // primitive thisArg
        // A throwing bound target: the re-entry error is swallowed (a Value-returning native
        // cannot re-raise it in this subset), so the call yields undefined on both backends.
        .{ .src = "function bad(){throw 1} var b=bad.bind({});" ++
            " typeof b()===\"undefined\"?1:0", .want = 1 },
        // Nested bind: b1 fixes this=o and arg 1; b2 binds b1 (its thisArg ignored) adding arg 2,
        // so the call reaches f as f.call(o, 1) (f takes one param) -> 11.
        .{ .src = "function f(a){return this.v+a} var o={v:10};" ++
            " var b1=f.bind(o,1); var b2=b1.bind({v:99},2); b2()", .want = 11 },
    };
    for (cases) |c| try engine_mod.expect_fn_num(ta, c.src, c.want);
}

test "Function.prototype.bind derives the name and length own slots on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // A bound function carries the spec-derived `name` ("bound " ++ targetName) and `length`
    // (max(0, targetLength - boundArgsCount)) as own slots. The targets here are NATIVES (no
    // closure is allocated), so each script is function-free and the heap returns to baseline -
    // expect_str_method's gc oracle holds. A bare native reports name "" and length 0, so its
    // bound function is "bound " / 0; binding the bound function again reads ITS slots and
    // chains the name to "bound bound ". Both backends must agree byte-for-byte.
    const cases = [_][2][]const u8{
        .{ "Math.max.bind(null).name", "bound " }, // native target name "" -> "bound "
        .{ "String(Math.max.bind(null).length)", "0" }, // native length 0 -> max(0, 0) = 0
        .{ "String(Math.max.bind(null, 1, 2).length)", "0" }, // max(0, 0 - 2) = 0
        .{ "Math.max.bind(null).bind(null).name", "bound bound " }, // chained through the slot
        .{ "String(typeof Math.max.bind(null).name)", "string" },
        .{ "String(typeof Math.max.bind(null).length)", "number" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Function.prototype Symbol.hasInstance matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "String(Function.prototype[Symbol.hasInstance].call({}, {}))",
            "false",
        },
        .{
            "String(Object.getOwnPropertyDescriptor(Function.prototype," ++
                "Symbol.hasInstance).configurable)",
            "false",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Function.prototype native metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "Function.prototype.call.name + ':' +" ++
                " String(Function.prototype.call.length)",
            "call:1",
        },
        .{
            "Function.prototype.apply.name + ':' +" ++
                " String(Function.prototype.apply.length)",
            "apply:2",
        },
        .{
            "Function.prototype.bind.name + ':' +" ++
                " String(Function.prototype.bind.length)",
            "bind:1",
        },
        .{
            "Function.prototype.toString.name + ':' + String(Function.prototype.toString.length)",
            "toString:0",
        },
        .{
            "Function.prototype[Symbol.hasInstance].name + ':' +" ++
                " String(Function.prototype[Symbol.hasInstance].length)",
            "[Symbol.hasInstance]:1",
        },
        .{
            "var d=Object.getOwnPropertyDescriptor(Function.prototype.call,'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+ " ++
                "String(d.configurable)",
            "1:false:false:true",
        },
        .{
            "delete Function.prototype.call.length;" ++
                "String(Object.hasOwn(Function.prototype.call,'length'))+':'+ " ++
                "String(Function.prototype.call.length)",
            "false:undefined",
        },
        .{
            "var f=Function.prototype.bind; f.length='x'; f.name='y';" ++
                "f.name+':'+String(f.length)",
            "bind:1",
        },
        .{
            "var f=Function.prototype.bind; f['length']='x'; f['name']='y';" ++
                "f.name+':'+String(f.length)",
            "bind:1",
        },
        .{
            "var f=Function.prototype.call; delete f.length; f.length='x';" ++
                "f.length='y';String(f.length)",
            "y",
        },
        .{
            "var f=Function.prototype.call; delete f.length; f['length']='x';" ++
                "f['length']='y';String(f.length)",
            "y",
        },
        .{
            "var f=Function.prototype.call; delete f.length; f.length='x';" ++
                "var d=Object.getOwnPropertyDescriptor(f,'length');" ++
                "String(Object.hasOwn(f,'length'))+':'+String(f.length)+':'+ " ++
                "String(d.writable)+':'+String(d.enumerable)+':'+String(d.configurable)",
            "true:x:true:true:true",
        },
        .{
            "var f=Function.prototype.call; delete f.length; f.length='x';" ++
                "String(Object.keys(f))+':'+String(Object.values(f))+':'+ " ++
                "String(f.propertyIsEnumerable('length'))",
            "length:x:true",
        },
        .{
            "var f=Function.prototype.call; delete f.length; f.length='x';" ++
                "JSON.stringify(Object.entries(f))",
            "[[\"length\",\"x\"]]",
        },
        .{
            "var f=Function.prototype.call; delete f.name; delete f.length;" ++
                "f.name='n'; f.length='l';" ++
                "String(Object.keys(f))+':'+JSON.stringify(Object.entries(f))",
            "name,length:[[\"name\",\"n\"],[\"length\",\"l\"]]",
        },
        .{
            "var f=Function.prototype.call; delete f.length;" ++
                "Object.defineProperty(f,'length',{value:'q',writable:true});" ++
                "var d=Object.getOwnPropertyDescriptor(f,'length');" ++
                "f.length='r';String(f.length)+':'+String(d.writable)+':'+ " ++
                "String(d.enumerable)+':'+String(d.configurable)",
            "r:true:false:false",
        },
        .{
            "var f=Function.prototype.call; delete f.name;" ++
                "Object.defineProperty(f,'name',{value:'q'});f.name='r';f.name",
            "q",
        },
        .{
            "var f=Function.prototype.call; delete f.name;" ++
                "Object.defineProperty(f,'name',{value:'q'});" ++
                "var ok=false;try{Object.defineProperty(f,'name',{value:'r'})}" ++
                "catch(e){ok=e instanceof TypeError}String(ok)+':'+f.name",
            "true:q",
        },
        .{
            "var f=Function.prototype.call; delete f.name;" ++
                "Object.defineProperty(f,'name',{value:'q'});" ++
                "String(delete f.name)+':'+f.name",
            "false:q",
        },
        .{
            "var f=Function.prototype.call; delete f.name; f['name']='z';" ++
                "String(Object.hasOwn(f,'name'))+':'+f.name",
            "true:z",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Function.prototype call/apply/bind spec throws surface as catchable errors on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // call/apply/bind invoked with a non-callable `this` are TypeErrors, as is apply with a
    // primitive arguments list. The callees are NATIVES (Math.max), so each script is
    // function-free and the heap returns to baseline - expect_str_method's gc oracle holds (a
    // declared closure would persist as a global and trip it). Both backends agree byte-for-byte.
    const cases = [_][2][]const u8{
        // a non-callable receiver via the first-class native methods reached through .call.
        .{
            "var r=''; try { Function.prototype.call.call(undefined) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Function.prototype.apply.call(5) } catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Function.prototype.bind.call({}) } catch(e){ r = e.name } r",
            "TypeError",
        },
        // apply with a primitive arguments list -> TypeError (null/undefined stay no-args).
        .{ "var r=''; try { Math.max.apply(null, 5) } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { Math.max.apply(null, \"ab\") } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { Math.max.apply(null, true) } catch(e){ r = e.name } r", "TypeError" },
        // a genuine instance, not just a name match.
        .{
            "var r=false; try { Function.prototype.call.call(7) }" ++
                " catch(e){ r = e instanceof TypeError } String(r)",
            "true",
        },
        // the valid paths still work (no throw shadows them); null/undefined args = no arguments.
        .{ "var r=0; try { r = Math.max.apply(null, [4, 2]) } catch(e){ r = -1 } String(r)", "4" },
        .{ "var r=0; try { r = Math.max.call(null, 7, 3) } catch(e){ r = -1 } String(r)", "7" },
        .{ "var r=0; try { r = Math.max.bind(null, 7, 3)() } catch(e){ r = -1 } String(r)", "7" },
        // Function.prototype.toString is NOT generic: a non-callable `this` is a TypeError.
        .{
            "var r=''; try { Function.prototype.toString.call(undefined) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Function.prototype.toString.call(null) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=''; try { Function.prototype.toString.call({}) }" ++
                " catch(e){ r = e.name } r",
            "TypeError",
        },
        .{
            "var r=false; try { Function.prototype.toString.call(5) }" ++
                " catch(e){ r = e instanceof TypeError } String(r)",
            "true",
        },
        // a callable receiver still renders (a native here; the throw path does not shadow it).
        .{ "var r=''; try { r = typeof Math.max.toString() } catch(e){ r = e.name } r", "string" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "build_function frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object (the leak oracle: heap.deinit asserts live_count == 0).
    var fail_index: usize = 0;
    while (fail_index < 64) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_function_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_function(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // release the Function namespace builder ref
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}
