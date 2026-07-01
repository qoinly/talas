//! Minimal RegExp constructor surface: `RegExp()` / `new RegExp()` produce a plain object with
//! RegExp.prototype in its prototype chain. Pattern matching is intentionally out of subset.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const regexp_data_key = "\x00regexp";

fn regexp_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    assert(args.len <= limits.call_args_max);
    const host: *Host = @ptrCast(@alignCast(ctx));
    const heap = host.heap;
    const obj = value.new_object(heap) catch return Value.undef;
    if (host.globals.get("RegExp")) |ctor| {
        if (ctor.is(.object)) {
            const proto = ctor.as(Object).get_named(&heap.atoms, "prototype");
            if (proto.is(.object)) {
                value.set_proto(heap, obj, proto.as(Object)) catch {
                    gc.drop(heap, Value.ref(obj));
                    return Value.undef;
                };
            }
        }
    }
    obj.set_named(heap, regexp_data_key, Value.undef) catch {
        gc.drop(heap, Value.ref(obj));
        return Value.undef;
    };
    return Value.ref(obj);
}

fn regexp_call(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return regexp_construct(ctx, this, args);
}

pub fn build_regexp_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, regexp_data_key, Value.undef);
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

pub fn build_regexp(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&regexp_call));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&regexp_construct));
    try define_ctor_data(heap, o, "length", Value.num(2));
    const name = try value.new_string(heap, "RegExp");
    define_ctor_data(heap, o, "name", Value.ref(name)) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    gc.drop(heap, Value.ref(name));
    gc.dup(Value.ref(proto));
    o.set_named(heap, "prototype", Value.ref(proto)) catch |e| {
        gc.drop(heap, Value.ref(proto));
        return e;
    };
    gc.dup(Value.ref(o));
    proto.set_named(heap, "constructor", Value.ref(o)) catch |e| {
        gc.drop(heap, Value.ref(o));
        return e;
    };
    return o;
}

pub fn register_regexp(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_regexp_proto(heap);
    errdefer gc.drop(heap, Value.ref(proto));
    const obj = try build_regexp(heap, proto);
    try host_iface.define_global(globals, heap, "RegExp", Value.ref(obj));
    gc.drop(heap, Value.ref(proto));
}

test "RegExp: minimal constructor behaves as an object on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(typeof RegExp)", "function" },
        .{ "String(typeof new RegExp())", "object" },
        .{ "String(RegExp() instanceof RegExp)", "true" },
        .{ "Object.prototype.toString.call(new RegExp())", "[object RegExp]" },
        .{
            "String((function(r){ return [1].some(function(){ return this === r; }, r); })" ++
                "(new RegExp()))",
            "true",
        },
        .{ "String([1].filter(function(){ return new RegExp(); }).length)", "1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
