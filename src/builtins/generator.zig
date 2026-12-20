//! %GeneratorPrototype%: next/return/throw over the engine's suspendable
//! coroutines, installed as the coroutine kind prototype so a generator call's
//! result resolves them without a per-instance shape. A generator is its own
//! iterable (its [Symbol.iterator] returns the receiver).
//!
//! return() and throw() complete the generator without running its pending
//! finally blocks (the frame is discarded, its refs freed by the coroutine's
//! GC drop), a known divergence from the spec.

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

fn this_coroutine(host: *Host, this: Value) ?*value.Coroutine {
    assert(!host.pending_set);
    if (!this.is(.coroutine)) {
        host.throw_error(.type_error, "Generator method called on an incompatible receiver");
        return null;
    }
    return this.as(value.Coroutine);
}

fn generator_next(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const coro = this_coroutine(host, this) orelse return Value.undef;
    const send = common.arg_at(args, 0);
    gc.dup(send); // the resume consumes one ref
    const out = host.resume_generator(coro, send) catch |e| {
        if (e == error.CoroutineRunning and !host.pending_set) {
            host.throw_error(.type_error, "Generator is already running");
        }
        return Value.undef;
    };
    return common.iter_result(host.heap, out.value, out.done);
}

fn generator_return(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const coro = this_coroutine(host, this) orelse return Value.undef;
    if (coro.status == .running) {
        host.throw_error(.type_error, "Generator is already running");
        return Value.undef;
    }
    const v = common.arg_at(args, 0);
    if (coro.status == .suspended and !coro.closure.proto.is_async) {
        // Suspended at a yield: resume it asking to finish, so the code after that yield closes
        // the for-of iterators open there (a throw from one propagates) and returns v.
        coro.return_requested = true;
        gc.dup(v); // the resume consumes the sent value
        const out = host.resume_generator(coro, v) catch {
            coro.return_requested = false;
            return Value.undef; // the throw is staged
        };
        coro.return_requested = false;
        return common.iter_result(host.heap, out.value, true);
    }
    coro.status = .completed; // the suspended frame's refs free with the coroutine
    gc.dup(v);
    return common.iter_result(host.heap, v, true);
}

fn generator_throw(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const coro = this_coroutine(host, this) orelse return Value.undef;
    if (coro.status == .running) {
        host.throw_error(.type_error, "Generator is already running");
        return Value.undef;
    }
    const v = common.arg_at(args, 0);
    if (coro.status == .suspended and !coro.closure.proto.is_async) {
        // Suspended at a yield: the throw happens there, so a try open around that yield
        // catches it or runs its finally; a catch that yields again hands that value out.
        gc.dup(v); // the resume consumes one ref
        const resumed = host.throw_generator(coro, v) catch |e| {
            if (e == error.CoroutineRunning and !host.pending_set) {
                host.throw_error(.type_error, "Generator is already running");
            }
            return Value.undef;
        };
        if (resumed) |out| return common.iter_result(host.heap, out.value, out.done);
    }
    coro.status = .completed;
    gc.dup(v); // the throw channel owns the staged value
    host.stage_error(v);
    return Value.undef;
}

fn generator_self(ctx: *anyopaque, this: Value, _: []const Value) Value {
    _ = ctx;
    if (!this.is(.coroutine)) return Value.undef;
    gc.dup(this);
    return this;
}

pub fn build_generator_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "next", Value.from_native(&generator_next));
    try p.set_named(heap, "return", Value.from_native(&generator_return));
    try p.set_named(heap, "throw", Value.from_native(&generator_throw));
    try value.set_well_known(heap, p, .iterator, Value.from_native(&generator_self));
    assert(p.shape.prop_count == 4);
    return p;
}

/// Install %GeneratorPrototype% as the coroutine kind prototype.
pub fn register_generator(heap: *gc.Heap) !void {
    const proto = try build_generator_proto(heap);
    host_iface.set_kind_proto(heap, .coroutine, proto);
    assert(heap.kind_proto[@intFromEnum(value.Kind.coroutine)] != null);
}

test "generators: next drives the coroutine and the protocol on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "function* g(){ yield 1; yield 2; } var it=g(); String(it.next().value)", "1" },
        .{
            "function* g(){ yield 1; yield 2; } var it=g(); it.next();" ++
                " String(it.next().value)+':'+String(it.next().done)",
            "2:true",
        },
        .{ "function* g(){ yield 1; } String(g().next().done)", "false" },
        .{
            "function* g(){ return 7; } var r=g().next();" ++
                " String(r.value)+':'+String(r.done)",
            "7:true",
        },
        .{
            "function* g(){ var got = yield 1; yield got + 10; }" ++
                " var it=g(); it.next(); String(it.next(5).value)",
            "15",
        },
        .{ "function* g(){ yield 1; } var it=g(); String(it[Symbol.iterator]() === it)", "true" },
        .{ "function* g(){ yield 1; } var it=g(); String(it.return(9).value)", "9" },
        .{ "function* g(){ yield 1; } var it=g(); it.return(0); String(it.next().done)", "true" },
        .{
            "function* g(){ yield 1; } var it=g(); var s='no';" ++
                " try { it.throw(Error('x')) } catch(e) { s=e.message } s",
            "x",
        },
        .{ "var o = { gen: function*(){ yield 4; } }; String(o.gen().next().value)", "4" },
        .{ "function* g(){ var [a] = [6]; yield a; } String(g().next().value)", "6" },
        .{
            "var s='no'; try { new Set().values.call(5).x } catch(e) { s=e.name }" ++
                " function* g(){ yield 1; } var it=g(); String(it.next().value)",
            "1",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "generators: an unbounded generator is fuel-bounded, never a hang" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Each resume spends shared fuel, so an infinite yield loop exhausts the
    // budget as a clean error. A small budget hits the real bound in milliseconds.
    var eng = try engine_mod.Engine.init(ta);
    defer eng.deinit();
    eng.budget = 200_000;
    try engine_mod.register_std(&eng);
    const src =
        "function* g(){ while (true) yield 1; } var it = g();" ++
        " while (true) it.next();";
    const r = eng.run_register(src);
    try std.testing.expectError(error.FuelExhausted, r);
}

test "generators: yield* delegates through the iterator protocol" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "function* a(){ yield 1; yield 2; } function* b(){ yield 0; yield* a(); yield 3; }" ++
                " String([...b()])",
            "0,1,2,3",
        },
        .{
            "function* a(){ yield 1; return 9; } function* b(){ var r = yield* a(); yield r; }" ++
                " String([...b()])",
            "1,9",
        },
        .{ "function* b(){ yield* [7,8]; } String([...b()])", "7,8" },
        .{ "function* b(){ yield* 'ab'; } String([...b()])", "a,b" },
        .{ "function* b(){ yield* new Set([4,5]); } String([...b()])", "4,5" },
        .{
            "function* b(){ yield* 5; } var s='no';" ++
                " try { b().next() } catch(e){ s=e.name } s",
            "TypeError",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
