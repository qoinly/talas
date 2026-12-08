//! The `Promise` global: the JS-facing surface over the engine's existing Promise machinery
//! (value.Promise + the job.zig microtask queue + reactions). This file builds NO new settlement
//! logic - it exposes the already-present primitives as a constructor, a prototype, and the
//! static combinators a script reaches.
//!
//! `new Promise(executor)` calls executor(resolve, reject) synchronously: resolve/reject are
//! CALLABLE host objects (an object carrying a reserved native call handler, like the Symbol
//! global) that each box the target promise in a reserved slot and settle it through job.resolve
//! / job.reject. A throw escaping the executor rejects the promise instead of propagating at the
//! `new` site (a native throw's value is recovered from the host channel; a swallowed closure
//! throw rejects with undefined - the one value divergence, documented at the call site).
//!
//! `Promise.prototype.then/catch/finally` register reactions (job.then) and return the chained
//! result promise; the kind prototype is wired into heap.kind_proto[.promise] so `p.then(...)`
//! resolves the method off a bare promise value (the get_prop `.promise` arm) and `p instanceof
//! Promise` walks from it. `Promise.resolve/reject` mint a settled promise (a promise argument to
//! resolve passes through). `all/allSettled/race/any` accept an ARRAY argument (generic iterables
//! are out of subset), Promise.resolve each element, and drive a shared combinator state.
//!
//! LIMITATIONS (engine-wide, not promise-specific): `typeof Promise` is "object" not "function"
//! (a callable host object reports object); Symbol.species / Symbol.toStringTag are unreachable
//! (property keys are string atoms, so a symbol cannot key a property). Both are noted for the
//! core owner; neither is fixable from this file.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const job = @import("../job.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");

const Value = value.Value;
const Object = value.Object;
const Promise = value.Promise;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const arg_at = common.arg_at;

// The reserved own key (leading NUL, unreachable from any lexer identifier) under which a resolve
// or reject function object boxes the promise it settles. js_resolve / js_reject unbox it from
// their `this` (the callable object the VM passes as the receiver).
const promise_slot_key = "\x00promise_slot";
// The reserved key under which a resolve/reject pair shares its [[AlreadyResolved]] record: a
// plain object whose done_key turns true once either function of the pair has been called.
const record_key = "\x00resolve_record";
const done_key = "\x00done";

// A built-in's `length` / `name`: { writable: false, enumerable: false, configurable: true }. The
// function properties (statics + prototype methods) go through set_named, which already gives a
// callable the spec's writable + configurable, non-enumerable attributes.
const data_attrs: u8 = value.attr_configurable;

// The receiver promise of a Prototype method, or a staged TypeError. `Promise.prototype.then`
// (and catch/finally) require an actual promise `this`; a foreign receiver is a TypeError, raised
// natively. The caller threads the null through `orelse return Value.undef`.
fn this_promise_or_throw(host: *Host, this: Value) ?*Promise {
    if (this.is(.promise)) return this.as(Promise);
    host.throw_error(.type_error, "Promise.prototype method called on a non-promise");
    return null;
}

// A handler argument coerced to its callable form, or undefined when not callable: a then/catch
// handler that is not callable becomes a pass-through (the spec's IsCallable gate), so the result
// promise just propagates the settled value/reason rather than calling a non-function.
fn callable_or_undef(host: *Host, v: Value) Value {
    return if (value.is_callable(v, &host.heap.atoms)) v else Value.undef;
}

// ---- the resolve / reject functions handed to an executor ----

// resolve(value): resolve the boxed promise with `value` (Host.resolve_promise: a thenable is
// adopted), a no-op once this pair was used. Returns undefined per spec.
fn js_resolve(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = boxed_promise(host, this) orelse return Value.undef;
    if (!claim_pair(host, this)) return Value.undef;
    host.resolve_promise(p, arg_at(args, 0)) catch return Value.undef;
    return Value.undef;
}

// reject(reason): settle the boxed promise rejected, a no-op once this pair was used.
fn js_reject(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = boxed_promise(host, this) orelse return Value.undef;
    if (!claim_pair(host, this)) return Value.undef;
    job.reject(host.heap, host.jobs, p, arg_at(args, 0)) catch return Value.undef;
    return Value.undef;
}

// The [[AlreadyResolved]] check: true the first time either function of a pair is called (and
// marks the shared record), false after. A pair resolved with a thenable stays used while its
// promise is still pending, so a later reject from the same pair is ignored.
fn claim_pair(host: *Host, fn_obj: Value) bool {
    const atoms = &host.heap.atoms;
    const rec = fn_obj.as(Object).get_named(atoms, record_key);
    if (!rec.is(.object)) return true; // no record: settle once, as the promise's state allows
    if (rec.as(Object).get_named(atoms, done_key).is(.boolean)) return false;
    rec.as(Object).set_named(host.heap, done_key, Value.from_bool(true)) catch {};
    return true;
}

/// A fresh resolve/reject pair for `p` sharing one [[AlreadyResolved]] record, each OWNED by the
/// caller (ref 1); `p` keeps its caller ref. The executor's pair and a thenable job's pair.
pub const Resolvers = struct {
    resolve: *Object,
    reject: *Object,

    pub fn deinit(self: Resolvers, heap: *gc.Heap) void {
        gc.drop(heap, Value.ref(self.resolve));
        gc.drop(heap, Value.ref(self.reject));
    }
};

pub fn make_resolving_functions(heap: *gc.Heap, p: *Promise) gc.Error!Resolvers {
    const rec = try value.new_object(heap);
    defer gc.drop(heap, Value.ref(rec)); // each function keeps its own ref
    const resolve = try make_resolver(heap, p, &js_resolve, rec);
    errdefer gc.drop(heap, Value.ref(resolve));
    const reject = try make_resolver(heap, p, &js_reject, rec);
    return .{ .resolve = resolve, .reject = reject };
}

// The promise a resolve/reject function object boxes in its reserved slot (borrowed - the object
// owns the ref), or null when `this` is not such an object.
fn boxed_promise(host: *Host, this: Value) ?*Promise {
    if (!this.is(.object)) return null;
    const v = this.as(Object).get_named(&host.heap.atoms, promise_slot_key);
    if (!v.is(.promise)) return null;
    return v.as(Promise);
}

// Build one resolve/reject function: a callable host object whose reserved call handler is
// `fn_ptr`, whose `length` is 1, and which boxes `p` (a fresh dup) under the reserved slot. The
// returned object is OWNED by the caller (ref 1). `p` keeps its caller ref on every path.
fn make_resolver(heap: *gc.Heap, p: *Promise, fn_ptr: value.NativeFn, rec: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    gc.dup(Value.ref(rec));
    o.set_named(heap, record_key, Value.ref(rec)) catch |err| {
        gc.drop(heap, Value.ref(rec));
        return err;
    };
    try o.set_named(heap, value.call_handler_key, Value.from_native(fn_ptr));
    const len_key = try heap.atoms.intern(heap.gpa, "length");
    try value.define(heap, o, len_key, Value.num(1), data_attrs);
    gc.dup(Value.ref(p)); // the slot owns its own ref on the boxed promise
    o.set_named(heap, promise_slot_key, Value.ref(p)) catch |err| {
        gc.drop(heap, Value.ref(p)); // set keeps the caller's ref on its error path
        return err;
    };
    return o;
}

// new Promise(executor): a fresh pending promise; executor(resolve, reject) runs synchronously and
// may settle it. A non-callable executor is a TypeError. A throw escaping the executor rejects the
// promise (recovering a native throw's value from the host channel; a closure throw is swallowed
// by the call_value boundary, so it rejects with undefined) rather than propagating at `new`.
fn promise_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const heap = host.heap;
    const executor = arg_at(args, 0);
    if (!value.is_callable(executor, &heap.atoms)) {
        host.throw_error(.type_error, "Promise executor is not a function");
        return Value.undef;
    }
    const p = value.new_promise(heap) catch return Value.undef; // ref 1, returned to the VM
    const pair = make_resolving_functions(heap, p) catch {
        gc.drop(heap, Value.ref(p));
        return Value.undef;
    };
    defer pair.deinit(heap);
    const exec_args = [_]Value{ Value.ref(pair.resolve), Value.ref(pair.reject) };
    if (host.call_value(executor, &exec_args)) |r| {
        gc.drop(heap, r); // the executor's return value is ignored
    } else |_| {
        // The executor threw: its value is staged in the host channel; reject through the pair
        // (a no-op if it already resolved). The channel is clear only on an engine fault, and then
        // the reason is undefined.
        const reason = take_pending_error(host);
        reject_through(host, pair.reject, reason);
        gc.drop(heap, reason);
    }
    return Value.ref(p);
}

/// Call a pair's reject function with `reason` (BORROWED) without re-entering the VM: a throw out
/// of an executor or a thenable's `then` rejects unless the pair was already used.
pub fn reject_through(host: *Host, reject: *Object, reason: Value) void {
    _ = js_reject(host, Value.ref(reject), &.{reason});
}

// Take ownership of any value staged in the host's native-throw channel, clearing it; undefined
// when the channel is clear.
fn take_pending_error(host: *Host) Value {
    if (!host.pending_set) return Value.undef;
    return host.take_error();
}

// ---- Promise.prototype methods ----

// p.then(onFulfilled, onRejected): register the reactions and return the chained result promise.
fn promise_then(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = this_promise_or_throw(host, this) orelse return Value.undef;
    const on_f = callable_or_undef(host, arg_at(args, 0));
    const on_r = callable_or_undef(host, arg_at(args, 1));
    const result = job.then(host.heap, host.jobs, p, on_f, on_r) catch return Value.undef;
    return Value.ref(result); // job.then leaves the creation ref for the caller
}

// p.catch(onRejected): then(undefined, onRejected).
fn promise_catch(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = this_promise_or_throw(host, this) orelse return Value.undef;
    const on_r = callable_or_undef(host, arg_at(args, 0));
    const result = job.then(host.heap, host.jobs, p, Value.undef, on_r) catch return Value.undef;
    return Value.ref(result);
}

// p.finally(onFinally): a dependent promise that runs onFinally on settle. APPROXIMATION: the
// subset cannot synthesize the value-threading wrapper closures the spec uses, so this registers
// onFinally as both reactions (then(onFinally, onFinally)); the result therefore settles with
// onFinally's outcome rather than passing the original value/reason through. A non-callable
// onFinally degrades to a pass-through. The shape (a method returning a promise) is exact.
fn promise_finally(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = this_promise_or_throw(host, this) orelse return Value.undef;
    const on_finally = callable_or_undef(host, arg_at(args, 0));
    const result = job.then(host.heap, host.jobs, p, on_finally, on_finally) catch
        return Value.undef;
    return Value.ref(result);
}

// ---- Promise statics: resolve / reject ----

// Promise.resolve(x): x unchanged when it is already a promise (the spec's same-constructor
// pass-through, single-Promise here), else a fresh promise resolved with x (Host.resolve_promise:
// a thenable is adopted through a job, any other value fulfills).
fn promise_resolve(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const x = arg_at(args, 0);
    if (x.is(.promise)) {
        gc.dup(x);
        return x;
    }
    const p = value.new_promise(host.heap) catch return Value.undef;
    host.resolve_promise(p, x) catch {
        gc.drop(host.heap, Value.ref(p));
        return Value.undef;
    };
    return Value.ref(p);
}

// Promise.reject(r): a fresh promise rejected with r.
fn promise_reject(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = value.new_promise(host.heap) catch return Value.undef;
    job.reject(host.heap, host.jobs, p, arg_at(args, 0)) catch {
        gc.drop(host.heap, Value.ref(p));
        return Value.undef;
    };
    return Value.ref(p);
}

// ---- Promise combinators (all / allSettled / race / any) ----

// The shared driver: take an ARRAY of inputs, Promise.resolve each element, and register it on a
// fresh combinator state that settles `result` per `kind`. A non-array argument is a TypeError
// (generic iterables are out of subset). Mirrors the engine's combinator natives, plus the
// per-element Promise.resolve so a plain value (`Promise.all([1, 2])`) is accepted.
fn combinator(host: *Host, args: []const Value, kind: value.CombinatorKind) Value {
    const heap = host.heap;
    if (args.len < 1 or !args[0].is(.array)) {
        host.throw_error(.type_error, "Promise combinator argument is not iterable");
        return Value.undef;
    }
    const inputs = args[0].as(value.Array).items;
    const result = value.new_promise(heap) catch return Value.undef;
    if (inputs.len == 0) {
        settle_empty(host, result, kind) catch {
            gc.drop(heap, Value.ref(result));
            return Value.undef;
        };
        return Value.ref(result);
    }
    const slots = heap.gpa.alloc(Value, inputs.len) catch {
        gc.drop(heap, Value.ref(result));
        return Value.undef;
    };
    for (slots) |*s| s.* = Value.undef;
    // new_combinator takes ownership of result and slots.
    const state = value.new_combinator(heap, kind, result, slots) catch {
        heap.gpa.free(slots);
        gc.drop(heap, Value.ref(result));
        return Value.undef;
    };
    gc.dup(Value.ref(result)); // the script's own ref to the result promise
    var i: u32 = 0;
    while (i < inputs.len) : (i += 1) {
        // Promise.resolve(element): a promise input is used directly (borrowed from the array); a
        // plain value is boxed in a fresh resolved promise we own for the registration.
        const elem = inputs[i];
        var ip: *Promise = undefined;
        var owned = false;
        if (elem.is(.promise)) {
            ip = elem.as(Promise);
        } else {
            ip = value.new_promise(heap) catch {
                gc.drop(heap, Value.ref(result));
                gc.drop(heap, Value.ref(state));
                return Value.undef;
            };
            owned = true;
            host.resolve_promise(ip, elem) catch {
                gc.drop(heap, Value.ref(ip));
                gc.drop(heap, Value.ref(result));
                gc.drop(heap, Value.ref(state));
                return Value.undef;
            };
        }
        job.register_combinator(heap, host.jobs, ip, state, i) catch {
            if (owned) gc.drop(heap, Value.ref(ip));
            gc.drop(heap, Value.ref(result));
            gc.drop(heap, Value.ref(state));
            return Value.undef;
        };
        if (owned) gc.drop(heap, Value.ref(ip)); // the reaction/job holds what it needs now
    }
    gc.drop(heap, Value.ref(state)); // the input reactions now own the state
    return Value.ref(result);
}

// Settle a combinator over an EMPTY input array: all/allSettled fulfill with [], any rejects with
// [] (the spec's AggregateError of reasons is out of subset), race never settles.
fn settle_empty(host: *Host, result: *Promise, kind: value.CombinatorKind) !void {
    if (kind == .race) return; // race([]) never settles
    const items = try host.heap.gpa.alloc(Value, 0);
    const arr = value.new_array(host.heap, items) catch |err| {
        host.heap.gpa.free(items);
        return err;
    };
    const r: Value = Value.ref(arr);
    defer gc.drop(host.heap, r);
    if (kind == .any) {
        try job.reject(host.heap, host.jobs, result, r);
    } else {
        try job.fulfill(host.heap, host.jobs, result, r);
    }
}

fn promise_all(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return combinator(@ptrCast(@alignCast(ctx)), args, .all);
}
fn promise_all_settled(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return combinator(@ptrCast(@alignCast(ctx)), args, .all_settled);
}
fn promise_race(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return combinator(@ptrCast(@alignCast(ctx)), args, .race);
}
fn promise_any(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return combinator(@ptrCast(@alignCast(ctx)), args, .any);
}

// ---- builders ----

pub fn build_promise_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "then", Value.from_native(&promise_then));
    try p.set_named(heap, "catch", Value.from_native(&promise_catch));
    try p.set_named(heap, "finally", Value.from_native(&promise_finally));
    // `constructor` is added by build_promise (it needs the Promise object), forming the
    // Promise <-> Promise.prototype cycle the collector reclaims.
    assert(p.shape.prop_count == 3);
    return p;
}

// Builds the `Promise` constructor object: the reserved construct handler (so `new Promise(...)`
// builds a promise), `length` 1 and `name` "Promise" (built-in arity/name attributes), a
// `prototype` link to `proto` (non-writable/enumerable/configurable, dup'd - kind_proto owns the
// other ref), the resolve/reject/all/allSettled/race/any statics, and the
// `prototype.constructor` back-link. Structurally like the Boolean namespace plus the statics.
pub fn build_promise(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&promise_construct));
    const len_key = try heap.atoms.intern(heap.gpa, "length");
    try value.define(heap, o, len_key, Value.num(1), data_attrs);
    const name_key = try heap.atoms.intern(heap.gpa, "name");
    const name_str: Value = Value.ref(try value.new_string(heap, "Promise"));
    value.define(heap, o, name_key, name_str, data_attrs) catch |err| {
        gc.drop(heap, name_str);
        return err;
    };
    const proto_key = try heap.atoms.intern(heap.gpa, "prototype");
    gc.dup(Value.ref(proto)); // the `prototype` slot owns its own ref
    value.define(heap, o, proto_key, Value.ref(proto), 0) catch |err| {
        gc.drop(heap, Value.ref(proto));
        return err;
    };
    try o.set_named(heap, "resolve", Value.from_native(&promise_resolve));
    try o.set_named(heap, "reject", Value.from_native(&promise_reject));
    try o.set_named(heap, "all", Value.from_native(&promise_all));
    try o.set_named(heap, "allSettled", Value.from_native(&promise_all_settled));
    try o.set_named(heap, "race", Value.from_native(&promise_race));
    try o.set_named(heap, "any", Value.from_native(&promise_any));
    // Promise.prototype.constructor === Promise: the back-link completing the cycle (reclaimed by
    // the collector; both ends are rooted only via the globals + kind_proto).
    gc.dup(Value.ref(o)); // the `constructor` slot owns its own ref on the Promise object
    proto.set_named(heap, "constructor", Value.ref(o)) catch |err| {
        gc.drop(heap, Value.ref(o));
        return err;
    };
    assert(o.shape.prop_count == 10); // construct + length + name + prototype + 6 statics
    return o;
}

/// Registers the `Promise` global plus Promise.prototype (wired into kind_proto[.promise] so a
/// bare promise value resolves then/catch/finally and `p instanceof Promise` walks from it).
/// Opt-in, like every host global.
pub fn register_promise(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_promise_proto(heap); // ref 1; kind_proto takes this ref at the end
    // Covers every fallible step below; set_kind_proto consumes the ref last and infallibly, so
    // this never fires on success. promise_obj keeps its own dup of proto alive.
    errdefer gc.drop(heap, Value.ref(proto));
    const promise_obj = try build_promise(heap, proto);
    try host_iface.define_global(globals, heap, "Promise", Value.ref(promise_obj));
    host_iface.set_kind_proto(heap, .promise, proto);
}

// ----------------------------------------------------------------------------
// tests
// ----------------------------------------------------------------------------

const engine_mod = @import("../engine.zig");
const build_options = @import("build_options");

// Drain `src` and assert the captured console matches `want` line for line. The oracle path
// (run_script) runs on whichever backend the build selects, so the WHOLE suite under
// -Dregister_vm=false exercises the stack VM here and the default register build exercises the
// register VM. The register cross-check (run_register) runs ONLY under a register build: the job
// drain dispatches reaction handlers through the comptime backend branch, so a register-compiled
// reaction cannot be drained on the stack VM (exactly why expect_register_drain_matches gates the
// same way). Each engine's deinit asserts the heap emptied - the leak / promise-cycle oracle.
fn expect_drain(ta: std.mem.Allocator, src: []const u8, want: []const []const u8) !void {
    {
        var e = try engine_mod.Engine.init(ta);
        defer e.deinit();
        try engine_mod.register_std(&e);
        try e.run_script(src);
        try e.run_pending_jobs();
        try expect_console(e.console.items, want, src);
    }
    if (build_options.register_vm) {
        var e = try engine_mod.Engine.init(ta);
        defer e.deinit();
        try engine_mod.register_std(&e);
        try e.run_register(src);
        try e.run_pending_jobs();
        try expect_console(e.console.items, want, src);
    }
}

fn expect_console(got: []const []const u8, want: []const []const u8, src: []const u8) !void {
    std.testing.expectEqual(want.len, got.len) catch |err| {
        std.debug.print("console length mismatch on: {s}\n", .{src});
        return err;
    };
    for (want, got) |w, g| {
        std.testing.expectEqualStrings(w, g) catch |err| {
            std.debug.print("console mismatch on: {s}\n", .{src});
            return err;
        };
    }
}

test "Promise: the synchronous shape battery matches the oracle on both backends" {
    const ta = std.testing.allocator;
    // Every case leaves NO pending job and NO unhandled rejection (a settled promise with no
    // reaction, a pass-through Promise.resolve, a synchronous throw, or pure shape reads), so
    // expect_str_method's heap-baseline follow-up run holds. Both backends must agree
    // byte-for-byte.
    const cases = [_][2][]const u8{
        // constructor arity / name (built-in data attributes).
        .{ "String(Promise.length)", "1" },
        .{ "Promise.name", "Promise" },
        // the prototype is an object carrying the three methods + the constructor back-link.
        .{ "String(typeof Promise.prototype)", "object" },
        .{ "typeof Promise.prototype.then", "function" },
        .{ "typeof Promise.prototype.catch", "function" },
        .{ "typeof Promise.prototype.finally", "function" },
        .{ "String(Promise.prototype.constructor === Promise)", "true" },
        // the statics are bare natives -> typeof "function".
        .{ "typeof Promise.resolve", "function" },
        .{ "typeof Promise.reject", "function" },
        .{ "typeof Promise.all", "function" },
        .{ "typeof Promise.allSettled", "function" },
        .{ "typeof Promise.race", "function" },
        .{ "typeof Promise.any", "function" },
        // new Promise(executor) returns a promise; the executor runs synchronously.
        .{ "String(new Promise(function(res, rej){}) instanceof Promise)", "true" },
        .{ "String(typeof new Promise(function(res, rej){}))", "object" },
        // resolve/reject reach the executor as functions with arity 1.
        .{ "var L; new Promise(function(a, b){ L = a.length; }); String(L)", "1" },
        // Promise.resolve: a promise passes through; a plain value yields a (distinct) promise.
        .{ "String(Promise.resolve(5) instanceof Promise)", "true" },
        .{ "var p = Promise.resolve(5); String(Promise.resolve(p) === p)", "true" },
        .{ "String(Promise.resolve(1) === Promise.resolve(1))", "false" },
        // an empty all/allSettled fulfills (no reaction parked -> no pending job); race([]) stays
        // pending but parks nothing, so the heap-baseline follow-up still holds.
        .{ "String(Promise.all([]) instanceof Promise)", "true" },
        .{ "String(Promise.race([]) instanceof Promise)", "true" },
        // the executor not being callable is a TypeError; a foreign `then` receiver too.
        .{
            "var c=false; try { new Promise(1) } catch(e){ c = e instanceof TypeError } String(c)",
            "true",
        },
        .{
            "var c=false; try { new Promise('x') } catch(e){ c = e instanceof TypeError }" ++
                " String(c)",
            "true",
        },
        .{
            "var c=false; try { Promise.prototype.then.call({}, function(){}) }" ++
                " catch(e){ c = e instanceof TypeError } String(c)",
            "true",
        },
        // the combinators reject a non-array argument as a TypeError (generic iterables out
        // of subset).
        .{
            "var c=false; try { Promise.all(1) } catch(e){ c = e instanceof TypeError }" ++
                " String(c)",
            "true",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Promise: settlement, chaining, and combinators drain to the right values on both backends" {
    const ta = std.testing.allocator;
    // Each registers a reaction (a microtask); run_pending_jobs drains it, so the console captures
    // the settled value. The per-engine deinit leak assert proves the promise graph (and the
    // combinator state / reaction cycles) frees with no leak or double-free.
    try expect_drain(ta, "Promise.resolve(3).then(function(v){ console.log(v); });", &.{"3"});
    try expect_drain(ta, "Promise.reject(7).catch(function(e){ console.log(e); });", &.{"7"});
    // a then-chain threads the value through successive microtasks.
    try expect_drain(
        ta,
        "Promise.resolve(1).then(function(v){ return v + 1; })" ++
            ".then(function(v){ console.log(v); });",
        &.{"2"},
    );
    // a non-callable onFulfilled is a pass-through; the later catch sees the original rejection.
    try expect_drain(
        ta,
        "Promise.reject(4).then(5).catch(function(e){ console.log(e); });",
        &.{"4"},
    );
    // new Promise settled from the executor, both paths.
    try expect_drain(
        ta,
        "new Promise(function(res){ res(42); }).then(function(v){ console.log(v); });",
        &.{"42"},
    );
    try expect_drain(
        ta,
        "new Promise(function(res, rej){ rej('bad'); }).catch(function(e){ console.log(e); });",
        &.{"bad"},
    );
    // resolve adopting a promise: the inner value flows through.
    try expect_drain(
        ta,
        "new Promise(function(res){ res(Promise.resolve(9)); })" ++
            ".then(function(v){ console.log(v); });",
        &.{"9"},
    );
    // Promise.all over promises and over plain values (each Promise.resolve'd).
    try expect_drain(
        ta,
        "Promise.all([Promise.resolve(1), Promise.resolve(2)])" ++
            ".then(function(a){ console.log(a[0] + a[1]); });",
        &.{"3"},
    );
    try expect_drain(
        ta,
        "Promise.all([1, 2, 3]).then(function(a){ console.log(a[0] + a[1] + a[2]); });",
        &.{"6"},
    );
    // all rejects on the first rejection.
    try expect_drain(
        ta,
        "Promise.all([Promise.resolve(1), Promise.reject('x')])" ++
            ".catch(function(e){ console.log(e); });",
        &.{"x"},
    );
    // race settles with the first input; allSettled reports each status; any takes the
    // first fulfill.
    try expect_drain(
        ta,
        "Promise.race([Promise.resolve(10), Promise.resolve(20)])" ++
            ".then(function(v){ console.log(v); });",
        &.{"10"},
    );
    try expect_drain(
        ta,
        "Promise.allSettled([Promise.resolve(1), Promise.reject(2)])" ++
            ".then(function(a){ console.log(a[0].status + a[1].status); });",
        &.{"fulfilledrejected"},
    );
    try expect_drain(
        ta,
        "Promise.any([Promise.reject(1), Promise.resolve(2)])" ++
            ".then(function(v){ console.log(v); });",
        &.{"2"},
    );
}

test "Promise: a throw escaping the executor rejects instead of propagating at new" {
    const ta = std.testing.allocator;
    // The `new` must NOT throw - it returns a rejected promise the catch observes, its reason
    // the thrown value, on both backends.
    try expect_drain(
        ta,
        "new Promise(function(){ throw 9; }).catch(function(e){ console.log(typeof e, e); });",
        &.{"number 9"},
    );
}

test "Promise: a thenable is adopted through a job wherever a promise is resolved with it" {
    const ta = std.testing.allocator;
    try expect_drain(ta,
        \\var E = new Error('e'), th = { then: function (res) { res(5); } }, r = [], calledSync = 'unset';
        \\var bad = {}; Object.defineProperty(bad, 'then', { get: function () { throw E; } });
        \\var late = { then: function () { calledSync = calledSync === 'unset' ? 'sync' : 'async'; } };
        \\Promise.resolve(late); if (calledSync === 'unset') calledSync = 'pending';
        \\var q = Promise.resolve(1).then(function () { return q; });
        \\function t(name, p) { return Promise.resolve(p).then(function (v) { r.push(name + ':' + (typeof v === 'object' ? 'obj' : v)); }, function (e) { r.push(name + '!' + (e === E ? 'E' : e instanceof TypeError ? 'TypeError' : e)); }); }
        \\(async function () {
        \\  await t('then', Promise.resolve(1).then(function () { return th; }));
        \\  await t('catch', Promise.reject(1).catch(function () { return th; }));
        \\  await t('executor', new Promise(function (res) { res(th); }));
        \\  await t('Promise.resolve', Promise.resolve(th));
        \\  await t('await', (async function () { var v = await th; return typeof v + v; })());
        \\  await t('async return', (async function () { return th; })());
        \\  await t('return after await', (async function () { await 0; return th; })());
        \\  await t('getter', Promise.resolve(bad));
        \\  await t('throw after', Promise.resolve({ then: function (res) { res(1); throw E; } }));
        \\  await t('throw', Promise.resolve({ then: function () { throw E; } }));
        \\  await t('first wins', Promise.resolve({ then: function (res, rej) { res(1); res(2); rej(3); } }));
        \\  await t('this', Promise.resolve({ v: 9, then: function (res) { res(this.v); } }));
        \\  await t('nested', Promise.resolve({ then: function (res) { res(th); } }));
        \\  await t('pair used', new Promise(function (res, rej) { res(th); rej(E); }));
        \\  await t('executor throw after', new Promise(function (res) { res(th); throw E; }));
        \\  await t('then throw after', Promise.resolve({ then: function (res) { res(th); throw E; } }));
        \\  await t('not callable', Promise.resolve({ then: 1 }));
        \\  await t('all', Promise.all([th, 2]).then(function (a) { return a.join(); }));
        \\  await t('self', q);
        \\  console.log(r.join(' '), calledSync);
        \\})();
    , &.{"then:5 catch:5 executor:5 Promise.resolve:5 await:number5 async return:5 return after await:5 getter!E throw after:1 throw!E first wins:1 this:9 nested:5 pair used:5 executor throw after:5 then throw after:5 not callable:obj all:5,2 self!TypeError async"});
}

test "build_promise frees every partial allocation and leaks nothing under OOM" {
    // Sweep an injected allocation failure across the whole build. Each partial build must unwind
    // to no live user object; on success the Promise <-> prototype.constructor cycle (rooted only
    // through the dropped builder refs) must be reclaimed by heap.deinit's collection. Every case
    // is the leak oracle (heap.deinit asserts live_count == 0). Mirrors the Boolean OOM sweep.
    var fail_index: usize = 0;
    while (fail_index < 60) : (fail_index += 1) {
        var failing = std.testing.FailingAllocator.init(
            std.testing.allocator,
            .{ .fail_index = fail_index },
        );
        var heap = gc.Heap.init(failing.allocator());
        defer heap.deinit();
        const proto = build_promise_proto(&heap) catch {
            failing.fail_index = std.math.maxInt(usize);
            try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
            continue;
        };
        const built = build_promise(&heap, proto);
        failing.fail_index = std.math.maxInt(usize);
        if (built) |obj| {
            gc.drop(&heap, Value.ref(obj)); // drop the Promise root; the cycle survives to deinit
        } else |err| {
            try std.testing.expect(err == error.OutOfMemory);
        }
        gc.drop(&heap, Value.ref(proto)); // release the proto builder ref either way
    }
}
