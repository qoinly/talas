//! The `Symbol` primitive surface: the callable `Symbol(desc)` factory, the global registry
//! (Symbol.for / Symbol.keyFor), the intrinsic `Symbol.prototype` (toString + description),
//! and the well-known symbol VALUES (Symbol.iterator, ...). The Symbol global is a CALLABLE
//! host object - an object carrying a reserved native call handler - so `Symbol(d)` invokes
//! while `Symbol.for` / `Symbol.iterator` read as ordinary properties. Opt-in, like Math.
//!
//! Property keys are string atoms, so a symbol value cannot key a property: the well-known
//! symbols exist as distinct values but are not usable as object keys, and nothing iterates
//! over them.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");

const Value = value.Value;
const Object = value.Object;
const Symbol = value.Symbol;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const arg_at = common.arg_at;

// The well-known symbols, each a distinct unique symbol value hung off the Symbol global. They
// are values only; a string-atom key model cannot use a symbol as a property key. The list is
// the complete standard set (including `matchAll` and the resource-management `dispose`/
// `asyncDispose`); nothing in the subset iterates or keys on them.
const well_known = [_][]const u8{
    "iterator",    "asyncIterator", "hasInstance",  "toPrimitive",
    "toStringTag", "species",       "match",        "matchAll",
    "replace",     "search",        "split",        "isConcatSpreadable",
    "unscopables", "dispose",       "asyncDispose",
};

// ToPrimitive(obj, string) for a heap OBJECT receiver: probe toString then valueOf (the string
// hint order), invoking the first callable one through the host's VM re-entry and returning its
// OWNED result when it is a primitive (including an actual `undefined` a valueOf yields). Null
// when NEITHER method yields a primitive (or a method threw, swallowed at the boundary) - the
// spec's ToPrimitive TypeError, which the caller raises. A non-primitive intermediate result is
// released before the next probe.
fn to_primitive_string(host: *Host, obj_val: Value) ?Value {
    const obj = obj_val.as(Object);
    const names = value.to_primitive_methods(.string); // {"toString", "valueOf"}
    for (names) |name| {
        const key = host.heap.atoms.lookup(name) orelse continue;
        const method = value.get_method(host.heap, obj, key);
        if (!value.is_callable(method, &host.heap.atoms)) continue;
        const r = host.call_with_this(method, obj_val, &.{}) catch return null;
        if (!r.is(.object) and !r.is(.array)) return r; // a primitive (incl. undefined) wins
        gc.drop(host.heap, r); // a non-primitive: release it and try the next method
    }
    return null;
}

// Symbol(desc): a fresh unique symbol. An undefined description yields a symbol with no
// description; an object description is ToString-coerced through ToPrimitive(string) (which may
// run a user toString/valueOf); a Symbol description (here or as a ToPrimitive result) is the
// ToString TypeError; any other primitive uses value.to_string. `this` is ignored (Symbol is a
// plain factory). The returned symbol is a fresh owned reference. NOT constructable: `new Symbol()`
// is rejected by the VM's new path (a callable object is not a closure -> NotCallable).
fn js_symbol(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const desc_arg = arg_at(args, 0);
    if (desc_arg.is(.undef)) {
        const sym = value.new_symbol(host.heap, null) catch return Value.undef;
        return Value.ref(sym);
    }
    if (desc_arg.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return Value.undef;
    }
    if (desc_arg.is(.object)) {
        const prim = to_primitive_string(host, desc_arg) orelse {
            host.throw_error(.type_error, "Cannot convert object to a primitive value");
            return Value.undef;
        };
        defer gc.drop(host.heap, prim); // release the owned ToPrimitive result after the copy
        if (prim.is(.symbol)) {
            host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
            return Value.undef;
        }
        const text = value.to_string(host.arena, prim) catch return Value.undef;
        const sym = value.new_symbol(host.heap, text) catch return Value.undef; // copies text
        return Value.ref(sym);
    }
    const text = value.to_string(host.arena, desc_arg) catch return Value.undef; // arena scratch
    const sym = value.new_symbol(host.heap, text) catch return Value.undef; // owns its own copy
    return Value.ref(sym);
}

// Symbol.for(key): the registry's symbol for `key`, registering a fresh one on first use, so
// Symbol.for(k) === Symbol.for(k). The key is coerced to a string.
fn symbol_for(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const key = value.to_string(host.arena, arg_at(args, 0)) catch return Value.undef;
    const sym = value.intern_symbol(host.heap, key) catch return Value.undef; // a fresh caller ref
    return Value.ref(sym);
}

// Symbol.keyFor(sym): the registry key under which `sym` was registered (=== its description),
// or undefined if `sym` is not a registry symbol. A bounded linear scan over the registry.
fn symbol_key_for(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const a = arg_at(args, 0);
    if (!a.is(.symbol)) { // spec: a non-symbol argument is a TypeError
        host.throw_error(.type_error, "Symbol.keyFor requires a symbol argument");
        return Value.undef;
    }
    const sym = a.as(Symbol);
    var it = host.heap.symbol_registry.iterator();
    var seen: u32 = 0;
    const bound = host.heap.symbol_registry.count();
    while (it.next()) |entry| {
        assert(seen < bound);
        seen += 1;
        if (entry.value_ptr.* == sym) {
            const s = value.new_string(host.heap, entry.key_ptr.*) catch return Value.undef;
            return Value.ref(s);
        }
    }
    return Value.undef;
}

// Symbol.prototype.toString: "Symbol(desc)" for a symbol receiver (value.to_string yields
// exactly this form). A non-symbol receiver is a TypeError (now raised natively).
fn symbol_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.symbol)) {
        host.throw_error(.type_error, "Symbol.prototype.toString called on a non-symbol");
        return Value.undef;
    }
    const text = value.to_string(host.arena, this) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Symbol.prototype.description: the symbol's description string, or undefined if it has none.
// A METHOD approximation of the spec accessor (the subset models no getters), so it is called
// `sym.description()` rather than read `sym.description`. A non-symbol receiver is a TypeError.
fn symbol_description(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.symbol)) {
        host.throw_error(.type_error, "Symbol.prototype.description called on a non-symbol");
        return Value.undef;
    }
    const d = this.as(Symbol).desc orelse return Value.undef;
    const s = value.new_string(host.heap, d) catch return Value.undef;
    return Value.ref(s);
}

// Symbol.prototype.valueOf: the symbol primitive itself for a symbol receiver (the boxed-symbol
// unwrap). A non-symbol receiver is a TypeError (now raised natively).
fn symbol_value_of(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.symbol)) {
        host.throw_error(.type_error, "Symbol.prototype.valueOf called on a non-symbol");
        return Value.undef;
    }
    assert(this.is(.symbol));
    gc.dup(this); // the returned reference is owned by the caller (the VM drops it)
    return this;
}

pub fn build_symbol_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "toString", Value.from_native(&symbol_to_string));
    try p.set_named(heap, "description", Value.from_native(&symbol_description));
    try p.set_named(heap, "valueOf", Value.from_native(&symbol_value_of));
    // `constructor` is added later by build_symbol (it needs the Symbol object), forming the
    // Symbol <-> Symbol.prototype cycle the collector reclaims.
    assert(p.shape.prop_count == 3);
    return p;
}

// Builds the `Symbol` callable object: the reserved native call handler (so `Symbol(d)`
// dispatches), the for/keyFor statics, a `prototype` link to `proto` (dup'd - kind_proto owns
// the other ref), and the well-known symbol values. Structurally like the Number namespace,
// plus the call handler that makes it invocable.
pub fn build_symbol(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    try o.set_named(heap, value.call_handler_key, Value.from_native(&js_symbol));
    try o.set_named(heap, "for", Value.from_native(&symbol_for));
    try o.set_named(heap, "keyFor", Value.from_native(&symbol_key_for));
    gc.dup(Value.ref(proto)); // the `prototype` slot owns its own ref
    o.set_named(heap, "prototype", Value.ref(proto)) catch |err| {
        gc.drop(heap, Value.ref(proto)); // set keeps the caller's ref on its error path
        return err;
    };
    for (well_known) |name| {
        var buf: [32]u8 = undefined;
        const desc = std.fmt.bufPrint(&buf, "Symbol.{s}", .{name}) catch unreachable;
        const sym = try value.new_symbol(heap, desc); // ref 1, transferred to the slot
        o.set_named(heap, name, Value.ref(sym)) catch |err| {
            gc.drop(heap, Value.ref(sym));
            return err;
        };
    }
    // Symbol.prototype.constructor === Symbol: the back-link completes the constructor/prototype
    // cycle (the collector reclaims it; both ends are rooted only via the globals + kind_proto).
    gc.dup(Value.ref(o)); // the `constructor` slot owns its own ref on the Symbol object
    proto.set_named(heap, "constructor", Value.ref(o)) catch |err| {
        gc.drop(heap, Value.ref(o));
        return err;
    };
    assert(o.shape.prop_count == 4 + well_known.len);
    return o;
}

/// Registers the `Symbol` global (the callable factory + for/keyFor + well-known symbols) plus
/// the intrinsic Symbol.prototype, wired into kind_proto so a primitive symbol resolves its
/// methods. Opt-in, like Math.
pub fn register_symbol(globals: *Globals, heap: *gc.Heap) !void {
    const proto = try build_symbol_proto(heap); // ref 1; kind_proto takes this ref at the end
    // Covers every fallible step below; set_kind_proto consumes the ref last and infallibly,
    // so this never fires on success. symbol_obj keeps its own dup of proto alive.
    errdefer gc.drop(heap, Value.ref(proto));
    const symbol_obj = try build_symbol(heap, proto);
    try host_iface.define_global(globals, heap, "Symbol", Value.ref(symbol_obj));
    host_iface.set_kind_proto(heap, .symbol, proto);
}

test "Symbol: well-known values and prototype methods match the oracle on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // The well-known symbols read as distinct `symbol` values; the prototype carries toString,
    // valueOf, the description method, and the Symbol back-link. Both backends must agree and the
    // heap returns to baseline. (`description` is a METHOD approximation - the subset has no
    // accessors, so it is called `sym.description()` rather than read as a property.)
    const cases = [_][2][]const u8{
        .{ "typeof Symbol.iterator", "symbol" },
        .{ "typeof Symbol.matchAll", "symbol" },
        .{ "typeof Symbol.dispose", "symbol" },
        .{ "typeof Symbol.asyncDispose", "symbol" },
        .{ "typeof Symbol.toPrimitive", "symbol" },
        .{ "Symbol(\"d\").toString()", "Symbol(d)" },
        .{ "String(Symbol(\"d\"))", "Symbol(d)" },
        .{ "Symbol(\"d\").description()", "d" }, // the method approximation of the accessor
        .{ "typeof Symbol.prototype.valueOf", "function" },
        .{ "typeof Symbol(\"x\").valueOf()", "symbol" },
        // valueOf returns the primitive itself; Symbol.for gives a stable identity to compare.
        .{ "String(Symbol.for(\"k\").valueOf() === Symbol.for(\"k\"))", "true" },
        .{ "String(Symbol.prototype.constructor === Symbol)", "true" },
        // Symbol(desc) factory edges: an absent/undefined description renders "Symbol()" and has
        // no description; a non-string description is coerced to a string.
        .{ "Symbol().toString()", "Symbol()" },
        .{ "Symbol(undefined).toString()", "Symbol()" },
        .{ "typeof Symbol().description()", "undefined" },
        .{ "Symbol(123).toString()", "Symbol(123)" },
        // distinct Symbol() calls are never equal; the registry gives Symbol.for a stable identity.
        .{ "String(Symbol(\"a\") === Symbol(\"a\"))", "false" },
        .{ "String(Symbol.for(\"a\") === Symbol.for(\"a\"))", "true" },
        .{ "String(Symbol.for(1) === Symbol.for(\"1\"))", "true" }, // the key is coerced to a string
        // keyFor returns the registry key for a registered symbol, undefined otherwise.
        .{ "Symbol.keyFor(Symbol.for(\"kf\"))", "kf" },
        .{ "String(Symbol.keyFor(Symbol(\"x\")))", "undefined" }, // not a registry symbol
        // generic receivers via Function.prototype.call on the now-first-class native methods.
        .{ "Symbol.prototype.toString.call(Symbol(\"d\"))", "Symbol(d)" },
        .{ "typeof Symbol.prototype.valueOf.call(Symbol(\"x\"))", "symbol" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "Symbol: the spec throw cases surface as catchable errors on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // keyFor on a non-symbol, `new Symbol()`, and a prototype method on a non-Symbol `this` are
    // all TypeErrors. Each is caught and its `name` taken; both backends agree and the heap
    // returns to baseline (the catch binding + thrown error drop on the frame unwind).
    const cases = [_][2][]const u8{
        // Symbol.keyFor on a non-symbol -> TypeError.
        .{ "var r=''; try { Symbol.keyFor(\"x\") } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { Symbol.keyFor(42) } catch(e){ r = e.name } r", "TypeError" },
        // Symbol() with new -> TypeError (Symbol is not a constructor).
        .{ "var r=''; try { new Symbol() } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { new Symbol(\"d\") } catch(e){ r = e.name } r", "TypeError" },
        // a prototype method on a non-Symbol `this` -> TypeError.
        .{ "var r=''; try { Symbol.prototype.toString.call({}) } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { Symbol.prototype.valueOf.call(5) } catch(e){ r = e.name } r", "TypeError" },
        .{ "var r=''; try { Symbol.prototype.description.call(\"x\") } catch(e){ r = e.name } r", "TypeError" },
        // genuine instances, not just name matches.
        .{ "var r=false; try { Symbol.keyFor(1) } catch(e){ r = e instanceof TypeError } String(r)", "true" },
        .{ "var r=false; try { new Symbol() } catch(e){ r = e instanceof TypeError } String(r)", "true" },
        // valid receivers still work (no throw shadows them).
        .{ "var r=''; try { r = Symbol.keyFor(Symbol.for(\"kf2\")) } catch(e){ r = e.name } r", "kf2" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
