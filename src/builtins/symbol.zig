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
// are values only; a string-atom key model cannot use a symbol as a property key.
const well_known = [_][]const u8{
    "iterator",    "asyncIterator", "hasInstance",        "toPrimitive",
    "toStringTag", "species",       "match",              "replace",
    "search",      "split",         "isConcatSpreadable", "unscopables",
};

// Symbol(desc): a fresh unique symbol. An undefined description yields a symbol with no
// description; any other argument is coerced to a string. `this` is ignored (Symbol is a plain
// factory). The returned symbol is a fresh owned reference. NOT constructable: `new Symbol()`
// is rejected by the VM's new path (a callable object is not a closure -> NotCallable).
fn js_symbol(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const desc_arg = arg_at(args, 0);
    if (desc_arg.is(.undef)) {
        const sym = value.new_symbol(host.heap, null) catch return Value.undef;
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
    if (!a.is(.symbol)) return Value.undef; // spec: TypeError; a native cannot throw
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
// exactly this form). A non-symbol receiver is undefined (a TypeError in the spec).
fn symbol_to_string(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.symbol)) return Value.undef;
    const text = value.to_string(host.arena, this) catch return Value.undef;
    const s = value.new_string(host.heap, text) catch return Value.undef;
    return Value.ref(s);
}

// Symbol.prototype.description: the symbol's description string, or undefined if it has none.
// A METHOD approximation of the spec accessor (the subset models no getters), so it is called
// `sym.description()` rather than read `sym.description`.
fn symbol_description(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.symbol)) return Value.undef;
    const d = this.as(Symbol).desc orelse return Value.undef;
    const s = value.new_string(host.heap, d) catch return Value.undef;
    return Value.ref(s);
}

pub fn build_symbol_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "toString", Value.from_native(&symbol_to_string));
    try p.set_named(heap, "description", Value.from_native(&symbol_description));
    assert(p.shape.prop_count == 2);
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
