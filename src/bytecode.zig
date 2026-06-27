//! Flat bytecode the compiler emits and the VM executes. The VM is a loop over
//! `code` with no recursion: operands live on the VM value stack, locals on a
//! windowed locals stack, and nested functions compile to FnProtos. Each op's
//! stack effect is the contract a reader cannot infer from the name alone.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const limits = @import("limits.zig");

pub const Op = enum(u8) {
    push_const, // operand: constant index -> push the number constants[operand]
    make_string, // operand: constant index -> push a fresh heap string of constants[operand].bytes
    push_undef,
    push_true,
    push_false,
    push_null,
    dup,
    load_local, // operand: slot -> push locals[base + operand]
    store_local, // operand: slot -> locals[base + operand] = pop
    load_capture, // operand: capture index -> push captures[operand]
    load_global, // operand: constant index of name -> push global(name)
    store_global, // operand: constant index of name -> set global(name) = pop
    get_prop, // operand: property atom -> obj = pop, push obj[atom]
    get_index, // pop key, pop obj, push obj[key]
    make_object, // operand: property count -> push an empty object, slots presized to count
    init_prop, // operand: atom -> pop value, set top object's [atom] (the object stays)
    set_prop, // operand: property atom -> pop value, pop obj, obj[atom] = value, push value
    make_array, // operand: count -> pop count values, push them as an array
    make_closure, // operand: proto index -> pop captures, push a closure
    call, // operand: argc -> pop argc args + callee, push result or enter a frame
    call_method, // operand: argc -> pop args + method + receiver, call the method
    add, // pop b, pop a, push a + b (number add, else string concat)
    sub, // pop b, pop a, push toNumber(a) - toNumber(b)
    mul, // pop b, pop a, push toNumber(a) * toNumber(b)
    div, // pop b, pop a, push toNumber(a) / toNumber(b) (IEEE: x/0 -> Infinity)
    mod, // pop b, pop a, push toNumber(a) % toNumber(b) (truncated remainder)
    neg, // pop a, push -toNumber(a)
    lt, // pop b, pop a, push a < b
    gt, // pop b, pop a, push a > b
    le, // pop b, pop a, push a <= b
    ge, // pop b, pop a, push a >= b
    eq, // pop b, pop a, push a === b
    ne, // pop b, pop a, push a !== b
    not, // pop a, push !truthy(a)
    type_of, // pop a, push the JS typeof string of a
    jump, // operand: target ip -> unconditional jump
    jump_if_false, // operand: target ip -> pop, jump if falsy
    jump_if_false_peek, // operand: target ip -> if top is falsy, jump and leave top
    jump_if_true_peek, // operand: target ip -> if top is truthy, jump and leave top
    pop,
    return_, // pop the return value, unwind the frame, push it for the caller
    yield, // pop the yielded value, suspend the generator frame to its coroutine
    await_, // pop the awaited value, suspend the async frame until it settles
    halt, // stop the top-level frame
};

pub const Inst = struct {
    op: Op,
    operand: u32 = 0,
};

// A compile-time constant: a number literal, or the bytes of a string literal /
// a name (load_global/store_global/get_prop). Strings are no longer Values at
// compile time (a heap String needs the runtime heap); make_string builds one.
pub const Constant = union(enum) {
    number: f64,
    bytes: []const u8,
};

/// The global inline cache sentinel: a load_global/store_global slot is unresolved
/// until its first execution caches the engine slot its name resolves to.
pub const global_ic_unresolved: u32 = std.math.maxInt(u32);

/// An N-way polymorphic property inline cache: one per get_prop/set_prop SITE. `atom` is
/// the compile-time property key (the slow-path lookup uses it). A cached id is a STABLE
/// never-reused shape id, not a pointer or a reusable table index, so a freed shape's
/// retired id can only MISS and re-resolve - the refcount GC needs no IC-invalidation hook.
pub const PropCache = struct {
    atom: u32,
    // N-way OWN cache (get AND set). own_shape[w] is a stable receiver shape id; own_slot[w]
    // its own slot. Ways fill left-to-right over [0..own_fill); an empty way holds the
    // sentinel, which no live id can equal, so it can only MISS. own_fill == ic_poly_ways
    // IS the megamorphic state: warming stops, but the warmed ways keep hitting (the hit
    // loop always runs) - only an (N+1)th distinct shape pays the bounded find_slot. Holds
    // ids+slots only: never a *Shape, never a Value, so it adds/drops no refs.
    own_shape: [limits.ic_poly_ways]u64 = @splat(prop_ic_unresolved),
    own_slot: [limits.ic_poly_ways]u32 = @splat(0),
    own_fill: u32 = 0,
    // Depth-1 prototype cache: when the property is INHERITED, proto_shape_id guards
    // the receiver shape and holder_id guards the (frozen) prototype's shape; the
    // holder itself is re-derived live (never a cached pointer), so it cannot dangle.
    proto_shape_id: u64 = prop_ic_unresolved,
    holder_id: u64 = prop_ic_unresolved,
    holder_slot: u32 = 0,

    // Warm a resolved (shape_id -> slot), or no-op once the N ways are full. Idempotent:
    // a set miss can re-derive a shape already cached (two objects transitioning into the
    // same layout), so dedup against the filled prefix before claiming a way. Reached only
    // on a MISS (the cold path), so the dedup scan never touches the steady state.
    pub fn warm_own(self: *PropCache, shape_id: u64, slot: u32) void {
        assert(shape_id != prop_ic_unresolved); // a real id, never the empty sentinel
        assert(self.own_fill <= limits.ic_poly_ways); // monotone, never past the cap
        var w: u32 = 0;
        while (w < self.own_fill) : (w += 1) {
            if (self.own_shape[w] == shape_id) return; // already cached: do not duplicate
        }
        if (self.own_fill == limits.ic_poly_ways) return; // megamorphic: stop warming
        self.own_shape[self.own_fill] = shape_id;
        self.own_slot[self.own_fill] = slot;
        self.own_fill += 1;
    }
};
pub const prop_ic_unresolved: u64 = std.math.maxInt(u64);

pub const Chunk = struct {
    code: []const Inst,
    constants: []const Constant,
    protos: []const FnProto,
    local_count: u32,
    // Per-constant global-slot cache, sized to constants.len: global_ic[operand]
    // holds the engine slot a load_global/store_global at that name-constant
    // resolved to (slots are stable, so no invalidation). Mutable despite the
    // const Chunk - an inline cache that warms during the run.
    global_ic: []u32,
    // Per-site property inline cache: a get_prop/set_prop's operand indexes this.
    // Mutable elements despite the const Chunk - the cache warms during the run.
    prop_ic: []PropCache,
    // Per-constant interned-string cache, sized to constants.len: string_ic[operand]
    // holds the pooled heap String a make_string at that bytes-constant interned, so a
    // repeated literal skips the string-pool hash. Non-owning - the engine string pool
    // owns the ref and never evicts, so the pointer stays valid for the chunk's life.
    string_ic: []?*value.String,
};

pub const FnProto = struct {
    chunk: Chunk,
    param_count: u32,
    capture_count: u32,
    // A generator function's call builds a suspendable coroutine instead of
    // running the body; its frame can yield.
    is_generator: bool = false,
    // An async function's call builds a coroutine + a result promise; its frame
    // can await, and falling off resolves the promise.
    is_async: bool = false,
};

/// A compiled program: the durable home of one run's bytecode. The whole chunk
/// tree (code, constants and their owned name bytes, nested protos, the inline
/// caches) lives in `arena`, NOT the per-run scratch arena that engine.run resets.
/// It is refcounted: the run holds one ref while executing, and every closure made
/// during the run takes a ref, so a closure stored in a global outlives the run -
/// the chunk it dispatches stays valid (mirroring how a heap String outlives the
/// arena). The arena (and the Program cell) free when the last ref drops.
pub const Program = struct {
    arena: std.heap.ArenaAllocator,
    chunk: Chunk = undefined,
    ref_count: u32 = 1,

    pub fn retain(self: *Program) void {
        assert(self.ref_count > 0);
        self.ref_count += 1;
    }

    pub fn release(self: *Program) void {
        assert(self.ref_count > 0);
        self.ref_count -= 1;
        if (self.ref_count == 0) {
            const gpa = self.arena.child_allocator;
            self.arena.deinit();
            gpa.destroy(self);
        }
    }
};
