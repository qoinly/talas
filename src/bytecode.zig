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
    // Boxed-local (shared-cell) ops, emitted only for a captured-and-assigned variable. The
    // declaring frame's slot (or a capturing closure's capture) holds a single-slot heap Cell;
    // every holder shares it, so a write through any is seen by all.
    make_cell, // operand: slot -> locals[slot] = new_cell(locals[slot]) (box a param at entry)
    init_cell, // operand: slot -> v = pop; drop old locals[slot]; locals[slot] = new_cell(v)
    load_cell, // operand: slot -> push dup(locals[slot].cell.value)
    store_cell, // operand: slot -> v = pop; drop cell.value; locals[slot].cell.value = v
    load_capture_cell, // operand: capture index -> push dup(captures[operand].cell.value)
    store_capture_cell, // operand: capture index -> v = pop; drop+set captures[operand].cell.value
    // TDZ (a let/const a closure can reach before its line): its cell is born holding the hole.
    push_hole, // push the TDZ hole (a lexical's entry cell, or a switch's let slot)
    check_hole, // operand: name const -> the ReferenceError when the top value is the hole (kept)
    name_fn, // [key, fn] -> unchanged; an anonymous fn takes ToString(key) (or "[desc]") as its name
    load_capture_cell_tdz, // operand: name const << 16 | capture -> as load_capture_cell; a hole is the ReferenceError
    store_capture_cell_tdz, // operand: name const << 16 | capture -> as store_capture_cell; a hole is the ReferenceError
    throw_tdz, // operand: name const -> the ReferenceError of a use before the declaration's line
    load_self, // push a dup of the currently-executing closure (a named function's self-name)
    load_global, // operand: constant index of name -> push global(name)
    load_global_or_undef, // operand: name constant -> push global(name), or undefined if unbound
    store_global, // operand: constant index of name -> set global(name) = pop
    get_prop, // operand: property atom -> obj = pop, push obj[atom]
    get_index, // pop key, pop obj, push obj[key]
    make_object, // operand: property count -> push an empty object, slots presized to count
    init_prop, // operand: atom -> pop value, set top object's [atom] (the object stays)
    set_prop, // operand: property atom -> pop value, pop obj, obj[atom] = value, push value
    make_array, // operand: count -> pop count values, push them as an array
    // operand: start index -> pop a source array, push a fresh array of source[start..len]
    // (the `[a, ...r]` rest element). A non-array source is a TypeError.
    array_rest,
    // operand: start index -> pop the frame's arguments OBJECT, push a fresh array of its
    // elements [start..argc] (the `...rest` parameter binding).
    args_rest,
    // pop a source object, push a fresh object holding shallow copies of its own enumerable
    // props (the `{a, ...r}` rest, before the bound keys are deleted); a non-object -> TypeError.
    obj_rest,
    dstr_open, // pop a destructuring source, push its opened form (self or iterator)
    dstr_elem, // pop an opened source, push element[operand] (indexed or one step)
    dstr_rest, // pop an opened source, push the rest from element[operand]
    iter_step, // pop an index then an opened source, push a {value, done} step object
    iter_close, // pop an opened for-of source and close its iterator (IteratorClose, normal)
    gen_return_check, // after a yield: jump to operand unless generator.return() resumed the frame
    iter_close_abrupt, // pop an opened for-of source, close its iterator dropping any throw; push undefined
    for_in_keys, // pop source, push a fresh array of enumerable string keys for `for-in`
    arr_push, // pop a value, append it to the array at the top of the stack
    arr_extend, // pop an iterable, splice its elements onto the array at the top
    delegate_open, // pop a yield* delegate, push its opened iterator state
    delegate_step, // pop an opened delegate, push a {value, done} step keeping the done value
    set_index, // pop value, key, target; store target[key] = value; push the value
    define_index, // pop value, key; DEFINE target[key] on the object at the top (literal entry)
    obj_extend, // pop a source, copy its own enumerables onto the object at the top
    class_define, // pop fn, key, target; define a class member (operand: 0 method, 1 get, 2 set)
    class_heritage, // pop the parent, peek the ctor: wire C.prototype onto parent.prototype
    super_call, // pop operand args; run the parent ctor on this frame's instance; unlock this
    super_forward, // run the parent ctor forwarding this frame's arguments object; unlock this
    super_get, // pop the key; read it off the frame's home-object prototype chain
    private_get, // pop key then obj; brand-check the private key, push the property value
    private_set, // pop value, key, obj; brand-check, store, push the value as the result
    private_has, // pop key then obj; push whether obj carries the private brand
    init_accessor, // pop fn, key; merge into the accessor at [key] on the object at the top
    //              (operand: 0 = getter half, 1 = setter half)
    make_closure, // operand: proto index -> pop captures, push a closure
    call, // operand: argc -> pop argc args + callee, push result or enter a frame
    call_method, // operand: argc -> pop args + method + receiver, call the method
    // Spread calls: pop the compiler-built argument ARRAY, re-push its elements, and run the
    // ordinary call path. Arity past call_args_max is a LOUD RangeError, never a clamp.
    call_spread, // pop the args array + callee
    call_method_spread, // pop the args array + method + receiver
    new_op, // operand: argc -> pop argc args + constructor, construct an instance, enter a frame
    load_this, // push a dup of the current frame's `this` binding (undefined in a plain call)
    load_new_target, // push dup(current constructor closure), or undefined outside `new`
    instance_of, // pop ctor, pop x, push (x's prototype chain reaches ctor.prototype)
    in_op, // pop obj, pop key, push (key in obj, own or inherited); non-object obj -> TypeError
    delete_prop, // operand: property atom -> pop obj, remove the own atom, push true
    delete_index, // pop key, pop obj, remove the own key, push true
    add, // pop b, pop a, push a + b (number add, else string concat)
    sub, // pop b, pop a, push toNumber(a) - toNumber(b)
    mul, // pop b, pop a, push toNumber(a) * toNumber(b)
    div, // pop b, pop a, push toNumber(a) / toNumber(b) (IEEE: x/0 -> Infinity)
    mod, // pop b, pop a, push toNumber(a) % toNumber(b) (truncated remainder)
    exp, // pop b, pop a, push toNumber(a) ** toNumber(b) (IEEE pow)
    bit_or, // pop b, pop a, push ToInt32(a) | ToInt32(b)
    bit_xor, // pop b, pop a, push ToInt32(a) ^ ToInt32(b)
    bit_and, // pop b, pop a, push ToInt32(a) & ToInt32(b)
    shl, // pop b, pop a, push ToInt32(a) << (ToUint32(b) & 31)
    shr, // pop b, pop a, push ToInt32(a) >> (ToUint32(b) & 31)
    ushr, // pop b, pop a, push ToUint32(a) >>> (ToUint32(b) & 31)
    neg, // pop a, push -toNumber(a)
    bit_not, // pop a, push ~ToInt32(a)
    lt, // pop b, pop a, push a < b
    gt, // pop b, pop a, push a > b
    le, // pop b, pop a, push a <= b
    ge, // pop b, pop a, push a >= b
    eq, // pop b, pop a, push a === b (strict)
    ne, // pop b, pop a, push a !== b (strict)
    abstract_eq, // pop b, pop a, push a == b (abstract equality)
    abstract_ne, // pop b, pop a, push a != b (abstract inequality)
    not, // pop a, push !truthy(a)
    type_of, // pop a, push the JS typeof string of a
    to_string, // pop a, push ToString(a) (an object coerces via to_primitive, hint string)
    jump, // operand: target ip -> unconditional jump
    jump_if_false, // operand: target ip -> pop, jump if falsy
    jump_if_false_peek, // operand: target ip -> if top is falsy, jump and leave top
    jump_if_true_peek, // operand: target ip -> if top is truthy, jump and leave top
    jump_if_not_nullish_peek, // operand: target ip -> if top is not null/undefined, jump, leave top
    jump_if_nullish_peek, // operand: target ip -> if top is null/undefined, jump and leave top
    pop,
    return_, // pop the return value, unwind the frame, push it for the caller
    yield, // pop the yielded value, suspend the generator frame to its coroutine
    await_, // pop the awaited value, suspend the async frame until it settles
    push_handler, // operand: catch_pc -> open a try region recording {fp, catch_pc, sp}
    pop_handler, // discard the top handler (the try body completed normally)
    throw_, // pop the value; unwind to the top handler's catch, else raise it uncaught
    halt, // stop the top-level frame
};

pub const Inst = struct {
    op: Op,
    operand: u32 = 0,
};

// The register-backend op set: a 3-address VM whose registers form a windowed frame
// (named locals low, temporaries above), so an op reads borrowed registers and writes
// one - no push/pop. Field-decoded (op u8 + three u16) into an 8-byte RInst. A register
// field (dst/a/b) is FRAME-RELATIVE (the VM adds the frame base); a non-register field is a
// constant index, a property-IC site, a code target, a count, a proto index, or a capture
// index.
pub const ROp = enum(u8) {
    // Immediates / constants.
    r_const, // reg[dst] = constants[a].number   (a number immediate)
    r_make_string, // reg[dst] = pooled/new String of constants[a].bytes (string_ic[a])
    r_undef, // reg[dst] = undefined
    r_true, // reg[dst] = true
    r_false, // reg[dst] = false
    r_null, // reg[dst] = null
    // Data movement.
    r_mov, // reg[dst] = dup(reg[a])          (dups a live source: R4)
    r_load_capture, // reg[dst] = dup(captures[a])     (dups a live capture: R4)
    // Boxed-local (shared-cell) ops, emitted only for a captured-and-assigned variable. A
    // boxed local's register holds a single-slot heap Cell shared with every capturing closure.
    r_make_cell, // reg[dst] = new_cell(MOVE reg[dst])         (box a param at frame entry)
    r_init_cell, // reg[dst] = new_cell(MOVE reg[a]); drops old reg[dst]   (a boxed var decl)
    r_load_cell, // reg[dst] = dup(reg[a].cell.value)          (R4: read a boxed local)
    r_store_cell, // reg[dst].cell.value = dup(reg[a])    (write a boxed local; dst holds the cell)
    r_load_capture_cell, // reg[dst] = dup(captures[a].cell.value)   (read a boxed capture)
    r_store_capture_cell, // captures[a].cell.value = dup(reg[b])    (write a boxed capture)
    r_hole, // reg[dst] = the TDZ hole (a lexical's entry cell, or a switch's let slot)
    r_check_hole, // a = reg, b = name const: the ReferenceError when reg[a] is the hole
    r_name_fn, // a = fn reg, b = key reg: an anonymous fn takes ToString(key) (or "[desc]") as its name
    r_load_capture_cell_tdz, // as r_load_capture_cell, b = name const; a hole is the ReferenceError
    r_store_capture_cell_tdz, // as r_store_capture_cell, dst = name const; a hole is the ReferenceError
    r_throw_tdz, // a = name const: the ReferenceError of a use before the declaration's line
    r_load_self, // reg[dst] = dup(the currently-executing closure)   (a named function's self-name)
    // Globals (via the chunk's global_ic, keyed on the name-constant index).
    r_load_global, // reg[dst] = dup(global via global_ic[a])           (R4)
    r_load_global_or_undef, // reg[dst] = dup(global via global_ic[a]), or undefined if unbound (R4)
    r_store_global, // global(constants[dst].bytes) = dup(reg[a])   (register keeps its ref)
    // Property and index access (via the chunk's prop_ic, keyed on the site in b).
    r_get_prop, // reg[dst] = dup(reg[a].prop) via prop_ic[b]            (R4)
    r_get_index, // reg[dst] = dup(reg[a][reg[b]])                       (R4)
    r_make_object, // reg[dst] = new object, slots presized to a
    r_init_prop, // reg[dst][prop_ic[b].atom] = dup(reg[a])             (the value stays in reg[a])
    r_set_prop, // reg[dst][prop_ic[b].atom] = dup(reg[a])    (reg[a] is the result)
    r_make_array, // reg[dst] = array MOVE'd from reg[a..a+b]; sources nulled (R8); dst may == a
    // reg[dst] = a fresh array of reg[a][b..len] (the `[a, ...r]` rest; b is the start index, an
    // immediate). reg[a] must be an array, else a TypeError.
    r_array_rest,
    // reg[dst] = a fresh object of reg[a]'s own enumerable props (the `{a, ...r}` rest, before
    // the bound keys are deleted). reg[a] must be an object, else a TypeError.
    r_obj_rest,
    r_dstr_open, // reg[dst] = the opened destructuring source of reg[a]
    r_dstr_elem, // reg[dst] = element[b] of the opened source reg[a]
    r_dstr_rest, // reg[dst] = the rest from element[b] of the opened source reg[a]
    r_iter_step, // reg[dst] = a {value, done} step of opened source reg[a] at index reg[b]
    r_iter_close, // close the iterator of opened for-of source reg[a] (IteratorClose, normal)
    r_gen_return_check, // after a yield: jump to a unless generator.return() resumed the frame
    r_iter_close_abrupt, // close the iterator of opened source reg[a] dropping any throw; reg[dst] = undefined
    r_for_in_keys, // reg[dst] = a fresh array of enumerable string keys for reg[a]
    r_arr_push, // append reg[b] to the array reg[a]
    r_arr_extend, // splice iterable reg[b]'s elements onto the array reg[a]
    r_delegate_open, // reg[dst] = the opened delegate iterator state of reg[a]
    r_delegate_step, // reg[dst] = a {value, done} step of delegate reg[a], keeping the done value
    r_set_index, // store reg[dst][reg[a]] = reg[b] (dst is READ: the target register)
    r_obj_extend, // copy source reg[a]'s own enumerables onto the object reg[dst]
    r_class_method, // define method reg[b] at key reg[a] on target reg[dst], non-enumerable
    r_class_getter, // merge getter reg[b] at key reg[a] on target reg[dst], non-enumerable
    r_class_setter, // merge setter reg[b] at key reg[a] on target reg[dst], non-enumerable
    r_class_heritage, // wire ctor reg[dst]'s prototype chain onto parent reg[a]
    r_super_call, // run the parent ctor with args reg[a..a+b] on this frame's instance
    r_super_forward, // run the parent ctor forwarding the arguments object reg[a]
    r_super_get, // reg[dst] = the home-object prototype's property at key reg[a]
    r_private_get, // reg[dst] = brand-checked private read of reg[a] at key reg[b]
    r_private_set, // brand-checked private store reg[dst][reg[a]] = reg[b] (dst is READ)
    r_private_has, // reg[dst] = whether reg[a] carries the private brand for key reg[b]
    r_define_index, // DEFINE reg[dst][reg[a]] = reg[b] (a literal's computed entry)
    r_init_getter, // merge reg[b] as the getter of accessor reg[dst][reg[a]]
    r_init_setter, // merge reg[b] as the setter of accessor reg[dst][reg[a]]
    // Calls, returns, closures (the register-window calling convention).
    r_call, // callee=reg[a], args=reg[a+1..a+1+b]; result -> reg[dst] after the callee unwinds
    r_call_method, // recv=reg[a]=this, method=reg[a+1], args=reg[a+2..a+2+b]; result -> reg[dst]
    // Spread calls: the argument ARRAY sits in the window's first arg slot; the VM re-expands
    // it in place (the compiler reserved the full call_args_max area) and runs the ordinary
    // window call. Arity past call_args_max is a LOUD RangeError, never a clamp.
    r_call_spread, // callee=reg[a], args array=reg[a+1]; result -> reg[dst]
    r_call_method_spread, // recv=reg[a], method=reg[a+1], args array=reg[a+2]; result -> reg[dst]
    r_new, // ctor=reg[a], args=reg[a+1..a+1+b]; the new instance is `this`; result -> reg[dst]
    r_load_this, // reg[dst] = dup(the current frame's `this`); undefined in a plain call
    r_load_new_target, // reg[dst] = dup(current constructor closure), or undefined outside `new`
    r_return, // MOVE reg[a] out, pop the frame, deliver it to the caller's result register
    r_make_closure, // reg[dst] = closure(protos[a]); MOVE reg[b..] into the captures (R8)
    // Arithmetic (numeric coercion via ToNumber, except r_add).
    r_add, // reg[dst] = reg[a] + reg[b]       (number add, else string concat)
    r_sub, // reg[dst] = ToNumber(a) - ToNumber(b)
    r_mul, // reg[dst] = ToNumber(a) * ToNumber(b)
    r_div, // reg[dst] = ToNumber(a) / ToNumber(b)   (IEEE: x/0 -> +/-Infinity)
    r_mod, // reg[dst] = ToNumber(a) % ToNumber(b)   (truncated remainder; %0 -> NaN)
    r_exp, // reg[dst] = ToNumber(a) ** ToNumber(b)  (IEEE pow)
    r_bit_or, // reg[dst] = ToInt32(a) | ToInt32(b)
    r_bit_xor, // reg[dst] = ToInt32(a) ^ ToInt32(b)
    r_bit_and, // reg[dst] = ToInt32(a) & ToInt32(b)
    r_shl, // reg[dst] = ToInt32(a) << (ToUint32(b) & 31)
    r_shr, // reg[dst] = ToInt32(a) >> (ToUint32(b) & 31)
    r_ushr, // reg[dst] = ToUint32(a) >>> (ToUint32(b) & 31)
    r_neg, // reg[dst] = -ToNumber(reg[a])
    r_bit_not, // reg[dst] = ~ToInt32(reg[a])
    // Comparison / equality / logical-not / typeof.
    r_lt, // reg[dst] = reg[a] <  reg[b]
    r_gt, // reg[dst] = reg[a] >  reg[b]
    r_le, // reg[dst] = reg[a] <= reg[b]
    r_ge, // reg[dst] = reg[a] >= reg[b]
    r_eq, // reg[dst] = reg[a] === reg[b] (strict)
    r_ne, // reg[dst] = reg[a] !== reg[b] (strict)
    r_abstract_eq, // reg[dst] = reg[a] == reg[b] (abstract equality)
    r_abstract_ne, // reg[dst] = reg[a] != reg[b] (abstract inequality)
    r_instanceof, // reg[dst] = (reg[a]'s prototype chain reaches reg[b].prototype)
    r_in, // reg[dst] = (reg[a] in reg[b], own or inherited); non-object reg[b] -> TypeError
    r_delete_prop, // reg[dst] = true after removing own prop_ic[b].atom from reg[a]
    r_delete_index, // reg[dst] = true after removing own key reg[b] from reg[a]
    r_not, // reg[dst] = !truthy(reg[a])
    r_type_of, // reg[dst] = new String of reg[a]'s typeof name
    r_to_string, // reg[dst] = ToString(reg[a]) (an object coerces via to_primitive, hint string)
    // Control flow (fuel-checked at the back-edge, exactly as the stack VM).
    r_jump, // ip = a
    r_jump_if_false, // ip = (reg[a] falsy)  ? b : ip+1
    r_jump_if_true, // ip = (reg[a] truthy) ? b : ip+1
    r_jump_if_not_nullish, // ip = (reg[a] not null/undefined) ? b : ip+1
    r_jump_if_nullish, // ip = (reg[a] null/undefined) ? b : ip+1
    r_args_rest, // reg[dst] = fresh array of arguments-object reg[a]'s elements [b..]
    // Coroutines (generators / async). A SPLIT-SAVE suspend: the compiler materializes the
    // operand into the top temp t with dst == a == t and b == seg_len (the count of live
    // registers below t), so reg[a] maps to the stack VM's value-stack top and
    // reg[param_count..][0..seg_len] to its saved value-stack segment. On resume the sent /
    // settled value lands in reg[dst] (the slot the suspend zeroed).
    r_yield, // yield reg[a]; suspend the frame into its coroutine; resume sent -> reg[dst]
    r_await, // await reg[a]; register the resume, suspend; on settle the value -> reg[dst]
    r_push_handler, // dst=catch_reg, a=catch_pc -> open a try region recording {fp, catch_pc, dst}
    r_pop_handler, // discard the top handler (the try body completed normally)
    r_throw, // a=value reg -> unwind to the top handler's catch (reg[a]->catch_reg), else raise
    r_halt, // stop; the completion value is reg[a]
};

// 8 bytes, field-decoded (op u8 + three u16). No bit-packing, no shifts on the hot path.
pub const RInst = struct {
    op: ROp,
    dst: u16 = 0,
    a: u16 = 0,
    b: u16 = 0,
};

comptime {
    assert(@sizeOf(RInst) <= 8);
}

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

// A module-frame seed: the engine writes `cell` into root-frame local
// `slot` before the first instruction (imports and exported bindings).
// One shared type - both VMs take seed slices from the same builder.
pub const CellSeed = struct { slot: u32, cell: *value.Cell };

// Bump in the SAME commit as any Inst/RInst/Constant/Chunk/Meta layout
// change - a stale stamp silently replays incompatible cached bytecode.
pub const chunk_format_version: u32 = 1;

/// Where a call or `new` sits in a chunk and how its callee was written, for the message of
/// the TypeError when that callee is not callable ("o.x is not a function"). Read only then.
pub const CallSite = struct { pc: u32, start: u32, len: u32 };

pub const Chunk = struct {
    code: []const Inst,
    constants: []const Constant,
    protos: []const FnProto,
    local_count: u32,
    // Leading local slots the ENGINE seeds with module cells before the
    // first instruction (imports; exported bindings ride cells too and
    // seed by slot). The compiler never emits init_cell for a seeded
    // slot. Zero for every non-module chunk.
    import_count: u32 = 0,
    // The register backend's parallel code stream and frame-window size. The stack
    // backend leaves these at their defaults (it reads `code`/`local_count` and never
    // touches `reg_code`); a register chunk leaves `code` empty and carries its program
    // in `reg_code`, the watermark-allocated window sized to `reg_count` (the Lua
    // maxstacksize). Additive defaults so every existing stack-chunk initializer is
    // unchanged.
    reg_code: []const RInst = &.{},
    reg_count: u32 = 0,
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
    // The chunk's calls in code order (ascending pc): each callee's source text.
    call_sites: []const CallSite = &.{},
    // Every site's text, end to end (one buffer per chunk: recording a call allocates nothing
    // of its own); a site is call_text[start..][0..len].
    call_text: []const u8 = "",

    /// The callee text of the call or `new` instruction at `pc`, if the compiler recorded one.
    pub fn call_site_text(self: *const Chunk, pc: u32) ?[]const u8 {
        var lo: usize = 0;
        var hi: usize = self.call_sites.len;
        while (lo < hi) {
            const mid = lo + (hi - lo) / 2;
            const at = self.call_sites[mid].pc;
            if (at == pc) {
                const site = self.call_sites[mid];
                return self.call_text[site.start..][0..site.len];
            }
            if (at < pc) lo = mid + 1 else hi = mid;
        }
        return null;
    }
};

pub const FnProto = struct {
    chunk: Chunk,
    param_count: u32,
    capture_count: u32,
    arguments_slot: u32 = std.math.maxInt(u32),
    // A generator function's call builds a suspendable coroutine instead of
    // running the body; its frame can yield.
    is_generator: bool = false,
    // A derived-class constructor enters with `this` locked until super() runs.
    is_derived_ctor: bool = false,
    // An async function's call builds a coroutine + a result promise; its frame
    // can await, and falling off resolves the promise.
    is_async: bool = false,
    // An arrow function: it has no `this` of its own, so its closure keeps the `this` of the
    // frame that made it and every call enters with that one, whatever the call passes.
    is_arrow: bool = false,
    // The function's own `name` (declared, or inferred from the binding or key an anonymous
    // function is first given to) and `length` (ExpectedArgumentCount); the name's bytes live
    // in the program arena.
    name: []const u8 = "",
    length: u32 = 0,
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
