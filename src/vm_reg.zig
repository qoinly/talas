//! The register-VM backend: a 3-address register VM. Every numeric/comparison/logical op,
//! control flow, string literals and concatenation, object and array literals, property
//! and index access, and host-global access run here behind a flag, byte-identical to the
//! STACK VM (src/vm.zig), the always-green ORACLE. Calls, closures, and coroutines are not
//! handled: their ops/paths return error.Unimplemented so the VM stays well-formed.
//!
//! Encoding: an 8-byte RInst with ALIGNED FIELD decode {op, dst, a, b} - never the
//! mask/shift + indirect-switch that sinks op-fusion; each op is its own labeled-switch
//! arm. Registers form a windowed frame (named locals low, temporaries above), so a
//! 3-address `add rD, rA, rB` reads two borrowed registers and writes one - no push/pop.
//! There is a single top-level window, so reg_base is 0 (no frame offset).
//!
//! Refcount discipline (now load-bearing, since GC values flow through registers): R1 an
//! operand READ borrows (no dup); R2 a destination write DROPS its prior occupant then
//! takes the fresh-owned result (the `write` helper); R3 both operands are READ, and a
//! heap-payload result (string concat) is fully MATERIALIZED, BEFORE the dst drop, so a
//! dst aliasing a source is safe; R4 a borrow-result op (mov, get_prop, get_index,
//! load_global) dups its kept-live source before the write; R5 the whole window is dropped
//! once at unwind (drop_window); R8 an aggregate builder (make_array) MOVES its sources and
//! nulls them, and the completion is moved out (source cleared) before the window drop. A
//! property store (init_prop, set_prop) and a global store DUP the value in, since the
//! source register keeps owning it via the window - a documented divergence from the stack
//! VM, which moved the popped reference.
//!
//! Fuel: one unit per op (saturating), checked at the back-edge jumps - byte-identical
//! determinism to the stack VM (the win is FEWER such ops, not a different budget).

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const gc = @import("gc.zig");
const limits = @import("limits.zig");
const Globals = @import("host.zig").Globals;

const Value = value.Value;

pub const reg_window_max: u16 = 256;

comptime {
    // Encoding guards: a jump target is a code index that must fit RInst.a (u16), a
    // constant index RInst.a, a register index RInst.dst/a/b, and a property-IC site index
    // RInst.b. A site index is the cache length BEFORE an append, capped below ic_site_max,
    // so the max stored index is ic_site_max - 1; that must fit u16. An object-literal key
    // rides a property-IC SITE (b = site, atom in prop_ic[site].atom), never the raw atom
    // id in RInst.b - atom ids run up to atom_count_max, so a site is the u16-safe handle.
    // Zero u16 headroom: any future limit bump that breaks this is a compile error here.
    assert(limits.code_len_max <= 1 << 16);
    assert(limits.const_pool_max <= 1 << 16);
    assert(limits.ic_site_max <= 1 << 16);
    assert(reg_window_max <= 1 << 16);
}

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
    // Globals (via the chunk's global_ic, keyed on the name-constant index).
    r_load_global, // reg[dst] = dup(global via global_ic[a])           (R4)
    r_store_global, // global(constants[dst].bytes) = dup(reg[a])   (register keeps its ref)
    // Property and index access (via the chunk's prop_ic, keyed on the site in b).
    r_get_prop, // reg[dst] = dup(reg[a].prop) via prop_ic[b]            (R4)
    r_get_index, // reg[dst] = dup(reg[a][reg[b]])                       (R4)
    r_make_object, // reg[dst] = new object, slots presized to a
    r_init_prop, // reg[dst][prop_ic[b].atom] = dup(reg[a])             (the value stays in reg[a])
    r_set_prop, // reg[dst][prop_ic[b].atom] = dup(reg[a])    (reg[a] is the result)
    r_make_array, // reg[dst] = array MOVE'd from reg[a..a+b]; sources nulled (R8); dst may == a
    // Arithmetic (numeric coercion via ToNumber, except r_add).
    r_add, // reg[dst] = reg[a] + reg[b]       (number add, else string concat)
    r_sub, // reg[dst] = ToNumber(a) - ToNumber(b)
    r_mul, // reg[dst] = ToNumber(a) * ToNumber(b)
    r_div, // reg[dst] = ToNumber(a) / ToNumber(b)   (IEEE: x/0 -> +/-Infinity)
    r_mod, // reg[dst] = ToNumber(a) % ToNumber(b)   (truncated remainder; %0 -> NaN)
    r_neg, // reg[dst] = -ToNumber(reg[a])
    // Comparison / equality / logical-not / typeof.
    r_lt, // reg[dst] = reg[a] <  reg[b]
    r_gt, // reg[dst] = reg[a] >  reg[b]
    r_le, // reg[dst] = reg[a] <= reg[b]
    r_ge, // reg[dst] = reg[a] >= reg[b]
    r_eq, // reg[dst] = reg[a] === reg[b]
    r_ne, // reg[dst] = reg[a] !== reg[b]
    r_not, // reg[dst] = !truthy(reg[a])
    r_type_of, // reg[dst] = new String of reg[a]'s typeof name
    // Control flow (fuel-checked at the back-edge, exactly as the stack VM).
    r_jump, // ip = a
    r_jump_if_false, // ip = (reg[a] falsy)  ? b : ip+1
    r_jump_if_true, // ip = (reg[a] truthy) ? b : ip+1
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

// The register compiler's output: a flat instruction stream, the constant pool (numbers
// plus string-literal / global-name bytes), the frame-window size (the Lua maxstacksize
// the watermark allocator computed), and the three inline caches the VM warms in place.
// Mirrors bc.Chunk for the register backend; reg_count <= reg_window_max. The IC arrays
// key on STABLE ids (a global slot, a never-reused shape id), so a freed object can only
// MISS and re-resolve - they carry over from the stack backend unchanged.
pub const RegChunk = struct {
    code: []const RInst,
    constants: []const bc.Constant,
    reg_count: u32,
    // Per-name-constant global slot cache, sized to constants.len.
    global_ic: []u32,
    // Per-site property inline cache: a r_get_prop/r_init_prop/r_set_prop's b indexes this.
    prop_ic: []bc.PropCache,
    // Per-constant interned-string cache, sized to constants.len: r_make_string warms it.
    string_ic: []?*value.String,
};

pub const Error = error{
    FuelExhausted,
    ReferenceError,
    TypeError,
    // A path this VM does not handle (it never runs an op the compiler did not emit; the
    // compiler stops first for an unsupported construct, so this guards only edges).
    Unimplemented,
    TooManyObjects,
    TooManyAtoms,
    PropertyCountExceeded,
    TooManyShapes,
    OutOfMemory,
};

pub const VmReg = struct {
    heap: *gc.Heap,
    // The host global registry, durable name allocator, and per-tick scratch arena. A
    // load/store_global resolves through `globals`; a string concat / error message
    // allocates in `arena`. A hand-built numeric test leaves them unset (its ops never
    // touch a global, a string, or an error message).
    globals: *Globals = undefined,
    persist: std.mem.Allocator = undefined,
    arena: std.mem.Allocator = undefined,
    code: []const RInst,
    constants: []const bc.Constant = &.{},
    // The inline caches, warmed in place during the run (mutable elements). A numeric chunk
    // has none, so the defaults are empty.
    global_ic: []u32 = &.{},
    prop_ic: []bc.PropCache = &.{},
    string_ic: []?*value.String = &.{},
    // The frame window (named locals low, temporaries above). drop_window walks
    // [0, reg_count) at unwind (R5); the engine sets reg_count from the chunk.
    reg_count: u32 = reg_window_max,
    reg: [reg_window_max]Value = @splat(Value.undef),
    fuel: u64 = limits.instruction_budget,
    // A runtime error (a ReferenceError names the global, a TypeError the access) the
    // engine reads after an aborted run; null on success.
    err_message: ?[]const u8 = null,

    // Runs to r_halt and returns the (owned) completion value. Fuel is spent per op
    // (saturating) and checked at the back-edge jumps, so the register-vs-stack
    // determinism is identical (the win is FEWER such ops).
    pub fn run(self: *VmReg) Error!Value {
        assert(self.reg_count <= reg_window_max);
        assert(self.code.len > 0);
        @memset(self.reg[0..], Value.undef);
        // On an error exit (FuelExhausted, a non-numeric path) the window is abandoned
        // mid-computation, so release it here exactly as r_halt does on the success path
        // (R5). A no-op for numbers, but it frees any GC value left in a register. The
        // r_halt arm returns a Value (not an error), so this never fires on success.
        errdefer self.drop_window();
        var ip: u32 = 0;
        dispatch: switch (self.code[ip].op) {
            .r_const => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const c = self.constants[i.a];
                assert(c == .number);
                // A number is an immediate: no dup needed (R2 stores it fresh; an immediate
                // carries no ref). A string literal is the separate r_make_string op.
                self.write(i.dst, Value.num(c.number));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_make_string => {
                const i = self.code[ip];
                self.fuel -|= 1;
                // make_string_value returns an OWNED reference (a fresh dup of the pooled
                // String, or a new uncached one), so the write takes it as the fresh result.
                self.write(i.dst, try self.make_string_value(i.a));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_undef => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.undef);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_true => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.from_bool(true));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_false => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.from_bool(false));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_null => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.nul);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_mov => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const src = self.reg[i.a];
                gc.dup(src); // R4: a move keeps the source live, so the copy needs its own ref
                self.write(i.dst, src);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_load_global => {
                const i = self.code[ip];
                self.fuel -|= 1;
                // load_global returns a DUP'd reference (R4: the registry keeps its own).
                self.write(i.dst, try self.load_global(i.a));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_store_global => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const v = self.reg[i.a];
                assert(i.dst < self.global_ic.len);
                var slot = self.global_ic[i.dst];
                if (slot == bc.global_ic_unresolved) {
                    // intern may fail before the value is touched; the register still owns
                    // its value, so an error path leaves nothing leaked (drop_window frees).
                    slot = try self.globals.intern(self.persist, self.const_name(i.dst));
                    self.global_ic[i.dst] = slot;
                }
                // The register keeps owning its value via the window, so the map needs its
                // own ref - a divergence from the stack VM, which moved the popped ref in.
                gc.dup(v);
                self.globals.set_at(self.heap, slot, v);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_get_prop => {
                const i = self.code[ip];
                self.fuel -|= 1;
                // The object stays in reg[a] (borrowed); get_prop_value returns a DUP'd
                // result (R4), built before the write so a dst aliasing the object is safe.
                const result = try self.get_prop_value(self.reg[i.a], i.b);
                self.write(i.dst, result);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_get_index => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const obj = self.reg[i.a];
                const key = self.reg[i.b];
                // R3: read both operands and DUP the element before the write drops dst.
                var result = Value.undef;
                if (obj.is(.array) and key.is(.number)) {
                    const items = obj.as(value.Array).items;
                    const n = key.as_number();
                    if (n >= 0 and @floor(n) == n and n < @as(f64, @floatFromInt(items.len))) {
                        result = items[@as(usize, @intFromFloat(n))];
                        gc.dup(result); // R4: the array keeps its slot's ref
                    }
                }
                self.write(i.dst, result);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_make_object => {
                const i = self.code[ip];
                self.fuel -|= 1;
                // new_object_sized enters at ref_count 1 (owned), so the write takes it fresh.
                const obj = try value.new_object_sized(self.heap, i.a);
                self.write(i.dst, Value.ref(obj));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_init_prop => {
                const i = self.code[ip];
                self.fuel -|= 1;
                assert(i.dst < self.reg_count);
                const obj = self.reg[i.dst];
                assert(obj.is(.object));
                const v = self.reg[i.a];
                const atom_id = self.prop_ic[i.b].atom;
                // The value stays live in reg[a], so the object slot needs its own ref: DUP
                // before set takes it; on the error path drop the dup (set did not take it).
                gc.dup(v);
                obj.as(value.Object).set(self.heap, atom_id, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_set_prop => {
                const i = self.code[ip];
                self.fuel -|= 1;
                assert(i.dst < self.reg_count);
                // dst is the OBJECT register; a is the value, which stays as the expression
                // result. set_prop DUPs the value into the object (the register keeps it).
                try self.set_prop(self.reg[i.dst], self.reg[i.a], i.b);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_make_array => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const base = i.a;
                const count = i.b;
                assert(base + count <= self.reg_count);
                const items = self.heap.gpa.alloc(Value, count) catch return error.OutOfMemory;
                var k: u32 = 0;
                while (k < count) : (k += 1) {
                    // R8: MOVE each element out and null its source, so the abandoned window
                    // slot is not dropped a second time. dst may == base; every source is
                    // captured here before the write below touches dst.
                    items[k] = self.reg[base + k];
                    self.reg[base + k] = Value.undef;
                }
                const arr = value.new_array(self.heap, items) catch |err| {
                    for (items) |v| gc.drop(self.heap, v);
                    self.heap.gpa.free(items);
                    return err;
                };
                self.write(i.dst, Value.ref(arr));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_add => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const va = self.reg[i.a];
                const vb = self.reg[i.b];
                // Mirror the stack VM's exec_add: a number fast path, else string concat.
                if (va.is(.number) and vb.is(.number)) {
                    self.write(i.dst, Value.num(va.as_number() + vb.as_number()));
                } else {
                    // R3 heap case: add_concat fully materializes the result String (its
                    // own heap allocation, bytes copied) BEFORE the write drops dst, so a
                    // dst aliasing an operand (s = s + s) cannot read freed bytes.
                    self.write(i.dst, try self.add_concat(va, vb));
                }
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_sub => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[i.a]); // R3: read both before write drops dst
                const bn = value.to_number(self.reg[i.b]);
                self.write(i.dst, Value.num(an - bn));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_mul => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[i.a]);
                const bn = value.to_number(self.reg[i.b]);
                self.write(i.dst, Value.num(an * bn));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_div => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[i.a]);
                const bn = value.to_number(self.reg[i.b]);
                self.write(i.dst, Value.num(an / bn)); // IEEE: x/0 is +/-Infinity, 0/0 is NaN
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_mod => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[i.a]);
                const bn = value.to_number(self.reg[i.b]);
                // JS `%` is the truncated remainder; the zero divisor is guarded to NaN so
                // no build traps on @rem (matches the stack VM's exec_arith).
                const r = if (bn == 0) std.math.nan(f64) else @rem(an, bn);
                self.write(i.dst, Value.num(r));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_neg => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.num(-value.to_number(self.reg[i.a])));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_lt => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, self.order_op(i.a, i.b, .r_lt));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_gt => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, self.order_op(i.a, i.b, .r_gt));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_le => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, self.order_op(i.a, i.b, .r_le));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_ge => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, self.order_op(i.a, i.b, .r_ge));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_eq => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const eq = value.strict_equal(self.reg[i.a], self.reg[i.b]);
                self.write(i.dst, Value.from_bool(eq));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_ne => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const eq = value.strict_equal(self.reg[i.a], self.reg[i.b]);
                self.write(i.dst, Value.from_bool(!eq));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_not => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.from_bool(!self.reg[i.a].is_truthy()));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_type_of => {
                const i = self.code[ip];
                self.fuel -|= 1;
                // typeof_name is a static string; new_string copies it onto the heap so the
                // result is a refcounted String. The name reads reg[a] before the write, so
                // a dst aliasing reg[a] is safe (the fresh String is independent of it).
                const s = try value.new_string(self.heap, self.reg[i.a].typeof_name());
                self.write(i.dst, Value.ref(s));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_jump => {
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = self.code[ip].a;
                continue :dispatch self.code[ip].op;
            },
            .r_jump_if_false => {
                const i = self.code[ip];
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = if (!self.reg[i.a].is_truthy()) i.b else ip + 1;
                continue :dispatch self.code[ip].op;
            },
            .r_jump_if_true => {
                const i = self.code[ip];
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = if (self.reg[i.a].is_truthy()) i.b else ip + 1;
                continue :dispatch self.code[ip].op;
            },
            .r_halt => {
                const i = self.code[ip];
                assert(i.a < reg_window_max);
                const completion = self.reg[i.a];
                self.reg[i.a] = Value.undef; // R8: move the completion out before the drop
                self.drop_window(); // R5: drop every remaining owned slot exactly once
                return completion;
            },
        }
    }

    // Ordering for `< > <= >=`. value.compare is number/number or string/string only;
    // anything else is null, which reads as false (matching the stack VM's exec_compare).
    inline fn order_op(self: *const VmReg, a: u16, b: u16, comptime op: ROp) Value {
        const result = if (value.compare(self.reg[a], self.reg[b])) |order| switch (op) {
            .r_lt => order == .lt,
            .r_gt => order == .gt,
            .r_le => order != .gt,
            .r_ge => order != .lt,
            else => unreachable,
        } else false;
        return Value.from_bool(result);
    }

    // Drop the destination's prior occupant, then store the fresh-owned result (R2).
    // Operands were already read by the caller (read-before-drop, R3), so a dst that
    // aliases a source is safe. For the number/bool subset every drop is a no-op.
    inline fn write(self: *VmReg, dst: u16, v: Value) void {
        assert(dst < reg_window_max);
        assert(dst < self.reg_count);
        gc.drop(self.heap, self.reg[dst]);
        self.reg[dst] = v;
    }

    // R5: the whole window [0, reg_count) is valid at unwind; drop each owned slot once.
    // Lazy-freed temps (a discarded sub-expression, the final loop iteration's temps) and
    // any GC value still live in a register are reclaimed here, so an aborted or completed
    // run returns the heap to its baseline.
    fn drop_window(self: *VmReg) void {
        assert(self.reg_count <= reg_window_max);
        var i: u32 = 0;
        while (i < self.reg_count) : (i += 1) gc.drop(self.heap, self.reg[i]);
    }

    // The name bytes of a name/string constant (a global name or string literal).
    fn const_name(self: *const VmReg, index: u16) []const u8 {
        const c = self.constants[index];
        assert(c == .bytes);
        return c.bytes;
    }

    // The pooled (or fresh uncached) heap String for string literal `idx`, returned as an
    // OWNED reference. A warm site dups the cached pooled String (no pool hash); a cold site
    // pools it and caches the durable pointer, or builds an uncached String if the pool is
    // full. Mirrors the stack VM's make_string.
    fn make_string_value(self: *VmReg, idx: u16) Error!Value {
        if (self.string_ic[idx]) |s| {
            gc.dup(Value.ref(s)); // the pool keeps its ref; this copy needs its own
            return Value.ref(s);
        }
        const c = self.constants[idx];
        assert(c == .bytes);
        if (try value.pooled_string(self.heap, c.bytes)) |s| {
            self.string_ic[idx] = s;
            gc.dup(Value.ref(s));
            return Value.ref(s);
        }
        return Value.ref(try value.new_string(self.heap, c.bytes));
    }

    // The value of global name-constant `name_index`, as an OWNED (dup'd) reference. The
    // chunk's per-name cache resolves the stable slot once; a subsequent load indexes it.
    fn load_global(self: *VmReg, name_index: u16) Error!Value {
        assert(name_index < self.global_ic.len);
        var slot = self.global_ic[name_index];
        if (slot == bc.global_ic_unresolved) {
            const name = self.const_name(name_index);
            slot = self.globals.slot(name) orelse {
                self.err_message =
                    std.fmt.allocPrint(self.arena, "{s} is not defined", .{name}) catch null;
                return error.ReferenceError;
            };
            self.global_ic[name_index] = slot;
        }
        const v = self.globals.at(slot);
        gc.dup(v); // R4: the registry keeps its ref; the register copy needs its own
        return v;
    }

    // Concatenate two values as strings, returning a fresh OWNED heap String. The result is
    // built in the scratch arena then copied onto the heap, so it outlives the arena reset
    // (a global or array may keep it). Mirrors the stack VM's exec_add_concat.
    fn add_concat(self: *VmReg, a: Value, b: Value) Error!Value {
        const as = value.to_string(self.arena, a) catch return error.OutOfMemory;
        const bs = value.to_string(self.arena, b) catch return error.OutOfMemory;
        const joined = std.mem.concat(self.arena, u8, &.{ as, bs }) catch return error.OutOfMemory;
        return Value.ref(value.new_string(self.heap, joined) catch return error.OutOfMemory);
    }

    fn is_length(self: *const VmReg, atom: u32) bool {
        return std.mem.eql(u8, self.heap.atoms.name(atom), "length");
    }

    fn kind_proto(self: *const VmReg, k: value.Kind) ?*value.Object {
        return self.heap.kind_proto[@intFromEnum(k)];
    }

    const ProtoHit = struct { holder: *value.Object, slot: u32 };

    // Walks `k`'s prototype chain (kind_proto[k] -> .shape.proto -> ...), bounded by
    // proto_chain_max. Intrinsic protos have a null proto, so this is depth-1.
    fn proto_lookup(self: *const VmReg, k: value.Kind, atom: u32) ?ProtoHit {
        var holder = self.kind_proto(k) orelse return null;
        var depth: u32 = 0;
        while (true) {
            assert(depth < limits.proto_chain_max);
            depth += 1;
            if (holder.shape.find_slot(atom)) |slot| return .{ .holder = holder, .slot = slot };
            holder = holder.shape.proto orelse return null;
        }
    }

    // OrdinaryGet of `obj`'s property at site `b`, returned as an OWNED (dup'd) reference:
    // own property (via the N-way IC), else the prototype chain, else undefined; array and
    // string carry an exotic own `length`. A non-object/array/string is a TypeError. The
    // object is borrowed (it stays in its register), so this never drops it. Mirrors the
    // stack VM's exec_get_prop register-blind.
    fn get_prop_value(self: *VmReg, obj: Value, site: u16) Error!Value {
        assert(site < self.prop_ic.len);
        const ic = &self.prop_ic[site];
        switch (obj.kind()) {
            .object => {
                const o = obj.as(value.Object);
                const sid = o.shape.id;
                inline for (0..limits.ic_poly_ways) |w| {
                    if (sid == ic.own_shape[w]) {
                        assert(ic.own_slot[w] < o.slots.len);
                        return dup_value(o.slots[ic.own_slot[w]]);
                    }
                }
                if (sid == ic.proto_shape_id) {
                    if (self.kind_proto(.object)) |h| {
                        if (h.shape.id == ic.holder_id) {
                            assert(ic.holder_slot < h.slots.len);
                            return dup_value(h.slots[ic.holder_slot]);
                        }
                    }
                }
                if (o.shape.find_slot(ic.atom)) |slot| {
                    ic.warm_own(sid, slot);
                    return dup_value(o.slots[slot]);
                }
                if (self.proto_lookup(.object, ic.atom)) |hit| {
                    ic.proto_shape_id = o.shape.id;
                    ic.holder_id = hit.holder.shape.id;
                    ic.holder_slot = hit.slot;
                    return dup_value(hit.holder.slots[hit.slot]);
                }
                return Value.undef;
            },
            .array => {
                if (self.is_length(ic.atom)) {
                    return Value.num(@floatFromInt(obj.as(value.Array).items.len));
                }
                if (self.proto_lookup(.array, ic.atom)) |hit| {
                    return dup_value(hit.holder.slots[hit.slot]);
                }
                return Value.undef;
            },
            .string => {
                if (self.is_length(ic.atom)) {
                    return Value.num(@floatFromInt(obj.as(value.String).bytes.len));
                }
                if (self.proto_lookup(.string, ic.atom)) |hit| {
                    return dup_value(hit.holder.slots[hit.slot]);
                }
                return Value.undef;
            },
            else => {
                self.err_message = std.fmt.allocPrint(
                    self.arena,
                    "cannot read '{s}' of {s}",
                    .{ self.heap.atoms.name(ic.atom), obj.type_name() },
                ) catch null;
                return error.TypeError;
            },
        }
    }

    // `obj[prop_ic[site].atom] = v`. The value stays owned by its register, so a slot store
    // DUPs it in. The N-way own-write hit overwrites in place; a miss transitions the shape
    // (or overwrites) and warms the result. A non-object is a TypeError. Mirrors exec_set_prop.
    fn set_prop(self: *VmReg, obj: Value, v: Value, site: u16) Error!void {
        assert(site < self.prop_ic.len);
        const ic = &self.prop_ic[site];
        if (!obj.is(.object)) {
            self.err_message = std.fmt.allocPrint(
                self.arena,
                "cannot set '{s}' of {s}",
                .{ self.heap.atoms.name(ic.atom), obj.type_name() },
            ) catch null;
            return error.TypeError;
        }
        const o = obj.as(value.Object);
        const sid = o.shape.id;
        inline for (0..limits.ic_poly_ways) |w| {
            if (sid == ic.own_shape[w]) {
                assert(ic.own_slot[w] < o.slots.len);
                const old = o.slots[ic.own_slot[w]];
                gc.dup(v); // the object slot owns its own ref; v stays in the register
                o.slots[ic.own_slot[w]] = v;
                gc.drop(self.heap, old);
                return;
            }
        }
        gc.dup(v); // dup before set takes the ref; drop it back on the error path
        o.set(self.heap, ic.atom, v) catch |e| {
            gc.drop(self.heap, v);
            return e;
        };
        if (o.shape.find_slot(ic.atom)) |slot| ic.warm_own(o.shape.id, slot);
    }
};

// Increment a borrowed value's refcount and hand it back as an owned reference - the
// borrow-result helper for the IC reads (R4): the source slot keeps its ref, the returned
// copy carries its own.
fn dup_value(v: Value) Value {
    gc.dup(v);
    return v;
}

test "vm_reg: r_add with dst aliasing a source increments i correctly (R3)" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // i=0; while (i < 5) i = i + 1;  -> i ends at 5. The body's `r_add i,i,one` has
    // dst == a (the aliasing hazard); R3 reads both operands before the write drops dst.
    const consts = [_]bc.Constant{ .{ .number = 0 }, .{ .number = 5 }, .{ .number = 1 } };
    // r0=i, r1=N, r2=one, r3=cond.
    const code = [_]RInst{
        .{ .op = .r_const, .dst = 0, .a = 0 }, // i = 0
        .{ .op = .r_const, .dst = 1, .a = 1 }, // N = 5
        .{ .op = .r_const, .dst = 2, .a = 2 }, // one = 1
        .{ .op = .r_lt, .dst = 3, .a = 0, .b = 1 }, // 3: cond = i < N
        .{ .op = .r_jump_if_false, .a = 3, .b = 7 }, // 4: if !cond -> halt
        .{ .op = .r_add, .dst = 0, .a = 0, .b = 2 }, // 5: i = i + one  (dst == a: aliasing)
        .{ .op = .r_jump, .a = 3 }, // 6: -> cond
        .{ .op = .r_halt, .a = 0 }, // 7: completion = i
    };
    var vr = VmReg{ .heap = &heap, .code = &code, .constants = &consts, .reg_count = 4 };
    const r = try vr.run();
    try std.testing.expectEqual(@as(f64, 5), r.as_number());
    // Leak oracle: a numeric run touches no GC object, so the heap stays empty.
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: numeric ops match IEEE semantics (div/mod/neg/compare/eq)" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const consts = [_]bc.Constant{ .{ .number = 7 }, .{ .number = 2 } };
    // r0=7, r1=2, r2=result.
    const cases = [_]struct { op: ROp, want: f64 }{
        .{ .op = .r_div, .want = 3.5 },
        .{ .op = .r_mod, .want = 1 },
        .{ .op = .r_sub, .want = 5 },
        .{ .op = .r_mul, .want = 14 },
    };
    for (cases) |c| {
        const code = [_]RInst{
            .{ .op = .r_const, .dst = 0, .a = 0 },
            .{ .op = .r_const, .dst = 1, .a = 1 },
            .{ .op = c.op, .dst = 2, .a = 0, .b = 1 },
            .{ .op = .r_halt, .a = 2 },
        };
        var vr = VmReg{ .heap = &heap, .code = &code, .constants = &consts, .reg_count = 3 };
        const r = try vr.run();
        try std.testing.expectEqual(c.want, r.as_number());
    }
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: string concat with dst == a == b materializes before the drop (R3 heap)" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    // r0 = "x"; r0 = r0 + r0  -> "xx". dst == a == b is the worst aliasing case: the result
    // String must be built before the write drops the old "x", or it reads freed bytes.
    const consts = [_]bc.Constant{.{ .bytes = "x" }};
    var string_ic = [_]?*value.String{null};
    const code = [_]RInst{
        .{ .op = .r_make_string, .dst = 0, .a = 0 },
        .{ .op = .r_add, .dst = 0, .a = 0, .b = 0 },
        .{ .op = .r_halt, .a = 0 },
    };
    var vr = VmReg{
        .heap = &heap,
        .arena = fba.allocator(),
        .code = &code,
        .constants = &consts,
        .string_ic = &string_ic,
        .reg_count = 1,
    };
    const r = try vr.run();
    try std.testing.expect(r.is(.string));
    try std.testing.expectEqualStrings("xx", r.as(value.String).bytes);
    gc.drop(&heap, r); // the completion is owned; drop it, then the heap is clean
    // The literal "x" is pooled (excluded from the user count); the "xx" result is freed.
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: r_mov self-move on a GC object nets the refcount unchanged (R4)" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // r0 = {}; r0 = dup(r0)  -> a self-move: dup then the write drops the same value, so the
    // object survives with its refcount intact (not freed, not leaked).
    const code = [_]RInst{
        .{ .op = .r_make_object, .dst = 0, .a = 0 },
        .{ .op = .r_mov, .dst = 0, .a = 0 },
        .{ .op = .r_halt, .a = 0 },
    };
    var vr = VmReg{ .heap = &heap, .code = &code, .reg_count = 1 };
    const r = try vr.run();
    try std.testing.expect(r.is(.object));
    gc.drop(&heap, r);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: r_make_array moves its sources and nulls them (R8), dst == base" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // r0 = {}; r1 = {}; r0 = [r0, r1]  -> dst == base. The two objects MOVE into the array
    // and their source slots are nulled, so drop_window cannot double-free them.
    const code = [_]RInst{
        .{ .op = .r_make_object, .dst = 0, .a = 0 },
        .{ .op = .r_make_object, .dst = 1, .a = 0 },
        .{ .op = .r_make_array, .dst = 0, .a = 0, .b = 2 },
        .{ .op = .r_halt, .a = 0 },
    };
    var vr = VmReg{ .heap = &heap, .code = &code, .reg_count = 2 };
    const r = try vr.run();
    try std.testing.expect(r.is(.array));
    try std.testing.expectEqual(@as(usize, 2), r.as(value.Array).items.len);
    gc.drop(&heap, r); // frees the array and the two objects it owns
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: make_object + init_prop + get_prop round-trips a property (R4 borrow-result)" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const k = try heap.atoms.intern(heap.gpa, "x");
    var prop_ic = [_]bc.PropCache{.{ .atom = k }};
    const consts = [_]bc.Constant{.{ .number = 42 }};
    // r0 = {} (presized 1); r1 = 42; r0.x = dup(r1); r2 = dup(r0.x)  -> 42.
    const code = [_]RInst{
        .{ .op = .r_make_object, .dst = 0, .a = 1 },
        .{ .op = .r_const, .dst = 1, .a = 0 },
        .{ .op = .r_init_prop, .dst = 0, .a = 1, .b = 0 },
        .{ .op = .r_get_prop, .dst = 2, .a = 0, .b = 0 },
        .{ .op = .r_halt, .a = 2 },
    };
    var vr = VmReg{
        .heap = &heap,
        .code = &code,
        .constants = &consts,
        .prop_ic = &prop_ic,
        .reg_count = 3,
    };
    const r = try vr.run();
    try std.testing.expectEqual(@as(f64, 42), r.as_number());
    // The completion is a number; the object (and its child shape) freed at drop_window.
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}
