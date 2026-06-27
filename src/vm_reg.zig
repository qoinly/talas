//! The register-VM backend: a 3-address register VM with call frames. One non-recursive
//! loop drives whichever frame is on top. Every numeric/comparison/logical op, control
//! flow, string literals and concatenation, object and array literals, property and index
//! access, host-global access, CALLS, RETURNS, and CLOSURES run here behind a flag,
//! byte-identical to the STACK VM (src/vm.zig), the always-green ORACLE. Coroutines
//! (generators/async) are not handled: their call path returns error.Unimplemented.
//!
//! Encoding: an 8-byte RInst with ALIGNED FIELD decode {op, dst, a, b} (in bytecode.zig) -
//! never the mask/shift + indirect-switch that sinks op-fusion; each op is its own
//! labeled-switch arm. Registers form a windowed frame: a shared register file holds each
//! frame's window at reg[reg_base + i], named locals low and temporaries above, so a deep
//! call costs only the slots it uses (the Lua register-window calling convention).
//!
//! Calling convention: the caller evaluates the callee into reg[base] and the args into the
//! contiguous reg[base+1..base+1+argc], then emits r_call{dst, a=base, b=argc}; the result
//! is delivered to the caller's reg[dst] AFTER the callee unwinds. push_frame reserves the
//! FULL reg_count and zeroes the non-param tail (R6); pop_frame drops every slot of the
//! window once (R5). enter_closure_reg MOVES args into param slots and blanks the source
//! window only after push_frame succeeds, so an error path leaves the caller owning
//! callee+args for the unwind (R8). r_return MOVES the result out (R8) and writes it to the
//! caller's recorded return register.
//!
//! Refcount discipline (load-bearing, GC values flow through registers): R1 an operand READ
//! borrows (no dup); R2 a destination write DROPS its prior occupant then takes the
//! fresh-owned result (the `write` helper); R3 both operands are READ, and a heap-payload
//! result (string concat) is fully MATERIALIZED, BEFORE the dst drop; R4 a borrow-result op
//! (mov, get_prop, get_index, load_capture, load_global) dups its kept-live source before
//! the write; R5 pop_frame drops the whole window once; R6 push_frame zeroes the non-param
//! tail; R8 a transfer-out (make_closure capture gather, enter_closure arg->param, r_return
//! result, make_array) MOVES its source and nulls it. A property store (init_prop, set_prop)
//! and a global store DUP the value in, since the source register keeps owning it via the
//! window - a documented divergence from the stack VM, which moved the popped reference.
//!
//! Fuel: one unit per op (saturating), checked at the back-edge jumps - byte-identical
//! determinism to the stack VM (the win is FEWER such ops, not a different budget).

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const gc = @import("gc.zig");
const limits = @import("limits.zig");
const Host = @import("host.zig").Host;
const Globals = @import("host.zig").Globals;

const Value = value.Value;
const Closure = value.Closure;
const RInst = bc.RInst;
const ROp = bc.ROp;

pub const reg_window_max: u16 = 256;

// The return-register sentinel for a frame whose result is delivered to a boundary reader
// (call_value's scratch frame), not to a caller register. r_return checks fp <= boundary
// before it would ever use the return register, so the sentinel is never addressed.
const sentinel_return: u32 = std.math.maxInt(u32);

comptime {
    // Encoding guards: a jump target is a code index that must fit RInst.a (u16), a
    // constant index RInst.a, a frame-relative register index RInst.dst/a/b, and a
    // property-IC site index RInst.b. A site index is the cache length BEFORE an append,
    // capped below ic_site_max, so the max stored index is ic_site_max - 1; that must fit
    // u16. An object-literal key rides a property-IC SITE (b = site, atom in
    // prop_ic[site].atom), never the raw atom id in RInst.b - atom ids run up to
    // atom_count_max, so a site is the u16-safe handle. A frame-relative register stays
    // below reg_window_max; the VM adds the frame base to reach the shared register file.
    // Zero u16 headroom: any future limit bump that breaks this is a compile error here.
    assert(limits.code_len_max <= 1 << 16);
    assert(limits.const_pool_max <= 1 << 16);
    assert(limits.ic_site_max <= 1 << 16);
    assert(reg_window_max <= 1 << 16);
    // Every frame window fits inside the shared register file, and a named local index
    // (capped at local_slot_max) is a valid window register.
    assert(reg_window_max <= limits.locals_total_max);
    assert(limits.local_slot_max <= reg_window_max);
}

pub const Error = error{
    FuelExhausted,
    CallDepthExceeded,
    LocalsOverflow,
    ReferenceError,
    TypeError,
    NotCallable,
    // A path this VM does not handle (a generator/async call). The compiler stops first for
    // an unsupported construct, so this guards only the coroutine call edges.
    Unimplemented,
    TooManyObjects,
    TooManyAtoms,
    PropertyCountExceeded,
    TooManyShapes,
    OutOfMemory,
};

// One active call frame. Mirrors the stack VM's Frame minus value_base (there is no value
// stack), plus return_reg (the absolute register in the caller's window the result lands
// in). reg_base is the window's low slot in the shared register file. coro is reserved for
// the coroutine backend and stays null here.
const RegFrame = struct {
    closure: ?*Closure,
    chunk: *const bc.Chunk,
    captures: []const Value,
    ip: u32,
    reg_base: u32,
    return_reg: u32,
    program: ?*bc.Program = null,
    coro: ?*value.Coroutine = null,
};

pub const VmReg = struct {
    heap: *gc.Heap,
    // The host the natives receive as their opaque context; a load/store_global resolves
    // through `globals`; a string concat / error message allocates in `arena`; a durable
    // name interns through `persist`. A hand-built numeric test leaves them unset (its ops
    // never call a native, touch a global, build a string, or report an error).
    host: *Host = undefined,
    globals: *Globals = undefined,
    persist: std.mem.Allocator = undefined,
    arena: std.mem.Allocator = undefined,
    entry_chunk: *const bc.Chunk,
    // The program owning entry_chunk's bytecode; a closure made during the run takes a ref
    // on it so its bytecode outlives the run. Null for a closure-free run and test frames.
    program: ?*bc.Program = null,
    // The shared register file: every frame's window lives at reg[reg_base + i]. locals_top
    // is the high-water of all active windows; fp the active frame count.
    reg: [limits.locals_total_max]Value = @splat(Value.undef),
    locals_top: u32 = 0,
    frames: [limits.call_depth_max]RegFrame = undefined,
    fp: u32 = 0,
    // One owned reference handed from r_return / r_halt to whoever drove the run (run() for
    // the completion, call_value for a re-entered closure's result). Dropped in unwind_all.
    boundary_result: Value = Value.undef,
    fuel: u64 = limits.instruction_budget,
    // A runtime error (a ReferenceError names the global, a TypeError the access) the engine
    // reads after an aborted run; null on success.
    err_message: ?[]const u8 = null,

    // Reserves a frame's full window (reg_count slots), zeroing every slot the caller will
    // NOT fill (R6): enter_closure writes the param slots [0..prefill) right after this, so
    // zeroing them here is a wasted double-write. The caller MUST fill every slot below
    // prefill before any read.
    fn push_frame(
        self: *VmReg,
        chunk: *const bc.Chunk,
        captures: []const Value,
        closure: ?*Closure,
        program: ?*bc.Program,
        prefill: u32,
        return_reg: u32,
    ) Error!void {
        assert(prefill <= chunk.reg_count);
        assert(chunk.reg_count <= reg_window_max);
        if (self.fp >= limits.call_depth_max) return error.CallDepthExceeded;
        if (self.locals_top + chunk.reg_count > limits.locals_total_max) {
            return error.LocalsOverflow;
        }
        const base = self.locals_top;
        var i: u32 = prefill;
        while (i < chunk.reg_count) : (i += 1) self.reg[base + i] = Value.undef;
        self.locals_top += chunk.reg_count;
        assert(self.locals_top <= limits.locals_total_max);
        self.frames[self.fp] = .{
            .closure = closure,
            .chunk = chunk,
            .captures = captures,
            .ip = 0,
            .reg_base = base,
            .return_reg = return_reg,
            .program = program,
        };
        self.fp += 1;
    }

    // Unwinds a frame: drops every slot it owns (R5) and its owning closure, so a returning
    // or aborting frame leaves no reference behind. Lazy-freed temps (a discarded
    // sub-expression, the final loop iteration's temps) are reclaimed here.
    fn pop_frame(self: *VmReg) void {
        assert(self.fp > 0);
        const frame = &self.frames[self.fp - 1];
        var i: u32 = frame.reg_base;
        while (i < self.locals_top) : (i += 1) gc.drop(self.heap, self.reg[i]);
        if (frame.closure) |clo| gc.drop(self.heap, Value.ref(clo));
        self.locals_top = frame.reg_base;
        self.fp -= 1;
    }

    // Runs the entry chunk to r_halt and returns the (owned) completion value. On error the
    // whole frame stack is unwound (R5), returning the heap to its baseline.
    pub fn run(self: *VmReg) Error!Value {
        assert(self.entry_chunk.reg_count <= reg_window_max);
        assert(self.entry_chunk.reg_code.len > 0);
        try self.push_frame(self.entry_chunk, &.{}, null, self.program, 0, sentinel_return);
        self.run_until(0) catch |err| {
            self.unwind_all();
            return err;
        };
        assert(self.fp == 0);
        const completion = self.boundary_result;
        self.boundary_result = Value.undef;
        return completion;
    }

    // Drops the boundary result and every active frame so an aborted run frees all it
    // created; the leak counter returns to baseline.
    fn unwind_all(self: *VmReg) void {
        gc.drop(self.heap, self.boundary_result);
        self.boundary_result = Value.undef;
        while (self.fp > 0) self.pop_frame();
        assert(self.locals_top == 0);
    }

    // Drives frames until the stack unwinds to `boundary_fp`. run() drives from 0 (the
    // entry frame ends in r_halt); a native re-enters here (via call_value) to run a script
    // callback to return (r_return at the boundary). Dispatch is THREADED: each handler
    // jumps straight to the next via the labeled switch, so only the frame-changing ops
    // (r_call/r_call_method/r_return) reload the cached frame/base/code - the common ops
    // keep them. The owned result is left in boundary_result for the driver to read.
    fn run_until(self: *VmReg, boundary_fp: u32) Error!void {
        assert(self.fp > boundary_fp);
        var frame = &self.frames[self.fp - 1];
        var base = frame.reg_base;
        var code = frame.chunk.reg_code;
        var ip = frame.ip;
        dispatch: switch (code[ip].op) {
            .r_const => {
                const i = code[ip];
                self.fuel -|= 1;
                const c = frame.chunk.constants[i.a];
                assert(c == .number);
                // A number is an immediate: no dup (R2 stores it fresh, an immediate carries
                // no ref). A string literal is the separate r_make_string op.
                self.write(base + i.dst, Value.num(c.number));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_make_string => {
                const i = code[ip];
                self.fuel -|= 1;
                // make_string_value returns an OWNED reference, so the write takes it fresh.
                self.write(base + i.dst, try self.make_string_value(frame.chunk, i.a));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_undef => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, Value.undef);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_true => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, Value.from_bool(true));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_false => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, Value.from_bool(false));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_null => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, Value.nul);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_mov => {
                const i = code[ip];
                self.fuel -|= 1;
                const src = self.reg[base + i.a];
                gc.dup(src); // R4: a move keeps the source live, so the copy needs its own ref
                self.write(base + i.dst, src);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_load_capture => {
                const i = code[ip];
                self.fuel -|= 1;
                const v = frame.captures[i.a];
                gc.dup(v); // R4: the closure keeps its capture; the register copy needs its own
                self.write(base + i.dst, v);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_load_global => {
                const i = code[ip];
                self.fuel -|= 1;
                // load_global returns a DUP'd reference (R4: the registry keeps its own).
                self.write(base + i.dst, try self.load_global(frame.chunk, i.a));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_store_global => {
                const i = code[ip];
                const ch = frame.chunk;
                self.fuel -|= 1;
                const v = self.reg[base + i.a];
                assert(i.dst < ch.global_ic.len);
                var slot = ch.global_ic[i.dst];
                if (slot == bc.global_ic_unresolved) {
                    // intern may fail before the value is touched; the register still owns
                    // its value, so an error path leaves nothing leaked (pop_frame frees).
                    slot = try self.globals.intern(self.persist, self.const_name(ch, i.dst));
                    ch.global_ic[i.dst] = slot;
                }
                // The register keeps owning its value via the window, so the map needs its
                // own ref - a divergence from the stack VM, which moved the popped ref in.
                gc.dup(v);
                self.globals.set_at(self.heap, slot, v);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_get_prop => {
                const i = code[ip];
                self.fuel -|= 1;
                // The object stays in reg[a] (borrowed); get_prop_value returns a DUP'd
                // result (R4), built before the write so a dst aliasing the object is safe.
                const result = try self.get_prop_value(frame.chunk, self.reg[base + i.a], i.b);
                self.write(base + i.dst, result);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_get_index => {
                const i = code[ip];
                self.fuel -|= 1;
                const obj = self.reg[base + i.a];
                const key = self.reg[base + i.b];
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
                self.write(base + i.dst, result);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_make_object => {
                const i = code[ip];
                self.fuel -|= 1;
                // new_object_sized enters at ref_count 1 (owned), so the write takes it fresh.
                const obj = try value.new_object_sized(self.heap, i.a);
                self.write(base + i.dst, Value.ref(obj));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_init_prop => {
                const i = code[ip];
                self.fuel -|= 1;
                const obj = self.reg[base + i.dst];
                assert(obj.is(.object));
                const v = self.reg[base + i.a];
                const atom_id = frame.chunk.prop_ic[i.b].atom;
                // The value stays live in reg[a], so the object slot needs its own ref: DUP
                // before set takes it; on the error path drop the dup (set did not take it).
                gc.dup(v);
                obj.as(value.Object).set(self.heap, atom_id, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_set_prop => {
                const i = code[ip];
                self.fuel -|= 1;
                // dst is the OBJECT register; a is the value, which stays as the expression
                // result. set_prop DUPs the value into the object (the register keeps it).
                try self.set_prop(frame.chunk, self.reg[base + i.dst], self.reg[base + i.a], i.b);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_make_array => {
                const i = code[ip];
                self.fuel -|= 1;
                const arr_base = base + i.a;
                const count = i.b;
                assert(arr_base + count <= self.locals_top);
                const items = self.heap.gpa.alloc(Value, count) catch return error.OutOfMemory;
                var k: u32 = 0;
                while (k < count) : (k += 1) {
                    // R8: MOVE each element out and null its source, so the abandoned window
                    // slot is not dropped a second time. dst may == base; every source is
                    // captured here before the write below touches dst.
                    items[k] = self.reg[arr_base + k];
                    self.reg[arr_base + k] = Value.undef;
                }
                const arr = value.new_array(self.heap, items) catch |err| {
                    for (items) |v| gc.drop(self.heap, v);
                    self.heap.gpa.free(items);
                    return err;
                };
                self.write(base + i.dst, Value.ref(arr));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_make_closure => {
                const i = code[ip];
                self.fuel -|= 1;
                try self.exec_make_closure_reg(
                    frame.chunk,
                    frame.program,
                    i.a,
                    base + i.b,
                    base + i.dst,
                );
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // r_call / r_call_method may enter a new frame (a closure) or stay (a native), so
            // reload the cached frame/base/code afterward; the caller's resume ip was saved
            // before entering, so a native (no new frame) resumes at it too.
            .r_call => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                try self.exec_call_reg(base + i.a, i.b, base + i.dst);
                frame = &self.frames[self.fp - 1];
                base = frame.reg_base;
                code = frame.chunk.reg_code;
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_call_method => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                try self.exec_call_method_reg(base + i.a, i.b, base + i.dst);
                frame = &self.frames[self.fp - 1];
                base = frame.reg_base;
                code = frame.chunk.reg_code;
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_return => {
                const i = code[ip];
                self.fuel -|= 1;
                const ret = self.reg[base + i.a];
                self.reg[base + i.a] = Value.undef; // R8: move the result out before the drop
                const rr = self.frames[self.fp - 1].return_reg;
                self.pop_frame(); // drops the rest of the callee window once (R5)
                if (self.fp <= boundary_fp) {
                    self.boundary_result = ret;
                    return;
                }
                frame = &self.frames[self.fp - 1];
                base = frame.reg_base;
                code = frame.chunk.reg_code;
                // The caller's result slot (rr) is external to the call window, which the
                // window blank left as it was; write drops its prior occupant then installs.
                self.write(rr, ret);
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_add => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                // Mirror the stack VM's exec_add: a number fast path, else string concat.
                if (va.is(.number) and vb.is(.number)) {
                    self.write(base + i.dst, Value.num(va.as_number() + vb.as_number()));
                } else {
                    // R3 heap case: add_concat fully materializes the result String (its own
                    // heap allocation, bytes copied) BEFORE the write drops dst, so a dst
                    // aliasing an operand (s = s + s) cannot read freed bytes.
                    self.write(base + i.dst, try self.add_concat(va, vb));
                }
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_sub => {
                const i = code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[base + i.a]); // R3: read both before write
                const bn = value.to_number(self.reg[base + i.b]);
                self.write(base + i.dst, Value.num(an - bn));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_mul => {
                const i = code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[base + i.a]);
                const bn = value.to_number(self.reg[base + i.b]);
                self.write(base + i.dst, Value.num(an * bn));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_div => {
                const i = code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[base + i.a]);
                const bn = value.to_number(self.reg[base + i.b]);
                self.write(base + i.dst, Value.num(an / bn)); // IEEE: x/0 is +/-Infinity
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_mod => {
                const i = code[ip];
                self.fuel -|= 1;
                const an = value.to_number(self.reg[base + i.a]);
                const bn = value.to_number(self.reg[base + i.b]);
                // JS `%` is the truncated remainder; the zero divisor is guarded to NaN so no
                // build traps on @rem (matches the stack VM's exec_arith).
                const r = if (bn == 0) std.math.nan(f64) else @rem(an, bn);
                self.write(base + i.dst, Value.num(r));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_neg => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, Value.num(-value.to_number(self.reg[base + i.a])));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_lt => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, order_op(self.reg[base + i.a], self.reg[base + i.b], .lt));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_gt => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, order_op(self.reg[base + i.a], self.reg[base + i.b], .gt));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_le => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, order_op(self.reg[base + i.a], self.reg[base + i.b], .le));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_ge => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, order_op(self.reg[base + i.a], self.reg[base + i.b], .ge));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_eq => {
                const i = code[ip];
                self.fuel -|= 1;
                const eq = value.strict_equal(self.reg[base + i.a], self.reg[base + i.b]);
                self.write(base + i.dst, Value.from_bool(eq));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_ne => {
                const i = code[ip];
                self.fuel -|= 1;
                const eq = value.strict_equal(self.reg[base + i.a], self.reg[base + i.b]);
                self.write(base + i.dst, Value.from_bool(!eq));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_not => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, Value.from_bool(!self.reg[base + i.a].is_truthy()));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_type_of => {
                const i = code[ip];
                self.fuel -|= 1;
                // typeof_name is a static string; new_string copies it onto the heap so the
                // result is a refcounted String. The name reads reg[a] before the write, so a
                // dst aliasing reg[a] is safe (the fresh String is independent of it).
                const s = try value.new_string(self.heap, self.reg[base + i.a].typeof_name());
                self.write(base + i.dst, Value.ref(s));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_jump => {
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = code[ip].a;
                continue :dispatch code[ip].op;
            },
            .r_jump_if_false => {
                const i = code[ip];
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = if (!self.reg[base + i.a].is_truthy()) i.b else ip + 1;
                continue :dispatch code[ip].op;
            },
            .r_jump_if_true => {
                const i = code[ip];
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = if (self.reg[base + i.a].is_truthy()) i.b else ip + 1;
                continue :dispatch code[ip].op;
            },
            .r_halt => {
                const i = code[ip];
                self.fuel -|= 1;
                const completion = self.reg[base + i.a];
                self.reg[base + i.a] = Value.undef; // R8: move the completion out before the drop
                self.pop_frame(); // R5: drop every remaining owned slot exactly once
                self.boundary_result = completion;
                return;
            },
        }
    }

    // A plain call: callee=reg[win], args=reg[win+1..win+1+argc]. A native borrows the args
    // (this is undefined), the VM reclaims the whole call window, and the owned result lands
    // in reg[ret_reg]. A closure enters a frame; a generator/async closure is not handled.
    fn exec_call_reg(self: *VmReg, win: u32, argc: u16, ret_reg: u32) Error!void {
        assert(argc <= limits.call_args_max);
        const callee = self.reg[win];
        const args = self.reg[win + 1 ..][0..argc];
        switch (callee.kind()) {
            .native => {
                const fn_ptr = callee.as_native();
                const ctx: *anyopaque = @ptrCast(self.host);
                const result = fn_ptr(ctx, Value.undef, args);
                self.reclaim_window(win, 1 + @as(u32, argc)); // callee + args -> dropped, nulled
                self.write(ret_reg, result); // the native returns a fresh owned reference
            },
            .closure => {
                const clo = callee.as(Closure);
                // The error path leaves callee+args in the window for the unwind to drop.
                if (clo.proto.is_async or clo.proto.is_generator) return error.Unimplemented;
                try self.enter_closure_reg(win, argc, callee, args, ret_reg);
            },
            // Not callable: the window keeps callee+args, so the run's unwind drops them.
            else => return error.NotCallable,
        }
    }

    // A method call: recv=reg[win]=this, method=reg[win+1], args=reg[win+2..win+2+argc]. A
    // native receives recv as `this`; a closure has no `this` binding in this subset, so the
    // receiver is dropped and the method enters as the callee.
    fn exec_call_method_reg(self: *VmReg, win: u32, argc: u16, ret_reg: u32) Error!void {
        assert(argc <= limits.call_args_max);
        const recv = self.reg[win];
        const method = self.reg[win + 1];
        const args = self.reg[win + 2 ..][0..argc];
        switch (method.kind()) {
            .native => {
                const fn_ptr = method.as_native();
                const ctx: *anyopaque = @ptrCast(self.host);
                const result = fn_ptr(ctx, recv, args); // recv as `this` (borrowed)
                self.reclaim_window(win, 2 + @as(u32, argc)); // recv + method + args
                self.write(ret_reg, result);
            },
            .closure => {
                const clo = method.as(Closure);
                if (clo.proto.is_async or clo.proto.is_generator) return error.Unimplemented;
                // No `this` binding: drop the receiver, then enter with the method as callee.
                // Its source slot is nulled so the unwind cannot double-drop a dropped recv.
                gc.drop(self.heap, recv);
                self.reg[win] = Value.undef;
                try self.enter_closure_reg(win + 1, argc, method, args, ret_reg);
            },
            else => return error.NotCallable,
        }
    }

    // Enters a closure frame: MOVE each arg into a param slot (extras dropped), then blank
    // the source window [first, first+1+argc) ONLY after push_frame succeeds, so an error
    // path leaves the caller owning callee+args for the unwind (R8). The callee ref moves
    // from reg[first] to the frame's closure (no dup); the frame drops it at pop.
    fn enter_closure_reg(
        self: *VmReg,
        first: u32,
        argc: u16,
        callee: Value,
        args: []const Value,
        return_reg: u32,
    ) Error!void {
        assert(callee.is(.closure));
        const clo = callee.as(Closure);
        const pc = clo.proto.param_count;
        assert(pc <= clo.proto.chunk.reg_count);
        assert(args.len <= limits.call_args_max);
        try self.push_frame(&clo.proto.chunk, clo.captures, clo, clo.program, pc, return_reg);
        const cb = self.frames[self.fp - 1].reg_base;
        var i: u32 = 0;
        while (i < pc) : (i += 1) {
            // MOVE (no dup): the callee window above is disjoint from the args below it.
            self.reg[cb + i] = if (i < args.len) args[i] else Value.undef;
        }
        var j: u32 = pc;
        while (j < args.len) : (j += 1) gc.drop(self.heap, args[j]); // extras
        // R8: callee (now owned by frame.closure) and the moved/dropped args -> undef.
        var k: u32 = 0;
        const count = 1 + @as(u32, argc);
        while (k < count) : (k += 1) self.reg[first + k] = Value.undef;
    }

    // Drops and nulls `count` consecutive window slots starting at `first` (R8): the native
    // call window after the native borrowed and the VM owns the spent args/receiver/callee.
    fn reclaim_window(self: *VmReg, first: u32, count: u32) void {
        assert(count <= limits.call_args_max + 2); // at most receiver + method + call_args_max
        assert(first + count <= self.locals_top); // the spent window stays inside the frame
        var k: u32 = 0;
        while (k < count) : (k += 1) {
            gc.drop(self.heap, self.reg[first + k]);
            self.reg[first + k] = Value.undef;
        }
    }

    // Builds a closure: MOVE the gathered captures (reg[cap_base..cap_base+capture_count],
    // each a dup of an enclosing local the r_mov gather produced) into the closure and null
    // their source slots (R8); on alloc failure drop the gathered dups. The closure takes a
    // ref on the frame's program so its bytecode outlives the run.
    fn exec_make_closure_reg(
        self: *VmReg,
        chunk: *const bc.Chunk,
        program: ?*bc.Program,
        proto_index: u16,
        cap_base: u32,
        dst: u32,
    ) Error!void {
        assert(proto_index < chunk.protos.len);
        const proto = &chunk.protos[proto_index];
        assert(cap_base + proto.capture_count <= self.locals_top); // the gather block is in-frame
        const captures = self.heap.gpa.alloc(Value, proto.capture_count) catch
            return error.OutOfMemory;
        var i: u32 = 0;
        while (i < proto.capture_count) : (i += 1) {
            captures[i] = self.reg[cap_base + i]; // MOVE
            self.reg[cap_base + i] = Value.undef; // R8 clear
        }
        const clo = value.new_closure(self.heap, proto, captures, program) catch |err| {
            for (captures) |v| gc.drop(self.heap, v);
            self.heap.gpa.free(captures);
            return err;
        };
        self.write(dst, Value.ref(clo));
    }

    // Invokes a callable synchronously from inside a native (e.g. a native that takes a
    // script callback). It borrows callee + args, dups them into a scratch window above the
    // active frames, runs the closure to its return at this boundary, and hands back the
    // owned result. State unwinds on error.
    pub fn call_value(self: *VmReg, callee: Value, args: []const Value) Error!Value {
        switch (callee.kind()) {
            .native => {
                const ctx: *anyopaque = @ptrCast(self.host);
                return callee.as_native()(ctx, Value.undef, args);
            },
            .closure => {
                const clo = callee.as(Closure);
                if (clo.proto.is_async or clo.proto.is_generator) return error.Unimplemented;
                assert(args.len <= limits.call_args_max);
                const boundary = self.fp;
                const sb = self.locals_top;
                const scratch = 1 + @as(u32, @intCast(args.len));
                if (sb + scratch > limits.locals_total_max) return error.LocalsOverflow;
                // Borrow -> own: dup the callee and each arg into the scratch window.
                gc.dup(Value.ref(clo));
                self.reg[sb] = Value.ref(clo);
                for (args, 0..) |a, k| {
                    gc.dup(a);
                    self.reg[sb + 1 + k] = a;
                }
                self.locals_top += scratch;
                self.enter_closure_reg(
                    sb,
                    @intCast(args.len),
                    Value.ref(clo),
                    self.reg[sb + 1 ..][0..args.len],
                    sentinel_return,
                ) catch |err| {
                    self.reclaim_window(sb, scratch); // enter blanked nothing on its error path
                    self.locals_top = sb;
                    return err;
                };
                self.run_until(boundary) catch |err| {
                    while (self.fp > boundary) self.pop_frame();
                    self.locals_top = sb; // the scratch window was blanked by enter_closure_reg
                    return err;
                };
                const result = self.boundary_result;
                self.boundary_result = Value.undef;
                self.locals_top = sb;
                return result;
            },
            else => return error.NotCallable,
        }
    }

    // Drop the destination's prior occupant, then store the fresh-owned result (R2).
    // Operands were already read by the caller (read-before-drop, R3), so a dst that aliases
    // a source is safe. `dst` is an ABSOLUTE register-file index inside an active window.
    inline fn write(self: *VmReg, dst: u32, v: Value) void {
        assert(dst < limits.locals_total_max);
        assert(dst < self.locals_top);
        gc.drop(self.heap, self.reg[dst]);
        self.reg[dst] = v;
    }

    // The name bytes of a name/string constant (a global name or string literal).
    fn const_name(self: *const VmReg, chunk: *const bc.Chunk, index: u16) []const u8 {
        _ = self;
        const c = chunk.constants[index];
        assert(c == .bytes);
        return c.bytes;
    }

    // The pooled (or fresh uncached) heap String for string literal `idx`, returned as an
    // OWNED reference. A warm site dups the cached pooled String (no pool hash); a cold site
    // pools it and caches the durable pointer, or builds an uncached String if the pool is
    // full. Mirrors the stack VM's make_string.
    fn make_string_value(self: *VmReg, chunk: *const bc.Chunk, idx: u16) Error!Value {
        if (chunk.string_ic[idx]) |s| {
            gc.dup(Value.ref(s)); // the pool keeps its ref; this copy needs its own
            return Value.ref(s);
        }
        const c = chunk.constants[idx];
        assert(c == .bytes);
        if (try value.pooled_string(self.heap, c.bytes)) |s| {
            chunk.string_ic[idx] = s;
            gc.dup(Value.ref(s));
            return Value.ref(s);
        }
        return Value.ref(try value.new_string(self.heap, c.bytes));
    }

    // The value of global name-constant `name_index`, as an OWNED (dup'd) reference. The
    // chunk's per-name cache resolves the stable slot once; a subsequent load indexes it.
    fn load_global(self: *VmReg, chunk: *const bc.Chunk, name_index: u16) Error!Value {
        assert(name_index < chunk.global_ic.len);
        var slot = chunk.global_ic[name_index];
        if (slot == bc.global_ic_unresolved) {
            const name = self.const_name(chunk, name_index);
            slot = self.globals.slot(name) orelse {
                self.err_message =
                    std.fmt.allocPrint(self.arena, "{s} is not defined", .{name}) catch null;
                return error.ReferenceError;
            };
            chunk.global_ic[name_index] = slot;
        }
        const v = self.globals.at(slot);
        gc.dup(v); // R4: the registry keeps its ref; the register copy needs its own
        return v;
    }

    // Concatenate two values as strings, returning a fresh OWNED heap String. The result is
    // built in the scratch arena then copied onto the heap, so it outlives the arena reset (a
    // global or array may keep it). Mirrors the stack VM's exec_add_concat.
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

    // OrdinaryGet of `obj`'s property at site `b`, returned as an OWNED (dup'd) reference: own
    // property (via the N-way IC), else the prototype chain, else undefined; array and string
    // carry an exotic own `length`. A non-object/array/string is a TypeError. The object is
    // borrowed (it stays in its register), so this never drops it. Mirrors the stack VM's
    // exec_get_prop register-blind.
    fn get_prop_value(self: *VmReg, chunk: *const bc.Chunk, obj: Value, site: u16) Error!Value {
        assert(site < chunk.prop_ic.len);
        const ic = &chunk.prop_ic[site];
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
    fn set_prop(self: *VmReg, chunk: *const bc.Chunk, obj: Value, v: Value, site: u16) Error!void {
        assert(site < chunk.prop_ic.len);
        const ic = &chunk.prop_ic[site];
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

// Ordering for `< > <= >=`. value.compare is number/number or string/string only; anything
// else is null, which reads as false (matching the stack VM's exec_compare).
const Cmp = enum { lt, gt, le, ge };
inline fn order_op(va: Value, vb: Value, comptime op: Cmp) Value {
    const result = if (value.compare(va, vb)) |order| switch (op) {
        .lt => order == .lt,
        .gt => order == .gt,
        .le => order != .gt,
        .ge => order != .lt,
    } else false;
    return Value.from_bool(result);
}

// Increment a borrowed value's refcount and hand it back as an owned reference - the
// borrow-result helper for the IC reads (R4): the source slot keeps its ref, the returned
// copy carries its own.
fn dup_value(v: Value) Value {
    gc.dup(v);
    return v;
}

// ---- tests ----

const testing = std.testing;

// A register entry/proto chunk: the stack `code` stays empty, the register program rides
// `reg_code`, and the window is `reg_count`. The inline-cache arrays default empty; a test
// that exercises strings/properties/globals fills them in its own literal.
fn reg_chunk(reg_code: []const RInst, consts: []const bc.Constant, reg_count: u32) bc.Chunk {
    return .{
        .code = &.{},
        .constants = consts,
        .protos = &.{},
        .local_count = reg_count,
        .global_ic = &.{},
        .prop_ic = &.{},
        .string_ic = &.{},
        .reg_code = reg_code,
        .reg_count = reg_count,
    };
}

test "vm_reg: r_add with dst aliasing a source increments i correctly (R3)" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // i=0; while (i < 5) i = i + 1;  -> i ends at 5. The body's `r_add i,i,one` has dst == a
    // (the aliasing hazard); R3 reads both operands before the write drops dst.
    const consts = [_]bc.Constant{ .{ .number = 0 }, .{ .number = 5 }, .{ .number = 1 } };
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
    var chunk = reg_chunk(&code, &consts, 4);
    var vr = VmReg{ .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expectEqual(@as(f64, 5), r.as_number());
    // Leak oracle: a numeric run touches no GC object, so the heap stays empty.
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: numeric ops match IEEE semantics (div/mod/sub/mul)" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    const consts = [_]bc.Constant{ .{ .number = 7 }, .{ .number = 2 } };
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
        var chunk = reg_chunk(&code, &consts, 3);
        var vr = VmReg{ .heap = &heap, .entry_chunk = &chunk };
        const r = try vr.run();
        try testing.expectEqual(c.want, r.as_number());
    }
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: string concat with dst == a == b materializes before the drop (R3 heap)" {
    var heap = gc.Heap.init(testing.allocator);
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
    var chunk = reg_chunk(&code, &consts, 1);
    chunk.string_ic = &string_ic;
    var vr = VmReg{ .heap = &heap, .arena = fba.allocator(), .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expect(r.is(.string));
    try testing.expectEqualStrings("xx", r.as(value.String).bytes);
    gc.drop(&heap, r); // the completion is owned; drop it, then the heap is clean
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: r_mov self-move on a GC object nets the refcount unchanged (R4)" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    const code = [_]RInst{
        .{ .op = .r_make_object, .dst = 0, .a = 0 },
        .{ .op = .r_mov, .dst = 0, .a = 0 },
        .{ .op = .r_halt, .a = 0 },
    };
    var chunk = reg_chunk(&code, &.{}, 1);
    var vr = VmReg{ .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expect(r.is(.object));
    gc.drop(&heap, r);
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: r_make_array moves its sources and nulls them (R8), dst == base" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    const code = [_]RInst{
        .{ .op = .r_make_object, .dst = 0, .a = 0 },
        .{ .op = .r_make_object, .dst = 1, .a = 0 },
        .{ .op = .r_make_array, .dst = 0, .a = 0, .b = 2 },
        .{ .op = .r_halt, .a = 0 },
    };
    var chunk = reg_chunk(&code, &.{}, 2);
    var vr = VmReg{ .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expect(r.is(.array));
    try testing.expectEqual(@as(usize, 2), r.as(value.Array).items.len);
    gc.drop(&heap, r); // frees the array and the two objects it owns
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: make_object + init_prop + get_prop round-trips a property (R4 borrow-result)" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    const k = try heap.atoms.intern(heap.gpa, "x");
    var prop_ic = [_]bc.PropCache{.{ .atom = k }};
    const consts = [_]bc.Constant{.{ .number = 42 }};
    const code = [_]RInst{
        .{ .op = .r_make_object, .dst = 0, .a = 1 },
        .{ .op = .r_const, .dst = 1, .a = 0 },
        .{ .op = .r_init_prop, .dst = 0, .a = 1, .b = 0 },
        .{ .op = .r_get_prop, .dst = 2, .a = 0, .b = 0 },
        .{ .op = .r_halt, .a = 2 },
    };
    var chunk = reg_chunk(&code, &consts, 3);
    chunk.prop_ic = &prop_ic;
    var vr = VmReg{ .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expectEqual(@as(f64, 42), r.as_number());
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

// A proto `(x) => x + 1`: param x in r0, a temp in r1, return the temp. param_count 1,
// capture_count 0, reg_count 2, one numeric constant.
fn inc_proto(consts: []const bc.Constant, code: []const RInst) bc.FnProto {
    return .{
        .chunk = .{
            .code = &.{},
            .constants = consts,
            .protos = &.{},
            .local_count = 2,
            .global_ic = &.{},
            .prop_ic = &.{},
            .string_ic = &.{},
            .reg_code = code,
            .reg_count = 2,
        },
        .param_count = 1,
        .capture_count = 0,
    };
}

test "vm_reg: make_closure + call + return delivers the result through the window" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // proto p0: (x) => x + 1.
    const p_consts = [_]bc.Constant{.{ .number = 1 }};
    const p_code = [_]RInst{
        .{ .op = .r_const, .dst = 1, .a = 0 }, // r1 = 1
        .{ .op = .r_add, .dst = 1, .a = 0, .b = 1 }, // r1 = x + 1
        .{ .op = .r_return, .a = 1 },
    };
    const protos = [_]bc.FnProto{inc_proto(&p_consts, &p_code)};
    // entry: r1 = closure(p0); r2 = 10; r0 = call(r1, r2); halt r0.
    const e_consts = [_]bc.Constant{.{ .number = 10 }};
    const e_code = [_]RInst{
        .{ .op = .r_make_closure, .dst = 1, .a = 0, .b = 0 },
        .{ .op = .r_const, .dst = 2, .a = 0 },
        .{ .op = .r_call, .dst = 0, .a = 1, .b = 1 },
        .{ .op = .r_halt, .a = 0 },
    };
    var chunk = bc.Chunk{
        .code = &.{},
        .constants = &e_consts,
        .protos = &protos,
        .local_count = 3,
        .global_ic = &.{},
        .prop_ic = &.{},
        .string_ic = &.{},
        .reg_code = &e_code,
        .reg_count = 3,
    };
    var vr = VmReg{ .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expectEqual(@as(f64, 11), r.as_number());
    // The closure was created, called, and dropped at the entry unwind (program is null).
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: call_value re-enters a script closure and returns its result" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    const p_consts = [_]bc.Constant{.{ .number = 1 }};
    const p_code = [_]RInst{
        .{ .op = .r_const, .dst = 1, .a = 0 },
        .{ .op = .r_add, .dst = 1, .a = 0, .b = 1 },
        .{ .op = .r_return, .a = 1 },
    };
    const proto = inc_proto(&p_consts, &p_code);
    const clo = try value.new_closure(&heap, &proto, try heap.gpa.alloc(Value, 0), null);
    // A dummy entry chunk satisfies the field; call_value drives directly, no entry run.
    const halt = [_]RInst{.{ .op = .r_halt, .a = 0 }};
    var dummy = reg_chunk(&halt, &.{}, 1);
    var vr = VmReg{ .heap = &heap, .entry_chunk = &dummy };
    const r = try vr.call_value(Value.ref(clo), &.{Value.num(41)});
    try testing.expectEqual(@as(f64, 42), r.as_number());
    gc.drop(&heap, Value.ref(clo)); // drop the test's own closure ref
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}
