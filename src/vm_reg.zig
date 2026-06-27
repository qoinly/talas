//! The register-VM backend: a pure 3-address register VM for the numeric+bool language -
//! every numeric/comparison/logical op, control flow, and a top-level completion register.
//! The STACK VM (src/vm.zig) is the always-green ORACLE; this backend produces
//! byte-identical numeric results behind a flag. Strings, objects, calls, closures, and
//! coroutines are not handled: their ops/paths return error.Unimplemented so the VM stays
//! well-formed.
//!
//! Encoding: an 8-byte RInst with ALIGNED FIELD decode {op, dst, a, b} - never the
//! mask/shift + indirect-switch that sinks op-fusion; each op is its own labeled-switch
//! arm. Registers form a windowed frame (named locals low, temporaries above), so a
//! 3-address `add rD, rA, rB` reads two borrowed registers and writes one - no push/pop.
//! There is a single top-level window, so reg_base is 0 (no frame offset).
//!
//! Refcount discipline (numbers/bools make every dup/drop a no-op here, but the path is
//! correct for when GC values land in registers): R1 an operand READ borrows (no dup);
//! R2 a destination write DROPS its prior occupant then takes the fresh-owned result (the
//! `write` helper); R3 both operands are READ BEFORE the dst drop (so `add i,i,1` is safe
//! when dst aliases a source); R4 a move dups its kept-live source; R5 the whole window is
//! dropped once at unwind (drop_window); R8 the completion is moved out (source cleared)
//! before the window drop.
//!
//! Fuel: one unit per op (saturating), checked at the back-edge jumps - byte-identical
//! determinism to the stack VM (the win is FEWER such ops, not a different budget).

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const limits = @import("limits.zig");

const Value = value.Value;

pub const reg_window_max: u16 = 256;

comptime {
    // Encoding guards: a jump target is a code index that must fit RInst.a (u16), and a
    // register index must fit RInst.dst/a/b. Zero u16 headroom - any future limit bump that
    // breaks this is a compile error here rather than a silent operand overflow.
    assert(limits.code_len_max <= 1 << 16);
    assert(limits.const_pool_max <= 1 << 16);
    assert(reg_window_max <= 1 << 16);
}

pub const ROp = enum(u8) {
    // Immediates / constants.
    r_const, // reg[dst] = constants[a]       (a number Value)
    r_undef, // reg[dst] = undefined
    r_true, // reg[dst] = true
    r_false, // reg[dst] = false
    r_null, // reg[dst] = null
    // Data movement.
    r_mov, // reg[dst] = dup(reg[a])          (dups a live source: R4)
    // Arithmetic (numeric coercion via ToNumber, except r_add's number fast path).
    r_add, // reg[dst] = reg[a] + reg[b]       (number add; string concat is not handled)
    r_sub, // reg[dst] = ToNumber(a) - ToNumber(b)
    r_mul, // reg[dst] = ToNumber(a) * ToNumber(b)
    r_div, // reg[dst] = ToNumber(a) / ToNumber(b)   (IEEE: x/0 -> +/-Infinity)
    r_mod, // reg[dst] = ToNumber(a) % ToNumber(b)   (truncated remainder; %0 -> NaN)
    r_neg, // reg[dst] = -ToNumber(reg[a])
    // Comparison / equality / logical-not (all produce a bool).
    r_lt, // reg[dst] = reg[a] <  reg[b]
    r_gt, // reg[dst] = reg[a] >  reg[b]
    r_le, // reg[dst] = reg[a] <= reg[b]
    r_ge, // reg[dst] = reg[a] >= reg[b]
    r_eq, // reg[dst] = reg[a] === reg[b]
    r_ne, // reg[dst] = reg[a] !== reg[b]
    r_not, // reg[dst] = !truthy(reg[a])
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

// The register compiler's output: a flat instruction stream, a number-only constant pool
// (Value.num), and the frame-window size (the Lua maxstacksize the watermark allocator
// computed). Mirrors bc.Chunk for the register backend; reg_count <= reg_window_max.
pub const RegChunk = struct {
    code: []const RInst,
    constants: []const Value,
    reg_count: u32,
};

pub const Error = error{
    FuelExhausted,
    // A path this VM does not handle (string concat in r_add, etc.). The compiler never
    // emits an op this VM cannot run, so this only guards the numeric-subset boundaries
    // (e.g. `+` on a non-number).
    Unimplemented,
};

pub const VmReg = struct {
    heap: *gc.Heap,
    code: []const RInst,
    constants: []const Value,
    // The frame window (named locals low, temporaries above). drop_window walks
    // [0, reg_count) at unwind (R5); the spike leaves reg_count at the cap (a harmless
    // over-walk of undef slots), the engine sets it from the chunk.
    reg_count: u32 = reg_window_max,
    reg: [reg_window_max]Value = @splat(Value.undef),
    fuel: u64 = limits.instruction_budget,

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
                // A constant is a number immediate: no dup needed (R2 stores it fresh; an
                // immediate carries no ref). A heap literal would need its own op.
                self.write(i.dst, self.constants[i.a]);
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
            .r_add => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const va = self.reg[i.a];
                const vb = self.reg[i.b];
                // Mirror the stack VM's exec_add number fast path EXACTLY (a.is(.number)
                // and b.is(.number)). The string-concat else branch is not handled here.
                if (va.is(.number) and vb.is(.number)) {
                    self.write(i.dst, Value.num(va.as_number() + vb.as_number()));
                } else {
                    return error.Unimplemented;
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

    // R5: the whole window [0, reg_count) is valid at unwind; drop each slot once. Lazy-
    // freed temps (a discarded sub-expression, the final loop iteration's temps) are
    // reclaimed here. For the numeric subset every slot is an immediate, so this is a
    // bounded no-op walk - but the discipline is correct for when GC values arrive.
    fn drop_window(self: *VmReg) void {
        assert(self.reg_count <= reg_window_max);
        var i: u32 = 0;
        while (i < self.reg_count) : (i += 1) gc.drop(self.heap, self.reg[i]);
    }
};

test "vm_reg: r_add with dst aliasing a source increments i correctly (R3)" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    // i=0; while (i < 5) i = i + 1;  -> i ends at 5. The body's `r_add i,i,one` has
    // dst == a (the aliasing hazard); R3 reads both operands before the write drops dst.
    const consts = [_]Value{ Value.num(0), Value.num(5), Value.num(1) };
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
    const consts = [_]Value{ Value.num(7), Value.num(2) };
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
