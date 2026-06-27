//! M3 register-VM PROTOTYPE SPIKE (kill-switch): a pure 3-address register VM for the
//! arithmetic hot-path op subset, built ONLY to bench register-vs-stack and answer the
//! op-fusion question (does deleting load/store_local + value-stack traffic translate to
//! a wall-clock win?). The stack VM stays the always-green ORACLE; this is throwaway
//! unless the pinned bench passes the hard bar. NOT a full backend - no objects, strings,
//! closures, coroutines; numbers + bool only.
//!
//! Encoding: an 8-byte Inst with ALIGNED FIELD decode {op, dst, a, b} - never the
//! mask/shift + indirect-switch that sank op-fusion; each op is its own labeled-switch
//! arm. Registers EXTEND a windowed frame (named locals low, temporaries above), so a
//! 3-address `add rD, rA, rB` reads two borrowed registers and writes one - no push/pop.
//!
//! Refcount discipline (numbers make it all no-ops here, but the path is correct): an
//! operand READ borrows (no dup); a destination DROPS its prior occupant then takes the
//! fresh-owned result; both operands are READ BEFORE the destination drop (so `add i,i,1`
//! is safe when dst aliases a source).

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const limits = @import("limits.zig");

const Value = value.Value;

pub const reg_window_max: u16 = 256;

pub const ROp = enum(u8) {
    r_const, // reg[dst] = constants[a]
    r_add, // reg[dst] = reg[a] + reg[b]   (number add)
    r_sub, // reg[dst] = reg[a] - reg[b]
    r_mul, // reg[dst] = reg[a] * reg[b]
    r_lt, // reg[dst] = reg[a] < reg[b]    (bool)
    r_mov, // reg[dst] = reg[a]            (dups a live source)
    r_jump, // ip = a
    r_jump_if_false, // ip = (reg[a] falsy) ? b : ip+1
    r_halt, // stop; the result is reg[dst]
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

pub const VmReg = struct {
    heap: *gc.Heap,
    code: []const RInst,
    constants: []const Value,
    reg: [reg_window_max]Value = @splat(Value.undef),
    fuel: u64 = limits.instruction_budget,

    // Runs to r_halt and returns the designated result register. Fuel is spent per op
    // (saturating) and checked at the back-edge jumps, exactly as the stack VM, so the
    // register-vs-stack comparison is apples-to-apples (the win is FEWER such ops).
    pub fn run(self: *VmReg) Error!Value {
        @memset(self.reg[0..], Value.undef);
        var ip: u32 = 0;
        dispatch: switch (self.code[ip].op) {
            .r_const => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, self.constants[i.a]);
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_add => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.num(self.num(i.a) + self.num(i.b)));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_sub => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.num(self.num(i.a) - self.num(i.b)));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_mul => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.num(self.num(i.a) * self.num(i.b)));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_lt => {
                const i = self.code[ip];
                self.fuel -|= 1;
                self.write(i.dst, Value.from_bool(self.num(i.a) < self.num(i.b)));
                ip += 1;
                continue :dispatch self.code[ip].op;
            },
            .r_mov => {
                const i = self.code[ip];
                self.fuel -|= 1;
                const src = self.reg[i.a];
                gc.dup(src); // a move keeps the source live, so the copy needs its own ref
                self.write(i.dst, src);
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
            .r_halt => return self.reg[self.code[ip].dst],
        }
    }

    inline fn num(self: *const VmReg, r: u16) f64 {
        return self.reg[r].as_number();
    }

    // Drop the destination's prior occupant, then store the fresh-owned result. Operands
    // were already read by the caller (read-before-drop), so a dst that aliases a source
    // is safe. For the number subset every drop is a no-op (no GC value lives in a reg).
    inline fn write(self: *VmReg, dst: u16, v: Value) void {
        assert(dst < reg_window_max);
        gc.drop(self.heap, self.reg[dst]);
        self.reg[dst] = v;
    }
};

pub const Error = error{FuelExhausted};
