//! M3 register-vs-stack SPIKE bench (throwaway, gated): times the SAME arithmetic
//! workload (arith_only's 400k loop) on the register VM (hand-lowered, the obvious
//! 3-address lowering) and the stack VM (the engine), min-of-N, reporting wall-clock and
//! the executed-op count. The hard bar: the register VM must delete >= ~20-25% of ops AND
//! win wall-clock; a miss is a NEGATIVE result (revert), the op-fusion discipline.

const std = @import("std");
const bc = @import("bytecode.zig");
const vm_reg = @import("vm_reg.zig");
const gc = @import("gc.zig");
const value = @import("value.zig");
const limits = @import("limits.zig");
const Engine = @import("engine.zig").Engine;
const register_console = @import("engine.zig").register_console;

const RInst = bc.RInst;

// arith_only hand-lowered: r0=a r1=b r2=s r3=i r4=N r5=one r6=cond r7=t. Loop body
// (ip 6..11) is lt, jump_if_false, add, add, add, jump = 6 ops/iter vs the stack VM's ~15.
const reg_const = [_]bc.Constant{
    .{ .number = 5 }, .{ .number = 7 }, .{ .number = 0 }, .{ .number = 400_000 }, .{ .number = 1 },
};
const reg_code = [_]RInst{
    .{ .op = .r_const, .dst = 0, .a = 0 }, // a = 5
    .{ .op = .r_const, .dst = 1, .a = 1 }, // b = 7
    .{ .op = .r_const, .dst = 2, .a = 2 }, // s = 0
    .{ .op = .r_const, .dst = 3, .a = 2 }, // i = 0
    .{ .op = .r_const, .dst = 4, .a = 3 }, // N = 400000
    .{ .op = .r_const, .dst = 5, .a = 4 }, // one = 1
    .{ .op = .r_lt, .dst = 6, .a = 3, .b = 4 }, // 6: cond = i < N
    .{ .op = .r_jump_if_false, .a = 6, .b = 12 }, // 7: if !cond -> halt
    .{ .op = .r_add, .dst = 7, .a = 2, .b = 0 }, // 8: t = s + a
    .{ .op = .r_add, .dst = 2, .a = 7, .b = 1 }, // 9: s = t + b
    .{ .op = .r_add, .dst = 3, .a = 3, .b = 5 }, // 10: i = i + one
    .{ .op = .r_jump, .a = 6 }, // 11: -> loop
    .{ .op = .r_halt, .a = 2 }, // 12: result = s (r_halt reads a = the completion register)
};

// The register entry chunk: the stack `code` stays empty, the program rides `reg_code`, and
// the window is 8 (r0..r7). No globals/properties/strings, so the IC arrays are empty.
const reg_chunk = bc.Chunk{
    .code = &.{},
    .constants = &reg_const,
    .protos = &.{},
    .local_count = 8,
    .global_ic = &.{},
    .prop_ic = &.{},
    .string_ic = &.{},
    .reg_code = &reg_code,
    .reg_count = 8,
};

// The same loop as source for the stack VM; ends in `s` so the completion value is the sum.
const stack_src = "var a=5; var b=7; var s=0; for(var i=0;i<400000;i=i+1){s=s+a+b;} s";

const reps = 25;

pub fn compare(gpa: std.mem.Allocator, io: std.Io) !void {
    var heap = gc.Heap.init(gpa);
    defer heap.deinit();

    // Register VM: warm, then min-of-N wall-clock; the op count is the fuel spent.
    var reg_min: u64 = std.math.maxInt(u64);
    var reg_ops: u64 = 0;
    var reg_result: f64 = 0;
    {
        var w: u32 = 0;
        while (w < 3) : (w += 1) {
            var vr = vm_reg.VmReg{ .heap = &heap, .entry_chunk = &reg_chunk };
            _ = try vr.run();
        }
        var t: u32 = 0;
        while (t < reps) : (t += 1) {
            var vr = vm_reg.VmReg{ .heap = &heap, .entry_chunk = &reg_chunk };
            const start = std.Io.Clock.now(.awake, io);
            const r = try vr.run();
            reg_min = @min(reg_min, @as(u64, @intCast(start.untilNow(io, .awake).nanoseconds)));
            reg_result = r.as_number();
            reg_ops = limits.instruction_budget - vr.fuel;
        }
    }

    // Stack VM: warm, then min-of-N wall-clock of the same loop via the engine (compile is
    // a tiny ~30-op fixed cost, negligible against the 400k-iter execute).
    var engine = try Engine.init(gpa);
    defer engine.deinit();
    try register_console(&engine);
    var stack_min: u64 = std.math.maxInt(u64);
    var stack_result: f64 = 0;
    {
        var w: u32 = 0;
        while (w < 3) : (w += 1) try engine.run_script(stack_src);
        var t: u32 = 0;
        while (t < reps) : (t += 1) {
            const start = std.Io.Clock.now(.awake, io);
            try engine.run_script(stack_src);
            stack_min = @min(stack_min, @as(u64, @intCast(start.untilNow(io, .awake).nanoseconds)));
            stack_result = engine.completion().as_number();
        }
    }

    const ok = reg_result == stack_result and reg_result == 4_800_000;
    const ratio = @as(f64, @floatFromInt(reg_min)) / @as(f64, @floatFromInt(stack_min));
    std.debug.print(
        "REGSPIKE arith_only  result reg={d} stack={d} {s}\n" ++
            "  register: {d:>7} ns  ({d} ops executed)\n" ++
            "  stack:    {d:>7} ns\n" ++
            "  wall-clock: register is {d:.2}x the stack (<1.0 = register faster)\n",
        .{
            reg_result,
            stack_result,
            if (ok) "MATCH" else "DIFFER",
            reg_min,
            reg_ops,
            stack_min,
            ratio,
        },
    );
}
