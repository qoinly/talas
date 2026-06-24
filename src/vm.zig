//! Stack VM with call frames. One non-recursive loop drives whichever frame is
//! on top. Working values live on a shared value stack; each frame's locals
//! occupy a window of a shared locals stack (locals_base + slot), so deep calls
//! cost only the slots they use. Fuel bounds total instructions.

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const Host = @import("host.zig").Host;
const limits = @import("limits.zig");

const Value = value.Value;

pub const Error = error{
    FuelExhausted,
    CallDepthExceeded,
    LocalsOverflow,
    ReferenceError,
    TypeError,
    NotCallable,
    OutOfMemory,
};

const Frame = struct {
    chunk: *const bc.Chunk,
    captures: []const Value,
    ip: u32,
    locals_base: u32,
    value_base: u32,
};

pub const Vm = struct {
    entry_chunk: *const bc.Chunk,
    host: *Host,
    arena: std.mem.Allocator,
    stack: [limits.value_stack_max]Value,
    sp: u32 = 0,
    locals: [limits.locals_total_max]Value,
    locals_top: u32 = 0,
    frames: [limits.call_depth_max]Frame,
    fp: u32 = 0,
    fuel: u64 = limits.instruction_budget,
    err_message: ?[]const u8 = null,

    fn push(self: *Vm, v: Value) void {
        assert(self.sp < limits.value_stack_max);
        self.stack[self.sp] = v;
        self.sp += 1;
    }

    fn pop(self: *Vm) Value {
        assert(self.sp > 0);
        self.sp -= 1;
        return self.stack[self.sp];
    }

    fn push_frame(self: *Vm, chunk: *const bc.Chunk, captures: []const Value) Error!void {
        if (self.fp >= limits.call_depth_max) return error.CallDepthExceeded;
        if (self.locals_top + chunk.local_count > limits.locals_total_max) {
            return error.LocalsOverflow;
        }
        const base = self.locals_top;
        var i: u32 = 0;
        while (i < chunk.local_count) : (i += 1) self.locals[base + i] = .undef;
        self.locals_top += chunk.local_count;
        self.frames[self.fp] = .{
            .chunk = chunk,
            .captures = captures,
            .ip = 0,
            .locals_base = base,
            .value_base = self.sp,
        };
        self.fp += 1;
    }

    fn pop_frame(self: *Vm) void {
        assert(self.fp > 0);
        self.locals_top = self.frames[self.fp - 1].locals_base;
        self.fp -= 1;
    }

    pub fn run(self: *Vm) Error!void {
        self.host.vm = self;
        try self.push_frame(self.entry_chunk, &.{});
        try self.run_until(0);
        assert(self.sp == 0);
    }

    // Runs frames until the stack unwinds to `min_fp`. run() drives from 0; a
    // native re-enters here (via call_value) to run a script callback to return.
    fn run_until(self: *Vm, min_fp: u32) Error!void {
        while (self.fp > min_fp) {
            const frame = &self.frames[self.fp - 1];
            if (self.fuel == 0) return error.FuelExhausted;
            self.fuel -= 1;
            assert(frame.ip < frame.chunk.code.len);
            const inst = frame.chunk.code[frame.ip];
            frame.ip += 1;
            switch (inst.op) {
                .push_const => self.push(frame.chunk.constants[inst.operand]),
                .push_undef => self.push(.undef),
                .dup => {
                    assert(self.sp > 0);
                    self.push(self.stack[self.sp - 1]);
                },
                .load_local => self.push(self.locals[frame.locals_base + inst.operand]),
                .store_local => self.locals[frame.locals_base + inst.operand] = self.pop(),
                .load_capture => self.push(frame.captures[inst.operand]),
                .load_global => try self.exec_load_global(frame.chunk, inst.operand),
                .get_prop => try self.exec_get_prop(frame.chunk, inst.operand),
                .get_index => try self.exec_get_index(),
                .make_array => try self.exec_make_array(inst.operand),
                .make_closure => try self.exec_make_closure(frame.chunk, inst.operand),
                .call => try self.exec_call(inst.operand),
                .call_method => try self.exec_call_method(inst.operand),
                .add => try self.exec_add(),
                .lt => self.exec_compare(.lt),
                .gt => self.exec_compare(.gt),
                .le => self.exec_compare(.le),
                .ge => self.exec_compare(.ge),
                .eq => {
                    const b = self.pop();
                    const a = self.pop();
                    self.push(.{ .boolean = value.strict_equal(a, b) });
                },
                .ne => {
                    const b = self.pop();
                    const a = self.pop();
                    self.push(.{ .boolean = !value.strict_equal(a, b) });
                },
                .not => {
                    const a = self.pop();
                    self.push(.{ .boolean = !a.is_truthy() });
                },
                .jump => {
                    assert(inst.operand < frame.chunk.code.len);
                    frame.ip = inst.operand;
                },
                .jump_if_false => {
                    assert(inst.operand < frame.chunk.code.len);
                    if (!self.pop().is_truthy()) frame.ip = inst.operand;
                },
                .jump_if_false_peek => {
                    assert(self.sp > 0);
                    assert(inst.operand < frame.chunk.code.len);
                    if (!self.stack[self.sp - 1].is_truthy()) frame.ip = inst.operand;
                },
                .jump_if_true_peek => {
                    assert(self.sp > 0);
                    assert(inst.operand < frame.chunk.code.len);
                    if (self.stack[self.sp - 1].is_truthy()) frame.ip = inst.operand;
                },
                .pop => _ = self.pop(),
                .return_ => {
                    const ret = self.pop();
                    self.sp = frame.value_base;
                    self.pop_frame();
                    self.push(ret);
                },
                .halt => self.pop_frame(),
            }
        }
    }

    fn const_name(chunk: *const bc.Chunk, index: u32) []const u8 {
        const v = chunk.constants[index];
        assert(v == .string);
        return v.string;
    }

    fn exec_load_global(self: *Vm, chunk: *const bc.Chunk, name_index: u32) Error!void {
        const name = const_name(chunk, name_index);
        if (self.host.global(name)) |v| {
            self.push(v);
            return;
        }
        self.err_message = std.fmt.allocPrint(self.arena, "{s} is not defined", .{name}) catch null;
        return error.ReferenceError;
    }

    fn exec_get_prop(self: *Vm, chunk: *const bc.Chunk, name_index: u32) Error!void {
        const name = const_name(chunk, name_index);
        const obj = self.pop();
        switch (obj) {
            .object => |o| self.push(o.get(name)),
            .array => |items| self.push(length_or_undef(name, items.len)),
            .string => |s| self.push(length_or_undef(name, s.len)),
            else => {
                self.err_message = std.fmt.allocPrint(
                    self.arena,
                    "cannot read '{s}' of {s}",
                    .{ name, obj.type_name() },
                ) catch null;
                return error.TypeError;
            },
        }
    }

    fn length_or_undef(name: []const u8, len: usize) Value {
        if (std.mem.eql(u8, name, "length")) return .{ .number = @floatFromInt(len) };
        return .undef;
    }

    fn exec_get_index(self: *Vm) Error!void {
        const key = self.pop();
        const obj = self.pop();
        if (obj == .array and key == .number) {
            const items = obj.array;
            const n = key.number;
            if (n >= 0 and @floor(n) == n and n < @as(f64, @floatFromInt(items.len))) {
                self.push(items[@as(usize, @intFromFloat(n))]);
                return;
            }
        }
        self.push(.undef);
    }

    fn exec_make_array(self: *Vm, count: u32) Error!void {
        assert(count <= self.sp);
        const items = self.arena.alloc(Value, count) catch return error.OutOfMemory;
        var i: u32 = count;
        while (i > 0) {
            i -= 1;
            items[i] = self.pop();
        }
        self.push(.{ .array = items });
    }

    fn exec_call(self: *Vm, argc: u32) Error!void {
        assert(argc <= limits.call_args_max);
        var args: [limits.call_args_max]Value = undefined;
        var i: u32 = argc;
        while (i > 0) {
            i -= 1;
            args[i] = self.pop();
        }
        const callee = self.pop();
        switch (callee) {
            .native => |fn_ptr| {
                const ctx: *anyopaque = @ptrCast(self.host);
                self.push(fn_ptr(ctx, args[0..argc]));
            },
            .closure => |clo| try self.enter_closure(clo, args[0..argc]),
            else => return error.NotCallable,
        }
    }

    fn enter_closure(self: *Vm, clo: *const bc.Closure, args: []const Value) Error!void {
        const proto = clo.proto;
        assert(proto.param_count <= proto.chunk.local_count);
        assert(args.len <= limits.call_args_max);
        try self.push_frame(&proto.chunk, clo.captures);
        const frame = &self.frames[self.fp - 1];
        var i: u32 = 0;
        while (i < proto.param_count) : (i += 1) {
            self.locals[frame.locals_base + i] = if (i < args.len) args[i] else .undef;
        }
    }

    fn exec_make_closure(self: *Vm, chunk: *const bc.Chunk, proto_index: u32) Error!void {
        const proto = &chunk.protos[proto_index];
        const captures = self.arena.alloc(Value, proto.capture_count) catch
            return error.OutOfMemory;
        var i: u32 = proto.capture_count;
        while (i > 0) {
            i -= 1;
            captures[i] = self.pop();
        }
        const clo = self.arena.create(bc.Closure) catch return error.OutOfMemory;
        clo.* = .{ .proto = proto, .captures = captures };
        self.push(.{ .closure = clo });
    }

    fn exec_call_method(self: *Vm, argc: u32) Error!void {
        assert(argc <= limits.call_args_max);
        var args: [limits.call_args_max]Value = undefined;
        var i: u32 = argc;
        while (i > 0) {
            i -= 1;
            args[i] = self.pop();
        }
        const method = self.pop();
        _ = self.pop();
        switch (method) {
            .native => |fn_ptr| {
                const ctx: *anyopaque = @ptrCast(self.host);
                self.push(fn_ptr(ctx, args[0..argc]));
            },
            .closure => |clo| try self.enter_closure(clo, args[0..argc]),
            else => return error.NotCallable,
        }
    }

    // Invokes a callable synchronously from inside a native (e.g. a native that
    // takes a script callback). For a closure it enters a frame and re-runs the
    // loop until that frame returns, then yields its result. State is unwound on
    // error so the caller can continue.
    pub fn call_value(self: *Vm, callee: Value, args: []const Value) Error!Value {
        switch (callee) {
            .native => |fn_ptr| {
                const ctx: *anyopaque = @ptrCast(self.host);
                return fn_ptr(ctx, args);
            },
            .closure => |clo| {
                const base_fp = self.fp;
                const base_sp = self.sp;
                const base_locals = self.locals_top;
                try self.enter_closure(clo, args);
                self.run_until(base_fp) catch |err| {
                    self.fp = base_fp;
                    self.sp = base_sp;
                    self.locals_top = base_locals;
                    return err;
                };
                assert(self.fp == base_fp);
                assert(self.sp == base_sp + 1);
                assert(self.locals_top == base_locals);
                return self.pop();
            },
            else => return error.NotCallable,
        }
    }

    fn exec_add(self: *Vm) Error!void {
        const b = self.pop();
        const a = self.pop();
        if (a == .number and b == .number) {
            self.push(.{ .number = a.number + b.number });
            return;
        }
        const as = value.to_string(self.arena, a) catch return error.OutOfMemory;
        const bs = value.to_string(self.arena, b) catch return error.OutOfMemory;
        const joined = std.mem.concat(self.arena, u8, &.{ as, bs }) catch return error.OutOfMemory;
        self.push(.{ .string = joined });
    }

    fn exec_compare(self: *Vm, op: bc.Op) void {
        const b = self.pop();
        const a = self.pop();
        const result = if (value.compare(a, b)) |order| switch (op) {
            .lt => order == .lt,
            .gt => order == .gt,
            .le => order != .gt,
            .ge => order != .lt,
            else => unreachable,
        } else false;
        self.push(.{ .boolean = result });
    }
};
