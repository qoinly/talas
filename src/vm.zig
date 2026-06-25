//! Stack VM with call frames. One non-recursive loop drives whichever frame is
//! on top. Working values live on a shared value stack; each frame's locals
//! occupy a window of a shared locals stack (locals_base + slot), so deep calls
//! cost only the slots they use. Fuel bounds total instructions.
//!
//! Refcount discipline: a stack slot, a local, and a capture each OWN a
//! reference. A value copied into the stack is dup'd (loads, dup); a value moved
//! into storage is transferred without a dup (store_local after dropping the old
//! value, make_array/make_closure, return); a value that leaves the stack
//! discarded is dropped (pop, consumed operands, frame-unwind locals). A native
//! borrows its args and returns a fresh owned reference.

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const gc = @import("gc.zig");
const Host = @import("host.zig").Host;
const limits = @import("limits.zig");

const Value = value.Value;
const Closure = value.Closure;

/// A placeholder entry chunk for a Vm that only runs a job handler via call_value;
/// its entry frame is never pushed, so the chunk is never executed.
pub const empty_chunk = bc.Chunk{
    .code = &.{},
    .constants = &.{},
    .protos = &.{},
    .local_count = 0,
};

pub const Error = error{
    FuelExhausted,
    CallDepthExceeded,
    LocalsOverflow,
    ReferenceError,
    TypeError,
    NotCallable,
    TooManyObjects,
    OutOfMemory,
};

const Frame = struct {
    closure: ?*Closure,
    chunk: *const bc.Chunk,
    captures: []const Value,
    ip: u32,
    locals_base: u32,
    value_base: u32,
};

pub const Vm = struct {
    entry_chunk: *const bc.Chunk,
    host: *Host,
    heap: *gc.Heap,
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

    fn push_frame(
        self: *Vm,
        chunk: *const bc.Chunk,
        captures: []const Value,
        closure: ?*Closure,
    ) Error!void {
        if (self.fp >= limits.call_depth_max) return error.CallDepthExceeded;
        if (self.locals_top + chunk.local_count > limits.locals_total_max) {
            return error.LocalsOverflow;
        }
        const base = self.locals_top;
        var i: u32 = 0;
        while (i < chunk.local_count) : (i += 1) self.locals[base + i] = .undef;
        self.locals_top += chunk.local_count;
        self.frames[self.fp] = .{
            .closure = closure,
            .chunk = chunk,
            .captures = captures,
            .ip = 0,
            .locals_base = base,
            .value_base = self.sp,
        };
        self.fp += 1;
    }

    // Unwinds a frame: drops every local it owns and its owning closure, so a
    // returning or aborting frame leaves no reference behind.
    fn pop_frame(self: *Vm) void {
        assert(self.fp > 0);
        const frame = &self.frames[self.fp - 1];
        var i: u32 = frame.locals_base;
        while (i < self.locals_top) : (i += 1) gc.drop(self.heap, self.locals[i]);
        if (frame.closure) |clo| gc.drop(self.heap, .{ .closure = clo });
        self.locals_top = frame.locals_base;
        self.fp -= 1;
    }

    pub fn run(self: *Vm) Error!void {
        self.host.vm = self;
        try self.push_frame(self.entry_chunk, &.{}, null);
        self.run_until(0) catch |err| {
            self.unwind_all();
            return err;
        };
        assert(self.sp == 0);
        assert(self.fp == 0);
    }

    // Drops the whole stack and every active frame so an aborted run frees all it
    // created; the leak counter returns to baseline.
    fn unwind_all(self: *Vm) void {
        while (self.sp > 0) gc.drop(self.heap, self.pop());
        while (self.fp > 0) self.pop_frame();
    }

    // Runs a microtask handler (a closure or native) with one argument and yields
    // its result. There is no top-level frame; call_value drives directly. On
    // error the state is already unwound by call_value.
    pub fn run_job(self: *Vm, handler: Value, argument: Value) Error!Value {
        self.host.vm = self;
        return self.call_value(handler, &.{argument});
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
                // Constants are compile-time literals (number or borrowed string),
                // never GC, so the stack borrows them without a dup.
                .push_const => self.push(frame.chunk.constants[inst.operand]),
                .push_undef => self.push(.undef),
                .dup => {
                    assert(self.sp > 0);
                    const top = self.stack[self.sp - 1];
                    gc.dup(top);
                    self.push(top);
                },
                .load_local => {
                    const v = self.locals[frame.locals_base + inst.operand];
                    gc.dup(v);
                    self.push(v);
                },
                .store_local => {
                    const v = self.pop();
                    const slot = &self.locals[frame.locals_base + inst.operand];
                    gc.drop(self.heap, slot.*);
                    slot.* = v;
                },
                .load_capture => {
                    const v = frame.captures[inst.operand];
                    gc.dup(v);
                    self.push(v);
                },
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
                .eq => self.exec_equal(false),
                .ne => self.exec_equal(true),
                .not => {
                    const a = self.pop();
                    self.push(.{ .boolean = !a.is_truthy() });
                    gc.drop(self.heap, a);
                },
                .jump => {
                    assert(inst.operand < frame.chunk.code.len);
                    frame.ip = inst.operand;
                },
                .jump_if_false => {
                    assert(inst.operand < frame.chunk.code.len);
                    const v = self.pop();
                    if (!v.is_truthy()) frame.ip = inst.operand;
                    gc.drop(self.heap, v);
                },
                // Peek-jumps leave the deciding value on the stack (||, &&), so
                // they neither pop nor drop it.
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
                .pop => gc.drop(self.heap, self.pop()),
                .return_ => {
                    const ret = self.pop();
                    while (self.sp > frame.value_base) gc.drop(self.heap, self.pop());
                    self.pop_frame();
                    self.push(ret);
                },
                .halt => {
                    while (self.sp > frame.value_base) gc.drop(self.heap, self.pop());
                    self.pop_frame();
                },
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
            gc.dup(v);
            self.push(v);
            return;
        }
        self.err_message = std.fmt.allocPrint(self.arena, "{s} is not defined", .{name}) catch null;
        return error.ReferenceError;
    }

    fn exec_get_prop(self: *Vm, chunk: *const bc.Chunk, name_index: u32) Error!void {
        const name = const_name(chunk, name_index);
        const obj = self.pop();
        defer gc.drop(self.heap, obj);
        switch (obj) {
            .object => |o| {
                const prop = o.get(name);
                gc.dup(prop);
                self.push(prop);
            },
            .array => |a| self.push(length_or_undef(name, a.items.len)),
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
        defer gc.drop(self.heap, obj);
        defer gc.drop(self.heap, key);
        if (obj == .array and key == .number) {
            const items = obj.array.items;
            const n = key.number;
            if (n >= 0 and @floor(n) == n and n < @as(f64, @floatFromInt(items.len))) {
                const elem = items[@as(usize, @intFromFloat(n))];
                gc.dup(elem);
                self.push(elem);
                return;
            }
        }
        self.push(.undef);
    }

    fn exec_make_array(self: *Vm, count: u32) Error!void {
        assert(count <= self.sp);
        const items = self.heap.gpa.alloc(Value, count) catch return error.OutOfMemory;
        var i: u32 = count;
        while (i > 0) {
            i -= 1;
            items[i] = self.pop();
        }
        const arr = value.new_array(self.heap, items) catch |err| {
            for (items) |v| gc.drop(self.heap, v);
            self.heap.gpa.free(items);
            return err;
        };
        self.push(.{ .array = arr });
    }

    fn exec_make_closure(self: *Vm, chunk: *const bc.Chunk, proto_index: u32) Error!void {
        const proto = &chunk.protos[proto_index];
        assert(proto.capture_count <= self.sp);
        const captures = self.heap.gpa.alloc(Value, proto.capture_count) catch
            return error.OutOfMemory;
        var i: u32 = proto.capture_count;
        while (i > 0) {
            i -= 1;
            captures[i] = self.pop();
        }
        const clo = value.new_closure(self.heap, proto, captures) catch |err| {
            for (captures) |v| gc.drop(self.heap, v);
            self.heap.gpa.free(captures);
            return err;
        };
        self.push(.{ .closure = clo });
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
                // The native borrows the args; we drop what we lent. It returns a
                // fresh owned reference, so the result is pushed without a dup.
                const result = fn_ptr(ctx, args[0..argc]);
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, callee);
                self.push(result);
            },
            .closure => self.enter_closure(callee, args[0..argc]) catch |err| {
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, callee);
                return err;
            },
            else => {
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, callee);
                return error.NotCallable;
            },
        }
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
        const receiver = self.pop();
        switch (method) {
            .native => |fn_ptr| {
                const ctx: *anyopaque = @ptrCast(self.host);
                const result = fn_ptr(ctx, args[0..argc]);
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, method);
                gc.drop(self.heap, receiver);
                self.push(result);
            },
            .closure => {
                // No `this` binding in this subset, so the receiver is discarded.
                gc.drop(self.heap, receiver);
                self.enter_closure(method, args[0..argc]) catch |err| {
                    self.drop_slice(args[0..argc]);
                    gc.drop(self.heap, method);
                    return err;
                };
            },
            else => {
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, method);
                gc.drop(self.heap, receiver);
                return error.NotCallable;
            },
        }
    }

    fn drop_slice(self: *Vm, values: []const Value) void {
        for (values) |v| gc.drop(self.heap, v);
    }

    // On success the frame takes ownership of `callee` and moves each arg into a
    // param slot (extras are dropped). On failure it takes nothing and the caller
    // still owns callee + args.
    fn enter_closure(self: *Vm, callee: Value, args: []const Value) Error!void {
        assert(callee == .closure);
        const clo = callee.closure;
        assert(clo.proto.param_count <= clo.proto.chunk.local_count);
        assert(args.len <= limits.call_args_max);
        try self.push_frame(&clo.proto.chunk, clo.captures, clo);
        const base = self.frames[self.fp - 1].locals_base;
        var i: u32 = 0;
        while (i < clo.proto.param_count) : (i += 1) {
            self.locals[base + i] = if (i < args.len) args[i] else .undef;
        }
        var j: u32 = clo.proto.param_count;
        while (j < args.len) : (j += 1) gc.drop(self.heap, args[j]);
    }

    // Invokes a callable synchronously from inside a native (e.g. a native that
    // takes a script callback). It borrows callee + args, so it dups them for the
    // frame; the returned value is owned by the caller. State unwinds on error.
    pub fn call_value(self: *Vm, callee: Value, args: []const Value) Error!Value {
        switch (callee) {
            .native => |fn_ptr| {
                const ctx: *anyopaque = @ptrCast(self.host);
                return fn_ptr(ctx, args);
            },
            .closure => |clo| {
                assert(args.len <= limits.call_args_max);
                const base_fp = self.fp;
                const base_sp = self.sp;
                var owned: [limits.call_args_max]Value = undefined;
                for (args, 0..) |a, i| {
                    gc.dup(a);
                    owned[i] = a;
                }
                gc.dup(.{ .closure = clo });
                self.enter_closure(.{ .closure = clo }, owned[0..args.len]) catch |err| {
                    self.drop_slice(owned[0..args.len]);
                    gc.drop(self.heap, .{ .closure = clo });
                    return err;
                };
                self.run_until(base_fp) catch |err| {
                    while (self.sp > base_sp) gc.drop(self.heap, self.pop());
                    while (self.fp > base_fp) self.pop_frame();
                    return err;
                };
                assert(self.fp == base_fp);
                assert(self.sp == base_sp + 1);
                return self.pop();
            },
            else => return error.NotCallable,
        }
    }

    fn exec_add(self: *Vm) Error!void {
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
        if (a == .number and b == .number) {
            self.push(.{ .number = a.number + b.number });
            return;
        }
        const as = value.to_string(self.arena, a) catch return error.OutOfMemory;
        const bs = value.to_string(self.arena, b) catch return error.OutOfMemory;
        const joined = std.mem.concat(self.arena, u8, &.{ as, bs }) catch return error.OutOfMemory;
        self.push(.{ .string = joined });
    }

    fn exec_equal(self: *Vm, negate: bool) void {
        const b = self.pop();
        const a = self.pop();
        const equal = value.strict_equal(a, b);
        self.push(.{ .boolean = if (negate) !equal else equal });
        gc.drop(self.heap, a);
        gc.drop(self.heap, b);
    }

    fn exec_compare(self: *Vm, op: bc.Op) void {
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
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
