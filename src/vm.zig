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
const Globals = @import("host.zig").Globals;
const job = @import("job.zig");
const limits = @import("limits.zig");
const abstract_ops = @import("abstract_ops.zig");

const Value = value.Value;
const Closure = value.Closure;

/// A placeholder entry chunk for a Vm that only runs a job handler via call_value;
/// its entry frame is never pushed, so the chunk is never executed.
pub const empty_chunk = bc.Chunk{
    .code = &.{},
    .constants = &.{},
    .protos = &.{},
    .local_count = 0,
    .global_ic = &.{},
    .prop_ic = &.{},
    .string_ic = &.{},
};

pub const Error = error{
    FuelExhausted,
    CallDepthExceeded,
    LocalsOverflow,
    StackOverflow,
    ReferenceError,
    TypeError,
    NotCallable,
    // A user `throw` whose value escaped every active handler: an uncaught exception.
    Thrown,
    // More open try regions than handler_stack_max: a fatal, uncatchable resource error.
    HandlerOverflow,
    CoroutineRunning,
    TooManyObjects,
    TooManyAtoms,
    PropertyCountExceeded,
    TooManyShapes,
    TooManySymbolKeys,
    TooManyJobs,
    TooManyReactions,
    OutOfMemory,
};

// One open try region: catch_pc is the catch entry, value_base the value-stack watermark at
// try-entry (the unwind drains down to it), fp the frame count at try-entry (the unwind pops
// callee frames down to it). fp identifies the owning frame, so pop_frame can trim a leaving
// frame's handlers and the unwind can stop at the right frame.
// scratch: the scratch arena's fill when the try began; a catch gives back what the try block
// left there (a caught fault's message, a native's that threw).
const Handler = struct { fp: u32, catch_pc: u32, value_base: u32, scratch: usize = 0 };

const Frame = struct {
    closure: ?*Closure,
    chunk: *const bc.Chunk,
    captures: []const Value,
    ip: u32,
    locals_base: u32,
    value_base: u32,
    // The program owning `chunk`; a closure made in this frame takes a ref on it so
    // its bytecode outlives the run. Null when the run makes no closure (the fast
    // scratch path) and for the test/empty frames.
    program: ?*bc.Program = null,
    // Non-null for a generator frame: yield suspends the frame back into it.
    coro: ?*value.Coroutine = null,
    // The `this` binding, OWNED by the frame: undefined for a plain call, the receiver
    // for a method call, the fresh instance for a `new`. Dropped once at pop_frame.
    this_val: Value = Value.undef,
    // Set for a `new` frame: a return of a non-object substitutes the instance.
    is_construct: bool = false,
    // A derived-class constructor frame: `this` is unreadable until super()
    // runs (a REAL runtime check - the spec's this-TDZ ReferenceError).
this_locked: bool = false,
    // A derived constructor's (or a pending arrow's) this cell, shared with the arrows made
    // while `this` is locked; super() fills it. OWNED by the frame; null when never needed.
    this_cell: ?*value.Cell = null,
};

pub const Vm = struct {
    entry_chunk: *const bc.Chunk,
    // The program owning entry_chunk (the top-level run). Closures the entry frame
    // makes take a ref on it. Null for a closure-free run (the fast scratch path, no
    // Program) or a job-drain Vm (it runs no entry chunk).
    program: ?*bc.Program = null,
    // Written into the root frame between push_frame's zeroing and the
    // first instruction; only the engine's module path passes a
    // non-empty slice (job/coroutine entries never push the entry frame).
    module_seeds: []const bc.CellSeed = &.{},
    host: *Host,
    heap: *gc.Heap,
    arena: std.mem.Allocator,
    stack: [limits.value_stack_max]Value,
    sp: u32 = 0,
    locals: [limits.locals_total_max]Value,
    locals_top: u32 = 0,
    frames: [limits.call_depth_max]Frame,
    fp: u32 = 0,
    // The open-try-region stack: push_handler records a Handler, pop_handler/throw_/pop_frame
    // remove them. hp is the active count.
    handlers: [limits.handler_stack_max]Handler = undefined,
    // The scratch fill the last caught handler recorded (see Handler.scratch).
    caught_scratch: usize = 0,
    hp: u32 = 0,
    // The native re-entry depth (call_value / call_with_this). A callable-object handler
    // dispatches on the native stack WITHOUT a frame, so the fp bound cannot catch a chain
    // of them (e.g. a bound function whose target is another bound function); this counter
    // bounds that recursion so adversarial input fails with CallDepthExceeded, not a crash.
    native_depth: u32 = 0,
    // The in-flight thrown value during an unwind that escapes this run segment: OWNED while
    // set, .undef otherwise. It survives the unwind to reach a catch (then becomes .undef) or
    // is dropped when an uncaught throw tears the run down.
    pending_exception: Value = Value.undef,
    fuel: u64 = limits.instruction_budget,
    err_message: ?[]const u8 = null,
    // The top-level completion value, captured by halt (the value of the last
    // direct top-level statement). The engine moves it out after a successful
    // run; on an aborted run halt never runs, so it stays .undef (no cleanup).
    completion: Value = Value.undef,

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

    // Call a native (or a host object's call/construct handler) and give back the scratch arena
    // it used: its result and any staged throw are heap Values, so its temporaries are garbage
    // once it returns. A long loop of string-building natives then runs in constant arena space.
    inline fn scoped_native(self: *Vm, f: value.NativeFn, ctx: *anyopaque, this: Value, args: []const Value) Value {
        const mark = self.host.scratch_mark();
        const r = f(ctx, this, args);
        self.host.scratch_trim(mark, self.err_message);
        // A string past its length bound, the heap budget or a spent scratch arena met inside the
        // native: whatever it answered, the script sees the RangeError (unless it threw its own).
        self.host.settle_native_limits();
        return r;
    }

    fn push_frame(
        self: *Vm,
        chunk: *const bc.Chunk,
        captures: []const Value,
        closure: ?*Closure,
        program: ?*bc.Program,
        prefill: u32,
        this_val: Value,
        is_construct: bool,
    ) Error!void {
        // Fuel is checked on every frame entry as well as at jumps: recursion has no loop
        // back-edge, and a script that catches the depth RangeError and recurses again must
        // still meet the budget.
        if (self.fuel == 0) return error.FuelExhausted;
        if (self.fp >= limits.call_depth_max) return error.CallDepthExceeded;
        if (self.locals_top + chunk.local_count > limits.locals_total_max) {
            return error.LocalsOverflow;
        }
        const base = self.locals_top;
        // Zero only the locals the caller will NOT fill: enter_closure writes the param
        // slots [0..prefill) right after this, so zeroing them here is a wasted
        // double-write. The caller MUST fill every slot below prefill before any read.
        assert(prefill <= chunk.local_count);
        var i: u32 = prefill;
        while (i < chunk.local_count) : (i += 1) self.locals[base + i] = Value.undef;
        self.locals_top += chunk.local_count;
        self.frames[self.fp] = .{
            .closure = closure,
            .chunk = chunk,
            .captures = captures,
            .ip = 0,
            .locals_base = base,
            .value_base = self.sp,
            .program = program,
            .this_val = this_val,
            .is_construct = is_construct,
            .this_locked = if (closure) |c| c.proto.is_derived_ctor else false,
        };
        const entered = &self.frames[self.fp];
        value.enter_arrow(self.heap, closure, &entered.this_val, &entered.this_locked, &entered.this_cell);
        self.fp += 1;
    }

    // Unwinds a frame: drops every local it owns and its owning closure, so a
    // returning or aborting frame leaves no reference behind.
    fn pop_frame(self: *Vm) void {
        assert(self.fp > 0);
        const frame = &self.frames[self.fp - 1];
        var i: u32 = frame.locals_base;
        while (i < self.locals_top) : (i += 1) gc.drop(self.heap, self.locals[i]);
        if (frame.closure) |clo| gc.drop(self.heap, Value.ref(clo));
        // The frame owns its `this` binding (the receiver / fresh instance); drop it once.
        gc.drop(self.heap, frame.this_val);
        if (frame.this_cell) |cell| gc.drop(self.heap, Value.ref(cell));
        self.locals_top = frame.locals_base;
        self.fp -= 1;
        // Trim handlers that belonged to the leaving frame: a frame that exits via return/halt/
        // normal flow (or is dropped during an unwind) must leave no handler behind, or a later
        // throw could jump into a dead frame. A handler's fp is the frame count at try-entry, so
        // handlers above the new fp belong to the just-popped frame.
        while (self.hp > 0 and self.handlers[self.hp - 1].fp > self.fp) self.hp -= 1;
    }

    // Drops an in-flight thrown value (set when an uncaught throw escapes a run segment) and
    // clears it, so a partial unwind at a re-entry boundary (call_value, resume_coroutine)
    // frees it exactly once. A no-op when nothing is in flight (.undef).
    fn drop_pending_exception(self: *Vm) void {
        gc.drop(self.heap, self.pending_exception);
        self.pending_exception = Value.undef;
    }

    // Unwinds the in-flight throw to the innermost handler above `min_fp` (this run segment).
    // Drains every abandoned value-stack temp down to the handler's watermark, drops every
    // callee frame down to the handler's frame, then HANDS the thrown value to the catch by
    // pushing it (the catch block stores it). Returns false (the caller raises error.Thrown)
    // when no handler is above the segment boundary. `thrown` is owned and must reach the catch
    // or the caller exactly once - here it lands on the value stack (consumed by the catch).
    fn unwind_to_handler(self: *Vm, thrown: Value, min_fp: u32) bool {
        if (self.hp == 0 or self.handlers[self.hp - 1].fp <= min_fp) return false;
        const h = self.handlers[self.hp - 1];
        self.hp -= 1; // consume the handler exactly once
        // The handler's frame is at or below the throwing frame (and its watermark at or below
        // the live stack): a frame above would have been popped, and pop_frame trims its handlers.
        assert(h.fp <= self.fp);
        assert(h.value_base <= self.sp);
        while (self.sp > h.value_base) gc.drop(self.heap, self.pop());
        while (self.fp > h.fp) self.pop_frame();
        assert(self.sp == h.value_base);
        assert(self.fp == h.fp);
        const frame = &self.frames[self.fp - 1];
        self.push(thrown); // the catch block begins by storing this into its slot
        frame.ip = h.catch_pc;
        self.caught_scratch = h.scratch;
        self.host.scratch_trim(h.scratch, self.err_message);
        return true;
    }

    pub fn run(self: *Vm) Error!void {
        self.host.vm = self;
        self.host.stack_fuel = &self.fuel;
        try self.push_frame(self.entry_chunk, &.{}, null, self.program, 0, Value.undef, false);
        // One owned ref per seeded slot (the dup); pop_frame's per-slot
        // drop balances it on every exit path. Slots were just zeroed,
        // so the raw assignment replaces nothing.
        assert(self.module_seeds.len <= self.entry_chunk.local_count);
        assert(self.frames[0].locals_base == 0); // absolute indexing below
        for (self.module_seeds) |s| {
            assert(s.slot < self.entry_chunk.local_count);
            assert(self.locals[s.slot].is(.undef)); // one seed per slot
            const v = Value.ref(s.cell);
            gc.dup(v);
            self.locals[s.slot] = v;
        }
        self.run_until(0) catch |err| {
            // An uncaught throw carries its value in pending_exception; render it into the
            // arena BEFORE unwind_all drops it (the engine reports this message).
            if (err == error.Thrown) self.set_thrown_message();
            self.unwind_all();
            return err;
        };
        assert(self.sp == 0);
        assert(self.fp == 0);
        assert(self.hp == 0); // every handler was popped on normal flow or trimmed at frame exit
    }

    // Renders the uncaught exception value as the engine-facing error message. The bytes are
    // copied into the arena so the message survives unwind_all dropping the value (to_string
    // aliases a thrown String's heap bytes, which the drop would free).
    fn set_thrown_message(self: *Vm) void {
        const rendered = value.render_thrown(self.arena, self.heap, self.pending_exception) catch
            return;
        self.err_message = self.arena.dupe(u8, rendered) catch null;
    }

    // Drops the whole stack and every active frame so an aborted run frees all it
    // created; the leak counter returns to baseline.
    fn unwind_all(self: *Vm) void {
        // Drop an in-flight thrown value (an uncaught throw) and clear the handler stack so the
        // teardown is leak-free and the next run starts clean. A staged-but-undrained native
        // throw (the host channel) is dropped too, so an aborted run frees it exactly once.
        gc.drop(self.heap, self.pending_exception);
        self.pending_exception = Value.undef;
        self.host.drop_pending_error();
        self.hp = 0;
        while (self.sp > 0) gc.drop(self.heap, self.pop());
        while (self.fp > 0) self.pop_frame();
    }

    // Runs a microtask handler (a closure or native) with one argument.
    pub fn run_job(self: *Vm, handler: Value, argument: Value) Error!Value {
        return self.call_entry(handler, &.{argument});
    }

    // Runs a host-invoked callee with an argument slice and yields its result -
    // run_job's N-arg generalization, shared with Engine.call. There is no
    // top-level frame; call_value drives directly.
    pub fn call_entry(self: *Vm, callee: Value, args: []const Value) Error!Value {
        self.host.vm = self;
        self.host.stack_fuel = &self.fuel;
        return self.call_value(callee, args) catch |err| {
            // A native callee that threw via the host channel has no enclosing dispatch frame to
            // drain it; drop the staged Error here so the abandoned channel leaks nothing.
            self.host.drop_pending_error();
            return err;
        };
    }

    // The per-instruction fetch every handler ends with: spend one fuel unit and read
    // the next instruction. Infallible (no per-op error-union check on the hot path):
    // the fuel BOUND is enforced at the jump ops (loop back-edges), so an infinite loop
    // still hits it; a loop-free run is bounded by code_len_max regardless. The
    // decrement saturates so fuel cannot wrap past 0 between back-edge checks.
    fn step(self: *Vm, frame: *Frame) bc.Inst {
        self.fuel -|= 1;
        assert(frame.ip < frame.chunk.code.len);
        const inst = frame.chunk.code[frame.ip];
        frame.ip += 1;
        return inst;
    }

    // The fuel bound, checked at each jump (every loop's back-edge is a jump), so the
    // common per-op path stays branch-and-error-free. Spent fuel saturated at 0, so this
    // fires within one extra iteration of the budget - deterministic and finite.
    fn check_fuel(self: *const Vm) Error!void {
        assert(self.fuel <= limits.instruction_budget_max); // only ever saturates downward
        if (self.fuel == 0) return error.FuelExhausted;
    }

    // Drives the dispatch loop, catching the CATCHABLE faults it raises and routing them
    // through the handler stack so try/catch sees a JS Error. A user throw, a native throw
    // (the host channel, already a JS Error in pending_exception), and the engine's semantic
    // faults (TypeError/ReferenceError/NotCallable, minted here into the matching Error object)
    // unwind to the innermost handler in this segment; when none is open the fault re-propagates
    // unchanged. The DETERMINISM/RESOURCE faults (FuelExhausted/CallDepthExceeded/StackOverflow/
    // LocalsOverflow/HandlerOverflow/OutOfMemory/the TooMany*) are NOT catchable: catch_value
    // leaves them null so they propagate FATALLY past every catch (the fuel/depth bounds - LAW).
    fn run_until(self: *Vm, min_fp: u32) Error!void {
        while (true) {
            self.run_dispatch(min_fp) catch |err| {
                if (self.handler_above(min_fp)) {
                    if (self.catch_value(err)) |thrown| {
                        self.charge_throw() catch |fe| {
                            gc.drop(self.heap, thrown);
                            return fe;
                        };
                        const caught = self.unwind_to_handler(thrown, min_fp);
                        assert(caught); // handler_above proved one is open in this segment
                        self.err_message = null; // a fresh message for the next fault
                        // The fault's message now lives in the caught Error: its scratch text
                        // (and the try block's) is garbage.
                        self.host.scratch_trim(self.caught_scratch, null);
                        continue;
                    }
                }
                return err;
            };
            return;
        }
    }

    // Is an exception handler open above `min_fp` (catchable in this run segment)? The exact
    // condition unwind_to_handler accepts, so a true here makes the unwind below succeed.
    // A throw a handler catches costs fuel for the error it made and the frames its unwind pops,
    // so a loop that throws and catches meets the budget like one that computes. Only called
    // with a handler open.
    fn charge_throw(self: *Vm) Error!void {
        assert(self.hp > 0);
        const frames = self.fp - self.handlers[self.hp - 1].fp;
        self.fuel -|= self.host.catch_fuel +| @as(u64, frames) *| self.host.catch_frame_fuel;
        if (self.fuel == 0) {
            // The budget, not the fault, ends the run - spent on catching errors.
            self.err_message = "instruction budget exhausted: too many caught errors";
            return error.FuelExhausted;
        }
    }

    fn handler_above(self: *const Vm, min_fp: u32) bool {
        return self.hp > 0 and self.handlers[self.hp - 1].fp > min_fp;
    }

    // The OWNED thrown value for a CATCHABLE fault, or null for a FATAL one (no Error minted).
    // error.Thrown already carries its value in pending_exception (a user/native throw); a
    // semantic fault mints the matching JS Error from the VM's message. A null result (a
    // resource/determinism fault, or a mint failure when Error is unregistered) is uncatchable.
    fn catch_value(self: *Vm, err: Error) ?Value {
        return switch (err) {
            error.Thrown => blk: {
                // error.Thrown marks the value as set: it may be undefined itself.
                const v = self.pending_exception;
                self.pending_exception = Value.undef;
                break :blk v;
            },
            error.TypeError, error.NotCallable => self.mint_error(.type_error),
            error.ReferenceError => self.mint_error(.reference_error),
            // Recursion past a frame, locals, value-stack or handler bound is the RangeError a
            // script can catch (as in V8), not the end of the run.
            // A run limit's out-of-memory (a string past its bound, the heap budget, a spent
            // scratch arena) is a catchable RangeError too; a real one stays fatal.
            error.OutOfMemory, error.TooManyObjects, error.TooManyAtoms => blk: {
                const msg = self.host.take_limit_message() orelse break :blk null;
                self.err_message = msg;
                break :blk self.mint_error(.range_error);
            },
            error.CallDepthExceeded, error.LocalsOverflow, error.StackOverflow, error.HandlerOverflow => blk: {
                self.err_message = "Maximum call stack size exceeded";
                break :blk self.mint_error(.range_error);
            },
            else => null,
        };
    }

    // Mint the JS Error object for a semantic fault, message from the fault site (err_message)
    // or the kind's default. Null when the Error built-ins are not registered, leaving the
    // underlying fault fatal.
    // The fault of calling (or constructing) what is not callable, with the message naming the
    // callee as the script wrote it: "o.x is not a function". The running frame's ip is one
    // past the call instruction; a call the compiler recorded no text for says "value".
    fn not_callable(self: *Vm, what: []const u8) Error {
        if (self.err_message == null and self.fp > 0) {
            const frame = &self.frames[self.fp - 1];
            const text = if (frame.ip > 0) frame.chunk.call_site_text(frame.ip - 1) else null;
            self.err_message = std.fmt.allocPrint(self.arena, "{s} is not a {s}", .{ text orelse "value", what }) catch null;
        }
        return error.NotCallable;
    }

    fn mint_error(self: *Vm, kind: Host.ErrorKind) ?Value {
        const msg = self.err_message orelse kind.default_message();
        return self.host.make_error(kind, msg);
    }

    // Drain a staged native throw (host.pending_error) into the VM's pending_exception and raise
    // error.Thrown, entering the handler-stack unwind. The native returned Value.undef, so the
    // dispatch arm dropped that result before calling this.
    fn raise_pending(self: *Vm) Error {
        assert(self.host.pending_set);
        self.pending_exception = self.host.take_error();
        return error.Thrown;
    }

    // Runs frames until the stack unwinds to `min_fp`. run() drives from 0; a
    // native re-enters here (via call_value) to run a script callback to return.
    // Dispatch is THREADED: each handler jumps straight to the next via the labeled
    // switch (`continue :dispatch`, a computed goto), so only the frame-changing ops
    // (call/return/yield/await/halt) reload `frame` - the common ops keep it.
    fn run_dispatch(self: *Vm, min_fp: u32) Error!void {
        if (self.fp <= min_fp) return;
        var frame = &self.frames[self.fp - 1];
        var inst = self.step(frame);
        dispatch: switch (inst.op) {
            // A push_const constant is always a number literal; make_string pushes the
            // interned heap String for the literal (the stack slot owns one ref, the
            // string pool keeps its own), so a string stored in a global or array
            // survives the arena reset.
            .push_const => {
                const c = frame.chunk.constants[inst.operand];
                assert(c == .number);
                self.push(Value.num(c.number));
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .make_string => {
                const idx = inst.operand;
                // Warm path: the interned String for this literal is cached at the site,
                // so a repeated literal dups it with no string-pool hash. Cold path: pool
                // it and cache the durable pointer; uncacheable only if the pool is full.
                if (frame.chunk.string_ic[idx]) |s| {
                    self.push_dup(Value.ref(s));
                } else {
                    const c = frame.chunk.constants[idx];
                    assert(c == .bytes);
                    if (try value.pooled_string(self.heap, c.bytes)) |s| {
                        frame.chunk.string_ic[idx] = s;
                        self.push_dup(Value.ref(s));
                    } else {
                        self.push(Value.ref(try value.new_string(self.heap, c.bytes)));
                    }
                }
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .push_undef => {
                self.push(Value.undef);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .push_true => {
                self.push(Value.from_bool(true));
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .push_false => {
                self.push(Value.from_bool(false));
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .push_null => {
                self.push(Value.nul);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .dup => {
                assert(self.sp > 0);
                const top = self.stack[self.sp - 1];
                gc.dup(top);
                self.push(top);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .load_local => {
                const v = self.locals[frame.locals_base + inst.operand];
                gc.dup(v);
                self.push(v);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .store_local => {
                const v = self.pop();
                const slot = &self.locals[frame.locals_base + inst.operand];
                gc.drop(self.heap, slot.*);
                slot.* = v;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .load_capture => {
                const v = frame.captures[inst.operand];
                gc.dup(v);
                self.push(v);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // Box a captured-and-assigned param at frame entry: wrap the slot's value in a
            // fresh cell so every closure that captures the param shares one mutable binding.
            // The value's ref transfers into the cell, so the slot keeps owning exactly one ref.
            .make_cell => {
                const slot = frame.locals_base + inst.operand;
                const c = try value.new_cell(self.heap, self.locals[slot]);
                self.locals[slot] = Value.ref(c);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // A boxed `var x = e` declaration: pop the value, drop any prior cell (a loop re-
            // entry), and store a fresh cell owning the value into the slot.
            .init_cell => {
                const v = self.pop();
                const slot = frame.locals_base + inst.operand;
                const c = value.new_cell(self.heap, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                gc.drop(self.heap, self.locals[slot]);
                self.locals[slot] = Value.ref(c);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // Read a boxed local: deref the cell and dup the held value onto the stack.
            .load_cell => {
                const c = self.locals[frame.locals_base + inst.operand].as(value.Cell);
                gc.dup(c.value);
                self.push(c.value);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // Write a boxed local: drop the cell's old value and store the popped one in place,
            // so every holder of the cell (this frame + every capturing closure) sees the write.
            .store_cell => {
                const v = self.pop();
                const c = self.locals[frame.locals_base + inst.operand].as(value.Cell);
                gc.drop(self.heap, c.value);
                c.value = v;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // Read a boxed capture: deref the shared cell the closure captured.
            .load_capture_cell => {
                const c = frame.captures[inst.operand].as(value.Cell);
                gc.dup(c.value);
                self.push(c.value);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // Write a boxed capture: mutate the shared cell, visible to the declaring frame.
            .store_capture_cell => {
                const v = self.pop();
                const c = frame.captures[inst.operand].as(value.Cell);
                gc.drop(self.heap, c.value);
                c.value = v;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .name_fn => {
                assert(self.sp >= 2);
                try value.name_from_key(self.heap, self.arena, self.stack[self.sp - 1], self.stack[self.sp - 2]);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // A switch's let read or written after its line, which a case may have jumped past.
            .check_hole => {
                assert(self.sp > 0);
                if (self.stack[self.sp - 1].is_hole()) return self.tdz_error(frame.chunk, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .push_hole => {
                self.push(Value.hole);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // A capture of a let/const a closure can reach before its line: the cell holds the
            // hole until the line writes it, and reading or writing it then is the ReferenceError.
            .load_capture_cell_tdz => {
                const c = frame.captures[inst.operand & 0xffff].as(value.Cell);
                if (c.value.is_hole()) return self.tdz_error(frame.chunk, inst.operand >> 16);
                gc.dup(c.value);
                self.push(c.value);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .store_capture_cell_tdz => {
                const c = frame.captures[inst.operand & 0xffff].as(value.Cell);
                if (c.value.is_hole()) return self.tdz_error(frame.chunk, inst.operand >> 16);
                const v = self.pop();
                gc.drop(self.heap, c.value);
                c.value = v;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .throw_tdz => return self.tdz_error(frame.chunk, inst.operand),
            .load_self => {
                // A named function expression's self-name: the running closure. The frame
                // keeps its closure ref, so the stack copy needs its own dup. Only emitted
                // inside a plain (non-coroutine) function body, where the frame owns a closure.
                assert(frame.closure != null);
                const v = Value.ref(frame.closure.?);
                gc.dup(v);
                self.push(v);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // The frame owns its `this` binding; each load dups it (the frame keeps owning).
            .load_this => {
                if (frame.this_locked) {
                    self.err_message =
                        "must call super constructor before accessing 'this'";
                    return error.ReferenceError;
                }
                const v = frame.this_val;
                gc.dup(v);
                self.push(v);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .load_new_target => {
                if (frame.is_construct and frame.closure != null) {
                    const v = Value.ref(frame.closure.?);
                    gc.dup(v);
                    self.push(v);
                } else {
                    self.push(Value.undef);
                }
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .load_global => {
                try self.exec_load_global(frame.chunk, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .load_global_or_undef => {
                self.exec_load_global_or_undef(frame.chunk, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .store_global => {
                try self.exec_store_global(frame.chunk, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .get_prop => {
                try self.exec_get_prop(frame.chunk, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .get_index => {
                try self.exec_get_index();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .make_object => {
                try self.exec_make_object(inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .init_prop => {
                try self.exec_init_prop(inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .set_index => {
                try self.exec_set_index();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .class_heritage => {
                try self.exec_class_heritage();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .super_call => {
                try self.exec_super_call(frame, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .super_get => {
                try self.exec_super_get(frame);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .private_get => {
                try self.exec_private_get();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .private_set => {
                try self.exec_private_set();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .private_has => {
                const key = self.pop();
                const obj = self.pop();
                defer gc.drop(self.heap, obj);
                defer gc.drop(self.heap, key);
                self.push(Value.from_bool(abstract_ops.private_has(self.host, obj, key)));
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .super_forward => {
                try self.exec_super_forward(frame);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .class_define => {
                const member = self.pop();
                const raw = self.pop();
                const target = self.pop();
                defer gc.drop(self.heap, target);
                defer gc.drop(self.heap, raw);
                defer gc.drop(self.heap, member);
                assert(!self.host.pending_set);
                const key = try self.key_to_primitive(raw);
                defer gc.drop(self.heap, key);
                const kind: abstract_ops.ClassMemberKind = switch (inst.operand) {
                    0 => .method,
                    1 => .getter,
                    else => .setter,
                };
                abstract_ops.define_class_member(self.host, target, key, member, kind);
                if (self.host.pending_set) return self.raise_pending();
                self.push(Value.undef);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .obj_extend => {
                const src = self.pop();
                defer gc.drop(self.heap, src);
                const target = self.stack[self.sp - 1];
                assert(!self.host.pending_set);
                abstract_ops.copy_data_properties(self.host, target, src);
                if (self.host.pending_set) return self.raise_pending();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // The literal entries that carry a pushed key: DEFINE (computed data)
            // or accessor-half merge; the object stays on the stack for the next
            // entry. A staged throw re-raises.
            .define_index, .init_accessor => |op| {
                const v = self.pop();
                const raw = self.pop();
                const target = self.stack[self.sp - 1];
                defer gc.drop(self.heap, raw);
                defer gc.drop(self.heap, v);
                assert(!self.host.pending_set);
                const key = try self.key_to_primitive(raw);
                defer gc.drop(self.heap, key);
                if (op == .define_index) {
                    abstract_ops.define_computed(self.host, target, key, v);
                } else {
                    const is_setter = inst.operand == 1;
                    abstract_ops.define_literal_accessor(self.host, target, key, v, is_setter);
                }
                if (self.host.pending_set) return self.raise_pending();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .set_prop => {
                try self.exec_set_prop(frame.chunk, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .make_array => {
                try self.exec_make_array(inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .array_rest => {
                try self.exec_array_rest(inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .args_rest => {
                try self.exec_args_rest(inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .dstr_open => {
                try self.exec_dstr(.open, 0);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .dstr_elem => {
                try self.exec_dstr(.elem, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .dstr_rest => {
                try self.exec_dstr(.rest, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .iter_step => {
                try self.exec_iter_step();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .iter_close_abrupt => {
                const state = self.pop();
                defer gc.drop(self.heap, state);
                abstract_ops.for_of_close_abrupt(self.host, state);
                self.push(Value.undef);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .iter_close => {
                const state = self.pop();
                defer gc.drop(self.heap, state);
                assert(!self.host.pending_set);
                abstract_ops.for_of_close(self.host, state);
                if (self.host.pending_set) return self.raise_pending();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .for_in_keys => {
                try self.exec_for_in_keys();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .arr_push => {
                const v = self.pop();
                const top = self.stack[self.sp - 1];
                if (!top.is(.array)) {
                    gc.drop(self.heap, v);
                    self.err_message = "spread target is not an array";
                    return error.TypeError;
                }
                const arr = top.as(value.Array);
                value.resize_array(self.heap, arr, arr.items.len + 1) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                arr.items[arr.items.len - 1] = v;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .arr_extend => {
                try self.exec_arr_extend();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .delegate_open, .delegate_step => |op| {
                const src = self.pop();
                defer gc.drop(self.heap, src);
                assert(!self.host.pending_set);
                const out = if (op == .delegate_open)
                    abstract_ops.delegate_open(self.host, src)
                else
                    abstract_ops.delegate_step(self.host, src);
                if (self.host.pending_set) {
                    gc.drop(self.heap, out);
                    return self.raise_pending();
                }
                self.push(out);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .obj_rest => {
                try self.exec_obj_rest();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .make_closure => {
                try self.exec_make_closure(frame.chunk, inst.operand, frame.program);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // call/call_method may enter a new frame (a closure) or stay (a native),
            // so reload `frame` to the current top afterward.
            .call => {
                try self.exec_call(inst.operand);
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .call_method => {
                try self.exec_call_method(inst.operand);
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .call_spread => {
                const argc = try self.expand_spread_args();
                try self.exec_call(argc);
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .call_method_spread => {
                const argc = try self.expand_spread_args();
                try self.exec_call_method(argc);
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // new enters a constructor frame whose `this` is a fresh instance.
            .new_op => {
                try self.exec_new(inst.operand);
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .add => {
                try self.exec_add();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .sub => {
                try self.exec_arith(.sub);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .mul => {
                try self.exec_arith(.mul);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .div => {
                try self.exec_arith(.div);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .mod => {
                try self.exec_arith(.mod);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .exp => {
                try self.exec_exp();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .bit_or, .bit_xor, .bit_and, .shl, .shr, .ushr => {
                try self.exec_bitwise(inst.op);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .neg => {
                try self.exec_neg();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .bit_not => {
                try self.exec_bit_not();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .lt => {
                try self.exec_compare(.lt);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .gt => {
                try self.exec_compare(.gt);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .le => {
                try self.exec_compare(.le);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .ge => {
                try self.exec_compare(.ge);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .eq => {
                self.exec_equal(false);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .ne => {
                self.exec_equal(true);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .abstract_eq => {
                try self.exec_abstract_equal(false);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .abstract_ne => {
                try self.exec_abstract_equal(true);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .instance_of => {
                try self.exec_instanceof();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .in_op => {
                try self.exec_in();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .delete_prop => {
                try self.exec_delete_prop(frame.chunk, inst.operand);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .delete_index => {
                try self.exec_delete_index();
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .not => {
                const a = self.pop();
                self.push(Value.from_bool(!a.is_truthy()));
                gc.drop(self.heap, a);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .type_of => {
                const a = self.pop();
                defer gc.drop(self.heap, a);
                const function_obj = a.is(.object) and
                    (value.object_call_handler(a.as(value.Object), &self.heap.atoms) != null or
                        value.object_construct_handler(
                            a.as(value.Object),
                            &self.heap.atoms,
                        ) != null);
                const name = if (function_obj) "function" else a.typeof_name();
                // The name is a static string; copy it onto the heap so the result is a
                // refcounted String like any other (it may be stored).
                const s = try value.new_string(self.heap, name);
                self.push(Value.ref(s));
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // ToString for a template substitution: a string passes through; anything
            // else coerces via to_primitive (hint string - user toString/valueOf run
            // in spec order, a throw propagates), then stringifies.
            .to_string => {
                const v = self.pop();
                defer gc.drop(self.heap, v);
                if (v.is(.string)) {
                    gc.dup(v);
                    self.push(v);
                } else {
                    const prim = try self.to_primitive(v, .string);
                    defer gc.drop(self.heap, prim);
                    if (prim.is(.symbol)) return self.symbol_error("string");
                    const bytes = value.to_string(self.host.arena, prim) catch
                        return error.OutOfMemory;
                    self.push(Value.ref(try value.new_string(self.heap, bytes)));
                }
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .gen_return_check => {
                // generator.return() asked this resumed frame to finish: fall into the cleanup.
                const coro = frame.coro.?;
                if (coro.return_requested) {
                    coro.return_requested = false;
                } else {
                    assert(inst.operand < frame.chunk.code.len);
                    frame.ip = inst.operand;
                }
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .jump => {
                try self.check_fuel(); // a loop's back-edge compiles to .jump - bound it here
                assert(inst.operand < frame.chunk.code.len);
                frame.ip = inst.operand;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .jump_if_false => {
                try self.check_fuel();
                assert(inst.operand < frame.chunk.code.len);
                const v = self.pop();
                if (!v.is_truthy()) frame.ip = inst.operand;
                gc.drop(self.heap, v);
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // Peek-jumps leave the deciding value on the stack (||, &&), so they
            // neither pop nor drop it.
            .jump_if_false_peek => {
                try self.check_fuel();
                assert(self.sp > 0);
                assert(inst.operand < frame.chunk.code.len);
                if (!self.stack[self.sp - 1].is_truthy()) frame.ip = inst.operand;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .jump_if_true_peek => {
                try self.check_fuel();
                assert(self.sp > 0);
                assert(inst.operand < frame.chunk.code.len);
                if (self.stack[self.sp - 1].is_truthy()) frame.ip = inst.operand;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .jump_if_not_nullish_peek => {
                try self.check_fuel();
                assert(self.sp > 0);
                assert(inst.operand < frame.chunk.code.len);
                if (!self.stack[self.sp - 1].is_nullish()) frame.ip = inst.operand;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .jump_if_nullish_peek => {
                try self.check_fuel();
                assert(self.sp > 0);
                assert(inst.operand < frame.chunk.code.len);
                if (self.stack[self.sp - 1].is_nullish()) frame.ip = inst.operand;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .pop => {
                gc.drop(self.heap, self.pop());
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // return_ unwinds one frame and resumes the caller; if that was the
            // bottom frame for this run, we are done.
            .return_ => {
                var ret = self.pop();
                while (self.sp > frame.value_base) gc.drop(self.heap, self.pop());
                // A derived constructor completing without super() is the spec's
                // this-TDZ ReferenceError at return (a REAL check).
                if (frame.this_locked and frame.is_construct) {
                    gc.drop(self.heap, ret);
                    self.err_message = "must call super constructor before returning";
                    return error.ReferenceError;
                }
                // A constructor that returns a non-object yields the instance instead; move
                // it out of the frame so pop_frame's this_val drop cannot double-free it.
                if (frame.is_construct and !ret.is(.object)) {
                    assert(frame.this_val.is(.object)); // the construct `this` is an object
                    gc.drop(self.heap, ret);
                    ret = frame.this_val;
                    frame.this_val = Value.undef;
                }
                self.pop_frame();
                self.push(ret);
                if (self.fp <= min_fp) return;
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // yield/await suspend the frame into its coroutine (fp shrinks); control
            // returns to whoever drove this run unless a caller frame remains.
            .yield => {
                try self.exec_yield(frame);
                if (self.fp <= min_fp) return;
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            .await_ => {
                try self.exec_await(frame);
                if (self.fp <= min_fp) return;
                frame = &self.frames[self.fp - 1];
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // Opens a try region: record the catch target and the value-stack/frame watermark.
            // A full handler stack is a fatal resource error (uncatchable, like the limits).
            .push_handler => {
                if (self.hp >= limits.handler_stack_max) return error.HandlerOverflow;
                self.handlers[self.hp] = .{
                    .fp = self.fp,
                    .catch_pc = inst.operand,
                    .value_base = self.sp,
                    .scratch = self.host.scratch_mark(),
                };
                self.hp += 1;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // The try body finished normally: discard its handler so a later throw skips it.
            .pop_handler => {
                assert(self.hp > 0);
                self.hp -= 1;
                inst = self.step(frame);
                continue :dispatch inst.op;
            },
            // pop TRANSFERS the value off the stack (no dup); the unwind moves it to the catch
            // or, when uncaught in this segment, into pending_exception for the driver.
            .throw_ => {
                const v = self.pop();
                if (self.handler_above(min_fp)) self.charge_throw() catch |fe| {
                    gc.drop(self.heap, v);
                    return fe;
                };
                if (self.unwind_to_handler(v, min_fp)) {
                    frame = &self.frames[self.fp - 1];
                    inst = self.step(frame);
                    continue :dispatch inst.op;
                }
                self.pending_exception = v;
                return error.Thrown;
            },
            // halt ends the top-level frame: capture the completion (the compiler
            // leaves exactly one value, push_undef standing in for a declaration,
            // loop, or empty program) and stop.
            .halt => {
                assert(self.sp == frame.value_base + 1);
                self.sp -= 1;
                self.completion = self.stack[self.sp];
                self.pop_frame();
                return;
            },
        }
    }

    fn const_name(chunk: *const bc.Chunk, index: u32) []const u8 {
        const c = chunk.constants[index];
        assert(c == .bytes);
        return c.bytes;
    }

    // A use of a let/const before its declaration's line ran (its TDZ).
    noinline fn tdz_error(self: *Vm, chunk: *const bc.Chunk, name_index: u32) Error {
        const name = const_name(chunk, name_index);
        self.err_message = std.fmt.allocPrint(
            self.arena,
            "Cannot access '{s}' before initialization",
            .{name},
        ) catch null;
        return error.ReferenceError;
    }

    // Global access goes through the chunk's per-constant inline cache: the first
    // execution resolves the name to its stable engine slot and caches it; every
    // later execution skips the name hash and indexes the slot array directly.
    fn exec_load_global(self: *Vm, chunk: *const bc.Chunk, name_index: u32) Error!void {
        var slot = chunk.global_ic[name_index];
        if (slot == bc.global_ic_unresolved) {
            const name = const_name(chunk, name_index);
            slot = self.host.globals.slot(name) orelse {
                self.err_message =
                    std.fmt.allocPrint(self.arena, "{s} is not defined", .{name}) catch null;
                return error.ReferenceError;
            };
            chunk.global_ic[name_index] = slot;
        }
        const v = self.host.globals.at(slot);
        gc.dup(v);
        self.push(v);
    }

    // `typeof x` on an unresolved global: push the binding's value, or undefined when no
    // global of that name exists - unlike exec_load_global, an unbound name never throws. A
    // miss leaves the IC unresolved so a later definition still binds.
    fn exec_load_global_or_undef(self: *Vm, chunk: *const bc.Chunk, name_index: u32) void {
        var slot = chunk.global_ic[name_index];
        if (slot == bc.global_ic_unresolved) {
            const name = const_name(chunk, name_index);
            slot = self.host.globals.slot(name) orelse {
                self.push(Value.undef);
                return;
            };
            chunk.global_ic[name_index] = slot;
        }
        const v = self.host.globals.at(slot);
        gc.dup(v);
        self.push(v);
    }

    // The popped value's ref is transferred to the globals map (set_global drops
    // any previous binding); a top-level `var` or assignment lands here.
    fn exec_store_global(self: *Vm, chunk: *const bc.Chunk, name_index: u32) Error!void {
        var slot = chunk.global_ic[name_index];
        if (slot == bc.global_ic_unresolved) {
            // intern may fail before the value is popped, so the stack stays intact
            // for the run's unwind on error - no leaked value.
            slot = try self.host.globals.intern(self.host.persist, const_name(chunk, name_index));
            chunk.global_ic[name_index] = slot;
        }
        self.host.globals.set_at(self.host.heap, slot, self.pop());
    }

    // OrdinaryGet: own property (via the IC), else the prototype chain. The IC covers an
    // N-way own hit (over own_shape[]/own_slot[]) and a monomorphic depth-1 proto hit
    // (proto_shape_id guards the receiver, holder_id the frozen prototype shape; the
    // holder is re-derived live, never cached as a pointer).
    fn exec_get_prop(self: *Vm, chunk: *const bc.Chunk, site: u32) Error!void {
        assert(site < chunk.prop_ic.len);
        const ic = &chunk.prop_ic[site];
        const obj = self.pop();
        defer gc.drop(self.heap, obj);
        switch (obj.kind()) {
            .object => {
                const o = obj.as(value.Object);
                const sid = o.shape.id;
                // N-way own hit: comptime-unrolled, early-out, ALWAYS runs so the warmed
                // ways stay hot past saturation. Empty ways hold the sentinel != any sid.
                inline for (0..limits.ic_poly_ways) |w| {
                    if (sid == ic.own_shape[w]) {
                        assert(ic.own_slot[w] < o.slots.len);
                        return self.push_dup(o.slots[ic.own_slot[w]]);
                    }
                }
                if (sid == ic.proto_shape_id) { // proto IC hit, holder at depth 1 from o
                    // Re-derive the holder from the RECEIVER (its own proto, else the
                    // intrinsic), never from kind_proto directly: a per-object prototype
                    // makes the holder receiver-specific.
                    if (o.shape.proto orelse self.kind_proto(.object)) |h| {
                        if (h.shape.id == ic.holder_id) {
                            assert(ic.holder_slot < h.slots.len);
                            return self.push_dup(h.slots[ic.holder_slot]);
                        }
                    }
                }
                // Own miss -> resolve via the shape (the megamorphic tier IS this bounded
                // find_slot_flags), then warm a free way (warm_own no-ops once the N ways fill).
                // An ACCESSOR slot dispatches its getter and is NEVER warmed into the data IC.
                if (o.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0) {
                        const acc = o.slots[sf.slot].as(value.Accessor);
                        return self.push(try self.accessor_get(acc, obj));
                    }
                    ic.warm_own(sid, sf.slot);
                    return self.push_dup(o.slots[sf.slot]);
                }
                if (value.object_proto_lookup(self.heap, o, ic.atom)) |hit| { // proto walk + warm
                    // An inherited accessor dispatches its getter; never cached as a data read.
                    if (hit.flags & value.attr_accessor != 0) {
                        const acc = hit.holder.slots[hit.slot].as(value.Accessor);
                        return self.push(try self.accessor_get(acc, obj));
                    }
                    ic.proto_shape_id = o.shape.id;
                    ic.holder_id = hit.holder.shape.id;
                    ic.holder_slot = hit.slot;
                    return self.push_dup(hit.holder.slots[hit.slot]);
                }
                self.push(Value.undef);
            },
            // Array/string carry the exotic own `length`, then their kind prototype.
            // No receiver shape to guard, so the proto lookup is uncached.
            .array => {
                if (self.is_length(ic.atom)) {
                    return self.push(Value.num(@floatFromInt(obj.as(value.Array).items.len)));
                }
                if (obj.as(value.Array).props) |props| {
                    if (props.shape.find_slot_flags(ic.atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0) {
                            const acc = props.slots[sf.slot].as(value.Accessor);
                            return self.push(try self.accessor_get(acc, obj));
                        }
                        return self.push_dup(props.slots[sf.slot]);
                    }
                }
                if (self.proto_lookup(.array, ic.atom)) |hit| {
                    return self.push(try self.proto_get(hit, obj));
                }
                self.push(Value.undef);
            },
            .string => {
                if (self.is_length(ic.atom)) {
                    return self.push(Value.num(@floatFromInt(obj.as(value.String).bytes.len)));
                }
                if (self.proto_lookup(.string, ic.atom)) |hit| {
                    return self.push(try self.proto_get(hit, obj));
                }
                self.push(Value.undef);
            },
            // A primitive number resolves methods through its kind prototype (Number.prototype);
            // a missing property reads undefined - only null/undefined receivers are a TypeError.
            .number => {
                if (self.proto_lookup(.number, ic.atom)) |hit| {
                    return self.push(try self.proto_get(hit, obj));
                }
                self.push(Value.undef);
            },
            // A primitive boolean resolves methods through its kind prototype, like a number.
            .boolean => {
                if (self.proto_lookup(.boolean, ic.atom)) |hit| {
                    return self.push(try self.proto_get(hit, obj));
                }
                self.push(Value.undef);
            },
            // A primitive symbol resolves methods through its kind prototype (Symbol.prototype),
            // like a number; a missing property reads undefined.
            .symbol => {
                if (self.proto_lookup(.symbol, ic.atom)) |hit| {
                    return self.push(try self.proto_get(hit, obj));
                }
                self.push(Value.undef);
            },
            // A promise resolves then/catch/finally through its kind prototype (Promise.prototype),
            // like the other non-object kinds; a missing property reads undefined.
            .promise => {
                if (value.side_props_peek(obj)) |props| if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.push(try self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj));
                    return self.push_dup(props.slots[sf.slot]);
                };
                if (self.proto_lookup(.promise, ic.atom)) |hit| {
                    return self.push_dup(hit.holder.slots[hit.slot]);
                }
                self.push(Value.undef);
            },
            // A generator object resolves next/return/throw the same way, through
            // its kind prototype.
            .coroutine => {
                if (value.side_props_peek(obj)) |props| if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.push(try self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj));
                    return self.push_dup(props.slots[sf.slot]);
                };
                if (self.proto_lookup(.coroutine, ic.atom)) |hit| {
                    return self.push_dup(hit.holder.slots[hit.slot]);
                }
                self.push(Value.undef);
            },
            // A function reads `prototype` (auto-vivified) or one of its own statics; an
            // absent static is undefined. The result is borrowed from the closure's props,
            // so push_dup gives the pushed copy its own ref. An accessor static dispatches.
            .closure => {
                const clo = obj.as(Closure);
                if (self.is_named(ic.atom, "prototype")) {
                    return self.push_dup(Value.ref(try value.closure_prototype(self.heap, clo)));
                }
                if (clo.props) |props| {
                    if (props.shape.find_slot_flags(ic.atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0) {
                            const acc = props.slots[sf.slot].as(value.Accessor);
                            return self.push(try self.accessor_get(acc, obj));
                        }
                        return self.push_dup(props.slots[sf.slot]);
                    }
                }
                // The function's own length and name, then Function.prototype (call/apply/bind).
                if (clo.props == null) {
                    if (self.is_length(ic.atom)) return self.push(Value.num(@floatFromInt(clo.proto.length)));
                    if (self.is_named(ic.atom, "name")) return self.push(Value.ref(try value.new_string(self.heap, clo.proto.name)));
                }
                if (self.proto_lookup(.closure, ic.atom)) |hit| {
                    return self.push(try self.proto_get(hit, obj));
                }
                self.push(Value.undef);
            },
            // A native function resolves call/apply/bind/toString through Function.prototype
            // (kind_proto[.native], the same intrinsic a closure uses). A native carries no
            // per-native storage, so the intrinsic own-ish props are answered minimally and
            // honestly: name is "", length is 0, and prototype is undefined (a bare native is
            // not a constructor with its own prototype). Everything else falls through.
            .native => {
                // A DELETED virtual (name/length tombstone) is not a dead
                // end: the read falls through to the prototype walk, exactly
                // like any absent own property.
                if (self.is_named(ic.atom, "name")) {
                    if (self.heap.native_override(obj.as_native(), .name)) |own| {
                        gc.dup(own.value);
                        return self.push(own.value);
                    }
                    if (self.heap.native_prop_present(obj.as_native(), .name)) {
                        const meta = self.heap.native_metadata(obj.as_native());
                        const name = if (meta) |m| m.name else "";
                        return self.push(Value.ref(try value.new_string(self.heap, name)));
                    }
                }
                if (self.is_length(ic.atom)) {
                    if (self.heap.native_override(obj.as_native(), .length)) |own| {
                        gc.dup(own.value);
                        return self.push(own.value);
                    }
                    if (self.heap.native_prop_present(obj.as_native(), .length)) {
                        const meta = self.heap.native_metadata(obj.as_native());
                        return self.push(Value.num(if (meta) |m| m.length else 0));
                    }
                }
                if (self.is_named(ic.atom, "prototype")) return self.push(Value.undef);
                if (self.proto_lookup(.native, ic.atom)) |hit| {
                    return self.push(try self.proto_get(hit, obj));
                }
                self.push(Value.undef);
            },
            else => {
                self.err_message = std.fmt.allocPrint(
                    self.arena,
                    "cannot read '{s}' of {s}",
                    .{ value.key_display_name(self.heap, ic.atom), obj.type_name() },
                ) catch null;
                return error.TypeError;
            },
        }
    }

    fn push_dup(self: *Vm, v: Value) void {
        gc.dup(v); // the slot keeps its ref; the pushed copy needs its own
        self.push(v);
    }

    // An accessor property READ: invoke `acc`'s getter with `receiver` as `this`, returning the
    // OWNED result, or undefined when there is no getter (sloppy). A re-entry that throws
    // propagates (error.Thrown). The getter is borrowed - call_with_this dups it before any
    // re-entry, the same contract to_primitive relies on, so no extra dup is needed here.
    fn accessor_get(self: *Vm, acc: *value.Accessor, receiver: Value) Error!Value {
        if (!value.is_callable(acc.get, &self.heap.atoms)) return Value.undef;
        // A getter that throws propagates its value: the property read behaves as if IT threw.
        return self.call_with_this(acc.get, receiver, &.{});
    }

    // An accessor property WRITE: invoke `acc`'s setter with `receiver` as `this` and `v` as the
    // sole argument; a missing setter is a sloppy no-op. `v` is borrowed (call_with_this dups it);
    // the setter's return value is discarded. A re-entry that throws propagates.
    fn accessor_set(self: *Vm, acc: *value.Accessor, receiver: Value, v: Value) Error!void {
        if (!value.is_callable(acc.set, &self.heap.atoms)) return; // no setter: silent no-op
        const r = try self.call_with_this(acc.set, receiver, &.{v});
        gc.drop(self.heap, r);
    }

    // Resolve a proto-chain hit to the OWNED property value: a data slot is borrow-dup'd; an
    // accessor slot dispatches its getter with `receiver` (the original access target, not the
    // holder) as `this`.
    pub fn proto_get(self: *Vm, hit: ProtoHit, receiver: Value) Error!Value {
        if (hit.flags & value.attr_accessor != 0) {
            return self.accessor_get(hit.holder.slots[hit.slot].as(value.Accessor), receiver);
        }
        const v = hit.holder.slots[hit.slot];
        gc.dup(v);
        return v;
    }

    fn is_length(self: *const Vm, atom: u32) bool {
        if (value.is_symbol_key(atom)) return false;
        return std.mem.eql(u8, self.heap.atoms.name(atom), "length");
    }

    fn array_length_value(self: *Vm, v: Value) Error!usize {
        // A Symbol's TypeError or a throwing valueOf is staged on the host: raise that one value
        // (returning the bare error made a second TypeError, or a catch saw undefined).
        const n = abstract_ops.to_number(self.host, v) catch |e| {
            if (self.host.pending_set) return self.raise_pending();
            return @as(Error, @errorCast(e));
        };
        // The staged Error must ride the pending-exception channel (a bare
        // error.Thrown with an empty channel trips the unwinder).
        if (!std.math.isFinite(n) or n < 0 or @trunc(n) != n) {
            self.host.throw_error(.range_error, "Invalid array length");
            return self.raise_pending();
        }
        if (n > @as(f64, @floatFromInt(limits.array_len_max))) {
            self.host.throw_error(.range_error, "Array length exceeds implementation limit");
            return self.raise_pending();
        }
        return @intFromFloat(n);
    }

    fn is_named(self: *const Vm, atom: u32, name: []const u8) bool {
        if (value.is_symbol_key(atom)) return false;
        return std.mem.eql(u8, self.heap.atoms.name(atom), name);
    }

    fn kind_proto(self: *const Vm, k: value.Kind) ?*value.Object {
        return self.heap.kind_proto[@intFromEnum(k)];
    }

    const ProtoHit = value.ProtoHit;

    // HasProperty on a function, promise, generator or other built-in object kind: an own key
    // (its props), a function's own prototype, length and name, then its kind's prototype chain.
    fn kind_has_property(self: *Vm, obj: Value, atom: u32) bool {
        if (value.side_props_peek(obj)) |props| {
            if (props.shape.find_slot(atom) != null) return true;
        }
        if (obj.is(.closure)) {
            if (self.is_named(atom, "prototype")) return true;
            if (obj.as(value.Closure).props == null and (self.is_length(atom) or self.is_named(atom, "name"))) return true;
        }
        return self.proto_lookup(obj.kind(), atom) != null;
    }

    // Walks `k`'s prototype chain (kind_proto[k] -> .shape.proto -> ...), then falls through to
    // Object.prototype once, bounded by proto_chain_max. The hit carries the key's flags so the
    // caller can dispatch an inherited accessor instead of reading the slot.
    fn proto_lookup(self: *const Vm, k: value.Kind, atom: u32) ?ProtoHit {
        const intrinsic = self.heap.kind_proto[@intFromEnum(value.Kind.object)];
        var holder = self.kind_proto(k) orelse return null;
        var depth: u32 = 0;
        while (true) {
            // A real runtime bound (holds under ReleaseFast): a proto cycle ends as "not found".
            if (depth >= limits.proto_chain_max) return null;
            depth += 1;
            if (holder.shape.find_slot_flags(atom)) |sf|
                return .{ .holder = holder, .slot = sf.slot, .flags = sf.flags };
            if (holder.shape.proto) |next| {
                holder = next;
            } else if (intrinsic) |i| {
                if (holder == i) return null;
                holder = i;
            } else return null;
        }
    }

    fn exec_make_object(self: *Vm, count: u32) Error!void {
        const obj = try value.new_object_sized(self.heap, count);
        self.push(Value.ref(obj));
    }

    // One property of an object literal: the object being built stays on the stack
    // (peeked, not popped) and the popped value moves into it.
    fn exec_init_prop(self: *Vm, key: u32) Error!void {
        const v = self.pop();
        assert(self.sp > 0);
        const obj = self.stack[self.sp - 1];
        assert(obj.is(.object));
        obj.as(value.Object).set(self.heap, key, v) catch |e| {
            gc.drop(self.heap, v); // set did not take the ref; the object stays for unwind to drop
            return e;
        };
    }

    // `obj.name = value`: stores the value and leaves it as the expression's result.
    // The current frame's stashed parent class, with every super() precondition
    // as a REAL runtime check: a frame outside a derived constructor, a missing
    // or non-constructor parent, and a second super() all throw.
    fn super_parent(self: *Vm, frame: *Frame) Error!*Closure {
        const clo = frame.closure orelse {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        };
        const props = clo.props orelse {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        };
        const parent = props.get_named(&self.heap.atoms, value.super_class_key);
        if (parent.is(.nul)) {
            self.err_message = "Super constructor null is not a constructor";
            return error.TypeError;
        }
        if (!parent.is(.closure)) {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        }
        if (!frame.this_locked) {
            self.err_message = "super constructor may only be called once";
            return error.ReferenceError;
        }
        return parent.as(Closure);
    }

    // super(args): run the parent constructor on this frame's instance at a
    // call boundary, then unlock `this`. The result value is undefined.
    fn exec_super_call(self: *Vm, frame: *Frame, argc: u32) Error!void {
        assert(argc <= limits.call_args_max);
        var args: [limits.call_args_max]Value = undefined;
        var i: u32 = argc;
        while (i > 0) {
            i -= 1;
            args[i] = self.pop();
        }
        const parent = self.super_parent(frame) catch |e| {
            self.drop_slice(args[0..argc]);
            return e;
        };
        frame.this_locked = false;
        const r = self.call_with_this(
            Value.ref(parent),
            frame.this_val,
            args[0..argc],
        ) catch |e| {
            self.drop_slice(args[0..argc]);
            return e;
        };
        self.drop_slice(args[0..argc]);
        // Spec: a parent constructor returning an object rebinds `this`; a
        // non-object return leaves the instance (the parent ran on it already).
        if (r.is(.object)) {
            gc.drop(self.heap, frame.this_val);
            frame.this_val = r;
        } else {
            gc.drop(self.heap, r);
        }
        value.publish_this(self.heap, frame.this_cell, frame.this_val);
        self.push(Value.undef);
    }

    // The default derived constructor's forward: pop the arguments object and
    // super-call the parent with its elements.
    fn exec_super_forward(self: *Vm, frame: *Frame) Error!void {
        const args_obj = self.pop();
        defer gc.drop(self.heap, args_obj);
        var args: [limits.call_args_max]Value = undefined;
        const argc = abstract_ops.arguments_element_slice(&self.heap.atoms, args_obj, &args);
        const parent = try self.super_parent(frame);
        frame.this_locked = false;
        const r = try self.call_with_this(Value.ref(parent), frame.this_val, args[0..argc]);
        // Spec: a parent constructor returning an object rebinds `this`; a
        // non-object return leaves the instance (the parent ran on it already).
        if (r.is(.object)) {
            gc.drop(self.heap, frame.this_val);
            frame.this_val = r;
        } else {
            gc.drop(self.heap, r);
        }
        value.publish_this(self.heap, frame.this_cell, frame.this_val);
        self.push(Value.undef);
    }

    fn exec_class_heritage(self: *Vm) Error!void {
        const parent = self.pop();
        const ctor = self.pop();
        defer gc.drop(self.heap, parent);
        defer gc.drop(self.heap, ctor);
        assert(!self.host.pending_set);
        abstract_ops.class_wire_heritage(self.host, ctor, parent);
        if (self.host.pending_set) return self.raise_pending();
        self.push(Value.undef);
    }

    // The brand-checked private read obj.#x: the key must be branded on the
    // receiver (a missing key is a REAL TypeError, never undefined).
    fn exec_private_get(self: *Vm) Error!void {
        const key = self.pop();
        const obj = self.pop();
        defer gc.drop(self.heap, obj);
        defer gc.drop(self.heap, key);
        assert(!self.host.pending_set);
        const atom_id = abstract_ops.private_brand(self.host, obj, key) orelse
            return self.raise_pending();
        self.push(try self.get_property(obj, atom_id));
    }

    // The frame's home object: the prototype (or constructor) the running
    // method was defined on, stashed at definition. Absent outside a class
    // method (a REAL TypeError - super never resolves silently).
    fn super_home(self: *Vm, frame: *Frame) Error!*value.Object {
        const clo = frame.closure orelse {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        };
        const props = clo.props orelse {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        };
        const home = props.get_named(&self.heap.atoms, value.home_object_key);
        if (!home.is(.object)) {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        }
        return home.as(value.Object);
    }

    // super.name: read the property one level above the home object. A null
    // prototype (or a never-interned name) reads undefined, per OrdinaryGet.
    fn exec_super_get(self: *Vm, frame: *Frame) Error!void {
        const key = self.pop();
        defer gc.drop(self.heap, key);
        const home = try self.super_home(frame);
        const kp = self.heap.kind_proto;
        const proto: ?*value.Object = home.shape.proto orelse blk: {
            if (home == kp[@intFromEnum(value.Kind.object)]) break :blk null;
            break :blk value.object_prototype(self.heap, home);
        };
        const p = proto orelse {
            self.push(Value.undef);
            return;
        };
        const atom_id = (try self.key_atom_lookup(key)) orelse {
            self.push(Value.undef);
            return;
        };
        self.push(try self.get_property(Value.ref(p), atom_id));
    }

    // The brand-checked private store obj.#x = value: the key must already be
    // branded on the receiver (never created here); pushes the value as the
    // assignment's result.
    fn exec_private_set(self: *Vm) Error!void {
        const v = self.pop();
        const key = self.pop();
        const obj = self.pop();
        defer gc.drop(self.heap, obj);
        defer gc.drop(self.heap, key);
        assert(!self.host.pending_set);
        _ = abstract_ops.private_brand(self.host, obj, key) orelse {
            gc.drop(self.heap, v);
            return self.raise_pending();
        };
        abstract_ops.set_computed(self.host, obj, key, v);
        if (self.host.pending_set) {
            gc.drop(self.heap, v);
            return self.raise_pending();
        }
        self.push(v);
    }

    // The computed store target[key] = value, delegated to the shared abstract
    // op (no inline cache - the named path keeps its own); pushes the value as
    // the assignment's result. A staged throw re-raises as an exception.
    fn exec_set_index(self: *Vm) Error!void {
        const v = self.pop();
        const raw = self.pop();
        const target = self.pop();
        defer gc.drop(self.heap, target);
        defer gc.drop(self.heap, raw);
        assert(!self.host.pending_set);
        const key = self.key_to_primitive(raw) catch |e| {
            gc.drop(self.heap, v);
            return e;
        };
        defer gc.drop(self.heap, key);
        abstract_ops.set_computed(self.host, target, key, v);
        if (self.host.pending_set) {
            gc.drop(self.heap, v);
            return self.raise_pending();
        }
        self.push(v);
    }

    fn exec_set_prop(self: *Vm, chunk: *const bc.Chunk, site: u32) Error!void {
        assert(site < chunk.prop_ic.len);
        const ic = &chunk.prop_ic[site];
        const v = self.pop();
        const obj = self.pop();
        defer gc.drop(self.heap, obj);
        if (!obj.is(.object)) {
            if (obj.is(.array)) {
                const arr = obj.as(value.Array);
                if (self.is_length(ic.atom)) {
                    const n = self.array_length_value(v) catch |e| {
                        gc.drop(self.heap, v);
                        return e;
                    };
                    if (!value.array_length_writable(arr, n)) return self.push(v); // sloppy: dropped
                    value.resize_array(self.heap, arr, n) catch |e| {
                        gc.drop(self.heap, v);
                        return e;
                    };
                    return self.push(v);
                }
                if (arr.props) |props| {
                    if (props.shape.find_slot_flags(ic.atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0) {
                            self.accessor_set(
                                props.slots[sf.slot].as(value.Accessor),
                                obj,
                                v,
                            ) catch |e| {
                                gc.drop(self.heap, v);
                                return e;
                            };
                            return self.push(v);
                        }
                        if (sf.flags & value.attr_writable == 0) return self.push(v); // sloppy: dropped
                    } else if (!props.extensible) {
                        return self.push(v); // sloppy: no new key on a non-extensible array
                    } else if (self.proto_lookup(.array, ic.atom)) |hit| {
                        if (hit.flags & value.attr_accessor != 0) {
                            self.accessor_set(
                                hit.holder.slots[hit.slot].as(value.Accessor),
                                obj,
                                v,
                            ) catch |e| {
                                gc.drop(self.heap, v);
                                return e;
                            };
                            return self.push(v);
                        }
                        if (hit.flags & value.attr_writable == 0) return self.push(v);
                    }
                    props.set(self.heap, ic.atom, v) catch |e| {
                        gc.drop(self.heap, v);
                        return e;
                    };
                    gc.dup(v);
                    return self.push(v);
                }
                if (self.proto_lookup(.array, ic.atom)) |hit| {
                    if (hit.flags & value.attr_accessor != 0) {
                        self.accessor_set(
                            hit.holder.slots[hit.slot].as(value.Accessor),
                            obj,
                            v,
                        ) catch |e| {
                            gc.drop(self.heap, v);
                            return e;
                        };
                        return self.push(v);
                    }
                    if (hit.flags & value.attr_writable == 0) return self.push(v);
                }
                if (arr.integrity != .none) return self.push(v); // sloppy: no new key here
                const props = value.array_props(self.heap, arr) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                props.set(self.heap, ic.atom, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                gc.dup(v);
                return self.push(v);
            }
            // A function takes its own statics: store into the closure's props, MOVING the
            // popped ref in (the stack VM's ownership rule), then leave v as the result.
            if (obj.is(.closure)) {
                const props = value.closure_props(self.heap, obj.as(Closure)) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                // An accessor static dispatches its setter rather than overwriting the cell.
                if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0) {
                        const acc = props.slots[sf.slot].as(value.Accessor);
                        self.accessor_set(acc, obj, v) catch |e| {
                            gc.drop(self.heap, v);
                            return e;
                        };
                        return self.push(v);
                    }
                    if (sf.flags & value.attr_writable == 0) return self.push(v); // sloppy: read-only
                } else if (self.is_length(ic.atom) or self.is_named(ic.atom, "name")) {
                    // Deleted, the function's length and name still inherit a read-only one from
                    // Function.prototype: a sloppy write drops.
                    return self.push(v);
                } else if (!props.extensible) {
                    return self.push(v); // sloppy: no new key on a non-extensible function
                }
                props.set(self.heap, ic.atom, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                gc.dup(v); // the moved ref now lives in props; the result keeps its own
                return self.push(v);
            }
            if (obj.is(.native)) {
                const name = self.heap.atoms.name(ic.atom);
                if (gc.Heap.native_prop_from_name(name)) |prop| {
                    if (self.heap.native_override(obj.as_native(), prop)) |own| {
                        if (own.flags & value.attr_writable != 0) {
                            self.heap.set_native_override(
                                obj.as_native(),
                                prop,
                                v,
                                own.flags,
                            ) catch |e| {
                                gc.drop(self.heap, v);
                                return e;
                            };
                        }
                        return self.push(v);
                    }
                    if (self.heap.native_prop_present(obj.as_native(), prop)) return self.push(v);
                    self.heap.set_native_override(
                        obj.as_native(),
                        prop,
                        v,
                        value.attr_default,
                    ) catch |e| {
                        gc.drop(self.heap, v);
                        return e;
                    };
                    return self.push(v);
                }
            }
            // A promise or generator object keeps its own named keys in a side object.
            if (obj.is(.promise) or obj.is(.coroutine)) {
                const props = (value.side_props(self.heap, obj) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                }).?;
                if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0) {
                        self.accessor_set(props.slots[sf.slot].as(value.Accessor), obj, v) catch |e| {
                            gc.drop(self.heap, v);
                            return e;
                        };
                        return self.push(v);
                    }
                    if (sf.flags & value.attr_writable == 0) return self.push(v);
                } else if (!props.extensible) return self.push(v);
                props.set(self.heap, ic.atom, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                gc.dup(v); // the moved ref now lives in props; the result keeps its own
                return self.push(v);
            }
            // A primitive's property write (sloppy) lands on a throwaway wrapper: an inherited
            // setter runs with the primitive as this, anything else is dropped. null and
            // undefined have no wrapper: the TypeError.
            switch (obj.kind()) {
                .string, .number, .boolean, .symbol => {
                    if (self.proto_lookup(obj.kind(), ic.atom)) |hit| {
                        if (hit.flags & value.attr_accessor != 0) {
                            const acc = hit.holder.slots[hit.slot].as(value.Accessor);
                            self.accessor_set(acc, obj, v) catch |e| {
                                gc.drop(self.heap, v);
                                return e;
                            };
                        }
                    }
                    return self.push(v);
                },
                else => {},
            }
            gc.drop(self.heap, v);
            self.err_message = std.fmt.allocPrint(
                self.arena,
                "cannot set '{s}' of {s}",
                .{ value.key_display_name(self.heap, ic.atom), obj.type_name() },
            ) catch null;
            return error.TypeError;
        }
        const o = obj.as(value.Object);
        const sid = o.shape.id;
        // N-way own-write hit: a way is warmed only after find_slot succeeded, so a hit
        // proves this exact layout HAS the key at own_slot[w] - overwrite in place.
        inline for (0..limits.ic_poly_ways) |w| {
            if (sid == ic.own_shape[w]) {
                assert(ic.own_slot[w] < o.slots.len);
                const old = o.slots[ic.own_slot[w]];
                o.slots[ic.own_slot[w]] = v;
                gc.drop(self.heap, old);
                gc.dup(v); // the original ref moved into the slot; the result keeps its own
                return self.push(v);
            }
        }
        // IC miss: one find_slot_flags walk resolves the key and its attributes. An existing key
        // overwrites in place when writable, else the assignment is a silent no-op (sloppy-mode;
        // a strict-mode TypeError is out of subset). Only a writable slot is warmed, so the
        // own-write IC hit above (which writes blind) can only ever cache a writable slot.
        if (o.shape.find_slot_flags(ic.atom)) |sf| {
            // An own ACCESSOR dispatches its setter (or is a no-op without one); the accessor slot
            // is never warmed into the data IC. `v` is the assignment result either way.
            if (sf.flags & value.attr_accessor != 0) {
                self.accessor_set(o.slots[sf.slot].as(value.Accessor), obj, v) catch |e| {
                    gc.drop(self.heap, v); // the setter threw before v became the result
                    return e;
                };
                return self.push(v);
            }
            if (sf.flags & value.attr_writable == 0) return self.push(v);
            assert(sf.slot < o.slots.len);
            const old = o.slots[sf.slot];
            o.slots[sf.slot] = v;
            gc.drop(self.heap, old);
            ic.warm_own(o.shape.id, sf.slot);
            gc.dup(v); // the original ref moved into the slot; the result keeps its own
            return self.push(v);
        }
        // An own miss consults the prototype chain for an inherited ACCESSOR: a setter is invoked
        // (receiver = o), a setter-less accessor is a no-op. A non-accessor proto hit falls through
        // to define an own (shadowing) data key. This proto walk runs only on the cold new-key
        // path - a warmed own-write hits the IC fast path above and never reaches here.
        if (value.object_proto_lookup(self.heap, o, ic.atom)) |hit| {
            if (hit.flags & value.attr_accessor != 0) {
                self.accessor_set(hit.holder.slots[hit.slot].as(value.Accessor), obj, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                return self.push(v);
            }
            // A non-writable inherited DATA property blocks the set (no shadow); a writable one
            // falls through to a fresh own (shadowing) key per OrdinarySetWithOwnDescriptor.
            if (hit.flags & value.attr_writable == 0) return self.push(v);
        }
        // A new key on a non-extensible object is a silent no-op; the popped value is the result.
        if (!o.extensible) return self.push(v);
        // A new key transitions the shape (o.set fails before moving v, so v is still owned on
        // the error path) with default writable attributes; then warm the result.
        o.set(self.heap, ic.atom, v) catch |e| {
            gc.drop(self.heap, v);
            return e;
        };
        if (o.shape.find_slot(ic.atom)) |slot| ic.warm_own(o.shape.id, slot);
        gc.dup(v);
        self.push(v);
    }

    fn exec_get_index(self: *Vm) Error!void {
        const key = self.pop();
        const obj = self.pop();
        defer gc.drop(self.heap, obj);
        defer gc.drop(self.heap, key);
        self.push(try self.get_index_value(obj, key));
    }

    // obj[key]: an array/string integer index reads the element/character directly; any other
    // key reads the property named ToString(key) (obj[k] is obj.k for a non-index key). Returns
    // an owned value (the caller pushes/stores it). A null/undefined obj is a TypeError.
    fn get_index_value(self: *Vm, obj: Value, key: Value) Error!Value {
        if (obj.is(.nul) or obj.is(.undef)) {
            self.err_message = "cannot read index of null or undefined";
            return error.TypeError;
        }
        if (obj.is(.array)) {
            if (value.to_array_index(key)) |idx| {
                const items = obj.as(value.Array).items;
                if (idx < items.len) {
                    gc.dup(items[idx]);
                    return items[idx];
                }
                return Value.undef;
            }
        }
        if (obj.is(.string)) {
            if (value.to_array_index(key)) |idx| {
                const bytes = obj.as(value.String).bytes;
                if (idx < bytes.len) {
                    return Value.ref(try value.new_string(self.heap, bytes[idx .. idx + 1]));
                }
                return Value.undef;
            }
        }
        const atom = (try self.key_atom_lookup(key)) orelse return Value.undef;
        return self.get_property(obj, atom);
    }

    // OrdinaryGet for a computed key (no inline cache): mirrors exec_get_prop's per-kind
    // resolution and returns an owned value.
    pub fn get_property(self: *Vm, obj: Value, atom: u32) Error!Value {
        switch (obj.kind()) {
            .object => {
                const o = obj.as(value.Object);
                if (o.shape.find_slot_flags(atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_get(o.slots[sf.slot].as(value.Accessor), obj);
                    const v = o.slots[sf.slot];
                    gc.dup(v);
                    return v;
                }
                if (value.object_proto_lookup(self.heap, o, atom)) |hit| {
                    const slot = hit.holder.slots[hit.slot];
                    if (hit.flags & value.attr_accessor != 0) {
                        return self.accessor_get(slot.as(value.Accessor), obj);
                    }
                    gc.dup(slot);
                    return slot;
                }
                return Value.undef;
            },
            .array => {
                if (self.is_length(atom)) {
                    return Value.num(@floatFromInt(obj.as(value.Array).items.len));
                }
                if (obj.as(value.Array).props) |props| {
                    if (props.shape.find_slot_flags(atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0)
                            return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                        const v = props.slots[sf.slot];
                        gc.dup(v);
                        return v;
                    }
                }
                if (self.proto_lookup(.array, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            .string => {
                if (self.is_length(atom)) {
                    return Value.num(@floatFromInt(obj.as(value.String).bytes.len));
                }
                if (self.proto_lookup(.string, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            .number => {
                if (self.proto_lookup(.number, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            .boolean => {
                if (self.proto_lookup(.boolean, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            .symbol => {
                if (self.proto_lookup(.symbol, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            .promise => {
                if (value.side_props_peek(obj)) |props| if (props.shape.find_slot_flags(atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                    const v = props.slots[sf.slot];
                    gc.dup(v);
                    return v;
                };
                if (self.proto_lookup(.promise, atom)) |hit| {
                    const v = hit.holder.slots[hit.slot];
                    gc.dup(v);
                    return v;
                }
                return Value.undef;
            },
            .coroutine => {
                if (value.side_props_peek(obj)) |props| if (props.shape.find_slot_flags(atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                    const v = props.slots[sf.slot];
                    gc.dup(v);
                    return v;
                };
                if (self.proto_lookup(.coroutine, atom)) |hit| {
                    const v = hit.holder.slots[hit.slot];
                    gc.dup(v);
                    return v;
                }
                return Value.undef;
            },
            .closure => {
                const clo = obj.as(Closure);
                if (self.is_named(atom, "prototype")) {
                    const p = try value.closure_prototype(self.heap, clo);
                    gc.dup(Value.ref(p));
                    return Value.ref(p);
                }
                if (clo.props) |props| {
                    if (props.shape.find_slot_flags(atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0)
                            return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                        const v = props.slots[sf.slot];
                        gc.dup(v);
                        return v;
                    }
                }
                // The function's own length and name (ExpectedArgumentCount, the declared or
                // inferred name), under any own property of the same key.
                if (clo.props == null) {
                    if (self.is_length(atom)) return Value.num(@floatFromInt(clo.proto.length));
                    if (self.is_named(atom, "name")) return Value.ref(try value.new_string(self.heap, clo.proto.name));
                }
                if (self.proto_lookup(.closure, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            .native => {
                if (self.is_named(atom, "name")) {
                    if (self.heap.native_override(obj.as_native(), .name)) |own| {
                        gc.dup(own.value);
                        return own.value;
                    }
                    if (!self.heap.native_prop_present(obj.as_native(), .name)) return Value.undef;
                    const meta = self.heap.native_metadata(obj.as_native());
                    const name = if (meta) |m| m.name else "";
                    return Value.ref(try value.new_string(self.heap, name));
                }
                if (self.is_length(atom)) {
                    if (self.heap.native_override(obj.as_native(), .length)) |own| {
                        gc.dup(own.value);
                        return own.value;
                    }
                    if (!self.heap.native_prop_present(obj.as_native(), .length))
                        return Value.undef;
                    const meta = self.heap.native_metadata(obj.as_native());
                    return Value.num(if (meta) |m| m.length else 0);
                }
                if (self.is_named(atom, "prototype")) return Value.undef;
                if (self.proto_lookup(.native, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            else => return Value.undef,
        }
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
        self.push(Value.ref(arr));
    }

    // `[a, ...r]` rest: pop the source, push a fresh array of source[start..len]. A non-array
    // source (e.g. `[...x] = null`) is a TypeError; the source is dropped on every path.
    fn exec_array_rest(self: *Vm, start: u32) Error!void {
        const src = self.pop();
        defer gc.drop(self.heap, src);
        if (!src.is(.array)) {
            self.err_message = "cannot destructure a non-array value";
            return error.TypeError;
        }
        const arr = try value.array_rest(self.heap, src.as(value.Array), start);
        self.push(Value.ref(arr));
    }

    // `...rest` parameter: pop the frame's arguments OBJECT, push a fresh array of
    // its elements from `start` on. The element count is bounded by call_args_max
    // (the same REAL bound every call obeys), so the buffer never overflows.
    fn exec_args_rest(self: *Vm, start: u32) Error!void {
        const src = self.pop();
        defer gc.drop(self.heap, src);
        assert(start <= limits.call_args_max);
        var buf: [limits.call_args_max]Value = undefined;
        const argc = abstract_ops.arguments_element_slice(&self.heap.atoms, src, &buf);
        const from = @min(start, argc);
        const arr = try value.new_array_dup(self.heap, buf[from..argc]);
        self.push(Value.ref(arr));
    }

    // `{a, ...r}` rest: pop the source, push a clone of its own enumerable props (the bound keys
    // are deleted afterward by delete_prop). A non-object source is a TypeError; source dropped.
    // Splice an iterable onto the array literal under construction at the top
    // of the stack; a staged throw re-raises as an exception.
    fn exec_arr_extend(self: *Vm) Error!void {
        const iterable = self.pop();
        defer gc.drop(self.heap, iterable);
        const arr = self.stack[self.sp - 1];
        assert(!self.host.pending_set);
        abstract_ops.array_extend(self.host, arr, iterable);
        if (self.host.pending_set) return self.raise_pending();
    }

    // One for-of step: pop the counter and the opened source, push the
    // {value, done} result; a staged throw re-raises as an exception.
    fn exec_iter_step(self: *Vm) Error!void {
        const index = self.pop();
        const state = self.pop();
        defer gc.drop(self.heap, state);
        defer gc.drop(self.heap, index);
        assert(!self.host.pending_set);
        const out = abstract_ops.iterate_step(self.host, state, index);
        if (self.host.pending_set) {
            gc.drop(self.heap, out);
            return self.raise_pending();
        }
        self.push(out);
    }

    fn exec_for_in_keys(self: *Vm) Error!void {
        const src = self.pop();
        defer gc.drop(self.heap, src);
        assert(!self.host.pending_set);
        const out = try abstract_ops.for_in_keys(self.host, src);
        if (self.host.pending_set) {
            gc.drop(self.heap, out);
            return self.raise_pending();
        }
        self.push(out);
    }

    const DstrKind = enum { open, elem, rest };

    // The lazy destructuring reads: open resolves the source (GetIterator for a
    // non-indexed one), elem/rest step or index it. A staged throw (non-iterable
    // source, an over-long rest, a throwing next) re-raises as an exception.
    fn exec_dstr(self: *Vm, kind: DstrKind, idx: u32) Error!void {
        const src = self.pop();
        defer gc.drop(self.heap, src);
        assert(!self.host.pending_set);
        assert(idx < limits.array_len_max);
        const out = switch (kind) {
            .open => abstract_ops.destructure_open(self.host, src),
            .elem => abstract_ops.destructure_element(self.host, src, idx),
            .rest => abstract_ops.destructure_rest(self.host, src, idx),
        };
        if (self.host.pending_set) {
            gc.drop(self.heap, out);
            return self.raise_pending();
        }
        self.push(out);
    }

    fn exec_obj_rest(self: *Vm) Error!void {
        const src = self.pop();
        defer gc.drop(self.heap, src);
        if (!src.is(.object)) {
            self.err_message = "cannot destructure a non-object value";
            return error.TypeError;
        }
        const obj = try value.clone_enumerable(self.heap, src.as(value.Object));
        self.push(Value.ref(obj));
    }

    fn exec_make_closure(
        self: *Vm,
        chunk: *const bc.Chunk,
        proto_index: u32,
        program: ?*bc.Program,
    ) Error!void {
        const proto = &chunk.protos[proto_index];
        assert(proto.capture_count <= self.sp);
        const captures = self.heap.gpa.alloc(Value, proto.capture_count) catch
            return error.OutOfMemory;
        var i: u32 = proto.capture_count;
        while (i > 0) {
            i -= 1;
            captures[i] = self.pop();
        }
        const clo = value.new_closure(self.heap, proto, captures, program) catch |err| {
            for (captures) |v| gc.drop(self.heap, v);
            self.heap.gpa.free(captures);
            return err;
        };
        if (proto.is_arrow) {
            assert(self.fp > 0);
            const maker = &self.frames[self.fp - 1];
            clo.lexical_this = value.arrow_kept_this(self.heap, maker.this_val, maker.this_locked, &maker.this_cell) catch |err| {
                gc.drop(self.heap, Value.ref(clo));
                return err;
            };
        }
        self.push(Value.ref(clo));
    }

    // `f(...xs)`: pop the compiler-built argument array and re-push its elements,
    // so the ordinary call path runs unchanged. Both bounds are REAL checks: the
    // arity cap is a catchable RangeError (never apply's silent clamp), and the
    // value-stack headroom errors instead of overflowing.
    fn expand_spread_args(self: *Vm) Error!u32 {
        const arr_v = self.pop();
        defer gc.drop(self.heap, arr_v);
        assert(arr_v.is(.array)); // the compiler always builds a literal array here
        const items = arr_v.as(value.Array).items;
        if (items.len > limits.call_args_max) {
            self.host.throw_error(.range_error, "too many arguments in a spread call");
            return self.raise_pending();
        }
        if (self.sp + items.len > limits.value_stack_max) return error.StackOverflow;
        for (items) |v| {
            gc.dup(v);
            self.push(v);
        }
        return @intCast(items.len);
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
        switch (callee.kind()) {
            .native => {
                const fn_ptr = callee.as_native();
                const ctx: *anyopaque = @ptrCast(self.host);
                // The native borrows the args; we drop what we lent. It returns a
                // fresh owned reference, so the result is pushed without a dup. A plain
                // call has no receiver, so `this` is undefined.
                const result = self.scoped_native(fn_ptr, ctx, Value.undef, args[0..argc]);
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, callee);
                if (self.host.pending_set) {
                    gc.drop(self.heap, result); // the throwing native returned undefined
                    return self.raise_pending();
                }
                self.push(result);
            },
            .closure => {
                const clo = callee.as(Closure);
                if (clo.proto.is_async) {
                    // An async call builds the coroutine + result promise; call_async
                    // consumes the callee and args on every path.
                    try self.call_async(clo, args[0..argc]);
                } else if (clo.proto.is_generator) {
                    // A generator call builds a coroutine that owns the callee ref.
                    const coro = self.create_coroutine(clo, args[0..argc]) catch |err| {
                        gc.drop(self.heap, callee);
                        return err;
                    };
                    self.push(Value.ref(coro));
                } else self.enter_closure(callee, args[0..argc], Value.undef, false) catch |err| {
                    self.drop_slice(args[0..argc]);
                    gc.drop(self.heap, callee);
                    return err;
                };
            },
            // A CALLABLE host object (the Symbol global) dispatches to its reserved native
            // call handler, treated exactly like a plain native; a plain object is not callable.
            .object => {
                const obj = callee.as(value.Object);
                const handler = value.object_call_handler(obj, &self.heap.atoms) orelse {
                    self.drop_slice(args[0..argc]);
                    gc.drop(self.heap, callee);
                    return self.not_callable("function");
                };
                const ctx: *anyopaque = @ptrCast(self.host);
                // The handler receives the callable object itself as `this` (borrowed, dropped
                // below) so a bound function reads its own slots; Symbol/Object ignore it.
                const result = self.scoped_native(handler, ctx, callee, args[0..argc]);
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, callee);
                if (self.host.pending_set) {
                    gc.drop(self.heap, result);
                    return self.raise_pending();
                }
                self.push(result);
            },
            else => {
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, callee);
                return self.not_callable("function");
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
        switch (method.kind()) {
            .native => {
                const fn_ptr = method.as_native();
                const ctx: *anyopaque = @ptrCast(self.host);
                // The native receives the receiver as `this` (borrowed); the VM still
                // owns and drops it after the call.
                const result = self.scoped_native(fn_ptr, ctx, receiver, args[0..argc]);
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, method);
                gc.drop(self.heap, receiver);
                if (self.host.pending_set) {
                    gc.drop(self.heap, result);
                    return self.raise_pending();
                }
                self.push(result);
            },
            .closure => {
                const clo = method.as(Closure);
                if (clo.proto.is_generator) {
                    // A generator method call builds a coroutine exactly like a plain
                    // call (no this binding rides into the suspendable frame).
                    gc.drop(self.heap, receiver);
                    const coro = self.create_coroutine(clo, args[0..argc]) catch |err| {
                        gc.drop(self.heap, method);
                        return err;
                    };
                    self.push(Value.ref(coro));
                    return;
                }
                if (clo.proto.is_async) {
                    gc.drop(self.heap, receiver);
                    try self.call_async(clo, args[0..argc]);
                    return;
                }
                // The receiver becomes `this` (transferred, not dropped); on an enter error
                // the frame took nothing, so we drop the receiver manually.
                self.enter_closure(method, args[0..argc], receiver, false) catch |err| {
                    self.drop_slice(args[0..argc]);
                    gc.drop(self.heap, method);
                    gc.drop(self.heap, receiver);
                    return err;
                };
            },
            else => {
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, method);
                gc.drop(self.heap, receiver);
                return self.not_callable("function");
            },
        }
    }

    // `new ctor(args)`: build a fresh instance whose prototype chain starts at ctor.prototype,
    // then enter the constructor with that instance as `this` (is_construct). Only a plain
    // closure is constructable - a generator/async constructor (NotCallable) and a non-closure
    // (NotCallable) are rejected, mirroring exec_call's closure arm. On any error after the
    // instance is built, its one ref is dropped exactly once.
    fn exec_new(self: *Vm, argc: u32) Error!void {
        assert(argc <= limits.call_args_max);
        var args: [limits.call_args_max]Value = undefined;
        var i: u32 = argc;
        while (i > 0) {
            i -= 1;
            args[i] = self.pop();
        }
        const callee = self.pop();
        // A CONSTRUCTABLE host object (Array, Object) routes `new X(...)` to its reserved
        // native construct handler, which returns the instance directly (no constructor frame);
        // a callable-but-not-constructable object (Symbol) has no such handler and is rejected.
        if (callee.is(.object)) {
            const cobj = callee.as(value.Object);
            if (value.object_construct_handler(cobj, &self.heap.atoms)) |handler| {
                const ctx: *anyopaque = @ptrCast(self.host);
                const result = self.scoped_native(handler, ctx, Value.undef, args[0..argc]);
                self.drop_slice(args[0..argc]);
                gc.drop(self.heap, callee);
                if (self.host.pending_set) {
                    gc.drop(self.heap, result);
                    return self.raise_pending();
                }
                self.push(result);
                return;
            }
        }
        if (!callee.is(.closure)) {
            self.drop_slice(args[0..argc]);
            gc.drop(self.heap, callee);
            return self.not_callable("constructor");
        }
        const clo = callee.as(Closure);
        // A generator/async function is not a constructor (it would have to yield an iterator
        // or a promise, not build an instance), nor is an arrow (it has no `this` of its own);
        // reject them the same on both backends.
        if (clo.proto.is_async or clo.proto.is_generator or clo.proto.is_arrow) {
            self.drop_slice(args[0..argc]);
            gc.drop(self.heap, callee);
            return self.not_callable("constructor");
        }
        const obj = value.construct_object(self.heap, clo) catch |err| {
            self.drop_slice(args[0..argc]);
            gc.drop(self.heap, callee);
            return err;
        };
        // The instance (ref 1) transfers to the frame's `this`; on enter error drop it once.
        self.enter_closure(callee, args[0..argc], Value.ref(obj), true) catch |err| {
            self.drop_slice(args[0..argc]);
            gc.drop(self.heap, callee);
            gc.drop(self.heap, Value.ref(obj));
            return err;
        };
    }

    // `x instanceof ctor`: pop ctor (top) then x (matching the compile order left=x, right=ctor),
    // test x's prototype chain, drop both operands.
    fn exec_instanceof(self: *Vm) Error!void {
        const ctor = self.pop();
        const x = self.pop();
        defer gc.drop(self.heap, x);
        defer gc.drop(self.heap, ctor);
        const result = try self.op_instanceof(x, ctor);
        self.push(result);
    }

    // The instanceof relation: ctor must be callable, then x's prototype chain is walked to
    // ctor's prototype. A script closure uses its (auto-vivified) `prototype` - the SAME object
    // get_prop("prototype") resolves, so `f.prototype` and `x instanceof f` agree on identity. A
    // callable host object (Array/Object - one carrying a call or construct handler) uses its own
    // `prototype` property; with none, nothing is an instance. A bare native is callable but has
    // no prototype object, so nothing is its instance (false, not a crash). A non-callable rhs is
    // a TypeError. Both VMs route through value.instance_of so the walk is identical.
    fn op_instanceof(self: *Vm, x: Value, ctor: Value) Error!Value {
        const target: *value.Object = switch (ctor.kind()) {
            .closure => try value.closure_prototype(self.heap, ctor.as(Closure)),
            .object => blk: {
                const o = ctor.as(value.Object);
                const atoms = &self.heap.atoms;
                if (value.object_call_handler(o, atoms) == null and
                    value.object_construct_handler(o, atoms) == null)
                {
                    self.err_message = "Right-hand side of 'instanceof' is not callable";
                    return error.TypeError;
                }
                const pv = o.get_named(atoms, "prototype");
                if (!pv.is(.object)) return Value.from_bool(false);
                break :blk pv.as(value.Object);
            },
            .native => return Value.from_bool(false),
            else => {
                self.err_message = "Right-hand side of 'instanceof' is not callable";
                return error.TypeError;
            },
        };
        return Value.from_bool(value.instance_of(self.heap, x, target));
    }

    // `key in obj`: HasProperty (own OR inherited). The RHS must be an object (a non-object is
    // a TypeError); the LHS coerces to a property key. The key is resolved to its atom WITHOUT
    // interning: a key that was never interned cannot be any object's property, so a lookup
    // miss is `false` directly - non-allocating for a string key, scratch-only otherwise.
    fn exec_in(self: *Vm) Error!void {
        const obj = self.pop();
        const key = self.pop();
        defer gc.drop(self.heap, key);
        defer gc.drop(self.heap, obj);
        // An array is an object for `in`: an integer index in range, the exotic `length`, or an
        // inherited Array.prototype member is present.
        if (obj.is(.array)) {
            const items = obj.as(value.Array).items;
            if (value.to_array_index(key)) |idx| {
                return self.push(Value.from_bool(idx < items.len));
            }
            const atom_id = (try self.key_atom_lookup(key)) orelse {
                return self.push(Value.from_bool(false));
            };
            if (self.is_length(atom_id)) return self.push(Value.from_bool(true));
            if (obj.as(value.Array).props) |props| {
                if (props.shape.find_slot(atom_id) != null) return self.push(Value.from_bool(true));
            }
            return self.push(Value.from_bool(self.proto_lookup(.array, atom_id) != null));
        }
        if (obj.is(.native)) {
            return self.push(Value.from_bool(
                try self.native_has_property_key(obj.as_native(), key),
            ));
        }
        switch (obj.kind()) {
            .closure, .promise, .coroutine, .combinator, .weak_ref, .finalization_registry => {
                const a = (try self.key_atom_lookup(key)) orelse return self.push(Value.from_bool(false));
                return self.push(Value.from_bool(self.kind_has_property(obj, a)));
            },
            else => {},
        }
        if (!obj.is(.object)) {
            self.err_message = "Cannot use 'in' operator on a non-object";
            return error.TypeError;
        }
        const atom_id = (try self.key_atom_lookup(key)) orelse {
            return self.push(Value.from_bool(false));
        };
        const present = value.has_property(self.heap, obj.as(value.Object), atom_id);
        self.push(Value.from_bool(present));
    }

    fn native_has_property_key(self: *Vm, fn_ptr: value.NativeFn, key: Value) Error!bool {
        // Scratch for the key / string / coercion text: garbage once this returns.
        const scratch_mark = self.host.scratch_mark();
        defer self.host.scratch_trim(scratch_mark, self.err_message);
        if (key.is(.string))
            return self.native_has_property_name(fn_ptr, key.as(value.String).bytes);
        if (key.is(.symbol)) return self.native_has_property_symbol(key.as(value.Symbol));
        if (key.is(.object)) {
            const prim = try self.key_to_primitive(key);
            defer gc.drop(self.heap, prim);
            if (prim.is(.string))
                return self.native_has_property_name(fn_ptr, prim.as(value.String).bytes);
            if (prim.is(.symbol)) return self.native_has_property_symbol(prim.as(value.Symbol));
            const s = value.to_string(self.arena, prim) catch return error.OutOfMemory;
            return self.native_has_property_name(fn_ptr, s);
        }
        const s = value.to_string(self.arena, key) catch return error.OutOfMemory;
        return self.native_has_property_name(fn_ptr, s);
    }

    fn native_has_property_name(self: *Vm, fn_ptr: value.NativeFn, name: []const u8) bool {
        // A deleted virtual (tombstone) is only an OWN absence: `in` still
        // walks the prototype chain, like any other missing own key.
        if (gc.Heap.native_prop_from_name(name)) |prop| {
            if (self.heap.native_prop_present(fn_ptr, prop)) return true;
        }
        const atom_id = self.heap.atoms.lookup(name) orelse return false;
        return self.proto_lookup(.native, atom_id) != null;
    }

    fn native_has_property_symbol(self: *Vm, sym: *value.Symbol) bool {
        const key = self.heap.symbol_keys.lookup(sym) orelse return false;
        return self.proto_lookup(.native, key) != null;
    }

    // The interned atom for a property key, or null if the key was never interned (so it is the
    // property of nothing). A string key reads its bytes directly; any other key coerces to a
    // string in the scratch arena first. Allocation-free for a string key.
    fn key_atom_lookup(self: *Vm, key: Value) Error!?u32 {
        // Scratch for the key / string / coercion text: garbage once this returns.
        const scratch_mark = self.host.scratch_mark();
        defer self.host.scratch_trim(scratch_mark, self.err_message);
        if (key.is(.string)) return self.heap.atoms.lookup(key.as(value.String).bytes);
        if (key.is(.symbol)) return self.heap.symbol_keys.lookup(key.as(value.Symbol));
        if (key.is(.object)) {
            const prim = try self.key_to_primitive(key);
            defer gc.drop(self.heap, prim);
            if (prim.is(.string)) return self.heap.atoms.lookup(prim.as(value.String).bytes);
            if (prim.is(.symbol)) return self.heap.symbol_keys.lookup(prim.as(value.Symbol));
            const ps = value.to_string(self.arena, prim) catch return error.OutOfMemory;
            return self.heap.atoms.lookup(ps);
        }
        const s = value.to_string(self.arena, key) catch return error.OutOfMemory;
        return self.heap.atoms.lookup(s);
    }

    // ToPropertyKey's observable half for an OBJECT key: coerce through the
    // key's own valueOf/toString here at the VM boundary (user code may run;
    // abstract_ops can never make that call). Returns an OWNED primitive.
    fn key_to_primitive(self: *Vm, key: Value) Error!Value {
        assert(!self.host.pending_set);
        if (!key.is(.object)) {
            gc.dup(key);
            return key;
        }
        const prim = try self.to_primitive(key, .string);
        assert(!prim.is(.object)); // to_primitive never yields an object
        return prim;
    }

    // `delete obj.atom`: remove the own property and push the result. A configurable (or absent)
    // key deletes and pushes true; a non-configurable key cannot be removed and pushes false
    // (sloppy mode). A non-object receiver has no own properties, so the delete is a vacuous true.
    fn exec_delete_prop(self: *Vm, chunk: *const bc.Chunk, site: u32) Error!void {
        assert(site < chunk.prop_ic.len);
        const atom_id = chunk.prop_ic[site].atom;
        const obj = self.pop();
        defer gc.drop(self.heap, obj);
        const ok = if (obj.is(.object))
            try value.delete_key(self.heap, obj.as(value.Object), atom_id)
        else if (obj.is(.native))
            try self.delete_native_atom(obj.as_native(), atom_id)
        else if (value.side_props_kind(obj.kind()))
            try value.delete_side_key(self.heap, obj, atom_id)
        else
            true;
        self.push(Value.from_bool(ok));
    }

    // `delete obj[key]`: resolve the key to its atom and remove the own property, pushing the
    // result (false for a non-configurable key, else true). A key that was never interned (so it
    // is no object's property) is a vacuous success.
    fn exec_delete_index(self: *Vm) Error!void {
        const key = self.pop();
        const obj = self.pop();
        defer gc.drop(self.heap, key);
        defer gc.drop(self.heap, obj);
        var ok = true;
        if (obj.is(.object)) {
            if (try self.key_atom_lookup(key)) |atom_id| {
                ok = try value.delete_key(self.heap, obj.as(value.Object), atom_id);
            }
        } else if (obj.is(.native)) {
            ok = try self.delete_native_key(obj.as_native(), key);
        } else if (value.side_props_kind(obj.kind())) {
            if (try self.key_atom_lookup(key)) |atom_id| {
                ok = try value.delete_side_key(self.heap, obj, atom_id);
            }
        }
        self.push(Value.from_bool(ok));
    }

    fn delete_native_atom(self: *Vm, fn_ptr: value.NativeFn, atom_id: u32) Error!bool {
        const prop = gc.Heap.native_prop_from_name(self.heap.atoms.name(atom_id)) orelse
            return true;
        return self.heap.delete_native_prop(fn_ptr, prop) catch return error.OutOfMemory;
    }

    fn delete_native_key(self: *Vm, fn_ptr: value.NativeFn, key: Value) Error!bool {
        // Scratch for the key / string / coercion text: garbage once this returns.
        const scratch_mark = self.host.scratch_mark();
        defer self.host.scratch_trim(scratch_mark, self.err_message);
        if (key.is(.symbol)) return true;
        if (key.is(.string)) {
            const prop = gc.Heap.native_prop_from_name(key.as(value.String).bytes) orelse
                return true;
            return self.heap.delete_native_prop(fn_ptr, prop) catch return error.OutOfMemory;
        }
        if (key.is(.object)) {
            const prim = try self.key_to_primitive(key);
            defer gc.drop(self.heap, prim);
            if (prim.is(.symbol)) return true;
            const s = if (prim.is(.string))
                prim.as(value.String).bytes
            else
                value.to_string(self.arena, prim) catch return error.OutOfMemory;
            const prop = gc.Heap.native_prop_from_name(s) orelse return true;
            return self.heap.delete_native_prop(fn_ptr, prop) catch return error.OutOfMemory;
        }
        const s = value.to_string(self.arena, key) catch return error.OutOfMemory;
        const prop = gc.Heap.native_prop_from_name(s) orelse return true;
        return self.heap.delete_native_prop(fn_ptr, prop) catch return error.OutOfMemory;
    }

    fn drop_slice(self: *Vm, values: []const Value) void {
        for (values) |v| gc.drop(self.heap, v);
    }

    // On success the frame takes ownership of `callee`, `this_val`, and moves each arg
    // into a param slot (extras are dropped). On failure it takes nothing and the caller
    // still owns callee + args + this_val. `this_val` is the owned `this` binding
    // (undefined for a plain call, the receiver for a method, the instance for a `new`).
    fn enter_closure(
        self: *Vm,
        callee: Value,
        args: []const Value,
        this_val: Value,
        is_construct: bool,
    ) Error!void {
        assert(callee.is(.closure));
        const clo = callee.as(Closure);
        const param_count = clo.proto.param_count;
        assert(param_count <= clo.proto.chunk.local_count);
        assert(args.len <= limits.call_args_max);
        const arguments_obj = if (clo.proto.arguments_slot != std.math.maxInt(u32))
            Value.ref(try value.new_arguments_object(self.heap, args))
        else
            Value.undef;
        errdefer gc.drop(self.heap, arguments_obj);
        // prefill = param_count: push_frame skips zeroing the param slots, and the loop
        // below fills every one of [0..param_count) (an arg or undef) before any read.
        try self.push_frame(
            &clo.proto.chunk,
            clo.captures,
            clo,
            clo.program,
            param_count,
            this_val,
            is_construct,
        );
        const base = self.frames[self.fp - 1].locals_base;
        if (clo.proto.arguments_slot != std.math.maxInt(u32)) {
            assert(clo.proto.arguments_slot < clo.proto.chunk.local_count);
            assert(clo.proto.arguments_slot >= param_count);
            self.locals[base + clo.proto.arguments_slot] = arguments_obj;
        }
        var i: u32 = 0;
        while (i < param_count) : (i += 1) {
            self.locals[base + i] = if (i < args.len) args[i] else Value.undef;
        }
        var j: u32 = param_count;
        while (j < args.len) : (j += 1) gc.drop(self.heap, args[j]);
    }

    // Invokes a callable synchronously from inside a native (e.g. a native that
    // takes a script callback). It borrows callee + args, so it dups them for the
    // frame; the returned value is owned by the caller. State unwinds on error.
    pub fn call_value(self: *Vm, callee: Value, args: []const Value) Error!Value {
        if (self.native_depth >= limits.call_depth_max) return error.CallDepthExceeded;
        self.native_depth += 1;
        defer self.native_depth -= 1;
        switch (callee.kind()) {
            .native => {
                const ctx: *anyopaque = @ptrCast(self.host);
                const r = self.scoped_native(callee.as_native(), ctx, Value.undef, args);
                // Leave a staged native throw in the host channel for the enclosing dispatch arm
                // to drain; surface error.Thrown so this re-entry's caller stops at once.
                if (self.host.pending_set) {
                    gc.drop(self.heap, r);
                    return error.Thrown;
                }
                return r;
            },
            .closure => {
                const clo = callee.as(Closure);
                assert(args.len <= limits.call_args_max);
                const base_fp = self.fp;
                const base_sp = self.sp;
                var owned: [limits.call_args_max]Value = undefined;
                for (args, 0..) |a, i| {
                    gc.dup(a);
                    owned[i] = a;
                }
                gc.dup(Value.ref(clo));
                const cv = owned[0..args.len];
                self.enter_closure(Value.ref(clo), cv, Value.undef, false) catch |err| {
                    self.drop_slice(cv);
                    gc.drop(self.heap, Value.ref(clo));
                    return err;
                };
                self.run_until(base_fp) catch |err| {
                    // An uncaught throw from the re-entered closure leaves pending_exception
                    // owned; render it for the host boundary (innermost render wins), then
                    // drop it so this partial unwind leaks nothing. pop_frame's trim
                    // restores hp to the segment baseline as the frames drop.
                    if (err == error.Thrown and self.err_message == null) self.set_thrown_message();
                    self.drop_pending_exception();
                    while (self.sp > base_sp) gc.drop(self.heap, self.pop());
                    while (self.fp > base_fp) self.pop_frame();
                    return err;
                };
                assert(self.fp == base_fp);
                assert(self.sp == base_sp + 1);
                return self.pop();
            },
            // A callable host object (the Symbol global) dispatches to its reserved native.
            .object => {
                const obj = callee.as(value.Object);
                const handler = value.object_call_handler(obj, &self.heap.atoms) orelse
                    return error.NotCallable;
                const ctx: *anyopaque = @ptrCast(self.host);
                // The callable object is its own `this` (borrowed) so a bound function reads its
                // slots; the caller still owns callee on return.
                const r = self.scoped_native(handler, ctx, callee, args);
                if (self.host.pending_set) {
                    gc.drop(self.heap, r);
                    return error.Thrown;
                }
                return r;
            },
            else => return error.NotCallable,
        }
    }

    /// Like call_value, but enters the callee with an EXPLICIT `this` (this_val) bound into the
    /// frame's this slot - the Function.prototype.call/apply/bind and callback re-entry. It borrows
    /// callee + this_val + args and dups what it keeps, exactly as call_value does; the result is
    /// OWNED. A callable object (a bound function) is invoked with the OBJECT as `this` (so it
    /// reads its own slots), this_val ignored; a native receives this_val as its `this`. An
    /// uncaught throw keeps its value: a closure's rides up in pending_exception, a native's is
    /// drained from the host channel into it, so the caller (a dispatch loop, or the host bridging
    /// it back onto the native channel) rethrows the real value.
    pub fn call_with_this(
        self: *Vm,
        callee: Value,
        this_val: Value,
        args: []const Value,
    ) Error!Value {
        if (self.native_depth >= limits.call_depth_max) return error.CallDepthExceeded;
        // A getter, setter, valueOf or native callback the VM runs re-entrantly nests native
        // frames: past the run's stack bound it is the same RangeError as deep script recursion.
        if (self.host.stack_exceeded()) return error.CallDepthExceeded;
        self.native_depth += 1;
        defer self.native_depth -= 1;
        switch (callee.kind()) {
            .native => {
                const ctx: *anyopaque = @ptrCast(self.host);
                const r = self.scoped_native(callee.as_native(), ctx, this_val, args);
                if (self.host.pending_set) {
                    gc.drop(self.heap, r);
                    return self.raise_pending();
                }
                return r;
            },
            .closure => {
                const clo = callee.as(Closure);
                assert(args.len <= limits.call_args_max);
                const base_fp = self.fp;
                const base_sp = self.sp;
                var owned: [limits.call_args_max]Value = undefined;
                for (args, 0..) |a, i| {
                    gc.dup(a);
                    owned[i] = a;
                }
                gc.dup(Value.ref(clo));
                const cv = owned[0..args.len];
                if (clo.proto.is_async or clo.proto.is_generator) return self.call_suspendable(clo, cv);
                gc.dup(this_val); // the frame's this slot owns its own ref
                self.enter_closure(Value.ref(clo), cv, this_val, false) catch |err| {
                    self.drop_slice(cv);
                    gc.drop(self.heap, Value.ref(clo));
                    gc.drop(self.heap, this_val);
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
            .object => {
                const obj = callee.as(value.Object);
                const handler = value.object_call_handler(obj, &self.heap.atoms) orelse
                    return error.NotCallable;
                const ctx: *anyopaque = @ptrCast(self.host);
                const r = self.scoped_native(handler, ctx, callee, args); // the object is its own this (reads slots)
                if (self.host.pending_set) {
                    gc.drop(self.heap, r);
                    return self.raise_pending();
                }
                return r;
            },
            else => return error.NotCallable,
        }
    }

    // A generator or async callee re-entered from a native (a callback, call/apply): started
    // exactly as a script call starts it, its iterator or promise the result. As with a method
    // call, `this` doesn't ride into the suspendable frame. CONSUMES the clo ref and `args`.
    fn call_suspendable(self: *Vm, clo: *Closure, args: []const Value) Error!Value {
        assert(clo.proto.is_async or clo.proto.is_generator);
        assert(args.len <= limits.call_args_max);
        if (clo.proto.is_async) {
            const base_sp = self.sp;
            try self.call_async(clo, args);
            assert(self.sp == base_sp + 1);
            return self.pop();
        }
        const coro = self.create_coroutine(clo, args) catch |err| {
            gc.drop(self.heap, Value.ref(clo));
            return err;
        };
        return Value.ref(coro);
    }

    // ECMAScript OrdinaryToPrimitive: coerce `v` to a primitive, invoking the object's user
    // valueOf/toString. A non-object is returned unchanged (dup'd, so the result is OWNED on every
    // path). For an object, `hint` orders the probe (number: valueOf then toString; string the
    // reverse); the first CALLABLE method whose result is a primitive wins. Neither yielding a
    // primitive raises a TypeError. A method that throws propagates with the thrown value intact
    // (the re-entry preserves it). The returned primitive is OWNED by the caller.
    pub noinline fn to_primitive(self: *Vm, v: Value, hint: value.ToPrimitiveHint) Error!Value {
        // Only a true primitive is already done; every object-like kind (object, array, a
        // function, ...) coerces through valueOf/toString, looked up kind-aware via get_property
        // (so an array reaches Array.prototype.toString, a function Function.prototype.toString).
        if (value.is_primitive(v)) {
            gc.dup(v);
            return v;
        }
        // An object's own or inherited @@toPrimitive decides first (GetMethod: undefined or null
        // means none; anything else must be callable), called with the hint's name; it must
        // return a primitive. Nothing can sit under the key before its symbol is minted.
        if (value.well_known_key_lookup(self.heap, .to_primitive)) |key| {
            const exotic = try self.get_property(v, key);
            defer gc.drop(self.heap, exotic);
            if (!exotic.is(.undef) and !exotic.is(.nul)) return self.call_to_primitive(exotic, v, hint);
        }
        return self.ordinary_to_primitive(v, hint);
    }

    // OrdinaryToPrimitive on an object: the first callable valueOf/toString (in `hint`'s order)
    // whose result is a primitive wins, else the TypeError. Date's @@toPrimitive ends here too.
    pub noinline fn ordinary_to_primitive(self: *Vm, v: Value, hint: value.ToPrimitiveHint) Error!Value {
        assert(!value.is_primitive(v));
        for (value.to_primitive_methods(hint)) |name| {
            const key = try self.heap.atoms.intern(self.heap.gpa, name);
            const method = try self.get_property(v, key);
            defer gc.drop(self.heap, method);
            if (!value.is_callable(method, &self.heap.atoms)) continue;
            const r = try self.call_with_this(method, v, &.{});
            if (value.is_primitive(r)) return r; // owned
            gc.drop(self.heap, r); // an object result: try the next method
        }
        self.err_message = "Cannot convert object to primitive value";
        return error.TypeError;
    }

    // ToNumber on a primitive the numeric operators already have: a Symbol is the TypeError.
    fn to_num(self: *Vm, v: Value) Error!f64 {
        if (v.is(.symbol)) return self.symbol_error("number");
        return value.to_number(v);
    }

    // A Symbol met by a numeric or string conversion (ToNumber, ToString): the TypeError.
    noinline fn symbol_error(self: *Vm, comptime to: []const u8) Error {
        self.err_message = "Cannot convert a Symbol value to a " ++ to;
        return error.TypeError;
    }

    // The boolean result of a relational op over two primitives. value.compare orders two
    // strings lexicographically, else coerces both via ToNumber; a NaN operand yields null, read
    // as false, and a Symbol is the TypeError.
    fn order_result(self: *Vm, a: Value, b: Value, op: bc.Op) Error!Value {
        const result = if (try self.order_prim(a, b)) |order| switch (op) {
            .lt => order == .lt,
            .gt => order == .gt,
            .le => order != .gt,
            .ge => order != .lt,
            else => unreachable,
        } else false;
        return Value.from_bool(result);
    }

    // A relational op over two primitives: unordered (a NaN) is false, but a Symbol operand
    // cannot convert (ToNumeric), so it is the TypeError, checked only on that cold path.
    inline fn order_prim(self: *Vm, a: Value, b: Value) Error!?std.math.Order {
        if (value.compare(a, b)) |order| return order;
        if (a.is(.symbol) or b.is(.symbol)) return self.symbol_error("number");
        return null;
    }

    // Call an object's @@toPrimitive method with the hint's name; a non-callable method or an
    // object result is the TypeError. The returned primitive is OWNED.
    noinline fn call_to_primitive(self: *Vm, method: Value, v: Value, hint: value.ToPrimitiveHint) Error!Value {
        if (!value.is_callable(method, &self.heap.atoms)) {
            self.err_message = "Symbol.toPrimitive is not a function";
            return error.TypeError;
        }
        const h = Value.ref(try value.new_string(self.heap, hint.name()));
        defer gc.drop(self.heap, h);
        const r = try self.call_with_this(method, v, &.{h});
        if (value.is_primitive(r)) return r;
        gc.drop(self.heap, r);
        self.err_message = "Cannot convert object to primitive value";
        return error.TypeError;
    }

    pub const ResumeOutcome = struct { value: Value, done: bool };

    // Builds a suspendable coroutine from a generator closure instead of running
    // it. The params move into the saved-locals window; on success the coroutine
    // owns `clo`, on failure `clo` is left for the caller. args are consumed.
    fn create_coroutine(self: *Vm, clo: *Closure, args: []const Value) Error!*value.Coroutine {
        assert(clo.proto.is_generator or clo.proto.is_async);
        assert(clo.proto.param_count <= clo.proto.chunk.local_count);
        assert(args.len <= limits.call_args_max);
        const local_count = clo.proto.chunk.local_count;
        // A frame with its own arguments object (an arrow's rest parameter reads it) gets it in
        // its slot from the start.
        const arguments_obj = if (clo.proto.arguments_slot != std.math.maxInt(u32))
            Value.ref(value.new_arguments_object(self.heap, args) catch |err| {
                self.drop_slice(args);
                return err;
            })
        else
            Value.undef;
        const saved_locals = self.heap.gpa.alloc(Value, local_count) catch {
            gc.drop(self.heap, arguments_obj);
            self.drop_slice(args);
            return error.OutOfMemory;
        };
        var i: u32 = 0;
        while (i < local_count) : (i += 1) {
            const is_param = i < clo.proto.param_count and i < args.len;
            saved_locals[i] = if (is_param) args[i] else Value.undef;
        }
        if (clo.proto.arguments_slot != std.math.maxInt(u32)) {
            assert(clo.proto.arguments_slot < local_count);
            saved_locals[clo.proto.arguments_slot] = arguments_obj;
        }
        var j: u32 = clo.proto.param_count;
        while (j < args.len) : (j += 1) gc.drop(self.heap, args[j]);
        return value.new_coroutine(self.heap, clo, saved_locals) catch |err| {
            for (saved_locals) |v| gc.drop(self.heap, v);
            self.heap.gpa.free(saved_locals);
            return err;
        };
    }

    // Restores a suspended coroutine's frame onto the shared stacks: its locals
    // and value-stack segment move back, the buffers are emptied, and a frame is
    // pushed at the saved ip. The frame borrows the closure (the coroutine owns
    // it), so suspend/return must not drop it.
    fn restore_frame(self: *Vm, coro: *value.Coroutine) Error!void {
        assert(coro.status == .suspended or coro.status == .suspended_start);
        const chunk = &coro.closure.proto.chunk;
        assert(coro.saved_locals.len == chunk.local_count);
        // Fuel is checked on every frame entry as well as at jumps: recursion has no loop
        // back-edge, and a script that catches the depth RangeError and recurses again must
        // still meet the budget.
        if (self.fuel == 0) return error.FuelExhausted;
        if (self.fp >= limits.call_depth_max) return error.CallDepthExceeded;
        if (self.locals_top + chunk.local_count > limits.locals_total_max) {
            return error.LocalsOverflow;
        }
        const seg_len: u32 = @intCast(coro.saved_stack.len);
        // resume_coroutine pushes the sent value above the segment when resuming
        // at a yield, so reserve that slot too or the push runs off the stack.
        const send_slot: u32 = if (coro.status == .suspended) 1 else 0;
        if (self.sp + seg_len + send_slot > limits.value_stack_max) return error.StackOverflow;
        const base = self.locals_top;
        @memcpy(self.locals[base..][0..chunk.local_count], coro.saved_locals);
        @memset(coro.saved_locals, Value.undef);
        self.locals_top += chunk.local_count;
        const value_base = self.sp;
        @memcpy(self.stack[self.sp..][0..seg_len], coro.saved_stack);
        self.sp += seg_len;
        self.heap.gpa.free(coro.saved_stack);
        coro.saved_stack = &.{};
        self.frames[self.fp] = .{
            .closure = null,
            .chunk = chunk,
            .captures = coro.closure.captures,
            .ip = coro.ip,
            .locals_base = base,
            .value_base = value_base,
            .program = coro.closure.program,
            .coro = coro,
        };
        // An async arrow resumes with the this it kept (each resume takes its own refs, which
        // the suspend gives back - see release_this).
        const entered = &self.frames[self.fp];
        value.enter_arrow(self.heap, coro.closure, &entered.this_val, &entered.this_locked, &entered.this_cell);
        self.fp += 1;
    }

    // Resumes a coroutine until it yields or completes. `send` becomes the value
    // of the yield expression that suspended it (dropped on the first resume,
    // which has no such expression). Returns the yielded/returned value + whether
    // the generator is done.
    pub fn resume_coroutine(self: *Vm, coro: *value.Coroutine, send: Value) Error!ResumeOutcome {
        if (coro.status == .completed) {
            gc.drop(self.heap, send);
            return .{ .value = Value.undef, .done = true };
        }
        // A generator that resumes itself (directly or transitively) is a hard
        // error now that scripts can reach .next(), not just a debug assert.
        if (coro.status == .running) {
            gc.drop(self.heap, send);
            return error.CoroutineRunning;
        }
        assert(coro.status == .suspended or coro.status == .suspended_start);
        const at_yield = coro.status == .suspended;
        const base_fp = self.fp;
        const base_sp = self.sp;
        self.host.vm = self;
        self.host.stack_fuel = &self.fuel;
        self.restore_frame(coro) catch |err| {
            gc.drop(self.heap, send);
            return err;
        };
        coro.status = .running;
        if (at_yield) self.push(send) else gc.drop(self.heap, send);
        self.run_until(base_fp) catch |err| {
            // error.Thrown keeps pending_exception INTACT: the value crosses the
            // coroutine boundary to whoever resumed (a generator .next() stages it;
            // an async drive rejects its promise with it).
            while (self.sp > base_sp) gc.drop(self.heap, self.pop());
            while (self.fp > base_fp) self.pop_frame();
            coro.status = .completed;
            // A catchable fault in the body (a TypeError, a ReferenceError, the stack bound) is
            // the Error the body threw: it crosses the boundary like a user throw, so an async
            // function rejects its promise instead of ending the run.
            if (err != error.Thrown) if (self.catch_value(err)) |thrown| {
                self.pending_exception = thrown;
                self.err_message = null;
                return error.Thrown;
            };
            return err;
        };
        assert(self.fp == base_fp);
        assert(self.sp == base_sp + 1);
        // exec_yield set .suspended; a return_ left it .running (now complete).
        const done = coro.status != .suspended;
        if (done) coro.status = .completed;
        return .{ .value = self.pop(), .done = done };
    }

    // Suspends a generator frame back into its coroutine: the yielded value (top
    // of stack) goes to the resumer, while the rest of the value-stack segment
    // and the locals window MOVE into the coroutine (no dup/drop, so refcounts
    // survive suspension). The frame is popped without dropping anything.
    fn exec_yield(self: *Vm, frame: *Frame) Error!void {
        const coro = frame.coro.?;
        assert(coro.status == .running);
        assert(self.sp > frame.value_base);
        const yielded = self.stack[self.sp - 1];
        const seg_len = (self.sp - 1) - frame.value_base;
        // Allocate first: on OOM nothing has moved, so the frame unwinds cleanly.
        const saved = self.heap.gpa.alloc(Value, seg_len) catch return error.OutOfMemory;
        @memcpy(saved, self.stack[frame.value_base .. self.sp - 1]);
        self.sp = frame.value_base;
        coro.saved_stack = saved;
        @memcpy(coro.saved_locals, self.locals[frame.locals_base..][0..coro.saved_locals.len]);
        coro.ip = frame.ip;
        coro.status = .suspended;
        value.release_this(self.heap, &frame.this_val, &frame.this_cell);
        self.locals_top = frame.locals_base;
        self.fp -= 1;
        self.push(yielded);
    }

    // await: register a resume of this async frame for when the awaited value
    // settles, then suspend (reusing the yield machinery). The placeholder is
    // replaced by the settled value when the coroutine resumes.
    fn exec_await(self: *Vm, frame: *Frame) Error!void {
        const coro = frame.coro.?;
        assert(coro.result_promise != null); // await only runs in an async frame
        const awaited = self.pop();
        defer gc.drop(self.heap, awaited);
        try self.host.await_value(awaited, coro);
        self.push(Value.undef);
        try self.exec_yield(frame);
    }

    // An async call builds a coroutine that owns a fresh result promise, drives it
    // to the first await (or completion - then the promise resolves), and pushes
    // the promise. Consumes `clo` and `args` like create_coroutine.
    fn call_async(self: *Vm, clo: *Closure, args: []const Value) Error!void {
        assert(clo.proto.is_async);
        const coro = self.create_coroutine(clo, args) catch |err| {
            gc.drop(self.heap, Value.ref(clo));
            return err;
        };
        errdefer gc.drop(self.heap, Value.ref(coro));
        const promise = try value.new_promise(self.heap);
        coro.result_promise = promise;
        gc.dup(Value.ref(promise));
        errdefer gc.drop(self.heap, Value.ref(promise));
        try self.drive_async(coro);
        self.push(Value.ref(promise));
        // The coroutine is now owned by its await reaction (if suspended) or has
        // already completed; drop the creation reference.
        gc.drop(self.heap, Value.ref(coro));
    }

    // Resumes a freshly-created async coroutine once: it runs to its first await
    // (suspends, an await reaction now holds it) or completes (resolve its result
    // promise). The settled value is consumed.
    fn drive_async(self: *Vm, coro: *value.Coroutine) Error!void {
        const outcome = self.resume_coroutine(coro, Value.undef) catch |err| {
            if (err != error.Thrown) return err;
            // An async GENERATOR binds its parameters before anything starts, so a
            // prologue throw surfaces synchronously; an async FUNCTION captures the
            // throw into its result promise (the call itself succeeds).
            if (coro.closure.proto.is_generator) return err;
            const reason = self.pending_exception;
            self.pending_exception = Value.undef;
            defer gc.drop(self.heap, reason);
            try job.reject(self.heap, self.host.jobs, coro.result_promise.?, reason);
            return;
        };
        defer gc.drop(self.heap, outcome.value);
        if (outcome.done) {
            try self.host.resolve_promise(coro.result_promise.?, outcome.value);
        }
    }

    // `+` is the hot arithmetic op; the number case must inline into the dispatch with no
    // call. The string-concat case is rare and big, so it lives out-of-line in
    // exec_add_concat (the same fast-inline / slow-out-of-line split as gc.drop).
    inline fn exec_add(self: *Vm) Error!void {
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
        if (a.is(.number) and b.is(.number)) {
            self.push(Value.num(a.as_number() + b.as_number()));
            return;
        }
        return self.exec_add_slow(a, b);
    }

    // The cold `+` path: ToPrimitive(default) any object operand (re-entering a user
    // valueOf/toString), then the ECMAScript Addition - if EITHER coerced operand is a string
    // concatenate, else add numerically. `a`/`b` are borrowed (exec_add owns and drops them);
    // each ToPrimitive result is owned and dropped here.
    noinline fn exec_add_slow(self: *Vm, a: Value, b: Value) Error!void {
        const pa = try self.to_primitive(a, .default);
        defer gc.drop(self.heap, pa);
        const pb = try self.to_primitive(b, .default);
        defer gc.drop(self.heap, pb);
        if (pa.is(.string) or pb.is(.string)) {
            if (pa.is(.symbol) or pb.is(.symbol)) return self.symbol_error("string");
            return self.exec_add_concat(pa, pb);
        }
        self.push(Value.num(try self.to_num(pa) + try self.to_num(pb)));
    }

    fn exec_add_concat(self: *Vm, a: Value, b: Value) Error!void {
        // Scratch for the key / string / coercion text: garbage once this returns.
        const scratch_mark = self.host.scratch_mark();
        defer self.host.scratch_trim(scratch_mark, self.err_message);
        const as = value.to_string(self.arena, a) catch return error.OutOfMemory;
        const bs = value.to_string(self.arena, b) catch return error.OutOfMemory;
        // A string operand's bytes are borrowed; the joined text is built once, on the heap.
        const s = (if (a.is(.string))
            value.new_string_append(self.heap, a.as(value.String), bs)
        else
            value.new_string_concat(self.heap, as, bs)) catch {
            const msg = self.host.take_limit_message() orelse return error.OutOfMemory;
            self.host.throw_error(.range_error, msg);
            return self.raise_pending();
        };
        self.push(Value.ref(s));
    }

    // The numeric binary operators (sub/mul/div/mod). Unlike add they never concatenate: both
    // operands coerce to a number, so the result is always a number (an immediate - no
    // allocation). The primitive fast path reads ToNumber directly; an object operand first goes
    // through ToPrimitive(number) (a re-entrant valueOf/toString call), so this can throw.
    inline fn exec_arith(self: *Vm, op: bc.Op) Error!void {
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
        const nums = if (!value.is_primitive(a) or !value.is_primitive(b))
            try self.coerce_nums(a, b)
        else
            Nums2{ .a = try self.to_num(a), .b = try self.to_num(b) };
        const result = switch (op) {
            .sub => nums.a - nums.b,
            .mul => nums.a * nums.b,
            .div => nums.a / nums.b, // IEEE: x/0 is +/-Infinity, 0/0 is NaN (no trap on f64)
            // JS `%` is the truncated remainder (sign of the dividend); the zero
            // divisor is guarded to NaN so no build traps on the remainder.
            .mod => if (nums.b == 0) std.math.nan(f64) else @rem(nums.a, nums.b),
            else => unreachable,
        };
        self.push(Value.num(result));
    }

    // A pair of ToNumber'd operands after ToPrimitive(number): the shared coercion the numeric
    // operators (arith/exp/neg) drive when an operand is an object. Each ToPrimitive result is
    // owned and dropped before the numbers are returned.
    const Nums2 = struct { a: f64, b: f64 };
    noinline fn coerce_nums(self: *Vm, a: Value, b: Value) Error!Nums2 {
        const pa = try self.to_primitive(a, .number);
        defer gc.drop(self.heap, pa);
        const pb = try self.to_primitive(b, .number);
        defer gc.drop(self.heap, pb);
        return .{ .a = try self.to_num(pa), .b = try self.to_num(pb) };
    }

    inline fn exec_bitwise(self: *Vm, op: bc.Op) Error!void {
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
        const nums = if (!value.is_primitive(a) or !value.is_primitive(b))
            try self.coerce_nums(a, b)
        else
            Nums2{ .a = try self.to_num(a), .b = try self.to_num(b) };
        const av = Value.num(nums.a);
        const bv = Value.num(nums.b);
        const result = switch (op) {
            .bit_or => @as(f64, @floatFromInt(value.bit_or(av, bv))),
            .bit_xor => @as(f64, @floatFromInt(value.bit_xor(av, bv))),
            .bit_and => @as(f64, @floatFromInt(value.bit_and(av, bv))),
            .shl => @as(f64, @floatFromInt(value.shift_left(av, bv))),
            .shr => @as(f64, @floatFromInt(value.shift_right(av, bv))),
            .ushr => @as(f64, @floatFromInt(value.shift_right_unsigned(av, bv))),
            else => unreachable,
        };
        self.push(Value.num(result));
    }

    fn exec_bit_not(self: *Vm) Error!void {
        const a = self.pop();
        defer gc.drop(self.heap, a);
        const n = if (!value.is_primitive(a)) blk: {
            const pa = try self.to_primitive(a, .number);
            defer gc.drop(self.heap, pa);
            break :blk value.to_int32(Value.num(try self.to_num(pa)));
        } else value.to_int32(Value.num(try self.to_num(a)));
        self.push(Value.num(@floatFromInt(~n)));
    }

    fn exec_neg(self: *Vm) Error!void {
        const a = self.pop();
        defer gc.drop(self.heap, a);
        if (!value.is_primitive(a)) {
            const pa = try self.to_primitive(a, .number);
            defer gc.drop(self.heap, pa);
            self.push(Value.num(-try self.to_num(pa)));
            return;
        }
        self.push(Value.num(-try self.to_num(a)));
    }

    // `a ** b`: IEEE exponentiation. Both operands coerce to a number (ToPrimitive(number) an
    // object operand first); the result is a number immediate. std.math.pow follows IEEE 754
    // (2 ** 10 = 1024, 2 ** 0.5 = sqrt 2, and the NaN/Infinity edge cases).
    fn exec_exp(self: *Vm) Error!void {
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
        const nums = if (!value.is_primitive(a) or !value.is_primitive(b))
            try self.coerce_nums(a, b)
        else
            Nums2{ .a = try self.to_num(a), .b = try self.to_num(b) };
        self.push(Value.num(std.math.pow(f64, nums.a, nums.b)));
    }

    fn exec_equal(self: *Vm, negate: bool) void {
        const b = self.pop();
        const a = self.pop();
        const equal = value.strict_equal(a, b);
        self.push(Value.from_bool(if (negate) !equal else equal));
        gc.drop(self.heap, a);
        gc.drop(self.heap, b);
    }

    // `==` / `!=`: abstract equality. An object-vs-primitive pair ToPrimitive(number)s the object
    // (a re-entrant valueOf/toString call) then compares the primitives; object-vs-object stays
    // reference identity and primitive-vs-primitive uses the shared helper (whose object-vs-
    // primitive arm now only serves the non-`.object` reference kinds - arrays, functions).
    fn exec_abstract_equal(self: *Vm, negate: bool) Error!void {
        // Scratch for the key / string / coercion text: garbage once this returns.
        const scratch_mark = self.host.scratch_mark();
        defer self.host.scratch_trim(scratch_mark, self.err_message);
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
        const equal = try self.abstract_equal_coerced(a, b);
        self.push(Value.from_bool(if (negate) !equal else equal));
    }

    noinline fn abstract_equal_coerced(self: *Vm, a: Value, b: Value) Error!bool {
        if (a.is(.object) and value.is_coercible_primitive(b)) {
            const pa = try self.to_primitive(a, .default);
            defer gc.drop(self.heap, pa);
            return value.abstract_equal(self.arena, pa, b);
        }
        if (b.is(.object) and value.is_coercible_primitive(a)) {
            const pb = try self.to_primitive(b, .default);
            defer gc.drop(self.heap, pb);
            return value.abstract_equal(self.arena, a, pb);
        }
        return value.abstract_equal(self.arena, a, b);
    }

    // `<` `>` `<=` `>=`. An object operand is ToPrimitive(number)'d (a re-entrant call) before
    // the shared string-or-number ordering; the primitive fast path is unchanged.
    inline fn exec_compare(self: *Vm, op: bc.Op) Error!void {
        const b = self.pop();
        const a = self.pop();
        defer gc.drop(self.heap, a);
        defer gc.drop(self.heap, b);
        if (!value.is_primitive(a) or !value.is_primitive(b)) {
            return self.exec_compare_slow(a, b, op);
        }
        self.push(try self.order_result(a, b, op));
    }

    noinline fn exec_compare_slow(self: *Vm, a: Value, b: Value, op: bc.Op) Error!void {
        const pa = try self.to_primitive(a, .number);
        defer gc.drop(self.heap, pa);
        const pb = try self.to_primitive(b, .number);
        defer gc.drop(self.heap, pb);
        self.push(try self.order_result(pa, pb, op));
    }
};

// A standalone Vm over a fresh heap, for exercising the coroutine machinery with
// hand-built generator chunks (generators are not reachable from script).
const TestVm = struct {
    heap: gc.Heap,
    globals: Globals = .{},
    console: std.ArrayList([]const u8) = .empty,
    jobs: job.Queue = .{},
    buf: [16384]u8 = undefined,
    fba: std.heap.FixedBufferAllocator = undefined,
    host: Host = undefined,
    vm: Vm = undefined,

    fn init(self: *TestVm, ta: std.mem.Allocator) void {
        self.heap = gc.Heap.init(ta);
        self.globals = .{};
        self.console = .empty;
        self.jobs = .{};
        self.fba = std.heap.FixedBufferAllocator.init(&self.buf);
        self.host = .{
            .globals = &self.globals,
            .console = &self.console,
            .heap = &self.heap,
            .jobs = &self.jobs,
            .persist = ta,
            .arena = self.fba.allocator(),
        };
        self.vm = .{
            .entry_chunk = &empty_chunk,
            .host = &self.host,
            .heap = &self.heap,
            .arena = self.fba.allocator(),
            .stack = undefined,
            .locals = undefined,
            .frames = undefined,
        };
        self.host.vm = &self.vm;
    }

    fn deinit(self: *TestVm, ta: std.mem.Allocator) void {
        self.jobs.deinit(ta, &self.heap);
        self.globals.deinit(ta, &self.heap);
        for (self.console.items) |line| ta.free(line);
        self.console.deinit(ta);
        self.heap.deinit();
    }
};

fn gen_proto(
    code: []const bc.Inst,
    consts: []const bc.Constant,
    local_count: u32,
    param_count: u32,
) bc.FnProto {
    return .{
        .chunk = .{
            .code = code,
            .constants = consts,
            .protos = &.{},
            .local_count = local_count,
            .global_ic = &.{}, // the hand-built test chunks access no globals
            .prop_ic = &.{}, // and no properties
            .string_ic = &.{}, // and intern no string literals
        },
        .param_count = param_count,
        .capture_count = 0,
        .is_generator = true,
    };
}

test "exceptions: a thrown GC value moves off the stack into the catch (leak-free)" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // try { throw {} } catch (e) { e } - make_object pushes a GC value; throw_ MOVES it off the
    // stack (no dup) and the unwind re-pushes it for the catch, which store_locals it into slot
    // 0 and reads it back as the completion. The value crosses the unwind exactly once: a double
    // move would double-free (a ReleaseSafe trap), a lost move would leak.
    const code = [_]bc.Inst{
        .{ .op = .push_handler, .operand = 3 }, // open a try region, catch_pc = 3
        .{ .op = .make_object, .operand = 0 }, // push {} (a GC value)
        .{ .op = .throw_ }, // throw it
        .{ .op = .store_local, .operand = 0 }, // catch_pc: bind e (slot 0)
        .{ .op = .load_local, .operand = 0 }, // push e as the completion
        .{ .op = .halt },
    };
    const chunk = bc.Chunk{
        .code = &code,
        .constants = &.{},
        .protos = &.{},
        .local_count = 1, // the catch binding slot
        .global_ic = &.{},
        .prop_ic = &.{},
        .string_ic = &.{},
    };
    h.vm.entry_chunk = &chunk;
    try h.vm.run();
    try std.testing.expect(h.vm.completion.is(.object)); // the thrown object reached the catch
    try std.testing.expectEqual(@as(u32, 0), h.vm.hp); // the handler was consumed by the throw
    gc.drop(&h.heap, h.vm.completion); // drop the completion; the heap returns to baseline
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: a generator yields its values then completes" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // function* g() { yield 1; yield 2; return 3; }
    const consts = [_]bc.Constant{ .{ .number = 1 }, .{ .number = 2 }, .{ .number = 3 } };
    const code = [_]bc.Inst{
        .{ .op = .push_const, .operand = 0 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_const, .operand = 1 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_const, .operand = 2 }, .{ .op = .return_ },
    };
    const proto = gen_proto(&code, &consts, 0, 0);
    const captures = try ta.alloc(Value, 0);
    const clo = try value.new_closure(&h.heap, &proto, captures, null);
    const coro = try h.vm.create_coroutine(clo, &.{});

    var r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(!r.done and r.value.as_number() == 1);
    r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(!r.done and r.value.as_number() == 2);
    r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(r.done and r.value.as_number() == 3);
    r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(r.done and r.value.is(.undef));

    gc.drop(&h.heap, Value.ref(coro));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: a GC value in a local survives across yields" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // function* g(a) { yield a; yield a; }
    const code = [_]bc.Inst{
        .{ .op = .load_local, .operand = 0 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .load_local, .operand = 0 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_undef },               .{ .op = .return_ },
    };
    const proto = gen_proto(&code, &.{}, 1, 1);
    const clo = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const arr = try value.new_array(&h.heap, try ta.alloc(Value, 0));
    var args = [_]Value{Value.ref(arr)};
    const coro = try h.vm.create_coroutine(clo, &args);

    var r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(!r.done and r.value.is(.array) and r.value.as(value.Array) == arr);
    gc.drop(&h.heap, r.value);
    r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(!r.done and r.value.as(value.Array) == arr);
    gc.drop(&h.heap, r.value);
    r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(r.done);

    gc.drop(&h.heap, Value.ref(coro));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: dropping a suspended coroutine frees its saved state" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // function* g(a) { yield a; }
    const code = [_]bc.Inst{
        .{ .op = .load_local, .operand = 0 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_undef },               .{ .op = .return_ },
    };
    const proto = gen_proto(&code, &.{}, 1, 1);
    const clo = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const arr = try value.new_array(&h.heap, try ta.alloc(Value, 0));
    var args = [_]Value{Value.ref(arr)};
    const coro = try h.vm.create_coroutine(clo, &args);

    const r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(!r.done and r.value.as(value.Array) == arr);
    gc.drop(&h.heap, r.value);
    // The coroutine is suspended, still holding arr in its saved locals; dropping
    // it must free the saved state and the param.
    gc.drop(&h.heap, Value.ref(coro));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: the cycle collector frees a coroutine <-> object cycle" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // function* g(o) { yield o; }
    const code = [_]bc.Inst{
        .{ .op = .load_local, .operand = 0 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_undef },               .{ .op = .return_ },
    };
    const proto = gen_proto(&code, &.{}, 1, 1);
    const clo = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const obj = try value.new_object(&h.heap);
    var args = [_]Value{Value.ref(obj)};
    const coro = try h.vm.create_coroutine(clo, &args);
    // obj <-> coro: the coroutine holds obj in its saved locals; obj points back.
    try obj.set(&h.heap, 0, Value.ref(coro));
    gc.dup(Value.ref(coro));
    gc.drop(&h.heap, Value.ref(coro));
    // coro <-> obj is an unreachable cycle; the closure hangs off coro inside it.
    try std.testing.expectEqual(@as(u32, 3), h.heap.user_live_count());
    gc.collect(&h.heap);
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: resume drops the sent value when restore overflows" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // function* g() { yield 0; yield 1; }
    const consts = [_]bc.Constant{ .{ .number = 0 }, .{ .number = 1 } };
    const code = [_]bc.Inst{
        .{ .op = .push_const, .operand = 0 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_const, .operand = 1 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_undef },               .{ .op = .return_ },
    };
    const proto = gen_proto(&code, &consts, 0, 0);
    const clo = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const coro = try h.vm.create_coroutine(clo, &.{});
    const r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(!r.done);

    const send_arr = try value.new_array(&h.heap, try ta.alloc(Value, 0));
    h.vm.fp = limits.call_depth_max; // force CallDepthExceeded on the next restore
    const send = Value.ref(send_arr);
    try std.testing.expectError(error.CallDepthExceeded, h.vm.resume_coroutine(coro, send));
    h.vm.fp = 0;
    // The sent array must have been dropped, not leaked; only coro + closure remain.
    try std.testing.expectEqual(@as(u32, 2), h.heap.user_live_count());
    gc.drop(&h.heap, Value.ref(coro));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: resume reserves the sent-value stack slot" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // function* g() { ...; yield 2; } leaving one value below the yield on the stack.
    const consts = [_]bc.Constant{ .{ .number = 1 }, .{ .number = 2 } };
    const code = [_]bc.Inst{
        .{ .op = .push_const, .operand = 0 }, .{ .op = .push_const, .operand = 1 },
        .{ .op = .yield },                    .{ .op = .pop },
        .{ .op = .pop },                      .{ .op = .push_undef },
        .{ .op = .return_ },
    };
    const proto = gen_proto(&code, &consts, 0, 0);
    const clo = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const coro = try h.vm.create_coroutine(clo, &.{});
    const r = try h.vm.resume_coroutine(coro, Value.undef);
    try std.testing.expect(!r.done and r.value.as_number() == 2); // saved_stack is now [1]

    // seg_len == 1; a resume at this yield also pushes the sent value. With sp one
    // below the cap, seg + send would run off the stack, so it must fail fast.
    h.vm.sp = limits.value_stack_max - 1;
    try std.testing.expectError(error.StackOverflow, h.vm.resume_coroutine(coro, Value.undef));
    h.vm.sp = 0;
    gc.drop(&h.heap, Value.ref(coro));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: create_coroutine pads missing params and drops extras" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);

    // function* g(a) { yield a; } - one param, one local.
    const code = [_]bc.Inst{
        .{ .op = .load_local, .operand = 0 }, .{ .op = .yield },   .{ .op = .pop },
        .{ .op = .push_undef },               .{ .op = .return_ },
    };
    const proto = gen_proto(&code, &.{}, 1, 1);

    // Extra args (2 > param_count 1): the second is dropped, not leaked.
    const clo1 = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const a0 = try value.new_array(&h.heap, try ta.alloc(Value, 0));
    const a1 = try value.new_array(&h.heap, try ta.alloc(Value, 0));
    var two = [_]Value{ Value.ref(a0), Value.ref(a1) };
    const coro1 = try h.vm.create_coroutine(clo1, &two);
    // clo1 + coro1 + a0 (a1 freed)
    try std.testing.expectEqual(@as(u32, 3), h.heap.user_live_count());
    gc.drop(&h.heap, Value.ref(coro1));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());

    // Missing args (0 < param_count 1): the param slot is padded with undef.
    const clo2 = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const coro2 = try h.vm.create_coroutine(clo2, &.{});
    const r = try h.vm.resume_coroutine(coro2, Value.undef);
    try std.testing.expect(!r.done and r.value.is(.undef));
    gc.drop(&h.heap, Value.ref(coro2));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "coroutine: resuming a running coroutine is a hard error" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);
    const code = [_]bc.Inst{ .{ .op = .push_undef }, .{ .op = .return_ } };
    const proto = gen_proto(&code, &.{}, 0, 0);
    const clo = try value.new_closure(&h.heap, &proto, try ta.alloc(Value, 0), null);
    const coro = try h.vm.create_coroutine(clo, &.{});
    coro.status = .running; // the state a generator resuming itself would reach
    try std.testing.expectError(error.CoroutineRunning, h.vm.resume_coroutine(coro, Value.undef));
    gc.drop(&h.heap, Value.ref(coro));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "module seeds read through load_cell in the entry frame" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);
    const cell = try value.new_cell(&h.heap, Value.num(42));
    const code = [_]bc.Inst{ .{ .op = .load_cell }, .{ .op = .halt } };
    const chunk = bc.Chunk{
        .code = &code,
        .constants = &.{},
        .protos = &.{},
        .local_count = 1,
        .import_count = 1,
        .global_ic = &.{},
        .prop_ic = &.{},
        .string_ic = &.{},
    };
    h.vm.entry_chunk = &chunk;
    h.vm.module_seeds = &.{.{ .slot = 0, .cell = cell }};
    try h.vm.run();
    try std.testing.expectEqual(@as(f64, 42), h.vm.completion.as_number());
    gc.drop(&h.heap, Value.ref(cell));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}

test "module seeds write through store_cell so the exporter view is live" {
    const ta = std.testing.allocator;
    var h: TestVm = undefined;
    h.init(ta);
    defer h.deinit(ta);
    const cell = try value.new_cell(&h.heap, Value.undef);
    const consts = [_]bc.Constant{.{ .number = 7 }};
    const code = [_]bc.Inst{
        .{ .op = .push_const, .operand = 0 },
        .{ .op = .store_cell },
        .{ .op = .push_undef },
        .{ .op = .halt },
    };
    const chunk = bc.Chunk{
        .code = &code,
        .constants = &consts,
        .protos = &.{},
        .local_count = 1,
        .import_count = 1,
        .global_ic = &.{},
        .prop_ic = &.{},
        .string_ic = &.{},
    };
    h.vm.entry_chunk = &chunk;
    h.vm.module_seeds = &.{.{ .slot = 0, .cell = cell }};
    try h.vm.run();
    try std.testing.expectEqual(@as(f64, 7), cell.value.as_number());
    gc.drop(&h.heap, Value.ref(cell));
    try std.testing.expectEqual(@as(u32, 0), h.heap.user_live_count());
}
