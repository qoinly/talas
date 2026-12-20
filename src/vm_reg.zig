//! The register-VM backend: a 3-address register VM with call frames. One non-recursive
//! loop drives whichever frame is on top. Every numeric/comparison/logical op, control
//! flow, string literals and concatenation, object and array literals, property and index
//! access, host-global access, calls, returns, closures, and coroutines (generators and
//! async/await) run here behind a flag, byte-identical to the stack VM (src/vm.zig), which
//! is the reference.
//!
//! Coroutines use a split save: a suspended frame's param window [0, param_count) moves into
//! the coroutine's saved_locals and every other live register [param_count, t) into
//! saved_stack. gc.zig's coroutine walk visits both slices as flat lists, so the split point
//! is free to choose, and param_count sits at or below every yield operand. The yielded
//! value rides up via boundary_result. On resume the window is rebuilt and the sent/settled
//! value lands in the suspend op's dst register, decoded from the bytecode
//! (reg_code[ip-1].dst) at the resume site, never stored on the coroutine.
//!
//! Encoding: an 8-byte RInst with aligned field decode {op, dst, a, b} (in bytecode.zig),
//! not the mask/shift + indirect-switch that defeats op fusion; each op is its own
//! labeled-switch arm. Registers form a windowed frame: a shared register file holds each
//! frame's window at reg[reg_base + i], named locals low and temporaries above, so a deep
//! call costs only the slots it uses (the Lua register-window calling convention).
//!
//! Calling convention: the caller evaluates the callee into reg[base] and the args into the
//! contiguous reg[base+1..base+1+argc], then emits r_call{dst, a=base, b=argc}; the result
//! is delivered to the caller's reg[dst] after the callee unwinds. push_frame reserves the
//! full reg_count and zeroes the non-param tail (R6); pop_frame drops every slot of the
//! window once (R5). enter_closure_reg moves args into param slots and blanks the source
//! window only after push_frame succeeds, so an error path leaves the caller owning
//! callee+args for the unwind (R8). r_return moves the result out (R8) and writes it to the
//! caller's recorded return register.
//!
//! Refcount rules (GC values flow through registers): R1 an operand read borrows (no dup);
//! R2 a destination write drops its prior occupant then takes the fresh-owned result (the
//! `write` helper); R3 both operands are read, and a heap-payload result (string concat) is
//! fully materialized, before the dst drop; R4 a borrow-result op (mov, get_prop, get_index,
//! load_capture, load_global) dups its kept-live source before the write; R5 pop_frame drops
//! the whole window once; R6 push_frame zeroes the non-param tail; R8 a transfer-out
//! (make_closure capture gather, enter_closure arg->param, r_return result, make_array) moves
//! its source and nulls it. A property store (init_prop, set_prop) and a global store dup the
//! value in, since the source register keeps owning it via the window; the stack VM moves the
//! popped reference instead.
//!
//! Fuel: one unit per op (saturating), checked at the back-edge jumps, so determinism matches
//! the stack VM byte for byte (the register VM runs fewer such ops, not a different budget).

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const gc = @import("gc.zig");
const job = @import("job.zig");
const limits = @import("limits.zig");
const abstract_ops = @import("abstract_ops.zig");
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
    // property-IC site index RInst.b. A site index is the cache length before an append,
    // capped below ic_site_max, so the max stored index is ic_site_max - 1; that must fit
    // u16. An object-literal key rides a property-IC site (b = site, atom in
    // prop_ic[site].atom), never the raw atom id in RInst.b - atom ids run up to
    // atom_count_max, so a site is the u16-safe handle. A frame-relative register stays
    // below reg_window_max; the VM adds the frame base to reach the shared register file.
    // A limit raised past what u16 holds is a compile error here.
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
    // A user `throw` whose value escaped every active handler: an uncaught exception.
    Thrown,
    // More open try regions than handler_stack_max: a fatal, uncatchable resource error.
    HandlerOverflow,
    // A generator that resumes itself (directly or transitively) while already running.
    CoroutineRunning,
    // A path this VM does not handle: a generator/async method call, or a generator/async
    // reached through call_value (a native re-entry). The plain generator/async call path is
    // handled; these residual edges stop here, matching the compiler's open boundary.
    Unimplemented,
    TooManyObjects,
    TooManyAtoms,
    PropertyCountExceeded,
    TooManyShapes,
    TooManySymbolKeys,
    // Raised by the job/promise machinery an async coroutine drives (await registration,
    // result-promise settlement); kept so vm_reg.Error is a superset of job.Error.
    TooManyJobs,
    TooManyReactions,
    OutOfMemory,
};

// A coroutine resume outcome: the yielded/returned value (owned) and whether the generator
// has finished. Structurally mirrors the stack VM's ResumeOutcome.
pub const ResumeOutcome = struct { value: Value, done: bool };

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
    // The `this` binding, owned by the frame: undefined for a plain call, the receiver for a
    // method call, the fresh instance for a `new`. Dropped once at pop_frame.
    this_val: Value = Value.undef,
    // A derived-class constructor frame: `this` is unreadable until super()
    // runs (a real runtime check: the spec's this-TDZ ReferenceError).
this_locked: bool = false,
    // A derived constructor's (or a pending arrow's) this cell, shared with the arrows made
    // while `this` is locked; super() fills it. Owned by the frame; null when never needed.
    this_cell: ?*value.Cell = null,
    // Set for a `new` frame: a return of a non-object substitutes the instance.
    is_construct: bool = false,
};

// One open try region: catch_pc is the catch entry, catch_reg the frame-relative slot the
// thrown value is delivered into (the register file has no value stack), fp the frame count at
// try-entry (the unwind pops callee frames down to it and pop_frame trims a leaving frame's
// handlers).
// scratch: the scratch arena's fill when the try began; a catch gives back what the try block
// left there (a caught fault's message, a native's that threw).
const Handler = struct { fp: u32, catch_pc: u32, catch_reg: u32, scratch: usize = 0 };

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
    // Written into the root window between push_frame's zeroing and the
    // first instruction; only the engine's module path passes a
    // non-empty slice.
    module_seeds: []const bc.CellSeed = &.{},
    // The shared register file: every frame's window lives at reg[reg_base + i]. locals_top
    // is the high-water of all active windows; fp the active frame count.
    reg: [limits.locals_total_max]Value = @splat(Value.undef),
    locals_top: u32 = 0,
    frames: [limits.call_depth_max]RegFrame = undefined,
    fp: u32 = 0,
    // The open-try-region stack: r_push_handler records a Handler, r_pop_handler/r_throw/
    // pop_frame remove them. hp is the active count.
    handlers: [limits.handler_stack_max]Handler = undefined,
    // The scratch fill the last caught handler recorded (see Handler.scratch).
    caught_scratch: usize = 0,
    hp: u32 = 0,
    // The native re-entry depth (call_value / call_with_this). A callable-object handler
    // dispatches on the native stack without a frame, so the fp bound cannot catch a chain
    // of them (e.g. a bound function whose target is another bound function); this counter
    // bounds that recursion so adversarial input fails with CallDepthExceeded, not a crash.
    native_depth: u32 = 0,
    // The in-flight thrown value during an unwind that escapes this run segment: owned while
    // set, .undef otherwise. It survives the unwind to reach a catch (then becomes .undef) or
    // is dropped when an uncaught throw tears the run down.
    pending_exception: Value = Value.undef,
    // One owned reference handed from r_return / r_halt to whoever drove the run (run() for
    // the completion, call_value for a re-entered closure's result). Dropped in unwind_all.
    boundary_result: Value = Value.undef,
    fuel: u64 = limits.instruction_budget,
    // A runtime error (a ReferenceError names the global, a TypeError the access) the engine
    // reads after an aborted run; null on success.
    err_message: ?[]const u8 = null,

    // Reserves a frame's full window (reg_count slots), zeroing every slot the caller will
    // not fill (R6): enter_closure writes the param slots [0..prefill) right after this, so
    // zeroing them here would be a wasted double write. The caller must fill every slot below
    // prefill before any read.
    // Call a native (or a host object's call/construct handler) and give back the scratch arena
    // it used: its result and any staged throw are heap Values, so its temporaries are garbage
    // once it returns. A long loop of string-building natives then runs in constant arena space.
    inline fn scoped_native(self: *VmReg, f: value.NativeFn, ctx: *anyopaque, this: Value, args: []const Value) Value {
        const mark = self.host.scratch_mark();
        const r = f(ctx, this, args);
        self.host.scratch_trim(mark, self.err_message);
        // A string past its length bound, the heap budget or a spent scratch arena met inside the
        // native: whatever it answered, the script sees the RangeError (unless it threw its own).
        self.host.settle_native_limits();
        return r;
    }

    fn push_frame(
        self: *VmReg,
        chunk: *const bc.Chunk,
        captures: []const Value,
        closure: ?*Closure,
        program: ?*bc.Program,
        prefill: u32,
        return_reg: u32,
        this_val: Value,
        is_construct: bool,
    ) Error!void {
        assert(prefill <= chunk.reg_count);
        assert(chunk.reg_count <= reg_window_max);
        // Fuel is checked on every frame entry as well as at jumps: recursion has no loop
        // back-edge, and a script that catches the depth RangeError and recurses again must
        // still meet the budget.
        if (self.fuel == 0) return error.FuelExhausted;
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
            .this_val = this_val,
            .is_construct = is_construct,
            .this_locked = if (closure) |c| c.proto.is_derived_ctor else false,
        };
        const entered = &self.frames[self.fp];
        value.enter_arrow(self.heap, closure, &entered.this_val, &entered.this_locked, &entered.this_cell);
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
        // The frame owns its `this` binding (the receiver / fresh instance); drop it once.
        gc.drop(self.heap, frame.this_val);
        if (frame.this_cell) |cell| gc.drop(self.heap, Value.ref(cell));
        self.locals_top = frame.reg_base;
        self.fp -= 1;
        // Trim handlers that belonged to the leaving frame: a frame that exits via return/halt/
        // normal flow (or is dropped during an unwind) must leave no handler behind, or a later
        // throw could jump into a dead frame. A handler's fp is the frame count at try-entry, so
        // handlers above the new fp belong to the just-popped frame.
        while (self.hp > 0 and self.handlers[self.hp - 1].fp > self.fp) self.hp -= 1;
    }

    // Unwinds the in-flight throw to the innermost handler above `boundary_fp` (this run
    // segment). Drops every callee frame (and its window) down to the handler's frame, then
    // delivers the already-owned thrown value into the catch slot via write (which drops the
    // slot's prior occupant, so no dup). Returns false (the caller raises error.Thrown) when no
    // handler is above the segment boundary. `thrown` carries one owned ref that lands in the
    // catch slot or, on false, in pending_exception - exactly once either way.
    fn unwind_to_handler(self: *VmReg, thrown: Value, boundary_fp: u32) bool {
        if (self.hp == 0 or self.handlers[self.hp - 1].fp <= boundary_fp) return false;
        const h = self.handlers[self.hp - 1];
        self.hp -= 1; // consume the handler exactly once
        // The handler's frame is at or below the throwing frame: a frame above would have been
        // popped (return/throw), and pop_frame trims a leaving frame's handlers.
        assert(h.fp <= self.fp);
        while (self.fp > h.fp) self.pop_frame();
        assert(self.fp == h.fp);
        const frame = &self.frames[self.fp - 1];
        // write drops the catch slot's prior occupant then installs the owned thrown ref.
        self.write(frame.reg_base + h.catch_reg, thrown);
        frame.ip = h.catch_pc;
        self.caught_scratch = h.scratch;
        self.host.scratch_trim(h.scratch, self.err_message);
        return true;
    }

    // Drops an in-flight thrown value (set when an uncaught throw escapes a run segment) and
    // clears it, so a partial unwind at a re-entry boundary (call_value, resume_coroutine)
    // frees it exactly once. A no-op when nothing is in flight (.undef).
    fn drop_pending_exception(self: *VmReg) void {
        gc.drop(self.heap, self.pending_exception);
        self.pending_exception = Value.undef;
    }

    // Runs the entry chunk to r_halt and returns the (owned) completion value. On error the
    // whole frame stack is unwound (R5), returning the heap to its baseline.
    pub fn run(self: *VmReg) Error!Value {
        assert(self.entry_chunk.reg_count <= reg_window_max);
        assert(self.entry_chunk.reg_code.len > 0);
        try self.push_frame(
            self.entry_chunk,
            &.{},
            null,
            self.program,
            0,
            sentinel_return,
            Value.undef,
            false,
        );
        // One owned ref per seeded slot (the dup); pop_frame's per-slot
        // drop balances it on every exit path. The window was just
        // zeroed, so the raw assignment replaces nothing.
        assert(self.module_seeds.len <= self.entry_chunk.local_count);
        assert(self.frames[0].reg_base == 0); // absolute indexing below
        for (self.module_seeds) |s| {
            assert(s.slot < self.entry_chunk.local_count);
            assert(s.slot < self.entry_chunk.reg_count);
            assert(self.reg[s.slot].is(.undef)); // one seed per slot
            const v = Value.ref(s.cell);
            gc.dup(v);
            self.reg[s.slot] = v;
        }
        self.run_until(0) catch |err| {
            // An uncaught throw carries its value in pending_exception; render it into the
            // arena before unwind_all drops it (the engine reports this message).
            if (err == error.Thrown) self.set_thrown_message();
            self.unwind_all();
            return err;
        };
        assert(self.fp == 0);
        assert(self.hp == 0); // every handler was popped on normal flow or trimmed at frame exit
        const completion = self.boundary_result;
        self.boundary_result = Value.undef;
        return completion;
    }

    // Renders the uncaught exception value as the engine-facing error message. The bytes are
    // copied into the arena so the message survives unwind_all dropping the value (to_string
    // aliases a thrown String's heap bytes, which the drop would free).
    fn set_thrown_message(self: *VmReg) void {
        const rendered = value.render_thrown(self.arena, self.heap, self.pending_exception) catch
            return;
        self.err_message = self.arena.dupe(u8, rendered) catch null;
    }

    // Drops the boundary result and every active frame so an aborted run frees all it
    // created; the leak counter returns to baseline.
    fn unwind_all(self: *VmReg) void {
        // Drop an in-flight thrown value (an uncaught throw) and clear the handler stack so the
        // teardown is leak-free and the next run starts clean. A staged-but-undrained native
        // throw (the host channel) is dropped too, so an aborted run frees it exactly once.
        gc.drop(self.heap, self.pending_exception);
        self.pending_exception = Value.undef;
        self.host.drop_pending_error();
        self.hp = 0;
        gc.drop(self.heap, self.boundary_result);
        self.boundary_result = Value.undef;
        while (self.fp > 0) self.pop_frame();
        assert(self.locals_top == 0);
    }

    // Drives the dispatch loop, catching the catchable faults it raises and routing them through
    // the handler stack so try/catch sees a JS Error. A user throw, a native throw (the host
    // channel, already a JS Error in pending_exception), and the engine's semantic faults
    // (TypeError/ReferenceError/NotCallable, minted here into the matching Error object) unwind
    // to the innermost handler in this segment; when none is open the fault re-propagates
    // unchanged. The determinism/resource faults (FuelExhausted/CallDepthExceeded/StackOverflow/
    // LocalsOverflow/HandlerOverflow/OutOfMemory/Unimplemented/the TooMany*) are not catchable:
    // catch_value leaves them null so they propagate fatally past every catch.
    fn run_until(self: *VmReg, boundary_fp: u32) Error!void {
        while (true) {
            self.run_dispatch(boundary_fp) catch |err| {
                if (self.handler_above(boundary_fp)) {
                    if (self.catch_value(err)) |thrown| {
                        self.charge_throw() catch |fe| {
                            gc.drop(self.heap, thrown);
                            return fe;
                        };
                        const caught = self.unwind_to_handler(thrown, boundary_fp);
                        assert(caught); // handler_above proved one is open in this segment
                        self.err_message = null; // a fresh message for the next fault
                        // The fault's message lives in the caught Error, so its scratch text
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

    // Is an exception handler open above `boundary_fp` (catchable in this run segment)? The exact
    // condition unwind_to_handler accepts, so a true here makes the unwind below succeed.
    // A throw a handler catches costs fuel for the error it made and the frames its unwind pops,
    // so a loop that throws and catches meets the budget like one that computes. Only called
    // with a handler open.
    fn charge_throw(self: *VmReg) Error!void {
        assert(self.hp > 0);
        const frames = self.fp - self.handlers[self.hp - 1].fp;
        self.fuel -|= self.host.catch_fuel +| @as(u64, frames) *| self.host.catch_frame_fuel;
        if (self.fuel == 0) {
            // The budget, not the fault, ends the run - spent on catching errors.
            self.err_message = "instruction budget exhausted: too many caught errors";
            return error.FuelExhausted;
        }
    }

    fn handler_above(self: *const VmReg, boundary_fp: u32) bool {
        return self.hp > 0 and self.handlers[self.hp - 1].fp > boundary_fp;
    }

    // The owned thrown value for a catchable fault, or null for a fatal one (no Error minted).
    // error.Thrown already carries its value in pending_exception (a user/native throw); a
    // semantic fault mints the matching JS Error from the VM's message. A null result (a
    // resource/determinism fault, or a mint failure when Error is unregistered) is uncatchable.
    fn catch_value(self: *VmReg, err: Error) ?Value {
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
            error.CallDepthExceeded, error.LocalsOverflow, error.HandlerOverflow => blk: {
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
    fn not_callable(self: *VmReg, what: []const u8) Error {
        if (self.err_message == null and self.fp > 0) {
            const frame = &self.frames[self.fp - 1];
            const text = if (frame.ip > 0) frame.chunk.call_site_text(frame.ip - 1) else null;
            self.err_message = std.fmt.allocPrint(self.arena, "{s} is not a {s}", .{ text orelse "value", what }) catch null;
        }
        return error.NotCallable;
    }

    fn mint_error(self: *VmReg, kind: Host.ErrorKind) ?Value {
        const msg = self.err_message orelse kind.default_message();
        return self.host.make_error(kind, msg);
    }

    // Drain a staged native throw (host.pending_error) into the VM's pending_exception and raise
    // error.Thrown, entering the handler-stack unwind. The native returned Value.undef, so the
    // dispatch arm dropped that result before calling this.
    fn raise_pending(self: *VmReg) Error {
        assert(self.host.pending_set);
        self.pending_exception = self.host.take_error();
        return error.Thrown;
    }

    // Drives frames until the stack unwinds to `boundary_fp`. run() drives from 0 (the
    // entry frame ends in r_halt); a native re-enters here (via call_value) to run a script
    // callback to return (r_return at the boundary). Dispatch is threaded: each handler
    // jumps straight to the next via the labeled switch, so only the frame-changing ops
    // (r_call/r_call_method/r_return) reload the cached frame/base/code - the common ops
    // keep them. The owned result is left in boundary_result for the driver to read.
    fn run_dispatch(self: *VmReg, boundary_fp: u32) Error!void {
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
                // make_string_value returns an owned reference, so the write takes it fresh.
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
            // Box a captured-and-assigned param at frame entry: wrap reg[dst] in a fresh cell so
            // every closure that captures the param shares one mutable binding. The value's ref
            // moves into the cell (no drop), so the register keeps exactly one ref (the cell).
            .r_make_cell => {
                const i = code[ip];
                self.fuel -|= 1;
                const slot = base + i.dst;
                const c = try value.new_cell(self.heap, self.reg[slot]);
                self.reg[slot] = Value.ref(c);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // A boxed `var x = e` declaration: move the value out of reg[a] into a fresh cell and
            // store it in reg[dst], dropping any prior cell there (a loop re-entry).
            .r_init_cell => {
                const i = code[ip];
                self.fuel -|= 1;
                const v = self.reg[base + i.a];
                self.reg[base + i.a] = Value.undef; // R8: move the value out before boxing
                const c = value.new_cell(self.heap, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                self.write(base + i.dst, Value.ref(c));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // Read a boxed local: deref the cell in reg[a] and dup the held value into reg[dst].
            .r_load_cell => {
                const i = code[ip];
                self.fuel -|= 1;
                const c = self.reg[base + i.a].as(value.Cell);
                gc.dup(c.value); // R4: the cell keeps its value; the register copy needs its own
                self.write(base + i.dst, c.value);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // Write a boxed local: store dup(reg[a]) into the cell held in reg[dst], dropping the
            // cell's old value, so every holder of the cell sees the write.
            .r_store_cell => {
                const i = code[ip];
                self.fuel -|= 1;
                const c = self.reg[base + i.dst].as(value.Cell);
                const v = self.reg[base + i.a];
                gc.dup(v); // the register keeps its ref; the cell takes its own
                gc.drop(self.heap, c.value);
                c.value = v;
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // Read a boxed capture: deref the shared cell the closure captured (a is its index).
            .r_load_capture_cell => {
                const i = code[ip];
                self.fuel -|= 1;
                const c = frame.captures[i.a].as(value.Cell);
                gc.dup(c.value);
                self.write(base + i.dst, c.value);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // Write a boxed capture: mutate the shared cell (a is its index, b the value reg),
            // visible to the declaring frame and every other capturing closure.
            .r_store_capture_cell => {
                const i = code[ip];
                self.fuel -|= 1;
                const c = frame.captures[i.a].as(value.Cell);
                const v = self.reg[base + i.b];
                gc.dup(v);
                gc.drop(self.heap, c.value);
                c.value = v;
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_name_fn => {
                const i = code[ip];
                self.fuel -|= 1;
                try value.name_from_key(self.heap, self.arena, self.reg[base + i.a], self.reg[base + i.b]);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // A switch's let read or written after its line, which a case may have jumped past.
            .r_check_hole => {
                const i = code[ip];
                self.fuel -|= 1;
                if (self.reg[base + i.a].is_hole()) return self.tdz_error(frame.chunk, i.b);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_hole => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, Value.hole);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // A capture of a let/const a closure can reach before its line: the cell holds the
            // hole until the line writes it, and reading or writing it then is the ReferenceError.
            .r_load_capture_cell_tdz => {
                const i = code[ip];
                self.fuel -|= 1;
                const c = frame.captures[i.a].as(value.Cell);
                if (c.value.is_hole()) return self.tdz_error(frame.chunk, i.b);
                gc.dup(c.value);
                self.write(base + i.dst, c.value);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_store_capture_cell_tdz => {
                const i = code[ip];
                self.fuel -|= 1;
                const c = frame.captures[i.a].as(value.Cell);
                if (c.value.is_hole()) return self.tdz_error(frame.chunk, i.dst);
                const v = self.reg[base + i.b];
                gc.dup(v);
                gc.drop(self.heap, c.value);
                c.value = v;
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_throw_tdz => {
                const i = code[ip];
                return self.tdz_error(frame.chunk, i.a);
            },
            .r_load_self => {
                const i = code[ip];
                self.fuel -|= 1;
                // A named function expression's self-name: the running closure. The frame
                // keeps its ref, so the register copy needs its own dup. Only emitted inside a
                // plain (non-coroutine) function body, where the frame owns a closure.
                assert(frame.closure != null);
                const v = Value.ref(frame.closure.?);
                gc.dup(v);
                self.write(base + i.dst, v);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // The frame owns its `this` binding; each load dups it (the frame keeps owning).
            .r_load_this => {
                const i = code[ip];
                self.fuel -|= 1;
                if (frame.this_locked) {
                    self.err_message =
                        "must call super constructor before accessing 'this'";
                    return error.ReferenceError;
                }
                const v = frame.this_val;
                gc.dup(v);
                self.write(base + i.dst, v);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_load_new_target => {
                const i = code[ip];
                self.fuel -|= 1;
                const v = if (frame.is_construct and frame.closure != null) target: {
                    const target = Value.ref(frame.closure.?);
                    gc.dup(target);
                    break :target target;
                } else Value.undef;
                self.write(base + i.dst, v);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_load_global => {
                const i = code[ip];
                self.fuel -|= 1;
                // load_global returns a dup'd reference (R4: the registry keeps its own).
                self.write(base + i.dst, try self.load_global(frame.chunk, i.a));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_load_global_or_undef => {
                const i = code[ip];
                self.fuel -|= 1;
                // typeof's non-throwing load: a dup'd binding (R4), or undefined if unbound.
                self.write(base + i.dst, self.load_global_or_undef(frame.chunk, i.a));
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
                // own ref; the stack VM moves the popped ref in instead.
                gc.dup(v);
                self.globals.set_at(self.heap, slot, v);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_get_prop => {
                const i = code[ip];
                self.fuel -|= 1;
                // The object stays in reg[a] (borrowed); get_prop_value returns a dup'd
                // result (R4), built before the write so a dst aliasing the object is safe.
                const result = try self.get_prop_value(frame.chunk, self.reg[base + i.a], i.b);
                self.write(base + i.dst, result);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_get_index => {
                const i = code[ip];
                self.fuel -|= 1;
                // The operands are read (borrowed) and an owned result is computed before the
                // write drops dst, so a dst aliasing a or b is safe (the result is independent).
                const result = try self.get_index_value(self.reg[base + i.a], self.reg[base + i.b]);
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
                // The value stays live in reg[a], so the object slot needs its own ref: dup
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
                // dst is the object register; a is the value, which stays as the expression
                // result. set_prop dups the value into the object (the register keeps it).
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
                    // R8: move each element out and null its source, so the abandoned window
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
            .r_array_rest => {
                const i = code[ip];
                self.fuel -|= 1;
                // `[a, ...r]` rest: reg[a] is the source array, b the start index. Read the
                // source before the write drops dst (dst may alias a). A non-array is a TypeError.
                const src = self.reg[base + i.a];
                if (!src.is(.array)) {
                    self.err_message = "cannot destructure a non-array value";
                    return error.TypeError;
                }
                const arr = try value.array_rest(self.heap, src.as(value.Array), i.b);
                self.write(base + i.dst, Value.ref(arr));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_args_rest => {
                const i = code[ip];
                self.fuel -|= 1;
                // `...rest` parameter: reg[a] is the frame's arguments object, b the
                // start index. The element count is bounded by call_args_max (the
                // same real bound every call obeys), so the buffer never overflows.
                var buf: [limits.call_args_max]Value = undefined;
                const src = self.reg[base + i.a];
                const argc = abstract_ops.arguments_element_slice(&self.heap.atoms, src, &buf);
                const from = @min(i.b, argc);
                const arr = try value.new_array_dup(self.heap, buf[from..argc]);
                self.write(base + i.dst, Value.ref(arr));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_obj_rest => {
                const i = code[ip];
                self.fuel -|= 1;
                // `{a, ...r}` rest: reg[a] is the source object; clone its own enumerable props
                // (the bound keys are deleted afterward). A non-object is a TypeError.
                const src = self.reg[base + i.a];
                if (!src.is(.object)) {
                    self.err_message = "cannot destructure a non-object value";
                    return error.TypeError;
                }
                const obj = try value.clone_enumerable(self.heap, src.as(value.Object));
                self.write(base + i.dst, Value.ref(obj));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // The lazy destructuring reads: open resolves the source (GetIterator
            // for a non-indexed one), elem/rest step or index it; a staged throw
            // re-raises as an exception.
            .r_dstr_open, .r_dstr_elem, .r_dstr_rest => |op| {
                const i = code[ip];
                self.fuel -|= 1;
                const src = self.reg[base + i.a];
                assert(!self.host.pending_set);
                const out = switch (op) {
                    .r_dstr_open => abstract_ops.destructure_open(self.host, src),
                    .r_dstr_elem => abstract_ops.destructure_element(self.host, src, i.b),
                    .r_dstr_rest => abstract_ops.destructure_rest(self.host, src, i.b),
                    else => unreachable,
                };
                if (self.host.pending_set) {
                    gc.drop(self.heap, out);
                    return self.raise_pending();
                }
                self.write(base + i.dst, out);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_iter_step => {
                const i = code[ip];
                self.fuel -|= 1;
                // One for-of step of opened source reg[a] at counter reg[b]; a
                // staged throw re-raises as an exception.
                const state = self.reg[base + i.a];
                const index = self.reg[base + i.b];
                assert(!self.host.pending_set);
                const out = abstract_ops.iterate_step(self.host, state, index);
                if (self.host.pending_set) {
                    gc.drop(self.heap, out);
                    return self.raise_pending();
                }
                self.write(base + i.dst, out);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_iter_close_abrupt => {
                const i = code[ip];
                self.fuel -|= 1;
                // A for-of body threw: close its iterator, dropping whatever return() throws.
                abstract_ops.for_of_close_abrupt(self.host, self.reg[base + i.a]);
                self.write(base + i.dst, Value.undef);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_iter_close => {
                const i = code[ip];
                self.fuel -|= 1;
                // A break/continue/return leaving a for-of closes its iterator; a throw from
                // return() (or its non-object answer) re-raises as an exception.
                assert(!self.host.pending_set);
                abstract_ops.for_of_close(self.host, self.reg[base + i.a]);
                if (self.host.pending_set) return self.raise_pending();
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_for_in_keys => {
                const i = code[ip];
                self.fuel -|= 1;
                const src = self.reg[base + i.a];
                assert(!self.host.pending_set);
                const out = try abstract_ops.for_in_keys(self.host, src);
                if (self.host.pending_set) {
                    gc.drop(self.heap, out);
                    return self.raise_pending();
                }
                self.write(base + i.dst, out);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // The array-literal append ops: push one value / splice one iterable
            // onto the array in reg[a]; a staged throw re-raises.
            .r_arr_push => {
                const i = code[ip];
                self.fuel -|= 1;
                const arr_v = self.reg[base + i.a];
                if (!arr_v.is(.array)) {
                    self.err_message = "spread target is not an array";
                    return error.TypeError;
                }
                const arr = arr_v.as(value.Array);
                try value.resize_array(self.heap, arr, arr.items.len + 1);
                const v = self.reg[base + i.b];
                gc.dup(v);
                arr.items[arr.items.len - 1] = v;
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_arr_extend => {
                const i = code[ip];
                self.fuel -|= 1;
                assert(!self.host.pending_set);
                abstract_ops.array_extend(self.host, self.reg[base + i.a], self.reg[base + i.b]);
                if (self.host.pending_set) return self.raise_pending();
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_delegate_open, .r_delegate_step => |op| {
                const i = code[ip];
                self.fuel -|= 1;
                const src = self.reg[base + i.a];
                assert(!self.host.pending_set);
                const out = if (op == .r_delegate_open)
                    abstract_ops.delegate_open(self.host, src)
                else
                    abstract_ops.delegate_step(self.host, src);
                if (self.host.pending_set) {
                    gc.drop(self.heap, out);
                    return self.raise_pending();
                }
                self.write(base + i.dst, out);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // The computed store reg[dst][reg[a]] = reg[b] (dst is read: the
            // target register); the value stays in its register as the result.
            .r_set_index => {
                const i = code[ip];
                self.fuel -|= 1;
                assert(!self.host.pending_set);
                const key = try self.key_to_primitive(self.reg[base + i.a]);
                defer gc.drop(self.heap, key);
                abstract_ops.set_computed(
                    self.host,
                    self.reg[base + i.dst],
                    key,
                    self.reg[base + i.b],
                );
                if (self.host.pending_set) return self.raise_pending();
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // A class-body member define on reg[dst] (the prototype or the
            // constructor), key reg[a], member reg[b].
            .r_class_heritage => {
                const i = code[ip];
                self.fuel -|= 1;
                try self.exec_class_heritage_reg(base + i.dst, base + i.a);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_super_call => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                try self.exec_super_reg(frame, base + i.a, i.b, base + i.dst, false);
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_super_forward => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                try self.exec_super_reg(frame, base + i.a, 0, base + i.dst, true);
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_super_get => {
                const i = code[ip];
                self.fuel -|= 1;
                try self.exec_super_get_reg(frame, base + i.a, base + i.dst);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_private_get => {
                const i = code[ip];
                self.fuel -|= 1;
                try self.exec_private_get_reg(base + i.dst, base + i.a, base + i.b);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_private_set => {
                const i = code[ip];
                self.fuel -|= 1;
                try self.exec_private_set_reg(base + i.dst, base + i.a, base + i.b);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_private_has => {
                const i = code[ip];
                self.fuel -|= 1;
                const branded = abstract_ops.private_has(
                    self.host,
                    self.reg[base + i.a],
                    self.reg[base + i.b],
                );
                self.write(base + i.dst, Value.from_bool(branded));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_class_method, .r_class_getter, .r_class_setter => |op| {
                const i = code[ip];
                self.fuel -|= 1;
                assert(!self.host.pending_set);
                const kind: abstract_ops.ClassMemberKind = switch (op) {
                    .r_class_method => .method,
                    .r_class_getter => .getter,
                    else => .setter,
                };
                const key = try self.key_to_primitive(self.reg[base + i.a]);
                defer gc.drop(self.heap, key);
                abstract_ops.define_class_member(
                    self.host,
                    self.reg[base + i.dst],
                    key,
                    self.reg[base + i.b],
                    kind,
                );
                if (self.host.pending_set) return self.raise_pending();
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_obj_extend => {
                const i = code[ip];
                self.fuel -|= 1;
                assert(!self.host.pending_set);
                abstract_ops.copy_data_properties(
                    self.host,
                    self.reg[base + i.dst],
                    self.reg[base + i.a],
                );
                if (self.host.pending_set) return self.raise_pending();
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // The literal entries with runtime keys: define (computed data) or
            // accessor-half merge on the object being built in reg[dst].
            .r_define_index, .r_init_getter, .r_init_setter => |op| {
                const i = code[ip];
                self.fuel -|= 1;
                assert(!self.host.pending_set);
                const target = self.reg[base + i.dst];
                const key = try self.key_to_primitive(self.reg[base + i.a]);
                defer gc.drop(self.heap, key);
                const v = self.reg[base + i.b];
                switch (op) {
                    .r_define_index => abstract_ops.define_computed(self.host, target, key, v),
                    .r_init_getter => abstract_ops.define_literal_accessor(
                        self.host,
                        target,
                        key,
                        v,
                        false,
                    ),
                    .r_init_setter => abstract_ops.define_literal_accessor(
                        self.host,
                        target,
                        key,
                        v,
                        true,
                    ),
                    else => unreachable,
                }
                if (self.host.pending_set) return self.raise_pending();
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
            .r_call_spread => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                const argc = try self.expand_spread_args(base + i.a + 1);
                try self.exec_call_reg(base + i.a, argc, base + i.dst);
                frame = &self.frames[self.fp - 1];
                base = frame.reg_base;
                code = frame.chunk.reg_code;
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_call_method_spread => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                const argc = try self.expand_spread_args(base + i.a + 2);
                try self.exec_call_method_reg(base + i.a, argc, base + i.dst);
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
            // r_new shares r_call's window layout; it enters a constructor frame whose `this`
            // is a fresh instance, so it reloads the cached frame/base/code afterward.
            .r_new => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                try self.exec_new_reg(base + i.a, i.b, base + i.dst);
                frame = &self.frames[self.fp - 1];
                base = frame.reg_base;
                code = frame.chunk.reg_code;
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_return => {
                const i = code[ip];
                self.fuel -|= 1;
                var ret = self.reg[base + i.a];
                self.reg[base + i.a] = Value.undef; // R8: move the result out before the drop
                // A derived constructor completing without super() is the spec's
                // this-TDZ ReferenceError at return (a real check).
                if (frame.this_locked and frame.is_construct) {
                    gc.drop(self.heap, ret);
                    self.err_message = "must call super constructor before returning";
                    return error.ReferenceError;
                }
                // A constructor that returns a non-object yields the instance instead; move it
                // out of the frame so pop_frame's this_val drop cannot double-free it.
                if (frame.is_construct and !ret.is(.object)) {
                    assert(frame.this_val.is(.object)); // the construct `this` is an object
                    gc.drop(self.heap, ret);
                    ret = frame.this_val;
                    frame.this_val = Value.undef;
                }
                const rr = frame.return_reg;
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
                    // R3 heap case: r_add_slow fully materializes its result (a fresh concat
                    // String or a number immediate) before the write drops dst, so a dst
                    // aliasing an operand (s = s + s) cannot read freed bytes.
                    self.write(base + i.dst, try self.r_add_slow(va, vb));
                }
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_sub => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_arith(va, vb, .sub));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_mul => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_arith(va, vb, .mul));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_div => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_arith(va, vb, .div));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_mod => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_arith(va, vb, .mod));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_exp => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_arith(va, vb, .exp));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_bit_or, .r_bit_xor, .r_bit_and, .r_shl, .r_shr, .r_ushr => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_bitwise(va, vb, i.op));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_neg => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, try self.r_neg_value(self.reg[base + i.a]));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_bit_not => {
                const i = code[ip];
                self.fuel -|= 1;
                self.write(base + i.dst, try self.r_bit_not_value(self.reg[base + i.a]));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_lt => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                if (!value.is_primitive(va) or !value.is_primitive(vb)) {
                    self.write(base + i.dst, try self.r_order_slow(va, vb, .lt));
                } else {
                    self.write(base + i.dst, try self.order_op(va, vb, .lt));
                }
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_gt => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_order(va, vb, .gt));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_le => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_order(va, vb, .le));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_ge => {
                const i = code[ip];
                self.fuel -|= 1;
                const va = self.reg[base + i.a];
                const vb = self.reg[base + i.b];
                self.write(base + i.dst, try self.r_order(va, vb, .ge));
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
            .r_abstract_eq => {
                const i = code[ip];
                self.fuel -|= 1;
                // Abstract equality: an object-vs-primitive pair ToPrimitive(number)s the object
                // (a re-entrant valueOf/toString call); the rest uses the shared helper (R3: read
                // both before the write).
                const a = self.reg[base + i.a];
                const b = self.reg[base + i.b];
                const eq = try self.abstract_equal_coerced(a, b);
                self.write(base + i.dst, Value.from_bool(eq));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_abstract_ne => {
                const i = code[ip];
                self.fuel -|= 1;
                const a = self.reg[base + i.a];
                const b = self.reg[base + i.b];
                const eq = try self.abstract_equal_coerced(a, b);
                self.write(base + i.dst, Value.from_bool(!eq));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_instanceof => {
                const i = code[ip];
                self.fuel -|= 1;
                // R3: x=reg[a], ctor=reg[b] are read (op_instanceof borrows them) before the
                // boolean result write drops dst, so a dst aliasing either operand is safe.
                const result = try self.op_instanceof(self.reg[base + i.a], self.reg[base + i.b]);
                self.write(base + i.dst, result);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_in => {
                const i = code[ip];
                self.fuel -|= 1;
                // R3: key=reg[a], obj=reg[b] are read before the boolean result write drops dst.
                const result = try self.op_in(self.reg[base + i.a], self.reg[base + i.b]);
                self.write(base + i.dst, result);
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_delete_prop => {
                const i = code[ip];
                self.fuel -|= 1;
                // The object stays in reg[a] (borrowed); the deletion mutates the object before
                // the boolean result write, so a dst aliasing the object register is safe.
                const atom_id = frame.chunk.prop_ic[i.b].atom;
                const obj = self.reg[base + i.a];
                const ok = if (obj.is(.object))
                    try value.delete_key(self.heap, obj.as(value.Object), atom_id)
                else if (obj.is(.native))
                    try self.delete_native_atom(obj.as_native(), atom_id)
                else if (value.side_props_kind(obj.kind()))
                    try value.delete_side_key(self.heap, obj, atom_id)
                else
                    true;
                self.write(base + i.dst, Value.from_bool(ok));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_delete_index => {
                const i = code[ip];
                self.fuel -|= 1;
                const obj = self.reg[base + i.a];
                var ok = true;
                if (obj.is(.object)) {
                    if (try self.key_atom_lookup(self.reg[base + i.b])) |atom_id| {
                        ok = try value.delete_key(self.heap, obj.as(value.Object), atom_id);
                    }
                } else if (obj.is(.native)) {
                    ok = try self.delete_native_key(obj.as_native(), self.reg[base + i.b]);
                } else if (value.side_props_kind(obj.kind())) {
                    if (try self.key_atom_lookup(self.reg[base + i.b])) |atom_id| {
                        ok = try value.delete_side_key(self.heap, obj, atom_id);
                    }
                }
                self.write(base + i.dst, Value.from_bool(ok));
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
                const a = self.reg[base + i.a];
                const function_obj = a.is(.object) and
                    (value.object_call_handler(a.as(value.Object), &self.heap.atoms) != null or
                        value.object_construct_handler(
                            a.as(value.Object),
                            &self.heap.atoms,
                        ) != null);
                const name = if (function_obj) "function" else a.typeof_name();
                const s = try value.new_string(self.heap, name);
                self.write(base + i.dst, Value.ref(s));
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // ToString for a template substitution: a string passes through; anything
            // else coerces via to_primitive (hint string - user toString/valueOf run
            // in spec order, a throw propagates), then stringifies.
            .r_to_string => {
                const i = code[ip];
                self.fuel -|= 1;
                const v = self.reg[base + i.a];
                if (v.is(.string)) {
                    gc.dup(v);
                    self.write(base + i.dst, v);
                } else {
                    const prim = try self.to_primitive(v, .string);
                    defer gc.drop(self.heap, prim);
                    if (prim.is(.symbol)) return self.symbol_error("string");
                    const bytes = value.to_string(self.host.arena, prim) catch
                        return error.OutOfMemory;
                    self.write(base + i.dst, Value.ref(try value.new_string(self.heap, bytes)));
                }
                ip += 1;
                continue :dispatch code[ip].op;
            },
            .r_gen_return_check => {
                // generator.return() asked this resumed frame to finish: fall into the cleanup.
                const coro = frame.coro.?;
                if (coro.return_requested) {
                    coro.return_requested = false;
                    ip += 1;
                } else ip = code[ip].a;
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
            .r_jump_if_not_nullish => {
                const i = code[ip];
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = if (!self.reg[base + i.a].is_nullish()) i.b else ip + 1;
                continue :dispatch code[ip].op;
            },
            .r_jump_if_nullish => {
                const i = code[ip];
                self.fuel -|= 1;
                if (self.fuel == 0) return error.FuelExhausted;
                ip = if (self.reg[base + i.a].is_nullish()) i.b else ip + 1;
                continue :dispatch code[ip].op;
            },
            // yield/await suspend the frame into its coroutine (fp shrinks); control returns
            // to whoever drove this run unless a caller frame remains. frame.ip is saved as
            // (ip + 1) before the suspend, so coro.ip points just past the suspend op and the
            // resume site decodes the dst register from reg_code[coro.ip - 1].
            .r_yield => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                try self.exec_yield_reg(frame, i.a, i.b);
                if (self.fp <= boundary_fp) return;
                frame = &self.frames[self.fp - 1];
                base = frame.reg_base;
                code = frame.chunk.reg_code;
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            .r_await => {
                const i = code[ip];
                self.fuel -|= 1;
                frame.ip = ip + 1;
                try self.exec_await_reg(frame, i.a, i.b);
                if (self.fp <= boundary_fp) return;
                frame = &self.frames[self.fp - 1];
                base = frame.reg_base;
                code = frame.chunk.reg_code;
                ip = frame.ip;
                continue :dispatch code[ip].op;
            },
            // Opens a try region: record the catch target and the catch-binding slot. A full
            // handler stack is a fatal resource error (uncatchable, like the limits).
            .r_push_handler => {
                const i = code[ip];
                self.fuel -|= 1;
                if (self.hp >= limits.handler_stack_max) return error.HandlerOverflow;
                self.handlers[self.hp] = .{
                    .fp = self.fp,
                    .catch_pc = i.a,
                    .catch_reg = i.dst,
                    .scratch = self.host.scratch_mark(),
                };
                self.hp += 1;
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // The try body finished normally: discard its handler so a later throw skips it.
            .r_pop_handler => {
                self.fuel -|= 1;
                assert(self.hp > 0);
                self.hp -= 1;
                ip += 1;
                continue :dispatch code[ip].op;
            },
            // The thrown value (reg[a]) is dup'd so it survives the window unwind, then moved
            // into the catch slot (or pending_exception when uncaught in this segment). The
            // unwind sets frame.ip = catch_pc, so reloading frame/base/ip resumes at the catch.
            .r_throw => {
                const i = code[ip];
                self.fuel -|= 1;
                const v = self.reg[base + i.a];
                gc.dup(v); // own a ref that survives pop_frame freeing the throwing window
                if (self.handler_above(boundary_fp)) self.charge_throw() catch |fe| {
                    gc.drop(self.heap, v);
                    return fe;
                };
                if (self.unwind_to_handler(v, boundary_fp)) {
                    frame = &self.frames[self.fp - 1];
                    base = frame.reg_base;
                    code = frame.chunk.reg_code;
                    ip = frame.ip;
                    continue :dispatch code[ip].op;
                }
                self.pending_exception = v;
                return error.Thrown;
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
    // `f(...xs)`: replace the argument array at its window slot with the array's
    // elements laid into the following registers - the ordinary window call then
    // runs unchanged. The arity cap is a catchable RangeError (never apply's
    // silent clamp); the compiler reserved the full call_args_max area, so the
    // writes stay inside the frame's window.
    fn expand_spread_args(self: *VmReg, arr_slot: u32) Error!u16 {
        const arr_v = self.reg[arr_slot];
        assert(arr_v.is(.array)); // the compiler always builds a literal array here
        gc.dup(arr_v); // keep the array alive: writing element 0 drops its slot ref
        defer gc.drop(self.heap, arr_v);
        const items = arr_v.as(value.Array).items;
        if (items.len > limits.call_args_max) {
            self.host.throw_error(.range_error, "too many arguments in a spread call");
            return self.raise_pending();
        }
        for (items, 0..) |v, k| {
            gc.dup(v);
            self.write(arr_slot + @as(u32, @intCast(k)), v);
        }
        return @intCast(items.len);
    }

    fn exec_call_reg(self: *VmReg, win: u32, argc: u16, ret_reg: u32) Error!void {
        assert(argc <= limits.call_args_max);
        const callee = self.reg[win];
        const args = self.reg[win + 1 ..][0..argc];
        switch (callee.kind()) {
            .native => {
                const fn_ptr = callee.as_native();
                const ctx: *anyopaque = @ptrCast(self.host);
                const result = self.scoped_native(fn_ptr, ctx, Value.undef, args);
                self.reclaim_window(win, 1 + @as(u32, argc)); // callee + args -> dropped, nulled
                if (self.host.pending_set) {
                    gc.drop(self.heap, result); // the throwing native returned undefined
                    return self.raise_pending();
                }
                self.write(ret_reg, result); // the native returns a fresh owned reference
            },
            .closure => {
                const clo = callee.as(Closure);
                // The error path leaves the callee (and any not-yet-consumed args) in the
                // window for the unwind to drop.
                if (clo.proto.is_async) {
                    try self.call_async_reg(win, argc, clo, ret_reg);
                } else if (clo.proto.is_generator) {
                    // A generator call builds a suspendable coroutine that owns the callee
                    // ref and the param refs; the call window is blanked on every path.
                    const coro = try self.create_coroutine_reg(win, argc, clo);
                    self.write(ret_reg, Value.ref(coro));
                } else {
                    const u = Value.undef;
                    try self.enter_closure_reg(win, argc, callee, args, ret_reg, u, false);
                }
            },
            // A callable host object (the Symbol global) dispatches to its reserved native call
            // handler, treated like a plain native; a plain object leaves the window for the
            // unwind to drop and reports NotCallable.
            .object => {
                const obj = callee.as(value.Object);
                const handler = value.object_call_handler(obj, &self.heap.atoms) orelse
                    return self.not_callable("function");
                const ctx: *anyopaque = @ptrCast(self.host);
                // The handler receives the callable object as `this` (borrowed; the window
                // reclaim below drops it) so a bound function reads its slots; Symbol/Object
                // ignore it.
                const result = self.scoped_native(handler, ctx, callee, args);
                self.reclaim_window(win, 1 + @as(u32, argc));
                if (self.host.pending_set) {
                    gc.drop(self.heap, result);
                    return self.raise_pending();
                }
                self.write(ret_reg, result);
            },
            // Not callable: the window keeps callee+args, so the run's unwind drops them.
            else => return self.not_callable("function"),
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
                const result = self.scoped_native(fn_ptr, ctx, recv, args); // recv as `this` (borrowed)
                self.reclaim_window(win, 2 + @as(u32, argc)); // recv + method + args
                if (self.host.pending_set) {
                    gc.drop(self.heap, result);
                    return self.raise_pending();
                }
                self.write(ret_reg, result);
            },
            .closure => {
                const clo = method.as(Closure);
                // A generator/async method call re-shapes the window into the plain-call
                // layout (callee at win, args following; the receiver is dropped, since no this
                // binding rides into a suspendable frame) and builds the coroutine/promise.
                if (clo.proto.is_async or clo.proto.is_generator) {
                    gc.drop(self.heap, self.reg[win]);
                    self.reg[win] = method;
                    var k: u32 = 0;
                    while (k < argc) : (k += 1) {
                        self.reg[win + 1 + k] = self.reg[win + 2 + k];
                    }
                    self.reg[win + 1 + argc] = Value.undef;
                    if (clo.proto.is_async) {
                        try self.call_async_reg(win, argc, clo, ret_reg);
                        return;
                    }
                    const coro = try self.create_coroutine_reg(win, argc, clo);
                    self.write(ret_reg, Value.ref(coro));
                    return;
                }
                // The receiver becomes `this` (transferred, not dropped). Null its slot before
                // its ref becomes this_val so the unwind cannot double-drop it; on an enter error
                // the frame took nothing, so we drop the receiver manually.
                self.reg[win] = Value.undef;
                self.enter_closure_reg(win + 1, argc, method, args, ret_reg, recv, false) //
                catch |err| {
                    gc.drop(self.heap, recv);
                    return err;
                };
            },
            else => return self.not_callable("function"),
        }
    }

    // `new ctor(args)`: ctor=reg[win], args=reg[win+1..win+1+argc]. Build a fresh instance
    // whose prototype chain starts at ctor.prototype, then enter the constructor with that
    // instance as `this` (is_construct). Only a plain closure is constructable - a
    // generator/async constructor and a non-closure are rejected (NotCallable), mirroring
    // exec_call_reg's closure arm. On any error the window keeps ctor+args for the run's unwind;
    // the instance, built but not yet owned by a frame, is dropped exactly once here.
    fn exec_new_reg(self: *VmReg, win: u32, argc: u16, ret_reg: u32) Error!void {
        assert(argc <= limits.call_args_max);
        const callee = self.reg[win];
        const args = self.reg[win + 1 ..][0..argc];
        // A constructable host object (Array, Object) routes `new X(...)` to its reserved native
        // construct handler, which returns the instance directly; a callable-but-not-
        // constructable object (Symbol) has no such handler and is rejected with NotCallable.
        if (callee.is(.object)) {
            const cobj = callee.as(value.Object);
            if (value.object_construct_handler(cobj, &self.heap.atoms)) |handler| {
                const ctx: *anyopaque = @ptrCast(self.host);
                const result = self.scoped_native(handler, ctx, Value.undef, args);
                self.reclaim_window(win, 1 + @as(u32, argc));
                if (self.host.pending_set) {
                    gc.drop(self.heap, result);
                    return self.raise_pending();
                }
                self.write(ret_reg, result);
                return;
            }
        }
        if (!callee.is(.closure)) return self.not_callable("constructor");
        const clo = callee.as(Closure);
        // A generator, async function or arrow is not a constructor (as on the stack backend).
        if (clo.proto.is_async or clo.proto.is_generator or clo.proto.is_arrow) return self.not_callable("constructor");
        const obj = try value.construct_object(self.heap, clo);
        // The instance (ref 1) transfers to the frame's `this`; on enter error drop it once.
        self.enter_closure_reg(win, argc, callee, args, ret_reg, Value.ref(obj), true) catch |err| {
            gc.drop(self.heap, Value.ref(obj));
            return err;
        };
    }

    fn delete_native_atom(self: *VmReg, fn_ptr: value.NativeFn, atom_id: u32) Error!bool {
        const prop = gc.Heap.native_prop_from_name(self.heap.atoms.name(atom_id)) orelse
            return true;
        return self.heap.delete_native_prop(fn_ptr, prop) catch return error.OutOfMemory;
    }

    fn delete_native_key(self: *VmReg, fn_ptr: value.NativeFn, key: Value) Error!bool {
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

    // The instanceof relation: ctor must be callable, then x's prototype chain is walked to ctor's
    // prototype. A script closure uses its (auto-vivified) `prototype`, the same object
    // get_prop("prototype") resolves, so `f.prototype` and `x instanceof f` agree on identity. A
    // callable host object (Array/Object - one carrying a call or construct handler) uses its own
    // `prototype` property; with none, nothing is an instance. A bare native is callable but has
    // no prototype object, so nothing is its instance (false, not a crash). A non-callable rhs is
    // a TypeError. Both operands are borrowed (they stay in their registers), so this never drops
    // them. Mirrors the stack VM's op_instanceof; both route through value.instance_of.
    fn op_instanceof(self: *VmReg, x: Value, ctor: Value) Error!Value {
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

    // `key in obj`: HasProperty (own or inherited). The RHS must be an object (else TypeError);
    // the LHS coerces to a property key, resolved without interning - a never-interned key is no
    // object's property, so a lookup miss is false directly. Both operands are borrowed (they
    // stay in their registers), so this never drops them. Mirrors the stack VM's exec_in.
    fn op_in(self: *VmReg, key: Value, obj: Value) Error!Value {
        // An array is an object for `in`: an integer index in range, the exotic `length`, or an
        // inherited Array.prototype member is present.
        if (obj.is(.array)) {
            const items = obj.as(value.Array).items;
            if (value.to_array_index(key)) |idx| return Value.from_bool(idx < items.len);
            const a = (try self.key_atom_lookup(key)) orelse return Value.from_bool(false);
            if (self.is_length(a)) return Value.from_bool(true);
            if (obj.as(value.Array).props) |props| {
                if (props.shape.find_slot(a) != null) return Value.from_bool(true);
            }
            return Value.from_bool(self.proto_lookup(.array, a) != null);
        }
        if (obj.is(.native)) {
            return Value.from_bool(try self.native_has_property_key(obj.as_native(), key));
        }
        switch (obj.kind()) {
            .closure, .promise, .coroutine, .combinator, .weak_ref, .finalization_registry => {
                const a = (try self.key_atom_lookup(key)) orelse return Value.from_bool(false);
                return Value.from_bool(self.kind_has_property(obj, a));
            },
            else => {},
        }
        if (!obj.is(.object)) {
            self.err_message = "Cannot use 'in' operator on a non-object";
            return error.TypeError;
        }
        const atom_id = (try self.key_atom_lookup(key)) orelse return Value.from_bool(false);
        return Value.from_bool(value.has_property(self.heap, obj.as(value.Object), atom_id));
    }

    fn native_has_property_key(self: *VmReg, fn_ptr: value.NativeFn, key: Value) Error!bool {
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

    fn native_has_property_name(self: *VmReg, fn_ptr: value.NativeFn, name: []const u8) bool {
        // A deleted virtual (tombstone) is only an own absence: `in` still
        // walks the prototype chain, like any other missing own key.
        if (gc.Heap.native_prop_from_name(name)) |prop| {
            if (self.heap.native_prop_present(fn_ptr, prop)) return true;
        }
        const atom_id = self.heap.atoms.lookup(name) orelse return false;
        return self.proto_lookup(.native, atom_id) != null;
    }

    fn native_has_property_symbol(self: *VmReg, sym: *value.Symbol) bool {
        const key = self.heap.symbol_keys.lookup(sym) orelse return false;
        return self.proto_lookup(.native, key) != null;
    }

    // The interned atom for a property key, or null if it was never interned (so it is the
    // property of nothing). A string key reads its bytes directly (allocation-free); any other
    // key coerces to a string in the scratch arena first. Mirrors the stack VM's helper.
    fn key_atom_lookup(self: *VmReg, key: Value) Error!?u32 {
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

    // ToPropertyKey's observable half for an object key: coerce through the
    // key's own valueOf/toString here at the VM boundary (user code may run;
    // abstract_ops can never make that call). Returns an owned primitive.
    fn key_to_primitive(self: *VmReg, key: Value) Error!Value {
        assert(!self.host.pending_set);
        if (!key.is(.object)) {
            gc.dup(key);
            return key;
        }
        const prim = try self.to_primitive(key, .string);
        assert(!prim.is(.object)); // to_primitive never yields an object
        return prim;
    }

    // Enters a closure frame: move each arg into a param slot (extras dropped), then blank
    // the source window [first, first+1+argc) only after push_frame succeeds, so an error
    // path leaves the caller owning callee+args for the unwind (R8). The callee ref moves
    // from reg[first] to the frame's closure (no dup); the frame drops it at pop.
    fn enter_closure_reg(
        self: *VmReg,
        first: u32,
        argc: u16,
        callee: Value,
        args: []const Value,
        return_reg: u32,
        this_val: Value,
        is_construct: bool,
    ) Error!void {
        assert(callee.is(.closure));
        const clo = callee.as(Closure);
        const pc = clo.proto.param_count;
        assert(pc <= clo.proto.chunk.reg_count);
        assert(args.len <= limits.call_args_max);
        const arguments_obj = if (clo.proto.arguments_slot != std.math.maxInt(u32))
            Value.ref(try value.new_arguments_object(self.heap, args))
        else
            Value.undef;
        errdefer gc.drop(self.heap, arguments_obj);
        try self.push_frame(
            &clo.proto.chunk,
            clo.captures,
            clo,
            clo.program,
            pc,
            return_reg,
            this_val,
            is_construct,
        );
        const cb = self.frames[self.fp - 1].reg_base;
        if (clo.proto.arguments_slot != std.math.maxInt(u32)) {
            assert(clo.proto.arguments_slot < clo.proto.chunk.reg_count);
            assert(clo.proto.arguments_slot >= pc);
            self.reg[cb + clo.proto.arguments_slot] = arguments_obj;
        }
        var i: u32 = 0;
        while (i < pc) : (i += 1) {
            // Move (no dup): the callee window above is disjoint from the args below it.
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

    // Builds a closure: move the gathered captures (reg[cap_base..cap_base+capture_count],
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
            captures[i] = self.reg[cap_base + i]; // move
            self.reg[cap_base + i] = Value.undef; // R8 clear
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
        self.write(dst, Value.ref(clo));
    }

    // Builds a suspendable coroutine from a generator/async call window instead of running
    // the body. reg[win] is the callee, reg[win+1..win+1+argc] the args. The params move into
    // the saved-locals window (sized to param_count, the coroutine split base; missing params
    // padded undef, extras dropped); on success the coroutine owns the callee ref and the whole
    // call window is blanked, so the run's unwind double-frees nothing. On failure every
    // consumed ref is dropped/nulled and the callee is left in reg[win] for the unwind. Mirrors
    // the stack VM's create_coroutine, register-blind, but saves only the params (the body vars
    // ride saved_stack at each suspend, so the named-local split point is param_count).
    fn create_coroutine_reg(
        self: *VmReg,
        win: u32,
        argc: u16,
        clo: *Closure,
    ) Error!*value.Coroutine {
        assert(clo.proto.is_generator or clo.proto.is_async);
        const pc = clo.proto.param_count;
        assert(pc <= clo.proto.chunk.reg_count);
        assert(win + 1 + @as(u32, argc) <= self.locals_top); // the call window stays in-frame
        // A frame with its own arguments object (an arrow's rest parameter reads it) gets it
        // in the slot just above the params, which the first resume fills from saved_stack.
        var initial_stack: []Value = &.{};
        if (clo.proto.arguments_slot != std.math.maxInt(u32)) {
            assert(clo.proto.arguments_slot == pc);
            const obj = value.new_arguments_object(self.heap, self.reg[win + 1 ..][0..argc]) catch |err| {
                self.reclaim_window(win, 1 + @as(u32, argc));
                return err;
            };
            initial_stack = self.heap.gpa.alloc(Value, 1) catch {
                gc.drop(self.heap, Value.ref(obj));
                self.reclaim_window(win, 1 + @as(u32, argc));
                return error.OutOfMemory;
            };
            initial_stack[0] = Value.ref(obj);
        }
        errdefer if (initial_stack.len > 0) {
            gc.drop(self.heap, initial_stack[0]);
            self.heap.gpa.free(initial_stack);
        };
        const saved_locals = self.heap.gpa.alloc(Value, pc) catch {
            // Nothing moved yet: drop the callee + args and blank the window.
            self.reclaim_window(win, 1 + @as(u32, argc));
            return error.OutOfMemory;
        };
        // Move each param out of the window (nulling its source, R8); pad missing ones undef.
        var i: u32 = 0;
        while (i < pc) : (i += 1) {
            if (i < argc) {
                saved_locals[i] = self.reg[win + 1 + i];
                self.reg[win + 1 + i] = Value.undef;
            } else {
                saved_locals[i] = Value.undef;
            }
        }
        // Drop + null the extra args (beyond param_count), so the window owns only the callee.
        var j: u32 = pc;
        while (j < argc) : (j += 1) {
            gc.drop(self.heap, self.reg[win + 1 + j]);
            self.reg[win + 1 + j] = Value.undef;
        }
        const coro = value.new_coroutine(self.heap, clo, saved_locals) catch |err| {
            for (saved_locals) |v| gc.drop(self.heap, v);
            self.heap.gpa.free(saved_locals);
            // The callee stays owned in reg[win]; the unwind drops it once.
            return err;
        };
        coro.saved_stack = initial_stack; // the coroutine owns the arguments object now
        self.reg[win] = Value.undef; // the coroutine now owns the callee ref (moved out)
        return coro;
    }

    // Restores a suspended coroutine's frame onto the shared register file: its saved-locals
    // window and saved temp segment move back, the buffers empty, the rest of the window
    // (including the resume slot) zeroes to undef (R7), and a frame is pushed at the saved ip.
    // The frame borrows the closure (the coroutine owns it), so suspend/return must not drop
    // it. Mirrors the stack VM's restore_frame; the resume slot needs no extra reservation
    // (it is part of the reg_count window).
    fn restore_frame_reg(self: *VmReg, coro: *value.Coroutine) Error!void {
        assert(coro.status == .suspended or coro.status == .suspended_start);
        const chunk = &coro.closure.proto.chunk;
        const pc = coro.closure.proto.param_count; // the split base: saved_locals holds [0, pc)
        const reg_count = chunk.reg_count;
        assert(coro.saved_locals.len == pc);
        assert(reg_count <= reg_window_max);
        // Fuel is checked on every frame entry as well as at jumps: recursion has no loop
        // back-edge, and a script that catches the depth RangeError and recurses again must
        // still meet the budget.
        if (self.fuel == 0) return error.FuelExhausted;
        if (self.fp >= limits.call_depth_max) return error.CallDepthExceeded;
        if (self.locals_top + reg_count > limits.locals_total_max) return error.LocalsOverflow;
        if (self.hp + coro.saved_handlers.len > limits.handler_stack_max) return error.HandlerOverflow;
        const seg: u32 = @intCast(coro.saved_stack.len);
        assert(pc + seg <= reg_count); // saved params + segment + resume slot fit the window
        const base = self.locals_top;
        @memcpy(self.reg[base..][0..pc], coro.saved_locals);
        @memset(coro.saved_locals, Value.undef);
        @memcpy(self.reg[base + pc ..][0..seg], coro.saved_stack);
        self.heap.gpa.free(coro.saved_stack);
        coro.saved_stack = &.{};
        // R7: zero the rest of the window (the temps above the segment, incl. the resume slot)
        // - these are un-owned, so this is the only legal in-frame memset besides push_frame.
        var i: u32 = base + pc + seg;
        while (i < base + reg_count) : (i += 1) self.reg[i] = Value.undef;
        self.locals_top += reg_count;
        assert(self.locals_top <= limits.locals_total_max);
        self.frames[self.fp] = .{
            .closure = null,
            .chunk = chunk,
            .captures = coro.closure.captures,
            .ip = coro.ip,
            .reg_base = base,
            .return_reg = sentinel_return,
            .program = coro.closure.program,
            .coro = coro,
        };
        // An async arrow resumes with the this it kept (each resume takes its own refs, which
        // the suspend gives back - see release_this).
        const entered = &self.frames[self.fp];
        value.enter_arrow(self.heap, coro.closure, &entered.this_val, &entered.this_locked, &entered.this_cell);
        self.fp += 1;
        // The try regions open at the suspend come back over the frame, keyed to it as the push
        // keyed them (the frame count at try-entry). Their scratch mark is today's: what the try
        // left there before the suspend was given back with that run.
        for (coro.saved_handlers) |h| {
            self.handlers[self.hp] = .{
                .fp = self.fp,
                .catch_pc = h.catch_pc,
                .catch_reg = h.catch_reg,
                .scratch = self.host.scratch_mark(),
            };
            self.hp += 1;
        }
        self.heap.gpa.free(coro.saved_handlers);
        coro.saved_handlers = &.{};
        assert(self.hp <= limits.handler_stack_max);
    }

    // Resumes a coroutine until it suspends (yield/await) or completes. `send` becomes the
    // value of the suspend expression that parked it - decoded from the suspend op just before
    // coro.ip (reg_code[coro.ip-1].dst), the slot restore_frame_reg zeroed; dropped on the
    // first resume (suspended_start, which has no such expression). Returns the
    // yielded/returned value (owned) and whether the generator is done.
    pub fn resume_coroutine(self: *VmReg, coro: *value.Coroutine, send: Value) Error!ResumeOutcome {
        return self.resume_with(coro, send, false);
    }

    // Resumes a coroutine parked at a yield or await by throwing `thrown` (owned) at that
    // point: a generator's throw(), a rejected await. A try region open there catches it (or
    // runs its finally) as if the suspend expression had thrown; with none, the coroutine
    // completes and the throw crosses to whoever resumed it.
    pub fn resume_coroutine_throw(self: *VmReg, coro: *value.Coroutine, thrown: Value) Error!ResumeOutcome {
        assert(coro.status == .suspended);
        return self.resume_with(coro, thrown, true);
    }

    fn resume_with(self: *VmReg, coro: *value.Coroutine, send: Value, throwing: bool) Error!ResumeOutcome {
        if (coro.status == .completed) {
            gc.drop(self.heap, send);
            return .{ .value = Value.undef, .done = true };
        }
        // A generator that resumes itself (directly or transitively) is a hard error, not a
        // debug assert: scripts reach .next().
        if (coro.status == .running) {
            gc.drop(self.heap, send);
            return error.CoroutineRunning;
        }
        assert(coro.status == .suspended or coro.status == .suspended_start);
        const at_yield = coro.status == .suspended;
        assert(at_yield or !throwing);
        const base_fp = self.fp;
        const base_top = self.locals_top;
        self.restore_frame_reg(coro) catch |err| {
            gc.drop(self.heap, send);
            return err;
        };
        coro.status = .running;
        const base = self.frames[self.fp - 1].reg_base;
        if (throwing) {
            // The suspend expression throws: into the frame's own catch, or out of it.
            if (!self.unwind_to_handler(send, base_fp)) {
                self.pending_exception = send;
                while (self.fp > base_fp) self.pop_frame();
                self.locals_top = base_top;
                coro.status = .completed;
                return error.Thrown;
            }
        } else if (at_yield) {
            // Decode the resume register from the suspend op the saved ip points just past.
            const chunk = &coro.closure.proto.chunk;
            assert(coro.ip > 0 and coro.ip <= chunk.reg_code.len);
            const suspend_op = chunk.reg_code[coro.ip - 1];
            assert(suspend_op.op == .r_yield or suspend_op.op == .r_await);
            assert(suspend_op.dst < chunk.reg_count);
            // The slot was zeroed in restore, so write's drop-old is a no-op on a fresh undef.
            self.write(base + suspend_op.dst, send);
        } else {
            gc.drop(self.heap, send); // suspended_start: no suspend expression to receive it
        }
        self.run_until(base_fp) catch |err| {
            // error.Thrown keeps pending_exception intact: the value crosses the
            // coroutine boundary to whoever resumed (a generator .next() stages it;
            // an async drive rejects its promise with it).
            while (self.fp > base_fp) self.pop_frame();
            self.locals_top = base_top;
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
        assert(self.locals_top == base_top);
        // exec_yield_reg set .suspended; a return left it .running (it has completed).
        const done = coro.status != .suspended;
        if (done) coro.status = .completed;
        const result = self.boundary_result;
        self.boundary_result = Value.undef;
        return .{ .value = result, .done = done };
    }

    // Suspends a generator frame back into its coroutine: the yielded value (reg[base+a], the
    // top temp) rides up via boundary_result, while the saved-locals window and the live temp
    // segment move into the coroutine (no dup/drop, so refcounts survive suspension). The
    // window is abandoned without pop_frame: its refs were moved out, not dropped.
    fn exec_yield_reg(self: *VmReg, frame: *RegFrame, a: u16, seg_len: u16) Error!void {
        const coro = frame.coro.?;
        assert(coro.status == .running);
        const base = frame.reg_base;
        const pc = coro.closure.proto.param_count; // the split base
        assert(coro.saved_locals.len == pc);
        assert(a >= pc); // the yielded reg is above the saved params (never a param slot)
        assert(a == pc + seg_len); // the operand temp sits exactly above the saved segment
        assert(@as(u32, a) < frame.chunk.reg_count);
        const yielded = self.reg[base + a]; // handed up (== the stack VM's sp-1), not saved
        // The frame's open try regions (handlers keyed to this frame, on top of the stack) ride
        // the suspension; a handler of an outer frame stays where it is.
        var own: u32 = 0;
        while (own < self.hp and self.handlers[self.hp - 1 - own].fp == self.fp) own += 1;
        // Allocate first: on OOM nothing has moved, so the frame unwinds cleanly.
        const saved = self.heap.gpa.alloc(Value, seg_len) catch return error.OutOfMemory;
        const saved_h = self.heap.gpa.alloc(value.SavedHandler, own) catch {
            self.heap.gpa.free(saved);
            return error.OutOfMemory;
        };
        for (saved_h, self.handlers[self.hp - own .. self.hp]) |*dst, h| {
            assert(h.fp == self.fp);
            dst.* = .{ .catch_pc = h.catch_pc, .catch_reg = h.catch_reg };
        }
        assert(coro.saved_handlers.len == 0);
        coro.saved_handlers = saved_h;
        self.hp -= own;
        @memcpy(saved, self.reg[base + pc ..][0..seg_len]);
        coro.saved_stack = saved;
        @memcpy(coro.saved_locals, self.reg[base..][0..pc]); // move the params out
        coro.ip = frame.ip;
        coro.status = .suspended;
        self.reg[base + a] = Value.undef; // R8: yielded handed up; the abandoned window skips it
        // Drop the dead temps above the operand: a sub-expression of the operand (e.g.
        // `yield f() + g()`) borrows its own operand temps and leaves them lazily freed above
        // the result. They are neither saved ([0, a)) nor yielded (a), and the resume rebuilds
        // the window fresh, so they must be dropped here or they leak across the suspension.
        const top = base + frame.chunk.reg_count;
        var dead: u32 = base + a + 1;
        while (dead < top) : (dead += 1) gc.drop(self.heap, self.reg[dead]);
        value.release_this(self.heap, &frame.this_val, &frame.this_cell);
        self.locals_top = base; // abandon the window without pop_frame (refs moved, not dropped)
        self.fp -= 1;
        self.boundary_result = yielded;
    }

    // await: register a resume of this async frame for when the awaited value settles, then
    // suspend (reusing the yield machinery) with an undef placeholder in the operand slot that
    // the resume overwrites with the settled value. await_on borrows the awaited value; on its
    // success the register's owned ref is dropped, on its failure the window unwind drops it.
    fn exec_await_reg(self: *VmReg, frame: *RegFrame, a: u16, seg_len: u16) Error!void {
        const coro = frame.coro.?;
        assert(coro.result_promise != null); // await only runs in an async frame
        assert(a >= coro.closure.proto.param_count); // the awaited reg is a temp above the params
        const base = frame.reg_base;
        const awaited = self.reg[base + a];
        try self.host.await_value(awaited, coro);
        gc.drop(self.heap, awaited);
        self.reg[base + a] = Value.undef; // the placeholder the resume replaces
        try self.exec_yield_reg(frame, a, seg_len);
    }

    // The current frame's stashed parent class, with every super() precondition
    // as a real runtime check (mirrors the stack VM's super_parent).
    fn super_parent_reg(self: *VmReg, frame: *RegFrame) Error!*Closure {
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

    // super(args) / the default constructor's forward: run the parent
    // constructor on this frame's instance at a call boundary, then unlock
    // `this`. reg[arg_base..arg_base+argc] are the args (forward mode reads the
    // arguments object in reg[arg_base] instead); dst receives undefined.
    fn exec_super_reg(
        self: *VmReg,
        frame: *RegFrame,
        arg_base: u32,
        argc: u16,
        dst: u32,
        forward: bool,
    ) Error!void {
        assert(argc <= limits.call_args_max);
        const parent = try self.super_parent_reg(frame);
        var fwd: [limits.call_args_max]Value = undefined;
        const args: []const Value = if (forward)
            fwd[0..abstract_ops.arguments_element_slice(
                &self.heap.atoms,
                self.reg[arg_base],
                &fwd,
            )]
        else
            self.reg[arg_base..][0..argc];
        frame.this_locked = false;
        const r = try self.call_with_this(Value.ref(parent), frame.this_val, args);
        // Spec: a parent constructor returning an object rebinds `this`; a
        // non-object return leaves the instance (the parent ran on it already).
        if (r.is(.object)) {
            gc.drop(self.heap, frame.this_val);
            frame.this_val = r;
        } else {
            gc.drop(self.heap, r);
        }
        value.publish_this(self.heap, frame.this_cell, frame.this_val);
        self.write(dst, Value.undef);
    }

    fn exec_class_heritage_reg(self: *VmReg, ctor_reg: u32, parent_reg: u32) Error!void {
        assert(!self.host.pending_set);
        assert(ctor_reg != parent_reg);
        abstract_ops.class_wire_heritage(self.host, self.reg[ctor_reg], self.reg[parent_reg]);
        if (self.host.pending_set) return self.raise_pending();
    }

    // The brand-checked private read reg[dst] = reg[obj].#(reg[key]): a missing
    // key on the receiver is a real TypeError, never undefined.
    fn exec_private_get_reg(self: *VmReg, dst: u32, obj_reg: u32, key_reg: u32) Error!void {
        assert(!self.host.pending_set);
        const obj = self.reg[obj_reg];
        const atom_id = abstract_ops.private_brand(self.host, obj, self.reg[key_reg]) orelse
            return self.raise_pending();
        const result = try self.get_property(obj, atom_id);
        self.write(dst, result);
    }

    // The brand-checked private store reg[obj].#(reg[key]) = reg[v]: the key
    // must already be branded on the receiver (never created here); the value
    // stays in its register as the result.
    fn exec_private_set_reg(self: *VmReg, obj_reg: u32, key_reg: u32, v_reg: u32) Error!void {
        assert(!self.host.pending_set);
        const obj = self.reg[obj_reg];
        const key = self.reg[key_reg];
        _ = abstract_ops.private_brand(self.host, obj, key) orelse
            return self.raise_pending();
        abstract_ops.set_computed(self.host, obj, key, self.reg[v_reg]);
        if (self.host.pending_set) return self.raise_pending();
    }

    // super.name: read the property one level above the frame's home object
    // (stashed on the method at definition). Absent outside a class method is
    // a real TypeError; a null prototype or never-interned name reads
    // undefined, per OrdinaryGet. Mirrors the stack VM's exec_super_get.
    fn exec_super_get_reg(self: *VmReg, frame: *RegFrame, key_reg: u32, dst: u32) Error!void {
        const clo = frame.closure orelse {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        };
        const props = clo.props orelse {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        };
        const home_v = props.get_named(&self.heap.atoms, value.home_object_key);
        if (!home_v.is(.object)) {
            self.err_message = "'super' keyword unexpected here";
            return error.TypeError;
        }
        const home = home_v.as(value.Object);
        const kp = self.heap.kind_proto;
        const proto: ?*value.Object = home.shape.proto orelse blk: {
            if (home == kp[@intFromEnum(value.Kind.object)]) break :blk null;
            break :blk value.object_prototype(self.heap, home);
        };
        const p = proto orelse {
            self.write(dst, Value.undef);
            return;
        };
        const atom_id = (try self.key_atom_lookup(self.reg[key_reg])) orelse {
            self.write(dst, Value.undef);
            return;
        };
        const result = try self.get_property(Value.ref(p), atom_id);
        self.write(dst, result);
    }

    // An async call builds a coroutine owning a fresh result promise, drives it to the first
    // await (or to completion, which resolves the promise), and delivers the promise to the
    // caller's result register. create_coroutine_reg consumes the call window like a generator
    // call. Mirrors the stack VM's call_async.
    fn call_async_reg(self: *VmReg, win: u32, argc: u16, clo: *Closure, ret_reg: u32) Error!void {
        assert(clo.proto.is_async);
        const coro = try self.create_coroutine_reg(win, argc, clo);
        errdefer gc.drop(self.heap, Value.ref(coro));
        const promise = try value.new_promise(self.heap);
        coro.result_promise = promise;
        gc.dup(Value.ref(promise));
        errdefer gc.drop(self.heap, Value.ref(promise));
        try self.drive_async_reg(coro);
        self.write(ret_reg, Value.ref(promise));
        // The coroutine is owned by its await reaction (if suspended) or has already
        // completed; drop the creation reference.
        gc.drop(self.heap, Value.ref(coro));
    }

    // Resumes a freshly-created async coroutine once: it runs to its first await (suspends, an
    // await reaction then holds it) or completes (resolve its result promise). The
    // settled/returned value is consumed. Mirrors the stack VM's drive_async.
    fn drive_async_reg(self: *VmReg, coro: *value.Coroutine) Error!void {
        const outcome = self.resume_coroutine(coro, Value.undef) catch |err| {
            if (err != error.Thrown) return err;
            // An async generator binds its parameters before anything starts, so a
            // prologue throw surfaces synchronously; an async function captures the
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

    // Invokes a callable synchronously from inside a native (e.g. a native that takes a
    // script callback). It borrows callee + args, dups them into a scratch window above the
    // active frames, runs the closure to its return at this boundary, and hands back the
    // owned result. State unwinds on error.
    pub fn call_value(self: *VmReg, callee: Value, args: []const Value) Error!Value {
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
                // A native re-entering a generator or async closure would have to return an
                // iterator or promise; this scratch-window re-entry runs the body to a boundary,
                // so it rejects such a callee with a clean error.
                if (clo.proto.is_async or clo.proto.is_generator) return error.Unimplemented;
                assert(args.len <= limits.call_args_max);
                const boundary = self.fp;
                const sb = self.locals_top;
                const scratch = 1 + @as(u32, @intCast(args.len));
                if (sb + scratch > limits.locals_total_max) return error.LocalsOverflow;
                // Borrowed to owned: dup the callee and each arg into the scratch window.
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
                    Value.undef,
                    false,
                ) catch |err| {
                    self.reclaim_window(sb, scratch); // enter blanked nothing on its error path
                    self.locals_top = sb;
                    return err;
                };
                self.run_until(boundary) catch |err| {
                    // An uncaught throw from the re-entered closure leaves pending_exception
                    // owned; render it for the host boundary (innermost render wins), then
                    // drop it so this partial unwind leaks nothing. pop_frame's trim
                    // restores hp to the segment baseline as the frames drop.
                    if (err == error.Thrown and self.err_message == null) self.set_thrown_message();
                    self.drop_pending_exception();
                    while (self.fp > boundary) self.pop_frame();
                    self.locals_top = sb; // the scratch window was blanked by enter_closure_reg
                    return err;
                };
                const result = self.boundary_result;
                self.boundary_result = Value.undef;
                self.locals_top = sb;
                return result;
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

    /// Like call_value, but enters the callee with an explicit `this` (this_val) bound into the
    /// frame's this slot: the Function.prototype.call/apply/bind and callback re-entry. It borrows
    /// callee + this_val + args and dups what it keeps, exactly as call_value does; the result is
    /// owned. A callable object (a bound function) is invoked with the object as `this` (so it
    /// reads its own slots), this_val ignored; a native receives this_val as its `this`. An
    /// uncaught throw keeps its value: a closure's rides up in pending_exception, a native's is
    /// drained from the host channel into it, so the caller (a dispatch loop, or the host bridging
    /// it back onto the native channel) rethrows the real value.
    pub fn call_with_this(
        self: *VmReg,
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
                if (clo.proto.is_async or clo.proto.is_generator) return self.call_suspendable(clo, args);
                assert(args.len <= limits.call_args_max);
                const boundary = self.fp;
                const sb = self.locals_top;
                const scratch = 1 + @as(u32, @intCast(args.len));
                if (sb + scratch > limits.locals_total_max) return error.LocalsOverflow;
                gc.dup(Value.ref(clo));
                self.reg[sb] = Value.ref(clo);
                for (args, 0..) |a, k| {
                    gc.dup(a);
                    self.reg[sb + 1 + k] = a;
                }
                self.locals_top += scratch;
                gc.dup(this_val); // the frame's this slot owns its own ref
                self.enter_closure_reg(
                    sb,
                    @intCast(args.len),
                    Value.ref(clo),
                    self.reg[sb + 1 ..][0..args.len],
                    sentinel_return,
                    this_val,
                    false,
                ) catch |err| {
                    self.reclaim_window(sb, scratch); // enter blanked nothing on its error path
                    self.locals_top = sb;
                    gc.drop(self.heap, this_val); // the frame never took it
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
    // exactly as a script call starts it, in a scratch window above the active frames, its
    // iterator or promise the result. As with a method call, `this` doesn't ride into the
    // suspendable frame. Borrows clo + args; the result is owned.
    fn call_suspendable(self: *VmReg, clo: *Closure, args: []const Value) Error!Value {
        assert(clo.proto.is_async or clo.proto.is_generator);
        assert(args.len <= limits.call_args_max);
        const sb = self.locals_top;
        const scratch = 2 + @as(u32, @intCast(args.len)); // callee, args, result
        if (sb + scratch > limits.locals_total_max) return error.LocalsOverflow;
        gc.dup(Value.ref(clo));
        self.reg[sb] = Value.ref(clo);
        for (args, 0..) |a, k| {
            gc.dup(a);
            self.reg[sb + 1 + k] = a;
        }
        const ret = sb + scratch - 1;
        self.reg[ret] = Value.undef;
        self.locals_top += scratch;
        defer self.locals_top = sb;
        const argc: u16 = @intCast(args.len);
        if (clo.proto.is_async) {
            self.call_async_reg(sb, argc, clo, ret) catch |err| {
                self.reclaim_window(sb, scratch);
                return err;
            };
        } else {
            const coro = self.create_coroutine_reg(sb, argc, clo) catch |err| {
                self.reclaim_window(sb, scratch);
                return err;
            };
            self.reg[ret] = Value.ref(coro);
        }
        const result = self.reg[ret];
        self.reg[ret] = Value.undef;
        return result;
    }

    // ECMAScript OrdinaryToPrimitive: coerce `v` to a primitive, invoking the object's user
    // valueOf/toString. A non-object is returned unchanged (dup'd, so the result is owned on every
    // path). For an object, `hint` orders the probe (number: valueOf then toString; string the
    // reverse); the first callable method whose result is a primitive wins. Neither yielding a
    // primitive raises a TypeError. A method that throws propagates with the thrown value intact
    // (the re-entry preserves it). The returned primitive is owned by the caller.
    pub noinline fn to_primitive(self: *VmReg, v: Value, hint: value.ToPrimitiveHint) Error!Value {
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
    pub noinline fn ordinary_to_primitive(self: *VmReg, v: Value, hint: value.ToPrimitiveHint) Error!Value {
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
    fn to_num(self: *VmReg, v: Value) Error!f64 {
        if (v.is(.symbol)) return self.symbol_error("number");
        return value.to_number(v);
    }

    // A Symbol met by a numeric or string conversion (ToNumber, ToString): the TypeError.
    noinline fn symbol_error(self: *VmReg, comptime to: []const u8) Error {
        self.err_message = "Cannot convert a Symbol value to a " ++ to;
        return error.TypeError;
    }

    inline fn order_op(self: *VmReg, va: Value, vb: Value, comptime op: Cmp) Error!Value {
        const result = if (try self.order_prim(va, vb)) |order| switch (op) {
            .lt => order == .lt,
            .gt => order == .gt,
            .le => order != .gt,
            .ge => order != .lt,
        } else false;
        return Value.from_bool(result);
    }

    // A relational op over two primitives: unordered (a NaN) is false, but a Symbol operand
    // cannot convert (ToNumeric), so it is the TypeError, checked only on that cold path.
    inline fn order_prim(self: *VmReg, a: Value, b: Value) Error!?std.math.Order {
        if (value.compare(a, b)) |order| return order;
        if (a.is(.symbol) or b.is(.symbol)) return self.symbol_error("number");
        return null;
    }

    // Call an object's @@toPrimitive method with the hint's name; a non-callable method or an
    // object result is the TypeError. The returned primitive is owned.
    noinline fn call_to_primitive(self: *VmReg, method: Value, v: Value, hint: value.ToPrimitiveHint) Error!Value {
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

    // The cold `+` path: ToPrimitive(default) any object operand, then the ECMAScript Addition:
    // if either coerced operand is a string concatenate, else add numerically. `va`/`vb` are
    // borrowed register reads; each ToPrimitive result is owned and dropped here. The result is
    // owned (a fresh concat String or a number immediate).
    noinline fn r_add_slow(self: *VmReg, va: Value, vb: Value) Error!Value {
        const pa = try self.to_primitive(va, .default);
        defer gc.drop(self.heap, pa);
        const pb = try self.to_primitive(vb, .default);
        defer gc.drop(self.heap, pb);
        if (pa.is(.string) or pb.is(.string)) {
            if (pa.is(.symbol) or pb.is(.symbol)) return self.symbol_error("string");
            return self.add_concat(pa, pb);
        }
        return Value.num(try self.to_num(pa) + try self.to_num(pb));
    }

    // A pair of ToNumber'd operands after ToPrimitive(number): the shared coercion the numeric
    // operators (arith/exp) drive when an operand is an object. Each ToPrimitive result is owned
    // and dropped before the numbers are returned.
    const Nums2 = struct { a: f64, b: f64 };
    noinline fn coerce_nums(self: *VmReg, va: Value, vb: Value) Error!Nums2 {
        const pa = try self.to_primitive(va, .number);
        defer gc.drop(self.heap, pa);
        const pb = try self.to_primitive(vb, .number);
        defer gc.drop(self.heap, pb);
        return .{ .a = try self.to_num(pa), .b = try self.to_num(pb) };
    }

    // The numeric binary operators (sub/mul/div/mod/exp). Both operands coerce to a number -
    // ToPrimitive(number) an object operand first - then the op computes. Kept out-of-line (the
    // register dispatch arm is a single write) so its object branch never bloats the hot loop.
    const ArithKind = enum { sub, mul, div, mod, exp };
    noinline fn r_arith(self: *VmReg, va: Value, vb: Value, comptime op: ArithKind) Error!Value {
        const nums = if (!value.is_primitive(va) or !value.is_primitive(vb))
            try self.coerce_nums(va, vb)
        else
            Nums2{ .a = try self.to_num(va), .b = try self.to_num(vb) };
        return Value.num(switch (op) {
            .sub => nums.a - nums.b,
            .mul => nums.a * nums.b,
            .div => nums.a / nums.b, // IEEE: x/0 is +/-Infinity, 0/0 is NaN
            // JS `%` is the truncated remainder; the zero divisor is guarded to NaN so no
            // build traps on @rem (matches the stack VM's exec_arith).
            .mod => if (nums.b == 0) std.math.nan(f64) else @rem(nums.a, nums.b),
            .exp => std.math.pow(f64, nums.a, nums.b), // IEEE pow
        });
    }

    noinline fn r_bitwise(self: *VmReg, va: Value, vb: Value, op: ROp) Error!Value {
        const nums = if (!value.is_primitive(va) or !value.is_primitive(vb))
            try self.coerce_nums(va, vb)
        else
            Nums2{ .a = try self.to_num(va), .b = try self.to_num(vb) };
        const av = Value.num(nums.a);
        const bv = Value.num(nums.b);
        const result = switch (op) {
            .r_bit_or => @as(f64, @floatFromInt(value.bit_or(av, bv))),
            .r_bit_xor => @as(f64, @floatFromInt(value.bit_xor(av, bv))),
            .r_bit_and => @as(f64, @floatFromInt(value.bit_and(av, bv))),
            .r_shl => @as(f64, @floatFromInt(value.shift_left(av, bv))),
            .r_shr => @as(f64, @floatFromInt(value.shift_right(av, bv))),
            .r_ushr => @as(f64, @floatFromInt(value.shift_right_unsigned(av, bv))),
            else => unreachable,
        };
        return Value.num(result);
    }

    noinline fn r_bit_not_value(self: *VmReg, va: Value) Error!Value {
        const n = if (!value.is_primitive(va)) blk: {
            const pa = try self.to_primitive(va, .number);
            defer gc.drop(self.heap, pa);
            break :blk value.to_int32(Value.num(try self.to_num(pa)));
        } else value.to_int32(Value.num(try self.to_num(va)));
        return Value.num(@floatFromInt(~n));
    }

    // Unary `-`: ToPrimitive(number) an object operand, then negate. Out-of-line like r_arith.
    noinline fn r_neg_value(self: *VmReg, va: Value) Error!Value {
        if (!value.is_primitive(va)) {
            const pa = try self.to_primitive(va, .number);
            defer gc.drop(self.heap, pa);
            return Value.num(-try self.to_num(pa));
        }
        return Value.num(-try self.to_num(va));
    }

    // `< > <= >=` for the non-hot relational ops (gt/le/ge): ToPrimitive(number) an object operand
    // before the shared ordering. Out-of-line so the dispatch arm stays a single write. r_lt keeps
    // its primitive fast path inline (it is the benchmarked relational op) and calls r_order_slow.
    noinline fn r_order(self: *VmReg, va: Value, vb: Value, comptime op: Cmp) Error!Value {
        if (!value.is_primitive(va) or !value.is_primitive(vb)) {
            return self.r_order_slow(va, vb, op);
        }
        return self.order_op(va, vb, op);
    }

    // The cold relational path (`< > <= >=` with an object operand): ToPrimitive(number) both
    // (a re-entrant call) before the shared string-or-number ordering. The primitive fast path
    // stays inline in r_lt's dispatch arm as a direct order_op call (fallible only on a Symbol,
    // its cold unordered path).
    noinline fn r_order_slow(self: *VmReg, va: Value, vb: Value, comptime op: Cmp) Error!Value {
        const pa = try self.to_primitive(va, .number);
        defer gc.drop(self.heap, pa);
        const pb = try self.to_primitive(vb, .number);
        defer gc.drop(self.heap, pb);
        return self.order_op(pa, pb, op);
    }

    // `==` / `!=` coercion: an object-vs-primitive pair ToPrimitive(default)s the object then
    // compares the primitives; object-vs-object stays reference identity and primitive-vs-
    // primitive uses the shared helper. Mirrors the stack VM's abstract_equal_coerced.
    noinline fn abstract_equal_coerced(self: *VmReg, a: Value, b: Value) Error!bool {
        // Scratch for the key / string / coercion text: garbage once this returns.
        const scratch_mark = self.host.scratch_mark();
        defer self.host.scratch_trim(scratch_mark, self.err_message);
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

    // Drop the destination's prior occupant, then store the fresh-owned result (R2).
    // Operands were already read by the caller (read-before-drop, R3), so a dst that aliases
    // a source is safe. `dst` is an absolute register-file index inside an active window.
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
    // owned reference. A warm site dups the cached pooled String (no pool hash); a cold site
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

    // A use of a let/const before its declaration's line ran (its TDZ).
    noinline fn tdz_error(self: *VmReg, chunk: *const bc.Chunk, name_index: u16) Error {
        const name = self.const_name(chunk, name_index);
        self.err_message = std.fmt.allocPrint(
            self.arena,
            "Cannot access '{s}' before initialization",
            .{name},
        ) catch null;
        return error.ReferenceError;
    }

    // The value of global name-constant `name_index`, as an owned (dup'd) reference. The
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

    // `typeof x` on an unresolved global: the binding's value (dup'd, R4), or undefined when
    // no global of that name exists - unlike load_global, an unbound name never throws. A miss
    // leaves the IC unresolved so a later definition still binds.
    fn load_global_or_undef(self: *VmReg, chunk: *const bc.Chunk, name_index: u16) Value {
        assert(name_index < chunk.global_ic.len);
        var slot = chunk.global_ic[name_index];
        if (slot == bc.global_ic_unresolved) {
            const name = self.const_name(chunk, name_index);
            slot = self.globals.slot(name) orelse return Value.undef;
            chunk.global_ic[name_index] = slot;
        }
        const v = self.globals.at(slot);
        gc.dup(v); // R4: the registry keeps its ref; the register copy needs its own
        return v;
    }

    // Concatenate two values as strings, returning a fresh owned heap String. The result is
    // built in the scratch arena then copied onto the heap, so it outlives the arena reset (a
    // global or array may keep it). Mirrors the stack VM's exec_add_concat.
    fn add_concat(self: *VmReg, a: Value, b: Value) Error!Value {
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
        return Value.ref(s);
    }

    fn is_length(self: *const VmReg, atom: u32) bool {
        if (value.is_symbol_key(atom)) return false;
        return std.mem.eql(u8, self.heap.atoms.name(atom), "length");
    }

    fn array_length_value(self: *VmReg, v: Value) Error!usize {
        // A Symbol's TypeError or a throwing valueOf is staged on the host: raise that one value
        // (returning the bare error would make a second TypeError, or a catch would see
        // undefined).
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

    fn is_named(self: *const VmReg, atom: u32, name: []const u8) bool {
        if (value.is_symbol_key(atom)) return false;
        return std.mem.eql(u8, self.heap.atoms.name(atom), name);
    }

    fn kind_proto(self: *const VmReg, k: value.Kind) ?*value.Object {
        return self.heap.kind_proto[@intFromEnum(k)];
    }

    const ProtoHit = value.ProtoHit;

    // HasProperty on a function, promise, generator or other built-in object kind: an own key
    // (its props), a function's own prototype, length and name, then its kind's prototype chain.
    fn kind_has_property(self: *VmReg, obj: Value, atom: u32) bool {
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
    fn proto_lookup(self: *const VmReg, k: value.Kind, atom: u32) ?ProtoHit {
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

    // An accessor property read: invoke `acc`'s getter with `receiver` as `this`, returning the
    // owned result, or undefined when there is no getter (sloppy). A re-entry that throws
    // propagates. The getter is borrowed - call_with_this dups it before any re-entry, the same
    // contract to_primitive relies on. Byte-identical with the stack VM's accessor_get.
    fn accessor_get(self: *VmReg, acc: *value.Accessor, receiver: Value) Error!Value {
        if (!value.is_callable(acc.get, &self.heap.atoms)) return Value.undef;
        // A getter that throws propagates its value: the property read behaves as if it threw.
        return self.call_with_this(acc.get, receiver, &.{});
    }

    // An accessor property write: invoke `acc`'s setter with `receiver` as `this` and `v` as the
    // sole argument; a missing setter is a sloppy no-op. `v` is borrowed (call_with_this dups it);
    // the setter's return value is discarded. A re-entry that throws propagates.
    fn accessor_set(self: *VmReg, acc: *value.Accessor, receiver: Value, v: Value) Error!void {
        if (!value.is_callable(acc.set, &self.heap.atoms)) return; // no setter: silent no-op
        const r = try self.call_with_this(acc.set, receiver, &.{v});
        gc.drop(self.heap, r);
    }

    // Resolve a proto-chain hit to the owned property value: a data slot is borrow-dup'd; an
    // accessor slot dispatches its getter with `receiver` (the original access target) as `this`.
    pub fn proto_get(self: *VmReg, hit: ProtoHit, receiver: Value) Error!Value {
        if (hit.flags & value.attr_accessor != 0) {
            return self.accessor_get(hit.holder.slots[hit.slot].as(value.Accessor), receiver);
        }
        return dup_value(hit.holder.slots[hit.slot]);
    }

    // obj[key]: an array/string integer index reads the element/character directly; any other
    // key reads the property named ToString(key) (obj[k] is obj.k for a non-index key). Returns
    // an owned value. A null/undefined obj is a TypeError. The object is borrowed.
    fn get_index_value(self: *VmReg, obj: Value, key: Value) Error!Value {
        if (obj.is(.nul) or obj.is(.undef)) {
            self.err_message = "cannot read index of null or undefined";
            return error.TypeError;
        }
        if (obj.is(.array)) {
            if (value.to_array_index(key)) |idx| {
                const items = obj.as(value.Array).items;
                if (idx < items.len) return dup_value(items[idx]);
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

    // OrdinaryGet for a computed key (no inline cache): mirrors get_prop_value's per-kind
    // resolution and returns an owned value.
    pub fn get_property(self: *VmReg, obj: Value, atom: u32) Error!Value {
        switch (obj.kind()) {
            .object => {
                const o = obj.as(value.Object);
                if (o.shape.find_slot_flags(atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_get(o.slots[sf.slot].as(value.Accessor), obj);
                    return dup_value(o.slots[sf.slot]);
                }
                if (value.object_proto_lookup(self.heap, o, atom)) |hit| {
                    const slot = hit.holder.slots[hit.slot];
                    if (hit.flags & value.attr_accessor != 0) {
                        return self.accessor_get(slot.as(value.Accessor), obj);
                    }
                    return dup_value(slot);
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
                        return dup_value(props.slots[sf.slot]);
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
                    return dup_value(props.slots[sf.slot]);
                };
                if (self.proto_lookup(.promise, atom)) |hit| {
                    return dup_value(hit.holder.slots[hit.slot]);
                }
                return Value.undef;
            },
            .coroutine => {
                if (value.side_props_peek(obj)) |props| if (props.shape.find_slot_flags(atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                    return dup_value(props.slots[sf.slot]);
                };
                if (self.proto_lookup(.coroutine, atom)) |hit| {
                    return dup_value(hit.holder.slots[hit.slot]);
                }
                return Value.undef;
            },
            .closure => {
                const clo = obj.as(value.Closure);
                if (self.is_named(atom, "prototype")) {
                    const p = try value.closure_prototype(self.heap, clo);
                    return dup_value(Value.ref(p));
                }
                if (clo.props) |props| {
                    if (props.shape.find_slot_flags(atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0)
                            return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                        return dup_value(props.slots[sf.slot]);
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
                    if (self.heap.native_prop_present(obj.as_native(), .name)) {
                        const meta = self.heap.native_metadata(obj.as_native());
                        const name = if (meta) |m| m.name else "";
                        return Value.ref(try value.new_string(self.heap, name));
                    }
                }
                if (self.is_length(atom)) {
                    if (self.heap.native_override(obj.as_native(), .length)) |own| {
                        gc.dup(own.value);
                        return own.value;
                    }
                    if (self.heap.native_prop_present(obj.as_native(), .length)) {
                        const meta = self.heap.native_metadata(obj.as_native());
                        return Value.num(if (meta) |m| m.length else 0);
                    }
                }
                if (self.is_named(atom, "prototype")) return Value.undef;
                if (self.proto_lookup(.native, atom)) |hit| return self.proto_get(hit, obj);
                return Value.undef;
            },
            else => return Value.undef,
        }
    }

    // OrdinaryGet of `obj`'s property at site `b`, returned as an owned (dup'd) reference: own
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
                    // Re-derive the holder from the receiver (its own proto, else the
                    // intrinsic), never from kind_proto directly: the holder is
                    // receiver-specific once objects carry per-object prototypes.
                    if (o.shape.proto orelse self.kind_proto(.object)) |h| {
                        if (h.shape.id == ic.holder_id) {
                            assert(ic.holder_slot < h.slots.len);
                            return dup_value(h.slots[ic.holder_slot]);
                        }
                    }
                }
                // An accessor slot dispatches its getter and is never warmed into the data IC.
                if (o.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0) {
                        return self.accessor_get(o.slots[sf.slot].as(value.Accessor), obj);
                    }
                    ic.warm_own(sid, sf.slot);
                    return dup_value(o.slots[sf.slot]);
                }
                if (value.object_proto_lookup(self.heap, o, ic.atom)) |hit| {
                    // An inherited accessor dispatches its getter; never cached as a data read.
                    if (hit.flags & value.attr_accessor != 0) {
                        const acc = hit.holder.slots[hit.slot].as(value.Accessor);
                        return self.accessor_get(acc, obj);
                    }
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
                if (obj.as(value.Array).props) |props| {
                    if (props.shape.find_slot_flags(ic.atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0) {
                            const acc = props.slots[sf.slot].as(value.Accessor);
                            return self.accessor_get(acc, obj);
                        }
                        return dup_value(props.slots[sf.slot]);
                    }
                }
                if (self.proto_lookup(.array, ic.atom)) |hit| {
                    return self.proto_get(hit, obj);
                }
                return Value.undef;
            },
            .string => {
                if (self.is_length(ic.atom)) {
                    return Value.num(@floatFromInt(obj.as(value.String).bytes.len));
                }
                if (self.proto_lookup(.string, ic.atom)) |hit| {
                    return self.proto_get(hit, obj);
                }
                return Value.undef;
            },
            // A primitive number resolves methods through its kind prototype (Number.prototype);
            // a missing property reads undefined - only null/undefined receivers are a TypeError.
            .number => {
                if (self.proto_lookup(.number, ic.atom)) |hit| {
                    return self.proto_get(hit, obj);
                }
                return Value.undef;
            },
            // A primitive boolean resolves methods through its kind prototype, like a number.
            .boolean => {
                if (self.proto_lookup(.boolean, ic.atom)) |hit| {
                    return self.proto_get(hit, obj);
                }
                return Value.undef;
            },
            // A primitive symbol resolves methods through its kind prototype (Symbol.prototype),
            // like a number; a missing property reads undefined.
            .symbol => {
                if (self.proto_lookup(.symbol, ic.atom)) |hit| {
                    return self.proto_get(hit, obj);
                }
                return Value.undef;
            },
            // A promise resolves then/catch/finally through its kind prototype (Promise.prototype),
            // like the other non-object kinds; a missing property reads undefined.
            .promise => {
                if (value.side_props_peek(obj)) |props| if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                    return dup_value(props.slots[sf.slot]);
                };
                if (self.proto_lookup(.promise, ic.atom)) |hit| {
                    return dup_value(hit.holder.slots[hit.slot]);
                }
                return Value.undef;
            },
            // A generator object resolves next/return/throw the same way, through
            // its kind prototype.
            .coroutine => {
                if (value.side_props_peek(obj)) |props| if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                    return dup_value(props.slots[sf.slot]);
                };
                if (self.proto_lookup(.coroutine, ic.atom)) |hit| {
                    return dup_value(hit.holder.slots[hit.slot]);
                }
                return Value.undef;
            },
            // A function reads `prototype` (auto-vivified) or one of its own statics; an
            // absent static is undefined. The result is borrowed from the closure's props,
            // so dup_value hands back an owned copy. An accessor static dispatches.
            .closure => {
                const clo = obj.as(Closure);
                if (self.is_named(ic.atom, "prototype")) {
                    return dup_value(Value.ref(try value.closure_prototype(self.heap, clo)));
                }
                if (clo.props) |props| {
                    if (props.shape.find_slot_flags(ic.atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0) {
                            return self.accessor_get(props.slots[sf.slot].as(value.Accessor), obj);
                        }
                        return dup_value(props.slots[sf.slot]);
                    }
                }
                // The function's own length and name, then Function.prototype (call/apply/bind).
                if (clo.props == null) {
                    if (self.is_length(ic.atom)) return Value.num(@floatFromInt(clo.proto.length));
                    if (self.is_named(ic.atom, "name")) return Value.ref(try value.new_string(self.heap, clo.proto.name));
                }
                if (self.proto_lookup(.closure, ic.atom)) |hit| {
                    return self.proto_get(hit, obj);
                }
                return Value.undef;
            },
            // A native function resolves call/apply/bind/toString through Function.prototype
            // (kind_proto[.native], the same intrinsic a closure uses). A native carries no
            // per-native storage, so the intrinsic own-ish props get minimal answers:
            // name is "", length is 0, and prototype is undefined (a bare native is
            // not a constructor with its own prototype). Everything else falls through.
            .native => {
                if (self.is_named(ic.atom, "name")) {
                    if (self.heap.native_override(obj.as_native(), .name)) |own| {
                        gc.dup(own.value);
                        return own.value;
                    }
                    if (self.heap.native_prop_present(obj.as_native(), .name)) {
                        const meta = self.heap.native_metadata(obj.as_native());
                        const name = if (meta) |m| m.name else "";
                        return Value.ref(try value.new_string(self.heap, name));
                    }
                }
                if (self.is_length(ic.atom)) {
                    if (self.heap.native_override(obj.as_native(), .length)) |own| {
                        gc.dup(own.value);
                        return own.value;
                    }
                    if (self.heap.native_prop_present(obj.as_native(), .length)) {
                        const meta = self.heap.native_metadata(obj.as_native());
                        return Value.num(if (meta) |m| m.length else 0);
                    }
                }
                if (self.is_named(ic.atom, "prototype")) return Value.undef;
                if (self.proto_lookup(.native, ic.atom)) |hit| {
                    return self.proto_get(hit, obj);
                }
                return Value.undef;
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

    // `obj[prop_ic[site].atom] = v`. The value stays owned by its register, so a slot store
    // dups it in. The N-way own-write hit overwrites in place; a miss transitions the shape
    // (or overwrites) and warms the result. A non-object is a TypeError. Mirrors exec_set_prop.
    fn set_prop(self: *VmReg, chunk: *const bc.Chunk, obj: Value, v: Value, site: u16) Error!void {
        assert(site < chunk.prop_ic.len);
        const ic = &chunk.prop_ic[site];
        if (!obj.is(.object)) {
            if (obj.is(.array)) {
                const arr = obj.as(value.Array);
                if (self.is_length(ic.atom)) {
                    const n = try self.array_length_value(v);
                    if (!value.array_length_writable(arr, n)) return; // sloppy: dropped
                    try value.resize_array(self.heap, arr, n);
                    return;
                }
                if (arr.props) |props| {
                    if (props.shape.find_slot_flags(ic.atom)) |sf| {
                        if (sf.flags & value.attr_accessor != 0) {
                            return self.accessor_set(
                                props.slots[sf.slot].as(value.Accessor),
                                obj,
                                v,
                            );
                        }
                        if (sf.flags & value.attr_writable == 0) return; // sloppy: dropped
                    } else if (!props.extensible) {
                        return; // sloppy: no new key on a non-extensible array
                    } else if (self.proto_lookup(.array, ic.atom)) |hit| {
                        if (hit.flags & value.attr_accessor != 0) {
                            return self.accessor_set(
                                hit.holder.slots[hit.slot].as(value.Accessor),
                                obj,
                                v,
                            );
                        }
                        if (hit.flags & value.attr_writable == 0) return;
                    }
                    gc.dup(v);
                    props.set(self.heap, ic.atom, v) catch |e| {
                        gc.drop(self.heap, v);
                        return e;
                    };
                    return;
                }
                if (self.proto_lookup(.array, ic.atom)) |hit| {
                    if (hit.flags & value.attr_accessor != 0) {
                        return self.accessor_set(
                            hit.holder.slots[hit.slot].as(value.Accessor),
                            obj,
                            v,
                        );
                    }
                    if (hit.flags & value.attr_writable == 0) return;
                }
                if (arr.integrity != .none) return; // sloppy: no new key on a non-extensible array
                const props = try value.array_props(self.heap, arr);
                gc.dup(v);
                props.set(self.heap, ic.atom, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                return;
            }
            // A function takes its own statics: store into the closure's props. The value
            // stays owned by its register, so dup it in (the register VM's ownership rule,
            // as on the own-key path below).
            if (obj.is(.closure)) {
                const props = try value.closure_props(self.heap, obj.as(Closure));
                // An accessor static dispatches its setter rather than overwriting the cell.
                if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0) {
                        return self.accessor_set(props.slots[sf.slot].as(value.Accessor), obj, v);
                    }
                    if (sf.flags & value.attr_writable == 0) return; // sloppy: a read-only static stays
                } else if (self.is_length(ic.atom) or self.is_named(ic.atom, "name")) {
                    // Deleted, the function's length and name still inherit a read-only one from
                    // Function.prototype: a sloppy write drops.
                    return;
                } else if (!props.extensible) {
                    return; // sloppy: no new key on a non-extensible function
                }
                gc.dup(v);
                props.set(self.heap, ic.atom, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                return;
            }
            if (obj.is(.native)) {
                const name = self.heap.atoms.name(ic.atom);
                if (gc.Heap.native_prop_from_name(name)) |prop| {
                    if (self.heap.native_override(obj.as_native(), prop)) |own| {
                        if (own.flags & value.attr_writable != 0) {
                            try self.heap.set_native_override(
                                obj.as_native(),
                                prop,
                                v,
                                own.flags,
                            );
                        }
                        return;
                    }
                    if (self.heap.native_prop_present(obj.as_native(), prop)) return;
                    try self.heap.set_native_override(
                        obj.as_native(),
                        prop,
                        v,
                        value.attr_default,
                    );
                    return;
                }
            }
            // A promise or generator object keeps its own named keys in a side object.
            if (obj.is(.promise) or obj.is(.coroutine)) {
                const props = (try value.side_props(self.heap, obj)).?;
                if (props.shape.find_slot_flags(ic.atom)) |sf| {
                    if (sf.flags & value.attr_accessor != 0)
                        return self.accessor_set(props.slots[sf.slot].as(value.Accessor), obj, v);
                    if (sf.flags & value.attr_writable == 0) return;
                } else if (!props.extensible) return;
                gc.dup(v);
                props.set(self.heap, ic.atom, v) catch |e| {
                    gc.drop(self.heap, v);
                    return e;
                };
                return;
            }
            // A primitive's property write (sloppy) lands on a throwaway wrapper: an inherited
            // setter runs with the primitive as this, anything else is dropped. null and
            // undefined have no wrapper: the TypeError.
            if (is_wrappable(obj)) {
                if (self.proto_lookup(obj.kind(), ic.atom)) |hit| {
                    if (hit.flags & value.attr_accessor != 0)
                        return self.accessor_set(hit.holder.slots[hit.slot].as(value.Accessor), obj, v);
                }
                return;
            }
            self.err_message = std.fmt.allocPrint(
                self.arena,
                "cannot set '{s}' of {s}",
                .{ value.key_display_name(self.heap, ic.atom), obj.type_name() },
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
        // IC miss: one find_slot_flags walk resolves the key and its attributes. An existing key
        // overwrites in place when writable, else the assignment is a silent no-op (sloppy-mode;
        // a strict-mode TypeError is out of subset). Only a writable slot is warmed, so the
        // own-write IC hit above (which writes blind) can only ever cache a writable slot.
        if (o.shape.find_slot_flags(ic.atom)) |sf| {
            // An own accessor dispatches its setter (or is a no-op without one); never warmed.
            if (sf.flags & value.attr_accessor != 0) {
                return self.accessor_set(o.slots[sf.slot].as(value.Accessor), obj, v);
            }
            if (sf.flags & value.attr_writable == 0) return; // non-writable data key: no-op
            assert(sf.slot < o.slots.len);
            const old = o.slots[sf.slot];
            gc.dup(v); // the object slot owns its own ref; v stays in the register
            o.slots[sf.slot] = v;
            gc.drop(self.heap, old);
            ic.warm_own(o.shape.id, sf.slot);
            return;
        }
        // An own miss consults the prototype chain for an inherited accessor: a setter is invoked
        // (receiver = o), a setter-less accessor is a no-op. A non-accessor proto hit falls through
        // to define an own (shadowing) data key. This proto walk runs only on the cold new-key
        // path - a warmed own-write hits the IC fast path above and never reaches here.
        if (value.object_proto_lookup(self.heap, o, ic.atom)) |hit| {
            if (hit.flags & value.attr_accessor != 0) {
                return self.accessor_set(hit.holder.slots[hit.slot].as(value.Accessor), obj, v);
            }
            // A non-writable inherited data property blocks the set (no shadow); a writable one
            // falls through to a fresh own (shadowing) key per OrdinarySetWithOwnDescriptor.
            if (hit.flags & value.attr_writable == 0) return;
        }
        // A new key on a non-extensible object is a silent no-op; v stays owned by its register.
        if (!o.extensible) return;
        gc.dup(v); // dup before set takes the ref; drop it back on the error path
        o.set(self.heap, ic.atom, v) catch |e| {
            gc.drop(self.heap, v);
            return e;
        };
        if (o.shape.find_slot(ic.atom)) |slot| ic.warm_own(o.shape.id, slot);
    }
};

// Ordering for `< > <= >=`. value.compare orders two strings lexicographically, else coerces
// both via ToNumber and orders numerically; a NaN operand yields null, which reads as false
// (matching the stack VM's exec_compare).
const Cmp = enum { lt, gt, le, ge };

// A primitive a property write wraps (sloppy ToObject): a string, number, boolean or symbol.
fn is_wrappable(v: Value) bool {
    return switch (v.kind()) {
        .string, .number, .boolean, .symbol => true,
        else => false,
    };
}

// Increment a borrowed value's refcount and hand it back as an owned reference - the
// borrow-result helper for the IC reads (R4): the source slot keeps its ref, the returned
// copy carries its own.
fn dup_value(v: Value) Value {
    gc.dup(v);
    return v;
}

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
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expectEqual(@as(f64, 5), r.as_number());
    // Leak check: a numeric run touches no GC object, so the heap stays empty.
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
        var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
        no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
        var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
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
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .arena = fba.allocator(), .entry_chunk = &chunk };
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
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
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
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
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
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expectEqual(@as(f64, 42), r.as_number());
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: overwriting a string-valued property frees the old string exactly once (R2)" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    // o.x = "hi"; o.x = "bye"; o.x  - the strings are built by concat (r_add), so they are
    // fresh heap Strings (off the literal pool), owned only through the object slot. The
    // overwrite's drop-old (R2) must free the old "hi" exactly once: a double-drop trips
    // ReleaseSafe's ref_count assert, a missed drop shows up as a leak at deinit.
    const k = try heap.atoms.intern(heap.gpa, "x");
    var prop_ic = [_]bc.PropCache{.{ .atom = k }};
    const consts = [_]bc.Constant{
        .{ .bytes = "h" }, .{ .bytes = "i" }, .{ .bytes = "by" }, .{ .bytes = "e" },
    };
    var string_ic = [_]?*value.String{ null, null, null, null };
    const code = [_]RInst{
        .{ .op = .r_make_string, .dst = 1, .a = 0 }, // reg1 = "h"
        .{ .op = .r_make_string, .dst = 2, .a = 1 }, // reg2 = "i"
        .{ .op = .r_add, .dst = 1, .a = 1, .b = 2 }, // reg1 = "hi" (fresh heap String)
        .{ .op = .r_make_object, .dst = 0, .a = 1 }, // reg0 = {} presized 1
        .{ .op = .r_init_prop, .dst = 0, .a = 1, .b = 0 }, // o.x = "hi"
        .{ .op = .r_make_string, .dst = 1, .a = 2 }, // reg1 = "by"
        .{ .op = .r_make_string, .dst = 2, .a = 3 }, // reg2 = "e"
        .{ .op = .r_add, .dst = 1, .a = 1, .b = 2 }, // reg1 = "bye"
        .{ .op = .r_set_prop, .dst = 0, .a = 1, .b = 0 }, // o.x = "bye"; old "hi" freed once
        .{ .op = .r_get_prop, .dst = 2, .a = 0, .b = 0 }, // reg2 = o.x
        .{ .op = .r_halt, .a = 2 },
    };
    var chunk = reg_chunk(&code, &consts, 3);
    chunk.prop_ic = &prop_ic;
    chunk.string_ic = &string_ic;
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .arena = fba.allocator(), .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expect(r.is(.string));
    try testing.expectEqualStrings("bye", r.as(value.String).bytes);
    gc.drop(&heap, r); // drop the completion; the object was freed at the frame unwind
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
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expectEqual(@as(f64, 11), r.as_number());
    // The closure was created, called, and dropped at the entry unwind (program is null).
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: a thrown GC value survives the window unwind and reaches the catch (leak-free)" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // try { throw {} } catch (e) { e } - reg0 is the catch slot (a pinned local), reg1 the temp
    // holding the thrown object. r_throw dups the object so it survives pop_frame freeing reg1,
    // then the unwind writes it into reg0; r_halt delivers reg0 as the completion. A missed dup
    // would free the object under the catch (a ReleaseSafe trap); a missed drop would leak.
    const code = [_]RInst{
        .{ .op = .r_push_handler, .dst = 0, .a = 3 }, // open a try region, catch_reg=0, catch_pc=3
        .{ .op = .r_make_object, .dst = 1, .a = 0 }, // reg1 = {} (a GC value, owned)
        .{ .op = .r_throw, .a = 1 }, // throw reg1
        .{ .op = .r_halt, .a = 0 }, // catch_pc: completion = reg0 (the caught object)
    };
    var chunk = reg_chunk(&code, &.{}, 2);
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expect(r.is(.object)); // the thrown object reached the catch
    try testing.expectEqual(@as(u32, 0), vr.hp); // the handler was consumed by the throw
    gc.drop(&heap, r); // drop the completion; the heap returns to baseline
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: a return through a try region trims the handler so the return is not caught" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // try { halt 5 } catch (e) { halt 9 } - r_halt unwinds the (only) frame; pop_frame must trim
    // the still-open handler so a later throw could not jump into the dead frame. Here the halt
    // must not be diverted to the catch: the completion is 5, and hp returns to 0.
    const consts = [_]bc.Constant{ .{ .number = 5 }, .{ .number = 9 } };
    const code = [_]RInst{
        .{ .op = .r_push_handler, .dst = 0, .a = 3 }, // open a try region, catch_pc=3
        .{ .op = .r_const, .dst = 1, .a = 0 }, // reg1 = 5
        .{ .op = .r_halt, .a = 1 }, // halt 5: pop_frame trims the handler
        .{ .op = .r_const, .dst = 1, .a = 1 }, // catch_pc (unreached): reg1 = 9
        .{ .op = .r_halt, .a = 1 },
    };
    var chunk = reg_chunk(&code, &consts, 2);
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &chunk };
    const r = try vr.run();
    try testing.expectEqual(@as(f64, 5), r.as_number()); // the halt was not diverted to the catch
    try testing.expectEqual(@as(u32, 0), vr.hp); // the handler was trimmed at the frame exit
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

// A generator proto over a hand-built RInst body: the register split save/restore is keyed
// on param_count (the saved-locals window) and reg_count (the full window), so a coroutine
// test sets both explicitly. param_count names how many saved_locals slots the call fills.
fn gen_reg_proto(
    consts: []const bc.Constant,
    code: []const RInst,
    local_count: u32,
    reg_count: u32,
    param_count: u32,
) bc.FnProto {
    return .{
        .chunk = .{
            .code = &.{},
            .constants = consts,
            .protos = &.{},
            .local_count = local_count,
            .global_ic = &.{},
            .prop_ic = &.{},
            .string_ic = &.{},
            .reg_code = code,
            .reg_count = reg_count,
        },
        .param_count = param_count,
        .capture_count = 0,
        .is_generator = true,
    };
}

// A resume-only VmReg: resume_coroutine rebuilds the window from the coroutine's saved state
// and never reads entry_chunk, so a one-op dummy satisfies the field.
fn resume_only_vm(heap: *gc.Heap, dummy: *const bc.Chunk) VmReg {
    return VmReg{ .heap = heap, .entry_chunk = dummy };
}

test "vm_reg: a generator yields a sequence then completes" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // function*() { yield 1; yield 2; return 3; } - reg0 is the lone temp (local_count 0).
    const consts = [_]bc.Constant{ .{ .number = 1 }, .{ .number = 2 }, .{ .number = 3 } };
    const code = [_]RInst{
        .{ .op = .r_const, .dst = 0, .a = 0 }, .{ .op = .r_yield, .dst = 0, .a = 0, .b = 0 },
        .{ .op = .r_const, .dst = 0, .a = 1 }, .{ .op = .r_yield, .dst = 0, .a = 0, .b = 0 },
        .{ .op = .r_const, .dst = 0, .a = 2 }, .{ .op = .r_return, .a = 0 },
    };
    const proto = gen_reg_proto(&consts, &code, 0, 1, 0);
    const clo = try value.new_closure(&heap, &proto, try heap.gpa.alloc(Value, 0), null);
    const saved_locals = try heap.gpa.alloc(Value, 0);
    const coro = try value.new_coroutine(&heap, clo, saved_locals);
    const halt = [_]RInst{.{ .op = .r_halt, .a = 0 }};
    var dummy = reg_chunk(&halt, &.{}, 1);
    var vr = resume_only_vm(&heap, &dummy);

    var r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.as_number() == 1);
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.as_number() == 2);
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(r.done and r.value.as_number() == 3);
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(r.done and r.value.is(.undef));

    gc.drop(&heap, Value.ref(coro));
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: a GC value survives in the saved temp segment across two yields" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // reg0 holds a fresh empty array (a temp, so it rides saved_stack); reg1 is the yielded
    // number temp. seg_len = 1 at each of the first two yields, so the array is saved and
    // restored across both suspensions, then yielded itself, so saved_stack must keep a
    // live GC value (a save/restore double-drop trips ReleaseSafe; a leak trips the leak check).
    const consts = [_]bc.Constant{ .{ .number = 1 }, .{ .number = 2 } };
    const code = [_]RInst{
        .{ .op = .r_make_array, .dst = 0, .a = 0, .b = 0 }, // reg0 = []
        .{ .op = .r_const, .dst = 1, .a = 0 },
        .{ .op = .r_yield, .dst = 1, .a = 1, .b = 1 },
        .{ .op = .r_const, .dst = 1, .a = 1 },
        .{ .op = .r_yield, .dst = 1, .a = 1, .b = 1 },
        .{ .op = .r_yield, .dst = 0, .a = 0, .b = 0 }, // yield the array itself
        .{ .op = .r_undef, .dst = 0 },
        .{ .op = .r_return, .a = 0 },
    };
    const proto = gen_reg_proto(&consts, &code, 0, 2, 0);
    const clo = try value.new_closure(&heap, &proto, try heap.gpa.alloc(Value, 0), null);
    const coro = try value.new_coroutine(&heap, clo, try heap.gpa.alloc(Value, 0));
    const halt = [_]RInst{.{ .op = .r_halt, .a = 0 }};
    var dummy = reg_chunk(&halt, &.{}, 1);
    var vr = resume_only_vm(&heap, &dummy);

    var r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.as_number() == 1);
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.as_number() == 2);
    // The array created before the first yield survived both suspensions in saved_stack.
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.is(.array) and r.value.as(value.Array).items.len == 0);
    gc.drop(&heap, r.value); // the test owns the yielded array; drop it
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(r.done);

    gc.drop(&heap, Value.ref(coro));
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: dropping a suspended coroutine frees both saved_locals and saved_stack" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // function*(p) { var made = []; yield 1; ... } - reg0 is the param p (a GC array, in
    // saved_locals), reg1 a fresh array temp (in saved_stack), reg2 the yielded number. After
    // the yield the coroutine holds a GC value in each saved slice; dropping it suspended must
    // free both (gc.zig walks saved_locals + saved_stack), so the leak count returns to 0.
    const consts = [_]bc.Constant{.{ .number = 1 }};
    const code = [_]RInst{
        .{ .op = .r_make_array, .dst = 1, .a = 1, .b = 0 }, // reg1 = [] (a temp)
        .{ .op = .r_const, .dst = 2, .a = 0 }, // reg2 = 1
        .{ .op = .r_yield, .dst = 2, .a = 2, .b = 1 }, // yield 1; seg_len 1 (reg1 below reg2)
        .{ .op = .r_undef, .dst = 2 },
        .{ .op = .r_return, .a = 2 },
    };
    const proto = gen_reg_proto(&consts, &code, 1, 3, 1);
    const clo = try value.new_closure(&heap, &proto, try heap.gpa.alloc(Value, 0), null);
    const p = try value.new_array(&heap, try heap.gpa.alloc(Value, 0));
    const saved_locals = try heap.gpa.alloc(Value, 1);
    saved_locals[0] = Value.ref(p); // the param window owns p
    const coro = try value.new_coroutine(&heap, clo, saved_locals);
    const halt = [_]RInst{.{ .op = .r_halt, .a = 0 }};
    var dummy = reg_chunk(&halt, &.{}, 1);
    var vr = resume_only_vm(&heap, &dummy);

    const r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.as_number() == 1);
    // Suspended with p in saved_locals and the made array in saved_stack. Drop it without
    // finishing: free_cell frees both slices and the buffers.
    gc.drop(&heap, Value.ref(coro));
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: the cycle collector frees a coroutine <-> object cycle" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // The coroutine holds an object in saved_locals; the object points back at the coroutine.
    // refcounting alone cannot free the cycle (the closure hangs off the coroutine inside it);
    // the collector walks saved_locals and reclaims all three cells.
    const code = [_]RInst{
        .{ .op = .r_mov, .dst = 1, .a = 0 }, .{ .op = .r_yield, .dst = 1, .a = 1, .b = 0 },
        .{ .op = .r_undef, .dst = 1 },       .{ .op = .r_return, .a = 1 },
    };
    const proto = gen_reg_proto(&.{}, &code, 1, 2, 1);
    const clo = try value.new_closure(&heap, &proto, try heap.gpa.alloc(Value, 0), null);
    const obj = try value.new_object(&heap);
    const saved_locals = try heap.gpa.alloc(Value, 1);
    saved_locals[0] = Value.ref(obj); // the coroutine's saved-locals window owns obj
    const coro = try value.new_coroutine(&heap, clo, saved_locals);
    try obj.set(&heap, 0, Value.ref(coro)); // obj -> coro: the test's coro ref transfers in
    // coro <-> obj is an unreachable cycle; the closure is owned by coro inside it.
    try testing.expectEqual(@as(u32, 3), heap.user_live_count());
    gc.collect(&heap);
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: a generator delivers sent values into the yield expression" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    // function*(x) { var y = yield x + 1; yield y + 1; } - reg0 = x (the param, saved_locals),
    // reg1 = y (a body var, saved_stack), reg2 the operand/result temp. The resume writes the
    // sent value into reg2 (decoded from the yield op's dst), then r_mov copies it to y.
    const consts = [_]bc.Constant{.{ .number = 1 }};
    const code = [_]RInst{
        .{ .op = .r_const, .dst = 2, .a = 0 }, // reg2 = 1
        .{ .op = .r_add, .dst = 2, .a = 0, .b = 2 }, // reg2 = x + 1
        .{ .op = .r_yield, .dst = 2, .a = 2, .b = 1 }, // yield x+1; sent -> reg2; saved_stack=[y]
        .{ .op = .r_mov, .dst = 1, .a = 2 }, // y = sent
        .{ .op = .r_const, .dst = 2, .a = 0 }, // reg2 = 1
        .{ .op = .r_add, .dst = 2, .a = 1, .b = 2 }, // reg2 = y + 1
        .{ .op = .r_yield, .dst = 2, .a = 2, .b = 1 }, // yield y+1
        .{ .op = .r_undef, .dst = 2 },
        .{ .op = .r_return, .a = 2 },
    };
    const proto = gen_reg_proto(&consts, &code, 2, 3, 1);
    const clo = try value.new_closure(&heap, &proto, try heap.gpa.alloc(Value, 0), null);
    const saved_locals = try heap.gpa.alloc(Value, 1); // sized to param_count (just x)
    saved_locals[0] = Value.num(10); // x = 10
    const coro = try value.new_coroutine(&heap, clo, saved_locals);
    const halt = [_]RInst{.{ .op = .r_halt, .a = 0 }};
    var dummy = reg_chunk(&halt, &.{}, 1);
    var vr = resume_only_vm(&heap, &dummy);

    var r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.as_number() == 11); // x + 1
    r = try vr.resume_coroutine(coro, Value.num(100)); // send 100 as the value of `yield x+1`
    try testing.expect(!r.done and r.value.as_number() == 101); // y(=100) + 1
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(r.done);

    gc.drop(&heap, Value.ref(coro));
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
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .entry_chunk = &dummy };
    const r = try vr.call_value(Value.ref(clo), &.{Value.num(41)});
    try testing.expectEqual(@as(f64, 42), r.as_number());
    gc.drop(&heap, Value.ref(clo)); // drop the test's own closure ref
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: a yield drops the dead operand sub-temps above it (no leak)" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    var buf: [4096]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&buf);
    // function*() { yield (obj === obj); } - the compared operands are two objects in temps reg1
    // and reg2 above the operand/result temp reg0 (the compiler reserves the operand temp
    // first, then evaluates its sub-expression into higher temps). r_eq borrows them, so they
    // linger lazily freed above reg0. They are neither saved ([0, 0)) nor yielded (reg0), so
    // the yield must drop them or they leak across the suspension. (Strict equality is used here,
    // not `+`, so the bare proto-less objects need no ToPrimitive coercion.)
    const code = [_]RInst{
        .{ .op = .r_make_object, .dst = 1, .a = 0 }, // reg1 = obj1 (a dead temp above reg0)
        .{ .op = .r_make_object, .dst = 2, .a = 0 }, // reg2 = obj2 (a dead temp above reg0)
        .{ .op = .r_eq, .dst = 0, .a = 1, .b = 2 }, // reg0 = (obj1 === obj2) -> false
        .{ .op = .r_yield, .dst = 0, .a = 0, .b = 0 }, // yield the bool; reg1/reg2 are dead
        .{ .op = .r_undef, .dst = 0 },
        .{ .op = .r_return, .a = 0 },
    };
    const proto = gen_reg_proto(&.{}, &code, 0, 3, 0);
    const clo = try value.new_closure(&heap, &proto, try heap.gpa.alloc(Value, 0), null);
    const coro = try value.new_coroutine(&heap, clo, try heap.gpa.alloc(Value, 0));
    const halt = [_]RInst{.{ .op = .r_halt, .a = 0 }};
    var dummy = reg_chunk(&halt, &.{}, 1);
    var no_host: Host = undefined; // a unit VM with no engine: no scratch arena
    no_host.scratch = null;
    no_host.catch_fuel = limits.fuel_per_throw;
    no_host.catch_frame_fuel = limits.fuel_per_unwound_frame;
    var vr = VmReg{ .host = &no_host, .heap = &heap, .arena = fba.allocator(), .entry_chunk = &dummy };

    var r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(!r.done and r.value.is(.boolean) and !r.value.as_bool()); // obj1 !== obj2
    gc.drop(&heap, r.value); // a boolean is an immediate; the drop is a no-op
    r = try vr.resume_coroutine(coro, Value.undef);
    try testing.expect(r.done);

    gc.drop(&heap, Value.ref(coro));
    // The two operand objects were dropped at the yield, not leaked across the suspension.
    try testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: module seeds read through r_load_cell in the entry frame" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    const cell = try value.new_cell(&heap, Value.num(42));
    const code = [_]RInst{
        .{ .op = .r_load_cell, .dst = 1, .a = 0 },
        .{ .op = .r_halt, .a = 1 },
    };
    const chunk = bc.Chunk{
        .code = &.{},
        .constants = &.{},
        .protos = &.{},
        .local_count = 1,
        .import_count = 1,
        .global_ic = &.{},
        .prop_ic = &.{},
        .string_ic = &.{},
        .reg_code = &code,
        .reg_count = 2,
    };
    var vm = VmReg{ .heap = &heap, .entry_chunk = &chunk };
    vm.module_seeds = &.{.{ .slot = 0, .cell = cell }};
    const completion = try vm.run();
    try std.testing.expectEqual(@as(f64, 42), completion.as_number());
    gc.drop(&heap, completion);
    gc.drop(&heap, Value.ref(cell));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "vm_reg: module seeds write through r_store_cell so the exporter view is live" {
    var heap = gc.Heap.init(testing.allocator);
    defer heap.deinit();
    const cell = try value.new_cell(&heap, Value.undef);
    const consts = [_]bc.Constant{.{ .number = 7 }};
    const code = [_]RInst{
        .{ .op = .r_const, .dst = 1, .a = 0 },
        .{ .op = .r_store_cell, .dst = 0, .a = 1 },
        .{ .op = .r_undef, .dst = 1 },
        .{ .op = .r_halt, .a = 1 },
    };
    const chunk = bc.Chunk{
        .code = &.{},
        .constants = &consts,
        .protos = &.{},
        .local_count = 1,
        .import_count = 1,
        .global_ic = &.{},
        .prop_ic = &.{},
        .string_ic = &.{},
        .reg_code = &code,
        .reg_count = 2,
    };
    var vm = VmReg{ .heap = &heap, .entry_chunk = &chunk };
    vm.module_seeds = &.{.{ .slot = 0, .cell = cell }};
    const completion = try vm.run();
    gc.drop(&heap, completion);
    try std.testing.expectEqual(@as(f64, 7), cell.value.as_number());
    gc.drop(&heap, Value.ref(cell));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}
