//! The microtask (job) queue and the Promise settlement primitives. The engine
//! owns one Queue; Promise reactions enqueue jobs; the host drains them between
//! macrotasks. The engine never blocks or owns the outer loop.
//!
//! Refcount discipline: a queued Job owns its handler, argument, and result
//! promise (the engine drops them after running the job). A pending Promise's
//! reactions own their handlers and result promise; on settle, the relevant
//! handler and the result promise move into a job and the unused handler is
//! dropped, so the reaction list is then cleared without further drops.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("value.zig");
const gc = @import("gc.zig");
const limits = @import("limits.zig");

const Value = value.Value;
const Promise = value.Promise;
const Reaction = value.Reaction;
const Coroutine = value.Coroutine;
const CombinatorState = value.CombinatorState;

pub const Error = error{
    TooManyJobs,
    TooManyReactions,
    TooManyObjects,
    TooManyAtoms,
    PropertyCountExceeded,
    TooManyShapes,
    TooManySymbolKeys,
    OutOfMemory,
};

pub const Job = struct {
    handler: Value,
    argument: Value,
    // A then job settles `result` with the handler's outcome; an await job
    // (coro != null) resumes that coroutine; a combinator job updates that
    // combinator state at combinator_index with the argument.
    result: ?*Promise,
    coro: ?*Coroutine = null,
    combinator: ?*CombinatorState = null,
    combinator_index: u32 = 0,
    // A PromiseResolveThenableJob: `handler` is a thenable's `then`, `argument` the thenable, and
    // `result` the promise it resolves; the drain calls then.call(thenable, resolve, reject).
    thenable: bool = false,
    is_rejection: bool,
};

pub const Queue = struct {
    jobs: std.ArrayListUnmanaged(Job) = .empty,
    head: u32 = 0,
    // Promises that rejected with no handler; the engine reports them to the host
    // at the end of a drain. Each holds an owned reference.
    unhandled: std.ArrayListUnmanaged(*Promise) = .empty,

    pub fn has_pending(self: *const Queue) bool {
        assert(self.head <= self.jobs.items.len);
        return self.head < self.jobs.items.len;
    }

    pub fn enqueue(self: *Queue, gpa: std.mem.Allocator, job: Job) Error!void {
        assert(self.head <= self.jobs.items.len);
        // Recycle the backing once fully drained, so steady draining keeps the
        // array small.
        if (!self.has_pending()) {
            self.jobs.clearRetainingCapacity();
            self.head = 0;
        }
        if (self.jobs.items.len >= limits.job_queue_max) return error.TooManyJobs;
        self.jobs.append(gpa, job) catch return error.OutOfMemory;
        assert(self.has_pending());
    }

    pub fn dequeue(self: *Queue) ?Job {
        if (!self.has_pending()) return null;
        assert(self.jobs.items.len > 0);
        const job = self.jobs.items[self.head];
        self.head += 1;
        assert(self.head <= self.jobs.items.len);
        return job;
    }

    pub fn deinit(self: *Queue, gpa: std.mem.Allocator, heap: *gc.Heap) void {
        while (self.dequeue()) |job| drop_job(heap, job);
        self.jobs.deinit(gpa);
        for (self.unhandled.items) |p| gc.drop(heap, Value.ref(p));
        self.unhandled.deinit(gpa);
    }

    // Removes a promise from the unhandled list (a handler attached after it
    // rejected), dropping the list's reference. A no-op if it is not present.
    fn unmark_unhandled(self: *Queue, heap: *gc.Heap, p: *Promise) void {
        assert(p.state == .rejected);
        for (self.unhandled.items, 0..) |q, i| {
            if (q == p) {
                _ = self.unhandled.swapRemove(i);
                gc.drop(heap, Value.ref(p));
                return;
            }
        }
    }
};

/// Drops a job's owned references. The engine calls this after running a job.
pub fn drop_job(heap: *gc.Heap, job: Job) void {
    gc.drop(heap, job.handler);
    gc.drop(heap, job.argument);
    if (job.result) |rp| gc.drop(heap, Value.ref(rp));
    if (job.coro) |c| gc.drop(heap, Value.ref(c));
    if (job.combinator) |cb| gc.drop(heap, Value.ref(cb));
}

/// Settle `p` fulfilled with `result`, then schedule its reactions. A no-op if
/// `p` is already settled (a promise settles once).
pub fn fulfill(heap: *gc.Heap, queue: *Queue, p: *Promise, result: Value) Error!void {
    if (p.state != .pending) return;
    gc.dup(result);
    p.result = result;
    p.state = .fulfilled;
    assert(p.state == .fulfilled);
    assert(p.result.kind() == result.kind());
    try schedule_reactions(heap, queue, p);
}

pub fn reject(heap: *gc.Heap, queue: *Queue, p: *Promise, reason: Value) Error!void {
    if (p.state != .pending) return;
    gc.dup(reason);
    p.result = reason;
    p.state = .rejected;
    assert(p.state == .rejected);
    assert(p.result.kind() == reason.kind());
    try schedule_reactions(heap, queue, p);
    // A rejection with no handler is reported to the host at the drain's end.
    // Tracking is best-effort and bounded: the rejection itself must succeed, so a
    // full list (or an OOM) just leaves this one unreported rather than failing.
    if (!p.handled and queue.unhandled.items.len < limits.unhandled_max) {
        gc.dup(Value.ref(p));
        queue.unhandled.append(heap.gpa, p) catch gc.drop(heap, Value.ref(p));
    }
    assert(queue.unhandled.items.len <= limits.unhandled_max);
}

/// The heap-only part of the promise resolution procedure: resolving with a promise adopts its
/// state; resolving with anything else fulfills. Host.resolve_promise is the whole procedure (a
/// thenable is adopted through a job, and a promise resolved with itself rejects); this is its
/// tail once `val` is known to be no thenable but a promise.
pub fn resolve(heap: *gc.Heap, queue: *Queue, p: *Promise, val: Value) Error!void {
    if (p.state != .pending) return;
    if (val.is(.promise)) {
        assert(val.as(Promise) != p);
        gc.dup(Value.ref(p));
        const adopt = Reaction{
            .on_fulfilled = Value.undef,
            .on_rejected = Value.undef,
            .result = p,
        };
        try register(heap, queue, val.as(Promise), adopt);
        return;
    }
    assert(!val.is(.promise));
    try fulfill(heap, queue, p, val);
}

/// then(): a result promise that settles with the chosen handler's outcome. The
/// reaction owns its own dup of each handler and of the result promise.
pub fn then(
    heap: *gc.Heap,
    queue: *Queue,
    p: *Promise,
    on_fulfilled: Value,
    on_rejected: Value,
) Error!*Promise {
    const result = try value.new_promise(heap);
    assert(result.state == .pending);
    errdefer gc.drop(heap, Value.ref(result));
    gc.dup(on_fulfilled);
    gc.dup(on_rejected);
    gc.dup(Value.ref(result));
    // The caller keeps result's creation ref; the reaction holds the second.
    assert(result.header.ref_count >= 2);
    const reaction = Reaction{
        .on_fulfilled = on_fulfilled,
        .on_rejected = on_rejected,
        .result = result,
    };
    try register(heap, queue, p, reaction);
    return result;
}

// Either parks the reaction on a pending promise, or schedules it now if the
// promise is already settled. Takes ownership of the reaction's three refs.
fn register(heap: *gc.Heap, queue: *Queue, p: *Promise, reaction: Reaction) Error!void {
    if (!p.handled) {
        p.handled = true;
        // A handler attaching after the promise already rejected reclaims it.
        if (p.state == .rejected) queue.unmark_unhandled(heap, p);
    }
    switch (p.state) {
        .pending => {
            if (p.reactions.items.len >= limits.promise_reactions_max) {
                drop_reaction(heap, reaction);
                return error.TooManyReactions;
            }
            p.reactions.append(heap.gpa, reaction) catch |err| {
                drop_reaction(heap, reaction);
                return error_from(err);
            };
            assert(p.reactions.items.len <= limits.promise_reactions_max);
        },
        .fulfilled, .rejected => try schedule_one(heap, queue, p, reaction),
    }
}

// Schedules every parked reaction as a job. schedule_one consumes a reaction's
// refs on every exit (moved into the job, or dropped on enqueue failure), so on
// a mid-loop error the consumed reaction must not stay parked - the errdefer
// drops the unconsumed tail and the list is cleared on all paths, which keeps a
// subsequent GC drop of the promise from double-freeing a stale reaction.
fn schedule_reactions(heap: *gc.Heap, queue: *Queue, p: *Promise) Error!void {
    assert(p.state != .pending);
    assert(p.reactions.items.len <= limits.promise_reactions_max);
    var i: usize = 0;
    defer p.reactions.clearRetainingCapacity();
    errdefer for (p.reactions.items[@min(i + 1, p.reactions.items.len)..]) |rest| {
        drop_reaction(heap, rest);
    };
    while (i < p.reactions.items.len) : (i += 1) {
        try schedule_one(heap, queue, p, p.reactions.items[i]);
    }
}

// Turns one reaction into a queued job: the matching handler and the result
// promise move into the job, the unused handler is dropped, and the argument is
// a fresh dup of the settled value.
fn schedule_one(heap: *gc.Heap, queue: *Queue, p: *Promise, reaction: Reaction) Error!void {
    assert(p.state != .pending);
    const fulfilled = p.state == .fulfilled;
    // An await reaction has no handlers and no chained result; it moves its
    // coroutine into the job, which the drain resumes (or whose async result it
    // rejects when the promise rejected).
    if (reaction.coro) |c| {
        assert(reaction.on_fulfilled.is(.undef) and reaction.on_rejected.is(.undef));
        assert(reaction.result == null);
        gc.dup(p.result);
        queue.enqueue(heap.gpa, .{
            .handler = Value.undef,
            .argument = p.result,
            .result = null,
            .coro = c,
            .is_rejection = !fulfilled,
        }) catch |err| {
            gc.drop(heap, p.result);
            gc.drop(heap, Value.ref(c));
            return err;
        };
        return;
    }
    // A combinator reaction moves its combinator state into the job; the drain
    // updates it at combinator_index with the settled value.
    if (reaction.combinator) |cb| {
        assert(reaction.on_fulfilled.is(.undef) and reaction.on_rejected.is(.undef));
        assert(reaction.result == null);
        gc.dup(p.result);
        queue.enqueue(heap.gpa, .{
            .handler = Value.undef,
            .argument = p.result,
            .result = null,
            .combinator = cb,
            .combinator_index = reaction.combinator_index,
            .is_rejection = !fulfilled,
        }) catch |err| {
            gc.drop(heap, p.result);
            gc.drop(heap, Value.ref(cb));
            return err;
        };
        return;
    }
    assert(reaction.result != null);
    assert(reaction.result.?.header.ref_count > 0);
    const handler = if (fulfilled) reaction.on_fulfilled else reaction.on_rejected;
    const unused = if (fulfilled) reaction.on_rejected else reaction.on_fulfilled;
    gc.drop(heap, unused);
    gc.dup(p.result);
    queue.enqueue(heap.gpa, .{
        .handler = handler,
        .argument = p.result,
        .result = reaction.result,
        .is_rejection = !fulfilled,
    }) catch |err| {
        gc.drop(heap, handler);
        gc.drop(heap, p.result);
        if (reaction.result) |rp| gc.drop(heap, Value.ref(rp));
        return err;
    };
}

// Registers an await: when `awaited` settles, resume `coro` (or reject its async
// result if `awaited` rejects). A non-promise awaited resumes coro on the next
// microtask tick. Borrows `awaited`; dups what it keeps.
pub fn await_on(heap: *gc.Heap, queue: *Queue, awaited: Value, coro: *Coroutine) Error!void {
    assert(coro.status == .running); // await runs inside the coroutine being suspended
    gc.dup(Value.ref(coro));
    if (awaited.is(.promise)) {
        const reaction = Reaction{
            .on_fulfilled = Value.undef,
            .on_rejected = Value.undef,
            .result = null,
            .coro = coro,
        };
        try register(heap, queue, awaited.as(Promise), reaction);
        return;
    }
    gc.dup(awaited);
    queue.enqueue(heap.gpa, .{
        .handler = Value.undef,
        .argument = awaited,
        .result = null,
        .coro = coro,
        .is_rejection = false,
    }) catch |err| {
        gc.drop(heap, awaited);
        gc.drop(heap, Value.ref(coro));
        return err;
    };
}

/// Registers an input promise for a combinator: when it settles, a job updates
/// `state` at `index`. Borrows nothing; dups the state it keeps.
pub fn register_combinator(
    heap: *gc.Heap,
    queue: *Queue,
    input: *Promise,
    state: *CombinatorState,
    index: u32,
) Error!void {
    gc.dup(Value.ref(state));
    const reaction = Reaction{
        .on_fulfilled = Value.undef,
        .on_rejected = Value.undef,
        .result = null,
        .combinator = state,
        .combinator_index = index,
    };
    try register(heap, queue, input, reaction);
}

/// Updates a combinator's shared state when one of its inputs settles, settling
/// the result promise once its condition is met. Borrows `val` (the input's
/// settled value or reason); dups what it stores.
pub fn combinator_settle(
    heap: *gc.Heap,
    queue: *Queue,
    state: *CombinatorState,
    index: u32,
    val: Value,
    is_rejection: bool,
) Error!void {
    if (state.settled) return;
    switch (state.kind) {
        .race => {
            state.settled = true;
            if (is_rejection)
                try reject(heap, queue, state.result, val)
            else
                try fulfill(heap, queue, state.result, val);
        },
        .all => {
            if (is_rejection) {
                state.settled = true;
                try reject(heap, queue, state.result, val);
                return;
            }
            try store_slot(heap, state, index, val);
            if (state.remaining == 0) try fulfill_with_slots(heap, queue, state);
        },
        .all_settled => {
            const entry = try make_settled_entry(heap, val, is_rejection);
            assert(index < state.slots.len);
            assert(state.remaining > 0);
            gc.drop(heap, state.slots[index]);
            state.slots[index] = entry;
            state.remaining -= 1;
            if (state.remaining == 0) try fulfill_with_slots(heap, queue, state);
        },
        .any => {
            if (!is_rejection) {
                state.settled = true;
                try fulfill(heap, queue, state.result, val);
                return;
            }
            try store_slot(heap, state, index, val);
            if (state.remaining == 0) {
                // Every input rejected: reject with the array of reasons.
                const arr = value.new_array(heap, state.slots) catch return error.OutOfMemory;
                state.slots = &.{};
                state.settled = true;
                reject(heap, queue, state.result, Value.ref(arr)) catch |err| {
                    gc.drop(heap, Value.ref(arr));
                    return err;
                };
                gc.drop(heap, Value.ref(arr));
            }
        },
    }
}

fn store_slot(heap: *gc.Heap, state: *CombinatorState, index: u32, val: Value) Error!void {
    assert(index < state.slots.len);
    assert(state.remaining > 0);
    gc.dup(val);
    gc.drop(heap, state.slots[index]);
    state.slots[index] = val;
    state.remaining -= 1;
}

fn fulfill_with_slots(heap: *gc.Heap, queue: *Queue, state: *CombinatorState) Error!void {
    assert(!state.settled);
    assert(state.remaining == 0);
    const arr = value.new_array(heap, state.slots) catch return error.OutOfMemory;
    state.slots = &.{};
    state.settled = true;
    fulfill(heap, queue, state.result, Value.ref(arr)) catch |err| {
        gc.drop(heap, Value.ref(arr));
        return err;
    };
    gc.drop(heap, Value.ref(arr));
}

// A Promise.allSettled entry: { status, value } or { status, reason }.
fn make_settled_entry(heap: *gc.Heap, val: Value, is_rejection: bool) Error!Value {
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    // status is a fresh heap String (refcount 1); set MOVES it into obj, so drop
    // it only if the transfer itself fails (obj does not own it yet).
    const status_text = if (is_rejection) "rejected" else "fulfilled";
    const status: Value = Value.ref(try value.new_string(heap, status_text));
    obj.set_named(heap, "status", status) catch |err| {
        gc.drop(heap, status);
        return error_from(err);
    };
    gc.dup(val);
    obj.set_named(heap, if (is_rejection) "reason" else "value", val) catch |err| {
        gc.drop(heap, val);
        return error_from(err);
    };
    assert(obj.shape.prop_count == 2); // status + value/reason
    return Value.ref(obj);
}

fn drop_reaction(heap: *gc.Heap, reaction: Reaction) void {
    gc.drop(heap, reaction.on_fulfilled);
    gc.drop(heap, reaction.on_rejected);
    if (reaction.result) |rp| gc.drop(heap, Value.ref(rp));
    if (reaction.coro) |c| gc.drop(heap, Value.ref(c));
    if (reaction.combinator) |cb| gc.drop(heap, Value.ref(cb));
}

fn error_from(err: gc.Error) Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
        error.TooManyAtoms => error.TooManyAtoms,
        error.TooManyObjects => error.TooManyObjects,
        error.PropertyCountExceeded => error.PropertyCountExceeded,
        error.TooManyShapes => error.TooManyShapes,
        error.TooManySymbolKeys => error.TooManySymbolKeys,
    };
}

test "parking past the reaction cap fails fast without leaking" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    var queue = Queue{};
    defer queue.deinit(heap.gpa, &heap);
    const p = try value.new_promise(&heap);
    defer gc.drop(&heap, Value.ref(p));
    var i: u32 = 0;
    while (i < limits.promise_reactions_max) : (i += 1) {
        const r = try then(&heap, &queue, p, Value.undef, Value.undef);
        gc.drop(&heap, Value.ref(r));
    }
    const over = then(&heap, &queue, p, Value.undef, Value.undef);
    try std.testing.expectError(error.TooManyReactions, over);
    try std.testing.expectEqual(@as(usize, limits.promise_reactions_max), p.reactions.items.len);
}

test "an OOM mid-settle clears reactions without a double-free" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var heap = gc.Heap.init(failing.allocator());
    defer heap.deinit();
    var queue = Queue{};
    defer queue.deinit(heap.gpa, &heap);
    const p = try value.new_promise(&heap);
    defer gc.drop(&heap, Value.ref(p));
    const r0 = try then(&heap, &queue, p, Value.undef, Value.undef);
    gc.drop(&heap, Value.ref(r0));
    const r1 = try then(&heap, &queue, p, Value.undef, Value.undef);
    gc.drop(&heap, Value.ref(r1));
    // Fail the next alloc: the job-queue append inside the first schedule_one.
    failing.fail_index = failing.alloc_index;
    try std.testing.expectError(error.OutOfMemory, fulfill(&heap, &queue, p, Value.num(7)));
    failing.fail_index = std.math.maxInt(usize);
    // The settle failed mid-loop, but reactions were cleared on the error path,
    // so dropping p frees cleanly with no stale reaction left to double-free.
    try std.testing.expectEqual(@as(usize, 0), p.reactions.items.len);
}
