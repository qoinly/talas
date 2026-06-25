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

pub const Error = error{
    TooManyJobs,
    TooManyReactions,
    TooManyObjects,
    OutOfMemory,
};

pub const Job = struct {
    handler: Value,
    argument: Value,
    // A then job settles `result` with the handler's outcome; an await job
    // (coro != null) resumes that coroutine with the argument instead.
    result: ?*Promise,
    coro: ?*Coroutine = null,
    is_rejection: bool,
};

pub const Queue = struct {
    jobs: std.ArrayListUnmanaged(Job) = .empty,
    head: u32 = 0,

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
    }
};

/// Drops a job's owned references. The engine calls this after running a job.
pub fn drop_job(heap: *gc.Heap, job: Job) void {
    gc.drop(heap, job.handler);
    gc.drop(heap, job.argument);
    if (job.result) |rp| gc.drop(heap, .{ .promise = rp });
    if (job.coro) |c| gc.drop(heap, .{ .coroutine = c });
}

/// Settle `p` fulfilled with `result`, then schedule its reactions. A no-op if
/// `p` is already settled (a promise settles once).
pub fn fulfill(heap: *gc.Heap, queue: *Queue, p: *Promise, result: Value) Error!void {
    if (p.state != .pending) return;
    gc.dup(result);
    p.result = result;
    p.state = .fulfilled;
    assert(p.state == .fulfilled);
    assert(std.meta.activeTag(p.result) == std.meta.activeTag(result));
    try schedule_reactions(heap, queue, p);
}

pub fn reject(heap: *gc.Heap, queue: *Queue, p: *Promise, reason: Value) Error!void {
    if (p.state != .pending) return;
    gc.dup(reason);
    p.result = reason;
    p.state = .rejected;
    assert(p.state == .rejected);
    assert(std.meta.activeTag(p.result) == std.meta.activeTag(reason));
    try schedule_reactions(heap, queue, p);
}

/// The promise resolution procedure: resolving with a promise adopts its state;
/// resolving with anything else fulfills. (Assimilating arbitrary thenables is
/// out of scope here.)
pub fn resolve(heap: *gc.Heap, queue: *Queue, p: *Promise, val: Value) Error!void {
    if (p.state != .pending) return;
    if (val == .promise) {
        assert(val.promise != p);
        gc.dup(.{ .promise = p });
        const adopt = Reaction{ .on_fulfilled = .undef, .on_rejected = .undef, .result = p };
        try register(heap, queue, val.promise, adopt);
        return;
    }
    assert(val != .promise);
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
    errdefer gc.drop(heap, .{ .promise = result });
    gc.dup(on_fulfilled);
    gc.dup(on_rejected);
    gc.dup(.{ .promise = result });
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
        assert(reaction.on_fulfilled == .undef and reaction.on_rejected == .undef);
        assert(reaction.result == null);
        gc.dup(p.result);
        queue.enqueue(heap.gpa, .{
            .handler = .undef,
            .argument = p.result,
            .result = null,
            .coro = c,
            .is_rejection = !fulfilled,
        }) catch |err| {
            gc.drop(heap, p.result);
            gc.drop(heap, .{ .coroutine = c });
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
        if (reaction.result) |rp| gc.drop(heap, .{ .promise = rp });
        return err;
    };
}

// Registers an await: when `awaited` settles, resume `coro` (or reject its async
// result if `awaited` rejects). A non-promise awaited resumes coro on the next
// microtask tick. Borrows `awaited`; dups what it keeps.
pub fn await_on(heap: *gc.Heap, queue: *Queue, awaited: Value, coro: *Coroutine) Error!void {
    assert(coro.status == .running); // await runs inside the coroutine being suspended
    gc.dup(.{ .coroutine = coro });
    if (awaited == .promise) {
        const reaction = Reaction{
            .on_fulfilled = .undef,
            .on_rejected = .undef,
            .result = null,
            .coro = coro,
        };
        try register(heap, queue, awaited.promise, reaction);
        return;
    }
    gc.dup(awaited);
    queue.enqueue(heap.gpa, .{
        .handler = .undef,
        .argument = awaited,
        .result = null,
        .coro = coro,
        .is_rejection = false,
    }) catch |err| {
        gc.drop(heap, awaited);
        gc.drop(heap, .{ .coroutine = coro });
        return err;
    };
}

fn drop_reaction(heap: *gc.Heap, reaction: Reaction) void {
    gc.drop(heap, reaction.on_fulfilled);
    gc.drop(heap, reaction.on_rejected);
    if (reaction.result) |rp| gc.drop(heap, .{ .promise = rp });
    if (reaction.coro) |c| gc.drop(heap, .{ .coroutine = c });
}

fn error_from(err: std.mem.Allocator.Error) Error {
    return switch (err) {
        error.OutOfMemory => error.OutOfMemory,
    };
}

test "parking past the reaction cap fails fast without leaking" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    var queue = Queue{};
    defer queue.deinit(heap.gpa, &heap);
    const p = try value.new_promise(&heap);
    defer gc.drop(&heap, .{ .promise = p });
    var i: u32 = 0;
    while (i < limits.promise_reactions_max) : (i += 1) {
        const r = try then(&heap, &queue, p, .undef, .undef);
        gc.drop(&heap, .{ .promise = r });
    }
    try std.testing.expectError(error.TooManyReactions, then(&heap, &queue, p, .undef, .undef));
    try std.testing.expectEqual(@as(usize, limits.promise_reactions_max), p.reactions.items.len);
}

test "an OOM mid-settle clears reactions without a double-free" {
    var failing = std.testing.FailingAllocator.init(std.testing.allocator, .{});
    var heap = gc.Heap.init(failing.allocator());
    defer heap.deinit();
    var queue = Queue{};
    defer queue.deinit(heap.gpa, &heap);
    const p = try value.new_promise(&heap);
    defer gc.drop(&heap, .{ .promise = p });
    const r0 = try then(&heap, &queue, p, .undef, .undef);
    gc.drop(&heap, .{ .promise = r0 });
    const r1 = try then(&heap, &queue, p, .undef, .undef);
    gc.drop(&heap, .{ .promise = r1 });
    // Fail the next alloc: the job-queue append inside the first schedule_one.
    failing.fail_index = failing.alloc_index;
    try std.testing.expectError(error.OutOfMemory, fulfill(&heap, &queue, p, .{ .number = 7 }));
    failing.fail_index = std.math.maxInt(usize);
    // The settle failed mid-loop, but reactions were cleared on the error path,
    // so dropping p frees cleanly with no stale reaction left to double-free.
    try std.testing.expectEqual(@as(usize, 0), p.reactions.items.len);
}
