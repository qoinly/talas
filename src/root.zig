//! The public Zig facade. Consumers import only what this file re-exports: the
//! engine, the value model, and the host registration types. The lower half is a
//! C ABI: an opaque-handle surface that lets a C host drive the same drain
//! contract (run, then drain microtasks) the engine exposes to Zig.

const std = @import("std");
const assert = std.debug.assert;
const engine = @import("engine.zig");
const value = @import("value.zig");

pub const Engine = engine.Engine;
pub const RunError = engine.RunError;
pub const NativeFn = value.NativeFn;
pub const Value = value.Value;
pub const Object = value.Object;

// The C ABI fixes one allocator: the page allocator works on a hosted target and
// on wasm32-freestanding (no libc), keeping the embeddable wedge intact.
const c_allocator = std.heap.page_allocator;

const CUnhandledFn = *const fn (ctx: *anyopaque, reason: [*:0]const u8) callconv(.c) void;

// The opaque C handle: the engine plus a C-side unhandled-rejection callback. A
// rejection reason is a Value (not C-ABI-safe), so it is stringified into this
// engine-owned buffer to give the callback a stable NUL-terminated argument.
const reason_buf_len = 256;
const CEngine = struct {
    engine: Engine,
    unhandled_cb: ?CUnhandledFn = null,
    unhandled_ctx: *anyopaque = undefined,
    reason_buf: [reason_buf_len]u8 = undefined,
};

// Status codes returned by talas_run / talas_run_pending. 0 is success; the
// detail (a VM message) is retrievable with talas_error_message.
const TALAS_OK: c_int = 0;
const TALAS_ERR_OOM: c_int = 1;
const TALAS_ERR_SOURCE_TOO_LARGE: c_int = 2;
const TALAS_ERR_PENDING_JOBS: c_int = 3;
const TALAS_ERR_COMPILE_OR_RUNTIME: c_int = 4;

fn status_for(err: RunError) c_int {
    return switch (err) {
        error.OutOfMemory => TALAS_ERR_OOM,
        error.SourceTooLarge => TALAS_ERR_SOURCE_TOO_LARGE,
        error.PendingJobs => TALAS_ERR_PENDING_JOBS,
        else => TALAS_ERR_COMPILE_OR_RUNTIME,
    };
}

/// Creates an engine, returning an opaque handle or null on allocation failure.
/// The handle is freed with talas_destroy.
export fn talas_create() ?*CEngine {
    const ce = c_allocator.create(CEngine) catch return null;
    ce.engine = Engine.init(c_allocator) catch {
        c_allocator.destroy(ce);
        return null;
    };
    // Give the hosted script the promise surface so it can build the graphs the
    // host then drains; without native registration over C this is the default.
    engine.register_promise_natives(&ce.engine) catch {
        ce.engine.deinit();
        c_allocator.destroy(ce);
        return null;
    };
    ce.unhandled_cb = null;
    return ce;
}

/// Destroys an engine created by talas_create. The handle must not be reused.
export fn talas_destroy(ce: *CEngine) void {
    ce.engine.deinit();
    c_allocator.destroy(ce);
}

/// Runs source (a NUL-terminated UTF-8 string) as the top level of a new tick.
/// Returns TALAS_OK or a status code; on error, talas_error_message has detail.
/// The host must drain (talas_run_pending) before the next run.
export fn talas_run(ce: *CEngine, source: [*:0]const u8) c_int {
    ce.engine.run(std.mem.span(source)) catch |err| return status_for(err);
    return TALAS_OK;
}

/// Whether any microtask is queued. The host's loop polls this and drains.
export fn talas_has_pending(ce: *CEngine) bool {
    return ce.engine.has_pending_jobs();
}

/// Drains every queued microtask (and reports unhandled rejections), the
/// engine's half of the embedding loop. Returns TALAS_OK or a status code.
export fn talas_run_pending(ce: *CEngine) c_int {
    ce.engine.run_pending_jobs() catch |err| return status_for(err);
    return TALAS_OK;
}

/// Number of console lines captured by the most recent run.
export fn talas_console_count(ce: *CEngine) usize {
    return ce.engine.console.items.len;
}

// Copies a borrowed string into the caller's buffer, NUL-terminated and
// truncated to cap, and returns the FULL length (so the caller can detect
// truncation and resize). cap 0 writes nothing.
fn copy_cstr(text: []const u8, buf: [*]u8, cap: usize) usize {
    if (cap != 0) {
        const n = @min(text.len, cap - 1);
        assert(n < cap); // the NUL byte at buf[n] stays in bounds
        @memcpy(buf[0..n], text[0..n]);
        buf[n] = 0;
    }
    return text.len;
}

/// Copies console line `i` into buf (NUL-terminated, truncated to cap) and
/// returns its full length, or 0 if `i` is out of range.
export fn talas_console_line(ce: *CEngine, i: usize, buf: [*]u8, cap: usize) usize {
    if (i >= ce.engine.console.items.len) return 0;
    return copy_cstr(ce.engine.console.items[i], buf, cap);
}

/// Copies the last run's error message into buf (NUL-terminated, truncated to
/// cap) and returns its full length, or 0 if the last run had no message.
export fn talas_error_message(ce: *CEngine, buf: [*]u8, cap: usize) usize {
    const msg = ce.engine.err_message orelse return 0;
    return copy_cstr(msg, buf, cap);
}

// Stringifies a rejection reason into the engine-owned buffer and invokes the
// registered C callback. Registered as the Zig hook with the CEngine as context.
fn unhandled_adapter(ctx: *anyopaque, reason: Value) void {
    const ce: *CEngine = @ptrCast(@alignCast(ctx));
    const cb = ce.unhandled_cb orelse return;
    // to_string borrows the GC string (a string reason), writes into tmp (a
    // number), or returns a static literal - none alias reason_buf, so the copy
    // below is non-overlapping.
    var tmp: [reason_buf_len]u8 = undefined;
    var fba = std.heap.FixedBufferAllocator.init(&tmp);
    const text = value.to_string(fba.allocator(), reason) catch "unhandled rejection";
    const n = @min(text.len, ce.reason_buf.len - 1);
    assert(n < ce.reason_buf.len); // the NUL byte at reason_buf[n] stays in bounds
    @memcpy(ce.reason_buf[0..n], text[0..n]);
    ce.reason_buf[n] = 0;
    cb(ce.unhandled_ctx, ce.reason_buf[0..n :0].ptr);
}

/// Registers a C callback fired with a NUL-terminated reason string for every
/// promise that rejects with no handler at the end of a drain.
export fn talas_set_unhandled(ce: *CEngine, callback: CUnhandledFn, ctx: *anyopaque) void {
    ce.unhandled_cb = callback;
    ce.unhandled_ctx = ctx;
    ce.engine.set_unhandled_rejection_handler(&unhandled_adapter, ce);
}

test "c abi: drive the embedding surface" {
    const e = talas_create() orelse return error.OutOfMemory;
    defer talas_destroy(e);
    try std.testing.expectEqual(TALAS_OK, talas_run(e, "console.log(1 + 2);"));
    try std.testing.expectEqual(@as(usize, 1), talas_console_count(e));
    var buf: [64]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 1), talas_console_line(e, 0, &buf, buf.len));
    try std.testing.expectEqualStrings("3", buf[0..1]);
    try std.testing.expectEqual(@as(u8, 0), buf[1]); // NUL-terminated
    try std.testing.expect(!talas_has_pending(e));
    try std.testing.expectEqual(TALAS_OK, talas_run_pending(e));
}

test "c abi: out-of-range console line returns 0" {
    const e = talas_create().?;
    defer talas_destroy(e);
    var buf: [8]u8 = undefined;
    try std.testing.expectEqual(@as(usize, 0), talas_console_line(e, 5, &buf, buf.len));
}

test "c abi: a runtime error yields a code and a message" {
    const e = talas_create().?;
    defer talas_destroy(e);
    const code = talas_run(e, "missingGlobal();");
    try std.testing.expect(code != TALAS_OK);
    var buf: [128]u8 = undefined;
    try std.testing.expect(talas_error_message(e, &buf, buf.len) > 0);
}

test "c abi: truncation reports the full length" {
    const e = talas_create().?;
    defer talas_destroy(e);
    try std.testing.expectEqual(TALAS_OK, talas_run(e, "console.log(\"abcdef\");"));
    var small: [4]u8 = undefined;
    // full length 6 reported even though only 3 chars + NUL fit.
    try std.testing.expectEqual(@as(usize, 6), talas_console_line(e, 0, &small, small.len));
    try std.testing.expectEqualStrings("abc", small[0..3]);
    try std.testing.expectEqual(@as(u8, 0), small[3]);
}

const CRecorder = struct {
    count: u32 = 0,
    buf: [reason_buf_len]u8 = undefined,
    len: usize = 0,
    fn cb(ctx: *anyopaque, reason: [*:0]const u8) callconv(.c) void {
        const self: *CRecorder = @ptrCast(@alignCast(ctx));
        const s = std.mem.span(reason);
        self.count += 1;
        self.len = s.len;
        @memcpy(self.buf[0..s.len], s);
    }
};

test "c abi: an unhandled rejection reaches the C callback with a reason string" {
    const ce = talas_create() orelse return error.OutOfMemory;
    defer talas_destroy(ce);
    var rec = CRecorder{};
    talas_set_unhandled(ce, &CRecorder.cb, &rec);
    try std.testing.expectEqual(TALAS_OK, talas_run(ce, "promiseReject(\"boom\");"));
    try std.testing.expectEqual(TALAS_OK, talas_run_pending(ce));
    try std.testing.expectEqual(@as(u32, 1), rec.count);
    try std.testing.expectEqualStrings("boom", rec.buf[0..rec.len]);
}

test "c abi: a caught rejection does not reach the C callback" {
    const ce = talas_create().?;
    defer talas_destroy(ce);
    var rec = CRecorder{};
    talas_set_unhandled(ce, &CRecorder.cb, &rec);
    const src = "var p = promiseReject(1); promiseCatch(p, (r) => r);";
    try std.testing.expectEqual(TALAS_OK, talas_run(ce, src));
    try std.testing.expectEqual(TALAS_OK, talas_run_pending(ce));
    try std.testing.expectEqual(@as(u32, 0), rec.count);
}
