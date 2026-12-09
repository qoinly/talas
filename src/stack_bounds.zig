//! The current thread's real stack bounds, for the native stack check (Host.stack_floor).
//! Darwin asks pthread_get_stackaddr_np/pthread_get_stacksize_np (libSystem is always linked),
//! Windows GetCurrentThreadStackLimits, Linux and Android pthread_getattr_np when libc is linked
//! (as an embedder like dover links it); anywhere else the bound is unknown and the caller falls
//! back to a fixed depth below its entry. A fiber or other host-made stack is not the thread's:
//! its host passes its bounds itself (Engine.set_stack_bounds).

const std = @import("std");
const builtin = @import("builtin");

// Asked once per thread: glibc answers pthread_getattr_np for the main thread by reading
// /proc/self/maps, too slow for every run and job.
threadlocal var cached: ?usize = null;
threadlocal var asked: bool = false;

/// The lowest address of the current thread's stack, or null when it cannot be known.
pub fn thread_stack_low() ?usize {
    if (!asked) {
        cached = query();
        asked = true;
    }
    return cached;
}

fn query() ?usize {
    const os = builtin.os.tag;
    if (comptime os.isDarwin()) {
        const self = std.c.pthread_self();
        const top = @intFromPtr(pthread_get_stackaddr_np(self));
        var size = pthread_get_stacksize_np(self);
        // The main thread's reported size can exceed what it may really use (it is the
        // RLIMIT_STACK ceiling that holds; an iOS app's main thread has 1 MiB): take the smaller.
        if (pthread_main_np() != 0) {
            if (std.posix.getrlimit(.STACK)) |rl| {
                if (rl.cur != std.posix.RLIM.INFINITY and rl.cur < size) size = @intCast(rl.cur);
            } else |_| {}
        }
        if (top == 0 or size == 0 or size > top) return null;
        return top - size;
    } else if (comptime os == .windows) {
        var low: usize = 0;
        var high: usize = 0;
        GetCurrentThreadStackLimits(&low, &high);
        if (low == 0 or high <= low) return null;
        return low;
    } else if (comptime os == .linux and builtin.link_libc) {
        var attr: std.c.pthread_attr_t = undefined;
        if (pthread_getattr_np(std.c.pthread_self(), &attr) != 0) return null;
        defer _ = std.c.pthread_attr_destroy(&attr);
        var addr: ?*anyopaque = null;
        var size: usize = 0;
        if (pthread_attr_getstack(&attr, &addr, &size) != 0) return null;
        const low = @intFromPtr(addr orelse return null);
        if (size == 0) return null;
        return low;
    } else return null;
}

extern "c" fn pthread_get_stackaddr_np(thread: std.c.pthread_t) ?*anyopaque;
extern "c" fn pthread_get_stacksize_np(thread: std.c.pthread_t) usize;
extern "c" fn pthread_main_np() c_int;
extern "c" fn pthread_getattr_np(thread: std.c.pthread_t, attr: *std.c.pthread_attr_t) c_int;
extern "c" fn pthread_attr_getstack(attr: *const std.c.pthread_attr_t, addr: *?*anyopaque, size: *usize) c_int;
extern "kernel32" fn GetCurrentThreadStackLimits(low: *usize, high: *usize) callconv(.winapi) void;

test "the stack bound, when known, lies below the current frame" {
    const low = thread_stack_low() orelse return;
    try std.testing.expect(low < @frameAddress());
}

test "on a spawned thread the bound is that thread's own stack" {
    const T = struct {
        fn run(low: *?usize, here: *usize) void {
            low.* = thread_stack_low();
            here.* = @frameAddress();
        }
    };
    var low: ?usize = null;
    var here: usize = 0;
    const t = try std.Thread.spawn(.{ .stack_size = 1 << 20 }, T.run, .{ &low, &here });
    t.join();
    const l = low orelse return; // unknown here (no libc on Linux): the caller's fallback holds
    try std.testing.expect(l < here and here - l <= 2 << 20);
}
