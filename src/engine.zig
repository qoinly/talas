//! Public entry point. Owns the persistent global registry, the captured console
//! output, the GC heap, and one fixed scratch arena. A run is tokenize -> parse
//! -> compile -> execute: the compile artifacts (tokens, AST, bytecode) live in
//! the scratch arena and reset between runs, while the runtime object graph lives
//! on the refcounted GC heap.

const std = @import("std");
const assert = std.debug.assert;
const lexer = @import("lexer.zig");
const parser = @import("parser.zig");
const compiler = @import("compiler.zig");
const Vm = @import("vm.zig").Vm;
const Host = @import("host.zig").Host;
const build_console = @import("host.zig").build_console;
const value = @import("value.zig");
const gc = @import("gc.zig");
const limits = @import("limits.zig");

const Value = value.Value;
const Object = value.Object;

pub const NativeFn = value.NativeFn;

pub const RunError = error{SourceTooLarge} ||
    lexer.Error || parser.Error || compiler.Error || @import("vm.zig").Error;

pub const Engine = struct {
    base: std.mem.Allocator,
    scratch: []u8,
    heap: gc.Heap,
    globals: std.StringHashMapUnmanaged(Value) = .{},
    console: std.ArrayList([]const u8) = .empty,
    // The persistent console object, owned by one engine-held reference. The
    // globals map only borrows it for lookup.
    console_obj: *Object,
    err_message: ?[]const u8 = null,
    // Exact scratch bytes the last run consumed. Free telemetry: the bump arena's
    // end offset is the precise per-run footprint.
    scratch_used: usize = 0,

    pub fn init(base: std.mem.Allocator) !Engine {
        const scratch = try base.alloc(u8, limits.arena_bytes);
        errdefer base.free(scratch);
        assert(scratch.len == limits.arena_bytes);
        var engine = Engine{
            .base = base,
            .scratch = scratch,
            .heap = gc.Heap.init(base),
            .console_obj = undefined,
        };
        errdefer engine.heap.deinit();
        engine.console_obj = try build_console(&engine.heap);
        errdefer gc.drop(&engine.heap, .{ .object = engine.console_obj });
        errdefer engine.globals.deinit(base);
        try engine.define_global("console", .{ .object = engine.console_obj });
        assert(engine.globals.count() == 1);
        assert(engine.heap.live_count == 1);
        return engine;
    }

    pub fn deinit(self: *Engine) void {
        assert(self.scratch.len == limits.arena_bytes);
        gc.drop(&self.heap, .{ .object = self.console_obj });

        var it = self.globals.iterator();
        while (it.next()) |entry| self.base.free(entry.key_ptr.*);
        self.globals.deinit(self.base);

        self.heap.deinit();

        for (self.console.items) |line| self.base.free(line);
        self.console.deinit(self.base);

        self.base.free(self.scratch);
    }

    /// Registers (or overwrites) a global the VM resolves by name. The engine
    /// owns a copy of the name; the value is stored as given. This is the host's
    /// native-registration surface.
    pub fn define_global(self: *Engine, name: []const u8, v: Value) !void {
        assert(name.len > 0);
        const gop = try self.globals.getOrPut(self.base, name);
        if (gop.found_existing) {
            gop.value_ptr.* = v;
            return;
        }
        const owned = self.base.dupe(u8, name) catch |err| {
            _ = self.globals.remove(name);
            return err;
        };
        gop.key_ptr.* = owned;
        gop.value_ptr.* = v;
        assert(self.globals.contains(name));
    }

    pub fn define_native(self: *Engine, name: []const u8, function: NativeFn) !void {
        try self.define_global(name, .{ .native = function });
    }

    pub fn run(self: *Engine, source: []const u8) RunError!void {
        self.err_message = null;
        self.reset_console();
        if (source.len > limits.source_bytes_max) return error.SourceTooLarge;
        assert(source.len <= limits.source_bytes_max);

        var fba = std.heap.FixedBufferAllocator.init(self.scratch);
        const arena = fba.allocator();
        defer self.scratch_used = fba.end_index;
        // Cycle collection runs only at this run boundary, a safe point where the
        // VM stack and locals have unwound.
        defer gc.maybe_collect(&self.heap);

        const tokens = try lexer.tokenize(arena, source);
        assert(tokens.len > 0);
        const program = try parser.parse(arena, tokens);
        const chunk = try compiler.compile(arena, program);
        assert(chunk.code.len > 0);

        var host = Host{
            .globals = &self.globals,
            .console = &self.console,
            .heap = &self.heap,
            .persist = self.base,
            .arena = arena,
        };

        var vm: Vm = .{
            .entry_chunk = &chunk,
            .host = &host,
            .heap = &self.heap,
            .arena = arena,
            .stack = undefined,
            .locals = undefined,
            .frames = undefined,
        };
        vm.run() catch |err| {
            self.err_message = vm.err_message;
            return err;
        };
    }

    /// Live GC objects. After a run of an acyclic script it returns to the
    /// baseline (the built-in console object), the no-leak invariant.
    pub fn gc_object_count(self: *const Engine) u32 {
        return self.heap.live_count;
    }

    /// Forces a cycle collection now. Acyclic garbage is already freed by
    /// refcount; this reclaims unreachable reference cycles.
    pub fn collect(self: *Engine) void {
        gc.collect(&self.heap);
    }

    // Console output is per-run. Free the previous run's lines but keep the
    // backing array so repeated runs do not reallocate it.
    fn reset_console(self: *Engine) void {
        for (self.console.items) |line| self.base.free(line);
        self.console.clearRetainingCapacity();
    }
};

const json = @import("json.zig");

fn native_sum(ctx: *anyopaque, args: []const Value) Value {
    _ = ctx;
    var total: f64 = 0;
    for (args) |arg| {
        if (arg == .number) total += arg.number;
    }
    return .{ .number = total };
}

fn native_apply(ctx: *anyopaque, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 2) return .undef;
    return host.vm.call_value(args[0], args[1..2]) catch .undef;
}

fn native_parse_json(ctx: *anyopaque, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or args[0] != .string) return .undef;
    return json.parse(host.heap, host.arena, args[0].string) catch .undef;
}

fn native_array_len(ctx: *anyopaque, args: []const Value) Value {
    _ = ctx;
    if (args.len < 1 or args[0] != .array) return .undef;
    return .{ .number = @floatFromInt(args[0].array.items.len) };
}

fn native_weak_ref(ctx: *anyopaque, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or !args[0].is_gc()) return .undef;
    const wr = value.new_weak_ref(host.heap, args[0]) catch return .undef;
    return .{ .weak_ref = wr };
}

fn native_deref(ctx: *anyopaque, args: []const Value) Value {
    _ = ctx;
    if (args.len < 1 or args[0] != .weak_ref) return .undef;
    // deref borrows the target; dup it so the VM owns the returned reference.
    const target = args[0].weak_ref.deref();
    gc.dup(target);
    return target;
}

test "engine runs arithmetic, concat, and || through console" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run(
        \\var token = "abc";
        \\console.log(token + "_suffix");
        \\console.log(1 + 2);
        \\console.log("" || "fallback");
    );
    try std.testing.expectEqual(@as(usize, 3), engine.console.items.len);
    try std.testing.expectEqualStrings("abc_suffix", engine.console.items[0]);
    try std.testing.expectEqualStrings("3", engine.console.items[1]);
    try std.testing.expectEqualStrings("fallback", engine.console.items[2]);
}

test "engine rejects source past the size cap" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    const big = try ta.alloc(u8, limits.source_bytes_max + 1);
    defer ta.free(big);
    @memset(big, ' ');
    try std.testing.expectError(error.SourceTooLarge, engine.run(big));
}

test "engine surfaces reference and type errors" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try std.testing.expectError(error.ReferenceError, engine.run("missing;"));
    try std.testing.expectError(error.TypeError, engine.run("var x = 5; x.field;"));
}

test "engine: array literal, indexing, length, and string length" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run(
        \\var a = [10, 20, 30];
        \\console.log(a[0]);
        \\console.log(a[1]);
        \\console.log(a.length);
        \\console.log(a[9]);
        \\console.log("hello".length);
    );
    const want = [_][]const u8{ "10", "20", "3", "undefined", "5" };
    try std.testing.expectEqual(want.len, engine.console.items.len);
    for (want, 0..) |w, i| try std.testing.expectEqualStrings(w, engine.console.items[i]);
}

test "engine: arrow IIFE, params, and a closure capturing an outer local" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run(
        \\console.log((() => 1 + 2)());
        \\var add = (a, b) => a + b;
        \\console.log(add(2, 3));
        \\var data = [10, 20, 30];
        \\var pick = () => data[1] + 100;
        \\console.log(pick());
    );
    const want = [_][]const u8{ "3", "5", "120" };
    for (want, 0..) |w, i| try std.testing.expectEqualStrings(w, engine.console.items[i]);
}

test "engine: while, for, if/else, comparison, &&, !" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run(
        \\var sum = 0;
        \\var i = 0;
        \\while (i < 10) { sum = sum + i; i = i + 1; }
        \\console.log(sum);
        \\var total = 0;
        \\for (var j = 1; j <= 5; j = j + 1) total = total + j;
        \\console.log(total);
        \\var x = 7;
        \\if (x > 5) console.log("big"); else console.log("small");
        \\console.log((1 < 2) && (3 < 4));
        \\console.log(!(9 < 0));
    );
    const want = [_][]const u8{ "45", "15", "big", "true", "true" };
    try std.testing.expectEqual(want.len, engine.console.items.len);
    for (want, 0..) |w, i| try std.testing.expectEqualStrings(w, engine.console.items[i]);
}

test "engine: a registered native is callable from script" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.define_native("sum", &native_sum);
    try engine.run("console.log(sum(2, 3, 4));");
    try std.testing.expectEqualStrings("9", engine.console.items[0]);
}

test "engine: a native invokes a script closure via call_value" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.define_native("apply", &native_apply);
    try engine.run(
        \\var inc = (x) => x + 1;
        \\console.log(apply(inc, 41));
    );
    try std.testing.expectEqualStrings("42", engine.console.items[0]);
}

test "engine: a native returns a parsed JSON tree the script walks" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.define_native("parseJson", &native_parse_json);
    try engine.run(
        \\var data = parseJson("{\"items\":[{\"id\":1},{\"id\":2}],\"name\":\"alice\"}");
        \\console.log(data.items.length);
        \\console.log(data.items[0].id);
        \\console.log(data.name);
    );
    const want = [_][]const u8{ "2", "1", "alice" };
    for (want, 0..) |w, i| try std.testing.expectEqualStrings(w, engine.console.items[i]);
}

test "engine: the GC object count returns to baseline after each run" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.define_native("parseJson", &native_parse_json);
    // Baseline is the one built-in console object.
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    try engine.run("var a = [1, 2, [3, 4]]; console.log(a.length);");
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    try engine.run("var n = 5; var f = () => n + 1; console.log(f());");
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    try engine.run(
        \\var data = parseJson("{\"items\":[{\"id\":1},{\"id\":2}],\"name\":\"x\"}");
        \\console.log(data.items.length);
    );
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    // A heap value passed to a native via a plain call (the native borrows it).
    try engine.define_native("arrayLen", &native_array_len);
    try engine.run("console.log(arrayLen([1, 2, 3]));");
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    // A heap value threaded through call_value (apply).
    try engine.define_native("apply", &native_apply);
    try engine.run("var f = (a) => a.length; console.log(apply(f, [9, 8]));");
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    // An aborted run must also unwind to the baseline.
    try std.testing.expectError(error.ReferenceError, engine.run("var x = [1, 2]; missing;"));
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    // A manual collection on an acyclic heap reclaims nothing and keeps the baseline.
    engine.collect();
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());
}

test "engine: a WeakRef is created, dereferenced, and freed via the VM" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.define_native("weakRef", &native_weak_ref);
    try engine.define_native("deref", &native_deref);
    try engine.run(
        \\var o = [10, 20, 30];
        \\var w = weakRef(o);
        \\console.log(deref(w).length);
    );
    try std.testing.expectEqualStrings("3", engine.console.items[0]);
    // The array and the weak ref both unwind to the baseline at run end.
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());
}

test "engine: the cross-engine compute script yields the expected line" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run(
        \\var base = 100 + 200 + 300;
        \\var greeting = "user" + "_" + "alice";
        \\var nums = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10];
        \\var pick = (i) => nums[i] + base;
        \\var total = pick(0) + pick(3) + pick(9);
        \\var fallback = nums[99] || base;
        \\var label = greeting + ":" + total + ":" + nums.length + ":" + fallback;
        \\console.log(label);
    );
    try std.testing.expectEqualStrings("user_alice:1815:10:600", engine.console.items[0]);
}
