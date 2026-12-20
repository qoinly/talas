//! Public entry point. Owns the persistent global registry, the captured console
//! output, the GC heap, and one fixed scratch arena. A run is tokenize -> parse
//! -> compile -> execute: the compile artifacts (tokens, AST, bytecode) live in
//! the scratch arena and reset between runs, while the runtime object graph lives
//! on the refcounted GC heap.

const std = @import("std");
const build_options = @import("build_options");
const assert = std.debug.assert;
const lexer = @import("lexer.zig");
const parser = @import("parser.zig");
const compiler = @import("compiler.zig");
const compiler_reg = @import("compiler_reg.zig");
const vm_reg = @import("vm_reg.zig");
const Vm = @import("vm.zig").Vm;
const empty_chunk = @import("vm.zig").empty_chunk;
const Host = @import("host.zig").Host;
const host_mod = @import("host.zig");
const Globals = @import("host.zig").Globals;
// The standard built-ins. Each module owns one built-in's natives + builders + narrow
// registrar; engine.zig is the aggregator (register_std) and the *Engine-facing wrappers.
const console_b = @import("builtins/console.zig");
const math_b = @import("builtins/math.zig");
const object_b = @import("builtins/object.zig");
const array_b = @import("builtins/array.zig");
const string_b = @import("builtins/string.zig");
const number_b = @import("builtins/number.zig");
const json_b = @import("builtins/json.zig");
const reflect_b = @import("builtins/reflect.zig");
const boolean_b = @import("builtins/boolean.zig");
const symbol_b = @import("builtins/symbol.zig");
const date_b = @import("builtins/date.zig");
const regexp_b = @import("builtins/regexp.zig");
const generator_b = @import("builtins/generator.zig");
const function_b = @import("builtins/function.zig");
const error_b = @import("builtins/error.zig");
const set_b = @import("builtins/set.zig");
const map_b = @import("builtins/map.zig");
const weakmap_b = @import("builtins/weakmap.zig");
const weakset_b = @import("builtins/weakset.zig");
const weakref_b = @import("builtins/weakref.zig");
const globals_b = @import("builtins/globals.zig");
const base64_b = @import("builtins/base64.zig");
const promise_b = @import("builtins/promise.zig");
const arraybuffer_b = @import("builtins/arraybuffer.zig");
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const gc = @import("gc.zig");
const job = @import("job.zig");
const limits = @import("limits.zig");
const stack_bounds = @import("stack_bounds.zig");
pub const module = @import("module.zig");

const Value = value.Value;

pub const NativeFn = value.NativeFn;

pub const RunError = error{
    SourceTooLarge,
    PendingJobs,
    NoModuleResolver,
    ModuleResolution,
    UnknownExport,
    TooManyModules,
    ModuleGraphTooDeep,
} ||
    lexer.Error || parser.Error || compiler.Error || @import("vm.zig").Error || job.Error;

/// The register backend's run errors. Unimplemented marks a construct neither backend runs
/// (a parsed-but-uncompiled node, a generator or async method call, or call_value of a
/// coroutine); it already rides RunError through the compilers, so this restates the bound
/// and covers compiler_reg.Error and vm_reg.Error.
pub const RegRunError = RunError || error{Unimplemented};

pub const Engine = struct {
    base: std.mem.Allocator,
    scratch: []u8,
    // The scratch arena spans a tick (a run plus its microtask drain), reset at
    // the start of the next run, so promise results stay valid across the drain.
    fba: std.heap.FixedBufferAllocator,
    heap: gc.Heap,
    jobs: job.Queue = .{},
    // Instruction fuel for the current tick, shared across the top-level run and
    // every microtask drained after it, so the whole tick has one budget.
    tick_fuel: u64 = limits.instruction_budget,
    // The per-run instruction budget the fuel resets to. Production keeps the
    // full limits.instruction_budget; a fuel-bound test shrinks it so proving
    // "an unbounded loop terminates" costs seconds, not minutes.
    budget: u64 = limits.instruction_budget,
    // Set once run_register ran in a stack build (the dual-suite cross-check): its closures
    // are register code, which the stack VM's job drain must never run (run_pending_jobs).
    oracle_register_ran: bool = false,
    globals: Globals = .{},
    // The capture buffer console.log writes to; the console global is opt-in (see
    // register_console), but the buffer lives here so the host can read the output.
    console: std.ArrayList([]const u8) = .empty,
    // The bounds on what console.log keeps per run (reset with the console).
    console_budget: host_mod.ConsoleBudget = .{},
    // A host's cap on how deep native recursion may go below a run's entry, on top of the
    // thread's real bound (see limits.native_stack_reserve_bytes); null for none.
    native_stack_bytes_max: ?usize = null,
    // What a caught throw costs in fuel (see set_catch_fuel).
    catch_fuel: u64 = limits.fuel_per_throw,
    catch_frame_fuel: u64 = limits.fuel_per_unwound_frame,
    // The host's own bounds of the stack the engine runs on (a fiber or custom stack the OS
    // cannot report): [low, high). Null: the thread's, from the OS.
    stack_bounds: ?[2]usize = null,
    /// What went wrong in the last failed run, call or job, or null. Lifetime: the bytes are a
    /// static string or live in the run scratch arena, which is reset only when the next run
    /// starts (run, run_script, run_register, run_module*, call), and that start also sets
    /// this field to null first, so the field itself never dangles. A slice a host copied out
    /// of it is valid until that next start: copy the bytes to keep them longer. A job drain
    /// (run_pending_jobs, run_one_job) gives back only what each job allocated, never a failed
    /// job's message nor anything the run allocated before it, so an earlier slice stays valid.
    /// An out-of-memory message quoting the run's own error lives in the engine (err_buf) and
    /// is likewise valid until the next start.
    err_message: ?[]const u8 = null,
    // Exact scratch bytes the last run consumed (the bump arena's end offset).
    scratch_used: usize = 0,
    // Set when an allocation from the run scratch arena failed: the run (or job drain) ends
    // with error.OutOfMemory and a message instead of carrying on with natives that quietly
    // answered undefined (a console.log that printed nothing, a JSON.parse that gave nothing).
    scratch_exhausted: bool = false,
    // Room for the out-of-memory message that also quotes the run's own error.
    err_buf: [512]u8 = undefined,
    // The last successful run's top-level completion value (the REPL echoes it; a
    // heap value here is owned by the engine and survives the arena reset because
    // it lives on the GC heap). Dropped at deinit and replaced each run.
    last_completion: Value = Value.undef,
    // Optional host callback fired (with its registered context) for every promise
    // that rejected with no handler, at the end of a microtask drain.
    on_unhandled_rejection: ?*const fn (ctx: *anyopaque, reason: Value) void = null,
    unhandled_ctx: *anyopaque = undefined,
    // Host-injected wall-clock (ms since the Unix epoch) that Date.now reads. Default 0 keeps a
    // run deterministic and sandboxed (the engine never reads the OS clock); a host opts into
    // real time with set_time. Threaded into the Host on every run.
    time_ms: i64 = 0,
    modules: std.StringHashMapUnmanaged(*module.Record) = .empty,
    module_resolver: ?module.ResolveFn = null,
    module_resolver_ctx: *anyopaque = undefined,
    random_prng: std.Random.DefaultPrng = .init(0),
    random_seeded: bool = false,

    pub fn init(base: std.mem.Allocator) !Engine {
        const scratch = try base.alloc(u8, limits.arena_bytes);
        errdefer base.free(scratch);
        assert(scratch.len == limits.arena_bytes);
        const engine = Engine{
            .base = base,
            .scratch = scratch,
            .fba = std.heap.FixedBufferAllocator.init(scratch),
            .heap = gc.Heap.init(base),
        };
        // A fresh engine builds no host globals: every host global (console, Math, ...)
        // is opt-in via a registrar, so the base GC heap is empty and a sandboxed host
        // exposes only what it chooses.
        assert(engine.globals.values.items.len == 0);
        assert(engine.heap.live_count == 0);
        return engine;
    }

    pub fn deinit(self: *Engine) void {
        assert(self.scratch.len == limits.arena_bytes);
        // Drop any undrained jobs (and their promises) before the heap is torn down.
        self.jobs.deinit(self.heap.gpa, &self.heap);

        // The globals registry owns every global's ref: any host objects a registrar
        // installed (console, Math) and the GC objects a top-level `var` stores (a
        // no-op drop for the native bindings). All free here.
        self.globals.deinit(self.base, &self.heap);

        // Module records hold cell and Program refs; they must release
        // before the final collection and the heap's leak asserts.
        self.release_modules();
        self.modules.deinit(self.base);

        // The last completion value is a separate engine-held reference (the move
        // out of the VM held its own refcount), dropped independently of globals.
        gc.drop(&self.heap, self.last_completion);

        // With the engine-held roots gone, a final collection reclaims any
        // unreachable cycle (e.g. an async coroutine suspended on a promise it
        // transitively keeps alive) that refcounting alone cannot free.
        gc.collect(&self.heap);
        self.heap.deinit();

        for (self.console.items) |line| self.base.free(line);
        self.console.deinit(self.base);

        self.base.free(self.scratch);
    }

    /// Registers (or overwrites) a global the VM resolves by name. The engine owns
    /// a copy of the name; the value's ref transfers in, and any previous binding
    /// is dropped. This is the host's native-registration surface.
    pub fn define_global(self: *Engine, name: []const u8, v: Value) !void {
        try self.globals.set(self.base, &self.heap, name, v);
    }

    pub fn define_native(self: *Engine, name: []const u8, function: NativeFn) !void {
        try self.define_global(name, Value.from_native(function));
    }

    // The run scratch arena (self.fba) behind an allocator that remembers a failed allocation
    // in scratch_exhausted. Made on demand: the Engine moves after init, so nothing may keep a
    // pointer into it between runs.
    fn scratch_allocator(self: *Engine) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &scratch_vtable };
    }

    const scratch_vtable: std.mem.Allocator.VTable = .{
        .alloc = scratch_alloc,
        .resize = scratch_resize,
        .remap = scratch_remap,
        .free = scratch_free,
    };

    fn scratch_alloc(ctx: *anyopaque, len: usize, alignment: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        const p = std.heap.FixedBufferAllocator.alloc(&self.fba, len, alignment, ra);
        if (p == null) self.scratch_exhausted = true;
        return p;
    }

    // A refused resize or remap is no failure: the caller falls back to alloc + copy, and that
    // alloc is what records an exhausted arena.
    fn scratch_resize(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) bool {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        return std.heap.FixedBufferAllocator.resize(&self.fba, memory, alignment, new_len, ra);
    }

    fn scratch_remap(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, new_len: usize, ra: usize) ?[*]u8 {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        return std.heap.FixedBufferAllocator.remap(&self.fba, memory, alignment, new_len, ra);
    }

    fn scratch_free(ctx: *anyopaque, memory: []u8, alignment: std.mem.Alignment, ra: usize) void {
        const self: *Engine = @ptrCast(@alignCast(ctx));
        std.heap.FixedBufferAllocator.free(&self.fba, memory, alignment, ra);
    }

    // Start a run's scratch: a discarded arena and a clear exhaustion mark.
    fn reset_scratch(self: *Engine) void {
        self.fba.reset();
        self.scratch_exhausted = false;
        self.heap.clear_refusals();
        // Between runs no data atom is held but by a live shape: free the ones nothing holds,
        // once many have piled up or the table is three-quarters full.
        const atoms = &self.heap.atoms;
        if (atoms.data_count >= self.heap.atom_sweep_at or
            (atoms.data_count > 0 and atoms.count() >= atoms.count_max - atoms.count_max / 4))
            self.heap.collect_atoms();
    }

    // After a run (or a job drain) that otherwise succeeded: an exhausted scratch arena means
    // some native answered as if nothing happened, so the run is an OutOfMemory error with a
    // message, never a silent success.
    fn check_scratch(self: *Engine) RunError!void {
        if (!self.scratch_exhausted) return;
        return self.scratch_error();
    }

    // A run that failed after the scratch arena ran out failed because of it (a native answered
    // undefined, and the script tripped over that): report the exhaustion, not the symptom.
    fn scratch_or(self: *Engine, err: anytype) @TypeOf(err) {
        if (!self.scratch_exhausted) return err;
        return self.scratch_error();
    }

    fn scratch_error(self: *Engine) error{OutOfMemory} {
        assert(self.scratch_exhausted);
        self.scratch_exhausted = false;
        // The run's own error (a user throw, an exhausted budget) stays in the message after
        // the cause: it is what the script saw.
        self.err_message = if (self.err_message) |was|
            std.fmt.bufPrint(&self.err_buf, "{s} (then: {s})", .{ scratch_exhausted_message, was }) catch
                scratch_exhausted_message
        else
            scratch_exhausted_message;
        return error.OutOfMemory;
    }

    // Give the scratch arena back to `mark` after a job: what it allocated is garbage once it
    // finished, except an error message it left (which then keeps the arena as it is).
    fn trim_scratch(self: *Engine, mark: usize) void {
        if (self.fba.end_index <= mark) return;
        if (self.err_message) |m| {
            const base = @intFromPtr(self.scratch.ptr);
            const p = @intFromPtr(m.ptr);
            if (p >= base + mark and p < base + self.fba.end_index) return;
        }
        self.fba.end_index = mark;
    }

    const scratch_exhausted_message = "out of memory: the run's scratch arena (" ++
        std.fmt.comptimePrint("{d}", .{limits.arena_bytes}) ++ " bytes) is exhausted";

    // The Host wiring shared by a top-level run and every drained microtask: the
    // same engine state, over the given (tick) arena.
    fn make_host(self: *Engine, arena: std.mem.Allocator) Host {
        return .{
            .globals = &self.globals,
            .console = &self.console,
            .heap = &self.heap,
            .jobs = &self.jobs,
            .persist = self.base,
            .arena = arena,
            .scratch = &self.fba,
            .scratch_exhausted = &self.scratch_exhausted,
            .console_budget = &self.console_budget,
            .stack_floor = self.stack_floor(@frameAddress()),
            .catch_fuel = self.catch_fuel,
            .catch_frame_fuel = self.catch_frame_fuel,
            .time_ms = self.time_ms,
            .random_prng = &self.random_prng,
            .random_seeded = self.random_seeded,
        };
    }

    /// Injects the wall-clock (ms since the Unix epoch) that Date.now reports. The engine never
    /// reads the OS clock itself (determinism + sandbox); a host that wants real time calls this
    /// each tick. Unset, Date.now reports the epoch (0).
    pub fn set_time(self: *Engine, ms: i64) void {
        self.time_ms = ms;
    }

    /// Seeds Math.random. Mandatory before a script can call Math.random: an unseeded call panics
    /// in safe builds and is undefined behaviour in ReleaseFast and ReleaseSmall. The engine reads
    /// no OS entropy (sandbox), so the host seeds it from its own random source right after init,
    /// or with a fixed seed where a run must repeat (a conformance runner).
    pub fn set_random_seed(self: *Engine, seed: u64) void {
        self.random_prng = .init(seed);
        self.random_seeded = true;
        assert(!std.mem.allEqual(u64, &self.random_prng.s, 0));
        assert(self.random_prng.s[0] != self.random_prng.s[1]);
    }

    /// Run `source` as a REPL line: top-level `var`s are globals that persist across
    /// runs. The tests and the interactive REPL use this.
    pub fn run(self: *Engine, source: []const u8) RunError!void {
        self.run_mode(source, false) catch |err| return self.scratch_or(err);
        try self.check_scratch();
    }

    /// Run `source` as a one-shot script (a file / piped stdin): a function-free script's
    /// top-level `var`s become frame locals (faster), since nothing persists or escapes.
    pub fn run_script(self: *Engine, source: []const u8) RunError!void {
        self.run_mode(source, true) catch |err| return self.scratch_or(err);
        try self.check_scratch();
    }

    // Dispatch the run through the backend the build selected: the register VM under
    // -Dregister_vm=true, the stack VM otherwise. A comptime branch, so only the selected
    // backend's compiler+VM links (the other dead-strips). Either backend can raise
    // Unimplemented for an unsupported construct (a parsed-but-uncompiled node, a
    // generator/async method, or a coroutine reached via call_value); it surfaces as
    // NotCallable so the public RunError-typed API stays total and backend-independent.
    fn run_mode(self: *Engine, source: []const u8, script_mode: bool) RunError!void {
        if (build_options.register_vm) {
            self.run_reg(source, script_mode) catch |err| {
                if (err == error.Unimplemented) {
                    // The error stays NotCallable (the public set is total),
                    // but the message says what happened.
                    self.err_message = "unsupported construct";
                    return error.NotCallable;
                }
                return @as(RunError, @errorCast(err));
            };
            return;
        }
        self.run_stack(source, script_mode) catch |err| {
            if (err == error.Unimplemented) {
                self.err_message = "unsupported construct";
                return error.NotCallable;
            }
            return err;
        };
    }

    fn run_stack(self: *Engine, source: []const u8, script_mode: bool) RunError!void {
        // The host must drain the microtask queue (and let any unhandled rejection
        // be reported) before the next run: a pending job or an unreported rejected
        // promise can hold an arena reference the reset below would dangle. Checked
        // before any state change so a rejected run mutates nothing.
        if (self.jobs.has_pending() or self.jobs.unhandled.items.len > 0) return error.PendingJobs;
        self.err_message = null;
        self.reset_console();
        if (source.len > limits.source_bytes_max) {
            self.err_message = error_what(error.SourceTooLarge); // a static string
            return error.SourceTooLarge;
        }
        assert(source.len <= limits.source_bytes_max);

        // A run starts a new tick: a fresh fuel budget and a discarded arena.
        self.tick_fuel = self.budget;
        self.reset_scratch();
        const arena = self.scratch_allocator();
        defer self.scratch_used = self.fba.end_index;
        // Cycle collection runs only at this run boundary, a safe point where the
        // VM stack and locals have unwound.
        defer gc.maybe_collect(&self.heap);

        // The front end reports what and (for lex/parse) where: a positioned
        // message so the REPL/CLI shows real diagnostics, not a bare error name.
        var diag: lexer.Diagnostic = .{};
        const tokens = lexer.tokenize_diag(arena, source, &diag) catch |err| {
            self.err_message = positioned_error(arena, err, source, diag.pos);
            return err;
        };
        assert(tokens.len > 0);
        const program = parser.parse_diag(arena, tokens, &diag) catch |err| {
            self.err_message = positioned_error(arena, err, source, diag.pos);
            return err;
        };
        // A program with no functions cannot make a closure, so nothing outlives the
        // run: compile into the fast scratch arena, no Program (no durable allocation, no
        // name copy). A program with a function may store a closure in a global, so its
        // bytecode must outlive the arena reset below: compile into a durable, refcounted
        // Program (its own arena), the closures take refs. The AST stays transient either
        // way. A compile error has no precise source position (the AST carries none), so
        // only what failed is reported.
        var prog: ?*bc.Program = null;
        // The run's own ref; closures made during the run took theirs. Frees the
        // program on a compile/run error or when no closure escaped.
        defer if (prog) |p| p.release();
        var scratch_chunk: bc.Chunk = undefined;
        const chunk: *const bc.Chunk = if (diag.has_functions) entry: {
            const p = self.base.create(bc.Program) catch {
                self.err_message = error_what(error.OutOfMemory);
                return error.OutOfMemory;
            };
            p.* = .{ .arena = std.heap.ArenaAllocator.init(self.base) };
            prog = p;
            p.chunk = compiler.compile(
                p.arena.allocator(),
                program,
                true,
                false, // a function-bearing run keeps top-level globals (a closure may capture one)
                &self.heap.atoms,
                self.heap.gpa, // atoms the compile interns live with the heap's (and count)
            ) catch |err| {
                self.err_message = error_what(err);
                return err;
            };
            break :entry &p.chunk;
        } else entry: {
            scratch_chunk = compiler.compile(
                arena,
                program,
                false,
                script_mode, // no functions -> a script run's top-level vars become locals
                &self.heap.atoms,
                self.heap.gpa, // atoms the compile interns live with the heap's (and count)
            ) catch |err| {
                self.err_message = error_what(err);
                return err;
            };
            break :entry &scratch_chunk;
        };
        assert(chunk.code.len > 0);

        var host = self.make_host(arena);

        var vm: Vm = .{
            .entry_chunk = chunk,
            .program = prog,
            .host = &host,
            .heap = &self.heap,
            .arena = arena,
            .fuel = self.tick_fuel,
            .stack = undefined,
            .locals = undefined,
            .frames = undefined,
        };
        defer self.tick_fuel = vm.fuel;
        vm.run() catch |err| {
            // The VM sets a specific message for a runtime error (a ReferenceError
            // names the variable); the resource/control errors fall back to the error's name.
            self.err_message = vm.err_message orelse error_what(err);
            return err;
        };
        // Take the run's completion value (the REPL echoes it). Replacing the
        // previous one drops its reference; the value is heap-resident so it
        // outlives this run's arena. An aborted run never reaches here, leaving
        // the prior completion intact.
        gc.drop(&self.heap, self.last_completion);
        self.last_completion = vm.completion;
    }

    /// Run `source` through the register backend as a one-shot script, regardless of the build
    /// flag. The dual-suite tests use this to cross-check the register backend against the
    /// stack VM (run_script) in a -Dregister_vm=false build; under -Dregister_vm=true it is
    /// the same backend run_mode already selects, so the cross-check compares a backend with
    /// itself. The completion lands in self.last_completion, like the stack path.
    pub fn run_register(self: *Engine, source: []const u8) RegRunError!void {
        self.oracle_register_ran = !build_options.register_vm;
        self.run_reg(source, true) catch |err| return self.scratch_or(err);
        try self.check_scratch();
    }

    // The register-backend run, parameterized by script_mode exactly like run_stack: a
    // function-free run's top-level vars are frame locals when script_mode is set (a one-shot
    // script) or host globals otherwise (a REPL line that persists). It compiles via
    // compiler_reg and executes on VmReg, sharing the heap, host globals, fuel budget, and
    // arena reset. A residual edge the backend does not handle returns error.Unimplemented.
    fn run_reg(self: *Engine, source: []const u8, script_mode: bool) RegRunError!void {
        if (self.jobs.has_pending() or self.jobs.unhandled.items.len > 0) return error.PendingJobs;
        self.err_message = null;
        self.reset_console();
        if (source.len > limits.source_bytes_max) {
            self.err_message = error_what(error.SourceTooLarge);
            return error.SourceTooLarge;
        }
        assert(source.len <= limits.source_bytes_max);

        self.tick_fuel = self.budget;
        self.reset_scratch();
        const arena = self.scratch_allocator();
        defer self.scratch_used = self.fba.end_index;
        defer gc.maybe_collect(&self.heap);

        var diag: lexer.Diagnostic = .{};
        const tokens = lexer.tokenize_diag(arena, source, &diag) catch |err| {
            self.err_message = positioned_error(arena, err, source, diag.pos);
            return err;
        };
        assert(tokens.len > 0);
        const program = parser.parse_diag(arena, tokens, &diag) catch |err| {
            self.err_message = positioned_error(arena, err, source, diag.pos);
            return err;
        };
        // Mirror run_mode's function-free script path exactly. A program with no functions
        // makes no closure, so nothing outlives the run: compile into the scratch arena (no
        // Program, names borrowed), top-level vars as frame locals. A program with a function
        // may store a closure in a global, so its bytecode must outlive the arena reset:
        // compile into a durable, refcounted Program (its own arena, owned names), top-level
        // vars as globals; the closures take refs. Property-key atoms are interned
        // engine-durably (heap.atoms / base) either way.
        var prog: ?*bc.Program = null;
        // The run's own ref; closures made during the run took theirs. Frees the program on a
        // compile/run error or when no closure escaped.
        defer if (prog) |p| p.release();
        var scratch_chunk: bc.Chunk = undefined;
        const chunk: *const bc.Chunk = if (diag.has_functions) entry: {
            const p = self.base.create(bc.Program) catch {
                self.err_message = error_what(error.OutOfMemory);
                return error.OutOfMemory;
            };
            p.* = .{ .arena = std.heap.ArenaAllocator.init(self.base) };
            prog = p;
            p.chunk = compiler_reg.compile(
                p.arena.allocator(),
                program,
                true, // durable names: a closure may outlive the source
                false, // top-level vars stay globals (a closure may capture one)
                &self.heap.atoms,
                self.heap.gpa, // atoms the compile interns live with the heap's (and count)
            ) catch |err| {
                self.err_message = error_what_reg(err);
                return err;
            };
            break :entry &p.chunk;
        } else entry: {
            scratch_chunk = compiler_reg.compile(
                arena,
                program,
                false,
                // a one-shot script makes top-level vars frame locals; a REPL keeps globals
                script_mode,
                &self.heap.atoms,
                self.heap.gpa, // atoms the compile interns live with the heap's (and count)
            ) catch |err| {
                self.err_message = error_what_reg(err);
                return err;
            };
            break :entry &scratch_chunk;
        };
        assert(chunk.reg_code.len > 0);

        var host = self.make_host(arena);
        var vr = vm_reg.VmReg{
            .heap = &self.heap,
            .host = &host,
            // Share the engine's registered host globals, so load_global resolves
            // Math/console/etc. exactly as the stack run_script path does.
            .globals = &self.globals,
            .persist = self.base,
            .arena = arena,
            .entry_chunk = chunk,
            .program = prog,
            .fuel = self.tick_fuel,
        };
        // A re-entrant native (next(), apply()) routes through this handle to the register VM.
        host.vm_reg = &vr;
        defer self.tick_fuel = vr.fuel;
        const result = vr.run() catch |err| {
            self.err_message = vr.err_message orelse error_what_reg(err);
            return err;
        };
        // Take the run's completion (the register VM moved it out, so this ref is owned),
        // dropping the prior one. drop_window already released the rest of the window, so
        // a numeric run returns the heap to its baseline.
        gc.drop(&self.heap, self.last_completion);
        self.last_completion = result;
    }

    pub fn set_module_resolver(self: *Engine, resolver: module.ResolveFn, ctx: *anyopaque) void {
        self.module_resolver = resolver;
        self.module_resolver_ctx = ctx;
    }

    /// Link and evaluate the module graph rooted at `specifier`. The entry
    /// module's completion lands in last_completion; a module evaluates at
    /// most once per engine (a later run over a clean graph runs nothing).
    pub fn run_module(self: *Engine, specifier: []const u8) RunError!void {
        if (comptime build_options.register_vm) {
            self.run_module_impl(true, specifier) catch |err| {
                if (err == error.Unimplemented) {
                    // A staged message already names the failing module.
                    if (self.err_message == null) self.err_message = "unsupported construct";
                    return error.NotCallable;
                }
                return self.scratch_or(@as(RunError, @errorCast(err)));
            };
            return self.check_scratch();
        }
        self.run_module_impl(false, specifier) catch |err| {
            if (err == error.Unimplemented) {
                if (self.err_message == null) self.err_message = "unsupported construct";
                return error.NotCallable;
            }
            return self.scratch_or(err);
        };
        try self.check_scratch();
    }

    pub fn run_module_register(self: *Engine, specifier: []const u8) RegRunError!void {
        self.oracle_register_ran = !build_options.register_vm;
        self.run_module_impl(true, specifier) catch |err| return self.scratch_or(err);
        try self.check_scratch();
    }

    fn run_module_impl(
        self: *Engine,
        comptime use_reg: bool,
        specifier: []const u8,
    ) RegRunError!void {
        if (self.jobs.has_pending() or self.jobs.unhandled.items.len > 0) return error.PendingJobs;
        self.err_message = null;
        self.reset_console();
        self.tick_fuel = self.budget;
        self.reset_scratch();
        defer self.scratch_used = self.fba.end_index;
        defer gc.maybe_collect(&self.heap);
        if (self.module_resolver == null) {
            self.err_message = error_what(error.NoModuleResolver);
            return error.NoModuleResolver;
        }
        // The cache survives only fully successful runs: request_keys
        // alias other records' keys, so partial destruction could free
        // a key an evaluated survivor still reads.
        errdefer self.invalidate_all();
        const entry = try self.link_modules(use_reg, specifier);
        try self.evaluate_modules(use_reg, entry);
    }

    fn resolve_specifier(
        self: *Engine,
        spec: []const u8,
        referrer: []const u8,
    ) RegRunError!module.Resolved {
        const resolved = self.module_resolver.?(self.module_resolver_ctx, spec, referrer) orelse {
            self.err_message = std.fmt.allocPrint(
                self.scratch_allocator(),
                "cannot resolve module '{s}' imported from '{s}'",
                .{ spec, if (referrer.len == 0) "the entry" else referrer },
            ) catch error_what(error.ModuleResolution);
            return error.ModuleResolution;
        };
        if (resolved.key.len == 0) {
            self.err_message = "the resolver returned an empty module key";
            return error.ModuleResolution;
        }
        return resolved;
    }

    fn link_modules(
        self: *Engine,
        comptime use_reg: bool,
        specifier: []const u8,
    ) RegRunError!*module.Record {
        var pass: u32 = 0;
        link: while (true) : (pass += 1) {
            // Link burns no fuel, so a hook returning changing sources for
            // one key would restart forever without this bound.
            if (pass >= 2) {
                self.err_message = "the resolver returned changing sources for a module";
                return error.ModuleResolution;
            }
            var stale = false;
            var mod_arena = std.heap.ArenaAllocator.init(self.base);
            defer mod_arena.deinit();
            var worklist: std.ArrayList([]const u8) = .empty;
            defer worklist.deinit(self.base);

            const entry_res = try self.resolve_specifier(specifier, "");
            const entry = try self.intake(use_reg, entry_res, 0, &mod_arena, &stale);
            if (stale) {
                self.invalidate_all();
                continue :link;
            }
            if (entry.status == .linking) try worklist.append(self.base, entry.key);
            while (worklist.pop()) |key| {
                const rec = self.modules.get(key).?;
                assert(rec.request_keys.len == 0);
                const rkeys = try self.base.alloc([]const u8, rec.meta.requests.len);
                rec.request_keys = rkeys;
                for (rec.meta.requests, 0..) |spec, i| {
                    const res = try self.resolve_specifier(spec, key);
                    const known = self.modules.contains(res.key);
                    const dep = try self.intake(use_reg, res, rec.depth + 1, &mod_arena, &stale);
                    if (stale) {
                        self.invalidate_all();
                        continue :link;
                    }
                    rkeys[i] = dep.key;
                    if (!known and dep.status == .linking) {
                        try worklist.append(self.base, dep.key);
                        assert(worklist.items.len <= self.modules.count());
                    }
                }
            }
            try self.resolve_indirect_exports();
            try self.bind_imports();
            var it = self.modules.valueIterator();
            while (it.next()) |rec| {
                if (rec.*.status == .linking) rec.*.status = .linked;
            }
            return entry;
        }
    }

    fn intake(
        self: *Engine,
        comptime use_reg: bool,
        resolved: module.Resolved,
        depth: u32,
        mod_arena: *std.heap.ArenaAllocator,
        stale: *bool,
    ) RegRunError!*module.Record {
        const token = module.CacheToken{
            .content_hash = std.hash.Wyhash.hash(0, resolved.source),
            .format_version = bc.chunk_format_version,
            .backend = if (use_reg) .register else .stack,
        };
        if (self.modules.get(resolved.key)) |rec| {
            if (rec.token.eql(token)) return rec;
            stale.* = true;
            return rec;
        }
        if (self.modules.count() >= limits.module_count_max) {
            self.err_message = error_what(error.TooManyModules);
            return error.TooManyModules;
        }
        if (depth >= limits.module_depth_max) {
            self.err_message = error_what(error.ModuleGraphTooDeep);
            return error.ModuleGraphTooDeep;
        }
        if (resolved.source.len > limits.source_bytes_max) {
            self.module_error_message("source is too large", resolved.key);
            return error.SourceTooLarge;
        }
        const key = try self.base.dupe(u8, resolved.key);
        errdefer self.base.free(key);
        const gop = try self.modules.getOrPut(self.base, key);
        assert(!gop.found_existing);
        errdefer _ = self.modules.remove(key);

        _ = mod_arena.reset(.retain_capacity);
        const ma = mod_arena.allocator();
        const source = try ma.dupe(u8, resolved.source);
        var diag: lexer.Diagnostic = .{};
        const tokens = lexer.tokenize_diag(ma, source, &diag) catch |err| {
            self.module_front_error(err, source, diag.pos, key);
            return err;
        };
        const stmts = parser.parse_module_diag(ma, tokens, &diag) catch |err| {
            self.module_front_error(err, source, diag.pos, key);
            return err;
        };

        const prog = self.base.create(bc.Program) catch return error.OutOfMemory;
        prog.* = .{ .arena = std.heap.ArenaAllocator.init(self.base) };
        errdefer prog.release();
        const pa = prog.arena.allocator();
        const out = (if (use_reg)
            compiler_reg.compile_module(pa, stmts, &self.heap.atoms, self.heap.gpa)
        else
            compiler.compile_module(pa, stmts, &self.heap.atoms, self.heap.gpa)) catch |err| {
            self.module_error_message(error_what(@errorCast(err)), key);
            return err;
        };
        prog.chunk = out.chunk;

        const rec = try self.base.create(module.Record);
        errdefer self.base.destroy(rec);
        rec.* = .{
            .key = key,
            .status = .linking,
            .depth = depth,
            .token = token,
            .program = prog,
            .meta = out.meta,
        };
        errdefer {
            var eit = rec.exports.valueIterator();
            while (eit.next()) |c| gc.drop(&self.heap, Value.ref(c.*));
            rec.exports.deinit(self.base);
        }
        for (out.meta.export_bindings) |b| {
            if (b.local_slot < out.chunk.import_count) continue;
            assert(b.names.len > 0);
            const cell = try value.new_cell(&self.heap, Value.undef);
            rec.exports.put(self.base, b.names[0], cell) catch |err| {
                gc.drop(&self.heap, Value.ref(cell));
                return err;
            };
            for (b.names[1..]) |name| {
                gc.dup(Value.ref(cell));
                rec.exports.put(self.base, name, cell) catch |err| {
                    gc.drop(&self.heap, Value.ref(cell));
                    return err;
                };
            }
        }
        // Adoption is the last step and cannot fail: from here the record's
        // single owner is the registry (invalidate_all releases it once).
        gop.value_ptr.* = rec;
        return rec;
    }

    fn module_error_message(self: *Engine, what: []const u8, key: []const u8) void {
        self.err_message = std.fmt.allocPrint(
            self.scratch_allocator(),
            "{s} in '{s}'",
            .{ what, key },
        ) catch what;
    }

    fn module_front_error(
        self: *Engine,
        err: RunError,
        source: []const u8,
        pos: u32,
        key: []const u8,
    ) void {
        const base_msg = positioned_error(self.scratch_allocator(), err, source, pos);
        self.module_error_message(base_msg, key);
    }

    // Indirect export names (re-exports and exports of imports) alias
    // the dep's cells; chains settle by progress, so a pass with zero
    // new resolutions makes every leftover a genuine miss (or an
    // ownerless indirection cycle).
    fn resolve_indirect_exports(self: *Engine) RegRunError!void {
        var progress = true;
        while (progress) {
            progress = false;
            var it = self.modules.valueIterator();
            while (it.next()) |rec_ptr| {
                const rec = rec_ptr.*;
                if (rec.status != .linking) continue;
                for (rec.meta.re_exports) |rx| {
                    if (rec.exports.contains(rx.export_name)) continue;
                    const dep = self.modules.get(rec.request_keys[rx.request]).?;
                    const cell = dep.exports.get(rx.source_name) orelse continue;
                    try rec.exports.put(self.base, rx.export_name, cell);
                    gc.dup(Value.ref(cell));
                    progress = true;
                }
                for (rec.meta.export_bindings) |b| {
                    if (b.local_slot >= rec.program.chunk.import_count) continue;
                    if (rec.exports.contains(b.names[0])) continue;
                    const desc = import_for_slot(rec, b.local_slot);
                    var fresh: ?*value.Cell = null;
                    const cell = if (desc.kind == .namespace) blk: {
                        fresh = try value.new_cell(&self.heap, Value.undef);
                        break :blk fresh.?;
                    } else blk: {
                        const dep = self.modules.get(rec.request_keys[desc.request]).?;
                        break :blk dep.exports.get(desc.export_name) orelse continue;
                    };
                    defer if (fresh) |f| gc.drop(&self.heap, Value.ref(f));
                    for (b.names) |name| {
                        gc.dup(Value.ref(cell));
                        rec.exports.put(self.base, name, cell) catch |err| {
                            gc.drop(&self.heap, Value.ref(cell));
                            return err;
                        };
                    }
                    progress = true;
                }
            }
        }
        var it = self.modules.valueIterator();
        while (it.next()) |rec_ptr| {
            const rec = rec_ptr.*;
            if (rec.status != .linking) continue;
            for (rec.meta.re_exports) |rx| {
                if (rec.exports.contains(rx.export_name)) continue;
                const dep = self.modules.get(rec.request_keys[rx.request]).?;
                return self.unknown_export(dep.key, rx.source_name);
            }
            for (rec.meta.export_bindings) |b| {
                if (b.local_slot >= rec.program.chunk.import_count) continue;
                if (rec.exports.contains(b.names[0])) continue;
                const desc = import_for_slot(rec, b.local_slot);
                const dep = self.modules.get(rec.request_keys[desc.request]).?;
                return self.unknown_export(dep.key, desc.export_name);
            }
        }
    }

    fn import_for_slot(rec: *const module.Record, slot: u32) module.ImportDescriptor {
        for (rec.meta.imports) |desc| {
            if (desc.local_slot == slot) return desc;
        }
        unreachable;
    }

    fn unknown_export(self: *Engine, dep_key: []const u8, name: []const u8) RegRunError {
        self.err_message = std.fmt.allocPrint(
            self.scratch_allocator(),
            "module '{s}' has no export named '{s}'",
            .{ dep_key, name },
        ) catch error_what(error.UnknownExport);
        return error.UnknownExport;
    }

    fn bind_imports(self: *Engine) RegRunError!void {
        var it = self.modules.valueIterator();
        while (it.next()) |rec_ptr| {
            const rec = rec_ptr.*;
            if (rec.status != .linking) continue;
            assert(rec.import_cells.len == 0);
            const cells = try self.base.alloc(*value.Cell, rec.meta.imports.len);
            var filled: usize = 0;
            errdefer {
                for (cells[0..filled]) |c| gc.drop(&self.heap, Value.ref(c));
                self.base.free(cells);
            }
            for (rec.meta.imports, 0..) |desc, i| {
                if (desc.kind == .namespace) {
                    // An alias-exported namespace slot shares the cell
                    // minted at resolve; only unexported slots mint here.
                    var aliased: ?*value.Cell = null;
                    for (rec.meta.export_bindings) |b| {
                        if (b.local_slot == desc.local_slot) {
                            aliased = rec.exports.get(b.names[0]).?;
                            break;
                        }
                    }
                    if (aliased) |c| gc.dup(Value.ref(c));
                    cells[i] = aliased orelse try value.new_cell(&self.heap, Value.undef);
                    filled = i + 1;
                    continue;
                }
                const dep = self.modules.get(rec.request_keys[desc.request]).?;
                const cell = dep.exports.get(desc.export_name) orelse
                    return self.unknown_export(dep.key, desc.export_name);
                gc.dup(Value.ref(cell));
                cells[i] = cell;
                filled = i + 1;
            }
            rec.import_cells = cells;
        }
    }

    fn evaluate_modules(
        self: *Engine,
        comptime use_reg: bool,
        entry: *module.Record,
    ) RegRunError!void {
        if (entry.status != .linked) {
            gc.drop(&self.heap, self.last_completion);
            self.last_completion = Value.undef;
            return;
        }
        const Frame = struct { rec: *module.Record, next: u32 };
        var stack: std.ArrayList(Frame) = .empty;
        defer stack.deinit(self.base);
        entry.status = .evaluating;
        try stack.append(self.base, .{ .rec = entry, .next = 0 });
        while (stack.items.len > 0) {
            const top = &stack.items[stack.items.len - 1];
            if (top.next < top.rec.meta.requests.len) {
                const dep = self.modules.get(top.rec.request_keys[top.next]).?;
                top.next += 1;
                if (dep.status == .linked) {
                    dep.status = .evaluating;
                    // append may reallocate: never touch `top` after it.
                    try stack.append(self.base, .{ .rec = dep, .next = 0 });
                    assert(stack.items.len <= self.modules.count());
                }
                continue;
            }
            const rec = top.rec;
            try self.fill_namespace_cells(rec);
            const result = try self.run_module_vm(use_reg, rec);
            if (rec == entry) {
                gc.drop(&self.heap, self.last_completion);
                self.last_completion = result;
            } else {
                gc.drop(&self.heap, result);
            }
            rec.status = .evaluated;
            _ = stack.pop();
        }
        // A cycle back-edge leaves an importer's namespace cell undefined
        // during that importer's own evaluation; every dep is evaluated
        // now, so this refill makes later reads (including shared-cell
        // captures) observe the namespace.
        var it = self.modules.valueIterator();
        while (it.next()) |rec_ptr| {
            if (rec_ptr.*.status == .evaluated) try self.fill_namespace_cells(rec_ptr.*);
        }
    }

    fn fill_namespace_cells(self: *Engine, rec: *module.Record) RegRunError!void {
        for (rec.meta.imports, 0..) |desc, i| {
            if (desc.kind != .namespace) continue;
            assert(desc.request < rec.request_keys.len);
            const dep = self.modules.get(rec.request_keys[desc.request]).?;
            if (dep.status != .evaluated) continue;
            const cell = rec.import_cells[i];
            if (!cell.value.is(.undef)) continue;
            const ns = try self.namespace_object(dep);
            gc.dup(ns);
            gc.drop(&self.heap, cell.value);
            cell.value = ns;
        }
    }

    /// A snapshot of the dep's exports at first touch (post-evaluation),
    /// data properties in sorted name order.
    fn namespace_object(self: *Engine, dep: *module.Record) RegRunError!Value {
        if (!dep.namespace.is(.undef)) return dep.namespace;
        const arena = self.scratch_allocator();
        var names = try arena.alloc([]const u8, dep.exports.count());
        var it = dep.exports.keyIterator();
        var n: usize = 0;
        while (it.next()) |k| : (n += 1) names[n] = k.*;
        assert(n == names.len);
        std.mem.sort([]const u8, names, {}, string_less_than);
        const obj = try value.new_object_sized(&self.heap, @intCast(names.len));
        errdefer gc.drop(&self.heap, Value.ref(obj));
        for (names) |name| {
            const cell = dep.exports.get(name).?;
            gc.dup(cell.value);
            obj.set_named(&self.heap, name, cell.value) catch |err| {
                gc.drop(&self.heap, cell.value);
                return err;
            };
        }
        dep.namespace = Value.ref(obj);
        return dep.namespace;
    }

    fn run_module_vm(
        self: *Engine,
        comptime use_reg: bool,
        rec: *module.Record,
    ) RegRunError!Value {
        const arena = self.scratch_allocator();
        var seeds: std.ArrayList(bc.CellSeed) = .empty;
        for (rec.import_cells, rec.meta.imports) |cell, desc| {
            try seeds.append(arena, .{ .slot = desc.local_slot, .cell = cell });
        }
        for (rec.meta.export_bindings) |b| {
            if (b.local_slot < rec.program.chunk.import_count) continue;
            assert(b.names.len > 0);
            const cell = rec.exports.get(b.names[0]).?;
            try seeds.append(arena, .{ .slot = b.local_slot, .cell = cell });
        }
        var host = self.make_host(arena);
        if (use_reg) {
            var vr = vm_reg.VmReg{
                .heap = &self.heap,
                .host = &host,
                .globals = &self.globals,
                .persist = self.base,
                .arena = arena,
                .entry_chunk = &rec.program.chunk,
                .program = rec.program,
                .fuel = self.tick_fuel,
                .module_seeds = seeds.items,
            };
            host.vm_reg = &vr;
            defer self.tick_fuel = vr.fuel;
            return vr.run() catch |err| {
                self.module_error_message(vr.err_message orelse error_what_reg(err), rec.key);
                return err;
            };
        }
        var vm: Vm = .{
            .entry_chunk = &rec.program.chunk,
            .program = rec.program,
            .host = &host,
            .heap = &self.heap,
            .arena = arena,
            .fuel = self.tick_fuel,
            .module_seeds = seeds.items,
            .stack = undefined,
            .locals = undefined,
            .frames = undefined,
        };
        defer self.tick_fuel = vm.fuel;
        vm.run() catch |err| {
            self.module_error_message(vm.err_message orelse error_what(err), rec.key);
            return err;
        };
        const result = vm.completion;
        vm.completion = Value.undef;
        return result;
    }

    fn string_less_than(_: void, a: []const u8, b: []const u8) bool {
        return std.mem.order(u8, a, b) == .lt;
    }

    fn release_modules(self: *Engine) void {
        var it = self.modules.valueIterator();
        while (it.next()) |rec_ptr| {
            const rec = rec_ptr.*;
            var eit = rec.exports.valueIterator();
            while (eit.next()) |c| gc.drop(&self.heap, Value.ref(c.*));
            for (rec.import_cells) |c| gc.drop(&self.heap, Value.ref(c));
            gc.drop(&self.heap, rec.namespace);
            rec.exports.deinit(self.base);
            self.base.free(rec.import_cells);
            self.base.free(rec.request_keys);
            rec.program.release();
            self.base.free(rec.key);
            self.base.destroy(rec);
        }
        self.modules.clearRetainingCapacity();
    }

    fn invalidate_all(self: *Engine) void {
        self.release_modules();
    }

    /// Live user GC objects (excludes internal shape cells). After a run of an acyclic
    /// script it returns to the baseline (whatever host globals a registrar installed,
    /// or nothing for a bare engine): the no-leak invariant. Leaked
    /// shapes are caught separately by the heap's shape_count assert at deinit.
    pub fn gc_object_count(self: *const Engine) u32 {
        return self.heap.user_live_count();
    }

    /// The GC-heap high-water mark in bytes (cells plus owned string payloads).
    /// A deterministic memory signal: a value moved from the
    /// per-run arena onto the GC heap shows here even when arena bytes stay flat.
    pub fn gc_heap_peak(self: *const Engine) u64 {
        return self.heap.bytes_allocated_peak;
    }

    /// Instructions the current tick consumed: the deterministic fuel cost the
    /// REPL `.cost` meter shows. The budget resets each run and is
    /// decremented per instruction, so this is the budget minus what remains.
    pub fn fuel_used(self: *const Engine) u64 {
        assert(self.budget > 0); // a zero budget could never have started a run
        assert(self.tick_fuel <= self.budget);
        return self.budget - self.tick_fuel;
    }

    /// The last successful run's top-level completion value, for a host to render
    /// (the REPL's echo). Borrowed: the engine owns it; the caller must not drop
    /// it, and must read it before the next run() replaces it.
    pub fn completion(self: *const Engine) Value {
        return self.last_completion;
    }

    /// Binds the REPL `_` global to the last completion value, skipped when it is
    /// undefined (so `_` keeps its last meaningful value). Refcount-correct: a dup
    /// is stored and any prior `_` is dropped (Globals.set's contract).
    pub fn bind_completion(self: *Engine) std.mem.Allocator.Error!void {
        if (self.last_completion.is(.undef)) return;
        gc.dup(self.last_completion);
        try self.globals.set(self.base, &self.heap, "_", self.last_completion);
    }

    /// Forces a cycle collection now. Acyclic garbage is already freed by
    /// refcount; this reclaims unreachable reference cycles.
    pub fn collect(self: *Engine) void {
        gc.collect(&self.heap);
    }

    /// Whether any microtask is queued. The host's drain loop polls this.
    pub fn has_pending_jobs(self: *const Engine) bool {
        return self.jobs.has_pending();
    }

    /// Invoke a stored JS function Value with `args` outside a run: the
    /// host-side event-dispatch primitive. `args` are borrowed (the VM dups
    /// what it keeps); the returned Value is owned by the caller. A call is
    /// a tick of its own: fresh fuel budget, fresh tick arena, fresh console
    /// and err_message; last_completion is untouched. Safe only between runs
    /// at a drained point (the PendingJobs check enforces the observable
    /// half; from inside a native, use the host's own re-entry instead).
    /// Generator and async callees are NotCallable. At most call_args_max
    /// arguments (the engine-wide call bound); more is an error, and
    /// err_message is meaningful only when a call returns an error.
    pub fn call(self: *Engine, callee: Value, args: []const Value) RunError!Value {
        if (self.jobs.has_pending() or self.jobs.unhandled.items.len > 0)
            return error.PendingJobs;
        if (args.len > limits.call_args_max) {
            self.err_message = error_what(error.TooManyArgs);
            return error.TooManyArgs;
        }
        assert(args.len <= limits.call_args_max);
        self.err_message = null;
        self.reset_console();
        self.tick_fuel = self.budget;
        self.reset_scratch();
        defer self.scratch_used = self.fba.end_index;
        if (callee.is(.closure)) {
            // The register backend rejects these itself; the stack backend's
            // call_value does not, and an unguarded generator callee would
            // fail an unwrap at its first yield.
            const clo = callee.as(value.Closure);
            if (clo.proto.is_async or clo.proto.is_generator) {
                self.err_message = "generator and async functions need a driving frame";
                return error.NotCallable;
            }
        }
        const arena = self.scratch_allocator();
        var host = self.make_host(arena);
        defer host.drop_pending_error();
        if (comptime build_options.register_vm) {
            var vr = vm_reg.VmReg{
                .heap = &self.heap,
                .host = &host,
                .globals = &self.globals,
                .persist = self.base,
                .arena = arena,
                .entry_chunk = &empty_chunk,
                .fuel = self.tick_fuel,
            };
            host.vm_reg = &vr;
            defer self.tick_fuel = vr.fuel;
            const r = vr.call_value(callee, args) catch |err| {
                self.err_message = vr.err_message orelse error_what_reg(err);
                if (err == error.Unimplemented) return error.NotCallable;
                return self.scratch_or(@as(RunError, @errorCast(err)));
            };
            self.check_scratch() catch |err| {
                gc.drop(&self.heap, r);
                return err;
            };
            return r;
        }
        var vm: Vm = .{
            .entry_chunk = &empty_chunk,
            .host = &host,
            .heap = &self.heap,
            .arena = arena,
            .fuel = self.tick_fuel,
            .stack = undefined,
            .locals = undefined,
            .frames = undefined,
        };
        defer self.tick_fuel = vm.fuel;
        const r = vm.call_entry(callee, args) catch |err| {
            self.err_message = vm.err_message orelse error_what(err);
            return self.scratch_or(err);
        };
        self.check_scratch() catch |err| {
            gc.drop(&self.heap, r);
            return err;
        };
        return r;
    }

    /// Release a Value the caller owns: one returned by call or
    /// module_export. A no-op for immediates.
    pub fn release(self: *Engine, v: Value) void {
        gc.drop(&self.heap, v);
    }

    /// One export of an evaluated module record, or null when the module or
    /// the name is unknown (a half-linked record reads as unknown). The
    /// returned Value is owned by the caller; each fetch re-reads the live
    /// binding's cell.
    pub fn module_export(self: *Engine, module_key: []const u8, name: []const u8) ?Value {
        const rec = self.modules.get(module_key) orelse return null;
        if (rec.status != .evaluated) return null;
        const cell = rec.exports.get(name) orelse return null;
        gc.dup(cell.value);
        return cell.value;
    }

    /// Drop every cached module record so the next run_module relinks the
    /// whole graph from the resolver, for a reloading host when a dependency
    /// changed but the entry did not (an unchanged entry short-circuits and
    /// would otherwise re-read nothing). Records release only their own refs,
    /// so Values a host still holds (module_export functions, globals set
    /// through define_global) stay live. Safe between runs at a drained point;
    /// never from inside a run or a native (there is no error channel).
    pub fn invalidate_modules(self: *Engine) void {
        self.invalidate_all();
    }

    /// A fresh heap String owning a copy of `bytes`, owned by the caller
    /// (release it); the source may be freed after.
    pub fn make_string(self: *Engine, bytes: []const u8) gc.Error!Value {
        return Value.ref(try value.new_string(&self.heap, bytes));
    }

    /// A fresh empty object, owned by the caller.
    pub fn make_object(self: *Engine) gc.Error!Value {
        return Value.ref(try value.new_object(&self.heap));
    }

    /// A fresh array holding a dup of each element of `vals` (borrowed in),
    /// owned by the caller. More than array_len_max elements is an error.
    pub fn make_array(self: *Engine, vals: []const Value) RunError!Value {
        if (vals.len > limits.array_len_max) {
            self.err_message = error_what(error.TooManyElements);
            return error.TooManyElements;
        }
        if (vals.len == 0) return Value.ref(try value.new_array(&self.heap, &.{}));
        const items = try self.heap.gpa.alloc(Value, vals.len);
        for (items, vals) |*slot, v| {
            gc.dup(v);
            slot.* = v;
        }
        return Value.ref(value.new_array(&self.heap, items) catch |e| {
            for (items) |v| gc.drop(&self.heap, v);
            self.heap.gpa.free(items);
            return e;
        });
    }

    /// One own property of `obj` by name, borrowed (the slot's ref: read or
    /// hold it before the property is overwritten). Null when `obj` is not an
    /// object, or when the name is absent or undefined-valued (the two are
    /// indistinguishable). Never mints an atom.
    pub fn get_property(self: *Engine, obj: Value, name: []const u8) ?Value {
        if (!obj.is(.object)) return null;
        const v = obj.as(value.Object).get_named(&self.heap.atoms, name);
        return if (v.is(.undef)) null else v;
    }

    /// Set `obj[name] = v`. `v` is owned in and transfers on success; on error
    /// the caller still owns it. A non-object is a TypeError. The name interns,
    /// so atom_count_max (TooManyAtoms) is the real bound.
    pub fn set_property(self: *Engine, obj: Value, name: []const u8, v: Value) RunError!void {
        if (!obj.is(.object)) {
            self.err_message = "cannot set a property on a non-object";
            return error.TypeError;
        }
        return obj.as(value.Object).set_named(&self.heap, name, v);
    }

    /// Runs the next queued microtask: calls its handler with the settled value
    /// and settles the reaction's result promise with the outcome. A pass-through
    /// reaction (no handler) just propagates the value. A no-op if the queue is
    /// empty. The handler runs on a fresh per-job Vm sharing the tick arena.
    pub fn run_one_job(self: *Engine) RunError!void {
        const j = self.jobs.dequeue() orelse return;
        defer job.drop_job(&self.heap, j);
        // A job's scratch is garbage once it has run: a long drain runs in constant arena space.
        const job_mark = self.fba.end_index;
        defer self.trim_scratch(job_mark);
        self.err_message = null;
        // A refusal mark (or the budget's grace) from an earlier job or run is stale here.
        self.heap.clear_refusals();
        if (j.coro) |c| return self.run_await_job(c, j.argument, j.is_rejection);
        if (j.combinator) |cb| {
            return job.combinator_settle(
                &self.heap,
                &self.jobs,
                cb,
                j.combinator_index,
                j.argument,
                j.is_rejection,
            );
        }
        if (j.handler.is(.undef)) {
            const rp = j.result.?;
            if (j.is_rejection)
                try job.reject(&self.heap, &self.jobs, rp, j.argument)
            else
                try job.fulfill(&self.heap, &self.jobs, rp, j.argument);
            return;
        }

        // A PromiseResolveThenableJob calls then.call(thenable, resolve, reject) with a fresh pair
        // for its promise; any other job calls handler(argument).
        const pair: ?promise_b.Resolvers = if (j.thenable)
            promise_b.make_resolving_functions(&self.heap, j.result.?) catch return error.OutOfMemory
        else
            null;
        defer if (pair) |r| r.deinit(&self.heap);
        const call_this = if (j.thenable) j.argument else Value.undef;
        const call_args: []const Value = if (pair) |r|
            &.{ Value.ref(r.resolve), Value.ref(r.reject) }
        else
            &.{j.argument};
        const arena = self.scratch_allocator();
        var host = self.make_host(arena);
        // A native job handler that threw via the host channel has no enclosing dispatch frame to
        // drain it (the register path calls call_value directly); drop any staged Error so the
        // abandoned channel leaks nothing. A no-op on success and on the stack path (run_job
        // already drains it).
        defer host.drop_pending_error();
        // The reaction handler (a closure or native) runs on the build's backend through the
        // host's callback re-entry. A handler that throws rejects the promise its `then` made;
        // only an engine fault ends the run. A comptime branch, so only the selected VM links.
        // The outcome settles the job's promise inside each arm: resolving with a thenable reads
        // its `then`, which may re-enter the VM, so the VM must still be live.
        if (build_options.register_vm) {
            var vr = vm_reg.VmReg{
                .heap = &self.heap,
                .host = &host,
                .globals = &self.globals,
                .persist = self.base,
                .arena = arena,
                .entry_chunk = &empty_chunk,
                .fuel = self.tick_fuel,
            };
            host.vm_reg = &vr;
            defer self.tick_fuel = vr.fuel;
            const outcome = host.call_with_this(j.handler, call_this, call_args) catch |err| {
                if (host.pending_set) return self.handler_threw(&host, j, pair);
                self.err_message = vr.err_message orelse error_what_reg(err);
                return @as(RunError, @errorCast(err));
            };
            return settle_job(&host, j, outcome);
        } else {
            var vm: Vm = .{
                .entry_chunk = &empty_chunk,
                .host = &host,
                .heap = &self.heap,
                .arena = arena,
                .fuel = self.tick_fuel,
                .stack = undefined,
                .locals = undefined,
                .frames = undefined,
            };
            defer self.tick_fuel = vm.fuel;
            host.vm = &vm;
            const outcome = host.call_with_this(j.handler, call_this, call_args) catch |err| {
                if (host.pending_set) return self.handler_threw(&host, j, pair);
                self.err_message = vm.err_message orelse error_what(err);
                return @as(RunError, @errorCast(err));
            };
            return settle_job(&host, j, outcome);
        }
    }

    // A job's handler answered `outcome` (owned, consumed): resolve the promise its `then` made
    // with it. A thenable's `then` settles its promise through the pair, so its answer is
    // ignored, as is a finalizer's (result == null). The host's VM must still be live.
    fn settle_job(host: *Host, j: job.Job, outcome: Value) RunError!void {
        defer gc.drop(host.heap, outcome);
        if (j.thenable) return;
        if (j.result) |rp| try host.resolve_promise(rp, outcome);
    }

    // A reaction handler threw: its value, staged on the host channel, rejects the promise the
    // `then` made (a finalizer job has none, and the value is dropped). A thenable's `then` that
    // threw rejects through its pair, unless it already resolved or rejected it.
    fn handler_threw(self: *Engine, host: *Host, j: job.Job, pair: ?promise_b.Resolvers) RunError!void {
        const reason = host.take_error();
        defer gc.drop(&self.heap, reason);
        if (pair) |r| return promise_b.reject_through(host, r.reject, reason);
        if (j.result) |rp| try job.reject(&self.heap, &self.jobs, rp, reason);
    }

    // Resumes an async coroutine when an awaited promise fulfills, settling its
    // result promise once it completes; if the awaited promise rejected, rejects
    // the result promise and abandons the coroutine.
    fn run_await_job(
        self: *Engine,
        coro: *value.Coroutine,
        arg: Value,
        is_rejection: bool,
    ) RunError!void {
        assert(coro.status != .running); // a resumed coroutine is suspended, not live
        // On the register backend a rejected await throws at the await, so a try around it
        // catches the reason or runs its finally; the stack VM completes the coroutine.
        if (is_rejection and !(build_options.register_vm and coro.status == .suspended)) {
            coro.status = .completed;
            if (coro.result_promise) |rp| try job.reject(&self.heap, &self.jobs, rp, arg);
            return;
        }
        const arena = self.scratch_allocator();
        var host = self.make_host(arena);
        // The coroutine resumes on the build's backend: the register VM under -Dregister_vm=true
        // (every coroutine the register backend created carries reg_code), the stack VM
        // otherwise. The promise/job machinery driving the resume is backend-agnostic; only the
        // frame save/restore differs. A comptime if/else, so only the selected VM's resume code
        // links; the unused backend dead-strips out of the drain loop.
        if (build_options.register_vm) {
            var vr = vm_reg.VmReg{
                .heap = &self.heap,
                .host = &host,
                .globals = &self.globals,
                .persist = self.base,
                .arena = arena,
                .entry_chunk = &empty_chunk,
                .fuel = self.tick_fuel,
            };
            host.vm_reg = &vr;
            defer self.tick_fuel = vr.fuel;
            gc.dup(arg); // the resume consumes the sent (or thrown) value
            const resumed = if (is_rejection)
                vr.resume_coroutine_throw(coro, arg)
            else
                vr.resume_coroutine(coro, arg);
            const outcome = resumed catch |err| {
                if (err == error.Thrown) {
                    // The awaited body threw: its result promise rejects with the
                    // carried value; the drain itself continues normally.
                    const reason = vr.pending_exception;
                    vr.pending_exception = Value.undef;
                    defer gc.drop(&self.heap, reason);
                    if (coro.result_promise) |rp| {
                        try job.reject(&self.heap, &self.jobs, rp, reason);
                    }
                    return;
                }
                self.err_message = vr.err_message orelse error_what_reg(err);
                // A register resume can only reach the Unimplemented edge through an
                // out-of-subset coroutine method/call_value; surface it as not-callable so
                // the shared RunError-typed drain stays total.
                if (err == error.Unimplemented) return error.NotCallable;
                return @as(RunError, @errorCast(err));
            };
            return settle_await(&host, coro, outcome);
        } else {
            var vm: Vm = .{
                .entry_chunk = &empty_chunk,
                .host = &host,
                .heap = &self.heap,
                .arena = arena,
                .fuel = self.tick_fuel,
                .stack = undefined,
                .locals = undefined,
                .frames = undefined,
            };
            defer self.tick_fuel = vm.fuel;
            gc.dup(arg); // resume_coroutine consumes the sent value
            const outcome = vm.resume_coroutine(coro, arg) catch |err| {
                if (err == error.Thrown) {
                    const reason = vm.pending_exception;
                    vm.pending_exception = Value.undef;
                    defer gc.drop(&self.heap, reason);
                    if (coro.result_promise) |rp| {
                        try job.reject(&self.heap, &self.jobs, rp, reason);
                    }
                    return;
                }
                self.err_message = vm.err_message orelse error_what(err);
                return err;
            };
            return settle_await(&host, coro, outcome);
        }
    }

    // A resumed async body stopped with `outcome` (its value owned, consumed): when it completed,
    // resolve its result promise with the value. The host's VM must still be live (a thenable's
    // `then` is read through it).
    fn settle_await(host: *Host, coro: *value.Coroutine, outcome: anytype) RunError!void {
        defer gc.drop(host.heap, outcome.value);
        if (!outcome.done) return;
        if (coro.result_promise) |rp| try host.resolve_promise(rp, outcome.value);
    }

    /// How much native stack a run may use below its engine entry before native recursion
    /// (JSON nesting, callbacks and getters re-entering the VM) is a RangeError. Where the
    /// thread's real bounds are known they always hold too (its low end plus
    /// limits.native_stack_reserve_bytes), and with this unset they alone bound it; where they
    /// are unknown this is the depth, by default limits.native_stack_fallback_bytes (384 KiB).
    pub fn set_native_stack_bytes_max(self: *Engine, n: usize) void {
        self.native_stack_bytes_max = n;
    }

    /// The instruction fuel a throw that a handler catches costs: `per_catch` for the error,
    /// plus `per_frame` for each frame its unwind pops. Defaults limits.fuel_per_throw (256) and
    /// limits.fuel_per_unwound_frame (16); a host whose scripts use exceptions for control flow
    /// may lower them, one that wants a throw-and-catch loop stopped sooner may raise them.
    /// When these charges spend the budget, the run's error says caught errors were the cause.
    pub fn set_catch_fuel(self: *Engine, per_catch: u64, per_frame: u64) void {
        self.catch_fuel = per_catch;
        self.catch_frame_fuel = per_frame;
    }

    /// The bounds [low, high) of the stack the engine runs on, for a host that runs it on a stack
    /// the OS cannot report (a fiber, a custom-allocated stack): native recursion stops
    /// limits.native_stack_reserve_bytes above `low`. A run entered outside them falls back to the
    /// thread's bounds. Pass null to drop them.
    pub fn set_stack_bounds(self: *Engine, bounds: ?[2]usize) void {
        if (bounds) |b| assert(b[0] < b[1]);
        self.stack_bounds = bounds;
    }

    // The lowest frame address a run entered at `entry` lets native recursion reach: the
    // thread stack's low end plus the reserve, no deeper than the host's cap below the entry.
    // Where that end is unknown the host's cap alone bounds it, or else the fallback depth.
    fn stack_floor(self: *const Engine, entry: usize) usize {
        const below = self.native_stack_bytes_max orelse limits.native_stack_fallback_bytes;
        const host_low: ?usize = if (self.stack_bounds) |b| (if (entry >= b[0] and entry < b[1]) b[0] else null) else null;
        const low = host_low orelse stack_bounds.thread_stack_low() orelse return entry -| below;
        const real = low +| limits.native_stack_reserve_bytes;
        const cap = if (self.native_stack_bytes_max) |n| entry -| n else 0;
        return @max(real, cap);
    }

    /// Console capture bounds: `run_bytes` of lines per run (then one marker line), and
    /// `line_bytes` per line (a longer one keeps its head and a truncation note). Defaults
    /// limits.console_bytes_max (4 MiB) and limits.console_line_bytes_max (64 KiB).
    pub fn set_console_limits(self: *Engine, run_bytes: usize, line_bytes: usize) void {
        self.console_budget.max = run_bytes;
        self.console_budget.line_max = line_bytes;
    }

    /// The longest string the engine makes (bytes); a longer one is a catchable RangeError
    /// ("Invalid string length"). Default limits.string_bytes_max (64 MiB).
    pub fn set_string_bytes_max(self: *Engine, n: usize) void {
        self.heap.string_bytes_max = n;
    }

    /// The most bytes the heap holds live at once (everything allocated through it counts); an
    /// allocation past it is a catchable RangeError. Default limits.heap_bytes_max (256 MiB).
    pub fn set_heap_bytes_max(self: *Engine, n: u64) void {
        self.heap.bytes_max = n;
    }

    /// The bytes the heap holds now (what set_heap_bytes_max bounds).
    pub fn heap_bytes_live(self: *const Engine) u64 {
        return self.heap.bytes_allocated;
    }

    /// How full the engine's property-key table is: `count` live atoms of limits.atom_count_max,
    /// `bytes` of key text of limits.atom_bytes_max (past them a new key is a RangeError), of
    /// which `data` came from data (computed and JSON keys) and are freed between runs once no
    /// live object carries them. An embedder can recycle the engine when the pinned rest
    /// (count - data) nears the bound.
    pub fn atom_usage(self: *const Engine) struct { count: usize, bytes: u64, data: usize } {
        return .{ .count = self.heap.atoms.count(), .bytes = self.heap.atoms.bytes, .data = self.heap.atoms.data_count };
    }

    /// The most live property-key atoms the engine holds (default limits.atom_count_max, 2M):
    /// past it a new key is a RangeError, data keys stopping limits.atom_reserve short of it
    /// so the engine's own names still fit. Not below the atoms already live.
    pub fn set_atom_count_max(self: *Engine, n: u32) void {
        self.heap.atoms.count_max = @max(n, self.heap.atoms.count());
    }

    /// Free the data atoms no live object carries. Call it between runs only; it also runs on
    /// its own at a run's start once many have piled up.
    pub fn collect_atoms(self: *Engine) void {
        self.heap.collect_atoms();
    }

    /// The most bytes the heap has held at once since the engine started.
    pub fn heap_bytes_peak(self: *const Engine) u64 {
        return self.heap.bytes_allocated_peak;
    }

    /// The instruction budget each run (and the jobs drained after it) gets, from the next run
    /// on: past it the run ends with error.FuelExhausted. Default limits.instruction_budget
    /// (10M). A warm engine may change it between runs, e.g. by the size of the data a script
    /// will see (a 50 MB JSON response parsed and iterated once takes about 27M). At most
    /// limits.instruction_budget_max.
    pub fn set_instruction_budget(self: *Engine, n: u64) void {
        self.budget = std.math.clamp(n, 1, limits.instruction_budget_max);
        self.tick_fuel = self.budget;
    }

    /// The longest text JSON.stringify writes (bytes); past it the call throws a RangeError.
    /// Default limits.json_text_bytes_max (the string bound, 64 MiB).
    pub fn set_json_text_bytes_max(self: *Engine, n: usize) void {
        self.heap.json_text_bytes_max = n;
    }

    /// Drop every queued job and every unreported rejected promise without running or reporting
    /// them, releasing what they hold, so the next run can start (a run refuses to start while
    /// work is pending: error.PendingJobs). For a host abandoning a script part-way, e.g. after a
    /// failed run whose promises it no longer wants.
    pub fn discard_pending_jobs(self: *Engine) void {
        self.jobs.deinit(self.heap.gpa, &self.heap);
        self.jobs = .{};
        assert(!self.jobs.has_pending() and self.jobs.unhandled.items.len == 0);
    }

    /// Drains the microtask queue to completion; ECMAScript runs microtasks to
    /// empty after each macrotask. Bounded against an unbounded then-chain.
    pub fn run_pending_jobs(self: *Engine) RunError!void {
        // In a stack build the job drain runs on the stack VM: jobs a run_register (the
        // cross-check entry) queued hold register closures it cannot run, so they are
        // discarded and the drain refuses instead of executing them as stack code.
        if (self.oracle_register_ran and self.jobs.has_pending()) {
            self.discard_pending_jobs();
            self.err_message = "jobs queued by run_register cannot run in a stack build (build with -Dregister_vm=true)";
            return error.PendingJobs;
        }
        var drained: u64 = 0;
        self.flush_finalizers();
        while (self.jobs.has_pending()) {
            if (drained >= limits.microtask_drain_max) {
                self.err_message = error_what(error.TooManyJobs);
                return error.TooManyJobs;
            }
            self.run_one_job() catch |err| return self.scratch_or(err);
            // A job may have freed objects and fired finalizers; queue them.
            self.flush_finalizers();
            drained += 1;
        }
        assert(!self.jobs.has_pending());
        self.report_unhandled_rejections();
        try self.check_scratch();
    }

    // Moves finalizers the GC queued (a freed target's cleanup + held value) onto
    // the job queue, each a handler job with no chained promise. Best-effort: a
    // full job queue drops the finalizer rather than failing the drain.
    fn flush_finalizers(self: *Engine) void {
        // Forward order so finalizers dispatch as they fired. Re-read the list
        // each step rather than capturing a slice: an enqueue-failure drop can
        // free an object whose own finalizer appends here, which would dangle a
        // captured slice or strand the new entry. Bounded by the cells that fire.
        var i: usize = 0;
        while (i < self.heap.pending_finalizers.items.len) : (i += 1) {
            assert(i < limits.gc_object_max);
            const pf = self.heap.pending_finalizers.items[i];
            self.jobs.enqueue(self.heap.gpa, .{
                .handler = pf.cleanup,
                .argument = pf.held,
                .result = null,
                .is_rejection = false,
            }) catch {
                gc.drop(&self.heap, pf.cleanup);
                gc.drop(&self.heap, pf.held);
            };
        }
        self.heap.pending_finalizers.clearRetainingCapacity();
    }

    /// Registers a host callback fired once per still-unhandled rejected promise
    /// at the end of each drain. `ctx` is passed back to the callback.
    pub fn set_unhandled_rejection_handler(
        self: *Engine,
        callback: *const fn (ctx: *anyopaque, reason: Value) void,
        ctx: *anyopaque,
    ) void {
        self.on_unhandled_rejection = callback;
        self.unhandled_ctx = ctx;
    }

    // Fires the host hook for promises that rejected with no handler this drain,
    // dropping each list reference. Pop-fire-drop one at a time so a callback that
    // itself surfaces a new unhandled rejection is still reported, not lost.
    fn report_unhandled_rejections(self: *Engine) void {
        assert(self.jobs.unhandled.items.len <= limits.unhandled_max);
        while (self.jobs.unhandled.pop()) |p| {
            assert(p.state == .rejected);
            if (self.on_unhandled_rejection) |cb| cb(self.unhandled_ctx, p.result);
            gc.drop(&self.heap, Value.ref(p));
        }
    }

    // Console output is per-run. Free the previous run's lines but keep the
    // backing array so repeated runs do not reallocate it.
    fn reset_console(self: *Engine) void {
        for (self.console.items) |line| self.base.free(line);
        self.console.clearRetainingCapacity();
        self.console_budget.used = 0;
        self.console_budget.full = false;
    }
};

// A plain-English description of an error, so the REPL/CLI shows a real message instead
// of a bare name. The front-end errors get friendly text; runtime/control errors
// either carry their own VM message (a ReferenceError) or fall back to the name.
fn error_what(e: RunError) []const u8 {
    return switch (e) {
        error.UnexpectedChar => "unexpected character",
        error.UnexpectedToken => "unexpected token",
        error.UnexpectedEof => "unexpected end of input",
        error.TooManyTokens => "too many tokens",
        error.TooManyArgs => "too many call arguments",
        error.TooManyElements => "too many array elements",
        error.TooManyNodes => "expression is too large",
        error.NestingTooDeep => "nesting is too deep",
        error.TooManyJobs => "too many queued microtasks",
        error.TooManyConstants => "too many constants",
        error.TooManyAtoms => "too many distinct property keys",
        error.TooManyLocals => "too many local variables",
        error.TooManyProtos => "too many functions",
        error.TooManyCaptures => "too many captured variables",
        error.AssignToNonLocal => "cannot assign to a captured variable",
        error.AssignToConst => "assignment to a constant variable",
        error.UseBeforeDeclaration => "cannot access a binding before its declaration",
        error.ReturnOutsideFunction => "return outside a function",
        error.YieldOutsideGenerator => "yield outside a generator function",
        error.AwaitOutsideAsync => "await outside an async function",
        error.IllegalBreak => "break outside a loop or switch",
        error.IllegalContinue => "continue outside a loop",
        error.TryAcrossYield => "yield or await inside a try region is not supported",
        error.DynamicImportUnsupported => "dynamic import is not supported yet",
        error.ImportMetaUnsupported => "import.meta is not supported yet",
        error.ArgumentsInClassField => "'arguments' is not allowed in a class field initializer",
        error.ExportStarUnsupported => "export star is not supported yet",
        error.ModuleOnlySyntax => "import and export are only available inside a module",
        error.ModuleSyntaxNested => "import and export live at the top level of a module",
        error.DuplicateExport => "duplicate export name",
        error.DuplicateModuleBinding => "a module binding is declared twice",
        error.AssignToImport => "cannot assign to an imported binding",
        error.UnknownExportLocal => "export of an undeclared binding",
        error.NoModuleResolver => "no module resolver is registered",
        error.ModuleResolution => "cannot resolve a module",
        error.UnknownExport => "module has no export with the requested name",
        error.TooManyModules => "module graph exceeds the module count limit",
        error.ModuleGraphTooDeep => "module graph exceeds the depth limit",
        error.Unimplemented => "construct is not supported yet",
        error.CodeTooLong => "function body is too long",
        error.SourceTooLarge => "source is too large",
        error.FuelExhausted => "instruction budget exhausted",
        error.CallDepthExceeded => "call stack is too deep",
        error.StackOverflow => "value stack overflow",
        error.NotCallable => "value is not callable",
        error.Thrown => "uncaught exception",
        error.PropertyCountExceeded => "too many properties on one object",
        error.HandlerOverflow => "too many active exception handlers",
        error.OutOfMemory => "out of memory",
        else => @errorName(e),
    };
}

// A plain-English description of a register-backend error: the register-only Unimplemented
// plus everything error_what already covers.
fn error_what_reg(e: RegRunError) []const u8 {
    return switch (e) {
        error.Unimplemented => "construct not supported by the register backend yet",
        else => |other| error_what(@errorCast(other)),
    };
}

// "<description> at line L, column C" in the tick arena, for a lex/parse error with a
// source position; falls back to the bare description if formatting fails (OOM).
fn positioned_error(
    arena: std.mem.Allocator,
    e: RunError,
    source: []const u8,
    pos: u32,
) []const u8 {
    assert(source.len <= limits.source_bytes_max);
    const what = error_what(e);
    const lc = line_col(source, pos);
    return std.fmt.allocPrint(
        arena,
        "{s} at line {d}, column {d}",
        .{ what, lc.line, lc.col },
    ) catch what;
}

// 1-based line and column for a byte offset into source (columns count bytes; the
// subset is ASCII-dominant, so a byte column reads as a character column).
fn line_col(source: []const u8, pos: u32) struct { line: u32, col: u32 } {
    const clamped = @min(pos, source.len);
    var line: u32 = 1;
    var col: u32 = 1;
    for (source[0..clamped]) |c| {
        if (c == '\n') {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    return .{ .line = line, .col = col };
}

const json = @import("json.zig");

fn native_sum(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    var total: f64 = 0;
    for (args) |arg| {
        if (arg.is(.number)) total += arg.as_number();
    }
    return Value.num(total);
}

// A native that throws via the host channel: it stages a TypeError, then returns undefined. The
// VM drains the channel after the call and re-raises it as a catchable exception, so a try/catch
// around throwTypeError() sees a real TypeError. Demonstrates the native throw channel.
fn native_throw_type_error(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = args;
    const host: *Host = @ptrCast(@alignCast(ctx));
    host.throw_error(.type_error, "native boom");
    return Value.undef;
}

fn native_apply(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 2) return Value.undef;
    // Re-enter the build's backend through call_value (a comptime branch, so only the selected
    // VM links): the register VM under -Dregister_vm=true, the stack VM otherwise.
    if (build_options.register_vm) {
        return host.vm_reg.?.call_value(args[0], args[1..2]) catch Value.undef;
    }
    return host.vm.call_value(args[0], args[1..2]) catch Value.undef;
}

fn native_parse_json(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or !args[0].is(.string)) return Value.undef;
    return json.parse(host.heap, args[0].as(value.String).bytes, host.stack_floor) catch Value.undef;
}

fn native_array_len(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    if (args.len < 1 or !args[0].is(.array)) return Value.undef;
    return Value.num(@floatFromInt(args[0].as(value.Array).items.len));
}

fn native_weak_ref(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or !args[0].is_gc()) return Value.undef;
    const wr = value.new_weak_ref(host.heap, args[0]) catch return Value.undef;
    return Value.ref(wr);
}

fn native_deref(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = ctx;
    if (args.len < 1 or !args[0].is(.weak_ref)) return Value.undef;
    // deref borrows the target; dup it so the VM owns the returned reference.
    const target = args[0].as(value.WeakRef).deref();
    gc.dup(target);
    return target;
}

// A fresh promise already resolved with the first argument: a test-only script
// surface for promises that does not need the Promise global.
fn native_promise_resolve(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = value.new_promise(host.heap) catch return Value.undef;
    const val: Value = if (args.len > 0) args[0] else Value.undef;
    host.resolve_promise(p, val) catch {
        gc.drop(host.heap, Value.ref(p));
        return Value.undef;
    };
    return Value.ref(p);
}

// A fresh promise that never settles, for exercising suspended-forever async.
fn native_pending(ctx: *anyopaque, _: Value, args: []const Value) Value {
    _ = args;
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = value.new_promise(host.heap) catch return Value.undef;
    return Value.ref(p);
}

// A fresh promise already rejected with the first argument.
fn native_promise_reject(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = value.new_promise(host.heap) catch return Value.undef;
    const reason: Value = if (args.len > 0) args[0] else Value.undef;
    job.reject(host.heap, host.jobs, p, reason) catch {
        gc.drop(host.heap, Value.ref(p));
        return Value.undef;
    };
    return Value.ref(p);
}

// promiseThen(p, onFulfilled): registers the fulfillment handler and returns the
// chained result promise.
fn native_promise_then(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 2 or !args[0].is(.promise)) return Value.undef;
    const p = args[0].as(value.Promise);
    const result = job.then(host.heap, host.jobs, p, args[1], Value.undef) catch return Value.undef;
    return Value.ref(result);
}

// promiseCatch(p, onRejected): registers a rejection handler, returning the
// chained result promise.
fn native_promise_catch(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 2 or !args[0].is(.promise)) return Value.undef;
    const p = args[0].as(value.Promise);
    const result = job.then(host.heap, host.jobs, p, Value.undef, args[1]) catch return Value.undef;
    return Value.ref(result);
}

// Promise.all/race/allSettled/any: take an array of input promises and settle a
// result promise by their settlement. The script surface for the combinators.
fn make_combinator(host: *Host, args: []const Value, kind: value.CombinatorKind) Value {
    if (args.len < 1 or !args[0].is(.array)) return Value.undef;
    const inputs = args[0].as(value.Array).items;
    for (inputs) |inp| {
        if (!inp.is(.promise)) return Value.undef; // inputs must be promises in this build
    }
    const result = value.new_promise(host.heap) catch return Value.undef;
    if (inputs.len == 0) {
        settle_empty_combinator(host, result, kind) catch {
            gc.drop(host.heap, Value.ref(result));
            return Value.undef;
        };
        return Value.ref(result);
    }
    const slots = host.heap.gpa.alloc(Value, inputs.len) catch {
        gc.drop(host.heap, Value.ref(result));
        return Value.undef;
    };
    for (slots) |*s| s.* = Value.undef;
    // new_combinator takes ownership of result and slots.
    const state = value.new_combinator(host.heap, kind, result, slots) catch {
        host.heap.gpa.free(slots);
        gc.drop(host.heap, Value.ref(result));
        return Value.undef;
    };
    gc.dup(Value.ref(result)); // the script's own ref to the result promise
    for (inputs, 0..) |inp, i| {
        const ip = inp.as(value.Promise);
        job.register_combinator(host.heap, host.jobs, ip, state, @intCast(i)) catch {
            gc.drop(host.heap, Value.ref(result));
            gc.drop(host.heap, Value.ref(state));
            return Value.undef;
        };
    }
    gc.drop(host.heap, Value.ref(state)); // the input reactions now own the state
    return Value.ref(result);
}

fn settle_empty_combinator(host: *Host, result: *value.Promise, kind: value.CombinatorKind) !void {
    if (kind == .race) return; // race([]) never settles
    const items = try host.heap.gpa.alloc(Value, 0);
    const arr = value.new_array(host.heap, items) catch |err| {
        host.heap.gpa.free(items);
        return err;
    };
    const r: Value = Value.ref(arr);
    if (kind == .any) {
        job.reject(host.heap, host.jobs, result, r) catch |err| {
            gc.drop(host.heap, r);
            return err;
        };
    } else {
        job.fulfill(host.heap, host.jobs, result, r) catch |err| {
            gc.drop(host.heap, r);
            return err;
        };
    }
    gc.drop(host.heap, r);
}

fn native_promise_all(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_combinator(@ptrCast(@alignCast(ctx)), args, .all);
}
fn native_promise_race(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_combinator(@ptrCast(@alignCast(ctx)), args, .race);
}
fn native_promise_all_settled(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_combinator(@ptrCast(@alignCast(ctx)), args, .all_settled);
}
fn native_promise_any(ctx: *anyopaque, _: Value, args: []const Value) Value {
    return make_combinator(@ptrCast(@alignCast(ctx)), args, .any);
}

// finalizationRegistry(cleanup): a registry whose cleanup callback fires (with a
// registered held value) once a registered target is collected.
fn native_finalization_registry(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1) return Value.undef;
    gc.dup(args[0]); // the registry owns the callback
    const reg = value.new_finalization_registry(host.heap, args[0]) catch {
        gc.drop(host.heap, args[0]);
        return Value.undef;
    };
    return Value.ref(reg);
}

// registryRegister(reg, target, held): watch `target` weakly; when it is freed,
// `held` is handed to the registry's cleanup callback. A non-GC target (which can
// never be collected) is rejected.
fn native_registry_register(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 3 or !args[0].is(.finalization_registry)) return Value.undef;
    if (!args[1].is_gc()) return Value.undef;
    const reg = args[0].as(value.FinalizationRegistry);
    gc.dup(args[2]); // the cell owns the held value
    reg.cells.append(host.heap.gpa, .{ .target = args[1].header().?, .held = args[2] }) catch {
        gc.drop(host.heap, args[2]);
        return Value.undef;
    };
    return Value.undef;
}

// next(gen, sendValue): resumes a generator coroutine and returns a fresh
// { value, done } object: the script surface for iterating a generator.
fn native_next(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (args.len < 1 or !args[0].is(.coroutine)) return Value.undef;
    assert(args[0].is(.coroutine));
    const coro = args[0].as(value.Coroutine);
    const send: Value = if (args.len > 1) args[1] else Value.undef;
    gc.dup(send); // resume_coroutine consumes the sent value
    // Resume on the build's backend (a comptime branch, so only the selected VM links): the
    // register VM under -Dregister_vm=true, the stack VM otherwise. The outcome structs are
    // distinct per-backend types, so each builds its result object on its own branch.
    if (build_options.register_vm) {
        const outcome = host.vm_reg.?.resume_coroutine(coro, send) catch return Value.undef;
        defer gc.drop(host.heap, outcome.value);
        return make_iter_result(host, outcome.value, outcome.done) catch return Value.undef;
    }
    const outcome = host.vm.resume_coroutine(coro, send) catch return Value.undef;
    defer gc.drop(host.heap, outcome.value);
    return make_iter_result(host, outcome.value, outcome.done) catch return Value.undef;
}

fn make_iter_result(host: *Host, val: Value, done: bool) gc.Error!Value {
    const obj = try value.new_object(host.heap);
    errdefer gc.drop(host.heap, Value.ref(obj));
    gc.dup(val); // the result object owns its own copy of the value
    obj.set_named(host.heap, "value", val) catch |err| {
        gc.drop(host.heap, val);
        return err;
    };
    try obj.set_named(host.heap, "done", Value.from_bool(done));
    return Value.ref(obj);
}

test "engine runs arithmetic, concat, and || through console" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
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
    // Member access on null/undefined is a TypeError (a primitive number instead reads
    // undefined through its kind prototype, so it is not the type-error case here).
    try std.testing.expectError(error.TypeError, engine.run("var x = null; x.field;"));
}

test "engine: array literal, indexing, length, and string length" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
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

test "engine: non-ascii identifier bytes bind and load" {
    const ta = std.testing.allocator;
    try expect_fn_num(ta, "var \xc2\xb5s = 4; var \xe2\x84\x98 = 5; \xc2\xb5s + \xe2\x84\x98", 9);
}

test "engine: arrow IIFE, params, and a closure capturing an outer local" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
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
    try register_console(&engine);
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

test "engine: script-mode top-level locals are observationally identical to REPL globals" {
    const ta = std.testing.allocator;
    // A function-free script: run_script compiles top-level `var`s as frame locals; run
    // keeps them globals. The optimization must not be observable: identical output.
    const src = "var x=5; var y=x+1; var s=0; for(var i=0;i<4;i=i+1){s=s+y;} console.log(s);";
    var g = try Engine.init(ta);
    defer g.deinit();
    try register_console(&g);
    try g.run(src); // REPL/global mode
    var l = try Engine.init(ta);
    defer l.deinit();
    try register_console(&l);
    try l.run_script(src); // script/local mode
    try std.testing.expectEqual(@as(usize, 1), g.console.items.len);
    try std.testing.expectEqualStrings("24", g.console.items[0]);
    try std.testing.expectEqualStrings(g.console.items[0], l.console.items[0]);
    // A script ending in a declaration: the re-loaded completion value must match too
    // (emit_completion must load the binding the same way it was stored).
    var gc2 = try Engine.init(ta);
    defer gc2.deinit();
    try gc2.run("var w = 42;");
    var lc = try Engine.init(ta);
    defer lc.deinit();
    try lc.run_script("var w = 42;");
    try std.testing.expectEqual(@as(f64, 42), gc2.completion().as_number());
    try std.testing.expectEqual(gc2.completion().as_number(), lc.completion().as_number());
    // A single run predeclares top-level vars, so a forward reference sees undefined
    // instead of missing the binding. REPL mode still keeps globals across runs.
    var c = try Engine.init(ta);
    defer c.deinit();
    try register_console(&c);
    try c.run("z; var z = 1;");
    try std.testing.expectEqual(@as(f64, 1), c.completion().as_number());
    try c.run_script("z; var z = 1;");
    try std.testing.expectEqual(@as(f64, 1), c.completion().as_number());
}

test "engine: top-level var hoist does not apply to let or const" {
    const ta = std.testing.allocator;
    const cases = [_][]const u8{
        "x; let x = 1;",
        "x; const x = 1;",
        "x; let [x] = [1];",
        "x; const {x} = {x: 1};",
        "C; class C {}",
    };
    for (cases) |src| {
        var globals = try Engine.init(ta);
        defer globals.deinit();
        try std.testing.expectError(error.ReferenceError, globals.run(src));

        var locals = try Engine.init(ta);
        defer locals.deinit();
        try std.testing.expectError(error.ReferenceError, locals.run_script(src));
    }
}

test "engine: global var hoist preserves existing bindings" {
    const ta = std.testing.allocator;

    var value_engine = try Engine.init(ta);
    defer value_engine.deinit();
    try value_engine.run("var x = 5;");
    try value_engine.run("var x; x");
    try std.testing.expectEqual(@as(f64, 5), value_engine.completion().as_number());
    try value_engine.run("var x;");
    try std.testing.expect(value_engine.completion().is(.undef));
    try value_engine.run("x");
    try std.testing.expectEqual(@as(f64, 5), value_engine.completion().as_number());

    var fn_engine = try Engine.init(ta);
    defer fn_engine.deinit();
    try fn_engine.run("function f(){ return 1; }");
    try fn_engine.run("var f; f()");
    try std.testing.expectEqual(@as(f64, 1), fn_engine.completion().as_number());
}

test "engine: parser synthetic bindings do not persist as globals" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run("var a; [a] = [1]; a");
    try std.testing.expectEqual(@as(f64, 1), engine.completion().as_number());
    try std.testing.expect(engine.globals.get(" d0") == null);

    try engine.run("let {x} = {x: 2}; x");
    try std.testing.expectEqual(@as(f64, 2), engine.completion().as_number());
    try std.testing.expect(engine.globals.get(" d0") == null);
}

test "engine: assignment as a value keeps its result (discard optimization is safe)" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // A statement assignment stores without the value-form dup; but an assignment used as
    // a value (chained, or inside a larger expression) must still leave its result.
    try engine.run(
        \\var x = 0; var y = 0; x = y = 7;
        \\var a = 0; var b = (a = 5) + 1;
        \\console.log(x); console.log(y); console.log(a); console.log(b);
    );
    const want = [_][]const u8{ "7", "7", "5", "6" };
    try std.testing.expectEqual(want.len, engine.console.items.len);
    for (want, 0..) |w, i| try std.testing.expectEqualStrings(w, engine.console.items[i]);
}

test "engine: an unbounded loop hits the instruction budget" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    engine.budget = 200_000; // the bound fires in milliseconds, same check
    // The fuel bound is charged on the loop back-edge (the jump op), not per op;
    // an infinite loop must still terminate with FuelExhausted, not hang.
    const loop = "var i = 0; while (i < 1) { i = i; }";
    try std.testing.expectError(error.FuelExhausted, engine.run(loop));
}

test "engine: a registered native is callable from script" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("sum", &native_sum);
    try engine.run("console.log(sum(2, 3, 4));");
    try std.testing.expectEqualStrings("9", engine.console.items[0]);
}

test "engine: a native invokes a script closure via call_value" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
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
    try register_console(&engine);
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

test "engine: init + register_console clean up on OOM without a leak or double-free" {
    // Inject an allocation failure at each step of init (the scratch buffer) and of
    // register_console (the console object, its shape/slots, the global registration).
    // Each failing path must release the console object exactly once: a double-free trips a
    // gc ref_count assert, a leak trips the heap.deinit live_count assert.
    var i: usize = 0;
    while (i < 24) : (i += 1) {
        var fa = std.testing.FailingAllocator.init(std.testing.allocator, .{ .fail_index = i });
        var engine = Engine.init(fa.allocator()) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        defer engine.deinit();
        register_console(&engine) catch |err| {
            try std.testing.expectEqual(error.OutOfMemory, err);
            continue;
        };
        break; // init and register both succeeded: every earlier alloc was covered
    }
}

test "engine: a transient heap value returns to baseline; a top-level var persists" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // Baseline is the one registered console object.
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    // A transient expression with no top-level var binding the heap value
    // unwinds to the baseline at run end: the array is freed by refcount.
    try engine.run("console.log([1, 2, 3].length);");
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    // A heap value passed to a native via a plain call (the native borrows it),
    // still transient, still freed at run end.
    try engine.define_native("arrayLen", &native_array_len);
    try engine.run("console.log(arrayLen([1, 2, 3]));");
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());

    // A top-level `var` is a global: the array it holds persists past the
    // run (count grows to 2: console + the array) and accumulates across runs.
    try engine.run("var a = [1, 2, 3]; console.log(a.length);");
    try std.testing.expectEqual(@as(u32, 2), engine.gc_object_count());

    // A second top-level var holding a heap value accumulates onto the globals.
    try engine.run("var b = [4, 5]; console.log(b.length);");
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());

    // Reassigning a global to a non-heap value frees the array it held:
    // assignment to a global emits store_global, which drops the old value.
    try engine.run("a = 0;");
    try std.testing.expectEqual(@as(u32, 2), engine.gc_object_count());

    // The persisted globals are freed at engine.deinit(); the defer above
    // asserts the heap empties.
}

test "engine: a top-level var persists across run() calls in one engine" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // A top-level `var` compiles to store_global, so it lives in the engine's
    // globals map and survives into the next run (the REPL-line semantics).
    try engine.run("var a = 1;");
    try std.testing.expectEqual(@as(usize, 0), engine.console.items.len);
    // A second run, sharing the same engine, reads the global set by the first.
    try engine.run("console.log(a);");
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("1", engine.console.items[0]);
    // Reassigning it across a run is a global store too; the next run sees it.
    try engine.run("a = a + 41;");
    try engine.run("console.log(a);");
    try std.testing.expectEqualStrings("42", engine.console.items[0]);
}

test "engine: a closure persists across runs and dispatches valid bytecode" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    // A closure stored as a global outlives the run that compiled it: its proto's
    // chunk lives in a refcounted Program, not the per-run scratch arena the next run
    // resets. If it did not, g's compile would clobber f's bytecode and f(g(10)) would
    // return 40 (g(20)) instead of 21 (f(20)). The per-line runs force the reset
    // between define and call (a single buffered run would not).
    try engine.run("var f = (x) => x + 1;");
    try engine.run("var g = (n) => n * 2;");
    try engine.run("f(g(10));");
    try std.testing.expectEqual(@as(f64, 21), engine.completion().as_number());
    // A deeper cross-run chain through several persisted closures.
    try engine.run("var h = (a) => f(g(a));");
    try engine.run("h(5);");
    try std.testing.expectEqual(@as(f64, 11), engine.completion().as_number());
    // The programs (and their arenas) free at deinit when the global closures drop;
    // the testing allocator asserts no leak.
}

test "engine: a heap string in a global or array survives the arena reset" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // A string is a refcounted heap value, so one stored in a global (or inside a
    // persisted array) outlives the per-run scratch arena that produced it; bytes
    // borrowed from the arena would dangle after the next run's reset.
    try engine.run(
        \\var s = "hello_world";
    );
    try engine.run(
        \\var a = ["keepme"];
    );
    // A concatenation result is itself a heap string and persists as a global.
    try engine.run(
        \\var c = "ab" + "cd";
    );
    // An intervening allocation-heavy run reuses and overwrites the scratch arena
    // that produced the strings above.
    try engine.run(
        \\var junk = "aaaaaaaaaaaaaaaa" + "bbbbbbbbbbbbbbbb";
    );
    // A later run, after every producing arena has reset, reads them all back
    // intact (the console clears each run, so these three logs accumulate here).
    try engine.run(
        \\console.log(s);
        \\console.log(a[0]);
        \\console.log(c + a[0]);
    );
    try std.testing.expectEqual(@as(usize, 3), engine.console.items.len);
    try std.testing.expectEqualStrings("hello_world", engine.console.items[0]);
    try std.testing.expectEqualStrings("keepme", engine.console.items[1]);
    try std.testing.expectEqualStrings("abcdkeepme", engine.console.items[2]);
    // Live user objects: console, the array a, c, junk = 4. The string literals s and
    // a[0] ("hello_world", "keepme") are interned in the engine-durable pool, so they
    // are excluded from the user count (like shapes); c and junk are concatenation
    // results (fresh, not literals), so they count. Everything frees at engine.deinit()
    // (the defer's live_count == 0 assert catches a leak).
    try std.testing.expectEqual(@as(u32, 4), engine.gc_object_count());
}

test "engine: the top-level completion value is the last statement's value" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    // A bare expression's completion is its value.
    try engine.run("1 + 2;");
    try std.testing.expectEqual(@as(f64, 3), engine.completion().as_number());
    // `var x = init` echoes the declared value (Bun-style), not undefined.
    try engine.run("var s = 100;");
    try std.testing.expectEqual(@as(f64, 100), engine.completion().as_number());
    // An assignment expression yields the assigned value.
    try engine.run("s = 7;");
    try std.testing.expectEqual(@as(f64, 7), engine.completion().as_number());
    // A string literal's completion is a heap string that survives the arena reset.
    try engine.run(
        \\"hi";
    );
    try std.testing.expectEqualStrings("hi", engine.completion().as(value.String).bytes);
    // A declaration without an initializer, a loop, and an empty run -> undefined.
    try engine.run("var u;");
    try std.testing.expect(engine.completion().is(.undef));
    try engine.run("while (0) { s = 1; }");
    try std.testing.expect(engine.completion().is(.undef));
    try engine.run("");
    try std.testing.expect(engine.completion().is(.undef));
}

test "engine: true / false / null literals evaluate and are truthy-correct" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run("true;");
    try std.testing.expect(engine.completion().is(.boolean) and engine.completion().as_bool());
    try engine.run("false;");
    try std.testing.expect(engine.completion().is(.boolean) and !engine.completion().as_bool());
    try engine.run("null;");
    try std.testing.expect(engine.completion().is(.nul));
    // Truthiness drives control flow: true / a non-null value take the branch, false
    // and null do not. `_` echoes the taken branch's last value.
    try engine.run("if (true) { 1; } else { 2; }");
    try engine.run("var t = 0; if (false) { t = 1; } t;");
    try std.testing.expectEqual(@as(f64, 0), engine.completion().as_number());
    try engine.run("var n = 0; if (null) { n = 1; } n;");
    try std.testing.expectEqual(@as(f64, 0), engine.completion().as_number());
}

test "engine: const rejects reassignment; let and var allow it" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    // let is reassignable; the declared value reads back.
    try engine.run("let x = 5; x = 7; x;");
    try std.testing.expectEqual(@as(f64, 7), engine.completion().as_number());
    try engine.run("const c = 10; c;");
    try std.testing.expectEqual(@as(f64, 10), engine.completion().as_number());
    // Reassigning a const declared in the same run is a compile error (the run
    // mutates nothing: it never reaches the VM). A local const is rejected too.
    try std.testing.expectError(error.AssignToConst, engine.run("const k = 1; k = 2;"));
    const local = "var f = async function() { const j = 1; j = 2; }; f();";
    try std.testing.expectError(error.AssignToConst, engine.run(local));
}

test "engine: ternary selects a branch; typeof names the type" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run("(1 < 2) ? 10 : 20;");
    try std.testing.expectEqual(@as(f64, 10), engine.completion().as_number());
    try engine.run("false ? 1 : 2;");
    try std.testing.expectEqual(@as(f64, 2), engine.completion().as_number());
    // typeof yields the JS type string; typeof null is the historic "object".
    try engine.run("typeof 5;");
    try std.testing.expectEqualStrings("number", engine.completion().as(value.String).bytes);
    try engine.run("typeof null;");
    try std.testing.expectEqualStrings("object", engine.completion().as(value.String).bytes);
    try engine.run("var f = (x) => x; typeof f;");
    try std.testing.expectEqualStrings("function", engine.completion().as(value.String).bytes);
}

test "engine: compound assignment and ++/-- update a binding" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try engine.run("var x = 5; x += 3; x;");
    try std.testing.expectEqual(@as(f64, 8), engine.completion().as_number());
    try engine.run("var a = 10; a -= 2; a *= 3; a;");
    try std.testing.expectEqual(@as(f64, 24), engine.completion().as_number());
    try engine.run("var p = 4; p **= .5; p;");
    try std.testing.expectEqual(@as(f64, 2), engine.completion().as_number());
    // += concatenates when an operand is a string (it follows the `+` rule).
    try engine.run("var s = \"a\"; s += \"b\"; s;");
    try std.testing.expectEqualStrings("ab", engine.completion().as(value.String).bytes);
    // Prefix yields the new value, postfix the old.
    try engine.run("var i = 5; ++i;");
    try std.testing.expectEqual(@as(f64, 6), engine.completion().as_number());
    try engine.run("var j = 5; j++;");
    try std.testing.expectEqual(@as(f64, 5), engine.completion().as_number());
    try engine.run("var sum = 0; for (var n = 0; n < 5; n++) sum += n; sum;");
    try std.testing.expectEqual(@as(f64, 10), engine.completion().as_number());
    try std.testing.expectError(error.AssignToConst, engine.run("const c = 1; c++;"));
}

test "engine: undefined literal, arrow block bodies, and return" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    // undefined is a literal value, not an identifier.
    try engine.run("typeof undefined;");
    try std.testing.expectEqualStrings("undefined", engine.completion().as(value.String).bytes);
    try engine.run("var u; u === undefined;");
    try std.testing.expect(engine.completion().as_bool());
    // Arrow block body with an explicit return.
    try engine.run("var f = (n) => { var d = n * 2; return d + 1; }; f(10);");
    try std.testing.expectEqual(@as(f64, 21), engine.completion().as_number());
    // Early return from inside a loop.
    const early = "var first = (cap) => { var i = 0;" ++
        " while (i < 99) { if (i > cap) return i; i = i + 1; } return -1; }; first(5);";
    try engine.run(early);
    try std.testing.expectEqual(@as(f64, 6), engine.completion().as_number());
    // Recursion needs return + block bodies.
    const fib = "var fib = (n) => { if (n < 2) return n;" ++
        " return fib(n - 1) + fib(n - 2); }; fib(10);";
    try engine.run(fib);
    try std.testing.expectEqual(@as(f64, 55), engine.completion().as_number());
    // Expression-body arrows still work.
    try engine.run("var sq = (x) => x * x; sq(6);");
    try std.testing.expectEqual(@as(f64, 36), engine.completion().as_number());
    // return at the top level is a syntax error.
    try std.testing.expectError(error.ReturnOutsideFunction, engine.run("return 5;"));
}

test "engine: object literals, property read, and property write" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // Two transient object literals: read a property from each, then they are
    // unreachable and freed: the heap returns to the console baseline (shapes excluded).
    try engine.run("({a: 1, b: 2}).a + ({a: 1, b: 2}).b;");
    try std.testing.expectEqual(@as(f64, 3), engine.completion().as_number());
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());
    // Property write: a new key, then an overwrite; assignment yields the stored value.
    try engine.run("var p = {}; p.x = 5; p.x = p.x + 4;");
    try std.testing.expectEqual(@as(f64, 9), engine.completion().as_number());
    // Sibling objects share a shape but keep independent slots.
    try engine.run("var a = {x: 1}; var b = {x: 2}; b.x = 7; a.x + b.x;");
    try std.testing.expectEqual(@as(f64, 8), engine.completion().as_number());
    // A missing property reads undefined; setting on a primitive is dropped (sloppy), on
    // null a TypeError.
    try engine.run("({a: 1}).z;");
    try std.testing.expect(engine.completion().is(.undef));
    try engine.run("var n = 3; n.x = 1;");
    try std.testing.expectError(error.TypeError, engine.run("var u = null; u.x = 1;"));
}

test "engine: the property inline cache warms, hits, and re-resolves across shapes" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // A monomorphic read site in a loop: warms once, then hits.
    try engine.run("var o = {a: 5}; var s = 0; for (var i = 0; i < 4; i = i + 1) s = s + o.a; s;");
    try std.testing.expectEqual(@as(f64, 20), engine.completion().as_number());
    // One get_prop site seeing two layouts must re-resolve, never false-hit: in {v} the
    // key v is slot 0, in {w, v} it is slot 1. A stale slot would return w's value.
    try engine.run("var f = (x) => x.v; var a = {v: 1}; var b = {w: 0, v: 2}; f(a) + f(b) + f(a);");
    try std.testing.expectEqual(@as(f64, 4), engine.completion().as_number());
    // A monomorphic write site in a loop: warms once, then overwrites in place.
    try engine.run("var p = {n: 0}; for (var i = 0; i < 3; i = i + 1) p.n = p.n + 2; p.n;");
    try std.testing.expectEqual(@as(f64, 6), engine.completion().as_number());
}

test "engine: polymorphic get_prop over three shapes warms three ways" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // a{v}, b{w,v}, c{x,y,v} rotate one get site -> ways 0,1,2 fill, never megamorphic;
    // from iteration 2 every o.v hits in the unrolled scan. 10 * (1+2+3) = 60.
    try engine.run(
        \\var f = (o) => o.v;
        \\var a = {v: 1}; var b = {w: 0, v: 2}; var c = {x: 0, y: 0, v: 3};
        \\var s = 0;
        \\for (var i = 0; i < 10; i = i + 1) { s = s + f(a) + f(b) + f(c); }
        \\console.log(s);
    );
    try std.testing.expectEqualStrings("60", engine.console.items[0]);
}

test "engine: megamorphic get_prop past the way cap stays correct" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // 5 distinct shapes rotate one site (> ic_poly_ways=4): ways fill to 4, the 5th pays
    // find_slot each access, the 4 warmed shapes keep hitting. 3 * (1+2+3+4+5) = 45.
    try engine.run(
        \\var g = (o) => o.v;
        \\var o1 = {v: 1}; var o2 = {a: 0, v: 2}; var o3 = {a: 0, b: 0, v: 3};
        \\var o4 = {a: 0, b: 0, c: 0, v: 4}; var o5 = {a: 0, b: 0, c: 0, d: 0, v: 5};
        \\var s = 0;
        \\for (var i = 0; i < 3; i = i + 1) { s = s + g(o1) + g(o2) + g(o3) + g(o4) + g(o5); }
        \\console.log(s);
    );
    try std.testing.expectEqualStrings("45", engine.console.items[0]);
}

test "engine: polymorphic set_prop over three shapes shares the ways" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // One set site sees p{v}, q{w,v}, r{x,y,v}: each is an own overwrite (no transition),
    // exercising the N-way set hit + warm. Read-back proves correctness + no leak.
    try engine.run(
        \\var set9 = (o) => { o.v = 9; };
        \\var p = {v: 1}; var q = {w: 0, v: 2}; var r = {x: 0, y: 0, v: 3};
        \\for (var i = 0; i < 5; i = i + 1) { set9(p); set9(q); set9(r); }
        \\console.log(p.v + q.v + r.v);
    );
    try std.testing.expectEqualStrings("27", engine.console.items[0]);
}

test "engine: intrinsic prototype methods on objects, strings, and arrays" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_prototypes(&engine);
    // Object.prototype.hasOwnProperty / toString.
    try engine.run("({a: 1}).hasOwnProperty(\"a\");");
    try std.testing.expect(engine.completion().as_bool());
    try engine.run("({a: 1}).hasOwnProperty(\"z\");");
    try std.testing.expect(!engine.completion().as_bool());
    try engine.run("({}).toString();");
    const ts = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("[object Object]", ts);
    // String.prototype, plus the exotic length that needs no prototype.
    try engine.run("\"abc\".toUpperCase();");
    try std.testing.expectEqualStrings("ABC", engine.completion().as(value.String).bytes);
    try engine.run("\"abcb\".indexOf(\"b\");");
    try std.testing.expectEqual(@as(f64, 1), engine.completion().as_number());
    try engine.run("\"hello\".length;");
    try std.testing.expectEqual(@as(f64, 5), engine.completion().as_number());
    // Array.prototype + this-binding: push mutates the receiver, pop transfers it out.
    try engine.run("var a = [1, 2]; a.push(9); a[2];");
    try std.testing.expectEqual(@as(f64, 9), engine.completion().as_number());
    try engine.run("a.pop();");
    try std.testing.expectEqual(@as(f64, 9), engine.completion().as_number());
    try engine.run("a.length;");
    try std.testing.expectEqual(@as(f64, 2), engine.completion().as_number());
    // The depth-1 proto IC: a method read in a loop warms once, then hits.
    try engine.run("var o2={};var s=\"\";for(var i=0;i<3;i=i+1)s=o2.toString();s;");
    const loop_s = engine.completion().as(value.String).bytes;
    try std.testing.expectEqualStrings("[object Object]", loop_s);
}

test "engine: an unregistered prototype leaves methods undefined, the exotic length stays" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_object_proto(&engine); // string proto deliberately omitted
    try engine.run("\"x\".toUpperCase;");
    try std.testing.expect(engine.completion().is(.undef));
    try engine.run("\"x\".length;"); // the exotic own length works without a prototype
    try std.testing.expectEqual(@as(f64, 1), engine.completion().as_number());
    try std.testing.expectError(error.NotCallable, engine.run("\"x\".toUpperCase();"));
    // The registered object prototype still resolves.
    try engine.run("({a: 1}).hasOwnProperty(\"a\");");
    try std.testing.expect(engine.completion().as_bool());
}

test "engine: bind_completion exposes the last value as a global, skipping undefined" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    // After a value-producing run, bind_completion makes the REPL `_` global
    // reference the value, so the next line can use it.
    try engine.run("40 + 2;");
    try engine.bind_completion();
    try engine.run("_ + 1;");
    try engine.bind_completion();
    try engine.run("_;");
    try std.testing.expectEqual(@as(f64, 43), engine.completion().as_number());
    // A heap value is dup'd into `_` (refcount-correct; both refs free at deinit).
    try engine.run(
        \\"keep";
    );
    try engine.bind_completion();
    try engine.run("_;");
    try std.testing.expectEqualStrings("keep", engine.completion().as(value.String).bytes);
    // An undefined completion does not rebind `_`; it keeps its last value.
    try engine.run("var u;");
    try engine.bind_completion();
    try engine.run("_;");
    try std.testing.expectEqualStrings("keep", engine.completion().as(value.String).bytes);
}

test "engine: binary arithmetic, precedence, unary minus, and IEEE edge cases" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    const cases = [_]struct { src: []const u8, want: f64 }{
        .{ .src = "7 - 3;", .want = 4 },
        .{ .src = "8 / 2;", .want = 4 },
        .{ .src = "9 % 4;", .want = 1 },
        .{ .src = "10 % 3;", .want = 1 },
        .{ .src = "2 + 3 * 4;", .want = 14 }, // * binds tighter than +
        .{ .src = "20 - 12 / 3;", .want = 16 }, // / binds tighter than -
        .{ .src = "-7 % 3;", .want = -1 }, // truncated remainder keeps the sign
        .{ .src = "(1 < 2) * 5;", .want = 5 }, // ToNumber coercion (boolean -> 1)
    };
    for (cases) |c| {
        try engine.run(c.src);
        try std.testing.expectEqual(c.want, engine.completion().as_number());
    }
    // Unary minus binds tighter than the binary operators: (-x) + 2.
    try engine.run("var x = 5;");
    try engine.run("-x + 2;");
    try std.testing.expectEqual(@as(f64, -3), engine.completion().as_number());
    // A numeric string coerces; a non-numeric one is NaN.
    try engine.run(
        \\"3" * 2;
    );
    try std.testing.expectEqual(@as(f64, 6), engine.completion().as_number());
    // f64 IEEE: x/0 is Infinity, 0/0 and n%0 are NaN.
    try engine.run("10 / 0;");
    try std.testing.expectEqual(std.math.inf(f64), engine.completion().as_number());
    try engine.run("-10 / 0;");
    try std.testing.expectEqual(-std.math.inf(f64), engine.completion().as_number());
    try engine.run("0 / 0;");
    try std.testing.expect(std.math.isNan(engine.completion().as_number()));
    try engine.run("5 % 0;");
    try std.testing.expect(std.math.isNan(engine.completion().as_number()));
    try engine.run(
        \\"abc" * 2;
    );
    try std.testing.expect(std.math.isNan(engine.completion().as_number()));
    // String ToNumber tracks JS where it diverges from Zig's parseFloat: a `_`
    // separator is NaN, the capitalized Infinity word coerces, lowercase is NaN.
    try engine.run(
        \\"1_000" * 1;
    );
    try std.testing.expect(std.math.isNan(engine.completion().as_number()));
    try engine.run(
        \\"Infinity" * 1;
    );
    try std.testing.expectEqual(std.math.inf(f64), engine.completion().as_number());
    try engine.run(
        \\"inf" * 1;
    );
    try std.testing.expect(std.math.isNan(engine.completion().as_number()));
    // Non-finite results print the JS spellings, not Zig's inf / nan.
    try engine.run("console.log(1 / 0);");
    try std.testing.expectEqualStrings("Infinity", engine.console.items[0]);
    try engine.run("console.log(-1 / 0);");
    try std.testing.expectEqualStrings("-Infinity", engine.console.items[0]);
    try engine.run("console.log(0 / 0);");
    try std.testing.expectEqualStrings("NaN", engine.console.items[0]);
}

test "engine: bitwise and shift operators match both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(5 & 3)", "1" },
        .{ "String(5 | 2)", "7" },
        .{ "String(5 ^ 1)", "4" },
        .{ "String(~5)", "-6" },
        .{ "String(1 << 5)", "32" },
        .{ "String(-8 >> 1)", "-4" },
        .{ "String(-1 >>> 0)", "4294967295" },
        .{ "String(1 | 2 & 0)", "1" },
        .{ "var x=1;x<<=5;String(x)", "32" },
        .{ "var x=-1;x>>>=0;String(x)", "4294967295" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "engine: errors carry a positioned message, not a bare name" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    const has = struct {
        fn f(msg: ?[]const u8, needle: []const u8) bool {
            return msg != null and std.mem.indexOf(u8, msg.?, needle) != null;
        }
    }.f;
    // A parse error: what (unexpected token) and where (the `)` is at column 5).
    try std.testing.expectError(error.UnexpectedToken, engine.run("1 + )"));
    try std.testing.expect(has(engine.err_message, "unexpected token"));
    try std.testing.expect(has(engine.err_message, "line 1, column 5"));
    // A lexer error: an unexpected byte at its column.
    try std.testing.expectError(error.UnexpectedChar, engine.run("  @"));
    try std.testing.expect(has(engine.err_message, "unexpected character"));
    try std.testing.expect(has(engine.err_message, "line 1, column 3"));
    // Malformed leading-dot numeric input leaves trailing tokens and fails syntax, not as 0.
    try std.testing.expectError(error.UnexpectedChar, engine.run(".5.6"));
    try std.testing.expect(has(engine.err_message, "unexpected character"));
    // A position on a later line.
    try std.testing.expectError(error.UnexpectedToken, engine.run("var a = 1;\n)"));
    try std.testing.expect(has(engine.err_message, "line 2, column 1"));
    // A runtime error keeps the VM's specific message (it names the variable).
    try std.testing.expectError(error.ReferenceError, engine.run("missing;"));
    try std.testing.expect(has(engine.err_message, "missing is not defined"));
    // A successful run clears the message.
    try engine.run("1 + 1;");
    try std.testing.expect(engine.err_message == null);
}

test "engine: a var inside a function stays a frame local, not a global" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    // A `var` (and a param) inside a function is a frame local - it does not
    // leak into the globals map. Here the arrow's body `var` and its param `x`
    // never become globals: referencing them from the top level after the call is
    // a ReferenceError, and the heap returns to baseline (only the arrow closure,
    // a global, persists; its array local is freed when the call's frame unwinds).
    try engine.run(
        \\var f = (x) => x[0] + x[1];
        \\console.log(f([3, 4]));
    );
    try std.testing.expectEqualStrings("7", engine.console.items[0]);
    // The function's param/local did not leak: only `f` (the closure) persists as
    // a global. With console that is 2; the argument array was freed at frame exit.
    try std.testing.expectEqual(@as(u32, 2), engine.gc_object_count());
    // The local name is invisible at the top level - it was never a global.
    try std.testing.expectError(error.ReferenceError, engine.run("console.log(x);"));
}

test "engine: a WeakRef is created, dereferenced, and freed via the VM" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("weakRef", &native_weak_ref);
    try engine.define_native("deref", &native_deref);
    try engine.run(
        \\var o = [10, 20, 30];
        \\var w = weakRef(o);
        \\console.log(deref(w).length);
    );
    try std.testing.expectEqualStrings("3", engine.console.items[0]);
    // The top-level vars `o` (the array) and `w` (the weak ref) are globals
    // and persist past the run; with console that is 3. Both free at deinit.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "engine: the cross-engine compute script yields the expected line" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    try register_console(&engine);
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

test "engine: a Promise reaction runs as a microtask after sync code" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.define_native("promiseThen", &native_promise_then);
    try engine.run(
        \\var p = promiseResolve(10);
        \\promiseThen(p, (v) => console.log(v + 1));
        \\console.log("sync");
    );
    try std.testing.expect(engine.has_pending_jobs());
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 2), engine.console.items.len);
    try std.testing.expectEqualStrings("sync", engine.console.items[0]);
    try std.testing.expectEqualStrings("11", engine.console.items[1]);
    // The top-level var `p` (the resolved promise) persists as a global; with
    // console that is 2. It frees at deinit.
    try std.testing.expectEqual(@as(u32, 2), engine.gc_object_count());
}

test "engine: microtasks run in FIFO registration order, after sync" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.define_native("promiseThen", &native_promise_then);
    try engine.run(
        \\promiseThen(promiseResolve(1), (v) => console.log(v));
        \\promiseThen(promiseResolve(2), (v) => console.log(v));
        \\console.log("sync");
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 3), engine.console.items.len);
    try std.testing.expectEqualStrings("sync", engine.console.items[0]);
    try std.testing.expectEqualStrings("1", engine.console.items[1]);
    try std.testing.expectEqualStrings("2", engine.console.items[2]);
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());
}

test "engine: a then-chain threads the value through each microtask" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.define_native("promiseThen", &native_promise_then);
    try engine.run(
        \\var p = promiseThen(promiseResolve(5), (v) => v + 10);
        \\promiseThen(p, (v) => console.log(v));
        \\console.log("sync");
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 2), engine.console.items.len);
    try std.testing.expectEqualStrings("sync", engine.console.items[0]);
    try std.testing.expectEqualStrings("15", engine.console.items[1]);
    // The top-level var `p` (the chained promise) persists as a global; with
    // console that is 2. It frees at deinit.
    try std.testing.expectEqual(@as(u32, 2), engine.gc_object_count());
}

test "engine: run() with an undrained microtask queue fails fast" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.define_native("promiseThen", &native_promise_then);
    try engine.run("promiseThen(promiseResolve(1), (v) => console.log(v));");
    try std.testing.expect(engine.has_pending_jobs());
    // A second run before draining must fail fast, never silently corrupt the
    // arena the pending job still references.
    try std.testing.expectError(error.PendingJobs, engine.run("console.log(2);"));
    // Draining, then running, succeeds.
    try engine.run_pending_jobs();
    try engine.run("console.log(2);");
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("2", engine.console.items[0]);
}

test "engine: a generator yields its values through next()" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("next", &native_next);
    try engine.run(
        \\var g = function*() { yield 1; yield 2; };
        \\var it = g();
        \\var a = next(it);
        \\var b = next(it);
        \\var c = next(it);
        \\console.log(a.value);
        \\console.log(a.done);
        \\console.log(b.value);
        \\console.log(c.done);
    );
    try std.testing.expectEqual(@as(usize, 4), engine.console.items.len);
    try std.testing.expectEqualStrings("1", engine.console.items[0]);
    try std.testing.expectEqualStrings("false", engine.console.items[1]);
    try std.testing.expectEqualStrings("2", engine.console.items[2]);
    try std.testing.expectEqualStrings("true", engine.console.items[3]);
    // The top-level vars persist as globals - `g` (closure), `it` (generator
    // iterator), and the three result objects `a`/`b`/`c`. With console that is 6.
    try std.testing.expectEqual(@as(u32, 6), engine.gc_object_count());
}

test "engine: a generator threads the sent value through yield" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("next", &native_next);
    try engine.run(
        \\var g = function*(x) { var y = yield x + 1; yield y + 1; };
        \\var it = g(10);
        \\var a = next(it);
        \\var b = next(it, 100);
        \\console.log(a.value);
        \\console.log(b.value);
    );
    try std.testing.expectEqual(@as(usize, 2), engine.console.items.len);
    try std.testing.expectEqualStrings("11", engine.console.items[0]);
    try std.testing.expectEqualStrings("101", engine.console.items[1]);
    // The top-level vars persist as globals - `g` (closure), `it` (generator
    // iterator), and the two result objects `a`/`b`. With console that is 5.
    try std.testing.expectEqual(@as(u32, 5), engine.gc_object_count());
}

test "engine: yield outside a generator is a compile error" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try std.testing.expectError(error.YieldOutsideGenerator, engine.run("var x = yield 1;"));
}

test "engine: deep expression chains hit the nesting cap, not native recursion" {
    const ta = std.testing.allocator;
    var engine = try Engine.init(ta);
    defer engine.deinit();
    var buf: std.ArrayList(u8) = .empty;
    defer buf.deinit(ta);

    // 300 nested yields exceed parse_depth_max (128) at parse time, before the
    // compiler's yield-outside-generator check, so the parser, not the compiler,
    // must reject it (the parser's recursion is the unbounded one).
    try buf.appendSlice(ta, "var x = ");
    var i: u32 = 0;
    while (i < 300) : (i += 1) try buf.appendSlice(ta, "yield ");
    try buf.appendSlice(ta, "1;");
    try std.testing.expectError(error.NestingTooDeep, engine.run(buf.items));

    // A deep `!` chain re-enters parse_unary; it must hit the cap too.
    buf.clearRetainingCapacity();
    try buf.appendSlice(ta, "var y = ");
    i = 0;
    while (i < 300) : (i += 1) try buf.appendSlice(ta, "!");
    try buf.appendSlice(ta, "1;");
    try std.testing.expectError(error.NestingTooDeep, engine.run(buf.items));

    // Nested class heritage recurses outside the expression grammar (the class
    // tail re-enters it); it must carry the same cap: unbounded, it overflows
    // the native stack instead of erroring.
    buf.clearRetainingCapacity();
    try buf.appendSlice(ta, "var z = ");
    i = 0;
    while (i < 300) : (i += 1) try buf.appendSlice(ta, "class extends ");
    try buf.appendSlice(ta, "class {}");
    i = 0;
    while (i < 300) : (i += 1) try buf.appendSlice(ta, " {}");
    try buf.appendSlice(ta, ";");
    try std.testing.expectError(error.NestingTooDeep, engine.run(buf.items));
}

test "engine: async/await resumes after the awaited promise, as a microtask" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.run(
        \\var p = promiseResolve(10);
        \\var f = async function() { var x = await p; console.log(x); console.log("done"); };
        \\f();
        \\console.log("sync");
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 3), engine.console.items.len);
    try std.testing.expectEqualStrings("sync", engine.console.items[0]);
    try std.testing.expectEqualStrings("10", engine.console.items[1]);
    try std.testing.expectEqualStrings("done", engine.console.items[2]);
    // The top-level vars `p` (promise) and `f` (the async closure) persist as
    // globals; with console that is 3. They free at deinit.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "engine: an await chain threads values through microtasks" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.run(
        \\var f = async function() {
        \\  var a = await promiseResolve(1);
        \\  var b = await promiseResolve(a + 10);
        \\  console.log(b);
        \\};
        \\f();
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("11", engine.console.items[0]);
    // The top-level var `f` (the async closure) persists as a global; with
    // console and the run's completion value (f()'s returned promise) that is 3.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "engine: awaiting a non-promise resumes on the next tick" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.run(
        \\var f = async function() { var x = await 7; console.log(x); };
        \\f();
        \\console.log("sync");
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 2), engine.console.items.len);
    try std.testing.expectEqualStrings("sync", engine.console.items[0]);
    try std.testing.expectEqualStrings("7", engine.console.items[1]);
    // The top-level var `f` (the async closure) persists as a global; with
    // console that is 2. It frees at deinit.
    try std.testing.expectEqual(@as(u32, 2), engine.gc_object_count());
}

test "engine: a rejected await abandons the async body, leak-free" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseReject", &native_promise_reject);
    try engine.run(
        \\var p = promiseReject(0);
        \\var f = async function() { await p; console.log("unreached"); };
        \\f();
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 0), engine.console.items.len);
    // The top-level vars `p` (the rejected promise) and `f` (the async closure)
    // persist as globals; with console and the run's completion (f()'s returned
    // promise) that is 4. They free at deinit.
    try std.testing.expectEqual(@as(u32, 4), engine.gc_object_count());
}

test "engine: await outside an async function is a compile error" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try std.testing.expectError(error.AwaitOutsideAsync, engine.run("var x = await 1;"));
}

test "engine: await binds tighter than binary operators" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.run(
        \\var f = async function() { console.log(await promiseResolve(2) + 1); };
        \\f();
    );
    try engine.run_pending_jobs();
    // (await p) + 1 = 3, not "[object Promise]1".
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("3", engine.console.items[0]);
    // The top-level var `f` (the async closure) persists as a global; with
    // console and the run's completion (f()'s returned promise) that is 3.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "engine: a retained never-settling async coroutine frees at teardown" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit(); // the teardown collection must reclaim the cycle, no panic
    try engine.define_native("pending", &native_pending);
    try engine.run(
        \\var p = pending();
        \\var f = async function() { await p; console.log("never"); };
        \\var keep = f();
    );
    // p <-> coroutine is a live, unreachable cycle (p never settles); only the
    // cycle collector at deinit can reclaim it.
    try std.testing.expect(engine.gc_object_count() > 1);
    try std.testing.expectEqual(@as(usize, 0), engine.console.items.len);
}

/// Installs the promise surface (resolve/reject/then/catch + the four
/// combinators) as globals. The embedding C ABI calls this so a hosted script
/// can build promise graphs the host then drains.
pub fn register_promise_natives(engine: *Engine) !void {
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.define_native("promiseReject", &native_promise_reject);
    try engine.define_native("promiseThen", &native_promise_then);
    try engine.define_native("promiseCatch", &native_promise_catch);
    try engine.define_native("promiseAll", &native_promise_all);
    try engine.define_native("promiseRace", &native_promise_race);
    try engine.define_native("promiseAllSettled", &native_promise_all_settled);
    try engine.define_native("promiseAny", &native_promise_any);
}

// The built-in registrars take the narrow (globals, heap) pieces so a built-in file never
// imports engine.zig (the cycle). These thin *Engine wrappers are the public host-facing
// surface (root.zig re-exports them) and the rows register_std aggregates: each forwards to
// its built-in module's register_<name>. A build that calls no registrar links none of the
// built-in's code (dead-code elimination), so the footprint is pay-for-what-you-use.

/// Registers the `Math` namespace (floor/ceil/round/abs/sqrt/pow/min/max) as a global.
pub fn register_math(engine: *Engine) !void {
    try math_b.register_math(&engine.globals, &engine.heap);
}

/// Registers the `console` global (console.log appends to the engine's capture buffer).
pub fn register_console(engine: *Engine) !void {
    try console_b.register_console(&engine.globals, &engine.heap);
}

/// Installs an intrinsic prototype for a kind into heap.kind_proto, which owns the one
/// ref (dropped at deinit). get_prop on a value of that kind resolves inherited methods
/// through it. Opt-in: a host that omits a registrar leaves the slot null, so `x.foo`
/// is a clean undefined / TypeError and the unregistered methods are DCE'd.
pub fn register_object_proto(engine: *Engine) !void {
    try object_b.register_object_proto(&engine.heap);
}
pub fn register_array_proto(engine: *Engine) !void {
    try array_b.register_array_proto(&engine.heap);
}
pub fn register_string_proto(engine: *Engine) !void {
    try string_b.register_string_proto(&engine.heap);
}

/// The intrinsic prototype bundle (Object/Array/String).
pub fn register_prototypes(engine: *Engine) !void {
    try register_object_proto(engine);
    try register_array_proto(engine);
    try register_string_proto(engine);
}

/// Registers the `String` global (String(x) coerces to a primitive string, new String(x)
/// builds a wrapper), like every host global: opt-in, dead-stripped when unused.
pub fn register_string(engine: *Engine) !void {
    try string_b.register_string(&engine.globals, &engine.heap);
}

/// Registers the `JSON` namespace global (JSON.stringify / JSON.parse), a native namespace
/// object like Math: opt-in, so a host pays for it only when it asks.
pub fn register_json(engine: *Engine) !void {
    try json_b.register_json(&engine.globals, &engine.heap);
}

/// Registers the `Object` constructor global (keys/values/entries/assign/create/...). Its
/// `.prototype` is the intrinsic Object.prototype, building it first if a host omitted it.
pub fn register_object(engine: *Engine) !void {
    try object_b.register_object(&engine.globals, &engine.heap);
}

/// Registers the `Array` constructor global (the isArray static). Its `.prototype` is the
/// intrinsic Array.prototype, building it first if a host omitted it.
pub fn register_array(engine: *Engine) !void {
    try array_b.register_array(&engine.globals, &engine.heap);
}

/// Registers the `Number` global (predicates + constants + parsers), the bare numeric
/// globals (parseInt/parseFloat/isNaN/isFinite), and Number.prototype (wired into kind_proto).
pub fn register_number(engine: *Engine) !void {
    try number_b.register_number(&engine.globals, &engine.heap);
}

/// Registers the `Reflect` global (a namespace object: get/set/has/ownKeys/getPrototypeOf/
/// setPrototypeOf/defineProperty, a reflective layer over the object model).
pub fn register_reflect(engine: *Engine) !void {
    try reflect_b.register_reflect(&engine.globals, &engine.heap);
}

/// Registers the `Boolean` global and Boolean.prototype (toString/valueOf), wired into
/// kind_proto so a primitive boolean resolves its methods.
pub fn register_boolean(engine: *Engine) !void {
    try boolean_b.register_boolean(&engine.globals, &engine.heap);
}

/// Registers the `Symbol` global (the callable Symbol(desc) factory, Symbol.for / Symbol.keyFor,
/// the well-known symbols) and Symbol.prototype, wired into kind_proto so a primitive symbol
/// resolves its methods.
pub fn register_symbol(engine: *Engine) !void {
    try symbol_b.register_symbol(&engine.globals, &engine.heap);
}

/// Registers the `Date` global (the static functions now/parse/UTC). Date.now reads the
/// engine's host-injected time (set_time), never the OS clock.
pub fn register_date(engine: *Engine) !void {
    try date_b.register_date(&engine.globals, &engine.heap);
}

/// Registers the generator prototype used by generator-function closures.
pub fn register_generator(engine: *Engine) !void {
    try generator_b.register_generator(&engine.heap);
}

/// Registers the RegExp global constructor and its bounded Pike-VM matcher.
pub fn register_regexp(engine: *Engine) !void {
    try regexp_b.register_regexp(&engine.globals, &engine.heap);
}

/// Installs the `Function` global plus the intrinsic Function.prototype (call/apply/bind/
/// toString), wired into kind_proto[.closure] so a closure resolves these methods.
pub fn register_function(engine: *Engine) !void {
    try function_b.register_function(&engine.globals, &engine.heap);
}

/// Registers the `Error` global constructor + Error.prototype and the six NativeError subclasses
/// (TypeError/RangeError/SyntaxError/ReferenceError/EvalError/URIError).
pub fn register_error(engine: *Engine) !void {
    try error_b.register_error(&engine.globals, &engine.heap);
}

/// Registers the `Set` global (the constructable `new Set([iterable])` and Set.prototype:
/// add/has/delete/clear/size/forEach). A Set instance is a plain object backed by an ordered
/// elements array under a reserved key.
pub fn register_set(engine: *Engine) !void {
    try set_b.register_set(&engine.globals, &engine.heap);
}

/// Registers the `Map` global (the constructable `new Map([entries])` and Map.prototype:
/// set/get/has/delete/clear/size/forEach). A Map instance is a plain object backed by parallel
/// ordered key/value arrays under reserved keys.
pub fn register_map(engine: *Engine) !void {
    try map_b.register_map(&engine.globals, &engine.heap);
}

/// Registers the `WeakMap` global and prototype methods.
pub fn register_weakmap(engine: *Engine) !void {
    try weakmap_b.register_weakmap(&engine.globals, &engine.heap);
}

/// Registers the `WeakSet` global and prototype methods.
pub fn register_weakset(engine: *Engine) !void {
    try weakset_b.register_weakset(&engine.globals, &engine.heap);
}

/// Registers the `WeakRef` global and prototype methods.
pub fn register_weakref(engine: *Engine) !void {
    try weakref_b.register_weakref(&engine.globals, &engine.heap);
}

/// Registers the bare URI globals (encodeURI/decodeURI/encodeURIComponent/decodeURIComponent).
pub fn register_globals(engine: *Engine) !void {
    try globals_b.register_globals(&engine.globals, &engine.heap);
}

/// Registers the atob / btoa globals (forgiving-base64 over Latin-1 strings). Their
/// InvalidCharacterError is built with the Error constructor, so register_error comes first.
pub fn register_base64(engine: *Engine) !void {
    try base64_b.register_base64(&engine.globals, &engine.heap);
}

/// Registers the `Promise` global constructor + Promise.prototype (then/catch/finally) and the
/// resolve/reject/all/allSettled/race/any statics, wired into kind_proto[.promise] so a bare
/// promise value resolves its methods. It exposes the engine's existing Promise machinery
/// (value.Promise + job.zig) as the JS surface; the host drains the microtask queue.
pub fn register_promise(engine: *Engine) !void {
    try promise_b.register_promise(&engine.globals, &engine.heap);
}

/// Registers ArrayBuffer and DataView, backed by fixed-length byte arrays.
pub fn register_arraybuffer(engine: *Engine) !void {
    try arraybuffer_b.register_arraybuffer(&engine.globals, &engine.heap);
}

/// The standard bundle, in registration order; `register_std` iterates this list, so adding a
/// built-in to the default set is one entry here. Order matters: the intrinsic prototypes are
/// installed before the constructors that adopt them.
const std_registrars = .{
    register_console,
    register_math,
    register_prototypes,
    register_function,
    register_object,
    register_array,
    register_string,
    register_json,
    register_number,
    register_reflect,
    register_boolean,
    register_symbol,
    register_date,
    register_regexp,
    register_generator,
    register_error,
    register_set,
    register_map,
    register_weakmap,
    register_weakset,
    register_weakref,
    register_globals,
    register_base64,
    register_promise,
    register_arraybuffer,
};

/// The default host bundle (console + Math + the intrinsic prototypes + Object/String/JSON/
/// Number/Reflect/Boolean/Symbol/Date/RegExp/Error and collections) for hosts that want the
/// standard set; a sandboxed host instead calls only the registrars it chooses. Iterates
/// `std_registrars` in order; the `inline for` keeps register_std's error set the exact union.
pub fn register_std(engine: *Engine) !void {
    inline for (std_registrars) |register| try register(engine);
}

test "engine: promiseAll resolves with the array of values" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    try engine.run(
        \\var r = promiseAll([promiseResolve(1), promiseResolve(2), promiseResolve(3)]);
        \\promiseThen(r, (a) => console.log(a[0] + a[1] + a[2]));
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("6", engine.console.items[0]);
    // The top-level var `r` (the combinator's result promise) persists as a
    // global, and it keeps its settled result array alive; with console and the
    // run's completion (promiseThen's result promise) that is 4.
    try std.testing.expectEqual(@as(u32, 4), engine.gc_object_count());
}

test "engine: promiseAll rejects on the first rejection" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    try engine.run(
        \\var r = promiseAll([promiseResolve(1), promiseReject("boom"), promiseResolve(3)]);
        \\promiseCatch(r, (reason) => console.log(reason));
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("boom", engine.console.items[0]);
    // The top-level var `r` (the combinator's result promise) persists as a global, and
    // promiseCatch's result is the run's completion: with console that is 3. The
    // rejection reason "boom" is a string literal, interned in the durable pool, so it is
    // excluded from the user count (it still frees at deinit).
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "engine: promiseRace settles with the first input" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    try engine.run(
        \\var r = promiseRace([promiseResolve(10), promiseResolve(20)]);
        \\promiseThen(r, (v) => console.log(v));
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("10", engine.console.items[0]);
    // The top-level var `r` (the combinator's result promise) persists as a
    // global; it settles with a number, and promiseThen's result is the run's
    // completion, so with console that is 3.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "engine: promiseAllSettled reports each status" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    try engine.run(
        \\var r = promiseAllSettled([promiseResolve(1), promiseReject(2)]);
        \\promiseThen(r, (a) => console.log(a[0].status + a[1].status));
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("fulfilledrejected", engine.console.items[0]);
    // The top-level var `r` (the result promise) persists as a global and keeps
    // its settled value alive: the result array, its two status entry objects,
    // and the two heap status strings; with console and the run's completion
    // (promiseThen's result promise) that is 8.
    try std.testing.expectEqual(@as(u32, 8), engine.gc_object_count());
}

test "engine: promiseAny fulfills with the first fulfillment" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    try engine.run(
        \\var r = promiseAny([promiseReject(1), promiseResolve(2)]);
        \\promiseThen(r, (v) => console.log(v));
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("2", engine.console.items[0]);
    // The top-level var `r` (the result promise) persists as a global; it
    // settles with a number, and promiseThen's result is the run's completion,
    // so with console that is 3.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

const UnhandledRecorder = struct {
    count: u32 = 0,
    last: f64 = -1,
    fn cb(ctx: *anyopaque, reason: Value) void {
        const self: *UnhandledRecorder = @ptrCast(@alignCast(ctx));
        self.count += 1;
        if (reason.is(.number)) self.last = reason.as_number();
    }
};

test "engine: an unhandled rejection fires the host hook once" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    var rec = UnhandledRecorder{};
    engine.set_unhandled_rejection_handler(&UnhandledRecorder.cb, &rec);
    try engine.run("promiseReject(42);");
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(u32, 1), rec.count);
    try std.testing.expectEqual(@as(f64, 42), rec.last);
    // The rejected promise is held by the run's completion value (the last
    // statement's result), so with console that is 2.
    try std.testing.expectEqual(@as(u32, 2), engine.gc_object_count());
}

test "engine: a caught rejection does not fire the hook" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    var rec = UnhandledRecorder{};
    engine.set_unhandled_rejection_handler(&UnhandledRecorder.cb, &rec);
    try engine.run(
        \\var p = promiseReject(7);
        \\promiseCatch(p, (r) => r);
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(u32, 0), rec.count);
    // The top-level var `p` (the rejected, then caught, promise) persists as a
    // global; with console and the run's completion (promiseCatch's result) that
    // is 3. They free at deinit.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "engine: a discarded async rejection is reported" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    var rec = UnhandledRecorder{};
    engine.set_unhandled_rejection_handler(&UnhandledRecorder.cb, &rec);
    // p is awaited (handled), but g's result rejects with 5 and is discarded.
    try engine.run(
        \\var p = promiseReject(5);
        \\var g = async function() { await p; };
        \\g();
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(u32, 1), rec.count);
    try std.testing.expectEqual(@as(f64, 5), rec.last);
    // The top-level vars `p` (the rejected promise) and `g` (the async closure)
    // persist as globals; with console and the run's completion (g()'s returned
    // promise) that is 4. They free at deinit.
    try std.testing.expectEqual(@as(u32, 4), engine.gc_object_count());
}

test "host loop: the engine queues microtasks but the host drives the drain" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try register_promise_natives(&engine);
    // run() parks the reaction and queues its job, but never runs it: the engine
    // owns the microtask layer, not the outer loop.
    try engine.run(
        \\var p = promiseResolve(7);
        \\promiseThen(p, (v) => console.log(v));
    );
    try std.testing.expect(engine.has_pending_jobs());
    try std.testing.expectEqual(@as(usize, 0), engine.console.items.len);
    // The host drives the drain: the contract a C embedder follows via
    // talas_has_pending + talas_run_pending.
    while (engine.has_pending_jobs()) try engine.run_one_job();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("7", engine.console.items[0]);
}

// An unreachable async cycle is reclaimed only by the collector; refcounting
// alone cannot. These exercise the promise/coroutine/combinator collector arms
// mid-run via engine.collect(). The cycles close through closure capture.
fn setup_async_engine(engine: *Engine) !void {
    try engine.define_native("pending", &native_pending);
    try register_promise_natives(engine);
}

test "collect frees an unreachable promise-reaction closure cycle" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try setup_async_engine(&engine);
    // p -> reaction -> on_fulfilled closure -> captures p. Pending keeps it parked.
    // A top-level var is a global (reachable, never garbage), so the cycle is
    // formed inside an arrow IIFE: the inner closure `(v) => p` captures `p`, the
    // outer arrow's local (a genuine cross-function capture). Nothing top-level
    // names the promise, so after the IIFE returns the p <-> closure cycle is
    // unreachable, and only the collector can reclaim it.
    // The trailing `0` is the run's completion value, so the IIFE's result is
    // dropped (not pinned by the engine) and the whole cycle stays unreachable.
    try engine.run(
        \\((p) => promiseThen(p, (v) => p))(pending());
        \\0;
    );
    try std.testing.expect(engine.gc_object_count() > 1); // refcount cannot free it
    engine.collect();
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());
}

test "collect frees an unreachable cycle through a combinator" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try setup_async_engine(&engine);
    // p -> (combinator reaction) -> CombinatorState -> result r -> (then reaction)
    // -> closure -> captures p. The combinator sits inside the cycle.
    // The cycle is formed inside an arrow IIFE so the inner closure `(v) => p`
    // captures the outer arrow's local `p` (a cross-function capture). Nothing
    // top-level names p or the combinator result, so the whole cycle is
    // unreachable and only the collector can reclaim it.
    // The trailing `0` is the completion value so the IIFE's result is not pinned.
    try engine.run(
        \\((p) => promiseThen(promiseAll([p]), (v) => p))(pending());
        \\0;
    );
    try std.testing.expect(engine.gc_object_count() > 1);
    engine.collect();
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());
}

test "collect frees an unreachable async-coroutine cycle through its result" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try setup_async_engine(&engine);
    // An async fn awaits p (a parked await reaction on p holds the coroutine); a
    // then on p captures r (the coroutine's discarded result promise), closing
    // p -> coro -> result r -> closure -> p through the coroutine arm.
    // The cycle is formed inside nested arrow IIFEs so every closure captures
    // an enclosing arrow's local (the async fn captures `p`, the then closure
    // captures `r`). Nothing top-level names them, so the cycle is unreachable and
    // only the collector can reclaim it.
    // The trailing `0` is the completion value so the IIFE's result is not pinned.
    try engine.run(
        \\((p) => ((r) => promiseThen(p, (v) => r))((async function() { await p; })()))(pending());
        \\0;
    );
    try std.testing.expect(engine.gc_object_count() > 1);
    engine.collect();
    try std.testing.expectEqual(@as(u32, 1), engine.gc_object_count());
}

fn setup_finalization_engine(engine: *Engine) !void {
    try engine.define_native("finalizationRegistry", &native_finalization_registry);
    try engine.define_native("registryRegister", &native_registry_register);
}

test "a collected target fires the finalizer with its held value" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try setup_finalization_engine(&engine);
    // Reassigning t frees its array while reg is still live, so the cell fires;
    // the queued finalizer runs at the drain and calls cleanup(99).
    try engine.run(
        \\var reg = finalizationRegistry((held) => console.log(held));
        \\var t = [1];
        \\registryRegister(reg, t, 99);
        \\t = 0;
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 1), engine.console.items.len);
    try std.testing.expectEqualStrings("99", engine.console.items[0]);
    // The top-level vars `reg` (the registry) and the finalizer closure it
    // holds persist as globals (t's array was freed by t = 0). With console that
    // is 3. They free at deinit.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "a registry with no matching registration does not fire" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try setup_finalization_engine(&engine);
    // x is freed but was never registered, so the registry stays silent.
    try engine.run(
        \\var reg = finalizationRegistry((held) => console.log(held));
        \\var x = [1];
        \\x = 0;
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 0), engine.console.items.len);
    // The top-level var `reg` (the registry) and the finalizer closure it
    // holds persist as globals (x's array was freed by x = 0). With console that
    // is 3. They free at deinit.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

test "two registered targets each fire their own held value" {
    var engine = try Engine.init(std.testing.allocator);
    defer engine.deinit();
    try register_console(&engine);
    try setup_finalization_engine(&engine);
    try engine.run(
        \\var reg = finalizationRegistry((held) => console.log(held));
        \\var a = [1];
        \\var b = [2];
        \\registryRegister(reg, a, 10);
        \\registryRegister(reg, b, 20);
        \\a = 0;
        \\b = 0;
    );
    try engine.run_pending_jobs();
    try std.testing.expectEqual(@as(usize, 2), engine.console.items.len);
    try std.testing.expectEqualStrings("10", engine.console.items[0]);
    try std.testing.expectEqualStrings("20", engine.console.items[1]);
    // The top-level var `reg` (the registry) and the finalizer closure it
    // holds persist as globals (a and b's arrays were freed by a = 0, b = 0).
    // With console that is 3. They free at deinit.
    try std.testing.expectEqual(@as(u32, 3), engine.gc_object_count());
}

// Assert two completion values are byte-identical for the supported completion kinds (the
// register backend must match the stack oracle exactly). NaN compares equal to NaN here
// (both backends canonicalize it), which strict_equal would not. A string compares by
// bytes (the two backends build independent heap Strings with the same content).
fn expect_same_completion(oracle: Value, reg: Value) !void {
    try std.testing.expectEqual(oracle.kind(), reg.kind());
    switch (oracle.kind()) {
        .number => {
            const o = oracle.as_number();
            const r = reg.as_number();
            if (std.math.isNan(o)) try std.testing.expect(std.math.isNan(r)) //
            else try std.testing.expectEqual(o, r);
        },
        .boolean => try std.testing.expectEqual(oracle.as_bool(), reg.as_bool()),
        .string => try std.testing.expectEqualStrings(
            oracle.as(value.String).bytes,
            reg.as(value.String).bytes,
        ),
        .undef, .nul => {},
        else => return error.UnexpectedCompletionKind,
    }
}

// Run `src` on the stack oracle and the register backend with the std bundle, asserting the
// completion is the number `want` and the two backends agree. Function-bearing scripts keep
// closures in globals, so the leak check is the deinit assert (it drops the globals, releases
// their programs, and reclaims any clo<->prototype cycle).
pub fn expect_fn_num(ta: std.mem.Allocator, src: []const u8, want: f64) !void {
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_std(&oracle);
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    try reg.run_register(src);
    expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
        std.debug.print("call/apply/bind mismatch on script: {s}\n", .{src});
        return err;
    };
    const got = reg.completion().as_number();
    const ok = if (std.math.isNan(want)) std.math.isNan(got) else want == got;
    std.testing.expect(ok) catch |err| {
        std.debug.print("wrong result on script: {s}\n", .{src});
        return err;
    };
}

test "register backend: destructuring matches the stack oracle and is leak-clean" {
    const ta = std.testing.allocator;
    // Destructuring: array/object patterns in declarations, an assignment target, and
    // function parameters (holes, defaults, rest, rename, nesting). Each script runs the stack
    // oracle (run_script) and the register backend (run_register); the completions must be
    // identical, via expect_fn_num. The source is evaluated once (a call counter) and a
    // null source is a caught TypeError.
    const Case = struct { src: []const u8, want: f64 };
    const cases = [_]Case{
        .{ .src = "var [a,b]=[1,2]; a+b", .want = 3 },
        .{ .src = "var [a,,c]=[1,2,3]; a+c", .want = 4 }, // a hole skips index 1
        .{ .src = "var [a=9,b=9]=[1]; a+b", .want = 10 }, // a default fills a missing element
        .{ .src = "var [a,...r]=[1,2,3]; r.length", .want = 2 }, // an array rest
        .{ .src = "var {x,y}={x:1,y:2}; x+y", .want = 3 },
        .{ .src = "var {x:z}={x:5}; z", .want = 5 }, // a renamed property
        .{ .src = "var {x=7}={}; x", .want = 7 }, // an object default
        .{ .src = "var {a,...r}={a:1,b:2,c:3}; r.b+r.c", .want = 5 }, // an object rest
        .{ .src = "var [{x}]=[{x:8}]; x", .want = 8 }, // nesting: a pattern element
        .{ .src = "var {a:[b,c]}={a:[1,2]}; b+c", .want = 3 }, // nesting: a pattern property
        .{ .src = "var {0:x,1:y}={0:4,1:5}; x+y", .want = 9 }, // numeric property keys
        .{ .src = "var {0:x,...r}={0:4,1:5}; x+r[1]", .want = 9 }, // numeric key plus rest
        .{ .src = "var {1e0:x}={'1':7}; x", .want = 7 }, // canonical numeric property key
        .{ .src = "var {0x10:x,...r}={'16':8,y:3}; x+r.y", .want = 11 }, // radix key plus rest
        .{ .src = "var a=0; var b=0; [a,b]=[2,3]; a+b", .want = 5 }, // an assignment target
        .{ .src = "function f([a,b]){return a+b;} f([4,5])", .want = 9 }, // a pattern parameter
        // A pattern parameter alongside a default parameter.
        .{ .src = "function g({x},y=2){return x+y;} g({x:3})", .want = 5 },
        // The source is evaluated exactly once even with several bindings (the counter is 1).
        .{
            .src = "var n=0; function src(){ n=n+1; return [10,20]; } var [a,b]=src(); n",
            .want = 1,
        },
        // A null source for an object pattern is a TypeError, caught.
        .{
            .src = "var ok=0;try{var {x}=null;}catch(e){ok=(e instanceof TypeError)?1:0;}ok",
            .want = 1,
        },
    };
    for (cases) |c| try expect_fn_num(ta, c.src, c.want);
    // Steady-state leak check for the heap-allocating cases (rest array / object): a second
    // register run returns to the same live-object count.
    const leak_cases = [_][]const u8{
        "var [a,...r]=[1,2,3]; r.length",
        "var {a,...r}={a:1,b:2,c:3}; r.b+r.c",
        "var {0:x,...r}={0:4,1:5}; r[1]",
        "var [{x}]=[{x:8}]; x",
    };
    for (leak_cases) |src| {
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
        const after_first = reg.gc_object_count();
        try reg.run_register(src);
        try std.testing.expectEqual(after_first, reg.gc_object_count());
    }
}

test "register backend: accessor properties match the stack oracle and are leak-clean" {
    const ta = std.testing.allocator;
    // Accessors: Object.defineProperty get/set, getOwnPropertyDescriptor, the get/set
    // dispatch (own and inherited), a getter that reads `this`, a throwing getter caught, the
    // value-vs-accessor mutual-exclusion TypeError, and a data property left untouched. Each
    // script runs the stack oracle (run_script) and the register backend (run_register); the
    // completions must be identical, via expect_fn_num.
    const Case = struct { src: []const u8, want: f64 };
    const cases = [_]Case{
        // A getter read invokes the getter and yields its result.
        .{ .src = "var o={}; Object.defineProperty(o,\"x\"," ++
            "{get:function(){return 42;}}); o.x", .want = 42 },
        // A setter write invokes the setter (which records into a captured outer var).
        .{ .src = "var log=0; var o={}; Object.defineProperty(o,\"y\"," ++
            "{set:function(v){log=v;}}); o.y=7; log", .want = 7 },
        // A get+set pair over a backing field: write through the setter, read through the getter.
        .{ .src = "var o={}; var b=0; Object.defineProperty(o,\"v\"," ++
            "{get:function(){return b;},set:function(x){b=x;}}); o.v=5; o.v", .want = 5 },
        // getOwnPropertyDescriptor of an accessor: .get is a function, .set is undefined,
        // .enumerable is false (1+2+4 = 7).
        .{ .src = "var o={}; Object.defineProperty(o,\"x\",{get:function(){return 1;}});" ++
            " var d=Object.getOwnPropertyDescriptor(o,\"x\"); (typeof d.get===\"function\"?1:0)" ++
            "+(d.set===undefined?2:0)+(d.enumerable===false?4:0)", .want = 7 },
        // A getter that reads `this` (the receiver's data property).
        .{ .src = "var o={backing:9}; Object.defineProperty(o,\"x\"," ++
            "{get:function(){return this.backing;}}); o.x", .want = 9 },
        // An accessor inherited from a prototype: defineProperty on the proto, read via an
        // instance, with `this` bound to the instance.
        .{ .src = "var p={}; Object.defineProperty(p,\"x\",{get:function(){return this.v;}});" ++
            " var o=Object.create(p); o.v=11; o.x", .want = 11 },
        // An inherited setter: assigning an inherited accessor invokes its setter with this=o.
        .{ .src = "var p={}; var log=0; Object.defineProperty(p,\"x\"," ++
            "{set:function(v){log=v;}}); var o=Object.create(p); o.x=8; log", .want = 8 },
        // A getter that throws propagates and is caught by try/catch.
        .{ .src = "var o={}; Object.defineProperty(o,\"x\",{get:function(){throw 5;}});" ++
            " var r=0; try{r=o.x;}catch(e){r=e;} r", .want = 5 },
        // A setter-less accessor: a write is a sloppy no-op; the getter still governs the read.
        .{ .src = "var o={}; Object.defineProperty(o,\"x\",{get:function(){return 4;}});" ++
            " o.x=99; o.x", .want = 4 },
        // A data property is unchanged: value/writable, no getter call.
        .{ .src = "var o={}; Object.defineProperty(o,\"x\",{value:3,writable:true});" ++
            " o.x=o.x+1; o.x", .want = 4 },
        // defineProperty with both value and get is a TypeError, caught.
        .{ .src = "var o={}; var r=0; try{Object.defineProperty(o,\"x\"," ++
            "{value:1,get:function(){}});}catch(e){r=(e instanceof TypeError)?1:0;} r", .want = 1 },
        // Redefining an accessor merges: a second descriptor adds a setter, keeping the getter.
        .{ .src = "var o={}; var b=1; Object.defineProperty(o,\"v\"," ++
            "{get:function(){return b;},configurable:true});" ++
            " Object.defineProperty(o,\"v\",{set:function(x){b=x;}}); o.v=6; o.v", .want = 6 },
    };
    for (cases) |c| try expect_fn_num(ta, c.src, c.want);
    // Steady-state leak check, including an accessor cycle: the getter closure captures the very
    // object whose property it is (o -> accessor -> getter closure -> o), reclaimable only by the
    // cycle collector. A second register run returns to the same live-object count.
    const leak_cases = [_][]const u8{
        "var o={}; Object.defineProperty(o,\"x\",{get:function(){return 42;}}); o.x",
        "var o={}; var b=0; Object.defineProperty(o,\"v\"," ++
            "{get:function(){return b;},set:function(x){b=x;}}); o.v=5; o.v",
        "var o={}; Object.defineProperty(o,\"self\"," ++
            "{get:function(){return o;},configurable:true}); (o.self===o)?1:0",
        "var o={}; Object.defineProperty(o,\"x\",{get:function(){throw 5;}});" ++
            " var r=0; try{r=o.x;}catch(e){r=e;} r",
    };
    for (leak_cases) |src| {
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
        reg.collect();
        const after_first = reg.gc_object_count();
        try reg.run_register(src);
        reg.collect();
        try std.testing.expectEqual(after_first, reg.gc_object_count());
    }
}

test "register backend: mutable closure captures match the stack oracle and are leak-clean" {
    const ta = std.testing.allocator;
    // Mutable captures: a closure that reassigns a captured outer-function local boxes
    // the binding into a shared heap cell, so the declaring frame and every closure see one
    // mutable variable. Each script runs the stack oracle (run_script) and the register backend
    // (run_register); the completions must be identical, via expect_fn_num.
    const Case = struct { src: []const u8, want: f64 };
    const counter = "function mk(){var c=0; return function(){c=c+1; return c;};}";
    const self_cycle = "function mk(){var self; self=function(){return self;}; return self;}";
    const cases = [_]Case{
        // The canonical counter: f()+f()+f() -> 1+2+3 = 6 (one shared mutable binding).
        .{ .src = counter ++ " var f=mk(); f()+f()+f()", .want = 6 },
        // A captured-and-assigned param is boxed at frame entry.
        .{
            .src = "function mk(c){return function(){c=c+1; return c;};}" ++
                " var f=mk(10); f()+f()",
            .want = 23,
        },
        // A getter closure and a setter closure share the same binding.
        .{
            .src = "function mk(){var c=0; var g=function(){return c;};" ++
                " var s=function(v){c=v;}; s(5); return g();} mk()",
            .want = 5,
        },
        // A counter factory: each mk() call mints a fresh cell (independent counters).
        .{ .src = counter ++ " var a=mk(); var b=mk(); a()+a()+b()", .want = 4 },
        // An outer read sees a closure's write through the shared cell.
        .{
            .src = "function f(){var c=1; var g=function(){c=c+10;};" ++
                " g(); g(); return c;} f()",
            .want = 21,
        },
        // The classic loop: each iteration's closure captures the same `var i` binding, so all
        // read the final value (var semantics: one binding, not per-iteration).
        .{
            .src = "function mk(){var s=0; var fns=[]; for(var i=0;i<3;i=i+1)" ++
                "{fns.push(function(){return i;});} s=fns[0]()+fns[1]()+fns[2](); return s;} mk()",
            .want = 9,
        },
        // A captured-but-never-assigned local stays a by-value snapshot (the fast path).
        .{ .src = "function mk(){var c=7; return function(){return c;};} mk()()", .want = 7 },
        // Postfix ++ on a captured binding: 0,1,2 -> 3.
        .{
            .src = "function mk(){var c=0; return function(){return c++;};}" ++
                " var f=mk(); f()+f()+f()",
            .want = 3,
        },
        // Three levels: a grandchild closure mutates a grandparent's local through a
        // transitive cell capture.
        .{
            .src = "function a(){var x=0; return function(){" ++
                "return function(){x=x+1; return x;};};} var f=a()(); f()+f()",
            .want = 3,
        },
        // A mix of a boxed (mutated) capture and a by-value capture in one closure.
        .{
            .src = "function mk(){var c=0; var k=100;" ++
                " return function(){c=c+1; return c+k;};} var f=mk(); f()+f()",
            .want = 203,
        },
        // A cell cycle: the boxed `self` cell holds the closure that captures it. Refcounting
        // alone cannot free it; the cycle collector reclaims it at deinit.
        .{ .src = self_cycle ++ " var f=mk(); (f()===f)?1:0", .want = 1 },
    };
    for (cases) |c| try expect_fn_num(ta, c.src, c.want);
    // Steady-state leak check: a second register run of a closure-bearing script returns to the
    // same live-object count (the cell refs balance: frame + closures own them, pop_frame and
    // the closure drop release them, and any cycle is collected at a run boundary).
    const leak_cases = [_][]const u8{
        counter ++ " var f=mk(); f()+f()+f()",
        "function mk(c){return function(){c=c+1; return c;};} var f=mk(10); f()+f()",
        self_cycle ++ " var f=mk(); (f()===f)?1:0",
    };
    for (leak_cases) |src| {
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
        gc.collect(&reg.heap);
        const after_first = reg.gc_object_count();
        try reg.run_register(src);
        gc.collect(&reg.heap);
        try std.testing.expectEqual(after_first, reg.gc_object_count());
    }
}

test "register backend: numeric scripts match the stack oracle" {
    const ta = std.testing.allocator;
    // Function-free numeric scripts: arithmetic + precedence, var/assign,
    // while/for/if, ternary, &&/|| short-circuit, comparisons, ++/--, nested loops, unary
    // neg/not, IEEE div/mod. Each runs through the stack oracle (run_script) and the
    // register backend (run_register); the completions must be identical.
    const scripts = [_][]const u8{
        "1 + 2 * 3", // precedence -> 7
        "(1 + 2) * 3", // -> 9
        "var x = 10; var y = 20; x + y", // -> 30
        "var a = 5; var b = 7; var s = 0; for (var i = 0; i < 10; i = i + 1) { s = s + a + b; } s",
        "var i = 0; while (i < 5) { i = i + 1; } i", // -> 5
        "var x = 7; if (x > 5) { x = 1; } else { x = 2; } x", // -> 1
        "(1 < 2) ? 10 : 20", // -> 10
        "false ? 1 : 2", // -> 2
        "var a = 0; var b = (a = 5) + 1; b", // assign-as-value -> 6
        "var x = 0; var y = 0; x = y = 7; x", // chained assign -> 7
        // Aliasing-guard cases: a borrowed left operand whose slot the right side writes
        // must be pre-copied (may_write_local inserts an r_mov), so the result reads the
        // old value, as the oracle evaluates left-then-right.
        "var a = 0; a + (a = 5)", // old a (0) + 5 -> 5
        "var a = 0; (a = 5) + a", // 5 + updated a (5) -> 10
        "var a = 2; a + (a = 7)", // old a (2) + 7 -> 9
        "true && false", // -> false
        "true || false", // -> true
        "0 || 9", // short-circuit value -> 9
        "5 && 3", // -> 3
        "var a = 0; (a = 5) || (a = 9); a", // || short-circuits after a=5 -> 5
        "3 < 5", // -> true
        "5 <= 5", // -> true
        "5 >= 6", // -> false
        "2 == 2", // -> true
        "2 != 3", // -> true
        "var i = 5; i++; i", // -> 6
        "var i = 5; var j = i++; j", // postfix yields the old value -> 5
        "var i = 5; ++i", // prefix yields the new value -> 6
        "var i = 5; i--; i", // -> 4
        "-(3 + 4)", // unary neg -> -7
        "!(0)", // -> true
        "!5", // -> false
        "7 / 2", // -> 3.5
        "7 % 3", // -> 1
        "1 / 0", // IEEE -> Infinity
        "var s=0; for(var i=0;i<3;i=i+1){ for(var j=0;j<3;j=j+1){ s=s+1; } } s", // nested -> 9
        "var u;", // a declaration without init -> undefined
        "while (0) { }", // a loop completion -> undefined
        "", // an empty program -> undefined
    };
    for (scripts) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
            return err;
        };
        // A numeric register run creates no GC object, so the heap is clean.
        try std.testing.expectEqual(@as(u32, 0), reg.gc_object_count());
    }
}

test "register backend: abstract equality, relational coercion, and typeof are byte-identical" {
    const ta = std.testing.allocator;
    // Each entry pairs a script with the boolean/string completion both backends must reach.
    // `==`/`!=` are abstract equality (distinct from `===`/`!==`); `<` `>` `<=` `>=` coerce
    // their operands; `typeof` of an unresolvable identifier is "undefined" (it does not throw).
    const Case = struct { src: []const u8, want_bool: ?bool = null, want_str: ?[]const u8 = null };
    const cases = [_]Case{
        .{ .src = "null == undefined", .want_bool = true },
        .{ .src = "undefined == null", .want_bool = true },
        .{ .src = "null == 0", .want_bool = false },
        .{ .src = "1 == \"1\"", .want_bool = true },
        .{ .src = "\"1\" == 1", .want_bool = true },
        .{ .src = "true == 1", .want_bool = true },
        .{ .src = "false == 0", .want_bool = true },
        .{ .src = "0 == \"\"", .want_bool = true },
        .{ .src = "null == false", .want_bool = false },
        .{ .src = "(0/0) == (0/0)", .want_bool = false }, // NaN == NaN
        .{ .src = "1 === \"1\"", .want_bool = false }, // strict is unchanged
        .{ .src = "1 !== \"1\"", .want_bool = true },
        .{ .src = "null != undefined", .want_bool = false },
        .{ .src = "1 < \"2\"", .want_bool = true },
        .{ .src = "\"2\" > 1", .want_bool = true },
        .{ .src = "\"10\" < \"9\"", .want_bool = true }, // string lexicographic
        .{ .src = "10 < 9", .want_bool = false },
        .{ .src = "(0/0) < 1", .want_bool = false }, // NaN < 1
        .{ .src = "1 <= 1", .want_bool = true },
        .{ .src = "(0/0) <= 1", .want_bool = false }, // NaN <= 1 (not !(NaN > 1))
        .{ .src = "typeof undeclaredX", .want_str = "undefined" },
        .{ .src = "typeof \"s\"", .want_str = "string" },
        .{ .src = "var d = 1; typeof d", .want_str = "number" },
    };
    for (cases) |c| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script(c.src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(c.src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle mismatch on: {s}\n", .{c.src});
            return err;
        };
        if (c.want_bool) |w| {
            try std.testing.expectEqual(w, oracle.completion().as_bool());
        }
        if (c.want_str) |w| {
            try std.testing.expectEqualStrings(w, oracle.completion().as(value.String).bytes);
        }
    }
}

test "register backend: comma, in, delete, void, exponent, continue, do-while are byte-identical" {
    const ta = std.testing.allocator;
    // The core operator/statement batch. Each script runs on the stack oracle (run_script) and
    // the register backend (run_register); the completions must be identical, and a second
    // register run returns to the same live-object count. register_std supplies
    // the intrinsic Object.prototype so an inherited `in` ("toString") resolves on both backends.
    const Case = struct { src: []const u8, num: ?f64 = null, b: ?bool = null, undef: bool = false };
    const cases = [_]Case{
        // Comma / sequence operator: evaluate left-to-right, the last operand is the value.
        .{ .src = "var x = (1, 2, 3); x", .num = 3 },
        .{ .src = "var a = 0; var b = (a = 5, a + 1); b", .num = 6 }, // effects then value
        .{ .src = "var r = 0; for (i = 0, j = 10; i < 3; i++) { r += i; } r", .num = 3 },
        // `in`: own and inherited membership; a missing key is false.
        .{ .src = "var o = {a:1}; \"a\" in o", .b = true },
        .{ .src = "var o = {a:1}; \"b\" in o", .b = false },
        .{ .src = "var o = {a:1}; \"toString\" in o", .b = true }, // inherited
        // `delete`: removes the own key (then `in` is false), is true even when absent, and a
        // bare binding is false.
        .{ .src = "var o = {a:1}; delete o.a", .b = true },
        .{ .src = "var o = {a:1}; delete o.a; \"a\" in o", .b = false },
        .{ .src = "var o = {a:1}; delete o.z", .b = true }, // an absent key still reports deleted
        .{ .src = "var o = {a:1,b:2,c:3}; delete o.b; o.a + o.c", .num = 4 }, // survivors intact
        .{ .src = "var o = {a:1}; delete o[\"a\"]; \"a\" in o", .b = false }, // computed key
        .{ .src = "var x = 1; delete x", .b = false }, // a binding cannot be deleted
        // `void`: evaluate the operand, yield undefined.
        .{ .src = "void 0", .undef = true },
        .{ .src = "void \"x\"", .undef = true },
        .{ .src = "var a = 0; void (a = 7); a", .num = 7 }, // the operand's effect still happens
        // `**`: IEEE exponentiation, right-associative.
        .{ .src = "2 ** 10", .num = 1024 },
        .{ .src = "2 ** 3 ** 2", .num = 512 }, // 2 ** (3 ** 2)
        .{ .src = "(2 ** 3) ** 2", .num = 64 },
        .{ .src = "2 ** 0.5 === Math.sqrt(2)", .b = true },
        .{ .src = "9 ** 0", .num = 1 },
        // `continue` inside a loop skips the rest of the body.
        .{ .src = "var s=0;for(var i=0;i<5;i++){if(i==2)continue;s+=i;}s", .num = 8 },
        .{ .src = "var s=0;var i=0;while(i<5){i++;if(i==3)continue;s+=i;}s", .num = 12 },
        // `do { } while ( )`: the body runs once, then while the cond holds; break/continue
        // target it.
        .{ .src = "var i = 0; do { i++; } while (i < 3); i", .num = 3 },
        .{ .src = "var i = 0; do { i++; } while (false); i", .num = 1 }, // body runs once
        .{ .src = "var n = 0; do { n++; if (n == 2) break; } while (n < 9); n", .num = 2 },
        .{ .src = "var s=0;var i=0;do{i++;if(i==2)continue;s+=i;}while(i<4);s", .num = 8 },
        // continue inside a switch targets the enclosing loop (a switch is not a continue
        // target), while break inside the switch targets the switch.
        .{
            .src = "var s=0;for(var i=0;i<4;i++){switch(i){case 1:continue;default:s+=i;}}s",
            .num = 5,
        },
    };
    for (cases) |c| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try register_std(&oracle);
        try oracle.run_script(c.src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(c.src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle mismatch on script: {s}\n", .{c.src});
            return err;
        };
        if (c.num) |w| try std.testing.expectEqual(w, oracle.completion().as_number());
        if (c.b) |w| try std.testing.expectEqual(w, oracle.completion().as_bool());
        if (c.undef) try std.testing.expect(oracle.completion().is(.undef));
        // Steady-state leak check: a second run returns to the same live-object count.
        const after_first = reg.gc_object_count();
        try reg.run_register(c.src);
        try std.testing.expectEqual(after_first, reg.gc_object_count());
    }
}

test "register backend: continue outside a loop errors identically on both backends" {
    const ta = std.testing.allocator;
    // A `continue` with no enclosing loop is a compile-time IllegalContinue on both backends; a
    // `continue` in a switch that has no enclosing loop is illegal too (a switch is not a continue
    // target). A loop-enclosed switch-continue is legal (it targets the loop) and is exercised
    // in the battery above.
    const bad = [_][]const u8{
        "continue;",
        "switch (1) { case 1: continue; }",
        "if (true) continue;",
        "continue nowhere;",
        "block: { continue block; }",
    };
    for (bad) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try std.testing.expectError(error.IllegalContinue, oracle.run_script(src));
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try std.testing.expectError(error.IllegalContinue, reg.run_register(src));
    }
}

test "register backend: function declarations and expressions match the stack oracle" {
    const ta = std.testing.allocator;
    // Plain `function` forms (declarations + expressions): hoisting (callable before the
    // textual line), self-recursing named expressions (via load_self), nested and block-
    // scoped declarations, and a declaration interacting with a same-name var. Each runs the
    // stack oracle (run_script) and the register backend (run_register); the completion values
    // must match. A function-bearing run takes the durable Program path, so closures persist as
    // globals; each engine's deinit asserts the heap emptied.
    const scripts = [_][]const u8{
        "var r = f(); function f(){ return 7; } r", // hoisted decl called before its line -> 7
        "function add(a, b){ return a + b; } add(3, 4)", // a simple declaration -> 7
        // a named function expression self-recursing (factorial) via load_self -> 120
        "var h = function fact(n){ return n < 2 ? 1 : n * fact(n - 1); }; h(5)",
        "var g = function(a){ return a * 2; }; g(21)", // an anonymous function expression -> 42
        "(function(){ return 99; })()", // an immediately-invoked function expression -> 99
        "function fac(n){ return n < 2 ? 1 : n * fac(n-1); } fac(6)", // top-level recursion -> 720
        "function x(){} var x = 5; x", // a declaration then a same-name var: the var wins -> 5
        "var n = 1; function getN(){ return n; } n = 9; getN()", // a closure reads the global -> 9
        // nested function declarations: the inner is hoisted in the outer's scope -> 6
        "function outer(){ function inner(){ return 3; } return inner() + inner(); } outer()",
        // a nested declaration captures the outer's parameter by value -> 42
        "function outer(p){ function inner(){ return p; } return inner(); } outer(42)",
        "{ function b(){ return 8; } } b()", // a declaration inside a block, called after -> 8
        // a declaration inside a loop body, hoisted to the function scope -> 6
        "function pick(){ var s = 0; var i = 0;" ++
            " while (i < 3) { function step(){ return 2; } s = s + step(); i = i + 1; }" ++
            " return s; } pick()",
        "var f = function(){ return 1; }; typeof f", // a function value's typeof -> "function"
        // back-referencing nested declarations: b's closure captures the already-built a -> 5
        "function run(){ function a(){ return 5; } function b(){ return a(); } return b(); } run()",
        // top-level mutual recursion: both names are globals, resolved at call time -> true
        "function ev(n){ return n == 0 ? true : od(n-1); }" ++
            " function od(n){ return n == 0 ? false : ev(n-1); } ev(6)",
        // a forward reference to a nested sibling resolves past the not-yet-built local to the
        // global of that name (the oracle's sequential hoist order, mirrored by the register
        // backend's invisible-until-built slot) -> the global `log` (1), not the inner one (2)
        "function log(){ return 1; }" ++
            " function run(){ function call(){ return log(); } function log(){ return 2; }" ++
            " return call(); } run()",
    };
    for (scripts) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
            return err;
        };
    }
}

test "register backend: the Object builtin matches the stack oracle and leaks nothing" {
    const ta = std.testing.allocator;
    // The Object reflection methods are backend-agnostic natives, so the stack oracle
    // (run_script) and the register backend (run_register) must produce identical
    // completions. Each completion is reduced to a string/number/boolean (JSON.stringify
    // for the array/object results) so expect_same_completion can compare it.
    const scripts = [_][]const u8{
        "JSON.stringify(Object.keys({a:1,b:2}))", // -> ["a","b"]
        "JSON.stringify(Object.values({a:1,b:2}))", // -> [1,2]
        "JSON.stringify(Object.entries({a:1}))", // -> [["a",1]]
        "var p={}; Object.getPrototypeOf(Object.create(p))===p", // -> true
        "JSON.stringify(Object.assign({}, {a:1}, {b:2}))", // -> {"a":1,"b":2}
        "var o={}; Object.defineProperty(o,\"x\",{value:5}); o.x", // -> 5
        "Object.getOwnPropertyDescriptor({a:1},\"a\").value", // -> 1
        "Object.prototype.constructor===Object", // -> true
        "JSON.stringify(Object.keys({}))", // -> []
        "JSON.stringify(Object.getOwnPropertyNames({x:1,y:2}))", // -> ["x","y"]
        // an inherited prop is excluded: keys returns only own keys (-> ["own"])
        "var b={i:1}; var c=Object.create(b); c.own=2; JSON.stringify(Object.keys(c))",
        "Object.setPrototypeOf({k:1}, {m:2}).k", // re-prototype keeps own slots -> 1
        "Object.is(0/0, 0/0)", // SameValue: NaN equals NaN -> true
        "Object.is(0, -0)", // SameValue: +0 is not -0 -> false
        "Object.is(1, 1)", // -> true
        "JSON.stringify(Object.fromEntries([[\"a\",1],[\"b\",2]]))", // -> {"a":1,"b":2}
        "JSON.stringify(Object.fromEntries([[\"a\",1],[\"b\",2]].values()))", // iterator source
        "JSON.stringify(Object())", // ToObject of no argument -> a fresh {} -> "{}"
        "var o={a:1}; Object(o)===o", // ToObject of an object passes it through -> true
        "JSON.stringify(new Object())", // new Object() -> a fresh {} -> "{}"
        // defineProperties applies each data descriptor's value -> 11
        "var o={}; Object.defineProperties(o,{x:{value:5},y:{value:6}}); o.x+o.y",
        // getOwnPropertyDescriptors maps each own key to its data descriptor -> 1
        "Object.getOwnPropertyDescriptors({a:1}).a.value",
        // a literal key is writable -> true
        "Object.getOwnPropertyDescriptors({a:1}).a.writable",
        "JSON.stringify(Object.getOwnPropertyDescriptors({}))", // -> {}
        "Object.hasOwn({a:1},\"a\")", // own key -> true
        "Object.hasOwn({a:1},\"b\")", // absent key -> false
        // a fresh object is extensible; preventExtensions flips the bit
        "Object.isExtensible({})", // -> true
        "var o={}; Object.preventExtensions(o); Object.isExtensible(o)", // -> false
        // adding a new key to a non-extensible object is silently rejected -> "undefined"
        "var o={}; Object.preventExtensions(o); o.x=5; typeof o.x",
        // a pre-existing key still updates on a non-extensible object -> 9
        "var o={a:1}; Object.preventExtensions(o); o.a=9; o.a",
        // preventExtensions returns the object (so the chained read works) -> 7
        "var o={k:7}; Object.preventExtensions(o).k",
        "Object.isExtensible(5)", // a primitive is not extensible -> false
    };
    for (scripts) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try register_std(&oracle);
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
            return err;
        };
        // Steady-state leak check: the run's transients are freed, so a second run
        // returns to the same live-object count (deinit's own assert catches a teardown leak).
        const after_first = reg.gc_object_count();
        try reg.run_register(src);
        try std.testing.expectEqual(after_first, reg.gc_object_count());
    }
}

test "register backend: the Array builtin matches the stack oracle and leaks nothing" {
    const ta = std.testing.allocator;
    // The Array methods include the callback iterators (map/filter/forEach/reduce/some/every),
    // which re-enter the VM through host.call_value. Identity is therefore not by
    // construction: both backends must drive the callback closure identically. Each completion
    // is reduced to a string/number/boolean (JSON.stringify for the array results) so
    // expect_same_completion can compare it; each script is also run twice on the register
    // backend to assert no per-run leak (the throwing-callback case must release its partial
    // result array on both runs).
    // A single-parameter arrow is written with parenthesized params, (x)=>..., since the
    // subset's parser does not accept the bare-identifier arrow head.
    const scripts = [_][]const u8{
        "JSON.stringify([1,2,3].map((x)=>x*2))", // -> [2,4,6]
        "JSON.stringify([1,2,3].filter((x)=>x>1))", // -> [2,3]
        "var s=0; [1,2,3].forEach((x)=>{s=s+x;}); s", // forEach accumulating -> 6
        "[1,2,3].reduce((a,b)=>a+b,0)", // -> 6
        "[1,2,3].reduce((a,b)=>a+b)", // reduce with no initial value -> 6
        "[1,2,3].indexOf(2)", // -> 1
        "[1,2,3].includes(3)", // -> true
        "[1,2,3].join(\"-\")", // -> "1-2-3"
        "JSON.stringify([1,2,3].slice(1))", // -> [2,3]
        "JSON.stringify([1,2,3].concat([4]))", // -> [1,2,3,4]
        "Array.isArray([])", // -> true
        "Array.isArray(1)", // -> false
        "JSON.stringify([].map((x)=>x))", // empty-array map -> []
        "JSON.stringify([].filter((x)=>x))", // empty-array filter -> []
        "[1,2,3].some((x)=>x>2)", // -> true
        "[1,2,3].every((x)=>x>0)", // -> true
        "[1,2,3].find((x)=>x>1)", // -> 2
        "[1,2,3].findIndex((x)=>x>1)", // -> 1
        // A callback that throws: map releases the partial result array and the thrown value
        // reaches the script's catch, identically on both backends, leak-clean.
        "var r=0; try { [1,2,3].map((x)=>{throw 7;}); } catch (e) { r=e; } r", // -> 7
        // A callback that frees the found/kept element's last array slot mid-iteration:
        // find/filter own a ref across the callback, so the returned element survives the
        // drop instead of dangling (the use-after-free guard).
        "[{tag:1}].find((x,i,a)=>{a.pop();return true;}).tag", // -> 1 (element outlives a.pop())
        "[{tag:7},{tag:8}].filter((x,i,a)=>{if(i===0)a.pop();return true;}).length", // -> 2
        "Array.prototype.constructor===Array", // -> true
        "JSON.stringify([3,1,2].sort())", // default ToString-ascending sort -> [1,2,3]
        "JSON.stringify([3,1,2].sort((a,b)=>b-a))", // a descending comparator -> [3,2,1]
        "JSON.stringify([10,9,1,100].sort())", // ToString order, not numeric -> [1,10,100,9]
        // a stable sort keeps equal keys in original order: pair.id ties stay 1,2,3 -> [1,2,3]
        "JSON.stringify([{k:1,id:1},{k:1,id:2},{k:1,id:3}].sort((a,b)=>a.k-b.k).map((o)=>o.id))",
        // a comparator that frees an array element mid-sort: the snapshot owns each element, so
        // reading a popped element's field does not dangle, and the result has the original
        // length -> 3 (the UAF/leak guard, identical on both backends).
        "var a=[{v:3},{v:1},{v:2}]; a.sort((x,y)=>{a.pop();return x.v-y.v;}); a.length",
        "JSON.stringify([[1],[2,3]].flatMap((x)=>x))", // map then flatten depth 1 -> [1,2,3]
        "JSON.stringify([1,2,3].flatMap((x)=>[x,x]))", // each element doubled -> [1,1,2,2,3,3]
        "[1,2,3].findLast((x)=>x<3)", // the last match scanning from the end -> 2
        "[1,2,3].findLastIndex((x)=>x<3)", // its index -> 1
        // findLast holds the candidate across the callback, so a.pop() cannot dangle it -> 1
        "[{tag:1}].findLast((x,i,a)=>{a.pop();return true;}).tag",
        "[1,2,3].reduceRight((a,b)=>a+\"\"+b)", // fold from the right -> "321"
        "JSON.stringify([1,2,3,4,5].copyWithin(0,3))", // copy [3,5) onto 0 -> [4,5,3,4,5]
        "new Array(3).length", // a single numeric arg is a length -> 3
        "Array(3).length", // identical without new -> 3
        "JSON.stringify(new Array(1,2,3))", // multiple args are the elements -> [1,2,3]
        "JSON.stringify(Array(\"a\",\"b\"))", // -> ["a","b"]
    };
    for (scripts) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try register_std(&oracle);
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
            return err;
        };
        const after_first = reg.gc_object_count();
        try reg.run_register(src);
        try std.testing.expectEqual(after_first, reg.gc_object_count());
    }
}

test "register backend: the Symbol builtin matches the stack oracle and leaks nothing" {
    const ta = std.testing.allocator;
    // The Symbol surface is a callable host object (Symbol(d) dispatches to a reserved native
    // handler) plus the global registry and the well-known symbol values. typeof, ===,
    // String() coercion, toString(), the registry round-trip, and well-known identity must be
    // identical on the stack oracle (run_script) and the register backend (run_register).
    // Each completion reduces to a string/boolean expect_same_completion can compare.
    const scripts = [_][]const u8{
        "typeof Symbol(\"x\")", // -> "symbol"
        "Symbol(\"a\")===Symbol(\"a\")", // distinct identities -> false
        "var s=Symbol(\"a\"); s===s", // same cell -> true
        "Symbol.for(\"k\")===Symbol.for(\"k\")", // the registry de-dups -> true
        "Symbol.keyFor(Symbol.for(\"k\"))", // -> "k"
        "Symbol.keyFor(Symbol(\"k\"))", // a non-registry symbol -> undefined
        "Symbol(\"d\").toString()", // method via Symbol.prototype -> "Symbol(d)"
        "String(Symbol(\"d\"))", // explicit string coercion -> "Symbol(d)"
        "Symbol().toString()", // an undefined description -> "Symbol()"
        "typeof Symbol.iterator", // a well-known symbol is a symbol value -> "symbol"
        "Symbol.iterator===Symbol.iterator", // a stable identity -> true
        "Symbol.iterator===Symbol.asyncIterator", // distinct well-known symbols -> false
        "Symbol(\"d\").description()", // the description method -> "d"
    };
    for (scripts) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try register_std(&oracle);
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
            return err;
        };
        // Steady-state leak check: a second run returns to the same live-object count (the
        // registry symbol is durable and excluded from the user count, so it does not drift).
        const after_first = reg.gc_object_count();
        try reg.run_register(src);
        try std.testing.expectEqual(after_first, reg.gc_object_count());
    }
}

test "register backend: new Symbol() is rejected identically on both backends" {
    const ta = std.testing.allocator;
    // Symbol is not a constructor: the callable Symbol object is not a closure, so the VM's
    // new path rejects it with NotCallable, the same error on both backends.
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_std(&oracle);
    try std.testing.expectError(error.NotCallable, oracle.run_script("new Symbol()"));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    try std.testing.expectError(error.NotCallable, reg.run_register("new Symbol()"));
}

test "register backend: nested forward sibling references resolve through hoist-shared cells" {
    const ta = std.testing.allocator;
    // A nested function declaration's forward sibling reference binds the sibling's
    // hoist-shared entry cell, so the call is late-bound: by call time the sibling's hoist
    // wrote its closure through that cell (the spec's hoisting), identically on both backends.
    try expect_fn_num(ta, "function run(){ function a(){ return b(); }" ++
        " function b(){ return 7; } return a(); } run()", 7);
    // Nested mutual recursion: ev forward-references od before od's hoist write.
    try expect_fn_num(ta, "function run(){ function ev(n){ return n == 0 ? 1 : od(n-1); }" ++
        " function od(n){ return n == 0 ? 0 : ev(n-1); } return ev(4); } run()", 1);
}

test "a hoisted declaration captures the enclosing function's locals" {
    const ta = std.testing.allocator;
    // The ubiquitous helper shape: a declaration reading an enclosing var/let observes the
    // initializer that runs after the hoist built its closure (a hoist-shared cell, not a
    // by-value snapshot of the pre-initializer undefined).
    try expect_fn_num(ta, "function run(){ var x = 5; function f(){ return x; }" ++
        " return f(); } run()", 5);
    try expect_fn_num(ta, "function run(){ let x = 5; function f(){ return x; }" ++
        " return f(); } run()", 5);
    // A later assignment is observed through the same cell.
    try expect_fn_num(ta, "function run(){ var x = 5; function f(){ return x; } x = 6;" ++
        " return f(); } run()", 6);
    // Calling before the initializer line sees the spec's hoisted undefined (0 via typeof probe).
    try expect_fn_num(ta, "function run(){ var r = f(); var x = 5; function f(){ return x; }" ++
        " return r === undefined ? 1 : 0; } run()", 1);
    // A loop-body var shares one binding with the declaration (var scoping, not per-iteration).
    try expect_fn_num(ta, "function run(){ var i = 0; while (i < 3) { var x = i; i = i + 1; }" ++
        " function f(){ return x; } return f(); } run()", 2);
    // The expression path is untouched: a function expression still captures by statement order.
    try expect_fn_num(ta, "function run(){ var x = 5; var f = function(){ return x; };" ++
        " return f(); } run()", 5);
    // Transitive: an expression inside a hoisted declaration reaches the outer local through
    // the declaration's own capture chain.
    try expect_fn_num(ta, "function run(){ var x = 1; function f(){" ++
        " var g = function(){ return x; }; return g(); } return f(); } run()", 1);
    // A declaration nested two functions deep captures the middle function's local.
    try expect_fn_num(ta, "function run(){ function mk(){ var st = 9; function help(){" ++
        " return st; } return help(); } return mk(); } run()", 9);
    // A hoisted declaration referencing a catch-binding name binds the entry cell; the catch
    // entry re-cells the thrown value for its own body, so the declaration keeps observing the
    // entry cell (undefined here), a known looseness, identical on both backends.
    try expect_fn_num(ta, "function run(){ function f(){ return typeof e; } try { throw 1; }" ++
        " catch (e) { } return f() === 'undefined' ? 1 : 0; } run()", 1);
}

test "register backend: a named generator and an async function declaration match the oracle" {
    const ta = std.testing.allocator;
    // A named generator declaration resumed via next(): the name parses and the coroutine
    // yields a sequence. A named async function declaration falls off the end resolving its
    // promise; the awaited value flows in as a microtask. Both are hoisted to a global and
    // drive on the register backend, matching the stack oracle's console output line-for-line.
    try expect_register_drain_matches(ta, reg_gen_setup,
        \\function* g() { yield 1; yield 2; }
        \\var it = g();
        \\console.log(next(it).value); console.log(next(it).value); console.log(next(it).done);
    );
    try expect_register_drain_matches(ta, reg_async_setup,
        \\async function f() { var x = await promiseResolve(41); console.log(x + 1); }
        \\f();
    );
}

test "register backend: top-level script var hoisting matches the oracle" {
    const ta = std.testing.allocator;
    // Top-level script vars are predeclared to undefined before the body runs. Initializers
    // still execute at their declaration point, and duplicate vars keep one binding.
    const cases = [_][]const u8{
        "y; var y = 1;",
        "var a = b; var b = 2; a",
        "if (1) { c; } var c = 3;",
        "for (var i = 0; i < 1; i = i + 1) { d; var d = 4; }",
        "if (x !== undefined) { throw 1; } var x = true; x",
        "if (x !== undefined) { throw 1; } var x = true; function f(){} x",
        "function f(){return 1;} var f; f()",
    };
    for (cases) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(src);
        try expect_same_completion(oracle.completion(), reg.completion());
    }
    // `typeof x` on an unresolvable identifier does not throw (typeof of an unresolvable
    // reference is "undefined"), so it diverges from a bare forward reference, on both backends.
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try oracle.run_script("typeof undeclaredX;");
    try std.testing.expectEqualStrings("undefined", oracle.completion().as(value.String).bytes);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try reg.run_register("typeof undeclaredX;");
    try std.testing.expectEqualStrings("undefined", reg.completion().as(value.String).bytes);
}

test "register backend: var x = x resolves x to the outer/global (declare-after-compile)" {
    const ta = std.testing.allocator;
    // `var x = x` compiles the initializer while the new x is still invisible, so the RHS x
    // resolves to an outer/global x (the oracle's declare-after-compile order), not a self-read
    // of the binding being declared. With a global x set first, both backends read it.
    {
        const src = "x = 9; var x = x; x";
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(src);
        try std.testing.expectEqual(@as(f64, 9), reg.completion().as_number());
        try expect_same_completion(oracle.completion(), reg.completion());
    }
    // With no outer x, the RHS reads the hoisted script binding's initial undefined.
    {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script("var z = z; z");
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register("var z = z; z");
        try expect_same_completion(oracle.completion(), reg.completion());
        try std.testing.expect(oracle.completion().is(.undef));
    }
}

test "register backend: an object built in a loop body keeps its shape (no cache thrash)" {
    const ta = std.testing.allocator;
    // The create-in-a-loop shape: a `var o = {a, b}` rebuilt each iteration, with the loop
    // cond and update around it. The register backend pre-reserves o's slot above the temp
    // floor, so the cond's compare temp and the update's scratch never land on o and drop its
    // live object before the body rebuilds it (which would thrash the shape-transition cache).
    // Output and heap cleanliness must still match the oracle. Covers nested loops, a
    // var declared in an if, and a var declared inside the loop body.
    const scripts = [_][]const u8{
        "var s = 0; for (var i = 0; i < 50; i = i + 1)" ++
            " { var o = {a: i, b: i + 1}; s = s + o.b; } s",
        "var t = 0; for (var i = 0; i < 30; i = i + 1) {" ++
            " var o = {a: i, b: i + 1}; o.a = o.a + 1; t = t + o.a + o.b; } t",
        "var s = 0; for (var i = 0; i < 5; i = i + 1) {" ++
            " for (var j = 0; j < 5; j = j + 1) { var o = {a: i, b: j}; s = s + o.a + o.b; } } s",
        "var s = 0; for (var i = 0; i < 10; i = i + 1) {" ++
            " if (i > 4) { var o = {a: i}; s = s + o.a; } } s", // a var declared in an if-in-loop
        "var o; for (var i = 0; i < 3; i = i + 1) { o = {a: i}; } o.a", // a var declared outside
    };
    for (scripts) |src| try expect_register_matches(ta, src);
}

test "register backend: the for-update aliasing case (r_add i,i,1) counts correctly" {
    const ta = std.testing.allocator;
    var reg = try Engine.init(ta);
    defer reg.deinit();
    // `i = i + 1` in the for-update compiles to `r_add i, i, <1>` (dst aliases source a).
    // Reading both operands before the dst drop makes it correct.
    try reg.run_register("for (var i = 0; i < 5; i = i + 1) { } i");
    try std.testing.expectEqual(@as(f64, 5), reg.completion().as_number());
    try std.testing.expectEqual(@as(u32, 0), reg.gc_object_count());
}

test "register backend: fuel parity bounds an unbounded loop" {
    const ta = std.testing.allocator;
    var reg = try Engine.init(ta);
    defer reg.deinit();
    reg.budget = 200_000; // the bound fires in milliseconds, same check
    // Determinism: fuel is spent one-per-op and checked at the back-edge, exactly as the
    // stack VM, so an infinite loop terminates with FuelExhausted rather than hanging.
    const loop = "var i = 0; while (i < 1) { i = i; }";
    try std.testing.expectError(error.FuelExhausted, reg.run_register(loop));
}

test "register backend: switch and break match the stack oracle" {
    const ta = std.testing.allocator;
    // switch lowers to existing ops (dup/eq/jump_if_false/jump/pop on the stack; r_eq/r_jump on
    // registers), so the two backends must agree bit-for-bit. Covers per-case break,
    // fall-through accumulation (no break), default-only, break-exits-early, an empty switch, a
    // `var` declared in a case (the register prescan edge: the slot must be pre-reserved or
    // find_local_any panics), a switch over strings, a default clause in the middle reached by
    // no match then falling through, a nested switch each with its own break, and a switch as a
    // function body returning per case. Each runs the stack oracle (run_script) and the register
    // backend (run_register); the completion and the residual heap must match, and each deinit
    // asserts the heap emptied.
    const scripts = [_][]const u8{
        "var r=0; switch(2){ case 1: r=10; break; case 2: r=20; break; } r", // -> 20
        "var r=0; switch(2){ case 1: r=r+1; case 2: r=r+2; case 3: r=r+3; } r", // fall-through -> 5
        "var r=0; switch(9){ default: r=7; } r", // default-only -> 7
        "var r=0; switch(1){ case 1: r=1; break; case 2: r=2; } r", // break exits early -> 1
        "var r=5; switch(1){} r", // an empty switch drops the discriminant and runs no body -> 5
        "var r=0; switch(1){ case 1: var q=8; r=q; break; } r", // a var in a case body -> 8
        // a switch over strings (=== on string discriminants) -> 2
        "var r=0; switch(\"b\"){ case \"a\": r=1; break; case \"b\": r=2; break; } r",
        // a default in the middle, reached by no match, falling through into a later case -> 102
        "var r=0; switch(5){ case 1: r=1; break; default: r=r+100; case 2: r=r+2; } r",
        // a nested switch with its own break; the outer then continues and breaks -> 11
        "var r=0; switch(1){ case 1: switch(2){ case 2: r=r+10; break; } r=r+1; break; } r",
        // a switch as a function body, returning per case (an early return skips the disc pop)
        "function f(x){switch(x){case 1:return 10;case 2:return 20;}return -1;} f(2)", // -> 20
    };
    for (scripts) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("register/oracle switch mismatch on: {s}\n", .{src});
            return err;
        };
        try std.testing.expectEqual(oracle.gc_object_count(), reg.gc_object_count());
    }
}

test "labeled statements: break and continue match the stack oracle" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var x=0; outer: { x=1; break outer; x=2; } String(x)", "1" },
        .{
            "var s=0; outer: for(var i=0;i<3;i=i+1){" ++
                " for(var j=0;j<3;j=j+1){ if(i===1 && j===1) break outer; s=s+1; } } String(s)",
            "4",
        },
        .{
            "var s=0; outer: for(var i=0;i<3;i=i+1){" ++
                " for(var j=0;j<3;j=j+1){ if(j===1) continue outer; s=s+1; } } String(s)",
            "3",
        },
        .{ "var x=0; outer: { switch(1){ case 1: x=1; break outer; } x=2; } String(x)", "1" },
        .{
            "var s=0; outer: for(var i=0;i<3;i=i+1){" ++
                " switch(i){ case 1: continue outer; } s=s+1; } String(s)",
            "2",
        },
        .{
            "var s=0; outer: for (var x of [1,2,3]) {" ++
                " if (x===2) continue outer; s+=x; } String(s)",
            "4",
        },
        .{ "var s=''; outer: for (var x of [1,2,3]) { if (x===2) break outer; s+=x; } s", "1" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

fn std_setup(engine: *Engine) anyerror!void {
    try register_std(engine);
}

// Run `src` on both backends with `setup`, asserting the string completion equals `want` on
// each and that the residual heaps match. String()/JSON are the same native on both backends,
// so this proves both the native's correctness (vs `want`) and that the two call paths
// (the native-call arm, arg borrow/drop) leak nothing.
fn expect_completion_string(
    ta: std.mem.Allocator,
    setup: *const fn (*Engine) anyerror!void,
    src: []const u8,
    want: []const u8,
) !void {
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try setup(&oracle);
    try oracle.run_script(src);
    try std.testing.expect(oracle.completion().is(.string));
    try std.testing.expectEqualStrings(want, oracle.completion().as(value.String).bytes);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try setup(&reg);
    try reg.run_register(src);
    try std.testing.expect(reg.completion().is(.string));
    try std.testing.expectEqualStrings(want, reg.completion().as(value.String).bytes);
    try std.testing.expectEqual(oracle.gc_object_count(), reg.gc_object_count());
}

test "String() and JSON match the stack oracle and produce the right values" {
    const ta = std.testing.allocator;
    const cases = [_]struct { src: []const u8, want: []const u8 }{
        .{ .src = "String(1)", .want = "1" },
        .{ .src = "String(true)", .want = "true" },
        .{ .src = "String(\"x\")", .want = "x" },
        .{ .src = "String()", .want = "" },
        .{ .src = "var o = {}; String(o)", .want = "[object Object]" },
        .{ .src = "JSON.stringify(42)", .want = "42" },
        .{ .src = "JSON.stringify(\"hi\")", .want = "\"hi\"" },
        .{ .src = "JSON.stringify(true)", .want = "true" },
        .{ .src = "JSON.stringify(null)", .want = "null" },
        .{ .src = "JSON.stringify([1, 2, 3])", .want = "[1,2,3]" },
        .{ .src = "JSON.stringify({a: 1, b: [2, 3]})", .want = "{\"a\":1,\"b\":[2,3]}" },
    };
    for (cases) |c| try expect_completion_string(ta, std_setup, c.src, c.want);
    // A parse/stringify round trip recovers the values (a number completion on both backends).
    const round = "var o = JSON.parse(JSON.stringify({a: 1, b: 2})); o.a + o.b";
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std_setup(&oracle);
    try oracle.run_script(round);
    try std.testing.expectEqual(@as(f64, 3), oracle.completion().as_number());
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std_setup(&reg);
    try reg.run_register(round);
    try std.testing.expectEqual(@as(f64, 3), reg.completion().as_number());
    try std.testing.expectEqual(oracle.gc_object_count(), reg.gc_object_count());
}

test "break outside a switch or loop is a syntax error on both backends" {
    const ta = std.testing.allocator;
    // break_depth == 0 at compile time -> IllegalBreak, surfaced through the engine as the
    // same error on both backends (a top-level break, and a break inside a function body).
    const bad = [_][]const u8{
        "break;",
        "function f(){ break; } f()",
        "break nowhere;",
        "same: { same: { break same; } }",
    };
    for (bad) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try std.testing.expectError(error.IllegalBreak, oracle.run_script(src));
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try std.testing.expectError(error.IllegalBreak, reg.run_register(src));
    }
}

fn reg_gen_setup(engine: *Engine) anyerror!void {
    try register_console(engine);
    try engine.define_native("next", &native_next);
}

fn reg_async_setup(engine: *Engine) anyerror!void {
    try register_console(engine);
    try engine.define_native("promiseResolve", &native_promise_resolve);
    try engine.define_native("promiseReject", &native_promise_reject);
}

// Run `src` through the stack oracle (run_script) and the register backend, draining the
// microtask queue on each, then assert the captured console output is line-for-line
// identical. Each engine's deinit asserts the heap emptied (no leak, no double free),
// so a coroutine save/restore that leaked the saved window or double-freed a ref trips it.
fn expect_register_drain_matches(
    ta: std.mem.Allocator,
    setup: *const fn (*Engine) anyerror!void,
    src: []const u8,
) !void {
    // The register coroutine drive (native_next) and async resume (the job drain) route to
    // the active backend through a comptime branch on build_options.register_vm. Under the
    // stack default those routes select the stack VM, which cannot resume a register
    // coroutine, so this register-backend drain cross-check runs only under -Dregister_vm=true
    // (where the whole suite already executes on the register backend and covers these paths).
    if (!build_options.register_vm) return;
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try setup(&oracle);
    try oracle.run_script(src);
    try oracle.run_pending_jobs();
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try setup(&reg);
    try reg.run_register(src);
    try reg.run_pending_jobs();
    std.testing.expectEqual(oracle.console.items.len, reg.console.items.len) catch |err| {
        std.debug.print("register/oracle console length mismatch on: {s}\n", .{src});
        return err;
    };
    for (oracle.console.items, reg.console.items) |o, r| {
        std.testing.expectEqualStrings(o, r) catch |err| {
            std.debug.print("register/oracle console mismatch on: {s}\n", .{src});
            return err;
        };
    }
}

test "register backend: generators (sequence, state, sent values) match the oracle" {
    const ta = std.testing.allocator;
    // A generator call builds a coroutine; next() resumes it (the register split save/restore
    // rebuilds the window each resume). Each script logs the iteration the same on both
    // backends; the deinit leak assert proves the saved window frees with no double-drop.
    const scripts = [_][]const u8{
        // a yielded sequence consumed via iteration -> 1, false, 2, true
        \\var g = function*() { yield 1; yield 2; };
        \\var it = g();
        \\var a = next(it); var b = next(it); var c = next(it);
        \\console.log(a.value); console.log(a.done); console.log(b.value); console.log(c.done);
        ,
        // state carried across yields in a named local (saved_locals) -> 1, 2, 3
        \\var g = function*() { var n = 0; while (n < 3) { n = n + 1; yield n; } };
        \\var it = g();
        \\console.log(next(it).value); console.log(next(it).value); console.log(next(it).value);
        ,
        // an iterative fibonacci counter across yields -> 0, 1, 1, 2, 3
        \\var g = function*() { var a = 0; var b = 1; var i = 0;
        \\  while (i < 5) { yield a; var t = a + b; a = b; b = t; i = i + 1; } };
        \\var it = g();
        \\console.log(next(it).value); console.log(next(it).value); console.log(next(it).value);
        \\console.log(next(it).value); console.log(next(it).value);
        ,
        // sent values delivered into the yield expression -> 11, 101
        \\var g = function*(x) { var y = yield x + 1; yield y + 1; };
        \\var it = g(10);
        \\var a = next(it); var b = next(it, 100);
        \\console.log(a.value); console.log(b.value);
        ,
        \\var g = function*() { yield; yield };
        \\var it = g();
        \\var a = next(it); var b = next(it); var c = next(it);
        \\console.log(a.value); console.log(a.done);
        \\console.log(b.value); console.log(c.done);
        ,
    };
    for (scripts) |src| try expect_register_drain_matches(ta, &reg_gen_setup, src);
}

test "bare yield returns undefined on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "function* g(){ yield; } String(g().next().value)", "undefined" },
        .{ "function* g(){ yield } String(g().next().value)", "undefined" },
        .{ "function* g(){ var x = (yield, 1); } String(g().next().value)", "undefined" },
        .{ "function* g(){ var x = true ? yield : 1; } String(g().next().value)", "undefined" },
        .{ "function* g(){ yield\n1; } String(g().next().value)", "undefined" },
        .{ "function* g(){ yield /*\n*/ 1; } String(g().next().value)", "undefined" },
        .{ "function* g(){ yield // c\r1; } String(g().next().value)", "undefined" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);

    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(
        error.UnexpectedToken,
        oracle.run_script("function* g(){ yield\n* [1]; }"),
    );
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std.testing.expectError(
        error.UnexpectedToken,
        reg.run_register("function* g(){ yield /*\n*/ * [1]; }"),
    );
}

test "register backend: async/await resumes through the microtask drain match the oracle" {
    const ta = std.testing.allocator;
    // An async call builds a coroutine + a result promise and drives it to the first await;
    // an await reaction resumes it through the job queue when the awaited promise settles.
    // run_pending_jobs drains both backends; the console must match line-for-line.
    const scripts = [_][]const u8{
        // await a resolved value, after the synchronous tail -> sync, 10, done
        \\var p = promiseResolve(10);
        \\var f = async function() { var x = await p; console.log(x); console.log("done"); };
        \\f();
        \\console.log("sync");
        ,
        // a chain of awaits threads values through microtasks -> 11
        \\var f = async function() {
        \\  var a = await promiseResolve(1);
        \\  var b = await promiseResolve(a + 10);
        \\  console.log(b);
        \\};
        \\f();
        ,
        // await binds tighter than a binary operator -> 3
        \\var f = async function() { console.log(await promiseResolve(2) + 1); };
        \\f();
        ,
        // awaiting a non-promise resumes on the next tick -> sync, 7
        \\var f = async function() { var x = await 7; console.log(x); };
        \\f();
        \\console.log("sync");
        ,
        // a rejected await abandons the body (no log), leak-free
        \\var p = promiseReject(0);
        \\var f = async function() { await p; console.log("unreached"); };
        \\f();
        ,
    };
    for (scripts) |src| try expect_register_drain_matches(ta, &reg_async_setup, src);
}

// Run `src` through the stack oracle (run_script) and the register backend, assert the
// completions are identical, then verify the register run leaks nothing: a top-level
// var is a frame local (freed at unwind), so the only heap value still live is the
// completion. Replacing it with a number (a second run) drops it, and with no host global
// registered the heap must return to 0.
fn expect_register_matches(ta: std.mem.Allocator, src: []const u8) !void {
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try reg.run_register(src);
    expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
        std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
        return err;
    };
    try reg.run_register("0"); // drop a heap completion's hold
    try std.testing.expectEqual(@as(u32, 0), reg.gc_object_count());
}

test "register backend: strings, objects, arrays, and property access match the oracle" {
    const ta = std.testing.allocator;
    // Function-free scripts exercising strings, objects, arrays, and property access, each
    // ending in a number / bool / undefined completion. Every one runs on both backends and
    // ends with the heap clean.
    const scripts = [_][]const u8{
        "var s = \"hello\"; s.length", // string .length -> 5
        "\"ab\" + \"cd\" == \"abcd\"", // concat + strict-equal -> true
        "var o = {a: 1, b: 2}; o.a + o.b", // object literal + property reads -> 3
        "var o = {}; o.x = 5; o.x = o.x + 4; o.x", // property new key, then overwrite -> 9
        "var a = {x: 1}; var b = {x: 2}; b.x = 7; a.x + b.x", // sibling shapes -> 8
        "var o = {a: 1}; o.z", // a missing property reads undefined
        "var o = {p: {q: 5}}; o.p.q", // nested object literal + chain -> 5
        "var x = {a: {b: {c: 7}}}; x.a.b.c", // a property chain a.b.c -> 7
        "var a = [10, 20, 30]; a[0] + a[1] + a[2]", // array literal + indexing -> 60
        "var a = [10, 20, 30]; a.length", // array .length -> 3
        "var a = [10, 20, 30]; a[9]", // out-of-range index -> undefined
        "var a = [{v: 1}, {v: 2}, {v: 3}]; a[0].v + a[1].v + a[2].v", // array of objects -> 6
        "var a = [, 10, ,]; a.length", // array elisions become undefined slots -> 3
        "var a = [, 10, ,]; a[0]", // the leading elision reads as undefined
        "var a = [1,]; a.length", // a trailing comma is still not an element -> 1
        "var a = [1,,]; a.length", // one elision before the trailing comma -> 2
        "var a = [,...[2]]; a[0]", // elision before spread still occupies one slot
        "var o = {a: 5}; var s = 0; for (var i = 0; i < 4; i = i + 1) s = s + o.a; s", // IC -> 20
    };
    for (scripts) |src| try expect_register_matches(ta, src);
}

test "register backend: string concat including the dst == a aliasing case" {
    const ta = std.testing.allocator;
    // The completions are heap Strings, compared by bytes; the helper also proves no leak and
    // (under ReleaseSafe) no double-free. The third script is the aliasing case: `s = s + s
    // + s` lands the result in the same register holding an operand, so the result String
    // must be fully materialized before the write drops the old `s`.
    const scripts = [_][]const u8{
        "\"hello\"", // a bare string literal -> "hello"
        "\"ab\" + \"cd\"", // concatenation -> "abcd"
        "var s = \"x\"; s = s + s + s; s", // dst == a aliasing -> "xxx"
        "var s = \"x\"; s += \"y\"; s", // compound concat-assign -> "xy"
        "typeof 5", // typeof yields a pooled type name -> "number"
        "var o = {}; typeof o", // -> "object"
        "typeof undefined", // -> "undefined"
    };
    for (scripts) |src| try expect_register_matches(ta, src);
}

test "register backend: a host global read resolves through load_global" {
    const ta = std.testing.allocator;
    // typeof Math reads the shared host global (load_global); typeof Math.floor reads a
    // property off it (get_prop) - both without a call (calls are not handled). Math is
    // registered on both engines, so load_global resolves the same slot.
    const cases = [_]struct { src: []const u8, want: []const u8 }{
        .{ .src = "typeof Math", .want = "object" },
        .{ .src = "typeof Math.floor", .want = "function" },
    };
    for (cases) |c| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try register_math(&oracle);
        try oracle.run_script(c.src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_math(&reg);
        try reg.run_register(c.src);
        try std.testing.expectEqualStrings(c.want, oracle.completion().as(value.String).bytes);
        try expect_same_completion(oracle.completion(), reg.completion());
        // Drop the completion String; only the registered Math object remains (baseline 1).
        try reg.run_register("0");
        try std.testing.expectEqual(@as(u32, 1), reg.gc_object_count());
    }
}

test "register backend: an implicit global store and read round-trip" {
    const ta = std.testing.allocator;
    // x is undeclared, so `x = 5` is an implicit global store (r_store_global dups the value
    // in, the register keeps owning it) and `x` is a global read - matching the stack oracle.
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try oracle.run_script("x = 5; x");
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try reg.run_register("x = 5; x");
    try std.testing.expectEqual(@as(f64, 5), reg.completion().as_number());
    try expect_same_completion(oracle.completion(), reg.completion());
    // The global x holds a number (no GC object), so the heap is at baseline 0.
    try std.testing.expectEqual(@as(u32, 0), reg.gc_object_count());
}

test "register backend: an inherited prototype method reads through the proto chain" {
    const ta = std.testing.allocator;
    // toString is inherited from Object.prototype, so reading it exercises proto_lookup and
    // the depth-1 proto IC (a read, not a call).
    const src = "var o = {}; typeof o.toString";
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_prototypes(&oracle);
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_prototypes(&reg);
    const baseline = reg.gc_object_count(); // the registered prototype objects
    try reg.run_register(src);
    try std.testing.expectEqualStrings("function", reg.completion().as(value.String).bytes);
    try expect_same_completion(oracle.completion(), reg.completion());
    try reg.run_register("0"); // drop the completion String; the transient object is freed
    try std.testing.expectEqual(baseline, reg.gc_object_count());
}

// Runs `src` on the stack oracle and the register backend with the default std bundle, asserts
// the completion String equals `want` and the two backends agree, then checks the two heaps
// retain exactly the same object count. A function-free script pins nothing, so both deltas
// are zero (a strict return to baseline); a function-bearing script persists its top-level vars
// as host globals by design (a closure may capture one, and the bytecode outlives the run), so
// the invariant is backend symmetry: a dup/drop imbalance in one backend shows as a delta
// mismatch, and a symmetric phantom ref still fails the testing-allocator teardown check at
// deinit.
pub fn expect_str_method(ta: std.mem.Allocator, src: []const u8, want: []const u8) !void {
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_std(&oracle);
    const oracle_baseline = oracle.gc_object_count();
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    const baseline = reg.gc_object_count();
    try reg.run_register(src);
    expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
        std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
        return err;
    };
    std.testing.expectEqualStrings(want, reg.completion().as(value.String).bytes) catch |err| {
        std.debug.print("wrong result on script: {s}\n", .{src});
        return err;
    };
    try reg.run_register("0"); // drop the completion String on both backends, then compare
    try oracle.run_script("0");
    const oracle_delta = oracle.gc_object_count() - oracle_baseline;
    const reg_delta = reg.gc_object_count() - baseline;
    std.testing.expectEqual(oracle_delta, reg_delta) catch |err| {
        std.debug.print("backend heap-delta mismatch on script: {s}\n", .{src});
        return err;
    };
}

test "leak oracle: a function-bearing script persists symmetric globals, not a leak" {
    const ta = std.testing.allocator;
    // A source with a function compiles top-level vars as host globals (a closure may
    // capture one), so `o` and its closure legitimately outlive the run on both backends;
    // the deinit teardown then frees them. A strict return-to-baseline check would report
    // them as a 2-object leak.
    try expect_str_method(
        ta,
        "var o={}; o.x = function(s){ return s.length; }; typeof o",
        "object",
    );
    try expect_str_method(ta, "var f = function(){ return 7; }; String(f())", "7");
    // A function-free script still pins nothing: both deltas are zero.
    try expect_str_method(ta, "var o={}; o.x = 5; typeof o.x", "number");
}

test "register backend: an object self-cycle is reclaimed by the collector" {
    const ta = std.testing.allocator;
    var reg = try Engine.init(ta);
    defer reg.deinit();
    // var o = {}; o.self = o builds a refcount cycle: o.self owns o, and o is a frame local.
    // The local frees at the run unwind, leaving o held only by its own slot: an
    // unreachable cycle refcount alone cannot free. The completion is 0, so nothing pins it.
    try reg.run_register("var o = {}; o.self = o; 0");
    try std.testing.expect(reg.gc_object_count() > 0); // refcount cannot free the cycle
    reg.collect(); // the run-boundary collector reclaims it
    try std.testing.expectEqual(@as(u32, 0), reg.gc_object_count());
}

test "register backend: closure properties and function prototypes match the oracle" {
    const ta = std.testing.allocator;
    // The OOP property layer: function statics, the auto-vivified `prototype` and its
    // `constructor` back-link, a function-valued static then called, and a missing static
    // reading undefined. Each runs on both backends with identical completions; the deinit
    // check proves the closure<->prototype cycle collects with no leak.
    const scripts = [_][]const u8{
        "function f(){} f.x = 7; f.x", // a function static -> 7
        "function C(){} C.prototype.m = 5; C.prototype.m", // a property on f.prototype -> 5
        "function C(){} typeof C.prototype", // prototype auto-vivifies to an object -> "object"
        "function C(){} C.prototype.constructor === C", // the constructor back-link -> true
        // a function-valued static, read back through the closure prop and called -> 9
        "function f(){} f.thrower = function(){ return 9; }; f.thrower()",
        "function f(){} typeof f.nope", // a missing static reads undefined -> "undefined"
        "function f(){} f.a = 1; f.b = 2; f.a + f.b", // two statics on one function -> 3
    };
    for (scripts) |src| try expect_register_fn(ta, src);
}

test "this/new/instanceof: the OOP runtime battery matches the stack oracle on both backends" {
    const ta = std.testing.allocator;
    // The full this/new/instanceof battery. Each is function-bearing (it defines a
    // constructor), so closures persist as globals and the per-engine deinit leak assert is the
    // leak check (the instance, the receiver-transfer, and the construct-return are the
    // refcount surface). Both backends must yield identical completions.
    const scripts = [_][]const u8{
        "function C(){ this.x = 1; } new C().x", // construct sets `this`, instance returned -> 1
        "function C(){ return {y: 2}; } new C().y", // a returned object supersedes the instance
        "function C(){ this.x = 1; return 5; } new C().x", // a primitive return is ignored -> 1
        // a proto method called on a fresh instance through the prototype chain -> 9
        "function C(){} C.prototype.m = function(){ return 9; }; new C().m()",
        "function C(){} new C() instanceof C", // an instance is an instanceof its constructor
        "function C(){} ({}) instanceof C", // a plain object is not -> false
        "function C(){} 1 instanceof C", // a primitive is not -> false
        // a method call binds the receiver as `this`, read back through a property -> 7
        "var o = { f: function(){ return this.v; }, v: 7 }; o.f()",
        "function f(){ return typeof this; } f()", // a plain call's `this` is undefined
        // a constructor's `this` is an instance of itself (the sta.js guard) -> true
        "function C(){ this.ok = this instanceof C; } new C().ok",
        "function C(){ this.ok = new.target === C; } new C().ok", // constructor sees itself
        "function C(){ return typeof new.target; } C()", // plain call has no new target
        "var o = { m: function(){ return typeof new.target; } }; o.m()", // methods are plain calls
        // the instanceof walk and the proto method both resolve through the one prototype -> 12
        "function C(){ this.v = 5; } C.prototype.add = function(n){ return this.v + n; };" ++
            " var c = new C(); c.add(7)",
    };
    for (scripts) |src| try expect_register_fn(ta, src);
}

test "new: a constructor that throws frees the half-built instance exactly once (both backends)" {
    const ta = std.testing.allocator;
    // A throw mid-`new` is a delicate ownership edge: exec_new built the instance and
    // transferred it to the frame's `this`, so the throw's pop_frame drops it exactly once. A
    // double-drop trips ReleaseSafe, a missed drop trips the deinit leak check. The second case
    // gives the instance a GC-valued property so its slot is dropped too.
    const fns = [_][]const u8{
        // the bare instance is freed when the constructor frame unwinds -> caught 7
        "function C(){ throw 7; } var r = 0; try { new C(); } catch (e) { r = e; } r",
        // an instance carrying a GC property, all freed on the unwind -> caught 7
        "function C(){ this.box = {v: 1}; throw 7; } var r = 0;" ++
            " try { new C(); } catch (e) { r = e; } r",
    };
    for (fns) |src| try expect_register_fn(ta, src);
}

test "new: constructing a non-constructor is NotCallable on both backends" {
    const ta = std.testing.allocator;
    // `new` accepts only a plain closure; a number and a generator/async function are rejected
    // with NotCallable (uncatchable: it is an engine error, not a user throw), the same
    // rejection set on both backends. The deinit leak assert covers the dropped args/callee.
    const cases = [_][]const u8{
        "var x = 5; new x()", // a primitive constructor
        "function* g(){ yield 1; } new g()", // a generator is not constructable
        "var f = async function(){}; new f()", // an async function is not constructable
    };
    for (cases) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try std.testing.expectError(error.NotCallable, oracle.run_script(src));
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try std.testing.expectError(error.NotCallable, reg.run_register(src));
    }
}

test "this/new/instanceof: the sta.js Test262Error identity runs identically on both backends" {
    const ta = std.testing.allocator;
    // The sta.js Test262Error definition verbatim (incl. the no-`new` re-dispatch guard
    // `if (!(this instanceof Test262Error)) return new Test262Error(message)`), exercising the
    // whole this/new/instanceof surface in one program. Both a `new` call and a plain call must
    // produce a Test262Error whose toString is "Test262Error: x". Run through the stack oracle
    // and the register backend; the completion strings must be identical.
    const sta =
        \\function Test262Error(message) {
        \\  if (!(this instanceof Test262Error)) return new Test262Error(message);
        \\  this.message = message || "";
        \\}
        \\Test262Error.prototype.toString = function () {
        \\  return "Test262Error: " + this.message;
        \\};
        \\
    ;
    const cases = [_][]const u8{
        sta ++ "new Test262Error(\"x\").toString()", // construct then toString -> "Test262Error: x"
        sta ++ "Test262Error(\"x\").toString()", // a no-`new` call re-dispatches through `new`
    };
    for (cases) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(src);
        try std.testing.expectEqualStrings(
            "Test262Error: x",
            oracle.completion().as(value.String).bytes,
        );
        try expect_same_completion(oracle.completion(), reg.completion());
    }
}

// Build an object with a hand-wired user prototype: `parent` carries m=5, and `o` gets a
// non-root shape whose proto is parent. Registered as the global `o` so a script can read
// the inherited property through object_proto_lookup.
fn build_proto_inherit(engine: *Engine) !void {
    const m = try engine.heap.atoms.intern(engine.heap.gpa, "m");
    const k = try engine.heap.atoms.intern(engine.heap.gpa, "own");
    const parent = try value.new_object(&engine.heap); // ref 1
    try parent.set(&engine.heap, m, Value.num(5));
    const o = try value.new_object(&engine.heap);
    try o.set(&engine.heap, k, Value.num(1)); // transition o off the shared root shape
    o.shape.proto = parent; // transfer parent's ref to the (owning) shape proto edge
    try engine.define_global("o", Value.ref(o)); // transfers o's ref to the global
}

test "register backend: an object's user prototype resolves an inherited property" {
    const ta = std.testing.allocator;
    // object_proto_lookup must start at the receiver's own prototype (parent), not the null
    // intrinsic; a kind_proto-only walk would read undefined here. Looping warms the
    // proto IC, exercising the holder re-derivation on the warm-hit path; both backends agree.
    const src = "var s = 0; var i = 0; while (i < 4) { s = s + o.m; i = i + 1; } s"; // 5*4 -> 20
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try build_proto_inherit(&oracle);
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try build_proto_inherit(&reg);
    try reg.run_register(src);
    try std.testing.expectEqual(@as(f64, 20), reg.completion().as_number());
    try expect_same_completion(oracle.completion(), reg.completion());
}

// Run `src` through the stack oracle (run_script) and the register backend, asserting the
// completions are identical. A function-bearing script stores closures in globals (they
// persist across runs), so the no-leak guarantee is the deinit assert (it drops the globals,
// releases their programs, and collects any leftover cycle) rather than a mid-engine count.
fn expect_register_fn(ta: std.mem.Allocator, src: []const u8) !void {
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try reg.run_register(src);
    expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
        std.debug.print("register/oracle mismatch on script: {s}\n", .{src});
        return err;
    };
}

test "register backend: calls, recursion, and closures match the oracle" {
    const ta = std.testing.allocator;
    // Function-bearing scripts: a plain call, multi-arg, nested, recursion (factorial +
    // fibonacci), a capture read, a returned-and-later-called closure, a higher-order call, a
    // closure method (this dropped), and the arg-count edges (undefined fill / extras dropped,
    // the extras here are GC arrays so the deinit leak assert covers their drop). Each runs on
    // both backends; the completions must be identical and the deinit must find no leak.
    const scripts = [_][]const u8{
        "var f = (x) => x + 1; f(41)", // plain call -> 42
        "var add = (a, b) => a + b; add(2, 3)", // multi-arg -> 5
        "var sq = (x) => x * x; var g = (x) => sq(x) + 1; g(4)", // nested -> 17
        "var fact = (n) => n <= 1 ? 1 : n * fact(n - 1); fact(5)", // recursion -> 120
        "var fib = (n) => n < 2 ? n : fib(n - 1) + fib(n - 2); fib(10)", // fibonacci -> 55
        "var make = (x) => () => x + 1; var g = make(10); g()", // capture read -> 11
        "var make = (x) => (y) => x + y; var addx = make(3); addx(4)", // capture + param -> 7
        "var apply = (f, x) => f(x); var inc = (x) => x + 1; apply(inc, 41)", // higher-order -> 42
        "var obj = { f: (x) => x + 1 }; obj.f(10)", // closure method (this dropped) -> 11
        "var f = (a, b) => b; f(5)", // too-few args: b is undefined
        "var f = (a) => a; f(7, 8, 9)", // too-many args: extras dropped -> 7
        "var f = (a) => 0; f([1], [2], [3])", // GC-array extras dropped (no leak) -> 0
        // A counter via a captured object box: the closure mutates a property of the captured
        // object rather than the binding.
        "var counter = () => { var box = {n: 0};" ++
            " return () => { box.n = box.n + 1; return box.n; }; };" ++
            " var c = counter(); c(); c()", // -> 2
    };
    for (scripts) |src| try expect_register_fn(ta, src);
}

test "register backend: a method call passes the receiver as this (native)" {
    const ta = std.testing.allocator;
    // a.push(3) is a native method whose `this` is the array; the result is the new length.
    // No functions, so `a` is a frame local freed at unwind and the completion is a number:
    // the heap returns to the registered-prototype baseline.
    const src = "var a = [1, 2]; a.push(3); a.length"; // -> 3
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_prototypes(&oracle);
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_prototypes(&reg);
    const baseline = reg.gc_object_count(); // the registered prototype objects
    try reg.run_register(src);
    try std.testing.expectEqual(@as(f64, 3), reg.completion().as_number());
    try expect_same_completion(oracle.completion(), reg.completion());
    try reg.run_register("0"); // drop the completion
    try std.testing.expectEqual(baseline, reg.gc_object_count());
}

test "register backend: deep recursion errors cleanly without a leak (per-backend limit)" {
    const ta = std.testing.allocator;
    // Unbounded recursion: the stack oracle hits CallDepthExceeded at its frame cap. The
    // register frame is wider (reg_count >= local_count), so it may instead hit LocalsOverflow
    // if the window stack fills first; this tiny window keeps it CallDepthExceeded. Either
    // way both backends error cleanly, and the deinit asserts the unwind left no leak.
    const src = "var rec = (n) => rec(n + 1); rec(0)";
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(error.CallDepthExceeded, oracle.run_script(src));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    if (reg.run_register(src)) |_| {
        return error.ExpectedRecursionLimit; // a non-terminating recursion must error
    } else |err| {
        try std.testing.expect(err == error.CallDepthExceeded or err == error.LocalsOverflow);
    }
}

test "register backend: a closure-capture cycle is reclaimed by the collector" {
    const ta = std.testing.allocator;
    var reg = try Engine.init(ta);
    defer reg.deinit();
    // The IIFE builds o and an inner closure f that captures o, with o.f = f - a refcount
    // cycle (f's capture owns o, o.f owns f). It returns 0, so neither escapes; the IIFE
    // closure itself is a temp dropped at run end. refcount alone cannot free the o<->f cycle;
    // the run-boundary collector does.
    try reg.run_register("(() => { var o = {}; var f = () => o; o.f = f; return 0; })()");
    try std.testing.expect(reg.gc_object_count() > 0); // the cycle survives refcounting
    reg.collect();
    try std.testing.expectEqual(@as(u32, 0), reg.gc_object_count());
}

test "register backend: set_prop evaluates the object before the value (eval order)" {
    const ta = std.testing.allocator;
    // JS evaluates `obj.x = val` object first. With side-effecting subexpressions the order is
    // observable: a() appends "a" and returns the target object, b() appends "b" and returns
    // the stored value, so the oracle log is "ab" (not "ba"). The register compiler must emit
    // the object evaluation before the value's, not the reverse. r is the set_prop result (the value, 5); o.x is the stored value (5). It is
    // function-bearing, so the cross-check is run_script (oracle) vs run_register (register VM).
    const src =
        \\var log = "";
        \\var o = {};
        \\var a = () => { log = log + "a"; return o; };
        \\var b = () => { log = log + "b"; return 5; };
        \\var r = (a().x = b());
        \\log + ":" + r + ":" + o.x
    ;
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try oracle.run_script(src);
    try std.testing.expectEqualStrings("ab:5:5", oracle.completion().as(value.String).bytes);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try reg.run_register(src);
    try expect_same_completion(oracle.completion(), reg.completion());
}

test "register backend: a generator method call builds a coroutine like a plain call" {
    const ta = std.testing.allocator;
    // A generator/async closure reached as a method (o.gen()) re-shapes the call window and
    // builds the coroutine, exactly like a plain call; both spellings yield an iterator object.
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try reg.run_register("var o = {gen: function*(){ yield 1; }}; typeof o.gen();");
    try std.testing.expectEqualStrings("object", reg.completion().as(value.String).bytes);
    var ok = try Engine.init(ta);
    defer ok.deinit();
    try ok.run_register("var g = function*(){ yield 1; }; typeof g();");
    try std.testing.expectEqualStrings("object", ok.completion().as(value.String).bytes);
}

test "register backend: GC-value aliasing, property shuffles, and the set_prop case" {
    const ta = std.testing.allocator;
    // The aliasing hazards with heap values flowing through registers. Each runs on both
    // backends; expect_register_matches proves identical completions and (after dropping
    // the completion) a clean heap, so a missed read-before-drop reads freed bytes (a
    // ReleaseSafe trap) and a missed/extra drop trips the leak check.
    const scripts = [_][]const u8{
        // A heap-string left operand whose slot the right side overwrites: the left is
        // pre-copied (may_write_local), so the concat reads the old "x" -> "xy".
        "var s = \"x\"; var t = s + (s = \"y\"); t",
        // Assign-first, then read the updated binding -> "yy".
        "var s = \"x\"; (s = \"y\") + s",
        // A property shuffle: read o.b, write o.a, read back o.a -> 2.
        "var o = {a: 1, b: 2}; o.a = o.b; o.a",
        // The set_prop eval-order case with a self-referential read in the value: object o is
        // read first, then the value o.x + 1 (still the old 1) -> o.x becomes 2.
        "var o = {x: 1}; o.x = o.x + 1; o.x",
        // An array element aliased through an assignment operand: a is read (old [10,20,30]) on
        // the left, then reassigned to a number on the right; the index read sees the old array.
        "var a = [10, 20, 30]; var v = a[0] + (a = 99); a == 99 ? v : -1",
        // The set_prop object borrows dst itself: `x = (x.y = 7)` hands x's slot as dst, so the
        // object x must be copied out before the value (7) overwrites the slot; otherwise
        // r_set_prop would set a property on the number 7 (a TypeError). The old object is set
        // and then dropped when x becomes 7; the result is 7 on both backends.
        "var x = {a: 1}; x = (x.y = 7); x",
    };
    for (scripts) |src| try expect_register_matches(ta, src);
}

test "exceptions: the catch-only throw/try battery matches the stack oracle on both backends" {
    const ta = std.testing.allocator;
    // Function-free catch cases: the caught value is captured in a top-level local and read as
    // the completion, so expect_register_matches proves identical results and, after
    // dropping the completion, a clean heap on the register backend.
    const free = [_][]const u8{
        "var r = 0; try { throw 1 } catch (e) { r = e } r", // basic throw/catch -> 1
        "var r = 0; try { throw 2 + 3 } catch (e) { r = e } r", // a thrown expression -> 5
        "var r = 7; try { r = 1 } catch (e) { r = 2 } r", // no throw: the try body runs -> 1
        "var r = 5; try {} catch (e) { r = 9 } r", // an empty try, catch never entered -> 5
        // a throw inside a catch re-caught by an outer try -> 2
        "var r = 0; try { try { throw 1 } catch (e) { throw e + 1 } } catch (e) { r = e } r",
        // a bare catch discards the thrown value; the catch body still runs -> 1
        "var r = 0; try { throw 5 } catch { r = 1 } r",
    };
    for (free) |src| try expect_register_matches(ta, src);

    // A thrown string (a heap completion), compared by bytes; the helper drops it and checks 0.
    try expect_register_matches(ta, "var r = 0; try { throw \"boom\" } catch (e) { r = e } r");

    // Function-bearing catch cases: a throw crossing function frames, a function that throws
    // called from inside a try, and return-through-try (the handler must be trimmed so the
    // return is not caught). The deinit leak assert covers the persisted closures.
    const fns = [_][]const u8{
        // a function that throws, called from inside a try -> 42
        "function boom(){ throw 42 } var r = 0; try { boom() } catch (e) { r = e } r",
        // a throw across three nested frames caught at the top -> 99
        "function a(){ throw 99 } function b(){ a() } function c(){ b() }" ++
            " var r = 0; try { c() } catch (e) { r = e } r",
        // return through a try: the handler is trimmed at the frame's return, so the catch does
        // not swallow the returned value -> 5
        "function f(){ try { return 5 } catch (e) { return 0 } } f()",
        // a function that catches its own throw and returns the bound value -> 8
        "function f(){ var r = 0; try { throw 8 } catch (e) { r = e } return r } f()",
        // a thrown GC value (an object) caught and a property read off it -> 3
        "function f(){ try { throw {v: 3} } catch (e) { return e.v } } f()",
        // a thrown GC value across two frames: a's and b's windows drop on the unwind while the
        // object survives in the dup/move, landing in the top-level catch -> 5
        "function a(){ throw {v: 5} } function b(){ a() }" ++
            " var r = 0; try { b() } catch (e) { r = e.v } r",
        // a throw from deep inside a value-stack sub-expression: the abandoned operand temps and
        // the IIFE frame are dropped on the unwind, caught at the outer try -> 7
        "var r = 0; try { var z = (1 + 2) + (function(){ throw 3 })() } catch (e) { r = 7 } r",
    };
    for (fns) |src| try expect_register_fn(ta, src);
}

test "exceptions: an uncaught throw surfaces error.Thrown with the rendered value (both backends)" {
    const ta = std.testing.allocator;
    // An uncaught throw becomes error.Thrown with err_message = the thrown value rendered via
    // to_string, identical on both backends. The heap returns to baseline (pending_exception
    // dropped in unwind_all), which the deinit leak assert verifies.
    const cases = [_]struct { src: []const u8, msg: []const u8 }{
        .{ .src = "throw 1", .msg = "1" },
        .{ .src = "throw 2 + 3", .msg = "5" },
        .{ .src = "throw \"boom\"", .msg = "boom" },
        .{ .src = "throw true", .msg = "true" },
        .{ .src = "function f(){ throw 7 } f()", .msg = "7" },
        // a re-throw from a catch that escapes every handler
        .{ .src = "try { throw 1 } catch (e) { throw e + 9 }", .msg = "10" },
    };
    for (cases) |c| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try std.testing.expectError(error.Thrown, oracle.run_script(c.src));
        try std.testing.expectEqualStrings(c.msg, oracle.err_message.?);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try std.testing.expectError(error.Thrown, reg.run_register(c.src));
        try std.testing.expectEqualStrings(c.msg, reg.err_message.?);
    }
}

test "exceptions: without the Error built-ins a semantic fault stays fatal and uncatchable" {
    const ta = std.testing.allocator;
    // With no Error constructors registered, a semantic fault cannot mint a JS Error, so it stays
    // fatal even inside a try: a ReferenceError and a TypeError propagate past the catch as their
    // raw error, and fuel exhaustion always does the same. A catch that swallowed
    // FuelExhausted would defeat the instruction budget. Identical on both backends.
    const ref = "try { missingGlobal } catch (e) { 0 }"; // ReferenceError, not caught
    const typ = "var x = null; try { x.field } catch (e) { 0 }"; // TypeError, not caught
    const fuel = "try { while (1) {} } catch (e) { 0 }"; // FuelExhausted, not caught
    inline for (.{
        .{ ref, error.ReferenceError },
        .{ typ, error.TypeError },
        .{ fuel, error.FuelExhausted },
    }) |pair| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        oracle.budget = 200_000;
        try std.testing.expectError(pair[1], oracle.run_script(pair[0]));
        var reg = try Engine.init(ta);
        defer reg.deinit();
        reg.budget = 200_000;
        try std.testing.expectError(pair[1], reg.run_register(pair[0]));
    }
}

// What a throws-battery script's completion must be: a true boolean (a class check) or a
// specific string (a name/message). The assertion runs while the engines are still live.
const ThrowExpect = union(enum) { true_bool, string: []const u8 };

// Run `src` on the stack oracle and the register backend, each with the std bundle and the
// throwTypeError native, asserting the two completions agree and equal `want`. The deinit leak
// assert is the stronger check: a caught Error must drop exactly once, or the live-object count
// at deinit is non-zero. The completion is checked before either deinit runs.
fn expect_dual_throws(ta: std.mem.Allocator, src: []const u8, want: ThrowExpect) !void {
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_std(&oracle);
    try oracle.define_native("throwTypeError", &native_throw_type_error);
    try oracle.run_script(src);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    try reg.define_native("throwTypeError", &native_throw_type_error);
    try reg.run_register(src);
    expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
        std.debug.print("register/oracle mismatch on throws script: {s}\n", .{src});
        return err;
    };
    const c = oracle.completion();
    switch (want) {
        .true_bool => try std.testing.expect(c.is(.boolean) and c.as_bool()),
        .string => |s| {
            try std.testing.expect(c.is(.string));
            try std.testing.expectEqualStrings(s, c.as(value.String).bytes);
        },
    }
}

test "exceptions: engine semantic faults and native throws are catchable JS Errors" {
    const ta = std.testing.allocator;
    // With the Error built-ins registered, a semantic fault (TypeError/ReferenceError/a not-
    // callable call) and a native throw (the host channel) become catchable JS Error objects with
    // the right class, name, and message (the negative-runtime tests' "throws a TypeError" path).
    // Each script ends in a bool/string that proves the catch saw the right error; both backends
    // run identically (expect_dual_throws) and leak-clean (the deinit assert).
    const t = ThrowExpect.true_bool;
    // a null-receiver member read is a catchable TypeError, chaining to Error.prototype
    try expect_dual_throws(
        ta,
        "var r=false; try { null.x } catch(e){ r = e instanceof TypeError } r",
        t,
    );
    try expect_dual_throws(
        ta,
        "var r=false; try { null.x } catch(e){ r = e instanceof Error } r",
        t,
    );
    // an unresolved global is a catchable ReferenceError
    try expect_dual_throws(
        ta,
        "var r=false; try { nopeNope() } catch(e){ r = e instanceof ReferenceError } r",
        t,
    );
    // a not-callable call and a non-callable instanceof RHS are catchable TypeErrors
    try expect_dual_throws(
        ta,
        "var r=false; try { (5)() } catch(e){ r = e instanceof TypeError } r",
        t,
    );
    try expect_dual_throws(
        ta,
        "var r=false; try { ({}) instanceof 5 } catch(e){ r = e instanceof TypeError } r",
        t,
    );
    // a set on a null receiver is a catchable TypeError
    try expect_dual_throws(
        ta,
        "var r=false; try { var n=null; n.p=1 } catch(e){ r = e instanceof TypeError } r",
        t,
    );
    // a native that throws via the host channel is caught with the right class
    try expect_dual_throws(
        ta,
        "var r=false; try { throwTypeError() } catch(e){ r = e instanceof TypeError } r",
        t,
    );
    // a function whose body faults, caught at the call site (the assert.throws shape)
    try expect_dual_throws(
        ta,
        "function bad(){ return null.q }" ++
            " var r=false; try { bad() } catch(e){ r = e instanceof TypeError } r",
        t,
    );
    // String completions: the standard name, the engine-rendered message, the native message,
    // and a user throw of a constructed Error (which still works).
    try expect_dual_throws(
        ta,
        "var r=''; try { null.x } catch(e){ r = e.name } r",
        .{ .string = "TypeError" },
    );
    try expect_dual_throws(
        ta,
        "var r=''; try { nopeNope() } catch(e){ r = e.message } r",
        .{ .string = "nopeNope is not defined" },
    );
    try expect_dual_throws(
        ta,
        "var r=''; try { throwTypeError() } catch(e){ r = e.message } r",
        .{ .string = "native boom" },
    );
    try expect_dual_throws(
        ta,
        "var r=''; try { throw new TypeError(\"m\") } catch(e){ r = e.message } r",
        .{ .string = "m" },
    );
}

test "exceptions: determinism faults stay fatal past a catch even with the Error built-ins" {
    const ta = std.testing.allocator;
    // A determinism fault must not be catchable, even with the Error constructors registered.
    // Fuel exhaustion inside a try propagates fatally past the catch; a swallow would defeat the
    // budget. (A call-stack overflow is the catchable RangeError, as in V8: the unwind
    // pops the frames, so the depth bound holds; a script that catches and recurses again still
    // meets the fuel budget, below.) Identical on both backends.
    const retry_forever = "function f(){ try { f() } catch (e) { f() } } f()";
    inline for (.{
        .{ "try { while (1) {} } catch (e) { 0 }", error.FuelExhausted },
        .{ retry_forever, error.FuelExhausted },
    }) |pair| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        oracle.budget = 200_000;
        try register_std(&oracle);
        try std.testing.expectError(pair[1], oracle.run_script(pair[0]));
        var reg = try Engine.init(ta);
        defer reg.deinit();
        reg.budget = 200_000;
        try register_std(&reg);
        try std.testing.expectError(pair[1], reg.run_register(pair[0]));
    }
}

test "exceptions: yield or await inside a try region runs on the register backend, the stack oracle rejects it" {
    const ta = std.testing.allocator;
    // The register VM carries a suspended frame's open try regions with its coroutine. The stack
    // oracle's save/restore does not, so it still rejects the shape at compile time.
    const sources = [_][]const u8{
        "function* g(){ try { yield 1 } catch (e) {} } g()",
        "async function f(){ try { await 1 } catch (e) {} } f()",
    };
    for (sources) |src| {
        // run_script goes through the build's backend: the register VM by default.
        var eng = try Engine.init(ta);
        defer eng.deinit();
        if (build_options.register_vm) {
            try eng.run_script(src);
            try eng.run_pending_jobs();
        } else {
            try std.testing.expectError(error.TryAcrossYield, eng.run_script(src));
        }
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try reg.run_register(src); // compiles and starts on the register backend either way
    }
}

test "exceptions: yield* inside a try region is rejected on the register backend" {
    const ta = std.testing.allocator;
    // A yield* step forwards no throw() or return() into its delegate yet, so inside a try a
    // throw would reach this frame's catch instead of the delegate's, and a return would skip
    // the delegate's finally. Until it does, the shape is a compile error, as before.
    const rejected = [_][]const u8{
        "function* g(){ try { yield 1 } catch (e) { yield 'gc' } } function* n(){ try { yield* g() } catch (e) {} } const it = n(); it.next(); it.throw('NT');",
        "function* r(d){ try { if (d > 0) yield* r(d - 1); else yield d } finally { console.log('fin', d) } } const it = r(2); it.next(); it.return(0);",
    };
    for (rejected) |src| {
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try std.testing.expectError(error.TryAcrossYield, reg.run_register(src));
    }
    // Outside a try, and in a catch or finally body, a yield* still compiles.
    const allowed = [_][]const u8{
        "function* g(){ yield 1 } function* n(){ yield* g() } const it = n(); it.next();",
        "function* g(){ yield 1 } function* n(){ try { throw 1 } catch (e) { yield* g() } } n().next();",
    };
    for (allowed) |src| {
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
    }
}

// Runs `src` on the register backend, drains its jobs, and checks the console lines it logged.
fn expect_register_console(ta: std.mem.Allocator, src: []const u8, want: []const []const u8) !void {
    if (!build_options.register_vm) return; // a coroutine resume runs on the build's backend
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    try reg.run_register(src);
    try reg.run_pending_jobs();
    std.testing.expectEqual(want.len, reg.console.items.len) catch |err| {
        std.debug.print("console on: {s}\n", .{src});
        for (reg.console.items) |line| std.debug.print("  {s}\n", .{line});
        return err;
    };
    for (want, reg.console.items) |w, got| {
        std.testing.expectEqualStrings(w, got) catch |err| {
            std.debug.print("console mismatch on: {s}\n", .{src});
            return err;
        };
    }
}

test "await and yield inside try, catch and finally suspend and resume with their handlers" {
    const ta = std.testing.allocator;
    const Case = struct { src: []const u8, want: []const []const u8 };
    const cases = [_]Case{
        // A resume after a yield inside try carries on in the try.
        .{ .src = "function* g(){ try { const x = yield 1; console.log('got', x) } catch (e) { console.log('caught', e) } } const it = g(); it.next(); it.next(5);", .want = &.{"got 5"} },
        // throw() at that yield reaches the try's catch; the generator then finishes.
        .{ .src = "function* g(){ try { yield 1 } catch (e) { console.log('caught', e) } } const it = g(); it.next(); console.log(it.throw('boom').done);", .want = &.{ "caught boom", "true" } },
        // A catch that yields again hands that value out, and the generator goes on after it.
        .{ .src = "function* g(){ try { yield 1 } catch (e) { yield 'c:' + e } yield 3 } const it = g(); it.next(); console.log(it.throw('x').value); console.log(it.next().value);", .want = &.{ "c:x", "3" } },
        // return() at a yield inside try runs the finally, and returns its value.
        .{ .src = "function* g(){ try { yield 1 } finally { console.log('fin') } } const it = g(); it.next(); console.log(it.return(7).value);", .want = &.{ "fin", "7" } },
        // Nested: the inner finally runs, then the outer catch gets the throw.
        .{ .src = "function* g(){ try { try { yield 1 } finally { console.log('inner') } } catch (e) { console.log('outer', e) } } const it = g(); it.next(); it.throw('t');", .want = &.{ "inner", "outer t" } },
        // A yield in a finally: the in-flight throw goes on after the resume.
        .{ .src = "function* g(){ try { throw 'e' } finally { yield 'f' } } const it = g(); console.log(it.next().value); try { it.next() } catch (e) { console.log('out', e) }", .want = &.{ "f", "out e" } },
        // No try at the yield: the throw goes to the caller's catch, whose handler was never
        // taken with the generator's suspend.
        .{ .src = "function* g(){ yield 1 } const it = g(); it.next(); try { it.throw('z') } catch (e) { console.log('outer', e) }", .want = &.{"outer z"} },
        // A yield inside try in a loop: each pass opens and closes its own region.
        .{ .src = "function* g(){ for (let i = 0; i < 3; i++) { try { yield i } catch (e) { console.log('c', e) } } } const it = g(); it.next(); it.throw(1); it.throw(2); console.log(it.next().done);", .want = &.{ "c 1", "c 2", "true" } },
        // A rejected await throws at the await: the catch gets the reason, the finally runs.
        .{ .src = "async function f(){ try { await Promise.reject('no') } catch (e) { console.log('caught', e) } finally { console.log('fin') } return 1 } f().then(v => console.log('v', v));", .want = &.{ "caught no", "fin", "v 1" } },
        // A return after an await inside try runs the finally before the promise resolves.
        .{ .src = "async function f(){ try { await 1; return 2 } finally { console.log('fin') } } f().then(v => console.log('v', v));", .want = &.{ "fin", "v 2" } },
        // A rejection no try catches still rejects the promise, after the finally.
        .{ .src = "async function f(){ try { await Promise.reject('r') } finally { console.log('fin') } } f().catch(e => console.log('rej', e));", .want = &.{ "fin", "rej r" } },
        // Several awaits in one try, and a throw after the second resume.
        .{ .src = "async function f(){ try { const a = await 1; const b = await 2; throw a + b } catch (e) { console.log('sum', e) } } f();", .want = &.{"sum 3"} },
        // return() while a finally that yields is on the way out: the finally suspends there,
        // and the next resume finishes it and returns the value return() asked for.
        .{ .src = "function* g(){ try { yield 1 } finally { yield 'f'; console.log('after f') } } const it = g(); it.next(); console.log(it.return(9).value); const r = it.next(); console.log(r.value, r.done);", .want = &.{ "f", "after f", "9 true" } },
        // throw() past a try whose finally yields: the finally runs to its yield, then the throw
        // goes on out of the generator.
        .{ .src = "function* g(){ yield 1; try { yield 2 } finally { yield 3 } yield 4 } const it = g(); it.next(); try { it.throw('x') } catch (e) { console.log('out', e) } console.log(it.next().done);", .want = &.{ "out x", "true" } },
        .{ .src = "function* g(){ try { yield 1 } finally { yield 2 } } const it = g(); it.next(); console.log(it.throw('x').value); try { it.next() } catch (e) { console.log('out', e) }", .want = &.{ "2", "out x" } },
        // The script shape: await inside try/catch.
        .{ .src = "async function something(){ throw new Error('down') } (async () => { try { const r = await something(); console.log('r', r) } catch (e) { console.log('caught', e.message) } })();", .want = &.{"caught down"} },
    };
    for (cases) |c| try expect_register_console(ta, c.src, c.want);
}

test "register backend: a string-valued property overwrite frees the old string once" {
    const ta = std.testing.allocator;
    // set_prop overwriting a string-valued slot must drop the prior occupant exactly once: the
    // old "hi" (a fresh concat, owned only by o.x) is freed when "bye" replaces it. A double
    // drop trips ReleaseSafe's ref_count assert; a leak trips the deinit check. The concat
    // forms keep both strings off the literal pool, so the free is a real heap free.
    const scripts = [_][]const u8{
        "var o = {x: \"h\" + \"i\"}; o.x = \"by\" + \"e\"; o.x", // overwrite -> "bye"
        "var o = {x: \"a\" + \"b\"}; o.x = 5; o.x", // string slot overwritten by a number -> 5
    };
    for (scripts) |src| try expect_register_matches(ta, src);
}

test "register backend: mixed string and number concatenation matches the oracle" {
    const ta = std.testing.allocator;
    // The `+` operator concatenates when either operand is a string, coercing the other through
    // ToString. The register r_add mirrors the stack exec_add's number-fast-path-else-concat.
    const scripts = [_][]const u8{
        "\"a\" + 1", // string + number -> "a1"
        "1 + \"a\"", // number + string -> "1a"
        "\"a\" + true", // string + boolean -> "atrue"
        "\"n=\" + 1 + 2", // left-assoc: ("n=" + 1) + 2 -> "n=12"
        "1 + 2 + \"=s\"", // left-assoc: (1 + 2) + "=s" -> "3=s"
        "\"\" + null", // string + null -> "null"
    };
    for (scripts) |src| try expect_register_matches(ta, src);
}

test "register backend: object coercion (ToPrimitive) matches the oracle" {
    const ta = std.testing.allocator;
    // The `+`, `==`, the relational and the arithmetic operators ToPrimitive an object operand by
    // invoking its user valueOf/toString (re-entering the active backend), so both backends must
    // agree and leave the heap clean, including a valueOf that throws (the thrown value
    // propagates to the catch on both). Addition picks string concat vs numeric add after
    // coercion, so a primitive pair like `1 + null` adds (-> 1), not concatenates.
    const scripts = [_][]const u8{
        "var o = {valueOf: function(){ return 42; }}; o + 1", // valueOf -> 42, then 42 + 1 = 43
        "var o = {valueOf: function(){ return 42; }}; o * 2", // numeric op coerces -> 84
        "var o = {valueOf: function(){ return 42; }}; o - 2", // -> 40
        "var o = {valueOf: function(){ return 42; }}; o == 42", // object vs number -> true
        "var o = {valueOf: function(){ return 42; }}; o < 50", // relational coerces -> true
        "var o = {valueOf: function(){ return 42; }}; o > 50", // -> false
        "var s = {toString: function(){ return \"hi\"; }}; s + \"!\"", // toString -> "hi!"
        "\"x\" + {}", // default toString -> "x[object Object]"
        "var a = {valueOf: function(){ return 1; }}; var b = {valueOf: function(){ return 2; }};" ++
            " a + b", // both coerce numerically -> 3
        "var a = {valueOf: function(){ return {}; }, toString: function(){ return 7; }}; a + 1",
        "({}) == ({})", // distinct refs, no coercion needed -> false
        "1 + null", // primitives unchanged: numeric add -> 1
        "1 + undefined", // -> NaN
        // A valueOf that throws propagates to the catch (the same thrown value on both backends).
        "var o = {valueOf: function(){ throw \"boom\"; }}; var r; try { r = o + 1; }" ++
            " catch (e) { r = e; } r",
        "var o = {valueOf: function(){ throw \"boom\"; }}; var r; try { r = o < 5; }" ++
            " catch (e) { r = e; } r",
    };
    // The default toString/valueOf cases need Object.prototype, so each engine gets the std
    // bundle; the deinit leak assert (it drops the surviving globals, releases their programs, and
    // reclaims any clo<->prototype cycle) is the no-leak guard, including for the throwing-valueOf
    // re-entry, which must drop its args and the owned method result on the throwing path too.
    for (scripts) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try register_std(&oracle);
        try oracle.run_script(src);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try register_std(&reg);
        try reg.run_register(src);
        expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
            std.debug.print("coercion mismatch on: {s}\n", .{src});
            return err;
        };
    }
}

test "register backend: a polymorphic get site over three-plus shapes matches the oracle" {
    const ta = std.testing.allocator;
    // One get_prop site (o.v in the arrow body) hit with three distinct shapes rotates the
    // N-way own-property cache through ways 0,1,2; a fourth and fifth shape exercise the
    // (N+1)th fallback and the megamorphic find_slot. The same site, same PropCache, on both
    // backends; the completions must be identical.
    const scripts = [_][]const u8{
        // 3 shapes: 5 * (1 + 2 + 3) = 30.
        "var f = (o) => o.v; var a = {v: 1}; var b = {w: 0, v: 2}; var c = {x: 0, y: 0, v: 3};" ++
            " var s = 0; for (var i = 0; i < 5; i = i + 1) { s = s + f(a) + f(b) + f(c); } s",
        // 5 shapes past the 4-way cap: 2 * (1 + 2 + 3 + 4 + 5) = 30.
        "var g = (o) => o.v; var o1 = {v: 1}; var o2 = {a: 0, v: 2}; var o3 = {a:0, b:0, v: 3};" ++
            " var o4 = {a: 0, b: 0, c: 0, v: 4}; var o5 = {a: 0, b: 0, c: 0, d: 0, v: 5};" ++
            " var s = 0; for (var i = 0; i < 2; i = i + 1) { s = s + g(o1) + g(o2) + g(o3) +" ++
            " g(o4) + g(o5); } s",
    };
    for (scripts) |src| try expect_register_fn(ta, src);
}

test "native functions are first-class: call/apply/bind resolve through Function.prototype" {
    const ta = std.testing.allocator;
    // A native method (Array.prototype.indexOf/push/reduce) resolves .call/.apply/.bind off
    // Function.prototype (the native->Function.prototype get_prop fall-through), so a host native
    // is callable with an explicit receiver exactly like a script function. Each case reduces to a
    // number both backends must agree on; expect_fn_num's deinit assert (live_count == 0) is the
    // no-leak guard, and a boolean predicate is folded to 1/0 so it compares format-independently.
    const cases = [_]struct { src: []const u8, want: f64 }{
        .{ .src = "Array.prototype.indexOf.call([3, 4, 5], 4)", .want = 1 }, // receiver + arg
        .{ .src = "[].push.call([1], 2)", .want = 2 }, // push returns the new length
        .{ .src = "Array.prototype.indexOf.apply([3, 4, 5], [5])", .want = 2 }, // apply args array
        .{ .src = "var f = [].indexOf.bind([7, 8, 9]); f(8)", .want = 1 }, // bind the receiver
        .{ .src = "[1,2,3].reduce.call([10,20,30],function(a,b){return a+b;},0)", .want = 60 },
        .{ .src = "typeof Array.prototype.map == \"function\" ? 1 : 0", .want = 1 }, // a native
        .{ .src = "typeof [].push.call == \"function\" ? 1 : 0", .want = 1 }, // .call is a native
        .{ .src = "Array.prototype.map.length", .want = 1 }, // registered native metadata
        .{ .src = "Array.prototype.map.name == \"map\" ? 1 : 0", .want = 1 },
        .{ .src = "typeof Array.prototype.map.prototype == \"undefined\" ? 1 : 0", .want = 1 },
    };
    for (cases) |c| try expect_fn_num(ta, c.src, c.want);
}

test "instanceof works for native and callable-object constructors on both backends" {
    const ta = std.testing.allocator;
    // op_instanceof accepts a callable host object (Array/Object, carrying a call or
    // construct handler) as the right side, reading its own `prototype` and walking x's kind-aware
    // prototype chain (an array starts at Array.prototype, falling through to Object.prototype). A
    // bare native is callable but prototype-less, so nothing is its instance. Each relation is
    // folded to 1/0 so both backends compare format-independently; the deinit assert is the leak
    // guard.
    const cases = [_]struct { src: []const u8, want: f64 }{
        .{ .src = "[] instanceof Array ? 1 : 0", .want = 1 }, // reaches Array.prototype
        .{ .src = "({}) instanceof Object ? 1 : 0", .want = 1 }, // reaches Object.prototype
        .{ .src = "[] instanceof Object ? 1 : 0", .want = 1 }, // falls through to Object.prototype
        .{ .src = "(1) instanceof Array ? 1 : 0", .want = 0 }, // a primitive is never an instance
        .{ .src = "\"s\" instanceof Object ? 1 : 0", .want = 0 }, // a primitive string is not one
        .{ .src = "({}) instanceof Array ? 1 : 0", .want = 0 }, // does not reach Array.prototype
        .{ .src = "Array instanceof Object ? 1 : 0", .want = 1 }, // the Array global is an object
    };
    for (cases) |c| try expect_fn_num(ta, c.src, c.want);
}

test "re-entrant capture through a native method's call is leak-clean on both backends" {
    const ta = std.testing.allocator;
    // The re-entrant-capture battery: a script closure that reads a captured outer object and
    // reassigns an outer (global) binding to a freshly built object is invoked through a native
    // method's re-entry (Array.prototype.forEach/reduce reached via .call, plus f.call/apply/bind),
    // so the captured ref crosses the call_value / call_with_this boundary every iteration. Each
    // reduces to a number both backends must agree on; expect_fn_num's deinit assert (live_count
    // == 0) is the no-leak guard, proving the captured/global refs balance across the re-entry.
    const cases = [_]struct { src: []const u8, want: f64 }{
        // forEach reached via .call; the callback reassigns the global `sum` each iteration.
        .{ .src = "var sum = 0; function add(x) { sum = sum + x; }" ++
            " [1, 2, 3, 4].forEach.call([1, 2, 3, 4], add); sum", .want = 10 },
        // A captured object read across the re-entry, while the outer global is rebuilt each step.
        .{ .src = "var base = { n: 100 }; var acc = { t: 0 };" ++
            " function step(x) { acc = { t: acc.t + base.n + x }; }" ++
            " [1, 2, 3].forEach(step); acc.t", .want = 306 },
        // f.call with an explicit receiver, repeated, reassigning a global to a new object.
        .{ .src = "var last={v:0};function set(x){last={v:this.k+x};return last.v;}" ++
            " var o={k:10};set.call(o,1);set.call(o,2);last.v", .want = 12 },
        // reduce reached via .call: a captured accumulator object threaded through the re-entry.
        .{ .src = "var seed={base:1};" ++
            " [1,2,3].reduce.call([1,2,3],function(a,b){return a+b+seed.base;},0)", .want = 9 },
        // A bound native re-entered repeatedly; the bound receiver array is captured in the slot.
        .{ .src = "var f=[10,20,30].indexOf.bind([10,20,30]);f(10)+f(20)+f(30)", .want = 3 },
    };
    for (cases) |c| try expect_fn_num(ta, c.src, c.want);
}

test "destructuring: an iterable source drains through the iterator protocol" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var [a,b] = new Set([7,8]); String(a)+','+String(b)", "7,8" },
        .{ "var [k] = new Map([[1,2]]).keys(); String(k)", "1" },
        .{ "var [a,b] = 'xy'; a+b", "xy" },
        .{ "var [x, ...r] = [1,2,3]; String(x)+':'+String(r.length)", "1:2" },
        .{ "var [a=9] = new Set([]); String(a)", "9" },
        .{ "var s='no'; try { var [a] = 5; } catch(e) { s=e.name } s", "TypeError" },
        .{ "var s='no'; try { var [a] = {}; } catch(e) { s=e.name } s", "TypeError" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "for-of: iterates arrays, strings, generators, and map entries" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var s=''; for (var x of [1,2,3]) s+=x; s", "123" },
        .{ "var s=''; for (var c of 'ab') s+=c; s", "ab" },
        .{ "function* g(){ yield 5; yield 6; } var s=''; for (var v of g()) s+=v; s", "56" },
        .{ "var s=''; for (var [k,v] of new Map([[1,2],[3,4]])) s+=k+':'+v+';'; s", "1:2;3:4;" },
        .{ "var s=''; for (var x of new Set([7,8])) s+=x; s", "78" },
        .{ "var s=0; for (var x of [1,2,3]) { if (x===2) continue; s+=x; } String(s)", "4" },
        .{ "var s=''; for (var x of [1,2,3]) { if (x===2) break; s+=x; } s", "1" },
        .{ "var y; var s=''; for (y of [7,9]) s+=y; s", "79" },
        .{ "var s='no'; try { for (var q of 5) {} } catch(e){ s=e.name } s", "TypeError" },
        .{ "var s='no'; try { for (var q of null) {} } catch(e){ s=e.name } s", "TypeError" },
        .{ "var s=''; for (var x of []) s+='x'; s+'end'", "end" },
        .{ "var s=''; for (var i=0; i<2; i=i+1) s+=i; s", "01" },
        .{ "var s=''; for (var i=0,j=2; i<2; i=i+1) s+=i+':'+j+';'; s", "0:2;1:2;" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "for-in: iterates enumerable string keys" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var s=''; for (var k in {a:1,b:2}) s+=k; s", "ab" },
        .{ "var k; var s=''; for (k in {x:1,y:2}) s+=k; s", "xy" },
        .{ "var s=''; for (var k in [10,20]) s+=k; s", "01" },
        .{ "var s=''; for (var k in 'ab') s+=k; s", "01" },
        .{ "var p={a:1}; var o=Object.create(p); o.b=2; var s=''; for(var k in o)s+=k; s", "ba" },
        .{ "var t={}; var s=''; for (t.k in {a:1,b:2}) s+=t.k; s", "ab" },
        .{ "var a=[]; var i=0; for (a[i++] in {x:1,y:2}) {} a.join(',')", "x,y" },
        .{ "var s=''; for (var [k] in {ab:1,cd:2}) s+=k; s", "ac" },
        .{ "var k=''; for ([k] in {xy:1}) {} k", "x" },
        .{ "var a=[]; var i=0; for ([a[i++]] in {xy:1}) {} a.join(',')", "x" },
        .{
            "Number.prototype.fx=1; var s=''; for (var k in 3) s+=k;" ++
                " delete Number.prototype.fx; s",
            "fx",
        },
        .{
            "var o={a:1}; Object.defineProperty(o,'z',{value:2,enumerable:false});" ++
                " var s=''; for (var k in o) s+=k; s",
            "a",
        },
        .{
            "var p={a:1,b:2}; var o=Object.create(p);" ++
                " Object.defineProperty(o,'a',{value:3,enumerable:false});" ++
                " var s=''; for (var k in o) s+=k; s",
            "b",
        },
        .{ "var s=''; for (var k in {a:1,b:2,c:3}) { if(k==='b') continue; s+=k; } s", "ac" },
        .{ "var s=''; for (var k in {a:1,b:2,c:3}) { if(k==='b') break; s+=k; } s", "a" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "spread: array literals splice iterables through the protocol" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String([1, ...[2,3], 4])", "1,2,3,4" },
        .{ "String([...new Set([7,8])])", "7,8" },
        .{ "function* g(){ yield 1; yield 2; } String([...g()])", "1,2" },
        .{ "String([...'ab'])", "a,b" },
        .{ "String([...[]])", "" },
        .{ "String([...[1], ...[2]])", "1,2" },
        .{ "var x, r; [x, ...r] = [1,2,3]; String(x)+':'+String(r)", "1:2,3" },
        .{ "var s='no'; try { [...5] } catch(e){ s=e.name } s", "TypeError" },
        .{ "var s='no'; try { [...null] } catch(e){ s=e.name } s", "TypeError" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "computed member assignment stores through the shared abstract op" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var o={}; o['x']=1; String(o.x)", "1" },
        .{ "var a=[1]; a[0]=2; a[3]=9; String(a)+':'+String(a.length)", "2,,,9:4" },
        .{ "var a=[]; for (var i=0;i<4;i=i+1) a[i]=i; String(a)", "0,1,2,3" },
        .{ "var s=Symbol('k'); var o={}; o[s]=7; String(o[s])+':'+Object.keys(o).length", "7:0" },
        .{ "var a=[1]; a[0]+=5; String(a[0])", "6" },
        .{ "var o={x:1}; o.x+=2; String(o.x)", "3" },
        .{
            "var o={}; Object.defineProperty(o,'p',{set:function(v){ this.got=v; }});" ++
                " o['p']=42; String(o.got)",
            "42",
        },
        .{ "var o=Object.freeze({x:1}); o['x']=9; String(o.x)", "1" },
        .{ "var k={toString:function(){ return 'q'; }}; var o={}; o[k]=3; String(o.q)", "3" },
        .{ "var o={}; String(o['y']=5)", "5" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "object literals: shorthand properties and shorthand methods" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var x=1, y=2; var o={x, y}; String(o.x)+String(o.y)", "12" },
        .{ "var o={m(){ return 3; }, n: 4}; String(o.m())+String(o.n)", "34" },
        .{ "var o={*g(){ yield 7; }}; String(o.g().next().value)", "7" },
        .{ "var o={greet(n){ return 'hi ' + n; }}; o.greet('z')", "hi z" },
        .{ "var o={m(){ return this.v; }, v: 9}; String(o.m())", "9" },
        .{ "var o={1: 'one'}; o[1]", "one" },
        .{ "var o={async: 5}; String(o.async)", "5" },
        .{ "var o={return:function(){ return 1; }, if:2}; String(o.return()+o.if)", "3" },
        .{ "var o={get:1, set:2, static:3, async:4}; String(o.get+o.set+o.static+o.async)", "10" },
        .{ "var o={if(){ return 5; }}; String(o.if())", "5" },
        .{ "var {x = 9} = {}; String(x)", "9" },
        .{ "String(Object.keys({m(){}}).length)", "1" },
        .{ "var x; var o={x}; String(o.x)", "undefined" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "object literals: computed keys and accessors define correctly" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var k='a'+'b'; var o={[k]:5, x:1}; String(o.ab)+String(o.x)", "51" },
        .{ "var o={get x(){ return 9; }}; String(o.x)", "9" },
        .{
            "var o={get x(){ return this._v; }, set x(v){ this._v = v*2; }};" ++
                " o.x=21; String(o.x)",
            "42",
        },
        .{ "var s=Symbol('q'); var o={[s]: 3}; String(o[s])", "3" },
        .{ "var o={[1+1]: 'two'}; o[2]", "two" },
        .{ "var o={get ['c'+'k'](){ return 8; }}; String(o.ck)", "8" },
        .{ "var o={get if(){ return 5; }}; String(o.if)", "5" },
        .{ "var o={[('m')](){ return 6; }}; String(o.m())", "6" },
        .{ "String(Object.keys({get g(){}, a:1}).length)", "2" },
        .{
            "var d=Object.getOwnPropertyDescriptor({get x(){ return 1; }},'x');" ++
                " String(typeof d.get)+':'+String(d.set)",
            "function:undefined",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "object literals: spread copies own enumerables through get semantics" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var a={x:1,y:2}; var b={...a, z:3}; String(b.x)+String(b.y)+String(b.z)", "123" },
        .{ "var b={...null, ...undefined, a:1}; String(b.a)", "1" },
        .{ "var b={...{get g(){ return 4; }}}; String(b.g)", "4" },
        .{ "var b={...[7,8]}; String(b[0])+String(b[1])", "78" },
        .{ "var b={...'hi'}; b[0]+b[1]", "hi" },
        .{ "var s=Symbol('k'); var src={}; src[s]=5; var b={...src}; String(b[s])", "5" },
        .{ "var b={x:0, ...{x:9}}; String(b.x)", "9" },
        .{ "var b={...{x:1}, x:0}; String(b.x)", "0" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "classes: declarations, expressions, methods, accessors, statics, fields" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "class C { constructor(a){ this.a = a; } m(){ return this.a * 2; } }" ++
                " String(new C(21).m())",
            "42",
        },
        .{ "class C {} typeof C", "function" },
        .{ "class C {} typeof new C()", "object" },
        .{ "class C { m(){ return 1; } } String(C.prototype.constructor === C)", "true" },
        .{ "class C { m(){ return 1; } } String(Object.keys(C.prototype).length)", "0" },
        .{ "class C { get x(){ return 7; } } String(new C().x)", "7" },
        .{
            "class C { get x(){ return this._x; } set x(v){ this._x = v + 1; } }" ++
                " var c=new C(); c.x=4; String(c.x)",
            "5",
        },
        .{ "class C { static s(){ return 8; } } String(C.s())", "8" },
        .{ "class C { static version = 3; } String(C.version)", "3" },
        .{ "class C { v = 5; m(){ return this.v; } } String(new C().m())", "5" },
        .{ "class C { v = 5; constructor(){ this.w = this.v + 1; } } String(new C().w)", "6" },
        .{ "var D = class { m(){ return 9; } }; String(new D().m())", "9" },
        .{ "var E = class Named { m(){ return 2; } }; String(new E().m())", "2" },
        .{ "class C { ['c'+'k'](){ return 4; } } String(new C().ck())", "4" },
        .{ "class C { *g(){ yield 6; } } String(new C().g().next().value)", "6" },
        .{ "class A {} String(new A() instanceof A)", "true" },
        .{ "class A {} class B {} String(new A() instanceof B)", "false" },
        .{ "class C { toString(){ return 'custom'; } } String(new C())", "custom" },
        .{ "class C { delete(){ return 1; } } String(new C().delete())", "1" },
        .{ "class C { constructor(){ this.ok = new.target === C; } } String(new C().ok)", "true" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "classes: extends wires the prototype chain and super() runs the parent" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "class A { constructor(x){ this.x = x; } m(){ return this.x; } }" ++
                " class B extends A { constructor(){ super(5); this.y = 1; } }" ++
                " var b = new B(); String(b.x) + String(b.y) + String(b.m())",
            "515",
        },
        .{
            "class A {} class B extends A {}" ++
                " String(new B() instanceof A) + String(new B() instanceof B)",
            "truetrue",
        },
        .{
            "class A { constructor(a, b){ this.s = a + b; } }" ++
                " class B extends A {} String(new B(3, 4).s)",
            "7",
        },
        .{
            "class A { m(){ return 'base'; } } class B extends A {}" ++
                " new B().m()",
            "base",
        },
        .{
            "class A { constructor(){ this.a = 1; } } class B extends A { b = 2; }" ++
                " var o = new B(); String(o.a) + String(o.b)",
            "12",
        },
        .{
            "class A { constructor(x){ this.x = x; } } class B extends A {}" ++
                " class C extends B { constructor(){ super(7); this.c = 1; } }" ++
                " var o = new C(); String(o.x) + String(o.c)",
            "71",
        },
        .{
            "class A { constructor(){ return { z: 9 }; } }" ++
                " class B extends A { constructor(){ super(); } } String(new B().z)",
            "9",
        },
        .{
            "class A { constructor(){ this.a = 1; } }" ++
                " class B extends A { b = 2; constructor(){ super(); this.c = this.b + 1; } }" ++
                " var o = new B(); String(o.a) + String(o.b) + String(o.c)",
            "123",
        },
        .{
            "class A { static s(){ return 3; } } class B extends A {}" ++
                " var r = 'no'; try { B.s(); } catch (e) { r = e.name; } r",
            "TypeError",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "classes: this-TDZ and the super() protocol are real runtime errors" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "class A {} class B extends A { constructor(){" ++
                " var r = 'no'; try { this.x; } catch (e) { r = e.name; }" ++
                " super(); this.r = r; } } new B().r",
            "ReferenceError",
        },
        .{
            "class A {} class B extends A { constructor(){ super();" ++
                " var r = 'no'; try { super(); } catch (e) { r = e.name; }" ++
                " this.r = r; } } new B().r",
            "ReferenceError",
        },
        .{
            "class A {} class B extends A { constructor(){} }" ++
                " var r = 'no'; try { new B(); } catch (e) { r = e.name; } r",
            "ReferenceError",
        },
        .{
            "var r = 'no'; try { class B extends 5 {} } catch (e) { r = e.name; } r",
            "TypeError",
        },
        .{
            "class B extends null { constructor(){} }" ++
                " var r = 'no'; try { new B(); } catch (e) { r = e.name; } r",
            "ReferenceError",
        },
        .{
            "class B extends null {}" ++
                " var r = 'no'; try { new B(); } catch (e) { r = e.name; } r",
            "TypeError",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "classes: private fields, methods, accessors, statics, and the brand" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "class C { #x = 5; get_x(){ return this.#x; } set_x(v){ this.#x = v; } }" ++
                " var c = new C(); c.set_x(9); String(c.get_x())",
            "9",
        },
        .{
            "class C { #x = 1; probe(o){ return #x in o; } } var c = new C();" ++
                " String(c.probe(c)) + String(c.probe({})) + String(c.probe(new C()))",
            "truefalsetrue",
        },
        .{
            "class C { #x = 1; read(o){ return o.#x; } }" ++
                " var r = 'no'; try { new C().read({}); } catch (e) { r = e.name; } r",
            "TypeError",
        },
        .{
            "class A { #x = 1; } class B { #x = 2; read(o){ return o.#x; } }" ++
                " var r = 'no'; try { new B().read(new A()); } catch (e) { r = e.name; } r",
            "TypeError",
        },
        .{
            "class C { #m(){ return 42; } call(){ return this.#m(); } } String(new C().call())",
            "42",
        },
        .{ "class C { static #s = 7; static get_s(){ return C.#s; } } String(C.get_s())", "7" },
        .{
            "class C { #v = 2; get #d(){ return this.#v * 2; } set #d(x){ this.#v = x / 2; }" ++
                " m(){ this.#d = 10; return this.#d; } } String(new C().m())",
            "10",
        },
        .{ "class C { #x = 3; } String(Object.keys(new C()).length)", "0" },
        .{
            "class C { #x = 1; inc(){ this.#x += 5; return this.#x; } } String(new C().inc())",
            "6",
        },
        .{
            "class A { #p(){ return 'parent'; } run(){ return this.#p(); } }" ++
                " class B extends A {} new B().run()",
            "parent",
        },
        .{
            "class C { write(o){ o.#w = 1; } }" ++
                " var r = 'no'; try { new C().write({}); } catch (e) { r = e.name; } r",
            "TypeError",
        },
        .{
            "class C { #m(){ return 1; } probe(o){ return #m in o; } }" ++
                " var c = new C(); var fake = Object.create(C.prototype);" ++
                " String(c.probe(c)) + String(c.probe(fake))",
            "truefalse",
        },
        .{
            "class C { #m(){ return 1; } read(o){ return o.#m(); } }" ++
                " var fake = Object.create(C.prototype);" ++
                " var r = 'no'; try { new C().read(fake); } catch (e) { r = e.name; } r",
            "TypeError",
        },
        .{
            "class C { #v = 10; #m(a){ return this.#v + a; } call(){ return this.#m(5); } }" ++
                " String(new C().call())",
            "15",
        },
        .{
            "class C { #x = 1; #m(){ return this.#x + 1; } y = this.#m(); }" ++
                " String(new C().y)",
            "2",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "classes: super member reads and calls through the home object" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "class A { m(){ return 'A:' + this.tag; } }" ++
                " class B extends A { constructor(){ super(); this.tag = 'b'; }" ++
                " m(){ return 'B+' + super.m(); } } new B().m()",
            "B+A:b",
        },
        .{
            "class A { get x(){ return 10; } }" ++
                " class B extends A { read(){ return super.x; } } String(new B().read())",
            "10",
        },
        .{
            "class A { m(a, b){ return a + b; } }" ++
                " class B extends A { m(){ return super.m(3, 4); } } String(new B().m())",
            "7",
        },
        .{
            "class C { m(){ return super.toString ? 'has' : 'none'; } } new C().m()",
            "has",
        },
        .{
            "class A { m(){ return 1; } } class B extends A { probe(){ return super.nope; } }" ++
                " String(new B().probe())",
            "undefined",
        },
        .{
            "class A { static s(){ return 1; } } class B extends A { static t(){" ++
                " return super.s(); } } var r = 'no'; try { B.t(); } catch (e) { r = e.name; } r",
            "TypeError",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "jumps exiting a try region discard its armed handler on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var r = 'none'; a: { try { break a; } catch (e) { r = 'dead'; } }" ++
                " try { throw 'X'; } catch (e) { r = e; } r",
            "X",
        },
        .{
            "var n = 0; for (var i = 0; i < 2000; i = i + 1) { try { continue; }" ++
                " catch (e) { n = -1; } } String(n === 0)",
            "true",
        },
        .{
            "var r = 'none'; a: { try { try { break a; } catch (e) { r = 'w1'; } }" ++
                " catch (e) { r = 'w2'; } } try { throw 'Y'; } catch (e) { r = e; } r",
            "Y",
        },
        .{
            "var hit = ''; x: for (var i = 0; i < 2; i = i + 1) { switch (i) {" ++
                " case 0: try { continue x; } catch (e) { hit = 'w'; } } }" ++
                " hit + String(i)",
            "2",
        },
        .{
            "var r = ''; out: for (var i = 0; i < 3; i = i + 1) {" ++
                " try { if (i === 1) break out; } catch (e) { r = 'w'; } }" ++
                " try { throw 'Z'; } catch (e) { r = e; } r + String(i)",
            "Z1",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "judge sweep: literals, bindings, labels, and native reflection hold" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(0.3) + ' ' + String(0.1 + 0.2 === 0.3)", "0.3 false" },
        .{ "var v = true ? {} / 1 : 2; String(v !== v)", "true" },
        .{ "switch (1) { case 1: {} /1/.test('1'); } 'lex ok'", "lex ok" },
        .{ "var {0: first} = ['x']; var {0: c, 1: d} = 'ab'; first + c + d", "xab" },
        .{
            "var s = ''; a: b: for (var i = 0; i < 3; i = i + 1) {" ++
                " for (var j = 0; j < 3; j = j + 1) { if (j === 1) continue a;" ++
                " s += '' + i + j; } } s",
            "001020",
        },
        .{
            "var f = Math.min; delete f.name; f.name = 'mine';" ++
                " var s = ''; for (var k in f) s += k; f.name + ':' + s",
            "mine:name",
        },
        .{
            "var q = Math.sign; delete q.name; q.name = 'sp';" ++
                " var o = Object.assign({}, q); var p = { ...q }; o.name + p.name",
            "spsp",
        },
        .{
            "Function.prototype.name = 'z'; var f = Math.abs; delete f.name;" ++
                " f.name + String('name' in f)",
            "ztrue",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "judge sweep: redeclaring a const binding with var is an early SyntaxError on both backends" {
    const ta = std.testing.allocator;
    const src = "const c = 1; var c; c = 2;";
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(error.UnexpectedToken, oracle.run_script(src));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std.testing.expectError(error.UnexpectedToken, reg.run_register(src));
}

test "finally runs on every exit path on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var s = ''; try { s += 't'; } finally { s += 'f'; } s", "tf" },
        .{
            "var s = ''; try { s += 't'; throw 'X'; } catch (e) { s += 'c'; }" ++
                " finally { s += 'f'; } s",
            "tcf",
        },
        .{
            "var s = ''; try { try { throw 'X'; } finally { s += 'f'; } }" ++
                " catch (e) { s += 'c:' + e; } s",
            "fc:X",
        },
        .{
            "var s = ''; try { try { throw 'A'; } catch (e) { throw 'B'; }" ++
                " finally { s += 'f'; } } catch (e) { s += e; } s",
            "fB",
        },
        .{
            "var s = ''; for (var i = 0; i < 3; i = i + 1) {" ++
                " try { if (i === 1) break; s += i; } finally { s += 'f'; } } s",
            "0ff",
        },
        .{
            "var s = ''; for (var i = 0; i < 3; i = i + 1) {" ++
                " try { if (i === 1) continue; s += i; } finally { s += 'f'; } } s",
            "0ff2f",
        },
        .{
            "var log = ''; function g() { try { return 'ret'; }" ++
                " finally { log += 'F'; } } g() + log",
            "retF",
        },
        .{
            "var log = ''; function g() { try { try { return 7; }" ++
                " finally { log += '1'; } } finally { log += '2'; } }" ++
                " String(g()) + log",
            "712",
        },
        .{
            "var s = ''; try { try { throw 'in'; } finally { throw 'override'; } }" ++
                " catch (e) { s = e; } s",
            "override",
        },
        .{
            "var s = ''; a: { try { break a; } finally { s += 'f'; } } s",
            "f",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "finally rejects the jumps that would exit it, on both backends" {
    const ta = std.testing.allocator;
    const src = "function g(){ try { return 1; } finally { return 2; } } g();";
    // The public API folds Unimplemented into NotCallable (a total error
    // set); the message says "unsupported construct". run() exercises the
    // public fold; run_register keeps the raw backend error visible.
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(error.NotCallable, oracle.run(src));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std.testing.expectError(error.Unimplemented, reg.run_register(src));
}

test "let and const scope to their blocks on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var x = 5; { let x = 6; } String(x)", "5" },
        .{
            "let a = 1; var s = ''; { let a = 2; { let a = 3; s += a; } s += a; }" ++
                " s += a; s",
            "321",
        },
        .{ "for (let i = 0; i < 2; i = i + 1) {} typeof i", "undefined" },
        .{ "var r = ''; { const c = 1; } { const c = 2; r = String(c); } r", "2" },
        .{ "var r = ''; { let x = 1; function g() { return x; } r = String(g()); } r", "1" },
        .{
            "var r = ''; { let x = 1; function g() { x = x + 1; return x; }" ++
                " r = String(g()) + String(g()); } r",
            "23",
        },
        .{ "var s = ''; for (let v of [1, 2, 3]) s += v; s", "123" },
        .{ "var s = ''; for (const [a, b] of [[1, 2], [3, 4]]) s += a + b; s", "37" },
        .{ "var s = ''; for (let k in { x: 1, y: 2 }) s += k; s", "xy" },
        .{ "for (let v of [1]) {} typeof v", "undefined" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "a let or const read before its line is a runtime ReferenceError, never a compile error" {
    const ta = std.testing.allocator;
    const srcs = [_][]const u8{
        "{ q; let q = 1; }",
        "{ let z = z; }",
        "(function () { x; let x = 1; })()",
        "(function () { x = 2; let x; })()",
        "(function () { typeof x; const x = 1; })()",
        "(function () { x++; let x = 1; })()",
        "(function () { var g = () => x; g(); let x = 1; })()",
        "(function () { const g = () => { x = 3; }; g(); let x = 1; })()",
        "(function () { g(); let x = 1; function g() { return x; } })()",
        "{ let h = () => w; h(); let w = 1; }",
    };
    for (srcs) |src| {
        var oracle = try Engine.init(ta);
        defer oracle.deinit();
        try std.testing.expectError(error.ReferenceError, oracle.run(src));
        try std.testing.expect(std.mem.indexOf(u8, oracle.err_message.?, "before initialization") != null);
        var reg = try Engine.init(ta);
        defer reg.deinit();
        try std.testing.expectError(error.ReferenceError, reg.run_register(src));
        try std.testing.expect(std.mem.indexOf(u8, reg.err_message.?, "before initialization") != null);
    }
    // An unreached use costs nothing, and once the line runs every closure sees the binding:
    // a block's let captured before its line (not a global of the same name), a
    // function's let or const, a hoisted declaration, a write through the capture, and the
    // outer binding a TDZ name shadows is never what the early use reads.
    try expect_logged(ta,
        \\if (false) { q; } { if (false) w; let w = 1; }
        \\function a() { var g = () => z; var r = ''; try { g(); } catch (e) { r = e.name; } let z = 1; return r + ' ' + g(); }
        \\function b() { const g = () => c; let r = g; const c = 5; return r(); }
        \\function d() { var s = () => { v = 9; }; let v = 1; s(); return v; }
        \\function h() { let r = f(); let x = 2; return r + ' ' + f(); function f() { try { return x; } catch (e) { return e.name; } } }
        \\var w = 'outer'; function k() { { let p = () => w; var r; try { r = p(); } catch (e) { r = e.name; } let w = 'inner'; return r + ' ' + p(); } }
        \\function m() { var fs = []; for (var i = 0; i < 2; i++) { fs.push(() => n); let n = i; } return fs.map(function (f) { return f(); }).join(); }
        \\console.log(a(), b(), d(), h(), k(), m());
    , &.{"ReferenceError 1 5 9 ReferenceError 2 ReferenceError inner 0,1"});
}

test "Symbol.toPrimitive decides an object's conversions with the hint's name, and Date's keeps date + '' a string" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var log = [];
        \\var o = { [Symbol.toPrimitive](h) { log.push(h); return h === 'number' ? 42 : 'str'; } };
        \\console.log(+o, `${o}`, o + 1, o == 'str', o * 2, String(o), [o] + '', o < 50);
        \\console.log(log.join());
        \\var d = new Date(0);
        \\console.log(typeof (d + 1), typeof (d - 1), d - 1);
        \\var bad = { [Symbol.toPrimitive]: 5 };
        \\try { +bad; } catch (e) { console.log('bad', e.constructor.name, e.message.indexOf('toPrimitive') >= 0); }
        \\var obj = { [Symbol.toPrimitive]() { return {}; } };
        \\try { obj + ''; } catch (e) { console.log('obj', e.constructor.name); }
        \\var nul = { [Symbol.toPrimitive]: null, valueOf() { return 7; } };
        \\console.log(nul + 1);
        \\class P { [Symbol.toPrimitive](h) { return h; } }
        \\console.log(new P() + '', `${new P()}`, +new P());
        \\try { Date.prototype[Symbol.toPrimitive].call(d, 'bogus'); } catch (e) { console.log('hint', e.constructor.name); }
        \\var thrower = { [Symbol.toPrimitive]() { throw new RangeError('x'); } };
        \\try { thrower + 1; } catch (e) { console.log('throws', e.constructor.name); }
    , &.{
        "42 str str1 true 84 str str true",
        "number,string,default,default,number,string,string,number",
        "string number -1",
        "bad TypeError true",
        "obj TypeError",
        "8",
        "default string NaN",
        "hint TypeError",
        "throws RangeError",
    });
}

test "a string converts to a number by the StringNumericLiteral grammar, trimming every JS whitespace" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\console.log(+"-0x10", +"0x10", +"\u00a0 7\u3000", +"\u2028 8 \ufeff", +" 1e", +"1_0", +"0x", +"0b12", +"0o17", +"-Infinity", +"infinity", +".5", +"5.", +"+.5e1", +"0x1p3", +"\u200b1");
        \\console.log(parseFloat("\u00a0 2.5x"), parseInt("\u3000 42"), " \u00a0x\u2029 ".trim().length, Number("\t\n\v\f\r 12 "));
    , &.{
        "NaN 16 7 8 NaN NaN NaN NaN 15 -Infinity NaN 0.5 5 5 NaN NaN",
        "2.5 42 1 12",
    });
}

test "a Symbol in a numeric, relational or string conversion is a TypeError on both backends" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var s = Symbol('q');
        \\function t(f) { try { return String(f()); } catch (e) { return e.constructor.name; } }
        \\console.log(t(() => +s), t(() => s - 1), t(() => s * 2), t(() => -s), t(() => ~s), t(() => s | 0), t(() => s + 1), t(() => s + ''), t(() => `${s}`), t(() => { var x = s; x++; return x; }), t(() => s < 1), t(() => s == 1), t(() => ({ valueOf() { return s; } }) * 1), t(() => String(s)));
    , &.{"TypeError TypeError TypeError TypeError TypeError TypeError TypeError TypeError TypeError TypeError TypeError false TypeError Symbol(q)"});
}

test "a named function expression's own name ignores a sloppy write, and a parenthesized default is no pattern element" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var f = function g() { var r = (g = 1); g.valueOf = function () { return 5; }; var p = g++; var q = ++g; return typeof g + ' ' + r + ' ' + p + ' ' + q; };
        \\var h = function k(n) { k = null; return n ? k(n - 1) : 'deep'; };
        \\console.log(f(), h(3));
        \\var a, b; [a = 1] = []; [(b)] = [2]; ({ x: a = 3 } = {}); console.log(a, b);
    , &.{ "function 1 5 6 deep", "3 2" });
    for ([_][]const u8{ "[(a = 1)] = [];", "({ x: (a = 1) } = {});", "[{ x: (b = 2) }] = [{}];" }) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try std.testing.expectError(error.UnexpectedToken, e.run(src));
    }
}

test "a catch binding is its own binding in its block: a var of its name inside writes it, never the function's" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function f() { try { throw 1; } catch (e) { var e = 2; var r = e; } return [typeof e, r].join(); }
        \\function g() { var e = 'outer'; try { throw 'x'; } catch (e) { e = 'inner'; } return e; }
        \\function h() { try { throw 1; } catch (e) { try { throw 2; } catch (e) { var e = 3; } return e; } }
        \\function k() { var fs = []; for (var i = 0; i < 2; i++) { try { throw i; } catch (e) { fs.push(() => e); } } return fs.map((q) => q()).join(); }
        \\function m() { try { var e = 9; throw 1; } catch (e) { } return e; }
        \\var e = 5; try { throw 1; } catch (e) { var e = 3; }
        \\console.log(f(), g(), h(), k(), m(), e);
        \\function q(){ { let x = 1 } var x = 2; return x } function q2(){ var x = 2; { let x = 1 } return x } console.log(q(), q2())
    , &.{ "undefined,2 outer 1 0,1 9 5", "2 2" });
}

test "a user function has its length and its declared or inferred name, read-only to a sloppy write" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function f(a, b) {} var g = function (a, b = 1, c) {}; var h = (x, ...r) => 0; class C { m(p) {} static s() {} }
        \\console.log(f.length, f.name, g.length, g.name, h.length, h.name, C.name, new C().m.length, new C().m.name, C.s.name, (function () {}).name === '', Math.max.length, Math.max.name);
        \\var o = { a: function () {}, b: () => {}, c() {}, d: function named() {} }; var x; x = function () {};
        \\let l = async () => {}; const k = function* () {};
        \\console.log(o.a.name, o.b.name, o.c.name, o.d.name, x.name, l.name, k.name, (function (a, [b], {c}) {}).length, ((...a) => 0).length, (function (a, b = 2) {}).length);
        \\function deco(n = function () {}) { return n.name; } console.log(deco(), [function () {}][0].name === '');
        \\var [p = () => 0] = []; var { q = function () {} } = {}; console.log(p.name, q.name)
        \\function fw(a) {} fw.name = "x"; fw.length = 9; console.log(fw.name, fw.length); Object.defineProperty(fw, "name", { value: "z" }); console.log(fw.name, Object.keys(fw).length)
    , &.{
        "2 f 1 g 1 h C 1 m s true 2 max",
        "a b c named x l k 3 0 1",
        "n true",
        "p q",
        "fw 1",
        "z 0",
    });
}

test "a malformed URI escape or UTF-8 sequence, and a lone surrogate to encode, is a URIError" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.constructor.name; } }
        \\console.log(t(() => decodeURIComponent('%')), t(() => decodeURIComponent('%zz')), t(() => decodeURIComponent('%E0%A4%A')), t(() => decodeURIComponent('%C0%80')), t(() => decodeURI('%')), t(() => decodeURIComponent('%41%42')), t(() => encodeURIComponent('\uD800')), t(() => decodeURIComponent('%ED%A0%80')), typeof URIError);
        \\console.log(decodeURIComponent('%E2%82%AC%F0%9F%98%80'), decodeURI('%3B%2F%E2%82%AC'), encodeURIComponent('€'), t(() => decodeURIComponent('%F4%90%80%80')), t(() => decodeURIComponent('%E2%82')), t(() => decodeURIComponent('%E2%82%41')), t(() => decodeURIComponent('%E2x82%AC')));
    , &.{
        "URIError URIError URIError URIError URIError AB URIError URIError function",
        "\u{20ac}\u{1f600} %3B%2F\u{20ac} %E2%82%AC URIError URIError URIError URIError",
    });
}

test "Engine.set_catch_fuel prices a caught throw, and a budget it spends names caught errors" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            // Free catches: a loop past the default's reach finishes.
            {
                var e = try Engine.init(ta);
                defer e.deinit();
                try register_std(&e);
                e.set_catch_fuel(0, 0);
                const src = "var n = 0; for (var i = 0; i < 60000; i++) { try { throw 1; } catch (x) { n++; } } console.log(n);";
                if (reg) try e.run_register(src) else try e.run_script(src);
                try std.testing.expectEqualStrings("60000", e.console.items[0]);
            }
            // Dear catches: a short loop spends the budget, and the error says why.
            {
                var e = try Engine.init(ta);
                defer e.deinit();
                try register_std(&e);
                e.set_catch_fuel(limits.instruction_budget / 100, 0);
                const src = "for (var i = 0; i < 1000; i++) { try { null.x; } catch (x) {} }";
                const r = if (reg) e.run_register(src) else e.run_script(src);
                try std.testing.expectError(error.FuelExhausted, r);
                try std.testing.expect(std.mem.indexOf(u8, e.err_message.?, "too many caught errors") != null);
            }
            // A plain loop's exhaustion keeps the plain message.
            {
                var e = try Engine.init(ta);
                defer e.deinit();
                e.budget = 100_000;
                e.tick_fuel = 100_000;
                const r = if (reg) e.run_register("for (;;) {}") else e.run_script("for (;;) {}");
                try std.testing.expectError(error.FuelExhausted, r);
                try std.testing.expect(std.mem.indexOf(u8, e.err_message.?, "caught") == null);
            }
        }
    }
}

test "a rest parameter may be a pattern, and await or yield in an async or generator parameter list is a SyntaxError" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var f = (...[x, y]) => x + y; var g = (a, ...r) => r.length;
        \\function k(...{ length }) { return length; } function h(a, ...[b, ...c]) { return [a, b, c.length].join(); }
        \\function* gen(a = function* () { yield 1; }) { yield a().next().value; }
        \\async function m(a = async () => await 2) { return a(); }
        \\console.log(f(1, 2), g(1, 2, 3), k(1, 2, 3), h(1, 2, 3, 4), gen().next().value, f.length, k.length);
        \\m().then(function (v) { console.log('m', v); });
    , &.{ "3 2 3 1,2,2 1 0 0", "m 2" });
    for ([_][]const u8{
        "var f = async (a = await 1) => a;",
        "function* g(a = yield) {}",
        "function* g(a = yield* []) {}",
        "async function k(a = await 1) {}",
        "({ async m(a = await 1) {} });",
        "({ *m(a = yield) {} });",
    }) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try std.testing.expectError(error.UnexpectedToken, e.run(src));
    }
}

test "++ and -- respect a frozen or non-writable property, and a sloppy write to a primitive's property is dropped" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var fz = Object.freeze({ f: 1 }); var r1 = fz.f++; var r2 = ++fz.f; fz.f += 5; console.log(fz.f, r1, r2);
        \\var ro = {}; Object.defineProperty(ro, 'x', { value: 10, writable: false }); ro.x++; ro.x--; console.log(ro.x);
        \\var g = { get v() { return 5; } }; g.v++; console.log(g.v);
        \\var s = 'hey'; s.length++; console.log(s.length);
        \\var n = 5; n.foo = 1; console.log(n.foo); var b = true; b.x = 2; console.log(b.x);
        \\Object.defineProperty(String.prototype, 'tag', { set: function (v) { console.log('setter', typeof this, v); }, configurable: true }); 'abc'.tag = 7;
        \\try { null.x = 1; } catch (e) { console.log(e.name); } try { undefined.x = 1; } catch (e) { console.log(e.name); }
        \\var str = 'abc'; try { str[0] = 'z'; console.log(str); } catch (e) { console.log('idx', e.name); }
        \\var str = 'abc'; str[0] = 'z'; str[Symbol.iterator] = 1; var n = 4; n['x'] = 1; Object.defineProperty(Number.prototype, 'w', { set: function (v) { console.log('w', v); }, configurable: true }); n['w'] = 9; console.log(str, n.x);
    , &.{ "1 1 2", "10", "5", "3", "undefined", "undefined", "setter string 7", "TypeError", "TypeError", "abc", "w 9", "abc undefined" });
}

test "an object past shape_props_max keys moves to dictionary mode: many keys, order, delete, attributes, prototype, caches" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var src = '{'; for (var i = 0; i < 5000; i++) src += (i ? ',' : '') + '"id' + i + '":' + i; src += '}';
        \\var o = JSON.parse(src);
        \\console.log(Object.keys(o).length, o.id0, o.id4999, Object.keys(o)[4999], JSON.stringify(o) === src);
        \\delete o.id10; console.log(Object.keys(o).length, o.id10, o.id11, Object.keys(o)[10], 'id10' in o);
        \\o.id10 = 'back'; console.log(Object.keys(o)[4999], o.id10);
        \\var b = {}; for (var i = 0; i < 300; i++) b['k' + i] = i;
        \\Object.defineProperty(b, 'k5', { enumerable: false }); console.log(Object.keys(b).length, b.k5, b.hasOwnProperty('k5'));
        \\Object.defineProperty(b, 'g', { get: function () { return this.k7 * 2; }, configurable: true }); console.log(b.g);
        \\Object.freeze(b); b.k1 = 99; b.znew = 1; console.log(b.k1, b.znew, Object.isFrozen(b), delete b.k2, b.k2);
        \\var c = Object.create(null); for (var i = 0; i < 200; i++) c['x' + i] = i; console.log(Object.getPrototypeOf(c), c.x199);
        \\var d = {}; for (var i = 0; i < 200; i++) d['y' + i] = i; console.log(Object.getPrototypeOf(d) === Object.prototype, d instanceof Object);
        \\Object.setPrototypeOf(d, { inherited: 7 }); var cnt = 0; for (var k in d) cnt++; console.log(d.inherited, d.y0, cnt);
        \\var e = { 2: 'b', 1: 'a' }; for (var i = 0; i < 200; i++) e['z' + i] = i; console.log(Object.keys(e).slice(0, 3).join());
        \\function rd(x) { return x.w; } var f = {}; for (var i = 0; i < 150; i++) f['f' + i] = i; f.w = 1;
        \\var seen = []; for (var r = 0; r < 4; r++) { seen.push(rd(f)); if (r == 1) { delete f.f0; delete f.w; } if (r == 2) f.w = 3; } console.log(seen.join());
        \\var big = {}; var n = 0; try { for (n = 0; n < 50000; n++) big['q' + n] = 'value-' + n; } catch (x) { console.log('stop', x.name); } console.log(n, Object.keys(big).length === n);
    , &.{
        "5000 0 4999 id4999 true",
        "4999 undefined 11 id11 false",
        "id10 back",
        "299 5 true",
        "14",
        "1 undefined true false 2",
        "null 199",
        "true true",
        "7 0 201",
        "1,2,z0",
        "1,1,,3",
        "50000 true",
    });
    // A dictionary's growth is charged to the heap budget: past it the add is a RangeError.
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_heap_bytes_max(1 << 20);
            // Number values: only the dictionary's own slots and tables spend the budget.
            const src = "var o = {}, n = 0; try { for (n = 0; n < 200000; n++) o['k' + n] = n; } catch (x) { console.log(x.name, n > 200, n < 200000); }";
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqualStrings("RangeError true true", e.console.items[0]);
        }
    }
}

test "data keys past the atom bound are a catchable RangeError, and the next run gets their atoms back" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            const run = struct {
                fn f(en: *Engine, src: []const u8) !void {
                    if (reg) try en.run_register(src) else try en.run_script(src);
                }
            }.f;
            try run(&e, "keep = { stays: 1 }; keep['held_' + 1] = 2; console.log('warm');");
            e.set_atom_count_max(@intCast(e.atom_usage().count + 3000));
            // A flood of computed keys meets the bound as a RangeError, and an Error can still be made.
            try run(&e, "var o = {}, n = 0; try { for (n = 0; n < 10000; n++) o['u' + n] = 1; } catch (x) { console.log(x.name, x.message, n < 10000, typeof new Error('y').stack); } o = null;");
            try std.testing.expectEqualStrings("RangeError Too many distinct property keys true string", e.console.items[0]);
            // So does JSON with fresh keys; nothing keeps the parsed objects.
            try run(&e, "var t = '{'; for (var i = 0; i < 10000; i++) t += (i ? ',' : '') + '\"j' + i + '\":1'; t += '}'; try { JSON.parse(t); } catch (x) { console.log('json', x.name); } t = null;");
            try std.testing.expectEqualStrings("json RangeError", e.console.items[0]);
            const before = e.atom_usage();
            e.collect_atoms();
            const after = e.atom_usage();
            try std.testing.expect(after.data < before.data);
            try std.testing.expect(after.count < before.count);
            // The freed atoms are minted again for new keys, and the held keys kept theirs.
            try run(&e, "var p = {}; for (var i = 0; i < 1000; i++) p['v' + i] = i; console.log(Object.keys(p).length, p.v999, keep.held_1, keep.stays, Object.keys(keep).join());");
            try std.testing.expectEqualStrings("1000 999 2 1 stays,held_1", e.console.items[0]);
        }
    }
}

test "a let in a switch, a parameter before its turn, and a top-level let are in their TDZ; a let and a var of one name in a scope is a SyntaxError" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name; } }
        \\function f(k) { switch (k) { case 0: let a = 1; return a; case 1: return typeof a; case 2: a = 5; return 'w'; case 3: a++; return 'u'; default: return a + 1; } }
        \\console.log(t(() => f(0)), t(() => f(1)), t(() => f(2)), t(() => f(3)), t(() => f(9)));
        \\{ switch (1) { case 1: let z = 2; console.log(z); } }
        \\for (var i = 0; i < 2; i++) { switch (i) { case 0: let q = 'x' + i; console.log(q); break; case 1: console.log('one'); } }
        \\function g(k) { var fs = []; switch (k) { case 0: let c = 'c0'; fs.push(() => c); case 1: fs.push(() => c); } return fs.map((h) => t(h)).join(); }
        \\console.log(g(0), g(1));
        \\var outer = 'o'; function h(k) { switch (k) { case 1: return outer; case 2: let outer = 'in'; return outer; } } console.log(t(() => h(1)), h(2));
    , &.{ "1 ReferenceError ReferenceError ReferenceError ReferenceError", "2", "x0", "one", "c0,c0 ReferenceError", "ReferenceError in" });
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name; } }
        \\var f1 = (a = b, b = 1) => a; function f2(a = b, b = 1) { return a; } function f3(a = typeof b, b) { return a; }
        \\function f4(a = () => b, b = 5) { return a(); } function f5(a, b = a + 1) { return b; } function f6(a = 1, b = a * 2, c = b + a) { return c; }
        \\var f7 = ({ x } = { x: y }, y = 2) => x;
        \\console.log(t(f1), t(() => f1(7)), t(f2), t(() => f2(undefined, 3)), t(f3), t(f4), t(() => f5(1)), t(f6), t(f7));
        \\var a = 'outer'; { try { console.log(typeof a); } catch (e) { console.log(e.name); } let a = 1; }
        \\var x = 10; { try { console.log(x + 1); } catch (e) { console.log(e.name); } let x = 1; }
    , &.{ "ReferenceError 7 ReferenceError ReferenceError ReferenceError 5 2 3 ReferenceError", "ReferenceError", "ReferenceError" });
    try expect_logged(ta,
        \\try { console.log(typeof topLet); } catch (e) { console.log('typeof', e.name); }
        \\try { topLet; } catch (e) { console.log('read', e.name); }
        \\try { topConst = 3; } catch (e) { console.log('write', e.name); }
        \\{ let shadow = 1; } try { shadow; } catch (e) { console.log('block', e.name); }
        \\let topLet = 1; const topConst = 2; let shadow = 'top';
        \\function later() { return topLet + topConst; }
        \\console.log(later(), shadow, typeof topLet);
    , &.{ "typeof ReferenceError", "read ReferenceError", "write ReferenceError", "block ReferenceError", "3 top number" });
    // A function declaration directly in a case keeps its function-level hoist (Annex B): an
    // outer let of its name is not overwritten.
    try expect_logged(ta,
        \\var init, after;
        \\(function () { let f = 123; init = f; switch (1) { case 1: function f() {} } after = f; }());
        \\console.log(init, after);
        \\let g = 5; switch (1) { case 1: function g() {} } console.log(g);
    , &.{ "123 123", "5" });
    for ([_][]const u8{
        "{ var f; const f = 0; }",
        "{ { var f; } const f = 0; }",
        "let x; var x;",
        "function h() { let y; { var y; } }",
        "switch (1) { case 0: let q; case 1: var q; }",
    }) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try std.testing.expectError(error.UnexpectedToken, e.run(src));
    }
}

test "built-ins convert their number arguments with ToNumber: an object's valueOf runs and a Symbol is a TypeError" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name; } }
        \\var o = { valueOf: function () { return 4; } }, s = Symbol();
        \\console.log(t(() => isNaN(o)), t(() => isFinite(o)), t(() => Math.abs(o)), t(() => Math.abs(s)), t(() => Math.max(1, o)), t(() => Math.min(s)), t(() => isNaN(s)), t(() => Number(s)), t(() => Math.floor('7.5')), t(() => Math.pow(o, 2)), t(() => (5).toFixed(o)), t(() => String.fromCharCode(o + 61)));
    , &.{"false true 4 TypeError 4 TypeError TypeError TypeError 7 16 5.0000 A"});
}

test "an array length set to a Symbol or a throwing valueOf throws its one error into the catch" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var a = [1, 2, 3], n = 0;
        \\try { a.length = Symbol(); } catch (e) { n++; console.log('c1', e instanceof TypeError, e.message); }
        \\try { a.length = { valueOf() { throw new Error('boom'); } }; } catch (e) { n++; console.log('c2', e instanceof Error, e.message); }
        \\try { a.length = { valueOf() { throw 7; } }; } catch (e) { n++; console.log('c3', e); }
        \\function f() { try { a.length = Symbol(); } finally { n += 10; } }
        \\try { f(); } catch (e) { console.log('c4', e.name); }
        \\console.log('after', n, a.length);
    , &.{ "c1 true Cannot convert a Symbol value to a number", "c2 true boom", "c3 7", "c4 TypeError", "after 13 3" });
}

test "a frozen, sealed or non-extensible array keeps its elements, length and keys, and its mutating methods throw" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name; } }
        \\var a = Object.freeze([1, 2, 3]);
        \\a[0] = 9; a[5] = 1; a.length = 1; a.x = 1;
        \\console.log(a.join(), a.length, a.x, Object.isFrozen(a), t(() => a.push(4)), t(() => a.pop()), t(() => a.sort()), a.join());
        \\var s = Object.seal([1, 2]); s[0] = 5; s[2] = 3; console.log(s.join(), Object.isSealed(s), t(() => s.push(1)));
        \\var p = Object.preventExtensions([1]); p[0] = 2; p[1] = 3; console.log(p.join(), Object.isExtensible(p));
    , &.{ "1,2,3 3 undefined true TypeError TypeError TypeError 1,2,3", "5,2 true TypeError", "2 false" });
}

test "a promise and a generator object take their own named properties like any object" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name + ':' + e.message; } }
        \\var p = Promise.resolve(1);
        \\console.log(t(() => { p.tag = 'x'; return p.tag; }), t(() => { p['k'] = 2; return p.k; }), t(() => Object.keys(p).length));
        \\console.log(t(() => { p.then = 5; return typeof p.then; }));
        \\function* g() {} var it = g(); console.log(t(() => { it.label = 'L'; return it.label; }));
        \\var m = new Map(); m.extra = 3; console.log(m.extra);
        \\var q = Promise.resolve(2); q.a = 1; Object.defineProperty(q, 'hidden', { value: 2, enumerable: false });
        \\console.log(Object.keys(q).join(), q.hasOwnProperty('a'), q.hasOwnProperty('hidden'), Object.getOwnPropertyNames(q).join(), q.then === Promise.prototype.then);
    , &.{ "x 2 2", "number", "L", "3", "a true true a,hidden true" });
}

test "a promise, a generator object and a function answer in, delete, freeze, seal, Object.assign, spread and JSON from their own keys" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name + ':' + e.message; } }
        \\var p = Promise.resolve(1); p.tag = 'x';
        \\console.log(delete p.tag, p.tag, 'tag' in p, 'then' in p, 'x' in p, delete p['nope']);
        \\function* g() {} var it = g(); it.w = 1; function uf() {} uf.z = 1;
        \\console.log('w' in it, 'next' in it, 'z' in uf, 'call' in uf, 'q' in uf, 'length' in uf, 'prototype' in uf, delete it.w, 'w' in it, delete uf.z, 'z' in uf);
        \\var q = Promise.resolve(1); q.a = 1; Object.freeze(q); q.a = 2; q.b = 3;
        \\var fz = function () {}; fz.a = 1; Object.freeze(fz); fz.a = 2; fz.b = 3;
        \\var gz = g(); gz.a = 1; Object.freeze(gz); gz.a = 2; gz.b = 3;
        \\console.log(q.a, q.b, Object.isFrozen(q), fz.a, fz.b, Object.isFrozen(fz), t(() => delete fz.prototype), gz.a, gz.b, Object.isFrozen(gz));
        \\var ps = Promise.resolve(); ps.a = 1; Object.seal(ps); ps.a = 2; ps.b = 1;
        \\console.log(ps.a, ps.b, Object.isSealed(ps), Object.isFrozen(ps), delete ps.a, Object.isExtensible(ps), Object.isExtensible(Promise.resolve()), Object.isFrozen(Promise.resolve()));
        \\var pe = function () {}; Object.preventExtensions(pe); pe.q = 1; console.log(pe.q, Object.isExtensible(pe), Object.isSealed(pe));
        \\var r = Promise.resolve(1); r.k = 1; r.j = 'z'; var ff = function () {}; ff.m = 1;
        \\console.log(JSON.stringify(Object.assign({}, r)), JSON.stringify(r), JSON.stringify({ ...r }), JSON.stringify(Object.assign({}, ff)), JSON.stringify({ ...ff }));
        \\var tg = Object.assign(function () {}, { k: 1 }); console.log(tg.k, t(() => Object.assign(function n() {}, { name: 'z' })));
        \\var cyc = Promise.resolve(); cyc.self = cyc; var ri = g(); ri.x = 1;
        \\console.log(t(() => JSON.stringify(cyc)), JSON.stringify({ it: ri, p: Promise.resolve() }));
        \\function dl() {} console.log(delete dl.length, delete dl.name, Object.getOwnPropertyNames(dl).indexOf('length'), Object.getOwnPropertyNames(dl).indexOf('name'));
        \\var pd = Promise.resolve(); Object.defineProperty(pd, 'k', { value: 1 }); var ck = g(); ck.c = 1; function up() {}
        \\console.log(Object.isFrozen(pd), Object.isSealed(pd), Object.isExtensible(pd), delete ck['c'], 'c' in ck, delete up.prototype, typeof up.prototype, delete up['prototype']);
    , &.{
        "true undefined false true false true",
        "true true true true false true true true false true false",
        "1 undefined true 1 undefined true false 1 undefined true",
        "2 undefined true false false false true false",
        "undefined false false",
        "{\"k\":1,\"j\":\"z\"} {\"k\":1,\"j\":\"z\"} {\"k\":1,\"j\":\"z\"} {\"m\":1} {\"m\":1}",
        "1 TypeError:Cannot assign to read only property",
        "TypeError:Converting circular structure to JSON {\"it\":{\"x\":1},\"p\":{}}",
        "true true -1 -1",
        "false false true true false false object false",
    });
}

test "an array whose length is not writable keeps it, and a frozen array's descriptors say so" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name; } }
        \\var a = [1, 2, 3]; Object.defineProperty(a, 'length', { writable: false });
        \\a[5] = 9; a[0] = 7; a.length = 10;
        \\console.log(a.join(), a.length, t(() => a.push(4)), t(() => a.pop()), Object.getOwnPropertyDescriptor(a, 'length').writable, a.join());
        \\var b = [1, 2]; Object.defineProperty(b, 'length', { value: 1 }); console.log(b.join(), b.length);
        \\var f = Object.freeze([1]); var d0 = Object.getOwnPropertyDescriptor(f, '0'); console.log(d0.writable, d0.configurable, Object.getOwnPropertyDescriptor(f, 'length').writable);
        \\console.log(t(() => { 'use strict'; Object.defineProperty(a, 'length', { value: 0 }); }), a.length);
        \\var n = 0, bad = { valueOf() { n++; throw new SyntaxError('v'); } };
        \\console.log(t(() => Object.defineProperty(a, 'length', { value: -1, writable: true })), t(() => Object.defineProperty(a, 'length', { value: bad, writable: true })), n, a.length);
    , &.{ "7,2,3 3 TypeError TypeError false 7,2,3", "1 1", "false false false", "TypeError 3", "RangeError SyntaxError 1 3" });
}

test "accessor, computed-key and bound functions are named, and a function's own length and name are reflected" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var o = { get g() { return 1; }, set g(v) {}, ['c' + 1]: function () {}, [Symbol('s')]: () => 0 };
        \\var d = Object.getOwnPropertyDescriptor(o, 'g'); var sk = Object.getOwnPropertySymbols ? Object.getOwnPropertySymbols(o)[0] : null;
        \\console.log(d.get.name, d.set.name, o.c1.name, sk ? o[sk].name : 'nosym');
        \\function decl(a, b, c) {} var bound = decl.bind(null, 1);
        \\console.log(bound.name, bound.length, (function () {}).bind().name);
        \\function f(x, y) {} console.log(f.hasOwnProperty('name'), f.hasOwnProperty('length'), Object.getOwnPropertyNames(f).sort().join(), JSON.stringify(Object.getOwnPropertyDescriptor(f, 'length')));
        \\class K { static m() {} get p() { return 0; } } console.log(Object.getOwnPropertyDescriptor(K.prototype, 'p').get.name);
        \\var s = Symbol("sy"); var o = { ["c" + 1]: function () {}, [s]: () => 0, [2]: function () {}, ["n"]: function named() {} }; console.log(o.c1.name, o[s].name, o[2].name, o.n.name);
    , &.{ "get g set g c1 nosym", "bound decl 2 bound ", "true true length,name {\"value\":2,\"writable\":false,\"enumerable\":false,\"configurable\":true}", "get p", "c1 [sy] 2 named" });
}

test "Engine.set_instruction_budget sets each later run's budget on a warm engine" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            const src = "var n = 0; for (var i = 0; i < 200000; i++) n++;";
            e.set_instruction_budget(100_000);
            try std.testing.expectError(error.FuelExhausted, if (reg) e.run_register(src) else e.run_script(src));
            e.set_instruction_budget(50_000_000);
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expect(e.fuel_used() > 100_000);
            // Above the ceiling it clamps there, and a run still keeps the VMs' fuel bound.
            e.set_instruction_budget(std.math.maxInt(u64));
            try std.testing.expectEqual(limits.instruction_budget_max, e.budget);
            if (reg) try e.run_register(src) else try e.run_script(src);
        }
    }
}

test "arrays grow to app scale and overflow loudly on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var a = []; for (var i = 0; i < 5000; i = i + 1) a[a.length] = i;" ++
                " String(a.length) + ':' + String(a[4999])",
            "5000:4999",
        },
        .{
            "var a = []; var r = 'no'; try { a[200000] = 1; } catch (e) { r = e.name; }" ++
                " r + ':' + String(a.length)",
            "no:200001",
        },
        .{
            "var a = []; var r = 'no'; try { a[100000000] = 1; } catch (e) { r = e.name; }" ++
                " r + ':' + String(a.length)",
            "RangeError:0",
        },
        .{ "String(new Array(100000).length)", "100000" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "multi declarator and destructured lets scope like single ones" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var a = 100; { let a = 1, b = 2; } String(a)", "100" },
        .{ "var a = 100; var r = ''; { let a = 1, b = 2; r = '' + a + b; } r + a", "12100" },
        .{ "var a = 100; { let [a, b] = [1, 2]; } String(a)", "100" },
        .{
            "var r = ''; { let a = 1, b = 2; function g() { a = a + 1; return a; }" ++
                " r = '' + g() + g() + b; } r",
            "232",
        },
        .{
            "var r = ''; { let [a] = [5]; function g() { a = a + 1; return a; }" ++
                " r = String(g()); } r",
            "6",
        },
        .{ "var r = ''; { const { x } = { x: 7 }; r = String(x); } r", "7" },
        .{
            "for (let i = 0, j = 10; i < j; i = i + 1, j = j - 1) {}" ++
                " typeof i + typeof j",
            "undefinedundefined",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "an array-like with an absurd length: lazy readers stop early, a full copy throws, a snapshot is cut" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { return String(f()); } catch (e) { return e.name; } }
        \\var inf = { 0: 11, 1: 12, length: 'Infinity' }, big = { 0: 'a', 4294967295: 'b', length: 4294967296 };
        \\var P = Array.prototype, seen = 0;
        \\console.log(P.some.call(inf, function (v) { return v > 11; }), P.every.call(inf, function (v) { return v < 12; }), t(() => P.forEach.call(inf, function () { if (++seen === 2) throw new Error('stop'); })), seen);
        \\console.log(P.indexOf.call(big, 'a'), P.includes.call(inf, 12), t(() => P.map.call(inf, function (v) { return v; })), t(() => P.filter.call(big, function () { return true; })), t(() => P.reduce.call(inf, function (a, v) { return a + v; })));
    , &.{ "true false Error 2", "0 true RangeError RangeError RangeError" });
}

test "array bounds are loud through every growth surface" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "var r = 'no'; try { new Array(100000000); } catch (e) { r = e.name; } r",
            "RangeError",
        },
        .{
            "var a = [1]; var r = 'no'; try { a.length = 100000000; }" ++
                " catch (e) { r = e.name; } r + ':' + String(a.length)",
            "RangeError:1",
        },
        .{ "var a = [1]; a.length = 300; String(a.length)", "300" },
        // Past 64K elements, bounded by the heap budget.
        .{ "String(new Array(70000).concat(new Array(70000)).length)", "140000" },
        .{
            "var a = []; for (var i = 0; i < 100000; i = i + 1) a.push(i);" ++
                " String(a.length) + ':' + String(a[99999])",
            "100000:99999",
        },
        // 60M elements is under the length cap but past the default 256 MiB budget.
        .{
            "var a = [1]; var r = 'no'; try { a.length = 60000000; }" ++
                " catch (e) { r = e.name; } r + ':' + String(a.length)",
            "RangeError:1",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "nullish coalescing keeps every non-nullish left on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(null ?? 'd')", "d" },
        .{ "String(undefined ?? 'd')", "d" },
        .{ "String(0 ?? 'd') + ':' + ('' ?? 'd') + ':' + String(false ?? 'd')", "0::false" },
        // The right side must not run when the left already decides.
        .{ "var n = 0; function f() { n = n + 1; return 'x'; } ('kept' ?? f()) + n", "kept0" },
        .{ "String(null ?? undefined ?? 'last')", "last" },
        .{ "var o = { a: 0 }; String(o.a ?? 5) + ':' + String(o.b ?? 5)", "0:5" },
        // Parenthesized groups may cross `??` and `||`/`&&` freely.
        .{ "String((0 || null) ?? 'grouped')", "grouped" },
        .{ "String(null ?? (0 && 1))", "0" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
    // Unparenthesized mixing of `??` with `||`/`&&` is a SyntaxError per spec,
    // in both nesting orders.
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(error.UnexpectedToken, oracle.run("0 || 1 ?? 2"));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std.testing.expectError(error.UnexpectedToken, reg.run_register("1 ?? 2 && 3"));
}

test "template literals interpolate with ToString on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "`hello`", "hello" },
        .{ "var x = 7; `a${x}b`", "a7b" },
        .{ "`${'x'}${2}`", "x2" },
        .{ "`${1 + 2}`", "3" },
        .{ "typeof `${1}`", "string" },
        .{ "``", "" },
        // a nested template inside a substitution
        .{ "var n = 1; `a${`b${n}`}c`", "ab1c" },
        // a brace-bearing string inside the substitution must not end it
        .{ "`${ '}' }ok`", "}ok" },
        // an object coerces through its user toString (hint string)
        .{ "`${ { toString: function() { return 'OBJ'; } } }`", "OBJ" },
        // a literal newline is kept; cooked escapes decode
        .{ "`l1\nl2`", "l1\nl2" },
        .{ "`a\\`b\\${c`", "a`b${c" },
        // a substitution is a full Expression (comma admitted)
        .{ "`${1, 2}`", "2" },
        .{ "var o = { a: 5 }; `v=${o.a ?? 0}!`", "v=5!" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
    // Tagged templates are unsupported: a loud parse reject on both backends
    // (never a silent two-statement split).
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(error.UnexpectedToken, oracle.run("String.raw`x`"));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std.testing.expectError(error.UnexpectedToken, reg.run_register("var f; f`x`"));
}

test "optional chaining short-circuits the whole chain on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var o = null; String(o?.a)", "undefined" },
        .{ "String(undefined?.a?.b)", "undefined" },
        .{ "var o = { a: { b: 5 } }; String(o?.a?.b)", "5" },
        // one `?.` guards the whole chain: the plain `.b` after it is skipped too.
        .{ "var o = null; String(o?.a.b)", "undefined" },
        // only null/undefined short-circuit; falsy values keep reading.
        .{ "String(''?.length) + ':' + String(0?.constructor === Number)", "0:true" },
        // the computed form, and its key expression is skipped when short-circuited.
        .{ "var a = [7]; String(a?.[0])", "7" },
        .{ "var n = 0; function k() { n = n + 1; return 0; } var o = null;" ++
            " String(o?.[k()]) + n", "undefined0" },
        // the method-call form: call and arguments are skipped.
        .{ "var o = { m: function() { return 3; } }; String(o?.m())", "3" },
        .{ "var n = 0; function f() { n = n + 1; } var o = null;" ++
            " String(o?.m(f())) + n", "undefined0" },
        // parentheses end the chain: the outer read really throws.
        .{
            "var o = null; var r = 'no'; try { (o?.a).b; } catch (e) { r = e.name; } r",
            "TypeError",
        },
        // `x?.5:y` stays the ternary with the number .5, per spec.
        .{ "var x = 1; String(x?.5:9)", "0.5" },
        .{ "var o = { a: 0 }; String(o?.a ?? 7)", "0" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
    // Loud rejects: the optional call form, assignment into a chain, delete
    // through a chain, and `new` over a chain.
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(error.UnexpectedToken, oracle.run("var f; f?.()"));
    try std.testing.expectError(error.UnexpectedToken, oracle.run("var o; o?.a = 1"));
    try std.testing.expectError(error.UnexpectedToken, oracle.run("var a; new a?.b()"));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std.testing.expectError(error.Unimplemented, reg.run_register("var o; delete o?.a"));
}

test "rest parameters bind the argument tail as a real array on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "function f(a, ...r) { return '' + a + r.length + r[0]; } f(1, 10, 20)",
            "1210",
        },
        .{ "function f(...r) { return String(r.length); } f()", "0" },
        .{
            "function sum(...xs) { var t = 0;" ++
                " for (var i = 0; i < xs.length; i = i + 1) t = t + xs[i];" ++
                " return String(t); } sum(1, 2, 3)",
            "6",
        },
        // fewer actuals than declared params: the rest is empty, not undefined.
        .{ "function f(a, b, ...r) { return String(r.length); } f(1)", "0" },
        // the rest is a real array (methods work), and methods can declare one.
        .{
            "function f(...r) { r.push(9); return '' + r.length + r[1]; } f(5)",
            "29",
        },
        .{ "var o = { m: function(...xs) { return String(xs.length); } }; o.m(1, 2)", "2" },
        // the rest coexists with an explicit `arguments` read.
        .{
            "function f(a, ...r) { return '' + arguments.length + ':' + r.length; } f(1, 2, 3)",
            "3:2",
        },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
    // An arrow's rest binds the arrow's own arguments (a hidden slot), never the enclosing
    // function's `arguments`.
    try expect_logged(ta,
        \\function outer() { var g = (...xs) => xs.length + ':' + arguments.length; return g(1, 2, 3); }
        \\console.log(outer('o'));
    , &.{"3:1"});
}

test "call spread expands argument arrays through the ordinary call on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{
            "function f(a, b, c) { return '' + a + b + c; } var xs = [1, 2, 3]; f(...xs)",
            "123",
        },
        // spread mixes with plain arguments, in any position.
        .{
            "function f(a, b, c, d) { return '' + a + b + c + d; }" ++
                " var xs = [2, 3]; f(1, ...xs, 4)",
            "1234",
        },
        // a method call keeps its receiver.
        .{
            "var o = { k: 10, m: function(a, b) { return String(this.k + a + b); } };" ++
                " o.m(...[1, 2])",
            "13",
        },
        // rest + spread round-trip.
        .{
            "function f(...xs) { return String(xs.length); } f(...[1, 2], 3, ...[4])",
            "4",
        },
        // natives spread too.
        .{ "String(Math.max(...[3, 1, 4, 1, 5]))", "5" },
        // past the arity cap the call throws a catchable RangeError, never a clamp.
        .{
            "function f() { return arguments.length; } var big = new Array(65);" ++
                " var r = 'no'; try { f(...big); } catch (e) { r = e.name; } r",
            "RangeError",
        },
        // an optional receiver still short-circuits the spread call.
        .{ "var o = null; String(o?.m(...[1, 2]))", "undefined" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
    // `new` and `super` cannot expand a spread: loud rejects.
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try std.testing.expectError(error.UnexpectedToken, oracle.run("var C; new C(...[1])"));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try std.testing.expectError(error.UnexpectedToken, reg.run_register("var C; new C(...[1])"));
}

test "logical assignment writes only when the read decides, on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var a = null; a ??= 5; String(a)", "5" },
        .{ "var a = 0; a ??= 5; String(a)", "0" },
        .{ "var a = 1; a &&= 7; var b = 0; b &&= 7; String(a) + ':' + String(b)", "7:0" },
        .{ "var a = 0; a ||= 7; var b = 2; b ||= 7; String(a) + ':' + String(b)", "7:2" },
        // The whole expression yields the kept value.
        .{ "var a = null; String((a ??= 3) + 1)", "4" },
        // A short-circuited target observes no write: the setter never runs.
        .{
            "var writes = 0; var o = {};" ++
                " Object.defineProperty(o, 'x', { get: function() { return 1; }," ++
                " set: function(v) { writes = writes + 1; } });" ++
                " o.x ||= 9; var a = writes; o.x &&= 9; String(a) + ':' + String(writes)",
            "0:1",
        },
        .{ "var o = { a: null }; o.a ??= 'v'; var xs = [0]; xs[0] ||= 8; o.a + xs[0]", "v8" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "module keywords stay member names on both backends" {
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var o = {}; o.import = 1; String(o.import)", "1" },
        .{ "var o = { export: 2 }; String(o.export)", "2" },
    };
    for (cases) |c| try expect_str_method(ta, c[0], c[1]);
}

test "module syntax rejects loudly outside modules on both backends" {
    const ta = std.testing.allocator;
    const cases = [_]struct { src: []const u8, err: anyerror }{
        .{ .src = "import x from 'y'", .err = error.ModuleOnlySyntax },
        .{ .src = "export const a = 1", .err = error.ModuleOnlySyntax },
        .{ .src = "import('./x')", .err = error.DynamicImportUnsupported },
        .{ .src = "var p = import('./x')", .err = error.DynamicImportUnsupported },
        .{ .src = "import.meta", .err = error.ImportMetaUnsupported },
    };
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    var reg = try Engine.init(ta);
    defer reg.deinit();
    for (cases) |c| {
        try std.testing.expectError(c.err, oracle.run(c.src));
        try std.testing.expectError(c.err, reg.run_register(c.src));
    }
}

const TestModules = struct {
    sources: []const [2][]const u8, // {key, source}; test specifiers are the keys

    fn resolve(ctx: *anyopaque, spec: []const u8, referrer: []const u8) ?module.Resolved {
        _ = referrer;
        const self: *const TestModules = @ptrCast(@alignCast(@constCast(ctx)));
        for (self.sources) |pair| {
            if (std.mem.eql(u8, pair[0], spec)) return .{ .key = pair[0], .source = pair[1] };
        }
        return null;
    }
};

fn expect_module_str(
    ta: std.mem.Allocator,
    sources: []const [2][]const u8,
    entry: []const u8,
    want: []const u8,
) !void {
    var tm = TestModules{ .sources = sources };
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_std(&oracle);
    oracle.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try oracle.run_module(entry);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try reg.run_module_register(entry);
    expect_same_completion(oracle.completion(), reg.completion()) catch |err| {
        std.debug.print("register/oracle mismatch on module entry: {s}\n", .{entry});
        return err;
    };
    std.testing.expectEqualStrings(want, reg.completion().as(value.String).bytes) catch |err| {
        std.debug.print("wrong result on module entry: {s}\n", .{entry});
        return err;
    };
}

fn expect_module_error(
    ta: std.mem.Allocator,
    sources: []const [2][]const u8,
    entry: []const u8,
    expected: anyerror,
) !void {
    var tm = TestModules{ .sources = sources };
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_std(&oracle);
    oracle.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try std.testing.expectError(expected, oracle.run_module(entry));
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try std.testing.expectError(expected, reg.run_module_register(entry));
}

fn assert_module_diag(
    msg: []const u8,
    contains: []const []const u8,
    absent: []const []const u8,
) !void {
    for (contains) |needle| try std.testing.expect(std.mem.indexOf(u8, msg, needle) != null);
    for (absent) |needle| try std.testing.expect(std.mem.indexOf(u8, msg, needle) == null);
}

fn expect_module_diag(
    ta: std.mem.Allocator,
    sources: []const [2][]const u8,
    entry: []const u8,
    expected: anyerror,
    contains: []const []const u8,
    absent: []const []const u8,
    budget: ?u64,
) !void {
    var tm = TestModules{ .sources = sources };
    var stk = try Engine.init(ta);
    defer stk.deinit();
    try register_std(&stk);
    if (budget) |b| stk.budget = b;
    stk.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try std.testing.expectError(expected, stk.run_module(entry));
    try assert_module_diag(stk.err_message.?, contains, absent);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    if (budget) |b| reg.budget = b;
    reg.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try std.testing.expectError(expected, reg.run_module_register(entry));
    try assert_module_diag(reg.err_message.?, contains, absent);
}

test "module diagnostics name the failing module on both backends" {
    const ta = std.testing.allocator;
    // A runtime throw names the record being evaluated (the deepest dependency),
    // never the intermediate that imported it nor the entry.
    try expect_module_diag(ta, &.{
        .{ "boom", "var x = null; x.y;" },
        .{ "mid", "import 'boom';" },
        .{ "main", "import 'mid';" },
    }, "main", error.TypeError, &.{ "boom", " in '" }, &.{ "mid", "main" }, null);
    // A throw in the entry names the entry.
    try expect_module_diag(ta, &.{
        .{ "main", "var x = null; x.y;" },
    }, "main", error.TypeError, &.{ "main", " in '" }, &.{}, null);
    // A front-end failure in a dependency keeps its position and the dep key.
    try expect_module_diag(ta, &.{
        .{ "dep", "@" },
        .{ "main", "import 'dep';" },
    }, "main", error.UnexpectedChar, &.{ "line", "dep" }, &.{}, null);
    // A resource bound inside a module names the module, not just thrown values.
    try expect_module_diag(ta, &.{
        .{ "main", "while (true) {}" },
    }, "main", error.FuelExhausted, &.{"main"}, &.{}, 200_000);
}

test "modules keep their bindings out of the globals on both backends" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{.{ "m", "export var x = 5; String(x)" }} };
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    eng.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try eng.run_module("m");
    try std.testing.expectEqualStrings("5", eng.completion().as(value.String).bytes);
    try eng.run("typeof x");
    try std.testing.expectEqualStrings("undefined", eng.completion().as(value.String).bytes);
}

test "named and default imports read live bindings on both backends" {
    const ta = std.testing.allocator;
    try expect_module_str(ta, &.{
        .{ "dep", "export let n = 1; export function bump() { n = n + 1; }" },
        .{ "main", "import { n, bump } from 'dep'; bump(); bump(); String(n)" },
    }, "main", "3");
    try expect_module_str(ta, &.{
        .{ "d", "export default 6 + 1;" },
        .{ "main", "import seven from 'd'; String(seven)" },
    }, "main", "7");
}

test "calling or constructing a non-function names the callee, and iterating a non-iterable names the value" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function t(f) { try { f(); return 'no throw'; } catch (e) { return e.name + ': ' + e.message; } }
        \\var o = { a: {}, n: 5 }, f = 5, arr = [1];
        \\console.log(t(() => o.x()), '|', t(() => f()), '|', t(() => o.a.b()), '|', t(() => 5()), '|', t(() => o['k']()));
        \\console.log(t(() => arr.nope(1, 2)), '|', t(() => o.x(...arr)), '|', t(() => f(...arr)), '|', t(() => o?.x()), '|', t(() => (() => 1)()()));
        \\console.log(t(() => new f()), '|', t(() => new o.n(1)), '|', t(() => o.a.b.c()));
        \\function many(k) { var g = (x) => x, h = {}; g(1); g(2); if (k === 0) h.first(); g(3); g(4); g(5); if (k === 1) h.mid(); g(6); g(7); g(8); g(9); if (k === 2) h.last(); }
        \\console.log(t(() => many(0)), '|', t(() => many(1)), '|', t(() => many(2)));
        \\console.log(t(() => { for (var x of 5) {} }), '|', t(() => { var [a] = undefined; }), '|', t(() => [...{}]), '|', t(() => { for (var y of null) {} }), '|', t(() => [...true]));
    , &.{
        "TypeError: o.x is not a function | TypeError: f is not a function | TypeError: o.a.b is not a function | TypeError: 5 is not a function | TypeError: o[...] is not a function",
        "TypeError: arr.nope is not a function | TypeError: o.x is not a function | TypeError: f is not a function | TypeError: o?.x is not a function | TypeError: value is not a function",
        "TypeError: f is not a constructor | TypeError: o.n is not a constructor | TypeError: cannot read 'c' of undefined",
        "TypeError: h.first is not a function | TypeError: h.mid is not a function | TypeError: h.last is not a function",
        "TypeError: 5 is not iterable | TypeError: undefined is not iterable | TypeError: object is not iterable | TypeError: null is not iterable | TypeError: true is not iterable",
    });
    // Uncaught, the message reaches the host the same way.
    var e = try Engine.init(ta);
    defer e.deinit();
    try register_std(&e);
    try std.testing.expectError(error.NotCallable, e.run_script("var o = {}; o.go(1);"));
    try std.testing.expectEqualStrings("o.go is not a function", e.err_message.?);
}

test "in a stack build, jobs queued by run_register are refused instead of run as stack code" {
    if (build_options.register_vm) return;
    const ta = std.testing.allocator;
    var e = try Engine.init(ta);
    defer e.deinit();
    try register_std(&e);
    try e.run_register("Promise.resolve().then(function () { console.log('ran'); });");
    try std.testing.expectError(error.PendingJobs, e.run_pending_jobs());
    try std.testing.expectEqual(@as(usize, 0), e.console.items.len);
    try e.run_pending_jobs(); // the queue was discarded: nothing left to refuse
    // A register run that queued nothing leaves the drain usable.
    var f = try Engine.init(ta);
    defer f.deinit();
    try register_std(&f);
    try f.run_register("var a = 1;");
    try f.run_pending_jobs();
}

test "a class whose heritage or computed key throws leaves the variable it was being bound to alone" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function boom() { throw new Error('k'); }
        \\var E = 'init'; try { E = class { [boom()]() {} }; } catch (e) {}
        \\var F = 'init'; try { F = class extends boom() {}; } catch (e) {}
        \\var G = 'init'; try { var G = class { [boom()]() {} }; } catch (e) {}
        \\var k = 'm'; var H; H = class { [k]() { return 1; } }; var I = class { [k]() { return 2; } };
        \\class B { v() { return 'b'; } } var J = class extends B { w() { return super.v() + 'j'; } };
        \\var K; K = class extends B {};
        \\var order = []; function o(x) { order.push(x); return x; }
        \\var L = class extends (o('h'), B) { [o('k1')]() {} [o('k2')]() {} };
        \\console.log(E, F, G, H.name, new H().m(), I.name, new I().m(), J.name, new J().w(), K.name, new K().v(), order.join(), L.name);
    , &.{"init init init H 1 I 2 J bj K b h,k1,k2 L"});
}

test "a class expression works in every expression position, keeping its name rules" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\console.log(typeof (class {}), new ({ k: class { m() { return 7; } } }).k().m(), [class A { static s = 3; }][0].name);
        \\function f(b) { return class extends b { m() { return super.m() + 1; } }; } class B { m() { return 1; } }
        \\console.log(new (f(B))().m(), new (function () { return class N { who() { return N.name; } }; }())().who());
        \\var n = 5, mk = () => new (class { v = n * 2; })(), k = 'dyn', r = (class { [k]() { return 1; } });
        \\var { a = class {} } = {}, g = (c = class {}) => c.name;
        \\console.log(mk().v, r.name, new r().dyn(), a.name, g(), (0, class {}).name === '', [1, 2].map(x => new (class { constructor() { this.y = x; } })().y).join());
        \\var C = class { static s = 1; #p = 2; get p() { return this.#p; } }; console.log(C.s, new C().p, C.name);
        \\function* gk() { return [class { [yield 1]() { return 7; } [yield 2]() { return 8; } }][0]; }
        \\function* gh() { return (class extends (yield 'h') { [yield 'k']() { return super.hi() + 1; } }); }
        \\var i1 = gk(), s1 = [i1.next().value, i1.next('a').value], K = i1.next('b').value;
        \\var i2 = gh(), s2 = [i2.next().value, i2.next(B2).value], H = i2.next('m').value;
        \\function B2() {} B2.prototype.hi = function () { return 1; };
        \\console.log(s1.join(), new K().a(), new K().b(), s2.join(), new H().m());
        \\async function af() { return new (class extends (await Promise.resolve(B2)) { [await Promise.resolve('z')]() { return this.hi() + 10; } })().z(); }
        \\af().then(function (v) { console.log('async', v); });
        \\var order = [], ev = (x) => (order.push(x), x), O = (class extends ev(B2) { [ev('p')]() {} static [ev('q')]() {} }); console.log(order.length, order[1], order[2], typeof O.q);
    , &.{ "function 7 A", "2 N", "10 r 1 a c true 1,2", "1 2 C", "1,2 7 8 h,k 2", "3 p q function", "async 11" });
    try expect_module_str(ta, &.{
        .{ "d", "export default class { hi() { return 'hi'; } }" },
        .{ "main", "import K from 'd'; K.name + ' ' + new K().hi()" },
    }, "main", "default hi");
}

test "a module body evaluates once however often it is imported" {
    const ta = std.testing.allocator;
    try expect_module_str(ta, &.{
        .{ "counter", "export var runs = 0; runs = runs + 1;" },
        .{ "a", "import { runs } from 'counter'; export var seen = runs;" },
        .{ "main", "import { seen } from 'a'; import { runs } from 'counter';" ++
            " String(seen) + ':' + String(runs)" },
    }, "main", "1:1");
}

test "module resolution failures are loud on both backends" {
    const ta = std.testing.allocator;
    try expect_module_error(ta, &.{}, "ghost", error.ModuleResolution);
    try expect_module_error(ta, &.{
        .{ "d", "export var a = 1;" },
        .{ "main", "import { ghost } from 'd'; ghost" },
    }, "main", error.UnknownExport);
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try std.testing.expectError(error.NoModuleResolver, eng.run_module("m"));
}

const ChainModules = struct {
    buf: [32]u8 = undefined,

    fn resolve(ctx: *anyopaque, spec: []const u8, referrer: []const u8) ?module.Resolved {
        _ = referrer;
        const self: *ChainModules = @ptrCast(@alignCast(ctx));
        const n = std.fmt.parseInt(u32, spec[1..], 10) catch return null;
        const source = std.fmt.bufPrint(&self.buf, "import 'm{d}';", .{n + 1}) catch return null;
        return .{ .key = spec, .source = source };
    }
};

test "the module graph depth bound is a loud real check" {
    const ta = std.testing.allocator;
    var chain = ChainModules{};
    var eng = try Engine.init(ta);
    defer eng.deinit();
    eng.set_module_resolver(ChainModules.resolve, @ptrCast(&chain));
    try std.testing.expectError(error.ModuleGraphTooDeep, eng.run_module("m0"));
}

const WideModules = struct {
    entry: []const u8,

    fn resolve(ctx: *anyopaque, spec: []const u8, referrer: []const u8) ?module.Resolved {
        _ = referrer;
        const self: *WideModules = @ptrCast(@alignCast(ctx));
        if (std.mem.eql(u8, spec, "main")) return .{ .key = spec, .source = self.entry };
        return .{ .key = spec, .source = "" };
    }
};

test "the module graph count bound is a loud real check" {
    const ta = std.testing.allocator;
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(ta);
    var line: [24]u8 = undefined;
    for (0..limits.module_count_max) |i| {
        const stmt = try std.fmt.bufPrint(&line, "import 'w{d}';", .{i});
        try src.appendSlice(ta, stmt);
    }
    var wide = WideModules{ .entry = src.items };
    var eng = try Engine.init(ta);
    defer eng.deinit();
    eng.set_module_resolver(WideModules.resolve, @ptrCast(&wide));
    try std.testing.expectError(error.TooManyModules, eng.run_module("main"));
}

test "an oversized module dependency is loud and names the file" {
    const ta = std.testing.allocator;
    const big = try ta.alloc(u8, limits.source_bytes_max + 1);
    defer ta.free(big);
    @memset(big, ' ');
    big[0] = '1';
    var tm = TestModules{ .sources = &.{
        .{ "big", big },
        .{ "main", "import 'big';" },
    } };
    var eng = try Engine.init(ta);
    defer eng.deinit();
    eng.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try std.testing.expectError(error.SourceTooLarge, eng.run_module("main"));
    try std.testing.expect(std.mem.indexOf(u8, eng.err_message.?, "big") != null);
}

test "namespace imports snapshot every export in sorted order" {
    const ta = std.testing.allocator;
    try expect_module_str(ta, &.{
        .{ "d", "export var b = 2; export var a = 1; export default 9;" },
        .{ "main", "import * as ns from 'd';" ++
            " String(ns.a) + String(ns.b) + String(ns['default'])" },
    }, "main", "129");
}

test "named re-exports resolve through chains and stay live" {
    const ta = std.testing.allocator;
    try expect_module_str(ta, &.{
        .{ "button", "export default 'BTN'; export var size = 3;" },
        .{ "barrel", "export { default as Button, size } from 'button';" },
        .{ "hub", "export { Button } from 'barrel';" },
        .{ "main", "import { Button } from 'hub'; import { size } from 'barrel';" ++
            " Button + String(size)" },
    }, "main", "BTN3");
    try expect_module_str(ta, &.{
        .{ "d", "export let v = 1; export function set(x) { v = x; }" },
        .{ "mid", "export { v as w } from 'd';" },
        .{ "main", "import { w } from 'mid'; import { set } from 'd';" ++
            " set(9); String(w)" },
    }, "main", "9");
}

test "cycles evaluate once and pin the back-edge divergence" {
    const ta = std.testing.allocator;
    try expect_module_str(ta, &.{
        .{ "self", "import { f as g } from 'self'; export function f() { return 5; }" ++
            " String(g())" },
    }, "self", "5");
    // The back-edge module runs first, so a call into the not-yet-evaluated
    // entry sees an undefined cell; after the graph drains the shared cell
    // carries the real closure.
    try expect_module_str(ta, &.{
        .{ "a", "import { probe } from 'b'; export function af() { return 'A'; }" ++
            " probe + ':' + String(af())" },
        .{ "b", "import { af } from 'a'; var r;" ++
            " try { r = af(); } catch (e) { r = e.name; } export var probe = r;" },
    }, "a", "TypeError:A");
}

test "a non-exported captured sibling stays live through module cells" {
    const ta = std.testing.allocator;
    try expect_module_str(ta, &.{
        .{ "m", "export function f() { return helper() + n; }" ++
            " function helper() { return 40; } let n = 2;" },
        .{ "main", "import { f } from 'm'; String(f())" },
    }, "main", "42");
}

test "exporting an import aliases the dep's live cell at runtime" {
    const ta = std.testing.allocator;
    try expect_module_str(ta, &.{
        .{ "d", "export let v = 1; export function set(x) { v = x; }" },
        .{ "mid", "import { v } from 'd'; export { v as w };" },
        .{ "main", "import { w } from 'mid'; import { set } from 'd';" ++
            " set(9); String(w)" },
    }, "main", "9");
    try expect_module_str(ta, &.{
        .{ "d", "export var a = 1;" },
        .{ "mid", "import * as ns from 'd'; export { ns }; String(ns.a)" },
        .{ "main", "import { ns } from 'mid'; String(ns.a)" },
    }, "main", "1");
}

test "a second run_module over a clean graph evaluates nothing" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "counter", "export var runs = 0; runs = runs + 1; String(runs)" },
    } };
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    eng.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try eng.run_module("counter");
    try std.testing.expectEqualStrings("1", eng.completion().as(value.String).bytes);
    try eng.run_module("counter");
    try std.testing.expect(eng.completion().is(.undef));
}

fn expect_completion_str(eng: *Engine, want: []const u8) !void {
    try std.testing.expectEqualStrings(want, eng.completion().as(value.String).bytes);
}

test "module cache: shared dependency evaluates once across separate entries" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "counter", "export var runs = 0; runs = runs + 1;" },
        .{ "a", "import { runs } from 'counter'; String('a' + runs)" },
        .{ "b", "import { runs } from 'counter'; String('b' + runs)" },
    } };
    var stk = try Engine.init(ta);
    defer stk.deinit();
    try register_std(&stk);
    stk.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try stk.run_module("a");
    try expect_completion_str(&stk, "a1");
    try stk.run_module("b");
    try expect_completion_str(&stk, "b1");
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try reg.run_module_register("a");
    try expect_completion_str(&reg, "a1");
    try reg.run_module_register("b");
    try expect_completion_str(&reg, "b1");
}

const MutableCacheModules = struct {
    dep_source: []const u8,

    fn resolve(ctx: *anyopaque, spec: []const u8, referrer: []const u8) ?module.Resolved {
        _ = referrer;
        const self: *MutableCacheModules = @ptrCast(@alignCast(ctx));
        if (std.mem.eql(u8, spec, "dep")) return .{ .key = spec, .source = self.dep_source };
        if (std.mem.eql(u8, spec, "main")) {
            return .{ .key = spec, .source = "import { v } from 'dep'; String(v)" };
        }
        if (std.mem.eql(u8, spec, "main2")) {
            return .{ .key = spec, .source = "import { v } from 'dep'; String(v)" };
        }
        return null;
    }
};

test "module cache: changed source invalidates when a fresh entry requests it" {
    const ta = std.testing.allocator;
    var ms = MutableCacheModules{ .dep_source = "export var v = 1;" };
    var stk = try Engine.init(ta);
    defer stk.deinit();
    try register_std(&stk);
    stk.set_module_resolver(MutableCacheModules.resolve, @ptrCast(&ms));
    try stk.run_module("main");
    try expect_completion_str(&stk, "1");
    ms.dep_source = "export var v = 2;";
    try stk.run_module("main");
    try std.testing.expect(stk.completion().is(.undef));
    try stk.run_module("main2");
    try expect_completion_str(&stk, "2");
    var mr = MutableCacheModules{ .dep_source = "export var v = 1;" };
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(MutableCacheModules.resolve, @ptrCast(&mr));
    try reg.run_module_register("main");
    try expect_completion_str(&reg, "1");
    mr.dep_source = "export var v = 2;";
    try reg.run_module_register("main");
    try std.testing.expect(reg.completion().is(.undef));
    try reg.run_module_register("main2");
    try expect_completion_str(&reg, "2");
}

test "module cache: unchanged second entry run evaluates no modules" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "counter", "export var runs = 0; runs = runs + 1;" },
        .{ "main", "import { runs } from 'counter'; String(runs)" },
        .{ "probe", "import { runs } from 'counter'; String(runs)" },
    } };
    var stk = try Engine.init(ta);
    defer stk.deinit();
    try register_std(&stk);
    stk.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try stk.run_module("main");
    try expect_completion_str(&stk, "1");
    try stk.run_module("main");
    try std.testing.expect(stk.completion().is(.undef));
    try stk.run_module("probe");
    try expect_completion_str(&stk, "1");
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try reg.run_module_register("main");
    try expect_completion_str(&reg, "1");
    try reg.run_module_register("main");
    try std.testing.expect(reg.completion().is(.undef));
    try reg.run_module_register("probe");
    try expect_completion_str(&reg, "1");
}

const FailingCacheModules = struct {
    fn resolve(ctx: *anyopaque, spec: []const u8, referrer: []const u8) ?module.Resolved {
        _ = ctx;
        _ = referrer;
        if (std.mem.eql(u8, spec, "counter")) {
            return .{ .key = spec, .source = "export var runs = 0; runs = runs + 1;" };
        }
        if (std.mem.eql(u8, spec, "main")) {
            return .{ .key = spec, .source = "import { runs } from 'counter'; String(runs)" };
        }
        return null;
    }
};

test "module cache: failing run clears cached records before the next run" {
    const ta = std.testing.allocator;
    var ctx: u8 = 0;
    var stk = try Engine.init(ta);
    defer stk.deinit();
    try register_std(&stk);
    stk.set_module_resolver(FailingCacheModules.resolve, @ptrCast(&ctx));
    try stk.run_module("main");
    try expect_completion_str(&stk, "1");
    try std.testing.expectError(error.ModuleResolution, stk.run_module("ghost"));
    try stk.run_module("main");
    try expect_completion_str(&stk, "1");
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(FailingCacheModules.resolve, @ptrCast(&ctx));
    try reg.run_module_register("main");
    try expect_completion_str(&reg, "1");
    try std.testing.expectError(error.ModuleResolution, reg.run_module_register("ghost"));
    try reg.run_module_register("main");
    try expect_completion_str(&reg, "1");
}

fn run_module_backend(eng: *Engine, key: []const u8) RunError!void {
    return if (build_options.register_vm) eng.run_module_register(key) else eng.run_module(key);
}

const ReloadModules = struct {
    source: []const u8,

    fn resolve(ctx: *anyopaque, spec: []const u8, referrer: []const u8) ?module.Resolved {
        _ = referrer;
        const self: *ReloadModules = @ptrCast(@alignCast(ctx));
        if (std.mem.eql(u8, spec, "app")) return .{ .key = spec, .source = self.source };
        return null;
    }
};

test "module cache: invalidation forces the graph to re-evaluate" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "counter", "export var runs = 0; runs = runs + 1; String(runs)" },
    } };
    var stk = try Engine.init(ta);
    defer stk.deinit();
    try register_std(&stk);
    stk.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try stk.run_module("counter");
    try expect_completion_str(&stk, "1");
    // An uninvalidated second run short-circuits to undefined; invalidation
    // makes the module re-evaluate from scratch and read 1 again.
    stk.invalidate_modules();
    try stk.run_module("counter");
    try expect_completion_str(&stk, "1");
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(TestModules.resolve, @ptrCast(&tm));
    try reg.run_module_register("counter");
    try expect_completion_str(&reg, "1");
    reg.invalidate_modules();
    try reg.run_module_register("counter");
    try expect_completion_str(&reg, "1");
}

test "module cache: a held export survives invalidation while a fresh fetch reads new code" {
    const ta = std.testing.allocator;
    var rm = ReloadModules{ .source = "export function label() { return 'v1'; }" };
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    eng.set_module_resolver(ReloadModules.resolve, @ptrCast(&rm));
    try run_module_backend(&eng, "app");

    const old = eng.module_export("app", "label").?;
    defer eng.release(old);
    try expect_call_str(&eng, old, "v1");

    rm.source = "export function label() { return 'v2'; }";
    eng.invalidate_modules();
    try run_module_backend(&eng, "app");

    // The held handler keeps running the code it was compiled from; only a
    // fresh fetch reads the reloaded graph's binding.
    try expect_call_str(&eng, old, "v1");
    const new = eng.module_export("app", "label").?;
    defer eng.release(new);
    try expect_call_str(&eng, new, "v2");
}

fn expect_call_str(eng: *Engine, callee: Value, want: []const u8) !void {
    const r = try eng.call(callee, &.{});
    defer eng.release(r);
    try std.testing.expectEqualStrings(want, r.as(value.String).bytes);
}

test "module cache: a global survives invalidation across reruns" {
    const ta = std.testing.allocator;
    var rm = ReloadModules{ .source = "state.count = state.count + 1; String(state.count)" };
    var stk = try Engine.init(ta);
    defer stk.deinit();
    try register_std(&stk);
    stk.set_module_resolver(ReloadModules.resolve, @ptrCast(&rm));
    const stk_state = try stk.make_object();
    try stk.set_property(stk_state, "count", Value.num(0));
    try stk.define_global("state", stk_state);
    try stk.run_module("app");
    try expect_completion_str(&stk, "1");
    stk.invalidate_modules();
    try stk.run_module("app");
    try expect_completion_str(&stk, "2");

    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    reg.set_module_resolver(ReloadModules.resolve, @ptrCast(&rm));
    const reg_state = try reg.make_object();
    try reg.set_property(reg_state, "count", Value.num(0));
    try reg.define_global("state", reg_state);
    try reg.run_module_register("app");
    try expect_completion_str(&reg, "1");
    reg.invalidate_modules();
    try reg.run_module_register("app");
    try expect_completion_str(&reg, "2");
}

test "an object takes keys past the old 1,024 cap (dictionary mode), bounded only by the budget" {
    const ta = std.testing.allocator;
    const src = "var o = {}; var i = 0; var caught = 'none';" ++
        " try { while (i < 3000) { o['k' + i] = i; i = i + 1; } }" ++
        " catch (e) { caught = e.name + ':' + i; }" ++
        " caught + ':' + String(o.k1023) + ':' + String(o.k2999) + ':' + Object.keys(o).length";
    try expect_str_method(ta, src, "none:1023:2999:3000");
}

test "argument overflow throws one RangeError shape on every call path" {
    const ta = std.testing.allocator;
    const src = "function f() { return arguments.length; }" ++
        " var a = []; var i = 0; while (i < 65) { a[i] = i; i = i + 1; }" ++
        " var full = f.apply(null, a.slice(0, 64));" ++
        " var r1 = ''; try { f.apply(null, a); } catch (e) { r1 = e.name; }" ++
        " var r2 = ''; try { f(...a); } catch (e) { r2 = e.name; }" ++
        " var g = f.bind(null, 1, 2);" ++
        " var r3 = ''; try { g.apply(null, a.slice(0, 63)); } catch (e) { r3 = e.name; }" ++
        " String(full) + ' ' + r1 + ' ' + r2 + ' ' + r3";
    try expect_str_method(ta, src, "64 RangeError RangeError RangeError");
}

test "app-scale recursion and dense sources fit inside the caps" {
    const ta = std.testing.allocator;
    try expect_str_method(
        ta,
        "function r(n) { if (n === 0) return 0; return r(n - 1) + 1; } String(r(250))",
        "250",
    );
    var src: std.ArrayList(u8) = .empty;
    defer src.deinit(ta);
    try src.appendSlice(ta, "var a = 0;");
    for (0..5000) |_| try src.appendSlice(ta, "a = a + 1;");
    try src.appendSlice(ta, "String(a)");
    try expect_str_method(ta, src.items, "5000");
}

test "an uncaught error names its type and message in the diagnostic" {
    const ta = std.testing.allocator;
    var oracle = try Engine.init(ta);
    defer oracle.deinit();
    try register_std(&oracle);
    try std.testing.expectError(error.Thrown, oracle.run_script("throw new TypeError('bad')"));
    try std.testing.expectEqualStrings("TypeError: bad", oracle.err_message.?);
    var reg = try Engine.init(ta);
    defer reg.deinit();
    try register_std(&reg);
    try std.testing.expectError(error.Thrown, reg.run_register("throw new TypeError('bad')"));
    try std.testing.expectEqualStrings("TypeError: bad", reg.err_message.?);
}

fn call_test_engine(ta: std.mem.Allocator, tm: *TestModules) !Engine {
    var eng = try Engine.init(ta);
    errdefer eng.deinit();
    try register_std(&eng);
    eng.set_module_resolver(TestModules.resolve, @ptrCast(tm));
    try if (build_options.register_vm) eng.run_module_register("app") else eng.run_module("app");
    return eng;
}

test "call invokes a stored module export with arguments" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "export function add(a, b) { return a + b; }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const add = eng.module_export("app", "add").?;
    defer eng.release(add);
    const r = try eng.call(add, &.{ Value.num(2), Value.num(3) });
    defer eng.release(r);
    try std.testing.expectEqual(@as(f64, 5), r.as_number());
    try std.testing.expect(eng.module_export("app", "ghost") == null);
    try std.testing.expect(eng.module_export("nope", "add") == null);
}

test "call reports a thrown handler and names the failure" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "export function boom() { throw new RangeError('boom'); }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const boom = eng.module_export("app", "boom").?;
    defer eng.release(boom);
    try std.testing.expectError(error.Thrown, eng.call(boom, &.{}));
    try std.testing.expect(std.mem.indexOf(u8, eng.err_message.?, "RangeError: boom") != null);
}

test "call gives every dispatch a fresh budget" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "export function spin() { while (true) {} }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    eng.budget = 200_000;
    const spin = eng.module_export("app", "spin").?;
    defer eng.release(spin);
    try std.testing.expectError(error.FuelExhausted, eng.call(spin, &.{}));
    try std.testing.expectError(error.FuelExhausted, eng.call(spin, &.{}));
}

test "call preflights pending jobs" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "export function f() { return 1; } Promise.resolve(1).then(f);" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const f = eng.module_export("app", "f").?;
    defer eng.release(f);
    try std.testing.expectError(error.PendingJobs, eng.call(f, &.{}));
    try eng.run_pending_jobs();
    const r = try eng.call(f, &.{});
    defer eng.release(r);
    try std.testing.expectEqual(@as(f64, 1), r.as_number());
}

test "module_export re-reads the live binding per fetch" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "export let n = 1; export function bump() { n = n + 1; }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const bump = eng.module_export("app", "bump").?;
    defer eng.release(bump);
    const before = eng.module_export("app", "n").?;
    defer eng.release(before);
    try std.testing.expectEqual(@as(f64, 1), before.as_number());
    eng.release(try eng.call(bump, &.{}));
    const after = eng.module_export("app", "n").?;
    defer eng.release(after);
    try std.testing.expectEqual(@as(f64, 2), after.as_number());
}

test "state persists across calls like a frame loop" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "var count = 0;" ++
            " export function increment() { count = count + 1; }" ++
            " export function label() { return 'Count: ' + count; }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const inc = eng.module_export("app", "increment").?;
    defer eng.release(inc);
    const label = eng.module_export("app", "label").?;
    defer eng.release(label);
    eng.release(try eng.call(inc, &.{}));
    eng.release(try eng.call(inc, &.{}));
    const r = try eng.call(label, &.{});
    defer eng.release(r);
    try std.testing.expectEqualStrings("Count: 2", r.as(value.String).bytes);
}

test "call rejects generator and async callees" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "export function* g() { yield 1; }" ++
            " export async function a() { return 1; }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const g = eng.module_export("app", "g").?;
    defer eng.release(g);
    const a = eng.module_export("app", "a").?;
    defer eng.release(a);
    try std.testing.expectError(error.NotCallable, eng.call(g, &.{}));
    try std.testing.expectError(error.NotCallable, eng.call(a, &.{}));
}

test "call keeps the tick arena flat across a frame loop" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "var n = 0;" ++
            " export function label() { n = n + 1; return 'tick ' + n; }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const label = eng.module_export("app", "label").?;
    defer eng.release(label);
    eng.release(try eng.call(label, &.{}));
    const first = eng.scratch_used;
    for (0..200) |_| eng.release(try eng.call(label, &.{}));
    try std.testing.expect(eng.scratch_used <= first + 64);
}

test "call bounds its argument count as a real check" {
    const ta = std.testing.allocator;
    var tm = TestModules{ .sources = &.{
        .{ "app", "export function f() { return arguments.length; }" },
    } };
    var eng = try call_test_engine(ta, &tm);
    defer eng.deinit();
    const f = eng.module_export("app", "f").?;
    defer eng.release(f);
    const big: [limits.call_args_max + 1]Value = @splat(Value.num(1));
    try std.testing.expectError(error.TooManyArgs, eng.call(f, &big));
    const ok = try eng.call(f, big[0..limits.call_args_max]);
    defer eng.release(ok);
    try std.testing.expectEqual(@as(f64, limits.call_args_max), ok.as_number());
}

fn native_marshal_throw(ctx: *anyopaque, this: Value, args: []const Value) Value {
    _ = this;
    _ = args;
    const h: *@import("host.zig").Host = @ptrCast(@alignCast(ctx));
    h.throw_error(.type_error, "from a native");
    return Value.undef;
}

test "marshaling round-trips objects, strings, and arrays" {
    const facade = @import("root.zig");
    const ta = std.testing.allocator;
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    const obj = try eng.make_object();
    defer eng.release(obj);
    try eng.set_property(obj, "n", Value.num(42));
    try eng.set_property(obj, "s", try eng.make_string("hi"));
    try eng.set_property(obj, "a", try eng.make_array(&.{ Value.num(1), Value.num(2) }));
    try std.testing.expectEqual(@as(f64, 42), eng.get_property(obj, "n").?.as_number());
    try std.testing.expectEqualStrings("hi", facade.string_bytes(eng.get_property(obj, "s").?).?);
    const a = eng.get_property(obj, "a").?;
    try std.testing.expectEqual(@as(u32, 2), facade.array_len(a).?);
    try std.testing.expectEqual(@as(f64, 2), facade.array_at(a, 1).?.as_number());
}

test "a held property outlives its slot being overwritten" {
    const facade = @import("root.zig");
    const ta = std.testing.allocator;
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    const obj = try eng.make_object();
    defer eng.release(obj);
    try eng.set_property(obj, "k", try eng.make_string("first"));
    const held = eng.get_property(obj, "k").?;
    facade.hold(held);
    try eng.set_property(obj, "k", try eng.make_string("second"));
    try std.testing.expectEqualStrings("first", facade.string_bytes(held).?);
    eng.release(held);
    const after = eng.get_property(obj, "k").?;
    try std.testing.expectEqualStrings("second", facade.string_bytes(after).?);
}

test "marshaling error paths keep the caller's ownership" {
    const facade = @import("root.zig");
    const ta = std.testing.allocator;
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    const orphan = try eng.make_string("orphan");
    try std.testing.expectError(error.TypeError, eng.set_property(Value.num(1), "k", orphan));
    eng.release(orphan);
    try std.testing.expect(eng.get_property(Value.undef, "k") == null);
    const a = try eng.make_array(&.{Value.num(0)});
    defer eng.release(a);
    try std.testing.expect(facade.array_at(a, 5) == null);
    try std.testing.expect(facade.array_len(Value.num(3)) == null);
}

test "an object set as a global reads back a script mutation" {
    const ta = std.testing.allocator;
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    const state = try eng.make_object();
    try eng.set_property(state, "count", Value.num(0));
    try eng.define_global("state", state); // the ref transfers to the global
    try eng.run("state.count = state.count + 5;");
    try std.testing.expectEqual(@as(f64, 5), eng.get_property(state, "count").?.as_number());
}

test "make_array dups its inputs and admits app-scale lengths" {
    const facade = @import("root.zig");
    const ta = std.testing.allocator;
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    const s0 = try eng.make_string("a");
    const s1 = try eng.make_string("b");
    const a = try eng.make_array(&.{ s0, s1 });
    defer eng.release(a);
    eng.release(s0);
    eng.release(s1);
    try std.testing.expectEqualStrings("a", facade.string_bytes(facade.array_at(a, 0).?).?);
    var many: [65]Value = undefined;
    for (&many, 0..) |*slot, i| slot.* = Value.num(@floatFromInt(i));
    const big = try eng.make_array(&many);
    defer eng.release(big);
    try std.testing.expectEqual(@as(u32, 65), facade.array_len(big).?);
    const over = try ta.alloc(Value, limits.array_len_max + 1);
    defer ta.free(over);
    @memset(over, Value.num(0));
    try std.testing.expectError(error.TooManyElements, eng.make_array(over));
}

test "a native throws a catchable error through the facade" {
    const ta = std.testing.allocator;
    var eng = try Engine.init(ta);
    defer eng.deinit();
    try register_std(&eng);
    try eng.define_native("boom", &native_marshal_throw);
    try eng.run("var s = 'no'; try { boom(); } catch (e) { s = e.name; } s");
    try std.testing.expectEqualStrings("TypeError", eng.completion().as(value.String).bytes);
}

// Runs `src` (then its jobs) on both backends and checks the console lines.
fn expect_logged(ta: std.mem.Allocator, src: []const u8, want: []const []const u8) !void {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            if (reg) try e.run_register(src) else try e.run_script(src);
            try e.run_pending_jobs();
            std.testing.expectEqual(want.len, e.console.items.len) catch |err| {
                std.debug.print("console length on ({s}): {s}\n", .{ if (reg) "register" else "stack", src });
                return err;
            };
            for (want, e.console.items) |w, g| std.testing.expectEqualStrings(w, g) catch |err| {
                std.debug.print("console on ({s}): {s}\n", .{ if (reg) "register" else "stack", src });
                return err;
            };
        }
    }
}

// The shared prologue of the callback cases: `t(name, fn)` logs "name ok" only when fn throws the
// very object `boom` throws, and `f` is the throwing callback.
const callback_prologue =
    \\var E = new Error('boom');
    \\function f() { throw E; }
    \\function t(name, fn) { try { fn(); console.log(name + ' no throw'); } catch (e) { console.log(name + (e === E ? ' ok' : ' other')); } }
    \\
;

test "a throw out of a callback reaches the script's catch with its value, from every built-in that calls back" {
    const ta = std.testing.allocator;
    const cases = [_]struct { name: []const u8, call: []const u8 }{
        .{ .name = "apply", .call = "f.apply(null, [])" },
        .{ .name = "call", .call = "f.call(null)" },
        .{ .name = "apply.call", .call = "Function.prototype.apply.call(f, null, [])" },
        .{ .name = "bind", .call = "f.bind(null)()" },
        .{ .name = "Reflect.apply", .call = "Reflect.apply(f, null, [])" },
        .{ .name = "forEach", .call = "[1].forEach(f)" },
        .{ .name = "map", .call = "[1].map(f)" },
        .{ .name = "filter", .call = "[1].filter(f)" },
        .{ .name = "reduce", .call = "[1, 2].reduce(f)" },
        .{ .name = "reduceRight", .call = "[1, 2].reduceRight(f)" },
        .{ .name = "some", .call = "[1].some(f)" },
        .{ .name = "every", .call = "[1].every(f)" },
        .{ .name = "find", .call = "[1].find(f)" },
        .{ .name = "findIndex", .call = "[1].findIndex(f)" },
        .{ .name = "findLast", .call = "[1].findLast(f)" },
        .{ .name = "findLastIndex", .call = "[1].findLastIndex(f)" },
        .{ .name = "flatMap", .call = "[1].flatMap(f)" },
        .{ .name = "sort", .call = "[2, 1].sort(f)" },
        .{ .name = "Array.from", .call = "Array.from([1], f)" },
        .{ .name = "Map.forEach", .call = "new Map([[1, 1]]).forEach(f)" },
        .{ .name = "Set.forEach", .call = "new Set([1]).forEach(f)" },
        .{ .name = "replace", .call = "'a'.replace(/a/, f)" },
        .{ .name = "replace(str, fn)", .call = "'a'.replace('a', f)" },
        .{ .name = "replaceAll(str, fn)", .call = "'aa'.replaceAll('a', f)" },
        .{ .name = "JSON.parse reviver", .call = "JSON.parse('[1]', f)" },
        .{ .name = "JSON.stringify replacer", .call = "JSON.stringify([1], f)" },
        .{ .name = "toJSON", .call = "JSON.stringify([{ toJSON: f }])" },
        .{ .name = "getter", .call = "Object.defineProperty({}, 'x', { get: f }).x" },
        .{ .name = "valueOf", .call = "({ valueOf: f }) + 1" },
        .{ .name = "nested", .call = "[1].forEach(function () { [2].map(f); })" },
    };
    inline for (cases) |c| {
        const src = callback_prologue ++ "t('" ++ c.name ++ "', function () { " ++ c.call ++ "; });";
        try expect_logged(ta, src, &.{c.name ++ " ok"});
    }
}

test "a callback's runtime fault is the TypeError a script catches, and a callback's own catch keeps it" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var r = [];
        \\try { [1].forEach(function () { null.x; }); } catch (e) { r.push(e instanceof TypeError); }
        \\try { (function () { undefined(); }).apply(null, []); } catch (e) { r.push(e instanceof TypeError); }
        \\r.push([1, 2].map(function (x) { try { throw x; } catch (e) { return e * 10; } }).join(','));
        \\var after = 0; try { [1].forEach(function () { throw 1; }); } catch (e) {} [1, 2].forEach(function (x) { after += x; });
        \\r.push(after);
        \\console.log(r.join(' '));
    , &.{"true true 10,20 3"});
}

test "a throw in a promise reaction or executor rejects its promise with the value" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var E = new Error('boom');
        \\Promise.resolve(1).then(function () { throw E; }).then(function () { console.log('no'); }, function (e) { console.log('then', e === E); });
        \\new Promise(function () { throw E; }).catch(function (e) { console.log('executor', e === E); });
        \\Promise.reject(1).catch(function () { null.x; }).catch(function (e) { console.log('catch', e instanceof TypeError); });
    , &.{ "executor true", "then true", "catch true" }); // the spec's microtask order
}

test "an async or generator callback starts as a script call would start it" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var ran = [];
        \\[1, 2].forEach(async function (x) { ran.push(x); });
        \\var ps = [3].map(async function (x) { return x * 2; });
        \\ps[0].then(function (v) { console.log('async map', v); });
        \\[1].forEach(async function () { throw new Error('later'); });
        \\var gens = [1].map(function* (x) { yield x + 1; });
        \\console.log('gen', gens[0].next().value);
        \\(async function () { return 5; }).call(null).then(function (v) { console.log('call', v); });
        \\console.log('ran', ran.join(','));
    , &.{ "gen 2", "ran 1,2", "async map 6", "call 5" });
}

test "an iterator closed by a throw keeps the first throw, and its return() runs clean" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var closed = 0;
        \\function it(ret) { var o = {}; o[Symbol.iterator] = function () { return { next: function () { return { value: 1, done: false }; }, return: ret }; }; return o; }
        \\try { Array.from(it(function () { closed++; throw new Error('second'); }), function () { throw new Error('first'); }); } catch (e) { console.log(e.message, closed); }
        \\try { Array.from(it(function () { closed++; try { [1].map(function (x) { return x; }); } catch (e) { console.log('leaked', e.message); } return {}; }), function () { throw new Error('again'); }); } catch (e) { console.log(e.message, closed); }
    , &.{ "first 1", "again 2" });
}

test "a thrown undefined is a throw like any other, through every native boundary" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function f() { throw undefined; }
        \\var r = [];
        \\function t(n, fn) { try { fn(); r.push(n + ':no'); } catch (e) { r.push(n + ':' + (e === undefined)); } }
        \\t('plain', function () { throw undefined; });
        \\t('fn', function () { f(); });
        \\t('valueOf', function () { ({ valueOf: f }) + 1; });
        \\t('getter', function () { Object.defineProperty({}, 'x', { get: f }).x; });
        \\t('forEach', function () { [1].forEach(f); });
        \\t('call', function () { f.call(null); });
        \\t('apply', function () { f.apply(null, []); });
        \\t('Reflect.apply', function () { Reflect.apply(f, null, []); });
        \\t('bind', function () { f.bind(null)(); });
        \\t('gen.throw', function () { var g = (function* () { yield 1; })(); g.next(); g.throw(undefined); });
        \\t('replace', function () { 'a'.replace('a', f); });
        \\t('replaceAll', function () { 'aa'.replaceAll('a', f); });
        \\t('reviver', function () { JSON.parse('[1]', f); });
        \\t('replacer', function () { JSON.stringify([1], f); });
        \\t('toJSON', function () { JSON.stringify([{ toJSON: f }]); });
        \\console.log(r.join(' '));
        \\new Promise(f).then(null, function (e) { console.log('executor', e === undefined); });
        \\Promise.resolve().then(f).then(null, function (e) { console.log('then', e === undefined); });
    , &.{ "plain:true fn:true valueOf:true getter:true forEach:true call:true apply:true Reflect.apply:true bind:true gen.throw:true replace:true replaceAll:true reviver:true replacer:true toJSON:true", "executor true", "then true" });
}

test "apply and Reflect.apply spread an arguments object or any array-like, as CreateListFromArrayLike" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function g() { return arguments.length + ':' + Array.prototype.slice.call(arguments).join(','); }
        \\function fwd() { return g.apply(null, arguments); }
        \\function rfwd() { return Reflect.apply(g, null, arguments); }
        \\console.log(fwd(1, 2, 3), rfwd('a'), fwd());
        \\console.log(g.apply(null, { length: 3, 0: 'x', 2: 'z' }), g.apply(null, { length: '2', 0: 1, 1: 2 }), g.apply(null, {}));
        \\console.log(g.apply(null, null), g.apply(null), g.apply(null, [1, 2]));
        \\var E = new Error('len');
        \\try { g.apply(null, { get length() { throw E; } }); } catch (e) { console.log('length getter', e === E); }
        \\try { g.apply(null, { length: 2, 0: {}, get 1() { throw E; } }); } catch (e) { console.log('index getter', e === E); }
        \\try { g.apply(null, 5); } catch (e) { console.log('primitive', e instanceof TypeError); }
        \\try { Reflect.apply(g, null); } catch (e) { console.log('missing list', e instanceof TypeError); }
        \\try { g.apply(null, { length: 100000 }); } catch (e) { console.log('too many', e instanceof RangeError); }
    , &.{ "3:1,2,3 1:a 0:", "3:x,,z 2:1,2 0:", "0: 0: 2:1,2", "length getter true", "index getter true", "primitive true", "missing list true", "too many true" });
}

test "a break, continue or return leaving a for-of closes its iterator, and a throwing return() is what the loop throws" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var log = [], E = new Error('ret'), O = new Error('orig');
        \\function mk(name, n, ret) { var i = 0; var it = { next: function () { i = i + 1; return { value: i, done: i > n }; }, return: ret || function () { log.push(name); return {}; } }; var o = {}; o[Symbol.iterator] = function () { return it; }; return o; }
        \\function thrower() { throw E; }
        \\for (var a of mk('done', 2)) {} for (var a of mk('cont', 3)) { continue; } L: for (var a of mk('self', 2)) { continue L; }
        \\for (var a of mk('sw', 2)) { switch (a) { case 1: break; } } for (var a of mk('wh', 2)) { while (true) break; }
        \\log.push('|'); for (var a of mk('outer', 2)) { for (var b of mk('inner', 2)) { break; } }
        \\log.push('|'); O1: for (var a of mk('o', 2)) { for (var b of mk('i', 2)) { break O1; } }
        \\log.push('|'); O2: for (var a of mk('oc', 2)) { for (var b of mk('ic', 2)) { continue O2; } }
        \\function f() { try { for (var a of mk('t', 2)) { try { for (var b of mk('u', 2)) { return 1; } } finally { log.push('fin'); } } } finally { log.push('fin2'); } }
        \\log.push('|'); f(); for (var a of [1, 2]) { break; } for (var c of 'ab') { break; }
        \\function* h() { for (var x of mk('gen', 3)) { yield x; return 9; } }
        \\log.push('|'); var hi = h(); hi.next(); hi.next();
        \\var fy = (function* () { for (var x of mk('fy', 2)) { try {} finally { yield* ['p']; } } })(); var fs, fo = []; while (!(fs = fy.next()).done) fo.push(fs.value);
        \\log.push(fo.join());
        \\console.log(log.join(' '));
        \\var r = [];
        \\try { for (var x of mk('', 3, thrower)) { break; } r.push('no'); } catch (e) { r.push('break:' + (e === E)); }
        \\function g() { for (var x of mk('', 3, thrower)) { return 1; } }
        \\try { g(); r.push('no'); } catch (e) { r.push('return:' + (e === E)); }
        \\try { M: for (var y of [1]) { for (var x of mk('', 3, thrower)) { continue M; } } r.push('no'); } catch (e) { r.push('continue:' + (e === E)); }
        \\try { for (var x of mk('', 3, thrower)) { throw O; } } catch (e) { r.push('abrupt:' + (e === O)); }
        \\try { for (var x of mk('', 3, function () { return 1; })) { break; } r.push('no'); } catch (e) { r.push('primitive:' + (e instanceof TypeError)); }
        \\try { for (var x of mk('', 3, thrower)) { try { break; } catch (e) { r.push('inner catch'); } } } catch (e) { r.push('outer catch:' + (e === E)); }
        \\console.log(r.join(' '));
    , &.{
        "| inner inner | i o | ic ic | u fin t fin2 | gen p,p", // a break inside a finally's yield* closes no outer for-of
        "break:true return:true continue:true abrupt:true primitive:true outer catch:true",
    });
}

test "an arrow's this is the this of the function that made it, whatever the call passes, and an arrow is no constructor" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var o = { v: 1, m: function () { return [1, 2].map((x) => this.v + x).join(); } };
        \\console.log(o.m());
        \\var p = { v: 'p', m: function () { var f = () => () => this.v; return f()(); } };
        \\console.log(p.m());
        \\var q = { v: 'q', m: function () { var f = () => this.v; return f.call({ v: 'c' }) + f.apply({ v: 'a' }) + f.bind({ v: 'b' })() + Reflect.apply(f, { v: 'r' }, []); } };
        \\console.log(q.m());
        \\function C() { this.n = 5; this.get = () => this.n; }
        \\var c = new C(); var g = c.get; console.log(g(), ({ g: c.get }).g());
        \\class A { constructor() { this.x = 'ax'; } }
        \\class B extends A { constructor() { var early = () => this; super(); this.f = () => this.x; this.same = early() === this; } }
        \\var b = new B(); console.log(b.f(), b.same);
        \\class M { constructor() { this.k = 'm'; } run() { return [0].map(() => this.k)[0]; } }
        \\console.log(new M().run(), (() => this)() === undefined);
        \\try { new (() => 1)(); console.log('constructed'); } catch (e) { console.log('new', e instanceof TypeError); }
        \\try { Reflect.construct(() => 1, []); console.log('constructed'); } catch (e) { console.log('Reflect.construct', e instanceof TypeError); }
        \\try { class X extends (() => 1) {} console.log('extended'); } catch (e) { console.log('extends', e instanceof TypeError); }
        \\var cyc = { v: 'cyc' }; cyc.f = function () { return () => this.v; }.call(cyc); cyc = null;
    , &.{ "2,3", "p", "qqqq", "5 5", "ax true", "m true", "new true", "Reflect.construct true", "extends true" });
}

test "a static field's initializer runs with the class as this, and an arrow in it keeps that this" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\class C { static f = () => this; static self = this; static n = 2; static m = C.n + 1; }
        \\console.log(C.f() === C, C.self === C, C.m, C.f.call(1) === C);
        \\var K = class { static g = () => this; }; console.log(K.g() === K);
    , &.{ "true true 3 true", "true" });
}

test "arguments in a class field initializer is a SyntaxError, but a function or method inside one has its own" {
    const ta = std.testing.allocator;
    const bad = [_][]const u8{
        "class A { static x = arguments; }",
        "class A { y = arguments; }",
        "class A { static x = () => arguments; }",
        "class A { static x = [1, () => (0, arguments)]; }",
    };
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            for (bad) |src| {
                var e = try Engine.init(ta);
                defer e.deinit();
                try register_std(&e);
                const r = if (reg) e.run_register(src) else e.run_script(src);
                std.testing.expectError(error.ArgumentsInClassField, r) catch |err| {
                    std.debug.print("accepted: {s}\n", .{src});
                    return err;
                };
            }
        }
    }
    try expect_logged(ta,
        \\class A { static x = function () { return arguments.length; }; y = { m() { return arguments.length; } }; static z = (function () { return () => arguments.length; })(1, 2); }
        \\function f() { return arguments.length; }
        \\console.log(A.x(1, 2, 3), new A().y.m(1), A.z(), f(1, 2));
    , &.{"3 1 2 2"});
}

test "an arrow called before super() in a derived constructor is the this TDZ ReferenceError, and sees the instance after" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\class A { constructor() { this.x = 'ax'; } }
        \\class D extends A { constructor() { var g = () => this; try { g(); console.log('D no throw'); } catch (e) { console.log('D tdz', e instanceof ReferenceError); } super(); console.log('D after', g() === this, g().x); } }
        \\new D();
        \\class N extends A { constructor() { var outer = () => () => this.x; var inner = outer(); try { inner(); console.log('N no throw'); } catch (e) { console.log('N tdz', e instanceof ReferenceError); } super(); console.log('N after', inner(), outer()()); } }
        \\new N();
        \\class K extends A { constructor() { var early = () => this; super(); this.f = () => this.x; this.same = early() === this; } }
        \\var k = new K(); console.log('K', k.f(), k.same);
        \\class R extends A { constructor() { var g = () => this; super(); return { r: g() === this }; } }
        \\console.log('R', new R().r);
        \\class P { constructor() { this.v = 'p'; } }
        \\class Q extends P { constructor() { super(); var h = () => this.v; this.h = h; } }
        \\console.log('Q', new Q().h());
    , &.{ "D tdz true", "D after true ax", "N tdz true", "N after ax ax", "K ax true", "R true", "Q p" });
}

test "a throw out of a for-of body or binding closes the iterator and keeps the body's throw" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var log = [], E = new Error('body'), R = new Error('ret');
        \\function mk(name, ret) { var i = 0; var it = { next: function () { i = i + 1; return { value: i, done: i > 3 }; }, return: ret || function () { log.push('close ' + name); return {}; } }; var o = {}; o[Symbol.iterator] = function () { return it; }; return o; }
        \\try { for (var x of mk('a')) { throw E; } } catch (e) { log.push('caught ' + (e === E)); }
        \\try { for (var x of mk('b', function () { log.push('close b throws'); throw R; })) { throw E; } } catch (e) { log.push('kept body error ' + (e === E)); }
        \\try { for (var x of mk('c', function () { return 1; })) { throw E; } } catch (e) { log.push('non-object ignored ' + (e === E)); }
        \\try { for (var [p, q] of mk('d')) { } } catch (e) { log.push('destructure ' + (e instanceof TypeError)); }
        \\for (var x of mk('e')) { try { throw E; } catch (e) { } } log.push('inner catch no close');
        \\var cleaned = 0; function* g() { var i = 0; while (true) { i = i + 1; yield i; } }
        \\var gi = g(); try { for (var v of gi) { if (v === 2) throw E; } } catch (e) { } log.push('gen done ' + gi.next().done);
        \\try { for (var x of mk('f')) { for (var y of mk('g')) { throw E; } } } catch (e) { log.push('nested ' + (e === E)); }
        \\console.log(log.join(' | '));
        \\function* yields() { for (var x of [1, 2]) { yield x; } for (var [d = yield 'd'] of [[]]) {} } var ys = []; for (var y of yields()) ys.push(y); console.log(ys.join());
    , &.{ "close a | caught true | close b throws | kept body error true | non-object ignored true | close d | destructure true | inner catch no close | gen done true | close g | close f | nested true", "1,2,d" });
}

test "JSON.stringify runs toJSON, a function or array replacer and getters, and a cycle is a TypeError" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\console.log(JSON.stringify(new Date(0)), JSON.stringify({ d: new Date(0), m: new Map(), u: undefined, f: function () {}, a: [undefined, function () {}, NaN] }));
        \\var o = {}; Object.defineProperty(o, 'g', { get: function () { return 7; }, enumerable: true }); console.log(JSON.stringify(o));
        \\console.log(JSON.stringify({ t: { toJSON: function (k) { return 'k=' + k; } } }), JSON.stringify([{ toJSON: function (k) { return k; } }]));
        \\var seen = []; console.log(JSON.stringify({ a: 1, b: { c: 2 } }, function (k, v) { seen.push(k); return k === 'c' ? undefined : v; }), seen.join('|'));
        \\console.log(JSON.stringify({ a: 1, b: 2, 3: 3 }, ['b', 3, 'b']), JSON.stringify(1, function () { return undefined; }));
        \\console.log(JSON.stringify({ 1: 1, b: 2 }, [new Number(1), new String('b'), new String('1'), {}]));
        \\var n = new Number(3); n.valueOf = function () { return 4; }; var t = new String('s'); t.toString = function () { return 'u'; };
        \\console.log(JSON.stringify([new String('s'), new Number(3), new Boolean(false), n, t, { b: new Boolean(true) }]), JSON.stringify(new String('top')));
        \\var NE = new Error('vo'); var bad = new Number(1); bad.valueOf = function () { throw NE; }; try { JSON.stringify([bad]); } catch (e) { console.log('unbox throw', e === NE); }
        \\console.log(JSON.stringify({ a: [1, { b: 2 }], e: {}, l: [] }, null, 2));
        \\var c = {}; c.c = c; try { JSON.stringify(c); } catch (e) { console.log(e instanceof TypeError); }
        \\var E = new Error('x'); try { JSON.stringify({ toJSON: function () { throw E; } }); } catch (e) { console.log(e === E); }
        \\console.log(JSON.stringify([c.d, 'q"\n']), JSON.stringify(undefined), JSON.stringify(function () {}));
        \\var src = '{"id":1,"tags":["x","y"],"ok":true,"n":null,"f":-1.5}'; console.log(JSON.stringify(JSON.parse(src)) === src, JSON.stringify({ k: 1 }, null, '\t') === '{\n\t"k": 1\n}', JSON.stringify({ k: 1 }, null, 0));
    , &.{
        "\"1970-01-01T00:00:00.000Z\" {\"d\":\"1970-01-01T00:00:00.000Z\",\"m\":{},\"a\":[null,null,null]}",
        "{\"g\":7}",
        "{\"t\":\"k=t\"} [\"0\"]",
        "{\"a\":1,\"b\":{}} |a|b|c",
        "{\"b\":2,\"3\":3} undefined", // an array replacer's order
        "{\"1\":1,\"b\":2}", // a String or Number object in it is its string, once; another object is skipped
        "[\"s\",3,false,4,\"u\",{\"b\":true}] \"top\"", // a boxed primitive is written as its primitive
        "unbox throw true",
        "{\n  \"a\": [\n    1,\n    {\n      \"b\": 2\n    }\n  ],\n  \"e\": {},\n  \"l\": []\n}",
        "true",
        "true",
        "[null,\"q\\\"\\n\"] undefined undefined",
        "true true {\"k\":1}",
    });
}

test "JSON.stringify shows enumerable own keys only, never an internal slot, and nesting past its cap is a RangeError" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var d = new Date(0); Object.defineProperty(d, 'toJSON', { value: null, enumerable: false }); d.x = 1; console.log(JSON.stringify(d));
        \\var o = Object.create({ inherited: 1 }); o.own = 2; Object.defineProperty(o, 'hidden', { value: 3, enumerable: false }); console.log(JSON.stringify(o));
        \\var a = []; for (var i = 0; i < 600; i++) a = [a]; try { JSON.stringify(a); console.log('no throw'); } catch (e) { console.log(e instanceof RangeError); }
        \\var b = []; for (var j = 0; j < 10; j++) b = [b]; console.log(JSON.stringify(b).length);
    , &.{ "{\"x\":1}", "{\"own\":2}", "true", "22" });
}

test "a throw from toJSON, a replacer or a reviver stops the walk: no later callback runs" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var E = new Error('stop'), n = 0, r = [];
        \\function t(name, fn) { n = 0; try { fn(); r.push(name + ':no'); } catch (e) { r.push(name + ':' + (e === E) + n); } }
        \\t('toJSON', function () { JSON.stringify([{ toJSON: function () { n++; throw E; } }, { toJSON: function () { n++; return 1; } }]); });
        \\t('replacer', function () { JSON.stringify({ a: 1, b: 2 }, function (k, v) { n++; if (k === 'a') throw E; return v; }); });
        \\t('reviver', function () { JSON.parse('{"a":1,"b":2}', function (k, v) { n++; if (k === 'a') throw E; return v; }); });
        \\t('replaceAll', function () { 'aaa'.replaceAll('a', function () { n++; throw E; }); });
        \\console.log(r.join(' '));
    , &.{"toJSON:true1 replacer:true2 reviver:true1 replaceAll:true1"});
}

test "JSON.parse calls a reviver bottom-up with the holder as this, removing what it answers undefined for" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var order = [];
        \\var r = JSON.parse('{"a":1,"b":[2,3],"c":{"d":4}}', function (k, v) { order.push(k); if (k === 'a') return undefined; return typeof v === 'number' ? v * 10 : v; });
        \\console.log(JSON.stringify(r), order.join('|'), 'a' in r, Object.keys(r).join());
        \\var holders = []; JSON.parse('{"x":{"y":1}}', function (k, v) { if (k === 'y') holders.push(this.y); return v; }); console.log(holders[0]);
        \\var E = new Error('rv'); try { JSON.parse('[1]', function () { throw E; }); } catch (e) { console.log(e === E); }
        \\console.log(JSON.parse('5', function (k, v) { return k === '' ? v + 1 : v; }), JSON.parse('[1]', 5)[0]);
        \\var fixed = JSON.parse('{"a":1,"b":2,"c":3}', function (k, v) { if (k === 'a') { Object.defineProperty(this, 'b', { configurable: false }); Object.defineProperty(this, 'c', { configurable: false }); } if (k === 'b') return 22; if (k === 'c') return undefined; return v; });
        \\console.log(fixed.b, fixed.c);
    , &.{ "{\"b\":[20,30],\"c\":{\"d\":40}} a|0|1|b|d|c| false b,c", "1", "true", "6 1", "2 3" });
}

test "replace and replaceAll with a string pattern call a replacement function per match" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\console.log('a-b-a'.replace('a', function (m, p, s) { return '[' + m + p + s.length + ']'; }));
        \\console.log('a-b-a'.replaceAll('a', function (m, p) { return p; }), 'xy'.replaceAll('', function () { return '.'; }), 'a$b'.replace('a', '$&$&'));
        \\var E = new Error('r'); try { 'a'.replace('a', function () { throw E; }); } catch (e) { console.log(e === E); }
        \\console.log('ab'.replace('a', function () { return { toString: function () { return 'T'; } }; }), 'ab'.replace('z', function () { return 'no'; }));
    , &.{ "[a05]-b-a", "0-b-4 .x.y. aa$b", "true", "Tb ab" });
}

test "a megabyte JSON round-trip and a long log run need no run-arena space" {
    const ta = std.testing.allocator;
    // About 4.9 MB of JSON, more than the whole 4 MB run arena: stringify, parse and stringify
    // again, twice over, with no round leaving its buffers in that arena.
    try expect_logged(ta,
        \\var pad = 'x'.repeat(320), a = [];
        \\for (var i = 0; i < 12000; i++) a.push({ id: i, name: 'item ' + i, pad: pad, tags: ['a', 'b'], v: i * 1.5, s: 'q"\né' });
        \\var s, b, ok = true;
        \\for (var r = 0; r < 2; r++) { s = JSON.stringify(a); b = JSON.parse(s); ok = ok && JSON.stringify(b) === s; }
        \\console.log(s.length > 4500000, ok, b.length, b[11999].name, b[5].s === 'q"\né', JSON.parse(JSON.stringify(b.slice(0, 50), null, 2)).length);
        \\var t = '0,'; for (var k = 0; k < 17; k++) t = t + t;
        \\try { console.log('long array', JSON.parse('[' + t + '0]').length); } catch (e) { console.log('threw', e.name); }
        \\var row = 'x'.repeat(10000), rows = []; for (var k = 0; k < 2000; k++) rows.push(row);
        \\try { console.log('20 MB text', JSON.stringify(rows).length); } catch (e) { console.log('threw', e.name); }
    , &.{ "true true 12000 item 11999 true 50", "long array 131073", "20 MB text 20006001" });
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            const src = "for (var i = 0; i < 60000; i++) console.log('line number', i, 1.5 * i);";
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqual(@as(usize, 60000), e.console.items.len);
            try std.testing.expectEqualStrings("line number 59999 89998.5", e.console.items[59999]);
        }
    }
}

// A native that takes more than the whole run arena and, like any native that cannot get its
// scratch, answers undefined.
fn native_hog_scratch(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    _ = host.arena.alloc(u8, limits.arena_bytes + 1) catch return Value.undef;
    return Value.num(1);
}

test "a native whose scratch arena ran out throws a catchable RangeError at once, never answers quietly" {
    const ta = std.testing.allocator;
    const msg = "Out of memory: the scratch arena is spent";
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            try e.define_native("hog", &native_hog_scratch);
            const run = struct {
                fn f(en: *Engine, src: []const u8) RunError!void {
                    return if (reg) en.run_register(src) else en.run_script(src);
                }
            }.f;
            // The native answered undefined after its allocation failed: the script sees the
            // RangeError right there, and can catch it and go on.
            try run(&e, "var r; try { r = hog(); console.log('no'); } catch (e) { console.log(e instanceof RangeError, e.message, r); } console.log('after');");
            try std.testing.expectEqual(@as(usize, 2), e.console.items.len);
            try std.testing.expectEqualStrings("true " ++ msg ++ " undefined", e.console.items[0]);
            try std.testing.expectEqualStrings("after", e.console.items[1]);
            // Uncaught, it ends the run as any throw does.
            try std.testing.expectError(error.Thrown, run(&e, "hog(); console.log('no');"));
            try std.testing.expect(std.mem.indexOf(u8, e.err_message.?, msg) != null);
            // Inside a callback it surfaces at the call, before the code after it runs.
            try run(&e, "try { [1].map(function () { hog(); throw new Error('mine'); }); } catch (e) { console.log(e.message); }");
            try std.testing.expectEqualStrings(msg, e.console.items[0]);
            // A later run starts with a fresh arena and no mark.
            try run(&e, "console.log('fresh');");
            try std.testing.expectEqualStrings("fresh", e.console.items[0]);
            // Inside a job it rejects the job's promise, catchable there.
            try run(&e, "Promise.resolve().then(function () { hog(); }).catch(function (e) { console.log('job', e instanceof RangeError); });");
            try e.run_pending_jobs();
            try std.testing.expectEqualStrings("job true", e.console.items[0]);
            // A long drain runs in constant scratch: each job gives back what it used.
            try run(&e, "var n = 0; function step(k) { if (k > 0) return Promise.resolve(k).then(function (v) { n += [v, 1.5].join().length; try { undefined['p' + v]; } catch (e) { n++; } return step(v - 1); }); } step(20000).then(function () { console.log('drained', n > 0); });");
            const before_drain = e.fba.end_index;
            try e.run_pending_jobs();
            try std.testing.expectEqualStrings("drained true", e.console.items[0]);
            try std.testing.expect(e.fba.end_index - before_drain < 16 * 1024);
        }
    }
}

test "JSON nests 500 levels deep both ways, and past its 512-level bound is a RangeError, never undefined" {
    const ta = std.testing.allocator;
    // 500 levels take ~1 MiB of native stack in a Debug build (~0.2 MiB released), so this
    // run raises the host's native stack bound; the bound itself is tested below.
    const src =
        \\function deep(n) { var o = 1; for (var i = 0; i < n; i++) o = i % 2 ? [o] : { k: o }; return o; }
        \\function text(n) { var s = '1'; for (var i = 0; i < n; i++) s = '[' + s + ']'; return s; }
        \\var t = JSON.stringify(deep(500)); var back = JSON.parse(t);
        \\console.log(t.length, JSON.stringify(back) === t, JSON.parse(text(500), function (k, v) { return v; }).length);
        \\console.log(JSON.stringify([1e21, -1.5e-7, 123.456, 2 ** 53, -0, 5e-324]));
        \\try { JSON.parse(text(600)); console.log('no throw'); } catch (e) { console.log('parse', e instanceof RangeError); }
        \\try { JSON.stringify(deep(600)); console.log('no throw'); } catch (e) { console.log('stringify', e instanceof RangeError); }
    ;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_native_stack_bytes_max(4 << 20);
            if (reg) try e.run_register(src) else try e.run_script(src);
            const want = [_][]const u8{ "2001 true 1", "[1e+21,-1.5e-7,123.456,9007199254740992,0,5e-324]", "parse true", "stringify true" };
            try std.testing.expectEqual(want.len, e.console.items.len);
            for (want, e.console.items) |w, g| try std.testing.expectEqualStrings(w, g);
        }
    }
}

test "discard_pending_jobs drops queued jobs and unreported rejections so the next run can start" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            const queue_some =
                \\var kept = { big: [1, 2, 3] };
                \\Promise.resolve(kept).then(function (v) { console.log('ran', v.big.length); });
                \\Promise.reject(new Error('nobody handles this'));
                \\new Promise(function () {}).then(function () { console.log('never'); });
            ;
            if (reg) try e.run_register(queue_some) else try e.run_script(queue_some);
            try std.testing.expect(e.has_pending_jobs());
            const blocked = if (reg) e.run_register("1;") else e.run_script("1;");
            try std.testing.expectError(error.PendingJobs, blocked);
            e.discard_pending_jobs();
            try std.testing.expect(!e.has_pending_jobs());
            // Nothing ran, nothing leaks (the testing allocator checks at deinit), and the
            // engine takes the next run.
            if (reg) try e.run_register("console.log('next');") else try e.run_script("console.log('next');");
            try e.run_pending_jobs();
            try std.testing.expectEqual(@as(usize, 1), e.console.items.len);
            try std.testing.expectEqualStrings("next", e.console.items[0]);
            // Discarding an empty queue is a no-op, and the engine keeps working.
            e.discard_pending_jobs();
            if (reg) try e.run_register("Promise.resolve(2).then(function (v) { console.log('job', v); });") else try e.run_script("Promise.resolve(2).then(function (v) { console.log('job', v); });");
            try e.run_pending_jobs();
            try std.testing.expectEqualStrings("job 2", e.console.items[0]);
        }
    }
}

test "a long loop of string-building natives runs in constant scratch arena space" {
    const ta = std.testing.allocator;
    const src =
        \\var s = 0, o = {}, d = new Date(86400000), re = /(\d+)-(\w+)/, t;
        \\for (var i = 0; i < 10000; i++) {
        \\  s += [1.5, i].join().length + 'a-b-c'.replace('b', 'xy').length + 'a1b2'.replace(/\d/g, '#').length;
        \\  s += (i * 1.5).toFixed(2).length;
        \\  t = 'k' + (i % 100); o[t] = i; if (t == i) s++; if (t + (i * 1.25) == i * 1.25) s++; if ((i * 1.25) in o) s++;
        \\  try { undefined['p' + i]; } catch (e) { s++; } try { null.x; } catch (e) { s++; }
        \\  if ([i, 1] == 'x') s++; if ((i * 1.25) in String.prototype.trim) s++; delete String.prototype.trim[i * 1.25];
        \\  if (i % 4 === 0) { s += d.toISOString().length + String(d).length + re.exec('12-ab 34-cd')[2].length; }
        \\}
        \\console.log(s, Object.keys(o).length);
    ;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqual(@as(usize, 1), e.console.items.len);
            try std.testing.expect(std.mem.endsWith(u8, e.console.items[0], " 100"));
            // Every call's temporaries were given back: the run's high-water is the compile plus
            // one call's worth, nowhere near the 4 MB arena (not ~100 B per iteration).
            try std.testing.expect(e.scratch_used < 64 * 1024);
        }
    }
}

test "trim_scratch gives a job's scratch back but keeps an error message the job left there" {
    var e = try Engine.init(std.testing.allocator);
    defer e.deinit();
    const a = e.scratch_allocator();
    _ = try a.alloc(u8, 32); // the run's own data
    const mark = e.fba.end_index;
    _ = try a.alloc(u8, 64);
    e.err_message = try a.dupe(u8, "a message the job left");
    e.trim_scratch(mark);
    try std.testing.expect(e.fba.end_index > mark); // the message is still there
    try std.testing.expectEqualStrings("a message the job left", e.err_message.?);
    e.err_message = "static";
    e.trim_scratch(mark);
    try std.testing.expectEqual(mark, e.fba.end_index);
}

test "a string past the host's length bound and a JSON text past its bound are catchable RangeErrors" {
    const ta = std.testing.allocator;
    const src =
        \\var s = 'x'.repeat(1000), i, r = [];
        \\try { for (i = 0; i < 20; i++) s = JSON.stringify([s, s]); r.push('json no throw'); } catch (e) { r.push('json ' + (e instanceof RangeError) + ' ' + (s.length <= 300000)); }
        \\var t = 'y'.repeat(1000);
        \\try { for (i = 0; i < 20; i++) t = t + t; r.push('concat no throw'); } catch (e) { r.push('concat ' + (e instanceof RangeError) + ' ' + e.message + ' ' + (t.length <= 1000000)); }
        \\var big = 'w'.repeat(50000); for (i = 0; i < 4; i++) big = big + big; // 800000 bytes
        \\try { [big, big].join(''); r.push('native no throw'); } catch (e) { r.push('native ' + (e instanceof RangeError) + ' ' + e.message); }
        \\console.log(r.join(' | '), [big, 'z'].join('').length);
    ;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_string_bytes_max(1_000_000);
            e.set_json_text_bytes_max(300_000);
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqualStrings(
                "json true true | concat true Invalid string length true | native true Invalid string length 800001",
                e.console.items[0],
            );
        }
    }
    // The defaults: 64 MiB strings, and JSON text up to the string bound.
    var d = try Engine.init(ta);
    defer d.deinit();
    try std.testing.expectEqual(@as(usize, 64 << 20), d.heap.string_bytes_max);
    try std.testing.expectEqual(@as(usize, 64 << 20), d.heap.json_text_bytes_max);
}

test "console output is bounded per line and per run, with a marker where it was cut" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_console_limits(1000, 100);
            const src =
                \\console.log('x'.repeat(300));
                \\console.log('y'.repeat(100));
                \\for (var i = 0; i < 200; i++) console.log('line ' + i);
            ;
            if (reg) try e.run_register(src) else try e.run_script(src);
            const lines = e.console.items;
            try std.testing.expect(std.mem.allEqual(u8, lines[0][0..100], 'x'));
            try std.testing.expectEqualStrings("... [truncated 200 bytes]", lines[0][100..]);
            try std.testing.expectEqual(@as(usize, 100), lines[1].len); // at the bound: whole
            try std.testing.expectEqualStrings("... [console output truncated: this run logged more than its limit]", lines[lines.len - 1]);
            var kept: usize = 0;
            for (lines[0 .. lines.len - 1]) |l| kept += l.len;
            try std.testing.expect(kept <= 1000);
            try std.testing.expect(lines.len < 202);
            // The next run starts with a fresh budget.
            if (reg) try e.run_register("console.log('again');") else try e.run_script("console.log('again');");
            try std.testing.expectEqualStrings("again", e.console.items[0]);
        }
    }
    var d = try Engine.init(ta);
    defer d.deinit();
    try std.testing.expectEqual(@as(usize, 4 << 20), d.console_budget.max);
    try std.testing.expectEqual(@as(usize, 64 << 10), d.console_budget.line_max);
}

test "native recursion past the host's stack bound is a catchable RangeError, not a stack overflow" {
    const ta = std.testing.allocator;
    const src =
        \\function deep(n) { var o = 1; for (var i = 0; i < n; i++) o = i % 2 ? [o] : { k: o }; return o; }
        \\function text(n) { var s = '1'; for (var i = 0; i < n; i++) s = '[' + s + ']'; return s; }
        \\function rec(n) { return n ? [n].map(function (x) { return rec(x - 1); })[0] : 'bottom'; }
        \\var r = [];
        \\function t(name, f) { try { f(); r.push(name + ':no'); } catch (e) { r.push(name + ':' + (e instanceof RangeError && e.message === 'Maximum call stack size exceeded')); } }
        \\t('stringify', function () { JSON.stringify(deep(400)); });
        \\t('parse', function () { JSON.parse(text(400)); });
        \\t('reviver', function () { JSON.parse(text(300), function (k, v) { return v; }); });
        \\t('callbacks', function () { rec(200); });
        \\console.log(r.join(' '), rec(3), JSON.stringify(deep(4)).length);
    ;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            // Big enough for the VM's own frames and a few re-entries, small enough that 400 JSON
            // levels pass it: a Debug build's frames are ~5x a release build's.
            e.set_native_stack_bytes_max(if (@import("builtin").mode == .debug) 300 << 10 else 128 << 10);
            const ran = if (reg) e.run_register(src) else e.run_script(src);
            ran catch |err| {
                std.debug.print("stack-bound run failed: {s}\n", .{e.err_message orelse @errorName(err)});
                return err;
            };
            try std.testing.expectEqualStrings("stringify:true parse:true reviver:true callbacks:true bottom 17", e.console.items[0]);
        }
    }
    var d = try Engine.init(ta);
    defer d.deinit();
    try std.testing.expectEqual(@as(?usize, null), d.native_stack_bytes_max);
}

test "JSON.parse follows the number and escape grammar, joins surrogate pairs, an empty key works, and the root holder is {\"\": v}" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var r = [];
        \\function bad(t) { try { JSON.parse(t); r.push('accepted ' + t); } catch (e) { r.push(e instanceof SyntaxError ? 'x' : 'other'); } }
        \\['01', '.5', '1.', '+1', '1e', '-', '"\\u+123"', '"\\u12"', '"\\uzzzz"', '[01]', '-01', '1.e5'].forEach(bad);
        \\console.log(r.join(''));
        \\var e = JSON.parse('"\\ud83d\\ude00"'); console.log(e.length, e === '\u{1F600}', JSON.stringify(e) === '"\u{1F600}"');
        \\console.log(JSON.parse('[0, -0.5, 1e3, 2E-2, -1.5e+2, 10]').join());
        \\var lone = JSON.parse('"a\\ud83db"'); console.log(lone.length, JSON.stringify(lone), JSON.parse(JSON.stringify(lone)) === lone);
        \\var hi = JSON.parse('"\\ud83d\\u0041"'); console.log(JSON.stringify(hi));
        \\var h; JSON.stringify(5, function (k, v) { if (k === '') h = this; return v; }); console.log(JSON.stringify(h), Object.keys(h).length);
        \\var g; JSON.parse('[1]', function (k, v) { if (k === '') g = this; return v; }); console.log(JSON.stringify(g));
        \\var o = {a: 1}; o[''] = 2; o['b'] = 3; console.log(Object.keys(o).join('|'), '' in o, JSON.stringify(o), delete o[''], JSON.stringify(o)); var m = new Map([['', 1]]); console.log(m.get(''));
    , &.{ "xxxxxxxxxxxx", "4 true true", "0,-0.5,1000,0.02,-150,10", "5 \"a\\ud83db\" true", "\"\\ud83dA\"", "{\"\":5} 1", "{\"\":[1]}", "a||b true {\"a\":1,\"\":2,\"b\":3} true {\"a\":1,\"b\":3}", "1" });
}

test "string builders handle results past the scratch arena and throw a RangeError past the string bound" {
    const ta = std.testing.allocator;
    // Past the 4 MB run arena, under the default 64 MiB string bound: these must not exhaust it.
    try expect_logged(ta,
        \\var big = 'abcdefghij'.repeat(500000); // 5 MB
        \\console.log(big.length, [big, big].join('').length, big.padEnd(7000000, '-').length, big.toUpperCase().length,
        \\  big.concat(big).length, big.replace('abc', 'X').length, big.replaceAll('a', 'ZZ').length, (big + big).length,
        \\  [big, 1, big].join('|').length, big.toLowerCase().indexOf('jab'));
        \\try { big.replace(/a/g, 'b'); console.log('no throw'); } catch (e) { console.log(e instanceof RangeError, e.message); }
    , &.{ "5000000 10000000 7000000 5000000 10000000 4999998 5500000 10000000 10000003 9", "true RegExp input exceeds implementation limit" });
    // Past a host's lowered 1 MB string bound: each builder throws the RangeError before building.
    const src =
        \\var r = [], small = 'abcdefghij'.repeat(60000); // 600 KB
        \\function t(name, f) { try { f(); r.push(name + ':no'); } catch (e) { r.push(name + ':' + (e instanceof RangeError && e.message === 'Invalid string length')); } }
        \\t('repeat', function () { 'x'.repeat(2000000); });
        \\t('repeat count', function () { 'xy'.repeat(1e15); });
        \\t('padStart', function () { 'x'.padStart(2000000); });
        \\t('padEnd', function () { 'x'.padEnd(1e12, 'ab'); });
        \\t('join', function () { [small, small].join(''); });
        \\t('replace', function () { small.replace('abc', small); });
        \\t('replaceAll', function () { small.replaceAll('a', 'ZZZZZZZZZZZZZZZZZZZZ'); });
        \\t('regexp replace', function () { small.replace(/a/g, 'ZZZZZZZZZZZZZZZZZZZZ'); });
        \\t('concat', function () { small.concat(small); });
        \\console.log(r.join(' '), small.padEnd(900000).length);
    ;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_string_bytes_max(1_000_000);
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqualStrings(
                "repeat:true repeat count:true padStart:true padEnd:true join:true replace:true replaceAll:true regexp replace:true concat:true 900000",
                e.console.items[0],
            );
        }
    }
}

// An allocator that tracks the peak of live bytes, to show a builder stops at the string bound
// instead of building the whole text first.
test "string += in a loop is amortized linear, and appending to a shared prefix never changes another string" {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var peak: PeakAllocator = .{ .child = std.testing.allocator };
            var e = try Engine.init(peak.allocator());
            defer e.deinit();
            try register_std(&e);
            // 100k appends: copied whole each time this is ~5 GB of allocation; amortized it is
            // a few MB (each step's String cell plus buffers that double).
            const loop =
                \\var s = ''; for (var i = 0; i < 100000; i++) s += 'x';
                \\var o = { t: '' }; for (var i = 0; i < 20000; i++) o.t += 'ab' + i;
                \\console.log(s.length, o.t.length, o.t.slice(-10));
            ;
            const before = peak.total;
            if (reg) try e.run_register(loop) else try e.run_script(loop);
            try std.testing.expectEqualStrings("100000 128890 998ab19999", e.console.items[0]);
            try std.testing.expect(peak.total - before < 64_000_000);
            // Branching appends from one string, appends after a copy, an append to a string
            // that is also a key and to one kept in an array: each keeps its own text.
            const branch =
                \\var base = 'q'.repeat(300) + '!'; var a = base + 'A'; var b = base + 'B'; var c = a + 'C';
                \\var d = base; d += 'D'; var kept = []; var t = 'k'.repeat(300);
                \\for (var i = 0; i < 5; i++) { kept.push(t); t += i; }
                \\var m = {}; m[a] = 1; a += 'Z';
                \\console.log(a.slice(-3), b.slice(-2), c.slice(-3), d.slice(-2), base.slice(-1), base.length, kept.map(function (k) { return k.length; }).join(), t.slice(-5), m[base + 'A'], Object.keys(m)[0].slice(-2));
            ;
            if (reg) try e.run_register(branch) else try e.run_script(branch);
            try std.testing.expectEqualStrings("!AZ !B !AC !D ! 301 300,301,302,303,304 01234 1 !A", e.console.items[e.console.items.len - 1]);
        }
    }
}

test "a long string joined once and never appended to gets no spare room" {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(std.testing.allocator);
            defer e.deinit();
            try register_std(&e);
            // 20,000 kept strings of ~262 bytes: kept exact, they are ~6.5 MB with their cells;
            // with room to double each they would be over 11 MB against the heap budget.
            const src =
                \\var base = 'q'.repeat(257), keep = [];
                \\for (var i = 0; i < 20000; i++) keep.push(base + i);
                \\var run = base + 'a'; run += 'b'; run += 'c';
                \\console.log(keep.length, keep[19999].length, keep[7].slice(-3), run.slice(-4));
            ;
            const before = e.heap.bytes_allocated;
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqualStrings("20000 262 qq7 qabc", e.console.items[0]);
            try std.testing.expect(e.heap_bytes_peak() - before < 8_000_000);
        }
    }
}

const PeakAllocator = struct {
    child: std.mem.Allocator,
    live: usize = 0,
    peak: usize = 0,
    total: usize = 0, // every byte ever allocated or grown: the copying work a loop did

    fn allocator(self: *PeakAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{ .alloc = alloc, .resize = resize, .remap = remap, .free = free } };
    }
    fn note(self: *PeakAllocator, grow: usize, shrink: usize) void {
        self.live = self.live + grow - shrink;
        self.peak = @max(self.peak, self.live);
        self.total += grow;
    }
    fn alloc(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        const p = self.child.rawAlloc(len, a, ra) orelse return null;
        self.note(len, 0);
        return p;
    }
    fn resize(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) bool {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        if (!self.child.rawResize(m, a, n, ra)) return false;
        self.note(n, m.len);
        return true;
    }
    fn remap(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        const p = self.child.rawRemap(m, a, n, ra) orelse return null;
        self.note(n, m.len);
        return p;
    }
    fn free(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        const self: *PeakAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(m, a, ra);
        self.note(0, m.len);
    }
};

test "a join or replaceAll past the string bound stops growing there instead of building it all" {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var peak: PeakAllocator = .{ .child = std.testing.allocator };
            var e = try Engine.init(peak.allocator());
            defer e.deinit();
            try register_std(&e);
            e.set_string_bytes_max(1_000_000);
            // Each would be ~20 MB built in full; the bound stops it near 1 MB.
            const src =
                \\var s = 'abcdefghij'.repeat(90000), a = []; for (var i = 0; i < 20; i++) a.push(s);
                \\var r = [];
                \\try { a.join(''); } catch (e) { r.push(e instanceof RangeError); }
                \\try { s.replaceAll('a', 'Z'.repeat(200)); } catch (e) { r.push(e instanceof RangeError); }
                \\console.log(r.join());
            ;
            const before = peak.peak;
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqualStrings("true,true", e.console.items[0]);
            try std.testing.expect(peak.peak - before < 8_000_000);
        }
    }
}

test "one replacement that repeats a long capture or remainder stops at the string bound instead of building it all" {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var peak: PeakAllocator = .{ .child = std.testing.allocator };
            var e = try Engine.init(peak.allocator());
            defer e.deinit();
            try register_std(&e);
            e.set_string_bytes_max(1_000_000);
            // One expansion each, ~90 MB in full ($1 or $' a hundred times over 900 KB); the
            // bound stops it near 1 MB, checked as it grows rather than once per match.
            const src =
                \\var s = 'abcdefghij'.repeat(90000), r = [];
                \\try { s.replace(/(.+)/, '$1'.repeat(100)); } catch (e) { r.push(e instanceof RangeError); }
                \\try { s.replace('a', "$'".repeat(100)); } catch (e) { r.push(e instanceof RangeError); }
                \\try { s.replaceAll(/(.+)/g, '$&'.repeat(100)); } catch (e) { r.push(e instanceof RangeError); }
                \\console.log(r.join(), s.replace(/(b)/, '$1$1').length);
            ;
            const before = peak.peak;
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqualStrings("true,true,true 900001", e.console.items[0]);
            try std.testing.expect(peak.peak - before < 8_000_000);
        }
    }
}

test "a join's separator, concat, String.raw and an HTML method stop at the string bound instead of building it all" {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var peak: PeakAllocator = .{ .child = std.testing.allocator };
            var e = try Engine.init(peak.allocator());
            defer e.deinit();
            try register_std(&e);
            e.set_string_bytes_max(1_000_000);
            // Each ~27-180 MB in full from pieces each under the bound; the bound stops it near
            // 1 MB (a hole array's join appends only its separator, and that is checked too).
            const src =
                \\var s = 'abcdefghij'.repeat(90000), r = [], p = [];
                \\for (var i = 0; i < 30; i++) p.push(s);
                \\try { new Array(200).join(s); } catch (e) { r.push(e instanceof RangeError); }
                \\try { ''.concat(...p); } catch (e) { r.push(e instanceof RangeError); }
                \\try { String.raw({ raw: p }); } catch (e) { r.push(e instanceof RangeError); }
                \\try { s.anchor('"'.repeat(900000)); } catch (e) { r.push(e instanceof RangeError); }
                \\console.log(r.join(), [, ,].join('ab'), 'a'.concat('b', 'c'), String.raw({ raw: ['x', 'y'] }, 1));
            ;
            const before = peak.peak;
            if (reg) try e.run_register(src) else try e.run_script(src);
            try std.testing.expectEqualStrings("true,true,true,true ab abc x1y", e.console.items[0]);
            try std.testing.expect(peak.peak - before < 8_000_000);
        }
    }
}

test "an array length the budget refuses costs no memory and is thrown once; Array.from copies a long array-like whole" {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var peak: PeakAllocator = .{ .child = std.testing.allocator };
            var e = try Engine.init(peak.allocator());
            defer e.deinit();
            try register_std(&e);
            e.set_heap_bytes_max(64 << 20);
            // Each length is hundreds of MB of elements: refused before any buffer exists, and
            // the one RangeError is the catch's, with nothing left to end the run afterwards.
            const refused =
                \\var r = [], a = [];
                \\try { new Array(67108864); } catch (e) { r.push(e instanceof RangeError); }
                \\try { new Array(40000000).fill(0); } catch (e) { r.push(e instanceof RangeError); }
                \\try { a[67108863] = 1; } catch (e) { r.push(e instanceof RangeError); }
                \\try { a[33554432] = 1; } catch (e) { r.push(e instanceof RangeError); }
                \\try { Array.from({ length: 60000000 }); } catch (e) { r.push(e instanceof RangeError); }
                \\try { Array.from({ length: 4294967296 }); } catch (e) { r.push(e instanceof RangeError); }
                \\console.log(r.join(), a.length);
                \\console.log('after');
            ;
            const before = peak.peak;
            if (reg) try e.run_register(refused) else try e.run_script(refused);
            try std.testing.expectEqualStrings("true,true,true,true,true,true 0", e.console.items[0]);
            try std.testing.expectEqualStrings("after", e.console.items[1]);
            try std.testing.expect(peak.peak - before < 8_000_000);
            // One element past the snapshot bound of a receiver copy: Array.from's result holds
            // every index rather than stopping silently at 1,048,576.
            const whole =
                \\var f = Array.from({ length: 1048577, 0: 'x', 1048576: 'z' });
                \\console.log(f.length, f[0], f[1], f[1048576]);
            ;
            if (reg) try e.run_register(whole) else try e.run_script(whole);
            try std.testing.expectEqualStrings("1048577 x undefined z", e.console.items[0]);
            // A spread or an Array.from over a string the budget cannot hold as elements: the
            // RangeError is thrown where it happens, not an empty array first and the error later.
            const spread =
                \\var s = 'x'.repeat(3000000), r = [];
                \\try { var b = [...s]; r.push('returned ' + b.length); } catch (e) { r.push(e instanceof RangeError); }
                \\try { var c = [1, ...s, 2]; r.push('returned ' + c.length); } catch (e) { r.push(e instanceof RangeError); }
                \\try { var d = Array.from(s); r.push('returned ' + d.length); } catch (e) { r.push(e instanceof RangeError); }
                \\console.log(r.join());
                \\console.log('after');
            ;
            e.set_heap_bytes_max(16 << 20); // 3M elements are 24 MB
            if (reg) try e.run_register(spread) else try e.run_script(spread);
            try std.testing.expectEqualStrings("true,true,true", e.console.items[0]);
            try std.testing.expectEqualStrings("after", e.console.items[1]);
        }
    }
}

test "a run whose fuel ends inside an iterator's next() ends as a run does, with no return() and no crash" {
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(std.testing.allocator);
            defer e.deinit();
            try register_std(&e);
            e.set_instruction_budget(300_000);
            // An endless iterator with a return(): Array.from and a spread drain it until the
            // fuel is spent inside next(). That is the run ending, not a throw, so nothing is
            // staged for the iterator's close to carry, and nothing may assert there.
            const sources = [_][]const u8{
                \\var it = { i: 0, next: function () { return { done: false, value: 'y' + (this.i++) }; }, return: function () { globalThis.closed = true; return {}; } };
                \\it[Symbol.iterator] = function () { return it; };
                \\try { Array.from(it); } catch (e) {}
                ,
                \\var it = { i: 0, next: function () { return { done: false, value: 'y' + (this.i++) }; }, return: function () { return {}; } };
                \\it[Symbol.iterator] = function () { return it; };
                \\try { var a = [...it]; } catch (e) {}
                ,
            };
            for (sources) |src| {
                const r = if (reg) e.run_register(src) else e.run_script(src);
                try std.testing.expectError(error.FuelExhausted, r);
            }
            // The engine is whole afterwards: the next run works.
            const after = "console.log(Array.from('ab').join());";
            if (reg) try e.run_register(after) else try e.run_script(after);
            try std.testing.expectEqualStrings("a,b", e.console.items[0]);
        }
    }
}

test "JSON.stringify's skipped toJSON lookups and reused key lists follow what user code changes mid-way" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var addsProto = { toJSON: function () { Object.prototype.toJSON = function () { return 'P'; }; return 1; } };
        \\console.log(JSON.stringify([{ a: 1 }, addsProto, { b: 2 }]));
        \\delete Object.prototype.toJSON;
        \\var rows = [{ x: 1, y: 2 }, { x: 3, y: 4 }, { x: 5, y: 6 }];
        \\Object.defineProperty(rows[1], 'y', { get: function () { rows[2].x = 'changed'; return 'g'; }, enumerable: true });
        \\console.log(JSON.stringify(rows));
        \\var same = [{ p: 1, q: 2 }, { p: 3, q: 4 }]; Object.defineProperty(same[1], 'q', { value: 4, enumerable: false });
        \\console.log(JSON.stringify(same), JSON.stringify([new Date(0), { d: new Date(0) }, [new Date(0)]]));
        \\function del() { return { get a() { delete this.b; this.c = 3; return 1; }, b: 2, d: 4 }; }
        \\console.log(JSON.stringify(del()), JSON.stringify(del(), function (k, v) { return k === 'b' ? '<' + v + '>' : v; }));
        \\var a = [1, 2]; Array.prototype.toJSON = function () { return 'A'; }; console.log(JSON.stringify([a, { k: [3] }])); delete Array.prototype.toJSON;
    , &.{
        "[{\"a\":1},1,\"P\"]",
        "[{\"x\":1,\"y\":2},{\"x\":3,\"y\":\"g\"},{\"x\":\"changed\",\"y\":6}]",
        "[{\"p\":1,\"q\":2},{\"p\":3}] [\"1970-01-01T00:00:00.000Z\",{\"d\":\"1970-01-01T00:00:00.000Z\"},[\"1970-01-01T00:00:00.000Z\"]]",
        "{\"a\":1,\"d\":4} {\"a\":1,\"b\":\"<undefined>\",\"d\":4}",
        "\"A\"",
    });
}

test "recursion past the call depth or stack bounds is a catchable RangeError and the run goes on" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function r(n) { return r(n + 1) + 1; }
        \\try { r(0); console.log('no'); } catch (e) { console.log('direct', e instanceof RangeError, e.message); }
        \\function rec(n) { return n ? [n].map(function (x) { return rec(x - 1); })[0] + 1 : 0; }
        \\try { rec(10000); console.log('no'); } catch (e) { console.log('callback', e instanceof RangeError, e.message); }
        \\function t(n) { try { return t(n + 1); } catch (e) { throw e; } }
        \\try { t(0); console.log('no'); } catch (e) { console.log('handlers', e instanceof RangeError); }
        \\function t2(n) { try { try { return t2(n + 1); } catch (e) { throw e; } } catch (e) { throw e; } }
        \\try { t2(0); console.log('no'); } catch (e) { console.log('two handlers a frame', e instanceof RangeError); }
        \\var depth = 0; function probe() { depth++; probe(); } try { probe(); } catch (e) { console.log('depth', depth > 100); }
        \\console.log('alive', rec(5));
    , &.{ "direct true Maximum call stack size exceeded", "callback true Maximum call stack size exceeded", "handlers true", "two handlers a frame true", "depth true", "alive 5" });
}

// Run `f` on a thread with a big native stack (a host's worker thread), so a test can raise the
// engine's native stack bound past what the test runner's own stack would allow.
fn on_big_stack(comptime f: fn () anyerror!void) !void {
    return on_stack(64 << 20, f);
}

fn on_stack(size: usize, comptime f: fn () anyerror!void) !void {
    var result: anyerror!void = {};
    const T = struct {
        fn run(out: *anyerror!void) void {
            out.* = f();
        }
    };
    const t = try std.Thread.spawn(.{ .stack_size = size }, T.run, .{&result});
    t.join();
    return result;
}

test "on a big stack, callback recursion meets the call depth bound as the same catchable RangeError" {
    try on_big_stack(struct {
        fn run() anyerror!void {
            inline for (.{ false, true }) |reg| {
                if (!reg or build_options.register_vm) {
                    var e = try Engine.init(std.testing.allocator);
                    defer e.deinit();
                    try register_std(&e);
                    e.set_native_stack_bytes_max(48 << 20); // so the depth bound comes first
                    const src =
                        \\function rec(n) { return n ? [n].map(function (x) { return rec(x - 1); })[0] + 1 : 0; }
                        \\try { rec(100000); console.log('no'); } catch (e) { console.log(e instanceof RangeError, e.message); }
                    ;
                    if (reg) try e.run_register(src) else try e.run_script(src);
                    try std.testing.expectEqualStrings("true Maximum call stack size exceeded", e.console.items[0]);
                }
            }
        }
    }.run);
}

test "super outside a method, or super() outside a derived constructor, is an early SyntaxError" {
    const ta = std.testing.allocator;
    const bad = [_][]const u8{
        "super.x",
        "function f() { super.x }",
        "function f() { super() }",
        "class A { m() { super() } }",
        "class A { constructor() { super() } }",
        "var o = { f: function () { return super.x; } }",
        "class B extends A { static constructor() { super() } }",
        "class B extends A { m() { function g() { super.x } } }",
        "() => super.x",
    };
    for (bad) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try register_std(&e);
        e.run_script(src) catch |err| {
            std.testing.expectEqual(error.UnexpectedToken, err) catch |x| {
                std.debug.print("wrong error for: {s}\n", .{src});
                return x;
            };
            continue;
        };
        std.debug.print("accepted: {s}\n", .{src});
        return error.TestUnexpectedResult;
    }
    try expect_logged(ta,
        \\class Base { constructor() { this.b = 1; } hi() { return 'hi'; } }
        \\class A extends Base { constructor() { super(); this.c = 2; } m() { return super.hi() + '!'; } get g() { return super.hi(); } }
        \\var a = new A(); console.log(a.m(), a.g, a.b, a.c);
    , &.{"hi! hi 1 2"});
}

test "generator.return() while suspended inside for-of loops closes their iterators, innermost first" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var log = [];
        \\function mk(name, ret) { var i = 0; var it = { next: function () { i = i + 1; return { value: i, done: i > 5 }; }, return: ret || function () { log.push('close ' + name); return {}; } }; var o = {}; o[Symbol.iterator] = function () { return it; }; return o; }
        \\function* g() { for (var x of mk('outer')) { for (var y of mk('inner')) { yield x * 10 + y; } } log.push('never'); }
        \\var it = g(); log.push(it.next().value); log.push(it.next().value);
        \\var r = it.return(42); log.push(r.value + ':' + r.done); log.push(JSON.stringify(it.next()));
        \\function* h() { yield 1; yield 2; } var hi = h(); hi.next(); var hr = hi.return(7); log.push(hr.value + ':' + hr.done + ':' + JSON.stringify(hi.next()));
        \\var fresh = g(); log.push(JSON.stringify(fresh.return(9)));
        \\var E = new Error('ret');
        \\function* k() { for (var x of mk('k', function () { throw E; })) { yield x; } }
        \\var ki = k(); ki.next(); try { ki.return(1); log.push('no throw'); } catch (e) { log.push('return throws ' + (e === E)); }
        \\for (var v of g()) { if (v === 12) break; }
        \\console.log(log.join(' | '));
    , &.{"11 | 12 | close inner | close outer | 42:true | {\"done\":true} | 7:true:{\"done\":true} | {\"value\":9,\"done\":true} | return throws true | close inner | close outer"});
}

test "a promise resolved with a native promise adopts it through a thenable job, two ticks later, as the spec orders it" {
    const ta = std.testing.allocator;
    // The order worked through the spec job by job: each promise-resolved-with-a-promise takes
    // the PromiseResolveThenableJob and then the reaction its `then` registers; await of a
    // native promise stays direct (Await's PromiseResolve returns the promise itself).
    try expect_logged(ta,
        \\var log = [];
        \\Promise.resolve().then(function () { log.push(1); }).then(function () { log.push(2); }).then(function () { log.push(3); }).then(function () { log.push(4); }).then(function () { log.push(5); });
        \\Promise.resolve().then(function () { return Promise.resolve(); }).then(function () { log.push('x'); });
        \\new Promise(function (r) { r(Promise.resolve()); }).then(function () { log.push('ctor'); });
        \\(async function () { return Promise.resolve(); })().then(function () { log.push('async-ret'); });
        \\(async function () { await Promise.resolve(); log.push('await'); })();
        \\Promise.resolve().then(function () {}).then(function () {}).then(function () {}).then(function () {}).then(function () {}).then(function () {}).then(function () { console.log(log.join(' ')); });
    , &.{"1 await 2 3 ctor async-ret 4 x 5"});
}

test "an async arrow is an async function with the arrow's this, in both parenthesized and bare forms" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var log = [];
        \\var f = async () => 1, g = async x => x * 2;
        \\var h = async (a, b) => { var v = await Promise.resolve(a); return v + b; };
        \\var o = { v: 'ov', m: function () { return (async () => { await null; var first = this.v; await null; return first + '/' + this.v; })(); } };
        \\f().then(function (v) { log.push('f' + v); });
        \\g(4).then(function (v) { log.push('g' + v); });
        \\h(1, 2).then(function (v) { log.push('h' + v); });
        \\o.m().then(function (v) { log.push('this ' + v); });
        \\(async () => { throw new Error('boom'); })().catch(function (e) { log.push('caught ' + e.message); });
        \\(async () => { for (var x of [1, 2]) { await x; log.push('loop' + x); } })();
        \\var nested = { v: 'n', m: function () { return (async () => (async () => this.v)())(); } };
        \\nested.m().then(function (v) { log.push('nested ' + v); });
        \\var stuck = { v: 's', m: function () { (async () => { await new Promise(function () {}); log.push(this.v); })(); } }; stuck.m();
        \\class A { constructor() { this.x = 'ax'; } }
        \\class B extends A { constructor() { super(); this.p = (async () => { await null; return this.x; })(); } }
        \\new B().p.then(function (v) { log.push('ctor ' + v); });
        \\console.log(typeof f, f() instanceof Promise);
        \\Promise.resolve().then(function () {}).then(function () {}).then(function () {}).then(function () {}).then(function () { console.log(log.sort().join(' ')); });
    , &.{ "function true", "caught boom ctor ax f1 g8 h3 loop1 loop2 nested n this ov/ov" });
}

test "an arrow's parameter early errors and an async arrow's own are SyntaxErrors" {
    const ta = std.testing.allocator;
    const bad = [_][]const u8{
        "async (a, a) => 1",
        "async (await) => 1",
        "async (x) => { let x; }",
        "async\n(x) => 1",
        "class C extends async () => {} {}",
        "class C extends (x) => x {}",
        "(a, a) => 1",
        "(x) => { const x = 1; }",
        "async () => ({}) = 1",
        "({}) = 1",
        "([a]) = [1]",
        "async () => class { x = await 1 }",
        "async function g() { class C { x = await 1 } }",
    };
    for (bad) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try register_std(&e);
        e.run_script(src) catch |err| {
            std.testing.expectEqual(error.UnexpectedToken, err) catch |x| {
                std.debug.print("wrong error for: {s}\n", .{src});
                return x;
            };
            continue;
        };
        std.debug.print("accepted: {s}\n", .{src});
        return error.TestUnexpectedResult;
    }
    try expect_logged(ta,
        \\var f = async (x) => { var x; return x; }, g = async (a, b) => a + b, h = (a, b) => { let c = a; return c + b; };
        \\Promise.all([f(1), g(1, 2)]).then(function (r) { console.log(r.join(), h(1, 2)); });
        \\async function k() { class C { x = async () => await 1; } return new C().x(); } k().then(function (v) { console.log('field', v); });
        \\var a, b; [a] = [1]; ({ b } = { b: 2 }); console.log(a, b, ({ c: 3 }).c, ([1, 2]).length);
        \\var sa = async (arguments) => arguments + 1, se = async (eval) => eval * 2, sp = async arguments => arguments;
        \\Promise.all([sa(1), se(2), sp(3)]).then(function (r) { console.log('sloppy', r.join()); });
    , &.{ "1 2 3 2", "1,3 3", "sloppy 2,4,3", "field 1" });
}

test "var x without an initializer assigns nothing: a parameter or an earlier value stays" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function g(x) { var x; return x; }
        \\function k() { var x = 1; var x; return x; }
        \\var a = (x) => { var x; return x; };
        \\function cap(x) { var x; return function () { return x; }; }
        \\function boxed(x) { var x; var f = function () { x = x + 1; }; f(); return x; }
        \\console.log(g(7), k(), a(2), cap(3)(), boxed(4));
    , &.{"7 1 2 3 5"});
    // Redeclaring a const with an initializer-less var stays an early (Syntax) error.
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            for ([_][]const u8{ "function x() { { const f = 0; var f; } }", "function y() { const f = 0; var f; }" }) |src| {
                var e = try Engine.init(ta);
                defer e.deinit();
                try register_std(&e);
                const r = if (reg) e.run_register(src) else e.run_script(src);
                try std.testing.expectError(error.UnexpectedToken, r);
            }
        }
    }
}

test "a fault in an async function's body rejects its promise, before or after an await, and the run goes on" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\async function a() { await null; null.x; }
        \\a().catch(function (e) { console.log('caught', e instanceof TypeError); });
        \\async function b() { null.x; }
        \\b().catch(function (e) { console.log('sync part', e instanceof TypeError); });
        \\async function c() { await null; undefinedName; }
        \\c().catch(function (e) { console.log('ref', e instanceof ReferenceError); });
        \\async function d() { await null; throw new Error('mine'); }
        \\d().catch(function (e) { console.log('user', e.message); });
        \\console.log('end of script');
        \\function* gen() { yield 1; null.y; }
        \\var it = gen(); it.next(); try { it.next(); console.log('no'); } catch (e) { console.log('gen', e instanceof TypeError); }
        \\async function deep(n) { await null; return n ? deep(n - 1) : null.z; }
        \\deep(3).catch(function (e) { console.log('deep', e instanceof TypeError); });
    , &.{ "end of script", "gen true", "sync part true", "caught true", "ref true", "user mine", "deep true" });
}

test "a caught throw costs fuel for the error and the unwound frames, so a throw-and-catch loop meets the budget" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            const ok = "var n = 0; for (var i = 0; i < 5000; i++) { try { null.x; } catch (e) { n++; } } console.log(n);";
            if (reg) try e.run_register(ok) else try e.run_script(ok);
            try std.testing.expectEqualStrings("5000", e.console.items[0]);
            for ([_][]const u8{
                "for (var i = 0; i < 60000; i++) { try { null.x; } catch (e) {} }",
                "for (var i = 0; i < 60000; i++) { try { throw new Error('x'); } catch (e) {} }",
                "function f(d) { if (d) return f(d - 1); throw 1; } for (var i = 0; i < 5000; i++) { try { f(100); } catch (e) {} }",
            }) |src| {
                const r = if (reg) e.run_register(src) else e.run_script(src);
                try std.testing.expectError(error.FuelExhausted, r);
                try std.testing.expect(std.mem.indexOf(u8, e.err_message.?, "budget") != null);
            }
        }
    }
}

test "a var declared in a nested block is the function's binding on both backends" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function c() { { var x = 5; } return x; }
        \\function b() { for (var i = 0; i < 3; i++) { var x; x = (x || 0) + 1; } return x + ':' + i; }
        \\function d() { if (true) { var y = 'y'; } try { var z = 'z'; } catch (e) {} return y + z; }
        \\function e() { var r = typeof w; { var w = 1; } return r; }
        \\var arrow = () => { { var q = 'q'; } return q; };
        \\function cap() { { var k = 1; } var f = function () { return k; }; return f(); }
        \\function boxed() { { var m = 1; } var f = function () { m = m + 1; }; f(); return m; }
        \\console.log(c(), b(), d(), e(), arrow(), cap(), boxed());
        \\function early() { var get = function () { return n; }; { var n = 1; } n = n + 1; return get(); }
        \\console.log(early());
        \\var x = 'outside', probe;
        \\function split(_ = probe = function () { return x; }) { { var x = 'inside'; } return probe() + ':' + x; }
        \\function capArgs(h = () => arguments) { var arguments; var same = h() === arguments; arguments = 0; return same + ':' + typeof h(); }
        \\function plain() { var arguments; return typeof arguments + arguments.length; }
        \\console.log(split(), capArgs(), plain(1, 2));
        \\function before(a = 1) { var get = function () { return y; }; { var y; y = a + 2; } return get(); }
        \\var z = 'out';
        \\class C { f = 1; constructor(a = () => z) { { var z = 'in'; } this.r = a() + ':' + z; } }
        \\console.log(before(), new C().r);
    , &.{ "5 3:3 yz undefined q 1 2", "2", "outside:inside true:number object2", "3 out:in" });
}

test "unary plus is ToNumber anywhere an operand goes, and a postfix ++ or -- yields the number it stepped from" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var x = '3', c = true, o = { valueOf: function () { return 7; } };
        \\console.log(+x, typeof +x, c ? +x : 0, +'', +' 12 ', +'0x10', +null, +undefined, +true, +[], +[5], +o, 1 / +'-0', 1 / +(-0), - +x, +-x, + +x, 2 + +x, '2' + +x, x++ + +x);
        \\var x = '3'; var y = x++; console.log(typeof y, y, x);
        \\var z = '5'; var w = z--; console.log(typeof w, w, z);
        \\var n = 0, o = { valueOf: function () { n++; return 10; } }; var p = o++; console.log(p, o, n);
        \\function f() { var c = '7'; var g = function () { return c++; }; return [g(), c]; } console.log(f().join());
        \\var t = '2'; t++; console.log(typeof t, t); for (var i = 0; i < 3; i++) {} console.log(i);
        \\var s = '3', r = s++ + +s; console.log(r);
        \\console.log((-2) ** 2, 2 ** -2, -(2 ** 2), 2 ** +x, (+x) ** 2, x ** 2 ** 0);
    , &.{ "3 number 3 0 12 16 0 NaN 1 0 5 7 -Infinity -Infinity -3 -3 3 5 23 7", "number 3 4", "number 5 4", "10 11 1", "7,8", "number 3", "3", "7", "4 0.25 -4 16 16 4" });
    // A unary expression is no base for `**`.
    for ([_][]const u8{ "-2 ** 2", "+x ** 2", "typeof 1 ** 2", "!1 ** 2", "var a = 1 + -2 ** 2", "void 0 ** 1" }) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try register_std(&e);
        try std.testing.expectError(error.UnexpectedToken, e.run_script(src));
    }
}

test "a closure sees the binding it is assigned to, a forward or recursive let or const, and a var a loop rewrites, as one binding" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function a() { var g = function () { return typeof g; }; return g(); }
        \\function b() { var fact = function (n) { return n ? n * fact(n - 1) : 1; }; return fact(5); }
        \\function c() { let fib = (n) => n < 2 ? n : fib(n - 1) + fib(n - 2); return fib(10); }
        \\function d() { const ev = (n) => n ? od(n - 1) : true; const od = (n) => n ? ev(n - 1) : false; return ev(7); }
        \\function e() { var get = function () { return v; }; var v = 'late'; return get(); }
        \\function f(p) { var g = () => p; var p = 2; return g(); }
        \\function h() { var fs = []; for (var i = 0; i < 3; i++) { var k = i; fs.push(() => k); } return fs.map((q) => q()).join(); }
        \\function l() { var fs = []; for (let i = 0; i < 3; i++) { let k = i; fs.push(() => k); } return fs.map((q) => q()).join(); }
        \\function m() { var x = 1; var y = () => x; var x = 2; return y(); }
        \\function n() { var once = 5; return [1, 2].map(() => once).join(); }
        \\console.log(a(), b(), c(), d(), e(), f(1), h(), l(), m(), n());
        \\function p() { { let f = (n) => n ? f(n - 1) : 'blk'; return f(3); } }
        \\function q() { var fs = []; for (var i = 0; i < 3; i++) { const g = (n) => n ? g(n - 1) : i; let k = i; fs.push(() => g(2) + ':' + k); } return fs.map((h) => h()).join(); }
        \\function r() { const run = () => helper() * 2; const helper = () => 21; return run(); }
        \\function s() { let count = 0; const inc = () => ++count; inc(); inc(); return count; }
        \\function t() { var x = 1; var read = () => x; x = 5; return read(); }
        \\console.log(p(), q(), r(), s(), t());
    , &.{ "function 120 55 false late 2 2,2,2 0,1,2 2 5,5", "blk 3:0,3:1,3:2 42 2 5" });
}

test "arrow parameters take defaults, patterns and a rest parameter, and generators and async functions have their own arguments" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var a = (x = 1) => x, b = (x, y = x * 2) => x + y, c = ({ p, q = 5 }) => p + q, d = ([m, n = 7]) => m * n;
        \\var e = ({ k: { z } }, [w] = [9]) => z + w, f = (x = () => 3) => x(), g = (o = {}) => typeof o;
        \\var h = async (x = 4) => x * 10, i = ({ v } = { v: 'dflt' }) => v;
        \\var j = (s = 'a', t = `${s}b`) => t;
        \\console.log(a(), a(2), b(3), c({ p: 1 }), d([2]), e({ k: { z: 1 } }), f(), g(), i(), i({ v: 'given' }), j());
        \\h().then(function (v) { console.log('async', v); });
        \\var arr = [1, 2, 3].map((x, idx = 0) => x + idx); console.log(arr.join());
        \\var grp = (1, 2); var cmp = (a) => a; console.log(grp, cmp(5), ((x) => x * 3)(2));
    , &.{ "1 2 9 6 14 10 3 object dflt given ab", "1,3,5", "2 5 6", "async 40" });
    try expect_logged(ta,
        \\var r1 = (...xs) => xs, r2 = (a, ...xs) => a + ':' + xs.join('|'), r3 = (a = 1, ...xs) => xs.length + a;
        \\var r4 = async (...xs) => xs.length, r5 = ({ k }, ...more) => k + more.length;
        \\function outer() { var inner = (...xs) => xs.length + ':' + arguments.length; return inner(1, 2, 3); }
        \\var cap = (...xs) => () => xs.join();
        \\console.log(JSON.stringify(r1(1, 2)), r2(1, 2, 3), r3(), r3(5, 6), r5({ k: 'k' }, 1, 2), outer('o'), cap(4, 5)(), JSON.stringify(r1()));
        \\r4(1, 2, 3).then(function (n) { console.log('async', n); });
        \\[[1, 2], [3]].forEach((...ps) => console.log(ps.length));
    , &.{ "[1,2] 1:2|3 1 6 k2 3:1 4,5 []", "3", "3", "async 3" });
    try expect_logged(ta,
        \\function* g() { yield arguments.length; var f = () => arguments[0]; yield f(); yield [].slice.call(arguments).join(); }
        \\var it = g(7, 8); console.log(it.next().value, it.next().value, it.next().value);
        \\async function a() { await null; return arguments.length + ':' + arguments[1]; }
        \\a(1, 'b').then(function (v) { console.log('async', v); });
        \\function* rg(...xs) { yield xs.length; } console.log(rg(1, 2, 3).next().value);
        \\async function ra(x, ...ys) { return x + ys.length; } ra(10, 1, 1).then(function (v) { console.log('rest', v); });
        \\function plain() { var f = () => arguments; arguments = [9]; return f()[0]; } console.log(plain(1));
    , &.{ "2 7 7,8", "3", "9", "rest 12", "async 2:b" });
    // Non-simple parameters: every bound name unique, and no "use strict" body.
    for ([_][]const u8{ "function f(a = 1) { 'use strict'; }", "function f(a, [a]) {}", "var g = (a = 1) => { 'use strict'; };", "var af = (x, [x]) => 1;", "var r = ({ x }, ...x) => 1;", "var d = ({ a, b: a }) => 1;" }) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try register_std(&e);
        std.testing.expectError(error.UnexpectedToken, e.run_script(src)) catch |x| {
            std.debug.print("accepted: {s}\n", .{src});
            return x;
        };
    }
    try expect_logged(ta,
        \\function ok(a, b = 1) { 'not strict'; return a + b; } var k = ([p], { q }) => p + q; console.log(ok(1), k([1], { q: 2 }));
    , &.{"2 3"});
}

test "++ and -- on a property or an index evaluate the object and key once and convert the old value once" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var o = { v: 1, s: '5' }, a = [10, 20], counts = {}, log = [];
        \\var p1 = o.v++, p2 = ++o.v, p3 = a[0]--, p4 = --a[1], p5 = o.s++;
        \\console.log(p1, p2, o.v, p3, p4, a.join(), p5, typeof p5, o.s);
        \\['x', 'y', 'x', 'z', 'x'].forEach(function (k) { counts[k] = (counts[k] || 0); counts[k]++; });
        \\console.log(JSON.stringify(counts));
        \\function C() { this.n = 0; } C.prototype.tick = function () { return this.n++; };
        \\var c = new C(); c.tick(); c.tick(); console.log(c.tick(), c.n);
        \\var calls = 0; function obj() { calls++; return o; } var keyCalls = 0; function key() { keyCalls++; return 'v'; }
        \\obj()[key()]++; ++obj().v; console.log(calls, keyCalls, o.v);
        \\var g = { get v() { log.push('get'); return { valueOf: function () { log.push('valueOf'); return 7; } }; }, set v(x) { log.push('set ' + x); } };
        \\var r = g.v++; console.log(r, log.join());
        \\var arr = [1, 2]; var i = 0; arr[i++]++; console.log(arr.join(), i);
        \\var nested = { m: [0, 0] }, idx = { k: 0 }; nested.m[idx.k++]++; console.log(nested.m.join(), idx.k);
        \\for (var j = 0, t = { c: 0 }; j < 3; j++) t.c++; console.log(t.c);
        \\var und = {}; und.x++; console.log(und.x, typeof und.x);
    , &.{ "1 3 3 10 19 9,19 5 number 6", "{\"x\":3,\"y\":1,\"z\":1}", "2 3", "2 1 5", "7 get,valueOf,set 8", "2,2 1", "1,0 1", "3", "NaN number" });
    for ([_][]const u8{ "o?.v++", "f()++", "++(a + b)", "o?.[0]--" }) |src| {
        var e = try Engine.init(ta);
        defer e.deinit();
        try register_std(&e);
        e.run_script(src) catch |err| {
            try std.testing.expect(err == error.UnexpectedToken or err == error.UnexpectedEof);
            continue;
        };
        return error.TestUnexpectedResult;
    }
    // A line break before ++ ends the statement (ASI): it applies to the next line's name.
    try expect_logged(ta,
        \\var o = { v: 1 }, b = 1; o.v
        \\++b; console.log(o.v, b);
    , &.{"1 2"});
}

test "a for loop's let gets a fresh binding per iteration, so each closure keeps its iteration's value" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\function run(f) { var fs = []; f(fs); return fs.map(function (g) { return g(); }).join(); }
        \\console.log('a', run(function (fs) { for (let i = 0; i < 3; i++) fs.push(() => i); }));
        \\console.log('b', run(function (fs) { for (let i = 0; i < 3; i++) { let k = i; fs.push(() => k); } }));
        \\console.log('c', run(function (fs) { for (let i = 0; i < 3; i++) { i += 0; fs.push(() => i); } }));
        \\console.log('d', run(function (fs) { for (let i = 0, n = 3; i < n; i++) fs.push(() => i + ':' + n); }));
        \\console.log('e', run(function (fs) { for (let x of [1, 2, 3]) fs.push(() => x); }));
        \\console.log('f', run(function (fs) { for (const k in { p: 1, q: 2 }) fs.push(() => k); }));
        \\console.log('g', run(function (fs) { for (let i = 0; i < 3; i++) { fs.push(() => i); i++; } }));
        \\console.log('h', run(function (fs) { for (let i = 0; fs.push(() => i), i < 2; i++) {} }));
        \\for (let t = 0; t < 2; t++) {} console.log('top ok');
        \\var tops = []; for (let i = 0; i < 2; i++) tops.push(() => i); console.log('top', tops.map((g) => g()).join());
        \\console.log('k', run(function (fs) { for (let i = 0; i < 3; i++) { if (i === 1) { fs.push(() => i); continue; } fs.push(() => i * 10); } }));
        \\console.log('l', run(function (fs) { outer: for (let i = 0; i < 2; i++) { for (let j = 0; j < 2; j++) { fs.push(() => i + '' + j); if (j === 0) continue outer; } } }));
        \\console.log('m', run(function (fs) { for (let i = 0, get = () => i; i < 3; i++) { fs.push(get); i++; } }));
    , &.{ "a 0,1,2", "b 0,1,2", "c 0,1,2", "d 0:3,1:3,2:3", "e 1,2,3", "f p,q", "g 1,3", "h 0,1,2", "top ok", "top 0,1", "k 0,1,20", "l 00,10", "m 0,0" });
}

test "the heap's byte budget bounds the total of many strings each under the length bound, as a catchable RangeError" {
    const ta = std.testing.allocator;
    const src =
        \\var s = 'x'.repeat(65536); while (s.length < 4 * 1024 * 1024) s = s + s;
        \\var a = [], err = null;
        \\try { for (var i = 0; i < 40; i++) a.push(s + i); } catch (e) { err = e; }
        \\console.log(err instanceof RangeError, err && err.message, a.length > 0 && a.length < 40);
        \\a = null; var b = []; for (var j = 0; j < 3; j++) b.push(s + j); console.log(b.length);
        \\var o = []; try { while (true) o.push({ k: o.length, t: 'y'.repeat(200) + o.length }); } catch (e) { console.log('objects', e instanceof RangeError); }
        \\o = null; console.log('after', [1, 2, 3].join('-'));
        \\var l = null, n = 0; try { while (true) { l = [l, n]; n++; } } catch (e) { console.log('literals', e instanceof RangeError, e.message); }
        \\l = null; console.log('end');
    ;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_heap_bytes_max(48 << 20);
            if (reg) try e.run_register(src) else try e.run_script(src);
            const want = [_][]const u8{ "true Out of memory: the heap budget is spent true", "3", "objects true", "after 1-2-3", "literals true Out of memory: the heap budget is spent", "end" };
            try std.testing.expectEqual(want.len, e.console.items.len);
            for (want, e.console.items) |w, g| try std.testing.expectEqualStrings(w, g);
            // Nothing ever went past the budget and its grace, and it was nearly reached.
            try std.testing.expect(e.heap_bytes_peak() <= (48 << 20) + limits.heap_grace_bytes);
            try std.testing.expect(e.heap_bytes_peak() > (40 << 20));
        }
    }
    var d = try Engine.init(ta);
    defer d.deinit();
    try std.testing.expectEqual(limits.heap_bytes_max, d.heap.bytes_max);
    // A refusal mark nobody took (and the grace it granted) does not reach the next job.
    try register_std(&d);
    try d.run_script("Promise.resolve().then(function () { console.log([1, 2].join('-')); });");
    d.heap.string_refused = true;
    d.heap.budget_refused = true;
    try d.run_pending_jobs();
    try std.testing.expectEqualStrings("1-2", d.console.items[0]);
}

test "getters, setters and valueOf the VM runs re-entrantly meet the native stack bound on a small thread stack" {
    // 640 KiB, a small embedder thread: each re-entry nests the VM's native frames, so without
    // the bound the recursion below overflows the stack long before the call depth bound.
    try on_stack(640 << 10, struct {
        fn run() anyerror!void {
            inline for (.{ false, true }) |reg| {
                if (!reg or build_options.register_vm) {
                    var e = try Engine.init(std.testing.allocator);
                    defer e.deinit();
                    try register_std(&e);
                    const src =
                        \\function mk(n) { var o = {}; Object.defineProperty(o, 'v', { get: function () { return n ? mk(n - 1).v + 1 : 0; } }); return o; }
                        \\function vo(n) { return { valueOf: function () { return n ? (vo(n - 1) - 0) + 1 : 0; } }; }
                        \\function st(n) { var o = {}; Object.defineProperty(o, 'v', { set: function (x) { if (n) st(n - 1).v = x; } }); return o; }
                        \\var r = [];
                        \\function t(name, f) { try { var v = f(); r.push(name + ':' + v); } catch (e) { r.push(name + ':' + (e instanceof RangeError && e.message === 'Maximum call stack size exceeded')); } }
                        \\t('getter', function () { return mk(250).v; });
                        \\t('valueOf', function () { return vo(250) - 0; });
                        \\t('setter', function () { st(250).v = 1; return 'set'; });
                        \\console.log(r.join(' '), mk(3).v, vo(3) - 0);
                    ;
                    (if (reg) e.run_register(src) else e.run_script(src)) catch |err| {
                        std.debug.print("small-stack run failed: {s}: {s}\n", .{ @errorName(err), e.err_message orelse "" });
                        return err;
                    };
                    // Each either finishes (a release build's frames are small) or stops with the
                    // RangeError, never a crash.
                    const line = e.console.items[0];
                    for ([_][]const u8{ "getter:", "valueOf:", "setter:" }, [_][]const u8{ "250", "250", "set" }) |name, done| {
                        const at = std.mem.indexOf(u8, line, name).? + name.len;
                        const rest = line[at..];
                        try std.testing.expect(std.mem.startsWith(u8, rest, done) or std.mem.startsWith(u8, rest, "true"));
                    }
                    try std.testing.expect(std.mem.endsWith(u8, line, " 3 3"));
                }
            }
        }
    }.run);
}

test "at the heap budget, cycles still collect and a refused concatenation is a catchable RangeError on both backends" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_heap_bytes_max(16 << 20);
            const run = struct {
                fn f(en: *Engine, src: []const u8) !void {
                    return if (reg) en.run_register(src) else en.run_script(src);
                }
            }.f;
            // Cyclic garbage up to the budget: refcounting cannot free it, the collector must.
            try run(&e, "try { for (var i = 0; ; i++) { var a = { s: 'x' + i }, b = { a: a }; a.b = b; } } catch (e) { console.log(e instanceof RangeError); }");
            try std.testing.expectEqualStrings("true", e.console.items[0]);
            e.collect();
            try std.testing.expect(e.heap_bytes_live() < (4 << 20));
            // A concatenation the budget refuses mid-loop is catchable, on the register VM too.
            try run(&e, "var keep = []; try { for (var n = 0; ; n++) keep.push('y'.repeat(500) + n); } catch (e) { console.log(e instanceof RangeError, keep.length > 1000); } keep = null; console.log('on');");
            try std.testing.expectEqualStrings("true true", e.console.items[0]);
            try std.testing.expectEqualStrings("on", e.console.items[1]);
        }
    }
}

test "a host's own stack bounds (a fiber's) set where native recursion stops" {
    const ta = std.testing.allocator;
    const src =
        \\var d = 0; function rec(n) { d = n; return [1].map(function () { return rec(n + 1); })[0]; }
        \\try { rec(0); console.log('no'); } catch (e) { console.log(e instanceof RangeError, d); }
    ;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var depths: [2]u32 = undefined;
            for (0..2) |k| {
                var e = try Engine.init(ta);
                defer e.deinit();
                try register_std(&e);
                // Tight bounds around this frame: the run enters inside them, and the reserve
                // leaves at most ~72 KiB for native recursion.
                const here = @frameAddress();
                if (k == 0) e.set_stack_bounds(.{ here - (200 << 10), here + (1 << 20) });
                if (reg) try e.run_register(src) else try e.run_script(src);
                const line = e.console.items[0];
                try std.testing.expect(std.mem.startsWith(u8, line, "true "));
                depths[k] = try std.fmt.parseInt(u32, line[5..], 10);
            }
            try std.testing.expect(depths[0] < depths[1]);
        }
    }
}

test "a property key past its bound, an object count past its bound and a store past the budget are catchable RangeErrors, never dropped writes" {
    const ta = std.testing.allocator;
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            var e = try Engine.init(ta);
            defer e.deinit();
            try register_std(&e);
            e.set_heap_bytes_max(32 << 20);
            // A key table bound the 70,000 distinct keys below meet (the default holds 2M).
            e.set_atom_count_max(@intCast(e.atom_usage().count + 30000));
            const src =
                \\var big = 'k'.repeat(1 << 17), o = {};
                \\try { o[big] = 1; console.log('no'); } catch (e) { console.log('long', e instanceof RangeError, e.message, Object.keys(o).length); }
                \\o['k'.repeat(1000)] = 2; console.log('ok', o['k'.repeat(1000)]);
                \\var keep = [], n = 0;
                \\try { for (var j = 0; j < 40; j++) { keep.push('a,'.repeat(60000).split(',')); n++; } } catch (e) { console.log('objects', e instanceof RangeError, n > 0); }
                \\keep = null;
                \\var ms = [], q = 0;
                \\try { for (q = 0; q < 70000; q++) { if (q % 1000 === 0) ms.push({}); ms[ms.length - 1]['key' + q] = q; } } catch (e) { console.log('store', e instanceof RangeError); }
                \\var last = ms.pop(); ms = null; var has = 0; for (var k in last) has++; console.log('kept', has === q % 1000);
            ;
            if (reg) try e.run_register(src) else try e.run_script(src);
            const want = [_][]const u8{ "long true Property key too long 0", "ok 2", "objects true true", "store true", "kept true" };
            try std.testing.expectEqual(want.len, e.console.items.len);
            for (want, e.console.items) |w, g| try std.testing.expectEqualStrings(w, g);
            const u = e.atom_usage();
            try std.testing.expect(u.count > 0 and u.bytes > 0);
            // At the default budget a split loop's 2.4M strings fit: the object count bound
            // (gc_object_max, 2^24) sits past the byte budget's reach.
            var d = try Engine.init(ta);
            defer d.deinit();
            try register_std(&d);
            const objs = "var keep = [], n = 0; try { for (var j = 0; j < 40; j++) { keep.push('a,'.repeat(60000).split(',')); n++; } } catch (e) { console.log(e instanceof RangeError, e.message); } console.log(n);";
            if (reg) try d.run_register(objs) else try d.run_script(objs);
            try std.testing.expectEqualStrings("40", d.console.items[d.console.items.len - 1]);
        }
    }
}

test "heavy natives charge their work to the budget, so a loop over them ends like a loop over instructions" {
    const ta = std.testing.allocator;
    const setup = "var a = []; for (var i = 0; i < 6000; i++) a.push(i); var big = 'abcdefgh'.repeat(16384); var obj = []; for (var i = 0; i < 2000; i++) obj.push({ k: i, s: 'x' + i }); var js = JSON.stringify(obj); var s = a.join(','); ";
    inline for (.{ false, true }) |reg| {
        if (!reg or build_options.register_vm) {
            for ([_][]const u8{ "a.join(',')", "s.split(',')", "a.slice().sort()", "big.replaceAll('c', 'C')", "big.replace('c', 'C')", "JSON.parse(js)", "JSON.stringify(obj)", "'abcdefgh'.repeat(65536)" }) |op| {
                var e = try Engine.init(ta);
                defer e.deinit();
                try register_std(&e);
                e.budget = 4_000_000;
                // 1000 calls fit in 4M fuel uncharged (a few instructions each); charged, they do not.
                const src = try std.fmt.allocPrint(ta, "{s}for (var r = 0; r < 1000; r++) {{ {s}; }} console.log('done');", .{ setup, op });
                defer ta.free(src);
                const r = if (reg) e.run_register(src) else e.run_script(src);
                r catch |err| {
                    try std.testing.expectEqual(error.FuelExhausted, err);
                    continue;
                };
                std.debug.print("not charged: {s}\n", .{op});
                return error.TestUnexpectedResult;
            }
            // A single large parse keeps most of the default budget.
            var d = try Engine.init(ta);
            defer d.deinit();
            try register_std(&d);
            const one = "var o = []; for (var i = 0; i < 20000; i++) o.push({ k: i, s: 'x' + i }); var t = JSON.stringify(o); console.log(JSON.parse(t).length, t.length > 400000);";
            if (reg) try d.run_register(one) else try d.run_script(one);
            try std.testing.expectEqualStrings("20000 true", d.console.items[0]);
            try std.testing.expect(d.budget - d.tick_fuel < d.budget / 2);
        }
    }
}

test "the default sort converts each element once, so a long array sorts in constant scratch, stably" {
    const ta = std.testing.allocator;
    try expect_logged(ta,
        \\var a = []; for (var i = 0; i < 60000; i++) a.push((i * 7919) % 60000);
        \\var r = a.sort(); console.log(r.length, r[0], r[1], r[59999]);
        \\console.log([3, 1, undefined, 10, 2, 'b', 'a', null].sort().join('|'));
        \\var n = 0, objs = [['b', 1], ['a', 2], ['b', 0], ['a', 1]].map(function (p) { return { toString: function () { n++; return p[0]; }, k: p[1] }; });
        \\console.log(objs.sort().map(function (o) { return String(o) + o.k; }).join(), n);
        \\var t = [{ toString: function () { throw new Error('ts'); } }, 1]; try { t.sort(); } catch (e) { console.log('threw', e.message, t.length); }
    , &.{ "60000 0 1 9999", "1|10|2|3|a|b||", "a2,a1,b1,b0 8", "threw ts 2" });
}
