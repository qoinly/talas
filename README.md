# talas

A bounded, embeddable JavaScript engine in pure Zig.

Zero dependencies, deterministic, memory-safe. Every bound is real and
loud: source is capped at 64 KiB, execution is fuel-metered
(`error.FuelExhausted`, a stuck script cannot hold the host), and every
runtime structure is sized for app scripts - overflow is an error, never
silent truncation. Two interchangeable backends (a stack VM and a register
VM) compile from one source tree; `zig build test` gates both.

## Embedding

A host imports one module and touches only its facade (`src/root.zig`):

```zig
const talas = @import("talas");
```

A C host uses the flat ABI in `src/c_abi.zig` instead (`talas_create`,
`talas_run`, `talas_run_pending`, `talas_console_line`, ...) - the same
engine with no Zig on the host side.

### The loop: hold a function, call it, read state

```zig
var eng = try talas.Engine.init(gpa);
defer eng.deinit();
try talas.register_std(&eng);

// Modules resolve through YOUR hook - the engine never touches the
// filesystem and never parses a specifier.
eng.set_module_resolver(my_resolver, @ptrCast(&my_table));
try eng.run_module("app:main");

// Module bindings are not globals: read exports explicitly. OWNED.
const tick = eng.module_export("app:main", "tick") orelse return error.NoTick;
defer eng.release(tick);

// Dispatch it as often as you like - state persists on the engine.
for (0..3) |_| {
    const label = try eng.call(tick, &.{});
    defer eng.release(label);
    std.debug.print("{s}\n", .{talas.string_bytes(label).?});
    try eng.run_pending_jobs(); // drain microtasks at your own cadence
}
```

`Engine.call` is a tick of its own: fresh fuel budget, fresh scratch arena,
fresh console and diagnostic per call; `err_message` is meaningful only when
a call returns an error. It is safe between runs at a drained point (a
pending microtask is a real `PendingJobs` error, never a corruption); from
inside a native, use the host's own re-entry instead. Generator and async
callees are `NotCallable`. At most `call_args_max` arguments - more is a
real error in every build mode.

For a finer job cadence than `run_pending_jobs`, `has_pending_jobs` peeks
and `run_one_job` drains exactly one microtask. A promise that rejects with
no handler by drain time reaches the hook set with
`set_unhandled_rejection_handler` instead of vanishing.

To hot-reload a graph, call `eng.invalidate_modules()` then `run_module`
again: an unchanged entry short-circuits and re-reads nothing, so a host
whose dependency sources changed must drop the cache first. Values you still
hold across the reload - a `module_export`'d function, a `define_global`'d
object - stay live (records release only their own refs), so the old code
keeps running until you re-fetch the new binding.

### Marshaling

Immediates need no engine: `Value.num`, `Value.from_bool`, `Value.undef`,
`Value.nul`, and the readers `as_number`, `as_bool`, `is`, `is_truthy`.
Heap values go through the engine:

| call | ownership |
|---|---|
| `eng.make_string(bytes)` / `make_object()` / `make_array(vals)` | returns OWNED (release it); `make_array` dups its BORROWED input |
| `eng.call(...)` / `eng.module_export(...)` | returns OWNED |
| `eng.get_property(obj, name)` / `talas.array_at(v, i)` | BORROWED - read or `talas.hold` it before the slot changes |
| `talas.array_len(v)` | the element count, or null for a non-array |
| `talas.string_bytes(v)` | a zero-copy alias, valid while a ref is held |
| `eng.set_property(obj, name, v)` | `v` transfers on success; on error the caller still owns it |
| `talas.hold(v)` / `eng.release(v)` | the dup/drop pair for anything kept across ticks |

A native registered with `eng.define_native(name, fn)` receives its `ctx` as
`*talas.Host`: cast it and stage a catchable JS error with
`host.throw_error(.type_error, "...")`.

### Rules that keep teardown clean

- Release every OWNED value before `eng.deinit()` - the Debug leak asserts
  at teardown are the oracle that your ownership stayed balanced.
- One engine is one thread; N engines coexist independently.
- Call `eng.collect()` at your own quiet points if long-lived JS builds
  reference cycles; a call-only host never crosses the run boundary where
  cycle collection otherwise runs.
- Inject the clock with `eng.set_time(ms)` - the engine takes no wall time
  of its own, so runs stay deterministic.

### Budgets you can read back

The walls are compile-time constants a host can name -
`talas.info.instruction_budget` (fuel per run) and `talas.info.arena_bytes`
(scratch per run) - and the spend is observable after each run:
`eng.fuel_used()`, `eng.gc_heap_peak()`, `eng.gc_object_count()`. Metering a
tenant script is a read, not a guess.

The module resolver contract and cache semantics live in the doc comments on
`talas.ModuleResolveFn` and `Engine.run_module`.
