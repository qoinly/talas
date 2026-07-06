# talas

A pure-Zig JavaScript engine: zero dependencies, deterministic, memory-safe,
fuel-metered, with real runtime bounds on every untrusted input. Two
interchangeable backends (a stack VM and a register VM) compile from one
source tree; `zig build test` gates both.

## Embedding

A host imports one module and touches only its facade (`src/root.zig`):

```zig
const talas = @import("talas");
```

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

The module resolver contract and cache semantics live in the doc comments on
`talas.ModuleResolveFn` and `Engine.run_module`.
