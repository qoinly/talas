//! Hard upper bounds for everything driven by untrusted script input.
//!
//! A hostile or accidental script fails fast against a fixed ceiling rather
//! than exhausting memory or the native stack. Input-driven overruns surface
//! as errors; the invariants these bounds guarantee are checked with asserts.

pub const source_bytes_max: u32 = 64 * 1024;
/// Sized above one-token-per-byte of a maximal source, so the source cap is
/// the gate a user can actually hit and this stays the backstop (a dense
/// legal file used to die on tokens at ~49 KiB, under the advertised cap).
pub const token_count_max: u32 = 1 << 17;
/// Expression nodes only (statements ride the token bound). Sized so any
/// legal maximal source fits; ultra-dense expression soup still hits it as
/// a real check.
pub const ast_node_max: u32 = 1 << 15;
pub const parse_depth_max: u32 = 128;
/// JSON nesting: JSON.parse, JSON.stringify and a parse reviver each recurse once per level
/// (a few hundred bytes of native stack a level), and a deeper text or value is a RangeError.
/// Real API payloads nest a few dozen levels; 512 leaves wide room within an 8 MB stack.
pub const json_depth_max: u32 = 512;

/// The longest string the engine makes (bytes), by default: a longer one is a catchable
/// RangeError ("Invalid string length"), so a doubling loop stops long before memory does. A
/// host may lower or raise it (Engine.set_string_bytes_max).
pub const string_bytes_max: usize = 64 << 20;

/// The longest text JSON.stringify writes (bytes), by default: past it the call throws a
/// RangeError. A host may change it (Engine.set_json_text_bytes_max). The string bound, since
/// the text becomes one string (a million-row array serializes to tens of megabytes).
pub const json_text_bytes_max: usize = string_bytes_max;

/// The most bytes an engine's heap holds at once, by default: its objects, strings and their
/// payloads, object slots, array elements and buffers count. An allocation past it is refused
/// and the script sees a catchable RangeError, so many strings each under string_bytes_max
/// cannot together grow the process without bound. A host may change it
/// (Engine.set_heap_bytes_max).
pub const heap_bytes_max: u64 = 256 << 20;

/// How far past the heap budget the engine may go while it builds an Error object, so the
/// RangeError reporting the budget can always be made (the script itself never may).
pub const heap_grace_bytes: u64 = 1 << 20;

/// Captured console output, by default: a run keeps at most console_bytes_max bytes of lines
/// (then one marker line and nothing more), and a line over console_line_bytes_max keeps its
/// head and a truncation note. A host may change both (Engine.set_console_limits).
pub const console_bytes_max: usize = 4 << 20;
pub const console_line_bytes_max: usize = 64 << 10;

/// Native recursion - JSON nesting, a native calling back into the VM, a getter, setter or
/// valueOf the VM runs re-entrantly - stops this far above the thread stack's real low end
/// (bytes), with a catchable RangeError ("Maximum call stack size exceeded") instead of a stack
/// overflow. The reserve covers the deepest frames between two checks and the error's own work.
/// The bounds come from the OS (see stack_bounds.zig); a host may also cap the depth below its
/// entry (Engine.set_native_stack_bytes_max).
pub const native_stack_reserve_bytes: usize = 128 << 10;

/// Where the thread's stack bounds cannot be known: how much native stack a run may use below
/// its engine entry (bytes). A release build's JSON level takes ~0.4 KiB, so json_depth_max
/// fits well inside it.
pub const native_stack_fallback_bytes: usize = 384 << 10;
/// Literals are pooled per occurrence (no dedup), so this must cover a dense
/// legal source's every literal. Bounded above by the register backend's u16
/// constant operand.
pub const const_pool_max: u32 = 1 << 15;
/// The RUNTIME array length cap, a sanity bound past the heap budget's reach (2^26 elements is
/// 512 MiB of Values; the budget, charged per element as an array grows, ends real growth well
/// before it). Exceeding it is a REAL RangeError, never a silent saturation.
pub const array_len_max: u32 = 1 << 26;
/// The most elements an array method copies out of a non-array receiver (an array-like
/// object) before it runs: past it the copy is cut there (an 8 MiB snapshot), so a length like
/// Infinity or 2^32 on an object with a few keys stays cheap.
pub const array_like_snapshot_max: u32 = 1 << 20;
/// The PARSE-TIME array literal cap: the register backend's r_make_array
/// carries the element count in a u16, and megabyte source literals are a
/// pathology, not a use case.
pub const array_literal_max: u32 = 4096;
pub const proto_max: u32 = 256;

/// Fail-fast ceiling on case clauses (including default) in one switch. A switch past
/// this many clauses is rejected at parse instead of emitting an unbounded dispatch chain.
pub const switch_case_max: u32 = 1024;

/// Fail-fast ceiling on live interned property-key atoms. A pinned atom lives for the
/// engine; a data atom (a computed or JSON key) is freed between runs once no live object
/// carries it (Heap.collect_atoms), so a warm engine parsing many responses keyed by id
/// recovers its table instead of filling it for good. A flood of distinct keys within one
/// run hits this (as a catchable RangeError) instead of growing the table without bound.
pub const atom_count_max: u32 = 1 << 21;
/// The atoms kept back from data keys (AtomTable.intern_data): room for the engine's own
/// names once data has filled the table, so a refusal can still mint its RangeError.
pub const atom_reserve: u32 = 4096;
/// The live data atoms at which a run's start sweeps the table (Heap.collect_atoms); after a
/// sweep the next comes at twice what survived, so a sweep's walk of the heap stays amortized.
pub const atom_sweep_min: u32 = 1 << 15;

/// The longest property key the engine interns (bytes), and the most key text the atom table
/// holds in all: past either, the key is refused as a catchable RangeError. Pinned atoms are
/// never freed (data atoms are, between runs), so these keep a script's keys from growing the
/// process for good (an embedder can watch Engine.atom_usage and recycle the engine as the
/// pinned part fills).
pub const atom_key_bytes_max: usize = 64 << 10;
pub const atom_bytes_max: u64 = 16 << 20;

/// Fail-fast ceiling on distinct SYMBOL property keys. Like atoms they are
/// engine-durable (the table pins each keyed symbol), so a loop minting fresh
/// symbol keys hits this instead of growing the table without bound.
pub const symbol_key_max: u32 = 1 << 12;

/// Ceiling on the engine-durable string-literal pool. A string literal is interned so a
/// repeated literal reuses one heap String; past this many distinct literals a fresh
/// uncached String is built (graceful - no error, just no dedup).
pub const string_pool_max: u32 = 1 << 14;

/// Object model (hidden classes). An object keeps a shared shape (the transition tree, its
/// keys' depth) for its first shape_props_max own keys, then moves to dictionary mode: its own
/// shape holding every key in one hash plus their order, grown in place (value.zig,
/// to_dictionary). property_count_max bounds own properties on one object in either mode; past
/// it an add is a thrown RangeError, never a dropped write, and the heap budget usually ends
/// growth well before it. shape_depth_max (the parent-walk assert backstop) stays >= the shared
/// shapes' depth. shape_count_max bounds total LIVE shape cells; shapes are deduplicated by
/// transition, so distinct layouts hit this instead of growing without bound.
pub const shape_props_max: u32 = 128;
pub const property_count_max: u32 = 1 << 24;
pub const shape_depth_max: u32 = 1024;
pub const shape_count_max: u32 = 1 << 16;
/// A shape past this many properties builds a lazy atom->slot table so lookup stays
/// O(1) instead of walking the parent chain.
pub const shape_hashed_threshold: u32 = 8;
/// Fail-fast ceiling on property inline-cache sites in one chunk (one per
/// get_prop/set_prop). Sites scale with code length, so this stays below the practical
/// code_len_max site count and a pathological chunk hits it instead of growing the IC.
pub const ic_site_max: u32 = code_len_max;
/// N-way width of the own-property inline cache (get AND set). 4 covers the common 2-4
/// distinct shapes at a polymorphic site (poly_shape rotates 3, one way to spare); the
/// (N+1)th distinct shape stops warming but the warmed ways stay hot - only the extra
/// shape falls back to the bounded shape find_slot. Comptime-unrolled in the hot path, so
/// it is kept small. Holds only ids+slots: cross-compile-trivial, ref-free.
pub const ic_poly_ways: u32 = 4;
/// Bounds the prototype-chain walk in get_prop. Intrinsic prototypes have a null proto
/// (depth 1) in this subset, so this is an asserted backstop like shape_depth_max.
pub const proto_chain_max: u32 = 64;
pub const capture_max: u32 = 64;
pub const local_slot_max: u32 = 256;
pub const code_len_max: u32 = 64 * 1024;
pub const value_stack_max: u32 = 2048;
/// One bound for every way arguments reach a call: literal lists reject at
/// parse, spread/apply/bound concat throw a REAL RangeError past it - never
/// a silent clamp. Sized for app-scale variadics; kept well under
/// local_slot_max since parameters land in frame slots.
pub const call_args_max: u32 = 64;
/// Sized for app-scale recursion (tree walks, recursive renders). Effective
/// depth is min(frames, locals pool / a frame's slots, value stack), and
/// every axis fails loud - a lean frame reaches the full frame count inside
/// the locals pool. The pool itself stays put: the register file is
/// zero-initialized per run, so growing it taxes every small script.
pub const call_depth_max: u32 = 256;
pub const locals_total_max: u32 = 2048;

/// Fail-fast ceiling on simultaneously active exception handlers (open try regions) per
/// VM. A pathologically deep try nesting hits this instead of growing the handler stack.
pub const handler_stack_max: u32 = 256;

/// Ceiling on the string atob / btoa take (bytes). Larger input throws a RangeError instead of
/// sizing a buffer from script-controlled length.
pub const base64_input_max: u32 = 1 << 24;

/// Fail-fast ceiling on live GC objects, a sanity bound past the heap budget's reach (every
/// cell is charged to the budget, so a runaway allocation loop meets the budget first; at
/// 2^24 cells the smallest still exceed the default 256 MiB). Past it a new cell is a RangeError.
pub const gc_object_max: u32 = 1 << 24;

/// Fail-fast ceiling on queued microtask jobs. A runaway job-enqueuing chain
/// hits this instead of growing the queue without bound.
pub const job_queue_max: u32 = 1 << 16;

/// Fail-fast ceiling on reactions parked on one pending promise. Kept below
/// job_queue_max so settling a promise can never overflow the job queue.
pub const promise_reactions_max: u32 = 1 << 14;

/// Fail-fast ceiling on microtasks drained in one tick. A job may enqueue more
/// jobs, so an unbounded chain (or an infinite then-loop) hits this.
pub const microtask_drain_max: u64 = 1 << 20;

/// Ceiling on promises tracked as unhandled rejections awaiting report. Tracking
/// is best-effort (the rejection itself must still succeed), so at the cap a
/// further unhandled rejection goes unreported rather than growing the list.
pub const unhandled_max: u32 = job_queue_max;

/// The RegExp engine. Each cap is a fail-fast runtime check (SyntaxError at compile,
/// a thrown RangeError at match), never an assert-only bound: the matcher must stay
/// linear and finite on any pattern/input pair in every build mode.
pub const regexp_pattern_max: u32 = 8 * 1024;
pub const regexp_prog_max: u32 = 4 * 1024;
pub const regexp_group_max: u32 = 32;
pub const regexp_class_max: u32 = 64;
pub const regexp_depth_max: u32 = 32;
pub const regexp_repeat_max: u32 = 256;
pub const regexp_input_max: u32 = 1 << 20;
/// Total Pike VM closure visits per match. The structural bound is already
/// program x input (each pc enters a thread list once per position); this budget
/// converts the worst-case corner of that product into a fast error instead of a
/// seconds-long stall.
pub const regexp_steps_max: u64 = 1 << 26;

/// The fuel a caught throw costs, and each frame its unwind pops: minting an Error and unwinding
/// take hundreds of instructions' time, so a loop that faults and catches meets the budget in
/// wall time comparable to one that only computes (a 10M budget then still allows ~38k caught
/// throws).
pub const fuel_per_throw: u64 = 256;
pub const fuel_per_unwound_frame: u64 = 16;
/// Fuel a heavy native charges for its work, about a sixteenth of its measured time in
/// instructions (an instruction is ~4 ns): a loop over big natives then meets a 10M budget within
/// about half a second of CPU, not minutes, while a script that round-trips megabytes of JSON
/// keeps most of its budget. Per element (join, split part, default sort) and per byte divisors.
pub const native_work_per_element: u64 = 3;
pub const native_bytes_per_work: u64 = 24; // replace/replaceAll input
pub const native_repeat_bytes_per_work: u64 = 128; // repeat/pad output
pub const json_parse_work_per_8_bytes: u64 = 3; // JSON.parse: 3 units per 8 input bytes
pub const json_stringify_bytes_per_work: u64 = 10; // JSON.stringify output

/// One fuel unit per instruction. A deterministic budget bounds an infinite
/// loop without a wall clock.
pub const instruction_budget: u64 = 10_000_000;
/// The most a host may raise that budget to (Engine.set_instruction_budget clamps to it): about
/// an hour of dispatch, still a bound, and the ceiling the VMs' fuel assertions hold to.
pub const instruction_budget_max: u64 = 1 << 40;

/// One fixed scratch arena, sized once at startup and reset between runs.
pub const arena_bytes: u32 = 4 * 1024 * 1024;

/// Module-graph bounds, real checks at link. Each module also obeys
/// source_bytes_max, so total graph source is bounded without a separate
/// byte budget.
pub const module_count_max: u32 = 1024;
pub const module_depth_max: u32 = 128;

/// The REPL value inspector (the completion echo). Each axis bounds the render so
/// a deep, wide, or huge value cannot overrun the host's fixed buffer or the work
/// stack: array nesting shown, elements shown per array, and total output bytes.
pub const inspect_depth_max: u32 = 8;
pub const inspect_items_max: u32 = 100;
pub const inspect_bytes_max: u32 = 2 * 1024;
/// Hard ceiling on values visited in one render. A shared (non-cyclic) array DAG
/// can re-reference a sub-array, so depth and item caps bound work only
/// exponentially; the renderer stops at the output-byte cap, and this is the
/// asserted backstop for that bound (kept above any byte-bounded walk).
pub const inspect_nodes_max: u32 = 2 * inspect_bytes_max;

comptime {
    if (value_stack_max < parse_depth_max) @compileError("value_stack_max too small");
    if (locals_total_max < local_slot_max) @compileError("locals_total_max too small");
    if (shape_depth_max < shape_props_max) @compileError("shape walk under the shared-shape depth");
    if (const_pool_max > 1 << 16) @compileError("const index escapes the u16 operand");
    if (ic_poly_ways < 2) @compileError("ic_poly_ways must be polymorphic (>= 2)");
    if (ic_poly_ways > 8) @compileError("ic_poly_ways too wide for an unrolled hit scan");
}
