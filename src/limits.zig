//! Hard upper bounds for everything driven by untrusted script input.
//!
//! A hostile or accidental script fails fast against a fixed ceiling rather
//! than exhausting memory or the native stack. Input-driven overruns surface
//! as errors; the invariants these bounds guarantee are checked with asserts.

pub const source_bytes_max: u32 = 64 * 1024;
pub const token_count_max: u32 = 16 * 1024;
pub const ast_node_max: u32 = 16 * 1024;
pub const parse_depth_max: u32 = 128;
pub const json_depth_max: u32 = 64;
pub const const_pool_max: u32 = 4 * 1024;
pub const array_len_max: u32 = 256;
pub const proto_max: u32 = 256;
pub const capture_max: u32 = 64;
pub const local_slot_max: u32 = 256;
pub const code_len_max: u32 = 64 * 1024;
pub const value_stack_max: u32 = 1024;
pub const call_args_max: u32 = 16;
pub const call_depth_max: u32 = 64;
pub const locals_total_max: u32 = 2048;

/// Fail-fast ceiling on live GC objects. A bound on the heap, not a target; a
/// runaway allocation loop hits this instead of exhausting memory.
pub const gc_object_max: u32 = 1 << 20;

/// One fuel unit per instruction. A deterministic budget bounds an infinite
/// loop without a wall clock.
pub const instruction_budget: u64 = 10_000_000;

/// One fixed scratch arena, sized once at startup and reset between runs.
pub const arena_bytes: u32 = 4 * 1024 * 1024;

comptime {
    if (value_stack_max < parse_depth_max) @compileError("value_stack_max too small");
    if (locals_total_max < local_slot_max) @compileError("locals_total_max too small");
}
