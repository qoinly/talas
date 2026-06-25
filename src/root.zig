//! The public Zig facade. Consumers import only what this file re-exports: the
//! engine, the value model, the host registration types, and the C ABI.

const engine = @import("engine.zig");
const value = @import("value.zig");
const limits = @import("limits.zig");
const lexer = @import("lexer.zig");

pub const Engine = engine.Engine;
pub const RunError = engine.RunError;
pub const NativeFn = value.NativeFn;
pub const Value = value.Value;
pub const Object = value.Object;

/// The lexer oracle a REPL host uses for syntax highlighting and `.tokens`: the
/// token kinds and a best-effort, allocation-free span pass over source bytes.
/// Exposed here so a host never imports lexer.zig directly.
pub const TokenKind = lexer.TokenKind;
pub const Span = lexer.Span;
pub const tokenize_spans = lexer.tokenize_spans;

/// Read-only build and resource facts for a host banner. A host reads these
/// through the facade rather than importing limits.zig, keeping the engine/host
/// wall intact. All comptime-known, so the banner costs no runtime work.
pub const info = struct {
    pub const version = "0.0.0";
    pub const arena_bytes: u32 = limits.arena_bytes;
    pub const instruction_budget: u64 = limits.instruction_budget;
};

/// The C ABI export surface. Re-exported here so a Zig consumer can reach it.
pub const c_abi = @import("c_abi.zig");

// A comptime root forces c_abi to be analyzed in a library build, so its
// `export fn`s are emitted even though no Zig code references them.
comptime {
    _ = c_abi;
}
