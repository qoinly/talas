//! The public Zig facade. Consumers import only what this file re-exports: the
//! engine, the value model, the host registration types, and the C ABI.

const engine = @import("engine.zig");
const value = @import("value.zig");

pub const Engine = engine.Engine;
pub const RunError = engine.RunError;
pub const NativeFn = value.NativeFn;
pub const Value = value.Value;
pub const Object = value.Object;

/// The C ABI export surface. Re-exported here so a Zig consumer can reach it.
pub const c_abi = @import("c_abi.zig");

// A comptime root forces c_abi to be analyzed in a library build, so its
// `export fn`s are emitted even though no Zig code references them.
comptime {
    _ = c_abi;
}
