//! The public Zig facade. Consumers import only what this file re-exports: the
//! engine, the value model, and the host registration types.

const engine = @import("engine.zig");
const value = @import("value.zig");

pub const Engine = engine.Engine;
pub const RunError = engine.RunError;
pub const NativeFn = value.NativeFn;
pub const Value = value.Value;
pub const Object = value.Object;
