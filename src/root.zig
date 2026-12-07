//! The public Zig facade. Consumers import only what this file re-exports: the
//! engine, the value model, the host registration types, and the C ABI.

const engine = @import("engine.zig");
const value = @import("value.zig");
const limits = @import("limits.zig");
const lexer = @import("lexer.zig");
const inspect = @import("inspect.zig");
const gc = @import("gc.zig");
const host = @import("host.zig");

pub const Engine = engine.Engine;
pub const RunError = engine.RunError;
// Module embedding surface: a host registers a resolver (the engine does
// no I/O and never interprets specifier syntax) and runs a graph by its
// entry specifier via Engine.run_module.
pub const ModuleResolved = engine.module.Resolved;
pub const ModuleResolveFn = engine.module.ResolveFn;
// Host-global registrars: every host global is opt-in (the engine builds none). A host
// calls these after Engine.init; register_std is the default bundle (console + Math +
// the intrinsic prototypes), or call the individual registrars for a smaller surface.
pub const register_console = engine.register_console;
pub const register_math = engine.register_math;
pub const register_base64 = engine.register_base64;
pub const register_object_proto = engine.register_object_proto;
pub const register_array_proto = engine.register_array_proto;
pub const register_string_proto = engine.register_string_proto;
pub const register_prototypes = engine.register_prototypes;
pub const register_std = engine.register_std;
pub const register_arraybuffer = engine.register_arraybuffer;
pub const register_regexp = engine.register_regexp;
pub const NativeFn = value.NativeFn;
pub const Value = value.Value;
pub const Object = value.Object;

// The value-marshaling facade for an embedder; each fn states OWNED or BORROWED.
// Immediate constructors and reads (num, from_bool, as_number, is, kind, ...)
// stay on Value; the engine-bound ones (make_string / make_object / make_array /
// get_property / set_property / release, alongside call / module_export) are
// Engine methods.

/// A registered native casts its ctx to *Host and stages a JS error through
/// host.throw_error - the loud-error surface an embedder's builders need.
pub const Host = host.Host;

/// Dup a Value the host keeps across ticks (a stored callback, app state); a
/// no-op on immediates. Balance it with Engine.release.
pub fn hold(v: Value) void {
    gc.dup(v);
}

/// The bytes of a string Value, a zero-copy alias valid while a ref is held;
/// null for a non-string.
pub fn string_bytes(v: Value) ?[]const u8 {
    return if (v.is(.string)) v.as(value.String).bytes else null;
}

/// The length of an array Value; null for a non-array.
pub fn array_len(v: Value) ?u32 {
    return if (v.is(.array)) @intCast(v.as(value.Array).items.len) else null;
}

/// Element i of an array Value, BORROWED; null for a non-array or i past the
/// end. Read or hold it before the array is mutated.
pub fn array_at(v: Value, i: u32) ?Value {
    if (!v.is(.array)) return null;
    const items = v.as(value.Array).items;
    return if (i < items.len) items[i] else null;
}

// M3 register-VM spike bench (throwaway; reverted if the gate fails).
pub const register_spike_compare = @import("regspike.zig").compare;

/// The lexer oracle a REPL host uses for syntax highlighting and `.tokens`: the
/// token kinds and a best-effort, allocation-free span pass over source bytes.
/// Exposed here so a host never imports lexer.zig directly.
pub const TokenKind = lexer.TokenKind;
pub const Span = lexer.Span;
pub const tokenize_spans = lexer.tokenize_spans;

/// The bounded value inspector a REPL host uses to echo a completion value:
/// render(buf, value) writes an ASCII rendering into buf (sized to
/// inspect_bytes_max) and returns its length. Distinct from the coercive
/// value.to_string - it quotes strings and brackets arrays.
pub const render = inspect.render;
pub const inspect_bytes_max: usize = limits.inspect_bytes_max;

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
