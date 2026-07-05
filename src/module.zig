//! Module metadata shared by both compilers and the engine's module
//! linker. These are plain data types: the compilers emit them from
//! compile_module, the engine consumes them to wire cells.
//! Everything a Meta references lives in the module's durable Program
//! arena - never in parser memory (compile_module deep-copies).

const std = @import("std");
const bc = @import("bytecode.zig");
const value = @import("value.zig");

/// Which backend compiled a cached chunk (dual-backend chunks differ).
pub const Backend = enum(u8) { register, stack };

pub const CacheToken = struct {
    content_hash: u64, // Wyhash over the SOURCE bytes, never mtime
    format_version: u32,
    backend: Backend,

    pub fn eql(a: CacheToken, b: CacheToken) bool {
        return a.content_hash == b.content_hash and
            a.format_version == b.format_version and
            a.backend == b.backend;
    }
};

/// evaluating is set at PUSH onto the evaluate stack - the cycle guard;
/// a record enters the stack at most once.
pub const Status = enum { linking, linked, evaluating, evaluated };

/// The engine reads and copies both slices AFTER the hook returns and
/// before the resolver is invoked again, so they must stay valid until
/// the next resolver call (or the end of the run) - never in a stack
/// frame the hook unwinds.
pub const Resolved = struct {
    key: []const u8,
    source: []const u8,
};

/// referrer_key is "" only for the entry request. Null: the specifier
/// does not resolve. Specifier syntax is entirely host business.
pub const ResolveFn = *const fn (
    ctx: *anyopaque,
    specifier: []const u8,
    referrer_key: []const u8,
) ?Resolved;

/// Never crosses engines: the chunk bakes per-engine atoms and warms
/// per-engine inline caches.
pub const Record = struct {
    key: []const u8,
    status: Status,
    depth: u32,
    token: CacheToken,
    program: *bc.Program, // owns the init ref
    meta: Meta,
    // Maps every export name to its cell; each entry holds one ref.
    // Aliasing names share one cell, and indirect entries (re-exports,
    // exports of imports) share the dep record's cell the same way.
    exports: std.StringHashMapUnmanaged(*value.Cell) = .empty,
    // Aligned with meta.imports: named/default_ dup the dep's cell;
    // namespace holds a fresh cell filled at evaluate.
    import_cells: []*value.Cell = &.{},
    // Aligned with meta.requests; entries alias the dep records' keys
    // (safe: invalidation is always all-or-nothing).
    request_keys: []const []const u8 = &.{},
    namespace: value.Value = value.Value.undef, // one retained ref when built
};

pub const ImportKind = enum { named, default_, namespace };

/// One import binding of a module. local_slot is the module chunk local
/// the engine seeds with the resolved cell.
pub const ImportDescriptor = struct {
    request: u32, // index into Meta.requests
    export_name: []const u8, // "default" for default_; "" for namespace
    local_slot: u32,
    kind: ImportKind,
};

/// One EXPORTED SLOT (not one name): the local at local_slot is boxed and
/// its cell is the export cell. `names` are every export name aliasing
/// this slot - `export { a, a as b }` yields one binding with two names,
/// ONE cell. A binding whose local_slot sits below the chunk's
/// import_count is IMPORT-ALIASED (`export { a }` of an imported a): the
/// engine maps its names to the dep's live cell and mints nothing.
pub const ExportBinding = struct {
    local_slot: u32,
    names: []const []const u8,
};

/// `export { source_name as export_name } from requests[request]` -
/// no local binding; the engine resolves it by fixpoint at link.
pub const ReExport = struct {
    request: u32,
    source_name: []const u8,
    export_name: []const u8,
};

/// Compiler output beside the Chunk. EVERY ImportDecl - including the
/// bare side-effect `import 'spec';` - and every named_from re-export
/// contributes a requests[] entry; a bare import has zero descriptors
/// but fully participates in link + evaluate ordering.
pub const Meta = struct {
    requests: []const []const u8,
    imports: []const ImportDescriptor,
    export_bindings: []const ExportBinding,
    re_exports: []const ReExport,
};
