//! Module metadata shared by both compilers and the engine's module
//! linker. These are plain data types: the compilers emit them from
//! compile_module, the engine consumes them to wire cells.
//! Everything a Meta references lives in the module's durable Program
//! arena - never in parser memory (compile_module deep-copies).

const std = @import("std");

/// Which backend compiled a cached chunk (dual-backend chunks differ).
pub const Backend = enum(u8) { register, stack };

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
