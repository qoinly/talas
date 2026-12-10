//! The GC heap primitive: the GCHeader every managed object embeds, one intrusive
//! list threading all live objects, and a Heap that links new objects on, tracks
//! the live count and bytes allocated, and bounds the object count. Reference
//! counting (dup/drop) and the cycle collector are built on this primitive.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");
const value = @import("value.zig");
const atom = @import("atom.zig");
const bc = @import("bytecode.zig");

const Value = value.Value;

/// Per-object state the cycle collector cycles through during trial deletion.
pub const Color = enum(u2) { white, gray, black, purple };

/// Up to 64 managed object kinds; the kind tells free_object which type to cast
/// a bare *GCHeader back to.
pub const ObjKind = enum(u6) {
    object,
    array,
    string,
    symbol,
    closure,
    weak_ref,
    promise,
    coroutine,
    combinator,
    finalization_registry,
    // Raw mutable bytes for ArrayBuffer. Leaf cell; payload is []u8 charged to the GC heap.
    byte_buffer,
    // A single-slot heap box (value.Cell) holding one Value: the shared mutable binding a
    // closure captures when it reassigns an outer-function local. Refcounted; its one GC
    // child is its Value.
    cell,
    // A two-slot heap box (value.Accessor) holding a property's getter and setter. Refcounted;
    // its two GC children are `get` and `set`. Never wrapped in a user-facing Value.
    accessor,
    // Last: keeps the one-for-one cast to value.Kind (shape is also last there). A
    // Shape is GC-managed/refcounted but never wrapped in a user-facing Value.
    shape,
};

pub const Flags = packed struct(u8) {
    color: Color,
    kind: ObjKind,
};

pub const GCHeader = struct {
    ref_count: u32,
    flags: Flags,
    next: ?*GCHeader = null,
    prev: ?*GCHeader = null,

    pub fn color(self: *const GCHeader) Color {
        return self.flags.color;
    }

    pub fn kind(self: *const GCHeader) ObjKind {
        return self.flags.kind;
    }

    pub fn set_color(self: *GCHeader, c: Color) void {
        self.flags.color = c;
    }
};

/// Recovers the owning object from a bare *GCHeader off the intrusive live list.
/// `header` is field 0 of every object and the heap allocates each at its natural
/// alignment, so the @alignCast is sound. It is needed because a 32-bit target
/// types the list pointer below the object's alignment (the embeddable wedge
/// requires wasm32 to compile).
pub fn parent_of(comptime T: type, header: *GCHeader) *T {
    assert(@intFromPtr(header) % @alignOf(T) == 0);
    const aligned: *align(@alignOf(T)) GCHeader = @alignCast(header);
    return @fieldParentPtr("header", aligned);
}

comptime {
    assert(@bitSizeOf(Flags) == 8);
    assert(@sizeOf(GCHeader) <= 24);
}

pub const Error = error{
    TooManyObjects,
    // The atom table (hung off the heap) hit atom_count_max while interning a
    // property key; a heap-level resource ceiling alongside TooManyObjects.
    TooManyAtoms,
    // The symbol-key table hit symbol_key_max distinct symbol property keys.
    TooManySymbolKeys,
    // Object-model ceilings: one object exceeded property_count_max own properties,
    // or the engine exceeded shape_count_max distinct live shapes.
    PropertyCountExceeded,
    TooManyShapes,
    OutOfMemory,
};

/// The collection trigger floor: cycle collection runs once the live cell bytes
/// have grown this far above their level at the last collection. It adapts upward
/// when a collection frees little and back down when it frees a lot.
pub const gc_threshold_min: u64 = 1 << 20;
pub const gc_threshold_max: u64 = 256 << 20;

/// A fired finalizer awaiting dispatch: the registry's callback (an owned ref)
/// and the registered held value (moved out of the cell). Both are owned by the
/// heap until the engine drains them into the job queue, which makes them
/// EXTERNAL roots - the trial-deletion collector never decrements them, so a
/// queued finalizer's callback and held value cannot be collected mid-flight.
pub const PendingFinalizer = struct {
    cleanup: Value,
    held: Value,
};

pub const NativeMeta = struct {
    name: []const u8,
    length: f64,
};

pub const NativeOverride = struct {
    value: Value,
    flags: u8,
    order: u64,
};

pub const NativeProp = enum { length, name };

const NativePropKey = struct {
    fn_key: usize,
    prop: NativeProp,
};

fn native_key(fn_ptr: value.NativeFn) usize {
    return @intFromPtr(fn_ptr);
}

// A fresh heap cell of type T: `header` as given, every other field its declared default, else
// zero; a field neither can fill (a non-null pointer) is left for the constructor, which must set it.
fn blank(comptime T: type, header: GCHeader) T {
    const info = @typeInfo(T).@"struct";
    var out: T = undefined;
    inline for (info.field_names, info.field_types, info.field_attrs) |name, ty, attr| {
        if (attr.@"comptime") continue;
        if (comptime std.mem.eql(u8, name, "header")) {
            out.header = header;
        } else if (attr.defaultValue(ty)) |d| {
            @field(out, name) = d;
        } else if (comptime !zero_enums_valid(ty)) {
            @compileError(@typeName(T) ++ "." ++ name ++ " has no default and holds an enum with no 0 tag: zero would be no valid value, so give it a default");
        } else if (comptime zeroable(ty)) {
            @field(out, name) = std.mem.zeroes(ty);
        }
    }
    return out;
}

// Whether every enum a zeroed T holds (directly, in a struct field or an array) zeroes to a valid
// tag: one of its tags is 0, or it is non-exhaustive.
fn zero_enums_valid(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .@"enum" => |e| blk: {
            if (e.mode != .exhaustive) break :blk true;
            for (e.field_values) |v| if (v == 0) break :blk true;
            break :blk false;
        },
        .@"struct" => |st| blk: {
            for (st.field_types) |ft| if (!zero_enums_valid(ft)) break :blk false;
            break :blk true;
        },
        .array => |a| zero_enums_valid(a.child),
        else => true,
    };
}

// Whether std.mem.zeroes can make a T: not a non-null single or many pointer, at any depth.
fn zeroable(comptime T: type) bool {
    return switch (@typeInfo(T)) {
        .pointer => |p| switch (p.size) {
            .slice => p.sentinel() == null or p.child == u8,
            .c => true,
            .one, .many => p.attrs.@"allowzero",
        },
        .@"struct" => |st| blk: {
            for (st.field_types) |ft| if (!zeroable(ft)) break :blk false;
            break :blk true;
        },
        .array => |a| zeroable(a.child),
        .@"union", .@"fn", .@"opaque", .frame, .@"anyframe", .type, .comptime_int, .comptime_float, .enum_literal, .noreturn, .undefined, .null => false,
        else => true,
    };
}

pub const Heap = struct {
    gpa: std.mem.Allocator,
    // The string-length bound (value.new_string refuses longer, as error.OutOfMemory) and the
    // mark it left: set on a refusal, so the out-of-memory is known to be a length refusal and is
    // turned into the script's catchable RangeError (cleared by whoever does).
    string_bytes_max: usize = limits.string_bytes_max,
    string_refused: bool = false,
    // The heap's byte budget: bytes_allocated (cells, string and buffer payloads, object slots,
    // array elements) may not pass it. A charged allocation past it is refused before it is made
    // (admit) and marks budget_refused, so the caller's out-of-memory becomes the script's
    // catchable RangeError. While the engine builds an Error (budget_grace, Host.make_error) it
    // may go limits.heap_grace_bytes past, so that error can always be made.
    bytes_max: u64 = limits.heap_bytes_max,
    budget_refused: bool = false,
    // Set when a count bound (limits.gc_object_max) refused a cell: the RangeError's message.
    count_refused: ?[]const u8 = null,
    budget_grace: bool = false,
    // The JSON.stringify text bound (builtins/json.zig).
    json_text_bytes_max: usize = limits.json_text_bytes_max,
    // The interned property-key table (engine-durable, NOT GC-managed). Hung off the
    // heap because the heap is already threaded to every object-creating site; freed
    // wholesale at deinit, after the leak asserts (its bytes are not GC-charged).
    atoms: atom.AtomTable = .{},
    // collect_atoms runs at a run's start once this many data atoms are live.
    atom_sweep_at: u32 = limits.atom_sweep_min,
    // The engine-durable string-literal pool: bytes -> the one interned heap String for
    // that literal (the pool owns one ref each). A repeated literal reuses it instead of
    // rebuilding a String per execution. Keyed by the String's own bytes; freed at
    // deinit. Like shapes, these are internal/durable, so user_live_count excludes them.
    string_pool: std.StringHashMapUnmanaged(*value.String) = .{},
    // The global symbol registry backing Symbol.for / Symbol.keyFor: a key string -> the one
    // registered Symbol (the registry OWNS one ref each). Engine-durable like string_pool;
    // keyed on each symbol's own description bytes, freed at deinit. Internal, so
    // user_live_count excludes it.
    symbol_registry: std.StringHashMapUnmanaged(*value.Symbol) = .{},
    // Symbol property keys: pointer-identity Symbol -> tagged u32 key (the table
    // OWNS one ref each, engine-durable like the registry above), plus the lazily
    // minted well-known singleton keys. Internal, so user_live_count excludes them.
    symbol_keys: value.SymbolKeys = .{},
    well_known: [value.WellKnown.count]?u32 = @splat(null),
    // Object-model state (hung off the heap for the same reason as atoms). The
    // shape_hash is a NON-OWNING transition index (parent_id,key_atom,flags)->child,
    // pruned in free_cell's .shape arm; next_shape_id is monotonic and never reused
    // (the IC identity); root_shape is the engine-rooted empty-object shape (lazy);
    // shape_count bounds live shape cells.
    shape_hash: std.AutoHashMapUnmanaged(value.PropKey, *value.Shape) = .{},
    next_shape_id: u64 = 0,
    root_shape: ?*value.Shape = null,
    shape_count: u32 = 0,
    // Intrinsic prototypes, engine-rooted and OWNING, indexed by @intFromEnum(Kind).
    // Only .object/.array/.string are populated (their opt-in registrars); the rest
    // stay null so an unregistered proto makes `x.foo` a clean undefined / TypeError.
    // The heap owns one ref each and drops them at deinit (like root_shape); they are
    // external roots the collector never decrefs, so a held proto survives collection.
    kind_proto: [@typeInfo(value.Kind).@"enum".field_names.len]?*value.Object = @splat(null),
    // Static metadata for native function values. Names are code-owned literals; the table
    // lets compact native Value slots answer `name`/`length` without boxing every function.
    native_meta: std.AutoHashMapUnmanaged(usize, NativeMeta) = .{},
    // Sparse own data props created only when a configurable virtual native prop is deleted
    // and then assigned. The normal built-in path stays compact and allocation-free.
    native_overrides: std.AutoHashMapUnmanaged(NativePropKey, NativeOverride) = .{},
    next_native_override_order: u64 = 2,
    native_deleted: std.AutoHashMapUnmanaged(NativePropKey, void) = .{},
    list: ?*GCHeader = null,
    weak_list: ?*value.WeakRef = null,
    // Every FinalizationRegistry, threaded so a freed object can find the cells
    // watching it (mirrors weak_list).
    fin_list: ?*value.FinalizationRegistry = null,
    // Finalizers that fired and await the engine draining them into jobs.
    pending_finalizers: std.ArrayListUnmanaged(PendingFinalizer) = .empty,
    // True during the cycle collector's free phase, when finalizers are not
    // fired (a cycle-collected target is best-effort - see free_cell).
    collecting: bool = false,
    live_count: u32 = 0,
    bytes_allocated: u64 = 0,
    // The GC-heap high-water mark. bytes_allocated returns to baseline after a run
    // frees its garbage, so the peak is the deterministic low-resource signal the
    // bench reports (a string moved from the arena to the heap shows here, not in
    // the arena footprint).
    bytes_allocated_peak: u64 = 0,
    gc_threshold: u64 = gc_threshold_min,
    bytes_at_last_collection: u64 = 0,

    pub fn init(gpa: std.mem.Allocator) Heap {
        return .{ .gpa = gpa };
    }

    pub fn register_native_meta(
        self: *Heap,
        fn_ptr: value.NativeFn,
        name: []const u8,
        length: f64,
    ) !void {
        assert(name.len > 0);
        assert(length >= 0);
        try self.native_meta.put(
            self.gpa,
            native_key(fn_ptr),
            .{ .name = name, .length = length },
        );
    }

    pub fn native_metadata(self: *const Heap, fn_ptr: value.NativeFn) ?NativeMeta {
        return self.native_meta.get(native_key(fn_ptr));
    }

    pub fn native_prop_from_name(name: []const u8) ?NativeProp {
        if (std.mem.eql(u8, name, "length")) return .length;
        if (std.mem.eql(u8, name, "name")) return .name;
        return null;
    }

    pub fn native_prop_deleted(
        self: *const Heap,
        fn_ptr: value.NativeFn,
        prop: NativeProp,
    ) bool {
        return self.native_deleted.contains(.{ .fn_key = native_key(fn_ptr), .prop = prop });
    }

    pub fn native_prop_present(
        self: *const Heap,
        fn_ptr: value.NativeFn,
        prop: NativeProp,
    ) bool {
        if (self.native_overrides.contains(.{ .fn_key = native_key(fn_ptr), .prop = prop }))
            return true;
        return !self.native_prop_deleted(fn_ptr, prop);
    }

    pub fn delete_native_prop(self: *Heap, fn_ptr: value.NativeFn, prop: NativeProp) !bool {
        const key = NativePropKey{ .fn_key = native_key(fn_ptr), .prop = prop };
        if (self.native_overrides.get(key)) |entry| {
            if (entry.flags & value.attr_configurable == 0) return false;
        }
        if (self.native_overrides.fetchRemove(key)) |entry| drop(self, entry.value.value);
        try self.native_deleted.put(self.gpa, key, {});
        return true;
    }

    pub fn restore_native_prop(self: *Heap, fn_ptr: value.NativeFn, prop: NativeProp) void {
        _ = self.native_deleted.remove(.{ .fn_key = native_key(fn_ptr), .prop = prop });
    }

    pub fn native_override(
        self: *const Heap,
        fn_ptr: value.NativeFn,
        prop: NativeProp,
    ) ?NativeOverride {
        return self.native_overrides.get(.{ .fn_key = native_key(fn_ptr), .prop = prop });
    }

    pub fn set_native_override(
        self: *Heap,
        fn_ptr: value.NativeFn,
        prop: NativeProp,
        v: Value,
        flags: u8,
    ) !void {
        assert(flags & value.attr_accessor == 0); // a virtual is always a data property
        assert(self.next_native_override_order >= 2);
        const key = NativePropKey{ .fn_key = native_key(fn_ptr), .prop = prop };
        dup(v);
        if (self.native_overrides.getPtr(key)) |slot| {
            const old = slot.value;
            const order = slot.order;
            slot.* = .{ .value = v, .flags = flags, .order = order };
            drop(self, old);
            _ = self.native_deleted.remove(key);
            return;
        }
        const order = self.next_native_override_order;
        self.native_overrides.put(
            self.gpa,
            key,
            .{ .value = v, .flags = flags, .order = order },
        ) catch |err| {
            drop(self, v);
            return err;
        };
        self.next_native_override_order += 1;
        _ = self.native_deleted.remove(key);
    }

    /// Live USER cells: the total minus internal cells - the shape cells (root + shared
    /// hidden classes) and the interned string-literal pool. Both are durable
    /// implementation detail, so the no-leak invariant the tests assert is about user
    /// objects; a leaked internal cell is caught instead by the live_count == 0 assert
    /// at deinit.
    pub fn user_live_count(self: *const Heap) u32 {
        const internal = self.shape_count + self.string_pool.count() +
            self.symbol_registry.count() + self.symbol_keys.count();
        assert(self.live_count >= internal);
        return self.live_count - internal;
    }

    /// Whether `extra` more bytes fit the heap's budget, without marking a refusal: for an
    /// allocation the engine can do without (a lookup table).
    pub inline fn fits(self: *const Heap, extra: u64) bool {
        return self.bytes_allocated +| extra <= self.bytes_max;
    }

    /// Whether `extra` more bytes fit the heap's budget; refused (marking budget_refused) when
    /// not. Called before a charged allocation is made.
    pub inline fn admit(self: *Heap, extra: u64) Error!void {
        // The common case is one compare inline; the grace and the refusal live out of line, so
        // the hot allocation paths stay small.
        if (self.bytes_allocated +| extra <= self.bytes_max) return;
        return self.admit_past_max(extra);
    }

    noinline fn admit_past_max(self: *Heap, extra: u64) Error!void {
        if (self.budget_grace and self.bytes_allocated +| extra <= self.bytes_max +| limits.heap_grace_bytes) return;
        self.budget_refused = true;
        return error.OutOfMemory;
    }

    /// Charge `extra` newly-allocated bytes against the GC-heap total and advance
    /// the high-water mark. Used for both the cell (create) and a String's owned
    /// byte payload, so the peak reflects real heap memory, not just cell counts.
    pub fn account_alloc(self: *Heap, extra: u64) void {
        self.bytes_allocated += extra;
        if (self.bytes_allocated > self.bytes_allocated_peak) {
            self.bytes_allocated_peak = self.bytes_allocated;
        }
    }

    /// The message of the limit that refused the allocation behind an out-of-memory - a string
    /// past string_bytes_max or the heap budget - clearing the mark; null when none did (a real
    /// out-of-memory). Whoever turns the refusal into the script's RangeError takes it.
    pub fn take_refusal(self: *Heap) ?[]const u8 {
        if (self.string_refused) {
            self.string_refused = false;
            return "Invalid string length";
        }
        if (self.budget_refused) {
            self.budget_refused = false;
            return "Out of memory: the heap budget is spent";
        }
        if (self.atoms.refused) |msg| {
            self.atoms.refused = null;
            return msg;
        }
        if (self.count_refused) |msg| {
            self.count_refused = null;
            return msg;
        }
        return null;
    }

    /// Start a run or a job with no refusal mark left from an earlier one.
    /// Free the data atoms no live shape carries (atom.AtomTable.Kind.data): walk every
    /// live shape, mark the atoms it holds (its added key, or a dictionary's every key), and
    /// sweep the rest. Only between runs, when a data atom can sit nowhere but a shape (an
    /// unreachable object not yet collected keeps its keys a run longer, harmlessly).
    /// Best-effort: without memory for the marks nothing is freed.
    pub fn collect_atoms(self: *Heap) void {
        if (self.atoms.data_count == 0) return;
        self.atoms.sweep_room(self.gpa) catch return;
        const live = self.gpa.alloc(bool, self.atoms.names.items.len) catch return;
        defer self.gpa.free(live);
        @memset(live, false);
        var cur = self.list;
        while (cur) |h| : (cur = h.next) {
            if (h.flags.kind != .shape) continue;
            const s = parent_of(value.Shape, h);
            if (s.dict) |dk| {
                for (dk.keys.items) |k| if (!value.is_symbol_key(k)) {
                    live[k] = true;
                };
            } else if (s.parent != null and !value.is_symbol_key(s.key_atom)) live[s.key_atom] = true;
        }
        _ = self.atoms.sweep(self.gpa, live);
        // The next sweep once the data atoms double again (at least atom_sweep_min).
        self.atom_sweep_at = @max(limits.atom_sweep_min, self.atoms.data_count * 2);
    }

    pub fn clear_refusals(self: *Heap) void {
        self.string_refused = false;
        self.budget_refused = false;
        self.atoms.refused = null;
        self.count_refused = null;
    }

    /// A non-empty list at teardown is a leaked object - a missing drop.
    pub fn deinit(self: *Heap) void {
        // Drop queued finalizers the host never drained. Dropping a callback or
        // held value can free more objects and fire further finalizers, so loop
        // until the queue stays empty (bounded by the objects that can fire).
        var drained: u32 = 0;
        while (self.pending_finalizers.pop()) |pf| {
            assert(drained < limits.gc_object_max);
            drained += 1;
            drop(self, pf.cleanup);
            drop(self, pf.held);
        }
        self.pending_finalizers.deinit(self.gpa);
        var native_overrides = self.native_overrides.valueIterator();
        while (native_overrides.next()) |entry| drop(self, entry.value);
        self.native_overrides.clearRetainingCapacity();
        // Drop the engine-rooted intrinsic prototypes (their native-fn slots are
        // immediates; their owning shape chains release back toward root_shape). Before
        // root_shape, since a proto's shapes own root as their chain's parent.
        for (&self.kind_proto) |*slot| if (slot.*) |p| {
            slot.* = null;
            drop(self, Value.ref(p));
        };
        // A constructor global and its prototype form a reference cycle (Object.prototype
        // <-> prototype.constructor) rooted only through kind_proto; with those roots now
        // released the cycle is unreachable, so a final collection reclaims it before the
        // leak asserts. Acyclic prototypes already freed above, leaving this a no-op for them.
        collect_cycles(self);
        // Drop the pool's ref on each interned literal (a leaf String); any still
        // referenced by a global was already dropped at engine.deinit, so these reach 0.
        var sit = self.string_pool.valueIterator();
        while (sit.next()) |s| drop(self, Value.ref(s.*));
        // Drop the registry's ref on each Symbol.for symbol (a leaf cell, like a pooled
        // literal). Its key aliases the symbol's own description bytes, freed with the cell -
        // not touched here; the map structure frees after the leak asserts.
        var symit = self.symbol_registry.valueIterator();
        while (symit.next()) |s| drop(self, Value.ref(s.*));
        // Drop the symbol-key table's ref on each keyed symbol (leaf cells; any
        // shape still holding a tagged key was itself freed above).
        for (self.symbol_keys.symbols.items) |s| drop(self, Value.ref(s));
        // The engine-rooted empty shape is the heap's own cell: by here all user
        // objects (and thus their child shapes) are freed, so root is a leaf whose
        // drop reclaims exactly one cell. Drop it before the leak asserts.
        if (self.root_shape) |r| {
            self.root_shape = null;
            drop(self, Value.ref(r));
        }
        assert(self.shape_hash.count() == 0); // every child shape pruned itself at free
        assert(self.shape_count == 0);
        assert(self.list == null);
        assert(self.weak_list == null);
        assert(self.fin_list == null);
        assert(self.live_count == 0);
        assert(self.bytes_allocated == 0);
        // The atom table, shape-hash, and string pool are engine-durable side tables;
        // their structures free after the leak asserts (the pool's String VALUES were
        // dropped above, and its keys alias those freed Strings' bytes - not freed here).
        self.shape_hash.deinit(self.gpa);
        self.string_pool.deinit(self.gpa);
        self.symbol_registry.deinit(self.gpa);
        self.symbol_keys.map.deinit(self.gpa);
        self.symbol_keys.symbols.deinit(self.gpa);
        self.native_overrides.deinit(self.gpa);
        self.native_deleted.deinit(self.gpa);
        self.native_meta.deinit(self.gpa);
        self.atoms.deinit(self.gpa);
    }

    /// The engine-rooted empty-object shape (no properties, no proto), created lazily
    /// so Heap.init stays infallible. The heap holds one rooting ref, dropped at
    /// deinit; every fresh object starts here and transitions away as keys are added.
    pub fn root_shape_of(self: *Heap) Error!*value.Shape {
        if (self.root_shape) |r| return r;
        const r = try self.create(value.Shape, .shape);
        self.shape_count += 1;
        r.id = self.next_shape_id;
        r.parent = null;
        r.parent_id = 0;
        r.key_atom = 0;
        r.key_flags = 0;
        r.proto = null;
        r.slot_index = 0;
        r.prop_count = 0;
        r.hashed = null;
        r.hashed_bytes = 0;
        r.dict = null;
        self.next_shape_id += 1;
        self.root_shape = r;
        return r;
    }

    /// A new object enters at ref_count 1 (the creating reference) and at the
    /// list head. T's first field must be `header`, so a bare *GCHeader from the
    /// list recovers it. This charges the cell only; a String adds its byte
    /// payload via account_alloc so the heap total reflects real memory.
    pub fn create(self: *Heap, comptime T: type, obj_kind: ObjKind) Error!*T {
        comptime assert_headered(T);
        if (self.live_count >= limits.gc_object_max) {
            self.count_refused = "Too many objects";
            return error.TooManyObjects;
        }
        try self.admit(@sizeOf(T));
        const obj = try self.gpa.create(T);
        // The whole cell starts defined, so a field its constructor forgets is a default or zero,
        // never the allocator's leftover bytes.
        obj.* = blank(T, .{
            .ref_count = 1,
            .flags = .{ .color = .white, .kind = obj_kind },
            .next = self.list,
            .prev = null,
        });
        if (self.list) |head| head.prev = &obj.header;
        self.list = &obj.header;
        self.live_count += 1;
        self.account_alloc(@sizeOf(T));
        assert(obj.header.ref_count == 1);
        assert(self.list == &obj.header);
        assert(self.live_count <= limits.gc_object_max);
        return obj;
    }

    // Typed cell free for the header-list mechanism tests; the production free
    // path is drop -> free_subgraph -> free_cell, kind-dispatched off the header.
    fn destroy(self: *Heap, comptime T: type, obj: *T) void {
        comptime assert_headered(T);
        assert(self.live_count > 0);
        assert(self.bytes_allocated >= @sizeOf(T));
        self.unlink(&obj.header);
        self.live_count -= 1;
        self.bytes_allocated -= @sizeOf(T);
        self.gpa.destroy(obj);
    }

    fn unlink(self: *Heap, header: *GCHeader) void {
        assert(header != header.next);
        assert(header != header.prev);
        if (header.prev) |p| {
            p.next = header.next;
        } else {
            assert(self.list == header);
            self.list = header.next;
        }
        if (header.next) |n| n.prev = header.prev;
        // Detach the links so the iterative free walk cannot follow a stale edge.
        header.next = null;
        header.prev = null;
    }

    /// Frees a cell's payload and the cell itself. The caller has already
    /// unlinked it and decremented its children; this only reclaims memory.
    fn free_cell(self: *Heap, header: *GCHeader) void {
        assert(self.live_count > 0);
        // Null any weak references to this object before its memory is reclaimed.
        // A weak_ref can itself be the target of another weak_ref, so it is not
        // exempt from this pass.
        if (self.weak_list != null) {
            self.null_weak_refs_to(header);
        }
        // A watched object dies: on the refcount path fire its finalizers; during
        // a collection only null the watching cells (best-effort: a callback/held
        // freed in the same pass cannot run). Either way the cell.target must stop
        // pointing at the freed header, or a reused address could spuriously match
        // it - the same invariant null_weak_refs_to keeps for weak refs.
        if (self.fin_list != null) {
            if (self.collecting)
                self.clear_fin_cells_for(header)
            else
                self.fire_finalizers_for(header);
        }
        switch (header.kind()) {
            .object => {
                const obj: *value.Object = parent_of(value.Object, header);
                // Deref-free: bill slots.len, NOT obj.shape.prop_count - the shape ref
                // was already decremented (drop_children / the collector) and may be
                // freed by the time this cell is reclaimed.
                const slots_bytes = obj.slots.len * @sizeOf(value.Value);
                self.gpa.free(obj.slots);
                assert(self.bytes_allocated >= @sizeOf(value.Object) + slots_bytes);
                self.bytes_allocated -= @sizeOf(value.Object) + slots_bytes;
                self.gpa.destroy(obj);
            },
            .array => {
                const arr: *value.Array = parent_of(value.Array, header);
                self.gpa.free(arr.items);
                const bytes = @sizeOf(value.Array) + @as(u64, arr.charged) * @sizeOf(Value);
                assert(self.bytes_allocated >= bytes);
                self.bytes_allocated -= bytes;
                self.gpa.destroy(arr);
            },
            .closure => {
                const clo: *value.Closure = parent_of(value.Closure, header);
                self.gpa.free(clo.captures);
                // Drop this closure's ref on the program that owns its bytecode; the
                // program (and its arena) free once no closure references it.
                if (clo.program) |p| p.release();
                assert(self.bytes_allocated >= @sizeOf(value.Closure));
                self.bytes_allocated -= @sizeOf(value.Closure);
                self.gpa.destroy(clo);
            },
            .weak_ref => {
                const wr: *value.WeakRef = parent_of(value.WeakRef, header);
                self.unlink_weak(wr);
                assert(self.bytes_allocated >= @sizeOf(value.WeakRef));
                self.bytes_allocated -= @sizeOf(value.WeakRef);
                self.gpa.destroy(wr);
            },
            .promise => {
                const p: *value.Promise = parent_of(value.Promise, header);
                p.reactions.deinit(self.gpa);
                assert(self.bytes_allocated >= @sizeOf(value.Promise));
                self.bytes_allocated -= @sizeOf(value.Promise);
                self.gpa.destroy(p);
            },
            .coroutine => {
                const coro: *value.Coroutine = parent_of(value.Coroutine, header);
                self.gpa.free(coro.saved_locals);
                self.gpa.free(coro.saved_stack);
                assert(self.bytes_allocated >= @sizeOf(value.Coroutine));
                self.bytes_allocated -= @sizeOf(value.Coroutine);
                self.gpa.destroy(coro);
            },
            .combinator => {
                const c: *value.CombinatorState = parent_of(value.CombinatorState, header);
                self.gpa.free(c.slots);
                assert(self.bytes_allocated >= @sizeOf(value.CombinatorState));
                self.bytes_allocated -= @sizeOf(value.CombinatorState);
                self.gpa.destroy(c);
            },
            .finalization_registry => {
                const Reg = value.FinalizationRegistry;
                const reg: *Reg = parent_of(Reg, header);
                self.unlink_fin(reg);
                // The caller already decremented cleanup and each held value; only
                // the cells buffer (and the cell itself) remain to reclaim.
                reg.cells.deinit(self.gpa);
                assert(self.bytes_allocated >= @sizeOf(value.FinalizationRegistry));
                self.bytes_allocated -= @sizeOf(value.FinalizationRegistry);
                self.gpa.destroy(reg);
            },
            .string => {
                const s: *value.String = parent_of(value.String, header);
                if (s.view()) |ab| {
                    // A view of a shared append buffer: the last view frees the buffer.
                    assert(ab.refs > 0);
                    ab.refs -= 1;
                    if (ab.refs == 0) {
                        const charged = ab.data.len + @sizeOf(value.AppendBuf);
                        assert(self.bytes_allocated >= charged);
                        self.bytes_allocated -= charged;
                        self.gpa.free(ab.data);
                        self.gpa.destroy(ab);
                    }
                } else {
                    self.gpa.free(s.bytes);
                }
                const payload = if (s.view() == null) s.bytes.len else 0; // a view's bytes are the buffer's
                assert(self.bytes_allocated >= @sizeOf(value.String) + payload);
                self.bytes_allocated -= @sizeOf(value.String) + payload;
                self.gpa.destroy(s);
            },
            .symbol => {
                const sym: *value.Symbol = parent_of(value.Symbol, header);
                // The optional description is owned bytes (charged in new_symbol); free it
                // with the cell. A symbol holds no GC child, so there is nothing else to drop.
                const payload = if (sym.desc) |d| d.len else 0;
                if (sym.desc) |d| self.gpa.free(d);
                assert(self.bytes_allocated >= @sizeOf(value.Symbol) + payload);
                self.bytes_allocated -= @sizeOf(value.Symbol) + payload;
                self.gpa.destroy(sym);
            },
            .byte_buffer => {
                const b: *value.ByteBuffer = parent_of(value.ByteBuffer, header);
                const payload = b.bytes.len;
                self.gpa.free(b.bytes);
                assert(self.bytes_allocated >= @sizeOf(value.ByteBuffer) + payload);
                self.bytes_allocated -= @sizeOf(value.ByteBuffer) + payload;
                self.gpa.destroy(b);
            },
            .cell => {
                const c: *value.Cell = parent_of(value.Cell, header);
                // The caller already decremented the one Value child (drop_children / the
                // collector); only the cell itself remains to reclaim.
                assert(self.bytes_allocated >= @sizeOf(value.Cell));
                self.bytes_allocated -= @sizeOf(value.Cell);
                self.gpa.destroy(c);
            },
            .accessor => {
                const a: *value.Accessor = parent_of(value.Accessor, header);
                // The caller already decremented the two Value children (get + set); only the
                // cell itself remains to reclaim.
                assert(self.bytes_allocated >= @sizeOf(value.Accessor));
                self.bytes_allocated -= @sizeOf(value.Accessor);
                self.gpa.destroy(a);
            },
            .shape => {
                const shp: *value.Shape = parent_of(value.Shape, header);
                // Prune the NON-OWNING shape_hash entry DEREF-FREE via the denormalized
                // parent_id: the parent may already be freed, so we must not read
                // shp.parent. ids are never reused, so the key cannot false-collide.
                // The root (parent == null) was never inserted.
                if (shp.parent != null) _ = self.shape_hash.remove(.{
                    .parent_id = shp.parent_id,
                    .key_atom = shp.key_atom,
                    .flags = shp.key_flags,
                });
                if (shp.hashed) |*h| h.deinit(self.gpa);
                if (shp.dict) |dk| {
                    dk.keys.deinit(self.gpa);
                    dk.flags.deinit(self.gpa);
                    self.gpa.destroy(dk);
                }
                assert(self.shape_count > 0);
                self.shape_count -= 1;
                assert(self.bytes_allocated >= @sizeOf(value.Shape) + shp.hashed_bytes);
                self.bytes_allocated -= @sizeOf(value.Shape) + shp.hashed_bytes;
                self.gpa.destroy(shp);
            },
        }
        self.live_count -= 1;
    }

    // Links a WeakRef onto the heap's weak list (newest first) so a target free
    // can reach it. register_weak owns the link fields.
    pub fn register_weak(self: *Heap, wr: *value.WeakRef) void {
        assert(wr != self.weak_list);
        wr.prev_weak = null;
        wr.next_weak = self.weak_list;
        if (self.weak_list) |head| head.prev_weak = wr;
        self.weak_list = wr;
        assert(self.weak_list == wr);
    }

    fn unlink_weak(self: *Heap, wr: *value.WeakRef) void {
        assert(wr != wr.next_weak);
        assert(wr != wr.prev_weak);
        if (wr.prev_weak) |p| {
            p.next_weak = wr.next_weak;
        } else {
            assert(self.weak_list == wr);
            self.weak_list = wr.next_weak;
        }
        if (wr.next_weak) |n| n.prev_weak = wr.prev_weak;
        wr.next_weak = null;
        wr.prev_weak = null;
    }

    /// Threads a FinalizationRegistry onto fin_list. The heap owns the link
    /// fields, set here from a fresh (unlinked) registry.
    pub fn register_fin(self: *Heap, reg: *value.FinalizationRegistry) void {
        assert(reg != self.fin_list);
        reg.prev_fin = null;
        reg.next_fin = self.fin_list;
        if (self.fin_list) |head| head.prev_fin = reg;
        self.fin_list = reg;
        assert(self.fin_list == reg);
    }

    fn unlink_fin(self: *Heap, reg: *value.FinalizationRegistry) void {
        assert(reg != reg.next_fin);
        assert(reg != reg.prev_fin);
        if (reg.prev_fin) |p| {
            p.next_fin = reg.next_fin;
        } else {
            assert(self.fin_list == reg);
            self.fin_list = reg.next_fin;
        }
        if (reg.next_fin) |n| n.prev_fin = reg.prev_fin;
        reg.next_fin = null;
        reg.prev_fin = null;
    }

    /// When `target` is freed on the refcount path, fire the cells watching it:
    /// queue each registry's cleanup with the cell's held value and null the cell
    /// (fire-once, and the callback is never handed the dead target). Called only
    /// when not collecting, so the queued callback and held - now external roots -
    /// cannot be collected mid-flight.
    fn fire_finalizers_for(self: *Heap, target: *GCHeader) void {
        assert(self.fin_list != null);
        assert(!self.collecting);
        var node = self.fin_list;
        var seen: u32 = 0;
        while (node) |reg| : (node = reg.next_fin) {
            assert(seen < self.live_count);
            seen += 1;
            for (reg.cells.items) |*cell| {
                if (cell.target != target) continue;
                // Move held into the queue only if it was taken; on OOM the cell
                // keeps held (freed when the registry frees), so nothing is freed
                // mid-walk - a reentrant free here could free this very registry.
                if (self.queue_finalizer(reg.cleanup, cell.held)) cell.held = Value.undef;
                cell.target = null;
            }
        }
    }

    // Nulls every cell watching `target` without firing - used during a
    // collection, where the target dies but its finalizer is best-effort skipped.
    // Nulling keeps the cell from later matching a reused address (the held value
    // stays owned by the cell and is dropped when the registry frees).
    fn clear_fin_cells_for(self: *Heap, target: *GCHeader) void {
        assert(self.fin_list != null);
        assert(self.collecting);
        var node = self.fin_list;
        var seen: u32 = 0;
        while (node) |reg| : (node = reg.next_fin) {
            assert(seen < self.live_count);
            seen += 1;
            for (reg.cells.items) |*cell| {
                if (cell.target == target) cell.target = null;
            }
        }
    }

    // Queues a fired finalizer (the registry's cleanup + the cell's held value),
    // returning true once the queue OWNS held. Appends first, then dups cleanup -
    // so on OOM nothing is dropped (a drop here could reenter free_subgraph and
    // free the registry being walked). The finalizer is then lost (best-effort)
    // and held stays owned by its cell.
    fn queue_finalizer(self: *Heap, cleanup: Value, held: Value) bool {
        assert(!self.collecting);
        const entry: PendingFinalizer = .{ .cleanup = cleanup, .held = held };
        self.pending_finalizers.append(self.gpa, entry) catch return false;
        dup(cleanup);
        assert(self.pending_finalizers.items.len > 0);
        return true;
    }

    // Nulls every WeakRef whose target is the object about to be freed. The weak
    // list is a subset of live cells, so it is bounded by live_count.
    fn null_weak_refs_to(self: *Heap, target: *GCHeader) void {
        assert(self.weak_list != null);
        var node = self.weak_list;
        var seen: u32 = 0;
        while (node) |wr| : (node = wr.next_weak) {
            assert(seen < self.live_count);
            seen += 1;
            if (wr.target == target) wr.target = null;
        }
    }
};

/// Increment a GC value's refcount; a no-op for an immediate.
// dup/drop run on EVERY value the VM moves, so the common case - a non-GC immediate -
// must stay a branch-and-return with no call. drop's free-at-zero tail lives out-of-line
// in drop_ref so drop itself inlines; inlining that free path instead kept drop
// out-of-line and a per-op call dominated the hot loop.
pub inline fn dup(v: Value) void {
    if (v.header()) |header| {
        assert(header.ref_count < std.math.maxInt(u32));
        header.ref_count += 1;
    }
}

/// Decrement a GC value's refcount; at zero, free it and the subgraph it solely
/// owns. A no-op for an immediate.
pub inline fn drop(heap: *Heap, v: Value) void {
    if (v.header()) |header| drop_ref(heap, header);
}

// The out-of-line tail of drop: decrement the ref and, at zero, free the subgraph. Kept
// separate so drop's fast path (a non-GC immediate) inlines without dragging the big
// free_subgraph into every call site.
fn drop_ref(heap: *Heap, header: *GCHeader) void {
    assert(header.ref_count > 0);
    header.ref_count -= 1;
    if (header.ref_count == 0) free_subgraph(heap, header);
}

// Frees root and every descendant whose refcount reaches zero, iteratively: the
// pending-free cells are threaded through header.next (free, since they are off
// the live list), so the object graph is walked with no native recursion.
fn free_subgraph(heap: *Heap, root: *GCHeader) void {
    assert(root.ref_count == 0);
    heap.unlink(root);
    const live_before = heap.live_count;
    var freed: u32 = 0;
    var pending: ?*GCHeader = root;
    while (pending) |header| {
        pending = header.next;
        drop_children(heap, header, &pending);
        heap.free_cell(header);
        freed += 1;
        assert(freed <= live_before);
    }
}

fn drop_children(heap: *Heap, header: *GCHeader, pending: *?*GCHeader) void {
    assert(header.ref_count == 0);
    switch (header.kind()) {
        .object => {
            const obj: *value.Object = parent_of(value.Object, header);
            for (obj.slots[0..obj.shape.prop_count]) |child| decref_child(heap, child, pending);
            decref_child(heap, Value.ref(obj.shape), pending); // the owning shape edge
        },
        .array => {
            const arr: *value.Array = parent_of(value.Array, header);
            for (arr.items) |child| decref_child(heap, child, pending);
            if (arr.props) |pr| decref_child(heap, Value.ref(pr), pending);
        },
        .closure => {
            const clo: *value.Closure = parent_of(value.Closure, header);
            for (clo.captures) |child| decref_child(heap, child, pending);
            decref_child(heap, clo.lexical_this, pending);
            if (clo.props) |pr| decref_child(heap, Value.ref(pr), pending);
            if (clo.proto_shape) |s| decref_child(heap, Value.ref(s), pending);
        },
        // A WeakRef's target is a non-owning edge: no owned children to walk.
        .weak_ref => {},
        .promise => {
            const p: *value.Promise = parent_of(value.Promise, header);
            decref_child(heap, p.result, pending);
            if (p.props) |pr| decref_child(heap, Value.ref(pr), pending);
            for (p.reactions.items) |r| {
                decref_child(heap, r.on_fulfilled, pending);
                decref_child(heap, r.on_rejected, pending);
                if (r.result) |rp| decref_child(heap, Value.ref(rp), pending);
                if (r.coro) |c| decref_child(heap, Value.ref(c), pending);
                if (r.combinator) |cb| decref_child(heap, Value.ref(cb), pending);
            }
        },
        .coroutine => {
            const coro: *value.Coroutine = parent_of(value.Coroutine, header);
            decref_child(heap, Value.ref(coro.closure), pending);
            for (coro.saved_locals) |child| decref_child(heap, child, pending);
            for (coro.saved_stack) |child| decref_child(heap, child, pending);
            if (coro.result_promise) |rp| decref_child(heap, Value.ref(rp), pending);
            if (coro.props) |pr| decref_child(heap, Value.ref(pr), pending);
        },
        .combinator => {
            const c: *value.CombinatorState = parent_of(value.CombinatorState, header);
            decref_child(heap, Value.ref(c.result), pending);
            for (c.slots) |child| decref_child(heap, child, pending);
        },
        .finalization_registry => {
            const reg: *value.FinalizationRegistry = parent_of(value.FinalizationRegistry, header);
            decref_child(heap, reg.cleanup, pending);
            for (reg.cells.items) |cell| decref_child(heap, cell.held, pending);
        },
        .string => {}, // a string is a leaf: no owned GC children to walk
        .symbol => {}, // a symbol is a leaf: its description is owned bytes, not a GC child
        .byte_buffer => {}, // raw bytes, no GC children
        .cell => {
            const c: *value.Cell = parent_of(value.Cell, header);
            decref_child(heap, c.value, pending); // the cell's one owned child
        },
        .accessor => {
            const a: *value.Accessor = parent_of(value.Accessor, header);
            decref_child(heap, a.get, pending); // the accessor's two owned children
            decref_child(heap, a.set, pending);
        },
        .shape => {
            const shp: *value.Shape = parent_of(value.Shape, header);
            if (shp.parent) |p| decref_child(heap, Value.ref(p), pending);
            if (shp.proto) |pr| decref_child(heap, Value.ref(pr), pending);
        },
    }
}

fn decref_child(heap: *Heap, child: Value, pending: *?*GCHeader) void {
    const header = child.header() orelse return;
    assert(header.ref_count > 0);
    header.ref_count -= 1;
    if (header.ref_count == 0) {
        // Off the live list, then spliced onto the pending-free stack via next.
        heap.unlink(header);
        header.next = pending.*;
        pending.* = header;
    }
}

/// Runs a cycle collection, then records the new high-water mark and adapts the
/// threshold. The manual gc() entry and the auto-trigger both route through here.
pub fn collect(heap: *Heap) void {
    const before = heap.bytes_allocated;
    collect_cycles(heap);
    assert(heap.bytes_allocated <= before);
    adapt_threshold(heap, before, before - heap.bytes_allocated);
    heap.bytes_at_last_collection = heap.bytes_allocated;
}

/// Collects when the live set has grown past the threshold above its level at the
/// last collection - the sign that unreachable cycles may be accumulating. Acyclic
/// churn returns the live set below that level and never triggers. bytes_allocated
/// is a live gauge that frees lower, so the growth check is guarded against
/// underflow. The caller invokes this only at a safe point (a run boundary).
pub fn maybe_collect(heap: *Heap) void {
    if (heap.bytes_allocated <= heap.bytes_at_last_collection) return;
    assert(heap.bytes_allocated > heap.bytes_at_last_collection);
    if (heap.bytes_allocated - heap.bytes_at_last_collection > heap.gc_threshold) {
        collect(heap);
    }
}

// Grows the threshold when a collection freed little (collect less often) and
// shrinks it when it freed a lot, within fixed bounds.
fn adapt_threshold(heap: *Heap, before: u64, freed: u64) void {
    assert(freed <= before);
    if (before == 0) return;
    const freed_quarters = (freed * 4) / before;
    if (freed_quarters < 1) {
        heap.gc_threshold = @min(heap.gc_threshold * 2, gc_threshold_max);
    } else if (freed_quarters >= 3) {
        heap.gc_threshold = @max(heap.gc_threshold / 2, gc_threshold_min);
    }
}

// Synchronous trial deletion (Bacon-Rajan / CPython style) over the whole live
// list. Phase 1 subtracts internal edges, so a refcount left > 0 marks an
// external root. Phase 2 marks everything reachable from a root, restoring the
// surviving edges. Phase 3 frees the still-white objects: unreachable cycles.
// A garbage edge is subtracted in phase 1 and never restored, so a survivor's
// refcount ends exactly correct once the garbage that referenced it is freed.
pub fn collect_cycles(heap: *Heap) void {
    if (heap.list == null) return;
    // One pre-sized scratch stack sized to live_count, so marking never reallocates. It is
    // the collector's own (no heap budget charge); should the heap's allocator refuse it, the
    // page allocator is asked, so a heap at its limits can still reclaim its cycles. Only when
    // both refuse does the collection abort, with no state changed.
    var wl_alloc = heap.gpa;
    const worklist = heap.gpa.alloc(*GCHeader, heap.live_count) catch blk: {
        wl_alloc = std.heap.page_allocator;
        break :blk wl_alloc.alloc(*GCHeader, heap.live_count) catch return;
    };
    defer wl_alloc.free(worklist);

    var node = heap.list;
    while (node) |header| : (node = header.next) header.set_color(.white);

    node = heap.list;
    while (node) |header| : (node = header.next) decref_internal(header);

    var top: u32 = 0;
    node = heap.list;
    while (node) |header| : (node = header.next) {
        if (header.ref_count > 0 and header.color() == .white) {
            header.set_color(.black);
            assert(top < heap.live_count);
            worklist[top] = header;
            top += 1;
        }
    }
    while (top > 0) {
        top -= 1;
        restore_children(worklist[top], worklist, &top, heap.live_count);
    }
    assert(top == 0);

    // While freeing white cells, a white (garbage) registry must not fire.
    heap.collecting = true;
    collect_white(heap);
    heap.collecting = false;
}

// Phase 1: subtract one ref per internal GC edge, leaving each node's ref_count
// equal to its external (root) references.
fn decref_internal(header: *GCHeader) void {
    switch (header.kind()) {
        .object => {
            const obj: *value.Object = parent_of(value.Object, header);
            for (obj.slots[0..obj.shape.prop_count]) |child| decref_one(child);
            decref_one(Value.ref(obj.shape)); // the owning shape edge
        },
        .array => {
            const arr: *value.Array = parent_of(value.Array, header);
            for (arr.items) |child| decref_one(child);
            if (arr.props) |pr| decref_one(Value.ref(pr));
        },
        .closure => {
            const clo: *value.Closure = parent_of(value.Closure, header);
            for (clo.captures) |child| decref_one(child);
            decref_one(clo.lexical_this);
            if (clo.props) |pr| decref_one(Value.ref(pr));
            if (clo.proto_shape) |s| decref_one(Value.ref(s));
        },
        // A WeakRef's target is a non-owning edge, so it has no children to walk.
        .weak_ref => {},
        .promise => {
            const p: *value.Promise = parent_of(value.Promise, header);
            decref_one(p.result);
            if (p.props) |pr| decref_one(Value.ref(pr));
            for (p.reactions.items) |r| {
                decref_one(r.on_fulfilled);
                decref_one(r.on_rejected);
                if (r.result) |rp| decref_one(Value.ref(rp));
                if (r.coro) |c| decref_one(Value.ref(c));
                if (r.combinator) |cb| decref_one(Value.ref(cb));
            }
        },
        .coroutine => {
            const coro: *value.Coroutine = parent_of(value.Coroutine, header);
            decref_one(Value.ref(coro.closure));
            for (coro.saved_locals) |child| decref_one(child);
            for (coro.saved_stack) |child| decref_one(child);
            if (coro.result_promise) |rp| decref_one(Value.ref(rp));
            if (coro.props) |pr| decref_one(Value.ref(pr));
        },
        .combinator => {
            const c: *value.CombinatorState = parent_of(value.CombinatorState, header);
            decref_one(Value.ref(c.result));
            for (c.slots) |child| decref_one(child);
        },
        .finalization_registry => {
            const reg: *value.FinalizationRegistry = parent_of(value.FinalizationRegistry, header);
            decref_one(reg.cleanup);
            for (reg.cells.items) |cell| decref_one(cell.held);
        },
        .string => {}, // a string is a leaf: no owned GC children to walk
        .symbol => {}, // a symbol is a leaf: its description is owned bytes, not a GC child
        .byte_buffer => {}, // raw bytes, no GC children
        .cell => {
            const c: *value.Cell = parent_of(value.Cell, header);
            decref_one(c.value); // the cell's one owned child
        },
        .accessor => {
            const a: *value.Accessor = parent_of(value.Accessor, header);
            decref_one(a.get); // the accessor's two owned children
            decref_one(a.set);
        },
        .shape => {
            const shp: *value.Shape = parent_of(value.Shape, header);
            if (shp.parent) |p| decref_one(Value.ref(p));
            if (shp.proto) |pr| decref_one(Value.ref(pr));
        },
    }
}

fn decref_one(child: Value) void {
    if (child.header()) |header| {
        assert(header.ref_count > 0);
        header.ref_count -= 1;
    }
}

// Phase 2: header is reachable; restore each surviving edge out of it, and mark
// plus enqueue any child still white.
fn restore_children(header: *GCHeader, worklist: []*GCHeader, top: *u32, cap: u32) void {
    switch (header.kind()) {
        .object => {
            const obj: *value.Object = parent_of(value.Object, header);
            for (obj.slots[0..obj.shape.prop_count]) |child| restore_one(child, worklist, top, cap);
            restore_one(Value.ref(obj.shape), worklist, top, cap); // the owning shape edge
        },
        .array => {
            const arr: *value.Array = parent_of(value.Array, header);
            for (arr.items) |child| restore_one(child, worklist, top, cap);
            if (arr.props) |pr| restore_one(Value.ref(pr), worklist, top, cap);
        },
        .closure => {
            const clo: *value.Closure = parent_of(value.Closure, header);
            for (clo.captures) |child| restore_one(child, worklist, top, cap);
            restore_one(clo.lexical_this, worklist, top, cap);
            if (clo.props) |pr| restore_one(Value.ref(pr), worklist, top, cap);
            if (clo.proto_shape) |s| restore_one(Value.ref(s), worklist, top, cap);
        },
        .weak_ref => {},
        .promise => {
            const p: *value.Promise = parent_of(value.Promise, header);
            restore_one(p.result, worklist, top, cap);
            if (p.props) |pr| restore_one(Value.ref(pr), worklist, top, cap);
            for (p.reactions.items) |r| {
                restore_one(r.on_fulfilled, worklist, top, cap);
                restore_one(r.on_rejected, worklist, top, cap);
                if (r.result) |rp| restore_one(Value.ref(rp), worklist, top, cap);
                if (r.coro) |c| restore_one(Value.ref(c), worklist, top, cap);
                if (r.combinator) |cb| restore_one(Value.ref(cb), worklist, top, cap);
            }
        },
        .coroutine => {
            const coro: *value.Coroutine = parent_of(value.Coroutine, header);
            restore_one(Value.ref(coro.closure), worklist, top, cap);
            for (coro.saved_locals) |child| restore_one(child, worklist, top, cap);
            for (coro.saved_stack) |child| restore_one(child, worklist, top, cap);
            if (coro.result_promise) |rp| restore_one(Value.ref(rp), worklist, top, cap);
            if (coro.props) |pr| restore_one(Value.ref(pr), worklist, top, cap);
        },
        .combinator => {
            const c: *value.CombinatorState = parent_of(value.CombinatorState, header);
            restore_one(Value.ref(c.result), worklist, top, cap);
            for (c.slots) |child| restore_one(child, worklist, top, cap);
        },
        .finalization_registry => {
            const reg: *value.FinalizationRegistry = parent_of(value.FinalizationRegistry, header);
            restore_one(reg.cleanup, worklist, top, cap);
            for (reg.cells.items) |cell| restore_one(cell.held, worklist, top, cap);
        },
        .string => {}, // a string is a leaf: no owned GC children to walk
        .symbol => {}, // a symbol is a leaf: its description is owned bytes, not a GC child
        .byte_buffer => {}, // raw bytes, no GC children
        .cell => {
            const c: *value.Cell = parent_of(value.Cell, header);
            restore_one(c.value, worklist, top, cap); // the cell's one owned child
        },
        .accessor => {
            const a: *value.Accessor = parent_of(value.Accessor, header);
            restore_one(a.get, worklist, top, cap); // the accessor's two owned children
            restore_one(a.set, worklist, top, cap);
        },
        .shape => {
            const shp: *value.Shape = parent_of(value.Shape, header);
            if (shp.parent) |p| restore_one(Value.ref(p), worklist, top, cap);
            if (shp.proto) |pr| restore_one(Value.ref(pr), worklist, top, cap);
        },
    }
}

fn restore_one(child: Value, worklist: []*GCHeader, top: *u32, cap: u32) void {
    const header = child.header() orelse return;
    header.ref_count += 1;
    if (header.color() == .white) {
        header.set_color(.black);
        assert(top.* < cap);
        worklist[top.*] = header;
        top.* += 1;
    }
}

// Phase 3: free every still-white object. They form unreachable cycles, so each
// cell is freed without dropping its children (they are freed in this same pass).
fn collect_white(heap: *Heap) void {
    var node = heap.list;
    while (node) |header| {
        const next = header.next;
        if (header.color() == .white) {
            heap.unlink(header);
            heap.free_cell(header);
        } else {
            assert(header.color() == .black);
        }
        node = next;
    }
}

fn assert_headered(comptime T: type) void {
    comptime assert(@offsetOf(T, "header") == 0);
    comptime assert(@FieldType(T, "header") == GCHeader);
}

const TestObj = struct { header: GCHeader, value: u32 };

fn list_len(heap: *const Heap) u32 {
    var n: u32 = 0;
    var node = heap.list;
    while (node) |header| : (node = header.next) {
        n += 1;
        assert(n <= heap.live_count);
    }
    return n;
}

test "create threads objects onto the list and tracks counters" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();

    const a = try heap.create(TestObj, .object);
    const b = try heap.create(TestObj, .array);
    const c = try heap.create(TestObj, .string);
    try std.testing.expectEqual(@as(u32, 3), heap.user_live_count());
    try std.testing.expectEqual(@as(u64, 3 * @sizeOf(TestObj)), heap.bytes_allocated);
    try std.testing.expectEqual(@as(u32, 3), list_len(&heap));
    // create pushes to the front, so the newest is the head.
    try std.testing.expect(heap.list == &c.header);
    try std.testing.expectEqual(ObjKind.object, a.header.kind());
    try std.testing.expectEqual(Color.white, b.header.color());
    try std.testing.expectEqual(@as(u32, 1), c.header.ref_count);

    heap.destroy(TestObj, a);
    heap.destroy(TestObj, b);
    heap.destroy(TestObj, c);
}

test "create starts every field at its default or zero, whatever the allocator handed back" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const Cell = struct { header: GCHeader, n: u32, flag: bool = true, tag: u8 = 7, opt: ?*u8, items: []u8, pair: [2]u16, at: *u8 };
    // Twice, so the second cell may reuse the first one's freed and scribbled bytes.
    for (0..2) |_| {
        const c = try heap.create(Cell, .object);
        try std.testing.expectEqual(@as(u32, 0), c.n);
        try std.testing.expect(c.flag);
        try std.testing.expectEqual(@as(u8, 7), c.tag);
        try std.testing.expectEqual(@as(?*u8, null), c.opt);
        try std.testing.expectEqual(@as(usize, 0), c.items.len);
        try std.testing.expectEqual([2]u16{ 0, 0 }, c.pair);
        c.* = .{ .header = c.header, .n = 0xdead, .flag = false, .tag = 1, .opt = &c.tag, .items = &.{}, .pair = .{ 9, 9 }, .at = &c.tag };
        heap.destroy(Cell, c);
    }
}

test "destroy unlinks the middle node and keeps the list intact" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();

    const a = try heap.create(TestObj, .object);
    const b = try heap.create(TestObj, .object);
    const c = try heap.create(TestObj, .object);
    heap.destroy(TestObj, b);
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    try std.testing.expectEqual(@as(u32, 2), list_len(&heap));

    heap.destroy(TestObj, c);
    heap.destroy(TestObj, a);
    try std.testing.expect(heap.list == null);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
    try std.testing.expectEqual(@as(u64, 0), heap.bytes_allocated);
}

test "create fails fast past the object cap and touches no accounting" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    heap.live_count = limits.gc_object_max;
    try std.testing.expectError(error.TooManyObjects, heap.create(TestObj, .object));
    try std.testing.expectEqual(@as(u64, 0), heap.bytes_allocated);
    try std.testing.expect(heap.list == null);
    heap.live_count = 0;
}

test "color and kind round-trip through the packed header" {
    var header = GCHeader{ .ref_count = 1, .flags = .{ .color = .white, .kind = .closure } };
    try std.testing.expectEqual(Color.white, header.color());
    try std.testing.expectEqual(ObjKind.closure, header.kind());
    header.set_color(.black);
    try std.testing.expectEqual(Color.black, header.color());
    try std.testing.expectEqual(ObjKind.closure, header.kind());
}

test "dup and drop balance an object's refcount" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const obj = try value.new_object(&heap);
    try std.testing.expectEqual(@as(u32, 1), heap.user_live_count());
    dup(Value.ref(obj));
    try std.testing.expectEqual(@as(u32, 2), obj.header.ref_count);
    drop(&heap, Value.ref(obj));
    try std.testing.expectEqual(@as(u32, 1), heap.user_live_count());
    drop(&heap, Value.ref(obj));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "drop is a no-op for immediates" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    drop(&heap, Value.num(7));
    drop(&heap, Value.undef);
    dup(Value.from_bool(true));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "dropping a parent cascades through object and array children" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const child = try value.new_object(&heap);
    const items = try std.testing.allocator.alloc(Value, 1);
    items[0] = Value.ref(child);
    const arr = try value.new_array(&heap, items);
    const parent = try value.new_object(&heap);
    try parent.set(&heap, 0, Value.ref(arr));
    try std.testing.expectEqual(@as(u32, 3), heap.user_live_count());

    // parent solely owns arr, arr solely owns child; one drop frees all three.
    drop(&heap, Value.ref(parent));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
    // Every user cell and parent's child shape are freed; only the rooted empty shape
    // remains (deinit reclaims it).
    try std.testing.expectEqual(@as(u32, 1), heap.live_count);
}

test "collect_cycles frees an unreachable object cycle" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    try a.set(&heap, 0, Value.ref(b));
    dup(Value.ref(b));
    try b.set(&heap, 0, Value.ref(a));
    dup(Value.ref(a));
    // Drop the local refs; a <-> b is now an unreachable cycle refcount cannot free.
    drop(&heap, Value.ref(a));
    drop(&heap, Value.ref(b));
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
    try std.testing.expectEqual(@as(u32, 1), heap.live_count); // only the rooted shape remains
}

test "collect_cycles frees a longer unreachable cycle" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    const c = try value.new_object(&heap);
    try a.set(&heap, 0, Value.ref(b));
    dup(Value.ref(b));
    try b.set(&heap, 0, Value.ref(c));
    dup(Value.ref(c));
    try c.set(&heap, 0, Value.ref(a));
    dup(Value.ref(a));
    drop(&heap, Value.ref(a));
    drop(&heap, Value.ref(b));
    drop(&heap, Value.ref(c));
    try std.testing.expectEqual(@as(u32, 3), heap.user_live_count());
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "collect_cycles keeps a cycle reachable from an external root" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    try a.set(&heap, 0, Value.ref(b));
    dup(Value.ref(b));
    try b.set(&heap, 0, Value.ref(a));
    dup(Value.ref(a));
    // Drop only b's local ref; `a` stays externally referenced (this test holds it),
    // so the whole cycle is reachable and must survive with refcounts restored.
    drop(&heap, Value.ref(b));
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    try std.testing.expectEqual(@as(u32, 2), a.header.ref_count);
    try std.testing.expectEqual(@as(u32, 1), b.header.ref_count);
    // Now drop the external ref and collect again: the cycle is unreachable.
    drop(&heap, Value.ref(a));
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "collect_cycles frees a shape-proto cycle and returns to the rooted baseline" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const kx = try heap.atoms.intern(heap.gpa, "x");
    const ky = try heap.atoms.intern(heap.gpa, "y");
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    try a.set(&heap, kx, Value.undef); // a.shape becomes SA, a distinct child of root
    try b.set(&heap, ky, Value.undef); // b.shape becomes SB, a distinct child of root
    // scripts cannot set a prototype in this subset, so wire the shape cycle by hand:
    // SA.proto = b, SB.proto = a (owning edges, so dup). The cycle runs through shapes:
    // a -> SA(.proto) -> b -> SB(.proto) -> a, which refcounting alone cannot free.
    a.shape.proto = b;
    dup(Value.ref(b));
    b.shape.proto = a;
    dup(Value.ref(a));
    drop(&heap, Value.ref(a));
    drop(&heap, Value.ref(b));
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count()); // a, b held only by the cycle
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
    try std.testing.expectEqual(@as(u32, 1), heap.live_count); // only the rooted shape remains
}

// A minimal proto for a closure that never runs (empty chunk, no params/captures).
fn test_fn_proto() bc.FnProto {
    return .{
        .chunk = .{
            .code = &.{},
            .constants = &.{},
            .protos = &.{},
            .local_count = 0,
            .global_ic = &.{},
            .prop_ic = &.{},
            .string_ic = &.{},
        },
        .param_count = 0,
        .capture_count = 0,
    };
}

test "collect_cycles frees a closure-prototype cycle and returns to the rooted baseline" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const proto = test_fn_proto();
    const clo = try value.new_closure(&heap, &proto, &.{}, null);
    // Vivify f.prototype (P) with its .constructor back-link, and mint the per-instance
    // shape (clo -> proto_shape -> P). The throwaway instance is dropped so only the cycle
    // remains: clo -> props -> "prototype" -> P -> "constructor" -> clo, plus
    // clo -> proto_shape -> P. Refcounting alone cannot free this; the collector must.
    _ = try value.closure_prototype(&heap, clo);
    const inst = try value.construct_object(&heap, clo);
    drop(&heap, Value.ref(inst));
    drop(&heap, Value.ref(clo)); // now held only through P.constructor
    try std.testing.expectEqual(@as(u32, 4), heap.user_live_count()); // clo, props (with its name string), P
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
    try std.testing.expectEqual(@as(u32, 1), heap.live_count); // only the rooted shape remains
}

test "collect_cycles walks an arrow's kept this: a rooted this keeps its count, an unrooted cycle frees" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const proto = test_fn_proto();
    const obj = try value.new_object(&heap);
    const clo = try value.new_closure(&heap, &proto, &.{}, null);
    // obj -> clo (a property) and clo -> obj (its kept `this`): a cycle through lexical_this.
    try obj.set(&heap, 0, Value.ref(clo));
    dup(Value.ref(clo)); // the slot took the ref it was given; this test keeps its own
    dup(Value.ref(obj));
    clo.lexical_this = Value.ref(obj);
    drop(&heap, Value.ref(clo)); // clo now lives only through obj; obj is held by this test
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    try std.testing.expectEqual(@as(u32, 2), obj.header.ref_count);
    try std.testing.expectEqual(@as(u32, 1), clo.header.ref_count);
    drop(&heap, Value.ref(obj));
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
    // No cycle: freeing the closure releases the this it kept.
    const kept = try value.new_object(&heap);
    const arrow = try value.new_closure(&heap, &proto, &.{}, null);
    dup(Value.ref(kept));
    arrow.lexical_this = Value.ref(kept);
    drop(&heap, Value.ref(arrow));
    try std.testing.expectEqual(@as(u32, 1), kept.header.ref_count);
    drop(&heap, Value.ref(kept));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "objects adding the same key share one shape; a second key forks" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const k = try heap.atoms.intern(heap.gpa, "k");
    const k2 = try heap.atoms.intern(heap.gpa, "k2");
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    try a.set(&heap, k, Value.num(1));
    try b.set(&heap, k, Value.num(2));
    try std.testing.expect(a.shape == b.shape); // same transition from root -> shared child
    try std.testing.expectEqual(@as(u32, 1), a.shape.prop_count);
    try std.testing.expectEqual(@as(f64, 1), a.get(k).as_number());
    try std.testing.expectEqual(@as(f64, 2), b.get(k).as_number());
    try a.set(&heap, k2, Value.num(3)); // a forks to a grandchild; b keeps the shared shape
    try std.testing.expect(a.shape != b.shape);
    try std.testing.expectEqual(@as(u32, 2), a.shape.prop_count);
    try std.testing.expectEqual(@as(f64, 3), a.get(k2).as_number());
    // the first key survives the fork
    try std.testing.expectEqual(@as(f64, 1), a.get(k).as_number());
    drop(&heap, Value.ref(a));
    drop(&heap, Value.ref(b));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "set fails fast at the shape-count ceiling, leaving the object unchanged" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const k = try heap.atoms.intern(heap.gpa, "k");
    const a = try value.new_object(&heap);
    defer drop(&heap, Value.ref(a));
    const saved = heap.shape_count;
    heap.shape_count = limits.shape_count_max;
    try std.testing.expectError(error.TooManyShapes, a.set(&heap, k, Value.num(1)));
    try std.testing.expectEqual(@as(u32, 0), a.shape.prop_count); // still the root shape
    heap.shape_count = saved; // the failed transition minted nothing, so the count is unchanged
}

test "an object past shape_props_max keys keeps every key in a dictionary shape of its own" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const o = try value.new_object(&heap);
    defer drop(&heap, Value.ref(o));
    const n = limits.shape_props_max * 4;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        var buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "p{d}", .{i}) catch unreachable;
        const key = try heap.atoms.intern(heap.gpa, name);
        try o.set(&heap, key, Value.num(@floatFromInt(i)));
    }
    try std.testing.expect(o.shape.dict != null);
    try std.testing.expectEqual(n, o.shape.prop_count);
    i = 0;
    while (i < n) : (i += 1) {
        var buf: [16]u8 = undefined;
        const name = std.fmt.bufPrint(&buf, "p{d}", .{i}) catch unreachable;
        try std.testing.expectEqual(@as(f64, @floatFromInt(i)), o.get(heap.atoms.lookup(name).?).as_number());
    }
    // A delete shifts the later keys down and keeps their order.
    try std.testing.expect(try value.delete_key(&heap, o, heap.atoms.lookup("p7").?));
    try std.testing.expectEqual(@as(f64, 8), o.slots[7].as_number());
    try std.testing.expect(o.shape.find_slot(heap.atoms.lookup("p7").?) == null);
    try std.testing.expectEqual(@as(u32, 7), o.shape.find_slot(heap.atoms.lookup("p8").?).?);
    // Clearing an attribute from every key reflags the dictionary in place.
    try value.clear_attrs(&heap, o, value.attr_writable);
    try std.testing.expect(o.shape.dict != null);
    const sf = o.shape.find_slot_flags(heap.atoms.lookup("p9").?).?;
    try std.testing.expectEqual(@as(u8, 0), sf.flags & value.attr_writable);
    try std.testing.expect(sf.flags & value.attr_enumerable != 0);
}

test "collect_cycles reclaims nothing when nothing is cyclic" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = try value.new_object(&heap);
    const items = try heap.gpa.alloc(Value, 1);
    items[0] = Value.ref(a);
    const arr = try value.new_array(&heap, items);
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    drop(&heap, Value.ref(arr));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "the collection threshold grows when a collection frees little" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const keep = try value.new_object(&heap);
    const before = heap.gc_threshold;
    collect(&heap);
    try std.testing.expect(heap.gc_threshold > before);
    drop(&heap, Value.ref(keep));
}

test "collect_cycles frees a cycle through array items" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const obj = try value.new_object(&heap);
    const items = try heap.gpa.alloc(Value, 1);
    items[0] = Value.ref(obj);
    const arr = try value.new_array(&heap, items);
    try obj.set(&heap, 0, Value.ref(arr));
    dup(Value.ref(arr));
    // arr's item owns obj, obj's prop owns arr; dropping the local ref leaves an
    // unreachable cycle through the array.
    drop(&heap, Value.ref(arr));
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "collect_cycles frees garbage but keeps a node it shares with a root" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const shared = try value.new_object(&heap);
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    try a.set(&heap, 0, Value.ref(b));
    dup(Value.ref(b));
    try b.set(&heap, 0, Value.ref(a));
    dup(Value.ref(a));
    try a.set(&heap, 1, Value.ref(shared));
    dup(Value.ref(shared));
    // a <-> b is an unreachable cycle; `shared` is kept by this test (a root) even
    // though the garbage cycle also references it.
    drop(&heap, Value.ref(a));
    drop(&heap, Value.ref(b));
    try std.testing.expectEqual(@as(u32, 3), heap.user_live_count());
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 1), heap.user_live_count());
    try std.testing.expectEqual(@as(u32, 1), shared.header.ref_count);
    drop(&heap, Value.ref(shared));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "maybe_collect does not underflow when live bytes drop below the watermark" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const keep = try value.new_object(&heap);
    collect(&heap);
    drop(&heap, Value.ref(keep));
    maybe_collect(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "weak_ref derefs its target and is nulled when the target is freed" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const obj = try value.new_object(&heap);
    const wr = try value.new_weak_ref(&heap, Value.ref(obj));
    // The weak ref does not bump the target's refcount.
    try std.testing.expectEqual(@as(u32, 1), obj.header.ref_count);
    try std.testing.expect(wr.deref().is(.object));
    try std.testing.expect(wr.deref().as(value.Object) == obj);
    // Dropping the only strong ref frees the target, which nulls the weak ref.
    drop(&heap, Value.ref(obj));
    try std.testing.expect(wr.deref().is(.undef));
    drop(&heap, Value.ref(wr));
}

test "the cycle collector nulls a weak_ref into a collected cycle" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    try a.set(&heap, 0, Value.ref(b));
    dup(Value.ref(b));
    try b.set(&heap, 0, Value.ref(a));
    dup(Value.ref(a));
    // A weak ref to `a` does not keep the cycle alive.
    const wr = try value.new_weak_ref(&heap, Value.ref(a));
    drop(&heap, Value.ref(a));
    drop(&heap, Value.ref(b));
    try std.testing.expect(wr.deref().is(.object));
    collect_cycles(&heap);
    try std.testing.expect(wr.deref().is(.undef));
    try std.testing.expectEqual(@as(u32, 1), heap.user_live_count());
    drop(&heap, Value.ref(wr));
}

test "the cycle collector nulls a finalization cell into a collected cycle" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const a = try value.new_object(&heap);
    const b = try value.new_object(&heap);
    try a.set(&heap, 0, Value.ref(b));
    dup(Value.ref(b));
    try b.set(&heap, 0, Value.ref(a));
    dup(Value.ref(a));
    // A registry weakly watches `a`; the registry survives the collection (we
    // hold the only reference), so its cell must not be left dangling at a's
    // freed address - otherwise a reused address would spuriously match it.
    const reg = try value.new_finalization_registry(&heap, Value.undef);
    try reg.cells.append(heap.gpa, .{ .target = &a.header, .held = Value.undef });
    drop(&heap, Value.ref(a));
    drop(&heap, Value.ref(b));
    try std.testing.expect(reg.cells.items[0].target != null);
    collect_cycles(&heap);
    try std.testing.expect(reg.cells.items[0].target == null);
    try std.testing.expectEqual(@as(u32, 1), heap.user_live_count());
    drop(&heap, Value.ref(reg));
}

test "a weak back-edge breaks a would-be cycle so refcount alone frees it" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const obj = try value.new_object(&heap);
    const wr = try value.new_weak_ref(&heap, Value.ref(obj));
    try obj.set(&heap, 0, Value.ref(wr));
    dup(Value.ref(wr));
    // obj -> wr is strong, wr -> obj is weak, so this is not a refcount cycle.
    drop(&heap, Value.ref(obj));
    try std.testing.expectEqual(@as(u32, 1), heap.user_live_count());
    drop(&heap, Value.ref(wr));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "freeing a WeakRef nulls another WeakRef that targets it" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const obj = try value.new_object(&heap);
    const inner = try value.new_weak_ref(&heap, Value.ref(obj));
    const outer = try value.new_weak_ref(&heap, Value.ref(inner));
    try std.testing.expect(outer.deref().is(.weak_ref));
    try std.testing.expect(outer.deref().as(value.WeakRef) == inner);
    // Freeing the inner weak ref must null the outer one, not leave it dangling.
    drop(&heap, Value.ref(inner));
    try std.testing.expect(outer.deref().is(.undef));
    drop(&heap, Value.ref(outer));
    drop(&heap, Value.ref(obj));
}

test "dropping a promise drops its result" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const child = try value.new_object(&heap);
    const p = try value.new_promise(&heap);
    p.state = .fulfilled;
    p.result = Value.ref(child);
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    drop(&heap, Value.ref(p));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "collect_cycles frees a promise <-> object cycle" {
    var heap = Heap.init(std.testing.allocator);
    defer heap.deinit();
    const obj = try value.new_object(&heap);
    const p = try value.new_promise(&heap);
    p.state = .fulfilled;
    p.result = Value.ref(obj);
    try obj.set(&heap, 0, Value.ref(p));
    dup(Value.ref(p));
    drop(&heap, Value.ref(p));
    try std.testing.expectEqual(@as(u32, 2), heap.user_live_count());
    collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}
