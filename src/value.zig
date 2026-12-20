//! The runtime value model shared by the compiler, VM, and host bindings. The
//! reference kinds (String, Array, Object, Closure) each embed a GCHeader as their
//! first field so the heap can thread and refcount them. A string is a GC-managed
//! leaf (no GC children) so one stored in a global or array survives the per-run
//! scratch-arena reset, freed by refcount like the other reference kinds.

const std = @import("std");
const assert = std.debug.assert;
const bc = @import("bytecode.zig");
const gc = @import("gc.zig");
const atom = @import("atom.zig");
const limits = @import("limits.zig");

/// A host function callable from script. `ctx` is an opaque pointer the VM passes
/// through (the host casts it back to its own type), so this file stays free of any VM
/// or host import cycle. `this` is the method receiver (borrowed - the VM owns and
/// drops it), or Value.undef for a plain (non-method) call.
pub const NativeFn = *const fn (ctx: *anyopaque, this: Value, args: []const Value) Value;

/// Each object over-aligns its `header` to the widest value alignment so Zig's
/// field-reordering layout keeps it at offset 0 (which @fieldParentPtr and the
/// intrusive list require). On a 32-bit target a bare GCHeader (4-byte pointers)
/// would otherwise sort after an 8-byte Value field; on 64-bit this is a no-op.
const header_align = @alignOf(Value);

/// The discriminant of a Value. The GC reference kinds are kept last and
/// contiguous so is_gc() is a range check; their order mirrors gc.ObjKind so a
/// header's kind maps across by name.
pub const Kind = enum {
    undef,
    nul,
    boolean,
    number,
    native,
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
    // Internal fixed byte storage for ArrayBuffer. It is only reachable through a hidden
    // non-enumerable object slot and never escapes as a user-facing value.
    byte_buffer,
    // A Cell is a single-slot heap box holding one Value: the shared mutable binding a
    // closure captures when it reassigns an outer-function local. Like a Shape it is wrapped
    // in a Value only for the GC's decref/restore walk and the VM's cell load/store - it
    // never escapes into a user-facing Value.
    cell,
    // An Accessor is a two-slot heap box holding a getter and a setter (each callable or
    // undefined): the storage behind a get/set property slot. Like a Cell it is wrapped in a
    // Value only for the GC's decref/restore walk and the property dispatch - it never
    // escapes into a user-facing Value (the attr_accessor flag intercepts every slot read).
    accessor,
    // A Shape is GC-managed but never escapes into a user-facing Value; it is wrapped
    // in a Value only for the GC's own decref/restore walk. Last, matching gc.ObjKind.
    shape,
};

comptime {
    // is_gc()/the gc-pointer range stays a range check while the GC kinds are the
    // last contiguous tags, and from_obj_kind stays a no-op cast while value.Kind's
    // GC block matches gc.ObjKind one-for-one (same names, same order).
    assert(@as(usize, @intFromEnum(Kind.shape)) + 1 == std.meta.fieldNames(Kind).len);
    const object_base = @intFromEnum(Kind.object);
    for (std.meta.tags(gc.ObjKind)) |tag| {
        const kind_index = @as(usize, @intFromEnum(@field(Kind, @tagName(tag))));
        const obj_index = @as(usize, @intFromEnum(tag));
        assert(kind_index == obj_index + object_base);
    }
}

/// A NaN-boxed value on 64-bit targets (8 bytes); a tagged two-word value on 32-bit
/// targets (e.g. wasm32), chosen at comptime by pointer width. The API is uniform -
/// only the constructors and the raw accessors (kind/is_gc/header/as_*) below branch
/// on the representation; everything above them is written once.
///
/// 64-bit layout: a finite or infinite f64 is its own bits. A non-number sets the
/// quiet-NaN signature (the exponent all ones plus the top two mantissa bits) so it
/// can never collide with a real double - a NaN result is canonicalized to one
/// quiet bit, which reads back as a number. A 3-bit tag (the sign bit, then mantissa
/// bits 49..48) names the immediate/pointer kind; the low 48 bits hold a pointer or
/// a bool. A GC pointer stores the object address - its header is field 0 - and its
/// specific Kind comes from that header, so is_gc()/header() stay deref-free.
pub const Value = struct {
    bits: Bits,

    const boxed = @sizeOf(usize) >= 8;
    pub const Bits = if (boxed) u64 else Tagged;

    // The 32-bit fallback: an explicit tag plus a one-word payload (an f64's bits, a
    // zero-extended pointer, or a bool as 0/1). No bit-stealing - correctness over
    // size on the non-perf-critical 32-bit targets.
    const Tagged = struct { tag: Kind, word: u64 = 0 };

    const qnan: u64 = 0x7ffc_0000_0000_0000; // exponent all ones + two quiet bits
    const canonical_nan: u64 = 0x7ff8_0000_0000_0000; // one quiet bit -> reads as number
    const payload_mask: u64 = 0x0000_ffff_ffff_ffff; // the low 48 bits
    // A box tag packs as: bit 2 -> the sign bit (63), bits 1..0 -> mantissa 49..48.
    const tag_undef: u3 = 0;
    const tag_nul: u3 = 1;
    const tag_bool: u3 = 2;
    const tag_native: u3 = 3;
    const tag_gc: u3 = 4; // the sign bit distinguishes a pointer from the immediates

    fn box(tag: u3, payload: u64) u64 {
        assert(payload & ~payload_mask == 0);
        return qnan | (@as(u64, tag & 0b100) << 61) | (@as(u64, tag & 0b011) << 48) | payload;
    }
    fn box_tag(b: u64) u3 {
        return @intCast(((b >> 61) & 0b100) | ((b >> 48) & 0b011));
    }
    fn is_box(b: u64) bool {
        return b & qnan == qnan;
    }

    pub const undef: Value = if (boxed)
        .{ .bits = box(tag_undef, 0) }
    else
        .{ .bits = .{ .tag = .undef } };
    pub const nul: Value = if (boxed)
        .{ .bits = box(tag_nul, 0) }
    else
        .{ .bits = .{ .tag = .nul } };

    /// The TDZ marker: the cell of a let/const that a closure can reach before the
    /// declaration's line holds this until the line writes it. Only the checked cell ops
    /// (r_load/store_capture_cell_tdz and their stack twins) look at it, and they throw
    /// on it, so it never reaches script code; anywhere else it reads as undefined.
    pub const hole: Value = if (boxed)
        .{ .bits = box(tag_undef, 1) }
    else
        .{ .bits = .{ .tag = .undef, .word = 1 } };

    pub fn is_hole(self: Value) bool {
        if (boxed) return self.bits == hole.bits;
        return self.bits.tag == .undef and self.bits.word == 1;
    }

    pub fn num(n: f64) Value {
        if (boxed) {
            const b: u64 = if (std.math.isNan(n)) canonical_nan else @bitCast(n);
            return .{ .bits = b };
        }
        return .{ .bits = .{ .tag = .number, .word = @bitCast(n) } };
    }

    pub fn from_bool(b: bool) Value {
        if (boxed) return .{ .bits = box(tag_bool, @intFromBool(b)) };
        return .{ .bits = .{ .tag = .boolean, .word = @intFromBool(b) } };
    }

    pub fn from_native(f: NativeFn) Value {
        const addr = @intFromPtr(f);
        if (boxed) return .{ .bits = box(tag_native, addr) };
        return .{ .bits = .{ .tag = .native, .word = addr } };
    }

    /// Wraps a GC reference (any reference kind, whose header is field 0). The
    /// pointer must fit the 48-bit payload, which every supported target's user
    /// address space satisfies.
    pub fn ref(ptr: anytype) Value {
        const k = comptime ptr_kind(@TypeOf(ptr));
        const addr = @intFromPtr(ptr);
        if (boxed) return .{ .bits = box(tag_gc, addr) };
        return .{ .bits = .{ .tag = k, .word = addr } };
    }

    fn ptr_kind(comptime P: type) Kind {
        return switch (P) {
            *String => .string,
            *Symbol => .symbol,
            *Array => .array,
            *Object => .object,
            *Closure => .closure,
            *WeakRef => .weak_ref,
            *Promise => .promise,
            *Coroutine => .coroutine,
            *CombinatorState => .combinator,
            *FinalizationRegistry => .finalization_registry,
            *ByteBuffer => .byte_buffer,
            *Cell => .cell,
            *Accessor => .accessor,
            // Wrapped only for the GC's internal decref/restore walk; never escapes
            // into user value code (those Kind switches treat .shape as unreachable).
            *Shape => .shape,
            else => @compileError("not a GC reference type: " ++ @typeName(P)),
        };
    }

    fn from_obj_kind(ok: gc.ObjKind) Kind {
        return @enumFromInt(@intFromEnum(ok) + @intFromEnum(Kind.object));
    }

    pub fn kind(self: Value) Kind {
        if (!boxed) return self.bits.tag;
        const b = self.bits;
        if (!is_box(b)) return .number;
        return switch (box_tag(b)) {
            tag_undef => .undef,
            tag_nul => .nul,
            tag_bool => .boolean,
            tag_native => .native,
            else => from_obj_kind(self.gc_header().kind()), // tag_gc
        };
    }

    pub fn is(self: Value, k: Kind) bool {
        return self.kind() == k;
    }

    /// The reference kinds the GC manages (every kind but the four immediates and
    /// native). A range check on the discriminant.
    pub fn is_gc(self: Value) bool {
        if (boxed) return is_box(self.bits) and box_tag(self.bits) == tag_gc;
        return @intFromEnum(self.bits.tag) >= @intFromEnum(Kind.object);
    }

    /// The shared header behind a GC value, or null for an immediate/native. The
    /// header is field 0 of each reference kind, so it aliases the object itself.
    pub fn header(self: Value) ?*gc.GCHeader {
        if (!self.is_gc()) return null;
        return self.gc_header();
    }

    // The pointer-or-bool payload word, the low 48 bits of a box (or the whole
    // tagged word). The caller knows from the kind what the bits mean.
    fn ptr_word(self: Value) usize {
        if (boxed) return @intCast(self.bits & payload_mask);
        return @intCast(self.bits.word);
    }

    // The header of a value already known to be a GC reference.
    fn gc_header(self: Value) *gc.GCHeader {
        return @ptrFromInt(self.ptr_word());
    }

    pub fn as_number(self: Value) f64 {
        assert(self.is(.number));
        if (boxed) return @bitCast(self.bits);
        return @bitCast(self.bits.word);
    }

    pub fn as_bool(self: Value) bool {
        assert(self.is(.boolean));
        if (boxed) return self.bits & payload_mask != 0;
        return self.bits.word != 0;
    }

    pub fn as_native(self: Value) NativeFn {
        assert(self.is(.native));
        return @ptrFromInt(self.ptr_word());
    }

    /// The reference as a `*T` (T being its concrete reference struct). The caller
    /// must know the kind; parent_of recovers the struct from its field-0 header.
    pub fn as(self: Value, comptime T: type) *T {
        return gc.parent_of(T, self.gc_header());
    }

    pub fn type_name(self: Value) []const u8 {
        return switch (self.kind()) {
            .undef => "undefined",
            .nul => "null",
            .boolean => "boolean",
            .number => "number",
            .string => "string",
            .symbol => "symbol",
            .array, .object, .weak_ref, .promise => "object",
            .coroutine, .combinator, .finalization_registry => "object",
            .native, .closure => "function",
            .byte_buffer => "undefined", // internal hidden slot payload
            .cell => unreachable, // a cell is never a user-facing Value
            // An Accessor cell never escapes the property dispatch as a user value, but an
            // enumeration/serialization path that reads a slot without invoking the getter
            // (Object.values, JSON, spread) could; degrade to undefined rather than panic.
            .accessor => "undefined",
            .shape => unreachable, // a shape is never a user-facing Value
        };
    }

    /// Like type_name, but null reports the historic `typeof null === "object"`.
    pub fn typeof_name(self: Value) []const u8 {
        if (self.is(.nul)) return "object";
        return self.type_name();
    }

    pub fn is_truthy(self: Value) bool {
        return switch (self.kind()) {
            .undef, .nul => false,
            .boolean => self.as_bool(),
            .number => {
                const n = self.as_number();
                return n != 0 and !std.math.isNan(n);
            },
            .string => self.as(String).bytes.len != 0,
            .symbol => true, // every symbol is truthy
            .array, .object, .native, .closure => true,
            .weak_ref, .promise, .coroutine, .combinator, .finalization_registry => true,
            .byte_buffer => false, // internal hidden slot payload
            .cell => unreachable, // a cell is never a user-facing Value
            .accessor => false, // a leaked accessor cell degrades to falsy undefined, never panics
            .shape => unreachable, // a shape is never a user-facing Value
        };
    }

    /// The nullish test behind `??`: only `null` and `undefined` defer to the
    /// right operand; every other value - falsy 0 / '' / false included - keeps.
    pub fn is_nullish(self: Value) bool {
        return switch (self.kind()) {
            .undef, .nul => true,
            else => false,
        };
    }
};

comptime {
    // A NaN box must round-trip every kind; the encoding is the one place a bug is
    // silent memory corruption, so lock the invariants at compile time.
    if (Value.boxed) {
        assert(@sizeOf(Value) == 8);
        assert(Value.num(0).kind() == .number);
        assert(Value.num(std.math.inf(f64)).kind() == .number);
        assert(Value.num(-1.5).as_number() == -1.5);
        // A NaN number must not be read as a box, and an undef box must not read as
        // a number (the two-quiet-bit signature separates them).
        assert(Value.num(std.math.nan(f64)).kind() == .number);
        assert(Value.undef.kind() == .undef and Value.nul.kind() == .nul);
        assert(Value.from_bool(true).as_bool() and !Value.from_bool(false).as_bool());
        assert(!Value.undef.is_gc() and !Value.num(1).is_gc() and !Value.from_bool(true).is_gc());
        assert(Value.box_tag(Value.box(Value.tag_gc, 0x1234)) == Value.tag_gc);
        // A full 48-bit pointer payload round-trips intact (no tag bit clobbers it).
        const full = Value.box(Value.tag_native, Value.payload_mask);
        assert(full & Value.payload_mask == Value.payload_mask);
    }
}

/// A heap-allocated, refcounted string. `bytes` is owned (gpa-allocated) and
/// freed with the cell. A string holds no GC child, so the collector treats it
/// as a leaf.
pub const String = struct {
    header: gc.GCHeader align(header_align),
    bytes: []const u8 = &.{},
    // Set when `bytes` is a prefix of a shared append buffer (a run of concatenations) rather
    // than its own allocation: the buffer is freed with the last string viewing it. It is
    // `concat_mark` for a long concatenation's first result, which still owns exact bytes.
    buf: ?*AppendBuf = null,

    /// The shared buffer `bytes` is a prefix of; null when the string owns its bytes.
    pub fn view(self: *const String) ?*AppendBuf {
        return if (self.buf == concat_mark) null else self.buf;
    }
};

/// The growable text behind a run of concatenations (`s += piece` in a loop): one gpa
/// allocation with spare room, viewed by every String made from it, each as its own prefix.
/// A concatenation whose left string ends exactly at `used` appends into the room and makes a
/// new String over the longer prefix: no string's bytes ever change, so a string never sees
/// another's append, and a loop of appends is amortized linear instead of quadratic.
pub const AppendBuf = struct {
    data: []u8, // the whole allocation (its capacity), charged to the heap when made
    used: usize, // the longest prefix any String views; appends write past it
    refs: u32, // the Strings viewing it

    /// A concatenation result at least this long gets a buffer (shorter ones stay exact).
    pub const min_len: usize = 256;
    /// The most spare room a new buffer gets past its text.
    pub const room_max: usize = 16 << 20;
};

// What a long concatenation's first result carries in place of a buffer: it owns exact bytes,
// like any other string, and only says that a concatenation made it. Appending to it is a run's
// second step, and that is when a buffer with spare room is made: a string that is joined once
// and never appended to (`base + i`, a thousand times over) costs no room at all.
var concat_mark_cell: AppendBuf = .{ .data = &.{}, .used = 0, .refs = 0 };
pub const concat_mark: *AppendBuf = &concat_mark_cell;

/// A heap-allocated, refcounted Symbol: a unique identity (the cell pointer) plus an
/// optional description. `desc` is owned (gpa-allocated) bytes like String's, freed with the
/// cell, so a Symbol holds no GC child and the collector treats it as a leaf. `desc == null`
/// is an undefined description (Symbol() vs Symbol("x")); an empty slice is the empty string.
pub const Symbol = struct {
    header: gc.GCHeader align(header_align),
    desc: ?[]const u8 = null,
};

/// The reserved own-key under which a callable host object stores its native call handler.
/// The Symbol global is the one such object: `Symbol(d)` dispatches to this handler while
/// `Symbol.for` / `Symbol.iterator` read as ordinary properties. A leading NUL keeps the key
/// unreachable from any identifier the lexer accepts.
pub const call_handler_key = "\x00call";

/// The native call handler of a callable host object, or null for a plain object (or when the
/// reserved key was never interned). Lets the VMs treat a callable object like a native in a
/// call position with no per-object struct field.
pub fn object_call_handler(o: *const Object, atoms: *const atom.AtomTable) ?NativeFn {
    const key = atoms.lookup(call_handler_key) orelse return null;
    const v = o.get(key);
    return if (v.is(.native)) v.as_native() else null;
}

/// The reserved own-key under which a constructable host object stores its native construct
/// handler. Distinct from call_handler_key so a callable object (Symbol) is not constructable
/// while a constructable one (Array, Object) routes `new X(...)` to this handler. A leading NUL
/// keeps the key unreachable from any identifier the lexer accepts.
pub const construct_handler_key = "\x00construct";
/// A class constructor's parent (its extends value), stashed on the closure's
/// own-property object for super dispatch; NUL-prefixed so no script key can
/// reach it. Value.nul for `extends null`.
pub const home_object_key = "\x00home";
pub const super_class_key = "\x00super";
pub const arguments_data_key = "\x00arguments";

/// The native construct handler of a constructable host object, or null for one that is not
/// constructable. Lets the VMs route `new X(...)` to a host native that builds the instance.
pub fn object_construct_handler(o: *const Object, atoms: *const atom.AtomTable) ?NativeFn {
    const key = atoms.lookup(construct_handler_key) orelse return null;
    const v = o.get(key);
    return if (v.is(.native)) v.as_native() else null;
}

/// Property attribute bits packed into Shape.key_flags and PropKey.flags. A normal property
/// (plain assignment, object literal) carries all three; Object.defineProperty/freeze/seal can
/// clear any of them. Two objects adding the same key with different attributes fork to distinct
/// shapes (the shape-hash key includes flags), so the bits ride the shape with no per-object cost.
pub const attr_writable: u8 = 1;
pub const attr_enumerable: u8 = 2;
pub const attr_configurable: u8 = 4;
pub const attr_default: u8 = attr_writable | attr_enumerable | attr_configurable;
/// Marks an accessor (get/set) property: the slot holds an Accessor cell, not a data value.
/// Mutually exclusive with attr_writable (an accessor has no writable bit). A property read
/// dispatches the getter and a write the setter instead of touching the slot as a data value.
pub const attr_accessor: u8 = 8;

// The atom->slot hash packs the slot in the low bits and the key_flags (4 bits: writable,
// enumerable, configurable, accessor) above it, so a hashed shape answers find_slot_flags
// without a chain walk. A dictionary-mode object's slot reaches property_count_max (2^24).
const hashed_slot_bits: u5 = 28;
const hashed_slot_mask: u32 = (1 << hashed_slot_bits) - 1;

/// The transition-table key: the parent shape's stable id, the atom of the property
/// being added, and its attribute flags. All integers, so AutoHashMap hashes the fields
/// directly. parent_id (not a *Shape) keeps the key computable at free time with no pointer
/// deref. The flags participate in the key, so a different-attributes add forks a new shape.
pub const PropKey = struct { parent_id: u64, key_atom: u32, flags: u8 };

/// A hidden class: the shared layout of every object that reached it by adding the same
/// keys in the same order. Slots are out-of-line on the object; the shape only maps a
/// key atom to a slot index, plus the prototype. Owns its parent (the acyclic
/// transition tree) and its proto; the engine shape-hash indexes it non-owningly.
pub const Shape = struct {
    header: gc.GCHeader align(header_align),
    id: u64, // monotonic, never reused: the IC identity (not the lifetime - refcount governs that)
    parent: ?*Shape = null, // owning; null only for the root empty shape
    parent_id: u64 = 0, // denormalized parent.id, so free_cell prunes the hash deref-free
    key_atom: u32 = 0, // the property this shape adds vs its parent (unused on the root)
    key_flags: u8 = 0, // attr_writable|attr_enumerable|attr_configurable for the added key
    proto: ?*Object = null, // owning; null while the subset has no prototypes
    slot_index: u32 = 0, // the slot this shape's key occupies
    prop_count: u32 = 0, // own-property count (== parent-chain depth in the add-only subset)
    hashed: ?std.AutoHashMapUnmanaged(u32, u32) = null, // lazy atom->slot, built past a threshold
    hashed_bytes: u32 = 0, // what `hashed` (and `dict`) is charged to the heap's byte total
    // Dictionary mode (to_dictionary): a shape owned by one object past shape_props_max keys,
    // holding every key in `hashed` and their insertion order here, mutated in place (each
    // mutation takes a fresh id, so no inline cache survives it). Null for a shared shape.
    dict: ?*DictKeys = null,

    /// The slot for `key`, or null if absent. Consults the lazy table if built, else
    /// walks the parent chain. Pure + allocator-free, so Object.get stays const. The lazy
    /// table packs flags above the slot, so a hit masks off the slot bits.
    pub fn find_slot(self: *const Shape, key: u32) ?u32 {
        if (self.hashed) |*h| return if (h.get(key)) |p| p & hashed_slot_mask else null;
        var cur: *const Shape = self;
        var depth: u32 = 0;
        while (cur.parent) |p| {
            assert(depth < limits.shape_depth_max);
            depth += 1;
            if (cur.key_atom == key) return cur.slot_index;
            cur = p;
        }
        return null;
    }

    /// The slot and attribute flags for `key`, or null if absent. The flag read rides the same
    /// walk (or lazy-table lookup) as find_slot, so the VM checks writable/configurable without
    /// a second pass. Pure + allocator-free.
    pub fn find_slot_flags(self: *const Shape, key: u32) ?SlotFlags {
        if (self.hashed) |*h| {
            const packed_v = h.get(key) orelse return null;
            const f: u8 = @intCast(packed_v >> hashed_slot_bits);
            return .{ .slot = packed_v & hashed_slot_mask, .flags = f };
        }
        var cur: *const Shape = self;
        var depth: u32 = 0;
        while (cur.parent) |p| {
            assert(depth < limits.shape_depth_max);
            depth += 1;
            if (cur.key_atom == key) return .{ .slot = cur.slot_index, .flags = cur.key_flags };
            cur = p;
        }
        return null;
    }
};

/// A dictionary-mode shape's key order: slot i holds `keys[i]` with attribute `flags[i]`.
pub const DictKeys = struct {
    keys: std.ArrayListUnmanaged(u32) = .empty,
    flags: std.ArrayListUnmanaged(u8) = .empty,
    // With `proto` null, whether the object still inherits the intrinsic Object.prototype (an
    // ordinary object) or nothing (Object.create(null)): what the root of its old lineage said.
    intrinsic_proto: bool,
};

/// A resolved property location: its slot index and attribute flags. The value-carrying half
/// of find_slot_flags, so the VM and the Object reflection statics share one decode.
pub const SlotFlags = struct { slot: u32, flags: u8 };

pub const Object = struct {
    header: gc.GCHeader align(header_align),
    // The hidden class (owned) maps each property atom to a slot; the slots array
    // (out-of-line, gpa-owned, one Value per property) holds the values. Two objects
    // with the same keys in the same order share one shape.
    shape: *Shape,
    slots: []Value = &.{},
    // Per-object extensibility (Object.preventExtensions / Object.isExtensible). True for
    // a fresh object; set false to reject new property adds (existing keys still update).
    // A plain bool, no refcount. The new-key guard lives on each VM's set_prop add path.
    extensible: bool = true,

    pub fn get(self: *const Object, key: u32) Value {
        const slot = self.shape.find_slot(key) orelse return Value.undef;
        return self.slots[slot];
    }

    /// Stores `v` under `key` (transferring its ref). An existing data key
    /// overwrites in place keeping its flags (plain assignment never changes
    /// attributes); an existing accessor slot converts to a default data
    /// property first, because an accessor slot cannot hold a raw value (the
    /// internal builders that replace an accessor wholesale come through
    /// here). A new key transitions the shape. The caller still owns `v` on
    /// the error path (both failing paths fail before `v` moves in).
    pub fn set(self: *Object, heap: *gc.Heap, key: u32, v: Value) gc.Error!void {
        // slots.len >= prop_count: an object-literal build presizes the buffer to the
        // literal's arity (slots.len ahead of prop_count); an incrementally grown object
        // keeps them equal.
        assert(self.slots.len >= self.shape.prop_count);
        if (self.shape.find_slot(key)) |slot| {
            assert(slot < self.slots.len);
            const sf = self.shape.find_slot_flags(key).?;
            if (sf.flags & attr_accessor != 0) try reshape_one(heap, self, key, attr_default);
            const old = self.slots[slot];
            self.slots[slot] = v;
            gc.drop(heap, old);
            return;
        }
        const n = self.shape.prop_count;
        // A plain assignment / object-literal key is writable + enumerable + configurable.
        if (self.shape.dict != null or n >= limits.shape_props_max) return dict_add(heap, self, key, v, attr_default);
        const child = try get_or_create_child(heap, self.shape, key, attr_default);
        // Fill reserved presize capacity in place; otherwise grow by one slot. The
        // reserved slot holds undef (a no-GC immediate), so it needs no drop.
        if (self.slots.len <= n) {
            heap.admit(@sizeOf(Value)) catch |e| {
                gc.drop(heap, Value.ref(child));
                return e;
            };
            const new_slots = heap.gpa.realloc(self.slots, n + 1) catch |e| {
                gc.drop(heap, Value.ref(child));
                return e;
            };
            self.slots = new_slots;
            heap.account_alloc(@sizeOf(Value));
        }
        assert(n < self.slots.len); // grown by one, or reserved presize capacity
        self.slots[n] = v;
        gc.drop(heap, Value.ref(self.shape)); // release the old shape (child holds it as parent)
        self.shape = child;
        assert(self.slots.len >= self.shape.prop_count);
        if (child.prop_count >= limits.shape_hashed_threshold and child.hashed == null) {
            build_hashed(heap, child); // best-effort: on OOM or the budget find_slot still walks
        }
    }

    /// Set by name: intern the name to an atom (owning the key) then store. The caller
    /// still owns `v` on the error path. For native-object builders and runtime keys
    /// (JSON, generators).
    pub fn set_named(self: *Object, heap: *gc.Heap, name: []const u8, v: Value) gc.Error!void {
        const key = try heap.atoms.intern(heap.gpa, name);
        // A built-in method (any callable) is non-enumerable per spec; a data property keeps the
        // default attributes. set_named is the registration/builder path, never a user assignment.
        const flags: u8 = if (is_callable(v, &heap.atoms))
            attr_writable | attr_configurable
        else
            attr_default;
        try define(heap, self, key, v, flags);
    }

    /// Look up by name without minting an atom: a never-interned name is a property of
    /// no object, so it returns undefined. For tests and computed-key reads, off the
    /// hot path (the bytecode hot path already carries the atom).
    pub fn get_named(self: *const Object, atoms: *const atom.AtomTable, name: []const u8) Value {
        const key = atoms.lookup(name) orelse return Value.undef;
        return self.get(key);
    }
};

/// Resolves the shape reached by adding `key` to `parent`, sharing an existing child
/// via the engine shape-hash or minting a new one. The returned shape carries one ref
/// for the caller (a found child is dup'd; a new child enters at ref_count 1). A new
/// child owns its parent and inherited proto; the shape-hash entry is non-owning.
fn get_or_create_child(heap: *gc.Heap, parent: *Shape, key: u32, flags: u8) gc.Error!*Shape {
    const pk = PropKey{ .parent_id = parent.id, .key_atom = key, .flags = flags };
    if (heap.shape_hash.get(pk)) |existing| {
        gc.dup(Value.ref(existing));
        return existing;
    }
    if (heap.shape_count >= limits.shape_count_max) return error.TooManyShapes;
    const child = try heap.create(Shape, .shape);
    heap.shape_count += 1;
    child.id = heap.next_shape_id;
    child.parent = parent;
    child.parent_id = parent.id;
    child.key_atom = key;
    child.key_flags = flags;
    child.proto = parent.proto;
    child.slot_index = parent.prop_count;
    child.prop_count = parent.prop_count + 1;
    child.hashed = null;
    child.hashed_bytes = 0;
    child.dict = null;
    heap.next_shape_id += 1;
    gc.dup(Value.ref(parent)); // the child owns its parent (acyclic tree edge)
    if (parent.proto) |pr| gc.dup(Value.ref(pr)); // and the inherited proto edge
    heap.shape_hash.put(heap.gpa, pk, child) catch |e| {
        gc.drop(heap, Value.ref(child)); // unwinds the parent/proto dups + frees the cell
        return e;
    };
    return child;
}

/// Builds the lazy atom->slot table by walking the chain once. Best-effort: on OOM, or when the
/// heap budget has no room for it (a deep shape lineage keeps one table per shape, quadratic
/// bytes), the map is freed and the shape keeps a null table (find_slot falls back to the
/// linear walk), so this never propagates an error. A kept table is charged to the heap.
fn build_hashed(heap: *gc.Heap, shape: *Shape) void {
    const gpa = heap.gpa;
    // Check the table's size before building it: a map at its 80% load for prop_count keys.
    const est_cap = std.math.ceilPowerOfTwo(u64, @as(u64, shape.prop_count) * 5 / 4 + 1) catch return;
    if (!heap.fits(est_cap * (@sizeOf(u32) * 2 + 1))) return;
    var map: std.AutoHashMapUnmanaged(u32, u32) = .{};
    // One allocation at its final size: growing by rehash would hold old and new arrays at once.
    map.ensureTotalCapacity(gpa, shape.prop_count) catch return;
    var cur: ?*Shape = shape;
    var depth: u32 = 0;
    while (cur) |s| : (cur = s.parent) {
        if (s.parent == null) break; // the root carries no key
        assert(depth < limits.shape_depth_max);
        depth += 1;
        const packed_v = s.slot_index | (@as(u32, s.key_flags) << hashed_slot_bits);
        map.put(gpa, s.key_atom, packed_v) catch {
            map.deinit(gpa);
            return;
        };
    }
    // The map's capacity in keys, values and metadata bytes.
    const bytes: u64 = @as(u64, map.capacity()) * (@sizeOf(u32) * 2 + 1);
    if (!heap.fits(bytes)) {
        map.deinit(gpa);
        return;
    }
    heap.account_alloc(bytes);
    shape.hashed_bytes = @intCast(bytes);
    shape.hashed = map;
}

// Dictionary mode. Past shape_props_max own keys an object leaves the shared-shape tree: a deep lineage would
// cost a table per shape (quadratic bytes). Its own shape then keeps every key in one hash
// (atom -> slot | flags) plus the insertion order, and grows, reflags and shrinks in place;
// each change takes a fresh shape id, so an inline cache keyed on the old id misses. Bounded
// by property_count_max and the heap budget.

/// The bytes a dictionary shape's tables hold: the hash's keys, values and metadata, the
/// key-order arrays and their header.
fn dict_bytes(s: *const Shape) u64 {
    const dk = s.dict.?;
    const map_cap: u64 = if (s.hashed) |h| h.capacity() else 0;
    return map_cap * (@sizeOf(u32) * 2 + 1) + dk.keys.capacity * @sizeOf(u32) + dk.flags.capacity + @sizeOf(DictKeys);
}

/// Bring the heap's byte total in line with a dictionary shape's tables after they changed.
fn dict_recharge(heap: *gc.Heap, s: *Shape) void {
    const now = dict_bytes(s);
    const was: u64 = s.hashed_bytes;
    if (now > was) heap.account_alloc(now - was) else {
        assert(heap.bytes_allocated >= was - now);
        heap.bytes_allocated -= was - now;
    }
    s.hashed_bytes = @intCast(now);
}

/// A fresh shape id for a dictionary shape that changed in place: no inline cache keyed on
/// the old id may answer for the new layout.
fn dict_touch(heap: *gc.Heap, s: *Shape) void {
    assert(s.dict != null);
    s.id = heap.next_shape_id;
    heap.next_shape_id += 1;
}

fn pack_slot(slot: u32, flags: u8) u32 {
    assert(slot <= hashed_slot_mask);
    return slot | (@as(u32, flags) << hashed_slot_bits);
}

/// Move `obj` onto a dictionary shape of its own carrying its keys, flags and prototype. On
/// error `obj` is left exactly as it was.
fn to_dictionary(heap: *gc.Heap, obj: *Object) gc.Error!void {
    const old = obj.shape;
    assert(old.dict == null);
    const n = old.prop_count;
    if (heap.shape_count >= limits.shape_count_max) return error.TooManyShapes;
    // The tables at twice the keys, so the next adds do not rehash at once.
    const room: u32 = @max(n * 2, 16);
    try heap.admit(@as(u64, room) * (@sizeOf(u32) * 2 + 1) * 2 + @as(u64, room) * 5 + @sizeOf(DictKeys));
    const gpa = heap.gpa;
    const dk = try gpa.create(DictKeys);
    dk.* = .{ .intrinsic_proto = old.proto == null and object_prototype(heap, obj) != null };
    errdefer {
        dk.keys.deinit(gpa);
        dk.flags.deinit(gpa);
        gpa.destroy(dk);
    }
    try dk.keys.ensureTotalCapacity(gpa, room);
    try dk.flags.ensureTotalCapacity(gpa, room);
    dk.keys.items.len = n;
    dk.flags.items.len = n;
    _ = own_atoms_flags(obj, dk.keys.items, dk.flags.items);
    var map: std.AutoHashMapUnmanaged(u32, u32) = .{};
    errdefer map.deinit(gpa);
    try map.ensureTotalCapacity(gpa, room);
    for (dk.keys.items, dk.flags.items, 0..) |k, f, i| map.putAssumeCapacity(k, pack_slot(@intCast(i), f));
    const s = try heap.create(Shape, .shape);
    heap.shape_count += 1;
    s.id = heap.next_shape_id;
    heap.next_shape_id += 1;
    s.parent = null; // never in the transition tree (nor the shape hash)
    s.parent_id = 0;
    s.key_atom = 0;
    s.key_flags = 0;
    s.proto = old.proto;
    if (old.proto) |p| gc.dup(Value.ref(p)); // the shape owns its proto edge
    s.slot_index = 0;
    s.prop_count = n;
    s.hashed = map;
    s.hashed_bytes = 0;
    s.dict = dk;
    dict_recharge(heap, s);
    gc.drop(heap, Value.ref(old)); // release the old (possibly shared) shape
    obj.shape = s;
    assert(obj.slots.len >= obj.shape.prop_count);
}

/// Add the new key `key` with `flags` and value `v` to `obj` in dictionary mode (moving it
/// there first when it is still on a shared shape). The caller still owns `v` on error.
fn dict_add(heap: *gc.Heap, obj: *Object, key: u32, v: Value, flags: u8) gc.Error!void {
    if (obj.shape.dict == null) try to_dictionary(heap, obj);
    const s = obj.shape;
    const dk = s.dict.?;
    const n = s.prop_count;
    assert(s.find_slot(key) == null);
    if (n >= limits.property_count_max) return error.PropertyCountExceeded;
    const gpa = heap.gpa;
    // The slot buffer grows by half again, so a long run of adds copies it O(log n) times.
    if (obj.slots.len <= n) {
        const cap: usize = @max(@as(usize, n) + 1, @as(usize, n) + n / 2);
        const old_len = obj.slots.len;
        try heap.admit((cap - old_len) * @sizeOf(Value));
        obj.slots = try gpa.realloc(obj.slots, cap);
        @memset(obj.slots[old_len..], Value.undef);
        heap.account_alloc((cap - old_len) * @sizeOf(Value));
    }
    // The tables grow amortized; admit an add's share before they do.
    try heap.admit(32);
    try dk.keys.ensureUnusedCapacity(gpa, 1);
    try dk.flags.ensureUnusedCapacity(gpa, 1);
    try s.hashed.?.put(gpa, key, pack_slot(n, flags));
    dk.keys.appendAssumeCapacity(key);
    dk.flags.appendAssumeCapacity(flags);
    obj.slots[n] = v;
    s.prop_count = n + 1;
    dict_touch(heap, s);
    dict_recharge(heap, s);
}

/// Give the own key `key` of dictionary-mode `obj` the attribute `flags`, in place.
fn dict_reflag(heap: *gc.Heap, obj: *Object, key: u32, flags: u8) void {
    const s = obj.shape;
    const dk = s.dict.?;
    const p = s.hashed.?.getPtr(key).?;
    const slot = p.* & hashed_slot_mask;
    p.* = pack_slot(slot, flags);
    dk.flags.items[slot] = flags;
    dict_touch(heap, s);
}

/// Remove the own key at `slot` from dictionary-mode `obj`, keeping the others in insertion
/// order (the later slots shift down one). Drops the removed value's ref.
fn dict_remove(heap: *gc.Heap, obj: *Object, slot: u32) void {
    const s = obj.shape;
    const dk = s.dict.?;
    const n = s.prop_count;
    assert(slot < n);
    gc.drop(heap, obj.slots[slot]);
    std.mem.copyForwards(Value, obj.slots[slot .. n - 1], obj.slots[slot + 1 .. n]);
    obj.slots[n - 1] = Value.undef;
    _ = s.hashed.?.remove(dk.keys.items[slot]);
    _ = dk.keys.orderedRemove(slot);
    _ = dk.flags.orderedRemove(slot);
    var i: u32 = slot;
    while (i < n - 1) : (i += 1) s.hashed.?.getPtr(dk.keys.items[i]).?.* = pack_slot(i, dk.flags.items[i]);
    s.prop_count = n - 1;
    dict_touch(heap, s);
}

/// An array's integrity level: `no_ext` takes no new element, `sealed` also loses none, and
/// `frozen` also changes none (nor its length).
pub const Integrity = enum(u8) {
    none,
    no_ext,
    sealed,
    frozen,

    pub fn at_least(self: Integrity, other: Integrity) bool {
        return @intFromEnum(self) >= @intFromEnum(other);
    }
};

/// Whether a write may land in element `idx` of `arr`: a frozen array's are read-only, and one
/// that takes no new element keeps its length.
pub fn array_index_writable(arr: *const Array, idx: usize) bool {
    if (arr.length_locked and idx >= arr.items.len) return false;
    return switch (arr.integrity) {
        .none => true,
        .no_ext, .sealed => idx < arr.items.len,
        .frozen => false,
    };
}

/// Whether `arr.length = new_len` may land: a frozen array's length is read-only, and a sealed
/// one's elements cannot be deleted, so it cannot shrink.
pub fn array_length_writable(arr: *const Array, new_len: usize) bool {
    if (arr.length_locked) return new_len == arr.items.len;
    return switch (arr.integrity) {
        .none, .no_ext => true,
        .sealed => new_len >= arr.items.len,
        .frozen => false,
    };
}

pub const Array = struct {
    header: gc.GCHeader align(header_align),
    items: []Value = &.{},
    props: ?*Object = null,
    // Object.preventExtensions / seal / freeze on the array (its elements and length).
    integrity: Integrity = .none,
    // defineProperty(arr, 'length', { writable: false }): the length stays (no element past it).
    length_locked: bool = false,
    // The element slots charged to the heap's byte total (recharge_items keeps it at
    // items.len; freeing the array releases exactly this many).
    charged: u32 = 0,
};

/// Before `arr` grows to `new_len` elements: whether the heap budget admits the growth.
pub fn admit_items(heap: *gc.Heap, arr: *const Array, new_len: usize) gc.Error!void {
    if (new_len <= arr.charged) return;
    try heap.admit(@as(u64, new_len - arr.charged) * @sizeOf(Value));
}

/// After `arr.items` changed length: settle the heap's byte total to it, so the heap budget sees
/// array elements (growth was admitted first, admit_items).
pub fn recharge_items(heap: *gc.Heap, arr: *Array) void {
    const now: u32 = @intCast(arr.items.len);
    if (now > arr.charged) {
        heap.account_alloc(@as(u64, now - arr.charged) * @sizeOf(Value));
    } else {
        const less = @as(u64, arr.charged - now) * @sizeOf(Value);
        assert(heap.bytes_allocated >= less);
        heap.bytes_allocated -= less;
    }
    arr.charged = now;
}

pub const ByteBuffer = struct {
    header: gc.GCHeader align(header_align),
    bytes: []u8 = &.{},
};

pub const Closure = struct {
    header: gc.GCHeader align(header_align),
    proto: *const bc.FnProto,
    captures: []Value = &.{},
    // The program owning proto's chunk; the closure holds one ref so the bytecode
    // outlives the run that compiled it (released when the closure is freed). Null
    // only for test closures built without a real program.
    program: ?*bc.Program = null,
    // The function's own properties (statics, plus the auto-vivified `prototype`),
    // lazily created on first write/read. An owning edge dropped through the GC
    // children-walk, not free_cell. Null until a property is first stored.
    props: ?*Object = null,
    // The empty shape every `new f()` instance starts at: its `.proto` is this
    // function's `prototype` object. Minted once, then shared by all instances so
    // they collapse onto one shape tree. An owning edge (the GC children-walk drops
    // it); null until the first construction.
    proto_shape: ?*Shape = null,
    // An arrow's `this`: the `this` of the frame that made it, which each call of the arrow
    // enters with. An owning edge (the GC children-walk drops it); undefined for any other
    // function.
    lexical_this: Value = Value.undef,
};

/// A single-slot heap box holding one Value: the shared mutable binding model for a
/// closure that reassigns a captured outer-function local. The declaring frame's local slot
/// and every closure that captures the variable hold a ref on the same cell, so a write
/// through any of them is visible to all. `value` is an owning edge (the cell's one GC
/// child), dropped through the collector's children-walk and freed with the cell. A
/// captured-but-never-assigned variable needs no cell - it stays a by-value snapshot.
pub const Cell = struct {
    header: gc.GCHeader align(header_align),
    value: Value = Value.undef,
};

/// A two-slot heap box holding a property's getter and setter, the storage behind an
/// accessor (get/set) property: a property whose shape flags carry attr_accessor keeps this
/// cell in its slot instead of a data value. `get` and `set` are each a callable Value or
/// undefined - the two owning GC children, dropped through the collector's children-walk and
/// freed with the cell. A getter closure that captures the owning object forms a cycle the
/// collector reclaims. The cell never escapes into a user-facing Value (the attr_accessor flag
/// intercepts every slot read, dispatching the getter/setter), like a Cell or a Shape.
pub const Accessor = struct {
    header: gc.GCHeader align(header_align),
    get: Value = Value.undef,
    set: Value = Value.undef,
};

pub const PromiseState = enum { pending, fulfilled, rejected };

/// One reaction parked on a promise. A then() reaction runs its handlers and
/// settles `result` with their outcome. An await reaction (coro != null) instead
/// resumes a suspended async coroutine when the promise settles, with no chained
/// result. Each owned reference is held until the reaction becomes a job.
pub const Reaction = struct {
    on_fulfilled: Value,
    on_rejected: Value,
    result: ?*Promise,
    coro: ?*Coroutine = null,
    // A combinator reaction updates a shared combinator state at this input index
    // when the promise settles (Promise.all/race/allSettled/any).
    combinator: ?*CombinatorState = null,
    combinator_index: u32 = 0,
};

/// A Promise: state + the fulfillment value or rejection reason + the reactions
/// awaiting settlement (cleared once settled - they become microtask jobs). All
/// of result and the reactions' values are owned (GC) references, so the cycle
/// collector walks them; Promise graphs commonly form cycles.
pub const Promise = struct {
    header: gc.GCHeader align(header_align),
    state: PromiseState = .pending,
    result: Value = Value.undef,
    reactions: std.ArrayListUnmanaged(Reaction) = .empty,
    // Set once any reaction is registered. A promise that rejects while still
    // unhandled is reported to the host's unhandled-rejection hook.
    handled: bool = false,
    // The promise's own named properties (p.tag = 1), vivified on the first write.
    props: ?*Object = null,
};

pub const CoroStatus = enum { suspended_start, suspended, running, completed };

/// A suspended generator's saved frame: the closure it runs, the saved ip, and -
/// while suspended - the owned locals window and value-stack segment copied off
/// the shared VM stacks. While running these slices are emptied (the live state
/// is back on the VM). The collector walks the closure and both saved slices.
pub const Coroutine = struct {
    header: gc.GCHeader align(header_align),
    closure: *Closure,
    status: CoroStatus = .suspended_start,
    ip: u32 = 0,
    saved_locals: []Value = &.{},
    saved_stack: []Value = &.{},
    // The try regions open in the frame when it suspended (innermost last), so a throw after the
    // resume reaches the right catch or finally. Plain data: no references.
    saved_handlers: []SavedHandler = &.{},
    // For an async function: the promise its call returned, resolved when the
    // coroutine completes and rejected if an awaited promise rejects. Null for a
    // plain generator. The coroutine owns this reference.
    result_promise: ?*Promise = null,
    // Set by generator.return() before it resumes a generator suspended at a yield: the code after
    // that yield then closes the for-of iterators open there and returns the sent value.
    return_requested: bool = false,
    // The generator object's own named properties, vivified on the first write.
    props: ?*Object = null,
};

/// One try region a suspended coroutine frame had open: its catch entry and the frame-relative
/// slot the thrown value lands in.
pub const SavedHandler = struct { catch_pc: u32, catch_reg: u32 };

pub const CombinatorKind = enum { all, race, all_settled, any };

/// Shared state for a Promise combinator (all/race/allSettled/any): the result
/// promise it settles, a slots buffer collecting per-input values/reasons, the
/// count still pending, and whether it has already settled (race/any/first-
/// reject settle once). The collector walks result and the slots.
pub const CombinatorState = struct {
    header: gc.GCHeader align(header_align),
    kind: CombinatorKind,
    result: *Promise,
    slots: []Value = &.{},
    remaining: u32 = 0,
    settled: bool = false,
};

/// One registration in a FinalizationRegistry: a weak reference to a target (a
/// bare header, non-owning, like WeakRef.target) plus an owned held value handed
/// to the cleanup callback. `target` is nulled once the target dies - on fire or
/// when a collection reclaims it - so a reused address can never re-match it.
pub const FinCell = struct {
    target: ?*gc.GCHeader,
    held: Value,
};

/// A FinalizationRegistry: a cleanup callback plus the cells it watches. When a
/// cell's target is freed, the cell fires (its held value is queued for the
/// callback) - the heap threads every registry on its fin_list, mirroring how the
/// weak_list watches WeakRef targets. The collector walks cleanup and each held
/// value (owned); targets are weak and not walked.
pub const FinalizationRegistry = struct {
    header: gc.GCHeader align(header_align),
    cleanup: Value,
    cells: std.ArrayListUnmanaged(FinCell) = .empty,
    next_fin: ?*FinalizationRegistry = null,
    prev_fin: ?*FinalizationRegistry = null,
};

/// A weak reference: it points at a target GC object without owning a ref, and is
/// nulled when that target is freed. next_weak/prev_weak thread the heap's weak
/// list so a target's free can reach every WeakRef pointing at it. The cycle
/// collector treats the target edge as non-owning (it neither decrefs nor marks
/// through it).
pub const WeakRef = struct {
    header: gc.GCHeader align(header_align),
    target: ?*gc.GCHeader = null,
    next_weak: ?*WeakRef = null,
    prev_weak: ?*WeakRef = null,

    /// The live target, or undefined once it has been collected.
    pub fn deref(self: *const WeakRef) Value {
        const target = self.target orelse return Value.undef;
        return switch (target.kind()) {
            .string => Value.ref(gc.parent_of(String, target)),
            .symbol => Value.ref(gc.parent_of(Symbol, target)),
            .object => Value.ref(gc.parent_of(Object, target)),
            .array => Value.ref(gc.parent_of(Array, target)),
            .closure => Value.ref(gc.parent_of(Closure, target)),
            .weak_ref => Value.ref(gc.parent_of(WeakRef, target)),
            .promise => Value.ref(gc.parent_of(Promise, target)),
            .coroutine => Value.ref(gc.parent_of(Coroutine, target)),
            .combinator => Value.ref(gc.parent_of(CombinatorState, target)),
            .finalization_registry => Value.ref(gc.parent_of(FinalizationRegistry, target)),
            .byte_buffer => unreachable, // byte buffers are internal hidden-slot payloads
            .cell => unreachable, // a cell is never a weak-reference target
            .accessor => unreachable, // an accessor is never a weak-reference target
            .shape => unreachable, // a shape is never a weak-reference target
        };
    }
};

// create() only initializes the header, so each constructor sets the payload.
// A fresh object enters at ref_count 1, owned by the caller.

pub fn new_object(heap: *gc.Heap) gc.Error!*Object {
    const root = try heap.root_shape_of();
    const obj = try heap.create(Object, .object);
    obj.shape = root;
    gc.dup(Value.ref(root)); // the object owns a ref on its (initially empty) shape
    obj.slots = &.{};
    obj.extensible = true; // create() inits only the header; a fresh object is extensible
    assert(obj.header.ref_count == 1);
    return obj;
}

/// An empty object whose slots are presized to `n` reserved (undef) entries - one
/// allocation for a whole object literal, so the `n` property adds fill in place
/// instead of reallocating each time. shape stays the root until keys are added.
pub fn new_object_sized(heap: *gc.Heap, n: u32) gc.Error!*Object {
    const obj = try new_object(heap);
    if (n == 0) return obj;
    errdefer gc.drop(heap, Value.ref(obj));
    try heap.admit(@as(u64, n) * @sizeOf(Value));
    const slots = try heap.gpa.alloc(Value, n);
    @memset(slots, Value.undef); // reserved slots are a no-GC immediate until a key fills them
    heap.account_alloc(@as(u64, n) * @sizeOf(Value));
    obj.slots = slots;
    return obj;
}

pub fn new_array(heap: *gc.Heap, items: []Value) gc.Error!*Array {
    const arr = try heap.create(Array, .array);
    arr.items = items;
    arr.props = null;
    arr.integrity = .none;
    arr.length_locked = false;
    arr.charged = 0;
    admit_items(heap, arr, items.len) catch |err| {
        // The caller still owns `items` on failure: give them back before freeing the cell.
        arr.items = &.{};
        gc.drop(heap, Value.ref(arr));
        return err;
    };
    recharge_items(heap, arr);
    assert(arr.header.ref_count == 1);
    return arr;
}

/// The named-property object behind a function, array, promise or generator object (vivified
/// on first use), or null for a kind with none. Plain objects carry their keys themselves.
pub fn side_props(heap: *gc.Heap, v: Value) gc.Error!?*Object {
    return switch (v.kind()) {
        .array => try array_props(heap, v.as(Array)),
        .closure => try closure_props(heap, v.as(Closure)),
        .promise => blk: {
            const p = v.as(Promise);
            if (p.props == null) p.props = try new_object(heap);
            break :blk p.props;
        },
        .coroutine => blk: {
            const c = v.as(Coroutine);
            if (c.props == null) c.props = try new_object(heap);
            break :blk c.props;
        },
        else => null,
    };
}

/// `delete v[key]` on a function, array, promise or generator object's named key: its props hold
/// the own keys. A function's own length and name move into its props first, so a delete
/// removes them; its prototype is not configurable (false), nor is an array's length.
pub fn delete_side_key(heap: *gc.Heap, v: Value, key: u32) gc.Error!bool {
    if (!is_symbol_key(key)) {
        const name = heap.atoms.name(key);
        if (v.is(.array) and std.mem.eql(u8, name, "length")) return false;
        if (v.is(.closure)) {
            if (std.mem.eql(u8, name, "prototype")) return false;
            if (std.mem.eql(u8, name, "length") or std.mem.eql(u8, name, "name")) {
                _ = try closure_props(heap, v.as(Closure));
            }
        }
    }
    const props = side_props_peek(v) orelse return true;
    return delete_key(heap, props, key);
}

/// Whether a value of this kind keeps its named own keys in a props object (side_props).
pub fn side_props_kind(k: Kind) bool {
    return switch (k) {
        .array, .closure, .promise, .coroutine => true,
        else => false,
    };
}

/// side_props without vivifying: the object if it exists.
pub fn side_props_peek(v: Value) ?*Object {
    return switch (v.kind()) {
        .array => v.as(Array).props,
        .closure => v.as(Closure).props,
        .promise => v.as(Promise).props,
        .coroutine => v.as(Coroutine).props,
        else => null,
    };
}

pub fn array_props(heap: *gc.Heap, arr: *Array) gc.Error!*Object {
    if (arr.props) |p| return p;
    const p = try new_object(heap);
    arr.props = p;
    return p;
}

pub fn resize_array(heap: *gc.Heap, arr: *Array, new_len: usize) gc.Error!void {
    const old_len = arr.items.len;
    if (new_len == old_len) return;
    if (new_len < old_len) {
        for (arr.items[new_len..old_len]) |*slot| {
            gc.drop(heap, slot.*);
            slot.* = Value.undef;
        }
        if (heap.gpa.realloc(arr.items, new_len)) |shrunk| arr.items = shrunk else |_| {}
        recharge_items(heap, arr);
        return;
    }
    try admit_items(heap, arr, new_len);
    const grown = try heap.gpa.realloc(arr.items, new_len);
    @memset(grown[old_len..new_len], Value.undef);
    arr.items = grown;
    recharge_items(heap, arr);
}

fn object_set_dup(heap: *gc.Heap, obj: *Object, key: u32, v: Value, flags: u8) gc.Error!void {
    gc.dup(v);
    define(heap, obj, key, v, flags) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

pub fn new_arguments_object(heap: *gc.Heap, args: []const Value) gc.Error!*Object {
    const obj = try new_object_sized(heap, @intCast(args.len + 2));
    errdefer gc.drop(heap, Value.ref(obj));
    const len_key = try heap.atoms.intern(heap.gpa, "length");
    try define(heap, obj, len_key, Value.num(@floatFromInt(args.len)), attr_default);
    var buf: [24]u8 = undefined;
    for (args, 0..) |arg, i| {
        const name = std.fmt.bufPrint(&buf, "{d}", .{i}) catch return error.OutOfMemory;
        const key = try heap.atoms.intern(heap.gpa, name);
        try object_set_dup(heap, obj, key, arg, attr_default);
    }
    const brand_key = try heap.atoms.intern(heap.gpa, arguments_data_key);
    try define(heap, obj, brand_key, Value.undef, attr_writable | attr_configurable);
    return obj;
}

/// A fresh Array holding dup'd copies of `vals` (borrowed in) - the rest-parameter
/// builder over an arguments object's element slice.
pub fn new_array_dup(heap: *gc.Heap, vals: []const Value) gc.Error!*Array {
    assert(vals.len <= limits.call_args_max);
    if (vals.len == 0) return new_array(heap, &.{});
    const items = try heap.gpa.alloc(Value, vals.len);
    for (items, vals) |*slot, v| {
        gc.dup(v);
        slot.* = v;
    }
    return new_array(heap, items) catch |e| {
        for (items) |v| gc.drop(heap, v);
        heap.gpa.free(items);
        return e;
    };
}

/// A fresh array holding shallow copies of `src.items[start..]` - the array-destructuring rest
/// element `[a, ...r]` (source.slice(start)). `start` past the end yields an empty array. Each
/// copied element takes its own ref; on OOM the partial buffer's refs are dropped and freed.
/// `src` is unchanged.
pub fn array_rest(heap: *gc.Heap, src: *const Array, start: u32) gc.Error!*Array {
    const len: u32 = @intCast(src.items.len);
    const from = @min(start, len);
    const count = len - from;
    if (count == 0) return new_array(heap, &.{});
    // The array items buffer is not billed (free_cell bills only the Array cell), matching
    // new_array / make_array; only the cell itself counts toward the heap total.
    const items = try heap.gpa.alloc(Value, count);
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const v = src.items[from + i];
        gc.dup(v);
        items[i] = v;
    }
    return new_array(heap, items) catch |e| {
        for (items[0..count]) |v| gc.drop(heap, v);
        heap.gpa.free(items);
        return e;
    };
}

/// A fresh object holding shallow copies of every own enumerable property of `src`, in
/// insertion order - the object-destructuring rest `{a, ...r}` before the bound keys are
/// deleted. Each copied value takes its own ref; on OOM the partial object is dropped and the
/// error propagates. `src` is unchanged.
pub fn clone_enumerable(heap: *gc.Heap, src: *const Object) gc.Error!*Object {
    const n = src.shape.prop_count;
    const out = try new_object_sized(heap, n);
    errdefer gc.drop(heap, Value.ref(out));
    if (n == 0) return out;
    const atoms_buf = try heap.gpa.alloc(u32, n);
    defer heap.gpa.free(atoms_buf);
    const count = own_enum_atoms(src, atoms_buf);
    var i: u32 = 0;
    while (i < count) : (i += 1) {
        const key = atoms_buf[i];
        const v = src.get(key);
        gc.dup(v);
        out.set(heap, key, v) catch |e| {
            gc.drop(heap, v); // set transfers the ref only on success
            return e;
        };
    }
    return out;
}

/// A fresh heap String owning a copy of `bytes` (refcount 1). The source may be
/// freed afterwards; the String keeps its own gpa-owned copy.
pub fn new_string(heap: *gc.Heap, bytes: []const u8) gc.Error!*String {
    if (bytes.len > heap.string_bytes_max) return refuse_string(heap);
    try heap.admit(bytes.len + @sizeOf(String));
    const owned = try heap.gpa.dupe(u8, bytes);
    errdefer heap.gpa.free(owned);
    const s = try heap.create(String, .string);
    s.bytes = owned;
    s.buf = null;
    // create charged the cell; charge the owned byte payload too so the GC-heap
    // high-water reflects the real string memory (freed symmetrically in free_cell).
    heap.account_alloc(owned.len);
    assert(s.header.ref_count == 1);
    return s;
}

/// A fresh heap String of `a` then `b`, built in place (a concatenation needs no scratch copy
/// of the joined text). A result longer than heap.string_bytes_max is refused like new_string.
pub fn new_string_concat(heap: *gc.Heap, a: []const u8, b: []const u8) gc.Error!*String {
    if (a.len + b.len > heap.string_bytes_max) return refuse_string(heap);
    try heap.admit(a.len + b.len + @sizeOf(String));
    const owned = try heap.gpa.alloc(u8, a.len + b.len);
    errdefer heap.gpa.free(owned);
    @memcpy(owned[0..a.len], a);
    @memcpy(owned[a.len..], b);
    const s = try heap.create(String, .string);
    s.bytes = owned;
    s.buf = null;
    heap.account_alloc(owned.len);
    assert(s.header.ref_count == 1);
    return s;
}

/// `left` (its bytes `a`, when the left operand is a heap String) joined with `b`: appended in
/// place when `left` ends at its buffer's high-water mark and the room holds `b`, else copied
/// into a new buffer with room to double. The caller checked the string bound.
fn new_string_buffered(heap: *gc.Heap, left: ?*const String, a: []const u8, b: []const u8) gc.Error!*String {
    const len = a.len + b.len;
    assert(len <= heap.string_bytes_max);
    if (left) |l| if (l.view()) |ab| {
        assert(l.bytes.ptr == ab.data.ptr);
        if (l.bytes.len == ab.used and len <= ab.data.len) {
            try heap.admit(@sizeOf(String));
            const s = try heap.create(String, .string);
            @memcpy(ab.data[ab.used..len], b);
            ab.used = len;
            ab.refs += 1;
            s.bytes = ab.data[0..len];
            s.buf = ab;
            return s;
        }
    };
    // Room to double, at most AppendBuf.room_max past the text: appends stay amortized linear.
    // Only a run's second step comes here (new_string_append), so a one-off costs no spare.
    const cap = @min(len + @min(len, AppendBuf.room_max), heap.string_bytes_max);
    try heap.admit(cap + @sizeOf(String) + @sizeOf(AppendBuf));
    const data = try heap.gpa.alloc(u8, cap);
    errdefer heap.gpa.free(data);
    const ab = try heap.gpa.create(AppendBuf);
    errdefer heap.gpa.destroy(ab);
    const s = try heap.create(String, .string);
    @memcpy(data[0..a.len], a);
    @memcpy(data[a.len..len], b);
    ab.* = .{ .data = data, .used = len, .refs = 1 };
    heap.account_alloc(cap + @sizeOf(AppendBuf));
    s.bytes = data[0..len];
    s.buf = ab;
    assert(s.header.ref_count == 1);
    return s;
}

/// Concatenate where the left operand is a heap String (`s += piece`): its buffer may take the
/// piece in place. Refused past the string bound like new_string.
pub fn new_string_append(heap: *gc.Heap, left: *const String, b: []const u8) gc.Error!*String {
    const a = left.bytes;
    if (a.len + b.len > heap.string_bytes_max) return refuse_string(heap);
    if (left.buf == null) {
        // The first concatenation: exact bytes, and a long result is marked as one.
        const s = try new_string_concat(heap, a, b);
        if (s.bytes.len >= AppendBuf.min_len) s.buf = concat_mark;
        return s;
    }
    return new_string_buffered(heap, left, a, b);
}

/// A fresh heap String that takes ownership of `owned`, a heap.gpa allocation of exactly its
/// length (a native's finished text buffer), with no second copy. Refused like new_string when
/// longer than heap.string_bytes_max (the buffer is then freed). On any error `owned` is freed.
pub fn new_string_adopt(heap: *gc.Heap, owned: []u8) gc.Error!*String {
    if (owned.len > heap.string_bytes_max) {
        heap.gpa.free(owned);
        return refuse_string(heap);
    }
    heap.admit(owned.len + @sizeOf(String)) catch |err| {
        heap.gpa.free(owned);
        return err;
    };
    const s = heap.create(String, .string) catch |err| {
        heap.gpa.free(owned);
        return err;
    };
    s.bytes = owned;
    s.buf = null;
    heap.account_alloc(owned.len);
    assert(s.header.ref_count == 1);
    return s;
}

fn refuse_string(heap: *gc.Heap) gc.Error {
    heap.string_refused = true;
    return error.OutOfMemory;
}

/// A fresh unique heap Symbol (refcount 1). `desc` null is an undefined description; any
/// other slice is copied into gpa-owned bytes (the source may be freed afterwards). The
/// identity is the cell pointer, so two new_symbol calls are never `===`.
pub fn new_symbol(heap: *gc.Heap, desc: ?[]const u8) gc.Error!*Symbol {
    const owned: ?[]const u8 = if (desc) |d| try heap.gpa.dupe(u8, d) else null;
    errdefer if (owned) |o| heap.gpa.free(o);
    const sym = try heap.create(Symbol, .symbol);
    sym.desc = owned;
    // create charged the cell; charge the owned description bytes too (freed symmetrically
    // in free_cell) so the GC-heap high-water reflects the real symbol memory.
    if (owned) |o| heap.account_alloc(o.len);
    assert(sym.header.ref_count == 1);
    return sym;
}

/// A compact mutable byte buffer used by ArrayBuffer. The payload is charged like String bytes,
/// but stores raw u8 values so byte-addressed APIs do not allocate one Value per byte.
pub fn new_byte_buffer(heap: *gc.Heap, len: usize) gc.Error!*ByteBuffer {
    try heap.admit(len + @sizeOf(ByteBuffer));
    const bytes = try heap.gpa.alloc(u8, len);
    errdefer heap.gpa.free(bytes);
    @memset(bytes, 0);
    const b = try heap.create(ByteBuffer, .byte_buffer);
    b.bytes = bytes;
    heap.account_alloc(bytes.len);
    assert(b.header.ref_count == 1);
    return b;
}

/// The high bit partitions the u32 property-key space: clear = a string atom
/// (an AtomTable index), set = a symbol key (a SymbolKeys index). The shape and
/// transition layers compare keys as opaque u32s, so both kinds flow through one
/// slot pipeline; only name-decoding consumers branch on the bit.
pub const symbol_key_bit: u32 = 1 << 31;

pub fn is_symbol_key(key: u32) bool {
    return key & symbol_key_bit != 0;
}

/// The engine's symbol property keys: a Symbol cell <-> u32 key map keyed by
/// pointer identity, on the AtomTable pattern. Two symbols with equal
/// descriptions get distinct keys, and a string never aliases a symbol key.
/// Entries hold a strong ref (engine-durable, dropped wholesale at heap deinit)
/// and are capped by symbol_key_max so a key flood fails fast.
pub const SymbolKeys = struct {
    map: std.AutoHashMapUnmanaged(*Symbol, u32) = .{},
    symbols: std.ArrayListUnmanaged(*Symbol) = .empty,

    /// The key for `sym`, minting one (and taking a strong ref on the cell) if
    /// absent. The define/install path; plain reads use lookup and never mint.
    pub fn intern(self: *SymbolKeys, gpa: std.mem.Allocator, sym: *Symbol) gc.Error!u32 {
        const gop = try self.map.getOrPut(gpa, sym);
        if (gop.found_existing) return gop.value_ptr.*;
        if (self.symbols.items.len >= limits.symbol_key_max) {
            _ = self.map.remove(sym);
            return error.TooManySymbolKeys;
        }
        self.symbols.append(gpa, sym) catch |err| {
            _ = self.map.remove(sym);
            return err;
        };
        gc.dup(Value.ref(sym));
        gop.value_ptr.* = @as(u32, @intCast(self.symbols.items.len - 1)) | symbol_key_bit;
        assert(self.symbols.items.len == self.map.count());
        return gop.value_ptr.*;
    }

    /// The key for `sym` if it was ever used as one, else null, without
    /// minting, so a computed read of a never-keyed symbol is a plain miss.
    pub fn lookup(self: *const SymbolKeys, sym: *Symbol) ?u32 {
        return self.map.get(sym);
    }

    /// The Symbol cell behind a symbol key (borrowed; the table owns it).
    pub fn at(self: *const SymbolKeys, key: u32) *Symbol {
        assert(is_symbol_key(key));
        const index = key & ~symbol_key_bit;
        assert(index < self.symbols.items.len);
        return self.symbols.items[index];
    }

    pub fn count(self: *const SymbolKeys) u32 {
        return @intCast(self.symbols.items.len);
    }
};

/// The spec's well-known symbols, one singleton cell each, created lazily on the
/// heap (independent of whether the Symbol built-in is registered) so intrinsics
/// can install symbol-keyed methods with the real cells.
pub const WellKnown = enum(u8) {
    iterator,
    async_iterator,
    has_instance,
    to_primitive,
    to_string_tag,
    species,
    match,
    match_all,
    replace,
    search,
    split,
    is_concat_spreadable,
    unscopables,
    dispose,
    async_dispose,

    pub const count = @typeInfo(WellKnown).@"enum".field_names.len;

    /// The spec description ("Symbol.iterator"), also the name the Symbol
    /// global exposes it under (minus the "Symbol." prefix).
    pub fn desc(self: WellKnown) []const u8 {
        return switch (self) {
            .iterator => "Symbol.iterator",
            .async_iterator => "Symbol.asyncIterator",
            .has_instance => "Symbol.hasInstance",
            .to_primitive => "Symbol.toPrimitive",
            .to_string_tag => "Symbol.toStringTag",
            .species => "Symbol.species",
            .match => "Symbol.match",
            .match_all => "Symbol.matchAll",
            .replace => "Symbol.replace",
            .search => "Symbol.search",
            .split => "Symbol.split",
            .is_concat_spreadable => "Symbol.isConcatSpreadable",
            .unscopables => "Symbol.unscopables",
            .dispose => "Symbol.dispose",
            .async_dispose => "Symbol.asyncDispose",
        };
    }
};

/// The property key of a well-known symbol, minting the singleton cell (and its
/// key-table entry, which owns the cell for the engine's life) on first use -
/// independent of whether the Symbol built-in is registered, so intrinsics can
/// install symbol-keyed methods unconditionally.
pub fn well_known_key(heap: *gc.Heap, which: WellKnown) gc.Error!u32 {
    const slot = &heap.well_known[@intFromEnum(which)];
    if (slot.*) |key| return key;
    const sym = try new_symbol(heap, which.desc());
    const key = heap.symbol_keys.intern(heap.gpa, sym) catch |e| {
        gc.drop(heap, Value.ref(sym));
        return e;
    };
    gc.drop(heap, Value.ref(sym)); // the key table's strong ref keeps it alive
    assert(is_symbol_key(key));
    slot.* = key;
    return key;
}

/// The singleton cell for a well-known symbol, borrowed: the key table owns it
/// for the engine's life; dup before storing it anywhere refcounted.
pub fn well_known_symbol(heap: *gc.Heap, which: WellKnown) gc.Error!*Symbol {
    const key = try well_known_key(heap, which);
    return heap.symbol_keys.at(key);
}

/// The key of a well-known symbol if its singleton was ever minted, else null.
/// The read-side twin of well_known_key: nothing can live under an unminted
/// key, so a miss is a plain property miss, never an error.
pub fn well_known_key_lookup(heap: *const gc.Heap, which: WellKnown) ?u32 {
    return heap.well_known[@intFromEnum(which)];
}

/// Install `v` under a well-known symbol key with set_named's attribute policy
/// (a callable is non-enumerable, like every built-in method).
pub fn set_well_known(heap: *gc.Heap, obj: *Object, which: WellKnown, v: Value) gc.Error!void {
    const key = try well_known_key(heap, which);
    assert(is_symbol_key(key));
    const flags: u8 = if (is_callable(v, &heap.atoms))
        attr_writable | attr_configurable
    else
        attr_default;
    try define(heap, obj, key, v, flags);
}

/// A property key's display name for error messages and reflection: the atom
/// text for a string key, the symbol's description for a symbol key. Never
/// indexes the atom table with a tagged id (that would read out of bounds).
pub fn key_display_name(heap: *const gc.Heap, key: u32) []const u8 {
    if (is_symbol_key(key)) {
        return heap.symbol_keys.at(key).desc orelse "Symbol()";
    }
    return heap.atoms.name(key);
}

/// The global-registry Symbol for `key` (Symbol.for): the existing registered symbol, or a
/// fresh one registered under `key`, so Symbol.for(k) === Symbol.for(k). Returns a new caller
/// ref; the registry keeps its own (the create ref). The registry keys on the symbol's own
/// description bytes (a registry symbol always has `desc == key`), like the string pool, so a
/// freed symbol frees its key with it.
pub fn intern_symbol(heap: *gc.Heap, key: []const u8) gc.Error!*Symbol {
    if (heap.symbol_registry.get(key)) |s| {
        assert(s.desc != null and std.mem.eql(u8, s.desc.?, key));
        gc.dup(Value.ref(s));
        return s;
    }
    const sym = try new_symbol(heap, key); // ref 1 = the registry's ref; desc == key
    const owned_key = sym.desc.?; // new_symbol(non-null) always sets desc
    heap.symbol_registry.put(heap.gpa, owned_key, sym) catch |e| {
        gc.drop(heap, Value.ref(sym));
        return e;
    };
    gc.dup(Value.ref(sym)); // the caller's ref (the registry holds the create ref)
    return sym;
}

/// The pooled heap String for `bytes`, pooling a new one if absent; null if the pool is
/// full or a put fails (the caller then builds an uncached String). The returned String is
/// owned by the pool (no caller ref) and, since the pool never evicts, stays valid for
/// the engine's life, so a caller may cache the pointer and dup it per use.
pub fn pooled_string(heap: *gc.Heap, bytes: []const u8) gc.Error!?*String {
    if (heap.string_pool.get(bytes)) |s| {
        assert(std.mem.eql(u8, s.bytes, bytes)); // the pool returned the right String
        return s;
    }
    if (heap.string_pool.count() >= limits.string_pool_max) return null;
    // A source literal is pooled even at the heap budget (within its grace): the pool is bounded
    // by the program's text, and a catch handler at the budget must still be able to run.
    const was = heap.budget_grace;
    heap.budget_grace = true;
    defer heap.budget_grace = was;
    const s = try new_string(heap, bytes); // ref_count 1 = the pool's ref
    // Key on the String's own bytes (no extra copy). On a put OOM the pool must hold no
    // half-inserted ref, so free this one and report uncached (the caller builds its own).
    heap.string_pool.put(heap.gpa, s.bytes, s) catch {
        gc.drop(heap, Value.ref(s));
        return null;
    };
    return s;
}

/// A fresh closure (refcount 1). It takes a ref on `program` (the durable home of
/// proto's chunk) so the bytecode survives the run; pass null only in tests.
pub fn new_closure(
    heap: *gc.Heap,
    proto: *const bc.FnProto,
    captures: []Value,
    program: ?*bc.Program,
) gc.Error!*Closure {
    const clo = try heap.create(Closure, .closure);
    clo.proto = proto;
    clo.captures = captures;
    clo.program = program;
    clo.props = null; // create() only inits the header, so null the lazy edges here
    clo.proto_shape = null;
    clo.lexical_this = Value.undef;
    if (program) |p| p.retain();
    assert(clo.header.ref_count == 1);
    return clo;
}

/// The `this` binding of a frame entering `closure`, set up in place: any function but an arrow
/// keeps the passed `this_val`; an arrow drops it and enters with the `this` it kept from the
/// frame that made it (see arrow_kept_this). An arrow made in a derived constructor before
/// super() kept that frame's this cell: until super() fills it, the arrow's frame is locked
/// (reading `this` is the TDZ ReferenceError) and shares the cell with arrows it makes.
pub inline fn enter_arrow(
    heap: *gc.Heap,
    closure: ?*const Closure,
    this_val: *Value,
    this_locked: *bool,
    this_cell: *?*Cell,
) void {
    const clo = closure orelse return;
    if (clo.proto.is_arrow) {
        @branchHint(.unlikely); // every call enters here: keep the non-arrow path straight
        enter_arrow_kept(heap, clo, this_val, this_locked, this_cell);
    }
}

// The arrow arm of enter_arrow, out of line so the call path stays small.
noinline fn enter_arrow_kept(
    heap: *gc.Heap,
    clo: *const Closure,
    this_val: *Value,
    this_locked: *bool,
    this_cell: *?*Cell,
) void {
    gc.drop(heap, this_val.*);
    const kept = clo.lexical_this;
    if (kept.is(.cell)) {
        const cell = kept.as(Cell);
        gc.dup(kept);
        this_cell.* = cell; // the frame owns this ref
        if (cell.value.is(.undef)) {
            this_val.* = Value.undef;
            this_locked.* = true; // super() has not run yet
            return;
        }
        gc.dup(cell.value);
        this_val.* = cell.value;
        return;
    }
    gc.dup(kept);
    this_val.* = kept;
}

/// A suspending coroutine frame gives back the `this` refs its resume took (enter_arrow); the
/// frame is abandoned without pop_frame, so nothing else would drop them.
pub fn release_this(heap: *gc.Heap, this_val: *Value, this_cell: *?*Cell) void {
    gc.drop(heap, this_val.*);
    this_val.* = Value.undef;
    if (this_cell.*) |cell| gc.drop(heap, Value.ref(cell));
    this_cell.* = null;
}

/// What an arrow made in a frame keeps as its `this` (owned): the frame's `this`, or - while
/// the frame's `this` is locked (a derived constructor before super()) - the frame's this cell,
/// minted on first need and owned by the frame, which super() fills (publish_this).
pub fn arrow_kept_this(heap: *gc.Heap, this_val: Value, this_locked: bool, this_cell: *?*Cell) gc.Error!Value {
    if (!this_locked) {
        gc.dup(this_val);
        return this_val;
    }
    const cell = this_cell.* orelse cell: {
        const c = try new_cell(heap, Value.undef);
        this_cell.* = c;
        break :cell c;
    };
    gc.dup(Value.ref(cell));
    return Value.ref(cell);
}

/// super() bound `this_val` in a frame: the arrows that kept the frame's this cell see it now.
pub fn publish_this(heap: *gc.Heap, this_cell: ?*Cell, this_val: Value) void {
    const cell = this_cell orelse return;
    gc.dup(this_val);
    const old = cell.value;
    cell.value = this_val;
    gc.drop(heap, old);
}

/// A fresh single-slot cell (refcount 1) owning `initial` - the caller transfers one ref on
/// `initial` into the cell. The boxed-local prologue wraps a captured-and-assigned local (or
/// param) here; the declaring frame's slot then holds the cell, and every capturing closure
/// shares it, so a write through any holder is seen by all.
pub fn new_cell(heap: *gc.Heap, initial: Value) gc.Error!*Cell {
    const c = try heap.create(Cell, .cell);
    c.value = initial;
    assert(c.header.ref_count == 1);
    return c;
}

/// A fresh accessor cell (refcount 1) owning `get` and `set` - the caller transfers one ref on
/// each into the cell. Either may be a callable Value or undefined. The owning property slot
/// holds this cell (with attr_accessor set on its shape flags); the get/set dispatch reads
/// `get`/`set` out of it and invokes the callable with the receiver as `this`.
pub fn new_accessor(heap: *gc.Heap, get: Value, set: Value) gc.Error!*Accessor {
    const a = try heap.create(Accessor, .accessor);
    a.get = get;
    a.set = set;
    assert(a.header.ref_count == 1);
    return a;
}

/// The resolved prototype holder for a property miss: the object carrying the key, the slot
/// inside it, and the key's attribute flags. The shared object_proto_lookup returns this; the VM
/// warms its proto inline-cache from the holder's shape id and slot, and reads `flags` to detect
/// an inherited accessor (attr_accessor) - which it dispatches as a getter instead of caching.
pub const ProtoHit = struct { holder: *Object, slot: u32, flags: u8 };

/// SetFunctionName for a computed key (`{ [k]: function () {} }`): an anonymous closure (no
/// declared or inferred name) takes the key's string form, a Symbol key "[desc]". The name is an
/// own key of the closure, like the one closure_props records.
pub fn name_from_key(heap: *gc.Heap, arena: std.mem.Allocator, f: Value, key: Value) gc.Error!void {
    if (!f.is(.closure)) return;
    const clo = f.as(Closure);
    if (clo.proto.name.len != 0 or clo.props != null) return;
    const text: []const u8 = if (key.is(.symbol))
        try std.fmt.allocPrint(arena, "[{s}]", .{key.as(Symbol).desc orelse ""})
    else
        try to_string(arena, key);
    const props = try closure_props(heap, clo);
    const name_key = try heap.atoms.intern(heap.gpa, "name");
    const s = try new_string(heap, text);
    define(heap, props, name_key, Value.ref(s), attr_configurable) catch |e| {
        gc.drop(heap, Value.ref(s));
        return e;
    };
}

/// The closure's own-property object, created on first use and reused after. The
/// closure owns the one ref (transferred here from new_object), so the GC children-walk
/// drops it; both VMs route every function-static write/read through this one helper.
pub fn closure_props(heap: *gc.Heap, clo: *Closure) gc.Error!*Object {
    if (clo.props) |p| return p;
    const p = try new_object(heap); // ref 1, transferred to the closure
    errdefer gc.drop(heap, Value.ref(p));
    // The function's own length and name become real keys here (until props exist the VMs
    // answer them from the proto): non-writable, non-enumerable, configurable, so reflection sees them
    // and a delete removes them.
    const len_key = try heap.atoms.intern(heap.gpa, "length");
    try define(heap, p, len_key, Value.num(@floatFromInt(clo.proto.length)), attr_configurable);
    const name_key = try heap.atoms.intern(heap.gpa, "name");
    const name = try new_string(heap, clo.proto.name);
    define(heap, p, name_key, Value.ref(name), attr_configurable) catch |e| {
        gc.drop(heap, Value.ref(name));
        return e;
    };
    clo.props = p;
    return p;
}

/// The function's `prototype` object (`f.prototype`), auto-vivified on first access with
/// a `.constructor` back-link to the function. The returned object is owned by the
/// closure's props (the caller borrows it), so `f.prototype` and `x instanceof f` always
/// agree on identity. The back-link forms a clo<->prototype cycle the cycle collector
/// reclaims when both die.
pub fn closure_prototype(heap: *gc.Heap, clo: *Closure) gc.Error!*Object {
    const props = try closure_props(heap, clo);
    const proto_atom = try heap.atoms.intern(heap.gpa, "prototype");
    if (props.get(proto_atom).is(.object)) return props.get(proto_atom).as(Object);
    const p = try new_object(heap);
    errdefer gc.drop(heap, Value.ref(p)); // unwinds the constructor edge too
    const ctor_atom = try heap.atoms.intern(heap.gpa, "constructor");
    gc.dup(Value.ref(clo)); // the prototype's .constructor owns a ref on the function
    // Spec: the back-link is writable and configurable but not enumerable.
    define(heap, p, ctor_atom, Value.ref(clo), attr_writable | attr_configurable) catch |e| {
        gc.drop(heap, Value.ref(clo));
        return e;
    };
    try props.set(heap, proto_atom, Value.ref(p)); // props takes p's ref 1
    return p;
}

/// A fresh parentless shape distinguished only by its prototype link - the root every
/// constructor instance and every re-prototyped object starts at. Returns ref 1; the
/// shape owns its proto edge.
fn proto_root(heap: *gc.Heap, proto: ?*Object) gc.Error!*Shape {
    if (heap.shape_count >= limits.shape_count_max) return error.TooManyShapes;
    const shape = try heap.create(Shape, .shape);
    heap.shape_count += 1;
    assert(heap.shape_count <= limits.shape_count_max);
    shape.id = heap.next_shape_id;
    shape.parent = null; // a root-like shape, distinguished only by its proto
    shape.parent_id = 0;
    shape.key_atom = 0;
    shape.key_flags = 0;
    shape.proto = proto;
    shape.slot_index = 0;
    shape.prop_count = 0;
    shape.hashed = null;
    shape.hashed_bytes = 0;
    shape.dict = null;
    heap.next_shape_id += 1;
    if (proto) |p| gc.dup(Value.ref(p)); // the shape owns its proto edge
    assert(shape.header.ref_count == 1); // create returns a fresh, solely-owned cell
    return shape;
}

/// A fresh instance for `new f()` (ref 1, owned by the caller). Its starting shape is
/// the closure's per-instance shape - an empty shape whose `.proto` is `f.prototype` -
/// minted once and shared by every instance so they collapse onto one shape tree (the
/// "same keys -> one shape" inline-cache invariant holds with no heap-side map).
pub fn construct_object(heap: *gc.Heap, clo: *Closure) gc.Error!*Object {
    if (clo.proto_shape == null) {
        const proto = try closure_prototype(heap, clo); // f.prototype, vivified
        clo.proto_shape = try proto_root(heap, proto); // the closure owns it (ref 1)
    }
    const shape = clo.proto_shape.?;
    const obj = try heap.create(Object, .object);
    obj.shape = shape;
    gc.dup(Value.ref(shape)); // the instance owns a ref on its starting shape
    obj.slots = &.{};
    obj.extensible = true; // create() inits only the header; a fresh instance is extensible
    assert(obj.header.ref_count == 1);
    return obj;
}

/// Fill `out[0..prop_count]` with `obj`'s own property atoms in insertion (slot-index)
/// order - the add-only subset's enumeration order. Returns the count. The walk is
/// newest-first up the shape chain, placing each atom at its slot index. Single-sourced
/// so the Object reflection natives enumerate exactly like the object literal built them.
pub fn own_atoms(obj: *const Object, out: []u32) u32 {
    const n = obj.shape.prop_count;
    assert(out.len >= n);
    if (obj.shape.dict) |dk| {
        @memcpy(out[0..n], dk.keys.items);
        return n;
    }
    var cur: ?*const Shape = obj.shape;
    var depth: u32 = 0;
    while (cur) |s| : (cur = s.parent) {
        if (s.parent == null) break; // the root carries no key
        assert(depth < limits.shape_depth_max);
        depth += 1;
        assert(s.slot_index < n);
        out[s.slot_index] = s.key_atom;
    }
    return n;
}

/// Like own_atoms, but also records each key's attribute flags at its slot index. For the
/// reflection statics that report descriptors (getOwnPropertyDescriptor(s)) and the shape
/// rebuilders (delete/set_proto/freeze) that must carry every surviving key's flags forward.
pub fn own_atoms_flags(obj: *const Object, out_keys: []u32, out_flags: []u8) u32 {
    const n = obj.shape.prop_count;
    assert(out_keys.len >= n);
    assert(out_flags.len >= n);
    if (obj.shape.dict) |dk| {
        @memcpy(out_keys[0..n], dk.keys.items);
        @memcpy(out_flags[0..n], dk.flags.items);
        return n;
    }
    var cur: ?*const Shape = obj.shape;
    var depth: u32 = 0;
    while (cur) |s| : (cur = s.parent) {
        if (s.parent == null) break; // the root carries no key
        assert(depth < limits.shape_depth_max);
        depth += 1;
        assert(s.slot_index < n);
        out_keys[s.slot_index] = s.key_atom;
        out_flags[s.slot_index] = s.key_flags;
    }
    return n;
}

/// Fill `out[0..count]` with `obj`'s own enumerable property atoms in insertion (slot) order,
/// returning count (<= prop_count). The newest-first walk visits slots high-to-low; enumerable
/// atoms are laid into the tail of `out` (which lands them in ascending slot order) then shifted
/// to the front. For Object.keys/values/entries and JSON.stringify (enumerable own keys only).
pub fn own_enum_atoms(obj: *const Object, out: []u32) u32 {
    const n = obj.shape.prop_count;
    assert(out.len >= n);
    if (obj.shape.dict) |dk| {
        var c: u32 = 0;
        for (dk.keys.items, dk.flags.items) |k, f| {
            if (f & attr_enumerable == 0) continue;
            out[c] = k;
            c += 1;
        }
        return c;
    }
    var cur: ?*const Shape = obj.shape;
    var depth: u32 = 0;
    var w: u32 = n; // fill downward from the top of the used region
    while (cur) |s| : (cur = s.parent) {
        if (s.parent == null) break; // the root carries no key
        assert(depth < limits.shape_depth_max);
        depth += 1;
        if (s.key_flags & attr_enumerable != 0) {
            w -= 1;
            out[w] = s.key_atom; // larger slots written first -> out[w..n] is ascending slot order
        }
    }
    const count = n - w;
    if (w > 0 and count > 0) std.mem.copyForwards(u32, out[0..count], out[w..n]);
    return count;
}

/// Re-root `obj`'s shape chain onto `new_proto`, preserving its own keys in insertion
/// order so the existing slots stay valid, then replace `obj.shape`. Sibling objects that
/// share the old shape are untouched - a fresh chain is built rather than mutated in place.
/// Only the prototype link changes; the slot layout is identical. For Object.setPrototypeOf
/// and Object.create. On error `obj` is left exactly as it was.
pub fn set_proto(heap: *gc.Heap, obj: *Object, new_proto: ?*Object) gc.Error!void {
    if (obj.shape.dict) |dk| {
        const s = obj.shape;
        if (new_proto) |p| gc.dup(Value.ref(p));
        if (s.proto) |old| gc.drop(heap, Value.ref(old));
        s.proto = new_proto;
        dk.intrinsic_proto = false; // an explicit prototype, or explicitly none
        dict_touch(heap, s);
        return;
    }
    const n = obj.shape.prop_count;
    assert(obj.slots.len >= n);
    var tip = try proto_root(heap, new_proto); // ref 1, owns its proto edge
    errdefer gc.drop(heap, Value.ref(tip));
    if (n > 0) {
        const atoms = try heap.gpa.alloc(u32, n); // slot-order snapshot of the old chain
        defer heap.gpa.free(atoms);
        const flags = try heap.gpa.alloc(u8, n);
        defer heap.gpa.free(flags);
        _ = own_atoms_flags(obj, atoms, flags); // re-rooting preserves each key's attributes
        var i: u32 = 0;
        while (i < n) : (i += 1) {
            const child = try get_or_create_child(heap, tip, atoms[i], flags[i]);
            gc.drop(heap, Value.ref(tip)); // the child owns tip as its parent now
            tip = child;
        }
        assert(tip.prop_count == n);
    }
    gc.drop(heap, Value.ref(obj.shape)); // release the old (possibly shared) shape
    obj.shape = tip; // transfers tip's ref to the object
    assert(obj.slots.len >= obj.shape.prop_count);
}

pub fn object_prototype(heap: *const gc.Heap, obj: *const Object) ?*Object {
    if (obj.shape.proto) |p| return p;
    if (obj.shape.dict) |dk| return if (dk.intrinsic_proto) heap.kind_proto[@intFromEnum(Kind.object)] else null;
    if (heap.root_shape) |root| {
        var shape = obj.shape;
        var depth: u32 = 0;
        while (shape.parent) |parent| {
            assert(depth < limits.shape_depth_max);
            depth += 1;
            shape = parent;
        }
        if (shape != root) return null;
    }
    return heap.kind_proto[@intFromEnum(Kind.object)];
}

/// Pure: does `x`'s prototype chain reach `proto`? Walks the `x.shape.proto` links,
/// bounded by proto_chain_max. Only an object carries a shape chain, so a non-object is
/// never an instance. A VM `instanceof` op layers RHS-callability over this bounded walk.
pub fn instance_of_chain(x: Value, proto: *const Object) bool {
    if (!x.is(.object)) return false;
    var shape = x.as(Object).shape;
    var depth: u32 = 0;
    while (shape.proto) |p| {
        // A real runtime bound (not an assert: it must hold under ReleaseFast): a prototype
        // cycle terminates the walk as "not an instance" instead of looping forever.
        if (depth >= limits.proto_chain_max) return false;
        depth += 1;
        if (p == proto) return true;
        shape = p.shape;
    }
    return false;
}

/// The prototype object at which `x`'s instanceof chain starts, by kind, or null for a value that
/// is no instance of anything. Only the object-like kinds have a chain: a plain object begins at
/// its own prototype (or the intrinsic Object.prototype when it has none); an array begins at
/// Array.prototype; a function (native or closure) begins at Function.prototype. A primitive
/// (number/boolean/string/symbol) and undefined/null are never an instanceof anything (the spec's
/// OrdinaryHasInstance returns false for a non-object left side - a primitive is not boxed here),
/// so null. Lets the VMs' instanceof walk every object-like receiver kind, not just plain objects.
fn instance_start_proto(heap: *gc.Heap, x: Value) ?*Object {
    return switch (x.kind()) {
        .object => x.as(Object).shape.proto orelse heap.kind_proto[@intFromEnum(Kind.object)],
        .array => heap.kind_proto[@intFromEnum(Kind.array)],
        .native, .closure => heap.kind_proto[@intFromEnum(Kind.closure)],
        // A promise begins its instanceof walk at Promise.prototype (kind_proto[.promise]), so
        // `p instanceof Promise` resolves; null when the Promise built-in was not registered.
        .promise => heap.kind_proto[@intFromEnum(Kind.promise)],
        else => null,
    };
}

/// Does `x`'s prototype chain reach `target` - the `instanceof` relation, kind-aware? Walks from
/// x's starting prototype up the `.shape.proto` links, then falls through to the intrinsic
/// Object.prototype once at the end of the user chain (the intrinsic protos reach it only via
/// this fall-through, not a stored link), bounded by proto_chain_max. Both VMs route every
/// instanceof through this so the answer is identical across backends. Pure + allocator-free.
pub fn instance_of(heap: *gc.Heap, x: Value, target: *const Object) bool {
    const intrinsic = heap.kind_proto[@intFromEnum(Kind.object)];
    var holder = instance_start_proto(heap, x) orelse return false;
    var depth: u32 = 0;
    while (true) {
        // A real runtime bound (holds under ReleaseFast): a prototype cycle ends the walk as
        // "not an instance" instead of hanging.
        if (depth >= limits.proto_chain_max) return false;
        depth += 1;
        if (holder == target) return true;
        if (holder.shape.proto) |next| {
            holder = next;
        } else if (intrinsic) |i| {
            if (holder == i) return false; // already at Object.prototype: the chain ends
            holder = i; // end of the user chain -> consult Object.prototype once
        } else return false;
    }
}

/// Does object `o` have property `atom`, own or inherited through its prototype chain (the
/// `in` operator's HasProperty)? Single-sourced so both VMs answer identically. Pure +
/// allocator-free: own membership is a shape walk, inheritance the shared proto lookup.
pub fn has_property(heap: *gc.Heap, o: *const Object, key: u32) bool {
    if (o.shape.find_slot(key) != null) return true;
    return object_proto_lookup(heap, o, key) != null;
}

/// Remove own property `atom` from `obj`, returning whether it is now absent. An already-absent
/// key is a no-op success (true); a non-configurable key cannot be removed and reports false (it
/// stays). A real removal: the object transitions to a freshly built shape carrying every
/// other key in insertion order (shared via the shape-hash when an equal layout already
/// exists), and the removed slot's value ref is dropped exactly once. Leak-safe: on error
/// `obj` is left exactly as it was (the new slot buffer holds only copied bit-patterns, whose
/// real refs still live in obj.slots, so discarding it drops nothing); on success the old
/// (possibly shared) shape is released, the compacted slot buffer replaces the old one, and
/// the heap byte total is adjusted for the shrink.
pub fn delete_key(heap: *gc.Heap, obj: *Object, key: u32) gc.Error!bool {
    const sf = obj.shape.find_slot_flags(key) orelse return true; // absent: nothing to remove
    if (sf.flags & attr_configurable == 0) return false; // non-configurable: the key stays
    if (obj.shape.dict != null) {
        dict_remove(heap, obj, sf.slot);
        return true;
    }
    const old_slot = sf.slot;
    const n = obj.shape.prop_count;
    assert(n > 0);
    assert(old_slot < n);
    // Snapshot the current key layout (atoms + flags) in slot order before the shape is rebuilt.
    const keys = try heap.gpa.alloc(u32, n);
    defer heap.gpa.free(keys);
    const flags = try heap.gpa.alloc(u8, n);
    defer heap.gpa.free(flags);
    _ = own_atoms_flags(obj, keys, flags);
    // The compacted slot buffer: one fewer entry, the surviving values re-laid in key order.
    const new_slots: []Value = if (n > 1) try heap.gpa.alloc(Value, n - 1) else &.{};
    errdefer if (n > 1) heap.gpa.free(new_slots);
    // Build the new shape chain from a fresh proto-root, preserving every key but `key` with its
    // attribute flags intact (a deleted key must not silently reset its siblings' attributes).
    var tip = try proto_root(heap, obj.shape.proto); // ref 1, owns its proto edge
    errdefer gc.drop(heap, Value.ref(tip));
    var dst: u32 = 0;
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        if (keys[i] == key) continue;
        const child = try get_or_create_child(heap, tip, keys[i], flags[i]);
        gc.drop(heap, Value.ref(tip)); // the child owns tip as its parent now
        tip = child;
        assert(dst < n - 1);
        new_slots[dst] = obj.slots[i]; // copy the surviving value; the ref transfers on commit
        dst += 1;
    }
    assert(dst == n - 1);
    assert(tip.prop_count == n - 1);
    // Commit (no further failure point): drop the removed value once, release the old shape +
    // slot buffer, and install the rebuilt shape and compacted slots.
    const removed = obj.slots[old_slot];
    const old_len = obj.slots.len;
    gc.drop(heap, removed);
    gc.drop(heap, Value.ref(obj.shape)); // release the old (possibly shared) shape
    heap.gpa.free(obj.slots); // a plain free moves the surviving refs to new_slots, not a drop
    obj.shape = tip; // transfers tip's ref to the object
    obj.slots = new_slots;
    // Adjust the GC-heap byte total for the slot-buffer shrink (old freed, new charged).
    const freed = old_len * @sizeOf(Value);
    assert(heap.bytes_allocated >= freed);
    heap.bytes_allocated -= freed;
    heap.account_alloc((n - 1) * @sizeOf(Value));
    assert(obj.slots.len >= obj.shape.prop_count);
    return true;
}

/// Rebuild `obj`'s shape chain so `target_key` carries `target_flags`, every other key keeping
/// its own flags. The slot layout (order and indices) is unchanged, so `obj.slots` stays valid;
/// only the shape's attribute bits move. The single failure point is the chain rebuild, which
/// leaves `obj` untouched on error. The caller guarantees `target_key` is an own key.
fn reshape_one(heap: *gc.Heap, obj: *Object, target_key: u32, target_flags: u8) gc.Error!void {
    if (obj.shape.dict != null) return dict_reflag(heap, obj, target_key, target_flags);
    const n = obj.shape.prop_count;
    assert(n > 0);
    const keys = try heap.gpa.alloc(u32, n);
    defer heap.gpa.free(keys);
    const flags = try heap.gpa.alloc(u8, n);
    defer heap.gpa.free(flags);
    _ = own_atoms_flags(obj, keys, flags);
    var tip = try proto_root(heap, obj.shape.proto); // ref 1, owns its proto edge
    errdefer gc.drop(heap, Value.ref(tip));
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const f = if (keys[i] == target_key) target_flags else flags[i];
        const child = try get_or_create_child(heap, tip, keys[i], f);
        gc.drop(heap, Value.ref(tip)); // the child owns tip as its parent now
        tip = child;
    }
    assert(tip.prop_count == n);
    gc.drop(heap, Value.ref(obj.shape)); // release the old (possibly shared) shape
    obj.shape = tip; // transfers tip's ref to the object; slots unchanged
    assert(obj.slots.len >= obj.shape.prop_count);
}

/// Define `key` on `obj` with explicit attribute `flags` and value `v` (the Object.defineProperty
/// data-descriptor primitive, distinct from plain assignment). An existing key with the same flags
/// overwrites its value in place; an existing key with different flags rebuilds the shape (slots
/// preserved) before the value swap; a new key transitions the shape carrying `flags`. The caller
/// still owns `v` on the error path (the shape rebuild and slot grow fail before `v` is moved in).
pub fn define(heap: *gc.Heap, obj: *Object, key: u32, v: Value, flags: u8) gc.Error!void {
    assert(obj.slots.len >= obj.shape.prop_count);
    if (obj.shape.find_slot_flags(key)) |sf| {
        if (sf.flags != flags) try reshape_one(heap, obj, key, flags); // fails before v moves
        const slot = obj.shape.find_slot(key).?; // the slot index is unchanged by a reshape
        assert(slot < obj.slots.len);
        const old = obj.slots[slot];
        obj.slots[slot] = v;
        gc.drop(heap, old);
        return;
    }
    const n = obj.shape.prop_count;
    if (obj.shape.dict != null or n >= limits.shape_props_max) return dict_add(heap, obj, key, v, flags);
    const child = try get_or_create_child(heap, obj.shape, key, flags);
    if (obj.slots.len <= n) {
        heap.admit(@sizeOf(Value)) catch |e| {
            gc.drop(heap, Value.ref(child));
            return e;
        };
        const new_slots = heap.gpa.realloc(obj.slots, n + 1) catch |e| {
            gc.drop(heap, Value.ref(child));
            return e;
        };
        obj.slots = new_slots;
        heap.account_alloc(@sizeOf(Value));
    }
    assert(n < obj.slots.len);
    obj.slots[n] = v;
    gc.drop(heap, Value.ref(obj.shape)); // release the old shape (child holds it as parent)
    obj.shape = child;
    assert(obj.slots.len >= obj.shape.prop_count);
    if (child.prop_count >= limits.shape_hashed_threshold and child.hashed == null) {
        build_hashed(heap, child); // best-effort: on OOM or the budget find_slot still walks
    }
}

/// Clear the `mask` attribute bits from every own key of `obj` (the SetIntegrityLevel primitive:
/// Object.seal clears configurable, Object.freeze clears writable + configurable). One shape
/// rebuild for all keys; the slot layout is unchanged. A no-op (no rebuild) when no key carries
/// any masked bit, so a re-freeze of an already-frozen object allocates nothing. On error `obj`
/// is left exactly as it was.
pub fn clear_attrs(heap: *gc.Heap, obj: *Object, mask: u8) gc.Error!void {
    const n = obj.shape.prop_count;
    if (n == 0) return;
    if (obj.shape.dict) |dk| {
        for (dk.keys.items, 0..) |k, i| {
            const f = dk.flags.items[i] & ~mask;
            dk.flags.items[i] = f;
            obj.shape.hashed.?.getPtr(k).?.* = pack_slot(@intCast(i), f);
        }
        dict_touch(heap, obj.shape);
        return;
    }
    const keys = try heap.gpa.alloc(u32, n);
    defer heap.gpa.free(keys);
    const flags = try heap.gpa.alloc(u8, n);
    defer heap.gpa.free(flags);
    _ = own_atoms_flags(obj, keys, flags);
    var any = false;
    for (flags) |f| {
        if (f & mask != 0) {
            any = true;
            break;
        }
    }
    if (!any) return; // already at or below the target integrity level
    var tip = try proto_root(heap, obj.shape.proto); // ref 1, owns its proto edge
    errdefer gc.drop(heap, Value.ref(tip));
    var i: u32 = 0;
    while (i < n) : (i += 1) {
        const child = try get_or_create_child(heap, tip, keys[i], flags[i] & ~mask);
        gc.drop(heap, Value.ref(tip));
        tip = child;
    }
    assert(tip.prop_count == n);
    gc.drop(heap, Value.ref(obj.shape));
    obj.shape = tip;
    assert(obj.slots.len >= obj.shape.prop_count);
}

/// Resolve `atom` along an object receiver's prototype chain: start at the receiver's
/// own prototype (`o.shape.proto`), walk the `.shape.proto` links, then fall through to
/// the intrinsic Object.prototype once. Bounded by proto_chain_max. Returns the holder
/// and slot, or null if no prototype carries the key. Single-sourced so both VMs walk
/// identically.
pub fn object_proto_lookup(heap: *gc.Heap, o: *const Object, key: u32) ?ProtoHit {
    const intrinsic = heap.kind_proto[@intFromEnum(Kind.object)];
    var holder = o.shape.proto orelse intrinsic orelse return null;
    var depth: u32 = 0;
    while (true) {
        // A real runtime bound (holds under ReleaseFast): a prototype cycle ends the lookup as
        // "not found" instead of hanging.
        if (depth >= limits.proto_chain_max) return null;
        depth += 1;
        if (holder.shape.find_slot_flags(key)) |sf|
            return .{ .holder = holder, .slot = sf.slot, .flags = sf.flags };
        if (holder.shape.proto) |next| {
            holder = next;
        } else if (intrinsic) |i| {
            if (holder == i) return null; // already at Object.prototype: the chain ends
            holder = i; // end of the user chain -> consult Object.prototype once
        } else return null;
    }
}

// A canonical array index spelled as a string: all digits, no leading zero, value < 2^32-1.
// Lets a computed read map a numeric string key ("1", as from a for-in) to an element.
fn array_index_of(s: []const u8) ?usize {
    if (s.len == 0 or s.len > 10) return null;
    if (s.len > 1 and s[0] == '0') return null;
    var idx: u64 = 0;
    for (s) |c| {
        if (c < '0' or c > '9') return null;
        idx = idx * 10 + (c - '0');
    }
    if (idx >= 0xffffffff) return null;
    return @intCast(idx);
}

/// The integer array index a computed key denotes, or null when the key names a non-index
/// property: a non-negative integral number below 2^32-1, or a canonical numeric string.
pub fn to_array_index(key: Value) ?usize {
    if (key.is(.number)) {
        const n = key.as_number();
        if (n >= 0 and @floor(n) == n and n < 4294967295.0) return @intFromFloat(n);
        return null;
    }
    if (key.is(.string)) return array_index_of(key.as(String).bytes);
    return null;
}

/// Does the prototype chain starting at `start` pass through `target`? The OrdinarySetPrototypeOf
/// cycle check: re-rooting an object onto a prototype whose chain already contains it would form a
/// loop. Walks the same intrinsic Object.prototype fall-through as a lookup, with a real runtime
/// bound (holds under ReleaseFast).
pub fn proto_chain_contains(heap: *gc.Heap, start: *Object, target: *const Object) bool {
    const intrinsic = heap.kind_proto[@intFromEnum(Kind.object)];
    var holder: *Object = start;
    var depth: u32 = 0;
    while (true) {
        if (holder == target) return true;
        depth += 1;
        if (depth >= limits.proto_chain_max) return false;
        if (holder.shape.proto) |next| {
            holder = next;
        } else if (intrinsic) |i| {
            if (holder == i) return false; // reached Object.prototype: the chain ends
            holder = i;
        } else return false;
    }
}

pub fn new_weak_ref(heap: *gc.Heap, target: Value) gc.Error!*WeakRef {
    assert(target.is_gc());
    const wr = try heap.create(WeakRef, .weak_ref);
    wr.target = target.header();
    heap.register_weak(wr);
    assert(wr.header.ref_count == 1);
    return wr;
}

pub fn new_promise(heap: *gc.Heap) gc.Error!*Promise {
    const p = try heap.create(Promise, .promise);
    p.state = .pending;
    p.result = Value.undef;
    p.reactions = .empty;
    p.handled = false;
    p.props = null;
    assert(p.header.ref_count == 1);
    return p;
}

/// A fresh coroutine that owns `closure` and `saved_locals` (the param window).
/// It enters suspended at the start; the first resume runs the body from ip 0.
pub fn new_coroutine(heap: *gc.Heap, closure: *Closure, saved_locals: []Value) gc.Error!*Coroutine {
    const coro = try heap.create(Coroutine, .coroutine);
    coro.closure = closure;
    coro.status = .suspended_start;
    coro.ip = 0;
    coro.saved_locals = saved_locals;
    coro.saved_stack = &.{};
    coro.saved_handlers = &.{};
    coro.result_promise = null;
    coro.return_requested = false; // heap.create leaves the cell's memory undefined
    coro.props = null;
    assert(coro.header.ref_count == 1);
    return coro;
}

/// A fresh combinator state owning `result` and the `slots` buffer (sized to the
/// input count). remaining starts at the slot count; the caller registers a
/// reaction per input.
pub fn new_combinator(
    heap: *gc.Heap,
    kind: CombinatorKind,
    result: *Promise,
    slots: []Value,
) gc.Error!*CombinatorState {
    const c = try heap.create(CombinatorState, .combinator);
    c.kind = kind;
    c.result = result;
    c.slots = slots;
    c.remaining = @intCast(slots.len);
    c.settled = false;
    assert(c.header.ref_count == 1);
    return c;
}

/// A fresh FinalizationRegistry owning `cleanup` (the callback). It enters the
/// heap's fin_list so a freed target can find and fire its cells.
pub fn new_finalization_registry(heap: *gc.Heap, cleanup: Value) gc.Error!*FinalizationRegistry {
    const reg = try heap.create(FinalizationRegistry, .finalization_registry);
    reg.cleanup = cleanup;
    reg.cells = .empty;
    reg.next_fin = null;
    reg.prev_fin = null;
    heap.register_fin(reg);
    assert(reg.header.ref_count == 1);
    return reg;
}

/// Renders an uncaught thrown value for diagnostics: an Error-shaped object
/// (a string `name`, own or inherited) reads "Name: message" instead of
/// to_string's "[object Object]". Data slots only - a getter must not run
/// on the error path.
pub fn render_thrown(
    arena: std.mem.Allocator,
    heap: *gc.Heap,
    v: Value,
) std.mem.Allocator.Error![]const u8 {
    if (v.is(.object)) blk: {
        const o = v.as(Object);
        const name = thrown_data_prop(heap, o, "name") orelse break :blk;
        if (!name.is(.string)) break :blk;
        const n = name.as(String).bytes;
        if (thrown_data_prop(heap, o, "message")) |msg| {
            if (msg.is(.string) and msg.as(String).bytes.len != 0) {
                return std.fmt.allocPrint(arena, "{s}: {s}", .{ n, msg.as(String).bytes });
            }
        }
        return n;
    }
    return to_string(arena, v);
}

// An own-then-inherited data slot read for the thrown-value renderer;
// accessors read as absent (a getter must not run on the error path).
fn thrown_data_prop(heap: *gc.Heap, o: *const Object, name: []const u8) ?Value {
    const key = heap.atoms.lookup(name) orelse return null;
    if (o.shape.find_slot_flags(key)) |sf| {
        if (sf.flags & attr_accessor != 0) return null;
        assert(sf.slot < o.slots.len);
        return o.slots[sf.slot];
    }
    const hit = object_proto_lookup(heap, o, key) orelse return null;
    if (hit.flags & attr_accessor != 0) return null;
    assert(hit.slot < hit.holder.slots.len);
    return hit.holder.slots[hit.slot];
}

/// Coerce to a string with JS-ish rules. Allocates in `arena` only for numbers
/// and arrays; the other cases return borrowed or static text.
pub fn to_string(arena: std.mem.Allocator, v: Value) std.mem.Allocator.Error![]const u8 {
    return switch (v.kind()) {
        .string => v.as(String).bytes,
        // String(sym) yields "Symbol(desc)" so the explicit coercion works. The spec makes
        // implicit string coercion (`"" + sym`) a TypeError, but a Value-returning coercion
        // cannot throw in this subset, so implicit coercion also yields this text (a divergence).
        .symbol => try symbol_to_string(arena, v.as(Symbol)),
        .array => try array_to_string(arena, v.as(Array).items),
        .number => try number_to_string(arena, v.as_number()),
        .boolean => if (v.as_bool()) "true" else "false",
        .nul => "null",
        .undef => "undefined",
        .object, .weak_ref => "[object Object]",
        .promise => "[object Promise]",
        .coroutine => "[object Generator]",
        .combinator => "[object Object]",
        .finalization_registry => "[object FinalizationRegistry]",
        .native, .closure => "function",
        .byte_buffer => "undefined", // internal hidden slot payload
        .cell => unreachable, // a cell is never a user-facing Value
        .accessor => "undefined", // a leaked accessor cell degrades to undefined, never panics
        .shape => unreachable, // a shape is never a user-facing Value
    };
}

// "Symbol(desc)" - the toString form. A null (undefined) description renders as "Symbol()",
// as does an empty-string description.
fn symbol_to_string(
    arena: std.mem.Allocator,
    sym: *const Symbol,
) std.mem.Allocator.Error![]const u8 {
    const desc = sym.desc orelse "";
    return std.fmt.allocPrint(arena, "Symbol({s})", .{desc});
}

fn array_to_string(
    arena: std.mem.Allocator,
    items: []const Value,
) std.mem.Allocator.Error![]const u8 {
    var buf: std.ArrayList(u8) = .empty;
    for (items, 0..) |elem, i| {
        if (i > 0) try buf.append(arena, ',');
        try buf.appendSlice(arena, try to_string(arena, elem));
    }
    assert(buf.items.len + 1 >= items.len);
    return buf.items;
}

// JS prints integral, in-range floats without a trailing ".0".
// JS Number::toString exponential form ("1e-7", "1.5e+21") for a magnitude below 1e-6 or at/above
// 1e21, reformatted from Zig's shortest scientific output ("1.5e21") to the spec's notation: the
// leading digit, an optional fraction, then "e", an explicit exponent sign, and the unpadded
// exponent.
fn js_exponential(arena: std.mem.Allocator, n: f64) std.mem.Allocator.Error![]const u8 {
    const neg = n < 0;
    const sci = try std.fmt.allocPrint(arena, "{e}", .{@abs(n)});
    const e_pos = std.mem.indexOfScalar(u8, sci, 'e') orelse return sci;
    const sci_exp = std.fmt.parseInt(i32, sci[e_pos + 1 ..], 10) catch return sci;
    // The significant digits with the decimal point removed and any trailing zeros stripped.
    var digits: [32]u8 = undefined;
    var k: usize = 0;
    for (sci[0..e_pos]) |c| {
        if (c == '.') continue;
        if (k < digits.len) {
            digits[k] = c;
            k += 1;
        }
    }
    while (k > 1 and digits[k - 1] == '0') k -= 1;
    const s = digits[0..k];
    const sign: u8 = if (sci_exp >= 0) '+' else '-';
    const abs_exp: u32 = @intCast(if (sci_exp < 0) -sci_exp else sci_exp);
    const prefix: []const u8 = if (neg) "-" else "";
    if (k == 1) return std.fmt.allocPrint(arena, "{s}{s}e{c}{d}", .{ prefix, s, sign, abs_exp });
    return std.fmt.allocPrint(arena, "{s}{c}.{s}e{c}{d}", .{ prefix, s[0], s[1..], sign, abs_exp });
}

pub fn number_to_string(arena: std.mem.Allocator, n: f64) std.mem.Allocator.Error![]const u8 {
    // JS spells the non-finite values Infinity / -Infinity / NaN, not Zig's
    // inf / nan; match it so arithmetic results (x/0, 0/0) print as a script expects.
    if (std.math.isNan(n)) return "NaN";
    if (std.math.isInf(n)) return if (n < 0) "-Infinity" else "Infinity";
    const integral = std.math.isFinite(n) and @floor(n) == n and @abs(n) < 1e15;
    if (integral) return std.fmt.allocPrint(arena, "{d}", .{@as(i64, @intFromFloat(n))});
    // JS uses exponential notation outside [1e-6, 1e21); Zig's {d} prints fixed across that edge.
    const mag = @abs(n);
    if (mag < 1e-6 or mag >= 1e21) return js_exponential(arena, n);
    return std.fmt.allocPrint(arena, "{d}", .{n});
}

/// JS `===`: same tag, value-equal for primitives, reference-equal for objects.
pub fn strict_equal(a: Value, b: Value) bool {
    if (a.kind() != b.kind()) return false;
    return switch (a.kind()) {
        .undef, .nul => true,
        .boolean => a.as_bool() == b.as_bool(),
        .number => a.as_number() == b.as_number(),
        .string => std.mem.eql(u8, a.as(String).bytes, b.as(String).bytes),
        .native => a.as_native() == b.as_native(),
        // Two symbols are === iff the same cell (unique identity); a symbol !== everything
        // else (the kind check above already separated them).
        .symbol => a.header() == b.header(),
        // The GC kinds compare by reference identity: the same header pointer.
        .array, .object, .closure, .weak_ref => a.header() == b.header(),
        .promise, .coroutine, .combinator, .finalization_registry => a.header() == b.header(),
        .byte_buffer => a.header() == b.header(), // internal hidden slot payload
        .cell => unreachable, // a cell is never a user-facing Value
        .accessor => a.header() == b.header(), // a leaked accessor cell compares by identity
        .shape => unreachable, // a shape is never a user-facing Value
    };
}

/// JS `==` / `!=` (Abstract Equality), the single source both VMs call so the result
/// is byte-identical. Same-type pairs defer to strict_equal; null and undefined are
/// loosely equal to each other and to nothing else; a number/string pair compares as
/// numbers (ToNumber the string); a boolean operand is ToNumber'd then re-compared; a
/// symbol equals only the same symbol (via the same-type strict path); an object vs a
/// primitive compares ToPrimitive(object) against the primitive, and object vs object
/// stays reference identity. ToPrimitive is best-effort: it uses to_string without
/// invoking a user valueOf/toString (out of subset), so a plain object yields
/// "[object Object]" and an array its joined elements. The scratch string lives in
/// `arena` (reset per run), so this allocates only on the object-vs-primitive path.
pub fn abstract_equal(arena: std.mem.Allocator, a: Value, b: Value) std.mem.Allocator.Error!bool {
    const ka = a.kind();
    const kb = b.kind();
    if (ka == kb) return strict_equal(a, b);

    const a_nullish = ka == .undef or ka == .nul;
    const b_nullish = kb == .undef or kb == .nul;
    // null/undefined are loosely equal to each other; a nullish operand equals nothing else.
    if (a_nullish or b_nullish) return a_nullish and b_nullish;

    // A number/string pair compares numerically: ToNumber the string operand.
    if (ka == .number and kb == .string) return a.as_number() == to_number(b);
    if (ka == .string and kb == .number) return to_number(a) == b.as_number();

    // A boolean operand becomes its ToNumber (1/0), then the comparison re-runs.
    if (ka == .boolean) return abstract_equal(arena, Value.num(to_number(a)), b);
    if (kb == .boolean) return abstract_equal(arena, a, Value.num(to_number(b)));

    // Exactly one side is object-like here (same-kind, nullish, number/string, and
    // boolean pairs are all resolved): compare its best-effort primitive string against
    // the other primitive (a number, string, or symbol).
    if (is_object_like(ka) != is_object_like(kb)) {
        const obj = if (is_object_like(ka)) a else b;
        const prim = if (is_object_like(ka)) b else a;
        const s = try to_string(arena, obj);
        return switch (prim.kind()) {
            .string => std.mem.eql(u8, s, prim.as(String).bytes),
            .number => string_to_number(s) == prim.as_number(),
            // A symbol never equals an object's string primitive.
            .symbol => false,
            else => unreachable, // boolean/nullish were resolved above
        };
    }

    // Two distinct object kinds (or a symbol vs a number/string) are never loosely equal.
    return false;
}

/// Whether `k` is an object-like (ToPrimitive-able) kind: every reference kind plus a
/// native function. The primitives (undefined/null/boolean/number/string/symbol) are not.
pub fn is_object_like(k: Kind) bool {
    return switch (k) {
        .undef, .nul, .boolean, .number, .string, .symbol => false,
        .native, .object, .array, .closure => true,
        .weak_ref, .promise, .coroutine, .combinator, .finalization_registry => true,
        .byte_buffer => false, // internal hidden slot payload
        .cell => unreachable, // a cell is never a user-facing Value
        .accessor => false, // a leaked accessor cell degrades to a primitive, never panics
        .shape => unreachable, // a shape is never a user-facing Value
    };
}

/// Whether `v` is a primitive - a value ToPrimitive returns unchanged and a coercion accepts as
/// its result. The complement of is_object_like.
pub fn is_primitive(v: Value) bool {
    return !is_object_like(v.kind());
}

/// A primitive that makes abstract equality coerce the other operand when it is an object: a
/// number, string, boolean, or symbol. null and undefined are excluded - Object vs null/undefined
/// is false with no coercion (the user's valueOf/toString must not even be invoked).
pub fn is_coercible_primitive(v: Value) bool {
    return is_primitive(v) and !v.is(.nul) and !v.is(.undef);
}

/// The probe order for ECMAScript OrdinaryToPrimitive: which of valueOf/toString a coercion tries
/// first. `number` (the default for `+`, `==`, the relational and arithmetic operators) tries
/// valueOf then toString; `string` tries toString then valueOf. Symbol.toPrimitive is not routed
/// into this probe yet, so there is no exotic branch.
/// `default` is what `+` and `==` pass: an object's @@toPrimitive sees "default", and
/// OrdinaryToPrimitive then treats it as number.
pub const ToPrimitiveHint = enum {
    number,
    string,
    default,

    /// The hint string an @@toPrimitive method receives.
    pub fn name(hint: ToPrimitiveHint) []const u8 {
        return @tagName(hint);
    }
};

/// The two method names a ToPrimitive probe tries, in order, for `hint`.
pub fn to_primitive_methods(hint: ToPrimitiveHint) [2][]const u8 {
    return switch (hint) {
        .number, .default => .{ "valueOf", "toString" },
        .string => .{ "toString", "valueOf" },
    };
}

/// Resolve `key` on object `o`: its own slot, else along the prototype chain, else undefined.
/// The method probe ToPrimitive uses to find an own or inherited valueOf/toString.
pub fn get_method(heap: *gc.Heap, o: *const Object, key: u32) Value {
    if (o.shape.find_slot(key)) |slot| return o.slots[slot];
    if (object_proto_lookup(heap, o, key)) |hit| return hit.holder.slots[hit.slot];
    return Value.undef;
}

/// Whether `v` can be invoked in a call position: a native, a closure, or a callable host object
/// (one carrying a reserved native call handler). The ToPrimitive probe skips a non-callable
/// valueOf/toString (e.g. a data property) and tries the next name.
pub fn is_callable(v: Value, atoms: *const atom.AtomTable) bool {
    return switch (v.kind()) {
        .native, .closure => true,
        .object => object_call_handler(v.as(Object), atoms) != null,
        else => false,
    };
}

/// Ordering for `<` `>` `<=` `>=` (Abstract Relational Comparison). If both operands are
/// strings they compare lexicographically by code unit; otherwise both are ToNumber'd and
/// compared numerically. A NaN operand makes every comparison undefined, returned as null
/// (callers read null as false), so `<= / >=` derive from the single three-way order with
/// the same NaN rule rather than negating `>` / `<`.
pub fn compare(a: Value, b: Value) ?std.math.Order {
    if (a.is(.string) and b.is(.string)) {
        return std.mem.order(u8, a.as(String).bytes, b.as(String).bytes);
    }
    const an = to_number(a);
    const bn = to_number(b);
    if (std.math.isNan(an) or std.math.isNan(bn)) return null;
    return std.math.order(an, bn);
}

/// JS ToNumber, used by the numeric operators (`-` `*` `/` `%` and unary minus,
/// which coerce rather than concatenate like `+`). A number is itself; a boolean
/// is 1/0; null is 0; a string parses (blank is 0, non-numeric is NaN - an
/// approximation of the JS grammar, see string_to_number); undefined and every
/// reference kind are NaN (an array's exotic 0/element coercion is out of subset).
pub fn to_number(v: Value) f64 {
    return switch (v.kind()) {
        .number => v.as_number(),
        .boolean => if (v.as_bool()) 1 else 0,
        .nul => 0,
        .string => string_to_number(v.as(String).bytes),
        // ToNumber(symbol) is a TypeError in the spec; a Value-returning coercion cannot
        // throw in this subset, so it yields NaN (a divergence, like the other references).
        .symbol => std.math.nan(f64),
        .undef, .native, .array, .object, .closure => std.math.nan(f64),
        .weak_ref, .promise, .coroutine, .combinator, .finalization_registry => std.math.nan(f64),
        .byte_buffer => std.math.nan(f64), // internal hidden slot payload
        .cell => unreachable, // a cell is never a user-facing Value
        .accessor => std.math.nan(f64), // a leaked accessor cell degrades to NaN, never panics
        .shape => unreachable, // a shape is never a user-facing Value
    };
}

/// ECMAScript ToUint32 over an already ToPrimitive'd value. Non-finite, NaN, and +/-0 collapse
/// to 0; otherwise truncate toward zero then wrap modulo 2^32.
pub fn to_uint32(v: Value) u32 {
    const n = to_number(v);
    if (!std.math.isFinite(n) or n == 0) return 0;
    const two32 = 4294967296.0;
    var wrapped = @mod(@trunc(n), two32);
    if (wrapped < 0) wrapped += two32;
    return @intFromFloat(wrapped);
}

pub fn to_int32(v: Value) i32 {
    return @bitCast(to_uint32(v));
}

pub fn to_shift_count(v: Value) u5 {
    return @intCast(to_uint32(v) & 31);
}

pub fn bit_or(a: Value, b: Value) i32 {
    return to_int32(a) | to_int32(b);
}

pub fn bit_xor(a: Value, b: Value) i32 {
    return to_int32(a) ^ to_int32(b);
}

pub fn bit_and(a: Value, b: Value) i32 {
    return to_int32(a) & to_int32(b);
}

pub fn shift_left(a: Value, b: Value) i32 {
    return @bitCast(to_uint32(a) << to_shift_count(b));
}

pub fn shift_right(a: Value, b: Value) i32 {
    return to_int32(a) >> to_shift_count(b);
}

pub fn shift_right_unsigned(a: Value, b: Value) u32 {
    return to_uint32(a) >> to_shift_count(b);
}

// ToNumber on a string (StringToNumber): the text trimmed of every JS WhiteSpace and
// LineTerminator code point must be empty (0), an unsigned 0x/0o/0b integer, or a
// StrDecimalLiteral (an optional sign, then Infinity or digits with an optional fraction and
// exponent); anything else is NaN. `-0x10`, `1_000`, `1e`, `inf` and hex floats are NaN.
fn string_to_number(bytes: []const u8) f64 {
    const trimmed = js_trim(bytes, true, true);
    if (trimmed.len == 0) return 0;
    if (trimmed.len >= 2 and trimmed[0] == '0') {
        const radix: u8 = switch (trimmed[1]) {
            'x', 'X' => 16,
            'o', 'O' => 8,
            'b', 'B' => 2,
            else => 0,
        };
        if (radix != 0) return radix_integer(trimmed[2..], radix);
    }
    if (decimal_prefix_len(trimmed) != trimmed.len) return std.math.nan(f64);
    if (is_infinity_word(trimmed)) return if (trimmed[0] == '-') -std.math.inf(f64) else std.math.inf(f64);
    return std.fmt.parseFloat(f64, trimmed) catch std.math.nan(f64);
}

// The digits of a 0x/0o/0b literal (past its prefix) in `radix`: NaN when empty or when any
// character is not a digit of the radix. Accumulated in f64, exact below 2^53.
fn radix_integer(digits: []const u8, radix: u8) f64 {
    if (digits.len == 0) return std.math.nan(f64);
    var acc: f64 = 0;
    const radf: f64 = @floatFromInt(radix);
    for (digits) |c| {
        const d: u8 = switch (c) {
            '0'...'9' => c - '0',
            'a'...'z' => c - 'a' + 10,
            'A'...'Z' => c - 'A' + 10,
            else => return std.math.nan(f64),
        };
        if (d >= radix) return std.math.nan(f64);
        acc = acc * radf + @as(f64, @floatFromInt(d));
    }
    return acc;
}

/// The length of the longest leading StrDecimalLiteral prefix of `s` (a sign, then Infinity or
/// digits with an optional fraction and an exponent that counts only with digits); 0 when `s`
/// does not start with one. parseFloat takes the prefix; ToNumber needs it to be all of `s`.
pub fn decimal_prefix_len(s: []const u8) usize {
    var i: usize = 0;
    if (i < s.len and (s[i] == '+' or s[i] == '-')) i += 1;
    if (std.mem.startsWith(u8, s[i..], "Infinity")) return i + "Infinity".len;
    var saw_digit = false;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) saw_digit = true;
    if (i < s.len and s[i] == '.') {
        i += 1;
        while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) saw_digit = true;
    }
    if (!saw_digit) return 0;
    if (i < s.len and (s[i] == 'e' or s[i] == 'E')) {
        var j = i + 1;
        if (j < s.len and (s[j] == '+' or s[j] == '-')) j += 1;
        var exp_digit = false;
        while (j < s.len and s[j] >= '0' and s[j] <= '9') : (j += 1) exp_digit = true;
        if (exp_digit) i = j;
    }
    return i;
}

fn is_infinity_word(s: []const u8) bool {
    const body = if (s.len > 0 and (s[0] == '+' or s[0] == '-')) s[1..] else s;
    return std.mem.eql(u8, body, "Infinity");
}

/// Is `cp` a JS WhiteSpace or LineTerminator code point: the ASCII set (tab, LF, VT, FF, CR,
/// space), every Space_Separator (NBSP, OGHAM SPACE, U+2000-U+200A, U+202F, U+205F, U+3000),
/// the line and paragraph separators, and the BOM. Not U+0085, U+180E or U+200B.
pub fn is_js_whitespace(cp: u21) bool {
    return switch (cp) {
        0x09, 0x0A, 0x0B, 0x0C, 0x0D, 0x20 => true,
        0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000, 0xFEFF => true,
        0x2000...0x200A => true,
        else => false,
    };
}

// The byte length of the code point at bytes[i..] and whether it is JS whitespace. Invalid or
// truncated UTF-8 is one non-whitespace byte, so a trim never stalls or reads past the slice.
fn whitespace_at(bytes: []const u8, i: usize) struct { len: usize, ws: bool } {
    assert(i < bytes.len);
    const c = bytes[i];
    if (c < 0x80) return .{ .len = 1, .ws = is_js_whitespace(c) };
    const len = std.unicode.utf8ByteSequenceLength(c) catch return .{ .len = 1, .ws = false };
    if (i + len > bytes.len) return .{ .len = 1, .ws = false };
    const cp = std.unicode.utf8Decode(bytes[i..][0..len]) catch return .{ .len = 1, .ws = false };
    return .{ .len = len, .ws = is_js_whitespace(cp) };
}

/// `bytes` without its leading (when `left`) and trailing (when `right`) JS whitespace code
/// points: TrimString, shared by ToNumber, parseInt/parseFloat and String.prototype.trim*.
pub fn js_trim(bytes: []const u8, left: bool, right: bool) []const u8 {
    var start: usize = 0;
    if (left) {
        while (start < bytes.len) {
            const cp = whitespace_at(bytes, start);
            if (!cp.ws) break;
            start += cp.len;
        }
    }
    var end: usize = bytes.len;
    if (right) {
        // A forward scan (UTF-8 is not seekable backward without re-decoding): the end is just
        // past the last non-whitespace code point.
        end = start;
        var i = start;
        while (i < bytes.len) {
            const cp = whitespace_at(bytes, i);
            i += cp.len;
            if (!cp.ws) end = i;
        }
    }
    return bytes[start..end];
}

/// A valid header for a stack-allocated reference in a test: a NaN-boxed value reads
/// the header to resolve kind(), so the fixture cannot leave it undefined. Public so
/// other modules' tests can build reference fixtures without a live heap.
pub fn test_header(k: gc.ObjKind) gc.GCHeader {
    return .{ .ref_count = 1, .flags = .{ .color = .white, .kind = k } };
}

test "to_string formats integral and fractional numbers" {
    const ta = std.testing.allocator;
    const whole = try to_string(ta, Value.num(3));
    defer ta.free(whole);
    try std.testing.expectEqualStrings("3", whole);
    const frac = try to_string(ta, Value.num(3.5));
    defer ta.free(frac);
    try std.testing.expectEqualStrings("3.5", frac);
}

test "abstract_equal follows the JS == coercion rules" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var one = String{ .header = test_header(.string), .bytes = "1" };
    var empty = String{ .header = test_header(.string), .bytes = "" };
    const s1 = Value.ref(&one);
    const es = Value.ref(&empty);
    // null and undefined are loosely equal to each other and to nothing else.
    try std.testing.expect(try abstract_equal(a, Value.nul, Value.undef));
    try std.testing.expect(try abstract_equal(a, Value.undef, Value.nul));
    try std.testing.expect(!try abstract_equal(a, Value.nul, Value.num(0)));
    try std.testing.expect(!try abstract_equal(a, Value.nul, Value.from_bool(false)));
    // number vs string compares as numbers; boolean operands become 1/0.
    try std.testing.expect(try abstract_equal(a, Value.num(1), s1));
    try std.testing.expect(try abstract_equal(a, s1, Value.num(1)));
    try std.testing.expect(try abstract_equal(a, Value.from_bool(true), Value.num(1)));
    try std.testing.expect(try abstract_equal(a, Value.from_bool(false), Value.num(0)));
    try std.testing.expect(try abstract_equal(a, Value.num(0), es));
    // NaN is never equal (same-type defers to strict_equal, where NaN != NaN).
    const nan = Value.num(std.math.nan(f64));
    try std.testing.expect(!try abstract_equal(a, nan, nan));
}

test "compare coerces relational operands like JS" {
    var two = String{ .header = test_header(.string), .bytes = "2" };
    var nine = String{ .header = test_header(.string), .bytes = "9" };
    var ten = String{ .header = test_header(.string), .bytes = "10" };
    // A number/string pair is compared numerically: 1 < "2".
    try std.testing.expectEqual(std.math.Order.lt, compare(Value.num(1), Value.ref(&two)).?);
    try std.testing.expectEqual(std.math.Order.gt, compare(Value.ref(&two), Value.num(1)).?);
    // Two strings compare lexicographically by code unit: "10" < "9".
    try std.testing.expectEqual(std.math.Order.lt, compare(Value.ref(&ten), Value.ref(&nine)).?);
    try std.testing.expectEqual(std.math.Order.gt, compare(Value.num(10), Value.num(9)).?);
    // A NaN operand makes the comparison undefined (null -> the caller reads false).
    try std.testing.expect(compare(Value.num(std.math.nan(f64)), Value.num(1)) == null);
}

test "is_truthy follows JS truthiness" {
    var empty_str = String{ .header = test_header(.string), .bytes = "" };
    var text_str = String{ .header = test_header(.string), .bytes = "x" };
    try std.testing.expect(!Value.undef.is_truthy());
    try std.testing.expect(!Value.num(0).is_truthy());
    try std.testing.expect(Value.num(1).is_truthy());
    try std.testing.expect(!Value.ref(&empty_str).is_truthy());
    try std.testing.expect(Value.ref(&text_str).is_truthy());
}

test "is_gc separates heap references from immediates" {
    // shape is undefined: is_gc reads only field 0 (the header), never the shape.
    var obj = Object{ .header = test_header(.object), .shape = undefined };
    var arr = Array{ .header = test_header(.array) };
    var str = String{ .header = test_header(.string) };
    try std.testing.expect(Value.ref(&obj).is_gc());
    try std.testing.expect(Value.ref(&arr).is_gc());
    try std.testing.expect(Value.ref(&str).is_gc());
    try std.testing.expect(!Value.num(1).is_gc());
    try std.testing.expect(!Value.undef.is_gc());
}

test "array to_string joins with commas and is truthy" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    var a_str = String{ .header = test_header(.string), .bytes = "a" };
    var items = [_]Value{ Value.num(1), Value.ref(&a_str), Value.num(2) };
    var array = Array{ .header = test_header(.array), .items = &items };
    const s = try to_string(arena.allocator(), Value.ref(&array));
    try std.testing.expectEqualStrings("1,a,2", s);
    try std.testing.expect(Value.ref(&array).is_truthy());
}

// A minimal proto for a test closure that never runs: an empty chunk, no params/captures.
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

test "closure_prototype vivifies f.prototype with a constructor back-link" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const proto = test_fn_proto();
    const clo = try new_closure(&heap, &proto, &.{}, null);
    const p = try closure_prototype(&heap, clo);
    // Idempotent: a second read returns the same object, not a fresh one.
    try std.testing.expect((try closure_prototype(&heap, clo)) == p);
    // The .constructor back-link points at the function (closure_prototype and
    // closure_props share the one props object, so f.prototype is stable identity).
    const ctor_atom = heap.atoms.lookup("constructor").?;
    try std.testing.expect(p.get(ctor_atom).is(.closure));
    try std.testing.expect(p.get(ctor_atom).as(Closure) == clo);
    // The closure<->prototype constructor cycle is unreachable once the local ref drops;
    // the cycle collector reclaims it so deinit sees no leak.
    gc.drop(&heap, Value.ref(clo));
    gc.collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "construct_object instances inherit through f.prototype and answer instance_of_chain" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const proto = test_fn_proto();
    const clo = try new_closure(&heap, &proto, &.{}, null);
    const fp = try closure_prototype(&heap, clo);
    const inst = try construct_object(&heap, clo);
    // The instance's starting shape carries f.prototype as its proto, so the chain walk
    // reaches it. A second instance shares the one per-instance shape.
    const inst2 = try construct_object(&heap, clo);
    try std.testing.expect(inst.shape == inst2.shape);
    try std.testing.expect(instance_of_chain(Value.ref(inst), fp));
    try std.testing.expect(instance_of_chain(Value.ref(inst2), fp));
    // A plain object and a non-object are not instances.
    const other = try new_object(&heap);
    try std.testing.expect(!instance_of_chain(Value.ref(other), fp));
    try std.testing.expect(!instance_of_chain(Value.num(1), fp));
    gc.drop(&heap, Value.ref(other));
    gc.drop(&heap, Value.ref(inst));
    gc.drop(&heap, Value.ref(inst2));
    gc.drop(&heap, Value.ref(clo));
    gc.collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "object_proto_lookup walks a user prototype then falls through to Object.prototype" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const m_atom = try heap.atoms.intern(heap.gpa, "m");
    const k_atom = try heap.atoms.intern(heap.gpa, "k");
    // parent carries m; o's shape proto points at parent (hand-wired, no `new` here).
    const parent = try new_object(&heap);
    try parent.set(&heap, m_atom, Value.num(5));
    const o = try new_object(&heap);
    try o.set(&heap, k_atom, Value.undef); // transition o off the shared root shape
    o.shape.proto = parent;
    gc.dup(Value.ref(parent)); // the shape owns its proto edge
    // m resolves through the user prototype; a missing key returns null (no intrinsic set).
    const hit = object_proto_lookup(&heap, o, m_atom).?;
    try std.testing.expect(hit.holder == parent);
    try std.testing.expectEqual(@as(f64, 5), parent.slots[hit.slot].as_number());
    try std.testing.expect(object_proto_lookup(&heap, o, k_atom) == null);
    gc.drop(&heap, Value.ref(o));
    gc.drop(&heap, Value.ref(parent));
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "object set changes an accessor property back to data flags" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const key = try heap.atoms.intern(heap.gpa, "x");
    const o = try new_object(&heap);
    const acc = try new_accessor(&heap, Value.undef, Value.undef);
    try define(&heap, o, key, Value.ref(acc), attr_accessor | attr_enumerable | attr_configurable);

    try o.set(&heap, key, Value.num(7));
    const sf = o.shape.find_slot_flags(key).?;
    try std.testing.expectEqual(attr_default, sf.flags);
    try std.testing.expectEqual(@as(f64, 7), o.slots[sf.slot].as_number());

    gc.drop(&heap, Value.ref(o));
    gc.collect_cycles(&heap);
    try std.testing.expectEqual(@as(u32, 0), heap.user_live_count());
}

test "the heap budget refuses each charged allocation before it is made" {
    var heap = gc.Heap.init(std.testing.allocator);
    defer heap.deinit();
    const big_bytes: [100]u8 = @splat('x');
    const big: []const u8 = &big_bytes;
    heap.bytes_max = 64;
    // A string payload, a concatenation and an adopted buffer past the budget.
    try std.testing.expectError(error.OutOfMemory, new_string(&heap, big));
    try std.testing.expect(heap.take_refusal() != null);
    try std.testing.expectError(error.OutOfMemory, new_string_concat(&heap, big[0..40], big[0..40]));
    try std.testing.expect(heap.take_refusal() != null);
    const owned = try heap.gpa.dupe(u8, big);
    try std.testing.expectError(error.OutOfMemory, new_string_adopt(&heap, owned));
    try std.testing.expect(heap.take_refusal() != null);
    // A bare cell.
    heap.bytes_max = 0;
    try std.testing.expectError(error.OutOfMemory, new_object(&heap));
    try std.testing.expect(heap.take_refusal() != null);
    // Array growth, and the array's elements counted and released.
    heap.bytes_max = 1 << 20;
    const arr = try new_array(&heap, &.{});
    defer gc.drop(&heap, Value.ref(arr));
    try resize_array(&heap, arr, 4);
    try std.testing.expectEqual(@as(u32, 4), arr.charged);
    heap.bytes_max = heap.bytes_allocated;
    try std.testing.expectError(error.OutOfMemory, resize_array(&heap, arr, 8));
    try std.testing.expect(heap.take_refusal() != null);
    try resize_array(&heap, arr, 1);
    try std.testing.expectEqual(@as(u32, 1), arr.charged);
    try std.testing.expect(heap.take_refusal() == null);
}
