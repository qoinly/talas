//! The engine's interned property-key table: a two-way map between property names and
//! u32 atoms, on the Globals slot pattern. Atoms own their key copy. A pinned atom (program text, the
//! engine's names) lives for the engine; a data atom (a key that came from data) is freed
//! by a sweep between runs once no live shape carries it, and its id is reused. Property
//! keys become atoms so the object model keys on a stable u32, never a borrowed byte slice.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");

pub const Error = error{ OutOfMemory, TooManyAtoms };

pub const AtomTable = struct {
    map: std.StringHashMapUnmanaged(u32) = .{},
    // atom -> its owned name; the map keys point at these same slices, so the names
    // are freed once (here) and the map only frees its index arrays. A freed atom's name
    // is empty and its id waits in `free_ids` for reuse.
    names: std.ArrayListUnmanaged([]const u8) = .empty,
    // atom -> what minted it (see Kind); parallel to `names`.
    kinds: std.ArrayListUnmanaged(Kind) = .empty,
    free_ids: std.ArrayListUnmanaged(u32) = .empty,
    // Live data atoms (Kind.data), what a sweep can reclaim.
    data_count: u32 = 0,
    // The live-atom bound (Engine.set_atom_count_max; limits.atom_count_max by default).
    count_max: u32 = limits.atom_count_max,
    // The total bytes of the names held (bounded by limits.atom_bytes_max).
    bytes: u64 = 0,
    // Set when a key was refused (too long, or the table full): the message of the RangeError
    // the script sees; taken by Heap.take_refusal.
    refused: ?[]const u8 = null,

    /// Who minted an atom. A `pinned` one (program text, the engine's own names, a native's
    /// fixed key) lives for the engine; a `data` one (a computed key, a JSON key: a name that
    /// came from data) only while a live shape carries it, so a sweep (Heap.collect_atoms)
    /// frees it and its id is reused. Pinning an existing data atom upgrades it.
    pub const Kind = enum(u8) { pinned, data, free };

    /// The atom for `key`, minting a pinned one (owning a copy of the key) if absent.
    /// Bounded by atom_count_max so a flood of distinct keys fails fast. On any
    /// allocation failure the half-built map entry is rolled back (no borrowed key).
    pub fn intern(self: *AtomTable, gpa: std.mem.Allocator, key: []const u8) Error!u32 {
        return self.intern_kind(gpa, key, .pinned);
    }

    /// The atom for a key that came from data (see Kind.data). Refused below the table's
    /// count by limits.atom_reserve, so the engine's own late names (an Error's `stack`, a
    /// native's result keys) still intern once data has filled the table: the refusal is
    /// then a RangeError the script can catch, never an engine that cannot make one.
    pub fn intern_data(self: *AtomTable, gpa: std.mem.Allocator, key: []const u8) Error!u32 {
        return self.intern_kind(gpa, key, .data);
    }

    /// Atoms in use (minted and not freed).
    pub fn count(self: *const AtomTable) u32 {
        return @intCast(self.names.items.len - self.free_ids.items.len);
    }

    fn intern_kind(self: *AtomTable, gpa: std.mem.Allocator, key: []const u8, kind: Kind) Error!u32 {
        assert(kind != .free);
        if (self.map.get(key)) |atom| {
            if (kind == .pinned and self.kinds.items[atom] == .data) {
                self.kinds.items[atom] = .pinned;
                self.data_count -= 1;
            }
            return atom;
        }
        // A new key: refused past its length bound or the table's count and byte bounds.
        if (key.len > limits.atom_key_bytes_max) {
            self.refused = "Property key too long";
            return Error.OutOfMemory;
        }
        const reserve = @min(limits.atom_reserve, self.count_max / 2);
        const cap = if (kind == .data) self.count_max - reserve else self.count_max;
        if (self.count() >= cap) {
            self.refused = "Too many distinct property keys";
            return Error.TooManyAtoms;
        }
        if (self.bytes + key.len > limits.atom_bytes_max) {
            self.refused = "Too many distinct property keys";
            return Error.OutOfMemory;
        }
        // Room for a fresh id first, so nothing past the map insert can fail but the dupe.
        if (self.free_ids.items.len == 0) {
            try self.names.ensureUnusedCapacity(gpa, 1);
            try self.kinds.ensureUnusedCapacity(gpa, 1);
        }
        const gop = try self.map.getOrPut(gpa, key);
        assert(!gop.found_existing);
        const owned = gpa.dupe(u8, key) catch |err| {
            _ = self.map.remove(key);
            return err;
        };
        const id: u32 = if (self.free_ids.pop()) |reused| blk: {
            assert(self.kinds.items[reused] == .free);
            self.names.items[reused] = owned;
            self.kinds.items[reused] = kind;
            break :blk reused;
        } else blk: {
            self.names.appendAssumeCapacity(owned);
            self.kinds.appendAssumeCapacity(kind);
            break :blk @intCast(self.names.items.len - 1);
        };
        gop.key_ptr.* = owned;
        gop.value_ptr.* = id;
        self.bytes += owned.len;
        if (kind == .data) self.data_count += 1;
        // One map entry per live atom.
        assert(self.count() == self.map.count());
        return id;
    }

    /// Free every data atom `live` does not mark (live.len >= names.len): its name, its map
    /// entry; its id goes to the free list. Only at a point where no data atom can be held
    /// anywhere but a live shape (between runs). Returns how many were freed.
    pub fn sweep(self: *AtomTable, gpa: std.mem.Allocator, live: []const bool) u32 {
        assert(live.len >= self.names.items.len);
        var freed: u32 = 0;
        for (self.kinds.items, 0..) |k, i| {
            if (k != .data or live[i]) continue;
            // The free list was sized up front (sweep_room), so this append cannot fail.
            self.free_ids.appendAssumeCapacity(@intCast(i));
            const nm = self.names.items[i];
            _ = self.map.remove(nm);
            self.bytes -= nm.len;
            gpa.free(nm);
            self.names.items[i] = "";
            self.kinds.items[i] = .free;
            self.data_count -= 1;
            freed += 1;
        }
        assert(self.count() == self.map.count());
        return freed;
    }

    /// Reserve the free list's room for a sweep of every data atom.
    pub fn sweep_room(self: *AtomTable, gpa: std.mem.Allocator) error{OutOfMemory}!void {
        try self.free_ids.ensureUnusedCapacity(gpa, self.data_count);
    }

    /// The atom for `key` if already interned, else null, without minting. A
    /// computed key (`obj[expr]`) that was never seen is a property of no object, so
    /// it resolves to a miss here; an adversarial embed cannot grow the table this way.
    pub fn lookup(self: *const AtomTable, key: []const u8) ?u32 {
        return self.map.get(key);
    }

    /// The owned name backing `atom` (for error messages and rendering).
    pub fn name(self: *const AtomTable, atom: u32) []const u8 {
        assert(atom < self.names.items.len);
        assert(self.kinds.items[atom] != .free);
        return self.names.items[atom];
    }

    pub fn deinit(self: *AtomTable, gpa: std.mem.Allocator) void {
        for (self.names.items, self.kinds.items) |n, k| if (k != .free) gpa.free(n);
        self.names.deinit(gpa);
        self.kinds.deinit(gpa);
        self.free_ids.deinit(gpa);
        self.map.deinit(gpa);
    }
};

test "atom: intern is monotonic, deduplicates, and round-trips the name" {
    const ta = std.testing.allocator;
    var atoms: AtomTable = .{};
    defer atoms.deinit(ta);
    const a = try atoms.intern(ta, "foo");
    const b = try atoms.intern(ta, "bar");
    try std.testing.expectEqual(@as(u32, 0), a);
    try std.testing.expectEqual(@as(u32, 1), b);
    // Re-interning returns the same atom (deduped, no new mint).
    try std.testing.expectEqual(a, try atoms.intern(ta, "foo"));
    try std.testing.expectEqualStrings("foo", atoms.name(a));
    try std.testing.expectEqualStrings("bar", atoms.name(b));
    // lookup finds an interned key without minting, and misses an unseen one.
    try std.testing.expectEqual(@as(?u32, a), atoms.lookup("foo"));
    try std.testing.expectEqual(@as(?u32, null), atoms.lookup("never"));
}

test "atom: a key with an owned copy survives the caller's buffer being freed" {
    const ta = std.testing.allocator;
    var atoms: AtomTable = .{};
    defer atoms.deinit(ta);
    const scratch = try ta.dupe(u8, "temp_key");
    const a = try atoms.intern(ta, scratch);
    ta.free(scratch); // the borrowed source is gone; the atom's name is its own copy
    try std.testing.expectEqualStrings("temp_key", atoms.name(a));
    try std.testing.expectEqual(@as(?u32, a), atoms.lookup("temp_key"));
}

test "atom: a key past its length bound, or past the table's byte bound, is refused with a message" {
    const ta = std.testing.allocator;
    var t: AtomTable = .{};
    defer t.deinit(ta);
    const long = try ta.alloc(u8, limits.atom_key_bytes_max + 1);
    defer ta.free(long);
    @memset(long, 'k');
    try std.testing.expectError(Error.OutOfMemory, t.intern(ta, long));
    try std.testing.expectEqualStrings("Property key too long", t.refused.?);
    t.refused = null;
    // Exactly at the bound is fine, and counts toward the table's bytes.
    _ = try t.intern(ta, long[0..limits.atom_key_bytes_max]);
    try std.testing.expectEqual(@as(u64, limits.atom_key_bytes_max), t.bytes);
    try std.testing.expect(t.refused == null);
    // Fill the byte bound with distinct max-length keys until refused.
    var n: u32 = 0;
    while (n < limits.atom_bytes_max / limits.atom_key_bytes_max + 2) : (n += 1) {
        long[0] = @intCast(n % 200);
        long[1] = @intCast(n / 200);
        _ = t.intern(ta, long[0..limits.atom_key_bytes_max]) catch break;
    }
    try std.testing.expectEqualStrings("Too many distinct property keys", t.refused.?);
    try std.testing.expect(t.bytes <= limits.atom_bytes_max);
    // An existing key is still found (the first one the loop interned).
    t.refused = null;
    long[0] = 0;
    long[1] = 0;
    _ = try t.intern(ta, long[0..limits.atom_key_bytes_max]);
    try std.testing.expect(t.refused == null);
}
