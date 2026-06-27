//! The engine's interned property-key table: a property name <-> u32 atom map, on
//! the Globals slot pattern. Atoms are monotonic and never reused, own their key
//! copy, are never individually freed (freed wholesale at heap deinit), and are NOT
//! GC-managed - they are engine-durable like global slots. Property keys become
//! atoms so the object model keys on a stable u32, never a borrowed byte slice.

const std = @import("std");
const assert = std.debug.assert;
const limits = @import("limits.zig");

pub const Error = error{ OutOfMemory, TooManyAtoms };

pub const AtomTable = struct {
    map: std.StringHashMapUnmanaged(u32) = .{},
    // atom -> its owned name; the map keys point at these same slices, so the names
    // are freed once (here) and the map only frees its index arrays.
    names: std.ArrayListUnmanaged([]const u8) = .empty,

    /// The atom for `key`, minting a new one (owning a copy of the key) if absent.
    /// Bounded by atom_count_max so a flood of distinct keys fails fast. On any
    /// allocation failure the half-built map entry is rolled back (no borrowed key).
    pub fn intern(self: *AtomTable, gpa: std.mem.Allocator, key: []const u8) Error!u32 {
        assert(key.len > 0);
        const gop = try self.map.getOrPut(gpa, key);
        if (gop.found_existing) return gop.value_ptr.*;
        if (self.names.items.len >= limits.atom_count_max) {
            _ = self.map.remove(key);
            return Error.TooManyAtoms;
        }
        const owned = gpa.dupe(u8, key) catch |err| {
            _ = self.map.remove(key);
            return err;
        };
        self.names.append(gpa, owned) catch |err| {
            _ = self.map.remove(key);
            gpa.free(owned);
            return err;
        };
        gop.key_ptr.* = owned;
        gop.value_ptr.* = @intCast(self.names.items.len - 1);
        // One name per atom and one map entry per atom: the two stay in lockstep.
        assert(self.names.items.len == self.map.count());
        return gop.value_ptr.*;
    }

    /// The atom for `key` if already interned, else null - WITHOUT minting. A
    /// computed key (`obj[expr]`) that was never seen is a property of no object, so
    /// it resolves to a miss here; an adversarial embed cannot grow the table this way.
    pub fn lookup(self: *const AtomTable, key: []const u8) ?u32 {
        assert(key.len > 0);
        return self.map.get(key);
    }

    /// The owned name backing `atom` (for error messages and rendering).
    pub fn name(self: *const AtomTable, atom: u32) []const u8 {
        assert(atom < self.names.items.len);
        return self.names.items[atom];
    }

    pub fn deinit(self: *AtomTable, gpa: std.mem.Allocator) void {
        for (self.names.items) |n| gpa.free(n);
        self.names.deinit(gpa);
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
