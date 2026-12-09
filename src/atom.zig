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
    // The total bytes of the names held (bounded by limits.atom_bytes_max).
    bytes: u64 = 0,
    // Set when a key was refused (too long, or the table full): the message of the RangeError
    // the script sees; taken by Heap.take_refusal.
    refused: ?[]const u8 = null,

    /// The atom for `key`, minting a new one (owning a copy of the key) if absent.
    /// Bounded by atom_count_max so a flood of distinct keys fails fast. On any
    /// allocation failure the half-built map entry is rolled back (no borrowed key).
    pub fn intern(self: *AtomTable, gpa: std.mem.Allocator, key: []const u8) Error!u32 {
        if (self.map.get(key)) |atom| return atom;
        // A new key: refused past its length bound or the table's count and byte bounds.
        if (key.len > limits.atom_key_bytes_max) {
            self.refused = "Property key too long";
            return Error.OutOfMemory;
        }
        if (self.names.items.len >= limits.atom_count_max) {
            self.refused = "Too many distinct property keys";
            return Error.TooManyAtoms;
        }
        if (self.bytes + key.len > limits.atom_bytes_max) {
            self.refused = "Too many distinct property keys";
            return Error.OutOfMemory;
        }
        const gop = try self.map.getOrPut(gpa, key);
        assert(!gop.found_existing);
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
        self.bytes += owned.len;
        // One name per atom and one map entry per atom: the two stay in lockstep.
        assert(self.names.items.len == self.map.count());
        return gop.value_ptr.*;
    }

    /// The atom for `key` if already interned, else null - WITHOUT minting. A
    /// computed key (`obj[expr]`) that was never seen is a property of no object, so
    /// it resolves to a miss here; an adversarial embed cannot grow the table this way.
    pub fn lookup(self: *const AtomTable, key: []const u8) ?u32 {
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
