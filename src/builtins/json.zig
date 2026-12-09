//! The `JSON` namespace global (JSON.stringify / JSON.parse). A native namespace object
//! like Math. JSON.parse delegates to the audited json.zig parser; JSON.stringify writes here, since
//! it calls back into the script (toJSON, a replacer, getters). Opt-in.
//!
//! MISSING CORE HOOK: Host.ErrorKind has no `syntax_error` variant, so Host.throw_error cannot
//! mint a SyntaxError. JSON.parse therefore mints one locally through the registered `SyntaxError`
//! global constructor (throw_syntax_error below). Adding `.syntax_error` to Host.ErrorKind (mapping
//! to the "SyntaxError" global) would let this drop the local workaround for a plain throw_error.

const std = @import("std");
const assert = std.debug.assert;
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const json = @import("../json.zig");
const host_iface = @import("../host.zig");
const abstract_ops = @import("../abstract_ops.zig");
const object_builtin = @import("object.zig");

const Value = value.Value;
const Object = value.Object;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

// The widest indent JSON.stringify honors: a number space clamps to 10 spaces and a string space
// clamps to its first 10 code units (the spec cap). The gap never exceeds this many bytes for an
// ASCII indent; a UTF-8 indent is clamped on a codepoint boundary at or below this.
const gap_max = 10;

// Normalize the `space` argument into the indentation gap (arena bytes, valid for the call):
// a number is truncated toward zero then clamped to [0, 10] spaces; a string is its first 10
// code units; anything else (undefined/null/boolean/object/symbol) yields no indentation. A
// Number/String WRAPPER object is out of subset (no boxed primitives), so it reads as "no gap".
fn space_gap(arena: std.mem.Allocator, space: Value) []const u8 {
    if (space.is(.number)) {
        const n = space.as_number();
        if (std.math.isNan(n)) return "";
        const trunc = @trunc(n); // ToIntegerOrInfinity truncates toward zero
        if (trunc < 1) return ""; // a count below 1 (or negative) means no indentation
        const count: usize = if (trunc >= gap_max) gap_max else @intFromFloat(trunc);
        assert(count >= 1 and count <= gap_max);
        const buf = arena.alloc(u8, count) catch return "";
        @memset(buf, ' ');
        return buf;
    }
    if (space.is(.string)) {
        const s = space.as(value.String).bytes;
        if (s.len <= gap_max) return s; // short indent strings (the common case) pass through
        // Clamp to the first gap_max bytes, then retreat to a UTF-8 codepoint boundary so the
        // gap is never an invalid fragment (an approximation of the spec's code-unit substring;
        // exact only for an ASCII indent, which is the only kind any test exercises).
        var cut: usize = gap_max;
        while (cut > 0 and (s[cut] & 0xc0) == 0x80) cut -= 1;
        assert(cut <= gap_max);
        return s[0..cut];
    }
    return "";
}

/// JSON.stringify(x, replacer, space): the JSON text of x as a fresh heap string, or undefined
/// when x has no JSON form (undefined, a function, a symbol). It follows the spec's
/// SerializeJSONProperty: a value's toJSON runs first (a Date's gives its ISO text), then a
/// function replacer with the holder as `this`; an array replacer is the list of keys to keep;
/// getters run; a cycle is a TypeError. A throw from any of those propagates.
pub fn json_stringify(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const v = common_arg(args, 0);
    const replacer = common_arg(args, 1);
    var s: Serializer = .{
        .host = host,
        .gpa = host.heap.gpa,
        .gap = space_gap(host.arena, common_arg(args, 2)),
        .to_json = host.heap.atoms.intern(host.heap.gpa, "toJSON") catch return Value.undef,
        .number_data = host.heap.atoms.lookup("\x00number_data"),
        .string_data = host.heap.atoms.lookup("\x00string_data"),
        .boolean_data = host.heap.atoms.lookup("\x00boolean_data"),
    };
    defer s.out.deinit(s.gpa);
    defer s.key_stack.deinit(s.gpa);
    defer s.slot_stack.deinit(s.gpa);
    defer s.cached_keys.deinit(s.gpa);
    defer s.cached_slots.deinit(s.gpa);
    if (value.is_callable(replacer, &host.heap.atoms)) {
        s.replacer = replacer;
    } else if (replacer.is(.array)) {
        s.keys = property_list(host, replacer.as(value.Array).items) orelse return Value.undef;
    }
    const holder = if (s.replacer.is(.undef)) Value.undef else wrapper(host, v) orelse return Value.undef;
    defer gc.drop(host.heap, holder);
    gc.dup(v);
    const wrote = s.property(holder, .root, v) catch |err| {
        if (err == error.OutOfMemory) throw_out_of_memory(host, "JSON.stringify");
        return Value.undef;
    };
    if (!wrote) return Value.undef;
    // The text becomes the String as is (no second copy of a large text).
    host.charge_work(s.out.items.len / limits.json_stringify_bytes_per_work);
    const owned = s.out.toOwnedSlice(s.gpa) catch {
        throw_out_of_memory(host, "JSON.stringify");
        return Value.undef;
    };
    const str = value.new_string_adopt(host.heap, owned) catch {
        if (host.take_limit_message()) |msg| {
            host.throw_error(.range_error, msg);
        } else throw_out_of_memory(host, "JSON.stringify");
        return Value.undef;
    };
    return Value.ref(str);
}

// A JSON call that ran out of memory throws a catchable RangeError rather than answering
// undefined as if nothing happened (unless a throw is already staged).
fn throw_out_of_memory(host: *Host, what: []const u8) void {
    if (host.pending_set) return;
    // A bound the engine refused at (a key too long, the key table, the heap budget, the
    // object count) names itself; only a real allocation failure is "out of memory".
    if (host.heap.take_refusal()) |reason| {
        host.throw_error(.range_error, reason);
        return;
    }
    host.throw_error(.range_error, if (std.mem.eql(u8, what, "JSON.parse"))
        "JSON.parse: out of memory"
    else
        "JSON.stringify: out of memory");
}

fn common_arg(args: []const Value, i: usize) Value {
    return if (i < args.len) args[i] else Value.undef;
}

// A property's key: an object's atom, an array's index, or the top value's "" (which no atom can
// be, so the top value is passed along rather than read from its holder).
const Key = union(enum) {
    root,
    atom: u32,
    index: usize,

    // The key as the string a toJSON, replacer or reviver is passed (OWNED).
    fn string(k: Key, host: *Host) error{OutOfMemory}!Value {
        var buf: [24]u8 = undefined;
        const text = switch (k) {
            .root => "",
            .atom => |a| host.heap.atoms.name(a),
            .index => |i| std.fmt.bufPrint(&buf, "{d}", .{i}) catch unreachable,
        };
        return Value.ref(value.new_string(host.heap, text) catch return error.OutOfMemory);
    }

    // Get(holder, key), OWNED: an array's element (a hole reads undefined), else the property.
    // `ran_user_code` (when given) is set when the read took the full Get, which may run a getter.
    fn get(k: Key, host: *Host, holder: Value, ran_user_code: ?*bool) error{Thrown}!Value {
        switch (k) {
            .root => unreachable, // the top value is passed, never read
            .index => |i| {
                const items = holder.as(value.Array).items;
                if (i >= items.len) return Value.undef;
                gc.dup(items[i]);
                return items[i];
            },
            .atom => |a| {
                // An own data property (what an own key list almost always names) is its slot;
                // an accessor, or anything else, takes the full Get (a getter runs there).
                if (holder.is(.object)) {
                    const obj = holder.as(Object);
                    if (obj.shape.find_slot_flags(a)) |sf| if (sf.flags & value.attr_accessor == 0) {
                        const v = obj.slots[sf.slot];
                        gc.dup(v);
                        return v;
                    };
                }
                if (ran_user_code) |flag| flag.* = true;
                return host.get_property(holder, a) catch error.Thrown;
            },
        }
    }
};

// A slot-stack entry for a key that is not a plain own data slot (an accessor): read by Get.
const no_slot = std.math.maxInt(u32);

const Serializer = struct {
    host: *Host,
    // The text and every per-value scratch (key lists) live here and are freed by the end of
    // the call, so a large value costs no run-arena space.
    gpa: std.mem.Allocator,
    out: std.ArrayList(u8) = .empty,
    gap: []const u8,
    to_json: u32,
    replacer: Value = Value.undef, // a function replacer, else undefined
    keys: ?[]const u32 = null, // an array replacer's keys
    // The key lists of the objects being written, outermost first: each level appends its own
    // and truncates back when done, so a level's frame holds no key buffer (the recursion is
    // per nesting level, and its native stack is what bounds the depth).
    key_stack: std.ArrayList(u32) = .empty,
    // Beside each key on the stack: its own data slot, or no_slot for an accessor (read by Get).
    slot_stack: std.ArrayList(u32) = .empty,
    // The last object shape's key list and slots: records of one shape (almost every row of an
    // API payload) reuse it instead of listing and looking up their keys again. Any user code
    // that runs clears it (with the quiet prototypes).
    cached_shape: ?*const value.Shape = null,
    cached_keys: std.ArrayList(u32) = .empty,
    cached_slots: std.ArrayList(u32) = .empty,
    // Prototypes whose whole chain was seen to hold no toJSON (the Object.prototype and
    // Array.prototype chains of almost every value): their walk is skipped. Any user code that
    // runs (a getter, toJSON, the replacer, a valueOf) could add one, so it clears them.
    quiet_protos: [2]?*const Object = .{ null, null },
    user_code_ran: bool = false,
    // The wrapper objects' internal-slot atoms, or null when none was ever made (then no value
    // can be a Number, String or Boolean object).
    number_data: ?u32 = null,
    string_data: ?u32 = null,
    boolean_data: ?u32 = null,
    // The objects and arrays being written, outermost first: one met again is a cycle.
    stack: [limits.json_depth_max]usize = undefined,
    depth: u32 = 0,

    // An error means the throw is staged on the host channel (or an engine fault left it clear).
    const Error = error{ Thrown, OutOfMemory };

    // SerializeJSONProperty: `v` (OWNED, consumed) after its toJSON and the replacer, written to
    // out; false when the result has no JSON form, so the caller leaves the member out.
    fn property(s: *Serializer, holder: Value, key: Key, v_in: Value) Error!bool {
        const a = s.gpa;
        if (!s.host.stack_ok()) {
            gc.drop(s.host.heap, v_in);
            return error.Thrown;
        }
        const v = try s.transform(holder, key, v_in);
        defer gc.drop(s.host.heap, v);
        switch (v.kind()) {
            .nul => try s.out.appendSlice(a, "null"),
            .boolean => try s.out.appendSlice(a, if (v.as_bool()) "true" else "false"),
            .number => try s.write_number(v.as_number()),
            .string => {
                // Bound the text before a long string goes in (it is written at least once).
                try s.check_size(v.as(value.String).bytes.len);
                try json.write_string(a, &s.out, v.as(value.String).bytes);
            },
            .array => try s.array(v),
            .object => try s.object(v),
            else => {
                if (value.is_callable(v, &s.host.heap.atoms) or !value.is_object_like(v.kind())) return false;
                // A promise or generator object writes the own keys on its props object.
                if (value.side_props_peek(v)) |props| {
                    try s.object(Value.ref(props));
                } else {
                    try s.out.appendSlice(a, "{}"); // an exotic object with no own data to show
                }
            },
        }
        try s.check_size(0);
        return true;
    }

    // Whether `v` might have a toJSON to call: false only when no shape on its prototype chain
    // holds the key - a pure walk with no getter run, which is what saves the full Get for the
    // plain records that are almost every value written. An accessor sits in a shape too, so a
    // toJSON getter is still found. Anything else (another kind, an array with own properties,
    // an overlong chain) answers true and takes the full Get.
    // After user code may have run, forget what it could have changed: the quiet prototypes and
    // the cached shape (a shape it freed could even come back at the same address).
    fn settle_user_code(s: *Serializer) void {
        if (!s.user_code_ran) return;
        s.quiet_protos = .{ null, null };
        s.cached_shape = null;
        s.user_code_ran = false;
    }

    fn may_have_to_json(s: *Serializer, v: Value) bool {
        const heap = s.host.heap;
        s.settle_user_code();
        const proto: ?*const Object = switch (v.kind()) {
            .object => proto: {
                const obj = v.as(Object);
                if (obj.shape.find_slot(s.to_json) != null) return true;
                break :proto obj.shape.proto;
            },
            .array => if (v.as(value.Array).props != null) return true else heap.kind_proto[@intFromEnum(value.Kind.array)],
            else => return true,
        };
        // The chain as the VMs walk it: the proto links, then Object.prototype once at the end.
        const intrinsic: ?*const Object = heap.kind_proto[@intFromEnum(value.Kind.object)];
        const start = proto orelse intrinsic orelse return false;
        if (s.quiet_protos[0] == start or s.quiet_protos[1] == start) return false;
        var holder: *const Object = start;
        var depth: u32 = 0;
        while (true) : (depth += 1) {
            if (depth >= limits.proto_chain_max) return true;
            if (holder.shape.find_slot(s.to_json) != null) return true;
            if (holder.shape.proto) |next| {
                holder = next;
            } else if (intrinsic) |i| {
                if (holder == i) break;
                holder = i;
            } else break;
        }
        s.quiet_protos = .{ start, s.quiet_protos[0] };
        return false;
    }

    // A number's text. Out of line: its formatting buffer must not sit in every nesting
    // level's frame. 256 bytes covers the formatter's working space.
    noinline fn write_number(s: *Serializer, n: f64) Error!void {
        const a = s.gpa;
        if (!std.math.isFinite(n)) return s.out.appendSlice(a, "null");
        var buf: [256]u8 = undefined;
        var fixed = std.heap.FixedBufferAllocator.init(&buf);
        if (value.number_to_string(fixed.allocator(), n)) |text| {
            try s.out.appendSlice(a, text);
        } else |_| {
            // Should the formatter ever want more room, it gets a call-local arena on gpa
            // (an exponential form allocates an intermediate too).
            var room = std.heap.ArenaAllocator.init(a);
            defer room.deinit();
            try s.out.appendSlice(a, try value.number_to_string(room.allocator(), n));
        }
    }

    // Push `obj`'s enumerable own keys (spec order) and their data slots onto the key and slot
    // stacks; the count pushed. A record of the last shape seen reuses its lists.
    fn push_own_keys(s: *Serializer, obj: *const Object) Error!usize {
        const a = s.gpa;
        s.settle_user_code();
        if (s.cached_shape != obj.shape) {
            const n = obj.shape.prop_count;
            s.cached_keys.clearRetainingCapacity();
            s.cached_slots.clearRetainingCapacity();
            try s.cached_keys.ensureTotalCapacity(a, n);
            var room = std.heap.FixedBufferAllocator.init(std.mem.sliceAsBytes(s.cached_keys.allocatedSlice()));
            const ks = object_builtin.enumerable_own_keys(s.host, room.allocator(), obj) orelse
                return error.OutOfMemory;
            assert(ks.len == 0 or @intFromPtr(ks.ptr) == @intFromPtr(s.cached_keys.allocatedSlice().ptr));
            s.cached_keys.items.len = ks.len;
            try s.cached_slots.ensureTotalCapacity(a, ks.len);
            for (ks) |k| {
                const sf = obj.shape.find_slot_flags(k);
                s.cached_slots.appendAssumeCapacity(if (sf) |f|
                    (if (f.flags & value.attr_accessor == 0) f.slot else no_slot)
                else
                    no_slot);
            }
            s.cached_shape = obj.shape;
        }
        try s.key_stack.appendSlice(a, s.cached_keys.items);
        try s.slot_stack.appendSlice(a, s.cached_slots.items);
        return s.cached_keys.items.len;
    }

    // The text written so far plus `more` bytes about to be must stay within the host's JSON
    // text bound (heap.json_text_bytes_max): past it the call is a RangeError, so a value that
    // nests copies of itself cannot grow the text without limit.
    fn check_size(s: *Serializer, more: usize) Error!void {
        if (s.out.items.len + more <= s.host.heap.json_text_bytes_max) return;
        s.host.throw_error(.range_error, "JSON.stringify: the text is longer than the engine allows");
        return error.Thrown;
    }

    // The value after its own toJSON, then the function replacer. Consumes `v_in`; OWNED result.
    fn transform(s: *Serializer, holder: Value, key: Key, v_in: Value) Error!Value {
        const host = s.host;
        var v = v_in;
        errdefer gc.drop(host.heap, v);
        if (value.is_object_like(v.kind()) and s.may_have_to_json(v)) {
            s.user_code_ran = true; // the Get may run a getter, and a toJSON call runs code
            const f = host.get_property(v, s.to_json) catch return error.Thrown;
            defer gc.drop(host.heap, f);
            if (value.is_callable(f, &host.heap.atoms)) {
                const k = try key.string(host);
                defer gc.drop(host.heap, k);
                const r = host.call_with_this(f, v, &.{k}) catch return error.Thrown;
                gc.drop(host.heap, v);
                v = r;
            }
        }
        if (!s.replacer.is(.undef)) {
            s.user_code_ran = true;
            const k = try key.string(host);
            defer gc.drop(host.heap, k);
            const r = host.call_with_this(s.replacer, holder, &.{ k, v }) catch return error.Thrown;
            gc.drop(host.heap, v);
            v = r;
        }
        if (v.is(.object)) {
            const r = try unbox(s, v.as(Object)) orelse return v;
            gc.drop(host.heap, v);
            v = r;
        }
        return v;
    }

    fn array(s: *Serializer, v: Value) Error!void {
        try s.enter(v);
        defer s.depth -= 1;
        const a = s.gpa;
        const len = v.as(value.Array).items.len; // the length is read once, as the spec's is
        try s.out.append(a, '[');
        var i: usize = 0;
        while (i < len) : (i += 1) {
            if (i > 0) try s.out.append(a, ',');
            try s.indent(s.depth);
            const elem = Key.get(.{ .index = i }, s.host, v, null) catch unreachable;
            if (!try s.property(v, .{ .index = i }, elem)) try s.out.appendSlice(a, "null");
        }
        if (len > 0) try s.indent(s.depth - 1);
        try s.out.append(a, ']');
    }

    fn object(s: *Serializer, v: Value) Error!void {
        try s.enter(v);
        defer s.depth -= 1;
        const host = s.host;
        const a = s.gpa;
        // This object's keys go on the shared key stack (an array replacer's list is used as
        // is); they are read by index, since a member written below may grow the stack.
        const start = s.key_stack.items.len;
        defer s.key_stack.shrinkRetainingCapacity(start);
        defer s.slot_stack.shrinkRetainingCapacity(start);
        const count: usize = if (s.keys) |ks| ks.len else try s.push_own_keys(v.as(Object));
        // The slots are this shape's: a member's getter that adds or deletes a property gives the
        // object a new shape, and the rest are then read by Get.
        const listed_shape = v.as(Object).shape;
        try s.out.append(a, '{');
        var emitted: u32 = 0;
        var j: usize = 0;
        while (j < count) : (j += 1) {
            const k = if (s.keys) |ks| ks[j] else s.key_stack.items[start + j];
            const mark = s.out.items.len;
            if (emitted > 0) try s.out.append(a, ',');
            try s.indent(s.depth);
            try json.write_string(a, &s.out, host.heap.atoms.name(k));
            try s.out.appendSlice(a, if (s.gap.len > 0) ": " else ":");
            const slot = if (s.keys == null and v.as(Object).shape == listed_shape) s.slot_stack.items[start + j] else no_slot;
            const pv = if (slot != no_slot) own_slot: {
                const sv = v.as(Object).slots[slot];
                gc.dup(sv);
                break :own_slot sv;
            } else try Key.get(.{ .atom = k }, host, v, &s.user_code_ran);
            if (try s.property(v, .{ .atom = k }, pv)) emitted += 1 else s.out.shrinkRetainingCapacity(mark);
        }
        if (emitted > 0) try s.indent(s.depth - 1);
        try s.out.append(a, '}');
    }

    // Push `v` on the stack of values being written: a cycle is a TypeError, and nesting past
    // json_depth_max a RangeError.
    fn enter(s: *Serializer, v: Value) Error!void {
        const id: usize = if (v.is(.array)) @intFromPtr(v.as(value.Array)) else @intFromPtr(v.as(Object));
        for (s.stack[0..s.depth]) |seen| if (seen == id) {
            s.host.throw_error(.type_error, "Converting circular structure to JSON");
            return error.Thrown;
        };
        if (s.depth == s.stack.len) {
            s.host.throw_error(.range_error, "JSON nesting too deep");
            return error.Thrown;
        }
        s.stack[s.depth] = id;
        s.depth += 1;
    }

    // A newline and `level` gaps before a member or a closing bracket; nothing when compact.
    fn indent(s: *Serializer, level: u32) Error!void {
        if (s.gap.len == 0) return;
        assert(level <= limits.json_depth_max);
        try s.out.append(s.gpa, '\n');
        var i: u32 = 0;
        while (i < level) : (i += 1) try s.out.appendSlice(s.gpa, s.gap);
    }
};

// An array replacer's keys: its strings, numbers and String or Number objects, as atoms, each once
// and in order. Null on OOM or with the throw staged when a wrapper's ToString threw.
fn property_list(host: *Host, items: []const Value) ?[]const u32 {
    var keys: std.ArrayList(u32) = .empty;
    for (items) |it| {
        const name = switch (it.kind()) {
            .string => it.as(value.String).bytes,
            .number => value.number_to_string(host.arena, it.as_number()) catch return null,
            .object => wrapped: {
                if (!is_string_or_number_object(host, it.as(Object))) continue;
                const s = abstract_ops.to_string(host, it) catch return null;
                defer gc.drop(host.heap, s);
                break :wrapped host.arena.dupe(u8, s.as(value.String).bytes) catch return null;
            },
            else => continue,
        };
        const k = host.heap.atoms.intern(host.heap.gpa, name) catch return null;
        if (std.mem.indexOfScalar(u32, keys.items, k) != null) continue;
        keys.append(host.arena, k) catch return null;
    }
    return keys.items;
}

// Whether `obj`'s own `key` may be redefined: absent or configurable.
fn is_configurable(obj: *const Object, key: u32) bool {
    const sf = obj.shape.find_slot_flags(key) orelse return true;
    return sf.flags & value.attr_configurable != 0;
}

// Whether `obj` has a [[StringData]] or [[NumberData]] slot (a String or Number object).
// A Number, String or Boolean object as the primitive JSON writes for it (OWNED): ToNumber,
// ToString (a user valueOf/toString runs, and may throw), or the [[BooleanData]]; null for any
// other object.
fn unbox(s: *Serializer, obj: *Object) error{Thrown}!?Value {
    const host = s.host;
    if (s.number_data) |a| if (obj.shape.find_slot(a) != null) {
        s.user_code_ran = true; // ToNumber may run a user valueOf
        const n = abstract_ops.to_number(host, Value.ref(obj)) catch return error.Thrown;
        return Value.num(n);
    };
    if (s.string_data) |a| if (obj.shape.find_slot(a) != null) {
        s.user_code_ran = true; // ToString may run a user toString
        return abstract_ops.to_string(host, Value.ref(obj)) catch error.Thrown;
    };
    if (s.boolean_data) |a| if (obj.shape.find_slot(a)) |slot| {
        const b = obj.slots[slot];
        if (b.is(.boolean)) return b;
    };
    return null;
}

fn is_string_or_number_object(host: *Host, obj: *const Object) bool {
    const atoms = &host.heap.atoms;
    return !obj.get_named(atoms, "\x00string_data").is(.undef) or
        !obj.get_named(atoms, "\x00number_data").is(.undef);
}

// The holder a replacer or reviver is first called on: the spec's {"": v} (v BORROWED; the
// holder keeps its own ref). OWNED; null on OOM.
fn wrapper(host: *Host, v: Value) ?Value {
    const obj = value.new_object(host.heap) catch return null;
    const key = host.heap.atoms.intern(host.heap.gpa, "") catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    gc.dup(v);
    obj.set(host.heap, key, v) catch {
        gc.drop(host.heap, v);
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    return Value.ref(obj);
}

// JSON.parse throws a SyntaxError on malformed text. SyntaxError is NOT one of Host.ErrorKind's
// variants (a missing core hook - see the module note), so this mints the instance directly
// through the registered `SyntaxError` global constructor (the exact path Host.make_error takes)
// and stages it in the native throw channel; the VM drains it after the native returns. A
// sandboxed host with no SyntaxError global degrades to a cleared channel (an undefined result),
// exactly as Host.throw_error does when its Error built-ins are absent.
fn throw_syntax_error(host: *Host, msg: []const u8) void {
    assert(!host.pending_set); // one staged native throw at a time
    const ctor = host.global("SyntaxError") orelse return;
    if (!ctor.is(.object)) return;
    const handler = value.object_call_handler(ctor.as(Object), &host.heap.atoms) orelse return;
    const msg_str = value.new_string(host.heap, msg) catch return;
    defer gc.drop(host.heap, Value.ref(msg_str)); // the handler borrows it; drop our ref
    const args = [_]Value{Value.ref(msg_str)};
    const ctx: *anyopaque = @ptrCast(host);
    const built = handler(ctx, Value.undef, &args);
    if (built.is(.undef)) return; // the build failed (OOM): leave the channel clear
    host.stage_error(built); // OWNED ref transfers to the channel
}

/// JSON.parse(text): the value tree of the JSON text, via the audited json.parse. The argument
/// is coerced to a string first (so `JSON.parse(-0)` reads "0" -> 0, `JSON.parse(null)` reads
/// "null" -> null), matching the spec's ToString(text). The coercion routes through the shared
/// sec.7.1.17 abstract op, so an object argument runs its user toString/valueOf in spec order and
/// a throwing one PROPAGATES (the old to_primitive_string swallowed it). A Symbol argument is the
/// spec's ToString TypeError, guarded explicitly here (the abstract op renders a symbol as text
/// until F4). Malformed text is a SyntaxError (now raised natively); a resource bound
/// (nesting/object/atom/shape limits) or an OOM stays an undefined result, never a fabricated
/// SyntaxError, so the determinism bounds hold.
pub fn json_parse(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    assert(args.len <= limits.call_args_max);
    const a: Value = if (args.len > 0) args[0] else Value.undef;
    if (a.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a string");
        return Value.undef;
    }
    const str = abstract_ops.to_string(host, a) catch |e| {
        // A non-coercible object is the spec's ToPrimitive TypeError; the VM's error.TypeError is
        // not bridged by the host (it bridges only a user error.Thrown), so stage it here. A user
        // throw is already staged; an OOM / resource bound degrades to undefined.
        if (e == error.TypeError and !host.pending_set)
            host.throw_error(.type_error, "Cannot convert object to primitive value");
        return Value.undef;
    };
    defer gc.drop(host.heap, str); // the owned coercion string outlives the parse below
    const text = str.as(value.String).bytes;
    host.charge_work(text.len / 8 * limits.json_parse_work_per_8_bytes);
    const parsed = json.parse(host.heap, text, host.stack_floor) catch |err| switch (err) {
        error.StackExhausted => {
            host.throw_error(.range_error, "Maximum call stack size exceeded");
            return Value.undef;
        },
        error.InvalidJson => {
            throw_syntax_error(host, "Unexpected token in JSON");
            return Value.undef;
        },
        error.PropertyCountExceeded => {
            abstract_ops.throw_if_property_flood(host, err);
            return Value.undef;
        },
        error.OutOfMemory => {
            throw_out_of_memory(host, "JSON.parse");
            return Value.undef;
        },
        // A text past an engine bound is a catchable RangeError naming the bound, never a
        // silent undefined.
        error.NestingTooDeep => {
            host.throw_error(.range_error, "JSON.parse: nesting too deep");
            return Value.undef;
        },
        error.ArrayTooLong => {
            host.throw_error(.range_error, "JSON.parse: array longer than the engine allows");
            return Value.undef;
        },
        error.TooManyObjects, error.TooManyAtoms, error.TooManyShapes, error.TooManySymbolKeys => {
            host.throw_error(.range_error, host.heap.take_refusal() orelse "JSON.parse: text exceeds the engine's object bounds");
            return Value.undef;
        },
    };
    const reviver = common_arg(args, 1);
    if (!value.is_callable(reviver, &host.heap.atoms)) return parsed;
    const holder = wrapper(host, parsed) orelse {
        gc.drop(host.heap, parsed);
        return Value.undef;
    };
    defer gc.drop(host.heap, holder);
    return internalize(host, reviver, holder, .root, parsed, 0) catch |err| {
        if (err == error.OutOfMemory) throw_out_of_memory(host, "JSON.parse");
        return Value.undef;
    };
}

// InternalizeJSONProperty: the reviver's value for `v` (OWNED, consumed), `key` of `holder`, after
// each of its own members was revived in turn (a member it answers undefined for is removed).
fn internalize(host: *Host, reviver: Value, holder: Value, key: Key, v: Value, depth: u32) error{ Thrown, OutOfMemory }!Value {
    if (depth > limits.json_depth_max) {
        host.throw_error(.range_error, "JSON nesting too deep");
        return error.Thrown;
    }
    defer gc.drop(host.heap, v);
    if (v.is(.array)) {
        const len = v.as(value.Array).items.len;
        var i: usize = 0;
        while (i < len) : (i += 1) {
            const elem = try Key.get(.{ .index = i }, host, v, null);
            const nv = try internalize(host, reviver, v, .{ .index = i }, elem, depth + 1);
            const items = v.as(value.Array).items; // the reviver may have resized it
            if (i < items.len) {
                gc.drop(host.heap, items[i]);
                items[i] = nv;
            } else gc.drop(host.heap, nv);
        }
    } else if (v.is(.object)) {
        const obj = v.as(Object);
        const keys = object_builtin.enumerable_own_keys(host, host.heap.gpa, obj) orelse
            return error.OutOfMemory;
        defer host.heap.gpa.free(keys);
        for (keys) |k| {
            const member = try Key.get(.{ .atom = k }, host, v, null);
            const nv = try internalize(host, reviver, v, .{ .atom = k }, member, depth + 1);
            if (nv.is(.undef)) {
                _ = value.delete_key(host.heap, obj, k) catch return error.OutOfMemory;
            } else if (!is_configurable(obj, k)) {
                gc.drop(host.heap, nv); // CreateDataProperty fails on a non-configurable key: it stays
            } else value.define(host.heap, obj, k, nv, value.attr_default) catch {
                gc.drop(host.heap, nv);
                return error.OutOfMemory;
            };
        }
    }
    const k = try key.string(host);
    defer gc.drop(host.heap, k);
    return host.call_with_this(reviver, holder, &.{ k, v }) catch error.Thrown;
}

/// Builds the `JSON` namespace object (stringify/parse) on the GC heap, like Math: native
/// functions under named properties, no prototype model.
fn register_json_meta(heap: *gc.Heap) gc.Error!void {
    try heap.register_native_meta(&json_stringify, "stringify", 3);
    try heap.register_native_meta(&json_parse, "parse", 2);
}

pub fn build_json(heap: *gc.Heap) gc.Error!*Object {
    try register_json_meta(heap);
    const obj = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(obj));
    try obj.set_named(heap, "stringify", Value.from_native(&json_stringify));
    try obj.set_named(heap, "parse", Value.from_native(&json_parse));
    assert(obj.shape.prop_count == 2);
    return obj;
}

/// Registers the `JSON` namespace global - a native namespace object like Math: opt-in, so
/// a host pays for it only when it asks.
pub fn register_json(globals: *Globals, heap: *gc.Heap) !void {
    const json_obj = try build_json(heap);
    try host_iface.define_global(globals, heap, "JSON", Value.ref(json_obj));
}

test "JSON.stringify: compact, the space argument, and value edge cases match the oracle" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Each script's completion is a string both backends must agree on, with the heap returning
    // to baseline. Covers compact output, the number/string `space` indent, empty containers,
    // nested indentation, string escaping, and the undefined/function omissions.
    const cases = [_][2][]const u8{
        .{ "JSON.stringify([1,2,3])", "[1,2,3]" },
        .{ "JSON.stringify({a:1,b:2})", "{\"a\":1,\"b\":2}" },
        .{ "JSON.stringify({a:1,b:2}, null, 2)", "{\n  \"a\": 1,\n  \"b\": 2\n}" },
        .{ "JSON.stringify([1,[2]], null, 2)", "[\n  1,\n  [\n    2\n  ]\n]" },
        .{ "JSON.stringify({a:1}, null, 0)", "{\"a\":1}" }, // a count below 1 means no indent
        .{ "JSON.stringify({}, null, 4)", "{}" }, // an empty object stays "{}" pretty-printed
        .{ "JSON.stringify([], null, 4)", "[]" },
        .{ "JSON.stringify({x:1}, null, '..')", "{\n..\"x\": 1\n}" }, // a string gap as-is
        .{ "JSON.stringify('a\\nb\\t')", "\"a\\nb\\t\"" }, // control bytes escape
        .{ "JSON.stringify(3.5)", "3.5" },
        .{ "JSON.stringify(null)", "null" },
        .{ "JSON.stringify(true)", "true" },
        .{ "JSON.stringify({a:undefined,b:2})", "{\"b\":2}" }, // an undefined member is omitted
        .{ "typeof JSON.stringify(undefined)", "undefined" }, // top-level undefined -> undefined
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "JSON native metadata matches both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "JSON.stringify.name + ':' + String(JSON.stringify.length)", "stringify:3" },
        .{ "JSON.parse.name + ':' + String(JSON.parse.length)", "parse:2" },
        .{
            "var d=Object.getOwnPropertyDescriptor(JSON.stringify,'length');" ++
                "String(d.value)+':'+String(d.writable)+':'+String(d.enumerable)+':'+ " ++
                "String(d.configurable)",
            "3:false:false:true",
        },
        .{
            "delete JSON.parse.length; JSON.parse.length='x';" ++
                "String(JSON.parse.length)+':'+String(Object.keys(JSON.parse))",
            "x:length",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "JSON.parse: whitespace, nesting, and ToString coercion match the oracle" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "String(JSON.parse('[10,20,30]')[2])", "30" },
        .{ "String(JSON.parse('  {\"a\":7}  ').a)", "7" }, // ignored surrounding whitespace
        .{ "String(JSON.parse('{\"a\":{\"b\":5}}').a.b)", "5" }, // nested object access
        .{ "String(JSON.parse(123))", "123" }, // a non-string argument is ToString-coerced
        .{ "String(JSON.parse(true))", "true" },
        .{ "String(JSON.parse(null))", "null" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}

test "JSON.parse: malformed text is a catchable SyntaxError on both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    // Malformed JSON throws a SyntaxError minted through the registered global constructor; each
    // is caught and its `name` taken (a string completion), so both backends agree and the heap
    // returns to baseline (the catch binding + thrown error drop on the frame unwind).
    const cases = [_][2][]const u8{
        .{ "var r=''; try { JSON.parse('{') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('[1,2') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('xyz') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('{\"a\":}') } catch(e){ r = e.name } r", "SyntaxError" },
        .{ "var r=''; try { JSON.parse('') } catch(e){ r = e.name } r", "SyntaxError" },
        // a genuine instance, not just a name match (chains to Error.prototype).
        .{
            "var r=false; try { JSON.parse('{bad}') } catch(e){ r = e instanceof SyntaxError }" ++
                " String(r)",
            "true",
        },
        .{
            "var r=false; try { JSON.parse('nope') } catch(e){ r = e instanceof Error }" ++
                " String(r)",
            "true",
        },
        // valid JSON still parses (no throw shadows the success path).
        .{ "var r=''; try { r = String(JSON.parse('[1,2,3]')[0]) } catch(e){ r = e.name } r", "1" },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
