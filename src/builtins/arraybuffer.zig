//! Minimal ArrayBuffer/SharedArrayBuffer/DataView surface backed by hidden compact byte buffers.
//! It is deliberately fixed-length only: resizable/detached/BigInt paths stay out of subset.

const std = @import("std");
const value = @import("../value.zig");
const gc = @import("../gc.zig");
const limits = @import("../limits.zig");
const host_iface = @import("../host.zig");
const common = @import("common.zig");
const abstract_ops = @import("../abstract_ops.zig");

const Value = value.Value;
const Object = value.Object;
const ByteBuffer = value.ByteBuffer;
const Host = host_iface.Host;
const Globals = host_iface.Globals;

const ab_data_key = "\x00arraybuffer_data";
const sab_data_key = "\x00sharedarraybuffer_data";
const dv_buffer_key = "\x00dataview_buffer";
const dv_offset_key = "\x00dataview_offset";
const dv_length_key = "\x00dataview_length";

fn arg_to_index(host: *Host, v: Value) ?usize {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to an index");
        return null;
    }
    const n = abstract_ops.to_index(host, v) catch |e| {
        if (e == error.TypeError and host.pending_error.is(.undef)) {
            host.throw_error(.type_error, "Cannot convert value to index");
        }
        return null;
    };
    if (n > @as(f64, @floatFromInt(limits.array_len_max))) {
        host.throw_error(.range_error, "index exceeds implementation limit");
        return null;
    }
    return @intFromFloat(n);
}

fn arg_to_number(host: *Host, v: Value) ?f64 {
    if (v.is(.symbol)) {
        host.throw_error(.type_error, "Cannot convert a Symbol value to a number");
        return null;
    }
    return abstract_ops.to_number(host, v) catch |e| {
        if (e == error.TypeError and host.pending_error.is(.undef))
            host.throw_error(.type_error, "Cannot convert object to number");
        return null;
    };
}

fn data_buffer(host: *Host, buffer: Value) ?*ByteBuffer {
    if (!buffer.is(.object)) return null;
    const data = buffer.as(Object).get_named(&host.heap.atoms, ab_data_key);
    return if (data.is(.byte_buffer)) data.as(ByteBuffer) else null;
}

fn shared_data_buffer(host: *Host, buffer: Value) ?*ByteBuffer {
    if (!buffer.is(.object)) return null;
    const data = buffer.as(Object).get_named(&host.heap.atoms, sab_data_key);
    return if (data.is(.byte_buffer)) data.as(ByteBuffer) else null;
}

fn raw_data_buffer(host: *Host, buffer: Value) ?*ByteBuffer {
    return data_buffer(host, buffer) orelse shared_data_buffer(host, buffer);
}

fn buffer_byte_length(host: *Host, this: Value) ?usize {
    const data = data_buffer(host, this) orelse return null;
    return data.bytes.len;
}

fn shared_buffer_byte_length(host: *Host, this: Value) ?usize {
    const data = shared_data_buffer(host, this) orelse return null;
    return data.bytes.len;
}

fn is_array_buffer(host: *Host, v: Value) bool {
    return data_buffer(host, v) != null;
}

fn is_data_view(host: *Host, v: Value) bool {
    if (!v.is(.object)) return false;
    const b = v.as(Object).get_named(&host.heap.atoms, dv_buffer_key);
    return raw_data_buffer(host, b) != null;
}

fn define_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

fn make_array_buffer(host: *Host, len: usize) ?*Object {
    if (len > limits.array_len_max) {
        host.throw_error(.range_error, "ArrayBuffer length exceeds implementation limit");
        return null;
    }
    const obj = value.new_object(host.heap) catch return null;
    const data = value.new_byte_buffer(host.heap, len) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    set_ctor_proto(host, obj, "ArrayBuffer") catch {
        gc.drop(host.heap, Value.ref(data));
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    define_data(host.heap, obj, ab_data_key, Value.ref(data)) catch {
        gc.drop(host.heap, Value.ref(data));
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    gc.drop(host.heap, Value.ref(data));
    return obj;
}

fn make_shared_array_buffer(host: *Host, len: usize) ?*Object {
    if (len > limits.array_len_max) {
        host.throw_error(.range_error, "SharedArrayBuffer length exceeds implementation limit");
        return null;
    }
    const obj = value.new_object(host.heap) catch return null;
    const data = value.new_byte_buffer(host.heap, len) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    set_ctor_proto(host, obj, "SharedArrayBuffer") catch {
        gc.drop(host.heap, Value.ref(data));
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    define_data(host.heap, obj, sab_data_key, Value.ref(data)) catch {
        gc.drop(host.heap, Value.ref(data));
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    gc.drop(host.heap, Value.ref(data));
    return obj;
}

fn set_ctor_proto(host: *Host, obj: *Object, global_name: []const u8) gc.Error!void {
    if (host.global(global_name)) |ctor| {
        if (ctor.is(.object)) {
            const proto = ctor.as(Object).get_named(&host.heap.atoms, "prototype");
            if (proto.is(.object)) return value.set_proto(host.heap, obj, proto.as(Object));
        }
    }
    if (host.heap.kind_proto[@intFromEnum(value.Kind.object)]) |proto|
        return value.set_proto(host.heap, obj, proto);
}

fn arraybuffer_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const len = arg_to_index(host, common.arg_at(args, 0)) orelse return Value.undef;
    const obj = make_array_buffer(host, len) orelse return Value.undef;
    return Value.ref(obj);
}

fn arraybuffer_call(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    host.throw_error(.type_error, "ArrayBuffer constructor requires new");
    return Value.undef;
}

fn arraybuffer_is_view(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    return Value.from_bool(is_data_view(host, common.arg_at(args, 0)));
}

fn arraybuffer_slice(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const src = data_buffer(host, this) orelse {
        host.throw_error(.type_error, "ArrayBuffer.prototype.slice called on non-ArrayBuffer");
        return Value.undef;
    };
    const len = src.bytes.len;
    const start_n = if (args.len >= 1)
        (abstract_ops.to_integer_or_infinity(host, args[0]) catch return Value.undef)
    else
        0;
    const end_n = if (args.len >= 2 and !args[1].is(.undef))
        (abstract_ops.to_integer_or_infinity(host, args[1]) catch return Value.undef)
    else
        @as(f64, @floatFromInt(len));
    const first = clamp(start_n, len);
    const final = clamp(end_n, len);
    const out_len = if (final > first) final - first else 0;
    const out = make_array_buffer(host, out_len) orelse return Value.undef;
    const dst = data_buffer(host, Value.ref(out)).?;
    @memcpy(dst.bytes, src.bytes[first..][0..out_len]);
    return Value.ref(out);
}

fn arraybuffer_byte_length(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const len = buffer_byte_length(host, this) orelse {
        host.throw_error(.type_error, "ArrayBuffer.prototype.byteLength called on non-ArrayBuffer");
        return Value.undef;
    };
    return Value.num(@floatFromInt(len));
}

fn sharedarraybuffer_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const len = arg_to_index(host, common.arg_at(args, 0)) orelse return Value.undef;
    const obj = make_shared_array_buffer(host, len) orelse return Value.undef;
    return Value.ref(obj);
}

fn sharedarraybuffer_call(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    host.throw_error(.type_error, "SharedArrayBuffer constructor requires new");
    return Value.undef;
}

fn sharedarraybuffer_byte_length(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const len = shared_buffer_byte_length(host, this) orelse {
        host.throw_error(
            .type_error,
            "SharedArrayBuffer.prototype.byteLength called on non-SharedArrayBuffer",
        );
        return Value.undef;
    };
    return Value.num(@floatFromInt(len));
}

fn sharedarraybuffer_slice(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const src = shared_data_buffer(host, this) orelse {
        host.throw_error(
            .type_error,
            "SharedArrayBuffer.prototype.slice called on non-SharedArrayBuffer",
        );
        return Value.undef;
    };
    const len = src.bytes.len;
    const start_n = if (args.len >= 1)
        (abstract_ops.to_integer_or_infinity(host, args[0]) catch return Value.undef)
    else
        0;
    const end_n = if (args.len >= 2 and !args[1].is(.undef))
        (abstract_ops.to_integer_or_infinity(host, args[1]) catch return Value.undef)
    else
        @as(f64, @floatFromInt(len));
    const first = clamp(start_n, len);
    const final = clamp(end_n, len);
    const out_len = if (final > first) final - first else 0;
    const out = make_shared_array_buffer(host, out_len) orelse return Value.undef;
    const dst = shared_data_buffer(host, Value.ref(out)).?;
    @memcpy(dst.bytes, src.bytes[first..][0..out_len]);
    return Value.ref(out);
}

fn clamp(n: f64, len: usize) usize {
    const flen: f64 = @floatFromInt(len);
    if (n < 0) {
        const x = flen + n;
        return if (x <= 0) 0 else @intFromFloat(x);
    }
    return if (n >= flen) len else @intFromFloat(n);
}

const ViewParts = struct { data: *ByteBuffer, offset: usize, length: usize };
const ViewAccess = struct { data: *ByteBuffer, base: usize, length: usize };

fn view_parts(host: *Host, this: Value) ?ViewParts {
    if (!this.is(.object)) return null;
    const o = this.as(Object);
    const buffer = o.get_named(&host.heap.atoms, dv_buffer_key);
    const data = raw_data_buffer(host, buffer) orelse return null;
    const off = o.get_named(&host.heap.atoms, dv_offset_key);
    const len = o.get_named(&host.heap.atoms, dv_length_key);
    if (!off.is(.number) or !len.is(.number)) return null;
    return .{
        .data = data,
        .offset = @intFromFloat(off.as_number()),
        .length = @intFromFloat(len.as_number()),
    };
}

fn make_data_view(host: *Host, buffer: Value, offset: usize, len: usize) ?*Object {
    const obj = value.new_object(host.heap) catch return null;
    set_ctor_proto(host, obj, "DataView") catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    define_data(host.heap, obj, dv_buffer_key, buffer) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    define_data(host.heap, obj, dv_offset_key, Value.num(@floatFromInt(offset))) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    define_data(host.heap, obj, dv_length_key, Value.num(@floatFromInt(len))) catch {
        gc.drop(host.heap, Value.ref(obj));
        return null;
    };
    return obj;
}

fn dataview_construct(ctx: *anyopaque, _: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const buffer = common.arg_at(args, 0);
    const data = raw_data_buffer(host, buffer) orelse {
        host.throw_error(.type_error, "DataView buffer must be an ArrayBuffer");
        return Value.undef;
    };
    const offset = if (args.len >= 2)
        (arg_to_index(host, args[1]) orelse return Value.undef)
    else
        0;
    if (offset > data.bytes.len) {
        host.throw_error(.range_error, "DataView offset out of range");
        return Value.undef;
    }
    const len = if (args.len >= 3 and !args[2].is(.undef))
        (arg_to_index(host, args[2]) orelse return Value.undef)
    else
        data.bytes.len - offset;
    if (len > data.bytes.len - offset) {
        host.throw_error(.range_error, "DataView length out of range");
        return Value.undef;
    }
    const obj = make_data_view(host, buffer, offset, len) orelse return Value.undef;
    return Value.ref(obj);
}

fn dataview_call(ctx: *anyopaque, _: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    host.throw_error(.type_error, "DataView constructor requires new");
    return Value.undef;
}

fn require_view(host: *Host, this: Value) ?ViewAccess {
    const p = view_parts(host, this) orelse {
        host.throw_error(.type_error, "DataView method called on non-DataView");
        return null;
    };
    return .{ .data = p.data, .base = p.offset, .length = p.length };
}

fn get_offset(host: *Host, args: []const Value, size: usize, length: usize) ?usize {
    const off = arg_to_index(host, common.arg_at(args, 0)) orelse return null;
    if (off > length or size > length - off) {
        host.throw_error(.range_error, "DataView offset out of range");
        return null;
    }
    return off;
}

fn little(args: []const Value) bool {
    return args.len >= 2 and args[1].is_truthy();
}

fn read_u(data: *ByteBuffer, at: usize, size: usize, le: bool) u64 {
    var out: u64 = 0;
    var i: usize = 0;
    while (i < size) : (i += 1) {
        const b: u64 = data.bytes[at + i];
        const shift: u6 = @intCast(8 * (if (le) i else size - 1 - i));
        out |= b << shift;
    }
    return out;
}

fn write_u(data: *ByteBuffer, at: usize, size: usize, le: bool, raw: u64) void {
    var i: usize = 0;
    while (i < size) : (i += 1) {
        const shift: u6 = @intCast(8 * (if (le) i else size - 1 - i));
        const b: u8 = @intCast((raw >> shift) & 0xff);
        data.bytes[at + i] = b;
    }
}

fn signed(raw: u64, bits: u6) f64 {
    const sign: u64 = @as(u64, 1) << (bits - 1);
    if (raw & sign == 0) return @floatFromInt(raw);
    const span: i64 = @as(i64, 1) << bits;
    const v: i64 = @as(i64, @intCast(raw)) - span;
    return @floatFromInt(v);
}

fn unsigned_number(n: f64, bits: u6) u64 {
    if (!std.math.isFinite(n) or std.math.isNan(n)) return 0;
    const mod = @as(u64, 1) << bits;
    const t = @mod(@as(i128, @intFromFloat(@trunc(n))), @as(i128, @intCast(mod)));
    return @intCast(t);
}

fn offset_in_view(host: *Host, off: usize, size: usize, length: usize) bool {
    if (off <= length and size <= length - off) return true;
    host.throw_error(.range_error, "DataView offset out of range");
    return false;
}

fn get_int(ctx: *anyopaque, this: Value, args: []const Value, size: usize, signed_out: bool) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = get_offset(host, args, size, v.length) orelse return Value.undef;
    const raw = read_u(v.data, v.base + off, size, little(args));
    if (signed_out) return Value.num(signed(raw, @intCast(size * 8)));
    return Value.num(@floatFromInt(raw));
}

fn set_int(ctx: *anyopaque, this: Value, args: []const Value, size: usize) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = arg_to_index(host, common.arg_at(args, 0)) orelse return Value.undef;
    const n = arg_to_number(host, common.arg_at(args, 1)) orelse return Value.undef;
    if (!offset_in_view(host, off, size, v.length)) return Value.undef;
    const raw = unsigned_number(n, @intCast(size * 8));
    write_u(v.data, v.base + off, size, little(if (args.len > 2) args[1..] else &.{}), raw);
    return Value.undef;
}

fn get_float32(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = get_offset(host, args, 4, v.length) orelse return Value.undef;
    const raw: u32 = @intCast(read_u(v.data, v.base + off, 4, little(args)));
    return Value.num(@floatCast(@as(f32, @bitCast(raw))));
}

fn get_float16(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = get_offset(host, args, 2, v.length) orelse return Value.undef;
    const raw: u16 = @intCast(read_u(v.data, v.base + off, 2, little(args)));
    return Value.num(@floatCast(@as(f16, @bitCast(raw))));
}

fn set_float32(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = arg_to_index(host, common.arg_at(args, 0)) orelse return Value.undef;
    const n = arg_to_number(host, common.arg_at(args, 1)) orelse return Value.undef;
    if (!offset_in_view(host, off, 4, v.length)) return Value.undef;
    const raw: u32 = @bitCast(@as(f32, @floatCast(n)));
    write_u(v.data, v.base + off, 4, little(if (args.len > 2) args[1..] else &.{}), raw);
    return Value.undef;
}

fn set_float16(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = arg_to_index(host, common.arg_at(args, 0)) orelse return Value.undef;
    const n = arg_to_number(host, common.arg_at(args, 1)) orelse return Value.undef;
    if (!offset_in_view(host, off, 2, v.length)) return Value.undef;
    const raw: u16 = @bitCast(@as(f16, @floatCast(n)));
    write_u(v.data, v.base + off, 2, little(if (args.len > 2) args[1..] else &.{}), raw);
    return Value.undef;
}

fn get_float64(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = get_offset(host, args, 8, v.length) orelse return Value.undef;
    const raw = read_u(v.data, v.base + off, 8, little(args));
    return Value.num(@as(f64, @bitCast(raw)));
}

fn set_float64(ctx: *anyopaque, this: Value, args: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const v = require_view(host, this) orelse return Value.undef;
    const off = arg_to_index(host, common.arg_at(args, 0)) orelse return Value.undef;
    const n = arg_to_number(host, common.arg_at(args, 1)) orelse return Value.undef;
    if (!offset_in_view(host, off, 8, v.length)) return Value.undef;
    const raw: u64 = @bitCast(n);
    write_u(v.data, v.base + off, 8, little(if (args.len > 2) args[1..] else &.{}), raw);
    return Value.undef;
}

fn get_i8(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return get_int(ctx, this, args, 1, true);
}
fn get_u8(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return get_int(ctx, this, args, 1, false);
}
fn get_i16(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return get_int(ctx, this, args, 2, true);
}
fn get_u16(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return get_int(ctx, this, args, 2, false);
}
fn get_i32(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return get_int(ctx, this, args, 4, true);
}
fn get_u32(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return get_int(ctx, this, args, 4, false);
}
fn set_i8(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return set_int(ctx, this, args, 1);
}
fn set_u8(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return set_int(ctx, this, args, 1);
}
fn set_i16(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return set_int(ctx, this, args, 2);
}
fn set_u16(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return set_int(ctx, this, args, 2);
}
fn set_i32(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return set_int(ctx, this, args, 4);
}
fn set_u32(ctx: *anyopaque, this: Value, args: []const Value) Value {
    return set_int(ctx, this, args, 4);
}

fn dataview_buffer_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    if (!this.is(.object)) {
        host.throw_error(.type_error, "DataView.prototype.buffer called on non-DataView");
        return Value.undef;
    }
    const b = this.as(Object).get_named(&host.heap.atoms, dv_buffer_key);
    if (raw_data_buffer(host, b) == null) {
        host.throw_error(.type_error, "DataView.prototype.buffer called on non-DataView");
        return Value.undef;
    }
    gc.dup(b);
    return b;
}

fn dataview_byte_offset_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = view_parts(host, this) orelse {
        host.throw_error(.type_error, "DataView.prototype.byteOffset called on non-DataView");
        return Value.undef;
    };
    return Value.num(@floatFromInt(p.offset));
}

fn dataview_byte_length_get(ctx: *anyopaque, this: Value, _: []const Value) Value {
    const host: *Host = @ptrCast(@alignCast(ctx));
    const p = view_parts(host, this) orelse {
        host.throw_error(.type_error, "DataView.prototype.byteLength called on non-DataView");
        return Value.undef;
    };
    return Value.num(@floatFromInt(p.length));
}

fn define_accessor(heap: *gc.Heap, obj: *Object, name: []const u8, get: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(get);
    gc.dup(Value.undef);
    const acc = value.new_accessor(heap, get, Value.undef) catch |e| {
        gc.drop(heap, get);
        gc.drop(heap, Value.undef);
        return e;
    };
    value.define(
        heap,
        obj,
        key,
        Value.ref(acc),
        value.attr_accessor | value.attr_configurable,
    ) catch |e| {
        gc.drop(heap, Value.ref(acc));
        return e;
    };
}

fn build_arraybuffer_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "slice", Value.from_native(&arraybuffer_slice));
    try define_accessor(heap, p, "byteLength", Value.from_native(&arraybuffer_byte_length));
    return p;
}

fn build_sharedarraybuffer_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "slice", Value.from_native(&sharedarraybuffer_slice));
    try define_accessor(heap, p, "byteLength", Value.from_native(&sharedarraybuffer_byte_length));
    return p;
}

fn build_dataview_proto(heap: *gc.Heap) gc.Error!*Object {
    const p = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(p));
    try p.set_named(heap, "getInt8", Value.from_native(&get_i8));
    try p.set_named(heap, "getUint8", Value.from_native(&get_u8));
    try p.set_named(heap, "getInt16", Value.from_native(&get_i16));
    try p.set_named(heap, "getUint16", Value.from_native(&get_u16));
    try p.set_named(heap, "getInt32", Value.from_native(&get_i32));
    try p.set_named(heap, "getUint32", Value.from_native(&get_u32));
    try p.set_named(heap, "getFloat16", Value.from_native(&get_float16));
    try p.set_named(heap, "getFloat32", Value.from_native(&get_float32));
    try p.set_named(heap, "getFloat64", Value.from_native(&get_float64));
    try p.set_named(heap, "setInt8", Value.from_native(&set_i8));
    try p.set_named(heap, "setUint8", Value.from_native(&set_u8));
    try p.set_named(heap, "setInt16", Value.from_native(&set_i16));
    try p.set_named(heap, "setUint16", Value.from_native(&set_u16));
    try p.set_named(heap, "setInt32", Value.from_native(&set_i32));
    try p.set_named(heap, "setUint32", Value.from_native(&set_u32));
    try p.set_named(heap, "setFloat16", Value.from_native(&set_float16));
    try p.set_named(heap, "setFloat32", Value.from_native(&set_float32));
    try p.set_named(heap, "setFloat64", Value.from_native(&set_float64));
    try define_accessor(heap, p, "buffer", Value.from_native(&dataview_buffer_get));
    try define_accessor(heap, p, "byteOffset", Value.from_native(&dataview_byte_offset_get));
    try define_accessor(heap, p, "byteLength", Value.from_native(&dataview_byte_length_get));
    return p;
}

fn define_ctor_data(heap: *gc.Heap, obj: *Object, name: []const u8, v: Value) gc.Error!void {
    const key = try heap.atoms.intern(heap.gpa, name);
    gc.dup(v);
    value.define(heap, obj, key, v, value.attr_configurable) catch |e| {
        gc.drop(heap, v);
        return e;
    };
}

fn ctor_name(heap: *gc.Heap, obj: *Object, name: []const u8, len: f64) gc.Error!void {
    try define_ctor_data(heap, obj, "length", Value.num(len));
    const s = try value.new_string(heap, name);
    define_ctor_data(heap, obj, "name", Value.ref(s)) catch |e| {
        gc.drop(heap, Value.ref(s));
        return e;
    };
    gc.drop(heap, Value.ref(s));
}

fn link_proto_constructor(heap: *gc.Heap, proto: *Object, ctor: *Object) gc.Error!void {
    gc.dup(Value.ref(ctor));
    proto.set_named(heap, "constructor", Value.ref(ctor)) catch |e| {
        gc.drop(heap, Value.ref(ctor));
        return e;
    };
}

fn build_arraybuffer(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&arraybuffer_call));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&arraybuffer_construct));
    try ctor_name(heap, o, "ArrayBuffer", 1);
    try o.set_named(heap, "isView", Value.from_native(&arraybuffer_is_view));
    try define_data(heap, o, "prototype", Value.ref(proto));
    try link_proto_constructor(heap, proto, o);
    return o;
}

fn build_sharedarraybuffer(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&sharedarraybuffer_call));
    try o.set_named(
        heap,
        value.construct_handler_key,
        Value.from_native(&sharedarraybuffer_construct),
    );
    try ctor_name(heap, o, "SharedArrayBuffer", 1);
    try define_data(heap, o, "prototype", Value.ref(proto));
    try link_proto_constructor(heap, proto, o);
    return o;
}

fn build_dataview(heap: *gc.Heap, proto: *Object) gc.Error!*Object {
    const o = try value.new_object(heap);
    errdefer gc.drop(heap, Value.ref(o));
    if (heap.kind_proto[@intFromEnum(value.Kind.closure)]) |fp| try value.set_proto(heap, o, fp);
    try o.set_named(heap, value.call_handler_key, Value.from_native(&dataview_call));
    try o.set_named(heap, value.construct_handler_key, Value.from_native(&dataview_construct));
    try ctor_name(heap, o, "DataView", 1);
    try define_data(heap, o, "prototype", Value.ref(proto));
    try link_proto_constructor(heap, proto, o);
    return o;
}

pub fn register_arraybuffer(globals: *Globals, heap: *gc.Heap) !void {
    const ab_proto = try build_arraybuffer_proto(heap);
    errdefer gc.drop(heap, Value.ref(ab_proto));
    const sab_proto = try build_sharedarraybuffer_proto(heap);
    errdefer gc.drop(heap, Value.ref(sab_proto));
    const dv_proto = try build_dataview_proto(heap);
    errdefer gc.drop(heap, Value.ref(dv_proto));
    const ab = try build_arraybuffer(heap, ab_proto);
    var owns_ab = true;
    errdefer if (owns_ab) gc.drop(heap, Value.ref(ab));
    const sab = try build_sharedarraybuffer(heap, sab_proto);
    var owns_sab = true;
    errdefer if (owns_sab) gc.drop(heap, Value.ref(sab));
    const dv = try build_dataview(heap, dv_proto);
    var owns_dv = true;
    errdefer if (owns_dv) gc.drop(heap, Value.ref(dv));
    owns_ab = false;
    try host_iface.define_global(globals, heap, "ArrayBuffer", Value.ref(ab));
    owns_sab = false;
    try host_iface.define_global(globals, heap, "SharedArrayBuffer", Value.ref(sab));
    owns_dv = false;
    try host_iface.define_global(globals, heap, "DataView", Value.ref(dv));
    gc.drop(heap, Value.ref(ab_proto));
    gc.drop(heap, Value.ref(sab_proto));
    gc.drop(heap, Value.ref(dv_proto));
}

test "ArrayBuffer/DataView basic bytes match both backends" {
    const engine_mod = @import("../engine.zig");
    const ta = std.testing.allocator;
    const cases = [_][2][]const u8{
        .{ "var b=new ArrayBuffer(4);String(b.byteLength)", "4" },
        .{
            "var b=new ArrayBuffer(4);var v=new DataView(b);" ++
                "v.setUint8(0,255);String(v.getInt8(0))",
            "-1",
        },
        .{
            "var b=new ArrayBuffer(4);var v=new DataView(b);" ++
                "v.setUint16(0,4660);String(v.getUint16(0))",
            "4660",
        },
        .{
            "var b=new ArrayBuffer(4);var v=new DataView(b);" ++
                "v.setUint16(0,4660,true);String(v.getUint16(0,true))",
            "4660",
        },
        .{
            "var b=new ArrayBuffer(8);var v=new DataView(b);v.setFloat64(0,1.5);" ++
                "String(v.getFloat64(0))",
            "1.5",
        },
        .{ "String(ArrayBuffer.isView(new DataView(new ArrayBuffer(1))))", "true" },
        .{ "var b=new SharedArrayBuffer(4);String(b.byteLength)", "4" },
        .{
            "var b=new SharedArrayBuffer(2);var v=new DataView(b);" ++
                "v.setUint8(0,7);String(v.getUint8(0))",
            "7",
        },
        .{
            "var b=new SharedArrayBuffer(2);var v=new DataView(b);v.setUint8(1,9);" ++
                "String(new DataView(b.slice(1)).getUint8(0))",
            "9",
        },
    };
    for (cases) |c| try engine_mod.expect_str_method(ta, c[0], c[1]);
}
