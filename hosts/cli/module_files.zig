const std = @import("std");
const talas = @import("talas");

pub const source_max = 1 << 20;

pub const ModuleFiles = struct {
    io: std.Io,
    gpa: std.mem.Allocator,
    key_buf: ?[]u8 = null,
    src_buf: ?[]u8 = null,

    pub fn deinit(self: *ModuleFiles) void {
        self.free_slots();
    }

    fn free_slots(self: *ModuleFiles) void {
        if (self.key_buf) |buf| self.gpa.free(buf);
        if (self.src_buf) |buf| self.gpa.free(buf);
        self.key_buf = null;
        self.src_buf = null;
    }

    pub fn resolve(ctx: *anyopaque, spec: []const u8, referrer: []const u8) ?talas.ModuleResolved {
        const self: *ModuleFiles = @ptrCast(@alignCast(ctx));
        self.free_slots();
        const key = self.normalize(spec, referrer) orelse return null;
        self.key_buf = key;
        const src = std.Io.Dir.cwd().readFileAlloc(
            self.io,
            key,
            self.gpa,
            .limited(source_max),
        ) catch return null;
        self.src_buf = src;
        return .{ .key = key, .source = src };
    }

    fn normalize(self: *ModuleFiles, spec: []const u8, referrer: []const u8) ?[]u8 {
        assert(source_max > 0);
        assert(std.fs.max_path_bytes > 0);
        if (spec.len == 0) return null;
        const entry = referrer.len == 0;
        if (!entry and !is_path_spec(spec)) return null;
        const spec_abs = starts_with_slash(spec);
        const ref_abs = !spec_abs and starts_with_slash(referrer);
        const is_abs = spec_abs or ref_abs;
        var segments: std.ArrayList([]const u8) = .empty;
        defer segments.deinit(self.gpa);
        if (!spec_abs) {
            const base = dirname(referrer);
            try_segments(&segments, self.gpa, base, is_abs) orelse return null;
        }
        try_segments(&segments, self.gpa, spec, is_abs) orelse return null;
        return join_segments(self.gpa, segments.items, is_abs);
    }
};

const assert = std.debug.assert;

fn is_path_spec(spec: []const u8) bool {
    return std.mem.startsWith(u8, spec, "./") or
        std.mem.startsWith(u8, spec, "../") or
        starts_with_slash(spec);
}

fn starts_with_slash(path: []const u8) bool {
    return path.len != 0 and path[0] == '/';
}

fn dirname(path: []const u8) []const u8 {
    const i = std.mem.lastIndexOfScalar(u8, path, '/') orelse return "";
    return path[0..i];
}

fn try_segments(
    segments: *std.ArrayList([]const u8),
    gpa: std.mem.Allocator,
    path: []const u8,
    is_abs: bool,
) ?void {
    assert(segments.items.len <= std.fs.max_path_bytes);
    assert(std.fs.max_path_bytes > 0);
    if (path.len > std.fs.max_path_bytes) return null;
    var it = std.mem.splitScalar(u8, path, '/');
    while (it.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (segments.items.len == 0) {
                if (is_abs) return null;
                segments.append(gpa, seg) catch return null;
            } else if (std.mem.eql(u8, segments.items[segments.items.len - 1], "..")) {
                if (is_abs) return null;
                segments.append(gpa, seg) catch return null;
            } else {
                segments.items.len -= 1;
            }
            continue;
        }
        segments.append(gpa, seg) catch return null;
    }
}

fn join_segments(gpa: std.mem.Allocator, segments: []const []const u8, is_abs: bool) ?[]u8 {
    assert(segments.len <= std.fs.max_path_bytes);
    assert(std.fs.max_path_bytes > 0);
    var total: usize = if (is_abs) 1 else 0;
    if (segments.len > 1) total += segments.len - 1;
    for (segments) |seg| total += seg.len;
    if (total == 0 or total > std.fs.max_path_bytes) return null;
    const out = gpa.alloc(u8, total) catch return null;
    var at: usize = 0;
    if (is_abs) {
        out[0] = '/';
        at = 1;
    }
    for (segments, 0..) |seg, i| {
        if (i != 0) {
            out[at] = '/';
            at += 1;
        }
        @memcpy(out[at .. at + seg.len], seg);
        at += seg.len;
    }
    assert(at == out.len);
    return out;
}

fn expect_norm(
    files: *ModuleFiles,
    spec: []const u8,
    referrer: []const u8,
    want: []const u8,
) !void {
    const got = files.normalize(spec, referrer) orelse return error.TestUnexpectedResult;
    defer files.gpa.free(got);
    try std.testing.expectEqualStrings(want, got);
}

fn expect_null(files: *ModuleFiles, spec: []const u8, referrer: []const u8) !void {
    const got = files.normalize(spec, referrer);
    if (got) |buf| {
        defer files.gpa.free(buf);
        return error.TestUnexpectedResult;
    }
}

test "module file resolver normalizes path specifiers" {
    var files = ModuleFiles{ .io = undefined, .gpa = std.testing.allocator };
    try expect_norm(&files, "app.js", "", "app.js");
    try expect_norm(&files, "./x/../app.js", "", "app.js");
    try expect_norm(&files, "./dep.js", "app.js", "dep.js");
    try expect_norm(&files, "../lib/x.js", "app.js", "../lib/x.js");
    try expect_norm(&files, "././lib//../dep.js", "app.js", "dep.js");
    try expect_null(&files, "pkg", "app.js");
    try expect_null(&files, "node:x", "app.js");
    try expect_norm(&files, "./x.js", "/opt/app/main.js", "/opt/app/x.js");
    try expect_norm(&files, "./x.js", "/main.js", "/x.js");
    try expect_null(&files, "../x.js", "/main.js");
}
