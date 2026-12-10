//! test262 conformance runner. Walks the test262 `test/` tree, runs each test
//! in-process on the default Talas engine (fresh per test), and prints an honest
//! three-bucket scoreboard (PASSED / FAILED / SKIPPED) plus ranked breakdowns.
//!
//! Non-obvious points:
//! - The pass-rate is PASSED / (PASSED + FAILED): a test that does not parse is a
//!   SKIP, never a pass and never a fail, so an unparseable corpus inflates nothing.
//! - The leading `/*--- ---*/` YAML frontmatter is stripped before running so
//!   metadata never becomes part of the tested program.
//! - A SKIPPED parse failure is split by re-parsing the body alone: a body that
//!   parses but is blocked by the prepended prologue (assert.js + sta.js, which open
//!   with `function` declarations Talas cannot parse) is `harness-block`; a body that
//!   fails on its own is `body-syntax`, attributed to a construct by the ENGINE's
//!   reported error position (ground truth), not by scanning for keywords - Talas
//!   lexes `new`/`throw`/`class` as identifiers, so a keyword scan would misattribute.
//! - Built ReleaseFast (see build.zig): the engine's debug asserts treat out-of-subset
//!   input as fatal (an empty-string property key trips one), so a Debug build aborts
//!   mid-corpus. A verdict depends only on run_script's error, never the optimize level.
//! - Every test is capped: the engine heap budget (heap_cap_bytes), a cap on all the
//!   runner allocates live (--mem-cap-mb; a refusal is a FAIL marked `C oom <path>`) and a
//!   wall-clock watchdog (--timeout-s; it prints `X timeout <path>` and exits 3). Stderr
//!   names each test before it runs (`R <path>`) and gives its verdict after (`T P|F|S
//!   <path>`), so a dead process is attributable. --shard I/N and --resume-after PATH let
//!   tools/test262/run.sh run N capped shards and restart one past a test that killed it.

const std = @import("std");
const talas = @import("talas");
const build_options = @import("build_options");

const assert = std.debug.assert;

// Per-file read ceiling. The engine independently caps runnable source at 64 KiB
// (reported as too-large); this only bounds the raw file read.
const file_read_max: usize = 4 * 1024 * 1024;
// Hard ceiling on tests walked - a backstop against an unbounded tree, far above
// the ~53k real corpus.
const test_walk_max: u64 = 1 << 20;
// No hardcoded default root: a tracked source file must embed NO machine-specific
// path. The test262 root is given as argv[1].

// Per-test resource caps, so one runaway test is a recorded FAIL, never a dead machine.
// The engine's own heap budget per test (what a script allocates through the GC heap).
const heap_cap_bytes: u64 = 512 * 1024 * 1024;
// Everything the runner allocates live at once through its allocator (parser, compiler,
// VM stacks, the heap), the net under the heap budget: past it an allocation is refused,
// the run ends with OutOfMemory and the test is a FAIL marked `C oom`. --mem-cap-mb.
const mem_cap_default_mb: u64 = 1024;
// Wall time one test may take before the watchdog ends the process (exit code 3) after
// printing `X timeout <path>`; the driver (run.sh) records it and resumes after it.
const timeout_default_s: u64 = 60;
const exit_timeout: u8 = 3;
const exit_resume_missing: u8 = 4;

// A counting allocator over the runner's: refuses any allocation that would take the
// live total past `cap`, and remembers that it did, so the test that hit it is named.
const CapAllocator = struct {
    child: std.mem.Allocator,
    cap: usize,
    live: usize = 0,
    hit: bool = false,

    fn allocator(self: *CapAllocator) std.mem.Allocator {
        return .{ .ptr = self, .vtable = &.{
            .alloc = alloc,
            .resize = resize,
            .remap = remap,
            .free = free,
        } };
    }
    fn admits(self: *CapAllocator, grow: usize) bool {
        if (self.live + grow <= self.cap) return true;
        self.hit = true;
        return false;
    }
    fn alloc(ctx: *anyopaque, len: usize, a: std.mem.Alignment, ra: usize) ?[*]u8 {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        if (!self.admits(len)) return null;
        const p = self.child.rawAlloc(len, a, ra) orelse return null;
        self.live += len;
        return p;
    }
    fn resize(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) bool {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        if (n > m.len and !self.admits(n - m.len)) return false;
        if (!self.child.rawResize(m, a, n, ra)) return false;
        self.live = self.live - m.len + n;
        return true;
    }
    fn remap(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, n: usize, ra: usize) ?[*]u8 {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        if (n > m.len and !self.admits(n - m.len)) return null;
        const p = self.child.rawRemap(m, a, n, ra) orelse return null;
        self.live = self.live - m.len + n;
        return p;
    }
    fn free(ctx: *anyopaque, m: []u8, a: std.mem.Alignment, ra: usize) void {
        const self: *CapAllocator = @ptrCast(@alignCast(ctx));
        self.child.rawFree(m, a, ra);
        self.live -= m.len;
    }
};

// The watchdog's view of the test in flight: when it started (0 = none) and its path, all
// read and written under one lock. The watchdog holds it from its check through its exit, so
// a test that finishes in that window cannot print its verdict after the timeout, and the
// path it prints is never one being copied in.
var watch_lock: std.atomic.Value(bool) = .init(false);
var watch_started_ns: i64 = 0;
var watch_path_buf: [std.fs.max_path_bytes]u8 = undefined;
var watch_path_len: usize = 0;

fn watch_acquire() void {
    while (watch_lock.cmpxchgWeak(false, true, .acquire, .monotonic) != null) std.atomic.spinLoopHint();
}

fn watch_release() void {
    watch_lock.store(false, .release);
}

fn now_ns(io: std.Io) i64 {
    return @intCast(std.Io.Clock.now(.awake, io).nanoseconds);
}

fn watchdog(io: std.Io, timeout_s: u64) void {
    const limit: i64 = @intCast(timeout_s * std.time.ns_per_s);
    while (true) {
        std.Io.sleep(io, .fromSeconds(1), .awake) catch return;
        watch_acquire();
        if (watch_started_ns != 0 and now_ns(io) - watch_started_ns > limit) {
            std.debug.print("X timeout {s}\n", .{watch_path_buf[0..watch_path_len]});
            std.process.exit(exit_timeout); // still holding the lock: no verdict follows
        }
        watch_release();
    }
}

fn watch_begin(io: std.Io, path: []const u8) void {
    const n = @min(path.len, watch_path_buf.len);
    watch_acquire();
    defer watch_release();
    @memcpy(watch_path_buf[0..n], path[0..n]);
    watch_path_len = n;
    watch_started_ns = @max(1, now_ns(io));
}

fn watch_end() void {
    watch_acquire();
    defer watch_release();
    watch_started_ns = 0;
}

// The classification of a single engine run, derived from the returned error (or
// its absence). Drives both bucketing and the skip-reason split.
const ErrClass = enum {
    ok, // ran to completion, no error
    syntax, // lexer/parser rejected it - the source did NOT parse
    compile, // parsed, but the compiler rejected it (a limit or an early error)
    reference, // ReferenceError at runtime
    type_err, // TypeError at runtime
    not_callable, // called a non-callable (a TypeError in JS terms)
    resource, // a runtime resource bound (fuel, stack, object/shape counts)
    resolution, // the module graph could not be linked
    too_large, // source exceeded the engine's 64 KiB cap - could not tokenize
    oom, // out of memory (front-end or runtime; rare)
    other, // anything else (e.g. pending jobs)
};

const class_count = @typeInfo(ErrClass).@"enum".field_names.len;

// Map an engine error to its class. The lexer/parser errors are the "did not
// parse" set; the compiler errors are "parsed but rejected"; the VM errors split
// into the JS error kinds plus runtime resource bounds.
fn class_of(err: ?anyerror) ErrClass {
    const e = err orelse return .ok;
    return switch (e) {
        error.UnexpectedChar,
        error.UnexpectedToken,
        error.UnexpectedEof,
        error.TooManyTokens,
        error.TooManyArgs,
        error.TooManyElements,
        error.TooManyProperties,
        error.TooManyNodes,
        error.NestingTooDeep,
        error.DynamicImportUnsupported,
        error.ImportMetaUnsupported,
        error.ArgumentsInClassField,
        error.ExportStarUnsupported,
        error.ModuleOnlySyntax,
        error.ModuleSyntaxNested,
        error.DuplicateExport,
        error.DuplicateModuleBinding,
        => .syntax,
        error.TooManyConstants,
        error.TooManyLocals,
        error.TooManyProtos,
        error.TooManyCaptures,
        error.AssignToNonLocal,
        error.AssignToConst,
        error.ReturnOutsideFunction,
        error.YieldOutsideGenerator,
        error.AwaitOutsideAsync,
        error.CodeTooLong,
        error.TooManyAtoms,
        error.AssignToImport,
        error.UnknownExportLocal,
        => .compile,
        error.NoModuleResolver,
        error.ModuleResolution,
        error.UnknownExport,
        error.TooManyModules,
        error.ModuleGraphTooDeep,
        => .resolution,
        error.ReferenceError => .reference,
        error.TypeError => .type_err,
        error.NotCallable => .not_callable,
        error.FuelExhausted,
        error.CallDepthExceeded,
        error.LocalsOverflow,
        error.StackOverflow,
        error.CoroutineRunning,
        error.TooManyObjects,
        error.PropertyCountExceeded,
        error.TooManyShapes,
        error.TooManyJobs,
        error.TooManyReactions,
        => .resource,
        error.SourceTooLarge => .too_large,
        error.OutOfMemory => .oom,
        else => .other,
    };
}

fn class_label(c: ErrClass) []const u8 {
    return switch (c) {
        .ok => "ok",
        .syntax => "syntax",
        .compile => "compile",
        .reference => "ReferenceError",
        .type_err => "TypeError",
        .not_callable => "TypeError(not-callable)",
        .resource => "resource-limit",
        .resolution => "module-resolution",
        .too_large => "source-too-large",
        .oom => "out-of-memory",
        .other => "other",
    };
}

// The JS error-constructor name a negative test matches against, or null when the
// engine error maps to no JS error type. NotCallable is a TypeError in JS.
fn js_type(err: ?anyerror) ?[]const u8 {
    return switch (class_of(err)) {
        .reference => "ReferenceError",
        .type_err, .not_callable => "TypeError",
        .syntax => "SyntaxError",
        else => null,
    };
}

// Whether the engine rejected the source at the parse / early-error phase. True
// for a lexer/parser syntax error, and for the compiler errors that are JS early
// errors (a resource-limit compile error is NOT an early error).
fn is_parse_phase_reject(err: ?anyerror) bool {
    const e = err orelse return false;
    if (class_of(err) == .syntax) return true;
    return switch (e) {
        error.ReturnOutsideFunction,
        error.YieldOutsideGenerator,
        error.AwaitOutsideAsync,
        error.AssignToConst,
        error.AssignToNonLocal,
        error.DynamicImportUnsupported,
        error.ImportMetaUnsupported,
        error.ExportStarUnsupported,
        error.ModuleOnlySyntax,
        error.ModuleSyntaxNested,
        error.DuplicateExport,
        error.DuplicateModuleBinding,
        => true,
        else => false,
    };
}

fn is_module_parse_reject(err: ?anyerror) bool {
    const e = err orelse return false;
    return switch (e) {
        error.UnexpectedChar,
        error.UnexpectedToken,
        error.UnexpectedEof,
        error.TooManyTokens,
        error.TooManyNodes,
        error.NestingTooDeep,
        error.CodeTooLong,
        error.SourceTooLarge,
        error.DynamicImportUnsupported,
        error.ImportMetaUnsupported,
        error.ArgumentsInClassField,
        error.ExportStarUnsupported,
        error.ModuleOnlySyntax,
        error.ModuleSyntaxNested,
        error.DuplicateExport,
        error.DuplicateModuleBinding,
        error.UnknownExportLocal,
        error.AssignToImport,
        error.AssignToConst,
        error.UseBeforeDeclaration,
        error.ReturnOutsideFunction,
        error.YieldOutsideGenerator,
        error.AwaitOutsideAsync,
        error.AssignToNonLocal,
        => true,
        else => false,
    };
}

fn is_resolution_reject(err: ?anyerror) bool {
    const e = err orelse return false;
    return switch (e) {
        error.NoModuleResolver,
        error.ModuleResolution,
        error.UnknownExport,
        error.TooManyModules,
        error.ModuleGraphTooDeep,
        error.SourceTooLarge,
        => true,
        else => false,
    };
}

// The construct buckets for ranking which missing syntax blocks the most body-syntax
// tests. A test is attributed to the construct AT the engine's reported parse-error
// position (ground truth - the exact token Talas choked on), never by scanning for a
// keyword: Talas lexes `new`/`throw`/`try`/bare `class` as IDENTIFIERS (they parse and
// fail only at runtime), so a keyword scan would vacuum the universal
// `throw new Test262Error(...)` idiom into a "new" bucket and hide the real blocker.
// Every bucket below was verified against the live engine to be a genuine PARSE/LEX
// failure (not a runtime failure); `let`/`const`/`new`/`throw`/`try`/bare-`class` were
// verified to PARSE and are therefore absent. `.other` holds the residue (switch,
// do-while, labels, object methods, the comma operator, and unclassified positions).
const SynBucket = enum {
    function_decl,
    block_comment,
    template_literal,
    destructuring,
    spread_rest,
    bitwise_shift,
    exponent,
    nullish_optional,
    leading_dot_number,
    regex,
    getter_setter,
    for_in_of,
    computed_property,
    private_member,
    comma_decl,
    object_method,
    other,
};

const syn_count = @typeInfo(SynBucket).@"enum".field_names.len;

fn syn_label(s: SynBucket) []const u8 {
    return switch (s) {
        .function_decl => "function decl/expr (non-generator)",
        .block_comment => "block comment (/* */)",
        .template_literal => "template literal (backtick)",
        .destructuring => "destructuring binding ([..]/{..})",
        .spread_rest => "spread/rest (...)",
        .bitwise_shift => "bitwise/shift op (& | ^ ~ << >> and =)",
        .exponent => "exponent (** **=)",
        .nullish_optional => "nullish/optional (?? ?. ??= &&= ||=)",
        .leading_dot_number => "leading-dot number (.5)",
        .regex => "regex literal (/.../ and escapes)",
        .getter_setter => "object getter/setter (get/set x())",
        .for_in_of => "for-in / for-of",
        .computed_property => "computed property key ({[k]:..})",
        .private_member => "private class member (#x)",
        .comma_decl => "comma: multi-declarator / elision / trailing",
        .object_method => "object/class method shorthand (m(){})",
        .other => "other (switch/do-while/label/default-param/...)",
    };
}

fn is_ident_byte(b: u8) bool {
    return (b >= 'a' and b <= 'z') or (b >= 'A' and b <= 'Z') or
        (b >= '0' and b <= '9') or b == '_' or b == '$';
}

fn is_space(b: u8) bool {
    return b == ' ' or b == '\t' or b == '\n' or b == '\r';
}

// The index of the last non-space byte strictly before `off`, or null.
fn prev_nonspace(src: []const u8, off: usize) ?usize {
    var i = off;
    while (i > 0) {
        i -= 1;
        if (!is_space(src[i])) return i;
    }
    return null;
}

// The identifier word ending at the last non-space byte before `off` (e.g. the
// keyword preceding the offending token), or "" when there is none.
fn word_before(src: []const u8, off: usize) []const u8 {
    const p = prev_nonspace(src, off) orelse return "";
    if (!is_ident_byte(src[p])) return "";
    var start = p;
    while (start > 0 and is_ident_byte(src[start - 1])) start -= 1;
    return src[start .. p + 1];
}

// The identifier word starting at `off`, or "" when `off` is not an identifier start.
fn word_at(src: []const u8, off: usize) []const u8 {
    if (off >= src.len or !is_ident_byte(src[off])) return "";
    var end = off;
    while (end < src.len and is_ident_byte(src[end])) end += 1;
    return src[off..end];
}

fn eq(a: []const u8, b: []const u8) bool {
    return std.mem.eql(u8, a, b);
}

// Classify the construct at the engine's parse-error byte offset. Each arm reflects
// what Talas actually rejected at that exact spot (the single `<`/`>`/`*`/`&`/etc.
// that errors here is one Talas cannot lex/parse - a valid comparison or multiply
// never reaches this function). `null`/out-of-range positions are `.other`.
fn classify_at(src: []const u8, off_opt: ?usize) SynBucket {
    const off = off_opt orelse return .other;
    if (off >= src.len) return .other;
    const c = src[off];
    const nxt: u8 = if (off + 1 < src.len) src[off + 1] else 0;
    switch (c) {
        '`' => return .template_literal,
        '&', '|', '^', '~', '<', '>' => return .bitwise_shift,
        '*' => return .exponent,
        '?' => return .nullish_optional,
        '#' => return .private_member,
        ',' => return .comma_decl, // a comma only errors where Talas rejects it
        '\\' => return .regex, // a backslash that errors is a regex escape (string escapes parse)
        '/' => return if (nxt == '*') .block_comment else .regex,
        '.' => {
            if (nxt >= '0' and nxt <= '9') return .leading_dot_number;
            if (nxt == '.') return .spread_rest;
            if (prev_nonspace(src, off)) |q| if (src[q] == '?') return .nullish_optional;
            return .other;
        },
        '=' => {
            // The `=` of a logical compound assign (`&&=` / `||=`).
            const q = prev_nonspace(src, off) orelse return .other;
            return if (src[q] == '&' or src[q] == '|') .nullish_optional else .other;
        },
        '[' => {
            // `{[k]:..}` / `,[k]:..` is a computed key; `[a,b]=..` is a pattern.
            const q = prev_nonspace(src, off) orelse return .destructuring;
            return if (src[q] == '{' or src[q] == ',') .computed_property else .destructuring;
        },
        '{' => {
            const w = word_before(src, off);
            if (eq(w, "var") or eq(w, "let") or eq(w, "const")) return .destructuring;
            return .other;
        },
        '(' => {
            // A `(` only errors where a call is not valid - a method shorthand
            // `name(){...}` (or an anonymous `function(`). A valid call never errors.
            const w = word_before(src, off);
            if (eq(w, "function")) return .function_decl;
            if (w.len != 0) return .object_method;
            return .other;
        },
        else => {
            if (is_ident_byte(c)) {
                const w = word_at(src, off);
                if (eq(w, "of") or eq(w, "in")) return .for_in_of;
                const pw = word_before(src, off);
                if (eq(pw, "function")) return .function_decl;
                if (eq(pw, "get") or eq(pw, "set")) return .getter_setter;
            }
            return .other;
        },
    }
}

// ----------------------------------------------------------------------------
// Frontmatter
// ----------------------------------------------------------------------------

const Negative = struct { phase: []const u8, type_name: []const u8 };

// Parsed YAML-ish frontmatter. List/string fields borrow the file buffer, valid
// for the lifetime of one test's processing.
const Meta = struct {
    raw: bool = false,
    module: bool = false,
    async_flag: bool = false,
    only_strict: bool = false,
    no_strict: bool = false,
    negative: ?Negative = null,
    includes: std.ArrayList([]const u8) = .empty,
    features: std.ArrayList([]const u8) = .empty,

    fn deinit(self: *Meta, gpa: std.mem.Allocator) void {
        self.includes.deinit(gpa);
        self.features.deinit(gpa);
    }
};

const Frontmatter = struct { start: usize, end: usize, inner: []const u8 };

// Locate the first `/*--- ... ---*/` block. The metadata is always the first such
// block; a test body's own block comments (if any) come after it.
fn find_frontmatter(src: []const u8) ?Frontmatter {
    const open = std.mem.indexOf(u8, src, "/*---") orelse return null;
    const rest = src[open + 5 ..];
    const close_rel = std.mem.indexOf(u8, rest, "---*/") orelse return null;
    const inner = rest[0..close_rel];
    const end = open + 5 + close_rel + 5;
    return .{ .start = open, .end = end, .inner = inner };
}

// The test body with the frontmatter block excised: everything before it (license
// comments, a hashbang, an HTML-open) concatenated with everything after it.
fn strip_frontmatter(gpa: std.mem.Allocator, src: []const u8) ![]u8 {
    const fm = find_frontmatter(src) orelse return gpa.dupe(u8, src);
    const dst = try gpa.alloc(u8, fm.start + (src.len - fm.end));
    @memcpy(dst[0..fm.start], src[0..fm.start]);
    @memcpy(dst[fm.start..], src[fm.end..]);
    return dst;
}

fn trim(s: []const u8) []const u8 {
    return std.mem.trim(u8, s, " \t\r\n");
}

// Split an inline YAML list body (the bytes between `[` and `]`) on commas into the
// destination list, trimming each item and dropping empties.
fn parse_inline_list(
    gpa: std.mem.Allocator,
    list: *std.ArrayList([]const u8),
    body: []const u8,
) !void {
    var it = std.mem.splitScalar(u8, body, ',');
    while (it.next()) |part| {
        const item = trim(part);
        if (item.len != 0) try list.append(gpa, item);
    }
}

const ListTarget = enum { none, flags, includes, features };

// Parse the YAML-ish frontmatter into Meta. Handles inline lists (`key: [a, b]`),
// block lists (`key:` then `  - item`), and the nested `negative:` mapping. Keys we
// do not consume (esid, description, info, ...) are ignored.
fn parse_meta(gpa: std.mem.Allocator, inner: []const u8) !Meta {
    var meta: Meta = .{};
    errdefer meta.deinit(gpa);
    var target: ListTarget = .none;
    var in_negative = false;
    var neg_phase: []const u8 = "";
    var neg_type: []const u8 = "";

    var lines = std.mem.splitScalar(u8, inner, '\n');
    while (lines.next()) |raw_line| {
        const line = std.mem.trimEnd(u8, raw_line, " \t\r");
        if (line.len == 0) continue;
        const indented = line[0] == ' ' or line[0] == '\t';
        const t = trim(line);

        if (!indented) {
            target = .none;
            in_negative = false;
            if (consume_key(t, "flags:")) |v| {
                try parse_flags(gpa, &meta, v);
                if (!has_bracket(v)) target = .flags;
            } else if (consume_key(t, "includes:")) |v| {
                if (has_bracket(v))
                    try parse_bracketed(gpa, &meta.includes, v)
                else
                    target = .includes;
            } else if (consume_key(t, "features:")) |v| {
                if (has_bracket(v))
                    try parse_bracketed(gpa, &meta.features, v)
                else
                    target = .features;
            } else if (consume_key(t, "negative:")) |_| {
                in_negative = true;
            }
            continue;
        }

        // An indented line: a block-list item, or a negative-mapping field.
        if (in_negative) {
            if (consume_key(t, "phase:")) |v| neg_phase = trim(v);
            if (consume_key(t, "type:")) |v| neg_type = trim(v);
            continue;
        }
        if (std.mem.startsWith(u8, t, "- ")) {
            const item = trim(t[2..]);
            if (item.len == 0) continue;
            switch (target) {
                .flags => try apply_flag(&meta, item),
                .includes => try meta.includes.append(gpa, item),
                .features => try meta.features.append(gpa, item),
                .none => {},
            }
        }
    }

    if (neg_phase.len != 0 and neg_type.len != 0) {
        meta.negative = .{ .phase = neg_phase, .type_name = neg_type };
    }
    return meta;
}

fn consume_key(line: []const u8, key: []const u8) ?[]const u8 {
    if (!std.mem.startsWith(u8, line, key)) return null;
    return trim(line[key.len..]);
}

fn has_bracket(v: []const u8) bool {
    return std.mem.indexOfScalar(u8, v, '[') != null;
}

fn parse_bracketed(
    gpa: std.mem.Allocator,
    list: *std.ArrayList([]const u8),
    v: []const u8,
) !void {
    const open = std.mem.indexOfScalar(u8, v, '[') orelse return;
    const close = std.mem.indexOfScalar(u8, v, ']') orelse v.len;
    if (close <= open + 1) return;
    try parse_inline_list(gpa, list, v[open + 1 .. close]);
}

// Parse the flags value (always inline, e.g. `[onlyStrict, raw]`) into the flag
// bools. A bare `flags:` with block items is handled by apply_flag per item.
fn parse_flags(gpa: std.mem.Allocator, meta: *Meta, v: []const u8) !void {
    if (!has_bracket(v)) return;
    var tmp: std.ArrayList([]const u8) = .empty;
    defer tmp.deinit(gpa);
    try parse_bracketed(gpa, &tmp, v);
    for (tmp.items) |f| try apply_flag(meta, f);
}

fn apply_flag(meta: *Meta, flag: []const u8) !void {
    if (std.mem.eql(u8, flag, "raw")) meta.raw = true;
    if (std.mem.eql(u8, flag, "module")) meta.module = true;
    if (std.mem.eql(u8, flag, "async")) meta.async_flag = true;
    if (std.mem.eql(u8, flag, "onlyStrict")) meta.only_strict = true;
    if (std.mem.eql(u8, flag, "noStrict")) meta.no_strict = true;
}

// ----------------------------------------------------------------------------
// Counters
// ----------------------------------------------------------------------------

// A name -> count tally. Keys are owned by `arena`; the map metadata uses `gpa`.
const Counter = struct {
    map: std.StringHashMapUnmanaged(u64) = .{},

    fn add(
        self: *Counter,
        gpa: std.mem.Allocator,
        arena: std.mem.Allocator,
        key: []const u8,
    ) void {
        const gop = self.map.getOrPut(gpa, key) catch return;
        if (!gop.found_existing) {
            gop.key_ptr.* = arena.dupe(u8, key) catch key;
            gop.value_ptr.* = 0;
        }
        gop.value_ptr.* += 1;
    }
};

const Pair = struct { name: []const u8, count: u64 };

fn pair_gt(_: void, a: Pair, b: Pair) bool {
    return a.count > b.count;
}

// ----------------------------------------------------------------------------
// Stats
// ----------------------------------------------------------------------------

const Stats = struct {
    total: u64 = 0,
    pass_positive: u64 = 0,
    pass_neg_parse: u64 = 0,
    pass_neg_resolution: u64 = 0,
    pass_neg_runtime: u64 = 0,
    fail_positive: u64 = 0,
    fail_neg_parse: u64 = 0,
    fail_neg_resolution: u64 = 0,
    fail_neg_runtime: u64 = 0,
    skip_harness: u64 = 0,
    skip_body_syntax: u64 = 0,
    skip_too_large: u64 = 0,
    skip_compile: u64 = 0,
    skip_async: u64 = 0,
    skip_include: u64 = 0,

    syn: [syn_count]u64 = @splat(0),
    fail_class: [class_count]u64 = @splat(0),

    skip_features: Counter = .{},
    fail_area: Counter = .{},
    fail_features: Counter = .{},

    fn passed(self: *const Stats) u64 {
        return self.pass_positive + self.pass_neg_parse +
            self.pass_neg_resolution + self.pass_neg_runtime;
    }
    fn failed(self: *const Stats) u64 {
        return self.fail_positive + self.fail_neg_parse +
            self.fail_neg_resolution + self.fail_neg_runtime;
    }
    fn skipped(self: *const Stats) u64 {
        return self.skip_harness + self.skip_body_syntax + self.skip_too_large +
            self.skip_compile + self.skip_async + self.skip_include;
    }
};

// ----------------------------------------------------------------------------
// Engine runs
// ----------------------------------------------------------------------------

// The outcome of one engine run: the error (null on success) and, for a lex/parse
// error, the byte offset in `src` the engine reported (ground truth for the
// offending construct). `pos` is null for a non-syntax error or a clean run.
const RunOut = struct { err: ?anyerror, pos: ?usize };

const ModuleFiles = struct {
    io: std.Io,
    arena: std.mem.Allocator,
    test_dir: std.Io.Dir,
    entry_key: []const u8,
    entry_source: []const u8,
    serve_deps: bool,

    fn resolve(
        ctx: *anyopaque,
        spec: []const u8,
        referrer: []const u8,
    ) ?talas.ModuleResolved {
        const self: *ModuleFiles = @ptrCast(@alignCast(ctx));
        if (referrer.len == 0) {
            return .{ .key = self.entry_key, .source = self.entry_source };
        }
        if (!self.serve_deps) return null;
        const key = normalize_key(self.arena, referrer, spec) orelse return null;
        if (std.mem.eql(u8, key, self.entry_key)) {
            return .{ .key = self.entry_key, .source = self.entry_source };
        }
        if (!std.mem.endsWith(u8, key, ".js")) return null;
        const raw = self.test_dir.readFileAlloc(
            self.io,
            key,
            self.arena,
            .limited(file_read_max),
        ) catch return null;
        const src = strip_frontmatter(self.arena, raw) catch return null;
        return .{ .key = key, .source = src };
    }
};

fn normalize_key(arena: std.mem.Allocator, referrer: []const u8, spec: []const u8) ?[]u8 {
    assert(referrer.len > 0);
    if (spec.len == 0) return null;
    if (!std.mem.startsWith(u8, spec, "./") and !std.mem.startsWith(u8, spec, "../")) {
        return null;
    }
    var segments: std.ArrayList([]const u8) = .empty;
    const slash = std.mem.lastIndexOfScalar(u8, referrer, '/');
    if (slash) |end| {
        var base = std.mem.splitScalar(u8, referrer[0..end], '/');
        while (base.next()) |seg| if (seg.len != 0 and !std.mem.eql(u8, seg, ".")) {
            if (std.mem.eql(u8, seg, "..")) return null;
            segments.append(arena, seg) catch return null;
        };
    }
    var parts = std.mem.splitScalar(u8, spec, '/');
    while (parts.next()) |seg| {
        if (seg.len == 0 or std.mem.eql(u8, seg, ".")) continue;
        if (std.mem.eql(u8, seg, "..")) {
            if (segments.items.len == 0) return null;
            segments.items.len -= 1;
            continue;
        }
        segments.append(arena, seg) catch return null;
    }
    var total: usize = if (segments.items.len == 0) 0 else segments.items.len - 1;
    for (segments.items) |seg| total += seg.len;
    if (total == 0 or total > std.fs.max_path_bytes) return null;
    const out_path = arena.alloc(u8, total) catch return null;
    var at: usize = 0;
    for (segments.items, 0..) |seg, i| {
        if (i != 0) {
            out_path[at] = '/';
            at += 1;
        }
        @memcpy(out_path[at .. at + seg.len], seg);
        at += seg.len;
    }
    assert(at == out_path.len);
    return out_path;
}

const ModuleRun = struct { prologue_err: ?anyerror, out: RunOut };

fn run_module_probe(
    gpa: std.mem.Allocator,
    io: std.Io,
    test_dir: std.Io.Dir,
    entry_key: []const u8,
    body: []const u8,
) RunOut {
    var arena = std.heap.ArenaAllocator.init(gpa);
    defer arena.deinit();
    var files: ModuleFiles = .{
        .io = io,
        .arena = arena.allocator(),
        .test_dir = test_dir,
        .entry_key = entry_key,
        .entry_source = body,
        .serve_deps = false,
    };
    var engine = talas.Engine.init(gpa) catch return .{ .err = error.OutOfMemory, .pos = null };
    defer engine.deinit();
    engine.set_heap_bytes_max(heap_cap_bytes);
    engine.set_random_seed(0);
    engine.set_module_resolver(ModuleFiles.resolve, @ptrCast(&files));
    engine.run_module(entry_key) catch |e| {
        const pos = if (class_of(e) == .syntax)
            (if (engine.err_message) |m| error_offset(m, body) else null)
        else
            null;
        return .{ .err = e, .pos = pos };
    };
    return .{ .err = null, .pos = null };
}

fn run_module_full(
    gpa: std.mem.Allocator,
    arena: std.mem.Allocator,
    io: std.Io,
    test_dir: std.Io.Dir,
    entry_key: []const u8,
    body: []const u8,
    prologue: []const u8,
) ModuleRun {
    var engine = talas.Engine.init(gpa) catch return .{
        .prologue_err = error.OutOfMemory,
        .out = .{ .err = error.OutOfMemory, .pos = null },
    };
    defer engine.deinit();
    engine.set_heap_bytes_max(heap_cap_bytes);
    engine.set_random_seed(0); // a conformance run must repeat
    talas.register_std(&engine) catch return .{
        .prologue_err = error.OutOfMemory,
        .out = .{ .err = error.OutOfMemory, .pos = null },
    };
    if (prologue.len != 0) {
        engine.run_script(prologue) catch |e| return .{
            .prologue_err = e,
            .out = .{ .err = e, .pos = null },
        };
    }
    var files: ModuleFiles = .{
        .io = io,
        .arena = arena,
        .test_dir = test_dir,
        .entry_key = entry_key,
        .entry_source = body,
        .serve_deps = true,
    };
    engine.set_module_resolver(ModuleFiles.resolve, @ptrCast(&files));
    engine.run_module(entry_key) catch |e| {
        const pos = if (class_of(e) == .syntax)
            (if (engine.err_message) |m| error_offset(m, body) else null)
        else
            null;
        return .{ .prologue_err = null, .out = .{ .err = e, .pos = pos } };
    };
    return .{ .prologue_err = null, .out = .{ .err = null, .pos = null } };
}

// Run one source on a FRESH engine (a clean global env per test). `with_std` installs
// the default host bundle (console, Math, the intrinsic prototypes); the body-alone
// parse probe runs without it, since only the parse signal is needed there.
fn run_src(gpa: std.mem.Allocator, src: []const u8, with_std: bool) RunOut {
    var engine = talas.Engine.init(gpa) catch return .{ .err = error.OutOfMemory, .pos = null };
    defer engine.deinit();
    engine.set_heap_bytes_max(heap_cap_bytes);
    engine.set_random_seed(0); // a conformance run must repeat
    if (with_std) talas.register_std(&engine) catch
        return .{ .err = error.OutOfMemory, .pos = null };
    engine.run_script(src) catch |e| {
        const pos = if (class_of(e) == .syntax)
            (if (engine.err_message) |m| error_offset(m, src) else null)
        else
            null;
        return .{ .err = e, .pos = pos };
    };
    return .{ .err = null, .pos = null };
}

// Recover the byte offset from the engine's "<what> at line L, column C" lex/parse
// message (the engine counts columns in bytes), so the construct AT the failure can
// be classified from ground truth. Returns null if the message lacks a position.
fn error_offset(msg: []const u8, src: []const u8) ?usize {
    const li = std.mem.indexOf(u8, msg, "line ") orelse return null;
    const ci = std.mem.indexOf(u8, msg, "column ") orelse return null;
    const line = parse_uint(msg[li + 5 ..]) orelse return null;
    const col = parse_uint(msg[ci + 7 ..]) orelse return null;
    if (line == 0 or col == 0) return null;
    var l: u32 = 1;
    var i: usize = 0;
    while (l < line and i < src.len) : (i += 1) {
        if (src[i] == '\n') l += 1;
    }
    var c: u32 = 1;
    while (c < col and i < src.len and src[i] != '\n') : (i += 1) c += 1;
    return i;
}

fn parse_uint(s: []const u8) ?u32 {
    var i: usize = 0;
    while (i < s.len and (s[i] == ' ' or s[i] == '\t')) i += 1;
    const start = i;
    var v: u32 = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {
        v = v *| 10 +| (s[i] - '0');
    }
    return if (i == start) null else v;
}

// ----------------------------------------------------------------------------
// Harness cache + assembly
// ----------------------------------------------------------------------------

const Harness = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    dir: std.Io.Dir,
    cache: std.StringHashMapUnmanaged([]const u8) = .{},
    assert_js: []const u8 = "",
    sta_js: []const u8 = "",

    // Read an include file from harness/ (frontmatter-stripped), caching the result.
    // Returns null if the file cannot be read.
    fn include(self: *Harness, name: []const u8) ?[]const u8 {
        if (self.cache.get(name)) |c| return c;
        const bytes = self.dir.readFileAlloc(self.io, name, self.gpa, .limited(file_read_max)) catch
            return null;
        defer self.gpa.free(bytes);
        const stripped = strip_frontmatter(self.gpa, bytes) catch return null;
        const key = self.gpa.dupe(u8, name) catch {
            self.gpa.free(stripped);
            return null;
        };
        self.cache.put(self.gpa, key, stripped) catch {
            self.gpa.free(stripped);
            self.gpa.free(key);
            return null;
        };
        return stripped;
    }
};

// Assemble the full non-raw source: the prologue (assert.js + sta.js), then each
// `includes:` file, then the body - each frontmatter-stripped, in the source order.
// A missing include is surfaced (not silently dropped): running a test without a
// required helper would mis-bucket it, so the caller skips the test instead. Caller
// frees on success.
fn assemble_full(
    gpa: std.mem.Allocator,
    harness: *Harness,
    meta: *const Meta,
    body: []const u8,
) !?[]u8 {
    var buf: std.ArrayList(u8) = .empty;
    errdefer buf.deinit(gpa);
    try buf.appendSlice(gpa, harness.assert_js);
    try buf.append(gpa, '\n');
    try buf.appendSlice(gpa, harness.sta_js);
    try buf.append(gpa, '\n');
    for (meta.includes.items) |inc| {
        const text = harness.include(inc) orelse {
            buf.deinit(gpa);
            return null; // a required helper could not be read - skip the test
        };
        try buf.appendSlice(gpa, text);
        try buf.append(gpa, '\n');
    }
    try buf.appendSlice(gpa, body);
    return try buf.toOwnedSlice(gpa);
}

// ----------------------------------------------------------------------------
// Per-test processing
// ----------------------------------------------------------------------------

const Ctx = struct {
    gpa: std.mem.Allocator,
    io: std.Io,
    arena: std.mem.Allocator, // owns Counter keys for the whole run
    test_dir: std.Io.Dir,
    harness: *Harness,
    stats: *Stats,
};

// The mutually-exclusive skip reason for a non-parsing test, decided from the
// body-alone probe: its own syntax (body_syntax), the prologue (harness), or size.
// A body-syntax skip is attributed to a construct by the ENGINE's reported error
// position (body.pos), so the ranking reflects what Talas actually could not parse.
fn record_skip_for_body(ctx: *Ctx, body: []const u8, probe: RunOut, meta: *const Meta) void {
    switch (class_of(probe.err)) {
        .syntax => {
            ctx.stats.skip_body_syntax += 1;
            ctx.stats.syn[@backingInt(classify_at(body, probe.pos))] += 1;
            for (meta.features.items) |f| ctx.stats.skip_features.add(ctx.gpa, ctx.arena, f);
        },
        .too_large => ctx.stats.skip_too_large += 1,
        // The body parses; only the prepended prologue/includes stop it.
        else => ctx.stats.skip_harness += 1,
    }
}

fn record_fail(ctx: *Ctx, path: []const u8, err: ?anyerror, meta: *const Meta) void {
    ctx.stats.fail_class[@backingInt(class_of(err))] += 1;
    ctx.stats.fail_area.add(ctx.gpa, ctx.arena, area_of(path));
    for (meta.features.items) |f| ctx.stats.fail_features.add(ctx.gpa, ctx.arena, f);
}

fn record_module_syntax_skip(ctx: *Ctx, body: []const u8, probe: RunOut, meta: *const Meta) void {
    if (class_of(probe.err) == .syntax) {
        record_skip_for_body(ctx, body, probe, meta);
        return;
    }
    ctx.stats.skip_body_syntax += 1;
    ctx.stats.syn[@backingInt(SynBucket.other)] += 1;
    for (meta.features.items) |f| ctx.stats.skip_features.add(ctx.gpa, ctx.arena, f);
}

fn module_entry_too_large(ctx: *Ctx, body: []const u8, probe: RunOut, meta: *const Meta) bool {
    if (class_of(probe.err) != .too_large) return false;
    record_skip_for_body(ctx, body, probe, meta);
    return true;
}

fn record_module_prologue_skip(ctx: *Ctx, r: ModuleRun) bool {
    assert(r.prologue_err != null);
    assert(r.out.err != null);
    switch (class_of(r.out.err)) {
        .syntax => {
            ctx.stats.skip_harness += 1;
            return true;
        },
        .compile => {
            ctx.stats.skip_compile += 1;
            return true;
        },
        .too_large => {
            ctx.stats.skip_too_large += 1;
            return true;
        },
        else => return false,
    }
}

fn classify_module_resolution(
    ctx: *Ctx,
    path: []const u8,
    body: []const u8,
    meta: *const Meta,
    r: RunOut,
    probe: RunOut,
) void {
    assert(path.len > 0);
    assert(meta.negative != null);
    switch (class_of(r.err)) {
        .syntax => {
            record_module_syntax_skip(ctx, body, probe, meta);
            return;
        },
        .too_large => if (module_entry_too_large(ctx, body, probe, meta)) return,
        else => {},
    }
    if (is_resolution_reject(r.err)) {
        ctx.stats.pass_neg_resolution += 1;
    } else {
        ctx.stats.fail_neg_resolution += 1;
        record_fail(ctx, path, r.err, meta);
    }
}

fn classify_module_runtime(
    ctx: *Ctx,
    path: []const u8,
    body: []const u8,
    meta: *const Meta,
    r: RunOut,
    probe: RunOut,
    type_name: []const u8,
) void {
    assert(path.len > 0);
    assert(type_name.len > 0);
    switch (class_of(r.err)) {
        .syntax => {
            record_module_syntax_skip(ctx, body, probe, meta);
            return;
        },
        .too_large => if (module_entry_too_large(ctx, body, probe, meta)) return,
        else => {},
    }
    const got = js_type(r.err);
    if (got != null and std.mem.eql(u8, got.?, type_name)) {
        ctx.stats.pass_neg_runtime += 1;
    } else {
        ctx.stats.fail_neg_runtime += 1;
        record_fail(ctx, path, r.err, meta);
    }
}

fn classify_module_positive(
    ctx: *Ctx,
    path: []const u8,
    body: []const u8,
    meta: *const Meta,
    r: RunOut,
    probe: RunOut,
) void {
    assert(path.len > 0);
    assert(meta.negative == null);
    switch (class_of(r.err)) {
        .ok => ctx.stats.pass_positive += 1,
        .syntax => record_module_syntax_skip(ctx, body, probe, meta),
        .too_large => {
            if (!module_entry_too_large(ctx, body, probe, meta)) {
                ctx.stats.skip_too_large += 1;
            }
        },
        .compile => ctx.stats.skip_compile += 1,
        else => {
            ctx.stats.fail_positive += 1;
            record_fail(ctx, path, r.err, meta);
        },
    }
}

// The first two path components (e.g. "built-ins/Object", "language/expressions") -
// the area a runtime failure lives in.
fn area_of(path: []const u8) []const u8 {
    var slashes: u32 = 0;
    var i: usize = 0;
    while (i < path.len) : (i += 1) {
        if (path[i] == '/' or path[i] == '\\') {
            slashes += 1;
            if (slashes == 2) return path[0..i];
        }
    }
    return path;
}

// Classify one test into exactly one bucket, updating stats.
fn process_test(ctx: *Ctx, path: []const u8, src: []const u8) !void {
    ctx.stats.total += 1;

    const fm = find_frontmatter(src);
    var meta: Meta = if (fm) |f| try parse_meta(ctx.gpa, f.inner) else .{};
    defer meta.deinit(ctx.gpa);

    if (meta.async_flag) {
        ctx.stats.skip_async += 1;
        return;
    }
    if (meta.module) return process_module_test(ctx, path, src, &meta);

    const body = try strip_frontmatter(ctx.gpa, src);
    defer ctx.gpa.free(body);

    if (meta.raw) {
        // Harness-free: one run, real execution (host stdlib installed).
        const r = run_src(ctx.gpa, body, true);
        return classify_outcome(ctx, path, body, &meta, r, r);
    }

    // Non-raw: probe the body alone (no harness) to learn whether its own syntax
    // parses, then run the full assembled source as the real outcome.
    const probe = run_src(ctx.gpa, body, false);
    const full = (try assemble_full(ctx.gpa, ctx.harness, &meta, body)) orelse {
        ctx.stats.skip_include += 1; // a required helper could not be read
        return;
    };
    defer ctx.gpa.free(full);
    const r = run_src(ctx.gpa, full, true);
    return classify_outcome(ctx, path, body, &meta, r, probe);
}

fn process_module_test(ctx: *Ctx, path: []const u8, src: []const u8, meta: *const Meta) !void {
    var test_arena = std.heap.ArenaAllocator.init(ctx.gpa);
    defer test_arena.deinit();
    const arena = test_arena.allocator();
    const entry_key = try arena.dupe(u8, path);
    const body = try strip_frontmatter(arena, src);
    const probe = run_module_probe(ctx.gpa, ctx.io, ctx.test_dir, entry_key, body);

    if (meta.negative) |neg| {
        if (std.mem.eql(u8, neg.phase, "parse")) {
            if (is_module_parse_reject(probe.err)) {
                ctx.stats.pass_neg_parse += 1;
            } else {
                ctx.stats.fail_neg_parse += 1;
                record_fail(ctx, path, probe.err, meta);
            }
            return;
        }
    }

    var prologue: []const u8 = "";
    if (!meta.raw) {
        prologue = (try assemble_full(ctx.gpa, ctx.harness, meta, "")) orelse {
            ctx.stats.skip_include += 1;
            return;
        };
    }
    defer if (!meta.raw) ctx.gpa.free(prologue);

    const r = run_module_full(ctx.gpa, arena, ctx.io, ctx.test_dir, entry_key, body, prologue);
    if (r.prologue_err != null and record_module_prologue_skip(ctx, r)) return;

    if (meta.negative) |neg| {
        if (std.mem.eql(u8, neg.phase, "resolution")) {
            classify_module_resolution(ctx, path, body, meta, r.out, probe);
            return;
        }
        classify_module_runtime(ctx, path, body, meta, r.out, probe, neg.type_name);
        return;
    }
    classify_module_positive(ctx, path, body, meta, r.out, probe);
}

// Bucket a test from its primary run (the full/raw source) and its body-alone probe.
fn classify_outcome(
    ctx: *Ctx,
    path: []const u8,
    body: []const u8,
    meta: *const Meta,
    primary: RunOut,
    probe: RunOut,
) void {
    if (meta.negative) |neg| {
        if (std.mem.eql(u8, neg.phase, "parse")) {
            // A parse-phase early error is asserted against the BODY alone (the
            // prologue is valid and is not where the early error lives). A miss means
            // Talas accepted source it should have rejected (under-rejection), so it
            // is attributed to the FAILED rankings by area/feature.
            if (is_parse_phase_reject(probe.err)) {
                ctx.stats.pass_neg_parse += 1;
            } else {
                ctx.stats.fail_neg_parse += 1;
                record_fail(ctx, path, probe.err, meta);
            }
            return;
        }
        // runtime / resolution phase: the source must actually REACH runtime and
        // throw the declared type. A parse/too-large failure never reached runtime
        // (e.g. the prologue did not parse), so it is a skip - never a pass, even
        // when the declared type happens to be SyntaxError. LIMITATION: an in-process
        // run cannot prove the thrown type came from the test BODY rather than the
        // prologue/includes; this is moot while the prologue does not parse (no
        // negative-runtime test reaches runtime), but if the prologue parses a
        // prologue-thrown error of the declared type could masquerade as a body pass.
        switch (class_of(primary.err)) {
            .syntax, .too_large => record_skip_for_body(ctx, body, probe, meta),
            else => {
                const got = js_type(primary.err);
                if (got != null and std.mem.eql(u8, got.?, neg.type_name)) {
                    ctx.stats.pass_neg_runtime += 1;
                } else {
                    ctx.stats.fail_neg_runtime += 1;
                    record_fail(ctx, path, primary.err, meta);
                }
            },
        }
        return;
    }

    // A positive test.
    switch (class_of(primary.err)) {
        .ok => ctx.stats.pass_positive += 1,
        .syntax, .too_large => record_skip_for_body(ctx, body, probe, meta),
        .compile => ctx.stats.skip_compile += 1,
        else => {
            ctx.stats.fail_positive += 1;
            record_fail(ctx, path, primary.err, meta);
        },
    }
}

// ----------------------------------------------------------------------------
// Output
// ----------------------------------------------------------------------------

fn out(io: std.Io, comptime fmt: []const u8, args: anytype) void {
    var buf: [1024]u8 = undefined;
    const s = std.fmt.bufPrint(&buf, fmt, args) catch return;
    std.Io.File.stdout().writeStreamingAll(io, s) catch {};
}

fn pct(num: u64, den: u64) f64 {
    if (den == 0) return 0;
    return @as(f64, @floatFromInt(num)) * 100.0 / @as(f64, @floatFromInt(den));
}

// Print the top-N entries of a counter, descending by count.
fn print_top(io: std.Io, gpa: std.mem.Allocator, counter: *const Counter, n: usize) void {
    var list: std.ArrayList(Pair) = .empty;
    defer list.deinit(gpa);
    var it = counter.map.iterator();
    while (it.next()) |e| {
        list.append(gpa, .{ .name = e.key_ptr.*, .count = e.value_ptr.* }) catch return;
    }
    std.mem.sort(Pair, list.items, {}, pair_gt);
    const lim = @min(n, list.items.len);
    for (list.items[0..lim]) |p| out(io, "  {d:>7}  {s}\n", .{ p.count, p.name });
    if (list.items.len == 0) out(io, "  (none)\n", .{});
}

fn report(io: std.Io, gpa: std.mem.Allocator, st: *const Stats, harness_parses: bool) void {
    const parseable = st.passed() + st.failed();
    out(io, "\n", .{});
    out(io, "================ test262 scoreboard ================\n", .{});
    const backend = if (build_options.register_vm) "register VM (default)" else "stack VM";
    out(io, "backend         : {s}\n", .{backend});
    out(io, "tests counted   : {d}\n", .{st.total});
    out(io, "\n", .{});
    out(io, "PASSED          : {d:>7}\n", .{st.passed()});
    out(io, "  positive      : {d:>7}\n", .{st.pass_positive});
    out(io, "  negative-parse: {d:>7}   (Talas rejected the body)\n", .{st.pass_neg_parse});
    out(io, "  negative-resol: {d:>7}\n", .{st.pass_neg_resolution});
    out(io, "  negative-rtime: {d:>7}\n", .{st.pass_neg_runtime});
    out(io, "FAILED          : {d:>7}   (parsed, but wrong runtime behavior)\n", .{st.failed()});
    out(io, "  positive      : {d:>7}\n", .{st.fail_positive});
    out(io, "  negative-parse: {d:>7}   (no early error fired)\n", .{st.fail_neg_parse});
    out(io, "  negative-resol: {d:>7}\n", .{st.fail_neg_resolution});
    out(io, "  negative-rtime: {d:>7}\n", .{st.fail_neg_runtime});
    out(io, "SKIPPED         : {d:>7}   (not counted in the rate)\n", .{st.skipped()});
    out(io, "  harness-block : {d:>7}   (prologue does not parse)\n", .{st.skip_harness});
    out(io, "  body-syntax   : {d:>7}   (test's own syntax unsupported)\n", .{st.skip_body_syntax});
    out(io, "  compile-limit : {d:>7}\n", .{st.skip_compile});
    out(io, "  source-too-big: {d:>7}\n", .{st.skip_too_large});
    out(io, "  async mode    : {d:>7}\n", .{st.skip_async});
    out(io, "  include-missing:{d:>7}\n", .{st.skip_include});
    out(io, "\n", .{});
    out(io, "pass-rate       : {d:.2}%  ({d} / {d} parseable+runnable)\n", .{
        pct(st.passed(), parseable), st.passed(), parseable,
    });
    // The nominal rate is dominated by negative-parse passes, which only require
    // Talas to reject the body's SYNTAX (which it does for any unsupported construct,
    // not necessarily the early error under test) - so it is not a credible
    // conformance signal. The credible rate counts positive, negative-resolution,
    // and negative-runtime tests, where a pass means real semantics ran correctly.
    const cred_pass = st.pass_positive + st.pass_neg_resolution + st.pass_neg_runtime;
    const cred_den = st.pass_positive + st.fail_positive +
        st.pass_neg_resolution + st.fail_neg_resolution +
        st.pass_neg_runtime + st.fail_neg_runtime;
    out(io, "credible rate   : {d:.2}%  ({d} / {d}, excludes negative-parse)\n", .{
        pct(cred_pass, cred_den), cred_pass, cred_den,
    });
    out(io, "prologue parses : {s}\n", .{if (harness_parses) "YES" else "NO  (the #1 unblock)"});

    out(io, "\n---- SKIPPED body-syntax, ranked by missing construct (primary) ----\n", .{});
    var syn_pairs: [syn_count]Pair = undefined;
    for (0..syn_count) |i| {
        syn_pairs[i] = .{ .name = syn_label(@fromBackingInt(@intCast(i))), .count = st.syn[i] };
    }
    std.mem.sort(Pair, &syn_pairs, {}, pair_gt);
    for (syn_pairs) |p| if (p.count != 0) out(io, "  {d:>7}  {s}\n", .{ p.count, p.name });

    out(io, "\n---- SKIPPED body-syntax, ranked by declared feature ----\n", .{});
    print_top(io, gpa, &st.skip_features, 15);

    out(io, "\n---- FAILED, ranked by test-tree area ----\n", .{});
    print_top(io, gpa, &st.fail_area, 15);

    out(io, "\n---- FAILED, ranked by error class ----\n", .{});
    var cls_pairs: [class_count]Pair = undefined;
    for (0..class_count) |i| {
        cls_pairs[i] = .{ .name = class_label(@fromBackingInt(@intCast(i))), .count = st.fail_class[i] };
    }
    std.mem.sort(Pair, &cls_pairs, {}, pair_gt);
    for (cls_pairs) |p| if (p.count != 0) out(io, "  {d:>7}  {s}\n", .{ p.count, p.name });

    out(io, "\n---- FAILED, ranked by declared feature ----\n", .{});
    print_top(io, gpa, &st.fail_features, 15);
    out(io, "====================================================\n", .{});
}

// ----------------------------------------------------------------------------
// Walk + main
// ----------------------------------------------------------------------------

fn is_test_file(name: []const u8) bool {
    if (!std.mem.endsWith(u8, name, ".js")) return false;
    if (std.mem.indexOf(u8, name, "_FIXTURE") != null) return false;
    return true;
}

fn usage(io: std.Io) noreturn {
    out(io, "usage: test262 ROOT [--shard I/N] [--resume-after PATH] [--mem-cap-mb N] [--timeout-s N]\n", .{});
    std.process.exit(2);
}

pub fn main(init: std.process.Init) !void {
    const io = init.io;
    const gpa = init.gpa;

    var key_arena = std.heap.ArenaAllocator.init(gpa);
    defer key_arena.deinit();
    const ka = key_arena.allocator();

    // The test262 root is given as argv[1]; there is NO hardcoded default (a tracked
    // file must disclose no local path). argv[0] is the program name.
    // Options after the root: --shard I/N runs every Nth test from the Ith (run N
    // processes for N-way parallelism), --resume-after PATH skips through PATH (the
    // driver restarts a shard after a timeout this way), --mem-cap-mb and --timeout-s.
    var root: []const u8 = "";
    var shard_i: u64 = 0;
    var shard_n: u64 = 1;
    var resume_after: ?[]const u8 = null;
    var mem_cap_mb: u64 = mem_cap_default_mb;
    var timeout_s: u64 = timeout_default_s;
    {
        var it = init.minimal.args.iterateAllocator(gpa) catch return error.OutOfMemory;
        defer it.deinit();
        _ = it.next();
        if (it.next()) |a| root = try ka.dupe(u8, a);
        while (it.next()) |flag| {
            const v = it.next() orelse usage(io);
            if (std.mem.eql(u8, flag, "--shard")) {
                const slash = std.mem.indexOfScalar(u8, v, '/') orelse usage(io);
                shard_i = std.fmt.parseInt(u64, v[0..slash], 10) catch usage(io);
                shard_n = std.fmt.parseInt(u64, v[slash + 1 ..], 10) catch usage(io);
                if (shard_n == 0 or shard_i >= shard_n) usage(io);
            } else if (std.mem.eql(u8, flag, "--resume-after")) {
                resume_after = try ka.dupe(u8, v);
            } else if (std.mem.eql(u8, flag, "--mem-cap-mb")) {
                mem_cap_mb = std.fmt.parseInt(u64, v, 10) catch usage(io);
            } else if (std.mem.eql(u8, flag, "--timeout-s")) {
                timeout_s = std.fmt.parseInt(u64, v, 10) catch usage(io);
            } else usage(io);
        }
    }
    if (root.len == 0) usage(io);

    var path_buf: [std.fs.max_path_bytes]u8 = undefined;
    const test_path = std.fmt.bufPrint(&path_buf, "{s}/test", .{root}) catch
        return error.NameTooLong;
    var test_dir = std.Io.Dir.openDirAbsolute(io, test_path, .{ .iterate = true }) catch {
        out(io, "test262: cannot open {s}\n", .{test_path});
        std.process.exit(1);
    };
    defer test_dir.close(io);

    var harness_buf: [std.fs.max_path_bytes]u8 = undefined;
    const harness_path = std.fmt.bufPrint(&harness_buf, "{s}/harness", .{root}) catch
        return error.NameTooLong;
    var harness_dir = std.Io.Dir.openDirAbsolute(io, harness_path, .{}) catch {
        out(io, "test262: cannot open {s}\n", .{harness_path});
        std.process.exit(1);
    };
    defer harness_dir.close(io);

    var harness: Harness = .{ .gpa = gpa, .io = io, .dir = harness_dir };
    harness.assert_js = harness.include("assert.js") orelse {
        out(io, "test262: cannot read harness/assert.js\n", .{});
        std.process.exit(1);
    };
    harness.sta_js = harness.include("sta.js") orelse {
        out(io, "test262: cannot read harness/sta.js\n", .{});
        std.process.exit(1);
    };

    // One-time self-check: does the standard prologue parse on Talas at all?
    var prologue: std.ArrayList(u8) = .empty;
    defer prologue.deinit(gpa);
    try prologue.appendSlice(gpa, harness.assert_js);
    try prologue.append(gpa, '\n');
    try prologue.appendSlice(gpa, harness.sta_js);
    const prologue_err = run_src(gpa, prologue.items, true).err;
    const harness_parses = class_of(prologue_err) != .syntax;

    out(io, "test262: root={s}\n", .{root});
    out(io, "test262: prologue self-check -> {s}\n", .{class_label(class_of(prologue_err))});

    var cap: CapAllocator = .{ .child = gpa, .cap = mem_cap_mb * 1024 * 1024 };
    const watcher = try std.Thread.spawn(.{}, watchdog, .{ io, timeout_s });
    watcher.detach();

    var stats: Stats = .{};
    var ctx: Ctx = .{
        .gpa = cap.allocator(),
        .io = io,
        .arena = ka,
        .test_dir = test_dir,
        .harness = &harness,
        .stats = &stats,
    };

    var walker = try test_dir.walk(gpa);
    defer walker.deinit();
    var seen: u64 = 0;
    var walked: u64 = 0;
    while (try walker.next(io)) |entry| {
        if (entry.kind != .file) continue;
        if (!is_test_file(entry.basename)) continue;
        assert(seen < test_walk_max);
        const index = walked;
        walked += 1;
        if (index % shard_n != shard_i) continue;
        if (resume_after) |r| {
            if (std.mem.eql(u8, r, entry.path)) resume_after = null;
            continue;
        }
        const src = entry.dir.readFileAlloc(io, entry.basename, gpa, .limited(file_read_max)) catch
            continue;
        defer gpa.free(src);
        // Named before it runs, so a process that dies inside a test still says which.
        std.debug.print("R {s}\n", .{entry.path});
        const p0 = stats.passed();
        const f0 = stats.failed();
        cap.hit = false;
        watch_begin(io, entry.path);
        // The runner's own bookkeeping refused by the cap: the test is a FAIL.
        process_test(&ctx, entry.path, src) catch {
            stats.fail_positive += 1;
        };
        watch_end();
        const v: u8 = if (stats.passed() != p0) 'P' else if (stats.failed() != f0) 'F' else 'S';
        if (cap.hit) std.debug.print("C oom {s}\n", .{entry.path});
        std.debug.print("T {c} {s}\n", .{ v, entry.path });
        seen += 1;
        if (seen % 4000 == 0) std.debug.print("test262: {d} tests...\n", .{seen});
    }

    if (resume_after) |r| {
        // A resume point the walk never reached would silently skip the whole shard.
        std.debug.print("test262: --resume-after {s}: no such test in this shard\n", .{r});
        std.process.exit(exit_resume_missing);
    }
    report(io, gpa, &stats, harness_parses);
    std.process.exit(0);
}
