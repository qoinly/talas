//! Single-pass AST -> bytecode. Locals resolve to slots at compile time, so the
//! VM never hashes a script variable. The tree walk is depth-capped recursion,
//! one shot per run; the resulting execution is recursion-free.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const limits = @import("limits.zig");
const atom = @import("atom.zig");
const module = @import("module.zig");

pub const Error = error{
    TooManyConstants,
    TooManyLocals,
    TooManyProtos,
    TooManyCaptures,
    AssignToNonLocal,
    AssignToConst,
    // Module compiles: an imported binding is read-only, everywhere -
    // including through a capture chain.
    AssignToImport,
    // `export { ghost }` of a name no module-scope declaration binds.
    UnknownExportLocal,
    // The module pre-pass re-checks the cross-statement name space the
    // parser cannot see (its duplicate scans are per-statement).
    DuplicateModuleBinding,
    DuplicateExport,
    ReturnOutsideFunction,
    YieldOutsideGenerator,
    AwaitOutsideAsync,
    // A `break` with no enclosing loop or switch to exit.
    IllegalBreak,
    // A `continue` with no enclosing loop to jump to.
    IllegalContinue,
    // A `yield`/`await` inside a try region, which the handler model does not span.
    TryAcrossYield,
    // A read of a `let`/`const` binding textually before its declaration in
    // the same scope (the compile-time face of the spec's TDZ).
    UseBeforeDeclaration,
    // A node the parser builds but the compiler has no codegen for (a try with a finally
    // clause, or a try with no catch); compiling one is a clean error.
    Unimplemented,
    CodeTooLong,
    NestingTooDeep,
    TooManyAtoms,
    OutOfMemory,
};

// A small arena-backed set of names (compared by bytes), for the boxing pre-pass below.
const NameSet = struct {
    items: std.ArrayList([]const u8) = .empty,

    fn has(self: *const NameSet, name: []const u8) bool {
        for (self.items.items) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    fn add(self: *NameSet, arena: std.mem.Allocator, name: []const u8) Error!void {
        if (self.has(name)) return;
        try self.items.append(arena, name);
    }
};

const LabeledJump = struct { name: []const u8, index: u32 };
// break_level: the breakable-region count (break_depth) where the label stands; the loop or
// statement it labels sits one level deeper.
const LabelRegion = struct {
    name: []const u8,
    is_loop: bool,
    switch_depth: u32,
    try_depth: u32,
    break_level: u32,
};

// An enclosing for-of whose iterator a break/continue/return leaving it must close: its opened
// source, its breakable-region level (break_depth inside it) and the try depth at its entry.
const Closer = struct { state: *const ast.Expr, level: u32, try_depth: u32 };

// The capture-and-assign pre-pass. For one function it answers: which of the function's own
// locals are BOTH captured by a nested function AND assigned somewhere (its own body or a
// nested closure)? Such a local needs a shared heap cell so the declaring frame and every
// closure see one mutable binding; a captured-but-never-assigned local stays a by-value
// snapshot (the fast path). Shadowing is tracked at function granularity (var scoping): a name
// a nested function redeclares does not reach this function. Both backends call analyze_boxed,
// so they box identically.
const BoxScan = struct {
    arena: std.mem.Allocator,
    own: NameSet = .{}, // this function's own local names (params + hoisted var/fn/catch)
    captured: NameSet = .{}, // own names referenced inside a nested function
    assigned: NameSet = .{}, // own names assigned (=, ++/--) in this function or a nested one
    // Own names referenced anywhere inside a nested function DECLARATION's subtree. A hoisted
    // declaration's closure is built at function entry, before any same-scope binding has run
    // its initializer (or a sibling its hoist write), so a by-value capture would freeze
    // undefined forever - these need a cell born at entry that every later write goes through.
    // The per-function analogue of analyze_captured's module rule.
    hoist_shared: NameSet = .{},
    forward_shared: NameSet = .{},
    // Names shadowed by the nested functions currently on the walk path (var scoping), and
    // whether the walk is inside at least one nested function. Both are saved/restored across a
    // nested-function descent (enter_nested). in_decl additionally marks a descent that passed
    // through a function DECLARATION (sticky: anything nested deeper builds at hoist time too,
    // transitively through the declaration's own closure).
    shadow: NameSet = .{},
    in_nested: bool = false,
    in_decl: bool = false,
    // A declaration's initializer is a write too, and a by-value capture only sees it when the
    // closure is made after it ran - for good. So the walk tracks, in source order: the own
    // names whose initializer has run (`initialized`), and those whose initializer a closure can
    // miss (`late_init`): captured before it ran (a closure inside its own initializer, a
    // recursive `var g = function () { g() }`), run inside a loop (a later iteration rewrites
    // what an earlier closure holds), or run twice. A captured name in late_init is boxed.
    initialized: NameSet = .{},
    early_captured: NameSet = .{},
    late_init: NameSet = .{},
    loop_depth: u32 = 0,
    // How many scoped blocks (or statement bodies) deep the walk is: 0 at the function body's
    // own level, where a let/const is the function's binding for the whole body.
    level: u32 = 0,

    fn on_ref(self: *BoxScan, name: []const u8) Error!void {
        if (self.in_nested and self.own.has(name) and !self.shadow.has(name)) {
            try self.captured.add(self.arena, name);
            if (self.in_decl) try self.hoist_shared.add(self.arena, name);
            if (!self.initialized.has(name)) try self.early_captured.add(self.arena, name);
        }
    }

    // The initializer of the own declaration `decl` has just run (in this function's body, in
    // source order). A function-level let/const a closure captured before this line (`const
    // a = () => b(); const b = ...`) is hoist-shared: its cell is born at entry, so the earlier
    // closure binds the cell this line then writes through.
    fn on_init(self: *BoxScan, decl: ast.Stmt.VarDecl) Error!void {
        const name = decl.name;
        if (self.in_nested or !self.own.has(name)) return;
        const late = self.loop_depth > 0 or self.initialized.has(name) or self.early_captured.has(name);
        if (late) try self.late_init.add(self.arena, name);
        if (!decl.is_var and self.early_captured.has(name) and self.level == 0 and self.loop_depth == 0) {
            try self.hoist_shared.add(self.arena, name);
            try self.forward_shared.add(self.arena, name);
        }
        try self.initialized.add(self.arena, name);
    }

    fn walk_level(self: *BoxScan, stmts: []const ast.Stmt, d: u32) Error!void {
        self.level += 1;
        defer self.level -= 1;
        try self.walk_stmts(stmts, d);
    }

    fn walk_level_stmt(self: *BoxScan, stmt: ast.Stmt, d: u32) Error!void {
        self.level += 1;
        defer self.level -= 1;
        try self.walk_stmt(stmt, d);
    }

    fn walk_loop_stmt(self: *BoxScan, stmt: ast.Stmt, d: u32) Error!void {
        self.loop_depth += 1;
        defer self.loop_depth -= 1;
        try self.walk_stmt(stmt, d);
    }

    fn walk_loop_expr(self: *BoxScan, expr: *const ast.Expr, d: u32) Error!void {
        self.loop_depth += 1;
        defer self.loop_depth -= 1;
        try self.walk_expr(expr, d);
    }

    fn on_assign(self: *BoxScan, name: []const u8) Error!void {
        if (!self.own.has(name) or self.shadow.has(name)) return;
        try self.assigned.add(self.arena, name);
        // A write inside a closure also captures the variable (the closure references it).
        if (self.in_nested) try self.captured.add(self.arena, name);
        if (self.in_decl) try self.hoist_shared.add(self.arena, name);
    }

    fn walk_stmts(self: *BoxScan, stmts: []const ast.Stmt, d: u32) Error!void {
        if (d >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |s| try self.walk_stmt(s, d);
    }

    fn walk_stmt(self: *BoxScan, stmt: ast.Stmt, d: u32) Error!void {
        if (d >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            // The initializer is a normal expression; the declaration itself is no reassignment,
            // so an immutable capture made after it stays by-value (see late_init).
            .var_decl => |decl| if (decl.value) |v| {
                try self.walk_expr(v, d + 1);
                try self.on_init(decl);
            },
            .expr => |e| try self.walk_expr(e, d + 1),
            // A lowering wrapper (unscoped) is transparent: its declarations are this level's.
            .block => |b| if (b.scoped) try self.walk_level(b.stmts, d + 1) else try self.walk_stmts(b.stmts, d + 1),
            .while_ => |w| {
                try self.walk_loop_expr(w.cond, d + 1);
                try self.walk_loop_stmt(w.body.*, d + 1);
            },
            .do_while => |dw| {
                try self.walk_loop_stmt(dw.body.*, d + 1);
                try self.walk_loop_expr(dw.cond, d + 1);
            },
            .for_ => |f| {
                if (f.init) |i| try self.walk_stmt(i.*, d + 1); // runs once
                if (f.cond) |c| try self.walk_loop_expr(c, d + 1);
                if (f.update) |u| try self.walk_loop_expr(u, d + 1);
                try self.walk_loop_stmt(f.body.*, d + 1);
            },
            .if_ => |i| {
                try self.walk_expr(i.cond, d + 1);
                try self.walk_level_stmt(i.then.*, d + 1);
                if (i.else_) |e| try self.walk_level_stmt(e.*, d + 1);
            },
            .return_ => |v| if (v) |e| try self.walk_expr(e, d + 1),
            .fn_decl => |func| try self.enter_nested(func.params, func.body, null, true, d + 1),
            .throw_ => |e| try self.walk_expr(e, d + 1),
            .try_ => |t| {
                try self.walk_level(t.block, d + 1);
                if (t.catch_block) |cb| try self.walk_level(cb, d + 1);
                if (t.finally_block) |fb| try self.walk_level(fb, d + 1);
            },
            .switch_ => |sw| {
                try self.walk_expr(sw.disc, d + 1);
                // A case may jump past a declaration's initializer, so one a closure captures
                // must be a live cell (born holding the hole), like a loop's: count it as late.
                self.loop_depth += 1;
                defer self.loop_depth -= 1;
                for (sw.cases) |case| {
                    if (case.test_) |t| try self.walk_expr(t, d + 1);
                    try self.walk_level(case.body, d + 1);
                }
            },
            .label => |l| try self.walk_level_stmt(l.body.*, d + 1),
            .import_decl => {},
            .export_decl => |e| switch (e.*) {
                .decl, .default_decl => |inner| try self.walk_stmt(inner.*, d + 1),
                .default_expr => |expr| try self.walk_expr(expr, d + 1),
                .named, .named_from => {},
            },
            .break_, .continue_ => {},
        }
    }

    fn walk_expr(self: *BoxScan, expr: *const ast.Expr, d: u32) Error!void {
        if (d >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (expr.*) {
            .number, .string, .boolean, .null_, .undefined_, .this_, .new_target => {},
            .ident => |name| try self.on_ref(name),
            .args_rest => |ar| try self.walk_expr(ar.source, d + 1),
            .call_spread => |cs| {
                try self.walk_expr(cs.callee, d + 1);
                try self.walk_expr(cs.array, d + 1);
            },
            .opt_chain => |inner| try self.walk_expr(inner, d + 1),
            .template => |t| for (t.exprs) |e| try self.walk_expr(e, d + 1),
            .array => |elems| for (elems) |e| try self.walk_expr(e, d + 1),
            .object => |props| for (props) |p| {
                if (p.computed) |k| try self.walk_expr(k, d + 1);
                try self.walk_expr(p.value, d + 1);
            },
            .arrow => |a| switch (a.body) {
                .expr => |e| try self.enter_nested(a.params, &.{}, e, false, d + 1),
                .block => |stmts| try self.enter_nested(a.params, stmts, null, false, d + 1),
            },
            .assign => |a| {
                try self.walk_expr(a.value, d + 1);
                try self.on_assign(a.name);
            },
            .set_prop => |sp| {
                try self.walk_expr(sp.object, d + 1);
                try self.walk_expr(sp.value, d + 1);
            },
            .set_index => |si| {
                try self.walk_expr(si.object, d + 1);
                try self.walk_expr(si.key, d + 1);
                try self.walk_expr(si.value, d + 1);
            },
            .unary => |u| try self.walk_expr(u.operand, d + 1),
            .member => |m| try self.walk_expr(m.object, d + 1),
            .super_member => {},
            .private_member => |m| try self.walk_expr(m.object, d + 1),
            .private_set => |sp| {
                try self.walk_expr(sp.object, d + 1);
                try self.walk_expr(sp.value, d + 1);
            },
            .private_has => |m| try self.walk_expr(m.object, d + 1),
            .index => |x| {
                try self.walk_expr(x.object, d + 1);
                try self.walk_expr(x.key, d + 1);
            },
            .call => |c| {
                try self.walk_expr(c.callee, d + 1);
                for (c.args) |a| try self.walk_expr(a, d + 1);
            },
            .binary => |b| {
                try self.walk_expr(b.left, d + 1);
                try self.walk_expr(b.right, d + 1);
            },
            .ternary => |t| {
                try self.walk_expr(t.cond, d + 1);
                try self.walk_expr(t.then_, d + 1);
                try self.walk_expr(t.else_, d + 1);
            },
            .update => |u| try self.on_assign(u.target),
            .update_member => |u| {
                try self.walk_expr(u.object, d + 1);
                if (u.key) |k| try self.walk_expr(k, d + 1);
            },
            .func => |func| try self.enter_nested(func.params, func.body, null, false, d + 1),
            .yield_ => |e| try self.walk_expr(e, d + 1),
            .await_ => |e| try self.walk_expr(e, d + 1),
            .sequence => |exprs| for (exprs) |e| try self.walk_expr(e, d + 1),
            .array_rest => |ar| try self.walk_expr(ar.source, d + 1),
            .obj_rest => |src| try self.walk_expr(src, d + 1),
            .dstr_open => |src| try self.walk_expr(src, d + 1),
            .dstr_elem => |at| try self.walk_expr(at.source, d + 1),
            .dstr_rest => |at| try self.walk_expr(at.source, d + 1),
            .iter_step => |at| {
                try self.walk_expr(at.state, d + 1);
                try self.walk_expr(at.index, d + 1);
            },
            .for_in_keys => |src| try self.walk_expr(src, d + 1),
            .iter_close_abrupt => |src| try self.walk_expr(src, d + 1),
            .spread => |src| try self.walk_expr(src, d + 1),
            .super_call => |args| for (args) |a| try self.walk_expr(a, d + 1),
            .super_forward => |a| try self.walk_expr(a, d + 1),
            .class_expr => |cls| {
                if (cls.heritage) |h| try self.walk_expr(h, d + 1);
                for (cls.members) |m| {
                    if (m.computed) |k| try self.walk_expr(k, d + 1);
                    try self.walk_expr(m.value, d + 1);
                }
            },
            .class_member => |cm| {
                try self.walk_expr(cm.target, d + 1);
                if (cm.computed) |k| try self.walk_expr(k, d + 1);
                try self.walk_expr(cm.value, d + 1);
            },
            .yield_star => |src| try self.walk_expr(src, d + 1),
            .delegate_open => |src| try self.walk_expr(src, d + 1),
            .delegate_step => |src| try self.walk_expr(src, d + 1),
            .destructure_assign => |da| {
                try self.walk_expr(da.value, d + 1);
                try self.walk_pattern(da.pattern, d + 1);
            },
            .new_ => |n| {
                try self.walk_expr(n.callee, d + 1);
                for (n.args) |a| try self.walk_expr(a, d + 1);
            },
        }
    }

    // A destructuring-assignment pattern's identifier leaves are assignment targets.
    fn walk_pattern(self: *BoxScan, pat: *const ast.Pattern, d: u32) Error!void {
        if (d >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (pat.*) {
            .array => |elems| for (elems) |el| {
                if (el.default) |df| try self.walk_expr(df, d + 1);
                if (el.target) |t| try self.walk_target(t, d + 1);
            },
            .object => |op| {
                for (op.props) |p| {
                    if (p.default) |df| try self.walk_expr(df, d + 1);
                    try self.walk_target(p.target, d + 1);
                }
                if (op.rest) |r| try self.walk_target(r, d + 1);
            },
        }
    }

    fn walk_target(self: *BoxScan, t: ast.Pattern.Target, d: u32) Error!void {
        switch (t) {
            .ident => |name| try self.on_assign(name),
            .member => |m| try self.walk_expr(m.object, d + 1),
            .index => |ix| {
                try self.walk_expr(ix.object, d + 1);
                try self.walk_expr(ix.key, d + 1);
            },
            .private_member => |m| try self.walk_expr(m.object, d + 1),
            .nested => |p| try self.walk_pattern(p, d + 1),
        }
    }

    // Descend into a nested function: its own names shadow this function's for its whole body
    // (var scoping). Push them onto `shadow`, set in_nested (and in_decl for a function
    // declaration, sticky over deeper descents), walk, then restore all three.
    fn enter_nested(
        self: *BoxScan,
        params: []const []const u8,
        body: []const ast.Stmt,
        body_expr: ?*const ast.Expr,
        is_decl: bool,
        d: u32,
    ) Error!void {
        if (d >= limits.parse_depth_max) return error.NestingTooDeep;
        const snap = self.shadow.items.items.len;
        const was_nested = self.in_nested;
        const was_decl = self.in_decl;
        self.in_nested = true;
        self.in_decl = was_decl or is_decl;
        for (params) |p| try self.shadow.add(self.arena, p);
        try collect_own(self.arena, body, &self.shadow, d + 1);
        try self.walk_stmts(body, d + 1);
        if (body_expr) |e| try self.walk_expr(e, d + 1);
        self.in_nested = was_nested;
        self.in_decl = was_decl;
        self.shadow.items.shrinkRetainingCapacity(snap);
    }
};

// Collect into `out` the names a scope declares as its own locals (var / function declaration /
// catch binding), walking blocks/loops/if/try/switch but NOT crossing a nested function body
// (a separate scope). Used both for a function's own-name set and a nested function's shadow set.
fn collect_own(
    arena: std.mem.Allocator,
    stmts: []const ast.Stmt,
    out: *NameSet,
    d: u32,
) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    for (stmts) |stmt| switch (stmt) {
        .var_decl => |decl| try out.add(arena, decl.name),
        .fn_decl => |func| try out.add(arena, func.name.?),
        .block => |b| try collect_own(arena, b.stmts, out, d + 1),
        .while_ => |w| try collect_own_stmt(arena, w.body.*, out, d + 1),
        .do_while => |dw| try collect_own_stmt(arena, dw.body.*, out, d + 1),
        .for_ => |f| {
            if (f.init) |i| try collect_own_stmt(arena, i.*, out, d + 1);
            try collect_own_stmt(arena, f.body.*, out, d + 1);
        },
        .if_ => |i| {
            try collect_own_stmt(arena, i.then.*, out, d + 1);
            if (i.else_) |e| try collect_own_stmt(arena, e.*, out, d + 1);
        },
        .try_ => |t| {
            if (t.catch_binding) |b| try out.add(arena, b);
            try collect_own(arena, t.block, out, d + 1);
            if (t.catch_block) |cb| try collect_own(arena, cb, out, d + 1);
            if (t.finally_block) |fb| try collect_own(arena, fb, out, d + 1);
        },
        .switch_ => |sw| for (sw.cases) |case| try collect_own(arena, case.body, out, d + 1),
        .label => |l| try collect_own_stmt(arena, l.body.*, out, d + 1),
        .import_decl => {},
        .export_decl => |e| switch (e.*) {
            .decl, .default_decl => |inner| try collect_own_stmt(arena, inner.*, out, d + 1),
            .default_expr, .named, .named_from => {},
        },
        .expr, .return_, .throw_, .break_, .continue_ => {},
    };
}

fn collect_own_stmt(arena: std.mem.Allocator, stmt: ast.Stmt, out: *NameSet, d: u32) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    var one = [_]ast.Stmt{stmt};
    try collect_own(arena, &one, out, d);
}

/// Whether any lexical (non-var, non-synthetic) declaration sits inside a
/// SCOPED region - the only case the root compiler needs boxing analysis
/// for. `in_scope` carries scoped-ness THROUGH the parser's transparent
/// wrappers (a multi-declarator or destructuring list inside a block still
/// belongs to that block's scope).
pub fn has_block_lets(stmts: []const ast.Stmt, d: u32) Error!bool {
    return has_block_lets_in(stmts, d, false);
}

fn has_block_lets_in(stmts: []const ast.Stmt, d: u32, in_scope: bool) Error!bool {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    for (stmts) |stmt| if (try stmt_has_block_lets(stmt, d, in_scope)) return true;
    return false;
}

fn stmt_has_block_lets(stmt: ast.Stmt, d: u32, in_scope: bool) Error!bool {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    return switch (stmt) {
        .var_decl => |dd| in_scope and !dd.is_var and !dd.is_synthetic,
        .block => |b| try has_block_lets_in(b.stmts, d + 1, in_scope or b.scoped),
        .while_ => |w| try stmt_has_block_lets(w.body.*, d + 1, in_scope),
        .do_while => |dw| try stmt_has_block_lets(dw.body.*, d + 1, in_scope),
        .for_ => |f| blk: {
            if (f.init) |i| if (try stmt_has_block_lets(i.*, d + 1, true)) break :blk true;
            break :blk try stmt_has_block_lets(f.body.*, d + 1, in_scope);
        },
        .if_ => |i| blk: {
            if (try stmt_has_block_lets(i.then.*, d + 1, in_scope)) break :blk true;
            if (i.else_) |e| break :blk try stmt_has_block_lets(e.*, d + 1, in_scope);
            break :blk false;
        },
        .try_ => |t| blk: {
            if (try has_block_lets_in(t.block, d + 1, in_scope)) break :blk true;
            if (t.catch_block) |cb| {
                if (try has_block_lets_in(cb, d + 1, in_scope)) break :blk true;
            }
            if (t.finally_block) |fb| break :blk try has_block_lets_in(fb, d + 1, in_scope);
            break :blk false;
        },
        .switch_ => |sw| blk: {
            for (sw.cases) |case| {
                if (try has_block_lets_in(case.body, d + 1, in_scope)) break :blk true;
            }
            break :blk false;
        },
        .label => |l| try stmt_has_block_lets(l.body.*, d + 1, in_scope),
        .import_decl, .export_decl => return error.Unimplemented,
        .fn_decl, .expr, .return_, .throw_, .break_, .continue_ => false,
    };
}

/// The boxing plan for one function. `boxed` is every name needing a shared heap cell;
/// `hoist_shared` is the subset a hoisted declaration's closure reaches: its cell is born at
/// function entry (before the hoist builds any closure) and every later write - the var's own
/// initializer line, a sibling's hoist write, an assignment - goes THROUGH that one cell, so
/// the capture observes them all. The rest of `boxed` keeps the declaration-line re-cell.
pub fn names_have(names: []const []const u8, name: []const u8) bool {
    for (names) |n| if (std.mem.eql(u8, n, name)) return true;
    return false;
}

pub const Boxing = struct {
    boxed: []const []const u8,
    hoist_shared: []const []const u8,
    // The hoist-shared function-level let/consts a closure captures before their line: such a
    // closure binds the entry cell wherever it is made (see BoxScan.on_init).
    forward_shared: []const []const u8 = &.{},
};

/// Compute the function's Boxing plan: a name is boxed when CAPTURED by a nested function AND
/// ASSIGNED somewhere (its own body or a nested closure), or when hoist-shared; a captured-but-
/// never-assigned name outside any declaration subtree stays a by-value snapshot (the fast
/// path). `body_expr` is the single expression of an arrow's expression body (null for a block
/// body). Both compilers call this so the two backends box identically; arena-allocated.
pub fn analyze_boxed(
    arena: std.mem.Allocator,
    params: []const []const u8,
    body: []const ast.Stmt,
    body_expr: ?*const ast.Expr,
) Error!Boxing {
    return analyze_boxed_owning(arena, params, body, body_expr, false);
}

/// analyze_boxed for a non-arrow function, which owns an `arguments` binding: an arrow inside
/// that captures it and a write to it (`arguments = [9]`) box it like any local.
pub fn analyze_boxed_fn(
    arena: std.mem.Allocator,
    params: []const []const u8,
    body: []const ast.Stmt,
) Error!Boxing {
    return analyze_boxed_owning(arena, params, body, null, true);
}

fn analyze_boxed_owning(
    arena: std.mem.Allocator,
    params: []const []const u8,
    body: []const ast.Stmt,
    body_expr: ?*const ast.Expr,
    owns_arguments: bool,
) Error!Boxing {
    var scan = BoxScan{ .arena = arena };
    for (params) |p| try scan.own.add(arena, p);
    if (owns_arguments and !scan.own.has("arguments")) try scan.own.add(arena, "arguments");
    try collect_own(arena, body, &scan.own, 0);
    try scan.walk_stmts(body, 0);
    if (body_expr) |e| try scan.walk_expr(e, 0);
    var boxed: std.ArrayList([]const u8) = .empty;
    var hoist: std.ArrayList([]const u8) = .empty;
    for (scan.own.items.items) |name| {
        const shared = scan.hoist_shared.has(name);
        const written = scan.assigned.has(name) or scan.late_init.has(name);
        if (shared or (scan.captured.has(name) and written)) {
            try boxed.append(arena, name);
        }
        if (shared) try hoist.append(arena, name);
    }
    return .{ .boxed = boxed.items, .hoist_shared = hoist.items, .forward_shared = scan.forward_shared.items.items };
}

/// Every module-scope name referenced from a nested function - captured at
/// all, unlike analyze_boxed's captured-AND-assigned. Module functions
/// hoist before any declaration runs, so an unboxed (by-value) capture of
/// a sibling would freeze undefined forever; cells make it late-bound.
pub fn analyze_captured(
    arena: std.mem.Allocator,
    stmts: []const ast.Stmt,
) Error![]const []const u8 {
    var scan = BoxScan{ .arena = arena };
    try collect_own(arena, stmts, &scan.own, 0);
    try scan.walk_stmts(stmts, 0);
    assert(scan.captured.items.items.len <= scan.own.items.items.len);
    var boxed: std.ArrayList([]const u8) = .empty;
    for (scan.own.items.items) |name| {
        if (scan.captured.has(name)) try boxed.append(arena, name);
    }
    return boxed.items;
}

/// The module slot plan + link metadata. Slot index == position: imports
/// first, then bindings in collection order - both backends predeclare
/// from the same plan, so their numbering is identical by construction.
pub const ModulePlan = struct {
    names: []const []const u8,
    is_const: []const bool,
    is_lexical: []const bool, // let/const/class: module-root TDZ
    import_count: u32,
    meta: module.Meta,
    boxed: []const []const u8, // imports + exported + captured-at-all
};

// A name may repeat only when every occurrence is plain var/fn.
const SlotKind = enum { import_, lexical, var_or_fn };

const PlanBuilder = struct {
    arena: std.mem.Allocator,
    names: std.ArrayList([]const u8) = .empty,
    is_const: std.ArrayList(bool) = .empty,
    is_lexical: std.ArrayList(bool) = .empty,
    kinds: std.ArrayList(SlotKind) = .empty, // parallel to names
    requests: std.ArrayList([]const u8) = .empty,
    imports: std.ArrayList(module.ImportDescriptor) = .empty,
    exports: std.ArrayList(BindingAcc) = .empty, // one per exported slot
    re_exports: std.ArrayList(module.ReExport) = .empty,
    export_names: NameSet = .{}, // duplicate-export detection, all forms

    const BindingAcc = struct { slot: u32, names: std.ArrayList([]const u8) };

    fn slot_of(self: *const PlanBuilder, name: []const u8) ?u32 {
        assert(self.names.items.len == self.kinds.items.len);
        for (self.names.items, 0..) |n, i| {
            if (std.mem.eql(u8, n, name)) return @intCast(i);
        }
        return null;
    }

    fn declare(
        self: *PlanBuilder,
        name: []const u8,
        kind: SlotKind,
        is_const_decl: bool,
    ) Error!u32 {
        assert(name.len > 0);
        if (self.slot_of(name)) |slot| {
            const prior = self.kinds.items[slot];
            if (kind == .var_or_fn and prior == .var_or_fn) return slot;
            return error.DuplicateModuleBinding;
        }
        const slot: u32 = @intCast(self.names.items.len);
        if (slot >= limits.local_slot_max) return error.TooManyLocals;
        try self.names.append(self.arena, try self.arena.dupe(u8, name));
        try self.kinds.append(self.arena, kind);
        try self.is_const.append(self.arena, is_const_decl);
        try self.is_lexical.append(self.arena, kind == .lexical);
        return slot;
    }

    // One binding per slot; aliasing export names merge into it.
    fn add_export(self: *PlanBuilder, slot: u32, export_name: []const u8) Error!void {
        assert(slot < self.names.items.len);
        if (self.export_names.has(export_name)) return error.DuplicateExport;
        const owned = try self.arena.dupe(u8, export_name);
        try self.export_names.add(self.arena, owned);
        for (self.exports.items) |*acc| {
            if (acc.slot == slot) return acc.names.append(self.arena, owned);
        }
        var acc = BindingAcc{ .slot = slot, .names = .empty };
        try acc.names.append(self.arena, owned);
        try self.exports.append(self.arena, acc);
    }

    fn add_request(self: *PlanBuilder, specifier: []const u8) Error!u32 {
        assert(specifier.len > 0);
        const idx: u32 = @intCast(self.requests.items.len);
        try self.requests.append(self.arena, try self.arena.dupe(u8, specifier));
        return idx;
    }
};

// A bare `import 'x';` binds nothing but still appends its request: the
// module evaluates for effect.
fn plan_imports(pb: *PlanBuilder, stmts: []const ast.Stmt) Error!void {
    for (stmts) |stmt| switch (stmt) {
        .import_decl => |imp| {
            const req = try pb.add_request(imp.specifier);
            if (imp.default_name) |name| {
                const slot = try pb.declare(name, .import_, false);
                try pb.imports.append(pb.arena, .{
                    .request = req,
                    .export_name = "default",
                    .local_slot = slot,
                    .kind = .default_,
                });
            }
            if (imp.namespace_name) |name| {
                const slot = try pb.declare(name, .import_, false);
                try pb.imports.append(pb.arena, .{
                    .request = req,
                    .export_name = "",
                    .local_slot = slot,
                    .kind = .namespace,
                });
            }
            for (imp.named) |entry| {
                const slot = try pb.declare(entry.local_name, .import_, false);
                try pb.imports.append(pb.arena, .{
                    .request = req,
                    .export_name = try pb.arena.dupe(u8, entry.export_name),
                    .local_slot = slot,
                    .kind = .named,
                });
            }
        },
        else => {},
    };
    assert(pb.imports.items.len <= pb.names.items.len);
}

// Catch bindings are frame business, never module slots.
fn plan_vars(pb: *PlanBuilder, stmts: []const ast.Stmt, d: u32) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    for (stmts) |stmt| try plan_vars_stmt(pb, stmt, d);
}

fn plan_vars_stmt(pb: *PlanBuilder, stmt: ast.Stmt, d: u32) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    switch (stmt) {
        .var_decl => |decl| if (decl.is_var and !decl.is_synthetic) {
            _ = try pb.declare(decl.name, .var_or_fn, false);
        },
        .block => |b| try plan_vars(pb, b.stmts, d + 1),
        .while_ => |w| try plan_vars_stmt(pb, w.body.*, d + 1),
        .do_while => |dw| try plan_vars_stmt(pb, dw.body.*, d + 1),
        .for_ => |f| {
            if (f.init) |i| try plan_vars_stmt(pb, i.*, d + 1);
            try plan_vars_stmt(pb, f.body.*, d + 1);
        },
        .if_ => |i| {
            try plan_vars_stmt(pb, i.then.*, d + 1);
            if (i.else_) |e| try plan_vars_stmt(pb, e.*, d + 1);
        },
        .try_ => |t| {
            try plan_vars(pb, t.block, d + 1);
            if (t.catch_block) |cb| try plan_vars(pb, cb, d + 1);
            if (t.finally_block) |fb| try plan_vars(pb, fb, d + 1);
        },
        .switch_ => |sw| for (sw.cases) |case| try plan_vars(pb, case.body, d + 1),
        .label => |l| try plan_vars_stmt(pb, l.body.*, d + 1),
        .export_decl => |e| switch (e.*) {
            .decl, .default_decl => |inner| try plan_vars_stmt(pb, inner.*, d + 1),
            .default_expr, .named, .named_from => {},
        },
        else => {},
    }
}

// Must cover the same set hoist_fn_stmt hoists (skips blocks: a
// block-level function is its block's own binding, never a module slot).
fn plan_fns(pb: *PlanBuilder, stmts: []const ast.Stmt, d: u32) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    for (stmts) |stmt| try plan_fns_stmt(pb, stmt, d);
}

fn plan_fns_stmt(pb: *PlanBuilder, stmt: ast.Stmt, d: u32) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    switch (stmt) {
        .fn_decl => |func| _ = try pb.declare(func.name.?, .var_or_fn, false),
        .while_ => |w| try plan_fns_stmt(pb, w.body.*, d + 1),
        .do_while => |dw| try plan_fns_stmt(pb, dw.body.*, d + 1),
        .for_ => |f| {
            if (f.init) |i| try plan_fns_stmt(pb, i.*, d + 1);
            try plan_fns_stmt(pb, f.body.*, d + 1);
        },
        .if_ => |i| {
            try plan_fns_stmt(pb, i.then.*, d + 1);
            if (i.else_) |e| try plan_fns_stmt(pb, e.*, d + 1);
        },
        .try_ => |t| {
            try plan_fns(pb, t.block, d + 1);
            if (t.catch_block) |cb| try plan_fns(pb, cb, d + 1);
            if (t.finally_block) |fb| try plan_fns(pb, fb, d + 1);
        },
        .switch_ => |sw| for (sw.cases) |case| try plan_fns(pb, case.body, d + 1),
        .label => |l| try plan_fns_stmt(pb, l.body.*, d + 1),
        .export_decl => |e| switch (e.*) {
            .decl, .default_decl => |inner| try plan_fns_stmt(pb, inner.*, d + 1),
            .default_expr, .named, .named_from => {},
        },
        else => {},
    }
}

// Direct top level only (block lexicals belong to their blocks);
// scope-transparent lowering wrappers count as inline.
fn plan_lexicals(pb: *PlanBuilder, stmts: []const ast.Stmt, d: u32) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    for (stmts) |stmt| switch (stmt) {
        .var_decl => |decl| if (!decl.is_var and !decl.is_synthetic) {
            _ = try pb.declare(decl.name, .lexical, decl.is_const);
        },
        .block => |b| if (!b.scoped) try plan_lexicals(pb, b.stmts, d + 1),
        .export_decl => |e| switch (e.*) {
            .decl, .default_decl => |inner| {
                var one = [_]ast.Stmt{inner.*};
                try plan_lexicals(pb, &one, d + 1);
            },
            .default_expr, .named, .named_from => {},
        },
        else => {},
    };
}

// A wrapped declaration is a plain var_decl/fn_decl or a transparent
// lowering block whose non-synthetic decls carry the bound names.
fn plan_export_decl_names(
    pb: *PlanBuilder,
    stmt: ast.Stmt,
    export_as: ?[]const u8, // null: export each name AS ITSELF
    d: u32,
) Error!void {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    switch (stmt) {
        .var_decl => |decl| if (!decl.is_synthetic) {
            const slot = pb.slot_of(decl.name).?; // the binding walks declared it
            try pb.add_export(slot, export_as orelse decl.name);
        },
        .fn_decl => |func| {
            const slot = pb.slot_of(func.name.?).?;
            try pb.add_export(slot, export_as orelse func.name.?);
        },
        .block => |b| {
            assert(!b.scoped); // only lowering wrappers reach here
            for (b.stmts) |inner| try plan_export_decl_names(pb, inner, export_as, d + 1);
        },
        else => {},
    }
}

fn plan_exports(pb: *PlanBuilder, stmts: []const ast.Stmt) Error!void {
    for (stmts) |stmt| switch (stmt) {
        .export_decl => |e| switch (e.*) {
            .decl => |inner| try plan_export_decl_names(pb, inner.*, null, 0),
            // The declaration's own slot exports as "default"; its name is
            // not exported unless separately listed.
            .default_decl => |inner| try plan_export_decl_names(pb, inner.*, "default", 0),
            .default_expr => {
                const slot = try pb.declare(default_export_name, .lexical, true);
                try pb.add_export(slot, "default");
            },
            .named => |names| for (names) |n| {
                const slot = pb.slot_of(n.local_name) orelse
                    return error.UnknownExportLocal;
                try pb.add_export(slot, n.export_name);
            },
            .named_from => |nf| {
                const req = try pb.add_request(nf.specifier);
                for (nf.names) |n| {
                    if (pb.export_names.has(n.export_name)) return error.DuplicateExport;
                    const owned = try pb.arena.dupe(u8, n.export_name);
                    try pb.export_names.add(pb.arena, owned);
                    try pb.re_exports.append(pb.arena, .{
                        .request = req,
                        .source_name = try pb.arena.dupe(u8, n.local_name),
                        .export_name = owned,
                    });
                }
            },
        },
        else => {},
    };
}

// Space-led: no user identifier can collide.
pub const default_export_name = " default";

/// `arena` is the durable Program arena: every stored string is
/// deep-copied into it (the AST dies with the parse, Meta must not).
pub fn module_prepass(
    arena: std.mem.Allocator,
    stmts: []const ast.Stmt,
) Error!ModulePlan {
    var pb = PlanBuilder{ .arena = arena };
    try plan_imports(&pb, stmts);
    const import_count: u32 = @intCast(pb.names.items.len);
    try plan_vars(&pb, stmts, 0);
    try plan_fns(&pb, stmts, 0);
    try plan_lexicals(&pb, stmts, 0);
    try plan_exports(&pb, stmts);
    assert(pb.names.items.len == pb.kinds.items.len);
    assert(import_count <= pb.names.items.len);

    var bindings = try arena.alloc(module.ExportBinding, pb.exports.items.len);
    for (pb.exports.items, 0..) |acc, i| {
        assert(acc.names.items.len > 0);
        bindings[i] = .{ .local_slot = acc.slot, .names = acc.names.items };
    }

    var boxed = NameSet{};
    for (pb.names.items[0..import_count]) |n| try boxed.add(arena, n);
    for (bindings) |b| try boxed.add(arena, pb.names.items[b.local_slot]);
    for (try analyze_captured(arena, stmts)) |n| try boxed.add(arena, n);

    return .{
        .names = pb.names.items,
        .is_const = pb.is_const.items,
        .is_lexical = pb.is_lexical.items,
        .import_count = import_count,
        .meta = .{
            .requests = pb.requests.items,
            .imports = pb.imports.items,
            .export_bindings = bindings,
            .re_exports = pb.re_exports.items,
        },
        .boxed = boxed.items.items,
    };
}

fn name_is_arguments(name: []const u8) bool {
    return std.mem.eql(u8, name, "arguments");
}

pub fn names_contain_arguments(names: []const []const u8) bool {
    for (names) |name| if (name_is_arguments(name)) return true;
    return false;
}

pub fn references_arguments_stmts(stmts: []const ast.Stmt, d: u32) Error!bool {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    for (stmts) |stmt| if (try references_arguments_stmt(stmt, d)) return true;
    return false;
}

fn references_arguments_stmt(stmt: ast.Stmt, d: u32) Error!bool {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    return switch (stmt) {
        .var_decl => |decl| if (decl.value) |v| references_arguments_expr(v, d + 1) else false,
        .expr => |e| references_arguments_expr(e, d + 1),
        .block => |b| references_arguments_stmts(b.stmts, d + 1),
        .while_ => |w| (try references_arguments_expr(w.cond, d + 1)) or
            (try references_arguments_stmt(w.body.*, d + 1)),
        .do_while => |dw| (try references_arguments_stmt(dw.body.*, d + 1)) or
            (try references_arguments_expr(dw.cond, d + 1)),
        .for_ => |f| (if (f.init) |i| try references_arguments_stmt(i.*, d + 1) else false) or
            (if (f.cond) |c| try references_arguments_expr(c, d + 1) else false) or
            (if (f.update) |u| try references_arguments_expr(u, d + 1) else false) or
            (try references_arguments_stmt(f.body.*, d + 1)),
        .if_ => |i| (try references_arguments_expr(i.cond, d + 1)) or
            (try references_arguments_stmt(i.then.*, d + 1)) or
            (if (i.else_) |e| try references_arguments_stmt(e.*, d + 1) else false),
        .return_ => |v| if (v) |e| references_arguments_expr(e, d + 1) else false,
        .throw_ => |e| references_arguments_expr(e, d + 1),
        .try_ => |t| (try references_arguments_stmts(t.block, d + 1)) or
            (if (t.catch_block) |cb| try references_arguments_stmts(cb, d + 1) else false) or
            (if (t.finally_block) |fb| try references_arguments_stmts(fb, d + 1) else false),
        .switch_ => |sw| blk: {
            if (try references_arguments_expr(sw.disc, d + 1)) break :blk true;
            for (sw.cases) |case| {
                if (case.test_) |t| if (try references_arguments_expr(t, d + 1)) break :blk true;
                if (try references_arguments_stmts(case.body, d + 1)) break :blk true;
            }
            break :blk false;
        },
        .label => |l| references_arguments_stmt(l.body.*, d + 1),
        .import_decl, .export_decl => return error.Unimplemented,
        .fn_decl, .break_, .continue_ => false,
    };
}

fn references_arguments_expr(expr: *const ast.Expr, d: u32) Error!bool {
    if (d >= limits.parse_depth_max) return error.NestingTooDeep;
    return switch (expr.*) {
        .ident => |name| name_is_arguments(name),
        .number, .string, .boolean, .null_, .undefined_, .this_, .new_target => false,
        .opt_chain => |inner| references_arguments_expr(inner, d + 1),
        .update_member => |u| (try references_arguments_expr(u.object, d + 1)) or
            (if (u.key) |k| try references_arguments_expr(k, d + 1) else false),
        .args_rest => |ar| references_arguments_expr(ar.source, d + 1),
        .call_spread => |cs| (try references_arguments_expr(cs.callee, d + 1)) or
            try references_arguments_expr(cs.array, d + 1),
        .template => |t| blk: {
            for (t.exprs) |e| if (try references_arguments_expr(e, d + 1)) break :blk true;
            break :blk false;
        },
        .array => |elems| blk: {
            for (elems) |e| if (try references_arguments_expr(e, d + 1)) break :blk true;
            break :blk false;
        },
        .object => |props| blk: {
            for (props) |p| {
                if (p.computed) |k| if (try references_arguments_expr(k, d + 1)) break :blk true;
                if (try references_arguments_expr(p.value, d + 1)) break :blk true;
            }
            break :blk false;
        },
        .arrow => |a| blk: {
            for (a.params) |p| if (name_is_arguments(p)) break :blk false;
            break :blk switch (a.body) {
                .expr => |e| try references_arguments_expr(e, d + 1),
                .block => |stmts| try references_arguments_stmts(stmts, d + 1),
            };
        },
        .func => false,
        .assign => |a| name_is_arguments(a.name) or try references_arguments_expr(a.value, d + 1),
        .set_index => |si| (try references_arguments_expr(si.object, d + 1)) or
            (try references_arguments_expr(si.key, d + 1)) or
            (try references_arguments_expr(si.value, d + 1)),
        .set_prop => |sp| (try references_arguments_expr(sp.object, d + 1)) or
            (try references_arguments_expr(sp.value, d + 1)),
        .unary => |u| references_arguments_expr(u.operand, d + 1),
        .member => |m| references_arguments_expr(m.object, d + 1),
        .super_member => false,
        .private_member => |m| references_arguments_expr(m.object, d + 1),
        .private_set => |sp| (try references_arguments_expr(sp.object, d + 1)) or
            (try references_arguments_expr(sp.value, d + 1)),
        .private_has => |m| references_arguments_expr(m.object, d + 1),
        .index => |x| (try references_arguments_expr(x.object, d + 1)) or
            (try references_arguments_expr(x.key, d + 1)),
        .call => |c| blk: {
            if (try references_arguments_expr(c.callee, d + 1)) break :blk true;
            for (c.args) |a| if (try references_arguments_expr(a, d + 1)) break :blk true;
            break :blk false;
        },
        .binary => |b| (try references_arguments_expr(b.left, d + 1)) or
            (try references_arguments_expr(b.right, d + 1)),
        .ternary => |t| (try references_arguments_expr(t.cond, d + 1)) or
            (try references_arguments_expr(t.then_, d + 1)) or
            (try references_arguments_expr(t.else_, d + 1)),
        .update => |u| name_is_arguments(u.target),
        .yield_ => |e| references_arguments_expr(e, d + 1),
        .await_ => |e| references_arguments_expr(e, d + 1),
        .sequence => |exprs| blk: {
            for (exprs) |e| if (try references_arguments_expr(e, d + 1)) break :blk true;
            break :blk false;
        },
        .array_rest => |ar| references_arguments_expr(ar.source, d + 1),
        .obj_rest => |src| references_arguments_expr(src, d + 1),
        .dstr_open => |src| references_arguments_expr(src, d + 1),
        .dstr_elem => |at| references_arguments_expr(at.source, d + 1),
        .dstr_rest => |at| references_arguments_expr(at.source, d + 1),
        .iter_step => |at| (try references_arguments_expr(at.state, d + 1)) or
            (try references_arguments_expr(at.index, d + 1)),
        .for_in_keys => |src| references_arguments_expr(src, d + 1),
        .iter_close_abrupt => |src| references_arguments_expr(src, d + 1),
        .spread => |src| references_arguments_expr(src, d + 1),
        .class_expr => false, // a class body is its own function scope
        .super_call => |args| blk: {
            for (args) |a| if (try references_arguments_expr(a, d + 1)) break :blk true;
            break :blk false;
        },
        .super_forward => |a| references_arguments_expr(a, d + 1),
        .class_member => |cm| (try references_arguments_expr(cm.target, d + 1)) or
            (try references_arguments_expr(cm.value, d + 1)),
        .yield_star => |src| references_arguments_expr(src, d + 1),
        .delegate_open => |src| references_arguments_expr(src, d + 1),
        .delegate_step => |src| references_arguments_expr(src, d + 1),
        .destructure_assign => |da| references_arguments_expr(da.value, d + 1),
        .new_ => |n| blk: {
            if (try references_arguments_expr(n.callee, d + 1)) break :blk true;
            for (n.args) |a| if (try references_arguments_expr(a, d + 1)) break :blk true;
            break :blk false;
        },
    };
}

fn binary_op_code(op: ast.Expr.BinaryOp) bc.Op {
    return switch (op) {
        .add => .add,
        .sub => .sub,
        .mul => .mul,
        .div => .div,
        .mod => .mod,
        .bit_or => .bit_or,
        .bit_xor => .bit_xor,
        .bit_and => .bit_and,
        .shl => .shl,
        .shr => .shr,
        .ushr => .ushr,
        .lt => .lt,
        .gt => .gt,
        .le => .le,
        .ge => .ge,
        // `==`/`!=` are abstract equality; `===`/`!==` keep the fast strict op.
        .eq => .abstract_eq,
        .ne => .abstract_ne,
        .strict_eq => .eq,
        .strict_ne => .ne,
        .instanceof => .instance_of,
        .in_ => .in_op,
        .exp => .exp,
        // Short-circuit ops compile to jumps, handled before this map, so they never reach it.
        .or_, .and_, .nullish => unreachable,
    };
}

// A name resolves to a frame local, a capture of an enclosing-function local, the
// running closure (a named function expression's own name, loaded via load_self), or a
// global.
// `tdz`: a let/const of this function whose declaration line has not run here (a use before
// it), the ReferenceError wherever it executes.
// An anonymous function or arrow: one a computed key names at runtime (name_fn).
fn is_anonymous_fn(e: *const ast.Expr) bool {
    return switch (e.*) {
        .func => |f| f.name == null and f.inferred_name == null,
        .arrow => |a| a.inferred_name == null,
        else => false,
    };
}

const Resolution = union(enum) { local: u32, capture: u32, self, global, tdz: u32 };

// What a capture reads from the enclosing function: one of its LOCAL slots, or one of its own
// CAPTURES (a transitive capture, so a grandchild closure can reach a grandparent's local). The
// enclosing function pushes the source at make_closure time; the new closure copies it in.
const CaptureSrc = union(enum) { local: u32, capture: u32 };

// One capture slot of a function. `is_cell` records whether the source is a shared heap cell (a
// captured-and-assigned binding) so the body emits the cell-deref load/store; a by-value capture
// is a plain snapshot.
const Capture = struct {
    src: CaptureSrc,
    is_cell: bool,
    // Without these a nested `function g() { imported = 1; }` would
    // mutate the exporter's live cell graph-wide with no error.
    from_import: bool = false,
    from_const: bool = false,
    // The source cell is a let/const's, born holding the TDZ hole: the body reads and writes
    // it through the checked ops.
    tdz: bool = false,
};

const Compiler = struct {
    arena: std.mem.Allocator,
    // The engine's atom table + its durable allocator: property-name keys are
    // pre-interned to stable u32 atoms at compile time (the get_prop hot path then
    // carries the atom, never a name). Engine-durable, so it outlives the arena.
    atoms: *atom.AtomTable,
    persist: std.mem.Allocator,
    enclosing: ?*Compiler = null,
    // When true the chunk must own its name bytes (it outlives the source): a
    // durable Program for a closure-bearing run. The fast scratch path (no
    // functions, nothing escapes) leaves them borrowed - no copy, no regression.
    durable_names: bool = false,
    // When true, a top-level `var` compiles to a frame LOCAL instead of a host global
    // (load_local vs the global hashmap). Set only for a SCRIPT run with NO functions:
    // no functions means no closure can capture a top-level binding, so a local is
    // observationally identical (the subset has no globalThis/this to expose it as a
    // property). A REPL run keeps globals (cross-line persistence needs them).
    top_level_locals: bool = false,
    code: std.ArrayList(bc.Inst) = .empty,
    call_sites: std.ArrayList(bc.CallSite) = .empty,
    call_text: std.ArrayList(u8) = .empty,
    constants: std.ArrayList(bc.Constant) = .empty,
    // One property-IC entry per get_prop/set_prop site; the op's operand indexes it.
    prop_ic: std.ArrayList(bc.PropCache) = .empty,
    locals: std.ArrayList([]const u8) = .empty,
    // Lexical-scope state parallel to `locals`: a DEAD entry belongs to an
    // exited block (its slot stays allocated, its name never resolves again);
    // a TDZ entry is block-prescanned but not yet declared (reading it is the
    // compile-time TDZ error). scope_depth counts open lexical blocks - a
    // let/const at depth 0 of a global-mode program keeps the historical
    // top-level-global behavior.
    local_dead: std.ArrayList(bool) = .empty,
    local_tdz: std.ArrayList(bool) = .empty,
    // Parallel to `locals`: the slot's cell was born holding the TDZ hole (a boxed let/const
    // celled at its scope's entry), so a capture of it reads and writes through checked ops.
    local_hole: std.ArrayList(bool) = .empty,
    // Parallel to `locals`: a switch's let/const, whose line a case can jump past, so it may
    // still hold the hole after its line: reads and writes there check (check_hole).
    local_maybe_hole: std.ArrayList(bool) = .empty,
    scope_depth: u32 = 0,
    // Parallel to `locals`: whether each slot was declared `const` (rejects a later
    // store_local to it). Top-level `const` names live in const_globals on the root
    // compiler instead (a global has no slot); a nested scope reaches them via root().
    local_const: std.ArrayList(bool) = .empty,
    // Parallel to `locals`: whether each slot is BOXED (holds a shared heap cell because the
    // name is captured-and-assigned). A boxed slot's reads/writes go through cell ops; a capture
    // of it captures the cell, so the declaring frame and every closure share one binding.
    local_boxed: std.ArrayList(bool) = .empty,
    // The names this function's boxing pre-pass marked for a cell (computed once at function
    // entry, before any local is declared); declare_local consults it to set local_boxed.
    boxed_names: []const []const u8 = &.{},
    // The boxed subset a hoisted declaration's closure reads (Boxing.hoist_shared): the entry
    // prologue births its slot and cell before hoist_fn_decls builds any closure, and the
    // declaration line writes THROUGH that cell, so the hoist-time capture stays live across
    // the initializer and sibling hoist writes.
    hoist_names: []const []const u8 = &.{},
    // Boxing.forward_shared: hoist names a capture binds wherever it is made.
    forward_names: []const []const u8 = &.{},
    // Parallel to `locals`: whether the slot is VISIBLE to name resolution. Only the entry
    // prologue's hoist-shared slots start invisible (a straight-line read before the binding's
    // own line keeps resolving past them, the no-hoist rule); the binding's line flips it.
    local_visible: std.ArrayList(bool) = .empty,
    // Set while hoist_fn_decls builds this scope's declaration closures: capture resolution
    // INTO this scope may then see a still-invisible prologue slot, which resolves the
    // declaration's lexical names regardless of textual position.
    in_hoist: bool = false,
    // Module compile mode: top-level bindings are cell-backed frame
    // locals and nothing resolves to Engine.globals except undeclared
    // names (builtins). False keeps every script path untouched.
    module_env: bool = false,
    // Parallel to `locals`: the slot binds a read-only import.
    local_import: std.ArrayList(bool) = .empty,
    const_globals: std.ArrayList([]const u8) = .empty,
    protos: std.ArrayList(bc.FnProto) = .empty,
    captures: std.ArrayList(Capture) = .empty,
    // Only a generator body may yield, only an async body may await; the compiler
    // rejects each elsewhere.
    in_generator: bool = false,
    in_async: bool = false,
    // The name a named PLAIN function expression binds inside its own body for self-
    // recursion (resolved via load_self, so it needs no capture). Null for an anonymous
    // function, a function declaration (its name is a real scope binding), and a coroutine
    // (a generator/async frame carries no closure, so load_self is unavailable there).
    self_name: ?[]const u8 = null,
    // Nesting depth of try BLOCKS currently being compiled (not catch/finally bodies). A
    // yield/await inside an open try region is rejected: the coroutine save/restore does not
    // carry the handler stack, so an fp-keyed handler cannot span a suspension.
    try_depth: u32 = 0,
    // The break-target stack: each pending forward jump emitted by a `break`, to be patched to
    // the end of the nearest enclosing loop or switch. break_depth counts the enclosing
    // breakable regions; a `break` outside one (break_depth == 0) is a syntax error.
    break_sites: std.ArrayList(u32) = .empty,
    break_depth: u32 = 0,
    // The continue-target stack: each pending jump emitted by a `continue`, patched to the
    // nearest enclosing LOOP's continue target (a for-update, or a while/do-while cond test) -
    // a switch is not a continue target, so it leaves these untouched. continue_depth counts
    // the enclosing loops; a `continue` outside one is a syntax error.
    continue_sites: std.ArrayList(u32) = .empty,
    continue_depth: u32 = 0,
    // The count of enclosing switch discriminants currently live on the VALUE STACK (each
    // switch leaves its discriminant pushed until its trailing pop). loop_switch_depth captures
    // this at the innermost enclosing loop's entry. A `continue` jumps to that loop's continue
    // target, skipping the trailing pop of every switch it crosses, so it must first pop one
    // discriminant per crossed switch (switch_depth - loop_switch_depth) to keep the stack
    // balanced. The register backend holds the discriminant in a register, not on a stack, so
    // it needs no such compensation.
    switch_depth: u32 = 0,
    loop_switch_depth: u32 = 0,
    // The try depth at the innermost breakable region / loop entry: a
    // break/continue that jumps OUT of try regions must discard their armed
    // handlers on the way (the difference from try_depth counts them).
    break_try_depth: u32 = 0,
    loop_try_depth: u32 = 0,
    // The finalizer bodies of the ACTIVE try/finally regions, tagged with the
    // try depth that owns them: a jump that exits a region runs its finalizer
    // right after popping its handler; `return` runs the whole stack.
    finalizers: std.ArrayList(Finalizer) = .empty,
    // Non-zero while compiling a finalizer body: `return` (and any jump that
    // would EXIT the finalizer) is rejected there - a loud v1 restriction.
    finalizer_depth: u32 = 0,
    // The pending `?.` short-circuit jumps of open optional chains; each opt_chain
    // patches its own slice (from its saved start) to its undefined arm, so chains
    // nest by index discipline. opt_chain_depth is the REAL guard that an optional
    // link never compiles outside a chain wrapper.
    opt_jumps: std.ArrayList(u32) = .empty,
    opt_chain_depth: u32 = 0,
    // Labels below this floor belong to enclosing code a finalizer must not
    // jump to; find_label stops here.
    label_floor: usize = 0,
    labels: std.ArrayList(LabelRegion) = .empty,
    // See set_name_hint.
    name_hint: ?[]const u8 = null,
    // A script's top-level let/const names whose declaration line has not compiled yet: a use
    // of one that reaches the global lookup before its line is the TDZ ReferenceError
    // (`typeof topLet; let topLet = 1`). The root only.
    pending_lexicals: std.StringHashMapUnmanaged(void) = .{},
    // How many of the open lexical scopes (scope_depth) are switches: a function declaration
    // directly in a case keeps the function-level hoist (Annex B), only one in a block
    // re-binds at its line.
    switch_scopes: u32 = 0,
    // Behind a parameter prologue (ast.Expr.Func.param_start): while its statement
    // `prologue_stmt` compiles, a parameter whose own initialization starts later is in its TDZ.
    param_start: []const u32 = &.{},
    prologue_stmt: ?u32 = null,
    // The top-level `var` names of this program, collected before the body
    // compiles: a LOAD of one selects load_global_or_undef, so a read before
    // the binding's line yields undefined (the spec's hoist) with ZERO runtime
    // declare work - the set is compile-time knowledge, owned by the root.
    hoisted_globals: std.StringHashMapUnmanaged(void) = .{},
    labeled_break_sites: std.ArrayList(LabeledJump) = .empty,
    labeled_continue_sites: std.ArrayList(LabeledJump) = .empty,
    // The parameter slots [0, param_slots) of the function being compiled (a boxed one's cell
    // is made at entry by box_params_prologue).
    param_slots: u32 = 0,
    // A default, pattern or rest parameter: the body's vars live apart from the parameters, so
    // they are not hoisted to the top (a default's closure must not see them) and a `var` naming
    // a parameter makes a binding of its own.
    param_exprs: bool = false,
    // The boxed vars predeclare_vars hoisted to the function's top: celled at entry.
    predeclared_boxed: std.ArrayList(u32) = .empty,
    // The for-of loops of this function being compiled, outermost first.
    closers: std.ArrayList(Closer) = .empty,
    // Closers below this index belong to code around a finalizer being compiled, which no jump
    // in it may leave (its break_depth restarts at 0, so their levels do not compare).
    closer_floor: usize = 0,
    // The loop-label CHAIN pending for the next loop: every name in
    // `a: b: while` patches its continues to that one loop.
    pending_loop_labels: std.ArrayList([]const u8) = .empty,

    // Record how the callee of the call/new instruction just emitted was written.
    fn note_call(self: *Compiler, callee: *const ast.Expr) Error!void {
        var site = callee_text(self.arena, &self.call_text, callee) orelse return;
        site.pc = @intCast(self.code.items.len - 1);
        try self.call_sites.append(self.arena, site);
    }

    fn emit(self: *Compiler, op: bc.Op, operand: u32) Error!void {
        if (self.code.items.len >= limits.code_len_max) return error.CodeTooLong;
        try self.code.append(self.arena, .{ .op = op, .operand = operand });
    }

    // The target is patched once the destination ip is known.
    fn emit_jump(self: *Compiler, op: bc.Op) Error!u32 {
        const index: u32 = @intCast(self.code.items.len);
        try self.emit(op, 0);
        return index;
    }

    // One `?.` link: the tested object is on the stack; a nullish one jumps to the
    // enclosing chain's undefined arm (which pops it). Outside a chain wrapper the
    // link has nowhere to land - a REAL guard, not an assert.
    fn mark_opt_link(self: *Compiler) Error!void {
        assert(self.code.items.len > 0);
        if (self.opt_chain_depth == 0) return error.Unimplemented;
        const j = try self.emit_jump(.jump_if_nullish_peek);
        try self.opt_jumps.append(self.arena, j);
    }

    fn patch_jump(self: *Compiler, index: u32) void {
        assert(index < self.code.items.len);
        self.code.items[index].operand = @intCast(self.code.items.len);
    }

    // Patch a jump to a KNOWN target ip (a backward continue target, e.g. a while loop's cond
    // test), rather than to the current end like patch_jump.
    fn patch_jump_to(self: *Compiler, index: u32, target: u32) void {
        assert(index < self.code.items.len);
        assert(target <= self.code.items.len);
        self.code.items[index].operand = target;
    }

    // Intern a compile-time property-name key to its stable atom (the get_prop
    // operand). The atom is engine-durable, so it stays valid for every later run
    // and for a persisted closure's bytecode.
    fn intern_atom(self: *Compiler, name: []const u8) Error!u32 {
        return self.atoms.intern(self.persist, name);
    }

    // Reserves a property-IC site for a get_prop/set_prop on `name`, returning its
    // index (the op operand). The cache holds the interned atom for the slow path and
    // an unresolved shape id that the first execution warms.
    fn add_prop_site(self: *Compiler, name: []const u8) Error!u32 {
        if (self.prop_ic.items.len >= limits.ic_site_max) return error.CodeTooLong;
        const index: u32 = @intCast(self.prop_ic.items.len);
        try self.prop_ic.append(self.arena, .{ .atom = try self.intern_atom(name) });
        return index;
    }

    fn add_constant(self: *Compiler, c: bc.Constant) Error!u32 {
        if (self.constants.items.len >= limits.const_pool_max) return error.TooManyConstants;
        const index: u32 = @intCast(self.constants.items.len);
        // A name/string constant borrows the AST (a transient token slice). On the
        // durable path copy it into the program arena so the chunk owns its bytes and
        // outlives the source (a persisted closure reads it later); the scratch path
        // leaves it borrowed (the chunk dies with the run).
        const owned: bc.Constant = if (self.durable_names) switch (c) {
            .bytes => |b| .{ .bytes = try self.arena.dupe(u8, b) },
            .number => c,
        } else c;
        try self.constants.append(self.arena, owned);
        return index;
    }

    fn is_boxed_name(self: *const Compiler, name: []const u8) bool {
        for (self.boxed_names) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    fn is_hoist_name(self: *const Compiler, name: []const u8) bool {
        for (self.hoist_names) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    fn declare_local(self: *Compiler, name: []const u8, is_const: bool) Error!u32 {
        assert(name.len > 0);
        if (self.locals.items.len >= limits.local_slot_max) return error.TooManyLocals;
        const slot: u32 = @intCast(self.locals.items.len);
        try self.locals.append(self.arena, name);
        try self.local_const.append(self.arena, is_const);
        try self.local_boxed.append(self.arena, self.is_boxed_name(name));
        try self.local_dead.append(self.arena, false);
        try self.local_tdz.append(self.arena, false);
        try self.local_hole.append(self.arena, false);
        try self.local_maybe_hole.append(self.arena, false);
        try self.local_import.append(self.arena, false);
        try self.local_visible.append(self.arena, true);
        assert(self.local_const.items.len == self.locals.items.len);
        assert(self.local_boxed.items.len == self.locals.items.len);
        assert(self.local_dead.items.len == self.locals.items.len);
        assert(self.local_tdz.items.len == self.locals.items.len);
        assert(self.local_hole.items.len == self.locals.items.len);
        assert(self.local_import.items.len == self.locals.items.len);
        assert(self.local_visible.items.len == self.locals.items.len);
        return slot;
    }

    // The entry prologue for hoist-shared names: declare each one INVISIBLE with its cell
    // born, before hoist_fn_decls builds any closure - a hoisted declaration captures this
    // cell, and the binding's later writes go through it. A name already declared (a param,
    // which box_params_prologue cells) is skipped.
    fn hoist_shared_prologue(self: *Compiler) Error!void {
        for (self.hoist_names) |name| {
            // A param (celled by box_params_prologue) or a let/const already in its TDZ (its
            // hole cell born by predeclare_fn_lexicals) keeps its one slot.
            if (self.find_any_local(name) != null) continue;
            const slot = try self.declare_local(name, false);
            assert(self.local_boxed.items[slot]); // hoist-shared names are always boxed
            self.local_visible.items[slot] = false;
            try self.emit(.push_undef, 0);
            try self.emit(.init_cell, slot);
        }
    }

    // The still-invisible prologue slot for `name`, claimed by its declaration line (which
    // flips it visible) - only hoist-shared names ever have one.
    fn find_hoist_slot(self: *const Compiler, name: []const u8) ?u32 {
        assert(name.len > 0);
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (self.local_dead.items[i]) continue;
            if (self.local_visible.items[i]) continue;
            if (std.mem.eql(u8, self.locals.items[i], name)) return i;
        }
        return null;
    }

    // One lexical block: entering prescans the block's DIRECT let/const
    // declarations into TDZ slots (a fresh slot each - shadowing an outer
    // binding never overwrites it); exiting kills their names for good while
    // the slots stay allocated for the frame.
    const LexScope = struct { base: u32 };

    fn enter_scope(self: *Compiler, stmts: []const ast.Stmt) Error!LexScope {
        const base: u32 = @intCast(self.locals.items.len);
        self.scope_depth += 1;
        try self.scope_prescan(stmts, 0);
        return .{ .base = base };
    }

    // Collect the scope's direct lexical declarations, looking THROUGH the
    // parser's scope-transparent wrappers (multi-declarator lists and
    // destructuring lower to scoped=false blocks whose bindings belong to
    // the ENCLOSING scope).
    fn scope_prescan(self: *Compiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |s| switch (s) {
            .var_decl => |d| {
                if (d.is_var or d.is_synthetic) continue;
                try self.declare_tdz(d);
            },
            .block => |b| if (!b.scoped) try self.scope_prescan(b.stmts, depth + 1),
            else => {},
        };
    }

    // Declare a let/const in its TDZ: invisible, claimed by its declaration line. A BOXED one's
    // cell is born now holding the hole: a closure made before the line binds this cell (and
    // throws reading it early); the line writes INTO it, never replaces it.
    fn declare_tdz(self: *Compiler, d: ast.Stmt.VarDecl) Error!void {
        const slot = try self.declare_local(d.name, d.is_const);
        self.local_tdz.items[slot] = true;
        self.local_visible.items[slot] = false;
        if (self.local_boxed.items[slot]) {
            try self.emit(.push_hole, 0);
            try self.emit(.init_cell, slot);
            self.local_hole.items[slot] = true;
        }
    }

    // A function body's own let/const (outside any source block; a for-init's belongs to its
    // loop) is in its TDZ from the function's entry, like a block's from the block's. Mirrors
    // compiler_reg.zig's prescan_stmt traversal (in_block: under a source block).
    fn predeclare_fn_lexicals(self: *Compiler, stmts: []const ast.Stmt, depth: u32, in_block: bool) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |stmt| try self.predeclare_fn_lexical(stmt, depth, in_block);
    }

    fn predeclare_fn_lexical(self: *Compiler, stmt: ast.Stmt, depth: u32, in_block: bool) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            .var_decl => |d| {
                if (in_block or d.is_var or d.is_synthetic) return;
                if (self.find_any_local(d.name) != null) return; // one binding per name
                try self.declare_tdz(d);
            },
            .block => |b| try self.predeclare_fn_lexicals(b.stmts, depth + 1, in_block or b.scoped),
            .while_ => |w| try self.predeclare_fn_lexical(w.body.*, depth + 1, in_block),
            .do_while => |dw| try self.predeclare_fn_lexical(dw.body.*, depth + 1, in_block),
            .for_ => |f| {
                if (f.init) |init_stmt| try self.predeclare_fn_lexical(init_stmt.*, depth + 1, true);
                try self.predeclare_fn_lexical(f.body.*, depth + 1, in_block);
            },
            .if_ => |i| {
                try self.predeclare_fn_lexical(i.then.*, depth + 1, in_block);
                if (i.else_) |e| try self.predeclare_fn_lexical(e.*, depth + 1, in_block);
            },
            .try_ => |t| {
                try self.predeclare_fn_lexicals(t.block, depth + 1, in_block);
                if (t.catch_block) |cb| try self.predeclare_fn_lexicals(cb, depth + 1, in_block);
                if (t.finally_block) |fb| try self.predeclare_fn_lexicals(fb, depth + 1, in_block);
            },
            // The cases are one lexical scope (compile_switch declares their lets).
            .switch_ => |sw| for (sw.cases) |case| try self.predeclare_fn_lexicals(case.body, depth + 1, true),
            .label => |l| try self.predeclare_fn_lexical(l.body.*, depth + 1, in_block),
            .import_decl, .export_decl, .fn_decl, .expr, .return_, .throw_, .break_, .continue_ => {},
        }
    }

    // Any live slot named `name`, visible or not.
    fn find_any_local(self: *const Compiler, name: []const u8) ?u32 {
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (self.local_dead.items[i]) continue;
            if (std.mem.eql(u8, self.locals.items[i], name)) return i;
        }
        return null;
    }

    fn exit_scope(self: *Compiler, sc: LexScope) void {
        assert(self.scope_depth > 0);
        self.scope_depth -= 1;
        var i = sc.base;
        while (i < self.locals.items.len) : (i += 1) self.local_dead.items[i] = true;
    }

    // The block-prescanned slot a let/const declaration CLAIMS (flipping its
    // TDZ off), or null when the declaration sits outside any prescan (a
    // function-body-level let, which declares flat).
    fn peek_tdz_slot(self: *const Compiler, name: []const u8) ?u32 {
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (self.local_dead.items[i]) continue;
            if (!std.mem.eql(u8, self.locals.items[i], name)) continue;
            if (!self.local_tdz.items[i]) return null;
            return i;
        }
        return null;
    }

    // Declare every `var` of a function body (or a function-free script) at its top, so one
    // declared in a nested block is the function's binding, visible after the block too. In a
    // function a boxed or hoist-shared var keeps its declaration-line binding (its cell is made
    // there).
    fn predeclare_vars(self: *Compiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        assert(self.enclosing != null or self.top_level_locals);
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |stmt| try self.predeclare_var_stmt(stmt, depth);
    }

    fn predeclare_var_stmt(self: *Compiler, stmt: ast.Stmt, depth: u32) Error!void {
        assert(self.enclosing != null or self.top_level_locals);
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            .var_decl => |decl| {
                const in_fn = self.enclosing != null;
                const skip = in_fn and self.is_hoist_name(decl.name);
                if (decl.is_var and !decl.is_synthetic and !skip and self.resolve_local(decl.name) == null) {
                    const slot = try self.declare_local(decl.name, false);
                    // A boxed function var gets its one cell at entry (box_predeclared), and its
                    // declaration line writes through it, so every closure shares that binding.
                    if (in_fn and self.local_boxed.items[slot]) try self.predeclared_boxed.append(self.arena, slot);
                }
            },
            .block => |b| try self.predeclare_vars(b.stmts, depth + 1),
            .while_ => |w| try self.predeclare_var_stmt(w.body.*, depth + 1),
            .do_while => |dw| try self.predeclare_var_stmt(dw.body.*, depth + 1),
            .for_ => |f| {
                if (f.init) |init_stmt| try self.predeclare_var_stmt(init_stmt.*, depth + 1);
                try self.predeclare_var_stmt(f.body.*, depth + 1);
            },
            .if_ => |i| {
                try self.predeclare_var_stmt(i.then.*, depth + 1);
                if (i.else_) |else_stmt| try self.predeclare_var_stmt(else_stmt.*, depth + 1);
            },
            .try_ => |t| {
                try self.predeclare_vars(t.block, depth + 1);
                if (t.catch_block) |cb| try self.predeclare_vars(cb, depth + 1);
                if (t.finally_block) |fb| try self.predeclare_vars(fb, depth + 1);
            },
            .switch_ => |sw| for (sw.cases) |case| try self.predeclare_vars(case.body, depth + 1),
            .label => |l| try self.predeclare_var_stmt(l.body.*, depth + 1),
            .import_decl, .export_decl => return error.Unimplemented,
            .fn_decl, .expr, .return_, .throw_, .break_, .continue_ => {},
        }
    }

    // Hoist a function body's vars (predeclare_vars) and return their slot range. Behind a
    // parameter prologue (its first prologue_len statements) they stay invisible while it compiles
    // - a closure in a default must not see them - until show_locals at the prologue's end.
    fn predeclare_body_vars(self: *Compiler, body: []const ast.Stmt, prologue_len: u32, depth: u32) Error![2]u32 {
        const start: u32 = @intCast(self.locals.items.len);
        try self.predeclare_vars(body, depth);
        const end: u32 = @intCast(self.locals.items.len);
        if (prologue_len > 0) for (self.local_visible.items[start..end]) |*v| {
            v.* = false;
        };
        return .{ start, end };
    }

    fn show_locals(self: *Compiler, range: [2]u32) void {
        for (self.local_visible.items[range[0]..range[1]]) |*v| v.* = true;
    }

    // Make the entry cell of each boxed var predeclare_vars hoisted (as a boxed param's is).
    fn box_predeclared(self: *Compiler) Error!void {
        for (self.predeclared_boxed.items) |slot| try self.emit(.make_cell, slot);
    }

    fn is_predeclared_boxed(self: *const Compiler, slot: u32) bool {
        return std.mem.indexOfScalar(u32, self.predeclared_boxed.items, slot) != null;
    }

    fn collect_global_vars(self: *Compiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        assert(self.enclosing == null);
        assert(!self.top_level_locals);
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |stmt| try self.collect_global_var_stmt(stmt, depth);
    }

    fn collect_global_var_stmt(self: *Compiler, stmt: ast.Stmt, depth: u32) Error!void {
        assert(self.enclosing == null);
        assert(!self.top_level_locals);
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            .var_decl => |decl| {
                if (decl.is_var) {
                    try self.hoisted_globals.put(self.arena, decl.name, {});
                }
            },
            .block => |b| try self.collect_global_vars(b.stmts, depth + 1),
            .while_ => |w| try self.collect_global_var_stmt(w.body.*, depth + 1),
            .do_while => |dw| try self.collect_global_var_stmt(dw.body.*, depth + 1),
            .for_ => |f| {
                if (f.init) |i| try self.collect_global_var_stmt(i.*, depth + 1);
                try self.collect_global_var_stmt(f.body.*, depth + 1);
            },
            .if_ => |i| {
                try self.collect_global_var_stmt(i.then.*, depth + 1);
                if (i.else_) |e| try self.collect_global_var_stmt(e.*, depth + 1);
            },
            .try_ => |t| {
                try self.collect_global_vars(t.block, depth + 1);
                if (t.catch_block) |cb| try self.collect_global_vars(cb, depth + 1);
                if (t.finally_block) |fb| try self.collect_global_vars(fb, depth + 1);
            },
            .switch_ => |sw| for (sw.cases) |case| {
                try self.collect_global_vars(case.body, depth + 1);
            },
            .label => |l| try self.collect_global_var_stmt(l.body.*, depth + 1),
            .import_decl, .export_decl => return error.Unimplemented,
            .fn_decl, .expr, .return_, .throw_, .break_, .continue_ => {},
        }
    }

    // The load op for a global name: a collected top-level `var` reads
    // undefined before its line instead of throwing.
    fn load_global_op(self: *Compiler, name: []const u8) bc.Op {
        if (self.root().hoisted_globals.contains(name)) return .load_global_or_undef;
        return .load_global;
    }

    // The outermost compiler (the top-level program), which owns const_globals; a
    // nested function reaches it through the enclosing chain.
    fn root(self: *Compiler) *Compiler {
        var c: *Compiler = self;
        while (c.enclosing) |e| c = e;
        return c;
    }

    fn is_const_global(self: *Compiler, name: []const u8) bool {
        for (self.root().const_globals.items) |n| {
            if (std.mem.eql(u8, n, name)) return true;
        }
        return false;
    }

    fn resolve_local(self: *const Compiler, name: []const u8) ?u32 {
        assert(name.len > 0);
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (self.local_dead.items[i]) continue;
            // An unclaimed hoist-shared prologue slot: a straight-line read before the
            // binding's own line resolves past it (the no-hoist rule).
            if (!self.local_visible.items[i]) continue;
            if (std.mem.eql(u8, self.locals.items[i], name)) return i;
        }
        return null;
    }

    // resolve_local plus the TDZ face. The innermost live binding of `name` decides: a let/const
    // whose declaration line has not compiled yet (block- or function-prescanned) is the use
    // before its declaration, a runtime ReferenceError where it executes (a module root's
    // seeded binding, visible from entry, stays the compile-time error); an invisible slot
    // otherwise (a hoist-shared prologue slot before its line) is passed over.
    const LocalLookup = union(enum) { none, local: u32, tdz: u32 };

    fn lookup_local(self: *const Compiler, name: []const u8) Error!LocalLookup {
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (self.local_dead.items[i]) continue;
            if (!std.mem.eql(u8, self.locals.items[i], name)) continue;
            if (self.local_tdz.items[i]) {
                if (self.local_visible.items[i]) return error.UseBeforeDeclaration;
                return .{ .tdz = i };
            }
            if (!self.local_visible.items[i]) continue;
            // A parameter read before its turn in the prologue: `(a = b, b = 1) => a`.
            if (self.prologue_stmt) |k| if (i < self.param_start.len and self.param_start[i] > k) return .{ .tdz = i };
            return .{ .local = i };
        }
        return .none;
    }

    // Resolves to a local, a capture of an enclosing local (any number of levels out, via a
    // transitive capture chain), the running closure's self-name, or a global. Capturing records
    // the source so the outer function pushes its value (or its shared cell) at closure creation.
    fn resolve(self: *Compiler, name: []const u8) Error!Resolution {
        switch (try self.lookup_local(name)) {
            .local => |slot| return .{ .local = slot },
            .tdz => |slot| return .{ .tdz = slot },
            .none => {},
        }
        // A named function expression's own name binds AFTER its params/body locals (which
        // shadow it) but before any enclosing scope, and loads the running closure.
        if (self.self_name) |sn| if (std.mem.eql(u8, sn, name)) return .self;
        if (try self.capture_upvalue(name)) |index| return .{ .capture = index };
        if (self.pending_lexicals.contains(name)) return .{ .tdz = 0 };
        return .global;
    }

    // Resolve `name` as a capture of some enclosing function, recording a capture in this
    // function (and, transitively, in every intervening one) so a deeply nested closure can
    // reach an outer local. Returns the capture index in THIS function, or null if no enclosing
    // function declares the name (then it is a global). The is_cell flag flows down the chain so
    // a boxed (cell) binding stays a cell at every level.
    fn capture_upvalue(self: *Compiler, name: []const u8) Error!?u32 {
        const enc = self.enclosing orelse return null;
        if (enc.capture_source(name)) |slot| {
            return try self.add_capture(.{
                .src = .{ .local = slot },
                .is_cell = enc.local_boxed.items[slot],
                .from_import = enc.local_import.items[slot],
                .from_const = enc.local_const.items[slot],
                .tdz = enc.local_hole.items[slot],
            });
        }
        if (try enc.capture_upvalue(name)) |enc_cap| {
            var cap = enc.captures.items[enc_cap];
            cap.src = .{ .capture = enc_cap };
            return try self.add_capture(cap);
        }
        return null;
    }

    // The slot a nested closure's capture of `name` binds in THIS scope. Normally the visible
    // set; while this scope's own hoist pre-pass runs, also the still-invisible prologue slots
    // - a hoisted declaration's body is lexically inside the whole scope, so its names bind
    // the scope's vars/lets/siblings regardless of textual position. Those slots carry live
    // hoist-shared cells, so the capture observes every later write.
    fn capture_source(self: *const Compiler, name: []const u8) ?u32 {
        assert(name.len > 0);
        // The innermost live binding of the name: a visible one, or a let/const still in its
        // TDZ whose hole cell is born (the closure binds it and checks it). An invisible
        // prologue slot before its line is passed over (the no-hoist rule).
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (self.local_dead.items[i]) continue;
            if (!std.mem.eql(u8, self.locals.items[i], name)) continue;
            if (self.local_tdz.items[i]) {
                // A module root's seeded binding is visible (its cell is the engine's) from entry.
                if (self.local_hole.items[i] or self.local_visible.items[i]) return i;
                break;
            }
            if (!self.local_visible.items[i]) continue;
            return i;
        }
        // A forward-captured let/const is a cell from entry: a closure binds it before its line.
        if (!self.in_hoist and !names_have(self.forward_names, name)) return null;
        return self.find_hoist_slot(name);
    }

    // A use of a let/const before its line in its own function: the ReferenceError, raised
    // where the use executes (an unreached one costs nothing).
    // A switch's let past a case jump: the ReferenceError when the top value is the hole.
    fn emit_check_hole(self: *Compiler, name: []const u8) Error!void {
        try self.emit(.check_hole, try self.add_constant(.{ .bytes = name }));
    }

    // Before a write to (or an update of) `slot`: a switch's let still holding the hole throws.
    fn check_slot_hole(self: *Compiler, slot: u32, name: []const u8) Error!void {
        if (!self.local_maybe_hole.items[slot]) return;
        try self.emit(if (self.local_boxed.items[slot]) .load_cell else .load_local, slot);
        try self.emit_check_hole(name);
        try self.emit(.pop, 0);
    }

    fn emit_throw_tdz(self: *Compiler, name: []const u8) Error!void {
        try self.emit(.throw_tdz, try self.add_constant(.{ .bytes = name }));
    }

    // Read or write a boxed capture; one whose cell was born holding the hole goes through the
    // checked op, which packs the name constant above the capture index.
    fn emit_load_capture_cell(self: *Compiler, index: u32, name: []const u8) Error!void {
        assert(self.captures.items[index].is_cell);
        if (!self.captures.items[index].tdz) return self.emit(.load_capture_cell, index);
        try self.emit(.load_capture_cell_tdz, try self.tdz_operand(index, name));
    }

    fn emit_store_capture_cell(self: *Compiler, index: u32, name: []const u8) Error!void {
        assert(self.captures.items[index].is_cell);
        if (!self.captures.items[index].tdz) return self.emit(.store_capture_cell, index);
        try self.emit(.store_capture_cell_tdz, try self.tdz_operand(index, name));
    }

    fn tdz_operand(self: *Compiler, index: u32, name: []const u8) Error!u32 {
        comptime assert(limits.capture_max <= 1 << 16 and limits.const_pool_max <= 1 << 16);
        assert(index < limits.capture_max);
        const c = try self.add_constant(.{ .bytes = name });
        return c << 16 | index;
    }

    fn add_capture(self: *Compiler, cap: Capture) Error!u32 {
        for (self.captures.items, 0..) |existing, i| {
            if (std.meta.eql(existing.src, cap.src)) {
                assert(existing.is_cell == cap.is_cell); // flags are src-deterministic
                assert(existing.from_import == cap.from_import);
                assert(existing.from_const == cap.from_const);
                assert(existing.tdz == cap.tdz);
                return @intCast(i);
            }
        }
        if (self.captures.items.len >= limits.capture_max) return error.TooManyCaptures;
        const index: u32 = @intCast(self.captures.items.len);
        try self.captures.append(self.arena, cap);
        return index;
    }

    fn capture_is_cell(self: *const Compiler, index: u32) bool {
        return self.captures.items[index].is_cell;
    }

    fn add_proto(self: *Compiler, proto: bc.FnProto) Error!u32 {
        if (self.protos.items.len >= limits.proto_max) return error.TooManyProtos;
        const index: u32 = @intCast(self.protos.items.len);
        try self.protos.append(self.arena, proto);
        return index;
    }

    fn finish(self: *const Compiler) Error!bc.Chunk {
        // The global inline cache: one slot per constant, all unresolved until the
        // VM warms them. Sizing to the full pool means a load/store_global operand
        // (a name-constant index) is always an in-bounds cache index.
        const global_ic = try self.arena.alloc(u32, self.constants.items.len);
        @memset(global_ic, bc.global_ic_unresolved);
        // The interned-string cache: one slot per constant, all null until make_string
        // warms them. Sized to the full pool so a make_string operand is always in bounds.
        const string_ic = try self.arena.alloc(?*value.String, self.constants.items.len);
        @memset(string_ic, null);
        return .{
            .code = self.code.items,
            .constants = self.constants.items,
            .protos = self.protos.items,
            .local_count = @intCast(self.locals.items.len),
            .global_ic = global_ic,
            .prop_ic = self.prop_ic.items, // already unresolved-initialized per site
            .string_ic = string_ic,
            .call_sites = self.call_sites.items,
            .call_text = self.call_text.items,
        };
    }

    fn compile_stmt(self: *Compiler, stmt: ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            .var_decl => |decl| {
                // A top-level let/const leaves its TDZ once its initializer has compiled.
                defer if (!decl.is_var and self.scope_depth == 0) {
                    _ = self.pending_lexicals.remove(decl.name);
                };
                if (decl.value) |v| self.set_name_hint(v, decl.name);
                const top_local = self.enclosing == null and self.top_level_locals;
                const top_global = self.enclosing == null and
                    !self.top_level_locals and
                    !self.module_env and
                    !decl.is_synthetic and
                    (decl.is_var or self.scope_depth == 0) and
                    // Inside a catch block a var naming the catch binding writes that binding.
                    !(decl.is_var and self.resolve_local(decl.name) != null);
                const module_root = self.module_env and self.enclosing == null;
                // A block-scoped let/const claims the slot its block
                // prescanned; the initializer compiles while the slot is
                // still in its TDZ, so `let z = z` is the spec's error.
                if (!decl.is_var and !decl.is_synthetic and !top_global) {
                    if (self.peek_tdz_slot(decl.name)) |slot| {
                        if (decl.value) |expr| {
                            try self.compile_expr(expr, 0);
                        } else {
                            try self.emit(.push_undef, 0);
                        }
                        self.local_tdz.items[slot] = false;
                        self.local_visible.items[slot] = true;
                        self.local_const.items[slot] = decl.is_const;
                        const op: bc.Op = if (self.local_boxed.items[slot])
                            .store_cell
                        else
                            .store_local;
                        try self.emit(op, slot);
                        return;
                    }
                }
                // A store here would clobber a prior `x = 5;` write - and
                // on a seeded module slot, the cell importers share.
                if (decl.value == null and decl.is_var and
                    (top_local or top_global or module_root))
                {
                    if (top_local) {
                        // Redeclaring an EXISTING const binding must never
                        // strip its const-ness (`const c; var c;` errors); a
                        // fresh declare is its own first binding.
                        if (self.resolve_local(decl.name)) |slot| {
                            if (self.local_const.items[slot]) return error.AssignToConst;
                        } else {
                            _ = try self.declare_local(decl.name, decl.is_const);
                        }
                    }
                    return;
                }
                if (decl.value) |expr| {
                    try self.compile_expr(expr, 0);
                } else {
                    try self.emit(.push_undef, 0);
                }
                // A top-level `var` is a global so it persists across REPL lines and (in
                // the subset's spec model) is a globalThis property; a script run with no
                // functions makes it a frame LOCAL instead (top_level_locals) for speed.
                // Inside a function it is always a frame local.
                if (top_global) {
                    if (decl.is_const) try self.const_globals.append(self.arena, decl.name);
                    try self.emit(.store_global, try self.add_constant(.{ .bytes = decl.name }));
                } else {
                    // The declaration line claims a hoist-shared prologue slot (flipping it
                    // visible) before declaring fresh, so the binding stays the one cell the
                    // hoisted closures captured at entry.
                    const existing = self.resolve_local(decl.name) orelse
                        self.find_hoist_slot(decl.name);
                    if (existing) |slot| {
                        if (self.local_const.items[slot] and self.local_visible.items[slot]) {
                            return error.AssignToConst;
                        }
                        self.local_visible.items[slot] = true;
                    }
                    const slot = existing orelse
                        try self.declare_local(decl.name, decl.is_const);
                    self.local_const.items[slot] = decl.is_const;
                    // `var x;` assigns nothing: a parameter, an earlier value, or a loop's last
                    // value stays (a fresh slot already starts undefined). A boxed var keeps
                    // its store, which makes the cell its captures share - unless it is a
                    // parameter, whose cell the entry prologue already made.
                    if (decl.value == null and decl.is_var and
                        (!self.local_boxed.items[slot] or slot < self.param_slots or self.is_predeclared_boxed(slot)))
                    {
                        // Take back the undefined pushed above: it was the last op emitted.
                        const last = self.code.pop().?;
                        assert(last.op == .push_undef);
                        return;
                    }
                    // A module root and a hoist-shared binding write THROUGH the cell
                    // (init_cell would sever the captures a hoisted declaration took at
                    // entry); any other boxed var re-cells so a loop re-entry gets a
                    // fresh binding.
                    if (self.local_boxed.items[slot]) {
                        const through = module_root or self.is_hoist_name(decl.name) or
                            self.is_predeclared_boxed(slot) or (slot < self.param_slots and !self.param_exprs);
                        try self.emit(if (through) .store_cell else .init_cell, slot);
                    } else {
                        try self.emit(.store_local, slot);
                    }
                }
            },
            .expr => |expr| try self.compile_discard(expr, 0),
            // The engine seeds import slots before the first instruction;
            // outside module_env reaching these arms is a bug - stay loud.
            .import_decl => if (!self.module_env) return error.Unimplemented,
            .export_decl => |e| {
                if (!self.module_env) return error.Unimplemented;
                switch (e.*) {
                    .decl, .default_decl => |inner| try self.compile_stmt(inner.*, depth + 1),
                    .default_expr => |expr| {
                        const slot = self.resolve_local(default_export_name).?;
                        assert(self.local_boxed.items[slot]);
                        try self.compile_expr(expr, depth + 1);
                        try self.emit(.store_cell, slot);
                    },
                    .named, .named_from => {}, // meta-only; no code
                }
            },
            .block => |b| {
                // A lowering wrapper (scoped=false) is scope-transparent: its
                // statements belong to the ENCLOSING lexical scope.
                if (!b.scoped) {
                    for (b.stmts) |s| try self.compile_stmt(s, depth + 1);
                    return;
                }
                const sc = try self.enter_scope(b.stmts);
                for (b.stmts) |s| try self.compile_stmt(s, depth + 1);
                self.exit_scope(sc);
            },
            .while_ => |w| try self.compile_while(w, depth),
            .do_while => |dw| try self.compile_do_while(dw, depth),
            .for_ => |f| {
                const init_stmts: []const ast.Stmt =
                    if (f.init) |i| i[0..1] else &.{};
                const sc = try self.enter_scope(init_stmts);
                try self.compile_for(f, depth);
                self.exit_scope(sc);
            },
            .if_ => |i| try self.compile_if(i, depth),
            .return_ => |val| {
                // `return` is only meaningful inside a function (enclosing != null);
                // at the top level it is a syntax error. Inside a finalizer it
                // is a loud v1 restriction (a finally that overrides the
                // completion is not modeled).
                if (self.enclosing == null) return error.ReturnOutsideFunction;
                if (self.finalizer_depth > 0) return error.Unimplemented;
                if (val) |v| try self.compile_expr(v, depth + 1) else try self.emit(.push_undef, 0);
                // The operand is already on the stack; every active finalizer
                // runs (innermost first) before the frame returns, and every
                // for-of left closes its iterator. The armed handlers die with
                // the frame (they carry its fp).
                try self.unwind(0, 0);
                try self.emit(.return_, 0);
            },
            // At the top level of a function/program the hoist pre-pass
            // already bound it (callable before its line); inside a lexical
            // BLOCK it binds here, at its statement position, alongside the
            // block's let/const (forward calls within a block are a
            // documented divergence).
            .fn_decl => |func| {
                if (self.scope_depth > self.switch_scopes) try self.emit_fn_decl(func.*, depth);
            },
            .throw_ => |operand| {
                // Evaluate the value, then throw it: the op pops it and unwinds.
                try self.compile_expr(operand, depth + 1);
                try self.emit(.throw_, 0);
            },
            .try_ => |t| try self.compile_try(t, depth),
            .switch_ => |sw| try self.compile_switch(sw, depth),
            .label => |label| try self.compile_label(label, depth),
            .break_ => |label| {
                if (label) |name| {
                    const target = self.find_label(name) orelse return error.IllegalBreak;
                    try self.unwind(target.try_depth, target.break_level + 1);
                    try self.pop_crossed_switches(target.switch_depth);
                    const j = try self.emit_jump(.jump);
                    try self.labeled_break_sites.append(self.arena, .{ .name = name, .index = j });
                    return;
                }
                // A break outside any switch/loop is a syntax error; else emit a forward jump
                // (target patched to the enclosing region's end) and record it.
                if (self.break_depth == 0) return error.IllegalBreak;
                try self.unwind(self.break_try_depth, self.break_depth);
                const j = try self.emit_jump(.jump);
                try self.break_sites.append(self.arena, j);
            },
            .continue_ => |label| {
                if (label) |name| {
                    const target = self.find_label(name) orelse return error.IllegalContinue;
                    if (!target.is_loop) return error.IllegalContinue;
                    try self.unwind(target.try_depth, target.break_level + 2);
                    try self.pop_crossed_switches(target.switch_depth);
                    const j = try self.emit_jump(.jump);
                    try self.labeled_continue_sites.append(
                        self.arena,
                        .{ .name = name, .index = j },
                    );
                    return;
                }
                // A continue outside any loop is a syntax error; else pop the discriminant of
                // every switch it crosses on the way out (those pushes would otherwise leak on
                // the value stack), then emit a jump recorded for the nearest enclosing loop to
                // patch to its continue target.
                if (self.continue_depth == 0) return error.IllegalContinue;
                // An unlabeled continue stays in its innermost loop, so it leaves no for-of.
                try self.unwind(self.loop_try_depth, std.math.maxInt(u32));
                assert(self.switch_depth >= self.loop_switch_depth);
                var crossed = self.switch_depth - self.loop_switch_depth;
                while (crossed > 0) : (crossed -= 1) try self.emit(.pop, 0);
                const j = try self.emit_jump(.jump);
                try self.continue_sites.append(self.arena, j);
            },
        }
    }

    fn find_label(self: *const Compiler, name: []const u8) ?LabelRegion {
        var i = self.labels.items.len;
        while (i > self.label_floor) {
            i -= 1;
            const label = self.labels.items[i];
            if (std.mem.eql(u8, label.name, name)) return label;
        }
        return null;
    }

    fn pop_crossed_switches(self: *Compiler, target_switch_depth: u32) Error!void {
        assert(self.switch_depth >= target_switch_depth);
        var crossed = self.switch_depth - target_switch_depth;
        while (crossed > 0) : (crossed -= 1) try self.emit(.pop, 0);
    }

    const Finalizer = struct { stmts: []const ast.Stmt, owner_depth: u32 };

    // A jump that exits try regions discards each armed handler on the way out AND runs the
    // region's finalizer right after its pop (innermost first), so `break`/`continue`/`return`
    // through try/finally observe the spec's cleanup order. The finalizer stack itself is
    // restored by the enclosing compile_try_finally - only CODE is emitted here.
    // A jump leaving regions down to try depth `target_try_depth` and breakable level `floor`:
    // innermost first, each for-of left (level >= floor) closes its iterator, and each try region
    // left pops its handler and runs its finalizer, so a for-of inside a try closes before the
    // try's finally runs and one outside it closes after.
    fn unwind(self: *Compiler, target_try_depth: u32, floor: u32) Error!void {
        assert(self.try_depth >= target_try_depth);
        var td = self.try_depth;
        var ci = self.closers.items.len;
        var fi = self.finalizers.items.len;
        while (true) {
            while (ci > self.closer_floor and self.closers.items[ci - 1].level >= floor and
                self.closers.items[ci - 1].try_depth == td)
            {
                ci -= 1;
                try self.compile_expr(self.closers.items[ci].state, 0);
                try self.emit(.iter_close, 0);
            }
            if (td == target_try_depth) break;
            try self.emit(.pop_handler, 0);
            while (fi > 0 and self.finalizers.items[fi - 1].owner_depth == td) {
                fi -= 1;
                try self.compile_finalizer(self.finalizers.items[fi].stmts, 0);
            }
            td -= 1;
        }
    }

    fn compile_label(self: *Compiler, label: ast.Stmt.Label, depth: u32) Error!void {
        if (self.find_label(label.name) != null) return error.IllegalBreak;
        const break_base = self.labeled_break_sites.items.len;
        const continue_base = self.labeled_continue_sites.items.len;
        try self.labels.append(self.arena, .{
            .name = label.name,
            .is_loop = label.is_loop,
            .switch_depth = self.switch_depth,
            .try_depth = self.try_depth,
            .break_level = self.break_depth,
        });
        const pending_base = self.pending_loop_labels.items.len;
        if (label.is_loop) try self.pending_loop_labels.append(self.arena, label.name);
        try self.compile_stmt(label.body.*, depth + 1);
        if (self.pending_loop_labels.items.len > pending_base) {
            self.pending_loop_labels.shrinkRetainingCapacity(pending_base);
        }
        _ = self.labels.pop();
        self.patch_labeled_breaks(label.name, break_base);
        self.discard_unpatched_continues(label.name, continue_base);
    }

    fn patch_labeled_breaks(self: *Compiler, name: []const u8, base: usize) void {
        var write = base;
        for (self.labeled_break_sites.items[base..]) |site| {
            if (std.mem.eql(u8, site.name, name)) {
                self.patch_jump(site.index);
            } else {
                self.labeled_break_sites.items[write] = site;
                write += 1;
            }
        }
        self.labeled_break_sites.shrinkRetainingCapacity(write);
    }

    fn patch_labeled_continues(self: *Compiler, name: []const u8, base: usize, target: u32) void {
        var write = base;
        for (self.labeled_continue_sites.items[base..]) |site| {
            if (std.mem.eql(u8, site.name, name)) {
                self.patch_jump_to(site.index, target);
            } else {
                self.labeled_continue_sites.items[write] = site;
                write += 1;
            }
        }
        self.labeled_continue_sites.shrinkRetainingCapacity(write);
    }

    fn discard_unpatched_continues(self: *Compiler, name: []const u8, base: usize) void {
        var write = base;
        for (self.labeled_continue_sites.items[base..]) |site| {
            if (!std.mem.eql(u8, site.name, name)) {
                self.labeled_continue_sites.items[write] = site;
                write += 1;
            }
        }
        self.labeled_continue_sites.shrinkRetainingCapacity(write);
    }

    // A `switch`: the discriminant is compiled once and LEFT on the stack for the whole
    // statement; a single trailing pop drops it on every normal/break/fall-through path. An
    // early return/throw unwinds the value stack to frame.value_base, which drops that
    // discriminant exactly once and skips the trailing pop - no double-drop, no leak. The
    // dispatch chain compares the discriminant (dup'd) against each case test with === (eq)
    // and jumps to the matching body; a non-match falls to the next test, then to the default
    // body (or past every body). The bodies run in source order and fall through, so a missing
    // break is a fall-through. Lowers to existing ops only, so the two backends stay
    // byte-identical by construction.
    fn compile_switch(self: *Compiler, sw: ast.Stmt.Switch, depth: u32) Error!void {
        assert(sw.cases.len <= limits.switch_case_max);
        // The cases share one lexical scope: its lets are declared here, holding the hole, since
        // a case may jump past a let's line and still read it (the ReferenceError).
        const sc = LexScope{ .base = @intCast(self.locals.items.len) };
        self.scope_depth += 1;
        self.switch_scopes += 1;
        defer self.switch_scopes -= 1;
        for (sw.cases) |case| try self.scope_prescan(case.body, 0);
        var slot = sc.base;
        while (slot < self.locals.items.len) : (slot += 1) {
            self.local_maybe_hole.items[slot] = true;
            if (!self.local_boxed.items[slot]) {
                try self.emit(.push_hole, 0);
                try self.emit(.store_local, slot);
            }
        }
        defer self.exit_scope(sc);
        try self.compile_expr(sw.disc, depth + 1);
        // A case WITH a test gets a dispatch entry (its jump to the body is patched once the
        // body ip is known); a default clause has none - the default_jump after the chain
        // reaches it.
        const body_targets = try self.arena.alloc(u32, sw.cases.len);
        for (sw.cases, 0..) |case, i| {
            if (case.test_) |t| {
                try self.emit(.dup, 0);
                try self.compile_expr(t, depth + 1);
                try self.emit(.eq, 0);
                const skip = try self.emit_jump(.jump_if_false); // no match: try the next test
                body_targets[i] = try self.emit_jump(.jump); // match: jump to this body
                self.patch_jump(skip);
            }
        }
        // No test matched: jump to the default body, or past every body when there is none.
        const default_jump = try self.emit_jump(.jump);
        const break_base = self.break_sites.items.len;
        self.break_depth += 1;
        const break_try_save = self.break_try_depth;
        self.break_try_depth = self.try_depth;
        // The discriminant is live on the value stack across every case body; a continue in a
        // body must pop it on the way out to the enclosing loop.
        self.switch_depth += 1;
        for (sw.cases, 0..) |case, i| {
            if (case.test_ != null) self.patch_jump(body_targets[i]);
            if (sw.default_index) |d| if (d == i) self.patch_jump(default_jump);
            for (case.body) |s| try self.compile_stmt(s, depth + 1);
        }
        self.switch_depth -= 1;
        self.break_depth -= 1;
        self.break_try_depth = break_try_save;
        if (sw.default_index == null) self.patch_jump(default_jump);
        // Patch every break emitted in this switch's bodies to here (the pop), then forget
        // them - they belong to this switch only.
        for (self.break_sites.items[break_base..]) |j| self.patch_jump(j);
        self.break_sites.shrinkRetainingCapacity(break_base);
        assert(self.break_sites.items.len == break_base); // this switch's breaks are all trimmed
        try self.emit(.pop, 0); // drop the discriminant on the normal/break/fall path
    }

    // A try/catch (a try with a finally clause, or a try with no catch, returns Unimplemented).
    // push_handler opens the region over the try block; pop_handler discards it on normal
    // completion, then a jump skips the catch. The catch entry binds the thrown value (the
    // unwind pushed it): a NAMED binding is a frame local that reuses an existing same-name slot
    // or declares a fresh one (the no-block-scope subset, matching the register backend's
    // dedup); a BARE catch discards it with pop.
    fn compile_try(self: *Compiler, t: *const ast.Stmt.Try, depth: u32) Error!void {
        if (t.finally_block) |fin| return self.compile_try_finally(t, fin, depth);
        try self.compile_try_catch(t, depth);
    }

    fn compile_try_catch(self: *Compiler, t: *const ast.Stmt.Try, depth: u32) Error!void {
        const catch_block = t.catch_block orelse return error.Unimplemented; // a catch is required
        const push_idx = try self.emit_jump(.push_handler); // operand = catch_pc, patched below
        self.try_depth += 1;
        for (t.block) |s| try self.compile_stmt(s, depth + 1);
        self.try_depth -= 1;
        try self.emit(.pop_handler, 0);
        const end_jump = try self.emit_jump(.jump);
        self.patch_jump(push_idx); // catch_pc = the catch entry
        // A named catch binding is its own binding, scoped to its catch block: a fresh slot (never
        // a same-name var's, so `catch (e) { var e = 2 }` writes the catch's e and leaves the
        // function's) that shadows every other binding of its name there, whatever the slot
        // order, and is dead after the block.
        var shadowed: std.ArrayList(u32) = .empty;
        var catch_slot: ?u32 = null;
        if (t.catch_binding) |name| {
            for (self.locals.items, 0..) |n, i| {
                if (self.local_dead.items[i] or !std.mem.eql(u8, n, name)) continue;
                self.local_dead.items[i] = true;
                try shadowed.append(self.arena, @intCast(i));
            }
            const slot = try self.declare_local(name, false);
            catch_slot = slot;
            // A boxed catch binding boxes the thrown value into a fresh cell.
            try self.emit(if (self.local_boxed.items[slot]) .init_cell else .store_local, slot);
        } else {
            try self.emit(.pop, 0);
        }
        for (catch_block) |s| try self.compile_stmt(s, depth + 1);
        if (catch_slot) |slot| {
            self.local_dead.items[slot] = true;
            for (shadowed.items) |i| self.local_dead.items[i] = false;
        }
        self.patch_jump(end_jump);
    }

    // try/finally: an OUTER handler guards the whole try[/catch]; the
    // finalizer compiles INLINE on the normal path and again on the outer
    // catch path (run, then RETHROW the caught value still on the stack).
    // Jumps that exit the region get their own inline copy (unwind),
    // so every exit runs the finalizer exactly once.
    fn compile_try_finally(
        self: *Compiler,
        t: *const ast.Stmt.Try,
        fin: []const ast.Stmt,
        depth: u32,
    ) Error!void {
        assert(t.finally_block != null);
        const outer_push = try self.emit_jump(.push_handler);
        self.try_depth += 1;
        try self.finalizers.append(self.arena, .{ .stmts = fin, .owner_depth = self.try_depth });
        if (t.catch_block != null) {
            try self.compile_try_catch(t, depth);
        } else {
            for (t.block) |s| try self.compile_stmt(s, depth + 1);
        }
        _ = self.finalizers.pop();
        self.try_depth -= 1;
        try self.emit(.pop_handler, 0);
        try self.compile_finalizer(fin, depth);
        const end_jump = try self.emit_jump(.jump);
        self.patch_jump(outer_push); // the thrown value is on the stack here
        try self.compile_finalizer(fin, depth);
        try self.emit(.throw_, 0); // rethrow: the finalizer left the value in place
        self.patch_jump(end_jump);
    }

    // A finalizer body compiles with the jump surface CLOSED: bare break and
    // continue see no enclosing region, outer labels sit below the floor, and
    // `return` rejects - the finalizer runs to completion (or throws, which
    // per spec REPLACES the in-flight completion) on every path it is inlined.
    fn compile_finalizer(self: *Compiler, fin: []const ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        self.finalizer_depth += 1;
        const saved_break = self.break_depth;
        const saved_continue = self.continue_depth;
        const saved_floor = self.label_floor;
        const saved_closer_floor = self.closer_floor;
        self.break_depth = 0;
        self.continue_depth = 0;
        self.label_floor = self.labels.items.len;
        self.closer_floor = self.closers.items.len;
        defer {
            self.finalizer_depth -= 1;
            self.break_depth = saved_break;
            self.continue_depth = saved_continue;
            self.label_floor = saved_floor;
            self.closer_floor = saved_closer_floor;
        }
        for (fin) |s| try self.compile_stmt(s, depth + 1);
    }

    // Compiles the last direct top-level statement so it LEAVES its completion
    // value on the stack (halt captures it; the REPL echoes it). A bare expression
    // or assignment yields its value; `var x = init` yields init re-loaded from where
    // it was stored (the global, or the script-mode frame local); a declaration without
    // init, a loop, an if, or a block yields undefined.
    fn emit_completion(self: *Compiler, stmt: ast.Stmt) Error!void {
        assert(self.enclosing == null);
        switch (stmt) {
            .expr => |expr| try self.compile_expr(expr, 0),
            .var_decl => |decl| {
                assert(decl.name.len > 0);
                try self.compile_stmt(stmt, 0);
                if (decl.value == null) {
                    try self.emit(.push_undef, 0);
                    return;
                }
                // Re-load the binding the same way compile_stmt stored it;
                // a boxed slot derefs (load_local would surface the CELL).
                if (self.top_level_locals or decl.is_synthetic or self.module_env) {
                    const slot = self.resolve_local(decl.name).?;
                    const boxed = self.module_env and self.local_boxed.items[slot];
                    try self.emit(if (boxed) .load_cell else .load_local, slot);
                } else {
                    const name_c = try self.add_constant(.{ .bytes = decl.name });
                    try self.emit(self.load_global_op(decl.name), name_c);
                }
            },
            else => {
                try self.compile_stmt(stmt, 0);
                try self.emit(.push_undef, 0);
            },
        }
    }

    // Enter a loop's break/continue region: record the site-stack bases and bump both depths.
    // The matching exit_loop patches this loop's break sites to the loop end and its continue
    // sites to `continue_target`, then trims both back. break/continue inside the body append
    // to these stacks; a nested loop/switch claims its own base, so each region patches only
    // its own sites (LIFO).
    const LoopRegion = struct {
        break_base: usize,
        continue_base: usize,
        switch_save: u32,
        break_try_save: u32,
        loop_try_save: u32,
    };

    fn enter_loop(self: *Compiler) LoopRegion {
        const region: LoopRegion = .{
            .break_base = self.break_sites.items.len,
            .continue_base = self.continue_sites.items.len,
            .switch_save = self.loop_switch_depth,
            .break_try_save = self.break_try_depth,
            .loop_try_save = self.loop_try_depth,
        };
        self.break_depth += 1;
        self.continue_depth += 1;
        // A continue inside this loop measures crossed switches from HERE (no switch of an
        // OUTER loop is between this loop and a continue in it); crossed trys likewise.
        self.loop_switch_depth = self.switch_depth;
        self.break_try_depth = self.try_depth;
        self.loop_try_depth = self.try_depth;
        return region;
    }

    // Patch this loop's continue sites to `continue_target` and its break sites to the current
    // end (the loop exit), then trim both stacks and drop the depths. Called after the back-edge
    // is emitted, so the loop end is where break should land.
    fn exit_loop(self: *Compiler, region: LoopRegion, continue_target: u32) void {
        self.break_depth -= 1;
        self.continue_depth -= 1;
        self.loop_switch_depth = region.switch_save;
        self.break_try_depth = region.break_try_save;
        self.loop_try_depth = region.loop_try_save;
        for (self.continue_sites.items[region.continue_base..]) |j| {
            self.patch_jump_to(j, continue_target);
        }
        self.continue_sites.shrinkRetainingCapacity(region.continue_base);
        for (self.break_sites.items[region.break_base..]) |j| self.patch_jump(j);
        self.break_sites.shrinkRetainingCapacity(region.break_base);
        assert(self.continue_sites.items.len == region.continue_base);
        assert(self.break_sites.items.len == region.break_base);
    }

    // The label chain naming the loop being compiled; the caller patches its
    // continues for EVERY name, then the chain is spent.
    fn consume_loop_labels(self: *Compiler) Error![]const []const u8 {
        const names = try self.arena.dupe([]const u8, self.pending_loop_labels.items);
        self.pending_loop_labels.clearRetainingCapacity();
        return names;
    }

    fn compile_while(self: *Compiler, w: ast.Stmt.While, depth: u32) Error!void {
        const label_names = try self.consume_loop_labels();
        const labeled_continue_base = self.labeled_continue_sites.items.len;
        const loop_start: u32 = @intCast(self.code.items.len);
        try self.compile_expr(w.cond, 0);
        const exit = try self.emit_jump(.jump_if_false);
        const region = self.enter_loop();
        if (w.iter_state) |state| try self.closers.append(self.arena, .{
            .state = state,
            .level = self.break_depth,
            .try_depth = self.try_depth,
        });
        try self.compile_stmt(w.body.*, depth + 1);
        if (w.iter_state != null) _ = self.closers.pop();
        try self.emit(.jump, loop_start);
        self.patch_jump(exit);
        // continue re-tests the condition: its target is the loop's cond test (loop_start).
        self.exit_loop(region, loop_start);
        for (label_names) |name| {
            self.patch_labeled_continues(name, labeled_continue_base, loop_start);
        }
    }

    // `do { body } while (cond)`: the body runs once, then a conditional back-edge repeats it
    // while cond stays truthy. continue jumps to the cond test (continue_target).
    fn compile_do_while(self: *Compiler, dw: ast.Stmt.DoWhile, depth: u32) Error!void {
        const label_names = try self.consume_loop_labels();
        const labeled_continue_base = self.labeled_continue_sites.items.len;
        const loop_start: u32 = @intCast(self.code.items.len);
        const region = self.enter_loop();
        try self.compile_stmt(dw.body.*, depth + 1);
        const continue_target: u32 = @intCast(self.code.items.len);
        try self.compile_expr(dw.cond, 0);
        // cond false: fall through to the exit; cond true: take the back-edge to the body.
        const exit = try self.emit_jump(.jump_if_false);
        try self.emit(.jump, loop_start);
        self.patch_jump(exit);
        self.exit_loop(region, continue_target);
        for (label_names) |name| {
            self.patch_labeled_continues(name, labeled_continue_base, continue_target);
        }
    }

    // CreatePerIterationEnvironment: each `let` the loop header declares gets a fresh binding per
    // iteration, holding the value it had - so a closure made in one iteration keeps that
    // iteration's value while the update steps the next one's. Only a captured (boxed) binding
    // needs it: an unboxed one is captured by value already. Emitted after the init and at the
    // continue target, before the update.
    fn per_iteration_copy(self: *Compiler, init: ?*const ast.Stmt) Error!void {
        const stmt = init orelse return;
        const decls: []const ast.Stmt = switch (stmt.*) {
            .var_decl => (stmt)[0..1],
            .block => |b| if (b.scoped) return else b.stmts,
            else => return,
        };
        for (decls) |d| switch (d) {
            .var_decl => |decl| if (!decl.is_var and !decl.is_synthetic) {
                const slot = self.resolve_local(decl.name) orelse continue;
                if (!self.local_boxed.items[slot]) continue;
                try self.emit(.load_cell, slot);
                try self.emit(.init_cell, slot);
            },
            else => {},
        };
    }

    fn compile_for(self: *Compiler, f: ast.Stmt.For, depth: u32) Error!void {
        const label_names = try self.consume_loop_labels();
        const labeled_continue_base = self.labeled_continue_sites.items.len;
        if (f.init) |init_stmt| try self.compile_stmt(init_stmt.*, depth + 1);
        try self.per_iteration_copy(f.init);
        const loop_start: u32 = @intCast(self.code.items.len);
        var exit: ?u32 = null;
        if (f.cond) |cond| {
            try self.compile_expr(cond, 0);
            exit = try self.emit_jump(.jump_if_false);
        }
        const region = self.enter_loop();
        try self.compile_stmt(f.body.*, depth + 1);
        // continue runs the update then re-tests: its target is the update (or the back-edge
        // when there is no update).
        const continue_target: u32 = @intCast(self.code.items.len);
        try self.per_iteration_copy(f.init);
        if (f.update) |update| try self.compile_discard(update, 0);
        try self.emit(.jump, loop_start);
        if (exit) |e| self.patch_jump(e);
        self.exit_loop(region, continue_target);
        for (label_names) |name| {
            self.patch_labeled_continues(name, labeled_continue_base, continue_target);
        }
    }

    fn compile_if(self: *Compiler, i: ast.Stmt.If, depth: u32) Error!void {
        try self.compile_expr(i.cond, 0);
        const else_jump = try self.emit_jump(.jump_if_false);
        try self.compile_stmt(i.then.*, depth + 1);
        if (i.else_) |else_stmt| {
            const end_jump = try self.emit_jump(.jump);
            self.patch_jump(else_jump);
            try self.compile_stmt(else_stmt.*, depth + 1);
            self.patch_jump(end_jump);
        } else {
            self.patch_jump(else_jump);
        }
    }

    // ++x / x++ / --x / x-- on a named binding. The step is numeric: `x - (-1)` for
    // ++ and `x - 1` for -- both coerce through ToNumber (unlike `+`, which would
    // concatenate). prefix leaves the new value on the stack, postfix the old.
    // A postfix ++/-- yields ToNumber of the old value, the one conversion the step makes (a
    // string `'3'++` yields the number 3, valueOf runs once): convert (`- 0`), then keep a copy.
    fn emit_postfix_old(self: *Compiler, u: ast.Expr.Update) Error!void {
        if (u.prefix) return;
        try self.emit(.push_const, try self.add_constant(.{ .number = 0 }));
        try self.emit(.sub, 0);
        try self.emit(.dup, 0);
    }

    // A hidden local the member update keeps its object, key or old value in (the stack VM has
    // no stack shuffles); its leading space keeps any script name from reaching it.
    fn update_temp(self: *Compiler, name: []const u8) Error!u32 {
        return self.resolve_local(name) orelse try self.declare_local(name, false);
    }

    // `o.p++` / `--o[k]`: the object and key evaluate once (both before any temp is written, so
    // a nested update in the key finishes first); the read is ToNumber'd once (`- 0`); the
    // write stores old - delta; the value is the old (postfix) or new (prefix) number.
    fn compile_update_member(self: *Compiler, u: ast.Expr.UpdateMember, depth: u32) Error!void {
        const delta: f64 = if (u.inc) -1 else 1;
        try self.compile_expr(u.object, depth + 1);
        if (u.key) |k| try self.compile_expr(k, depth + 1);
        const t_key: ?u32 = if (u.key != null) try self.update_temp(" upd.key") else null;
        if (t_key) |t| try self.emit(.store_local, t);
        const t_obj = try self.update_temp(" upd.obj");
        try self.emit(.store_local, t_obj);
        // The read and the write each get their own cache site: a site a read warmed would let
        // the write's cached fast path skip the writability check (a frozen `o.v++` must not
        // write).
        const site: u32 = if (u.key == null) try self.add_prop_site(u.name) else 0;
        const set_site: u32 = if (u.key == null) try self.add_prop_site(u.name) else 0;
        try self.emit(.load_local, t_obj);
        if (t_key) |t| {
            try self.emit(.load_local, t);
            try self.emit(.get_index, 0);
        } else try self.emit(.get_prop, site);
        try self.emit(.push_const, try self.add_constant(.{ .number = 0 }));
        try self.emit(.sub, 0);
        const t_old = try self.update_temp(" upd.old");
        try self.emit(.store_local, t_old);
        try self.emit(.load_local, t_obj);
        if (t_key) |t| try self.emit(.load_local, t);
        try self.emit(.load_local, t_old);
        try self.emit(.push_const, try self.add_constant(.{ .number = delta }));
        try self.emit(.sub, 0);
        if (t_key != null) try self.emit(.set_index, 0) else try self.emit(.set_prop, set_site);
        if (!u.prefix) {
            try self.emit(.pop, 0);
            try self.emit(.load_local, t_old);
        }
    }

    fn compile_update(self: *Compiler, u: ast.Expr.Update) Error!void {
        const delta: f64 = if (u.inc) -1 else 1;
        switch (try self.resolve(u.target)) {
            .local => |slot| {
                if (self.local_import.items[slot]) return error.AssignToImport;
                if (self.local_const.items[slot]) return error.AssignToConst;
                try self.check_slot_hole(slot, u.target);
                const boxed = self.local_boxed.items[slot];
                try self.emit(if (boxed) .load_cell else .load_local, slot);
                try self.emit_postfix_old(u);
                try self.emit(.push_const, try self.add_constant(.{ .number = delta }));
                try self.emit(.sub, 0);
                if (u.prefix) try self.emit(.dup, 0);
                try self.emit(if (boxed) .store_cell else .store_local, slot);
            },
            // ++/-- on a captured-and-assigned binding mutates the shared cell.
            .capture => |index| {
                if (!self.capture_is_cell(index)) return error.AssignToNonLocal;
                if (self.captures.items[index].from_import) return error.AssignToImport;
                if (self.module_env and self.captures.items[index].from_const)
                    return error.AssignToConst;
                try self.emit_load_capture_cell(index, u.target);
                try self.emit_postfix_old(u);
                try self.emit(.push_const, try self.add_constant(.{ .number = delta }));
                try self.emit(.sub, 0);
                if (u.prefix) try self.emit(.dup, 0);
                try self.emit_store_capture_cell(index, u.target);
            },
            // ++/-- before the declaration's line reads the binding first: the ReferenceError.
            .tdz => {
                try self.emit_throw_tdz(u.target);
                try self.emit(.push_undef, 0); // the (unreached) result keeps the stack shape
            },
            // ++/-- on a named function expression's own name: the value steps, the binding
            // stays (a sloppy write to it is dropped).
            .self => {
                try self.emit(.load_self, 0);
                try self.emit_postfix_old(u);
                try self.emit(.push_const, try self.add_constant(.{ .number = delta }));
                try self.emit(.sub, 0);
                if (u.prefix) try self.emit(.dup, 0);
                try self.emit(.pop, 0);
            },
            .global => {
                if (self.is_const_global(u.target)) return error.AssignToConst;
                const target_c = try self.add_constant(.{ .bytes = u.target });
                try self.emit(self.load_global_op(u.target), target_c);
                try self.emit_postfix_old(u);
                try self.emit(.push_const, try self.add_constant(.{ .number = delta }));
                try self.emit(.sub, 0);
                if (u.prefix) try self.emit(.dup, 0);
                try self.emit(.store_global, try self.add_constant(.{ .bytes = u.target }));
            },
        }
    }

    // `delete operand`. A property reference removes the own key and yields true; a bare
    // identifier is a binding (not deletable) and yields false WITHOUT evaluating it; any other
    // operand is not a reference, so it is evaluated for effect, discarded, and yields true.
    fn compile_delete(self: *Compiler, operand: *const ast.Expr, depth: u32) Error!void {
        switch (operand.*) {
            .member => |m| {
                try self.compile_expr(m.object, depth + 1);
                // The operand is a property-IC site (its .atom carries the key), matching
                // get_prop/set_prop, so the VM reads the atom from chunk.prop_ic[site].
                try self.emit(.delete_prop, try self.add_prop_site(m.name));
            },
            .index => |idx| {
                try self.compile_expr(idx.object, depth + 1);
                try self.compile_expr(idx.key, depth + 1);
                try self.emit(.delete_index, 0);
            },
            .ident => try self.emit(.push_false, 0), // a binding cannot be deleted
            // `delete a?.b` (delete through an optional chain) is unmodeled: the
            // generic arm below would evaluate-and-discard WITHOUT deleting, a
            // silent lie, so it rejects loudly instead.
            .opt_chain => return error.Unimplemented,
            else => {
                try self.compile_expr(operand, depth + 1);
                try self.emit(.pop, 0);
                try self.emit(.push_true, 0);
            },
        }
    }

    // Compile an assignment. keep=true leaves the value on the stack (assignment is an
    // expression); keep=false (a statement or for-update, where the value is discarded)
    // stores WITHOUT the dead dup the value-form needs - and the caller emits no pop, so a
    // statement assignment is one store instead of dup+store+pop. A `const` rejects the store.
    fn compile_assign(self: *Compiler, a: ast.Expr.Assign, depth: u32, keep: bool) Error!void {
        self.set_name_hint(a.value, a.name);
        assert(a.name.len > 0); // a resolvable target: the lexer never yields an empty identifier
        try self.compile_expr(a.value, depth + 1);
        switch (try self.resolve(a.name)) {
            .local => |slot| {
                if (self.local_import.items[slot]) return error.AssignToImport;
                if (self.local_const.items[slot]) return error.AssignToConst;
                try self.check_slot_hole(slot, a.name);
                if (keep) try self.emit(.dup, 0);
                // A boxed local mutates its shared cell in place; a plain local stores directly.
                const op: bc.Op = if (self.local_boxed.items[slot]) .store_cell else .store_local;
                try self.emit(op, slot);
            },
            // A captured-and-assigned binding is a shared cell: the write mutates it, visible to
            // the declaring frame. A by-value capture (never boxed) stays an illegal target.
            .capture => |index| {
                if (!self.capture_is_cell(index)) return error.AssignToNonLocal;
                const cap = self.captures.items[index];
                if (cap.from_import) return error.AssignToImport;
                // Scripts accept this write (const-ness does not survive
                // a script capture chain); only modules are stricter.
                if (self.module_env and cap.from_const) return error.AssignToConst;
                if (keep) try self.emit(.dup, 0);
                try self.emit_store_capture_cell(index, a.name);
            },
            .global => {
                if (self.is_const_global(a.name)) return error.AssignToConst;
                if (keep) try self.emit(.dup, 0);
                try self.emit(.store_global, try self.add_constant(.{ .bytes = a.name }));
            },
            // A named function expression's own name is immutable: in sloppy code the write is
            // silently dropped (the value stays the expression's result). Strict code's
            // TypeError is not modelled (the parser does not track strictness).
            .self => if (!keep) try self.emit(.pop, 0),
            // A write before the declaration's line: the value is evaluated, then the store is
            // the ReferenceError (PutValue on an uninitialized binding).
            .tdz => {
                try self.emit_throw_tdz(a.name);
                if (!keep) try self.emit(.pop, 0); // the (unreached) store's stack shape
            },
        }
    }

    // Compile an expression whose value is discarded (a statement or a for-update). An
    // assignment stores in place (no dup, no pop); any other expression leaves one value
    // that a single pop discards.
    fn compile_discard(self: *Compiler, expr: *const ast.Expr, depth: u32) Error!void {
        switch (expr.*) {
            .assign => |a| try self.compile_assign(a, depth, false),
            else => {
                try self.compile_expr(expr, depth);
                try self.emit(.pop, 0);
            },
        }
    }

    // Push an accessor entry's key as a stack value: the computed expression,
    // or the literal name as a string constant.
    fn compile_literal_key(self: *Compiler, p: ast.Expr.Property, depth: u32) Error!void {
        if (p.computed) |key_expr| {
            try self.compile_expr(key_expr, depth + 1);
            return;
        }
        assert(p.key.len > 0);
        const c = try self.add_constant(.{ .bytes = p.key });
        try self.emit(.make_string, c);
    }

    // A template concatenates its cooked chunks with each substitution ToString'd
    // (hint string: user toString/valueOf run in spec order, a throw propagates).
    // Every operand is a string, so the adds are pure concats; empty chunks are
    // skipped and an all-empty template still pushes "".
    fn compile_template(
        self: *Compiler,
        t: *const ast.Expr.Template,
        depth: u32,
    ) Error!void {
        assert(t.strings.len == t.exprs.len + 1);
        var have_base = false;
        for (t.exprs, 0..) |e, i| {
            if (t.strings[i].len > 0) {
                const c = try self.add_constant(.{ .bytes = t.strings[i] });
                try self.emit(.make_string, c);
                if (have_base) try self.emit(.add, 0);
                have_base = true;
            }
            try self.compile_expr(e, depth + 1);
            try self.emit(.to_string, 0);
            if (have_base) try self.emit(.add, 0);
            have_base = true;
        }
        const last = t.strings[t.exprs.len];
        if (last.len > 0 or !have_base) {
            const c = try self.add_constant(.{ .bytes = last });
            try self.emit(.make_string, c);
            if (have_base) try self.emit(.add, 0);
        }
    }

    // `f(a, ...xs)`: the callee shapes mirror the plain call arm; the arguments
    // land as ONE array (spreads splice through the array-literal path) and the
    // spread op re-expands it onto the ordinary call machinery.
    fn compile_call_spread(
        self: *Compiler,
        cs: *const ast.Expr.CallSpread,
        depth: u32,
    ) Error!void {
        assert(cs.array.* == .array);
        if (cs.callee.* == .member) {
            const m = cs.callee.member;
            try self.compile_expr(m.object, depth + 1);
            if (m.optional) try self.mark_opt_link();
            try self.emit(.dup, 0);
            try self.emit(.get_prop, try self.add_prop_site(m.name));
            try self.compile_expr(cs.array, depth + 1);
            try self.emit(.call_method_spread, 0);
            try self.note_call(cs.callee);
        } else if (cs.callee.* == .index) {
            const x = cs.callee.index;
            try self.compile_expr(x.object, depth + 1);
            if (x.optional) try self.mark_opt_link();
            try self.emit(.dup, 0);
            try self.compile_expr(x.key, depth + 1);
            try self.emit(.get_index, 0);
            try self.compile_expr(cs.array, depth + 1);
            try self.emit(.call_method_spread, 0);
            try self.note_call(cs.callee);
        } else if (cs.callee.* == .private_member) {
            const m = cs.callee.private_member;
            try self.compile_expr(m.object, depth + 1);
            if (m.optional) try self.mark_opt_link();
            try self.emit(.dup, 0);
            try self.emit(.make_string, try self.add_constant(.{ .bytes = m.name }));
            try self.emit(.private_get, 0);
            try self.compile_expr(cs.array, depth + 1);
            try self.emit(.call_method_spread, 0);
            try self.note_call(cs.callee);
        } else {
            try self.compile_expr(cs.callee, depth + 1);
            try self.compile_expr(cs.array, depth + 1);
            try self.emit(.call_spread, 0);
            try self.note_call(cs.callee);
        }
    }

    fn compile_expr(self: *Compiler, expr: *const ast.Expr, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (expr.*) {
            .number => |n| try self.emit(.push_const, try self.add_constant(.{ .number = n })),
            .string => |s| try self.emit(.make_string, try self.add_constant(.{ .bytes = s })),
            .template => |t| try self.compile_template(t, depth),
            .call_spread => |cs| try self.compile_call_spread(cs, depth),
            .boolean => |b| try self.emit(if (b) .push_true else .push_false, 0),
            .null_ => try self.emit(.push_null, 0),
            .undefined_ => try self.emit(.push_undef, 0),
            .ident => |name| switch (try self.resolve(name)) {
                .local => |slot| {
                    try self.emit(if (self.local_boxed.items[slot]) .load_cell else .load_local, slot);
                    if (self.local_maybe_hole.items[slot]) try self.emit_check_hole(name);
                },
                .capture => |index| if (self.capture_is_cell(index))
                    try self.emit_load_capture_cell(index, name)
                else
                    try self.emit(.load_capture, index),
                .self => try self.emit(.load_self, 0),
                .global => try self.emit(
                    self.load_global_op(name),
                    try self.add_constant(.{ .bytes = name }),
                ),
                .tdz => {
                    try self.emit_throw_tdz(name);
                    try self.emit(.push_undef, 0); // the (unreached) value keeps the stack shape
                },
            },
            .array => |elems| {
                var has_spread = false;
                for (elems) |elem| {
                    if (elem.* == .spread) has_spread = true;
                }
                if (!has_spread) {
                    for (elems) |elem| try self.compile_expr(elem, depth + 1);
                    try self.emit(.make_array, @intCast(elems.len));
                } else {
                    // A spread-bearing literal builds empty then appends per
                    // element, splicing each spread through the iterator protocol.
                    try self.emit(.make_array, 0);
                    for (elems) |elem| {
                        if (elem.* == .spread) {
                            try self.compile_expr(elem.spread, depth + 1);
                            try self.emit(.arr_extend, 0);
                        } else {
                            try self.compile_expr(elem, depth + 1);
                            try self.emit(.arr_push, 0);
                        }
                    }
                }
            },
            .member => |m| {
                try self.compile_expr(m.object, depth + 1);
                if (m.optional) try self.mark_opt_link();
                try self.emit(.get_prop, try self.add_prop_site(m.name));
            },
            .index => |idx| {
                try self.compile_expr(idx.object, depth + 1);
                // The link check precedes the key: `a?.[f()]` never runs f when
                // a is nullish.
                if (idx.optional) try self.mark_opt_link();
                try self.compile_expr(idx.key, depth + 1);
                try self.emit(.get_index, 0);
            },
            // The whole-chain short-circuit boundary: every `?.` link inside jumps
            // here, where the tested object is dropped for the chain's undefined.
            .opt_chain => |inner| {
                const start = self.opt_jumps.items.len;
                self.opt_chain_depth += 1;
                try self.compile_expr(inner, depth + 1);
                assert(self.opt_chain_depth > 0);
                self.opt_chain_depth -= 1;
                if (self.opt_jumps.items.len > start) {
                    const done = try self.emit_jump(.jump);
                    for (self.opt_jumps.items[start..]) |j| self.patch_jump(j);
                    try self.emit(.pop, 0);
                    try self.emit(.push_undef, 0);
                    self.patch_jump(done);
                    self.opt_jumps.shrinkRetainingCapacity(start);
                }
            },
            // The destructuring rest primitives (the parser lowers a pattern to plain AST and
            // emits these for a rest binding's initializer): evaluate the source, then the op
            // builds the remaining-elements array / remaining-props object.
            .array_rest => |ar| {
                try self.compile_expr(ar.source, depth + 1);
                try self.emit(.array_rest, ar.start);
            },
            .args_rest => |ar| {
                try self.compile_expr(ar.source, depth + 1);
                try self.emit(.args_rest, ar.start);
            },
            .obj_rest => |source| {
                try self.compile_expr(source, depth + 1);
                try self.emit(.obj_rest, 0);
            },
            // A spread element is consumed by the array-literal builder; anywhere
            // else it is out of the expression grammar.
            .spread => return error.Unimplemented,
            // A yield* outside statement position has no lowering context.
            .yield_star => return error.Unimplemented,
            .dstr_open => |source| {
                try self.compile_expr(source, depth + 1);
                try self.emit(.dstr_open, 0);
            },
            .delegate_open => |source| {
                try self.compile_expr(source, depth + 1);
                try self.emit(.delegate_open, 0);
            },
            .delegate_step => |source| {
                try self.compile_expr(source, depth + 1);
                try self.emit(.delegate_step, 0);
            },
            .dstr_elem => |at| {
                try self.compile_expr(at.source, depth + 1);
                try self.emit(.dstr_elem, at.start);
            },
            .dstr_rest => |at| {
                try self.compile_expr(at.source, depth + 1);
                try self.emit(.dstr_rest, at.start);
            },
            .iter_step => |at| {
                try self.compile_expr(at.state, depth + 1);
                try self.compile_expr(at.index, depth + 1);
                try self.emit(.iter_step, 0);
            },
            .for_in_keys => |source| {
                try self.compile_expr(source, depth + 1);
                try self.emit(.for_in_keys, 0);
            },
            .iter_close_abrupt => |source| {
                try self.compile_expr(source, depth + 1);
                try self.emit(.iter_close_abrupt, 0);
            },
            // A destructuring assignment is lowered to a block at statement position; a residual
            // one (used as a nested sub-expression value) has no codegen.
            .destructure_assign => return error.Unimplemented,
            .object => |props| {
                // The empty object is presized to the literal's arity, then each
                // property's value is compiled and folded in (init_prop leaves the
                // object on the stack). Computed and accessor entries push their
                // key as a value and fold through their own define ops.
                try self.emit(.make_object, @intCast(props.len));
                for (props) |p| {
                    if (p.value.* == .spread) {
                        try self.compile_expr(p.value.spread, depth + 1);
                        try self.emit(.obj_extend, 0);
                        continue;
                    }
                    if (p.kind != .init) {
                        try self.compile_literal_key(p, depth);
                        try self.compile_expr(p.value, depth + 1);
                        const setter: u32 = if (p.kind == .set) 1 else 0;
                        try self.emit(.init_accessor, setter);
                    } else if (p.computed) |key_expr| {
                        try self.compile_expr(key_expr, depth + 1);
                        try self.compile_expr(p.value, depth + 1);
                        if (is_anonymous_fn(p.value)) try self.emit(.name_fn, 0);
                        try self.emit(.define_index, 0);
                    } else {
                        self.set_name_hint(p.value, p.key);
                        try self.compile_expr(p.value, depth + 1);
                        try self.emit(.init_prop, try self.intern_atom(p.key));
                    }
                }
            },
            .set_prop => |sp| {
                try self.compile_expr(sp.object, depth + 1);
                try self.compile_expr(sp.value, depth + 1);
                try self.emit(.set_prop, try self.add_prop_site(sp.name));
            },
            .super_member => |name| {
                try self.emit(.make_string, try self.add_constant(.{ .bytes = name }));
                try self.emit(.super_get, 0);
            },
            .private_member => |m| {
                try self.compile_expr(m.object, depth + 1);
                if (m.optional) try self.mark_opt_link();
                try self.emit(.make_string, try self.add_constant(.{ .bytes = m.name }));
                try self.emit(.private_get, 0);
            },
            .private_set => |sp| {
                try self.compile_expr(sp.object, depth + 1);
                try self.emit(.make_string, try self.add_constant(.{ .bytes = sp.name }));
                try self.compile_expr(sp.value, depth + 1);
                try self.emit(.private_set, 0);
            },
            .private_has => |m| {
                try self.compile_expr(m.object, depth + 1);
                try self.emit(.make_string, try self.add_constant(.{ .bytes = m.name }));
                try self.emit(.private_has, 0);
            },
            .set_index => |si| {
                try self.compile_expr(si.object, depth + 1);
                try self.compile_expr(si.key, depth + 1);
                try self.compile_expr(si.value, depth + 1);
                try self.emit(.set_index, 0);
            },
            // A residual class expression (heritage, or a deep expression
            // position the statement lowering cannot reach) has no codegen yet.
            .class_expr => return error.Unimplemented,
            .class_member => |cm| {
                if (cm.kind == .heritage) {
                    try self.compile_expr(cm.target, depth + 1);
                    try self.compile_expr(cm.computed.?, depth + 1);
                    try self.emit(.class_heritage, 0);
                    return;
                }
                try self.compile_expr(cm.target, depth + 1);
                if (cm.computed) |key_expr| {
                    try self.compile_expr(key_expr, depth + 1);
                } else {
                    assert(cm.key.len > 0);
                    const c = try self.add_constant(.{ .bytes = cm.key });
                    try self.emit(.make_string, c);
                }
                try self.compile_expr(cm.value, depth + 1);
                const kind: u32 = switch (cm.kind) {
                    .method => 0,
                    .get => 1,
                    .set => 2,
                    .field, .heritage => return error.Unimplemented,
                };
                try self.emit(.class_define, kind);
            },
            .super_call => |args| {
                if (args.len > limits.call_args_max) return error.Unimplemented;
                for (args) |a| try self.compile_expr(a, depth + 1);
                try self.emit(.super_call, @intCast(args.len));
            },
            .super_forward => |args_obj| {
                try self.compile_expr(args_obj, depth + 1);
                try self.emit(.super_forward, 0);
            },

            .arrow => |arrow| try self.compile_arrow(arrow.*, depth),
            .func => |func| try self.compile_func(func.*, depth),
            .yield_ => |operand| {
                if (!self.in_generator) return error.YieldOutsideGenerator;
                if (self.try_depth > 0) return error.TryAcrossYield;
                // The yield op pops the value to the resumer; the resume pushes
                // the sent value back, so the yield expression's result is it.
                try self.compile_expr(operand, depth + 1);
                try self.emit(.yield, 0);
                // generator.return(v) resumes here asking to finish: close the for-of loops open
                // at this yield (no try can be, so there is no finalizer) and return v.
                const resumed = try self.emit_jump(.gen_return_check);
                try self.unwind(0, 0);
                try self.emit(.return_, 0);
                self.patch_jump(resumed);
            },
            .await_ => |operand| {
                if (!self.in_async) return error.AwaitOutsideAsync;
                if (self.try_depth > 0) return error.TryAcrossYield;
                // await suspends until the value settles; the resume pushes the
                // settled value, so the await expression's result is it.
                try self.compile_expr(operand, depth + 1);
                try self.emit(.await_, 0);
            },
            .call => |c| {
                assert(c.args.len <= limits.call_args_max);
                if (c.callee.* == .member) {
                    // Method call: keep the receiver for `this` by dup-ing it
                    // under the looked-up method. An optional receiver checks
                    // BEFORE the dup, so the chain arm pops exactly one value.
                    const m = c.callee.member;
                    try self.compile_expr(m.object, depth + 1);
                    if (m.optional) try self.mark_opt_link();
                    try self.emit(.dup, 0);
                    try self.emit(.get_prop, try self.add_prop_site(m.name));
                    for (c.args) |arg| try self.compile_expr(arg, depth + 1);
                    try self.emit(.call_method, @intCast(c.args.len));
                    try self.note_call(c.callee);
                } else if (c.callee.* == .index) {
                    // Computed method call obj[key](): keep the receiver for `this`, like a
                    // dotted method call - dup it under the looked-up method.
                    const x = c.callee.index;
                    try self.compile_expr(x.object, depth + 1);
                    if (x.optional) try self.mark_opt_link();
                    try self.emit(.dup, 0);
                    try self.compile_expr(x.key, depth + 1);
                    try self.emit(.get_index, 0);
                    for (c.args) |arg| try self.compile_expr(arg, depth + 1);
                    try self.emit(.call_method, @intCast(c.args.len));
                    try self.note_call(c.callee);
                } else if (c.callee.* == .private_member) {
                    // Private method call obj.#m(): the receiver is `this`,
                    // dup'd under the brand-checked read.
                    const m = c.callee.private_member;
                    try self.compile_expr(m.object, depth + 1);
                    if (m.optional) try self.mark_opt_link();
                    try self.emit(.dup, 0);
                    try self.emit(.make_string, try self.add_constant(.{ .bytes = m.name }));
                    try self.emit(.private_get, 0);
                    for (c.args) |arg| try self.compile_expr(arg, depth + 1);
                    try self.emit(.call_method, @intCast(c.args.len));
                    try self.note_call(c.callee);
                } else {
                    try self.compile_expr(c.callee, depth + 1);
                    for (c.args) |arg| try self.compile_expr(arg, depth + 1);
                    try self.emit(.call, @intCast(c.args.len));
                    try self.note_call(c.callee);
                }
            },
            .assign => |a| try self.compile_assign(a, depth, true),
            .unary => |u| {
                // `typeof x` on a bare identifier that resolves to a (possibly missing)
                // global must yield "undefined", not throw: load it without the throwing
                // load_global. Every other operand (and typeof of a local/capture) compiles
                // normally - those always resolve to a real binding.
                if (u.op == .typeof_ and u.operand.* == .ident) {
                    if (std.meta.activeTag(try self.resolve(u.operand.ident)) == .global) {
                        const c = try self.add_constant(.{ .bytes = u.operand.ident });
                        try self.emit(.load_global_or_undef, c);
                        try self.emit(.type_of, 0);
                        return;
                    }
                }
                // `delete` and `void` are not plain "evaluate then apply" unaries.
                if (u.op == .delete_) return self.compile_delete(u.operand, depth);
                if (u.op == .void_) {
                    // Evaluate the operand for effect, drop it, and yield undefined.
                    try self.compile_expr(u.operand, depth + 1);
                    try self.emit(.pop, 0);
                    try self.emit(.push_undef, 0);
                    return;
                }
                try self.compile_expr(u.operand, depth + 1);
                switch (u.op) {
                    .not => try self.emit(.not, 0),
                    .neg => try self.emit(.neg, 0),
                    .bit_not => try self.emit(.bit_not, 0),
                    .typeof_ => try self.emit(.type_of, 0),
                    .delete_, .void_ => unreachable, // handled above
                }
            },
            .binary => |b| switch (b.op) {
                // Short-circuit ops keep the deciding operand via a peek-jump.
                .or_ => {
                    try self.compile_expr(b.left, depth + 1);
                    const jump = try self.emit_jump(.jump_if_true_peek);
                    try self.emit(.pop, 0);
                    try self.compile_expr(b.right, depth + 1);
                    self.patch_jump(jump);
                },
                .and_ => {
                    try self.compile_expr(b.left, depth + 1);
                    const jump = try self.emit_jump(.jump_if_false_peek);
                    try self.emit(.pop, 0);
                    try self.compile_expr(b.right, depth + 1);
                    self.patch_jump(jump);
                },
                .nullish => {
                    try self.compile_expr(b.left, depth + 1);
                    const jump = try self.emit_jump(.jump_if_not_nullish_peek);
                    try self.emit(.pop, 0);
                    try self.compile_expr(b.right, depth + 1);
                    self.patch_jump(jump);
                },
                // Every other binary (incl. instanceof: left=x, right=ctor) evaluates left
                // then right, then applies the op; binary_op_code maps it to the bytecode.
                .add,
                .sub,
                .mul,
                .div,
                .mod,
                .bit_or,
                .bit_xor,
                .bit_and,
                .shl,
                .shr,
                .ushr,
                .lt,
                .gt,
                .le,
                .ge,
                .eq,
                .ne,
                .strict_eq,
                .strict_ne,
                .instanceof,
                .in_,
                .exp,
                => {
                    try self.compile_expr(b.left, depth + 1);
                    try self.compile_expr(b.right, depth + 1);
                    try self.emit(binary_op_code(b.op), 0);
                },
            },
            .ternary => |t| {
                // cond ? then : else - jump_if_false pops the condition; exactly one
                // branch runs and leaves its value, so the stack stays balanced.
                try self.compile_expr(t.cond, depth + 1);
                const else_jump = try self.emit_jump(.jump_if_false);
                try self.compile_expr(t.then_, depth + 1);
                const end_jump = try self.emit_jump(.jump);
                self.patch_jump(else_jump);
                try self.compile_expr(t.else_, depth + 1);
                self.patch_jump(end_jump);
            },
            .update => |u| try self.compile_update(u),
            .update_member => |u| try self.compile_update_member(u.*, depth),
            .sequence => |exprs| {
                // Evaluate each operand left-to-right; all but the last are discarded, the last
                // is the sequence's value.
                assert(exprs.len >= 2);
                for (exprs[0 .. exprs.len - 1]) |e| try self.compile_discard(e, depth + 1);
                try self.compile_expr(exprs[exprs.len - 1], depth + 1);
            },
            .this_ => try self.emit(.load_this, 0),
            .new_target => try self.emit(.load_new_target, 0),
            // new evaluates the callee, then each arg, then constructs: callee before args.
            .new_ => |n| {
                assert(n.args.len <= limits.call_args_max);
                try self.compile_expr(n.callee, depth + 1);
                for (n.args) |arg| try self.compile_expr(arg, depth + 1);
                try self.emit(.new_op, @intCast(n.args.len));
                try self.note_call(n.callee);
            },
        }
    }

    // The boxed-param prologue: wrap each captured-and-assigned param's slot in a fresh cell at
    // frame entry (params arrive as plain values), BEFORE the body or any closure that captures
    // them. A non-param boxed local is boxed at its declaration (init_cell) instead.
    fn box_params_prologue(self: *Compiler, param_count: u32) Error!void {
        self.param_slots = param_count;
        var i: u32 = 0;
        while (i < param_count) : (i += 1) {
            if (self.local_boxed.items[i]) try self.emit(.make_cell, i);
        }
    }

    // Push each of `sub`'s captures so the following make_closure copies them into the new
    // closure: a local source loads the enclosing local (a boxed one's slot holds the shared
    // cell); a capture source loads the enclosing's own capture (a transitive capture). The RAW
    // value is pushed (never a cell-deref) so the new closure shares the same cell.
    fn emit_capture_gather(self: *Compiler, sub: *const Compiler) Error!void {
        for (sub.captures.items) |cap| switch (cap.src) {
            .local => |slot| try self.emit(.load_local, slot),
            .capture => |index| try self.emit(.load_capture, index),
        };
    }

    // The name an anonymous function or arrow takes from where it is first put (NamedEvaluation:
    // `var f = function () {}`, `f = () => 0`, `{ f: function () {} }`): set just before that
    // value compiles, taken (and cleared) by the function it names.
    // The script's own top-level let/const (through the parser's unscoped wrappers), in their
    // TDZ until their line (pending_lexicals).
    fn collect_pending_lexicals(self: *Compiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |s| switch (s) {
            .var_decl => |d| if (!d.is_var and !d.is_synthetic) try self.pending_lexicals.put(self.arena, d.name, {}),
            .block => |b| if (!b.scoped) try self.collect_pending_lexicals(b.stmts, depth + 1),
            else => {},
        };
    }

    fn set_name_hint(self: *Compiler, v: *const ast.Expr, name: []const u8) void {
        const anonymous = switch (v.*) {
            .func => |f| f.name == null,
            .arrow => true,
            else => false,
        };
        if (anonymous) self.name_hint = name;
    }

    fn take_name_hint(self: *Compiler, own: ?[]const u8) Error![]const u8 {
        defer self.name_hint = null;
        const name = own orelse self.name_hint orelse return "";
        return self.arena.dupe(u8, name);
    }

    fn compile_arrow(self: *Compiler, arrow: ast.Expr.Arrow, depth: u32) Error!void {
        const fn_name = try self.take_name_hint(arrow.inferred_name);
        var sub = Compiler{
            .arena = self.arena,
            .atoms = self.atoms,
            .persist = self.persist,
            .enclosing = self,
            .durable_names = self.durable_names,
            .module_env = self.module_env,
            .in_async = arrow.is_async,
        };
        try sub.code.ensureTotalCapacityPrecise(self.arena, 16);
        try sub.constants.ensureTotalCapacityPrecise(self.arena, 8);
        // Determine which params/locals are captured-and-assigned (boxed) before declaring any.
        const boxing = switch (arrow.body) {
            .expr => |e| try analyze_boxed(self.arena, arrow.params, &.{}, e),
            .block => |stmts| try analyze_boxed(self.arena, arrow.params, stmts, null),
        };
        sub.boxed_names = boxing.boxed;
        sub.hoist_names = boxing.hoist_shared;
        sub.forward_names = boxing.forward_shared;
        sub.param_exprs = arrow.param_exprs;
        sub.param_start = arrow.param_start;
        for (arrow.params) |param| _ = try sub.declare_local(param, false);
        // A rest parameter reads the arrow's own arguments, kept in a hidden slot after the params.
        const args_slot: u32 = if (arrow.has_rest)
            try sub.declare_local(ast.Expr.Arrow.arrow_args_name, false)
        else
            std.math.maxInt(u32);
        try sub.box_params_prologue(@intCast(arrow.params.len)); // box captured params at entry
        switch (arrow.body) {
            .expr => |e| try sub.compile_expr(e, depth + 1),
            .block => |stmts| {
                if (!sub.param_exprs) try sub.predeclare_fn_lexicals(stmts, depth + 1, false);
                try sub.hoist_shared_prologue(); // birth hoist-shared cells before any closure
                const body_vars = try sub.predeclare_body_vars(stmts, arrow.prologue_len, depth + 1);
                try sub.box_predeclared();
                sub.in_hoist = true; // hoist-time captures may bind still-invisible slots
                try sub.hoist_fn_decls(stmts, depth + 1); // bind hoisted declarations first
                sub.in_hoist = false;
                for (stmts, 0..) |stmt, i| {
                    if (i == arrow.prologue_len) sub.show_locals(body_vars);
                    sub.prologue_stmt = if (i < arrow.prologue_len) @intCast(i) else null;
                    try sub.compile_stmt(stmt, depth + 1);
                }
                try sub.emit(.push_undef, 0); // falling off the end returns undefined
            },
        }
        try sub.emit(.return_, 0);
        const proto = bc.FnProto{
            .name = fn_name,
            .length = arrow.length orelse @intCast(arrow.params.len),
            .chunk = try sub.finish(),
            .param_count = @intCast(arrow.params.len),
            .capture_count = @intCast(sub.captures.items.len),
            .is_arrow = true,
            .is_async = arrow.is_async,
            .arguments_slot = args_slot,
        };
        const proto_index = try self.add_proto(proto);
        // The enclosing function pushes each capture source; make_closure then pops them into
        // the new closure (a boxed source pushes the shared cell, so the closure shares it).
        try self.emit_capture_gather(&sub);
        try self.emit(.make_closure, proto_index);
    }

    // Compile any `function` form (a function expression, or a hoisted declaration's
    // closure). A PLAIN function is a block-body arrow plus an optional self-name; a
    // generator/async is a coroutine. The closure pushes onto the stack (the caller binds
    // or discards it). Async takes precedence over the generator flag.
    fn compile_func(self: *Compiler, func: ast.Expr.Func, depth: u32) Error!void {
        const fn_name = try self.take_name_hint(func.name orelse func.inferred_name);
        assert(func.params.len <= limits.call_args_max);
        const is_gen = func.is_generator and !func.is_async;
        var sub = Compiler{
            .arena = self.arena,
            .atoms = self.atoms,
            .persist = self.persist,
            .enclosing = self,
            .durable_names = self.durable_names,
            // Inherited so the module-only protections (const/import
            // through a capture chain) fire inside nested functions too.
            .module_env = self.module_env,
            .in_generator = is_gen,
            .in_async = func.is_async,
        };
        // A named PLAIN function binds its own name inside the body (self-recursion via
        // load_self). A coroutine frame carries no closure, so generators/async skip it.
        if (func.name) |n| if (!is_gen and !func.is_async) {
            sub.self_name = n;
        };
        try sub.code.ensureTotalCapacityPrecise(self.arena, 16);
        try sub.constants.ensureTotalCapacityPrecise(self.arena, 8);
        const boxing = try analyze_boxed_fn(self.arena, func.params, func.body);
        sub.param_exprs = func.param_exprs;
        sub.param_start = func.param_start;
        sub.boxed_names = boxing.boxed;
        sub.hoist_names = boxing.hoist_shared;
        sub.forward_names = boxing.forward_shared;
        for (func.params) |param| _ = try sub.declare_local(param, false);
        const arguments_slot = if (
            !names_contain_arguments(func.params) and
            try references_arguments_stmts(func.body, 0))
            try sub.declare_local("arguments", false)
        else
            std.math.maxInt(u32);
        // Box captured params - and a captured arguments binding, the slot right after them - at
        // entry; a `var` line naming one then writes through that cell.
        const entry_slots = func.params.len + @intFromBool(arguments_slot != std.math.maxInt(u32));
        try sub.box_params_prologue(@intCast(entry_slots));
        if (!sub.param_exprs) try sub.predeclare_fn_lexicals(func.body, depth + 1, false);
        try sub.hoist_shared_prologue(); // birth hoist-shared cells before any closure builds
        const body_vars = try sub.predeclare_body_vars(func.body, func.prologue_len, depth + 1);
        try sub.box_predeclared();
        sub.in_hoist = true; // hoist-time captures may bind still-invisible slots
        try sub.hoist_fn_decls(func.body, depth + 1); // bind hoisted declarations first
        sub.in_hoist = false;
        for (func.body, 0..) |stmt, i| {
            if (i == func.prologue_len) sub.show_locals(body_vars);
            sub.prologue_stmt = if (i < func.prologue_len) @intCast(i) else null;
            try sub.compile_stmt(stmt, depth + 1);
        }
        // Falling off the end returns undefined.
        try sub.emit(.push_undef, 0);
        try sub.emit(.return_, 0);
        const proto = bc.FnProto{
            .name = fn_name,
            .length = func.length orelse @intCast(func.params.len),
            .chunk = try sub.finish(),
            .param_count = @intCast(func.params.len),
            .capture_count = @intCast(sub.captures.items.len),
            .arguments_slot = arguments_slot,
            // The syntactic flag: an async generator is both (the runtime call
            // paths check is_async first; body lowering keyed on is_gen already ran).
            .is_generator = func.is_generator,
            .is_async = func.is_async,
            .is_derived_ctor = func.is_derived_ctor,
        };
        const proto_index = try self.add_proto(proto);
        try self.emit_capture_gather(&sub);
        try self.emit(.make_closure, proto_index);
    }

    // The hoist pre-pass: before a scope body's statements run, bind every function
    // declaration in it to its name (a global at top level, else a frame local) and store
    // its closure, so the function is callable BEFORE its textual line. Walks blocks /
    // loops / if-bodies (the subset has no block scoping, so a block-nested declaration
    // hoists to the enclosing function/script scope too), but never crosses into a nested
    // function body. A later same-name declaration's slot wins, matching last-declaration
    // resolution. A still-undefined enclosing var a hoisted function captures snapshots
    // undefined (captures are by-value at make_closure time) - a rare divergence.
    fn hoist_fn_decls(self: *Compiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |stmt| try self.hoist_fn_stmt(stmt, depth);
    }

    fn hoist_fn_stmt(self: *Compiler, stmt: ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            .fn_decl => |func| try self.emit_fn_decl(func.*, depth),
            // A block is its own lexical scope now: its fn decls hoist when
            // the BLOCK compiles (after its let/const slots exist), so a
            // hoisted body can capture them.
            .block => {},
            .while_ => |w| try self.hoist_fn_stmt(w.body.*, depth + 1),
            .do_while => |dw| try self.hoist_fn_stmt(dw.body.*, depth + 1),
            .for_ => |f| {
                if (f.init) |init_stmt| try self.hoist_fn_stmt(init_stmt.*, depth + 1);
                try self.hoist_fn_stmt(f.body.*, depth + 1);
            },
            .if_ => |i| {
                try self.hoist_fn_stmt(i.then.*, depth + 1);
                if (i.else_) |else_stmt| try self.hoist_fn_stmt(else_stmt.*, depth + 1);
            },
            // A function declared inside a try/catch/finally or a switch case hoists to the
            // enclosing scope too (the subset has no block scoping), so descend into each body.
            .try_ => |t| {
                try self.hoist_fn_decls(t.block, depth + 1);
                if (t.catch_block) |cb| try self.hoist_fn_decls(cb, depth + 1);
                if (t.finally_block) |fb| try self.hoist_fn_decls(fb, depth + 1);
            },
            .switch_ => |sw| for (sw.cases) |case| try self.hoist_fn_decls(case.body, depth + 1),
            .label => |l| try self.hoist_fn_stmt(l.body.*, depth + 1),
            .export_decl => |e| switch (e.*) {
                .decl, .default_decl => |inner| try self.hoist_fn_stmt(inner.*, depth + 1),
                .default_expr, .named, .named_from => {},
            },
            // A var, an expression statement (incl. a nested function expression, its own
            // scope), a return, a throw, a break, and a continue declare no function in THIS
            // scope.
            .var_decl,
            .import_decl,
            .expr,
            .return_,
            .throw_,
            .break_,
            .continue_,
            => {},
        }
    }

    fn emit_fn_decl(self: *Compiler, func: ast.Expr.Func, depth: u32) Error!void {
        const name = func.name.?;
        try self.compile_func(func, depth + 1); // the closure is now on the stack
        // A module-root function writes THROUGH its predeclared slot's
        // cell: init_cell would sever every capture and export alias.
        if (self.module_env and self.enclosing == null and self.scope_depth == 0) {
            const slot = self.resolve_local(name).?;
            try self.emit(if (self.local_boxed.items[slot]) .store_cell else .store_local, slot);
            return;
        }
        // A top-level declaration is a global (so it persists across REPL lines and is the
        // common path the function-bearing run takes); inside a function it is a frame local.
        if (self.enclosing == null and !self.top_level_locals) {
            try self.emit(.store_global, try self.add_constant(.{ .bytes = name }));
        } else if (self.hoist_decl_slot(name)) |slot| {
            // The hoist-shared slot: write the closure THROUGH its entry cell (the one every
            // sibling captured, so forward references are late-bound - and a later same-name
            // declaration lands in the same cell, last wins), then flip it visible (the
            // hoisted function is callable in the body).
            assert(self.local_boxed.items[slot]);
            try self.emit(.store_cell, slot);
            self.local_visible.items[slot] = true;
        } else {
            const slot = try self.declare_local(name, false);
            // A boxed function-declaration name boxes its closure into a fresh cell.
            try self.emit(if (self.local_boxed.items[slot]) .init_cell else .store_local, slot);
        }
    }

    // The one slot a hoist-shared declaration binds: its unclaimed prologue slot, or - already
    // claimed by an earlier same-name declaration, or owned by a same-name boxed param - the
    // visible boxed slot. Null for a non-shared name (the declare-fresh path).
    fn hoist_decl_slot(self: *const Compiler, name: []const u8) ?u32 {
        if (!self.is_hoist_name(name)) return null;
        if (self.find_hoist_slot(name)) |slot| return slot;
        const slot = self.resolve_local(name) orelse return null;
        if (!self.local_boxed.items[slot]) return null;
        return slot;
    }
};

pub fn compile(
    arena: std.mem.Allocator,
    program: []const ast.Stmt,
    durable_names: bool,
    top_level_locals: bool,
    atoms: *atom.AtomTable,
    persist: std.mem.Allocator,
) Error!bc.Chunk {
    var compiler = Compiler{
        .arena = arena,
        .atoms = atoms,
        .persist = persist,
        .durable_names = durable_names,
        .top_level_locals = top_level_locals,
    };
    // Pre-size the scratch lists from the statement count so the bump arena
    // keeps no doubled-then-abandoned buffers. Estimates clamp to the caps.
    const stmt_count: u32 = @intCast(program.len);
    const code_cap = @min(stmt_count * 8 + 8, limits.code_len_max);
    const const_cap = @min(stmt_count * 4 + 4, limits.const_pool_max);
    const local_cap = @min(stmt_count + 4, limits.local_slot_max);
    try compiler.code.ensureTotalCapacityPrecise(arena, code_cap);
    try compiler.constants.ensureTotalCapacityPrecise(arena, const_cap);
    try compiler.locals.ensureTotalCapacityPrecise(arena, local_cap);
    // Top-level BLOCK let/const are frame locals now, so the root needs the
    // same boxing analysis a function body gets (a block's closure that
    // assigns one shares its cell). The analysis walks the whole tree, so it
    // runs only when such a binding exists at all.
    if (try has_block_lets(program, 0)) {
        const boxing = try analyze_boxed(arena, &.{}, program, null);
        compiler.boxed_names = boxing.boxed;
        compiler.hoist_names = boxing.hoist_shared;
        compiler.forward_names = boxing.forward_shared;
    }
    // All but the last statement balance the stack; the last one leaves its
    // completion value on the stack (an empty program leaves undefined) for halt.
    if (program.len == 0) {
        try compiler.emit(.push_undef, 0);
    } else {
        if (top_level_locals) try compiler.predeclare_vars(program, 0);
        if (!top_level_locals) try compiler.collect_global_vars(program, 0);
        try compiler.collect_pending_lexicals(program, 0);
        // Hoist top-level function declarations to globals before the body runs, so a call
        // before the declaration's line resolves (the prologue defines its helpers this way).
        compiler.in_hoist = true;
        try compiler.hoist_fn_decls(program, 0);
        compiler.in_hoist = false;
        for (program[0 .. program.len - 1]) |stmt| try compiler.compile_stmt(stmt, 0);
        try compiler.emit_completion(program[program.len - 1]);
    }
    try compiler.emit(.halt, 0);
    assert(compiler.code.items.len > 0);
    return try compiler.finish();
}

pub const ModuleOut = struct { chunk: bc.Chunk, meta: module.Meta };

/// Every module top-level binding is a frame local (imports and exports
/// ride cells; nothing touches the globals registry); Meta tells the
/// linker which slots to seed. `arena` is the durable Program arena.
pub fn compile_module(
    arena: std.mem.Allocator,
    stmts: []const ast.Stmt,
    atoms: *atom.AtomTable,
    persist: std.mem.Allocator,
) Error!ModuleOut {
    const plan = try module_prepass(arena, stmts);
    assert(plan.import_count <= plan.names.len);
    var compiler = Compiler{
        .arena = arena,
        .atoms = atoms,
        .persist = persist,
        .durable_names = true, // a module chunk always outlives its parse
        .top_level_locals = false,
        .module_env = true,
        .boxed_names = plan.boxed, // set before any declare_local
    };
    const stmt_count: u32 = @intCast(stmts.len);
    const code_cap = @min(stmt_count * 8 + 8, limits.code_len_max);
    try compiler.code.ensureTotalCapacityPrecise(arena, code_cap);
    const const_cap = @min(stmt_count * 4 + 4, limits.const_pool_max);
    const local_cap = @min(stmt_count + 4, limits.local_slot_max);
    try compiler.constants.ensureTotalCapacityPrecise(arena, const_cap);
    try compiler.locals.ensureTotalCapacityPrecise(arena, local_cap);

    // Every binding declares up front so hoisted function bodies resolve
    // siblings as locals (a miss silently falls through to a global load).
    for (plan.names, 0..) |name, i| {
        const slot = try compiler.declare_local(name, plan.is_const[i]);
        assert(slot == i);
        compiler.local_import.items[slot] = i < plan.import_count;
        compiler.local_tdz.items[slot] = plan.is_lexical[i];
    }
    // Boxed non-seeded slots need their cells before any hoisted closure
    // captures them; seeded slots get theirs from the engine.
    var seeded: [limits.local_slot_max]bool = @splat(false);
    for (plan.meta.export_bindings) |b| seeded[b.local_slot] = true;
    var i: u32 = 0;
    while (i < plan.import_count) : (i += 1) seeded[i] = true;
    for (plan.names, 0..) |_, slot| {
        if (compiler.local_boxed.items[slot] and !seeded[slot]) {
            try compiler.emit(.push_undef, 0);
            try compiler.emit(.init_cell, @intCast(slot));
        }
    }

    if (stmts.len == 0) {
        try compiler.emit(.push_undef, 0);
    } else {
        try compiler.hoist_fn_decls(stmts, 0);
        for (stmts[0 .. stmts.len - 1]) |stmt| try compiler.compile_stmt(stmt, 0);
        try compiler.emit_completion(stmts[stmts.len - 1]);
    }
    try compiler.emit(.halt, 0);
    assert(compiler.code.items.len > 0);
    var chunk = try compiler.finish();
    chunk.import_count = plan.import_count;
    return .{ .chunk = chunk, .meta = plan.meta };
}

test "compile resolves a top-level var as a global, a function var as a local" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    // A top-level `var` is a global, so it stores/loads via the globals map
    // and reserves no top-frame local slot.
    {
        const tokens = try lexer.tokenize(a, "var x = 7; x;");
        const program = try parser.parse(a, tokens);
        const chunk = try compile(a, program, false, false, &atoms, a);
        try std.testing.expectEqual(@as(u32, 0), chunk.local_count);
        var saw_store_global = false;
        var saw_load_global = false;
        for (chunk.code) |inst| {
            if (inst.op == .store_global) saw_store_global = true;
            // A hoisted top-level var loads through the or_undef form (a read
            // before its line is undefined, not a throw).
            if (inst.op == .load_global_or_undef) saw_load_global = true;
        }
        try std.testing.expect(saw_store_global);
        try std.testing.expect(saw_load_global);
    }
    // A `var` inside a function (here the arrow's param) is still a frame local:
    // the arrow body loads its param via load_local.
    {
        const tokens = try lexer.tokenize(a, "var f = (p) => p;");
        const program = try parser.parse(a, tokens);
        const chunk = try compile(a, program, false, false, &atoms, a);
        try std.testing.expectEqual(@as(usize, 1), chunk.protos.len);
        const proto = chunk.protos[0];
        try std.testing.expectEqual(@as(u32, 1), proto.param_count);
        var saw_load_local = false;
        for (proto.chunk.code) |inst| {
            if (inst.op == .load_local and inst.operand == 0) saw_load_local = true;
        }
        try std.testing.expect(saw_load_local);
    }
}

test "compile emits a backpatched peek-jump for ||" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    const tokens = try lexer.tokenize(a, "var r = 0 || 1;");
    const program = try parser.parse(a, tokens);
    const chunk = try compile(a, program, false, false, &atoms, a);
    var jump_index: ?usize = null;
    for (chunk.code, 0..) |inst, i| {
        if (inst.op == .jump_if_true_peek) jump_index = i;
    }
    try std.testing.expect(jump_index != null);
    const inst = chunk.code[jump_index.?];
    try std.testing.expect(@as(usize, inst.operand) > jump_index.?);
    try std.testing.expect(inst.operand < chunk.code.len);
}

test "compile array literal and index emit make_array + get_index" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    const tokens = try lexer.tokenize(a, "var r = [1, 2, 3][1];");
    const program = try parser.parse(a, tokens);
    const chunk = try compile(a, program, false, false, &atoms, a);
    var saw_make = false;
    var saw_index = false;
    for (chunk.code) |inst| {
        if (inst.op == .make_array and inst.operand == 3) saw_make = true;
        if (inst.op == .get_index) saw_index = true;
    }
    try std.testing.expect(saw_make);
    try std.testing.expect(saw_index);
}

test "compile arrow emits make_closure and a proto" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    const tokens = try lexer.tokenize(a, "var f = () => 1;");
    const chunk = try compile(a, try parser.parse(a, tokens), false, false, &atoms, a);
    try std.testing.expectEqual(@as(usize, 1), chunk.protos.len);
    var saw_make_closure = false;
    for (chunk.code) |inst| {
        if (inst.op == .make_closure) saw_make_closure = true;
    }
    try std.testing.expect(saw_make_closure);
}

test "compile arrow capturing an enclosing-function local records one capture" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    // Capturing happens only across function scopes, not for top-level vars
    // (those are globals, loaded via load_global, never captured). The inner
    // arrow captures `x`, which is the OUTER arrow's param (an enclosing local).
    const tokens = try lexer.tokenize(a, "var outer = (x) => (() => x);");
    const chunk = try compile(a, try parser.parse(a, tokens), false, false, &atoms, a);
    // Top chunk: protos[0] is `outer`. The outer arrow takes no captures.
    const outer = chunk.protos[0];
    try std.testing.expectEqual(@as(u32, 0), outer.capture_count);
    // The inner arrow is outer's only nested proto and captures its one local.
    try std.testing.expectEqual(@as(usize, 1), outer.chunk.protos.len);
    try std.testing.expectEqual(@as(u32, 1), outer.chunk.protos[0].capture_count);
}

test "compile while emits a conditional and a backward jump" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    const tokens = try lexer.tokenize(a, "var i = 0; while (i < 3) i = i + 1;");
    const chunk = try compile(a, try parser.parse(a, tokens), false, false, &atoms, a);
    var saw_jif = false;
    var saw_jump = false;
    for (chunk.code) |inst| {
        if (inst.op == .jump_if_false) saw_jif = true;
        if (inst.op == .jump) saw_jump = true;
    }
    try std.testing.expect(saw_jif and saw_jump);
}

const ModuleTestOut = struct { out: ModuleOut, stmts: []const ast.Stmt };

fn compile_module_for_test(a: std.mem.Allocator, src: []const u8) !ModuleTestOut {
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    var diag: lexer.Diagnostic = .{};
    const tokens = try lexer.tokenize(a, src);
    const stmts = try parser.parse_module_diag(a, tokens, &diag);
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    return .{ .out = try compile_module(a, stmts, &atoms, a), .stmts = stmts };
}

test "compile_module: slot plan and meta cover every import and export form" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try compile_module_for_test(a,
        \\import d, { a as b } from './x'; import * as ns from './y';
        \\export let n = 1; export function f() { return n; } var v = 2;
        \\export { v as w }; export default v + 1;
        \\export { d2 as d3 } from './z';
    );
    const meta = r.out.meta;
    try std.testing.expectEqual(@as(u32, 3), r.out.chunk.import_count);
    try std.testing.expectEqual(@as(usize, 3), meta.requests.len);
    try std.testing.expectEqualStrings("./x", meta.requests[0]);
    try std.testing.expectEqualStrings("./z", meta.requests[2]);
    // Meta strings are deep copies, never aliases of parser memory.
    try std.testing.expect(meta.requests[0].ptr != r.stmts[0].import_decl.specifier.ptr);
    try std.testing.expectEqual(@as(usize, 3), meta.imports.len);
    try std.testing.expectEqual(module.ImportKind.default_, meta.imports[0].kind);
    try std.testing.expectEqualStrings("default", meta.imports[0].export_name);
    try std.testing.expectEqualStrings("a", meta.imports[1].export_name);
    try std.testing.expectEqual(@as(u32, 1), meta.imports[1].local_slot);
    try std.testing.expectEqual(module.ImportKind.namespace, meta.imports[2].kind);
    try std.testing.expectEqual(@as(usize, 4), meta.export_bindings.len);
    var default_names: usize = 0;
    var w_seen = false;
    for (meta.export_bindings) |bind| {
        for (bind.names) |name| {
            if (std.mem.eql(u8, name, "default")) default_names += 1;
            if (std.mem.eql(u8, name, "w")) w_seen = true;
        }
    }
    try std.testing.expectEqual(@as(usize, 1), default_names);
    try std.testing.expect(w_seen);
    try std.testing.expectEqual(@as(usize, 1), meta.re_exports.len);
    try std.testing.expectEqual(@as(u32, 2), meta.re_exports[0].request);
    try std.testing.expectEqualStrings("d2", meta.re_exports[0].source_name);
    try std.testing.expectEqualStrings("d3", meta.re_exports[0].export_name);
}

test "compile_module: seeded slots never re-cell; captured locals prologue-cell once" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try compile_module_for_test(a,
        \\export function f() { return helper() + n; }
        \\function helper() { return 1; } let n = 3;
    );
    // f is exported (seeded); helper and n are captured but not exported,
    // so each gets exactly one prologue init_cell and f gets none.
    var seeded: [limits.local_slot_max]bool = @splat(false);
    for (r.out.meta.export_bindings) |bind| seeded[bind.local_slot] = true;
    var init_cells: usize = 0;
    for (r.out.chunk.code) |inst| {
        if (inst.op == .make_cell) return error.TestUnexpectedResult;
        if (inst.op == .init_cell) {
            try std.testing.expect(!seeded[inst.operand]);
            init_cells += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), init_cells);
}

fn chunk_loads_global(chunk: *const bc.Chunk, name: []const u8) bool {
    for (chunk.code) |inst| {
        if (inst.op == .load_global or inst.op == .load_global_or_undef) {
            if (std.mem.eql(u8, chunk.constants[inst.operand].bytes, name)) return true;
        }
    }
    for (chunk.protos) |proto| {
        if (chunk_loads_global(&proto.chunk, name)) return true;
    }
    return false;
}

test "compile_module: sibling functions resolve as locals, scripts as globals" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    const r = try compile_module_for_test(a,
        \\export function f() { return helper(); }
        \\function helper() { return 1; }
    );
    try std.testing.expect(!chunk_loads_global(&r.out.chunk, "helper"));
    // The script twin goes late-bound through a global - the module slot
    // plan is what makes the sibling a local.
    var diag: lexer.Diagnostic = .{};
    const tokens = try lexer.tokenize(
        a,
        "function f() { return helper(); } function helper() { return 1; }",
    );
    const script = try parser.parse_diag(a, tokens, &diag);
    var atoms: atom.AtomTable = .{};
    const chunk = try compile(a, script, false, false, &atoms, a);
    try std.testing.expect(chunk_loads_global(&chunk, "helper"));
}

test "compile_module: the loud module errors fire on both write paths" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { src: []const u8, err: anyerror }{
        .{ .src = "import { a } from 'x'; var a = 1;", .err = error.DuplicateModuleBinding },
        .{
            .src = "import { a } from 'x'; import { b as a } from 'y';",
            .err = error.DuplicateModuleBinding,
        },
        .{ .src = "export { ghost };", .err = error.UnknownExportLocal },
        .{ .src = "import { a } from 'x'; a = 1;", .err = error.AssignToImport },
        .{ .src = "import { a } from 'x'; a++;", .err = error.AssignToImport },
        .{ .src = "import { a } from 'x'; function g() { a = 1; }", .err = error.AssignToImport },
        .{ .src = "export const c = 1; c = 2;", .err = error.AssignToConst },
        .{ .src = "export const c = 1; function g() { c = 2; }", .err = error.AssignToConst },
        .{ .src = "n; export let n = 1;", .err = error.UseBeforeDeclaration },
    };
    for (cases) |case| {
        try std.testing.expectError(case.err, compile_module_for_test(a, case.src));
    }
}

test "compile_module: module AST through the script compiler stays loud" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const decl = ast.Stmt.ImportDecl{
        .specifier = "x",
        .default_name = null,
        .namespace_name = null,
        .named = &.{},
    };
    const stmts = [_]ast.Stmt{.{ .import_decl = &decl }};
    var atoms: atom.AtomTable = .{};
    try std.testing.expectError(error.Unimplemented, compile(a, &stmts, false, false, &atoms, a));
}

test "compile_module: exporting an import is an alias binding, never a second cell" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const r = try compile_module_for_test(a, "import { a } from 'x'; export { a as b };");
    try std.testing.expectEqual(@as(u32, 1), r.out.chunk.import_count);
    try std.testing.expectEqual(@as(usize, 1), r.out.meta.export_bindings.len);
    const bind = r.out.meta.export_bindings[0];
    try std.testing.expect(bind.local_slot < r.out.chunk.import_count);
    try std.testing.expectEqual(@as(usize, 1), bind.names.len);
    try std.testing.expectEqualStrings("b", bind.names[0]);
    for (r.out.chunk.code) |inst| {
        try std.testing.expect(inst.op != .init_cell and inst.op != .make_cell);
    }
}

/// How a callee was written, for a "... is not a function" message: a name, `this`, a member
/// or index chain, a call result; null for anything longer or stranger (the message then
/// says "value"). At most callee_text_max bytes.
pub const callee_text_max: usize = 64;

/// Append the callee text of `e` to `buf` (a chunk's shared call-text buffer) and return where
/// it sits, or null with `buf` left as it was.
pub fn callee_text(arena: std.mem.Allocator, buf: *std.ArrayList(u8), e: *const ast.Expr) ?bc.CallSite {
    const start = buf.items.len;
    if (!write_callee_text(arena, buf, e, 0) or buf.items.len == start or buf.items.len - start > callee_text_max) {
        buf.shrinkRetainingCapacity(start);
        return null;
    }
    return .{ .pc = 0, .start = @intCast(start), .len = @intCast(buf.items.len - start) };
}

fn write_callee_text(arena: std.mem.Allocator, buf: *std.ArrayList(u8), e: *const ast.Expr, d: u32) bool {
    if (d > 8) return false;
    switch (e.*) {
        .ident => |name| {
            if (name.len == 0 or name[0] == ' ') return false; // a synthetic binding
            buf.appendSlice(arena, name) catch return false;
        },
        .this_ => buf.appendSlice(arena, "this") catch return false,
        .number => |n| buf.print(arena, "{d}", .{n}) catch return false,
        .member => |m| {
            if (!write_callee_text(arena, buf, m.object, d + 1)) return false;
            buf.appendSlice(arena, if (m.optional) "?." else ".") catch return false;
            buf.appendSlice(arena, m.name) catch return false;
        },
        .index => |x| {
            if (!write_callee_text(arena, buf, x.object, d + 1)) return false;
            buf.appendSlice(arena, "[...]") catch return false;
        },
        .call => |c| {
            if (!write_callee_text(arena, buf, c.callee, d + 1)) return false;
            buf.appendSlice(arena, "(...)") catch return false;
        },
        else => return false,
    }
    return true;
}
