//! Single-pass AST -> register bytecode: the register-backend compiler. A line-for-line
//! mirror of src/compiler.zig's structure, but it emits 3-address RInst into a Lua-style
//! WATERMARK-allocated register window instead of stack ops - no liveness pass. The stack
//! compiler (compiler.zig) is the always-green ORACLE and is never touched; this file is
//! selected only by engine.run_register.
//!
//! Handled: number/boolean/null/undefined literals, local idents, the numeric and
//! comparison binary ops, `&&`/`||` short-circuit, unary neg/not, ternary, assign, update
//! (++/--), var (as a pinned local), expr/block/while/for/if. Strings, objects, arrays,
//! property access, calls, closures, generators, captures, and GLOBALS compile to
//! error.Unimplemented. The run path uses top_level_locals = true, so every top-level var
//! is a frame local (the global/capture paths stay Unimplemented).
//!
//! The watermark allocator: free_reg is a high-water cursor - [0, local_count) are pinned
//! named locals, [local_count, free_reg) are live temps, [free_reg, max) free. reg_count
//! is the max free_reg ever reached (the frame window size). A named local's declare index
//! IS its register. Freeing a temp emits NO drop: the slot keeps its value until reused
//! (write's drop-old reclaims it) or the window unwinds (R5).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const value = @import("value.zig");
const limits = @import("limits.zig");
const vm_reg = @import("vm_reg.zig");

const Value = value.Value;
const RInst = vm_reg.RInst;
const ROp = vm_reg.ROp;
const RegChunk = vm_reg.RegChunk;

pub const Error = error{
    TooManyConstants,
    TooManyLocals,
    AssignToConst,
    ReturnOutsideFunction,
    CodeTooLong,
    NestingTooDeep,
    // A node/path this compiler does not handle (strings, objects, calls, closures,
    // globals, captures, generators). The VM never sees these - the compiler stops first.
    Unimplemented,
    OutOfMemory,
};

// There are no sub-compilers (closures are Unimplemented), so a name is either a declared
// local or a global (the latter Unimplemented). Mirrors compiler.zig's Resolution minus the
// capture arm, which cannot arise without an enclosing compiler.
const Resolution = union(enum) { local: u32, global };

// The numeric/comparison op map. Short-circuit `&&`/`||` are folded into jumps, so they are
// unreachable here, exactly as the stack compiler's binary_op_code.
fn rop_of(op: ast.Expr.BinaryOp) ROp {
    return switch (op) {
        .add => .r_add,
        .sub => .r_sub,
        .mul => .r_mul,
        .div => .r_div,
        .mod => .r_mod,
        .lt => .r_lt,
        .gt => .r_gt,
        .le => .r_le,
        .ge => .r_ge,
        .eq => .r_eq,
        .ne => .r_ne,
        .or_, .and_ => unreachable,
    };
}

const RegCompiler = struct {
    arena: std.mem.Allocator,
    // There is no enclosing scope (no functions), but the field mirrors compiler.zig and
    // keeps resolve()/var_decl's `enclosing == null` checks structurally identical.
    enclosing: ?*RegCompiler = null,
    // When true a top-level `var` is a frame LOCAL (the script-mode fast path) rather than
    // a host global. run_register always sets this, so the global path stays Unimplemented.
    top_level_locals: bool = false,
    code: std.ArrayList(RInst) = .empty,
    // Number-only: a constant is a Value.num, indexed by r_const's `a`.
    constants: std.ArrayList(Value) = .empty,
    locals: std.ArrayList([]const u8) = .empty,
    local_const: std.ArrayList(bool) = .empty,

    // The watermark allocator state.
    free_reg: u32 = 0, // high-water cursor; a freed temp is reclaimed lazily, not dropped
    reg_count: u32 = 0, // max free_reg ever reached -> the frame window size (Lua maxstacksize)

    fn emit(self: *RegCompiler, op: ROp, dst: u32, a: u32, b: u32) Error!void {
        if (self.code.items.len >= limits.code_len_max) return error.CodeTooLong;
        // dst is always a register; `a` is a register except for r_const (a constant index)
        // and r_jump (a code target); `b` is a register except for the conditional jumps,
        // whose `b` is a code target patched in later.
        assert(dst < vm_reg.reg_window_max);
        assert(a < vm_reg.reg_window_max or op == .r_const or op == .r_jump or
            op == .r_jump_if_false or op == .r_jump_if_true);
        assert(b < vm_reg.reg_window_max or op == .r_jump_if_false or op == .r_jump_if_true);
        try self.code.append(self.arena, .{
            .op = op,
            .dst = @intCast(dst),
            .a = @intCast(a),
            .b = @intCast(b),
        });
    }

    // A conditional jump tests reg[cond] and (once patched) jumps to operand `b`; the
    // target is patched when the destination ip is known. Returns the instruction index.
    fn emit_jump_cond(self: *RegCompiler, op: ROp, cond: u32) Error!u32 {
        assert(op == .r_jump_if_false or op == .r_jump_if_true);
        const index: u32 = @intCast(self.code.items.len);
        try self.emit(op, 0, cond, 0);
        return index;
    }

    fn patch_jump_cond(self: *RegCompiler, index: u32) void {
        assert(index < self.code.items.len);
        assert(self.code.items.len <= 1 << 16); // the target must fit RInst.b (u16)
        self.code.items[index].b = @intCast(self.code.items.len);
    }

    // An unconditional jump's target rides operand `a`.
    fn emit_jump_uncond(self: *RegCompiler) Error!u32 {
        const index: u32 = @intCast(self.code.items.len);
        assert(index <= 1 << 16); // the returned index is a future jump target; it must fit u16
        try self.emit(.r_jump, 0, 0, 0);
        assert(self.code.items[index].op == .r_jump); // the placeholder jump is in place to patch
        return index;
    }

    fn patch_jump_uncond(self: *RegCompiler, index: u32) void {
        assert(index < self.code.items.len);
        assert(self.code.items.len <= 1 << 16); // the target must fit RInst.a (u16)
        self.code.items[index].a = @intCast(self.code.items.len);
    }

    fn add_constant(self: *RegCompiler, n: f64) Error!u32 {
        if (self.constants.items.len >= limits.const_pool_max) return error.TooManyConstants;
        const index: u32 = @intCast(self.constants.items.len);
        assert(index < limits.const_pool_max); // the guard above keeps the index in range
        try self.constants.append(self.arena, Value.num(n));
        assert(self.constants.items.len == index + 1); // exactly one constant was appended
        return index;
    }

    fn local_count(self: *const RegCompiler) u32 {
        assert(self.local_const.items.len == self.locals.items.len);
        return @intCast(self.locals.items.len);
    }

    // Reserve the next free register, advancing the high-water mark. reg_count tracks the
    // peak so the frame window is sized to it. Errors before exceeding the window so
    // reg_count <= reg_window_max always holds.
    fn reserve_reg(self: *RegCompiler) Error!u32 {
        if (self.free_reg >= vm_reg.reg_window_max) return error.TooManyLocals;
        const r = self.free_reg;
        self.free_reg += 1;
        if (self.free_reg > self.reg_count) self.reg_count = self.free_reg;
        assert(self.free_reg <= vm_reg.reg_window_max);
        assert(r < self.reg_count);
        return r;
    }

    // Free the temp region back down to n. Frees emit NO drop (the slot keeps its value
    // until reused or the window unwinds, R5). Never frees below the pinned locals.
    fn free_to(self: *RegCompiler, n: u32) void {
        assert(n >= self.local_count());
        assert(n <= self.free_reg);
        self.free_reg = n;
    }

    // Free a temp register r (a no-op if r is a borrowed named local, which must stay live).
    fn shrink_after(self: *RegCompiler, r: u32) void {
        assert(r <= self.free_reg); // r was a register handed out below the watermark
        assert(r < vm_reg.reg_window_max);
        if (r >= self.local_count()) self.free_to(r);
    }

    // Statement boundary: drop every temp, pinning free_reg back to the named locals. The
    // loop body is compiled ONCE, so each body temp gets a FIXED register >= local_count;
    // at runtime write's drop-old frees the prior iteration's value.
    fn stmt_reset(self: *RegCompiler) void {
        assert(self.free_reg >= self.local_count());
        self.free_reg = self.local_count();
    }

    fn declare_local(self: *RegCompiler, name: []const u8, is_const: bool) Error!u32 {
        assert(name.len > 0);
        if (self.locals.items.len >= limits.local_slot_max) return error.TooManyLocals;
        const slot: u32 = @intCast(self.locals.items.len);
        try self.locals.append(self.arena, name);
        try self.local_const.append(self.arena, is_const);
        assert(self.local_const.items.len == self.locals.items.len);
        return slot;
    }

    fn resolve_local(self: *const RegCompiler, name: []const u8) ?u32 {
        assert(name.len > 0);
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (std.mem.eql(u8, self.locals.items[i], name)) return i;
        }
        return null;
    }

    // A declared local resolves to its slot (== its register); anything else is a global
    // (Unimplemented). No capture arm: there is no enclosing scope.
    fn resolve(self: *const RegCompiler, name: []const u8) Resolution {
        if (self.resolve_local(name)) |slot| return .{ .local = slot };
        return .global;
    }

    // Whether expr `e` may store into the named-local register `slot` - the aliasing guard.
    // JS assignment is an expression (`a + (a = 5)`), so a borrowed left operand must be
    // pre-copied when the right sibling may overwrite its slot. Pure: it reads resolve_local
    // (no add_capture side effect). Conservative for the unhandled nodes (call/index/member):
    // assume a write (an extra copy is cheaper than a missed UAF). `depth` bounds the
    // recursion, which walks the same AST the parser already depth-capped.
    fn may_write_local(self: *const RegCompiler, e: *const ast.Expr, slot: u32, depth: u32) bool {
        assert(depth < limits.parse_depth_max); // the AST is depth-bounded; guard the walk
        assert(slot < self.local_count()); // a resolved local slot
        return switch (e.*) {
            .assign => |a| self.is_local_slot(a.name, slot) or
                self.may_write_local(a.value, slot, depth + 1),
            .update => |u| self.is_local_slot(u.target, slot),
            .binary => |b| self.may_write_local(b.left, slot, depth + 1) or
                self.may_write_local(b.right, slot, depth + 1),
            .unary => |u| self.may_write_local(u.operand, slot, depth + 1),
            .ternary => |t| self.may_write_local(t.cond, slot, depth + 1) or
                self.may_write_local(t.then_, slot, depth + 1) or
                self.may_write_local(t.else_, slot, depth + 1),
            // Literals/idents cannot store into a slot.
            .number, .string, .boolean, .null_, .undefined_, .ident => false,
            // Unhandled here (and unreachable for a numeric script); be conservative.
            else => true,
        };
    }

    fn is_local_slot(self: *const RegCompiler, name: []const u8, slot: u32) bool {
        return (self.resolve_local(name) orelse return false) == slot;
    }

    // Yield a register holding `e` WITHOUT forcing a dst. A bare local -> its slot, NO code
    // (a BORROW); else a fresh temp (OWNED). `protect` is the sibling compiled AFTER this
    // one: if it may store into a borrowed local's slot, copy to a temp first (the aliasing
    // guard).
    fn operand_reg(
        self: *RegCompiler,
        e: *const ast.Expr,
        protect: ?*const ast.Expr,
        depth: u32,
    ) Error!u32 {
        if (e.* == .ident) {
            if (self.resolve_local(e.ident)) |slot| {
                if (protect) |p| {
                    if (self.may_write_local(p, slot, 0)) {
                        const t = try self.reserve_reg();
                        try self.emit(.r_mov, t, slot, 0);
                        return t;
                    }
                }
                return slot; // borrow, no code
            }
        }
        const t = try self.reserve_reg();
        try self.compile_expr_to(e, t, depth);
        return t;
    }

    // Materialize `e` so reg[dst] OWNS a fresh ref; dst is clobberable (a local being
    // (re)assigned, or a temp). Mirrors compiler.zig's compile_expr per AST node.
    fn compile_expr_to(self: *RegCompiler, e: *const ast.Expr, dst: u32, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (e.*) {
            .number => |n| try self.emit(.r_const, dst, try self.add_constant(n), 0),
            .boolean => |b| try self.emit(if (b) .r_true else .r_false, dst, 0, 0),
            .null_ => try self.emit(.r_null, dst, 0, 0),
            .undefined_ => try self.emit(.r_undef, dst, 0, 0),
            .ident => |name| switch (self.resolve(name)) {
                // A self-mov (dst == slot) is a no-op DUP, so it is skipped.
                .local => |slot| if (slot != dst) try self.emit(.r_mov, dst, slot, 0),
                .global => return error.Unimplemented, // a global load is not handled
            },
            .binary => |b| try self.compile_binary_to(b, dst, depth),
            .unary => |u| {
                if (u.op == .typeof_) return error.Unimplemented; // typeof yields a String
                const a = try self.operand_reg(u.operand, null, depth + 1);
                try self.emit(if (u.op == .neg) .r_neg else .r_not, dst, a, 0);
                self.shrink_after(a);
            },
            .ternary => |t| try self.compile_ternary_to(t, dst, depth),
            .assign => |a| try self.compile_assign(a, dst, depth),
            .update => |u| try self.compile_update(u, dst, depth),
            // The remaining nodes need strings/objects/calls/closures: not handled here.
            .string, .array, .object, .member, .index, .set_prop => return error.Unimplemented,
            .arrow, .gen_fn, .yield_, .await_, .call => return error.Unimplemented,
        }
    }

    fn compile_binary_to(
        self: *RegCompiler,
        b: ast.Expr.Binary,
        dst: u32,
        depth: u32,
    ) Error!void {
        switch (b.op) {
            // Short-circuit: compile both sides into dst, skipping the right when the left
            // already decides. `||` keeps a truthy left; `&&` keeps a falsy left. The
            // skipped-over write() on the right would drop the short-circuited left.
            .or_, .and_ => {
                try self.compile_expr_to(b.left, dst, depth + 1);
                const op: ROp = if (b.op == .or_) .r_jump_if_true else .r_jump_if_false;
                const j = try self.emit_jump_cond(op, dst);
                try self.compile_expr_to(b.right, dst, depth + 1);
                self.patch_jump_cond(j);
            },
            else => {
                const save = self.free_reg;
                // Protect the left from a right-side store; the op then reads both
                // borrowed operands BEFORE writing dst (R3), so dst may alias a source.
                const ra = try self.operand_reg(b.left, b.right, depth + 1);
                const rb = try self.operand_reg(b.right, null, depth + 1);
                try self.emit(rop_of(b.op), dst, ra, rb);
                self.free_to(save);
            },
        }
    }

    fn compile_ternary_to(
        self: *RegCompiler,
        t: ast.Expr.Ternary,
        dst: u32,
        depth: u32,
    ) Error!void {
        const save = self.free_reg;
        const c = try self.reserve_reg();
        try self.compile_expr_to(t.cond, c, depth + 1);
        const else_jump = try self.emit_jump_cond(.r_jump_if_false, c);
        self.free_to(save); // the cond temp is dead before either branch runs
        try self.compile_expr_to(t.then_, dst, depth + 1);
        const end_jump = try self.emit_jump_uncond();
        self.patch_jump_cond(else_jump);
        try self.compile_expr_to(t.else_, dst, depth + 1);
        self.patch_jump_uncond(end_jump);
    }

    // Assignment is an expression: it stores into the target AND (when dst != null) yields
    // the value. compile_expr_to lands the value DIRECTLY in the target's register, so the
    // value form is at most one extra dup.
    fn compile_assign(self: *RegCompiler, a: ast.Expr.Assign, dst: ?u32, depth: u32) Error!void {
        assert(a.name.len > 0);
        switch (self.resolve(a.name)) {
            .local => |slot| {
                if (self.local_const.items[slot]) return error.AssignToConst;
                try self.compile_expr_to(a.value, slot, depth + 1);
                if (dst) |dd| if (dd != slot) try self.emit(.r_mov, dd, slot, 0);
            },
            .global => return error.Unimplemented, // a global store is not handled
        }
    }

    // ++x / x++ / --x / x-- as `x = x - delta` (ToNumber-coercing: `- (-1)` for ++, `- 1`
    // for --, matching the stack compiler). prefix yields the new value, postfix the old.
    fn compile_update(self: *RegCompiler, u: ast.Expr.Update, dst: ?u32, depth: u32) Error!void {
        _ = depth;
        switch (self.resolve(u.target)) {
            .local => |slot| {
                if (self.local_const.items[slot]) return error.AssignToConst;
                const delta: f64 = if (u.inc) -1 else 1;
                const save = self.free_reg;
                // If dst sits at the watermark (an unreserved result slot), claim it first
                // so the delta scratch lands STRICTLY above it - otherwise the scratch
                // would alias dst and clobber the captured old/new value.
                if (dst) |dd| {
                    if (dd == self.free_reg) _ = try self.reserve_reg();
                }
                const k = try self.reserve_reg();
                try self.emit(.r_const, k, try self.add_constant(delta), 0);
                if (dst) |dd| {
                    if (!u.prefix) try self.emit(.r_mov, dd, slot, 0); // postfix: the OLD value
                    try self.emit(.r_sub, slot, slot, k); // slot = slot - delta
                    if (u.prefix) try self.emit(.r_mov, dd, slot, 0); // prefix: the NEW value
                } else {
                    try self.emit(.r_sub, slot, slot, k);
                }
                self.free_to(save);
            },
            .global => return error.Unimplemented, // a global update is not handled
        }
    }

    fn compile_stmt(self: *RegCompiler, stmt: ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        self.stmt_reset();
        switch (stmt) {
            .var_decl => |decl| try self.compile_var_decl(decl, depth),
            .expr => |expr| try self.compile_discard(expr, depth + 1),
            .block => |stmts| for (stmts) |s| try self.compile_stmt(s, depth + 1),
            .while_ => |w| try self.compile_while(w, depth),
            .for_ => |f| try self.compile_for(f, depth),
            .if_ => |i| try self.compile_if(i, depth),
            .return_ => {
                // `return` is only meaningful inside a function; at the top level it is a
                // syntax error (the oracle's ReturnOutsideFunction). There are no functions,
                // so enclosing is always null and this is the only reachable arm.
                if (self.enclosing == null) return error.ReturnOutsideFunction;
                return error.Unimplemented; // a function-body return is not handled
            },
        }
    }

    fn compile_var_decl(self: *RegCompiler, decl: ast.Stmt.VarDecl, depth: u32) Error!void {
        // A top-level var as a host global (REPL mode) is not handled; run_register uses
        // top_level_locals = true, so every var is a pinned frame local here.
        if (self.enclosing == null and !self.top_level_locals) return error.Unimplemented;
        const slot = self.local_count(); // the slot declare_local WILL assign
        assert(self.free_reg == slot); // stmt_reset put the watermark exactly here
        if (decl.value) |expr| {
            // Compile the initializer BEFORE declaring, so `var x = x` resolves to an
            // outer/global x (matching the oracle's declare-after-compile order).
            try self.compile_expr_to(expr, slot, depth + 1);
        } else {
            // Clear a stale lazy-freed temp that may occupy this slot mid-run.
            try self.emit(.r_undef, slot, 0, 0);
        }
        _ = try self.declare_local(decl.name, decl.is_const);
        const r = try self.reserve_reg();
        assert(r == slot); // a named local's declare index IS its register
    }

    // An expression whose value is discarded (a statement or a for-update). An assignment
    // or update stores in place (no result); any other expression computes into a throwaway
    // temp that is lazily freed.
    fn compile_discard(self: *RegCompiler, expr: *const ast.Expr, depth: u32) Error!void {
        switch (expr.*) {
            .assign => |a| try self.compile_assign(a, null, depth),
            .update => |u| try self.compile_update(u, null, depth),
            else => {
                const t = try self.reserve_reg();
                try self.compile_expr_to(expr, t, depth);
                self.shrink_after(t);
            },
        }
    }

    fn compile_while(self: *RegCompiler, w: ast.Stmt.While, depth: u32) Error!void {
        const loop_start: u32 = @intCast(self.code.items.len);
        const save = self.free_reg;
        const c = try self.reserve_reg();
        try self.compile_expr_to(w.cond, c, depth + 1);
        const exit = try self.emit_jump_cond(.r_jump_if_false, c);
        self.free_to(save); // the cond temp is dead before the body
        try self.compile_stmt(w.body.*, depth + 1);
        try self.emit(.r_jump, 0, loop_start, 0);
        self.patch_jump_cond(exit);
    }

    fn compile_for(self: *RegCompiler, f: ast.Stmt.For, depth: u32) Error!void {
        // The init may declare a pinned loop var; it stays in scope after the loop (the
        // subset has no block scoping, matching the oracle).
        if (f.init) |init_stmt| try self.compile_stmt(init_stmt.*, depth + 1);
        const loop_start: u32 = @intCast(self.code.items.len);
        var exit: ?u32 = null;
        if (f.cond) |cond| {
            const save = self.free_reg;
            const c = try self.reserve_reg();
            try self.compile_expr_to(cond, c, depth + 1);
            exit = try self.emit_jump_cond(.r_jump_if_false, c);
            self.free_to(save);
        }
        try self.compile_stmt(f.body.*, depth + 1);
        if (f.update) |update| {
            self.stmt_reset(); // the body's temps are dead; the update reuses their slots
            try self.compile_discard(update, depth + 1);
        }
        try self.emit(.r_jump, 0, loop_start, 0);
        if (exit) |e| self.patch_jump_cond(e);
    }

    fn compile_if(self: *RegCompiler, i: ast.Stmt.If, depth: u32) Error!void {
        const save = self.free_reg;
        const c = try self.reserve_reg();
        try self.compile_expr_to(i.cond, c, depth + 1);
        const else_jump = try self.emit_jump_cond(.r_jump_if_false, c);
        self.free_to(save);
        try self.compile_stmt(i.then.*, depth + 1);
        if (i.else_) |else_stmt| {
            const end_jump = try self.emit_jump_uncond();
            self.patch_jump_cond(else_jump);
            try self.compile_stmt(else_stmt.*, depth + 1);
            self.patch_jump_uncond(end_jump);
        } else {
            self.patch_jump_cond(else_jump);
        }
    }

    // Compile the last top-level statement so its completion value lands in a returned
    // register that r_halt reads. Mirrors compiler.zig's emit_completion: a bare expression
    // or assignment yields its value; `var x = init` yields init re-loaded; a declaration
    // without init, a loop, an if, or a block yields undefined.
    fn emit_completion(self: *RegCompiler, stmt: ast.Stmt) Error!u32 {
        assert(self.enclosing == null);
        switch (stmt) {
            .expr => |expr| {
                self.stmt_reset();
                const t = try self.reserve_reg();
                try self.compile_expr_to(expr, t, 0);
                return t;
            },
            .var_decl => |decl| {
                assert(decl.name.len > 0);
                try self.compile_stmt(stmt, 0); // declares + pins the local (top_level_locals)
                // Re-load the just-declared binding the SAME way it was stored: a local.
                const slot = self.resolve_local(decl.name).?;
                const t = try self.reserve_reg();
                try self.emit(.r_mov, t, slot, 0);
                return t;
            },
            else => {
                try self.compile_stmt(stmt, 0);
                self.stmt_reset();
                const t = try self.reserve_reg();
                try self.emit(.r_undef, t, 0, 0);
                return t;
            },
        }
    }

    fn finish(self: *const RegCompiler) RegChunk {
        assert(self.code.items.len > 0);
        assert(self.reg_count <= vm_reg.reg_window_max);
        return .{
            .code = self.code.items,
            .constants = self.constants.items,
            .reg_count = self.reg_count,
        };
    }
};

// Compile a function-free numeric program into a register chunk. top_level_locals mirrors
// compiler.compile's flag (run_register always passes true). The result's code/constants
// live in `arena` (the per-run scratch), like the stack backend's no-functions fast path.
pub fn compile(
    arena: std.mem.Allocator,
    program: []const ast.Stmt,
    top_level_locals: bool,
) Error!RegChunk {
    var compiler = RegCompiler{ .arena = arena, .top_level_locals = top_level_locals };
    const stmt_count: u32 = @intCast(program.len);
    const code_cap = @min(stmt_count * 8 + 8, limits.code_len_max);
    const const_cap = @min(stmt_count * 4 + 4, limits.const_pool_max);
    const local_cap = @min(stmt_count + 4, limits.local_slot_max);
    try compiler.code.ensureTotalCapacityPrecise(arena, code_cap);
    try compiler.constants.ensureTotalCapacityPrecise(arena, const_cap);
    try compiler.locals.ensureTotalCapacityPrecise(arena, local_cap);
    // All but the last statement run for effect; the last leaves its completion value in a
    // register for r_halt (an empty program leaves undefined).
    if (program.len == 0) {
        const t = try compiler.reserve_reg();
        try compiler.emit(.r_undef, t, 0, 0);
        try compiler.emit(.r_halt, 0, t, 0);
    } else {
        for (program[0 .. program.len - 1]) |stmt| try compiler.compile_stmt(stmt, 0);
        const completion = try compiler.emit_completion(program[program.len - 1]);
        try compiler.emit(.r_halt, 0, completion, 0);
    }
    assert(compiler.code.items.len > 0);
    return compiler.finish();
}

test "compiler_reg: a top-level var pins a local register and r_halt reads the completion" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    const tokens = try lexer.tokenize(a, "var x = 5; var y = x + 1; y");
    const program = try parser.parse(a, tokens);
    const chunk = try compile(a, program, true);
    // x -> reg 0, y -> reg 1; the completion is a temp mov'd from y. reg_count covers them.
    try std.testing.expect(chunk.reg_count >= 2);
    try std.testing.expectEqual(ROp.r_halt, chunk.code[chunk.code.len - 1].op);
    // Every emitted op addresses registers < reg_count (the window invariant). Check dst,
    // a, AND b: a/b carry registers for the numeric ops; the exceptions are r_const's a (a
    // constant index), r_jump's a (a code target), and the conditional jumps' b (a target).
    for (chunk.code) |inst| {
        switch (inst.op) {
            .r_jump => {}, // a is a code target, not a register
            .r_jump_if_false, .r_jump_if_true => {
                try std.testing.expect(inst.a < chunk.reg_count); // a is the cond register
            },
            .r_const => try std.testing.expect(inst.dst < chunk.reg_count), // a is a const index
            else => {
                try std.testing.expect(inst.dst < chunk.reg_count);
                try std.testing.expect(inst.a < chunk.reg_count);
                try std.testing.expect(inst.b < chunk.reg_count);
            },
        }
    }
}

test "compiler_reg: a top-level global reference is Unimplemented" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    // top_level_locals = false routes a top-level var to the global path.
    const tokens = try lexer.tokenize(a, "var x = 5;");
    const program = try parser.parse(a, tokens);
    try std.testing.expectError(error.Unimplemented, compile(a, program, false));
}
