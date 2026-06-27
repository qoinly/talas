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
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const limits = @import("limits.zig");
const atom = @import("atom.zig");
const vm_reg = @import("vm_reg.zig");

const RInst = vm_reg.RInst;
const ROp = vm_reg.ROp;
const RegChunk = vm_reg.RegChunk;

pub const Error = error{
    TooManyConstants,
    TooManyLocals,
    TooManyAtoms,
    AssignToConst,
    ReturnOutsideFunction,
    CodeTooLong,
    NestingTooDeep,
    // A node/path this compiler does not handle (calls, closures, captures, generators).
    // The VM never sees these - the compiler stops first.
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

// Which RInst field carries a register vs an index/target/count, so emit can assert the
// register fields against the window bound and leave the rest to the u16 intCast guard.
// dst is a register except for r_store_global (a name-constant index) and the dst-less
// control-flow ops.
fn dst_is_reg(op: ROp) bool {
    return switch (op) {
        .r_store_global, .r_jump, .r_jump_if_false, .r_jump_if_true, .r_halt => false,
        else => true,
    };
}
// a carries a constant index (r_const/r_make_string/r_load_global), a presize count
// (r_make_object), or a code target (r_jump); otherwise it is a register.
fn a_is_reg(op: ROp) bool {
    return switch (op) {
        .r_const, .r_make_string, .r_load_global, .r_make_object, .r_jump => false,
        else => true,
    };
}
// b carries a property-IC site (r_get_prop/r_init_prop/r_set_prop), an element count
// (r_make_array), or a code target (the conditional jumps); otherwise it is a register.
fn b_is_reg(op: ROp) bool {
    return switch (op) {
        .r_get_prop, .r_init_prop, .r_set_prop, .r_make_array => false,
        .r_jump_if_false, .r_jump_if_true => false,
        else => true,
    };
}

const RegCompiler = struct {
    arena: std.mem.Allocator,
    // The engine's atom table and durable allocator: a property-name key is pre-interned to
    // a stable u32 atom at compile time (the get_prop hot path carries the atom), and a
    // string/name constant lives engine-durable through `persist`.
    atoms: *atom.AtomTable,
    persist: std.mem.Allocator,
    // There is no enclosing scope (no functions), but the field mirrors compiler.zig and
    // keeps resolve()/var_decl's `enclosing == null` checks structurally identical.
    enclosing: ?*RegCompiler = null,
    // When true a top-level `var` is a frame LOCAL (the script-mode fast path) rather than
    // a host global. run_register always sets this, so a top-level var is a local; only an
    // undeclared name (a host global like Math) routes through the global path.
    top_level_locals: bool = false,
    code: std.ArrayList(RInst) = .empty,
    // A constant is a number literal, or the bytes of a string literal / a global name,
    // indexed by an op operand. The bytes are borrowed from the AST (valid for the run).
    constants: std.ArrayList(bc.Constant) = .empty,
    // One property-IC entry per r_get_prop / r_init_prop / r_set_prop site; the op's `b`
    // indexes it. Holds the interned atom (and the warmed shape ways the VM fills).
    prop_ic: std.ArrayList(bc.PropCache) = .empty,
    locals: std.ArrayList([]const u8) = .empty,
    local_const: std.ArrayList(bool) = .empty,

    // The watermark allocator state.
    free_reg: u32 = 0, // high-water cursor; a freed temp is reclaimed lazily, not dropped
    reg_count: u32 = 0, // max free_reg ever reached -> the frame window size (Lua maxstacksize)

    fn emit(self: *RegCompiler, op: ROp, dst: u32, a: u32, b: u32) Error!void {
        if (self.code.items.len >= limits.code_len_max) return error.CodeTooLong;
        // Every field stores as a u16. A non-register field is a constant index
        // (< const_pool_max), a property-IC site (< ic_site_max), a code target
        // (< code_len_max), or a presize/element count - all below 1 << 16, the intCast the
        // hard guard. A register-bearing field must point inside the frame window.
        assert(dst < 1 << 16 and a < 1 << 16 and b < 1 << 16);
        if (dst_is_reg(op)) assert(dst < vm_reg.reg_window_max);
        if (a_is_reg(op)) assert(a < vm_reg.reg_window_max);
        if (b_is_reg(op)) assert(b < vm_reg.reg_window_max);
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

    fn add_constant(self: *RegCompiler, c: bc.Constant) Error!u32 {
        if (self.constants.items.len >= limits.const_pool_max) return error.TooManyConstants;
        const index: u32 = @intCast(self.constants.items.len);
        assert(index < limits.const_pool_max); // the guard above keeps the index in range
        // The bytes of a string/name constant are borrowed from the AST, which outlives this
        // single run (no closure escapes, so no durable Program is built).
        try self.constants.append(self.arena, c);
        assert(self.constants.items.len == index + 1); // exactly one constant was appended
        return index;
    }

    // Intern a compile-time property-name key to its stable atom (the cache's slow-path
    // key). The atom is engine-durable, so it stays valid for every subsequent run.
    fn intern_atom(self: *RegCompiler, name: []const u8) Error!u32 {
        return self.atoms.intern(self.persist, name);
    }

    // Reserve a property-IC site for a property get/set/init on `name`, returning its index
    // (an op's `b`). The cache holds the interned atom for the slow path and unresolved
    // shape ways the first execution warms.
    fn add_prop_site(self: *RegCompiler, name: []const u8) Error!u32 {
        if (self.prop_ic.items.len >= limits.ic_site_max) return error.CodeTooLong;
        const index: u32 = @intCast(self.prop_ic.items.len);
        try self.prop_ic.append(self.arena, .{ .atom = try self.intern_atom(name) });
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
            .number => |n| try self.emit(.r_const, dst, try self.add_constant(.{ .number = n }), 0),
            .string => |s| {
                const c = try self.add_constant(.{ .bytes = s });
                try self.emit(.r_make_string, dst, c, 0);
            },
            .boolean => |b| try self.emit(if (b) .r_true else .r_false, dst, 0, 0),
            .null_ => try self.emit(.r_null, dst, 0, 0),
            .undefined_ => try self.emit(.r_undef, dst, 0, 0),
            .ident => |name| switch (self.resolve(name)) {
                // A self-mov (dst == slot) is a no-op DUP, so it is skipped.
                .local => |slot| if (slot != dst) try self.emit(.r_mov, dst, slot, 0),
                .global => {
                    const c = try self.add_constant(.{ .bytes = name });
                    try self.emit(.r_load_global, dst, c, 0);
                },
            },
            .binary => |b| try self.compile_binary_to(b, dst, depth),
            .unary => |u| {
                const a = try self.operand_reg(u.operand, null, depth + 1);
                const op: ROp = switch (u.op) {
                    .not => .r_not,
                    .neg => .r_neg,
                    .typeof_ => .r_type_of, // typeof yields a fresh String of the type name
                };
                try self.emit(op, dst, a, 0);
                self.shrink_after(a);
            },
            .member => |m| {
                const o = try self.operand_reg(m.object, null, depth + 1);
                try self.emit(.r_get_prop, dst, o, try self.add_prop_site(m.name));
                self.shrink_after(o);
            },
            .index => |x| {
                const save = self.free_reg;
                // Protect the object register from a key-side store, then read both before
                // r_get_index writes dst (so dst may alias the object).
                const o = try self.operand_reg(x.object, x.key, depth + 1);
                const k = try self.operand_reg(x.key, null, depth + 1);
                try self.emit(.r_get_index, dst, o, k);
                self.free_to(save);
            },
            .object => |props| try self.compile_object_to(props, dst, depth),
            .array => |elems| try self.compile_array_to(elems, dst, depth),
            .set_prop => |sp| try self.compile_set_prop_to(sp.*, dst, depth),
            .ternary => |t| try self.compile_ternary_to(t, dst, depth),
            .assign => |a| try self.compile_assign(a, dst, depth),
            .update => |u| try self.compile_update(u, dst, depth),
            // The remaining nodes need calls/closures/coroutines: not handled here.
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

    // An object literal: build the empty object (presized to the property count) in reg[dst],
    // then compile each property value into a temp and fold it in. Each literal key rides a
    // property-IC site (r_init_prop reads prop_ic[b].atom), since an atom id is too wide for
    // the raw RInst.b operand.
    fn compile_object_to(
        self: *RegCompiler,
        props: []const ast.Expr.Property,
        dst: u32,
        depth: u32,
    ) Error!void {
        const save = self.free_reg;
        // If dst sits at the watermark, claim it so the per-property temps land STRICTLY
        // above it and cannot clobber the object being built in reg[dst].
        if (dst == self.free_reg) _ = try self.reserve_reg();
        try self.emit(.r_make_object, dst, @intCast(props.len), 0);
        for (props) |p| {
            const vsave = self.free_reg;
            const v = try self.reserve_reg();
            try self.compile_expr_to(p.value, v, depth + 1);
            // r_init_prop DUPs reg[v] into the object, so the value survives in reg[v] and
            // is lazily released when the slot is reused or the window unwinds.
            try self.emit(.r_init_prop, dst, v, try self.add_prop_site(p.key));
            self.free_to(vsave);
        }
        self.free_to(save);
    }

    // An array literal: compile each element into a consecutive temp, then r_make_array
    // MOVEs reg[base..base+count] into the array and nulls the sources. dst may == base (a
    // `var a = [...]` builds the elements starting at the slot the array will occupy).
    fn compile_array_to(
        self: *RegCompiler,
        elems: []const *ast.Expr,
        dst: u32,
        depth: u32,
    ) Error!void {
        const base = self.free_reg;
        for (elems) |elem| {
            const r = try self.reserve_reg();
            try self.compile_expr_to(elem, r, depth + 1);
        }
        try self.emit(.r_make_array, dst, base, @intCast(elems.len));
        self.free_to(base);
    }

    // `obj.name = value`: the result is the value, so it is compiled into reg[dst]; r_set_prop
    // then DUPs reg[dst] into the object (whose register is the op's dst field), leaving the
    // value in reg[dst] as the expression's result.
    fn compile_set_prop_to(
        self: *RegCompiler,
        sp: ast.Expr.SetProp,
        dst: u32,
        depth: u32,
    ) Error!void {
        try self.compile_expr_to(sp.value, dst, depth + 1);
        const save = self.free_reg;
        const o = try self.operand_reg(sp.object, null, depth + 1);
        try self.emit(.r_set_prop, o, dst, try self.add_prop_site(sp.name));
        self.free_to(save);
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
            .global => {
                // An undeclared name is an implicit / host global. The value is compiled
                // into the result register and r_store_global DUPs it into the registry,
                // leaving the register holding the value as the expression's result.
                const t = dst orelse try self.reserve_reg();
                try self.compile_expr_to(a.value, t, depth + 1);
                try self.emit(.r_store_global, try self.add_constant(.{ .bytes = a.name }), t, 0);
                if (dst == null) self.shrink_after(t);
            },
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
                try self.emit(.r_const, k, try self.add_constant(.{ .number = delta }), 0);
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

    fn finish(self: *const RegCompiler) Error!RegChunk {
        assert(self.code.items.len > 0);
        assert(self.reg_count <= vm_reg.reg_window_max);
        // The global inline cache: one slot per constant, all unresolved until the VM warms
        // them. Sizing to the full pool means a load/store_global operand (a name-constant
        // index) is always an in-bounds cache index.
        const global_ic = try self.arena.alloc(u32, self.constants.items.len);
        @memset(global_ic, bc.global_ic_unresolved);
        // The interned-string cache: one slot per constant, all null until r_make_string
        // warms them; sized to the full pool so a string operand is always in bounds.
        const string_ic = try self.arena.alloc(?*value.String, self.constants.items.len);
        @memset(string_ic, null);
        return .{
            .code = self.code.items,
            .constants = self.constants.items,
            .reg_count = self.reg_count,
            .global_ic = global_ic,
            .prop_ic = self.prop_ic.items, // already unresolved-initialized per site
            .string_ic = string_ic,
        };
    }
};

// Compile a function-free program into a register chunk. top_level_locals mirrors
// compiler.compile's flag (run_register always passes true). The code/constants/IC arrays
// live in `arena` (the per-run scratch), like the stack backend's no-functions fast path;
// property-key atoms are interned engine-durably through `atoms`/`persist`.
pub fn compile(
    arena: std.mem.Allocator,
    program: []const ast.Stmt,
    top_level_locals: bool,
    atoms: *atom.AtomTable,
    persist: std.mem.Allocator,
) Error!RegChunk {
    var compiler = RegCompiler{
        .arena = arena,
        .atoms = atoms,
        .persist = persist,
        .top_level_locals = top_level_locals,
    };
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
    return try compiler.finish();
}

test "compiler_reg: a top-level var pins a local register and r_halt reads the completion" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    const tokens = try lexer.tokenize(a, "var x = 5; var y = x + 1; y");
    const program = try parser.parse(a, tokens);
    const chunk = try compile(a, program, true, &atoms, a);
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
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    // top_level_locals = false routes a top-level var DECLARATION to the global path, which
    // this compiler does not handle (only an undeclared-name read/write reaches a global).
    const tokens = try lexer.tokenize(a, "var x = 5;");
    const program = try parser.parse(a, tokens);
    try std.testing.expectError(error.Unimplemented, compile(a, program, false, &atoms, a));
}
