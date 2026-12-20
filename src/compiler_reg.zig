//! Single-pass AST -> register bytecode: the register-backend compiler. It mirrors
//! src/compiler.zig's structure line for line, but emits 3-address RInst into a Lua-style
//! watermark-allocated register window instead of stack ops, with no liveness pass. The stack
//! compiler (compiler.zig) is the reference both backends must agree with; this file is
//! selected only by engine.run_register.
//!
//! Handled: every value expression (literals, idents, the binary/unary/ternary ops,
//! `&&`/`||` short-circuit, assign, update, strings, objects, arrays, property and index
//! access, globals), calls (plain and method), arrow and generator/async closures with
//! captures, yield/await (the split-save coroutine suspend), and the statements (var, expr,
//! block, while, for, if, return). A var resolves to a frame local, a host global, or a
//! captured enclosing-function local. A yield/await materializes its operand into the top
//! temp t and emits r_yield/r_await with dst == a == t and b == seg_len (the live registers
//! below t), the layout the register VM's split save keys on.
//!
//! The watermark allocator: free_reg is a high-water cursor - [0, local_count) are pinned
//! named locals, [local_count, free_reg) are live temps, [free_reg, max) free. reg_count
//! is the max free_reg ever reached (the frame window size). A named local's declare index
//! is its register. Freeing a temp emits no drop: the slot keeps its value until reused
//! (write's drop-old reclaims it) or the window unwinds (R5).

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const bc = @import("bytecode.zig");
const value = @import("value.zig");
const limits = @import("limits.zig");
const atom = @import("atom.zig");
const vm_reg = @import("vm_reg.zig");
// The capture-and-assign boxing pre-pass is shared with the stack compiler so both backends
// box the same locals (a captured-and-assigned variable becomes a shared cell), keeping the two
// backends observationally identical.
const box_pass = @import("compiler.zig");

const RInst = bc.RInst;
const ROp = bc.ROp;
const LabeledJump = struct { name: []const u8, index: u32 };
// break_level: the breakable-region count (break_depth) where the label stands; the loop or
// statement it labels sits one level deeper.
const LabelRegion = struct { name: []const u8, is_loop: bool, try_depth: u32, break_level: u32 };

// An enclosing for-of whose iterator a break/continue/return leaving it must close: its opened
// source, its breakable-region level (break_depth inside it) and the try depth at its entry.
const Closer = struct { state: *const ast.Expr, level: u32, try_depth: u32 };

pub const Error = error{
    TooManyConstants,
    TooManyLocals,
    TooManyProtos,
    TooManyCaptures,
    TooManyAtoms,
    AssignToConst,
    // Module compiles: raised by the shared pre-pass and the mirrored
    // module arms so both backends reject byte-identically.
    AssignToImport,
    UnknownExportLocal,
    DuplicateModuleBinding,
    DuplicateExport,
    // A read of a `let`/`const` binding textually before its declaration in
    // the same scope (the compile-time face of the spec's TDZ).
    UseBeforeDeclaration,
    AssignToNonLocal,
    ReturnOutsideFunction,
    YieldOutsideGenerator,
    AwaitOutsideAsync,
    // A `break` with no enclosing loop or switch to exit.
    IllegalBreak,
    // A `continue` with no enclosing loop to jump to.
    IllegalContinue,
    // A `yield`/`await` inside a try region, which the handler model does not span.
    TryAcrossYield,
    // A node the parser builds but the compiler has no codegen for (a try with a finally
    // clause, or a try with no catch); compiling one is a clean error.
    Unimplemented,
    CodeTooLong,
    NestingTooDeep,
    OutOfMemory,
};

// A name resolves to a frame local, a capture of an enclosing-function local (any number of
// levels out, via a transitive capture chain), the running closure (a named function
// expression's own name, loaded via r_load_self), or a global. Mirrors compiler.zig's Resolution.
// `tdz`: a let/const of this function whose declaration line has not run here (a use before
// it), the ReferenceError wherever it executes.
// An anonymous function or arrow: one a computed key names at runtime (r_name_fn).
fn is_anonymous_fn(e: *const ast.Expr) bool {
    return switch (e.*) {
        .func => |f| f.name == null and f.inferred_name == null,
        .arrow => |a| a.inferred_name == null,
        else => false,
    };
}

const Resolution = union(enum) { local: u32, capture: u32, self, global, tdz: u32 };

// What a capture reads from the enclosing function: one of its local registers, or one of its
// own captures (a transitive capture). Mirrors compiler.zig's CaptureSrc.
const CaptureSrc = union(enum) { local: u32, capture: u32 };

// One capture slot of a function. `is_cell` records whether the source is a shared heap cell (a
// captured-and-assigned binding), so the body emits the cell-deref load/store. Mirrors
// compiler.zig's Capture.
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

// The slot-reservation key for a bare `catch {}` (no binding). The unwind always delivers the
// thrown value into a register, so a bare catch still needs a slot; this leading-space name can
// never be a lexer identifier, so it never collides with a user binding and all bare catches in
// one function share the one (invisible, discard-only) slot.
const bare_catch_name = " catch";
const finally_catch_name = " finally";
const finally_return_name = " retval";

// The numeric/comparison op map. Short-circuit `&&`/`||` are folded into jumps, so they are
// unreachable here, exactly as the stack compiler's binary_op_code.
fn rop_of(op: ast.Expr.BinaryOp) ROp {
    return switch (op) {
        .add => .r_add,
        .sub => .r_sub,
        .mul => .r_mul,
        .div => .r_div,
        .mod => .r_mod,
        .bit_or => .r_bit_or,
        .bit_xor => .r_bit_xor,
        .bit_and => .r_bit_and,
        .shl => .r_shl,
        .shr => .r_shr,
        .ushr => .r_ushr,
        .lt => .r_lt,
        .gt => .r_gt,
        .le => .r_le,
        .ge => .r_ge,
        // `==`/`!=` are abstract equality; `===`/`!==` keep the fast strict op.
        .eq => .r_abstract_eq,
        .ne => .r_abstract_ne,
        .strict_eq => .r_eq,
        .strict_ne => .r_ne,
        .instanceof => .r_instanceof,
        .in_ => .r_in,
        .exp => .r_exp,
        // Short-circuit ops compile to jumps, handled before this map, so they never reach it.
        .or_, .and_, .nullish => unreachable,
    };
}

// Which RInst field carries a register vs an index/target/count, so emit can assert the
// register fields against the window bound and leave the rest to the u16 intCast guard.
// dst is a register except for global-name ops and the dst-less
// control-flow ops.
fn dst_is_reg(op: ROp) bool {
    return switch (op) {
        .r_store_global => false,
        .r_jump, .r_jump_if_false, .r_jump_if_true => false,
        .r_jump_if_not_nullish, .r_jump_if_nullish => false,
        .r_halt, .r_return, .r_gen_return_check => false,
        // A checked capture store carries the name constant in dst.
        .r_store_capture_cell_tdz => false,
        // r_pop_handler/r_throw carry no dst; r_push_handler's dst is the catch-binding register.
        .r_pop_handler, .r_throw, .r_iter_close => false,
        // The array-append ops mutate reg[a] in place and carry no dst.
        .r_arr_push, .r_arr_extend => false,
        else => true,
    };
}
// a carries a constant index (r_const/r_make_string/r_load_global), a presize count
// (r_make_object), a code target (r_jump), a proto index (r_make_closure), or a capture
// index (r_load_capture); otherwise it is a register.
fn a_is_reg(op: ROp) bool {
    return switch (op) {
        .r_const, .r_make_string, .r_load_global, .r_load_global_or_undef => false,
        .r_make_object, .r_jump, .r_gen_return_check => false,
        .r_make_closure, .r_load_capture => false,
        // The cell-capture ops carry the capture index in `a`, not a register.
        .r_load_capture_cell, .r_store_capture_cell => false,
        .r_load_capture_cell_tdz, .r_store_capture_cell_tdz => false,
        .r_throw_tdz => false, // a is the name constant
        // r_push_handler's a is the catch_pc code target; r_throw's a stays the value register.
        .r_push_handler => false,
        else => true,
    };
}
// b carries a property-IC site (r_get_prop/r_init_prop/r_set_prop), an element count
// (r_make_array), an argument count (r_call/r_call_method), a code target (the conditional
// jumps), or a saved-segment length (r_yield/r_await); otherwise it is a register (e.g.
// r_make_closure's capture base).
fn b_is_reg(op: ROp) bool {
    return switch (op) {
        .r_get_prop, .r_init_prop, .r_set_prop, .r_make_array => false,
        .r_load_capture_cell_tdz => false, // b is the name constant
        .r_check_hole => false, // b is the name constant
        .r_call, .r_call_method, .r_new => false,
        .r_call_spread, .r_call_method_spread => false,
        .r_jump_if_false, .r_jump_if_true, .r_jump_if_not_nullish, .r_jump_if_nullish => false,
        .r_yield, .r_await => false,
        // r_array_rest's/r_args_rest's b is the start index (an immediate); r_obj_rest's
        // b is unused.
        .r_array_rest, .r_args_rest, .r_obj_rest, .r_dstr_open, .r_dstr_elem => false,
        .r_dstr_rest => false,
        .r_delegate_open, .r_delegate_step, .r_for_in_keys => false,
        .r_iter_step => true,
        .r_arr_push, .r_arr_extend => true,
        // r_delete_prop's b is the property-IC site carrying the atom; r_delete_index's b is
        // the key register.
        .r_delete_prop => false,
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
    // The enclosing function compiler (null at the top level). A nested function resolves a
    // name not found locally against the enclosing scope, recording a capture.
    enclosing: ?*RegCompiler = null,
    // When true the chunk must own its name bytes (it outlives the source): a durable
    // Program for a closure-bearing run. The function-free scratch path leaves them borrowed.
    durable_names: bool = false,
    // When true a top-level `var` is a frame local (the script-mode fast path) rather than a
    // host global. The function-free run sets this; a function-bearing run keeps top-level
    // globals (a closure may capture one through the global path).
    top_level_locals: bool = false,
    code: std.ArrayList(RInst) = .empty,
    call_sites: std.ArrayList(bc.CallSite) = .empty,
    call_text: std.ArrayList(u8) = .empty,
    // A constant is a number literal, or the bytes of a string literal / a global name,
    // indexed by an op operand. The bytes are borrowed from the AST (the scratch path) or
    // owned (the durable path).
    constants: std.ArrayList(bc.Constant) = .empty,
    // One property-IC entry per r_get_prop / r_init_prop / r_set_prop site; the op's `b`
    // indexes it. Holds the interned atom (and the warmed shape ways the VM fills).
    prop_ic: std.ArrayList(bc.PropCache) = .empty,
    locals: std.ArrayList([]const u8) = .empty,
    local_const: std.ArrayList(bool) = .empty,
    // Parallel to `locals`: whether each slot is boxed (its register holds a shared heap cell
    // because the name is captured-and-assigned). A boxed slot's reads/writes go through cell
    // ops; a capture of it captures the cell, so all holders share one binding.
    local_boxed: std.ArrayList(bool) = .empty,
    // The names the boxing pre-pass marked for a cell (set once at function entry, before any
    // local is reserved); declare_local consults it to set local_boxed.
    boxed_names: []const []const u8 = &.{},
    // The boxed subset a hoisted declaration's closure reads (box_pass.Boxing.hoist_shared):
    // the prescan births the cell at entry and the declaration line writes through it, so the
    // hoist-time capture stays live across the initializer and sibling hoist writes.
    hoist_names: []const []const u8 = &.{},
    // Boxing.forward_shared: hoist names a capture binds wherever it is made.
    forward_names: []const []const u8 = &.{},
    // Set while hoist_fn_decls builds this scope's declaration closures: capture resolution
    // into this scope may then see a pre-reserved slot that is still invisible (a var before
    // its line, a not-yet-built sibling), which resolves the declaration's lexical names. The
    // straight-line no-hoist rule for this scope's own reads is untouched.
    in_hoist: bool = false,
    // The block-scoped let/const whose initializer is compiling: a closure there binds its cell
    // (compile_var_decl), while the initializer's own reads still meet the TDZ.
    init_slot: ?u32 = null,
    // Module compile mode: top-level bindings are cell-backed pinned
    // registers and nothing resolves to Engine.globals except undeclared
    // names (builtins). False keeps every script path untouched.
    module_env: bool = false,
    // Parallel to `locals`: the slot binds a read-only import.
    local_import: std.ArrayList(bool) = .empty,
    // Parallel to `locals`: whether each slot is visible to name resolution. Params start
    // visible; a var slot the entry pre-scan reserves starts invisible and is flipped visible
    // at its own declaration, so a use before the declaration resolves past it to a global -
    // the subset's no-hoist rule. The pre-scan reserves every var up front so the temp
    // watermark sits above every var slot (a loop's cond/update temps then cannot land on a
    // body-declared var and drop its live object mid-loop), but resolution stays declare-at-
    // point, matching the stack oracle.
    local_visible: std.ArrayList(bool) = .empty,
    // Lexical-scope state parallel to `locals`: a dead entry belongs to an
    // exited block (its slot stays allocated, its name never resolves again);
    // a TDZ entry is block-prescanned but not yet declared (reading it is the
    // compile-time TDZ error). scope_depth counts open lexical blocks; a
    // let/const at depth 0 of a global-mode program stays a top-level global.
    local_dead: std.ArrayList(bool) = .empty,
    local_tdz: std.ArrayList(bool) = .empty,
    // Parallel to `locals`: the slot's cell was born holding the TDZ hole (a boxed let/const
    // celled at its scope's entry), so a capture of it reads and writes through checked ops.
    local_hole: std.ArrayList(bool) = .empty,
    // Parallel to `locals`: a switch's let/const, whose line a case can jump past, so it may
    // still hold the hole after its line: reads and writes there check (r_check_hole).
    local_maybe_hole: std.ArrayList(bool) = .empty,
    scope_depth: u32 = 0,
    // Top-level `const` names (a global has no slot); a later store to one is rejected. Held
    // on the root compiler; a nested scope reaches it through root().
    const_globals: std.ArrayList([]const u8) = .empty,
    // Nested function prototypes; r_make_closure's `a` indexes this.
    protos: std.ArrayList(bc.FnProto) = .empty,
    // The capture sources this function captures (a local or a transitive capture, plus a cell
    // flag); make_closure_for gathers them.
    captures: std.ArrayList(Capture) = .empty,
    // Only a generator body may yield, only an async body may await; the compiler rejects
    // each elsewhere.
    in_generator: bool = false,
    in_async: bool = false,
    // The name a named plain function expression binds inside its own body for self-
    // recursion (loaded via r_load_self, so it needs no capture). Null for an anonymous
    // function, a function declaration (its name is a real scope binding), and a coroutine
    // (a generator/async frame carries no closure, so r_load_self is unavailable there).
    self_name: ?[]const u8 = null,
    // The function's parameter count: the register index where non-param registers begin
    // (params are pinned to reg [0, param_count)). The coroutine split save keys on it - the
    // params ride saved_locals, every other live register (body vars and temps) saved_stack -
    // so a yield/await emits b = (free_reg - param_count). Set when params are declared.
    param_count: u32 = 0,
    // Params (and a captured arguments binding) celled at function entry by box_params_prologue.
    entry_cells: u32 = 0,
    // A default, pattern or rest parameter: the body's vars live apart from the parameters, so
    // they stay invisible until their line (a default's closure must not see them) and a `var`
    // naming a parameter makes a binding of its own.
    param_exprs: bool = false,
    // The body vars hidden while the parameter prologue compiles (see prereserve_var).
    hidden_vars: std.ArrayList(u32) = .empty,
    // Nesting depth of try blocks currently being compiled (not catch/finally bodies). A
    // yield/await may sit inside one: the suspend carries the frame's open handlers with it.
    try_depth: u32 = 0,
    // The break-target stack: each pending forward jump emitted by a `break`, to be patched to
    // the end of the nearest enclosing loop or switch. break_depth counts the enclosing
    // breakable regions; a `break` outside one (break_depth == 0) is a syntax error.
    break_sites: std.ArrayList(u32) = .empty,
    break_depth: u32 = 0,
    // The continue-target stack: each pending jump emitted by a `continue`, patched to the
    // nearest enclosing loop's continue target (a for-update, or a while/do-while cond test) -
    // a switch is not a continue target. continue_depth counts the enclosing loops; a
    // `continue` outside one is a syntax error.
    continue_sites: std.ArrayList(u32) = .empty,
    continue_depth: u32 = 0,
    // The try depth at the innermost breakable region / loop entry: a
    // break/continue that jumps out of try regions must discard their armed
    // handlers on the way (the difference from try_depth counts them).
    break_try_depth: u32 = 0,
    loop_try_depth: u32 = 0,
    // The finalizer bodies of the active try/finally regions, tagged with the
    // try depth that owns them: a jump that exits a region runs its finalizer
    // right after popping its handler; `return` runs the whole stack.
    finalizers: std.ArrayList(Finalizer) = .empty,
    // Non-zero while compiling a finalizer body: `return` (and any jump that
    // would exit the finalizer) is rejected there, a known restriction.
    finalizer_depth: u32 = 0,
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
    // The slot each named catch binding pre-reserved (keyed by its try statement): its own
    // binding, dead until its catch entry and again after its catch block.
    catch_slots: std.AutoHashMapUnmanaged(*const ast.Stmt.Try, u32) = .{},
    // The top-level `var` names of this program, collected before the body
    // compiles: a load of one selects r_load_global_or_undef, so a read before
    // the binding's line yields undefined (the spec's hoist) with no runtime
    // declare work. Owned by the root.
    hoisted_globals: std.StringHashMapUnmanaged(void) = .{},
    labeled_break_sites: std.ArrayList(LabeledJump) = .empty,
    labeled_continue_sites: std.ArrayList(LabeledJump) = .empty,
    // The for-of loops of this function being compiled, outermost first.
    closers: std.ArrayList(Closer) = .empty,
    // Closers below this index belong to code around a finalizer being compiled, which no jump
    // in it may leave (its break_depth restarts at 0, so their levels do not compare).
    closer_floor: usize = 0,
    // The loop-label chain pending for the next loop: every name in
    // `a: b: while` patches its continues to that one loop.
    pending_loop_labels: std.ArrayList([]const u8) = .empty,

    // The pending `?.` short-circuit jumps of open optional chains; each opt_chain
    // patches its own slice (from its saved start) to its undefined arm, so chains
    // nest by index discipline. opt_chain_depth is the real guard that an optional
    // link never compiles outside a chain wrapper.
    opt_jumps: std.ArrayList(u32) = .empty,
    opt_chain_depth: u32 = 0,

    // The watermark allocator state.
    free_reg: u32 = 0, // high-water cursor; a freed temp is reclaimed lazily, not dropped
    reg_count: u32 = 0, // max free_reg ever reached -> the frame window size (Lua maxstacksize)

    // Record how the callee of the call/new instruction just emitted was written.
    fn note_call(self: *RegCompiler, callee: *const ast.Expr) Error!void {
        var site = box_pass.callee_text(self.arena, &self.call_text, callee) orelse return;
        site.pc = @intCast(self.code.items.len - 1);
        try self.call_sites.append(self.arena, site);
    }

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
        assert(op == .r_jump_if_false or op == .r_jump_if_true or
            op == .r_jump_if_not_nullish or op == .r_jump_if_nullish);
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
    // One `?.` link: a nullish tested register jumps to the enclosing chain's
    // undefined arm. Outside a chain wrapper the link has nowhere to land - a
    // real guard, not an assert.
    fn mark_opt_link(self: *RegCompiler, tested: u32) Error!void {
        assert(tested < vm_reg.reg_window_max);
        if (self.opt_chain_depth == 0) return error.Unimplemented;
        const j = try self.emit_jump_cond(.r_jump_if_nullish, tested);
        try self.opt_jumps.append(self.arena, j);
    }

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

    // Patch an unconditional jump to a known target ip (a backward continue target, e.g. a
    // while loop's cond test), rather than to the current end like patch_jump_uncond.
    fn patch_jump_uncond_to(self: *RegCompiler, index: u32, target: u32) void {
        assert(index < self.code.items.len);
        assert(target <= 1 << 16); // the target must fit RInst.a (u16)
        assert(self.code.items[index].op == .r_jump);
        self.code.items[index].a = @intCast(target);
    }

    // Patch an r_push_handler's catch_pc (its `a`, a code target) once the catch entry is known.
    fn patch_handler_pc(self: *RegCompiler, index: u32) void {
        assert(index < self.code.items.len);
        assert(self.code.items[index].op == .r_push_handler);
        assert(self.code.items.len <= 1 << 16); // the catch_pc target must fit RInst.a (u16)
        self.code.items[index].a = @intCast(self.code.items.len);
    }

    fn add_constant(self: *RegCompiler, c: bc.Constant) Error!u32 {
        if (self.constants.items.len >= limits.const_pool_max) return error.TooManyConstants;
        const index: u32 = @intCast(self.constants.items.len);
        assert(index < limits.const_pool_max); // the guard above keeps the index in range
        // A name/string constant borrows the AST (a transient token slice). On the durable
        // path copy it into the program arena so the chunk owns its bytes and outlives the
        // source (a persisted closure reads it later); the scratch path leaves it borrowed.
        const owned: bc.Constant = if (self.durable_names) switch (c) {
            .bytes => |b| .{ .bytes = try self.arena.dupe(u8, b) },
            .number => c,
        } else c;
        try self.constants.append(self.arena, owned);
        assert(self.constants.items.len == index + 1); // exactly one constant was appended
        return index;
    }

    // The outermost compiler (the top-level program), which owns const_globals; a nested
    // function reaches it through the enclosing chain.
    fn root(self: *RegCompiler) *RegCompiler {
        var c: *RegCompiler = self;
        while (c.enclosing) |e| c = e;
        return c;
    }

    fn is_const_global(self: *RegCompiler, name: []const u8) bool {
        for (self.root().const_globals.items) |n| {
            if (std.mem.eql(u8, n, name)) return true;
        }
        return false;
    }

    fn add_capture(self: *RegCompiler, cap: Capture) Error!u32 {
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

    // A use of a let/const before its line in its own function: the ReferenceError, raised
    // where the use executes (an unreached one costs nothing).
    fn emit_throw_tdz(self: *RegCompiler, name: []const u8) Error!void {
        try self.emit(.r_throw_tdz, 0, try self.add_constant(.{ .bytes = name }), 0);
    }

    // Read a capture of a hole-born cell: the checked op names the binding for its error.
    fn emit_load_capture_tdz(self: *RegCompiler, dst: u32, idx: u32, name: []const u8) Error!void {
        assert(self.captures.items[idx].tdz and self.captures.items[idx].is_cell);
        try self.emit(.r_load_capture_cell_tdz, dst, idx, try self.add_constant(.{ .bytes = name }));
    }

    // Write a boxed capture from `src`, checked when its cell was born holding the hole.
    fn emit_store_capture(self: *RegCompiler, idx: u32, src: u32, name: []const u8) Error!void {
        assert(self.captures.items[idx].is_cell);
        if (!self.captures.items[idx].tdz) return self.emit(.r_store_capture_cell, 0, idx, src);
        try self.emit(.r_store_capture_cell_tdz, try self.add_constant(.{ .bytes = name }), idx, src);
    }

    // A switch's let past a case jump: the ReferenceError when `r` holds the hole.
    fn emit_check_hole(self: *RegCompiler, r: u32, name: []const u8) Error!void {
        try self.emit(.r_check_hole, 0, r, try self.add_constant(.{ .bytes = name }));
    }

    // Before a write to (or an update of) `slot`: a switch's let still holding the hole throws.
    fn check_slot_hole(self: *RegCompiler, slot: u32, name: []const u8) Error!void {
        if (!self.local_maybe_hole.items[slot]) return;
        if (!self.local_boxed.items[slot]) return self.emit_check_hole(slot, name);
        const save = self.free_reg;
        const t = try self.reserve_reg();
        try self.emit(.r_load_cell, t, slot, 0);
        try self.emit_check_hole(t, name);
        self.free_to(save);
    }

    fn capture_is_cell(self: *const RegCompiler, index: u32) bool {
        return self.captures.items[index].is_cell;
    }

    fn add_proto(self: *RegCompiler, proto: bc.FnProto) Error!u32 {
        if (self.protos.items.len >= limits.proto_max) return error.TooManyProtos;
        const index: u32 = @intCast(self.protos.items.len);
        try self.protos.append(self.arena, proto);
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
        assert(self.local_visible.items.len == self.locals.items.len);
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

    // Free the temp region back down to n. Frees emit no drop (the slot keeps its value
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
    // loop body is compiled once, so each body temp gets a fixed register >= local_count;
    // at runtime write's drop-old frees the prior iteration's value.
    fn stmt_reset(self: *RegCompiler) void {
        assert(self.free_reg >= self.local_count());
        self.free_reg = self.local_count();
    }

    fn is_boxed_name(self: *const RegCompiler, name: []const u8) bool {
        for (self.boxed_names) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    fn is_hoist_name(self: *const RegCompiler, name: []const u8) bool {
        for (self.hoist_names) |n| if (std.mem.eql(u8, n, name)) return true;
        return false;
    }

    fn declare_local(
        self: *RegCompiler,
        name: []const u8,
        is_const: bool,
        visible: bool,
    ) Error!u32 {
        assert(name.len > 0);
        if (self.locals.items.len >= limits.local_slot_max) return error.TooManyLocals;
        const slot: u32 = @intCast(self.locals.items.len);
        try self.locals.append(self.arena, name);
        try self.local_const.append(self.arena, is_const);
        try self.local_visible.append(self.arena, visible);
        try self.local_boxed.append(self.arena, self.is_boxed_name(name));
        try self.local_dead.append(self.arena, false);
        try self.local_tdz.append(self.arena, false);
        try self.local_hole.append(self.arena, false);
        try self.local_maybe_hole.append(self.arena, false);
        try self.local_import.append(self.arena, false);
        assert(self.local_const.items.len == self.locals.items.len);
        assert(self.local_visible.items.len == self.locals.items.len);
        assert(self.local_boxed.items.len == self.locals.items.len);
        assert(self.local_dead.items.len == self.locals.items.len);
        assert(self.local_tdz.items.len == self.locals.items.len);
        assert(self.local_hole.items.len == self.locals.items.len);
        assert(self.local_import.items.len == self.locals.items.len);
        return slot;
    }

    fn resolve_local(self: *const RegCompiler, name: []const u8) ?u32 {
        assert(name.len > 0);
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            if (self.local_dead.items[i]) continue;
            // Skip a pre-reserved-but-not-yet-declared var (invisible): a use before its own
            // declaration resolves past it to a global, the subset's no-hoist rule.
            if (!self.local_visible.items[i]) continue;
            if (std.mem.eql(u8, self.locals.items[i], name)) return i;
        }
        return null;
    }

    // resolve_local plus the TDZ face. The innermost live binding of `name` decides: a let/const
    // whose declaration line has not compiled yet (block-prescanned, or a function-level one
    // pre-reserved) is the use-before-declaration, a runtime ReferenceError where it executes
    // (a module root's seeded binding stays the compile-time error); an invisible var before
    // its line resolves past it (the no-hoist rule). Mirrors compiler.zig.
    const LocalLookup = union(enum) { none, local: u32, tdz: u32 };

    fn lookup_local(self: *const RegCompiler, name: []const u8) Error!LocalLookup {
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

    // One lexical block: entering prescans the block's direct let/const
    // declarations into TDZ slots (a fresh slot each - shadowing an outer
    // binding never overwrites it); exiting kills their names for good while
    // the slots stay allocated for the frame. Mirrors compiler.zig.
    const LexScope = struct { base: u32 };

    fn enter_scope(self: *RegCompiler, stmts: []const ast.Stmt) Error!LexScope {
        const base: u32 = @intCast(self.locals.items.len);
        self.scope_depth += 1;
        try self.scope_prescan(stmts, 0);
        if (self.free_reg < self.local_count()) self.free_reg = self.local_count();
        return .{ .base = base };
    }

    // Collect the scope's direct lexical declarations, looking through the
    // parser's scope-transparent wrappers (multi-declarator lists and
    // destructuring lower to scoped=false blocks whose bindings belong to
    // the enclosing scope). Mirrors compiler.zig.
    fn scope_prescan(self: *RegCompiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |s| switch (s) {
            .var_decl => |d| {
                if (d.is_var or d.is_synthetic) continue;
                const slot = try self.declare_local(d.name, d.is_const, false);
                self.local_tdz.items[slot] = true;
                if (self.free_reg < self.local_count()) self.free_reg = self.local_count();
                // A boxed binding's cell must exist before the block's nested
                // functions capture it; the declaration later writes into this
                // same cell, never replaces it.
                if (self.local_boxed.items[slot]) try self.init_hole_cell(slot);
            },
            .block => |b| if (!b.scoped) try self.scope_prescan(b.stmts, depth + 1),
            else => {},
        };
    }

    // Birth a boxed let/const's cell at its scope's entry holding the TDZ hole: a closure made
    // before the declaration's line binds this cell (and throws reading it early); the line
    // writes into it.
    fn init_hole_cell(self: *RegCompiler, slot: u32) Error!void {
        assert(self.local_boxed.items[slot]);
        try self.emit(.r_hole, slot, 0, 0);
        try self.emit(.r_init_cell, slot, slot, 0);
        self.local_hole.items[slot] = true;
    }

    fn exit_scope(self: *RegCompiler, sc: LexScope) void {
        assert(self.scope_depth > 0);
        self.scope_depth -= 1;
        var i = sc.base;
        while (i < self.locals.items.len) : (i += 1) self.local_dead.items[i] = true;
    }

    fn peek_tdz_slot(self: *const RegCompiler, name: []const u8) ?u32 {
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

    // Find a slot for `name` ignoring the visible flag - the pre-scan/declaration lookup. A
    // pre-reserved var sits in `locals` (invisible) before its declaration is reached, so
    // resolve_local would skip it; this sees it, to dedup a reservation and to locate the slot
    // compile_var_decl writes and flips visible.
    fn find_local_any(self: *const RegCompiler, name: []const u8) ?u32 {
        assert(name.len > 0);
        var i: u32 = @intCast(self.locals.items.len);
        while (i > 0) {
            i -= 1;
            // A dead slot (a closed block's let, a catch binding outside its block) is no
            // binding here: `{ let x } var x = 2` writes the var.
            if (self.local_dead.items[i]) continue;
            if (std.mem.eql(u8, self.locals.items[i], name)) return i;
        }
        return null;
    }

    // Pre-reserve a fixed frame slot for every `var` this scope declares, walking the body in
    // declaration order and recursing into block / for-init+body / while / if bodies but not
    // into a nested arrow/generator body (a separate scope with its own pre-scan). Each slot
    // starts invisible; compile_var_decl flips it visible at the declaration point. A duplicate
    // name (or a param name) reuses the existing slot. Reserving every var up front fixes the
    // locals region, so the temp watermark always sits above every var slot.
    fn prescan_vars(self: *RegCompiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        return self.prescan_vars_in(stmts, depth, false);
    }

    fn prescan_vars_in(
        self: *RegCompiler,
        stmts: []const ast.Stmt,
        depth: u32,
        in_block: bool,
    ) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |stmt| try self.prescan_stmt(stmt, depth, in_block);
    }

    fn prescan_stmt(self: *RegCompiler, stmt: ast.Stmt, depth: u32, in_block: bool) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            .var_decl => |decl| {
                // A block-level let/const takes a fresh scoped slot when its
                // block compiles (enter_scope); only vars (and function-level
                // lets) pre-pin here.
                if (in_block and !decl.is_var and !decl.is_synthetic) return;
                try self.prereserve_var(decl);
            },
            // A hoisted function declaration pins a slot (invisible until hoist_fn_decls builds
            // its closure and flips it visible). Skipped at the top level of a function-bearing
            // run, where the declaration is a global (no slot, no prescan).
            .fn_decl => |func| try self.prereserve_fn(func.name.?),
            // Only a source block scopes its lets; a lowering wrapper is
            // transparent, so its declarations pre-pin like function-level ones.
            .block => |b| try self.prescan_vars_in(b.stmts, depth + 1, in_block or b.scoped),
            .while_ => |w| try self.prescan_stmt(w.body.*, depth + 1, in_block),
            .do_while => |dw| try self.prescan_stmt(dw.body.*, depth + 1, in_block),
            .for_ => |f| {
                // A for-init let/const scopes to the loop (a fresh slot at compile).
                if (f.init) |init_stmt| try self.prescan_stmt(init_stmt.*, depth + 1, true);
                try self.prescan_stmt(f.body.*, depth + 1, in_block);
            },
            .if_ => |i| {
                try self.prescan_stmt(i.then.*, depth + 1, in_block);
                if (i.else_) |else_stmt| try self.prescan_stmt(else_stmt.*, depth + 1, in_block);
            },
            // A `var` inside a try/catch/finally or a switch case hoists to the enclosing scope
            // (the subset has no block scoping), so its slot must be pre-reserved too: descend
            // into each body. The catch binding slot is pre-reserved here as well (invisible
            // until the catch entry flips it), so the temp watermark sits above it.
            .try_ => |t| {
                if (t.catch_block) |cb| {
                    if (t.catch_binding) |name| {
                        try self.prereserve_catch_binding(t, name);
                    } else try self.prereserve_catch(bare_catch_name);
                    try self.prescan_vars_in(t.block, depth + 1, in_block);
                    try self.prescan_vars_in(cb, depth + 1, in_block);
                } else {
                    try self.prescan_vars_in(t.block, depth + 1, in_block);
                }
                if (t.finally_block) |fb| {
                    // The rethrow slot for try/finally, shared across regions:
                    // only one unwind value is in flight at a time, and a
                    // finalizer's own throw replaces it, as the spec says.
                    try self.prereserve_catch(finally_catch_name);
                    // A `return` through the region needs its operand pinned
                    // while the finalizer's statements recycle the temps.
                    try self.prereserve_catch(finally_return_name);
                    try self.prescan_vars_in(fb, depth + 1, in_block);
                }
            },
            // The cases are one lexical scope (compile_switch declares their lets).
            .switch_ => |sw| for (sw.cases) |case| {
                try self.prescan_vars_in(case.body, depth + 1, true);
            },
            .label => |l| try self.prescan_stmt(l.body.*, depth + 1, in_block),
            .import_decl => {},
            .export_decl => |e| switch (e.*) {
                .decl, .default_decl => |inner| {
                    try self.prescan_stmt(inner.*, depth + 1, in_block);
                },
                .default_expr, .named, .named_from => {},
            },
            // An expression statement (including a nested function body, its own scope), a
            // return, a throw, a break, and a continue declare no slot in this scope.
            .expr, .return_, .throw_, .break_, .continue_ => {},
        }
    }

    fn prereserve_var(self: *RegCompiler, decl: ast.Stmt.VarDecl) Error!void {
        assert(decl.name.len > 0);
        // A top-level var in a function-bearing run is a global, not a frame slot: it takes no
        // reservation (compile_var_decl emits r_store_global and never touches a slot). The
        // top-level prescan runs in both modes so catch slots are reserved either way, so this
        // self-skip keeps a function-bearing top level from pinning wasted global-var slots.
        if (self.enclosing == null and !self.top_level_locals and !decl.is_synthetic) return;
        // Dedup: a name already reserved (an earlier var, or a param) keeps its one slot.
        if (self.find_local_any(decl.name) != null) return;
        // A var is the function's binding from its start (a closure made before its line
        // captures it) - behind a parameter prologue, from the prologue's end (show_hidden_vars);
        // a let/const stays invisible until its line.
        const in_fn_var = decl.is_var and self.enclosing != null and !decl.is_synthetic;
        const visible = decl.is_var and if (self.enclosing != null) !self.param_exprs else self.top_level_locals;
        const slot = try self.declare_local(decl.name, decl.is_const, visible);
        if (in_fn_var and self.param_exprs) try self.hidden_vars.append(self.arena, slot);
        const r = try self.reserve_reg();
        assert(r == slot); // a pinned local's declare index is its register
        // A function-level let/const is in its TDZ until its line, which claims the slot like a
        // block's (behind a parameter prologue it stays the old invisible slot: the defaults
        // must not see it).
        if (!decl.is_var and !decl.is_synthetic and self.enclosing != null and !self.param_exprs) {
            self.local_tdz.items[slot] = true;
            if (self.local_boxed.items[slot]) try self.init_hole_cell(slot);
            return;
        }
        try self.init_hoist_cell(slot);
        // A boxed function var gets its one cell at entry too; its line writes through it.
        if (self.is_entry_celled_var(slot, decl) and !self.is_hoist_name(decl.name)) {
            try self.emit(.r_undef, slot, 0, 0);
            try self.emit(.r_init_cell, slot, slot, 0);
        }
    }

    // A boxed body `var` of a function (not a param or arguments slot, which box_params_prologue
    // cells): celled at entry, written through at its line.
    fn is_entry_celled_var(self: *const RegCompiler, slot: u32, decl: ast.Stmt.VarDecl) bool {
        return self.enclosing != null and slot >= self.entry_cells and decl.is_var and !decl.is_synthetic and
            self.local_boxed.items[slot];
    }

    // The parameter prologue has compiled: the body vars it must not see become visible.
    fn show_hidden_vars(self: *RegCompiler) void {
        for (self.hidden_vars.items) |slot| self.local_visible.items[slot] = true;
        self.hidden_vars.clearRetainingCapacity();
    }

    // Birth the entry cell of a hoist-shared slot, before hoist_fn_decls builds any closure:
    // a hoisted declaration captures this cell, and the binding's later writes (its own
    // initializer line, a sibling's hoist write) go through it, so the capture observes them.
    fn init_hoist_cell(self: *RegCompiler, slot: u32) Error!void {
        if (!self.local_boxed.items[slot]) return;
        if (!self.is_hoist_name(self.locals.items[slot])) return;
        try self.emit(.r_undef, slot, 0, 0);
        try self.emit(.r_init_cell, slot, slot, 0);
    }

    fn collect_global_vars(self: *RegCompiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        assert(self.enclosing == null);
        assert(!self.top_level_locals);
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |stmt| try self.collect_global_var_stmt(stmt, depth);
    }

    fn collect_global_var_stmt(self: *RegCompiler, stmt: ast.Stmt, depth: u32) Error!void {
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

    // Pre-reserve the catch-binding slot for a try/catch, invisible until the catch entry flips
    // it. Unlike a var, a catch binding is always a frame local (even at the top level), so it
    // takes no global-skip. Dedup with an existing same-name local: the no-block-scope subset
    // shares the slot (and nested same-name catches share one slot), matching the stack
    // backend's resolve-or-declare at catch entry, so the two backends stay byte-identical.
    // A named catch binding is its own binding, scoped to its catch block: a fresh slot (never
    // a same-name var's, so `catch (e) { var e = 2 }` writes the catch's e and leaves the
    // function's), dead until the catch entry so no lookup meets it before.
    fn prereserve_catch_binding(self: *RegCompiler, t: *const ast.Stmt.Try, name: []const u8) Error!void {
        assert(name.len > 0);
        const slot = try self.declare_local(name, false, false);
        const r = try self.reserve_reg();
        assert(r == slot);
        self.local_dead.items[slot] = true;
        try self.catch_slots.put(self.arena, t, slot);
    }

    fn prereserve_catch(self: *RegCompiler, name: []const u8) Error!void {
        assert(name.len > 0);
        if (self.find_local_any(name) != null) return;
        const slot = try self.declare_local(name, false, false); // reserved invisible
        const r = try self.reserve_reg();
        assert(r == slot); // a pinned local's declare index is its register
        try self.init_hoist_cell(slot);
    }

    // Pre-reserve a frame slot for a hoisted function declaration, invisible until the hoist
    // builds its closure. The watermark needs every slot reserved up front, but visibility must
    // follow the stack compiler's sequential hoist: when one declaration's closure references a
    // sibling, the sibling resolves to a local only if its closure is already built (a back
    // reference), else to a global (a forward reference), so emit_fn_decl flips the slot
    // visible only after compile_func. A name already reserved (an earlier var/param) keeps
    // its one slot.
    fn prereserve_fn(self: *RegCompiler, name: []const u8) Error!void {
        assert(name.len > 0);
        // A top-level function declaration in a function-bearing run is a global (no slot);
        // emit_fn_decl stores it via r_store_global. The top-level prescan runs in both
        // modes (catch slots), so skip a top-level-global fn the same way prereserve_var does.
        if (self.enclosing == null and !self.top_level_locals) return;
        if (self.find_local_any(name) != null) return;
        const slot = try self.declare_local(name, false, false); // reserved invisible
        const r = try self.reserve_reg();
        assert(r == slot); // a pinned local's declare index is its register
        try self.init_hoist_cell(slot);
    }

    // Resolves to a frame local (its slot == its register), a capture of an enclosing-
    // function local (one level out, recording the enclosing slot so the outer function dups
    // its value at closure creation), or a global. Mirrors compiler.zig's resolve.
    fn resolve(self: *RegCompiler, name: []const u8) Error!Resolution {
        switch (try self.lookup_local(name)) {
            .local => |slot| return .{ .local = slot },
            .tdz => |slot| return .{ .tdz = slot },
            .none => {},
        }
        // A named function expression's own name binds after its params/body locals (which
        // shadow it) but before any enclosing scope, and loads the running closure.
        if (self.self_name) |sn| if (std.mem.eql(u8, sn, name)) return .self;
        if (try self.capture_upvalue(name)) |index| return .{ .capture = index };
        if (self.pending_lexicals.contains(name)) return .{ .tdz = 0 };
        return .global;
    }

    // Resolve `name` as a capture of some enclosing function, recording a capture here (and,
    // transitively, in every intervening function) so a deeply nested closure can reach an outer
    // local. Returns the capture index in this function, or null when no enclosing function
    // declares it (a global). The is_cell flag flows down the chain. Mirrors compiler.zig.
    fn capture_upvalue(self: *RegCompiler, name: []const u8) Error!?u32 {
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

    // The slot a nested closure's capture of `name` binds in this scope. Normally the visible
    // set (the straight-line no-hoist rule); while this scope's own hoist pre-pass runs, also
    // the still-invisible pre-reserved slots - a hoisted declaration's body is lexically inside
    // the whole scope, so its names bind the scope's vars/lets/siblings regardless of textual
    // position. Those slots are hoist-shared cells (born by the prescan), so the capture stays
    // live across the writes that follow.
    fn capture_source(self: *const RegCompiler, name: []const u8) ?u32 {
        assert(name.len > 0);
        // The innermost live binding of the name: a visible one, or a let/const still in its
        // TDZ whose hole cell is born (the closure binds it and checks it). An invisible var
        // before its line is passed over (the no-hoist rule).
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
        // A closure inside a let/const's own initializer binds that declaration's cell.
        if (self.init_slot) |slot| if (std.mem.eql(u8, self.locals.items[slot], name)) return slot;
        // A forward-captured let/const is a cell from entry: a closure binds it before its line.
        if (!self.in_hoist and !box_pass.names_have(self.forward_names, name)) return null;
        const slot = self.find_local_any(name) orelse return null;
        if (self.local_dead.items[slot]) return null;
        return slot;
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
            .number, .string, .boolean, .null_, .undefined_, .ident, .new_target => false,
            // Unhandled here (and unreachable for a numeric script); be conservative.
            else => true,
        };
    }

    fn is_local_slot(self: *const RegCompiler, name: []const u8, slot: u32) bool {
        return (self.resolve_local(name) orelse return false) == slot;
    }

    // Yield a register holding `e` without forcing a dst. A bare local yields its slot with no
    // code (a borrow); else a fresh temp (owned). `protect` is the sibling compiled after this
    // one: if it may store into a borrowed local's slot, copy to a temp first (the aliasing
    // guard).
    fn operand_reg(
        self: *RegCompiler,
        e: *const ast.Expr,
        protect: ?*const ast.Expr,
        depth: u32,
    ) Error!u32 {
        if (e.* == .ident) {
            // Only a live local borrows: a name in its TDZ (or none here) compiles in full.
            const found: ?u32 = switch (try self.lookup_local(e.ident)) {
                .local => |slot| slot,
                .tdz, .none => null,
            };
            if (found) |slot| {
                // A boxed local's register holds a cell, not the value, and a switch's let may
                // hold the hole: never borrow either; fall through to the checked full read.
                if (!self.local_boxed.items[slot] and !self.local_maybe_hole.items[slot]) {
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
        }
        const t = try self.reserve_reg();
        try self.compile_expr_to(e, t, depth);
        return t;
    }

    // A template concatenates its cooked chunks with each substitution ToString'd,
    // accumulating left-to-right in dst (the same order as the stack compiler, so
    // the backends agree byte-for-byte). One temp carries each next piece.
    fn compile_template_to(
        self: *RegCompiler,
        t: *const ast.Expr.Template,
        dst: u32,
        depth: u32,
    ) Error!void {
        assert(t.strings.len == t.exprs.len + 1);
        const save = self.free_reg;
        defer self.free_to(save);
        var have_base = false;
        for (t.exprs, 0..) |e, i| {
            if (t.strings[i].len > 0) {
                const c = try self.add_constant(.{ .bytes = t.strings[i] });
                try self.emit_string_piece(c, dst, have_base);
                have_base = true;
            }
            if (!have_base) {
                try self.compile_expr_to(e, dst, depth + 1);
                try self.emit(.r_to_string, dst, dst, 0);
            } else {
                const tmp = try self.reserve_reg();
                try self.compile_expr_to(e, tmp, depth + 1);
                try self.emit(.r_to_string, tmp, tmp, 0);
                try self.emit(.r_add, dst, dst, tmp);
                self.shrink_after(tmp);
            }
            have_base = true;
        }
        const last = t.strings[t.exprs.len];
        if (last.len > 0 or !have_base) {
            const c = try self.add_constant(.{ .bytes = last });
            try self.emit_string_piece(c, dst, have_base);
        }
    }

    // One cooked chunk: the first piece lands straight in dst, a later one
    // concatenates onto it through a temp.
    fn emit_string_piece(self: *RegCompiler, c: u32, dst: u32, have_base: bool) Error!void {
        assert(self.free_reg >= self.local_count());
        if (!have_base) {
            try self.emit(.r_make_string, dst, c, 0);
            return;
        }
        const tmp = try self.reserve_reg();
        try self.emit(.r_make_string, tmp, c, 0);
        try self.emit(.r_add, dst, dst, tmp);
        self.shrink_after(tmp);
    }

    // Materialize `e` so reg[dst] owns a fresh ref; dst is clobberable (a local being
    // (re)assigned, or a temp). Mirrors compiler.zig's compile_expr per AST node.
    fn compile_expr_to(self: *RegCompiler, e: *const ast.Expr, dst: u32, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (e.*) {
            .number => |n| try self.emit(.r_const, dst, try self.add_constant(.{ .number = n }), 0),
            .string => |s| {
                const c = try self.add_constant(.{ .bytes = s });
                try self.emit(.r_make_string, dst, c, 0);
            },
            .template => |t| try self.compile_template_to(t, dst, depth),
            .call_spread => |cs| try self.compile_call_spread_to(cs, dst, depth),
            .boolean => |b| try self.emit(if (b) .r_true else .r_false, dst, 0, 0),
            .null_ => try self.emit(.r_null, dst, 0, 0),
            .undefined_ => try self.emit(.r_undef, dst, 0, 0),
            .ident => |name| switch (try self.resolve(name)) {
                // A boxed local derefs its cell; a plain local is a register move (a self-mov,
                // dst == slot, is a no-op dup, so it is skipped).
                .local => |slot| {
                    if (self.local_boxed.items[slot])
                        try self.emit(.r_load_cell, dst, slot, 0)
                    else if (slot != dst)
                        try self.emit(.r_mov, dst, slot, 0);
                    if (self.local_maybe_hole.items[slot]) try self.emit_check_hole(dst, name);
                },
                .capture => |idx| if (self.captures.items[idx].tdz)
                    try self.emit_load_capture_tdz(dst, idx, name)
                else
                    try self.emit(
                        if (self.capture_is_cell(idx)) .r_load_capture_cell else .r_load_capture,
                        dst,
                        idx,
                        0,
                    ),
                .self => try self.emit(.r_load_self, dst, 0, 0),
                .global => {
                    const c = try self.add_constant(.{ .bytes = name });
                    try self.emit(self.load_global_op(name), dst, c, 0);
                },
                .tdz => try self.emit_throw_tdz(name),
            },
            .binary => |b| try self.compile_binary_to(b, dst, depth),
            .unary => |u| {
                // `delete` and `void` are not plain "evaluate then apply" unaries.
                if (u.op == .delete_) {
                    try self.compile_delete_to(u.operand, dst, depth);
                    return;
                }
                if (u.op == .void_) {
                    // Evaluate the operand for effect into a throwaway temp, then yield undefined.
                    const save = self.free_reg;
                    const t = try self.reserve_reg();
                    try self.compile_expr_to(u.operand, t, depth + 1);
                    self.free_to(save);
                    try self.emit(.r_undef, dst, 0, 0);
                    return;
                }
                // `typeof x` on a bare identifier that resolves to a (possibly missing)
                // global must yield "undefined", not throw: load it without the throwing
                // r_load_global. Every other operand (and typeof of a local/capture) reads
                // its register normally - those always resolve to a real binding.
                if (u.op == .typeof_ and u.operand.* == .ident and
                    std.meta.activeTag(try self.resolve(u.operand.ident)) == .global)
                {
                    const save = self.free_reg;
                    const a = try self.reserve_reg();
                    const c = try self.add_constant(.{ .bytes = u.operand.ident });
                    try self.emit(.r_load_global_or_undef, a, c, 0);
                    try self.emit(.r_type_of, dst, a, 0);
                    self.free_to(save);
                    return;
                }
                const a = try self.operand_reg(u.operand, null, depth + 1);
                const op: ROp = switch (u.op) {
                    .not => .r_not,
                    .neg => .r_neg,
                    .bit_not => .r_bit_not,
                    .typeof_ => .r_type_of, // typeof yields a fresh String of the type name
                    .delete_, .void_ => unreachable, // handled above
                };
                try self.emit(op, dst, a, 0);
                self.shrink_after(a);
            },
            .member => |m| {
                const o = try self.operand_reg(m.object, null, depth + 1);
                if (m.optional) try self.mark_opt_link(o);
                try self.emit(.r_get_prop, dst, o, try self.add_prop_site(m.name));
                self.shrink_after(o);
            },
            .index => |x| {
                const save = self.free_reg;
                // Protect the object register from a key-side store, then read both before
                // r_get_index writes dst (so dst may alias the object). The link check
                // precedes the key: `a?.[f()]` never runs f when a is nullish.
                const o = try self.operand_reg(x.object, x.key, depth + 1);
                if (x.optional) try self.mark_opt_link(o);
                const k = try self.operand_reg(x.key, null, depth + 1);
                try self.emit(.r_get_index, dst, o, k);
                self.free_to(save);
            },
            // The whole-chain short-circuit boundary: every `?.` link inside jumps
            // here, where dst takes the chain's undefined.
            .opt_chain => |inner| {
                const start = self.opt_jumps.items.len;
                self.opt_chain_depth += 1;
                try self.compile_expr_to(inner, dst, depth + 1);
                assert(self.opt_chain_depth > 0);
                self.opt_chain_depth -= 1;
                if (self.opt_jumps.items.len > start) {
                    const done = try self.emit_jump_uncond();
                    for (self.opt_jumps.items[start..]) |j| self.patch_jump_cond(j);
                    try self.emit(.r_undef, dst, 0, 0);
                    self.patch_jump_uncond(done);
                    self.opt_jumps.shrinkRetainingCapacity(start);
                }
            },
            // The destructuring rest primitives (the parser lowers a pattern to plain AST and
            // emits these): materialize the source into a register, then the op reads it before
            // writing dst (dst may alias the source register), so no aliasing copy is needed.
            .array_rest => |ar| {
                const save = self.free_reg;
                const s = try self.operand_reg(ar.source, null, depth + 1);
                try self.emit(.r_array_rest, dst, s, ar.start);
                self.free_to(save);
            },
            .args_rest => |ar| {
                const save = self.free_reg;
                const s = try self.operand_reg(ar.source, null, depth + 1);
                try self.emit(.r_args_rest, dst, s, ar.start);
                self.free_to(save);
            },
            .obj_rest => |source| {
                const save = self.free_reg;
                const s = try self.operand_reg(source, null, depth + 1);
                try self.emit(.r_obj_rest, dst, s, 0);
                self.free_to(save);
            },
            // A spread element is consumed by the array-literal builder; anywhere
            // else it is out of the expression grammar.
            .spread => return error.Unimplemented,
            // A yield* outside statement position has no lowering context.
            .yield_star => return error.Unimplemented,
            // A residual class expression (heritage, or a deep expression
            // position the statement lowering cannot reach) has no codegen yet.
            .class_expr => return error.Unimplemented,
            .class_member => |cm| {
                if (cm.kind == .heritage) {
                    const save = self.free_reg;
                    const t = try self.operand_reg(cm.target, null, depth + 1);
                    const par = try self.reserve_reg();
                    try self.compile_expr_to(cm.computed.?, par, depth + 1);
                    try self.emit(.r_class_heritage, t, par, 0);
                    self.free_to(save);
                    try self.emit(.r_undef, dst, 0, 0);
                    return;
                }
                const save = self.free_reg;
                const t = try self.operand_reg(cm.target, null, depth + 1);
                const k = try self.reserve_reg();
                if (cm.computed) |key_expr| {
                    try self.compile_expr_to(key_expr, k, depth + 1);
                } else {
                    assert(cm.key.len > 0);
                    const c = try self.add_constant(.{ .bytes = cm.key });
                    try self.emit(.r_make_string, k, c, 0);
                }
                const v = try self.reserve_reg();
                try self.compile_expr_to(cm.value, v, depth + 1);
                const op: bc.ROp = switch (cm.kind) {
                    .method => .r_class_method,
                    .get => .r_class_getter,
                    .set => .r_class_setter,
                    .field, .heritage => return error.Unimplemented,
                };
                try self.emit(op, t, k, v);
                self.free_to(save);
                if (dst != t) try self.emit(.r_undef, dst, 0, 0);
            },
            .super_call => |args| {
                if (args.len > limits.call_args_max) return error.Unimplemented;
                const save = self.free_reg;
                const first = self.free_reg;
                for (args) |a| {
                    const r = try self.reserve_reg();
                    try self.compile_expr_to(a, r, depth + 1);
                }
                try self.emit(.r_super_call, dst, first, @intCast(args.len));
                self.free_to(save);
            },
            .super_forward => |args_obj| {
                const save = self.free_reg;
                const a = try self.operand_reg(args_obj, null, depth + 1);
                try self.emit(.r_super_forward, dst, a, 0);
                self.free_to(save);
            },
            .delegate_open => |source| {
                const save = self.free_reg;
                const s = try self.operand_reg(source, null, depth + 1);
                try self.emit(.r_delegate_open, dst, s, 0);
                self.free_to(save);
            },
            .delegate_step => |source| {
                const save = self.free_reg;
                const s = try self.operand_reg(source, null, depth + 1);
                try self.emit(.r_delegate_step, dst, s, 0);
                self.free_to(save);
            },
            .dstr_open => |source| {
                const save = self.free_reg;
                const s = try self.operand_reg(source, null, depth + 1);
                try self.emit(.r_dstr_open, dst, s, 0);
                self.free_to(save);
            },
            .dstr_elem => |at| {
                const save = self.free_reg;
                const s = try self.operand_reg(at.source, null, depth + 1);
                try self.emit(.r_dstr_elem, dst, s, @intCast(at.start));
                self.free_to(save);
            },
            .dstr_rest => |at| {
                const save = self.free_reg;
                const s = try self.operand_reg(at.source, null, depth + 1);
                try self.emit(.r_dstr_rest, dst, s, @intCast(at.start));
                self.free_to(save);
            },
            .iter_step => |at| {
                const save = self.free_reg;
                const s = try self.operand_reg(at.state, null, depth + 1);
                const i = try self.operand_reg(at.index, null, depth + 1);
                try self.emit(.r_iter_step, dst, s, i);
                self.free_to(save);
            },
            .for_in_keys => |source| {
                const save = self.free_reg;
                const s = try self.operand_reg(source, null, depth + 1);
                try self.emit(.r_for_in_keys, dst, s, 0);
                self.free_to(save);
            },
            .iter_close_abrupt => |source| {
                const save = self.free_reg;
                const s = try self.operand_reg(source, null, depth + 1);
                try self.emit(.r_iter_close_abrupt, dst, s, 0);
                self.free_to(save);
            },
            // A destructuring assignment is lowered to a block at statement position; a residual
            // one (a nested sub-expression value) has no codegen.
            .destructure_assign => return error.Unimplemented,
            .object => |props| try self.compile_object_to(props, dst, depth),
            .array => |elems| try self.compile_array_to(elems, dst, depth),
            .set_prop => |sp| try self.compile_set_prop_to(sp.*, dst, depth),
            .set_index => |si| try self.compile_set_index_to(si.*, dst, depth),
            .super_member => |name| {
                const save = self.free_reg;
                const k = try self.reserve_reg();
                try self.emit(.r_make_string, k, try self.add_constant(.{ .bytes = name }), 0);
                try self.emit(.r_super_get, dst, k, 0);
                self.free_to(save);
            },
            .private_member => |m| {
                const save = self.free_reg;
                const o = try self.operand_reg(m.object, null, depth + 1);
                if (m.optional) try self.mark_opt_link(o);
                const k = try self.reserve_reg();
                try self.emit(.r_make_string, k, try self.add_constant(.{ .bytes = m.name }), 0);
                // r_private_get reads both operands before writing dst, so dst
                // may alias the object register.
                try self.emit(.r_private_get, dst, o, k);
                self.free_to(save);
            },
            .private_set => |sp| try self.compile_private_set_to(sp.*, dst, depth),
            .private_has => |m| {
                const save = self.free_reg;
                const o = try self.operand_reg(m.object, null, depth + 1);
                const k = try self.reserve_reg();
                try self.emit(.r_make_string, k, try self.add_constant(.{ .bytes = m.name }), 0);
                // r_private_has reads both operands before writing dst, so dst
                // may alias the object register.
                try self.emit(.r_private_has, dst, o, k);
                self.free_to(save);
            },
            .ternary => |t| try self.compile_ternary_to(t, dst, depth),
            .assign => |a| try self.compile_assign(a, dst, depth),
            .update => |u| try self.compile_update(u, dst, depth),
            .update_member => |u| try self.compile_update_member(u.*, dst, depth),
            .call => |c| try self.compile_call_to(c, dst, depth),
            .arrow => |arrow| try self.compile_arrow(arrow.*, dst, depth),
            .func => |func| try self.compile_func(func.*, dst, depth),
            .yield_, .yield_delegated => |operand| {
                if (!self.in_generator) return error.YieldOutsideGenerator;
                // A yield* step forwards no throw() or return() into its delegate yet, so it
                // stays out of try regions, where those would reach this frame's handlers.
                if (e.* == .yield_delegated and self.try_depth > 0) return error.TryAcrossYield;
                try self.compile_suspend(.r_yield, operand, dst, depth);
                // generator.return(v) resumes here asking to finish: close the for-of loops open
                // at this yield and leave every try region around it, running each finally on
                // the way out, then return v.
                const resumed: u32 = @intCast(self.code.items.len);
                try self.emit(.r_gen_return_check, 0, 0, 0);
                if (self.finalizers.items.len > 0) {
                    // A finally's statements recycle every temp, so v parks in the
                    // prescan-pinned retval local while they run, as a `return` does.
                    const slot = self.find_local_any(finally_return_name) orelse
                        return error.Unimplemented;
                    try self.emit(.r_mov, slot, dst, 0);
                    try self.unwind(0, 0);
                    try self.emit(.r_return, 0, slot, 0);
                } else {
                    try self.unwind(0, 0);
                    try self.emit(.r_return, 0, dst, 0);
                }
                self.patch_jump_uncond(resumed);
            },
            .await_ => |operand| {
                if (!self.in_async) return error.AwaitOutsideAsync;
                try self.compile_suspend(.r_await, operand, dst, depth);
            },
            .sequence => |exprs| {
                // Evaluate each operand left-to-right; all but the last go to a throwaway temp,
                // the last lands in dst (the sequence's value).
                assert(exprs.len >= 2);
                for (exprs[0 .. exprs.len - 1]) |seq_e| {
                    const save = self.free_reg;
                    const t = try self.reserve_reg();
                    try self.compile_expr_to(seq_e, t, depth + 1);
                    self.free_to(save);
                }
                try self.compile_expr_to(exprs[exprs.len - 1], dst, depth + 1);
            },
            .this_ => try self.emit(.r_load_this, dst, 0, 0),
            .new_target => try self.emit(.r_load_new_target, dst, 0, 0),
            .new_ => |n| try self.compile_new_to(n, dst, depth),
        }
    }

    // `delete operand` into reg[dst]. A property reference removes the own key and yields true;
    // a bare identifier is a binding (not deletable) and yields false without evaluating it; any
    // other operand is evaluated for effect, discarded, and yields true.
    fn compile_delete_to(
        self: *RegCompiler,
        operand: *const ast.Expr,
        dst: u32,
        depth: u32,
    ) Error!void {
        switch (operand.*) {
            .member => |m| {
                const save = self.free_reg;
                const o = try self.operand_reg(m.object, null, depth + 1);
                // r_delete_prop reads reg[o] (the object) before writing the boolean result, so
                // dst may alias the object register.
                try self.emit(.r_delete_prop, dst, o, try self.add_prop_site(m.name));
                self.free_to(save);
            },
            .index => |idx| {
                const save = self.free_reg;
                const o = try self.operand_reg(idx.object, idx.key, depth + 1);
                const k = try self.operand_reg(idx.key, null, depth + 1);
                try self.emit(.r_delete_index, dst, o, k);
                self.free_to(save);
            },
            .ident => try self.emit(.r_false, dst, 0, 0), // a binding cannot be deleted
            // `delete a?.b` is unmodeled: the generic arm below would evaluate and
            // discard without deleting, so it is rejected instead.
            .opt_chain => return error.Unimplemented,
            else => {
                const save = self.free_reg;
                const t = try self.reserve_reg();
                try self.compile_expr_to(operand, t, depth + 1);
                self.free_to(save);
                try self.emit(.r_true, dst, 0, 0);
            },
        }
    }

    // Compile a yield/await: materialize the operand into a fresh top temp t - the suspend
    // op's dst == a (the resume slot the VM zeroes and the resumed value lands in), with
    // b == seg_len, the count of live registers strictly below t. The split-save invariant the
    // VM asserts is t == param_count + seg_len, which holds because t is reserved at the
    // watermark (free_reg) and seg_len is the watermark minus the params. The suspend's
    // result (the sent/settled value) returns to reg[t]; deliver it to dst (a no-op when dst
    // is itself that temp, e.g. `var y = yield e`).
    fn compile_suspend(
        self: *RegCompiler,
        op: ROp,
        operand: *const ast.Expr,
        dst: u32,
        depth: u32,
    ) Error!void {
        assert(op == .r_yield or op == .r_await);
        assert(self.free_reg >= self.param_count); // temps live at or above the param region
        const save = self.free_reg;
        // The split base is param_count: every live register below the operand temp t (the
        // body vars and sibling temps) rides saved_stack, so seg_len counts from param_count.
        const seg_len = self.free_reg - self.param_count;
        const t = try self.reserve_reg();
        try self.compile_expr_to(operand, t, depth + 1);
        try self.emit(op, t, t, seg_len);
        if (dst != t) try self.emit(.r_mov, dst, t, 0);
        self.free_to(save);
    }

    fn compile_binary_to(
        self: *RegCompiler,
        b: ast.Expr.Binary,
        dst: u32,
        depth: u32,
    ) Error!void {
        switch (b.op) {
            // Short-circuit: compile both sides into dst, skipping the right when the left
            // already decides. `||` keeps a truthy left; `&&` keeps a falsy left; `??`
            // keeps a non-nullish left. The skipped-over write() on the right would drop
            // the short-circuited left.
            .or_, .and_, .nullish => {
                try self.compile_expr_to(b.left, dst, depth + 1);
                const op: ROp = switch (b.op) {
                    .or_ => .r_jump_if_true,
                    .and_ => .r_jump_if_false,
                    .nullish => .r_jump_if_not_nullish,
                    else => unreachable,
                };
                const j = try self.emit_jump_cond(op, dst);
                try self.compile_expr_to(b.right, dst, depth + 1);
                self.patch_jump_cond(j);
            },
            // Every other binary (incl. instanceof: left=x, right=ctor) reads both operands.
            else => {
                const save = self.free_reg;
                // Protect the left from a right-side store; the op then reads both
                // borrowed operands before writing dst (R3), so dst may alias a source.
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
        // Build the literal into a fresh temp, then move it to dst. This keeps dst's prior
        // value - and its shape - alive through the build, so a reused-local loop reuses the
        // shape transition each iteration instead of freeing it (the drop-old on dst) before the
        // new object exists and then recreating it (a shape-transition-cache thrash). Claim dst
        // first when it is at the watermark so the build temp lands strictly above it.
        if (dst == self.free_reg) _ = try self.reserve_reg();
        const obj = try self.reserve_reg();
        assert(obj != dst); // a distinct build register, so the closing r_mov to dst is sound
        try self.emit(.r_make_object, obj, @intCast(props.len), 0);
        for (props) |p| {
            const vsave = self.free_reg;
            if (p.value.* == .spread) {
                const src = try self.reserve_reg();
                try self.compile_expr_to(p.value.spread, src, depth + 1);
                try self.emit(.r_obj_extend, obj, src, 0);
                self.free_to(vsave);
                continue;
            }
            if (p.kind != .init) {
                const k = try self.reserve_reg();
                try self.compile_literal_key_to(p, k, depth);
                const v = try self.reserve_reg();
                try self.compile_expr_to(p.value, v, depth + 1);
                const op: bc.ROp = if (p.kind == .set) .r_init_setter else .r_init_getter;
                try self.emit(op, obj, k, v);
                self.free_to(vsave);
                continue;
            }
            if (p.computed) |key_expr| {
                const k = try self.reserve_reg();
                try self.compile_expr_to(key_expr, k, depth + 1);
                const v = try self.reserve_reg();
                try self.compile_expr_to(p.value, v, depth + 1);
                if (is_anonymous_fn(p.value)) try self.emit(.r_name_fn, 0, v, k);
                try self.emit(.r_define_index, obj, k, v);
                self.free_to(vsave);
                continue;
            }
            const v = try self.reserve_reg();
            self.set_name_hint(p.value, p.key);
            try self.compile_expr_to(p.value, v, depth + 1);
            // r_init_prop dups reg[v] into the object, so the value survives in reg[v] and
            // is lazily released when the slot is reused or the window unwinds.
            try self.emit(.r_init_prop, obj, v, try self.add_prop_site(p.key));
            self.free_to(vsave);
        }
        try self.emit(.r_mov, dst, obj, 0); // drop-old(dst) happens after the build, not before
        self.free_to(save);
    }

    // An array literal: compile each element into a consecutive temp, build the array into a
    // temp above the elements, then move it to dst. r_make_array moves reg[base..base+count]
    // into the array and nulls the sources. Building into a temp and r_mov'ing keeps dst's
    // prior value alive through the build (drop-old happens at the r_mov, after the build) -
    // the same discipline as compile_object_to, so a reused-local loop never drops dst before
    // the new array exists. Claim dst first when it is at the watermark so the element block
    // lands strictly above it.
    fn compile_array_to(
        self: *RegCompiler,
        elems: []const *ast.Expr,
        dst: u32,
        depth: u32,
    ) Error!void {
        var has_spread = false;
        for (elems) |elem| {
            if (elem.* == .spread) has_spread = true;
        }
        if (has_spread) return self.compile_array_spread_to(elems, dst, depth);
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg();
        const base = self.free_reg;
        for (elems) |elem| {
            const r = try self.reserve_reg();
            try self.compile_expr_to(elem, r, depth + 1);
        }
        const arr = try self.reserve_reg();
        assert(arr != dst); // a distinct build register, so the closing r_mov to dst is sound
        try self.emit(.r_make_array, arr, base, @intCast(elems.len));
        try self.emit(.r_mov, dst, arr, 0); // drop-old(dst) happens after the build, not before
        self.free_to(save);
    }

    // A spread-bearing array literal: build empty into a temp, append per
    // element (splicing spreads through the iterator protocol), then move to
    // dst - the same drop-old-after-build discipline as compile_array_to.
    fn compile_array_spread_to(
        self: *RegCompiler,
        elems: []const *ast.Expr,
        dst: u32,
        depth: u32,
    ) Error!void {
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg();
        const arr = try self.reserve_reg();
        try self.emit(.r_make_array, arr, 0, 0);
        for (elems) |elem| {
            const vsave = self.free_reg;
            if (elem.* == .spread) {
                const v = try self.operand_reg(elem.spread, null, depth + 1);
                try self.emit(.r_arr_extend, 0, arr, v);
            } else {
                const v = try self.operand_reg(elem, null, depth + 1);
                try self.emit(.r_arr_push, 0, arr, v);
            }
            self.free_to(vsave);
        }
        try self.emit(.r_mov, dst, arr, 0);
        self.free_to(save);
    }

    // `obj.name = value`: the object is evaluated before the value, the stack compiler's order
    // (compiler.zig compiles object then value; exec_set_prop pops value then object). The
    // object lands in a register `o`, the value in reg[dst] (the expression's result), then
    // r_set_prop dups reg[dst] into the object, leaving the value in reg[dst]. Two aliasing
    // guards keep it faithful: the object operand is protected from a value-side store into its
    // own local slot (`a.x = (a = e)`); and if the object borrowed dst itself (`x = (x.y = e)`,
    // where the outer assign hands its own slot as dst), it is copied to a fresh temp before the
    // value clobbers dst, so r_set_prop reads the object, not the just-stored value.
    fn compile_set_prop_to(
        self: *RegCompiler,
        sp: ast.Expr.SetProp,
        dst: u32,
        depth: u32,
    ) Error!void {
        const save = self.free_reg;
        // Claim dst if it sits at the watermark, so a fresh object temp lands strictly above it
        // and the value (compiled into dst) is not clobbered. free_to below reopens dst without
        // dropping it (free emits no drop); the value stays in reg.
        if (dst == self.free_reg) _ = try self.reserve_reg();
        var o = try self.operand_reg(sp.object, sp.value, depth + 1);
        if (o == dst) {
            // The object borrowed dst itself; copy it out before the value overwrites dst.
            const t = try self.reserve_reg();
            try self.emit(.r_mov, t, o, 0);
            o = t;
        }
        try self.compile_expr_to(sp.value, dst, depth + 1);
        assert(o != dst); // the object and the just-stored value occupy distinct registers
        try self.emit(.r_set_prop, o, dst, try self.add_prop_site(sp.name));
        self.free_to(save);
    }

    // An accessor entry's key into reg[k]: the computed expression, or the
    // literal name as a string constant.
    fn compile_literal_key_to(
        self: *RegCompiler,
        p: ast.Expr.Property,
        k: u32,
        depth: u32,
    ) Error!void {
        if (p.computed) |key_expr| {
            try self.compile_expr_to(key_expr, k, depth + 1);
            return;
        }
        assert(p.key.len > 0);
        const c = try self.add_constant(.{ .bytes = p.key });
        try self.emit(.r_make_string, k, c, 0);
    }

    // The brand-checked private store obj.#x = value: object and key into
    // temps, the value into dst (the expression result), then one op. Mirrors
    // compile_set_prop_to's claim-dst discipline.
    fn compile_private_set_to(
        self: *RegCompiler,
        sp: ast.Expr.SetProp,
        dst: u32,
        depth: u32,
    ) Error!void {
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg();
        var o = try self.operand_reg(sp.object, sp.value, depth + 1);
        if (o == dst) {
            const t = try self.reserve_reg();
            try self.emit(.r_mov, t, o, 0);
            o = t;
        }
        const k = try self.reserve_reg();
        try self.emit(.r_make_string, k, try self.add_constant(.{ .bytes = sp.name }), 0);
        try self.compile_expr_to(sp.value, dst, depth + 1);
        assert(o != dst and k != dst); // the value register stays distinct
        try self.emit(.r_private_set, o, k, dst);
        self.free_to(save);
    }

    // The computed store target[key] = value: object and key into temps, the
    // value into dst (the expression result), then one op. Mirrors
    // compile_set_prop_to's claim-dst discipline.
    fn compile_set_index_to(
        self: *RegCompiler,
        si: ast.Expr.SetIndex,
        dst: u32,
        depth: u32,
    ) Error!void {
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg();
        var o = try self.operand_reg(si.object, si.value, depth + 1);
        if (o == dst) {
            const t = try self.reserve_reg();
            try self.emit(.r_mov, t, o, 0);
            o = t;
        }
        var k = try self.operand_reg(si.key, si.value, depth + 1);
        if (k == dst) {
            const t = try self.reserve_reg();
            try self.emit(.r_mov, t, k, 0);
            k = t;
        }
        try self.compile_expr_to(si.value, dst, depth + 1);
        assert(o != dst);
        assert(k != dst);
        try self.emit(.r_set_index, o, k, dst);
        self.free_to(save);
    }

    // Assignment is an expression: it stores into the target and (when dst != null) yields
    // the value. compile_expr_to lands the value directly in the target's register, so the
    // value form is at most one extra dup.
    fn compile_assign(self: *RegCompiler, a: ast.Expr.Assign, dst: ?u32, depth: u32) Error!void {
        assert(a.name.len > 0);
        self.set_name_hint(a.value, a.name);
        switch (try self.resolve(a.name)) {
            .local => |slot| {
                if (self.local_import.items[slot]) return error.AssignToImport;
                if (self.local_const.items[slot]) return error.AssignToConst;
                try self.check_slot_hole(slot, a.name);
                if (self.local_boxed.items[slot]) {
                    // A boxed local mutates its shared cell: compute the value into a temp, store
                    // it into the cell, and leave it in dst as the expression's result.
                    const save = self.free_reg;
                    const t = try self.reserve_reg();
                    try self.compile_expr_to(a.value, t, depth + 1);
                    try self.emit(.r_store_cell, slot, t, 0);
                    if (dst) |dd| if (dd != t) try self.emit(.r_mov, dd, t, 0);
                    self.free_to(save);
                } else {
                    try self.compile_expr_to(a.value, slot, depth + 1);
                    if (dst) |dd| if (dd != slot) try self.emit(.r_mov, dd, slot, 0);
                }
            },
            // A captured-and-assigned binding is a shared cell: mutate it, visible to the
            // declaring frame. A by-value capture (never boxed) stays an illegal target.
            .capture => |idx| {
                if (!self.capture_is_cell(idx)) return error.AssignToNonLocal;
                if (self.captures.items[idx].from_import) return error.AssignToImport;
                // Scripts accept this write (const-ness does not survive
                // a script capture chain); only modules are stricter.
                if (self.module_env and self.captures.items[idx].from_const)
                    return error.AssignToConst;
                const save = self.free_reg;
                const t = try self.reserve_reg();
                try self.compile_expr_to(a.value, t, depth + 1);
                try self.emit_store_capture(idx, t, a.name); // captures[idx] = dup(t)
                if (dst) |dd| if (dd != t) try self.emit(.r_mov, dd, t, 0);
                self.free_to(save);
            },
            .global => {
                if (self.is_const_global(a.name)) return error.AssignToConst;
                // An undeclared name is an implicit / host global. The value is compiled
                // into the result register and r_store_global dups it into the registry,
                // leaving the register holding the value as the expression's result.
                const t = dst orelse try self.reserve_reg();
                try self.compile_expr_to(a.value, t, depth + 1);
                try self.emit(.r_store_global, try self.add_constant(.{ .bytes = a.name }), t, 0);
                if (dst == null) self.shrink_after(t);
            },
            // A named function expression's own name is immutable: in sloppy code the write is
            // silently dropped (the value stays the expression's result). Strict code's
            // TypeError is not modelled (the parser does not track strictness).
            .self => {
                const t = dst orelse try self.reserve_reg();
                try self.compile_expr_to(a.value, t, depth + 1);
                if (dst == null) self.shrink_after(t);
            },
            // A write before the declaration's line: the value is evaluated, then the store is
            // the ReferenceError (PutValue on an uninitialized binding).
            .tdz => {
                const save = self.free_reg;
                const t = try self.reserve_reg();
                try self.compile_expr_to(a.value, t, depth + 1);
                try self.emit_throw_tdz(a.name);
                self.free_to(save);
            },
        }
    }

    // ++x / x++ / --x / x-- as `x = x - delta` (ToNumber-coercing: `- (-1)` for ++, `- 1`
    // for --, matching the stack compiler). prefix yields the new value, postfix the old.
    // One ++/-- step on reg[cur] (`delta` is -1 for ++), with `k` a scratch register. A postfix
    // whose value is used (old_dst) yields ToNumber of the old value, the one conversion the
    // step makes (so a string `'3'++` yields the number 3 and valueOf runs once):
    // old_dst = cur - 0, cur = old_dst - delta. Otherwise cur = cur - delta.
    fn emit_step(self: *RegCompiler, cur: u32, k: u32, delta: f64, old_dst: ?u32) Error!void {
        if (old_dst) |dd| {
            try self.emit(.r_const, k, try self.add_constant(.{ .number = 0 }), 0);
            try self.emit(.r_sub, dd, cur, k);
            try self.emit(.r_const, k, try self.add_constant(.{ .number = delta }), 0);
            try self.emit(.r_sub, cur, dd, k);
        } else {
            try self.emit(.r_const, k, try self.add_constant(.{ .number = delta }), 0);
            try self.emit(.r_sub, cur, cur, k);
        }
    }

    // `o.p++` / `--o[k]`: the object and key evaluate once into temps; the read is ToNumber'd
    // once (emit_step); the write stores the new number; dst gets the old (postfix) or new
    // (prefix) number.
    fn compile_update_member(self: *RegCompiler, u: ast.Expr.UpdateMember, dst: u32, depth: u32) Error!void {
        const delta: f64 = if (u.inc) -1 else 1;
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg(); // keep dst below the temps
        const o = try self.reserve_reg();
        try self.compile_expr_to(u.object, o, depth + 1);
        const k: ?u32 = if (u.key) |key| blk: {
            const r = try self.reserve_reg();
            try self.compile_expr_to(key, r, depth + 1);
            break :blk r;
        } else null;
        const cur = try self.reserve_reg();
        // The read and the write each get their own cache site: a site a read warmed would let
        // the write's cached fast path skip the writability check (a frozen `o.v++` must not
        // write).
        const site: u32 = if (k == null) try self.add_prop_site(u.name) else 0;
        const set_site: u32 = if (k == null) try self.add_prop_site(u.name) else 0;
        if (k) |kr| try self.emit(.r_get_index, cur, o, kr) else try self.emit(.r_get_prop, cur, o, site);
        const t = try self.reserve_reg();
        try self.emit_step(cur, t, delta, if (u.prefix) null else dst);
        if (k) |kr| try self.emit(.r_set_index, o, kr, cur) else try self.emit(.r_set_prop, o, cur, set_site);
        if (u.prefix) try self.emit(.r_mov, dst, cur, 0);
        self.free_to(save);
    }

    fn compile_update(self: *RegCompiler, u: ast.Expr.Update, dst: ?u32, depth: u32) Error!void {
        _ = depth;
        const delta: f64 = if (u.inc) -1 else 1; // x = x - delta (ToNumber-coercing, like `-`)
        switch (try self.resolve(u.target)) {
            .local => |slot| {
                if (self.local_import.items[slot]) return error.AssignToImport;
                if (self.local_const.items[slot]) return error.AssignToConst;
                try self.check_slot_hole(slot, u.target);
                if (self.local_boxed.items[slot]) {
                    // A boxed local: deref the cell into a scratch, step it, and store it back.
                    const save = self.free_reg;
                    if (dst) |dd| {
                        if (dd == self.free_reg) _ = try self.reserve_reg();
                    }
                    const cur = try self.reserve_reg();
                    try self.emit(.r_load_cell, cur, slot, 0);
                    const k = try self.reserve_reg();
                    try self.emit_step(cur, k, delta, if (u.prefix) null else dst);
                    try self.emit(.r_store_cell, slot, cur, 0);
                    if (dst) |dd| if (u.prefix) try self.emit(.r_mov, dd, cur, 0); // new value
                    self.free_to(save);
                    return;
                }
                const save = self.free_reg;
                // If dst sits at the watermark (an unreserved result slot), claim it first so
                // the delta scratch lands strictly above it - otherwise the scratch would
                // alias dst and clobber the captured old/new value.
                if (dst) |dd| {
                    if (dd == self.free_reg) _ = try self.reserve_reg();
                }
                const k = try self.reserve_reg();
                try self.emit_step(slot, k, delta, if (u.prefix) null else dst);
                if (dst) |dd| if (u.prefix) try self.emit(.r_mov, dd, slot, 0); // prefix: the new value
                self.free_to(save);
            },
            // ++/-- on a captured-and-assigned binding mutates the shared cell.
            .capture => |idx| {
                if (!self.capture_is_cell(idx)) return error.AssignToNonLocal;
                if (self.captures.items[idx].from_import) return error.AssignToImport;
                if (self.module_env and self.captures.items[idx].from_const)
                    return error.AssignToConst;
                const save = self.free_reg;
                if (dst) |dd| {
                    if (dd == self.free_reg) _ = try self.reserve_reg();
                }
                const cur = try self.reserve_reg();
                if (self.captures.items[idx].tdz)
                    try self.emit_load_capture_tdz(cur, idx, u.target)
                else
                    try self.emit(.r_load_capture_cell, cur, idx, 0);
                const k = try self.reserve_reg();
                try self.emit_step(cur, k, delta, if (u.prefix) null else dst);
                try self.emit_store_capture(idx, cur, u.target);
                if (dst) |dd| if (u.prefix) try self.emit(.r_mov, dd, cur, 0); // new value
                self.free_to(save);
            },
            .global => {
                if (self.is_const_global(u.target)) return error.AssignToConst;
                const save = self.free_reg;
                if (dst) |dd| {
                    if (dd == self.free_reg) _ = try self.reserve_reg();
                }
                // Load the current value, compute new = cur - delta, store it back; the old
                // or new value is mov'd to dst per postfix/prefix.
                const name_c = try self.add_constant(.{ .bytes = u.target });
                const cur = try self.reserve_reg();
                try self.emit(self.load_global_op(u.target), cur, name_c, 0);
                const k = try self.reserve_reg();
                try self.emit_step(cur, k, delta, if (u.prefix) null else dst);
                if (dst) |dd| if (u.prefix) try self.emit(.r_mov, dd, cur, 0); // new value
                try self.emit(.r_store_global, name_c, cur, 0);
                self.free_to(save);
            },
            // ++/-- on a named function expression's own name: the value steps, the binding
            // stays (a sloppy write to it is dropped).
            .self => {
                const save = self.free_reg;
                if (dst) |dd| {
                    if (dd == self.free_reg) _ = try self.reserve_reg();
                }
                const cur = try self.reserve_reg();
                try self.emit(.r_load_self, cur, 0, 0);
                const k = try self.reserve_reg();
                try self.emit_step(cur, k, delta, if (u.prefix) null else dst);
                if (dst) |dd| if (u.prefix) try self.emit(.r_mov, dd, cur, 0); // new value
                self.free_to(save);
            },
            // ++/-- before the declaration's line reads the binding first: the ReferenceError.
            .tdz => try self.emit_throw_tdz(u.target),
        }
    }

    // A call lays the callee (plain) or receiver+method (method) and the args into a
    // contiguous window at the watermark, then emits r_call/r_call_method whose result lands
    // in reg[dst] after the callee unwinds. dst is kept strictly below the window (claimed if
    // it sits at the watermark), so the result register survives the call window's reuse.
    fn compile_call_to(self: *RegCompiler, c: ast.Expr.Call, dst: u32, depth: u32) Error!void {
        assert(c.args.len <= limits.call_args_max);
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg(); // claim dst below the window
        const base = self.free_reg;
        if (c.callee.* == .member) {
            // Method: reg[base] = receiver (this), reg[base+1] = the looked-up method.
            const m = c.callee.member;
            const recv = try self.reserve_reg();
            try self.compile_expr_to(m.object, recv, depth + 1);
            if (m.optional) try self.mark_opt_link(recv);
            const meth = try self.reserve_reg();
            try self.emit(.r_get_prop, meth, recv, try self.add_prop_site(m.name));
            for (c.args) |arg| {
                const r = try self.reserve_reg();
                try self.compile_expr_to(arg, r, depth + 1);
            }
            try self.emit(.r_call_method, dst, base, @intCast(c.args.len));
            try self.note_call(c.callee);
        } else if (c.callee.* == .index) {
            // Computed method obj[key](): reg[base] = receiver (this), reg[base+1] = obj[key].
            // The key is a transient above the method; the args reuse its register (its value is
            // dropped when an arg overwrites it, or at frame unwind for a zero-arg call).
            const x = c.callee.index;
            const recv = try self.reserve_reg();
            try self.compile_expr_to(x.object, recv, depth + 1);
            if (x.optional) try self.mark_opt_link(recv);
            const meth = try self.reserve_reg();
            const key = try self.reserve_reg();
            try self.compile_expr_to(x.key, key, depth + 1);
            try self.emit(.r_get_index, meth, recv, key);
            self.free_to(meth + 1);
            for (c.args) |arg| {
                const r = try self.reserve_reg();
                try self.compile_expr_to(arg, r, depth + 1);
            }
            try self.emit(.r_call_method, dst, base, @intCast(c.args.len));
            try self.note_call(c.callee);
        } else if (c.callee.* == .private_member) {
            // Private method obj.#m(): reg[base] = receiver (this), reg[base+1]
            // = the brand-checked method; the key is a transient above it.
            const m = c.callee.private_member;
            const recv = try self.reserve_reg();
            try self.compile_expr_to(m.object, recv, depth + 1);
            if (m.optional) try self.mark_opt_link(recv);
            const meth = try self.reserve_reg();
            const key = try self.reserve_reg();
            try self.emit(.r_make_string, key, try self.add_constant(.{ .bytes = m.name }), 0);
            try self.emit(.r_private_get, meth, recv, key);
            self.free_to(meth + 1);
            for (c.args) |arg| {
                const r = try self.reserve_reg();
                try self.compile_expr_to(arg, r, depth + 1);
            }
            try self.emit(.r_call_method, dst, base, @intCast(c.args.len));
            try self.note_call(c.callee);
        } else {
            // Plain: reg[base] = callee.
            const callee = try self.reserve_reg();
            try self.compile_expr_to(c.callee, callee, depth + 1);
            for (c.args) |arg| {
                const r = try self.reserve_reg();
                try self.compile_expr_to(arg, r, depth + 1);
            }
            try self.emit(.r_call, dst, base, @intCast(c.args.len));
            try self.note_call(c.callee);
        }
        self.free_to(save); // the window is consumed by the frame; the result is already in dst
    }

    // `new Callee(args)`: lay the callee and args into a contiguous window at the watermark,
    // then emit r_new whose result (the fresh instance, or the constructor's returned object)
    // lands in reg[dst]. `new a.b()` evaluates a.b as the plain callee, never a method receiver,
    // so this clones compile_call_to's plain branch. dst is kept strictly below the window so the
    // result register survives the call window's reuse.
    fn compile_new_to(self: *RegCompiler, n: ast.Expr.New, dst: u32, depth: u32) Error!void {
        assert(n.args.len <= limits.call_args_max);
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg(); // claim dst below the window
        const base = self.free_reg;
        const callee = try self.reserve_reg();
        try self.compile_expr_to(n.callee, callee, depth + 1);
        for (n.args) |arg| {
            const r = try self.reserve_reg();
            try self.compile_expr_to(arg, r, depth + 1);
        }
        try self.emit(.r_new, dst, base, @intCast(n.args.len));
        try self.note_call(n.callee);
        self.free_to(save); // the window is consumed by the frame; the result is already in dst
    }

    // `f(a, ...xs)`: the callee shapes mirror compile_call_to; the arguments land
    // as one array in the window's first arg slot, and the spread op re-expands it
    // in place. reserve_spread_area keeps the expansion inside the frame's window.
    fn compile_call_spread_to(
        self: *RegCompiler,
        cs: *const ast.Expr.CallSpread,
        dst: u32,
        depth: u32,
    ) Error!void {
        assert(cs.array.* == .array);
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg(); // claim dst below the window
        const base = self.free_reg;
        if (cs.callee.* == .member) {
            const m = cs.callee.member;
            const recv = try self.reserve_reg();
            try self.compile_expr_to(m.object, recv, depth + 1);
            if (m.optional) try self.mark_opt_link(recv);
            const meth = try self.reserve_reg();
            try self.emit(.r_get_prop, meth, recv, try self.add_prop_site(m.name));
            try self.compile_spread_args(cs.array, depth);
            try self.emit(.r_call_method_spread, dst, base, 0);
            try self.note_call(cs.callee);
        } else if (cs.callee.* == .index) {
            const x = cs.callee.index;
            const recv = try self.reserve_reg();
            try self.compile_expr_to(x.object, recv, depth + 1);
            if (x.optional) try self.mark_opt_link(recv);
            const meth = try self.reserve_reg();
            const key = try self.reserve_reg();
            try self.compile_expr_to(x.key, key, depth + 1);
            try self.emit(.r_get_index, meth, recv, key);
            self.free_to(meth + 1);
            try self.compile_spread_args(cs.array, depth);
            try self.emit(.r_call_method_spread, dst, base, 0);
            try self.note_call(cs.callee);
        } else if (cs.callee.* == .private_member) {
            const m = cs.callee.private_member;
            const recv = try self.reserve_reg();
            try self.compile_expr_to(m.object, recv, depth + 1);
            if (m.optional) try self.mark_opt_link(recv);
            const meth = try self.reserve_reg();
            const key = try self.reserve_reg();
            try self.emit(.r_make_string, key, try self.add_constant(.{ .bytes = m.name }), 0);
            try self.emit(.r_private_get, meth, recv, key);
            self.free_to(meth + 1);
            try self.compile_spread_args(cs.array, depth);
            try self.emit(.r_call_method_spread, dst, base, 0);
            try self.note_call(cs.callee);
        } else {
            const callee = try self.reserve_reg();
            try self.compile_expr_to(cs.callee, callee, depth + 1);
            try self.compile_spread_args(cs.array, depth);
            try self.emit(.r_call_spread, dst, base, 0);
            try self.note_call(cs.callee);
        }
        self.free_to(save);
    }

    // The argument array lands in the next window slot; the VM then expands its
    // elements into the registers after it, so the full call_args_max area is
    // reserved here to keep those writes inside the frame's window.
    fn compile_spread_args(self: *RegCompiler, array: *const ast.Expr, depth: u32) Error!void {
        const arr = try self.reserve_reg();
        try self.compile_expr_to(array, arr, depth + 1);
        assert(self.free_reg == arr + 1);
        while (self.free_reg < arr + limits.call_args_max) _ = try self.reserve_reg();
    }

    // The name an anonymous function or arrow takes from where it is first put (NamedEvaluation:
    // `var f = function () {}`, `f = () => 0`, `{ f: function () {} }`): set just before that
    // value compiles, taken (and cleared) by the function it names.
    // The script's own top-level let/const (through the parser's unscoped wrappers), in their
    // TDZ until their line (pending_lexicals).
    fn collect_pending_lexicals(self: *RegCompiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |s| switch (s) {
            .var_decl => |d| if (!d.is_var and !d.is_synthetic) try self.pending_lexicals.put(self.arena, d.name, {}),
            .block => |b| if (!b.scoped) try self.collect_pending_lexicals(b.stmts, depth + 1),
            else => {},
        };
    }

    fn set_name_hint(self: *RegCompiler, v: *const ast.Expr, name: []const u8) void {
        const anonymous = switch (v.*) {
            .func => |f| f.name == null,
            .arrow => true,
            else => false,
        };
        if (anonymous) self.name_hint = name;
    }

    fn take_name_hint(self: *RegCompiler, own: ?[]const u8) Error![]const u8 {
        defer self.name_hint = null;
        const name = own orelse self.name_hint orelse return "";
        return self.arena.dupe(u8, name);
    }

    fn compile_arrow(self: *RegCompiler, arrow: ast.Expr.Arrow, dst: u32, depth: u32) Error!void {
        const fn_name = try self.take_name_hint(arrow.inferred_name);
        var sub = RegCompiler{
            .arena = self.arena,
            .atoms = self.atoms,
            .persist = self.persist,
            .enclosing = self,
            .durable_names = self.durable_names,
            .module_env = self.module_env,
            .in_async = arrow.is_async,
            // An async arrow is a coroutine: its params are the saved-locals split base.
            .param_count = @intCast(arrow.params.len),
        };
        try sub.code.ensureTotalCapacityPrecise(self.arena, 16);
        try sub.constants.ensureTotalCapacityPrecise(self.arena, 8);
        // Determine which params/locals are captured-and-assigned (boxed) before reserving any.
        const boxing = switch (arrow.body) {
            .expr => |e| try box_pass.analyze_boxed(self.arena, arrow.params, &.{}, e),
            .block => |stmts| try box_pass.analyze_boxed(self.arena, arrow.params, stmts, null),
        };
        sub.param_exprs = arrow.param_exprs;
        sub.param_start = arrow.param_start;
        sub.boxed_names = boxing.boxed;
        sub.hoist_names = boxing.hoist_shared;
        sub.forward_names = boxing.forward_shared;
        // Params are pinned low visible registers; after this free_reg == reg_count == param_count.
        for (arrow.params) |param| {
            _ = try sub.declare_local(param, false, true);
            _ = try sub.reserve_reg();
        }
        // A rest parameter reads the arrow's own arguments, kept in a hidden slot after the params.
        const args_slot = if (arrow.has_rest) blk: {
            const slot = try sub.declare_local(ast.Expr.Arrow.arrow_args_name, false, true);
            _ = try sub.reserve_reg();
            break :blk slot;
        } else std.math.maxInt(u32);
        try sub.box_params_prologue(@intCast(arrow.params.len)); // box captured params at entry
        switch (arrow.body) {
            .expr => |e| {
                // An expression body declares no var, so there is nothing to pre-reserve.
                const t = try sub.reserve_reg();
                try sub.compile_expr_to(e, t, depth + 1);
                try sub.emit(.r_return, 0, t, 0);
            },
            .block => |stmts| {
                try sub.prescan_vars(stmts, depth + 1); // pin every body var + fn slot above temps
                sub.in_hoist = true; // hoist-time captures may bind still-invisible slots
                try sub.hoist_fn_decls(stmts, depth + 1); // build hoisted closures into their slots
                sub.in_hoist = false;
                for (stmts, 0..) |stmt, i| {
                    if (i == arrow.prologue_len) sub.show_hidden_vars();
                    sub.prologue_stmt = if (i < arrow.prologue_len) @intCast(i) else null;
                    try sub.compile_stmt(stmt, depth + 1);
                }
                // Falling off the end returns undefined.
                sub.stmt_reset();
                const t = try sub.reserve_reg();
                try sub.emit(.r_undef, t, 0, 0);
                try sub.emit(.r_return, 0, t, 0);
            },
        }
        try self.make_closure_for(
            &sub,
            @intCast(arrow.params.len),
            args_slot,
            false,
            arrow.is_async,
            false,
            true,
            dst,
            fn_name,
            arrow.length orelse @intCast(arrow.params.len),
        );
    }

    // Compile any `function` form into reg[dst] (a function expression, or a hoisted
    // declaration's closure). A plain function is a block-body arrow plus an optional self-
    // name; a generator/async is a coroutine (its call path is the coroutine backend's;
    // make_closure builds the value here). Async takes precedence over the generator flag.
    fn compile_func(self: *RegCompiler, func: ast.Expr.Func, dst: u32, depth: u32) Error!void {
        const fn_name = try self.take_name_hint(func.name orelse func.inferred_name);
        assert(func.params.len <= limits.call_args_max);
        const is_gen = func.is_generator and !func.is_async;
        var sub = RegCompiler{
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
            // The coroutine split base: params occupy reg [0, param_count), the saved_locals
            // window; every other live register rides saved_stack.
            .param_count = @intCast(func.params.len),
        };
        // A named plain function binds its own name inside the body (self-recursion via
        // r_load_self). A coroutine frame carries no closure, so generators/async skip it.
        if (func.name) |n| if (!is_gen and !func.is_async) {
            sub.self_name = n;
        };
        try sub.code.ensureTotalCapacityPrecise(self.arena, 16);
        try sub.constants.ensureTotalCapacityPrecise(self.arena, 8);
        const boxing = try box_pass.analyze_boxed_fn(self.arena, func.params, func.body);
        sub.param_exprs = func.param_exprs;
        sub.param_start = func.param_start;
        sub.boxed_names = boxing.boxed;
        sub.hoist_names = boxing.hoist_shared;
        sub.forward_names = boxing.forward_shared;
        for (func.params) |param| {
            _ = try sub.declare_local(param, false, true);
            _ = try sub.reserve_reg();
        }
        const arguments_slot = if (
            !box_pass.names_contain_arguments(func.params) and
            try box_pass.references_arguments_stmts(func.body, 0))
            try sub.declare_local("arguments", false, true)
        else
            std.math.maxInt(u32);
        if (arguments_slot != std.math.maxInt(u32)) _ = try sub.reserve_reg();
        // Box captured params - and a captured arguments binding, the slot right after them - at
        // entry; a `var` line naming one then writes through that cell.
        const entry_slots = func.params.len + @intFromBool(arguments_slot != std.math.maxInt(u32));
        try sub.box_params_prologue(@intCast(entry_slots));
        try sub.prescan_vars(func.body, depth + 1); // pin every body var + fn slot above temps
        sub.in_hoist = true; // hoist-time captures may bind still-invisible slots
        try sub.hoist_fn_decls(func.body, depth + 1); // build hoisted closures into their slots
        sub.in_hoist = false;
        for (func.body, 0..) |stmt, i| {
            if (i == func.prologue_len) sub.show_hidden_vars();
            sub.prologue_stmt = if (i < func.prologue_len) @intCast(i) else null;
            try sub.compile_stmt(stmt, depth + 1);
        }
        // Falling off the end returns undefined.
        sub.stmt_reset();
        const t = try sub.reserve_reg();
        try sub.emit(.r_undef, t, 0, 0);
        try sub.emit(.r_return, 0, t, 0);
        try self.make_closure_for(
            &sub,
            @intCast(func.params.len),
            arguments_slot,
            // The proto keeps the syntactic generator flag (an async generator is
            // both), so the runtime can tell an async generator from an async
            // function; body lowering still keys on is_gen (async wins there).
            func.is_generator,
            func.is_async,
            func.is_derived_ctor,
            false,
            dst,
            fn_name,
            func.length orelse @intCast(func.params.len),
        );
    }

    // The hoist pre-pass: after the scope's slots are pre-reserved (prescan_vars, each fn slot
    // still invisible) and before the body statements, build each function declaration's closure
    // into its binding (a global at top level, else its pinned slot) and flip the slot visible,
    // so the function is callable before its textual line. Walks loops / if / try / switch
    // bodies (their declarations hoist to the enclosing function/script scope), but never
    // crosses into a nested function body. A later same-name declaration overwrites the slot,
    // matching last-declaration resolution. A closure built here captures the scope's bindings
    // through their hoist-shared entry cells (in_hoist), so calling it observes each binding's
    // later writes - initializer lines, sibling hoists, assignments - like the spec's hoisting.
    fn hoist_fn_decls(self: *RegCompiler, stmts: []const ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |stmt| try self.hoist_fn_stmt(stmt, depth);
    }

    fn hoist_fn_stmt(self: *RegCompiler, stmt: ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (stmt) {
            .fn_decl => |func| try self.emit_fn_decl(func.*, depth),
            // A block is its own lexical scope: its fn decls bind at
            // their statement position (see the .fn_decl compile arm).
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

    fn emit_fn_decl(self: *RegCompiler, func: ast.Expr.Func, depth: u32) Error!void {
        const name = func.name.?;
        // A module-root function writes through its predeclared slot's
        // cell: r_init_cell would sever every capture and export alias.
        if (self.module_env and self.enclosing == null and self.scope_depth == 0) {
            const slot = self.find_local_any(name).?;
            assert(self.local_visible.items[slot]);
            if (self.local_boxed.items[slot]) {
                const save = self.free_reg;
                const t = try self.reserve_reg();
                try self.compile_func(func, t, depth + 1);
                try self.emit(.r_store_cell, slot, t, 0);
                self.free_to(save);
            } else {
                try self.compile_func(func, slot, depth + 1);
            }
            return;
        }
        // A top-level declaration is a global (the common path the function-bearing run takes);
        // inside a function it is the pre-reserved (visible) frame slot.
        if (self.enclosing == null and !self.top_level_locals) {
            const t = try self.reserve_reg();
            try self.compile_func(func, t, depth + 1);
            try self.emit(.r_store_global, try self.add_constant(.{ .bytes = name }), t, 0);
            self.shrink_after(t);
        } else {
            const slot = self.find_local_any(name).?; // pre-reserved (invisible) by prescan
            assert(slot < self.local_count());
            // Build the closure while the name is still invisible (straight-line reads before
            // the hoist keep the no-hoist rule), then flip the slot visible. A sibling's
            // reference binds the hoist-shared entry cell, so this write lands where every
            // already-built closure looks - forward references are late-bound through it. A
            // boxed-but-not-shared function name still boxes into a fresh cell.
            if (self.local_boxed.items[slot]) {
                const save = self.free_reg;
                const t = try self.reserve_reg();
                try self.compile_func(func, t, depth + 1);
                const through = self.is_hoist_name(name);
                try self.emit(if (through) .r_store_cell else .r_init_cell, slot, t, 0);
                self.free_to(save);
            } else {
                try self.compile_func(func, slot, depth + 1);
            }
            self.local_visible.items[slot] = true;
        }
    }

    // Finalizes a sub-compiler into a proto, then emits the capture gather (one r_mov per
    // capture, dup'ing the enclosing local into a contiguous block) and r_make_closure, which
    // moves the block into the new closure's captures and nulls the sources. dst (kept below
    // the gather block) holds the new closure.
    fn make_closure_for(
        self: *RegCompiler,
        sub: *RegCompiler,
        param_count: u32,
        arguments_slot: u32,
        is_generator: bool,
        is_async: bool,
        is_derived_ctor: bool,
        is_arrow: bool,
        dst: u32,
        name: []const u8,
        length: u32,
    ) Error!void {
        const proto = bc.FnProto{
            .name = name,
            .length = length,
            .chunk = try sub.finish(),
            .param_count = param_count,
            .capture_count = @intCast(sub.captures.items.len),
            .arguments_slot = arguments_slot,
            .is_generator = is_generator,
            .is_async = is_async,
            .is_derived_ctor = is_derived_ctor,
            .is_arrow = is_arrow,
        };
        const proto_index = try self.add_proto(proto);
        const save = self.free_reg;
        if (dst == self.free_reg) _ = try self.reserve_reg(); // claim dst below the gather block
        const cap_base = self.free_reg;
        for (sub.captures.items) |cap| {
            const r = try self.reserve_reg();
            switch (cap.src) {
                // Dup the enclosing local (a boxed one's register holds the shared cell).
                .local => |slot| try self.emit(.r_mov, r, slot, 0),
                // A transitive capture: dup the enclosing's own capture (a cell or value).
                .capture => |idx| try self.emit(.r_load_capture, r, idx, 0),
            }
        }
        try self.emit(.r_make_closure, dst, proto_index, cap_base);
        self.free_to(save);
    }

    // The boxed-param prologue: wrap each captured-and-assigned param's register in a fresh cell
    // at frame entry (params arrive as plain values), before the body or any closure that
    // captures them. A non-param boxed local is boxed at its declaration (r_init_cell) instead.
    fn box_params_prologue(self: *RegCompiler, param_count: u32) Error!void {
        self.entry_cells = param_count;
        var i: u32 = 0;
        while (i < param_count) : (i += 1) {
            if (self.local_boxed.items[i]) try self.emit(.r_make_cell, i, 0, 0);
        }
    }

    fn compile_stmt(self: *RegCompiler, stmt: ast.Stmt, depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        self.stmt_reset();
        switch (stmt) {
            .var_decl => |decl| try self.compile_var_decl(decl, depth),
            .expr => |expr| try self.compile_discard(expr, depth + 1),
            // The engine seeds import slots before the first instruction;
            // outside module_env reaching these arms is a bug.
            .import_decl => if (!self.module_env) return error.Unimplemented,
            .export_decl => |e| {
                if (!self.module_env) return error.Unimplemented;
                switch (e.*) {
                    .decl, .default_decl => |inner| try self.compile_stmt(inner.*, depth + 1),
                    .default_expr => |expr| {
                        const slot = self.find_local_any(box_pass.default_export_name).?;
                        assert(self.local_boxed.items[slot]);
                        const save = self.free_reg;
                        const t = try self.reserve_reg();
                        try self.compile_expr_to(expr, t, depth + 1);
                        try self.emit(.r_store_cell, slot, t, 0);
                        self.free_to(save);
                    },
                    .named, .named_from => {}, // meta-only; no code
                }
            },
            .block => |b| {
                // A lowering wrapper (scoped=false) is scope-transparent: its
                // statements belong to the enclosing lexical scope.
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
                // `return` is only meaningful inside a function; at the top level it is a
                // syntax error (the stack compiler's ReturnOutsideFunction). Inside a
                // finalizer it is a known restriction.
                if (self.enclosing == null) return error.ReturnOutsideFunction;
                if (self.finalizer_depth > 0) return error.Unimplemented;
                if (self.finalizers.items.len > 0) {
                    // The finalizers' statements recycle every temp, so the
                    // operand parks in the prescan-pinned retval local while
                    // they run (innermost first); the handlers die with the
                    // frame (they carry its fp).
                    const slot = self.find_local_any(finally_return_name) orelse
                        return error.Unimplemented;
                    if (val) |v| {
                        try self.compile_expr_to(v, slot, depth + 1);
                    } else {
                        try self.emit(.r_undef, slot, 0, 0);
                    }
                    try self.unwind(0, 0);
                    try self.emit(.r_return, 0, slot, 0);
                    return;
                }
                const t = try self.reserve_reg(); // stmt_reset pinned free_reg to local_count
                if (val) |v| {
                    try self.compile_expr_to(v, t, depth + 1);
                } else {
                    try self.emit(.r_undef, t, 0, 0);
                }
                // Every for-of left closes its iterator (its temps sit above t).
                if (self.closers.items.len > 0) try self.unwind(0, 0);
                try self.emit(.r_return, 0, t, 0);
            },
            // Already bound by the scope's hoist pre-pass (callable before its line).
            // At the top level the hoist pre-pass already bound it; inside a
            // lexical block it binds here, at its statement position (forward
            // calls within a block are a documented divergence).
            .fn_decl => |func| {
                if (self.scope_depth > self.switch_scopes) try self.emit_fn_decl(func.*, depth);
            },
            .throw_ => |operand| {
                // Materialize the value into a temp, then throw it: the op unwinds.
                const t = try self.reserve_reg();
                try self.compile_expr_to(operand, t, depth + 1);
                try self.emit(.r_throw, 0, t, 0);
                self.shrink_after(t);
            },
            .try_ => |t| try self.compile_try(t, depth),
            .switch_ => |sw| try self.compile_switch(sw, depth),
            .label => |label| try self.compile_label(label, depth),
            .break_ => |label| {
                if (label) |name| {
                    const target = self.find_label(name) orelse return error.IllegalBreak;
                    try self.unwind(target.try_depth, target.break_level + 1);
                    const j = try self.emit_jump_uncond();
                    try self.labeled_break_sites.append(self.arena, .{ .name = name, .index = j });
                    return;
                }
                // A break outside any switch/loop is a syntax error; else emit a forward jump
                // (target patched to the enclosing region's end) and record it.
                if (self.break_depth == 0) return error.IllegalBreak;
                try self.unwind(self.break_try_depth, self.break_depth);
                const j = try self.emit_jump_uncond();
                try self.break_sites.append(self.arena, j);
            },
            .continue_ => |label| {
                if (label) |name| {
                    const target = self.find_label(name) orelse return error.IllegalContinue;
                    if (!target.is_loop) return error.IllegalContinue;
                    try self.unwind(target.try_depth, target.break_level + 2);
                    const j = try self.emit_jump_uncond();
                    try self.labeled_continue_sites.append(
                        self.arena,
                        .{ .name = name, .index = j },
                    );
                    return;
                }
                // A continue outside any loop is a syntax error; else emit a jump recorded for
                // the nearest enclosing loop to patch to its continue target.
                if (self.continue_depth == 0) return error.IllegalContinue;
                // An unlabeled continue stays in its innermost loop, so it leaves no for-of.
                try self.unwind(self.loop_try_depth, std.math.maxInt(u32));
                const j = try self.emit_jump_uncond();
                try self.continue_sites.append(self.arena, j);
            },
        }
    }

    // hidden: the finalizer is being inlined by an unwind that already left its region, so an
    // unwind compiled inside it (a yield's return path) skips it and every region inside it.
    const Finalizer = struct { stmts: []const ast.Stmt, owner_depth: u32, hidden: bool = false };

    // A jump that exits try regions discards each armed handler on the way out and runs the
    // region's finalizer right after its pop (innermost first), so `break`/`continue`/`return`
    // through try/finally observe the spec's cleanup order. The finalizer stack itself is
    // restored by the enclosing compile_try_finally; only code is emitted here.
    // A jump leaving regions down to try depth `target_try_depth` and breakable level `floor`:
    // innermost first, each for-of left (level >= floor) closes its iterator, and each try region
    // left pops its handler and runs its finalizer, so a for-of inside a try closes before the
    // try's finally runs and one outside it closes after.
    fn unwind(self: *RegCompiler, target_try_depth: u32, floor: u32) Error!void {
        assert(self.try_depth >= target_try_depth);
        var td = self.try_depth;
        var ci = self.closers.items.len;
        var fi = self.finalizers.items.len;
        while (true) {
            while (ci > self.closer_floor and self.closers.items[ci - 1].level >= floor and
                self.closers.items[ci - 1].try_depth == td)
            {
                ci -= 1;
                const save = self.free_reg;
                const t = try self.reserve_reg();
                try self.compile_expr_to(self.closers.items[ci].state, t, 0);
                try self.emit(.r_iter_close, 0, t, 0);
                self.free_to(save);
            }
            if (td == target_try_depth) break;
            try self.emit(.r_pop_handler, 0, 0, 0);
            while (fi > 0 and self.finalizers.items[fi - 1].hidden) fi -= 1;
            while (fi > 0 and self.finalizers.items[fi - 1].owner_depth == td) {
                fi -= 1;
                try self.compile_left_finalizer(fi, td);
            }
            td -= 1;
        }
    }

    // Inlines finalizer `fi` for an unwind that has already popped region `td`'s handler. While
    // it compiles, the regions from `td` in are left: an unwind inside it (a yield's return path
    // in a finally) starts outside them and never inlines this finalizer or an inner one again.
    fn compile_left_finalizer(self: *RegCompiler, fi: usize, td: u32) Error!void {
        assert(td > 0);
        assert(self.finalizers.items[fi].owner_depth == td);
        const saved_depth = self.try_depth;
        const top = self.finalizers.items.len;
        // Only the entries this call hides are shown again after it: an enclosing inlining's
        // stay hidden.
        const mine = try self.arena.alloc(bool, top);
        for (self.finalizers.items[0..top], mine) |*f, *m| {
            m.* = !f.hidden and f.owner_depth >= td;
            if (m.*) f.hidden = true;
        }
        self.try_depth = td - 1;
        defer {
            self.try_depth = saved_depth;
            for (self.finalizers.items[0..top], mine) |*f, m| {
                if (m) f.hidden = false;
            }
        }
        assert(mine[fi]);
        try self.compile_finalizer(self.finalizers.items[fi].stmts, 0);
        // A try inside the finalizer pushed and popped its own entries: the list is back.
        assert(self.finalizers.items.len == top);
    }

    // The load op for a global name: a collected top-level `var` reads
    // undefined before its line instead of throwing.
    fn load_global_op(self: *RegCompiler, name: []const u8) bc.ROp {
        if (self.root().hoisted_globals.contains(name)) return .r_load_global_or_undef;
        return .r_load_global;
    }

    fn find_label(self: *const RegCompiler, name: []const u8) ?LabelRegion {
        var i = self.labels.items.len;
        while (i > self.label_floor) {
            i -= 1;
            const label = self.labels.items[i];
            if (std.mem.eql(u8, label.name, name)) return label;
        }
        return null;
    }

    fn compile_label(self: *RegCompiler, label: ast.Stmt.Label, depth: u32) Error!void {
        if (self.find_label(label.name) != null) return error.IllegalBreak;
        const break_base = self.labeled_break_sites.items.len;
        const continue_base = self.labeled_continue_sites.items.len;
        try self.labels.append(self.arena, .{
            .name = label.name,
            .is_loop = label.is_loop,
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

    fn patch_labeled_breaks(self: *RegCompiler, name: []const u8, base: usize) void {
        var write = base;
        for (self.labeled_break_sites.items[base..]) |site| {
            if (std.mem.eql(u8, site.name, name)) {
                self.patch_jump_uncond(site.index);
            } else {
                self.labeled_break_sites.items[write] = site;
                write += 1;
            }
        }
        self.labeled_break_sites.shrinkRetainingCapacity(write);
    }

    fn patch_labeled_continues(
        self: *RegCompiler,
        name: []const u8,
        base: usize,
        target: u32,
    ) void {
        var write = base;
        for (self.labeled_continue_sites.items[base..]) |site| {
            if (std.mem.eql(u8, site.name, name)) {
                self.patch_jump_uncond_to(site.index, target);
            } else {
                self.labeled_continue_sites.items[write] = site;
                write += 1;
            }
        }
        self.labeled_continue_sites.shrinkRetainingCapacity(write);
    }

    fn discard_unpatched_continues(self: *RegCompiler, name: []const u8, base: usize) void {
        var write = base;
        for (self.labeled_continue_sites.items[base..]) |site| {
            if (!std.mem.eql(u8, site.name, name)) {
                self.labeled_continue_sites.items[write] = site;
                write += 1;
            }
        }
        self.labeled_continue_sites.shrinkRetainingCapacity(write);
    }

    // A `switch`: compile_stmt's stmt_reset pinned free_reg to local_count. Reserve a temp `d`
    // for the discriminant; it holds the value through the whole dispatch chain (each test
    // frees its temps back to just above d). The dispatch chain compares d against each case
    // test with === (r_eq) and, on a match, takes a conditional jump to that body; a non-match
    // falls to the next test, then an unconditional default_jump reaches the default body (or
    // past every body). Bodies run in source order and fall through (a missing break is a
    // fall-through). `d` needs no explicit drop and is no UAF: the dispatch fully runs (one
    // r_jump_if_true taken, or the r_jump to default) before any body executes, and once a body
    // runs its stmt_reset reopens d's slot, so a body temp reuses it (write drops the old
    // discriminant once) or unwind_all drops it (R5). Lowers to existing ops only, so the two
    // backends stay byte-identical by construction. Patching: a case-body jump is conditional
    // (patch field b via patch_jump_cond); the default and every break are unconditional
    // (patch field a via patch_jump_uncond). Never mix them up.
    fn compile_switch(self: *RegCompiler, sw: ast.Stmt.Switch, depth: u32) Error!void {
        assert(sw.cases.len <= limits.switch_case_max);
        assert(self.free_reg == self.local_count()); // stmt_reset pinned the watermark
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
            if (!self.local_boxed.items[slot]) try self.emit(.r_hole, slot, 0, 0);
        }
        if (self.free_reg < self.local_count()) self.free_reg = self.local_count();
        defer self.exit_scope(sc);
        const d = try self.reserve_reg();
        try self.compile_expr_to(sw.disc, d, depth + 1);
        const save = self.free_reg; // each test's temps free back to here; d stays pinned below
        const body_targets = try self.arena.alloc(u32, sw.cases.len);
        for (sw.cases, 0..) |case, i| {
            if (case.test_) |t| {
                const tr = try self.operand_reg(t, null, depth + 1);
                const cmp = try self.reserve_reg();
                try self.emit(.r_eq, cmp, d, tr);
                body_targets[i] = try self.emit_jump_cond(.r_jump_if_true, cmp); // match -> body
                self.free_to(save);
            }
        }
        // No test matched: jump to the default body, or past every body when there is none.
        const default_jump = try self.emit_jump_uncond();
        const break_base = self.break_sites.items.len;
        self.break_depth += 1;
        const break_try_save = self.break_try_depth;
        self.break_try_depth = self.try_depth;
        for (sw.cases, 0..) |case, i| {
            if (case.test_ != null) self.patch_jump_cond(body_targets[i]); // cond -> field b
            if (sw.default_index) |dd| if (dd == i) self.patch_jump_uncond(default_jump);
            for (case.body) |s| try self.compile_stmt(s, depth + 1);
        }
        self.break_depth -= 1;
        self.break_try_depth = break_try_save;
        if (sw.default_index == null) self.patch_jump_uncond(default_jump);
        // Patch every break in this switch's bodies to here (uncond -> field a), then forget
        // them - they belong to this switch only.
        for (self.break_sites.items[break_base..]) |j| self.patch_jump_uncond(j);
        self.break_sites.shrinkRetainingCapacity(break_base);
        assert(self.break_sites.items.len == break_base); // this switch's breaks are all trimmed
    }

    // A try/catch (a try with a finally clause, or a try with no catch, returns Unimplemented).
    // r_push_handler opens the region over the try block with the prescan-pinned catch slot as
    // catch_reg; r_pop_handler discards it on normal completion, then a jump skips the catch.
    // The unwind writes the thrown value into catch_reg, so a named catch flips its slot visible
    // at the catch entry (the binding is readable from there onward); a bare catch leaves its
    // shared sentinel slot invisible (the value is just discarded at frame unwind).
    fn compile_try(self: *RegCompiler, t: *const ast.Stmt.Try, depth: u32) Error!void {
        if (t.finally_block) |fin| return self.compile_try_finally(t, fin, depth);
        try self.compile_try_catch(t, depth);
    }

    // try/finally: an outer handler guards the whole try[/catch]; the
    // finalizer compiles inline on the normal path and again on the outer
    // catch path (run, then rethrow the value the unwind wrote into the
    // shared finally slot). Jumps that exit the region get their own inline
    // copy (unwind), so every exit runs the finalizer exactly once.
    fn compile_try_finally(
        self: *RegCompiler,
        t: *const ast.Stmt.Try,
        fin: []const ast.Stmt,
        depth: u32,
    ) Error!void {
        assert(t.finally_block != null);
        const rethrow_slot = self.find_local_any(finally_catch_name) orelse
            return error.Unimplemented;
        assert(rethrow_slot < self.local_count());
        const outer_push: u32 = @intCast(self.code.items.len);
        try self.emit(.r_push_handler, rethrow_slot, 0, 0);
        self.try_depth += 1;
        try self.finalizers.append(self.arena, .{ .stmts = fin, .owner_depth = self.try_depth });
        if (t.catch_block != null) {
            try self.compile_try_catch(t, depth);
        } else {
            for (t.block) |s| try self.compile_stmt(s, depth + 1);
        }
        _ = self.finalizers.pop();
        self.try_depth -= 1;
        try self.emit(.r_pop_handler, 0, 0, 0);
        try self.compile_finalizer(fin, depth);
        const end_jump = try self.emit_jump_uncond();
        self.patch_handler_pc(outer_push); // catch entry: the value sits in rethrow_slot
        try self.compile_finalizer(fin, depth);
        try self.emit(.r_throw, 0, rethrow_slot, 0);
        self.patch_jump_uncond(end_jump);
    }

    // A finalizer body compiles with the jump surface closed: bare break and
    // continue see no enclosing region, outer labels sit below the floor, and
    // `return` rejects - the finalizer runs to completion (or throws, which
    // per spec replaces the in-flight completion) on every path it is inlined.
    fn compile_finalizer(self: *RegCompiler, fin: []const ast.Stmt, depth: u32) Error!void {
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

    fn compile_try_catch(self: *RegCompiler, t: *const ast.Stmt.Try, depth: u32) Error!void {
        const catch_block = t.catch_block orelse return error.Unimplemented; // a catch is required
        const catch_slot = if (t.catch_binding != null)
            self.catch_slots.get(t).?
        else
            self.find_local_any(bare_catch_name).?;
        assert(catch_slot < self.local_count());
        const push_idx: u32 = @intCast(self.code.items.len);
        try self.emit(.r_push_handler, catch_slot, 0, 0); // a = catch_pc, patched below
        self.try_depth += 1;
        for (t.block) |s| try self.compile_stmt(s, depth + 1);
        self.try_depth -= 1;
        try self.emit(.r_pop_handler, 0, 0, 0);
        const end_jump = try self.emit_jump_uncond();
        self.patch_handler_pc(push_idx); // catch_pc = the catch entry
        // A named binding is live and visible in its catch block, where it shadows every other
        // binding of its name (a var, an outer catch's), whatever their slot order; a bare
        // catch stays invisible.
        var shadowed: std.ArrayList(u32) = .empty;
        if (t.catch_binding) |name| {
            for (self.locals.items, 0..) |n, i| {
                if (i == catch_slot or self.local_dead.items[i] or !std.mem.eql(u8, n, name)) continue;
                self.local_dead.items[i] = true;
                try shadowed.append(self.arena, @intCast(i));
            }
            self.local_dead.items[catch_slot] = false;
            self.local_visible.items[catch_slot] = true;
        }
        // A boxed catch binding: the unwind wrote the thrown value into the catch register; box
        // it into a fresh cell so a closure that captures-and-assigns it shares one binding.
        if (t.catch_binding != null and self.local_boxed.items[catch_slot]) {
            try self.emit(.r_make_cell, catch_slot, 0, 0);
        }
        for (catch_block) |s| try self.compile_stmt(s, depth + 1);
        if (t.catch_binding != null) {
            self.local_dead.items[catch_slot] = true;
            for (shadowed.items) |i| self.local_dead.items[i] = false;
        }
        self.patch_jump_uncond(end_jump);
    }

    fn compile_var_decl(self: *RegCompiler, decl: ast.Stmt.VarDecl, depth: u32) Error!void {
        // A top-level let/const leaves its TDZ once its initializer has compiled.
        defer if (!decl.is_var and self.scope_depth == 0) {
            _ = self.pending_lexicals.remove(decl.name);
        };
        if (decl.value) |v| self.set_name_hint(v, decl.name);
        // A block-scoped let/const claims the fresh slot its block prescanned
        // (enter_scope); the initializer compiles while the slot is still in
        // its TDZ, so `let z = z` is the spec's error. Mirrors compiler.zig.
        if (!decl.is_var and !decl.is_synthetic) {
            if (self.peek_tdz_slot(decl.name)) |slot| {
                if (self.local_boxed.items[slot]) {
                    const save = self.free_reg;
                    const t = try self.reserve_reg();
                    if (decl.value) |expr| {
                        // A closure in the initializer binds the block's cell (`let f = (n) =>
                        // f(n - 1)`); the initializer's own reads still meet the TDZ.
                        const was = self.init_slot;
                        self.init_slot = slot;
                        defer self.init_slot = was;
                        try self.compile_expr_to(expr, t, depth + 1);
                    } else {
                        try self.emit(.r_undef, t, 0, 0);
                    }
                    // The cell was pre-made at scope entry (hoisted captures
                    // share it); write into it, never replace it.
                    try self.emit(.r_store_cell, slot, t, 0);
                    self.free_to(save);
                } else if (decl.value) |expr| {
                    try self.compile_expr_to(expr, slot, depth + 1);
                } else {
                    try self.emit(.r_undef, slot, 0, 0);
                }
                self.local_tdz.items[slot] = false;
                self.local_visible.items[slot] = true;
                self.local_const.items[slot] = decl.is_const;
                return;
            }
        }
        // A top-level `var` is a global when the run keeps top-level globals (a closure-
        // bearing run); a script run with no functions makes it a pinned frame local. Inside
        // a function it is always a frame local. A module root never routes here.
        // (Inside a catch block a var naming the catch binding writes that binding instead.)
        if (self.enclosing == null and !self.top_level_locals and !self.module_env and
            !decl.is_synthetic and !(decl.is_var and self.resolve_local(decl.name) != null))
        {
            if (decl.is_const) try self.const_globals.append(self.arena, decl.name);
            if (decl.value == null and decl.is_var) return;
            const t = try self.reserve_reg();
            if (decl.value) |expr| {
                try self.compile_expr_to(expr, t, depth + 1);
            } else {
                try self.emit(.r_undef, t, 0, 0);
            }
            // r_store_global dups the value into the registry; the temp is left for reuse.
            try self.emit(.r_store_global, try self.add_constant(.{ .bytes = decl.name }), t, 0);
            self.shrink_after(t);
            return;
        }
        // The slot was pre-reserved at scope entry (so the temp watermark sits above every var
        // and a loop's cond/update temps cannot land on it). Locate it (visibility-blind: the
        // var is in scope here even while still invisible), compile the initializer while the
        // name is still invisible so `var x = x` resolves x to an outer/global (the oracle's
        // declare-after-compile order), then flip it visible. A duplicate declaration reuses the
        // one slot, and the latest declaration's const-ness wins (matching the oracle's
        // latest-shadows resolution).
        // A declaration the prescan could not see (out-of-subset input) is a
        // real error, never an unchecked unwrap.
        const slot = self.find_local_any(decl.name) orelse return error.Unimplemented;
        assert(slot < self.local_count());
        assert(self.free_reg >= self.local_count()); // stmt_reset put the watermark above the vars
        // A store here would clobber a prior `x = 5;` write - and on a
        // seeded module slot, the cell importers share.
        if (decl.value == null and
            decl.is_var and
            self.enclosing == null and
            (self.top_level_locals or self.module_env))
        {
            // Redeclaring a const binding must never strip its const-ness
            // (`const c; var c; c = 2` stays an error).
            if (self.local_const.items[slot] and self.local_visible.items[slot]) {
                return error.AssignToConst;
            }
            self.local_visible.items[slot] = true;
            return;
        }
        // `var x;` assigns nothing: a parameter, an earlier value, or a loop's last value stays
        // (the slot starts undefined). A boxed var keeps its store, which makes its shared cell -
        // unless it is a parameter, whose cell the entry prologue already made.
        if (decl.value == null and decl.is_var and
            (!self.local_boxed.items[slot] or slot < self.entry_cells or self.is_entry_celled_var(slot, decl)))
        {
            // Redeclaring a const binding stays the early error it is with an initializer.
            if (self.local_const.items[slot] and self.local_visible.items[slot]) {
                return error.AssignToConst;
            }
            self.local_const.items[slot] = false;
            self.local_visible.items[slot] = true;
            return;
        }
        if (self.local_boxed.items[slot]) {
            // A boxed (captured-and-assigned) local: compute the value into a temp while the
            // name is still invisible, then box it into a fresh cell (dropping any prior cell, a
            // loop re-entry). The temp moves into the cell, so the slot owns exactly the cell.
            const save = self.free_reg;
            const t = try self.reserve_reg();
            if (decl.value) |expr| {
                try self.compile_expr_to(expr, t, depth + 1);
            } else {
                try self.emit(.r_undef, t, 0, 0);
            }
            // A module root and a hoist-shared binding write through the cell (r_init_cell
            // would sever the captures a hoisted declaration took at entry); any other boxed
            // var re-cells so a loop re-entry gets a fresh binding.
            const module_root = self.module_env and self.enclosing == null;
            const through = module_root or self.is_hoist_name(decl.name) or
                self.is_entry_celled_var(slot, decl) or (slot < self.entry_cells and !self.param_exprs);
            try self.emit(if (through) .r_store_cell else .r_init_cell, slot, t, 0);
            self.free_to(save);
        } else if (decl.value) |expr| {
            try self.compile_expr_to(expr, slot, depth + 1);
        } else {
            // Clear a stale lazy-freed temp that may occupy this slot mid-run.
            try self.emit(.r_undef, slot, 0, 0);
        }
        if (self.local_const.items[slot] and self.local_visible.items[slot]) {
            return error.AssignToConst;
        }
        self.local_const.items[slot] = decl.is_const;
        self.local_visible.items[slot] = true;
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

    // Enter a loop's break/continue region: record the site-stack bases and bump both depths.
    // exit_loop patches this loop's break sites to the loop end and its continue sites to the
    // continue target, then trims both back. A nested loop/switch claims its own base, so each
    // region patches only its own sites (LIFO).
    const LoopRegion = struct {
        break_base: usize,
        continue_base: usize,
        break_try_save: u32,
        loop_try_save: u32,
    };

    fn enter_loop(self: *RegCompiler) LoopRegion {
        const region: LoopRegion = .{
            .break_base = self.break_sites.items.len,
            .continue_base = self.continue_sites.items.len,
            .break_try_save = self.break_try_depth,
            .loop_try_save = self.loop_try_depth,
        };
        self.break_depth += 1;
        self.continue_depth += 1;
        // Crossed trys measure from here (no try of an outer region sits
        // between this loop and a break/continue in it).
        self.break_try_depth = self.try_depth;
        self.loop_try_depth = self.try_depth;
        return region;
    }

    // Patch this loop's continue sites to `continue_target` and its break sites to the current
    // end (the loop exit), then trim both stacks and drop the depths. break and continue jumps
    // are unconditional (their target rides RInst.a).
    fn exit_loop(self: *RegCompiler, region: LoopRegion, continue_target: u32) void {
        self.break_depth -= 1;
        self.continue_depth -= 1;
        self.break_try_depth = region.break_try_save;
        self.loop_try_depth = region.loop_try_save;
        for (self.continue_sites.items[region.continue_base..]) |j| {
            self.patch_jump_uncond_to(j, continue_target);
        }
        self.continue_sites.shrinkRetainingCapacity(region.continue_base);
        for (self.break_sites.items[region.break_base..]) |j| self.patch_jump_uncond(j);
        self.break_sites.shrinkRetainingCapacity(region.break_base);
        assert(self.continue_sites.items.len == region.continue_base);
        assert(self.break_sites.items.len == region.break_base);
    }

    // The label chain naming the loop being compiled; the caller patches its
    // continues for every name, then the chain is spent.
    fn consume_loop_labels(self: *RegCompiler) Error![]const []const u8 {
        const names = try self.arena.dupe([]const u8, self.pending_loop_labels.items);
        self.pending_loop_labels.clearRetainingCapacity();
        return names;
    }

    fn compile_while(self: *RegCompiler, w: ast.Stmt.While, depth: u32) Error!void {
        const label_names = try self.consume_loop_labels();
        const labeled_continue_base = self.labeled_continue_sites.items.len;
        const loop_start: u32 = @intCast(self.code.items.len);
        const save = self.free_reg;
        const c = try self.reserve_reg();
        try self.compile_expr_to(w.cond, c, depth + 1);
        const exit = try self.emit_jump_cond(.r_jump_if_false, c);
        self.free_to(save); // the cond temp is dead before the body
        const region = self.enter_loop();
        if (w.iter_state) |state| try self.closers.append(self.arena, .{
            .state = state,
            .level = self.break_depth,
            .try_depth = self.try_depth,
        });
        try self.compile_stmt(w.body.*, depth + 1);
        if (w.iter_state != null) _ = self.closers.pop();
        try self.emit(.r_jump, 0, loop_start, 0);
        self.patch_jump_cond(exit);
        // continue re-tests the condition: its target is the loop's cond test (loop_start).
        self.exit_loop(region, loop_start);
        for (label_names) |name| {
            self.patch_labeled_continues(name, labeled_continue_base, loop_start);
        }
    }

    // `do { body } while (cond)`: the body runs once, then a conditional back-edge repeats it
    // while cond stays truthy. continue jumps to the cond test (continue_target).
    fn compile_do_while(self: *RegCompiler, dw: ast.Stmt.DoWhile, depth: u32) Error!void {
        const label_names = try self.consume_loop_labels();
        const labeled_continue_base = self.labeled_continue_sites.items.len;
        const loop_start: u32 = @intCast(self.code.items.len);
        const region = self.enter_loop();
        try self.compile_stmt(dw.body.*, depth + 1);
        const continue_target: u32 = @intCast(self.code.items.len);
        const save = self.free_reg;
        const c = try self.reserve_reg();
        try self.compile_expr_to(dw.cond, c, depth + 1);
        // cond false: fall through to the exit; cond true: take the back-edge to the body.
        const exit = try self.emit_jump_cond(.r_jump_if_false, c);
        self.free_to(save);
        try self.emit(.r_jump, 0, loop_start, 0);
        self.patch_jump_cond(exit);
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
    fn per_iteration_copy(self: *RegCompiler, init: ?*const ast.Stmt) Error!void {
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
                const save = self.free_reg;
                const t = try self.reserve_reg();
                try self.emit(.r_load_cell, t, slot, 0);
                try self.emit(.r_init_cell, slot, t, 0);
                self.free_to(save);
            },
            else => {},
        };
    }

    fn compile_for(self: *RegCompiler, f: ast.Stmt.For, depth: u32) Error!void {
        const label_names = try self.consume_loop_labels();
        const labeled_continue_base = self.labeled_continue_sites.items.len;
        // The init may declare a pinned loop var; it stays in scope after the loop (the
        // subset has no block scoping, matching the oracle).
        if (f.init) |init_stmt| try self.compile_stmt(init_stmt.*, depth + 1);
        try self.per_iteration_copy(f.init);
        const loop_start: u32 = @intCast(self.code.items.len);
        var exit: ?u32 = null;
        if (f.cond) |cond| {
            const save = self.free_reg;
            const c = try self.reserve_reg();
            try self.compile_expr_to(cond, c, depth + 1);
            exit = try self.emit_jump_cond(.r_jump_if_false, c);
            self.free_to(save);
        }
        const region = self.enter_loop();
        try self.compile_stmt(f.body.*, depth + 1);
        // continue runs the update then re-tests: its target is the update (or the back-edge
        // when there is no update).
        self.stmt_reset(); // the body's temps are dead; the update reuses their slots
        const continue_target: u32 = @intCast(self.code.items.len);
        try self.per_iteration_copy(f.init);
        if (f.update) |update| try self.compile_discard(update, depth + 1);
        try self.emit(.r_jump, 0, loop_start, 0);
        if (exit) |e| self.patch_jump_cond(e);
        self.exit_loop(region, continue_target);
        for (label_names) |name| {
            self.patch_labeled_continues(name, labeled_continue_base, continue_target);
        }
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
                try self.compile_stmt(stmt, 0); // declares + stores the binding
                if (decl.value == null) {
                    const t = try self.reserve_reg();
                    try self.emit(.r_undef, t, 0, 0);
                    return t;
                }
                // Re-load the binding the same way compile_stmt stored it;
                // a boxed slot derefs (r_mov would surface the cell).
                const t = try self.reserve_reg();
                if (self.top_level_locals or decl.is_synthetic or self.module_env) {
                    const slot = self.resolve_local(decl.name).?;
                    const boxed = self.module_env and self.local_boxed.items[slot];
                    try self.emit(if (boxed) .r_load_cell else .r_mov, t, slot, 0);
                } else {
                    const c = try self.add_constant(.{ .bytes = decl.name });
                    try self.emit(self.load_global_op(decl.name), t, c, 0);
                }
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

    fn finish(self: *const RegCompiler) Error!bc.Chunk {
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
        // A register chunk leaves the stack `code` empty and carries its program in
        // `reg_code`; local_count records the named-local count (the register VM sizes its
        // window from reg_count and never reads local_count).
        return .{
            .code = &.{},
            .constants = self.constants.items,
            .protos = self.protos.items,
            .local_count = self.local_count(),
            .global_ic = global_ic,
            .prop_ic = self.prop_ic.items, // already unresolved-initialized per site
            .string_ic = string_ic,
            .reg_code = self.code.items,
            .call_sites = self.call_sites.items,
            .call_text = self.call_text.items,
            .reg_count = self.reg_count,
        };
    }
};

// Compile a program into a register chunk (the main chunk + nested protos). durable_names
// and top_level_locals mirror compiler.compile's flags: the function-free scratch path passes
// (false, true) - borrowed names, top-level vars as frame locals; the closure-bearing durable
// path passes (true, false) - owned names, top-level vars as globals. The code/constants/IC
// arrays live in `arena`; property-key atoms are interned engine-durably through
// `atoms`/`persist`.
pub fn compile(
    arena: std.mem.Allocator,
    program: []const ast.Stmt,
    durable_names: bool,
    top_level_locals: bool,
    atoms: *atom.AtomTable,
    persist: std.mem.Allocator,
) Error!bc.Chunk {
    var compiler = RegCompiler{
        .arena = arena,
        .atoms = atoms,
        .persist = persist,
        .durable_names = durable_names,
        .top_level_locals = top_level_locals,
    };
    const stmt_count: u32 = @intCast(program.len);
    const code_cap = @min(stmt_count * 8 + 8, limits.code_len_max);
    const const_cap = @min(stmt_count * 4 + 4, limits.const_pool_max);
    const local_cap = @min(stmt_count + 4, limits.local_slot_max);
    try compiler.code.ensureTotalCapacityPrecise(arena, code_cap);
    try compiler.constants.ensureTotalCapacityPrecise(arena, const_cap);
    try compiler.locals.ensureTotalCapacityPrecise(arena, local_cap);
    // Top-level block let/const are frame locals, so the root needs the
    // same boxing analysis a function body gets (mirrors compiler.zig); the
    // full-tree walk runs only when such a binding exists at all.
    if (try box_pass.has_block_lets(program, 0)) {
        const boxing = try box_pass.analyze_boxed(arena, &.{}, program, null);
        compiler.boxed_names = boxing.boxed;
        compiler.hoist_names = boxing.hoist_shared;
        compiler.forward_names = boxing.forward_shared;
    }
    try compiler.collect_pending_lexicals(program, 0);
    // All but the last statement run for effect; the last leaves its completion value in a
    // register for r_halt (an empty program leaves undefined).
    if (program.len == 0) {
        const t = try compiler.reserve_reg();
        try compiler.emit(.r_undef, t, 0, 0);
        try compiler.emit(.r_halt, 0, t, 0);
    } else {
        // Pre-reserve the top-level frame slots so the temp watermark sits above every one. In
        // script mode this pins top-level vars as frame locals; in a function-bearing run the
        // var/fn reservations self-skip (those are globals) but the prescan still runs so any
        // top-level catch-binding slot is reserved (a catch binding is always a frame local).
        try compiler.prescan_vars(program, 0);
        if (!top_level_locals) try compiler.collect_global_vars(program, 0);
        // Hoist function declarations before the body runs: top-level ones become globals (a
        // function-bearing run keeps top_level_locals false), so a call before the
        // declaration's line resolves (the prologue defines its helpers this way).
        compiler.in_hoist = true;
        try compiler.hoist_fn_decls(program, 0);
        compiler.in_hoist = false;
        for (program[0 .. program.len - 1]) |stmt| try compiler.compile_stmt(stmt, 0);
        const completion = try compiler.emit_completion(program[program.len - 1]);
        try compiler.emit(.r_halt, 0, completion, 0);
    }
    assert(compiler.code.items.len > 0);
    return try compiler.finish();
}

/// The register twin of compiler.zig's compile_module: the shared plan
/// makes both backends' slot numbering identical by construction.
pub fn compile_module(
    arena: std.mem.Allocator,
    stmts: []const ast.Stmt,
    atoms: *atom.AtomTable,
    persist: std.mem.Allocator,
) Error!box_pass.ModuleOut {
    const plan = try box_pass.module_prepass(arena, stmts);
    assert(plan.import_count <= plan.names.len);
    var compiler = RegCompiler{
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

    // Every binding declares and pins before any temp: the declare index
    // is the register the engine seeds.
    for (plan.names, 0..) |name, i| {
        const slot = try compiler.declare_local(name, plan.is_const[i], true);
        const r = try compiler.reserve_reg();
        assert(slot == i);
        assert(r == slot);
        compiler.local_import.items[slot] = i < plan.import_count;
        compiler.local_tdz.items[slot] = plan.is_lexical[i];
    }
    // Catch bindings and destructuring temps still need reserved slots;
    // the plan slots dedup via find_local_any.
    try compiler.prescan_vars(stmts, 0);
    // Boxed non-seeded slots need their cells before any hoisted closure
    // captures them; seeded slots get theirs from the engine.
    var seeded: [limits.local_slot_max]bool = @splat(false);
    for (plan.meta.export_bindings) |b| seeded[b.local_slot] = true;
    var i: u32 = 0;
    while (i < plan.import_count) : (i += 1) seeded[i] = true;
    for (plan.names, 0..) |_, slot| {
        if (compiler.local_boxed.items[slot] and !seeded[slot]) {
            const r: u32 = @intCast(slot);
            try compiler.emit(.r_undef, r, 0, 0);
            try compiler.emit(.r_init_cell, r, r, 0);
        }
    }

    if (stmts.len == 0) {
        const t = try compiler.reserve_reg();
        try compiler.emit(.r_undef, t, 0, 0);
        try compiler.emit(.r_halt, 0, t, 0);
    } else {
        try compiler.hoist_fn_decls(stmts, 0);
        for (stmts[0 .. stmts.len - 1]) |stmt| try compiler.compile_stmt(stmt, 0);
        const completion = try compiler.emit_completion(stmts[stmts.len - 1]);
        try compiler.emit(.r_halt, 0, completion, 0);
    }
    assert(compiler.code.items.len > 0);
    var chunk = try compiler.finish();
    chunk.import_count = plan.import_count;
    return .{ .chunk = chunk, .meta = plan.meta };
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
    const chunk = try compile(a, program, false, true, &atoms, a);
    // x -> reg 0, y -> reg 1; the completion is a temp mov'd from y. reg_count covers them.
    try std.testing.expect(chunk.reg_count >= 2);
    try std.testing.expectEqual(ROp.r_halt, chunk.reg_code[chunk.reg_code.len - 1].op);
    // Every emitted op addresses registers < reg_count (the window invariant). Check dst,
    // a and b: a/b carry registers for the numeric ops; the exceptions are r_const's a (a
    // constant index), r_jump's a (a code target), and the conditional jumps' b (a target).
    for (chunk.reg_code) |inst| {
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

test "compiler_reg: a top-level var as a global emits r_store_global; an arrow makes a proto" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    // top_level_locals = false routes a top-level var declaration to the global path
    // (r_store_global), and an arrow records a proto plus an r_make_closure.
    const tokens = try lexer.tokenize(a, "var f = (x) => x + 1;");
    const program = try parser.parse(a, tokens);
    const chunk = try compile(a, program, true, false, &atoms, a);
    try std.testing.expectEqual(@as(usize, 1), chunk.protos.len);
    try std.testing.expectEqual(@as(u32, 1), chunk.protos[0].param_count);
    var saw_store_global = false;
    var saw_make_closure = false;
    for (chunk.reg_code) |inst| {
        if (inst.op == .r_store_global) saw_store_global = true;
        if (inst.op == .r_make_closure) saw_make_closure = true;
    }
    try std.testing.expect(saw_store_global and saw_make_closure);
}

fn compile_module_for_test(a: std.mem.Allocator, src: []const u8) !box_pass.ModuleOut {
    const lexer = @import("lexer.zig");
    const parser = @import("parser.zig");
    var diag: lexer.Diagnostic = .{};
    const tokens = try lexer.tokenize(a, src);
    const stmts = try parser.parse_module_diag(a, tokens, &diag);
    var atoms: atom.AtomTable = .{}; // arena-backed: freed with the arena
    return compile_module(a, stmts, &atoms, a);
}

fn reg_chunk_loads_global(chunk: *const bc.Chunk, name: []const u8) bool {
    for (chunk.reg_code) |inst| {
        if (inst.op == .r_load_global or inst.op == .r_load_global_or_undef) {
            if (std.mem.eql(u8, chunk.constants[inst.a].bytes, name)) return true;
        }
    }
    for (chunk.protos) |proto| {
        if (reg_chunk_loads_global(&proto.chunk, name)) return true;
    }
    return false;
}

test "compiler_reg module: slot plan matches the stack backend by construction" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const out = try compile_module_for_test(a,
        \\import d, { a as b } from './x'; import * as ns from './y';
        \\export let n = 1; export function f() { return n; } var v = 2;
        \\export { v as w }; export default v + 1;
        \\export { d2 as d3 } from './z';
    );
    try std.testing.expectEqual(@as(u32, 3), out.chunk.import_count);
    try std.testing.expectEqual(@as(usize, 3), out.meta.requests.len);
    try std.testing.expectEqual(@as(usize, 3), out.meta.imports.len);
    try std.testing.expectEqual(@as(usize, 4), out.meta.export_bindings.len);
    try std.testing.expectEqual(@as(usize, 1), out.meta.re_exports.len);
    try std.testing.expectEqual(@as(u32, 1), out.meta.imports[1].local_slot);
    try std.testing.expect(out.chunk.local_count >= out.meta.export_bindings.len);
}

test "compiler_reg module: seeded slots never re-cell; captured locals cell once" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const out = try compile_module_for_test(a,
        \\export function f() { return helper() + n; }
        \\function helper() { return 1; } let n = 3;
    );
    var seeded: [limits.local_slot_max]bool = @splat(false);
    for (out.meta.export_bindings) |bind| seeded[bind.local_slot] = true;
    var init_cells: usize = 0;
    for (out.chunk.reg_code) |inst| {
        if (inst.op == .r_make_cell) return error.TestUnexpectedResult;
        if (inst.op == .r_init_cell) {
            try std.testing.expect(!seeded[inst.dst]);
            init_cells += 1;
        }
    }
    try std.testing.expectEqual(@as(usize, 2), init_cells);
}

test "compiler_reg module: sibling functions resolve as locals" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const out = try compile_module_for_test(a,
        \\export function f() { return helper(); }
        \\function helper() { return 1; }
    );
    try std.testing.expect(!reg_chunk_loads_global(&out.chunk, "helper"));
}

test "compiler_reg module: the loud module errors mirror the stack backend" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const cases = [_]struct { src: []const u8, err: anyerror }{
        .{ .src = "import { a } from 'x'; var a = 1;", .err = error.DuplicateModuleBinding },
        .{ .src = "export { ghost };", .err = error.UnknownExportLocal },
        .{ .src = "import { a } from 'x'; a = 1;", .err = error.AssignToImport },
        .{ .src = "import { a } from 'x'; function g() { a = 1; }", .err = error.AssignToImport },
        .{ .src = "export const c = 1; function g() { c = 2; }", .err = error.AssignToConst },
        .{ .src = "n; export let n = 1;", .err = error.UseBeforeDeclaration },
    };
    for (cases) |case| {
        try std.testing.expectError(case.err, compile_module_for_test(a, case.src));
    }
}

test "compiler_reg module: exporting an import stays an alias binding" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const out = try compile_module_for_test(a, "import { a } from 'x'; export { a as b };");
    try std.testing.expectEqual(@as(u32, 1), out.chunk.import_count);
    const bind = out.meta.export_bindings[0];
    try std.testing.expect(bind.local_slot < out.chunk.import_count);
    for (out.chunk.reg_code) |inst| {
        try std.testing.expect(inst.op != .r_init_cell and inst.op != .r_make_cell);
    }
}
