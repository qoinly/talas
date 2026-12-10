//! Recursive-descent parser. Recursion is depth-capped: every descent checks a
//! counter against parse_depth_max, so hostile nesting is rejected long before
//! the native stack is at risk.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lexer = @import("lexer.zig");
const limits = @import("limits.zig");
const value_mod = @import("value.zig");

const Token = lexer.Token;
const TokenKind = lexer.TokenKind;
const regexp_literal_global = "\x00RegExp";

pub const Error = error{
    UnexpectedToken,
    // The input ended where the grammar expected more (an unclosed bracket, a
    // trailing operator). The REPL reads this as "incomplete, ask for more".
    UnexpectedEof,
    TooManyArgs,
    TooManyElements,
    TooManyProperties,
    TooManyNodes,
    NestingTooDeep,
    DynamicImportUnsupported,
    ImportMetaUnsupported,
    // `arguments` in a class field initializer (outside a nested function): an early error.
    ArgumentsInClassField,
    ExportStarUnsupported,
    Unimplemented,
    ModuleOnlySyntax,
    ModuleSyntaxNested,
    DuplicateExport,
    DuplicateModuleBinding,
    OutOfMemory,
};

const BinInfo = struct { prec: u8, op: ast.Expr.BinaryOp, right_assoc: bool = false };
const ParsedExportName = struct {
    name: ast.Stmt.ExportName,
    local_is_keyword: bool,
};

// Tightest-binding last: `||` < `&&` < `|` < `^` < `&` < equality < relational < shift <
// additive < multiplicative < exponent. `**` is right-associative.
fn binop_info(kind: TokenKind) ?BinInfo {
    return switch (kind) {
        .or_or => .{ .prec = 1, .op = .or_ },
        // `??` shares the `||` band; the spec's no-unparenthesized-mixing rule is
        // enforced structurally in parse_binary (reject_short_circuit_mix).
        .question_question => .{ .prec = 1, .op = .nullish },
        .and_and => .{ .prec = 2, .op = .and_ },
        .pipe => .{ .prec = 3, .op = .bit_or },
        .caret => .{ .prec = 4, .op = .bit_xor },
        .amp => .{ .prec = 5, .op = .bit_and },
        .eq => .{ .prec = 6, .op = .eq },
        .ne => .{ .prec = 6, .op = .ne },
        .strict_eq => .{ .prec = 6, .op = .strict_eq },
        .strict_ne => .{ .prec = 6, .op = .strict_ne },
        .lt => .{ .prec = 7, .op = .lt },
        .gt => .{ .prec = 7, .op = .gt },
        .le => .{ .prec = 7, .op = .le },
        .ge => .{ .prec = 7, .op = .ge },
        // `instanceof` and `in` bind at the relational band: `a + b instanceof C` is
        // `(a + b) instanceof C`, and `x in obj && y` is `(x in obj) && y`.
        .kw_instanceof => .{ .prec = 7, .op = .instanceof },
        .kw_in => .{ .prec = 7, .op = .in_ },
        .lt_lt => .{ .prec = 8, .op = .shl },
        .gt_gt => .{ .prec = 8, .op = .shr },
        .gt_gt_gt => .{ .prec = 8, .op = .ushr },
        .plus => .{ .prec = 9, .op = .add },
        .minus => .{ .prec = 9, .op = .sub },
        .star => .{ .prec = 10, .op = .mul },
        .slash => .{ .prec = 10, .op = .div },
        .percent => .{ .prec = 10, .op = .mod },
        // `**` binds tighter than the multiplicatives and is RIGHT-associative, so
        // `2 ** 3 ** 2` parses as `2 ** (3 ** 2)`.
        .star_star => .{ .prec = 11, .op = .exp, .right_assoc = true },
        else => null,
    };
}

// The short-circuit op a logical-assignment token rides: `x &&= y` is `x && (x = y)`,
// NOT `x = x && y` - the write must not happen when the read already decides.
fn logical_assign_op(kind: TokenKind) ?ast.Expr.BinaryOp {
    return switch (kind) {
        .and_and_eq => .and_,
        .or_or_eq => .or_,
        .question_question_eq => .nullish,
        else => null,
    };
}

// The binary op a compound-assignment token applies: `x += y` is `x = x + y`.
fn compound_op(kind: TokenKind) ?ast.Expr.BinaryOp {
    return switch (kind) {
        .plus_eq => .add,
        .minus_eq => .sub,
        .star_star_eq => .exp,
        .star_eq => .mul,
        .slash_eq => .div,
        .percent_eq => .mod,
        .pipe_eq => .bit_or,
        .caret_eq => .bit_xor,
        .amp_eq => .bit_and,
        .lt_lt_eq => .shl,
        .gt_gt_eq => .shr,
        .gt_gt_gt_eq => .ushr,
        else => null,
    };
}

const Parser = struct {
    tokens: []const Token,
    pos: u32 = 0,
    node_count: u32 = 0,
    block_depth: u32 = 0,
    arena: std.mem.Allocator,
    // Set when any function (arrow / generator / async) is parsed; the engine reads
    // it (via the Diagnostic) to choose the durable-Program vs fast-scratch path.
    has_functions: bool = false,
    // Source offset of the offending token, set where the parser has already
    // advanced past it (parse_primary); other sites leave the cursor on the bad
    // token, so parse_diag falls back to peek() when this is null.
    err_pos: ?u32 = null,
    // Monotone counter minting unique SYNTHETIC binding names for destructuring desugaring
    // (a source temp, a nested sub-source, an object-rest scratch). Each name leads with a
    // space, which no lexer identifier can, so it never collides with a user binding.
    synth_count: u32 = 0,
    // Each class expression outside the three places that bind it directly (an expression
    // statement, `x = class {}`, a declaration's initializer) is lowered to an arrow IIFE that
    // builds the class and returns it; this maps that IIFE back to the class, so those places
    // still expand it in place and a naming context can name its constructor.
    class_iifes: std.AutoHashMapUnmanaged(*const ast.Expr, ClassIife) = .{},
    // Private-name mangling: each class OCCURRENCE gets a serial at parse time;
    // private_serial is the enclosing class body's serial (0 = outside any).
    class_count: u32 = 0,
    private_serial: u32 = 0,
    // Class field initializers being parsed, not counting those a nested function or method
    // hides: while non-zero, the identifier `arguments` is an early error.
    field_init_depth: u32 = 0,
    // Inside a class field initializer and no async body within it: `await` is a SyntaxError
    // there however async the code around the class is (an initializer is never async).
    await_banned: bool = false,
    // Set while a generator's parameter list parses: `yield` there is a SyntaxError
    // (`function* g(a = yield) {}`). Each function form clears it for its own body.
    yield_banned: bool = false,
    // Where `super` may appear: super.x / super[x] in a method (class or object literal, its
    // getters, setters and constructor) or a class field initializer; super() only in a derived
    // class's constructor. A function resets both; an arrow keeps its maker's.
    super_prop_ok: bool = false,
    super_call_ok: bool = false,
    // The class body being parsed: whether it extends something, and whether the member being
    // parsed is static (its constructor test needs both).
    class_derived: bool = false,
    member_static: bool = false,
    // Every yield / yield* / await node built so far: a statement whose parse leaves it
    // unchanged suspends nowhere (a nested function's counts too, which only errs safe).
    suspend_count: u32 = 0,
    // Parse goal: module declarations are legal only in parse_module_diag.
    goal: enum { script, module } = .script,
    // The `||`/`&&`/`??` nodes that were explicitly parenthesized. The spec forbids
    // mixing `??` with `||`/`&&` UNLESS the crossing operand is a parenthesized
    // group; parse_binary consults this list before rejecting a mix.
    paren_logicals: std.ArrayList(*ast.Expr) = .empty,
    // Parenthesized object/array literals: `({}) = 1` assigns to no pattern (a SyntaxError).
    paren_literals: std.ArrayList(*ast.Expr) = .empty,
    // The `length` of the parameter list parse_params last finished (see Func.length): read it
    // right after the call, before a nested function's list replaces it.
    params_length: ?u32 = null,
    // Whether that list ended in a rest parameter (a name or a pattern).
    params_rest: bool = false,
    // For each parameter of that list, the prologue statement its initialization starts at.
    params_start: []const u32 = &.{},
    // Parenthesized assignments (`(a = 1)`): no destructuring element with a default
    // (`[(a = 1)] = []` is a SyntaxError; `[a = 1] = []` is not).
    paren_assigns: std.ArrayList(*const ast.Expr) = .empty,

    fn peek(self: *const Parser) Token {
        assert(self.pos < self.tokens.len);
        return self.tokens[self.pos];
    }

    fn advance(self: *Parser) Token {
        assert(self.pos < self.tokens.len);
        const token = self.tokens[self.pos];
        if (self.pos + 1 < self.tokens.len) self.pos += 1;
        return token;
    }

    fn expect(self: *Parser, kind: TokenKind) Error!Token {
        if (self.peek().kind != kind) {
            return if (self.peek().kind == .eof) error.UnexpectedEof else error.UnexpectedToken;
        }
        return self.advance();
    }

    // A property name after `.`: an identifier or any reserved word (JS allows reserved words
    // as member names, so `Symbol.for` / `o.default` parse). Returns the name text.
    fn expect_member_name(self: *Parser) Error![]const u8 {
        const tok = self.peek();
        if (tok.kind != .ident and !lexer.is_keyword(tok.kind)) {
            return if (tok.kind == .eof) error.UnexpectedEof else error.UnexpectedToken;
        }
        return self.advance().text;
    }

    // `from` and `as` are contextual identifiers in module syntax.
    fn expect_contextual(self: *Parser, text: []const u8) Error!void {
        assert(text.len >= 2);
        assert(self.pos < self.tokens.len);
        const tok = self.peek();
        if (tok.kind == .eof) return error.UnexpectedEof;
        if (tok.kind != .ident or !std.mem.eql(u8, tok.text, text)) {
            return error.UnexpectedToken;
        }
        _ = self.advance();
    }

    // A ModuleExportName: reserved words can name imported/exported bindings from a module.
    fn expect_module_export_name(self: *Parser) Error!Token {
        assert(self.pos < self.tokens.len);
        const tok = self.peek();
        if (tok.kind != .ident and !lexer.is_keyword(tok.kind)) {
            return if (tok.kind == .eof) error.UnexpectedEof else error.UnexpectedToken;
        }
        assert(tok.text.len > 0);
        return self.advance();
    }

    fn new_expr(self: *Parser, e: ast.Expr) Error!*ast.Expr {
        if (self.node_count >= limits.ast_node_max) return error.TooManyNodes;
        self.node_count += 1;
        assert(self.node_count <= limits.ast_node_max);
        const node = try self.arena.create(ast.Expr);
        node.* = e;
        switch (e) {
            .yield_, .yield_star, .await_ => self.suspend_count += 1,
            else => {},
        }
        return node;
    }

    fn parse_stmt(self: *Parser) Error!ast.Stmt {
        if (self.block_depth >= limits.parse_depth_max) return error.NestingTooDeep;
        self.block_depth += 1;
        defer self.block_depth -= 1;
        // A statement-leading NAMED `function`/`function*`/`async function` is a hoisted
        // declaration; an anonymous one falls through as an expression statement.
        if (self.function_decl_ahead()) {
            return self.parse_fn_decl(self.peek().kind == .kw_async);
        }
        switch (self.peek().kind) {
            .kw_var, .kw_let, .kw_const => return self.parse_var_decl(),
            .kw_return => return self.parse_return(),
            .kw_while => return self.parse_while(),
            .kw_do => return self.parse_do_while(),
            .kw_for => return self.parse_for(),
            .kw_if => return self.parse_if(),
            .kw_throw => return self.parse_throw(),
            .kw_try => return self.parse_try(),
            .kw_switch => return self.parse_switch(),
            .kw_break => return self.parse_break(),
            .kw_continue => return self.parse_continue(),
            .kw_class => return self.parse_class_decl(),
            .kw_import => return self.parse_import_stmt(),
            .kw_export => return self.parse_export_stmt(),
            .lbrace => return self.parse_block(),
            .semicolon => {
                _ = self.advance();
                return .{ .block = .{ .stmts = &.{}, .scoped = false } };
            },
            else => {
                if (self.peek().kind == .ident and self.peek_at_kind(1) == .colon) {
                    return self.parse_label();
                }
                // An expression statement admits the comma operator: `a, b;` evaluates both
                // and yields b.
                const expr = try self.parse_sequence(0);
                _ = self.eat_semicolon();
                // A statement-position destructuring assignment (`[a, b] = rhs`) lowers to a
                // block here, where a synthetic source temp can be declared.
                if (expr.* == .destructure_assign) {
                    return self.expand_destructure_assign(expr.destructure_assign);
                }
                // A statement-position `yield* e` (bare, or as an assignment's
                // value) lowers to a plain-yield loop here.
                if (expr.* == .yield_star) {
                    return self.expand_yield_star(expr.yield_star, .discard);
                }
                if (expr.* == .assign and expr.assign.value.* == .yield_star) {
                    return self.expand_yield_star(
                        expr.assign.value.yield_star,
                        .{ .assign = expr.assign.name },
                    );
                }
                if (self.class_of(expr)) |cls| {
                    return self.expand_class(cls, .discard);
                }
                if (expr.* == .assign) if (self.class_of(expr.assign.value)) |cls| {
                    if (!class_binds_late(cls)) return self.expand_class(cls, .{ .assign = expr.assign.name });
                    self.name_anonymous(expr.assign.value, expr.assign.name);
                };
                return .{ .expr = expr };
            },
        }
    }

    fn parse_label(self: *Parser) Error!ast.Stmt {
        const name = self.advance().text;
        _ = try self.expect(.colon);
        // The peek must run BEFORE the body parses: for-of/for-in desugar to a
        // block, so only the source token names the loop.
        const peek_loop = switch (self.peek().kind) {
            .kw_while, .kw_do, .kw_for => true,
            else => false,
        };
        const body = try self.parse_stmt_ptr();
        // Spec: a lexical declaration cannot be labeled (`L: let x` is a
        // SyntaxError); rejecting it here also keeps the block prescan's
        // direct-declaration scan complete. The multi-declarator form lowers
        // to a transparent block, so look through one wrapper level.
        if (stmt_is_lexical_decl(body.*)) return error.UnexpectedToken;
        // A label CHAIN names one loop: `a: b: while` continues to either
        // name, so loop-ness inherits through an inner label.
        const is_loop = peek_loop or switch (body.*) {
            .label => |l| l.is_loop,
            else => false,
        };
        return .{ .label = .{
            .name = name,
            .body = body,
            .is_loop = is_loop,
        } };
    }

    fn stmt_is_lexical_decl(stmt: ast.Stmt) bool {
        switch (stmt) {
            .var_decl => |d| return !d.is_var and !d.is_synthetic,
            .block => |b| {
                if (b.scoped) return false;
                for (b.stmts) |s| switch (s) {
                    .var_decl => |d| if (!d.is_var and !d.is_synthetic) return true,
                    else => {},
                };
                return false;
            },
            else => return false,
        }
    }

    fn parse_stmt_ptr(self: *Parser) Error!*ast.Stmt {
        const node = try self.arena.create(ast.Stmt);
        node.* = try self.parse_stmt();
        return node;
    }

    fn parse_var_decl(self: *Parser) Error!ast.Stmt {
        const kind = self.advance().kind;
        const stmt = try self.parse_binding_list(kind == .kw_const, kind == .kw_var);
        _ = self.eat_semicolon();
        return stmt;
    }

    fn parse_import_stmt(self: *Parser) Error!ast.Stmt {
        assert(self.peek().kind == .kw_import);
        assert(self.block_depth > 0);
        if (self.peek_at_kind(1) == .lparen) return error.DynamicImportUnsupported;
        if (self.peek_at_kind(1) == .dot) {
            _ = self.advance();
            _ = self.advance();
            const name = try self.expect(.ident);
            if (!std.mem.eql(u8, name.text, "meta")) return error.UnexpectedToken;
            return error.ImportMetaUnsupported;
        }
        if (self.goal == .script) return error.ModuleOnlySyntax;
        if (self.block_depth != 1) return error.ModuleSyntaxNested;
        _ = self.advance();
        const decl = try self.parse_import_decl_tail();
        return .{ .import_decl = decl };
    }

    fn parse_import_decl_tail(self: *Parser) Error!*const ast.Stmt.ImportDecl {
        assert(self.goal == .module);
        assert(self.block_depth == 1);
        var decl = ast.Stmt.ImportDecl{};
        switch (self.peek().kind) {
            .string => {
                decl.specifier = self.advance().text;
                _ = self.eat_semicolon();
                return self.finish_import_decl(decl);
            },
            .ident => {
                decl.default_name = self.advance().text;
                if (self.peek().kind == .comma) {
                    _ = self.advance();
                    try self.parse_import_tail_after_comma(&decl);
                } else {
                    try self.expect_contextual("from");
                    decl.specifier = (try self.expect(.string)).text;
                }
            },
            .star => {
                try self.parse_import_namespace(&decl);
                try self.expect_contextual("from");
                decl.specifier = (try self.expect(.string)).text;
            },
            .lbrace => {
                decl.named = try self.parse_import_named_list();
                try self.expect_contextual("from");
                decl.specifier = (try self.expect(.string)).text;
            },
            .eof => return error.UnexpectedEof,
            else => return error.UnexpectedToken,
        }
        _ = self.eat_semicolon();
        try self.check_import_duplicate_locals(decl);
        return self.finish_import_decl(decl);
    }

    fn parse_import_tail_after_comma(self: *Parser, decl: *ast.Stmt.ImportDecl) Error!void {
        assert(decl.default_name != null);
        assert(decl.specifier.len == 0);
        switch (self.peek().kind) {
            .star => try self.parse_import_namespace(decl),
            .lbrace => decl.named = try self.parse_import_named_list(),
            .eof => return error.UnexpectedEof,
            else => return error.UnexpectedToken,
        }
        try self.expect_contextual("from");
        decl.specifier = (try self.expect(.string)).text;
    }

    fn parse_import_namespace(self: *Parser, decl: *ast.Stmt.ImportDecl) Error!void {
        assert(decl.namespace_name == null);
        _ = try self.expect(.star);
        try self.expect_contextual("as");
        decl.namespace_name = (try self.expect(.ident)).text;
        assert(decl.namespace_name.?.len > 0);
    }

    fn parse_import_named_list(self: *Parser) Error![]const ast.Stmt.ImportName {
        _ = try self.expect(.lbrace);
        assert(self.pos > 0);
        assert(self.tokens[self.pos - 1].kind == .lbrace);
        var names: std.ArrayList(ast.Stmt.ImportName) = .empty;
        while (self.peek().kind != .rbrace) {
            if (self.peek().kind == .string) return error.Unimplemented;
            const export_tok = try self.expect_module_export_name();
            var local_name = export_tok.text;
            if (self.peek().kind == .ident and std.mem.eql(u8, self.peek().text, "as")) {
                _ = self.advance();
                local_name = (try self.expect(.ident)).text;
            } else if (lexer.is_keyword(export_tok.kind)) {
                return error.UnexpectedToken;
            }
            try names.append(self.arena, .{
                .export_name = export_tok.text,
                .local_name = local_name,
            });
            if (self.peek().kind != .comma) break;
            _ = self.advance();
            if (self.peek().kind == .rbrace) break;
        }
        _ = try self.expect(.rbrace);
        assert(names.items.len <= limits.ast_node_max);
        return names.items;
    }

    fn check_import_duplicate_locals(self: *Parser, decl: ast.Stmt.ImportDecl) Error!void {
        assert(self.pos < self.tokens.len);
        assert(decl.named.len <= limits.ast_node_max);
        if (decl.default_name) |d| {
            if (decl.namespace_name) |n| if (std.mem.eql(u8, d, n))
                return error.DuplicateModuleBinding;
            for (decl.named) |name| if (std.mem.eql(u8, d, name.local_name))
                return error.DuplicateModuleBinding;
        }
        if (decl.namespace_name) |n| {
            for (decl.named) |name| if (std.mem.eql(u8, n, name.local_name))
                return error.DuplicateModuleBinding;
        }
        for (decl.named, 0..) |a, i| {
            for (decl.named[i + 1 ..]) |b| {
                if (std.mem.eql(u8, a.local_name, b.local_name))
                    return error.DuplicateModuleBinding;
            }
        }
    }

    fn finish_import_decl(
        self: *Parser,
        decl: ast.Stmt.ImportDecl,
    ) Error!*const ast.Stmt.ImportDecl {
        assert(self.pos < self.tokens.len);
        assert(decl.named.len <= limits.ast_node_max);
        const node = try self.arena.create(ast.Stmt.ImportDecl);
        node.* = decl;
        return node;
    }

    fn parse_export_stmt(self: *Parser) Error!ast.Stmt {
        assert(self.peek().kind == .kw_export);
        assert(self.block_depth > 0);
        if (self.goal == .script) return error.ModuleOnlySyntax;
        if (self.block_depth != 1) return error.ModuleSyntaxNested;
        if (self.peek_at_kind(1) == .star) return error.ExportStarUnsupported;
        _ = self.advance();
        const decl = switch (self.peek().kind) {
            .kw_var, .kw_let, .kw_const => try self.finish_export_decl(.{
                .decl = try self.stmt_ptr(try self.parse_var_decl()),
            }),
            .kw_async, .kw_function => if (self.function_decl_ahead())
                try self.finish_export_decl(.{
                    .decl = try self.stmt_ptr(
                        try self.parse_fn_decl(self.peek().kind == .kw_async),
                    ),
                })
            else
                return error.UnexpectedToken,
            .kw_class => try self.finish_export_decl(.{
                .decl = try self.stmt_ptr(try self.parse_class_decl()),
            }),
            .kw_default => try self.parse_export_default(),
            .lbrace => try self.parse_export_braces(),
            .eof => return error.UnexpectedEof,
            else => return error.UnexpectedToken,
        };
        return .{ .export_decl = decl };
    }

    fn parse_export_default(self: *Parser) Error!*const ast.Stmt.ExportDecl {
        assert(self.peek().kind == .kw_default);
        assert(self.goal == .module);
        _ = self.advance();
        if (self.function_decl_ahead()) {
            return self.finish_export_decl(.{
                .default_decl = try self.stmt_ptr(
                    try self.parse_fn_decl(self.peek().kind == .kw_async),
                ),
            });
        }
        if (self.peek().kind == .kw_class and self.peek_at_kind(1) == .ident) {
            return self.finish_export_decl(.{
                .default_decl = try self.stmt_ptr(try self.parse_class_decl()),
            });
        }
        const expr = try self.parse_assign(0);
        if (self.peek().kind == .comma) return error.UnexpectedToken;
        _ = self.eat_semicolon();
        self.name_anonymous(expr, "default"); // `export default class {}` is named "default"
        return self.finish_export_decl(.{ .default_expr = expr });
    }

    fn parse_export_braces(self: *Parser) Error!*const ast.Stmt.ExportDecl {
        assert(self.peek().kind == .lbrace);
        assert(self.goal == .module);
        const parsed = try self.parse_export_name_list();
        const has_from = self.peek().kind == .ident and std.mem.eql(u8, self.peek().text, "from");
        if (has_from) {
            try self.expect_contextual("from");
            const specifier = (try self.expect(.string)).text;
            _ = self.eat_semicolon();
            const names = try self.copy_export_names(parsed);
            return self.finish_export_decl(.{ .named_from = .{
                .names = names,
                .specifier = specifier,
            } });
        }
        for (parsed) |item| if (item.local_is_keyword) return error.UnexpectedToken;
        _ = self.eat_semicolon();
        const names = try self.copy_export_names(parsed);
        return self.finish_export_decl(.{ .named = names });
    }

    fn parse_export_name_list(self: *Parser) Error![]const ParsedExportName {
        _ = try self.expect(.lbrace);
        assert(self.pos > 0);
        assert(self.tokens[self.pos - 1].kind == .lbrace);
        var names: std.ArrayList(ParsedExportName) = .empty;
        while (self.peek().kind != .rbrace) {
            if (self.peek().kind == .string) return error.Unimplemented;
            const source = try self.expect_module_export_name();
            var export_name = source.text;
            if (self.peek().kind == .ident and std.mem.eql(u8, self.peek().text, "as")) {
                _ = self.advance();
                if (self.peek().kind == .string) return error.Unimplemented;
                export_name = (try self.expect_module_export_name()).text;
            }
            try names.append(self.arena, .{
                .name = .{ .local_name = source.text, .export_name = export_name },
                .local_is_keyword = lexer.is_keyword(source.kind),
            });
            if (self.peek().kind != .comma) break;
            _ = self.advance();
            if (self.peek().kind == .rbrace) break;
        }
        _ = try self.expect(.rbrace);
        try self.check_duplicate_exports(names.items);
        assert(names.items.len <= limits.ast_node_max);
        return names.items;
    }

    fn check_duplicate_exports(
        self: *Parser,
        names: []const ParsedExportName,
    ) Error!void {
        assert(self.pos < self.tokens.len);
        assert(names.len <= limits.ast_node_max);
        for (names, 0..) |a, i| {
            for (names[i + 1 ..]) |b| {
                if (std.mem.eql(u8, a.name.export_name, b.name.export_name))
                    return error.DuplicateExport;
            }
        }
    }

    fn copy_export_names(
        self: *Parser,
        parsed: []const ParsedExportName,
    ) Error![]const ast.Stmt.ExportName {
        assert(self.pos < self.tokens.len);
        assert(parsed.len <= limits.ast_node_max);
        var names: std.ArrayList(ast.Stmt.ExportName) = .empty;
        try names.ensureTotalCapacityPrecise(self.arena, parsed.len);
        for (parsed) |item| names.appendAssumeCapacity(item.name);
        return names.items;
    }

    fn stmt_ptr(self: *Parser, stmt: ast.Stmt) Error!*ast.Stmt {
        assert(self.pos < self.tokens.len);
        assert(switch (stmt) {
            .import_decl, .export_decl => false,
            else => true,
        });
        const node = try self.arena.create(ast.Stmt);
        node.* = stmt;
        return node;
    }

    fn finish_export_decl(
        self: *Parser,
        decl: ast.Stmt.ExportDecl,
    ) Error!*const ast.Stmt.ExportDecl {
        assert(self.pos < self.tokens.len);
        assert(switch (decl) {
            .named => |names| names.len <= limits.ast_node_max,
            .named_from => |nf| nf.names.len <= limits.ast_node_max,
            else => true,
        });
        const node = try self.arena.create(ast.Stmt.ExportDecl);
        node.* = decl;
        return node;
    }

    fn parse_binding_list(self: *Parser, is_const: bool, is_var: bool) Error!ast.Stmt {
        const first = try self.parse_one_binding(is_const, is_var);
        // A single binding (the common case) returns a plain var_decl. A comma list
        // (`var a, b = 1`) collects into a block of var_decls: the subset has no block scoping
        // and `var` hoists to function scope, so a wrapping block is observationally identical.
        if (self.peek().kind != .comma) return first;
        var decls: std.ArrayList(ast.Stmt) = .empty;
        try decls.append(self.arena, first);
        while (self.peek().kind == .comma) {
            _ = self.advance();
            try decls.append(self.arena, try self.parse_one_binding(is_const, is_var));
        }
        return .{ .block = .{ .stmts = decls.items, .scoped = false } };
    }

    // One binding of a var/let/const declaration. A plain `name [= init]` is a var_decl (the
    // initializer stops at a comma, so a comma list re-enters this per binding). A `[..]` / `{..}`
    // pattern binding is a destructuring declaration, lowered to a block of plain decls.
    fn parse_one_binding(self: *Parser, is_const: bool, is_var: bool) Error!ast.Stmt {
        if (self.peek().kind == .lbracket or self.peek().kind == .lbrace) {
            return self.parse_destructure_binding(is_const, is_var);
        }
        const name = (try self.expect(.ident)).text;
        var value: ?*ast.Expr = null;
        if (self.peek().kind == .assign) {
            _ = self.advance();
            value = try self.parse_expr(0);
        }
        if (value) |v| if (v.* == .yield_star) {
            return self.expand_yield_star(v.yield_star, .{ .declare = .{
                .name = name,
                .kind = .{ .is_const = is_const, .is_var = is_var },
            } });
        };
        if (value) |v| if (self.class_of(v)) |cls| {
            if (!class_binds_late(cls)) return self.expand_class(cls, .{ .declare = .{
                .name = name,
                .kind = .{ .is_const = is_const, .is_var = is_var },
            } });
            self.name_anonymous(v, name);
        };
        return .{ .var_decl = .{
            .name = name,
            .value = value,
            .is_const = is_const,
            .is_var = is_var,
        } };
    }

    // A `var/let/const PATTERN = init` destructuring declaration: evaluate `init` ONCE into a
    // synthetic source temp, then lower the pattern against it into a block of plain var decls
    // (indexed get for arrays, property get for objects), ternary defaults, and the rest
    // primitives. An initializer is required (a bare `var [a]` has nothing to destructure).
    fn parse_destructure_binding(self: *Parser, is_const: bool, is_var: bool) Error!ast.Stmt {
        const pattern = try self.parse_pattern(0);
        _ = try self.expect(.assign);
        const value = try self.parse_expr(0);
        var out: std.ArrayList(ast.Stmt) = .empty;
        const src = try self.synth_name();
        const src_ref = try self.mk_ident(src);
        try out.append(self.arena, .{ .var_decl = .{
            .name = src,
            .value = value,
            .is_var = false,
            .is_synthetic = true,
        } });
        try self.desugar_pattern(&out, .{ .declare = .{
            .is_const = is_const,
            .is_var = is_var,
        } }, pattern, src_ref, 0);
        return .{ .block = .{ .stmts = out.items, .scoped = false } };
    }

    // The destructuring lowering target: DECLARE each leaf as a fresh binding (carrying the
    // declaration keyword metadata), or ASSIGN it to an existing binding / member.
    const DeclKind = struct { is_const: bool, is_var: bool };
    const BindKind = union(enum) { declare: DeclKind, assign };

    // Parse a pattern - `[..]` (array) or `{..}` (object) - consuming the opening bracket.
    fn parse_pattern(self: *Parser, depth: u32) Error!*const ast.Pattern {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        const node = try self.arena.create(ast.Pattern);
        switch (self.advance().kind) {
            .lbracket => node.* = .{ .array = try self.parse_array_pattern(depth) },
            .lbrace => node.* = .{ .object = try self.parse_object_pattern(depth) },
            else => return error.UnexpectedToken,
        }
        return node;
    }

    // The elements of an array pattern, after `[`. Holes (`[, a]`) append an empty element;
    // a `...rest` is last; each element may carry a default.
    fn parse_array_pattern(self: *Parser, depth: u32) Error![]const ast.Pattern.ArrayElem {
        var elems: std.ArrayList(ast.Pattern.ArrayElem) = .empty;
        while (self.peek().kind != .rbracket) {
            if (elems.items.len >= limits.array_literal_max) return error.TooManyElements;
            if (self.peek().kind == .comma) { // an elision (a hole)
                try elems.append(self.arena, .{});
                _ = self.advance();
                continue;
            }
            if (self.peek().kind == .dotdotdot) {
                _ = self.advance();
                const t = try self.parse_pattern_target(depth);
                try elems.append(self.arena, .{ .target = t, .is_rest = true });
                break; // a rest element is the last element
            }
            const t = try self.parse_pattern_target(depth);
            var def: ?*ast.Expr = null;
            if (self.peek().kind == .assign) {
                _ = self.advance();
                def = try self.parse_expr(depth + 1);
            }
            try elems.append(self.arena, .{ .target = t, .default = def });
            if (self.peek().kind == .comma) _ = self.advance() else break;
        }
        _ = try self.expect(.rbracket);
        return elems.items;
    }

    // The properties of an object pattern, after `{`. Each is shorthand `{x}`, renamed
    // `{x: y}`, or nested `{a: [b]}`, with an optional default; a `...rest` is last.
    fn parse_object_pattern(self: *Parser, depth: u32) Error!ast.Pattern.ObjectPattern {
        var props: std.ArrayList(ast.Pattern.ObjectProp) = .empty;
        var rest: ?ast.Pattern.Target = null;
        while (self.peek().kind != .rbrace) {
            if (props.items.len >= limits.property_count_max) return error.TooManyProperties;
            if (self.peek().kind == .dotdotdot) {
                _ = self.advance();
                rest = try self.parse_pattern_target(depth);
                break; // a rest element is the last element
            }
            const key_tok = self.advance();
            if (key_tok.kind != .ident and key_tok.kind != .string and key_tok.kind != .number) {
                self.err_pos = key_tok.pos;
                return error.UnexpectedToken;
            }
            const key = try self.literal_key_name(key_tok);
            var target: ast.Pattern.Target = undefined;
            if (self.peek().kind == .colon) {
                _ = self.advance();
                target = try self.parse_pattern_target(depth);
            } else {
                // Shorthand `{x}`: the key IS the binding identifier (a string key needs a `:`).
                if (key_tok.kind != .ident) {
                    self.err_pos = key_tok.pos;
                    return error.UnexpectedToken;
                }
                target = .{ .ident = key_tok.text };
            }
            var def: ?*ast.Expr = null;
            if (self.peek().kind == .assign) {
                _ = self.advance();
                def = try self.parse_expr(depth + 1);
            }
            try props.append(self.arena, .{
                .key = key,
                .target = target,
                .default = def,
            });
            if (self.peek().kind == .comma) _ = self.advance() else break;
        }
        _ = try self.expect(.rbrace);
        return .{ .props = props.items, .rest = rest };
    }

    // A pattern leaf in a DECLARATION / parameter context: an identifier binding or a nested
    // pattern (a member target appears only in assignment patterns, built by expr_to_target).
    fn parse_pattern_target(self: *Parser, depth: u32) Error!ast.Pattern.Target {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (self.peek().kind) {
            .lbracket, .lbrace => return .{ .nested = try self.parse_pattern(depth + 1) },
            .ident => return .{ .ident = self.advance().text },
            else => {
                self.err_pos = self.peek().pos;
                return if (self.peek().kind == .eof) error.UnexpectedEof else error.UnexpectedToken;
            },
        }
    }

    // Lower `pattern` against the already-evaluated `source` expression into `out`. Array
    // elements read source[i] (indexed get); object props read source.key (property get); a
    // default wraps the read in `read === undefined ? default : read`; a rest builds a fresh
    // array (slice) or object (clone-then-delete-bound-keys). Nested targets recurse against a
    // fresh sub-source temp. Bounded by the parser depth cap.
    fn desugar_pattern(
        self: *Parser,
        out: *std.ArrayList(ast.Stmt),
        kind: BindKind,
        pattern: *const ast.Pattern,
        source: *ast.Expr,
        depth: u32,
    ) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (pattern.*) {
            .array => |elems| {
                // Open the source once (GetIterator for a non-indexed source, per
                // spec even when the pattern is empty), then read lazily: element
                // reads step the iterator in index order, so a generator source
                // is consumed exactly as far as the pattern reaches.
                const mat = try self.synth_name();
                try out.append(self.arena, .{
                    .var_decl = .{
                        .name = mat,
                        .value = try self.mk_dstr_open(source),
                        .is_var = false,
                        .is_synthetic = true,
                    },
                });
                for (elems, 0..) |elem, i| {
                    if (elem.target == null and !elem.is_rest) continue; // a hole reads nothing
                    const idx: u32 = @intCast(i);
                    const mat_ref = try self.mk_ident(mat);
                    if (elem.is_rest) {
                        const rest_expr = try self.mk_dstr_rest(mat_ref, idx);
                        try self.desugar_bind(out, kind, elem.target.?, rest_expr, depth);
                    } else {
                        var v = try self.mk_dstr_elem(mat_ref, idx);
                        if (elem.default) |d| {
                            if (elem.target.? == .ident) self.name_anonymous(d, elem.target.?.ident);
                            v = try self.mk_default(v, d);
                        }
                        try self.desugar_bind(out, kind, elem.target.?, v, depth);
                    }
                }
            },
            .object => |op| {
                for (op.props) |prop| {
                    // A canonical index key reads through the INDEX path so an
                    // array or string source yields its ELEMENT ({0: a} =
                    // ["x"]); a named read misses indexed storage.
                    var v = if (all_digit_index(prop.key)) |idx|
                        try self.mk_index(source, idx)
                    else
                        try self.mk_member(source, prop.key);
                    if (prop.default) |d| {
                        if (prop.target == .ident) self.name_anonymous(d, prop.target.ident);
                        v = try self.mk_default(v, d);
                    }
                    try self.desugar_bind(out, kind, prop.target, v, depth);
                }
                if (op.rest) |rest_target| {
                    // Clone source's own enumerable props into a scratch binding, delete every
                    // already-bound key, then bind the remaining-props object to the rest target.
                    const scratch = try self.synth_name();
                    const clone = try self.mk_obj_rest(source);
                    try out.append(self.arena, .{
                        .var_decl = .{
                            .name = scratch,
                            .value = clone,
                            .is_var = false,
                            .is_synthetic = true,
                        },
                    });
                    for (op.props) |prop| {
                        const del = try self.mk_delete_member(try self.mk_ident(scratch), prop.key);
                        try out.append(self.arena, .{ .expr = del });
                    }
                    const scratch_ref = try self.mk_ident(scratch);
                    try self.desugar_bind(out, kind, rest_target, scratch_ref, depth);
                }
            },
        }
    }

    // Bind one already-built value expression to a pattern leaf: declare a fresh binding,
    // assign to an existing one, set a member, or recurse into a nested pattern through a temp.
    fn desugar_bind(
        self: *Parser,
        out: *std.ArrayList(ast.Stmt),
        kind: BindKind,
        target: ast.Pattern.Target,
        value: *ast.Expr,
        depth: u32,
    ) Error!void {
        switch (target) {
            .ident => |name| switch (kind) {
                .declare => |decl| try out.append(self.arena, .{
                    .var_decl = .{
                        .name = name,
                        .value = value,
                        .is_const = decl.is_const,
                        .is_var = decl.is_var,
                    },
                }),
                .assign => try out.append(self.arena, .{ .expr = try self.mk_assign(name, value) }),
            },
            .member => |m| switch (kind) {
                .declare => return error.UnexpectedToken, // cannot DECLARE into a member target
                .assign => try out.append(self.arena, .{
                    .expr = try self.mk_set_prop(m.object, m.name, value),
                }),
            },
            .index => |ix| switch (kind) {
                .declare => return error.UnexpectedToken,
                .assign => {
                    const lhs = try self.new_expr(.{ .index = ix });
                    try out.append(self.arena, .{ .expr = try self.mk_store(lhs, value) });
                },
            },
            .private_member => |m| switch (kind) {
                .declare => return error.UnexpectedToken,
                .assign => {
                    const lhs = try self.new_expr(.{ .private_member = m });
                    try out.append(self.arena, .{ .expr = try self.mk_store(lhs, value) });
                },
            },
            .nested => |sub| {
                // Materialize the extracted sub-source into a fresh temp, then recurse.
                const t = try self.synth_name();
                try out.append(self.arena, .{ .var_decl = .{
                    .name = t,
                    .value = value,
                    .is_var = false,
                    .is_synthetic = true,
                } });
                try self.desugar_pattern(out, kind, sub, try self.mk_ident(t), depth + 1);
            },
        }
    }

    // Reinterpret an already-parsed array/object EXPRESSION as an assignment pattern (the
    // destructuring-assignment LHS). Object shorthand `{x}` and array/object rest are not
    // expressible as a literal, so they are not reachable here.
    fn expr_to_pattern(self: *Parser, e: *const ast.Expr, depth: u32) Error!*const ast.Pattern {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        const node = try self.arena.create(ast.Pattern);
        switch (e.*) {
            .array => |elems| {
                var out: std.ArrayList(ast.Pattern.ArrayElem) = .empty;
                for (elems) |el| {
                    switch (el.*) {
                        .assign => |a| try out.append(self.arena, .{
                            .target = .{ .ident = try self.default_target(el, a) },
                            .default = a.value,
                        }),
                        .spread => |inner| try out.append(self.arena, .{
                            .target = try self.expr_to_target(inner, depth),
                            .is_rest = true,
                        }),
                        else => try out.append(self.arena, .{
                            .target = try self.expr_to_target(el, depth),
                        }),
                    }
                }
                node.* = .{ .array = out.items };
            },
            .object => |props| {
                var out: std.ArrayList(ast.Pattern.ObjectProp) = .empty;
                for (props) |p| {
                    switch (p.value.*) {
                        .assign => |a| try out.append(self.arena, .{
                            .key = p.key,
                            .target = .{ .ident = try self.default_target(p.value, a) },
                            .default = a.value,
                        }),
                        else => try out.append(self.arena, .{
                            .key = p.key,
                            .target = try self.expr_to_target(p.value, depth),
                        }),
                    }
                }
                node.* = .{ .object = .{ .props = out.items, .rest = null } };
            },
            else => return error.UnexpectedToken,
        }
        return node;
    }

    // An element with a default (`a = 1` in `[a = 1] = x`) names its target, unless the
    // assignment was parenthesized: `(a = 1)` is no pattern element, the SyntaxError.
    fn default_target(self: *Parser, e: *const ast.Expr, a: ast.Expr.Assign) Error![]const u8 {
        for (self.paren_assigns.items) |p| if (p == e) return self.early_error();
        return a.name;
    }

    fn expr_to_target(self: *Parser, e: *const ast.Expr, depth: u32) Error!ast.Pattern.Target {
        switch (e.*) {
            .ident => |n| return .{ .ident = n },
            .member => |m| return .{ .member = m },
            .index => |ix| return .{ .index = ix },
            .private_member => |m| return .{ .private_member = m },
            .array, .object => return .{ .nested = try self.expr_to_pattern(e, depth + 1) },
            else => return error.UnexpectedToken,
        }
    }

    // `left = value` where `left` is an array/object pattern: a destructuring assignment, held
    // as a transient node the statement layer expands. The `=` is the current token.
    fn finish_destructure_assign(self: *Parser, left: *ast.Expr, depth: u32) Error!*ast.Expr {
        _ = self.advance(); // =
        const value = try self.parse_assign(depth + 1);
        const pattern = try self.expr_to_pattern(left, depth);
        const da = try self.arena.create(ast.DestructureAssign);
        da.* = .{ .pattern = pattern, .value = value };
        return self.new_expr(.{ .destructure_assign = da });
    }

    fn peek_next_is_star(self: *const Parser) bool {
        if (self.pos + 1 >= self.tokens.len) return false;
        const next = self.tokens[self.pos + 1];
        return next.kind == .star and !next.line_before;
    }

    // `class [name] [extends E] { body }` after the kw_class token (already
    // consumed by parse_primary's switch or parse_class_decl). Members parse
    // fully (methods, accessors, statics, fields); the expander decides what
    // lowers now versus stays residual.
    fn parse_class_tail(self: *Parser, depth: u32) Error!*const ast.Expr.Class {
        // The class form recurses outside the expression grammar (heritage and
        // member values re-enter it), so it must carry the SAME depth cap as
        // every expression - hostile `class extends class extends ...` nesting
        // is a real error, never a native-stack overflow.
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        self.has_functions = true;
        self.class_count += 1;
        const outer_serial = self.private_serial;
        self.private_serial = self.class_count;
        defer self.private_serial = outer_serial;
        var name: ?[]const u8 = null;
        if (self.peek().kind == .ident) name = self.advance().text;
        var heritage: ?*ast.Expr = null;
        if (self.peek().kind == .kw_extends) {
            _ = self.advance();
            const start = self.pos;
            heritage = try self.parse_unary(depth + 1);
            // (The heritage expression is outside the class body: its own super rules apply.)
            // A heritage is a left-hand-side expression: a bare arrow is not one (a
            // parenthesized one is, and fails at run time as no constructor). It is bare unless
            // it opens with a `(` that is not its own parameter list.
            if (heritage.?.* == .arrow) {
                const end = self.pos;
                self.pos = start + 1;
                const bare = self.tokens[start].kind != .lparen or self.arrow_ahead();
                self.pos = end;
                if (bare) return self.early_error();
            }
        }
        _ = try self.expect(.lbrace);
        const derived_save = self.class_derived;
        self.class_derived = heritage != null;
        defer self.class_derived = derived_save;
        var members: std.ArrayList(ast.Expr.Class.Element) = .empty;
        while (self.peek().kind != .rbrace) {
            if (members.items.len >= limits.property_count_max) return error.TooManyProperties;
            if (self.peek().kind == .semicolon) {
                _ = self.advance();
                continue;
            }
            var is_static = false;
            if (self.peek().kind == .ident and std.mem.eql(u8, self.peek().text, "static") and
                self.peek_at_kind(1) != .lparen and self.peek_at_kind(1) != .assign and
                self.peek_at_kind(1) != .semicolon and self.peek_at_kind(1) != .rbrace)
            {
                _ = self.advance();
                is_static = true;
            }
            self.member_static = is_static;
            var member = try self.parse_class_element(depth + 1);
            member.is_static = is_static;
            try members.append(self.arena, member);
        }
        _ = try self.expect(.rbrace);
        const cls = try self.arena.create(ast.Expr.Class);
        cls.* = .{
            .name = name,
            .heritage = heritage,
            .members = members.items,
            .serial = self.private_serial,
        };
        return cls;
    }

    // One class-body element: a method (with async/generator/get/set modifiers,
    // computed or literal key - reserved words are valid method names), or a
    // field `key [= init]`.
    fn parse_class_element(self: *Parser, depth: u32) Error!ast.Expr.Class.Element {
        var is_async = false;
        var is_generator = false;
        if (self.peek().kind == .kw_async and self.peek_at_kind(1) != .lparen and
            self.peek_at_kind(1) != .assign and self.peek_at_kind(1) != .semicolon and
            self.peek_at_kind(1) != .rbrace)
        {
            _ = self.advance();
            is_async = true;
        }
        if (self.peek().kind == .star) {
            _ = self.advance();
            is_generator = true;
        }
        if (!is_async and !is_generator and self.peek().kind == .ident and
            self.peek_at_kind(1) != .lparen and self.peek_at_kind(1) != .assign and
            self.peek_at_kind(1) != .semicolon and self.peek_at_kind(1) != .rbrace)
        {
            const word = self.peek().text;
            const accessor_kind: ?ast.Expr.Class.Kind = if (std.mem.eql(u8, word, "get"))
                .get
            else if (std.mem.eql(u8, word, "set"))
                .set
            else
                null;
            if (accessor_kind) |kind| {
                _ = self.advance();
                return self.parse_class_accessor(kind, depth);
            }
        }
        var computed: ?*ast.Expr = null;
        var key: []const u8 = "";
        if (self.peek().kind == .lbracket) {
            _ = self.advance();
            computed = try self.parse_expr(depth + 1);
            _ = try self.expect(.rbracket);
        } else {
            const key_tok = self.advance();
            if (key_tok.text.len == 0 or key_tok.kind == .string and key_tok.text.len == 0) {
                self.err_pos = key_tok.pos;
                return error.UnexpectedToken;
            }
            switch (key_tok.kind) {
                .number, .string, .ident => key = try self.literal_key_name(key_tok),
                .private_name => key = try self.private_key(key_tok.text),
                else => {
                    // A reserved word is a valid member name (`delete(){}`).
                    if (key_tok.text.len == 0) return error.UnexpectedToken;
                    key = key_tok.text;
                },
            }
        }
        if (self.peek().kind == .lparen) {
            // A derived class's own (non-static) constructor may call super().
            const ctor = !self.member_static and computed == null and std.mem.eql(u8, key, "constructor");
            const m = try self.parse_method_value_super(is_async, is_generator, ctor and self.class_derived);
            // A method is named by its plain key (a computed or private one is left unnamed).
            if (computed == null and !(key.len > 0 and key[0] == 0)) {
                if (m.* == .func) @constCast(m.func).inferred_name = key;
            }
            return .{ .key = key, .computed = computed, .kind = .method, .value = m };
        }
        if (is_async or is_generator) return error.UnexpectedToken;
        // A field: `key [= init]` with ASI-ish termination. Its initializer may not name
        // `arguments` (an arrow in it may not either; a nested function has its own).
        var init_expr: *ast.Expr = undefined;
        if (self.peek().kind == .assign) {
            _ = self.advance();
            self.field_init_depth += 1;
            defer self.field_init_depth -= 1;
            const await_save = self.await_banned;
            self.await_banned = true;
            defer self.await_banned = await_save;
            // A field initializer may read super.x (its home is the class), never call super().
            const prop_save = self.super_prop_ok;
            const call_save = self.super_call_ok;
            self.super_prop_ok = true;
            self.super_call_ok = false;
            defer {
                self.super_prop_ok = prop_save;
                self.super_call_ok = call_save;
            }
            init_expr = try self.parse_assign(depth + 1);
        } else {
            init_expr = try self.new_expr(.undefined_);
        }
        if (self.peek().kind == .semicolon) _ = self.advance();
        return .{ .key = key, .computed = computed, .kind = .field, .value = init_expr };
    }

    fn parse_class_accessor(
        self: *Parser,
        kind: ast.Expr.Class.Kind,
        depth: u32,
    ) Error!ast.Expr.Class.Element {
        assert(kind == .get or kind == .set);
        var computed: ?*ast.Expr = null;
        var key: []const u8 = "";
        if (self.peek().kind == .lbracket) {
            _ = self.advance();
            computed = try self.parse_expr(depth + 1);
            _ = try self.expect(.rbracket);
        } else {
            const key_tok = self.advance();
            if (key_tok.text.len == 0) {
                self.err_pos = key_tok.pos;
                return error.UnexpectedToken;
            }
            key = if (key_tok.kind == .private_name)
                try self.private_key(key_tok.text)
            else
                key_tok.text;
        }
        const m = try self.parse_method_value(false, false);
        const arity = m.func.params.len;
        if (kind == .get and arity != 0) return error.UnexpectedToken;
        if (kind == .set and arity != 1) return error.UnexpectedToken;
        try self.name_accessor(m, kind == .get, computed, key);
        return .{ .key = key, .computed = computed, .kind = kind, .value = m };
    }

    const DeclTarget = struct { name: []const u8, kind: DeclKind };
    const ClassIife = struct { cls: *const ast.Expr.Class, ctor: *ast.Expr.Func };

    // `class [N] { ... }` anywhere an expression goes (`typeof (class {})`, `{ k: class {} }`,
    // `return class {}`, an argument): `(() => { const N = ctor; ...members; return N; })()`.
    // The constructor is a copy named N, or "" for an anonymous class until a naming context
    // names it (name_anonymous), so the synthetic binding's name never shows. The arrow keeps
    // `this`, `arguments` and `super` of the enclosing code for a computed key or heritage.
    fn lower_class_expr(self: *Parser, original: *const ast.Expr.Class) Error!*ast.Expr {
        // The heritage and each computed key are evaluated by the enclosing code, in source
        // order, and passed in as the arrow's arguments: a `yield` or `await` in one belongs to
        // the enclosing generator or async function, which an arrow body could not suspend.
        var params: std.ArrayList([]const u8) = .empty;
        var args: std.ArrayList(*ast.Expr) = .empty;
        const members = try self.arena.dupe(ast.Expr.Class.Element, original.members);
        const inner = try self.arena.create(ast.Expr.Class);
        inner.* = original.*;
        inner.members = members;
        if (original.heritage) |h| {
            const name = try self.synth_name();
            try params.append(self.arena, name);
            try args.append(self.arena, h);
            inner.heritage = try self.mk_ident(name);
        }
        for (members) |*m| if (m.computed) |k| {
            const name = try self.synth_name();
            try params.append(self.arena, name);
            try args.append(self.arena, k);
            m.computed = try self.mk_ident(name);
        };
        if (args.items.len > limits.call_args_max) return error.TooManyArgs;
        const cls: *const ast.Expr.Class = inner;
        const bind = cls.name orelse try self.synth_name();
        const block = try self.expand_class(cls, .{ .declare = .{
            .name = bind,
            .kind = .{ .is_const = true, .is_var = false },
        } });
        assert(block == .block and block.block.stmts.len > 0);
        const first = &@constCast(block.block.stmts)[0];
        assert(first.* == .var_decl);
        const value = first.var_decl.value orelse unreachable;
        assert(value.* == .func);
        const ctor = try self.arena.create(ast.Expr.Func);
        ctor.* = value.func.*;
        if (ctor.name == null) ctor.inferred_name = cls.name orelse "";
        first.var_decl.value = try self.new_expr(.{ .func = ctor });
        const body = try self.arena.alloc(ast.Stmt, 2);
        body[0] = block;
        body[1] = .{ .return_ = try self.mk_ident(bind) };
        const arrow = try self.arena.create(ast.Expr.Arrow);
        arrow.* = .{ .params = params.items, .body = .{ .block = body } };
        const call = try self.new_expr(.{ .call = .{ .callee = try self.new_expr(.{ .arrow = arrow }), .args = args.items } });
        // The places that expand a class in place take the class as written.
        try self.class_iifes.put(self.arena, call, .{ .cls = original, .ctor = ctor });
        return call;
    }

    // Whether a class runs code of the enclosing scope while it is built: a heritage or a
    // computed key, either of which may throw. Such a class is built whole (the lowered call)
    // before its target is bound; expanded in place, the target would be bound first and keep a
    // half-made class after the throw (`E = class { [k()]() {} }` must leave E as it was).
    fn class_binds_late(cls: *const ast.Expr.Class) bool {
        if (cls.heritage != null) return true;
        for (cls.members) |m| if (m.computed != null) return true;
        return false;
    }

    // The class a lowered class expression builds, when `e` is one.
    fn class_of(self: *const Parser, e: *const ast.Expr) ?*const ast.Expr.Class {
        const entry = self.class_iifes.get(e) orelse return null;
        return entry.cls;
    }
    const ClassTarget = union(enum) { discard, assign: []const u8, declare: DeclTarget };

    // `class C { ... }` at statement position (a declaration, or the lowered
    // var/assign-value form): the constructor closure binds first, then each
    // member defines onto C.prototype (instance) or C itself (static),
    // non-enumerable per spec; instance fields prepend `this.key = init` onto
    // the constructor body. Heritage classes stay residual until extends lands.
    // One lowered class-body define as a statement: target[key] = value with
    // the member kind's non-enumerable flags (or the heritage wiring).
    fn mk_class_member_stmt(
        self: *Parser,
        member_target: *ast.Expr,
        key: []const u8,
        computed: ?*ast.Expr,
        kind: ast.Expr.Class.Kind,
        val: *ast.Expr,
    ) Error!ast.Stmt {
        assert(kind != .field); // fields lower to stores, never member defines
        assert(key.len > 0 or computed != null or kind == .heritage);
        const cm = try self.arena.create(ast.Expr.ClassMember);
        cm.* = .{
            .target = member_target,
            .key = key,
            .computed = computed,
            .kind = kind,
            .value = val,
        };
        return .{ .expr = try self.new_expr(.{ .class_member = cm }) };
    }

    // A static field: a plain enumerable own property of the constructor
    // (spec: writable/enumerable/configurable), except a PRIVATE static field,
    // which defines hidden (the brand lives on the constructor itself).
    fn expand_static_field(
        self: *Parser,
        m: ast.Expr.Class.Element,
        bind_name: []const u8,
    ) Error!ast.Stmt {
        assert(m.kind == .field);
        assert(m.is_static);
        if (m.computed != null) return error.UnexpectedToken;
        if (m.key.len > 0 and m.key[0] == 0) {
            return self.mk_class_member_stmt(
                try self.mk_ident(bind_name),
                m.key,
                null,
                .method,
                m.value,
            );
        }
        const init = try self.mk_static_init(m.value, bind_name);
        const store = try self.mk_set_prop(try self.mk_ident(bind_name), m.key, init);
        return .{ .expr = store };
    }

    // A static field's initializer runs with the class as `this` (an arrow in it keeps that
    // `this`): `(function () { return value; }).call(C)`.
    fn mk_static_init(self: *Parser, v: *ast.Expr, bind_name: []const u8) Error!*ast.Expr {
        const body = try self.arena.alloc(ast.Stmt, 1);
        body[0] = .{ .return_ = v };
        const func = try self.arena.create(ast.Expr.Func);
        func.* = .{ .params = &.{}, .body = body };
        const callee = try self.mk_member(try self.new_expr(.{ .func = func }), "call");
        const args = try self.arena.alloc(*ast.Expr, 1);
        args[0] = try self.mk_ident(bind_name);
        return self.new_expr(.{ .call = .{ .callee = callee, .args = args } });
    }

    fn expand_class(self: *Parser, cls: *const ast.Expr.Class, target: ClassTarget) Error!ast.Stmt {
        const bind_name: []const u8 = switch (target) {
            .declare => |d| d.name,
            .assign => |n| n,
            .discard => cls.name orelse try self.synth_name(),
        };
        var out: std.ArrayList(ast.Stmt) = .empty;
        const ctor = try self.class_constructor(cls);
        switch (target) {
            .declare => |d| try out.append(self.arena, .{
                .var_decl = .{
                    .name = bind_name,
                    .value = ctor,
                    .is_const = d.kind.is_const,
                    .is_var = d.kind.is_var,
                },
            }),
            .discard => try out.append(self.arena, .{
                .var_decl = .{
                    .name = bind_name,
                    .value = ctor,
                    .is_var = false,
                    .is_synthetic = true,
                },
            }),
            .assign => |n| try out.append(self.arena, .{
                .expr = try self.mk_assign(n, ctor),
            }),
        }
        if (cls.heritage) |parent| {
            // Wire C.prototype onto parent.prototype and stash the parent for
            // super dispatch; evaluated once, before any member defines.
            try out.append(self.arena, try self.mk_class_member_stmt(
                try self.mk_ident(bind_name),
                "",
                parent,
                .heritage,
                try self.new_expr(.undefined_),
            ));
        }
        for (cls.members) |m| {
            if (m.kind == .field) {
                // Instance fields were folded into the constructor.
                if (m.is_static) {
                    try out.append(self.arena, try self.expand_static_field(m, bind_name));
                }
                continue;
            }
            if (m.kind == .method and !m.is_static and m.computed == null and
                std.mem.eql(u8, m.key, "constructor"))
            {
                continue; // already the binding itself
            }
            const member_target = if (m.is_static)
                try self.mk_ident(bind_name)
            else
                try self.mk_member(try self.mk_ident(bind_name), "prototype");
            try out.append(self.arena, try self.mk_class_member_stmt(
                member_target,
                m.key,
                m.computed,
                m.kind,
                m.value,
            ));
        }
        return .{ .block = .{ .stmts = out.items, .scoped = false } };
    }

    // The instance-field initializer statements, in source order: a public
    // field is a plain `this.key = init` store; a PRIVATE field is a hidden
    // non-enumerable define on the instance (the brand), never a plain store.
    fn class_field_inits(
        self: *Parser,
        cls: *const ast.Expr.Class,
    ) Error!std.ArrayList(ast.Stmt) {
        var inits: std.ArrayList(ast.Stmt) = .empty;
        if (try self.brand_marker_init(cls)) |marker| {
            // The brand FIRST: a later field initializer may already call a
            // private method on this.
            try inits.append(self.arena, marker);
        }
        for (cls.members) |m| {
            if (m.kind != .field or m.is_static) continue;
            // residual until computed fields land fully
            if (m.computed != null) return error.UnexpectedToken;
            if (m.key.len > 0 and m.key[0] == 0) {
                try inits.append(self.arena, try self.mk_class_member_stmt(
                    try self.new_expr(.this_),
                    m.key,
                    null,
                    .method,
                    m.value,
                ));
                continue;
            }
            const store = try self.mk_set_prop(try self.new_expr(.this_), m.key, m.value);
            try inits.append(self.arena, .{ .expr = store });
        }
        return inits;
    }

    // A class with instance private METHODS or accessors brands each instance
    // with an own hidden marker key at construction (fields brand by their own
    // key; statics live on the constructor) - the brand check distinguishes a
    // real instance from an object merely sharing the prototype.
    fn brand_marker_init(self: *Parser, cls: *const ast.Expr.Class) Error!?ast.Stmt {
        assert(cls.serial > 0 or cls.members.len == 0);
        var branded = false;
        for (cls.members) |m| {
            if (m.is_static or m.kind == .field or m.kind == .heritage) continue;
            if (m.key.len > 0 and m.key[0] == 0) branded = true;
        }
        if (!branded) return null;
        const marker = try std.fmt.allocPrint(self.arena, "\x00#{d}:", .{cls.serial});
        return try self.mk_class_member_stmt(
            try self.new_expr(.this_),
            marker,
            null,
            .method,
            try self.new_expr(.{ .boolean = true }),
        );
    }

    // The synthesized default constructor: empty for a base class; a derived
    // class forwards its arguments to the parent (the spec's
    // constructor(...args){ super(...args) }).
    fn default_ctor_func(
        self: *Parser,
        cls: *const ast.Expr.Class,
        derived: bool,
    ) Error!*const ast.Expr.Func {
        assert((cls.heritage != null) == derived);
        var body: []const ast.Stmt = &.{};
        if (derived) {
            const fwd = try self.arena.create(ast.Stmt);
            fwd.* = .{
                .expr = try self.new_expr(.{
                    .super_forward = try self.mk_ident("arguments"),
                }),
            };
            body = fwd[0..1];
        }
        const f = try self.arena.create(ast.Expr.Func);
        f.* = .{
            .params = &.{},
            .body = body,
            .name = cls.name,
            .is_generator = false,
            .is_async = false,
            .is_derived_ctor = derived,
        };
        return f;
    }

    // The statement index of a derived constructor body's own super() call
    // (or the synthesized forward), searched at the top level only.
    fn top_level_super(body: []const ast.Stmt) ?usize {
        for (body, 0..) |stmt, i| {
            if (stmt != .expr) continue;
            const e = stmt.expr;
            if (e.* == .super_call or e.* == .super_forward) return i;
        }
        return null;
    }

    // The constructor function expression: the body's own constructor member,
    // or a default one; instance field initializers fold into the body in
    // source order.
    fn class_constructor(self: *Parser, cls: *const ast.Expr.Class) Error!*ast.Expr {
        var ctor_func: ?*const ast.Expr.Func = null;
        for (cls.members) |m| {
            if (m.kind == .method and !m.is_static and m.computed == null and
                std.mem.eql(u8, m.key, "constructor"))
            {
                assert(m.value.* == .func);
                ctor_func = m.value.func;
            }
        }
        const field_inits = try self.class_field_inits(cls);
        const derived = cls.heritage != null;
        const base = ctor_func orelse try self.default_ctor_func(cls, derived);
        if (field_inits.items.len == 0) {
            if (!derived) return self.new_expr(.{ .func = base });
            // An explicit derived ctor still needs the this-TDZ flag carried.
            const f = try self.arena.create(ast.Expr.Func);
            f.* = base.*;
            f.is_derived_ctor = true;
            return self.new_expr(.{ .func = f });
        }
        var body: std.ArrayList(ast.Stmt) = .empty;
        if (derived) {
            // Instance fields of a DERIVED class initialize right after super()
            // returns (the this-TDZ unlock): splice them behind the ctor body's
            // top-level super statement (the default ctor's forward included).
            // Fields with a super() nested in control flow stay residual.
            const at = top_level_super(base.body) orelse return error.UnexpectedToken;
            try body.appendSlice(self.arena, base.body[0 .. at + 1]);
            try body.appendSlice(self.arena, field_inits.items);
            try body.appendSlice(self.arena, base.body[at + 1 ..]);
        } else {
            try body.appendSlice(self.arena, field_inits.items);
            try body.appendSlice(self.arena, base.body);
        }
        const wrapped = try self.arena.create(ast.Expr.Func);
        wrapped.* = .{
            .params = base.params,
            .body = body.items,
            .name = base.name,
            .length = base.length,
            .param_start = if (derived) base.param_start else try self.shift_starts(base.param_start, @intCast(field_inits.items.len)),
            .is_generator = base.is_generator,
            .is_async = base.is_async,
            .is_derived_ctor = derived,
            .param_exprs = base.param_exprs,
            // Base-class field initializers run ahead of the parameter prologue.
            .prologue_len = base.prologue_len + if (derived) 0 else @as(u32, @intCast(field_inits.items.len)),
        };
        return self.new_expr(.{ .func = wrapped });
    }

    fn parse_class_decl(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // kw_class
        const cls = try self.parse_class_tail(0);
        if (cls.name == null) return error.UnexpectedToken; // a declaration needs a name
        return self.expand_class(cls, .{ .declare = .{
            .name = cls.name.?,
            .kind = .{ .is_const = false, .is_var = false },
        } });
    }

    const YieldStarTarget = union(enum) { discard, assign: []const u8, declare: DeclTarget };

    // `yield* e` at statement position (bare, an assignment's value, or a var
    // initializer): open the delegate, loop plain-yielding each stepped value,
    // then deliver the delegate's return value to the target (discarded when
    // null). next/throw/return forwarding INTO the delegate is not modeled - a
    // sent value lands on the plain yield and is dropped, a documented
    // divergence from the spec.
    fn expand_yield_star(
        self: *Parser,
        delegate: *ast.Expr,
        target: YieldStarTarget,
    ) Error!ast.Stmt {
        var out: std.ArrayList(ast.Stmt) = .empty;
        const state = try self.synth_name();
        try out.append(self.arena, .{ .var_decl = .{
            .name = state,
            .value = try self.new_expr(.{ .delegate_open = delegate }),
            .is_var = false,
            .is_synthetic = true,
        } });
        const step = try self.synth_name();
        try out.append(self.arena, .{ .var_decl = .{
            .name = step,
            .value = try self.mk_num(0),
            .is_var = false,
            .is_synthetic = true,
        } });
        var loop: std.ArrayList(ast.Stmt) = .empty;
        const step_call = try self.new_expr(.{ .delegate_step = try self.mk_ident(state) });
        try loop.append(self.arena, .{ .expr = try self.mk_assign(step, step_call) });
        const brk = try self.arena.create(ast.Stmt);
        brk.* = .{ .break_ = null };
        try loop.append(self.arena, .{ .if_ = .{
            .cond = try self.mk_member(try self.mk_ident(step), "done"),
            .then = brk,
            .else_ = null,
        } });
        const inner_value = try self.mk_member(try self.mk_ident(step), "value");
        try loop.append(self.arena, .{
            .expr = try self.new_expr(.{ .yield_ = inner_value }),
        });
        const loop_body = try self.arena.create(ast.Stmt);
        loop_body.* = .{ .block = .{ .stmts = loop.items, .scoped = true } };
        const always = try self.new_expr(.{ .boolean = true });
        try out.append(self.arena, .{ .while_ = .{ .cond = always, .body = loop_body } });
        switch (target) {
            .discard => {},
            .assign => |n| {
                const done_value = try self.mk_member(try self.mk_ident(step), "value");
                try out.append(self.arena, .{ .expr = try self.mk_assign(n, done_value) });
            },
            .declare => |d| {
                const done_value = try self.mk_member(try self.mk_ident(step), "value");
                try out.append(self.arena, .{
                    .var_decl = .{
                        .name = d.name,
                        .value = done_value,
                        .is_const = d.kind.is_const,
                        .is_var = d.kind.is_var,
                    },
                });
            },
        }
        return .{ .block = .{ .stmts = out.items, .scoped = false } };
    }

    // Expand a statement-position destructuring assignment into a block: a synthetic source
    // temp evaluated once, then the pattern lowered with each leaf an ASSIGNMENT.
    fn expand_destructure_assign(self: *Parser, da: *const ast.DestructureAssign) Error!ast.Stmt {
        var out: std.ArrayList(ast.Stmt) = .empty;
        const src = try self.synth_name();
        try out.append(self.arena, .{ .var_decl = .{
            .name = src,
            .value = da.value,
            .is_var = false,
            .is_synthetic = true,
        } });
        try self.desugar_pattern(&out, .assign, da.pattern, try self.mk_ident(src), 0);
        return .{ .block = .{ .stmts = out.items, .scoped = false } };
    }

    // A unique synthetic binding name. The leading space cannot start a lexer identifier, so
    // it never collides with a user binding (and each call's counter keeps them distinct).
    // The mangled hidden key for `#name` in the CURRENT class body: a NUL
    // lead byte (unreachable by property lookup on ordinary string keys in
    // practice) + the per-class-occurrence serial, so two classes' #x never
    // collide. Outside a class body a private name is a syntax error.
    fn private_key(self: *Parser, name: []const u8) Error![]const u8 {
        if (self.private_serial == 0) return error.UnexpectedToken;
        assert(name.len > 0);
        return std.fmt.allocPrint(self.arena, "\x00#{d}:{s}", .{ self.private_serial, name });
    }

    fn synth_name(self: *Parser) Error![]const u8 {
        const n = self.synth_count;
        self.synth_count += 1;
        return std.fmt.allocPrint(self.arena, " d{d}", .{n});
    }

    fn all_digit_index(key: []const u8) ?u32 {
        if (key.len == 0 or key.len > 9) return null;
        var n: u32 = 0;
        for (key) |c| {
            if (c < '0' or c > '9') return null;
            n = n * 10 + (c - '0');
        }
        assert(n <= 999_999_999);
        return n;
    }

    fn mk_ident(self: *Parser, name: []const u8) Error!*ast.Expr {
        return self.new_expr(.{ .ident = name });
    }

    fn mk_index(self: *Parser, obj: *ast.Expr, i: u32) Error!*ast.Expr {
        const key = try self.new_expr(.{ .number = @floatFromInt(i) });
        return self.new_expr(.{ .index = .{ .object = obj, .key = key } });
    }

    fn mk_member(self: *Parser, obj: *ast.Expr, name: []const u8) Error!*ast.Expr {
        return self.new_expr(.{ .member = .{ .object = obj, .name = name } });
    }

    fn mk_assign(self: *Parser, name: []const u8, value: *ast.Expr) Error!*ast.Expr {
        return self.new_expr(.{ .assign = .{ .name = name, .value = value } });
    }

    // The store expression for an ident/member/index assignment target.
    fn mk_store(self: *Parser, target: *ast.Expr, value: *ast.Expr) Error!*ast.Expr {
        switch (target.*) {
            .ident => |name| {
                return self.new_expr(.{ .assign = .{ .name = name, .value = value } });
            },
            .member => |m| {
                const sp = try self.arena.create(ast.Expr.SetProp);
                sp.* = .{ .object = m.object, .name = m.name, .value = value };
                return self.new_expr(.{ .set_prop = sp });
            },
            .index => |ix| {
                const si = try self.arena.create(ast.Expr.SetIndex);
                si.* = .{ .object = ix.object, .key = ix.key, .value = value };
                return self.new_expr(.{ .set_index = si });
            },
            .private_member => |m| {
                const sp = try self.arena.create(ast.Expr.SetProp);
                sp.* = .{ .object = m.object, .name = m.name, .value = value };
                return self.new_expr(.{ .private_set = sp });
            },
            else => return error.UnexpectedToken,
        }
    }

    fn mk_set_prop(
        self: *Parser,
        object: *ast.Expr,
        name: []const u8,
        value: *ast.Expr,
    ) Error!*ast.Expr {
        const sp = try self.arena.create(ast.Expr.SetProp);
        sp.* = .{ .object = object, .name = name, .value = value };
        return self.new_expr(.{ .set_prop = sp });
    }

    // `value === undefined ? default : value` - the default applies only when the read is
    // undefined, and `default` is evaluated only on that branch (the ternary short-circuits).
    // A default that is an anonymous function or arrow is named by its binding
    // (`function (n = () => 0)`, `{ a = function () {} } = o`): the ternary a default lowers to
    // would hide it from the compilers' name hint.
    fn name_anonymous(self: *const Parser, e: *ast.Expr, name: []const u8) void {
        if (self.class_iifes.get(e)) |entry| {
            if (entry.cls.name == null) entry.ctor.inferred_name = name;
            return;
        }
        switch (e.*) {
            .func => |f| if (f.name == null and f.inferred_name == null) {
                @constCast(f).inferred_name = name;
            },
            .arrow => |a| if (a.inferred_name == null) {
                @constCast(a).inferred_name = name;
            },
            else => {},
        }
    }

    fn mk_default(self: *Parser, value: *ast.Expr, default: *ast.Expr) Error!*ast.Expr {
        const undef = try self.new_expr(.undefined_);
        const cond = try self.new_expr(.{
            .binary = .{ .op = .strict_eq, .left = value, .right = undef },
        });
        return self.new_expr(.{ .ternary = .{ .cond = cond, .then_ = default, .else_ = value } });
    }

    fn mk_array_rest(self: *Parser, source: *ast.Expr, start: u32) Error!*ast.Expr {
        const ar = try self.arena.create(ast.Expr.ArrayRest);
        ar.* = .{ .source = source, .start = start };
        return self.new_expr(.{ .array_rest = ar });
    }

    fn mk_obj_rest(self: *Parser, source: *ast.Expr) Error!*ast.Expr {
        return self.new_expr(.{ .obj_rest = source });
    }

    fn mk_dstr_open(self: *Parser, source: *ast.Expr) Error!*ast.Expr {
        return self.new_expr(.{ .dstr_open = source });
    }

    fn mk_dstr_elem(self: *Parser, source: *ast.Expr, start: u32) Error!*ast.Expr {
        const at = try self.arena.create(ast.Expr.ArrayRest);
        at.* = .{ .source = source, .start = start };
        return self.new_expr(.{ .dstr_elem = at });
    }

    fn mk_dstr_rest(self: *Parser, source: *ast.Expr, start: u32) Error!*ast.Expr {
        const at = try self.arena.create(ast.Expr.ArrayRest);
        at.* = .{ .source = source, .start = start };
        return self.new_expr(.{ .dstr_rest = at });
    }

    fn mk_iter_step(self: *Parser, state: *ast.Expr, index: *ast.Expr) Error!*ast.Expr {
        const at = try self.arena.create(ast.Expr.StepAt);
        at.* = .{ .state = state, .index = index };
        return self.new_expr(.{ .iter_step = at });
    }

    fn mk_num(self: *Parser, n: f64) Error!*ast.Expr {
        return self.new_expr(.{ .number = n });
    }

    fn mk_delete_member(self: *Parser, obj: *ast.Expr, name: []const u8) Error!*ast.Expr {
        const m = try self.mk_member(obj, name);
        return self.new_expr(.{ .unary = .{ .op = .delete_, .operand = m } });
    }

    // Prepend a parameter prologue (default fixups + pattern destructuring) to a function body,
    // so it runs before the body. An empty prologue returns the body unchanged (the common case).
    fn prepend_prologue(
        self: *Parser,
        prologue: std.ArrayList(ast.Stmt),
        body: []const ast.Stmt,
    ) Error![]const ast.Stmt {
        if (prologue.items.len == 0) return body;
        var out: std.ArrayList(ast.Stmt) = .empty;
        try out.appendSlice(self.arena, prologue.items);
        try out.appendSlice(self.arena, body);
        return out.items;
    }

    // A statement list's early error (Block, a function body, a switch's cases, a script): a
    // name the list declares lexically (let, const, class, through the parser's unscoped
    // wrappers) and that a `var` anywhere inside it also declares (nested blocks and
    // statements, never a nested function) is a SyntaxError: `{ var f; const f = 0; }`.
    fn check_lexical_var(self: *Parser, lists: []const []const ast.Stmt) Error!void {
        var lex: std.StringHashMapUnmanaged(void) = .{};
        for (lists) |l| try self.collect_lexical(l, &lex, 0);
        if (lex.count() == 0) return;
        for (lists) |l| try self.find_var_clash(l, &lex, 0);
    }

    fn collect_lexical(self: *Parser, stmts: []const ast.Stmt, lex: *std.StringHashMapUnmanaged(void), depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |s| switch (s) {
            .var_decl => |d| if (!d.is_var and !d.is_synthetic) try lex.put(self.arena, d.name, {}),
            .block => |b| if (!b.scoped) try self.collect_lexical(b.stmts, lex, depth + 1),
            else => {},
        };
    }

    fn find_var_clash(self: *Parser, stmts: []const ast.Stmt, lex: *const std.StringHashMapUnmanaged(void), depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |s| try self.var_clash_stmt(s, lex, depth);
    }

    fn var_clash_stmt(self: *Parser, s: ast.Stmt, lex: *const std.StringHashMapUnmanaged(void), depth: u32) Error!void {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        switch (s) {
            .var_decl => |d| if (d.is_var and !d.is_synthetic and lex.contains(d.name)) return self.early_error(),
            .block => |b| try self.find_var_clash(b.stmts, lex, depth + 1),
            .while_ => |w| try self.var_clash_stmt(w.body.*, lex, depth + 1),
            .do_while => |dw| try self.var_clash_stmt(dw.body.*, lex, depth + 1),
            .for_ => |f| {
                if (f.init) |i| try self.var_clash_stmt(i.*, lex, depth + 1);
                try self.var_clash_stmt(f.body.*, lex, depth + 1);
            },
            .if_ => |i| {
                try self.var_clash_stmt(i.then.*, lex, depth + 1);
                if (i.else_) |e| try self.var_clash_stmt(e.*, lex, depth + 1);
            },
            .try_ => |t| {
                try self.find_var_clash(t.block, lex, depth + 1);
                if (t.catch_block) |cb| try self.find_var_clash(cb, lex, depth + 1);
                if (t.finally_block) |fb| try self.find_var_clash(fb, lex, depth + 1);
            },
            .switch_ => |sw| for (sw.cases) |case| try self.find_var_clash(case.body, lex, depth + 1),
            .label => |l| try self.var_clash_stmt(l.body.*, lex, depth + 1),
            else => {},
        }
    }

    // Parameter starts moved past `by` statements put ahead of the prologue.
    fn shift_starts(self: *Parser, starts: []const u32, by: u32) Error![]const u32 {
        if (by == 0 or starts.len == 0) return starts;
        const out = try self.arena.alloc(u32, starts.len);
        for (starts, out) |st, *o| o.* = st + by;
        return out;
    }

    fn parse_block(self: *Parser) Error!ast.Stmt {
        _ = try self.expect(.lbrace);
        var stmts: std.ArrayList(ast.Stmt) = .empty;
        while (self.peek().kind != .rbrace and self.peek().kind != .eof) {
            try stmts.append(self.arena, try self.parse_stmt());
        }
        _ = try self.expect(.rbrace);
        try self.check_lexical_var(&.{stmts.items});
        return .{ .block = .{ .stmts = stmts.items, .scoped = true } };
    }

    fn parse_while(self: *Parser) Error!ast.Stmt {
        _ = self.advance();
        _ = try self.expect(.lparen);
        const cond = try self.parse_expr(0);
        _ = try self.expect(.rparen);
        const body = try self.parse_stmt_ptr();
        return .{ .while_ = .{ .cond = cond, .body = body } };
    }

    // `do <stmt> while ( <cond> ) ;` - the body runs once, then repeats while cond is truthy.
    fn parse_do_while(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // do
        const body = try self.parse_stmt_ptr();
        _ = try self.expect(.kw_while);
        _ = try self.expect(.lparen);
        const cond = try self.parse_expr(0);
        _ = try self.expect(.rparen);
        _ = self.eat_semicolon();
        return .{ .do_while = .{ .body = body, .cond = cond } };
    }

    fn parse_for(self: *Parser) Error!ast.Stmt {
        _ = self.advance();
        _ = try self.expect(.lparen);
        if (try self.parse_for_in()) |stmt| return stmt;
        if (try self.parse_for_of()) |stmt| return stmt;
        var init_stmt: ?*ast.Stmt = null;
        if (self.peek().kind != .semicolon) init_stmt = try self.parse_for_init();
        _ = try self.expect(.semicolon);
        var cond: ?*ast.Expr = null;
        if (self.peek().kind != .semicolon) cond = try self.parse_sequence(0);
        _ = try self.expect(.semicolon);
        var update: ?*ast.Expr = null;
        if (self.peek().kind != .rparen) update = try self.parse_sequence(0);
        _ = try self.expect(.rparen);
        const body = try self.parse_stmt_ptr();
        return .{ .for_ = .{ .init = init_stmt, .cond = cond, .update = update, .body = body } };
    }

    const ForInTarget = union(enum) {
        ident: []const u8,
        expr: *ast.Expr,
        pattern: *const ast.Pattern,
    };

    fn parse_for_in(self: *Parser) Error!?ast.Stmt {
        const save = self.pos;
        // The speculative parse below may set err_pos before rewinding; a
        // later UNRELATED error must not report this stale position.
        const err_save = self.err_pos;
        const head = head_decl_kind(self.peek().kind);
        var target: ForInTarget = undefined;
        if (head != null) {
            _ = self.advance();
            switch (self.peek().kind) {
                .ident => target = .{ .ident = self.advance().text },
                .lbracket, .lbrace => {
                    const pattern = self.parse_pattern(0) catch {
                        self.pos = save;
                        self.err_pos = err_save;
                        return null;
                    };
                    target = .{ .pattern = pattern };
                },
                else => {
                    self.pos = save;
                    self.err_pos = err_save;
                    return null;
                },
            }
        } else {
            const lhs = self.parse_postfix(0) catch {
                self.pos = save;
                self.err_pos = err_save;
                return null;
            };
            if (self.peek().kind != .kw_in) {
                self.pos = save;
                self.err_pos = err_save;
                return null;
            }
            switch (lhs.*) {
                .ident, .member, .index, .private_member => {
                    target = .{ .expr = lhs };
                },
                .array, .object => {
                    target = .{ .pattern = try self.expr_to_pattern(lhs, 0) };
                },
                else => return error.UnexpectedToken,
            }
        }
        if (self.peek().kind != .kw_in) {
            self.pos = save;
            self.err_pos = err_save;
            return null;
        }
        _ = self.advance();
        const source = try self.parse_expr(0);
        _ = try self.expect(.rparen);
        const body = try self.parse_stmt_ptr();
        return try self.desugar_for_in(head, target, source, body);
    }

    fn desugar_for_in(
        self: *Parser,
        head: ?HeadDecl,
        target: ForInTarget,
        source: *ast.Expr,
        body: *ast.Stmt,
    ) Error!ast.Stmt {
        var out: std.ArrayList(ast.Stmt) = .empty;
        const keys = try self.synth_name();
        try out.append(self.arena, .{ .var_decl = .{
            .name = keys,
            .value = try self.new_expr(.{ .for_in_keys = source }),
            .is_var = false,
            .is_synthetic = true,
        } });
        const counter = try self.synth_name();
        try out.append(self.arena, .{ .var_decl = .{
            .name = counter,
            .value = try self.mk_num(0),
            .is_var = false,
            .is_synthetic = true,
        } });
        var loop: std.ArrayList(ast.Stmt) = .empty;
        const key_at = try self.new_expr(.{ .index = .{
            .object = try self.mk_ident(keys),
            .key = try self.mk_ident(counter),
        } });
        const bump = try self.new_expr(.{ .binary = .{
            .op = .add,
            .left = try self.mk_ident(counter),
            .right = try self.mk_num(1),
        } });
        switch (target) {
            .ident => |name| if (head) |h| {
                // The loop body block scopes a let/const head (one shared
                // slot across iterations, like for-of).
                try loop.append(self.arena, .{ .var_decl = .{
                    .name = name,
                    .value = key_at,
                    .is_var = h.is_var,
                    .is_const = h.is_const,
                } });
            } else {
                try loop.append(self.arena, .{ .expr = try self.mk_assign(name, key_at) });
            },
            .expr => |expr| {
                assert(head == null);
                try loop.append(self.arena, .{ .expr = try self.mk_store(expr, key_at) });
            },
            .pattern => |pattern| {
                const bind: BindKind = if (head) |h| .{ .declare = .{
                    .is_const = h.is_const,
                    .is_var = h.is_var,
                } } else .assign;
                try self.desugar_pattern(&loop, bind, pattern, key_at, 0);
            },
        }
        try loop.append(self.arena, .{ .expr = try self.mk_assign(counter, bump) });
        try loop.append(self.arena, body.*);
        const loop_body = try self.arena.create(ast.Stmt);
        loop_body.* = .{ .block = .{ .stmts = loop.items, .scoped = true } };
        const cond = try self.new_expr(.{ .binary = .{
            .op = .lt,
            .left = try self.mk_ident(counter),
            .right = try self.mk_member(try self.mk_ident(keys), "length"),
        } });
        try out.append(self.arena, .{ .while_ = .{ .cond = cond, .body = loop_body } });
        return .{ .block = .{ .stmts = out.items, .scoped = false } };
    }

    // `for ([var] TARGET of EXPR) BODY`, tried after `for (`; null (cursor
    // rewound) when the header is not the of-form, so the C-form reparses it.
    // Desugared onto the destructuring machinery: open the source once, then a
    // fuel-bounded while(true) steps it, binds the value, and runs the body -
    // `continue` re-enters at the step and `break` exits (IteratorClose is not
    // run on early exit, a documented divergence).
    const HeadDecl = struct { is_var: bool, is_const: bool };

    fn head_decl_kind(kind: lexer.TokenKind) ?HeadDecl {
        return switch (kind) {
            .kw_var => .{ .is_var = true, .is_const = false },
            .kw_let => .{ .is_var = false, .is_const = false },
            .kw_const => .{ .is_var = false, .is_const = true },
            else => null,
        };
    }

    fn parse_for_of(self: *Parser) Error!?ast.Stmt {
        const save = self.pos;
        // The binding pattern (a default may yield) and the body are what the throw guard
        // would wrap; counting from the head on also takes in the iterable, which errs safe.
        const suspends_before = self.suspend_count;
        const head = head_decl_kind(self.peek().kind);
        if (head != null) _ = self.advance();
        var ident_name: ?[]const u8 = null;
        var pattern: ?*const ast.Pattern = null;
        switch (self.peek().kind) {
            .ident => ident_name = self.advance().text,
            .lbracket, .lbrace => pattern = self.parse_pattern(0) catch {
                self.pos = save;
                return null;
            },
            else => {
                self.pos = save;
                return null;
            },
        }
        const of_tok = self.peek();
        if (of_tok.kind != .ident or !std.mem.eql(u8, of_tok.text, "of")) {
            self.pos = save;
            return null;
        }
        _ = self.advance();
        assert(ident_name != null or pattern != null);
        const iterable = try self.parse_expr(0);
        _ = try self.expect(.rparen);
        const body = try self.parse_stmt_ptr();
        const body_suspends = self.suspend_count != suspends_before;
        return try self.desugar_for_of(head, ident_name, pattern, iterable, body, body_suspends);
    }

    fn desugar_for_of(
        self: *Parser,
        head: ?HeadDecl,
        ident_name: ?[]const u8,
        pattern: ?*const ast.Pattern,
        iterable: *ast.Expr,
        body: *ast.Stmt,
        body_suspends: bool,
    ) Error!ast.Stmt {
        var out: std.ArrayList(ast.Stmt) = .empty;
        const state = try self.synth_name();
        try out.append(self.arena, .{
            .var_decl = .{
                .name = state,
                .value = try self.mk_dstr_open(iterable),
                .is_var = false,
                .is_synthetic = true,
            },
        });
        const counter = try self.synth_name();
        try out.append(self.arena, .{
            .var_decl = .{
                .name = counter,
                .value = try self.mk_num(0),
                .is_var = false,
                .is_synthetic = true,
            },
        });
        const step = try self.synth_name();
        try out.append(self.arena, .{
            .var_decl = .{
                .name = step,
                .value = try self.mk_num(0),
                .is_var = false,
                .is_synthetic = true,
            },
        });
        var loop: std.ArrayList(ast.Stmt) = .empty;
        // The loop runs while `!(step = iter_step(state, counter)).done`: the done exit is the
        // loop's own test, not a break, so every break/continue/return in the body leaves an
        // unfinished iterator, which the compiler closes.
        const step_call = try self.mk_iter_step(
            try self.mk_ident(state),
            try self.mk_ident(counter),
        );
        const not_done = try self.new_expr(.{ .unary = .{
            .op = .not,
            .operand = try self.mk_member(try self.mk_assign(step, step_call), "done"),
        } });
        const bump = try self.new_expr(.{ .binary = .{
            .op = .add,
            .left = try self.mk_ident(counter),
            .right = try self.mk_num(1),
        } });
        try loop.append(self.arena, .{ .expr = try self.mk_assign(counter, bump) });
        const step_value = try self.mk_member(try self.mk_ident(step), "value");
        // The loop body block is the binding's lexical scope, so a let/const
        // head scopes to the iteration statements (one shared slot across
        // iterations - per-iteration capture stays a documented divergence).
        if (ident_name) |n| {
            if (head) |h| {
                try loop.append(self.arena, .{ .var_decl = .{
                    .name = n,
                    .value = step_value,
                    .is_var = h.is_var,
                    .is_const = h.is_const,
                } });
            } else {
                try loop.append(self.arena, .{ .expr = try self.mk_assign(n, step_value) });
            }
        } else {
            const bind: BindKind = if (head) |h| .{ .declare = .{
                .is_const = h.is_const,
                .is_var = h.is_var,
            } } else .assign;
            try self.desugar_pattern(&loop, bind, pattern.?, step_value, 0);
        }
        try loop.append(self.arena, body.*);
        const loop_body = try self.arena.create(ast.Stmt);
        loop_body.* = .{ .block = .{ .stmts = loop.items, .scoped = true } };
        // A throw out of the binding or the body closes the iterator, keeping that throw:
        //   counter += 1; try { binding; body } catch (e') { iter_close_abrupt(state); throw e'; }
        // A body that yields or awaits keeps the bare form: a try region cannot span a
        // suspension yet (TryAcrossYield), so such a loop still skips the close on a throw.
        if (!body_suspends) {
            assert(loop.items.len >= 2); // the counter bump, then the binding and the body
            const caught = try self.synth_name();
            const guarded = try self.arena.alloc(ast.Stmt, 1);
            guarded[0] = .{ .block = .{ .stmts = loop.items[1..], .scoped = true } };
            const handler = try self.arena.alloc(ast.Stmt, 2);
            handler[0] = .{ .expr = try self.new_expr(.{ .iter_close_abrupt = try self.mk_ident(state) }) };
            handler[1] = .{ .throw_ = try self.mk_ident(caught) };
            const t = try self.arena.create(ast.Stmt.Try);
            t.* = .{ .block = guarded, .catch_binding = caught, .catch_block = handler };
            const wrapped = try self.arena.alloc(ast.Stmt, 2);
            wrapped[0] = loop.items[0];
            wrapped[1] = .{ .try_ = t };
            loop_body.* = .{ .block = .{ .stmts = wrapped, .scoped = true } };
        }
        try out.append(self.arena, .{ .while_ = .{
            .cond = not_done,
            .body = loop_body,
            .iter_state = try self.mk_ident(state),
        } });
        return .{ .block = .{ .stmts = out.items, .scoped = false } };
    }

    // The for-init declaration owns no trailing semicolon; the for loop owns it.
    fn parse_for_init(self: *Parser) Error!*ast.Stmt {
        const node = try self.arena.create(ast.Stmt);
        if (self.peek().kind == .kw_var or
            self.peek().kind == .kw_let or
            self.peek().kind == .kw_const)
        {
            const kind = self.advance().kind;
            node.* = try self.parse_binding_list(kind == .kw_const, kind == .kw_var);
        } else {
            // A bare for-init admits the comma operator: `for (i = 0, j = 10; ...)`.
            node.* = .{ .expr = try self.parse_sequence(0) };
        }
        return node;
    }

    fn parse_if(self: *Parser) Error!ast.Stmt {
        _ = self.advance();
        _ = try self.expect(.lparen);
        const cond = try self.parse_expr(0);
        _ = try self.expect(.rparen);
        const then = try self.parse_stmt_ptr();
        var else_: ?*ast.Stmt = null;
        if (self.peek().kind == .kw_else) {
            _ = self.advance();
            else_ = try self.parse_stmt_ptr();
        }
        return .{ .if_ = .{ .cond = cond, .then = then, .else_ = else_ } };
    }

    fn eat_semicolon(self: *Parser) bool {
        if (self.peek().kind != .semicolon) return false;
        _ = self.advance();
        return true;
    }

    fn parse_expr(self: *Parser, depth: u32) Error!*ast.Expr {
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        return self.parse_assign(depth);
    }

    // The comma/sequence operator, the loosest-binding expression form: `a, b, c`. A single
    // operand returns the assignment expression unwrapped (the common case, no node); two or
    // more collect into a sequence node whose value is the last operand. Called only where the
    // grammar admits the comma operator (an expression statement, a parenthesized group, the
    // for-header clauses) - never an argument list / array literal, where a comma separates
    // elements and parse_expr (assignment level) stops at it.
    fn parse_sequence(self: *Parser, depth: u32) Error!*ast.Expr {
        const first = try self.parse_expr(depth);
        if (self.peek().kind != .comma) return first;
        var items: std.ArrayList(*ast.Expr) = .empty;
        try items.append(self.arena, first);
        while (self.peek().kind == .comma) {
            _ = self.advance();
            try items.append(self.arena, try self.parse_expr(depth + 1));
        }
        assert(items.items.len >= 2);
        return self.new_expr(.{ .sequence = items.items });
    }

    fn parse_assign(self: *Parser, depth: u32) Error!*ast.Expr {
        // Bound native recursion here too: yield and assign chains re-enter this
        // function with a grown depth, so the cap is enforced at every entry.
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        // `yield expr` binds loosest, like assignment, and is valid only in a
        // generator (the compiler enforces it). `await` binds tighter (a unary,
        // see parse_unary).
        if (self.peek().kind == .kw_yield and self.yield_banned) {
            self.err_pos = self.peek().pos;
            return error.UnexpectedToken;
        }
        if (self.peek().kind == .kw_yield and self.peek_next_is_star()) {
            _ = self.advance();
            _ = self.advance();
            const delegate = try self.parse_expr(0);
            return self.new_expr(.{ .yield_star = delegate });
        }
        if (self.peek().kind == .kw_yield) {
            _ = self.advance();
            const value = if (self.yield_has_operand())
                try self.parse_assign(depth + 1)
            else
                try self.new_expr(.undefined_);
            return self.new_expr(.{ .yield_ = value });
        }
        const left = try self.parse_binary(depth, 1);
        // The ternary binds just above assignment: `a ? b : c`, both branches at the
        // assignment level. It is not a LeftHandSide, so no `=` can follow it.
        if (self.peek().kind == .question) {
            _ = self.advance();
            const then_ = try self.parse_assign(depth + 1);
            _ = try self.expect(.colon);
            const else_ = try self.parse_assign(depth + 1);
            return self.new_expr(.{ .ternary = .{ .cond = left, .then_ = then_, .else_ = else_ } });
        }
        if (self.peek().kind == .assign) {
            switch (left.*) {
                .ident, .member, .index, .private_member => {},
                // An array/object LHS is a destructuring-assignment pattern, not a plain target.
                .array, .object => {
                    for (self.paren_literals.items) |p| if (p == left) return self.early_error();
                    return self.finish_destructure_assign(left, depth);
                },
                else => return error.UnexpectedToken,
            }
            _ = self.advance();
            const value = try self.parse_assign(depth + 1);
            return self.mk_store(left, value);
        }
        // Compound assignment desugars to `target = target op rhs`. An ident target
        // evaluates once; a member/index target re-evaluates its object (and key)
        // for the read and the write - observable only with side-effecting
        // operands, a documented divergence.
        if (compound_op(self.peek().kind)) |binop| {
            switch (left.*) {
                .ident, .member, .index, .private_member => {},
                else => return error.UnexpectedToken,
            }
            _ = self.advance();
            const rhs = try self.parse_assign(depth + 1);
            const combined =
                try self.new_expr(.{ .binary = .{ .op = binop, .left = left, .right = rhs } });
            return self.mk_store(left, combined);
        }
        // Logical assignment desugars to `target op (target = rhs)`: the write runs
        // only when the short-circuit read decides it must (a setter or frozen target
        // observes NO write otherwise), and the expression yields the kept value.
        // A member/index target re-evaluates its object (and key) for the read and
        // the write - the compound-assignment divergence, documented there.
        if (logical_assign_op(self.peek().kind)) |binop| {
            switch (left.*) {
                .ident, .member, .index, .private_member => {},
                else => return error.UnexpectedToken,
            }
            _ = self.advance();
            const rhs = try self.parse_assign(depth + 1);
            const write = try self.mk_store(left, rhs);
            return self.new_expr(.{
                .binary = .{ .op = binop, .left = left, .right = write },
            });
        }
        return left;
    }

    fn yield_has_operand(self: *const Parser) bool {
        assert(self.pos < self.tokens.len);
        assert(self.tokens[self.tokens.len - 1].kind == .eof);
        if (self.peek().line_before) return false;
        return switch (self.peek().kind) {
            .semicolon, .rbrace, .rparen, .rbracket, .comma, .colon, .eof => false,
            else => true,
        };
    }

    // Precedence climbing: one loop handles every left-associative binary
    // operator by precedence, in place of a per-level function cascade.
    fn parse_binary(self: *Parser, depth: u32, min_prec: u8) Error!*ast.Expr {
        // A unary expression (`-x`, `+x`, `typeof x`...) is no base for `**`: `-x ** 2` is a
        // SyntaxError, `(-x) ** 2` is not (its operand starts with the parenthesis).
        var unary_left = switch (self.peek().kind) {
            .bang, .minus, .plus, .tilde, .kw_typeof, .kw_void, .kw_delete => true,
            else => false,
        };
        var left = try self.parse_unary(depth);
        while (binop_info(self.peek().kind)) |info| {
            if (info.prec < min_prec) break;
            if (info.op == .exp and unary_left) return self.early_error_here();
            unary_left = false;
            _ = self.advance();
            // A right-associative operator (`**`) re-enters at its OWN precedence so a
            // same-precedence operator on the right binds first; a left-associative one
            // re-enters one level tighter so it does not.
            const next_min = if (info.right_assoc) info.prec else info.prec + 1;
            const right = try self.parse_binary(depth, next_min);
            // Only a short-circuit combine can mix; every other op skips the scan.
            if (info.op == .or_ or info.op == .and_ or info.op == .nullish) {
                try self.reject_short_circuit_mix(info.op, left);
                try self.reject_short_circuit_mix(info.op, right);
            }
            left = try self.new_expr(.{
                .binary = .{ .op = info.op, .left = left, .right = right },
            });
        }
        return left;
    }

    // `a ?? b || c` (either nesting, either order) is a SyntaxError per spec: the
    // developer must parenthesize which short-circuit wins. A parenthesized operand
    // (found in paren_logicals) already chose, so it passes.
    fn reject_short_circuit_mix(
        self: *const Parser,
        op: ast.Expr.BinaryOp,
        operand: *const ast.Expr,
    ) Error!void {
        assert(self.pos < self.tokens.len);
        const inner = switch (operand.*) {
            .binary => |b| b.op,
            else => return,
        };
        const mixes = (op == .nullish and (inner == .or_ or inner == .and_)) or
            ((op == .or_ or op == .and_) and inner == .nullish);
        if (!mixes) return;
        for (self.paren_logicals.items) |grouped| if (grouped == operand) return;
        return error.UnexpectedToken;
    }

    fn parse_unary(self: *Parser, depth: u32) Error!*ast.Expr {
        // A `!` or `await` chain re-enters here; bound it against the nesting cap.
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        // `new` binds tighter than a call: the constructed value flows through the postfix
        // tail so a trailing `.x` / `()` applies to it (`new C().m()`).
        if (self.peek().kind == .kw_new) {
            return self.parse_postfix_tail(try self.parse_new(depth), depth);
        }
        if (self.peek().kind == .bang) {
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .unary = .{ .op = .not, .operand = operand } });
        }
        if (self.peek().kind == .minus) {
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .unary = .{ .op = .neg, .operand = operand } });
        }
        if (self.peek().kind == .plus) {
            // Unary `+x` is ToNumber(x): lowered to `x - 0`, the same conversion (valueOf, string
            // parsing, the TypeError for a BigInt or Symbol) with -0 kept (-0 - 0 is -0).
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            const zero = try self.new_expr(.{ .number = 0 });
            return self.new_expr(.{ .binary = .{ .op = .sub, .left = operand, .right = zero } });
        }
        if (self.peek().kind == .tilde) {
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .unary = .{ .op = .bit_not, .operand = operand } });
        }
        if (self.peek().kind == .kw_typeof) {
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .unary = .{ .op = .typeof_, .operand = operand } });
        }
        // `delete ref` removes a property; `void expr` evaluates then yields undefined. Both
        // bind as prefix unary operators (tighter than any binary), like typeof.
        if (self.peek().kind == .kw_delete) {
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .unary = .{ .op = .delete_, .operand = operand } });
        }
        if (self.peek().kind == .kw_void) {
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .unary = .{ .op = .void_, .operand = operand } });
        }
        // await is a unary operator: it binds tighter than every binary operator,
        // so `await a + b` is `(await a) + b`.
        if (self.peek().kind == .kw_await) {
            if (self.await_banned) {
                self.err_pos = self.peek().pos;
                return error.UnexpectedToken;
            }
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .await_ = operand });
        }
        // Prefix ++/-- : the operand must be a name.
        if (self.peek().kind == .plus_plus or self.peek().kind == .minus_minus) {
            const inc = self.advance().kind == .plus_plus;
            const operand = try self.parse_unary(depth + 1);
            return self.mk_update(operand, inc, true);
        }
        const expr = try self.parse_postfix(depth);
        // Postfix ++/-- : on a name or a property, on the same line (else ASI ends the statement).
        if ((self.peek().kind == .plus_plus or self.peek().kind == .minus_minus) and
            !self.peek().line_before and
            (expr.* == .ident or expr.* == .member or expr.* == .index))
        {
            const inc = self.advance().kind == .plus_plus;
            return self.mk_update(expr, inc, false);
        }
        return expr;
    }

    // ++/-- on `operand`: a name, or a (non-optional) property - anything else is no target.
    fn mk_update(self: *Parser, operand: *ast.Expr, inc: bool, prefix: bool) Error!*ast.Expr {
        switch (operand.*) {
            .ident => |name| return self.new_expr(.{ .update = .{ .inc = inc, .prefix = prefix, .target = name } }),
            .member => |m| {
                assert(!m.optional); // an optional chain arrives wrapped (opt_chain): no target
                const u = try self.arena.create(ast.Expr.UpdateMember);
                u.* = .{ .object = m.object, .key = null, .name = m.name, .inc = inc, .prefix = prefix };
                return self.new_expr(.{ .update_member = u });
            },
            .index => |x| {
                assert(!x.optional); // an optional chain arrives wrapped (opt_chain): no target
                const u = try self.arena.create(ast.Expr.UpdateMember);
                u.* = .{ .object = x.object, .key = x.key, .name = "", .inc = inc, .prefix = prefix };
                return self.new_expr(.{ .update_member = u });
            },
            else => return self.early_error(),
        }
    }

    fn parse_postfix(self: *Parser, depth: u32) Error!*ast.Expr {
        const expr = try self.parse_primary(depth);
        return self.parse_postfix_tail(expr, depth);
    }

    // Apply the trailing `.x` / `[k]` / `(args)` chain to an already-parsed expression. Shared
    // by parse_postfix (from a primary) and the `new` hook (from a new-expression), so
    // `new C().m()` applies `.m` then the call to the constructed value.
    fn parse_postfix_tail(self: *Parser, expr_in: *ast.Expr, depth: u32) Error!*ast.Expr {
        var expr = expr_in;
        var saw_optional = false;
        while (true) {
            switch (self.peek().kind) {
                .question_dot => {
                    _ = self.advance();
                    saw_optional = true;
                    switch (self.peek().kind) {
                        // `a?.[k]`: the computed read, optional.
                        .lbracket => {
                            _ = self.advance();
                            const key = try self.parse_expr(depth + 1);
                            _ = try self.expect(.rbracket);
                            expr = try self.new_expr(.{ .index = .{
                                .object = expr,
                                .key = key,
                                .optional = true,
                            } });
                        },
                        // `f?.(args)` (the optional CALL) is unsupported: reject
                        // loudly rather than mis-reading it as a plain call.
                        .lparen => return error.UnexpectedToken,
                        .private_name => {
                            const key = try self.private_key(self.advance().text);
                            expr = try self.new_expr(.{ .private_member = .{
                                .object = expr,
                                .name = key,
                                .optional = true,
                            } });
                        },
                        else => {
                            const name = try self.expect_member_name();
                            expr = try self.new_expr(.{ .member = .{
                                .object = expr,
                                .name = name,
                                .optional = true,
                            } });
                        },
                    }
                },
                .dot => {
                    _ = self.advance();
                    if (self.peek().kind == .private_name) {
                        const key = try self.private_key(self.advance().text);
                        expr = try self.new_expr(
                            .{ .private_member = .{ .object = expr, .name = key } },
                        );
                        continue;
                    }
                    const name = try self.expect_member_name();
                    expr = try self.new_expr(.{ .member = .{ .object = expr, .name = name } });
                },
                .lparen => {
                    const list = try self.parse_arg_list_spread(depth, true);
                    if (list.has_spread) {
                        const arr = try self.new_expr(.{ .array = list.args });
                        const cs = try self.arena.create(ast.Expr.CallSpread);
                        cs.* = .{ .callee = expr, .array = arr };
                        expr = try self.new_expr(.{ .call_spread = cs });
                    } else {
                        expr = try self.new_expr(
                            .{ .call = .{ .callee = expr, .args = list.args } },
                        );
                    }
                },
                .lbracket => {
                    _ = self.advance();
                    const key = try self.parse_expr(depth + 1);
                    _ = try self.expect(.rbracket);
                    expr = try self.new_expr(.{ .index = .{ .object = expr, .key = key } });
                },
                // A template directly after an expression is a TAGGED template (the
                // spec never inserts a semicolon before one). Unsupported: reject
                // loudly here rather than silently splitting into two statements.
                .template_full, .template_head => return error.UnexpectedToken,
                else => break,
            }
        }
        // Any `?.` link makes the whole postfix run one optional chain: the wrapper
        // is the short-circuit boundary the compilers jump to.
        if (saw_optional) return self.new_expr(.{ .opt_chain = expr });
        return expr;
    }

    // Parses a parenthesized argument list `( e, e, ... )` up to and including the closing `)`.
    // Shared by a call's postfix `(args)` and `new`'s constructor arguments.
    fn parse_arg_list(self: *Parser, depth: u32) Error![]const *ast.Expr {
        const list = try self.parse_arg_list_spread(depth, false);
        return list.args;
    }

    const ArgList = struct { args: []const *ast.Expr, has_spread: bool };

    // The argument list, optionally admitting `...spread` elements (wrapped as
    // `.spread` nodes, the array-literal encoding). Sites that cannot expand a
    // spread (`new`, `super`) pass allow_spread=false and reject it loudly.
    fn parse_arg_list_spread(self: *Parser, depth: u32, allow_spread: bool) Error!ArgList {
        _ = try self.expect(.lparen);
        var args: std.ArrayList(*ast.Expr) = .empty;
        var has_spread = false;
        if (self.peek().kind != .rparen) {
            while (true) {
                if (args.items.len >= limits.call_args_max) return error.TooManyArgs;
                if (self.peek().kind == .dotdotdot) {
                    if (!allow_spread) return error.UnexpectedToken;
                    _ = self.advance();
                    const inner = try self.parse_expr(depth + 1);
                    try args.append(self.arena, try self.new_expr(.{ .spread = inner }));
                    has_spread = true;
                } else {
                    try args.append(self.arena, try self.parse_expr(depth + 1));
                }
                if (self.peek().kind != .comma) break;
                _ = self.advance();
                if (self.peek().kind == .rparen) break;
            }
        }
        _ = try self.expect(.rparen);
        return .{ .args = args.items, .has_spread = has_spread };
    }

    // `new Callee(args)` / `new Callee`. The callee is a primary plus a member/index chain but
    // NOT a call (the parens bind to `new` as constructor arguments). The result returns to
    // parse_unary, which applies any further postfix chain (`new C().m()`).
    fn parse_new(self: *Parser, depth: u32) Error!*ast.Expr {
        _ = self.advance(); // new
        if (self.peek().kind == .dot) {
            _ = self.advance();
            const target = try self.expect(.ident);
            if (!std.mem.eql(u8, target.text, "target")) return error.UnexpectedToken;
            return self.new_expr(.new_target);
        }
        var callee = try self.parse_primary(depth);
        while (true) {
            switch (self.peek().kind) {
                .dot => {
                    _ = self.advance();
                    const name = try self.expect_member_name();
                    callee = try self.new_expr(.{ .member = .{ .object = callee, .name = name } });
                },
                .lbracket => {
                    _ = self.advance();
                    const key = try self.parse_expr(depth + 1);
                    _ = try self.expect(.rbracket);
                    callee = try self.new_expr(.{ .index = .{ .object = callee, .key = key } });
                },
                else => break,
            }
        }
        // `new a?.b()` is a SyntaxError per spec: `new` never takes an optional
        // chain as its callee.
        if (self.peek().kind == .question_dot) return error.UnexpectedToken;
        var args: []const *ast.Expr = &.{};
        if (self.peek().kind == .lparen) args = try self.parse_arg_list(depth);
        return self.new_expr(.{ .new_ = .{ .callee = callee, .args = args } });
    }

    fn parse_array(self: *Parser, depth: u32) Error!*ast.Expr {
        var items: std.ArrayList(*ast.Expr) = .empty;
        if (self.peek().kind != .rbracket) {
            while (true) {
                if (items.items.len >= limits.array_literal_max) return error.TooManyElements;
                if (self.peek().kind == .comma) {
                    try items.append(self.arena, try self.new_expr(.undefined_));
                } else if (self.peek().kind == .dotdotdot) {
                    _ = self.advance();
                    const inner = try self.parse_expr(depth + 1);
                    try items.append(self.arena, try self.new_expr(.{ .spread = inner }));
                } else {
                    try items.append(self.arena, try self.parse_expr(depth + 1));
                }
                if (self.peek().kind != .comma) break;
                _ = self.advance();
                if (self.peek().kind == .rbracket) break;
            }
        }
        _ = try self.expect(.rbracket);
        return self.new_expr(.{ .array = items.items });
    }

    // An object literal `{ key: value, ... }` at expression position (a `{` at
    // statement position is a block). Literal keys are identifier names, string
    // literals, or numeric literals; shorthand `{x}`, method shorthand `{m(){}}` (with
    // generator/async modifiers), and `{x = e}` (the destructuring-pattern
    // reinterpretation form) all parse; a trailing comma is allowed.
    fn parse_object(self: *Parser, depth: u32) Error!*ast.Expr {
        var props: std.ArrayList(ast.Expr.Property) = .empty;
        if (self.peek().kind != .rbrace) {
            while (true) {
                if (props.items.len >= limits.property_count_max) return error.TooManyProperties;
                try props.append(self.arena, try self.parse_object_entry(depth));
                if (self.peek().kind != .comma) break;
                _ = self.advance();
                if (self.peek().kind == .rbrace) break; // trailing comma
            }
        }
        _ = try self.expect(.rbrace);
        return self.new_expr(.{ .object = props.items });
    }

    fn parse_object_entry(self: *Parser, depth: u32) Error!ast.Expr.Property {
        if (self.peek().kind == .dotdotdot) {
            // `{...e}`: CopyDataProperties of e's own enumerables onto the
            // literal, carried as a spread-valued entry.
            _ = self.advance();
            const src = try self.parse_assign(depth + 1);
            return .{ .key = "", .value = try self.new_expr(.{ .spread = src }) };
        }
        var is_async = false;
        var is_generator = false;
        // `async m(){}` - only when `async` is a modifier, not itself the key.
        if (self.peek().kind == .kw_async and self.peek_at_kind(1) != .colon and
            self.peek_at_kind(1) != .lparen and self.peek_at_kind(1) != .comma and
            self.peek_at_kind(1) != .rbrace and self.peek_at_kind(1) != .assign)
        {
            _ = self.advance();
            is_async = true;
        }
        if (self.peek().kind == .star) {
            _ = self.advance();
            is_generator = true;
        }
        // `get x(){}` / `set x(v){}` - only when get/set is a modifier, not the key.
        if (!is_async and !is_generator and self.peek().kind == .ident and
            self.peek_at_kind(1) != .colon and self.peek_at_kind(1) != .lparen and
            self.peek_at_kind(1) != .comma and self.peek_at_kind(1) != .rbrace and
            self.peek_at_kind(1) != .assign)
        {
            const word = self.peek().text;
            const accessor_kind: ?ast.Expr.Property.Kind = if (std.mem.eql(u8, word, "get"))
                .get
            else if (std.mem.eql(u8, word, "set"))
                .set
            else
                null;
            if (accessor_kind) |kind| {
                _ = self.advance();
                return self.parse_accessor_entry(kind, depth);
            }
        }
        if (self.peek().kind == .lbracket) {
            return self.parse_computed_entry(is_async, is_generator, depth);
        }
        return self.parse_named_entry(is_async, is_generator, depth);
    }

    // A computed key `[e]`: a data entry or a method.
    fn parse_computed_entry(
        self: *Parser,
        is_async: bool,
        is_generator: bool,
        depth: u32,
    ) Error!ast.Expr.Property {
        assert(self.peek().kind == .lbracket);
        _ = self.advance();
        const key_expr = try self.parse_expr(depth + 1);
        _ = try self.expect(.rbracket);
        if (self.peek().kind == .lparen) {
            self.has_functions = true;
            const m = try self.parse_method_value(is_async, is_generator);
            return .{ .key = "", .value = m, .computed = key_expr };
        }
        if (is_async or is_generator) return error.UnexpectedToken;
        _ = try self.expect(.colon);
        const v = try self.parse_assign(depth + 1);
        return .{ .key = "", .value = v, .computed = key_expr };
    }

    // A literally-named entry: a method, a `key: value` pair, a shorthand
    // `{x}`, or the `{x = e}` assign-valued form a destructuring pattern
    // reinterprets as a default.
    fn parse_named_entry(
        self: *Parser,
        is_async: bool,
        is_generator: bool,
        depth: u32,
    ) Error!ast.Expr.Property {
        const key_tok = self.advance();
        const key = try self.literal_property_key(key_tok);
        assert(key_tok.kind != .lbracket); // the computed arm consumed those
        if (self.peek().kind == .lparen) {
            // Method shorthand: the value is an anonymous function expression
            // (enumerable like any literal property, per spec).
            self.has_functions = true;
            return .{ .key = key, .value = try self.parse_method_value(is_async, is_generator) };
        }
        if (is_async or is_generator) return error.UnexpectedToken; // modifiers need a method
        if (self.peek().kind == .colon) {
            _ = self.advance();
            return .{ .key = key, .value = try self.parse_assign(depth + 1) };
        }
        if (key_tok.kind != .ident) return error.UnexpectedToken; // shorthand needs an identifier
        if (self.peek().kind == .assign) {
            // `{x = e}`: only meaningful reinterpreted as a destructuring pattern
            // with a default; parsed as an assign-valued entry so expr_to_pattern
            // reads the default back out.
            _ = self.advance();
            const def = try self.parse_assign(depth + 1);
            return .{ .key = key, .value = try self.mk_assign(key, def) };
        }
        // Shorthand `{x}`: the value is the binding named by the key.
        return .{ .key = key, .value = try self.mk_ident(key) };
    }

    fn literal_property_key(self: *Parser, key_tok: Token) Error![]const u8 {
        assert(key_tok.kind != .lbracket);
        assert(key_tok.kind != .dotdotdot);
        switch (key_tok.kind) {
            .ident, .string, .number => return self.literal_key_name(key_tok),
            else => {
                if (lexer.is_keyword(key_tok.kind)) return key_tok.text;
                self.err_pos = key_tok.pos;
                return error.UnexpectedToken;
            },
        }
    }

    fn literal_key_name(self: *Parser, key_tok: Token) Error![]const u8 {
        assert(key_tok.kind == .ident or key_tok.kind == .string or key_tok.kind == .number);
        if (key_tok.kind == .number) return value_mod.number_to_string(self.arena, key_tok.number);
        return key_tok.text;
    }

    // An accessor entry after its get/set modifier: the key (ident, string,
    // number, or computed), then the method body. The spec's arity (a getter
    // takes none, a setter exactly one) is enforced at parse.
    fn parse_accessor_entry(
        self: *Parser,
        kind: ast.Expr.Property.Kind,
        depth: u32,
    ) Error!ast.Expr.Property {
        assert(kind == .get or kind == .set);
        self.has_functions = true;
        var computed: ?*ast.Expr = null;
        var key: []const u8 = "";
        if (self.peek().kind == .lbracket) {
            _ = self.advance();
            computed = try self.parse_expr(depth + 1);
            _ = try self.expect(.rbracket);
        } else {
            const key_tok = self.advance();
            key = try self.literal_property_key(key_tok);
        }
        const m = try self.parse_method_value(false, false);
        const arity = m.func.params.len;
        if (kind == .get and arity != 0) return error.UnexpectedToken;
        if (kind == .set and arity != 1) return error.UnexpectedToken;
        try self.name_accessor(m, kind == .get, computed, key);
        return .{ .key = key, .value = m, .kind = kind, .computed = computed };
    }

    // A getter's or setter's `name`: "get k" / "set k" for a plain key (a computed or private key
    // leaves it unnamed).
    fn name_accessor(self: *Parser, m: *ast.Expr, is_get: bool, computed: ?*ast.Expr, key: []const u8) Error!void {
        if (computed != null or (key.len > 0 and key[0] == 0) or m.* != .func) return;
        const name = try std.fmt.allocPrint(self.arena, "{s} {s}", .{ if (is_get) "get" else "set", key });
        @constCast(m.func).inferred_name = name;
    }

    // The function value of a method-shorthand entry: `(params) { body }` with
    // the modifiers already consumed; anonymous (a method binds no self-name).
    fn parse_method_value(self: *Parser, is_async: bool, is_generator: bool) Error!*ast.Expr {
        return self.parse_method_value_super(is_async, is_generator, false);
    }

    // A method's body may read super.x; `may_call_super` (a derived class's constructor) lets it
    // call super() too.
    fn parse_method_value_super(self: *Parser, is_async: bool, is_generator: bool, may_call_super: bool) Error!*ast.Expr {
        // An async body may await, even inside a field initializer.
        const await_save = self.await_banned;
        if (is_async) self.await_banned = false;
        defer self.await_banned = await_save;
        const yield_ban_save = self.yield_banned;
        self.yield_banned = false; // a function's own body is never a generator's parameter list
        defer self.yield_banned = yield_ban_save;
        const prop_save = self.super_prop_ok;
        const call_save = self.super_call_ok;
        self.super_prop_ok = true;
        self.super_call_ok = may_call_super;
        defer {
            self.super_prop_ok = prop_save;
            self.super_call_ok = call_save;
        }
        _ = try self.expect(.lparen);
        // A method has its own `arguments`, even inside a field initializer.
        const field_init_save = self.field_init_depth;
        self.field_init_depth = 0;
        defer self.field_init_depth = field_init_save;
        var prologue: std.ArrayList(ast.Stmt) = .empty;
        const params = try self.parse_params(&prologue, "arguments", is_generator, is_async);
        const length = self.params_length;
        const param_start = self.params_start;
        const block = try self.parse_block();
        try self.check_non_simple_params(params, prologue.items, block.block.stmts);
        const body = try self.prepend_prologue(prologue, block.block.stmts);
        const func = try self.arena.create(ast.Expr.Func);
        func.* = .{
            .params = params,
            .body = body,
            .length = length,
            .param_start = if (prologue.items.len > 0) param_start else &.{},
            .name = null,
            .is_generator = is_generator,
            .is_async = is_async,
            .param_exprs = prologue.items.len > 0,
            .prologue_len = @intCast(prologue.items.len),
        };
        return self.new_expr(.{ .func = func });
    }

    fn peek_at_kind(self: *const Parser, ahead: u32) TokenKind {
        if (self.pos + ahead >= self.tokens.len) return .eof;
        return self.tokens[self.pos + ahead].kind;
    }

    // Decides whether a `(` opens an arrow parameter list or a grouped
    // expression by scanning ahead, without consuming, for `(idents) =>`.
    fn arrow_ahead(self: *const Parser) bool {
        // Just past a `(`: scan to its matching `)` (parameters may hold defaults and patterns,
        // with their own brackets); only an arrow's parameter list is followed by `=>`.
        var p = self.pos;
        var nest: u32 = 0;
        while (p < self.tokens.len) : (p += 1) {
            switch (self.tokens[p].kind) {
                .lparen, .lbracket, .lbrace => nest += 1,
                .rbracket, .rbrace => {
                    if (nest == 0) return false;
                    nest -= 1;
                },
                .rparen => {
                    if (nest == 0) return p + 1 < self.tokens.len and self.tokens[p + 1].kind == .arrow;
                    nest -= 1;
                },
                .eof => return false,
                else => {},
            }
        }
        return false;
    }

    // Parses a parameter list up to and including the closing `)`. Each parameter occupies one
    // name slot; a pattern parameter (`[a, b]` / `{x}`) takes a synthetic slot and appends its
    // destructuring to `prologue`, and a default (`x = e`) appends a fixup - so `prologue` holds
    // the statements the caller prepends to the function body, in left-to-right order.
    // A rest parameter reads the actual arguments from `rest_source`: `arguments` in a function,
    // an arrow's hidden own slot (ast.Expr.Arrow.arrow_args_name).
    // `in_generator`/`in_async`: the list belongs to a generator (no yield in it) or an async
    // function or arrow (no await in it).
    fn parse_params(
        self: *Parser,
        prologue: *std.ArrayList(ast.Stmt),
        rest_source: []const u8,
        in_generator: bool,
        in_async: bool,
    ) Error![]const []const u8 {
        const yield_save = self.yield_banned;
        const await_save = self.await_banned;
        self.yield_banned = in_generator;
        if (in_async) self.await_banned = true;
        defer {
            self.yield_banned = yield_save;
            self.await_banned = await_save;
        }
        var params: std.ArrayList([]const u8) = .empty;
        // ExpectedArgumentCount: the parameters before the first default or the rest.
        var length: ?u32 = null;
        var has_rest = false;
        var starts: std.ArrayList(u32) = .empty;
        defer {
            self.params_length = length;
            self.params_rest = has_rest;
            self.params_start = starts.items;
        }
        if (self.peek().kind != .rparen) {
            while (true) {
                if (params.items.len >= limits.call_args_max) return error.TooManyArgs;
                if (self.peek().kind == .dotdotdot) {
                    if (length == null) length = @intCast(params.items.len);
                    has_rest = true;
                    try self.parse_rest_param(&params, prologue, rest_source);
                    break; // rest is the last parameter; a trailing comma is an error
                }
                const before: u32 = @intCast(params.items.len);
                try starts.append(self.arena, @intCast(prologue.items.len));
                if (try self.parse_one_param(&params, prologue) and length == null) length = before;
                if (self.peek().kind != .comma) break;
                _ = self.advance();
                if (self.peek().kind == .rparen) break;
            }
        }
        _ = try self.expect(.rparen);
        return params.items;
    }

    // `...rest`: binds the tail of the ACTUAL arguments as a fresh array. Desugars
    // to a prologue `var rest = <arguments[start..]>` - referencing `arguments`
    // also makes the compiler materialize the frame's arguments object.
    fn parse_rest_param(
        self: *Parser,
        params: *std.ArrayList([]const u8),
        prologue: *std.ArrayList(ast.Stmt),
        source: []const u8,
    ) Error!void {
        assert(self.peek().kind == .dotdotdot);
        _ = self.advance();
        // `...[a, b]` / `...{ length }`: the rest array binds a synthetic name the pattern then
        // destructures.
        const pattern: ?*const ast.Pattern = if (self.peek().kind == .lbracket or self.peek().kind == .lbrace)
            try self.parse_pattern(0)
        else
            null;
        const name = if (pattern != null) try self.synth_name() else (try self.expect(.ident)).text;
        const ar = try self.arena.create(ast.Expr.ArrayRest);
        ar.* = .{
            .source = try self.mk_ident(source),
            .start = @intCast(params.items.len),
        };
        try prologue.append(self.arena, .{ .var_decl = .{
            .name = name,
            .value = try self.new_expr(.{ .args_rest = ar }),
            .is_synthetic = pattern != null,
        } });
        if (pattern) |pat| {
            try self.desugar_pattern(prologue, .{ .declare = .{
                .is_const = false,
                .is_var = true,
            } }, pat, try self.mk_ident(name), 0);
        }
    }

    // Returns whether the parameter has a default.
    fn parse_one_param(
        self: *Parser,
        params: *std.ArrayList([]const u8),
        prologue: *std.ArrayList(ast.Stmt),
    ) Error!bool {
        if (self.peek().kind == .lbracket or self.peek().kind == .lbrace) {
            // A pattern parameter: the synthetic slot holds the raw argument; the body prologue
            // destructures it (after a default fixup when the parameter has one).
            const pattern = try self.parse_pattern(0);
            const synth = try self.synth_name();
            try params.append(self.arena, synth);
            const has_default = self.peek().kind == .assign;
            if (has_default) {
                _ = self.advance();
                const def = try self.parse_expr(0);
                try prologue.append(self.arena, try self.mk_param_default(synth, def));
            }
            const synth_ref = try self.mk_ident(synth);
            try self.desugar_pattern(prologue, .{ .declare = .{
                .is_const = false,
                .is_var = true,
            } }, pattern, synth_ref, 0);
            return has_default;
        }
        const name = (try self.expect(.ident)).text;
        try params.append(self.arena, name);
        if (self.peek().kind != .assign) return false;
        _ = self.advance();
        const def = try self.parse_expr(0);
        try prologue.append(self.arena, try self.mk_param_default(name, def));
        return true;
    }

    // `name = (name === undefined ? def : name)` - a default-parameter fixup statement, run at
    // the top of the body so a later parameter's default sees the earlier ones already set.
    fn mk_param_default(self: *Parser, name: []const u8, def: *ast.Expr) Error!ast.Stmt {
        const cur = try self.mk_ident(name);
        self.name_anonymous(def, name);
        const fixed = try self.mk_default(cur, def);
        return .{ .expr = try self.mk_assign(name, fixed) };
    }

    fn parse_arrow(self: *Parser, depth: u32, is_async: bool) Error!*ast.Expr {
        // An async body may await, even inside a field initializer.
        const await_save = self.await_banned;
        if (is_async) self.await_banned = false;
        defer self.await_banned = await_save;
        const yield_ban_save = self.yield_banned;
        self.yield_banned = false; // a function's own body is never a generator's parameter list
        defer self.yield_banned = yield_ban_save;
        self.has_functions = true;
        var prologue: std.ArrayList(ast.Stmt) = .empty;
        const params = try self.parse_params(&prologue, ast.Expr.Arrow.arrow_args_name, false, is_async);
        const length = self.params_length;
        const has_rest = self.params_rest;
        const param_start = self.params_start;
        _ = try self.expect(.arrow);
        const arrow = try self.arena.create(ast.Expr.Arrow);
        if (self.peek().kind == .lbrace) {
            const blk = try self.parse_block();
            try self.check_arrow_params(params, blk.block.stmts, is_async);
            try self.check_non_simple_params(params, prologue.items, blk.block.stmts);
            const body = try self.prepend_prologue(prologue, blk.block.stmts);
            arrow.* = .{ .params = params, .body = .{ .block = body }, .is_async = is_async, .param_exprs = prologue.items.len > 0, .prologue_len = @intCast(prologue.items.len), .has_rest = has_rest, .length = length, .param_start = param_start };
        } else {
            try self.check_arrow_params(params, &.{}, is_async);
            try self.check_non_simple_params(params, prologue.items, &.{});
            const value = try self.parse_expr(depth + 1);
            if (prologue.items.len == 0) {
                arrow.* = .{ .params = params, .body = .{ .expr = value }, .is_async = is_async, .length = length };
            } else {
                // Defaults or patterns: the expression body becomes `{ prologue; return value; }`.
                const ret = [_]ast.Stmt{.{ .return_ = value }};
                const body = try self.prepend_prologue(prologue, &ret);
                arrow.* = .{ .params = params, .body = .{ .block = body }, .is_async = is_async, .param_exprs = true, .prologue_len = @intCast(prologue.items.len), .has_rest = has_rest, .length = length, .param_start = param_start };
            }
        }
        return self.new_expr(.{ .arrow = arrow });
    }

    // An arrow's early errors on its parameters: a name given twice, or one its body declares
    // again with let/const; an async arrow's parameter may not be named arguments, eval or await.
    fn check_arrow_params(self: *Parser, params: []const []const u8, body: []const ast.Stmt, is_async: bool) Error!void {
        for (params, 0..) |p, i| {
            if (p.len > 0 and p[0] == ' ') continue; // a pattern parameter's synthetic slot
            for (params[0..i]) |q| if (std.mem.eql(u8, p, q)) return self.early_error();
            // `await` is no binding in an async arrow's parameters. (`arguments` and `eval` are
            // refused only in strict code, which this parser does not track.)
            if (is_async and std.mem.eql(u8, p, "await")) return self.early_error();
            for (body) |st| switch (st) {
                .var_decl => |d| if (!d.is_var and !d.is_synthetic and std.mem.eql(u8, d.name, p))
                    return self.early_error(),
                else => {},
            };
        }
    }

    // An early error at the token about to be read.
    fn early_error_here(self: *Parser) Error {
        self.err_pos = self.peek().pos;
        return error.UnexpectedToken;
    }

    // With non-simple parameters (a default, pattern or rest - a non-empty prologue): every name
    // the list binds must be unique, the pattern and rest names (the prologue's declarations)
    // included, and the body may not open with a "use strict" directive.
    fn check_non_simple_params(
        self: *Parser,
        params: []const []const u8,
        prologue: []const ast.Stmt,
        body: []const ast.Stmt,
    ) Error!void {
        if (prologue.len == 0) return;
        var names: std.ArrayList([]const u8) = .empty;
        for (params) |p| if (p.len > 0 and p[0] != ' ') try names.append(self.arena, p);
        try collect_decl_names(self.arena, prologue, &names, 0);
        for (names.items, 0..) |n, i| for (names.items[0..i]) |m| {
            if (std.mem.eql(u8, n, m)) return self.early_error();
        };
        for (body) |st| switch (st) {
            .expr => |e| switch (e.*) {
                .string => |text| if (std.mem.eql(u8, text, "use strict")) return self.early_error() else continue,
                else => break,
            },
            else => break,
        };
    }

    fn collect_decl_names(arena: std.mem.Allocator, stmts: []const ast.Stmt, out: *std.ArrayList([]const u8), d: u32) Error!void {
        if (d >= limits.parse_depth_max) return error.NestingTooDeep;
        for (stmts) |st| switch (st) {
            .var_decl => |decl| if (!decl.is_synthetic and (decl.name.len == 0 or decl.name[0] != ' ')) {
                try out.append(arena, decl.name);
            },
            .block => |b| if (!b.scoped) try collect_decl_names(arena, b.stmts, out, d + 1),
            else => {},
        };
    }

    fn early_error(self: *Parser) Error {
        self.err_pos = self.tokens[if (self.pos > 0) self.pos - 1 else 0].pos;
        return error.UnexpectedToken;
    }

    // A parenless single-parameter arrow: `x => body`, the form `arrow_ahead`/`parse_arrow`
    // (which require the `(params)` list) do not cover. The lone identifier was already
    // consumed by parse_primary; the caller has confirmed `=>` is the next token. A single
    // identifier admits no default or pattern, so there is no body prologue to prepend.
    fn parse_parenless_arrow(self: *Parser, name: []const u8, depth: u32, is_async: bool) Error!*ast.Expr {
        // An async body may await, even inside a field initializer.
        const await_save = self.await_banned;
        if (is_async) self.await_banned = false;
        defer self.await_banned = await_save;
        const yield_ban_save = self.yield_banned;
        self.yield_banned = false; // a function's own body is never a generator's parameter list
        defer self.yield_banned = yield_ban_save;
        assert(self.peek().kind == .arrow);
        self.has_functions = true;
        const params = try self.arena.alloc([]const u8, 1);
        params[0] = name;
        _ = try self.expect(.arrow);
        const arrow = try self.arena.create(ast.Expr.Arrow);
        if (self.peek().kind == .lbrace) {
            const blk = try self.parse_block();
            try self.check_arrow_params(params, blk.block.stmts, is_async);
            arrow.* = .{ .params = params, .body = .{ .block = blk.block.stmts }, .is_async = is_async };
        } else {
            try self.check_arrow_params(params, &.{}, is_async);
            arrow.* = .{ .params = params, .body = .{ .expr = try self.parse_expr(depth + 1) }, .is_async = is_async };
        }
        assert(arrow.params.len == 1);
        return self.new_expr(.{ .arrow = arrow });
    }

    fn parse_return(self: *Parser) Error!ast.Stmt {
        _ = self.advance();
        // A bare `return`, or one before `}` / `;` / EOF, returns undefined.
        var value: ?*ast.Expr = null;
        const k = self.peek().kind;
        if (k != .semicolon and k != .rbrace and k != .eof) value = try self.parse_expr(0);
        _ = self.eat_semicolon();
        return .{ .return_ = value };
    }

    // `throw expr ;`. The subset tracks no newlines, so (unlike real JS, which forbids a
    // newline after `throw`) an expression is always required - the prologue always supplies one.
    fn parse_throw(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // throw
        const e = try self.parse_expr(0);
        _ = self.eat_semicolon();
        return .{ .throw_ = e };
    }

    // `try {block} [catch [(binding)] {block}] [finally {block}]`. At least one of catch /
    // finally must be present.
    fn parse_try(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // try
        const block = (try self.parse_block()).block.stmts;
        var catch_binding: ?[]const u8 = null;
        var catch_block: ?[]const ast.Stmt = null;
        var finally_block: ?[]const ast.Stmt = null;
        if (self.peek().kind == .kw_catch) {
            _ = self.advance();
            if (self.peek().kind == .lparen) {
                _ = self.advance();
                catch_binding = (try self.expect(.ident)).text;
                _ = try self.expect(.rparen);
            }
            catch_block = (try self.parse_block()).block.stmts;
        }
        if (self.peek().kind == .kw_finally) {
            _ = self.advance();
            finally_block = (try self.parse_block()).block.stmts;
        }
        if (catch_block == null and finally_block == null) return error.UnexpectedToken;
        const node = try self.arena.create(ast.Stmt.Try);
        node.* = .{
            .block = block,
            .catch_binding = catch_binding,
            .catch_block = catch_block,
            .finally_block = finally_block,
        };
        return .{ .try_ = node };
    }

    // `switch (disc) { case e: stmts... default: stmts... }`. Each clause collects statements
    // until the next case/default/`}`; a single default is allowed, a second is rejected.
    fn parse_switch(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // switch
        _ = try self.expect(.lparen);
        const disc = try self.parse_expr(0);
        _ = try self.expect(.rparen);
        _ = try self.expect(.lbrace);
        var cases: std.ArrayList(ast.Stmt.Case) = .empty;
        var default_index: ?u32 = null;
        while (self.peek().kind != .rbrace and self.peek().kind != .eof) {
            if (cases.items.len >= limits.switch_case_max) return error.TooManyNodes;
            var test_: ?*ast.Expr = null;
            if (self.peek().kind == .kw_case) {
                _ = self.advance();
                test_ = try self.parse_expr(0);
            } else if (self.peek().kind == .kw_default) {
                _ = self.advance();
                if (default_index != null) return error.UnexpectedToken; // one default per switch
                default_index = @intCast(cases.items.len);
            } else {
                return error.UnexpectedToken;
            }
            _ = try self.expect(.colon);
            var body: std.ArrayList(ast.Stmt) = .empty;
            while (true) {
                const k = self.peek().kind;
                if (k == .kw_case or k == .kw_default or k == .rbrace or k == .eof) break;
                try body.append(self.arena, try self.parse_stmt());
            }
            try cases.append(self.arena, .{ .test_ = test_, .body = body.items });
        }
        _ = try self.expect(.rbrace);
        // The cases share one scope.
        const lists = try self.arena.alloc([]const ast.Stmt, cases.items.len);
        for (cases.items, lists) |c, *l| l.* = c.body;
        try self.check_lexical_var(lists);
        return .{ .switch_ = .{
            .disc = disc,
            .cases = cases.items,
            .default_index = default_index,
        } };
    }

    // `break [label] ;` - exits the nearest enclosing loop/switch, or the named target.
    fn parse_break(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // break
        const label = if (!self.peek().line_before and self.peek().kind == .ident)
            self.advance().text
        else
            null;
        _ = self.eat_semicolon();
        return .{ .break_ = label };
    }

    // `continue [label] ;` - jumps to the nearest enclosing loop's continue target, or named loop.
    fn parse_continue(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // continue
        const label = if (!self.peek().line_before and self.peek().kind == .ident)
            self.advance().text
        else
            null;
        _ = self.eat_semicolon();
        return .{ .continue_ = label };
    }

    // Parses the tail of a `function` form once the `function` keyword is consumed and
    // `is_async` is known: an optional `*` (generator), an optional name, `(params)`, and
    // `{block}`. A named function expression's name binds only inside its own body (the
    // compiler's self-recursion binding); a declaration's name is hoisted by the caller.
    fn parse_func_tail(self: *Parser, is_async: bool) Error!*ast.Expr.Func {
        // An async body may await, even inside a field initializer.
        const await_save = self.await_banned;
        if (is_async) self.await_banned = false;
        defer self.await_banned = await_save;
        const yield_ban_save = self.yield_banned;
        self.yield_banned = false; // a function's own body is never a generator's parameter list
        defer self.yield_banned = yield_ban_save;
        const is_generator = self.peek().kind == .star;
        if (is_generator) _ = self.advance();
        var name: ?[]const u8 = null;
        if (self.peek().kind == .ident) name = self.advance().text;
        _ = try self.expect(.lparen);
        // A function has its own `arguments`, even inside a field initializer, and no super.
        const field_init_save = self.field_init_depth;
        self.field_init_depth = 0;
        defer self.field_init_depth = field_init_save;
        const prop_save = self.super_prop_ok;
        const call_save = self.super_call_ok;
        self.super_prop_ok = false;
        self.super_call_ok = false;
        defer {
            self.super_prop_ok = prop_save;
            self.super_call_ok = call_save;
        }
        var prologue: std.ArrayList(ast.Stmt) = .empty;
        const params = try self.parse_params(&prologue, "arguments", is_generator, is_async);
        const length = self.params_length;
        const param_start = self.params_start;
        const block = try self.parse_block();
        try self.check_non_simple_params(params, prologue.items, block.block.stmts);
        const body = try self.prepend_prologue(prologue, block.block.stmts);
        const func = try self.arena.create(ast.Expr.Func);
        func.* = .{
            .params = params,
            .body = body,
            .length = length,
            .param_start = if (prologue.items.len > 0) param_start else &.{},
            .name = name,
            .is_generator = is_generator,
            .is_async = is_async,
            .param_exprs = prologue.items.len > 0,
            .prologue_len = @intCast(prologue.items.len),
        };
        return func;
    }

    // A `function` expression: `function [*] [name] (params) { body }`. The `function`
    // keyword was already consumed by parse_primary.
    fn parse_function_expr(self: *Parser) Error!*ast.Expr {
        self.has_functions = true;
        const func = try self.parse_func_tail(false);
        return self.new_expr(.{ .func = func });
    }

    // An `async function` expression. The `async` keyword was already consumed by
    // parse_primary; `function` follows.
    // After `async`: an async function expression, or an async arrow - `async (params) => body`
    // or `async x => body`.
    fn parse_async_expr(self: *Parser, depth: u32) Error!*ast.Expr {
        // `async` and an arrow's parameters may not be split by a line break.
        const split = self.peek().line_before;
        switch (self.peek().kind) {
            .kw_function => return self.parse_async_function_expr(),
            .lparen => if (!split) {
                _ = self.advance();
                if (!self.arrow_ahead()) return error.UnexpectedToken;
                return self.parse_arrow(depth, true);
            },
            .ident => if (!split and self.peek_at_kind(1) == .arrow) {
                const name = self.advance().text;
                return self.parse_parenless_arrow(name, depth, true);
            },
            else => {},
        }
        self.err_pos = self.peek().pos;
        return error.UnexpectedToken;
    }

    fn parse_async_function_expr(self: *Parser) Error!*ast.Expr {
        self.has_functions = true;
        _ = try self.expect(.kw_function);
        const func = try self.parse_func_tail(true);
        return self.new_expr(.{ .func = func });
    }

    fn parse_super_expr(self: *Parser) Error!*ast.Expr {
        assert(self.pos > 0);
        assert(self.tokens[self.pos - 1].kind == .kw_super);
        // `super` outside a method (or super() outside a derived constructor) is an early error.
        const allowed = if (self.peek().kind == .lparen) self.super_call_ok else self.super_prop_ok;
        if (!allowed) {
            self.err_pos = self.tokens[self.pos - 1].pos;
            return error.UnexpectedToken;
        }
        if (self.peek().kind == .dot) {
            _ = self.advance();
            const name = try self.expect_member_name();
            const sg = try self.new_expr(.{ .super_member = name });
            if (self.peek().kind != .lparen) return sg;
            const args = try self.parse_arg_list(0);
            var call_args: std.ArrayList(*ast.Expr) = .empty;
            try call_args.append(self.arena, try self.new_expr(.this_));
            try call_args.appendSlice(self.arena, args);
            const callee = try self.mk_member(sg, "call");
            return self.new_expr(.{ .call = .{ .callee = callee, .args = call_args.items } });
        }
        if (self.peek().kind != .lparen) return error.UnexpectedToken;
        const args = try self.parse_arg_list(0);
        return self.new_expr(.{ .super_call = args });
    }

    fn parse_group_or_arrow_expr(self: *Parser, depth: u32) Error!*ast.Expr {
        assert(self.pos > 0);
        assert(self.tokens[self.pos - 1].kind == .lparen);
        if (self.arrow_ahead()) return try self.parse_arrow(depth, false);
        const inner = try self.parse_sequence(depth + 1);
        _ = try self.expect(.rparen);
        switch (inner.*) {
            .binary => |b| if (b.op == .or_ or b.op == .and_ or b.op == .nullish) {
                try self.paren_logicals.append(self.arena, inner);
            },
            .array, .object => try self.paren_literals.append(self.arena, inner),
            .assign => try self.paren_assigns.append(self.arena, inner),
            else => {},
        }
        return inner;
    }

    // A function DECLARATION statement: `[async] function [*] name (params) { body }`.
    // Nothing is consumed yet. Always named (function_decl_ahead checked), and hoisted by
    // the compiler to the enclosing scope.
    fn parse_fn_decl(self: *Parser, is_async: bool) Error!ast.Stmt {
        self.has_functions = true;
        if (is_async) _ = try self.expect(.kw_async);
        _ = try self.expect(.kw_function);
        const func = try self.parse_func_tail(is_async);
        assert(func.name != null); // function_decl_ahead guaranteed a name follows
        return .{ .fn_decl = func };
    }

    // At statement position, is this a NAMED function declaration? `function [*] name`
    // or `async function [*] name`. An anonymous `function`/`function*` (no name) is an
    // expression statement, not a declaration. The token stream is eof-terminated and each
    // matched token is non-eof, so the lookahead never indexes past the end.
    fn function_decl_ahead(self: *const Parser) bool {
        assert(self.pos < self.tokens.len);
        assert(self.tokens[self.tokens.len - 1].kind == .eof); // the terminator the walk stops on
        var p = self.pos;
        if (self.tokens[p].kind == .kw_async) {
            p += 1; // safe: kw_async is non-eof, so at least the eof terminator follows
            if (self.tokens[p].kind != .kw_function) return false;
        }
        if (self.tokens[p].kind != .kw_function) return false;
        p += 1; // safe: kw_function is non-eof
        if (self.tokens[p].kind == .star) p += 1; // safe: star is non-eof
        return self.tokens[p].kind == .ident;
    }

    fn parse_primary(self: *Parser, depth: u32) Error!*ast.Expr {
        const token = self.advance();
        return switch (token.kind) {
            .number => self.new_expr(.{ .number = token.number }),
            .string => self.new_expr(.{ .string = token.text }),
            // A substitution-free template is just its cooked chunk.
            .template_full => self.new_expr(.{ .string = token.text }),
            .template_head => self.parse_template(token, depth),
            .regex => try self.parse_regex_literal(token),
            .kw_true => self.new_expr(.{ .boolean = true }),
            .kw_false => self.new_expr(.{ .boolean = false }),
            .kw_null => self.new_expr(.null_),
            .kw_undefined => self.new_expr(.undefined_),
            .kw_this => self.new_expr(.this_),
            .kw_class => blk: {
                const cls = try self.parse_class_tail(depth + 1);
                break :blk self.lower_class_expr(cls);
            },
            .kw_super => self.parse_super_expr(),
            // A bare private name is legal only as `#x in obj` - the brand
            // test, parsed here whole so it runs the brand rule (an `in` on
            // the raw hidden key would answer true for a prototype-sharer).
            .private_name => blk: {
                const key = try self.private_key(token.text);
                if (self.peek().kind != .kw_in) return error.UnexpectedToken;
                _ = self.advance();
                const obj = try self.parse_binary(depth, 8); // one tighter than `in`
                break :blk self.new_expr(
                    .{ .private_has = .{ .object = obj, .name = key } },
                );
            },
            .ident => blk: {
                if (self.field_init_depth > 0 and std.mem.eql(u8, token.text, "arguments")) {
                    self.err_pos = token.pos;
                    break :blk error.ArgumentsInClassField;
                }
                break :blk if (self.peek().kind == .arrow)
                    try self.parse_parenless_arrow(token.text, depth, false)
                else
                    self.new_expr(.{ .ident = token.text });
            },
            .kw_import => blk: {
                assert(token.text.len == "import".len);
                assert(self.pos < self.tokens.len);
                self.err_pos = token.pos;
                if (self.peek().kind == .lparen) return error.DynamicImportUnsupported;
                if (self.peek().kind == .dot) {
                    _ = self.advance();
                    const name = try self.expect(.ident);
                    if (std.mem.eql(u8, name.text, "meta")) return error.ImportMetaUnsupported;
                }
                break :blk error.UnexpectedToken;
            },
            .kw_function => self.parse_function_expr(),
            .kw_async => self.parse_async_expr(depth),
            .lbracket => self.parse_array(depth),
            .lbrace => self.parse_object(depth),
            .lparen => self.parse_group_or_arrow_expr(depth),
            // EOF where a value was expected is incomplete input, not a bad token.
            // `token` is the offender just read; record its start for WHERE (advance
            // moves the cursor past it, except on the trailing eof where it stays).
            else => blk: {
                self.err_pos = token.pos;
                break :blk if (token.kind == .eof) error.UnexpectedEof else error.UnexpectedToken;
            },
        };
    }

    // `a${e1}b${e2}c`: cooked chunks around full-Expression substitutions. The head
    // chunk arrived as `head`; the lexer emits a middle/tail chunk at each balanced
    // `}`, so the loop alternates expression -> chunk until the tail closes.
    fn parse_template(self: *Parser, head: Token, depth: u32) Error!*ast.Expr {
        assert(head.kind == .template_head);
        if (depth >= limits.parse_depth_max) return error.NestingTooDeep;
        var strings: std.ArrayList([]const u8) = .empty;
        var exprs: std.ArrayList(*ast.Expr) = .empty;
        try strings.append(self.arena, head.text);
        while (true) {
            try exprs.append(self.arena, try self.parse_sequence(depth + 1));
            const chunk = self.advance();
            try strings.append(self.arena, chunk.text);
            if (chunk.kind == .template_tail) break;
            if (chunk.kind != .template_middle) return error.UnexpectedToken;
        }
        assert(strings.items.len == exprs.items.len + 1);
        const t = try self.arena.create(ast.Expr.Template);
        t.* = .{ .strings = strings.items, .exprs = exprs.items };
        return self.new_expr(.{ .template = t });
    }

    fn parse_regex_literal(self: *Parser, token: Token) Error!*ast.Expr {
        assert(token.kind == .regex);
        const callee = try self.new_expr(.{ .ident = regexp_literal_global });
        const pattern = try self.new_expr(.{ .string = token.text });
        const flags = try self.new_expr(.{ .string = token.regex_flags() });
        const args = try self.arena.alloc(*ast.Expr, 2);
        args[0] = pattern;
        args[1] = flags;
        return self.new_expr(.{ .call = .{ .callee = callee, .args = args } });
    }
};

pub fn parse(arena: std.mem.Allocator, tokens: []const Token) Error![]ast.Stmt {
    var diag: lexer.Diagnostic = .{};
    return parse_diag(arena, tokens, &diag);
}

/// As `parse`, but records the offending token's source offset into `diag` for a
/// positioned error message; `diag` is untouched on success.
pub fn parse_diag(
    arena: std.mem.Allocator,
    tokens: []const Token,
    diag: *lexer.Diagnostic,
) Error![]ast.Stmt {
    var parser = Parser{ .tokens = tokens, .arena = arena };
    return parse_with(&parser, arena, tokens, diag);
}

pub fn parse_module_diag(
    arena: std.mem.Allocator,
    tokens: []const Token,
    diag: *lexer.Diagnostic,
) Error![]ast.Stmt {
    var parser = Parser{ .tokens = tokens, .arena = arena, .goal = .module };
    return parse_with(&parser, arena, tokens, diag);
}

fn parse_with(
    parser: *Parser,
    arena: std.mem.Allocator,
    tokens: []const Token,
    diag: *lexer.Diagnostic,
) Error![]ast.Stmt {
    assert(tokens.len > 0);
    assert(tokens[tokens.len - 1].kind == .eof);
    var stmts: std.ArrayList(ast.Stmt) = .empty;
    const stmt_cap = @min(@as(u32, @intCast(tokens.len)) / 4 + 4, limits.ast_node_max);
    try stmts.ensureTotalCapacityPrecise(arena, stmt_cap);
    while (parser.peek().kind != .eof) {
        const stmt = parser.parse_stmt() catch |err| {
            // parse_primary records err_pos when it has already advanced past the
            // bad token; every other site leaves the cursor on it, so peek() is it.
            diag.pos = parser.err_pos orelse parser.peek().pos;
            return err;
        };
        try stmts.append(arena, stmt);
    }
    parser.check_lexical_var(&.{stmts.items}) catch |err| {
        diag.pos = parser.err_pos orelse parser.peek().pos;
        return err;
    };
    diag.has_functions = parser.has_functions;
    return stmts.items;
}

test "parse module: import forms take their AST shapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const src =
        "import 'bare'; import d from 'def'; import * as ns from 'star';" ++
        "import { a, default as dflt, b as c, } from 'named';" ++
        "import both, { x as y } from 'combo'; import main, * as all from 'all';";
    var diag: lexer.Diagnostic = .{};
    const program = try parse_module_diag(a, try lexer.tokenize(a, src), &diag);
    try std.testing.expectEqual(@as(usize, 6), program.len);
    try std.testing.expect(program[0] == .import_decl);
    try std.testing.expectEqualStrings("bare", program[0].import_decl.specifier);
    try std.testing.expect(program[0].import_decl.default_name == null);
    try std.testing.expectEqual(@as(usize, 0), program[0].import_decl.named.len);
    try std.testing.expectEqualStrings("d", program[1].import_decl.default_name.?);
    try std.testing.expectEqualStrings("def", program[1].import_decl.specifier);
    try std.testing.expectEqualStrings("ns", program[2].import_decl.namespace_name.?);
    try std.testing.expectEqualStrings("star", program[2].import_decl.specifier);
    try std.testing.expectEqual(@as(usize, 3), program[3].import_decl.named.len);
    try std.testing.expectEqualStrings("default", program[3].import_decl.named[1].export_name);
    try std.testing.expectEqualStrings("dflt", program[3].import_decl.named[1].local_name);
    try std.testing.expectEqualStrings("both", program[4].import_decl.default_name.?);
    try std.testing.expectEqualStrings("y", program[4].import_decl.named[0].local_name);
    try std.testing.expectEqualStrings("main", program[5].import_decl.default_name.?);
    try std.testing.expectEqualStrings("all", program[5].import_decl.namespace_name.?);
}

test "parse module: empty named import is a valid side-effect request" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    const program = try parse_module_diag(a, try lexer.tokenize(a, "import {} from 'x'"), &diag);
    try std.testing.expectEqual(@as(usize, 1), program.len);
    try std.testing.expect(program[0] == .import_decl);
    try std.testing.expectEqualStrings("x", program[0].import_decl.specifier);
    try std.testing.expectEqual(@as(usize, 0), program[0].import_decl.named.len);
    try std.testing.expect(program[0].import_decl.default_name == null);
    try std.testing.expect(program[0].import_decl.namespace_name == null);
}

test "parse module: string literal import names are loud unsupported" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.Unimplemented,
        parse_module_diag(a, try lexer.tokenize(a, "import { 'x' as y from 'm'"), &diag),
    );
}

test "parse module: import duplicates reject within one statement" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.DuplicateModuleBinding,
        parse_module_diag(a, try lexer.tokenize(a, "import { a, b as a } from 'x'"), &diag),
    );
    try std.testing.expectError(
        error.DuplicateModuleBinding,
        parse_module_diag(a, try lexer.tokenize(a, "import a, { b as a } from 'x'"), &diag),
    );
    try std.testing.expectError(
        error.DuplicateModuleBinding,
        parse_module_diag(a, try lexer.tokenize(a, "import a, * as a from 'x'"), &diag),
    );
}

test "parse module: import nesting and goal reject" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.ModuleSyntaxNested,
        parse_module_diag(a, try lexer.tokenize(a, "{ import 'x'; }"), &diag),
    );
    try std.testing.expectError(
        error.ModuleOnlySyntax,
        parse_diag(a, try lexer.tokenize(a, "import 'x'"), &diag),
    );
}

test "parse module: incomplete import forms ask for more input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.UnexpectedEof,
        parse_module_diag(a, try lexer.tokenize(a, "import { a"), &diag),
    );
    try std.testing.expectError(
        error.UnexpectedEof,
        parse_module_diag(a, try lexer.tokenize(a, "import"), &diag),
    );
}

test "parse module: export forms take their AST shapes" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const src =
        "export var a = 1; export function f(){} export class C{}" ++
        "export default function df(){} export default 1; export default function(){}" ++
        "export { a as default, b, }; export { default as Button, z as y, } from 'pkg';";
    var diag: lexer.Diagnostic = .{};
    const program = try parse_module_diag(a, try lexer.tokenize(a, src), &diag);
    try std.testing.expectEqual(@as(usize, 8), program.len);
    try std.testing.expect(program[0].export_decl.* == .decl);
    try std.testing.expect(program[0].export_decl.decl.* == .var_decl);
    try std.testing.expectEqualStrings("a", program[0].export_decl.decl.var_decl.name);
    try std.testing.expect(program[1].export_decl.decl.* == .fn_decl);
    try std.testing.expectEqualStrings("f", program[1].export_decl.decl.fn_decl.name.?);
    try std.testing.expect(program[2].export_decl.decl.* == .block);
    try std.testing.expect(program[3].export_decl.* == .default_decl);
    try std.testing.expect(program[3].export_decl.default_decl.* == .fn_decl);
    try std.testing.expectEqualStrings("df", program[3].export_decl.default_decl.fn_decl.name.?);
    try std.testing.expect(program[4].export_decl.* == .default_expr);
    try std.testing.expect(program[4].export_decl.default_expr.* == .number);
    try std.testing.expect(program[5].export_decl.default_expr.* == .func);
    try std.testing.expect(program[5].export_decl.default_expr.func.name == null);
    try std.testing.expectEqual(@as(usize, 2), program[6].export_decl.named.len);
    try std.testing.expectEqualStrings("a", program[6].export_decl.named[0].local_name);
    try std.testing.expectEqualStrings("default", program[6].export_decl.named[0].export_name);
    try std.testing.expectEqualStrings("b", program[6].export_decl.named[1].export_name);
    try std.testing.expectEqualStrings("pkg", program[7].export_decl.named_from.specifier);
    try std.testing.expectEqualStrings(
        "default",
        program[7].export_decl.named_from.names[0].local_name,
    );
    try std.testing.expectEqualStrings(
        "Button",
        program[7].export_decl.named_from.names[0].export_name,
    );
    try std.testing.expectEqualStrings("y", program[7].export_decl.named_from.names[1].export_name);
}

test "parse module: export duplicates reject within one statement" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.DuplicateExport,
        parse_module_diag(a, try lexer.tokenize(a, "export { a, b as a }"), &diag),
    );
    try std.testing.expectError(
        error.DuplicateExport,
        parse_module_diag(a, try lexer.tokenize(a, "export { a as x, b as x } from 'm'"), &diag),
    );
}

test "parse module: string literal export names are loud unsupported" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.Unimplemented,
        parse_module_diag(a, try lexer.tokenize(a, "export { 'x' as y }"), &diag),
    );
    try std.testing.expectError(
        error.Unimplemented,
        parse_module_diag(a, try lexer.tokenize(a, "export { x as 'y' }"), &diag),
    );
}

test "parse module: export nesting and goal reject" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.ModuleSyntaxNested,
        parse_module_diag(a, try lexer.tokenize(a, "{ export var x; }"), &diag),
    );
    try std.testing.expectError(
        error.ModuleOnlySyntax,
        parse_diag(a, try lexer.tokenize(a, "export const a = 1"), &diag),
    );
}

test "parse module: incomplete export forms ask for more input" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var diag: lexer.Diagnostic = .{};
    try std.testing.expectError(
        error.UnexpectedEof,
        parse_module_diag(a, try lexer.tokenize(a, "export { a as"), &diag),
    );
    try std.testing.expectError(
        error.UnexpectedEof,
        parse_module_diag(a, try lexer.tokenize(a, "export default"), &diag),
    );
}

test "parse: || binds looser than +" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try lexer.tokenize(a, "x + y || z");
    const program = try parse(a, tokens);
    try std.testing.expectEqual(@as(usize, 1), program.len);
    const stmt = program[0];
    try std.testing.expect(stmt == .expr);
    const expr = stmt.expr;
    try std.testing.expect(expr.* == .binary);
    try std.testing.expectEqual(ast.Expr.BinaryOp.or_, expr.binary.op);
    try std.testing.expect(expr.binary.left.* == .binary);
    try std.testing.expectEqual(ast.Expr.BinaryOp.add, expr.binary.left.binary.op);
}

test "parse rejects nesting past the depth cap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var source: std.ArrayList(u8) = .empty;
    const depth = limits.parse_depth_max + 5;
    var i: u32 = 0;
    while (i < depth) : (i += 1) try source.append(a, '(');
    try source.append(a, 'x');
    i = 0;
    while (i < depth) : (i += 1) try source.append(a, ')');
    const tokens = try lexer.tokenize(a, source.items);
    try std.testing.expectError(error.NestingTooDeep, parse(a, tokens));
}

test "parse rejects label nesting past the depth cap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var source: std.ArrayList(u8) = .empty;
    const depth = limits.parse_depth_max + 5;
    var i: u32 = 0;
    while (i < depth) : (i += 1) try source.appendSlice(a, "x:");
    try source.appendSlice(a, "0;");
    const tokens = try lexer.tokenize(a, source.items);
    try std.testing.expectError(error.NestingTooDeep, parse(a, tokens));
}

test "parse rejects too many call arguments" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var source: std.ArrayList(u8) = .empty;
    try source.appendSlice(a, "f(");
    var i: u32 = 0;
    while (i <= limits.call_args_max) : (i += 1) try source.appendSlice(a, "1,");
    try source.appendSlice(a, "1)");
    const tokens = try lexer.tokenize(a, source.items);
    try std.testing.expectError(error.TooManyArgs, parse(a, tokens));
}

test "parse array literal and index" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const tokens = try lexer.tokenize(a, "[1, 2][0]");
    const program = try parse(a, tokens);
    const stmt = program[0];
    try std.testing.expect(stmt == .expr);
    const expr = stmt.expr;
    try std.testing.expect(expr.* == .index);
    try std.testing.expect(expr.index.object.* == .array);
    try std.testing.expectEqual(@as(usize, 2), expr.index.object.array.len);
}

test "parse trailing commas in arrays calls and params" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const array = (try parse(a, try lexer.tokenize(a, "[1, 2, ]")))[0].expr;
    try std.testing.expect(array.* == .array);
    try std.testing.expectEqual(@as(usize, 2), array.array.len);

    const call = (try parse(a, try lexer.tokenize(a, "f(a,)(b,)")))[0].expr;
    try std.testing.expect(call.* == .call);
    try std.testing.expectEqual(@as(usize, 1), call.call.args.len);
    try std.testing.expect(call.call.callee.* == .call);
    try std.testing.expectEqual(@as(usize, 1), call.call.callee.call.args.len);

    const new_expr = (try parse(a, try lexer.tokenize(a, "new C(a,)")))[0].expr;
    try std.testing.expect(new_expr.* == .new_);
    try std.testing.expectEqual(@as(usize, 1), new_expr.new_.args.len);

    const fn_decl = (try parse(a, try lexer.tokenize(a, "function f(a,){}")))[0];
    try std.testing.expect(fn_decl == .fn_decl);
    try std.testing.expectEqual(@as(usize, 1), fn_decl.fn_decl.params.len);

    const arrow = (try parse(a, try lexer.tokenize(a, "(a,) => a")))[0].expr;
    try std.testing.expect(arrow.* == .arrow);
    try std.testing.expectEqual(@as(usize, 1), arrow.arrow.params.len);
}

test "parse rejects lone commas in calls and params" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    try std.testing.expectError(error.UnexpectedToken, parse(a, try lexer.tokenize(a, "f(,)")));
    try std.testing.expectError(
        error.UnexpectedToken,
        parse(a, try lexer.tokenize(a, "function f(,){}")),
    );
}

test "parse reserved words as object literal keys only" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const obj = (try parse(
        a,
        try lexer.tokenize(a, "({ return: f, if: 1, typeof: 2, new: 3 })"),
    ))[0].expr;
    try std.testing.expect(obj.* == .object);
    try std.testing.expectEqual(@as(usize, 4), obj.object.len);
    try std.testing.expectEqualStrings("return", obj.object[0].key);
    try std.testing.expectEqualStrings("if", obj.object[1].key);
    try std.testing.expectEqualStrings("typeof", obj.object[2].key);
    try std.testing.expectEqualStrings("new", obj.object[3].key);

    const accessors = (try parse(
        a,
        try lexer.tokenize(a, "({ get if(){ return 5; } })"),
    ))[0].expr;
    try std.testing.expect(accessors.* == .object);
    try std.testing.expectEqual(@as(usize, 1), accessors.object.len);
    try std.testing.expectEqualStrings("if", accessors.object[0].key);
    try std.testing.expect(accessors.object[0].kind == .get);

    try std.testing.expectError(
        error.UnexpectedToken,
        parse(a, try lexer.tokenize(a, "({return})")),
    );
}

test "parse yield without an operand as undefined" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const cases = [_][]const u8{
        "function* g(){ yield; }",
        "function* g(){ if (true) { yield } }",
        "function* g(){ var x = (yield); }",
        "function* g(){ var x = [yield]; }",
        "function* g(){ var x = (yield, 1); }",
        "function* g(){ var x = true ? yield : 1; }",
        "function* g(){ yield\n1; }",
        "function* g(){ yield /*\n*/ 1; }",
    };
    for (cases) |source| {
        const program = try parse(a, try lexer.tokenize(a, source));
        try std.testing.expect(program.len == 1);
        try std.testing.expect(program[0] == .fn_decl);
    }

    const expr = (try parse(a, try lexer.tokenize(a, "function* g(){ yield 1; }")))[0];
    try std.testing.expect(expr == .fn_decl);

    try std.testing.expectError(
        error.UnexpectedToken,
        parse(a, try lexer.tokenize(a, "function* g(){ yield\n* [1]; }")),
    );
    try std.testing.expectError(
        error.UnexpectedToken,
        parse(a, try lexer.tokenize(a, "function* g(){ yield /*\n*/ * [1]; }")),
    );
}

test "parse array literal elisions as undefined elements" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const program = try parse(a, try lexer.tokenize(a, "[, 1, ,]"));
    try std.testing.expectEqual(@as(usize, 1), program.len);
    try std.testing.expect(program[0] == .expr);
    const expr = program[0].expr;
    try std.testing.expect(expr.* == .array);
    try std.testing.expectEqual(@as(usize, 3), expr.array.len);
    try std.testing.expect(expr.array[0].* == .undefined_);
    try std.testing.expect(expr.array[1].* == .number);
    try std.testing.expect(expr.array[2].* == .undefined_);
}

test "parse rejects an array literal past the element cap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var source: std.ArrayList(u8) = .empty;
    try source.append(a, '[');
    var i: u32 = 0;
    while (i <= limits.array_literal_max) : (i += 1) try source.appendSlice(a, "1,");
    try source.append(a, ']');
    const tokens = try lexer.tokenize(a, source.items);
    try std.testing.expectError(error.TooManyElements, parse(a, tokens));
}

test "parse arrow functions and disambiguate from grouping" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    {
        const tokens = try lexer.tokenize(a, "(1 + 2)");
        const program = try parse(a, tokens);
        try std.testing.expect(program[0].expr.* == .binary);
    }
    {
        const tokens = try lexer.tokenize(a, "() => 1");
        const expr = (try parse(a, tokens))[0].expr;
        try std.testing.expect(expr.* == .arrow);
        try std.testing.expectEqual(@as(usize, 0), expr.arrow.params.len);
    }
    {
        const tokens = try lexer.tokenize(a, "(x, y) => x + y");
        const expr = (try parse(a, tokens))[0].expr;
        try std.testing.expect(expr.* == .arrow);
        try std.testing.expectEqual(@as(usize, 2), expr.arrow.params.len);
    }
    {
        // Parenless single-parameter arrow, expression body.
        const tokens = try lexer.tokenize(a, "x => x + 1");
        const expr = (try parse(a, tokens))[0].expr;
        try std.testing.expect(expr.* == .arrow);
        try std.testing.expectEqual(@as(usize, 1), expr.arrow.params.len);
        try std.testing.expect(expr.arrow.body == .expr);
    }
    {
        // Parenless single-parameter arrow, block body.
        const tokens = try lexer.tokenize(a, "x => { return x; }");
        const expr = (try parse(a, tokens))[0].expr;
        try std.testing.expect(expr.* == .arrow);
        try std.testing.expectEqual(@as(usize, 1), expr.arrow.params.len);
        try std.testing.expect(expr.arrow.body == .block);
    }
}

test "parse while, for, and if statements" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const while_program = try parse(a, try lexer.tokenize(a, "while (i < 3) i = i + 1;"));
    try std.testing.expect(while_program[0] == .while_);
    const for_src = "for (var i = 0; i < 3; i = i + 1) x = i;";
    const for_program = try parse(a, try lexer.tokenize(a, for_src));
    try std.testing.expect(for_program[0] == .for_);
    const if_program = try parse(a, try lexer.tokenize(a, "if (x) y = 1; else y = 2;"));
    try std.testing.expect(if_program[0] == .if_);
}

test "parse comma-separated var declarations as a block of var_decls" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // A single binding stays a plain var_decl (the common path).
    const one = (try parse(a, try lexer.tokenize(a, "var a = 1;")))[0];
    try std.testing.expect(one == .var_decl);
    // A comma list becomes a block whose statements are the individual var_decls; the
    // initializer of each stops at the comma.
    const many = (try parse(a, try lexer.tokenize(a, "var a, b = 2, c;")))[0];
    try std.testing.expect(many == .block);
    try std.testing.expectEqual(@as(usize, 3), many.block.stmts.len);
    try std.testing.expect(many.block.stmts[0] == .var_decl);
    try std.testing.expect(many.block.stmts[0].var_decl.value == null);
    try std.testing.expect(many.block.stmts[1].var_decl.value != null);
    try std.testing.expectEqualStrings("c", many.block.stmts[2].var_decl.name);

    const loop_tokens = try lexer.tokenize(a, "for (var i = 0, j = 1; i < 1; i = i + 1) {}");
    const loop = (try parse(a, loop_tokens))[0];
    try std.testing.expect(loop == .for_);
    try std.testing.expect(loop.for_.init != null);
    try std.testing.expect(loop.for_.init.?.* == .block);
    try std.testing.expectEqual(@as(usize, 2), loop.for_.init.?.block.stmts.len);
    try std.testing.expectEqualStrings("i", loop.for_.init.?.block.stmts[0].var_decl.name);
    try std.testing.expect(loop.for_.init.?.block.stmts[0].var_decl.value != null);
    try std.testing.expectEqualStrings("j", loop.for_.init.?.block.stmts[1].var_decl.name);
    try std.testing.expect(loop.for_.init.?.block.stmts[1].var_decl.value != null);
}

test "parse empty statements as empty blocks" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();

    const tokens = try lexer.tokenize(a, "; class C {}; while (false) ;");
    const program = try parse(a, tokens);
    try std.testing.expectEqual(@as(usize, 4), program.len);
    try std.testing.expect(program[0] == .block);
    try std.testing.expectEqual(@as(usize, 0), program[0].block.stmts.len);
    try std.testing.expect(program[1] == .block);
    try std.testing.expect(program[2] == .block);
    try std.testing.expectEqual(@as(usize, 0), program[2].block.stmts.len);
    try std.testing.expect(program[3] == .while_);
    try std.testing.expect(program[3].while_.body.* == .block);
    try std.testing.expectEqual(@as(usize, 0), program[3].while_.body.block.stmts.len);
}

test "parse new, this, and the new-call postfix chain" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    {
        const expr = (try parse(a, try lexer.tokenize(a, "new Test262Error(message)")))[0].expr;
        try std.testing.expect(expr.* == .new_);
        try std.testing.expect(expr.new_.callee.* == .ident);
        try std.testing.expectEqual(@as(usize, 1), expr.new_.args.len);
    }
    {
        // `new C` with no arguments is a new-expression with an empty argument slice.
        const expr = (try parse(a, try lexer.tokenize(a, "new C")))[0].expr;
        try std.testing.expect(expr.* == .new_);
        try std.testing.expectEqual(@as(usize, 0), expr.new_.args.len);
    }
    {
        // `new C().m()` is `((new C()).m)()`: a call whose callee is a member of the new value.
        const expr = (try parse(a, try lexer.tokenize(a, "new C().m()")))[0].expr;
        try std.testing.expect(expr.* == .call);
        try std.testing.expect(expr.call.callee.* == .member);
        try std.testing.expect(expr.call.callee.member.object.* == .new_);
    }
    {
        const expr = (try parse(a, try lexer.tokenize(a, "this")))[0].expr;
        try std.testing.expect(expr.* == .this_);
    }
    {
        const expr = (try parse(a, try lexer.tokenize(a, "new.target")))[0].expr;
        try std.testing.expect(expr.* == .new_target);
    }
    {
        const expr = (try parse(a, try lexer.tokenize(a, "new.target.name")))[0].expr;
        try std.testing.expect(expr.* == .member);
        try std.testing.expect(expr.member.object.* == .new_target);
        try std.testing.expect(std.mem.eql(u8, expr.member.name, "name"));
    }
    try std.testing.expectError(error.UnexpectedToken, parse(a, try lexer.tokenize(a, "new.foo")));
    try std.testing.expectError(error.UnexpectedToken, parse(a, try lexer.tokenize(a, "new.true")));
}

test "parse instanceof at the relational band" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    // Additive binds tighter than instanceof: `a + b instanceof C` is `(a + b) instanceof C`.
    const expr = (try parse(a, try lexer.tokenize(a, "a + b instanceof C")))[0].expr;
    try std.testing.expect(expr.* == .binary);
    try std.testing.expectEqual(ast.Expr.BinaryOp.instanceof, expr.binary.op);
    try std.testing.expect(expr.binary.left.* == .binary);
    try std.testing.expectEqual(ast.Expr.BinaryOp.add, expr.binary.left.binary.op);
}

test "parse throw, try/catch/finally, switch, and break" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    {
        const stmt = (try parse(a, try lexer.tokenize(a, "throw new E(m);")))[0];
        try std.testing.expect(stmt == .throw_);
        try std.testing.expect(stmt.throw_.* == .new_);
    }
    {
        const stmt = (try parse(a, try lexer.tokenize(a, "try { x; } catch (e) { y; }")))[0];
        try std.testing.expect(stmt == .try_);
        try std.testing.expectEqualStrings("e", stmt.try_.catch_binding.?);
        try std.testing.expect(stmt.try_.catch_block != null);
        try std.testing.expect(stmt.try_.finally_block == null);
    }
    {
        // try/finally with no catch, and a bare `catch {}` with no binding, both parse.
        const tf = (try parse(a, try lexer.tokenize(a, "try { x; } finally { z; }")))[0];
        try std.testing.expect(tf.try_.catch_block == null);
        try std.testing.expect(tf.try_.finally_block != null);
        const bare = (try parse(a, try lexer.tokenize(a, "try { x; } catch { y; }")))[0];
        try std.testing.expect(bare.try_.catch_binding == null);
        try std.testing.expect(bare.try_.catch_block != null);
    }
    {
        const src = "switch (x) { case 1: a; break; case 2: default: b; }";
        const stmt = (try parse(a, try lexer.tokenize(a, src)))[0];
        try std.testing.expect(stmt == .switch_);
        try std.testing.expectEqual(@as(usize, 3), stmt.switch_.cases.len);
        try std.testing.expectEqual(@as(u32, 2), stmt.switch_.default_index.?);
        try std.testing.expect(stmt.switch_.cases[2].test_ == null); // the default clause
        try std.testing.expect(stmt.switch_.cases[1].test_ != null);
    }
    {
        const stmt = (try parse(a, try lexer.tokenize(a, "break;")))[0];
        try std.testing.expect(stmt == .break_);
        try std.testing.expect(stmt.break_ == null);
    }
    {
        const stmt = (try parse(a, try lexer.tokenize(a, "outer: while (x) break outer;")))[0];
        try std.testing.expect(stmt == .label);
        try std.testing.expect(std.mem.eql(u8, stmt.label.name, "outer"));
        try std.testing.expect(stmt.label.is_loop);
        try std.testing.expect(stmt.label.body.* == .while_);
        try std.testing.expect(stmt.label.body.while_.body.* == .break_);
        try std.testing.expect(std.mem.eql(u8, stmt.label.body.while_.body.break_.?, "outer"));
    }
    {
        const program = try parse(a, try lexer.tokenize(a, "break\nouter: x;"));
        try std.testing.expect(program[0] == .break_);
        try std.testing.expect(program[0].break_ == null);
        try std.testing.expect(program[1] == .label);
    }
}

test "parse requires catch or finally on a try, and rejects a second default" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    const no_handler = try lexer.tokenize(a, "try { x; }");
    try std.testing.expectError(error.UnexpectedToken, parse(a, no_handler));
    const dup = "switch (x) { default: a; default: b; }";
    try std.testing.expectError(error.UnexpectedToken, parse(a, try lexer.tokenize(a, dup)));
}

test "parse classifies incomplete input as UnexpectedEof, a bad token as UnexpectedToken" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    try std.testing.expectError(error.UnexpectedEof, parse(a, try lexer.tokenize(a, "1 +")));
    try std.testing.expectError(error.UnexpectedEof, parse(a, try lexer.tokenize(a, "(1")));
    try std.testing.expectError(error.UnexpectedToken, parse(a, try lexer.tokenize(a, ")")));
}
