//! Recursive-descent parser. Recursion is depth-capped: every descent checks a
//! counter against parse_depth_max, so hostile nesting is rejected long before
//! the native stack is at risk.

const std = @import("std");
const assert = std.debug.assert;
const ast = @import("ast.zig");
const lexer = @import("lexer.zig");
const limits = @import("limits.zig");

const Token = lexer.Token;
const TokenKind = lexer.TokenKind;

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
    OutOfMemory,
};

const BinInfo = struct { prec: u8, op: ast.Expr.BinaryOp, right_assoc: bool = false };

// Tightest-binding last: `||` < `&&` < equality < relational < additive <
// multiplicative < exponent. So `*` `/` `%` (prec 6) bind tighter than `+` `-` (prec 5),
// and `**` (prec 7, right-associative) tighter still.
fn binop_info(kind: TokenKind) ?BinInfo {
    return switch (kind) {
        .or_or => .{ .prec = 1, .op = .or_ },
        .and_and => .{ .prec = 2, .op = .and_ },
        .eq => .{ .prec = 3, .op = .eq },
        .ne => .{ .prec = 3, .op = .ne },
        .strict_eq => .{ .prec = 3, .op = .strict_eq },
        .strict_ne => .{ .prec = 3, .op = .strict_ne },
        .lt => .{ .prec = 4, .op = .lt },
        .gt => .{ .prec = 4, .op = .gt },
        .le => .{ .prec = 4, .op = .le },
        .ge => .{ .prec = 4, .op = .ge },
        // `instanceof` and `in` bind at the relational band: `a + b instanceof C` is
        // `(a + b) instanceof C`, and `x in obj && y` is `(x in obj) && y`.
        .kw_instanceof => .{ .prec = 4, .op = .instanceof },
        .kw_in => .{ .prec = 4, .op = .in_ },
        .plus => .{ .prec = 5, .op = .add },
        .minus => .{ .prec = 5, .op = .sub },
        .star => .{ .prec = 6, .op = .mul },
        .slash => .{ .prec = 6, .op = .div },
        .percent => .{ .prec = 6, .op = .mod },
        // `**` binds tighter than the multiplicatives and is RIGHT-associative, so
        // `2 ** 3 ** 2` parses as `2 ** (3 ** 2)`.
        .star_star => .{ .prec = 7, .op = .exp, .right_assoc = true },
        else => null,
    };
}

// The binary op a compound-assignment token applies: `x += y` is `x = x + y`.
fn compound_op(kind: TokenKind) ?ast.Expr.BinaryOp {
    return switch (kind) {
        .plus_eq => .add,
        .minus_eq => .sub,
        .star_eq => .mul,
        .slash_eq => .div,
        .percent_eq => .mod,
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

    fn new_expr(self: *Parser, e: ast.Expr) Error!*ast.Expr {
        if (self.node_count >= limits.ast_node_max) return error.TooManyNodes;
        self.node_count += 1;
        assert(self.node_count <= limits.ast_node_max);
        const node = try self.arena.create(ast.Expr);
        node.* = e;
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
            .lbrace => return self.parse_block(),
            else => {
                // An expression statement admits the comma operator: `a, b;` evaluates both
                // and yields b.
                const expr = try self.parse_sequence(0);
                _ = self.eat_semicolon();
                return .{ .expr = expr };
            },
        }
    }

    fn parse_stmt_ptr(self: *Parser) Error!*ast.Stmt {
        const node = try self.arena.create(ast.Stmt);
        node.* = try self.parse_stmt();
        return node;
    }

    fn parse_var_decl(self: *Parser) Error!ast.Stmt {
        const is_const = self.advance().kind == .kw_const;
        const first = try self.parse_one_binding(is_const);
        // A single binding (the common case) returns a plain var_decl. A comma list
        // (`var a, b = 1`) collects into a block of var_decls: the subset has no block scoping
        // and `var` hoists to function scope, so a wrapping block is observationally identical.
        if (self.peek().kind != .comma) {
            _ = self.eat_semicolon();
            return first;
        }
        var decls: std.ArrayList(ast.Stmt) = .empty;
        try decls.append(self.arena, first);
        while (self.peek().kind == .comma) {
            _ = self.advance();
            try decls.append(self.arena, try self.parse_one_binding(is_const));
        }
        _ = self.eat_semicolon();
        return .{ .block = decls.items };
    }

    // One `name [= init]` binding of a var/let/const declaration; the initializer stops at a
    // comma (the subset has no comma operator), so a comma list re-enters this per binding.
    fn parse_one_binding(self: *Parser, is_const: bool) Error!ast.Stmt {
        const name = (try self.expect(.ident)).text;
        var value: ?*ast.Expr = null;
        if (self.peek().kind == .assign) {
            _ = self.advance();
            value = try self.parse_expr(0);
        }
        return .{ .var_decl = .{ .name = name, .value = value, .is_const = is_const } };
    }

    fn parse_block(self: *Parser) Error!ast.Stmt {
        _ = try self.expect(.lbrace);
        var stmts: std.ArrayList(ast.Stmt) = .empty;
        while (self.peek().kind != .rbrace and self.peek().kind != .eof) {
            try stmts.append(self.arena, try self.parse_stmt());
        }
        _ = try self.expect(.rbrace);
        return .{ .block = stmts.items };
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

    // The for-init declaration owns no trailing semicolon; the for loop owns it.
    fn parse_for_init(self: *Parser) Error!*ast.Stmt {
        const node = try self.arena.create(ast.Stmt);
        if (self.peek().kind == .kw_var) {
            _ = self.advance();
            const name = (try self.expect(.ident)).text;
            var value: ?*ast.Expr = null;
            if (self.peek().kind == .assign) {
                _ = self.advance();
                value = try self.parse_expr(0);
            }
            node.* = .{ .var_decl = .{ .name = name, .value = value } };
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
        if (self.peek().kind == .kw_yield) {
            _ = self.advance();
            const value = try self.parse_assign(depth + 1);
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
                .ident, .member => {},
                else => return error.UnexpectedToken,
            }
            _ = self.advance();
            const value = try self.parse_assign(depth + 1);
            switch (left.*) {
                .ident => |name| {
                    return self.new_expr(.{ .assign = .{ .name = name, .value = value } });
                },
                .member => |m| {
                    const sp = try self.arena.create(ast.Expr.SetProp);
                    sp.* = .{ .object = m.object, .name = m.name, .value = value };
                    return self.new_expr(.{ .set_prop = sp });
                },
                else => unreachable,
            }
        }
        // Compound assignment desugars to `name = name op rhs`, reusing the ident
        // node `left` as the binary's left operand.
        if (compound_op(self.peek().kind)) |binop| {
            if (left.* != .ident) return error.UnexpectedToken;
            _ = self.advance();
            const rhs = try self.parse_assign(depth + 1);
            const combined =
                try self.new_expr(.{ .binary = .{ .op = binop, .left = left, .right = rhs } });
            return self.new_expr(.{ .assign = .{ .name = left.ident, .value = combined } });
        }
        return left;
    }

    // Precedence climbing: one loop handles every left-associative binary
    // operator by precedence, in place of a per-level function cascade.
    fn parse_binary(self: *Parser, depth: u32, min_prec: u8) Error!*ast.Expr {
        var left = try self.parse_unary(depth);
        while (binop_info(self.peek().kind)) |info| {
            if (info.prec < min_prec) break;
            _ = self.advance();
            // A right-associative operator (`**`) re-enters at its OWN precedence so a
            // same-precedence operator on the right binds first; a left-associative one
            // re-enters one level tighter so it does not.
            const next_min = if (info.right_assoc) info.prec else info.prec + 1;
            const right = try self.parse_binary(depth, next_min);
            left = try self.new_expr(.{
                .binary = .{ .op = info.op, .left = left, .right = right },
            });
        }
        return left;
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
            _ = self.advance();
            const operand = try self.parse_unary(depth + 1);
            return self.new_expr(.{ .await_ = operand });
        }
        // Prefix ++/-- : the operand must be a name.
        if (self.peek().kind == .plus_plus or self.peek().kind == .minus_minus) {
            const inc = self.advance().kind == .plus_plus;
            const operand = try self.parse_unary(depth + 1);
            if (operand.* != .ident) return error.UnexpectedToken;
            return self.new_expr(.{
                .update = .{ .inc = inc, .prefix = true, .target = operand.ident },
            });
        }
        const expr = try self.parse_postfix(depth);
        // Postfix ++/-- : only on a bare name (the only assignable target here).
        if (expr.* == .ident and
            (self.peek().kind == .plus_plus or self.peek().kind == .minus_minus))
        {
            const inc = self.advance().kind == .plus_plus;
            return self.new_expr(.{
                .update = .{ .inc = inc, .prefix = false, .target = expr.ident },
            });
        }
        return expr;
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
        while (true) {
            switch (self.peek().kind) {
                .dot => {
                    _ = self.advance();
                    const name = try self.expect_member_name();
                    expr = try self.new_expr(.{ .member = .{ .object = expr, .name = name } });
                },
                .lparen => {
                    const args = try self.parse_arg_list(depth);
                    expr = try self.new_expr(.{ .call = .{ .callee = expr, .args = args } });
                },
                .lbracket => {
                    _ = self.advance();
                    const key = try self.parse_expr(depth + 1);
                    _ = try self.expect(.rbracket);
                    expr = try self.new_expr(.{ .index = .{ .object = expr, .key = key } });
                },
                else => break,
            }
        }
        return expr;
    }

    // Parses a parenthesized argument list `( e, e, ... )` up to and including the closing `)`.
    // Shared by a call's postfix `(args)` and `new`'s constructor arguments.
    fn parse_arg_list(self: *Parser, depth: u32) Error![]const *ast.Expr {
        _ = try self.expect(.lparen);
        var args: std.ArrayList(*ast.Expr) = .empty;
        if (self.peek().kind != .rparen) {
            while (true) {
                if (args.items.len >= limits.call_args_max) return error.TooManyArgs;
                try args.append(self.arena, try self.parse_expr(depth + 1));
                if (self.peek().kind != .comma) break;
                _ = self.advance();
            }
        }
        _ = try self.expect(.rparen);
        return args.items;
    }

    // `new Callee(args)` / `new Callee`. The callee is a primary plus a member/index chain but
    // NOT a call (the parens bind to `new` as constructor arguments). The result returns to
    // parse_unary, which applies any further postfix chain (`new C().m()`).
    fn parse_new(self: *Parser, depth: u32) Error!*ast.Expr {
        _ = self.advance(); // new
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
        var args: []const *ast.Expr = &.{};
        if (self.peek().kind == .lparen) args = try self.parse_arg_list(depth);
        return self.new_expr(.{ .new_ = .{ .callee = callee, .args = args } });
    }

    fn parse_array(self: *Parser, depth: u32) Error!*ast.Expr {
        var items: std.ArrayList(*ast.Expr) = .empty;
        if (self.peek().kind != .rbracket) {
            while (true) {
                if (items.items.len >= limits.array_len_max) return error.TooManyElements;
                try items.append(self.arena, try self.parse_expr(depth + 1));
                if (self.peek().kind != .comma) break;
                _ = self.advance();
            }
        }
        _ = try self.expect(.rbracket);
        return self.new_expr(.{ .array = items.items });
    }

    // An object literal `{ key: value, ... }` at expression position (a `{` at
    // statement position is a block). Keys are identifiers or string literals; a
    // trailing comma is allowed.
    fn parse_object(self: *Parser, depth: u32) Error!*ast.Expr {
        var props: std.ArrayList(ast.Expr.Property) = .empty;
        if (self.peek().kind != .rbrace) {
            while (true) {
                if (props.items.len >= limits.property_count_max) return error.TooManyProperties;
                const key_tok = self.advance();
                if (key_tok.kind != .ident and key_tok.kind != .string) {
                    self.err_pos = key_tok.pos;
                    return error.UnexpectedToken;
                }
                _ = try self.expect(.colon);
                const value = try self.parse_assign(depth + 1);
                try props.append(self.arena, .{ .key = key_tok.text, .value = value });
                if (self.peek().kind != .comma) break;
                _ = self.advance();
                if (self.peek().kind == .rbrace) break; // trailing comma
            }
        }
        _ = try self.expect(.rbrace);
        return self.new_expr(.{ .object = props.items });
    }

    // Decides whether a `(` opens an arrow parameter list or a grouped
    // expression by scanning ahead, without consuming, for `(idents) =>`.
    fn arrow_ahead(self: *const Parser) bool {
        var p = self.pos;
        if (self.tokens[p].kind == .rparen) return self.tokens[p + 1].kind == .arrow;
        while (true) {
            if (self.tokens[p].kind != .ident) return false;
            p += 1;
            switch (self.tokens[p].kind) {
                .comma => p += 1,
                .rparen => return self.tokens[p + 1].kind == .arrow,
                else => return false,
            }
        }
    }

    // Parses an identifier parameter list up to and including the closing `)`.
    fn parse_params(self: *Parser) Error![]const []const u8 {
        var params: std.ArrayList([]const u8) = .empty;
        if (self.peek().kind != .rparen) {
            while (true) {
                if (params.items.len >= limits.call_args_max) return error.TooManyArgs;
                try params.append(self.arena, (try self.expect(.ident)).text);
                if (self.peek().kind != .comma) break;
                _ = self.advance();
            }
        }
        _ = try self.expect(.rparen);
        return params.items;
    }

    fn parse_arrow(self: *Parser, depth: u32) Error!*ast.Expr {
        self.has_functions = true;
        const params = try self.parse_params();
        _ = try self.expect(.arrow);
        const arrow = try self.arena.create(ast.Expr.Arrow);
        if (self.peek().kind == .lbrace) {
            const blk = try self.parse_block();
            arrow.* = .{ .params = params, .body = .{ .block = blk.block } };
        } else {
            arrow.* = .{ .params = params, .body = .{ .expr = try self.parse_expr(depth + 1) } };
        }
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
        const block = (try self.parse_block()).block;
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
            catch_block = (try self.parse_block()).block;
        }
        if (self.peek().kind == .kw_finally) {
            _ = self.advance();
            finally_block = (try self.parse_block()).block;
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
        return .{ .switch_ = .{
            .disc = disc,
            .cases = cases.items,
            .default_index = default_index,
        } };
    }

    // `break ;` - exits the nearest enclosing loop or switch (no label grammar).
    fn parse_break(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // break
        _ = self.eat_semicolon();
        return .break_;
    }

    // `continue ;` - jumps to the nearest enclosing loop's continue target (no label grammar).
    fn parse_continue(self: *Parser) Error!ast.Stmt {
        _ = self.advance(); // continue
        _ = self.eat_semicolon();
        return .continue_;
    }

    // Parses the tail of a `function` form once the `function` keyword is consumed and
    // `is_async` is known: an optional `*` (generator), an optional name, `(params)`, and
    // `{block}`. A named function expression's name binds only inside its own body (the
    // compiler's self-recursion binding); a declaration's name is hoisted by the caller.
    fn parse_func_tail(self: *Parser, is_async: bool) Error!*ast.Expr.Func {
        const is_generator = self.peek().kind == .star;
        if (is_generator) _ = self.advance();
        var name: ?[]const u8 = null;
        if (self.peek().kind == .ident) name = self.advance().text;
        _ = try self.expect(.lparen);
        const params = try self.parse_params();
        const block = try self.parse_block();
        const func = try self.arena.create(ast.Expr.Func);
        func.* = .{
            .params = params,
            .body = block.block,
            .name = name,
            .is_generator = is_generator,
            .is_async = is_async,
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
    fn parse_async_function_expr(self: *Parser) Error!*ast.Expr {
        self.has_functions = true;
        _ = try self.expect(.kw_function);
        const func = try self.parse_func_tail(true);
        return self.new_expr(.{ .func = func });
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
            .kw_true => self.new_expr(.{ .boolean = true }),
            .kw_false => self.new_expr(.{ .boolean = false }),
            .kw_null => self.new_expr(.null_),
            .kw_undefined => self.new_expr(.undefined_),
            .kw_this => self.new_expr(.this_),
            .ident => self.new_expr(.{ .ident = token.text }),
            .kw_function => self.parse_function_expr(),
            .kw_async => self.parse_async_function_expr(),
            .lbracket => self.parse_array(depth),
            .lbrace => self.parse_object(depth),
            .lparen => blk: {
                if (self.arrow_ahead()) break :blk try self.parse_arrow(depth);
                // A parenthesized group admits the comma operator: `(1, 2, 3)` yields 3.
                const inner = try self.parse_sequence(depth + 1);
                _ = try self.expect(.rparen);
                break :blk inner;
            },
            // EOF where a value was expected is incomplete input, not a bad token.
            // `token` is the offender just read; record its start for WHERE (advance
            // moves the cursor past it, except on the trailing eof where it stays).
            else => blk: {
                self.err_pos = token.pos;
                break :blk if (token.kind == .eof) error.UnexpectedEof else error.UnexpectedToken;
            },
        };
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
    assert(tokens.len > 0);
    assert(tokens[tokens.len - 1].kind == .eof);
    var parser = Parser{ .tokens = tokens, .arena = arena };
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
    diag.has_functions = parser.has_functions;
    return stmts.items;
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

test "parse rejects an array literal past the element cap" {
    var arena = std.heap.ArenaAllocator.init(std.testing.allocator);
    defer arena.deinit();
    const a = arena.allocator();
    var source: std.ArrayList(u8) = .empty;
    try source.append(a, '[');
    var i: u32 = 0;
    while (i <= limits.array_len_max) : (i += 1) try source.appendSlice(a, "1,");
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
    try std.testing.expectEqual(@as(usize, 3), many.block.len);
    try std.testing.expect(many.block[0] == .var_decl);
    try std.testing.expect(many.block[0].var_decl.value == null);
    try std.testing.expect(many.block[1].var_decl.value != null);
    try std.testing.expectEqualStrings("c", many.block[2].var_decl.name);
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
