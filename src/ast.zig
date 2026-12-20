//! The expression and statement nodes the parser produces and the compiler consumes.

pub const Expr = union(enum) {
    number: f64,
    string: []const u8,
    // An untagged template literal: cooked chunks interleaved with ToString'd
    // substitution values; strings.len == exprs.len + 1, always. A template with
    // no substitution never builds this node (it parses straight to a string).
    template: *const Template,
    boolean: bool,
    null_,
    undefined_,
    ident: []const u8,
    array: []const *Expr,
    object: []const Property,
    // Boxed (like gen_fn): the Body union is wider than a pointer, so inlining it
    // would widen every Expr node.
    arrow: *const Arrow,
    assign: Assign,
    // `obj.name = value`. Boxed: three fields are wider than a pointer.
    set_prop: *const SetProp,
    // `target[key] = value`: the computed-member store.
    set_index: *const SetIndex,
    unary: Unary,
    member: Member,
    index: Index,
    // A call whose argument list holds at least one `...spread` element.
    call_spread: *const CallSpread,
    // The root of a postfix chain holding at least one `?.` link: every optional
    // read inside it short-circuits the whole chain to undefined on null/undefined
    // (arguments of a skipped call are not evaluated). `(a?.b).c` parenthesizes the
    // inner chain, so the outer read throws on undefined, per spec.
    opt_chain: *Expr,
    call: Call,
    binary: Binary,
    ternary: Ternary,
    update: Update,
    // `o.p++`, `--o[k]`: ++/-- on a property. The object (and key) evaluate once; the read is
    // ToNumber'd once, the old (postfix) or new (prefix) number is the value.
    update_member: *const UpdateMember,
    // Boxed (a function node is several fields, wider than a pointer): any `function`
    // form: a plain function, a generator, or an async function.
    func: *const Func,
    yield_: *Expr,
    // One step of a `yield* e` the parser lowered to a loop: a plain yield of the delegate's
    // value. A throw() or return() at it is not forwarded into the delegate, so a compiler
    // rejects it inside a try region, where it would reach the wrong catch or finally.
    yield_delegated: *Expr,
    await_: *Expr,
    // A comma/sequence expression `a, b, c`: each operand is evaluated left-to-right for
    // effect, and the last operand's value is the result. Built only where the grammar admits
    // the comma operator (a parenthesized group, an expression statement, the for-header
    // clauses), never an argument list or array literal, where a comma separates elements.
    // Always two or more operands.
    sequence: []const *Expr,
    // The rest element of an array destructuring pattern (`[a, ...r]`): a fresh array of
    // `source`'s elements from index `start` onward (source.slice(start)). The parser lowers a
    // pattern to plain AST and emits this for the rest binding's initializer.
    array_rest: *const ArrayRest,
    // A `...rest` parameter's initializer: a fresh array of the frame's actual
    // arguments from `start` on. The source is always the `arguments` binding
    // (the parser desugars the parameter to a prologue var), which also makes
    // the compiler materialize the arguments object for the frame.
    args_rest: *const ArrayRest,
    // The rest element of an object destructuring pattern (`{a, ...r}`): a fresh object holding
    // shallow copies of `source`'s own enumerable properties. The desugaring then deletes the
    // already-bound keys from it, leaving the remaining own enumerable props.
    obj_rest: *Expr,
    // Open an array-destructuring source: an array/string/arguments source
    // passes through; anything else resolves to its iterator object (GetIterator,
    // called even for an empty pattern, the spec-observable part).
    dstr_open: *Expr,
    // The start-th element of an opened source: an indexed read for an
    // array/string source, one iterator step otherwise (the desugaring emits
    // these strictly in index order, so stepping matches indexing).
    dstr_elem: *const ArrayRest,
    // The rest of an opened source from start: a slice for an indexed source, a
    // bounded drain of the remaining iterator steps otherwise.
    dstr_rest: *const ArrayRest,
    // One for-of step of an opened source at a counter index: yields a fresh
    // {value, done} result object whatever the mode (indexed or protocol).
    iter_step: *const StepAt,
    // Snapshot the enumerable string keys for a `for-in` source into a fresh array.
    for_in_keys: *Expr,
    // A for-of body threw: close the opened source's iterator (IteratorClose with a throw
    // completion: return() runs and whatever it throws is dropped). Yields undefined.
    iter_close_abrupt: *Expr,
    // `...expr` inside an array literal: the element list splices the iterable
    // in place. Only the array-literal compiler consumes this node.
    spread: *Expr,
    // `super(args)` inside a derived constructor: run the parent constructor
    // on the current instance, then unlock `this`.
    super_call: []const *Expr,
    // `super.name` in a method body: read the property off the home object's
    // prototype. The call form `super.m(args)` desugars in the parser to
    // `super.m.call(this, args)`; only the read node reaches codegen.
    super_member: []const u8,
    // The synthesized default derived constructor's body: forward the incoming
    // arguments (the carried expression reads the arguments object) to the
    // parent constructor.
    super_forward: *Expr,
    // A `class` expression, lowered at statement position (like yield*) into a
    // constructor binding plus class_member defines; residual deeper positions
    // have no codegen.
    class_expr: *const Class,
    // One lowered class-body define: fn/accessor onto the target (the prototype
    // or the constructor), non-enumerable per spec.
    class_member: *const ClassMember,
    // A `#name` private member read `obj.#x`: the name is the parser-mangled
    // hidden key (per-class serial). Brand-checked at runtime: a receiver
    // whose class never declared the name is a real TypeError, never undefined.
    private_member: Member,
    // The matching brand-checked store `obj.#x = v` (never creates the key).
    private_set: *const SetProp,
    // `#name in obj`, the brand test: true iff obj's class declared the name
    // (never a throw). The name is the mangled hidden key.
    private_has: Member,
    // `yield* expr`: delegate to an inner iterable. Lowered to a plain-yield loop
    // at statement position (like destructure_assign); residual deeper positions
    // have no codegen.
    yield_star: *Expr,
    // The yield_star lowering primitives: open the delegate's iterator (always
    // the protocol, arrays included) and take one {value, done} step that keeps
    // the return value at done.
    delegate_open: *Expr,
    delegate_step: *Expr,
    // A destructuring assignment held transiently (`[a, b] = rhs`); the statement layer
    // lowers it to a block. The compilers reject a residual one (an unsupported nested use).
    destructure_assign: *const DestructureAssign,
    // `this` inside a function body; void tags like null_/undefined_.
    this_,
    new_target,
    // `new Callee(args)` / `new Callee`. The callee is the constructed function plus any
    // member/index chain (but no call: the parens bind to `new`); args is empty for `new C`.
    new_: New,

    pub const New = struct { callee: *Expr, args: []const *Expr };
    // `source.slice(start)` for an array-pattern rest element (see the array_rest tag).
    pub const ArrayRest = struct { source: *Expr, start: u32 };
    pub const StepAt = struct { state: *Expr, index: *Expr };

    pub const Class = struct {
        name: ?[]const u8,
        heritage: ?*Expr,
        members: []const Element,
        // The parse-time private-name serial of this class occurrence; the
        // brand marker key derives from it.
        serial: u32 = 0,

        pub const Element = struct {
            key: []const u8,
            computed: ?*Expr = null,
            kind: Kind,
            is_static: bool = false,
            value: *Expr,
        };
        pub const Kind = enum { method, get, set, field, heritage };
    };

    pub const ClassMember = struct {
        target: *Expr,
        key: []const u8,
        computed: ?*Expr,
        kind: Class.Kind,
        value: *Expr,
    };
    // `optional` marks a `?.` link: inside an opt_chain the read short-circuits
    // the whole chain to undefined when its object is null/undefined.
    pub const Member = struct { object: *Expr, name: []const u8, optional: bool = false };
    // The key is borrowed source bytes (an identifier or string literal); the
    // compiler interns it to an atom, so nothing here owns the key.
    // An object-literal entry. `computed` non-null means the key is an
    // expression (`key` is then unused); kind get/set makes the value an
    // accessor half rather than a data property.
    pub const Property = struct {
        key: []const u8,
        value: *Expr,
        kind: Kind = .init,
        computed: ?*Expr = null,

        pub const Kind = enum { init, get, set };
    };
    pub const SetProp = struct { object: *Expr, name: []const u8, value: *Expr };
    pub const SetIndex = struct { object: *Expr, key: *Expr, value: *Expr };
    pub const Index = struct { object: *Expr, key: *Expr, optional: bool = false };
    // key null: the named property `name`; else the computed key.
    pub const UpdateMember = struct { object: *Expr, key: ?*Expr, name: []const u8, inc: bool, prefix: bool };
    pub const Call = struct { callee: *Expr, args: []const *Expr };
    // `f(a, ...xs)`: the arguments arrive as one array expression (spread elements
    // splice through the ordinary array-literal path); the call op re-expands it.
    pub const CallSpread = struct { callee: *Expr, array: *Expr };
    pub const Template = struct { strings: []const []const u8, exprs: []const *Expr };
    pub const Binary = struct { op: BinaryOp, left: *Expr, right: *Expr };
    pub const BinaryOp = enum {
        add,
        sub,
        mul,
        div,
        mod,
        bit_or,
        bit_xor,
        bit_and,
        shl,
        shr,
        ushr,
        or_,
        and_,
        nullish, // `a ?? b`: b only when a is null/undefined (short-circuit)
        lt,
        gt,
        le,
        ge,
        eq, // == (abstract equality)
        ne, // != (abstract inequality)
        strict_eq, // === (strict equality)
        strict_ne, // !== (strict inequality)
        instanceof,
        in_, // `k in obj`: true iff obj has property k (own or inherited)
        exp, // `a ** b`: exponentiation (right-associative)
    };
    // An arrow returns its expression body (`(x) => e`), or, for a block body
    // (`(x) => { ... }`), via an explicit `return` or undefined off the end.
    // is_async: an `async` arrow, a coroutine like an async function (with the arrow's this).
    // param_exprs: a default, pattern or rest parameter lowered into a body prologue; the body's
    // vars then live apart from the parameters (closures in a default don't see them).
    // prologue_len counts the body's leading statements that prologue is.
    pub const Arrow = struct {
        params: []const []const u8,
        body: Body,
        is_async: bool = false,
        param_exprs: bool = false,
        prologue_len: u32 = 0,
        // A rest parameter: its prologue reads the arrow's own hidden arguments slot
        // (arrow_args_name), since an arrow's `arguments` is the enclosing function's.
        has_rest: bool = false,
        // The function's `length` when a default or rest parameter ends the count early
        // (ExpectedArgumentCount); null means every parameter counts.
        length: ?u32 = null,
        // The `name` a default (`n = () => 0`) gives it: no binding inside the body.
        inferred_name: ?[]const u8 = null,
        // See Func.param_start.
        param_start: []const u32 = &.{},

        /// The hidden binding an arrow with a rest parameter keeps its own arguments in (the
        /// leading space keeps any script name from reaching it).
        pub const arrow_args_name = " args";
    };
    pub const Body = union(enum) { expr: *Expr, block: []const Stmt };
    // Any `function` form. A plain function (neither flag) is a named or anonymous
    // block-body arrow: same closure/capture machinery, plus an optional self-name and
    // (at statement position) hoisting. A generator (is_generator) or async function
    // (is_async) is a coroutine. `name` is the self-recursion binding of a named function
    // expression, or the declared name of a function declaration; null when anonymous. All
    // forms fall off the end returning undefined.
    pub const Func = struct {
        params: []const []const u8,
        body: []const Stmt,
        name: ?[]const u8 = null,
        is_generator: bool = false,
        is_async: bool = false,
        // A derived-class constructor: `this` starts locked (TDZ) until its
        // super() call returns.
        is_derived_ctor: bool = false,
        // A default, pattern or rest parameter was lowered into a body prologue (see Arrow).
        param_exprs: bool = false,
        prologue_len: u32 = 0,
        // The function's `length` when a default or rest parameter ends the count early
        // (ExpectedArgumentCount); null means every parameter counts.
        length: ?u32 = null,
        // A class method's `name` (its key): unlike `name`, no binding inside the body.
        inferred_name: ?[]const u8 = null,
        // Behind a parameter prologue: for each parameter, the prologue statement its own
        // initialization starts at. Until then it is in its TDZ (`(a = b, b = 1) => a` reads b
        // before its turn: a ReferenceError). Empty without a prologue.
        param_start: []const u32 = &.{},
    };
    pub const Assign = struct { name: []const u8, value: *Expr };
    pub const Unary = struct { op: UnaryOp, operand: *Expr };
    // `delete` removes a property and `void` discards its operand; both join `!`/`-`/`typeof`
    // as prefix unary operators. delete's operand is a member/index reference (a bare
    // identifier deletes nothing and yields false); void evaluates its operand and yields
    // undefined.
    pub const UnaryOp = enum { not, neg, bit_not, typeof_, delete_, void_ };
    pub const Ternary = struct { cond: *Expr, then_: *Expr, else_: *Expr };
    // `++`/`--` on a named binding. prefix yields the new value, postfix the old.
    pub const Update = struct { inc: bool, prefix: bool, target: []const u8 };
};

// A destructuring pattern: an array pattern `[a, b, ...r]` or an object pattern
// `{x, y: z, ...r}`. The parser builds one for a declaration target, a function parameter,
// or an assignment LHS, then lowers it to plain AST (var decls / assignments over indexed
// or property access, ternary defaults, and the array_rest/obj_rest primitives), so the
// compilers never see a Pattern directly. A DestructureAssign carries one until the
// statement layer expands it. Nesting is bounded by the parser's depth cap.
pub const Pattern = union(enum) {
    array: []const ArrayElem,
    object: ObjectPattern,

    // One array-pattern element. A hole (elision, `[, x]`) has target == null and is_rest
    // false. A rest element (`...r`) is last and carries no default.
    pub const ArrayElem = struct {
        target: ?Target = null,
        default: ?*Expr = null,
        is_rest: bool = false,
    };
    pub const ObjectPattern = struct {
        props: []const ObjectProp,
        rest: ?Target = null,
    };
    // One object-pattern property. `key` is the source property name; `target` the binding /
    // nested pattern it lands in (shorthand `{x}` has key == the identifier of `target`).
    pub const ObjectProp = struct {
        key: []const u8,
        target: Target,
        default: ?*Expr = null,
    };
    // A pattern leaf: an identifier (a binding, or an assignment LHS), a member assignment LHS
    // (`obj.x`, assignment context only), or a nested pattern.
    pub const Target = union(enum) {
        ident: []const u8,
        member: Expr.Member, // assignment LHS obj.name; the value is supplied at lowering
        index: Expr.Index,
        private_member: Expr.Member,
        nested: *const Pattern,
    };
};

// A destructuring assignment, `[a, b] = rhs` / `({x: y} = rhs)`: held transiently by the
// parser until the statement layer lowers it to a block. The compilers reject a residual one
// (a destructuring assignment used as a nested sub-expression value is not lowered).
pub const DestructureAssign = struct { pattern: *const Pattern, value: *Expr };

pub const Stmt = union(enum) {
    var_decl: VarDecl,
    // A module import declaration. Only parse_module_diag produces these;
    // the script compilers reject them, since module ASTs go through
    // compile_module.
    import_decl: *const ImportDecl,
    export_decl: *const ExportDecl,
    expr: *Expr,
    // A statement block. `scoped` distinguishes a source block (a lexical
    // scope for let/const) from a parser-lowering wrapper (for-of, classes,
    // destructuring), which is scope-transparent.
    block: Block,
    while_: While,
    for_: For,
    if_: If,
    // `return [expr];`: only valid inside a function (the compiler enforces it).
    return_: ?*Expr,
    // A hoisted function declaration (`function f(){}` at statement position): bound to
    // its name at the top of the enclosing function/script scope, callable before its
    // textual line (unlike a var, whose value is not hoisted). `func.name` is non-null.
    fn_decl: *const Expr.Func,
    // `throw expr;` raises its value to the nearest enclosing handler.
    throw_: *Expr,
    // `try { } catch (e) { } finally { }`. Boxed: several optional fields, wider than a pointer.
    try_: *const Try,
    switch_: Switch,
    // `do { body } while (cond);` runs the body once, then while cond stays truthy.
    do_while: DoWhile,
    // `label: stmt` names a break target; if stmt is a loop, it also names a continue target.
    label: Label,
    // `break [label];` exits the nearest enclosing loop/switch, or the named target.
    break_: ?[]const u8,
    // `continue;` jumps to the nearest enclosing loop's continue target (its update/cond);
    // `continue label;` jumps to a named loop. Unlike break, a switch is not a continue target.
    continue_: ?[]const u8,

    // var / let / const share one storage model here, but `var` alone hoists. Block scoping and
    // TDZ are not modeled; is_var still prevents let/const from being predeclared as `var`.
    pub const Block = struct { stmts: []const Stmt, scoped: bool };

    pub const VarDecl = struct {
        name: []const u8,
        value: ?*Expr,
        is_const: bool = false,
        is_var: bool = true,
        is_synthetic: bool = false,
    };
    pub const ImportName = struct { export_name: []const u8, local_name: []const u8 };
    pub const ImportDecl = struct {
        specifier: []const u8 = "",
        default_name: ?[]const u8 = null,
        namespace_name: ?[]const u8 = null,
        named: []const ImportName = &.{},
    };
    pub const ExportName = struct { local_name: []const u8, export_name: []const u8 };
    pub const ExportDecl = union(enum) {
        decl: *Stmt,
        default_decl: *Stmt,
        default_expr: *Expr,
        named: []const ExportName,
        named_from: NamedFrom,
        pub const NamedFrom = struct {
            names: []const ExportName,
            specifier: []const u8,
        };
    };
    // `iter_state` marks a desugared for-of: the name of its opened source. A break, continue or
    // return that leaves the loop closes it (IteratorClose with a normal completion).
    pub const While = struct { cond: *Expr, body: *Stmt, iter_state: ?*Expr = null };
    pub const DoWhile = struct { body: *Stmt, cond: *Expr };
    pub const For = struct { init: ?*Stmt, cond: ?*Expr, update: ?*Expr, body: *Stmt };
    pub const If = struct { cond: *Expr, then: *Stmt, else_: ?*Stmt };
    pub const Label = struct { name: []const u8, body: *Stmt, is_loop: bool };
    // A try statement. catch_binding is the `catch (e)` name (null for a bare `catch {}` or a
    // try/finally with no catch); catch_block is null for try/finally; finally_block is null for
    // try/catch. The parser guarantees at least one of catch_block / finally_block is present.
    pub const Try = struct {
        block: []const Stmt,
        catch_binding: ?[]const u8 = null,
        catch_block: ?[]const Stmt = null,
        finally_block: ?[]const Stmt = null,
    };
    // A switch statement. default_index is the index into `cases` of the `default` clause, or
    // null when the switch has none; the parser rejects a second default.
    pub const Switch = struct { disc: *Expr, cases: []const Case, default_index: ?u32 = null };
    // One switch clause. test_ is the `case expr` value, or null for the `default` clause.
    pub const Case = struct { test_: ?*Expr, body: []const Stmt };
};
