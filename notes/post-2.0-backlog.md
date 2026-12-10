# talas: post-2.0 backlog

Feature work on talas stops for Dover 2.0. This file lists what was deliberately left out, so
that it is decided later rather than rediscovered. Nothing here is scheduled. "Probe" lines
record what a script sees today (both VMs agree unless noted).

## Language

- **Strict mode.** Not tracked: `'use strict'` changes nothing. Sloppy rules apply everywhere,
  so a write to a frozen or non-writable property, or to a primitive, is silently dropped
  instead of throwing. Two frozen-update test262 tests are failures only because of this.
- **yield / await inside try (TryAcrossYield).** A generator or async function with `yield` or
  `await` inside `try`, `catch` or `finally` is a compile error ("yield or await inside a try
  region is not supported"). It fails the whole script, not just that function. This is the
  most likely gap for real async test scripts (`try { await fetch… } catch`).
- **super in arrows.** `m() { const g = () => super.q(); }` is a TypeError ("'super' keyword
  unexpected here").
- **Class fields in arrows.** Listed by the lead. Probe: `class A { x = 2; f = () => this.x }`
  and a class with fields declared inside an arrow both work. Re-check what case was meant
  before scheduling it.
- **The arguments (a) item.** With parameter expressions, `arguments` is not a separate var
  copy.
- **extends a built-in.** `class X extends Array {}` is a TypeError ("Class extends value is
  not a constructor"). The same applies to Error, Map and Promise subclasses.
- **BigInt.** No literal (`1n`), no BigInt global.
- **A class under an object key is unnamed.** `({ k: class {} }).k.name` is "" (the spec
  says "k"): the arrow the class expression lowers to takes the key's name hint.
- **eval.** Not defined (by design for a sandbox; listed so it stays a decision).
- **Early errors not yet reported.** A parameter and a `let` of the same name
  (`function k(p) { let p }`); a catch binding and a `let` (`catch (e) { let e }`); a loop `let`
  and a body `var` (`for (let i;;) { var i }`); a function declaration and a `let` of one name;
  `{ function d() {} var d }`. Lexical-vs-lexical duplicates are not detected at all:
  `{ let f; let f }`, `{ let f; class f {} }` and `{ class f {} class f {} }` all run on both VMs.
  (test262's switch const-vs-class redeclaration test passes on the stack VM only because the
  stack compiler rejects the class lowering as a constant assignment.)
- **Annex B function-in-block.** `typeof af` before a switch whose case declares `function af`
  should see the var-scoped binding (undefined, not a ReferenceError).
- **Generator parameter defaults run late.** A generator's parameters are bound when it is
  called, so `*g(x = y, y)` must throw the ReferenceError at the call. Sync generator methods
  bind them on the first `next()` on both VMs; async generator methods do so on the stack VM.
- **A native's own out-of-memory** returns undefined with nothing thrown. It should be a
  catchable error, like the string and heap bounds.

## Built-ins and the global object

- **globalThis / the global object.** `typeof globalThis` is "undefined". Top-level `var` is
  not a property of any object.
- **Proxy** and **Reflect** traps: Proxy is absent.
- **Typed arrays** (Uint8Array…, DataView). ArrayBuffer exists only as internal storage.
- **Intl** (NumberFormat, DateTimeFormat, Collator, toLocaleString with locales).
- **Function.prototype's own length and name.** After `delete f.length`, `f.length` reads
  undefined instead of 0, and `'length' in f` is false.
- **Object.create(null)** still finds Object.prototype members: `'toString' in
  Object.create(null)` is true.
- **An inherited setter called on a primitive** receives `this` unboxed.
- **parseInt(Symbol())** should be a TypeError.
- **Symbol-keyed reflection.** getOwnPropertySymbols and Reflect.ownKeys miss Symbol keys;
  `[Symbol(), 'x'].sort()` should throw.
- **A single non-writable array element.** `Object.defineProperty(arr, 0, { writable: false })`
  does not hold: a later `arr[0] = x` still writes.
- **Class methods with computed or Symbol names** take no `name` from their key.
- **`delete f.length`** on a function, and **getOwnPropertyNames(fn)** leaving out `prototype`.

## Engine

- **RegExp lookaround and named groups.** `(?=`, `(?!`, `(?<=`, `(?<!` and `(?<name>` throw
  "Unsupported regular expression construct" (a catchable SyntaxError at runtime). The
  thousands-separator idiom `/\B(?=(\d{3})+(?!\d))/g` needs it. None of 560 harvested Postman
  scripts used one.
- **Error messages.** Calling a non-function is `TypeError: type error` (no name, no "is not
  a function"); `value is not iterable` names no value.
- **Engine.run_register in a stack build** cannot drain jobs: run_pending_jobs runs its
  closures on the stack VM and trips an assertion. Guard it or document it as oracle-only.
- **Timers.** setTimeout / setInterval are host APIs; no default exists.

- **The test262 long tail.** Fail and skip counts per area are in the test262 runner's
  output. The big buckets are Proxy, typed arrays, BigInt, Intl, strict mode, and
  TryAcrossYield.
- **Shape lookup tables.** There is one table per shape past 8 properties, copying its
  lineage. A shared lineage table would cut the bytes.
