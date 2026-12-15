# Property-model head-to-head scripts (Talas vs quickjs-ng)

Identical scripts run on both engines to compare their property models. Each has a
hot loop sized to fit Talas's per-run instruction budget. Run e.g.:

    zig build -Doptimize=ReleaseFast
    hyperfine -N --runs 60 "./zig-out/bin/talas testdata/bench/vs_quickjs/prop_heavy.js" \
                           "qjs-ng testdata/bench/vs_quickjs/prop_heavy.js"

- prop_heavy   : object create + own property read/write (monomorphic shapes + IC).
- poly_shape   : one get_prop site over three shapes (monomorphic IC thrash).
- proto_method : a prototype method called in a loop (proto IC + this-binding + native).

## Isolation microbenches (measured 2026-06-27)
- arith_only   : pure arithmetic loop, no property access (isolates the per-op VM floor: 1.87x behind).
- get_only     : property reads in a loop (get_prop adds only ~5% over arith_only).
- create_only  : object creation in a loop (nearly competitive, 1.13x).
- local_arith  : the arith loop with locals in a function (Talas same as globals; quickjs faster).
The gap is general per-op VM throughput, not property-specific.
