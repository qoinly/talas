//! Test aggregator. Referencing each file here pulls its co-located test blocks
//! into the single `zig build test` binary.

test {
    _ = @import("value.zig");
    _ = @import("gc.zig");
    _ = @import("lexer.zig");
    _ = @import("ast.zig");
    _ = @import("parser.zig");
    _ = @import("bytecode.zig");
    _ = @import("json.zig");
    _ = @import("regexp.zig");
    _ = @import("compiler.zig");
    _ = @import("compiler_reg.zig");
    _ = @import("vm.zig");
    _ = @import("vm_reg.zig");
    _ = @import("inspect.zig");
    _ = @import("host.zig");
    _ = @import("builtins/common.zig");
    _ = @import("builtins/console.zig");
    _ = @import("builtins/math.zig");
    _ = @import("builtins/base64.zig");
    _ = @import("builtins/object.zig");
    _ = @import("builtins/array.zig");
    _ = @import("builtins/string.zig");
    _ = @import("builtins/number.zig");
    _ = @import("builtins/json.zig");
    _ = @import("builtins/symbol.zig");
    _ = @import("builtins/map.zig");
    _ = @import("builtins/set.zig");
    _ = @import("builtins/generator.zig");
    _ = @import("builtins/promise.zig");
    _ = @import("builtins/arraybuffer.zig");
    _ = @import("engine.zig");
    _ = @import("root.zig");
    _ = @import("c_abi.zig");
}
