//! test262 conformance runner. Exits 3 - distinct from the CLI exit-code table
//! (0/1/2) - so the build can wire the test262 step.

const std = @import("std");

pub fn main() void {
    std.process.exit(3);
}
