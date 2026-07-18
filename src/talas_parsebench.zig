//! Local, uncommitted benchmark shim: exposes Talas's internal lex+parse to an
//! external harness. Mirrors the engine's real source-size gate so the numbers
//! reflect Talas's actual usable envelope (64 KiB), not elided-assert behavior
//! on oversized input. Not part of the shipped engine; delete after benching.
const std = @import("std");
const lexer = @import("lexer.zig");
const parser = @import("parser.zig");
const limits = @import("limits.zig");

pub const source_bytes_max: u32 = limits.source_bytes_max;
pub const token_count_max: u32 = limits.token_count_max;
pub const ast_node_max: u32 = limits.ast_node_max;
pub const token_bytes: u32 = @sizeOf(lexer.Token);

pub const Result = struct { stmts: u32, tokens: u32 };

/// Source bytes -> AST, script goal. Same pipeline the engine runs, minus
/// bytecode + execution. Gates source size exactly like engine.zig does.
pub fn lex_parse(arena: std.mem.Allocator, src: []const u8) !Result {
    if (src.len > limits.source_bytes_max) return error.SourceTooLarge;
    const toks = try lexer.tokenize(arena, src);
    const stmts = try parser.parse(arena, toks);
    return .{
        .stmts = @intCast(stmts.len),
        .tokens = @intCast(toks.len),
    };
}

/// Lexing + token-array materialization only, no parse. Isolates how much of
/// the parse pipeline is the tokenize pass (a lever a fused lexer would erase).
pub fn lex_only(arena: std.mem.Allocator, src: []const u8) !u32 {
    if (src.len > limits.source_bytes_max) return error.SourceTooLarge;
    const toks = try lexer.tokenize(arena, src);
    return @intCast(toks.len);
}

/// Same lexing work, streamed (no token array materialized). lex_only - lex_scan
/// = the write-side materialization cost a fused lexer reclaims for free.
pub fn lex_scan(arena: std.mem.Allocator, src: []const u8) !u32 {
    if (src.len > limits.source_bytes_max) return error.SourceTooLarge;
    return lexer.tokenize_scan(arena, src);
}

/// SoA probe: lex, hoist a dense kind array, then parse with the hot lookahead
/// scans reading the dense array. Includes the kind-array build cost (a
/// conservative test: a real SoA token array would get the dense kinds free).
pub fn lex_parse_soa(arena: std.mem.Allocator, src: []const u8) !Result {
    if (src.len > limits.source_bytes_max) return error.SourceTooLarge;
    const toks = try lexer.tokenize(arena, src);
    const kinds = try arena.alloc(lexer.TokenKind, toks.len);
    for (toks, 0..) |t, i| kinds[i] = t.kind;
    const stmts = try parser.parse_kinds(arena, toks, kinds);
    return .{
        .stmts = @intCast(stmts.len),
        .tokens = @intCast(toks.len),
    };
}

/// As lex_parse, but records the offending source offset into pos_out so a
/// harness can point at the exact construct the parser rejects.
pub fn lex_parse_probe(arena: std.mem.Allocator, src: []const u8, pos_out: *u32) !Result {
    if (src.len > limits.source_bytes_max) return error.SourceTooLarge;
    var ld: lexer.Diagnostic = .{};
    const toks = lexer.tokenize_diag(arena, src, &ld) catch |e| {
        pos_out.* = ld.pos;
        return e;
    };
    var pd: lexer.Diagnostic = .{};
    const stmts = parser.parse_diag(arena, toks, &pd) catch |e| {
        pos_out.* = pd.pos;
        return e;
    };
    return .{
        .stmts = @intCast(stmts.len),
        .tokens = @intCast(toks.len),
    };
}
