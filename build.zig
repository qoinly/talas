const std = @import("std");

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // The backend selector, defaulting to the register VM: true routes the engine through the
    // register VM (the default backend), false through the stack VM (kept as the always-green
    // byte-identical oracle). The engine reads it via the `build_options` import and picks the
    // compiler+VM with a COMPTIME branch, so the unused backend is dead-stripped (the stack VM
    // only links into a -Dregister_vm=false build).
    const register_vm = b.option(
        bool,
        "register_vm",
        "Route the engine through the register VM (default) or, when false, the stack VM oracle",
    ) orelse true;
    const test_filter = b.option(
        []const u8,
        "test_filter",
        "Run only tests whose name contains this text",
    );
    const test_filters: []const []const u8 = if (test_filter) |filter| &.{filter} else &.{};
    const build_options = b.addOptions();
    build_options.addOption(bool, "register_vm", register_vm);
    const build_options_mod = build_options.createModule();

    // The engine library: hosts import this `talas` module, never a core file by
    // relative path (the engine/host wall is structural).
    const mod = b.addModule("talas", .{
        .root_source_file = b.path("src/root.zig"),
        .target = target,
    });
    // engine.zig (inside this module) imports `build_options` for the backend branch.
    mod.addImport("build_options", build_options_mod);

    if (target.result.os.tag == .freestanding) {
        const engine_obj = b.addObject(.{
            .name = "talas_engine",
            .root_module = b.createModule(.{
                .root_source_file = b.path("src/root.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "build_options", .module = build_options_mod }},
            }),
        });
        b.getInstallStep().dependOn(
            &b.addInstallFile(engine_obj.getEmittedBin(), "lib/talas_engine.o").step,
        );
    } else {
        // The CLI host.
        const exe = b.addExecutable(.{
            .name = "talas",
            .root_module = b.createModule(.{
                .root_source_file = b.path("hosts/cli/main.zig"),
                .target = target,
                .optimize = optimize,
                .imports = &.{.{ .name = "talas", .module = mod }},
            }),
        });
        b.installArtifact(exe);

        const run_cmd = b.addRunArtifact(exe);
        run_cmd.step.dependOn(b.getInstallStep());
        run_cmd.addPassthruArgs();
        const run_step = b.step("run", "Run the demo harness");
        run_step.dependOn(&run_cmd.step);
    }

    // The engine-core test aggregator. It compiles engine.zig directly (not through the
    // `talas` module), so it needs its own `build_options` import for the backend branch.
    const tests_mod = b.createModule(.{
        .root_source_file = b.path("src/tests.zig"),
        .target = target,
        .optimize = optimize,
    });
    tests_mod.addImport("build_options", build_options_mod);
    const tests = b.addTest(.{ .root_module = tests_mod, .filters = test_filters });
    const run_tests = b.addRunArtifact(tests);
    const test_step = b.step("test", "Run all tests");
    test_step.dependOn(&run_tests.step);

    // The arg parser's unit tests (std-only, no engine import).
    const args_test = b.addTest(.{
        .filters = test_filters,
        .root_module = b.createModule(.{
            .root_source_file = b.path("hosts/cli/args.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    test_step.dependOn(&b.addRunArtifact(args_test).step);

    // The line editor's unit tests; it imports the `talas` module for the lexer
    // oracle the syntax highlighter rides on.
    const editor_test = b.addTest(.{
        .filters = test_filters,
        .root_module = b.createModule(.{
            .root_source_file = b.path("hosts/cli/line_editor.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "talas", .module = mod }},
        }),
    });
    test_step.dependOn(&b.addRunArtifact(editor_test).step);

    const module_files_test = b.addTest(.{
        .filters = test_filters,
        .root_module = b.createModule(.{
            .root_source_file = b.path("hosts/cli/module_files.zig"),
            .target = target,
            .optimize = optimize,
            .imports = &.{.{ .name = "talas", .module = mod }},
        }),
    });
    test_step.dependOn(&b.addRunArtifact(module_files_test).step);

    // The bench host, ReleaseFast regardless of the top-level optimize flag so the
    // numbers always reflect optimized code. The .js fixtures live in testdata/
    // (outside the host's package tree), so they are supplied as named embeds.
    const bench_mod = b.createModule(.{
        .root_source_file = b.path("hosts/bench/main.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "talas", .module = mod }},
    });
    bench_mod.addAnonymousImport("xbench_script.js", .{
        .root_source_file = b.path("testdata/bench/xbench_script.js"),
    });
    bench_mod.addAnonymousImport("xbench_loop.js", .{
        .root_source_file = b.path("testdata/bench/xbench_loop.js"),
    });
    const bench_exe = b.addExecutable(.{ .name = "bench", .root_module = bench_mod });
    const run_bench = b.addRunArtifact(bench_exe);
    const bench_step = b.step("bench", "Run engine benchmarks (ReleaseFast)");
    bench_step.dependOn(&run_bench.step);

    const xbench_mod = b.createModule(.{
        .root_source_file = b.path("hosts/bench/xbench.zig"),
        .target = target,
        .optimize = .ReleaseFast,
        .imports = &.{.{ .name = "talas", .module = mod }},
    });
    xbench_mod.addAnonymousImport("xbench_script.js", .{
        .root_source_file = b.path("testdata/bench/xbench_script.js"),
    });
    const xbench = b.addExecutable(.{ .name = "xbench", .root_module = xbench_mod });
    const xbench_step = b.step("xbench", "Build the cross-engine bench runner (ReleaseFast)");
    xbench_step.dependOn(&b.addInstallArtifact(xbench, .{}).step);

    // The test262 conformance runner host. It runs tests in-process on the engine,
    // so it imports the `talas` module; `build_options` lets it name the backend.
    // ReleaseFast regardless of the top-level optimize flag (like the bench hosts):
    // it feeds the engine ~53k arbitrary corpus inputs, and the engine's debug
    // asserts treat out-of-subset input as fatal (e.g. an empty-string property key
    // trips an atom-intern assert), which would abort the run mid-corpus. ReleaseFast
    // compiles those asserts out so the run completes; the categorization depends only
    // on run_script's returned error, so the optimize level does not change a verdict.
    const test262 = b.addExecutable(.{
        .name = "test262",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/test262/main.zig"),
            .target = target,
            .optimize = .ReleaseFast,
            .imports = &.{
                .{ .name = "talas", .module = mod },
                .{ .name = "build_options", .module = build_options_mod },
            },
        }),
    });
    const test262_step = b.step("test262", "Build the test262 conformance runner");
    test262_step.dependOn(&b.addInstallArtifact(test262, .{}).step);

    // The request-script corpus runner (tools/corpus): runs real-world Postman-style scripts on
    // the backend -Dregister_vm selects (tools/corpus/run.sh runs both and compares). ReleaseSafe: corpus scripts are ordinary programs, and a
    // safety check that fires is a finding.
    const corpus = b.addExecutable(.{
        .name = "corpus",
        .root_module = b.createModule(.{
            .root_source_file = b.path("tools/corpus/main.zig"),
            .target = target,
            .optimize = .ReleaseSafe,
            .imports = &.{
                .{ .name = "talas", .module = mod },
                .{ .name = "build_options", .module = build_options_mod },
            },
        }),
    });
    const corpus_step = b.step("corpus", "Build the request-script corpus runner");
    corpus_step.dependOn(&b.addInstallArtifact(corpus, .{}).step);
}
