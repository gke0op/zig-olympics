const std = @import("std");

const EXHIBIT_SLUGS = [_][]const u8{
    "delaunay_voronoi",
    "gray_scott_pde",
    "verlet_cloth",
    "noise_fbm",
    "fabrik_ik",
    "gemini_showcase",
};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});

    // Core pure-Zig 0.17.0 binaries
    const grader_exe = b.addExecutable(.{
        .name = "grader",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/grader.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(grader_exe);

    const forge_exe = b.addExecutable(.{
        .name = "forge",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/forge.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(forge_exe);

    const radar_exe = b.addExecutable(.{
        .name = "radar",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/radar.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(radar_exe);

    const sync_exe = b.addExecutable(.{
        .name = "sync_site",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/sync_site.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(sync_exe);

    const serve_exe = b.addExecutable(.{
        .name = "serve",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/serve.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(serve_exe);

    const autopublish_exe = b.addExecutable(.{
        .name = "autopublish",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/autopublish.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(autopublish_exe);

    const corpus_exe = b.addExecutable(.{
        .name = "corpus_site",
        .root_module = b.createModule(.{
            .root_source_file = b.path("src/corpus_site.zig"),
            .target = target,
            .optimize = optimize,
        }),
    });
    b.installArtifact(corpus_exe);

    // Step: `zig build sync -- --source <olympics_dir>`
    const sync_step = b.step("sync", "Import read-only tournament telemetry, sanitize, compile WASM tests, and update README/data/docs/dataset");
    const run_sync = b.addRunArtifact(sync_exe);
    run_sync.addArg("--zig-exe");
    run_sync.addArg(b.graph.zig_exe);
    run_sync.addPassthruArgs();
    sync_step.dependOn(&run_sync.step);

    // Step: `zig build autopublish -- --source <olympics_dir> [--hf-repo <owner/dataset>]`
    const autopublish_step = b.step("autopublish", "Run read-only sync, leak audit, and conditional GitHub + Hugging Face publish");
    const run_autopublish = b.addRunArtifact(autopublish_exe);
    run_autopublish.addArg("--zig-exe");
    run_autopublish.addArg(b.graph.zig_exe);
    run_autopublish.addPassthruArgs();
    autopublish_step.dependOn(&run_autopublish.step);

    // Step: `zig build corpus -- --verified <batch_dir> [--verified <batch_dir> ...]`
    const corpus_step = b.step("corpus", "Import Hellanodikai verified batches into the Arena's living Verified Corpus (docs/data/corpus/)");
    const run_corpus = b.addRunArtifact(corpus_exe);
    run_corpus.addPassthruArgs();
    corpus_step.dependOn(&run_corpus.step);

    // Step: `zig build serve -- [--port 8080] [--dir docs]`
    const serve_step = b.step("serve", "Serve the local GitHub Pages Live Arena (docs/) using pure Zig 0.17.0");
    const run_serve = b.addRunArtifact(serve_exe);
    run_serve.addPassthruArgs();
    serve_step.dependOn(&run_serve.step);

    // Step: `zig build exhibits` — compile all 6 Tier 2 Argus-compatible freestanding WASM exhibits
    const exhibits_step = b.step("exhibits", "Compile all 6 Argus-compatible freestanding WASM32 visual exhibits into docs/wasm/exhibits/");
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .freestanding,
    });
    const update_exhibits = b.addUpdateSourceFiles();
    for (EXHIBIT_SLUGS) |slug| {
        const src_path = b.fmt("exhibits/{s}.zig", .{slug});
        const out_path = b.fmt("docs/wasm/exhibits/{s}.wasm", .{slug});
        const wasm_exe = b.addExecutable(.{
            .name = slug,
            .root_module = b.createModule(.{
                .root_source_file = b.path(src_path),
                .target = wasm_target,
                .optimize = .ReleaseFast,
                .strip = true,
            }),
        });
        wasm_exe.entry = .disabled;
        wasm_exe.rdynamic = true;
        wasm_exe.export_memory = true;
        update_exhibits.addCopyFileToSource(wasm_exe.getEmittedBin(), out_path);
    }
    exhibits_step.dependOn(&update_exhibits.step);

    // Step: `zig build test` — run all pure-Zig unit test suites
    const test_step = b.step("test", "Run all unit tests (grader, forge, serve, sync_site)");
    const test_sources = [_][]const u8{
        "src/grader.zig",
        "src/forge.zig",
        "src/radar.zig",
        "src/serve.zig",
        "src/sync_site.zig",
        "src/autopublish.zig",
        "src/corpus_site.zig",
    };
    for (test_sources) |src| {
        const t = b.addTest(.{
            .root_module = b.createModule(.{
                .root_source_file = b.path(src),
                .target = target,
                .optimize = .Debug,
            }),
        });
        const run_t = b.addRunArtifact(t);
        test_step.dependOn(&run_t.step);
    }
}
