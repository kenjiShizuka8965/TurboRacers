//! Turbo Racers build (Zig 0.17). The game is a shared library loaded by the MacroEngine host.
//!
//!   zig build run              build engine + game, launch the host with the game
//!   zig build --watch          rebuild the game library on every save -> the running host hot-reloads it
//!   zig build sim              headless smoke test through the macro_sim C API (no window/audio)
//!   zig build soak             headless arcade soak test (items, restarts; run the binary under valgrind for leaks)
//!   zig build train -- evolve  C++ trainer for the neural driver (imitate | evolve | bench | eval)
//!   zig build -Dtarget=x86_64-windows-gnu
const std = @import("std");

const cpp_flags = [_][]const u8{ "-std=c++20", "-Wall", "-Wextra", "-Wno-missing-field-initializers", "-fno-sanitize=undefined" };
const cpp_flags_web = cpp_flags ++ [_][]const u8{"-fno-exceptions"};

pub fn build(b: *std.Build) void {
    const target = b.standardTargetOptions(.{});
    const optimize = b.standardOptimizeOption(.{});
    const engine = b.dependency("macro_engine", .{
        .target = target,
        .optimize = optimize,
        .host_name = "TurboRacers", // the engine host, branded: loads turbo_racers without --game
        .default_game = "turbo_racers",
        .app_name = "Turbo Racers", // per-user folders: ~/.config/turbo-racers, %APPDATA%/MacroEngine/Turbo Racers, ...
        .host_modules = "input,physics,audio,render", // only what the game uses (no net); platform + media come with them
    });

    // ---- game library: links only macro_core; every other subsystem is reached via interfaces.
    const game = b.addLibrary(.{
        .name = "turbo_racers",
        .linkage = .dynamic,
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true, .link_libcpp = true, .pic = true }),
    });
    game.root_module.addCSourceFiles(.{
        .root = b.path("src"),
        .files = &.{ "AiDriver.cpp", "Arcade.cpp", "CarPhysics.cpp", "Game.cpp", "Menu.cpp", "NeuralDriver.cpp", "Presentation.cpp", "Race.cpp", "RlBridge.cpp", "Track.cpp" },
        .flags = &cpp_flags,
    });
    // Public (header-only) interfaces of the engine modules - no backend code is linked into the game.
    for ([_][]const u8{ "modules/render/include", "lib/gfx/include", "modules/audio/include", "modules/media/include", "modules/physics/include", "modules/input/include" }) |p|
        game.root_module.addIncludePath(engine.path(p));
    game.root_module.linkLibrary(engine.artifact("macro_core"));
    game.root_module.linkLibrary(engine.artifact("macro_gfx")); // materials are op graphs (only the graph builder is used)
    const install_game = b.addInstallArtifact(game, .{ .dest_dir = .{ .override = .bin } });
    b.getInstallStep().dependOn(&install_game.step);

    // ---- engine host + headless sim library from the engine package
    const host = engine.artifact("TurboRacers");
    b.installArtifact(host);
    const sim = engine.artifact("macro_sim");
    b.getInstallStep().dependOn(&b.addInstallArtifact(sim, .{ .dest_dir = .{ .override = .bin } }).step);
    b.installDirectory(.{ .source_dir = b.path("assets"), .install_dir = .bin, .install_subdir = "assets" });
    // The engine's own assets the host's modules use (engine://...): only those (none for this host: no UI, no VR)
    b.installDirectory(.{ .source_dir = engine.namedWriteFiles("engine_assets").getDirectory(), .install_dir = .bin, .install_subdir = "engine_assets" });
    // The licence notices of the engine and the libraries in it (required with every copy of the game)
    b.installDirectory(.{ .source_dir = engine.namedWriteFiles("licenses").getDirectory(), .install_dir = .bin, .install_subdir = "licenses" });

    // ---- zig build train -- <imitate|evolve|bench|eval> ...: the C++ trainer (tools/train/turbo_train.cpp).
    //      Links the headless simulation library directly; runs several simulations on the engine's job system.
    const train = b.addExecutable(.{
        .name = "turbo_train",
        .root_module = b.createModule(.{ .target = target, .optimize = if (optimize == .debug) .fast else optimize, .link_libc = true, .link_libcpp = true }),
    });
    train.root_module.addCSourceFiles(.{ .root = b.path("tools/train"), .files = &.{"turbo_train.cpp"}, .flags = &cpp_flags });
    train.root_module.addIncludePath(engine.path("apps/sim"));
    train.root_module.linkLibrary(engine.artifact("macro_core"));
    train.root_module.linkLibrary(sim);
    switch (target.result.os.tag) {
        .macos => train.root_module.addRPathSpecial("@executable_path"),
        .windows => {},
        else => train.root_module.addRPathSpecial("$ORIGIN"),
    }
    const install_train = b.addInstallArtifact(train, .{ .dest_dir = .{ .override = .bin } });
    b.getInstallStep().dependOn(&install_train.step);
    const train_run = b.addRunArtifact(train);
    train_run.step.dependOn(b.getInstallStep());
    train_run.setCwd(b.path(".")); // --out/--init paths are relative to the project
    train_run.addPassthruArgs();
    b.step("train", "Train / benchmark the neural driver: zig build train -- <imitate|evolve|bench|eval> [options]").dependOn(&train_run.step);

    // ---- zig build cartest: vehicle-dynamics bench (links the engine's physics module directly)
    const cartest = b.addExecutable(.{
        .name = "car_dynamics",
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true, .link_libcpp = true }),
    });
    cartest.root_module.addCSourceFiles(.{ .root = b.path("."), .files = &.{ "tests/car_dynamics.cpp", "src/CarPhysics.cpp" }, .flags = &cpp_flags });
    cartest.root_module.addIncludePath(engine.path("modules/physics/include"));
    cartest.root_module.linkLibrary(engine.artifact("macro_physics"));
    cartest.root_module.linkLibrary(engine.artifact("macro_core"));
    b.step("cartest", "Run the vehicle-dynamics bench").dependOn(&b.addRunArtifact(cartest).step);

    // ---- zig build soak: headless arcade races through the macro_sim C API (items used, restarts, no leaks under
    //      valgrind: valgrind --leak-check=full zig-out/bin/arcade_soak zig-out/bin)
    const soak = b.addExecutable(.{
        .name = "arcade_soak",
        .root_module = b.createModule(.{ .target = target, .optimize = optimize, .link_libc = true }),
    });
    soak.root_module.addCSourceFiles(.{ .root = b.path("tests"), .files = &.{"arcade_soak.c"}, .flags = &.{"-std=c11"} });
    soak.root_module.linkLibrary(sim);
    const install_soak = b.addInstallArtifact(soak, .{ .dest_dir = .{ .override = .bin } });
    const soak_run = b.addRunArtifact(soak);
    soak_run.step.dependOn(b.getInstallStep());
    soak_run.step.dependOn(&install_soak.step);
    soak_run.addArg("zig-out/bin"); // default install prefix, relative to the project folder
    soak_run.setCwd(b.path("."));
    b.step("soak", "Headless arcade soak test (item system + restarts)").dependOn(&soak_run.step);

    // ---- zig build web: WebAssembly build (no Emscripten). Output: zig-out/web/{index.html, macro_web.js,
    //      turbo_racers.wasm, assets/}. Serve the folder over HTTP, e.g. `python -m http.server -d zig-out/web`.
    // SIMD128 is supported by every current browser; Simd.hpp's 8-wide vectors lower to pairs of v128 ops.
    const wasm_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .wasi,
        .cpu_features_add = std.Target.wasm.featureSet(&.{.simd128}),
    });
    const web_optimize: std.builtin.OptimizeMode = if (optimize == .debug) .small else optimize;
    const web_engine = b.dependency("macro_engine", .{ .target = wasm_target, .optimize = web_optimize });
    const web = b.addExecutable(.{
        .name = "turbo_racers",
        .root_module = b.createModule(.{ .target = wasm_target, .optimize = web_optimize, .link_libc = true, .link_libcpp = true }),
    });
    web.wasi_exec_model = .reactor; // no main(): the page drives the engine through exported functions
    web.entry = .disabled;
    web.rdynamic = true;
    web.initial_memory = 64 * 1024 * 1024;
    web.max_memory = 512 * 1024 * 1024;
    web.root_module.addCSourceFiles(.{
        .root = b.path("src"),
        .files = &.{ "AiDriver.cpp", "Arcade.cpp", "CarPhysics.cpp", "Game.cpp", "Menu.cpp", "NeuralDriver.cpp", "Presentation.cpp", "Race.cpp", "RlBridge.cpp", "Track.cpp" },
        .flags = &cpp_flags_web,
    });
    web.root_module.addCSourceFile(.{ .file = web_engine.path("apps/web/web_main.cpp"), .flags = &cpp_flags_web });
    for ([_][]const u8{ "core/include", "runtime/include", "modules/platform/include", "modules/render/include", "lib/gfx/include", "modules/audio/include", "modules/media/include", "modules/physics/include", "modules/input/include" }) |p|
        web.root_module.addIncludePath(web_engine.path(p));
    for ([_][]const u8{ "macro_runtime", "macro_platform", "macro_input", "macro_physics", "macro_audio", "macro_media", "macro_render", "macro_gfx", "macro_core" }) |lib|
        web.root_module.linkLibrary(web_engine.artifact(lib));
    const web_step = b.step("web", "Build the WebAssembly version into zig-out/web");
    web_step.dependOn(&b.addInstallArtifact(web, .{ .dest_dir = .{ .override = .{ .custom = "web" } } }).step);

    // Threaded variant (turbo_racers_mt.wasm): atomics + a shared, imported memory. The page loads it when it
    // is cross-origin isolated; each Web Worker instantiates it against the same memory (macro_web.js).
    const wasm_mt_target = b.resolveTargetQuery(.{
        .cpu_arch = .wasm32,
        .os_tag = .wasi,
        .cpu_features_add = std.Target.wasm.featureSet(&.{ .simd128, .atomics, .bulk_memory }),
    });
    const web_mt_engine = b.dependency("macro_engine", .{ .target = wasm_mt_target, .optimize = web_optimize });
    const web_mt = b.addExecutable(.{
        .name = "turbo_racers_mt",
        .root_module = b.createModule(.{ .target = wasm_mt_target, .optimize = web_optimize, .link_libc = true, .link_libcpp = true }),
    });
    web_mt.wasi_exec_model = .reactor;
    web_mt.entry = .disabled;
    web_mt.rdynamic = true;
    web_mt.import_memory = true;
    web_mt.shared_memory = true;
    web_mt.initial_memory = web.initial_memory; // must match MacroWeb.start's initialPages / maximumPages
    web_mt.max_memory = web.max_memory;
    web_mt.root_module.addCSourceFiles(.{
        .root = b.path("src"),
        .files = &.{ "AiDriver.cpp", "Arcade.cpp", "CarPhysics.cpp", "Game.cpp", "Menu.cpp", "NeuralDriver.cpp", "Presentation.cpp", "Race.cpp", "RlBridge.cpp", "Track.cpp" },
        .flags = &cpp_flags_web,
    });
    web_mt.root_module.addCSourceFile(.{ .file = web_mt_engine.path("apps/web/web_main.cpp"), .flags = &cpp_flags_web });
    for ([_][]const u8{ "core/include", "runtime/include", "modules/platform/include", "modules/render/include", "lib/gfx/include", "modules/audio/include", "modules/media/include", "modules/physics/include", "modules/input/include" }) |p|
        web_mt.root_module.addIncludePath(web_mt_engine.path(p));
    for ([_][]const u8{ "macro_runtime", "macro_platform", "macro_input", "macro_physics", "macro_audio", "macro_media", "macro_render", "macro_gfx", "macro_core" }) |lib|
        web_mt.root_module.linkLibrary(web_mt_engine.artifact(lib));
    web_step.dependOn(&b.addInstallArtifact(web_mt, .{ .dest_dir = .{ .override = .{ .custom = "web" } } }).step);
    web_step.dependOn(&b.addInstallFileWithDir(b.path("tools/serve_web.py"), .{ .custom = "web" }, "serve_web.py").step);
    web_step.dependOn(&b.addInstallFileWithDir(web_engine.path("apps/web/index.html"), .{ .custom = "web" }, "index.html").step);
    web_step.dependOn(&b.addInstallFileWithDir(web_engine.path("apps/web/macro_web.js"), .{ .custom = "web" }, "macro_web.js").step);
    web_step.dependOn(&b.addInstallFileWithDir(web_engine.path("apps/web/macro_webgpu.js"), .{ .custom = "web" }, "macro_webgpu.js").step);
    web_step.dependOn(&b.addInstallDirectory(.{ .source_dir = b.path("assets"), .install_dir = .{ .custom = "web" }, .install_subdir = "assets" }).step);

    // ---- zig build run
    const run = b.addRunArtifact(host);
    run.step.dependOn(b.getInstallStep());
    run.addArgs(&.{ "--game", "turbo_racers", "--dir", "." });
    run.setCwd(b.path("zig-out/bin")); // default install prefix
    b.step("run", "Build and run Turbo Racers").dependOn(&run.step);

    // ---- zig build sim: headless run of the game through the host's --headless mode
    const sim_run = b.addRunArtifact(host);
    sim_run.step.dependOn(b.getInstallStep());
    sim_run.addArgs(&.{ "--game", "turbo_racers", "--headless", "--no-hot-reload", "--seed", "42", "--dir", "." });
    sim_run.setCwd(b.path("zig-out/bin"));
    b.step("sim", "Run the game headless (physics + game logic only)").dependOn(&sim_run.step);
}
