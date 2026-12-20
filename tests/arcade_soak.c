/* Arcade soak test: runs headless arcade races through the macro_sim C API and checks that the item system is busy
 * (pickups, items used, hits) and that restarts do not leak. Run it under a leak checker:
 *
 *     zig build soak                                    (builds zig-out/bin/arcade_soak)
 *     valgrind --leak-check=full zig-out/bin/arcade_soak zig-out/bin
 *     (Windows: Visual Studio's Diagnostic Tools, or the debug CRT leak report of the Debug host)
 *
 * Exit code 0 = the items were used and the simulation survived several resets. */
#include <stdio.h>
#include <stdlib.h>
#include "macro_sim.h"

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : "zig-out/bin";
    const int races = argc > 2 ? atoi(argv[2]) : 3;
    const int steps = argc > 3 ? atoi(argv[3]) : 60 * 60; /* one minute per race at 60 Hz */
    MacroSimConfig config = {dir, "turbo_racers", 1, 60.0f};
    MacroSim* sim = macro_sim_create(&config);
    if (!sim) { fprintf(stderr, "macro_sim_create failed (game library in %s?)\n", dir); return 2; }
    /* 6 cars, 3 laps, no external agents, no player, default neural cars, slot 0, ARCADE */
    const float race[7] = {6, 3, 0, 0, -1, 0, 1};
    float total[5] = {0};
    for (int r = 0; r < races; ++r) {
        macro_sim_write(sim, "game.config", race, 7);
        macro_sim_reset(sim, (uint64_t)(r + 7));
        macro_sim_step(sim, steps);
        float stats[5] = {0};
        macro_sim_read(sim, "arcade.stats", stats, 5);
        printf("race %d: pickups %.0f, items used %.0f, hits %.0f, wrecks %.0f, knock-outs %.0f\n", r + 1, stats[0], stats[1], stats[2],
               stats[3], stats[4]);
        for (int i = 0; i < 5; ++i) { total[i] += stats[i]; }
    }
    macro_sim_destroy(sim);
    const int ok = total[0] > 0 && total[1] > 0 && total[2] > 0;
    printf(ok ? "arcade soak passed\n" : "arcade soak FAILED: the item system did nothing\n");
    return ok ? 0 : 1;
}
