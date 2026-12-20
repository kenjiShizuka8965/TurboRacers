// Turbo Racers - game module entry point. Built as a shared library and loaded (and hot-reloaded)
// by the MacroEngine host, or by macro_sim for headless reinforcement learning.
#include <memory>
#include <unordered_map>
#include "Components.hpp"
#include "GameState.hpp"
#include "NeuralDriver.hpp"
#include "Presentation.hpp"
#include "Race.hpp"
#include "macro/audio/AudioAssets.hpp"
#include "macro/core/GameModule.hpp"
#include "macro/core/input/IInput.hpp"
#include "macro/core/render/IRenderer2D.hpp"
#include "macro/core/render/Texture.hpp"

namespace turbo {

using namespace macro;

namespace {
// Derived caches per World (several simulations can share one loaded library).
std::unordered_map<const World*, std::unique_ptr<GameState>> g_states;

void LoadAssets(EngineContext& ctx, GameState& st) {
    st.carTexture = ctx.assets->Load<Texture>("game://textures/car.png");
    st.crashSound = ctx.assets->Load<SoundClip>("game://sounds/crash.wav");
    st.beepSound = ctx.assets->Load<SoundClip>("game://sounds/beep.wav");
    st.goSound = ctx.assets->Load<SoundClip>("game://sounds/go.wav");
    st.music = ctx.assets->Load<MusicClip>("game://music/loop.wav");
    st.pickupSound = ctx.assets->Load<SoundClip>("game://sounds/pickup.wav");
    st.launchSound = ctx.assets->Load<SoundClip>("game://sounds/launch.wav");
    st.boostSound = ctx.assets->Load<SoundClip>("game://sounds/boost.wav");
    st.explosionSound = ctx.assets->Load<SoundClip>("game://sounds/explosion.wav");
    st.splatSound = ctx.assets->Load<SoundClip>("game://sounds/splat.wav");
    st.shieldSound = ctx.assets->Load<SoundClip>("game://sounds/shield.wav");
}

constexpr std::uint64_t kLayoutHash = ComponentLayoutHash<Car, CarControls, CarSpec, AiDriver, RlAgent, RaceState, TrackBody, NeuralDriver, ArcadeCar, ItemCrate,
                                                            CrateRespawn, Projectile, OilSlick>();

bool OnLoad(EngineContext* ctx, bool isReload) {
    GameState& st = StateFor(*ctx);
    RegisterNeuralAssets(*ctx); // game-defined asset type: the engine's AssetManager is extended, not modified
    st.neuralModel = ctx->assets->Load<NeuralNetwork>("game://models/driver.mnn").id;
    if (ctx->services->Has<IRenderer2D>() || ctx->services->Has<IAudioDevice>()) { LoadAssets(*ctx, st); }
    DefinePlayerActions(*ctx);
    if (const RaceState* race = ctx->world->GetResource<RaceState>(); isReload && race) {
        // Hot reload: world (cars, physics bodies, race) is intact - only rebuild derived caches.
        st.track.Generate(race->trackSeed);
        st.trackSeed = race->trackSeed;
        st.trackField.seed = 0; // rebuild the track's distance field for this library's renderer state
        ctx->log->Info("TurboRacers", "Resumed race after hot reload (track seed {}) [v2]", race->trackSeed);
    } else {
        BuildRace(*ctx, st, ctx->config && ctx->config->seed ? ctx->config->seed : ctx->random->NextU32() + 1ull);
        if (ctx->services->Has<IInput>()) { OpenMenu(st, MenuScreen::Title); } // a player: start at the title (race frozen behind it)
    }
    RegisterGameSystems(*ctx);
    RegisterPresentation(*ctx);
    return true;
}

void OnUnload(EngineContext* ctx, bool) {
    UnregisterNeuralAssets(*ctx); // loader code is in this library
    ReleaseTrackField(*ctx, StateFor(*ctx)); // GPU objects owned by the game state
    DropState(*ctx);
}

void OnReset(EngineContext* ctx, std::uint64_t seed) {
    GameState& st = StateFor(*ctx);
    st.engineVoices.clear();
    st.skidVoice.reset();
    BuildRace(*ctx, st, seed); // engine already published WorldResetEvent and cleared the world
}

const GameModuleApi kApi{kGameAbiVersion, "Turbo Racers", kLayoutHash, &OnLoad, &OnUnload, &OnReset};
} // namespace

GameState& StateFor(EngineContext& ctx) {
    auto& slot = g_states[ctx.world];
    if (!slot) { slot = std::make_unique<GameState>(); }
    return *slot;
}

void DropState(EngineContext& ctx) { g_states.erase(ctx.world); }

} // namespace turbo

MACRO_GAME_ENTRY(turbo::kApi)
