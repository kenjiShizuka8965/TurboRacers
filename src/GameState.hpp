#pragma once
// Per-world runtime caches owned by the game library. Unlike components these may hold heap data,
// because they are *derived*: on hot reload they are dropped and rebuilt from World data (track seed,
// car entities), so nothing is lost. Keyed by World* so many headless simulations can share one DLL.
#include <array>
#include <memory>
#include <unordered_map>
#include <vector>
#include "Components.hpp"
#include "Menu.hpp"
#include "Track.hpp"
#include "macro/audio/IAudioDevice.hpp"
#include "macro/audio/AudioAssets.hpp"
#include "macro/core/Module.hpp"
#include "macro/core/render/RenderTypes.hpp"
#include "macro/core/render/Texture.hpp"

namespace turbo {

struct GameState {
    Track track;
    std::uint64_t trackSeed = 0;
    // presentation caches (absent in headless runs)
    /// The track is drawn by one material from a distance-field texture (see Presentation.cpp).
    struct TrackField {
        macro::TextureId texture{};
        macro::TextureId constants{}; ///< 2x1 RGBA16F: start line centre / normal
        macro::ShaderId material{};
        macro::Rect bounds{};
        std::uint64_t seed = 0; ///< track the texture was built for (0 = none)
    } trackField;
    bool restartRequested = false;
    bool restartSameTrack = false;          ///< restart on the current track (otherwise a new one)
    GameMode nextMode = GameMode::Sim;      ///< mode of the next race built (start menu / restart)
    /// Arcade counters for tests and tools (channel "arcade.stats"): pickups, items used, hits, wrecks, knock-outs.
    std::array<float, 5> arcadeStats{};
    std::array<double, 16> lastImpactSound{}; ///< per-car crash-sound cooldown
    std::vector<std::unique_ptr<macro::ISynthVoice>> engineVoices; ///< one per car
    std::unique_ptr<macro::ISynthVoice> skidVoice;
    macro::TextureHandle carTexture{};
    macro::SoundHandle crashSound{}, beepSound{}, goSound{};
    macro::SoundHandle pickupSound{}, launchSound{}, boostSound{}, explosionSound{}, splatSound{}, shieldSound{}; ///< arcade
    macro::MusicHandle music{};
    macro::AssetId neuralModel = macro::kInvalidAsset; ///< AssetHandle<NeuralNetwork>::id (driver.mnn)
    /// Last decision of the player's network (autopilot), for the F3 gizmo view.
    struct NeuralTrace {
        bool valid = false;
        std::vector<float> input;
        std::vector<std::vector<float>> activations; ///< one vector per layer (hidden..., output)
    } neuralTrace;
    float fps = 0.0f; ///< frames per second shown on the HUD (frames counted over the last half second)
    float fpsTime = 0.0f; ///< seconds counted towards the next fps value
    int fpsFrames = 0;    ///< frames counted towards the next fps value
    GameSettings settings; ///< menu options (config://settings.txt)
    MenuState menu;
    std::vector<macro::Entity> autonomousScratch; ///< AI / neural cars decided in parallel each step
};

GameState& StateFor(macro::EngineContext& ctx);
void DropState(macro::EngineContext& ctx);

} // namespace turbo
