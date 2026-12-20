#pragma once
#include "macro/core/Module.hpp"

namespace turbo {
/// Rendering (track mesh, speed guide, HUD, minimap), audio (synth engines, skids, SFX, music) and
/// camera behaviour. Every service is optional: in a headless simulation these systems do nothing.
void RegisterPresentation(macro::EngineContext& ctx);
struct GameState;
/// Frees the track's GPU objects (distance-field texture, material) before the game state goes away.
void ReleaseTrackField(macro::EngineContext& ctx, GameState& st);
} // namespace turbo
