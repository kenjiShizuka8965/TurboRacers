#pragma once
// Menus: the start menu (SIM RACE / ARCADE / SETTINGS / EXIT, over an attract-mode race), the pause menu (Esc, P or
// Start; pauses the race), settings, and the end-of-race menu (results or game over). Arrows / D-pad / stick / mouse
// navigate, Enter / Cross / click selects, left-right / click on a bar changes a value. Settings persist in
// config://settings.txt (the OS settings folder, see MacroEngine runtime/UserFolders.hpp; IndexedDB on the Web).
#include <cstdint>
#include "macro/core/Module.hpp"

namespace macro {
class IInput;
class IRenderer2D;
} // namespace macro

namespace turbo {

struct GameState;
struct RaceState;

struct GameSettings {
    int masterVolume = 8;  ///< 0..10
    int musicVolume = 6;   ///< 0..10
    int effectsVolume = 8; ///< 0..10 (effects and UI sounds)
    int fpsLimit = 0;      ///< frames per second, 0 = unlimited (EngineConfig::maxFps)
};

enum class MenuScreen : std::uint8_t { Closed, Title, Pause, Settings, End };

struct MenuState {
    MenuScreen screen = MenuScreen::Closed;
    MenuScreen settingsReturn = MenuScreen::Pause; ///< where BACK in the settings goes
    bool endDismissed = false; ///< the end menu was closed for this race (shown once)
    int selected = 0;
    bool loaded = false; ///< settings read from disk once per session
    int stickDirection = 0; ///< last left-stick direction (menu moves on changes only)
};

/// Defines the menu's input actions.
void DefineMenuActions(macro::IInput& input);
/// Reads user://settings.txt (once) and applies the audio volumes.
void LoadSettings(macro::EngineContext& ctx, GameState& state);
/// Publishes the bus volumes for the current settings.
void ApplyAudioSettings(macro::EngineContext& ctx, const GameState& state);
/// Opens/closes the menu and handles navigation. Returns true while the menu has the input focus
/// (gameplay commands should then be ignored).
bool UpdateMenu(macro::EngineContext& ctx, GameState& state, RaceState& race, macro::IInput& input);
/// Shows a menu screen with its first item selected.
void OpenMenu(GameState& state, MenuScreen screen);
/// Draws the menu (canvas space, above the HUD) when it is open.
void DrawMenu(macro::EngineContext& ctx, macro::IRenderer2D& r, const GameState& state, const RaceState& race);

} // namespace turbo
