#include "Menu.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <string>
#include "Components.hpp"
#include "GameState.hpp"
#include "macro/audio/AudioComponents.hpp"
#include "macro/core/FileSystem.hpp"
#include "macro/core/Format.hpp"
#include "macro/core/PlatformEvents.hpp"
#include "macro/core/Units.hpp"
#include "macro/core/input/IInput.hpp"
#include "macro/core/render/IRenderer2D.hpp"

using namespace macro;
using namespace macro::literals;

namespace turbo {
namespace {

constexpr ReferenceResolution kRef{1920, 1080};
using Ui = Canvas<kRef>;
constexpr float kItemText = Ui::Height(30_px);
constexpr float kItemStep = Ui::Height(52_px);
constexpr float kItemsTop = Ui::Height(760_px);
constexpr float kValueX = Ui::Width(1130_px);
constexpr Vec2 kPanelCenter = Ui::Point(960_px, 520_px);
constexpr Vec2 kPanelSize = Ui::Size(900_px, 760_px);
constexpr float kBarWidth = Ui::Width(200_px);
constexpr float kRowMid = Ui::Height(15_px); ///< text is placed by its top edge; rows are centred this far below
constexpr std::int16_t kLayer = 160;
constexpr float kMusicBase = 0.35f; ///< the music is mixed this much below the effects at full volume

enum class Item {
    Sim, Arcade, Settings, Resume, Restart, NewTrack, MainMenu, Quit,                // actions
    Master, Music, Effects, FpsLimit, Fullscreen, Guide, Gizmos, Autopilot, Back,    // settings
};

struct Entry {
    Item item;
    const char* label;
};

constexpr int kMaxItems = 9;

/// The items of a screen. EXIT / QUIT only where the program can close itself (not in a browser tab).
int Items(MenuScreen screen, bool canQuit, std::array<Entry, kMaxItems>& out) {
    int n = 0;
    auto add = [&](Item item, const char* label) { out[static_cast<std::size_t>(n++)] = {item, label}; };
    switch (screen) {
        case MenuScreen::Title:
            add(Item::Sim, "SIM RACE");
            add(Item::Arcade, "ARCADE");
            add(Item::Settings, "SETTINGS");
            if (canQuit) { add(Item::Quit, "EXIT"); }
            break;
        case MenuScreen::Pause:
            add(Item::Resume, "RESUME");
            add(Item::Settings, "SETTINGS");
            add(Item::Restart, "RESTART RACE");
            add(Item::NewTrack, "NEW TRACK");
            add(Item::MainMenu, "MAIN MENU");
            if (canQuit) { add(Item::Quit, "QUIT"); }
            break;
        case MenuScreen::Settings:
            add(Item::Master, "MASTER VOLUME");
            add(Item::Music, "MUSIC VOLUME");
            add(Item::Effects, "EFFECTS VOLUME");
            add(Item::FpsLimit, "FPS LIMIT");
            add(Item::Fullscreen, "TOGGLE FULLSCREEN");
            add(Item::Guide, "SPEED GUIDE");
            add(Item::Gizmos, "DRIVER GIZMOS");
            add(Item::Autopilot, "AUTOPILOT");
            add(Item::Back, "BACK");
            break;
        case MenuScreen::End:
            add(Item::Restart, "RESTART RACE");
            add(Item::NewTrack, "NEW TRACK");
            add(Item::MainMenu, "MAIN MENU");
            break;
        default: break;
    }
    return n;
}

/// Where a screen's panel and rows are (canvas units). The end menu sits under the results table.
struct Layout {
    Vec2 center;
    Vec2 size;
    float itemsTop;
};
Layout LayoutOf(MenuScreen screen) {
    if (screen == MenuScreen::End) { return {Ui::Point(960_px, 140_px), Ui::Size(640_px, 200_px), Ui::Height(208_px)}; }
    if (screen == MenuScreen::Title) { return {Ui::Point(960_px, 420_px), Ui::Size(640_px, 330_px), Ui::Height(540_px)}; }
    return {kPanelCenter, kPanelSize, kItemsTop};
}

int* VolumeOf(GameSettings& s, Item item) {
    switch (item) {
        case Item::Master: return &s.masterVolume;
        case Item::Music: return &s.musicVolume;
        case Item::Effects: return &s.effectsVolume;
        default: return nullptr;
    }
}

/// FPS limit steps (Minecraft-style slider): common display rates, then unlimited (0).
constexpr std::array<int, 10> kFpsSteps{30, 60, 75, 90, 120, 144, 165, 240, 360, 0};

int FpsStepIndex(int fps) {
    for (std::size_t i = 0; i < kFpsSteps.size(); ++i) { if (kFpsSteps[i] == fps) { return static_cast<int>(i); } }
    return static_cast<int>(kFpsSteps.size()) - 1;
}

void ApplyFpsLimit(EngineContext& ctx, const GameState& state) {
    if (ctx.config) { ctx.config->maxFps = state.settings.fpsLimit; }
}

bool CanQuit(const EngineContext& ctx) { return !ctx.config || ctx.config->canQuit; }

void SaveSettings(EngineContext& ctx, const GameState& state) {
    if (!ctx.files) { return; }
    const GameSettings& s = state.settings;
    ctx.files->WriteText(Uri("config://settings.txt"),
                         Format("master_volume={}\nmusic_volume={}\neffects_volume={}\nfps_limit={}\n", s.masterVolume, s.musicVolume,
                                s.effectsVolume, s.fpsLimit));
}

void SetPaused(EngineContext& ctx, RaceState& race, bool paused) {
    // Engine-level pause: time scale 0 stops every fixed step (physics, AI, race clock); input, audio
    // updates and rendering keep running.
    if (race.paused != paused) { // the music pauses with the race and continues where it stopped
        if (paused) { ctx.events->Publish(PauseMusicEvent{}); } else { ctx.events->Publish(ResumeMusicEvent{}); }
    }
    race.paused = paused;
    if (ctx.config) { ctx.config->timeScale = paused ? 0.0f : 1.0f; }
}

/// The menu item under the mouse pointer, or -1.
int ItemAtPointer(EngineContext& ctx, IInput& input, int count, const Layout& layout) {
    IRenderer2D* r = ctx.services->Get<IRenderer2D>();
    if (!r) { return -1; }
    const Vec2 window = input.WindowSize(), viewport = r->ViewportPixels();
    if (window.x <= 0.0f || window.y <= 0.0f) { return -1; }
    const Vec2 pixels{input.MousePosition().x * viewport.x / window.x, input.MousePosition().y * viewport.y / window.y}; // HiDPI
    const Vec2 p = r->Canvas().ToNorm(pixels);
    if (p.x < layout.center.x - layout.size.x * 0.5f || p.x > layout.center.x + layout.size.x * 0.5f) { return -1; }
    for (int i = 0; i < count; ++i) {
        const float mid = layout.itemsTop - kItemStep * static_cast<float>(i) - kRowMid;
        if (p.y <= mid + kItemStep * 0.5f && p.y > mid - kItemStep * 0.5f) { return i; }
    }
    return -1;
}

} // namespace

void DefineMenuActions(IInput& input) {
    using B = InputBinding;
    for (const ActionDesc& a : {
             ActionDesc{"MenuUp", ActionType::Button, {B::FromKey(Key::Up), B::FromKey(Key::W), B::FromGamepadButton(GamepadButton::DpadUp)}, 0.0f, 1.0f},
             ActionDesc{"MenuDown", ActionType::Button, {B::FromKey(Key::Down), B::FromKey(Key::S), B::FromGamepadButton(GamepadButton::DpadDown)}, 0.0f, 1.0f},
             ActionDesc{"MenuLeft", ActionType::Button, {B::FromKey(Key::Left), B::FromKey(Key::A), B::FromGamepadButton(GamepadButton::DpadLeft)}, 0.0f, 1.0f},
             ActionDesc{"MenuRight", ActionType::Button, {B::FromKey(Key::Right), B::FromKey(Key::D), B::FromGamepadButton(GamepadButton::DpadRight)}, 0.0f, 1.0f},
             ActionDesc{"MenuSelect", ActionType::Button, {B::FromKey(Key::Enter), B::FromKey(Key::Space), B::FromGamepadButton(GamepadButton::South), B::FromMouse(MouseButton::Left)}, 0.0f, 1.0f},
             ActionDesc{"MenuBack", ActionType::Button, {B::FromKey(Key::Escape), B::FromGamepadButton(GamepadButton::East)}, 0.0f, 1.0f},
         }) {
        input.DefineAction(a);
    }
}

void LoadSettings(EngineContext& ctx, GameState& state) {
    if (state.menu.loaded) { return; }
    state.menu.loaded = true;
    if (ctx.files) {
        // config:// is the OS settings folder (e.g. ~/.config/turbo-racers). Builds before Dec 2026 kept the file
        // next to the game (bin://user/settings.txt): read that once if there is nothing newer.
        auto text = ctx.files->ReadText(Uri("config://settings.txt"));
        if (!text) { text = ctx.files->ReadText(Uri("bin://user/settings.txt")); }
        if (text) {
            GameSettings& s = state.settings;
            int v = 0;
            std::size_t start = 0;
            while (start < text->size()) { // one key=value per line; unknown or malformed lines are ignored
                const std::size_t end = std::min(text->find('\n', start), text->size());
                const std::string line = text->substr(start, end - start);
                start = end + 1;
                auto read = [&](const char* key, int& out) {
                    if (std::sscanf(line.c_str(), (std::string(key) + "=%d").c_str(), &v) == 1) { out = std::clamp(v, 0, 10); }
                };
                read("master_volume", s.masterVolume);
                read("music_volume", s.musicVolume);
                read("effects_volume", s.effectsVolume);
                if (std::sscanf(line.c_str(), "fps_limit=%d", &v) == 1) { s.fpsLimit = kFpsSteps[static_cast<std::size_t>(FpsStepIndex(v))]; }
            }
        }
    }
    // --max-fps on the command line wins over the saved setting (and becomes it).
    if (ctx.config && ctx.config->maxFps > 0) { state.settings.fpsLimit = ctx.config->maxFps; }
    ApplyAudioSettings(ctx, state);
    ApplyFpsLimit(ctx, state);
}

void ApplyAudioSettings(EngineContext& ctx, const GameState& state) {
    const GameSettings& s = state.settings;
    ctx.events->Publish(SetBusVolumeEvent{AudioBus::Master, static_cast<float>(s.masterVolume) / 10.0f});
    ctx.events->Publish(SetBusVolumeEvent{AudioBus::Music, kMusicBase * static_cast<float>(s.musicVolume) / 10.0f});
    ctx.events->Publish(SetBusVolumeEvent{AudioBus::Sfx, static_cast<float>(s.effectsVolume) / 10.0f});
    ctx.events->Publish(SetBusVolumeEvent{AudioBus::Ui, static_cast<float>(s.effectsVolume) / 10.0f});
}

/// Text centred on x = `centerX` (canvas units).
static void DrawCentered(IRenderer2D& r, std::string_view text, float centerX, float y, float height, Color color, std::int16_t layer) {
    r.DrawText(text, {centerX - r.MeasureText(text, height) * 0.5f, y}, height, color, layer);
}

void OpenMenu(GameState& state, MenuScreen screen) {
    state.menu.screen = screen;
    state.menu.selected = 0;
}

bool UpdateMenu(EngineContext& ctx, GameState& state, RaceState& race, IInput& input) {
    MenuState& m = state.menu;
    const bool canQuit = CanQuit(ctx);
    if (m.screen == MenuScreen::Closed && race.paused) { OpenMenu(state, MenuScreen::Pause); } // e.g. a hot reload dropped the menu
    // The start menu (and its settings) shows the grid frozen: nothing runs until a mode is chosen.
    const bool atTitle = m.screen == MenuScreen::Title || (m.screen == MenuScreen::Settings && m.settingsReturn == MenuScreen::Title);
    if (atTitle && !race.paused) { SetPaused(ctx, race, true); }
    // End of the race: results (sim and arcade) or game over (arcade, no lives left).
    const Car* player = race.player.IsValid() && ctx.world ? ctx.world->Get<Car>(race.player) : nullptr;
    if (m.screen == MenuScreen::Closed && !m.endDismissed && (race.gameOver || (player && player->finished))) {
        OpenMenu(state, MenuScreen::End);
    }
    const bool pausePressed = input.Action("Pause").pressed;
    const bool backPressed = input.Action("MenuBack").pressed;
    switch (m.screen) {
        case MenuScreen::Closed:
            if (!pausePressed && !backPressed) { return false; }
            OpenMenu(state, MenuScreen::Pause);
            SetPaused(ctx, race, true);
            return true;
        case MenuScreen::Pause:
            if (pausePressed || backPressed) {
                m.screen = MenuScreen::Closed;
                SetPaused(ctx, race, false);
                return true;
            }
            break;
        case MenuScreen::Settings:
            if (backPressed || (pausePressed && m.settingsReturn == MenuScreen::Pause)) {
                OpenMenu(state, m.settingsReturn);
                if (pausePressed) { m.screen = MenuScreen::Closed; SetPaused(ctx, race, false); }
                return true;
            }
            break;
        default: break; // the title and end menus stay until something is chosen
    }

    std::array<Entry, kMaxItems> items{};
    const int count = Items(m.screen, canQuit, items);
    if (count == 0) { return true; }
    // Left stick as well as the D-pad (edge-triggered, so holding it moves one step).
    int stick = 0;
    for (int i = 0; i < kMaxGamepads; ++i) {
        const float y = input.Gamepad(i).Axis(GamepadAxis::LeftY), x = input.Gamepad(i).Axis(GamepadAxis::LeftX);
        if (y > 0.6f) { stick = 1; } else if (y < -0.6f) { stick = 2; } else if (x < -0.6f) { stick = 3; } else if (x > 0.6f) { stick = 4; }
    }
    const int stickEdge = stick != m.stickDirection ? stick : 0;
    m.stickDirection = stick;

    if (input.Action("MenuUp").pressed || stickEdge == 1) { m.selected = (m.selected + count - 1) % count; }
    if (input.Action("MenuDown").pressed || stickEdge == 2) { m.selected = (m.selected + 1) % count; }
    const int hovered = ItemAtPointer(ctx, input, count, LayoutOf(m.screen));
    if (input.MouseDelta().LengthSq() > 0.0f && hovered >= 0) { m.selected = hovered; }
    m.selected = std::clamp(m.selected, 0, count - 1);

    const Item item = items[static_cast<std::size_t>(m.selected)].item;
    int step = (input.Action("MenuLeft").pressed || stickEdge == 3) ? -1 : (input.Action("MenuRight").pressed || stickEdge == 4) ? 1 : 0;
    const bool clicked = input.WasMousePressed(MouseButton::Left);
    const bool select = input.Action("MenuSelect").pressed && (!clicked || hovered >= 0);
    if (int* volume = VolumeOf(state.settings, item)) {
        if (select && step == 0) { step = *volume >= 10 ? -10 : 1; } // Enter / click cycles 0..10
        if (step != 0) {
            *volume = std::clamp(*volume + step, 0, 10);
            ApplyAudioSettings(ctx, state);
            SaveSettings(ctx, state);
        }
        return true;
    }
    if (item == Item::FpsLimit) {
        if (select && step == 0) { step = 1; } // Enter / click cycles, wrapping from unlimited back to 30
        if (step != 0) {
            const int n = static_cast<int>(kFpsSteps.size());
            const int i = FpsStepIndex(state.settings.fpsLimit);
            const int next = select && i == n - 1 && step > 0 ? 0 : std::clamp(i + step, 0, n - 1);
            state.settings.fpsLimit = kFpsSteps[static_cast<std::size_t>(next)];
            ApplyFpsLimit(ctx, state);
            SaveSettings(ctx, state);
        }
        return true;
    }
    const bool toggleItem = item == Item::Guide || item == Item::Gizmos || item == Item::Autopilot || item == Item::Fullscreen;
    if (!select && !(toggleItem && step != 0)) { return true; }
    // Starting a race: the restart (Presentation.cpp, Turbo.Commands) builds it at the start of the next frame.
    auto startRace = [&](GameMode mode, bool sameTrack, MenuScreen next) {
        state.nextMode = mode;
        state.restartSameTrack = sameTrack;
        state.restartRequested = true; // the restart also resets the time scale
        m.endDismissed = false;
        OpenMenu(state, next);
    };
    switch (item) {
        case Item::Sim: startRace(GameMode::Sim, false, MenuScreen::Closed); break;
        case Item::Arcade: startRace(GameMode::Arcade, false, MenuScreen::Closed); break;
        case Item::Settings:
            m.settingsReturn = m.screen;
            OpenMenu(state, MenuScreen::Settings);
            break;
        case Item::Back: OpenMenu(state, m.settingsReturn); break;
        case Item::Resume:
            m.screen = MenuScreen::Closed;
            SetPaused(ctx, race, false);
            break;
        case Item::Restart: startRace(race.mode, true, MenuScreen::Closed); break;
        case Item::NewTrack: startRace(race.mode, false, MenuScreen::Closed); break;
        case Item::MainMenu: startRace(GameMode::Sim, false, MenuScreen::Title); break; // a fresh, frozen grid behind the title
        case Item::Fullscreen: ctx.events->Publish(FullscreenRequestEvent{}); break;
        case Item::Guide: race.showSpeedGuide = !race.showSpeedGuide; break;
        case Item::Gizmos: race.showGizmos = !race.showGizmos; break;
        case Item::Autopilot: race.autopilot = !race.autopilot; break;
        case Item::Quit: ctx.events->Publish(QuitRequestedEvent{}); break;
        default: break;
    }
    return true;
}

void DrawMenu(EngineContext& ctx, IRenderer2D& r, const GameState& state, const RaceState& race) {
    const MenuState& m = state.menu;
    if (m.screen == MenuScreen::Closed) { return; }
    const Layout layout = LayoutOf(m.screen);
    if (m.screen == MenuScreen::Title) {
        // Title over the attract-mode race.
        r.DrawRect(Ui::Point(960_px, 540_px), Ui::Size(1920_px, 1080_px), 0.0f, Color::Black().WithAlpha(0.35f), kLayer, DrawSpace::Canvas);
        DrawCentered(r, "TURBO RACERS", Ui::Width(960_px), Ui::Height(820_px), Ui::Height(110_px), Color::FromHex(0xF2C14EFF), kLayer + 2);
        DrawCentered(r, "A MACROENGINE GAME", Ui::Width(960_px), Ui::Height(690_px), Ui::Height(26_px), Color::White().WithAlpha(0.75f), kLayer + 2);
    } else if (m.screen == MenuScreen::End) {
        if (race.gameOver) {
            r.DrawRect(Ui::Point(960_px, 560_px), Ui::Size(900_px, 260_px), 0.0f, Color::Black().WithAlpha(0.6f), kLayer, DrawSpace::Canvas);
            DrawCentered(r, "GAME OVER", Ui::Width(960_px), Ui::Height(650_px), Ui::Height(100_px), Color::FromHex(0xE5383BFF), kLayer + 2);
            DrawCentered(r, "NO LIVES LEFT", Ui::Width(960_px), Ui::Height(520_px), Ui::Height(28_px), Color::White().WithAlpha(0.8f), kLayer + 2);
        }
    } else {
        r.DrawRect(Ui::Point(960_px, 540_px), Ui::Size(1920_px, 1080_px), 0.0f, Color::Black().WithAlpha(0.5f), kLayer, DrawSpace::Canvas);
        DrawCentered(r, m.screen == MenuScreen::Settings ? "SETTINGS" : "PAUSED", Ui::Width(960_px), Ui::Height(860_px), Ui::Height(56_px), Color::FromHex(0xF2C14EFF), kLayer + 2);
    }
    r.DrawRect(layout.center, layout.size, 0.0f, Color::FromHex(0x14213DEE), kLayer + 1, DrawSpace::Canvas);

    std::array<Entry, kMaxItems> items{};
    const int count = Items(m.screen, CanQuit(ctx), items);
    const float labelX = layout.center.x - layout.size.x * 0.5f + (m.screen == MenuScreen::Pause || m.screen == MenuScreen::Settings ? Ui::Width(110_px) : Ui::Width(60_px));
    GameSettings settings = state.settings;
    for (int i = 0; i < count; ++i) {
        const Entry& e = items[static_cast<std::size_t>(i)];
        const float y = layout.itemsTop - kItemStep * static_cast<float>(i);
        const bool selected = i == m.selected;
        if (selected) {
            r.DrawRect({layout.center.x, y - kRowMid}, {layout.size.x - Ui::Width(40_px), kItemStep * 0.85f}, 0.0f,
                       Color::White().WithAlpha(0.12f), kLayer + 2, DrawSpace::Canvas);
        }
        const Color text = selected ? Color::White() : Color::White().WithAlpha(0.7f);
        r.DrawText(e.label, {labelX, y}, kItemText, text, kLayer + 3);
        if (const int* volume = VolumeOf(settings, e.item)) {
            // A ten-step bar: the filled part is the setting.
            const Vec2 left{kValueX, y - kRowMid};
            r.DrawRect({left.x + kBarWidth * 0.5f, left.y}, {kBarWidth, Ui::Height(14_px)}, 0.0f, Color::White().WithAlpha(0.2f), kLayer + 3, DrawSpace::Canvas);
            const float filled = kBarWidth * static_cast<float>(*volume) / 10.0f;
            if (filled > 0.0f) {
                r.DrawRect({left.x + filled * 0.5f, left.y}, {filled, Ui::Height(14_px)}, 0.0f, Color::FromHex(0x52D273FF), kLayer + 4, DrawSpace::Canvas);
            }
        } else if (e.item == Item::FpsLimit) {
            // Left/right steps through 30, 60, ... 360, UNLIMITED.
            const std::string value = settings.fpsLimit > 0 ? Format("{}", settings.fpsLimit) : std::string("UNLIMITED");
            r.DrawText(value, {kValueX, y}, kItemText, text, kLayer + 3);
        } else {
            const char* value = e.item == Item::Guide ? (race.showSpeedGuide ? "ON" : "OFF")
                              : e.item == Item::Gizmos ? (race.showGizmos ? "ON" : "OFF")
                              : e.item == Item::Autopilot ? (race.autopilot ? "ON" : "OFF")
                              : "";
            r.DrawText(value, {kValueX, y}, kItemText, text, kLayer + 3);
        }
    }
    if (m.screen != MenuScreen::End) {
        DrawCentered(r, "ARROWS / D-PAD / MOUSE   ENTER / CROSS: SELECT   ESC / CIRCLE: BACK", Ui::Width(960_px), (m.screen == MenuScreen::Title ? Ui::Height(220_px) : Ui::Height(175_px)), Ui::Height(13_px),
                   Color::White().WithAlpha(0.6f), kLayer + 3);
    }
}

} // namespace turbo
