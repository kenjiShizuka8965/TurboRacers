#include "Presentation.hpp"
#include <algorithm>
#include <cmath>
#include "macro/core/Format.hpp"
#include "Components.hpp"
#include "GameEvents.hpp"
#include "GameState.hpp"
#include "Menu.hpp"
#include "AiDriver.hpp"
#include "Arcade.hpp"
#include "NeuralDriver.hpp"
#include "RlBridge.hpp"
#include "Race.hpp"
#include "macro/audio/AudioComponents.hpp"
#include "macro/core/Components.hpp"
#include "macro/core/PlatformEvents.hpp"
#include "macro/core/Units.hpp"
#include "macro/core/input/IInput.hpp"
#include "macro/physics/PhysicsComponents.hpp"
#include "macro/core/render/IRenderer2D.hpp"
#include "macro/core/render/RenderComponents.hpp"

namespace turbo {

using namespace macro;
using namespace macro::literals;

namespace {

// UI is authored against a 1920x1080 reference canvas; every literal below is converted at compile time.
constexpr ReferenceResolution kRef{1920, 1080};
using Ui = Canvas<kRef>;
constexpr float kTextSmall = Ui::Height(28_px);
constexpr float kTextMedium = Ui::Height(44_px);
constexpr float kTextLarge = Ui::Height(140_px);
constexpr Vec2 kMinimapSize = Ui::Size(300_px, 300_px);

const Color kGrass = Color::FromHex(0x2F6B35FF);

// ---- The track as a material --------------------------------------------------------------------------
// The whole circuit (asphalt, kerbs, run-off, walls, start line, speed guide) is ONE quad drawn with
// this material. It reads a distance-field texture built once per track:
//   R   = distance from the centre line (m, unsigned)                -> which band a pixel is in
//   G,B = cos/sin of the lap fraction (continuous across the start line, so filtering never blends
//         the end of the lap with its beginning)                      -> kerb stripes, start line
//   A   = target speed / max speed                                    -> cornering-speed guide
// and a 2x1 constants texture (start line centre and normal) for the chequered line.
// Linear filtering of a distance field gives sharp, anti-aliased band edges at any zoom. The field is
// unsigned on purpose: a signed one flips where two parts of the circuit meet, and filtering through
// zero there would paint slivers of road.
// Written with the engine's material ops (macro/core/render/Material.hpp), so the same code runs on the OpenGL device
// (as generated GLSL) and on the gfx renderer (Vulkan / WebGPU / software).
Expr TrackMaterial(MaterialContext& m) {
    auto Band = [](Expr d, Expr edge) { return Saturate(0.5f - (d - edge) / Max(Fwidth(d), Expr(1e-4f))); };
    auto Mod2 = [](Expr x) { return x - Floor(x * 0.5f) * 2.0f; };
    auto Hash = [&m](Expr p) { return Fract(Sin(Dot3(p, m.Const(12.9898f, 78.233f, 0.0f, 0.0f))) * 43758.5453f); };
    Expr world = m.World();
    Expr f = m.Texture(0, m.Local() * 0.5f + 0.5f);
    Expr ad = f.x();
    Expr params = m.Params();
    Expr hw = params.x(), wall = params.y(), lapLength = params.w();
    Expr lap = Atan2(f.z(), f.y()) * (1.0f / 6.2831853f);
    lap = lap + Select(-lap, Expr(1.0f), Expr(0.0f));              // into [0, 1)
    Expr metres = lap * lapLength;                                   // from the start line

    Expr mow = 1.0f - Less(Fract((world.x() + world.y()) * (1.0f / 16.0f)), Expr(0.5f)); // mowing stripes
    Expr grass = Mix(m.Srgb(0x2F6B35), m.Srgb(0x34723A), mow);
    Expr runoff = Mix(m.Srgb(0x3F8443), m.Srgb(0x448B48), mow);
    Expr grain = Floor(Combine(world.x(), world.y(), 0.0f, 0.0f) * 2.0f);
    Expr asphalt = m.Srgb(0x3B3C40) * (0.96f + 0.08f * Hash(grain));
    Expr kerb = Mix(m.Srgb(0xD23C32), m.Const(1, 1, 1, 1), Mod2(Floor(metres * 0.25f)));
    Expr wallColour = m.Srgb(0xC8C8C8);

    Expr c = grass;
    c = Mix(c, wallColour, Band(ad, wall + 1.0f));
    c = Mix(c, runoff, Band(ad, wall));
    c = Mix(c, kerb, Band(ad, hw));
    c = Mix(c, asphalt, Band(ad, hw - 0.6f));
    // Chequered start line: two rows of eight cells across the road.
    Expr cell = hw * (2.0f / 8.0f);
    Expr start = m.Texel(1, 0, 0);                                  // start line centre.xy, normal.zw
    Expr offset = Combine(world.x() - start.x(), world.y() - start.y(), 0.0f, 0.0f);
    Expr lateral = Dot3(offset, Combine(start.z(), start.w(), 0.0f, 0.0f));
    Expr checker = Mod2(Floor((lateral + hw) / cell) + Floor(metres / cell));
    Expr onLine = Less(metres, cell * 2.0f) * Less(ad, hw);
    c = Mix(c, Mix(c, checker, Expr(0.95f)), onLine);
    // Cornering-speed guide along the centre line (red = slow, green = flat out).
    Expr s = f.w();
    Expr slow = Mix(m.Srgb(0xE5383B), m.Srgb(0xF2C14E), s * 2.0f);
    Expr fast = Mix(m.Srgb(0xF2C14E), m.Srgb(0x52D273), (s - 0.5f) * 2.0f);
    Expr guide = Select(s - 0.5f, fast, slow);
    Expr guideOn = 1.0f - Less(params.z(), Expr(0.5f));
    c = Mix(c, guide, 0.55f * Band(ad, Expr(0.35f)) * guideOn);
    return Combine(c.x(), c.y(), c.z(), 1.0f);
}

/// Builds the distance field on the CPU: every centre-line segment stamps the texels within reach of
/// it, keeping the nearest. ~5 M distance evaluations for a typical circuit; the inner loop is written
/// for auto-vectorisation (restrict pointer, branch-free arithmetic, one select).
void BuildTrackField(GameState& st, IRenderer2D& r) {
    const Track& t = st.track;
    const auto& samples = t.Samples();
    const std::size_t n = samples.size();
    if (n < 2) { return; }
    const float hw = t.Params().roadHalfWidth;
    const float reach = hw + t.Params().grassWidth + 3.0f; // beyond the wall everything is grass anyway
    Rect bounds{samples[0].center, samples[0].center};
    for (const auto& p : samples) {
        bounds.min = {std::min(bounds.min.x, p.center.x), std::min(bounds.min.y, p.center.y)};
        bounds.max = {std::max(bounds.max.x, p.center.x), std::max(bounds.max.y, p.center.y)};
    }
    bounds = bounds.Expanded(reach + 2.0f);
    const Vec2 extent = bounds.Size();
    const float texel = std::max(0.4f, std::max(extent.x, extent.y) / 1024.0f); // <= 1024 texels a side
    const int w = std::max(2, static_cast<int>(std::ceil(extent.x / texel)));
    const int h = std::max(2, static_cast<int>(std::ceil(extent.y / texel)));
    bounds.max = bounds.min + Vec2{static_cast<float>(w) * texel, static_cast<float>(h) * texel};

    std::vector<float> field(static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * 4);
    for (std::size_t i = 0; i < field.size(); i += 4) { field[i] = reach; field[i + 1] = 1.0f; field[i + 2] = 0.0f; field[i + 3] = 1.0f; }
    const float lapLength = t.Length();
    const float vmax = t.Params().maxSpeed;
    for (std::size_t k = 0; k < n; ++k) {
        const TrackSample& a = samples[k];
        const TrackSample& b = samples[(k + 1) % n];
        const Vec2 ab = b.center - a.center;
        const float len2 = std::max(ab.LengthSq(), 1e-6f);
        const float segDistance = (k + 1 == n) ? lapLength - a.distance : b.distance - a.distance;
        const int x0 = std::max(0, static_cast<int>((std::min(a.center.x, b.center.x) - reach - bounds.min.x) / texel));
        const int x1 = std::min(w - 1, static_cast<int>((std::max(a.center.x, b.center.x) + reach - bounds.min.x) / texel) + 1);
        const int y0 = std::max(0, static_cast<int>((std::min(a.center.y, b.center.y) - reach - bounds.min.y) / texel));
        const int y1 = std::min(h - 1, static_cast<int>((std::max(a.center.y, b.center.y) + reach - bounds.min.y) / texel) + 1);
        for (int y = y0; y <= y1; ++y) {
            float* __restrict row = field.data() + (static_cast<std::size_t>(y) * static_cast<std::size_t>(w)) * 4;
            const float py = bounds.min.y + (static_cast<float>(y) + 0.5f) * texel - a.center.y;
#if defined(__clang__)
#pragma clang loop vectorize(enable)
#endif
            for (int x = x0; x <= x1; ++x) {
                const float px = bounds.min.x + (static_cast<float>(x) + 0.5f) * texel - a.center.x;
                const float tt = std::clamp((px * ab.x + py * ab.y) / len2, 0.0f, 1.0f);
                const float dx = px - ab.x * tt, dy = py - ab.y * tt;
                const float dist = std::sqrt(dx * dx + dy * dy);
                float* __restrict texelData = row + static_cast<std::size_t>(x) * 4;
                if (dist < texelData[0]) {
                    const float lap = (a.distance + segDistance * tt) / lapLength * kTau;
                    texelData[0] = dist;
                    texelData[1] = std::cos(lap);
                    texelData[2] = std::sin(lap);
                    texelData[3] = Lerp(a.targetSpeed, b.targetSpeed, tt) / vmax;
                }
            }
        }
    }
    if (st.trackField.texture.IsValid()) { r.DestroyTexture(st.trackField.texture); }
    if (st.trackField.constants.IsValid()) { r.DestroyTexture(st.trackField.constants); }
    st.trackField.texture = r.CreateTexture(TextureDesc{w, h, PixelFormat::RGBA16F, TextureFilter::Linear, TextureWrap::Clamp}, field.data());
    // Per-track constants for the material, read with texelFetch: start line centre and normal.
    const float constants[8] = {samples[0].center.x, samples[0].center.y, samples[0].normal.x, samples[0].normal.y, 0, 0, 0, 0};
    st.trackField.constants = r.CreateTexture(TextureDesc{2, 1, PixelFormat::RGBA16F, TextureFilter::Nearest, TextureWrap::Clamp}, constants);
    if (!st.trackField.material.IsValid()) { st.trackField.material = r.CreateMaterial(MaterialFn(TrackMaterial)); }
    st.trackField.bounds = bounds;
    st.trackField.seed = st.trackSeed;
}

} // namespace

void ReleaseTrackField(EngineContext& ctx, GameState& st) {
    IRenderer2D* r = ctx.services->Get<IRenderer2D>();
    if (!r) { return; }
    if (st.trackField.texture.IsValid()) { r->DestroyTexture(st.trackField.texture); }
    if (st.trackField.constants.IsValid()) { r->DestroyTexture(st.trackField.constants); }
    if (st.trackField.material.IsValid()) { r->DestroyMaterial(st.trackField.material); }
    st.trackField = {};
}

namespace {

std::string FormatTime(float seconds) {
    if (seconds <= 0.0f) { return "--:--.---"; }
    const int m = static_cast<int>(seconds / 60.0f);
    return Format("{:02}:{:06.3f}", m, seconds - 60.0f * static_cast<float>(m));
}

/// Text centred on x = `centerX` (canvas units).
void DrawCentered(IRenderer2D& r, std::string_view text, float centerX, float y, float height, Color color, std::int16_t layer = 100) {
    r.DrawText(text, {centerX - r.MeasureText(text, height) * 0.5f, y}, height, color, layer);
}

/// Small icon of an item (HUD slot and roulette).
void DrawItemIcon(IRenderer2D& r, ItemKind item, Vec2 c, float size, std::int16_t layer) {
    const DrawSpace ui = DrawSpace::Canvas;
    switch (item) {
        case ItemKind::Nitro: {
            const Vec2 flame[] = {c + Vec2{-size * 0.35f, -size * 0.4f}, c + Vec2{size * 0.35f, -size * 0.4f}, c + Vec2{0.0f, size * 0.5f}};
            r.DrawPolygon(flame, Color::FromHex(0xFF8C1AFF), layer, ui);
            r.DrawCircle(c + Vec2{0.0f, -size * 0.15f}, size * 0.18f, Color::FromHex(0xFFE066FF), layer + 1, 12, ui);
            break;
        }
        case ItemKind::Oil:
            r.DrawCircle(c, size * 0.42f, Color::FromHex(0x111111FF), layer, 20, ui);
            r.DrawCircle(c + Vec2{-size * 0.12f, size * 0.12f}, size * 0.12f, Color::FromHex(0x6C4AB6FF), layer + 1, 12, ui);
            break;
        case ItemKind::Rocket:
            r.DrawRect(c, {size * 0.8f, size * 0.26f}, 0.0f, Color::FromHex(0x52D273FF), layer, ui);
            r.DrawCircle(c + Vec2{size * 0.4f, 0.0f}, size * 0.13f, Color::FromHex(0x52D273FF), layer, 12, ui);
            break;
        case ItemKind::Seeker:
            r.DrawCircle(c, size * 0.32f, Color::FromHex(0xE5383BFF), layer, 20, ui);
            r.DrawRing(c, size * 0.44f, size * 0.06f, Color::FromHex(0xE5383BFF), layer, ui);
            break;
        case ItemKind::Shield: r.DrawRing(c, size * 0.38f, size * 0.1f, Color::FromHex(0x4CC9F0FF), layer, ui); break;
        default: break;
    }
}

/// Arcade HUD: held item (with the crate roulette), health bar, lives.
void DrawArcadeHud(IRenderer2D& r, World& world, const RaceState& race, double time) {
    if (race.mode != GameMode::Arcade || !race.player.IsValid()) { return; }
    const ArcadeCar* a = world.Get<ArcadeCar>(race.player);
    if (!a) { return; }
    const CanvasScaler& canvas = r.Canvas();
    const Vec2 slot = canvas.ToNorm(canvas.Anchored(Anchor::Top, Ui::Point(960_px, 975_px)));
    const Vec2 slotSize = Ui::Size(120_px, 120_px);
    r.DrawRect(slot, slotSize, 0.0f, Color::Black().WithAlpha(0.55f), 120, DrawSpace::Canvas);
    r.DrawRing(slot, slotSize.y * 0.5f, Ui::Height(4_px), Color::White().WithAlpha(0.6f), 121, DrawSpace::Canvas);
    ItemKind shown = a->item;
    if (a->rollTimer > 0.0f) { // roulette: cycle through the items while it spins
        shown = static_cast<ItemKind>(1 + static_cast<int>(time * 14.0) % (static_cast<int>(ItemKind::Count) - 1));
    }
    DrawItemIcon(r, shown, slot, slotSize.y * 0.7f, 122);
    if (a->item != ItemKind::None && a->rollTimer <= 0.0f) {
        DrawCentered(r, ItemName(a->item), slot.x, slot.y - Ui::Height(76_px), Ui::Height(22_px), Color::White(), 122);
        DrawCentered(r, "E / RMB / RB", slot.x, slot.y - Ui::Height(104_px), Ui::Height(16_px), Color::White().WithAlpha(0.6f), 122);
    }
    // Health bar and lives (top right).
    const Vec2 bar = canvas.ToNorm(canvas.Anchored(Anchor::TopRight, Ui::Point(1700_px, 860_px)));
    const Vec2 barSize = Ui::Size(300_px, 22_px);
    const float health = std::clamp(a->health / 100.0f, 0.0f, 1.0f);
    r.DrawRect(bar, barSize, 0.0f, Color::Black().WithAlpha(0.55f), 120, DrawSpace::Canvas);
    const Color healthColor = health > 0.5f ? Color::FromHex(0x52D273FF) : health > 0.25f ? Color::FromHex(0xF2C14EFF) : Color::FromHex(0xE5383BFF);
    if (health > 0.0f) {
        r.DrawRect({bar.x - barSize.x * 0.5f * (1.0f - health), bar.y}, {barSize.x * health, barSize.y}, 0.0f, healthColor, 121, DrawSpace::Canvas);
    }
    r.DrawText("HEALTH", bar + Vec2{-barSize.x * 0.5f, Ui::Height(48_px)}, Ui::Height(20_px), Color::White().WithAlpha(0.8f), 121);
    r.DrawText(Format("SCORE {}", a->score), canvas.ToNorm(canvas.Anchored(Anchor::TopLeft, Ui::Point(40_px, 820_px))), kTextSmall,
               Color::FromHex(0xF2C14EFF), 121);
    for (int i = 0; i < 3; ++i) {
        const Vec2 p = bar + Vec2{barSize.x * 0.5f - Ui::Width(14_px) - Ui::Width(34_px) * static_cast<float>(i), -Ui::Height(36_px)};
        const bool alive = i < a->lives;
        r.DrawCircle(p, Ui::Height(12_px), alive ? Color::FromHex(0xE5383BFF) : Color::White().WithAlpha(0.2f), 121, 16, DrawSpace::Canvas);
    }
    if (a->wreckTimer > 0.0f && a->lives > 0) {
        DrawCentered(r, "WRECKED!", Ui::Width(960_px), Ui::Height(700_px), kTextMedium * 1.5f, Color::FromHex(0xFF8C1AFF), 125);
    }
}

/// Arcade objects in the world: crates, oil, projectiles, and effects on the cars.
void DrawArcadeWorld(IRenderer2D& r, World& world, const RaceState& race, float alpha, double time) {
    if (race.mode != GameMode::Arcade) { return; }
    world.Each<ItemCrate, WorldTransform>([&](Entity, ItemCrate& crate, WorldTransform& wt) {
        const Vec2 p = wt.value.position;
        const float bob = 1.0f + 0.08f * std::sin(crate.spin * 3.0f);
        r.DrawRect(p, Vec2{1.7f, 1.7f} * bob, crate.spin, Color::FromHex(0xF2C14EFF), 8);
        r.DrawRect(p, Vec2{1.2f, 1.2f} * bob, crate.spin, Color::FromHex(0xFF8C1AFF), 9);
        r.DrawText("?", p + Vec2{-0.35f, 0.55f}, 1.1f, Color::White(), 10, DrawSpace::World);
    });
    world.Each<OilSlick, WorldTransform>([&](Entity, OilSlick&, WorldTransform& wt) {
        r.DrawCircle(wt.value.position, 1.9f, Color::FromHex(0x111111E6), 6, 20);
        r.DrawCircle(wt.value.position + Vec2{0.6f, 0.4f}, 0.7f, Color::FromHex(0x6C4AB688), 7, 14);
    });
    world.Each<Projectile, WorldTransform>([&](Entity, Projectile& p, WorldTransform& wt) {
        const Transform2D pose = wt.Interpolated(alpha);
        const Color col = p.kind == ItemKind::Seeker ? Color::FromHex(0xE5383BFF) : Color::FromHex(0x52D273FF);
        for (int i = 1; i <= 4; ++i) { // exhaust trail
            r.DrawCircle(pose.position - pose.Forward() * (0.6f * static_cast<float>(i)), 0.45f - 0.08f * static_cast<float>(i),
                         Color::FromHex(0xFFB703FF).WithAlpha(0.5f - 0.1f * static_cast<float>(i)), 11, 10);
        }
        r.DrawRect(pose.position, {1.4f, 0.55f}, pose.rotation, col, 12);
        if (p.kind == ItemKind::Seeker) { r.DrawRing(pose.position, 0.9f, 0.12f, col.WithAlpha(0.8f), 12); }
    });
    world.Each<Car, ArcadeCar, WorldTransform>([&](Entity e, Car&, ArcadeCar& a, WorldTransform& wt) {
        const Transform2D pose = wt.Interpolated(alpha);
        if (a.shieldTimer > 0.0f) {
            const float fade = a.shieldTimer < 1.0f ? (std::sin(static_cast<float>(time) * 30.0f) > 0.0f ? 0.8f : 0.2f) : 0.8f;
            r.DrawRing(pose.position, 3.1f, 0.25f, Color::FromHex(0x4CC9F0FF).WithAlpha(fade), 21);
        }
        if (a.boostTimer > 0.0f) {
            const float flicker = 1.0f + 0.25f * std::sin(static_cast<float>(time) * 40.0f);
            const Vec2 back = pose.position - pose.Forward() * 2.2f;
            const Vec2 flame[] = {back + pose.Forward().Perp() * 0.6f, back - pose.Forward().Perp() * 0.6f, back - pose.Forward() * (2.2f * flicker)};
            r.DrawPolygon(flame, Color::FromHex(0xFF8C1ACC), 9);
        }
        if (a.wreckTimer > 0.0f) { // explosion: expanding, fading rings
            const float t = 1.0f - a.wreckTimer / 1.6f;
            r.DrawCircle(pose.position, 2.0f + 5.0f * t, Color::FromHex(0xFF8C1AFF).WithAlpha(0.7f * (1.0f - t)), 22, 24);
            r.DrawCircle(pose.position, 1.0f + 3.0f * t, Color::FromHex(0xFFE066FF).WithAlpha(0.8f * (1.0f - t)), 23, 20);
        }
        // Car tint: dark while wrecked, white flash when hit, blinking while protected after a respawn.
        if (Sprite* sprite = world.Get<Sprite>(e)) {
            const Car* car = world.Get<Car>(e);
            Color tint = car ? car->color : Color::White();
            if (a.wreckTimer > 0.0f) { tint = Color::Lerp(tint, Color::Black(), 0.7f); }
            else if (a.flashTimer > 0.0f) { tint = Color::Lerp(tint, Color::White(), 0.7f); }
            if (a.invulnTimer > 0.0f && std::sin(static_cast<float>(time) * 25.0f) > 0.0f) { tint = tint.WithAlpha(0.35f); }
            sprite->tint = tint;
        }
    });
}

void DrawHud(IRenderer2D& r, World& world, GameState& st, const RaceState& race) {
    const CanvasScaler& canvas = r.Canvas();
    auto anchored = [&](Anchor a, Vec2 offset) { return canvas.ToNorm(canvas.Anchored(a, offset)); };
    const Car* player = race.player.IsValid() ? world.Get<Car>(race.player) : nullptr;
    if (!player) {
        world.Each<Car>([&](Entity, Car& c) { if (c.index == 0) { player = &c; } });
    }
    if (player) {
        const int lap = std::clamp(player->lap + 1, 1, race.totalLaps);
        r.DrawText(Format("LAP {}/{}", lap, race.totalLaps), anchored(Anchor::TopLeft, Ui::Point(40_px, 1040_px)), kTextMedium, Color::White());
        r.DrawText(Format("P{}/{}", player->place, race.carCount), anchored(Anchor::TopLeft, Ui::Point(40_px, 975_px)), kTextMedium,
                   Color::FromHex(0xF2C14EFF));
        r.DrawText(Format("TIME {}", FormatTime(race.raceTime)), anchored(Anchor::TopLeft, Ui::Point(40_px, 910_px)), kTextSmall, Color::White());
        r.DrawText(Format("LAST {}  BEST {}", FormatTime(player->lastLapTime), FormatTime(player->bestLapTime)),
                   anchored(Anchor::TopLeft, Ui::Point(40_px, 870_px)), kTextSmall, Color::White());
        r.DrawText(Format("{:3.0f} KM/H {}", std::abs(player->speed) * 3.6f, player->reverseGear ? "R" : "D"),
                   anchored(Anchor::BottomRight, Ui::Point(1460_px, 110_px)),
                   kTextMedium, Color::White());
        if (player->wrongWayTimer > 1.0f) {
            DrawCentered(r, "WRONG WAY", Ui::Width(960_px), Ui::Height(700_px), kTextMedium * 1.5f, Color::Red());
        }

    }
    if (race.phase == RacePhase::Countdown) {
        DrawCentered(r, Format("{}", static_cast<int>(std::ceil(race.countdown))), Ui::Width(960_px), Ui::Height(620_px), kTextLarge, Color::White());
    } else if (race.raceTime < 1.0f) {
        DrawCentered(r, "GO!", Ui::Width(960_px), Ui::Height(620_px), kTextLarge, Color::Green());
    }
    {
        // With F3 also show what the renderer submitted last frame (instanced pipeline).
        const RenderStats stats = r.Stats();
        const std::string line = race.showGizmos ? Format("{:.0f} FPS  {} DRAWS  {} INSTANCES", st.fps, stats.drawCalls, stats.instances)
                                                 : Format("{:.0f} FPS", st.fps);
        r.DrawText(line, anchored(Anchor::TopRight, race.showGizmos ? Ui::Point(1260_px, 1055_px) : Ui::Point(1790_px, 1055_px)),
                   Ui::Height(20_px), Color::White().WithAlpha(0.7f), 120);
    }
    if (race.mouseDrive) {
        r.DrawText("MOUSE DRIVE (MMB)", anchored(Anchor::TopRight, Ui::Point(1500_px, 970_px)), kTextSmall, Color::FromHex(0x8ECAE6FF));
    }
    if (race.autopilot) {
        r.DrawText("AUTOPILOT (F2)", anchored(Anchor::TopRight, Ui::Point(1560_px, 1015_px)), kTextSmall, Color::FromHex(0x52D273FF));
    }
    const bool showResults = race.phase == RacePhase::Finished || (player && player->finished);
    if (showResults) {
        // Standings table, authored in reference pixels and converted at compile time.
        constexpr Vec2 kPanelCenter = Ui::Point(960_px, 520_px);
        constexpr Vec2 kPanelSize = Ui::Size(1180_px, 540_px);
        r.DrawRect(kPanelCenter, kPanelSize, 0.0f, Color::Black().WithAlpha(0.6f), 140, DrawSpace::Canvas);
        r.DrawText("RESULTS", Ui::Point(420_px, 745_px), kTextMedium, Color::FromHex(0xF2C14EFF), 141);
        std::vector<const Car*> standings;
        std::vector<std::pair<const Car*, Entity>> owners;
        world.Each<Car>([&](Entity e, Car& c) { standings.push_back(&c); owners.emplace_back(&c, e); });
        auto entityOf = [&](const Car* c) {
            for (const auto& [car, e] : owners) { if (car == c) { return e; } }
            return Entity{};
        };
        std::ranges::sort(standings, [](const Car* a, const Car* b) { return a->place < b->place; });
        float y = Ui::Height(680_px);
        for (const Car* c : standings) {
            const char* who = c->driver == DriverKind::Player ? "YOU" : c->driver == DriverKind::Neural ? "NEURAL AI"
                            : c->driver == DriverKind::External ? "AGENT" : "AI";
            const std::string time = c->finished ? FormatTime(c->finishTime) : Format("LAP {}/{}", std::max(c->lap + 1, 1), race.totalLaps);
            const Color text = c->driver == DriverKind::Player ? Color::White() : Color::White().WithAlpha(0.8f);
            r.DrawCircle({Ui::Width(430_px), y - Ui::Height(12_px)}, Ui::Height(9_px), c->color, 141, 12, DrawSpace::Canvas);
            // The font is proportional, so columns are placed at fixed x positions instead of padded with spaces.
            r.DrawText(Format("P{}", c->place), {Ui::Width(460_px), y}, kTextSmall, text, 141);
            r.DrawText(who, {Ui::Width(540_px), y}, kTextSmall, text, 141);
            r.DrawText(time, {Ui::Width(800_px), y}, kTextSmall, text, 141);
            if (const ArcadeCar* a = race.mode == GameMode::Arcade ? world.Get<ArcadeCar>(entityOf(c)) : nullptr) {
                r.DrawText(Format("SCORE {}", a->score), {Ui::Width(1110_px), y}, kTextSmall, text, 141);
            } else {
                r.DrawText(Format("BEST {}", FormatTime(c->bestLapTime)), {Ui::Width(1110_px), y}, kTextSmall, text, 141);
            }
            y -= Ui::Height(52_px);
        }
    }
#if defined(__APPLE__)
    constexpr const char* kHelp = "WASD/PAD  MMB MOUSE  SPACE HANDBRAKE  R RESET  G GUIDE  ESC/P MENU  F2 AUTOPILOT  F3 GIZMOS  F5 NEW TRACK  CTRL+CMD+F FULLSCREEN";
#else
    constexpr const char* kHelp = "WASD/PAD  MMB MOUSE  SPACE HANDBRAKE  R RESET  G GUIDE  ESC/P MENU  F2 AUTOPILOT  F3 GIZMOS  F5 NEW TRACK  F11 FULLSCREEN";
#endif
    r.DrawText(kHelp,
               anchored(Anchor::Bottom, Ui::Point(420_px, 14_px)), Ui::Height(12_px), Color::White().WithAlpha(0.6f));

    // Minimap (bottom-left), track scaled into a fixed reference-pixel box.
    const auto& samples = st.track.Samples();
    Rect b{samples[0].center, samples[0].center};
    for (const auto& s : samples) {
        b.min = {std::min(b.min.x, s.center.x), std::min(b.min.y, s.center.y)};
        b.max = {std::max(b.max.x, s.center.x), std::max(b.max.y, s.center.y)};
    }
    const Vec2 origin = anchored(Anchor::BottomLeft, Ui::Point(30_px, 30_px));
    const float scale = 1.0f / std::max(b.Size().x, b.Size().y);
    auto toMap = [&](Vec2 p) { return origin + (p - b.min) * scale * kMinimapSize; };
    r.DrawRect(origin + kMinimapSize * 0.5f, kMinimapSize, 0.0f, Color::Black().WithAlpha(0.35f), 90, DrawSpace::Canvas);
    for (std::size_t i = 0; i < samples.size(); i += 4) {
        r.DrawLine(toMap(samples[i].center), toMap(samples[(i + 4) % samples.size()].center), Ui::Height(4_px), Color::White().WithAlpha(0.8f), 91,
                   DrawSpace::Canvas);
    }
    world.Each<Car, WorldTransform>([&](Entity e, Car& c, WorldTransform& wt) {
        const float radius = (e == race.player) ? Ui::Height(9_px) : Ui::Height(6_px);
        r.DrawCircle(toMap(wt.value.position), radius, c.color, 92, 12, DrawSpace::Canvas);
    });
}

// ---- F3 gizmos: what the driver "sees" (whiskers) and a lively, not-to-scale view of its network.
void DrawWhiskers(IRenderer2D& r, IPhysicsWorld& physics, const Transform2D& pose) {
    const Vec2 nose = pose.position + pose.Forward() * 2.3f;
    for (float angle : kWhiskerAngles) {
        const float fraction = CastWhisker(physics, nose, pose.rotation + angle, kWhiskerLength);
        const Vec2 end = nose + Vec2::FromAngle(pose.rotation + angle) * (fraction * kWhiskerLength);
        // green when clear, red when something is close
        const Color col = Color::Lerp(Color::FromHex(0xE5383BFF), Color::FromHex(0x52D273FF), fraction);
        r.DrawLine(nose, end, 0.12f, col.WithAlpha(0.8f), 25);
        if (fraction < 1.0f) { r.DrawCircle(end, 0.45f, col, 26, 10); }
    }
}

Color ActivationColor(float a, float alpha) {
    const float t = std::clamp(a, -1.0f, 1.0f);
    const Color neg = Color::FromHex(0x3A86FFFF), pos = Color::FromHex(0xFFB703FF), idle = Color::FromHex(0x2B2D42FF);
    return (t < 0.0f ? Color::Lerp(idle, neg, -t) : Color::Lerp(idle, pos, t)).WithAlpha(alpha);
}

void DrawNetworkPanel(IRenderer2D& r, const GameState::NeuralTrace& trace, const NeuralNetwork* net, double time) {
    if (!trace.valid || !net || net->layers.empty() || trace.activations.size() != net->layers.size()) { return; }
    const CanvasScaler& canvas = r.Canvas();
    const Vec2 panelSize = Ui::Size(600_px, 440_px);
    const Vec2 center = canvas.ToNorm(canvas.Anchored(Anchor::Right, Ui::Point(1580_px, 560_px)));
    r.DrawRect(center, panelSize, 0.0f, Color::Black().WithAlpha(0.55f), 95, DrawSpace::Canvas);
    r.DrawText("DRIVER NETWORK", center + Vec2{-panelSize.x * 0.45f, panelSize.y * 0.43f}, Ui::Height(22_px), Color::White(), 99);

    // Columns: inputs, each layer (hidden layers thinned to 16 nodes), outputs.
    std::vector<std::vector<float>> columns;
    columns.push_back(trace.input);
    for (const auto& layer : trace.activations) { columns.push_back(layer); }
    constexpr std::size_t kMaxNodes = 16;
    const float left = center.x - panelSize.x * 0.40f, right = center.x + panelSize.x * 0.16f;
    const float top = center.y + panelSize.y * 0.33f, bottom = center.y - panelSize.y * 0.40f;
    auto shown = [&](std::size_t col) { return std::min(columns[col].size(), col == 0 ? std::size_t{21} : kMaxNodes); };
    auto stride = [&](std::size_t col) { return std::max<std::size_t>(1, columns[col].size() / shown(col)); };
    auto nodePos = [&](std::size_t col, std::size_t k) {
        const float x = left + (right - left) * static_cast<float>(col) / static_cast<float>(columns.size() - 1);
        const std::size_t n = shown(col);
        // The output column stops higher up: its labels hang below each node.
        const float colBottom = col + 1 == columns.size() ? top + (bottom - top) * 0.78f : bottom;
        const float y = n <= 1 ? (top + colBottom) * 0.5f : top + (colBottom - top) * static_cast<float>(k) / static_cast<float>(n - 1);
        return Vec2{x, y};
    };
    // Connections: weight sign/strength times the source activation; a travelling pulse for fun.
    for (std::size_t col = 0; col + 1 < columns.size(); ++col) {
        const NeuralNetwork::Layer& layer = net->layers[col];
        for (std::size_t j = 0; j < shown(col + 1); ++j) {
            const std::size_t o = j * stride(col + 1);
            for (std::size_t k = 0; k < shown(col); ++k) {
                const std::size_t i = k * stride(col);
                if (o >= layer.outputs || i >= layer.inputs) { continue; }
                const float w = layer.weights[o * layer.inputs + i];
                const float signal = w * std::clamp(columns[col][i], -1.0f, 1.0f);
                if (std::abs(signal) < 0.08f) { continue; }
                const float pulse = 0.6f + 0.4f * std::sin(static_cast<float>(time) * 6.0f - static_cast<float>(col) * 1.7f + static_cast<float>(k));
                r.DrawLine(nodePos(col, k), nodePos(col + 1, j), Ui::Height(2_px), ActivationColor(signal, std::min(0.7f, std::abs(signal)) * pulse), 96,
                           DrawSpace::Canvas);
            }
        }
    }
    for (std::size_t col = 0; col < columns.size(); ++col) {
        for (std::size_t k = 0; k < shown(col); ++k) {
            const float a = columns[col][k * stride(col)];
            r.DrawCircle(nodePos(col, k), col == 0 ? Ui::Height(6_px) : Ui::Height(8_px), ActivationColor(a, 1.0f), 97, 10, DrawSpace::Canvas);
        }
    }
    // Output labels with the decoded controls.
    const auto& out = trace.activations.back();
    if (out.size() >= 3) {
        const float throttle = 1.0f / (1.0f + std::exp(-out[0])), steer = std::tanh(out[1]), brake = 1.0f / (1.0f + std::exp(-out[2]));
        const char* names[3] = {"THROTTLE", "STEER", "BRAKE"};
        const float values[3] = {throttle, steer, brake};
        // Name and value stacked *under* each output node, so they never run into the connections or
        // the panel edge.
        for (std::size_t k = 0; k < 3; ++k) {
            const Vec2 node = nodePos(columns.size() - 1, k);
            r.DrawText(names[k], node + Vec2{-Ui::Width(36_px), -Ui::Height(16_px)}, Ui::Height(14_px), Color::White().WithAlpha(0.75f), 99);
            r.DrawText(Format("{:+.2f}", values[k]), node + Vec2{-Ui::Width(22_px), -Ui::Height(34_px)}, Ui::Height(16_px), Color::White(), 99);
        }
    }
    r.DrawText("IN", {left - Ui::Width(8_px), bottom - Ui::Height(24_px)}, Ui::Height(14_px), Color::White().WithAlpha(0.6f), 99);
    r.DrawText("HIDDEN", {(left + right) * 0.5f - Ui::Width(40_px), bottom - Ui::Height(24_px)}, Ui::Height(14_px), Color::White().WithAlpha(0.6f), 99);
    r.DrawText("OUT", {right - Ui::Width(16_px), bottom - Ui::Height(24_px)}, Ui::Height(14_px), Color::White().WithAlpha(0.6f), 99);
}

struct AudioCtx { EngineContext ctx; };

void UpdateAudio(EngineContext& ctx, GameState& st, World& world) {
    IAudioDevice* audio = ctx.services->Get<IAudioDevice>();
    if (!audio) { return; }
    const RaceState* race = world.GetResource<RaceState>();
    Vec2 listener{};
    world.Each<AudioListener, WorldTransform>([&](Entity, AudioListener&, WorldTransform& wt) { listener = wt.value.position; });

    std::size_t voiceIndex = 0;
    world.Each<Car, CarControls, CarSpec>([&](Entity e, Car& car, CarControls& controls, CarSpec& spec) {
        if (st.engineVoices.size() <= voiceIndex) {
            SynthPatch patch;
            patch.oscA = Waveform::Saw;
            patch.oscB = Waveform::Square;
            patch.oscBMix = 0.45f;
            patch.oscBRatio = 0.5f;
            patch.lowPassHz = 900.0f;
            patch.volume = 0.0f;
            st.engineVoices.push_back(audio->CreateSynthVoice(patch));
            st.engineVoices.back()->Start();
        }
        ISynthVoice& voice = *st.engineVoices[voiceIndex++];
        // Fake 5-speed gearbox so the engine note climbs and drops like a real car.
        const float speed = std::abs(car.speed);
        const float gearSpan = spec.topSpeed / 5.0f;
        const int gear = std::min(4, static_cast<int>(speed / gearSpan));
        const float rpm = 0.22f + 0.78f * std::fmod(speed, gearSpan) / gearSpan;
        voice.SetFrequency(42.0f + rpm * 120.0f + static_cast<float>(gear) * 8.0f);
        voice.SetLowPass(500.0f + controls.throttle * 1600.0f);
        const WorldTransform* wt = world.Get<WorldTransform>(e);
        const Vec2 d = wt ? wt->value.position - listener : Vec2{};
        const bool isListener = world.Has<AudioListener>(e);
        const float attenuation = isListener ? 1.0f : Clamp01(1.0f - d.Length() / 120.0f);
        voice.SetVolume((0.06f + 0.10f * controls.throttle) * attenuation * (isListener ? 1.0f : 0.6f) * (race && race->paused ? 0.0f : 1.0f));
        voice.SetPan(isListener ? 0.0f : std::clamp(d.x / 60.0f, -1.0f, 1.0f));
        if (isListener) {
            if (!st.skidVoice) {
                SynthPatch skid;
                skid.oscA = Waveform::Noise;
                skid.oscBMix = 0.0f;
                skid.noiseMix = 1.0f;
                skid.lowPassHz = 2500.0f;
                skid.volume = 0.0f;
                st.skidVoice = audio->CreateSynthVoice(skid);
                st.skidVoice->Start();
            }
            st.skidVoice->SetVolume(car.slip * (car.onGrass ? 0.04f : 0.14f));
            st.skidVoice->SetLowPass(car.onGrass ? 700.0f : 2600.0f);
        }
    });
}

} // namespace

void RegisterPresentation(EngineContext& ctx) {
    EngineContext c = ctx;

    // --- input-driven game commands (guide toggle, restart, quit)
    ctx.scheduler->Add("Turbo.Commands", Phase::Update, [c](World& world, const FrameTime&) mutable {
        IInput* input = c.services->Get<IInput>();
        RaceState* race = world.GetResource<RaceState>();
        GameState& st = StateFor(c);
        if (input && race) {
            LoadSettings(c, st); // once: volumes from config://settings.txt
            // Fullscreen: F11 (not on macOS, where it shows the desktop), Alt+Enter (all). On macOS, Ctrl+Cmd+F and
            // Globe+F are the system's own shortcut: the OS toggles fullscreen itself.
            const bool alt = input->IsKeyDown(Key::LeftAlt) || input->IsKeyDown(Key::RightAlt);
            if (input->Action("Fullscreen").pressed || (alt && input->WasKeyPressed(Key::Enter))) {
                c.events->Publish(FullscreenRequestEvent{});
            }
        }
        if (input && race && !((input->IsKeyDown(Key::LeftAlt) || input->IsKeyDown(Key::RightAlt)) && input->WasKeyPressed(Key::Enter)) && !UpdateMenu(c, st, *race, *input)) {
            if (input->Action("ToggleGuide").pressed) { race->showSpeedGuide = !race->showSpeedGuide; }
            if (input->Action("Restart").pressed) { st.restartRequested = true; st.nextMode = race->mode; }
            if (input->Action("Autopilot").pressed) { race->autopilot = !race->autopilot; }
            if (input->Action("Gizmos").pressed) { race->showGizmos = !race->showGizmos; }
            if (input->Action("MouseDrive").pressed) { race->mouseDrive = !race->mouseDrive; }
        }
        if (st.restartRequested) {
            st.restartRequested = false;
            const std::uint64_t seed = st.restartSameTrack && race ? race->trackSeed : c.random->NextU32() + 1ull;
            st.restartSameTrack = false;
            if (c.config) { c.config->timeScale = 1.0f; }
            st.engineVoices.clear();
            st.skidVoice.reset();
            c.events->Publish(WorldResetEvent{}); // physics releases bodies
            world.Clear();
            BuildRace(c, st, seed);
        }
    }, ctx.owner, -1000);

    // --- camera: zoom out with speed
    ctx.scheduler->Add("Turbo.Camera", Phase::LateUpdate, [](World& world, const FrameTime& t) {
        world.Each<CameraComponent, Car>([&](Entity, CameraComponent& cam, Car& car) {
            const float target = 1.25f - std::min(std::abs(car.speed) / 75.0f, 1.0f) * 0.55f;
            cam.camera.zoom = Lerp(cam.camera.zoom, target, std::min(1.0f, t.deltaTime * 1.5f));
        });
    }, ctx.owner);

    // --- audio
    ctx.scheduler->Add("Turbo.Audio", Phase::Update, [c](World& world, const FrameTime&) mutable {
        UpdateAudio(c, StateFor(c), world);
    }, ctx.owner);
    ctx.events->Subscribe<CarImpactEvent>([c](const CarImpactEvent& e) mutable {
        GameState& st = StateFor(c);
        // Rate-limit per car so a scrape does not stack dozens of overlapping crash voices (clipping).
        const double now = c.time ? c.time->elapsed : 0.0;
        double& last = st.lastImpactSound[e.car.index % st.lastImpactSound.size()];
        if (now - last < 0.15) { return; }
        last = now;
        c.events->Publish(PlaySoundEvent{st.crashSound, e.point, true, std::clamp(e.speed / 25.0f, 0.1f, 0.55f), e.wall ? 0.9f : 1.2f});
    }, ctx.owner);
    ctx.events->Subscribe<RaceBeepEvent>([c](const RaceBeepEvent& e) mutable {
        GameState& st = StateFor(c);
        if (st.menu.screen == MenuScreen::Title) { return; } // the attract race counts down silently
        c.events->Publish(PlaySoundEvent{e.go ? st.goSound : st.beepSound, {}, false, 0.6f, 1.0f, AudioBus::Ui});
    }, ctx.owner);
    ctx.events->Subscribe<RaceStartedEvent>([c](const RaceStartedEvent&) mutable {
        c.events->Publish(PlayMusicEvent{StateFor(c).music, 2.0f, true});
        ApplyAudioSettings(c, StateFor(c));
    }, ctx.owner);
    // Arcade sounds: positional, so other cars' rockets and wrecks are heard where they happen.
    auto play = [c](SoundHandle clip, Vec2 at, float volume, float pitch = 1.0f) mutable {
        c.events->Publish(PlaySoundEvent{clip, at, true, volume, pitch});
    };
    ctx.events->Subscribe<ItemPickedEvent>([c, play](const ItemPickedEvent& e) mutable {
        const RaceState* race = c.world->GetResource<RaceState>();
        if (race && e.car == race->player) { c.events->Publish(PlaySoundEvent{StateFor(c).pickupSound, {}, false, 0.5f, 1.0f, AudioBus::Ui}); }
    }, ctx.owner);
    ctx.events->Subscribe<ItemUsedEvent>([c, play](const ItemUsedEvent& e) mutable {
        GameState& st = StateFor(c);
        switch (e.item) {
            case ItemKind::Rocket: case ItemKind::Seeker: play(st.launchSound, e.point, 0.5f, e.item == ItemKind::Seeker ? 0.8f : 1.0f); break;
            case ItemKind::Nitro: play(st.boostSound, e.point, 0.5f); break;
            case ItemKind::Shield: play(st.shieldSound, e.point, 0.45f); break;
            case ItemKind::Oil: play(st.splatSound, e.point, 0.35f, 1.3f); break;
            default: break;
        }
    }, ctx.owner);
    ctx.events->Subscribe<CarHitEvent>([c, play](const CarHitEvent& e) mutable {
        GameState& st = StateFor(c);
        if (e.blocked) { play(st.shieldSound, e.point, 0.35f, 1.5f); return; }
        if (e.damage >= 20.0f) { play(st.explosionSound, e.point, 0.55f, 1.3f); }
    }, ctx.owner);
    ctx.events->Subscribe<CarWreckedEvent>([c, play](const CarWreckedEvent& e) mutable {
        play(StateFor(c).explosionSound, e.point, 0.8f, 0.9f);
        const RaceState* race = c.world->GetResource<RaceState>();
        if (race && e.car == race->player) { c.log->Info("TurboRacers", "Player wrecked{}", e.out ? " - no lives left" : ""); }
    }, ctx.owner);
    ctx.events->Subscribe<LapCompletedEvent>([c](const LapCompletedEvent& e) mutable {
        if (const Car* car = c.world->Get<Car>(e.car); car && car->driver == DriverKind::Player) {
            c.log->Info("TurboRacers", "Lap {} in {:.3f}s", e.lap, e.lapTime);
        }
    }, ctx.owner);

    // --- rendering (between the engine's Render.Begin and Render.Sprites/Submit)
    ctx.scheduler->Add("Turbo.DrawTrack", Phase::Render, [c](World& world, const FrameTime&) mutable {
        IRenderer2D* r = c.services->Get<IRenderer2D>();
        const RaceState* race = world.GetResource<RaceState>();
        if (!r || !race) { return; }
        GameState& st = StateFor(c);
        if (st.trackField.seed != st.trackSeed || !st.trackField.texture.IsValid()) { BuildTrackField(st, *r); }
        r->SetClearColor(kGrass);
        MaterialDraw track;
        track.material = st.trackField.material;
        track.texture0 = st.trackField.texture;
        track.texture1 = st.trackField.constants;
        track.center = st.trackField.bounds.Center();
        track.size = st.trackField.bounds.Size();
        track.params[0] = st.track.Params().roadHalfWidth;
        track.params[1] = st.track.Params().roadHalfWidth + st.track.Params().grassWidth;
        track.params[2] = race->showSpeedGuide ? 1.0f : 0.0f;
        track.params[3] = st.track.Length();
        track.layer = -100;
        r->DrawMaterial(track);
        // skid / grass dust hint under sliding cars
        const float alpha = c.time ? c.time->interpolation : 1.0f;
        world.Each<Car, WorldTransform>([&](Entity, Car& car, WorldTransform& wt) {
            const Vec2 drawPos = wt.Interpolated(alpha).position; // same pose as the car sprite
            if (car.slip > 0.2f) {
                r->DrawCircle(drawPos, 1.6f, (car.onGrass ? Color::FromHex(0x7A5C3AFF) : Color::Black()).WithAlpha(0.25f * car.slip), 5);
            }
            if (car.driver == DriverKind::Neural) {
                r->DrawText("NN", drawPos + Vec2{-0.9f, 2.6f}, 0.9f, Color::White().WithAlpha(0.85f), 30, DrawSpace::World);
            }
            if (car.wallHitTimer > 0.0f) {
                r->DrawCircle(drawPos, 3.0f * car.wallHitTimer, Color::Yellow().WithAlpha(0.5f), 20);
            }
        });
        // Gizmos (F3) on the player's car, and the mouse-drive target line.
        if (race->player.IsValid()) {
            if (const WorldTransform* wt = world.Get<WorldTransform>(race->player)) {
                if (race->showGizmos) {
                    if (IPhysicsWorld* physics = c.services->Get<IPhysicsWorld>()) { DrawWhiskers(*r, *physics, wt->Interpolated(alpha)); }
                }
                if (race->mouseDrive && !race->autopilot) {
                    const Color col = race->mouseReverse ? Color::FromHex(0xE5383BFF) : Color::FromHex(0x8ECAE6FF);
                    r->DrawLine(wt->Interpolated(alpha).position, race->mouseTarget, 0.15f, col.WithAlpha(0.6f), 24);
                    r->DrawCircle(race->mouseTarget, 0.7f, col.WithAlpha(0.8f), 24, 16);
                }
            }
        }
        // FPS: frames counted over half a second. (An average of 1/dt wanders with timer jitter even when vsync
        // holds the display rate exactly.)
        const float dt = c.time ? c.time->unscaledDeltaTime : 0.0f;
        st.fpsTime += dt;
        ++st.fpsFrames;
        if (st.fpsTime >= 0.5f) {
            st.fps = static_cast<float>(st.fpsFrames) / st.fpsTime;
            st.fpsTime = 0.0f;
            st.fpsFrames = 0;
        }
        DrawArcadeWorld(*r, world, *race, alpha, c.time ? c.time->elapsed : 0.0);
        if (st.menu.screen != MenuScreen::Title) {
            DrawHud(*r, world, st, *race);
            DrawArcadeHud(*r, world, *race, c.time ? c.time->elapsed : 0.0);
        }
        DrawMenu(c, *r, st, *race);
        if (race->showGizmos && race->autopilot) {
            DrawNetworkPanel(*r, st.neuralTrace, c.assets->Get(NeuralNetworkHandle{st.neuralModel}), c.time ? c.time->elapsed : 0.0);
        }
    }, ctx.owner, -10);
}

} // namespace turbo
