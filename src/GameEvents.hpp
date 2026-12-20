#pragma once
// Game-level events. Systems publish these instead of calling each other, e.g. the race system does
// not know that a countdown beep is a sound - the presentation layer decides that.
#include "macro/core/Ecs.hpp"
#include "macro/core/Math.hpp"

namespace turbo {

struct RaceBeepEvent { bool go = false; };
struct RaceStartedEvent {};
struct RaceFinishedEvent {};
struct LapCompletedEvent { macro::Entity car{}; int lap = 0; float lapTime = 0.0f; };
struct CarFinishedEvent { macro::Entity car{}; int place = 0; };
struct CarImpactEvent { macro::Entity car{}; macro::Vec2 point{}; float speed = 0.0f; bool wall = false; };

// Arcade mode
enum class ItemKind : std::uint8_t;
struct ItemPickedEvent { macro::Entity car{}; macro::Vec2 point{}; };
struct ItemUsedEvent { macro::Entity car{}; ItemKind item{}; macro::Vec2 point{}; };
struct CarHitEvent { macro::Entity car{}; macro::Entity by{}; macro::Vec2 point{}; float damage = 0.0f; bool blocked = false; };
struct CarWreckedEvent { macro::Entity car{}; macro::Vec2 point{}; bool out = false; };
} // namespace turbo
