#pragma once
// Procedurally generated closed-loop circuit.
//
// Generation: jittered polar control points (star-shaped => never self-intersects) -> centripetal
// Catmull-Rom spline -> resampled every ~2 m -> smoothed until no corner is tighter than the minimum
// radius -> road edges, grass band and walls offset along the normals.
// Analysis: curvature at every sample gives the maximum cornering speed v = sqrt(mu*g/kappa);
// a backward (braking) and forward (acceleration) pass turn that into a lap speed profile, used by
// the AI, the green-to-red speed guide and the RL reward.
#include <cstdint>
#include <vector>
#include "macro/core/Math.hpp"
#include "macro/core/Random.hpp"

namespace turbo {

using macro::Vec2;

struct TrackParams {
    int controlPoints = 14;
    float minRadius = 120.0f;       ///< m, polar radius range of control points
    float maxRadius = 260.0f;
    float angleJitter = 0.35f;      ///< fraction of the angular step
    float roadHalfWidth = 7.0f;     ///< m
    float grassWidth = 14.0f;       ///< m on each side before the wall
    float sampleSpacing = 2.0f;     ///< m
    float minCornerRadius = 22.0f;  ///< m, enforced by smoothing
    // speed profile
    // Calibrated against tests/car_dynamics.cpp (peak ~1.2 g lateral, ~12.5 m/s^2 braking, ~60 m/s top),
    // with a safety margin so the guide is achievable.
    float grip = 1.1f;              ///< lateral acceleration budget in g
    float maxSpeed = 58.0f;         ///< m/s
    float maxBrakeDecel = 9.0f;     ///< m/s^2
    float maxAccel = 4.5f;          ///< m/s^2
};

/// Geometric quality of a generated circuit.
struct TrackStats {
    float minCornerRadius = 0.0f;  ///< m, tightest corner of the centre line
    float minClearance = 0.0f;     ///< m, closest approach between non-adjacent parts of the centre line
    int attempts = 1;              ///< generation attempts until the circuit was valid
};

struct TrackSample {
    Vec2 center{};
    Vec2 tangent{};      ///< unit, direction of travel
    Vec2 normal{};       ///< unit, left of travel
    float distance = 0;  ///< arc length from the start line
    float curvature = 0; ///< signed, + = turning left
    float targetSpeed = 0;
};

struct TrackProjection {
    std::uint32_t index = 0;
    float distance = 0.0f;   ///< arc length of the projected point
    float lateral = 0.0f;    ///< signed offset from the centre line (+ left)
    Vec2 tangent{};
};

class Track {
public:
    void Generate(std::uint64_t seed, const TrackParams& params = {});

    const TrackParams& Params() const noexcept { return m_params; }
    const TrackStats& Stats() const noexcept { return m_stats; }
    /// Walls of different track sections must not overlap: clearance > 2 * (road + grass) + margin.
    float RequiredClearance() const noexcept { return 2.0f * (m_params.roadHalfWidth + m_params.grassWidth) + 6.0f; }
    const std::vector<TrackSample>& Samples() const noexcept { return m_samples; }
    float Length() const noexcept { return m_length; }
    std::size_t Size() const noexcept { return m_samples.size(); }
    const TrackSample& At(std::size_t i) const noexcept { return m_samples[i % m_samples.size()]; }
    std::size_t IndexAtDistance(float distance) const noexcept;
    const TrackSample& SampleAtDistance(float distance) const noexcept { return At(IndexAtDistance(distance)); }

    /// Nearest centre-line point; `hint` makes this O(window) instead of O(n) for moving cars.
    TrackProjection Project(Vec2 point, std::uint32_t hint, bool fullSearch = false) const noexcept;
    bool IsOnRoad(const TrackProjection& p) const noexcept { return std::abs(p.lateral) <= m_params.roadHalfWidth; }

    /// Polylines for physics walls (closed loops).
    std::vector<Vec2> WallLoop(bool left) const;
    /// Grid slot `i` (0 = pole) behind the start line.
    macro::Transform2D GridSlot(int i) const;
    /// Signed curvature averaged over [distance, distance + span] (AI and RL look-ahead).
    float CurvatureAhead(float distance, float span) const noexcept;

private:
    void BuildSpline(const std::vector<Vec2>& controls);
    void Smooth();
    void ComputeFrames();
    void ComputeSpeedProfile();
    bool GenerateOnce(macro::Random& rng);
    TrackStats Measure() const;

    TrackParams m_params{};
    TrackStats m_stats{};
    std::vector<TrackSample> m_samples;
    float m_length = 0.0f;
};

} // namespace turbo
