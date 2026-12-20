#include "Track.hpp"
#include <algorithm>
#include <cmath>

namespace turbo {

using macro::kPi;
using macro::kTau;

void Track::Generate(std::uint64_t seed, const TrackParams& params) {
    m_params = params;
    // Deterministic retry: the same seed always walks the same sequence of candidates.
    macro::Random rng(seed, 0x7261636b /* 'rack' stream */);
    constexpr int kMaxAttempts = 64;
    int attempt = 1;
    for (; attempt <= kMaxAttempts; ++attempt) {
        if (GenerateOnce(rng)) { break; }
    }
    m_stats = Measure();
    m_stats.attempts = std::min(attempt, kMaxAttempts);
}

bool Track::GenerateOnce(macro::Random& rng) {
    const TrackParams& params = m_params;
    const int n = std::max(6, params.controlPoints);
    std::vector<Vec2> controls;
    controls.reserve(static_cast<std::size_t>(n));
    const float step = kTau / static_cast<float>(n);
    float radius = rng.Range(params.minRadius, params.maxRadius);
    for (int i = 0; i < n; ++i) {
        // Angles stay strictly increasing (jitter < half a step) so the polygon is star-shaped, and the
        // radius random-walks so neighbouring points cannot form needle-like spikes.
        const float angle = step * static_cast<float>(i) + rng.Range(-params.angleJitter, params.angleJitter) * step * 0.5f;
        radius = std::clamp(radius + rng.Range(-0.35f, 0.35f) * (params.maxRadius - params.minRadius), params.minRadius, params.maxRadius);
        controls.push_back(Vec2::FromAngle(angle) * radius);
    }
    BuildSpline(controls);
    Smooth();
    ComputeFrames();
    ComputeSpeedProfile();
    const TrackStats stats = Measure();
    return stats.minCornerRadius >= params.minCornerRadius * 0.95f && stats.minClearance >= RequiredClearance();
}

TrackStats Track::Measure() const {
    TrackStats st;
    const std::size_t n = m_samples.size();
    st.minCornerRadius = 1e9f;
    for (const auto& s : m_samples) {
        if (std::abs(s.curvature) > 1e-6f) { st.minCornerRadius = std::min(st.minCornerRadius, 1.0f / std::abs(s.curvature)); }
    }
    // Clearance: closest pair of samples that are far apart *along* the track.
    st.minClearance = 1e9f;
    const float skip = RequiredClearance() * 2.0f;
    for (std::size_t i = 0; i < n; i += 2) {
        for (std::size_t j = i + 2; j < n; j += 2) {
            float along = std::abs(m_samples[j].distance - m_samples[i].distance);
            along = std::min(along, m_length - along);
            if (along < skip) { continue; }
            st.minClearance = std::min(st.minClearance, Vec2::Distance(m_samples[i].center, m_samples[j].center));
        }
    }
    return st;
}

void Track::BuildSpline(const std::vector<Vec2>& c) {
    // Centripetal Catmull-Rom, densely sampled, then resampled at constant spacing.
    std::vector<Vec2> dense;
    const std::size_t n = c.size();
    constexpr int kSub = 64;
    for (std::size_t i = 0; i < n; ++i) {
        const Vec2 p0 = c[(i + n - 1) % n], p1 = c[i], p2 = c[(i + 1) % n], p3 = c[(i + 2) % n];
        auto knot = [](Vec2 a, Vec2 b, float t) { return t + std::sqrt(std::max(Vec2::Distance(a, b), 1e-3f)); };
        const float t0 = 0.0f, t1 = knot(p0, p1, t0), t2 = knot(p1, p2, t1), t3 = knot(p2, p3, t2);
        for (int s = 0; s < kSub; ++s) {
            const float t = macro::Lerp(t1, t2, static_cast<float>(s) / kSub);
            const Vec2 a1 = p0 * ((t1 - t) / (t1 - t0)) + p1 * ((t - t0) / (t1 - t0));
            const Vec2 a2 = p1 * ((t2 - t) / (t2 - t1)) + p2 * ((t - t1) / (t2 - t1));
            const Vec2 a3 = p2 * ((t3 - t) / (t3 - t2)) + p3 * ((t - t2) / (t3 - t2));
            const Vec2 b1 = a1 * ((t2 - t) / (t2 - t0)) + a2 * ((t - t0) / (t2 - t0));
            const Vec2 b2 = a2 * ((t3 - t) / (t3 - t1)) + a3 * ((t - t1) / (t3 - t1));
            dense.push_back(b1 * ((t2 - t) / (t2 - t1)) + b2 * ((t - t1) / (t2 - t1)));
        }
    }
    // Resample at constant arc-length spacing.
    m_samples.clear();
    float carry = 0.0f;
    for (std::size_t i = 0; i < dense.size(); ++i) {
        const Vec2 a = dense[i], b = dense[(i + 1) % dense.size()];
        const float seg = Vec2::Distance(a, b);
        float d = carry;
        while (d < seg) {
            TrackSample s;
            s.center = macro::Lerp(a, b, d / seg);
            m_samples.push_back(s);
            d += m_params.sampleSpacing;
        }
        carry = d - seg;
    }
}

void Track::Smooth() {
    // Laplacian smoothing until every corner respects the minimum radius (bounded iterations).
    const std::size_t n = m_samples.size();
    for (int iter = 0; iter < 400; ++iter) {
        float minRadius = 1e9f;
        std::vector<Vec2> next(n);
        for (std::size_t i = 0; i < n; ++i) {
            const Vec2 a = m_samples[(i + n - 1) % n].center, b = m_samples[i].center, c = m_samples[(i + 1) % n].center;
            next[i] = b * 0.5f + (a + c) * 0.25f;
            const float cross = std::abs((b - a).Cross(c - b));
            const float denom = Vec2::Distance(a, b) * Vec2::Distance(b, c) * Vec2::Distance(a, c);
            if (cross > 1e-6f) { minRadius = std::min(minRadius, denom / (2.0f * cross)); }
        }
        if (minRadius >= m_params.minCornerRadius && iter >= 4) { break; }
        for (std::size_t i = 0; i < n; ++i) { m_samples[i].center = next[i]; }
    }
}

void Track::ComputeFrames() {
    const std::size_t n = m_samples.size();
    // Ensure counter-clockwise travel so "left" is the infield.
    float area = 0.0f;
    for (std::size_t i = 0; i < n; ++i) { area += m_samples[i].center.Cross(m_samples[(i + 1) % n].center); }
    if (area < 0.0f) { std::reverse(m_samples.begin(), m_samples.end()); }

    m_length = 0.0f;
    for (std::size_t i = 0; i < n; ++i) {
        TrackSample& s = m_samples[i];
        const Vec2 prev = m_samples[(i + n - 1) % n].center, next = m_samples[(i + 1) % n].center;
        s.tangent = (next - prev).Normalized();
        s.normal = s.tangent.Perp();
        s.distance = m_length;
        m_length += Vec2::Distance(s.center, next);
    }
    for (std::size_t i = 0; i < n; ++i) {
        // Signed curvature from the turning of the tangent over a +-3 sample window.
        const TrackSample& a = m_samples[(i + n - 3) % n];
        const TrackSample& b = m_samples[(i + 3) % n];
        const float dTheta = macro::WrapAngle(b.tangent.Angle() - a.tangent.Angle());
        m_samples[i].curvature = dTheta / (6.0f * m_params.sampleSpacing);
    }
}

void Track::ComputeSpeedProfile() {
    const std::size_t n = m_samples.size();
    constexpr float g = 9.81f;
    for (auto& s : m_samples) {
        const float k = std::abs(s.curvature);
        s.targetSpeed = k > 1e-5f ? std::min(m_params.maxSpeed, std::sqrt(m_params.grip * g / k)) : m_params.maxSpeed;
    }
    const float ds = m_params.sampleSpacing;
    // Two passes around the loop so the constraint propagates across the start line.
    for (int pass = 0; pass < 2; ++pass) {
        for (std::size_t k = 0; k < n; ++k) { // backward: brake in time for the next corner
            const std::size_t i = n - 1 - k;
            const float next = m_samples[(i + 1) % n].targetSpeed;
            m_samples[i].targetSpeed = std::min(m_samples[i].targetSpeed, std::sqrt(next * next + 2.0f * m_params.maxBrakeDecel * ds));
        }
        for (std::size_t i = 0; i < n; ++i) { // forward: limited acceleration out of corners
            const float prev = m_samples[(i + n - 1) % n].targetSpeed;
            m_samples[i].targetSpeed = std::min(m_samples[i].targetSpeed, std::sqrt(prev * prev + 2.0f * m_params.maxAccel * ds));
        }
    }
}

std::size_t Track::IndexAtDistance(float distance) const noexcept {
    if (m_samples.empty() || !std::isfinite(distance) || !(m_length > 0.0f)) { return 0; }
    distance = std::fmod(distance, m_length);
    if (distance < 0.0f) { distance += m_length; }
    return static_cast<std::size_t>(distance / m_length * static_cast<float>(m_samples.size())) % m_samples.size();
}

TrackProjection Track::Project(Vec2 point, std::uint32_t hint, bool fullSearch) const noexcept {
    const std::size_t n = m_samples.size();
    std::size_t best = hint % n;
    float bestD = Vec2::DistanceSq(point, m_samples[best].center);
    auto consider = [&](std::size_t i) {
        const float d = Vec2::DistanceSq(point, m_samples[i].center);
        if (d < bestD) { bestD = d; best = i; }
    };
    if (fullSearch) {
        for (std::size_t i = 0; i < n; ++i) { consider(i); }
    } else {
        constexpr int kWindow = 40;
        for (int o = -kWindow; o <= kWindow; ++o) { consider((hint + n + static_cast<std::size_t>(o + static_cast<int>(n))) % n); }
    }
    const TrackSample& s = m_samples[best];
    const Vec2 d = point - s.center;
    TrackProjection p;
    p.index = static_cast<std::uint32_t>(best);
    p.distance = s.distance + d.Dot(s.tangent);
    if (p.distance < 0.0f) { p.distance += m_length; }
    if (p.distance >= m_length) { p.distance -= m_length; }
    p.lateral = d.Dot(s.normal);
    p.tangent = s.tangent;
    return p;
}

std::vector<Vec2> Track::WallLoop(bool left) const {
    const float offset = m_params.roadHalfWidth + m_params.grassWidth;
    std::vector<Vec2> pts;
    pts.reserve(m_samples.size() / 2);
    for (std::size_t i = 0; i < m_samples.size(); i += 2) { // every 2nd sample is plenty for walls
        const TrackSample& s = m_samples[i];
        pts.push_back(s.center + s.normal * (left ? offset : -offset));
    }
    // Box2D chains are one-sided: points must wind so the solid side faces outwards from the road.
    // Box2D chains are one-sided (solid side = right of the winding). The centre line runs
    // counter-clockwise, so the infield loop already faces the road; the outer loop is reversed.
    if (!left) { std::reverse(pts.begin(), pts.end()); }
    return pts;
}

macro::Transform2D Track::GridSlot(int i) const {
    const float back = 9.0f + 7.5f * static_cast<float>(i / 2);
    const float side = (i % 2 == 0) ? 2.8f : -2.8f;
    const TrackSample& s = SampleAtDistance(m_length - back);
    macro::Transform2D t;
    t.position = s.center + s.normal * side;
    t.rotation = s.tangent.Angle();
    return t;
}

float Track::CurvatureAhead(float distance, float span) const noexcept {
    const int count = std::max(1, static_cast<int>(span / m_params.sampleSpacing));
    const std::size_t start = IndexAtDistance(distance);
    float sum = 0.0f;
    for (int i = 0; i < count; ++i) { sum += At(start + static_cast<std::size_t>(i)).curvature; }
    return sum / static_cast<float>(count);
}

} // namespace turbo
