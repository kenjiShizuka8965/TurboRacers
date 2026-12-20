#include "NeuralDriver.hpp"
#include <cmath>
#include <cstring>
#include "RlBridge.hpp"
#include "macro/core/Simd.hpp"

namespace turbo {

using namespace macro;

std::vector<float> NeuralNetwork::Forward(std::span<const float> input) const {
    std::vector<std::vector<float>> unused;
    return Forward(input, unused);
}

std::vector<float> NeuralNetwork::Forward(std::span<const float> input, std::vector<std::vector<float>>& activations) const {
    activations.resize(layers.size());
    std::size_t layerIndex = 0;
    std::vector<float> a(input.begin(), input.end()), b;
    for (const Layer& l : layers) {
        if (a.size() < l.inputs) { a.resize(l.inputs, 0.0f); } // malformed chain: missing inputs read as zero
        b.resize(l.outputs);
        // SIMD dense layer (macro/core/Simd.hpp): one 8-wide dot product per output neuron.
        simd::MatVec(l.weights.data(), l.bias.data(), a.data(), b.data(), l.outputs, l.inputs);
        if (l.tanh) {
            for (float& v : b) { v = std::tanh(v); }
        }
        activations[layerIndex++] = b;
        a.swap(b);
    }
    return a;
}

namespace {

class NeuralNetworkLoader final : public IAssetLoader {
public:
    TypeId AssetType() const override { return TypeIdOf<NeuralNetwork>(); }
    std::string_view DebugName() const override { return "NeuralNetworkLoader (game)"; }
    std::vector<std::string> Extensions() const override { return {"mnn"}; }

    std::shared_ptr<void> Load(const ByteBuffer& bytes, const Uri&) override {
        auto net = std::make_shared<NeuralNetwork>();
        std::size_t pos = 0;
        auto read = [&](void* dst, std::size_t n) {
            if (pos + n > bytes.size()) { return false; }
            std::memcpy(dst, bytes.data() + pos, n);
            pos += n;
            return true;
        };
        char magic[4];
        std::uint32_t count = 0;
        if (!read(magic, 4) || std::memcmp(magic, "MNN1", 4) != 0 || !read(&count, 4) || count == 0 || count > 16) { return nullptr; }
        for (std::uint32_t k = 0; k < count; ++k) {
            NeuralNetwork::Layer l;
            std::uint32_t act = 0;
            if (!read(&l.inputs, 4) || !read(&l.outputs, 4) || !read(&act, 4)) { return nullptr; }
            if (l.inputs == 0 || l.outputs == 0 || l.inputs > 4096 || l.outputs > 4096) { return nullptr; }
            l.tanh = act == 1;
            l.weights.resize(static_cast<std::size_t>(l.inputs) * l.outputs);
            l.bias.resize(l.outputs);
            if (!read(l.weights.data(), l.weights.size() * 4) || !read(l.bias.data(), l.bias.size() * 4)) { return nullptr; }
            net->layers.push_back(std::move(l));
        }
        if (net->InputSize() != kObservationSize || net->layers.back().outputs != 3) { return nullptr; }
        return net;
    }
    /// Missing model: an empty network; cars fall back to the steering-behaviour AI.
    std::shared_ptr<void> CreateFallback(const Uri&) override {
        auto net = std::make_shared<NeuralNetwork>();
        net->isFallback = true;
        return net;
    }
};

} // namespace

void RegisterNeuralAssets(EngineContext& ctx) { ctx.assets->RegisterLoader(std::make_unique<NeuralNetworkLoader>()); }
// The loader's code lives in this (hot-reloadable) library, so it must be removed before unloading.
void UnregisterNeuralAssets(EngineContext& ctx) { ctx.assets->UnregisterLoader(TypeIdOf<NeuralNetwork>()); }

CarControls ComputeNeuralControls(GameState& state, IPhysicsWorld& physics, const NeuralNetwork& net, const Car& car,
                                  NeuralDriver& driver, const Transform2D& pose, Vec2 velocity, float dt, GameState::NeuralTrace* trace) {
    driver.decisionTimer -= dt;
    if (driver.decisionTimer > 0.0f) {
        return CarControls{driver.heldThrottle, driver.heldBrake, driver.heldSteer, false};
    }
    driver.decisionTimer += kNeuralDecisionInterval;
    float obs[kObservationSize];
    RlAgent memory;
    memory.lastThrottle = driver.lastThrottle;
    memory.lastSteer = driver.lastSteer;
    BuildObservation(state, physics, car, pose, velocity, memory, obs);
    std::vector<std::vector<float>> activations;
    const std::vector<float> out = net.Forward(obs, activations);
    if (trace) {
        trace->valid = true;
        trace->input.assign(obs, obs + kObservationSize);
        trace->activations = std::move(activations);
    }
    CarControls c;
    c.throttle = 1.0f / (1.0f + std::exp(-out[0]));
    c.steer = std::tanh(out[1]);
    c.brake = 1.0f / (1.0f + std::exp(-out[2]));
    if (c.brake < 0.1f) { c.brake = 0.0f; }
    if (std::abs(car.speed) < 1.0f) { c.brake = 0.0f; } // a held brake at a standstill would engage reverse
    driver.lastThrottle = c.throttle - c.brake;
    driver.lastSteer = c.steer;
    driver.heldThrottle = c.throttle;
    driver.heldSteer = c.steer;
    driver.heldBrake = c.brake;
    return c;
}

} // namespace turbo
