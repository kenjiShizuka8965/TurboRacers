#pragma once
// Neural opponents: a small MLP trained offline with tinygrad (python/train_driver.py) drives the car
// from the same observation vector the RL API exposes. The network is an *asset* with its own loader,
// registered by the game - the engine's AssetManager is extended without touching engine code.
#include <cstdint>
#include <span>
#include <vector>
#include "Components.hpp"
#include "GameState.hpp"
#include "macro/core/Assets.hpp"
#include "macro/core/Module.hpp"

namespace turbo {

/// Multi-layer perceptron loaded from an "MNN1" file. Heap data is fine here: assets are not components.
struct NeuralNetwork {
    struct Layer {
        std::uint32_t inputs = 0, outputs = 0;
        bool tanh = false;
        std::vector<float> weights; ///< row-major [outputs][inputs]
        std::vector<float> bias;
    };
    std::vector<Layer> layers;
    bool isFallback = false;

    std::size_t InputSize() const noexcept { return layers.empty() ? 0 : layers.front().inputs; }
    /// Runs the network; returns raw outputs.
    std::vector<float> Forward(std::span<const float> input) const;
    /// Same, also recording every layer's activations (for visualisation).
    std::vector<float> Forward(std::span<const float> input, std::vector<std::vector<float>>& activations) const;
};
using NeuralNetworkHandle = macro::AssetHandle<NeuralNetwork>;

/// Marks a car driven by a neural network (component: trivially copyable).
struct NeuralDriver {
    NeuralNetworkHandle model{};
    float lastThrottle = 0.0f; ///< previous action, part of the observation
    float lastSteer = 0.0f;
    // Actions are held between decisions so the network runs at the rate it was trained at.
    float decisionTimer = 0.0f;
    float heldThrottle = 0.0f, heldSteer = 0.0f, heldBrake = 0.0f;
};

/// Decision rate used for training (python/train_driver.py: 60 Hz simulation, frame_skip = 2).
inline constexpr float kNeuralDecisionInterval = 1.0f / 30.0f;

/// Registers the .mnn asset loader with the engine's AssetManager (and unregisters it before unload).
void RegisterNeuralAssets(macro::EngineContext& ctx);
void UnregisterNeuralAssets(macro::EngineContext& ctx);

CarControls ComputeNeuralControls(GameState& state, macro::IPhysicsWorld& physics, const NeuralNetwork& net, const Car& car,
                                  NeuralDriver& driver, const macro::Transform2D& pose, macro::Vec2 velocity, float dt,
                                  GameState::NeuralTrace* trace = nullptr);

} // namespace turbo
