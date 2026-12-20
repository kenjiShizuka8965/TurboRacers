// turbo_train - trains the Turbo Racers neural driver in C++ (replaces python/train_driver.py and
// python/evolve_driver.py; the Python scripts remain as references).
//
//   zig build train -- imitate  --out assets/models/driver.mnn         DAgger imitation of the built-in AI
//   zig build train -- evolve   --init assets/models/driver.mnn --out assets/models/driver_evolved.mnn
//   zig build train -- bench    --model assets/models/driver.mnn       distance score on validation tracks
//   zig build train -- eval                                            race benchmark of the installed model
//
// The simulation is the engine's headless C API (macro_sim.h), linked directly: no Python, no ctypes.
// Several independent simulations run at once on the engine's job system - DAgger data collection,
// evolution races and benchmarks are all embarrassingly parallel. Back-propagation splits each minibatch
// across the workers (per-worker gradient buffers, reduced afterwards). Dense-layer maths goes through
// macro/core/Simd.hpp (8-wide vector extensions).
//
// Network: 21 observations -> 64 tanh -> 64 tanh -> 3 (throttle = sigmoid, steer = tanh, brake = sigmoid),
// saved as MNN1 - the format the game's NeuralNetwork loader reads.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <numeric>
#include <random>
#include <span>
#include <string>
#include <vector>
#include "macro/core/JobSystem.hpp"
#include "macro/core/Simd.hpp"
#include "macro_sim.h"

namespace fs = std::filesystem;
using macro::simd::Axpy;
using macro::simd::MatTVec;
using macro::simd::MatVec;
using macro::simd::OuterAdd;

namespace {

constexpr int kObs = 21, kAct = 3, kHidden = 64, kGrid = 6, kTelemetryStride = 14;
constexpr float kHz = 60.0f;
constexpr int kFrameSkip = 2; // the game's NeuralDriver decides at 30 Hz

// ---------------------------------------------------------------- multi-layer perceptron
struct Mlp {
    struct Layer {
        int in = 0, out = 0;
        bool tanh = false;
        std::size_t w = 0, b = 0; ///< offsets into params
    };
    std::vector<Layer> layers;
    std::vector<float> params; ///< all weights and biases, flat (one Adam state, one gradient buffer)

    static Mlp Create(std::span<const int> sizes, std::mt19937& rng) {
        Mlp m;
        std::size_t offset = 0;
        for (std::size_t i = 0; i + 1 < sizes.size(); ++i) {
            Layer l{sizes[i], sizes[i + 1], i + 2 < sizes.size(), offset, offset + static_cast<std::size_t>(sizes[i]) * sizes[i + 1]};
            offset = l.b + l.out;
            m.layers.push_back(l);
        }
        m.params.resize(offset);
        for (const Layer& l : m.layers) { // uniform(-1/sqrt(in), 1/sqrt(in)), as torch/tinygrad Linear
            std::uniform_real_distribution<float> u(-1.0f / std::sqrt(float(l.in)), 1.0f / std::sqrt(float(l.in)));
            for (std::size_t k = l.w; k < l.b + l.out; ++k) { m.params[k] = u(rng); }
        }
        return m;
    }
    int MaxWidth() const {
        int w = 0;
        for (const Layer& l : layers) { w = std::max({w, l.in, l.out}); }
        return w;
    }

    /// Raw outputs. `scratch` needs 2 * MaxWidth() floats.
    void Forward(const float* x, float* out, float* scratch) const {
        const int width = MaxWidth();
        float* a = scratch;
        float* b = scratch + width;
        std::memcpy(a, x, sizeof(float) * layers.front().in);
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const Layer& l = layers[i];
            float* dst = i + 1 == layers.size() ? out : b;
            MatVec(&params[l.w], &params[l.b], a, dst, l.out, l.in);
            if (l.tanh) {
                for (int k = 0; k < l.out; ++k) { dst[k] = std::tanh(dst[k]); }
            }
            std::swap(a, b);
        }
    }

    bool Save(const fs::path& path) const {
        if (path.has_parent_path()) { fs::create_directories(path.parent_path()); }
        std::ofstream f(path, std::ios::binary);
        if (!f) { return false; }
        const std::uint32_t count = static_cast<std::uint32_t>(layers.size());
        f.write("MNN1", 4).write(reinterpret_cast<const char*>(&count), 4);
        for (const Layer& l : layers) {
            const std::uint32_t h[3] = {std::uint32_t(l.in), std::uint32_t(l.out), l.tanh ? 1u : 0u};
            f.write(reinterpret_cast<const char*>(h), sizeof(h));
            f.write(reinterpret_cast<const char*>(&params[l.w]), std::streamsize(sizeof(float) * (l.b + l.out - l.w)));
        }
        return bool(f);
    }

    static bool Load(const fs::path& path, Mlp& m) {
        std::ifstream f(path, std::ios::binary);
        char magic[4];
        std::uint32_t count = 0;
        if (!f.read(magic, 4) || std::memcmp(magic, "MNN1", 4) != 0 || !f.read(reinterpret_cast<char*>(&count), 4) || count == 0 || count > 16) {
            return false;
        }
        m = {};
        for (std::uint32_t k = 0; k < count; ++k) {
            std::uint32_t h[3];
            if (!f.read(reinterpret_cast<char*>(h), sizeof(h)) || h[0] == 0 || h[1] == 0 || h[0] > 4096 || h[1] > 4096) { return false; }
            Layer l{int(h[0]), int(h[1]), h[2] == 1, m.params.size(), m.params.size() + std::size_t(h[0]) * h[1]};
            m.params.resize(l.b + l.out);
            if (!f.read(reinterpret_cast<char*>(&m.params[l.w]), std::streamsize(sizeof(float) * (l.b + l.out - l.w)))) { return false; }
            m.layers.push_back(l);
        }
        return m.layers.front().in == kObs && m.layers.back().out == kAct;
    }
};

float Sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

/// Raw outputs -> controls, with the same post-processing as the game's NeuralDriver (game mode) or the
/// plain squash used while imitating (train mode, matches python/train_driver.py np_act).
void Act(const Mlp& net, const float* obs, float* action, float* scratch, bool gameRules) {
    float z[kAct];
    net.Forward(obs, z, scratch);
    action[0] = Sigmoid(z[0]);
    action[1] = std::tanh(z[1]);
    action[2] = Sigmoid(z[2]);
    if (gameRules) {
        if (action[2] < 0.1f) { action[2] = 0.0f; }
        if (obs[9] * 80.0f < 1.0f) { action[2] = 0.0f; } // a held brake at rest would engage reverse
    }
}

// ---------------------------------------------------------------- Adam + minibatch back-propagation
struct Adam {
    float lr = 1e-3f, beta1 = 0.9f, beta2 = 0.999f, eps = 1e-8f;
    std::vector<float> m, v;
    int t = 0;
    void Step(std::vector<float>& params, const std::vector<float>& grad) {
        if (m.size() != params.size()) { m.assign(params.size(), 0.0f), v.assign(params.size(), 0.0f); }
        ++t;
        const float c1 = 1.0f / (1.0f - std::pow(beta1, float(t))), c2 = 1.0f / (1.0f - std::pow(beta2, float(t)));
        float* MACRO_RESTRICT p = params.data();
        float* MACRO_RESTRICT pm = m.data();
        float* MACRO_RESTRICT pv = v.data();
        const float* MACRO_RESTRICT g = grad.data();
        const std::size_t n = params.size();
        MACRO_VECTORIZE
        for (std::size_t i = 0; i < n; ++i) {
            pm[i] = beta1 * pm[i] + (1.0f - beta1) * g[i];
            pv[i] = beta2 * pv[i] + (1.0f - beta2) * g[i] * g[i];
            p[i] -= lr * (pm[i] * c1) / (std::sqrt(pv[i] * c2) + eps);
        }
    }
};

struct Dataset {
    std::vector<float> x, y; ///< row-major N x kObs, N x kAct
    std::size_t Size() const { return y.size() / kAct; }
};

/// Weighted MSE on the squashed outputs (steering weighted x3), gradient accumulated into `grad`.
/// Works for any depth: activations are kept per layer in `acts`.
float AccumulateGradient(const Mlp& net, const float* x, const float* y, float scale, std::vector<float>& grad, std::vector<std::vector<float>>& acts,
                         std::vector<float>& delta, std::vector<float>& back) {
    static constexpr float kWeights[kAct] = {1.0f, 3.0f, 1.0f};
    const std::size_t L = net.layers.size();
    acts.resize(L + 1);
    acts[0].assign(x, x + kObs);
    for (std::size_t i = 0; i < L; ++i) {
        const Mlp::Layer& l = net.layers[i];
        acts[i + 1].resize(l.out);
        MatVec(&net.params[l.w], &net.params[l.b], acts[i].data(), acts[i + 1].data(), l.out, l.in);
        if (l.tanh) {
            for (float& v : acts[i + 1]) { v = std::tanh(v); }
        }
    }
    const float* z = acts[L].data();
    const float p[kAct] = {Sigmoid(z[0]), std::tanh(z[1]), Sigmoid(z[2])};
    const float dp[kAct] = {p[0] * (1 - p[0]), 1 - p[1] * p[1], p[2] * (1 - p[2])};
    float loss = 0.0f;
    delta.resize(kAct);
    for (int k = 0; k < kAct; ++k) {
        const float e = p[k] - y[k];
        loss += kWeights[k] * e * e;
        delta[k] = 2.0f * kWeights[k] * e * dp[k] * scale;
    }
    for (std::size_t i = L; i-- > 0;) {
        const Mlp::Layer& l = net.layers[i];
        OuterAdd(delta.data(), acts[i].data(), &grad[l.w], l.out, l.in);
        Axpy(1.0f, delta.data(), &grad[l.b], l.out);
        if (i == 0) { break; }
        back.resize(l.in);
        MatTVec(&net.params[l.w], delta.data(), back.data(), l.out, l.in);
        const std::vector<float>& h = acts[i]; // tanh output of the previous layer
        delta.resize(l.in);
        for (int k = 0; k < l.in; ++k) { delta[k] = back[k] * (1.0f - h[k] * h[k]); }
    }
    return loss * scale;
}

float TrainBehaviourCloning(macro::IJobSystem& jobs, Mlp& net, Adam& opt, const Dataset& data, int iterations, int batch, std::mt19937& rng) {
    const std::uint32_t chunks = std::max(1u, jobs.WorkerCount() + 1);
    struct Worker {
        std::vector<float> grad;
        std::vector<std::vector<float>> acts;
        std::vector<float> delta, back;
        float loss = 0.0f;
    };
    std::vector<Worker> workers(chunks);
    std::vector<float> grad(net.params.size());
    std::vector<std::uint32_t> idx(batch);
    std::uniform_int_distribution<std::uint32_t> pick(0, std::uint32_t(data.Size() - 1));
    const float scale = 1.0f / float(batch * kAct);
    float loss = 0.0f;
    for (int it = 0; it < iterations; ++it) {
        for (auto& i : idx) { i = pick(rng); }
        jobs.ParallelFor(chunks, 1, [&](std::uint32_t begin, std::uint32_t end, std::uint32_t) {
            for (std::uint32_t c = begin; c < end; ++c) {
                Worker& w = workers[c];
                w.grad.assign(net.params.size(), 0.0f);
                w.loss = 0.0f;
                for (std::size_t s = c; s < idx.size(); s += chunks) {
                    w.loss += AccumulateGradient(net, &data.x[std::size_t(idx[s]) * kObs], &data.y[std::size_t(idx[s]) * kAct], scale, w.grad, w.acts,
                                                 w.delta, w.back);
                }
            }
        });
        std::fill(grad.begin(), grad.end(), 0.0f);
        loss = 0.0f;
        for (const Worker& w : workers) {
            macro::simd::Add(w.grad.data(), grad.data(), grad.size());
            loss += w.loss;
        }
        opt.Step(net.params, grad);
    }
    return loss;
}

// ---------------------------------------------------------------- environment (one headless engine)
class Env {
public:
    Env(const std::string& gameDir, std::uint64_t seed) {
        MacroSimConfig cfg{gameDir.c_str(), "turbo_racers", seed, kHz};
        m_sim = macro_sim_create(&cfg);
        for (int i = 0; i < 8; ++i) {
            const std::string car = "car" + std::to_string(i);
            m_names.push_back({car + ".obs", car + ".action", car + ".reward", car + ".done", car + ".expert"});
        }
    }
    ~Env() {
        if (m_sim) { macro_sim_destroy(m_sim); }
    }
    Env(const Env&) = delete;
    Env& operator=(const Env&) = delete;
    bool Valid() const { return m_sim != nullptr; }

    /// game.config = [cars, laps, agent cars, -, neural opponents, first agent's grid slot]
    void Start(std::initializer_list<float> config, std::uint64_t seed) {
        const std::vector<float> c(config);
        macro_sim_write(m_sim, "game.config", c.data(), c.size());
        {
            // Box2D's world registry is process-global and not thread-safe: world creation/destruction is
            // serialised; stepping independent worlds in parallel is fine.
            static std::mutex s_resetLock;
            std::lock_guard lock(s_resetLock);
            macro_sim_reset(m_sim, seed);
        }
        macro_sim_step(m_sim, 1); // populate channels
    }
    void Observe(int car, float* obs) { macro_sim_read(m_sim, m_names[car].obs.c_str(), obs, kObs); }
    void Expert(int car, float* a) { macro_sim_read(m_sim, m_names[car].expert.c_str(), a, kAct); }
    void Action(int car, const float* a) { macro_sim_write(m_sim, m_names[car].action.c_str(), a, kAct); }
    float Reward(int car) { return Read1(m_names[car].reward.c_str()); }
    bool Done(int car) { return Read1(m_names[car].done.c_str()) > 0.5f; }
    void Step() { macro_sim_step(m_sim, 1); }
    float RaceTime() {
        float info[4] = {};
        macro_sim_read(m_sim, "race.info", info, 4);
        return info[0];
    }
    void Telemetry(int cars, float* out) { macro_sim_read(m_sim, "cars.state", out, std::size_t(cars) * kTelemetryStride); }
    float TrackLength() {
        float info[4] = {};
        macro_sim_read(m_sim, "race.info", info, 4);
        return info[2];
    }

private:
    float Read1(const char* channel) {
        float v = 0.0f;
        macro_sim_read(m_sim, channel, &v, 1);
        return v;
    }
    struct Names {
        std::string obs, action, reward, done, expert;
    };
    MacroSim* m_sim = nullptr;
    std::vector<Names> m_names;
};

/// Independent simulations shared by parallel jobs (a job borrows one for the duration of a race).
class EnvPool {
public:
    EnvPool(const std::string& dir, int count) {
        for (int i = 0; i < count; ++i) { // created serially: library copies and world slots are set up here
            auto env = std::make_unique<Env>(dir, 1 + i);
            if (!env->Valid()) { break; }
            m_free.push_back(env.get());
            m_all.push_back(std::move(env));
        }
    }
    int Size() const { return int(m_all.size()); }
    Env* Acquire() {
        std::lock_guard lock(m_lock);
        Env* e = m_free.back();
        m_free.pop_back();
        return e;
    }
    void Release(Env* e) {
        std::lock_guard lock(m_lock);
        m_free.push_back(e);
    }

private:
    std::mutex m_lock;
    std::vector<std::unique_ptr<Env>> m_all;
    std::vector<Env*> m_free;
};

struct Lease {
    EnvPool& pool;
    Env* env;
    explicit Lease(EnvPool& p) : pool(p), env(p.Acquire()) {}
    ~Lease() { pool.Release(env); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
};

// ---------------------------------------------------------------- shared procedures
struct Options {
    std::string bin, model, out, init;
    int threads = -1, dagger = 8, steps = 6000, iterations = 300, batch = 1024;
    int population = 8, elite = 2, generations = 60, races = 3, validateEvery = 5;
    int neural = 2;
    float seconds = 45.0f, sigma = 0.05f, grassPenalty = 0.5f, minutes = 4.0f;
    std::uint32_t seed = 0;
    std::vector<int> seeds;
};

/// DAgger rollouts: the expert (prob beta) or the learner drives, the expert's action is always the label.
Dataset Collect(macro::IJobSystem& jobs, EnvPool& pool, const Mlp* learner, float beta, int steps, std::span<const int> seeds, std::uint32_t seed) {
    const std::uint32_t parts = std::uint32_t(pool.Size());
    std::vector<Dataset> partial(parts);
    jobs.ParallelFor(parts, 1, [&](std::uint32_t begin, std::uint32_t end, std::uint32_t) {
        for (std::uint32_t p = begin; p < end; ++p) {
            Lease lease(pool);
            Env& env = *lease.env;
            std::mt19937 rng(seed * 7919u + p);
            std::vector<float> scratch(learner ? 2 * learner->MaxWidth() : 0);
            auto start = [&] {
                const int slot = int(rng() % kGrid);
                env.Start({float(kGrid), 3, 1, 0, 0, float(slot)}, std::uint64_t(seeds[rng() % seeds.size()]));
            };
            start();
            float obs[kObs], expert[kAct], action[kAct];
            const int quota = steps / int(parts) + (int(p) < steps % int(parts) ? 1 : 0);
            Dataset& d = partial[p];
            for (int s = 0; s < quota; ++s) {
                env.Observe(0, obs);
                env.Expert(0, expert);
                d.x.insert(d.x.end(), obs, obs + kObs);
                d.y.insert(d.y.end(), expert, expert + kAct);
                const bool useExpert = !learner || std::uniform_real_distribution<float>(0, 1)(rng) < beta;
                if (useExpert) {
                    std::copy_n(expert, kAct, action);
                } else {
                    Act(*learner, obs, action, scratch.data(), false);
                }
                env.Action(0, action);
                for (int k = 0; k < kFrameSkip; ++k) { env.Step(); }
                if (env.Done(0) || env.RaceTime() > 150.0f) { start(); }
            }
        }
    });
    Dataset all;
    for (Dataset& d : partial) {
        all.x.insert(all.x.end(), d.x.begin(), d.x.end());
        all.y.insert(all.y.end(), d.y.begin(), d.y.end());
    }
    return all;
}

/// One network (grid slot 3) against the built-in AI per seed: distance after `seconds`, minus
/// 25 m per second on the grass and 1500 m if it got stuck (5 s without 5 m of progress).
std::vector<float> Benchmark(macro::IJobSystem& jobs, EnvPool& pool, const Mlp& net, std::span<const int> seeds, float seconds, bool penalties) {
    std::vector<float> score(seeds.size());
    jobs.ParallelFor(std::uint32_t(seeds.size()), 1, [&](std::uint32_t begin, std::uint32_t end, std::uint32_t) {
        std::vector<float> scratch(2 * net.MaxWidth());
        float obs[kObs], action[kAct], tel[kGrid * kTelemetryStride];
        for (std::uint32_t i = begin; i < end; ++i) {
            Lease lease(pool);
            Env& env = *lease.env;
            env.Start({float(kGrid), 50, 1, 0, 0, 3}, std::uint64_t(seeds[i]));
            int grassSteps = 0, lastProgress = 0;
            float lastDistance = -1e9f;
            bool stuck = false;
            const int decisions = int(seconds * kHz / kFrameSkip);
            for (int step = 0; step < decisions; ++step) {
                env.Observe(0, obs);
                Act(net, obs, action, scratch.data(), true);
                env.Action(0, action);
                for (int k = 0; k < kFrameSkip; ++k) { env.Step(); }
                env.Observe(0, obs);
                grassSteps += obs[20] > 0.5f;
                if (step % 30 == 0) {
                    env.Telemetry(kGrid, tel);
                    const float distance = tel[3 * kTelemetryStride];
                    if (distance > lastDistance + 5.0f) {
                        lastProgress = step, lastDistance = distance;
                    } else if (step - lastProgress > 150) {
                        stuck = true;
                    }
                }
            }
            env.Telemetry(kGrid, tel);
            score[i] = tel[3 * kTelemetryStride] - (penalties ? 25.0f * float(grassSteps) / 30.0f + (stuck ? 1500.0f : 0.0f) : 0.0f);
        }
    });
    return score;
}

float Mean(std::span<const float> v) { return v.empty() ? 0.0f : std::accumulate(v.begin(), v.end(), 0.0f) / float(v.size()); }

double Seconds(std::chrono::steady_clock::time_point since) { return std::chrono::duration<double>(std::chrono::steady_clock::now() - since).count(); }

// ---------------------------------------------------------------- commands
int Imitate(const Options& o, macro::IJobSystem& jobs, EnvPool& pool) {
    std::mt19937 rng(o.seed);
    const int sizes[] = {kObs, kHidden, kHidden, kAct};
    Mlp net = Mlp::Create(sizes, rng);
    Adam opt;
    Dataset data;
    std::vector<int> trainSeeds(60);
    std::iota(trainSeeds.begin(), trainSeeds.end(), 100);
    const int evalSeeds[] = {1, 7, 42};
    const auto start = std::chrono::steady_clock::now();
    for (int it = 0; it < o.dagger; ++it) {
        const float beta = it == 0 ? 1.0f : std::max(0.0f, std::pow(0.5f, float(it)));
        Dataset d = Collect(jobs, pool, it == 0 ? nullptr : &net, beta, o.steps, trainSeeds, o.seed + std::uint32_t(it));
        data.x.insert(data.x.end(), d.x.begin(), d.x.end());
        data.y.insert(data.y.end(), d.y.begin(), d.y.end());
        const float loss = TrainBehaviourCloning(jobs, net, opt, data, o.iterations, o.batch, rng);
        const auto eval = Benchmark(jobs, pool, net, evalSeeds, 60.0f, false);
        std::printf("DAgger %d: beta=%.2f data=%6zu loss=%.4f | eval distance in 60 s:", it, beta, data.Size(), loss);
        for (float e : eval) { std::printf(" %6.0fm", e); }
        std::printf(" | %5.0fs\n", Seconds(start));
        std::fflush(stdout);
    }
    if (!net.Save(o.out)) {
        std::fprintf(stderr, "could not write %s\n", o.out.c_str());
        return 1;
    }
    std::printf("saved %s\n", o.out.c_str());
    return 0;
}

Mlp Mutate(const Mlp& parent, float sigma, std::mt19937& rng) {
    Mlp child = parent;
    std::normal_distribution<float> n(0.0f, 1.0f);
    for (const Mlp::Layer& l : parent.layers) {
        // Noise scaled to each layer's own weight spread, so every layer moves by a similar fraction.
        const std::size_t count = l.b - l.w;
        float mean = 0.0f, var = 0.0f;
        for (std::size_t k = l.w; k < l.b; ++k) { mean += parent.params[k]; }
        mean /= float(count);
        for (std::size_t k = l.w; k < l.b; ++k) { var += (parent.params[k] - mean) * (parent.params[k] - mean); }
        const float scale = sigma * (std::sqrt(var / float(count)) + 1e-3f);
        for (std::size_t k = l.w; k < l.b + l.out; ++k) { child.params[k] += scale * n(rng); }
    }
    return child;
}

/// Neuron-wise uniform crossover: each output neuron (weight row + bias) comes whole from one parent.
Mlp Crossover(const Mlp& a, const Mlp& b, std::mt19937& rng) {
    Mlp child = a;
    for (const Mlp::Layer& l : a.layers) {
        for (int o = 0; o < l.out; ++o) {
            if (rng() & 1u) { continue; }
            std::copy_n(&b.params[l.w + std::size_t(o) * l.in], l.in, &child.params[l.w + std::size_t(o) * l.in]);
            child.params[l.b + o] = b.params[l.b + o];
        }
    }
    return child;
}

int Evolve(const Options& o, macro::IJobSystem& jobs, EnvPool& pool) {
    if (o.population < 2 || o.population > 8) {
        std::fprintf(stderr, "--population must be between 2 and 8 (the game supports 8 cars)\n");
        return 1;
    }
    std::mt19937 rng(o.seed);
    Mlp parent;
    if (!Mlp::Load(o.init, parent)) {
        std::fprintf(stderr, "could not load %s\n", o.init.c_str());
        return 1;
    }
    std::vector<Mlp> population{parent};
    while (int(population.size()) < o.population) { population.push_back(Mutate(parent, o.sigma, rng)); }
    // Training tracks for evolution, validation tracks for choosing which champion to keep; the game's
    // benchmark (eval: seeds 1, 7, 42, 123) is never seen by either.
    std::vector<int> trainSeeds(200), validation(12);
    std::iota(trainSeeds.begin(), trainSeeds.end(), 200);
    std::iota(validation.begin(), validation.end(), 11);
    const std::vector<float> base = Benchmark(jobs, pool, parent, validation, 90.0f, true);
    float bestScore = Mean(base);
    bool saved = false;
    std::printf("population %d, elite %d, %d races x %.0f s per generation, %d simulations in parallel\n", o.population, o.elite, o.races, o.seconds,
                pool.Size());
    std::printf("initial model vs AI on validation tracks, distance in 90 s: mean %.0f\n", bestScore);
    std::fflush(stdout);
    float sigma = o.sigma;
    const auto start = std::chrono::steady_clock::now();
    for (int gen = 0; gen < o.generations; ++gen) {
        std::vector<int> raceSeeds(o.races);
        for (int& s : raceSeeds) { s = trainSeeds[rng() % trainSeeds.size()]; }
        // All networks race together; the generation's races run in parallel, each in its own simulation.
        std::vector<std::vector<float>> raceFitness(o.races, std::vector<float>(o.population, 0.0f));
        jobs.ParallelFor(std::uint32_t(o.races), 1, [&](std::uint32_t begin, std::uint32_t end, std::uint32_t) {
            std::vector<float> scratch(2 * parent.MaxWidth());
            float obs[kObs], action[kAct], tel[8 * kTelemetryStride];
            for (std::uint32_t race = begin; race < end; ++race) {
                Lease lease(pool);
                Env& env = *lease.env;
                std::vector<int> assignment(o.population); // rotate grid slots: nobody keeps the pole
                for (int k = 0; k < o.population; ++k) { assignment[k] = (k + int(race) * 3 + gen) % o.population; }
                env.Start({float(o.population), 50, float(o.population), 0, 0, 0}, std::uint64_t(raceSeeds[race]));
                std::vector<float> penalty(o.population, 0.0f);
                const int decisions = int(o.seconds * kHz / kFrameSkip);
                for (int d = 0; d < decisions; ++d) {
                    for (int agent = 0; agent < o.population; ++agent) {
                        env.Observe(agent, obs);
                        Act(population[assignment[agent]], obs, action, scratch.data(), true);
                        env.Action(agent, action);
                    }
                    for (int k = 0; k < kFrameSkip; ++k) {
                        env.Step();
                        // The reward channel penalises grass and wall hits; keep its negative part.
                        for (int agent = 0; agent < o.population; ++agent) { penalty[agent] += std::min(0.0f, env.Reward(agent)); }
                    }
                }
                env.Telemetry(o.population, tel);
                for (int agent = 0; agent < o.population; ++agent) {
                    const float distance = tel[agent * kTelemetryStride], onGrass = tel[agent * kTelemetryStride + 5];
                    raceFitness[race][assignment[agent]] = distance + o.grassPenalty * penalty[agent] * 100.0f - 30.0f * onGrass;
                }
            }
        });
        std::vector<float> fitness(o.population, 0.0f);
        for (const auto& r : raceFitness) { macro::simd::Add(r.data(), fitness.data(), fitness.size()); }
        for (float& f : fitness) { f /= float(o.races); }
        std::vector<int> order(o.population);
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int a, int b) { return fitness[a] > fitness[b]; });
        std::vector<Mlp> ranked;
        for (int i : order) { ranked.push_back(population[i]); }
        const int parents = std::max(o.elite, o.population / 2);
        std::vector<Mlp> next(ranked.begin(), ranked.begin() + o.elite);
        while (int(next.size()) < o.population) {
            const int a = int(rng() % parents), b = int(rng() % parents);
            next.push_back(Mutate(a != b ? Crossover(ranked[a], ranked[b], rng) : ranked[a], sigma, rng));
        }
        population = std::move(next);
        sigma = std::max(0.01f, sigma * 0.985f);
        std::vector<float> sorted(fitness);
        std::sort(sorted.begin(), sorted.end());
        std::printf("gen %3d: best %7.1f  median %7.1f  worst %7.1f | sigma %.3f | %5.0fs\n", gen, sorted.back(), sorted[sorted.size() / 2], sorted.front(), sigma,
                    Seconds(start));
        if ((gen + 1) % o.validateEvery == 0 || gen == o.generations - 1) {
            // Racing siblings is a noisy proxy for racing the game's AI: keep whichever champion does best
            // against the AI on the validation tracks.
            const float score = Mean(Benchmark(jobs, pool, population[0], validation, 90.0f, true));
            const bool kept = score > bestScore;
            if (kept) {
                bestScore = score;
                saved = population[0].Save(o.out);
            }
            std::printf("   champion vs AI (validation): mean %.0f m | best so far %.0f (initial %.0f)%s%s\n", score, bestScore, Mean(base),
                        kept ? " -> saved " : "", kept ? o.out.c_str() : "");
        }
        std::fflush(stdout);
    }
    if (!saved) { std::printf("no champion beat the initial model on the validation tracks; nothing saved\n"); }
    return 0;
}

int Bench(const Options& o, macro::IJobSystem& jobs, EnvPool& pool) {
    Mlp net;
    if (!Mlp::Load(o.model, net)) {
        std::fprintf(stderr, "could not load %s\n", o.model.c_str());
        return 1;
    }
    std::vector<int> seeds = o.seeds;
    if (seeds.empty()) {
        seeds.resize(12);
        std::iota(seeds.begin(), seeds.end(), 11);
    }
    const auto score = Benchmark(jobs, pool, net, seeds, 90.0f, true);
    for (std::size_t i = 0; i < seeds.size(); ++i) { std::printf("seed %4d: %7.0f\n", seeds[i], score[i]); }
    std::printf("mean %.0f (distance in 90 s minus grass/stuck penalties)\n", Mean(score));
    return 0;
}

/// Port of tools/eval_ai.py: full races of the game's own drivers (built-in AI + the installed neural model).
int Eval(const Options& o, macro::IJobSystem& jobs, EnvPool& pool) {
    const std::vector<int> seeds = o.seeds.empty() ? std::vector<int>{1, 7, 42, 123} : o.seeds;
    constexpr int cars = kGrid, laps = 3;
    struct Result {
        float length = 0;
        std::vector<float> finish, grass, neuralFinish, neuralGrass;
        int stuck = 0;
    };
    std::vector<Result> results(seeds.size());
    jobs.ParallelFor(std::uint32_t(seeds.size()), 1, [&](std::uint32_t begin, std::uint32_t end, std::uint32_t) {
        float tel[cars * kTelemetryStride];
        for (std::uint32_t s = begin; s < end; ++s) {
            Lease lease(pool);
            Env& env = *lease.env;
            env.Start({float(cars), float(laps), 0, 0, float(o.neural)}, std::uint64_t(seeds[s]));
            Result& r = results[s];
            std::vector<int> grass(cars, 0);
            std::vector<float> slow(cars, 0.0f), finish(cars, -1.0f);
            const int steps = int(o.minutes * 60.0f * kHz);
            const float dt = 1.0f / kHz;
            for (int step = 0; step < steps; ++step) {
                env.Step();
                env.Telemetry(cars, tel);
                const float t = float(step) * dt;
                bool all = true;
                for (int i = 0; i < cars; ++i) {
                    const float* c = tel + i * kTelemetryStride;
                    if (finish[i] < 0.0f) {
                        grass[i] += c[5] > 0.5f;
                        if (c[4] >= float(laps)) { finish[i] = t; }
                        if (std::abs(c[1]) < 1.0f && t > 5.0f) {
                            slow[i] += dt;
                            if (slow[i] > 2.0f) {
                                ++r.stuck;
                                slow[i] = -1e9f;
                            }
                        } else if (std::abs(c[1]) > 3.0f) {
                            slow[i] = 0.0f;
                        }
                    }
                    all = all && finish[i] >= 0.0f;
                }
                if (all) { break; }
            }
            r.length = env.TrackLength();
            for (int i = 0; i < cars; ++i) {
                if (finish[i] >= 0.0f) { r.finish.push_back(finish[i]); }
                r.grass.push_back(100.0f * float(grass[i]) / std::max(1.0f, (finish[i] >= 0.0f ? finish[i] : o.minutes * 60.0f) * kHz));
                if (i >= cars - o.neural) { // the neural drivers take the last grid slots
                    r.neuralFinish.push_back(finish[i] >= 0.0f ? finish[i] : o.minutes * 60.0f);
                    r.neuralGrass.push_back(r.grass.back());
                }
            }
        }
    });
    std::vector<float> allFinish, allGrass, neuralFinish, neuralGrass;
    int stuck = 0, dnf = 0;
    for (std::size_t s = 0; s < seeds.size(); ++s) {
        const Result& r = results[s];
        const float best = r.finish.empty() ? NAN : *std::min_element(r.finish.begin(), r.finish.end());
        std::printf("seed %4d track %5.0f m | winner %6.1f s | finished %zu/%d | grass%% %4.1f | stuck %d\n", seeds[s], r.length, best, r.finish.size(), cars,
                    Mean(r.grass), r.stuck);
        allFinish.insert(allFinish.end(), r.finish.begin(), r.finish.end());
        allGrass.insert(allGrass.end(), r.grass.begin(), r.grass.end());
        neuralFinish.insert(neuralFinish.end(), r.neuralFinish.begin(), r.neuralFinish.end());
        neuralGrass.insert(neuralGrass.end(), r.neuralGrass.begin(), r.neuralGrass.end());
        stuck += r.stuck;
        dnf += cars - int(r.finish.size());
    }
    std::printf("SUMMARY mean finish %.1fs | mean grass %.1f%% | stuck %d | DNF %d\n", Mean(allFinish), Mean(allGrass), stuck, dnf);
    if (o.neural > 0) {
        std::printf("NEURAL  mean finish %.1fs | mean grass %.1f%% (the %d neural cars only; DNF counted as %.0f s)\n", Mean(neuralFinish), Mean(neuralGrass),
                    o.neural, o.minutes * 60.0f);
    }
    return 0;
}

void Usage() {
    std::puts("usage: turbo_train <imitate|evolve|bench|eval> [options]\n"
              "  common:  --bin DIR (game folder: libturbo_racers + assets; default: next to this program)\n"
              "           --threads N (parallel simulations; -1 = all cores)  --seed N\n"
              "  imitate: --out FILE --dagger N --steps N --iterations N --batch N\n"
              "  evolve:  --init FILE --out FILE --population N --elite N --generations N --races N --seconds S --sigma X\n"
              "  bench:   --model FILE [--seeds a b c]\n"
              "  eval:    [--seeds a b c] --minutes M --neural N  (races with the model installed in <bin>/assets/models)");
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        Usage();
        return 1;
    }
    const std::string command = argv[1];
    Options o;
    std::error_code ec;
    o.bin = fs::absolute(fs::path(argv[0]), ec).parent_path().string();
    o.out = "assets/models/driver.mnn";
    o.init = o.model = "assets/models/driver.mnn";
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
        if (a == "--bin") { o.bin = next(); }
        else if (a == "--out") { o.out = next(); }
        else if (a == "--init") { o.init = next(); }
        else if (a == "--model") { o.model = next(); }
        else if (a == "--threads") { o.threads = std::atoi(next()); }
        else if (a == "--seed") { o.seed = std::uint32_t(std::atoi(next())); }
        else if (a == "--dagger") { o.dagger = std::atoi(next()); }
        else if (a == "--steps") { o.steps = std::atoi(next()); }
        else if (a == "--iterations") { o.iterations = std::atoi(next()); }
        else if (a == "--batch") { o.batch = std::max(1, std::atoi(next())); }
        else if (a == "--population") { o.population = std::atoi(next()); }
        else if (a == "--elite") { o.elite = std::atoi(next()); }
        else if (a == "--generations") { o.generations = std::atoi(next()); }
        else if (a == "--races") { o.races = std::max(1, std::atoi(next())); }
        else if (a == "--seconds") { o.seconds = float(std::atof(next())); }
        else if (a == "--sigma") { o.sigma = float(std::atof(next())); }
        else if (a == "--neural") { o.neural = std::clamp(std::atoi(next()), 0, kGrid); }
        else if (a == "--minutes") { o.minutes = float(std::atof(next())); }
        else if (a == "--validate-every") { o.validateEvery = std::max(1, std::atoi(next())); }
        else if (a == "--seeds") {
            while (i + 1 < argc && argv[i + 1][0] != '-') { o.seeds.push_back(std::atoi(argv[++i])); }
        } else {
            std::fprintf(stderr, "unknown option %s\n", a.c_str());
            Usage();
            return 1;
        }
    }
    o.elite = std::clamp(o.elite, 1, std::max(1, o.population - 1));
    auto jobs = macro::CreateJobSystem(o.threads);
    // One simulation per concurrently running job (the caller thread works too).
    EnvPool pool(o.bin, int(jobs->WorkerCount()) + 1);
    if (pool.Size() == 0) {
        std::fprintf(stderr, "could not start the simulation from %s (libmacro_sim + libturbo_racers + assets/ expected there)\n", o.bin.c_str());
        return 1;
    }
    std::printf("turbo_train %s: %u worker thread(s), %d simulation(s), SIMD %s\n", command.c_str(), jobs->WorkerCount(), pool.Size(),
                MACRO_SIMD_VECTOR ? "8-wide vectors" : "scalar");
    std::fflush(stdout);
    if (command == "imitate") { return Imitate(o, *jobs, pool); }
    if (command == "evolve") { return Evolve(o, *jobs, pool); }
    if (command == "bench") { return Bench(o, *jobs, pool); }
    if (command == "eval") { return Eval(o, *jobs, pool); }
    Usage();
    return 1;
}
