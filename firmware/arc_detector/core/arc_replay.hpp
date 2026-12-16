#pragma once

#include "arc_model.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>

namespace arc23 {

struct Result {
    double score;
    float score_17g;
    float score_20;
    uint32_t window_us;
    uint32_t flags;
};

static_assert(sizeof(Result) == 24, "Replay wire layout changed");

struct Observer {
    void* context;
    bool (*emit)(void*, const Result&);
    void (*poll)(void*);
    int64_t (*clock_us)();
};

struct WindowRange {
    uint32_t begin;
    uint32_t end;
};

struct ReplayStats {
    uint64_t filter_prepare_us;
    uint64_t elapsed_us;
    uint32_t windows;
    uint32_t scratch_bytes;
};

enum class ReplayStatus { ok, bad_input, allocation, output, invalid_number };

constexpr std::size_t window_count(std::size_t samples) {
    return samples >= kWindow ? 1 + (samples - kWindow) / kStep : 0;
}

ReplayStatus replay(const uint16_t* adc, std::size_t samples, const Observer& observer, ReplayStats& stats,
                    const WindowRange* ranges = nullptr, std::size_t range_count = 0);

// One-way SOS experiment using the same feature extraction and weights.
// The returned component scores can be calibrated on a causal validation pass.
ReplayStatus replay_causal(const uint16_t* adc, std::size_t samples,
                           const Observer& observer, ReplayStats& stats);

enum class OnlineModel {
    ensemble, net, tree,
#ifdef ARC_STREAM_EXTENDED
    rescue, classifier,
#endif
};

struct OnlineConfig {
    OnlineModel model;
    double fpr_cap;
    double max_val_f1;
    const float* normal_net = nullptr;
    const float* normal_tree = nullptr;
    std::size_t normal_count = 0;
};

// A stream owns its SOS state and rolling context until the recording ends.
class CausalStream {
public:
    CausalStream();
    explicit CausalStream(OnlineConfig config);
    ~CausalStream();
    bool ready() const;
    uint32_t windows() const;
    uint32_t scratch_bytes() const;
    ReplayStatus push(const uint16_t* adc, std::size_t samples, const Observer& observer);

private:
    struct State;
    std::unique_ptr<State> state;
};
}  // namespace arc23
