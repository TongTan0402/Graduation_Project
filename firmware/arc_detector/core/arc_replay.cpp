#include "arc_replay.hpp"

#include <algorithm>
#include <cmath>
#include <memory>
#include <new>

namespace arc23 {
namespace {

#include "filter_data.inc"

constexpr std::size_t kPad = 18;
constexpr std::size_t kChunk = 4096;

struct FilterState {
    double values[6];

    void reset(double scale) {
        for (int i = 0; i < 6; ++i) values[i] = filter_zi[i] * scale;
    }

    double step(double input) {
        for (int i = 0; i < 3; ++i) {
            const double* taps = filter_sos + 6 * i;
            double* state = values + 2 * i;
            const double output = taps[0] * input + state[0];
            state[0] = taps[1] * input - taps[4] * output + state[1];
            state[1] = taps[2] * input - taps[5] * output;
            input = output;
        }
        return input;
    }
};

struct Checkpoint {
    FilterState forward;
    FilterState reverse;
};

class FilteredRecord {
public:
    FilteredRecord(const uint16_t* raw, std::size_t size)
        : raw(raw), size(size), padded(size + 2 * kPad), chunks((padded + kChunk - 1) / kChunk),
          states(new (std::nothrow) Checkpoint[chunks]), scratch(new (std::nothrow) double[kChunk]) {}

    bool allocated() const { return states && scratch; }
    std::size_t bytes() const { return chunks * sizeof(Checkpoint) + kChunk * sizeof(double); }

    void prepare(const Observer& observer) {
        FilterState forward;
        forward.reset(sample(0));
        double last = 0;
        for (std::size_t chunk = 0; chunk < chunks; ++chunk) {
            states[chunk].forward = forward;
            const std::size_t start = chunk * kChunk;
            const std::size_t end = std::min(start + kChunk, padded);
            for (std::size_t i = start; i < end; ++i) last = forward.step(sample(i));
            observer.poll(observer.context);
        }

        FilterState reverse;
        reverse.reset(last);
        for (std::size_t i = chunks; i != 0; --i) {
            const std::size_t chunk = i - 1;
            states[chunk].reverse = reverse;
            const std::size_t count = fill_forward(chunk);
            for (std::size_t j = count; j != 0; --j) reverse.step(scratch[j - 1]);
            observer.poll(observer.context);
        }
    }

    template <typename Sink>
    bool unpack(std::size_t chunk, std::size_t begin_sample, std::size_t end_sample, Sink sink) {
        const std::size_t offset = chunk * kChunk;
        FilterState reverse = states[chunk].reverse;
        const std::size_t count = fill_forward(chunk);
        for (std::size_t j = count; j != 0; --j) scratch[j - 1] = reverse.step(scratch[j - 1]);
        const std::size_t from = std::max(offset, kPad + begin_sample) - offset;
        const std::size_t to = std::min(offset + count, kPad + end_sample) - offset;
        for (std::size_t j = from; j < to; ++j) {
            if (!sink(static_cast<float>(scratch[j]))) return false;
        }
        return true;
    }

private:
    double sample(std::size_t i) const {
        if (i < kPad) return 2.0 * raw[0] - raw[kPad - i];
        i -= kPad;
        if (i < size) return raw[i];
        return 2.0 * raw[size - 1] - raw[size - 2 - (i - size)];
    }

    std::size_t fill_forward(std::size_t chunk) {
        FilterState forward = states[chunk].forward;
        const std::size_t start = chunk * kChunk;
        const std::size_t count = std::min(kChunk, padded - start);
        for (std::size_t i = 0; i < count; ++i) scratch[i] = forward.step(sample(start + i));
        return count;
    }

    const uint16_t* raw;
    const std::size_t size;
    const std::size_t padded;
    const std::size_t chunks;
    std::unique_ptr<Checkpoint[]> states;
    std::unique_ptr<double[]> scratch;
};

class Pipeline {
public:
    void reset() { block_index = position = encoded_windows = 0; }

    ReplayStatus append(float value, const Observer& observer, uint32_t& emitted,
                        uint32_t first_window, uint32_t warm_up, bool report_index,
                        const OnlineConfig* online = nullptr) {
        raw_blocks[block_index % kTargetBlocks][position++] = value;
        if (position < kBlock) return ReplayStatus::ok;
        position = 0;
        const int block_slot = block_index % kContext;
        const int raw_slot = block_index % kTargetBlocks;
        const float* lag = nullptr;
        float lag_rms = 0;
        if (block_index >= 2) {
            lag = raw_blocks[(block_index - 2) % kTargetBlocks];
            lag_rms = blocks[(block_index - 2) % kContext].rms;
        }
        const bool has_tree = !online || online->model != OnlineModel::net;
#ifdef ARC_STREAM_EXTENDED
        const bool classifier = online && online->model == OnlineModel::classifier;
        const bool has_net = !classifier && (!online || online->model != OnlineModel::tree);
#else
        const bool has_net = !online || online->model != OnlineModel::tree;
#endif
        extractor.block(raw_blocks[raw_slot], lag, lag_rms, blocks[block_slot], has_tree);
        const int at = block_index++;
        if (at < kTargetBlocks - 1 || (at - kTargetBlocks + 1) % (kStep / kBlock) != 0) {
            return ReplayStatus::ok;
        }

        const int64_t started = observer.clock_us();
        const int first = at - kTargetBlocks + 1;
        for (int i = 0; i < kTargetBlocks; ++i) {
            std::copy_n(raw_blocks[(first + i) % kTargetBlocks], kBlock, window + i * kBlock);
        }
        const uint32_t count = encoded_windows++;
        WindowFeatures& current = window_ring[count % (kHistory + 1)];
        extractor.window(window, has_tree ? current.tree : nullptr, has_net ? fft : nullptr,
                         has_net ? physics : nullptr);
        if (has_net) encode_window(fft, physics, current.token);
        if (count < warm_up) return ReplayStatus::ok;
        const WindowFeatures* context_windows[kHistory + 1]{};
        const BlockFeatures* context_blocks[kContext]{};
        const int missing_windows = std::max(0, kHistory - static_cast<int>(count));
        const int missing_blocks = std::max(0, kContext - 1 - at);
        for (int i = missing_windows; i <= kHistory; ++i) {
            const int source = static_cast<int>(count) + i - kHistory;
            context_windows[i] = &window_ring[source % (kHistory + 1)];
        }
        for (int i = missing_blocks; i < kContext; ++i) {
            context_blocks[i] = &blocks[(at + i - kContext + 1) % kContext];
        }
        Decision pred;
        if (online) {
            float tree = 0;
            if (has_tree) {
#ifdef ARC_STREAM_EXTENDED
                if (classifier) {
                    tree = score_18e(context_windows, context_blocks, missing_windows, missing_blocks);
                } else
#endif
                {
                    tree = score_hgb(context_windows, context_blocks, missing_windows, missing_blocks);
                }
            }
            const float net = has_net ? score_17g(context_windows, context_blocks, missing_windows, missing_blocks) : 0;
            double score = has_net ? net : tree;
            if (has_net && has_tree) {
#ifdef ARC_STREAM_EXTENDED
                const auto blend = online->model == OnlineModel::rescue ? blend_23c : blend_23b;
#else
                constexpr auto blend = blend_23b;
#endif
                score = blend(net, tree, online->normal_net, online->normal_tree, online->normal_count);
            }
            pred = {score, net, tree, score >= online->fpr_cap, score >= online->max_val_f1};
        } else {
            pred = decide(context_windows, context_blocks, missing_windows, missing_blocks);
        }
        if (!std::isfinite(pred.score) || !std::isfinite(pred.score_17g) || !std::isfinite(pred.score_20)) {
            return ReplayStatus::invalid_number;
        }
        const auto usec = static_cast<uint32_t>(observer.clock_us() - started);
        const uint32_t id = report_index ? ((first_window + count) << 2) : 0;
        const uint32_t flags = id | uint32_t(pred.arc_cap) | (uint32_t(pred.arc_max_f1) << 1);
        const Result result{pred.score, pred.score_17g, pred.score_20, usec, flags};
        if (!observer.emit(observer.context, result)) return ReplayStatus::output;
        ++emitted;
        return ReplayStatus::ok;
    }

private:
    FeatureExtractor extractor;
    WindowFeatures window_ring[kHistory + 1];
    BlockFeatures blocks[kContext];
    float raw_blocks[kTargetBlocks][kBlock];
    float window[kWindow];
    float fft[kSpectrum];
    float physics[kPhysics];
    int block_index = 0;
    int position = 0;
    uint32_t encoded_windows = 0;
};

}  // namespace

ReplayStatus replay(const uint16_t* adc, std::size_t samples, const Observer& observer, ReplayStats& stats,
                    const WindowRange* ranges, std::size_t range_count) {
    stats = {};
    const auto n = window_count(samples);
    if (adc == nullptr || n == 0 || n > (UINT32_MAX >> 2)) return ReplayStatus::bad_input;
    const WindowRange all{0, static_cast<uint32_t>(n)};
    const bool selected = range_count != 0;
    if (!selected) {
        ranges = &all;
        range_count = 1;
    } else if (!ranges) {
        return ReplayStatus::bad_input;
    }
    uint32_t count = 0, previous = 0;
    for (std::size_t i = 0; i < range_count; ++i) {
        const auto range = ranges[i];
        if (range.begin < previous || range.end > n || range.end <= range.begin) return ReplayStatus::bad_input;
        count += range.end - range.begin;
        previous = range.end;
    }
    const int64_t start = observer.clock_us();
    FilteredRecord record(adc, samples);
    std::unique_ptr<Pipeline> pipeline(new (std::nothrow) Pipeline);
    if (!record.allocated() || !pipeline) return ReplayStatus::allocation;
    stats.scratch_bytes = static_cast<uint32_t>(record.bytes() + sizeof(Pipeline));
    record.prepare(observer);
    stats.filter_prepare_us = observer.clock_us() - start;
    ReplayStatus status = ReplayStatus::ok;
    for (std::size_t i = 0; i < range_count && status == ReplayStatus::ok; ++i) {
        pipeline->reset();
        const auto range = ranges[i];
        // The five immediately preceding windows reconstruct both feature histories.
        const auto warm_up = std::min<uint32_t>(range.begin, kHistory);
        const auto first = range.begin - warm_up;
        const std::size_t start_sample = std::size_t(first) * kStep;
        const std::size_t end_sample = std::size_t(range.end - 1) * kStep + kWindow;
        const auto limit = (end_sample + kPad - 1) / kChunk;
        for (std::size_t j = (start_sample + kPad) / kChunk; j <= limit; ++j) {
            if (!record.unpack(j, start_sample, end_sample, [&](float value) {
                    status = pipeline->append(value, observer, stats.windows, first, warm_up, selected);
                    return status == ReplayStatus::ok;
                })) break;
            observer.poll(observer.context);
        }
    }
    if (status == ReplayStatus::ok && stats.windows != count) status = ReplayStatus::bad_input;
    stats.elapsed_us = observer.clock_us() - start;
    return status;
}

struct CausalStream::State {
    Pipeline pipeline;
    FilterState filter;
    OnlineConfig config{};
    bool calibrated = false;
    bool started = false;
    uint32_t windows = 0;
};

CausalStream::CausalStream() : state(new (std::nothrow) State) {}

CausalStream::CausalStream(OnlineConfig config) : CausalStream() {
    if (state) {
        bool needs_calibration = config.model == OnlineModel::ensemble;
#ifdef ARC_STREAM_EXTENDED
        needs_calibration = needs_calibration || config.model == OnlineModel::rescue;
#endif
        if (needs_calibration &&
            (!config.normal_net || !config.normal_tree || !config.normal_count)) {
            state.reset();
            return;
        }
        state->config = config;
        state->calibrated = true;
    }
}

CausalStream::~CausalStream() = default;

bool CausalStream::ready() const { return state != nullptr; }
uint32_t CausalStream::windows() const { return state ? state->windows : 0; }
uint32_t CausalStream::scratch_bytes() const { return sizeof(State); }

ReplayStatus CausalStream::push(const uint16_t* adc, std::size_t samples, const Observer& observer) {
    if (!state) return ReplayStatus::allocation;
    if (!adc && samples) return ReplayStatus::bad_input;
    if (!samples) return ReplayStatus::ok;
    if (!state->started) {
        state->filter.reset(adc[0]);
        state->started = true;
    }
    const auto* options = state->calibrated ? &state->config : nullptr;
    for (std::size_t i = 0; i < samples; ++i) {
        const float value = static_cast<float>(state->filter.step(adc[i]));
        const auto status = state->pipeline.append(value, observer, state->windows, 0, 0, false, options);
        if (status != ReplayStatus::ok) return status;
        if ((i + 1) % kChunk == 0) observer.poll(observer.context);
    }
    return ReplayStatus::ok;
}

ReplayStatus replay_causal(const uint16_t* adc, std::size_t samples,
                           const Observer& observer, ReplayStats& stats) {
    stats = {};
    const auto count = window_count(samples);
    if (!adc || !count || count > (UINT32_MAX >> 2)) return ReplayStatus::bad_input;
    CausalStream pipeline;
    const auto start = observer.clock_us();
    const auto status = pipeline.push(adc, (count - 1) * kStep + kWindow, observer);
    stats.scratch_bytes = pipeline.scratch_bytes();
    stats.windows = pipeline.windows();
    stats.elapsed_us = observer.clock_us() - start;
    if (status != ReplayStatus::ok) return status;
    return stats.windows == count ? ReplayStatus::ok : ReplayStatus::bad_input;
}

}  // namespace arc23
