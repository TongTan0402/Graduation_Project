#include "arc_model.hpp"

#include <algorithm>
#include <cmath>
#include <iterator>
#include <limits>

namespace arc23 {
namespace {

constexpr uint16_t kLeaf = UINT16_MAX;
struct TreeNode {
    double value_or_threshold;
    uint16_t left;
    uint16_t right;
    uint16_t feature;
};
#include "model_data.inc"
#ifdef ARC_STREAM_EXTENDED
namespace hgb18e {
#include "classifier_18e.inc"
}  // namespace hgb18e
#endif

float relu(float x) { return std::max(0.0f, x); }

float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

template <int In, int Out>
void accumulate(const float* x, const float* weight, float* y) {
    for (int i = 0; i < In; ++i) {
        const float a = x[i];
        for (int j = 0; j < Out; ++j) y[j] += a * weight[i * Out + j];
    }
}

template <int In, int Out>
void dense(const float* x, const float* weight, const float* bias, float* y, bool active = true) {
    std::copy_n(bias, Out, y);
    accumulate<In, Out>(x, weight, y);
    if (active) {
        for (int j = 0; j < Out; ++j) y[j] = relu(y[j]);
    }
}

float soft_limit(float x, float avg, float deviation) {
    return 8 * std::tanh(0.125f * ((x - avg) / std::max(1e-7f, deviation)));
}

float coarse_logit(const WindowFeatures* const* windows, int missing) {
    float state[40]{};
    constexpr float padding[kToken]{};
    for (int i = 0; i <= kHistory; ++i) {
        const float* token = i >= missing ? windows[i]->token : padding;
        float x[120], h[120];
        dense<41, 120>(token, past_to_current_gru_kernel, past_to_current_gru_bias, x, false);
        dense<40, 120>(state, past_to_current_gru_recurrent, past_to_current_gru_bias + 120, h, false);
        for (int j = 0; j < 40; ++j) {
            const float update = sigmoid(x[j] + h[j]);
            const float reset = sigmoid(x[j + 40] + h[j + 40]);
            const float candidate = std::tanh(x[j + 80] + reset * h[j + 80]);
            state[j] = update * state[j] + (1.0f - update) * candidate;
        }
    }
    float combined[81], hidden[32], embedding[16], result[1];
    std::copy_n(state, 40, combined);
    std::copy_n(windows[kHistory]->token, kToken, combined + 40);
    dense<81, 32>(combined, coarse_hidden_kernel, coarse_hidden_bias, hidden);
    dense<32, 16>(hidden, coarse_embedding_kernel, coarse_embedding_bias, embedding);
    dense<16, 1>(embedding, coarse_logit_kernel, coarse_logit_bias, result, false);
    return result[0];
}

struct ResidualLayer {
    const float* kernel;
    const float* bias;
    const float* norm_scale;
    const float* norm_bias;
    const float* project;
    const float* project_bias;
    int dilation;
};

constexpr ResidualLayer tcn_layers[] = {
    {conv1d_1_kernel, conv1d_1_bias, layer_normalization_gamma, layer_normalization_beta,
     conv1d_2_kernel, conv1d_2_bias, 1},
    {conv1d_3_kernel, conv1d_3_bias, layer_normalization_1_gamma, layer_normalization_1_beta,
     conv1d_4_kernel, conv1d_4_bias, 2},
    {conv1d_5_kernel, conv1d_5_bias, layer_normalization_2_gamma, layer_normalization_2_beta,
     conv1d_6_kernel, conv1d_6_bias, 4},
    {conv1d_7_kernel, conv1d_7_bias, layer_normalization_3_gamma, layer_normalization_3_beta,
     conv1d_8_kernel, conv1d_8_bias, 8},
};

void tcn_step(const ResidualLayer& layer, const float (*sequence)[24], int at, int first, float* out) {
    float v[24], p[24];
    std::copy_n(layer.bias, 24, v);
    for (int k = 0; k < 3; ++k) {
        const int index = at + (k - 2) * layer.dilation;
        if (index >= first) accumulate<24, 24>(sequence[index], layer.kernel + k * 24 * 24, v);
    }
    float sum = 0;
    for (float& x : v) {
        x = relu(x);
        sum += x;
    }
    const float mean = sum / 24;
    float var = 0;
    for (float x : v) {
        const float d = x - mean;
        var += d * d;
    }
    const float inverse = 1.0f / std::sqrt(var / 24 + 1e-5f);
    for (int j = 0; j < 24; ++j) v[j] = (v[j] - mean) * inverse * layer.norm_scale[j] + layer.norm_bias[j];
    dense<24, 24>(v, layer.project, layer.project_bias, p, false);
    for (int j = 0; j < 24; ++j) out[j] = relu(sequence[at][j] + p[j]);
}

float fine_correction(const BlockFeatures* const* blocks, int missing) {
    float first[kContext][24]{}, second[kContext][24]{};
    for (int at = missing; at < kContext; ++at) {
        float raw[kBlockInput], v[25];
        for (int j = 0; j < kBlockInput; ++j) {
            // Clear lag-dependent fields in the first two context positions.
            const bool clear = at < 2 && ((j >= 40 && j <= 42) || j == 44);
            raw[j] = soft_limit(clear ? 0.0f : blocks[at]->net[j], mean_2[j], deviation_2[j]);
        }
        dense<45, 24>(raw, dense_1_kernel, dense_1_bias, v);
        v[24] = 1.0f;
        dense<25, 24>(v, conv1d_kernel, conv1d_bias, first[at]);
    }
    auto* input = first;
    auto* output = second;
    int first_available = missing;
    // Compute only activations that can reach the 11 target positions.
    constexpr int required_begin[]{0, 1, 9, 25};
    for (int i = 0; i < 4; ++i) {
        const int start = std::max(missing, required_begin[i]);
        for (int at = start; at < kContext; ++at) tcn_step(tcn_layers[i], input, at, first_available, output[at]);
        first_available = start;
        std::swap(input, output);
    }
    float parts[60]{}, hidden[16], logit[1];
    for (int at = kPastBlocks; at < kContext; ++at) {
        for (int j = 0; j < 24; ++j) {
            parts[j] += input[at][j];
            parts[24 + j] = std::max(parts[24 + j], input[at][j]);
        }
        float hit;
        dense<24, 1>(input[at], hit_probability_kernel, hit_probability_bias, &hit, false);
        parts[48 + at - kPastBlocks] = sigmoid(hit);
        parts[59] += parts[48 + at - kPastBlocks];
    }
    for (int j = 0; j < 24; ++j) parts[j] /= kTargetBlocks;
    parts[59] /= kTargetBlocks;
    dense<60, 16>(parts, fine_embedding_kernel, fine_embedding_bias, hidden);
    dense<16, 1>(hidden, fine_logit_correction_kernel, fine_logit_correction_bias, logit, false);
    return logit[0];
}

template <std::size_t N>
double predict_tree_raw(const float* features, double raw, const TreeNode* nodes, const uint16_t (&roots)[N]) {
    for (const uint16_t root : roots) {
        uint16_t index = root;
        while (nodes[index].feature != kLeaf) {
            const TreeNode& node = nodes[index];
            index = features[node.feature] <= node.value_or_threshold ? node.left : node.right;
        }
        raw += nodes[index].value_or_threshold;
    }
    return raw;
}

double normal_tail(float score, const float* values, std::size_t count) {
    const auto ge = values + count - std::lower_bound(values, values + count, score);
    return -std::log(double(ge + 1) / (count + 1)) / std::log(double(count + 1));
}

}  // namespace

void encode_window(const float* spectrum, const float* physics, float* token) {
    float normalized[8][64], summary[64]{}, shape[11];
    for (int i = 0; i < 8; ++i) {
        for (int j = 0; j < 64; ++j) normalized[i][j] = soft_limit(spectrum[64 * i + j], mean[j], deviation[j]);
    }
    for (int frame = 0; frame < 8; ++frame) {
        float encoded[24];
        std::copy_n(conv2d_bias, 24, encoded);
        for (int k = 0; k < 3; ++k) {
            const int pos = frame + k - 1;
            if (pos >= 0 && pos < 8) accumulate<64, 24>(normalized[pos], conv2d_kernel + k * 64 * 24, encoded);
        }
        for (int j = 0; j < 24; ++j) {
            const float f = relu(encoded[j]);
            summary[j] += f;
            summary[j + 24] = std::max(summary[j + 24], f);
        }
    }
    for (int i = 0; i < 24; ++i) summary[i] *= 0.125f;
    for (int i = 0; i < 11; ++i) shape[i] = soft_limit(physics[i], mean_1[i], deviation_1[i]);
    dense<11, 16>(shape, dense_kernel, dense_bias, summary + 48);
    dense<64, 40>(summary, window_embedding_kernel, window_embedding_bias, token);
    token[40] = 1.0f;
}

float score_hgb(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks) {
    float features[kTreeInput];
    build_tree_features(windows, blocks, missing_windows, missing_blocks, features);
    const double raw = predict_tree_raw(features, tree_baseline, tree_nodes, tree_roots);
    return static_cast<float>(std::clamp(raw, 0.0, 1.0));
}

float score_17g(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks) {
    return sigmoid(coarse_logit(windows, missing_windows) + fine_correction(blocks, missing_blocks));
}

double blend_23b(float net, float tree, const float* net_normal, const float* tree_normal,
                 std::size_t normal_count) {
    return 0.55 * normal_tail(net, net_normal, normal_count) + 0.45 * normal_tail(tree, tree_normal, normal_count);
}

#ifdef ARC_STREAM_EXTENDED
float score_18e(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks) {
    float features[kTreeInput];
    build_tree_features(windows, blocks, missing_windows, missing_blocks, features);
    const double raw = predict_tree_raw(features, hgb18e::tree_baseline, hgb18e::tree_nodes, hgb18e::tree_roots);
    return static_cast<float>(1.0 / (1.0 + std::exp(-raw)));
}

double blend_23c(float net, float tree, const float* net_normal, const float* tree_normal,
                 std::size_t normal_count) {
    const double net_tail = normal_tail(net, net_normal, normal_count);
    const double tree_tail = normal_tail(tree, tree_normal, normal_count);
    return std::max(0.55 * net_tail + 0.45 * tree_tail, 0.95 * net_tail);
}
#endif

Decision decide(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks) {
    const float tree = score_hgb(windows, blocks, missing_windows, missing_blocks);
    const float net = score_17g(windows, blocks, missing_windows, missing_blocks);
    const double score = blend_23b(net, tree, normal_17G, normal_20, std::size(normal_17G));
    return {score, net, tree, score >= threshold_cap, score >= threshold_f1};
}
}  // namespace arc23
