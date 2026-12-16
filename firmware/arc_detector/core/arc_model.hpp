#pragma once

#include "arc_features.hpp"

#include <cstdint>

namespace arc23 {

struct Decision {
    double score;
    float score_17g;
    float score_20;
    bool arc_cap;
    bool arc_max_f1;
};

void encode_window(const float* spectrum, const float* physics, float* token);
float score_hgb(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks);
float score_17g(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks);
double blend_23b(float net, float tree, const float* net_normal, const float* tree_normal,
                 std::size_t normal_count);
#ifdef ARC_STREAM_EXTENDED
float score_18e(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks);
double blend_23c(float net, float tree, const float* net_normal, const float* tree_normal,
                 std::size_t normal_count);
#endif
Decision decide(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                int missing_windows, int missing_blocks);
}  // namespace arc23
