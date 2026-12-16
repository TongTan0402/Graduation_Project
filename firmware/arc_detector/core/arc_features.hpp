#pragma once

#include <cstddef>

namespace arc23 {
constexpr int kWindow = 1100;
constexpr int kStep = 500;
constexpr int kBlock = 100;
constexpr int kHistory = 5;
constexpr int kContext = 36;
constexpr int kPastBlocks = 25;
constexpr int kTargetBlocks = 11;
constexpr int kBase = 84;
constexpr int kTreeInput = 270;
constexpr int kSpectrum = 8 * 64;
constexpr int kPhysics = 11;
constexpr int kBlockInput = 45;
constexpr int kCompact = 12;
constexpr int kToken = 41;

struct BlockFeatures {
    float net[kBlockInput];
    float tree[kCompact];
    float rms;
};

struct WindowFeatures {
    float tree[kBase];
    float token[kToken];
};

struct Complex {
    float real;
    float imag;
};

class FeatureExtractor {
public:
    void block(const float* samples, const float* lag, float lag_rms, BlockFeatures& out,
               bool include_tree = true);
    // Null output buffers omit the selected model's features while preserving the other inputs.
    void window(const float* samples, float* base, float* spectrum, float* physics);

private:
    void fft_power2(const float* in, int count);
    static void fft_1100(const Complex* input, int stride, Complex* out, int count);
    void coarse_spectrum(const float* samples, float* spectrum);
    void window_statistics(const float* samples, float* base, float* physics);
    void full_spectra(float rms_scale, float* base, float* physics);

    Complex complex_input[kWindow];
    Complex fft[kWindow];
    float signal[kWindow];
    float centered[kWindow];
    float work[512];
};

void build_tree_features(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                         int missing_windows, int missing_blocks, float* out);
}  // namespace arc23
