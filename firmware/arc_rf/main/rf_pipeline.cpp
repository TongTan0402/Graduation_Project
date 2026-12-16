#include "rf_pipeline.hpp"

#include <algorithm>
#include <cmath>

namespace {
struct Node {
    double value;
    uint16_t feature;
    uint16_t right_offset;
};
#include "rf_data.inc"
}

RfPipeline::RfPipeline() {
    constexpr double tau = 6.283185307179586476925286766559;
    for (unsigned i = 0; i < twiddles_.size(); ++i) {
        const double angle = -tau * i / window;
        twiddles_[i] = {float(std::cos(angle)), float(std::sin(angle))};
    }
    for (unsigned i = 1, reversed = 0; i < window; ++i) {
        unsigned bit = window / 2;
        while (reversed & bit) {
            reversed ^= bit;
            bit >>= 1;
        }
        reverse_[i] = reversed ^= bit;
    }
}

void RfPipeline::reset() {
    fir_.fill(0);
    fir_position_ = signal_position_ = samples_in_step_ = samples_in_batch_ = primed_ = windows_in_batch_ = 0;
    sum_ = max_ = 0;
    min_ = 1;
}

float RfPipeline::score(const float* features) {
    float total = 0;
    for (const unsigned root : roots) {
        const Node* node = &nodes[root];
        while (node->right_offset) {
            node += features[node->feature] <= node->value ? 1 : node->right_offset;
        }
        total += static_cast<float>(node->value);
    }
    return total * 0.0125f;
}

bool RfPipeline::push(uint16_t sample, Decision& decision) {
    const unsigned taps = sizeof(hp_taps) / sizeof(hp_taps[0]);
    fir_[fir_position_] = fir_[fir_position_ + taps] = sample;
    if (++fir_position_ == taps) fir_position_ = 0;
    float filtered = 0;
    for (unsigned i = 0; i < taps; ++i) filtered += fir_[fir_position_ + i] * hp_taps[i];
    signal_[signal_position_] = filtered;
    signal_position_ = (signal_position_ + 1) % window;
    if (primed_ < window) ++primed_;
    if (++samples_in_step_ == stride) {
        samples_in_step_ = 0;
        if (primed_ == window) {
            extract_features();
            const float value = score(features_.data());
            sum_ += value;
            min_ = std::min(min_, value);
            max_ = std::max(max_, value);
            ++windows_in_batch_;
        }
    }
    if (++samples_in_batch_ != batch_samples) return false;
    decision = {sum_ / windows_in_batch_, min_, max_, windows_in_batch_};
    samples_in_batch_ = windows_in_batch_ = 0;
    sum_ = max_ = 0;
    min_ = 1;
    return true;
}

void RfPipeline::extract_features() {
    float sum = 0;
    float squares = 0;
    for (unsigned i = 0; i < window; ++i) {
        const float value = signal_[(signal_position_ + i) % window];
        sum += value;
        squares += value * value;
        fft_[reverse_[i]] = {value, 0};
    }
    const float mean = sum / window;
    float variance = 0;
    for (unsigned i = 0; i < window; ++i) {
        const float diff = signal_[(signal_position_ + i) % window] - mean;
        variance += diff * diff;
    }
    const float deviation = std::sqrt(variance / window);
    float third = 0, fourth = 0;
    if (deviation != 0) {
        for (unsigned i = 0; i < window; ++i) {
            const float x = (signal_[(signal_position_ + i) % window] - mean) / deviation;
            third += x * x * x;
            fourth += x * x * x * x;
        }
    }
    features_[0] = mean;
    features_[1] = std::sqrt(squares / window);
    features_[2] = deviation;
    features_[3] = third / window;
    features_[4] = deviation == 0 ? 0 : fourth / window - 3;

    for (unsigned len = 2; len <= window; len *= 2) {
        const unsigned half = len / 2;
        const unsigned step = window / len;
        for (unsigned start = 0; start < window; start += len) {
            for (unsigned k = 0; k < half; ++k) {
                const auto a = fft_[start + k];
                const auto b = fft_[start + k + half];
                const auto w = twiddles_[k * step];
                const float real = b.real * w.real - b.imag * w.imag;
                const float imag = b.real * w.imag + b.imag * w.real;
                fft_[start + k] = {a.real + real, a.imag + imag};
                fft_[start + k + half] = {a.real - real, a.imag - imag};
            }
        }
    }
    for (unsigned band = 1; band <= 127; ++band) {
        float magnitude = 0;
        for (unsigned bin = band * 8; bin < (band + 1) * 8; ++bin) {
            const auto value = fft_[bin];
            magnitude += std::sqrt(value.real * value.real + value.imag * value.imag);
        }
        features_[4 + band] = magnitude * 0.125f * 2.0f;
    }
}
