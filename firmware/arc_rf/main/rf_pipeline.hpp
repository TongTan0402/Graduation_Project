#pragma once

#include <array>
#include <cstdint>

class RfPipeline {
public:
    static constexpr unsigned window = 4096;
    static constexpr unsigned stride = 512;
    static constexpr unsigned batch_samples = 10240;
    static constexpr unsigned feature_count = 132;
    static constexpr float threshold = 0.50f;

    struct Decision {
        float average;
        float minimum;
        float maximum;
        unsigned windows;
    };

    RfPipeline();
    void reset();
    bool push(uint16_t sample, Decision& decision);
    const std::array<float, feature_count>& features() const { return features_; }
    static float score(const float* features);

private:
    struct Complex { float real, imag; };
    void extract_features();

    std::array<float, 226> fir_{};
    std::array<float, window> signal_{};
    std::array<Complex, window> fft_{};
    std::array<Complex, window / 2> twiddles_{};
    std::array<unsigned, window> reverse_{};
    std::array<float, feature_count> features_{};
    unsigned fir_position_ = 0;
    unsigned signal_position_ = 0;
    unsigned samples_in_step_ = 0;
    unsigned samples_in_batch_ = 0;
    unsigned primed_ = 0;
    unsigned windows_in_batch_ = 0;
    float sum_ = 0;
    float min_ = 1;
    float max_ = 0;
};
