#include "arc_features.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>

namespace arc23 {
namespace {

#include "spectral_data.inc"

constexpr float kRatioFloor = 1e-6f;
constexpr float kRmsFloor = 1e-3f;
constexpr float kEps = 1e-12f;
constexpr int kPeriod = 200;

float safe_log(float value) {
    return std::log(std::max(value, kRatioFloor));
}

float mean(const float* values, int count) {
    double sum = 0;
    for (int i = 0; i < count; ++i) sum += values[i];
    return static_cast<float>(sum / count);
}

float rms(const float* values, int count) {
    double sum = 0;
    for (int i = 0; i < count; ++i) sum += static_cast<double>(values[i]) * values[i];
    return static_cast<float>(std::sqrt(sum / count));
}

float rms_difference(const float* values, int count, int lag) {
    double sum = 0;
    for (int i = lag; i < count; ++i) {
        const float diff = values[i] - values[i - lag];
        sum += static_cast<double>(diff) * diff;
    }
    return static_cast<float>(std::sqrt(sum / (count - lag)));
}

float rms_second_difference(const float* values, int count) {
    double sum = 0;
    float previous = values[1] - values[0];
    for (int i = 2; i < count; ++i) {
        const float first = values[i] - values[i - 1];
        const float diff = first - previous;
        sum += static_cast<double>(diff) * diff;
        previous = first;
    }
    return static_cast<float>(std::sqrt(sum / (count - 2)));
}

Complex multiply(const Complex a, float real, float imag) {
    return {a.real * real - a.imag * imag, a.real * imag + a.imag * real};
}

float power(Complex v) {
    return v.real * v.real + v.imag * v.imag;
}

float stddev(const float* x, int count) {
    const float av = mean(x, count);
    double v = 0;
    for (int i = 0; i < count; ++i) {
        const float d = x[i] - av;
        v += static_cast<double>(d) * d;
    }
    return static_cast<float>(std::sqrt(v / count));
}

int ceil_bin(int frequency, int size) {
    return (frequency * size + 9999) / 10000;
}

struct Stats {
    float avg;
    float deviation;
    float peak;
    int count;
};

template <typename Value, typename Valid>
Stats summarize(int begin, int end, Value value, Valid valid) {
    double sum = 0;
    float peak = -std::numeric_limits<float>::infinity();
    int count = 0;
    for (int i = begin; i < end; ++i) {
        if (valid(i)) {
            const float sample = value(i);
            sum += sample;
            peak = std::max(peak, sample);
            ++count;
        }
    }
    if (!count) return {};
    const double avg = sum / count;
    double variance = 0;
    for (int i = begin; i < end; ++i) {
        if (valid(i)) {
            const double d = value(i) - avg;
            variance += d * d;
        }
    }
    return {static_cast<float>(avg), static_cast<float>(std::sqrt(variance / count)), peak, count};
}

}  // namespace

void FeatureExtractor::fft_power2(const float* in, int n) {
    for (int i = 0, reverse = 0; i < n; ++i) {
        fft[reverse] = {in[i], 0.0f};
        int bit = n >> 1;
        while (bit && (reverse & bit)) {
            reverse ^= bit;
            bit >>= 1;
        }
        reverse ^= bit;
    }
    for (int size = 2; size <= n; size *= 2) {
        const int half = size / 2;
        const int angle_step = 512 / size;
        for (int begin = 0; begin < n; begin += size) {
            for (int k = 0; k < half; ++k) {
                const int angle = 2 * k * angle_step;
                const Complex a = fft[begin + k];
                const Complex b = multiply(fft[begin + k + half], twiddle_512[angle], twiddle_512[angle + 1]);
                fft[begin + k] = {a.real + b.real, a.imag + b.imag};
                fft[begin + k + half] = {a.real - b.real, a.imag - b.imag};
            }
        }
    }
}

void FeatureExtractor::fft_1100(const Complex* input, int stride, Complex* out, int n) {
    if (n == 1) {
        out[0] = *input;
        return;
    }
    const int radix = n % 5 == 0 ? 5 : (n % 4 == 0 ? 4 : 11);
    const int part = n / radix;
    for (int i = 0; i < radix; ++i) {
        fft_1100(input + i * stride, stride * radix, out + i * part, part);
    }
    for (int k = 0; k < part; ++k) {
        Complex terms[11];
        for (int i = 0; i < radix; ++i) terms[i] = out[i * part + k];
        for (int lane = 0; lane < radix; ++lane) {
            const int bin = k + lane * part;
            const int step = bin * (kWindow / n);
            Complex total = terms[0];
            int index = step;
            for (int i = 1; i < radix; ++i) {
                const Complex v = multiply(terms[i], twiddle_1100[2 * index], twiddle_1100[2 * index + 1]);
                total.real += v.real;
                total.imag += v.imag;
                index += step;
                if (index >= kWindow) index -= kWindow;
            }
            out[bin] = total;
        }
    }
}

void FeatureExtractor::block(const float* x, const float* lag, float lag_rms, BlockFeatures& out,
                             bool include_tree) {
    out.rms = rms(x, kBlock);
    const float scale = std::max(out.rms, kRmsFloor);
    float peak = 0;
    int near_zero = 0;
    for (int i = 0; i < kBlock; ++i) {
        const float v = x[i] / scale;
        signal[i] = v;
        work[i] = v * hann_100[i];
        peak = std::max(peak, std::abs(v));
        near_zero += std::abs(v) < 0.1f;
    }
    for (int i = kBlock; i < 128; ++i) work[i] = 0;
    for (int i = 0; i < 20; ++i) out.net[i] = mean(signal + 5 * i, 5);
    fft_power2(work, 128);
    float bands[16]{};
    double total = 0;
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 4; ++j) bands[i] += power(fft[4 * i + j + 1]);
        total += bands[i];
    }
    for (int i = 0; i < 16; ++i) {
        out.net[20 + i] = safe_log(static_cast<float>(bands[i] / std::max(total, 1e-12)));
    }
    float* p = out.net + 36;
    p[0] = std::log1p(out.rms);
    p[1] = safe_log(peak);
    p[2] = safe_log(rms_difference(signal, kBlock, 1));
    p[3] = safe_log(rms_second_difference(signal, kBlock));
    p[4] = p[5] = p[6] = 0;
    p[7] = static_cast<float>(near_zero) / kBlock;
    p[8] = lag ? 1.0f : 0.0f;
    if (lag) {
        for (int i = 0; i < kBlock; ++i) work[i] = x[i] - lag[i];
        const float lag_scale = std::max(kRmsFloor, std::sqrt(0.5f * (out.rms * out.rms + lag_rms * lag_rms)));
        p[4] = safe_log(rms(work, kBlock) / lag_scale);
        p[5] = safe_log(rms_difference(work, kBlock, 1) / lag_scale);
        p[6] = std::log(scale / std::max(lag_rms, kRmsFloor));
    }
    if (!include_tree) return;
    std::copy_n(p, 8, out.tree);
    for (int i = 0; i < 4; ++i) {
        float share = 0;
        for (int j = 0; j < 4; ++j) share += std::exp(out.net[20 + 4 * i + j]);
        out.tree[8 + i] = safe_log(share);
    }
}

void FeatureExtractor::coarse_spectrum(const float* x, float* out) {
    constexpr int starts[]{0, 128, 256, 384, 512, 640, 768, 844};
    for (int frame = 0; frame < 8; ++frame) {
        const float* start = x + starts[frame];
        const float dc = mean(start, 256);
        for (int i = 0; i < 256; ++i) work[i] = (start[i] - dc) * hann_256[i];
        fft_power2(work, 256);
        for (int band = 0; band < 64; ++band) {
            const float left = std::sqrt(power(fft[2 * band + 1]));
            const float right = std::sqrt(power(fft[2 * band + 2]));
            out[frame * 64 + band] = std::log1p(0.5f * (left + right));
        }
    }
}

void FeatureExtractor::window_statistics(const float* x, float* base, float* physics) {
    const float dc = mean(x, kWindow);
    const float original_rms = rms(x, kWindow);
    const float original_scale = std::max(original_rms, kRmsFloor);
    float peak = 0;
    for (int i = 0; i < kWindow; ++i) {
        centered[i] = x[i] - dc;
        signal[i] = x[i] / original_scale;
        peak = std::max(peak, std::abs(signal[i]));
    }
    if (physics) {
        physics[0] = std::log1p(original_rms);
        physics[1] = safe_log(peak);
        physics[2] = safe_log(rms_difference(signal, kWindow, 1));
        physics[3] = safe_log(rms_second_difference(signal, kWindow));
        physics[4] = safe_log(rms_difference(signal, kWindow, kPeriod));
    }
    if (!base) return;

    const float adjusted_rms = rms(centered, kWindow);
    const float adjusted_scale = std::max(adjusted_rms, kEps);
    double kurtosis = 0, cycle_err = 0, cycle_energy = 0;
    int crossings = 0;
    float crest = 0;
    for (int i = 0; i < kWindow; ++i) {
        const float value = centered[i];
        const float norm = value / adjusted_scale;
        const float squared = norm * norm;
        kurtosis += squared * squared;
        crest = std::max(crest, std::abs(norm));
        if (i > 0) crossings += (std::signbit(value) != std::signbit(centered[i - 1]));
        if (i >= kPeriod) {
            const float old = centered[i - kPeriod], diff = value - old;
            cycle_err += diff * diff;
            cycle_energy += value * value + old * old;
        }
    }
    base[0] = std::log(adjusted_rms + kEps);
    base[1] = crest;
    base[2] = static_cast<float>(kurtosis / kWindow);
    base[3] = static_cast<float>(crossings) / (kWindow - 1);
    base[4] = static_cast<float>(cycle_err / std::max(cycle_energy, double(kEps) * (kWindow - kPeriod)));
}

void FeatureExtractor::full_spectra(float rms_scale, float* base, float* phys) {
    // The real and imaginary channels pack two independent real FFT inputs.
    for (int i = 0; i < kWindow; ++i) {
        complex_input[i] = {(centered[i] * hann_1100[i]) / rms_scale, signal[i] * hann_1100[i]};
    }
    fft_1100(complex_input, 1, fft, kWindow);
    double total_base = 0, total_physics = 0, harmonic = 0;
    double bands[32]{}, physical_bands[6]{};
    constexpr int boundaries[] = {25, 200, 500, 1000, 2000, 3500, 5001};
    int freq_band = 0;
    int band = 0, last = 18;
    for (int bin = 1; bin <= kWindow / 2; ++bin) {
        const Complex z = fft[bin], mirror = fft[kWindow - bin];
        if (base) {
            const float a = power({0.5f * (z.real + mirror.real), 0.5f * (z.imag - mirror.imag)});
            total_base += a;
            if (bin >= 11) {
                const int mod = (bin * 10000) % 55000;
                if (std::min(mod, 55000 - mod) <= 5000) harmonic += a;
            }
            if (bin > last) {
                ++band;
                last += band < 6 ? 18 : 17;
            }
            bands[band] += a;
        }
        if (phys && bin >= ceil_bin(25, kWindow)) {
            const float b = power({0.5f * (z.imag + mirror.imag), 0.5f * (mirror.real - z.real)});
            while (bin >= ceil_bin(boundaries[freq_band + 1], kWindow)) ++freq_band;
            total_physics += b;
            physical_bands[freq_band] += b;
        }
    }
    if (base) {
        const double eps = kEps / (double(rms_scale) * rms_scale);
        total_base = std::max(total_base, eps);
        base[51] = static_cast<float>(harmonic / total_base);
        for (int i = 0; i < 32; ++i) base[52 + i] = static_cast<float>(std::log(bands[i] / total_base + kEps));
    }
    if (phys) {
        for (int i = 0; i < 6; ++i) phys[5 + i] = safe_log(static_cast<float>(physical_bands[i] / std::max(total_physics, 1e-12)));
    }
}

void FeatureExtractor::window(const float* x, float* base, float* spectrum, float* physics) {
    window_statistics(x, base, physics);
    if (spectrum) coarse_spectrum(x, spectrum);
    if (!base) {
        full_spectra(std::max(rms(centered, kWindow), kEps), nullptr, physics);
        return;
    }
    constexpr int starts[]{0, 256, 512, 588};
    constexpr int bins[]{0, 9, 16, 31, 52, 82, 123, 185, 257};
    float frame_energy[4], frame_centroid[4], frame_entropy[4], band_energy[8][4], shares[8][4];
    for (int frame = 0; frame < 4; ++frame) {
        const float* start = centered + starts[frame];
        const float dc = mean(start, 512);
        for (int i = 0; i < 512; ++i) work[i] = (start[i] - dc) * hann_512[i];
        fft_power2(work, 512);
        double sum = 0;
        work[0] = 0;
        for (int bin = 1; bin <= 256; ++bin) {
            work[bin] = power(fft[bin]);
            sum += work[bin];
        }
        const float total = static_cast<float>(sum);
        frame_energy[frame] = std::log(total + kEps);
        const float denom = std::max(total, kEps);
        double centroid = 0, entropy = 0;
        for (int bin = 1; bin <= 256; ++bin) {
            const float f = work[bin] / denom;
            centroid += f * (bin / 256.0f);
            entropy -= f * std::log(f + kEps);
        }
        frame_centroid[frame] = static_cast<float>(centroid);
        frame_entropy[frame] = static_cast<float>(entropy);
        for (int band = 0; band < 8; ++band) {
            double energy = 0;
            for (int i = bins[band]; i < bins[band + 1]; ++i) energy += work[i];
            const float e = static_cast<float>(energy);
            band_energy[band][frame] = std::log(e + kEps);
            shares[band][frame] = std::log(e / denom + kEps);
        }
    }
    const auto [lo, hi] = std::minmax_element(frame_energy, frame_energy + 4);
    base[5] = stddev(frame_energy, 4);
    base[6] = *hi - *lo;
    base[7] = mean(frame_centroid, 4);
    base[8] = stddev(frame_centroid, 4);
    base[9] = mean(frame_entropy, 4);
    base[10] = stddev(frame_entropy, 4);
    for (int band = 0; band < 8; ++band) {
        const float* s = shares[band];
        float sorted[4];
        std::copy_n(s, 4, sorted);
        std::sort(sorted, sorted + 4);
        const int k = 11 + 5 * band;
        base[k] = mean(band_energy[band], 4);
        base[k + 1] = mean(s, 4);
        base[k + 2] = stddev(s, 4);
        base[k + 3] = static_cast<float>(sorted[3] - 0.3 * (sorted[3] - sorted[2]));
        base[k + 4] = (std::abs(s[1] - s[0]) + std::abs(s[2] - s[1]) + std::abs(s[3] - s[2])) / 3;
    }
    full_spectra(std::max(rms(centered, kWindow), kEps), base, physics);
}

void build_tree_features(const WindowFeatures* const* windows, const BlockFeatures* const* blocks,
                         int missing_windows, int missing_blocks, float* dst) {
    constexpr int history_cols[]{0, 1, 2, 3, 4, 5, 6, 7, 9, 51, 12, 17, 22, 27, 32, 37, 42, 47};
    constexpr int age_cols[]{4, 5, 2, 11};
    constexpr int n_win = std::size(history_cols);
    std::copy_n(windows[kHistory]->tree, kBase, dst);
    dst += kBase;
    for (int j = 0; j < n_win; ++j) {
        const int feature = history_cols[j];
        auto value = [&](int i) { return windows[i]->tree[feature]; };
        const Stats s = summarize(missing_windows, kHistory, value, [](int) { return true; });
        dst[j] = s.avg;
        dst[j + n_win] = s.deviation;
        dst[j + 2 * n_win] = s.peak;
        dst[j + 3 * n_win] = s.count ? value(kHistory) - s.avg : 0;
    }
    dst += 4 * n_win;
    *dst++ = float(kHistory - missing_windows) / kHistory;

    auto valid_block = [&](int t, int f) {
        const int need = (f >= 4 && f <= 6) ? 2 : 0;
        return t >= missing_blocks + need;
    };
    for (int feature = 0; feature < kCompact; ++feature) {
        auto value = [&](int i) { return blocks[i]->tree[feature]; };
        auto valid = [&](int i) { return valid_block(i, feature); };
        const Stats past = summarize(missing_blocks, kPastBlocks, value, valid);
        const Stats target = summarize(kPastBlocks, kContext, value, valid);
        const bool compare = past.count > 0 && target.count > 0;
        const float level = past.avg + std::max(1.5f * past.deviation, 0.05f);
        int above = 0;
        if (past.count >= 3) {
            for (int i = kPastBlocks; i < kContext; ++i) above += valid(i) && value(i) > level;
        }
        const float parts[]{past.avg, past.deviation, past.peak, target.avg, target.deviation, target.peak,
                            compare ? target.avg - past.avg : 0, compare ? target.peak - past.peak : 0,
                            past.count >= 3 && target.count ? float(above) / target.count : 0};
        for (int j = 0; j < 9; ++j) dst[j * kCompact + feature] = parts[j];
    }
    dst += 9 * kCompact;
    *dst++ = float(kPastBlocks - missing_blocks) / kPastBlocks;
    for (const int f : age_cols) {
        int age = 0;
        float peak = -std::numeric_limits<float>::infinity();
        for (int at = kContext - 1; at >= missing_blocks; --at) {
            if (valid_block(at, f) && blocks[at]->tree[f] > peak) {
                age = kContext - 1 - at;
                peak = blocks[at]->tree[f];
            }
        }
        *dst++ = float(age) / (kContext - 1);
    }
}
}  // namespace arc23
