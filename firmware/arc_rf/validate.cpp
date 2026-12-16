#include "rf_pipeline.hpp"
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <string>

extern "C" void score(float*, float*);

int main(int argc, char** argv) {
    if (argc < 2 || argc > 3) return 2;
    const unsigned segment = argc == 3 ? std::stoul(argv[2]) : 0;
    static RfPipeline pipeline;
    std::ifstream input(argv[1], std::ios::binary);
    if (!input) return 2;
    unsigned n = 0, windows = 0, mismatches = 0, batches = 0;
    float sum = 0;
    uint16_t x;
    while (input.read(reinterpret_cast<char*>(&x), sizeof(x))) {
        RfPipeline::Decision decision;
        const bool ready = pipeline.push(x, decision);
        if (++n >= RfPipeline::window && n % RfPipeline::stride == 0) {
            auto features = pipeline.features();
            float original[2];
            score(features.data(), original);
            const auto compact = RfPipeline::score(features.data());
            if (compact != original[1]) ++mismatches;
            sum += compact;
            ++windows;
        }
        if (ready && segment == 0) {
            std::cout << "batch," << ++batches << ',' << decision.average << ',' << decision.minimum
                      << ',' << decision.maximum << ',' << decision.windows << ','
                      << (decision.average > RfPipeline::threshold) << '\n';
        }
        if (segment && n == segment) {
            std::cout << "segment," << sum / windows << ',' << windows << '\n';
            n = windows = 0;
            sum = 0;
            pipeline.reset();
        }
    }
    if (mismatches || input.gcount()) {
        std::cerr << "RF mismatches=" << mismatches << '\n';
        return 3;
    }
    std::cerr << "Original C and compact RF scores matched on all evaluated vectors\n";
}
