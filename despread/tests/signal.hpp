// Test signal generator for despreading, independent of the library.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include "dsp/views.hpp"

namespace testing {

constexpr double pi = 3.14159265358979323846;
using cd = std::complex<double>;

struct signal {
    std::size_t chips = 64, per_chip = 4, sequences = 8, symbols = 400;
    std::vector<dsp::cf32> code;       // sequences * chips
    std::vector<cd> data;              // per symbol, 1 for training
    double amplitude = 1000, noise = 0;  // complex rms per sample
    double phase = 0.7, frequency = 0;   // radians, radians per sample
    double start = 20;                   // samples before the first symbol
    double drift = 0;                    // extra samples of delay per sample
    std::size_t tail = 64;

    void make_code(std::mt19937& rng) {
        code.resize(sequences * chips);
        for (auto& c : code) c = std::polar(1.f, float(pi / 4 + pi / 2 * double(rng() % 4)));
    }
    /// Waveform integrated from 0 to t samples: lets each sample average the held chips
    /// over its own duration, which gives true sub-sample delays.
    std::vector<cd> integral() const {
        std::vector<cd> out(symbols * chips * per_chip + 1);
        cd sum = 0;
        for (std::size_t i = 0; i + 1 < out.size(); ++i) {
            out[i] = sum;
            const std::size_t chip = i / per_chip, sym = chip / chips;
            sum += cd(code[sym % sequences * chips + chip % chips]) * data[sym];
        }
        out.back() = sum;
        return out;
    }
    std::vector<dsp::cf32> render(std::mt19937& rng) const {
        const std::vector<cd> area = integral();
        const double end = double(area.size() - 1);
        const auto at = [&](double t) {
            t = std::clamp(t, 0.0, end);
            const std::size_t i = std::min(std::size_t(t), area.size() - 2);
            return area[i] + (area[i + 1] - area[i]) * (t - double(i));
        };
        std::normal_distribution<double> g(0, noise / std::sqrt(2.0));
        std::vector<dsp::cf32> x(std::size_t(start + end * (1 + std::abs(drift))) + tail);
        for (std::size_t n = 0; n < x.size(); ++n) {
            const double t = (double(n) - start) / (1 + drift), step = 1 / (1 + drift);
            cd v = (at(t + step) - at(t)) / step * amplitude *
                   std::polar(1.0, phase + frequency * (double(n) - start));
            if (noise > 0) {
                const double re = g(rng);  // apart: argument order is unspecified
                v += cd(re, g(rng));
            }
            x[n] = dsp::cf32(v);
        }
        return x;
    }
};

inline std::vector<dsp::cs16> to_int16(const std::vector<dsp::cf32>& x) {
    std::vector<dsp::cs16> out;
    const auto q = [](float v) { return std::int16_t(std::lrint(std::clamp(v, -32768.f, 32767.f))); };
    for (const auto& v : x) out.push_back({q(v.real()), q(v.imag())});
    return out;
}

}  // namespace testing
