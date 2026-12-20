// Shift-register turbo encoder and noisy channel, independent of the library's tables.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <random>
#include <vector>

#include "dsp/turbo.hpp"

namespace testing {

using bits = std::vector<std::uint8_t>;

struct encoded {
    bits input;                // with tail
    std::vector<bits> parity;  // per output, with tail
};

inline encoded encode_one(const dsp::turbo::constituent& c, const bits& u, bool terminate) {
    std::vector<int> reg(c.memory + 1, 0);  // reg[i] = value delayed by i
    encoded out;
    out.parity.resize(c.parity_count);
    for (std::size_t k = 0; k < u.size() + (terminate ? c.memory : 0); ++k) {
        int back = 0;
        for (unsigned i = 1; i <= c.memory; ++i) back ^= int(c.feedback >> i & 1) & reg[i - 1];
        const int in = k < u.size() ? u[k] : back;  // the tail cancels the feedback
        std::rotate(reg.begin(), reg.end() - 1, reg.end());
        reg[0] = in ^ back;
        out.input.push_back(std::uint8_t(in));
        for (unsigned j = 0; j < c.parity_count; ++j) {
            int p = 0;
            for (unsigned i = 0; i <= c.memory; ++i) p ^= int(c.parity[j] >> i & 1) & reg[i];
            out.parity[j].push_back(std::uint8_t(p));
        }
    }
    return out;
}

/// The transmitted bits in layout order.
inline bits encode(const dsp::turbo::config& c, const bits& block) {
    using namespace dsp::turbo;
    bits mixed;
    for (std::size_t i = 0; i < block.size(); ++i) mixed.push_back(block[c.interleaver.data[i]]);
    const encoded a = encode_one(c.first, block, c.ending != termination::none);
    const encoded b = encode_one(c.second, mixed, c.ending == termination::both);
    bits out;
    for (std::size_t i = 0; i < c.layout.size; ++i) {
        const slot& s = c.layout.data[i];
        switch (s.what) {
            case slot::stream::systematic: out.push_back(a.input[s.step]); break;
            case slot::stream::systematic_interleaved: out.push_back(b.input[s.step]); break;
            case slot::stream::parity_first: out.push_back(a.parity[s.index][s.step]); break;
            case slot::stream::parity_second: out.push_back(b.parity[s.index][s.step]); break;
            default: out.push_back(0);
        }
    }
    return out;
}

inline std::vector<std::uint32_t> random_interleaver(std::size_t n, std::mt19937& rng) {
    std::vector<std::uint32_t> p(n);
    std::iota(p.begin(), p.end(), 0u);
    std::shuffle(p.begin(), p.end(), rng);
    return p;
}

/// Log-likelihood ratios (positive = 0) after a white Gaussian noise channel.
inline std::vector<float> transmit(const bits& sent, double ebn0_db, double rate, std::mt19937& rng) {
    const double variance = 1 / (2 * rate * std::pow(10, ebn0_db / 10));
    std::normal_distribution<double> g(0, std::sqrt(variance));
    std::vector<float> out;
    for (auto b : sent) out.push_back(float(2 / variance * ((b ? -1 : 1) + g(rng))));
    return out;
}

}  // namespace testing
