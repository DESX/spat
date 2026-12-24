// Turbo-decode one block from noisy soft metrics.
// A turbo code is linear and its encoders start and end in state 0, so the all-zero
// block encodes to all zeros; with a CRC that starts from 0, its CRC is zero too.
// That makes a valid transmission without an encoder in this file: send +1 for every
// coded bit, add noise, and the decoder must return all zeros, CRC accepted.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "dsp/turbo.hpp"

int main() {
    namespace tc = dsp::turbo;
    const std::size_t n = 1024;
    std::mt19937 rng(3);

    // Interleaver: any permutation of 0..n-1.
    std::vector<std::uint32_t> interleaver(n);
    for (std::size_t i = 0; i < n; ++i) interleaver[i] = std::uint32_t(i);
    std::shuffle(interleaver.begin(), interleaver.end(), rng);

    tc::config c;  // default taps: 8 states, 1+D^2+D^3 and 1+D+D^3
    c.block_size = n;
    c.interleaver = interleaver;
    auto layout = tc::make_layout(c);  // or any order of your own
    c.layout = layout;
    c.crc = {16, 0x1021, 0};
    auto plan = tc::plan::prepare(c);
    if (!plan) return std::printf("plan: %s\n", plan.message()), 1;
    auto ws = plan->make_workspace();

    // BPSK over a noisy channel at Eb/N0 = 1.5 dB, rate about 1/3:
    // log-likelihood ratio 2 y / sigma^2, positive meaning 0.
    const double rate = double(n) / double(layout.size()), ebn0 = std::pow(10, 1.5 / 10);
    const double sigma = std::sqrt(1 / (2 * rate * ebn0));
    std::normal_distribution<double> noise(0, sigma);
    std::vector<float> metrics(layout.size());
    for (float& m : metrics) m = float(2 * (1 + noise(rng)) / (sigma * sigma));

    std::vector<std::uint8_t> bits(plan->info().payload_bits);
    tc::outputs out;
    out.accepted = bits;
    const auto r = plan->decode(dsp::ring_view<float>(metrics), out, {}, *ws);
    std::size_t ones = 0;
    for (auto b : bits) ones += b;
    std::printf("%s after %u half iterations, %zu payload bits, %zu wrong\n", tc::to_string(r.classification),
                r.half_iterations, bits.size(), ones);
    return r.classification == tc::verdict::accepted && ones == 0 ? 0 : 1;
}
