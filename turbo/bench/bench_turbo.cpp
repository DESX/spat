// Benchmark: decoding speed and error rate.
//   dsp_turbo_bench [blocks per error-rate point]
#include <cstdlib>

#include "../tests/encoder.hpp"
#include "dsp/turbo.hpp"
#include "timing.hpp"

using namespace testing;
using namespace dsp::turbo;
using dsp::backend;
using dsp::ring_view;

namespace {
bits random_bits(std::size_t n, std::mt19937& rng) {
    bits b(n);
    for (auto& v : b) v = rng() & 1;
    return b;
}
}  // namespace

int main(int argc, char** argv) {
    const int blocks = argc > 1 ? std::atoi(argv[1]) : 200;
    std::mt19937 rng(1);
    std::printf("Speed, 8 states, rate 1/3, float metrics, no early stopping\n  %-8s %-10s %-10s %22s %28s\n", "block", "algorithm",
                "backend", "us per iteration", "Mbit/s with 8 iterations");
    for (std::size_t n : {512, 2048, 6144})
        for (algorithm a : {algorithm::log_map, algorithm::max_log})
            for (backend b : {backend::reference, backend::simd128}) {
                if (!dsp::available(b)) continue;
                config c;
                c.block_size = n, c.algo = a, c.simd = b, c.rule = convergence::none;
                const auto order = random_interleaver(n, rng);
                const auto layout = make_layout(c);
                c.interleaver = order, c.layout = layout;
                const auto p = plan::prepare(c);
                auto ws = p->make_workspace();
                const auto x = transmit(encode(c, random_bits(n, rng)), 1, 1. / 3, rng);
                const double us = time_us([&] { sink = p->decode(ring_view<float>(x), {}, {}, *ws).mean_reliability; }, 150);
                std::printf("  %-8zu %-10s %-10s %22.1f %28.2f\n", n, a == algorithm::log_map ? "log-MAP" : "max-log", to_string(b), us / 8,
                            double(n) / us);
            }

    std::printf("\nBlock error rate, 1024 bits, rate 1/3, at most 8 iterations, stopping on stable decisions (%d blocks)\n", blocks);
    std::printf("  %-10s %10s %14s %18s\n", "algorithm", "Eb/N0, dB", "failed blocks", "mean iterations");
    for (algorithm a : {algorithm::log_map, algorithm::max_log})
        for (double ebn0 : {0.4, 0.8, 1.2, 1.6}) {
            config c;
            c.block_size = 1024, c.algo = a;
            std::vector<std::uint32_t> order;
            for (std::uint32_t i = 0; i < 1024; ++i) order.push_back((31 * i + 64 * i * i) % 1024);
            const auto layout = make_layout(c);
            c.interleaver = order, c.layout = layout;
            const auto p = plan::prepare(c);
            auto ws = p->make_workspace();
            std::mt19937 noise(2);
            bits got(1024);
            outputs o;
            o.candidate = got;
            int failed = 0;
            double halves = 0;
            for (int i = 0; i < blocks; ++i) {
                const bits sent = random_bits(1024, noise);
                halves += p->decode(ring_view<float>(transmit(encode(c, sent), ebn0, 1. / 3, noise)), o, {}, *ws).half_iterations;
                failed += got != sent;
            }
            std::printf("  %-10s %10.1f %14d %18.1f\n", a == algorithm::log_map ? "log-MAP" : "max-log", ebn0, failed, halves / 2 / blocks);
        }
    return 0;
}
