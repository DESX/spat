// Benchmark: correlator kernels and complete tracking runs.
//   dsp_despread_bench [chips per symbol] [samples per chip]
#include <cstdlib>

#include "../tests/signal.hpp"
#include "dsp/aligned.hpp"
#include "dsp/despread.hpp"
#include "kernels.hpp"
#include "timing.hpp"

using namespace testing;
using namespace dsp::despread;
using dsp::backend;
using dsp::cf32;
using dsp::cs16;

int main(int argc, char** argv) {
    signal s;
    s.chips = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 64;
    s.per_chip = argc > 2 ? std::strtoul(argv[2], nullptr, 10) : 4;
    s.symbols = std::max<std::size_t>(8, 400000 / (s.chips * s.per_chip));
    s.noise = 3000, s.frequency = 0.0005;
    std::mt19937 rng(1);
    s.make_code(rng);
    for (std::size_t i = 0; i < s.symbols; ++i) s.data.push_back(rng() & 1 ? -1.0 : 1.0);
    const std::vector<cf32> x = s.render(rng);
    const std::vector<cs16> xi = to_int16(x);
    const std::size_t n = s.chips * s.per_chip;
    std::printf("%zu chips of %zu samples per symbol, %zu symbols\n\n", s.chips, s.per_chip, s.symbols);

    std::printf("One symbol, data in L1: ns per sample (all lags together)\n  %-10s %8s %8s %8s %8s %16s\n", "backend", "1 lag",
                "3 lags", "5 lags", "8 lags", "int16 to float");
    dsp::aligned_vector<float> rr(n), ri(n), widened(2 * n);
    for (std::size_t i = 0; i < n; ++i) rr[i] = s.code[i / s.per_chip].real(), ri[i] = s.code[i / s.per_chip].imag();
    const int lags[8] = {0, -1, 1, -2, 2, -3, 3, 4};
    for (backend b : available_backends()) {
        const kernels k = select_kernels(b);
        std::printf("  %-10s", to_string(b));
        for (std::size_t count : {1, 3, 5, 8}) {
            float re[8], im[8];
            std::printf(" %8.3f", 1e3 / double(200 * n) * time_us([&] {
                for (int i = 0; i < 200; ++i)
                    k.correlate({reinterpret_cast<const float*>(x.data() + 8), rr.data(), ri.data(), n, lags, count, 0.1 * i, 0.001, re, im});
                sink = double(re[0] + im[count - 1]);
            }));
        }
        std::printf(" %16.3f\n", 1e3 / double(200 * n) * time_us([&] {
            for (int i = 0; i < 200; ++i) k.convert(xi.data() + i, n, widened.data());
            sink = double(widened[3]);
        }));
    }

    std::printf("\nWhole run, three lags, both loops on\n  %-10s %-8s %14s %18s %14s\n", "backend", "samples", "ns per sample",
                "million samples/s", "us per symbol");
    config c;
    const region data = {region::kind::data, s.symbols};
    c.chips = s.code, c.sequence_count = s.sequences, c.chips_per_symbol = s.chips, c.samples_per_chip = s.per_chip;
    c.regions = {&data, 1};
    c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3, c.early_lag = -1, c.late_lag = 1;
    c.timing_bandwidth = 0.02;
    state start;
    start.sample = 20, start.phase = s.phase, start.frequency = s.frequency;
    for (backend b : available_backends()) {
        c.simd = b;
        const auto p = plan::prepare(c);
        if (!p) return std::printf("%s\n", p.message()), 1;
        auto ws = p->make_workspace();
        std::vector<float> soft(s.symbols);
        outputs o;
        o.soft = soft;
        result r;
        const auto line = [&](const char* name, double us) {
            const double samples = double(r.stats.samples);
            std::printf("  %-10s %-8s %14.2f %18.1f %14.3f%s\n", to_string(b), name, 1e3 * us / samples, samples / us,
                        us / double(r.symbols), r ? "" : "  failed");
        };
        line("float32", time_us([&] { r = p->run(dsp::ring_view<cf32>(x), start, o, {}, *ws); }, 200));
        line("int16", time_us([&] { r = p->run(dsp::ring_view<cs16>(xi), start, o, {}, *ws); }, 200));
    }
    return 0;
}
