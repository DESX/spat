// Despread a direct-sequence signal and track its carrier and timing: a training
// stretch, then BPSK data. Builds a synthetic signal, runs it in two calls (as when
// samples arrive in pieces), and counts bit errors.
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>

#include "dsp/despread.hpp"

int main() {
    namespace ds = dsp::despread;
    const std::size_t sequences = 8, chips_per_symbol = 64, per_chip = 4, training = 32, data = 968;
    const std::size_t symbols = training + data, start = 20;
    const double phase = 0.7, frequency = 1e-4;  // radians, radians per sample
    std::mt19937 rng(2);

    // Sequences: QPSK chips. Data: random bits, 0 sent as +1.
    std::vector<dsp::cf32> chips(sequences * chips_per_symbol);
    for (auto& c : chips) c = std::polar(1.f, float(0.785398 + 1.570796 * double(rng() % 4)));
    std::vector<std::uint8_t> sent(data);
    for (auto& b : sent) b = rng() & 1;

    // Samples: each chip held per_chip samples, carrier offset, noise.
    std::vector<dsp::cf32> x(start + symbols * chips_per_symbol * per_chip + 64);
    std::normal_distribution<float> noise(0, 0.5f);  // 4 dB per sample, 28 dB per symbol
    for (std::size_t n = 0; n < x.size(); ++n) {
        const double re = noise(rng);  // two statements: argument order is unspecified
        std::complex<double> v(re, noise(rng));
        if (n >= start && n < start + symbols * chips_per_symbol * per_chip) {
            const std::size_t chip = (n - start) / per_chip, sym = chip / chips_per_symbol;
            const double value = sym < training ? 1 : (sent[sym - training] ? -1 : 1);
            v += std::complex<double>(chips[sym % sequences * chips_per_symbol + chip % chips_per_symbol]) * value *
                 std::polar(1.0, phase + frequency * double(n - start));
        }
        x[n] = dsp::cf32(v);
    }

    const ds::region regions[] = {{ds::region::kind::training, training}, {ds::region::kind::data, data}};
    ds::config c;
    c.chips = chips;
    c.sequence_count = sequences, c.chips_per_symbol = chips_per_symbol, c.samples_per_chip = per_chip;
    c.regions = {regions, 2};
    c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3;
    c.early_lag = -1, c.late_lag = 1;
    c.carrier_bandwidth = 0.01, c.timing_bandwidth = 0.005;  // per symbol
    c.timing_error_scale = 3;  // chip of 4 samples, early and late 1 sample away: 4 - 1
    auto plan = ds::plan::prepare(c);
    if (!plan) return std::printf("plan: %s\n", plan.message()), 1;
    auto ws = plan->make_workspace();

    std::vector<std::uint8_t> hard(plan->info().bits);
    ds::outputs out;
    out.hard = hard;
    // Where to start: from a search, say, with its errors.
    ds::state s;
    s.sample = std::int64_t(start), s.phase = phase - 0.2, s.frequency = frequency * 0.9;

    // First half of the samples, then the rest: the run continues where it stopped.
    const std::size_t half = x.size() / 2;
    auto r = plan->run(dsp::ring_view<dsp::cf32>(x.data(), half), s, out, {}, *ws);
    std::printf("first call: %zu symbols, %s\n", r.symbols, dsp::to_string(r.code));
    ds::outputs rest = out;
    rest.hard = {hard.data() + r.bits, hard.size() - r.bits};
    auto r2 = plan->run(dsp::ring_view<dsp::cf32>(x), r.final, rest, {}, *ws);
    std::printf("second call: %zu symbols, %s, SNR %.1f dB, phase lock %.3f\n", r2.symbols,
                dsp::to_string(r2.code), r2.snr_db, r2.phase_lock);

    std::size_t errors = 0;
    for (std::size_t i = 0; i < data; ++i) errors += hard[i] != sent[i];
    std::printf("%zu bit errors in %zu\n", errors, data);
    return r2.code == dsp::status::ok && errors == 0 ? 0 : 1;
}
