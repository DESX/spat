// The carrier loop as plan::run closes it, against its design bandwidth; and an
// independent correlator on long and extreme symbols.
#include <cstdio>
#include <random>
#include "dsp/despread.hpp"
using namespace dsp::despread; using cd = std::complex<double>;
int main() {
    std::mt19937 rng(3); std::normal_distribution<double> g;
    std::printf("carrier loop: noise bandwidth realised / designed (white phase noise 0.01 rad), overshoot of a 0.1 rad step\n");
    for (double zeta : {0.3, 0.5, 0.7071, 1.0}) for (double bt : {0.005, 0.02, 0.05, 0.1, 0.2, 0.3, 0.5}) {
        const std::size_t L = 16; std::vector<dsp::cf32> chips(L, {1, 0}); const std::size_t K = 40000;
        const std::vector<region> rg = {{region::kind::training, K}};
        config c; c.chips = chips, c.chips_per_symbol = L, c.regions = rg, c.carrier_bandwidth = bt, c.carrier_damping = zeta;
        auto p = *plan::prepare(c); auto ws = std::move(*p.make_workspace());
        double sum = 0; std::size_t cnt = 0; state s; std::vector<dsp::cf32> x(L);
        for (std::size_t k = 0; k < K; ++k) {
            const double n = 0.01 * g(rng); for (auto& v : x) v = dsp::cf32(std::polar(1.0, n));
            s.sample = 0; s = p.run(dsp::ring_view<dsp::cf32>(x), s, {}, {}, ws).final;
            const double mid = s.phase + s.frequency * double(L) / 2 - s.frequency / 2;
            if (k > 2000) sum += mid * mid, ++cnt;
        }
        for (auto& v : x) v = {1, 0};
        s = {}; s.phase = 0.1; double low = 0; int last = 0;
        for (int k = 0; k < 3000; ++k) { s.sample = 0; s = p.run(dsp::ring_view<dsp::cf32>(x), s, {}, {}, ws).final; low = std::min(low, s.phase); if (std::abs(s.phase) > 0.005) last = k; }
        // the design loop, for the same step
        const double th = bt / (zeta + 1 / (4 * zeta)), d = 1 + 2 * zeta * th + th * th, k1 = 4 * zeta * th / d, k2 = 4 * th * th / d;
        double e = 0.1, w = 0, lowd = 0; int lastd = 0; double hn = 0;
        for (int k = 0; k < 3000; ++k) { w -= k2 * e; e += w - k1 * e; lowd = std::min(lowd, e); if (std::abs(e) > 0.005) lastd = k; }
        double a = 0, b = 0; for (int k = 0; k < 20000; ++k) { const double n = k == 0; const double r = n - a; b += k2 * r; a += b + k1 * r; hn += a * a; }
        std::printf("  damping %.2f BT %.3f: 2BT realised %.4f design-loop %.4f nominal %.4f | overshoot %.0f%% design %.0f%% | settles %d design %d symbols\n", zeta, bt, sum / double(cnt) / 1e-4, hn, 2 * bt, -low * 1000, -lowd * 1000, last, lastd);
    }
    std::printf("correlator against a plain double sum, worst relative error\n");
    for (std::size_t L : {1ul, 7ul, 15ul, 17ul, 63ul, 65ul, 1000ul, 1ul << 20, (1ul << 22) + 5}) for (double amp : {1e-15, 1.0, 1e15}) for (double f : {0.0, 1e-3, -3.14159}) {
        std::vector<dsp::cf32> chips(L), x(L + 2);
        for (auto& v : chips) v = dsp::cf32(float(rng() & 1 ? 1 : -1), float(rng() & 1 ? 1 : -1));
        for (auto& v : x) v = dsp::cf32(float(amp * g(rng) * .1), float(amp * g(rng) * .1));
        for (std::size_t i = 0; i < L; ++i) x[i + 1] += dsp::cf32(cd(chips[i]) * std::polar(amp, 0.4 + f * double(i)));
        cd sum = 0; double en = 0; for (std::size_t i = 0; i < L; ++i) sum += cd(x[i + 1]) * std::conj(cd(chips[i])) * std::polar(1.0, -(0.4 + f * double(i))), en += std::norm(cd(chips[i]));
        sum /= en;
        for (auto be : {dsp::backend::simd128, dsp::backend::avx2}) {
            if (!dsp::available(be)) continue;
            const std::vector<region> rg = {{region::kind::training, 1}}; config c; c.simd = be; c.chips = chips, c.chips_per_symbol = L, c.regions = rg; c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3;
            auto p = *plan::prepare(c); auto ws = std::move(*p.make_workspace()); state s; s.sample = 1, s.phase = 0.4, s.frequency = f;
            std::vector<dsp::cf32> y(1); outputs o; o.symbols = y; const auto r = p.run(dsp::ring_view<dsp::cf32>(x), s, o, {}, ws);
            const double e = std::abs(cd(y[0]) - sum) / amp;
            if (!r || e > 3e-6) std::printf("  L %zu amp %g f %g %s: %s error %.2e\n", L, amp, f, to_string(be), to_string(r.code), e);
        }
    }
    std::printf("reported SNR, long runs, no phase error, carrier loop off\n");
    for (auto mod : {modulation::bpsk, modulation::qpsk}) for (double db : {-100., -5., 0., 3., 6., 10., 15., 20., 30.}) {
        const std::size_t K = 40000; std::vector<dsp::cf32> chips(4, {1, 0}), x(4 * K); const std::vector<region> rg = {{region::kind::data, K}};
        config c; c.chips = chips, c.chips_per_symbol = 4, c.regions = rg, c.carrier_bandwidth = 0, c.mod = mod;
        const double sd = std::sqrt(4 / std::pow(10, db / 10) / 2), a = db < -50 ? 0 : 1, noise = db < -50 ? 1 : sd;
        for (std::size_t k = 0; k < K; ++k) { cd v = rng() & 1 ? 1 : -1; if (mod == modulation::qpsk) v = cd(v.real(), rng() & 1 ? 1 : -1) / std::sqrt(2.); for (int i = 0; i < 4; ++i) { const double n1 = g(rng), n2 = g(rng); x[4 * k + i] = dsp::cf32(a * v + noise * cd(n1, n2)); } }
        auto p = *plan::prepare(c); auto ws = std::move(*p.make_workspace()); const auto r = p.run(dsp::ring_view<dsp::cf32>(x), {}, {}, {}, ws);
        std::printf("  %s true %6.1f dB: reported %.2f, lock %.2f\n", mod == modulation::bpsk ? "bpsk" : "qpsk", db, r.snr_db, r.phase_lock);
    }
}
