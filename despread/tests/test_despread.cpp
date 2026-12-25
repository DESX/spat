#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <thread>

#include "check.hpp"
#include "count_allocations.hpp"
#include "dsp/despread.hpp"
#include "kernels.hpp"
#include "loops.hpp"
#include "signal.hpp"

using namespace testing;
using namespace dsp::despread;
using dsp::backend;
using dsp::cf32;
using dsp::cs16;
using dsp::ring_view;
using dsp::status;

namespace {

std::vector<backend> backends() {
    std::vector<backend> out;
    for (backend b : {backend::reference, backend::simd128, backend::avx2})
        if (dsp::available(b)) out.push_back(b);
    return out;
}

/// A config, the storage it points to, and room for every output.
struct bench {
    config c;
    std::vector<region> regions;
    std::vector<cf32> code;
    std::vector<cf32> symbols, lag_values;
    std::vector<float> soft;
    std::vector<std::uint8_t> hard;
    std::vector<adjustment> moves;
    std::optional<plan> p;
    std::optional<workspace> ws;

    explicit bench(const signal& s) : code(s.code) {
        regions = {{region::kind::data, s.symbols}};
        c.sequence_count = s.sequences, c.chips_per_symbol = s.chips, c.samples_per_chip = s.per_chip;
        c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3;
        c.early_lag = -1, c.late_lag = 1;
        c.timing_error_scale = double(s.per_chip) - 1;  // slope of a triangular correlation
    }
    void prepare() {
        c.chips = code, c.regions = regions;
        auto made = plan::prepare(c);
        if (!made) std::printf("plan: %s\n", made.message()), std::abort();
        p = *made;
        ws.emplace(std::move(*p->make_workspace()));
        const plan_info& i = p->info();
        symbols.assign(i.symbols, {}), lag_values.assign(i.symbols * c.lag_count, {});
        soft.assign(i.bits, 0), hard.assign(i.bits, 9), moves.assign(64, {});
    }
    outputs out() {
        outputs o;
        o.symbols = symbols, o.lag_values = lag_values, o.soft = soft, o.hard = hard, o.adjustments = moves;
        return o;
    }
    template <class T>
    result run(const ring_view<T>& x, const state& s) { return p->run(x, s, out(), {}, *ws); }
    result run(const std::vector<cf32>& x, const state& s) { return run(ring_view<cf32>(x), s); }
    result run(const std::vector<cs16>& x, const state& s) { return run(ring_view<cs16>(x), s); }
};

state start_of(const signal& s, double phase_error = 0, double frequency_error = 0) {
    state st;
    st.sample = std::int64_t(std::lround(s.start));
    st.phase = s.phase + phase_error;
    st.frequency = s.frequency + frequency_error;
    return st;
}

signal bpsk_signal(std::mt19937& rng, std::size_t symbols = 400) {
    signal s;
    s.symbols = symbols;
    s.make_code(rng);
    for (std::size_t i = 0; i < symbols; ++i) s.data.push_back(rng() & 1 ? -1.0 : 1.0);
    return s;
}
int bit_errors(const signal& s, const std::vector<std::uint8_t>& hard) {
    int n = 0;
    for (std::size_t i = 0; i < hard.size(); ++i) n += hard[i] != (s.data[i].real() < 0);
    return n;
}

void test_kernels() {
    std::mt19937 rng(1);
    std::normal_distribution<float> g;
    for (std::size_t n : {1, 7, 16, 33, 64, 100, 256, 1000, 4099})
        for (std::size_t lags : {1, 2, 3, 5, 8}) {
            std::vector<cf32> x(n + 40);
            std::vector<float> rr(n), ri(n);
            for (auto& v : x) v = {g(rng), g(rng)};
            for (std::size_t i = 0; i < n; ++i) rr[i] = g(rng), ri[i] = g(rng);
            int list[8] = {0, -1, 1, 3, -3, 7, -20, 20};
            const double phase = double(g(rng)) * 2, step = double(g(rng)) * 0.2;
            for (backend b : backends()) {
                float re[8], im[8];
                select_kernels(b).correlate({reinterpret_cast<const float*>(x.data() + 20), rr.data(), ri.data(), n,
                                             list, lags, phase, step, re, im});
                for (std::size_t k = 0; k < lags; ++k) {
                    cd sum = 0;
                    double size = 0;
                    for (std::size_t i = 0; i < n; ++i) {
                        const cd v(x[std::size_t(20 + long(i) + list[k])]), r(rr[i], ri[i]);
                        sum += v * std::conj(r) * std::polar(1.0, -(phase + step * double(i)));
                        size += std::norm(v) * std::norm(r);
                    }
                    // Rounding errors add up like noise: relative to the rms sum.
                    CHECK(std::abs(sum - cd(re[k], im[k])) < 1e-5 * std::sqrt(size) + 1e-6, "%s n %zu lag %d: %g of %g",
                          to_string(b), n, list[k], std::abs(sum - cd(re[k], im[k])), std::sqrt(size));
                }
            }
        }
    std::vector<cs16> in(37);
    for (auto& v : in) v = {std::int16_t(rng()), std::int16_t(rng())};
    in[0] = {-32768, 32767};
    for (backend b : backends()) {
        std::vector<float> out(74);
        select_kernels(b).convert(in.data(), in.size(), out.data());
        for (std::size_t i = 0; i < in.size(); ++i) CHECK(out[2 * i] == in[i].re && out[2 * i + 1] == in[i].im);
    }
}

void test_loops() {
    // A loop of noise bandwidth B passes a share 2 B T of white input noise.
    std::mt19937 rng(2);
    std::normal_distribution<double> g;
    for (double bt : {0.005, 0.02, 0.05}) {
        const carrier_gains k = carrier_gains::design(bt, 0.7071);
        double phase = 0, frequency = 0, sum = 0;
        const int n = 400000;
        for (int i = 0; i < n; ++i) {
            const double e = g(rng) - phase;
            phase += frequency + k.phase * e;
            frequency += k.frequency * e;
            if (i >= 2000) sum += phase * phase;
        }
        CHECK(std::abs(sum / (n - 2000) / (2 * bt) - 1) < 0.15, "carrier %.3f: %.3f", bt, sum / (n - 2000) / (2 * bt));
        double delay = 0;
        sum = 0;
        for (int i = 0; i < n; ++i) delay += timing_gain(bt) * (g(rng) - delay), sum += delay * delay;
        CHECK(std::abs(sum / n / (2 * bt) - 1) < 0.1, "timing %.3f: %.3f", bt, sum / n / (2 * bt));
    }
    CHECK(carrier_gains::design(0, 0.7).phase == 0 && timing_gain(0) == 0);
    // Adjustment: threshold, debounce, and a reset when the excursion ends or flips.
    std::int32_t pending = 0;
    const auto step = [&](double d) { return decide_adjustment(d, 0.6, 3, pending); };
    CHECK(step(0.7) == 0 && step(0.7) == 0 && step(0.7) == 1 && pending == 0);
    CHECK(step(0.7) == 0 && step(0.5) == 0 && step(0.7) == 0 && step(0.7) == 0 && step(0.7) == 1);
    CHECK(step(-0.7) == 0 && step(-0.7) == 0 && step(0.7) == 0 && step(-0.7) == 0 && step(-0.7) == 0 && step(-0.7) == -1);
    CHECK(step(0.6) == 0 && pending == 0);
}

void test_noiseless() {
    std::mt19937 rng(3);
    for (auto mod : {modulation::bpsk, modulation::qpsk}) {
        signal s = bpsk_signal(rng);
        s.frequency = 0.0003;
        if (mod == modulation::qpsk)
            for (cd& d : s.data) d = std::polar(1.0, pi / 4 + pi / 2 * double(rng() % 4));
        const auto x = s.render(rng);
        for (backend b : backends())
            for (auto pol : {polarity::positive_is_zero, polarity::positive_is_one}) {
                bench t(s);
                t.c.mod = mod, t.c.simd = b, t.c.soft_polarity = pol, t.c.soft_scale = 0.5f;
                t.c.carrier_bandwidth = 0;
                t.prepare();
                const result r = t.run(x, start_of(s));
                CHECK(r.code == status::ok && r.symbols == s.symbols && r.bits == t.p->info().bits);
                CHECK(std::abs(r.amplitude / 1000 - 1) < 1e-4 && r.phase_lock > 0.9999 && r.snr_db > 60, "%g %g %g",
                      double(r.amplitude), double(r.phase_lock), double(r.snr_db));
                const std::size_t per = mod == modulation::qpsk ? 2 : 1;
                for (std::size_t k = 0; k < s.symbols; ++k) {
                    CHECK(std::abs(cd(t.symbols[k]) - s.data[k] * 1000.0) < 0.5);
                    for (std::size_t q = 0; q < per; ++q) {
                        const double v = q ? s.data[k].imag() : s.data[k].real();
                        const double sign = pol == polarity::positive_is_zero ? 1 : -1;
                        CHECK(std::abs(t.soft[k * per + q] - 500 * sign * v) < 0.5);
                        CHECK(t.hard[k * per + q] == (v < 0));  // the bit does not depend on soft polarity
                    }
                }
                CHECK(std::abs(t.lag_values[0]) < std::abs(t.lag_values[1]));
                CHECK(r.final.sample == 20 + 400 * 256 && r.final.symbol == 400);
            }
    }
}

/// Every backend gives the same statuses, bits and adjustments, and values within
/// 1e-4 of the amplitude, with both loops running on a noisy signal.
void test_backends() {
    std::mt19937 rng(4);
    signal s = bpsk_signal(rng, 1500);
    s.frequency = 0.0008, s.noise = 4000, s.drift = 3e-5;
    const auto x = s.render(rng);
    const auto xi = to_int16(x);
    std::vector<cf32> back;  // the int16 samples as float, for an exact comparison
    for (const cs16& v : xi) back.push_back(cf32(v.re, v.im));
    const auto make = [&](backend b) {
        bench t(s);
        t.c.simd = b, t.c.timing_bandwidth = 0.02;
        t.prepare();
        return t;
    };
    bench ref = make(backend::reference);
    const result want = ref.run(back, start_of(s, 0.3, 1e-5));
    CHECK(want.code == status::ok && want.adjustments >= 8, "%zu", want.adjustments);
    for (backend b : backends())
        for (bool as_int : {false, true}) {
            bench t = make(b);
            const result r = as_int ? t.run(xi, start_of(s, 0.3, 1e-5)) : t.run(back, start_of(s, 0.3, 1e-5));
            CHECK(r.code == want.code && r.symbols == want.symbols && r.adjustments == want.adjustments);
            CHECK(t.hard == ref.hard, "%s", to_string(b));
            for (std::size_t i = 0; i < want.adjustments; ++i)
                CHECK(t.moves[i].symbol == ref.moves[i].symbol && t.moves[i].samples == ref.moves[i].samples);
            double worst = 0;
            for (std::size_t i = 0; i < t.soft.size(); ++i) worst = std::max(worst, double(std::abs(t.soft[i] - ref.soft[i])));
            CHECK(worst < 1e-4 * s.amplitude, "%s soft differs by %g", to_string(b), worst);
            CHECK(std::abs(r.final.phase - want.final.phase) < 1e-4 && std::abs(r.snr_db - want.snr_db) < 1e-3);
            CHECK(r.final.sample == want.final.sample);
        }
}

template <class T>
void wrap_case(const signal& s, const std::vector<T>& x, T poison) {
    bench flat(s), split(s);
    flat.c.timing_bandwidth = split.c.timing_bandwidth = 0.02;
    flat.prepare(), split.prepare();
    const result want = flat.run(x, start_of(s));
    CHECK(want.code == status::ok);
    const std::size_t capacity = x.size() + 100;
    for (std::size_t at : {0, 1, 19, 20, 21, 150, 275, 276, 277, 2000, int(x.size()) - 1, int(x.size())}) {
        std::vector<T> ring(capacity, poison);
        const std::size_t start = (capacity - at) % capacity;
        for (std::size_t i = 0; i < x.size(); ++i) ring[(start + i) % capacity] = x[i];
        const result r = split.run(ring_view<T>::from_ring(ring.data(), capacity, start, x.size()), start_of(s));
        CHECK(r.code == want.code && split.soft == flat.soft && split.hard == flat.hard && r.final.phase == want.final.phase,
              "split at %zu", at);
    }
}
void test_wrap() {
    std::mt19937 rng(5);
    signal s = bpsk_signal(rng, 60);
    s.noise = 2000, s.tail = 1;
    const auto x = s.render(rng);
    const float nan = std::numeric_limits<float>::quiet_NaN();
    wrap_case<cf32>(s, x, cf32(nan, nan));
    wrap_case<cs16>(s, to_int16(x), {32767, -32768});
}

/// The carrier loop as run() closes it, against the design loop, for a phase step on
/// clean training symbols: same overshoot and settling time, also at wide bandwidth
/// and low damping, where advancing the phase with the old frequency alone settled in
/// 69 symbols instead of 11.
void test_loop_step() {
    const std::size_t L = 16;
    const std::vector<cf32> chips(L, {1, 0});
    const std::vector<region> rg = {{region::kind::training, 40000}};  // state.symbol counts on
    std::vector<cf32> x(L, {1, 0});
    for (double zeta : {0.3, 0.7071})
        for (double bt : {0.05, 0.2, 0.5}) {
            config c;
            c.chips = chips, c.chips_per_symbol = L, c.regions = rg, c.carrier_bandwidth = bt, c.carrier_damping = zeta;
            auto made = plan::prepare(c);
            CHECK(bool(made), "damping %.2f BT %.2f: %s", zeta, bt, made.message());
            if (!made) continue;
            auto p = *made;
            auto ws = std::move(*p.make_workspace());
            state s;
            s.phase = 0.1;
            double low = 0;
            int last = 0;
            for (int k = 0; k < 3000; ++k) {
                s.sample = 0;
                s = p.run(dsp::ring_view<cf32>(x), s, {}, {}, ws).final;
                // Where the next error is measured: mid-symbol.
                const double mid = s.phase + s.frequency * (double(L) / 2 - 0.5);
                low = std::min(low, mid);
                if (std::abs(mid) > 0.005) last = k;
            }
            // The design loop: e is the phase error, w the frequency, per symbol.
            const double th = bt / (zeta + 1 / (4 * zeta)), d = 1 + 2 * zeta * th + th * th;
            const double k1 = 4 * zeta * th / d, k2 = 4 * th * th / d;
            double e = 0.1, w = 0, low_design = 0;
            int last_design = 0;
            for (int k = 0; k < 3000; ++k) {
                w -= k2 * e, e += w - k1 * e;
                low_design = std::min(low_design, e);
                if (std::abs(e) > 0.005) last_design = k;
            }
            CHECK(std::abs(low - low_design) < 0.01 && std::abs(last - last_design) <= 3,
                  "damping %.2f BT %.2f: overshoot %.1f%% (design %.1f%%), settles in %d (design %d)", zeta, bt,
                  -1000 * low, -1000 * low_design, last, last_design);
        }
}

/// timing_error_scale = 0 derives the early-late gain from the chips: with chips held
/// two samples and lags one sample away, (1 + rho) / (1 - rho) for the code's cyclic
/// correlation rho one chip away; held p samples, lags d away, p - d for a code with
/// no correlation there.
void test_detector_gain() {
    std::mt19937 rng(17);
    for (int trial = 0; trial < 20; ++trial) {
        const std::size_t L = 31;
        std::vector<cf32> chips(L);
        for (auto& v : chips) v = cf32(rng() & 1 ? 1.f : -1.f, 0);
        double rho = 0;
        for (std::size_t i = 0; i < L; ++i) rho += double(chips[i].real()) * chips[(i + 1) % L].real();
        rho /= double(L);
        const std::vector<region> rg = {{region::kind::data, 10}};
        config c;
        c.chips = chips, c.chips_per_symbol = L, c.samples_per_chip = 2, c.regions = rg;
        c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3, c.early_lag = -1, c.late_lag = 1;
        c.timing_bandwidth = 0.01;
        auto p = plan::prepare(c);
        CHECK(bool(p));
        if (!p) continue;
        const double want = std::clamp((1 + rho) / (1 - rho), 0.5, 2.0);
        CHECK(std::abs(p->info().timing_error_scale - want) < 1e-9, "rho %.3f: %.4f, want %.4f", rho,
              p->info().timing_error_scale, want);
    }
    // An alternating code is uncorrelated two chips away; held 4 samples, lags 1 and 2.
    std::vector<cf32> chips(64);
    for (std::size_t i = 0; i < chips.size(); ++i) chips[i] = cf32(i / 2 % 2 ? 1.f : -1.f, 0);
    const std::vector<region> rg = {{region::kind::data, 10}};
    for (int d : {1, 2}) {
        config c;
        c.chips = chips, c.chips_per_symbol = 64, c.samples_per_chip = 4, c.regions = rg;
        c.lags[0] = -d, c.lags[1] = 0, c.lags[2] = d, c.lag_count = 3, c.early_lag = -d, c.late_lag = d;
        c.timing_bandwidth = 0.01;
        double rho = 0;  // one chip away, for the check of the formula below
        for (std::size_t i = 0; i < 64; ++i) rho += double(chips[i].real()) * chips[(i + 1) % 64].real();
        rho /= 64;
        // R(k) for k <= 4 samples: (1 - k / 4) + (k / 4) rho.
        const auto R = [&](int k) { return (1 - k / 4.0) + k / 4.0 * rho; };
        const double want = std::clamp(2 * R(d) / (R(d - 1) - R(d + 1)), 0.5, 2.0);
        const auto p = plan::prepare(c);
        CHECK(p && std::abs(p->info().timing_error_scale - want) < 1e-9, "d %d: %.4f, want %.4f", d,
              p ? p->info().timing_error_scale : 0., want);
    }
    // An explicit scale is used as given.
    config c;
    c.chips = chips, c.chips_per_symbol = 64, c.samples_per_chip = 4, c.regions = rg;
    c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3, c.early_lag = -1, c.late_lag = 1;
    c.timing_bandwidth = 0.01, c.timing_error_scale = 3;
    CHECK(plan::prepare(c)->info().timing_error_scale == 3);
}

void test_carrier() {
    std::mt19937 rng(6);
    for (auto mod : {modulation::bpsk, modulation::qpsk}) {
        signal s = bpsk_signal(rng, 2000);
        if (mod == modulation::qpsk)
            for (cd& d : s.data) d = std::polar(1.0, pi / 4 + pi / 2 * double(rng() % 4));
        s.frequency = 0.004, s.noise = 1500;
        const auto x = s.render(rng);
        bench t(s);
        t.c.mod = mod, t.c.carrier_bandwidth = 0.03;
        t.prepare();
        // Off by 0.4 rad and 0.05 rad per symbol: the loop must remove both.
        const result r = t.run(x, start_of(s, 0.4, 0.05 / 256));
        // phase_lock is the mean of cos(M e) on data, M = 2 or 4: residual phase noise
        // costs it M^2 times as much as it costs cos(e).
        CHECK(r.code == status::ok && r.phase_lock > 0.9, "lock %.3f", double(r.phase_lock));
        CHECK(std::abs(r.final.frequency - s.frequency) < 0.01 / 256, "%g", (r.final.frequency - s.frequency) * 256);
        const double want = s.phase + s.frequency * (double(r.final.sample) - s.start);
        CHECK(std::abs(std::remainder(r.final.phase - want, 2 * pi)) < 0.15);
        // With the loop off the same errors stay.
        t.c.carrier_bandwidth = 0;
        t.prepare();
        const double unlocked = t.run(x, start_of(s, 0.4, 0.05 / 256)).phase_lock;
        CHECK(unlocked < 0.5, "unlocked %.3f", unlocked);
    }
}

void test_timing() {
    std::mt19937 rng(7);
    for (double drift : {4e-5, -4e-5, 0.0}) {
        signal s = bpsk_signal(rng, 2000);
        s.drift = drift, s.noise = 3000, s.tail = 200;
        const auto x = s.render(rng);
        bench t(s);
        t.c.timing_bandwidth = 0.02;
        t.prepare();
        const result r = t.run(x, start_of(s));
        const double total = drift * 2000 * 256;  // about 20 samples
        long sum = 0;
        for (std::size_t i = 0; i < r.adjustments; ++i) {
            sum += t.moves[i].samples;
            CHECK(i == 0 || t.moves[i].symbol > t.moves[i - 1].symbol);
        }
        CHECK(r.code == status::ok && std::abs(double(sum) - total) <= 1.0, "moved %ld want %.1f", sum, total);
        CHECK(std::abs(double(sum) + r.final.delay - total) < 0.4, "%.2f", double(sum) + r.final.delay - total);
        CHECK(drift != 0 || r.adjustments == 0, "%zu idle moves", r.adjustments);
        CHECK(r.final.sample == 20 + 2000 * 256 + sum);
        CHECK(bit_errors(s, t.hard) == 0);
        // Start two samples off: the loop walks back.
        if (drift == 0) {
            state off = start_of(s);
            off.sample += 2;
            const result q = t.run(x, off);
            CHECK(q.final.sample == 20 + 2000 * 256 && bit_errors(s, t.hard) < 3, "%lld", (long long)q.final.sample);
        }
        // History shorter than the number of moves: the first ones, and the true count.
        if (drift > 0) {
            outputs o = t.out();
            const auto all = t.moves;
            o.adjustments.size = 3;
            t.moves.assign(64, {});
            const result q = t.p->run(ring_view<cf32>(x), start_of(s), o, {}, *t.ws);
            CHECK(q.adjustments == r.adjustments && t.moves[2].symbol == all[2].symbol && t.moves[3].samples == 0);
        }
    }
}

/// A weak signal (3 dB per symbol) a third of a sample late. Without noise both read it
/// as their geometry gives (the samples here average the chips: noncoherent 0.22,
/// coherent 0.36, the prompt itself 8 % down); at 3 dB per symbol the noncoherent
/// detector is compressed by the noise in |L| and |E|, the coherent one only by its 2 %
/// of wrong decisions.
void test_coherent_timing() {
    std::mt19937 rng(29);
    double read[2] = {};
    for (int coherent = 0; coherent < 2; ++coherent) {
        double sum = 0;
        int count = 0;
        for (int trial = 0; trial < 6; ++trial) {
            signal s = bpsk_signal(rng, 3000);
            s.start = 20.33;
            s.noise = s.amplitude * std::sqrt(256.0 / 2);  // symbol SNR 3 dB
            const auto x = s.render(rng);
            bench t(s);
            t.c.timing_bandwidth = 0.005, t.c.timing_error_scale = 0;
            t.c.adjust_threshold = 2;  // keep the pointer where it is: measure only
            // One symbol's measurement has about a sample of noise here: a clamp of 1 would
            // clip it unevenly and bias the mean to 0.2.
            t.c.timing_error_clamp = 5;
            if (coherent) t.c.detector = timing_detector::coherent;
            t.prepare();
            const result r = t.run(x, start_of(s));
            CHECK(r.code == status::ok);
            sum += r.final.delay, ++count;
        }
        read[coherent] = sum / count;
    }
    std::printf("  0.33 samples late at 3 dB per symbol: noncoherent reads %.3f, coherent %.3f\n", read[0], read[1]);
    CHECK(read[1] > 0.30 && read[1] < 0.38 && read[0] < 0.6 * read[1], "%.3f %.3f", read[0], read[1]);
}

/// state::delay_rate: with the timing loop off it alone follows a drifting code; with
/// the loop on it removes the loop's lag behind the ramp.
void test_aiding() {
    std::mt19937 rng(31);
    const double drift = 4e-5, per_symbol = drift * 256, total = drift * 2000 * 256;
    double lag[2] = {}, alone = 0;
    const int renders = 8;
    for (int k = 0; k < renders; ++k) {
        signal s = bpsk_signal(rng, 2000);
        s.drift = drift, s.noise = 3000, s.tail = 200;
        const auto x = s.render(rng);
        for (int loop = 0; loop < 2; ++loop)
            for (int aided = 0; aided < 2; ++aided) {
                if (!loop && !aided) continue;
                bench t(s);
                t.c.timing_bandwidth = loop ? 0.02 : 0;
                t.prepare();
                state st = start_of(s);
                if (aided) st.delay_rate = drift;
                const result r = t.run(x, st);
                long sum = 0;
                for (std::size_t i = 0; i < r.adjustments; ++i) sum += t.moves[i].samples;
                // With aiding the final delay is already the next symbol's prediction.
                const double error = double(sum) + r.final.delay - total - (aided ? per_symbol : 0);
                CHECK(r.code == status::ok && bit_errors(s, t.hard) == 0 && r.final.delay_rate == (aided ? drift : 0),
                      "loop %d aided %d", loop, aided);
                (loop ? lag[aided] : alone) += error / renders;
            }
    }
    std::printf("  ramp of %.4f samples per symbol: loop lags %.3f, with aiding %.3f, aiding alone %.3f\n", per_symbol,
                lag[0], lag[1], alone);
    CHECK(std::abs(alone) < 0.03 && std::abs(lag[1]) < 0.03 && std::abs(lag[0]) > 3 * std::abs(lag[1]), "%.3f %.3f %.3f",
          lag[0], lag[1], alone);
}

void test_regions() {
    std::mt19937 rng(8);
    signal s = bpsk_signal(rng, 300);
    for (std::size_t i = 0; i < 300; ++i)
        if (i < 50 || (i >= 150 && i < 170)) s.data[i] = 1;
    s.noise = 500;
    const auto x = s.render(rng);
    bench t(s);
    t.regions = {{region::kind::training, 50}, {region::kind::data, 100}, {region::kind::training, 20},
                 {region::kind::data, 0}, {region::kind::data, 130}};
    t.c.carrier_bandwidth = 0.05;
    t.prepare();
    CHECK(t.p->info().symbols == 300 && t.p->info().bits == 230);
    // Half a turn off: only the training region can tell, and it corrects the sign.
    const result r = t.run(x, start_of(s, 3.0));
    CHECK(r.code == status::ok && r.bits == 230);
    int errors = 0;
    for (std::size_t i = 0; i < 230; ++i) errors += t.hard[i] != (s.data[i < 100 ? 50 + i : 70 + i].real() < 0);
    CHECK(errors == 0, "%d", errors);
}

/// Cutting a run anywhere and continuing gives exactly the uncut result.
void test_resume() {
    std::mt19937 rng(9);
    signal s = bpsk_signal(rng, 500);
    for (std::size_t i = 0; i < 40; ++i) s.data[i] = 1;
    s.noise = 3000, s.drift = 5e-5, s.frequency = 0.001;
    const auto x = s.render(rng);
    bench t(s), u(s);
    for (bench* b : {&t, &u}) {
        b->regions = {{region::kind::training, 40}, {region::kind::data, 460}};
        b->c.timing_bandwidth = 0.02;
        b->prepare();
    }
    const result whole = t.run(x, start_of(s, 0.2));
    CHECK(whole.code == status::ok);
    for (std::size_t cut : {100, 5000, 10260, 64000}) {
        const result a = u.run(ring_view<cf32>(x.data(), cut), start_of(s, 0.2));
        CHECK(a.code == status::insufficient_input && a.symbols < 500 && a.final.symbol == a.symbols);
        auto soft = u.soft;
        soft.resize(a.bits);
        // Continue on a view that starts later, as a ring buffer would supply it.
        state next = a.final;
        const std::int64_t base = std::max<std::int64_t>(0, next.sample - 1);
        next.sample -= base;
        const result b = u.run(ring_view<cf32>(x).subview(std::size_t(base), x.size() - std::size_t(base)), next);
        CHECK(b.code == status::ok && a.symbols + b.symbols == 500 && a.bits + b.bits == 460);
        soft.insert(soft.end(), u.soft.begin(), u.soft.begin() + long(b.bits));
        CHECK(soft == t.soft, "cut at %zu", cut);
        CHECK(b.final.phase == whole.final.phase && b.final.sample + base == whole.final.sample &&
              a.adjustments + b.adjustments == whole.adjustments);
    }
}

void test_quality() {
    std::mt19937 rng(10);
    for (double snr : {4.0, 10.0}) {
        signal s = bpsk_signal(rng, 6000);
        s.chips = 16, s.per_chip = 2;
        s.make_code(rng);
        s.noise = s.amplitude * std::sqrt(32 / std::pow(10, snr / 10));
        const auto x = s.render(rng);
        bench t(s);
        t.c.carrier_bandwidth = 0.005;
        t.prepare();
        const result r = t.run(x, start_of(s));
        const double errors = bit_errors(s, t.hard), expected = 6000 * 0.5 * std::erfc(std::sqrt(std::pow(10, snr / 10)));
        CHECK(std::abs(errors - expected) < 4 * std::sqrt(expected + 1) + 1, "snr %g: %g errors, expected %.1f", snr, errors, expected);
        if (snr >= 10) {  // below that, decision errors bias any decision-directed estimate
            CHECK(std::abs(r.snr_db - snr) < 0.3, "%.2f", double(r.snr_db));
            CHECK(std::abs(r.noise_variance * 32 / (s.noise * s.noise) - 1) < 0.06);
        }
    }
}

void test_arguments() {
    std::mt19937 rng(11);
    signal s = bpsk_signal(rng, 10);
    const auto x = s.render(rng);
    const auto code = [&](auto&& change) {
        bench t(s);
        t.c.chips = t.code, t.c.regions = t.regions;
        change(t.c);
        return plan::prepare(t.c).code();
    };
    const auto bad = status::invalid_argument;
    CHECK(code([](auto&) {}) == status::ok);
    CHECK(code([](auto& c) { c.chips.size -= 1; }) == bad);
    std::vector<cf32> longer = s.code;
    longer.push_back(cf32(1, 0));
    CHECK(code([&](auto& c) { c.chips = longer; }) == bad);
    CHECK(code([](auto& c) { c.samples_per_chip = 0; }) == bad);
    CHECK(code([](auto& c) { c.chips_per_symbol = 0; }) == bad);
    CHECK(code([](auto& c) { c.regions = {}; }) == bad);
    CHECK(code([](auto& c) { c.lags[1] = 2; }) == bad);  // no prompt
    CHECK(code([](auto& c) { c.lag_count = 9; }) == bad);
    CHECK(code([](auto& c) { c.lags[0] = -100000; }) == bad);
    CHECK(code([](auto& c) { c.timing_bandwidth = 0.1, c.early_lag = -3; }) == bad);
    CHECK(code([](auto& c) { c.carrier_bandwidth = std::nan(""); }) == bad);
    CHECK(code([](auto& c) { c.carrier_bandwidth = -1; }) == bad);
    CHECK(code([](auto& c) { c.adjust_threshold = 0.5; }) == bad);
    CHECK(code([](auto& c) { c.adjust_debounce = 0; }) == bad);
    CHECK(code([](auto& c) { c.soft_scale = 0; }) == bad);
    CHECK(code([](auto& c) { c.limit.max_bytes = 100; }) == status::memory_limit);
    std::vector<cf32> broken = s.code;
    broken[5] = cf32(INFINITY, 0);
    CHECK(code([&](auto& c) { c.chips = broken; }) == status::non_finite_input);
    std::vector<cf32> silent(s.code.size());
    CHECK(code([&](auto& c) { c.chips = silent; }) == bad);

    bench t(s);
    t.prepare();
    CHECK(t.run(x, start_of(s)).code == status::ok);
    CHECK(t.run(std::vector<cf32>(), state{}).code == status::insufficient_input);
    state st = start_of(s);
    st.sample = 0;  // the early lag would read before the view
    CHECK(t.run(x, st).code == status::insufficient_input);
    st = start_of(s), st.phase = std::nan("");
    CHECK(t.run(x, st).code == bad);
    st = start_of(s), st.symbol = 11;
    CHECK(t.run(x, st).code == bad);
    st = start_of(s), st.symbol = 10;  // nothing left to do
    CHECK(t.run(x, st).code == status::ok && t.run(x, st).symbols == 0);
    outputs o = t.out();
    o.soft.size = 9;
    CHECK(t.p->run(ring_view<cf32>(x), start_of(s), o, {}, *t.ws).code == bad);
    CHECK(t.p->run(ring_view<cf32>(x), start_of(s), {}, {}, *t.ws).code == status::ok);  // outputs are optional
    bench other(s);
    other.prepare();
    CHECK(t.p->run(ring_view<cf32>(x), start_of(s), {}, {}, *other.ws).code == bad);
    dsp::limits small;
    small.max_bytes = 100;
    CHECK(t.p->make_workspace(small).code() == status::memory_limit);

    // A bad sample stops the run at its symbol; one just past the last does not matter.
    for (backend b : backends()) {
        t.c.simd = b, t.c.lag_count = 1, t.c.lags[0] = 0, t.c.samples_per_chip = 1;
        signal odd = s;
        odd.per_chip = 1, odd.chips = 63;
        odd.make_code(rng);
        auto y = odd.render(rng);
        bench q(odd);
        q.c = t.c, q.c.chips_per_symbol = 63;
        q.prepare();
        y[20 + 63 * 10] = cf32(NAN, NAN);
        CHECK(q.run(y, start_of(odd)).code == status::ok, "%s", to_string(b));
        y[20 + 63 * 4 + 62] = cf32(INFINITY, 0);
        const result r = q.run(y, start_of(odd));
        CHECK(r.code == status::non_finite_input && r.symbols == 4, "%s %zu", to_string(b), r.symbols);
        y[20 + 63 * 4 + 62] = cf32(0, NAN);  // the imaginary part alone
        const result i = q.run(y, start_of(odd));
        CHECK(i.code == status::non_finite_input && i.symbols == 4, "%s imaginary %zu", to_string(b), i.symbols);
    }
}

void test_control() {
    std::mt19937 rng(12);
    signal s = bpsk_signal(rng, 20000);
    const auto x = s.render(rng);
    bench t(s);
    t.c.simd = backend::reference;  // slow enough to interrupt
    t.prepare();
    auto r = t.p->run(ring_view<cf32>(x), start_of(s), t.out(), dsp::run_control::within(std::chrono::seconds(-1)), *t.ws);
    CHECK(r.code == status::deadline_expired && r.symbols == 0);
    r = t.p->run(ring_view<cf32>(x), start_of(s), t.out(), dsp::run_control::within(std::chrono::milliseconds(3)), *t.ws);
    CHECK(r.code == status::deadline_expired && r.symbols > 0 && r.symbols < 20000 && r.stats.execute_us < 30e3, "%zu in %.0f us",
          r.symbols, r.stats.execute_us);
    CHECK(r.final.symbol == r.symbols);
    std::atomic<bool> cancel{true};
    dsp::run_control c;
    c.cancel = &cancel;
    CHECK(t.p->run(ring_view<cf32>(x), start_of(s), t.out(), c, *t.ws).code == status::cancelled);
}

void test_allocation() {
    std::mt19937 rng(13);
    signal s = bpsk_signal(rng, 50);
    const auto x = s.render(rng);
    const auto xi = to_int16(x);
    for (backend b : backends()) {
        bench t(s);
        t.c.simd = b, t.c.timing_bandwidth = 0.02;
        t.prepare();
        const long before = allocations;
        t.run(x, start_of(s));
        t.run(xi, start_of(s));
        t.run(ring_view<cs16>::from_ring(xi.data(), xi.size(), 300, 5000), state{});
        CHECK(allocations == before, "%s: %ld", to_string(b), allocations - before);
    }
}

void test_concurrency() {
    std::mt19937 rng(14);
    signal s = bpsk_signal(rng, 200);
    s.noise = 3000;
    const auto x = s.render(rng);
    bench t(s);
    t.prepare();
    t.run(x, start_of(s));
    int good[4] = {};
    std::vector<std::thread> pool;
    for (int i = 0; i < 4; ++i)
        pool.emplace_back([&, i] {
            auto ws = t.p->make_workspace();
            std::vector<float> soft(200);
            outputs o;
            o.soft = soft;
            for (int k = 0; k < 20; ++k) {
                t.p->run(ring_view<cf32>(x), start_of(s), o, {}, *ws);
                good[i] += soft == t.soft;
            }
        });
    for (auto& p : pool) p.join();
    for (int g : good) CHECK(g == 20);
}

}  // namespace

int main(int argc, char** argv) {
    return run_cases(argc, argv, {{"kernels", test_kernels}, {"loops", test_loops}, {"noiseless", test_noiseless},
        {"backends", test_backends}, {"wrap", test_wrap}, {"carrier", test_carrier}, {"loop_step", test_loop_step}, {"detector_gain", test_detector_gain}, {"coherent_timing", test_coherent_timing}, {"aiding", test_aiding}, {"timing", test_timing},
        {"regions", test_regions}, {"resume", test_resume}, {"quality", test_quality}, {"arguments", test_arguments},
        {"control", test_control}, {"allocation", test_allocation}, {"concurrency", test_concurrency}});
}
