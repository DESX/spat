#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <thread>

#include "check.hpp"
#include "count_allocations.hpp"
#include "dsp/caf.hpp"
#include "kernels.hpp"
#include "reference.hpp"
#include "support.hpp"

using namespace testing;
using dsp::backend;
using dsp::cbuf_view;
using dsp::cf32;
using dsp::cs16;
using dsp::status;
using namespace dsp::caf;

namespace {

const method fast_methods[] = {method::direct_int16, method::direct_float32, method::spectral};

/// A prepared search with one call for everything the tests vary.
struct searcher {
    reference ref;
    plan p;
    workspace ws;

    template <class T>
    search_result operator()(dsp::ring_view<T> x, const search_request& r) { return p.search(x, r, ws); }
    search_result operator()(const std::vector<cs16>& x, const search_request& r) {
        return p.search(cbuf_view(x), r, ws);
    }
};
searcher make(const std::vector<cs16>& wave, double fs, const plan_config& c, std::size_t n = 0) {
    reference_config rc;
    rc.sample_rate_hz = fs, rc.integration_length = n;
    auto ref = reference::prepare(cbuf_view(wave), rc);
    if (!ref) std::printf("reference: %s\n", ref.message()), std::abort();
    auto p = plan::prepare(*ref, c);
    if (!p) std::printf("plan: %s\n", p.message()), std::abort();
    auto ws = p->make_workspace();
    if (!ws) std::printf("workspace: %s\n", ws.message()), std::abort();
    return {*ref, *p, std::move(*ws)};
}
plan_config config(method m, double freq_center, double freq_span, int threads = 1) {
    plan_config c;
    c.how = m, c.freq_center_hz = freq_center, c.freq_span_hz = freq_span, c.threads = threads;
    return c;
}
search_request request(double center, double span) {
    search_request r;
    r.time_center = center, r.time_span = span;
    return r;
}

const char* name(method m) { return to_string(m); }
double uniform(std::mt19937& rng, double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}
double db(double ratio) { return 10 * std::log10(ratio); }

struct waveform_case {
    const char* label;
    std::size_t n;
    waveform w;
    double tstep;    // brute-force time step
    double snr_tol;  // dB, against brute force that knows the true noise power
    double place_tol;  // peak position against brute force, in reported sigmas
};
std::vector<waveform_case> waveforms() {
    return {{"shaped, 4 samples/symbol", 1024, shaped_symbols(1024, 4, 1), 1, 1.0, 1},
            {"shaped, 16 samples/symbol", 2000, shaped_symbols(2000, 16, 2), 4, 1.0, 1},
            {"full band", 512, full_band(512, 3), 0.5, 1.0, 1},
            // A sweep's noise cells are correlated along its ridge, so this small window
            // holds few independent ones to measure the noise with. Its peak is the top of
            // a long, nearly flat ridge, and the two models treat the hard ends differently.
            {"sweep", 1500, sweep(1500, 0.2), 1, 1.25, 2.5}};
}

std::vector<backend> backends() {
    std::vector<backend> out;
    for (backend b : {backend::reference, backend::simd128, backend::avx2})
        if (available(b)) out.push_back(b);
    return out;
}

/// The integer kernel must equal exact 64-bit arithmetic, including for the
/// samples that push every accumulator as far as it can go.
void test_int_kernel() {
    std::mt19937 rng(7);
    for (int kind = 0; kind < 6; ++kind)
        for (std::size_t n : {8, 64, 72, 256, 512, 1000}) {
            std::vector<std::complex<float>> r(n);
            for (std::size_t i = 0; i < n; ++i) {
                const float s = kind % 2 ? 32767.f : float(int(rng() % 65536) - 32768);
                const float t = kind % 2 ? -32768.f : float(int(rng() % 65536) - 32768);
                r[i] = {s, t};
                if (kind >= 4 && i % 97) r[i] = {0.f, 0.f};  // isolated full-scale samples
            }
            ref_table ref;
            ref.build_i16(r.data(), n);
            const std::size_t pad = round_up(n, kernel_step);
            // Four-delay kernel: the five patterns side by side, one delay per pattern
            // (hop = pad), and random samples at small hops.
            std::vector<std::int16_t> all;
            for (int part = 0; part < 5; ++part) {
                std::vector<std::int16_t> x(2 * pad);
                for (std::size_t i = 0; i < x.size(); ++i) {
                    const std::int16_t a = ref.ia[i], b = ref.ib[i];
                    const std::int16_t lo = std::numeric_limits<std::int16_t>::min(), hi = 32767;
                    if (part == 0) x[i] = std::int16_t(int(rng() % 65536) - 32768);
                    if (part == 1) x[i] = a > 0 ? lo : hi;   // real part to its negative limit
                    if (part == 2) x[i] = a > 0 ? hi : lo;   // and its positive limit
                    if (part == 3) x[i] = b > 0 ? lo : hi;
                    if (part == 4) x[i] = lo;
                }
                std::int64_t re = 0, im = 0;
                for (std::size_t i = 0; i < x.size(); ++i)
                    re += std::int64_t(x[i]) * ref.ia[i], im += std::int64_t(x[i]) * ref.ib[i];
                for (backend b : backends()) {
                    const auto p = select_kernels(b).dot_i16(x.data(), ref.ia.data(), ref.ib.data(), pad);
                    CHECK(p.re == re && p.im == im, "%s", to_string(b));
                }
                all.insert(all.end(), x.begin(), x.end());
            }
            for (std::size_t i = 0; i < 2 * pad; ++i) all.push_back(std::int16_t(int(rng() % 65536) - 32768));
            const auto exact = [&](std::size_t from) {
                dot_result d{0, 0};
                for (std::size_t i = 0; i < 2 * pad; ++i)
                    d.re += std::int64_t(all[2 * from + i]) * ref.ia[i], d.im += std::int64_t(all[2 * from + i]) * ref.ib[i];
                return d;
            };
            for (std::size_t start : {std::size_t(0), pad})
                for (std::size_t hop : {std::size_t(0), std::size_t(1), std::size_t(3), pad}) {
                    if (start + 3 * hop + pad > all.size() / 2) continue;
                    for (backend b : backends()) {
                        dot_result d[4];
                        select_kernels(b).dot_i16_x4(all.data() + 2 * start, hop, ref.ia.data(), ref.ib.data(), pad, d);
                        for (std::size_t c = 0; c < 4; ++c) {
                            const dot_result e = exact(start + c * hop);
                            CHECK(d[c].re == e.re && d[c].im == e.im, "x4 %s n %zu hop %zu delay %zu", to_string(b), n,
                                  hop, c);
                        }
                    }
                }
        }
}

void test_float_kernel() {
    std::mt19937 rng(8);
    std::normal_distribution<float> g(0, 100);
    for (std::size_t hop : {1, 3})
        for (std::size_t n : {8, 256}) {
            std::vector<std::complex<float>> r(n);
            for (auto& v : r) v = {g(rng), g(rng)};
            ref_table ref;
            ref.build_f32(r.data(), n);
            std::vector<cs16> x(n + 3 * hop);
            for (auto& v : x) v = {quantise(g(rng)), quantise(g(rng))};
            std::vector<float> xf(2 * x.size());
            convert_to_float(x.data(), x.size(), xf.data());
            for (backend b : backends()) {
            float re[4], im[4];
            select_kernels(b).dot_f32_x4(xf.data(), hop, ref.fa.data(), ref.fb.data(), n, re, im);
            for (std::size_t k = 0; k < 4; ++k) {
                cd sum = 0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += cd(x[i + k * hop].re, x[i + k * hop].im) * std::conj(cd(r[i]));
                CHECK(std::abs(sum - cd(re[k], im[k])) < 1.0, "%g", std::abs(sum - cd(re[k], im[k])));
            }
            }
        }
}

double energy_of(const std::vector<cs16>& ref) {
    double e = 0;
    for (const cs16& v : ref) e += double(v.re) * v.re + double(v.im) * v.im;
    return e;
}
double angle_between(std::complex<double> a, std::complex<double> b) { return std::abs(std::arg(a * std::conj(b))); }

/// Same decision as brute force, estimates within the reported uncertainty.
void test_against_brute_force() {
    std::mt19937 rng(11);
    for (const waveform_case& c : waveforms()) {
        const auto ref = sample_reference(c.w, c.n, 9000);
        const double cell = 1.0 / double(c.n), tspan = 60 * c.tstep, fspan = 16 * cell, fc = 0.013;
        std::vector<searcher> all;
        for (method m : fast_methods) all.push_back(make(ref, 1, config(m, fc, fspan)));
        if (c.n <= 1024) all.push_back(make(ref, 1, config(method::reference, fc, fspan)));
        for (double snr : {-100.0, 8.0, 17.0, 22.0, 35.0}) {
            scene s;
            s.size = c.n + 300 + std::size_t(tspan);
            s.noise_rms = snr > 30 ? 300 : 2500;
            s.amplitude = snr < -50 ? 0 : amplitude_for(c.w, c.n, snr, s.noise_rms);
            const double tc = 150 + tspan / 2;
            s.tau = tc + uniform(rng, -0.45, 0.45) * tspan;
            s.freq = fc + uniform(rng, -0.45, 0.45) * fspan;
            const auto x = capture(c.w, c.n, s, rng);
            const brute_result b = brute_force(c.w, c.n, x, tc, tspan, c.tstep, fc, fspan, cell / 3);
            const double brute_snr = db(b.power / (s.noise_rms * s.noise_rms));
            for (searcher& run : all) {
                const search_request q = request(tc, tspan);
                const auto r = run(x, q);
                const char* who = name(r.stats.used);
                CHECK(r.code == status::ok);
                const bool found = bool(r), expected = brute_snr >= q.min_snr_db;
                // Brute force is told the true noise power; the library has to measure it,
                // which costs a few tenths of a dB either way in so small a window.
                if (std::abs(brute_snr - q.min_snr_db) > 0.75)
                    CHECK(found == expected, "%s %s snr %g brute %.2f got %.2f state %d", c.label, who, snr,
                          brute_snr, r.snr_db, int(r.state));
                if (!found || !expected) continue;
                // Peak power as good as brute force, at the same place.
                const double gain = db(std::norm(r.amplitude) * energy_of(ref) / b.power);
                CHECK(gain > -0.1, "%s %s power %.3f dB", c.label, who, gain);
                CHECK(std::abs(r.delay - b.tau) < c.place_tol * r.delay_sigma, "%s %s tau %.4f vs %.4f sigma %.4f",
                      c.label, who, r.delay, b.tau, r.delay_sigma);
                CHECK(std::abs(r.freq_hz - b.freq) < c.place_tol * r.freq_sigma_hz,
                      "%s %s f %.3g cells, sigma %.3g", c.label, who, (r.freq_hz - b.freq) / cell,
                      r.freq_sigma_hz / cell);
                CHECK(std::abs(r.delay - s.tau) < 4.5 * r.delay_sigma, "%s %s off truth by %.2f sigma",
                      c.label, who, (r.delay - s.tau) / r.delay_sigma);
                CHECK(std::abs(r.freq_hz - s.freq) < 4.5 * r.freq_sigma_hz, "%s %s off truth by %.2f sigma",
                      c.label, who, (r.freq_hz - s.freq) / r.freq_sigma_hz);
                if (snr < 30)  // above that, reference sidelobes dominate the floor
                    CHECK(std::abs(r.snr_db - brute_snr) < c.snr_tol, "%s %s snr %.2f vs %.2f", c.label, who,
                          r.snr_db, brute_snr);
            }
        }
    }
}

/// Peak power and phase recovered at random sub-sample, sub-bin offsets, relative to
/// the ideal matched filter. The limit is 0.1 dB.
void test_sensitivity_loss() {
    std::mt19937 rng(13);
    for (const waveform_case& c : waveforms()) {
        const auto ref = sample_reference(c.w, c.n, 9000);
        for (method m : fast_methods) {
            searcher run = make(ref, 1, config(m, 0, 0.022));
            double worst = 0, worst_phase = 0;
            for (int trial = 0; trial < 12; ++trial) {
                scene s;
                s.size = c.n + 400, s.noise_rms = 4, s.amplitude = 9000;
                s.tau = uniform(rng, 170, 230), s.freq = uniform(rng, -0.01, 0.01);
                const auto x = capture(c.w, c.n, s, rng);
                const auto r = run(x, request(200, 70));
                CHECK(bool(r), "%s %s state %d", c.label, name(m), int(r.state));
                if (!r) continue;
                worst = std::max(worst, std::abs(2 * db(std::abs(r.amplitude))));
                worst_phase = std::max(worst_phase, angle_between(r.amplitude, std::polar(1.0, s.phase)));
            }
            CHECK(worst <= 0.1, "%s %s loss %.3f dB", c.label, name(m), worst);
            // A sweep trades delay against phase along its ridge.
            CHECK(worst_phase < (c.place_tol > 1 ? 0.5 : 0.05), "%s %s phase %.3f rad", c.label, name(m), worst_phase);
        }
    }
}

/// Near the threshold individual decisions may differ, but the detection rate must
/// match that of an exhaustive evaluation.
void test_detection_rate() {
    std::mt19937 rng(17);
    const std::size_t n = 1024;
    const waveform w = shaped_symbols(n, 4, 21);
    const auto ref = sample_reference(w, n, 9000);
    const double cell = 1.0 / double(n);
    std::vector<searcher> all;
    for (method m : fast_methods) all.push_back(make(ref, 1, config(m, 0, 12 * cell)));
    const int trials = 60;
    int brute_hits = 0, hits[3] = {}, differ[3] = {};
    for (int i = 0; i < trials; ++i) {
        scene s;
        s.size = n + 200, s.noise_rms = 2000;
        s.amplitude = amplitude_for(w, n, 13, s.noise_rms);
        s.tau = 100 + uniform(rng, -18, 18), s.freq = uniform(rng, -5, 5) * cell;
        const auto x = capture(w, n, s, rng);
        const brute_result b = brute_force(w, n, x, 100, 40, 1, 0, 12 * cell, cell / 3);
        const bool brute = db(b.power / (s.noise_rms * s.noise_rms)) >= 13;
        brute_hits += brute;
        for (int k = 0; k < 3; ++k) {
            const bool got = bool(all[std::size_t(k)](x, request(100, 40)));
            hits[k] += got;
            differ[k] += got != brute;
        }
    }
    std::printf("  at threshold: brute %d/%d, int16 %d, float32 %d, spectral %d, differing %d/%d/%d\n",
                brute_hits, trials, hits[0], hits[1], hits[2], differ[0], differ[1], differ[2]);
    for (int k = 0; k < 3; ++k) CHECK(std::abs(hits[k] - brute_hits) <= 5 && differ[k] <= 9);
}

bool same(const search_result& a, const search_result& b) {
    return a.code == b.code && a.state == b.state && a.delay == b.delay && a.freq_hz == b.freq_hz &&
           a.snr_db == b.snr_db && a.amplitude == b.amplitude && a.peak_ratio == b.peak_ratio &&
           a.noise_power == b.noise_power && a.flags == b.flags && a.correlation == b.correlation &&
           a.stats.hypotheses == b.stats.hypotheses && a.stats.candidates == b.stats.candidates;
}

template <class T>
void wrap_case(method m, const std::vector<cs16>& ref, const std::vector<T>& x, T poison) {
    searcher run = make(ref, 1, config(m, 0, 0.01));
    const search_request q = request(290, 100);
    const auto flat = run(dsp::ring_view<T>(x), q);
    CHECK(bool(flat));
    for (std::size_t split : {0, 1, 7, 300, 303, 304, 305, 511, 512, 513, 800, 1327, 1328, 1599, 1600}) {
        const std::size_t capacity = 2000, start = (capacity - split) % capacity;
        // Poison what the view does not cover: reading it would show.
        std::vector<T> ring(capacity, poison);
        for (std::size_t i = 0; i < x.size(); ++i) ring[(start + i) % capacity] = x[i];
        const auto r = run(dsp::ring_view<T>::from_ring(ring.data(), capacity, start, x.size()), q);
        CHECK(same(r, flat), "%s split %zu", name(m), split);
    }
}

std::vector<cf32> to_float(const std::vector<cs16>& x, float scale = 1) {
    std::vector<cf32> out;
    for (const cs16& v : x) out.push_back(cf32(float(v.re) * scale, float(v.im) * scale));
    return out;
}

void test_wrap() {
    std::mt19937 rng(19);
    const std::size_t n = 1024;
    const waveform w = shaped_symbols(n, 4, 31);
    const auto ref = sample_reference(w, n, 9000);
    scene s;
    s.size = 1600, s.noise_rms = 1000, s.tau = 303.37, s.freq = 0.0021;
    s.amplitude = amplitude_for(w, n, 20, s.noise_rms);
    const auto x = capture(w, n, s, rng);
    for (method m : fast_methods) {
        wrap_case<cs16>(m, ref, x, {32767, -32768});
        wrap_case<cf32>(m, ref, to_float(x), cf32(1e6f, -1e6f));
    }
}

void test_false_alarms() {
    std::mt19937 rng(23);
    const std::size_t n = 1024;
    const waveform w = shaped_symbols(n, 4, 41);
    const auto ref = sample_reference(w, n, 9000);
    std::vector<searcher> all;
    for (method m : fast_methods) all.push_back(make(ref, 1, config(m, 0, 0.02)));
    scene s;
    s.size = n + 2000, s.noise_rms = 3000;
    double level = 0;
    int alarms = 0;
    for (int i = 0; i < 42; ++i) {
        const auto x = capture(w, n, s, rng);
        const auto r = all[std::size_t(i % 3)](x, request(1000, 1900));
        alarms += r.state != outcome::no_detection || r.code != status::ok;
        level += r.noise_power / 42;
    }
    // About 1e4 independent cells at exp(-20) each: 2e-5 per search.
    CHECK(alarms == 0, "%d", alarms);
    CHECK(std::abs(db(level / (s.noise_rms * s.noise_rms))) < 0.1, "noise bias %.3f dB",
          db(level / (s.noise_rms * s.noise_rms)));
}

void test_window_edges() {
    std::mt19937 rng(29);
    const std::size_t n = 2048;
    const waveform w = shaped_symbols(n, 8, 51);
    const auto ref = sample_reference(w, n, 9000);
    const double fs = 1e5, cell = fs / double(n);
    scene s;
    s.size = n + 1000, s.noise_rms = 1000, s.amplitude = amplitude_for(w, n, 25, s.noise_rms);
    for (method m : fast_methods) {
        searcher search = make(ref, fs, config(m, 0, 1000));
        const auto run = [&](double tau, double hz) {
            s.tau = tau, s.freq = hz / fs;
            return search(capture(w, n, s, rng), request(500, 200));
        };
        auto r = run(598, 400);  // just inside
        CHECK(bool(r), "%s", name(m));
        r = run(603, 0);  // just beyond the delay window
        CHECK(r.state == outcome::widen && std::abs(r.delay - 603) < 1, "%s state %d at %.1f", name(m),
              int(r.state), r.delay);
        r = run(500, 500 + 0.7 * cell);  // just beyond the frequency window
        CHECK(r.state == outcome::widen && std::abs(r.freq_hz - 500 - 0.7 * cell) < 0.3 * cell,
              "%s state %d at %.1f", name(m), int(r.state), r.freq_hz);
        r = run(800, 0);  // far outside
        CHECK(r.state == outcome::no_detection && r.code == status::ok, "%s state %d", name(m), int(r.state));
    }
    // Known delay, known frequency: zero spans still work.
    searcher point = make(ref, fs, config(method::automatic, 0, 0));
    s.tau = 500, s.freq = 0;
    const auto x = capture(w, n, s, rng);
    CHECK(bool(point(x, request(500, 0))));
    // A zero-span window at a fractional delay, with several rows per sample: the
    // rows of delay 500 hold it, though no integer delay is within a row of it.
    {
        const std::size_t nb = 400;
        const waveform wide = full_band(nb, 7);
        const auto wide_ref = sample_reference(wide, nb, 9000);
        scene sb;
        sb.size = nb + 1000, sb.noise_rms = 1000, sb.amplitude = amplitude_for(wide, nb, 30, sb.noise_rms);
        sb.tau = 500.5;  // with rows a third of a sample apart, no integer within one row
        const auto xb = capture(wide, nb, sb, rng);
        for (method m : fast_methods) {
            plan_config c = config(m, 0, 20 * fs / double(nb));
            c.time_oversample = 4;
            searcher at = make(wide_ref, fs, c);
            const auto r = at(xb, request(500.5, 0));
            CHECK(bool(r) && std::abs(r.delay - 500.5) < 0.2, "%s state %d at %.2f", name(m), int(r.state), r.delay);
        }
    }
    // Too little data, empty data, a window outside the data.
    CHECK(point(cbuf_view(x.data(), n - 1), request(500, 0)).code == status::insufficient_input);
    CHECK(point(cbuf_view(), request(0, 0)).code == status::insufficient_input);
    CHECK(point(x, request(5000, 10)).code == status::insufficient_input);
    CHECK(point(x, request(-500, 10)).code == status::insufficient_input);
    const auto clipped = point(cbuf_view(x.data(), n + 600), request(500, 400));
    CHECK(bool(clipped) && (clipped.flags & flag_window_clipped));
    // Exactly one delay available, so no neighbours to estimate noise from.
    const auto only = point(cbuf_view(x.data() + 500, n), request(0, 0));
    CHECK(bool(only) && (only.flags & flag_noise_from_total));
    CHECK(point(cbuf_view(x.data(), n), request(0, 0)).state == outcome::no_detection);
    // Silence.
    const std::vector<cs16> silence(n + 1000);
    for (method m : fast_methods) {
        searcher quiet = make(ref, fs, config(m, 0, 1000));
        const auto r = quiet(silence, request(500, 200));
        CHECK(r.code == status::ok && r.state == outcome::no_detection);
    }
}

void test_ridges() {
    std::mt19937 rng(37);
    const std::size_t n = 2048;
    // A reference with a strong residual carrier, against a plain tone.
    const waveform sym = shaped_symbols(n, 8, 61);
    const waveform w = [sym](double t) { return cd(t >= 0 && t < 2048 ? 0.6 : 0) + sym(t); };
    const auto ref = sample_reference(w, n, 9000);
    std::normal_distribution<double> g(0, 700);
    std::vector<cs16> tone(n + 1000), pulse(n + 1000);
    for (std::size_t i = 0; i < tone.size(); ++i) {
        const double re = g(rng);
        const cd v = cd(re, g(rng)) + std::polar(300.0, 2 * pi * 0.0013 * double(i));
        tone[i] = {quantise(v.real()), quantise(v.imag())};
        pulse[i] = {quantise(g(rng) / 40), quantise(g(rng) / 40)};
    }
    scene s;
    s.size = n + 1000, s.noise_rms = 1000, s.amplitude = amplitude_for(w, n, 20, 1000), s.tau = 512.3;
    const auto real = capture(w, n, s, rng);
    for (std::size_t i = 1500; i < 1503; ++i) pulse[i] = {32767, -32768};
    for (method m : fast_methods) {
        searcher run = make(ref, 1, config(m, 0, 0.01));
        const search_request q = request(500, 300);
        const auto a = run(tone, q);
        CHECK(a.state == outcome::no_detection, "%s tone: state %d snr %.1f", name(m), int(a.state), a.snr_db);
        CHECK(bool(run(real, q)), "%s genuine", name(m));
        const auto b = run(pulse, q);
        CHECK(b.state == outcome::no_detection, "%s pulse: state %d snr %.1f", name(m), int(b.state), b.snr_db);
    }
}

void test_options() {
    std::mt19937 rng(43);
    const std::size_t n = 4096;
    const waveform w = shaped_symbols(n, 4, 71);
    const auto ref = sample_reference(w, n, 9000);
    scene s;
    s.size = n + 4000, s.noise_rms = 1500, s.amplitude = amplitude_for(w, n, 20, s.noise_rms);
    std::vector<std::vector<cs16>> captures;
    const double taus[] = {60.4, 1990.6, 2011.2, 3850.8};
    for (double tau : taus) s.tau = tau, s.freq = -0.0007, captures.push_back(capture(w, n, s, rng));
    for (method m : fast_methods) {
        searcher one = make(ref, 1, config(m, 0, 0.004, 1)), two = make(ref, 1, config(m, 0, 0.004, 2));
        for (std::size_t i = 0; i < captures.size(); ++i)
            for (peak_policy policy : {peak_policy::first_detection, peak_policy::strongest}) {
                search_request q = request(2000, 4000);
                q.time_prior_sigma = 700, q.freq_prior_sigma_hz = 0.001, q.policy = policy;
                const auto r = one(captures[i], q);
                CHECK(bool(r) && std::abs(r.delay - taus[i]) < 5 * r.delay_sigma, "%s at %.2f want %.2f state %d",
                      name(m), r.delay, taus[i], int(r.state));
                CHECK(r.peak_ratio > 2 && !(r.flags & flag_ambiguous), "%s ratio %.2f", name(m), r.peak_ratio);
                if (policy == peak_policy::first_detection && std::abs(taus[i] - 2000) < 20)
                    CHECK(r.stats.hypotheses < 600, "%zu visited", r.stats.hypotheses);
                // Two threads must change nothing but the time taken.
                for (int k = 0; k < 3; ++k) CHECK(same(r, two(captures[i], q)), "%s threads", name(m));
            }
        // The shorter refinement interpolator: at 20 dB, close to the default.
        {
            plan_config fc = config(m, 0, 0.004, 1);
            fc.fast_refinement = true;
            searcher fast = make(ref, 1, fc);
            for (std::size_t i = 0; i < captures.size(); ++i) {
                const auto a = one(captures[i], request(2000, 4000)), b = fast(captures[i], request(2000, 4000));
                CHECK(bool(a) && bool(b) && std::abs(a.delay - b.delay) < 0.3 * a.delay_sigma &&
                          std::abs(a.freq_hz - b.freq_hz) < 0.3 * a.freq_sigma_hz && std::abs(a.snr_db - b.snr_db) < 0.1,
                      "%s fast refinement: %.4f vs %.4f, snr %.3f vs %.3f", name(m), b.delay, a.delay, b.snr_db, a.snr_db);
            }
        }
        // Float input at an unrelated scale gives the same answer.
        const auto a = one(captures[0], request(2000, 4000));
        const auto b = one(dsp::ring_view<cf32>(to_float(captures[0], 1e-6f)), request(2000, 4000));
        CHECK(bool(b) && std::abs(a.delay - b.delay) < 0.02 * a.delay_sigma && std::abs(a.snr_db - b.snr_db) < 0.01 &&
                  std::abs(std::abs(b.amplitude) * 1e6 / std::abs(a.amplitude) - 1) < 1e-3,
              "%s float: %.4f vs %.4f, snr %.3f vs %.3f", name(m), b.delay, a.delay, b.snr_db, a.snr_db);
    }
    // Two copies of the waveform: the weaker one shows up in the peak ratio. At 3500 it
    // is reached only after the list of strongest rows is full, so the list must still
    // take in a stronger row then. Less noise there: at 20 dB each copy's measured
    // amplitude varies by about 10%, enough to swap copies 10% apart.
    for (const double echo : {2100.0, 3500.0}) {
        s.tau = 1900, s.noise_rms = echo < 3000 ? 1500 : 500;
        auto x = capture(w, n, s, rng);
        s.tau = echo, s.noise_rms = 0, s.amplitude *= 0.9;
        const auto y = capture(w, n, s, rng);
        s.amplitude /= 0.9;
        for (std::size_t i = 0; i < x.size(); ++i)
            x[i] = {quantise(double(x[i].re) + y[i].re), quantise(double(x[i].im) + y[i].im)};
        search_request q = request(2000, echo < 3000 ? 1000 : 4000);
        q.policy = peak_policy::strongest;
        const auto r = make(ref, 1, config(method::spectral, 0, 0.004))(x, q);
        CHECK(bool(r) && std::abs(r.delay - 1900) < 2 && (r.flags & flag_ambiguous) && r.peak_ratio > 1, "echo %.0f: %.2f at %.1f",
              echo, r.peak_ratio, r.delay);
    }
    // A frequency window covering much of the band, and a shorter integration.
    s.tau = 130.3, s.freq = 0.21, s.noise_rms = 1500, s.amplitude *= 2;
    const auto x = capture(w, n, s, rng);
    for (method m : fast_methods) {
        searcher half = make(ref, 1, config(m, 0, 0.6), n / 2);
        CHECK(half.ref.integration_length() == n / 2 && half.p.info().bands > 1);
        const auto r = half(x, request(120, 60));
        CHECK(bool(r) && std::abs(r.delay - s.tau) < 5 * r.delay_sigma &&
                  std::abs(r.freq_hz - s.freq) < 5 * r.freq_sigma_hz, "%s state %d", name(m), int(r.state));
    }
    for (method m : {method::automatic, method::reference, method::direct_int16, method::spectral}) {
        method out = method::automatic;
        CHECK(parse(to_string(m), out) && out == m);
    }
}

/// Reported one-sigma values should describe the actual scatter.
void test_uncertainty() {
    std::mt19937 rng(47);
    for (const waveform_case& c : waveforms()) {
        if (c.tstep < 1) continue;
        const auto ref = sample_reference(c.w, c.n, 9000);
        searcher run = make(ref, 1, config(method::automatic, 0, 0.006));
        double st = 0, sf = 0;
        int count = 0;
        for (int i = 0; i < 150; ++i) {
            scene s;
            s.size = c.n + 300, s.noise_rms = 2000, s.amplitude = amplitude_for(c.w, c.n, 20, s.noise_rms);
            s.tau = uniform(rng, 130, 170), s.freq = uniform(rng, -0.002, 0.002);
            const auto r = run(capture(c.w, c.n, s, rng), request(150, 60));
            if (!r) continue;
            ++count;
            st += std::pow((r.delay - s.tau) / r.delay_sigma, 2);
            sf += std::pow((r.freq_hz - s.freq) / r.freq_sigma_hz, 2);
        }
        st = std::sqrt(st / count), sf = std::sqrt(sf / count);
        std::printf("  %s: scatter / reported sigma: time %.2f, frequency %.2f (%d/150)\n", c.label, st, sf, count);
        CHECK(count >= 149);
        CHECK(st > 0.6 && st < 1.4 && sf > 0.6 && sf < 1.4, "%s", c.label);
    }
}

void test_arguments() {
    std::vector<cs16> wave(256), zero(256);
    for (std::size_t i = 0; i < 256; ++i) wave[i] = {std::int16_t(i * i % 200), std::int16_t(i * 37 % 100)};
    const auto ref_code = [](const std::vector<cs16>& w, double fs, std::size_t n) {
        reference_config c;
        c.sample_rate_hz = fs, c.integration_length = n;
        return reference::prepare(cbuf_view(w), c).code();
    };
    CHECK(ref_code(wave, 0, 0) == status::invalid_argument);
    CHECK(ref_code(wave, std::nan(""), 0) == status::invalid_argument);
    CHECK(ref_code(wave, 1, 257) == status::insufficient_input);
    CHECK(ref_code(wave, 1, 63) == status::insufficient_input);
    CHECK(ref_code(zero, 1, 0) == status::invalid_argument);
    auto fw = to_float(wave);
    fw[9] = cf32(std::numeric_limits<float>::quiet_NaN(), 0);
    CHECK(reference::prepare(dsp::ring_view<cf32>(fw), {}).code() == status::non_finite_input);
    reference_config tiny;
    tiny.limit.max_bytes = 1000;
    CHECK(reference::prepare(cbuf_view(wave), tiny).code() == status::memory_limit);

    const auto ref = reference::prepare(cbuf_view(wave), {});
    const auto plan_code = [&](auto&& change) {
        plan_config c;
        change(c);
        return plan::prepare(*ref, c).code();
    };
    CHECK(plan_code([](auto&) {}) == status::ok);
    CHECK(plan_code([](auto& c) { c.freq_span_hz = 1.5; }) == status::invalid_argument);
    CHECK(plan_code([](auto& c) { c.freq_span_hz = -1; }) == status::invalid_argument);
    CHECK(plan_code([](auto& c) { c.time_oversample = 0.5; }) == status::invalid_argument);
    CHECK(plan_code([](auto& c) { c.freq_center_hz = INFINITY; }) == status::invalid_argument);
    CHECK(plan_code([](auto& c) { c.threads = 0; }) == status::invalid_argument);
    // The workspace holds two workers; more threads must be refused, not run past w[1].
    CHECK(plan_code([](auto& c) { c.threads = 2; }) == status::ok);
    CHECK(plan_code([](auto& c) { c.threads = 3; }) == status::invalid_argument);
    CHECK(plan_code([](auto& c) { c.threads = 64; }) == status::invalid_argument);
    CHECK(plan_code([](auto& c) { c.limit.max_bytes = 1000; }) == status::memory_limit);
    if (!available(backend::avx2))
        CHECK(plan_code([](auto& c) { c.simd = backend::avx2; }) == status::invalid_argument);

    const auto p = plan::prepare(*ref, {});
    dsp::limits small;
    small.max_bytes = 1000;
    CHECK(p->make_workspace(small).code() == status::memory_limit);
    auto ws = p->make_workspace();
    CHECK(ws->bytes() > 1000 && p->info().plan_bytes > 1000);
    const auto with = [&](auto&& change) {
        search_request q;
        change(q);
        return p->search(cbuf_view(wave), q, *ws).code;
    };
    CHECK(with([](auto& q) { q.time_span = -1; }) == status::invalid_argument);
    CHECK(with([](auto& q) { q.min_snr_db = std::nan(""); }) == status::invalid_argument);
    CHECK(with([](auto& q) { q.time_prior_sigma = -1; }) == status::invalid_argument);
    const auto other = plan::prepare(*ref, {});
    CHECK(other->search(cbuf_view(wave), {}, *ws).code == status::invalid_argument);
    // Bad float samples are reported, wherever they are in the range that is used.
    for (std::size_t at : {0, 100, 255})
        for (float bad : {std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()}) {
            auto x = to_float(wave);
            x[at] = cf32(0, bad);
            CHECK(p->search(dsp::ring_view<cf32>(x), {}, *ws).code == status::non_finite_input);
        }
}

/// The optional surface: every method agrees with the scalar definition cell by cell.
/// The refinement interpolator against its definition, a Kaiser-windowed sinc with
/// beta 7 (std::cyl_bessel_i for I0).
void test_interpolator() {
    const double beta = 7, i0 = std::cyl_bessel_i(0.0, beta);
    const auto exact = [&](double u) {
        const double e = u / interp_half;
        if (std::abs(e) >= 1) return 0.0;
        const double sinc = u == 0 ? 1 : std::sin(pi * u) / (pi * u);
        return sinc * std::cyl_bessel_i(0.0, beta * std::sqrt(1 - e * e)) / i0;
    };
    std::mt19937 rng(5);
    double worst = 0;
    for (int t = 0; t < 4000; ++t) {
        const double u = t < 40 ? t / 4.0 - 5 : std::uniform_real_distribution<double>(-12, 12)(rng);
        double w[2 * interp_half + 1];
        interp_weights(u, w);
        for (int j = -interp_half; j <= interp_half; ++j) {
            worst = std::max(worst, std::abs(w[j + interp_half] - exact(u - j)));
            CHECK(w[j + interp_half] == interp_weight(u - j) || std::abs(w[j + interp_half] - interp_weight(u - j)) < 1e-13,
                  "u %.6f j %d", u, j);
        }
    }
    CHECK(worst < 1e-13, "worst %.3g", worst);
    // Gain at DC: the weights at a half-sample offset sum to one within 2e-3.
    double w[2 * interp_half + 1], sum = 0;
    interp_weights(0.5, w);
    for (double v : w) sum += v;
    CHECK(std::abs(sum - 1) < 2e-3, "%.6f", sum);
}

void test_surface() {
    std::mt19937 rng(53);
    for (const waveform_case& c : waveforms()) {
        if (c.n > 1024) continue;
        const auto ref = sample_reference(c.w, c.n, 9000);
        scene s;
        s.size = c.n + 200, s.noise_rms = 2000, s.amplitude = amplitude_for(c.w, c.n, 20, 2000);
        s.tau = 93.4, s.freq = 0.0031;
        const auto x = capture(c.w, c.n, s, rng);
        for (method m : fast_methods) {
            searcher run = make(ref, 1, config(m, 0.001, 0.012)), slow = make(ref, 1, config(method::reference, 0.001, 0.012));
            search_request q = request(100, 60);
            q.policy = peak_policy::strongest;
            const grid g = run.p.geometry(q, x.size()), h = slow.p.geometry(q, x.size());
            std::vector<float> a(g.delay_count * g.freq_count, -1), b(h.delay_count * h.freq_count, -1);
            q.surface = b;
            CHECK(bool(slow(x, q)));
            q.surface = a;
            const auto r = run(x, q);
            CHECK(bool(r) && r.searched.delay_count == g.delay_count);
            CHECK(g.freq_count == h.freq_count && g.freq_step_hz == h.freq_step_hz);
            std::size_t compared = 0;
            double worst = 0, top = 0;
            for (float v : b) top = std::max(top, double(v));
            for (std::size_t i = 0; i < g.delay_count; ++i) {
                const double row = (g.delay_start + double(i) * g.delay_step - h.delay_start) / h.delay_step;
                if (row < 0 || row >= double(h.delay_count) || row != std::floor(row)) continue;
                for (std::size_t j = 0; j < g.freq_count; ++j, ++compared) {
                    // The block sums lose up to 0.5 dB towards the window edge, by design.
                    const double f = std::abs(g.freq_start_hz + double(j) * g.freq_step_hz - 0.001);
                    const double z = pi * f * double(run.p.info().block_length);
                    const double keep = z > 0 ? std::pow(std::sin(z) / z, 2) : 1;
                    const double want = b[std::size_t(row) * h.freq_count + j];
                    worst = std::max(worst, std::abs(a[i * g.freq_count + j] / keep - want));
                }
            }
            CHECK(compared > g.delay_count * g.freq_count / 2, "%zu", compared);
            CHECK(worst < 0.03 * top, "%s %s worst %.4f of peak", c.label, name(m), worst / top);
            // Too small a buffer, or the wrong policy, is refused.
            q.surface.size -= 1;
            CHECK(run(x, q).code == status::invalid_argument);
            q.surface.size += 1, q.policy = peak_policy::first_detection;
            CHECK(run(x, q).code == status::invalid_argument);
        }
    }
}

void test_control() {
    std::mt19937 rng(59);
    const std::size_t n = 4096;
    const waveform w = shaped_symbols(n, 4, 81);
    const auto ref = sample_reference(w, n, 9000);
    scene s;
    s.size = n + 60000, s.noise_rms = 1500, s.amplitude = amplitude_for(w, n, 20, 1500), s.tau = 30000;
    const auto x = capture(w, n, s, rng);
    for (int threads : {1, 2})
        for (method m : {method::direct_int16, method::spectral, method::reference}) {
            searcher run = make(ref, 1, config(m, 0, 0.004, threads));
            search_request q = request(30000, 59000);
            q.policy = peak_policy::strongest;
            q.control = dsp::run_control::within(std::chrono::seconds(-1));
            auto r = run(x, q);
            CHECK(r.code == status::deadline_expired && !r && r.stats.hypotheses == 0);
            // A deadline part way: prompt, and what was found so far is kept. Part way
            // is measured, so that a fast machine does not finish first.
            q.control = {};
            // (The reference method is far slower than any deadline here.)
            const double whole_us = m == method::reference ? 60e3 : run(x, q).stats.execute_us;
            const auto part = std::chrono::microseconds(std::int64_t(whole_us / 3));
            q.control = dsp::run_control::within(part);
            r = run(x, q);
            CHECK(r.code == status::deadline_expired && r.stats.execute_us < whole_us / 3 + 40e3,
                  "%s %d: %s after %.0f of %.0f us", name(m), threads, to_string(r.code), r.stats.execute_us,
                  whole_us);
            if (m == method::spectral)
                CHECK(r.state == outcome::detection && std::abs(r.delay - 30000) < 1, "%s", to_string(r.state));
            std::atomic<bool> cancel{true};
            q.control = {};
            q.control.cancel = &cancel;
            CHECK(run(x, q).code == status::cancelled);
            // The workspace is fine to use afterwards.
            if (m == method::reference) continue;
            q = request(30000, 400);
            CHECK(bool(run(x, q)));
        }
}

/// Nothing on the search path may allocate, whatever happens.
void test_allocation() {
    std::mt19937 rng(61);
    for (const waveform_case& c : waveforms()) {
        const auto ref = sample_reference(c.w, c.n, 9000);
        scene s;
        s.size = c.n + 1500, s.noise_rms = 2000;
        s.amplitude = amplitude_for(c.w, c.n, 20, 2000), s.tau = 700, s.freq = 0.002;
        const auto hit = capture(c.w, c.n, s, rng);
        s.amplitude = 0;
        const auto miss = capture(c.w, c.n, s, rng);
        const auto fhit = to_float(hit);
        for (method m : fast_methods)
            for (int threads : {1, 2}) {
                searcher run = make(ref, 1, config(m, 0, 0.02, threads));
                const long before = allocations;
                for (peak_policy policy : {peak_policy::first_detection, peak_policy::strongest}) {
                    search_request q = request(720, 1300);
                    q.policy = policy;
                    q.min_snr_db = 10;  // plenty of noise candidates
                    run(hit, q), run(miss, q), run(dsp::ring_view<cf32>(fhit), q);
                    run(cbuf_view(hit.data(), c.n + 3), q);
                }
                CHECK(allocations == before, "%s %s: %ld", c.label, name(m), allocations - before);
            }
    }
}

/// One plan shared by several threads, each with its own workspace.
void test_concurrency() {
    std::mt19937 rng(67);
    const std::size_t n = 2048;
    const waveform w = shaped_symbols(n, 4, 91);
    const auto ref = sample_reference(w, n, 9000);
    scene s;
    s.size = n + 800, s.noise_rms = 1500, s.amplitude = amplitude_for(w, n, 20, 1500), s.tau = 333.3;
    const auto x = capture(w, n, s, rng);
    for (int inner : {1, 2}) {
        searcher one = make(ref, 1, config(method::spectral, 0, 0.004, inner));
        const auto want = one(x, request(400, 700));
        CHECK(bool(want));
        int good[4] = {};
        std::vector<std::thread> pool;
        for (int i = 0; i < 4; ++i)
            pool.emplace_back([&, i] {
                auto ws = one.p.make_workspace();
                for (int k = 0; k < 20; ++k)
                    good[i] += same(want, one.p.search(cbuf_view(x), request(400, 700), *ws));
            });
        for (std::thread& t : pool) t.join();
        for (int g : good) CHECK(g == 20, "%d", g);
    }
}

}  // namespace

int main(int argc, char** argv) {
    return run_cases(argc, argv, {{"int_kernel", test_int_kernel}, {"float_kernel", test_float_kernel},
        {"brute_force", test_against_brute_force}, {"sensitivity", test_sensitivity_loss},
        {"detection_rate", test_detection_rate}, {"wrap", test_wrap}, {"false_alarms", test_false_alarms},
        {"window_edges", test_window_edges}, {"ridges", test_ridges}, {"options", test_options},
        {"uncertainty", test_uncertainty}, {"arguments", test_arguments}, {"interpolator", test_interpolator}, {"surface", test_surface},
        {"control", test_control}, {"allocation", test_allocation}, {"concurrency", test_concurrency}});
}
