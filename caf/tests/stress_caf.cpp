// Randomised differential test of the search: every seed draws a waveform, a
// window, a signal (or none), an input type and a wrap position, then runs every
// method on every backend and checks them against the truth and each other.
//
//   dsp_caf_stress [first_seed [count]]
//
// Prints one line per failing seed and exits non-zero if there was any. ctest runs a
// few seeds; long runs are for spare machines.
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "dsp/caf.hpp"
#include "support.hpp"

using namespace testing;
using dsp::backend;
using dsp::cf32;
using dsp::cs16;
using dsp::status;
using namespace dsp::caf;

namespace {

double uniform(std::mt19937& rng, double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}
std::size_t pick(std::mt19937& rng, std::initializer_list<std::size_t> v) {
    return v.begin()[rng() % v.size()];
}

struct trial {
    std::string what;
    std::size_t n = 0;
    waveform w;
    std::vector<cs16> ref;
    double fc = 0, fspan = 0, tc = 0, tspan = 0;
    scene s;
    bool present = false, strong = false;
    double snr = 0;
    double band_width = 0;  // samples; 0 = white noise
    double slope = 0;  // a sweep's ridge: frequency change per sample of delay
    double resolution = 1;  // samples, about 1 / bandwidth
    std::vector<cs16> x;
    std::size_t capacity = 0, start = 0;
    bool as_float = false;
};

trial draw(unsigned seed) {
    std::mt19937 rng(seed);
    trial t;
    char buf[300];
    const int kind = int(rng() % 3);
    if (kind == 0) {
        t.n = pick(rng, {256, 300, 512, 777, 1024, 2048, 3000, 4096, 8192});
        const double sps = uniform(rng, 1.5, 12);
        t.w = shaped_symbols(t.n, sps, seed);
        t.resolution = sps;
        std::snprintf(buf, sizeof buf, "shaped n=%zu sps=%.2f", t.n, sps);
    } else if (kind == 1) {
        t.n = pick(rng, {128, 256, 400, 512, 1024});
        t.w = full_band(t.n, seed);
        std::snprintf(buf, sizeof buf, "full-band n=%zu", t.n);
    } else {
        t.n = pick(rng, {256, 512, 1000, 2048, 4096});
        const double band = uniform(rng, 0.05, 0.8);
        t.w = sweep(t.n, band);
        t.slope = band / double(t.n);
        t.resolution = 1 / band;
        std::snprintf(buf, sizeof buf, "sweep n=%zu band=%.2f", t.n, band);
    }
    t.what = buf;
    t.ref = sample_reference(t.w, t.n, uniform(rng, 300, 20000));
    const double cell = 1.0 / double(t.n);
    t.fspan = rng() % 4 == 0 ? 0 : uniform(rng, 1, 40) * cell;
    t.fc = uniform(rng, -0.05, 0.05);
    t.tspan = rng() % 5 == 0 ? uniform(rng, 0, 8) : uniform(rng, 8, 2500);
    t.tc = uniform(rng, 0, 600) + t.tspan / 2;
    t.s.size = std::size_t(t.tc + t.tspan / 2) + t.n + std::size_t(uniform(rng, 2, 400));
    t.s.noise_rms = uniform(rng, 30, 3000);
    t.present = rng() % 6 != 0;
    // Strong enough that every method must find it: 8 dB over the default threshold.
    const double snr = t.present ? uniform(rng, 21, 40) : 0;
    t.strong = t.present;
    // A third of the trials have noise confined to a band, as after a receive filter,
    // 1 / 1 to 1 / 12 cycles per sample wide. Chosen from the seed, not the stream, so
    // the other trials are as they were. The SNR is against the noise in a matched-
    // filter cell, which such noise raises or lowers with the reference's spectrum.
    const std::uint32_t mix = seed * 2654435761u;
    double cell_noise = t.s.noise_rms;
    if ((mix >> 11) % 3 == 0) {
        t.band_width = 1 + double((mix >> 17) % 1100) / 100;
        t.s.colour = lowpass(t.band_width);
        cell_noise *= std::sqrt(cell_gain(t.s.colour, t.w, t.n));
    }
    t.s.amplitude = t.present ? amplitude_for(t.w, t.n, snr, cell_noise) : 0;
    // Keep the peak away from the window edges, where `widen` is a valid answer.
    t.s.tau = t.tc + uniform(rng, -0.4, 0.4) * t.tspan;
    t.s.freq = t.fc + uniform(rng, -0.4, 0.4) * t.fspan;
    if (t.s.amplitude * 2 > 32767) t.s.amplitude = 0, t.present = t.strong = false;
    t.x = capture(t.w, t.n, t.s, rng);
    t.capacity = t.x.size() + (rng() % 2 ? 0 : std::size_t(rng() % 500));
    t.start = std::size_t(rng() % t.capacity);
    t.as_float = rng() % 2;
    t.snr = snr;
    std::snprintf(buf, sizeof buf, " tc=%.1f tspan=%.1f fc=%.5f fspan=%.2f cells; truth %.3f %.6f snr=%.1f %s%s%s",
                  t.tc, t.tspan, t.fc, t.fspan / cell, t.s.tau, t.s.freq, snr, t.present ? "present" : "absent", t.as_float ? " float" : " int16",
                  t.band_width > 0 ? (" noise band 1/" + std::to_string(t.band_width).substr(0, 5)).c_str() : "");
    t.what += buf;
    return t;
}

bool identical(const search_result& a, const search_result& b) {
    return a.code == b.code && a.state == b.state && a.delay == b.delay && a.freq_hz == b.freq_hz &&
           a.snr_db == b.snr_db && a.amplitude == b.amplitude && a.flags == b.flags;
}

std::size_t near_threshold = 0, scattered = 0;
double scatter_t = 0, scatter_f = 0, snr_sum = 0, snr_sq = 0, snr_worst = 0, snr_high = -1e9;
int failures = 0;
#define EXPECT(cond, ...)                                              \
    do {                                                               \
        if (!(cond)) {                                                 \
            ++failures, ++bad;                                         \
            std::printf("seed %u: %s: ", seed, t.what.c_str());        \
            std::printf(__VA_ARGS__);                                  \
            std::printf("\n");                                         \
        }                                                              \
    } while (0)

/// Whether r is within k reported sigmas of (tau, freq), and within a few resolution
/// cells (a weak sidelobe has a large sigma). Along a sweep's ridge (flag_ridge) the
/// correlation falls off linearly and noise makes local maxima: the scatter along it
/// is about n / (2 sqrt(snr)) samples, and four times that is allowed.
bool near(const trial& t, const search_result& r, double tau, double freq, double k) {
    const double dt = r.delay - tau, df = r.freq_hz - freq;
    const bool ridge = t.slope != 0 && (r.flags & flag_ridge);
    const double along = ridge ? 2 * double(t.n) / std::sqrt(std::pow(10.0, t.snr / 10)) : 0;
    if (std::abs(dt) > 4 * t.resolution + along) return false;
    if (!ridge) return std::abs(dt) < k * r.delay_sigma && std::abs(df) < k * r.freq_sigma_hz;
    return std::abs(dt) < k * r.delay_sigma + along &&
           std::abs(df - t.slope * dt) < k * (r.freq_sigma_hz + std::abs(t.slope) * r.delay_sigma);
}

template <class T>
void run(unsigned seed, const trial& t, const std::vector<T>& flat, int& bad) {
    std::vector<T> ring(t.capacity);
    for (std::size_t i = 0; i < flat.size(); ++i) ring[(t.start + i) % t.capacity] = flat[i];
    const auto view = dsp::ring_view<T>::from_ring(ring.data(), t.capacity, t.start, flat.size());
    const bool verbose = std::getenv("STRESS_VERBOSE") != nullptr;
    const bool fast = std::getenv("STRESS_FAST_REFINEMENT") != nullptr;  // plan_config::fast_refinement
    const auto show = [&](const char* name, const search_result& r) {
        if (verbose)
            std::printf("  %-26s %-12s delay %.4f (%.4f) freq %.7f (%.3g) snr %.2f noise %.4g cand %zu hyp %zu\n",
                        name, to_string(r.state), r.delay, r.delay_sigma, r.freq_hz, r.freq_sigma_hz, r.snr_db,
                        r.noise_power, r.stats.candidates, r.stats.hypotheses);
    };

    reference_config rc;
    auto ref = reference::prepare(dsp::cbuf_view(t.ref), rc);
    EXPECT(bool(ref), "reference: %s", ref.message());
    if (!ref) return;
    search_request q;
    q.time_center = t.tc, q.time_span = t.tspan;

    // The whole window, strongest peak: with a signal, it must be the signal.
    search_result top;
    {
        plan_config c;
        c.freq_center_hz = t.fc, c.freq_span_hz = t.fspan, c.fast_refinement = fast;
        auto p = plan::prepare(*ref, c);
        auto ws = p->make_workspace();
        search_request all = q;
        all.policy = peak_policy::strongest;
        top = p->search(view, all, *ws);
        show("strongest", top);
        EXPECT(top.code == status::ok, "strongest: status %s", dsp::to_string(top.code));
        if (t.strong)
            EXPECT(top.state != outcome::no_detection && near(t, top, t.s.tau, t.s.freq, 6),
                   "strongest: %s, off truth by %.2f, %.2f sigma", to_string(top.state),
                   (top.delay - t.s.tau) / top.delay_sigma, (top.freq_hz - t.s.freq) / top.freq_sigma_hz);
    }

    std::vector<method> methods = {method::automatic, method::direct_float32, method::spectral};
    if (std::is_same_v<T, cs16>) methods.push_back(method::direct_int16);
    if (double(t.n) * (t.tspan + 1) * (t.fspan * double(t.n) + 1) < 3e7) methods.push_back(method::reference);

    std::vector<search_result> got;  // first detections consistent with the truth
    std::vector<std::string> who;
    for (method m : methods)
        for (backend b : {backend::reference, backend::simd128, backend::avx2}) {
            if (!dsp::available(b) || (m == method::reference && b != backend::reference)) continue;
            plan_config c;
            c.how = m, c.simd = b, c.freq_center_hz = t.fc, c.freq_span_hz = t.fspan;
            c.fast_refinement = fast;
            auto p = plan::prepare(*ref, c);
            EXPECT(bool(p), "plan %s/%s: %s", to_string(m), dsp::to_string(b), p.message());
            if (!p) continue;
            auto ws = p->make_workspace();
            const search_result r = p->search(view, q, *ws);
            const std::string name = std::string(to_string(r.stats.used)) + "/" + dsp::to_string(b);
            show(name.c_str(), r);
            EXPECT(r.code == status::ok, "%s: status %s %s", name.c_str(), dsp::to_string(r.code), r.message);
            // Same call again: bit-identical.
            EXPECT(identical(r, p->search(view, q, *ws)), "%s: second call differs", name.c_str());
            if (m == method::direct_float32 && b != backend::reference) {
                c.threads = 2;
                auto p2 = plan::prepare(*ref, c);
                auto ws2 = p2->make_workspace();
                EXPECT(identical(r, p2->search(view, q, *ws2)), "%s: two threads differ", name.c_str());
            }
            if (!t.present) {
                // The threshold allows about M exp(-10^(13 / 10)) false detections per
                // search of M cells, some 1e-4 here: they happen. One dB higher the rate
                // is 1e-11 per cell, and a detection there is an error.
                if (r.state != outcome::no_detection && r.snr_db < q.min_snr_db + 1) {
                    ++near_threshold;
                    continue;
                }
                EXPECT(r.state == outcome::no_detection, "%s: false %s snr %.2f at %.1f", name.c_str(),
                       to_string(r.state), r.snr_db, r.delay);
                continue;
            }
            if (!t.strong) continue;
            // `widen` is right when the estimate, within its own uncertainty, lies
            // outside the window; the truth is never far inside a zero-width one.
            EXPECT(r.state != outcome::no_detection, "%s: missed, snr %.2f", name.c_str(), r.snr_db);
            if (r.state == outcome::no_detection) continue;
            if (near(t, r, t.s.tau, t.s.freq, 6)) {
                got.push_back(r), who.push_back(name);
                if (!(r.flags & flag_ridge)) {  // scatter in reported sigmas, off ridges
                    const double zt = (r.delay - t.s.tau) / r.delay_sigma, zf = (r.freq_hz - t.s.freq) / r.freq_sigma_hz;
                    scatter_t += zt * zt, scatter_f += zf * zf, ++scattered;
                    const double e = r.snr_db - t.snr;  // the true SNR, as the generator set it
                    snr_sum += e, snr_sq += e * e, snr_worst = std::max(snr_worst, std::abs(e)), snr_high = std::max(snr_high, e);
                }
                continue;
            }
            // A short reference at high SNR has sidelobes above the threshold, and the
            // first detection may be one of them. It must then be clearly weaker than
            // the strongest peak (in power: the two measure noise from different cells).
            EXPECT(top.state != outcome::no_detection && std::norm(r.amplitude) < std::norm(top.amplitude) / 2,
                   "%s: off truth by %.2f, %.2f sigma, snr %.2f (strongest %.2f)", name.c_str(),
                   (r.delay - t.s.tau) / r.delay_sigma, (r.freq_hz - t.s.freq) / r.freq_sigma_hz, r.snr_db,
                   top.snr_db);
        }
    // Detections of the signal must agree with each other: same data, same refinement.
    // Each carries the numerical error of the peak search, up to about one sigma at
    // very high SNR.
    for (std::size_t i = 1; i < got.size(); ++i) {
        const search_result &a = got[0], &b = got[i];
        // Above about 26 dB the reference's own sidelobes rival the noise, and the
        // noise estimate depends on which cells a method happened to visit; in a
        // small window there are few cells to measure it with.
        // The reference engine keeps a strong peak's full frequency sidelobes in its
        // row levels (block sums attenuate them), so its noise is not comparable.
        const bool exact_engine = b.stats.used == method::reference;
        const double snr_tol = t.snr < 26 && !exact_engine ? 4 : 1e9;
        EXPECT(near(t, a, b.delay, b.freq_hz, 2) && std::abs(a.snr_db - b.snr_db) < snr_tol,
               "%s vs %s: delay %.2f sigma, freq %.2f sigma, snr %.2f dB (%.2f, %.2f at %.2f, %.2f)", who[0].c_str(),
               who[i].c_str(), (a.delay - b.delay) / a.delay_sigma, (a.freq_hz - b.freq_hz) / a.freq_sigma_hz,
               a.snr_db - b.snr_db, a.snr_db, b.snr_db, a.delay, b.delay);
    }
}

/// Debugging aid: exact power, from the analytic waveform, at the points in
/// STRESS_PROBE ("tau,freq;tau,freq"), relative to the power at the truth.
void probe(const trial& t) {
    const char* spec = std::getenv("STRESS_PROBE");
    if (!spec) return;
    const auto power = [&](double tau, double freq) {
        const double whole = std::floor(tau), frac = tau - whole;
        cd sum = 0;
        double e = 0;
        for (std::size_t i = 0; i <= t.n; ++i) {
            const cd r = std::conj(t.w(double(i) - frac));
            e += std::norm(r);
            const long at = long(whole) + long(i);
            if (at < 0 || at >= long(t.x.size())) continue;
            sum += cd(t.x[std::size_t(at)].re, t.x[std::size_t(at)].im) * r *
                   std::polar(1.0, -2 * pi * freq * double(i));
        }
        return std::norm(sum) / e;
    };
    const double truth = power(t.s.tau, t.s.freq);
    std::printf("  probe: truth %.4f %.7f\n", t.s.tau, t.s.freq);
    for (std::string rest = spec; !rest.empty();) {
        const std::size_t end = rest.find(';');
        const std::string item = rest.substr(0, end);
        rest = end == std::string::npos ? "" : rest.substr(end + 1);
        double tau = 0, freq = 0;
        if (std::sscanf(item.c_str(), "%lf,%lf", &tau, &freq) == 2)
            std::printf("  probe: %.4f %.7f  %+.4f dB\n", tau, freq, 10 * std::log10(power(tau, freq) / truth));
    }
}

}  // namespace

int main(int argc, char** argv) {
    const unsigned first = argc > 1 ? unsigned(std::strtoul(argv[1], nullptr, 10)) : 1;
    const unsigned count = argc > 2 ? unsigned(std::strtoul(argv[2], nullptr, 10)) : 10;
    int bad_seeds = 0;
    for (unsigned seed = first; seed < first + count; ++seed) {
        const trial t = draw(seed);
        probe(t);
        int bad = 0;
        if (t.as_float) {
            std::vector<cf32> f;
            for (const cs16& v : t.x) f.push_back(cf32(v.re, v.im));
            run(seed, t, f, bad);
        } else {
            run(seed, t, t.x, bad);
        }
        bad_seeds += bad > 0;
    }
    std::printf("%s: %d of %u seeds failed; %zu runs with a false detection within 1 dB of the threshold\n",
                bad_seeds ? "FAIL" : "ok", bad_seeds, count, near_threshold);
    // Errors from the truth over the reported sigma, RMS: about 1 if the sigmas are right.
    if (scattered)
        std::printf("scatter over %zu detections: delay %.3f, frequency %.3f sigmas rms; snr error %.3f mean %.3f rms %.2f worst %.2f highest dB\n",
                    scattered, std::sqrt(scatter_t / double(scattered)), std::sqrt(scatter_f / double(scattered)),
                    snr_sum / double(scattered), std::sqrt(snr_sq / double(scattered)), snr_worst, snr_high);
    return bad_seeds ? 1 : 0;
}
