// Randomised differential test of despreading and tracking: every seed draws codes,
// regions, modulation, lags, loop settings, channel and input type, then checks
// backends against the reference, cut-and-resume against one run, repeatability and,
// where the channel allows it, error-free decoding.
//
//   dsp_despread_stress [first_seed [count]]
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "dsp/despread.hpp"
#include "signal.hpp"

// Reported SNR less the true one, by true SNR from 10 dB in 5 dB steps.
// Reported SNR less the channel's symbol SNR, by loops (none, timing, carrier, both)
// and by channel SNR.
double snr_err[4][5] = {}, snr_sq[4][5] = {};
std::size_t snr_n[4][5] = {};

using namespace testing;
using dsp::backend;
using dsp::cf32;
using dsp::cs16;
using dsp::ring_view;
using dsp::status;
using namespace dsp::despread;

namespace {

double uniform(std::mt19937& rng, double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}
template <class T>
T pick(std::mt19937& rng, std::initializer_list<T> v) {
    return v.begin()[rng() % v.size()];
}

struct trial {
    std::string what;
    signal s;
    config c;
    std::vector<region> regions;
    std::vector<std::uint8_t> bits;  // the transmitted data bits, in order
    state start;
    bool as_int = false, judge_errors = false;
    double effective_db = 0;  // symbol SNR less the losses no loop removes
    double symbol_db = 0;     // the channel's symbol SNR
    int loops = 0;            // 2 for the carrier loop, + 1 for the timing loop
    std::size_t capacity = 0, offset = 0;
    std::vector<std::size_t> cuts;  // in samples
};

trial draw(unsigned seed) {
    std::mt19937 rng(seed);
    trial t;
    signal& s = t.s;
    s.chips = pick<std::size_t>(rng, {8, 16, 31, 64, 100, 128, 255});
    s.per_chip = 1 + rng() % 6;
    s.sequences = 1 + rng() % 8;
    s.symbols = 40 + rng() % 500;
    s.make_code(rng);
    const bool qpsk = rng() % 2;
    // Regions: optional training first, then a few of either kind.
    std::size_t left = s.symbols;
    if (rng() % 3) {
        const std::size_t n = std::min(left, std::size_t(1 + rng() % 40));
        t.regions.push_back({region::kind::training, n}), left -= n;
    }
    while (left > 0) {
        const std::size_t n = rng() % 3 == 0 ? left : std::min(left, std::size_t(1 + rng() % 200));
        const region::kind k = rng() % 4 == 0 ? region::kind::training : region::kind::data;
        t.regions.push_back({k, n}), left -= n;
    }
    std::size_t sym = 0;
    for (const region& r : t.regions)
        for (std::size_t i = 0; i < r.symbols; ++i, ++sym) {
            if (r.what == region::kind::training) {
                s.data.push_back(1);
                continue;
            }
            const bool a = rng() & 1, b = rng() & 1;
            if (qpsk) {
                s.data.push_back(cd(a ? -1 : 1, b ? -1 : 1) / std::sqrt(2.0));
                t.bits.push_back(a), t.bits.push_back(b);
            } else {
                s.data.push_back(a ? -1 : 1);
                t.bits.push_back(a);
            }
        }
    const double period = double(s.chips * s.per_chip);
    s.amplitude = uniform(rng, 200, 3000);
    const double symbol_snr_db = rng() % 4 == 0 ? uniform(rng, -5, 10) : uniform(rng, 14, 30);
    // Symbol SNR = amplitude^2 * period / noise^2.
    s.noise = s.amplitude * std::sqrt(period / std::pow(10.0, symbol_snr_db / 10));
    s.phase = uniform(rng, -3, 3);
    const bool carrier = rng() % 4 != 0, timing = s.per_chip >= 2 && rng() % 3 != 0;
    // Rotation per symbol and drift the loops can follow.
    s.frequency = carrier ? uniform(rng, -0.03, 0.03) / period : 0;
    s.drift = timing ? uniform(rng, -3e-5, 3e-5) : 0;
    // Past any lag's lookbehind; close to a whole sample, since without a timing loop
    // (or with one sample per chip) a fractional offset is a real loss.
    s.start = double(10 + rng() % 50) + uniform(rng, -0.15, 0.15);

    config& c = t.c;
    c.sequence_count = s.sequences, c.chips_per_symbol = s.chips, c.samples_per_chip = s.per_chip;
    c.mod = qpsk ? modulation::qpsk : modulation::bpsk;
    c.lags[0] = 0, c.lag_count = 1;
    int d = 0;
    if (s.per_chip >= 2) {
        d = 1 + int(rng() % (s.per_chip - 1));
        c.lags[1] = -d, c.lags[2] = d, c.lag_count = 3;
    }
    while (c.lag_count < max_lags && rng() % 3 == 0) {  // extra lags, unique
        const int l = int(rng() % 13) - 6;
        bool dup = false;
        for (std::size_t i = 0; i < c.lag_count; ++i) dup |= c.lags[i] == l;
        if (!dup) c.lags[c.lag_count++] = l;
    }
    c.carrier_bandwidth = carrier ? uniform(rng, 0.005, 0.05) : 0;
    c.carrier_damping = uniform(rng, 0.5, 1.0);
    if (timing) {
        c.timing_bandwidth = uniform(rng, 0.005, 0.05);
        c.early_lag = -d, c.late_lag = d;
        // Half the runs derive the scale from the chips (per_chip - d, corrected for
        // the code's own correlation).
        c.timing_error_scale = rng() % 2 ? double(s.per_chip) - d : 0;
        // Half the runs with the carrier loop use the coherent detector.
        if (carrier && rng() % 2) c.detector = timing_detector::coherent;
    }
    c.soft_scale = float(uniform(rng, 0.1, 4));
    c.soft_polarity = rng() % 2 ? polarity::positive_is_one : polarity::positive_is_zero;

    t.start.sample = std::int64_t(std::lround(s.start));
    t.start.phase = s.phase + uniform(rng, -0.2, 0.2);
    t.start.frequency = s.frequency;
    // Error-free decoding is expected with a clean channel and the loops a channel needs.
    // A first-order loop of noise bandwidth B (per symbol) trails a delay ramp of r
    // samples per symbol by about r / (4 B). With chips of T samples and lags +-d the
    // normalised early-late detector is linear for errors below min(d, T - d).
    const double ramp = std::abs(s.drift) * period;
    const double linear = std::min(double(d), double(s.per_chip) - d);
    // The error is also clamped (timing_error_clamp), which caps the loop's speed.
    const bool follows = !timing || ramp / (4 * c.timing_bandwidth) < 0.5 * std::min(linear, c.timing_error_clamp);
    // Despreading on whole samples loses up to about 3 dB between adjustments at two
    // samples per chip, so a tracked channel needs more margin.
    const double needed = timing || s.drift != 0 ? 20 : 14;
    // Losses no loop removes: without the carrier loop the starting phase error stays
    // (on QPSK it moves the points towards a decision boundary); without the timing
    // loop the fractional start offset stays.
    const double phase_error = std::abs(t.start.phase - s.phase);
    const double kept = (carrier ? 1 : qpsk ? std::sin(pi / 4 - phase_error) / std::sin(pi / 4) : std::cos(phase_error)) *
                        (timing ? 1 : 1 - std::abs(s.start - std::round(s.start)) / double(s.per_chip));
    const double effective_db = t.effective_db = symbol_snr_db + 20 * std::log10(kept);
    t.symbol_db = symbol_snr_db, t.loops = (carrier ? 2 : 0) + (timing ? 1 : 0);
    t.judge_errors = effective_db >= needed && (carrier || s.frequency == 0) && (timing || s.drift == 0) && follows &&
                     t.regions.front().what == region::kind::training;
    t.as_int = rng() % 2;
    char buf[300];
    std::snprintf(buf, sizeof buf,
                  "chips %zu x %zu, %zu seqs, %zu symbols in %zu regions, %s, %zu lags (d %d), carrier %.3f, timing %.3f, "
                  "snr %.1f dB, freq %.2e, drift %.1e, %s",
                  s.chips, s.per_chip, s.sequences, s.symbols, t.regions.size(), qpsk ? "qpsk" : "bpsk", c.lag_count,
                  d, c.carrier_bandwidth, c.timing_bandwidth, symbol_snr_db, s.frequency, s.drift,
                  t.as_int ? "int16" : "float");
    t.what = buf;
    return t;
}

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

struct run_out {
    result r;
    std::vector<cf32> symbols, lags;
    std::vector<float> soft;
    std::vector<std::uint8_t> hard;
    std::vector<adjustment> moves;
};

template <class T>
run_out run_one(const plan& p, workspace& ws, const ring_view<T>& x, const state& st, std::size_t lag_count) {
    const plan_info& i = p.info();
    run_out o;
    o.symbols.assign(i.symbols, {}), o.lags.assign(i.symbols * lag_count, {});
    o.soft.assign(i.bits, 0), o.hard.assign(i.bits, 9), o.moves.assign(256, {});
    outputs out;
    out.symbols = o.symbols, out.lag_values = o.lags, out.soft = o.soft, out.hard = o.hard, out.adjustments = o.moves;
    o.r = p.run(x, st, out, {}, ws);
    return o;
}

template <class T>
void check(unsigned seed, const trial& t, const std::vector<T>& flat, int& bad) {
    std::vector<T> ring(t.capacity);
    for (std::size_t i = 0; i < flat.size(); ++i) ring[(t.offset + i) % t.capacity] = flat[i];
    const auto view = ring_view<T>::from_ring(ring.data(), t.capacity, t.offset, flat.size());

    config c = t.c;
    c.chips = t.s.code, c.regions = t.regions;
    std::optional<run_out> want;
    for (backend b : {backend::reference, backend::simd128, backend::avx2}) {
        if (!dsp::available(b)) continue;
        c.simd = b;
        auto p = plan::prepare(c);
        EXPECT(bool(p), "prepare %s: %s", dsp::to_string(b), p.message());
        if (!p) return;
        auto ws = p->make_workspace();
        const run_out o = run_one(*p, *ws, view, t.start, c.lag_count);
        const result& r = o.r;
        EXPECT(r.code == status::ok, "%s: %s %s", dsp::to_string(b), dsp::to_string(r.code), r.message);
        EXPECT(r.symbols == t.s.symbols && r.bits == t.bits.size(), "%s: %zu symbols %zu bits", dsp::to_string(b),
               r.symbols, r.bits);
        bool finite = true;
        for (float v : o.soft) finite &= std::isfinite(v);
        EXPECT(finite, "%s: non-finite soft value", dsp::to_string(b));
        // Repeatable.
        const run_out again = run_one(*p, *ws, view, t.start, c.lag_count);
        EXPECT(again.soft == o.soft && again.r.final.phase == r.final.phase, "%s: second run differs",
               dsp::to_string(b));
        if (t.judge_errors) {
            int errors = 0;
            // Hard bits are the bits whatever the polarity; it signs the soft values.
            for (std::size_t i = 0; i < t.bits.size(); ++i) errors += o.hard[i] != t.bits[i];
            EXPECT(errors == 0, "%s: %d bit errors of %zu, snr %.1f lock %.2f", dsp::to_string(b), errors,
                   t.bits.size(), r.snr_db, r.phase_lock);
            if (b == backend::reference) {  // reported SNR against the truth, once per trial
                const double e = double(r.snr_db) - t.symbol_db;
                const int bin = std::clamp(int((t.symbol_db - 10) / 5), 0, 4);
                snr_err[t.loops][bin] += e, snr_sq[t.loops][bin] += e * e, ++snr_n[t.loops][bin];
            }
        }
        if (std::getenv("STRESS_VERBOSE") && !want) {
            const double a = r.amplitude;
            for (std::size_t i = 0; i < r.symbols; ++i)
                if (std::abs(o.symbols[i]) < 0.6 * a || std::abs(o.symbols[i]) > 1.4 * a)
                    std::printf("  symbol %zu: |%.1f| of %.1f\n", i, std::abs(o.symbols[i]), a);
            for (std::size_t i = 0; i < std::min<std::size_t>(r.adjustments, o.moves.size()); ++i)
                std::printf("  adjust after %u by %d\n", o.moves[i].symbol, o.moves[i].samples);
        }
        if (!want) {
            want = o;
            continue;
        }
        // Against the reference backend.
        const run_out& w = *want;
        EXPECT(r.code == w.r.code && r.adjustments == w.r.adjustments && r.final.sample == w.r.final.sample,
               "%s: %zu adjustments, end %lld; reference %zu, %lld", dsp::to_string(b), r.adjustments,
               (long long)r.final.sample, w.r.adjustments, (long long)w.r.final.sample);
        bool same_moves = true;
        for (std::size_t i = 0; i < std::min<std::size_t>(r.adjustments, o.moves.size()); ++i)
            same_moves &= o.moves[i].symbol == w.moves[i].symbol && o.moves[i].samples == w.moves[i].samples;
        EXPECT(same_moves, "%s: adjustments differ", dsp::to_string(b));
        // Soft values agree; hard bits agree wherever the soft value is not tiny.
        double energy = 0;
        for (float v : w.soft) energy += double(v) * v;
        // Noise-sized soft values at low SNR carry the same relative error.
        const double scale = std::max(t.s.amplitude * double(c.soft_scale),
                                      w.soft.empty() ? 0.0 : std::sqrt(energy / double(w.soft.size())));
        double worst = 0;
        std::size_t flips = 0;
        for (std::size_t i = 0; i < o.soft.size(); ++i) {
            worst = std::max(worst, double(std::abs(o.soft[i] - w.soft[i])));
            if (o.hard[i] != w.hard[i] && std::abs(w.soft[i]) > 1e-3 * scale) ++flips;
        }
        EXPECT(worst < 2e-4 * scale && flips == 0, "%s: soft differs by %.3g of the amplitude, %zu firm bits differ",
               dsp::to_string(b), worst / scale, flips);
    }

    // Cut at random sample counts and continue on a later view, as a ring buffer
    // would supply it: identical to one run.
    c.simd = backend::automatic;
    auto p = plan::prepare(c);
    auto ws = p->make_workspace();
    const run_out whole = run_one(*p, *ws, view, t.start, c.lag_count);
    std::vector<float> soft;
    state st = t.start;
    std::int64_t base = 0;
    std::size_t adjustments = 0, symbols = 0;
    std::vector<std::size_t> cuts = t.cuts;
    cuts.push_back(flat.size());
    for (std::size_t cut : cuts) {
        if (std::int64_t(cut) <= base) continue;
        const auto part = view.subview(std::size_t(base), cut - std::size_t(base));
        const run_out o = run_one(*p, *ws, part, st, c.lag_count);
        EXPECT(o.r.code == status::ok || o.r.code == status::insufficient_input, "cut %zu: %s", cut,
               dsp::to_string(o.r.code));
        soft.insert(soft.end(), o.soft.begin(), o.soft.begin() + long(o.r.bits));
        adjustments += o.r.adjustments, symbols += o.r.symbols;
        st = o.r.final;
        const std::int64_t next = base + std::max<std::int64_t>(0, st.sample - 1 - std::int64_t(p->info().lookbehind));
        st.sample -= next - base;
        base = next;
        if (o.r.code == status::ok) break;
    }
    EXPECT(symbols == whole.r.symbols && adjustments == whole.r.adjustments && soft == whole.soft,
           "resume: %zu symbols, %zu adjustments, soft %s; whole %zu, %zu", symbols, adjustments,
           soft == whole.soft ? "same" : "differs", whole.r.symbols, whole.r.adjustments);
    EXPECT(st.phase == whole.r.final.phase && st.sample + base == whole.r.final.sample, "resume: final state differs");
}

}  // namespace

int main(int argc, char** argv) {
    const unsigned first = argc > 1 ? unsigned(std::strtoul(argv[1], nullptr, 10)) : 1;
    const unsigned count = argc > 2 ? unsigned(std::strtoul(argv[2], nullptr, 10)) : 10;
    int bad_seeds = 0;
    for (unsigned seed = first; seed < first + count; ++seed) {
        trial t = draw(seed);
        std::mt19937 rng(seed * 7919u + 1);
        const std::vector<cf32> x = t.s.render(rng);
        t.capacity = x.size() + (rng() % 2 ? 0 : std::size_t(rng() % 1000));
        t.offset = std::size_t(rng() % t.capacity);
        for (int k = int(rng() % 4); k > 0; --k) t.cuts.push_back(std::size_t(rng() % x.size()));
        std::sort(t.cuts.begin(), t.cuts.end());
        int bad = 0;
        if (t.as_int) {
            check(seed, t, to_int16(x), bad);
        } else {
            check(seed, t, x, bad);
        }
        bad_seeds += bad > 0;
    }
    std::printf("%s: %d of %u seeds failed\n", bad_seeds ? "FAIL" : "ok", bad_seeds, count);
    // Reported SNR less the channel's symbol SNR, on runs judged for bit errors (clean
    // ones), by the loops that ran.
    const char* const bins[] = {"< 15", "15-20", "20-25", "25-30", ">= 30"};
    const char* const loops[] = {"no loops", "timing loop", "carrier loop", "both loops"};
    for (int j = 0; j < 4; ++j)
        for (int k = 0; k < 5; ++k)
            if (snr_n[j][k])
                std::printf("snr %s, channel %s dB: %zu runs, reported minus channel %.2f mean, %.2f rms dB\n",
                            loops[j], bins[k], snr_n[j][k], snr_err[j][k] / double(snr_n[j][k]),
                            std::sqrt(snr_sq[j][k] / double(snr_n[j][k])));
    return bad_seeds ? 1 : 0;
}
