// Randomised differential test of the turbo decoder: every seed draws a block size,
// two constituent codes, an interleaver, termination, a layout (shuffled, punctured,
// repeated, with filler), metric sign and scale, algorithm, stopping rule, CRC,
// inversion groups, input type and wrap, then checks backends against the
// reference, int16 against float, repeatability and, at high SNR, correct decoding.
//
//   dsp_turbo_stress [first_seed [count]]
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <string>
#include <vector>

#include "dsp/turbo.hpp"
#include "encoder.hpp"

using namespace testing;
using dsp::backend;
using dsp::ring_view;
using dsp::status;
using namespace dsp::turbo;

namespace {

double uniform(std::mt19937& rng, double lo, double hi) {
    return std::uniform_real_distribution<double>(lo, hi)(rng);
}

/// A random recursive code whose feedback has both end taps, and parities that are
/// neither zero nor the feedback itself (that would only repeat the input).
constituent random_code(std::mt19937& rng) {
    constituent c;
    c.memory = 2 + rng() % (max_memory - 1);
    const std::uint32_t top = 1u << c.memory, all = (top << 1) - 1;
    c.feedback = 1 | top | (std::uint32_t(rng()) & all);
    c.parity_count = 1 + rng() % 2;
    for (unsigned j = 0; j < c.parity_count; ++j) {
        do c.parity[j] = (std::uint32_t(rng()) & all) | 1;
        while (c.parity[j] == c.feedback);
    }
    return c;
}

/// A code from primitive feedback polynomials, with parities tapping both ends:
/// what a turbo code is normally built from.
constituent good_code(std::mt19937& rng) {
    static const std::uint32_t primitive[][2] = {{0b111, 0}, {0b1101, 0b1011}, {0b10011, 0b11001},
                                                 {0b100101, 0b101001}, {0b1000011, 0b1100001}};
    constituent c;
    c.memory = 2 + rng() % (max_memory - 1);
    const auto* f = primitive[c.memory - 2];
    c.feedback = f[1] && rng() % 2 ? f[1] : f[0];
    const std::uint32_t top = 1u << c.memory;
    c.parity_count = 1 + rng() % 2;
    for (unsigned j = 0; j < c.parity_count; ++j) {
        do c.parity[j] = 1 | top | (std::uint32_t(rng()) & (top - 1));
        while (c.parity[j] == c.feedback);
    }
    return c;
}

const crc_config crcs[] = {
    {8, 0x07, 0, false, false, 0, true},
    {16, 0x1021, 0xFFFF, false, false, 0, true},
    {24, 0x864CFB, 0xB704CE, false, false, 0, true},
    {32, 0x04C11DB7, 0xFFFFFFFF, true, true, 0xFFFFFFFF, true},
};

struct trial {
    std::string what;
    config c;
    std::vector<std::uint32_t> interleaver;
    std::vector<slot> layout;
    bits block;
    std::vector<float> llr;  // in layout order, positive = 0, before any sign change
    std::uint32_t inverted = 0;
    bool strong = false, good = false;
    double rate = 0, ebn0 = 0;
};

trial draw(unsigned seed) {
    std::mt19937 rng(seed);
    trial t;
    config& c = t.c;
    c.block_size = 40 + rng() % 1500;
    t.good = rng() % 2;
    c.first = t.good ? good_code(rng) : random_code(rng);
    c.second = rng() % 3 ? (t.good ? good_code(rng) : random_code(rng)) : c.first;
    t.interleaver = random_interleaver(c.block_size, rng);
    c.ending = std::array<termination, 3>{termination::both, termination::first_only, termination::none}[rng() % 3];
    if (rng() % 2) {
        c.crc = crcs[rng() % 4];
        if (c.crc.reflect_in) c.block_size = (c.block_size - c.crc.width) / 8 * 8 + c.crc.width;
        t.interleaver = random_interleaver(c.block_size, rng);
    }
    c.interleaver = t.interleaver;
    // Layout: the standard one, punctured, then perhaps shuffled, with repetitions
    // and filler.
    const int punct = int(rng() % 3);
    const bits all = {1}, even = {1, 0}, odd = {0, 1}, third = {1, 0, 0};
    t.layout = punct == 0 ? make_layout(c) : punct == 1 ? make_layout(c, even, odd) : make_layout(c, third, third);
    if (rng() % 2) std::shuffle(t.layout.begin(), t.layout.end(), rng);
    for (int k = int(rng() % 3) * int(c.block_size / 10); k > 0; --k) t.layout.push_back(t.layout[rng() % t.layout.size()]);
    for (int k = int(rng() % 4); k > 0; --k)
        t.layout.insert(t.layout.begin() + long(rng() % t.layout.size()), slot{slot::stream::ignored, 0, 0, 0});
    if (rng() % 3 == 0) {
        c.inversion.groups = 1 + rng() % 2;
        c.inversion.ranked_count = 1 + rng() % (1u << c.inversion.groups);
        for (slot& s : t.layout) s.group = std::uint8_t(rng() % c.inversion.groups);
        t.inverted = std::uint32_t(rng() % (1u << c.inversion.groups));
    }
    c.layout = t.layout;
    c.sign = rng() % 2 ? metric_sign::positive_is_one : metric_sign::positive_is_zero;
    c.algo = rng() % 2 ? algorithm::max_log : algorithm::log_map;
    // From the seed, not the stream, so every other draw stays as it was.
    c.fixed_point = c.algo == algorithm::max_log && (seed * 2654435761u >> 13 & 1);
    c.max_iterations = 1 + rng() % 10;
    c.rule = std::array<convergence, 3>{convergence::none, convergence::stable_decisions,
                                        convergence::mean_reliability}[rng() % 3];
    c.stable_count = 1 + rng() % 4;
    c.reliability_target = uniform(rng, 5, 40);

    t.block.resize(c.block_size - c.crc.width);
    for (auto& b : t.block) b = rng() & 1;
    const std::uint64_t check = compute_crc(t.block, c.crc);
    for (unsigned i = 0; i < c.crc.width; ++i)
        t.block.push_back(check >> (c.crc.most_significant_first ? c.crc.width - 1 - i : i) & 1);
    std::size_t sent = 0;
    for (const slot& s : t.layout) sent += s.what != slot::stream::ignored;
    t.rate = double(c.block_size) / double(sent);
    double ebn0 = rng() % 3 ? uniform(rng, 7, 10) : uniform(rng, -1, 3);
    if (const char* force = std::getenv("STRESS_EBN0")) ebn0 = std::atof(force);
    // Strong: a good code must decode, given a CRC, enough iterations and a stopping
    // rule that cannot end it early (mean_reliability counts the channel's share, which
    // alone meets a modest target at this SNR; one stable half iteration is too few).
    t.ebn0 = ebn0;
    const bool patient = c.rule == convergence::none || (c.rule == convergence::stable_decisions && c.stable_count >= 3);
    t.strong = t.good && patient && ebn0 >= 7 && c.crc.width > 0 && c.max_iterations >= 4 &&
               (c.inversion.groups == 0 || c.inversion.exhaustive_fallback);
    t.llr = transmit(encode(c, t.block), ebn0, t.rate, rng);
    for (std::size_t i = 0; i < t.llr.size(); ++i) {
        if (t.layout[i].what == slot::stream::ignored) t.llr[i] = float(uniform(rng, -50, 50));
        if (t.inverted >> t.layout[i].group & 1) t.llr[i] = -t.llr[i];
    }
    char buf[300];
    std::snprintf(buf, sizeof buf,
                  "block %zu, %s codes m%u/%u p%u/%u, ending %d, crc %u, layout %zu (punct %d), groups %u (inv %u), %s, "
                  "%u iterations, rule %d, rate %.2f, Eb/N0 %.1f",
                  c.block_size, t.good ? "good" : "random", c.first.memory, c.second.memory, c.first.parity_count, c.second.parity_count,
                  int(c.ending), c.crc.width, t.layout.size(), punct, c.inversion.groups, t.inverted,
                  c.algo == algorithm::log_map ? "log-MAP" : c.fixed_point ? "max-log/16" : "max-log", c.max_iterations, int(c.rule), t.rate, ebn0);
    t.what = buf;
    return t;
}

int failures = 0;
std::size_t compared = 0, differ = 0, one_only = 0;
#define EXPECT(cond, ...)                                              \
    do {                                                               \
        if (!(cond)) {                                                 \
            ++failures, ++bad;                                         \
            std::printf("seed %u: %s: ", seed, t.what.c_str());        \
            std::printf(__VA_ARGS__);                                  \
            std::printf("\n");                                         \
        }                                                              \
    } while (0)

struct decoded {
    result r;
    bits candidate, accepted;
};

template <class T>
decoded decode(const plan& p, workspace& ws, const std::vector<T>& flat, std::size_t capacity, std::size_t start) {
    std::vector<T> ring(capacity);
    for (std::size_t i = 0; i < flat.size(); ++i) ring[(start + i) % capacity] = flat[i];
    decoded d;
    d.candidate.assign(p.info().payload_bits, 7), d.accepted.assign(p.info().payload_bits, 7);
    outputs o;
    o.candidate = d.candidate, o.accepted = d.accepted;
    d.r = p.decode(ring_view<T>::from_ring(ring.data(), capacity, start, flat.size()), o, {}, ws);
    return d;
}

bool same_decision(const result& a, const result& b) {
    return a.code == b.code && a.classification == b.classification && a.hypothesis == b.hypothesis;
}

void check(unsigned seed, trial& t, int& bad) {
    std::mt19937 rng(seed ^ 0x5bd1e995u);
    // Metrics: the sign the decoder is told, scaled for int16 when needed.
    std::vector<float> x = t.llr;
    if (t.c.sign == metric_sign::positive_is_one) for (float& v : x) v = -v;
    const float q = float(uniform(rng, 2, 40));  // int16 units per LLR unit
    std::vector<std::int16_t> xi;
    std::vector<float> xi_float;  // the same integers as float
    for (float v : x) {
        const auto s = std::int16_t(std::lrint(std::clamp(v * q, -32767.f, 32767.f)));
        xi.push_back(s), xi_float.push_back(float(s));
    }
    const std::size_t capacity = x.size() + rng() % 50, start = rng() % capacity;
    const bool payload_ok_needed = t.strong;
    const bits payload(t.block.begin(), t.block.end() - long(t.c.crc.width));

    std::optional<decoded> ref_float, ref_int;
    for (backend b : {backend::reference, backend::simd128, backend::avx2}) {
        if (!dsp::available(b)) continue;
        config c = t.c;
        c.simd = b;
        auto p = plan::prepare(c);
        EXPECT(bool(p), "prepare %s: %s", dsp::to_string(b), p.message());
        if (!p) return;
        auto ws = p->make_workspace();
        const decoded f = decode(*p, *ws, x, capacity, start);
        EXPECT(f.r.code == status::ok, "%s: %s %s", dsp::to_string(b), dsp::to_string(f.r.code), f.r.message);
        // Repeatable.
        const decoded again = decode(*p, *ws, x, capacity, start);
        EXPECT(same_decision(f.r, again.r) && f.candidate == again.candidate &&
                   f.r.half_iterations == again.r.half_iterations,
               "%s: second decode differs", dsp::to_string(b));
        if (payload_ok_needed)
            EXPECT(f.r.classification == verdict::accepted && f.accepted == payload && f.r.hypothesis == t.inverted,
                   "%s: %s, hypothesis %u, %zu half iterations", dsp::to_string(b), to_string(f.r.classification),
                   f.r.hypothesis, std::size_t(f.r.half_iterations));
        // int16 metrics decode exactly as the same integers given as float.
        config ci = c;
        ci.metric_scale = c.metric_scale / q;
        auto pi = plan::prepare(ci);
        auto wsi = pi->make_workspace();
        const decoded di = decode(*pi, *wsi, xi, capacity, start);
        const decoded df = decode(*pi, *wsi, xi_float, capacity, start);
        EXPECT(same_decision(di.r, df.r) && di.candidate == df.candidate && di.r.half_iterations == df.r.half_iterations,
               "%s: int16 and float of the same values differ", dsp::to_string(b));
        if (!ref_float) {
            ref_float = f, ref_int = di;
            continue;
        }
        // Against the reference backend. A decision can rest on a near tie (a CRC
        // passing one half iteration earlier, a stopping measure at its target, a bit
        // with a log-likelihood ratio near zero), and float and double then part, at
        // any SNR. So: blocks both decode correctly carry the same bits and iteration
        // counts within two half iterations; every other difference is counted.
        const auto correct = [&](const decoded& d) {
            return (d.r.classification == verdict::accepted || d.r.classification == verdict::converged) &&
                   d.candidate == payload;
        };
        for (const auto& [mine, theirs] : {std::pair{&f, &*ref_float}, std::pair{&di, &*ref_int}}) {
            EXPECT(mine->r.code == theirs->r.code, "%s: status differs", dsp::to_string(b));
            ++compared;
            const bool same = same_decision(mine->r, theirs->r) && mine->candidate == theirs->candidate &&
                              mine->r.half_iterations == theirs->r.half_iterations;
            differ += !same;
            if (correct(*mine) != correct(*theirs)) ++one_only;
            if (correct(*mine) && correct(*theirs))
                EXPECT(std::abs(int(mine->r.half_iterations) - int(theirs->r.half_iterations)) <= 2,
                       "%s: %u half iterations; reference %u", dsp::to_string(b), mine->r.half_iterations,
                       theirs->r.half_iterations);
            if (t.c.crc.width >= 16 && mine->r.classification == verdict::accepted &&
                theirs->r.classification == verdict::accepted)
                EXPECT(mine->candidate == theirs->candidate, "%s: both accepted, bits differ", dsp::to_string(b));
        }
    }
}

}  // namespace

int main(int argc, char** argv) {
    const unsigned first = argc > 1 ? unsigned(std::strtoul(argv[1], nullptr, 10)) : 1;
    const unsigned count = argc > 2 ? unsigned(std::strtoul(argv[2], nullptr, 10)) : 10;
    int bad_seeds = 0;
    for (unsigned seed = first; seed < first + count; ++seed) {
        trial t = draw(seed);
        int bad = 0;
        check(seed, t, bad);
        bad_seeds += bad > 0;
    }
    std::printf("%s: %d of %u seeds failed; against the reference backend %zu of %zu decodes differed, %zu "
                "decoded correctly by one only\n",
                bad_seeds ? "FAIL" : "ok", bad_seeds, count, differ, compared, one_only);
    return bad_seeds ? 1 : 0;
}
