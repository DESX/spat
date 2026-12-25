#include <cmath>
#include <cstdlib>
#include <limits>
#include <optional>
#include <string>
#include <thread>

#include "check.hpp"
#include "count_allocations.hpp"
#include "dsp/aligned.hpp"
#include "dsp/turbo.hpp"
#include "encoder.hpp"
#include "trellis.hpp"

using namespace testing;
using namespace dsp::turbo;
using dsp::backend;
using dsp::ring_view;
using dsp::status;

namespace {

const crc_config crc16 = {16, 0x1021, 0xFFFF, false, false, 0, true};

std::vector<backend> backends() {
    std::vector<backend> out;
    for (backend b : {backend::reference, backend::simd128})
        if (dsp::available(b)) out.push_back(b);
    return out;
}

/// A config with its storage, a prepared plan and room for every output.
struct bench {
    config c;
    std::vector<std::uint32_t> interleaver;
    std::vector<slot> layout;
    std::optional<plan> p;
    std::optional<workspace> ws;
    bits candidate, accepted;
    std::vector<float> reliability;

    explicit bench(std::size_t n, std::mt19937& rng) : interleaver(random_interleaver(n, rng)) { c.block_size = n; }
    /// Copies the setup only; call prepare on the copy.
    bench(const bench& o) : c(o.c), interleaver(o.interleaver), layout(o.layout) {}
    void prepare() {
        if (layout.empty()) layout = make_layout(c);
        c.interleaver = interleaver, c.layout = layout;
        auto made = plan::prepare(c);
        if (!made) std::printf("plan: %s\n", made.message()), std::abort();
        p = *made;
        ws.emplace(std::move(*p->make_workspace()));
        candidate.assign(p->info().payload_bits, 7), accepted.assign(p->info().payload_bits, 7);
        reliability.assign(c.block_size, 0);
    }
    outputs out() {
        outputs o;
        o.candidate = candidate, o.accepted = accepted, o.reliabilities = reliability;
        return o;
    }
    template <class T>
    result decode(const std::vector<T>& x) { return p->decode(ring_view<T>(x), out(), {}, *ws); }

    /// Random payload followed by its CRC.
    bits block(std::mt19937& rng) const {
        bits b(c.block_size - c.crc.width);
        for (auto& v : b) v = rng() & 1;
        const std::uint64_t check = compute_crc(b, c.crc);
        for (unsigned i = 0; i < c.crc.width; ++i)
            b.push_back(check >> (c.crc.most_significant_first ? c.crc.width - 1 - i : i) & 1);
        return b;
    }
    bits payload(const bits& b) const { return bits(b.begin(), b.begin() + long(p->info().payload_bits)); }
};

void test_crc() {
    bits text;
    for (char ch : std::string("123456789"))
        for (int i = 7; i >= 0; --i) text.push_back(ch >> i & 1);
    // Published check values of widely used parametrisations.
    struct { crc_config c; std::uint64_t check; } cases[] = {
        {{16, 0x1021, 0xFFFF, false, false, 0, true}, 0x29B1},
        {{16, 0x1021, 0, false, false, 0, true}, 0x31C3},
        {{16, 0x8005, 0, true, true, 0, true}, 0xBB3D},
        {{32, 0x04C11DB7, 0xFFFFFFFF, true, true, 0xFFFFFFFF, true}, 0xCBF43926},
        {{8, 0x07, 0, false, false, 0, true}, 0xF4},
        {{24, 0x864CFB, 0xB704CE, false, false, 0, true}, 0x21CF02},
        {{64, 0x42F0E1EBA9EA3693, 0, false, false, 0, true}, 0x6C40DF5F0B497347},
    };
    for (const auto& k : cases)
        CHECK(compute_crc(text, k.c) == k.check, "width %u: %llx", k.c.width, (unsigned long long)compute_crc(text, k.c));
    CHECK(compute_crc(text, {}) == 0);
}

/// The recursions against a sum over every possible input sequence.
void test_recursion() {
    std::mt19937 rng(1);
    std::normal_distribution<double> g(0, 2);
    constituent two = {2, 0b111, {0b101}, 1}, three, wide = {3, 0b1101, {0b1011, 0b1111}, 2}, four = {4, 0b11001, {0b10111}, 1};
    for (const constituent& c : {two, three, wide, four})
        for (bool terminated : {true, false})
            for (bool exact : {true, false}) {
                const std::size_t n = 11, steps = n + (terminated ? c.memory : 0);
                const trellis t(c);
                std::vector<double> in(steps), post(n), alpha((steps + 1) * t.states);
                std::vector<std::vector<double>> par(c.parity_count, std::vector<double>(steps));
                for (auto& v : in) v = g(rng);
                for (auto& p : par) for (auto& v : p) v = g(rng);
                siso_args<double> a{&t, steps, n, terminated, exact, in.data(), {}, post.data(), alpha.data()};
                for (unsigned j = 0; j < c.parity_count; ++j) a.parity[j] = par[j].data();
                siso_scalar(a);

                std::vector<double> sum[2] = {std::vector<double>(n, -1e300), std::vector<double>(n, -1e300)};
                double best = -1e300;
                for (unsigned word = 0; word < 1u << n; ++word) {
                    bits u;
                    for (std::size_t i = 0; i < n; ++i) u.push_back(word >> i & 1);
                    const encoded e = encode_one(c, u, terminated);
                    double m = 0;
                    for (std::size_t k = 0; k < steps; ++k) {
                        m += in[k] * (e.input[k] ? -0.5 : 0.5);
                        for (unsigned j = 0; j < c.parity_count; ++j) m += par[j][k] * (e.parity[j][k] ? -0.5 : 0.5);
                    }
                    best = std::max(best, m);
                    for (std::size_t i = 0; i < n; ++i) {
                        double& s = sum[u[i]][i];
                        const double top = std::max(s, m);
                        s = exact ? top + std::log1p(std::exp(-std::abs(s - m))) : top;
                    }
                }
                for (std::size_t i = 0; i < n; ++i)
                    CHECK(std::abs(post[i] - (sum[0][i] - sum[1][i])) < 1e-9, "memory %u bit %zu: %g %g", c.memory, i,
                          post[i], sum[0][i] - sum[1][i]);
                a.posterior = nullptr, a.exact = false;
                CHECK(std::abs(siso_scalar(a) - best) < 1e-9);
            }

    // SIMD against scalar double, 8 to 64 states.
    const constituent five = {5, 0b110101, {0b101111}, 1}, six = {6, 0b1011011, {0b1111001, 0b1100101}, 2};
    for (const constituent& c : {three, wide, four, five, six}) {
        const trellis t(c);
        const siso_fn<float> fast = siso_simd(t.states);
        if (!fast) continue;
        for (std::size_t n : {1, 15, 16, 17, 500})
            for (bool terminated : {true, false})
                for (bool exact : {true, false})
                    for (double size : {1.0, 30.0}) {
                        const std::size_t steps = n + (terminated ? c.memory : 0);
                        std::vector<double> in(steps), post(n), alpha((steps + 1) * t.states);
                        std::vector<float> inf(steps), postf(n), parf[max_parity];
                        dsp::aligned_vector<float> alphaf((steps + 1) * t.states);
                        std::vector<double> par[max_parity];
                        siso_args<double> a{&t, steps, n, terminated, exact, in.data(), {}, post.data(), alpha.data()};
                        siso_args<float> f{&t, steps, n, terminated, exact, inf.data(), {}, postf.data(), alphaf.data()};
                        for (std::size_t k = 0; k < steps; ++k) inf[k] = float(size * g(rng)), in[k] = inf[k];
                        for (unsigned j = 0; j < c.parity_count; ++j) {
                            for (std::size_t k = 0; k < steps; ++k)
                                parf[j].push_back(float(size * g(rng))), par[j].push_back(parf[j][k]);
                            a.parity[j] = par[j].data(), f.parity[j] = parf[j].data();
                        }
                        siso_scalar(a), fast(f);
                        double worst = 0;
                        for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::abs(post[i] - double(postf[i])));
                        CHECK(worst < (exact ? 0.02 : 1e-3) * std::max(1.0, size / 5), "states %zu n %zu exact %d size %g: %g",
                              t.states, n, exact, size, worst);
                        a.posterior = nullptr, f.posterior = nullptr, a.exact = f.exact = false;
                        const double want = siso_scalar(a);
                        CHECK(std::abs(fast(f) - want) < 1e-5 * (std::abs(want) + 10), "score %g %g", double(fast(f)), want);
                    }
    }
}

void test_clean() {
    std::mt19937 rng(2);
    const constituent two = {2, 0b111, {0b101}, 1}, four = {4, 0b11001, {0b10111, 0b11111}, 2}, three;
    for (std::size_t n : {24, 40, 333, 1024})
        for (const constituent& first : {three, two, four})
            for (auto ending : {termination::both, termination::first_only, termination::none})
                for (backend b : backends()) {
                    bench t(n, rng);
                    t.c.first = first, t.c.ending = ending, t.c.crc = crc16, t.c.simd = b;  // encoders may differ
                    t.prepare();
                    const bits block = t.block(rng);
                    const auto x = transmit(encode(t.c, block), 12, 1. / 3, rng);
                    const result r = t.decode(x);
                    CHECK(r && r.classification == verdict::accepted && t.accepted == t.payload(block) &&
                              t.candidate == t.accepted,
                          "n %zu memory %u %s: %s", n, first.memory, to_string(b), to_string(r.classification));
                    CHECK(r.half_iterations <= 2 && r.received_crc == r.computed_crc);
                    for (std::size_t i = 0; i < n; ++i) CHECK((t.reliability[i] < 0) == (block[i] != 0));
                }
}

/// Same statuses, bits and iteration counts as the double-precision reference, near
/// the threshold where iterations matter, for float and int16 metrics.
void test_backends() {
    std::mt19937 rng(3);
    int worked = 0, failed = 0;
    for (auto algo : {algorithm::log_map, algorithm::max_log}) {
        bench ref(512, rng);
        ref.c.algo = algo, ref.c.crc = crc16;
        bench fast = ref;
        ref.c.simd = backend::reference;
        ref.prepare(), fast.prepare();
        bench coarse = ref;
        coarse.c.simd = backend::automatic, coarse.c.metric_scale = 1 / 256.;
        coarse.prepare();
        bench coarse_ref = coarse;
        coarse_ref.c.simd = backend::reference;
        coarse_ref.prepare();
        for (int i = 0; i < 60; ++i) {
            const bits block = ref.block(rng);
            const auto x = transmit(encode(ref.c, block), 0.9, 1. / 3, rng);
            const result a = ref.decode(x), b = fast.decode(x);
            CHECK(a.classification == b.classification, "block %d", i);
            (a.classification == verdict::accepted ? worked : failed)++;
            if (a.classification != verdict::accepted) continue;  // a diverging decoder is chaotic
            CHECK(ref.candidate == fast.candidate && a.half_iterations == b.half_iterations, "block %d: %u %u", i,
                  a.half_iterations, b.half_iterations);
            for (std::size_t k = 0; k < x.size() && k < 512; ++k)
                CHECK(std::abs(ref.reliability[k] - fast.reliability[k]) < 0.05f * (1 + std::abs(ref.reliability[k])));
            std::vector<std::int16_t> q;
            for (float v : x) q.push_back(std::int16_t(std::lrint(std::clamp(v * 256, -32768.f, 32767.f))));
            const result c = coarse.decode(q), d = coarse_ref.decode(q);
            CHECK(c.classification == d.classification && c.half_iterations == d.half_iterations &&
                  coarse.candidate == coarse_ref.candidate);
        }
    }
    CHECK(worked > 60, "worked %d, failed %d", worked, failed);
}

/// 16-bit max-log against float max-log: the same decisions but for rare blocks, close
/// reliabilities, and nothing changed where it does not apply.
void test_fixed_point() {
    std::mt19937 rng(23);
    int both = 0, differ = 0, only_float = 0, only_fixed = 0;
    for (unsigned parities : {1u, 2u}) {
        bench flt(1024, rng);
        flt.c.algo = algorithm::max_log, flt.c.crc = crc16;
        flt.c.first.parity_count = flt.c.second.parity_count = parities;
        flt.c.first.parity[1] = flt.c.second.parity[1] = 0b1111;
        bench fix = flt;
        fix.c.fixed_point = true;
        flt.prepare(), fix.prepare();
        const double rate = 1.0 / (1 + 2 * parities);
        for (int i = 0; i < 150; ++i) {
            const bits block = flt.block(rng);
            const auto x = transmit(encode(flt.c, block), parities == 1 ? 0.9 : 0.6, rate, rng);
            const result a = flt.decode(x), b = fix.decode(x);
            const bool ok_a = a.classification == verdict::accepted, ok_b = b.classification == verdict::accepted;
            only_float += ok_a && !ok_b, only_fixed += ok_b && !ok_a;
            if (!ok_a || !ok_b) continue;
            ++both;
            CHECK(flt.accepted == fix.accepted, "block %d", i);
            differ += a.half_iterations != b.half_iterations;
        }
        // One iteration: the outputs differ by the quantisation alone. (Over many,
        // that feeds back like any rounding difference; the decisions above agree.)
        flt.c.max_iterations = fix.c.max_iterations = 1;
        flt.c.rule = fix.c.rule = convergence::none;
        flt.prepare(), fix.prepare();
        for (int i = 0; i < 20; ++i) {
            const auto x = transmit(encode(flt.c, flt.block(rng)), 0.9, rate, rng);
            flt.decode(x), fix.decode(x);
            double top = 0, worst = 0;
            for (float r : flt.reliability) top = std::max(top, double(std::abs(r)));
            for (std::size_t k = 0; k < 1024; ++k)
                worst = std::max(worst, std::abs(flt.reliability[k] - fix.reliability[k]) / top);
            CHECK(worst < 0.01, "block %d: reliabilities differ by %.4f of the largest", i, worst);
        }
    }
    std::printf("  fixed point: %d decoded by both (%d in other iteration counts), %d by float only, %d by fixed only\n",
                both, differ, only_float, only_fixed);
    CHECK(both > 200 && only_float + only_fixed <= 6 && differ <= 20);

    // Known bits given as metrics far above the rest (here 10^4 against +-1) must not
    // set the 16-bit scale: every other metric would round to 0. With a CRC whose
    // initial value is 0 the all-zero block that then comes out would pass it.
    {
        const crc_config zero_start = {16, 0x1021, 0, false, false, 0, true};
        bench f(1024, rng);
        f.c.algo = algorithm::max_log, f.c.crc = zero_start;
        bench g = f;
        g.c.fixed_point = true;
        f.prepare(), g.prepare();
        int wrong[2] = {}, false_accepts[2] = {};
        for (int known : {1, 16})
            for (int i = 0; i < 20; ++i) {
                bits u(1024 - 16);
                for (auto& b : u) b = rng() & 1;
                std::fill(u.begin(), u.begin() + known, 0);
                const std::uint64_t check = compute_crc(u, zero_start);
                for (int j = 15; j >= 0; --j) u.push_back(check >> j & 1);
                std::normal_distribution<double> noise;
                std::vector<float> x;
                for (auto b : encode(f.c, u)) x.push_back(float((b ? -1 : 1) + 0.5 * noise(rng)));
                for (int j = 0; j < known; ++j) x[std::size_t(3 * j)] = 1e4f;  // systematic metric of bit j
                bench* both[2] = {&f, &g};
                for (int v = 0; v < 2; ++v) {
                    const result r = both[v]->decode(x);
                    const bool right = both[v]->accepted == both[v]->payload(u);
                    wrong[v] += !right, false_accepts[v] += r.classification == verdict::accepted && !right;
                }
            }
        std::printf("  known bits at 1e4: wrong blocks float %d, fixed %d; accepted with wrong bits %d, %d\n", wrong[0],
                    wrong[1], false_accepts[0], false_accepts[1]);
        CHECK(wrong[0] == 0 && wrong[1] == 0 && false_accepts[0] == 0 && false_accepts[1] == 0);
    }

    // A 16-state code has no 16-bit path: identical to float.
    bench flt(512, rng);
    flt.c.algo = algorithm::max_log, flt.c.first.memory = flt.c.second.memory = 4;
    flt.c.first.feedback = flt.c.second.feedback = 0b10011, flt.c.first.parity[0] = flt.c.second.parity[0] = 0b11101;
    bench fix = flt;
    fix.c.fixed_point = true;
    flt.prepare(), fix.prepare();
    const auto x = transmit(encode(flt.c, flt.block(rng)), 1.5, 1. / 3, rng);
    flt.decode(x), fix.decode(x);
    CHECK(flt.reliability == fix.reliability);

    // Hypothesis ranking uses the forward pass alone.
    bench t(256, rng);
    t.c.algo = algorithm::max_log, t.c.fixed_point = true, t.c.crc = crc16, t.c.inversion.groups = 1;
    t.layout = make_layout(t.c);
    for (slot& v : t.layout) v.group = 0;  // all inverted together
    t.prepare();
    for (int trial = 0; trial < 6; ++trial) {
        const bits block = t.block(rng);
        auto x = transmit(encode(t.c, block), 2, 1. / 3, rng);
        if (trial % 2)
            for (float& v : x) v = -v;
        const result r = t.decode(x);
        CHECK(r.classification == verdict::accepted && r.hypothesis == unsigned(trial % 2) && t.accepted == t.payload(block) &&
                  r.stats.hypotheses_tried == 1,
              "trial %d", trial);
    }
}

void test_layouts() {
    std::mt19937 rng(4);
    const bits even = {1, 0}, odd = {0, 1};
    for (auto sign : {metric_sign::positive_is_zero, metric_sign::positive_is_one}) {
        // Rate 1/2 by alternate puncturing.
        bench t(400, rng);
        t.c.crc = crc16, t.c.sign = sign, t.c.code_rate = 0.5;
        t.layout = make_layout(t.c, even, odd);
        CHECK(t.layout.size() == 800 + 12);
        // Any order is allowed: shuffle, and repeat some positions, and add filler.
        bench u = t;
        std::shuffle(u.layout.begin(), u.layout.end(), rng);
        for (int i = 0; i < 100; ++i) u.layout.push_back(u.layout[std::size_t(i)]);
        u.layout.insert(u.layout.begin() + 5, slot{slot::stream::ignored, 0, 0, 0});
        u.c.code_rate = 0;
        t.prepare(), u.prepare();
        for (bench* k : {&t, &u}) {
            const bits block = k->block(rng);
            auto x = transmit(encode(k->c, block), 4, 0.5, rng);
            if (sign == metric_sign::positive_is_one) for (float& v : x) v = -v;
            CHECK(k->decode(x).classification == verdict::accepted && k->accepted == k->payload(block));
            CHECK((k->reliability[0] < 0) == ((sign == metric_sign::positive_is_zero) == (block[0] != 0)));
        }
    }
    // Encoder 2's systematic input may be sent in its own order as well: repetition.
    bench t(100, rng);
    t.c.crc = crc16;
    t.layout = make_layout(t.c);
    for (std::uint32_t i = 0; i < 100; ++i) t.layout.push_back({slot::stream::systematic_interleaved, 0, 0, i});
    t.prepare();
    const bits block = t.block(rng);
    CHECK(t.decode(transmit(encode(t.c, block), 3, 0.25, rng)).classification == verdict::accepted);
    CHECK(t.accepted == t.payload(block));
    // ... or only in its own order: then the decoder must de-interleave it.
    bench v(400, rng);
    v.c.crc = crc16;
    v.layout = make_layout(v.c);
    for (slot& q : v.layout)
        if (q.what == slot::stream::systematic && q.step < 400) q.what = slot::stream::systematic_interleaved;
    v.prepare();
    for (int trial = 0; trial < 2; ++trial) {
        const bits sent = v.block(rng);
        const result r = v.decode(transmit(encode(v.c, sent), 4, 1. / 3, rng));
        CHECK(r.classification == verdict::accepted && v.accepted == v.payload(sent), "interleaved systematic, trial %d",
              trial);
    }
}

template <class T>
void wrap_case(std::mt19937& rng, double scale, T poison) {
    bench t(64, rng);
    t.c.crc = crc16, t.c.metric_scale = 1 / scale;
    t.prepare();
    std::vector<T> x;
    for (float v : transmit(encode(t.c, t.block(rng)), 2, 1. / 3, rng)) x.push_back(T(v * float(scale)));
    const result want = t.decode(x);
    const auto llr = t.reliability;
    const std::size_t capacity = x.size() + 10;
    for (std::size_t at = 0; at <= x.size(); ++at) {
        std::vector<T> ring(capacity, poison);
        const std::size_t start = (capacity - at) % capacity;
        for (std::size_t i = 0; i < x.size(); ++i) ring[(start + i) % capacity] = x[i];
        const result r = t.p->decode(ring_view<T>::from_ring(ring.data(), capacity, start, x.size()), t.out(), {}, *t.ws);
        CHECK(r.code == want.code && r.classification == want.classification && t.reliability == llr, "split at %zu", at);
    }
}
void test_wrap() {
    std::mt19937 rng(5);
    wrap_case<float>(rng, 1, std::numeric_limits<float>::quiet_NaN());
    wrap_case<std::int16_t>(rng, 256, 32767);
}

/// Block error rates on a noisy channel.
void test_error_rate() {
    std::mt19937 rng(6);
    const auto failures = [&](algorithm algo, unsigned iterations, double ebn0, int blocks) {
        std::mt19937 noise(60);
        bench t(1024, rng);
        for (std::uint32_t i = 0; i < 1024; ++i) t.interleaver[i] = (31 * i + 64 * i * i) % 1024;  // quadratic
        t.c.algo = algo, t.c.max_iterations = iterations, t.c.rule = convergence::none, t.c.crc = crc16;
        t.prepare();
        int bad = 0;
        for (int i = 0; i < blocks; ++i) {
            const bits block = t.block(noise);
            t.decode(transmit(encode(t.c, block), ebn0, 1. / 3, noise));
            bad += t.candidate != t.payload(block);
        }
        return bad;
    };
    const int full = failures(algorithm::log_map, 8, 1.1, 300), one = failures(algorithm::log_map, 1, 1.1, 300);
    const int simple = failures(algorithm::max_log, 8, 1.1, 300), low = failures(algorithm::log_map, 8, 0.2, 100);
    std::printf("  of 300 at 1.1 dB: log-map %d, one iteration %d, max-log %d; of 100 at 0.2 dB: %d\n", full, one, simple, low);
    CHECK(full <= 9 && one > 270 && simple <= 30 && low > 40);
}

void test_inversion() {
    std::mt19937 rng(7);
    for (backend b : backends()) {
        bench t(256, rng);
        t.c.crc = crc16, t.c.simd = b, t.c.inversion.groups = 2;
        t.layout = make_layout(t.c);
        for (std::size_t i = 0; i < t.layout.size(); ++i) t.layout[i].group = std::uint8_t(i * 2 / t.layout.size());
        t.prepare();
        for (std::uint32_t h = 0; h < 4; ++h)
            for (int trial = 0; trial < 5; ++trial) {
                const bits block = t.block(rng);
                auto x = transmit(encode(t.c, block), 2, 1. / 3, rng);
                for (std::size_t i = 0; i < x.size(); ++i)
                    if (h >> t.layout[i].group & 1) x[i] = -x[i];
                const result r = t.decode(x);
                CHECK(r.classification == verdict::accepted && r.hypothesis == h && t.accepted == t.payload(block));
                CHECK(r.stats.hypotheses_tried == 1, "ranking put it at place %u", r.stats.hypotheses_tried);
            }
        // Pure noise: all four are tried with the fallback, one without.
        std::normal_distribution<float> g;
        std::vector<float> junk(t.layout.size());
        for (float& v : junk) v = g(rng);
        result r = t.decode(junk);
        CHECK(!r && r.classification == verdict::crc_failed && r.stats.hypotheses_tried == 4 && r.received_crc != r.computed_crc);
        t.c.inversion.exhaustive_fallback = false;
        t.prepare();
        CHECK(t.decode(junk).stats.hypotheses_tried == 1);
        t.c.inversion.ranked_count = 3;
        t.prepare();
        CHECK(t.decode(junk).stats.hypotheses_tried == 3);
    }
}

void test_verdicts() {
    std::mt19937 rng(8);
    std::normal_distribution<float> g;
    for (backend b : backends()) {
        bench t(200, rng);
        t.c.crc = crc16, t.c.simd = b;
        t.prepare();
        std::vector<float> junk(t.layout.size());
        for (float& v : junk) v = g(rng);
        result r = t.decode(junk);
        CHECK(r.code == status::ok && !r && r.classification == verdict::crc_failed);
        CHECK(t.accepted == bits(184, 7) && t.candidate != bits(184, 7));  // only the candidate is written
        std::fill(junk.begin(), junk.end(), 0.f);
        t.candidate.assign(184, 7);
        r = t.decode(junk);
        CHECK(r.code == status::ok && r.classification == verdict::no_information && t.candidate == bits(184, 7));

        t.c.crc = {}, t.c.max_iterations = 1;
        t.prepare();
        for (float& v : junk) v = g(rng);
        CHECK(t.decode(junk).classification == verdict::unconverged);
        // Saturated metrics stay finite.
        t.c.max_iterations = 8;
        t.prepare();
        const bits block = t.block(rng);
        auto x = transmit(encode(t.c, block), 10, 1. / 3, rng);
        for (float& v : x) v *= 1e30f;
        r = t.decode(x);
        CHECK(r.classification == verdict::converged && t.candidate == block && std::isfinite(r.mean_reliability));
    }
}

void test_convergence() {
    std::mt19937 rng(9);
    bench t(500, rng);
    t.prepare();
    const bits block = t.block(rng);
    const auto x = transmit(encode(t.c, block), 3, 1. / 3, rng);
    result r = t.decode(x);
    CHECK(r && r.classification == verdict::converged && r.stable_half_iterations == 3 && r.half_iterations < 10 && t.candidate == block);
    // Decisions left in the workspace (zeros at first, then an earlier call's) must not
    // count towards stability: every call on the same input stops where the first did.
    // On a clean channel, where the first half iteration already decides every bit.
    const bits zeros(500, 0);
    for (const bits* sent : {&block, &zeros})
        for (unsigned stable : {3u, 1u}) {
            const auto clean = transmit(encode(t.c, *sent), 8, 1. / 3, rng);
            t.c.stable_count = stable;
            t.prepare();
            const result first = t.decode(clean);
            for (int call = 1; call < 3; ++call) {
                const result again = t.decode(clean);
                CHECK(first.half_iterations >= stable + 1 && again.half_iterations == first.half_iterations &&
                          t.candidate == *sent,
                      "stable_count %u, call %d: %u then %u half iterations", stable, call, first.half_iterations,
                      again.half_iterations);
            }
        }
    t.c.stable_count = 3;
    t.c.rule = convergence::none;
    t.prepare();
    r = t.decode(x);
    CHECK(r.classification == verdict::unconverged && r.half_iterations == 16 && t.candidate == block);
    t.c.rule = convergence::mean_reliability, t.c.reliability_target = 30;
    t.prepare();
    r = t.decode(x);
    CHECK(r.classification == verdict::converged && r.mean_reliability >= 30 && r.half_iterations < 16);
}

void test_arguments() {
    std::mt19937 rng(10);
    const auto code = [&](auto&& change) {
        bench t(64, rng);
        t.layout = make_layout(t.c);
        t.c.interleaver = t.interleaver, t.c.layout = t.layout;
        change(t);
        return plan::prepare(t.c).code();
    };
    const auto bad = status::invalid_argument;
    CHECK(code([](bench&) {}) == status::ok);
    CHECK(code([](bench& t) { t.c.block_size = 4; }) == bad);
    CHECK(code([](bench& t) { t.c.block_size = 65; }) == bad);
    CHECK(code([](bench& t) { t.interleaver[3] = t.interleaver[4]; }) == bad);
    CHECK(code([](bench& t) { t.interleaver[3] = 64; }) == bad);
    CHECK(code([](bench& t) { t.c.interleaver = {}; }) == bad);
    CHECK(code([](bench& t) { t.interleaver.push_back(64), t.c.interleaver = t.interleaver; }) == bad);  // too long
    CHECK(code([](bench& t) { t.c.layout = {}; }) == bad);
    CHECK(code([](bench& t) { t.layout[0].step = 67; }) == bad);
    CHECK(code([](bench& t) { t.layout[1].index = 1; }) == bad);
    CHECK(code([](bench& t) { t.c.first.memory = 7; }) == bad);
    CHECK(code([](bench& t) { t.c.first.feedback = 0b1100; }) == bad);
    CHECK(code([](bench& t) { t.c.second.parity[0] = 0b10011; }) == bad);
    CHECK(code([](bench& t) { t.c.second.parity[0] = 0; }) == bad);
    CHECK(code([](bench& t) { t.c.metric_scale = 0; }) == bad);
    CHECK(code([](bench& t) { t.c.metric_scale = NAN; }) == bad);
    CHECK(code([](bench& t) { t.c.max_iterations = 0; }) == bad);
    CHECK(code([](bench& t) { t.c.code_rate = 0.5; }) == bad);
    CHECK(code([](bench& t) { t.c.crc = crc16, t.c.crc.polynomial = 0x11021; }) == bad);
    CHECK(code([](bench& t) { t.c.crc = crc16, t.c.crc.width = 64; }) == bad);
    CHECK(code([](bench& t) { t.c.inversion.groups = 5; }) == bad);
    CHECK(code([](bench& t) { t.c.inversion.groups = 1, t.layout[0].group = 1; }) == bad);
    CHECK(code([](bench& t) { t.c.limit.max_bytes = 100; }) == status::memory_limit);

    for (backend b : backends()) {
        bench t(64, rng);
        t.c.simd = b;
        t.prepare();
        auto x = transmit(encode(t.c, t.block(rng)), 5, 1. / 3, rng);
        auto y = x;
        y.pop_back();
        CHECK(t.decode(y).code == status::insufficient_input);
        for (float v : {NAN, INFINITY}) {
            y = x, y[17] = v;
            CHECK(t.decode(y).code == status::non_finite_input);
        }
        y = x, y.push_back(NAN);  // beyond the block
        CHECK(t.decode(y).code == status::ok);
        outputs o = t.out();
        o.candidate.size = 63;
        CHECK(t.p->decode(ring_view<float>(x), o, {}, *t.ws).code == bad);
        CHECK(t.p->decode(ring_view<float>(x), {}, {}, *t.ws).code == status::ok);
        bench other = t;
        other.prepare();
        CHECK(t.p->decode(ring_view<float>(x), {}, {}, *other.ws).code == bad);
        dsp::limits small;
        small.max_bytes = 100;
        CHECK(t.p->make_workspace(small).code() == status::memory_limit);
    }
}

void test_control() {
    std::mt19937 rng(11);
    std::normal_distribution<float> g;
    bench t(6000, rng);
    t.c.rule = convergence::none, t.c.max_iterations = 2000, t.c.simd = backend::reference;
    t.prepare();
    std::vector<float> x(t.layout.size());
    for (float& v : x) v = g(rng);
    const auto run = [&](const dsp::run_control& c) { return t.p->decode(ring_view<float>(x), t.out(), c, *t.ws); };
    result r = run(dsp::run_control::within(std::chrono::seconds(-1)));
    CHECK(r.code == status::deadline_expired && r.half_iterations == 0 && t.candidate[0] == 7);
    r = run(dsp::run_control::within(std::chrono::milliseconds(50)));
    CHECK(r.code == status::deadline_expired && r.half_iterations > 0 && r.half_iterations < 4000 && t.candidate[0] != 7,
          "%u", r.half_iterations);
    std::atomic<bool> cancel{true};
    dsp::run_control c;
    c.cancel = &cancel;
    CHECK(run(c).code == status::cancelled);
}

void test_allocation() {
    std::mt19937 rng(12);
    std::normal_distribution<float> g;
    for (backend b : backends()) {
        bench t(100, rng);
        t.c.simd = b, t.c.crc = crc16, t.c.inversion.groups = 1;
        t.prepare();
        std::vector<float> x(t.layout.size());
        for (float& v : x) v = g(rng);
        const std::vector<std::int16_t> q(x.size(), 3);
        const long before = allocations;
        t.decode(x), t.decode(q);
        CHECK(allocations == before, "%ld", allocations - before);
    }
}

void test_concurrency() {
    std::mt19937 rng(13);
    bench t(300, rng);
    t.c.crc = crc16;
    t.prepare();
    const auto x = transmit(encode(t.c, t.block(rng)), 1, 1. / 3, rng);
    t.decode(x);
    int good[4] = {};
    std::vector<std::thread> pool;
    for (int i = 0; i < 4; ++i)
        pool.emplace_back([&, i] {
            auto ws = t.p->make_workspace();
            std::vector<float> llr(300);
            outputs o;
            o.reliabilities = llr;
            for (int k = 0; k < 20; ++k) {
                t.p->decode(ring_view<float>(x), o, {}, *ws);
                good[i] += llr == t.reliability;
            }
        });
    for (auto& p : pool) p.join();
    for (int v : good) CHECK(v == 20);
}

}  // namespace

int main(int argc, char** argv) {
    return run_cases(argc, argv, {{"crc", test_crc}, {"recursion", test_recursion}, {"clean", test_clean},
        {"backends", test_backends}, {"fixed_point", test_fixed_point}, {"layouts", test_layouts}, {"wrap", test_wrap}, {"error_rate", test_error_rate},
        {"inversion", test_inversion}, {"verdicts", test_verdicts}, {"convergence", test_convergence},
        {"arguments", test_arguments}, {"control", test_control}, {"allocation", test_allocation},
        {"concurrency", test_concurrency}});
}
