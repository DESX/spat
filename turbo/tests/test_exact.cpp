// The 16-bit pass against the same integers in unbounded arithmetic: must be equal
// bit for bit if nothing saturates. Every 8-state code, every length, adversarial inputs.
#include <algorithm>
#include <cstdio>
#include <limits>
#include <cstdlib>
#include <cstring>
#include <random>
#include "dsp/aligned.hpp"
#include "plain.hpp"
#include "trellis.hpp"
using namespace dsp::turbo;
int main() {
    std::mt19937 rng(1);
    long passes = 0, bad = 0, badscore = 0; double worst = 0;
    const auto one = [&](const constituent& c, std::size_t info, bool term, int kind) {
        const trellis t(c); const auto f = siso_i16(t);
        if (!f) return;
        const unsigned per = 1 + c.parity_count; const std::size_t N = info + (term ? 3 : 0);
        std::vector<std::vector<float>> x(per, std::vector<float>(N));
        const unsigned pat = rng();
        for (unsigned j = 0; j < per; ++j) for (std::size_t k = 0; k < N; ++k) {
            float v = 0; const float r = float(std::normal_distribution<double>()(rng));
            switch (kind) {
                case 0: v = 5 * r; break;
                case 1: v = rng() & 1 ? 7.f : -7.f; break;                      // all full scale, random sign
                case 2: v = (pat >> ((k * per + j) % 32) & 1) ? 1e4f : -1e4f; break;  // periodic full scale
                case 3: v = (pat >> j & 1) ? 3.f : -3.f; break;                 // constant
                case 4: v = rng() % 8 ? 0.f : (rng() & 1 ? 1e30f : -1e30f); break;
                case 5: v = 1e-30f * r; break;
            }
            x[j][k] = v;
        }
        // The library's clip level: 64 times the mean non-zero parity magnitude, taken
        // twice (the second time without values beyond the first limit), the systematic
        // inputs if there are no parity values, and never more than the largest input.
        const auto level = [&] {
            float top = 0; for (auto& a : x) for (float v : a) top = std::max(top, std::abs(v));
            double limit = std::numeric_limits<double>::infinity();
            for (int pass = 0; pass < 2; ++pass) {
                double sum = 0; std::size_t count = 0;
                const auto add = [&](const std::vector<float>& a) { for (float v : a) if (const double m = std::abs(v); m > 0 && m <= limit) sum += m, ++count; };
                for (unsigned j = 1; j < per; ++j) add(x[j]);
                if (count == 0) add(x[0]);
                if (count == 0) break;
                limit = 64 * sum / double(count);
            }
            return float(std::min<double>(top, limit));
        };
        // Keep clear of halves: with fused multiply-add the library rounds the exact
        // product, without it the rounded one, and near a half those differ by a unit.
        // Moving values moves the level, so until it settles.
        static const bool ties = std::getenv("EXACT_TIES") != nullptr;
        float top = level(), scale = 1;
        for (int round = 0; round < 4; ++round) {
            scale = top > 0 ? 4096.f / float(per) / top : 1;
            for (auto& a : x) for (float& v : a) {
                const double u = std::abs(0.5 * double(scale) * double(std::clamp(v, -top, top))), f = u - std::floor(u);
                if (!ties && std::abs(f - 0.5) < 1e-3 && std::abs(v) < top) v *= float((u - 0.01) / u);
            }
            const float again = level();
            if (again == top) break;
            top = again;
        }
        const std::vector<float> raw = x[0];  // the clipped-off part comes back in the posterior
        for (auto& a : x) for (float& v : a) v = std::clamp(v, -top, top);
        std::vector<std::vector<std::int64_t>> q(per, std::vector<std::int64_t>(N));
        for (unsigned j = 0; j < per; ++j) for (std::size_t k = 0; k < N; ++k) q[j][k] = std::llrint(std::nearbyint(0.5f * scale * x[j][k]));
        plain::code pc{3, c.feedback, {}}; for (unsigned j = 0; j < c.parity_count; ++j) pc.par.push_back(c.parity[j]);
        std::vector<std::int64_t> want; std::int64_t path;
        plain::pass<std::int64_t>(pc, q, info, term, false, want, &path);
        dsp::aligned_vector<float> scratch((N + 1) * 8); std::vector<float> got(info);
        siso_args<float> a{&t, N, info, term, false, raw.data(), {}, got.data(), scratch.data()};
        for (unsigned j = 1; j < per; ++j) a.parity[j - 1] = x[j].data();
        f(a); ++passes;
        for (std::size_t k = 0; k < info; ++k) {
            const double w = double(want[k]) / double(scale) + (double(raw[k]) - double(x[0][k])), e = std::abs(got[k] - w) * double(scale);
            worst = std::max(worst, e);
            if (e > 0.01 + 1e-6 * std::abs(double(want[k]))) { if (bad++ < 5) std::printf("kind %d fb %x par %x n %zu term %d k %zu: %g want %g\n", kind, c.feedback, c.parity[0], info, term, k, got[k] * scale, w * scale); }
        }
        a.posterior = nullptr;
        const double s = double(f(a)) * double(scale);
        if (std::abs(s - double(path)) > 1 + 1e-6 * std::abs(double(path))) { if (badscore++ < 5) std::printf("score kind %d: %g want %lld\n", kind, s, (long long)path); }
    };
    // every code with memory 3, one parity; samples of two and three
    for (unsigned fb = 1; fb < 16; fb += 2) for (unsigned p = 1; p < 16; ++p) for (unsigned pc = 1; pc <= 3; ++pc)
        for (int kind = 0; kind < 6; ++kind) for (int rep = 0; rep < 12; ++rep) {
            const unsigned p2 = 1 + unsigned(rng() % 15), p3 = 1 + unsigned(rng() % 15);
            const constituent c{3, fb, {p, p2, p3}, pc};
            const std::size_t n = 1 + rng() % 90;
            one(c, n, rng() & 1, kind);
        }
    const long codes = passes;
    for (std::size_t n = 1; n <= 700; ++n) for (int kind = 0; kind < 6; ++kind) for (unsigned pc = 1; pc <= 3; ++pc)
        one({3, 0b1101, {0b1011, 0b1111, 0b1001}, pc}, n, n & 1 ? true : bool(rng() & 1), kind);
    std::printf("%s: %ld passes (%ld over codes), %ld wrong outputs, %ld wrong path scores, worst %.4f units\n", bad || badscore ? "FAIL" : "ok", passes, codes, bad, badscore, worst);
    return bad || badscore;
}
