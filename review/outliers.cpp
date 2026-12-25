// A few metrics far above the rest: known (shortened) bits, or an impulse.
#include <cstdio>
#include <optional>
#include "../turbo/tests/encoder.hpp"
#include "../turbo/tests/plain.hpp"
using namespace dsp::turbo; using namespace testing;
int main() {
    const std::size_t n = 1024; std::vector<std::uint32_t> pi;
    for (std::uint32_t i = 0; i < n; ++i) pi.push_back((31 * i + 64 * i * i) % 1024);
    const crc_config crc0 = {16, 0x1021, 0, false, false, 0, true};
    std::printf("1024 bits, rate 1/3, CRC-16 initial 0; `count` metrics replaced by +-size (right sign unless 'wrong')\n");
    for (double db : {1.5, 3.0}) for (int count : {1, 16}) for (bool wrong : {false, true})
        for (float size : {0.f, 30.f, 100.f, 300.f, 1000.f, 3000.f, 1e4f}) {
            if (wrong && count != 1) continue;
            int bad[3] = {}, false_accept[3] = {};
            const int blocks = 200;
            for (int v = 0; v < 3; ++v) {
                config c; c.block_size = n, c.algo = algorithm::max_log, c.crc = crc0, c.fixed_point = v == 1;
                if (v == 2) c.simd = dsp::backend::reference;
                const auto lay = make_layout(c); c.interleaver = pi, c.layout = lay;
                auto p = *plan::prepare(c); auto ws = std::move(*p.make_workspace());
                for (int i = 0; i < blocks; ++i) {
                    std::mt19937 rng(unsigned(i) + 5);
                    bits u(n - 16); for (auto& b : u) b = rng() & 1;
                    const auto k = compute_crc(u, crc0); for (int j = 15; j >= 0; --j) u.push_back(k >> j & 1);
                    const auto sent = encode(c, u); auto x = transmit(sent, db, 1. / 3, rng);
                    if (size > 0) for (int j = 0; j < count; ++j) { const std::size_t at = 3 * (rng() % n); x[at] = (sent[at] != 0) != wrong ? -size : size; }
                    bits got(n - 16); outputs o; o.candidate = got;
                    const auto r = p.decode(dsp::ring_view<float>(x), o, {}, ws);
                    const bool right = std::equal(got.begin(), got.end(), u.begin());
                    bad[v] += !(right && r.classification == verdict::accepted); false_accept[v] += !right && r.classification == verdict::accepted;
                }
            }
            std::printf("%.1f dB, %2d %s of %6.0f: failed of %d: float %3d, fix16 %3d, reference %3d; wrong but CRC-accepted: float %d, fix16 %d, reference %d\n", db, count, wrong ? "wrong" : "right", size, blocks, bad[0], bad[1], bad[2], false_accept[0], false_accept[1], false_accept[2]);
        }
    // metric_scale left at 1 with large raw metrics, as the header allows for max_log
    for (float gain : {1.f, 100.f, 1000.f, 3000.f, 10000.f}) {
        int bad[2] = {};
        for (int v = 0; v < 2; ++v) {
            config c; c.block_size = n, c.algo = algorithm::max_log, c.fixed_point = v == 1;
            const auto lay = make_layout(c); c.interleaver = pi, c.layout = lay;
            auto p = *plan::prepare(c); auto ws = std::move(*p.make_workspace());
            for (int i = 0; i < 400; ++i) {
                std::mt19937 rng(unsigned(i) + 5); bits u(n); for (auto& b : u) b = rng() & 1;
                auto x = transmit(encode(c, u), 1.5, 1. / 3, rng); for (float& f : x) f *= gain;
                bits got(n); outputs o; o.candidate = got; p.decode(dsp::ring_view<float>(x), o, {}, ws); bad[v] += got != u;
            }
        }
        std::printf("max-log, metric_scale 1, metrics = LLR * %.0f, 1.5 dB: failed of 400: float %d, fix16 %d\n", gain, bad[0], bad[1]);
    }
    // extreme but accepted settings
    for (double ext : {1.0, 1.5, 2.0}) for (int v = 0; v < 3; ++v) {
        config c; c.block_size = n, c.algo = v == 2 ? algorithm::log_map : algorithm::max_log, c.fixed_point = v == 1, c.extrinsic_scale = ext, c.max_iterations = 300, c.rule = convergence::none;
        const auto lay = make_layout(c); c.interleaver = pi, c.layout = lay;
        auto p = *plan::prepare(c); auto ws = std::move(*p.make_workspace());
        std::mt19937 rng(5); bits u(n); for (auto& b : u) b = rng() & 1;
        const auto x = transmit(encode(c, u), 3, 1. / 3, rng);
        bits got(n); outputs o; o.candidate = got; const auto r = p.decode(dsp::ring_view<float>(x), o, {}, ws);
        std::printf("extrinsic_scale %.1f, 300 iterations, 3 dB, %s: mean reliability %g, %s\n", ext, v == 2 ? "log-MAP" : v ? "fix16" : "float", r.mean_reliability, got == u ? "right" : "WRONG");
    }
}
