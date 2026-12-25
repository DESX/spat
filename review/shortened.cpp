// One known bit given as a large metric, metrics in channel units (metric_scale 1, which
// max-log allows): how large may it be, and does the CRC catch the result?
#include <cstdio>
#include "../turbo/tests/encoder.hpp"
using namespace dsp::turbo; using namespace testing;
int main() {
    const std::size_t n = 1024; std::vector<std::uint32_t> pi;
    for (std::uint32_t i = 0; i < n; ++i) pi.push_back((31 * i + 64 * i * i) % 1024);
    for (int known : {1, 16, 256}) for (int crc_init : {0, 0xffff}) for (float size : {100.f, 1000.f, 1500.f, 2000.f, 3000.f, 1e4f}) {
        const crc_config k = {16, 0x1021, std::uint64_t(crc_init), false, false, 0, true};
        int bad[2] = {}, lie[2] = {};
        for (int v = 0; v < 2; ++v) {
            config c; c.block_size = n, c.algo = algorithm::max_log, c.crc = k, c.fixed_point = v;
            const auto lay = make_layout(c); c.interleaver = pi, c.layout = lay;
            auto p = *plan::prepare(c); auto ws = std::move(*p.make_workspace());
            for (int i = 0; i < 300; ++i) {
                std::mt19937 rng(unsigned(i) + 5); std::normal_distribution<double> g;
                bits u(n - 16); for (auto& b : u) b = rng() & 1; std::fill(u.begin(), u.begin() + known, 0);  // known to be 0
                const auto s = compute_crc(u, k); for (int j = 15; j >= 0; --j) u.push_back(s >> j & 1);
                std::vector<float> x; for (auto b : encode(c, u)) x.push_back(float((b ? -1 : 1) + 0.5 * g(rng)));
                for (int j = 0; j < known; ++j) x[std::size_t(3 * j)] = size;
                bits got(n - 16); outputs o; o.accepted = got; const auto r = p.decode(dsp::ring_view<float>(x), o, {}, ws);
                const bool right = std::equal(got.begin(), got.end(), u.begin());
                bad[v] += !right; lie[v] += bool(r) && !right;
            }
        }
        std::printf("metrics +-1 + noise 0.5, %3d known bits at %6.0f, CRC initial %4x: failed of 300: float %d, fix16 %d; accepted with wrong bits: float %d, fix16 %d\n", known, size, crc_init, bad[0], bad[1], lie[0], lie[1]);
    }
}
