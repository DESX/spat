// Block error rates on common noise: library float and 16-bit max-log, log-MAP, and the
// plain decoder. bler blocks_scale
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <optional>
#include "../turbo/tests/encoder.hpp"
#include "../turbo/tests/plain.hpp"
using namespace dsp::turbo; using namespace testing;
struct qpp { std::size_t n, f1, f2; };
int main(int argc, char** argv) {
    const double mult = argc > 1 ? atof(argv[1]) : 1;
    std::printf("%5s %5s %7s | failed: float  fix16  only-float-ok only-fix-ok | log-MAP | early stop: float fix16 (wrong but 'converged' f/x) | plain max-log, lib float, plain log-MAP, lib log-MAP of n\n", "K", "dB", "blocks");
    struct pt { qpp q; double db; int blocks, ref; };
    const pt pts[] = {{{40, 3, 10}, 0, 60000, 3000}, {{40, 3, 10}, 2, 150000, 3000}, {{40, 3, 10}, 4, 400000, 3000},
        {{512, 31, 64}, 0.6, 10000, 800}, {{512, 31, 64}, 1.2, 60000, 800}, {{512, 31, 64}, 1.8, 120000, 0},
        {{2048, 31, 64}, 0.5, 4000, 200}, {{2048, 31, 64}, 0.8, 16000, 200}, {{2048, 31, 64}, 1.1, 40000, 0},
        {{6144, 263, 480}, 0.4, 1200, 64}, {{6144, 263, 480}, 0.6, 4000, 64}, {{6144, 263, 480}, 0.8, 12000, 0}};
    for (const pt& p : pts) {
        std::vector<std::uint32_t> pi;
        for (std::size_t i = 0; i < p.q.n; ++i) pi.push_back(std::uint32_t((p.q.f1 * i + p.q.f2 * i % p.q.n * i) % p.q.n));
        const int blocks = int(p.blocks * mult), nref = mult < 0.1 ? 16 : p.ref;
        std::atomic<int> at{0}, fail[5]{}, of{0}, ox{0}, wc[2]{}, rf[4]{};
        const auto work = [&](int id) {
            (void)id;
            struct dec { std::vector<slot> lay; config c; std::optional<plan> pl; std::optional<workspace> ws; bits out; };
            dec d[5];
            for (int v = 0; v < 5; ++v) {
                config& c = d[v].c; c.block_size = p.q.n; c.algo = v == 2 ? algorithm::log_map : algorithm::max_log;
                c.fixed_point = v == 1 || v == 4; c.rule = v < 3 ? convergence::none : convergence::stable_decisions;
                d[v].lay = make_layout(c); c.interleaver = pi, c.layout = d[v].lay;
                d[v].pl = *plan::prepare(c); d[v].ws.emplace(std::move(*d[v].pl->make_workspace())); d[v].out.resize(p.q.n);
            }
            for (int i; (i = at++) < blocks;) {
                std::mt19937 rng(unsigned(i) * 2654435761u + 77u);
                bits u(p.q.n); for (auto& b : u) b = rng() & 1;
                const auto x = transmit(encode(d[0].c, u), p.db, 1. / 3, rng);
                bool ok[5];
                for (int v = 0; v < 5; ++v) {
                    outputs o; o.candidate = d[v].out;
                    const auto r = d[v].pl->decode(dsp::ring_view<float>(x), o, {}, *d[v].ws);
                    ok[v] = d[v].out == u; fail[v] += !ok[v];
                    if (v >= 3 && !ok[v] && r.classification == verdict::converged) ++wc[v - 3];
                }
                of += ok[0] && !ok[1], ox += ok[1] && !ok[0];
                if (i < nref) {
                    const plain::code c{3, 0b1101, {0b1011}};
                    rf[0] += plain::decode(c, pi, x, 8, false, 0.75) != u; rf[1] += !ok[0];
                    rf[2] += plain::decode(c, pi, x, 8, true, 1) != u; rf[3] += !ok[2];
                }
            }
        };
        std::vector<std::thread> th; for (int i = 0; i < 8; ++i) th.emplace_back(work, i); for (auto& t : th) t.join();
        std::printf("%5zu %5.1f %7d | %6d %6d  %5d %5d | %6d | %6d %6d (%d/%d) | %d %d %d %d of %d\n", p.q.n, p.db, blocks, int(fail[0]), int(fail[1]), int(of), int(ox), int(fail[2]),
                    int(fail[3]), int(fail[4]), int(wc[0]), int(wc[1]), int(rf[0]), int(rf[1]), int(rf[2]), int(rf[3]), nref);
        std::fflush(stdout);
    }
}
