#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <stdexcept>
#include <vector>

#include "check.hpp"
#include "dsp/aligned.hpp"
#include "dsp/backend.hpp"
#include "dsp/detail/fft.hpp"
#include "dsp/status.hpp"
#include "dsp/views.hpp"

using namespace dsp;

namespace {

template <class F>
bool throws(F&& f) {
    try { f(); } catch (const std::exception&) { return true; }
    return false;
}

std::vector<cs16> counting_ring() {
    std::vector<cs16> r(10);
    for (int i = 0; i < 10; ++i) r[std::size_t(i)] = {std::int16_t(i + 1), std::int16_t(-i)};
    return r;
}

void test_view() {
    const auto ring = counting_ring();
    const auto v = cbuf_view::from_ring(ring.data(), 10, 7, 8);
    CHECK(v.first().size == 3 && v.second().size == 5 && v.first().data == ring.data() + 7);
    for (std::size_t i = 0; i < 8; ++i) CHECK(v[i].re == std::int16_t((7 + i) % 10 + 1));
    for (std::size_t off = 0; off <= 8; ++off)
        for (std::size_t n = 0; off + n <= 8; ++n) {
            const cbuf_view s = v.subview(off, n);
            CHECK(s.size() == n);
            for (std::size_t i = 0; i < n; ++i) CHECK(&s[i] == &v[off + i]);
            // A range within one piece comes back as one piece, the first.
            const bool whole = off >= 3 || off + n <= 3;
            CHECK(whole ? s.second().size == 0 : s.first().size == 3 - off, "subview(%zu, %zu)", off, n);
        }
    CHECK(cbuf_view::from_ring(ring.data(), 10, 0, 10).second().size == 0);
    CHECK(cbuf_view(ring).size() == 10);
    CHECK(throws([&] { v.subview(5, 4); }));
    CHECK(throws([&] { cbuf_view::from_ring(ring.data(), 10, 0, 11); }));
    CHECK(throws([&] { cbuf_view::from_ring(ring.data(), 10, 10, 1); }));
}

void test_fetch() {
    const auto ring = counting_ring();
    const auto v = cbuf_view::from_ring(ring.data(), 10, 7, 8);
    std::vector<cs16> scratch(16);
    for (std::ptrdiff_t start = -4; start < 12; ++start)
        for (std::size_t n = 1; n < 12; ++n) {
            const cs16* p = fetch(v, start, n, scratch.data());
            for (std::size_t i = 0; i < n; ++i) {
                const std::ptrdiff_t at = start + std::ptrdiff_t(i);
                CHECK(p[i].re == (at >= 0 && at < 8 ? v[std::size_t(at)].re : 0));
            }
        }
    CHECK(fetch(v, 0, 3, scratch.data()) == ring.data() + 7, "must be zero copy");
    CHECK(fetch(v, 3, 5, scratch.data()) == ring.data(), "must be zero copy");
}

void test_fft() {
    using cd = std::complex<double>;
    std::mt19937 rng(5);
    std::normal_distribution<float> g;
    for (std::size_t n = 1; n <= 1024; n *= 2) {
        const detail::fft4 fft(n);
        std::vector<detail::f32x4> re(n), im(n);
        for (std::size_t i = 0; i < n; ++i)
            for (int k = 0; k < 4; ++k) re[i][k] = g(rng), im[i][k] = g(rng);
        const auto re0 = re, im0 = im;
        fft.forward(re.data(), im.data());
        double worst = 0;
        for (int lane = 0; lane < 4; ++lane) {
            std::vector<cd> x(n);
            for (std::size_t i = 0; i < n; ++i) x[i] = cd(re0[i][lane], im0[i][lane]);
            auto y = x;
            const detail::fft_double big(n);
            big.run(y.data(), false);
            for (std::size_t k = 0; k < n; k += 1 + n / 16) {
                cd sum = 0;
                for (std::size_t i = 0; i < n; ++i)
                    sum += x[i] * std::polar(1.0, -2 * 3.14159265358979323846 * double(i * k % n) / double(n));
                const std::uint32_t p = fft.position(k);
                worst = std::max({worst, std::abs(sum - cd(re[p][lane], im[p][lane])), std::abs(sum - y[k])});
            }
            big.run(y.data(), true);
            for (std::size_t i = 0; i < n; ++i) worst = std::max(worst, std::abs(y[i] / double(n) - x[i]));
        }
        fft.inverse(re.data(), im.data());
        for (std::size_t i = 0; i < n; ++i)
            for (int k = 0; k < 4; ++k)
                worst = std::max({worst, double(std::abs(re[i][k] / float(n) - re0[i][k])),
                                  double(std::abs(im[i][k] / float(n) - im0[i][k]))});
        CHECK(worst < 1e-4 * std::sqrt(double(n)), "n=%zu worst=%g", n, worst);
    }
}

void test_backend() {
    CHECK(available(backend::reference) && available(resolve(backend::automatic)));
    CHECK(resolve(backend::reference) == backend::reference);
    for (backend b : {backend::automatic, backend::reference, backend::simd128, backend::avx2}) {
        backend out = backend::automatic;
        CHECK(parse(to_string(b), out) && out == b);
    }
    backend out = backend::simd128;
    CHECK(!parse("other", out) && out == backend::simd128);
    std::printf("  simd128 %d, avx2 %d, automatic -> %s\n", available(backend::simd128),
                available(backend::avx2), to_string(resolve(backend::automatic)));
    const aligned_vector<float> v(33);
    CHECK(reinterpret_cast<std::uintptr_t>(v.data()) % 64 == 0);
}

void test_control() {
    run_control c;
    CHECK(c.poll() == status::ok);
    std::atomic<bool> cancel{false};
    c.cancel = &cancel;
    CHECK(c.poll() == status::ok);
    c.deadline = run_control::clock::now() - std::chrono::seconds(1);
    CHECK(c.poll() == status::deadline_expired);
    cancel = true;
    CHECK(c.poll() == status::cancelled);
    CHECK(run_control::within(std::chrono::hours(1)).poll() == status::ok);
    const expected<int> good(3), bad(status::memory_limit, "x");
    CHECK(good && *good == 3 && good.code() == status::ok);
    CHECK(!bad && bad.code() == status::memory_limit && *bad.message() == 'x');
}

}  // namespace

int main(int argc, char** argv) {
    return testing::run_cases(argc, argv, {{"view", test_view}, {"fetch", test_fetch}, {"fft", test_fft},
                                           {"backend", test_backend}, {"control", test_control}});
}
