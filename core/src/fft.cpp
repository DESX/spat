#include "dsp/detail/fft.hpp"

#include <cmath>
#include <utility>

namespace dsp::detail {

namespace {
constexpr double two_pi = 6.283185307179586476925286766559;
}

fft4::fft4(std::size_t n) : n_(n), bitrev_(n, 0) {
    unsigned bits = 0;
    while ((std::size_t{1} << bits) < n) ++bits;
    for (std::size_t i = 0; i < n; ++i) {
        std::uint32_t r = 0;
        for (unsigned b = 0; b < bits; ++b) r |= ((i >> b) & 1u) << (bits - 1 - b);
        bitrev_[i] = r;
    }
    for (std::size_t span = n; span >= 4; span /= 4) {
        stage_begin_.push_back(tw_.size());
        for (std::size_t j = 0; j < span / 4; ++j) {
            const double a = -two_pi * double(j) / double(span);
            tw_.push_back({float(std::cos(a)), float(std::sin(a)), float(std::cos(2 * a)),
                           float(std::sin(2 * a)), float(std::cos(3 * a)), float(std::sin(3 * a))});
        }
    }
}

// Each radix-4 butterfly is two radix-2 decimation-in-frequency levels, with
// outputs stored in the order 0, 2, 1, 3 so the overall order stays bit-reversed.
void fft4::forward(f32x4* re, f32x4* im) const {
    std::size_t span = n_, stage = 0;
    for (; span >= 4; span /= 4, ++stage) {
        const std::size_t q = span / 4;
        const twiddle* tw = tw_.data() + stage_begin_[stage];
        for (std::size_t base = 0; base < n_; base += span) {
            f32x4 *r0 = re + base, *r1 = r0 + q, *r2 = r1 + q, *r3 = r2 + q;
            f32x4 *i0 = im + base, *i1 = i0 + q, *i2 = i1 + q, *i3 = i2 + q;
            for (std::size_t j = 0; j < q; ++j) {
                const f32x4 ar = r0[j] + r2[j], ai = i0[j] + i2[j];
                const f32x4 br = r0[j] - r2[j], bi = i0[j] - i2[j];
                const f32x4 cr = r1[j] + r3[j], ci = i1[j] + i3[j];
                const f32x4 dr = i1[j] - i3[j], di = r3[j] - r1[j];  // -i * (x1 - x3)
                const f32x4 x1r = br + dr, x1i = bi + di;
                const f32x4 x2r = ar - cr, x2i = ai - ci;
                const f32x4 x3r = br - dr, x3i = bi - di;
                const twiddle& t = tw[j];
                const f32x4 w1r = splat(t.r1), w1i = splat(t.i1), w2r = splat(t.r2),
                            w2i = splat(t.i2), w3r = splat(t.r3), w3i = splat(t.i3);
                r0[j] = ar + cr;
                i0[j] = ai + ci;
                r1[j] = x2r * w2r - x2i * w2i;
                i1[j] = x2r * w2i + x2i * w2r;
                r2[j] = x1r * w1r - x1i * w1i;
                i2[j] = x1r * w1i + x1i * w1r;
                r3[j] = x3r * w3r - x3i * w3i;
                i3[j] = x3r * w3i + x3i * w3r;
            }
        }
    }
    if (span == 2)
        for (std::size_t j = 0; j < n_; j += 2) {
            const f32x4 ar = re[j], ai = im[j], br = re[j + 1], bi = im[j + 1];
            re[j] = ar + br, im[j] = ai + bi;
            re[j + 1] = ar - br, im[j + 1] = ai - bi;
        }
}

void fft4::inverse(f32x4* re, f32x4* im) const {
    // Stage spans are n, n/4, ...; if log2(n) is odd, a span of 2 is left over.
    if ((n_ >> (2 * stage_begin_.size())) == 2) {
        for (std::size_t j = 0; j < n_; j += 2) {
            const f32x4 ar = re[j], ai = im[j], br = re[j + 1], bi = im[j + 1];
            re[j] = ar + br, im[j] = ai + bi;
            re[j + 1] = ar - br, im[j + 1] = ai - bi;
        }
    }
    for (std::size_t stage = stage_begin_.size(); stage-- > 0;) {
        const std::size_t span = n_ >> (2 * stage);
        const std::size_t q = span / 4;
        const twiddle* tw = tw_.data() + stage_begin_[stage];
        for (std::size_t base = 0; base < n_; base += span) {
            f32x4 *r0 = re + base, *r1 = r0 + q, *r2 = r1 + q, *r3 = r2 + q;
            f32x4 *i0 = im + base, *i1 = i0 + q, *i2 = i1 + q, *i3 = i2 + q;
            for (std::size_t j = 0; j < q; ++j) {
                const twiddle& t = tw[j];
                const f32x4 w1r = splat(t.r1), w1i = splat(t.i1), w2r = splat(t.r2),
                            w2i = splat(t.i2), w3r = splat(t.r3), w3i = splat(t.i3);
                const f32x4 x2r = r1[j] * w2r + i1[j] * w2i, x2i = i1[j] * w2r - r1[j] * w2i;
                const f32x4 x1r = r2[j] * w1r + i2[j] * w1i, x1i = i2[j] * w1r - r2[j] * w1i;
                const f32x4 x3r = r3[j] * w3r + i3[j] * w3i, x3i = i3[j] * w3r - r3[j] * w3i;
                const f32x4 ar = r0[j] + x2r, ai = i0[j] + x2i;
                const f32x4 br = r0[j] - x2r, bi = i0[j] - x2i;
                const f32x4 cr = x1r + x3r, ci = x1i + x3i;
                const f32x4 dr = x3i - x1i, di = x1r - x3r;  // i * (x1 - x3)
                r0[j] = ar + cr, i0[j] = ai + ci;
                r1[j] = br + dr, i1[j] = bi + di;
                r2[j] = ar - cr, i2[j] = ai - ci;
                r3[j] = br - dr, i3[j] = bi - di;
            }
        }
    }
}

fft_double::fft_double(std::size_t n) : n_(n), tw_(n / 2) {
    for (std::size_t k = 0; k < n / 2; ++k) tw_[k] = std::polar(1.0, -two_pi * double(k) / double(n));
}

void fft_double::run(std::complex<double>* x, bool inverse) const {
    for (std::size_t i = 1, j = 0; i < n_; ++i) {
        std::size_t bit = n_ >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) std::swap(x[i], x[j]);
    }
    const double sign = inverse ? -1 : 1;
    for (std::size_t len = 2; len <= n_; len <<= 1) {
        const std::size_t half = len / 2, stride = n_ / len;
        for (std::size_t i = 0; i < n_; i += len)
            for (std::size_t k = 0; k < half; ++k) {
                const std::complex<double> v = x[i + k + half];
                const double wr = tw_[k * stride].real(), wi = sign * tw_[k * stride].imag();
                const std::complex<double> m(v.real() * wr - v.imag() * wi, v.real() * wi + v.imag() * wr);
                x[i + k + half] = x[i + k] - m;
                x[i + k] += m;
            }
    }
}

}  // namespace dsp::detail
