#include "kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cassert>

#include "dsp/detail/simd.hpp"

#if defined(__ARM_NEON) && defined(__aarch64__) && !defined(DSP_FORCE_SCALAR)
#include <arm_neon.h>
#define DSP_NEON 1
#endif

namespace dsp::caf {

using namespace detail;

namespace {

dot_result dot_i16_scalar(const std::int16_t* x, const std::int16_t* a, const std::int16_t* b,
                            std::size_t n) {
    std::int64_t re = 0, im = 0;
    while (n > 0) {
        const std::size_t run = std::min(n, accumulate_run);
        std::int32_t sr = 0, si = 0;
        for (std::size_t i = 0; i < 2 * run; ++i) sr += std::int32_t(x[i]) * a[i];
        for (std::size_t i = 0; i < 2 * run; ++i) si += std::int32_t(x[i]) * b[i];
        re += sr;
        im += si;
        x += 2 * run, a += 2 * run, b += 2 * run, n -= run;
    }
    return {re, im};
}

void dot_i16_x4_scalar(const std::int16_t* x, std::size_t hop, const std::int16_t* a,
                       const std::int16_t* b, std::size_t n, dot_result* out) {
    for (std::size_t c = 0; c < 4; ++c) out[c] = dot_i16_scalar(x + 2 * c * hop, a, b, n);
}

void dot_f32_x4_scalar(const float* x, std::size_t hop, const float* a, const float* b, std::size_t n,
                       float* re, float* im) {
    for (std::size_t c = 0; c < 4; ++c) {
        const float* p = x + 2 * c * hop;
        float sr = 0, si = 0;
        for (std::size_t i = 0; i < 2 * n; ++i) sr += p[i] * a[i], si += p[i] * b[i];
        re[c] = sr, im[c] = si;
    }
}

#if DSP_NEON
dot_result dot_i16_neon(const std::int16_t* x, const std::int16_t* a, const std::int16_t* b,
                        std::size_t n) {
    int64x2_t re = vdupq_n_s64(0), im = vdupq_n_s64(0);
    while (n > 0) {
        const std::size_t run = std::min(n, accumulate_run);
        int32x4_t r0 = vdupq_n_s32(0), r1 = r0, i0 = r0, i1 = r0;
        for (std::size_t k = 0; k < run; k += kernel_step) {
            const int16x8_t x0 = vld1q_s16(x), x1 = vld1q_s16(x + 8);
            const int16x8_t a0 = vld1q_s16(a), a1 = vld1q_s16(a + 8);
            const int16x8_t b0 = vld1q_s16(b), b1 = vld1q_s16(b + 8);
            r0 = vmlal_s16(r0, vget_low_s16(x0), vget_low_s16(a0));
            i0 = vmlal_s16(i0, vget_low_s16(x0), vget_low_s16(b0));
            r1 = vmlal_high_s16(r1, x0, a0);
            i1 = vmlal_high_s16(i1, x0, b0);
            r0 = vmlal_s16(r0, vget_low_s16(x1), vget_low_s16(a1));
            i0 = vmlal_s16(i0, vget_low_s16(x1), vget_low_s16(b1));
            r1 = vmlal_high_s16(r1, x1, a1);
            i1 = vmlal_high_s16(i1, x1, b1);
            x += 16, a += 16, b += 16;
        }
        // Lanes hold disjoint parts of one run, so adding r0 + r1 is covered by
        // the same bound.
        re = vpadalq_s32(re, vaddq_s32(r0, r1));
        im = vpadalq_s32(im, vaddq_s32(i0, i1));
        n -= run;
    }
    return {vaddvq_s64(re), vaddvq_s64(im)};
}

// Four delays: the reference is loaded once for all of them, and the sixteen
// accumulators are independent, so the loop is limited by multiply throughput
// rather than by the latency of one accumulator chain.
void dot_i16_x4_neon(const std::int16_t* x, std::size_t hop, const std::int16_t* a,
                     const std::int16_t* b, std::size_t n, dot_result* out) {
    const std::int16_t* p[4] = {x, x + 2 * hop, x + 4 * hop, x + 6 * hop};
    int64x2_t re[4], im[4];
    for (int c = 0; c < 4; ++c) re[c] = im[c] = vdupq_n_s64(0);
    while (n > 0) {
        const std::size_t run = std::min(n, accumulate_run);
        int32x4_t r0[4], r1[4], i0[4], i1[4];
        for (int c = 0; c < 4; ++c) r0[c] = r1[c] = i0[c] = i1[c] = vdupq_n_s32(0);
        for (std::size_t k = 0; k < run; k += kernel_step) {
            const int16x8_t a0 = vld1q_s16(a), a1 = vld1q_s16(a + 8);
            const int16x8_t b0 = vld1q_s16(b), b1 = vld1q_s16(b + 8);
            for (int c = 0; c < 4; ++c) {
                const int16x8_t x0 = vld1q_s16(p[c]), x1 = vld1q_s16(p[c] + 8);
                r0[c] = vmlal_s16(r0[c], vget_low_s16(x0), vget_low_s16(a0));
                i0[c] = vmlal_s16(i0[c], vget_low_s16(x0), vget_low_s16(b0));
                r1[c] = vmlal_high_s16(r1[c], x0, a0);
                i1[c] = vmlal_high_s16(i1[c], x0, b0);
                r0[c] = vmlal_s16(r0[c], vget_low_s16(x1), vget_low_s16(a1));
                i0[c] = vmlal_s16(i0[c], vget_low_s16(x1), vget_low_s16(b1));
                r1[c] = vmlal_high_s16(r1[c], x1, a1);
                i1[c] = vmlal_high_s16(i1[c], x1, b1);
                p[c] += 16;
            }
            a += 16, b += 16;
        }
        for (int c = 0; c < 4; ++c) {
            re[c] = vpadalq_s32(re[c], vaddq_s32(r0[c], r1[c]));
            im[c] = vpadalq_s32(im[c], vaddq_s32(i0[c], i1[c]));
        }
        n -= run;
    }
    for (int c = 0; c < 4; ++c) out[c] = {vaddvq_s64(re[c]), vaddvq_s64(im[c])};
}
#endif

void dot_f32_x4_simd(const float* x, std::size_t hop, const float* a, const float* b, std::size_t n,
                     float* re, float* im) {
    const float *x0 = x, *x1 = x0 + 2 * hop, *x2 = x1 + 2 * hop, *x3 = x2 + 2 * hop;
    f32x4 r0 = splat(0), r1 = r0, r2 = r0, r3 = r0, i0 = r0, i1 = r0, i2 = r0, i3 = r0;
    for (std::size_t k = 0; k < 2 * n; k += 4) {
        const f32x4 ak = load4(a + k), bk = load4(b + k);
        const f32x4 v0 = load4(x0 + k), v1 = load4(x1 + k), v2 = load4(x2 + k), v3 = load4(x3 + k);
        r0 += v0 * ak, i0 += v0 * bk;
        r1 += v1 * ak, i1 += v1 * bk;
        r2 += v2 * ak, i2 += v2 * bk;
        r3 += v3 * ak, i3 += v3 * bk;
    }
    transpose4(r0, r1, r2, r3);
    transpose4(i0, i1, i2, i3);
    store4(re, (r0 + r1) + (r2 + r3));
    store4(im, (i0 + i1) + (i2 + i3));
}

}  // namespace

kernels select_kernels(backend b) {
#if defined(DSP_HAVE_AVX2) && !defined(DSP_FORCE_SCALAR)
    if (b == backend::avx2) return avx2_kernels();
#endif
    if (b == backend::reference) return {dot_i16_scalar, dot_i16_x4_scalar, dot_f32_x4_scalar};
#if DSP_NEON
    return {dot_i16_neon, dot_i16_x4_neon, dot_f32_x4_simd};
#else
    return {dot_i16_scalar, dot_i16_x4_scalar, dot_f32_x4_simd};  // compilers turn this dot product into pmaddwd
#endif
}

void convert_to_float(const cs16* in, std::size_t n, float* out) {
    // A flat loop over the interleaved pairs vectorises with plain loads and stores.
    const std::int16_t* v = reinterpret_cast<const std::int16_t*>(in);
    for (std::size_t i = 0; i < 2 * n; ++i) out[i] = float(v[i]);
}

void ref_table::build_i16(const cf32* r, std::size_t n) {
    length = n;
    const std::size_t padded = round_up(n, kernel_step);
    double worst = 0, peak = 0;
    for (std::size_t s = 0; s < n; s += accumulate_run) {
        const float* v = reinterpret_cast<const float*>(r + s);
        const std::size_t count = 2 * std::min(n - s, accumulate_run);
        f32x4 sum = splat(0), top = splat(0);
        std::size_t i = 0;
        for (; i + 4 <= count; i += 4) {
            const f32x4 x = load4(v + i), size = max4(x, splat(0) - x);
            sum += size, top = max4(top, size);
        }
        float rest = hsum(sum), high = hmax(top);
        for (; i < count; ++i) rest += std::abs(v[i]), high = std::max(high, std::abs(v[i]));
        worst = std::max(worst, double(rest)), peak = std::max(peak, double(high));
    }
    // Rounding to integers can add at most 1/2 per component; the rest of the margin
    // is for the float arithmetic here.
    const float scale = float(std::min(double(max_run_abs_sum - std::int64_t(accumulate_run) - 8) / worst, 32766.0 / peak));
    ia.resize(2 * padded), ib.resize(2 * padded);  // every element is written below
    std::fill(ia.begin() + long(2 * n), ia.end(), std::int16_t(0)), std::fill(ib.begin() + long(2 * n), ib.end(), std::int16_t(0));
    double energy = 0;
    for (std::size_t s = 0; s < n; s += accumulate_run) {
        const std::size_t count = std::min(n - s, accumulate_run);
        const float* v = reinterpret_cast<const float*>(r + s);
        std::int16_t *a = ia.data() + 2 * s, *b = ib.data() + 2 * s;
        // The squares of a run sum to at most max_run_abs_sum^2, below 2^32.
        std::uint32_t sum = 0, squares = 0;
        for (std::size_t i = 0; i < 2 * count; ++i) {
            const float x = v[i] * scale;
            const std::int32_t q = std::int32_t(x + (x < 0 ? -0.5f : 0.5f));
            a[i] = std::int16_t(q);
            sum += std::uint32_t(q < 0 ? -q : q), squares += std::uint32_t(q * q);
        }
        for (std::size_t i = 0; i < count; ++i) b[2 * i] = std::int16_t(-a[2 * i + 1]), b[2 * i + 1] = a[2 * i];
        assert(sum <= max_run_abs_sum);
        (void)sum;
        energy += squares;
    }
    inorm = float(1.0 / std::sqrt(energy));
}

void ref_table::build_f32(const cf32* r, std::size_t n) {
    length = n;
    const std::size_t padded = round_up(n, kernel_step);
    // Sized without filling (every element is written below): the tables are large
    // enough that a separate zero pass costs as much as building them.
    fa.resize(2 * padded), fb.resize(2 * padded);
    std::fill(fa.begin() + long(2 * n), fa.end(), 0.f), std::fill(fb.begin() + long(2 * n), fb.end(), 0.f);
    double energy = 0;
    for (std::size_t i = 0; i < n; ++i) {
        fa[2 * i] = r[i].real(), fa[2 * i + 1] = r[i].imag();
        fb[2 * i] = -r[i].imag(), fb[2 * i + 1] = r[i].real();
        energy += double(std::norm(r[i]));
    }
    fnorm = float(1.0 / std::sqrt(energy));
}

void ref_table::reserve(std::size_t n) {
    const std::size_t padded = 2 * round_up(n, kernel_step);
    ia.reserve(padded), ib.reserve(padded), fa.reserve(padded), fb.reserve(padded);
}

}  // namespace dsp::caf
