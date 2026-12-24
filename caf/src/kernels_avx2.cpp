// Compiled with -mavx2 -mfma; only called after a run-time check. Keep library
// templates out of this file: an AVX2 copy of a shared inline function could be the
// one the linker keeps.
#include <immintrin.h>

#include "kernels.hpp"

namespace dsp::caf {
namespace {

dot_result dot_i16(const std::int16_t* x, const std::int16_t* a, const std::int16_t* b, std::size_t n) {
    const auto load = [](const std::int16_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    const auto widen_add = [](__m256i acc, __m256i v) {
        acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)));
        return _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)));
    };
    __m256i re = _mm256_setzero_si256(), im = re;
    while (n > 0) {
        const std::size_t run = n < accumulate_run ? n : accumulate_run;
        __m256i r = _mm256_setzero_si256(), i = r;
        for (std::size_t k = 0; k < 2 * run; k += 16) {
            const __m256i v = load(x + k);
            r = _mm256_add_epi32(r, _mm256_madd_epi16(v, load(a + k)));
            i = _mm256_add_epi32(i, _mm256_madd_epi16(v, load(b + k)));
        }
        re = widen_add(re, r);
        im = widen_add(im, i);
        x += 2 * run, a += 2 * run, b += 2 * run, n -= run;
    }
    alignas(32) std::int64_t r[4], i[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(r), re);
    _mm256_store_si256(reinterpret_cast<__m256i*>(i), im);
    return {r[0] + r[1] + r[2] + r[3], i[0] + i[1] + i[2] + i[3]};
}

void dot_i16_x4(const std::int16_t* x, std::size_t hop, const std::int16_t* a, const std::int16_t* b,
                std::size_t n, dot_result* out) {
    const auto load = [](const std::int16_t* p) {
        return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    };
    const auto widen_add = [](__m256i acc, __m256i v) {
        acc = _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_castsi256_si128(v)));
        return _mm256_add_epi64(acc, _mm256_cvtepi32_epi64(_mm256_extracti128_si256(v, 1)));
    };
    const std::int16_t* p[4] = {x, x + 2 * hop, x + 4 * hop, x + 6 * hop};
    __m256i re[4], im[4];
    for (int c = 0; c < 4; ++c) re[c] = im[c] = _mm256_setzero_si256();
    while (n > 0) {
        const std::size_t run = n < accumulate_run ? n : accumulate_run;
        __m256i r[4], i[4];
        for (int c = 0; c < 4; ++c) r[c] = i[c] = _mm256_setzero_si256();
        for (std::size_t k = 0; k < 2 * run; k += 16) {
            const __m256i ak = load(a + k), bk = load(b + k);
            for (int c = 0; c < 4; ++c) {
                const __m256i v = load(p[c] + k);
                r[c] = _mm256_add_epi32(r[c], _mm256_madd_epi16(v, ak));
                i[c] = _mm256_add_epi32(i[c], _mm256_madd_epi16(v, bk));
            }
        }
        for (int c = 0; c < 4; ++c) re[c] = widen_add(re[c], r[c]), im[c] = widen_add(im[c], i[c]), p[c] += 2 * run;
        a += 2 * run, b += 2 * run, n -= run;
    }
    for (int c = 0; c < 4; ++c) {
        alignas(32) std::int64_t r[4], i[4];
        _mm256_store_si256(reinterpret_cast<__m256i*>(r), re[c]);
        _mm256_store_si256(reinterpret_cast<__m256i*>(i), im[c]);
        out[c] = {r[0] + r[1] + r[2] + r[3], i[0] + i[1] + i[2] + i[3]};
    }
}

void dot_f32_x4(const float* x, std::size_t hop, const float* a, const float* b, std::size_t n,
                float* re, float* im) {
    __m256 r[4], i[4];
    for (int c = 0; c < 4; ++c) r[c] = i[c] = _mm256_setzero_ps();
    const float* p[4] = {x, x + 2 * hop, x + 4 * hop, x + 6 * hop};
    for (std::size_t k = 0; k < 2 * n; k += 8) {
        const __m256 ak = _mm256_loadu_ps(a + k), bk = _mm256_loadu_ps(b + k);
        for (int c = 0; c < 4; ++c) {
            const __m256 v = _mm256_loadu_ps(p[c] + k);
            r[c] = _mm256_fmadd_ps(v, ak, r[c]);
            i[c] = _mm256_fmadd_ps(v, bk, i[c]);
        }
    }
    const auto sums = [](const __m256* v) {
        const __m256 t = _mm256_hadd_ps(_mm256_hadd_ps(v[0], v[1]), _mm256_hadd_ps(v[2], v[3]));
        return _mm_add_ps(_mm256_castps256_ps128(t), _mm256_extractf128_ps(t, 1));
    };
    _mm_storeu_ps(re, sums(r));
    _mm_storeu_ps(im, sums(i));
}

}  // namespace

kernels avx2_kernels() { return {dot_i16, dot_i16_x4, dot_f32_x4}; }

}  // namespace dsp::caf
