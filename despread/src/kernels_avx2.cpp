// Compiled with -mavx2 -mfma; only called after a run-time check. Everything here has
// internal linkage, so no AVX2 code can stand in for a shared inline function.
#include <immintrin.h>

#include "correlate_simd.hpp"

namespace dsp::despread {
namespace {

struct vec8 {
    static constexpr std::size_t width = 8;
    using f = __m256;
    static f load(const float* p) { return _mm256_loadu_ps(p); }
    static f splat(float v) { return _mm256_set1_ps(v); }
    static float sum(const f& v) {
        alignas(32) float t[8];
        _mm256_store_ps(t, v);
        return ((t[0] + t[1]) + (t[2] + t[3])) + ((t[4] + t[5]) + (t[6] + t[7]));
    }
    static void load_pairs(const float* p, f& re, f& im) {
        const f a = load(p), b = load(p + 8);
        const f lo = _mm256_permute2f128_ps(a, b, 0x20), hi = _mm256_permute2f128_ps(a, b, 0x31);
        re = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(2, 0, 2, 0));
        im = _mm256_shuffle_ps(lo, hi, _MM_SHUFFLE(3, 1, 3, 1));
    }
};

void convert(const cs16* in, std::size_t n, float* out) {
    std::size_t i = 0;
    for (; i + 4 <= n; i += 4) {
        const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(in + i));
        _mm256_storeu_ps(out + 2 * i, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(v)));
    }
    for (; i < n; ++i) out[2 * i] = float(in[i].re), out[2 * i + 1] = float(in[i].im);
}

}  // namespace

kernels avx2_kernels() { return {correlate_simd<vec8>, convert}; }

}  // namespace dsp::despread
