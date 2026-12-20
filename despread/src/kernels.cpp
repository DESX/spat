#include "kernels.hpp"

#include "correlate_simd.hpp"
#include "dsp/detail/simd.hpp"

namespace dsp::despread {
namespace {

/// The definition, one sample at a time in double precision.
void correlate_reference(const correlate_args& a) {
    for (std::size_t k = 0; k < a.lag_count; ++k) {
        std::complex<double> sum = 0;
        for (std::size_t n = 0; n < a.n; ++n) {
            const float* x = a.x + 2 * (std::ptrdiff_t(n) + a.lags[k]);
            sum += std::complex<double>(x[0], x[1]) * std::complex<double>(a.rr[n], -a.ri[n]) *
                   std::polar(1.0, -(a.phase + a.step * double(n)));
        }
        a.re[k] = float(sum.real());
        a.im[k] = float(sum.imag());
    }
}
void convert_reference(const cs16* in, std::size_t n, float* out) {
    for (std::size_t i = 0; i < n; ++i) out[2 * i] = float(in[i].re), out[2 * i + 1] = float(in[i].im);
}

#if !defined(DSP_FORCE_SCALAR)
struct vec4 {
    static constexpr std::size_t width = 4;
    using f = detail::f32x4;
    static f load(const float* p) { return detail::load4(p); }
    static f splat(float v) { return detail::splat(v); }
    static float sum(const f& v) { return detail::hsum(v); }
    static void load_pairs(const float* p, f& re, f& im) {
        const f a = load(p), b = load(p + 4);
        re = detail::evens(a, b);
        im = detail::odds(a, b);
    }
};
#endif

}  // namespace

kernels select_kernels(backend b) {
#if defined(DSP_HAVE_AVX2) && !defined(DSP_FORCE_SCALAR)
    if (b == backend::avx2) return avx2_kernels();
#endif
#if !defined(DSP_FORCE_SCALAR)
    if (b == backend::simd128) return {correlate_simd<vec4>, convert_reference};  // auto-vectorised
#endif
    (void)b;
    return {correlate_reference, convert_reference};
}

}  // namespace dsp::despread
