// Correlation inner loops and the reference tables they use.
//
// With samples x = (xr, xi) and reference r = (rr, ri),
//     x * conj(r) = (xr*rr + xi*ri) + i (xi*rr - xr*ri).
// Storing the reference twice, as a = (rr, ri, ...) and b = (-ri, rr, ...), makes
// both parts plain real dot products against the interleaved samples: no
// deinterleaving, no shuffles.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dsp/aligned.hpp"
#include "dsp/backend.hpp"
#include "dsp/views.hpp"

namespace dsp::caf {

/// Samples accumulated in int32 before widening to int64.
constexpr std::size_t accumulate_run = 64;
/// Kernels process this many complex samples at a time; tables are zero padded.
constexpr std::size_t kernel_step = 8;
/// If the sum over a run of |rr| + |ri| is at most this, no int32 accumulator can
/// overflow, whatever the samples are: 32768 * 65535 < 2^31.
constexpr std::int64_t max_run_abs_sum = 65535;

inline std::size_t round_up(std::size_t n, std::size_t m) { return (n + m - 1) / m * m; }

struct dot_result { std::int64_t re, im; };

/// Loops selected at run time.
struct kernels {
    /// n: complex samples, a multiple of kernel_step.
    dot_result (*dot_i16)(const std::int16_t* x, const std::int16_t* a, const std::int16_t* b,
                          std::size_t n);
    /// The same for four delays `hop` complex samples apart, sharing the reference
    /// loads. Exact, like dot_i16.
    void (*dot_i16_x4)(const std::int16_t* x, std::size_t hop, const std::int16_t* a,
                       const std::int16_t* b, std::size_t n, dot_result* out);
    /// Four delays `hop` complex samples apart, sharing the reference loads.
    void (*dot_f32_x4)(const float* x, std::size_t hop, const float* a, const float* b, std::size_t n,
                       float* re, float* im);
};
/// `b` must be resolved and available.
kernels select_kernels(backend b);
kernels avx2_kernels();  // only in builds with DSP_HAVE_AVX2

void convert_to_float(const cs16* in, std::size_t n, float* out);

/// Reference scaled for the kernels. Multiplying a raw sum by `norm` gives the
/// correlation against a unit-energy reference. Rebuilding for the same or a shorter
/// length does not allocate.
struct ref_table {
    std::size_t length = 0;
    aligned_vector<std::int16_t> ia, ib;
    aligned_vector<float> fa, fb;
    float inorm = 0, fnorm = 0;

    /// Scale to the largest amplitude that provably cannot overflow.
    void build_i16(const cf32* r, std::size_t n);
    void build_f32(const cf32* r, std::size_t n);
    void reserve(std::size_t n);
    std::size_t bytes() const { return bytes_of(ia) + bytes_of(ib) + bytes_of(fa) + bytes_of(fb); }
};

}  // namespace dsp::caf
