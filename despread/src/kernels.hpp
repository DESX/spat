// One symbol, all lags, in a single pass over the samples:
//     y[k] = sum_n x[n + lag[k]] * conj(r[n]) * exp(-i (phase + step * n))
// conj(r) times the rotation is computed once per n and shared by all lags.
#pragma once

#include <cstddef>

#include "dsp/backend.hpp"
#include "dsp/despread.hpp"

namespace dsp::despread {

/// The rotation restarts from a double-precision value this often, which bounds the
/// drift of the single-precision recurrence in between.
constexpr std::size_t rotator_run = 64;

struct correlate_args {
    const float* x;         // interleaved; lag 0 of sample 0
    const float *rr, *ri;   // reference, split
    std::size_t n;          // samples
    const int* lags;
    std::size_t lag_count;
    double phase, step;     // radians, radians per sample
    float *re, *im;         // lag_count results
};
using correlate_fn = void (*)(const correlate_args&);
/// Widen interleaved int16 to float.
using convert_fn = void (*)(const cs16* in, std::size_t n, float* out);

struct kernels {
    correlate_fn correlate;
    convert_fn convert;
};
kernels select_kernels(backend b);
kernels avx2_kernels();

}  // namespace dsp::despread
