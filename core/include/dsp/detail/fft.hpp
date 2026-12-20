// Small self-contained FFTs.
//  * fft4: float32, four independent transforms at once (one per vector lane),
//    in place. Forward output / inverse input are in bit-reversed order, so a
//    convolution needs no reordering at all.
//  * fft_double: plain double-precision transform for plan-time work.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "dsp/aligned.hpp"
#include "dsp/detail/simd.hpp"

namespace dsp::detail {

inline std::size_t next_pow2(std::size_t n) {
    std::size_t p = 1;
    while (p < n) p <<= 1;
    return p;
}

class fft4 {
public:
    explicit fft4(std::size_t n = 1);
    std::size_t size() const { return n_; }
    /// Position of bin k (0..n-1) in forward output.
    std::uint32_t position(std::size_t k) const { return bitrev_[k]; }

    void forward(f32x4* re, f32x4* im) const;
    /// Unscaled inverse.
    void inverse(f32x4* re, f32x4* im) const;
    std::size_t bytes() const { return bytes_of(bitrev_) + bytes_of(tw_); }

private:
    struct twiddle { float r1, i1, r2, i2, r3, i3; };
    std::size_t n_ = 1;
    std::vector<std::uint32_t> bitrev_;
    std::vector<twiddle> tw_;               // per radix-4 stage, largest span first
    std::vector<std::size_t> stage_begin_;  // offset into tw_ for each stage
};

/// Plain double-precision transform with its twiddles prepared up front. In place,
/// natural order, unscaled in both directions. Size must be a power of two.
class fft_double {
public:
    explicit fft_double(std::size_t n = 1);
    std::size_t size() const { return n_; }
    void run(std::complex<double>* x, bool inverse) const;

private:
    std::size_t n_;
    std::vector<std::complex<double>> tw_;
};

}  // namespace dsp::detail
