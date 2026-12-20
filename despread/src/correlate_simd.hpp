// The SIMD correlator, written once over a vector type V and instantiated in one
// translation unit per instruction set. V provides: width, f (vector type), load,
// splat, load_pairs (2 * width interleaved floats -> re, im), sum, mul_add.
#pragma once

#include <cmath>
#include <cstddef>

#include "kernels.hpp"

namespace dsp::despread {

namespace {
struct phasor {
    double re, im;
    static phasor at(double angle) { return {std::cos(angle), std::sin(angle)}; }
    friend phasor operator*(phasor a, phasor b) {
        return {a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re};
    }
};
}  // namespace

/// Lags are fixed at compile time per instantiation, which lets every accumulator
/// live in a register.
template <class V, std::size_t L>
static void correlate_lags(const correlate_args& a, const int* lags, float* out_re, float* out_im) {
    constexpr std::size_t W = V::width;
    typename V::f sr[L], si[L];
    for (std::size_t k = 0; k < L; ++k) sr[k] = si[k] = V::splat(0);
    const float* x[L];
    for (std::size_t k = 0; k < L; ++k) x[k] = a.x + 2 * lags[k];

    // Two interleaved rotators of W samples each; both advance by 2 W. All phases are
    // products of two sine/cosine pairs, in double precision.
    const phasor one = phasor::at(-a.step);
    float c0[2 * W], s0[2 * W];
    phasor p = {1, 0};
    for (std::size_t i = 0; i < 2 * W; ++i, p = p * one) c0[i] = float(p.re), s0[i] = float(p.im);
    const typename V::f cr = V::splat(float(p.re)), ci = V::splat(float(p.im));
    for (std::size_t i = 2 * W; i < rotator_run; i *= 2) p = p * p;  // now one run ahead
    const phasor run_ahead = p;
    phasor base = phasor::at(-a.phase);

    // Whole vectors only; padding the reference with zeros instead would let a NaN
    // just past the symbol through, as 0 * NaN.
    const std::size_t whole = a.n / (2 * W) * (2 * W);
    for (std::size_t run = 0; run < whole; run += rotator_run, base = base * run_ahead) {
        const std::size_t end = run + rotator_run < whole ? run + rotator_run : whole;
        const typename V::f br = V::splat(float(base.re)), bi = V::splat(float(base.im));
        typename V::f wr[2], wi[2];
        for (std::size_t h = 0; h < 2; ++h) {
            const typename V::f r = V::load(c0 + h * W), i = V::load(s0 + h * W);
            wr[h] = r * br - i * bi;
            wi[h] = r * bi + i * br;
        }
        for (std::size_t n = run; n < end; n += 2 * W)
            for (std::size_t h = 0; h < 2; ++h) {
                const std::size_t at = n + h * W;
                const typename V::f rr = V::load(a.rr + at), ri = V::load(a.ri + at);
                // conj(r) * w
                const typename V::f pr = rr * wr[h] + ri * wi[h], pi = rr * wi[h] - ri * wr[h];
                for (std::size_t k = 0; k < L; ++k) {
                    typename V::f xr, xi;
                    V::load_pairs(x[k] + 2 * at, xr, xi);
                    sr[k] = sr[k] + xr * pr - xi * pi;
                    si[k] = si[k] + xr * pi + xi * pr;
                }
                const typename V::f next = wr[h] * cr - wi[h] * ci;
                wi[h] = wr[h] * ci + wi[h] * cr;
                wr[h] = next;
            }
    }
    for (std::size_t k = 0; k < L; ++k) out_re[k] = V::sum(sr[k]), out_im[k] = V::sum(si[k]);

    p = phasor::at(-(a.phase + a.step * double(whole)));
    for (std::size_t n = whole; n < a.n; ++n, p = p * one) {
        const float wr = float(p.re), wi = float(p.im);
        const float pr = a.rr[n] * wr + a.ri[n] * wi, pi = a.rr[n] * wi - a.ri[n] * wr;
        for (std::size_t k = 0; k < L; ++k) {
            out_re[k] += x[k][2 * n] * pr - x[k][2 * n + 1] * pi;
            out_im[k] += x[k][2 * n] * pi + x[k][2 * n + 1] * pr;
        }
    }
}

template <class V>
static void correlate_simd(const correlate_args& a) {
    std::size_t k = 0;
    for (; k + 3 <= a.lag_count; k += 3) correlate_lags<V, 3>(a, a.lags + k, a.re + k, a.im + k);
    if (a.lag_count - k == 2) correlate_lags<V, 2>(a, a.lags + k, a.re + k, a.im + k);
    if (a.lag_count - k == 1) correlate_lags<V, 1>(a, a.lags + k, a.re + k, a.im + k);
}

}  // namespace dsp::despread
