// Quantities derived from the reference waveform alone.
#pragma once

#include <complex>
#include <cstddef>
#include <vector>

#include "dsp/caf.hpp"
#include "dsp/detail/fft.hpp"

namespace dsp::caf {

constexpr int interp_half = 8;       // half width of the refinement interpolator, lags
constexpr int interp_half_fast = 6;  // the same with plan_config::fast_refinement
/// Kaiser-windowed sinc. Accurate only for |u| well below interp_half.
double interp_weight(double u);
/// All 2 half + 1 weights at once: w[j + half] = interp_weight(u - j), with the window
/// of half width half (at most interp_half).
void interp_weights(double u, double* w, int half = interp_half);

struct reference::data {
    std::size_t n = 0;  // integration length
    double fs = 0;      // Hz
    double energy = 0;  // sum |r|^2, original units
    std::vector<cf32> ref;
    std::vector<cf32> slope;  // band-limited derivative of ref, per sample

    double time_res = 0;   // samples, about 1 / bandwidth
    double bw_rms = 0;     // cycles per sample, about the mean frequency, ends left out
    double freq_mean = 0;  // cycles per sample
    double dur_rms = 0;    // samples, about the mean time
    double coupling = 0;   // time-frequency correlation coefficient, -1..1
    double edge = 0;       // share of the energy in an average end sample

    /// Autocorrelation over the energy at lags 0..size()-1, enough of the main lobe
    /// (3 resolution cells) to weigh coloured noise as a correlation cell sees it.
    std::vector<std::complex<double>> autocorr;
    std::ptrdiff_t ridge_step = 0;  // lags at which persistence along time is tested
    double ridge_expected[4] = {};  // and the reference's own |autocorrelation|^2 there
    /// Occupies so much of the band that interpolating between integer lags loses
    /// measurable power.
    bool critically_sampled = false;

    /// Returns a message if the waveform is unusable.
    template <class T>
    const char* build(ring_view<T> waveform, std::size_t length, double sample_rate);

    /// |autocorrelation|^2 at a fractional lag and zero frequency, 1 at lag 0.
    double autocorr2(double lag) const;
    /// Reference delayed by `frac` samples (0 <= frac < 1), band-limited, into
    /// out[0..n). `scratch` holds fft.size() elements.
    void delayed(double frac, std::complex<double>* scratch, cf32* out) const;

    detail::fft_double fft;
    std::size_t bytes() const;

private:
    std::vector<std::complex<double>> spectrum_;  // zero padded
    std::vector<double> power_;                   // |spectrum|^2
    double power_sum_ = 0;
    std::size_t cut_ = 0;  // FFT bin where the frequencies start: the band's lowest
};

}  // namespace dsp::caf
