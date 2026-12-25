// Time-frequency synchronisation: find a known complex waveform in received
// samples at an unknown delay and frequency offset (cross-ambiguity search).
//
//   auto ref  = dsp::caf::reference::prepare(waveform, {sample_rate});
//   auto plan = dsp::caf::plan::prepare(*ref, config);
//   auto ws   = plan->make_workspace();
//   auto r    = plan->search(samples, request, *ws);
//
// References and plans are immutable and can be shared between threads. Each
// calling thread needs its own workspace. `search` does not allocate.
#pragma once

#include <complex>
#include <cstddef>
#include <memory>
#include <string_view>

#include "dsp/backend.hpp"
#include "dsp/status.hpp"
#include "dsp/views.hpp"

namespace dsp::caf {

/// How the delay-frequency cells are computed. All methods feed the same detector
/// and the same exact refinement, so they differ in speed, not in meaning.
enum class method {
    automatic,       ///< choose from a simple cost model
    reference,       ///< scalar double precision, straight from the definition; slow
    direct_int16,    ///< integer multiply-accumulate, one delay at a time
    direct_float32,  ///< the same loop in float32; used for float input instead of int16
    spectral,        ///< partitioned FFT correlation, many delays at once
};
const char* to_string(method m);
bool parse(std::string_view name, method& out);

enum class peak_policy {
    first_detection,  ///< work outwards from the centre and stop at the first detection
    strongest,        ///< visit the whole window, return the strongest peak
};

// ---------------------------------------------------------------- preparation

struct reference_config {
    double sample_rate_hz = 1;
    /// Coherent integration, in samples from the start of the reference; 0 = all.
    /// At least 64.
    std::size_t integration_length = 0;
    limits limit;
};

/// Everything derived from the waveform alone.
class reference {
public:
    static expected<reference> prepare(ring_view<cs16> waveform, const reference_config& config);
    static expected<reference> prepare(ring_view<cf32> waveform, const reference_config& config);

    std::size_t integration_length() const;
    double sample_rate_hz() const;
    double time_resolution_samples() const;  ///< about 1 / bandwidth
    double freq_resolution_hz() const;       ///< 1 / duration

    struct data;

private:
    friend class plan;
    std::shared_ptr<const data> data_;
};

struct plan_config {
    double freq_center_hz = 0;
    double freq_span_hz = 0;  ///< full width
    /// Delay span the plan is mostly used with, samples. Only steers `automatic`.
    double typical_time_span = 0;
    /// Width (one sigma) of the usual delay error, samples; 0 = unknown. Same use.
    double typical_time_sigma = 0;

    /// Grid points per resolution cell, at least 1. Larger is slower and sends
    /// fewer false candidates to refinement.
    double time_oversample = 2;
    double freq_oversample = 2;

    method how = method::automatic;
    backend simd = backend::automatic;
    /// 1, or 2 to search both sides of the centre in parallel. The result is the same.
    int threads = 1;
    /// Refine with a shorter interpolator (13 lags, not 17): a search with a detection
    /// is about 5 % faster, and above about 30 dB the delay error can reach two or three
    /// reported sigmas (DESIGN.md, "Refinement cost").
    bool fast_refinement = false;
    limits limit;
};

struct plan_info {
    method how = method::automatic;
    backend simd = backend::automatic;
    std::size_t integration_length = 0;
    std::size_t block_length = 0;  ///< samples summed coherently before the FFT
    std::size_t blocks = 0;
    std::size_t fft_size = 0;
    int bands = 1;           ///< pieces a very wide frequency window is cut into
    double delay_step = 0;   ///< samples
    double freq_step_hz = 0;
    std::size_t plan_bytes = 0;
    double prepare_us = 0;
};

/// Realised search grid.
struct grid {
    double delay_start = 0, delay_step = 0;
    std::size_t delay_count = 0;
    double freq_start_hz = 0, freq_step_hz = 0;
    std::size_t freq_count = 0;
};

// --------------------------------------------------------------------- search

struct search_request {
    // Delays are in samples from the start of the view to reference sample 0.
    double time_center = 0;
    double time_span = 0;  ///< full width

    /// Detection threshold: refined peak power over mean noise power per cell.
    /// Over M independent cells noise alone would cross it with probability of about
    /// M * exp(-10^(min_snr_db / 10)); refinement maximises over a continuous surface
    /// rather than sampling cells, and in white noise the measured rate, with M the
    /// resolution cells searched, is 14 times that at 10 to 11 dB, 18 times at 12 dB
    /// and about 40 times at 13 dB.
    /// Noise is the median level over the delays visited, so the capture should be
    /// about equally noisy across the window: if more than half of it is near silent
    /// (a gated or zero-filled capture), ordinary noise elsewhere reads as signal.
    double min_snr_db = 13;
    peak_policy policy = peak_policy::first_detection;

    /// Optional Gaussian prior widths (one sigma) about the centre; 0 = none. They
    /// rank competing candidates and never change the detection threshold.
    double time_prior_sigma = 0;
    double freq_prior_sigma_hz = 0;

    /// After a detection, look this many samples either side for a higher peak.
    /// Negative selects eight time-resolution cells.
    double guard_samples = -1;

    /// Checked several times per group of delays and before each refinement step.
    run_control control;

    /// Optional output: cell power (reference scaled to unit energy), row-major,
    /// delay_count rows of freq_count, as given by plan::geometry. Requires
    /// peak_policy::strongest and a single-band plan.
    span<float> surface;
};

enum class outcome {
    no_detection,
    detection,
    /// A peak passed the threshold but lies beyond the requested window. The
    /// estimates are filled in as a hint; search again with a wider window.
    widen,
};
const char* to_string(outcome o);

enum : unsigned {
    flag_window_clipped = 1,   ///< samples did not cover the whole delay window
    flag_noise_from_total = 2, ///< too few cells; noise taken from total power instead
    flag_ambiguous = 4,        ///< another delay came within 3 dB of the peak
    /// The reference couples delay and frequency strongly (a sweep, say): along that
    /// ridge, noise makes local maxima, and the error can be several times the
    /// reported sigmas. Across the ridge they hold.
    flag_ridge = 8,
    /// So many candidates (a strong sweep across a wide frequency window, say) that
    /// after 64 a side only those that could be stronger than the best so far were
    /// refined: weaker peaks were not examined.
    flag_capped = 16,
};

struct search_result {
    /// With deadline_expired or cancelled, the rest describes what was found so far.
    status code = status::ok;
    const char* message = "";
    outcome state = outcome::no_detection;

    // Valid for `detection` and `widen`. Model:
    //   samples[n] = a * ref(n - delay) * exp(2 pi i f (n - delay) / fs) + noise
    double delay = 0;                    ///< samples from view start
    double freq_hz = 0;
    std::complex<double> amplitude = 0;  ///< a
    double snr_db = 0;                   ///< refined peak power over mean noise cell power
    double correlation = 0;              ///< normalised correlation magnitude, 0..1
    /// Peak power over the strongest grid cell visited at any other delay; 0 if none.
    /// Grid cells can read up to about 2 dB low.
    double peak_ratio = 0;
    double delay_sigma = 0;              ///< one-sigma uncertainty, samples
    double freq_sigma_hz = 0;
    double noise_power = 0;              ///< per sample
    unsigned flags = 0;

    grid searched;  ///< with first_detection, the grid that would have been searched

    struct statistics {
        std::size_t hypotheses = 0;  ///< delays evaluated
        std::size_t candidates = 0;  ///< sent to exact refinement
        double execute_us = 0;
        std::size_t workspace_bytes = 0;
        method used = method::automatic;
    } stats;

    explicit operator bool() const { return code == status::ok && state == outcome::detection; }
};

/// Scratch memory for one caller at a time, tied to the plan that made it.
class workspace {
public:
    struct data;
    workspace(std::unique_ptr<data> d);
    ~workspace();
    workspace(workspace&&) noexcept;
    workspace& operator=(workspace&&) noexcept;
    std::size_t bytes() const;

private:
    friend class plan;
    std::unique_ptr<data> data_;
};

class plan {
public:
    static expected<plan> prepare(const reference& ref, const plan_config& config);
    expected<workspace> make_workspace(const limits& limit = {}) const;

    search_result search(ring_view<cs16> samples, const search_request& request, workspace& ws) const;
    search_result search(ring_view<cf32> samples, const search_request& request, workspace& ws) const;

    /// Grid that a search of `sample_count` samples would cover.
    grid geometry(const search_request& request, std::size_t sample_count) const;
    const plan_info& info() const;

    struct data;

private:
    std::shared_ptr<const data> data_;
};

}  // namespace dsp::caf
