// Despreading and tracking: correlate synchronised samples with known per-symbol
// sequences while closing a carrier loop and a timing loop.
//
//   auto plan = dsp::despread::plan::prepare(config);
//   auto ws   = plan->make_workspace();
//   auto r    = plan->run(samples, state, outputs, control, *ws);
//
// Plans are immutable and can be shared between threads; a workspace serves one
// caller at a time. `run` does not allocate.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <memory>

#include "dsp/backend.hpp"
#include "dsp/status.hpp"
#include "dsp/views.hpp"

namespace dsp::despread {

enum class modulation {
    bpsk,  ///< one bit per symbol on the real axis
    qpsk,  ///< two bits per symbol, real then imaginary, points at (+-1 +-i) / sqrt(2)
};

/// A run of consecutive symbols handled alike. Regions follow each other in order.
struct region {
    enum class kind {
        /// Content known and part of the sequences: full-range phase detector, no bits.
        training,
        data,  ///< Unknown content: decision-directed phase detector, bits produced.
    };
    kind what = kind::data;
    std::size_t symbols = 0;
};

/// Polarity of soft metrics and the hard bits derived from them.
enum class polarity {
    positive_is_zero,
    positive_is_one,
};

constexpr std::size_t max_lags = 8;

/// How the timing loop measures delay.
enum class timing_detector {
    /// (|L| - |E|) / (|L| + |E|): needs no phase lock, but noise in |L| and |E| shrinks
    /// it (to about half at 3 dB per symbol), so weak signals need a larger
    /// timing_error_scale and still drift away slowly.
    noncoherent,
    /// Re((L - E) conj(decision)) over the running mean amplitude: noise enters with
    /// mean zero, so the gain holds at low SNR. Needs the carrier loop locked (it uses
    /// the decided symbol on data, the known one on training).
    coherent,
};

struct config {
    // ---- sequences
    /// sequence_count sequences of chips_per_symbol complex chips, one after the
    /// other. Symbol k of the run uses sequence k % sequence_count. Copied by prepare.
    span<const cf32> chips;
    std::size_t sequence_count = 1;
    std::size_t chips_per_symbol = 0;
    std::size_t samples_per_chip = 1;  ///< each chip is held this many samples

    span<const region> regions;  ///< copied by prepare
    modulation mod = modulation::bpsk;

    // ---- correlation lags, in samples relative to the prompt. Must contain 0.
    int lags[max_lags] = {0};
    std::size_t lag_count = 1;
    /// Lags the timing detector compares. Both must be in the list if the timing loop
    /// is on. Their distance from the prompt should be the same.
    int early_lag = 0, late_lag = 0;

    // ---- loops. Bandwidths are one-sided noise bandwidths times the symbol period;
    // 0 switches the loop off.
    double carrier_bandwidth = 0.01;  ///< second order, tracks phase and frequency
    double carrier_damping = 0.7071;
    double timing_bandwidth = 0;      ///< first order, tracks delay
    timing_detector detector = timing_detector::noncoherent;

    /// Normalised early-late difference, -1..1, to delay error in samples. 0: derived
    /// from the chips at prepare (plan_info::timing_error_scale gives it), right for
    /// strong symbols: p - d for chips held p samples and lags d away (for an
    /// uncorrelated code), corrected for the code's own correlation, which moves it by
    /// up to 14 % for GPS C/A codes. Noise in the early and late values adds to both and
    /// shrinks the difference, so for symbols weaker than their noise the scale must
    /// grow: the end-to-end example needs 4 times the strong-signal value at -2 dB per
    /// symbol, and with the strong-signal value its loop never noticed a 20 ppm clock
    /// error.
    double timing_error_scale = 0;
    /// Limit on one symbol's scaled error, samples. It must stay above that error's
    /// noise, or clipping biases the mean towards 0: at 3 dB per symbol one symbol's
    /// error has about a sample of noise, and a limit of 1 cost a third of the delay.
    double timing_error_clamp = 1;
    /// The sample pointer moves by one when the tracked delay has exceeded this many
    /// samples, with the same sign, for adjust_debounce symbols in a row. More than
    /// 0.5, or the pointer would oscillate.
    double adjust_threshold = 0.6;
    unsigned adjust_debounce = 2;

    // ---- decisions
    float soft_scale = 1;  ///< soft = soft_scale * polarity * component of the symbol
    polarity soft_polarity = polarity::positive_is_zero;

    backend simd = backend::automatic;
    limits limit;
};

/// Everything carried from one symbol to the next. Feed the final state of one call
/// into the next to continue; `symbol` selects region and sequence.
struct state {
    std::size_t symbol = 0;     ///< next symbol, counted from the start of the regions
    std::int64_t sample = 0;    ///< its first prompt sample, relative to the view
    double phase = 0;           ///< carrier phase at that sample, radians
    double frequency = 0;       ///< radians per sample
    double delay = 0;           ///< tracked delay not yet applied, samples
    std::int32_t pending = 0;   ///< signed count of symbols beyond adjust_threshold
    double amplitude = 0;       ///< running mean of the prompt's in-phase amplitude (coherent timing)
    /// Aiding, set by the caller: delay gained per sample (e.g. the code Doppler from
    /// the carrier frequency, frequency / (2 pi f_carrier) times the chip rate ratio).
    /// Added to the tracked delay every symbol, so the timing loop sees only what is
    /// left; works with the timing loop off too. Kept as given.
    double delay_rate = 0;
};

struct adjustment {
    std::uint32_t symbol = 0;  ///< applied after this symbol
    std::int32_t samples = 0;  ///< +1: a sample was skipped, -1: one was used twice
};

/// Caller-owned outputs; any may be left empty. Otherwise each must have room for the
/// whole run, as given by plan::sizes.
struct outputs {
    span<cf32> symbols;      ///< despread prompt values, normalised by sequence energy
    span<cf32> lag_values;   ///< lag_count per symbol, in list order
    span<float> soft;        ///< one per bit, data regions only
    span<std::uint8_t> hard; ///< 0 or 1, likewise
    /// Ring history. If more adjustments occur than fit, the first ones are kept and
    /// result::adjustments still counts all of them.
    span<adjustment> adjustments;
};

struct result {
    /// ok: all symbols done. insufficient_input: ran out of samples; `final` can be
    /// continued with more. Other codes: stopped early, also resumable.
    status code = status::ok;
    const char* message = "";
    state final;

    std::size_t symbols = 0;      ///< processed by this call
    std::size_t bits = 0;
    std::size_t adjustments = 0;

    // Quality, over the symbols of this call.
    float amplitude = 0;       ///< mean signal amplitude in the decision direction
    float noise_variance = 0;  ///< complex, per symbol, about that amplitude
    /// amplitude^2 / noise_variance: an error-vector ratio of the despread symbols, so
    /// residual phase and timing error count as noise. While a loop pulls in, or with
    /// no carrier loop and a phase offset, it reads below the channel's symbol SNR.
    /// On data symbols the amplitude is taken after hard decisions, so at low SNR it
    /// reads high: noise alone reads about -3.4 dB (BPSK) or +2.4 dB (QPSK), and 0 dB
    /// reads 0.9 dB (BPSK) or 3.4 dB (QPSK); it is within 0.2 dB from about 5 dB (BPSK)
    /// or 8 dB (QPSK).
    /// Training symbols are known and read without that bias. Not a lock test.
    float snr_db = 0;
    /// Mean of cos(M e) for the phase error e after the decision, M = 2 (BPSK) or 4
    /// (QPSK) on data symbols, 1 on training symbols: 1 = locked, about 0 for noise
    /// alone or a lost lock.
    float phase_lock = 0;
    float phase_error_rms = 0; ///< detector output, radians

    struct statistics {
        double execute_us = 0;
        std::size_t samples = 0;  ///< consumed
        std::size_t workspace_bytes = 0;
        backend used = backend::automatic;
    } stats;

    explicit operator bool() const { return code == status::ok; }
};

struct plan_info {
    std::size_t symbols = 0, bits = 0;  ///< in all regions
    std::size_t samples_per_symbol = 0;
    /// Samples needed beyond the last prompt sample, and before the first.
    std::size_t lookahead = 0, lookbehind = 0;
    double timing_error_scale = 0;  ///< used: config's, or derived from the chips
    backend simd = backend::automatic;
    std::size_t plan_bytes = 0;
    double prepare_us = 0;
};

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
    static expected<plan> prepare(const config& c);
    expected<workspace> make_workspace(const limits& limit = {}) const;

    /// Process symbols from `start` to the end of the regions, or until the samples
    /// run out. `control` is checked before every symbol.
    result run(ring_view<cf32> samples, const state& start, const outputs& out,
               const run_control& control, workspace& ws) const;
    result run(ring_view<cs16> samples, const state& start, const outputs& out,
               const run_control& control, workspace& ws) const;

    const plan_info& info() const;
    struct data;

private:
    std::shared_ptr<const data> data_;
};

}  // namespace dsp::despread
