// Iterative decoder for parallel-concatenated convolutional (turbo) codes.
//
//   auto plan = dsp::turbo::plan::prepare(config);
//   auto ws   = plan->make_workspace();
//   auto r    = plan->decode(metrics, outputs, control, *ws);
//
// Plans are immutable and can be shared between threads; a workspace serves one
// caller at a time. `decode` does not allocate.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "dsp/backend.hpp"
#include "dsp/status.hpp"
#include "dsp/views.hpp"

namespace dsp::turbo {

constexpr unsigned max_memory = 6;
constexpr unsigned max_parity = 3;
constexpr unsigned max_groups = 4;

/// Recursive systematic convolutional encoder given by its taps. Bit i of a mask is
/// the coefficient of D^i; bit 0 is the register input. The feedback must include
/// bit 0. Example, 8 states: feedback 1 + D^2 + D^3 = 0b1101, parity
/// 1 + D + D^3 = 0b1011. (Octal tap tables often list D^0 first: reverse those.)
struct constituent {
    unsigned memory = 3;
    std::uint32_t feedback = 0b1101;
    std::uint32_t parity[max_parity] = {0b1011};
    unsigned parity_count = 1;
};

enum class termination {
    both,        ///< each encoder is driven to state 0 by `memory` tail steps of its own
    first_only,  ///< only the first encoder is
    none,        ///< both end in an unknown state
};

/// What one received metric refers to. Positions not mentioned in the layout are
/// punctured; a position mentioned more than once is a repetition and adds up.
struct slot {
    enum class stream : std::uint8_t {
        systematic,              ///< step < block_size; beyond that, tail of encoder 1
        systematic_interleaved,  ///< input of encoder 2 in its own order; mainly its tail
        parity_first,            ///< parity output `index` of encoder 1
        parity_second,           ///< parity output `index` of encoder 2, in its own order
        ignored,
    };
    stream what = stream::systematic;
    std::uint8_t index = 0;
    std::uint8_t group = 0;  ///< inversion group, see inversion_policy
    std::uint32_t step = 0;  ///< trellis step, counting tail steps from block_size
};

enum class algorithm {
    log_map,  ///< exact up to a 0.001 approximation of the correction term
    max_log,  ///< correction left out; faster, a few tenths of a dB weaker
};

enum class metric_sign {
    positive_is_zero,
    positive_is_one,
};

/// When to stop before the iteration limit. A passing CRC always stops.
enum class convergence {
    none,
    stable_decisions,   ///< no bit changed for stable_count half iterations in a row
    /// Mean |log-likelihood ratio| reached reliability_target. The ratios include the
    /// channel's share, which on its own is about 4 * rate * Eb/N0 (as a ratio): set
    /// the target above that, or a strong channel stops after one half iteration.
    mean_reliability,
};

/// Cyclic redundancy check in the usual parametrisation. The check occupies the last
/// `width` bits of the block and covers all bits before it. Bits are taken in block
/// order, the first of each eight being the most significant of its byte.
struct crc_config {
    unsigned width = 0;  ///< 0 = no CRC; up to 64
    std::uint64_t polynomial = 0;  ///< without the leading term
    /// With initial and final_xor both 0 an all-zero block passes any CRC; such a block
    /// is accepted only if at least 70 % of its systematic metrics favour 0 (a sent
    /// all-zero block decodable at all gives 85 % or more), else it ends crc_failed.
    std::uint64_t initial = 0;
    bool reflect_in = false;  ///< needs a payload of whole bytes
    bool reflect_out = false;
    std::uint64_t final_xor = 0;
    bool most_significant_first = true;  ///< order in which the check bits are sent
};

/// Received metrics may be inverted, by group (a half-turn phase ambiguity, say).
/// Hypothesis h inverts group g if bit g of h is set.
struct inversion_policy {
    unsigned groups = 0;        ///< 0 = never inverted; otherwise 2^groups hypotheses
    unsigned ranked_count = 1;  ///< how many to decode, most plausible first
    bool exhaustive_fallback = true;  ///< then try the rest; only useful with a CRC
};

struct config {
    std::size_t block_size = 0;  ///< information bits, including the CRC
    constituent first, second;
    /// interleaver[i] is the block position of the i-th bit into encoder 2.
    span<const std::uint32_t> interleaver;
    span<const slot> layout;  ///< one entry per received metric
    termination ending = termination::both;
    /// If not 0, block_size / number of metrics must match this to within 2 percent.
    double code_rate = 0;

    metric_sign sign = metric_sign::positive_is_zero;
    /// Factor that turns metrics into log-likelihood ratios. Matters for log_map;
    /// max_log does not depend on it, as long as metrics times this stay within 10^4,
    /// where they are clamped (at 10^4 times the true ratio, 21 of 400 blocks failed at
    /// 1.5 dB that decode otherwise). mean_reliability is in these units too.
    double metric_scale = 1;

    algorithm algo = algorithm::log_map;
    /// With max_log and 8-state codes on a SIMD backend (and on AArch64 at most two
    /// parity bits per step): path metrics in 16 bits, the eight states in one vector.
    /// Inputs are scaled per half iteration, so no scale needs choosing. Same error
    /// rates as float; 1.35 times as fast on Neoverse N2, no faster on x86 or Neoverse
    /// V3. See DESIGN.md. Ignored otherwise.
    bool fixed_point = false;
    double extrinsic_scale = 0;  ///< 0 = default: 1 for log_map, 0.75 for max_log
    unsigned max_iterations = 8;
    convergence rule = convergence::stable_decisions;
    unsigned stable_count = 3;
    double reliability_target = 20;

    crc_config crc;
    inversion_policy inversion;

    backend simd = backend::automatic;
    limits limit;
};

/// Layout for the common case: for each step the systematic bit, then the parity bits
/// of encoder 1, then those of encoder 2; then the tail of encoder 1 (systematic,
/// parity per step) and that of encoder 2. A parity bit of step k is left out where
/// keep_first / keep_second, used cyclically, is 0.
std::vector<slot> make_layout(const config& c, span<const std::uint8_t> keep_first = {},
                              span<const std::uint8_t> keep_second = {});

std::uint64_t compute_crc(span<const std::uint8_t> bits, const crc_config& c);

enum class verdict {
    accepted,        ///< CRC passed
    crc_failed,      ///< every hypothesis tried, none passed
    converged,       ///< no CRC; the convergence rule was met
    unconverged,     ///< no CRC; stopped at the iteration limit
    no_information,  ///< all metrics were zero; nothing was decoded
};
const char* to_string(verdict v);

struct outputs {
    /// Best payload found (without CRC), one bit per byte; always written once
    /// something has been decoded.
    span<std::uint8_t> candidate;
    /// The payload, written only when the verdict is `accepted`.
    span<std::uint8_t> accepted;
    /// Final log-likelihood ratios of all block_size bits, in the sign of the input.
    span<float> reliabilities;
};

struct result {
    /// With deadline_expired or cancelled, the candidate so far is still reported.
    status code = status::ok;
    const char* message = "";
    verdict classification = verdict::unconverged;

    std::uint64_t received_crc = 0, computed_crc = 0;  ///< of the candidate
    std::uint32_t hypothesis = 0;                      ///< groups inverted in the candidate
    unsigned half_iterations = 0;        ///< spent on the candidate; 2 = one iteration
    unsigned stable_half_iterations = 0; ///< at the end, without any bit changing
    float mean_reliability = 0;

    struct statistics {
        unsigned hypotheses_tried = 0;
        unsigned total_half_iterations = 0;  ///< over all hypotheses
        double execute_us = 0;
        std::size_t workspace_bytes = 0;
        backend used = backend::automatic;
    } stats;

    /// True if there is a block worth using.
    explicit operator bool() const {
        return code == status::ok && (classification == verdict::accepted || classification == verdict::converged);
    }
};

struct plan_info {
    std::size_t metrics = 0;       ///< expected input length
    std::size_t payload_bits = 0;  ///< block_size less the CRC
    unsigned states = 0;
    double code_rate = 0;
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

    /// `control` is checked before every half iteration.
    result decode(ring_view<float> metrics, const outputs& out, const run_control& control, workspace& ws) const;
    result decode(ring_view<std::int16_t> metrics, const outputs& out, const run_control& control,
                  workspace& ws) const;

    const plan_info& info() const;
    struct data;

private:
    std::shared_ptr<const data> data_;
};

}  // namespace dsp::turbo
