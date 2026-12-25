// Trellis tables. A transition is named by the register word w, 0 <= w < 2 S: bit 0 is
// the new register input, bits 1..memory the old state. So the old state is w >> 1,
// the new one w mod S, and everything about w follows from the tap masks.
#pragma once

#include <cstddef>
#include <cstdint>

#include "dsp/turbo.hpp"

namespace dsp::turbo {

constexpr std::size_t max_states = std::size_t{1} << max_memory;

inline unsigned odd_parity(std::uint32_t v) {
    v ^= v >> 16, v ^= v >> 8, v ^= v >> 4, v ^= v >> 2, v ^= v >> 1;
    return v & 1;
}

struct trellis {
    std::size_t states = 0;
    unsigned parities = 0;
    /// Half the sign of each output bit: +0.5 for 0, -0.5 for 1.
    alignas(16) float input[2 * max_states];
    alignas(16) float parity[max_parity][2 * max_states];
    /// Per old state s: +1 if word 2 s carries input 0, -1 if it carries input 1.
    alignas(16) float even_is_zero[max_states];

    explicit trellis(const constituent& c = {}) : states(std::size_t{1} << c.memory), parities(c.parity_count) {
        for (std::size_t w = 0; w < 2 * states; ++w) {
            input[w] = odd_parity(std::uint32_t(w) & c.feedback) ? -0.5f : 0.5f;
            for (unsigned j = 0; j < parities; ++j)
                parity[j][w] = odd_parity(std::uint32_t(w) & c.parity[j]) ? -0.5f : 0.5f;
        }
        for (std::size_t s = 0; s < states; ++s) even_is_zero[s] = input[2 * s] > 0 ? 1.f : -1.f;
    }
};

/// One pass of the forward-backward algorithm over one constituent code.
template <class R>
struct siso_args {
    const trellis* t;
    std::size_t steps;       // including tail
    std::size_t info_steps;  // results wanted for these
    bool terminated;         // ends in state 0
    bool exact;              // log-MAP rather than max-log
    const R* input;          // steps: systematic plus a-priori
    const R* parity[max_parity];
    R* posterior;            // info_steps log-likelihood ratios, positive = 0
    R* alpha;                // scratch, (steps + 1) * states
    /// For the 16-bit pass, optional: the parities' clip limit and largest magnitude
    /// (parity_stats); they do not change between iterations. Null = compute.
    const float* parity_level = nullptr;
};
/// Returns the metric of the best path if posterior is null (forward pass only).
template <class R>
using siso_fn = R (*)(const siso_args<R>&);

/// Textbook version, also used for codes too small for the SIMD one.
template <class R>
R siso_scalar(const siso_args<R>& a);
/// Null if there is no SIMD version for this many states.
siso_fn<float> siso_simd(std::size_t states);
/// Max-log in 16-bit metrics; null unless 8 states, a 128-bit integer unit and (on
/// AArch64) at most two parity bits.
siso_fn<float> siso_i16(const trellis& t);
/// For siso_args::parity_level: out[0] the clip limit the parities set (0 if they are
/// all zero, when the systematic inputs set it instead), out[1] their largest magnitude.
void parity_stats(const trellis& t, std::size_t steps, const float* const* parity, float out[2]);

}  // namespace dsp::turbo
