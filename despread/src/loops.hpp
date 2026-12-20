// Loop filter arithmetic, free of any signal processing so it can be tested alone.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace dsp::despread {

/// Second-order loop: correction to the phase and to the frequency, per unit of
/// phase error, for a one-sided noise bandwidth `bt` (times the update period).
struct carrier_gains {
    double phase = 0, frequency = 0;  // frequency: per update period
    static carrier_gains design(double bt, double damping) {
        if (bt <= 0) return {};
        const double theta = bt / (damping + 1 / (4 * damping));
        const double d = 1 + 2 * damping * theta + theta * theta;
        return {4 * damping * theta / d, 4 * theta * theta / d};
    }
};

/// First-order loop: share of the error taken over per update.
inline double timing_gain(double bt) { return bt <= 0 ? 0 : 4 * bt / (1 + 2 * bt); }

/// Turns the tracked delay into whole-sample moves. Returns -1, 0 or +1.
inline int decide_adjustment(double delay, double threshold, unsigned debounce, std::int32_t& pending) {
    const int side = delay > threshold ? 1 : delay < -threshold ? -1 : 0;
    if (side == 0) return pending = 0, 0;
    pending = (pending > 0) == (side > 0) && pending != 0 ? pending + side : side;
    if (unsigned(pending < 0 ? -pending : pending) < debounce) return 0;
    pending = 0;
    return side;
}

}  // namespace dsp::despread
