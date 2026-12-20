// Timing helper for the benchmarks.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

#include "dsp/backend.hpp"

namespace testing {

inline volatile double sink;

/// Microseconds per call: the fastest tenth of at least five calls over `budget_ms`.
/// Other load on the machine only ever adds time, so this is steadier than a median.
template <class F>
double time_us(F&& f, double budget_ms = 60) {
    using clock = std::chrono::steady_clock;
    std::vector<double> t;
    f();  // warm up
    const auto begin = clock::now();
    while (t.size() < 5 || std::chrono::duration<double, std::milli>(clock::now() - begin).count() < budget_ms) {
        const auto a = clock::now();
        f();
        t.push_back(std::chrono::duration<double, std::micro>(clock::now() - a).count());
    }
    std::nth_element(t.begin(), t.begin() + long(t.size() / 10), t.end());
    return t[t.size() / 10];
}

inline std::vector<dsp::backend> available_backends() {
    std::vector<dsp::backend> out;
    for (dsp::backend b : {dsp::backend::reference, dsp::backend::simd128, dsp::backend::avx2})
        if (dsp::available(b)) out.push_back(b);
    return out;
}

}  // namespace testing
