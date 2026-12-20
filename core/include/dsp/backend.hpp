// Run-time choice of instruction set.
#pragma once

#include <string_view>

namespace dsp {

enum class backend {
    automatic,  ///< best available
    reference,  ///< plain scalar C++, the yardstick for the others
    simd128,    ///< NEON on aarch64, SSE2 on x86
    avx2,       ///< AVX2 + FMA, x86 only
};

const char* to_string(backend b);
/// "automatic", "reference", "simd128", "avx2"; for use with configuration files.
bool parse(std::string_view name, backend& out);

/// Whether this build and this CPU can run `b`. Always true for `reference`.
bool available(backend b);
/// Resolve `automatic`; other values are returned unchanged.
backend resolve(backend b);

}  // namespace dsp
