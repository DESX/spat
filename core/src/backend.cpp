#include "dsp/backend.hpp"

#if defined(__aarch64__) && defined(__linux__)
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace dsp {

const char* to_string(backend b) {
    switch (b) {
        case backend::automatic: return "automatic";
        case backend::reference: return "reference";
        case backend::simd128: return "simd128";
        case backend::avx2: return "avx2";
    }
    return "unknown";
}

bool parse(std::string_view name, backend& out) {
    for (backend b : {backend::automatic, backend::reference, backend::simd128, backend::avx2})
        if (name == to_string(b)) return out = b, true;
    return false;
}

bool available(backend b) {
    switch (b) {
        case backend::automatic:
        case backend::reference: return true;
        case backend::simd128:
#if defined(DSP_FORCE_SCALAR)
            return false;
#elif defined(__aarch64__) && defined(__linux__)
            return (getauxval(AT_HWCAP) & HWCAP_ASIMD) != 0;
#else
            return true;  // SSE2 is part of x86-64; elsewhere the portable struct is used
#endif
        case backend::avx2:
#if defined(DSP_HAVE_AVX2) && !defined(DSP_FORCE_SCALAR)
            return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#else
            return false;
#endif
    }
    return false;
}

backend resolve(backend b) {
    if (b != backend::automatic) return b;
    for (backend c : {backend::avx2, backend::simd128})
        if (available(c)) return c;
    return backend::reference;
}

}  // namespace dsp
