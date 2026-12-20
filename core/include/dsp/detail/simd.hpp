// Four-lane float vector. GCC/Clang vector extensions map to NEON or SSE; the
// plain struct is for other compilers and for DSP_FORCE_SCALAR builds.
#pragma once

#include <cstdint>
#include <cstring>

#if defined(__aarch64__)
#include <arm_neon.h>
#elif defined(__SSE2__)
#include <emmintrin.h>
#endif

namespace dsp::detail {

#if defined(__GNUC__) && !defined(DSP_FORCE_SCALAR)
#define DSP_VECTOR_EXT 1
typedef float f32x4 __attribute__((vector_size(16)));
inline f32x4 splat(float v) { return f32x4{v, v, v, v}; }
/// Where p > best: best = p, index = j.
inline void keep_max(f32x4 p, f32x4 j, f32x4& best, f32x4& index) {
    const auto m = p > best;
    best = m ? p : best;
    index = m ? j : index;
}
#else
struct alignas(16) f32x4 {
    float v[4];
    float operator[](int i) const { return v[i]; }
    float& operator[](int i) { return v[i]; }
};
#define DSP_OP(op)                                                  \
    inline f32x4 operator op(const f32x4& a, const f32x4& b) {      \
        return {{a.v[0] op b.v[0], a.v[1] op b.v[1], a.v[2] op b.v[2], a.v[3] op b.v[3]}}; \
    }
DSP_OP(+) DSP_OP(-) DSP_OP(*)
#undef DSP_OP
inline f32x4& operator+=(f32x4& a, const f32x4& b) { return a = a + b; }
inline f32x4 splat(float v) { return {{v, v, v, v}}; }
inline void keep_max(const f32x4& p, const f32x4& j, f32x4& best, f32x4& index) {
    for (int i = 0; i < 4; ++i)
        if (p.v[i] > best.v[i]) best.v[i] = p.v[i], index.v[i] = j.v[i];
}
#endif

#if defined(DSP_VECTOR_EXT) && defined(__aarch64__)
inline f32x4 max4(f32x4 a, f32x4 b) { return f32x4(vmaxq_f32(float32x4_t(a), float32x4_t(b))); }
inline f32x4 min4(f32x4 a, f32x4 b) { return f32x4(vminq_f32(float32x4_t(a), float32x4_t(b))); }
#elif defined(DSP_VECTOR_EXT) && defined(__SSE2__)
inline f32x4 max4(f32x4 a, f32x4 b) { return f32x4(_mm_max_ps(a, b)); }
inline f32x4 min4(f32x4 a, f32x4 b) { return f32x4(_mm_min_ps(a, b)); }
#else
inline f32x4 max4(const f32x4& a, const f32x4& b) {
    f32x4 r;
    for (int i = 0; i < 4; ++i) r[i] = a[i] > b[i] ? a[i] : b[i];
    return r;
}
inline f32x4 min4(const f32x4& a, const f32x4& b) {
    f32x4 r;
    for (int i = 0; i < 4; ++i) r[i] = a[i] < b[i] ? a[i] : b[i];
    return r;
}
#endif
/// Exchange the lanes of a and b where `sign` is negative. Purely bitwise, so it is
/// exact whatever the magnitudes.
inline void swap_where_negative(const f32x4& sign, f32x4& a, f32x4& b) {
#if defined(DSP_VECTOR_EXT)
    using i32x4 = std::int32_t __attribute__((vector_size(16)));
    const i32x4 ia = i32x4(a), ib = i32x4(b), change = (ia ^ ib) & i32x4(sign < splat(0.f));
    a = f32x4(ia ^ change), b = f32x4(ib ^ change);
#else
    for (int i = 0; i < 4; ++i)
        if (sign[i] < 0) {
            const float t = a[i];
            a[i] = b[i], b[i] = t;
        }
#endif
}
inline float hmax(const f32x4& v) {
    const float a = v[0] > v[1] ? v[0] : v[1], b = v[2] > v[3] ? v[2] : v[3];
    return a > b ? a : b;
}

/// Interleave the low / high halves; and take the even / odd elements of a pair.
#if defined(DSP_VECTOR_EXT) && (defined(__clang__) || __GNUC__ >= 12)
inline f32x4 zip_low(f32x4 a, f32x4 b) { return __builtin_shufflevector(a, b, 0, 4, 1, 5); }
inline f32x4 zip_high(f32x4 a, f32x4 b) { return __builtin_shufflevector(a, b, 2, 6, 3, 7); }
inline f32x4 swap_pairs(f32x4 a) { return __builtin_shufflevector(a, a, 1, 0, 3, 2); }
inline f32x4 evens(f32x4 a, f32x4 b) { return __builtin_shufflevector(a, b, 0, 2, 4, 6); }
inline f32x4 odds(f32x4 a, f32x4 b) { return __builtin_shufflevector(a, b, 1, 3, 5, 7); }
#else
inline f32x4 zip_low(const f32x4& a, const f32x4& b) { return f32x4{a[0], b[0], a[1], b[1]}; }
inline f32x4 zip_high(const f32x4& a, const f32x4& b) { return f32x4{a[2], b[2], a[3], b[3]}; }
inline f32x4 swap_pairs(const f32x4& a) { return f32x4{a[1], a[0], a[3], a[2]}; }
inline f32x4 evens(const f32x4& a, const f32x4& b) { return f32x4{a[0], a[2], b[0], b[2]}; }
inline f32x4 odds(const f32x4& a, const f32x4& b) { return f32x4{a[1], a[3], b[1], b[3]}; }
#endif

inline f32x4 load4(const float* p) {
    f32x4 v;
    std::memcpy(&v, p, 16);
    return v;
}
inline void store4(float* p, const f32x4& v) { std::memcpy(p, &v, 16); }
inline float hsum(const f32x4& v) { return (v[0] + v[1]) + (v[2] + v[3]); }

inline void transpose4(f32x4& a, f32x4& b, f32x4& c, f32x4& d) {
    const f32x4 ab0 = zip_low(a, b), ab1 = zip_high(a, b), cd0 = zip_low(c, d), cd1 = zip_high(c, d);
#if defined(DSP_VECTOR_EXT) && (defined(__clang__) || __GNUC__ >= 12)
    a = __builtin_shufflevector(ab0, cd0, 0, 1, 4, 5);
    b = __builtin_shufflevector(ab0, cd0, 2, 3, 6, 7);
    c = __builtin_shufflevector(ab1, cd1, 0, 1, 4, 5);
    d = __builtin_shufflevector(ab1, cd1, 2, 3, 6, 7);
#else
    a = f32x4{ab0[0], ab0[1], cd0[0], cd0[1]};
    b = f32x4{ab0[2], ab0[3], cd0[2], cd0[3]};
    c = f32x4{ab1[0], ab1[1], cd1[0], cd1[1]};
    d = f32x4{ab1[2], ab1[3], cd1[2], cd1[3]};
#endif
}

}  // namespace dsp::detail
