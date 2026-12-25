// Max-log forward-backward for 8-state codes in 16-bit integers: the 8 states of one
// step fill one 128-bit vector, where float needs two. Max-log does not depend on the
// scale of its inputs, so each call scales them to integers and its outputs back.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

#include "dsp/detail/simd.hpp"
#include "trellis.hpp"

namespace dsp::turbo {

#if !defined(DSP_FORCE_SCALAR) && (defined(__aarch64__) || defined(__SSE2__))
namespace {

constexpr std::size_t S = 8;

#if defined(__aarch64__)
using v16 = int16x8_t;
inline v16 add(v16 a, v16 b) { return vqaddq_s16(a, b); }
inline v16 sub(v16 a, v16 b) { return vqsubq_s16(a, b); }
inline v16 max8(v16 a, v16 b) { return vmaxq_s16(a, b); }
inline v16 splat(std::int16_t v) { return vdupq_n_s16(v); }
inline v16 load(const std::int16_t* p) { return vld1q_s16(p); }
inline void store(std::int16_t* p, v16 v) { vst1q_s16(p, v); }
inline v16 zip_low(v16 a) { return vzip1q_s16(a, a); }   // a0 a0 a1 a1 a2 a2 a3 a3
inline v16 zip_high(v16 a) { return vzip2q_s16(a, a); }  // a4 a4 ... a7 a7
inline v16 evens(v16 a) { return vuzp1q_s16(a, a); }     // a0 a2 a4 a6 a0 a2 a4 a6
inline v16 odds(v16 a) { return vuzp2q_s16(a, a); }      // a1 a3 a5 a7 ...
inline std::int16_t hmax(v16 a) { return vmaxvq_s16(a); }
/// Maxima of a and of b.
inline void hmax2(v16 a, v16 b, int& ma, int& mb) { ma = vmaxvq_s16(a), mb = vmaxvq_s16(b); }
/// a where mask is all ones, b where it is zero.
inline v16 pick(v16 mask, v16 a, v16 b) { return vbslq_s16(vreinterpretq_u16_s16(mask), a, b); }
#else
using v16 = __m128i;
inline v16 add(v16 a, v16 b) { return _mm_adds_epi16(a, b); }
inline v16 sub(v16 a, v16 b) { return _mm_subs_epi16(a, b); }
inline v16 max8(v16 a, v16 b) { return _mm_max_epi16(a, b); }
inline v16 splat(std::int16_t v) { return _mm_set1_epi16(v); }
inline v16 load(const std::int16_t* p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
inline void store(std::int16_t* p, v16 v) { _mm_storeu_si128(reinterpret_cast<__m128i*>(p), v); }
inline v16 zip_low(v16 a) { return _mm_unpacklo_epi16(a, a); }
inline v16 zip_high(v16 a) { return _mm_unpackhi_epi16(a, a); }
// Lane 2 i is the low half of 32-bit lane i: sign-extend each half, then pack.
inline v16 evens(v16 a) {
    const v16 e = _mm_srai_epi32(_mm_slli_epi32(a, 16), 16);
    return _mm_packs_epi32(e, e);
}
inline v16 odds(v16 a) {
    const v16 o = _mm_srai_epi32(a, 16);
    return _mm_packs_epi32(o, o);
}
inline std::int16_t hmax(v16 a) {
    v16 m = _mm_max_epi16(a, _mm_shuffle_epi32(a, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_epi16(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    m = _mm_max_epi16(m, _mm_shufflelo_epi16(m, _MM_SHUFFLE(2, 3, 0, 1)));
    return std::int16_t(_mm_cvtsi128_si32(m));
}
inline void hmax2(v16 a, v16 b, int& ma, int& mb) {
    // Interleave, then fold: lane 0 ends with the maximum of a, lane 1 with that of b.
    v16 m = _mm_max_epi16(_mm_unpacklo_epi16(a, b), _mm_unpackhi_epi16(a, b));
    m = _mm_max_epi16(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(1, 0, 3, 2)));
    m = _mm_max_epi16(m, _mm_shuffle_epi32(m, _MM_SHUFFLE(2, 3, 0, 1)));
    const int both = _mm_cvtsi128_si32(m);
    ma = std::int16_t(both & 0xffff), mb = std::int16_t(both >> 16);
}
inline v16 pick(v16 mask, v16 a, v16 b) { return _mm_or_si128(_mm_and_si128(mask, a), _mm_andnot_si128(mask, b)); }
#endif

constexpr std::int16_t impossible = -16384;
/// The largest input magnitude maps to this over (1 + parities). Then a step's branch
/// metric is at most 2048 in magnitude, and the spread of the eight state metrics at
/// most about memory * 2 * 2048 = 12288, inside int16 with `impossible` below it.
/// The adds saturate in any case.
constexpr float full_scale = 4096;
/// Steps between normalisations: metrics grow by at most 2048 a step, so four steps
/// on top of the spread stay inside int16.
constexpr std::size_t normalise_every = 4;

/// Round to nearest, ties to even as the vector conversion does; |v| is at most 2048
/// here, far inside the range where adding 1.5 * 2^23 rounds exactly.
inline std::int16_t quantise(float v) {
    constexpr float shift = 12582912.f;
    return std::int16_t(int((v + shift) - shift));
}

/// Branch metrics of sixteen words, in a given order, from one step's scaled inputs
/// (input, then parities): the sum over the word's output bits of +-value.
struct branch_metrics {
    unsigned per = 0;  // values per step
#if defined(__aarch64__)
    // Each step's record holds the 2^per signed sums its words can take (see
    // `records`); each word picks one with a byte table lookup.
    uint8x16_t index[2];
    void operator()(const std::int16_t* v, v16& g0, v16& g1) const {
        const uint8x16_t table = per == 2 ? vreinterpretq_u8_u64(vld1q_dup_u64(reinterpret_cast<const std::uint64_t*>(v)))
                                          : vld1q_u8(reinterpret_cast<const std::uint8_t*>(v));
        g0 = vreinterpretq_s16_u8(vqtbl1q_u8(table, index[0]));
        g1 = vreinterpretq_s16_u8(vqtbl1q_u8(table, index[1]));
    }
#else
    // Values two at a time, broadcast as one 32-bit pair; pmaddwd against +-1 pairs
    // gives four words' sums per instruction.
    v16 sign[2][4];  // [pair of values][group of four words]
    void operator()(const std::int16_t* v, v16& g0, v16& g1) const {
        std::int32_t pair;
        std::memcpy(&pair, v, 4);
        const v16 b = _mm_set1_epi32(pair);
        v16 r[4];
        for (int q = 0; q < 4; ++q) r[q] = _mm_madd_epi16(b, sign[0][q]);
        if (per > 2) {
            std::memcpy(&pair, v + 2, 4);  // the scratch has room past the last value
            const v16 c = _mm_set1_epi32(pair);
            for (int q = 0; q < 4; ++q) r[q] = _mm_add_epi32(r[q], _mm_madd_epi16(c, sign[1][q]));
        }
        g0 = _mm_packs_epi32(r[0], r[1]), g1 = _mm_packs_epi32(r[2], r[3]);
    }
#endif
    /// words[i]: the word whose metric goes to position i.
    branch_metrics(const trellis& t, const unsigned* words) : per(1 + t.parities) {
        const auto bit_is_zero = [&](unsigned j, unsigned w) {
            return (j == 0 ? t.input[w] : t.parity[j - 1][w]) > 0;
        };
#if defined(__aarch64__)
        for (int h = 0; h < 2; ++h) {
            std::uint8_t m[16];
            for (int i = 0; i < 8; ++i) {
                unsigned e = 0;  // bit per - 1 - j set where bit j of the word is 1
                for (unsigned j = 0; j < per; ++j) e |= unsigned(!bit_is_zero(j, words[8 * h + i])) << (per - 1 - j);
                m[2 * i] = std::uint8_t(2 * e), m[2 * i + 1] = std::uint8_t(2 * e + 1);
            }
            index[h] = vld1q_u8(m);
        }
#else
        for (int pair = 0; pair < 2; ++pair)
            for (int q = 0; q < 4; ++q) {
                std::int16_t m[8];
                for (int i = 0; i < 4; ++i)
                    for (int e = 0; e < 2; ++e) {
                        const unsigned j = unsigned(2 * pair + e);
                        m[2 * i + e] = j >= per ? 0 : bit_is_zero(j, words[4 * q + i]) ? 1 : -1;
                    }
                sign[pair][q] = load(m);
            }
#endif
    }
};

/// Largest input magnitude used: clip_ratio times the mean non-zero parity magnitude
/// (the systematic inputs if there are no parity values), but no more than the
/// largest input.
constexpr float clip_ratio = 64;
/// The parities' part of clip_level: the limit they set (0 if all are zero) and their
/// largest magnitude.
void parity_part(unsigned parities, std::size_t N, const float* const* parity, float out[2]) {
    double sum = 0;
    std::size_t count = 0;
    float parity_top = 0;
    for (unsigned j = 0; j < parities; ++j)
        for (std::size_t k = 0; k < N; ++k) {
            const float v = std::abs(parity[j][k]);
            sum += double(v), count += v > 0, parity_top = std::max(parity_top, v);
        }
    out[0] = 0, out[1] = parity_top;
    if (count == 0) return;
    double limit = clip_ratio * sum / double(count);
    if (double(parity_top) > limit) {  // outliers: again without them
        double kept_sum = 0;
        std::size_t kept = 0;
        for (unsigned j = 0; j < parities; ++j)
            for (std::size_t k = 0; k < N; ++k)
                if (const double v = std::abs(parity[j][k]); v > 0 && v <= limit) kept_sum += v, ++kept;
        if (kept > 0) limit = clip_ratio * kept_sum / double(kept);
    }
    out[0] = float(limit);
}

float clip_level(const siso_args<float>& a) {
    const std::size_t N = a.steps;
    float top = 0;
    for (std::size_t k = 0; k < N; ++k) top = std::max(top, std::abs(a.input[k]));
    float level[2];
    if (a.parity_level) level[0] = a.parity_level[0], level[1] = a.parity_level[1];
    else parity_part(a.t->parities, N, a.parity, level);
    top = std::max(top, level[1]);
    if (level[0] > 0) return std::min(top, level[0]);
    // No parity values: the systematic inputs set the level, the same way.
    const float* const input[1] = {a.input};
    parity_part(1, N, input, level);
    return level[0] > 0 ? std::min(top, level[0]) : top;
}

float run(const siso_args<float>& a) {
    const trellis& t = *a.t;
    // One scale for the whole call: metrics are scale * (float metrics). It comes from
    // a robust level, not the largest input: one huge metric (a known bit, say) would
    // otherwise round all the others to 0. Inputs are clipped at clip_ratio times the
    // mean non-zero parity magnitude (taken again without the values beyond that, so
    // outliers do not set it); what clipping removes from an input is added back to
    // its posterior.
    const float top = clip_level(a);
    const float scale = top > 0 ? full_scale / float(1 + t.parities) / top : 1;
    const auto clip = [top](float x) { return std::clamp(x, -top, top); };

    // Forward: words in order (new state w mod 8 from old state w / 2). Backward: by
    // old state, words 2 s first, then words 2 s + 1.
    unsigned in_order[16], by_old[16];
    for (unsigned w = 0; w < 16; ++w) in_order[w] = w, by_old[w] = w < 8 ? 2 * w : 2 * (w - 8) + 1;
    const branch_metrics forward(t, in_order), backward(t, by_old);
    std::int16_t zero_mask[S];
    for (std::size_t s = 0; s < S; ++s) zero_mask[s] = t.even_is_zero[s] > 0 ? -1 : 0;
    const v16 even_zero = load(zero_mask);

    // Word masks for the outputs: by old state, whether word 2 s carries input 0 (for
    // the backward ordering); by word, whether it does (forward ordering).
    std::int16_t m[16];
    for (std::size_t w = 0; w < 16; ++w) m[w] = t.input[w] > 0 ? -1 : 0;
    const v16 word_zero0 = load(m), word_zero1 = load(m + 8);

    // The float scratch holds (steps + 1) * 8 floats, room for 2 (steps + 1) * 8 int16:
    // alpha for steps 0..m, beta for m..N, then the halved, scaled inputs (at most 4
    // per step, read up to 2 past the end).
    const std::size_t N = a.steps, mid = N / 2;
    std::int16_t* const A = reinterpret_cast<std::int16_t*>(a.alpha);
    std::int16_t* const B = A + (mid + 1) * S;
    std::int16_t* const q = A + (N + 2) * S;
    const float half = 0.5f * scale;
#if defined(__aarch64__)
    // Per step, the 2^per sums with every choice of signs (entry e negates value j
    // where bit per - 1 - j of e is set): 4 or 8 entries, within the 8 a step has.
    const unsigned per = forward.per, stride = 1u << per;
    std::size_t done = 0;
    if (per == 2) {  // the common case, eight steps at a time: entries I+P, I-P, P-I, -I-P
        const float32x4_t h = vdupq_n_f32(half), hi = vdupq_n_f32(top), lo = vdupq_n_f32(-top);
        for (; done + 8 <= N; done += 8) {
            const auto round4 = [&](const float* x) {
                return vqmovn_s32(vcvtnq_s32_f32(vmulq_f32(vminq_f32(vmaxq_f32(vld1q_f32(x), lo), hi), h)));
            };
            const auto round8 = [&](const float* x) { return vcombine_s16(round4(x), round4(x + 4)); };
            const int16x8_t i = round8(a.input + done), p = round8(a.parity[0] + done);
            const int16x8_t sum = vaddq_s16(i, p), diff = vsubq_s16(i, p);
            int16x8x4_t e;
            e.val[0] = sum, e.val[1] = diff, e.val[2] = vnegq_s16(diff), e.val[3] = vnegq_s16(sum);
            vst4q_s16(q + 4 * done, e);
        }
    }
    for (std::size_t k = done; k < N; ++k) {
        float x[1 + max_parity] = {a.input[k]};
        for (unsigned j = 0; j < t.parities; ++j) x[1 + j] = a.parity[j][k];
        std::int16_t v[1 + max_parity];
        for (unsigned j = 0; j < per; ++j) v[j] = quantise(half * clip(x[j]));
        for (unsigned e = 0; e < stride; ++e) {
            int sum = 0;
            for (unsigned j = 0; j < per; ++j) sum += (e >> (per - 1 - j) & 1) ? -v[j] : v[j];
            q[stride * k + e] = std::int16_t(sum);
        }
    }
#else
    const unsigned per = forward.per, stride = per;
    for (std::size_t k = 0; k < N; ++k) q[per * k] = quantise(half * clip(a.input[k]));
    for (unsigned j = 0; j < t.parities; ++j)
        for (std::size_t k = 0; k < N; ++k) q[per * k + 1 + j] = quantise(half * clip(a.parity[j][k]));
    q[per * N] = q[per * N + 1] = 0;
#endif
    const std::size_t info = a.info_steps;
    float* const posterior = a.posterior;

    alignas(16) const std::int16_t start[S] = {0,          impossible, impossible, impossible,
                                               impossible, impossible, impossible, impossible};
    v16 alpha = load(start);
    if (!posterior) {
        std::int64_t removed = 0;
        for (std::size_t k = 0; k < N; ++k) {
            v16 g0, g1;
            forward(q + stride * k, g0, g1);
            alpha = max8(add(zip_low(alpha), g0), add(zip_high(alpha), g1));
            if ((k + 1) % normalise_every == 0) {
                const std::int16_t best = hmax(alpha);
                removed += best;
                alpha = sub(alpha, splat(best));
            }
        }
        alignas(16) std::int16_t end[S];
        store(end, alpha);
        return float(double(removed + (a.terminated ? end[0] : hmax(alpha))) / double(scale));
    }

    // Both recursions at once, each a chain of dependent steps that the other can
    // overlap: alpha from the start and beta from the end, each storing its half; past
    // the middle, each gives the outputs with the other's stored half.
    v16 beta = a.terminated ? load(start) : splat(0);
    const auto step_alpha = [&](std::size_t k, v16& w0, v16& w1) {  // w: alpha + branch, by word
        v16 g0, g1;
        forward(q + stride * k, g0, g1);
        // New state t comes from old states t / 2 (words t) and t / 2 + 4 (words t + 8).
        w0 = add(zip_low(alpha), g0), w1 = add(zip_high(alpha), g1);
        alpha = max8(w0, w1);
        if ((k + 1) % normalise_every == 0) alpha = sub(alpha, splat(hmax(alpha)));
    };
    const auto step_beta = [&](std::size_t k, v16& even, v16& odd) {  // beta + branch, by old state
        v16 g0, g1;
        backward(q + stride * k, g0, g1);
        // Words 2 s and 2 s + 1 end in states 2 s mod 8 and 2 s + 1 mod 8.
        even = add(evens(beta), g0), odd = add(odds(beta), g1);
        const v16 before = max8(even, odd);
        beta = k % normalise_every == 0 ? sub(before, splat(hmax(before))) : before;
    };
    const float to_ratio = 1 / scale;
    const v16 floor = splat(-32768);
    store(A, alpha), store(B + (N - mid) * S, beta);
    std::size_t k = 0, j = N;
    v16 x0, x1, y0, y1;
    while (k < mid || j > mid) {  // beta takes one step more if N is odd
        if (k < mid) step_alpha(k, x0, x1), ++k, store(A + k * S, alpha);
        if (j > mid) --j, step_beta(j, y0, y1), store(B + (j - mid) * S, beta);
    }
    while (k < N || j > 0) {
        if (k < N) {
            const v16 after = load(B + (k + 1 - mid) * S);
            step_alpha(k, x0, x1);
            if (k < info) {
                const v16 c0 = add(x0, after), c1 = add(x1, after);
                const v16 z = max8(pick(word_zero0, c0, floor), pick(word_zero1, c1, floor));
                const v16 o = max8(pick(word_zero0, floor, c0), pick(word_zero1, floor, c1));
                int zero, one;
                hmax2(z, o, zero, one);
                posterior[k] = float(zero - one) * to_ratio + (a.input[k] - clip(a.input[k]));
            }
            ++k;
        }
        if (j > 0) {
            --j;
            step_beta(j, y0, y1);
            if (j < info) {
                const v16 from = load(A + j * S);
                const v16 z = add(from, y0), o = add(from, y1);
                int zero, one;
                hmax2(pick(even_zero, z, o), pick(even_zero, o, z), zero, one);
                posterior[j] = float(zero - one) * to_ratio + (a.input[j] - clip(a.input[j]));
            }
        }
    }
    return 0;
}

}  // namespace

void parity_stats(const trellis& t, std::size_t steps, const float* const* parity, float out[2]) {
    parity_part(t.parities, steps, parity, out);
}

siso_fn<float> siso_i16(const trellis& t) {
#if defined(__aarch64__)
    if (t.parities > 2) return nullptr;  // 16 sums: more than a step's room and one table
#endif
    return t.states == 8 ? run : nullptr;
}
#else
siso_fn<float> siso_i16(const trellis&) { return nullptr; }
void parity_stats(const trellis&, std::size_t, const float* const*, float out[2]) { out[0] = out[1] = 0; }
#endif

}  // namespace dsp::turbo
