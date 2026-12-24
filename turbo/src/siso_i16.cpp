// Max-log forward-backward for 8-state codes in 16-bit integers: the 8 states of one
// step fill one 128-bit vector, where float needs two. Max-log does not depend on the
// scale of its inputs, so each call scales them to integers and its outputs back.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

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

/// Round to nearest; |v| is at most 2048 here.
inline std::int16_t quantise(float v) { return std::int16_t(v + (v < 0 ? -0.5f : 0.5f)); }

/// Branch metrics of sixteen words, in a given order, from one step's scaled inputs
/// (input, then parities): the sum over the word's output bits of +-value.
struct branch_metrics {
    unsigned per = 0;  // values per step
#if defined(__aarch64__)
    v16 mask[1 + max_parity][2];  // all ones where the bit is 0
    void operator()(const std::int16_t* v, v16& g0, v16& g1) const {
        const v16 pos = vld1q_dup_s16(v), neg = vnegq_s16(pos);
        g0 = pick(mask[0][0], pos, neg), g1 = pick(mask[0][1], pos, neg);
        for (unsigned j = 1; j < per; ++j) {
            const v16 p = vld1q_dup_s16(v + j), n = vnegq_s16(p);
            g0 = add(g0, pick(mask[j][0], p, n)), g1 = add(g1, pick(mask[j][1], p, n));
        }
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
        for (unsigned j = 0; j < per; ++j)
            for (int h = 0; h < 2; ++h) {
                std::int16_t m[8];
                for (int i = 0; i < 8; ++i) m[i] = bit_is_zero(j, words[8 * h + i]) ? -1 : 0;
                mask[j][h] = load(m);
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

float run(const siso_args<float>& a) {
    const trellis& t = *a.t;
    // One scale for the whole call: metrics are scale * (float metrics).
    float top = 0;
    for (std::size_t k = 0; k < a.steps; ++k) {
        top = std::max(top, std::abs(a.input[k]));
        for (unsigned j = 0; j < t.parities; ++j) top = std::max(top, std::abs(a.parity[j][k]));
    }
    const float scale = top > 0 ? full_scale / float(1 + t.parities) / top : 1;

    // Forward: words in order (new state w mod 8 from old state w / 2). Backward: by
    // old state, words 2 s first, then words 2 s + 1.
    unsigned in_order[16], by_old[16];
    for (unsigned w = 0; w < 16; ++w) in_order[w] = w, by_old[w] = w < 8 ? 2 * w : 2 * (w - 8) + 1;
    const branch_metrics forward(t, in_order), backward(t, by_old);
    std::int16_t zero_mask[S];
    for (std::size_t s = 0; s < S; ++s) zero_mask[s] = t.even_is_zero[s] > 0 ? -1 : 0;
    const v16 even_zero = load(zero_mask);

    // The float scratch holds (steps + 1) * 8 floats: the int16 metrics take the first
    // half, the halved, scaled inputs (at most 4 per step, read up to 2 past the end)
    // the second.
    std::int16_t* alpha = reinterpret_cast<std::int16_t*>(a.alpha);
    std::int16_t* q = alpha + (a.steps + 1) * S;
    const unsigned per = forward.per;
    const float half = 0.5f * scale;
    for (std::size_t k = 0; k < a.steps; ++k) q[per * k] = quantise(half * a.input[k]);
    for (unsigned j = 0; j < t.parities; ++j)
        for (std::size_t k = 0; k < a.steps; ++k) q[per * k + 1 + j] = quantise(half * a.parity[j][k]);
    q[per * a.steps] = q[per * a.steps + 1] = 0;

    alignas(16) const std::int16_t start[S] = {0,          impossible, impossible, impossible,
                                               impossible, impossible, impossible, impossible};
    v16 now = load(start), g0, g1;
    std::int64_t removed = 0;
    store(alpha, now);
    for (std::size_t k = 0; k < a.steps; ++k) {
        forward(q + per * k, g0, g1);
        // New state t comes from old states t / 2 (words t) and t / 2 + 4 (words t + 8).
        now = max8(add(zip_low(now), g0), add(zip_high(now), g1));
        if ((k + 1) % normalise_every == 0) {
            const std::int16_t best = hmax(now);
            removed += best;
            now = sub(now, splat(best));
        }
        store(alpha + (k + 1) * S, now);
    }
    if (!a.posterior) {
        alignas(16) std::int16_t end[S];
        store(end, now);
        return float(double(removed + (a.terminated ? end[0] : hmax(now))) / double(scale));
    }

    v16 beta = a.terminated ? load(start) : splat(0);
    const float to_ratio = 1 / scale;
    for (std::size_t k = a.steps; k-- > 0;) {
        backward(q + per * k, g0, g1);
        // Words 2 s and 2 s + 1 end in states 2 s mod 8 and 2 s + 1 mod 8.
        const v16 even = add(evens(beta), g0), odd = add(odds(beta), g1);
        const v16 before = max8(even, odd);
        if (k < a.info_steps) {
            const v16 from = load(alpha + k * S);
            const v16 z = add(from, even), o = add(from, odd);
            int zero, one;
            hmax2(pick(even_zero, z, o), pick(even_zero, o, z), zero, one);
            a.posterior[k] = float(zero - one) * to_ratio;
        }
        beta = k % normalise_every == 0 ? sub(before, splat(hmax(before))) : before;
    }
    return 0;
}

}  // namespace

siso_fn<float> siso_i16(std::size_t states) { return states == 8 ? run : nullptr; }
#else
siso_fn<float> siso_i16(std::size_t) { return nullptr; }
#endif

}  // namespace dsp::turbo
