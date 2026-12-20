// Forward-backward recursions with the states of one step side by side in vectors,
// for 8 states and up. Same algorithm and schedule as siso_scalar, so results agree
// to rounding (and, for log-MAP, to the accuracy of the correction polynomial).
#include "dsp/detail/simd.hpp"
#include "trellis.hpp"

namespace dsp::turbo {

#if !defined(DSP_FORCE_SCALAR)
namespace {

using namespace detail;

constexpr float impossible = -1e20f;
constexpr std::size_t normalise_every = 16;  // steps; metrics stay far from overflow

/// max(a, b) + log(1 + exp(-|a - b|)). The correction is a polynomial on [0, 8] with
/// an error below 3e-4; beyond 8 the true value is itself below that.
template <bool Exact>
inline f32x4 max_star(f32x4 a, f32x4 b) {
    const f32x4 top = max4(a, b);
    if (!Exact) return top;
    const f32x4 d = min4(top - min4(a, b), splat(8.f));
    // Evaluated pairwise, not as one chain: the recursions wait for this result.
    const f32x4 d2 = d * d, d4 = d2 * d2;
    const f32x4 p01 = splat(6.93431243e-01f) + splat(-5.04269017e-01f) * d;
    const f32x4 p23 = splat(1.35121608e-01f) + splat(-7.80142219e-03f) * d;
    const f32x4 p45 = splat(-3.82902114e-03f) + splat(9.44424935e-04f) * d;
    const f32x4 p67 = splat(-8.68957243e-05f) + splat(2.95821794e-06f) * d;
    return top + ((p01 + p23 * d2) + (p45 + p67 * d2) * d4);
}

template <std::size_t S, bool Exact>
float run(const siso_args<float>& a) {
    constexpr std::size_t V = 2 * S / 4;  // vectors of transitions
    constexpr std::size_t H = S / 4;      // vectors of states
    const trellis& t = *a.t;
    f32x4 sign_input[V], sign_parity[max_parity][V], even_zero[H];
    for (std::size_t v = 0; v < V; ++v) {
        sign_input[v] = load4(t.input + 4 * v);
        for (unsigned j = 0; j < t.parities; ++j) sign_parity[j][v] = load4(t.parity[j] + 4 * v);
    }
    for (std::size_t h = 0; h < H; ++h) even_zero[h] = load4(t.even_is_zero + 4 * h);
    const auto gammas = [&](std::size_t k, f32x4* g) {
        const f32x4 in = splat(a.input[k]), p0 = splat(a.parity[0][k]);
        for (std::size_t v = 0; v < V; ++v) g[v] = in * sign_input[v] + p0 * sign_parity[0][v];
        for (unsigned j = 1; j < t.parities; ++j) {
            const f32x4 p = splat(a.parity[j][k]);
            for (std::size_t v = 0; v < V; ++v) g[v] = g[v] + p * sign_parity[j][v];
        }
    };
    const auto highest = [](const f32x4* m) {
        f32x4 top = m[0];
        for (std::size_t h = 1; h < H; ++h) top = max4(top, m[h]);
        return hmax(top);
    };

    f32x4 now[H], g[V];
    for (std::size_t h = 0; h < H; ++h) now[h] = splat(impossible);
    now[0][0] = 0;
    float removed = 0;
    for (std::size_t h = 0; h < H; ++h) store4(a.alpha + 4 * h, now[h]);
    for (std::size_t k = 0; k < a.steps; ++k) {
        gammas(k, g);
        f32x4 next[H];
        // New state t comes from old states t / 2 and t / 2 + S / 2.
        for (std::size_t h = 0; h < H; h += 2) {
            const f32x4 lo = now[h / 2], hi = now[h / 2 + H / 2];
            next[h] = max_star<Exact>(zip_low(lo, lo) + g[h], zip_low(hi, hi) + g[H + h]);
            next[h + 1] = max_star<Exact>(zip_high(lo, lo) + g[h + 1], zip_high(hi, hi) + g[H + h + 1]);
        }
        if ((k + 1) % normalise_every == 0) {
            const float top = highest(next);
            removed += top;
            for (std::size_t h = 0; h < H; ++h) next[h] = next[h] - splat(top);
        }
        for (std::size_t h = 0; h < H; ++h) now[h] = next[h], store4(a.alpha + (k + 1) * S + 4 * h, next[h]);
    }
    if (!a.posterior) return removed + (a.terminated ? now[0][0] : highest(now));

    f32x4 beta[H];
    for (std::size_t h = 0; h < H; ++h) beta[h] = splat(a.terminated ? impossible : 0.f);
    beta[0][0] = 0;
    for (std::size_t k = a.steps; k-- > 0;) {
        gammas(k, g);
        f32x4 before[H], zero = splat(impossible), one = splat(impossible);
        for (std::size_t h = 0; h < H; ++h) {
            // Words 2 s and 2 s + 1 for the four old states in vector h.
            const f32x4 a0 = beta[(2 * h) % H] + g[2 * h], a1 = beta[(2 * h + 1) % H] + g[2 * h + 1];
            const f32x4 even = evens(a0, a1), odd = odds(a0, a1);
            before[h] = max_star<Exact>(even, odd);
            if (k >= a.info_steps) continue;
            const f32x4 from = load4(a.alpha + k * S + 4 * h);
            f32x4 z = from + even, o = from + odd;  // branches by word, then by input bit
            swap_where_negative(even_zero[h], z, o);
            zero = h ? max_star<Exact>(zero, z) : z;
            one = h ? max_star<Exact>(one, o) : o;
        }
        if (k < a.info_steps) {
            const f32x4 m = max_star<Exact>(zip_low(zero, one), zip_high(zero, one));  // z o z' o'
            const f32x4 z = evens(m, m), o = odds(m, m);
            const f32x4 both = max_star<Exact>(evens(z, o), odds(z, o));  // z z o o
            a.posterior[k] = both[0] - both[2];
        }
        if (k % normalise_every == 0) {
            const float top = highest(before);
            for (std::size_t h = 0; h < H; ++h) before[h] = before[h] - splat(top);
        }
        for (std::size_t h = 0; h < H; ++h) beta[h] = before[h];
    }
    return 0;
}

template <std::size_t S>
float dispatch(const siso_args<float>& a) {
    return a.exact ? run<S, true>(a) : run<S, false>(a);
}

}  // namespace

siso_fn<float> siso_simd(std::size_t states) {
    switch (states) {
        case 8: return dispatch<8>;
        case 16: return dispatch<16>;
        case 32: return dispatch<32>;
        case 64: return dispatch<64>;
        default: return nullptr;
    }
}
#else
siso_fn<float> siso_simd(std::size_t) { return nullptr; }
#endif

}  // namespace dsp::turbo
