#include <algorithm>
#include <cmath>

#include "trellis.hpp"

namespace dsp::turbo {

namespace {
constexpr double impossible = -1e20;

template <class R>
R max_star(R a, R b, bool exact) {
    const R top = std::max(a, b);
    return exact ? top + std::log1p(std::exp(-std::abs(a - b))) : top;
}
}  // namespace

template <class R>
R siso_scalar(const siso_args<R>& a) {
    const trellis& t = *a.t;
    const std::size_t S = t.states;
    const auto gamma = [&](std::size_t k, std::size_t w) {
        R g = a.input[k] * R(t.input[w]);
        for (unsigned j = 0; j < t.parities; ++j) g += a.parity[j][k] * R(t.parity[j][w]);
        return g;
    };
    std::fill(a.alpha, a.alpha + S, R(impossible));
    a.alpha[0] = 0;
    R removed = 0;
    for (std::size_t k = 0; k < a.steps; ++k) {
        const R* from = a.alpha + k * S;
        R* to = a.alpha + (k + 1) * S;
        for (std::size_t s = 0; s < S; ++s)
            to[s] = max_star(from[s >> 1] + gamma(k, s), from[(s + S) >> 1] + gamma(k, s + S), a.exact);
        const R top = *std::max_element(to, to + S);
        for (std::size_t s = 0; s < S; ++s) to[s] -= top;
        removed += top;
    }
    const R* last = a.alpha + a.steps * S;
    if (!a.posterior) return removed + (a.terminated ? last[0] : *std::max_element(last, last + S));

    R beta[max_states], before[max_states];
    std::fill(beta, beta + S, R(a.terminated ? impossible : 0));
    beta[0] = 0;
    for (std::size_t k = a.steps; k-- > 0;) {
        const R* from = a.alpha + k * S;
        R zero = R(impossible), one = R(impossible), top = R(impossible);
        std::fill(before, before + S, R(impossible));
        for (std::size_t w = 0; w < 2 * S; ++w) {
            const R onward = gamma(k, w) + beta[w & (S - 1)];
            before[w >> 1] = (w & 1) ? max_star(before[w >> 1], onward, a.exact) : onward;
            R& side = t.input[w] > 0 ? zero : one;
            side = max_star(side, from[w >> 1] + onward, a.exact);
        }
        if (k < a.info_steps) a.posterior[k] = zero - one;
        for (std::size_t s = 0; s < S; ++s) top = std::max(top, before[s]);
        for (std::size_t s = 0; s < S; ++s) beta[s] = before[s] - top;
    }
    return 0;
}

template double siso_scalar(const siso_args<double>&);
template float siso_scalar(const siso_args<float>&);

}  // namespace dsp::turbo
