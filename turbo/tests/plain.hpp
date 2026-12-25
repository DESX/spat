// Plain reference for the review: own encoder tables from a shift register, a textbook
// max-log / log-MAP pass in double, and an integer max-log pass with unbounded metrics.
// Shares no code with the library.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
namespace plain {
struct code {
    int m; unsigned fb; std::vector<unsigned> par;
    int S() const { return 1 << m; }
    // state bit i-1 = register value delayed by i
    void step(int s, int u, int& next, int* p) const {
        int back = 0;
        for (int i = 1; i <= m; ++i) back ^= (fb >> i & 1) & (s >> (i - 1) & 1);
        const int a = u ^ back;
        for (std::size_t j = 0; j < par.size(); ++j) {
            int v = (par[j] & 1) & a;
            for (int i = 1; i <= m; ++i) v ^= (par[j] >> i & 1) & (s >> (i - 1) & 1);
            p[j] = v;
        }
        next = ((s << 1) | a) & (S() - 1);
    }
};
template <class R> R join(R a, R b, bool exact) {
    const R t = std::max(a, b);
    if constexpr (std::is_floating_point_v<R>) return exact ? t + std::log1p(std::exp(-std::abs(a - b))) : t;
    return t;
}
/// v[j][k]: input (j = 0) then parities. Branch metric = sum of +-v. Returns zero-minus-one.
template <class R>
void pass(const code& c, const std::vector<std::vector<R>>& v, std::size_t info, bool term, bool exact, std::vector<R>& out,
          R* best_path = nullptr) {
    const std::size_t N = v[0].size(); const int S = c.S();
    const R none = R(-1e15);
    struct br { int n, sg[4]; };
    std::vector<br> b(2 * S);
    for (int s = 0; s < S; ++s) for (int u = 0; u < 2; ++u) {
        int p[4] = {}; br& x = b[2 * s + u]; c.step(s, u, x.n, p);
        x.sg[0] = u ? -1 : 1; for (std::size_t j = 0; j < c.par.size(); ++j) x.sg[1 + j] = p[j] ? -1 : 1;
    }
    const auto g = [&](const br& x, std::size_t k) { R r = 0; for (std::size_t j = 0; j < v.size(); ++j) r += R(x.sg[j]) * v[j][k]; return r; };
    std::vector<R> A((N + 1) * S, none), B(S, term ? none : R(0)), P(S);
    A[0] = 0; if (term) B[0] = 0;
    for (std::size_t k = 0; k < N; ++k) for (int e = 0; e < 2 * S; ++e) {
        R& t = A[(k + 1) * S + b[e].n]; t = join(t, A[k * S + e / 2] + g(b[e], k), exact);
    }
    if (best_path) { *best_path = none; for (int s = 0; s < S; ++s) *best_path = std::max(*best_path, A[N * S + s] + B[s]); }
    out.assign(info, 0);
    for (std::size_t k = N; k-- > 0;) {
        R side[2] = {none, none}; std::fill(P.begin(), P.end(), none);
        for (int e = 0; e < 2 * S; ++e) {
            const R on = g(b[e], k) + B[b[e].n];
            P[e / 2] = join(P[e / 2], on, exact); side[e & 1] = join(side[e & 1], A[k * S + e / 2] + on, exact);
        }
        if (k < info) out[k] = side[0] - side[1];
        B = P;
    }
}
/// Whole decoder, rate 1/3, both terminated; x in the standard layout. Fixed iterations.
inline std::vector<std::uint8_t> decode(const code& c, const std::vector<std::uint32_t>& pi, const std::vector<float>& x, int iters,
                                        bool exact, double damp) {
    const std::size_t n = pi.size(), N = n + c.m;
    std::vector<double> sys(n), post, prior(n, 0.0);
    std::vector<std::vector<double>> a(2, std::vector<double>(N)), b = a;
    for (std::size_t k = 0; k < n; ++k) sys[k] = x[3 * k] / 2, a[1][k] = x[3 * k + 1] / 2, b[1][k] = x[3 * k + 2] / 2;
    for (int t = 0; t < c.m; ++t) {
        a[0][n + t] = x[3 * n + 2 * t] / 2, a[1][n + t] = x[3 * n + 2 * t + 1] / 2;
        b[0][n + t] = x[3 * n + 2 * c.m + 2 * t] / 2, b[1][n + t] = x[3 * n + 2 * c.m + 2 * t + 1] / 2;
    }
    std::vector<std::uint8_t> bits(n);
    for (int i = 0; i < iters; ++i) {
        for (std::size_t k = 0; k < n; ++k) a[0][k] = sys[k] + prior[k] / 2;
        pass(c, a, n, true, exact, post);
        std::vector<double> e(n);
        for (std::size_t k = 0; k < n; ++k) e[k] = damp * (post[k] - 2 * a[0][k]);
        for (std::size_t k = 0; k < n; ++k) b[0][k] = sys[pi[k]] + e[pi[k]] / 2;
        pass(c, b, n, true, exact, post);
        for (std::size_t k = 0; k < n; ++k) prior[pi[k]] = damp * (post[k] - 2 * b[0][k]), bits[pi[k]] = post[k] < 0;
    }
    return bits;
}
}  // namespace plain
