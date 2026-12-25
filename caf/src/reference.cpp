#include "reference.hpp"

#include <algorithm>
#include <cmath>

#include "dsp/aligned.hpp"

namespace dsp::caf {

namespace {
constexpr double pi = 3.14159265358979323846;
using cd = std::complex<double>;

constexpr double kaiser_beta = 7;
constexpr int kaiser_terms = 24;

/// I0(beta sqrt(s)) / I0(beta) as a polynomial in s: the power series of I0, with its
/// coefficients worked out once, so evaluation is a chain of multiply-adds.
struct kaiser_series {
    double c[kaiser_terms];
    kaiser_series() {
        double term = 1, sum = 1;
        c[0] = 1;
        for (int k = 1; k < kaiser_terms; ++k) {
            term *= (kaiser_beta / (2 * k)) * (kaiser_beta / (2 * k));
            c[k] = term, sum += term;
        }
        for (double& v : c) v /= sum;
    }
    double operator()(double s) const {
        double v = c[kaiser_terms - 1];
        for (int k = kaiser_terms - 2; k >= 0; --k) v = v * s + c[k];
        return v;
    }
};
const kaiser_series kaiser;
}  // namespace

double interp_weight(double u) {
    const double edge = u / interp_half;
    if (std::abs(edge) >= 1) return 0;
    if (u == std::floor(u)) return u == 0 ? 1 : 0;
    return std::sin(pi * u) / (pi * u) * kaiser(1 - edge * edge);
}

void interp_weights(double u, double* w, int half) {
    const double whole = std::floor(u);
    if (u == whole) {
        for (int j = -half; j <= half; ++j) w[j + half] = double(j) == u ? 1 : 0;
        return;
    }
    // sin(pi (u - j)) = (-1)^j sin(pi u), with the sign of sin(pi u) taken from whole.
    const double frac = u - whole, s = std::sin(pi * frac) / pi;
    const double base = std::fmod(whole, 2) == 0 ? s : -s;
    for (int j = -half; j <= half; ++j) {
        const double v = u - j, edge = v / half;
        w[j + half] = std::abs(edge) >= 1 ? 0 : ((j & 1) ? -base : base) / v * kaiser(1 - edge * edge);
    }
}

template <class T>
const char* reference::data::build(ring_view<T> waveform, std::size_t length, double sample_rate) {
    n = length;
    fs = sample_rate;
    ref.resize(n);
    const std::size_t m = detail::next_pow2(2 * n);
    fft = detail::fft_double(m);
    spectrum_.assign(m, cd{});
    for (std::size_t i = 0; i < n; ++i) {
        if constexpr (std::is_same_v<T, cs16>) ref[i] = cf32(waveform[i].re, waveform[i].im);
        else ref[i] = waveform[i];
        const cd r(ref[i]);
        spectrum_[i] = r;
        energy += std::norm(r);
    }
    if (!std::isfinite(energy)) return "reference has non-finite or absurdly large values";
    if (!(energy > 1e-30)) return "reference is all zero";
    fft.run(spectrum_.data(), false);

    // Time-frequency moments from r and its band-limited derivative r'. The ends of
    // the reference are left out of them: a hard edge is not differentiable, and its
    // effect is linear in the lag, not quadratic. `edge` describes that part.
    // Frequencies run over one cycle starting at the cut, normally -0.5 cycles per
    // sample. A reference whose band reaches that edge (one tuned near 0.5, say) would
    // be split between both ends of the band, so the cut moves to the emptiest part of
    // the spectrum when that is a gap and the edge is not.
    power_.resize(m);
    for (std::size_t k = 0; k < m; ++k) power_[k] = std::norm(spectrum_[k]), power_sum_ += power_[k];
    {
        const std::size_t width = std::max<std::size_t>(1, m / 64), stride = std::max<std::size_t>(1, m / 1024);
        const auto around = [&](std::size_t k) {  // power within width / 2 of bin k
            double sum = 0;
            for (std::size_t j = 0; j < width; ++j) sum += power_[(k + m - width / 2 + j) & (m - 1)];
            return sum;
        };
        std::size_t best = m / 2;
        double lowest = around(best);
        const double at_edge = lowest;
        for (std::size_t k = 0; k < m; k += stride)
            if (const double p = around(k); p < lowest) lowest = p, best = k;
        // A gap: under 2 % of the average there, and the edge clearly above it.
        const double average = power_sum_ * double(width) / double(m);
        cut_ = lowest < 0.02 * average && at_edge > 4 * lowest + 1e-9 * power_sum_ ? best : m / 2;
    }
    const double first = double(cut_) / double(m) - 1;  // lowest frequency, cycles per sample
    const auto signed_freq = [m, first](std::size_t k) {
        const double f = double(k) / double(m) - first;
        return f - std::floor(f) + first;
    };
    std::vector<cd> deriv(m);
    for (std::size_t k = 0; k < m; ++k)
        deriv[k] = spectrum_[k] * cd(0, signed_freq(k) / double(m));  // cycles per sample
    fft.run(deriv.data(), true);
    slope.resize(n);
    for (std::size_t i = 0; i < n; ++i) slope[i] = cf32(deriv[i] * (2 * pi));
    const std::size_t trim = std::max<std::size_t>(4, n / 32);
    double e = 0, f1 = 0, f2 = 0, t1 = 0, t2 = 0, tf = 0;
    for (std::size_t i = trim; i < n - trim; ++i) {
        const cd r(ref[i]);
        const double p = std::norm(r), t = double(i), f = std::imag(std::conj(r) * deriv[i]);
        e += p, f1 += f, f2 += std::norm(deriv[i]);
        t1 += t * p, t2 += t * t * p, tf += t * f;
    }
    if (e > 0) f1 /= e, f2 /= e, t1 /= e, t2 /= e, tf /= e;
    freq_mean = f1;
    bw_rms = std::sqrt(std::max(f2 - f1 * f1, 1e-18));
    dur_rms = std::sqrt(std::max(t2 - t1 * t1, 1.0));
    coupling = std::clamp((tf - t1 * f1) / (dur_rms * bw_rms), -0.99999, 0.99999);
    for (std::size_t i = 0; i < 4; ++i)
        edge += double(std::norm(ref[i]) + std::norm(ref[n - 1 - i])) / (8 * energy);

    // Half-power point of the autocorrelation main lobe. For a flat spectrum of
    // width B it is 0.443 / B, which defines the resolution cell 1 / B.
    double lo = 0, hi = 0.1;
    while (hi < double(n) && autocorr2(hi) > 0.5) lo = hi, hi *= 1.2;
    for (int i = 0; i < 12; ++i) {
        const double mid = 0.5 * (lo + hi);
        (autocorr2(mid) > 0.5 ? lo : hi) = mid;
    }
    time_res = 0.5 * (lo + hi) / 0.443;

    // The zero padding to m >= 2 n makes this the linear autocorrelation.
    const std::size_t lags = std::min<std::size_t>({64, std::max<std::size_t>(1, n / 4),
                                                    std::size_t(std::ceil(3 * time_res)) + 1});
    for (std::size_t k = 0; k < m; ++k) deriv[k] = power_[k];
    fft.run(deriv.data(), true);
    autocorr.resize(lags);
    for (std::size_t l = 0; l < lags; ++l) autocorr[l] = deriv[l] / power_sum_;

    ridge_step = std::max<std::ptrdiff_t>(2, std::ptrdiff_t(std::ceil(2 * time_res)));
    for (int k = 0; k < 4; ++k) ridge_expected[k] = autocorr2(double((k + 1) * ridge_step));

    // Power kept when a peak half way between integer lags is interpolated.
    cd kept = 0;
    for (std::size_t k = 0; k < m; k += std::max<std::size_t>(1, m / 4096)) {
        cd h = 0;
        const double f = signed_freq(k) - freq_mean;
        for (int j = -interp_half; j <= interp_half; ++j)
            h += interp_weight(0.5 - j) * std::polar(1.0, 2 * pi * f * (j - 0.5));
        kept += power_[k] * h;
    }
    double used = 0;
    for (std::size_t k = 0; k < m; k += std::max<std::size_t>(1, m / 4096)) used += power_[k];
    critically_sampled = std::norm(kept / used) < 0.998;
    return nullptr;
}
template const char* reference::data::build(ring_view<cs16>, std::size_t, double);
template const char* reference::data::build(ring_view<cf32>, std::size_t, double);

double reference::data::autocorr2(double lag) const {
    const std::size_t m = power_.size();
    const cd step = std::polar(1.0, 2 * pi * lag / double(m));
    cd w = std::polar(1.0, 2 * pi * (double(cut_) / double(m) - 1) * lag), sum = 0;
    for (std::size_t i = 0; i < m; ++i) {  // from the lowest frequency up
        sum += power_[(i + cut_) & (m - 1)] * w;
        w = cd(w.real() * step.real() - w.imag() * step.imag(),
               w.real() * step.imag() + w.imag() * step.real());
    }
    return std::norm(sum) / (power_sum_ * power_sum_);
}

void reference::data::delayed(double frac, cd* x, cf32* out) const {
    if (frac == 0) {
        std::copy(ref.begin(), ref.end(), out);
        return;
    }
    const std::size_t m = spectrum_.size();
    for (std::size_t k = 0; k < m; ++k) {
        const double f = k < m / 2 ? double(k) : double(k) - double(m);
        x[k] = spectrum_[k] * std::polar(1.0 / double(m), -2 * pi * f * frac / double(m));
    }
    fft.run(x, true);
    for (std::size_t i = 0; i < n; ++i) out[i] = cf32(x[i]);
}

std::size_t reference::data::bytes() const {
    return bytes_of(ref) + bytes_of(slope) + bytes_of(spectrum_) + bytes_of(power_) + bytes_of(autocorr) + fft.size() / 2 * sizeof(cd);
}

namespace {
template <class T>
expected<std::shared_ptr<const reference::data>> make(ring_view<T> w, const reference_config& c) {
    const std::size_t n = c.integration_length ? c.integration_length : w.size();
    if (n > w.size()) return {status::insufficient_input, "integration_length exceeds the waveform"};
    if (n < 64) return {status::insufficient_input, "at least 64 reference samples are required"};
    if (!(c.sample_rate_hz > 0) || !std::isfinite(c.sample_rate_hz))
        return {status::invalid_argument, "sample_rate_hz"};
    if (n > (std::size_t{1} << 28) || n * 8 + detail::next_pow2(2 * n) * 48 > c.limit.max_bytes)
        return {status::memory_limit, "reference"};
    if constexpr (std::is_same_v<T, cf32>)
        for (std::size_t i = 0; i < n; ++i)
            if (!std::isfinite(w[i].real()) || !std::isfinite(w[i].imag()))
                return {status::non_finite_input, "waveform"};
    auto d = std::make_shared<reference::data>();
    if (const char* why = d->build(w, n, c.sample_rate_hz)) return {status::invalid_argument, why};
    return std::shared_ptr<const reference::data>(std::move(d));
}
}  // namespace

expected<reference> reference::prepare(ring_view<cs16> w, const reference_config& c) {
    auto d = make(w, c);
    if (!d) return {d.code(), d.message()};
    reference r;
    r.data_ = *d;
    return r;
}
expected<reference> reference::prepare(ring_view<cf32> w, const reference_config& c) {
    auto d = make(w, c);
    if (!d) return {d.code(), d.message()};
    reference r;
    r.data_ = *d;
    return r;
}
std::size_t reference::integration_length() const { return data_->n; }
double reference::sample_rate_hz() const { return data_->fs; }
double reference::time_resolution_samples() const { return data_->time_res; }
double reference::freq_resolution_hz() const { return data_->fs / double(data_->n); }

}  // namespace dsp::caf
