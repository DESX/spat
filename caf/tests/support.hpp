// Waveforms, channel model and a deliberately simple brute-force search in double
// precision. Nothing here uses library internals: waveforms are evaluated
// analytically at fractional times, so the library's interpolation is checked
// against an independent model.
#pragma once

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <functional>
#include <random>
#include <vector>

#include "dsp/views.hpp"

namespace testing {

using cd = std::complex<double>;
constexpr double pi = 3.14159265358979323846;

using waveform = std::function<cd(double)>;  // unit-scale value at time t in samples

/// Random four-phase symbols with a smooth pulse, `sps` samples per symbol. The
/// first and last two symbols are empty so that the waveform fades in and out.
inline waveform shaped_symbols(std::size_t n, double sps, unsigned seed) {
    std::mt19937 rng(seed);
    const std::size_t count = std::size_t(double(n) / sps) + 1;
    std::vector<cd> sym(count);
    for (cd& s : sym) s = std::polar(1.0, pi / 4 + pi / 2 * double(rng() % 4));
    return [=](double t) -> cd {
        const double u = t / sps;
        cd sum = 0;
        for (long k = long(std::floor(u)) - 4; k <= long(std::floor(u)) + 5; ++k) {
            if (k < 2 || k >= long(count) - 3) continue;
            const double z = u - double(k) - 0.5;
            sum += sym[std::size_t(k)] * std::exp(-2.2 * z * z);
        }
        return sum;
    };
}

/// Independent random samples, one per sample period, with sinc interpolation:
/// occupies the full sampled bandwidth.
inline waveform full_band(std::size_t n, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<double> g;
    std::vector<cd> v(n);
    for (cd& s : v) {
        const double re = g(rng);  // apart: argument order is unspecified
        s = cd(re, g(rng)) * 0.6;
    }
    return [=](double t) -> cd {
        const double nearest = std::round(t);
        if (std::abs(t - nearest) < 1e-9)
            return nearest >= 0 && nearest < double(n) ? v[std::size_t(nearest)] : cd(0);
        const double s = std::sin(pi * (t - std::floor(t))) / pi;
        const long base = long(std::floor(t));
        cd sum = 0;
        for (long k = 0; k < long(n); ++k)
            sum += v[std::size_t(k)] * (((base - k) & 1) ? -s : s) / (t - double(k));
        return sum;
    };
}

/// Linear frequency sweep over `band` cycles per sample.
inline waveform sweep(std::size_t n, double band) {
    return [=](double t) -> cd {
        if (t < 0 || t > double(n) - 1) return 0;
        const double c = t - double(n) / 2;
        return std::polar(1.0, pi * band / double(n) * c * c);
    };
}

inline std::int16_t quantise(double v) {
    return std::int16_t(std::lrint(std::clamp(v, -32768.0, 32767.0)));
}

inline std::vector<dsp::cs16> sample_reference(const waveform& w, std::size_t n, double scale) {
    std::vector<dsp::cs16> out(n);
    for (std::size_t i = 0; i < n; ++i) {
        const cd v = w(double(i)) * scale;
        out[i] = {quantise(v.real()), quantise(v.imag())};
    }
    return out;
}

struct scene {
    std::size_t size = 0;
    double amplitude = 0;   // peak scale of the waveform in the capture
    double noise_rms = 0;   // total complex noise rms
    double tau = 0;         // samples
    double freq = 0;        // cycles per sample
    double phase = 0;       // set by capture()
    /// If not empty, the noise is white noise through these taps (unit energy), so its
    /// total power is unchanged and it is confined to their band.
    std::vector<double> colour;
};

inline std::vector<dsp::cs16> capture(const waveform& w, std::size_t n, scene& s,
                                      std::mt19937& rng) {
    std::normal_distribution<double> g(0, s.noise_rms / std::sqrt(2.0));
    s.phase = double(rng() % 6283) / 1000;
    std::vector<dsp::cs16> out(s.size);
    std::vector<cd> white;
    if (!s.colour.empty()) {
        white.resize(s.size + s.colour.size());
        for (cd& u : white) {
            const double re = g(rng);  // apart: argument order is unspecified
            u = cd(re, g(rng));
        }
    }
    for (std::size_t i = 0; i < s.size; ++i) {
        const double t = double(i) - s.tau;
        cd v;
        if (s.colour.empty()) {
            const double re = g(rng);
            v = cd(re, g(rng));
        } else {
            for (std::size_t j = 0; j < s.colour.size(); ++j) v += white[i + j] * s.colour[j];
        }
        if (s.amplitude > 0 && t > -8 && t < double(n) + 8)
            v += s.amplitude * w(t) * std::polar(1.0, s.phase + 2 * pi * s.freq * t);
        out[i] = {quantise(v.real()), quantise(v.imag())};
    }
    return out;
}

inline double waveform_energy(const waveform& w, std::size_t n) {
    double e = 0;
    for (std::size_t i = 0; i < n; ++i) e += std::norm(w(double(i)));
    return e;
}

/// Gaussian low-pass taps of unit energy, about `width` samples wide.
inline std::vector<double> lowpass(double width) {
    std::vector<double> h;
    const int half = int(std::ceil(4 * width));
    double e = 0;
    for (int i = -half; i <= half; ++i) {
        const double z = i / width;
        h.push_back(std::exp(-2.2 * z * z)), e += h.back() * h.back();
    }
    for (double& v : h) v /= std::sqrt(e);
    return h;
}

/// Noise power in a matched-filter cell over the input noise power, for white noise
/// through `taps`: the sum over lags of the taps' autocorrelation times the
/// reference's, over the reference's energy. 1 for white noise.
inline double cell_gain(const std::vector<double>& taps, const waveform& w, std::size_t n) {
    if (taps.empty()) return 1;
    std::vector<cd> r(n);
    double energy = 0;
    for (std::size_t i = 0; i < n; ++i) r[i] = w(double(i)), energy += std::norm(r[i]);
    const long m = long(taps.size());
    double sum = 0;
    for (long l = -(m - 1); l < m; ++l) {
        double ac = 0;
        for (long i = 0; i < m; ++i)
            if (i + l >= 0 && i + l < m) ac += taps[std::size_t(i)] * taps[std::size_t(i + l)];
        cd rr = 0;
        for (long i = std::max(0L, -l); i < long(n) && i + l < long(n); ++i)
            rr += r[std::size_t(i)] * std::conj(r[std::size_t(i + l)]);
        sum += ac * rr.real();
    }
    return sum / energy;
}

/// Amplitude that puts the matched-filter output `snr_db` above the noise.
inline double amplitude_for(const waveform& w, std::size_t n, double snr_db, double noise_rms) {
    return noise_rms * std::sqrt(std::pow(10.0, snr_db / 10) / waveform_energy(w, n));
}

struct brute_result {
    double tau = 0, freq = 0, power = 0;  // power against a unit-energy reference
};

/// Evaluate every cell of a fine grid, then polish the best cell of each of the eight
/// best time steps (ridges have local maxima).
/// Frequencies in cycles per sample; spans are full widths.
inline brute_result brute_force(const waveform& w, std::size_t n, const std::vector<dsp::cs16>& x,
                                double tc, double tspan, double tstep, double fc, double fspan,
                                double fstep) {
    const auto shifted = [&](double frac) {
        std::vector<cd> r(n + 1);  // one extra: a fractional delay pushes past the end
        double e = 0;
        for (std::size_t i = 0; i <= n; ++i) r[i] = std::conj(w(double(i) - frac)), e += std::norm(r[i]);
        for (cd& v : r) v /= std::sqrt(e);
        return r;
    };
    const auto cell = [&](const std::vector<cd>& r, long d, double f) {
        cd sum = 0, t = 1;
        const cd inc = std::polar(1.0, -2 * pi * f);
        for (std::size_t i = 0; i <= n; ++i) {
            const long at = d + long(i);
            if (at >= 0 && at < long(x.size())) {
                const cd v(x[std::size_t(at)].re, x[std::size_t(at)].im);
                const cd p(v.real() * r[i].real() - v.imag() * r[i].imag(),
                           v.real() * r[i].imag() + v.imag() * r[i].real());
                sum += cd(p.real() * t.real() - p.imag() * t.imag(),
                          p.real() * t.imag() + p.imag() * t.real());
            }
            t = cd(t.real() * inc.real() - t.imag() * inc.imag(),
                   t.real() * inc.imag() + t.imag() * inc.real());
        }
        return std::norm(sum);
    };
    const int per = std::max(1, int(std::lround(1 / tstep)));
    const long hop = std::max(1L, long(std::floor(tstep)));
    std::vector<std::vector<cd>> refs;
    for (int k = 0; k < per; ++k) refs.push_back(shifted(double(k) / per));
    struct entry { double tau, freq, power; };
    std::vector<entry> best;  // per time step
    for (long d = long(std::ceil(tc - tspan / 2)); double(d) <= tc + tspan / 2; d += hop)
        for (int k = 0; k < per; ++k) {
            entry top{0, 0, -1};
            for (double f = fc - fspan / 2; f <= fc + fspan / 2 + 1e-12; f += fstep) {
                const entry e{double(d) + double(k) / per, f, cell(refs[std::size_t(k)], d, f)};
                if (e.power > top.power) top = e;
            }
            best.push_back(top);
        }
    std::sort(best.begin(), best.end(), [](const entry& a, const entry& b) { return a.power > b.power; });
    best.resize(std::min<std::size_t>(best.size(), 8));
    entry top{0, 0, -1};
    for (entry p : best) {
        double ht = tstep / 2, hf = fstep / 2;
        while (hf * double(n) > 3e-3) {  // pattern search
            entry q = p;
            for (int i = -1; i <= 1; ++i) {
                const double tau = p.tau + i * ht, whole = std::floor(tau);
                const std::vector<cd> r = shifted(tau - whole);
                for (int j = -1; j <= 1; ++j) {
                    const entry e{tau, p.freq + j * hf, cell(r, long(whole), p.freq + j * hf)};
                    if (e.power > q.power) q = e;
                }
            }
            if (q.power <= p.power) ht /= 2, hf /= 2;
            p = q;
        }
        if (p.power > top.power) top = p;
    }
    return {top.tau, top.freq, top.power};
}

}  // namespace testing
