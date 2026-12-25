// A small GPS L1 C/A receiver on spat's blocks: dsp::caf finds the satellites,
// dsp::despread tracks code and carrier, and the rest (bit and frame sync, the
// navigation message, pseudoranges, the fix) is plain code on top.
//
// Samples are complex int16 at 2.046 Msps (two per chip) in a circular buffer; every
// channel reads it in place through ring views.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <vector>

#include "dsp/caf.hpp"
#include "dsp/despread.hpp"
#include "gps.hpp"

namespace gps::rx {

constexpr std::size_t samples_per_chip = 2;
constexpr std::size_t samples_per_code = samples_per_chip * code_length;  // 2046: one symbol, 1 ms
constexpr std::size_t symbols_per_call = 20;                              // one nav bit

/// Who closes the code loop.
enum class code_loop {
    /// The receiver, between despreader calls, on a coherent early-late discriminator
    /// (the despreader's timing loop off). Default.
    coherent,
    /// The despreader's own first-order loop on (|L| - |E|) / (|L| + |E|), with carrier
    /// aiding added between calls. Noise compresses that discriminator: at 39 dB-Hz its
    /// estimate stays near half the true offset, never reaches the 0.6 samples that move
    /// the pointer, and a satellite whose code drifts slowly is lost (README.md).
    despreader,
};

struct settings {
    double sample_rate = 2.046e6;
    // Acquisition
    double doppler_span_hz = 14000;  // full width: satellite Doppler plus crystal error
    std::size_t coherent_ms = 8;
    double threshold_db = 14;  // 32 PRNs x ~1e6 cells: about 1e-5 false alarms per search
    std::size_t start_sample = 204600;  // skip the first 0.1 s (a USB receiver's first samples can be junk)
    // Tracking, bandwidths times the 1 ms symbol period
    double pull_in_seconds = 0.5;
    double wide_carrier = 0.05, wide_timing = 0.01;     // 50 Hz PLL, 10 Hz DLL while pulling in
    double narrow_carrier = 0.015, narrow_timing = 0.002;  // then 15 Hz and 2 Hz
    code_loop code = code_loop::coherent;
    int max_channels = 12;
    bool troposphere = false;  // correct a simple tropospheric delay in the fix
    bool verbose = true;
};

/// Correlation, normalised to 1 at the peak, of the received samples with a PRN's
/// replica at a code offset of u samples. Each sample integrates the chip waveform over
/// its own duration and the replica holds each chip for two samples, so the sum over
/// samples is linear between whole-sample offsets, where it takes the code's own
/// periodic autocorrelation rho_m (m chips apart): rho_m at 2m samples, the mean of
/// rho_m and rho_m+1 at 2m + 1. For a random code that is the triangle 1 - |u| / 2;
/// the C/A codes have rho_1 = -1, -65 or +63 / 1023 depending on the PRN, which moves
/// the early, prompt and late values by up to 6 % and the code phase by metres.
class code_shape {
public:
    code_shape() = default;
    explicit code_shape(int prn) {
        const auto code = ca_code(prn);
        double rho[5];
        for (int m = 0; m < 5; ++m) {
            int sum = 0;
            for (int i = 0; i < code_length; ++i) sum += (code[std::size_t(i)] ^ code[std::size_t((i + m) % code_length)]) ? -1 : 1;
            rho[m] = double(sum) / code_length;
        }
        for (int j = 0; j < 8; ++j) at_[j] = j % 2 == 0 ? rho[j / 2] : (rho[j / 2] + rho[j / 2 + 1]) / 2;
    }
    double operator()(double u) const {
        u = std::abs(u);
        if (u >= 7) return 0;
        const int j = int(u);
        const double f = u - j;
        return at_[j] * (1 - f) + at_[j + 1] * f;
    }
    double rho1() const { return 2 * at_[1] - 1; }

private:
    double at_[8] = {1, 0.5, 0, 0, 0, 0, 0, 0};  // the triangle until a PRN is given
};

struct acquisition {
    int prn = 0;
    bool found = false;
    double delay = 0;  // absolute sample of a code epoch (replica start)
    double freq_hz = 0, snr_db = 0, delay_sigma = 0, freq_sigma = 0, phase = 0;
    double search_us = 0;
    int window = 0;  // which of the two windows found it
    bool verified = true;  // false: a weak detection that did not show again
};

/// One record per tracking call: where the next code epoch starts.
struct epoch_record {
    std::int64_t epoch = 0;  // code periods since tracking began
    double position = 0;     // absolute sample at which that code period starts
    double doppler = 0;      // Hz
    double offset = 0;       // tracked code offset from the sample pointer, samples
};

struct second_stats {
    double cn0 = 0, lock = 0, doppler = 0, offset_gain2 = 0;
    bool valid = false;
};

class channel {
public:
    channel(int prn, const settings& s, const acquisition& a) : prn_(prn), s_(s), shape_(prn) {
        const auto bits = ca_code(prn);
        std::vector<dsp::cf32> chips(code_length);
        for (int i = 0; i < code_length; ++i) chips[std::size_t(i)] = bits[std::size_t(i)] ? -1.f : 1.f;
        // (|L| - |E|) / (|L| + |E|) = x (1 - rho_1) / (1 + rho_1) for this code (code_shape);
        // with timing_error_scale 0 the despreader derives that gain from the chips.
        const double scale = 0;
        const bool own = s.code == code_loop::despreader;
        wide_ = make_plan(chips, s.wide_carrier, own ? s.wide_timing : 0, scale);
        narrow_ = make_plan(chips, s.narrow_carrier, own ? s.narrow_timing : 0, scale);
        // A workspace belongs to the plan that made it.
        ws_wide_ = std::make_unique<dsp::despread::workspace>(std::move(*wide_->make_workspace()));
        ws_narrow_ = std::make_unique<dsp::despread::workspace>(std::move(*narrow_->make_workspace()));
        const std::int64_t whole = std::int64_t(std::floor(a.delay + 0.5));
        pointer_ = whole;
        st_.delay = a.delay - double(whole);
        st_.frequency = 2 * pi * a.freq_hz / s.sample_rate;
        st_.phase = a.phase;
        start_ = pointer_;
    }

    int prn() const { return prn_; }
    bool lost() const { return lost_; }
    double lost_at() const { return lost_at_; }
    std::int64_t pointer() const { return pointer_; }
    double track_us() const { return track_us_; }
    std::size_t symbols() const { return prompts_.size(); }
    const std::vector<second_stats>& seconds() const { return seconds_; }
    bool has_ephemeris() const { return have_eph_; }
    const ephemeris& eph() const { return eph_; }
    bool anchored() const { return anchored_; }
    int bit_edge() const { return edge_; }
    std::size_t parity_failures() const { return parity_failures_; }
    std::size_t subframes() const { return subframes_; }
    /// Decoded bits after frame sync: satellite time of the bit start, D (0 or 1).
    const std::vector<std::pair<double, int>>& decoded_bits() const { return decoded_; }
    double synced_at() const { return synced_at_; }
    double ephemeris_at() const { return eph_at_; }

    /// Tracks as far as the samples allow. `view` holds absolute samples from `first`.
    void advance(const dsp::ring_view<dsp::cs16>& view, std::int64_t first) {
        namespace ds = dsp::despread;
        const std::int64_t end = first + std::int64_t(view.size());
        while (!lost_ && pointer_ + std::int64_t(symbols_per_call * samples_per_code) + 64 <= end) {
            const bool pulling = double(prompts_.size()) < s_.pull_in_seconds * 1000;
            const ds::plan& p = pulling ? *wide_ : *narrow_;
            const double bt = pulling ? s_.wide_timing : s_.narrow_timing;
            cf32 out[symbols_per_call], lags[3 * symbols_per_call];
            ds::adjustment moves[symbols_per_call];
            ds::outputs o;
            o.symbols = {out, symbols_per_call};
            o.lag_values = {lags, 3 * symbols_per_call};
            o.adjustments = {moves, symbols_per_call};
            const std::int64_t before = pointer_;
            ds::state in = st_;
            in.symbol = 0;
            in.sample = pointer_ - first;
            const auto r = p.run(view, in, o, {}, pulling ? *ws_wide_ : *ws_narrow_);
            track_us_ += r.stats.execute_us;
            if (r.code != dsp::status::ok || r.symbols != symbols_per_call) {
                std::printf("PRN %2d: despread stopped: %s %s\n", prn_, dsp::to_string(r.code), r.message);
                lost_ = true;
                return;
            }
            st_ = r.final;
            pointer_ = first + st_.sample;
            for (auto v : out) prompts_.push_back(v);
            // Keep early and late, and each symbol's sample pointer, for the code phase fit.
            std::int64_t at = before;
            std::size_t m = 0;
            for (std::size_t k = 0; k < symbols_per_call; ++k) {
                pointer_hist_.push_back(at);
                early_.push_back(lags[3 * k]), late_.push_back(lags[3 * k + 2]);
                at += std::int64_t(samples_per_code);
                if (m < std::min(r.adjustments, symbols_per_call) && moves[m].symbol == k) at += moves[m++].samples;
            }
            phase_lock_sum_ += r.phase_lock;

            // Carrier aiding of the code: a front end's tuner and sampler share one
            // crystal, so the code period in samples follows from the carrier Doppler.
            const double doppler = st_.frequency * s_.sample_rate / (2 * pi);
            const double drift = -double(samples_per_code) * doppler / (f_l1 + doppler);  // samples per symbol
            for (std::size_t k = 0; k < symbols_per_call; ++k)
                period_sum_.push_back(period_sum_.back() + double(samples_per_code) + drift);
            const double n = double(symbols_per_call);
            double offset = 0;  // code offset at the next symbol, samples
            if (s_.code == code_loop::coherent) {
                // Code loop, once per call: the code offset over the call (with the drift
                // the carrier predicts) against the coherent discriminator
                //   Re(late - early) * sign = A (R(1 - x) - R(1 + x)) = A (1 - rho_1) x,
                // A from |Re prompt| = A R(x). First order, bandwidth B, carrier aided.
                double sum_p = 0, sum_r = 0, sum_y = 0;
                for (std::size_t k = 0; k < symbols_per_call; ++k) {
                    const double x = in.delay + drift * (double(k) + 0.5);  // mean over the symbol
                    const double sign = out[k].real() < 0 ? -1 : 1;
                    sum_p += std::abs(out[k].real()), sum_r += shape_(x);
                    sum_y += (double(lags[3 * k + 2].real()) - lags[3 * k].real()) * sign;
                }
                const double amp = sum_p / sum_r;
                amplitude_ = amplitude_ > 0 ? amplitude_ + 0.1 * (amp - amplitude_) : amp;
                const double seen = std::clamp(sum_y / n / (amplitude_ * (1 - shape_.rho1())), -1.0, 1.0);
                const double b = bt / 1e-3 * n * 1e-3, g = 4 * b / (1 + 2 * b);  // per call
                offset = in.delay + drift * n + g * (seen - (in.delay + drift * n / 2));
                // Whole-sample moves of the pointer, with a little hysteresis.
                if (offset > 0.55) pointer_ += 1, offset -= 1;
                if (offset < -0.55) pointer_ -= 1, offset += 1;
                st_.delay = offset;
            } else {
                // The despreader's timing loop is first order; adding the predicted drift
                // between calls leaves it only the residual to follow. Steady-state error
                // of that arrangement at the next symbol: r/g - r N / (1 - (1 - g)^N).
                st_.delay += drift * n;
                const double g = 4 * bt / (1 + 2 * bt);
                offset = st_.delay + drift / g - drift * n / (1 - std::pow(1 - g, n));
            }
            epoch_record e;
            e.epoch = std::int64_t(prompts_.size());
            e.offset = offset;
            e.position = double(pointer_) + e.offset - 0.5;  // the sample convention: see simulate.hpp
            e.doppler = doppler;
            records_.push_back(e);
            offset_gain2_sum_ += shape_(e.offset) * shape_(e.offset);
            ++calls_in_second_;

            if (prompts_.size() % 1000 == 0) end_of_second();
            if (!lost_) navigation();
        }
    }

    enum class estimator {
        coherent,    ///< least-squares fit of the code phase to early, prompt and late (default)
        loop,        ///< the code loop's own estimate (see code_loop)
    };

    /// Satellite time of transmission of the signal at absolute sample n.
    std::optional<double> transmit_time(double n, estimator how = estimator::coherent) const {
        if (!anchored_ || records_.empty()) return {};
        if (lost_ && n > lost_at_sample_) return {};
        // The symbol whose samples contain n.
        auto it = std::upper_bound(pointer_hist_.begin(), pointer_hist_.end(), std::int64_t(std::floor(n)));
        if (it == pointer_hist_.begin()) return {};
        const std::size_t kc = std::size_t(it - pointer_hist_.begin()) - 1;
        if (kc + 1 >= pointer_hist_.size()) return {};
        double epoch_at = 0, period = 0;  // where symbol kc's code period starts, its length
        if (how == estimator::loop) {
            auto r = std::upper_bound(records_.begin(), records_.end(), std::int64_t(kc),
                                      [](std::int64_t v, const epoch_record& e) { return v < e.epoch; });
            if (r == records_.begin()) return {};
            --r;  // the last record at or before symbol kc
            const double steps = period_sum_[kc] - period_sum_[std::size_t(r->epoch)];
            epoch_at = r->position + steps;
            period = period_sum_[kc + 1] - period_sum_[kc];
        } else {
            const auto fit = code_phase(kc);
            if (!fit) return {};
            epoch_at = *fit;
            period = period_sum_[kc + 1] - period_sum_[kc];
        }
        const double t = anchor_tau_ + double(std::int64_t(kc) - anchor_epoch_) * 1e-3 + (n - epoch_at) / period * 1e-3;
        return std::fmod(t + week_seconds, week_seconds);
    }

    /// Mean code offset over symbol k if symbol kc's code period starts at ec: the code
    /// slips by (period - 2046) samples within a symbol, so the correlation sees the
    /// offset half way through it.
    double offset(double ec, std::size_t k, std::size_t kc) const {
        const double period = period_sum_[k + 1] - period_sum_[k];
        return ec + (period_sum_[k] - period_sum_[kc]) - double(pointer_hist_[k]) + 0.5 +
               (period - double(samples_per_code)) / 2;
    }

    /// Start of symbol kc's code period (absolute samples) from the 1000 symbols around
    /// it. With x_k the code offset from symbol k's pointer, the despreader's lags see
    ///   Re(late - early) * sign = A (R(1 - x_k) - R(1 + x_k)),  |Re prompt| = A R(x_k)
    /// (R: code_shape), and x_k follows from one unknown, the epoch of symbol kc, and
    /// the carrier-aided code period. A coherent fit has no bias from noise in |E| and |L|.
    std::optional<double> code_phase(std::size_t kc, std::size_t window = 1000) const {
        if (kc < window / 2 || kc + window / 2 > prompts_.size()) return {};
        const std::size_t a = kc - window / 2, b = kc + window / 2;
        const auto it = std::upper_bound(records_.begin(), records_.end(), std::int64_t(kc),
                                         [](std::int64_t v, const epoch_record& e) { return v < e.epoch; });
        if (it == records_.begin()) return {};
        const auto& near = *(it - 1);
        // The despreader's estimate as the starting point.
        double ec = near.position + (period_sum_[kc] - period_sum_[std::size_t(near.epoch)]);
        const auto discriminator = [&](double x) { return shape_(1 - x) - shape_(1 + x); };
        for (int iter = 0; iter < 6; ++iter) {
            double sum_p = 0, sum_r = 0;
            for (std::size_t k = a; k < b; ++k) {
                const double x = offset(ec, k, kc);
                sum_p += std::abs(prompts_[k].real()), sum_r += shape_(x);
            }
            const double amp = sum_p / sum_r;
            double num = 0, den = 0;
            for (std::size_t k = a; k < b; ++k) {
                const double x = offset(ec, k, kc);
                const double sign = prompts_[k].real() < 0 ? -1 : 1;
                const double y = (double(late_[k].real()) - early_[k].real()) * sign;
                const double slope = (discriminator(x + 1e-4) - discriminator(x - 1e-4)) / 2e-4;
                num += slope * (y - amp * discriminator(x)), den += amp * slope * slope;
            }
            if (den <= 0) return {};
            const double step = num / den;
            ec += std::clamp(step, -0.5, 0.5);
            if (std::abs(step) < 1e-6) break;
        }
        return ec;
    }

    /// After the run: each second's prompt gain from the fitted code offsets (the
    /// despreader's own delay is compressed toward zero at low C/N0, see README.md).
    void finish() {
        for (std::size_t i = 0; i < seconds_.size(); ++i) {
            const std::size_t first = i * 1000, kc = first + 500;
            const auto ec = code_phase(kc);
            if (!ec) continue;
            double sum = 0;
            for (std::size_t k = first; k < first + 1000; ++k) sum += shape_(offset(*ec, k, kc)) * shape_(offset(*ec, k, kc));
            seconds_[i].offset_gain2 = sum / 1000;
        }
    }

    /// C/N0 over the second that contains absolute sample n, and the prompt gain.
    const second_stats* stats_at(double n) const {
        const double k = std::floor((n - double(start_)) / s_.sample_rate);
        if (k < 0 || k >= double(seconds_.size())) return nullptr;
        return seconds_[std::size_t(k)].valid ? &seconds_[std::size_t(k)] : nullptr;
    }

private:
    using cf32 = dsp::cf32;

    static std::optional<dsp::despread::plan> make_plan(const std::vector<cf32>& chips, double carrier, double timing, double scale) {
        namespace ds = dsp::despread;
        static const ds::region regions[] = {{ds::region::kind::data, symbols_per_call}};
        ds::config c;
        c.chips = chips;
        c.sequence_count = 1, c.chips_per_symbol = code_length, c.samples_per_chip = samples_per_chip;
        c.regions = {regions, 1};
        c.mod = ds::modulation::bpsk;
        c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3;
        c.early_lag = -1, c.late_lag = 1;
        c.carrier_bandwidth = carrier, c.timing_bandwidth = timing;
        c.timing_error_scale = scale;  // 0: from the chips, (1 + rho_1) / (1 - rho_1) here
        // The coherent detector keeps its gain on weak satellites, where the noncoherent
        // one is compressed by noise; one symbol's error is then noisy, so a wide clamp.
        c.detector = ds::timing_detector::coherent, c.timing_error_clamp = 5;
        auto p = ds::plan::prepare(c);
        if (!p) {
            std::printf("despread plan: %s\n", p.message());
            return {};
        }
        return std::move(*p);
    }

    void end_of_second() {
        // C/N0 from the last 1000 prompts. The data sits on the real axis; the signal
        // amplitude is the mean of |I|, and the noise comes from differences of adjacent
        // symbols, so slow changes of the amplitude (the code offset moving within a
        // sample, the carrier loop's jitter) do not count as noise.
        const std::size_t n = 1000, from = prompts_.size() - n;
        double sum = 0, d2 = 0, i2 = 0, q2 = 0;
        for (std::size_t k = from; k < prompts_.size(); ++k) {
            const double a = std::abs(prompts_[k].real());
            sum += a;
            if (k > from) {
                const double di = a - std::abs(prompts_[k - 1].real()), dq = double(prompts_[k].imag()) - prompts_[k - 1].imag();
                d2 += di * di + dq * dq;
            }
            i2 += double(prompts_[k].real()) * prompts_[k].real(), q2 += double(prompts_[k].imag()) * prompts_[k].imag();
        }
        const double mean = sum / double(n);
        const double noise = std::max(d2 / double(n - 1) / 2, 1e-30);  // complex noise variance per symbol
        second_stats s;
        s.cn0 = 10 * std::log10(mean * mean / noise) + 30;
        s.lock = (i2 - q2) / (i2 + q2);  // cos of twice the phase error
        s.doppler = records_.back().doppler;
        s.offset_gain2 = offset_gain2_sum_ / double(calls_in_second_);
        s.valid = true;
        offset_gain2_sum_ = 0, calls_in_second_ = 0, phase_lock_sum_ = 0;
        seconds_.push_back(s);
        if (const char* t = std::getenv("GPS_TRACE"); t && std::atoi(t) == prn_)
            std::printf("TRACE %2d %3zu s: C/N0 %5.1f lock %+.2f delay %+.3f f %+9.2f Hz pointer %lld\n", prn_,
                        seconds_.size(), s.cn0, s.lock, st_.delay, st_.frequency * s_.sample_rate / (2 * pi),
                        (long long)(pointer_ % 2046));
        // Loss of lock: two seconds in a row too weak or out of phase.
        const bool bad = s.cn0 < 25 || s.lock < 0.5;
        weak_seconds_ = bad ? weak_seconds_ + 1 : 0;
        if (weak_seconds_ >= 2 && seconds_.size() > 2) {
            lost_ = true;
            lost_at_sample_ = double(pointer_);
            lost_at_ = (double(pointer_) - double(start_)) / s_.sample_rate;
            if (s_.verbose) std::printf("PRN %2d: lost lock (C/N0 %.1f dB-Hz, lock %.2f)\n", prn_, s.cn0, s.lock);
        }
    }

    /// Bit sync, bits, frame sync and subframes, as far as the prompts go.
    void navigation() {
        const std::size_t settle = std::size_t(s_.pull_in_seconds * 1000) + 200;
        if (edge_ < 0) {
            // Histogram of sign changes by symbol position mod 20: data bits change only
            // at their edges. Accumulated until one position clearly leads; stretches of
            // constant data (reserved words are zeros) can last seconds.
            if (prompts_.size() <= settle) return;
            for (std::size_t k = std::max(hist_upto_, settle + 1); k < prompts_.size(); ++k)
                hist_[k % 20] += (prompts_[k].real() < 0) != (prompts_[k - 1].real() < 0);
            hist_upto_ = prompts_.size();
            int best = 0, second = 0, total = 0;
            for (int k = 1; k < 20; ++k)
                if (hist_[k] > hist_[best]) best = k;
            for (int k = 0; k < 20; ++k) {
                total += hist_[k];
                if (k != best) second = std::max(second, hist_[k]);
            }
            if (hist_[best] < 10 || second * 3 > hist_[best]) {
                if (prompts_.size() > settle + 10000) {
                    if (s_.verbose) {
                        std::printf("PRN %2d: no bit sync:", prn_);
                        for (int v : hist_) std::printf(" %d", v);
                        std::printf("\n");
                    }
                    lost_ = true, lost_at_sample_ = double(pointer_);
                    lost_at_ = (double(pointer_) - double(start_)) / s_.sample_rate;
                }
                return;
            }
            edge_ = best;
            next_bit_ = std::size_t(best) + (settle / 20) * 20;
            if (s_.verbose)
                std::printf("PRN %2d: bit sync at %5.2f s, edge at symbol %d mod 20 (%d of %d changes)\n", prn_,
                            double(prompts_.size()) / 1000, best, hist_[best], total);
        }
        while (next_bit_ + 20 <= prompts_.size()) {
            double sum = 0;
            for (std::size_t k = next_bit_; k < next_bit_ + 20; ++k) sum += prompts_[k].real();
            bits_.push_back(sum < 0 ? 1 : 0);
            bit_epoch_.push_back(std::int64_t(next_bit_));
            next_bit_ += 20;
        }
        if (sync_ < 0) find_frame();
        while (sync_ >= 0 && std::size_t(sync_) + 300 * (std::size_t(done_subframes_) + 1) <= bits_.size()) {
            subframe(std::size_t(sync_) + 300 * std::size_t(done_subframes_));
            ++done_subframes_;
        }
    }

    std::uint32_t word_at(std::size_t i) const {
        std::uint32_t w = 0;
        for (std::size_t k = 0; k < 30; ++k) w = w << 1 | bits_[i + k];
        return w;
    }

    bool header_ok(std::size_t i, unsigned& tow) const {
        if (i < 2 || i + 60 > bits_.size()) return false;
        std::uint32_t tlm, how;
        if (!decode_word(word_at(i), bits_[i - 2], bits_[i - 1], tlm)) return false;
        if (tlm >> 16 != 0x8B) return false;
        if (!decode_word(word_at(i + 30), bits_[i + 28], bits_[i + 29], how)) return false;
        tow = how >> 7;
        const unsigned id = how >> 2 & 7;
        return id >= 1 && id <= 5;
    }

    void find_frame() {
        // A preamble (either polarity) whose TLM and HOW pass parity, confirmed by the
        // next subframe's, six seconds later with the next TOW count.
        for (std::size_t i = search_from_; i + 360 <= bits_.size(); ++i) {
            search_from_ = i;
            unsigned a, b;
            if (header_ok(i, a) && header_ok(i + 300, b) && b == (a + 1) % 100800) {
                sync_ = std::int64_t(i);
                polarity_ = bits_[i] == 1 ? 0 : 1;  // preamble starts with 1 when upright
                synced_at_ = double(bit_epoch_[i]) / 1000;
                if (s_.verbose)
                    std::printf("PRN %2d: frame sync at %5.2f s (preamble %s)\n", prn_,
                                double(bit_epoch_[i] + 7200) / 1000, polarity_ ? "inverted" : "upright");
                return;
            }
        }
    }

    void subframe(std::size_t i) {
        std::uint32_t data[10];
        for (int w = 0; w < 10; ++w) {
            const std::size_t at = i + 30 * std::size_t(w);
            if (at < 2 || !decode_word(word_at(at), bits_[at - 2], bits_[at - 1], data[w])) {
                ++parity_failures_;
                return;
            }
        }
        if (data[0] >> 16 != 0x8B) return;
        const unsigned tow = data[1] >> 7, id = data[1] >> 2 & 7;
        const double start = std::fmod(double(tow) * 6 - 6 + week_seconds, week_seconds);
        ++subframes_;
        if (!anchored_) {
            anchored_ = true;
            anchor_epoch_ = bit_epoch_[i];
            anchor_tau_ = start;
            // Every bit from bit sync on, with its satellite time.
            for (std::size_t k = 0; k < bits_.size(); ++k)
                decoded_.push_back({anchor_tau_ + double(bit_epoch_[k] - anchor_epoch_) * 1e-3, bits_[k] ^ polarity_});
        } else {
            // Later subframes must continue the same count.
            const double expect = anchor_tau_ + double(bit_epoch_[i] - anchor_epoch_) * 1e-3;
            if (std::abs(std::remainder(expect - start, week_seconds)) > 1e-6) {
                if (s_.verbose) std::printf("PRN %2d: TOW jumped (%.3f, expected %.3f)\n", prn_, start, expect);
                ++parity_failures_;
                return;
            }
            for (std::size_t k = decoded_count_; k < bits_.size(); ++k)
                decoded_.push_back({anchor_tau_ + double(bit_epoch_[k] - anchor_epoch_) * 1e-3, bits_[k] ^ polarity_});
        }
        decoded_count_ = bits_.size();
        if (!have_eph_ && decoder_.add(int(id), data)) {
            eph_ = decoder_.get(prn_);
            have_eph_ = true;
            eph_at_ = double(bit_epoch_[i] + 6000) / 1000;
            if (s_.verbose)
                std::printf("PRN %2d: ephemeris complete at %5.2f s (IODE %d, toe %.0f, week %d)\n", prn_,
                            eph_at_, eph_.iode, eph_.toe, eph_.week);
        }
    }

    int prn_;
    settings s_;
    code_shape shape_;
    std::optional<dsp::despread::plan> wide_, narrow_;
    std::unique_ptr<dsp::despread::workspace> ws_wide_, ws_narrow_;
    dsp::despread::state st_;
    std::int64_t pointer_ = 0, start_ = 0;
    double track_us_ = 0;
    std::vector<cf32> prompts_, early_, late_;
    std::vector<std::int64_t> pointer_hist_;  // each symbol's first prompt sample
    std::vector<double> period_sum_ = {0};    // sum of carrier-aided code periods before each symbol
    std::vector<epoch_record> records_;
    std::vector<second_stats> seconds_;
    double offset_gain2_sum_ = 0, phase_lock_sum_ = 0, amplitude_ = 0;
    int calls_in_second_ = 0, weak_seconds_ = 0;
    bool lost_ = false;
    double lost_at_ = 0, lost_at_sample_ = 0;
    // Navigation
    int edge_ = -1;
    int hist_[20] = {};
    std::size_t hist_upto_ = 0;
    std::size_t next_bit_ = 0;
    std::vector<std::uint8_t> bits_;
    std::vector<std::int64_t> bit_epoch_;
    std::int64_t sync_ = -1;
    std::size_t search_from_ = 0;
    int polarity_ = 0;
    int done_subframes_ = 0;
    std::size_t parity_failures_ = 0, subframes_ = 0, decoded_count_ = 0;
    bool anchored_ = false;
    std::int64_t anchor_epoch_ = 0;
    double anchor_tau_ = 0;
    std::vector<std::pair<double, int>> decoded_;
    ephemeris_decoder decoder_;
    ephemeris eph_;
    bool have_eph_ = false;
    double synced_at_ = 0, eph_at_ = 0;
};

/// The 8 ms (by default) replica a search looks for: code repeated, two samples a chip.
inline std::vector<dsp::cf32> replica(int prn, std::size_t ms) {
    const auto bits = ca_code(prn);
    std::vector<dsp::cf32> r(samples_per_code * ms);
    for (std::size_t i = 0; i < r.size(); ++i) r[i] = bits[i / samples_per_chip % code_length] ? -1.f : 1.f;
    return r;
}

/// Searches one PRN in two windows 10 ms apart, each over one code period of delay and
/// the whole Doppler span, and keeps the stronger detection. At most one of the two
/// windows holds a data bit edge, which splits the peak in Doppler (seen: 90 Hz off).
inline acquisition acquire(int prn, const settings& s, const dsp::ring_view<dsp::cs16>& view, std::int64_t first) {
    acquisition out;
    out.prn = prn;
    const auto ref_samples = replica(prn, s.coherent_ms);
    dsp::caf::reference_config rc;
    rc.sample_rate_hz = s.sample_rate;
    auto ref = dsp::caf::reference::prepare(dsp::ring_view<dsp::cf32>(ref_samples), rc);
    if (!ref) return std::printf("reference: %s\n", ref.message()), out;
    dsp::caf::plan_config pc;
    pc.freq_span_hz = s.doppler_span_hz;
    pc.typical_time_span = double(samples_per_code) + 40;
    auto plan = dsp::caf::plan::prepare(*ref, pc);
    if (!plan) return std::printf("plan: %s\n", plan.message()), out;
    auto ws = plan->make_workspace();
    if (!ws) return std::printf("workspace: %s\n", ws.message()), out;
    for (int window = 0; window < 2; ++window) {
        const std::int64_t at = std::int64_t(s.start_sample) + window * std::int64_t(10 * samples_per_code);
        const std::size_t need = samples_per_code + 40 + ref_samples.size() + 64;
        if (at < first || at + std::int64_t(need) > first + std::int64_t(view.size())) break;
        const auto part = view.subview(std::size_t(at - first), need);
        dsp::caf::search_request rq;
        rq.time_center = (double(samples_per_code) + 40) / 2;
        rq.time_span = double(samples_per_code) + 40;
        rq.min_snr_db = s.threshold_db;
        rq.control = dsp::run_control::within(std::chrono::seconds(5));
        const auto r = plan->search(part, rq, *ws);
        out.search_us += r.stats.execute_us;
        if (r.code != dsp::status::ok) {
            std::printf("PRN %2d: search %s %s\n", prn, dsp::to_string(r.code), r.message);
            continue;
        }
        if (r.state == dsp::caf::outcome::no_detection) continue;
        if (!out.found || r.snr_db > out.snr_db) {
            out.found = true;
            out.window = window;
            out.delay = double(at) + r.delay;
            out.freq_hz = r.freq_hz, out.snr_db = r.snr_db;
            out.delay_sigma = r.delay_sigma, out.freq_sigma = r.freq_sigma_hz;
            out.phase = std::arg(r.amplitude);
        }
    }
    // A detection close to the threshold must show again in an independent stretch with
    // the same bit-edge phase, 20 code periods later, searched narrowly: about 100 cells
    // at 12 dB, so noise passes with a probability of about 1e-5.
    if (out.found && out.snr_db < s.threshold_db + 3) {
        out.verified = false;
        dsp::caf::plan_config vc = pc;
        vc.freq_center_hz = out.freq_hz, vc.freq_span_hz = 400, vc.typical_time_span = 8;
        auto vplan = dsp::caf::plan::prepare(*ref, vc);
        if (vplan) {
            auto vws = vplan->make_workspace();
            const std::int64_t at = std::int64_t(std::floor(out.delay)) - 4 + std::int64_t(20 * samples_per_code);
            const std::size_t need = 8 + ref_samples.size() + 64;
            if (vws && at >= first && at + std::int64_t(need) <= first + std::int64_t(view.size())) {
                dsp::caf::search_request rq;
                rq.time_center = out.delay - std::floor(out.delay) + 4, rq.time_span = 8;
                rq.min_snr_db = 12;
                rq.policy = dsp::caf::peak_policy::strongest;
                rq.control = dsp::run_control::within(std::chrono::seconds(5));
                const auto r = vplan->search(view.subview(std::size_t(at - first), need), rq, *vws);
                out.search_us += r.stats.execute_us;
                out.verified = bool(r);
            }
        }
        out.found = out.verified;
    }
    return out;
}

/// Ring buffer of samples with absolute indexing: what a live receiver would use too.
class sample_ring {
public:
    explicit sample_ring(std::size_t capacity) : buf_(capacity) {}
    template <class Fill>
    std::size_t append(std::size_t count, Fill fill) {  // fill(dsp::cs16* dst, size_t n) -> size_t
        std::size_t done = 0;
        while (done < count) {
            const std::size_t at = std::size_t(written_ % buf_.size());
            const std::size_t n = std::min(count - done, buf_.size() - at);
            const std::size_t got = fill(buf_.data() + at, n);
            written_ += std::int64_t(got), done += got;
            if (got < n) break;
        }
        return done;
    }
    std::int64_t written() const { return written_; }
    std::int64_t oldest() const { return std::max<std::int64_t>(0, written_ - std::int64_t(buf_.size())); }
    /// Absolute samples [from, written()).
    dsp::ring_view<dsp::cs16> view(std::int64_t from) const {
        from = std::max(from, oldest());
        return dsp::cbuf_view::from_ring(buf_.data(), buf_.size(), std::size_t(from % std::int64_t(buf_.size())),
                                         std::size_t(written_ - from));
    }

private:
    std::vector<dsp::cs16> buf_;
    std::int64_t written_ = 0;
};

}  // namespace gps::rx
