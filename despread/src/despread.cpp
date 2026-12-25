#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include "dsp/aligned.hpp"
#include "dsp/despread.hpp"
#include "kernels.hpp"
#include "loops.hpp"

namespace dsp::despread {

namespace {
constexpr double two_pi = 6.283185307179586476925286766559;

double wrap_phase(double p) { return std::remainder(p, two_pi); }
}  // namespace

struct plan::data {
    config c;  // spans cleared; contents live below
    plan_info info;
    std::vector<region> regions;
    std::vector<std::size_t> region_end;   // symbols up to and including region i
    std::vector<std::size_t> region_bits;  // bits before region i
    std::size_t bits_per_symbol = 1;
    std::size_t length = 0;                // samples per symbol
    aligned_vector<float> rr, ri;          // [sequence * length + sample]
    std::vector<float> scale;              // 1 / energy of each sequence
    std::size_t prompt = 0, early = 0, late = 0;  // indices into lags
    int lag_min = 0, lag_max = 0;
    carrier_gains carrier;
    double timing = 0;
    double detector_gain = 1;  // timing_error_scale, or derived from the chips
    double coherent_gain = 1;  // the same for the coherent detector: 1 / (R(d - 1) - R(d + 1))
    kernels k{};
};

struct workspace::data {
    std::shared_ptr<const plan::data> owner;
    aligned_vector<float> converted;
    aligned_vector<cs16> iscratch;
    aligned_vector<cf32> fscratch;
    std::size_t bytes = 0;
};
workspace::workspace(std::unique_ptr<data> d) : data_(std::move(d)) {}
workspace::~workspace() = default;
workspace::workspace(workspace&&) noexcept = default;
workspace& workspace::operator=(workspace&&) noexcept = default;
std::size_t workspace::bytes() const { return data_ ? data_->bytes : 0; }

/// Delay in samples per unit of the normalised early-late difference (|L| - |E|) /
/// (|L| + |E|) near lock, from the chips themselves. The correlation is linear between
/// whole-sample lags, so a signal x samples late gives
///   L = (1 - x) R(d) + x R(d - 1),   E = (1 - x) R(d) + x R(d + 1)
/// with R the waveform's autocorrelation in samples and d the early-late distance, and
/// the difference is x (R(d - 1) - R(d + 1)) / (2 R(d)) for small x. With chips held two
/// samples, d = 1 and an uncorrelated code that is x: gain 1; held p samples, p - d. A
/// code correlated one chip away by rho moves it by (1 + rho) / (1 - rho) at p = 2: up
/// to 14 % for GPS C/A codes. Averaged
/// over the sequences, cyclically (a sequence repeats, or its neighbours are like it).
/// Where R(d) is small (one sample per chip, d = 1) the difference saturates instead
/// and the gain stays 1.
/// R(d), R(d - 1) and R(d + 1) of the sampled waveform over its energy, cyclically,
/// averaged over the sequences.
/// Share of each symbol taken into the running amplitude of the coherent detector.
constexpr double amplitude_gain = 1.0 / 32;

static void autocorrelations(const plan::data& d, int lag, double r[3]) {
    const std::size_t n = d.length, count = d.scale.size();
    r[0] = r[1] = r[2] = 0;
    for (std::size_t s = 0; s < count; ++s) {
        const float* re = d.rr.data() + s * n;
        const float* im = d.ri.data() + s * n;
        for (int k = 0; k < 3; ++k) {
            const std::size_t shift = std::size_t(lag + (k == 0 ? 0 : k == 1 ? -1 : 1)) % n;
            double sum = 0;
            for (std::size_t i = 0; i < n; ++i) {
                const std::size_t j = (i + shift) % n;
                sum += double(re[i]) * re[j] + double(im[i]) * im[j];
            }
            r[k] += sum * double(d.scale[s]) / double(count);
        }
    }
}

static double detector_gain(const plan::data& d, int late, int early) {
    if (late != -early || late <= 0) return 1;
    double r[3];
    autocorrelations(d, late, r);
    const double at = r[0], inner = r[1], outer = r[2];
    if (!(at > 0.25) || !(inner - outer > 0.05)) return 1;
    return std::clamp(2 * at / (inner - outer), 0.5, 2.0);
}

/// The coherent detector gives x (R(d - 1) - R(d + 1)) for a signal x samples late.
static double coherent_gain(const plan::data& d, int late, int early) {
    if (late != -early || late <= 0) return 1;
    double r[3];
    autocorrelations(d, late, r);
    const double slope = r[1] - r[2];
    return slope > 0.05 ? 1 / slope : 1;
}

expected<plan> plan::prepare(const config& c) {
    const auto begin = run_control::clock::now();
    const auto bad = [](const char* what) { return expected<plan>(status::invalid_argument, what); };
    constexpr std::size_t huge = std::size_t{1} << 24;
    if (c.samples_per_chip < 1 || c.samples_per_chip > 4096) return bad("samples_per_chip");
    if (c.chips_per_symbol < 1 || c.chips_per_symbol > huge) return bad("chips_per_symbol");
    if (c.sequence_count < 1 || c.sequence_count > huge) return bad("sequence_count");
    if (!c.chips.data || c.chips.size != c.sequence_count * c.chips_per_symbol) return bad("chips");
    if (c.regions.empty() || !c.regions.data) return bad("regions");
    for (double v : {c.carrier_bandwidth, c.carrier_damping, c.timing_bandwidth, c.timing_error_scale,
                     c.timing_error_clamp, c.adjust_threshold, double(c.soft_scale)})
        if (!std::isfinite(v)) return bad("config values must be finite");
    if (c.carrier_bandwidth < 0 || c.carrier_bandwidth > 0.5) return bad("carrier_bandwidth");
    if (c.carrier_damping < 0.1 || c.carrier_damping > 10) return bad("carrier_damping");
    if (c.timing_bandwidth < 0 || c.timing_bandwidth > 0.5) return bad("timing_bandwidth");
    if (c.timing_error_clamp < 0) return bad("timing_error_clamp");
    if (c.timing_error_scale < 0) return bad("timing_error_scale");
    if (c.adjust_threshold <= 0.5) return bad("adjust_threshold");
    if (c.adjust_debounce < 1) return bad("adjust_debounce");
    if (!(c.soft_scale > 0)) return bad("soft_scale");
    if (c.lag_count < 1 || c.lag_count > max_lags) return bad("lag_count");
    if (!available(c.simd)) return bad("simd backend not available");

    auto d = std::make_shared<data>();
    d->c = c;
    const auto find = [&](int lag) {
        return std::size_t(std::find(c.lags, c.lags + c.lag_count, lag) - c.lags);
    };
    const std::size_t per_symbol = c.chips_per_symbol * c.samples_per_chip;
    for (std::size_t i = 0; i < c.lag_count; ++i) {
        if (std::size_t(std::abs(std::int64_t(c.lags[i]))) > per_symbol) return bad("lags");
        d->lag_min = std::min(d->lag_min, c.lags[i]);
        d->lag_max = std::max(d->lag_max, c.lags[i]);
    }
    d->prompt = find(0), d->early = find(c.early_lag), d->late = find(c.late_lag);
    if (d->prompt == c.lag_count) return bad("lags must contain 0");
    if (c.timing_bandwidth > 0 && (d->early == c.lag_count || d->late == c.lag_count || c.early_lag >= c.late_lag))
        return bad("early_lag, late_lag");

    d->length = per_symbol;
    const double bytes = double(c.sequence_count) * (double(d->length) * 8 + 4);
    if (bytes > double(c.limit.max_bytes)) return {status::memory_limit, "sequences"};
    d->rr.assign(c.sequence_count * d->length, 0.f);
    d->ri.assign(c.sequence_count * d->length, 0.f);
    for (std::size_t s = 0; s < c.sequence_count; ++s) {
        double energy = 0;
        for (std::size_t i = 0; i < per_symbol; ++i) {
            const cf32 v = c.chips[s * c.chips_per_symbol + i / c.samples_per_chip];
            if (!std::isfinite(v.real()) || !std::isfinite(v.imag())) return {status::non_finite_input, "chips"};
            d->rr[s * d->length + i] = v.real();
            d->ri[s * d->length + i] = v.imag();
            energy += std::norm(std::complex<double>(v));
        }
        if (!(energy > 1e-30) || energy > 1e30) return bad("a sequence has no usable energy");
        d->scale.push_back(float(1 / energy));
    }

    d->bits_per_symbol = c.mod == modulation::qpsk ? 2 : 1;
    std::size_t symbols = 0, bits = 0;
    for (const region& r : c.regions) {
        if (r.symbols > (std::size_t{1} << 31) - symbols) return bad("regions");
        symbols += r.symbols;
        d->regions.push_back(r);
        d->region_end.push_back(symbols);
        d->region_bits.push_back(bits);
        if (r.what == region::kind::data) bits += r.symbols * d->bits_per_symbol;
    }
    d->carrier = carrier_gains::design(c.carrier_bandwidth, c.carrier_damping);
    d->timing = timing_gain(c.timing_bandwidth);
    d->detector_gain = c.timing_error_scale > 0 ? c.timing_error_scale
                     : c.timing_bandwidth > 0 ? detector_gain(*d, c.late_lag, c.early_lag) : 1;
    if (c.timing_bandwidth > 0 && c.detector == timing_detector::coherent)
        d->coherent_gain = c.timing_error_scale > 0 ? c.timing_error_scale : coherent_gain(*d, c.late_lag, c.early_lag);
    d->c.chips = {}, d->c.regions = {};
    plan_info& i = d->info;
    i.simd = resolve(c.simd);
    d->k = select_kernels(i.simd);
    i.symbols = symbols, i.bits = bits, i.samples_per_symbol = per_symbol;
    i.timing_error_scale = d->detector_gain;
    i.lookahead = std::size_t(d->lag_max), i.lookbehind = std::size_t(-d->lag_min);
    i.plan_bytes = sizeof(data) + bytes_of(d->rr) * 2 + bytes_of(d->scale) + bytes_of(d->regions) +
                   bytes_of(d->region_end) * 2;
    i.prepare_us = microseconds_since(begin);
    plan p;
    p.data_ = std::move(d);
    return p;
}

const plan_info& plan::info() const { return data_->info; }

expected<workspace> plan::make_workspace(const limits& limit) const {
    const std::size_t reach = data_->length + std::size_t(data_->lag_max - data_->lag_min);
    if (reach * 20 + sizeof(workspace::data) > limit.max_bytes) return {status::memory_limit, "workspace"};
    auto d = std::make_unique<workspace::data>();
    d->owner = data_;
    d->converted.resize(2 * reach);
    d->iscratch.resize(reach);
    d->fscratch.resize(reach);
    d->bytes = sizeof(workspace::data) + bytes_of(d->converted) + bytes_of(d->iscratch) + bytes_of(d->fscratch);
    return workspace(std::move(d));
}

namespace {

template <class T>
result track(const plan::data& t, const ring_view<T>& x, const state& start, const outputs& out,
             const run_control& control, workspace::data* ws) {
    const config& c = t.c;
    result r;
    r.final = start;
    r.stats.used = t.info.simd;
    const auto fail = [&](status s, const char* why) {
        r.code = s, r.message = why;
        return r;
    };
    if (!ws || ws->owner.get() != &t) return fail(status::invalid_argument, "workspace belongs to another plan");
    r.stats.workspace_bytes = ws->bytes;
    for (double v : {start.phase, start.frequency, start.delay})
        if (!std::isfinite(v)) return fail(status::invalid_argument, "state values must be finite");
    if (start.symbol > t.info.symbols) return fail(status::invalid_argument, "state.symbol");
    if (std::abs(start.frequency) > two_pi / 2) return fail(status::invalid_argument, "state.frequency");
    if (std::abs(start.sample) > std::int64_t{1} << 60) return fail(status::invalid_argument, "state.sample");

    // Outputs are indexed from the first symbol of this call.
    std::size_t region_at = 0, bits = 0;
    while (region_at < t.regions.size() && start.symbol >= t.region_end[region_at]) ++region_at;
    const std::size_t symbols = t.info.symbols - start.symbol;
    std::size_t bits_before = t.info.bits;
    if (region_at < t.regions.size()) {
        bits_before = t.region_bits[region_at];
        if (t.regions[region_at].what == region::kind::data)
            bits_before += (start.symbol - (t.region_end[region_at] - t.regions[region_at].symbols)) * t.bits_per_symbol;
    }
    const auto fits = [](std::size_t size, std::size_t need) { return size == 0 || size >= need; };
    if (!fits(out.symbols.size, symbols)) return fail(status::invalid_argument, "outputs.symbols is too small");
    if (!fits(out.lag_values.size, symbols * c.lag_count))
        return fail(status::invalid_argument, "outputs.lag_values is too small");
    if (!fits(out.soft.size, t.info.bits - bits_before)) return fail(status::invalid_argument, "outputs.soft is too small");
    if (!fits(out.hard.size, t.info.bits - bits_before)) return fail(status::invalid_argument, "outputs.hard is too small");

    state s = start;
    const std::ptrdiff_t length = std::ptrdiff_t(t.length);
    const std::size_t reach = t.length + std::size_t(t.lag_max - t.lag_min);
    const float sign = c.soft_polarity == polarity::positive_is_zero ? 1.f : -1.f;
    double sum_signal = 0, sum_power = 0, sum_cos = 0, sum_error2 = 0;

    for (; s.symbol < t.info.symbols; ++s.symbol) {
        const status now = control.poll();
        if (now != status::ok) {
            r.code = now, r.message = "stopped early";
            break;
        }
        if (s.sample + t.lag_min < 0 || s.sample + length + t.lag_max > std::int64_t(x.size())) {
            r.code = status::insufficient_input, r.message = "samples";
            break;
        }
        while (s.symbol >= t.region_end[region_at]) ++region_at;
        const bool data = t.regions[region_at].what == region::kind::data;

        // The symbol's samples. A float view is used in place; int16 is widened into a
        // symbol-sized buffer that stays in L1 and serves every lag.
        const std::ptrdiff_t from = std::ptrdiff_t(s.sample) + t.lag_min;
        const float* samples;
        if constexpr (std::is_same_v<T, cs16>) {
            t.k.convert(fetch(x, from, reach, ws->iscratch.data()), reach, ws->converted.data());
            samples = ws->converted.data();
        } else {
            samples = reinterpret_cast<const float*>(fetch(x, from, reach, ws->fscratch.data()));
        }
        const std::size_t seq = s.symbol % c.sequence_count;
        float re[max_lags], im[max_lags];
        t.k.correlate({samples - 2 * t.lag_min, t.rr.data() + seq * t.length, t.ri.data() + seq * t.length,
                       t.length, c.lags, c.lag_count, s.phase, s.frequency, re, im});
        const float scale = t.scale[seq];
        bool finite = true;
        for (std::size_t k = 0; k < c.lag_count; ++k) {
            re[k] *= scale, im[k] *= scale;
            finite &= std::isfinite(re[k]) && std::isfinite(im[k]);
        }
        if (!finite) {
            r.code = status::non_finite_input, r.message = "samples";
            break;
        }
        const double yr = re[t.prompt], yi = im[t.prompt];

        // Remove the data by hard decision; `along` is the component in the decided
        // direction, `across` the one at right angles.
        double along = yr, across = yi;
        double dir_r = 1, dir_i = 0;  // the decided symbol, unit size
        if (data) {
            if (c.mod == modulation::bpsk) {
                if (yr < 0) along = -yr, across = -yi, dir_r = -1;
            } else {
                const double a = yr < 0 ? -1 : 1, b = yi < 0 ? -1 : 1, h = 0.70710678118654752;
                dir_r = h * a, dir_i = h * b;
                along = h * (a * yr + b * yi);
                across = h * (a * yi - b * yr);
            }
        }
        const double error = along != 0 || across != 0 ? std::atan2(across, along) : 0;

        const std::size_t done = r.symbols;
        if (out.symbols.size) out.symbols[done] = cf32(re[t.prompt], im[t.prompt]);
        if (out.lag_values.size)
            for (std::size_t k = 0; k < c.lag_count; ++k) out.lag_values[done * c.lag_count + k] = cf32(re[k], im[k]);
        if (data)
            for (std::size_t b = 0; b < t.bits_per_symbol; ++b, ++bits) {
                const float soft = sign * c.soft_scale * (b == 0 ? re[t.prompt] : im[t.prompt]);
                if (out.soft.size) out.soft[bits] = soft;
                if (out.hard.size)
                    out.hard[bits] = std::uint8_t(c.soft_polarity == polarity::positive_is_zero ? soft < 0 : soft > 0);
            }
        sum_signal += along;
        sum_power += yr * yr + yi * yi;
        // On data the error is taken after the decision, so it lies within half a
        // decision sector and cos(error) would read 0.64 (BPSK) or 0.90 (QPSK) on noise
        // alone; cos(M error) over the M points reads 0 there and 1 when locked.
        sum_cos += std::cos(data ? (c.mod == modulation::bpsk ? 2 : 4) * error : error);
        sum_error2 += error * error;
        ++r.symbols;

        // Timing: early-late amplitude difference. A late signal has the larger late
        // correlation, giving a positive delay.
        int move = 0;
        // Aiding without the timing loop: the delay the caller expects over the symbol.
        if (s.delay_rate != 0 && t.timing <= 0) {
            s.delay += s.delay_rate * double(length);
            {
                move = decide_adjustment(s.delay, c.adjust_threshold, c.adjust_debounce, s.pending);
                if (move != 0) {
                    s.delay -= move;
                    if (r.adjustments < out.adjustments.size)
                        out.adjustments[r.adjustments] = {std::uint32_t(s.symbol), move};
                    ++r.adjustments;
                }
            }
        }
        if (t.timing > 0) {
            double measured = 0;
            if (c.detector == timing_detector::coherent) {
                // Late minus early in the decided symbol's direction, over the mean
                // amplitude (which starts from this symbol's).
                const double dr = double(re[t.late]) - re[t.early], di = double(im[t.late]) - im[t.early];
                s.amplitude = s.amplitude > 0 ? s.amplitude + amplitude_gain * (along - s.amplitude) : std::abs(along);
                measured = s.amplitude > 0 ? (dr * dir_r + di * dir_i) / s.amplitude * t.coherent_gain : 0;
            } else {
                const double e = std::hypot(double(re[t.early]), double(im[t.early]));
                const double l = std::hypot(double(re[t.late]), double(im[t.late]));
                measured = (e + l > 0 ? (l - e) / (l + e) : 0) * t.detector_gain;
            }
            // The detector sees the delay relative to the current sample pointer.
            const double seen = std::clamp(measured, -c.timing_error_clamp, c.timing_error_clamp);
            s.delay += t.timing * (seen - s.delay);
            // Aiding predicts the next symbol's delay after the update, so the loop is left
            // with no steady error from a ramp.
            s.delay += s.delay_rate * double(length);
            move = decide_adjustment(s.delay, c.adjust_threshold, c.adjust_debounce, s.pending);
            if (move != 0) {
                s.delay -= move;
                if (r.adjustments < out.adjustments.size)
                    out.adjustments[r.adjustments] = {std::uint32_t(s.symbol), move};
                ++r.adjustments;
            }
        }
        // Carrier: the corrections apply from the start of the next symbol. The error is
        // the phase at mid-symbol, so the phase moves over the symbol by the mean of the
        // old and new frequency; with the old alone the loop's poles move away from the
        // design (at bandwidth 0.5 and damping 0.3 its noise bandwidth was 4.2 times).
        const double advance = double(length + move);
        const double frequency =
            std::clamp(s.frequency + t.carrier.frequency * error / double(length), -two_pi / 2, two_pi / 2);
        s.phase = wrap_phase(s.phase + 0.5 * (s.frequency + frequency) * advance + t.carrier.phase * error);
        s.frequency = frequency;
        s.sample += length + move;
    }

    r.bits = bits;
    r.stats.samples = std::size_t(std::max<std::int64_t>(0, s.sample - start.sample));
    r.final = s;
    if (r.symbols > 0) {
        const double n = double(r.symbols), mean = sum_signal / n;
        const double variance = std::max(0.0, sum_power / n - mean * mean);
        r.amplitude = float(mean);
        r.noise_variance = float(variance);
        r.snr_db = float(10 * std::log10(std::max(mean * mean, 1e-60) / std::max(variance, 1e-12 * mean * mean + 1e-60)));
        r.phase_lock = float(sum_cos / n);
        r.phase_error_rms = float(std::sqrt(sum_error2 / n));
    }
    return r;
}

}  // namespace

result plan::run(ring_view<cf32> x, const state& s, const outputs& o, const run_control& c, workspace& ws) const {
    const auto begin = run_control::clock::now();
    result r = track(*data_, x, s, o, c, ws.data_.get());
    r.stats.execute_us = microseconds_since(begin);
    return r;
}
result plan::run(ring_view<cs16> x, const state& s, const outputs& o, const run_control& c, workspace& ws) const {
    const auto begin = run_control::clock::now();
    result r = track(*data_, x, s, o, c, ws.data_.get());
    r.stats.execute_us = microseconds_since(begin);
    return r;
}

}  // namespace dsp::despread
