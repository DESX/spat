// The detector: noise estimate, candidate gating, exact refinement, and the order
// in which delays are visited.
#pragma once

#include "engine.hpp"

namespace dsp::caf {

inline double largest(const ring_view<cs16>&, std::size_t, std::size_t) { return 0; }
/// Largest component magnitude in [from, to), or infinity if any is not finite.
inline double largest(const ring_view<cf32>& x, std::size_t from, std::size_t to) {
    float top = 0;
    bool bad = false;
    const auto scan = [&](span<const cf32> s, std::size_t a, std::size_t b) {
        for (std::size_t i = a; i < b; ++i) {
            const float re = std::abs(s.data[i].real()), im = std::abs(s.data[i].imag());
            bad |= !(re <= 1e30f) | !(im <= 1e30f);
            top = std::max(top, std::max(re, im));
        }
    };
    const std::size_t split = x.first().size;
    scan(x.first(), std::min(from, split), std::min(to, split));
    scan(x.second(), std::max(from, split) - split, std::max(to, split) - split);
    return bad ? std::numeric_limits<double>::infinity() : double(top);
}

// ------------------------------------------------------------------ detector

struct peak {
    double tau = 0, freq = 0;  // samples, cycles per sample
    double power = 0;          // against a unit-energy reference
    cd value = 0;              // its complex square root, phase at reference sample 0
    double noise = 0;
    double snr = 0;
    std::ptrdiff_t delay = 0;  // integer delay near tau
    double energy = 0;         // of the samples under the reference there
    bool from_total = false;
};
enum class verdict { reject, detect, outside };

/// A point refinement started from or reached, with the power found there (infinite
/// if refinement gave up).
struct mark { double tau, freq, power; };

/// What one side of the search has learnt. The far side starts from a copy of the
/// near side's state after the central chunk; from then on they are independent, so
/// results do not depend on thread timing.
struct side_state {
    std::vector<float> levels;  // reserved once
    std::size_t next_level = 0;
    std::ptrdiff_t seen_lo = 0, seen_hi = 0;
    mark marks[mark_count];
    std::size_t mark_total = 0;
    struct { double tau; float peak; } top[top_count];
    std::size_t tops = 0;
    bool found = false, hinted = false;
    bool capped = false;  // max_search_candidates reached
    float strongest_tried = 0;  // largest coarse value refined
    peak best, hint;
    std::size_t rows = 0, candidates = 0;

    void reset() {
        levels.clear();
        next_level = mark_total = tops = rows = candidates = 0;
        seen_lo = std::numeric_limits<std::ptrdiff_t>::max(), seen_hi = 0;
        found = hinted = capped = false;
        strongest_tried = 0;
    }
    mark& remember(double tau, double freq, double power = std::numeric_limits<double>::infinity()) {
        mark& m = marks[mark_total++ % mark_count];
        m = {tau, freq, power};
        return m;
    }
};

template <class T>
class detector {
public:
    detector(const plan::data& t, const ring_view<T>& x, const search_request& p, side_state& s,
             worker& w, stopper& stop)
        : pl_(*t.ref), p_(p), t_(t), x_(x), s_(s), w_(w), stop_(stop), threshold_(from_db(p.min_snr_db)),
          last_delay_(std::ptrdiff_t(x.size()) - std::ptrdiff_t(t.ref->n)) {
        gate_ = gate(t.keep_coarse);
        row_gate_ = gate(t.keep_row);
        ridge_ = std::abs(pl_.coupling) > 0.3 ? pl_.coupling * pl_.bw_rms / pl_.dur_rms : 0;
        guard_ = p.guard_samples >= 0 ? p.guard_samples : 8 * pl_.time_res;
        t_lo_ = p.time_center - p.time_span / 2;
        t_hi_ = p.time_center + p.time_span / 2;
        f_lo_ = t.lay.freq_center - t.lay.freq_span / 2;
        f_hi_ = t.lay.freq_center + t.lay.freq_span / 2;
    }

    /// Handle the rows of one chunk covering delays [d0, d0 + extent). Rows whose
    /// integer delay is within [first, last] may hold the peak; all measure noise.
    /// `final` means this side will produce no more rows.
    void consume(const std::vector<row_stat>& rows, std::ptrdiff_t d0, std::ptrdiff_t first,
                 std::ptrdiff_t last, bool final) {
        const double noise = add_noise(rows);
        for (const row_stat& r : rows) {
            const std::ptrdiff_t d = std::ptrdiff_t(std::floor(r.tau + 1e-6));
            if (d < first || d > last) continue;
            note_top(r);
            if (w_.waiting.size() < w_.waiting.capacity()) w_.waiting.push_back(r);
        }
        const bool unknown = noise < 0;
        if (unknown && !final) return;  // too few rows to judge yet

        auto& todo = w_.todo;
        todo.clear();
        for (const row_stat& r : w_.waiting)
            if (r.peak > 0 && (unknown || double(r.peak) > gate_ * floor_under(r.peak, noise)))
                todo.push_back(r);
        w_.waiting.clear();
        const double scale = noise > 0 ? noise : 1;
        std::sort(todo.begin(), todo.end(), [&](const row_stat& a, const row_stat& b) {
            const double x = score(a, scale), y = score(b, scale);
            return x != y ? x > y : a.tau < b.tau;
        });

        bool found = false;
        peak best;
        std::size_t examined = 0;
        for (const row_stat& r : todo) {
            if (examined >= max_candidates || stop_.stop()) break;
            if (s_.candidates >= max_search_candidates) {
                // Past the limit a candidate is refined only if it could beat the best
                // peak so far or is coarser-stronger than any refined yet.
                double bar = found ? best.power : std::numeric_limits<double>::infinity();
                if (s_.found) bar = std::min(bar, s_.best.power);
                if (s_.hinted) bar = std::min(bar, s_.hint.power);
                if (!(double(r.peak) >= t_.keep_coarse * bar) && !(r.peak > s_.strongest_tried)) {
                    s_.capped = true;
                    continue;
                }
            }
            if (found && double(r.peak) < t_.keep_coarse * best.power) continue;
            peak q;
            if (!examine(r, noise, q, examined)) continue;
            if (!found || q.power > best.power) best = q, found = true;
        }
        if (!found) return;
        if (p_.policy == peak_policy::first_detection) check_guard(best, d0, noise, examined);
        if (!s_.found || best.power > s_.best.power) s_.best = best;
        s_.found = true;
    }

private:
    double gate(double keep) const {
        // Lowest amplitude a threshold-level peak is expected to show on the grid:
        // the worst-case loss, less a margin for the part of the noise that differs
        // between the grid cell and the true peak.
        const double a = std::sqrt(keep * threshold_) - gate_margin * std::sqrt((1 - keep) / 2);
        return std::max(a * std::abs(a), 1.0);
    }
    /// A signal's own sidelobes add to the measured level. Rough allowance used for
    /// gating; refine() works out the actual figure.
    double floor_under(double power, double noise) const {
        return std::max(noise - power * pl_.time_res / double(pl_.n), 0.2 * noise);
    }
    /// Level that a unit-power peak at q contributes to the rows visited so far:
    /// send a copy of the reference through the same transform and statistics.
    double self_noise(const peak& q) {
        const layout& l = t_.lay;
        int band = 0;
        for (int b = 1; b < l.bands; ++b)
            if (std::abs(t_.band_center[std::size_t(b)] - q.freq) <
                std::abs(t_.band_center[std::size_t(band)] - q.freq)) band = b;
        // The table of the last surface is that copy, at a frequency within a cell. It
        // has integer values if the surface used the integer loop, float ones otherwise.
        const std::ptrdiff_t center = std::ptrdiff_t(std::lround(q.tau));
        // Nothing visited yet (seen_lo > seen_hi): measure around the peak alone.
        const bool visited = s_.seen_lo <= s_.seen_hi;
        const std::ptrdiff_t lo = visited ? s_.seen_lo - center : 0, hi = visited ? s_.seen_hi - center : 0;
        constexpr int rows = 8;
        // Delays spread over what was visited, four at a time: each group starts where
        // an even spread of `rows` would put it, with one hop between its members (not all
        // in one place, where they could sit on the peak's own main lobe).
        const std::ptrdiff_t hop = std::max<std::ptrdiff_t>(1, std::lround(double(hi - lo) / (rows - 1)));
        const bool grouped = l.block + 3 * std::size_t(hop) + kernel_step <= w_.iscratch.size();
        row_stat stats[rows];
        w_.rows.clear();  // the caller's rows have been copied to w_.todo by now
        const auto measure = [&](const auto& view, bool as_float) {
            for (int k = 0; k < rows; k += 4) {
                const std::ptrdiff_t start = lo + (hi - lo) * k / (rows - 1);
                if (grouped) {
                    direct_sums(t_.k, view, t_.tables[std::size_t(band * l.fracs)], as_float, l.block, start,
                                int(hop), 4, w_.fine, w_);
                } else {
                    w_.fine.stride = block_sums::stride_for(4);
                    for (int c = 0; c < 4; ++c)
                        direct_sums(t_.k, view, t_.tables[std::size_t(band * l.fracs)], as_float, l.block,
                                    start + hop * c, 1, 1, w_.fine, w_, nullptr, c);
                }
                w_.rows.clear();
                transform_rows(t_, w_.fine, 4, w_, w_.rows);
                for (int c = 0; c < 4; ++c) stats[k + c] = w_.rows[std::size_t(c)];
            }
        };
        double norm = w_.table.fnorm;
        bool integer = false;
        if constexpr (std::is_same_v<T, cs16>) integer = !t_.exact_float;
        if (integer) {
            norm = w_.table.inorm;
            measure(ring_view<cs16>(reinterpret_cast<const cs16*>(w_.table.ia.data()), pl_.n), false);
        } else {
            measure(ring_view<cf32>(reinterpret_cast<const cf32*>(w_.table.fa.data()), pl_.n), true);
        }
        const double energy = 1 / (norm * norm);
        std::sort(stats, stats + rows, [](const row_stat& a, const row_stat& b) { return a.level < b.level; });
        return double(stats[rows / 2].level) / energy;
    }
    bool usable(double tau) const { return tau >= 0 && tau < double(last_delay_) + 1; }
    double cell_freq(const row_stat& r) const {
        return t_.band_center[std::size_t(r.band)] + r.bin * t_.lay.bin_width();
    }
    double score(const row_stat& r, double noise) const {
        double s = double(r.peak) / noise;
        if (p_.time_prior_sigma > 0) {
            const double z = (r.tau - p_.time_center) / p_.time_prior_sigma;
            s -= z * z / 2;
        }
        if (p_.freq_prior_sigma_hz > 0) {
            const double z = (cell_freq(r) - t_.lay.freq_center) * pl_.fs / p_.freq_prior_sigma_hz;
            s -= z * z / 2;
        }
        return s;
    }

    /// Add row levels to the running median; returns the noise, or -1 if unknown.
    double add_noise(const std::vector<row_stat>& rows) {
        for (const row_stat& r : rows) {
            // Rows that ran off the end of the samples would read low.
            if (!usable(r.tau)) continue;
            ++s_.rows;
            s_.seen_lo = std::min(s_.seen_lo, std::ptrdiff_t(r.tau));
            s_.seen_hi = std::max(s_.seen_hi, std::ptrdiff_t(r.tau));
            if (s_.levels.size() < noise_history) s_.levels.push_back(r.level);
            else s_.levels[s_.next_level++ % noise_history] = r.level;
        }
        return noise_level();
    }

public:
    double noise_level() {
        if (s_.levels.size() < std::size_t(min_noise_rows) / 2) return -1;
        w_.levels_copy.assign(s_.levels.begin(), s_.levels.end());
        return median(w_.levels_copy) / t_.level_bias;
    }

private:
    /// Keep the strongest rows that are at least a resolution cell apart.
    void note_top(const row_stat& r) {
        std::size_t weakest = 0;
        for (std::size_t i = 0; i < s_.tops; ++i) {
            if (std::abs(s_.top[i].tau - r.tau) < pl_.time_res) {
                if (r.peak > s_.top[i].peak) s_.top[i] = {r.tau, r.peak};
                return;
            }
            if (s_.top[i].peak < s_.top[weakest].peak) weakest = i;
        }
        if (s_.tops < top_count) s_.top[s_.tops++] = {r.tau, r.peak};
        else if (r.peak > s_.top[weakest].peak) s_.top[weakest] = {r.tau, r.peak};
    }

    /// Near a point already refined. Unless the candidate is the stronger one: a coarse
    /// cell is an exact value of the surface, so one above what refinement found
    /// nearby shows that refinement stopped on a shoulder short of the peak.
    bool seen(double tau, double freq, double peak) const {
        for (std::size_t i = 0; i < std::min(s_.mark_total, mark_count); ++i)
            if (std::abs(s_.marks[i].tau - tau) <= pl_.time_res &&
                std::abs(s_.marks[i].freq - freq) * double(pl_.n) <= 1.5 && peak <= 1.05 * s_.marks[i].power)
                return true;
        return false;
    }

    /// Full treatment of one coarse candidate.
    bool examine(const row_stat& r, double noise, peak& q, std::size_t& examined) {
        double freq = cell_freq(r);
        if (seen(r.tau, freq, double(r.peak))) return false;
        if (!recheck_row(r, noise, freq)) return false;
        ++examined;
        ++s_.candidates;
        s_.strongest_tried = std::max(s_.strongest_tried, r.peak);
        mark& start = s_.remember(r.tau, freq);
        const verdict v = refine(r, freq, noise, q);
        if (v == verdict::reject) return false;
        start.power = q.power;
        s_.remember(q.tau, q.freq, q.power);
        if (v == verdict::detect) return true;
        if (!s_.hinted || q.power > s_.hint.power) s_.hint = q, s_.hinted = true;
        return false;
    }

    static double dft_power(const block_sums& s, std::size_t col, std::size_t blocks, double step) {
        const cd inc = std::polar(1.0, -2 * pi * step);
        cd w = 1, sum = 0;
        for (std::size_t b = 0; b < blocks; ++b) {
            const double re = s.re[b * s.stride + col], im = s.im[b * s.stride + col];
            sum += cd(re * w.real() - im * w.imag(), re * w.imag() + im * w.real());
            w = cd(w.real() * inc.real() - w.imag() * inc.imag(),
                   w.real() * inc.imag() + w.imag() * inc.real());
        }
        return std::norm(sum);
    }

    /// Cheap second look: one row, frequency interpolated. Also looks just past the
    /// frequency window, so that a sidelobe is traced to the stronger peak outside.
    bool recheck_row(const row_stat& r, double noise, double& freq) {
        const layout& l = t_.lay;
        const double whole = std::floor(r.tau + 1e-6);
        const int frac = int(std::lround((r.tau - whole) * l.fracs));
        const ref_table& ref = t_.tables[std::size_t(r.band * l.fracs + frac)];
        direct_sums(t_.k, x_, ref, false, l.block, std::ptrdiff_t(whole), 1, 1, w_.fine, w_);
        const double center = t_.band_center[std::size_t(r.band)], per_bin = 1.0 / double(l.nfft);
        double best = -1, at = r.bin;
        const auto probe = [&](double bin) {
            const double pw = dft_power(w_.fine, 0, l.blocks, bin * per_bin);
            if (pw > best) best = pw, at = bin;
        };
        for (int k = -2; k <= 2; ++k) probe(r.bin + 0.5 * k);
        const int reach = int(8 * l.nfft / l.blocks), limit = int(l.nfft / 2) - 1;
        if (r.band == 0 && r.bin < -l.bins + reach)
            for (int k = l.bins + 1; k <= std::min(l.bins + reach, limit); ++k) probe(-k);
        if (r.band == l.bands - 1 && r.bin > l.bins - reach)
            for (int k = l.bins + 1; k <= std::min(l.bins + reach, limit); ++k) probe(k);
        freq = center + at * l.bin_width();
        return noise <= 0 || best > row_gate_ * floor_under(best, noise);
    }

    /// Correlation around one point: exact block sums at a few lags, evaluated at
    /// any nearby frequency and, by band-limited interpolation, at any nearby lag.
    struct surface {
        double tau0 = 0, freq0 = 0;  // lag index 0 and the frequency in the reference
        int gap = 1;                 // samples between lags
        int half = interp_half;      // lags each side of index half (the centre)
        std::size_t block = 0, blocks = 0, n = 0;
        double band_mean = 0;        // cycles per sample
        const block_sums* s = nullptr;
        double last_freq = std::numeric_limits<double>::quiet_NaN();
        cd lag[2 * interp_half + 1];

        cd value(double tau, double freq) {
            if (freq != last_freq) collapse(freq), last_freq = freq;
            const double u = (tau - tau0) / gap;
            double c[2 * interp_half + 1];
            interp_weights(u, c, half);
            double re = 0, im = 0;
            for (int j = 0; j < 2 * half + 1; ++j) re += lag[j].real() * c[j], im += lag[j].imag() * c[j];
            return {re, im};
        }
        double at(double tau, double freq) { return std::norm(value(tau, freq)); }
        /// Value with its phase referred to reference sample 0 of a peak at (tau, freq).
        cd referred(double tau, double freq) {
            const double turns = (freq + band_mean) * (tau - tau0) + freq * (tau0 - std::floor(tau0)) -
                                 (freq - freq0) * (double(block) - 1) / 2;
            return value(tau, freq) * std::polar(1.0, 2 * pi * turns);
        }
        void collapse(double freq) {
            const int lags = 2 * half + 1;
            const double df = freq - freq0;
            const cd inc = std::polar(1.0, -2 * pi * df * double(block));
            // Four lags per vector (a row has room for 20); the rotation stays in
            // double, the products and sums are float, good to about 1e-6 of the peak.
            constexpr int most = (2 * interp_half + 1 + 3) / 4;
            const int vecs = (lags + 3) / 4;
            detail::f32x4 vr[most], vi[most];
            for (int v = 0; v < vecs; ++v) vr[v] = vi[v] = detail::splat(0);
            cd w = 1;
            for (std::size_t b = 0; b < blocks; ++b) {
                if (b + 1 == blocks)  // a short last block is centred earlier
                    w *= std::polar(1.0, pi * df * (double(block) - double(n - b * block)));
                const float *zr = s->re.data() + b * s->stride, *zi = s->im.data() + b * s->stride;
                const detail::f32x4 wr = detail::splat(float(w.real())), wi = detail::splat(float(w.imag()));
                for (int v = 0; v < vecs; ++v) {
                    const detail::f32x4 r = detail::load4(zr + 4 * v), i = detail::load4(zi + 4 * v);
                    vr[v] += r * wr - i * wi;
                    vi[v] += r * wi + i * wr;
                }
                w = cd(w.real() * inc.real() - w.imag() * inc.imag(), w.real() * inc.imag() + w.imag() * inc.real());
            }
            float re[4 * most], im[4 * most];
            for (int v = 0; v < vecs; ++v) detail::store4(re + 4 * v, vr[v]), detail::store4(im + 4 * v, vi[v]);
            // Centre the spectrum of the lag sequence before interpolating.
            const double turn = -2 * pi * (freq + band_mean) * gap;
            for (int j = 0; j < lags; ++j) lag[j] = cd(re[j], im[j]) * std::polar(1.0, turn * (j - half));
        }
    };

    /// Reference with a tone (and optionally a fractional delay), as kernel tables.
    const ref_table& retuned(double frac, double freq) {
        const cf32* base = pl_.ref.data();
        if (frac != 0) pl_.delayed(frac, w_.big.data(), w_.shifted.data()), base = w_.shifted.data();
        with_tone(base, pl_.n, freq, w_.toned.data());
        if (std::is_same_v<T, cs16> && !t_.exact_float) w_.table.build_i16(w_.toned.data(), pl_.n);
        else w_.table.build_f32(w_.toned.data(), pl_.n);
        return w_.table;
    }

    surface make_surface(std::ptrdiff_t delay, double frac, double freq, int gap) {
        surface s;
        s.tau0 = double(delay) + frac;
        s.freq0 = freq;
        s.gap = gap;
        s.half = t_.interp;
        s.n = pl_.n;
        s.block = round_up((pl_.n + refine_blocks - 1) / refine_blocks, kernel_step);
        s.blocks = (pl_.n + s.block - 1) / s.block;
        s.band_mean = pl_.freq_mean;
        direct_sums(t_.k, x_, retuned(frac, freq), t_.exact_float, s.block,
                    delay - std::ptrdiff_t(s.half) * gap, gap, 2 * s.half + 1, w_.fine, w_);
        s.s = &w_.fine;
        return s;
    }

    /// Newton steps on a quadratic fitted to a shrinking 3 x 3 stencil.
    /// The stencil follows the reference's time-frequency ridge, if it has one.
    void climb(surface& s, double& tau, double& freq, double& power, double ht, double hf) {
        const double lean = ridge_ * ht / hf;  // frequency steps per time step
        power = s.at(tau, freq);
        for (int it = 0; it < 12; ++it) {
            double g[3][3];
            for (int j = 0; j < 3; ++j)
                for (int i = 0; i < 3; ++i)
                    g[i][j] = i == 1 && j == 1 ? power : s.at(tau + (i - 1) * ht, freq + (j - 1 + (i - 1) * lean) * hf);
            const double gx = (g[2][1] - g[0][1]) / 2, gy = (g[1][2] - g[1][0]) / 2;
            const double xx = g[2][1] - 2 * g[1][1] + g[0][1], yy = g[1][2] - 2 * g[1][1] + g[1][0];
            const double xy = (g[2][2] - g[2][0] - g[0][2] + g[0][0]) / 4, det = xx * yy - xy * xy;
            double dx = 0, dy = 0;
            if (xx < 0 && det > 0) {
                dx = std::clamp(-(yy * gx - xy * gy) / det, -1.5, 1.5);
                dy = std::clamp(-(xx * gy - xy * gx) / det, -1.5, 1.5);
            }
            double pn = s.at(tau + dx * ht, freq + (dy + dx * lean) * hf);
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j)
                    if (g[i][j] > pn) pn = g[i][j], dx = i - 1, dy = j - 1;
            tau += dx * ht, freq += (dy + dx * lean) * hf, power = pn;
            if (std::abs(dx) < 0.5 && std::abs(dy) < 0.5) ht *= 0.4, hf *= 0.4;
            if (std::abs(tau - s.tau0) > 3 * s.gap) break;
            if (hf * double(pl_.n) < 5e-4) break;
        }
    }

    /// A strongly coupled reference, such as a sweep, has a long ridge on which power
    /// falls so slowly that the best coarse cell can be far from the peak. Walk it in
    /// strides of one frequency cell before climbing.
    void walk_ridge(double& tau, double& freq) {
        const int stride = ridge_stride();
        double prev_tau = tau, prev_freq = freq, prev_value = -1;
        for (int round = 0; round < 16 && !stop_.stop(); ++round) {
            surface s = make_surface(std::ptrdiff_t(std::lround(tau)), 0, freq, stride);
            // The candidates below are scored with an approximate correction for their
            // frequency offset, which can favour points far along the ridge. The
            // centre of each new surface needs none: a step stands only if it is
            // higher there.
            const double centre = s.at(s.tau0, freq);
            if (round > 0 && !(centre > prev_value)) {
                tau = prev_tau, freq = prev_freq;
                return;
            }
            prev_tau = tau, prev_freq = freq, prev_value = centre;
            double best = -1;
            int at = 0;
            for (int k = -s.half; k <= s.half; ++k) {
                const double df = ridge_ * k * stride;
                // Undo the loss across one block at this distance from the centre.
                const double v = s.at(s.tau0 + k * stride, freq + df) / sinc2(df * double(s.block));
                if (v > best) best = v, at = k;
            }
            tau = s.tau0 + at * stride, freq += ridge_ * at * stride;
            if (std::abs(at) <= 1) return;
        }
    }

    int ridge_stride() const {
        const double cell = 1.0 / double(pl_.n);
        return std::clamp(int(std::min(std::round(cell / std::abs(ridge_)), 1e9)), 1, std::max(1, int(pl_.n / 16)));
    }

    verdict refine(const row_stat& r, double freq, double noise, peak& q) {
        const double cell = 1.0 / double(pl_.n);
        const int gap = std::max(1, int(t_.lay.hop / 2));
        double tau = r.tau, power = 0;
        surface s;
        if (std::abs(pl_.coupling) > 0.9) walk_ridge(tau, freq);
        // Each round moves at most a few lags. A coarse cell far down a ridge needs many
        // (25 samples took 8 and was reported short of the peak): go on while the power
        // still rises, and reject a walk that never settles.
        bool settled = false;
        double last = -1;
        for (int round = 0; round < 32 && !stop_.stop(); ++round) {
            if (round >= 8 && !(power > last * (1 + 1e-6))) break;
            last = power;
            s = make_surface(std::ptrdiff_t(std::lround(tau)), 0, freq, gap);
            double best = -1, bt = tau, bf = freq;
            // The interpolator is only accurate well inside its support, so stay
            // within two lags of the centre and move the centre instead.
            for (int j = -4; j <= 4; ++j)
                for (int i = -4; i <= 4; ++i) {
                    const double tt = s.tau0 + 0.5 * i * gap;
                    const double ff = s.freq0 + 0.25 * j * cell + ridge_ * (tt - s.tau0);
                    const double v = s.at(tt, ff);
                    if (v > best) best = v, bt = tt, bf = ff;
                }
            tau = bt, freq = bf;
            const double ht = std::min(0.5 * gap, 0.2 * pl_.time_res);
            climb(s, tau, freq, power, ht, 0.2 * cell);
            if (std::abs(tau - s.tau0) <= 2.0 * gap && std::abs(freq - s.freq0) <= 0.9 * cell) {
                settled = true;
                break;
            }
        }
        if (!settled) return verdict::reject;
        // Lags more than a sample apart hold the signal nearer the interpolator's band
        // edge, where it is least accurate. Finish on unit-spaced lags.
        for (int round = 0; gap > 1 && round < 3 && !stop_.stop(); ++round) {
            s = make_surface(std::ptrdiff_t(std::lround(tau)), 0, freq, 1);
            climb(s, tau, freq, power, std::min(0.5, 0.2 * pl_.time_res), 0.1 * cell);
            if (std::abs(tau - s.tau0) <= 2.0) break;
        }
        // Not close enough for the exact pass to rescue.
        if (stop_.stopped() || !(power > 0)) return verdict::reject;
        if (noise > 0 && power < 0.75 * threshold_ * floor_under(power, noise)) return verdict::reject;
        if (gap == 1 && pl_.critically_sampled) {
            // The interpolator loses band edges, so
            // put the lag grid exactly on the peak.
            for (int round = 0; round < 3; ++round) {
                const double whole = std::floor(tau), frac = tau - whole;
                s = make_surface(std::ptrdiff_t(whole), frac, freq, 1);
                climb(s, tau, freq, power, 0.1 * pl_.time_res, 0.1 * cell);
                if (std::abs(tau - s.tau0) < 0.02) break;
            }
        }
        q.tau = tau, q.freq = freq, q.power = power;
        q.value = s.referred(tau, freq);
        q.from_total = noise <= 0;
        q.delay = std::clamp<std::ptrdiff_t>(std::ptrdiff_t(std::lround(tau)), 0, last_delay_);
        // Noise from the rows, less the signal's own sidelobes in them. The subtraction
        // may not go below what the samples hold once the signal is taken out, as a
        // correlation cell sees it (band_noise); with no rows that is the estimate.
        // Far above the threshold the rows keep some sidelobes the subtraction misses,
        // and the SNR reads low.
        q.energy = sample_energy(q.delay);
        if (noise > 0) {
            const double less = noise - power * self_noise(q);
            if (power < threshold_ * less) return verdict::reject;  // a floor only raises it
            const double band = band_noise(q);
            q.noise = std::max(less, std::min(noise, band));
            // Rows of the coarse grid read low in noise confined to the reference's band
            // (to 0.7 of it at 12 samples per symbol): block sums lose the correlation
            // across block edges. Within 6 dB of the threshold, where the fitted signal
            // hardly leaks into it, the band estimate overrules them when clearly higher.
            if (band > 1.3 * noise && power < 4 * threshold_ * noise) q.noise = std::max(q.noise, band);
        } else {
            q.noise = band_noise(q);
        }
        q.noise = std::max(q.noise, 1e-12 * power);
        q.snr = power / q.noise;
        if (q.snr < threshold_) return verdict::reject;

        // Ridge along frequency: the whole row is raised, e.g. by an impulse.
        const double row_level = double(r.level) / t_.level_bias;
        const double cells = 2.0 * t_.lay.noise_bins * double(t_.lay.blocks) / double(t_.lay.nfft);
        if (cells >= 8 && !q.from_total && power < std::min(0.5 * threshold_, 2 * cells) * row_level)
            return verdict::reject;
        if (time_ridge(q, s)) return verdict::reject;

        double st, sf;
        uncertainty(q.snr, st, sf);
        const bool inside = tau >= t_lo_ - 3 * st && tau <= t_hi_ + 3 * st &&
                            freq * pl_.fs >= f_lo_ * pl_.fs - 3 * sf &&
                            freq * pl_.fs <= f_hi_ * pl_.fs + 3 * sf;
        return inside ? verdict::detect : verdict::outside;
    }

    /// Ridge along time: power at the same frequency persists at delays where the
    /// reference itself has decorrelated, e.g. a tone against a tone-like reference.
    bool time_ridge(const peak& q, const surface& s) {
        // The table still holds the reference of the last surface. Use it if the peak
        // is close enough in frequency not to matter within one block.
        double frac = s.tau0 - std::floor(s.tau0), off = q.freq - s.freq0;
        if (std::abs(off) * double(max_block) > 0.05) retuned(0, q.freq), frac = off = 0;
        const ref_table& ref = w_.table;
        const std::size_t blocks = (pl_.n + max_block - 1) / max_block;
        const std::ptrdiff_t at = std::ptrdiff_t(std::lround(q.tau - frac)), step = pl_.ridge_step;
        // Four delays a side, step apart: one pass each if all are valid and their span
        // fits the scratch, else one at a time.
        const bool fits = step > 0 && max_block + 3 * std::size_t(step) + kernel_step <= w_.iscratch.size();
        double excess = 0;
        int count = 0;
        for (int side = -1; side <= 1; side += 2) {
            const std::ptrdiff_t nearest = at + side * step, farthest = at + side * 4 * step;
            const std::ptrdiff_t first = std::min(nearest, farthest);
            const bool grouped = fits && first >= 0 && std::max(nearest, farthest) <= last_delay_;
            if (grouped) direct_sums(t_.k, x_, ref, t_.exact_float, max_block, first, int(step), 4, w_.fine, w_);
            for (int k = 1; k <= 4; ++k) {
                const std::ptrdiff_t d = at + side * k * step;
                if (d < 0 || d > last_delay_) continue;
                std::size_t col = 0;
                if (grouped) col = std::size_t((d - first) / step);
                else direct_sums(t_.k, x_, ref, t_.exact_float, max_block, d, 1, 1, w_.fine, w_);
                const double pw = dft_power(w_.fine, col, blocks, off * double(max_block));
                excess += std::max(0.0, pw - pl_.ridge_expected[k - 1] * q.power);
                ++count;
            }
        }
        return count >= 2 && excess / count > 0.25 * q.power;
    }

    /// Rows near a detection that this chunk did not cover, checked for a higher peak.
    void check_guard(peak& best, std::ptrdiff_t d0, double noise, std::size_t& examined) {
        const layout& l = t_.lay;
        std::ptrdiff_t lo = d0, hi = d0 + l.extent();  // covered so far
        const std::ptrdiff_t group = 4 * l.hop;
        for (int round = 0; round < 4; ++round) {
            const std::ptrdiff_t want_lo = std::max<std::ptrdiff_t>(0, std::ptrdiff_t(std::floor(best.tau - guard_)));
            const std::ptrdiff_t want_hi = std::min(last_delay_, std::ptrdiff_t(std::ceil(best.tau + guard_)));
            row_stat pick[8];
            std::size_t picks = 0;
            for (; lo > want_lo && !stop_.stop(); lo -= group) guard_rows(lo - group, best, pick, picks);
            for (; hi <= want_hi && !stop_.stop(); hi += group) guard_rows(hi, best, pick, picks);
            if (picks == 0) return;
            bool moved = false;
            for (std::size_t i = 0; i < picks; ++i) {
                peak q;
                if (double(pick[i].peak) < t_.keep_coarse * best.power) break;
                if (examine(pick[i], noise, q, examined) && q.power > best.power) best = q, moved = true;
            }
            if (!moved) return;
        }
    }
    void guard_rows(std::ptrdiff_t d, const peak& best, row_stat* pick, std::size_t& picks) {
        const layout& l = t_.lay;
        for (int b = 0; b < l.bands; ++b)
            for (int f = 0; f < l.fracs; ++f) {
                direct_sums(t_.k, x_, t_.tables[std::size_t(b * l.fracs + f)], t_.exact_float, l.block, d, l.hop, 4,
                            w_.fine, w_);
                w_.rows.clear();
                transform_rows(t_, w_.fine, 4, w_, w_.rows);
                for (std::size_t c = 0; c < 4; ++c) {
                    row_stat r = w_.rows[c];
                    r.tau = double(d + std::ptrdiff_t(c) * l.hop) + double(f) / l.fracs;
                    r.band = b;
                    if (!usable(r.tau)) continue;
                    note_top(r);
                    if (double(r.peak) < t_.keep_coarse * best.power) continue;
                    // Keep the eight strongest, strongest first.
                    std::size_t at = picks < 8 ? picks++ : 8;
                    for (; at > 0 && pick[at - 1].peak < r.peak; --at)
                        if (at < 8) pick[at] = pick[at - 1];
                    if (at < 8) pick[at] = r;
                }
            }
    }

public:
    /// Noise power in a correlation cell at the peak, from the samples under the
    /// reference with the fitted signal taken out: the sum over lags of their
    /// autocorrelation times the reference's, tuned to the peak's frequency. Unlike
    /// the power left over (lag 0 alone), it is right for noise of any spectrum, e.g.
    /// noise confined to the signal's band by a receive filter. The fit is the
    /// reference at the nearest whole delay and its slope there (for the fraction of
    /// a sample); what it misses of the signal stays in, so the estimate errs high,
    /// not low. Lags up to 3 resolution cells; the cost is that many correlations.
    double band_noise(const peak& q) {
        const std::size_t n = pl_.n, lags = pl_.autocorr.size();
        cf32* const v = w_.shifted.data();
        const ring_view<T> used = x_.subview(std::size_t(q.delay), n);
        std::size_t at = 0;
        for (const auto& part : {used.first(), used.second()})
            for (const auto& s : part) {
                if constexpr (std::is_same_v<T, cs16>) v[at++] = cf32(s.re, s.im);
                else v[at++] = s;
            }
        // Least squares on u = ref * tone and d = slope * tone, then v -= a u + b d.
        const cd turn = std::polar(1.0, 2 * pi * q.freq);
        const auto each = [&](auto&& f) {
            cd tone = 1;
            for (std::size_t t = 0; t < n; ++t) {
                f(t, cd(pl_.ref[t]) * tone, cd(pl_.slope[t]) * tone);
                tone *= turn;
                if ((t & 1023) == 1023) tone /= std::abs(tone);
            }
        };
        cd xu = 0, xd = 0, du = 0;
        double uu = 0, dd = 0;
        each([&](std::size_t t, cd u, cd d) {
            const cd x(v[t]);
            xu += x * std::conj(u), xd += x * std::conj(d), du += d * std::conj(u);
            uu += std::norm(u), dd += std::norm(d);
        });
        // a uu + b du = xu, a conj(du) + b dd = xd.
        const double det = uu * dd - std::norm(du);
        cd a = xu / uu, b = 0;
        if (det > 1e-9 * uu * dd) a = (xu * dd - du * xd) / det, b = (uu * xd - std::conj(du) * xu) / det;
        double lag0 = 0;
        each([&](std::size_t t, cd u, cd d) {
            v[t] = cf32(cd(v[t]) - a * u - b * d);
            lag0 += std::norm(cd(v[t]));
        });
        double sum = lag0 / double(n);
        for (std::size_t l = 1; l < lags; ++l) {
            // Sum of v[t + l] conj(v[t]), four partial sums so the loop can vectorise.
            double re[4] = {}, im[4] = {};
            const std::size_t m = n - l;
            std::size_t t = 0;
            for (; t + 4 <= m; t += 4)
                for (int j = 0; j < 4; ++j) {
                    const cf32 x = v[t + j + l], y = v[t + j];
                    re[j] += double(x.real()) * y.real() + double(x.imag()) * y.imag();
                    im[j] += double(x.imag()) * y.real() - double(x.real()) * y.imag();
                }
            for (; t < m; ++t) {
                const cf32 x = v[t + l], y = v[t];
                re[0] += double(x.real()) * y.real() + double(x.imag()) * y.imag();
                im[0] += double(x.imag()) * y.real() - double(x.real()) * y.imag();
            }
            const cd rho = pl_.autocorr[l] * std::polar(1.0, 2 * pi * q.freq * double(l));
            const cd noise_lag = cd((re[0] + re[1]) + (re[2] + re[3]), (im[0] + im[1]) + (im[2] + im[3])) / double(m);
            sum += 2 * (noise_lag * std::conj(rho)).real();
        }
        // Truncating the lags can leave the sum a little below lag 0 alone, or below
        // zero for noise outside the reference's band; the power left over bounds it.
        return std::max(sum, std::max(q.energy - q.power, 1e-6 * q.power) / double(n));
    }

    double sample_energy(std::ptrdiff_t delay) const {
        const ring_view<T> used = x_.subview(std::size_t(delay), pl_.n);
        double sum = 0;
        for (const auto& part : {used.first(), used.second()}) {
            if constexpr (std::is_same_v<T, cs16>) {
                std::uint64_t whole = 0;
                for (const cs16& s : part) whole += std::uint32_t(s.re * s.re) + std::uint32_t(s.im * s.im);
                sum += double(whole);
            } else {
                for (const cf32& s : part) sum += std::norm(cd(s));
            }
        }
        return sum;
    }
    /// Joint Cramer-Rao bound when the ambiguity function is smooth at its peak. A
    /// reference with hard edges (a sweep, say) also has a loss linear in the offset;
    /// where that dominates, the error is that of locating a step in noise, whose rms
    /// is sqrt(26) times the offset at which the log-likelihood has dropped by 1/2.
    void uncertainty(double snr, double& time, double& freq_hz) const {
        const double drop = 1 / (2 * std::max(snr - 1, 1.0));
        const double free = 4 * pi * pi * (1 - pl_.coupling * pl_.coupling);
        // Positive root of quad * x^2 + lin * x = drop.
        const auto solve = [drop](double quad, double lin) {
            lin /= 5.1;
            return 2 * drop / (lin + std::sqrt(lin * lin + 4 * quad * drop));
        };
        const double slope = std::abs(pl_.coupling) * pl_.dur_rms / pl_.bw_rms;
        const double t = solve(free * pl_.bw_rms * pl_.bw_rms, 2 * pl_.edge);
        const double f = solve(free * pl_.dur_rms * pl_.dur_rms, 2 * pl_.edge * slope);
        // Plus an allowance for the numerical peak search: the surface model is good
        // to about 1e-4 in power, which on a flat peak is 0.01 resolution cells
        // (measured with the randomised test; it matters above about 35 dB).
        time = std::hypot(t, 0.01 * pl_.time_res);
        freq_hz = std::hypot(f, 0.003 / double(pl_.n)) * pl_.fs;
    }

private:
    const reference::data& pl_;
    const search_request& p_;
    const plan::data& t_;
    const ring_view<T>& x_;
    side_state& s_;
    worker& w_;
    stopper& stop_;
    double threshold_;
    std::ptrdiff_t last_delay_;
    double gate_ = 0, row_gate_ = 0, guard_ = 0, ridge_ = 0;
    double t_lo_ = 0, t_hi_ = 0, f_lo_ = 0, f_hi_ = 0;
};

/// Rows one side still has to visit, and the delays that count as in the window.
struct schedule {
    std::ptrdiff_t origin = 0, extent = 1;
    std::ptrdiff_t lo = 0, hi = -1;        // delays to visit, for noise as well
    std::ptrdiff_t first = 0, last = -1;   // search grid: first, first + hop, ..., last

    schedule(const plan::data& t, const search_request& p, std::size_t samples) {
        const layout& l = t.lay;
        const double room = double(samples) - double(t.ref->n);  // last usable delay
        const double half = p.time_span / 2, step = l.row_step();
        extent = l.extent();
        if (room < 0 || p.time_center + half < 0 || p.time_center - half > room) return;
        origin = std::ptrdiff_t(std::floor(p.time_center)) - extent / 2;
        // One step beyond the window, so that a peak on its edge is seen from both
        // sides; more if the window is too small to measure the noise in.
        const double reach = std::max(half + step, min_noise_rows / 2 * step);
        lo = std::ptrdiff_t(std::max(0.0, std::floor(p.time_center - reach)));
        hi = std::ptrdiff_t(std::min(room, std::ceil(p.time_center + reach)));
        const auto snap = [&](double v, bool up) {  // to the delay lattice
            const double q = (v - double(origin)) / l.hop;
            return origin + std::ptrdiff_t(up ? std::ceil(q) : std::floor(q)) * l.hop;
        };
        // Rows of delay d lie in [d, d + 1): start from the one holding the lower bound.
        first = snap(std::floor(std::max(0.0, p.time_center - half - step)), true);
        last = snap(std::min(room, p.time_center + half + step), false);
    }
    bool touches(std::ptrdiff_t j) const {
        const std::ptrdiff_t a = origin + j * extent;
        return a <= hi && a + extent > lo;
    }
    /// First rank with anything to visit; side 0 covers chunk r, side 1 chunk -r.
    std::ptrdiff_t first_rank() const {
        if (touches(0)) return 0;
        return origin > hi ? (origin - hi + extent - 1) / extent : (lo - origin) / extent;
    }
    bool active(int side, std::ptrdiff_t rank) const {
        return side == 0 ? touches(rank) : rank > 0 && touches(-rank);
    }
};

}  // namespace dsp::caf
