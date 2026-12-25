// Public search entry points: request checks, scheduling over one or two threads,
// and assembling the result.
#include "detector.hpp"
#include "pair_runner.hpp"

namespace dsp::caf {

namespace {

const char* check(const search_request& p) {
    for (double v : {p.time_center, p.time_span, p.min_snr_db, p.time_prior_sigma, p.freq_prior_sigma_hz,
                     p.guard_samples})
        if (!std::isfinite(v)) return "request values must be finite";
    if (std::abs(p.time_center) > 1e15) return "time_center";
    if (p.time_span < 0 || p.time_span > 1e15) return "time_span";
    if (std::abs(p.min_snr_db) > 200) return "min_snr_db";
    if (p.time_prior_sigma < 0) return "time_prior_sigma";
    if (p.freq_prior_sigma_hz < 0) return "freq_prior_sigma_hz";
    if (p.guard_samples > 1e12) return "guard_samples";
    return nullptr;
}

}  // namespace

// ----------------------------------------------------------------- public API

struct workspace::data {
    std::shared_ptr<const plan::data> owner;
    worker w[2];
    side_state side[2];
    std::unique_ptr<pair_runner> pair;
    std::size_t bytes = 0;
};
workspace::workspace(std::unique_ptr<data> d) : data_(std::move(d)) {}
workspace::~workspace() = default;
workspace::workspace(workspace&&) noexcept = default;
workspace& workspace::operator=(workspace&&) noexcept = default;
std::size_t workspace::bytes() const { return data_ ? data_->bytes : 0; }

const char* to_string(method m) {
    switch (m) {
        case method::automatic: return "automatic";
        case method::reference: return "reference";
        case method::direct_int16: return "direct_int16";
        case method::direct_float32: return "direct_float32";
        case method::spectral: return "spectral";
    }
    return "unknown";
}
bool parse(std::string_view name, method& out) {
    for (method m : {method::automatic, method::reference, method::direct_int16, method::direct_float32,
                     method::spectral})
        if (name == to_string(m)) return out = m, true;
    return false;
}
const char* to_string(outcome o) {
    switch (o) {
        case outcome::no_detection: return "no_detection";
        case outcome::detection: return "detection";
        case outcome::widen: return "widen";
    }
    return "unknown";
}

expected<workspace> plan::make_workspace(const limits& limit) const {
    const worker_sizes z(*data_);
    if (z.bytes() > limit.max_bytes / std::size_t(data_->threads)) return {status::memory_limit, "workspace"};
    auto d = std::make_unique<workspace::data>();
    d->owner = data_;
    for (int i = 0; i < data_->threads; ++i) allocate(d->w[i], z), d->bytes += bytes_used(d->w[i]);
    for (side_state& s : d->side) s.levels.reserve(noise_history);
    // With one thread the second side still needs its own list of undecided rows.
    if (data_->threads == 1) d->w[1].waiting.reserve(d->w[0].waiting.capacity());
    d->bytes += sizeof(workspace::data) + 2 * noise_history * sizeof(float);
    if (data_->threads == 2) d->pair = std::make_unique<pair_runner>();
    return workspace(std::move(d));
}

grid plan::geometry(const search_request& p, std::size_t sample_count) const {
    grid g;
    const layout& l = data_->lay;
    const double fs = data_->ref->fs;
    g.delay_step = l.row_step();
    g.freq_step_hz = l.bin_width() * fs;
    g.freq_count = std::size_t(2 * l.bins + 1) * std::size_t(l.bands);
    g.freq_start_hz = data_->band_center.front() * fs - l.bins * g.freq_step_hz;
    if (check(p)) return g;
    const schedule s(*data_, p, sample_count);
    g.delay_start = double(s.first);
    if (s.last >= s.first) g.delay_count = std::size_t((s.last - s.first) / l.hop + 1) * std::size_t(l.fracs);
    return g;
}

namespace {

template <class T>
search_result run(const plan::data& t, grid g, ring_view<T> x, const search_request& p,
                  workspace::data* ws) {
    const layout& l = t.lay;
    const reference::data& ref = *t.ref;
    search_result res;
    const auto fail = [&](status s, const char* why) {
        res.code = s, res.message = why;
        return res;
    };
    const bool as_float = l.how == method::direct_float32 || !std::is_same_v<T, cs16>;
    res.stats.used = l.how == method::direct_int16 && as_float ? method::direct_float32 : l.how;
    if (!ws || ws->owner.get() != &t) return fail(status::invalid_argument, "workspace belongs to another plan");
    res.stats.workspace_bytes = ws->bytes;
    if (const char* why = check(p)) return fail(status::invalid_argument, why);
    res.searched = g;
    if (p.surface.data) {
        if (p.policy != peak_policy::strongest || l.bands != 1)
            return fail(status::invalid_argument, "surface needs peak_policy::strongest and one band");
        if (p.surface.size < g.delay_count * g.freq_count) return fail(status::invalid_argument, "surface is too small");
    }

    const schedule plan_(t, p, x.size());
    const double room = double(x.size()) - double(ref.n);
    if (p.time_center - p.time_span / 2 < 0 || p.time_center + p.time_span / 2 > room)
        res.flags |= flag_window_clipped;
    if (plan_.hi < plan_.lo || room < 0)
        return fail(status::insufficient_input, "no delay in the window has a full integration length");
    if (!std::is_same_v<T, cs16>) {
        // Reads can go a little past the window: whole chunks, FFT segments, the guard
        // region, refinement. Check that margin too, and end the view there.
        const double margin = double(plan_.extent) + double(2 * max_block) + double(ref.n / 16) +
                              (p.guard_samples >= 0 ? p.guard_samples : 8 * ref.time_res);
        const double from = std::max(0.0, double(plan_.lo) - margin);
        const double to = std::min(double(x.size()), double(plan_.hi) + double(ref.n) + margin);
        x = x.subview(0, std::size_t(to));
        const double top = largest(x, std::size_t(from), x.size());
        if (std::isinf(top)) return fail(status::non_finite_input, "samples");
        if (top > 1e12) return fail(status::invalid_argument, "samples exceed 1e12");
    }

    for (side_state& s : ws->side) s.reset();
    ws->w[0].waiting.clear(), ws->w[1].waiting.clear();
    stopper stops[2] = {stopper(p.control), stopper(p.control)};
    const bool pair = t.threads == 2;
    worker& near = ws->w[0];
    worker& far = pair ? ws->w[1] : near;
    spectral_engine<T> spec0(x, t, plan_.origin, near), spec1(x, t, plan_.origin, far);

    const auto visit = [&](int side, std::ptrdiff_t rank) {
        worker& w = side == 0 ? near : far;
        stopper& stop = stops[pair ? side : 0];
        spectral_engine<T>& spec = side == 0 ? spec0 : spec1;
        if (!plan_.active(side, rank) || stop.stop()) return;
        const std::ptrdiff_t j = side == 0 ? rank : -rank, d0 = plan_.origin + j * plan_.extent;
        if (l.how == method::spectral) spec.load(j, side);
        w.rows.clear();
        for (int b = 0; b < l.bands; ++b)
            for (int f = 0; f < l.fracs; ++f) {
                const int id = b * l.fracs + f;
                float** surface = nullptr;
                if (p.surface.data) {
                    surface = w.surface_rows.data();
                    for (int c = 0; c < l.cols; ++c) {
                        const std::ptrdiff_t d = d0 + std::ptrdiff_t(c) * l.hop;
                        const std::size_t row = std::size_t((d - plan_.first) / l.hop * l.fracs + f);
                        surface[c] = d >= plan_.first && d <= plan_.last
                                         ? p.surface.data + row * g.freq_count : nullptr;
                    }
                }
                const std::size_t begin = w.rows.size();
                if (l.how == method::reference) {
                    reference_rows(t, x, b, f, d0, w, stop, w.rows, surface);
                } else {
                    if (l.how == method::spectral) spec.sums(id, w.sums, stop);
                    else direct_sums(t.k, x, t.tables[std::size_t(id)], as_float, l.block, d0, l.hop, l.cols,
                                     w.sums, w, &stop);
                    if (!stop.stopped()) transform_rows(t, w.sums, l.cols, w, w.rows, surface);
                }
                if (stop.stopped()) return;
                for (int c = 0; c < l.cols; ++c) {
                    row_stat& r = w.rows[begin + std::size_t(c)];
                    r.tau = double(d0 + std::ptrdiff_t(c) * l.hop) + double(f) / l.fracs;
                    r.band = b;
                }
            }
        // Undecided rows belong to the side, not the thread.
        if (!pair && side == 1) near.waiting.swap(ws->w[1].waiting);
        detector<T>(t, x, p, ws->side[side], w, stop)
            .consume(w.rows, d0, plan_.first, plan_.last, !plan_.active(side, rank + 1));
        if (!pair && side == 1) near.waiting.swap(ws->w[1].waiting);
    };

    // Both sides advance in step, rank by rank, so the outcome is the same with one
    // thread or two.
    const auto done = [&] {
        return stops[0].stopped() || stops[1].stopped() ||
               (p.policy == peak_policy::first_detection && (ws->side[0].found || ws->side[1].found));
    };
    for (std::ptrdiff_t rank = plan_.first_rank();; ++rank) {
        if (!plan_.active(0, rank) && !plan_.active(1, rank) && rank > 0) break;
        const auto near_side = [&] { visit(0, rank); };
        const auto far_side = [&] { visit(1, rank); };
        if (pair && plan_.active(0, rank) && plan_.active(1, rank)) ws->pair->run(near_side, far_side);
        else near_side(), far_side();
        if (done()) break;
        if (rank == 0) {
            side_state& s = ws->side[1];
            s = ws->side[0];  // levels fit in reserved storage, so this does not allocate
            s.rows = s.candidates = 0;
            if (pair && l.how == method::spectral) {
                const segment_ring& from = near.rings[0];
                std::copy(from.tag.begin(), from.tag.end(), far.rings[0].tag.begin());
                std::copy(from.re.begin(), from.re.end(), far.rings[0].re.begin());
                std::copy(from.im.begin(), from.im.end(), far.rings[0].im.begin());
            }
        }
    }

    const side_state &a = ws->side[0], &b = ws->side[1];
    for (const stopper& s : stops)
        if (s.stopped()) res.code = s.code(), res.message = "stopped early";
    res.stats.hypotheses = a.rows + b.rows;
    res.stats.candidates = a.candidates + b.candidates;
    if (a.capped || b.capped) res.flags |= flag_capped;
    detector<T> det(t, x, p, ws->side[0], near, stops[0]);
    res.noise_power = std::max(0.0, det.noise_level());
    const auto stronger = [](bool ha, const peak& pa, bool hb, const peak& pb) {
        return ha && (!hb || pa.power >= pb.power) ? &pa : hb ? &pb : nullptr;
    };
    const peak* q = stronger(a.found, a.best, b.found, b.best);
    const peak* h = stronger(a.hinted, a.hint, b.hinted, b.hint);
    res.state = q ? outcome::detection : outcome::no_detection;
    // A detection close to a much stronger peak just outside the window is most
    // likely that peak's sidelobe: point at the peak instead.
    if (q && h) {
        const double guard = p.guard_samples >= 0 ? p.guard_samples : 8 * ref.time_res;
        if (h->power >= 4 * q->power && std::abs(h->tau - q->tau) <= guard &&
            std::abs(h->freq - q->freq) * double(ref.n) <= 4)
            q = nullptr;
    }
    if (!q) {
        q = h;
        if (!q) return res;
        res.state = outcome::widen;
    }
    res.delay = q->tau;
    res.freq_hz = q->freq * ref.fs;
    res.amplitude = q->value / std::sqrt(ref.energy);
    res.snr_db = 10 * std::log10(q->snr);
    res.noise_power = q->noise;
    if (q->from_total) res.flags |= flag_noise_from_total;
    if (std::abs(ref.coupling) > 0.9) res.flags |= flag_ridge;
    const double energy = q->energy;
    res.correlation = energy > 0 ? std::min(1.0, std::sqrt(q->power / energy)) : 0;
    det.uncertainty(q->snr, res.delay_sigma, res.freq_sigma_hz);
    float second = 0;
    for (const side_state* s : {&a, &b})
        for (std::size_t i = 0; i < s->tops; ++i)
            if (std::abs(s->top[i].tau - q->tau) > 1.5 * ref.time_res) second = std::max(second, s->top[i].peak);
    if (second > 0) res.peak_ratio = q->power / double(second);
    if (second > 0 && res.peak_ratio < 2) res.flags |= flag_ambiguous;
    return res;
}

}  // namespace

search_result plan::search(ring_view<cs16> x, const search_request& p, workspace& ws) const {
    const auto begin = run_control::clock::now();
    search_result r = run(*data_, geometry(p, x.size()), x, p, ws.data_.get());
    r.stats.execute_us = microseconds_since(begin);
    return r;
}
search_result plan::search(ring_view<cf32> x, const search_request& p, workspace& ws) const {
    const auto begin = run_control::clock::now();
    search_result r = run(*data_, geometry(p, x.size()), x, p, ws.data_.get());
    r.stats.execute_us = microseconds_since(begin);
    return r;
}

}  // namespace dsp::caf
