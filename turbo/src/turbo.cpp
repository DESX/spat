#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>

#include "dsp/aligned.hpp"
#include "dsp/turbo.hpp"
#include "trellis.hpp"

namespace dsp::turbo {

namespace {
constexpr double ratio_limit = 1e4;  // clamp on input log-likelihood ratios
constexpr std::size_t max_block = std::size_t{1} << 24;
constexpr unsigned max_hypotheses = 1u << max_groups;

/// Everything a decode writes to, for one arithmetic type.
template <class R>
struct scratch {
    aligned_vector<R> systematic;        // block, natural order
    aligned_vector<R> tail[2];           // systematic tail of each encoder
    aligned_vector<R> parity[2][max_parity];
    aligned_vector<R> prior[2];          // a-priori input of each decoder, in its order
    aligned_vector<R> input;             // systematic plus a-priori, with tail
    aligned_vector<R> posterior;         // in the order of the decoder that ran last
    aligned_vector<R> alpha;
};
}  // namespace

struct plan::data {
    config c;  // spans cleared; contents live below
    plan_info info;
    trellis code[2];
    unsigned memory[2] = {};
    bool terminated[2] = {};
    std::vector<std::uint32_t> interleaver;
    std::vector<slot> layout;
    double to_ratio = 1;  // metric to log-likelihood ratio, positive = 0
    double extrinsic = 1;
    unsigned groups = 0;
    siso_fn<float> simd[2] = {};
    bool reference = false;  // double precision, scalar
};

struct workspace::data {
    std::shared_ptr<const plan::data> owner;
    scratch<float> f;
    scratch<double> d;
    std::vector<std::uint8_t> bits, best;
    std::vector<float> reliability, best_reliability;
    std::size_t bytes = 0;
};
workspace::workspace(std::unique_ptr<data> d) : data_(std::move(d)) {}
workspace::~workspace() = default;
workspace::workspace(workspace&&) noexcept = default;
workspace& workspace::operator=(workspace&&) noexcept = default;
std::size_t workspace::bytes() const { return data_ ? data_->bytes : 0; }

const char* to_string(verdict v) {
    switch (v) {
        case verdict::accepted: return "accepted";
        case verdict::crc_failed: return "crc_failed";
        case verdict::converged: return "converged";
        case verdict::unconverged: return "unconverged";
        case verdict::no_information: return "no_information";
    }
    return "unknown";
}

std::vector<slot> make_layout(const config& c, span<const std::uint8_t> keep_first,
                              span<const std::uint8_t> keep_second) {
    using stream = slot::stream;
    std::vector<slot> out;
    std::size_t seen[2] = {};
    const auto parity = [&](int encoder, std::size_t step, bool tail) {
        const span<const std::uint8_t> keep = encoder ? keep_second : keep_first;
        const unsigned count = encoder ? c.second.parity_count : c.first.parity_count;
        for (unsigned j = 0; j < count; ++j) {
            const bool send = tail || keep.empty() || keep[seen[encoder]++ % keep.size] != 0;
            if (send)
                out.push_back({encoder ? stream::parity_second : stream::parity_first, std::uint8_t(j), 0,
                               std::uint32_t(step)});
        }
    };
    for (std::size_t k = 0; k < c.block_size; ++k) {
        out.push_back({stream::systematic, 0, 0, std::uint32_t(k)});
        parity(0, k, false), parity(1, k, false);
    }
    if (c.ending != termination::none)
        for (std::size_t k = c.block_size; k < c.block_size + c.first.memory; ++k)
            out.push_back({stream::systematic, 0, 0, std::uint32_t(k)}), parity(0, k, true);
    if (c.ending == termination::both)
        for (std::size_t k = c.block_size; k < c.block_size + c.second.memory; ++k)
            out.push_back({stream::systematic_interleaved, 0, 0, std::uint32_t(k)}), parity(1, k, true);
    return out;
}

expected<plan> plan::prepare(const config& c) {
    const auto begin = run_control::clock::now();
    const auto bad = [](const char* what) { return expected<plan>(status::invalid_argument, what); };
    if (c.block_size < 8 || c.block_size > max_block) return bad("block_size");
    for (const constituent* e : {&c.first, &c.second}) {
        if (e->memory < 1 || e->memory > max_memory) return bad("constituent.memory");
        const std::uint32_t mask = (2u << e->memory) - 1;
        if (!(e->feedback & 1) || (e->feedback & ~mask)) return bad("constituent.feedback");
        if (e->parity_count < 1 || e->parity_count > max_parity) return bad("constituent.parity_count");
        for (unsigned j = 0; j < e->parity_count; ++j)
            if (e->parity[j] == 0 || (e->parity[j] & ~mask)) return bad("constituent.parity");
    }
    for (double v : {c.code_rate, c.metric_scale, c.extrinsic_scale, c.reliability_target})
        if (!std::isfinite(v)) return bad("config values must be finite");
    if (!(c.metric_scale > 0)) return bad("metric_scale");
    if (c.extrinsic_scale < 0 || c.extrinsic_scale > 2) return bad("extrinsic_scale");
    if (c.max_iterations < 1 || c.max_iterations > 10000) return bad("max_iterations");
    if (c.rule == convergence::stable_decisions && c.stable_count < 1) return bad("stable_count");
    if (c.rule == convergence::mean_reliability && c.reliability_target <= 0) return bad("reliability_target");
    if (c.crc.width > 64 || c.crc.width >= c.block_size) return bad("crc.width");
    if (c.crc.width && c.crc.width < 64) {
        const std::uint64_t over = ~((std::uint64_t{1} << c.crc.width) - 1);
        if ((c.crc.polynomial | c.crc.initial | c.crc.final_xor) & over) return bad("crc values exceed crc.width");
    }
    if (c.crc.width && c.crc.polynomial == 0) return bad("crc.polynomial");
    if (c.crc.width && c.crc.reflect_in && (c.block_size - c.crc.width) % 8) return bad("crc.reflect_in needs whole bytes");
    if (c.inversion.groups > max_groups) return bad("inversion.groups");
    if (c.inversion.groups && c.inversion.ranked_count < 1) return bad("inversion.ranked_count");
    if (!available(c.simd)) return bad("simd backend not available");
    if (!c.interleaver.data || c.interleaver.size != c.block_size) return bad("interleaver");
    if (c.layout.empty() || !c.layout.data || c.layout.size > 64 * max_block) return bad("layout");
    if (double(c.block_size) * 8 + double(c.layout.size) * sizeof(slot) > double(c.limit.max_bytes))
        return {status::memory_limit, "plan"};

    std::vector<bool> used(c.block_size);
    for (std::uint32_t v : c.interleaver) {
        if (v >= c.block_size || used[v]) return bad("interleaver is not a permutation");
        used[v] = true;
    }
    auto d = std::make_shared<data>();
    d->terminated[0] = c.ending != termination::none;
    d->terminated[1] = c.ending == termination::both;
    d->memory[0] = c.first.memory, d->memory[1] = c.second.memory;
    const std::size_t first_end = c.block_size + (d->terminated[0] ? c.first.memory : 0);
    const std::size_t second_end = c.block_size + (d->terminated[1] ? c.second.memory : 0);
    for (const slot& s : c.layout) {
        using stream = slot::stream;
        const bool one = s.what == stream::systematic || s.what == stream::parity_first;
        if (s.what > stream::ignored) return bad("layout: stream");
        if (s.what == stream::ignored) continue;
        if (s.step >= (one ? first_end : second_end)) return bad("layout: step");
        if (s.what == stream::parity_first && s.index >= c.first.parity_count) return bad("layout: index");
        if (s.what == stream::parity_second && s.index >= c.second.parity_count) return bad("layout: index");
        if (c.inversion.groups && s.group >= c.inversion.groups) return bad("layout: group");
    }
    const double rate = double(c.block_size) / double(c.layout.size);
    if (c.code_rate != 0 && std::abs(rate / c.code_rate - 1) > 0.02) return bad("code_rate does not match the layout");

    d->c = c;
    d->c.interleaver = {}, d->c.layout = {};
    d->interleaver.assign(c.interleaver.begin(), c.interleaver.end());
    d->layout.assign(c.layout.begin(), c.layout.end());
    d->code[0] = trellis(c.first), d->code[1] = trellis(c.second);
    d->to_ratio = c.sign == metric_sign::positive_is_zero ? c.metric_scale : -c.metric_scale;
    d->extrinsic = c.extrinsic_scale > 0 ? c.extrinsic_scale : c.algo == algorithm::log_map ? 1 : 0.75;
    d->groups = c.inversion.groups;
    const backend simd = resolve(c.simd);
    d->reference = simd == backend::reference;
    for (int i = 0; i < 2; ++i) {
        d->simd[i] = siso_simd(d->code[i].states);
        if (c.fixed_point && c.algo == algorithm::max_log && !d->reference)
            if (const siso_fn<float> f = siso_i16(d->code[i])) d->simd[i] = f;
        if (!d->simd[i]) d->simd[i] = siso_scalar<float>;
    }
    plan_info& i = d->info;
    i.metrics = c.layout.size, i.payload_bits = c.block_size - c.crc.width;
    i.states = unsigned(std::max(d->code[0].states, d->code[1].states));
    i.code_rate = rate;
    // There is no wider version: eight states do not fill an eight-lane vector.
    i.simd = d->reference ? backend::reference : backend::simd128;
    i.plan_bytes = sizeof(data) + bytes_of(d->interleaver) + bytes_of(d->layout);
    i.prepare_us = microseconds_since(begin);
    plan p;
    p.data_ = std::move(d);
    return p;
}

const plan_info& plan::info() const { return data_->info; }

namespace {

template <class R>
std::size_t allocate(scratch<R>& s, const plan::data& p) {
    const std::size_t n = p.c.block_size;
    std::size_t steps = n, states = 0;
    for (int e = 0; e < 2; ++e) {
        const std::size_t end = n + p.memory[e];
        steps = std::max(steps, end);
        states = std::max(states, (end + 1) * p.code[e].states);
        s.tail[e].resize(p.memory[e]);
        for (unsigned j = 0; j < p.code[e].parities; ++j) s.parity[e][j].resize(end);
        s.prior[e].resize(n);
    }
    s.systematic.resize(n);
    s.input.resize(steps);
    s.posterior.resize(n);
    s.alpha.resize(states);
    std::size_t bytes = bytes_of(s.systematic) + bytes_of(s.input) + bytes_of(s.posterior) + bytes_of(s.alpha);
    for (int e = 0; e < 2; ++e) {
        bytes += bytes_of(s.tail[e]) + bytes_of(s.prior[e]);
        for (const auto& v : s.parity[e]) bytes += bytes_of(v);
    }
    return bytes;
}

template <class R>
class decoder {
public:
    decoder(const plan::data& p, scratch<R>& s, workspace::data& ws) : p_(p), s_(s), ws_(ws), n_(p.c.block_size) {}

    /// Sort the metrics into streams, with the sign of hypothesis h applied on the way.
    template <class T>
    status load(const ring_view<T>& x, std::uint32_t h, bool& silent) {
        level_known_[0] = level_known_[1] = false;
        std::fill(s_.systematic.begin(), s_.systematic.end(), R(0));
        for (int e = 0; e < 2; ++e) {
            std::fill(s_.tail[e].begin(), s_.tail[e].end(), R(0));
            for (auto& v : s_.parity[e]) std::fill(v.begin(), v.end(), R(0));
        }
        R factor[max_groups];
        for (unsigned g = 0; g < max_groups; ++g) factor[g] = R((h >> g) & 1 ? -p_.to_ratio : p_.to_ratio);
        bool finite = true;
        R any = 0;
        const slot* at = p_.layout.data();
        for (const auto& part : {x.first(), x.second()})
            for (const T& raw : part) {
                const slot& q = *at++;
                if (q.what == slot::stream::ignored) continue;
                const R v = R(raw) * factor[p_.groups ? q.group : 0];
                if constexpr (std::is_floating_point_v<T>) finite &= std::abs(raw) <= std::numeric_limits<T>::max();
                R* to = nullptr;
                switch (q.what) {
                    case slot::stream::systematic:
                        to = q.step < n_ ? &s_.systematic[q.step] : &s_.tail[0][q.step - n_];
                        break;
                    case slot::stream::systematic_interleaved:
                        to = q.step < n_ ? &s_.systematic[p_.interleaver[q.step]] : &s_.tail[1][q.step - n_];
                        break;
                    case slot::stream::parity_first: to = &s_.parity[0][q.index][q.step]; break;
                    default: to = &s_.parity[1][q.index][q.step]; break;
                }
                *to += std::clamp(v, R(-ratio_limit), R(ratio_limit));
                any = std::max(any, std::abs(v));
            }
        silent = any == 0;
        return finite ? status::ok : status::non_finite_input;
    }

    /// Plausibility of the loaded metrics: best path metrics of both codes, max-log.
    double score() {
        for (auto& v : s_.prior) std::fill(v.begin(), v.end(), R(0));
        return double(half(0, true)) + double(half(1, true));
    }

    struct progress {
        status code = status::ok;
        unsigned halves = 0, stable = 0;
        bool crc_ok = false, converged = false;
        double mean = 0;
        std::uint64_t received = 0, computed = 0;
    };

    /// Iterate on the loaded metrics until the CRC passes, the convergence rule is met
    /// or the limit is reached. Leaves bits and reliabilities in the workspace.
    progress iterate(const run_control& control) {
        progress g;
        for (auto& v : s_.prior) std::fill(v.begin(), v.end(), R(0));
        const R damp = R(p_.extrinsic);
        for (unsigned h = 0; h < 2 * p_.c.max_iterations; ++h) {
            g.code = control.poll();
            if (g.code != status::ok) return g;
            const int e = int(h & 1);
            half(e, false);
            // What this decoder learnt beyond its input is the other one's prior.
            bool changed = h == 0;
            double sum = 0;
            for (std::size_t i = 0; i < n_; ++i) {
                const std::size_t natural = e ? p_.interleaver[i] : i;
                const R l = s_.posterior[i], extrinsic = damp * (l - s_.input[i]);
                const std::uint8_t bit = l < 0;
                changed |= bit != ws_.bits[natural];
                ws_.bits[natural] = bit;
                ws_.reliability[natural] = float(l);
                sum += std::abs(double(l));
                if (e) s_.prior[0][natural] = extrinsic;
                else s_.posterior[i] = extrinsic;  // parked until reordered below
            }
            if (!e)
                for (std::size_t i = 0; i < n_; ++i) s_.prior[1][i] = s_.posterior[p_.interleaver[i]];
            g.halves = h + 1;
            g.stable = changed ? 0 : g.stable + 1;
            g.mean = sum / double(n_);
            if (p_.c.crc.width) {
                check_crc(g);
                if (g.crc_ok) return g;
            }
            g.converged = (p_.c.rule == convergence::stable_decisions && g.stable >= p_.c.stable_count) ||
                          (p_.c.rule == convergence::mean_reliability && g.mean >= p_.c.reliability_target);
            if (g.converged) return g;
        }
        return g;
    }

private:
    R half(int e, bool forward_only) {
        for (std::size_t i = 0; i < n_; ++i)
            s_.input[i] = s_.systematic[e ? p_.interleaver[i] : i] + s_.prior[e][i];
        const std::size_t steps = n_ + (p_.terminated[e] ? p_.memory[e] : 0);
        for (std::size_t i = n_; i < steps; ++i) s_.input[i] = s_.tail[e][i - n_];
        siso_args<R> a;
        a.t = &p_.code[e];
        a.steps = steps, a.info_steps = n_;
        a.terminated = p_.terminated[e];
        a.exact = p_.c.algo == algorithm::log_map && !forward_only;
        a.input = s_.input.data();
        for (unsigned j = 0; j < p_.code[e].parities; ++j) a.parity[j] = s_.parity[e][j].data();
        a.posterior = forward_only ? nullptr : s_.posterior.data();
        a.alpha = s_.alpha.data();
        if constexpr (std::is_same_v<R, float>) {
            if (p_.c.fixed_point) {  // the parities' level is the same every iteration
                if (!level_known_[e]) parity_stats(p_.code[e], steps, a.parity, level_[e]), level_known_[e] = true;
                a.parity_level = level_[e];
            }
            return p_.simd[e](a);
        }
        else return siso_scalar(a);
    }

    void check_crc(progress& g) const {
        const crc_config& c = p_.c.crc;
        const std::size_t payload = n_ - c.width;
        g.received = 0;
        for (unsigned i = 0; i < c.width; ++i) {
            const std::uint64_t bit = ws_.bits[payload + i];
            g.received |= bit << (c.most_significant_first ? c.width - 1 - i : i);
        }
        g.computed = compute_crc({ws_.bits.data(), payload}, c);
        g.crc_ok = g.received == g.computed;
        // With initial value and final xor 0 an all-zero block passes any CRC, and a
        // decoder that has lost its inputs (say, all rounded to 0) produces one. Then it
        // needs evidence of its own: most systematic metrics must favour 0, as they do
        // for a sent all-zero block at any SNR the code can decode (85 % or more), not
        // for other data (half).
        if (g.crc_ok && g.received == 0 && c.initial == 0 && c.final_xor == 0 &&
            std::all_of(ws_.bits.begin(), ws_.bits.begin() + std::ptrdiff_t(payload), [](std::uint8_t b) { return b == 0; })) {
            std::size_t zero = 0, signed_ = 0;
            for (const R v : s_.systematic) zero += v > 0, signed_ += v != 0;
            g.crc_ok = signed_ > 0 && double(zero) >= 0.7 * double(signed_);
        }
    }

    const plan::data& p_;
    scratch<R>& s_;
    workspace::data& ws_;
    std::size_t n_;
    float level_[2][2] = {};  // parity_stats of each code's parities, since the last load
    bool level_known_[2] = {};
};

template <class R, class T>
result decode_with(const plan::data& p, scratch<R>& s, const ring_view<T>& x, const outputs& out,
                   const run_control& control, workspace::data& ws, result r) {
    const std::size_t n = p.c.block_size, payload = p.info.payload_bits;
    decoder<R> dec(p, s, ws);
    const unsigned count = 1u << p.groups;
    const bool crc = p.c.crc.width != 0;

    std::uint32_t order[max_hypotheses] = {};
    bool silent = false;
    const auto stop = [&](status code, const char* why) { r.code = code, r.message = why; };
    const status loaded = dec.load(x, 0, silent);
    if (loaded != status::ok) return stop(loaded, "metrics"), r;
    if (silent) {
        r.classification = verdict::no_information;
        return r;
    }
    if (count > 1) {
        double score[max_hypotheses];
        for (std::uint32_t h = 0; h < count; ++h) {
            if (const status c = control.poll(); c != status::ok) return stop(c, "stopped early"), r;
            if (h) dec.load(x, h, silent);
            score[h] = dec.score();
            order[h] = h;
        }
        std::sort(order, order + count, [&](std::uint32_t a, std::uint32_t b) {
            return score[a] != score[b] ? score[a] > score[b] : a < b;
        });
    }
    const unsigned ranked = p.groups ? std::min(count, p.c.inversion.ranked_count) : 1;
    const unsigned tries = crc && p.groups && p.c.inversion.exhaustive_fallback ? count : ranked;

    bool any = false;
    for (unsigned i = 0; i < tries; ++i) {
        if (count > 1) dec.load(x, order[i], silent);
        const auto g = dec.iterate(control);
        r.stats.total_half_iterations += g.halves;
        if (g.halves) ++r.stats.hypotheses_tried;
        // Keep the most confident result, unless one passes its CRC.
        if (g.halves && (!any || g.crc_ok || g.mean > double(r.mean_reliability))) {
            any = true;
            r.hypothesis = order[i];
            r.half_iterations = g.halves, r.stable_half_iterations = g.stable;
            r.mean_reliability = float(g.mean);
            r.received_crc = g.received, r.computed_crc = g.computed;
            r.classification = g.crc_ok ? verdict::accepted : crc ? verdict::crc_failed
                               : g.converged ? verdict::converged : verdict::unconverged;
            ws.best.swap(ws.bits);
            ws.best_reliability.swap(ws.reliability);
        }
        if (g.code != status::ok) {
            stop(g.code, "stopped early");
            break;
        }
        if (g.crc_ok) break;
    }
    if (!any) return r;
    if (out.candidate.size) std::copy_n(ws.best.begin(), payload, out.candidate.data);
    if (out.accepted.size && r.classification == verdict::accepted) std::copy_n(ws.best.begin(), payload, out.accepted.data);
    const float sign = p.c.sign == metric_sign::positive_is_zero ? 1.f : -1.f;
    if (out.reliabilities.size)
        for (std::size_t i = 0; i < n; ++i) out.reliabilities[i] = sign * ws.best_reliability[i];
    return r;
}

template <class T>
result decode_any(const plan::data& p, const ring_view<T>& x, const outputs& out, const run_control& control,
                  workspace::data* ws) {
    const auto begin = run_control::clock::now();
    result r;
    r.stats.used = p.info.simd;
    const auto fail = [&](status s, const char* why) {
        r.code = s, r.message = why;
        return r;
    };
    if (!ws || ws->owner.get() != &p) return fail(status::invalid_argument, "workspace belongs to another plan");
    r.stats.workspace_bytes = ws->bytes;
    const auto fits = [](std::size_t size, std::size_t need) { return size == 0 || size >= need; };
    if (!fits(out.candidate.size, p.info.payload_bits)) return fail(status::invalid_argument, "outputs.candidate is too small");
    if (!fits(out.accepted.size, p.info.payload_bits)) return fail(status::invalid_argument, "outputs.accepted is too small");
    if (!fits(out.reliabilities.size, p.c.block_size)) return fail(status::invalid_argument, "outputs.reliabilities is too small");
    if (x.size() < p.info.metrics) return fail(status::insufficient_input, "metrics");
    const ring_view<T> used = x.subview(0, p.info.metrics);
    r = p.reference ? decode_with(p, ws->d, used, out, control, *ws, r) : decode_with(p, ws->f, used, out, control, *ws, r);
    r.stats.execute_us = microseconds_since(begin);
    return r;
}

}  // namespace

expected<workspace> plan::make_workspace(const limits& limit) const {
    const std::size_t n = data_->c.block_size, real = data_->reference ? 8 : 4;
    const std::size_t estimate = (n + 16) * (real * (2 * 2 * max_parity + 6 + data_->info.states) + 12);
    if (estimate > limit.max_bytes) return {status::memory_limit, "workspace"};
    auto d = std::make_unique<workspace::data>();
    d->owner = data_;
    d->bytes = sizeof(workspace::data) + (data_->reference ? allocate(d->d, *data_) : allocate(d->f, *data_));
    d->bits.resize(n), d->best.resize(n);
    d->reliability.resize(n), d->best_reliability.resize(n);
    d->bytes += 2 * n * (1 + sizeof(float));
    return workspace(std::move(d));
}

result plan::decode(ring_view<float> m, const outputs& o, const run_control& c, workspace& ws) const {
    return decode_any(*data_, m, o, c, ws.data_.get());
}
result plan::decode(ring_view<std::int16_t> m, const outputs& o, const run_control& c, workspace& ws) const {
    return decode_any(*data_, m, o, c, ws.data_.get());
}

}  // namespace dsp::turbo
