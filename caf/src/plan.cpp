// Plan preparation: grid layout, choice of method, reference tables.
#include "engine.hpp"

namespace dsp::caf {

namespace {

/// Leaving out the row peak and taking a median both bias the level low. Measure
/// the factor once, on synthetic white noise sent through the same code.
double calibrate_level(const plan::data& t, worker& w) {
    const layout& l = t.lay;
    const std::size_t length = t.ref->n;
    const int rows = int(round_up(std::clamp<std::size_t>(32768 / l.blocks, 32, 256), 4));
    block_sums s;
    s.stride = block_sums::stride_for(std::size_t(rows));
    s.allocate(block_sums::size_for(l.blocks, std::size_t(rows)));
    std::uint32_t state = 0x9E3779B9u;
    const auto sign = [&state] {
        state ^= state << 13, state ^= state >> 17, state ^= state << 5;
        return state & 0x80000000u ? 1.f : -1.f;
    };
    for (std::size_t b = 0; b < l.blocks; ++b) {
        const double len = double(std::min(l.block, length - b * l.block));
        const float a = float(std::sqrt(len / (2.0 * double(length))));
        for (int c = 0; c < rows; ++c) {
            s.re[b * s.stride + std::size_t(c)] = a * sign();
            s.im[b * s.stride + std::size_t(c)] = a * sign();
        }
    }
    std::vector<row_stat> st;
    transform_rows(t, s, rows, w, st);
    std::vector<float> levels;
    for (const row_stat& r : st) levels.push_back(r.level);
    return median(levels);
}

// ------------------------------------------------------------------ planning

layout make_layout(const reference::data& pl, const plan_config& p, method how) {
    layout l;
    l.how = how;
    l.freq_center = p.freq_center_hz / pl.fs;
    l.freq_span = p.freq_span_hz / pl.fs;

    // Longest power-of-two block whose loss at the window edge is acceptable. Very
    // wide windows are split into bands that each suit the shortest block.
    const double half = l.freq_span / 2;
    l.block = kernel_step;
    while (l.block * 2 <= max_block && (pl.n + 2 * l.block - 1) / (2 * l.block) >= min_blocks &&
           half * double(l.block * 2) <= max_edge_cycles)
        l.block *= 2;
    l.bands = std::max(1, int(std::ceil(half * double(l.block) / max_edge_cycles - 1e-9)));
    l.blocks = (pl.n + l.block - 1) / l.block;
    l.nfft = std::max<std::size_t>(4, next_pow2(std::size_t(std::ceil(double(l.blocks) * p.freq_oversample))));
    l.bins = int(std::ceil(half / l.bands / l.bin_width() - 1e-9));
    const int limit = int(l.nfft / 2) - 1;
    l.bins = std::min(l.bins, limit);
    l.noise_bins = std::min(limit, std::max(l.bins, int(32 * l.nfft / l.blocks)));

    const double step = pl.time_res / p.time_oversample;
    if (step >= 0.95) l.hop = int(std::min(std::floor(step + 0.05), 4096.0));
    else l.fracs = std::min(8, int(std::ceil(1 / step - 0.05)));
    if (how == method::spectral) {
        int hop = 1;
        while (hop * 2 <= l.hop && std::size_t(hop) * 8 <= l.block) hop *= 2;
        l.hop = hop;
        l.cols = int(l.block) / hop;
    } else {
        l.cols = int(round_up(std::size_t(min_noise_rows / l.fracs), 4));
    }
    return l;
}

/// The faster direct loop for int16 samples on this backend. With NEON the widening
/// int16 multiply-accumulate issues on fewer pipes than the float one, and converting
/// a block of samples once for the float loop is 1.8 times faster (measured on
/// Neoverse N2 and V3; llvm-mca predicts the same for Cortex-A72). On x86 the int16
/// loop is the faster one, by 5 to 20 %.
method direct_for(backend b) {
#if defined(__aarch64__)
    if (b == backend::simd128) return method::direct_float32;
#endif
    (void)b;
    return method::direct_int16;
}

/// Cost model, in units of one complex multiply-accumulate of the direct engine.
/// The ratio is what matters; bench/ prints the numbers to check it on a target.
method choose_method(const reference::data& pl, const plan_config& p) {
    if (p.how != method::automatic) return p.how;
    const method direct_method = direct_for(resolve(p.simd));
    const layout d = make_layout(pl, p, method::direct_int16);
    const layout s = make_layout(pl, p, method::spectral);
    const double tables_per_delay = double(d.bands) * d.fracs;
    double extent = p.typical_time_span;
    if (p.typical_time_sigma > 0) extent = std::min(extent, 2 * p.typical_time_sigma);
    const double direct_chunks = std::ceil((extent + d.hop) / double(d.extent()));
    const double direct = direct_chunks * d.cols * tables_per_delay * double(pl.n);
    const double m = 2.0 * double(s.block);
    const double fft = m * (std::log2(m) + 2) * 1.1;
    const double chunks = std::ceil((extent + s.hop) / double(s.extent()));
    const double spectral = double(s.blocks) * fft * (1 + chunks * tables_per_delay) + chunks * 4 * fft;
    return spectral < direct ? method::spectral : direct_method;
}

}  // namespace

expected<plan> plan::prepare(const reference& ref, const plan_config& c) {
    const auto begin = run_control::clock::now();
    if (!ref.data_) return {status::invalid_argument, "reference"};
    const reference::data& r = *ref.data_;
    for (double v : {c.freq_center_hz, c.freq_span_hz, c.typical_time_span, c.typical_time_sigma,
                     c.time_oversample, c.freq_oversample})
        if (!std::isfinite(v)) return {status::invalid_argument, "plan_config values must be finite"};
    if (std::abs(c.freq_center_hz) > r.fs) return {status::invalid_argument, "freq_center_hz"};
    if (c.freq_span_hz < 0 || c.freq_span_hz > r.fs) return {status::invalid_argument, "freq_span_hz"};
    if (c.time_oversample < 1 || c.time_oversample > 64) return {status::invalid_argument, "time_oversample"};
    if (c.freq_oversample < 1 || c.freq_oversample > 64) return {status::invalid_argument, "freq_oversample"};
    if (c.typical_time_span < 0 || c.typical_time_sigma < 0)
        return {status::invalid_argument, "typical_time_*"};
    if (c.threads < 1 || c.threads > 2) return {status::invalid_argument, "threads"};
    if (!available(c.simd)) return {status::invalid_argument, "simd backend not available"};

    auto d = std::make_shared<data>();
    d->ref = ref.data_;
    d->threads = c.threads;
    const layout l = d->lay = make_layout(r, c, choose_method(r, c));
    const backend simd = l.how == method::reference ? backend::reference : resolve(c.simd);
    d->k = select_kernels(simd);
    d->interp = c.fast_refinement ? interp_half_fast : interp_half;
    d->exact_float = l.how == method::direct_float32 ||
                     (l.how != method::reference && direct_for(simd) == method::direct_float32);

    const std::size_t m = 2 * l.block, count = std::size_t(l.bands * l.fracs);
    const bool spectral = l.how == method::spectral;
    if (count * r.n * 24 + (spectral ? count * l.blocks * m * 8 : 0) + l.nfft * 32 > c.limit.max_bytes)
        return {status::memory_limit, "plan"};
    d->slow = fft4(l.nfft);
    d->fast = fft4(m);
    for (int j = -l.noise_bins; j <= l.noise_bins; ++j)
        d->bin_pos.push_back(d->slow.position(std::size_t(j + int(l.nfft)) % l.nfft));
    for (int b = 0; b < l.bands; ++b)
        d->band_center.push_back(l.freq_center + l.freq_span * ((b + 0.5) / l.bands - 0.5));

    worker w;
    w.re.resize(std::max(l.nfft, m)), w.im.resize(w.re.size());
    w.power.resize(std::size_t(2 * l.noise_bins + 1));
    d->tables.resize(count);
    if (spectral) d->spec_re.resize(count * l.blocks * m), d->spec_im.resize(count * l.blocks * m);
    std::vector<cf32> base(r.n), tuned(r.n);
    std::vector<cd> big(l.fracs > 1 ? r.fft.size() : 0);
    for (int f = 0; f < l.fracs; ++f) {
        r.delayed(double(f) / l.fracs, big.data(), base.data());
        for (int b = 0; b < l.bands; ++b) {
            const std::size_t id = std::size_t(b * l.fracs + f);
            with_tone(base.data(), r.n, d->band_center[std::size_t(b)], tuned.data());
            d->tables[id].build_i16(tuned.data(), r.n);
            d->tables[id].build_f32(tuned.data(), r.n);
            if (!spectral) continue;
            const float scale = d->tables[id].fnorm / float(m);
            for (std::size_t blk = 0; blk < l.blocks; blk += 4) {
                for (std::size_t i = 0; i < m; ++i) w.re[i] = w.im[i] = splat(0);
                for (std::size_t k = 0; k < 4; ++k)
                    for (std::size_t i = 0; i < l.block; ++i) {
                        const std::size_t at = (blk + k) * l.block + i;
                        if (at >= r.n) break;
                        w.re[i][int(k)] = tuned[at].real() * scale;
                        w.im[i][int(k)] = tuned[at].imag() * scale;
                    }
                d->fast.forward(w.re.data(), w.im.data());
                for (std::size_t k = 0; k < 4 && blk + k < l.blocks; ++k)
                    for (std::size_t i = 0; i < m; ++i) {
                        d->spec_re[(id * l.blocks + blk + k) * m + i] = w.re[i][int(k)];
                        d->spec_im[(id * l.blocks + blk + k) * m + i] = -w.im[i][int(k)];
                    }
            }
        }
    }

    d->level_bias = calibrate_level(*d, w);
    const double edge = l.how == method::reference
                            ? 1 : sinc2(l.freq_span / 2 / l.bands * double(l.block));
    const double scallop = sinc2(0.5 * l.bin_width() * double(r.n));
    const double lag = r.autocorr2(l.row_step() / 2);
    d->keep_row = edge * lag;
    d->keep_coarse = edge * lag * scallop;

    plan_info& i = d->info;
    i.how = l.how, i.simd = simd, i.integration_length = r.n;
    i.block_length = l.block, i.blocks = l.blocks, i.fft_size = l.nfft, i.bands = l.bands;
    i.delay_step = l.row_step(), i.freq_step_hz = l.bin_width() * r.fs;
    i.plan_bytes = sizeof(data) + bytes_of(d->spec_re) * 2 + bytes_of(d->bin_pos) + d->slow.bytes() + d->fast.bytes();
    for (const ref_table& t : d->tables) i.plan_bytes += t.bytes();
    i.prepare_us = microseconds_since(begin);
    plan p;
    p.data_ = std::move(d);
    return p;
}

const plan_info& plan::info() const { return data_->info; }

}  // namespace dsp::caf
