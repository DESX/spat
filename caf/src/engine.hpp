// Correlation engines: everything between the samples and the per-delay row
// statistics the detector works on.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "dsp/detail/fft.hpp"
#include "kernels.hpp"
#include "reference.hpp"

namespace dsp::caf {

using namespace detail;
using cd = std::complex<double>;

constexpr double pi = 3.14159265358979323846;
constexpr std::size_t max_block = 512;       // longest coherent block, samples
constexpr std::size_t min_blocks = 64;       // wanted blocks per integration
constexpr double max_edge_cycles = 0.1845;   // sinc^2 of this is 0.891, a 0.5 dB loss
constexpr int min_noise_rows = 32;           // rows wanted before any decision
constexpr std::size_t noise_history = 1024;  // rows in the running noise median
constexpr std::size_t max_candidates = 16;   // refined per chunk, best first
constexpr std::size_t max_search_candidates = 64;  // refined per side, then only possible winners
constexpr double gate_margin = 1.5;          // sigmas, see DESIGN.md
constexpr int lag_count = 2 * interp_half + 1;
constexpr std::size_t refine_blocks = 64;    // blocks in the refinement correlator
constexpr std::size_t mark_count = 256;      // examined spots remembered per side
constexpr std::size_t top_count = 16;        // strongest separate rows kept per side

inline double sinc2(double x) {
    if (std::abs(x) < 1e-9) return 1;
    const double s = std::sin(pi * x) / (pi * x);
    return s * s;
}
inline double from_db(double db) { return std::pow(10.0, db / 10); }

/// out[i] = r[i] * exp(2 pi i f i)
inline void with_tone(const cf32* r, std::size_t n, double cycles_per_sample, cf32* out) {
    // Exact phase at the start of each run; within it, a table of relative rotations.
    constexpr std::size_t run = 64;
    const auto tone = [&](std::size_t i) {
        return cf32(std::polar(1.0, 2 * pi * std::fmod(cycles_per_sample * double(i), 1.0)));
    };
    float wr[2 * run], wi[2 * run];  // each rotation twice, to match interleaved data
    for (std::size_t i = 0; i < run; ++i) {
        const cf32 w = tone(i);
        wr[2 * i] = wr[2 * i + 1] = w.real(), wi[2 * i] = -w.imag(), wi[2 * i + 1] = w.imag();
    }
    for (std::size_t s = 0; s < n; s += run) {
        const cf32 base = tone(s);
        const float br = base.real(), bi = base.imag();
        std::size_t i = s;
        const float* in = reinterpret_cast<const float*>(r);
        float* to = reinterpret_cast<float*>(out);
        for (; i + 2 <= std::min(n, s + run); i += 2) {
            const std::size_t k = 2 * (i - s);
            const f32x4 cr = load4(wr + k), ci = load4(wi + k);      // c = w * base
            const f32x4 alt = f32x4{-bi, bi, -bi, bi}, swap_sign = f32x4{-1, 1, -1, 1};
            const f32x4 mr = cr * splat(br) - ci * swap_sign * splat(bi);
            const f32x4 mi = ci * splat(br) + cr * alt;
            const f32x4 v = load4(in + 2 * i), sw = swap_pairs(v);
            store4(to + 2 * i, v * mr + sw * mi);
        }
        if (i < std::min(n, s + run)) out[i] = r[i] * tone(i);
    }
}

/// Block sums: value of block b for delay column c is re[b * stride + c].
struct block_sums {
    std::size_t stride = 0;
    aligned_vector<float> re, im;
    // The extra line keeps power-of-two strides from colliding in the cache.
    static std::size_t stride_for(std::size_t cols) { return round_up(cols, 4) + 16; }
    static std::size_t size_for(std::size_t blocks, std::size_t cols) { return blocks * stride_for(cols); }
    void allocate(std::size_t n) { re.resize(n), im.resize(n); }
};

struct layout {
    method how = method::direct_int16;
    double freq_center = 0;  // cycles per sample
    double freq_span = 0;
    std::size_t block = 0, blocks = 0, nfft = 0;
    int bands = 1;
    int bins = 0;        // search bins are -bins..bins around each band centre
    int noise_bins = 0;  // power statistics use -noise_bins..noise_bins
    int hop = 1;         // samples between delays ...
    int fracs = 1;       // ... or delays per sample
    int cols = 0;        // integer delays per chunk, a multiple of 4

    std::ptrdiff_t extent() const { return std::ptrdiff_t(cols) * hop; }
    double row_step() const { return double(hop) / fracs; }
    double bin_width() const { return 1.0 / (double(block) * double(nfft)); }
    std::size_t rows_per_chunk() const { return std::size_t(cols * fracs * bands); }
};

struct row_stat {
    double tau = 0;
    float peak = 0;    // strongest search cell
    int bin = 0;       // its bin
    float level = 0;   // mean cell power with the peak region left out
    int band = 0;
};

struct segment_ring {  // spectra of sample segments, for the spectral engine
    std::vector<std::ptrdiff_t> tag;
    aligned_vector<float> re, im;
};

struct plan::data {
    plan_info info;
    layout lay;
    int threads = 1;
    kernels k{};
    /// Exact sums of many delays for int16 samples (refinement surface, guard rows) use
    /// the float loop: where the scan does, or where the float loop is the faster one.
    /// Single delays keep the integer loop, which has no four-lane minimum.
    bool exact_float = false;
    int interp = interp_half;  // refinement interpolator half width
    std::shared_ptr<const reference::data> ref;
    std::vector<double> band_center;      // cycles per sample
    std::vector<ref_table> tables;        // [band * fracs + frac]
    aligned_vector<float> spec_re, spec_im;  // [(band * fracs + frac) * blocks + b][2 * block]
    fft4 slow{4}, fast{4};
    std::vector<std::uint32_t> bin_pos;  // FFT position of bin j - noise_bins
    double level_bias = 1;               // expected median row level / true noise
    double keep_coarse = 1;  // worst-case power kept by a coarse cell
    double keep_row = 1;     // the same once frequency has been interpolated
};

/// Per-thread scratch. Everything is sized once, by allocate().
struct worker {
    block_sums sums, fine;
    aligned_vector<f32x4> re, im, power;
    aligned_vector<cs16> iscratch;
    aligned_vector<cf32> fscratch;
    aligned_vector<float> converted;
    segment_ring rings[2];
    std::vector<row_stat> rows, waiting, todo;
    std::vector<float> levels, levels_copy;
    std::vector<float*> surface_rows;
    std::vector<cf32> toned, shifted;
    std::vector<cd> big;  // only for critically sampled references
    ref_table table;

    const cs16* get(const ring_view<cs16>& x, std::ptrdiff_t at, std::size_t n) {
        return fetch(x, at, n, iscratch.data());
    }
    const cf32* get(const ring_view<cf32>& x, std::ptrdiff_t at, std::size_t n) {
        return fetch(x, at, n, fscratch.data());
    }
};

/// Sizes of everything in a worker, so that the memory limit can be checked first.
struct worker_sizes {
    std::size_t sums, fine, lanes, power, scratch, converted, ring_tags, ring, rows, toned, big;
    explicit worker_sizes(const plan::data& p) {
        const layout& l = p.lay;
        const std::size_t n = p.ref->n, fine_block = round_up((n + refine_blocks - 1) / refine_blocks, kernel_step);
        sums = block_sums::size_for(l.blocks, std::size_t(l.cols));
        fine = std::max({block_sums::size_for(l.blocks, 4), block_sums::size_for(refine_blocks + 1, lag_count),
                         block_sums::size_for(n / max_block + 1, 1)});
        lanes = std::max(l.nfft, 2 * l.block);
        power = std::size_t(2 * l.noise_bins + 1);
        const std::size_t hop = std::size_t(l.hop);
        scratch = std::max({l.block + std::size_t(l.cols + 4) * hop, 2 * l.block, max_block,
                            fine_block + lag_count * std::max(hop, n / 16 + 1)}) + kernel_step;
        converted = 2 * scratch;
        ring_tags = l.how == method::spectral ? l.blocks : 0;
        ring = ring_tags * 2 * l.block;
        rows = l.rows_per_chunk();
        toned = n;
        // Fractional delays of the reference: refinement of a critically sampled one,
        // and every row of the reference method.
        big = p.ref->critically_sampled || (l.how == method::reference && l.fracs > 1) ? p.ref->fft.size() : 0;
    }
    std::size_t bytes() const {
        return (sums + fine) * 8 + lanes * 32 + power * 16 + scratch * 12 + converted * 4 +
               2 * ring_tags * 8 + 2 * ring * 8 + rows * 12 * sizeof(row_stat) +
               noise_history * 8 + rows * 8 + toned * (16 + 24) + big * 16;
    }
};

inline void allocate(worker& w, const worker_sizes& z) {
    w.sums.allocate(z.sums);
    w.fine.allocate(z.fine);
    w.re.resize(z.lanes), w.im.resize(z.lanes);
    w.power.resize(z.power);
    w.iscratch.resize(z.scratch), w.fscratch.resize(z.scratch);
    w.converted.resize(z.converted);
    for (segment_ring& r : w.rings) r.tag.resize(z.ring_tags), r.re.resize(z.ring), r.im.resize(z.ring);
    w.rows.reserve(z.rows + 4), w.todo.reserve(6 * z.rows + 8), w.waiting.reserve(5 * z.rows + 4);
    w.levels.reserve(noise_history), w.levels_copy.reserve(noise_history);
    w.surface_rows.resize(z.rows);
    w.toned.resize(z.toned), w.shifted.resize(z.toned);
    w.big.resize(z.big);
    w.table.reserve(z.toned);
}

inline std::size_t bytes_used(const worker& w) {
    std::size_t b = bytes_of(w.sums.re) * 2 + bytes_of(w.fine.re) * 2 + bytes_of(w.re) * 2 +
                    bytes_of(w.power) + bytes_of(w.iscratch) + bytes_of(w.fscratch) +
                    bytes_of(w.converted) + bytes_of(w.rows) + bytes_of(w.waiting) + bytes_of(w.todo) +
                    bytes_of(w.levels) * 2 + bytes_of(w.surface_rows) + bytes_of(w.toned) * 2 +
                    bytes_of(w.big) + w.table.bytes();
    for (const segment_ring& r : w.rings) b += bytes_of(r.tag) + bytes_of(r.re) * 2;
    return b;
}

constexpr std::ptrdiff_t empty_tag = std::numeric_limits<std::ptrdiff_t>::min();

/// Latches the first reason to stop, so that all callers agree from then on.
class stopper {
public:
    explicit stopper(const run_control& c) : control_(c) {}
    bool stop() {
        if (code_ == status::ok) code_ = control_.poll();
        return code_ != status::ok;
    }
    bool stopped() const { return code_ != status::ok; }
    status code() const { return code_; }

private:
    const run_control& control_;
    status code_ = status::ok;
};

// ------------------------------------------------------- correlation engines

/// Direct engine: `cols` delays `hop` samples apart, starting at delay d0, written
/// from column col0. Blocks are the outer loop so that reference and samples stay
/// in L1. Integer samples use the integer loop unless `as_float`.
template <class T>
void direct_sums(const kernels& k, const ring_view<T>& x, const ref_table& ref, bool as_float,
                 std::size_t block, std::ptrdiff_t d0, int hop, int cols, block_sums& out, worker& w,
                 stopper* stop = nullptr, int col0 = 0) {
    constexpr bool integer = std::is_same_v<T, cs16>;
    const std::size_t blocks = (ref.length + block - 1) / block;
    if (col0 == 0) out.stride = block_sums::stride_for(std::size_t(cols));
    for (std::size_t b = 0; b < blocks; ++b) {
        if (stop && b % 16 == 0 && stop->stop()) return;
        const std::size_t at = b * block;
        const std::size_t len = round_up(std::min(block, ref.length - at), kernel_step);
        const std::size_t need = len + std::size_t(cols - 1) * std::size_t(hop);
        const T* p = w.get(x, d0 + std::ptrdiff_t(at), need);
        float* re = out.re.data() + b * out.stride + col0;
        float* im = out.im.data() + b * out.stride + col0;
        if constexpr (integer) {
            if (!as_float) {
                int c = 0;
                for (; c + 4 <= cols; c += 4) {
                    dot_result d[4];
                    k.dot_i16_x4(reinterpret_cast<const std::int16_t*>(p + std::size_t(c) * std::size_t(hop)),
                                 std::size_t(hop), ref.ia.data() + 2 * at, ref.ib.data() + 2 * at, len, d);
                    for (int q = 0; q < 4; ++q)
                        re[c + q] = float(d[q].re) * ref.inorm, im[c + q] = float(d[q].im) * ref.inorm;
                }
                for (; c < cols; ++c) {
                    const cs16* s = p + std::size_t(c) * std::size_t(hop);
                    const dot_result d = k.dot_i16(reinterpret_cast<const std::int16_t*>(s),
                                                   ref.ia.data() + 2 * at, ref.ib.data() + 2 * at, len);
                    re[c] = float(d.re) * ref.inorm;
                    im[c] = float(d.im) * ref.inorm;
                }
                continue;
            }
        }
        const float* f;
        if constexpr (integer) {
            convert_to_float(p, need, w.converted.data());
            f = w.converted.data();
        } else {
            f = reinterpret_cast<const float*>(p);
        }
        for (int c = 0; c < cols; c += 4) {
            // Short of four columns, repeat one delay and keep the first result.
            const int lanes = std::min(4, cols - c);
            float r[4], i[4];
            for (int l = 0; l < lanes; l += lanes == 4 ? 4 : 1) {
                k.dot_f32_x4(f + 2 * std::size_t(c + l) * std::size_t(hop), lanes == 4 ? std::size_t(hop) : 0,
                             ref.fa.data() + 2 * at, ref.fb.data() + 2 * at, len, r, i);
                for (int q = 0; q < (lanes == 4 ? 4 : 1); ++q)
                    re[c + l + q] = r[q] * ref.fnorm, im[c + l + q] = i[q] * ref.fnorm;
            }
        }
    }
}

/// Spectral engine. Block b of chunk j needs the spectrum of the 2 * block samples
/// starting at origin + (b + j) * block, so neighbouring chunks share all but one.
template <class T>
class spectral_engine {
public:
    spectral_engine(const ring_view<T>& x, const plan::data& t, std::ptrdiff_t origin, worker& w)
        : x_(x), t_(t), origin_(origin), w_(w) {
        for (segment_ring& r : w.rings) std::fill(r.tag.begin(), r.tag.end(), empty_tag);
    }

    /// Make sure the spectra for a chunk are in this side's ring.
    void load(std::ptrdiff_t chunk, int side) {
        segment_ring& ring = w_.rings[side];
        const segment_ring& other = w_.rings[1 - side];
        const std::size_t m = 2 * t_.lay.block;
        side_ = side;
        chunk_ = chunk;
        pending_ = 0;
        for (std::size_t b = 0; b < t_.lay.blocks; ++b) {
            const std::ptrdiff_t seg = chunk + std::ptrdiff_t(b);
            const std::size_t slot = slot_of(seg);
            if (ring.tag[slot] == seg) continue;
            if (other.tag[slot] == seg) {  // the two sides start from the same samples
                std::copy_n(other.re.data() + slot * m, m, ring.re.data() + slot * m);
                std::copy_n(other.im.data() + slot * m, m, ring.im.data() + slot * m);
                ring.tag[slot] = seg;
                continue;
            }
            queued_[pending_++] = seg;
            if (pending_ == 4) flush();
        }
        flush();
    }

    void sums(int table, block_sums& out, stopper& stop) {
        const layout& l = t_.lay;
        const std::size_t m = 2 * l.block;
        out.stride = block_sums::stride_for(std::size_t(l.cols));
        const segment_ring& ring = w_.rings[side_];
        f32x4 *re = w_.re.data(), *im = w_.im.data();
        for (std::size_t b = 0; b < l.blocks; b += 4) {
            if (b % 16 == 0 && stop.stop()) return;
            const std::size_t lanes = std::min<std::size_t>(4, l.blocks - b);
            const float *sr[4], *si[4], *rr[4], *ri[4];
            for (std::size_t k = 0; k < 4; ++k) {
                const std::size_t q = b + std::min(k, lanes - 1);
                const std::size_t at = (std::size_t(table) * l.blocks + q) * m;
                const std::size_t seg = slot_of(chunk_ + std::ptrdiff_t(q)) * m;
                sr[k] = ring.re.data() + seg, si[k] = ring.im.data() + seg;
                rr[k] = t_.spec_re.data() + at, ri[k] = t_.spec_im.data() + at;
            }
            for (std::size_t i = 0; i < m; i += 4) {
                f32x4 pr[4], pi_[4];
                for (int k = 0; k < 4; ++k) {
                    const f32x4 a = load4(sr[k] + i), c = load4(si[k] + i);
                    const f32x4 e = load4(rr[k] + i), f = load4(ri[k] + i);
                    pr[k] = a * e - c * f;
                    pi_[k] = a * f + c * e;
                }
                transpose4(pr[0], pr[1], pr[2], pr[3]);
                transpose4(pi_[0], pi_[1], pi_[2], pi_[3]);
                for (std::size_t k = 0; k < 4; ++k) re[i + k] = pr[k], im[i + k] = pi_[k];
            }
            t_.fast.inverse(re, im);
            const std::size_t hop = std::size_t(l.hop);
            for (std::size_t c = 0; c < std::size_t(l.cols); c += 4) {
                f32x4 a[4], d[4];
                for (std::size_t k = 0; k < 4; ++k)
                    a[k] = re[(c + k) * hop], d[k] = im[(c + k) * hop];
                transpose4(a[0], a[1], a[2], a[3]);
                transpose4(d[0], d[1], d[2], d[3]);
                for (std::size_t k = 0; k < lanes; ++k) {
                    store4(out.re.data() + (b + k) * out.stride + c, a[k]);
                    store4(out.im.data() + (b + k) * out.stride + c, d[k]);
                }
            }
        }
    }

private:
    std::size_t slot_of(std::ptrdiff_t seg) const {
        const std::ptrdiff_t n = std::ptrdiff_t(t_.lay.blocks), r = seg % n;
        return std::size_t(r < 0 ? r + n : r);
    }
    void flush() {
        if (pending_ == 0) return;
        const std::size_t m = 2 * t_.lay.block;
        f32x4 *re = w_.re.data(), *im = w_.im.data();
        for (int k = 0; k < 4; ++k) {
            const std::ptrdiff_t seg = queued_[std::min(k, pending_ - 1)];
            const T* p = w_.get(x_, origin_ + seg * std::ptrdiff_t(t_.lay.block), m);
            for (std::size_t i = 0; i < m; ++i) {
                if constexpr (std::is_same_v<T, cs16>) re[i][k] = float(p[i].re), im[i][k] = float(p[i].im);
                else re[i][k] = p[i].real(), im[i][k] = p[i].imag();
            }
        }
        t_.fast.forward(re, im);
        segment_ring& ring = w_.rings[side_];
        for (int k = 0; k < pending_; ++k) {
            const std::size_t slot = slot_of(queued_[k]);
            ring.tag[slot] = queued_[k];
            float *or_ = ring.re.data() + slot * m, *oi = ring.im.data() + slot * m;
            for (std::size_t i = 0; i < m; ++i) or_[i] = re[i][k], oi[i] = im[i][k];
        }
        pending_ = 0;
    }

    const ring_view<T>& x_;
    const plan::data& t_;
    std::ptrdiff_t origin_;
    worker& w_;
    std::ptrdiff_t chunk_ = 0;
    int side_ = 0;
    std::ptrdiff_t queued_[4] = {};
    int pending_ = 0;
};

// ------------------------------------------------------- slow-time transform

/// FFT across the block sums of each hypothesis, then per-row statistics.
/// Appends `cols` (a multiple of 4) rows. surface[c], where not null, receives the
/// search cells of column c.
inline void transform_rows(const plan::data& t, const block_sums& s, int cols, worker& w,
                    std::vector<row_stat>& out, float* const* surface = nullptr) {
    const layout& l = t.lay;
    const std::size_t total = std::size_t(2 * l.noise_bins + 1);
    const int lo = l.noise_bins - l.bins, hi = l.noise_bins + l.bins;
    // Everything within 3 resolution cells of the row peak is left out of the level.
    const int skirt = int(std::ceil(3.0 * double(l.nfft) / double(l.blocks)));
    f32x4 *re = w.re.data(), *im = w.im.data();
    for (int c = 0; c < cols; c += 4) {
        for (std::size_t b = 0; b < l.blocks; ++b) {
            re[b] = load4(s.re.data() + b * s.stride + c);
            im[b] = load4(s.im.data() + b * s.stride + c);
        }
        for (std::size_t b = l.blocks; b < l.nfft; ++b) re[b] = im[b] = splat(0);
        t.slow.forward(re, im);
        f32x4 sum = splat(0), best = splat(-1), index = splat(0);
        f32x4 in_best = splat(-1), in_index = splat(0);
        for (std::size_t j = 0; j < total; ++j) {
            const std::uint32_t p = t.bin_pos[j];
            const f32x4 v = re[p] * re[p] + im[p] * im[p];
            w.power[j] = v;
            sum += v;
            const f32x4 js = splat(float(j));
            keep_max(v, js, best, index);
            if (int(j) >= lo && int(j) <= hi) keep_max(v, js, in_best, in_index);
        }
        for (int k = 0; k < 4; ++k) {
            const int at = int(index[k]);
            const int a = std::max(at - skirt, 0), b = std::min(at + skirt, int(total) - 1);
            float cut = 0;
            for (int j = a; j <= b; ++j) cut += w.power[std::size_t(j)][k];
            row_stat r;
            r.peak = in_best[k];
            r.bin = int(in_index[k]) - l.noise_bins;
            const int left = int(total) - (b - a + 1);
            r.level = left > 0 ? std::max(sum[k] - cut, 0.f) / float(left) : sum[k] / float(total);
            out.push_back(r);
            if (surface && surface[c + k])
                for (int j = lo; j <= hi; ++j) surface[c + k][j - lo] = w.power[std::size_t(j)][k];
        }
    }
}

inline double median(std::vector<float>& v) {
    const std::size_t mid = v.size() / 2;
    std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(mid), v.end());
    return v[mid];
}

/// Reference engine: the same rows straight from the definition, one complex
/// exponential sum per cell, in double precision.
template <class T>
void reference_rows(const plan::data& t, const ring_view<T>& x, int band, int frac, std::ptrdiff_t d0,
                    worker& w, stopper& stop, std::vector<row_stat>& out, float* const* surface) {
    const layout& l = t.lay;
    const std::size_t n = t.ref->n;
    const int skirt = int(std::ceil(3.0 * double(l.nfft) / double(l.blocks)));
    t.ref->delayed(double(frac) / l.fracs, w.big.data(), w.shifted.data());
    double energy = 0;
    for (const cf32& v : w.shifted) energy += std::norm(cd(v));
    for (int c = 0; c < l.cols; ++c) {
        double best = -1;
        int index = 0;
        row_stat r;
        for (int j = -l.noise_bins; j <= l.noise_bins; ++j) {
            if (stop.stop()) return;
            const double f = t.band_center[std::size_t(band)] + j * l.bin_width();
            const cd inc = std::polar(1.0, -2 * pi * f);
            cd sum = 0, tone = 1;
            for (std::size_t i = 0; i < n; ++i) {
                const std::ptrdiff_t at = d0 + std::ptrdiff_t(c) * l.hop + std::ptrdiff_t(i);
                if (at >= 0 && at < std::ptrdiff_t(x.size())) {
                    const T s = x[std::size_t(at)];
                    cd v;
                    if constexpr (std::is_same_v<T, cs16>) v = cd(s.re, s.im);
                    else v = cd(s);
                    sum += v * std::conj(cd(w.shifted[i])) * tone;
                }
                tone *= inc;
            }
            const double power = std::norm(sum) / energy;
            w.power[std::size_t(j + l.noise_bins)][0] = float(power);
            if (power > best) best = power, index = j;
            if (std::abs(j) <= l.bins && float(power) > r.peak) r.peak = float(power), r.bin = j;
            if (std::abs(j) <= l.bins && surface && surface[c]) surface[c][j + l.bins] = float(power);
        }
        double sum = 0;
        int left = 0;
        for (int j = -l.noise_bins; j <= l.noise_bins; ++j)
            if (std::abs(j - index) > skirt) sum += double(w.power[std::size_t(j + l.noise_bins)][0]), ++left;
        r.level = float(left ? sum / left : 0);
        out.push_back(r);
    }
}

}  // namespace dsp::caf
