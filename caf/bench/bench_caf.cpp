// Benchmark: kernel speed, reference rounding cost, set-up, time to detection.
//   dsp_caf_bench [length] [time_span] [freq_span_hz] [snr_db]
// The sample rate is nominally 1 MHz. Results depend on clock governor and load;
// run it on the machine you care about.
#include <cstdio>
#include <cstdlib>

#include "../tests/support.hpp"
#include "dsp/caf.hpp"
#include "kernels.hpp"
#include "timing.hpp"

using namespace testing;
using namespace dsp::caf;
using dsp::backend;
using dsp::cbuf_view;
using dsp::cf32;
using dsp::cs16;

namespace {

void bench_kernels(const std::vector<cs16>& ref, const std::vector<cs16>& x) {
    // Same loop shape as a search: one block, 32 neighbouring delays.
    constexpr std::size_t block = 256, cols = 32, inner = 50;
    std::vector<cf32> r(block);
    for (std::size_t i = 0; i < block; ++i) r[i] = cf32(ref[i + 64].re, ref[i + 64].im);
    ref_table t;
    t.build_i16(r.data(), block), t.build_f32(r.data(), block);
    std::vector<float> xf(2 * (block + cols));
    convert_to_float(x.data(), block + cols, xf.data());
    const auto* xi = reinterpret_cast<const std::int16_t*>(x.data());
    const double macs = double(block * cols * inner);
    double acc = 0;
    std::printf("Correlation kernels, ns per complex multiply-accumulate, data in L1\n");
    std::printf("  %-10s %8s %10s %20s %24s %23s\n", "backend", "int16", "int16 x4", "float32, converted", "converted per 32 delays", "converted per 4 delays");
    for (backend b : available_backends()) {
        const kernels k = select_kernels(b);
        std::printf("  %-10s %8.3f", to_string(b), 1e3 / macs * time_us([&] {
            for (std::size_t n = 0; n < inner; ++n)
                for (std::size_t c = 0; c < cols; ++c) {
                    const dot_result d = k.dot_i16(xi + 2 * c, t.ia.data(), t.ib.data(), block);
                    acc += double(d.re + d.im);
                }
        }));
        std::printf(" %10.3f", 1e3 / macs * time_us([&] {
            dot_result d[4];
            for (std::size_t n = 0; n < inner; ++n)
                for (std::size_t c = 0; c < cols; c += 4) {
                    k.dot_i16_x4(xi + 2 * c, 1, t.ia.data(), t.ib.data(), block, d);
                    acc += double(d[0].re + d[3].im);
                }
        }));
        for (std::size_t every : {0, 32, 4})
            std::printf(every ? " %23.3f" : " %20.3f", 1e3 / macs * time_us([&] {
                float re[4], im[4];
                for (std::size_t n = 0; n < inner; ++n) {
                    if (every == 32) convert_to_float(x.data(), block + cols, xf.data());
                    for (std::size_t c = 0; c < cols; c += 4) {
                        if (every == 4) convert_to_float(x.data() + c, block + 4, xf.data() + 2 * c);
                        k.dot_f32_x4(xf.data() + 2 * c, 1, t.fa.data(), t.fb.data(), block, re, im);
                        acc += double(re[0] + im[3]);
                    }
                }
            }));
        std::printf("\n");
    }
    std::printf("\n");
    sink = acc;
}

/// Matched-filter loss from rounding the reference: 1 - |<r, q>|^2 / (|r|^2 |q|^2).
double rounding_loss_db(const std::vector<cs16>& ref, double peak) {
    double top = 0, rr = 0, qq = 0;
    std::complex<double> rq = 0;
    for (const cs16& v : ref) top = std::max({top, std::abs(double(v.re)), std::abs(double(v.im))});
    for (const cs16& v : ref) {
        const std::complex<double> r(v.re, v.im);
        const std::complex<double> q(std::round(v.re * peak / top), std::round(v.im * peak / top));
        rr += std::norm(r), qq += std::norm(q), rq += std::conj(r) * q;
    }
    return -10 * std::log10(std::norm(rq) / (rr * qq));
}

}  // namespace

int main(int argc, char** argv) {
    const std::size_t n = argc > 1 ? std::strtoul(argv[1], nullptr, 10) : 16384;
    const double span = argc > 2 ? std::atof(argv[2]) : 4000;
    const double freq_span = argc > 3 ? std::atof(argv[3]) : 1000;
    const double snr_db = argc > 4 ? std::atof(argv[4]) : 18;
    const double fs = 1e6, noise = 1500;

    const waveform w = shaped_symbols(n, 4, 1);
    const std::vector<cs16> ref = sample_reference(w, n, 9000);
    const double center = 100 + span / 2;
    std::mt19937 rng(1);
    scene base;
    base.size = n + std::size_t(span) + 200;
    base.amplitude = amplitude_for(w, n, snr_db, noise), base.noise_rms = noise;
    std::printf("reference %zu samples, time window %.0f samples, frequency window %.0f Hz at 1 MHz, SNR %.0f dB\n\n",
                n, span, freq_span, snr_db);
    {
        scene s = base;
        s.tau = center;
        bench_kernels(ref, capture(w, n, s, rng));
    }
    std::printf("Sensitivity cost of rounding the reference\n");
    for (int bits : {4, 6, 8, 10})
        std::printf("  %2d bits  %.6f dB\n", bits, rounding_loss_db(ref, double((1 << (bits - 1)) - 1)));
    {
        std::vector<cf32> r;
        for (const cs16& v : ref) r.push_back(cf32(v.re, v.im));
        ref_table t;
        t.build_i16(r.data(), n);
        const double top = *std::max_element(t.ia.begin(), t.ia.end());
        std::printf("  library  %.6f dB  (peak %.0f, the largest that provably cannot overflow)\n\n", rounding_loss_db(ref, top), top);
    }

    reference_config rc;
    rc.sample_rate_hz = fs;
    const auto prepared = reference::prepare(dsp::ring_view<cs16>(ref), rc);
    if (!prepared) return std::printf("%s\n", prepared.message()), 1;
    plan_config pc;
    pc.freq_span_hz = freq_span, pc.typical_time_span = span;
    std::printf("Set-up, microseconds\n  reference                   %8.0f\n",
                time_us([&] { sink = double(reference::prepare(dsp::ring_view<cs16>(ref), rc)->integration_length()); }));
    for (method how : {method::direct_int16, method::spectral}) {
        pc.how = how;
        std::printf("  plan, %-21s %8.0f\n", to_string(how), time_us([&] { sink = plan::prepare(*prepared, pc)->info().prepare_us; }));
    }

    struct place { const char* label; double tau; };
    const place places[] = {{"at centre", center + 3.3}, {"5% of span away", center + 0.05 * span + 0.3},
                            {"25% away", center - 0.25 * span + 0.3}, {"48% away", center + 0.48 * span + 0.3}};
    std::printf("\nTime to detection, microseconds; x = wrong or missing detection\n  %-16s %-9s %7s", "method", "backend", "threads");
    for (const place& p : places) std::printf(" %16s", p.label);
    std::printf(" %16s\n", "no signal");
    std::vector<cbuf_view> views;
    std::vector<std::vector<cs16>> rings;
    for (std::size_t i = 0; i < 5; ++i) {
        scene s = base;
        if (i < 4) s.tau = places[i].tau, s.freq = 0.3 * freq_span / fs;
        else s.amplitude = 0;
        rings.push_back(capture(w, n, s, rng));
    }
    for (auto& x : rings) {  // store each capture wrapped
        std::rotate(x.begin(), x.begin() + long(base.size / 2), x.end());
        views.push_back(cbuf_view::from_ring(x.data(), base.size, base.size - base.size / 2, base.size));
    }
    search_request q;
    q.time_center = center, q.time_span = span;
    for (method how : {method::direct_int16, method::direct_float32, method::spectral, method::automatic})
        for (backend b : available_backends()) {
            if (b == backend::reference) continue;
            for (int threads : {1, 2}) {
                pc.how = how, pc.simd = b, pc.threads = threads;
                const auto p = plan::prepare(*prepared, pc);
                auto ws = p->make_workspace();
                search_result r;
                std::printf("  %-16s %-9s %7d", to_string(how), to_string(p->info().simd), threads);
                for (std::size_t i = 0; i < views.size(); ++i) {
                    const double us = time_us([&] { r = p->search(views[i], q, *ws); }, 100);
                    const bool right = i < 4 ? bool(r) && std::abs(r.delay - places[i].tau) < 1
                                             : r.code == dsp::status::ok && r.state == outcome::no_detection;
                    std::printf(" %15.0f%s", us, right ? " " : "x");
                }
                std::printf("%s%s\n", how == method::automatic ? "  -> " : "", how == method::automatic ? to_string(r.stats.used) : "");
            }
        }

    // A narrow window, where a direct method should win: which one `automatic` picks.
    const double narrow = 40;
    std::printf("\nNarrow window (%.0f samples), one thread, microseconds\n  %-16s %-9s %16s %16s\n", narrow, "method",
                "backend", "at centre", "no signal");
    q.time_span = narrow;
    pc.typical_time_span = narrow, pc.threads = 1;
    for (method how : {method::direct_int16, method::direct_float32, method::spectral, method::automatic})
        for (backend b : available_backends()) {
            if (b == backend::reference) continue;
            pc.how = how, pc.simd = b;
            const auto p = plan::prepare(*prepared, pc);
            auto ws = p->make_workspace();
            search_result r;
            std::printf("  %-16s %-9s", to_string(how), to_string(p->info().simd));
            for (std::size_t i : {std::size_t(0), std::size_t(4)}) {
                const double us = time_us([&] { r = p->search(views[i], q, *ws); }, 100);
                const bool right = i == 0 ? bool(r) && std::abs(r.delay - places[0].tau) < 1
                                          : r.code == dsp::status::ok && r.state == outcome::no_detection;
                std::printf(" %15.0f%s", us, right ? " " : "x");
            }
            std::printf("%s%s\n", how == method::automatic ? "  -> " : "", how == method::automatic ? to_string(r.stats.used) : "");
        }
    // Where `automatic` switches from the direct method to the spectral one, and
    // whether it switches where the timings cross. No signal: the full window is
    // scanned, which is what the cost model predicts.
    std::printf("\nCrossover, no signal, one thread, microseconds\n  %-8s %14s %14s %14s   %s\n", "window",
                "direct", "spectral", "automatic", "choice, fastest");
    const method direct_here = plan::prepare(*prepared, [&] {
                                   plan_config d = pc;
                                   d.how = method::automatic, d.typical_time_span = 1;
                                   return d;
                               }())->info().how;
    for (double span_k : {20.0, 50.0, 100.0, 200.0, 400.0, 800.0, 1600.0, 3200.0}) {
        q.time_span = span_k, q.time_center = 100 + span_k / 2;
        pc.typical_time_span = span_k, pc.threads = 1, pc.simd = backend::automatic;
        double us[3];
        method chosen = method::automatic;
        int k = 0;
        for (method how : {direct_here, method::spectral, method::automatic}) {
            pc.how = how;
            const auto p = plan::prepare(*prepared, pc);
            auto ws = p->make_workspace();
            search_result r;
            us[k++] = time_us([&] { r = p->search(views[4], q, *ws); }, 20);
            if (how == method::automatic) chosen = r.stats.used;
        }
        const bool right = (chosen == method::spectral) == (us[1] < us[0]);
        std::printf("  %-8.0f %14.0f %14.0f %14.0f   %s, %s%s\n", span_k, us[0], us[1], us[2], to_string(chosen),
                    us[1] < us[0] ? "spectral" : to_string(direct_here),
                    right || std::abs(us[1] - us[0]) < 0.1 * us[0] ? "" : "  <- not the fastest");
    }
    return 0;
}
