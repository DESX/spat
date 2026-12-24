// Repeats one search, for a profiler (gprof, perf) to attribute its time.
//   dsp_caf_profile [time_span] [repetitions] [method] [signal] [guard_samples]
// method: int16, float32, spectral or automatic; signal: 1 (18 dB, near the centre)
// or 0 (noise only); guard_samples as in search_request (default: automatic).
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "../tests/support.hpp"
#include "dsp/caf.hpp"

using namespace testing;
using namespace dsp::caf;

int main(int argc, char** argv) {
    const std::size_t n = 16384;
    const double span = argc > 1 ? std::atof(argv[1]) : 40, freq_span = 1000, fs = 1e6, noise = 1500;
    const int reps = argc > 2 ? std::atoi(argv[2]) : 2000;
    const char* how = argc > 3 ? argv[3] : "automatic";
    const bool signal = argc > 4 ? std::atoi(argv[4]) != 0 : true;
    const double guard = argc > 5 ? std::atof(argv[5]) : -1;
    const waveform w = shaped_symbols(n, 4, 1);
    const std::vector<dsp::cs16> ref = sample_reference(w, n, 9000);
    const double center = 100 + span / 2;
    std::mt19937 rng(1);
    scene s;
    s.size = n + std::size_t(span) + 200;
    s.amplitude = signal ? amplitude_for(w, n, 18, noise) : 0, s.noise_rms = noise;
    s.tau = center + 3.3, s.freq = 0.3 * freq_span / fs;
    const auto x = capture(w, n, s, rng);

    reference_config rc;
    rc.sample_rate_hz = fs;
    const auto prepared = reference::prepare(dsp::ring_view<dsp::cs16>(ref), rc);
    if (!prepared) return std::printf("%s\n", prepared.message()), 1;
    plan_config pc;
    pc.freq_span_hz = freq_span, pc.typical_time_span = span, pc.threads = 1;
    pc.fast_refinement = std::getenv("CAF_FAST_REFINEMENT") != nullptr;
    pc.how = !std::strcmp(how, "int16")      ? method::direct_int16
             : !std::strcmp(how, "float32")  ? method::direct_float32
             : !std::strcmp(how, "spectral") ? method::spectral
                                             : method::automatic;
    const auto p = plan::prepare(*prepared, pc);
    if (!p) return std::printf("%s\n", p.message()), 1;
    auto ws = p->make_workspace();
    search_request q;
    q.time_center = center, q.time_span = span, q.guard_samples = guard;
    search_result r;
    double us = 0;
    for (int i = 0; i < reps; ++i) r = p->search(dsp::cbuf_view(x), q, *ws), us += r.stats.execute_us;
    std::printf("%s, %d searches, %.0f us each: delay %.3f (true %.3f), SNR %.1f dB\n", to_string(r.stats.used), reps,
                us / reps, r.delay, s.tau, r.snr_db);
    std::printf("  %zu delays evaluated, %zu candidates refined\n", r.stats.hypotheses, r.stats.candidates);
    return 0;
}
