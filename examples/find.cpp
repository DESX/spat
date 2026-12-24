// Find a known waveform in a circular buffer of noisy samples: delay and frequency.
// Builds a synthetic capture, searches it, and checks the answer.
#include <cmath>
#include <complex>
#include <cstdio>
#include <random>
#include <vector>

#include "dsp/caf.hpp"

int main() {
    const double fs = 1e6, true_delay = 2345, true_freq = 150;  // samples, Hz
    const double pi = 3.14159265358979323846;
    std::mt19937 rng(1);

    // The waveform to look for: 4096 samples of random QPSK chips, 4 samples each.
    std::vector<dsp::cs16> waveform(4096);
    for (std::size_t i = 0; i < waveform.size(); i += 4) {
        const unsigned q = rng() % 4;
        const dsp::cs16 chip = {std::int16_t(q & 1 ? 700 : -700), std::int16_t(q & 2 ? 700 : -700)};
        for (std::size_t k = 0; k < 4; ++k) waveform[i + k] = chip;
    }

    // A capture of 8192 samples in a 16384-sample ring that wraps in the middle of
    // the signal. Noise of the same power as the signal: 0 dB per sample.
    std::vector<dsp::cs16> ring(16384);
    const std::size_t count = 8192, read_index = 12000;
    std::normal_distribution<double> noise(0, 700);
    for (std::size_t n = 0; n < count; ++n) {
        const double re = noise(rng);  // two statements: argument order is unspecified
        std::complex<double> v(re, noise(rng));
        const double t = double(n) - true_delay;
        if (t >= 0 && t < double(waveform.size())) {
            const dsp::cs16 r = waveform[std::size_t(t)];
            v += std::complex<double>(r.re, r.im) * std::polar(1.0, 2 * pi * true_freq * t / fs);
        }
        ring[(read_index + n) % ring.size()] = {std::int16_t(std::lround(v.real())), std::int16_t(std::lround(v.imag()))};
    }

    // Prepare once: the reference, then a plan for the search window.
    dsp::caf::reference_config rc;
    rc.sample_rate_hz = fs;
    auto ref = dsp::caf::reference::prepare(dsp::ring_view<dsp::cs16>(waveform), rc);
    if (!ref) return std::printf("reference: %s\n", ref.message()), 1;
    dsp::caf::plan_config pc;
    pc.freq_span_hz = 1000;       // search +-500 Hz
    pc.typical_time_span = 4000;  // helps choose the fastest method
    auto plan = dsp::caf::plan::prepare(*ref, pc);
    if (!plan) return std::printf("plan: %s\n", plan.message()), 1;
    auto ws = plan->make_workspace();

    // Search, reading the ring in place across the wrap.
    const auto samples = dsp::cbuf_view::from_ring(ring.data(), ring.size(), read_index, count);
    dsp::caf::search_request rq;
    rq.time_center = 2100, rq.time_span = 4000;
    rq.min_snr_db = 13;
    rq.control = dsp::run_control::within(std::chrono::milliseconds(200));
    const auto found = plan->search(samples, rq, *ws);
    if (!found) return std::printf("not found: %s %s\n", dsp::to_string(found.code), found.message), 1;

    std::printf("delay %.2f +- %.2f samples (true %.0f), frequency %.1f +- %.1f Hz (true %.0f), SNR %.1f dB, %s\n",
                found.delay, found.delay_sigma, true_delay, found.freq_hz, found.freq_sigma_hz, true_freq,
                found.snr_db, dsp::caf::to_string(found.stats.used));
    return std::abs(found.delay - true_delay) < 0.5 && std::abs(found.freq_hz - true_freq) < 5 ? 0 : 1;
}
