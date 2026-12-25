// A complete receiver from the three building blocks: find a burst in a recording,
// despread it, decode it, and print the text that was sent.
//
//   dsp_example_receiver                          a noise level that works, two that do not
//   dsp_example_receiver SNR_DB...                noise levels of your own
//   dsp_example_receiver --sweep TRIALS SNR_DB... success rates and times, one line per level
//
// The recording is synthetic: 1 MHz complex int16 samples of noise with one burst at
// an unknown time, carrier frequency and phase, sent by a clock 20 ppm slow.
//
//   burst: 128 known training symbols, then 1548 BPSK symbols, one per coded bit
//   symbol: 16 chips of 4 samples, so 64 samples
//   block: 61 characters and a 24-bit CRC, turbo code of rate about 1/3
//
// SNR is signal power over noise power per sample, in the full 1 MHz. A symbol gathers
// 64 samples, 18 dB; Eb/N0 is another 5 dB up. The burst is far below the noise.
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "dsp/caf.hpp"
#include "dsp/despread.hpp"
#include "dsp/turbo.hpp"

namespace {

using bits = std::vector<std::uint8_t>;
using cd = std::complex<double>;
constexpr double pi = 3.14159265358979323846;

// -------------------------------------------------- what both ends have agreed on

constexpr double sample_rate = 1e6;
constexpr std::size_t samples_per_chip = 4, chips_per_symbol = 16, sequences = 128, training = 128;
constexpr std::size_t samples_per_symbol = samples_per_chip * chips_per_symbol;
constexpr std::size_t block_bits = 512, crc_bits = 24, text_length = (block_bits - crc_bits) / 8;
constexpr std::size_t window = 20000;     // the burst starts within this many samples
constexpr double max_offset_hz = 500;     // carrier offset, either way

struct format {
    std::vector<dsp::cf32> chips;  // unit magnitude; symbol k uses sequence k % sequences
    std::vector<std::uint32_t> interleaver;
    std::vector<dsp::turbo::slot> layout;  // which coded bit each data symbol carries
    dsp::turbo::config code;               // refers to the two above

    format() : chips(sequences * chips_per_symbol), interleaver(block_bits) {
        std::mt19937 rng(1);
        for (auto& c : chips) c = std::polar(1.f, float(pi / 4 + pi / 2 * double(rng() % 4)));
        std::iota(interleaver.begin(), interleaver.end(), 0u);
        for (std::size_t i = block_bits - 1; i > 0; --i) std::swap(interleaver[i], interleaver[rng() % (i + 1)]);
        code.block_size = block_bits;
        code.interleaver = interleaver;
        layout = dsp::turbo::make_layout(code);
        code.layout = layout;
        code.crc = {crc_bits, 0x864CFB, 0xB704CE};
    }
    format(const format&) = delete;
    format& operator=(const format&) = delete;

    std::size_t symbols() const { return training + layout.size(); }
    dsp::cf32 chip(std::size_t symbol, std::size_t i) const {
        return chips[symbol % sequences * chips_per_symbol + i];
    }
};

// -------------------------------------------------- transmitter and channel

/// One constituent encoder: a shift register, driven back to state 0 at the end.
void encode(const dsp::turbo::constituent& c, const bits& in, bits& systematic, bits& parity) {
    const auto odd = [](std::uint32_t v) {
        unsigned n = 0;
        for (; v; v &= v - 1) ++n;
        return n & 1;
    };
    std::uint32_t reg = 0;  // bit i: value delayed by i, once shifted
    for (std::size_t k = 0; k < in.size() + c.memory; ++k) {
        reg = reg << 1 & ((2u << c.memory) - 1);
        const unsigned back = odd(reg & c.feedback), u = k < in.size() ? in[k] : back;
        reg |= u ^ back;
        systematic.push_back(std::uint8_t(u));
        parity.push_back(std::uint8_t(odd(reg & c.parity[0])));
    }
}

/// Text to coded bits, in the order they are sent.
bits encode(const format& f, std::string text) {
    text.resize(text_length, ' ');
    bits block;
    for (unsigned char ch : text)
        for (int b = 7; b >= 0; --b) block.push_back(ch >> b & 1);
    const std::uint64_t crc = dsp::turbo::compute_crc(block, f.code.crc);
    for (int b = int(crc_bits) - 1; b >= 0; --b) block.push_back(crc >> b & 1);

    bits mixed, s1, p1, s2, p2, out;
    for (auto i : f.interleaver) mixed.push_back(block[i]);
    encode(f.code.first, block, s1, p1);
    encode(f.code.second, mixed, s2, p2);
    using stream = dsp::turbo::slot::stream;
    for (const auto& s : f.layout)
        out.push_back(s.what == stream::systematic               ? s1[s.step]
                      : s.what == stream::systematic_interleaved ? s2[s.step]
                      : s.what == stream::parity_first           ? p1[s.step]
                                                                 : p2[s.step]);
    return out;
}

struct recording {
    std::vector<dsp::cs16> samples;
    double start = 0, offset_hz = 0;  // the truth, for comparison only
};

recording record(const format& f, const bits& coded, double snr_db, std::mt19937& rng) {
    const double amplitude = 100, clock_error = 20e-6;
    std::uniform_real_distribution<double> uniform(0, 1);
    std::normal_distribution<double> noise(0, amplitude * std::pow(10, -snr_db / 20) / std::sqrt(2.0));
    recording r;
    r.start = uniform(rng) * double(window);
    r.offset_hz = (2 * uniform(rng) - 1) * max_offset_hz;
    const double phase = 2 * pi * uniform(rng);
    const auto length = std::ptrdiff_t(f.symbols() * samples_per_symbol);
    const auto sent = [&](std::ptrdiff_t i) -> cd {  // sample i of the burst
        if (i < 0 || i >= length) return 0;
        const std::size_t chip = std::size_t(i) / samples_per_chip, symbol = chip / chips_per_symbol;
        const double sign = symbol >= training && coded[symbol - training] ? -1 : 1;
        return sign * cd(f.chip(symbol, chip % chips_per_symbol));
    };
    r.samples.resize(window + std::size_t(length) + 1000);
    for (std::size_t n = 0; n < r.samples.size(); ++n) {
        // A received sample averages over its own duration, hence over two sent ones.
        const double t = (double(n) - r.start) / (1 + clock_error), whole = std::floor(t);
        const cd s = (1 - (t - whole)) * sent(std::ptrdiff_t(whole)) + (t - whole) * sent(std::ptrdiff_t(whole) + 1);
        const double re = noise(rng);  // two statements: argument order is unspecified
        const cd v = cd(re, noise(rng)) +
                     amplitude * s * std::polar(1.0, phase + 2 * pi * r.offset_hz / sample_rate * (double(n) - r.start));
        const auto round = [](double x) { return std::int16_t(std::lrint(std::clamp(x, -32768.0, 32767.0))); };
        r.samples[n] = {round(v.real()), round(v.imag())};
    }
    return r;
}

// -------------------------------------------------- receiver

/// Unwraps a prepared object, or ends the program with the reason there is none.
template <class T>
T need(dsp::expected<T> e, const char* what) {
    if (!e) std::printf("%s: %s\n", what, e.message()), std::exit(2);
    return std::move(*e);
}

struct reception {
    dsp::caf::search_result found;
    dsp::despread::result tracked;
    dsp::turbo::result decoded;
    std::vector<float> soft;          // one per coded bit, positive meaning 0
    std::optional<std::string> text;  // only if the CRC passed
};

class receiver {
public:
    explicit receiver(const format& f)
        : search_(search_plan(f)), despread_(despread_plan(f)), turbo_(need(dsp::turbo::plan::prepare(f.code), "turbo")),
          search_ws_(need(search_.make_workspace(), "search workspace")),
          despread_ws_(need(despread_.make_workspace(), "despread workspace")),
          turbo_ws_(need(turbo_.make_workspace(), "turbo workspace")) {}

    reception receive(dsp::ring_view<dsp::cs16> samples) {
        reception r;

        // 1. Find the training symbols: when, at what frequency, how strong.
        dsp::caf::search_request rq;
        rq.time_center = window / 2, rq.time_span = window;
        // At 13 dB noise alone passed in 1 of 190 recordings; each dB more makes that far
        // rarer, and the search still hears bursts too weak to decode.
        rq.min_snr_db = 14;
        r.found = search_.search(samples, rq, search_ws_);
        if (!r.found) return r;

        // 2. Despread from there. The search gives a fractional delay and the phase at
        // that point; the despreader wants a whole sample, the rest, and the phase there.
        dsp::despread::state start;
        start.sample = std::llrint(r.found.delay);
        start.delay = r.found.delay - double(start.sample);
        start.frequency = 2 * pi * r.found.freq_hz / sample_rate;
        start.phase = std::arg(r.found.amplitude) - start.frequency * start.delay;
        r.soft.resize(despread_.info().bits);
        dsp::despread::outputs symbols;
        symbols.soft = r.soft;
        r.tracked = despread_.run(samples, start, symbols, {}, despread_ws_);
        if (!r.tracked) return r;

        // 3. Decode. The decoder wants log-likelihood ratios: 4 * amplitude / noise power
        // per symbol, times the soft value. The search measured both on known symbols; the
        // despreader's own figures rest on its decisions, many of them wrong at this SNR.
        const double a = std::abs(r.found.amplitude) * reference_amplitude;
        const double llr = 4 * a * double(samples_per_symbol) / r.found.noise_power;
        for (float& v : r.soft) v = float(v * llr);
        r.decoded = decode(r.soft, r.text);
        return r;
    }

    dsp::turbo::result decode(const std::vector<float>& metrics, std::optional<std::string>& text) {
        bits payload(turbo_.info().payload_bits);
        dsp::turbo::outputs out;
        out.accepted = payload;
        const auto r = turbo_.decode(dsp::ring_view<float>(metrics), out, {}, turbo_ws_);
        if (r.classification == dsp::turbo::verdict::accepted) {
            text.emplace(text_length, '\0');
            for (std::size_t i = 0; i < payload.size(); ++i)
                (*text)[i / 8] = char((*text)[i / 8] << 1 | payload[i]);
        }
        return r;
    }

private:
    static constexpr double reference_amplitude = 10000;

    static dsp::caf::plan search_plan(const format& f) {
        std::vector<dsp::cs16> waveform;  // the training symbols as they are sent
        for (std::size_t i = 0; i < training * chips_per_symbol; ++i) {
            const auto c = f.chip(i / chips_per_symbol, i % chips_per_symbol) * float(reference_amplitude);
            waveform.insert(waveform.end(), samples_per_chip,
                            {std::int16_t(std::lrint(c.real())), std::int16_t(std::lrint(c.imag()))});
        }
        dsp::caf::reference_config rc;
        rc.sample_rate_hz = sample_rate;
        const auto ref = need(dsp::caf::reference::prepare(dsp::ring_view<dsp::cs16>(waveform), rc), "reference");
        dsp::caf::plan_config pc;
        pc.freq_span_hz = 2 * max_offset_hz;
        pc.typical_time_span = window;
        return need(dsp::caf::plan::prepare(ref, pc), "search");
    }

    static dsp::despread::plan despread_plan(const format& f) {
        using dsp::despread::region;
        const region regions[] = {{region::kind::training, training}, {region::kind::data, f.layout.size()}};
        dsp::despread::config c;
        c.chips = f.chips;
        c.sequence_count = sequences, c.chips_per_symbol = chips_per_symbol, c.samples_per_chip = samples_per_chip;
        c.regions = {regions, 2};
        c.lags[0] = -1, c.lags[1] = 0, c.lags[2] = 1, c.lag_count = 3;
        c.early_lag = -1, c.late_lag = 1;
        // Narrow loops: a symbol on its own is weaker than its noise.
        c.carrier_bandwidth = 0.005, c.timing_bandwidth = 0.003;
        // For strong symbols the scale is 3: a chip of 4 samples, less the 1 sample to early
        // and late. Here most of both magnitudes is noise, which shrinks their normalised
        // difference about fourfold. With 3 the loop would never see the clock error.
        c.timing_error_scale = 12, c.timing_error_clamp = 5;
        return need(dsp::despread::plan::prepare(c), "despread");
    }

    dsp::caf::plan search_;
    dsp::despread::plan despread_;
    dsp::turbo::plan turbo_;
    dsp::caf::workspace search_ws_;
    dsp::despread::workspace despread_ws_;
    dsp::turbo::workspace turbo_ws_;
};

// -------------------------------------------------- the two ways to run it

const std::string message = "Three blocks, one receiver: found, despread and decoded.";

std::string padded(std::string s) { return s.resize(text_length, ' '), s; }

std::size_t wrong_signs(const std::vector<float>& soft, const bits& coded) {
    std::size_t n = 0;
    for (std::size_t i = 0; i < coded.size(); ++i) n += (soft[i] < 0) != (coded[i] != 0);
    return n;
}

/// One recording, told step by step. True if the text came through.
bool show(const format& f, receiver& rx, double snr_db) {
    std::mt19937 rng(7);
    const bits coded = encode(f, message);
    const recording rec = record(f, coded, snr_db, rng);
    const reception r = rx.receive(rec.samples);
    std::printf("SNR %.1f dB per sample, %.1f dB per symbol\n", snr_db, snr_db + 10 * std::log10(samples_per_symbol));
    std::printf("  sent:     burst at sample %.2f, %+.2f Hz\n", rec.start, rec.offset_hz);
    if (!r.found) return std::printf("  find:     nothing found (%.0f us)\n\n", r.found.stats.execute_us), false;
    std::printf("  find:     sample %.2f +- %.2f, %+.2f +- %.2f Hz, %.1f dB (%.0f us)\n", r.found.delay,
                r.found.delay_sigma, r.found.freq_hz, r.found.freq_sigma_hz, r.found.snr_db,
                r.found.stats.execute_us);
    if (!r.tracked) return std::printf("  despread: %s\n\n", dsp::to_string(r.tracked.code)), false;
    std::printf("  despread: %zu symbols, timing moved %zu times, %.1f %% of coded bits wrong (%.0f us)\n",
                r.tracked.symbols, r.tracked.adjustments, 100.0 * double(wrong_signs(r.soft, coded)) / double(coded.size()),
                r.tracked.stats.execute_us);
    std::printf("  decode:   %s after %u half iterations (%.0f us)\n", dsp::turbo::to_string(r.decoded.classification),
                r.decoded.half_iterations, r.decoded.stats.execute_us);
    if (r.text) std::printf("  text:     \"%s\"\n\n", r.text->c_str());
    else std::printf("  text:     none, rather than a wrong one\n\n");
    return r.text == padded(message);
}

/// Search time depends on where the burst lies and decoding time on the noise, so the
/// middle of the range is what to expect. Meaningful on a quiet machine only.
double median(std::vector<double> t) {
    if (t.empty()) return 0;
    std::nth_element(t.begin(), t.begin() + long(t.size() / 2), t.end());
    return t[t.size() / 2];
}

void sweep(const format& f, receiver& rx, std::size_t trials, double snr_db) {
    std::size_t found = 0, false_finds = 0, decoded = 0, wrong_texts = 0, decoder_alone = 0, wrong_bits = 0;
    std::vector<double> t_find, t_despread, t_decode;
    const double symbol_snr = std::pow(10, snr_db / 10) * double(samples_per_symbol);
    for (std::size_t k = 0; k < trials; ++k) {
        std::mt19937 rng(std::uint32_t(1000 + k));
        std::string text(text_length, ' ');
        for (char& ch : text) ch = char('a' + rng() % 26);
        const bits coded = encode(f, text);
        const recording rec = record(f, coded, snr_db, rng);
        const reception r = rx.receive(rec.samples);
        t_find.push_back(r.found.stats.execute_us);
        if (r.found) {
            const bool right = std::abs(r.found.delay - rec.start) < double(samples_per_chip);
            right ? ++found : ++false_finds;
            if (right && r.tracked) {
                wrong_bits += wrong_signs(r.soft, coded);
                t_despread.push_back(r.tracked.stats.execute_us);
                t_decode.push_back(r.decoded.stats.execute_us);
            }
            if (r.text) r.text == text ? ++decoded : ++wrong_texts;
        }
        // The same block with nothing lost on the way: perfect timing, phase and scale.
        std::normal_distribution<double> noise(0, std::sqrt(0.5 / symbol_snr));
        std::vector<float> ideal;
        for (auto b : coded) ideal.push_back(float(4 * symbol_snr * ((b ? -1 : 1) + noise(rng))));
        std::optional<std::string> t;
        rx.decode(ideal, t);
        decoder_alone += t == text;
    }
    const auto percent = [&](std::size_t n) { return 100.0 * double(n) / double(trials); };
    const double heard = double(std::max<std::size_t>(t_decode.size(), 1) * f.layout.size());
    std::printf("%7.1f %8.1f %8.1f %8.1f %8.1f %8.1f %6zu %6zu %8.0f %8.0f %8.0f\n", snr_db,
                10 * std::log10(symbol_snr), percent(found), 100 * double(wrong_bits) / heard, percent(decoded),
                percent(decoder_alone), false_finds, wrong_texts, median(t_find), median(t_despread),
                median(t_decode));
}

}  // namespace

int main(int argc, char** argv) {
    const format f;
    receiver rx(f);
    if (argc > 3 && std::string(argv[1]) == "--sweep") {
        std::printf("    SNR   symbol    found  bits wrong decoded  decoder  false  wrong     find despread   decode\n"
                    "     dB   SNR dB        %%        %%        %%  alone %%  finds  texts       us       us       us\n");
        for (int i = 3; i < argc; ++i) sweep(f, rx, std::strtoul(argv[2], nullptr, 10), std::atof(argv[i]));
        return 0;
    }
    if (argc > 1) {
        bool all = true;
        for (int i = 1; i < argc; ++i) all = show(f, rx, std::atof(argv[i])) && all;
        return all ? 0 : 1;
    }
    // Works; found, but too noisy to decode; not even found. The last two must fail
    // without inventing a text.
    const bool good = show(f, rx, -20), weak = show(f, rx, -23.5), lost = show(f, rx, -30);
    return good && !weak && !lost ? 0 : 1;
}
