// A GPS L1 C/A receiver built on spat's search and despreader.
//
//   dsp_example_gps [--seconds 60] [--bits 8|2] [--seed N] [--cn0 dB] [--write FILE]
//       Invents a sky, generates the recording an RTL-SDR (8 bits) or a GNSS front end
//       (2 bits) would make of it, receives it, and checks every step against the truth
//       and against theory. Exit code 0 when the receiver got everything right.
//   dsp_example_gps --file FILE [--bits 8|2] [--seconds S] [--doppler HZ]
//       Receives a recording from a real front end: rtl_sdr's interleaved uint8 I/Q at
//       2.046 Msps, or the 2-bit format --write produces. See README.md here.
//
// Receive only: nothing here transmits.
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <algorithm>
#include <vector>

#include "receiver.hpp"
#include "simulate.hpp"

namespace {

using gps::rx::channel;

struct options {
    double seconds = -1;  // 60 when simulating, the whole file otherwise
    int bits = 8;
    unsigned seed = 1;
    double cn0 = 0;
    std::string write, file;
    double doppler = 14000;
    bool quiet = false;
    gps::rx::code_loop code = gps::rx::code_loop::coherent;
    std::size_t expect = 0;  // file mode: succeed if this many satellites are tracked to the end
};

/// Signal-to-noise ratio kept by a quantiser for a weak signal in Gaussian noise of
/// unit variance: (E[x q(x)])^2 / E[q(x)^2] (the correlation of input and output).
template <class Q>
double quantiser_gain(Q q) {
    double xq = 0, qq = 0;
    const double step = 1e-4;
    for (double x = -8; x < 8; x += step) {
        const double p = std::exp(-x * x / 2) / std::sqrt(2 * gps::pi) * step, v = q(x);
        xq += x * v * p, qq += v * v * p;
    }
    return xq * xq / qq;
}

double db(double v) { return 10 * std::log10(v); }

/// Peak a search can reach when the signal's code sits a fraction f of a sample after
/// the sample grid: the correlation's samples R(j - f) (gps::rx::code_shape), interpolated band-limited
/// (as the search interpolates its reference), at their best delay.
double search_gain(int prn, double f) {
    const gps::rx::code_shape shape(prn);
    double best = 0;
    for (double d = f - 0.5; d <= f + 0.5; d += 0.001) {
        double v = 0;
        for (int j = -60; j <= 60; ++j) {
            const double t = d - j, sinc = std::abs(t) < 1e-12 ? 1 : std::sin(gps::pi * t) / (gps::pi * t);
            v += shape(j - f) * sinc;
        }
        best = std::max(best, v);
    }
    return best;
}

double load_average() {
    std::ifstream f("/proc/loadavg");
    double v = -1;
    f >> v;
    return v;
}

/// Reads a recording: rtl_sdr uint8 I/Q, or 2-bit sign-magnitude, two samples a byte.
class file_source {
public:
    file_source(const std::string& path, int bits) : f_(std::fopen(path.c_str(), "rb")), bits_(bits) {}
    ~file_source() {
        if (f_) std::fclose(f_);
    }
    bool ok() const { return f_ != nullptr; }
    std::size_t read(dsp::cs16* out, std::size_t n) {
        if (bits_ == 8) {
            raw_.resize(2 * n);
            const std::size_t got = std::fread(raw_.data(), 2, n, f_);
            for (std::size_t i = 0; i < got; ++i)
                out[i] = {std::int16_t(2 * raw_[2 * i] - 255), std::int16_t(2 * raw_[2 * i + 1] - 255)};
            return got;
        }
        static const std::int16_t level[4] = {1, 3, -1, -3};
        n &= ~std::size_t(1);
        raw_.resize(n / 2);
        const std::size_t got = std::fread(raw_.data(), 1, n / 2, f_);
        for (std::size_t i = 0; i < got; ++i) {
            const unsigned b = raw_[i];
            out[2 * i] = {level[b >> 6 & 3], level[b >> 4 & 3]};
            out[2 * i + 1] = {level[b >> 2 & 3], level[b & 3]};
        }
        return 2 * got;
    }

private:
    std::FILE* f_;
    int bits_;
    std::vector<std::uint8_t> raw_;
};

struct measurement {
    int prn;
    double tx;  // satellite time of transmission
    double cn0;
};

int run(const options& o) {
    const bool simulate = o.file.empty();
    gps::rx::settings rs;
    rs.doppler_span_hz = o.doppler;
    rs.verbose = !o.quiet;
    rs.code = o.code;
    rs.troposphere = !simulate;  // the made-up sky has no atmosphere
    const double fs = rs.sample_rate;

    // C/A code check values from IS-GPS-200 (first ten chips, octal).
    const unsigned expect_octal[6][2] = {{1, 01440}, {2, 01620}, {7, 01131}, {13, 01764}, {24, 01706}, {32, 01712}};
    for (auto& e : expect_octal)
        if (gps::first_chips_octal(int(e[0])) != e[1])
            return std::printf("C/A code of PRN %u is wrong: %o\n", e[0], gps::first_chips_octal(int(e[0]))), 1;

    std::unique_ptr<gps::sim::scenario> sky;
    std::unique_ptr<file_source> file;
    std::FILE* out_file = nullptr;
    std::size_t total = 0;
    if (simulate) {
        gps::sim::config sc;
        sc.seconds = o.seconds, sc.bits = o.bits, sc.seed = o.seed, sc.cn0_offset_db = o.cn0;
        sky = std::make_unique<gps::sim::scenario>(sc);
        total = sky->total_samples();
        if (!o.write.empty() && !(out_file = std::fopen(o.write.c_str(), "wb")))
            return std::printf("cannot write %s\n", o.write.c_str()), 1;
        std::printf("Made-up sky: week %d, %.3f s into it, receiver at %.4f N %.4f E %.0f m, clock %+.1f us, %+.2f ppm\n",
                    sky->week(), sky->start_time(), sc.lat_deg, sc.lon_deg, sc.height, sc.clock_bias * 1e6,
                    sc.clock_drift * 1e6);
        std::printf("%zu satellites above 10 degrees (of %zu); recording %.0f s at %.3f Msps, %d-bit samples\n",
                    sky->satellites().size(), sky->constellation().size(), o.seconds, fs / 1e6, o.bits);
        for (const auto& s : sky->satellites()) {
            const double q0 = sky->tau_minus_rx(s, 0), q1 = sky->tau_minus_rx(s, 2046);
            std::printf("  PRN %2d  elevation %4.1f  azimuth %6.1f  C/N0 %4.1f dB-Hz  Doppler %+7.1f Hz\n", s.eph.prn,
                        s.elevation * 180 / gps::pi, s.azimuth * 180 / gps::pi, s.cn0,
                        gps::f_l1 * (q1 - q0) / (2046 / fs));
        }
    } else {
        file = std::make_unique<file_source>(o.file, o.bits);
        if (!file->ok()) return std::printf("cannot read %s\n", o.file.c_str()), 1;
        total = std::size_t(o.seconds * fs);
        std::printf("Reading %s: %d-bit I/Q at %.3f Msps\n", o.file.c_str(), o.bits, fs / 1e6);
    }
    std::printf("Load average at start: %.1f (on %u cores)\n", load_average(), std::thread::hardware_concurrency());

    gps::rx::sample_ring ring(std::size_t(1) << 22);  // 2 s
    std::size_t produced = 0;
    const auto fill = [&](dsp::cs16* dst, std::size_t n) -> std::size_t {
        n = std::min(n, total - produced);
        std::size_t got = 0;
        if (sky) sky->generate(dst, n, out_file), got = n;
        else got = file->read(dst, n);
        produced += got;
        return got;
    };
    double generate_s = 0;
    const auto timed_append = [&](std::size_t n) {
        const auto t0 = std::chrono::steady_clock::now();
        const std::size_t got = ring.append(n, fill);
        generate_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return got;
    };

    // ---- acquisition: a cold search of all 32 PRNs
    const std::size_t need = rs.start_sample + 30 * gps::rx::samples_per_code + gps::rx::samples_per_code + 40 +
                             rs.coherent_ms * gps::rx::samples_per_code + 64;
    if (timed_append(need) < need) return std::printf("recording too short\n"), 1;
    std::vector<gps::rx::acquisition> acq;
    double acquire_us = 0;
    for (int prn = 1; prn <= 32; ++prn) {
        acq.push_back(gps::rx::acquire(prn, rs, ring.view(0), ring.oldest()));
        acquire_us += acq.back().search_us;
    }
    std::vector<gps::rx::acquisition> found;
    std::size_t rejected = 0;
    for (const auto& a : acq) {
        if (a.found) found.push_back(a);
        rejected += !a.verified;
    }
    std::sort(found.begin(), found.end(), [](auto& a, auto& b) { return a.snr_db > b.snr_db; });
    if (found.size() > std::size_t(rs.max_channels)) found.resize(std::size_t(rs.max_channels));
    std::printf("\nAcquisition: 32 PRNs, %zu ms coherent, +-%.1f kHz, threshold %.0f dB: %zu found, %.1f ms of search "
                "(%.2f ms per PRN); %zu weak detections did not show again\n",
                rs.coherent_ms, rs.doppler_span_hz / 2000, rs.threshold_db, found.size(), acquire_us / 1000,
                acquire_us / 1000 / 32, rejected);

    std::vector<std::unique_ptr<channel>> channels;
    for (const auto& a : found) channels.push_back(std::make_unique<channel>(a.prn, rs, a));

    // ---- tracking, 50 ms of samples at a time
    const std::size_t chunk = 50 * gps::rx::samples_per_code;
    std::int64_t next_report = std::int64_t(5 * fs);
    for (;;) {
        const std::size_t got = timed_append(chunk);
        for (auto& ch : channels) {
            const std::int64_t from = std::max(ch->pointer() - 64, ring.oldest());
            ch->advance(ring.view(from), from);
        }
        if (!o.quiet && ring.written() >= next_report) {
            std::printf("%4.0f s:", double(next_report) / fs);
            for (auto& ch : channels) {
                const auto& s = ch->seconds();
                if (ch->lost()) std::printf("  %2d lost", ch->prn());
                else if (!s.empty()) std::printf("  %2d %4.1f", ch->prn(), s.back().cn0);
            }
            std::printf("  (PRN, C/N0 in dB-Hz)\n");
            next_report += std::int64_t(5 * fs);
        }
        if (got < chunk) break;
    }
    if (out_file) std::fclose(out_file);
    for (auto& ch : channels) ch->finish();
    const double seconds = double(ring.written()) / fs;

    // ---- theory for the quantisation used
    const double gain8 = quantiser_gain([](double x) {
        return 2 * std::clamp(std::floor(x * 24 + 128), 0.0, 255.0) - 255;
    });
    const double gain2 = quantiser_gain([](double x) { return x >= 0 ? (x > 1 ? 3 : 1) : (x < -1 ? -3 : -1); });
    const double quant_db = -db(o.bits == 8 ? gain8 : gain2);
    std::vector<std::string> failed;
    const auto check = [&](bool ok, const char* what) {
        if (!ok && std::find(failed.begin(), failed.end(), what) == failed.end()) failed.push_back(what);
    };

    // The other satellites raise the noise floor: each adds its power times the chip
    // period, I0 = sum C_j Tc (the spectral density of a BPSK code near the carrier).
    const auto interference_db = [&](int prn) {
        double sum = 0;
        if (sky)
            for (const auto& s : sky->satellites())
                if (s.eph.prn != prn) sum += std::pow(10, s.cn0 / 10) / gps::chip_rate;
        return db(1 + sum);
    };

    // ---- acquisition against the truth
    std::printf("\nAcquisition against %s:\n", simulate ? "the truth" : "nothing (a real recording)");
    std::printf("  PRN  SNR dB  expect  delay (samples)       Doppler (Hz)            window\n");
    for (const auto& a : found) {
        std::printf("  %3d  %6.1f", a.prn, a.snr_db);
        const gps::sim::satellite* truth = nullptr;
        if (sky)
            for (const auto& s : sky->satellites())
                if (s.eph.prn == a.prn) truth = &s;
        if (truth) {
            // The epoch nearest the found one, in replica-start convention (+0.5).
            const double n = a.delay;
            const double chips = (sky->tau(*truth, n) - sky->first_subframe_time()) * gps::chip_rate;
            const double frac = chips / gps::code_length - std::round(chips / gps::code_length);
            const double true_delay = n - frac * 2046 + 0.5;
            const double q0 = sky->tau_minus_rx(*truth, n), q1 = sky->tau_minus_rx(*truth, n + 2046);
            const double true_freq = gps::f_l1 * (q1 - q0) / (2046 / fs);
            const double expect = truth->cn0 + db(double(rs.coherent_ms) * 1e-3) - quant_db - interference_db(a.prn) +
                                  20 * std::log10(search_gain(a.prn, true_delay - std::floor(true_delay)));
            std::printf("  %6.1f  %8.2f %+5.2f (%3.1f sig)  %+8.1f %+5.1f (%3.1f sig)  %d\n", expect, a.delay,
                        a.delay - true_delay, std::abs(a.delay - true_delay) / a.delay_sigma, a.freq_hz,
                        a.freq_hz - true_freq, std::abs(a.freq_hz - true_freq) / a.freq_sigma, a.window);
            check(std::abs(a.delay - true_delay) < 1, "acquisition delay within one sample");
            check(std::abs(a.freq_hz - true_freq) < 100, "acquisition Doppler within 100 Hz");
        } else {
            std::printf("  %6s  %8.2f +-%4.2f              %+8.1f +-%4.1f             %d%s\n", "", a.delay, a.delay_sigma,
                        a.freq_hz, a.freq_sigma, a.window, sky ? "  FALSE DETECTION" : "");
            if (sky) check(false, "no false detections");
        }
    }
    if (sky)
        for (const auto& s : sky->satellites()) {
            bool seen = false;
            for (const auto& a : found) seen |= a.prn == s.eph.prn;
            if (!seen) std::printf("  PRN %d (C/N0 %.1f) was not found\n", s.eph.prn, s.cn0);
            check(seen || s.cn0 < 37, "every satellite of 37 dB-Hz or more found");
        }

    // ---- tracking and navigation data
    std::printf("\nTracking (C/N0 the mean over the run; expected: the true C/N0, minus %.2f dB for %d-bit samples, minus\n"
                "the other satellites' share of the noise, minus the prompt's loss to the sub-sample code offset):\n",
                quant_db, o.bits);
    std::printf("  PRN  C/N0  expect  locked       bit sync  frame   ephemeris  subframes  parity fails  bit errors\n");
    std::size_t locked_all = 0;
    double track_us = 0, track_symbols = 0;
    for (auto& ch : channels) {
        double cn0 = 0, offset_gain2 = 0;
        std::size_t n = 0;
        for (const auto& s : ch->seconds())
            if (s.valid && &s != &ch->seconds().front()) cn0 += std::pow(10, s.cn0 / 10), offset_gain2 += s.offset_gain2, ++n;
        cn0 = n ? db(cn0 / double(n)) : 0, offset_gain2 = n ? offset_gain2 / double(n) : 1;
        track_us += ch->track_us(), track_symbols += double(ch->symbols());
        locked_all += !ch->lost();
        std::printf("  %3d  %4.1f", ch->prn(), cn0);
        const gps::sim::satellite* truth = nullptr;
        if (sky)
            for (const auto& s : sky->satellites())
                if (s.eph.prn == ch->prn()) truth = &s;
        if (truth) {
            const double expect = truth->cn0 - quant_db - interference_db(ch->prn()) + db(offset_gain2);
            std::printf("  %5.1f ", expect);
            check(std::abs(cn0 - expect) < 1, "tracked C/N0 within 1 dB of theory");
        }
        else std::printf("  %5s ", "");
        if (ch->lost()) std::printf("  lost %4.1f s", ch->lost_at());
        else std::printf("  all %4.0f s", seconds);
        std::printf("  %-8s  %-6s  %-9s  %9zu  %12zu", ch->bit_edge() >= 0 ? "yes" : "no",
                    ch->anchored() ? "yes" : "no", ch->has_ephemeris() ? "yes" : "no", ch->subframes(),
                    ch->parity_failures());
        if (truth) {
            std::size_t errors = 0, compared = 0;
            for (const auto& [tau, bit] : ch->decoded_bits()) {
                const int sent = sky->nav_bit(*truth, tau + 1e-4);
                if (sent == 0) continue;
                ++compared, errors += (sent < 0) != (bit == 1);
            }
            std::printf("  %zu of %zu", errors, compared);
            if (truth->cn0 >= 37) {
                check(errors == 0, "no bit errors at 37 dB-Hz or more");
                check(ch->has_ephemeris(), "ephemeris decoded at 37 dB-Hz or more");
                check(!ch->lost(), "no loss of lock at 37 dB-Hz or more");
            }
            if (ch->has_ephemeris()) {
                const auto& a = ch->eph();
                const auto& b = truth->eph;
                check(a.sqrt_a == b.sqrt_a && a.e == b.e && a.m0 == b.m0 && a.omega0 == b.omega0 && a.i0 == b.i0 &&
                          a.omega == b.omega && a.af0 == b.af0 && a.toe == b.toe && a.cuc == b.cuc && a.idot == b.idot,
                      "decoded ephemeris equals the broadcast one");
            }
        }
        std::printf("\n");
    }
    if (sky) check(locked_all >= 4, "at least four satellites tracked throughout");

    // ---- measurements and fixes, once per second of receiver time
    std::printf("\nFixes, one per second (clock: receiver time guessed from the first fix's pseudoranges)\n");
    struct fix_row {
        double t;
        gps::fix f;
        std::size_t sats;
    };
    std::vector<fix_row> fixes;
    std::optional<double> rx0;
    gps::vec3 start{0, 0, 0};
    struct pr_stats {
        int prn;
        double sum[2] = {0, 0}, sum2[2] = {0, 0}, theory2[2] = {0, 0};
        std::size_t n = 0;
    };
    std::vector<pr_stats> prs;
    for (auto& ch : channels) prs.push_back({ch->prn()});
    using est = gps::rx::channel::estimator;
    for (double m = 1; m * fs < double(ring.written()) - fs * 0.05; m += 1) {
        const double n = m * fs;
        std::vector<gps::observation> obs;
        for (std::size_t k = 0; k < channels.size(); ++k) {
            auto& ch = channels[k];
            if (!ch->has_ephemeris()) continue;
            const auto tx = ch->transmit_time(n, est::coherent);
            const auto* st = ch->stats_at(n);
            if (!tx || !st) continue;
            // Theory, with the C/N0 at the full correlation peak (the measured one is the
            // prompt's, which loses to the sub-sample code offset):
            //   coherent fit over W = 1 s: sigma^2 = 1 / (C/N0 W) samples^2;
            //   a first-order code loop of bandwidth B: sigma^2 = 2 B / (C/N0) samples^2,
            //   times (1 + 2 / (T C/N0)) (T = 1 ms) for the despreader's noncoherent one.
            const double cn0 = std::pow(10, st->cn0 / 10) / st->offset_gain2;
            const double sigma_fit = std::sqrt(1 / cn0) * gps::c / fs;
            const double b = rs.narrow_timing / 1e-3;
            const double squaring = rs.code == gps::rx::code_loop::despreader ? 1 + 2 / (1e-3 * cn0) : 1;
            const double sigma_dll = std::sqrt(2 * b / cn0 * squaring) * gps::c / fs;
            gps::observation ob;
            ob.eph = &ch->eph();
            ob.tx_time = *tx;
            ob.sigma = sigma_fit;
            obs.push_back(ob);
            if (sky) {
                const auto tx2 = ch->transmit_time(n, est::loop);
                for (const auto& s : sky->satellites())
                    if (s.eph.prn == ch->prn() && tx2) {
                        const double truth = sky->tau(s, n);
                        const double e0 = -(*tx - truth) * gps::c, e1 = -(*tx2 - truth) * gps::c;  // pseudorange errors, m
                        auto& p = prs[k];
                        p.sum[0] += e0, p.sum2[0] += e0 * e0, p.theory2[0] += sigma_fit * sigma_fit;
                        p.sum[1] += e1, p.sum2[1] += e1 * e1, p.theory2[1] += sigma_dll * sigma_dll;
                        ++p.n;
                    }
            }
        }
        if (obs.size() < 4) continue;
        if (!rx0) {
            double latest = 0;
            for (const auto& ob : obs) latest = std::max(latest, ob.tx_time);
            rx0 = std::round((latest + 0.075) * 1000) / 1000 - (n / fs);
        }
        const double rx_time = *rx0 + n / fs;
        const auto f = gps::solve(obs, rx_time, start, rs.troposphere);
        if (!f.ok) continue;
        start = f.pos;
        fixes.push_back({n / fs, f, obs.size()});
    }

    if (sky) {
        std::printf("  Pseudorange errors against the truth, once a second (m): the coherent fit the fixes use, and the\n"
                    "  code loop's own estimate (%s loop, B = %.0f Hz). Theory: README.md.\n",
                    rs.code == gps::rx::code_loop::coherent ? "coherent" : "the despreader's", rs.narrow_timing / 1e-3);
        std::printf("    PRN  epochs   fit: mean  scatter  theory   loop: mean  scatter  theory\n");
        for (const auto& p : prs)
            if (p.n) {
                double mean[2], rms[2], theory[2];
                for (int i = 0; i < 2; ++i) {
                    mean[i] = p.sum[i] / double(p.n);
                    rms[i] = std::sqrt(std::max(0.0, p.sum2[i] / double(p.n) - mean[i] * mean[i]));
                    theory[i] = std::sqrt(p.theory2[i] / double(p.n));
                }
                std::printf("    %3d  %6zu      %+6.2f   %6.2f  %6.2f         %+6.2f   %6.2f  %6.2f\n", p.prn, p.n,
                            mean[0], rms[0], theory[0], mean[1], rms[1], theory[1]);
                check(std::abs(mean[0]) < 4 * theory[0] / std::sqrt(double(p.n)) + 0.3,
                      "pseudorange bias of the fit within four standard errors");
                check(rms[0] < 1.5 * theory[0] + 0.1, "pseudorange scatter of the fit within 1.5 times theory");
            }
    }
    double lat, lon, h;
    double e2 = 0, n2 = 0, u2 = 0, se = 0, sn = 0, su = 0, predicted2 = 0;
    std::vector<double> times, biases;
    gps::vec3 mean_pos{0, 0, 0};
    for (const auto& r : fixes) mean_pos.x += r.f.pos.x, mean_pos.y += r.f.pos.y, mean_pos.z += r.f.pos.z;
    if (!fixes.empty()) mean_pos.x /= double(fixes.size()), mean_pos.y /= double(fixes.size()), mean_pos.z /= double(fixes.size());
    const gps::vec3 reference = sky ? sky->receiver() : mean_pos;
    gps::to_geodetic(reference, lat, lon, h);
    for (const auto& r : fixes) {
        const auto d = gps::to_enu(r.f.pos - reference, lat, lon);
        se += d.x, sn += d.y, su += d.z, e2 += d.x * d.x, n2 += d.y * d.y, u2 += d.z * d.z;
        predicted2 += r.f.predicted_sigma_3d * r.f.predicted_sigma_3d;
        times.push_back(r.t), biases.push_back(r.f.bias);
    }
    const double k = double(fixes.size());
    if (!fixes.empty()) {
        const auto& last = fixes.back();
        std::printf("  %zu fixes from %.0f s to %.0f s, %zu satellites in the last, PDOP %.2f, residual RMS %.2f m\n",
                    fixes.size(), fixes.front().t, last.t, last.sats, last.f.pdop, last.f.rms_residual);
        double plat, plon, ph;
        gps::to_geodetic(mean_pos, plat, plon, ph);
        std::printf("  Mean position: %.6f N %.6f E, %.1f m (WGS-84)\n", plat * 180 / gps::pi, plon * 180 / gps::pi, ph);
        if (sky) {
            const double rms3 = std::sqrt((e2 + n2 + u2) / k), predicted = std::sqrt(predicted2 / k);
            std::printf("  Error against the made-up position: mean east %+.2f north %+.2f up %+.2f m; RMS 3D %.2f m "
                        "(predicted from geometry and theory: %.2f m)\n",
                        se / k, sn / k, su / k, rms3, predicted);
            check(rms3 < 3 * predicted + 2, "3D error within three times the prediction");
        } else {
            std::printf("  Scatter about the mean: east %.2f north %.2f up %.2f m RMS\n",
                        std::sqrt(e2 / k - se * se / k / k), std::sqrt(n2 / k - sn * sn / k / k),
                        std::sqrt(u2 / k - su * su / k / k));
        }
        // Clock: bias and drift (a straight line through the biases).
        double mt = 0, mb = 0, stt = 0, stb = 0;
        for (std::size_t i = 0; i < times.size(); ++i) mt += times[i], mb += biases[i];
        mt /= k, mb /= k;
        for (std::size_t i = 0; i < times.size(); ++i)
            stt += (times[i] - mt) * (times[i] - mt), stb += (times[i] - mt) * (biases[i] - mb);
        const double drift = times.size() > 1 ? stb / stt : 0;
        std::printf("  Receiver clock: %+.3f ppm", drift * 1e6);
        if (sky) {
            // The truth for this receiver's own time scale: rx0 + n / fs - GPS time.
            double err = 0;
            for (const auto& r : fixes) {
                const double n = r.t * fs;
                const double truth = *rx0 + n / fs - sky->gps_time(n);
                err = std::max(err, std::abs(r.f.bias - truth) * gps::c);
            }
            std::printf(" (true %+.3f ppm); bias error at most %.2f m", sky->settings().clock_drift * 1e6, err);
            check(std::abs(drift - sky->settings().clock_drift) < 0.01e-6, "clock drift within 0.01 ppm");
        }
        std::printf("\n");
    } else {
        std::printf("  no fixes (fewer than four satellites with ephemeris)\n");
        if (sky) check(false, "fixes");
    }

    // ---- cost
    const double ns_per_sample = track_us * 1e3 / (track_symbols * double(gps::rx::samples_per_code));
    std::printf("\nCost on this machine (load average now %.1f, so take the times as upper bounds):\n", load_average());
    std::printf("  acquisition: %.1f ms for 32 PRNs\n", acquire_us / 1000);
    std::printf("  tracking: %.2f ns per sample per channel (3 lags), %.2f %% of one core per channel, %zu channels "
                "%.1f %%\n",
                ns_per_sample, ns_per_sample * fs * 1e-7, channels.size(), ns_per_sample * fs * 1e-7 * double(channels.size()));
    if (sky) std::printf("  generating the recording: %.1f s for %.0f s\n", generate_s, seconds);
    std::printf("  quantisation loss, theory: 8-bit (sigma 24 LSB) %.3f dB, 2-bit (threshold 1 sigma, levels 1 and 3) %.3f dB\n",
                -db(gain8), -db(gain2));
    if (sky) {
        for (const auto& f : failed) std::printf("CHECK FAILED: %s\n", f.c_str());
        if (failed.empty()) std::printf("\nAll checks passed.\n");
        return failed.empty() ? 0 : 1;
    }
    if (o.expect) return locked_all >= o.expect ? 0 : (std::printf("fewer than %zu satellites tracked\n", o.expect), 1);
    return fixes.empty() ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
    options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        const auto value = [&]() -> const char* {
            if (i + 1 >= argc) std::printf("%s needs a value\n", a.c_str()), std::exit(2);
            return argv[++i];
        };
        if (a == "--seconds") o.seconds = std::atof(value());
        else if (a == "--bits") o.bits = std::atoi(value());
        else if (a == "--seed") o.seed = unsigned(std::atoi(value()));
        else if (a == "--cn0") o.cn0 = std::atof(value());
        else if (a == "--write") o.write = value();
        else if (a == "--file") o.file = value();
        else if (a == "--doppler") o.doppler = std::atof(value());
        else if (a == "--quiet") o.quiet = true;
        else if (a == "--code-loop") {
            const std::string v = value();
            if (v == "coherent") o.code = gps::rx::code_loop::coherent;
            else if (v == "despreader") o.code = gps::rx::code_loop::despreader;
            else return std::printf("--code-loop is coherent or despreader\n"), 2;
        }
        else if (a == "--expect") o.expect = std::size_t(std::atoi(value()));
        else {
            std::printf("usage: %s [--seconds S] [--bits 8|2] [--seed N] [--cn0 dB] [--write FILE] [--code-loop coherent|despreader] [--quiet]\n"
                        "       %s --file FILE [--bits 8|2] [--seconds S] [--doppler HZ] [--expect N]\n",
                        argv[0], argv[0]);
            return 2;
        }
    }
    if (o.bits != 8 && o.bits != 2) return std::printf("--bits is 8 or 2\n"), 2;
    if (o.seconds < 0) o.seconds = o.file.empty() ? 60 : 1e7;
    return run(o);
}
