// A made-up GPS sky and the samples a receiver would record from it.
//
// The constellation is invented but self-consistent: 24 satellites on Keplerian
// orbits with small harmonic perturbations, each broadcasting its own ephemeris in
// subframes 1 to 3. The generator places the satellites with exactly the broadcast
// (quantised) ephemeris, so a receiver that decodes the message correctly must land
// on the invented position. Everything a signal carries follows from one function per
// satellite, its satellite clock time at reception, tau(t_r):
//   code phase  = tau * 1.023 MHz,       nav bit = tau / 20 ms,
//   carrier     = 2 pi f_L1 (tau - t_r)  (the local oscillator runs on receiver time),
// with tau = t - flight(t) + clock_sv and t_r = t + bias(t), t the true GPS time.
//
// Not modelled: ionosphere, troposphere, multipath, satellite or receiver motion
// beyond the Earth's rotation, front-end filtering other than integration over one
// sample, and RTL-SDR impairments (DC offset, I/Q imbalance).
#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "dsp/views.hpp"
#include "gps.hpp"

namespace gps::sim {

struct config {
    double seconds = 60;
    double sample_rate = 2.046e6;
    unsigned seed = 1;
    int bits = 8;              // 8: RTL-SDR style uint8 I/Q; 2: sign-magnitude
    double cn0_offset_db = 0;  // added to every satellite's C/N0
    double lat_deg = 47.0, lon_deg = 8.0, height = 500;
    double clock_bias = 237e-6;  // receiver clock minus GPS time at the start, s
    double clock_drift = 0.8e-6; // fractional frequency error of the receiver's crystal
    double noise_lsb = 24;       // 8-bit: noise standard deviation per component, in LSB
    double threshold = 1.0;      // 2-bit: magnitude threshold over the noise sigma
};

struct satellite {
    ephemeris eph;
    double cn0 = 0;  // dB-Hz
    double elevation = 0, azimuth = 0;
    std::array<std::int8_t, code_length> code{};  // +-1
    std::vector<std::int8_t> nav;  // +-1 per 20 ms bit, from the scenario's first subframe
    double amplitude = 0;          // per sample, with unit noise variance per component
};

/// Fast uniform bits and Gaussian pairs (xoshiro256+ and the polar method).
struct noise_source {
    std::uint64_t s[4];
    explicit noise_source(std::uint64_t seed) {
        for (auto& v : s) {
            seed += 0x9E3779B97F4A7C15ull;
            std::uint64_t z = seed;
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
            z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
            v = z ^ (z >> 31);
        }
    }
    std::uint64_t next() {
        const std::uint64_t r = s[0] + s[3], t = s[1] << 17;
        s[2] ^= s[0], s[3] ^= s[1], s[1] ^= s[2], s[0] ^= s[3], s[2] ^= t;
        s[3] = (s[3] << 45) | (s[3] >> 19);
        return r;
    }
    double uniform() { return double(next() >> 11) * 0x1.0p-53; }
    void pair(double& a, double& b) {
        for (;;) {
            const double u = 2 * uniform() - 1, v = 2 * uniform() - 1, q = u * u + v * v;
            if (q >= 1 || q == 0) continue;
            const double m = std::sqrt(-2 * std::log(q) / q);
            a = u * m, b = v * m;
            return;
        }
    }
};

class scenario {
public:
    explicit scenario(const config& c) : c_(c), noise_(c.seed * 7919u + 13u) {
        std::mt19937 rng(c.seed);
        std::uniform_real_distribution<double> uni(0, 1);
        receiver_ = to_ecef(c.lat_deg * pi / 180, c.lon_deg * pi / 180, c.height);

        // The week and the time of day are invented too. Each draw is its own statement.
        week_ = 2400 + int(rng() % 100);
        const double start = 86400.0 * double(rng() % 7) + 3600.0 * (2 + double(rng() % 20)) + 0.001 * double(rng() % 1000000);

        // 24 slots in six planes; PRNs drawn from 1..32.
        std::vector<int> prns(32);
        for (int i = 0; i < 32; ++i) prns[std::size_t(i)] = i + 1;
        std::shuffle(prns.begin(), prns.end(), rng);
        std::vector<ephemeris> all;
        const double toe = std::floor(start / 7200) * 7200 + 7200;  // the next even two hours
        for (int plane = 0; plane < 6; ++plane)
            for (int slot = 0; slot < 4; ++slot) {
                ephemeris e;
                e.prn = prns[std::size_t(plane * 4 + slot)];
                e.week = week_ % 1024;
                e.iode = int(rng() % 256);
                e.iodc = e.iode;
                e.ura = 0, e.health = 0;
                e.toe = e.toc = toe;
                const double jitter = uni(rng) - 0.5;
                e.sqrt_a = 5153.6 + 0.6 * jitter;
                e.e = 0.002 + 0.016 * uni(rng);
                e.i0 = (55 + 2 * (uni(rng) - 0.5)) * pi / 180;
                e.omega0 = (60.0 * plane + 13.7) * pi / 180 + 0.01 * (uni(rng) - 0.5);
                e.omega = 2 * pi * uni(rng) - pi;
                const double u0 = (90.0 * slot + 15.0 * plane) * pi / 180;
                e.m0 = std::remainder(u0 - e.omega, 2 * pi);
                e.delta_n = 4.5e-9 + 1e-9 * (uni(rng) - 0.5);
                e.omega_dot = -8.0e-9 + 0.4e-9 * (uni(rng) - 0.5);
                e.idot = 2e-10 * (uni(rng) - 0.5);
                e.cuc = 4e-6 * (uni(rng) - 0.5), e.cus = 1.6e-5 * (uni(rng) - 0.5);
                e.crc = 200 + 100 * (uni(rng) - 0.5), e.crs = 80 * (uni(rng) - 0.5);
                e.cic = 2e-7 * (uni(rng) - 0.5), e.cis = 2e-7 * (uni(rng) - 0.5);
                e.af0 = 8e-4 * (uni(rng) - 0.5), e.af1 = 2e-11 * (uni(rng) - 0.5), e.af2 = 0;
                e.tgd = 1.6e-8 * (uni(rng) - 0.5);
                all.push_back(quantised(e));
            }

        // Start at the first time, every ten minutes from `start`, with at least six
        // satellites 10 degrees above the horizon.
        for (int k = 0; k < 24; ++k) {
            const double t = start + 600.0 * k;
            int visible = 0;
            for (const auto& e : all) visible += elevation_of(e, t) > 10 * pi / 180;
            if (visible >= 6 || k == 23) {
                start_ = t;
                break;
            }
        }
        // Satellite time of the first transmitted subframe used: a whole subframe
        // before the start, so the stream covers the earliest signal received.
        t0_ = std::floor(start_ / 6) * 6 - 6;
        const double end = start_ + c.seconds + 1;
        for (const auto& e : all) {
            double el, az;
            const double t = start_ + c.seconds / 2;
            const auto s = satellite_position(e, t);
            look_angles(receiver_, {s.pos[0], s.pos[1], s.pos[2]}, el, az);
            if (el < 10 * pi / 180) continue;
            satellite sat;
            sat.eph = e, sat.elevation = el, sat.azimuth = az;
            sat.cn0 = std::round(10 * (37 + 11 * std::sin(el))) / 10 + c.cn0_offset_db;
            sat.amplitude = std::sqrt(std::pow(10.0, sat.cn0 / 10) * 2 / c.sample_rate);
            const auto bits = ca_code(e.prn);
            for (int i = 0; i < code_length; ++i) sat.code[std::size_t(i)] = bits[std::size_t(i)] ? -1 : 1;
            sat.nav = navigation_bits(e, t0_, end);
            sats_.push_back(std::move(sat));
        }
        std::sort(sats_.begin(), sats_.end(), [](const satellite& a, const satellite& b) { return a.eph.prn < b.eph.prn; });
        constellation_ = all;
        state_.resize(sats_.size());
    }

    const config& settings() const { return c_; }
    const std::vector<satellite>& satellites() const { return sats_; }
    const std::vector<ephemeris>& constellation() const { return constellation_; }
    vec3 receiver() const { return receiver_; }
    double start_time() const { return start_; }  // GPS time of sample 0, seconds of week
    double first_subframe_time() const { return t0_; }
    int week() const { return week_; }
    std::size_t total_samples() const { return std::size_t(std::llround(c_.seconds * c_.sample_rate)); }

    /// Receiver clock bias (s) at sample n: receiver time minus GPS time.
    double bias(double n) const { return c_.clock_bias + c_.clock_drift * n / c_.sample_rate; }
    /// GPS time of sample n.
    double gps_time(double n) const { return start_ + n / c_.sample_rate - c_.clock_drift * n / c_.sample_rate; }
    /// Receiver clock reading at sample n.
    double receiver_time(double n) const { return start_ + c_.clock_bias + n / c_.sample_rate; }

    /// Satellite clock time at reception minus receiver time, at sample n (seconds;
    /// about -0.07). The pseudorange is -c times this.
    double tau_minus_rx(const satellite& s, double n) const {
        const double t = gps_time(n);
        const double flight = flight_time(s.eph, receiver_, t);
        return -flight + satellite_clock(s.eph, t - flight) - bias(n);
    }
    /// Satellite time at reception, seconds of week.
    double tau(const satellite& s, double n) const { return receiver_time(n) + tau_minus_rx(s, n); }

    /// Fills `out` with the next samples, quantised as the configured front end does,
    /// and writes the raw recording to `file` if given.
    void generate(dsp::cs16* out, std::size_t count, std::FILE* file = nullptr) {
        const double fs = c_.sample_rate;
        const std::size_t block = std::size_t(std::llround(fs / 1000));
        std::vector<double> re(block), im(block);
        std::vector<std::uint8_t> raw;
        std::size_t done = 0;
        while (done < count) {
            const std::size_t n0 = produced_;
            const std::size_t len = std::min(block - n0 % block, count - done);
            std::fill(re.begin(), re.begin() + std::ptrdiff_t(len), 0.0);
            std::fill(im.begin(), im.begin() + std::ptrdiff_t(len), 0.0);
            for (std::size_t k = 0; k < sats_.size(); ++k) add_satellite(k, n0, len, re.data(), im.data());
            for (std::size_t i = 0; i < len; ++i) {
                double a, b;
                noise_.pair(a, b);
                re[i] += a, im[i] += b;
            }
            quantise(re.data(), im.data(), len, out + done, file ? &raw : nullptr);
            if (file) std::fwrite(raw.data(), 1, raw.size(), file);
            done += len;
            produced_ += len;
        }
    }

    /// Transmitted nav bit (+-1) of a satellite at satellite time tau, 0 if outside.
    int nav_bit(const satellite& s, double tau_seconds) const {
        const double k = std::floor((tau_seconds - t0_) * 50 + 1e-9);
        if (k < 0 || k >= double(s.nav.size())) return 0;
        return s.nav[std::size_t(k)];
    }

private:
    static ephemeris quantised(const ephemeris& e) {
        // Round every value to what the message can carry, through the encoder.
        std::uint32_t words[3][10];
        encode_ephemeris(e, words);
        ephemeris_decoder d;
        for (int i = 0; i < 3; ++i) d.add(i + 1, words[i]);
        return d.get(e.prn);
    }

    double elevation_of(const ephemeris& e, double t) const {
        double el, az;
        const auto s = satellite_position(e, t);
        look_angles(receiver_, {s.pos[0], s.pos[1], s.pos[2]}, el, az);
        return el;
    }

    /// Transmitted LNAV bits (+-1, D = 0 sent as +1) from subframe start `from` to `to`.
    std::vector<std::int8_t> navigation_bits(const ephemeris& e, double from, double to) const {
        std::uint32_t eph_words[3][10] = {};
        encode_ephemeris(e, eph_words);
        std::vector<std::int8_t> out;
        unsigned d29 = 0, d30 = 0;
        for (double t = from; t < to + 6; t += 6) {
            const long long sf = std::llround(t / 6);  // subframe count in the week
            const int id = int(sf % 5) + 1;
            std::uint32_t data[10] = {};
            if (id <= 3)
                for (int w = 2; w < 10; ++w) data[w] = eph_words[id - 1][w];
            else
                for (int w = 2; w < 10; ++w) data[w] = (w == 2 ? 0x400000u | std::uint32_t(id) << 16 : 0u) | 0x00AAAAu;
            data[0] = 0x8Bu << 16;  // preamble, TLM message 0
            const std::uint32_t tow = std::uint32_t((sf + 1) % 100800);
            data[1] = tow << 7 | std::uint32_t(id) << 2;
            for (int w = 0; w < 10; ++w) {
                std::uint32_t d = data[w];
                if (w == 1 || w == 9) {
                    // Bits 23 and 24 make the word's last two parity bits zero.
                    for (std::uint32_t t2 = 0; t2 < 4; ++t2) {
                        const std::uint32_t trial = (d & ~3u) | t2;
                        if ((encode_word(trial, d29, d30) & 3u) == 0) {
                            d = trial;
                            break;
                        }
                    }
                }
                const std::uint32_t word = encode_word(d, d29, d30);
                for (int b = 29; b >= 0; --b) out.push_back(word >> b & 1u ? -1 : 1);
                d29 = word >> 1 & 1u, d30 = word & 1u;
            }
        }
        return out;
    }

    struct sat_state {
        std::size_t block_start = SIZE_MAX;
        double chips0 = 0, chips_step = 0;  // chips from t0 at block_start, per sample
        double phase0 = 0, phase_step = 0;  // carrier radians, per sample
    };

    void add_satellite(std::size_t k, std::size_t n0, std::size_t len, double* re, double* im) {
        const satellite& s = sats_[k];
        const double fs = c_.sample_rate, block = std::round(fs / 1000);
        const std::size_t b0 = n0 / std::size_t(block) * std::size_t(block);
        sat_state& st = state_[k];
        if (st.block_start != b0) {
            // Exact values at both ends of this millisecond; linear in between.
            const double q0 = tau_minus_rx(s, double(b0)), q1 = tau_minus_rx(s, double(b0) + block);
            const double r0 = receiver_time(double(b0)) - t0_, r1 = receiver_time(double(b0) + block) - t0_;
            st.block_start = b0;
            st.chips0 = (r0 + q0) * chip_rate;
            st.chips_step = ((r1 + q1) - (r0 + q0)) * chip_rate / block;
            st.phase0 = std::remainder(2 * pi * f_l1 * q0, 2 * pi);
            st.phase_step = 2 * pi * f_l1 * (q1 - q0) / block;
        }
        const double offset = double(n0 - b0);
        const double first = st.chips0 + st.chips_step * offset, h = st.chips_step / 2;
        // Chip values (code times data) covering this stretch, from chip g0 on.
        const long long g0 = (long long)std::floor(first - h) - 1;
        const std::size_t span = std::size_t(std::ceil(st.chips_step * double(len))) + 4;
        if (chips_.size() < span) chips_.resize(span);
        long long ci = g0 % code_length;
        long long bi = g0 / 20460;
        long long within = g0 % 20460;
        for (std::size_t i = 0; i < span; ++i) {
            const int d = bi >= 0 && bi < (long long)s.nav.size() ? s.nav[std::size_t(bi)] : 1;
            chips_[i] = double(s.code[std::size_t(ci)] * d);
            if (++ci == code_length) ci = 0;
            if (++within == 20460) within = 0, ++bi;
        }
        // Integrate the chip waveform over each sample (centred on it), then rotate.
        const double a = s.amplitude;
        std::complex<double> z = std::polar(a, st.phase0 + st.phase_step * offset);
        const std::complex<double> w = std::polar(1.0, st.phase_step);
        const double local0 = first - double(g0);
        for (std::size_t i = 0; i < len; ++i) {
            const double x = local0 + st.chips_step * double(i);
            const double lo = x - h, hi = x + h;
            const std::size_t il = std::size_t(lo), ih = std::size_t(hi);
            double v = chips_[il];
            if (ih != il) {
                const double wl = (double(ih) - lo) / (2 * h);
                v = wl * chips_[il] + (1 - wl) * chips_[ih];
            }
            re[i] += v * z.real(), im[i] += v * z.imag();
            z *= w;
        }
    }

    void quantise(const double* re, const double* im, std::size_t len, dsp::cs16* out, std::vector<std::uint8_t>* raw) {
        if (raw) raw->clear();
        if (c_.bits == 8) {
            const double g = c_.noise_lsb;
            auto q = [&](double v) {
                const double u = std::clamp(std::floor(v * g + 128), 0.0, 255.0);
                return int(u);
            };
            for (std::size_t i = 0; i < len; ++i) {
                const int u = q(re[i]), v = q(im[i]);
                out[i] = {std::int16_t(2 * u - 255), std::int16_t(2 * v - 255)};
                if (raw) raw->push_back(std::uint8_t(u)), raw->push_back(std::uint8_t(v));
            }
        } else {
            const double t = c_.threshold;
            auto q = [&](double v) { return v >= 0 ? (v > t ? 1 : 0) : (v < -t ? 3 : 2); };  // sign, magnitude
            static const std::int16_t level[4] = {1, 3, -1, -3};
            for (std::size_t i = 0; i < len; ++i) {
                const int a = q(re[i]), b = q(im[i]);
                out[i] = {level[a], level[b]};
                if (raw) {
                    // Two complex samples per byte: I0 Q0 I1 Q1, two bits each, from the top.
                    const std::size_t at = produced_ + i;
                    if (at % 2 == 0) pending_ = std::uint8_t(a << 6 | b << 4);
                    else raw->push_back(std::uint8_t(pending_ | a << 2 | b));
                }
            }
        }
    }

    config c_;
    noise_source noise_;
    vec3 receiver_;
    int week_ = 0;
    double start_ = 0, t0_ = 0;
    std::vector<satellite> sats_;
    std::vector<ephemeris> constellation_;
    std::vector<sat_state> state_;
    std::vector<double> chips_;
    std::size_t produced_ = 0;
    std::uint8_t pending_ = 0;
};

}  // namespace gps::sim
