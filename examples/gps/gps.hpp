// GPS L1 C/A pieces shared by the signal generator and the receiver: the codes, the
// LNAV navigation message (parity, subframes 1 to 3), the broadcast orbit and clock
// model of IS-GPS-200, coordinates, and the least-squares position fix.
//
// Nothing here uses the dsp library: it is the GPS-specific glue an application adds.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

namespace gps {

// ---------------------------------------------------------------- constants (IS-GPS-200)
constexpr double c = 299792458.0;            // m/s
constexpr double pi = 3.1415926535898;       // the value the orbit model uses
constexpr double mu = 3.986005e14;           // m^3/s^2
constexpr double omega_e = 7.2921151467e-5;  // rad/s
constexpr double rel_f = -4.442807633e-10;   // s/m^(1/2)
constexpr double f_l1 = 1575.42e6;           // Hz
constexpr double chip_rate = 1.023e6;        // chips/s
constexpr int code_length = 1023;
constexpr double week_seconds = 604800;

// ---------------------------------------------------------------- C/A code
/// The 1023 chips of a PRN (1 to 32) as 0/1, from the two 10-stage shift registers.
inline std::array<std::uint8_t, code_length> ca_code(int prn) {
    static const int taps[32][2] = {{2, 6},  {3, 7},  {4, 8},  {5, 9},  {1, 9},  {2, 10}, {1, 8},  {2, 9},
                                    {3, 10}, {2, 3},  {3, 4},  {5, 6},  {6, 7},  {7, 8},  {8, 9},  {9, 10},
                                    {1, 4},  {2, 5},  {3, 6},  {4, 7},  {5, 8},  {6, 9},  {1, 3},  {4, 6},
                                    {5, 7},  {6, 8},  {7, 9},  {8, 10}, {1, 6},  {2, 7},  {3, 8},  {4, 9}};
    std::array<std::uint8_t, code_length> out{};
    int g1[11], g2[11];
    for (int i = 1; i <= 10; ++i) g1[i] = g2[i] = 1;
    const int a = taps[prn - 1][0], b = taps[prn - 1][1];
    for (int n = 0; n < code_length; ++n) {
        out[std::size_t(n)] = std::uint8_t(g1[10] ^ g2[a] ^ g2[b]);
        const int f1 = g1[3] ^ g1[10];
        const int f2 = g2[2] ^ g2[3] ^ g2[6] ^ g2[8] ^ g2[9] ^ g2[10];
        for (int i = 10; i > 1; --i) g1[i] = g1[i - 1], g2[i] = g2[i - 1];
        g1[1] = f1, g2[1] = f2;
    }
    return out;
}

/// First ten chips as an octal number, the check value IS-GPS-200 tabulates.
inline unsigned first_chips_octal(int prn) {
    const auto code = ca_code(prn);
    unsigned v = 0;
    for (int i = 0; i < 10; ++i) v = v << 1 | code[std::size_t(i)];
    return v;
}

// ---------------------------------------------------------------- LNAV words
/// Parity bits D25..D30 of a word whose 24 data bits d1..d24 are `data` (d1 the most
/// significant), given the last two transmitted bits of the previous word.
inline unsigned parity(std::uint32_t data, unsigned d29, unsigned d30) {
    // IS-GPS-200 Table 20-XIV; d_i is bit 24 - i of `data`.
    auto d = [&](int i) { return unsigned(data >> (24 - i)) & 1u; };
    const unsigned p25 = d29 ^ d(1) ^ d(2) ^ d(3) ^ d(5) ^ d(6) ^ d(10) ^ d(11) ^ d(12) ^ d(13) ^ d(14) ^ d(17) ^
                         d(18) ^ d(20) ^ d(23);
    const unsigned p26 = d30 ^ d(2) ^ d(3) ^ d(4) ^ d(6) ^ d(7) ^ d(11) ^ d(12) ^ d(13) ^ d(14) ^ d(15) ^ d(18) ^
                         d(19) ^ d(21) ^ d(24);
    const unsigned p27 = d29 ^ d(1) ^ d(3) ^ d(4) ^ d(5) ^ d(7) ^ d(8) ^ d(12) ^ d(13) ^ d(14) ^ d(15) ^ d(16) ^
                         d(19) ^ d(20) ^ d(22);
    const unsigned p28 = d30 ^ d(2) ^ d(4) ^ d(5) ^ d(6) ^ d(8) ^ d(9) ^ d(13) ^ d(14) ^ d(15) ^ d(16) ^ d(17) ^
                         d(20) ^ d(21) ^ d(23);
    const unsigned p29 = d30 ^ d(1) ^ d(3) ^ d(5) ^ d(6) ^ d(7) ^ d(9) ^ d(10) ^ d(14) ^ d(15) ^ d(16) ^ d(17) ^
                         d(18) ^ d(21) ^ d(22) ^ d(24);
    const unsigned p30 = d29 ^ d(3) ^ d(5) ^ d(6) ^ d(8) ^ d(9) ^ d(10) ^ d(11) ^ d(13) ^ d(15) ^ d(19) ^ d(22) ^
                         d(23) ^ d(24);
    return p25 << 5 | p26 << 4 | p27 << 3 | p28 << 2 | p29 << 1 | p30;
}

/// The 30 transmitted bits of a word (D1 the most significant), given the previous
/// word's transmitted D29, D30. Data bits are inverted when that D30 is 1.
inline std::uint32_t encode_word(std::uint32_t data, unsigned d29, unsigned d30) {
    data &= 0xFFFFFF;
    const std::uint32_t sent = d30 ? data ^ 0xFFFFFF : data;
    return sent << 6 | parity(data, d29, d30);
}

/// Checks a received word; on success writes its 24 data bits.
inline bool decode_word(std::uint32_t word, unsigned d29, unsigned d30, std::uint32_t& data) {
    std::uint32_t d = word >> 6 & 0xFFFFFF;
    if (d30) d ^= 0xFFFFFF;
    if (parity(d, d29, d30) != (word & 63)) return false;
    data = d;
    return true;
}

// ---------------------------------------------------------------- broadcast ephemeris
struct ephemeris {
    int prn = 0;
    int week = 0;  // 10 bits as broadcast
    int iodc = 0, iode = 0, health = 0, ura = 0;
    double tgd = 0, toc = 0, af0 = 0, af1 = 0, af2 = 0;
    double toe = 0, sqrt_a = 0, e = 0, m0 = 0, delta_n = 0;  // angles in radians, rates in rad/s
    double omega0 = 0, i0 = 0, omega = 0, omega_dot = 0, idot = 0;
    double cuc = 0, cus = 0, crc = 0, crs = 0, cic = 0, cis = 0;
};

/// Seconds from t0 to t, across a week rollover.
inline double since(double t, double t0) {
    double d = t - t0;
    if (d > week_seconds / 2) d -= week_seconds;
    if (d < -week_seconds / 2) d += week_seconds;
    return d;
}

struct orbit_state {
    double pos[3] = {0, 0, 0};  // ECEF at transmission time, m
    double ecc_anomaly = 0;
};

/// Satellite position in ECEF (IS-GPS-200 Table 20-IV) at GPS time t (seconds of week).
inline orbit_state satellite_position(const ephemeris& eph, double t) {
    const double a = eph.sqrt_a * eph.sqrt_a;
    const double tk = since(t, eph.toe);
    const double n = std::sqrt(mu / (a * a * a)) + eph.delta_n;
    const double m = eph.m0 + n * tk;
    double ek = m;
    for (int i = 0; i < 20; ++i) {
        const double step = (ek - eph.e * std::sin(ek) - m) / (1 - eph.e * std::cos(ek));
        ek -= step;
        if (std::abs(step) < 1e-15) break;
    }
    const double nu = std::atan2(std::sqrt(1 - eph.e * eph.e) * std::sin(ek), std::cos(ek) - eph.e);
    const double phi = nu + eph.omega;
    const double s2 = std::sin(2 * phi), c2 = std::cos(2 * phi);
    const double u = phi + eph.cus * s2 + eph.cuc * c2;
    const double r = a * (1 - eph.e * std::cos(ek)) + eph.crs * s2 + eph.crc * c2;
    const double i = eph.i0 + eph.idot * tk + eph.cis * s2 + eph.cic * c2;
    const double x = r * std::cos(u), y = r * std::sin(u);
    const double om = eph.omega0 + (eph.omega_dot - omega_e) * tk - omega_e * eph.toe;
    orbit_state s;
    s.pos[0] = x * std::cos(om) - y * std::cos(i) * std::sin(om);
    s.pos[1] = x * std::sin(om) + y * std::cos(i) * std::cos(om);
    s.pos[2] = y * std::sin(i);
    s.ecc_anomaly = ek;
    return s;
}

/// Satellite clock offset (s) at GPS time t for an L1 C/A user: polynomial,
/// relativistic term and group delay. Satellite time = t + offset.
inline double satellite_clock(const ephemeris& eph, double t) {
    const double dt = since(t, eph.toc);
    const double ek = satellite_position(eph, t).ecc_anomaly;
    return eph.af0 + eph.af1 * dt + eph.af2 * dt * dt + rel_f * eph.e * eph.sqrt_a * std::sin(ek) - eph.tgd;
}

// ---------------------------------------------------------------- subframes
/// A field of `bits` bits, MSB first, stored into a subframe's 24-bit data words.
struct subframe_writer {
    std::uint32_t words[10] = {};  // 24 data bits each; words[0] is the TLM word
    int at = 0;                    // bit position from the start of word 3 (index 2)
    void put(std::int64_t value, int bits) {
        const std::uint64_t v = std::uint64_t(value) & ((std::uint64_t{1} << bits) - 1);
        for (int b = bits - 1; b >= 0; --b, ++at) {
            const int w = 2 + at / 24, pos = 23 - at % 24;
            words[w] |= std::uint32_t(v >> b & 1u) << pos;
        }
    }
    void skip(int bits) { at += bits; }
    void to_word(int w) { at = (w - 2) * 24; }  // start writing at the first bit of word w (0-based)
};

struct subframe_reader {
    const std::uint32_t* words;  // 10 data words of 24 bits
    int at = 0;
    std::uint64_t get(int bits) {
        std::uint64_t v = 0;
        for (int b = 0; b < bits; ++b, ++at) v = v << 1 | (words[2 + at / 24] >> (23 - at % 24) & 1u);
        return v;
    }
    std::int64_t get_signed(int bits) {
        const std::uint64_t v = get(bits);
        return v >> (bits - 1) & 1 ? std::int64_t(v) - (std::int64_t{1} << bits) : std::int64_t(v);
    }
    void skip(int bits) { at += bits; }
    void to_word(int w) { at = (w - 2) * 24; }
};

inline std::int64_t quantise(double value, int scale_exp) { return std::llround(std::ldexp(value, -scale_exp)); }

/// Data words of subframes 1, 2, 3 (index 0 to 2) for an ephemeris, without TLM and
/// HOW: those depend on the time and are filled in by the caller.
inline void encode_ephemeris(const ephemeris& e, std::uint32_t out[3][10]) {
    const double sc = 1 / pi;  // radians to semicircles
    subframe_writer s1, s2, s3;
    s1.put(e.week, 10), s1.put(1, 2), s1.put(e.ura, 4), s1.put(e.health, 6), s1.put(e.iodc >> 8, 2);
    s1.to_word(6), s1.skip(16), s1.put(quantise(e.tgd, -31), 8);
    s1.put(e.iodc & 255, 8), s1.put(quantise(e.toc, 4), 16);
    s1.put(quantise(e.af2, -55), 8), s1.put(quantise(e.af1, -43), 16);
    s1.put(quantise(e.af0, -31), 22);

    s2.put(e.iode, 8), s2.put(quantise(e.crs, -5), 16);
    s2.put(quantise(e.delta_n * sc, -43), 16);
    s2.put(quantise(e.m0 * sc, -31), 32);
    s2.put(quantise(e.cuc, -29), 16), s2.put(quantise(e.e, -33), 32);
    s2.put(quantise(e.cus, -29), 16), s2.put(quantise(e.sqrt_a, -19), 32);
    s2.put(quantise(e.toe, 4), 16), s2.put(0, 1), s2.put(0, 5);

    s3.put(quantise(e.cic, -29), 16), s3.put(quantise(e.omega0 * sc, -31), 32);
    s3.put(quantise(e.cis, -29), 16), s3.put(quantise(e.i0 * sc, -31), 32);
    s3.put(quantise(e.crc, -5), 16), s3.put(quantise(e.omega * sc, -31), 32);
    s3.put(quantise(e.omega_dot * sc, -43), 24);
    s3.put(e.iode, 8), s3.put(quantise(e.idot * sc, -43), 14);
    for (int w = 2; w < 10; ++w) out[0][w] = s1.words[w], out[1][w] = s2.words[w], out[2][w] = s3.words[w];
}

/// Collects subframes 1 to 3 of one satellite and turns them into an ephemeris.
struct ephemeris_decoder {
    bool have[3] = {false, false, false};
    std::uint32_t words[3][10] = {};

    /// `id` 1..5 and the 10 data words; returns true once a consistent set is complete.
    bool add(int id, const std::uint32_t data[10]) {
        if (id < 1 || id > 3) return false;
        for (int w = 0; w < 10; ++w) words[id - 1][w] = data[w];
        have[id - 1] = true;
        return complete();
    }
    bool complete() const {
        if (!(have[0] && have[1] && have[2])) return false;
        // IODE of subframes 2 and 3 and the low 8 bits of IODC must agree.
        const unsigned iodc_low = words[0][7] >> 16 & 255, iode2 = words[1][2] >> 16 & 255,
                       iode3 = words[2][9] >> 16 & 255;
        return iode2 == iode3 && iode2 == iodc_low;
    }
    ephemeris get(int prn) const {
        const double ps = pi;  // semicircles to radians
        ephemeris e;
        e.prn = prn;
        subframe_reader s1{words[0]}, s2{words[1]}, s3{words[2]};
        e.week = int(s1.get(10)), s1.skip(2), e.ura = int(s1.get(4)), e.health = int(s1.get(6));
        const int iodc_high = int(s1.get(2));
        s1.to_word(6), s1.skip(16), e.tgd = std::ldexp(double(s1.get_signed(8)), -31);
        e.iodc = iodc_high << 8 | int(s1.get(8));
        e.toc = std::ldexp(double(s1.get(16)), 4);
        e.af2 = std::ldexp(double(s1.get_signed(8)), -55);
        e.af1 = std::ldexp(double(s1.get_signed(16)), -43);
        e.af0 = std::ldexp(double(s1.get_signed(22)), -31);

        e.iode = int(s2.get(8)), e.crs = std::ldexp(double(s2.get_signed(16)), -5);
        e.delta_n = std::ldexp(double(s2.get_signed(16)), -43) * ps;
        e.m0 = std::ldexp(double(s2.get_signed(32)), -31) * ps;
        e.cuc = std::ldexp(double(s2.get_signed(16)), -29), e.e = std::ldexp(double(s2.get(32)), -33);
        e.cus = std::ldexp(double(s2.get_signed(16)), -29), e.sqrt_a = std::ldexp(double(s2.get(32)), -19);
        e.toe = std::ldexp(double(s2.get(16)), 4);

        e.cic = std::ldexp(double(s3.get_signed(16)), -29);
        e.omega0 = std::ldexp(double(s3.get_signed(32)), -31) * ps;
        e.cis = std::ldexp(double(s3.get_signed(16)), -29);
        e.i0 = std::ldexp(double(s3.get_signed(32)), -31) * ps;
        e.crc = std::ldexp(double(s3.get_signed(16)), -5);
        e.omega = std::ldexp(double(s3.get_signed(32)), -31) * ps;
        e.omega_dot = std::ldexp(double(s3.get_signed(24)), -43) * ps;
        s3.skip(8), e.idot = std::ldexp(double(s3.get_signed(14)), -43) * ps;
        return e;
    }
};

// ---------------------------------------------------------------- coordinates
struct vec3 {
    double x = 0, y = 0, z = 0;
};
inline vec3 operator-(vec3 a, vec3 b) { return {a.x - b.x, a.y - b.y, a.z - b.z}; }
inline double norm(vec3 a) { return std::sqrt(a.x * a.x + a.y * a.y + a.z * a.z); }

/// WGS-84 geodetic (radians, metres) to ECEF.
inline vec3 to_ecef(double lat, double lon, double h) {
    const double a = 6378137.0, f = 1 / 298.257223563, e2 = f * (2 - f);
    const double n = a / std::sqrt(1 - e2 * std::sin(lat) * std::sin(lat));
    return {(n + h) * std::cos(lat) * std::cos(lon), (n + h) * std::cos(lat) * std::sin(lon),
            (n * (1 - e2) + h) * std::sin(lat)};
}

inline void to_geodetic(vec3 p, double& lat, double& lon, double& h) {
    const double a = 6378137.0, f = 1 / 298.257223563, e2 = f * (2 - f);
    lon = std::atan2(p.y, p.x);
    const double r = std::hypot(p.x, p.y);
    lat = std::atan2(p.z, r * (1 - e2));
    for (int i = 0; i < 10; ++i) {
        const double n = a / std::sqrt(1 - e2 * std::sin(lat) * std::sin(lat));
        h = r / std::cos(lat) - n;
        lat = std::atan2(p.z, r * (1 - e2 * n / (n + h)));
    }
    const double n = a / std::sqrt(1 - e2 * std::sin(lat) * std::sin(lat));
    h = r / std::cos(lat) - n;
}

/// East, north, up components of d at the place with geodetic lat, lon.
inline vec3 to_enu(vec3 d, double lat, double lon) {
    const double sl = std::sin(lat), cl = std::cos(lat), so = std::sin(lon), co = std::cos(lon);
    return {-so * d.x + co * d.y, -sl * co * d.x - sl * so * d.y + cl * d.z, cl * co * d.x + cl * so * d.y + sl * d.z};
}

/// Elevation and azimuth (radians) of a satellite at `sat` seen from `rx`.
inline void look_angles(vec3 rx, vec3 sat, double& el, double& az) {
    double lat, lon, h;
    to_geodetic(rx, lat, lon, h);
    const vec3 e = to_enu(sat - rx, lat, lon);
    el = std::atan2(e.z, std::hypot(e.x, e.y));
    az = std::atan2(e.x, e.y);
}

/// Rotates a satellite position by the Earth's turn during the signal's flight.
inline vec3 rotate_earth(vec3 p, double seconds) {
    const double a = omega_e * seconds, ca = std::cos(a), sa = std::sin(a);
    return {ca * p.x + sa * p.y, -sa * p.x + ca * p.y, p.z};
}

/// Signal flight time from a satellite to a fixed ECEF point, received at GPS time t:
/// the light-time equation in the Earth-fixed frame (Sagnac included).
inline double flight_time(const ephemeris& eph, vec3 rx, double t) {
    double tau = 0.075;
    for (int i = 0; i < 6; ++i) {
        const auto s = satellite_position(eph, t - tau);
        const vec3 p = rotate_earth({s.pos[0], s.pos[1], s.pos[2]}, tau);
        tau = norm(p - rx) / c;
    }
    return tau;
}

// ---------------------------------------------------------------- the fix
struct observation {
    const ephemeris* eph = nullptr;
    double tx_time = 0;  // satellite time of transmission (code phase), seconds of week
    double sigma = 1;    // expected pseudorange error, m (only for the predicted accuracy)
};

struct fix {
    bool ok = false;
    vec3 pos;
    double bias = 0;     // receiver clock: receiver time minus GPS time, s
    double rx_time = 0;  // GPS time of reception, seconds of week
    double rms_residual = 0;
    double pdop = 0;
    double predicted_sigma_3d = 0;  // from the observations' sigmas and the geometry
    int iterations = 0;
};

/// Solves (inverts the 4x4 normal equations of) position and clock from pseudoranges
/// rx_clock_time - tx_time, all observed at the same receiver clock reading.
/// `troposphere`: subtract a simple elevation-dependent tropospheric delay.
inline fix solve(const std::vector<observation>& obs, double rx_clock_time, vec3 start, bool troposphere) {
    fix f;
    const std::size_t n = obs.size();
    if (n < 4) return f;
    vec3 p = start;
    double b = 0;  // clock bias, m
    std::vector<double> sat_clock(n);
    for (std::size_t k = 0; k < n; ++k) {
        // The satellite clock offset at transmission; iterate once with its own value.
        double t = obs[k].tx_time;
        t -= satellite_clock(*obs[k].eph, t);
        sat_clock[k] = satellite_clock(*obs[k].eph, t);
    }
    double h[64][4], r[64];
    for (int it = 0; it < 12; ++it) {
        double ata[4][4] = {}, atr[4] = {};
        double sum2 = 0;
        for (std::size_t k = 0; k < n && k < 64; ++k) {
            const double rho = (rx_clock_time - obs[k].tx_time) * c;
            const double t_tx = obs[k].tx_time - sat_clock[k];
            const auto s = satellite_position(*obs[k].eph, t_tx);
            const double flight = rho / c - b / c + sat_clock[k];  // geometric flight time estimate
            const vec3 sp = rotate_earth({s.pos[0], s.pos[1], s.pos[2]}, flight);
            const double range = norm(sp - p);
            double tropo = 0;
            if (troposphere && norm(p) > 6.0e6) {
                double el, az;
                look_angles(p, sp, el, az);
                tropo = 2.47 / (std::sin(el) + 0.0121);
            }
            r[k] = rho + sat_clock[k] * c - (range + b + tropo);
            h[k][0] = (p.x - sp.x) / range, h[k][1] = (p.y - sp.y) / range, h[k][2] = (p.z - sp.z) / range,
            h[k][3] = 1;
            for (int i = 0; i < 4; ++i) {
                atr[i] += h[k][i] * r[k];
                for (int j = 0; j < 4; ++j) ata[i][j] += h[k][i] * h[k][j];
            }
            sum2 += r[k] * r[k];
        }
        // Invert ata by Gauss-Jordan.
        double inv[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {0, 0, 0, 1}};
        for (int col = 0; col < 4; ++col) {
            int piv = col;
            for (int row = col + 1; row < 4; ++row)
                if (std::abs(ata[row][col]) > std::abs(ata[piv][col])) piv = row;
            if (std::abs(ata[piv][col]) < 1e-12) return f;
            for (int j = 0; j < 4; ++j) std::swap(ata[col][j], ata[piv][j]), std::swap(inv[col][j], inv[piv][j]);
            const double d = ata[col][col];
            for (int j = 0; j < 4; ++j) ata[col][j] /= d, inv[col][j] /= d;
            for (int row = 0; row < 4; ++row)
                if (row != col) {
                    const double m = ata[row][col];
                    for (int j = 0; j < 4; ++j) ata[row][j] -= m * ata[col][j], inv[row][j] -= m * inv[col][j];
                }
        }
        double dx[4] = {};
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) dx[i] += inv[i][j] * atr[j];
        p.x += dx[0], p.y += dx[1], p.z += dx[2], b += dx[3];
        f.iterations = it + 1;
        f.rms_residual = std::sqrt(sum2 / double(n));
        f.pdop = std::sqrt(inv[0][0] + inv[1][1] + inv[2][2]);
        // Covariance of an unweighted solution with per-observation sigmas.
        double cov = 0;
        for (int i = 0; i < 3; ++i)
            for (std::size_t k = 0; k < n; ++k) {
                double g = 0;
                for (int j = 0; j < 4; ++j) g += inv[i][j] * h[k][j];
                cov += g * g * obs[k].sigma * obs[k].sigma;
            }
        f.predicted_sigma_3d = std::sqrt(cov);
        if (std::abs(dx[0]) + std::abs(dx[1]) + std::abs(dx[2]) + std::abs(dx[3]) < 1e-4) break;
    }
    f.ok = norm(p) > 6.0e6 && norm(p) < 7.0e6;
    f.pos = p;
    f.bias = b / c;
    f.rx_time = rx_clock_time - b / c;
    return f;
}

}  // namespace gps
