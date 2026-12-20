#include "dsp/turbo.hpp"

namespace dsp::turbo {

namespace {
std::uint64_t reverse(std::uint64_t v, unsigned width) {
    std::uint64_t r = 0;
    for (unsigned i = 0; i < width; ++i) r |= ((v >> i) & 1) << (width - 1 - i);
    return r;
}
}  // namespace

std::uint64_t compute_crc(span<const std::uint8_t> bits, const crc_config& c) {
    if (c.width == 0 || c.width > 64) return 0;
    const std::uint64_t mask = c.width == 64 ? ~std::uint64_t{0} : (std::uint64_t{1} << c.width) - 1;
    std::uint64_t reg = c.initial & mask;
    for (std::size_t i = 0; i < bits.size; ++i) {
        const std::size_t at = c.reflect_in ? (i / 8) * 8 + (7 - i % 8) : i;
        const std::uint64_t bit = at < bits.size ? bits[at] & 1u : 0u;
        const std::uint64_t feedback = ((reg >> (c.width - 1)) & 1) ^ bit;
        reg = ((reg << 1) ^ (feedback ? c.polynomial : 0)) & mask;
    }
    if (c.reflect_out) reg = reverse(reg, c.width);
    return (reg ^ c.final_xor) & mask;
}

}  // namespace dsp::turbo
