// Non-owning views: a plain span, and a ring view for data that wraps once around
// the end of a circular buffer.
#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

namespace dsp {

/// One interleaved complex int16 sample: I then Q, 4 bytes.
struct cs16 {
    std::int16_t re = 0;
    std::int16_t im = 0;
};
static_assert(sizeof(cs16) == 4, "cs16 must match the interleaved I/Q layout");
using cf32 = std::complex<float>;

/// Minimal stand-in for C++20 std::span.
template <class T>
struct span {
    T* data = nullptr;
    std::size_t size = 0;

    span() = default;
    span(T* p, std::size_t n) : data(p), size(n) {}
    template <class U, class A,
              class = std::enable_if_t<std::is_convertible_v<const U (*)[], T (*)[]>>>
    span(const std::vector<U, A>& v) : data(v.data()), size(v.size()) {}
    template <class U, class A, class = std::enable_if_t<std::is_convertible_v<U (*)[], T (*)[]>>>
    span(std::vector<U, A>& v) : data(v.data()), size(v.size()) {}
    operator span<const T>() const { return {data, size}; }

    T& operator[](std::size_t i) const { return data[i]; }
    T* begin() const { return data; }
    T* end() const { return data + size; }
    bool empty() const { return size == 0; }
};

/// Read-only logical range made of at most two physical pieces. Contiguous data
/// converts implicitly. Never owns or copies. Keeping the memory valid, and making
/// sure a writer does not overtake a running operation, is the caller's job.
template <class T>
class ring_view {
public:
    using piece = span<const T>;

    ring_view() = default;
    ring_view(piece first, piece second = {}) : first_(first), second_(second) {}
    ring_view(const T* data, std::size_t size) : first_(data, size) {}
    template <class A>
    ring_view(const std::vector<T, A>& v) : first_(v.data(), v.size()) {}

    /// `count` elements starting at physical index `start` of a ring of `capacity`
    /// elements at `base`. Throws std::invalid_argument if they do not fit.
    static ring_view from_ring(const T* base, std::size_t capacity, std::size_t start,
                               std::size_t count) {
        if (count > capacity || (capacity != 0 && start >= capacity) || (capacity == 0 && start != 0))
            throw std::invalid_argument("ring_view::from_ring: range does not fit the ring");
        const std::size_t tail = capacity - start;
        if (count <= tail) return {piece(base + start, count)};
        return {piece(base + start, tail), piece(base, count - tail)};
    }

    piece first() const { return first_; }
    piece second() const { return second_; }
    std::size_t size() const { return first_.size + second_.size; }
    bool empty() const { return size() == 0; }

    /// Unchecked element access by logical index.
    const T& operator[](std::size_t i) const {
        return i < first_.size ? first_.data[i] : second_.data[i - first_.size];
    }

    /// Logical sub-range, still zero copy. Throws std::out_of_range.
    ring_view subview(std::size_t offset, std::size_t count) const {
        if (offset > size() || count > size() - offset) throw std::out_of_range("ring_view::subview");
        if (offset >= first_.size) return {piece(second_.data + (offset - first_.size), count)};
        const std::size_t left = first_.size - offset;
        if (count <= left) return {piece(first_.data + offset, count)};
        return {piece(first_.data + offset, left), piece(second_.data, count - left)};
    }

private:
    piece first_;
    piece second_;
};

using cbuf_view = ring_view<cs16>;

/// Pointer to logical elements [start, start + n). Zero copy when the range lies in
/// one physical piece. Otherwise (it straddles the wrap, or runs past either end of
/// the view, which reads as zero) it is assembled in `scratch`, at least n long.
template <class T>
const T* fetch(const ring_view<T>& v, std::ptrdiff_t start, std::size_t n, T* scratch) {
    const auto a = v.first(), b = v.second();
    if (start >= 0) {
        const std::size_t s = std::size_t(start);
        if (s + n <= a.size) return a.data + s;
        if (s >= a.size && s + n <= v.size()) return b.data + (s - a.size);
    }
    const std::ptrdiff_t total = std::ptrdiff_t(v.size()), split = std::ptrdiff_t(a.size);
    for (std::size_t i = 0; i < n; ++i) {
        const std::ptrdiff_t at = start + std::ptrdiff_t(i);
        scratch[i] = at < 0 || at >= total ? T{} : at < split ? a.data[at] : b.data[at - split];
    }
    return scratch;
}

}  // namespace dsp
