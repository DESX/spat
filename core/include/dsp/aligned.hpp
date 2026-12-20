// Vector whose storage starts on a cache line.
#pragma once

#include <cstddef>
#include <new>
#include <vector>

namespace dsp {

template <class T>
struct cache_aligned {
    using value_type = T;
    cache_aligned() = default;
    template <class U>
    cache_aligned(const cache_aligned<U>&) {}
    T* allocate(std::size_t n) {
        return static_cast<T*>(::operator new(n * sizeof(T), std::align_val_t{64}));
    }
    void deallocate(T* p, std::size_t) { ::operator delete(p, std::align_val_t{64}); }
    friend bool operator==(cache_aligned, cache_aligned) { return true; }
    friend bool operator!=(cache_aligned, cache_aligned) { return false; }
};

template <class T>
using aligned_vector = std::vector<T, cache_aligned<T>>;

template <class V>
std::size_t bytes_of(const V& v) {
    return v.capacity() * sizeof(typename V::value_type);
}

}  // namespace dsp
