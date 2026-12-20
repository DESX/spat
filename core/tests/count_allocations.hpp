// Replaces global operator new to count allocations. Include in one source file.
#pragma once

#include <atomic>
#include <cstdlib>
#include <new>

namespace testing {
inline std::atomic<long> allocations{0};
inline void* counted(std::size_t n, std::size_t align) {
    ++allocations;
    void* p = std::aligned_alloc(align, (n + align - 1) / align * align + (n == 0 ? align : 0));
    if (!p) throw std::bad_alloc();
    return p;
}
}  // namespace testing
void* operator new(std::size_t n) { return testing::counted(n, 16); }
void* operator new[](std::size_t n) { return testing::counted(n, 16); }
void* operator new(std::size_t n, std::align_val_t a) { return testing::counted(n, std::size_t(a)); }
void* operator new[](std::size_t n, std::align_val_t a) { return testing::counted(n, std::size_t(a)); }
void operator delete(void* p) noexcept { std::free(p); }
void operator delete[](void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::align_val_t) noexcept { std::free(p); }
void operator delete(void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
void operator delete[](void* p, std::size_t, std::align_val_t) noexcept { std::free(p); }
