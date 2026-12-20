// Status codes, deadlines and resource limits shared by every module.
#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <optional>
#include <utility>

namespace dsp {

/// How a call ended. What was found (a peak, a valid block) is a separate,
/// module-specific field: "nothing found" is a normal result, not an error.
enum class status {
    ok,
    invalid_argument,
    insufficient_input,  ///< fewer samples than the operation needs
    non_finite_input,    ///< NaN or infinity in the input
    memory_limit,        ///< would need more than limits::max_bytes
    deadline_expired,
    cancelled,
};

inline const char* to_string(status s) {
    switch (s) {
        case status::ok: return "ok";
        case status::invalid_argument: return "invalid_argument";
        case status::insufficient_input: return "insufficient_input";
        case status::non_finite_input: return "non_finite_input";
        case status::memory_limit: return "memory_limit";
        case status::deadline_expired: return "deadline_expired";
        case status::cancelled: return "cancelled";
    }
    return "unknown";
}

struct limits {
    /// Largest plan or workspace a prepare call may build, in bytes, each.
    std::size_t max_bytes = std::size_t{256} << 20;
};

/// Stops a running operation. Checked at module-specific intervals, documented
/// with each module; partial results are reported along with the status.
struct run_control {
    using clock = std::chrono::steady_clock;
    clock::time_point deadline = clock::time_point::max();
    const std::atomic<bool>* cancel = nullptr;

    static run_control within(clock::duration d) { return {clock::now() + d, nullptr}; }

    status poll() const {
        if (cancel && cancel->load(std::memory_order_relaxed)) return status::cancelled;
        if (deadline != clock::time_point::max() && clock::now() >= deadline)
            return status::deadline_expired;
        return status::ok;
    }
};

/// A value, or the reason there is none. Returned by every prepare function.
template <class T>
class expected {
public:
    expected(T value) : value_(std::move(value)) {}
    expected(status s, const char* why) : status_(s), why_(why) {}

    explicit operator bool() const { return value_.has_value(); }
    status code() const { return status_; }
    /// Static string naming the offending parameter; "" on success.
    const char* message() const { return why_; }

    T& operator*() { return *value_; }
    const T& operator*() const { return *value_; }
    T* operator->() { return &*value_; }
    const T* operator->() const { return &*value_; }

private:
    std::optional<T> value_;
    status status_ = status::ok;
    const char* why_ = "";
};

inline double microseconds_since(run_control::clock::time_point t) {
    return std::chrono::duration<double, std::micro>(run_control::clock::now() - t).count();
}

}  // namespace dsp
