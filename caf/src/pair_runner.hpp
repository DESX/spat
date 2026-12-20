// Runs two jobs at once: one on the caller, one on a helper thread that lives as
// long as the object. Spins briefly before sleeping, because the jobs arrive in
// quick succession. Does not allocate.
#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace dsp::caf {

class pair_runner {
public:
    pair_runner() : helper_([this] { loop(); }) {}
    ~pair_runner() {
        post(nullptr, nullptr);
        helper_.join();
    }
    pair_runner(const pair_runner&) = delete;
    pair_runner& operator=(const pair_runner&) = delete;

    /// Neither job may throw.
    template <class A, class B>
    void run(const A& here, const B& there) {
        post([](const void* p) { (*static_cast<const B*>(p))(); }, &there);
        here();
        wait([this] { return done_.load(std::memory_order_acquire) == posted_; });
    }

private:
    using job = void (*)(const void*);

    template <class P>
    void wait(const P& ready) {
        for (int i = 0; i < 4000; ++i) {
            if (ready()) return;
#if defined(__aarch64__)
            __asm__ volatile("yield");
#elif defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        std::unique_lock<std::mutex> lock(m_);
        cv_.wait(lock, ready);
    }
    void post(job j, const void* arg) {
        {
            std::lock_guard<std::mutex> lock(m_);
            job_ = j, arg_ = arg;
            request_.store(++posted_, std::memory_order_release);
        }
        cv_.notify_all();
    }
    void loop() {
        for (unsigned seen = 0;;) {
            wait([&] { return request_.load(std::memory_order_acquire) != seen; });
            ++seen;
            if (!job_) return;
            job_(arg_);
            {
                std::lock_guard<std::mutex> lock(m_);
                done_.store(seen, std::memory_order_release);
            }
            cv_.notify_all();
        }
    }

    std::mutex m_;
    std::condition_variable cv_;
    std::atomic<unsigned> request_{0}, done_{0};
    unsigned posted_ = 0;  // caller only
    job job_ = nullptr;
    const void* arg_ = nullptr;
    std::thread helper_;
};

}  // namespace dsp::caf
