// Tiny test harness: CHECK with printf-style context, and a case runner.
#pragma once

#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <initializer_list>

namespace testing {

inline int failures = 0;
inline void say(const char* format = "", ...) {
    va_list args;
    va_start(args, format);
    std::vprintf(format, args);
    va_end(args);
}
#define CHECK(cond, ...)                                                     \
    do {                                                                     \
        if (!(cond)) {                                                       \
            ++testing::failures;                                             \
            std::printf("  FAIL %s:%d: %s ", __FILE__, __LINE__, #cond);     \
            testing::say(__VA_ARGS__);                                       \
            std::printf("\n");                                               \
        }                                                                    \
    } while (0)

struct test_case {
    const char* name;
    void (*run)();
};
inline int run_cases(int argc, char** argv, std::initializer_list<test_case> cases) {
    bool ran = false;
    for (const test_case& t : cases) {
        if (argc > 1 && std::strcmp(argv[1], t.name) != 0) continue;
        ran = true;
        const int before = failures;
        t.run();
        std::printf("%s %s\n", failures == before ? "ok  " : "FAIL", t.name);
        std::fflush(stdout);
    }
    if (!ran) std::printf("no such test\n");
    return ran && failures == 0 ? 0 : 1;
}

}  // namespace testing
