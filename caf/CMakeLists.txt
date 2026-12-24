add_library(dsp_caf STATIC src/kernels.cpp src/plan.cpp src/reference.cpp src/search.cpp)
dsp_module(caf)
dsp_avx2_sources(caf src/kernels_avx2.cpp)
target_link_libraries(dsp_caf PUBLIC dsp::core Threads::Threads)
if(DSP_BUILD_TESTS)
  dsp_tests(caf tests/test_caf.cpp int_kernel float_kernel brute_force sensitivity detection_rate
            wrap false_alarms window_edges ridges options uncertainty arguments interpolator surface control
            allocation concurrency)
  dsp_stress(caf tests/stress_caf.cpp 12)
endif()
if(DSP_BUILD_BENCH)
  dsp_bench(caf bench/bench_caf.cpp)
endif()
