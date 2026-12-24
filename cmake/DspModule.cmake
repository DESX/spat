# Helpers shared by the modules. Everything here is private to this project's own
# targets: consumers inherit include paths and C++17, never compiler flags.

# Flags for kernels. Not -ffast-math: that would let the compiler assume away the
# NaN checks on caller data. See DESIGN.md, "Compiler flags".
set(DSP_FLAGS "")
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(DSP_FLAGS -Wall -Wextra -ffp-contract=fast -fno-math-errno -fno-trapping-math
      $<$<NOT:$<CONFIG:Debug>>:-O3>)
  if(DSP_TUNE_CPU)
    list(APPEND DSP_FLAGS -mcpu=${DSP_TUNE_CPU})
  endif()
endif()

set(DSP_AVX2 OFF)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "x86_64|AMD64" AND CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang"
   AND NOT DSP_FORCE_SCALAR)
  set(DSP_AVX2 ON)
endif()

function(dsp_options target)
  target_compile_options(${target} PRIVATE ${DSP_FLAGS})
  if(DSP_FORCE_SCALAR)
    target_compile_definitions(${target} PRIVATE DSP_FORCE_SCALAR)
  endif()
  if(DSP_AVX2)
    target_compile_definitions(${target} PRIVATE DSP_HAVE_AVX2)
  endif()
  if(DSP_LTO)
    set_target_properties(${target} PROPERTIES INTERPROCEDURAL_OPTIMIZATION ON)
  endif()
endfunction()

# Finish target dsp_<name>: alias dsp::<name>, include path, flags.
function(dsp_module name)
  add_library(dsp::${name} ALIAS dsp_${name})
  target_include_directories(dsp_${name} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(dsp_${name} PUBLIC cxx_std_17)
  set_target_properties(dsp_${name} PROPERTIES POSITION_INDEPENDENT_CODE ON)
  dsp_options(dsp_${name})
endfunction()

# Extra sources compiled for AVX2 and chosen at run time.
function(dsp_avx2_sources name)
  if(DSP_AVX2)
    target_sources(dsp_${name} PRIVATE ${ARGN})
    set_source_files_properties(${ARGN} PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma")
  endif()
endfunction()

# dsp_tests(module source case...): one executable, one ctest entry per case.
function(dsp_tests name source)
  add_executable(dsp_${name}_tests ${source})
  target_link_libraries(dsp_${name}_tests PRIVATE dsp::${name})
  target_include_directories(dsp_${name}_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${PROJECT_SOURCE_DIR}/core/tests)
  dsp_options(dsp_${name}_tests)
  foreach(case ${ARGN})
    add_test(NAME ${name}.${case} COMMAND dsp_${name}_tests ${case})
  endforeach()
endfunction()

function(dsp_bench name source)
  add_executable(dsp_${name}_bench ${source})
  target_link_libraries(dsp_${name}_bench PRIVATE dsp::${name})
  target_include_directories(dsp_${name}_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${PROJECT_SOURCE_DIR}/core/tests)
  dsp_options(dsp_${name}_bench)
endfunction()

# dsp_stress(module source seeds): randomised test program, run by ctest for a few seeds.
# Run it by hand with a first seed and a count for long runs.
function(dsp_stress name source seeds)
  add_executable(dsp_${name}_stress ${source})
  target_link_libraries(dsp_${name}_stress PRIVATE dsp::${name})
  target_include_directories(dsp_${name}_stress PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src
                             ${CMAKE_CURRENT_SOURCE_DIR}/tests ${PROJECT_SOURCE_DIR}/core/tests)
  dsp_options(dsp_${name}_stress)
  add_test(NAME ${name}.stress COMMAND dsp_${name}_stress 1 ${seeds})
endfunction()
