# Small programs that use the library as an application would: through its targets
# only, with none of its compiler flags. ctest runs each and checks its answer.
foreach(example find despread decode)
  add_executable(dsp_example_${example} ${example}.cpp)
  target_compile_features(dsp_example_${example} PRIVATE cxx_std_17)
endforeach()
target_link_libraries(dsp_example_find PRIVATE dsp::caf)
target_link_libraries(dsp_example_despread PRIVATE dsp::despread)
target_link_libraries(dsp_example_decode PRIVATE dsp::turbo)
if(DSP_BUILD_TESTS)
  foreach(example find despread decode)
    add_test(NAME example.${example} COMMAND dsp_example_${example})
  endforeach()
endif()
