# Small programs that use the library as an application would: through its targets
# only, with none of its compiler flags. ctest runs each and checks its answer.
foreach(example find despread decode receiver)
  add_executable(dsp_example_${example} ${example}.cpp)
  target_compile_features(dsp_example_${example} PRIVATE cxx_std_17)
endforeach()
target_link_libraries(dsp_example_find PRIVATE dsp::caf)
target_link_libraries(dsp_example_despread PRIVATE dsp::despread)
target_link_libraries(dsp_example_decode PRIVATE dsp::turbo)
target_link_libraries(dsp_example_receiver PRIVATE dsp::caf dsp::despread dsp::turbo)
if(DSP_BUILD_TESTS)
  foreach(example find despread decode receiver)
    add_test(NAME example.${example} COMMAND dsp_example_${example})
  endforeach()
endif()

# A GPS L1 receiver on made-up signals (and on recordings from a real front end).
add_executable(dsp_example_gps gps/gps.cpp)
target_compile_features(dsp_example_gps PRIVATE cxx_std_17)
target_link_libraries(dsp_example_gps PRIVATE dsp::caf dsp::despread)
if(DSP_BUILD_TESTS)
  add_test(NAME example.gps COMMAND dsp_example_gps --quiet)
  add_test(NAME example.gps.2bit COMMAND dsp_example_gps --bits 2 --seed 2 --quiet)
  add_test(NAME example.gps.file COMMAND ${CMAKE_COMMAND} -DGPS=$<TARGET_FILE:dsp_example_gps> -DBITS=8
           -DFILE=${CMAKE_CURRENT_BINARY_DIR}/gps_roundtrip.u8 -P ${CMAKE_CURRENT_SOURCE_DIR}/gps/roundtrip.cmake)
endif()
