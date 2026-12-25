# ctest: write a short made-up recording to a file, then receive it from the file.
execute_process(COMMAND ${GPS} --seconds 4 --bits ${BITS} --seed 3 --quiet --write ${FILE} RESULT_VARIABLE r OUTPUT_QUIET)
# The short recording has no fix, so the simulation's own checks fail; only the file matters here.
if(NOT EXISTS ${FILE})
  message(FATAL_ERROR "no recording written")
endif()
execute_process(COMMAND ${GPS} --file ${FILE} --bits ${BITS} --quiet --expect 5 RESULT_VARIABLE r)
file(REMOVE ${FILE})
if(NOT r EQUAL 0)
  message(FATAL_ERROR "receiving the file failed: ${r}")
endif()
