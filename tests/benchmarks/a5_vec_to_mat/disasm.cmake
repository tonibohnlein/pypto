execute_process(COMMAND "${OBJDUMP}" -dr "${INPUT}"
  OUTPUT_FILE "${OUTPUT}" RESULT_VARIABLE result)
if(NOT result EQUAL 0)
  message(FATAL_ERROR "llvm-objdump failed for ${INPUT}: ${result}")
endif()
