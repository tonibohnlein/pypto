# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
cmake_minimum_required(VERSION 3.18)
project(a5_vec_to_mat LANGUAGES CXX)

set(ASCEND "$ENV{ASCEND_HOME_PATH}")
set(device_options -xcce -O2 -DREGISTER_BASE -std=c++17
  "SHELL:-mllvm -cce-aicore-stack-size=0x8000"
  "SHELL:-mllvm -cce-aicore-function-stack-size=0x8000"
  "SHELL:-mllvm -cce-aicore-record-overflow=true"
  "SHELL:-mllvm -cce-aicore-addr-transform"
  "SHELL:-mllvm -cce-aicore-dcci-insert-for-scalar=false")
set(device_includes "${PTOISA}/include" "${PTOISA}/pkg_inc" "${ASCEND}/include"
  "${ASCEND}/pkg_inc" "${ASCEND}/pkg_inc/profiling" "${ASCEND}/pkg_inc/runtime/runtime")
if(NOT ROWS MATCHES "^(48|64)$")
  message(FATAL_ERROR "Expected -DROWS=48 or -DROWS=64")
endif()
set(geometry "CAL_ROWS=${ROWS}" CAL_COLS=64)

if(REPLAY)
  if(NOT ROWS EQUAL 64 OR NOT STREAMED MATCHES "^[01]$")
    message(FATAL_ERROR "Replay requires 64 rows and -DSTREAMED=0 or 1")
  endif()
  list(APPEND device_includes "${REPLAY}")
  list(APPEND geometry CAL_GENERATED=1 CAL_MAT_BASE=8192 "CAL_STREAMED=${STREAMED}")
endif()

add_library(v2m_mixed SHARED kernel.cpp)
target_compile_options(v2m_mixed PRIVATE ${device_options} -Xhost-start -Xhost-end --cce-aicore-arch=dav-c310)
target_compile_definitions(v2m_mixed PRIVATE ${geometry})
target_include_directories(v2m_mixed PRIVATE ${device_includes})
target_link_options(v2m_mixed PRIVATE --cce-fatobj-link)

foreach(core cube vec)
  add_library(audit_${core} OBJECT kernel.cpp)
  target_compile_options(audit_${core} PRIVATE ${device_options}
    --cce-aicore-only "--cce-aicore-arch=dav-c310-${core}")
  target_compile_definitions(audit_${core} PRIVATE ${geometry} CAL_DEVICE_ONLY=1)
  target_include_directories(audit_${core} PRIVATE ${device_includes})
  add_custom_target(disasm_${core} ALL
    COMMAND "${CMAKE_COMMAND}" "-DOBJDUMP=${OBJDUMP}" "-DINPUT=$<TARGET_OBJECTS:audit_${core}>"
      "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/${core}.asm" -P "${CMAKE_CURRENT_SOURCE_DIR}/../disasm.cmake"
    DEPENDS audit_${core} VERBATIM)
endforeach()

add_executable(v2m host.cpp)
target_compile_options(v2m PRIVATE -xc++ -std=c++17 "SHELL:-include stdint.h" "SHELL:-include stddef.h")
target_compile_definitions(v2m PRIVATE ${geometry})
target_include_directories(v2m PRIVATE "${ASCEND}/include")
target_link_directories(v2m PRIVATE "${ASCEND}/lib64")
target_link_libraries(v2m PRIVATE v2m_mixed runtime stdc++ ascendcl m tiling_api platform c_sec dl nnopbase pthread)
