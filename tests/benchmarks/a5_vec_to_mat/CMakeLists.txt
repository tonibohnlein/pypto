# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# The mixed architecture and runtime_camodel link follow the archived A5 mixed
# launcher in full-layout-sweep-shardB-broadcast-witness-prod-910b2-20261130.
cmake_minimum_required(VERSION 3.18)
project(a5_vec_to_mat LANGUAGES CXX)

set(ASCEND "$ENV{ASCEND_HOME_PATH}")
set(SOC Ascend950PR_9599)
set(SIM "${ASCEND}/tools/simulator/${SOC}")
if(NOT IS_DIRECTORY "${SIM}/camodel" OR NOT EXISTS "${PTOISA}/include/pto/pto-inst.hpp")
  message(FATAL_ERROR "Need the Ascend950PR_9599 camodel and the pinned PTO-ISA tree")
endif()

set(device_options -xcce -O2 -DREGISTER_BASE -std=c++17
  "SHELL:-mllvm -cce-aicore-stack-size=0x8000"
  "SHELL:-mllvm -cce-aicore-function-stack-size=0x8000"
  "SHELL:-mllvm -cce-aicore-record-overflow=true"
  "SHELL:-mllvm -cce-aicore-addr-transform"
  "SHELL:-mllvm -cce-aicore-dcci-insert-for-scalar=false")
set(device_includes "${PTOISA}/include" "${PTOISA}/pkg_inc" "${ASCEND}/include"
  "${ASCEND}/pkg_inc" "${ASCEND}/pkg_inc/profiling" "${ASCEND}/pkg_inc/runtime/runtime")
set(geometry "CAL_ROWS=${ROWS}" "CAL_COLS=${COLS}" "CAL_BF16=${BF16}")

if(GENERATED_EXPLICIT_WITNESS)
  add_library(v2m_mixed SHARED kernel.cpp)
  target_compile_definitions(v2m_mixed PRIVATE CAL_GENERATED_EXPLICIT=1 "CAL_MAT_BASE=${GENERATED_MAT_BASE}")
  target_include_directories(v2m_mixed PRIVATE "${GENERATED_EXPLICIT_WITNESS}")
elseif(GENERATED_WITNESS)
  add_library(v2m_mixed SHARED generated_wrapper.cpp)
  target_include_directories(v2m_mixed PRIVATE "${GENERATED_WITNESS}")
else()
  add_library(v2m_mixed SHARED kernel.cpp)
endif()
target_compile_options(v2m_mixed PRIVATE ${device_options} -Xhost-start -Xhost-end --cce-aicore-arch=dav-c310)
target_compile_definitions(v2m_mixed PRIVATE ${geometry})
target_include_directories(v2m_mixed PRIVATE ${device_includes})
target_link_options(v2m_mixed PRIVATE --cce-fatobj-link)

if(NOT GENERATED_WITNESS AND NOT GENERATED_EXPLICIT_WITNESS)
foreach(core cube vec)
  add_library(audit_${core} OBJECT kernel.cpp)
  target_compile_options(audit_${core} PRIVATE ${device_options}
    --cce-aicore-only "--cce-aicore-arch=dav-c310-${core}")
  target_compile_definitions(audit_${core} PRIVATE ${geometry} CAL_DEVICE_ONLY=1)
  target_include_directories(audit_${core} PRIVATE ${device_includes})
  add_custom_target(disasm_${core} ALL
    COMMAND "${CMAKE_COMMAND}" "-DOBJDUMP=${OBJDUMP}" "-DINPUT=$<TARGET_OBJECTS:audit_${core}>"
      "-DOUTPUT=${CMAKE_CURRENT_BINARY_DIR}/${core}.asm" -P "${CMAKE_CURRENT_SOURCE_DIR}/disasm.cmake"
    DEPENDS audit_${core} VERBATIM)
endforeach()
endif()

add_executable(v2m host.cpp)
target_compile_options(v2m PRIVATE -xc++ -std=c++17 "SHELL:-include stdint.h" "SHELL:-include stddef.h")
target_compile_definitions(v2m PRIVATE ${geometry})
target_include_directories(v2m PRIVATE "${ASCEND}/include")
target_link_directories(v2m PRIVATE "${SIM}/lib" "${ASCEND}/lib64")
target_link_libraries(v2m PRIVATE v2m_mixed runtime_camodel stdc++ ascendcl m tiling_api platform c_sec dl nnopbase pthread)
