# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

add_executable(pypto_dsa_reuse_penalty_solver_test
    dsa_reuse_penalty_solver_test.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/transforms/dsa/dsa_reuse_penalty_solver.cpp
)

target_include_directories(pypto_dsa_reuse_penalty_solver_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

add_test(
    NAME pypto_dsa_reuse_penalty_solver_test
    COMMAND pypto_dsa_reuse_penalty_solver_test
)

add_executable(pypto_structural_comparison_arena_test structural_comparison_arena_test.cpp)
target_include_directories(pypto_structural_comparison_arena_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
# Keep assert-based checks enabled in release builds as well.
target_compile_options(pypto_structural_comparison_arena_test PRIVATE -UNDEBUG)
add_test(NAME pypto_structural_comparison_arena_test COMMAND pypto_structural_comparison_arena_test)

add_executable(pypto_bounded_kernel_index_test bounded_kernel_index_test.cpp)
target_include_directories(pypto_bounded_kernel_index_test PRIVATE ${CMAKE_SOURCE_DIR}/src)
target_compile_options(pypto_bounded_kernel_index_test PRIVATE -UNDEBUG)
add_test(NAME pypto_bounded_kernel_index_test COMMAND pypto_bounded_kernel_index_test)

add_executable(pypto_vf_ir_contract_test
    vf_ir_contract_test.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/expr.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/control_flow_body.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/type.cpp
)
target_include_directories(pypto_vf_ir_contract_test PRIVATE ${CMAKE_SOURCE_DIR}/include)
target_link_libraries(pypto_vf_ir_contract_test PRIVATE libbacktrace)
# Keep assert-based contract checks enabled in release builds as well.
target_compile_options(pypto_vf_ir_contract_test PRIVATE -UNDEBUG)
# Invalid RegKind, wide RegKind, and HardwareLoopPolicy values, respectively.
add_test(NAME pypto_vf_ir_contract_test COMMAND pypto_vf_ir_contract_test 3 255 2)

# Test native construction and query contracts without Python or a device runtime.
add_executable(pypto_sync_resource_catalog_test
    sync_resource_catalog_test.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
    ${CMAKE_SOURCE_DIR}/src/sync/resource_catalog.cpp
)
target_include_directories(pypto_sync_resource_catalog_test PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(pypto_sync_resource_catalog_test PRIVATE libbacktrace)
# Assertions enforce catalog invariants in release builds as well.
target_compile_options(pypto_sync_resource_catalog_test PRIVATE -UNDEBUG)
add_test(NAME pypto_sync_resource_catalog_test COMMAND pypto_sync_resource_catalog_test)

# Keep rule validation independent of concrete backend registrations and Python bindings.
add_executable(pypto_sync_isa_macro_resources_test
    sync_isa_macro_resources_test.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
    ${CMAKE_SOURCE_DIR}/src/sync/resource_catalog.cpp
    ${CMAKE_SOURCE_DIR}/src/backend/common/isa_macro_resources_validation.cpp
)
target_include_directories(pypto_sync_isa_macro_resources_test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${CMAKE_SOURCE_DIR}/src
)
target_link_libraries(pypto_sync_isa_macro_resources_test PRIVATE libbacktrace)
target_compile_options(pypto_sync_isa_macro_resources_test PRIVATE -UNDEBUG)
add_test(NAME pypto_sync_isa_macro_resources_test COMMAND pypto_sync_isa_macro_resources_test)

# Supplied-edge numerical composition is independent of storage-demand analysis.
add_executable(pypto_numerical_sync_order_test
    numerical_sync_order_test.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/transforms/utils/finite_sync_analysis.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/transforms/utils/numerical_sync_merge.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/transforms/utils/numerical_sync_order.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
)
target_include_directories(pypto_numerical_sync_order_test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(pypto_numerical_sync_order_test PRIVATE libbacktrace)
target_compile_options(pypto_numerical_sync_order_test PRIVATE -UNDEBUG)
add_test(NAME pypto_numerical_sync_order_test COMMAND pypto_numerical_sync_order_test)

add_executable(pypto_conservative_sync_completion_test
    conservative_sync_completion_test.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/transforms/utils/conservative_sync_completion.cpp
    ${CMAKE_SOURCE_DIR}/src/core/backtrace.cpp
    ${CMAKE_SOURCE_DIR}/src/core/error.cpp
    ${CMAKE_SOURCE_DIR}/src/ir/core.cpp
)
target_include_directories(pypto_conservative_sync_completion_test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
)
target_link_libraries(pypto_conservative_sync_completion_test PRIVATE libbacktrace)
target_compile_options(pypto_conservative_sync_completion_test PRIVATE -UNDEBUG)
add_test(NAME pypto_conservative_sync_completion_test COMMAND pypto_conservative_sync_completion_test)

list(TRANSFORM PYPTO_SOURCES PREPEND "${CMAKE_SOURCE_DIR}/" OUTPUT_VARIABLE TEST_PYPTO_SOURCES)
add_executable(pypto_radix_box_guard_test
    radix_box_guard_test.cpp
    ${TEST_PYPTO_SOURCES}
)
target_include_directories(pypto_radix_box_guard_test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${LIBBACKTRACE_INSTALL_DIR}/include
    ${CMAKE_SOURCE_DIR}/runtime/src/common
)
target_link_libraries(pypto_radix_box_guard_test PRIVATE libbacktrace msgpackc-cxx)
target_compile_options(pypto_radix_box_guard_test PRIVATE -UNDEBUG)
add_test(NAME pypto_radix_box_guard_test COMMAND pypto_radix_box_guard_test)

add_executable(pypto_refactor_b_test
    refactor_b_test.cpp
    ${TEST_PYPTO_SOURCES}
)
target_include_directories(pypto_refactor_b_test PRIVATE
    ${CMAKE_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/include
    ${LIBBACKTRACE_INSTALL_DIR}/include
    ${CMAKE_SOURCE_DIR}/runtime/src/common
)
target_link_libraries(pypto_refactor_b_test PRIVATE libbacktrace msgpackc-cxx)
target_compile_options(pypto_refactor_b_test PRIVATE -UNDEBUG)
add_test(NAME pypto_refactor_b_test COMMAND pypto_refactor_b_test)
