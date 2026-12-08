# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Reserved ``Function.attrs`` keys shared between the DSL, the backend and the JIT.

Every key here is also declared in C++ as an ``inline constexpr const char*`` in
``include/pypto/ir/function.h``, which carries the authoritative lifecycle
documentation for each one (which pass writes it, which reads it, whether it is
ever stripped). This module is the Python half of the same pair so a rename has
one place to change per layer instead of one place per call site.

``tests/lint/check_function_attr_key_parity.py`` fails when the two halves
disagree, so a key added or renamed on one side cannot silently drift from the
other.
"""

# Immutable whole-kernel selection, retained through storage and lowering (bool).
BUFFER_IR_SELECTED_ATTR = "buffer_ir_selected"

# Pairs of disjoint external GM tensor positions on an orchestration entry.
GM_DISJOINT_PAIRS_ATTR = "gm_disjoint_pairs"

# Whole-kernel physical synchronization owned by RealizeSync (bool).
PYPTO_AUTOSYNC_ATTR = "pypto_autosync"

# Explicit atomic module ownership; codegen still checks every emitted domain.
AUTOSYNC_WHOLE_MODULE_ATTR = "autosync_whole_module"

# Whole-kernel delegation reason recorded by RealizeSync (str).
AUTOSYNC_FALLBACK_REASON_ATTR = "autosync_fallback_reason"

# Caller bounds, alignment, and row coverage retained by staged InsertSync.
AUTOSYNC_REQUIRED_INVOCATION_FACTS_ATTR = "autosync_required_dma_offset_facts"
AUTOSYNC_REQUIRED_GM_ISOLATION_ATTR = "autosync_required_isolated_gm_formals"
AUTOSYNC_REQUIRED_CACHED_READS_ATTR = "autosync_required_readonly_gm_formals"
AUTOSYNC_LOGICAL_EXTERNAL_PROJECTION_ATTR = "autosync_logical_external_projection"
AUTOSYNC_REGIONAL_READER_BOUNDARY_ATTR = "autosync_regional_reader_boundary"
AUTOSYNC_RETAINED_READER_EXPORTS_ATTR = "autosync_retained_reader_exports"

# Selector refusal and producer diagnostics; never authorize synchronization.
BUFFER_ADMISSION_VERSION_ATTR = "buffer_admission_version"
BUFFER_ADMISSION_PROPERTY_ATTR = "buffer_admission_property"
BUFFER_ADMISSION_STAGE_ATTR = "buffer_admission_stage"
BUFFER_ADMISSION_OPERATION_ATTR = "buffer_admission_operation"
BUFFER_ADMISSION_LOCATION_ATTR = "buffer_admission_location"
AUTOSYNC_ANALYSIS_POLICY_ATTR = "autosync_analysis_policy"
AUTOSYNC_REGION_PROVIDERS_ATTR = "autosync_region_providers"
AUTOSYNC_ACCESS_PRECISION_ATTR = "autosync_access_precision"
AUTOSYNC_REALIZATION_ORDER_ATTR = "autosync_realization_order"
AUTOSYNC_RECOVERY_ATTR = "autosync_recovery"
AUTOSYNC_CHILD_ATTEMPT_COUNT_ATTR = "autosync_child_attempt_count"
AUTOSYNC_RETAINED_CHILD_COUNT_ATTR = "autosync_retained_child_count"
AUTOSYNC_CHILD_REFUSALS_ATTR = "autosync_child_refusals"

# AIV kernel running on BOTH vector sub-lanes of a mixed kernel (bool).
DUAL_AIV_DISPATCH_ATTR = "dual_aiv_dispatch"

# InCore function outlined from a scope holding ``pl.split_aiv`` region(s) (bool).
SPLIT_AIV_ATTR = "split_aiv"

# Absolute path to a hand-written external C++ kernel source (str). When present
# on an AIC/AIV function the DSL body is empty (``...``): the compiler assigns the
# function a kernel func_id and emits the orchestration submit as usual, but skips
# PyPTO codegen and instead compiles the referenced ``.cpp`` as the InCore kernel
# (see pto_backend).
EXTERNAL_SOURCE_ATTR = "external_source"

# Ordered parameter references returned by a declaration-only external kernel.
EXTERNAL_RETURN_PARAMS_ATTR = "external_return_params"

# Required binary admission and completion policy for native callbacks.
EXTERNAL_BINARY_POLICY_ATTR = "external_binary_policy"

EXTERNAL_RUNTIME_ATTR = "external_runtime"

# Bridge-generated host checker definition and symbol; see function.h.
EXTERNAL_PREFLIGHT_SOURCE_ATTR = "external_preflight_source"
EXTERNAL_PREFLIGHT_SYMBOL_ATTR = "external_preflight_symbol"

# Package-resource handle (":pypto.runtime.builtins.collectives.<op>") naming the
# builtin template package that supplies a compiler-synthesized kernel's C++
# source (str). Written by LowerL2TensorCollectives on the AIV function it
# synthesizes for a managed CHIP/L2 collective; the backend renders the package's
# ``templates/kernel.cpp.in`` instead of running PyPTO codegen for that function.
BUILTIN_TEMPLATE_DIR_ATTR = "builtin_template_dir"

# Comma-separated ``key=value`` substitutions for the template named by
# ``BUILTIN_TEMPLATE_DIR_ATTR`` (str), e.g. "dtype_cpp=float,ctx_arg_index=5".
BUILTIN_TEMPLATE_VARS_ATTR = "builtin_template_vars"

# Every tensor argument of a dispatch to this kernel must be a contiguous
# row-major view at runtime (bool). Written by LowerL2TensorCollectives on the
# managed CHIP/L2 collective kernel; orchestration codegen checks each argument's
# runtime ``is_contiguous`` flag before the submit.
REQUIRE_CONTIGUOUS_OPERANDS_ATTR = "require_contiguous_operands"

# Opt-out of automatic ``RuntimeScopeStmt`` materialization (bool). Absent means
# True, so only the opt-out (False) is ever stored.
AUTO_SCOPE_ATTR = "auto_scope"

__all__ = [
    "AUTOSYNC_WHOLE_MODULE_ATTR",
    "AUTOSYNC_ACCESS_PRECISION_ATTR",
    "AUTOSYNC_ANALYSIS_POLICY_ATTR",
    "AUTOSYNC_CHILD_ATTEMPT_COUNT_ATTR",
    "AUTOSYNC_CHILD_REFUSALS_ATTR",
    "AUTOSYNC_LOGICAL_EXTERNAL_PROJECTION_ATTR",
    "AUTOSYNC_REALIZATION_ORDER_ATTR",
    "AUTOSYNC_RECOVERY_ATTR",
    "AUTOSYNC_REGION_PROVIDERS_ATTR",
    "AUTOSYNC_REGIONAL_READER_BOUNDARY_ATTR",
    "AUTOSYNC_REQUIRED_CACHED_READS_ATTR",
    "AUTOSYNC_REQUIRED_GM_ISOLATION_ATTR",
    "AUTOSYNC_REQUIRED_INVOCATION_FACTS_ATTR",
    "AUTOSYNC_RETAINED_CHILD_COUNT_ATTR",
    "AUTOSYNC_RETAINED_READER_EXPORTS_ATTR",
    "BUFFER_ADMISSION_LOCATION_ATTR",
    "BUFFER_ADMISSION_OPERATION_ATTR",
    "BUFFER_ADMISSION_PROPERTY_ATTR",
    "BUFFER_ADMISSION_STAGE_ATTR",
    "BUFFER_ADMISSION_VERSION_ATTR",
    "AUTO_SCOPE_ATTR",
    "AUTOSYNC_FALLBACK_REASON_ATTR",
    "BUFFER_IR_SELECTED_ATTR",
    "BUILTIN_TEMPLATE_DIR_ATTR",
    "BUILTIN_TEMPLATE_VARS_ATTR",
    "DUAL_AIV_DISPATCH_ATTR",
    "EXTERNAL_BINARY_POLICY_ATTR",
    "EXTERNAL_PREFLIGHT_SOURCE_ATTR",
    "EXTERNAL_PREFLIGHT_SYMBOL_ATTR",
    "EXTERNAL_RETURN_PARAMS_ATTR",
    "EXTERNAL_RUNTIME_ATTR",
    "EXTERNAL_SOURCE_ATTR",
    "GM_DISJOINT_PAIRS_ATTR",
    "PYPTO_AUTOSYNC_ATTR",
    "REQUIRE_CONTIGUOUS_OPERANDS_ATTR",
    "SPLIT_AIV_ATTR",
]
