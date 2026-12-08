# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pytest
from pypto.backend._sync_ownership import validate_a5_owned_domains, validate_owned_target


@pytest.mark.parametrize(
    ("source", "arch"),
    [
        ('module attributes {pto.target_arch = "a5", pto.backend = "emitc"} {}', "a2"),
        ('module attributes {pto.target_arch = "a2", pto.backend = "emitc"} {}', "a5"),
        ('module attributes {pto.target_arch = "a5", pto.backend = "vpto"} {}', "a5"),
        ('// pto.target_arch = "a5"\nmodule attributes {pto.target_arch = "a2"} {}', "a5"),
        (
            'module attributes {pto.target_arch = "a5", pto.target_arch = "a5", pto.backend = "emitc"} {}',
            "a5",
        ),
    ],
)
def test_owned_a5_target_mismatch_refuses(source, arch):
    with pytest.raises(ValueError, match="A5"):
        validate_owned_target(source, [f"--pto-arch={arch}", "--pto-backend=emitc"])


def test_owned_a5_target_accepts_first_emitc_module():
    validate_owned_target(
        "// pypto.sync_owned.v1: paired ownership manifest required\n"
        'module attributes {pto.target_arch = "a5", pto.backend = "emitc"} {}',
        ["--pto-arch=a5", "--pto-backend=emitc"],
    )


@pytest.mark.parametrize(
    "functions",
    [
        "  func.func @copy() attributes {pto.kernel_kind = #pto.kernel_kind<cube>} {\n",
        "  func.func @copy() attributes {pto.kernel_kind = #pto.kernel_kind<vector>} {\n"
        "  func.func @other() attributes {pto.kernel_kind = #pto.kernel_kind<vector>} {\n",
        "  // func.func @copy() attributes {pto.kernel_kind = #pto.kernel_kind<vector>} {\n",
    ],
)
def test_a5_owned_inventory_refuses_non_aiv_or_extra_functions(functions):
    manifest = {"domains": [{"function": "copy", "owned": True}]}
    with pytest.raises(ValueError, match="A5"):
        validate_a5_owned_domains(functions, ["--pto-arch=a5"], manifest)
