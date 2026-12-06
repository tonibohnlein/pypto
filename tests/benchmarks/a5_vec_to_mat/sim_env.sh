#!/usr/bin/env bash
# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------
# Source after the matching CANN set_env.sh. Use the archived camodel recipe.
: "${ASCEND_HOME_PATH:?Source set_env.sh from the matching CANN installation first}"
if [[ -f "$ASCEND_HOME_PATH/bin/setenv.bash" ]]; then
    source "$ASCEND_HOME_PATH/bin/setenv.bash"
fi
export CAMODEL_SOC_VERSION=Ascend950PR_9599
a5_sim="$ASCEND_HOME_PATH/tools/simulator/$CAMODEL_SOC_VERSION"
if [[ ! -d "$a5_sim/camodel" || ! -d "$ASCEND_HOME_PATH/runtime/lib64/stub" ]]; then
    printf 'Matching CANN camodel directory and runtime stubs are required\n' >&2
    return 2
fi
IFS=: read -r -a a5_parts <<< "${LD_LIBRARY_PATH:-}"
a5_ld="$a5_sim/camodel:$a5_sim/lib:$ASCEND_HOME_PATH/runtime/lib64/stub"
for a5_part in "${a5_parts[@]}"; do
    if [[ -n "$a5_part" && "$a5_part" != *'/runtime/lib64'* ]]; then
        a5_ld+=":$a5_part"
    fi
done
export LD_LIBRARY_PATH="$a5_ld"
unset a5_sim a5_parts a5_part a5_ld
