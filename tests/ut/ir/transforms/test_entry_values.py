# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pypto.language as pl
import pytest
import torch
from pypto import backend, codegen, passes
from pypto.debug import torch_codegen
from pypto.ir._entry_values import prepare_entry_values


def _program(names="lookup", *, body=None, write_index=0):
    attribute = f'pl.func_attr({{"entry_value_params": "{names}"}})' if names is not None else "pass"
    if body is None:
        body = f"""
        for step in pl.range(3):
            if step < visits:
                pl.tensor.write(cache, [{write_index}], pl.cast(20 + step, pl.INT32))
                sample = pl.tensor.read(lookup, [1])
                pl.tensor.write(log, [step], sample)
        """
    return pl.parse_program(f"""
@pl.program
class SharedStorage:
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def entry(self, lookup: pl.Tensor[[2], pl.INT32], cache: pl.InOut[pl.Tensor[[2], pl.INT32]],
              log: pl.Out[pl.Tensor[[3], pl.INT32]], visits: pl.Scalar[pl.INDEX]):
        {attribute}
        {body.strip()}
""")


def _prepare(program):
    return prepare_entry_values(program, backend.get_backend_instance(backend.BackendType.Ascend910))


@pytest.mark.parametrize("placement", ["exact", "partial", "shared-disjoint", "separate"])
@pytest.mark.parametrize("visits", [0, 1, 3])
def test_entry_snapshot_keeps_initial_values_and_commits_cache_writes(placement, visits):
    def execute(program):
        namespace = {}
        exec(torch_codegen(program["entry"]), namespace)  # noqa: S102
        backing = torch.tensor([11, 12, 13, 14], dtype=torch.int32)
        lookup = backing[:2]
        cache = {
            "exact": backing[:2],
            "partial": backing[1:3],
            "shared-disjoint": backing[2:4],
            "separate": backing[2:4].clone(),
        }[placement]
        log = torch.full((3,), -1, dtype=torch.int32)
        namespace["entry"](lookup, cache, log, visits)
        if visits:
            assert cache[int(placement == "exact")].item() == 19 + visits
        return log.tolist()

    expected = [12] * visits + [-1] * (3 - visits)
    source = _program(write_index=int(placement == "exact"))
    assert execute(_prepare(source)) == expected
    # Remove only the opt-in. A write through the partially overlapping formal
    # now changes the metadata that subsequent reads observe.
    ordinary = _program(None, write_index=int(placement == "exact"))
    assert _prepare(ordinary) is ordinary
    live = [20 + i for i in range(visits)] + [-1] * (3 - visits)
    assert execute(ordinary) == (live if placement in {"partial", "exact"} else expected)


@pytest.mark.parametrize("names", ["unknown", "cache", "visits", "lookup lookup", ""])
def test_entry_values_refuses_invalid_contract(names):
    with pytest.raises(ValueError):
        _prepare(_program(names))


@pytest.mark.parametrize(
    "use",
    [
        "pl.tensor.write(lookup, [1], pl.cast(1, pl.INT32))",
        "alias = lookup\n        pl.tensor.write(alias, [0], pl.cast(1, pl.INT32))",
    ],
)
def test_entry_values_refuses_writes_through_annotated_input(use):
    with pytest.raises(ValueError, match="read-only use"):
        _prepare(_program(body=use))


def test_unprepared_contract_cannot_reach_native_emission():
    program = _program()
    with pytest.raises(ValueError, match="entry_value_params must be materialized"):
        codegen.generate_orchestration(program, program["entry"])


def test_entry_values_refuses_unsupported_execution():
    p = _program()
    with pytest.raises(ValueError, match="TensorMap"):
        prepare_entry_values(p, backend.get_backend_instance(backend.BackendType.Ascend950))
    with (
        passes.PassContext([], runtime=passes.RuntimeKind.HOST_BUILD_GRAPH),
        pytest.raises(ValueError, match="TensorMap"),
    ):
        _prepare(p)


@pytest.mark.parametrize("write", [False, True])
def test_entry_value_input_forwarded_to_helper(write):
    use = (
        "pl.tensor.write(table, [0], pl.cast(9, pl.INT32))"
        if write
        else "pl.tensor.write(out, [0], pl.tensor.read(table, [0]))"
    )
    program = pl.parse_program(f"""
@pl.program
class Forwarding:
    @pl.function(type=pl.FunctionType.Inline)
    def helper(self, table: pl.Tensor[[2], pl.INT32], out: pl.Out[pl.Tensor[[2], pl.INT32]]):
        {use}
    @pl.function(level=pl.Level.CHIP, role=pl.Role.Orchestrator)
    def entry(self, metadata: pl.Tensor[[2], pl.INT32], out: pl.Out[pl.Tensor[[2], pl.INT32]]):
        pl.func_attr({{"entry_value_params": "metadata"}})
        self.helper(metadata, out)
""")
    if write:
        with pytest.raises(ValueError, match="read-only use"):
            _prepare(program)
    else:
        assert "entry_value_params" not in _prepare(program)["entry"].attrs
