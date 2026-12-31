# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Operation effects at the DSA-RP allocation boundary."""

from __future__ import annotations

import re
from textwrap import indent

import pypto.language as pl
import pytest
from pypto import DataType, codegen, ir, passes, testing
from pypto.backend import BackendType
from pypto.ir.op import tile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _at_allocation(
    program: ir.Program, *, enable_buffer_ir: bool = True, selected: bool = False
) -> tuple[ir.Function, dict[str, list[testing._DsaOperationSite]], ir.Function]:
    """Capture the actual Tile IR and complete the enclosing default pipeline."""
    captured: list[ir.Function] = []

    def before_pass(pass_obj: passes.Pass, candidate: ir.Program) -> None:
        if pass_obj.get_name() == "AllocateMemoryAddr":
            function = candidate.get_function("main")
            assert function is not None
            captured.append(function)

    instrument = passes.CallbackInstrument(before_pass=before_pass)
    with passes.PassContext(
        [instrument], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=enable_buffer_ir
    ):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(program)
        (function,) = captured
        sites: dict[str, list[testing._DsaOperationSite]] = {}
        for site in testing._collect_dsa_operation_sites(function):
            sites.setdefault(site["operation"].op.name, []).append(site)
    final = lowered.get_function("main")
    assert final is not None
    assert final.ir_stage == (ir.FunctionIRStage.Buffer if selected else ir.FunctionIRStage.Functional)
    assert function.attrs.get("buffer_ir_selected", False) is selected
    return function, sites, final


def _slots(site: testing._DsaOperationSite) -> dict[tuple[bool, int], testing._DsaSlotEffects]:
    return {(slot["is_result"], slot["index"]): slot for slot in site["slots"]}


def _accesses(
    function: ir.Function,
    site: testing._DsaOperationSite,
    *,
    enable_buffer_ir: bool = False,
    memory_planner: passes.MemoryPlanner = passes.MemoryPlanner.DSA_RP,
) -> dict[tuple[bool, int, str], testing._DsaPhysicalAccess]:
    # The capture scope has exited. Use its lowering mode for both probes
    # instead of inheriting the test suite's outer verification context.
    with passes.PassContext([], memory_planner=memory_planner, enable_buffer_ir=enable_buffer_ir):
        return {
            (record["is_result"], record["index"], record["direction"]): record
            for record in testing._collect_dsa_physical_accesses(function)
            if record["site"] == site["site"]
        }


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("forwarding", ["direct", "copy", "join", "loop"])
def test_scalar_update_keeps_semantic_tie_without_merging_roots(
    ascend_backend, enabled: bool, forwarding: str
):
    copy = {
        "direct": "",
        "copy": "alias = y",
        "join": "if n > 0.0:\n            alias = y\n        else:\n            alias = y",
        "loop": "for i, (carry,) in pl.range(2, init_values=(y,)):\n            alias = pl.yield_(carry)",
    }[forwarding]
    operand = "y" if forwarding == "direct" else "alias"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, src: pl.Tensor[[16, 32], pl.FP32],
             out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
        x = pl.load(src, [0, 0], [16, 32])
        n = pl.read(x, [0, 0])
        y = pl.write(x, [0, 1], n)
        {copy}
        z = pl.add({operand}, {operand})
        return pl.store(z, [0, 0], out)
""")
    with passes.PassContext([], enable_buffer_ir=enabled):
        function, sites, _ = _at_allocation(program, enable_buffer_ir=enabled)
        (read,) = sites[ir.get_op("tile.read").name]
        (write,) = sites[ir.get_op("tile.write").name]
        (add,) = sites[ir.get_op("tile.add").name]
        edges = testing.recognize_dsa_reuse_penalties(function)

    assert len(read["slots"]) == 1
    source = _slots(read)[False, 0]
    assert (source["role"], source["read"], source["write"]) == ("payload", "always", "never")
    # PTOAS auto-sync assigns the scalar pipe to each element access even
    # though the same Vec tile participates in vector arithmetic.
    assert read["pipe"] == int(ir.PipeType.S)
    assert write["pipe"] == int(ir.PipeType.S)
    assert add["pipe"] == int(ir.PipeType.V)
    assert write["aliases"] == {0: 0}
    assert _slots(write)[False, 0]["read"] == "unknown"
    assert _slots(write)[False, 0]["write"] == "always"
    assert _slots(write)[True, 0]["read"] == _slots(write)[True, 0]["write"] == "never"
    assert read["result"] is not None and write["operation"].args[2].same_as(read["result"])
    assert write["result"] is not None
    lhs, rhs = add["operation"].args
    assert lhs.same_as(rhs)
    assert lhs.same_as(write["result"]) == (forwarding == "direct")
    assert [s["index"] for s in add["slots"] if not s["is_result"]] == [0, 1]
    # The emitter rebinds the value even when InitMemRef gives the two
    # names distinct base tokens. Neither root gains a whole-buffer edge.
    x = write["operation"].args[0]
    y = write["result"]
    assert isinstance(x, ir.Var)
    assert isinstance(x.type, ir.TileType) and isinstance(y.type, ir.TileType)
    assert x.type.memref is not None and y.type.memref is not None
    assert not x.type.memref.base_.same_as(y.type.memref.base_)
    # Copies and control-flow results keep the stale MemRef token. They cannot settle the
    # conflict introduced by tile.write's semantic tie to x.
    assert isinstance(lhs.type, ir.TileType) and lhs.type.memref is not None
    assert lhs.type.memref.base_.same_as(y.type.memref.base_)
    source_read = _accesses(function, read, enable_buffer_ir=enabled)[False, 0, "read"]
    update = _accesses(function, write, enable_buffer_ir=enabled)
    uses = _accesses(function, add, enable_buffer_ir=enabled)
    for lane, offset in ((source_read, 0), (update[False, 0, "write"], 4)):
        assert lane["space"] == ir.MemorySpace.Vec
        assert lane["base"] is not None and lane["base"].same_as(x.type.memref.base_)
        assert lane["runs"] == ([(offset, 1, 0, 4)] if ascend_backend == BackendType.Ascend910 else None)
    assert update[False, 0, "read"]["runs"] is None
    assert update[True, 0, "read"]["runs"] == update[True, 0, "write"]["runs"] == []
    for index in (0, 1):
        use = uses[False, index, "read"]
        assert use["space"] == ir.MemorySpace.Vec and use["base"] is None and use["runs"] is None
    assert all(
        {x.name_hint, y.name_hint}.isdisjoint((edge["first_name"], edge["second_name"])) for edge in edges
    )


def test_scalar_write_without_binding_and_partial_view(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            src: pl.Tensor[[16, 32], pl.FP32],
            row: pl.Scalar[pl.INDEX],
            value: pl.Scalar[pl.FP32],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ) -> pl.Tensor[[16, 32], pl.FP32]:
            x = pl.load(src, [0, 0], [16, 32])
            pl.tile.write(x, [row, 0], value)
            z = pl.add(x, x)
            view = pl.tile.slice(z, [8, 32], [8, 0])
            pl.tile.write(view, [0, 1], value)
            return pl.store(z, [0, 0], out)

    function, sites, _ = _at_allocation(Before)
    first, second = sites[ir.get_op("tile.write").name]
    (add,) = sites[ir.get_op("tile.add").name]
    (view,) = sites[ir.get_op("tile.slice").name]
    for update in (first, second):
        assert update["result"] is None
        assert update["aliases"] == {0: 0}
        assert _slots(update)[False, 0]["write"] == "always"
        assert _slots(update)[False, 0]["read"] == "unknown"
        assert _slots(update)[True, 0]["write"] == "never"
    indices = first["operation"].args[1]
    assert isinstance(indices, ir.MakeTuple) and indices.elements[0].same_as(function.params[1])
    assert all(arg.same_as(first["operation"].args[0]) for arg in add["operation"].args)
    assert view["result"] is not None and second["operation"].args[0].same_as(view["result"])
    for update in (first, second):
        assert _accesses(function, update, enable_buffer_ir=True)[False, 0, "write"]["runs"] is None


def _compare(
    function: ir.Function,
    old: testing._DsaOperationSite,
    new: testing._DsaOperationSite,
    *,
    slot: int = 0,
    write: bool = False,
) -> str:
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        (order,) = testing._compare_dsa_execution(
            function, [(old["site"], slot, write, new["site"], len(new["slots"]) - 1)]
        )
    return order


_STORE_CASES = {
    "direct": ("excluded",),
    "overlap": ("excluded",),
    "disjoint": ("unknown",),
    "independent": ("exposed",),
    "alias": ("unknown",),
    "dynamic_store": ("unknown",),
    "wrong_receiver": ("exposed",),
    "fence": ("excluded",),
}


@pytest.mark.parametrize("mode", _STORE_CASES)
def test_store_completion_order_and_penalty(ascend_backend, mode: str) -> None:
    args = "a: pl.Tensor[[8,32],pl.FP16]"
    two_stores = mode not in ("independent", "wrong_receiver")
    if two_stores:
        args += ", b: pl.Tensor[[16,32],pl.FP32]"
    if mode == "alias":
        args += ", alias: pl.Tensor[[24,32],pl.FP32]"
    if mode == "dynamic_store":
        args += ", n: pl.Scalar[pl.INDEX]"
    args += ", scratch: pl.InOut[pl.Tensor[[24,32],pl.FP32]]"
    args += ", out: pl.Out[pl.Tensor[[8,32],pl.FP32]]"
    second = {"direct": "4", "overlap": "4", "dynamic_store": "n % 9"}.get(mode, "8")
    other = "other = pl.load(b,[0,0],[16,32])" if two_stores else ""
    store = f"stored = pl.store(other,[{second},0],first)" if two_stores else ""
    result = "stored" if two_stores else "first"
    row = 0 if mode == "direct" else 8
    source = "alias" if mode == "alias" else result
    wait = {
        "wrong_receiver": """pl.system.set_flag(pl.PipeType.V,pl.PipeType.MTE3,0)
pl.system.wait_flag(pl.PipeType.V,pl.PipeType.MTE3,0)""",
        "fence": "pl.system.barrier(pipe=pl.PipeType.ALL)",
    }.get(mode, "")
    body = f"""{other}
x = pl.load(a,[0,0],[8,32])
y = pl.tile.cast(x,pl.FP32)
first = pl.store(y,[0,0],scratch)
{store}
{wait}
z = pl.load({source},[{row},0],[8,32])
return {result}, pl.store(pl.add(y,z),[0,0],out)"""
    function = pl.parse(f"@pl.function(type=pl.FunctionType.AIV)\ndef main({args}):\n" + indent(body, "    "))
    assert isinstance(function, ir.Function)
    program = ir.Program([function], "main", function.span)
    lowered, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (cast,) = sites[ir.get_op("tile.cast").name]
    reload = sites[ir.get_op("tile.load").name][-1]
    order = _compare(lowered, cast, reload)
    if mode == "overlap":
        # Ordering the overlapping writes need not release the entire first store.
        first = sites[ir.get_op("tile.store").name][0]
        assert _compare(lowered, first, reload) == "exposed"

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        costs = [
            edge["cost"]
            for edge in testing.recognize_dsa_reuse_penalties(lowered)
            if (edge["first_name"].split("__ssa")[0], edge["second_name"].split("__ssa")[0]) == ("x", "z")
        ]
    expected = _STORE_CASES[mode]
    assert (order, costs) in [(answer, [1] if answer == "exposed" else []) for answer in expected]


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("direct", "exposed"),
        ("fenced", "excluded"),
        ("index", "excluded"),
        ("unrelated", "exposed"),
        ("partial", "unknown"),
        ("scoped", "excluded"),
        ("wrong_receiver", "exposed"),
        ("late", "exposed"),
        ("opaque", "unknown"),
    ],
)
def test_vector_read_before_refill(ascend_backend, mode: str, expected: str):
    prelude = "other = pl.load(y, [0, 0], [7, 48])" if mode == "unrelated" else ""
    index = "idx" if mode in ("index", "unrelated") else "0"
    payload = "other" if mode == "unrelated" else "b"
    receiver = "MTE3" if mode == "wrong_receiver" else "MTE2"
    signal = f"pl.system.set_flag(pl.PipeType.V, pl.PipeType.{receiver}, 0)"
    wait = f"pl.system.wait_flag(pl.PipeType.V, pl.PipeType.{receiver}, 0)"
    before = signal if mode == "late" else ""
    between = {
        "index": f"v = pl.tile.read({payload}, [0, 0])\n        idx = pl.cast(v > 0.0, pl.INDEX)",
        "unrelated": f"v = pl.tile.read({payload}, [0, 0])\n        idx = pl.cast(v > 0.0, pl.INDEX)",
        "fenced": "pl.system.barrier(pipe=pl.PipeType.ALL)",
        "scoped": f"{signal}\n        {wait}",
        "wrong_receiver": f"{signal}\n        {wait}",
        "late": wait,
        "opaque": "padded = pl.tile.fillpad(b)",
    }.get(mode, "")
    value = "padded" if mode == "opaque" else "b"
    valid = ", valid_shape=[6, 48]" if mode == "partial" else ""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[7, 48], pl.BF16], y: pl.Tensor[[8, 48], pl.BF16],
             out: pl.Out[pl.Tensor[[7, 48], pl.FP32]]) -> pl.Tensor[[7, 48], pl.FP32]:
        {prelude}
        a = pl.load(x, [0, 0], [7, 48]{valid})
        {before}
        b = pl.tile.cast(a, pl.FP32)
        {between}
        c = pl.load(y, [{index}, 0], [7, 48])
        d = pl.tile.cast(c, pl.FP32)
        z = pl.add({value}, d)
        return pl.store(z, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    cast = sites[ir.get_op("tile.cast").name][0]
    refill = sites[ir.get_op("tile.load").name][-1]
    assert _compare(function, cast, refill) == expected
    if index == "idx":
        assert _accesses(function, refill)[True, 0, "write"]["runs"] is None


@pytest.mark.parametrize(
    ("source", "row", "expected"),
    [
        ("scratch", 0, "excluded"),
        ("stored", 4, "excluded"),
        ("stored", 8, "exposed"),
        ("other", 0, "unknown"),
    ],
)
def test_gm_completion_requires_proven_window(ascend_backend, source: str, row: int, expected: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], other: pl.Tensor[[16, 32], pl.FP32],
             scratch: pl.InOut[pl.Tensor[[16, 32], pl.FP32]], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]
    ) -> tuple[pl.Tensor[[16, 32], pl.FP32], pl.Tensor[[8, 32], pl.FP32]]:
        x = pl.load(a, [0, 0], [8, 32])
        stored = pl.store(x, [0, 0], scratch)
        y = pl.load({source}, [{row}, 0], [8, 32])
        return stored, pl.store(y, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    store = sites[ir.get_op("tile.store").name][0]
    refill = sites[ir.get_op("tile.load").name][-1]
    assert _compare(function, store, refill) == expected
    assert _accesses(function, refill)[False, 0, "read"]["runs"] is None


@pytest.mark.parametrize(("wait", "expected"), [("none", "unknown"), ("explicit", "excluded")])
def test_inferred_wait_only_orders_its_reload(ascend_backend, wait: str, expected: str) -> None:
    signal = (
        "pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)\n"
        "        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE2, 0)"
    )
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[8, 32], pl.FP16], scratch: pl.InOut[pl.Tensor[[16, 32], pl.FP32]],
             out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]
    ) -> tuple[pl.Tensor[[16, 32], pl.FP32], pl.Tensor[[8, 32], pl.FP32]]:
        x = pl.load(a, [0, 0], [8, 32])
        y = pl.tile.cast(x, pl.FP32)
        stored = pl.store(y, [0, 0], scratch)
        {signal if wait == "explicit" else ""}
        first = pl.load(stored, [0, 0], [8, 32])
        second = pl.load(stored, [8, 0], [8, 32])
        return stored, pl.store(pl.add(first, second), [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (cast,) = sites[ir.get_op("tile.cast").name]
    _, first, second = sites[ir.get_op("tile.load").name]
    assert _compare(function, cast, first) == "excluded"
    assert _compare(function, cast, second) == expected


@pytest.mark.parametrize("wait", ["none", "store", "transitive", "all"])
def test_two_readers_and_transitive_completion(ascend_backend, wait: str):
    source = "y" if wait == "transitive" else "x"
    scratch_dtype = "FP16" if wait == "transitive" else "FP32"
    reload = "pl.tile.cast(z, pl.FP32)" if wait == "transitive" else "z"
    between = {
        "none": "",
        "store": "pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)\n"
        "        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)",
        "transitive": "pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)\n"
        "        pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 0)",
        "all": "pl.system.barrier(pipe=pl.PipeType.ALL)",
    }[wait]
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[8, 32], pl.FP32], scratch: pl.InOut[pl.Tensor[[16, 32], pl.{scratch_dtype}]],
             out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]
    ) -> tuple[pl.Tensor[[16, 32], pl.{scratch_dtype}], pl.Tensor[[8, 32], pl.FP32]]:
        x = pl.load(a, [0, 0], [8, 32])
        y = pl.tile.cast(x, pl.FP16)
        stored = pl.store({source}, [0, 0], scratch)
        {between}
        z = pl.load(stored, [8, 0], [8, 32])
        return stored, pl.store(pl.add({reload}, pl.tile.cast(y, pl.FP32)), [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    cast = sites[ir.get_op("tile.cast").name][0]
    store = sites[ir.get_op("tile.store").name][0]
    refill = sites[ir.get_op("tile.load").name][-1]
    assert _compare(function, cast, refill) == ("excluded" if wait in ("all", "transitive") else "exposed")
    assert _compare(function, store, refill) == ("exposed" if wait == "none" else "excluded")


@pytest.mark.parametrize("mode", ["prefix", "relay", "after_signal", "gm_raw"])
def test_scoped_completion_relay(ascend_backend, mode: str):
    relay = (
        "pl.system.set_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)\n"
        "        pl.system.wait_flag(pl.PipeType.V, pl.PipeType.MTE3, 0)"
    )
    prerequisite = {
        "prefix": "first = pl.store(y, [0, 0], scratch)",
        "relay": relay,
        "gm_raw": relay,
        "after_signal": "",
    }[mode]
    target = "first" if mode == "prefix" else "scratch"
    signal = "pl.system.set_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 1)"
    before = signal if mode == "after_signal" else ""
    after = "" if mode in ("after_signal", "gm_raw") else signal
    wait = "" if mode == "gm_raw" else "pl.system.wait_flag(pl.PipeType.MTE3, pl.PipeType.MTE2, 1)"
    row = 8 if mode == "gm_raw" else 16
    store = "y" if mode == "after_signal" else "other"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[8, 32], pl.FP16], b: pl.Tensor[[8, 32], pl.FP32],
             scratch: pl.InOut[pl.Tensor[[24, 32], pl.FP32]], out: pl.Out[pl.Tensor[[8, 32], pl.FP32]]
    ) -> tuple[pl.Tensor[[24, 32], pl.FP32], pl.Tensor[[8, 32], pl.FP32]]:
        other = pl.load(b, [0, 0], [8, 32])
        x = pl.load(a, [0, 0], [8, 32])
        y = pl.tile.cast(x, pl.FP32)
        {prerequisite}
        {before}
        stored = pl.store({store}, [8, 0], {target})
        {after}
        {wait}
        z = pl.load(stored, [{row}, 0], [8, 32])
        return stored, pl.store(pl.add(y, z), [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    cast = sites[ir.get_op("tile.cast").name][0]
    refill = sites[ir.get_op("tile.load").name][-1]
    assert _compare(function, cast, refill) == ("exposed" if mode == "after_signal" else "excluded")


@pytest.mark.parametrize("cols", [64, 128])
def test_native_reduction_scratch_is_not_a_payload_dependency(ascend_backend, cols: int):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[16, {cols}], pl.FP32],
             out: pl.Out[pl.Tensor[[16, 1], pl.FP32]]) -> pl.Tensor[[16, 1], pl.FP32]:
        x = pl.load(a, [0, 0], [8, {cols}])
        tmp = pl.tile.create([8, {cols}], pl.FP32, target_memory=pl.Mem.Vec)
        total = pl.tile.row_sum(x, tmp)
        y = pl.load(a, [8, 0], [8, {cols}])
        other = pl.tile.row_sum(y, tmp)
        first = pl.store(total, [0, 0], out)
        return pl.store(other, [8, 0], first)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    total = sites[ir.get_op("tile.row_sum").name][0]
    refill = sites[ir.get_op("tile.load").name][-1]
    assert _compare(function, total, refill) == "exposed"
    scratch = _accesses(function, total)
    assert scratch[False, 1, "read"]["runs"] == []
    assert scratch[False, 1, "write"]["runs"] == ([] if cols == 64 else [(0, 8, 512, 256)])


@pytest.mark.parametrize("fenced", [False, True])
def test_matrix_operand_refill_retains_accesses_and_barrier(ascend_backend, fenced: bool):
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if fenced else ""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, x: pl.Tensor[[48, 16], pl.FP16], w: pl.Tensor[[16, 48], pl.FP16],
             out: pl.InOut[pl.Tensor[[48, 48], pl.FP32]]) -> pl.Tensor[[48, 48], pl.FP32]:
        a = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        b = pl.load(w, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        c = pl.load(x, [16, 0], [32, 16], target_memory=pl.Mem.Mat)
        d = pl.load(w, [0, 16], [16, 32], target_memory=pl.Mem.Mat)
        r0 = pl.tile.extract(b, 0, 0, [16, 16], target_memory=pl.Mem.Right)
        l0 = pl.tile.extract(a, 0, 0, [16, 16], target_memory=pl.Mem.Left)
        p0 = pl.tile.matmul(l0, r0)
        first = pl.tile.store(p0, [0, 0], out)
        {fence}
        r1 = pl.tile.extract(d, 0, 0, [16, 32], target_memory=pl.Mem.Right)
        l1 = pl.tile.extract(c, 0, 0, [32, 16], target_memory=pl.Mem.Left)
        p1 = pl.tile.matmul(l1, r1)
        return pl.tile.store(p1, [16, 16], first)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    first, second = sites[ir.get_op("tile.matmul").name]
    assert first["pipe"] == int(ir.PipeType.M)
    stores = sites[ir.get_op("tile.store").name]
    for product, store, width, input_bytes in zip(
        (first, second), stores, (1024, 4096), (512, 1024), strict=True
    ):
        access = _accesses(function, product)
        assert access[True, 0, "write"]["runs"] == [(0, 1, 0, width)]
        for index in (0, 1):
            assert access[False, index, "read"]["runs"] == [(0, 1, 0, input_bytes)]
        assert _accesses(function, store)[False, 0, "read"]["runs"] == [(0, 1, 0, width)]
    for index, space in enumerate((ir.MemorySpace.Left, ir.MemorySpace.Right)):
        operand = first["operation"].args[index]
        assert isinstance(operand.type, ir.TileType) and operand.type.memory_space == space
        assert _slots(first)[False, index]["read"] == "always"
        refill = next(
            site
            for site in sites[ir.get_op("tile.extract").name]
            if site["result"] is not None and site["result"].same_as(second["operation"].args[index])
        )
        assert refill["pipe"] == int(ir.PipeType.MTE1)
        assert _slots(refill)[True, 0]["write"] == "always"
        access = _accesses(function, refill)
        assert access[False, 0, "read"]["runs"] == [(0, 1, 0, 1024)]
        assert access[True, 0, "write"]["runs"] == [(0, 1, 0, 1024)]
        assert _compare(function, first, refill, slot=index) == ("excluded" if fenced else "exposed")
    assert _compare(function, stores[0], second) == ("excluded" if fenced else "exposed")
    # A full barrier changes ordering evidence, not the operand directions.
    barriers = sites.get(ir.get_op("system.bar_all").name, [])
    assert len(barriers) == int(fenced)
    if fenced:
        assert barriers[0]["ordering"] == "explicit" and not barriers[0]["slots"]


@pytest.mark.parametrize("layout", ["ND", "NZ"])
def test_int8_mat_transfer_preserves_nz_stripes(ascend_backend, layout: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, x: pl.Tensor[[96, 192], pl.INT8, pl.{layout}],
             y: pl.Tensor[[96, 96], pl.INT8, pl.{layout}]):
        a = pl.load(x, [0, 64], [96, 64], target_memory=pl.Mem.Mat)
        _r = pl.tile.extract(a, 64, 0, [32, 64], target_memory=pl.Mem.Right)
        b = pl.load(y, [0, 32], [96, 32], target_memory=pl.Mem.Mat)
        _s = pl.tile.move(b, target_memory=pl.Mem.Right)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    first, second = sites[ir.get_op("tile.load").name]
    (extract,) = sites[ir.get_op("tile.extract").name]
    (move,) = sites[ir.get_op("tile.move").name]
    assert _accesses(function, first)[True, 0, "write"]["runs"] == [(0, 1, 0, 6144)]
    assert _accesses(function, second)[True, 0, "write"]["runs"] == [(0, 1, 0, 3072)]
    assert _accesses(function, first)[False, 0, "read"]["runs"] is None
    read = _accesses(function, extract)
    assert read[False, 0, "read"]["runs"] == [(2048, 2, 3072, 1024)]
    assert read[True, 0, "write"]["runs"] == [(0, 1, 0, 2048)]
    transfer = _accesses(function, move)
    assert transfer[False, 0, "read"]["runs"] == transfer[True, 0, "write"]["runs"] == [(0, 1, 0, 3072)]
    if layout == "NZ":
        # GM column 64 is block 2. It does not shift the local Mat origin.
        source = first["operation"].args[0].type
        assert isinstance(source, ir.TensorType) and source.tensor_view is not None
        assert source.tensor_view.layout == ir.TensorLayout.NZ
        for dims, expected in (
            (source.shape, [1, 6, 6, 16, 32]),
            (source.tensor_view.stride, [18432, 3072, 512, 32, 1]),
        ):
            assert [dim.value for dim in dims if isinstance(dim, ir.ConstInt)] == expected
        for arg, expected in zip(
            first["operation"].args[1:], ([0, 2, 0, 0, 0], [1, 2, 6, 16, 32], [1, 2, 6, 16, 32]), strict=True
        ):
            assert isinstance(arg, ir.MakeTuple)
            assert [dim.value for dim in arg.elements if isinstance(dim, ir.ConstInt)] == expected
        pto = codegen.PTOCodegen().generate(
            ir.Program([final], final.name, final.span), emit_source_loc=False
        )
        assert "#pto.layout<nz>" in pto and "!pto.partition_tensor_view<1x2x6x16x32xi8>" in pto


@pytest.mark.parametrize("dtype,out_type", [("FP16", "FP32"), ("BF16", "FP32"), ("INT8", "INT32")])
def test_mad_inputs_are_independent_of_initialization(ascend_backend, dtype: str, out_type: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, x: pl.Tensor[[64, 32], pl.{dtype}], w: pl.Tensor[[32, 64], pl.{dtype}],
             row: pl.Scalar[pl.INDEX], init: pl.Scalar[pl.BOOL],
             out: pl.Out[pl.Tensor[[32, 64], pl.{out_type}]]) -> pl.Tensor[[32, 64], pl.{out_type}]:
        a = pl.load(x, [row, 0], [32, 32], target_memory=pl.Mem.Mat)
        b = pl.load(w, [0, 0], [32, 64], target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(a, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(b, target_memory=pl.Mem.Right)
        acc = pl.tile.matmul(lhs, rhs)
        result = pl.tile.matmul_acc(acc, lhs, rhs, init_cond=init)
        return pl.tile.store(result, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (load, _) = sites[ir.get_op("tile.load").name]
    (first,) = sites[ir.get_op("tile.matmul").name]
    (update,) = sites[ir.get_op("tile.matmul_acc").name]
    width = 1024 if dtype == "INT8" else 2048
    refill = _accesses(function, load)
    assert refill[False, 0, "read"]["runs"] is None
    assert refill[True, 0, "write"]["runs"] == [(0, 1, 0, width)]
    for product, index in ((first, 0), (update, 1)):
        access = _accesses(function, product)
        assert access[False, index, "read"]["runs"] == [(0, 1, 0, width)]
        assert access[False, index + 1, "read"]["runs"] == [(0, 1, 0, 2 * width)]
    acc = _accesses(function, update)
    assert acc[False, 0, "read"]["runs"] is None
    assert acc[False, 0, "write"]["runs"] == [(0, 1, 0, 8192)]


def test_native_execution_rejects_malformed_load_before_dispatch(ascend_backend):
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TensorType([8, 32], DataType.FP32), span)
    base = ir.Var("base", ir.PtrType(), span)
    tile_type = ir.TileType([8, 32], DataType.FP32, ir.MemRef(base, 0, 1024, span), None, ir.MemorySpace.Vec)
    x = ir.Var("x", tile_type, span)
    load = ir.Call(ir.Op("tile.load"), [src], tile_type, span)
    body = ir.SeqStmts([ir.AssignStmt(x, load, span), ir.ReturnStmt(span)], span)
    function = ir.Function("main", [src], [], body, span, type=ir.FunctionType.InCore)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        assert testing._compare_dsa_execution(function, [(0, 1, True, 0, 1)]) == ["unknown"]


@pytest.mark.parametrize(("trips", "expected"), [(0, None), (2, [(0, 1, 0, 1024)])])
def test_accumulator_store_needs_a_proven_loop_update(ascend_backend, trips: int, expected):
    function = pl.parse(f"""@pl.function(type=pl.FunctionType.AIC)
def main(a: pl.Tensor[[16,16],pl.FP16], b: pl.Tensor[[16,16],pl.FP16],
         out: pl.InOut[pl.Tensor[[16,16],pl.FP32]]) -> pl.Tensor[[16,16],pl.FP32]:
    x = pl.load(a,[0,0],[16,16],target_memory=pl.Mem.Mat)
    y = pl.load(b,[0,0],[16,16],target_memory=pl.Mem.Mat)
    lhs = pl.tile.move(x,target_memory=pl.Mem.Left)
    rhs = pl.tile.move(y,target_memory=pl.Mem.Right)
    old = pl.tile.create([16,16],pl.FP32,target_memory=pl.Mem.Acc)
    for z in pl.range({trips}):
        prior = pl.tile.matmul_acc(old,lhs,rhs,init_cond=z == 0)
        old = prior
    return pl.store(old,[0,0],out)
""")
    assert isinstance(function, ir.Function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        program = passes.convert_to_ssa()(ir.Program([function], "main", function.span))
        program = passes.init_mem_ref()(program)
        lowered = next(iter(program.functions.values()))
        store = next(
            site
            for site in testing._collect_dsa_operation_sites(lowered)
            if site["operation"].op.name == ir.get_op("tile.store").name
        )
        assert _accesses(lowered, store)[False, 0, "read"]["runs"] == expected


@pytest.mark.parametrize(("initializer", "expected"), [(3, "exposed"), (5, "excluded")])
def test_fix_to_first_mad_needs_initializing_visit(ascend_backend, initializer: int, expected: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, a: pl.Tensor[[16, 16], pl.FP16], b: pl.Tensor[[16, 16], pl.FP16],
             out: pl.InOut[pl.Tensor[[32, 16], pl.FP32]]) -> pl.Tensor[[32, 16], pl.FP32]:
        x = pl.load(a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        y = pl.load(b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        lhs = pl.tile.move(x, target_memory=pl.Mem.Left)
        rhs = pl.tile.move(y, target_memory=pl.Mem.Right)
        prior = pl.tile.matmul(lhs, rhs)
        drained = pl.store(prior, [0, 0], out)
        seed = pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Acc)
        for k in pl.range(3, 9, 2):
            updated = pl.tile.matmul_acc(seed, lhs, rhs, init_cond=k == {initializer})
            result = pl.store(updated, [16, 0], drained)
        return result
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    drain = sites[ir.get_op("tile.store").name][0]
    (mad,) = sites[ir.get_op("tile.matmul_acc").name]
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        assert testing._compare_dsa_execution(function, [(drain["site"], 0, False, mad["site"], 0)]) == [
            expected
        ]


@pytest.mark.parametrize(("jump", "expected"), [("break", "excluded"), ("continue", "exposed")])
def test_loop_break_skips_refill(ascend_backend, jump: str, expected: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, out: pl.InOut[pl.Tensor[[16, 32], pl.FP32]]) -> pl.Tensor[[16, 32], pl.FP32]:
        for i in pl.range(3, 9, 2):
            if i == 5:
                {jump}
            if i == 3:
                x = pl.tile.full([8, 32], pl.FP32, 1.0)
                out = pl.store(x, [0, 0], out)
            if i == 7:
                z = pl.tile.full([8, 32], pl.FP32, 2.0)
                out = pl.store(z, [8, 0], out)
        return out
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    store = sites[ir.get_op("tile.store").name][0]
    refill = sites[ir.get_op("tile.full").name][-1]
    assert _compare(function, store, refill) == expected


def test_partial_mat_load_does_not_claim_padding(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(self, x: pl.Tensor[[96, 192], pl.INT8]):
            a = pl.load(x, [0, 0], [96, 64], valid_shape=[96, 48], target_memory=pl.Mem.Mat)
            _r = pl.tile.extract(a, 64, 0, [32, 64], target_memory=pl.Mem.Right)

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    (load,) = sites[ir.get_op("tile.load").name]
    (extract,) = sites[ir.get_op("tile.extract").name]
    assert _accesses(function, load)[True, 0, "write"]["runs"] is None
    transfer = _accesses(function, extract)
    assert transfer[False, 0, "read"]["runs"] is None
    assert transfer[True, 0, "write"]["runs"] is None


def test_fragmented_store_preserves_view_and_gm_offsets(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, src: pl.Tensor[[4, 16], pl.FP32], out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]
        ) -> pl.Tensor[[4, 16], pl.FP32]:
            prior = pl.load(src, [0, 0], [4, 16], target_memory=pl.Mem.Vec)
            first = pl.store(prior, [0, 0], out)
            view = pl.tile.slice(prior, [1, 16], [1, 0])
            return pl.store(view, [2, 0], first)

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    first, second = sites[ir.get_op("tile.store").name]
    (view,) = sites[ir.get_op("tile.slice").name]
    assert view["aliases"] == {0: 0}
    assert view["operation"].args[0].same_as(first["operation"].args[0])
    assert view["result"] is not None and second["operation"].args[0].same_as(view["result"])
    assert first["result"] is not None and second["operation"].args[2].same_as(first["result"])
    # The source row and the GM destination row describe different windows.
    for offsets, row in ((view["operation"].args[2], 1), (second["operation"].args[1], 2)):
        assert isinstance(offsets, ir.MakeTuple)
        assert isinstance(offsets.elements[0], ir.ConstInt) and offsets.elements[0].value == row
    (load,) = sites[ir.get_op("tile.load").name]
    assert _accesses(function, load)[True, 0, "write"]["runs"] == [(0, 1, 0, 256)]
    for store, expected in ((first, [(0, 1, 0, 256)]), (second, [(64, 1, 0, 64)])):
        assert store["pipe"] == int(ir.PipeType.MTE3)
        assert _slots(store)[False, 0]["read"] == _slots(store)[False, 2]["write"] == "always"
        assert store["aliases"] == {0: 2}
        access = _accesses(function, store)
        assert access[False, 0, "read"]["space"] == ir.MemorySpace.Vec
        assert access[False, 0, "read"]["runs"] == expected
        assert access[False, 0, "write"]["runs"] == []
        assert access[False, 2, "write"]["runs"] is None
        assert access[True, 0, "write"]["runs"] == []


@pytest.mark.parametrize("fenced", [False, True])
@pytest.mark.parametrize("owner", ["load", "full"])
def test_nested_store_uses_native_pitch_once(ascend_backend, fenced: bool, owner: str):
    fence = "pl.system.barrier(pipe=pl.PipeType.ALL)" if fenced else ""
    init = "pl.load(src, [0, 0], [8, 32])" if owner == "load" else "pl.tile.full([8, 32], pl.FP32, 1.0)"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[8, 32], pl.FP32],
             out: pl.Out[pl.Tensor[[2, 8], pl.FP32]]) -> pl.Tensor[[2, 8], pl.FP32]:
        root = {init}
        mid = pl.tile.slice(root, [5, 24], [1, 8])
        view = pl.tile.slice(mid, [2, 8], [2, 8])
        {fence}
        return pl.store(view, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (store,) = sites[ir.get_op("tile.store").name]
    (producer,) = sites[ir.get_op(f"tile.{owner}").name]
    source = store["operation"].args[0]
    assert isinstance(source.type, ir.TileType) and source.type.memref is not None
    # InitMemRef flattens the leaf using the intermediate 24-column width.
    # Both native subviews inherit the original 32-column pitch.
    assert isinstance(source.type.memref.byte_offset_, ir.ConstInt)
    assert source.type.memref.byte_offset_.value == 384
    read = _accesses(function, store)[False, 0, "read"]
    refill = _accesses(function, producer)[True, 0, "write"]
    assert read["base"] is not None and refill["base"] is not None
    assert read["base"].same_as(refill["base"])
    assert read["runs"] == [(448, 2, 128, 32)]
    ((offset, count, pitch, width),) = read["runs"]
    touched = {offset + row * pitch + byte for row in range(count) for byte in range(width)}
    assert touched == set(range(448, 480)) | set(range(576, 608))
    assert touched.isdisjoint(range(480, 576))
    assert refill["runs"] == [(0, 1, 0, 1024)]


def _addressed_vec_tiles(
    final: ir.Function,
) -> tuple[str, dict[str, int], dict[str, tuple[int, str, int, int]]]:
    """Resolve local Vec handles with constant byte addresses and full shapes."""
    pto = codegen.PTOCodegen().generate(ir.Program([final], final.name, final.span), emit_source_loc=False)
    constants = {name: int(value) for name, value in re.findall(r"(%\S+) = arith.constant (\d+) :", pto)}
    tiles = {}
    for handle, addr, valid_row, valid_col, dtype, rows, cols in re.findall(
        r"(%\S+) = pto.alloc_tile addr = (%\S+) valid_row = (%\S+) valid_col = (%\S+) : "
        r"!pto.tile_buf<loc=vec, dtype=(\w+), rows=(\d+), cols=(\d+), .*?blayout=row_major, slayout=none_box",
        pto,
    ):
        assert (constants[valid_row], constants[valid_col]) == (int(rows), int(cols))
        if addr in constants:
            tiles[handle] = (constants[addr], dtype, int(rows), int(cols))
    return pto, constants, tiles


@pytest.mark.parametrize(
    ("producer", "use", "expected"),
    [
        ("load", "direct", [(0, 1, 0, 256)]),
        ("full", "direct", [(0, 1, 0, 256)]),
        ("add", "direct", [(0, 1, 0, 256)]),
        ("cast", "direct", [(0, 1, 0, 256)]),
        ("copy", "direct", [(0, 1, 0, 256)]),
        ("reshape", "direct", [(0, 1, 0, 256)]),
        ("copy", "slice", [(96, 2, 64, 32)]),
        ("reshape", "slice", [(96, 2, 64, 32)]),
        ("copy", "slice_copy", None),
    ],
)
def test_vec_descriptor_store(
    ascend_backend, producer: str, use: str, expected: list[tuple[int, int, int, int]] | None
):
    src_shape = [2, 32] if producer == "reshape" else [4, 16]
    dtype = "FP16" if producer == "cast" else "FP32"
    shape = [4, 16] if use == "direct" else [2, 8]
    definition = {
        "load": "pl.load(src, [0, 0], [4, 16])",
        "full": "pl.tile.full([4, 16], pl.FP32, 1.0)",
        "add": "pl.tile.add(a, a)",
        "cast": "pl.tile.cast(a, pl.FP32)",
        "copy": "a",
        "reshape": "pl.tile.reshape(a, [4, 16])",
    }[producer]
    load = f"a = pl.load(src, [0, 0], {src_shape})" if producer not in ("load", "full") else ""
    view = "part = pl.tile.slice(c, [2, 8], [1, 8])" if use != "direct" else ""
    copy = "alias = part" if use == "slice_copy" else ""
    source = {"direct": "c", "slice": "part", "slice_copy": "alias"}[use]
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[{src_shape}, pl.{dtype}],
             out: pl.Out[pl.Tensor[{shape}, pl.FP32]]) -> pl.Tensor[{shape}, pl.FP32]:
        {load}
        c = {definition}
        {view}
        {copy}
        return pl.store({source}, [0, 0], out)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    (store,) = sites[ir.get_op("tile.store").name]
    read = _accesses(function, store)[False, 0, "read"]
    assert read["space"] == ir.MemorySpace.Vec and read["runs"] == expected
    assert read["base"] is not None
    # Copies have no operation site. Their store still reads the original allocation.
    owner = "load" if producer in ("copy", "reshape") else producer
    (site,) = sites[ir.get_op(f"tile.{owner}").name]
    access = _accesses(function, site)
    write = access[True, 0, "write"]
    assert write["base"] is not None
    assert read["base"].same_as(write["base"])
    assert write["runs"] == [(0, 1, 0, 256)]
    if producer in ("add", "cast"):
        for index in range(2 if producer == "add" else 1):
            assert access[False, index, "read"]["runs"] == [(0, 1, 0, 128 if producer == "cast" else 256)]
    for op in ("reshape", "slice"):
        for descriptor in sites.get(ir.get_op(f"tile.{op}").name, []):
            assert descriptor["aliases"] == {0: 0}
            assert all(record["runs"] == [] for record in _accesses(function, descriptor).values())

    pto, constants, tiles = _addressed_vec_tiles(final)
    (stored,) = re.findall(r"pto.tstore ins\((%\S+) :", pto)
    if use == "direct":
        root = stored
    else:
        (subview,) = re.findall(r"(%\S+) = pto.subview (%\S+)\[(%\S+), (%\S+)\] sizes \[2, 8\]", pto)
        handle, root, row, col = subview
        assert (constants[row], constants[col]) == (1, 8)
        if use == "slice":
            assert stored == handle
        else:
            # A fresh 2 x 8 descriptor at the first byte loses the 64-byte row pitch.
            assert stored != handle
            assert tiles[stored] == (tiles[root][0] + 96, "f32", 2, 8)
    assert tiles[root][1:] == ("f32", 4, 16)
    opcode = {"add": "tadd", "cast": "tcvt", "full": "texpands", "load": "tload"}[owner]
    (output,) = re.findall(rf"pto\.{opcode} .*?outs\((%\S+) :", pto)
    if producer in ("copy", "reshape"):
        assert output != root and tiles[output][0] == tiles[root][0]
        assert tiles[output][1:] == ("f32", *src_shape)
    else:
        assert output == root


@pytest.mark.parametrize("narrow", ["FP16", "BF16"])
def test_dense_vec_instruction_chain(ascend_backend, narrow: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[8, 16], pl.FP32], row: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[8, 16], pl.{narrow}]]) -> pl.Tensor[[8, 16], pl.{narrow}]:
        a = pl.load(src, [row, 0], [4, 16])
        b = pl.tile.add(a, a)
        c = pl.tile.cast(b, pl.{narrow})
        return pl.store(c, [row, 0], out)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    (load,) = sites[ir.get_op("tile.load").name]
    (add,) = sites[ir.get_op("tile.add").name]
    (cast,) = sites[ir.get_op("tile.cast").name]
    (store,) = sites[ir.get_op("tile.store").name]
    refill = _accesses(function, load)
    arithmetic = _accesses(function, add)
    conversion = _accesses(function, cast)
    drain = _accesses(function, store)
    assert refill[False, 0, "read"]["runs"] is None and drain[False, 2, "write"]["runs"] is None
    for write, reads, width in (
        (refill[True, 0, "write"], [arithmetic[False, i, "read"] for i in range(2)], 256),
        (arithmetic[True, 0, "write"], [conversion[False, 0, "read"]], 256),
        (conversion[True, 0, "write"], [drain[False, 0, "read"]], 128),
    ):
        base = write["base"]
        assert base is not None
        for access in [write, *reads]:
            assert access["base"] is not None and base.same_as(access["base"])
            assert access["runs"] == [(0, 1, 0, width)]
    pto, _, tiles = _addressed_vec_tiles(final)
    (a,) = re.findall(r"pto.tload .*?outs\((%\S+) :", pto)
    (b,) = re.findall(rf"pto.tadd ins\({a}, {a} : .*?outs\((%\S+) :", pto)
    (c,) = re.findall(rf"pto.tcvt ins\({b} .*?outs\((%\S+) :", pto)
    assert re.findall(r"pto.tstore ins\((%\S+) :", pto) == [c]
    assert tiles[a][1:] == tiles[b][1:] == ("f32", 4, 16)
    assert tiles[c][1:] == ({"FP16": "f16", "BF16": "bf16"}[narrow], 4, 16)


@pytest.mark.parametrize(
    ("op", "args", "dtype", "out_type", "opcode"),
    [
        ("sub", "a, a", "FP32", "FP32", "tsub"),
        ("mul", "a, a", "FP16", "FP16", "tmul"),
        ("minimum", "a, a", "FP32", "FP32", "tmin"),
        ("maximum", "a, a", "FP16", "FP16", "tmax"),
        ("adds", "a, 1.0", "FP32", "FP32", "tadds"),
        ("subs", "a, 1.0", "FP32", "FP32", "tsubs"),
        ("muls", "a, 1.0", "FP32", "FP32", "tmuls"),
        ("abs", "a", "FP32", "FP32", "tabs"),
        ("cast", "a, pl.FP32", "BF16", "FP32", "tcvt"),
    ],
)
def test_dense_vec_native_families(
    ascend_backend, op: str, args: str, dtype: str, out_type: str, opcode: str
):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, 16], pl.{dtype}],
             out: pl.Out[pl.Tensor[[4, 16], pl.{out_type}]]) -> pl.Tensor[[4, 16], pl.{out_type}]:
        a = pl.load(src, [0, 0], [4, 16])
        c = pl.tile.{op}({args})
        return pl.store(c, [0, 0], out)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    (producer,) = sites[ir.get_op(f"tile.{op}").name]
    (store,) = sites[ir.get_op("tile.store").name]
    access = _accesses(function, producer)
    for index in range(2 if args == "a, a" else 1):
        assert access[False, index, "read"]["runs"] == [(0, 1, 0, 256 if dtype == "FP32" else 128)]
    expected = [(0, 1, 0, 256 if out_type == "FP32" else 128)]
    assert access[True, 0, "write"]["runs"] == expected
    assert _accesses(function, store)[False, 0, "read"]["runs"] == expected
    pto, _, _ = _addressed_vec_tiles(final)
    (output,) = re.findall(rf"pto\.{opcode} .*?outs\((%\S+) :", pto)
    assert re.findall(r"pto.tstore ins\((%\S+) :", pto) == [output]


@pytest.mark.parametrize(
    ("op", "definition", "dtype", "changed"),
    [
        ("add", "pl.tile.add(a, a)", "FP32", "a"),
        ("add", "pl.tile.add(a, a)", "FP32", "c"),
        ("cast", "pl.tile.cast(a, pl.FP16)", "FP16", "c"),
    ],
)
def test_vec_instruction_needs_live_destination(
    ascend_backend, op: str, definition: str, dtype: str, changed: str
):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[4, 16], pl.{dtype}]]) -> pl.Tensor[[4, 16], pl.{dtype}]:
        a = pl.load(src, [0, 0], [4, 16])
        c = {definition}
        pl.tile.set_validshape({changed}, 2, 16)
        return pl.store(c, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (producer,) = sites[ir.get_op(f"tile.{op}").name]
    (store,) = sites[ir.get_op("tile.store").name]
    access = _accesses(function, producer)
    # The output controls the execution rectangle for all operands.
    # A changed source alone leaves the destination geometry intact.
    for index in range(2 if op == "add" else 1):
        assert access[False, index, "read"]["runs"] is None
    expected = None if changed == "c" else [(0, 1, 0, 256)]
    assert access[True, 0, "write"]["runs"] == expected
    assert _accesses(function, store)[False, 0, "read"]["runs"] == expected


@pytest.mark.parametrize("op", ["adds", "subs"])
def test_guarded_scalar_arithmetic_requires_live_source(ascend_backend, op: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tensor[[4, 16], pl.FP32]:
        a = pl.load(src, [0, 0], [4, 16])
        pl.tile.set_validshape(a, 2, 16)
        c = pl.tile.{op}(a, 1.0)
        return pl.store(c, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (producer,) = sites[ir.get_op(f"tile.{op}").name]
    (store,) = sites[ir.get_op("tile.store").name]
    access = _accesses(function, producer)
    # TADDS and TSUBS guard execution on matching live shapes. The
    # unmodified output still defines the subsequent store's rectangle.
    assert access[False, 0, "read"]["runs"] is None
    assert access[True, 0, "write"]["runs"] is None
    assert _accesses(function, store)[False, 0, "read"]["runs"] == [(0, 1, 0, 256)]


@pytest.mark.parametrize("changed", ["a", "c"])
def test_vec_copy_has_independent_validity(ascend_backend, changed: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[12, 16], pl.FP32]]) -> pl.Tensor[[12, 16], pl.FP32]:
        a = pl.load(src, [0, 0], [4, 16])
        c = a
        left = pl.tile.slice(a, [2, 8], [1, 8])
        right = pl.tile.slice(c, [2, 8], [1, 8])
        pl.tile.set_validshape({changed}, 2, 16)
        first = pl.store(a, [0, 0], out)
        second = pl.store(c, [4, 0], first)
        third = pl.store(left, [8, 0], second)
        return pl.store(right, [10, 0], third)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    stores = sites[ir.get_op("tile.store").name]
    reads = [_accesses(function, store)[False, 0, "read"] for store in stores]
    base = reads[0]["base"]
    assert base is not None
    for read in reads:
        assert read["base"] is not None and base.same_as(read["base"])
    # Both slices share a native origin, but each inherits the validity
    # key of the handle it was sliced from.
    whole = [(0, 1, 0, 256)]
    pitched = [(96, 2, 64, 32)]
    expected = [None, whole, None, pitched] if changed == "a" else [whole, None, pitched, None]
    assert [read["runs"] for read in reads] == expected

    pto, constants, tiles = _addressed_vec_tiles(final)
    a, c, left, right = re.findall(r"pto.tstore ins\((%\S+) :", pto)
    assert a != c and tiles[a] == tiles[c] and tiles[a][1:] == ("f32", 4, 16)
    assert re.findall(r"pto.tload .*?outs\((%\S+) :", pto) == [a]
    assert re.findall(r"(%\S+) = pto.subview (%\S+)\[", pto) == [(left, a), (right, c)]
    (update,) = re.findall(r"pto.set_validshape (%\S+), (%\S+), (%\S+) :", pto)
    target, rows, cols = update
    assert target == (a if changed == "a" else c)
    assert (constants[rows], constants[cols]) == (2, 16)


@pytest.mark.parametrize("changed", ["a", "c"])
def test_vec_parameter_copy_shares_one_handle(ascend_backend, changed: str):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec],
             out: pl.Out[pl.Tensor[[8, 16], pl.FP32]]) -> pl.Tensor[[8, 16], pl.FP32]:
        c = a
        pl.tile.set_validshape({changed}, 2, 16)
        first = pl.store(a, [0, 0], out)
        return pl.store(c, [4, 0], first)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    for store in sites[ir.get_op("tile.store").name]:
        assert _accesses(function, store)[False, 0, "read"]["runs"] is None
    pto, constants, _ = _addressed_vec_tiles(final)
    first, second = re.findall(r"pto.tstore ins\((%\S+) :", pto)
    assert re.findall(r"(%\S+) = pto.alloc_tile addr = ", pto) == [first]
    (update,) = re.findall(r"pto.set_validshape (%\S+), (%\S+), (%\S+) :", pto)
    target, rows, cols = update
    assert first == second == target
    assert (constants[rows], constants[cols]) == (2, 16)


def test_loop_add_on_vec_parameter_base_has_unknown_store(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, a: pl.Tile[[4, 16], pl.FP32, pl.Mem.Vec], out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]
        ) -> pl.Tensor[[4, 16], pl.FP32]:
            for i, (carry,) in pl.range(2, init_values=(a,)):
                result = pl.tile.add(carry, carry)
                out = pl.store(result, [0, 0], out)
                a = pl.yield_(result)
            return out

    # This checks only allocation facts. The native emitter currently
    # produces invalid PTO for this parameter-backed loop.
    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    (add,) = sites[ir.get_op("tile.add").name]
    (store,) = sites[ir.get_op("tile.store").name]
    assert add["result"] is not None and store["operation"].args[0].same_as(add["result"])
    param = function.params[0].type
    assert isinstance(param, ir.TileType) and param.memref is not None
    read = _accesses(function, store)[False, 0, "read"]
    assert read["base"] is not None and read["base"].same_as(param.memref.base_)
    assert read["runs"] is None


@pytest.mark.parametrize(
    ("ascend_backend", "enabled", "delegate"),
    [
        (BackendType.Ascend910, True, False),
        (BackendType.Ascend950, False, False),
        (BackendType.Ascend910, False, True),
    ],
    indirect=["ascend_backend"],
)
def test_vec_add_store_requires_addressed_native_tile_ir(ascend_backend, enabled: bool, delegate: bool):
    attr = 'pl.func_attr({"ptoas_plan_memory": True})' if delegate else ""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]) -> pl.Tensor[[4, 16], pl.FP32]:
        {attr}
        a = pl.load(src, [0, 0], [4, 16])
        c = pl.tile.add(a, a)
        return pl.store(c, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=enabled, selected=enabled)
    assert function.attrs.get("ptoas_plan_memory", False) == delegate
    (add,) = sites[ir.get_op("tile.add").name]
    access = _accesses(function, add, enable_buffer_ir=enabled)
    assert access[False, 0, "read"]["runs"] is None and access[True, 0, "write"]["runs"] is None
    (store,) = sites[ir.get_op("tile.store").name]
    assert _accesses(function, store, enable_buffer_ir=enabled)[False, 0, "read"]["runs"] is None


@pytest.mark.parametrize(
    ("producer", "definition", "shape", "out_type"),
    [
        ("cast", "pl.tile.cast(a, pl.INT16, mode='trunc')", [4, 16], "INT16"),
        ("reshape", "pl.tile.reshape(pl.tile.slice(a, [2, 8], [1, 8]), [1, 16])", [1, 16], "FP32"),
    ],
)
def test_unsupported_vec_descriptors_keep_store_unknown(
    ascend_backend, producer: str, definition: str, shape: list[int], out_type: str
):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[{shape}, pl.{out_type}]]) -> pl.Tensor[{shape}, pl.{out_type}]:
        a = pl.load(src, [0, 0], [4, 16])
        c = {definition}
        return pl.store(c, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (store,) = sites[ir.get_op("tile.store").name]
    (site,) = sites[ir.get_op(f"tile.{producer}").name]
    assert site["result"] is not None and store["operation"].args[0].same_as(site["result"])
    if producer == "cast":
        access = _accesses(function, site)
        assert access[False, 0, "read"]["runs"] is None and access[True, 0, "write"]["runs"] is None
    assert _accesses(function, store)[False, 0, "read"]["runs"] is None


@pytest.mark.parametrize("columns", [8, 24])
def test_cast_requires_whole_blocks_on_both_sides(ascend_backend, columns: int):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, {columns}], pl.FP16],
             out: pl.Out[pl.Tensor[[4, {columns}], pl.FP32]]) -> pl.Tensor[[4, {columns}], pl.FP32]:
        a = pl.load(src, [0, 0], [4, {columns}])
        c = pl.tile.cast(a, pl.FP32)
        return pl.store(c, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (cast,) = sites[ir.get_op("tile.cast").name]
    (store,) = sites[ir.get_op("tile.store").name]
    access = _accesses(function, cast)
    # The FP32 rows are aligned but the FP16 source has a half block.
    assert access[False, 0, "read"]["runs"] is None and access[True, 0, "write"]["runs"] is None
    assert _accesses(function, store)[False, 0, "read"]["runs"] == [(0, 1, 0, 16 * columns)]


def test_large_row_keeps_store_geometry_without_vector_proof(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, src: pl.Tensor[[2, 2048], pl.FP32], out: pl.Out[pl.Tensor[[2, 2048], pl.FP32]]
        ) -> pl.Tensor[[2, 2048], pl.FP32]:
            a = pl.load(src, [0, 0], [2, 2048])
            c = pl.tile.add(a, a)
            return pl.store(c, [0, 0], out)

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    (add,) = sites[ir.get_op("tile.add").name]
    (store,) = sites[ir.get_op("tile.store").name]
    access = _accesses(function, add)
    # 256 blocks exceed the vector proof's stride limit. DMA still
    # uses the independently established full destination descriptor.
    assert access[False, 0, "read"]["runs"] is None and access[True, 0, "write"]["runs"] is None
    assert _accesses(function, store)[False, 0, "read"]["runs"] == [(0, 1, 0, 16384)]


@pytest.mark.parametrize("columns", [0, 6, 8])
def test_store_requires_whole_blocks_or_proven_elision(ascend_backend, columns: int):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[4, 16], pl.FP32],
             out: pl.Out[pl.Tensor[[4, 8], pl.FP32]]) -> pl.Tensor[[4, 8], pl.FP32]:
        root = pl.load(src, [0, 0], [4, 16])
        view = pl.tile.slice(root, [4, 8], [0, 0], valid_shape=[4, {columns}])
        return pl.store(view, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (store,) = sites[ir.get_op("tile.store").name]
    access = _accesses(function, store)
    # Six FP32 values leave eight bytes of uncertain padding in each block.
    assert access[False, 0, "read"]["runs"] == {0: [], 6: None, 8: [(0, 4, 64, 32)]}[columns]
    assert access[False, 2, "write"]["runs"] == ([] if columns == 0 else None)
    if columns != 0:
        return

    # Change only the phase after capture. The production phase verifier
    # restricts legal pairs, while the query must also reject a phased control.
    class PhaseStore(ir.IRMutator):
        def visit_call(self, op: ir.Call) -> ir.Expr:
            if op.op.name == ir.get_op("tile.store").name:
                kwargs = {**op.kwargs, "st_phase": int(ir.STPhase.Final)}
                return ir.Call(op.op, op.args, kwargs, op.type, op.span)
            return super().visit_call(op)

    phased = PhaseStore().visit_function(function)
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        (store,) = [
            site
            for site in testing._collect_dsa_operation_sites(phased)
            if site["operation"].op.name == ir.get_op("tile.store").name
        ]
    access = _accesses(phased, store)
    assert access[False, 0, "read"]["runs"] is None
    assert access[False, 2, "write"]["runs"] is None


def test_runtime_gm_offset_preserves_local_geometry(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            src: pl.Tensor[[16, 32], pl.FP32],
            row: pl.Scalar[pl.INDEX],
            out: pl.Out[pl.Tensor[[8, 32], pl.FP32]],
        ) -> pl.Tensor[[8, 32], pl.FP32]:
            root = pl.load(src, [row, 0], [8, 32])
            value = pl.read(root, [3, 16])
            pl.tile.write(root, [0, 0], value)
            return pl.store(root, [0, 0], out)

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    (load,) = sites[ir.get_op("tile.load").name]
    (read,) = sites[ir.get_op("tile.read").name]
    (store,) = sites[ir.get_op("tile.store").name]
    assert _accesses(function, load)[True, 0, "write"]["runs"] == [(0, 1, 0, 1024)]
    assert _accesses(function, read)[False, 0, "read"]["runs"] == [(448, 1, 0, 4)]
    assert _accesses(function, store)[False, 0, "read"]["runs"] == [(0, 1, 0, 1024)]


def test_dynamic_dma_rejects_unresolved_expression(ascend_backend):
    program = pl.parse_program("""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[8, 16], pl.FP32], row: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[8, 16], pl.FP32]]) -> pl.Tensor[[8, 16], pl.FP32]:
        a = pl.load(src, [row + 1, 0], [4, 16])
        return pl.store(a, [row + 1, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (load,) = sites[ir.get_op("tile.load").name]
    (store,) = sites[ir.get_op("tile.store").name]
    assert _accesses(function, load)[True, 0, "write"]["runs"] is None
    assert _accesses(function, store)[False, 0, "read"]["runs"] is None


def test_late_alias_update_reaches_next_store_visit(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, src: pl.Tensor[[4, 16], pl.FP32], out: pl.InOut[pl.Tensor[[4, 16], pl.FP32]]
        ) -> pl.Tensor[[4, 16], pl.FP32]:
            root = pl.load(src, [0, 0], [4, 16])
            for i in pl.range(2):
                out = pl.store(root, [0, 0], out)
                alias = pl.tile.set_validshape(root, 4, 8)
                pl.tile.set_validshape(alias, 4, 6)
            return out

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    (store,) = sites[ir.get_op("tile.store").name]
    assert _accesses(function, store)[False, 0, "read"]["runs"] is None


def test_chained_validity_updates_require_local_dsa_descriptors(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, src: pl.Tensor[[4, 16], pl.FP32], out: pl.Out[pl.Tensor[[4, 16], pl.FP32]]
        ) -> pl.Tensor[[4, 16], pl.FP32]:
            a = pl.load(src, [0, 0], [4, 16])
            b = pl.load(src, [0, 0], [4, 16])
            c = pl.tile.set_validshape(a, 2, 16)
            pl.tile.set_validshape(c, 1, 16)
            return pl.store(b, [0, 0], out)

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    (store,) = sites[ir.get_op("tile.store").name]
    first, second = sites[ir.get_op("tile.set_validshape").name]
    assert first["result"] is not None and second["operation"].args[0].same_as(first["result"])
    # Only DSA-RP can follow the tied descriptor and spare the unrelated load.
    for planner, expected in (
        (passes.MemoryPlanner.DSA_RP, [(0, 1, 0, 256)]),
        (passes.MemoryPlanner.PYPTO, None),
    ):
        read = _accesses(function, store, memory_planner=planner)[False, 0, "read"]
        assert read["runs"] == expected


def test_shared_storage_keeps_independent_descriptors(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self, src: pl.Tensor[[4, 16], pl.FP32], out: pl.InOut[pl.Tensor[[4, 16], pl.FP32]]
        ) -> pl.Tensor[[4, 16], pl.FP32]:
            x: pl.Tile[[4, 16], pl.FP32, pl.MemRef("shared"), pl.Mem.Vec] = pl.load(src, [0, 0], [4, 16])
            narrowed = pl.tile.set_validshape(x, 4, 6)
            first = pl.store(narrowed, [0, 0], out)
            y: pl.Tile[[4, 16], pl.FP32, pl.MemRef("shared"), pl.Mem.Vec] = pl.load(src, [0, 0], [4, 16])
            return pl.store(y, [0, 0], first)

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    first, second = sites[ir.get_op("tile.store").name]
    a = _accesses(function, first)[False, 0, "read"]
    b = _accesses(function, second)[False, 0, "read"]
    assert a["base"] is not None and b["base"] is not None and a["base"].same_as(b["base"])
    assert a["runs"] is None
    assert b["runs"] == [(0, 1, 0, 256)]


@pytest.mark.parametrize(
    ("ascend_backend", "enabled", "width", "mutated"),
    [
        (BackendType.Ascend910, False, "64", False),
        (BackendType.Ascend910, False, "80", False),
        (BackendType.Ascend910, False, "width", False),
        (BackendType.Ascend910, False, "80", True),
        (BackendType.Ascend910, True, "80", False),
        (BackendType.Ascend950, False, "80", False),
    ],
    indirect=["ascend_backend"],
)
def test_row_sum_scratch_depends_on_live_width(
    ascend_backend: BackendType, enabled: bool, width: str, mutated: bool
):
    update = "pl.tile.set_validshape(prior, 2, 64)" if mutated else ""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[2, 80], pl.FP32], width: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[2, 1], pl.FP32]]) -> pl.Tensor[[2, 1], pl.FP32]:
        prior = pl.load(x, [0, 0], [2, 80], valid_shape=[2, {width}], target_memory=pl.Mem.Vec)
        tmp = pl.tile.create([2, 80], pl.FP32, target_memory=pl.Mem.Vec)
        {update}
        result = pl.row_sum(prior, tmp)
        return pl.store(result, [0, 0], out)
""")
    # A direct store of the column result stays on Tile even when Buffer IR is enabled.
    function, sites, _ = _at_allocation(program, enable_buffer_ir=enabled, selected=False)
    (total,) = sites[ir.get_op("tile.row_sum").name]
    slots = _slots(total)
    assert slots[False, 0]["read"] == "always"
    assert slots[False, 1]["role"] == "workspace"
    access = _accesses(function, total, enable_buffer_ir=enabled)
    # The 2-element result does not occupy a complete 32-byte block.
    assert access[True, 0, "write"]["runs"] is None
    incoming = access[False, 1, "read"]["runs"]
    writes = access[False, 1, "write"]["runs"]
    if ascend_backend == BackendType.Ascend950 or width == "width" or mutated:
        assert access[False, 0, "read"]["runs"] is None
        assert incoming is None and writes is None
    else:
        assert access[False, 0, "read"]["runs"] == ([(0, 2, 320, 256)] if width == "64" else [(0, 1, 0, 640)])
        assert slots[False, 1]["read"] == slots[False, 1]["write"] == "unknown"
        assert incoming == []
        assert writes == ([] if width == "64" else [(0, 2, 320, 256)])


@pytest.mark.parametrize("op", ["row_sum", "row_max", "row_min"])
@pytest.mark.parametrize(
    ("dtype", "rows", "cols", "sum_segments"),
    [
        ("FP32", 8, 56, 0),
        ("FP32", 8, 64, 0),
        ("FP32", 8, 72, 1),
        ("FP32", 8, 128, 1),
        ("FP32", 8, 192, 1),
        ("FP32", 8, 320, 2),
        ("FP32", 8, 384, 3),
        ("FP32", 4, 512, 4),
        ("FP32", 8, 512, 4),
        ("FP16", 16, 128, 0),
        ("FP16", 16, 144, 1),
        ("FP16", 16, 512, 2),
    ],
)
def test_native_row_reduction_footprints(
    ascend_backend, op: str, dtype: str, rows: int, cols: int, sum_segments: int
):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, dst: pl.Out[pl.Tensor[[{rows}, 1], pl.{dtype}]]) -> pl.Tensor[[{rows}, 1], pl.{dtype}]:
        source = pl.tile.full([{rows}, {cols}], pl.{dtype}, 1.0)
        tmp = pl.tile.create([{rows}, {cols}], pl.{dtype}, target_memory=pl.Mem.Vec)
        result = pl.tile.{op}(source, tmp)
        return pl.store(result, [0, 0], dst)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    (reduction,) = sites[ir.get_op(f"tile.{op}").name]
    access = _accesses(function, reduction)
    item_bytes = 4 if dtype == "FP32" else 2
    pitch = cols * item_bytes
    assert access[False, 0, "read"]["runs"] == [(0, 1, 0, rows * pitch)]
    assert access[False, 1, "read"]["runs"] == []
    # Max/min use one 256-byte segment in either traversal. Sum initializes
    # one segment per pair of complete repeats, then folds the odd repeat.
    segments = sum_segments if op == "row_sum" else min(sum_segments, 1)
    assert access[False, 1, "write"]["runs"] == ([(0, rows, pitch, segments * 256)] if segments else [])
    output_bytes = rows * item_bytes
    assert access[True, 0, "write"]["runs"] == ([(0, 1, 0, output_bytes)] if output_bytes % 32 == 0 else None)
    scratch = _slots(reduction)[False, 1]
    assert scratch["read"] == scratch["write"] == ("never" if pitch <= 256 else "unknown")
    pto, constants, tiles = _addressed_vec_tiles(final)
    opcode = op.replace("_", "")
    (instruction,) = [line for line in pto.splitlines() if f"pto.t{opcode} " in line]
    (source, workspace) = re.findall(r"ins\((%\S+), (%\S+) :", instruction)[0]
    (output,) = re.findall(r"outs\((%\S+) :", instruction)
    assert re.findall(r"pto.tstore ins\((%\S+) :", pto) == [output]
    assert f"rows={rows}, cols=1" in instruction and "blayout=col_major, slayout=none_box" in instruction
    (addr,) = re.findall(rf"{output} = pto.alloc_tile addr = (%\S+)", pto)
    assert tiles[source][2:] == tiles[workspace][2:] == (rows, cols)
    assert len({tiles[source][0], tiles[workspace][0], constants[addr]}) == 3


@pytest.mark.parametrize(
    ("op", "rows", "cols"),
    [
        ("row_max", 64, 128),
        ("row_min", 32, 256),
        ("row_sum", 16, 512),
        ("row_max", 8, 1024),
        ("row_min", 255, 80),
        ("row_sum", 8, 2048),
    ],
)
def test_row_reduction_rejects_unproved_geometry(ascend_backend, op: str, rows: int, cols: int):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[{rows}, {cols}], pl.FP32],
             dst: pl.Out[pl.Tensor[[{rows}, 1], pl.FP32]]) -> pl.Tensor[[{rows}, 1], pl.FP32]:
        a = pl.load(src, [0, 0], [{rows}, {cols}])
        tmp = pl.tile.create([{rows}, {cols}], pl.FP32, target_memory=pl.Mem.Vec)
        result = pl.tile.{op}(a, tmp)
        return pl.store(result, [0, 0], dst)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (reduction,) = sites[ir.get_op(f"tile.{op}").name]
    access = _accesses(function, reduction)
    # Specialized layouts and unsupported repeat or stride fields cannot
    # inherit the generic pitched scratch proof.
    assert access[False, 1, "read"]["runs"] is None and access[False, 1, "write"]["runs"] is None
    assert access[False, 0, "read"]["runs"] is None and access[True, 0, "write"]["runs"] is None


@pytest.mark.parametrize("mode", ["shared", "mutated_source", "mutated_scratch"])
def test_row_reduction_requires_independent_live_handles(ascend_backend, mode: str):
    scratch = "a" if mode == "shared" else "tmp"
    update = {
        "shared": "",
        "mutated_source": "pl.tile.set_validshape(a, 4, 80)",
        "mutated_scratch": "pl.tile.set_validshape(tmp, 4, 80)",
    }[mode]
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[8, 80], pl.FP32],
             dst: pl.Out[pl.Tensor[[8, 1], pl.FP32]]) -> pl.Tensor[[8, 1], pl.FP32]:
        a = pl.load(src, [0, 0], [8, 80])
        tmp = pl.tile.create([8, 80], pl.FP32, target_memory=pl.Mem.Vec)
        {update}
        result = pl.tile.row_min(a, {scratch})
        return pl.store(result, [0, 0], dst)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (reduction,) = sites[ir.get_op("tile.row_min").name]
    access = _accesses(function, reduction)
    assert access[False, 1, "read"]["runs"] is None and access[False, 1, "write"]["runs"] is None
    assert access[False, 0, "read"]["runs"] is None and access[True, 0, "write"]["runs"] is None


@pytest.mark.parametrize("producer", ["add", "copy", "workspace_copy"])
def test_vec_descriptor_does_not_certify_scalar_or_scratch_accesses(ascend_backend, producer: str):
    source = "pl.tile.add(a, a)" if producer == "add" else "a"
    operands = "a, workspace" if producer == "workspace_copy" else "c, tmp"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, src: pl.Tensor[[2, 80], pl.FP32],
             out: pl.Out[pl.Tensor[[2, 80], pl.FP32]]) -> pl.Tensor[[2, 80], pl.FP32]:
        a = pl.load(src, [0, 0], [2, 80])
        c = {source}
        tmp = pl.tile.create([2, 80], pl.FP32, target_memory=pl.Mem.Vec)
        workspace = tmp
        value = pl.read(c, [0, 0])
        total = pl.tile.row_sum({operands})
        return pl.store(c, [0, 0], out)
""")
    function, sites, _ = _at_allocation(program, enable_buffer_ir=False)
    (store,) = sites[ir.get_op("tile.store").name]
    (read,) = sites[ir.get_op("tile.read").name]
    (total,) = sites[ir.get_op("tile.row_sum").name]
    assert _accesses(function, store)[False, 0, "read"]["runs"] == [(0, 1, 0, 640)]
    assert _accesses(function, read)[False, 0, "read"]["runs"] is None
    scratch = _accesses(function, total)
    assert scratch[False, 1, "read"]["runs"] is None and scratch[False, 1, "write"]["runs"] is None
    assert scratch[False, 0, "read"]["runs"] is None


def test_selected_buffer_row_sum_keeps_declared_workspace_effects(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self, src: pl.Tensor[[16, 80], pl.FP32], out: pl.Out[pl.Tensor[[16, 80], pl.FP32]]
        ) -> pl.Tensor[[16, 80], pl.FP32]:
            prior = pl.load(src, [0, 0], [16, 80])
            tmp = pl.create_tile([16, 80], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            total = pl.row_sum(prior, tmp)
            scaled = pl.row_expand_div(prior, total)
            return pl.store(scaled, [0, 0], out)

    function, sites, _ = _at_allocation(Before, enable_buffer_ir=True, selected=True)
    (total,) = sites[ir.get_op("tile.row_sum").name]
    scratch = _slots(total)[False, 1]
    assert scratch["read"] == "never" and scratch["write"] == "always"
    access = _accesses(function, total, enable_buffer_ir=True)
    assert access[False, 1, "read"]["runs"] == []
    assert access[False, 1, "write"]["runs"] is None
    assert access[False, 0, "read"]["runs"] is None and access[True, 0, "write"]["runs"] is None


@pytest.mark.parametrize("dependent", [False, True])
def test_scalar_read_preserves_refill_index_lineage(ascend_backend, dependent: bool):
    # The index depends on either the cast result or an unrelated tile.
    # This records SSA provenance without claiming a completion order.
    source = "b" if dependent else "other"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, x: pl.Tensor[[7, 48], pl.BF16], y: pl.Tensor[[8, 48], pl.BF16],
             out: pl.Out[pl.Tensor[[7, 48], pl.FP32]]) -> pl.Tensor[[7, 48], pl.FP32]:
        other = pl.load(y, [0, 0], [7, 48], target_memory=pl.Mem.Vec)
        a = pl.load(x, [0, 0], [7, 48], target_memory=pl.Mem.Vec)
        b = pl.tile.cast(a, target_type=pl.FP32)
        v = pl.tile.read({source}, [0, 0])
        idx = pl.cast(v > 0.0, pl.INDEX)
        c = pl.load(y, [idx, 0], [7, 48], target_memory=pl.Mem.Vec)
        d = pl.tile.cast(c, target_type=pl.FP32)
        return pl.store(pl.add(b, d), [0, 0], out)
""")
    function, sites, _ = _at_allocation(program)
    (read,) = sites[ir.get_op("tile.read").name]
    cast = sites[ir.get_op("tile.cast").name][0]
    refill = sites[ir.get_op("tile.load").name][-1]
    assert cast["result"] is not None
    assert read["operation"].args[0].same_as(cast["result"]) is dependent
    assert _slots(read)[False, 0]["read"] == "always"
    offsets = refill["operation"].args[1]
    assert isinstance(offsets, ir.MakeTuple)
    index = offsets.elements[0]
    definition = next(
        stmt.value
        for stmt in ir.flatten_to_stmts(function.body)
        if isinstance(stmt, ir.AssignStmt) and stmt.var.same_as(index)
    )
    assert isinstance(definition, ir.Cast) and isinstance(definition.operand, ir.Gt)
    # The unrelated source is BF16. Its scalar comparison widens the
    # read to FP32 before comparing it with the literal.
    operand = definition.operand.left
    if isinstance(operand, ir.Cast):
        operand = operand.operand
    assert read["result"] is not None and operand.same_as(read["result"])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_exact_scalar_access_pipes(ascend_backend: BackendType):
    span = ir.Span.unknown()
    x = ir.Var("x", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Vec), span)
    value = ir.Var("value", ir.ScalarType(DataType.FP32), span)
    assert testing.try_infer_pipe(tile.read(x, [0, 0])) == int(ir.PipeType.S)
    assert testing.try_infer_pipe(tile.write(x, [0, 1], value)) == int(ir.PipeType.S)
    assert testing.try_infer_pipe(tile.add(x, x)) == int(ir.PipeType.V)

    # A tuple variable passes type deduction but the native emitter needs
    # MakeTuple. The generic Vec result rule would incorrectly return V.
    indices = ir.Var("indices", ir.TupleType([ir.ScalarType(DataType.INDEX)] * 2), span)
    write = ir.create_op_call("tile.write", [x, indices, value], span)
    assert testing.try_infer_pipe(write) is None


def test_unsupported_scalar_forms_remain_unknown(ascend_backend):
    span = ir.Span.unknown()
    mat = ir.Var("mat", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Mat), span)
    x = ir.Var("x", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Vec), span)
    value = ir.Var("value", ir.ScalarType(DataType.FP32), span)
    assert testing.try_infer_pipe(tile.read(mat, [0, 0])) is None
    assert testing.try_infer_pipe(tile.write(mat, [0, 1], value)) is None
    call = tile.write(x, [0, 1], value)
    body = ir.SeqStmts([ir.EvalStmt(tile.read(mat, [0, 0]), span), ir.EvalStmt(call, span)], span)
    function = ir.Function("main", [mat, x, value], [], body, span, type=ir.FunctionType.AIV)
    with passes.PassContext([], enable_buffer_ir=False):
        unsupported, _ = testing._collect_dsa_operation_sites(function)
    with passes.PassContext([], enable_buffer_ir=True):
        _, unproven = testing._collect_dsa_operation_sites(function)
    for site in (unsupported, unproven):
        assert site["may_have_unlisted_effects"] and site["ordering"] == "unknown"
        assert site["aliases"] == {}
        assert _slots(site)[False, 0]["read"] == _slots(site)[False, 0]["write"] == "unknown"


@pytest.mark.parametrize(
    ("ascend_backend", "dtype", "scratch_cols", "enabled", "scratch_write"),
    [
        (BackendType.Ascend910, "FP16", 32, True, "always"),
        (BackendType.Ascend910, "FP32", 32, True, "always"),
        (BackendType.Ascend910, "FP16", 32, False, "always"),
        (BackendType.Ascend910, "FP32", 32, False, "never"),
        (BackendType.Ascend910, "FP32", 64, False, "unknown"),
        (BackendType.Ascend910, "FP32", 64, True, "unknown"),
        (BackendType.Ascend950, "FP16", 32, True, "never"),
        (BackendType.Ascend950, "FP16", 32, False, "never"),
    ],
    indirect=["ascend_backend"],
)
def test_buffer_gather_effects(
    ascend_backend: BackendType, dtype: str, scratch_cols: int, enabled: bool, scratch_write: str
):
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 64], pl.{dtype}], idx: pl.Tensor[[4, 32], pl.INT32],
             out: pl.Out[pl.Tensor[[4, 32], pl.{dtype}]]) -> pl.Tensor[[4, 32], pl.{dtype}]:
        source = pl.load(a, [0, 0], [8, 64])
        indices = pl.load(idx, [0, 0], [4, 32])
        scratch = pl.create_tile([4, {scratch_cols}], dtype=pl.INT32)
        gathered = pl.tile.gather(source, indices, scratch)
        return pl.store(gathered, [0, 0], out)
""")
    selected = enabled and scratch_cols == 32 and ascend_backend == BackendType.Ascend910
    function, sites, final = _at_allocation(program, enable_buffer_ir=enabled, selected=selected)
    (gather,) = sites[ir.get_op("tile.gather").name]
    slots = _slots(gather)
    scratch = slots[False, 2]
    assert (scratch["role"], scratch["read"]) == ("workspace", "never")
    assert scratch["write"] == scratch_write
    assert not gather["may_have_unlisted_effects"] and gather["ordering"] == "none"
    for index in (0, 1):
        arg = slots[False, index]
        assert (arg["role"], arg["read"], arg["write"]) == ("payload", "always", "never")
    assert slots[True, 0]["write"] == "always"

    access = _accesses(function, gather, enable_buffer_ir=enabled)
    assert access[False, 0, "read"]["runs"] is None
    assert access[False, 2, "read"]["runs"] == []
    native = not enabled and ascend_backend == BackendType.Ascend910 and scratch_cols == 32
    indices = [(0, 1, 0, 512)] if native else None
    result = [(0, 1, 0, 256 if dtype == "FP16" else 512)] if native else None
    assert access[False, 1, "read"]["runs"] == indices
    assert access[False, 2, "write"]["runs"] == ([] if scratch_write == "never" else indices)
    assert access[True, 0, "write"]["runs"] == result
    (store,) = sites[ir.get_op("tile.store").name]
    assert _accesses(function, store, enable_buffer_ir=enabled)[False, 0, "read"]["runs"] == result
    if native:
        pto, _, tiles = _addressed_vec_tiles(final)
        ((table, idx, tmp, dst),) = re.findall(
            r"pto.tgather ins\((%\S+), (%\S+), (%\S+) : .*?outs\((%\S+) :", pto
        )
        assert tiles[table][2:] == (8, 64)
        assert tiles[idx][1:] == tiles[tmp][1:] == ("i32", 4, 32)
        assert tiles[dst][2:] == (4, 32)
        assert len({tiles[handle][0] for handle in (table, idx, tmp, dst)}) == 4
        assert re.findall(r"pto.tstore ins\((%\S+) :", pto) == [dst]


@pytest.mark.parametrize("base", ["zero", "loaded", "reused", "loop"])
def test_buffer_scatter_requires_exclusive_zero_base(ascend_backend, base: str):
    init = "pl.load(a, [0, 0], [8, 64])" if base == "loaded" else "pl.tile.full([8, 64], pl.FP32, 0.0)"
    body = """
        scattered = pl.tile.scatter(dst, source, indices)
        return pl.store(scattered, [0, 0], out)
"""
    if base == "loop":
        body = """
        for i in pl.range(2):
            scattered = pl.tile.scatter(dst, source, indices)
            out = pl.store(scattered, [0, 0], out)
        return out
"""
    reuse = "out = pl.store(dst, [8, 0], out)" if base == "reused" else ""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 64], pl.FP32], values: pl.Tensor[[4, 32], pl.FP32],
             idx: pl.Tensor[[4, 32], pl.INT32], out: pl.InOut[pl.Tensor[[16, 64], pl.FP32]]
             ) -> pl.Tensor[[16, 64], pl.FP32]:
        source = pl.load(values, [0, 0], [4, 32])
        indices = pl.load(idx, [0, 0], [4, 32])
        dst = {init}
        {reuse}
{body}
""")
    _, sites, _ = _at_allocation(program, selected=base == "zero")
    (scatter,) = sites[ir.get_op("tile.scatter").name]
    slots = _slots(scatter)
    assert scatter["aliases"] == {0: 0}
    assert slots[True, 0]["write"] == "never"
    dst = slots[False, 0]
    assert not scatter["may_have_unlisted_effects"] and scatter["ordering"] == "none"
    assert (dst["role"], dst["write"]) == ("payload", "always")
    assert dst["read"] == ("never" if base == "zero" else "unknown")
    for index in (1, 2):
        assert (slots[False, index]["read"], slots[False, index]["write"]) == ("always", "never")


def test_buffer_scope_alone_cannot_prove_scatter_base(ascend_backend):
    span = ir.Span.unknown()
    dst = ir.Var("dst", ir.TileType([8, 64], DataType.FP32, memory_space=ir.MemorySpace.Vec), span)
    src = ir.Var("src", ir.TileType([4, 32], DataType.FP32, memory_space=ir.MemorySpace.Vec), span)
    idx = ir.Var("idx", ir.TileType([4, 32], DataType.INT32, memory_space=ir.MemorySpace.Vec), span)
    call = tile.scatter(dst, src, idx)
    result = ir.Var("result", call.type, span)
    function = ir.Function(
        "main", [dst, src, idx], [], ir.AssignStmt(result, call, span), span, type=ir.FunctionType.AIV
    )
    with passes.PassContext([], enable_buffer_ir=True):
        (scatter,) = testing._collect_dsa_operation_sites(function)
    assert scatter["aliases"] == {0: 0}
    assert _slots(scatter)[False, 0]["read"] == "unknown"


@pytest.mark.parametrize("unused", ["", "counts"])
def test_buffer_gather_compare_ordered_outputs(ascend_backend, unused: str):
    store = "" if unused else "pl.store(counts, [0, 0], count_out)"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.InCore)
    def main(self, a: pl.Tensor[[8, 128], pl.FP32],
             index_out: pl.Out[pl.Tensor[[8, 128], pl.INT32]],
             count_out: pl.Out[pl.Tensor[[1, 8], pl.INT32]]):
        source = pl.load(a, [0, 0], [8, 128])
        scratch = pl.create_tile([1, 8192], dtype=pl.UINT8)
        indices, counts = pl.tile.gather_compare(source, pl.const(1.0, pl.FP32), scratch,
                                                cmp_mode="gt", out_cols=128, offset=7)
        pl.store(indices, [0, 0], index_out)
        {store}
""")
    _, sites, final = _at_allocation(program, selected=True)
    (compare,) = sites[ir.get_op("tile.gather_compare").name]
    slots = _slots(compare)
    assert set(slots) == {(False, 0), (False, 2), (True, 0), (True, 1)}
    assert slots[False, 0]["read"] == "always"
    scratch = slots[False, 2]
    assert (scratch["role"], scratch["read"], scratch["write"]) == ("workspace", "never", "always")
    assert all(slots[True, i]["write"] == "always" for i in (0, 1))
    indices, counts = (compare["result_bindings"][i] for i in (0, 1))
    assert indices is not None and counts is not None and not indices.same_as(counts)

    # The physical mask view and full workspace are one logical scratch slot.
    (physical,) = (
        stmt.expr
        for stmt in ir.flatten_to_stmts(final.body)
        if isinstance(stmt, ir.EvalStmt)
        and isinstance(stmt.expr, ir.Call)
        and stmt.expr.op.name == ir.get_op("buffer.gather_compare").name
    )
    _, threshold, mask, backing, index_dst, count_dst = physical.args
    assert isinstance(threshold, ir.ConstFloat) and threshold.value == 1.0
    assert physical.kwargs["offset"] == 7
    assert isinstance(mask.type, ir.BufferType) and list(mask.type.shape) == [8, 32]
    assert isinstance(backing.type, ir.BufferType) and list(backing.type.shape) == [1, 8192]
    assert isinstance(index_dst.type, ir.BufferType) and list(index_dst.type.shape) == [8, 128]
    assert isinstance(count_dst.type, ir.BufferType) and list(count_dst.type.shape) == [1, 8]


@pytest.mark.parametrize("mutated", [None, "row", "result"])
def test_native_column_broadcast(ascend_backend, mutated: str | None):
    update = f"pl.tile.set_validshape({mutated}, 1, 4)" if mutated else ""
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[8, 8], pl.FP32], b: pl.Tensor[[1, 8], pl.FP32],
             out: pl.Out[pl.Tensor[[8, 8], pl.FP32]]) -> pl.Tensor[[8, 8], pl.FP32]:
        target = pl.load(a, [0, 0], [8, 8])
        row = pl.load(b, [0, 0], [1, 8])
        result = pl.tile.col_expand(target, row)
        {update}
        return pl.store(result, [0, 0], out)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    (expand,) = sites[ir.get_op("tile.col_expand").name]
    access = _accesses(function, expand)
    assert _slots(expand)[False, 0]["role"] == "descriptor"
    assert access[False, 0, "read"]["runs"] == access[False, 0, "write"]["runs"] == []
    assert access[False, 1, "read"]["runs"] == (None if mutated else [(0, 1, 0, 32)])
    assert access[True, 0, "write"]["runs"] == (None if mutated else [(0, 1, 0, 256)])
    if not mutated:
        (store,) = sites[ir.get_op("tile.store").name]
        assert _accesses(function, store)[False, 0, "read"]["runs"] == [(0, 1, 0, 256)]
        pto, _, tiles = _addressed_vec_tiles(final)
        ((row, dst),) = re.findall(r"pto.tcolexpand ins\((%\S+) : .*?outs\((%\S+) :", pto)
        assert tiles[row][2:] == (1, 8) and tiles[dst][2:] == (8, 8)
        assert re.findall(r"pto.tstore ins\((%\S+) :", pto) == [dst]
        assert (
            _accesses(function, expand, memory_planner=passes.MemoryPlanner.PYPTO)[True, 0, "write"]["runs"]
            is None
        )


@pytest.mark.parametrize(
    ("pattern", "rows", "cols", "view", "known"),
    [
        ("P0101", 4, 32, "root", True),
        ("P1010", 1, 32, "pl.tile.slice(root, [1, 64], [0, 64])", True),
        ("P1111", 1, 64, "root", True),
        ("P0001", 1, 16, "root", True),
        ("P1010", 1, 32, "pl.tile.slice(root, [1, 64], [0, 4])", False),
        ("P0101", 1, 32, "pl.tile.slice(root, [1, 64], [0, 0], valid_shape=[1, 32])", False),
    ],
)
def test_native_mask_gather_result(
    ascend_backend, pattern: str, rows: int, cols: int, view: str, known: bool
):
    width = 64 if view == "root" else 128
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, a: pl.Tensor[[{rows}, {width}], pl.FP32],
             out: pl.Out[pl.Tensor[[{rows}, {cols}], pl.INT32]]) -> pl.Tensor[[{rows}, {cols}], pl.INT32]:
        root = pl.load(a, [0, 0], [{rows}, {width}])
        source = {view}
        result = pl.tile.gather_mask(source, pl.tile.MaskPattern.{pattern}, output_dtype=pl.INT32)
        return pl.store(result, [0, 0], out)
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    (gather,) = sites[ir.get_op("tile.gather_mask").name]
    (store,) = sites[ir.get_op("tile.store").name]
    access = _accesses(function, gather)
    # VREDUCEv2 compaction does not prove which source bytes are fetched.
    assert access[False, 0, "read"]["runs"] is None
    expected = [(0, 1, 0, rows * cols * 4)] if known else None
    assert access[True, 0, "write"]["runs"] == expected
    assert _accesses(function, store)[False, 0, "read"]["runs"] == expected
    if known:
        pto, _, tiles = _addressed_vec_tiles(final)
        ((source, dst),) = re.findall(r'pto.tgather ins\((%\S+), .*?"row"\) outs\((%\S+) :', pto)
        assert f"#pto.mask_pattern<{pattern}>" in pto
        assert tiles[dst][1:] == ("i32", rows, cols)
        assert re.findall(r"pto.tstore ins\((%\S+) :", pto) == [dst]
        if view != "root":
            assert f"{source} = pto.subview" in pto


@pytest.mark.parametrize(
    ("rows", "cols", "mutation", "keep_source", "store_proved"),
    [
        ("4", 8, "", False, True),
        ("3", 8, "", False, True),
        ("3", 8, "", True, True),
        ("0", 8, "", False, False),
        ("4", 4, "", False, False),
        ("n", 8, "", False, False),
        ("4", 8, "pl.tile.set_validshape(a, 2, 8)", False, True),
        ("4", 8, "pl.tile.set_validshape(result, 2, 8)", False, False),
    ],
)
def test_native_fillpad_physical_access(
    ascend_backend, rows: str, cols: int, mutation: str, keep_source: bool, store_proved: bool
):
    out_rows = 8 if keep_source else 4
    tail = "return pl.store(a, [4, 0], written)" if keep_source else "return written"
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIV)
    def main(self, x: pl.Tensor[[4, 8], pl.FP32], n: pl.Scalar[pl.INDEX],
             out: pl.Out[pl.Tensor[[{out_rows}, 8], pl.FP32]]) -> pl.Tensor[[{out_rows}, 8], pl.FP32]:
        a = pl.load(x, [0, 0], [4, 8], valid_shape=[{rows}, {cols}])
        result = pl.tile.fillpad(a, pad_value=pl.PadValue.min)
        {mutation}
        written = pl.store(result, [0, 0], out)
        {tail}
""")
    function, sites, final = _at_allocation(program, enable_buffer_ir=False)
    (pad,) = sites[ir.get_op("tile.fillpad").name]
    store = sites[ir.get_op("tile.store").name][0]
    assert pad["may_have_unlisted_effects"] and pad["ordering"] == "unknown"
    assert all(s["read"] == s["write"] == "unknown" for s in pad["slots"])
    access = _accesses(function, pad)
    # PTOAS selects the in-place variant after placement. The result
    # descriptor independently establishes the ordinary store rectangle.
    assert all(record["runs"] is None for record in access.values())
    store_read = _accesses(function, store)[False, 0, "read"]["runs"]
    assert store_read == ([(0, 1, 0, 128)] if store_proved else None)
    if store_proved and not mutation:
        pto = codegen.PTOCodegen().generate(
            ir.Program([final], final.name, final.span), emit_source_loc=False
        )
        ((source, src_type, dst, dst_type),) = re.findall(
            r"pto.tfillpad ins\((%\S+) : (!pto.tile_buf<[^>]+>)\) outs\((%\S+) : (!pto.tile_buf<[^>]+>)\)",
            pto,
        )
        assert source != dst
        assert re.findall(r"pto.tstore ins\((%\S+) :", pto) == ([dst, source] if keep_source else [dst])
        constants = {name: int(value) for name, value in re.findall(r"(%\S+) = arith.constant (\d+) :", pto)}
        addresses = []
        for handle, annotation, valid_rows, pad_value in (
            (source, src_type, int(rows), ir.PadValue.null),
            (dst, dst_type, 4, ir.PadValue.min),
        ):
            ((addr, valid_row, valid_col, alloc_type),) = re.findall(
                rf"{handle} = pto.alloc_tile addr = (%\S+) valid_row = (%\S+) valid_col = (%\S+) : (.+)", pto
            )
            addresses.append(constants[addr])
            assert alloc_type == annotation and "rows=4, cols=8" in annotation
            assert f"pad={pad_value.value}" in annotation
            assert (constants[valid_row], constants[valid_col]) == (valid_rows, 8)
        assert (addresses[0] != addresses[1]) == keep_source


def test_native_masked_gather_and_scatter(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self, a: pl.Tensor[[8, 64], pl.FP32], out: pl.Out[pl.Tensor[[8, 64], pl.FP32]]
        ) -> pl.Tensor[[8, 64], pl.FP32]:
            src = pl.load(a, [0, 0], [8, 64])
            compact = pl.tile.gather_mask(src, mask_pattern=pl.tile.MaskPattern.P0101)
            expanded = pl.tile.scatter_mask(src, compact, mask_pattern=pl.tile.MaskPattern.P0101)
            return pl.store(expanded, [0, 0], out)

    _, sites, _ = _at_allocation(Before)
    (gather,) = sites[ir.get_op("tile.gather_mask").name]
    (scatter,) = sites[ir.get_op("tile.scatter_mask").name]
    for site in (gather, scatter):
        assert site["operation"].kwargs["mask_pattern"] == 1
        assert not site["may_have_unlisted_effects"]
    assert _slots(gather)[False, 0]["read"] == _slots(gather)[True, 0]["write"] == "always"
    assert scatter["aliases"] == {0: 0}
    slots = _slots(scatter)
    assert slots[False, 0]["read"] == "unknown" and slots[False, 0]["write"] == "always"
    assert slots[False, 1]["read"] == "always" and slots[True, 0]["write"] == "never"


def test_native_row_block_gather_and_gm_scatter(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[16, 64], pl.FP32],
            row: pl.Scalar[pl.INDEX],
            offsets: pl.Tensor[[8, 8], pl.UINT32],
            idx: pl.Tensor[[8, 64], pl.INT32],
            out: pl.InOut[pl.Tensor[[8, 64], pl.FP32]],
        ) -> pl.Tensor[[8, 64], pl.FP32]:
            dst = pl.create_tile([8, 64], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            loaded = pl.tile.gather_row(dst, a, [0, 0], [row, 0], [8, 64])
            blocks = pl.load(offsets, [0, 0], [8, 8])
            values = pl.tile.gatherb(loaded, blocks)
            indices = pl.load(idx, [0, 0], [8, 64])
            return pl.tile.mscatter(values, indices, out)

    function, sites, _ = _at_allocation(Before)
    (load,) = sites[ir.get_op("tile.gather_row").name]
    (gather,) = sites[ir.get_op("tile.gatherb").name]
    (scatter,) = sites[ir.get_op("tile.mscatter").name]
    assert load["aliases"] == {0: 0}
    offset = load["operation"].args[3]
    assert isinstance(offset, ir.MakeTuple) and offset.elements[0].same_as(function.params[1])
    dst = _slots(load)[False, 0]
    assert (dst["read"], dst["write"]) == ("unknown", "always")
    assert _slots(load)[False, 1]["read"] == "always" and _slots(load)[True, 0]["write"] == "never"
    for site in (gather, scatter):
        assert _slots(site)[False, 0]["read"] == _slots(site)[False, 1]["read"] == "always"
    assert _slots(gather)[True, 0]["write"] == "always"
    assert scatter["aliases"] == {0: 2}
    gm = _slots(scatter)[False, 2]
    assert (gm["read"], gm["write"]) == ("never", "always")
    assert _slots(scatter)[True, 0]["write"] == "never"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_mx_products_consume_bound_scales_and_optional_bias(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            a: pl.Tensor[[16, 64], pl.FP8E4M3FN],
            sa: pl.Tensor[[16, 2], pl.FP8E8M0, pl.MX_A_ZZ],
            b: pl.Tensor[[64, 32], pl.FP8E4M3FN],
            sb: pl.Tensor[[2, 32], pl.FP8E8M0, pl.MX_B_NN],
            bias: pl.Tensor[[1, 32], pl.FP32],
            out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
            biased_out: pl.Out[pl.Tensor[[16, 32], pl.FP32]],
        ):
            lhs = pl.load(a, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
            lhs_scale = pl.load(sa, [0, 0], [16, 2], target_memory=pl.Mem.Mat)
            rhs = pl.load(b, [0, 0], [64, 32], target_memory=pl.Mem.Mat)
            rhs_scale = pl.load(sb, [0, 0], [2, 32], target_memory=pl.Mem.Mat)
            addend = pl.load(bias, [0, 0], [1, 32], target_memory=pl.Mem.Mat)
            product = pl.tile.matmul_mx(lhs, lhs_scale, rhs, rhs_scale)
            pl.store(product, [0, 0], out)
            biased = pl.tile.matmul_mx_bias(lhs, lhs_scale, rhs, rhs_scale, addend)
            pl.store(biased, [0, 0], biased_out)

    _, sites, _ = _at_allocation(Before)
    (plain,) = sites[ir.get_op("tile.matmul_mx").name]
    (biased,) = sites[ir.get_op("tile.matmul_mx_bias").name]
    bindings = sites[ir.get_op("tile.tget_scale_addr").name]
    for site, arity in ((plain, 4), (biased, 5)):
        assert not site["may_have_unlisted_effects"] and site["ordering"] == "none"
        assert site["aliases"] == {}
        slots = _slots(site)
        assert len(slots) == arity + 1
        for index in range(arity):
            arg = slots[False, index]
            assert (arg["role"], arg["read"], arg["write"]) == ("payload", "always", "never")
        result = slots[True, 0]
        assert (result["role"], result["read"], result["write"]) == ("payload", "never", "always")
        for index, space in ((1, ir.MemorySpace.LeftScale), (3, ir.MemorySpace.RightScale)):
            scale = site["operation"].args[index]
            assert isinstance(scale.type, ir.TileType) and scale.type.memory_space == space
            assert scale.type.dtype == DataType.FP8E8M0
            # The address binding names the scale payload paired with this matrix.
            binding = next(b for b in bindings if b["result"] is not None and scale.same_as(b["result"]))
            assert binding["operation"].args[1].same_as(site["operation"].args[index - 1])
    bias = biased["operation"].args[4]
    assert isinstance(bias.type, ir.TileType) and bias.type.memory_space == ir.MemorySpace.Bias


def test_mx_products_are_opaque_without_target_support(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            a: pl.Tile[[16, 64], pl.FP8E4M3FN, pl.Mem.Left],
            sa: pl.Tile[[16, 2], pl.FP8E8M0, pl.Mem.LeftScale],
            b: pl.Tile[[64, 32], pl.FP8E4M3FN, pl.Mem.Right],
            sb: pl.Tile[[2, 32], pl.FP8E8M0, pl.Mem.RightScale],
            bias: pl.Tile[[1, 32], pl.FP32, pl.Mem.Bias],
        ):
            _plain = pl.tile.matmul_mx(a, sa, b, sb)
            _biased = pl.tile.matmul_mx_bias(a, sa, b, sb, bias)

    function = Before.get_function("main")
    assert function is not None
    with passes.PassContext([], enable_buffer_ir=False):
        plain, biased = testing._collect_dsa_operation_sites(function)
    for site in (plain, biased):
        assert site["may_have_unlisted_effects"] and site["ordering"] == "unknown"
        assert all(slot["read"] == slot["write"] == "unknown" for slot in site["slots"])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_cross_core_push_cannot_establish_source_release(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(self, acc: pl.Tile[[16, 32], pl.FP32, pl.Mem.Acc]):
            pl.tile.tpush_to_aiv(acc, split=0)

    function = Before.get_function("main")
    assert function is not None
    with passes.PassContext([], enable_buffer_ir=False):
        (push,) = testing._collect_dsa_operation_sites(function)
    assert push["operation"].op.name == ir.get_op("tile.tpush_to_aiv").name
    assert push["operation"].args[0].same_as(function.params[0])
    assert push["result"] is None and push["result_bindings"] == {}
    assert push["may_have_unlisted_effects"] and push["ordering"] == "unknown"
    (source,) = push["slots"]
    assert source["index"] == 0 and not source["is_result"]
    assert (source["role"], source["read"], source["write"]) == ("payload", "always", "never")
    assert push["pipe"] is None


def test_native_push_reads_payload_with_dynamic_valid_rows(ascend_backend):
    span = ir.Span.unknown()
    rows = ir.Var("rows", ir.ScalarType(DataType.INDEX), span)
    view = ir.TileView(valid_shape=[rows, 32])
    acc = ir.Var(
        "acc", ir.TileType([16, 32], DataType.FP32, tile_view=view, memory_space=ir.MemorySpace.Acc), span
    )
    body = ir.EvalStmt(tile.tpush_to_aiv(acc, split=0), span)
    function = ir.Function("main", [acc, rows], [], body, span, ir.FunctionType.AIC)
    with passes.PassContext([], enable_buffer_ir=False):
        (push,) = testing._collect_dsa_operation_sites(function)
    # The logical read does not require a statically known byte extent.
    assert _slots(push)[False, 0]["read"] == "always"
    assert push["may_have_unlisted_effects"] and push["ordering"] == "unknown"


def test_selected_buffer_push_defaults_to_no_split(ascend_backend):
    span = ir.Span.unknown()
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Acc), span)
    call = ir.create_op_call("tile.tpush_to_aiv", [acc], span)
    function = ir.Function(
        "main",
        [acc],
        [],
        ir.EvalStmt(call, span),
        span,
        ir.FunctionType.AIC,
        attrs={"buffer_ir_selected": True},
    )
    with passes.PassContext([], enable_buffer_ir=True):
        (push,) = testing._collect_dsa_operation_sites(function)
    source = _slots(push)[False, 0]
    assert (source["role"], source["read"], source["write"]) == ("payload", "always", "never")
    assert push["may_have_unlisted_effects"] and push["ordering"] == "unknown"


@pytest.mark.parametrize("enabled", [False, True])
def test_unproven_push_forms_keep_unknown_effects(ascend_backend, enabled: bool):
    span = ir.Span.unknown()
    acc = ir.Var("acc", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Acc), span)
    vec = ir.Var("vec", ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Vec), span)
    entry = ir.Var("entry", ir.TensorType([16, 32], DataType.FP32), span)
    # Enabling Buffer IR alone cannot supply its default split. The GM
    # form releases an entry descriptor and the direct form uses a mailbox.
    calls = [
        ir.create_op_call("tile.tpush_to_aiv", [acc], span),
        tile.tpush_to_aiv(acc, split=1),
        tile.tpush_to_aiv(acc, split=0, lane_stride=16),
        tile.tpush_to_aiv(vec, split=0),
        tile.tpush_to_aiv(entry, split=0),
        tile.tpush_to_aic(vec, split=0),
        tile.tpush_to_aiv(acc, split=0, dst=vec, aiv_subblockid=0),
    ]
    if enabled:
        calls.append(tile.tpush_to_aiv(acc, split=0))
    body = ir.SeqStmts([ir.EvalStmt(call, span) for call in calls], span)
    function = ir.Function("main", [acc, vec, entry], [], body, span, ir.FunctionType.AIC)
    with passes.PassContext([], enable_buffer_ir=enabled):
        sites = testing._collect_dsa_operation_sites(function)
    assert len(sites) == len(calls)
    for site in sites:
        assert site["may_have_unlisted_effects"] and site["ordering"] == "unknown"
        source = _slots(site)[False, 0]
        assert source["role"] == source["read"] == source["write"] == "unknown"


def test_composite_selection_uses_replacement_at_allocation(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self, src: pl.Tensor[[16, 128], pl.FP32], out: pl.Out[pl.Tensor[[16, 128], pl.FP32]]
        ) -> pl.Tensor[[16, 128], pl.FP32]:
            values = pl.load(src, [0, 0], [16, 128])
            mask = pl.tile.cmps(values, 0, cmp_type=4)
            selected = pl.tile.select(mask, values, values)
            return pl.store(selected, [0, 0], out)

    _, sites, _ = _at_allocation(Before, enable_buffer_ir=False)
    assert ir.get_op("tile.select").name not in sites
    (select,) = sites[ir.get_op("tile.sel").name]
    assert select["operation"].args[1].same_as(select["operation"].args[2])
    assert select["may_have_unlisted_effects"] and select["ordering"] == "unknown"
    assert _slots(select)[False, 1]["read"] == _slots(select)[False, 2]["read"] == "unknown"
