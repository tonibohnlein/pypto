# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

import pypto.language as pl
import pypto.language.distributed as pld
import pytest
from pypto import DataType, ir, passes, testing
from pypto.backend import BackendType
from pypto.ir.op import tile
from pypto.ir.op.distributed import system_ops as dist_system
from pypto.ir.op.distributed import tile_ops as dist_tile
from pypto.ir.pass_manager import OptimizationStrategy, PassManager


def _plan_with_dsa_rp(program):
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        initialized = passes.init_mem_ref()(program)
        return passes.allocate_memory_addr()(initialized)


def _recognized_edges(program) -> set[tuple[str, str, int]]:
    """Inspect recognizer output before placement or solver tie-breaking."""
    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        initialized = passes.init_mem_ref()(program)
        function = next(iter(initialized.functions.values()))
        return {
            (edge["first_name"], edge["second_name"], edge["cost"])
            for edge in testing.recognize_dsa_reuse_penalties(function)
        }


def _recognized_pairs(program) -> set[frozenset[str]]:
    return {frozenset((first, second)) for first, second, _cost in _recognized_edges(program)}


def _find_call(program, op_name: str) -> ir.Call:
    function = next(iter(program.functions.values()))
    calls: list[ir.Call] = []

    class _CallCollector(ir.IRVisitor):
        def visit_call(self, call):  # type: ignore[override]
            if call.op.name == op_name:
                calls.append(call)
            super().visit_call(call)

    _CallCollector().visit_stmt(function.body)
    assert len(calls) == 1
    return calls[0]


def _move_pipe(program) -> int | None:
    function = next(iter(program.functions.values()))
    move = next(
        site
        for site in testing._collect_dsa_operation_sites(function)
        if site["result"] is not None and site["result"].name_hint == "_moved"
    )
    return move["pipe"]


def _tile_ranges(program) -> dict[str, tuple[int, int]]:
    function = next(iter(program.functions.values()))
    result: dict[str, tuple[int, int]] = {}

    def record(var):
        tile_type = var.type
        if isinstance(tile_type, ir.TileType) and tile_type.memref is not None:
            offset = tile_type.memref.byte_offset_
            assert isinstance(offset, ir.ConstInt)
            result[var.name_hint] = (offset.value, tile_type.memref.size_)

    def visit(stmt):
        if isinstance(stmt, ir.SeqStmts):
            for child in stmt.stmts:
                visit(child)
        elif isinstance(stmt, ir.AssignStmt):
            record(stmt.var)
        elif isinstance(stmt, (ir.ForStmt, ir.WhileStmt)):
            visit(stmt.body.stmts)
        elif isinstance(stmt, ir.IfStmt):
            visit(stmt.then_body.stmts)
            if stmt.has_else():
                visit(stmt.else_body.stmts)

    for param in function.params:
        record(param)
    visit(function.body)
    return result


def _overlap(first: tuple[int, int], second: tuple[int, int]) -> bool:
    first_offset, first_size = first
    second_offset, second_size = second
    return first_offset < second_offset + second_size and second_offset < first_offset + first_size


def test_dsa_rp_collects_sites_before_allocation(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, x: pl.Tensor[[16, 16], pl.FP32]) -> pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec]:
            created = pl.tile.create([16, 16], pl.FP32, target_memory=pl.Mem.Vec)
            _view = pl.tile.slice(created, [8, 16], [0, 0])
            loaded = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            summed = pl.add(loaded, loaded)
            return summed

    # No InitMemRef or allocation plan is needed to describe the GM source.
    function = Before.get_function("main")
    assert function is not None
    create, view, load, add = testing._collect_dsa_operation_sites(function)
    descriptor = {"is_result": True, "index": 0, "role": "descriptor", "read": "never", "write": "never"}
    assert create["slots"] == [descriptor]
    assert view["slots"] == [{**descriptor, "is_result": False}, descriptor]
    assert create["aliases"] == {}
    assert view["aliases"] == {0: 0}
    assert load["operation"].args[0].same_as(function.params[0])
    source = {"is_result": False, "index": 0, "role": "payload", "read": "always", "write": "never"}
    result = {"is_result": True, "index": 0, "role": "payload", "read": "never", "write": "always"}
    assert load["slots"] == [source, result]
    assert add["slots"] == [source, {**source, "index": 1}, result]
    assert add["operation"].args[0].same_as(add["operation"].args[1])
    assert not any(site["may_have_unlisted_effects"] for site in (create, view, load, add))
    assert all(site["ordering"] == "none" for site in (create, view, load, add))
    assert isinstance(add["operation"], ir.Call)
    assert add["pipe"] == testing.try_infer_pipe(add["operation"])


def test_dsa_rp_direct_return_keeps_result_write(ascend_backend):
    # Construct the return directly so the frontend cannot introduce a temporary.
    span = ir.Span.unknown()
    tile = ir.TileType([16, 16], DataType.FP32, memory_space=ir.MemorySpace.Vec)
    x = ir.Var("x", tile, span)
    summed = ir.Var("summed", tile, span)
    add = ir.get_op("tile.add")
    body = ir.SeqStmts(
        [
            ir.AssignStmt(summed, ir.Call(add, [x, x], tile, span), span),
            ir.ReturnStmt([ir.Call(add, [summed, summed], tile, span)], span),
        ],
        span,
    )
    function = ir.Function("main", [x], [tile], body, span, type=ir.FunctionType.AIV)
    bound, direct = testing._collect_dsa_operation_sites(function)
    assert bound["result"] is not None and bound["result"].same_as(summed)
    assert direct["result"] is None
    assert direct["slots"] == bound["slots"]
    assert direct["slots"][-1] == {
        "is_result": True,
        "index": 0,
        "role": "payload",
        "read": "never",
        "write": "always",
    }
    assert not direct["may_have_unlisted_effects"]


def test_dsa_rp_retains_unresolved_submit(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def copy(
            self, src: pl.Tensor[[16], pl.FP32], dst: pl.Out[pl.Tensor[[16], pl.FP32]]
        ) -> pl.Tensor[[16], pl.FP32]:
            return pl.store(pl.load(src, [0], [16]), [0], dst)

        @pl.function(type=pl.FunctionType.Orchestration)
        def main(
            self, x: pl.Tensor[[16], pl.FP32], dst: pl.Out[pl.Tensor[[16], pl.FP32]]
        ) -> pl.Tensor[[16], pl.FP32]:
            with pl.manual_scope():
                first, tid = pl.submit(self.copy, x, dst)
                result, _tid = pl.submit(self.copy, x, first, deps=[tid])
            return result

    function = Before.get_function("main")
    assert function is not None
    first, second = testing._collect_dsa_operation_sites(function)
    assert isinstance(second["operation"], ir.Submit)
    assert len(second["operation"].deps) == 1
    for site in (first, second):
        assert site["ordering"] == "unknown"
        assert site["may_have_unlisted_effects"]
        assert site["pipe"] is None
        assert [(slot["read"], slot["write"]) for slot in site["slots"]] == [("unknown", "unknown")] * 3


def test_dsa_rp_expand_descriptor_and_arithmetic_payload(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            target: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec],
            col: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec],
            row: pl.Tile[[64, 1], pl.FP32, pl.Mem.Vec],
            tmp: pl.Tile[[64, 64], pl.FP32, pl.Mem.Vec],
        ):
            _col = pl.tile.col_expand(target, col)
            _col_added = pl.tile.col_expand_add(target, col)
            _row = pl.tile.row_expand(target, row)
            _row_added = pl.tile.row_expand_add(target, row, tmp)

    function = Before.get_function("main")
    assert function is not None
    col, col_added, row, row_added = testing._collect_dsa_operation_sites(function)
    for expand, arithmetic in ((col, col_added), (row, row_added)):
        assert expand["operation"].args[0].same_as(arithmetic["operation"].args[0])
        assert expand["slots"][0]["role"] == "descriptor"
        assert expand["slots"][0]["read"] == "never"
        assert arithmetic["slots"][0]["role"] == "payload"
        assert arithmetic["slots"][0]["read"] == "always"
        assert expand["slots"][1] == arithmetic["slots"][1]
        assert expand["slots"][1]["read"] == "always"
        assert expand["slots"][-1]["write"] == arithmetic["slots"][-1]["write"] == "always"
    assert row_added["slots"][2]["role"] == "workspace"
    assert row_added["slots"][2]["read"] == row_added["slots"][2]["write"] == "unknown"


def test_dsa_rp_localizes_unknown_scratch_effects(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec],
            tmp: pl.Tile[[16, 64], pl.FP32, pl.Mem.Vec],
            ci_tmp: pl.Tile[[1, 192], pl.FP32, pl.Mem.Vec],
            cast_tmp: pl.Tile[[1, 256], pl.INT8, pl.Mem.Vec],
        ):
            _seq = pl.tile.ci(0, [1, 64], dtype=pl.INT32, tmp=ci_tmp)
            _cast = pl.tile.cast(x, pl.INT8, mode="trunc", tmp=cast_tmp)
            _sum = pl.tile.row_sum(x, tmp)
            _minimum = pl.tile.row_min(x, tmp)
            _maximum = pl.tile.row_max(x, tmp)
            _col = pl.tile.col_sum(x)
            _col_with_tmp = pl.tile.col_sum(x, tmp)

    function = Before.get_function("main")
    assert function is not None
    with passes.PassContext([], enable_buffer_ir=False):
        ci, cast, total, minimum, maximum, col, col_with_tmp = testing._collect_dsa_operation_sites(function)
    assert ci["slots"][0]["index"] == 2  # Start and shape are scalar controls.
    assert col["slots"] == [col_with_tmp["slots"][0], col_with_tmp["slots"][-1]]
    for site in (ci, cast, col_with_tmp):
        scratch = site["slots"][-2]
        assert scratch["role"] == "workspace"
        assert scratch["read"] == scratch["write"] == "unknown"
        assert site["slots"][-1]["write"] == "always"
        assert not site["may_have_unlisted_effects"]
    # 64 FP32 columns fit one A2/A3 repeat. The row operations use no scratch.
    for site in (total, minimum, maximum):
        scratch = site["slots"][1]
        assert scratch["role"] == "workspace"
        assert scratch["read"] == scratch["write"] == "never"
        assert site["slots"][-1]["write"] == "always"
        assert not site["may_have_unlisted_effects"]
    for site in (cast, total, minimum, maximum, col, col_with_tmp):
        assert site["slots"][0]["read"] == "always"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend910, BackendType.Ascend950], indirect=True)
def test_dsa_rp_row_scratch_requires_target_and_width_evidence(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tensor[[16, 80], pl.FP32],
            valid: pl.Scalar[pl.INDEX],
            tmp: pl.Tile[[16, 80], pl.FP32, pl.Mem.Vec],
        ):
            narrow = pl.load(x, [0, 0], [16, 32], target_memory=pl.Mem.Vec)
            wide = pl.load(x, [0, 0], [16, 80], target_memory=pl.Mem.Vec)
            masked = pl.load(x, [0, 0], [16, 80], valid_shape=[16, 32], target_memory=pl.Mem.Vec)
            dynamic = pl.load(x, [0, 0], [16, 80], valid_shape=[16, valid], target_memory=pl.Mem.Vec)
            _narrow = pl.row_sum(narrow, tmp)
            _wide = pl.row_sum(wide, tmp)
            _masked = pl.row_sum(masked, tmp)
            _dynamic = pl.row_sum(dynamic, tmp)

    function = Before.get_function("main")
    assert function is not None
    with passes.PassContext([], enable_buffer_ir=False):
        sites = testing._collect_dsa_operation_sites(function)
    reductions = [site for site in sites if site["operation"].op.name == ir.get_op("tile.row_sum").name]
    assert len(reductions) == 4
    for i, site in enumerate(reductions):
        # Wide descriptors need live validity evidence even with a static mask.
        expected = "never" if i == 0 and ascend_backend == BackendType.Ascend910 else "unknown"
        assert site["slots"][0]["read"] == "always"
        assert site["slots"][1]["read"] == site["slots"][1]["write"] == expected
        assert site["slots"][2]["write"] == "always"


@pytest.mark.parametrize("enabled", [False, True])
def test_dsa_rp_selected_recipes_at_allocation(ascend_backend, enabled: bool):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self, x: pl.Tensor[[16, 32], pl.FP32], out: pl.Out[pl.Tensor[[32, 16], pl.FP32]]
        ) -> pl.Tensor[[32, 16], pl.FP32]:
            src = pl.load(x, [0, 0], [16, 32])
            tmp = pl.create_tile([16, 32], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            total = pl.row_sum(src, tmp)
            scaled = pl.row_expand_div(src, total)
            result = pl.tile.transpose(scaled, 0, 1)
            return pl.store(result, [0, 0], out)

    captured: list[ir.Function] = []

    def before_pass(pass_obj: passes.Pass, program: ir.Program) -> None:
        if pass_obj.get_name() == "AllocateMemoryAddr":
            function = program.get_function("main")
            assert function is not None
            assert function.attrs.get("buffer_ir_selected", False) is enabled
            captured.append(function)

    instrument = passes.CallbackInstrument(before_pass=before_pass)
    with passes.PassContext(
        [instrument], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=enabled
    ):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(Before)
        (before_allocation,) = captured
        # The disabled path has no selection attribute. Query under the same
        # context as allocation to preserve the explicit Tile override.
        sites = {
            site["operation"].op.name: site
            for site in testing._collect_dsa_operation_sites(before_allocation)
        }
    function = lowered.get_function("main")
    assert function is not None
    assert (function.ir_stage == ir.FunctionIRStage.Buffer) is enabled
    for op_name, scratch_index in (("tile.row_sum", 1), ("tile.transpose", 3)):
        site = sites[ir.get_op(op_name).name]
        assert not site["may_have_unlisted_effects"]
        src, scratch, result = site["slots"]
        assert [src["index"], scratch["index"], result["index"]] == [0, scratch_index, 0]
        assert [src["role"], scratch["role"], result["role"]] == ["payload", "workspace", "payload"]
        assert src["read"] == result["write"] == "always"
        if enabled:
            # Buffer argument 1 writes scratch and reads its descriptor only.
            assert scratch["read"] == "never"
            assert scratch["write"] == "always"
        else:
            expected = "never" if scratch_index == 1 else "unknown"
            assert scratch["read"] == scratch["write"] == expected


def test_dsa_rp_merge_sort_workspace_follows_sources(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            a: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec],
            b: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec],
            c: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec],
            d: pl.Tile[[1, 64], pl.FP32, pl.Mem.Vec],
            tmp: pl.Tile[[1, 256], pl.FP32, pl.Mem.Vec],
        ):
            _two = pl.tile.mrgsort(a, b, tmp=tmp)
            _three = pl.tile.mrgsort(a, b, c, tmp=tmp)
            _four = pl.tile.mrgsort(a, b, c, d, tmp=tmp)

    function = Before.get_function("main")
    assert function is not None
    sites = testing._collect_dsa_operation_sites(function)
    assert len(sites) == 3
    for count, site in enumerate(sites, start=2):
        sources = site["slots"][:count]
        assert all(slot["role"] == "payload" and slot["read"] == "always" for slot in sources)
        scratch = site["slots"][count]
        assert scratch["index"] == count and scratch["role"] == "workspace"
        assert scratch["read"] == scratch["write"] == "unknown"
        assert site["slots"][-1]["write"] == "always"


def test_dsa_rp_mgather_distinguishes_shape_and_gm_scratch(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(
            self,
            table: pl.Tensor[[64, 32], pl.FP16],
            rows: pl.Tensor[[1, 16], pl.INT32],
            indices: pl.Tensor[[16, 32], pl.INT32],
            scratch: pl.Tensor[[512], pl.FP16],
            idx_tile: pl.Tile[[1, 16], pl.INT32, pl.Mem.Vec],
        ):
            _vec = pl.tile.mgather(table, idx_tile)
            _mat = pl.tile.mgather(table, rows, target_memory=pl.Mem.Mat, valid_shape=[9, 21])
            _elem = pl.tile.mgather(
                table, indices, coalesce="elem", target_memory=pl.Mem.Mat, scratch=scratch
            )

    function = Before.get_function("main")
    assert function is not None
    vec, mat, elem = testing._collect_dsa_operation_sites(function)
    assert len(vec["operation"].args) == 2
    assert len(mat["operation"].args) == 3
    assert vec["slots"] == mat["slots"]
    assert elem["slots"][:2] == mat["slots"][:2]
    assert elem["slots"][2]["role"] == "workspace"
    assert elem["slots"][2]["read"] == "never"
    assert elem["slots"][2]["write"] == "always"


def test_dsa_rp_store_atomic_changes_only_destination_read(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ):
            _plain = pl.tile.store(x, [0, 0], out)
            _atomic = pl.tile.store(x, [0, 0], out, atomic=pl.AtomicType.Add)

    function = Before.get_function("main")
    assert function is not None
    plain, atomic = testing._collect_dsa_operation_sites(function)
    for site in (plain, atomic):
        assert site["aliases"] == {0: 2}
        assert not site["may_have_unlisted_effects"]
        assert [slot["index"] for slot in site["slots"]] == [0, 2, 0]
        assert [slot["write"] for slot in site["slots"]] == ["never", "always", "never"]
    assert plain["slots"][1]["read"] == "never"
    assert atomic["slots"][1]["read"] == "always"
    assert plain["slots"][0] == atomic["slots"][0]
    assert plain["slots"][2] == atomic["slots"][2]


def test_dsa_rp_accumulator_read_tracks_init_condition(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            acc: pl.Tile[[16, 16], pl.FP32, pl.Mem.Acc],
            lhs: pl.Tile[[16, 16], pl.BF16, pl.Mem.Left],
            rhs: pl.Tile[[16, 16], pl.BF16, pl.Mem.Right],
            init: pl.Scalar[pl.BOOL],
        ):
            _absent = pl.tile.matmul_acc(acc, lhs, rhs)
            _false = pl.tile.matmul_acc(acc, lhs, rhs, init_cond=False)
            _true = pl.tile.matmul_acc(acc, lhs, rhs, init_cond=True)
            _guarded = pl.tile.matmul_acc(acc, lhs, rhs, init_cond=init)

    function = Before.get_function("main")
    assert function is not None
    absent, disabled, enabled, guarded = testing._collect_dsa_operation_sites(function)
    for site in (absent, disabled, enabled, guarded):
        assert site["aliases"] == {0: 0}
        assert [slot["write"] for slot in site["slots"]] == ["always", "never", "never", "never"]
        assert [slot["read"] for slot in site["slots"][1:]] == ["always", "always", "never"]
    assert absent["slots"][0]["read"] == disabled["slots"][0]["read"] == "always"
    assert enabled["slots"][0]["read"] == "never"
    read = guarded["slots"][0]["read"]
    assert isinstance(read, tuple)
    assert read[0].same_as(guarded["operation"].args[3])
    assert read[1] is False


def test_dsa_rp_tied_result_uses_argument_position(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            x: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec],
            indices: pl.Tile[[16, 16], pl.INT32, pl.Mem.Vec],
        ):
            _updated = pl.tile.scatter(x, x, indices)

    function = Before.get_function("main")
    assert function is not None
    (site,) = testing._collect_dsa_operation_sites(function)
    assert site["operation"].args[0].same_as(site["operation"].args[1])
    assert [slot["index"] for slot in site["slots"] if not slot["is_result"]] == [0, 1, 2]
    assert site["aliases"] == {0: 0}
    assert site["slots"][-1]["write"] == "never"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dsa_rp_mx_accumulator_has_no_init_condition(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            acc: pl.Tile[[16, 128], pl.FP32, pl.Mem.Acc],
            lhs: pl.Tile[[16, 64], pl.FP8E4M3FN, pl.Mem.Left],
            lhs_scale: pl.Tile[[16, 2], pl.FP8E8M0, pl.Mem.LeftScale],
            rhs: pl.Tile[[64, 128], pl.FP8E4M3FN, pl.Mem.Right],
            rhs_scale: pl.Tile[[2, 128], pl.FP8E8M0, pl.Mem.RightScale],
        ):
            _updated = pl.tile.matmul_mx_acc(acc, lhs, lhs_scale, rhs, rhs_scale)

    function = Before.get_function("main")
    assert function is not None
    (site,) = testing._collect_dsa_operation_sites(function)
    assert site["aliases"] == {0: 0}
    assert [s["read"] for s in site["slots"]] == ["always"] * 5 + ["never"]
    assert [s["write"] for s in site["slots"]] == ["always"] + ["never"] * 5


def test_dsa_rp_sparse_gather_results_keep_original_fields(ascend_backend):
    span = ir.Span.unknown()
    src = ir.Var("src", ir.TileType([16, 64], DataType.INT32, memory_space=ir.MemorySpace.Vec), span)
    threshold = ir.Var("threshold", ir.ScalarType(DataType.INT32), span)
    tmp = ir.Var("tmp", ir.TileType([1, 4672], DataType.UINT8, memory_space=ir.MemorySpace.Vec), span)
    call = tile.gather_compare(src, threshold, tmp, cmp_mode="eq", out_cols=8)
    pair = ir.Var("pair", call.type, span)
    # Bind only the count. The indices are still computed even without a projection.
    field = ir.TupleGetItemExpr(pair, 1, span)
    count = ir.Var("count", field.type, span)
    body = ir.SeqStmts([ir.AssignStmt(pair, call, span), ir.AssignStmt(count, field, span)], span)
    function = ir.Function("main", [src, threshold, tmp], [], body, span, type=ir.FunctionType.AIV)
    (site,) = testing._collect_dsa_operation_sites(function)
    assert site["result_bindings"][0] is None
    binding = site["result_bindings"][1]
    assert binding is not None and binding.same_as(count)
    assert [(s["is_result"], s["index"], s["role"], s["read"], s["write"]) for s in site["slots"]] == [
        (False, 0, "payload", "always", "never"),
        (False, 2, "workspace", "never", "always"),
        (True, 0, "payload", "never", "always"),
        (True, 1, "payload", "never", "always"),
    ]


def test_dsa_rp_extract_retains_scale_and_dynamic_offset(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            src: pl.Tile[[64, 256], pl.INT32, pl.Mem.Acc],
            scale: pl.Tile[[1, 96], pl.INT64, pl.Mem.Scaling],
            row: pl.Scalar[pl.INDEX],
        ):
            _part = pl.tile.extract(
                src, row, 32, [16, 64], target_memory=pl.Mem.Mat, dtype=pl.FP16, pre_quant=scale
            )

    function = Before.get_function("main")
    assert function is not None
    (site,) = testing._collect_dsa_operation_sites(function)
    assert site["operation"].args[1].same_as(function.params[2])
    assert [s["index"] for s in site["slots"]] == [0, 4, 0]
    assert [s["read"] for s in site["slots"]] == ["always", "always", "never"]
    assert [s["write"] for s in site["slots"]] == ["never", "never", "always"]


def test_dsa_rp_preserves_ordering_without_placed_operands(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(self, event: pl.Scalar[pl.INDEX], workspace: pl.Tensor[[16], pl.INT32]):
            pl.system.barrier(pipe=pl.PipeType.V, core_type=pl.KernelType.AIV)
            pl.system.set_flag(pl.PipeType.MTE2, pl.PipeType.V, 3, core_type=pl.KernelType.AIV)
            pl.system.wait_flag(pl.PipeType.MTE2, pl.PipeType.V, event, core_type=pl.KernelType.AIV)
            pl.system.syncall(core_type=pl.KernelType.AIV)
            pl.system.syncall(
                mode=pl.SyncAllMode.SOFT, core_type=pl.KernelType.AIV, gm_workspace=workspace, used_cores=1
            )

    function = Before.get_function("main")
    assert function is not None
    barrier, signal, wait, hard, soft = testing._collect_dsa_operation_sites(function)
    for site in (barrier, signal, wait, hard, soft):
        assert site["ordering"] == "explicit"
        assert not site["may_have_unlisted_effects"]
    assert all(not site["slots"] for site in (barrier, signal, wait, hard))
    assert barrier["operation"].op.name == ir.get_op("system.bar_v").name
    assert isinstance(signal["operation"], ir.Call) and isinstance(wait["operation"], ir.Call)
    assert signal["operation"].kwargs["event_id"] == 3
    assert wait["operation"].args[0].same_as(function.params[0])
    assert wait["operation"].kwargs["src_pipe"] == pl.PipeType.MTE2
    assert wait["operation"].kwargs["dst_pipe"] == pl.PipeType.V
    assert wait["operation"].kwargs["core_type"] == "aiv"
    assert soft["operation"].args[0].same_as(function.params[1])
    (scratch,) = soft["slots"]
    assert scratch["role"] == "workspace"
    assert scratch["read"] == scratch["write"] == "always"


@pytest.mark.parametrize("direction", ["get", "put"])
def test_dsa_rp_async_transfer_keeps_session_and_tuple_alias(ascend_backend, direction: str):
    span = ir.Span.unknown()
    remote = ir.Var("remote", ir.DistributedTensorType([16, 32], DataType.FP32), span)
    local = ir.Var("local", ir.TensorType([16, 32], DataType.FP32), span)
    session = ir.Var("session", ir.AsyncSessionType.get(), span)
    scratch = ir.Var("scratch", ir.TileType([1, 512], DataType.UINT8, memory_space=ir.MemorySpace.Vec), span)
    dst, src = (local, remote) if direction == "get" else (remote, local)
    # The internal Tile transfer returns (destination, event). Its mutable
    # session is queue state, separate from the optional UB workspace.
    result = ir.TupleType([dst.type, ir.AsyncEventType.get()])
    for workspace in ([scratch], []):
        transfer = ir.Call(
            ir.get_op(f"pld.tile.{direction}_async"),
            [dst, ir.ConstInt(1, DataType.INT32, span), src, session, *workspace],
            result,
            span,
        )
        pair = ir.Var("pair", result, span)
        function = ir.Function(
            "main",
            [remote, local, session, *workspace],
            [],
            ir.AssignStmt(pair, transfer, span),
            span,
            type=ir.FunctionType.AIV,
        )
        (site,) = testing._collect_dsa_operation_sites(function)
        assert site["may_have_unlisted_effects"]
        assert site["ordering"] == "unknown"
        assert site["operation"].args[3].same_as(session)
        assert site["aliases"] == {0: 0}
        expected = [
            (0, "payload", "always", "always"),
            (2, "payload", "always", "never"),
            (3, "session", "always", "always"),
        ]
        if workspace:
            expected.append((4, "workspace", "always", "always"))
        expected.append((0, "payload", "never", "never"))
        assert [(s["index"], s["role"], s["read"], s["write"]) for s in site["slots"]] == expected


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dsa_rp_urma_put_has_unlisted_descriptor_scratch(ascend_backend):
    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.InCore)
        def main(self, src: pl.Tensor[[32], pl.FP32], dst: pl.InOut[pld.DistributedTensor[[32], pl.FP32]]):
            session = pld.system.make_session(pld.get_comm_ctx(dst))
            _after, sent = pld.tensor.put_async_event(dst, 1, src, session)
            pld.system.defer_wait_event(sent, session)

    captured: list[ir.Function] = []

    def before_pass(pass_obj: passes.Pass, program: ir.Program) -> None:
        if pass_obj.get_name() == "AllocateMemoryAddr":
            function = program.get_function("main")
            assert function is not None
            captured.append(function)

    instrument = passes.CallbackInstrument(before_pass=before_pass)
    with passes.PassContext([instrument], memory_planner=passes.MemoryPlanner.DSA_RP):
        lowered = PassManager(OptimizationStrategy.Default).run_passes(Before)
        (function,) = captured
        sites = testing._collect_dsa_operation_sites(function)
        put = next(
            site for site in sites if site["operation"].op.name == ir.get_op("pld.tile.put_async").name
        )
        assert put["may_have_unlisted_effects"]
        assert put["ordering"] == "unknown"
        assert put["aliases"] == {0: 0}
        assert [s["role"] for s in put["slots"]] == ["payload", "payload", "session", "payload"]
        assert not testing.recognize_dsa_reuse_penalties(function)

    # The descriptor scratch is a hidden GM parameter rather than a fifth
    # transfer operand. Check the actual lowered signature, not printed code.
    final = lowered.get_function("main")
    assert final is not None
    assert any(p.name_hint == "__urma_scatter_scratch" for p in final.params)
    assert len(put["operation"].args) == 4


def test_dsa_rp_wait_event_distinguishes_task_handoff(ascend_backend):
    span = ir.Span.unknown()
    context = ir.Var("context", ir.CommCtxType.get(), span)
    event = ir.Var("event", ir.AsyncEventType.get(), span)
    session = ir.Var("session", ir.AsyncSessionType.get(), span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(session, dist_system.make_session(context), span),
            ir.EvalStmt(dist_system.wait_event(event, session), span),
            ir.EvalStmt(dist_system.defer_wait_event(event, session), span),
        ],
        span,
    )
    function = ir.Function("main", [context, event], [], body, span, type=ir.FunctionType.AIV)
    make, wait, defer = testing._collect_dsa_operation_sites(function)
    assert make["may_have_unlisted_effects"]
    assert wait["ordering"] == "explicit" and wait["may_have_unlisted_effects"]
    assert defer["ordering"] == "unknown"
    for site in (wait, defer):
        assert site["operation"].args[0].same_as(event)
        assert site["operation"].args[1].same_as(session)


def test_dsa_rp_transfer_staging_is_not_a_payload_read(ascend_backend):
    span = ir.Span.unknown()
    remote = ir.Var("remote", ir.DistributedTensorType([16, 32], DataType.FP32), span)
    local = ir.Var("local", ir.TensorType([16, 32], DataType.FP32), span)
    stage_type = ir.TileType([16, 32], DataType.FP32, memory_space=ir.MemorySpace.Vec)
    first, second = ir.Var("first", stage_type, span), ir.Var("second", stage_type, span)
    get = dist_tile.get(local, 1, remote, first)
    put = dist_tile.put(remote, 1, local, first, stage2=second, atomic=ir.AtomicType.Add)
    body = ir.SeqStmts([ir.EvalStmt(get, span), ir.EvalStmt(put, span)], span)
    function = ir.Function("main", [remote, local, first, second], [], body, span, type=ir.FunctionType.AIV)
    pull, push = testing._collect_dsa_operation_sites(function)
    assert pull["slots"][0]["read"] == "never"
    assert push["slots"][0]["read"] == "always"
    for site in (pull, push):
        assert site["may_have_unlisted_effects"]
        assert site["ordering"] == "unknown"
        assert site["slots"][0]["write"] == "always"
        assert site["slots"][1]["read"] == "always"
        for scratch in site["slots"][2:]:
            assert scratch["role"] == "workspace"
            assert scratch["read"] == scratch["write"] == "unknown"
    assert [s["index"] for s in push["slots"]] == [0, 2, 3, 4]


def test_dsa_rp_remote_views_have_unlisted_context_reads(ascend_backend):
    span = ir.Span.unknown()
    remote = ir.Var("remote", ir.DistributedTensorType([16, 32], DataType.FP32), span)
    peer = ir.ConstInt(1, DataType.INT32, span)
    load = dist_tile.remote_load(remote, peer, [0, 0], [16, 32])
    value = ir.Var("value", load.type, span)
    store = dist_tile.remote_store(value, remote, peer, [0, 0])
    body = ir.SeqStmts([ir.AssignStmt(value, load, span), ir.EvalStmt(store, span)], span)
    function = ir.Function("main", [remote], [], body, span, type=ir.FunctionType.AIV)
    pull, push = testing._collect_dsa_operation_sites(function)
    for site in (pull, push):
        assert site["may_have_unlisted_effects"]
        assert site["ordering"] == "unknown"
        assert [(s["role"], s["read"], s["write"]) for s in site["slots"]] == [
            ("payload", "always", "never"),
            ("payload", "never", "always"),
        ]
    assert [s["index"] for s in pull["slots"]] == [0, 0]
    assert [s["index"] for s in push["slots"]] == [0, 1]


def test_dsa_rp_recognizes_cross_pipe_war(ascend_backend):
    """A terminal Vector read followed by an inbound-DMA write is penalized."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _consumed = pl.add(prior, prior)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    assert _recognized_edges(Before) == {
        ("prior", "next_value", 1),
        ("_consumed", "next_value", 1),
    }
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["next_value"])


def test_dsa_rp_recognizes_cross_pipe_waw(ascend_backend):
    """A Vector write followed by an inbound-DMA write is penalized."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _prior = pl.tile.full([64, 64], dtype=pl.FP32, value=0.0)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    assert _recognized_edges(Before) == {("_prior", "next_value", 1)}
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_prior"], ranges["next_value"])


def test_dsa_rp_does_not_penalize_same_pipe_handoff(ascend_backend):
    """Two Vector writes remain free to share one lifetime-compatible slot."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _prior = pl.tile.full([64, 64], dtype=pl.FP32, value=0.0)
            next_value = pl.tile.full([64, 64], dtype=pl.FP32, value=1.0)
            return pl.store(next_value, [0, 0], output)

    assert _recognized_edges(Before) == set()
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert ranges["_prior"] == ranges["next_value"]


def test_dsa_rp_preserves_not_inplace_safe_semantic_separation():
    """Correctness separations remain hard even at a read-before-write boundary."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[32, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            source = pl.load(input_a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            result = pl.recip(source)
            return pl.store(result, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["source"], ranges["result"])


def test_dsa_rp_preserves_tile_move_semantic_separation():
    """tile.move source and destination remain physically disjoint."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[32, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            source = pl.load(input_a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            moved = pl.tile.move(source, target_memory=pl.Mem.Vec)
            return pl.store(moved, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["source"], ranges["moved"])


def test_dsa_rp_preserves_tuple_result_not_inplace_safe_separation():
    """Every physical result of a tuple op inherits its semantic no-alias inputs."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            source_tensor: pl.Tensor[[16, 64], pl.INT32],
            kvalue: pl.Scalar[pl.INT32],
            output: pl.Out[pl.Tensor[[16, 8], pl.INT32]],
        ) -> pl.Tensor[[16, 8], pl.INT32]:
            source = pl.load(source_tensor, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
            temporary = pl.tile.create([16, 64], pl.UINT8, target_memory=pl.Mem.Vec)
            destination, count = pl.tile.gather_compare(
                source,
                kvalue,
                temporary,
                cmp_mode="eq",
                out_cols=8,
            )
            _count_copy = pl.add(count, count)
            return pl.store(destination, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    for result in ("destination", "count"):
        for forbidden_input in ("source", "temporary"):
            assert not _overlap(ranges[result], ranges[forbidden_input])


def test_dsa_rp_does_not_promote_partial_handoff_endpoint(ascend_backend):
    """A consumer of only half an allocation does not create a whole-buffer edge."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            upper = prior[0:32, 0:64]
            _consumed = pl.add(upper, upper)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    assert frozenset(("prior", "next_value")) not in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["prior"], ranges["next_value"])


def test_dsa_rp_vec_to_vec_tile_move_uses_vector_resource(ascend_backend):
    """A materialized Vec-to-Vec move is a Vector access, not an unknown op."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[32, 32], pl.FP32],
            input_b: pl.Tensor[[32, 32], pl.FP32],
            output: pl.Out[pl.Tensor[[32, 32], pl.FP32]],
        ) -> pl.Tensor[[32, 32], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            _moved = pl.tile.move(prior, target_memory=pl.Mem.Vec)
            next_value = pl.load(input_b, [0, 0], [32, 32], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    # A same-space move has a known execution resource but no whole-byte proof.
    assert _move_pipe(Before) == int(ir.PipeType.V)
    assert frozenset(("_moved", "next_value")) not in _recognized_pairs(Before)


def test_dsa_rp_acc_to_acc_tile_move_uses_vector_resource(ascend_backend):
    """PTOAS executes a materialized same-L0 tmov on the Vector pipe."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            lhs_input: pl.Tensor[[16, 64], pl.BF16],
            rhs_input: pl.Tensor[[64, 64], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 64], pl.FP32]],
        ) -> pl.Tensor[[16, 64], pl.FP32]:
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 64], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [64, 64], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            prior = pl.matmul(lhs_l0, rhs_l0)
            _moved: pl.Tile[[16, 64], pl.FP32, pl.Mem.Acc] = pl.tile.move(prior, target_memory=pl.Mem.Acc)
            next_value = pl.matmul(lhs_l0, rhs_l0)
            return pl.store(next_value, [0, 0], output)

    assert _move_pipe(Before) == int(ir.PipeType.V)
    assert frozenset(("_moved", "next_value")) not in _recognized_pairs(Before)


def test_dsa_rp_same_address_tile_move_remains_execution_access(ascend_backend):
    """A same-address tile.move is functional, never NoAccess."""
    span = ir.Span.unknown()
    shared_base = ir.Var("shared", ir.PtrType(), span)
    next_base = ir.Var("next", ir.PtrType(), span)
    input_a_base = ir.Var("input_a_base", ir.PtrType(), span)
    input_b_base = ir.Var("input_b_base", ir.PtrType(), span)

    input_a = ir.Var(
        "input_a",
        ir.TensorType([32, 32], DataType.FP32, ir.MemRef(input_a_base, 0, 4096, span)),
        span,
    )
    input_b = ir.Var(
        "input_b",
        ir.TensorType([32, 32], DataType.FP32, ir.MemRef(input_b_base, 0, 4096, span)),
        span,
    )
    source_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    moved_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    next_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(next_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    source = ir.Var("source", source_type, span)
    moved = ir.Var("moved", moved_type, span)
    next_value = ir.Var("next_value", next_type, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(source, ir.Call(ir.Op("tile.load"), [input_a], source_type, span), span),
            ir.AssignStmt(
                moved,
                ir.Call(
                    ir.Op("tile.move"),
                    [source],
                    {"target_memory": ir.MemorySpace.Vec},
                    moved_type,
                    span,
                ),
                span,
            ),
            ir.AssignStmt(next_value, ir.Call(ir.Op("tile.load"), [input_b], next_type, span), span),
            ir.ReturnStmt(span),
        ],
        span,
    )
    function = ir.Function("main", [input_a, input_b], [], body, span, type=ir.FunctionType.InCore)

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        _, move, _ = testing._collect_dsa_operation_sites(function)
        assert move["pipe"] == int(ir.PipeType.V)
        assert [slot["read"] for slot in move["slots"]] == ["always", "never"]
        assert [slot["write"] for slot in move["slots"]] == ["never", "always"]
        # Hand-built one-argument loads lack any proven DMA window.
        assert not testing.recognize_dsa_reuse_penalties(function)


def test_dsa_rp_same_base_different_offset_tile_move_is_not_elided():
    """Subview offsets differ, so the move remains an execution access."""
    span = ir.Span.unknown()
    shared_base = ir.Var("shared", ir.PtrType(), span)
    next_base = ir.Var("next", ir.PtrType(), span)
    input_base = ir.Var("input_base", ir.PtrType(), span)

    input_var = ir.Var(
        "input",
        ir.TensorType([32, 32], DataType.FP32, ir.MemRef(input_base, 0, 4096, span)),
        span,
    )
    source_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    moved_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(shared_base, 32, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    next_type = ir.TileType(
        [32, 32],
        DataType.FP32,
        ir.MemRef(next_base, 0, 4096, span),
        None,
        ir.MemorySpace.Vec,
    )
    source = ir.Var("source", source_type, span)
    moved = ir.Var("moved", moved_type, span)
    next_value = ir.Var("next_value", next_type, span)
    body = ir.SeqStmts(
        [
            ir.AssignStmt(source, ir.Call(ir.Op("tile.load"), [input_var], source_type, span), span),
            ir.AssignStmt(
                moved,
                ir.Call(
                    ir.Op("tile.move"),
                    [source],
                    {"target_memory": ir.MemorySpace.Vec},
                    moved_type,
                    span,
                ),
                span,
            ),
            ir.AssignStmt(next_value, ir.Call(ir.Op("tile.full"), [], next_type, span), span),
            ir.ReturnStmt(span),
        ],
        span,
    )
    program = ir.Program(
        [ir.Function("main", [input_var], [], body, span, type=ir.FunctionType.InCore)],
        "same_base_different_offset",
        span,
    )

    with passes.PassContext([], memory_planner=passes.MemoryPlanner.DSA_RP, enable_buffer_ir=False):
        allocated = passes.allocate_memory_addr()(program)
    ranges = _tile_ranges(allocated)

    assert ranges["source"][0] != ranges["moved"][0]
    assert _overlap(ranges["source"], ranges["next_value"])


def test_dsa_rp_tile_create_is_not_an_execution_write():
    """A storage declaration alone does not create a WAW penalty."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            _declaration = pl.tile.create([64, 64], pl.FP32, target_memory=pl.Mem.Vec)
            actual = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(actual, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert ranges["_declaration"] == ranges["actual"]


def test_dsa_rp_tile_assemble_is_an_execution_write():
    """Assemble writes its target, but has no certified whole-byte handoff."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            source_input: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            target = pl.tile.create([64, 64], pl.FP32, target_memory=pl.Mem.Vec)
            source = pl.load(source_input, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _assembled = pl.tile.assemble(target, source, [0, 0])
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    function = Before.get_function("main")
    assert function is not None
    assemble = next(
        site
        for site in testing._collect_dsa_operation_sites(function)
        if site["operation"].op.name == ir.get_op("tile.assemble").name
    )
    assert assemble["aliases"] == {0: 0}
    assert [s["write"] for s in assemble["slots"]] == ["always", "never", "never"]
    assert assemble["slots"][0]["read"] == "unknown"
    assert frozenset(("target", "next_value")) not in _recognized_pairs(Before)
    assert _overlap(ranges["_assembled"], ranges["next_value"])


def test_dsa_rp_partial_assemble_poisons_touched_allocations():
    """A subrange assemble stays Unknown and cannot produce a whole-buffer edge."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            target_input: pl.Tensor[[64, 64], pl.FP32],
            source_input: pl.Tensor[[32, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            target = pl.load(target_input, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            source = pl.load(source_input, [0, 0], [32, 64], target_memory=pl.Mem.Vec)
            _assembled = pl.tile.assemble(target, source, [0, 0])
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["_assembled"], ranges["next_value"])


def test_dsa_rp_unknown_tuple_operation_poisons_all_results():
    """Unknown tuple operations conservatively poison every physical result."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            source_tensor: pl.Tensor[[16, 64], pl.INT32],
            next_destination_tensor: pl.Tensor[[16, 8], pl.INT32],
            next_count_tensor: pl.Tensor[[1, 16], pl.INT32],
            kvalue: pl.Scalar[pl.INT32],
            output: pl.Out[pl.Tensor[[16, 8], pl.INT32]],
        ) -> pl.Tensor[[16, 8], pl.INT32]:
            source = pl.load(source_tensor, [0, 0], [16, 64], target_memory=pl.Mem.Vec)
            temporary = pl.tile.create([16, 64], pl.UINT8, target_memory=pl.Mem.Vec)
            destination, _count = pl.tile.gather_compare(
                source,
                kvalue,
                temporary,
                cmp_mode="eq",
                out_cols=8,
            )
            _next_count = pl.load(next_count_tensor, [0, 0], [1, 16], target_memory=pl.Mem.Vec)
            next_destination = pl.load(next_destination_tensor, [0, 0], [16, 8], target_memory=pl.Mem.Vec)
            return pl.store(next_destination, [0, 0], output)

    recognized = _recognized_pairs(Before)
    assert frozenset(("destination", "next_destination")) not in recognized
    assert frozenset(("_count", "_next_count")) not in recognized


def test_dsa_rp_unknown_mutating_operand_stays_unpenalized():
    """A destination-passing write remains Unknown until its effects are modeled."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            value: pl.Scalar[pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _written = pl.tile.write(prior, [0, 0], value)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["prior"], ranges["next_value"])


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dsa_rp_extract_into_unknown_access_poisons_source(ascend_backend):
    """An explicit L0 write must not masquerade as a modeled terminal L1 read."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            input_a: pl.Tensor[[16, 16], pl.BF16],
            input_b: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            left = pl.tile.create([16, 16], pl.BF16, target_memory=pl.Mem.Left)
            prior_l0 = pl.tile.extract_into(left, prior, 0, 0)
            _later = pl.load(input_b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            return pl.store(pl.matmul(prior_l0, rhs_l0), [0, 0], output)

    assert testing.get_execution_memory_access_evidence("tile.extract_into") == "unknown"
    # Unlike test_dsa_rp_recognizes_l1_to_l0_route's functional tile.move,
    # this caller-owned destination write has no exact endpoint evidence.
    assert frozenset(("prior", "_later")) not in _recognized_pairs(Before)


def test_dsa_rp_scalar_subrange_read_stays_unpenalized():
    """A scalar tile.read does not masquerade as a whole-allocation terminal read."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _scalar = pl.tile.read(prior, [0, 0])
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["prior"], ranges["next_value"])


def test_dsa_rp_recognizes_nested_cross_pipe_handoff(ascend_backend):
    """Nested loop accesses participate in distance-zero recognition."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            for _i in pl.range(1):
                prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                _consumed = pl.add(prior, prior)
                _next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            result = pl.tile.full([64, 64], dtype=pl.FP32, value=2.0)
            return pl.store(result, [0, 0], output)

    assert frozenset(("prior", "_next_value")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["_next_value"])


def test_dsa_rp_recognizes_true_distance_one_handoff(ascend_backend):
    """A later outbound read can gate an earlier Vector write next iteration."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            scratch: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            for _i in pl.range(2):
                _first = pl.tile.full([64, 64], dtype=pl.FP32, value=0.0)
                second = pl.tile.full([64, 64], dtype=pl.FP32, value=1.0)
                _stored = pl.store(second, [0, 0], scratch)
            result = pl.tile.full([64, 64], dtype=pl.FP32, value=2.0)
            return pl.store(result, [0, 0], output)

    assert frozenset(("_first", "second")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["_first"], ranges["second"])


def test_dsa_rp_rejects_mutually_exclusive_branch_handoff():
    """Opposite branches are not a realizable distance-zero handoff."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            condition: pl.Scalar[pl.INT64],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            if condition < 1:
                branch_prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
                _branch_consumed = pl.add(branch_prior, branch_prior)
            else:
                _branch_next = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            result = pl.tile.full([64, 64], dtype=pl.FP32, value=2.0)
            return pl.store(result, [0, 0], output)

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["branch_prior"], ranges["_branch_next"])


def test_dsa_rp_gm_raw_orders_same_window_reload():
    """The same GM payload requires completion of the outbound store before reload."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            scratch: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            updated = pl.store(prior, [0, 0], scratch)
            next_value = pl.load(updated, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    assert frozenset(("prior", "next_value")) not in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["prior"], ranges["next_value"])


@pytest.mark.parametrize("op_name", ["tile.create", "tensor.view"])
def test_no_access_operation_has_no_exact_pipe(ascend_backend, op_name):
    """Declarations cannot acquire a synthetic execution resource."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            output: pl.Tensor[[16, 16], pl.FP32],
            destination: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            created = pl.tile.create([16, 16], dtype=pl.FP32, target_memory=pl.Mem.Vec)
            viewed = pl.tensor.view(output, [16, 16])
            return pl.assemble(destination, pl.store(created, [0, 0], viewed), [0, 0])

    call = _find_call(Before, op_name)
    assert testing.get_execution_memory_access_evidence(op_name) == "no_access"
    assert testing.try_infer_pipe(call) is None


@pytest.mark.parametrize(
    "op_name",
    ["tile.matmul_acc", "tile.gemv_acc", "tile.batch_matmul_acc", "tile.tquant_mx_raw", "tile.tmov_x2zz"],
)
def test_executable_ops_declare_functional_access(op_name):
    """Executable ops expose their complete read/write contract to the recognizer."""
    assert testing.get_execution_memory_access_evidence(op_name) == "functional"


@pytest.mark.parametrize("ascend_backend", [BackendType.Ascend950], indirect=True)
def test_dsa_rp_tracks_tmov_x2zz_write_workspace(ascend_backend):
    """X-to-ZZ source reads and workspace writes both block an inbound reuse."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[1, 32], pl.UINT8],
            input_b: pl.Tensor[[1, 96], pl.UINT8],
            output: pl.Out[pl.Tensor[[16, 2], pl.UINT8]],
        ) -> pl.Tensor[[16, 2], pl.UINT8]:
            source = pl.load(input_a, [0, 0], [1, 32], target_memory=pl.Mem.Vec)
            temporary = pl.tile.create([1, 96], pl.UINT8, target_memory=pl.Mem.Vec)
            moved = pl.tmov_x2zz(source, temporary, group_axis=1, dst_rows=16, dst_cols=2)
            _later = pl.load(input_b, [0, 0], [1, 96], target_memory=pl.Mem.Vec)
            return pl.store(moved, [0, 0], output)

    function = Before.get_function("main")
    assert function is not None
    moved = testing._collect_dsa_operation_sites(function)[2]
    assert [(slot["role"], slot["read"], slot["write"]) for slot in moved["slots"]] == [
        ("payload", "always", "never"),
        ("workspace", "never", "always"),
        ("payload", "never", "always"),
    ]
    pairs = _recognized_pairs(Before)
    # A declared scratch write does not establish a native whole-window transfer.
    for prior in ("source", "temporary"):
        assert frozenset((prior, "_later")) not in pairs


@pytest.mark.parametrize("valid_columns", [24, 32])
def test_dsa_rp_accumulator_init_needs_a_full_product(ascend_backend, valid_columns: int):
    # The result retains the accumulator's full [16, 32] descriptor even
    # when the initializing product writes only [16, 24]. The full product
    # can overwrite the allocation without an old Acc read.
    program = pl.parse_program(f"""
@pl.program
class Before:
    @pl.function(type=pl.FunctionType.AIC)
    def main(self, lhs: pl.Tensor[[16, 16], pl.FP16], seed: pl.Tensor[[16, 32], pl.FP16],
             rhs: pl.Tensor[[16, 32], pl.FP16], out: pl.Out[pl.Tensor[[16, 32], pl.FP32]]
             ) -> pl.Tensor[[16, 32], pl.FP32]:
        left = pl.load(lhs, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
        full = pl.load(seed, [0, 0], [16, 32], target_memory=pl.Mem.Mat)
        partial = pl.load(rhs, [0, 0], [16, 32], valid_shape=[16, {valid_columns}], target_memory=pl.Mem.Mat)
        a = pl.move(left, target_memory=pl.Mem.Left)
        b = pl.move(full, target_memory=pl.Mem.Right)
        c = pl.move(partial, target_memory=pl.Mem.Right)
        prior = pl.matmul(a, b)
        first = pl.store(prior, [0, 0], out)
        acc = pl.tile.create([16, 32], pl.FP32, target_memory=pl.Mem.Acc)
        updated = pl.matmul_acc(acc, a, c, init_cond=True)
        return pl.store(updated, [0, 0], first)
""")
    function = program.get_function("main")
    assert function is not None
    update = next(
        site
        for site in testing._collect_dsa_operation_sites(function)
        if site["operation"].op.name == ir.get_op("tile.matmul_acc").name
    )
    assert update["slots"][0]["read"] == "never"
    assert update["slots"][0]["write"] == "always"
    assert (frozenset(("prior", "acc")) in _recognized_pairs(program)) is (valid_columns == 32)


def test_matmul_acc_followed_by_unproved_assemble(ascend_backend):
    """An unknown assemble has no proven Acc release to the next MAD."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            target_input: pl.Tensor[[16, 16], pl.FP32],
            lhs_input: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            target = pl.load(target_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            acc = pl.matmul(lhs_l0, rhs_l0)
            acc_updated = pl.matmul_acc(acc, lhs_l0, rhs_l0)
            _assembled = pl.tile.assemble(target, acc_updated, [0, 0])
            later_acc = pl.matmul(lhs_l0, rhs_l0)
            return pl.store(later_acc, [0, 0], output)

    assert testing.get_execution_memory_access_evidence("tile.matmul_acc") == "functional"
    assert testing.get_execution_memory_access_evidence("tile.assemble") == "unknown"
    assert frozenset(("acc", "later_acc")) not in _recognized_pairs(Before)


def test_dsa_rp_places_on_chip_tile_parameter(ascend_backend):
    """Tile parameters are entry-live allocation identities, not body definitions."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            tile_param: pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec],
        ) -> pl.Tile[[16, 16], pl.FP32, pl.Mem.Vec]:
            result = pl.add(tile_param, tile_param)
            return result

    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert set(ranges) >= {"tile_param", "result"}
    assert ranges["tile_param"][0] >= 0


def test_dsa_rp_recognizes_l1_to_l0_route(ascend_backend):
    """A Mat buffer drained to L0 is separated from a later inbound load."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            input_a: pl.Tensor[[16, 16], pl.BF16],
            input_b: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            prior_l0 = pl.tile.move(prior, target_memory=pl.Mem.Left)
            _later = pl.load(input_b, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            result = pl.matmul(prior_l0, rhs_l0)
            return pl.store(result, [0, 0], output)

    assert frozenset(("prior", "_later")) in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["prior"], ranges["_later"])


def test_dsa_rp_scopes_reuse_penalties_to_their_memory_space(ascend_backend):
    """Mat and Left both have a local pair (0, 1). Only Mat has a cross-pipe handoff."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            x: pl.Tensor[[32, 16], pl.BF16],
            w: pl.Tensor[[16, 16], pl.BF16],
            out: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            a = pl.load(x, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            _first = pl.tile.move(a, target_memory=pl.Mem.Left)
            b = pl.load(x, [16, 0], [16, 16], target_memory=pl.Mem.Mat)
            second = pl.tile.move(b, target_memory=pl.Mem.Left)
            rhs = pl.load(w, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            right = pl.tile.move(rhs, target_memory=pl.Mem.Right)
            result = pl.matmul(second, right)
            return pl.store(result, [0, 0], out)

    pairs = _recognized_pairs(Before)
    assert frozenset(("a", "b")) in pairs
    assert frozenset(("_first", "second")) not in pairs
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert not _overlap(ranges["a"], ranges["b"])
    assert ranges["_first"] == ranges["second"]


def test_dsa_rp_l0_to_l1_assemble_requires_transfer_proof(ascend_backend):
    """An Acc-to-Mat assemble needs separate native transfer evidence."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            target_input: pl.Tensor[[16, 16], pl.FP32],
            lhs_input: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            later_input: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            target = pl.load(target_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            source = pl.matmul(lhs_l0, rhs_l0)
            _assembled = pl.tile.assemble(target, source, [0, 0])
            _later = pl.load(later_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            return pl.store(source, [0, 0], output)

    assert testing.get_execution_memory_access_evidence("tile.assemble") == "unknown"
    assert frozenset(("target", "_later")) not in _recognized_pairs(Before)
    ranges = _tile_ranges(_plan_with_dsa_rp(Before))
    assert _overlap(ranges["_assembled"], ranges["_later"])


@pytest.mark.parametrize(
    ("ascend_backend", "has_fix_route"),
    [(BackendType.Ascend910, False), (BackendType.Ascend950, True)],
    indirect=["ascend_backend"],
)
def test_dsa_rp_uses_backend_memory_graph_for_acc_to_vec_route(ascend_backend, has_fix_route):
    """Acc-to-Vec is an A5 FIX route; A2/A3 must conservatively skip it."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIC)
        def main(
            self,
            lhs_input: pl.Tensor[[16, 16], pl.BF16],
            rhs_input: pl.Tensor[[16, 16], pl.BF16],
            later_input: pl.Tensor[[16, 16], pl.FP32],
            output: pl.Out[pl.Tensor[[16, 16], pl.FP32]],
        ) -> pl.Tensor[[16, 16], pl.FP32]:
            lhs_l1 = pl.load(lhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            rhs_l1 = pl.load(rhs_input, [0, 0], [16, 16], target_memory=pl.Mem.Mat)
            lhs_l0 = pl.tile.move(lhs_l1, target_memory=pl.Mem.Left)
            rhs_l0 = pl.tile.move(rhs_l1, target_memory=pl.Mem.Right)
            product = pl.matmul(lhs_l0, rhs_l0)
            _moved = pl.tile.move(product, target_memory=pl.Mem.Vec)
            _consumed = pl.add(_moved, _moved)
            later = pl.load(later_input, [0, 0], [16, 16], target_memory=pl.Mem.Vec)
            return pl.store(later, [0, 0], output)

    pair = frozenset(("_moved", "_consumed"))
    assert (_move_pipe(Before) == int(ir.PipeType.FIX)) is has_fix_route
    assert pair not in _recognized_pairs(Before)


@pytest.mark.parametrize("consume_view", [False, True])
def test_dsa_rp_reinterpret_view_is_metadata_only(consume_view):
    """The view adds no access; an actual consumer still records the aliased base."""

    @pl.program
    class ConsumeView:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            viewed: pl.Tile[[64, 64], pl.INT32] = pl.tile.reinterpret_view(prior, dtype=pl.INT32)
            _consumed = pl.add(viewed, viewed)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    @pl.program
    class IgnoreView:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _viewed: pl.Tile[[64, 64], pl.INT32] = pl.tile.reinterpret_view(prior, dtype=pl.INT32)
            next_value = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(next_value, [0, 0], output)

    program = ConsumeView if consume_view else IgnoreView
    ranges = _tile_ranges(_plan_with_dsa_rp(program))
    assert ("_consumed" in ranges) is consume_view
    # Neither a metadata view nor an unsupported INT32 add proves a whole native read.
    assert frozenset(("prior", "next_value")) not in _recognized_pairs(program)
    assert _overlap(ranges["prior"], ranges["next_value"])


def test_dsa_rp_unit_edges_and_placement_are_deterministic(ascend_backend):
    """Equivalent recognized relations receive equal priority deterministically."""

    @pl.program
    class Before:
        @pl.function(type=pl.FunctionType.AIV)
        def main(
            self,
            input_a: pl.Tensor[[64, 64], pl.FP32],
            input_b: pl.Tensor[[64, 64], pl.FP32],
            input_c: pl.Tensor[[64, 64], pl.FP32],
            input_d: pl.Tensor[[64, 64], pl.FP32],
            output: pl.Out[pl.Tensor[[64, 64], pl.FP32]],
        ) -> pl.Tensor[[64, 64], pl.FP32]:
            prior_a = pl.load(input_a, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _used_a = pl.add(prior_a, prior_a)
            prior_b = pl.load(input_b, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            _used_b = pl.add(prior_b, prior_b)
            _later_a = pl.load(input_c, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            later_b = pl.load(input_d, [0, 0], [64, 64], target_memory=pl.Mem.Vec)
            return pl.store(later_b, [0, 0], output)

    first = _plan_with_dsa_rp(Before)
    second = _plan_with_dsa_rp(Before)
    ir.assert_structural_equal(first, second)

    edges = _recognized_edges(Before)
    assert edges == _recognized_edges(Before)
    ranges = _tile_ranges(first)
    for prior in ("prior_a", "prior_b"):
        for later in ("_later_a", "later_b"):
            assert (prior, later, 1) in edges
            assert not _overlap(ranges[prior], ranges[later])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
