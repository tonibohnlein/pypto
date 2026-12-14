# Copyright (c) PyPTO Contributors.
# This program is free software, you can redistribute it and/or modify it under the terms and conditions of
# CANN Open Software License Agreement Version 2.0 (the "License").
# Please refer to the License for details. You may not use this file except in compliance with the License.
# THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
# INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
# See LICENSE in the root of the software repository for the full text of the License.
# -----------------------------------------------------------------------------------------------------------

"""Materialize explicitly declared CHIP entry-value parameters before task outlining."""

from pypto.pypto_core import DataType, ir, passes
from pypto.pypto_core import backend as backend_core

from .op import tensor

ENTRY_VALUE_PARAMS = "entry_value_params"


_VIEWS = {"tensor.slice", "tensor.reshape", "tensor.view", "tensor.reinterpret_view", "tensor.transpose"}


class _ViewAliases(ir.IRVisitor):
    """Overapproximate storage aliases, including reassignments on different paths."""

    def __init__(self, formal: ir.Var, body: ir.Stmt) -> None:
        super().__init__()
        self.successors: dict[ir.Var, list[ir.Var]] = {}
        self.visit_stmt(body)
        self.aliases = {formal}
        pending = [formal]
        while pending:
            for var in self.successors.get(pending.pop(), []):
                if var not in self.aliases:
                    self.aliases.add(var)
                    pending.append(var)

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        src = op.value
        if isinstance(src, ir.Call) and not isinstance(src.op, ir.GlobalVar) and src.op.name in _VIEWS:
            src = src.args[0]
        if isinstance(src, ir.Var):
            self.successors.setdefault(src, []).append(op.var)
        super().visit_assign_stmt(op)


class _ReadOnlyUses(ir.IRVisitor):
    """Qualify input uses through views and calls. Unknown uses can write or escape."""

    def __init__(self, program: ir.Program) -> None:
        super().__init__()
        self.program = program
        self.aliases: set[ir.Var] = set()
        self.checked: set[tuple[str, ir.Var]] = set()
        self.active: set[tuple[str, ir.Var]] = set()

    def check(self, func: ir.Function, formal: ir.Var) -> None:
        key = (func.name, formal)
        if key in self.checked:
            return
        if key in self.active or func.requires_runtime_binding:
            raise ValueError("entry_value_params cannot verify recursive or external uses")
        self.active.add(key)
        self.aliases = _ViewAliases(formal, func.body).aliases
        self._metadata(func.attrs)
        self.visit_stmt(func.body)
        self.active.remove(key)
        self.checked.add(key)

    def visit_inline_stmt(self, op: ir.InlineStmt) -> None:
        raise ValueError("entry_value_params cannot verify read-only uses in opaque inline code")

    def visit_var_like(self, op: ir.Var) -> None:
        if op in self.aliases:
            raise ValueError(f"entry_value_params cannot verify read-only use of {op.name_hint!r}")
        super().visit_var_like(op)

    def visit_assign_stmt(self, op: ir.AssignStmt) -> None:
        src = op.value
        if isinstance(src, ir.Var) and src in self.aliases:
            return
        if (
            isinstance(src, ir.Call)
            and not isinstance(src.op, ir.GlobalVar)
            and src.op.name in _VIEWS
            and src.args[0] in self.aliases
        ):
            self._metadata(src.attrs)
            self._metadata(src.kwargs)
            for arg in src.args[1:]:
                self.visit_expr(arg)
            return
        self.visit_expr(src)

    def _operand(self, expr: ir.Expr) -> None:
        # Re-enter nested calls explicitly. A default C++ visitor traversal
        # from a Python visit_call override can bypass that same override.
        if isinstance(expr, ir.Call):
            self._arguments(expr)
        elif isinstance(expr, ir.Submit):
            self.visit_submit(expr)
        else:
            self.visit_expr(expr)

    def _metadata(self, value: object) -> None:
        if isinstance(value, ir.Expr):
            self._operand(value)
        elif isinstance(value, dict):
            for item in value.values():
                self._metadata(item)
        elif isinstance(value, (tuple, list)):
            for item in value:
                self._metadata(item)

    def _arguments(self, op: ir.Call | ir.Submit) -> None:
        self._metadata(op.attrs)
        self._metadata(op.kwargs)
        callee = self.program.get_function(op.op.name) if isinstance(op.op, ir.GlobalVar) else None
        for i, arg in enumerate(op.args):
            if isinstance(arg, ir.Var) and arg in self.aliases:
                if (
                    i == 0
                    and not isinstance(op.op, ir.GlobalVar)
                    and op.op.name in {"tensor.read", "tensor.dim"}
                ):
                    continue
                if callee and i < len(callee.params) and callee.param_directions[i] == ir.ParamDirection.In:
                    child = _ReadOnlyUses(self.program)
                    child.checked, child.active = self.checked, self.active
                    child.check(callee, callee.params[i])
                    continue
            self._operand(arg)

    def visit_call(self, op: ir.Call) -> None:
        self._arguments(op)

    def visit_submit(self, op: ir.Submit) -> None:
        self._arguments(op)
        if op.core_num is not None:
            self._operand(op.core_num)
        for dep in op.deps:
            self._operand(dep)


def prepare_entry_values(program: ir.Program, backend: backend_core.Backend) -> ir.Program:
    annotated = [f for f in program.functions.values() if ENTRY_VALUE_PARAMS in f.attrs]
    if not annotated:
        return program
    ctx = passes.PassContext.current()
    if not backend.has_capability("ascend.tensormap_entry_values") or (
        ctx and ctx.get_runtime() != passes.RuntimeKind.TENSORMAP_AND_RINGBUFFER
    ):
        raise ValueError("entry_value_params requires A2/A3 TensorMap execution")
    roots = [
        f
        for f in program.functions.values()
        if f.func_type == ir.FunctionType.Orchestration
        or (f.level == ir.Level.CHIP and f.role == ir.Role.Orchestrator)
    ]
    if len(annotated) != 1 or len(roots) != 1 or annotated[0] != roots[0]:
        raise ValueError("entry_value_params requires a single external CHIP entry")
    root = roots[0]
    attrs = dict(root.attrs)
    names = attrs.pop(ENTRY_VALUE_PARAMS)
    if not isinstance(names, str) or not names.split() or len(set(names.split())) != len(names.split()):
        raise ValueError("entry_value_params requires distinct space-separated input formal names")
    if root.level != ir.Level.CHIP or root.role != ir.Role.Orchestrator or root.requires_runtime_binding:
        raise ValueError("entry_value_params requires an implemented CHIP entry")
    params = {p.name_hint: (p, d) for p, d in zip(root.params, root.param_directions, strict=True)}
    if len(params) != len(root.params):
        raise ValueError("entry_value_params requires unique formal names")
    span = root.span
    if any(f.level == ir.Level.HOST for f in program.functions.values()):
        raise ValueError("entry_value_params requires an external single-chip entry")
    checker = _ReadOnlyUses(program)
    used = set(params) | {v.name_hint for v in ir.collect_def_vars(root.body)}
    for param in root.params:
        if isinstance(param.type, ir.ShapedType):
            used.update(dim.name_hint for dim in param.type.shape if isinstance(dim, ir.Var))

    def fresh(base: str, ty: ir.Type) -> ir.Var:
        name = base
        suffix = 0
        while name in used:
            suffix += 1
            name = f"{base}_{suffix}"
        used.add(name)
        return ir.Var(name, ty, span)

    statements: list[ir.Stmt] = []
    replacements = []
    for name in names.split():
        if name not in params:
            raise ValueError(f"Unknown entry-value formal {name!r}")
        param, direction = params[name]
        ty = param.type
        if (
            direction != ir.ParamDirection.In
            or type(ty) is not ir.TensorType
            or ty.dtype != DataType.INT32
            or len(ty.shape) != 1
            or ty.tensor_view is not None
        ):
            raise ValueError(f"entry_value_params requires a plain rank-one int32 input: {name}")
        extent = ty.shape[0]
        if not (
            (isinstance(extent, ir.ConstInt) and 0 < extent.value < (1 << 32))
            or (type(extent) is ir.Var and extent.unique_id not in {p.unique_id for p in root.params})
        ):
            raise ValueError(f"entry_value_params requires a static extent or entry tensor dimension: {name}")
        checker.check(root, param)
        create = tensor.create(ty.shape, ty.dtype, span=span)
        private = fresh(f"{name}_entry_value", create.type)
        index = fresh(f"{name}_copy_index", ir.ScalarType(DataType.INDEX))
        read = tensor.read(param, [index], span)
        value = fresh(f"{name}_copy_value", read.type)
        copy = ir.ControlFlowBody(
            [
                ir.AssignStmt(value, read, span),
                ir.EvalStmt(tensor.write(private, [index], value, span), span),
            ],
            [],
            span,
        )
        statements.extend(
            [
                ir.AssignStmt(private, create, span),
                ir.ForStmt(
                    index,
                    ir.ConstInt(0, DataType.INDEX, span),
                    ty.shape[0],
                    ir.ConstInt(1, DataType.INDEX, span),
                    [],
                    copy,
                    [],
                    span,
                ),
            ]
        )
        replacements.append((param, private))
    body = ir.substitute_stmt(root.body, replacements)
    statements.extend(body.stmts if isinstance(body, ir.SeqStmts) else [body])
    prepared = ir.Function(
        root.name,
        list(zip(root.params, root.param_directions, strict=True)),
        root.return_types,
        ir.SeqStmts(statements, span),
        span,
        type=root.func_type,
        level=root.level,
        role=root.role,
        attrs=attrs,
        ir_stage=root.ir_stage,
    )
    return ir.Program(
        [prepared if f == root else f for f in program.functions.values()], program.name, program.span
    )
