"""Scalar expression DAG, UFL AST lowering, dependency tagging, and symbolic factorization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Any

import basix
import ufl
from ufl.algebra import Abs, Division, Power, Product, Sum
from ufl.classes import (
    EQ,
    GE,
    GT,
    LE,
    LT,
    NE,
    Argument,
    CellEdgeVectors,
    CellFacetJacobian,
    CellVertices,
    CellVolume,
    Coefficient,
    ComponentTensor,
    Conditional,
    Constant,
    FacetArea,
    Identity,
    Indexed,
    IndexSum,
    Jacobian,
    JacobianDeterminant,
    JacobianInverse,
    ListTensor,
    MaxValue,
    MinValue,
    NegativeRestricted,
    PermutationSymbol,
    PositiveRestricted,
    QuadratureWeight,
    ReferenceCellVolume,
    ReferenceFacetVolume,
    ReferenceGrad,
    ReferenceNormal,
    ReferenceValue,
    ScalarValue,
    SpatialCoordinate,
    Variable,
    Zero,
)
from ufl.mathfunctions import Cos, Exp, Ln, Sin, Sqrt, Tan

from cufem.cufc.frontend.ufl_analysis import FormSpec


class DependencyKind(IntEnum):
    """Execution-frequency dependency tier of a scalar DAG node (ordered by volatility)."""

    CONSTANT = 0  # Literals and ufl.Constant (grid-wide invariant)
    PIECEWISE = 1  # Cell-constant (e.g., affine J, J^-1, detJ)
    QDATA_INVARIANT = 2  # Varies per qpoint, independent of action vector x & arguments
    VARYING = 3  # Depends on action vector x or test/trial arguments at qpoints


class OpKind(IntEnum):
    """Primitive scalar DAG operations and modified FEM terminals."""

    # Terminals
    LITERAL = 0
    CONSTANT = 1
    QUAD_WEIGHT = 2
    JACOBIAN = 3
    JACOBIAN_INV = 4
    JACOBIAN_DET = 5
    SPATIAL_COORD = 6
    COEFF_VAL = 7
    COEFF_GRAD = 8
    ARG_VAL = 9
    ARG_GRAD = 10
    REF_NORMAL = 11
    CELL_FACET_JAC = 12
    CELL_VERTEX = 13
    QDATA_LOAD = 14

    # Arithmetic
    ADD = 20
    SUB = 21
    MUL = 22
    DIV = 23
    NEG = 24
    POW = 25

    # Math intrinsics
    ABS = 30
    SQRT = 31
    SIN = 32
    COS = 33
    TAN = 34
    EXP = 35
    LOG = 36
    MIN = 37
    MAX = 38

    # Comparisons & conditionals
    EQ = 40
    NE = 41
    LT = 42
    LE = 43
    GT = 44
    GE = 45
    COND = 46


_OP_FLOPS: dict[OpKind, int] = {
    OpKind.ADD: 1,
    OpKind.SUB: 1,
    OpKind.MUL: 1,
    OpKind.NEG: 1,
    OpKind.ABS: 1,
    OpKind.MIN: 1,
    OpKind.MAX: 1,
    OpKind.COND: 1,
    OpKind.DIV: 4,
    OpKind.SQRT: 4,
    OpKind.POW: 8,
    OpKind.SIN: 8,
    OpKind.COS: 8,
    OpKind.TAN: 8,
    OpKind.EXP: 8,
    OpKind.LOG: 8,
}

_TERMINAL_OPS: frozenset[OpKind] = frozenset(
    {
        OpKind.LITERAL,
        OpKind.CONSTANT,
        OpKind.QUAD_WEIGHT,
        OpKind.JACOBIAN,
        OpKind.JACOBIAN_INV,
        OpKind.JACOBIAN_DET,
        OpKind.SPATIAL_COORD,
        OpKind.COEFF_VAL,
        OpKind.COEFF_GRAD,
        OpKind.ARG_VAL,
        OpKind.ARG_GRAD,
        OpKind.REF_NORMAL,
        OpKind.CELL_FACET_JAC,
        OpKind.CELL_VERTEX,
        OpKind.QDATA_LOAD,
    }
)


@dataclass(frozen=True, slots=True)
class ScalarNode:
    """Single immutable node in a deduplicated scalar expression DAG."""

    id: int
    op: OpKind
    args: tuple[int, ...] = ()
    value: float | None = None
    meta: tuple[Any, ...] = ()
    dep: DependencyKind = DependencyKind.CONSTANT
    side: int = 0  # 0 = unrestricted or '+' side, 1 = '-' side (interior facets)

    @property
    def is_terminal(self) -> bool:
        return self.op in _TERMINAL_OPS


class ScalarGraph:
    """Deduplicated scalar expression DAG with algebraic simplification and differentiation."""

    def __init__(self, scalar_bytes: int = 8) -> None:
        self.scalar_bytes = scalar_bytes
        self._nodes: list[ScalarNode] = []
        self._lookup: dict[tuple[Any, ...], int] = {}

    @property
    def nodes(self) -> tuple[ScalarNode, ...]:
        return tuple(self._nodes)

    def __len__(self) -> int:
        return len(self._nodes)

    def node(self, node_id: int) -> ScalarNode:
        return self._nodes[node_id]

    def literal(self, value: float) -> int:
        val = float(value)
        if val == 0.0:
            val = 0.0  # normalize -0.0
        return self._intern(OpKind.LITERAL, (), val, (), DependencyKind.CONSTANT)

    def terminal(
        self,
        op: OpKind,
        meta: tuple[Any, ...],
        dep: DependencyKind,
        side: int = 0,
    ) -> int:
        if op not in _TERMINAL_OPS or op == OpKind.LITERAL:
            raise ValueError(f"Expected non-literal terminal op, got {op}")
        return self._intern(op, (), None, meta, dep, side)

    def op(self, kind: OpKind, *arg_ids: int) -> int:
        """Create (or reuse) an operation node with constant folding and algebraic identities.

        Note: For ``OpKind.DIV``, the reciprocal CSE rewrite ``a / b -> a * (1 / b)`` assumes
        runtime denominators ``b`` lie within the normal floating-point range where ``1 / b``
        neither overflows to ``±Inf`` nor underflows to ``0.0``. Literal denominators outside
        the normal finite range of ``self.scalar_bytes`` are kept as ``DIV`` without folding.
        """
        if kind == OpKind.NEG:
            (a,) = arg_ids
            na = self._nodes[a]
            if na.op == OpKind.LITERAL and na.value is not None:
                return self.literal(-na.value)
            if na.op == OpKind.NEG:
                return na.args[0]
            return self._intern(OpKind.NEG, (a,), None, (), na.dep)

        if kind == OpKind.ADD:
            a, b = arg_ids
            na, nb = self._nodes[a], self._nodes[b]
            if na.op == OpKind.LITERAL and na.value == 0.0:
                return b
            if nb.op == OpKind.LITERAL and nb.value == 0.0:
                return a
            if na.op == OpKind.LITERAL and nb.op == OpKind.LITERAL:
                assert na.value is not None and nb.value is not None
                return self.literal(na.value + nb.value)
            pair = (a, b) if a <= b else (b, a)
            return self._intern(OpKind.ADD, pair, None, (), max(na.dep, nb.dep))

        if kind == OpKind.SUB:
            a, b = arg_ids
            na, nb = self._nodes[a], self._nodes[b]
            if nb.op == OpKind.LITERAL and nb.value == 0.0:
                return a
            if na.op == OpKind.LITERAL and na.value == 0.0:
                return self.op(OpKind.NEG, b)
            if a == b:
                return self.literal(0.0)
            if na.op == OpKind.LITERAL and nb.op == OpKind.LITERAL:
                assert na.value is not None and nb.value is not None
                return self.literal(na.value - nb.value)
            return self._intern(OpKind.SUB, (a, b), None, (), max(na.dep, nb.dep))

        if kind == OpKind.MUL:
            a, b = arg_ids
            na, nb = self._nodes[a], self._nodes[b]
            if (na.op == OpKind.LITERAL and na.value == 0.0) or (
                nb.op == OpKind.LITERAL and nb.value == 0.0
            ):
                return self.literal(0.0)
            if na.op == OpKind.LITERAL and na.value == 1.0:
                return b
            if nb.op == OpKind.LITERAL and nb.value == 1.0:
                return a
            if na.op == OpKind.LITERAL and na.value == -1.0:
                return self.op(OpKind.NEG, b)
            if nb.op == OpKind.LITERAL and nb.value == -1.0:
                return self.op(OpKind.NEG, a)
            if na.op == OpKind.LITERAL and nb.op == OpKind.LITERAL:
                assert na.value is not None and nb.value is not None
                return self.literal(na.value * nb.value)
            pair = (a, b) if a <= b else (b, a)
            return self._intern(OpKind.MUL, pair, None, (), max(na.dep, nb.dep))

        if kind == OpKind.DIV:
            a, b = arg_ids
            na, nb = self._nodes[a], self._nodes[b]
            if na.op == OpKind.LITERAL and na.value == 0.0:
                return self.literal(0.0)
            if nb.op == OpKind.LITERAL and nb.value == 1.0:
                return a
            if na.op == OpKind.LITERAL and nb.op == OpKind.LITERAL:
                assert na.value is not None and nb.value is not None
                return self.literal(na.value / nb.value)
            if nb.op == OpKind.LITERAL and nb.value is not None and nb.value != 0.0:
                if self.scalar_bytes == 4:
                    min_normal, max_finite = 1.1754943508222875e-38, 3.4028234663852886e38
                else:
                    min_normal, max_finite = 2.2250738585072014e-308, 1.7976931348623157e308
                abs_b = abs(nb.value)
                if min_normal <= abs_b <= max_finite:
                    inv = 1.0 / nb.value
                    if math.isfinite(inv) and min_normal <= abs(inv) <= max_finite:
                        return self.op(OpKind.MUL, a, self.literal(inv))
                return self._intern(OpKind.DIV, (a, b), None, (), max(na.dep, nb.dep))
            if na.op == OpKind.LITERAL and na.value == 1.0:
                return self._intern(OpKind.DIV, (a, b), None, (), max(na.dep, nb.dep))
            if na.op == OpKind.LITERAL and na.value == -1.0:
                inv_b = self._intern(OpKind.DIV, (self.literal(1.0), b), None, (), nb.dep)
                return self.op(OpKind.NEG, inv_b)
            inv_b = self._intern(OpKind.DIV, (self.literal(1.0), b), None, (), nb.dep)
            return self.op(OpKind.MUL, a, inv_b)

        if kind == OpKind.POW:
            a, b = arg_ids
            na, nb = self._nodes[a], self._nodes[b]
            if nb.op == OpKind.LITERAL and nb.value == 0.0:
                return self.literal(1.0)
            if nb.op == OpKind.LITERAL and nb.value == 1.0:
                return a
            if nb.op == OpKind.LITERAL and nb.value == 2.0:
                return self.op(OpKind.MUL, a, a)
            if na.op == OpKind.LITERAL and nb.op == OpKind.LITERAL:
                assert na.value is not None and nb.value is not None
                return self.literal(na.value**nb.value)
            return self._intern(OpKind.POW, (a, b), None, (), max(na.dep, nb.dep))

        if kind == OpKind.ABS:
            (a,) = arg_ids
            na = self._nodes[a]
            if na.op == OpKind.LITERAL and na.value is not None:
                return self.literal(abs(na.value))
            return self._intern(OpKind.ABS, (a,), None, (), na.dep)

        if kind == OpKind.COND:
            cond, t_val, f_val = arg_ids
            if t_val == f_val:
                return t_val
            dep = max(self._nodes[cond].dep, self._nodes[t_val].dep, self._nodes[f_val].dep)
            return self._intern(OpKind.COND, (cond, t_val, f_val), None, (), dep)

        dep = max((self._nodes[i].dep for i in arg_ids), default=DependencyKind.CONSTANT)
        return self._intern(kind, tuple(arg_ids), None, (), dep)

    def _intern(
        self,
        op: OpKind,
        args: tuple[int, ...],
        value: float | None,
        meta: tuple[Any, ...],
        dep: DependencyKind,
        side: int = 0,
    ) -> int:
        key = (op, args, value, meta, side)
        existing = self._lookup.get(key)
        if existing is not None:
            return existing
        node_id = len(self._nodes)
        node = ScalarNode(
            id=node_id, op=op, args=args, value=value, meta=meta, dep=dep, side=side
        )
        self._nodes.append(node)
        self._lookup[key] = node_id
        return node_id

    def find_terminals(self, op: OpKind) -> list[ScalarNode]:
        """Return all terminal nodes of a given ``OpKind`` in insertion order."""
        return [n for n in self._nodes if n.op == op]

    def is_zero(self, node_id: int) -> bool:
        n = self._nodes[node_id]
        return n.op == OpKind.LITERAL and n.value == 0.0


def _flatten_index(idx: tuple[int, ...], shape: tuple[int, ...]) -> int:
    if not shape:
        return 0
    flat = 0
    stride = 1
    for i, dim in zip(reversed(idx), reversed(shape), strict=True):
        flat += i * stride
        stride *= dim
    return flat


class _UFLScalarLowerer:
    """Recursively lowers a scalar-valued UFL integrand into a ``ScalarGraph``."""

    def __init__(self, graph: ScalarGraph, form_spec: FormSpec) -> None:
        self.graph = graph
        self.spec = form_spec
        self._coeff_map: dict[Any, int] = {
            c: idx for idx, c in enumerate(form_spec.coefficients)
        }
        self._const_map: dict[Any, int] = {}
        const_offset = 0
        for c in form_spec.constants:
            self._const_map[c] = const_offset
            const_offset += math.prod(int(s) for s in c.ufl_shape)
        self._cell_edges: list[list[int]] = [
            list(e) for e in basix.topology(form_spec.cell_type)[1]
        ]
        self._ref_cell_vol: float = float(basix.cell.volume(form_spec.cell_type))
        ft = basix.cell.sub_entity_type(
            form_spec.cell_type, form_spec.topological_dimension - 1, 0
        )
        self._ref_facet_vol: float = (
            1.0 if ft == basix.CellType.point else float(basix.cell.volume(ft))
        )

    def lower(self, expr: Any, index_env: dict[Any, int] | None = None) -> int:
        env = index_env if index_env is not None else {}
        return self._eval_scalar(expr, env, side=0)

    def _eval_indexed(
        self,
        expr: Any,
        indices: tuple[int, ...],
        env: dict[Any, int],
        side: int = 0,
    ) -> int:
        if isinstance(expr, Zero):
            return self.graph.literal(0.0)

        if isinstance(expr, PositiveRestricted):
            return self._eval_indexed(expr.ufl_operands[0], indices, env, side=0)

        if isinstance(expr, NegativeRestricted):
            return self._eval_indexed(expr.ufl_operands[0], indices, env, side=1)

        if isinstance(expr, Variable):
            return self._eval_indexed(expr.ufl_operands[0], indices, env, side=side)

        if isinstance(expr, Identity):
            return self.graph.literal(1.0 if indices[0] == indices[1] else 0.0)

        if isinstance(expr, PermutationSymbol):
            if len(set(indices)) < len(indices):
                return self.graph.literal(0.0)
            inversions = sum(
                1
                for i in range(len(indices))
                for j in range(i + 1, len(indices))
                if indices[i] > indices[j]
            )
            return self.graph.literal(-1.0 if inversions % 2 else 1.0)

        if isinstance(expr, ComponentTensor):
            sub_expr, multi_idx = expr.ufl_operands
            n_bind = len(multi_idx)
            new_env = dict(env)
            for idx_obj, val in zip(multi_idx, indices[:n_bind], strict=True):
                new_env[idx_obj] = val
            remaining = indices[n_bind:]
            if remaining:
                return self._eval_indexed(sub_expr, remaining, new_env, side=side)
            return self._eval_scalar(sub_expr, new_env, side=side)

        if isinstance(expr, ListTensor):
            sub: Any = expr
            consumed = 0
            while isinstance(sub, ListTensor) and consumed < len(indices):
                sub = sub.ufl_operands[indices[consumed]]
                consumed += 1
            remaining = indices[consumed:]
            if remaining:
                return self._eval_indexed(sub, remaining, env, side=side)
            return self._eval_scalar(sub, env, side=side)

        if isinstance(expr, Jacobian):
            row, col = indices
            dep = (
                DependencyKind.PIECEWISE if self.spec.is_affine else DependencyKind.QDATA_INVARIANT
            )
            return self.graph.terminal(OpKind.JACOBIAN, (row, col), dep, side=side)

        if isinstance(expr, JacobianInverse):
            row, col = indices
            dep = (
                DependencyKind.PIECEWISE if self.spec.is_affine else DependencyKind.QDATA_INVARIANT
            )
            return self.graph.terminal(OpKind.JACOBIAN_INV, (row, col), dep, side=side)

        if isinstance(expr, ReferenceNormal):
            (axis,) = indices
            return self.graph.terminal(
                OpKind.REF_NORMAL, (axis,), DependencyKind.PIECEWISE, side=side
            )

        if isinstance(expr, CellFacetJacobian):
            row, col = indices
            return self.graph.terminal(
                OpKind.CELL_FACET_JAC, (row, col), DependencyKind.PIECEWISE, side=side
            )

        if isinstance(expr, CellVertices):
            v_idx, comp = indices
            return self.graph.terminal(
                OpKind.CELL_VERTEX, (int(v_idx), int(comp)), DependencyKind.PIECEWISE, side=side
            )

        if isinstance(expr, CellEdgeVectors):
            e_idx, comp = indices
            v0, v1 = self._cell_edges[int(e_idx)]
            v_end = self.graph.terminal(
                OpKind.CELL_VERTEX, (int(v1), int(comp)), DependencyKind.PIECEWISE, side=side
            )
            v_start = self.graph.terminal(
                OpKind.CELL_VERTEX, (int(v0), int(comp)), DependencyKind.PIECEWISE, side=side
            )
            return self.graph.op(OpKind.SUB, v_end, v_start)

        if isinstance(expr, SpatialCoordinate):
            (comp,) = indices
            return self.graph.terminal(
                OpKind.SPATIAL_COORD, (comp,), DependencyKind.QDATA_INVARIANT, side=side
            )

        if isinstance(expr, Constant):
            c_idx = self._const_map[expr]
            flat = _flatten_index(indices, tuple(int(s) for s in expr.ufl_shape))
            return self.graph.terminal(OpKind.CONSTANT, (c_idx, flat), DependencyKind.CONSTANT)

        if isinstance(expr, ReferenceValue):
            (inner,) = expr.ufl_operands
            return self._lower_ref_terminal(inner, indices, deriv_axis=None, side=side)

        if isinstance(expr, ReferenceGrad):
            (inner,) = expr.ufl_operands
            deriv_axis = indices[-1]
            comp_indices = indices[:-1]
            while isinstance(
                inner, (PositiveRestricted, NegativeRestricted, ReferenceValue, Variable)
            ):
                if isinstance(inner, PositiveRestricted):
                    side = 0
                elif isinstance(inner, NegativeRestricted):
                    side = 1
                inner = inner.ufl_operands[0]
            return self._lower_ref_terminal(
                inner, comp_indices, deriv_axis=deriv_axis, side=side
            )

        if isinstance(expr, (Coefficient, Argument)):
            return self._lower_ref_terminal(expr, indices, deriv_axis=None, side=side)

        if isinstance(expr, Sum):
            acc = self.graph.literal(0.0)
            for op in expr.ufl_operands:
                acc = self.graph.op(OpKind.ADD, acc, self._eval_indexed(op, indices, env, side))
            return acc

        if isinstance(expr, Product):
            a, b = expr.ufl_operands
            a_val = (
                self._eval_scalar(a, env, side)
                if not a.ufl_shape
                else self._eval_indexed(a, indices, env, side)
            )
            b_val = (
                self._eval_scalar(b, env, side)
                if not b.ufl_shape
                else self._eval_indexed(b, indices, env, side)
            )
            return self.graph.op(OpKind.MUL, a_val, b_val)

        if isinstance(expr, Division):
            a, b = expr.ufl_operands
            a_val = (
                self._eval_scalar(a, env, side)
                if not a.ufl_shape
                else self._eval_indexed(a, indices, env, side)
            )
            return self.graph.op(OpKind.DIV, a_val, self._eval_scalar(b, env, side))

        raise NotImplementedError(
            f"Unsupported indexed UFL expression {type(expr).__name__}: {expr!r}"
        )

    def _lower_ref_terminal(
        self,
        leaf: Any,
        comp_indices: tuple[int, ...],
        deriv_axis: int | None,
        side: int = 0,
    ) -> int:
        while isinstance(leaf, (PositiveRestricted, NegativeRestricted, ReferenceValue, Variable)):
            if isinstance(leaf, PositiveRestricted):
                side = 0
            elif isinstance(leaf, NegativeRestricted):
                side = 1
            leaf = leaf.ufl_operands[0]

        vshape = tuple(int(s) for s in leaf.ufl_shape)
        comp = _flatten_index(comp_indices, vshape)

        if isinstance(leaf, Argument):
            arg_num = int(leaf.number())
            if deriv_axis is None:
                return self.graph.terminal(
                    OpKind.ARG_VAL, (arg_num, comp), DependencyKind.VARYING, side=side
                )
            return self.graph.terminal(
                OpKind.ARG_GRAD,
                (arg_num, comp, int(deriv_axis)),
                DependencyKind.VARYING,
                side=side,
            )

        if isinstance(leaf, Coefficient):
            c_idx = self._coeff_map[leaf]
            is_act = self.spec.action_coefficient_index == c_idx
            dep = DependencyKind.VARYING if is_act else DependencyKind.QDATA_INVARIANT
            if deriv_axis is None:
                return self.graph.terminal(OpKind.COEFF_VAL, (c_idx, comp), dep, side=side)
            return self.graph.terminal(
                OpKind.COEFF_GRAD, (c_idx, comp, int(deriv_axis)), dep, side=side
            )

        raise NotImplementedError(f"Unsupported reference terminal leaf: {type(leaf).__name__}")

    def _eval_scalar(self, expr: Any, env: dict[Any, int], side: int = 0) -> int:
        if isinstance(expr, Zero):
            return self.graph.literal(0.0)

        if isinstance(expr, PositiveRestricted):
            return self._eval_scalar(expr.ufl_operands[0], env, side=0)

        if isinstance(expr, NegativeRestricted):
            return self._eval_scalar(expr.ufl_operands[0], env, side=1)

        if isinstance(expr, Variable):
            return self._eval_scalar(expr.ufl_operands[0], env, side=side)

        if isinstance(expr, ScalarValue):
            return self.graph.literal(float(expr))

        if isinstance(expr, QuadratureWeight):
            return self.graph.terminal(OpKind.QUAD_WEIGHT, (), DependencyKind.QDATA_INVARIANT)

        if isinstance(expr, JacobianDeterminant):
            dep = (
                DependencyKind.PIECEWISE if self.spec.is_affine else DependencyKind.QDATA_INVARIANT
            )
            return self.graph.terminal(OpKind.JACOBIAN_DET, (), dep, side=side)

        if isinstance(expr, ReferenceCellVolume):
            return self.graph.literal(self._ref_cell_vol)

        if isinstance(expr, ReferenceFacetVolume):
            return self.graph.literal(self._ref_facet_vol)

        if isinstance(expr, CellVolume):
            if self.spec.cell_type == basix.CellType.quadrilateral:
                gdim = self.spec.geometric_dimension
                d1 = [
                    self.graph.op(
                        OpKind.SUB,
                        self.graph.terminal(
                            OpKind.CELL_VERTEX, (3, r), DependencyKind.PIECEWISE, side=side
                        ),
                        self.graph.terminal(
                            OpKind.CELL_VERTEX, (0, r), DependencyKind.PIECEWISE, side=side
                        ),
                    )
                    for r in range(gdim)
                ]
                d2 = [
                    self.graph.op(
                        OpKind.SUB,
                        self.graph.terminal(
                            OpKind.CELL_VERTEX, (2, r), DependencyKind.PIECEWISE, side=side
                        ),
                        self.graph.terminal(
                            OpKind.CELL_VERTEX, (1, r), DependencyKind.PIECEWISE, side=side
                        ),
                    )
                    for r in range(gdim)
                ]
                half = self.graph.literal(0.5)
                if gdim == 2:
                    cross = self.graph.op(
                        OpKind.SUB,
                        self.graph.op(OpKind.MUL, d1[0], d2[1]),
                        self.graph.op(OpKind.MUL, d1[1], d2[0]),
                    )
                    return self.graph.op(OpKind.MUL, half, self.graph.op(OpKind.ABS, cross))
                cx = self.graph.op(
                    OpKind.SUB,
                    self.graph.op(OpKind.MUL, d1[1], d2[2]),
                    self.graph.op(OpKind.MUL, d1[2], d2[1]),
                )
                cy = self.graph.op(
                    OpKind.SUB,
                    self.graph.op(OpKind.MUL, d1[2], d2[0]),
                    self.graph.op(OpKind.MUL, d1[0], d2[2]),
                )
                cz = self.graph.op(
                    OpKind.SUB,
                    self.graph.op(OpKind.MUL, d1[0], d2[1]),
                    self.graph.op(OpKind.MUL, d1[1], d2[0]),
                )
                n2 = self.graph.op(
                    OpKind.ADD,
                    self.graph.op(
                        OpKind.ADD,
                        self.graph.op(OpKind.MUL, cx, cx),
                        self.graph.op(OpKind.MUL, cy, cy),
                    ),
                    self.graph.op(OpKind.MUL, cz, cz),
                )
                return self.graph.op(OpKind.MUL, half, self.graph.op(OpKind.SQRT, n2))
            j_dep = (
                DependencyKind.PIECEWISE if self.spec.is_affine else DependencyKind.QDATA_INVARIANT
            )
            jdet = self.graph.terminal(OpKind.JACOBIAN_DET, (), j_dep, side=side)
            if self.spec.cell_type == basix.CellType.hexahedron:
                return self.graph.op(OpKind.ABS, jdet)
            return self.graph.op(
                OpKind.ABS,
                self.graph.op(OpKind.MUL, self.graph.literal(self._ref_cell_vol), jdet),
            )

        if isinstance(expr, FacetArea):
            j_dep = (
                DependencyKind.PIECEWISE if self.spec.is_affine else DependencyKind.QDATA_INVARIANT
            )
            if self.spec.cell_type == basix.CellType.quadrilateral:
                norm_sq = self.graph.literal(0.0)
                for r in range(self.spec.geometric_dimension):
                    tr = self.graph.literal(0.0)
                    for c in range(2):
                        j_rc = self.graph.terminal(OpKind.JACOBIAN, (r, c), j_dep, side=side)
                        cfj_c0 = self.graph.terminal(
                            OpKind.CELL_FACET_JAC, (c, 0), DependencyKind.PIECEWISE, side=side
                        )
                        tr = self.graph.op(OpKind.ADD, tr, self.graph.op(OpKind.MUL, j_rc, cfj_c0))
                    norm_sq = self.graph.op(
                        OpKind.ADD, norm_sq, self.graph.op(OpKind.MUL, tr, tr)
                    )
                return self.graph.op(OpKind.SQRT, norm_sq)
            if self.spec.cell_type == basix.CellType.hexahedron:
                t0: list[int] = []
                t1: list[int] = []
                for r in range(3):
                    s0 = self.graph.literal(0.0)
                    s1 = self.graph.literal(0.0)
                    for c in range(3):
                        j_rc = self.graph.terminal(OpKind.JACOBIAN, (r, c), j_dep, side=side)
                        cfj_c0 = self.graph.terminal(
                            OpKind.CELL_FACET_JAC, (c, 0), DependencyKind.PIECEWISE, side=side
                        )
                        cfj_c1 = self.graph.terminal(
                            OpKind.CELL_FACET_JAC, (c, 1), DependencyKind.PIECEWISE, side=side
                        )
                        s0 = self.graph.op(OpKind.ADD, s0, self.graph.op(OpKind.MUL, j_rc, cfj_c0))
                        s1 = self.graph.op(OpKind.ADD, s1, self.graph.op(OpKind.MUL, j_rc, cfj_c1))
                    t0.append(s0)
                    t1.append(s1)
                cx = self.graph.op(
                    OpKind.SUB,
                    self.graph.op(OpKind.MUL, t0[1], t1[2]),
                    self.graph.op(OpKind.MUL, t0[2], t1[1]),
                )
                cy = self.graph.op(
                    OpKind.SUB,
                    self.graph.op(OpKind.MUL, t0[2], t1[0]),
                    self.graph.op(OpKind.MUL, t0[0], t1[2]),
                )
                cz = self.graph.op(
                    OpKind.SUB,
                    self.graph.op(OpKind.MUL, t0[0], t1[1]),
                    self.graph.op(OpKind.MUL, t0[1], t1[0]),
                )
                norm_sq = self.graph.op(
                    OpKind.ADD,
                    self.graph.op(
                        OpKind.ADD,
                        self.graph.op(OpKind.MUL, cx, cx),
                        self.graph.op(OpKind.MUL, cy, cy),
                    ),
                    self.graph.op(OpKind.MUL, cz, cz),
                )
                return self.graph.op(OpKind.SQRT, norm_sq)
            raise NotImplementedError(
                f"FacetArea lowering not supported for cell type {self.spec.cell_type}."
            )

        if isinstance(expr, Constant):
            c_idx = self._const_map[expr]
            return self.graph.terminal(OpKind.CONSTANT, (c_idx, 0), DependencyKind.CONSTANT)

        if isinstance(expr, ReferenceValue):
            (inner,) = expr.ufl_operands
            return self._lower_ref_terminal(inner, (), deriv_axis=None, side=side)

        if isinstance(expr, (Coefficient, Argument)):
            return self._lower_ref_terminal(expr, (), deriv_axis=None, side=side)

        if isinstance(expr, Indexed):
            tensor_expr, multi_idx = expr.ufl_operands
            resolved: list[int] = []
            for idx_item in multi_idx:
                if isinstance(idx_item, ufl.core.multiindex.FixedIndex):
                    resolved.append(int(idx_item))
                else:
                    resolved.append(env[idx_item])
            return self._eval_indexed(tensor_expr, tuple(resolved), env, side=side)

        if isinstance(expr, IndexSum):
            summand, multi_idx = expr.ufl_operands
            (idx_obj,) = multi_idx
            dim = int(expr.dimension())
            acc = self.graph.literal(0.0)
            for k in range(dim):
                new_env = dict(env)
                new_env[idx_obj] = k
                acc = self.graph.op(OpKind.ADD, acc, self._eval_scalar(summand, new_env, side))
            return acc

        if isinstance(expr, Sum):
            acc = self.graph.literal(0.0)
            for operand in expr.ufl_operands:
                acc = self.graph.op(OpKind.ADD, acc, self._eval_scalar(operand, env, side))
            return acc

        if isinstance(expr, Product):
            a, b = expr.ufl_operands
            return self.graph.op(
                OpKind.MUL,
                self._eval_scalar(a, env, side),
                self._eval_scalar(b, env, side),
            )

        if isinstance(expr, Division):
            a, b = expr.ufl_operands
            return self.graph.op(
                OpKind.DIV,
                self._eval_scalar(a, env, side),
                self._eval_scalar(b, env, side),
            )

        if isinstance(expr, Power):
            a, b = expr.ufl_operands
            return self.graph.op(
                OpKind.POW,
                self._eval_scalar(a, env, side),
                self._eval_scalar(b, env, side),
            )

        if isinstance(expr, Abs):
            (a,) = expr.ufl_operands
            return self.graph.op(OpKind.ABS, self._eval_scalar(a, env, side))

        if isinstance(expr, Sqrt):
            (a,) = expr.ufl_operands
            return self.graph.op(OpKind.SQRT, self._eval_scalar(a, env, side))

        if isinstance(expr, Sin):
            (a,) = expr.ufl_operands
            return self.graph.op(OpKind.SIN, self._eval_scalar(a, env, side))

        if isinstance(expr, Cos):
            (a,) = expr.ufl_operands
            return self.graph.op(OpKind.COS, self._eval_scalar(a, env, side))

        if isinstance(expr, Tan):
            (a,) = expr.ufl_operands
            return self.graph.op(OpKind.TAN, self._eval_scalar(a, env, side))

        if isinstance(expr, Exp):
            (a,) = expr.ufl_operands
            return self.graph.op(OpKind.EXP, self._eval_scalar(a, env, side))

        if isinstance(expr, Ln):
            (a,) = expr.ufl_operands
            return self.graph.op(OpKind.LOG, self._eval_scalar(a, env, side))

        if isinstance(expr, MinValue):
            a, b = expr.ufl_operands
            return self.graph.op(
                OpKind.MIN,
                self._eval_scalar(a, env, side),
                self._eval_scalar(b, env, side),
            )

        if isinstance(expr, MaxValue):
            a, b = expr.ufl_operands
            return self.graph.op(
                OpKind.MAX,
                self._eval_scalar(a, env, side),
                self._eval_scalar(b, env, side),
            )

        if isinstance(expr, Conditional):
            cond, true_val, false_val = expr.ufl_operands
            return self.graph.op(
                OpKind.COND,
                self._eval_scalar(cond, env, side),
                self._eval_scalar(true_val, env, side),
                self._eval_scalar(false_val, env, side),
            )

        cmp_map: dict[type[Any], OpKind] = {
            EQ: OpKind.EQ,
            NE: OpKind.NE,
            LT: OpKind.LT,
            LE: OpKind.LE,
            GT: OpKind.GT,
            GE: OpKind.GE,
        }
        for cls, kind in cmp_map.items():
            if isinstance(expr, cls):
                a, b = expr.ufl_operands
                return self.graph.op(
                    kind,
                    self._eval_scalar(a, env, side),
                    self._eval_scalar(b, env, side),
                )

        raise NotImplementedError(
            f"Unsupported scalar UFL expression {type(expr).__name__}: {expr!r}"
        )


def build_scalar_graph(
    integrand: Any, form_spec: FormSpec, *, scalar_bytes: int = 8
) -> tuple[ScalarGraph, int]:
    """Lower a preprocessed UFL integrand into a deduplicated ``ScalarGraph`` and root ID."""
    graph = ScalarGraph(scalar_bytes=scalar_bytes)
    lowerer = _UFLScalarLowerer(graph, form_spec)
    root_id = lowerer.lower(integrand)
    return graph, root_id


def differentiate_wrt_terminal(graph: ScalarGraph, root_id: int, terminal_id: int) -> int:
    """Compute exact symbolic partial derivative ``d(root) / d(terminal)`` inside ``graph``.

    Used to factor linear test-function fluxes ``F_t`` (rank-1) and bilinear weights
    ``W_{t,s}`` (rank-2 diagonal) cleanly out of any UFL integrand DAG.
    """
    memo: dict[int, int] = {}

    def _diff(nid: int) -> int:
        if nid in memo:
            return memo[nid]
        if nid == terminal_id:
            res = graph.literal(1.0)
            memo[nid] = res
            return res

        n = graph.node(nid)
        if n.is_terminal:
            res = graph.literal(0.0)
        elif n.op == OpKind.NEG:
            res = graph.op(OpKind.NEG, _diff(n.args[0]))
        elif n.op == OpKind.ADD:
            res = graph.op(OpKind.ADD, _diff(n.args[0]), _diff(n.args[1]))
        elif n.op == OpKind.SUB:
            res = graph.op(OpKind.SUB, _diff(n.args[0]), _diff(n.args[1]))
        elif n.op == OpKind.MUL:
            a, b = n.args
            da, db = _diff(a), _diff(b)
            t1 = graph.op(OpKind.MUL, da, b)
            t2 = graph.op(OpKind.MUL, a, db)
            res = graph.op(OpKind.ADD, t1, t2)
        elif n.op == OpKind.DIV:
            a, b = n.args
            da, db = _diff(a), _diff(b)
            if graph.is_zero(db):
                res = graph.op(OpKind.DIV, da, b)
            else:
                num = graph.op(
                    OpKind.SUB,
                    graph.op(OpKind.MUL, da, b),
                    graph.op(OpKind.MUL, a, db),
                )
                den = graph.op(OpKind.MUL, b, b)
                res = graph.op(OpKind.DIV, num, den)
        elif n.op == OpKind.COND:
            cond, t_val, f_val = n.args
            res = graph.op(OpKind.COND, cond, _diff(t_val), _diff(f_val))
        else:
            # Test/trial arguments must enter linearly; any non-linear op cannot depend on them.
            if any(not graph.is_zero(_diff(c)) for c in n.args):
                raise ValueError(
                    f"Cannot linearly factor terminal {terminal_id} through nonlinear op {n.op}."
                )
            res = graph.literal(0.0)

        memo[nid] = res
        return res

    return _diff(root_id)


def prune_graph(graph: ScalarGraph, roots: tuple[int, ...]) -> tuple[ScalarGraph, tuple[int, ...]]:
    """Copy only nodes reachable from ``roots`` into a compact, topologically ordered graph."""
    new_graph = ScalarGraph(scalar_bytes=graph.scalar_bytes)
    old_to_new: dict[int, int] = {}

    def _copy(old_id: int) -> int:
        if old_id in old_to_new:
            return old_to_new[old_id]
        n = graph.node(old_id)
        if n.op == OpKind.LITERAL:
            assert n.value is not None
            new_id = new_graph.literal(n.value)
        elif n.is_terminal:
            new_id = new_graph.terminal(n.op, n.meta, n.dep, side=n.side)
        else:
            new_args = tuple(_copy(c) for c in n.args)
            new_id = new_graph.op(n.op, *new_args)
        old_to_new[old_id] = new_id
        return new_id

    new_roots = tuple(_copy(r) for r in roots)
    return new_graph, new_roots


def estimate_graph_flops(graph: ScalarGraph) -> int:
    """Return an analytical FLOP count for one evaluation of ``graph``."""
    return sum(_OP_FLOPS.get(n.op, 0) for n in graph.nodes)
