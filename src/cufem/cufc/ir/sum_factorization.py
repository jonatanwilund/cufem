"""Two-way GPU sum-factorization planner for quadrilateral and hexahedral elements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from cufem.cufc.frontend.basix_tables import TensorProductTable
from cufem.cufc.ir.gpu_ir import KernelIR


@dataclass(frozen=True, slots=True)
class CoeffSumFactPlan:
    """1D sum-factorization plan for one UFL Coefficient (forward ``B * u``)."""

    coeff_index: int
    is_action_coeff: bool
    num_components: int
    needs_value: bool
    needs_grad: bool
    tp: TensorProductTable
    is_collocated_identity: bool
    is_cell_constant: bool = False


@dataclass(frozen=True, slots=True)
class SumFactPlan:
    """Complete two-way GPU sum-factorization plan for a quad (2D) or hex (3D) ``KernelIR``.

    Plans:
      - Forward ``Coefficient`` interpolation (``B * u``) in ``O(p^(d+1))``
      - 1D-factorized coordinate Jacobian evaluation (avoids >64KB ND constant tables!)
      - Adjoint ``Argument`` integration (``B^T * F``) or diagonal contraction in ``O(p^(d+1))``
      - Padded shared-memory geometry to prevent bank conflicts on even inner dimensions.
    """

    dim: int  # 2 (quadrilateral) or 3 (hexahedron)
    q1d: int  # 1D quadrature points per axis
    p1d_test: int  # 1D test DOFs per axis
    m1d: int  # max(q1d, p1d_test, all coeff p1d)
    pad_m1d: int  # bank-conflict-padded inner stride (odd when m1d > 1)
    test_tp: TensorProductTable | None
    coord_tp: TensorProductTable
    coeff_plans: tuple[CoeffSumFactPlan, ...]
    test_needs_val: bool
    test_needs_grad: bool
    test_is_collocated_identity: bool
    is_diagonal: bool

    @property
    def threads_per_cell(self) -> int:
        """2D thread tile ``(m1d, m1d)`` per cell (sweeps over ``z`` in 3D)."""
        return self.m1d * self.m1d


def _pad_odd(n: int) -> int:
    return n + 1 if (n > 1 and n % 2 == 0) else n


def can_use_sum_factorization(ir: KernelIR) -> bool:
    """Return True if ``ir`` admits two-way tensor-product sum factorization on GPU."""
    coord_tp = ir.coord_table.tensor_product
    if coord_tp is None or coord_tp.dim not in (2, 3):
        return False
    if len(set(coord_tp.num_dofs_1d)) != 1 or len(set(coord_tp.num_q1d)) != 1:
        return False

    if ir.mode in ("scalar", "qdata_setup"):
        # Zero-coefficient scalar/setup forms have no B*u contraction: direct 1TPC is faster.
        if not ir.coeff_evals:
            return False
    else:
        if ir.test_table is None:
            return False
        test_tp = ir.test_table.tensor_product
        if test_tp is None or test_tp.dim not in (2, 3):
            return False
        # 3D hex block_diagonal with large block size (e.g. b >= 4) allocates up to 3*b^2 3D slabs;
        # fall back to the shared-memory-light cooperative simplex emitter in that regime.
        if ir.mode == "block_diagonal" and test_tp.dim == 3 and ir.test_table.block_size > 3:
            return False
        # Require isotropic 1D quadrature count across axes
        if len(set(test_tp.num_q1d)) != 1 or len(set(test_tp.num_dofs_1d)) != 1:
            return False

    for ce in ir.coeff_evals:
        ctp = ce.table.tensor_product
        if ctp is None:
            return False
        if len(set(ctp.num_dofs_1d)) != 1 or len(set(ctp.num_q1d)) != 1:
            return False
    return True


def plan_sum_factorization(ir: KernelIR) -> SumFactPlan | None:
    """Build a ``SumFactPlan`` for ``ir``, or return ``None`` if not eligible."""
    if not can_use_sum_factorization(ir):
        return None

    coord_tp = ir.coord_table.tensor_product
    assert coord_tp is not None
    test_tp = ir.test_table.tensor_product if ir.test_table is not None else None

    if ir.mode in ("scalar", "qdata_setup"):
        dim = coord_tp.dim
        q1d = coord_tp.num_q1d[0]
        p1d_test = 1
    else:
        assert test_tp is not None
        dim = test_tp.dim
        q1d = test_tp.num_q1d[0]
        p1d_test = test_tp.num_dofs_1d[0]

    coeff_plans: list[CoeffSumFactPlan] = []
    max_p1d = p1d_test
    for ce in ir.coeff_evals:
        ctp = ce.table.tensor_product
        assert ctp is not None
        max_p1d = max(max_p1d, ctp.num_dofs_1d[0])
        is_cell_const = (
            all(p == 1 for p in ctp.num_dofs_1d)
            and ce.needs_value
            and not ce.needs_grad
            and bool(np.allclose(ctp.basis_1d[0], 1.0, atol=1e-14))
        )
        coeff_plans.append(
            CoeffSumFactPlan(
                coeff_index=ce.coeff_index,
                is_action_coeff=ce.is_action_coeff,
                num_components=ce.num_components,
                needs_value=ce.needs_value,
                needs_grad=ce.needs_grad,
                tp=ctp,
                is_collocated_identity=ctp.is_collocated_identity,
                is_cell_constant=is_cell_const,
            )
        )

    m1d = max(q1d, max_p1d)
    pad_m1d = _pad_odd(m1d)

    is_diag = ir.mode in ("diagonal", "block_diagonal")
    if ir.mode in ("scalar", "qdata_setup"):
        test_needs_val = False
        test_needs_grad = False
        test_collocated = False
    elif is_diag:
        assert test_tp is not None
        test_needs_val = any(
            t.test_deriv_axis is None or t.trial_deriv_axis is None for t in ir.diagonal_terms
        )
        test_needs_grad = any(
            t.test_deriv_axis is not None or t.trial_deriv_axis is not None
            for t in ir.diagonal_terms
        )
        test_collocated = test_tp.is_collocated_identity
    else:
        assert test_tp is not None
        test_needs_val = any(f.deriv_axis is None for f in ir.fluxes)
        test_needs_grad = any(f.deriv_axis is not None for f in ir.fluxes)
        test_collocated = test_tp.is_collocated_identity

    return SumFactPlan(
        dim=dim,
        q1d=q1d,
        p1d_test=p1d_test,
        m1d=m1d,
        pad_m1d=pad_m1d,
        test_tp=test_tp,
        coord_tp=coord_tp,
        coeff_plans=tuple(coeff_plans),
        test_needs_val=test_needs_val,
        test_needs_grad=test_needs_grad,
        test_is_collocated_identity=test_collocated,
        is_diagonal=is_diag,
    )


def build_diagonal_1d_tables(
    tp: TensorProductTable,
) -> tuple[
    tuple[npt.NDArray[np.float64], ...],
    tuple[npt.NDArray[np.float64], ...],
    tuple[npt.NDArray[np.float64], ...],
]:
    """Compute per-axis 1D product tables ``(BB, BD, DD)`` for O(p^(d+1)) diagonal contraction."""
    bb = tuple(b * b for b in tp.basis_1d)
    bd = tuple(b * d for b, d in zip(tp.basis_1d, tp.deriv_1d, strict=True))
    dd = tuple(d * d for d in tp.deriv_1d)
    return bb, bd, dd
