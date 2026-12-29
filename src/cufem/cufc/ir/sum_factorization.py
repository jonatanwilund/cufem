"""Two-way GPU sum-factorization planner for quadrilateral and hexahedral elements."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from cufem.cufc.frontend.basix_tables import TensorProductTable
from cufem.cufc.ir.gpu_ir import CoeffEvalSpec, KernelIR

STATIC_SMEM_LIMIT_BYTES: int = 49152
DEFAULT_SMEM_TARGET_BYTES: int = 24576


def is_cell_constant_coeff(ce: CoeffEvalSpec) -> bool:
    """Return True if ``ce`` is a unit-valued DG0 cell-constant coefficient (value only)."""
    return (
        ce.table.scalar_num_dofs == 1
        and ce.needs_value
        and not ce.needs_grad
        and bool(np.allclose(ce.table.values, 1.0, atol=1e-14))
    )


def needs_geometry(ir: KernelIR) -> bool:
    """Return True if ``ir`` requires cell coordinate nodes in shared memory / registers."""
    g = ir.geometry
    return (
        g.needs_jacobian
        or g.needs_jacobian_inv
        or g.needs_jacobian_det
        or g.needs_spatial_coord
        or g.needs_cell_vertices
    )


def diag_table_for_axis(test_ax: int | None, trial_ax: int | None, axis: int) -> str:
    """Return the 1D diagonal product table name (``c_test_BB``/``BD``/``DD``) for ``axis``."""
    count = (1 if test_ax == axis else 0) + (1 if trial_ax == axis else 0)
    if count == 0:
        return "c_test_BB"
    if count == 1:
        return "c_test_BD"
    return "c_test_DD"


@dataclass(frozen=True, slots=True)
class SumFactSmemLayout:
    """Shared-memory footprint and batching plan shared by cost model and tensor emitter."""

    coord_scalars: int
    slice_scalars: int
    slab_scalars: int
    n_coeff_slabs: int
    n_out_slabs: int
    n_extra_utmp_slabs: int
    fixed_scalars: int
    base_cell_scalars: int
    cells_per_block: int
    batch_size: int
    cell_scalars: int
    total_smem_scalars: int
    total_smem_bytes: int
    min_cell_smem_bytes: int
    diag_region_scalars: int = 0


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
        is_cell_const = is_cell_constant_coeff(ce)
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


def compute_3d_diag_smem_scalars(ir: KernelIR, sf: SumFactPlan) -> tuple[int, int, int]:
    """Return ``(s_y_scalars, s_out_q_scalars, diag_region_scalars)`` for 3D diagonal kernels."""
    n_active_out = len({t.component for t in ir.diagonal_terms})
    n_unique_roots = len(dict.fromkeys(ir.output_roots))
    s_y_scalars = n_active_out * (sf.p1d_test**3)
    s_out_q_scalars = n_unique_roots * (sf.q1d**2)
    needs_u_tmp = any(
        (not ce.is_cell_constant) and (not ce.is_collocated_identity) for ce in sf.coeff_plans
    )
    slab_scalars = sf.m1d * sf.m1d * sf.pad_m1d
    base = s_y_scalars + s_out_q_scalars
    diag_region_scalars = max(base, slab_scalars) if needs_u_tmp else base
    return s_y_scalars, s_out_q_scalars, diag_region_scalars


def count_3d_sumfact_slabs(ir: KernelIR, sf: SumFactPlan) -> tuple[int, int, int]:
    """Return ``(n_coeff_slabs, n_out_slabs, n_extra_utmp_slabs)`` for a 3D hex kernel."""
    n_coeff_slabs = sum(
        ce.num_components * (2 if (not ce.is_collocated_identity and ce.needs_grad) else 1)
        for ce in sf.coeff_plans
        if not ce.is_cell_constant
    )
    needs_u_tmp = any(
        (not ce.is_cell_constant) and (not ce.is_collocated_identity) for ce in sf.coeff_plans
    )
    if ir.mode in ("scalar", "qdata_setup"):
        n_out_slabs = 0
    elif sf.is_diagonal:
        # 3D diagonal kernels stage compact (s_y, s_out_q) buffers instead of full 3D slabs.
        return n_coeff_slabs, 0, 0
    else:
        assert ir.test_table is not None
        bs_test = ir.test_table.block_size
        n_out_slabs = 0
        for comp in range(bs_test):
            if any(f.component == comp and f.deriv_axis in (None, 0, 1) for f in ir.fluxes):
                n_out_slabs += 1
            if any(f.component == comp and f.deriv_axis == 2 for f in ir.fluxes):
                n_out_slabs += 1
    n_extra_utmp_slabs = 1 if (n_out_slabs == 0 and needs_u_tmp) else 0
    return n_coeff_slabs, n_out_slabs, n_extra_utmp_slabs


def compute_sumfact_smem(
    ir: KernelIR,
    sf: SumFactPlan,
    *,
    scalar_bytes: int,
    max_smem_target: int = DEFAULT_SMEM_TARGET_BYTES,
    cells_per_block_override: int | None = None,
) -> SumFactSmemLayout:
    """Compute exact per-cell/per-block shared memory layout shared by strategy & emitter."""
    m1 = sf.m1d
    pad_m1 = sf.pad_m1d
    pc = sf.coord_tp.num_dofs_1d[0]
    gdim = ir.gdim
    is_no_test = ir.mode in ("scalar", "qdata_setup")
    bs_test = 1 if ir.test_table is None else ir.test_table.block_size

    coord_scalars = ((pc**sf.dim) * gdim) if needs_geometry(ir) else 0
    slice_scalars = m1 * pad_m1
    if sf.dim == 2:
        slab_scalars = 0
        n_coeff_slabs = 0
        n_out_slabs = 0
        n_extra_utmp_slabs = 0
        diag_region_scalars = 0
        fixed_scalars = coord_scalars
        max_fwd_bs = max(
            (cp.num_components for cp in sf.coeff_plans if not cp.is_cell_constant),
            default=1,
        )
    else:
        slab_scalars = m1 * m1 * pad_m1
        n_coeff_slabs, n_out_slabs, n_extra_utmp_slabs = count_3d_sumfact_slabs(ir, sf)
        diag_region_scalars = compute_3d_diag_smem_scalars(ir, sf)[2] if sf.is_diagonal else 0
        fixed_scalars = (
            coord_scalars
            + (n_coeff_slabs + n_out_slabs + n_extra_utmp_slabs) * slab_scalars
            + diag_region_scalars
        )
        max_fwd_bs = max(
            (
                cp.num_components
                for cp in sf.coeff_plans
                if not cp.is_cell_constant and not cp.is_collocated_identity
            ),
            default=1,
        )

    base_cell_scalars = max(1, fixed_scalars + 3 * slice_scalars)
    base_cell_smem_bytes = base_cell_scalars * scalar_bytes

    tpc = m1 * m1
    if cells_per_block_override is not None:
        cells_per_block = max(1, cells_per_block_override)
    else:
        max_by_threads = max(1, 256 // max(1, tpc))
        max_by_smem = (
            max(1, max_smem_target // max(1, base_cell_smem_bytes))
            if base_cell_smem_bytes > 0
            else 32
        )
        target = max(1, min(32, 128 // max(1, tpc)))
        cells_per_block = max(1, min(target, max_by_threads, max_by_smem, 64))

    max_adj_bs = bs_test if (not is_no_test and not sf.is_diagonal) else 1
    max_bs = max(1, max_fwd_bs, max_adj_bs)
    if max_bs <= 1 or slice_scalars <= 0:
        batch_size = 1
    else:
        budget_scalars = max_smem_target // max(1, cells_per_block * scalar_bytes)
        avail_scalars = max(0, budget_scalars - fixed_scalars)
        batch_size = max(1, min(max_bs, avail_scalars // (3 * slice_scalars)))

    cell_scalars = max(1, fixed_scalars + 3 * batch_size * slice_scalars)
    total_smem_scalars = cells_per_block * cell_scalars
    return SumFactSmemLayout(
        coord_scalars=coord_scalars,
        slice_scalars=slice_scalars,
        slab_scalars=slab_scalars,
        n_coeff_slabs=n_coeff_slabs,
        n_out_slabs=n_out_slabs,
        n_extra_utmp_slabs=n_extra_utmp_slabs,
        fixed_scalars=fixed_scalars,
        base_cell_scalars=base_cell_scalars,
        cells_per_block=cells_per_block,
        batch_size=batch_size,
        cell_scalars=cell_scalars,
        total_smem_scalars=total_smem_scalars,
        total_smem_bytes=total_smem_scalars * scalar_bytes,
        min_cell_smem_bytes=base_cell_smem_bytes,
        diag_region_scalars=diag_region_scalars,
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
