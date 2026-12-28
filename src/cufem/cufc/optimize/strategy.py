"""CUDA execution-strategy, memory-layout, and launch-bounds selection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum

import numpy as np

from cufem.cufc.ir.gpu_ir import KernelIR
from cufem.cufc.jit.introspection import DeviceInfo
from cufem.cufc.optimize.register_model import ScheduledGraph, schedule_graph


class ExecutionStrategy(Enum):
    """Thread-to-cell mapping strategy for generated CUDA kernels."""

    ONE_THREAD_PER_CELL = "one_thread_per_cell"
    WARP_PER_CELL = "warp_per_cell"
    BLOCK_PER_CELL_SIMPLEX = "block_per_cell_simplex"
    BLOCK_3D_SUMFACT = "block_3d_sumfact"
    BLOCK_2D_ZSWEEP_SUMFACT = "block_2d_zsweep_sumfact"


class DofmapLayout(Enum):
    """Global dofmap memory layout matched to the execution strategy for coalesced loads."""

    SOA = "soa"  # dofmap[local_dof * num_cells + cell_id] (1-thread-per-cell)
    AOS = "aos"  # dofmap[cell_id * num_local_dofs + local_dof] (warp/block-per-cell)


@dataclass(frozen=True, slots=True)
class LaunchPlan:
    """Concrete GPU execution plan connecting a ``KernelIR`` to CUDA codegen."""

    strategy: ExecutionStrategy
    dofmap_layout: DofmapLayout
    block_dim: tuple[int, int, int]
    cells_per_block: int
    min_blocks_per_sm: int
    shared_memory_bytes: int
    shared_pad_stride: int
    use_precomputed_qdata: bool
    use_collocated_gll: bool
    scheduled_graph: ScheduledGraph

    @property
    def threads_per_block(self) -> int:
        return self.block_dim[0] * self.block_dim[1] * self.block_dim[2]


def _padded_stride(n: int) -> int:
    """Pad even inner shared-memory dimensions by +1 to eliminate bank conflicts."""
    return n + 1 if (n > 1 and n % 2 == 0) else n


def _next_pow2_subwarp(n: int) -> int:
    """Smallest power-of-two sub-warp size in ``{4, 8, 16, 32}`` covering ``n``."""
    for s in (4, 8, 16, 32):
        if s >= n:
            return s
    return 32


def _estimate_occupancy(
    est_regs_32bit: int,
    threads_per_block: int,
    shared_bytes_per_block: int,
    device_info: DeviceInfo | None,
) -> float:
    """Analytical hardware SM occupancy estimate (0.0 .. 1.0) using register granules."""
    max_threads_sm = (
        device_info.max_threads_per_multiprocessor if device_info is not None else 1536
    )
    max_regs_sm = (
        device_info.max_registers_per_multiprocessor if device_info is not None else 65536
    )
    max_regs_blk = device_info.max_registers_per_block if device_info is not None else 65536
    max_smem_sm = (
        device_info.max_shared_memory_per_multiprocessor if device_info is not None else 65536
    )

    warp_size = 32
    warps_per_block = max(1, (threads_per_block + warp_size - 1) // warp_size)
    # Ampere/Ada/Hopper allocate registers in 256-register granules per warp.
    clamped_regs = min(255, max(16, est_regs_32bit))
    regs_per_warp = ((clamped_regs * warp_size + 255) // 256) * 256
    regs_per_block = regs_per_warp * warps_per_block
    if regs_per_block > max_regs_blk:
        return 0.0

    max_by_threads = max_threads_sm // max(1, threads_per_block)
    max_by_regs = max_regs_sm // max(1, regs_per_block)
    max_by_smem = (
        max_smem_sm // shared_bytes_per_block
        if shared_bytes_per_block > 0
        else max_by_threads
    )
    active_blocks = min(16, max_by_threads, max_by_regs, max_by_smem)
    return (active_blocks * threads_per_block) / max(1, max_threads_sm)


def _saturating_occupancy(occ: float, half_sat: float = 0.125) -> float:
    """Model diminishing throughput returns once an SM has 4-8 active warps."""
    return occ / (occ + half_sat) if occ > 0.0 else 0.0


def _spill_penalty(est_regs_32bit: int) -> float:
    """Superlinear penalty above the 255-register hardware limit (L1->L2/HBM thrashing)."""
    if est_regs_32bit <= 255:
        return 1.0
    excess = est_regs_32bit - 255
    return 1.0 / (1.0 + 0.1 * excess + 0.005 * excess * excess)


_SUMFACT_STRATEGIES = (
    ExecutionStrategy.BLOCK_3D_SUMFACT,
    ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
)


def _score_direct_strategies(
    kernel_ir: KernelIR,
    *,
    scalar_bits: int,
    device_info: DeviceInfo | None,
    max_regs_32bit: int,
    subwarp_size_override: int | None,
) -> tuple[
    tuple[ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph],
    float,
    tuple[ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph],
    float,
    tuple[ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph],
]:
    """Build and score direct (non-sum-factorized) execution strategies for ``kernel_ir``."""
    scalar_bytes = scalar_bits // 8
    rps = 2 if scalar_bits == 64 else 1
    max_smem_blk = device_info.max_shared_memory_per_block if device_info is not None else 49152

    n_q = kernel_ir.quadrature.num_points
    is_scalar = kernel_ir.mode == "scalar"
    is_qdata_setup = kernel_ir.mode == "qdata_setup"
    is_no_test = is_scalar or is_qdata_setup
    n_dofs = 1 if kernel_ir.test_table is None else kernel_ir.test_table.scalar_num_dofs
    bs_test = 1 if kernel_ir.test_table is None else kernel_ir.test_table.block_size
    out_bs = (bs_test * bs_test) if kernel_ir.mode == "block_diagonal" else bs_test
    n_coord = kernel_ir.coord_table.scalar_num_dofs
    gdim = kernel_ir.gdim
    needs_coords = (
        kernel_ir.geometry.needs_jacobian
        or kernel_ir.geometry.needs_jacobian_inv
        or kernel_ir.geometry.needs_jacobian_det
        or kernel_ir.geometry.needs_spatial_coord
        or kernel_ir.geometry.needs_cell_vertices
    )
    if is_scalar:
        n_outputs = 1
    elif is_qdata_setup:
        n_outputs = 0
    elif kernel_ir.mode in ("diagonal", "block_diagonal"):
        n_outputs = len(kernel_ir.diagonal_terms)
    else:
        n_outputs = len(kernel_ir.fluxes)

    dag_sched_1tpc = schedule_graph(
        kernel_ir.qpoint_graph,
        kernel_ir.output_roots,
        scalar_bits=scalar_bits,
        max_regs_32bit=max_regs_32bit,
        baseline_regs_32bit=18,
        eager_root_sinks=is_qdata_setup,
    )
    dag_sched_coop = schedule_graph(
        kernel_ir.qpoint_graph,
        kernel_ir.output_roots,
        scalar_bits=scalar_bits,
        max_regs_32bit=max_regs_32bit,
        baseline_regs_32bit=20,
        eager_root_sinks=(not is_scalar),
    )

    smem_1tpc = (128 // 32) * scalar_bytes if is_scalar else 0
    cand_1tpc = (
        ExecutionStrategy.ONE_THREAD_PER_CELL,
        DofmapLayout.SOA,
        (128, 1, 1),
        128,
        smem_1tpc,
        18,
        dag_sched_1tpc,
    )

    tpc_opt = (
        subwarp_size_override
        if subwarp_size_override in (4, 8, 16, 32)
        else _next_pow2_subwarp(max(n_q, n_dofs))
    )
    coord_sc = (n_coord * gdim) if needs_coords else 0
    coeff_sc = sum(ce.table.scalar_num_dofs * ce.num_components for ce in kernel_ir.coeff_evals)
    out_sc = 0 if is_no_test else (n_q * max(1, n_outputs))
    cell_sc = coord_sc + coeff_sc + out_sc
    if cell_sc % 2 == 1 and scalar_bits == 32:
        cell_sc += 1
    smem_per_cell = max(1, cell_sc) * scalar_bytes

    # Pack multiple cells per block so block has 128 threads (4 full warps) when smem permits
    cpb = max(1, 128 // tpc_opt)
    while cpb > 1 and cpb * smem_per_cell > max_smem_blk // 2:
        cpb //= 2
    if cpb * tpc_opt < 32:
        cpb = max(cpb, 32 // tpc_opt)
    sw_smem = cpb * smem_per_cell + (((tpc_opt * cpb) // 32) * scalar_bytes if is_scalar else 0)
    cand_subwarp = (
        ExecutionStrategy.WARP_PER_CELL,
        DofmapLayout.AOS,
        (tpc_opt, cpb, 1),
        cpb,
        sw_smem,
        20,
        dag_sched_coop,
    )

    blk_threads = min(256, max(32, ((max(n_q, n_dofs) + 31) // 32) * 32))
    blk_smem = max(1, coord_sc + coeff_sc + out_sc) * scalar_bytes + (
        (blk_threads // 32) * scalar_bytes if is_scalar else 0
    )
    cand_block = (
        ExecutionStrategy.BLOCK_PER_CELL_SIMPLEX,
        DofmapLayout.AOS,
        (blk_threads, 1, 1),
        1,
        blk_smem,
        22,
        dag_sched_coop,
    )

    # Candidate A: ONE_THREAD_PER_CELL (100% active warp lanes, zero/tiny shared memory)
    is_block_diag = kernel_ir.mode == "block_diagonal"
    geom_regs = (
        (gdim * gdim + 1 if kernel_ir.geometry.is_affine else n_coord * gdim)
        if needs_coords
        else 0
    )
    coeff_regs = sum(ce.table.scalar_num_dofs * ce.num_components for ce in kernel_ir.coeff_evals)
    y_acc_regs = 0 if is_qdata_setup else (1 if is_scalar else (n_dofs * out_bs))
    bdiag_regs = n_outputs if is_block_diag else 0
    unroll_regs = (n_dofs * gdim) if (not is_no_test and n_dofs >= 12) else 0
    est_regs_1tpc = (
        16
        + rps
        * (
            geom_regs
            + coeff_regs
            + y_acc_regs
            + bdiag_regs
            + unroll_regs
            + dag_sched_1tpc.peak_live_scalars
        )
    )
    occ_1tpc = _estimate_occupancy(est_regs_1tpc, 128, smem_1tpc, device_info)
    score_1tpc = _saturating_occupancy(occ_1tpc) * _spill_penalty(est_regs_1tpc)

    # Candidate B: Sub-warp cooperative WARP_PER_CELL (tpc in {4, 8, 16, 32}, 2 __syncwarp()s)
    # Stage D outputs are sunk eagerly to __shared__ as each root is produced, freeing root
    # registers before later roots run; Stage B^T y_acc (out_bs) is live only after __syncwarp().
    sw_threads = tpc_opt * cpb
    est_regs_coop = 28 + rps * (gdim * gdim + out_bs + dag_sched_coop.peak_live_scalars)
    occ_coop = _estimate_occupancy(est_regs_coop, sw_threads, sw_smem, device_info)
    q_iters = max(1, (n_q + tpc_opt - 1) // tpc_opt)
    d_iters = max(1, (n_dofs + tpc_opt - 1) // tpc_opt)
    eta_q = n_q / (tpc_opt * q_iters)
    eta_d = n_dofs / (tpc_opt * d_iters)
    eta_lanes = 0.7 * eta_q + 0.3 * eta_d
    coop_overhead = 0.45
    score_coop = (
        _saturating_occupancy(occ_coop)
        * eta_lanes
        * coop_overhead
        * _spill_penalty(est_regs_coop)
    )

    return cand_1tpc, score_1tpc, cand_subwarp, score_coop, cand_block


def _build_and_score_sumfact_candidate(
    kernel_ir: KernelIR,
    *,
    scalar_bits: int,
    device_info: DeviceInfo | None,
    max_regs_32bit: int,
    use_collocated: bool,
    strategy_override: ExecutionStrategy | None = None,
) -> tuple[
    tuple[ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph],
    float,
    int,
]:
    """Build and score the tensor-product sum-factorization candidate for ``kernel_ir``."""
    is_scalar = kernel_ir.mode == "scalar"
    is_qdata_setup = kernel_ir.mode == "qdata_setup"
    is_no_test = is_scalar or is_qdata_setup
    coord_tp = kernel_ir.coord_table.tensor_product
    test_tp = kernel_ir.test_table.tensor_product if kernel_ir.test_table is not None else None
    scalar_bytes = scalar_bits // 8
    rps = 2 if scalar_bits == 64 else 1
    max_smem_blk = device_info.max_shared_memory_per_block if device_info is not None else 49152

    if is_no_test:
        assert coord_tp is not None
        dim = coord_tp.dim
        q1 = coord_tp.num_q1d[0]
        p1 = max(
            (
                ce.table.tensor_product.num_dofs_1d[0]
                for ce in kernel_ir.coeff_evals
                if ce.table.tensor_product is not None
            ),
            default=1,
        )
        bs_test = 1
        out_bs = 1
    else:
        assert kernel_ir.test_table is not None and test_tp is not None
        dim = test_tp.dim
        q1 = test_tp.num_q1d[0]
        p1 = test_tp.num_dofs_1d[0]
        bs_test = kernel_ir.test_table.block_size
        out_bs = (bs_test * bs_test) if kernel_ir.mode == "block_diagonal" else bs_test
    m1 = max(q1, p1)
    pad_m1 = _padded_stride(m1)
    needs_coords = (
        kernel_ir.geometry.needs_jacobian
        or kernel_ir.geometry.needs_jacobian_inv
        or kernel_ir.geometry.needs_jacobian_det
        or kernel_ir.geometry.needs_spatial_coord
        or kernel_ir.geometry.needs_cell_vertices
    )
    n_coord = kernel_ir.coord_table.scalar_num_dofs
    gdim = kernel_ir.gdim
    coord_smem = (n_coord * gdim * scalar_bytes) if needs_coords else 0

    non_dg0_coeffs = [
        ce
        for ce in kernel_ir.coeff_evals
        if not (
            ce.table.tensor_product is not None
            and all(p == 1 for p in ce.table.tensor_product.num_dofs_1d)
            and ce.needs_value
            and not ce.needs_grad
            and bool(np.allclose(ce.table.tensor_product.basis_1d[0], 1.0, atol=1e-14))
        )
    ]

    if dim == 2:
        threads_per_cell = m1 * m1
        slice_bytes = m1 * pad_m1 * scalar_bytes
        base_smem_per_cell = coord_smem + 3 * slice_bytes
        target_cells = max(1, min(32, 128 // max(1, threads_per_cell)))
        while target_cells > 1 and (
            target_cells * threads_per_cell > 256
            or target_cells * base_smem_per_cell > max_smem_blk // 2
        ):
            target_cells //= 2
        max_fwd_bs = max((ce.num_components for ce in non_dg0_coeffs), default=1)
        is_diag = kernel_ir.mode in ("diagonal", "block_diagonal")
        max_adj_bs = bs_test if (not is_no_test and not is_diag) else 1
        budget_per_cell = (max_smem_blk // 2) // max(1, target_cells)
        avail_for_scratch = max(0, budget_per_cell - coord_smem)
        batch_size = max(
            1, min(max(1, max_fwd_bs, max_adj_bs), avail_for_scratch // (3 * slice_bytes))
        )
        smem_per_cell = coord_smem + 3 * batch_size * slice_bytes
        strategy = (
            strategy_override
            if strategy_override in _SUMFACT_STRATEGIES
            else ExecutionStrategy.BLOCK_3D_SUMFACT
        )
        block_dim = (m1, m1, target_cells)
        cells_per_block = target_cells
        shared_bytes = cells_per_block * smem_per_cell
        baseline_regs = 20
        eta_q = (q1 * q1) / max(1, threads_per_cell)
        eta_d = (p1 * p1) / max(1, threads_per_cell)
    else:
        use_zsweep = (
            strategy_override == ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT
            or (strategy_override is None and m1 > 3)
        )
        threads_per_cell = m1 * m1
        slice_2d_bytes = m1 * pad_m1 * scalar_bytes
        # 2D scratch + 3D slabs for non-DG0 coeffs/outputs (dg0 omitted)
        slab_3d_bytes = m1 * m1 * pad_m1 * scalar_bytes
        n_coeff_slabs = sum(
            ce.num_components
            * (
                2
                if (
                    ce.needs_grad
                    and not (
                        ce.table.tensor_product
                        and ce.table.tensor_product.is_collocated_identity
                    )
                )
                else 1
            )
            for ce in non_dg0_coeffs
        )
        is_diag = kernel_ir.mode in ("diagonal", "block_diagonal")
        n_out_slabs = 0 if is_no_test else max(1, out_bs)
        fixed_3d_bytes = coord_smem + max(2, n_coeff_slabs + n_out_slabs) * slab_3d_bytes
        base_smem_per_cell = fixed_3d_bytes + 3 * slice_2d_bytes
        max_k = 4 if use_zsweep else 32
        target_cells = max(1, min(max_k, 128 // max(1, threads_per_cell)))
        while target_cells > 1 and (
            target_cells * threads_per_cell > 256
            or target_cells * base_smem_per_cell > max_smem_blk // 2
        ):
            target_cells //= 2
        max_fwd_bs = max(
            (
                ce.num_components
                for ce in non_dg0_coeffs
                if not (
                    ce.table.tensor_product is not None
                    and ce.table.tensor_product.is_collocated_identity
                )
            ),
            default=1,
        )
        max_adj_bs = bs_test if (not is_no_test and not is_diag) else 1
        budget_per_cell = (max_smem_blk // 2) // max(1, target_cells)
        avail_for_scratch = max(0, budget_per_cell - fixed_3d_bytes)
        batch_size = max(
            1, min(max(1, max_fwd_bs, max_adj_bs), avail_for_scratch // (3 * slice_2d_bytes))
        )
        smem_per_cell = fixed_3d_bytes + 3 * batch_size * slice_2d_bytes
        if use_zsweep:
            strategy = ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT
            block_dim = (m1, m1, target_cells)
            baseline_regs = 18 + m1 * rps
        else:
            strategy = ExecutionStrategy.BLOCK_3D_SUMFACT
            block_dim = (m1, m1, target_cells)
            baseline_regs = 22
        cells_per_block = target_cells
        shared_bytes = cells_per_block * smem_per_cell
        eta_q = (q1 * q1) / max(1, threads_per_cell)
        eta_d = (p1 * p1) / max(1, threads_per_cell)

    dag_sched_sf = schedule_graph(
        kernel_ir.qpoint_graph,
        kernel_ir.output_roots,
        scalar_bits=scalar_bits,
        max_regs_32bit=max_regs_32bit,
        baseline_regs_32bit=baseline_regs,
    )
    sf_threads = block_dim[0] * block_dim[1] * block_dim[2]
    bdiag_regs = len(kernel_ir.diagonal_terms) if kernel_ir.mode == "block_diagonal" else 0
    est_regs_sf = baseline_regs + rps * (
        gdim * gdim + out_bs + bdiag_regs + dag_sched_sf.peak_live_scalars
    )
    occ_sf = _estimate_occupancy(est_regs_sf, sf_threads, shared_bytes, device_info)
    eta_lanes_sf = 0.7 * eta_q + 0.3 * eta_d

    # Basis-contraction FLOP speedup of sum-factorization vs. direct O(p^d * q^d) contractions
    direct_work = float((p1**dim) * (q1**dim))
    if dim == 2:
        sumfact_work = float(p1 * q1 * (p1 + q1))
    else:
        sumfact_work = float(p1 * q1 * (p1 * p1 + p1 * q1 + q1 * q1))
    if use_collocated:
        sumfact_work *= 0.7
    work_speedup = direct_work / max(1.0, sumfact_work)

    # Account for batched __syncthreads() barriers in shared-memory sum-factorization
    # (DG0 cell-constant coefficients are loaded directly into registers with 0 barriers).
    n_fwd_batches = sum(math.ceil(ce.num_components / batch_size) for ce in non_dg0_coeffs)
    n_adj_batches = (
        0
        if is_no_test
        else (
            len(kernel_ir.diagonal_terms)
            if is_diag
            else math.ceil(out_bs / batch_size)
        )
    )
    n_barriers = (
        (1 if (needs_coords and n_fwd_batches == 0) else 0)
        + 3 * n_fwd_batches
        + 3 * n_adj_batches
    )
    barrier_eff = 1.0 / (1.0 + 0.06 * n_barriers)
    score_sf = (
        _saturating_occupancy(occ_sf)
        * eta_lanes_sf
        * work_speedup
        * barrier_eff
        * _spill_penalty(est_regs_sf)
    )

    cand_sf = (
        strategy,
        DofmapLayout.AOS,
        block_dim,
        cells_per_block,
        shared_bytes,
        baseline_regs,
        dag_sched_sf,
    )
    return cand_sf, score_sf, pad_m1


def _select_simplex_strategy(
    kernel_ir: KernelIR,
    *,
    scalar_bits: int,
    device_info: DeviceInfo | None,
    max_regs_32bit: int,
    strategy_override: ExecutionStrategy | None,
    subwarp_size_override: int | None,
) -> tuple[ExecutionStrategy, DofmapLayout, tuple[int, int, int], int, int, int, ScheduledGraph]:
    """Analytical GPU cost model choosing between 1-thread/cell, sub-warp, and block/cell."""
    cand_1tpc, score_1tpc, cand_subwarp, score_coop, cand_block = _score_direct_strategies(
        kernel_ir,
        scalar_bits=scalar_bits,
        device_info=device_info,
        max_regs_32bit=max_regs_32bit,
        subwarp_size_override=subwarp_size_override,
    )

    # Honour explicit overrides first
    if strategy_override == ExecutionStrategy.ONE_THREAD_PER_CELL:
        return cand_1tpc
    if strategy_override == ExecutionStrategy.WARP_PER_CELL:
        return cand_subwarp
    if strategy_override == ExecutionStrategy.BLOCK_PER_CELL_SIMPLEX:
        return cand_block

    # High-order cells exceeding a single warp always use block-per-cell
    n_q = kernel_ir.quadrature.num_points
    n_dofs = 1 if kernel_ir.test_table is None else kernel_ir.test_table.scalar_num_dofs
    if max(n_q, n_dofs) > 32:
        return cand_block

    if score_1tpc >= score_coop:
        return cand_1tpc
    return cand_subwarp


def select_launch_plan(
    kernel_ir: KernelIR,
    *,
    scalar_bits: int = 64,
    device_info: DeviceInfo | None = None,
    max_regs_32bit: int = 64,
    prefer_qdata: bool = False,
    strategy_override: ExecutionStrategy | None = None,
    subwarp_size_override: int | None = None,
) -> LaunchPlan:
    """Choose the GPU execution strategy, memory layout, shared memory, and schedule."""
    max_smem_per_block = (
        device_info.max_shared_memory_per_block if device_info is not None else 49152
    )
    max_threads_per_sm = (
        device_info.max_threads_per_multiprocessor if device_info is not None else 1536
    )

    is_scalar = kernel_ir.mode == "scalar"
    is_no_test = is_scalar or (kernel_ir.mode == "qdata_setup")
    coord_tp = kernel_ir.coord_table.tensor_product
    test_tp = kernel_ir.test_table.tensor_product if kernel_ir.test_table is not None else None
    all_coeffs_tp = all(ce.table.tensor_product is not None for ce in kernel_ir.coeff_evals)
    if is_no_test:
        can_sumfact = (
            bool(kernel_ir.coeff_evals)
            and coord_tp is not None
            and coord_tp.dim in (2, 3)
            and all_coeffs_tp
        )
    else:
        can_sumfact = (test_tp is not None) and all_coeffs_tp

    use_collocated = bool(
        can_sumfact
        and (is_no_test or (test_tp is not None and test_tp.is_collocated_identity))
        and all(
            ce.table.tensor_product is not None and ce.table.tensor_product.is_collocated_identity
            for ce in kernel_ir.coeff_evals
        )
    )

    if strategy_override in _SUMFACT_STRATEGIES:
        if not can_sumfact:
            raise ValueError(
                f"Cannot use strategy {strategy_override.value!r} on non-tensor-product "
                f"or zero-coefficient scalar form (cell={kernel_ir.cell_type.name!r})."
            )
        cand_sf, _, pad_stride = _build_and_score_sumfact_candidate(
            kernel_ir,
            scalar_bits=scalar_bits,
            device_info=device_info,
            max_regs_32bit=max_regs_32bit,
            use_collocated=use_collocated,
            strategy_override=strategy_override,
        )
        (
            strategy,
            dofmap_layout,
            block_dim,
            cells_per_block,
            shared_bytes,
            baseline_regs,
            scheduled,
        ) = cand_sf
    elif can_sumfact and strategy_override is None:
        cand_sf, score_sf, pad_sf = _build_and_score_sumfact_candidate(
            kernel_ir,
            scalar_bits=scalar_bits,
            device_info=device_info,
            max_regs_32bit=max_regs_32bit,
            use_collocated=use_collocated,
        )
        n_q = kernel_ir.quadrature.num_points
        n_dofs = 1 if kernel_ir.test_table is None else kernel_ir.test_table.scalar_num_dofs
        if max(n_q, n_dofs) <= 32:
            # Compare sum-factorization against direct 1-thread/cell and sub-warp strategies
            # so low-order tensor-product elements (e.g., Q1) avoid unnecessary __syncthreads()
            # barriers when sum-factorization offers little or no FLOP reduction.
            cand_1tpc, score_1tpc, cand_subwarp, score_coop, _ = _score_direct_strategies(
                kernel_ir,
                scalar_bits=scalar_bits,
                device_info=device_info,
                max_regs_32bit=max_regs_32bit,
                subwarp_size_override=subwarp_size_override,
            )
            best_score, best_cand, best_pad = max(
                (
                    (score_sf, cand_sf, pad_sf),
                    (score_1tpc, cand_1tpc, 1),
                    (score_coop, cand_subwarp, 1),
                ),
                key=lambda item: item[0],
            )
            _ = best_score
            (
                strategy,
                dofmap_layout,
                block_dim,
                cells_per_block,
                shared_bytes,
                baseline_regs,
                scheduled,
            ) = best_cand
            pad_stride = best_pad
        else:
            (
                strategy,
                dofmap_layout,
                block_dim,
                cells_per_block,
                shared_bytes,
                baseline_regs,
                scheduled,
            ) = cand_sf
            pad_stride = pad_sf
    else:
        (
            strategy,
            dofmap_layout,
            block_dim,
            cells_per_block,
            shared_bytes,
            baseline_regs,
            scheduled,
        ) = _select_simplex_strategy(
            kernel_ir,
            scalar_bits=scalar_bits,
            device_info=device_info,
            max_regs_32bit=max_regs_32bit,
            strategy_override=strategy_override,
            subwarp_size_override=subwarp_size_override,
        )
        pad_stride = 1

    threads_per_block = block_dim[0] * block_dim[1] * block_dim[2]
    # Target >=2 active blocks/SM when register & shared-memory budgets allow it.
    max_blocks_by_threads = max(1, max_threads_per_sm // threads_per_block)
    max_blocks_by_smem = (
        max(1, max_smem_per_block // shared_bytes) if shared_bytes > 0 else max_blocks_by_threads
    )
    min_blocks = min(2, max_blocks_by_threads, max_blocks_by_smem)

    use_qdata = bool(prefer_qdata and kernel_ir.geometry.can_precompute_qdata)

    return LaunchPlan(
        strategy=strategy,
        dofmap_layout=dofmap_layout,
        block_dim=block_dim,
        cells_per_block=cells_per_block,
        min_blocks_per_sm=min_blocks,
        shared_memory_bytes=shared_bytes,
        shared_pad_stride=pad_stride,
        use_precomputed_qdata=use_qdata,
        use_collocated_gll=use_collocated and (strategy in _SUMFACT_STRATEGIES),
        scheduled_graph=scheduled,
    )
