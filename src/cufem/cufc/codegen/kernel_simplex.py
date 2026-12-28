"""Spill-free CUDA kernel generators for simplices and general-purpose matrix-free integrals."""

from __future__ import annotations

import numpy as np

from cufem.cufc.codegen.cuda_emitter import (
    ScalarTypeName,
    cpp_scalar_type,
    emit_block_reduce_sum_helper,
    emit_constant_array,
    emit_geometry_computation,
    emit_scheduled_dag,
    format_literal,
    format_qdata_index,
)
from cufem.cufc.frontend.basix_tables import ElementTable
from cufem.cufc.ir.gpu_ir import CoeffEvalSpec, KernelIR
from cufem.cufc.optimize.strategy import DofmapLayout, ExecutionStrategy, LaunchPlan


def _is_cell_constant_coeff(ce: CoeffEvalSpec) -> bool:
    return (
        ce.table.scalar_num_dofs == 1
        and ce.needs_value
        and not ce.needs_grad
        and bool(np.allclose(ce.table.values, 1.0, atol=1e-14))
    )


def _tables_equal(a: ElementTable, b: ElementTable) -> bool:
    return (
        a.scalar_num_dofs == b.scalar_num_dofs
        and a.values.shape == b.values.shape
        and a.derivatives.shape == b.derivatives.shape
        and np.allclose(a.values, b.values, atol=1e-14)
        and np.allclose(a.derivatives, b.derivatives, atol=1e-14)
    )


def _emit_constant_tables(
    ir: KernelIR,
    scalar_type: ScalarTypeName,
) -> tuple[list[str], dict[int, tuple[str, str]]]:
    """Emit deduplicated ``__constant__`` arrays for quadrature weights and Basix tables.

    Returns ``(declarations, coeff_table_names)`` where ``coeff_table_names[coeff_index]``
    gives ``(val_table_name, grad_table_name)``.
    """
    decls: list[str] = []
    decls.append(emit_constant_array("c_quad_w", ir.quadrature.weights, scalar_type))

    if ir.geometry.needs_spatial_coord:
        decls.append(emit_constant_array("c_coord_val", ir.coord_table.values, scalar_type))
    if not ir.geometry.is_affine and (
        ir.geometry.needs_jacobian
        or ir.geometry.needs_jacobian_inv
        or ir.geometry.needs_jacobian_det
    ):
        decls.append(emit_constant_array("c_coord_dphi", ir.coord_table.derivatives, scalar_type))

    # Test element tables (absent in scalar functional mode)
    emitted_tables: list[tuple[ElementTable, str | None, str | None]] = []
    if ir.test_table is not None:
        test_needs_val = (
            any(f.deriv_axis is None for f in ir.fluxes)
            or any(
                t.test_deriv_axis is None or t.trial_deriv_axis is None for t in ir.diagonal_terms
            )
        )
        test_needs_grad = (
            any(f.deriv_axis is not None for f in ir.fluxes)
            or any(
                t.test_deriv_axis is not None or t.trial_deriv_axis is not None
                for t in ir.diagonal_terms
            )
        )

        test_val_name = "c_test_phi" if test_needs_val else None
        test_grad_name = "c_test_dphi" if test_needs_grad else None
        if test_val_name:
            decls.append(emit_constant_array(test_val_name, ir.test_table.values, scalar_type))
        if test_grad_name:
            decls.append(
                emit_constant_array(test_grad_name, ir.test_table.derivatives, scalar_type)
            )
        emitted_tables.append((ir.test_table, test_val_name, test_grad_name))

    coeff_names: dict[int, tuple[str, str]] = {}
    for ce in ir.coeff_evals:
        v_name: str | None = None
        g_name: str | None = None
        for idx_em, (prev_tab, pv, pg) in enumerate(emitted_tables):
            if _tables_equal(ce.table, prev_tab):
                v_name = pv
                g_name = pg
                if ce.needs_value and v_name is None:
                    v_name = f"c_coeff{ce.coeff_index}_phi"
                    decls.append(emit_constant_array(v_name, ce.table.values, scalar_type))
                    emitted_tables[idx_em] = (prev_tab, v_name, g_name)
                if ce.needs_grad and g_name is None:
                    g_name = f"c_coeff{ce.coeff_index}_dphi"
                    decls.append(emit_constant_array(g_name, ce.table.derivatives, scalar_type))
                    emitted_tables[idx_em] = (prev_tab, v_name, g_name)
                break
        else:
            if ce.needs_value:
                v_name = f"c_coeff{ce.coeff_index}_phi"
                decls.append(emit_constant_array(v_name, ce.table.values, scalar_type))
            if ce.needs_grad:
                g_name = f"c_coeff{ce.coeff_index}_dphi"
                decls.append(emit_constant_array(g_name, ce.table.derivatives, scalar_type))
            emitted_tables.append((ce.table, v_name, g_name))
        coeff_names[ce.coeff_index] = (v_name or "", g_name or "")

    return [d for d in decls if d], coeff_names


def _kernel_signature_params(ir: KernelIR, scalar_type: ScalarTypeName) -> list[str]:
    ctype = cpp_scalar_type(scalar_type)
    params: list[str] = []
    if ir.subdomain_id != "everywhere":
        params.extend(
            [
                "int num_active_cells",
                "const int* __restrict__ active_cells",
            ]
        )
    params.extend(
        [
            "int num_cells",
            "const int* __restrict__ test_dofmap",
            "const int* __restrict__ coord_dofmap",
            f"const {ctype}* __restrict__ coords",
            f"{ctype}* __restrict__ y",
            "const unsigned char* __restrict__ y_bc_mask",
            "const unsigned char* __restrict__ x_bc_mask",
        ]
    )
    for ce in ir.coeff_evals:
        params.append(f"const int* __restrict__ coeff_dofmap_{ce.coeff_index}")
        params.append(f"const {ctype}* __restrict__ coeff_vec_{ce.coeff_index}")
    if ir.num_constants > 0:
        params.append(f"const {ctype}* __restrict__ constants")
    if ir.num_qdata_slots > 0 and ir.mode != "qdata_setup":
        params.append(f"const {ctype}* __restrict__ qdata")
    return params


def _emit_one_thread_per_cell(
    ir: KernelIR,
    plan: LaunchPlan,
    scalar_type: ScalarTypeName,
    coeff_table_names: dict[int, tuple[str, str]],
    *,
    threads_override: int | None = None,
    min_blocks_override: int | None = None,
) -> str:
    """Emit a register-only 1-thread-per-cell kernel with SoA coalesced dofmap loads."""
    ctype = cpp_scalar_type(scalar_type)
    zero = format_literal(0.0, scalar_type)
    n_coord = ir.coord_table.scalar_num_dofs
    gdim = ir.gdim
    n_q = ir.quadrature.num_points
    is_scalar = ir.mode == "scalar"
    is_qdata_setup = ir.mode == "qdata_setup"
    is_no_test = is_scalar or is_qdata_setup
    n_test = 1 if ir.test_table is None else ir.test_table.scalar_num_dofs
    bs_test = 1 if ir.test_table is None else ir.test_table.block_size
    is_dg = False if ir.test_table is None else ir.test_table.is_discontinuous

    threads = threads_override if threads_override is not None else plan.threads_per_block
    min_blocks = min_blocks_override if min_blocks_override is not None else plan.min_blocks_per_sm
    is_tagged = ir.subdomain_id != "everywhere"
    params = ",\n    ".join(_kernel_signature_params(ir, scalar_type))
    lines: list[str] = [
        f'extern "C" __global__ void __launch_bounds__({threads}, {min_blocks})',
        f"{ir.name}(",
        f"    {params}",
        ") {",
    ]
    if is_tagged:
        lines.append("    const int idx = blockIdx.x * blockDim.x + threadIdx.x;")
    else:
        lines.append("    const int cell = blockIdx.x * blockDim.x + threadIdx.x;")

    if is_scalar:
        _, smem_red_scalars = emit_block_reduce_sum_helper(scalar_type, threads)
        lines.extend(
            [
                f"    __shared__ {ctype} s_red[{smem_red_scalars}];",
                f"    {ctype} scalar_acc = {zero};",
            ]
        )
        if is_tagged:
            lines.extend(
                [
                    "    if (idx < num_active_cells) {",
                    "        const int cell = active_cells[idx];",
                ]
            )
        else:
            lines.append("    if (cell < num_cells) {")
        b = "        "
    else:
        if is_tagged:
            lines.extend(
                [
                    "    if (idx >= num_active_cells) return;",
                    "    const int cell = active_cells[idx];",
                ]
            )
        else:
            lines.append("    if (cell >= num_cells) return;")
        lines.extend(
            [
                "    const bool has_y_bc = (y_bc_mask != nullptr);",
                "    const bool has_x_bc = (x_bc_mask != nullptr);",
            ]
        )
        b = "    "

    # Stage 1 (G): Coalesced SoA loads of vertex coordinates into registers
    if (
        ir.geometry.needs_jacobian
        or ir.geometry.needs_jacobian_inv
        or ir.geometry.needs_jacobian_det
        or ir.geometry.needs_spatial_coord
        or ir.geometry.needs_cell_vertices
    ):
        for a in range(n_coord):
            lines.append(f"{b}const int cv_{a} = coord_dofmap[{a} * num_cells + cell];")
            for r in range(gdim):
                lines.append(f"{b}const {ctype} X_{a}_{r} = coords[cv_{a} * {gdim} + {r}];")

    # Affine Jacobian is constant across q: compute once per cell (x_phys still varies with q!)
    if ir.geometry.is_affine:
        lines.extend(
            emit_geometry_computation(
                ir,
                scalar_type,
                coord_load_expr="X_{a}_{r}",
                q_expr="0",
                indent=b,
                include_spatial_coord=False,
                include_jacobian=True,
            )
        )

    # Gather local coefficient DOFs into registers (unrolled scalars -> zero local memory!)
    for ce in ir.coeff_evals:
        ci = ce.coeff_index
        n_c = ce.table.scalar_num_dofs
        bs_c = ce.num_components
        for i in range(n_c):
            lines.append(
                f"{b}const int cdof_{ci}_{i} = coeff_dofmap_{ci}[{i} * num_cells + cell];"
            )
            for comp in range(bs_c):
                idx_expr = f"cdof_{ci}_{i} * {bs_c} + {comp}" if bs_c > 1 else f"cdof_{ci}_{i}"
                if ce.is_action_coeff and not is_scalar:
                    lines.append(
                        f"{b}const {ctype} u_{ci}_{comp}_{i} = "
                        f"(has_x_bc && x_bc_mask[{idx_expr}]) "
                        f"? {zero} : coeff_vec_{ci}[{idx_expr}];"
                    )
                else:
                    lines.append(
                        f"{b}const {ctype} u_{ci}_{comp}_{i} = coeff_vec_{ci}[{idx_expr}];"
                    )

    # Local test accumulators in registers
    is_block_diag = ir.mode == "block_diagonal"
    out_bs = (bs_test * bs_test) if is_block_diag else bs_test
    if not is_no_test:
        for comp in range(out_bs):
            for i in range(n_test):
                lines.append(f"{b}{ctype} y_loc_{comp}_{i} = {zero};")

    # Quadrature loop
    if n_q <= 4:
        lines.append(f"{b}#pragma unroll")
    lines.append(f"{b}for (int q = 0; q < {n_q}; ++q) {{")

    if not ir.geometry.is_affine or ir.geometry.needs_spatial_coord:
        lines.extend(
            emit_geometry_computation(
                ir,
                scalar_type,
                coord_load_expr="X_{a}_{r}",
                q_expr="q",
                indent=f"{b}    ",
                include_spatial_coord=True,
                include_jacobian=not ir.geometry.is_affine,
            )
        )

    # Stage 2 (B): Evaluate coefficients at quadrature point q
    for ce in ir.coeff_evals:
        ci = ce.coeff_index
        n_c = ce.table.scalar_num_dofs
        bs_c = ce.num_components
        v_tab, g_tab = coeff_table_names[ci]
        if ce.needs_value:
            for comp in range(bs_c):
                lines.append(f"{b}    {ctype} w{ci}_val_{comp} = {zero};")
                for i in range(n_c):
                    lines.append(
                        f"{b}    w{ci}_val_{comp} = fma({v_tab}[q * {n_c} + {i}], "
                        f"u_{ci}_{comp}_{i}, w{ci}_val_{comp});"
                    )
        if ce.needs_grad:
            for comp in range(bs_c):
                for ax in range(ir.tdim):
                    lines.append(f"{b}    {ctype} w{ci}_grad_{comp}_{ax} = {zero};")
                    for i in range(n_c):
                        lines.append(
                            f"{b}    w{ci}_grad_{comp}_{ax} = fma("
                            f"{g_tab}[({ax} * {n_q} + q) * {n_c} + {i}], "
                            f"u_{ci}_{comp}_{i}, w{ci}_grad_{comp}_{ax});"
                        )

    # Stage 3 (D): Scheduled quadrature-point physics DAG
    ent_expr = "idx" if is_tagged else "cell"
    n_ent_expr = "num_active_cells" if is_tagged else "num_cells"
    qd_load_fn = (
        (
            lambda slot: f"qdata["
            f"{format_qdata_index(ir.qdata_layout, slot, 'q', ent_expr, n_ent_expr, n_q)}]"
        )
        if (ir.num_qdata_slots > 0 and not is_qdata_setup)
        else None
    )
    if is_qdata_setup:
        sinks: dict[int, list[str]] = {}
        for slot, root_id in enumerate(ir.qdata_roots):
            qidx = format_qdata_index(ir.qdata_layout, slot, "q", ent_expr, n_ent_expr, n_q)
            sinks.setdefault(root_id, []).append(f"y[{qidx}] = {{expr}};")
        dag_lines, _ = emit_scheduled_dag(
            ir.qpoint_graph,
            plan.scheduled_graph,
            scalar_type,
            q_expr="q",
            vertex_expr_fn=lambda v, r, _side: f"X_{v}_{r}",
            indent=f"{b}    ",
            root_sinks=sinks,
        )
        lines.extend(dag_lines)
        lines.append(f"{b}}}")
        lines.append("}")
        return "\n".join(lines)

    dag_lines, expr_map = emit_scheduled_dag(
        ir.qpoint_graph,
        plan.scheduled_graph,
        scalar_type,
        q_expr="q",
        vertex_expr_fn=lambda v, r, _side: f"X_{v}_{r}",
        qdata_load_expr=qd_load_fn,
        indent=f"{b}    ",
    )
    lines.extend(dag_lines)

    if is_scalar:
        assert ir.scalar_root is not None
        lines.append(f"{b}    scalar_acc += {expr_map[ir.scalar_root]};")
        lines.append(f"{b}}}")
        lines.append("    }")
        lines.append(f"    const {ctype} blk_sum = cufc_block_reduce_sum(scalar_acc, s_red);")
        lines.append("    if (threadIdx.x == 0) {")
        lines.append("        atomicAdd(&y[0], blk_sum);")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines)

    # Stage 4 (B^T): Integrate into local test accumulators
    if ir.mode in ("diagonal", "block_diagonal"):
        for term in ir.diagonal_terms:
            w_expr = expr_map[term.node_id]
            comp = term.component
            for i in range(n_test):
                ba = (
                    f"c_test_phi[q * {n_test} + {i}]"
                    if term.test_deriv_axis is None
                    else f"c_test_dphi[({term.test_deriv_axis} * {n_q} + q) * {n_test} + {i}]"
                )
                bb = (
                    f"c_test_phi[q * {n_test} + {i}]"
                    if term.trial_deriv_axis is None
                    else f"c_test_dphi[({term.trial_deriv_axis} * {n_q} + q) * {n_test} + {i}]"
                )
                lines.append(
                    f"{b}    y_loc_{comp}_{i} = fma({w_expr}, ({ba} * {bb}), y_loc_{comp}_{i});"
                )
    else:
        for flux in ir.fluxes:
            f_expr = expr_map[flux.node_id]
            comp = flux.component
            for i in range(n_test):
                b_expr = (
                    f"c_test_phi[q * {n_test} + {i}]"
                    if flux.deriv_axis is None
                    else f"c_test_dphi[({flux.deriv_axis} * {n_q} + q) * {n_test} + {i}]"
                )
                lines.append(
                    f"{b}    y_loc_{comp}_{i} = fma({f_expr}, {b_expr}, y_loc_{comp}_{i});"
                )

    lines.append(f"{b}}}")

    # Stage 5 (G^T): Scatter back to global y with BC masking
    for i in range(n_test):
        lines.append(f"{b}const int tdof_{i} = test_dofmap[{i} * num_cells + cell];")
        for comp in range(out_bs):
            if is_block_diag:
                row_c = comp // bs_test
                col_c = comp % bs_test
                y_idx = f"tdof_{i} * {out_bs} + {comp}"
                bc_cond = (
                    f"has_y_bc && (y_bc_mask[tdof_{i} * {bs_test} + {row_c}] "
                    f"|| y_bc_mask[tdof_{i} * {bs_test} + {col_c}])"
                )
            else:
                y_idx = f"tdof_{i} * {bs_test} + {comp}" if bs_test > 1 else f"tdof_{i}"
                bc_cond = f"has_y_bc && y_bc_mask[{y_idx}]"
            write_stmt = (
                f"y[{y_idx}] = y_loc_{comp}_{i};"
                if is_dg
                else f"atomicAdd(&y[{y_idx}], y_loc_{comp}_{i});"
            )
            lines.append(f"{b}if (!({bc_cond})) {{ {write_stmt} }}")

    lines.append("}")
    return "\n".join(lines)


def _emit_cooperative_cell_kernel(
    ir: KernelIR,
    plan: LaunchPlan,
    scalar_type: ScalarTypeName,
    coeff_table_names: dict[int, tuple[str, str]],
    *,
    cells_per_block_override: int | None = None,
    min_blocks_override: int | None = None,
) -> str:
    """Emit a warp- or block-per-cell shared-memory kernel with zero thread-local arrays.

    Layout of ``__shared__`` memory per active cell in the thread block:
      1. ``s_coords[n_coord * gdim]`` (if geometry is needed)
      2. ``s_coeff_{c}[n_dof_c * bs_c]`` for each referenced coefficient
      3. ``s_out[n_q * n_outputs]`` holding Stage D fluxes or diagonal weights per qpoint
    """
    ctype = cpp_scalar_type(scalar_type)
    zero = format_literal(0.0, scalar_type)
    n_coord = ir.coord_table.scalar_num_dofs
    gdim = ir.gdim
    n_q = ir.quadrature.num_points
    is_scalar = ir.mode == "scalar"
    is_qdata_setup = ir.mode == "qdata_setup"
    is_no_test = is_scalar or is_qdata_setup
    n_test = 1 if ir.test_table is None else ir.test_table.scalar_num_dofs
    bs_test = 1 if ir.test_table is None else ir.test_table.block_size
    is_dg = False if ir.test_table is None else ir.test_table.is_discontinuous

    # Determine threads per cell and cells per block for this cooperative kernel.
    if plan.strategy == ExecutionStrategy.WARP_PER_CELL:
        # Sub-warp cooperative cell: tpc divides 32 (4, 8, 16, or 32) so every cell stays
        # strictly inside one physical warp and __syncwarp() is race-free with zero __syncthreads!
        tpc = plan.block_dim[0] if plan.block_dim[0] in (4, 8, 16, 32) else 32
        cpb = (
            cells_per_block_override
            if cells_per_block_override is not None
            else plan.cells_per_block
        )
        sync_stmt = "__syncwarp();"
    else:
        # Block-per-cell (simplex high-order OR general fallback)
        tpc = min(256, max(32, ((max(n_q, n_test) + 31) // 32) * 32))
        cpb = 1
        sync_stmt = "__syncthreads();"

    needs_coords = (
        ir.geometry.needs_jacobian
        or ir.geometry.needs_jacobian_inv
        or ir.geometry.needs_jacobian_det
        or ir.geometry.needs_spatial_coord
        or ir.geometry.needs_cell_vertices
    )
    n_outputs = (
        0
        if is_no_test
        else (
            len(ir.diagonal_terms)
            if ir.mode in ("diagonal", "block_diagonal")
            else len(ir.fluxes)
        )
    )

    # Compute exact per-cell shared memory offsets (in units of Scalar)
    offset = 0
    coord_off = offset
    if needs_coords:
        offset += n_coord * gdim

    coeff_offs: dict[int, int] = {}
    cell_const_coeffs: list[CoeffEvalSpec] = []
    for ce in ir.coeff_evals:
        if _is_cell_constant_coeff(ce):
            cell_const_coeffs.append(ce)
            continue
        coeff_offs[ce.coeff_index] = offset
        offset += ce.table.scalar_num_dofs * ce.num_components

    out_off = offset
    if not is_no_test:
        offset += n_q * max(1, n_outputs)
    # Pad per-cell shared stride to odd number of elements if needed for clean alignment
    cell_smem_scalars = offset + (1 if offset % 2 == 1 and scalar_type == "float32" else 0)
    total_smem_scalars = max(1, cpb * cell_smem_scalars)

    threads_per_block = tpc * cpb
    min_blocks = min_blocks_override if min_blocks_override is not None else plan.min_blocks_per_sm
    params = ",\n    ".join(_kernel_signature_params(ir, scalar_type))

    lines: list[str] = [
        f'extern "C" __global__ void __launch_bounds__({threads_per_block}, {min_blocks})',
        f"{ir.name}(",
        f"    {params}",
        ") {",
        f"    __shared__ {ctype} smem[{total_smem_scalars}];",
    ]
    if is_scalar:
        _, smem_red_scalars = emit_block_reduce_sum_helper(scalar_type, threads_per_block)
        lines.append(f"    __shared__ {ctype} s_red[{smem_red_scalars}];")
        lines.append(f"    {ctype} scalar_acc = {zero};")

    is_tagged = ir.subdomain_id != "everywhere"
    if cpb > 1:
        if is_tagged:
            lines.extend(
                [
                    "    const int tid = threadIdx.x;",
                    "    const int local_cell = threadIdx.y;",
                    f"    const int cidx = blockIdx.x * {cpb} + local_cell;",
                    "    const bool active = (cidx < num_active_cells);",
                    "    const int cell = active ? active_cells[cidx] : 0;",
                    f"    {ctype}* s_cell = smem + local_cell * {cell_smem_scalars};",
                ]
            )
        else:
            lines.extend(
                [
                    "    const int tid = threadIdx.x;",
                    "    const int local_cell = threadIdx.y;",
                    f"    const int cell = blockIdx.x * {cpb} + local_cell;",
                    "    const bool active = (cell < num_cells);",
                    f"    {ctype}* s_cell = smem + local_cell * {cell_smem_scalars};",
                ]
            )
    else:
        if is_tagged:
            lines.extend(
                [
                    "    const int tid = threadIdx.x;",
                    "    const int cidx = blockIdx.x;",
                    "    const bool active = (cidx < num_active_cells);",
                    "    const int cell = active ? active_cells[cidx] : 0;",
                    f"    {ctype}* s_cell = smem;",
                ]
            )
        else:
            lines.extend(
                [
                    "    const int tid = threadIdx.x;",
                    "    const int cell = blockIdx.x;",
                    "    const bool active = (cell < num_cells);",
                    f"    {ctype}* s_cell = smem;",
                ]
            )

    lines.append("    const bool has_y_bc = (y_bc_mask != nullptr);")
    lines.append("    const bool has_x_bc = (x_bc_mask != nullptr);")

    # Stage 1 (G): Cooperative load of vertex coordinates into __shared__
    if needs_coords:
        lines.append(f"    {ctype}* s_coords = s_cell + {coord_off};")
        lines.append(
            f"    if (active) for (int idx = tid; idx < {n_coord * gdim}; idx += {tpc}) {{"
        )
        lines.append(f"        const int a = idx / {gdim};")
        lines.append(f"        const int r = idx - a * {gdim};")
        lines.append(f"        const int v = coord_dofmap[cell * {n_coord} + a];")
        lines.append(f"        s_coords[idx] = coords[v * {gdim} + r];")
        lines.append("    }")

    # Cooperative load of coefficient DOFs into __shared__ (with BC masking on action coeff)
    for ce in ir.coeff_evals:
        if ce.coeff_index not in coeff_offs:
            continue
        ci = ce.coeff_index
        n_c = ce.table.scalar_num_dofs
        bs_c = ce.num_components
        total_c = n_c * bs_c
        lines.append(f"    {ctype}* s_u{ci} = s_cell + {coeff_offs[ci]};")
        lines.append(f"    if (active) for (int idx = tid; idx < {total_c}; idx += {tpc}) {{")
        if bs_c > 1:
            lines.append(f"        const int i = idx / {bs_c};")
            lines.append(f"        const int comp = idx - i * {bs_c};")
            lines.append(
                f"        const int gdof = coeff_dofmap_{ci}[cell * {n_c} + i] * {bs_c} + comp;"
            )
        else:
            lines.append(f"        const int gdof = coeff_dofmap_{ci}[cell * {n_c} + idx];")
        if ce.is_action_coeff:
            lines.append(
                f"        s_u{ci}[idx] = "
                f"(has_x_bc && x_bc_mask[gdof]) ? {zero} : coeff_vec_{ci}[gdof];"
            )
        else:
            lines.append(f"        s_u{ci}[idx] = coeff_vec_{ci}[gdof];")
        lines.append("    }")

    if needs_coords or coeff_offs:
        lines.append(f"    {sync_stmt}")

    # Affine Jacobian is constant across q: compute once per thread (x_phys still varies with q!)
    if not is_no_test:
        lines.append(f"    {ctype}* s_out = s_cell + {out_off};")
    lines.append("    if (active) {")
    for ce in cell_const_coeffs:
        ci = ce.coeff_index
        bs_c = ce.num_components
        lines.append(f"        const int c_dof_{ci} = coeff_dofmap_{ci}[cell];")
        for comp in range(bs_c):
            gdof_expr = f"c_dof_{ci} * {bs_c} + {comp}" if bs_c > 1 else f"c_dof_{ci}"
            if ce.is_action_coeff:
                lines.append(
                    f"        const {ctype} w{ci}_val_{comp} = "
                    f"(has_x_bc && x_bc_mask[{gdof_expr}]) ? {zero} : coeff_vec_{ci}[{gdof_expr}];"
                )
            else:
                lines.append(
                    f"        const {ctype} w{ci}_val_{comp} = coeff_vec_{ci}[{gdof_expr}];"
                )
    if ir.geometry.is_affine:
        lines.extend(
            emit_geometry_computation(
                ir,
                scalar_type,
                coord_load_expr="s_coords[{a} * {gdim} + {r}]",
                q_expr="0",
                indent="        ",
                include_spatial_coord=False,
                include_jacobian=True,
            )
        )

    # Stage 2 (B) + Stage 3 (D): Quadrature-point parallel evaluation
    lines.append(f"        for (int q = tid; q < {n_q}; q += {tpc}) {{")

    if not ir.geometry.is_affine or ir.geometry.needs_spatial_coord:
        lines.extend(
            emit_geometry_computation(
                ir,
                scalar_type,
                coord_load_expr="s_coords[{a} * {gdim} + {r}]",
                q_expr="q",
                indent="            ",
                include_spatial_coord=True,
                include_jacobian=not ir.geometry.is_affine,
            )
        )

    for ce in ir.coeff_evals:
        if ce.coeff_index not in coeff_offs:
            continue
        ci = ce.coeff_index
        n_c = ce.table.scalar_num_dofs
        bs_c = ce.num_components
        v_tab, g_tab = coeff_table_names[ci]
        if ce.needs_value:
            for comp in range(bs_c):
                lines.append(f"            {ctype} w{ci}_val_{comp} = {zero};")
                lines.append(f"            for (int i = 0; i < {n_c}; ++i) {{")
                u_idx = f"i * {bs_c} + {comp}" if bs_c > 1 else "i"
                lines.append(
                    f"                w{ci}_val_{comp} = fma({v_tab}[q * {n_c} + i], "
                    f"s_u{ci}[{u_idx}], w{ci}_val_{comp});"
                )
                lines.append("            }")
        if ce.needs_grad:
            for comp in range(bs_c):
                for ax in range(ir.tdim):
                    lines.append(f"            {ctype} w{ci}_grad_{comp}_{ax} = {zero};")
                    lines.append(f"            for (int i = 0; i < {n_c}; ++i) {{")
                    u_idx = f"i * {bs_c} + {comp}" if bs_c > 1 else "i"
                    lines.append(
                        f"                w{ci}_grad_{comp}_{ax} = fma("
                        f"{g_tab}[({ax} * {n_q} + q) * {n_c} + i], "
                        f"s_u{ci}[{u_idx}], w{ci}_grad_{comp}_{ax});"
                    )
                    lines.append("            }")

    if is_scalar:
        assert ir.scalar_root is not None
        dag_lines, expr_map = emit_scheduled_dag(
            ir.qpoint_graph,
            plan.scheduled_graph,
            scalar_type,
            q_expr="q",
            vertex_expr_fn=lambda v, r, _side: f"s_coords[{v} * {gdim} + {r}]",
            indent="            ",
        )
        lines.extend(dag_lines)
        lines.append(f"            scalar_acc += {expr_map[ir.scalar_root]};")
        lines.append("        }")
        lines.append("    }")
        lines.append(f"    const {ctype} blk_sum = cufc_block_reduce_sum(scalar_acc, s_red);")
        if cpb > 1:
            lines.append("    if (threadIdx.x == 0 && threadIdx.y == 0) {")
        else:
            lines.append("    if (threadIdx.x == 0) {")
        lines.append("        atomicAdd(&y[0], blk_sum);")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines)

    ent_expr_c = "cidx" if is_tagged else "cell"
    n_ent_expr_c = "num_active_cells" if is_tagged else "num_cells"
    if is_qdata_setup:
        sinks_c: dict[int, list[str]] = {}
        for slot, root_id in enumerate(ir.qdata_roots):
            qidx = format_qdata_index(ir.qdata_layout, slot, "q", ent_expr_c, n_ent_expr_c, n_q)
            sinks_c.setdefault(root_id, []).append(f"y[{qidx}] = {{expr}};")
        dag_lines, _ = emit_scheduled_dag(
            ir.qpoint_graph,
            plan.scheduled_graph,
            scalar_type,
            q_expr="q",
            vertex_expr_fn=lambda v, r, _side: f"s_coords[{v} * {gdim} + {r}]",
            indent="            ",
            root_sinks=sinks_c,
        )
        lines.extend(dag_lines)
        lines.append("        }")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines)

    qd_load_fn_c = (
        (
            lambda slot: f"qdata["
            f"{format_qdata_index(ir.qdata_layout, slot, 'q', ent_expr_c, n_ent_expr_c, n_q)}]"
        )
        if ir.num_qdata_slots > 0
        else None
    )

    # Sink each Stage D output into __shared__ as soon as its root node is computed
    # so ptxas can immediately free output registers on large multi-component DAGs.
    root_sinks: dict[int, list[str]] = {}
    for k, root_id in enumerate(ir.output_roots):
        root_sinks.setdefault(root_id, []).append(f"s_out[q * {n_outputs} + {k}] = {{expr}};")

    dag_lines, _ = emit_scheduled_dag(
        ir.qpoint_graph,
        plan.scheduled_graph,
        scalar_type,
        q_expr="q",
        vertex_expr_fn=lambda v, r, _side: f"s_coords[{v} * {gdim} + {r}]",
        qdata_load_expr=qd_load_fn_c,
        indent="            ",
        root_sinks=root_sinks,
    )
    lines.extend(dag_lines)

    lines.append("        }")
    lines.append("    }")
    lines.append(f"    {sync_stmt}")

    # Stage 4 (B^T) + Stage 5 (G^T): DOF-parallel integration and scatter
    is_block_diag = ir.mode == "block_diagonal"
    out_bs = (bs_test * bs_test) if is_block_diag else bs_test
    lines.append(f"    if (active) for (int i = tid; i < {n_test}; i += {tpc}) {{")
    for comp in range(out_bs):
        lines.append(f"        {ctype} y_acc_{comp} = {zero};")

    lines.append(f"        for (int q = 0; q < {n_q}; ++q) {{")
    if ir.mode in ("diagonal", "block_diagonal"):
        for k, term in enumerate(ir.diagonal_terms):
            comp = term.component
            ba = (
                f"c_test_phi[q * {n_test} + i]"
                if term.test_deriv_axis is None
                else f"c_test_dphi[({term.test_deriv_axis} * {n_q} + q) * {n_test} + i]"
            )
            bb = (
                f"c_test_phi[q * {n_test} + i]"
                if term.trial_deriv_axis is None
                else f"c_test_dphi[({term.trial_deriv_axis} * {n_q} + q) * {n_test} + i]"
            )
            lines.append(
                f"            y_acc_{comp} = fma(s_out[q * {n_outputs} + {k}], "
                f"({ba} * {bb}), y_acc_{comp});"
            )
    else:
        for k, flux in enumerate(ir.fluxes):
            comp = flux.component
            b_expr = (
                f"c_test_phi[q * {n_test} + i]"
                if flux.deriv_axis is None
                else f"c_test_dphi[({flux.deriv_axis} * {n_q} + q) * {n_test} + i]"
            )
            lines.append(
                f"            y_acc_{comp} = fma(s_out[q * {n_outputs} + {k}], "
                f"{b_expr}, y_acc_{comp});"
            )
    lines.append("        }")

    lines.append(f"        const int base_dof = test_dofmap[cell * {n_test} + i];")
    for comp in range(out_bs):
        if is_block_diag:
            row_c = comp // bs_test
            col_c = comp % bs_test
            y_idx = f"base_dof * {out_bs} + {comp}"
            bc_cond = (
                f"has_y_bc && (y_bc_mask[base_dof * {bs_test} + {row_c}] "
                f"|| y_bc_mask[base_dof * {bs_test} + {col_c}])"
            )
        else:
            y_idx = f"base_dof * {bs_test} + {comp}" if bs_test > 1 else "base_dof"
            bc_cond = f"has_y_bc && y_bc_mask[{y_idx}]"
        write_stmt = (
            f"y[{y_idx}] = y_acc_{comp};"
            if is_dg
            else f"atomicAdd(&y[{y_idx}], y_acc_{comp});"
        )
        lines.append(f"        if (!({bc_cond})) {{ {write_stmt} }}")

    lines.append("    }")
    lines.append("}")
    return "\n".join(lines)


def generate_simplex_cuda_source(
    ir: KernelIR,
    plan: LaunchPlan,
    *,
    scalar_type: ScalarTypeName = "float64",
    cells_per_block_override: int | None = None,
    min_blocks_per_sm_override: int | None = None,
) -> tuple[str, tuple[int, int, int], int, DofmapLayout]:
    """Generate complete self-contained CUDA C++ source for ``ir`` and ``plan``.

    Returns ``(cuda_source, actual_block_dim, actual_cells_per_block, actual_dofmap_layout)``.
    """
    const_decls, coeff_table_names = _emit_constant_tables(ir, scalar_type)
    header = "\n\n".join(const_decls)

    if plan.strategy == ExecutionStrategy.ONE_THREAD_PER_CELL:
        cpb = (
            cells_per_block_override
            if cells_per_block_override is not None
            else plan.cells_per_block
        )
        body = _emit_one_thread_per_cell(
            ir,
            plan,
            scalar_type,
            coeff_table_names,
            threads_override=cpb,
            min_blocks_override=min_blocks_per_sm_override,
        )
        actual_block = (cpb, 1, 1)
        actual_cpb = cpb
        actual_layout = DofmapLayout.SOA
    else:
        body = _emit_cooperative_cell_kernel(
            ir,
            plan,
            scalar_type,
            coeff_table_names,
            cells_per_block_override=cells_per_block_override,
            min_blocks_override=min_blocks_per_sm_override,
        )
        if plan.strategy == ExecutionStrategy.WARP_PER_CELL:
            tpc = plan.block_dim[0] if plan.block_dim[0] in (4, 8, 16, 32) else 32
            cpb = (
                cells_per_block_override
                if cells_per_block_override is not None
                else plan.cells_per_block
            )
            actual_block = (tpc, cpb, 1)
            actual_cpb = cpb
        else:
            n_q = ir.quadrature.num_points
            n_test = 1 if ir.test_table is None else ir.test_table.scalar_num_dofs
            tpc = min(256, max(32, ((max(n_q, n_test) + 31) // 32) * 32))
            actual_block = (tpc, 1, 1)
            actual_cpb = 1
        actual_layout = DofmapLayout.AOS

    if ir.mode == "scalar":
        threads_total = actual_block[0] * actual_block[1] * actual_block[2]
        helper_src, _ = emit_block_reduce_sum_helper(scalar_type, threads_total)
        header = f"{header}\n\n{helper_src}" if header else helper_src

    source = f"{header}\n\n{body}\n" if header else f"{body}\n"
    return source, actual_block, actual_cpb, actual_layout


def generate_bc_identity_source(scalar_type: ScalarTypeName = "float64") -> str:
    """Emit tiny 1D CUDA helper kernels enforcing Dirichlet BC identity on GPU vectors."""
    ctype = cpp_scalar_type(scalar_type)
    one = format_literal(1.0, scalar_type)
    return f"""
extern "C" __global__ void __launch_bounds__(256)
cufc_apply_bc_identity(
    int n,
    const unsigned char* __restrict__ bc_mask,
    const {ctype}* __restrict__ x,
    {ctype}* __restrict__ y
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && bc_mask[i]) {{
        y[i] = x[i];
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_add_bc_identity(
    int n,
    const unsigned char* __restrict__ bc_mask,
    const {ctype}* __restrict__ x,
    {ctype}* __restrict__ y
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && bc_mask[i]) {{
        y[i] += x[i];
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_apply_bc_diagonal_ones(
    int n,
    const unsigned char* __restrict__ bc_mask,
    {ctype}* __restrict__ d
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && bc_mask[i]) {{
        d[i] = {one};
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_apply_bc_block_diagonal_eye(
    int n_scalar,
    int b,
    const unsigned char* __restrict__ bc_mask,
    {ctype}* __restrict__ d_blocks
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_scalar) return;
    for (int c = 0; c < b; ++c) {{
        if (bc_mask[i * b + c]) {{
            d_blocks[(i * b + c) * b + c] = {one};
        }}
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_scatter_bc_values(
    int n_bc,
    const int* __restrict__ bc_indices,
    const {ctype}* __restrict__ compact_vals,
    {ctype}* __restrict__ full_vals
) {{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_bc) {{
        full_vals[bc_indices[k]] = compact_vals[k];
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_apply_bc_values(
    int n_bc,
    const int* __restrict__ bc_indices,
    const {ctype}* __restrict__ full_vals,
    {ctype}* __restrict__ u
) {{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_bc) {{
        const int dof = bc_indices[k];
        u[dof] = full_vals[dof];
    }}
}}
""".lstrip()
