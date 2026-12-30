"""Two-way GPU sum-factorization CUDA kernel generator for quads (2D) and hexes (3D)."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import numpy.typing as npt

from cufem.cufc.codegen.cuda_emitter import (
    ScalarTypeName,
    cpp_scalar_type,
    emit_block_reduce_sum_helper,
    emit_constant_array,
    emit_kernel_signature_params,
    emit_scheduled_dag,
    format_literal,
    format_qdata_index,
)
from cufem.cufc.ir.gpu_ir import KernelIR
from cufem.cufc.ir.sum_factorization import (
    STATIC_SMEM_LIMIT_BYTES,
    SumFactPlan,
    build_diagonal_1d_tables,
    compute_3d_diag_smem_scalars,
    compute_sumfact_smem,
    diag_table_for_axis,
    needs_geometry,
    shared_table_specs_3d,
    slab_slice_3d,
)
from cufem.cufc.optimize.strategy import DofmapLayout, LaunchPlan


def _emit_int_constant_array(name: str, arr: npt.NDArray[np.int32], per_line: int = 16) -> str:
    flat = np.ascontiguousarray(arr, dtype=np.int32).ravel()
    items = [str(int(v)) for v in flat]
    lines = [f"__constant__ int {name}[{flat.size}] = {{"]
    for i in range(0, len(items), per_line):
        chunk = ", ".join(items[i : i + per_line])
        comma = "," if i + per_line < len(items) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def _build_vertex_expr_fn(sf: SumFactPlan, gdim: int) -> Callable[[int, int, int], str]:
    """Map Basix vertex index ``(v, comp, side)`` to tensor-product ``s_coords`` slot."""
    perm = sf.coord_tp.dof_permutation
    if perm is not None:
        inv_perm = {int(basix_i): int(tp_i) for tp_i, basix_i in enumerate(perm)}
        return lambda v, r, _side: f"s_coords[{inv_perm[v]} * {gdim} + {r}]"
    return lambda v, r, _side: f"s_coords[{v} * {gdim} + {r}]"


def _emit_1d_tables(
    ir: KernelIR,
    sf: SumFactPlan,
    scalar_type: ScalarTypeName,
) -> tuple[list[str], dict[int, tuple[str, str, str | None]], str | None, str | None]:
    """Emit compact 1D ``__constant__`` basis/derivative/permutation tables.

    Returns ``(decls, coeff_table_map, test_perm_name, coord_perm_name)`` where
    ``coeff_table_map[coeff_idx] = (B_name, D_name, perm_name)``.
    """
    decls: list[str] = []
    assert ir.quadrature.weights_1d is not None
    decls.append(emit_constant_array("c_quad_w1d", ir.quadrature.weights_1d[0], scalar_type))

    coord_perm_name: str | None = None
    if needs_geometry(ir):
        decls.append(emit_constant_array("c_coord_B", sf.coord_tp.basis_1d[0], scalar_type))
        decls.append(emit_constant_array("c_coord_D", sf.coord_tp.deriv_1d[0], scalar_type))
        if sf.coord_tp.dof_permutation is not None:
            coord_perm_name = "c_coord_perm"
            decls.append(_emit_int_constant_array(coord_perm_name, sf.coord_tp.dof_permutation))

    # Test 1D tables (isotropic across axes on quad/hex; absent in scalar mode)
    test_perm_name: str | None = None
    emitted: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], str, str]] = []
    emitted_perms: list[tuple[npt.NDArray[np.int32], str]] = []
    if sf.test_tp is not None:
        decls.append(emit_constant_array("c_test_B", sf.test_tp.basis_1d[0], scalar_type))
        decls.append(emit_constant_array("c_test_D", sf.test_tp.deriv_1d[0], scalar_type))
        if sf.is_diagonal:
            bb, bd, dd = build_diagonal_1d_tables(sf.test_tp)
            decls.append(emit_constant_array("c_test_BB", bb[0], scalar_type))
            decls.append(emit_constant_array("c_test_BD", bd[0], scalar_type))
            decls.append(emit_constant_array("c_test_DD", dd[0], scalar_type))

        if sf.test_tp.dof_permutation is not None:
            test_perm_name = "c_test_perm"
            decls.append(_emit_int_constant_array(test_perm_name, sf.test_tp.dof_permutation))

        emitted.append((sf.test_tp.basis_1d[0], sf.test_tp.deriv_1d[0], "c_test_B", "c_test_D"))
        if sf.test_tp.dof_permutation is not None and test_perm_name is not None:
            emitted_perms.append((sf.test_tp.dof_permutation, test_perm_name))

    coeff_map: dict[int, tuple[str, str, str | None]] = {}
    for cp in sf.coeff_plans:
        if cp.is_cell_constant:
            coeff_map[cp.coeff_index] = ("", "", None)
            continue
        b1 = cp.tp.basis_1d[0]
        d1 = cp.tp.deriv_1d[0]
        b_name = ""
        d_name = ""
        for prev_b, prev_d, pb_name, pd_name in emitted:
            if (
                b1.shape == prev_b.shape
                and np.allclose(b1, prev_b, atol=1e-14)
                and np.allclose(d1, prev_d, atol=1e-14)
            ):
                b_name, d_name = pb_name, pd_name
                break
        if not b_name:
            b_name = f"c_u{cp.coeff_index}_B"
            d_name = f"c_u{cp.coeff_index}_D"
            decls.append(emit_constant_array(b_name, b1, scalar_type))
            decls.append(emit_constant_array(d_name, d1, scalar_type))
            emitted.append((b1, d1, b_name, d_name))

        perm_name: str | None = None
        if cp.tp.dof_permutation is not None:
            for prev_p, pp_name in emitted_perms:
                if prev_p.shape == cp.tp.dof_permutation.shape and np.array_equal(
                    prev_p, cp.tp.dof_permutation
                ):
                    perm_name = pp_name
                    break
            if perm_name is None:
                perm_name = f"c_u{cp.coeff_index}_perm"
                decls.append(_emit_int_constant_array(perm_name, cp.tp.dof_permutation))
                emitted_perms.append((cp.tp.dof_permutation, perm_name))

        coeff_map[cp.coeff_index] = (b_name, d_name, perm_name)

    return decls, coeff_map, test_perm_name, coord_perm_name


def _emit_tp_geometry_at_qpoint(
    ir: KernelIR,
    sf: SumFactPlan,
    scalar_type: ScalarTypeName,
    *,
    indent: str,
    coord_xy_b_tab: str = "c_coord_B",
    coord_xy_d_tab: str = "c_coord_D",
) -> list[str]:
    """Emit 1D-factorized Jacobian, inverse, detJ, and spatial coords at ``(qx, qy[, qz])``."""
    geom = ir.geometry
    needs_jac = geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det
    if not (needs_jac or geom.needs_spatial_coord):
        return []
    ctype = cpp_scalar_type(scalar_type)
    zero = format_literal(0.0, scalar_type)
    one = format_literal(1.0, scalar_type)
    pc = sf.coord_tp.num_dofs_1d[0]
    dim = sf.dim
    gdim = ir.gdim
    lines: list[str] = []

    if dim == 2:
        for r in range(gdim):
            if geom.needs_spatial_coord:
                lines.append(f"{indent}{ctype} x_phys_{r} = {zero};")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}{ctype} J_{r}_0 = {zero};")
                lines.append(f"{indent}{ctype} J_{r}_1 = {zero};")
            lines.append(f"{indent}#pragma unroll")
            lines.append(f"{indent}for (int ax = 0; ax < {pc}; ++ax) {{")
            lines.append(f"{indent}    {ctype} sy_b = {zero};")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}    {ctype} sy_d = {zero};")
            lines.append(f"{indent}    #pragma unroll")
            lines.append(f"{indent}    for (int ay = 0; ay < {pc}; ++ay) {{")
            lines.append(
                f"{indent}        const {ctype} xr = s_coords[(ax * {pc} + ay) * {gdim} + {r}];"
            )
            lines.append(f"{indent}        sy_b = fma(c_coord_B[qy * {pc} + ay], xr, sy_b);")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}        sy_d = fma(c_coord_D[qy * {pc} + ay], xr, sy_d);")
            lines.append(f"{indent}    }}")
            lines.append(f"{indent}    const {ctype} bx = c_coord_B[qx * {pc} + ax];")
            if geom.needs_spatial_coord:
                lines.append(f"{indent}    x_phys_{r} = fma(bx, sy_b, x_phys_{r});")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}    const {ctype} dx = c_coord_D[qx * {pc} + ax];")
                lines.append(f"{indent}    J_{r}_0 = fma(dx, sy_b, J_{r}_0);")
                lines.append(f"{indent}    J_{r}_1 = fma(bx, sy_d, J_{r}_1);")
            lines.append(f"{indent}}}")

        if geom.needs_jacobian_inv or geom.needs_jacobian_det:
            lines.append(f"{indent}const {ctype} detJ = J_0_0 * J_1_1 - J_0_1 * J_1_0;")
            if geom.needs_jacobian_inv:
                lines.append(f"{indent}const {ctype} inv_detJ = {one} / detJ;")
                lines.append(f"{indent}const {ctype} K_0_0 = J_1_1 * inv_detJ;")
                lines.append(f"{indent}const {ctype} K_0_1 = -J_0_1 * inv_detJ;")
                lines.append(f"{indent}const {ctype} K_1_0 = -J_1_0 * inv_detJ;")
                lines.append(f"{indent}const {ctype} K_1_1 = J_0_0 * inv_detJ;")
    else:
        # 3D hex: 1D-factorized over (ax, ay, az) < pc
        for r in range(gdim):
            if geom.needs_spatial_coord:
                lines.append(f"{indent}{ctype} x_phys_{r} = {zero};")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}{ctype} J_{r}_0 = {zero};")
                lines.append(f"{indent}{ctype} J_{r}_1 = {zero};")
                lines.append(f"{indent}{ctype} J_{r}_2 = {zero};")
            lines.append(f"{indent}#pragma unroll")
            lines.append(f"{indent}for (int ax = 0; ax < {pc}; ++ax) {{")
            lines.append(f"{indent}    {ctype} syz_bb = {zero};")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}    {ctype} syz_db = {zero};")
                lines.append(f"{indent}    {ctype} syz_bd = {zero};")
            lines.append(f"{indent}    #pragma unroll")
            lines.append(f"{indent}    for (int ay = 0; ay < {pc}; ++ay) {{")
            lines.append(f"{indent}        {ctype} sz_b = {zero};")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}        {ctype} sz_d = {zero};")
            lines.append(f"{indent}        #pragma unroll")
            lines.append(f"{indent}        for (int az = 0; az < {pc}; ++az) {{")
            lines.append(
                f"{indent}            const {ctype} xr = "
                f"s_coords[((ax * {pc} + ay) * {pc} + az) * {gdim} + {r}];"
            )
            lines.append(f"{indent}            sz_b = fma(c_coord_B[qz * {pc} + az], xr, sz_b);")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(
                    f"{indent}            sz_d = fma(c_coord_D[qz * {pc} + az], xr, sz_d);"
                )
            lines.append(f"{indent}        }}")
            lines.append(f"{indent}        const {ctype} by = {coord_xy_b_tab}[qy * {pc} + ay];")
            lines.append(f"{indent}        syz_bb = fma(by, sz_b, syz_bb);")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(
                    f"{indent}        const {ctype} dy = {coord_xy_d_tab}[qy * {pc} + ay];"
                )
                lines.append(f"{indent}        syz_db = fma(dy, sz_b, syz_db);")
                lines.append(f"{indent}        syz_bd = fma(by, sz_d, syz_bd);")
            lines.append(f"{indent}    }}")
            lines.append(f"{indent}    const {ctype} bx = {coord_xy_b_tab}[qx * {pc} + ax];")
            if geom.needs_spatial_coord:
                lines.append(f"{indent}    x_phys_{r} = fma(bx, syz_bb, x_phys_{r});")
            if geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det:
                lines.append(f"{indent}    const {ctype} dx = {coord_xy_d_tab}[qx * {pc} + ax];")
                lines.append(f"{indent}    J_{r}_0 = fma(dx, syz_bb, J_{r}_0);")
                lines.append(f"{indent}    J_{r}_1 = fma(bx, syz_db, J_{r}_1);")
                lines.append(f"{indent}    J_{r}_2 = fma(bx, syz_bd, J_{r}_2);")
            lines.append(f"{indent}}}")

        if geom.needs_jacobian_inv or geom.needs_jacobian_det:
            lines.append(f"{indent}const {ctype} c00 = J_1_1 * J_2_2 - J_1_2 * J_2_1;")
            lines.append(f"{indent}const {ctype} c01 = J_1_2 * J_2_0 - J_1_0 * J_2_2;")
            lines.append(f"{indent}const {ctype} c02 = J_1_0 * J_2_1 - J_1_1 * J_2_0;")
            lines.append(f"{indent}const {ctype} detJ = J_0_0 * c00 + J_0_1 * c01 + J_0_2 * c02;")
            if geom.needs_jacobian_inv:
                lines.append(f"{indent}const {ctype} inv_detJ = {one} / detJ;")
                lines.append(f"{indent}const {ctype} K_0_0 = c00 * inv_detJ;")
                lines.append(
                    f"{indent}const {ctype} K_0_1 = (J_0_2 * J_2_1 - J_0_1 * J_2_2) * inv_detJ;"
                )
                lines.append(
                    f"{indent}const {ctype} K_0_2 = (J_0_1 * J_1_2 - J_0_2 * J_1_1) * inv_detJ;"
                )
                lines.append(f"{indent}const {ctype} K_1_0 = c01 * inv_detJ;")
                lines.append(
                    f"{indent}const {ctype} K_1_1 = (J_0_0 * J_2_2 - J_0_2 * J_2_0) * inv_detJ;"
                )
                lines.append(
                    f"{indent}const {ctype} K_1_2 = (J_0_2 * J_1_0 - J_0_0 * J_1_2) * inv_detJ;"
                )
                lines.append(f"{indent}const {ctype} K_2_0 = c02 * inv_detJ;")
                lines.append(
                    f"{indent}const {ctype} K_2_1 = (J_0_1 * J_2_0 - J_0_0 * J_2_1) * inv_detJ;"
                )
                lines.append(
                    f"{indent}const {ctype} K_2_2 = (J_0_0 * J_1_1 - J_0_1 * J_1_0) * inv_detJ;"
                )

    return lines


def _batch_offset_prefix(b: int, slice_scalars: int) -> str:
    return f"{b * slice_scalars} + " if b > 0 else ""


def _check_static_smem_limit(
    kernel_name: str,
    total_smem_scalars: int,
    scalar_bytes: int,
    cpb: int,
    cell_scalars: int,
    extra_red_scalars: int = 0,
) -> None:
    total_bytes = (total_smem_scalars + extra_red_scalars) * scalar_bytes
    if total_bytes > STATIC_SMEM_LIMIT_BYTES:
        raise ValueError(
            f"Kernel {kernel_name!r} requires {total_bytes} B of static __shared__ memory "
            f"(cpb={cpb}, cell_scalars={cell_scalars}, red_scalars={extra_red_scalars}, "
            f"scalar_bytes={scalar_bytes}), exceeding CUDA's {STATIC_SMEM_LIMIT_BYTES} B limit."
        )


def _emit_2d_quad_kernel(
    ir: KernelIR,
    sf: SumFactPlan,
    plan: LaunchPlan,
    scalar_type: ScalarTypeName,
    coeff_map: dict[int, tuple[str, str, str | None]],
    test_perm_name: str | None,
    coord_perm_name: str | None,
    *,
    cells_per_block_override: int | None = None,
    min_blocks_per_sm_override: int | None = None,
) -> tuple[str, tuple[int, int, int], int]:
    """Emit a 2D quadrilateral two-way sum-factorization kernel using ``(M, M, K)`` blocks."""
    ctype = cpp_scalar_type(scalar_type)
    scalar_bytes = 4 if scalar_type == "float32" else 8
    zero = format_literal(0.0, scalar_type)
    M = sf.m1d
    pad_M = sf.pad_m1d
    Q = sf.q1d
    Pt = sf.p1d_test
    Pc = sf.coord_tp.num_dofs_1d[0]
    gdim = ir.gdim
    is_scalar = ir.mode == "scalar"
    is_qdata_setup = ir.mode == "qdata_setup"
    is_no_test = is_scalar or is_qdata_setup
    bs_test = 1 if ir.test_table is None else ir.test_table.block_size
    is_dg = False if ir.test_table is None else ir.test_table.is_discontinuous

    needs_geom = needs_geometry(ir)
    smem_layout = compute_sumfact_smem(
        ir,
        sf,
        scalar_bytes=scalar_bytes,
        cells_per_block_override=cells_per_block_override,
    )
    coord_scalars = smem_layout.coord_scalars
    slice_scalars = smem_layout.slice_scalars
    cpb = smem_layout.cells_per_block
    batch_size = smem_layout.batch_size
    batch_slice = batch_size * slice_scalars
    cell_scalars = smem_layout.cell_scalars
    min_blocks = (
        min_blocks_per_sm_override
        if min_blocks_per_sm_override is not None
        else plan.min_blocks_per_sm
    )
    total_smem_scalars = smem_layout.total_smem_scalars
    threads_per_block = M * M * cpb
    smem_red_scalars = (
        emit_block_reduce_sum_helper(scalar_type, threads_per_block)[1] if is_scalar else 0
    )
    _check_static_smem_limit(
        ir.name, total_smem_scalars, scalar_bytes, cpb, cell_scalars, smem_red_scalars
    )

    is_tagged = ir.uses_active_cells
    params = ",\n    ".join(emit_kernel_signature_params(ir, scalar_type))
    lines: list[str] = [
        f'extern "C" __global__ void __launch_bounds__({threads_per_block}, {min_blocks})',
        f"{ir.name}(",
        f"    {params}",
        ") {",
        f"    __shared__ {ctype} smem[{total_smem_scalars}];",
        "    const int tx = threadIdx.x;",
        "    const int ty = threadIdx.y;",
        "    const int local_cell = threadIdx.z;",
    ]
    if is_tagged:
        lines.extend(
            [
                f"    const int cidx = blockIdx.x * {cpb} + local_cell;",
                "    const bool active = (cidx < num_active_cells);",
                "    const int cell = active ? active_cells[cidx] : 0;",
            ]
        )
    else:
        lines.extend(
            [
                f"    const int cell = blockIdx.x * {cpb} + local_cell;",
                "    const bool active = (cell < num_cells);",
            ]
        )
    lines.extend(
        [
            "    const bool has_y_bc = (y_bc_mask != nullptr);",
            "    const bool has_x_bc = (x_bc_mask != nullptr);",
            f"    {ctype}* s_cell = smem + local_cell * {cell_scalars};",
            f"    {ctype}* s_w0 = s_cell + {coord_scalars};",
            f"    {ctype}* s_w1 = s_w0 + {batch_slice};",
            f"    {ctype}* s_w2 = s_w1 + {batch_slice};",
        ]
    )

    # Cooperative load of vertex/coord nodes into s_coords in TP order
    if needs_geom:
        lines.append(f"    {ctype}* s_coords = s_cell;")
        lines.append(f"    const int lin_t = tx * {M} + ty;")
        lines.append(f"    if (active) for (int a = lin_t; a < {Pc * Pc}; a += {M * M}) {{")
        src_a = f"{coord_perm_name}[a]" if coord_perm_name else "a"
        lines.append(f"        const int v = coord_dofmap[cell * {Pc * Pc} + {src_a}];")
        for r in range(gdim):
            lines.append(f"        s_coords[a * {gdim} + {r}] = coords[v * {gdim} + {r}];")
        lines.append("    }")

    # Stage 1 (G) + Stage 2 (B): DG0 direct register loads & batched 2D sum-factorization
    had_pre_stage3_sync = False
    non_dg0_indices = [idx for idx, cp in enumerate(sf.coeff_plans) if not cp.is_cell_constant]
    last_non_dg0_idx = non_dg0_indices[-1] if non_dg0_indices else -1
    for cp_idx, cp in enumerate(sf.coeff_plans):
        ci = cp.coeff_index
        bs_c = cp.num_components

        if cp.is_cell_constant:
            lines.append(f"    const int c_dof_{ci} = active ? coeff_dofmap_{ci}[cell] : 0;")
            for comp in range(bs_c):
                gdof_expr = f"c_dof_{ci} * {bs_c} + {comp}" if bs_c > 1 else f"c_dof_{ci}"
                if cp.is_action_coeff:
                    lines.append(
                        f"    const {ctype} w{ci}_val_{comp} = active ? "
                        f"((has_x_bc && x_bc_mask[{gdof_expr}]) ? {zero} : "
                        f"coeff_vec_{ci}[{gdof_expr}]) : {zero};"
                    )
                else:
                    lines.append(
                        f"    const {ctype} w{ci}_val_{comp} = "
                        f"active ? coeff_vec_{ci}[{gdof_expr}] : {zero};"
                    )
            continue

        P = cp.tp.num_dofs_1d[0]
        b_tab, d_tab, perm_tab = coeff_map[ci]
        for comp in range(bs_c):
            if cp.needs_value:
                lines.append(f"    {ctype} w{ci}_val_{comp} = {zero};")
            if cp.needs_grad:
                lines.append(f"    {ctype} w{ci}_grad_{comp}_0 = {zero};")
                lines.append(f"    {ctype} w{ci}_grad_{comp}_1 = {zero};")

        tp_idx = f"tx * {P} + ty"
        src_idx = f"{perm_tab}[{tp_idx}]" if perm_tab else tp_idx
        for c0 in range(0, bs_c, batch_size):
            b_comps = list(range(c0, min(bs_c, c0 + batch_size)))
            is_last_fwd_batch = cp_idx == last_non_dg0_idx and (c0 + batch_size >= bs_c)

            # Gather batch into s_w0 with a single fused coeff_dofmap load per node
            lines.append(f"    if (active && tx < {P} && ty < {P}) {{")
            lines.append(
                f"        const int base_dof = coeff_dofmap_{ci}[cell * {P * P} + {src_idx}];"
            )
            for b, comp in enumerate(b_comps):
                bp = _batch_offset_prefix(b, slice_scalars)
                gdof_expr = f"base_dof * {bs_c} + {comp}" if bs_c > 1 else "base_dof"
                if bs_c > 1:
                    lines.append(f"        const int gdof_{b} = {gdof_expr};")
                    gdof_ref = f"gdof_{b}"
                else:
                    gdof_ref = gdof_expr
                if cp.is_action_coeff:
                    lines.append(
                        f"        s_w0[{bp}tx * {pad_M} + ty] = "
                        f"(has_x_bc && x_bc_mask[{gdof_ref}]) ? {zero} : "
                        f"coeff_vec_{ci}[{gdof_ref}];"
                    )
                else:
                    lines.append(
                        f"        s_w0[{bp}tx * {pad_M} + ty] = coeff_vec_{ci}[{gdof_ref}];"
                    )
            lines.append("    }")
            lines.append("    __syncthreads();")
            had_pre_stage3_sync = True

            if cp.is_collocated_identity:
                lines.append(f"    if (active && tx < {Q} && ty < {Q}) {{")
                for b, comp in enumerate(b_comps):
                    bp = _batch_offset_prefix(b, slice_scalars)
                    if cp.needs_value:
                        lines.append(f"        w{ci}_val_{comp} = s_w0[{bp}tx * {pad_M} + ty];")
                    if cp.needs_grad:
                        lines.append("        #pragma unroll")
                        lines.append(f"        for (int ix = 0; ix < {P}; ++ix) {{")
                        lines.append(
                            f"            w{ci}_grad_{comp}_0 = fma({d_tab}[tx * {P} + ix], "
                            f"s_w0[{bp}ix * {pad_M} + ty], w{ci}_grad_{comp}_0);"
                        )
                        lines.append("        }")
                        lines.append("        #pragma unroll")
                        lines.append(f"        for (int iy = 0; iy < {P}; ++iy) {{")
                        lines.append(
                            f"            w{ci}_grad_{comp}_1 = fma({d_tab}[ty * {P} + iy], "
                            f"s_w0[{bp}tx * {pad_M} + iy], w{ci}_grad_{comp}_1);"
                        )
                        lines.append("        }")
                lines.append("    }")
                if not (is_no_test and is_last_fwd_batch):
                    lines.append("    __syncthreads();")
            else:
                # Pass 1 (contract y) for entire batch: tx < P, ty (qy) < Q
                lines.append(f"    if (active && tx < {P} && ty < {Q}) {{")
                for b, _comp in enumerate(b_comps):
                    bp = _batch_offset_prefix(b, slice_scalars)
                    lines.append(f"        {ctype} sb_{b} = {zero};")
                    if cp.needs_grad:
                        lines.append(f"        {ctype} sd_{b} = {zero};")
                    lines.append("        #pragma unroll")
                    lines.append(f"        for (int iy = 0; iy < {P}; ++iy) {{")
                    lines.append(f"            const {ctype} uval = s_w0[{bp}tx * {pad_M} + iy];")
                    lines.append(f"            sb_{b} = fma({b_tab}[ty * {P} + iy], uval, sb_{b});")
                    if cp.needs_grad:
                        lines.append(
                            f"            sd_{b} = fma({d_tab}[ty * {P} + iy], uval, sd_{b});"
                        )
                    lines.append("        }")
                    lines.append(f"        s_w1[{bp}tx * {pad_M} + ty] = sb_{b};")
                    if cp.needs_grad:
                        lines.append(f"        s_w2[{bp}tx * {pad_M} + ty] = sd_{b};")
                lines.append("    }")
                lines.append("    __syncthreads();")

                # Pass 2 (contract x into registers) for entire batch: tx (qx) < Q, ty (qy) < Q
                lines.append(f"    if (active && tx < {Q} && ty < {Q}) {{")
                lines.append("        #pragma unroll")
                lines.append(f"        for (int ix = 0; ix < {P}; ++ix) {{")
                if cp.needs_value or cp.needs_grad:
                    lines.append(f"            const {ctype} bx = {b_tab}[tx * {P} + ix];")
                if cp.needs_grad:
                    lines.append(f"            const {ctype} dx = {d_tab}[tx * {P} + ix];")
                for b, comp in enumerate(b_comps):
                    bp = _batch_offset_prefix(b, slice_scalars)
                    lines.append(f"            const {ctype} tb_{b} = s_w1[{bp}ix * {pad_M} + ty];")
                    if cp.needs_value:
                        lines.append(
                            f"            w{ci}_val_{comp} = fma(bx, tb_{b}, w{ci}_val_{comp});"
                        )
                    if cp.needs_grad:
                        lines.append(
                            f"            w{ci}_grad_{comp}_0 = fma(dx, tb_{b}, "
                            f"w{ci}_grad_{comp}_0);"
                        )
                        lines.append(
                            f"            w{ci}_grad_{comp}_1 = fma(bx, "
                            f"s_w2[{bp}ix * {pad_M} + ty], w{ci}_grad_{comp}_1);"
                        )
                lines.append("        }")
                lines.append("    }")
                if not (is_no_test and is_last_fwd_batch):
                    lines.append("    __syncthreads();")

    # Stage 3 (D): Quadrature-point physics in registers for (qx = tx, qy = ty)
    if needs_geom and not had_pre_stage3_sync:
        # Ensure s_coords load is visible when there were 0 non-DG0 coefficients
        lines.append("    __syncthreads();")

    # Declare output registers across all fluxes / diagonal terms
    ent_expr_2d = "cidx" if is_tagged else "cell"
    n_ent_expr_2d = "num_active_cells" if is_tagged else "num_cells"
    if is_qdata_setup:
        lines.append(f"    if (active && tx < {Q} && ty < {Q}) {{")
        lines.append("        const int qx = tx;")
        lines.append("        const int qy = ty;")
        lines.append(f"        const {ctype} q_weight = c_quad_w1d[qx] * c_quad_w1d[qy];")
        lines.extend(_emit_tp_geometry_at_qpoint(ir, sf, scalar_type, indent="        "))
        sinks_2d: dict[int, list[str]] = {}
        for slot, root_id in enumerate(ir.qdata_roots):
            qidx = format_qdata_index(
                ir.qdata_layout, slot, f"(qx * {Q} + qy)", ent_expr_2d, n_ent_expr_2d, Q * Q
            )
            sinks_2d.setdefault(root_id, []).append(f"y[{qidx}] = {{expr}};")
        dag_lines, _ = emit_scheduled_dag(
            ir.qpoint_graph,
            plan.scheduled_graph,
            scalar_type,
            q_expr=f"(qx * {Q} + qy)",
            quad_weight_expr="q_weight",
            vertex_expr_fn=_build_vertex_expr_fn(sf, gdim),
            indent="        ",
            root_sinks=sinks_2d,
        )
        lines.extend(dag_lines)
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines), (M, M, cpb), cpb

    roots = ir.output_roots
    for k in range(len(roots)):
        lines.append(f"    {ctype} out_q_{k} = {zero};")

    lines.append(f"    if (active && tx < {Q} && ty < {Q}) {{")
    lines.append("        const int qx = tx;")
    lines.append("        const int qy = ty;")
    lines.append(f"        const {ctype} q_weight = c_quad_w1d[qx] * c_quad_w1d[qy];")
    lines.extend(_emit_tp_geometry_at_qpoint(ir, sf, scalar_type, indent="        "))

    qd_load_2d = (
        (
            lambda slot: (
                "qdata["
                + format_qdata_index(
                    ir.qdata_layout, slot, f"(qx * {Q} + qy)", ent_expr_2d, n_ent_expr_2d, Q * Q
                )
                + "]"
            )
        )
        if ir.num_qdata_slots > 0
        else None
    )
    dag_lines, expr_map = emit_scheduled_dag(
        ir.qpoint_graph,
        plan.scheduled_graph,
        scalar_type,
        q_expr=f"(qx * {Q} + qy)",
        quad_weight_expr="q_weight",
        vertex_expr_fn=_build_vertex_expr_fn(sf, gdim),
        qdata_load_expr=qd_load_2d,
        indent="        ",
    )
    lines.extend(dag_lines)
    for k, rid in enumerate(roots):
        lines.append(f"        out_q_{k} = {expr_map[rid]};")
    lines.append("    }")

    if is_scalar:
        _, smem_red_scalars = emit_block_reduce_sum_helper(scalar_type, threads_per_block)
        lines.append(f"    __shared__ {ctype} s_red[{smem_red_scalars}];")
        lines.append(f"    const {ctype} blk_sum = cufc_block_reduce_sum(out_q_0, s_red);")
        lines.append("    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {")
        lines.append("        atomicAdd(&y[0], blk_sum);")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines), (M, M, cpb), cpb

    # Stage 4 (B^T) + Stage 5 (G^T): Adjoint sum-factorization per test component
    is_block_diag = ir.mode == "block_diagonal"
    out_bs = (bs_test * bs_test) if is_block_diag else bs_test
    if sf.is_diagonal:
        for comp in range(out_bs):
            comp_terms = [(k, t) for k, t in enumerate(ir.diagonal_terms) if t.component == comp]
            if not comp_terms:
                continue
            lines.append(f"    {ctype} y_loc_{comp} = {zero};")
            for k, term in comp_terms:
                tx_tab = diag_table_for_axis(term.test_deriv_axis, term.trial_deriv_axis, 0)
                ty_tab = diag_table_for_axis(term.test_deriv_axis, term.trial_deriv_axis, 1)
                lines.append(
                    f"    if (active && tx < {Q} && ty < {Q}) s_w0[tx * {pad_M} + ty] = out_q_{k};"
                )
                lines.append("    __syncthreads();")
                lines.append(f"    if (active && tx < {Pt} && ty < {Q}) {{")
                lines.append(f"        {ctype} acc = {zero};")
                lines.append("        #pragma unroll")
                lines.append(f"        for (int qx = 0; qx < {Q}; ++qx) {{")
                lines.append(
                    f"            acc = fma({tx_tab}[qx * {Pt} + tx], "
                    f"s_w0[qx * {pad_M} + ty], acc);"
                )
                lines.append("        }")
                lines.append(f"        s_w1[tx * {pad_M} + ty] = acc;")
                lines.append("    }")
                lines.append("    __syncthreads();")
                lines.append(f"    if (active && tx < {Pt} && ty < {Pt}) {{")
                lines.append("        #pragma unroll")
                lines.append(f"        for (int qy = 0; qy < {Q}; ++qy) {{")
                lines.append(
                    f"            y_loc_{comp} = fma({ty_tab}[qy * {Pt} + ty], "
                    f"s_w1[tx * {pad_M} + qy], y_loc_{comp});"
                )
                lines.append("        }")
                lines.append("    }")
                lines.append("    __syncthreads();")
    else:
        active_comps: list[tuple[int, int | None, int | None, int | None]] = []
        for comp in range(bs_test):
            f_val_k = next(
                (
                    k
                    for k, f in enumerate(ir.fluxes)
                    if f.component == comp and f.deriv_axis is None
                ),
                None,
            )
            f_g0_k = next(
                (k for k, f in enumerate(ir.fluxes) if f.component == comp and f.deriv_axis == 0),
                None,
            )
            f_g1_k = next(
                (k for k, f in enumerate(ir.fluxes) if f.component == comp and f.deriv_axis == 1),
                None,
            )
            if f_val_k is None and f_g0_k is None and f_g1_k is None:
                continue
            active_comps.append((comp, f_val_k, f_g0_k, f_g1_k))

        for c0 in range(0, len(active_comps), batch_size):
            batch = active_comps[c0 : c0 + batch_size]
            is_last_batch = c0 + batch_size >= len(active_comps)

            for comp, _fv, _fg0, _fg1 in batch:
                lines.append(f"    {ctype} y_loc_{comp} = {zero};")
            lines.append(f"    if (active && tx < {Q} && ty < {Q}) {{")
            for b, (_comp, f_val_k, f_g0_k, f_g1_k) in enumerate(batch):
                bp = _batch_offset_prefix(b, slice_scalars)
                if f_val_k is not None:
                    lines.append(f"        s_w0[{bp}tx * {pad_M} + ty] = out_q_{f_val_k};")
                if f_g0_k is not None:
                    lines.append(f"        s_w1[{bp}tx * {pad_M} + ty] = out_q_{f_g0_k};")
                if f_g1_k is not None:
                    lines.append(f"        s_w2[{bp}tx * {pad_M} + ty] = out_q_{f_g1_k};")
            lines.append("    }")
            lines.append("    __syncthreads();")

            if sf.test_is_collocated_identity:
                lines.append(f"    if (active && tx < {Pt} && ty < {Pt}) {{")
                for b, (comp, f_val_k, f_g0_k, f_g1_k) in enumerate(batch):
                    bp = _batch_offset_prefix(b, slice_scalars)
                    if f_val_k is not None:
                        lines.append(f"        y_loc_{comp} = s_w0[{bp}tx * {pad_M} + ty];")
                    if f_g0_k is not None:
                        lines.append("        #pragma unroll")
                        lines.append(f"        for (int qx = 0; qx < {Q}; ++qx) {{")
                        lines.append(
                            f"            y_loc_{comp} = fma(c_test_D[qx * {Pt} + tx], "
                            f"s_w1[{bp}qx * {pad_M} + ty], y_loc_{comp});"
                        )
                        lines.append("        }")
                    if f_g1_k is not None:
                        lines.append("        #pragma unroll")
                        lines.append(f"        for (int qy = 0; qy < {Q}; ++qy) {{")
                        lines.append(
                            f"            y_loc_{comp} = fma(c_test_D[qy * {Pt} + ty], "
                            f"s_w2[{bp}tx * {pad_M} + qy], y_loc_{comp});"
                        )
                        lines.append("        }")
                lines.append("    }")
                if not is_last_batch:
                    lines.append("    __syncthreads();")
            else:
                # Pass 1 (x-adjoint) for entire batch: ix = tx < Pt, qy = ty < Q
                for comp, _fv, _fg0, _fg1 in batch:
                    lines.append(f"    {ctype} tx_by_{comp} = {zero};")
                    lines.append(f"    {ctype} tx_dy_{comp} = {zero};")
                need_bx = any(fv is not None or fg1 is not None for _c, fv, _fg0, fg1 in batch)
                need_dx = any(fg0 is not None for _c, _fv, fg0, _fg1 in batch)
                lines.append(f"    if (active && tx < {Pt} && ty < {Q}) {{")
                lines.append("        #pragma unroll")
                lines.append(f"        for (int qx = 0; qx < {Q}; ++qx) {{")
                if need_bx:
                    lines.append(f"            const {ctype} bx = c_test_B[qx * {Pt} + tx];")
                if need_dx:
                    lines.append(f"            const {ctype} dx = c_test_D[qx * {Pt} + tx];")
                for b, (comp, f_val_k, f_g0_k, f_g1_k) in enumerate(batch):
                    bp = _batch_offset_prefix(b, slice_scalars)
                    if f_val_k is not None:
                        lines.append(
                            f"            tx_by_{comp} = fma(bx, s_w0[{bp}qx * {pad_M} + ty], "
                            f"tx_by_{comp});"
                        )
                    if f_g0_k is not None:
                        lines.append(
                            f"            tx_by_{comp} = fma(dx, s_w1[{bp}qx * {pad_M} + ty], "
                            f"tx_by_{comp});"
                        )
                    if f_g1_k is not None:
                        lines.append(
                            f"            tx_dy_{comp} = fma(bx, s_w2[{bp}qx * {pad_M} + ty], "
                            f"tx_dy_{comp});"
                        )
                lines.append("        }")
                lines.append("    }")
                lines.append("    __syncthreads();")
                lines.append(f"    if (active && tx < {Pt} && ty < {Q}) {{")
                for b, (comp, f_val_k, f_g0_k, f_g1_k) in enumerate(batch):
                    bp = _batch_offset_prefix(b, slice_scalars)
                    if f_val_k is not None or f_g0_k is not None:
                        lines.append(f"        s_w0[{bp}tx * {pad_M} + ty] = tx_by_{comp};")
                    if f_g1_k is not None:
                        lines.append(f"        s_w1[{bp}tx * {pad_M} + ty] = tx_dy_{comp};")
                lines.append("    }")
                lines.append("    __syncthreads();")

                # Pass 2 (y-adjoint) for entire batch: ix = tx < Pt, iy = ty < Pt
                need_by = any(fv is not None or fg0 is not None for _c, fv, fg0, _fg1 in batch)
                need_dy = any(fg1 is not None for _c, _fv, _fg0, fg1 in batch)
                lines.append(f"    if (active && tx < {Pt} && ty < {Pt}) {{")
                lines.append("        #pragma unroll")
                lines.append(f"        for (int qy = 0; qy < {Q}; ++qy) {{")
                if need_by:
                    lines.append(f"            const {ctype} by = c_test_B[qy * {Pt} + ty];")
                if need_dy:
                    lines.append(f"            const {ctype} dy = c_test_D[qy * {Pt} + ty];")
                for b, (comp, f_val_k, f_g0_k, f_g1_k) in enumerate(batch):
                    bp = _batch_offset_prefix(b, slice_scalars)
                    if f_val_k is not None or f_g0_k is not None:
                        lines.append(
                            f"            y_loc_{comp} = fma(by, "
                            f"s_w0[{bp}tx * {pad_M} + qy], y_loc_{comp});"
                        )
                    if f_g1_k is not None:
                        lines.append(
                            f"            y_loc_{comp} = fma(dy, "
                            f"s_w1[{bp}tx * {pad_M} + qy], y_loc_{comp});"
                        )
                lines.append("        }")
                lines.append("    }")
                if not is_last_batch:
                    lines.append("    __syncthreads();")

    # Stage 5 (G^T): Scatter back to global y (with optional std<-tp permutation + BC mask)
    lines.append(f"    if (active && tx < {Pt} && ty < {Pt}) {{")
    tp_idx = f"tx * {Pt} + ty"
    dst_idx = f"{test_perm_name}[{tp_idx}]" if test_perm_name else tp_idx
    lines.append(f"        const int base_dof = test_dofmap[cell * {Pt * Pt} + {dst_idx}];")
    for comp in range(out_bs):
        has_comp = (
            any(t.component == comp for t in ir.diagonal_terms)
            if sf.is_diagonal
            else any(f.component == comp for f in ir.fluxes)
        )
        if not has_comp:
            continue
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
        wstmt = f"y[{y_idx}] = y_loc_{comp};" if is_dg else f"atomicAdd(&y[{y_idx}], y_loc_{comp});"
        lines.append(f"        if (!({bc_cond})) {{ {wstmt} }}")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines), (M, M, cpb), cpb


def _emit_3d_hex_kernel(
    ir: KernelIR,
    sf: SumFactPlan,
    plan: LaunchPlan,
    scalar_type: ScalarTypeName,
    coeff_map: dict[int, tuple[str, str, str | None]],
    test_perm_name: str | None,
    coord_perm_name: str | None,
    *,
    cells_per_block_override: int | None = None,
    min_blocks_per_sm_override: int | None = None,
) -> tuple[str, tuple[int, int, int], int]:
    """Emit a 3D hexahedral 2D-slice z-sweep sum-factorization kernel (``(M, M, K)`` blocks)."""
    ctype = cpp_scalar_type(scalar_type)
    scalar_bytes = 4 if scalar_type == "float32" else 8
    zero = format_literal(0.0, scalar_type)
    M = sf.m1d
    Q = sf.q1d
    Pt = sf.p1d_test
    Pc = sf.coord_tp.num_dofs_1d[0]
    gdim = ir.gdim
    is_scalar = ir.mode == "scalar"
    is_qdata_setup = ir.mode == "qdata_setup"
    bs_test = 1 if ir.test_table is None else ir.test_table.block_size
    is_dg = False if ir.test_table is None else ir.test_table.is_discontinuous

    needs_geom = needs_geometry(ir)
    smem_layout = compute_sumfact_smem(
        ir,
        sf,
        scalar_bytes=scalar_bytes,
        cells_per_block_override=cells_per_block_override,
    )
    cpb = smem_layout.cells_per_block
    batch_size_3d = smem_layout.batch_size
    coord_scalars = (Pc * Pc * Pc * gdim) if needs_geom else 0
    tpc = M * M
    plane = cpb * tpc
    batch_plane = batch_size_3d * plane

    def _p_slice(p_val: int) -> int:
        return M * M if sf.is_diagonal else slab_slice_3d(p_val, cpb, scalar_bytes)

    def _p_plane(p_val: int) -> int:
        return cpb * _p_slice(p_val)

    def _p_stride(p_val: int) -> int:
        return M if sf.is_diagonal else p_val

    def _p_cell(p_val: int) -> str:
        return "cell_base" if sf.is_diagonal else f"cell_p{p_val}"

    def _p_tid(p_val: int) -> str:
        return "tid" if sf.is_diagonal else f"tid_p{p_val}"

    # Block-planar layout in natural CUDA thread order:
    # - s_coords: per-cell [0 .. cpb * coord_scalars)
    # - s_2d_{0,1,2}: [batch_size_3d][cpb * M * M] (ty * M + tx)
    # - Coeff & output 3D slabs: compact [max(P, Q)][cpb * p_slice(P)] (ty * P + tx)
    # - Diagonal buffers (planar compact): s_y [n_out * Pt][cpb * Pt * Pt],
    #   s_out_q [n_r][cpb * Q * Q]
    # - Reusable s_u_tmp aliases the first output slab when it is large enough.
    off = cpb * coord_scalars
    s2d_0_off = off
    off += batch_plane
    s2d_1_off = off
    off += batch_plane
    s2d_2_off = off
    off += batch_plane

    coeff_bz_off: dict[tuple[int, int], int] = {}
    coeff_dz_off: dict[tuple[int, int], int] = {}
    max_utmp_scalars = 0
    used_slab_ps: set[int] = set()
    for cp in sf.coeff_plans:
        if cp.is_cell_constant:
            continue
        p_c = cp.tp.num_dofs_1d[0]
        used_slab_ps.add(p_c)
        c_pslice = _p_slice(p_c)
        c_slab_block = cpb * (M * M * M if sf.is_diagonal else c_pslice * max(p_c, Q))
        for comp in range(cp.num_components):
            coeff_bz_off[(cp.coeff_index, comp)] = off
            off += c_slab_block
            if not cp.is_collocated_identity:
                max_utmp_scalars = max(
                    max_utmp_scalars, M * M * M if sf.is_diagonal else c_pslice * p_c
                )
                if cp.needs_grad:
                    coeff_dz_off[(cp.coeff_index, comp)] = off
                    off += c_slab_block
    needs_u_tmp = max_utmp_scalars > 0

    is_block_diag = ir.mode == "block_diagonal"
    out_bs = (bs_test * bs_test) if is_block_diag else bs_test
    out_z_off: dict[tuple[int, str], int] = {}
    diag_y_off = 0
    diag_q_off = 0
    active_out_comps: list[int] = []
    comp_to_slot: dict[int, int] = {}
    root_to_slot: dict[int, int] = {}
    out_slab_scalars = _p_slice(Pt) * max(Pt, Q)
    out_slab_block = cpb * out_slab_scalars
    if is_scalar or is_qdata_setup:
        pass
    elif sf.is_diagonal:
        active_out_comps = sorted({t.component for t in ir.diagonal_terms})
        comp_to_slot = {c: i for i, c in enumerate(active_out_comps)}
        unique_roots = list(dict.fromkeys(ir.output_roots))
        root_to_slot = {r: i for i, r in enumerate(unique_roots)}
        s_y_scalars, _s_out_q_scalars, diag_region_scalars = compute_3d_diag_smem_scalars(ir, sf)
        diag_y_off = off
        diag_q_off = diag_y_off + cpb * s_y_scalars
        off += cpb * diag_region_scalars
    else:
        for comp in range(bs_test):
            has_any = any(f.component == comp for f in ir.fluxes)
            if not has_any:
                continue
            has_z_b = any(f.component == comp and f.deriv_axis in (None, 0, 1) for f in ir.fluxes)
            has_z_d = any(f.component == comp and f.deriv_axis == 2 for f in ir.fluxes)
            if has_z_b:
                out_z_off[(comp, "B")] = off
                off += out_slab_block
                used_slab_ps.add(Pt)
            if has_z_d:
                out_z_off[(comp, "D")] = off
                off += out_slab_block
                used_slab_ps.add(Pt)

    # Reuse the first output slab (or diagonal staging region) as s_u_tmp during Pass 1
    if sf.is_diagonal and needs_u_tmp:
        u_tmp_off = diag_y_off
    elif out_z_off and out_slab_scalars >= max_utmp_scalars:
        u_tmp_off = next(iter(out_z_off.values()))
    elif needs_u_tmp:
        u_tmp_off = off
        off += cpb * max_utmp_scalars
    else:
        u_tmp_off = s2d_0_off

    # Block-level __shared__ 1D tables at the tail of smem[] to eliminate thread-varying
    # LDC constant-cache serialization inside the qz loop (reuses Stage 1 barrier).
    shared_tables = shared_table_specs_3d(ir, sf)
    staged_tab_info: list[tuple[int, int, str, str | None, str, str, int, int]] = []
    # (b_off, d_off, s_b_name, s_d_name, c_b_src, c_d_src, b_size, d_size)
    const_candidates: list[tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], str, str]] = []
    if sf.test_tp is not None and not sf.is_diagonal:
        const_candidates.append(
            (sf.test_tp.basis_1d[0], sf.test_tp.deriv_1d[0], "c_test_B", "c_test_D")
        )
    for cp in sf.coeff_plans:
        if cp.is_cell_constant:
            continue
        cb_name, cd_name, _ = coeff_map[cp.coeff_index]
        const_candidates.append((cp.tp.basis_1d[0], cp.tp.deriv_1d[0], cb_name, cd_name))
    if needs_geom:
        const_candidates.append(
            (sf.coord_tp.basis_1d[0], sf.coord_tp.deriv_1d[0], "c_coord_B", "c_coord_D")
        )

    def _find_staged(b1: npt.NDArray[np.float64], d1: npt.NDArray[np.float64]) -> tuple[str, str]:
        for idx, (sb, sd, _need_d) in enumerate(shared_tables):
            if (
                b1.shape == sb.shape
                and np.allclose(b1, sb, atol=1e-14)
                and np.allclose(d1, sd, atol=1e-14)
            ):
                return f"s_t{idx}_B", f"s_t{idx}_D"
        raise AssertionError("Missing staged 3D shared table")

    for idx, (b1, d1, need_d) in enumerate(shared_tables):
        src_b = ""
        src_d = ""
        for cb, cd, cb_name, cd_name in const_candidates:
            if (
                b1.shape == cb.shape
                and np.allclose(b1, cb, atol=1e-14)
                and np.allclose(d1, cd, atol=1e-14)
            ):
                src_b, src_d = cb_name, cd_name
                break
        assert src_b, "Could not match staged 3D shared table to __constant__ source"
        b_off = off
        off += int(b1.size)
        d_off = -1
        s_d_name: str | None = None
        if need_d:
            d_off = off
            off += int(d1.size)
            s_d_name = f"s_t{idx}_D"
        staged_tab_info.append(
            (b_off, d_off, f"s_t{idx}_B", s_d_name, src_b, src_d, int(b1.size), int(d1.size))
        )

    test_xy_b, test_xy_d = "c_test_B", "c_test_D"
    if sf.test_tp is not None and not sf.is_diagonal:
        test_xy_b, test_xy_d = _find_staged(sf.test_tp.basis_1d[0], sf.test_tp.deriv_1d[0])
    coord_xy_b, coord_xy_d = "c_coord_B", "c_coord_D"
    geom_spec = ir.geometry
    needs_jac_3d = (
        geom_spec.needs_jacobian or geom_spec.needs_jacobian_inv or geom_spec.needs_jacobian_det
    )
    if (needs_jac_3d or geom_spec.needs_spatial_coord) and not sf.is_diagonal:
        coord_xy_b, coord_xy_d = _find_staged(sf.coord_tp.basis_1d[0], sf.coord_tp.deriv_1d[0])
    coeff_xy_map: dict[int, tuple[str, str]] = {}
    if not sf.is_diagonal:
        for cp in sf.coeff_plans:
            if cp.is_cell_constant or (cp.is_collocated_identity and not cp.needs_grad):
                continue
            coeff_xy_map[cp.coeff_index] = _find_staged(cp.tp.basis_1d[0], cp.tp.deriv_1d[0])

    cell_scalars = smem_layout.cell_scalars
    assert off == smem_layout.total_smem_scalars, (
        f"3D sum-fact smem layout drift for {ir.name}: "
        f"emitter={off} != model={smem_layout.total_smem_scalars}"
    )
    min_blocks = (
        min_blocks_per_sm_override
        if min_blocks_per_sm_override is not None
        else plan.min_blocks_per_sm
    )
    total_smem_scalars = smem_layout.total_smem_scalars
    threads_per_block = tpc * cpb
    smem_red_scalars = (
        emit_block_reduce_sum_helper(scalar_type, threads_per_block)[1] if is_scalar else 0
    )
    _check_static_smem_limit(
        ir.name, total_smem_scalars, scalar_bytes, cpb, cell_scalars, smem_red_scalars
    )

    plane_pt = cpb * Pt * Pt
    plane_q = cpb * Q * Q

    is_tagged = ir.uses_active_cells
    params = ",\n    ".join(emit_kernel_signature_params(ir, scalar_type))
    lines: list[str] = [
        f'extern "C" __global__ void __launch_bounds__({threads_per_block}, {min_blocks})',
        f"{ir.name}(",
        f"    {params}",
        ") {",
        f"    __shared__ {ctype} smem[{total_smem_scalars}];",
        "    const int tx = threadIdx.x;",
        "    const int ty = threadIdx.y;",
        "    const int local_cell = threadIdx.z;",
    ]
    if is_tagged:
        lines.extend(
            [
                f"    const int cidx = blockIdx.x * {cpb} + local_cell;",
                "    const bool active = (cidx < num_active_cells);",
                "    const int cell = active ? active_cells[cidx] : 0;",
            ]
        )
    else:
        lines.extend(
            [
                f"    const int cell = blockIdx.x * {cpb} + local_cell;",
                "    const bool active = (cell < num_cells);",
            ]
        )
    lines.extend(
        [
            "    const bool has_y_bc = (y_bc_mask != nullptr);",
            "    const bool has_x_bc = (x_bc_mask != nullptr);",
            f"    const int cell_base = local_cell * {tpc};",
            f"    const int tid = cell_base + ty * {M} + tx;",
            f"    {ctype}* s_2d_0 = smem + {s2d_0_off};",
            f"    {ctype}* s_2d_1 = smem + {s2d_1_off};",
            f"    {ctype}* s_2d_2 = smem + {s2d_2_off};",
        ]
    )
    if not sf.is_diagonal:
        for p_val in sorted(used_slab_ps):
            lines.append(f"    const int cell_p{p_val} = local_cell * {_p_slice(p_val)};")
            lines.append(f"    const int tid_p{p_val} = cell_p{p_val} + ty * {p_val} + tx;")
    plane_pt_slab = _p_plane(Pt)

    # Cooperative load of 3D coordinates into s_coords in TP order
    if needs_geom:
        n_c3 = Pc * Pc * Pc
        lines.append(f"    {ctype}* s_coords = smem + local_cell * {coord_scalars};")
        lines.append(f"    const int lin_t = ty * {M} + tx;")
        lines.append(f"    if (active) for (int a = lin_t; a < {n_c3}; a += {tpc}) {{")
        src_a = f"{coord_perm_name}[a]" if coord_perm_name else "a"
        lines.append(f"        const int v = coord_dofmap[cell * {n_c3} + {src_a}];")
        for r in range(gdim):
            lines.append(f"        s_coords[a * {gdim} + {r}] = coords[v * {gdim} + {r}];")
        lines.append("    }")

    # Stage 1 (G) + Forward z-Pass (Pass 1) for every coefficient
    if needs_u_tmp:
        lines.append(f"    {ctype}* s_u_tmp = smem + {u_tmp_off};")

    had_stage1_sync = False
    for cp in sf.coeff_plans:
        ci = cp.coeff_index
        bs_c = cp.num_components
        if cp.is_cell_constant:
            lines.append(f"    const int c_dof_{ci} = active ? coeff_dofmap_{ci}[cell] : 0;")
            for comp in range(bs_c):
                gdof_expr = f"c_dof_{ci} * {bs_c} + {comp}" if bs_c > 1 else f"c_dof_{ci}"
                if cp.is_action_coeff:
                    lines.append(
                        f"    const {ctype} w{ci}_val_{comp} = active ? "
                        f"((has_x_bc && x_bc_mask[{gdof_expr}]) ? {zero} : "
                        f"coeff_vec_{ci}[{gdof_expr}]) : {zero};"
                    )
                else:
                    lines.append(
                        f"    const {ctype} w{ci}_val_{comp} = "
                        f"active ? coeff_vec_{ci}[{gdof_expr}] : {zero};"
                    )
            continue

        P = cp.tp.num_dofs_1d[0]
        n_p3 = P * P * P
        b_tab, d_tab, perm_tab = coeff_map[ci]
        plane_pc = _p_plane(P)
        had_stage1_sync = True

        if cp.is_collocated_identity and bs_c > 1:
            for comp in range(bs_c):
                bz_ptr = f"s_c{ci}_{comp}_bz"
                lines.append(f"    {ctype}* {bz_ptr} = smem + {coeff_bz_off[(ci, comp)]};")
            lines.append(f"    if (active && tx < {P} && ty < {P}) {{")
            lines.append(f"        for (int iz = 0; iz < {P}; ++iz) {{")
            tp_idx = f"(tx * {P} + ty) * {P} + iz"
            src_idx = f"{perm_tab}[{tp_idx}]" if perm_tab else tp_idx
            lines.append(
                f"            const int base_dof = coeff_dofmap_{ci}[cell * {n_p3} + {src_idx}];"
            )
            s_idx = f"iz * {plane_pc} + {_p_tid(P)}"
            for comp in range(bs_c):
                gdof_ref = f"gdof_{comp}"
                lines.append(f"            const int {gdof_ref} = base_dof * {bs_c} + {comp};")
                if cp.is_action_coeff:
                    lines.append(
                        f"            s_c{ci}_{comp}_bz[{s_idx}] = "
                        f"(has_x_bc && x_bc_mask[{gdof_ref}]) ? {zero} : "
                        f"coeff_vec_{ci}[{gdof_ref}];"
                    )
                else:
                    lines.append(
                        f"            s_c{ci}_{comp}_bz[{s_idx}] = coeff_vec_{ci}[{gdof_ref}];"
                    )
            lines.append("        }")
            lines.append("    }")
            continue

        if not cp.is_collocated_identity and bs_c > 1 and P <= 6:
            # Fuse coeff_dofmap loads once per node and keep z-column in registers (no s_u_tmp).
            for comp in range(bs_c):
                bz_ptr = f"s_c{ci}_{comp}_bz"
                lines.append(f"    {ctype}* {bz_ptr} = smem + {coeff_bz_off[(ci, comp)]};")
                if (ci, comp) in coeff_dz_off:
                    dz_ptr = f"s_c{ci}_{comp}_dz"
                    lines.append(f"    {ctype}* {dz_ptr} = smem + {coeff_dz_off[(ci, comp)]};")
            lines.append(f"    if (active && tx < {P} && ty < {P}) {{")
            for iz in range(P):
                tp_idx = f"(tx * {P} + ty) * {P} + {iz}"
                src_idx = f"{perm_tab}[{tp_idx}]" if perm_tab else tp_idx
                lines.append(
                    f"        const int bdof_{iz} = coeff_dofmap_{ci}[cell * {n_p3} + {src_idx}];"
                )
            for comp in range(bs_c):
                bz_ptr = f"s_c{ci}_{comp}_bz"
                dz_ptr = f"s_c{ci}_{comp}_dz" if (ci, comp) in coeff_dz_off else ""
                lines.append("        {")
                for iz in range(P):
                    gdof_expr = f"bdof_{iz} * {bs_c} + {comp}"
                    if cp.is_action_coeff:
                        lines.append(f"            const int gdof_{iz} = {gdof_expr};")
                        lines.append(
                            f"            const {ctype} u_{iz} = "
                            f"(has_x_bc && x_bc_mask[gdof_{iz}]) ? {zero} : "
                            f"coeff_vec_{ci}[gdof_{iz}];"
                        )
                    else:
                        lines.append(
                            f"            const {ctype} u_{iz} = coeff_vec_{ci}[{gdof_expr}];"
                        )
                lines.append(f"            for (int qz = 0; qz < {Q}; ++qz) {{")
                lines.append(f"                {ctype} sb = {zero};")
                if cp.needs_grad:
                    lines.append(f"                {ctype} sd = {zero};")
                for iz in range(P):
                    lines.append(f"                sb = fma({b_tab}[qz * {P} + {iz}], u_{iz}, sb);")
                    if cp.needs_grad:
                        lines.append(
                            f"                sd = fma({d_tab}[qz * {P} + {iz}], u_{iz}, sd);"
                        )
                lines.append(f"                {bz_ptr}[qz * {plane_pc} + {_p_tid(P)}] = sb;")
                if cp.needs_grad:
                    lines.append(f"                {dz_ptr}[qz * {plane_pc} + {_p_tid(P)}] = sd;")
                lines.append("            }")
                lines.append("        }")
            lines.append("    }")
            continue

        for comp in range(bs_c):
            bz_ptr = f"s_c{ci}_{comp}_bz"
            lines.append(f"    {ctype}* {bz_ptr} = smem + {coeff_bz_off[(ci, comp)]};")
            if (ci, comp) in coeff_dz_off:
                dz_ptr = f"s_c{ci}_{comp}_dz"
                lines.append(f"    {ctype}* {dz_ptr} = smem + {coeff_dz_off[(ci, comp)]};")
            else:
                dz_ptr = ""

            dst_gather = bz_ptr if cp.is_collocated_identity else "s_u_tmp"
            lines.append(f"    if (active && tx < {P} && ty < {P}) {{")
            lines.append(f"        for (int iz = 0; iz < {P}; ++iz) {{")
            tp_idx = f"(tx * {P} + ty) * {P} + iz"
            src_idx = f"{perm_tab}[{tp_idx}]" if perm_tab else tp_idx
            if bs_c > 1:
                lines.append(
                    f"            const int gdof = coeff_dofmap_{ci}[cell * {n_p3} + {src_idx}] "
                    f"* {bs_c} + {comp};"
                )
            else:
                lines.append(
                    f"            const int gdof = coeff_dofmap_{ci}[cell * {n_p3} + {src_idx}];"
                )
            s_idx = f"iz * {plane_pc} + {_p_tid(P)}"
            if cp.is_action_coeff:
                lines.append(
                    f"            {dst_gather}[{s_idx}] = "
                    f"(has_x_bc && x_bc_mask[gdof]) ? {zero} : coeff_vec_{ci}[gdof];"
                )
            else:
                lines.append(f"            {dst_gather}[{s_idx}] = coeff_vec_{ci}[gdof];")
            lines.append("        }")

            if not cp.is_collocated_identity:
                # Thread (tx, ty) owns the entire z-column -> contract z with ZERO syncs!
                lines.append(f"        for (int qz = 0; qz < {Q}; ++qz) {{")
                lines.append(f"            {ctype} sb = {zero};")
                if cp.needs_grad:
                    lines.append(f"            {ctype} sd = {zero};")
                lines.append("            #pragma unroll")
                lines.append(f"            for (int iz = 0; iz < {P}; ++iz) {{")
                lines.append(
                    f"                const {ctype} uval = s_u_tmp[iz * {plane_pc} + {_p_tid(P)}];"
                )
                lines.append(f"                sb = fma({b_tab}[qz * {P} + iz], uval, sb);")
                if cp.needs_grad:
                    lines.append(f"                sd = fma({d_tab}[qz * {P} + iz], uval, sd);")
                lines.append("            }")
                lines.append(f"            {bz_ptr}[qz * {plane_pc} + {_p_tid(P)}] = sb;")
                if cp.needs_grad:
                    lines.append(f"            {dz_ptr}[qz * {plane_pc} + {_p_tid(P)}] = sd;")
                lines.append("        }")
            lines.append("    }")

    # Cooperative block-level load of 1D qz-loop tables into __shared__ (0 extra barriers).
    for b_off, d_off, s_b_name, s_d_name, src_b, src_d, b_size, d_size in staged_tab_info:
        lines.append(f"    {ctype}* {s_b_name} = smem + {b_off};")
        lines.append(
            f"    for (int a = tid; a < {b_size}; a += {threads_per_block}) "
            f"{s_b_name}[a] = {src_b}[a];"
        )
        if s_d_name is not None:
            lines.append(f"    {ctype}* {s_d_name} = smem + {d_off};")
            lines.append(
                f"    for (int a = tid; a < {d_size}; a += {threads_per_block}) "
                f"{s_d_name}[a] = {src_d}[a];"
            )

    if needs_geom or had_stage1_sync or needs_u_tmp or staged_tab_info:
        lines.append("    __syncthreads();")

    # Declare output slab pointers (or compact diagonal staging buffers)
    if sf.is_diagonal:
        lines.append(f"    const int cell_pt = local_cell * {Pt * Pt};")
        lines.append(f"    const int cell_q = local_cell * {Q * Q};")
        lines.append(f"    {ctype}* s_y = smem + {diag_y_off};")
        lines.append(f"    {ctype}* s_out_q = smem + {diag_q_off};")
        if active_out_comps:
            lines.append(f"    if (active && tx < {Pt} && ty < {Pt}) {{")
            for c_slot in range(len(active_out_comps)):
                lines.append("        #pragma unroll")
                lines.append(f"        for (int iz = 0; iz < {Pt}; ++iz) {{")
                lines.append(
                    f"            s_y[({c_slot * Pt} + iz) * {plane_pt} "
                    f"+ cell_pt + ty * {Pt} + tx] = {zero};"
                )
                lines.append("        }")
            lines.append("    }")
    else:
        for (comp, tag), off_val in out_z_off.items():
            lines.append(f"    {ctype}* s_out_{comp}_{tag} = smem + {off_val};")
    if is_scalar:
        lines.append(f"    {ctype} scalar_acc = {zero};")

    # Main z-sweep loop over qz = 0 .. Q - 1
    lines.append(f"    for (int qz = 0; qz < {Q}; ++qz) {{")

    # Stage 2 (B) y- and x-passes for this qz slice
    for cp in sf.coeff_plans:
        if cp.is_cell_constant:
            continue
        ci = cp.coeff_index
        P = cp.tp.num_dofs_1d[0]
        plane_pc = _p_plane(P)
        bs_c = cp.num_components
        if sf.is_diagonal:
            b_tab, d_tab, _ = coeff_map[ci]
        else:
            b_tab, d_tab = coeff_xy_map.get(ci, ("", ""))
        for comp in range(bs_c):
            if cp.needs_value:
                lines.append(f"        {ctype} w{ci}_val_{comp} = {zero};")
            if cp.needs_grad:
                lines.append(f"        {ctype} w{ci}_grad_{comp}_0 = {zero};")
                lines.append(f"        {ctype} w{ci}_grad_{comp}_1 = {zero};")
                lines.append(f"        {ctype} w{ci}_grad_{comp}_2 = {zero};")

        if cp.is_collocated_identity:
            for comp in range(bs_c):
                bz_ptr = f"s_c{ci}_{comp}_bz"
                lines.append(f"        if (active && tx < {Q} && ty < {Q}) {{")
                if cp.needs_value:
                    lines.append(
                        f"            w{ci}_val_{comp} = {bz_ptr}[qz * {plane_pc} + {_p_tid(P)}];"
                    )
                if cp.needs_grad:
                    p_str = _p_stride(P)
                    p_cell = _p_cell(P)
                    p_tid = _p_tid(P)
                    lines.append("            #pragma unroll")
                    lines.append(f"            for (int ix = 0; ix < {P}; ++ix) {{")
                    lines.append(
                        f"                w{ci}_grad_{comp}_0 = fma({d_tab}[tx * {P} + ix], "
                        f"{bz_ptr}[qz * {plane_pc} + {p_cell} + ty * {p_str} + ix], "
                        f"w{ci}_grad_{comp}_0);"
                    )
                    lines.append("            }")
                    lines.append("            #pragma unroll")
                    lines.append(f"            for (int iy = 0; iy < {P}; ++iy) {{")
                    lines.append(
                        f"                w{ci}_grad_{comp}_1 = fma({d_tab}[ty * {P} + iy], "
                        f"{bz_ptr}[qz * {plane_pc} + {p_cell} + iy * {p_str} + tx], "
                        f"w{ci}_grad_{comp}_1);"
                    )
                    lines.append("            }")
                    lines.append("            #pragma unroll")
                    lines.append(f"            for (int iz = 0; iz < {P}; ++iz) {{")
                    lines.append(
                        f"                w{ci}_grad_{comp}_2 = fma({d_tab}[qz * {P} + iz], "
                        f"{bz_ptr}[iz * {plane_pc} + {p_tid}], w{ci}_grad_{comp}_2);"
                    )
                    lines.append("            }")
                lines.append("        }")
            continue

        for c0 in range(0, bs_c, batch_size_3d):
            b_comps = list(range(c0, min(bs_c, c0 + batch_size_3d)))
            # Pass 2 (contract y) for batch: tx < P, ty (qy) < Q
            lines.append(f"        if (active && tx < {P} && ty < {Q}) {{")
            for b, comp in enumerate(b_comps):
                bp = _batch_offset_prefix(b, plane)
                bz_ptr = f"s_c{ci}_{comp}_bz"
                dz_ptr = f"s_c{ci}_{comp}_dz"
                lines.append(f"            {ctype} sy_bb_{b} = {zero};")
                if cp.needs_grad:
                    lines.append(f"            {ctype} sy_db_{b} = {zero};")
                    lines.append(f"            {ctype} sy_bd_{b} = {zero};")
                lines.append("            #pragma unroll")
                lines.append(f"            for (int iy = 0; iy < {P}; ++iy) {{")
                p_str = _p_stride(P)
                p_cell = _p_cell(P)
                lines.append(
                    f"                const {ctype} vbz = "
                    f"{bz_ptr}[qz * {plane_pc} + {p_cell} + iy * {p_str} + tx];"
                )
                lines.append(f"                const {ctype} by = {b_tab}[ty * {P} + iy];")
                lines.append(f"                sy_bb_{b} = fma(by, vbz, sy_bb_{b});")
                if cp.needs_grad:
                    lines.append(
                        f"                sy_db_{b} = fma({d_tab}[ty * {P} + iy], vbz, sy_db_{b});"
                    )
                    lines.append(
                        f"                sy_bd_{b} = fma(by, "
                        f"{dz_ptr}[qz * {plane_pc} + {p_cell} + iy * {p_str} + tx], sy_bd_{b});"
                    )
                lines.append("            }")
                lines.append(f"            s_2d_0[{bp}tid] = sy_bb_{b};")
                if cp.needs_grad:
                    lines.append(f"            s_2d_1[{bp}tid] = sy_db_{b};")
                    lines.append(f"            s_2d_2[{bp}tid] = sy_bd_{b};")
            lines.append("        }")
            lines.append("        __syncthreads();")

            # Pass 3 (contract x into registers) for batch: tx (qx) < Q, ty (qy) < Q
            lines.append(f"        if (active && tx < {Q} && ty < {Q}) {{")
            lines.append("            #pragma unroll")
            lines.append(f"            for (int ix = 0; ix < {P}; ++ix) {{")
            lines.append(f"                const {ctype} bx = {b_tab}[tx * {P} + ix];")
            if cp.needs_grad:
                lines.append(f"                const {ctype} dx = {d_tab}[tx * {P} + ix];")
            for b, comp in enumerate(b_comps):
                bp = _batch_offset_prefix(b, plane)
                lines.append(
                    f"                const {ctype} tbb_{b} = "
                    f"s_2d_0[{bp}cell_base + ty * {M} + ix];"
                )
                if cp.needs_value:
                    lines.append(
                        f"                w{ci}_val_{comp} = fma(bx, tbb_{b}, w{ci}_val_{comp});"
                    )
                if cp.needs_grad:
                    lines.append(
                        f"                w{ci}_grad_{comp}_0 = fma(dx, tbb_{b}, "
                        f"w{ci}_grad_{comp}_0);"
                    )
                    lines.append(
                        f"                w{ci}_grad_{comp}_1 = fma(bx, "
                        f"s_2d_1[{bp}cell_base + ty * {M} + ix], w{ci}_grad_{comp}_1);"
                    )
                    lines.append(
                        f"                w{ci}_grad_{comp}_2 = fma(bx, "
                        f"s_2d_2[{bp}cell_base + ty * {M} + ix], w{ci}_grad_{comp}_2);"
                    )
            lines.append("            }")
            lines.append("        }")
            lines.append("        __syncthreads();")

    # Stage 3 (D): Quadrature-point physics in registers at (qx = tx, qy = ty, qz)
    ent_expr_3d = "cidx" if is_tagged else "cell"
    n_ent_expr_3d = "num_active_cells" if is_tagged else "num_cells"
    q_expr_3d = f"((qx * {Q} + qy) * {Q} + qz)"
    if is_qdata_setup:
        lines.append(f"        if (active && tx < {Q} && ty < {Q}) {{")
        lines.append("            const int qx = tx;")
        lines.append("            const int qy = ty;")
        lines.append(
            f"            const {ctype} q_weight = "
            "c_quad_w1d[qx] * c_quad_w1d[qy] * c_quad_w1d[qz];"
        )
        lines.extend(
            _emit_tp_geometry_at_qpoint(
                ir,
                sf,
                scalar_type,
                indent="            ",
                coord_xy_b_tab=coord_xy_b,
                coord_xy_d_tab=coord_xy_d,
            )
        )
        sinks_3d: dict[int, list[str]] = {}
        for slot, root_id in enumerate(ir.qdata_roots):
            qidx = format_qdata_index(
                ir.qdata_layout, slot, q_expr_3d, ent_expr_3d, n_ent_expr_3d, Q * Q * Q
            )
            sinks_3d.setdefault(root_id, []).append(f"y[{qidx}] = {{expr}};")
        dag_lines, _ = emit_scheduled_dag(
            ir.qpoint_graph,
            plan.scheduled_graph,
            scalar_type,
            q_expr=q_expr_3d,
            quad_weight_expr="q_weight",
            vertex_expr_fn=_build_vertex_expr_fn(sf, gdim),
            indent="            ",
            root_sinks=sinks_3d,
        )
        lines.extend(dag_lines)
        lines.append("        }")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines), (M, M, cpb), cpb

    roots = ir.output_roots
    if not sf.is_diagonal:
        for k in range(len(roots)):
            lines.append(f"        {ctype} out_q_{k} = {zero};")

    lines.append(f"        if (active && tx < {Q} && ty < {Q}) {{")
    lines.append("            const int qx = tx;")
    lines.append("            const int qy = ty;")
    lines.append(
        f"            const {ctype} q_weight = c_quad_w1d[qx] * c_quad_w1d[qy] * c_quad_w1d[qz];"
    )
    lines.extend(
        _emit_tp_geometry_at_qpoint(
            ir,
            sf,
            scalar_type,
            indent="            ",
            coord_xy_b_tab=coord_xy_b,
            coord_xy_d_tab=coord_xy_d,
        )
    )

    qd_load_3d = (
        (
            lambda slot: (
                "qdata["
                + format_qdata_index(
                    ir.qdata_layout, slot, q_expr_3d, ent_expr_3d, n_ent_expr_3d, Q * Q * Q
                )
                + "]"
            )
        )
        if ir.num_qdata_slots > 0
        else None
    )
    diag_root_sinks: dict[int, list[str]] | None = None
    if sf.is_diagonal:
        diag_root_sinks = {
            rid: [f"s_out_q[{slot * plane_q} + cell_q + ty * {Q} + tx] = {{expr}};"]
            for rid, slot in root_to_slot.items()
        }
    dag_lines, expr_map = emit_scheduled_dag(
        ir.qpoint_graph,
        plan.scheduled_graph,
        scalar_type,
        q_expr=q_expr_3d,
        quad_weight_expr="q_weight",
        vertex_expr_fn=_build_vertex_expr_fn(sf, gdim),
        qdata_load_expr=qd_load_3d,
        indent="            ",
        root_sinks=diag_root_sinks,
    )
    lines.extend(dag_lines)
    if not sf.is_diagonal:
        for k, rid in enumerate(roots):
            lines.append(f"            out_q_{k} = {expr_map[rid]};")
    lines.append("        }")

    if is_scalar:
        lines.append("        scalar_acc += out_q_0;")
        lines.append("    }")  # end qz loop
        _, smem_red_scalars = emit_block_reduce_sum_helper(scalar_type, threads_per_block)
        lines.append(f"    __shared__ {ctype} s_red[{smem_red_scalars}];")
        lines.append(f"    const {ctype} blk_sum = cufc_block_reduce_sum(scalar_acc, s_red);")
        lines.append("    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {")
        lines.append("        atomicAdd(&y[0], blk_sum);")
        lines.append("    }")
        lines.append("}")
        return "\n".join(lines), (M, M, cpb), cpb

    # Stage 4 (B^T) x- and y-adjoint for this qz slice
    if sf.is_diagonal:
        lines.append("        __syncthreads();")
        diag_groups: dict[tuple[int, str, str], list[tuple[int, str]]] = {}
        for term in ir.diagonal_terms:
            tx_tab = diag_table_for_axis(term.test_deriv_axis, term.trial_deriv_axis, 0)
            ty_tab = diag_table_for_axis(term.test_deriv_axis, term.trial_deriv_axis, 1)
            tz_tab = diag_table_for_axis(term.test_deriv_axis, term.trial_deriv_axis, 2)
            diag_groups.setdefault((term.node_id, tx_tab, ty_tab), []).append(
                (comp_to_slot[term.component], tz_tab)
            )
        for (nid, tx_tab, ty_tab), targets in diag_groups.items():
            q_off = root_to_slot[nid] * plane_q
            lines.append(f"        if (active && tx < {Pt} && ty < {Q}) {{")
            lines.append(f"            {ctype} acc = {zero};")
            lines.append("            #pragma unroll")
            lines.append(f"            for (int qx = 0; qx < {Q}; ++qx) {{")
            lines.append(
                f"                acc = fma({tx_tab}[qx * {Pt} + tx], "
                f"s_out_q[{q_off} + cell_q + ty * {Q} + qx], acc);"
            )
            lines.append("            }")
            lines.append("            s_2d_0[tid] = acc;")
            lines.append("        }")
            lines.append("        __syncthreads();")
            lines.append(f"        if (active && tx < {Pt} && ty < {Pt}) {{")
            lines.append(f"            {ctype} acc_y = {zero};")
            lines.append("            #pragma unroll")
            lines.append(f"            for (int qy = 0; qy < {Q}; ++qy) {{")
            lines.append(
                f"                acc_y = fma({ty_tab}[qy * {Pt} + ty], "
                f"s_2d_0[cell_base + qy * {M} + tx], acc_y);"
            )
            lines.append("            }")
            for c_slot, tz_tab in targets:
                lines.append("            #pragma unroll")
                lines.append(f"            for (int iz = 0; iz < {Pt}; ++iz) {{")
                s_idx = f"({c_slot * Pt} + iz) * {plane_pt} + cell_pt + ty * {Pt} + tx"
                lines.append(
                    f"                s_y[{s_idx}] = "
                    f"fma({tz_tab}[qz * {Pt} + iz], acc_y, s_y[{s_idx}]);"
                )
                lines.append("            }")
            lines.append("        }")
            lines.append("        __syncthreads();")
    else:
        active_comps_3d: list[tuple[int, int | None, int | None, int | None, int | None]] = []
        for comp in range(bs_test):
            f_val_k = next(
                (
                    k
                    for k, f in enumerate(ir.fluxes)
                    if f.component == comp and f.deriv_axis is None
                ),
                None,
            )
            f_g0_k = next(
                (k for k, f in enumerate(ir.fluxes) if f.component == comp and f.deriv_axis == 0),
                None,
            )
            f_g1_k = next(
                (k for k, f in enumerate(ir.fluxes) if f.component == comp and f.deriv_axis == 1),
                None,
            )
            f_g2_k = next(
                (k for k, f in enumerate(ir.fluxes) if f.component == comp and f.deriv_axis == 2),
                None,
            )
            if f_val_k is None and f_g0_k is None and f_g1_k is None and f_g2_k is None:
                continue
            active_comps_3d.append((comp, f_val_k, f_g0_k, f_g1_k, f_g2_k))

        for c0 in range(0, len(active_comps_3d), batch_size_3d):
            batch_3d = active_comps_3d[c0 : c0 + batch_size_3d]
            if sf.test_is_collocated_identity:
                for comp, _fv, _fg0, _fg1, f_g2_k in batch_3d:
                    if f_g2_k is not None:
                        lines.append(
                            f"        if (active && tx < {Pt} && ty < {Pt}) "
                            f"s_out_{comp}_D[qz * {plane_pt_slab} + tid_p{Pt}] = out_q_{f_g2_k};"
                        )
                xy_batch = [
                    (b, item)
                    for b, item in enumerate(batch_3d)
                    if item[1] is not None or item[2] is not None or item[3] is not None
                ]
                if xy_batch:
                    lines.append(f"        if (active && tx < {Q} && ty < {Q}) {{")
                    for b, (_comp, f_val_k, f_g0_k, f_g1_k, _fg2) in xy_batch:
                        bp = _batch_offset_prefix(b, plane)
                        if f_val_k is not None:
                            lines.append(f"            s_2d_0[{bp}tid] = out_q_{f_val_k};")
                        if f_g0_k is not None:
                            lines.append(f"            s_2d_1[{bp}tid] = out_q_{f_g0_k};")
                        if f_g1_k is not None:
                            lines.append(f"            s_2d_2[{bp}tid] = out_q_{f_g1_k};")
                    lines.append("        }")
                    lines.append("        __syncthreads();")
                    lines.append(f"        if (active && tx < {Pt} && ty < {Pt}) {{")
                    for b, (comp, f_val_k, f_g0_k, f_g1_k, _fg2) in xy_batch:
                        bp = _batch_offset_prefix(b, plane)
                        lines.append(
                            f"            {ctype} acc_{b} = "
                            + (f"s_2d_0[{bp}tid];" if f_val_k is not None else f"{zero};")
                        )
                        if f_g0_k is not None:
                            lines.append("            #pragma unroll")
                            lines.append(f"            for (int qx = 0; qx < {Q}; ++qx) {{")
                            lines.append(
                                f"                acc_{b} = fma({test_xy_d}[qx * {Pt} + tx], "
                                f"s_2d_1[{bp}cell_base + ty * {M} + qx], acc_{b});"
                            )
                            lines.append("            }")
                        if f_g1_k is not None:
                            lines.append("            #pragma unroll")
                            lines.append(f"            for (int qy = 0; qy < {Q}; ++qy) {{")
                            lines.append(
                                f"                acc_{b} = fma({test_xy_d}[qy * {Pt} + ty], "
                                f"s_2d_2[{bp}cell_base + qy * {M} + tx], acc_{b});"
                            )
                            lines.append("            }")
                        lines.append(
                            f"            s_out_{comp}_B[qz * {plane_pt_slab} + tid_p{Pt}] = "
                            f"acc_{b};"
                        )
                    lines.append("        }")
                    lines.append("        __syncthreads();")
            else:
                xy_batch = [
                    (b, item)
                    for b, item in enumerate(batch_3d)
                    if item[1] is not None or item[2] is not None or item[3] is not None
                ]
                z_batch = [(b, item) for b, item in enumerate(batch_3d) if item[4] is not None]
                fuse_z = bool(xy_batch) and bool(z_batch) and all(it[1] is None for it in batch_3d)
                pure_val = (
                    (not fuse_z)
                    and bool(xy_batch)
                    and all(it[2] is None and it[3] is None for _b, it in xy_batch)
                )
                if xy_batch:
                    lines.append(f"        if (active && tx < {Q} && ty < {Q}) {{")
                    for b, (_comp, f_val_k, f_g0_k, f_g1_k, f_g2_k) in xy_batch:
                        bp = _batch_offset_prefix(b, plane)
                        if fuse_z:
                            if f_g2_k is not None:
                                lines.append(f"            s_2d_0[{bp}tid] = out_q_{f_g2_k};")
                        elif f_val_k is not None:
                            lines.append(f"            s_2d_0[{bp}tid] = out_q_{f_val_k};")
                        if f_g0_k is not None:
                            lines.append(f"            s_2d_1[{bp}tid] = out_q_{f_g0_k};")
                        if f_g1_k is not None:
                            lines.append(f"            s_2d_2[{bp}tid] = out_q_{f_g1_k};")
                    lines.append("        }")
                    lines.append("        __syncthreads();")
                    if pure_val:
                        # Write x-adjoint directly into unused s_2d_1 (4 -> 3 barriers/qz).
                        lines.append(f"        if (active && tx < {Pt} && ty < {Q}) {{")
                        for b, _it in xy_batch:
                            lines.append(f"            {ctype} tx_by_{b} = {zero};")
                        lines.append("            #pragma unroll")
                        lines.append(f"            for (int qx = 0; qx < {Q}; ++qx) {{")
                        lines.append(
                            f"                const {ctype} bx = {test_xy_b}[qx * {Pt} + tx];"
                        )
                        for b, _it in xy_batch:
                            bp = _batch_offset_prefix(b, plane)
                            lines.append(
                                f"                tx_by_{b} = fma(bx, "
                                f"s_2d_0[{bp}cell_base + ty * {M} + qx], tx_by_{b});"
                            )
                        lines.append("            }")
                        for b, _it in xy_batch:
                            bp = _batch_offset_prefix(b, plane)
                            lines.append(f"            s_2d_1[{bp}tid] = tx_by_{b};")
                        lines.append("        }")
                        lines.append("        __syncthreads();")
                        lines.append(f"        if (active && tx < {Pt} && ty < {Pt}) {{")
                        for b, _it in xy_batch:
                            lines.append(f"            {ctype} acc_{b} = {zero};")
                        lines.append("            #pragma unroll")
                        lines.append(f"            for (int qy = 0; qy < {Q}; ++qy) {{")
                        lines.append(
                            f"                const {ctype} by = {test_xy_b}[qy * {Pt} + ty];"
                        )
                        for b, _it in xy_batch:
                            bp = _batch_offset_prefix(b, plane)
                            lines.append(
                                f"                acc_{b} = fma(by, "
                                f"s_2d_1[{bp}cell_base + qy * {M} + tx], acc_{b});"
                            )
                        lines.append("            }")
                        for b, (comp, _fv, _fg0, _fg1, _fg2) in xy_batch:
                            lines.append(
                                f"            s_out_{comp}_B[qz * {plane_pt_slab} + tid_p{Pt}] = "
                                f"acc_{b};"
                            )
                        lines.append("        }")
                        lines.append("        __syncthreads();")
                    else:
                        for _b, (comp, _fv, _fg0, _fg1, _fg2) in xy_batch:
                            lines.append(f"        {ctype} tx_by_{comp} = {zero};")
                            lines.append(f"        {ctype} tx_dy_{comp} = {zero};")
                            if fuse_z:
                                lines.append(f"        {ctype} tx_z_{comp} = {zero};")
                        need_bx = fuse_z or any(
                            it[1] is not None or it[3] is not None for _b, it in xy_batch
                        )
                        need_dx = any(it[2] is not None for _b, it in xy_batch)
                        lines.append(f"        if (active && tx < {Pt} && ty < {Q}) {{")
                        lines.append("            #pragma unroll")
                        lines.append(f"            for (int qx = 0; qx < {Q}; ++qx) {{")
                        if need_bx:
                            lines.append(
                                f"                const {ctype} bx = {test_xy_b}[qx * {Pt} + tx];"
                            )
                        if need_dx:
                            lines.append(
                                f"                const {ctype} dx = {test_xy_d}[qx * {Pt} + tx];"
                            )
                        for b, (comp, f_val_k, f_g0_k, f_g1_k, f_g2_k) in xy_batch:
                            bp = _batch_offset_prefix(b, plane)
                            if fuse_z:
                                if f_g2_k is not None:
                                    lines.append(
                                        f"                tx_z_{comp} = fma(bx, "
                                        f"s_2d_0[{bp}cell_base + ty * {M} + qx], tx_z_{comp});"
                                    )
                            elif f_val_k is not None:
                                lines.append(
                                    f"                tx_by_{comp} = fma(bx, "
                                    f"s_2d_0[{bp}cell_base + ty * {M} + qx], tx_by_{comp});"
                                )
                            if f_g0_k is not None:
                                lines.append(
                                    f"                tx_by_{comp} = fma(dx, "
                                    f"s_2d_1[{bp}cell_base + ty * {M} + qx], tx_by_{comp});"
                                )
                            if f_g1_k is not None:
                                lines.append(
                                    f"                tx_dy_{comp} = fma(bx, "
                                    f"s_2d_2[{bp}cell_base + ty * {M} + qx], tx_dy_{comp});"
                                )
                        lines.append("            }")
                        lines.append("        }")
                        lines.append("        __syncthreads();")
                        lines.append(f"        if (active && tx < {Pt} && ty < {Q}) {{")
                        for b, (comp, f_val_k, f_g0_k, f_g1_k, f_g2_k) in xy_batch:
                            bp = _batch_offset_prefix(b, plane)
                            if fuse_z:
                                if f_g2_k is not None:
                                    lines.append(f"            s_2d_0[{bp}tid] = tx_z_{comp};")
                                if f_g0_k is not None:
                                    lines.append(f"            s_2d_1[{bp}tid] = tx_by_{comp};")
                                if f_g1_k is not None:
                                    lines.append(f"            s_2d_2[{bp}tid] = tx_dy_{comp};")
                            else:
                                if f_val_k is not None or f_g0_k is not None:
                                    lines.append(f"            s_2d_0[{bp}tid] = tx_by_{comp};")
                                if f_g1_k is not None:
                                    lines.append(f"            s_2d_1[{bp}tid] = tx_dy_{comp};")
                        lines.append("        }")
                        lines.append("        __syncthreads();")
                        need_by = fuse_z or any(
                            it[1] is not None or it[2] is not None for _b, it in xy_batch
                        )
                        need_dy = any(it[3] is not None for _b, it in xy_batch)
                        lines.append(f"        if (active && tx < {Pt} && ty < {Pt}) {{")
                        for b, (_comp, _fv, _fg0, _fg1, f_g2_k) in xy_batch:
                            lines.append(f"            {ctype} acc_{b} = {zero};")
                            if fuse_z and f_g2_k is not None:
                                lines.append(f"            {ctype} acc_z_{b} = {zero};")
                        lines.append("            #pragma unroll")
                        lines.append(f"            for (int qy = 0; qy < {Q}; ++qy) {{")
                        if need_by:
                            lines.append(
                                f"                const {ctype} by = {test_xy_b}[qy * {Pt} + ty];"
                            )
                        if need_dy:
                            lines.append(
                                f"                const {ctype} dy = {test_xy_d}[qy * {Pt} + ty];"
                            )
                        for b, (_comp, f_val_k, f_g0_k, f_g1_k, f_g2_k) in xy_batch:
                            bp = _batch_offset_prefix(b, plane)
                            if fuse_z:
                                if f_g2_k is not None:
                                    lines.append(
                                        f"                acc_z_{b} = fma(by, "
                                        f"s_2d_0[{bp}cell_base + qy * {M} + tx], acc_z_{b});"
                                    )
                                if f_g0_k is not None:
                                    lines.append(
                                        f"                acc_{b} = fma(by, "
                                        f"s_2d_1[{bp}cell_base + qy * {M} + tx], acc_{b});"
                                    )
                                if f_g1_k is not None:
                                    lines.append(
                                        f"                acc_{b} = fma(dy, "
                                        f"s_2d_2[{bp}cell_base + qy * {M} + tx], acc_{b});"
                                    )
                            else:
                                if f_val_k is not None or f_g0_k is not None:
                                    lines.append(
                                        f"                acc_{b} = fma(by, "
                                        f"s_2d_0[{bp}cell_base + qy * {M} + tx], acc_{b});"
                                    )
                                if f_g1_k is not None:
                                    lines.append(
                                        f"                acc_{b} = fma(dy, "
                                        f"s_2d_1[{bp}cell_base + qy * {M} + tx], acc_{b});"
                                    )
                        lines.append("            }")
                        for b, (comp, _fv, _fg0, _fg1, f_g2_k) in xy_batch:
                            lines.append(
                                f"            s_out_{comp}_B[qz * {plane_pt_slab} + tid_p{Pt}] = "
                                f"acc_{b};"
                            )
                            if fuse_z and f_g2_k is not None:
                                lines.append(
                                    f"            s_out_{comp}_D[qz * {plane_pt_slab} + tid_p{Pt}] "
                                    f"= acc_z_{b};"
                                )
                        lines.append("        }")
                        lines.append("        __syncthreads();")

                if z_batch and not fuse_z:
                    lines.append(f"        if (active && tx < {Q} && ty < {Q}) {{")
                    for b, (_comp, _fv, _fg0, _fg1, f_g2_k) in z_batch:
                        bp = _batch_offset_prefix(b, plane)
                        lines.append(f"            s_2d_0[{bp}tid] = out_q_{f_g2_k};")
                    lines.append("        }")
                    lines.append("        __syncthreads();")
                    lines.append(f"        if (active && tx < {Pt} && ty < {Q}) {{")
                    for b, _it in z_batch:
                        lines.append(f"            {ctype} tx_z_{b} = {zero};")
                    lines.append("            #pragma unroll")
                    lines.append(f"            for (int qx = 0; qx < {Q}; ++qx) {{")
                    lines.append(f"                const {ctype} bx = {test_xy_b}[qx * {Pt} + tx];")
                    for b, _it in z_batch:
                        bp = _batch_offset_prefix(b, plane)
                        lines.append(
                            f"                tx_z_{b} = fma(bx, "
                            f"s_2d_0[{bp}cell_base + ty * {M} + qx], tx_z_{b});"
                        )
                    lines.append("            }")
                    for b, _it in z_batch:
                        bp = _batch_offset_prefix(b, plane)
                        lines.append(f"            s_2d_1[{bp}tid] = tx_z_{b};")
                    lines.append("        }")
                    lines.append("        __syncthreads();")
                    lines.append(f"        if (active && tx < {Pt} && ty < {Pt}) {{")
                    for b, _it in z_batch:
                        lines.append(f"            {ctype} acc_{b} = {zero};")
                    lines.append("            #pragma unroll")
                    lines.append(f"            for (int qy = 0; qy < {Q}; ++qy) {{")
                    lines.append(f"                const {ctype} by = {test_xy_b}[qy * {Pt} + ty];")
                    for b, _it in z_batch:
                        bp = _batch_offset_prefix(b, plane)
                        lines.append(
                            f"                acc_{b} = fma(by, "
                            f"s_2d_1[{bp}cell_base + qy * {M} + tx], acc_{b});"
                        )
                    lines.append("            }")
                    for b, (comp, _fv, _fg0, _fg1, _fg2) in z_batch:
                        lines.append(
                            f"            s_out_{comp}_D[qz * {plane_pt_slab} + tid_p{Pt}] = "
                            f"acc_{b};"
                        )
                    lines.append("        }")
                    lines.append("        __syncthreads();")

    lines.append("    }")  # end qz loop

    # Stage 4 (z-adjoint) + Stage 5 (G^T Scatter): each thread (tx, ty) sweeps iz = 0..Pt-1
    n_pt3 = Pt * Pt * Pt
    lines.append(f"    if (active && tx < {Pt} && ty < {Pt}) {{")
    lines.append(f"        for (int iz = 0; iz < {Pt}; ++iz) {{")
    tp_idx = f"(tx * {Pt} + ty) * {Pt} + iz"
    dst_idx = f"{test_perm_name}[{tp_idx}]" if test_perm_name else tp_idx
    lines.append(f"            const int base_dof = test_dofmap[cell * {n_pt3} + {dst_idx}];")

    if sf.is_diagonal:
        for c_slot, comp in enumerate(active_out_comps):
            s_idx = f"({c_slot * Pt} + iz) * {plane_pt} + cell_pt + ty * {Pt} + tx"
            lines.append(f"            const {ctype} y_acc_{comp} = s_y[{s_idx}];")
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
            wstmt = (
                f"y[{y_idx}] = y_acc_{comp};" if is_dg else f"atomicAdd(&y[{y_idx}], y_acc_{comp});"
            )
            lines.append(f"            if (!({bc_cond})) {{ {wstmt} }}")
    else:
        for comp in range(out_bs):
            comp_tags = [tag for (c_id, tag) in out_z_off if c_id == comp]
            if not comp_tags:
                continue
            lines.append(f"            {ctype} y_acc_{comp} = {zero};")
            if sf.test_is_collocated_identity:
                if "B" in comp_tags:
                    lines.append(
                        f"            y_acc_{comp} = "
                        f"s_out_{comp}_B[iz * {plane_pt_slab} + tid_p{Pt}];"
                    )
                if "D" in comp_tags:
                    lines.append("            #pragma unroll")
                    lines.append(f"            for (int qz = 0; qz < {Q}; ++qz) {{")
                    lines.append(
                        f"                y_acc_{comp} = fma(c_test_D[qz * {Pt} + iz], "
                        f"s_out_{comp}_D[qz * {plane_pt_slab} + tid_p{Pt}], y_acc_{comp});"
                    )
                    lines.append("            }")
            else:
                lines.append("            #pragma unroll")
                lines.append(f"            for (int qz = 0; qz < {Q}; ++qz) {{")
                if "B" in comp_tags:
                    lines.append(
                        f"                y_acc_{comp} = fma(c_test_B[qz * {Pt} + iz], "
                        f"s_out_{comp}_B[qz * {plane_pt_slab} + tid_p{Pt}], y_acc_{comp});"
                    )
                if "D" in comp_tags:
                    lines.append(
                        f"                y_acc_{comp} = fma(c_test_D[qz * {Pt} + iz], "
                        f"s_out_{comp}_D[qz * {plane_pt_slab} + tid_p{Pt}], y_acc_{comp});"
                    )
                lines.append("            }")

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
            wstmt = (
                f"y[{y_idx}] = y_acc_{comp};" if is_dg else f"atomicAdd(&y[{y_idx}], y_acc_{comp});"
            )
            lines.append(f"            if (!({bc_cond})) {{ {wstmt} }}")

    lines.append("        }")
    lines.append("    }")
    lines.append("}")
    return "\n".join(lines), (M, M, cpb), cpb


def generate_tensor_cuda_source(
    ir: KernelIR,
    sf: SumFactPlan,
    plan: LaunchPlan,
    *,
    scalar_type: ScalarTypeName = "float64",
    cells_per_block_override: int | None = None,
    min_blocks_per_sm_override: int | None = None,
) -> tuple[str, tuple[int, int, int], int, DofmapLayout]:
    """Generate a two-way GPU sum-factorized CUDA C++ kernel for quad/hex ``ir``."""
    decls, coeff_map, test_perm, coord_perm = _emit_1d_tables(ir, sf, scalar_type)
    header = "\n\n".join(decls)
    effective_cpb = (
        cells_per_block_override if cells_per_block_override is not None else plan.cells_per_block
    )

    if sf.dim == 2:
        body, block_dim, cpb = _emit_2d_quad_kernel(
            ir,
            sf,
            plan,
            scalar_type,
            coeff_map,
            test_perm,
            coord_perm,
            cells_per_block_override=effective_cpb,
            min_blocks_per_sm_override=min_blocks_per_sm_override,
        )
    else:
        body, block_dim, cpb = _emit_3d_hex_kernel(
            ir,
            sf,
            plan,
            scalar_type,
            coeff_map,
            test_perm,
            coord_perm,
            cells_per_block_override=effective_cpb,
            min_blocks_per_sm_override=min_blocks_per_sm_override,
        )

    if ir.mode == "scalar":
        threads_total = block_dim[0] * block_dim[1] * block_dim[2]
        helper_src, _ = emit_block_reduce_sum_helper(scalar_type, threads_total)
        header = f"{header}\n\n{helper_src}" if header else helper_src

    source = f"{header}\n\n{body}\n"
    return source, block_dim, cpb, DofmapLayout.AOS
