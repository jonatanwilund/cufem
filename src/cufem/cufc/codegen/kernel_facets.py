"""Exterior (ds) and interior (dS) facet CUDA kernel generators."""

from __future__ import annotations

from cufem.cufc.codegen.cuda_emitter import (
    ScalarTypeName,
    cpp_scalar_type,
    emit_block_reduce_sum_helper,
    emit_constant_array,
    emit_scheduled_dag,
    format_literal,
)
from cufem.cufc.ir.gpu_ir import KernelIR
from cufem.cufc.ir.graph import OpKind
from cufem.cufc.optimize.strategy import DofmapLayout, LaunchPlan


def _emit_side_geometry(
    ir: KernelIR,
    scalar_type: ScalarTypeName,
    *,
    cell_var: str,
    lf_var: str,
    q_var: str,
    sfx: str,
    indent: str,
) -> list[str]:
    """Emit cell Jacobian J, K, detJ, and optional x_phys on a facet side ('' or '_m')."""
    ctype = cpp_scalar_type(scalar_type)
    zero = format_literal(0.0, scalar_type)
    one = format_literal(1.0, scalar_type)
    tdim = ir.tdim
    gdim = ir.gdim
    assert ir.facet_quadrature is not None
    assert ir.facet_coord_table is not None
    n_qf = ir.facet_quadrature.num_points
    n_coord = ir.facet_coord_table.scalar_num_dofs
    geom = ir.geometry
    lines: list[str] = []

    if geom.needs_spatial_coord:
        for r in range(gdim):
            lines.append(f"{indent}{ctype} x_phys{sfx}_{r} = {zero};")
            lines.append(f"{indent}#pragma unroll")
            lines.append(f"{indent}for (int a = 0; a < {n_coord}; ++a) {{")
            lines.append(
                f"{indent}    const int v = coord_dofmap[{cell_var} * {n_coord} + a];"
            )
            lines.append(
                f"{indent}    x_phys{sfx}_{r} = fma("
                f"c_coord_fphi[({lf_var} * {n_qf} + {q_var}) * {n_coord} + a], "
                f"coords[v * {gdim} + {r}], x_phys{sfx}_{r});"
            )
            lines.append(f"{indent}}}")

    if not (geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det):
        return lines

    for r in range(gdim):
        for c in range(tdim):
            lines.append(f"{indent}{ctype} J{sfx}_{r}_{c} = {zero};")
    lines.append(f"{indent}#pragma unroll")
    lines.append(f"{indent}for (int a = 0; a < {n_coord}; ++a) {{")
    lines.append(f"{indent}    const int v = coord_dofmap[{cell_var} * {n_coord} + a];")
    for r in range(gdim):
        lines.append(f"{indent}    const {ctype} xr_{r} = coords[v * {gdim} + {r}];")
    for c in range(tdim):
        lines.append(
            f"{indent}    const {ctype} dc_{c} = "
            f"c_coord_fdphi[(({lf_var} * {tdim} + {c}) * {n_qf} + {q_var}) * {n_coord} + a];"
        )
        for r in range(gdim):
            lines.append(f"{indent}    J{sfx}_{r}_{c} = fma(dc_{c}, xr_{r}, J{sfx}_{r}_{c});")
    lines.append(f"{indent}}}")

    if not (geom.needs_jacobian_inv or geom.needs_jacobian_det):
        return lines

    if tdim == 1:
        lines.append(f"{indent}const {ctype} detJ{sfx} = J{sfx}_0_0;")
        if geom.needs_jacobian_inv:
            lines.append(f"{indent}const {ctype} K{sfx}_0_0 = {one} / detJ{sfx};")
    elif tdim == 2:
        lines.append(
            f"{indent}const {ctype} detJ{sfx} = "
            f"J{sfx}_0_0 * J{sfx}_1_1 - J{sfx}_0_1 * J{sfx}_1_0;"
        )
        if geom.needs_jacobian_inv:
            lines.append(f"{indent}const {ctype} inv_detJ{sfx} = {one} / detJ{sfx};")
            lines.append(f"{indent}const {ctype} K{sfx}_0_0 = J{sfx}_1_1 * inv_detJ{sfx};")
            lines.append(f"{indent}const {ctype} K{sfx}_0_1 = -J{sfx}_0_1 * inv_detJ{sfx};")
            lines.append(f"{indent}const {ctype} K{sfx}_1_0 = -J{sfx}_1_0 * inv_detJ{sfx};")
            lines.append(f"{indent}const {ctype} K{sfx}_1_1 = J{sfx}_0_0 * inv_detJ{sfx};")
    elif tdim == 3:
        lines.append(
            f"{indent}const {ctype} c00{sfx} = "
            f"J{sfx}_1_1 * J{sfx}_2_2 - J{sfx}_1_2 * J{sfx}_2_1;"
        )
        lines.append(
            f"{indent}const {ctype} c01{sfx} = "
            f"J{sfx}_1_2 * J{sfx}_2_0 - J{sfx}_1_0 * J{sfx}_2_2;"
        )
        lines.append(
            f"{indent}const {ctype} c02{sfx} = "
            f"J{sfx}_1_0 * J{sfx}_2_1 - J{sfx}_1_1 * J{sfx}_2_0;"
        )
        lines.append(
            f"{indent}const {ctype} detJ{sfx} = "
            f"J{sfx}_0_0 * c00{sfx} + J{sfx}_0_1 * c01{sfx} + J{sfx}_0_2 * c02{sfx};"
        )
        if geom.needs_jacobian_inv:
            lines.append(f"{indent}const {ctype} inv_detJ{sfx} = {one} / detJ{sfx};")
            lines.append(f"{indent}const {ctype} K{sfx}_0_0 = c00{sfx} * inv_detJ{sfx};")
            lines.append(
                f"{indent}const {ctype} K{sfx}_0_1 = "
                f"(J{sfx}_0_2 * J{sfx}_2_1 - J{sfx}_0_1 * J{sfx}_2_2) * inv_detJ{sfx};"
            )
            lines.append(
                f"{indent}const {ctype} K{sfx}_0_2 = "
                f"(J{sfx}_0_1 * J{sfx}_1_2 - J{sfx}_0_2 * J{sfx}_1_1) * inv_detJ{sfx};"
            )
            lines.append(f"{indent}const {ctype} K{sfx}_1_0 = c01{sfx} * inv_detJ{sfx};")
            lines.append(
                f"{indent}const {ctype} K{sfx}_1_1 = "
                f"(J{sfx}_0_0 * J{sfx}_2_2 - J{sfx}_0_2 * J{sfx}_2_0) * inv_detJ{sfx};"
            )
            lines.append(
                f"{indent}const {ctype} K{sfx}_1_2 = "
                f"(J{sfx}_0_2 * J{sfx}_1_0 - J{sfx}_0_0 * J{sfx}_1_2) * inv_detJ{sfx};"
            )
            lines.append(f"{indent}const {ctype} K{sfx}_2_0 = c02{sfx} * inv_detJ{sfx};")
            lines.append(
                f"{indent}const {ctype} K{sfx}_2_1 = "
                f"(J{sfx}_0_1 * J{sfx}_2_0 - J{sfx}_0_0 * J{sfx}_2_1) * inv_detJ{sfx};"
            )
            lines.append(
                f"{indent}const {ctype} K{sfx}_2_2 = "
                f"(J{sfx}_0_0 * J{sfx}_1_1 - J{sfx}_0_1 * J{sfx}_1_0) * inv_detJ{sfx};"
            )
    return lines


def _emit_facet_coeff_eval(
    ir: KernelIR,
    scalar_type: ScalarTypeName,
    *,
    side: int,
    cell_var: str,
    lf_var: str,
    q_var: str,
    indent: str,
) -> list[str]:
    ctype = cpp_scalar_type(scalar_type)
    zero = format_literal(0.0, scalar_type)
    sfx = "_m" if side == 1 else ""
    assert ir.facet_quadrature is not None
    n_qf = ir.facet_quadrature.num_points
    tdim = ir.tdim

    used_val = {
        int(n.meta[0])
        for n in ir.qpoint_graph.nodes
        if n.op == OpKind.COEFF_VAL and n.side == side
    }
    used_grad = {
        int(n.meta[0])
        for n in ir.qpoint_graph.nodes
        if n.op == OpKind.COEFF_GRAD and n.side == side
    }

    lines: list[str] = []
    for ce in ir.coeff_evals:
        ci = ce.coeff_index
        need_v = ci in used_val
        need_g = ci in used_grad
        if not need_v and not need_g:
            continue
        n_c = ce.table.scalar_num_dofs
        bs_c = ce.num_components

        for comp in range(bs_c):
            if need_v:
                lines.append(f"{indent}{ctype} w{ci}{sfx}_val_{comp} = {zero};")
            if need_g:
                for ax in range(tdim):
                    lines.append(f"{indent}{ctype} w{ci}{sfx}_grad_{comp}_{ax} = {zero};")

        lines.append(f"{indent}for (int i = 0; i < {n_c}; ++i) {{")
        lines.append(f"{indent}    const int bdof = coeff_dofmap_{ci}[{cell_var} * {n_c} + i];")
        if need_v:
            lines.append(
                f"{indent}    const {ctype} bval = "
                f"c_coeff{ci}_fphi[({lf_var} * {n_qf} + {q_var}) * {n_c} + i];"
            )
        if need_g:
            for ax in range(tdim):
                idx_d = f"(({lf_var} * {tdim} + {ax}) * {n_qf} + {q_var}) * {n_c} + i"
                lines.append(
                    f"{indent}    const {ctype} bd_{ax} = c_coeff{ci}_fdphi[{idx_d}];"
                )
        for comp in range(bs_c):
            gdof = f"bdof * {bs_c} + {comp}" if bs_c > 1 else "bdof"
            if ce.is_action_coeff:
                lines.append(
                    f"{indent}    const {ctype} uval_{comp} = "
                    f"(has_x_bc && x_bc_mask[{gdof}]) ? {zero} : coeff_vec_{ci}[{gdof}];"
                )
            else:
                lines.append(f"{indent}    const {ctype} uval_{comp} = coeff_vec_{ci}[{gdof}];")
            if need_v:
                lines.append(
                    f"{indent}    w{ci}{sfx}_val_{comp} = "
                    f"fma(bval, uval_{comp}, w{ci}{sfx}_val_{comp});"
                )
            if need_g:
                for ax in range(tdim):
                    lines.append(
                        f"{indent}    w{ci}{sfx}_grad_{comp}_{ax} = "
                        f"fma(bd_{ax}, uval_{comp}, w{ci}{sfx}_grad_{comp}_{ax});"
                    )
        lines.append(f"{indent}}}")
    return lines


def generate_facet_cuda_source(
    ir: KernelIR,
    plan: LaunchPlan,
    *,
    scalar_type: ScalarTypeName = "float64",
) -> tuple[str, tuple[int, int, int], int, DofmapLayout]:
    """Generate CUDA C++ kernel for an exterior (``ds``) or interior (``dS``) facet integral."""
    is_scalar = ir.mode == "scalar"
    assert ir.facet_quadrature is not None
    if not is_scalar:
        assert ir.facet_test_table is not None
    assert ir.facet_coord_table is not None

    is_interior = ir.integral_type == "interior_facet"
    ctype = cpp_scalar_type(scalar_type)
    zero = format_literal(0.0, scalar_type)
    fq = ir.facet_quadrature
    tdim = ir.tdim
    fdim = tdim - 1
    n_qf = fq.num_points
    n_test = 1 if ir.facet_test_table is None else ir.facet_test_table.scalar_num_dofs
    bs_test = 1 if ir.facet_test_table is None else ir.facet_test_table.block_size

    # Constant tables (automatically place overflow tables in __device__ const > 48 KiB)
    scalar_bytes = 4 if scalar_type == "float32" else 8
    const_budget = 48 * 1024
    const_used = 0
    decls: list[str] = []

    def _add_table(name: str, arr: object) -> None:
        nonlocal const_used
        decl = emit_constant_array(name, arr, scalar_type)  # type: ignore[arg-type]
        nbytes = int(getattr(arr, "size", 0)) * scalar_bytes
        if const_used + nbytes > const_budget:
            decl = decl.replace("__constant__ ", "__device__ const ", 1)
        else:
            const_used += nbytes
        decls.append(decl)

    _add_table("c_quad_w", fq.weights)
    _add_table("c_ref_normal", fq.facet_normals)
    _add_table("c_cfj", fq.facet_jacobians)
    if ir.geometry.needs_spatial_coord:
        _add_table("c_coord_fphi", ir.facet_coord_table.values)
    if (
        ir.geometry.needs_jacobian
        or ir.geometry.needs_jacobian_inv
        or ir.geometry.needs_jacobian_det
    ):
        _add_table("c_coord_fdphi", ir.facet_coord_table.derivatives)

    is_diag = ir.mode in ("diagonal", "block_diagonal")
    if ir.facet_test_table is not None:
        if is_diag:
            test_needs_val = any(
                t.test_deriv_axis is None or t.trial_deriv_axis is None for t in ir.diagonal_terms
            )
            test_needs_grad = any(
                t.test_deriv_axis is not None or t.trial_deriv_axis is not None
                for t in ir.diagonal_terms
            )
        else:
            test_needs_val = any(f.deriv_axis is None for f in ir.fluxes)
            test_needs_grad = any(f.deriv_axis is not None for f in ir.fluxes)
        if test_needs_val:
            _add_table("c_test_fphi", ir.facet_test_table.values)
        if test_needs_grad:
            _add_table("c_test_fdphi", ir.facet_test_table.derivatives)

    coeff_spec_map = {ce.coeff_index: ce for ce in ir.coeff_evals}
    for c_idx, c_ftab in ir.facet_coeff_tables:
        ce = coeff_spec_map.get(c_idx)
        if ce is None or ce.needs_value:
            _add_table(f"c_coeff{c_idx}_fphi", c_ftab.values)
        if ce is None or ce.needs_grad:
            _add_table(f"c_coeff{c_idx}_fdphi", c_ftab.derivatives)

    params = ["int num_facets", "const int* __restrict__ facets"]
    if is_interior:
        params.append("const int* __restrict__ q_map_minus")
    params.extend(
        [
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

    block = 128
    smem_red_scalars = 0
    if is_scalar:
        helper_src, smem_red_scalars = emit_block_reduce_sum_helper(scalar_type, block)
        decls.append(helper_src)

    param_str = ",\n    ".join(params)
    lines: list[str] = [
        f'extern "C" __global__ void __launch_bounds__({block}, 2)',
        f"{ir.name}(",
        f"    {param_str}",
        ") {",
        "    const int fid = blockIdx.x * blockDim.x + threadIdx.x;",
    ]
    if is_scalar:
        lines.extend(
            [
                f"    __shared__ {ctype} s_red[{smem_red_scalars}];",
                f"    {ctype} facet_acc = {zero};",
                "    if (fid < num_facets) {",
                "        const bool has_x_bc = (x_bc_mask != nullptr);",
            ]
        )
        b = "        "
    else:
        lines.extend(
            [
                "    if (fid >= num_facets) return;",
                "    const bool has_y_bc = (y_bc_mask != nullptr);",
                "    const bool has_x_bc = (x_bc_mask != nullptr);",
            ]
        )
        b = "    "

    if is_interior:
        lines.extend(
            [
                f"{b}const int cell_p = facets[4 * fid + 0];",
                f"{b}const int lf_p = facets[4 * fid + 1];",
                f"{b}const int cell_m = facets[4 * fid + 2];",
                f"{b}const int lf_m = facets[4 * fid + 3];",
            ]
        )
    else:
        lines.extend(
            [
                f"{b}const int cell_p = facets[2 * fid + 0];",
                f"{b}const int lf_p = facets[2 * fid + 1];",
            ]
        )

    # Load reference outward normal(s) and CellFacetJacobian(s)
    used_ref_n_sides = {n.side for n in ir.qpoint_graph.nodes if n.op == OpKind.REF_NORMAL}
    used_cfj_sides = {n.side for n in ir.qpoint_graph.nodes if n.op == OpKind.CELL_FACET_JAC}
    for side in sorted(used_ref_n_sides):
        sfx = "_m" if side == 1 else ""
        lf_v = "lf_m" if side == 1 else "lf_p"
        for d in range(tdim):
            lines.append(f"{b}const {ctype} ref_n{sfx}_{d} = c_ref_normal[{lf_v} * {tdim} + {d}];")
    for side in sorted(used_cfj_sides):
        sfx = "_m" if side == 1 else ""
        lf_v = "lf_m" if side == 1 else "lf_p"
        for r in range(tdim):
            for c in range(fdim):
                lines.append(
                    f"{b}const {ctype} cfj{sfx}_{r}_{c} = "
                    f"c_cfj[({lf_v} * {tdim} + {r}) * {fdim} + {c}];"
                )

    # Preload referenced cell vertex coordinates once per facet
    used_verts_by_side: dict[int, set[int]] = {}
    for node in ir.qpoint_graph.nodes:
        if node.op == OpKind.CELL_VERTEX:
            used_verts_by_side.setdefault(node.side, set()).add(int(node.meta[0]))
    if used_verts_by_side:
        n_coord = ir.facet_coord_table.scalar_num_dofs
        gdim = ir.gdim
        for side in sorted(used_verts_by_side):
            sfx = "_m" if side == 1 else ""
            cell_v = "cell_m" if side == 1 else "cell_p"
            for v in sorted(used_verts_by_side[side]):
                lines.append(
                    f"{b}const int cv{sfx}_{v} = coord_dofmap[{cell_v} * {n_coord} + {v}];"
                )
                for r in range(gdim):
                    lines.append(
                        f"{b}const {ctype} Xv{sfx}_{v}_{r} = coords[cv{sfx}_{v} * {gdim} + {r}];"
                    )

    # Quadrature loop over facet quadrature points
    lines.append(f"{b}for (int q = 0; q < {n_qf}; ++q) {{")
    if is_interior:
        lines.append(f"{b}    const int q_m = q_map_minus[fid * {n_qf} + q];")

    # Geometry on '+' side (and '-' side if interior facet references '-' geometry)
    lines.extend(
        _emit_side_geometry(
            ir,
            scalar_type,
            cell_var="cell_p",
            lf_var="lf_p",
            q_var="q",
            sfx="",
            indent=f"{b}    ",
        )
    )
    if is_interior and any(
        n.side == 1
        and n.op
        in (OpKind.JACOBIAN, OpKind.JACOBIAN_INV, OpKind.JACOBIAN_DET, OpKind.SPATIAL_COORD)
        for n in ir.qpoint_graph.nodes
    ):
        lines.extend(
            _emit_side_geometry(
                ir,
                scalar_type,
                cell_var="cell_m",
                lf_var="lf_m",
                q_var="q_m",
                sfx="_m",
                indent=f"{b}    ",
            )
        )

    # Evaluate coefficients on '+' side and (if interior) '-' side
    lines.extend(
        _emit_facet_coeff_eval(
            ir, scalar_type, side=0, cell_var="cell_p", lf_var="lf_p", q_var="q", indent=f"{b}    "
        )
    )
    if is_interior:
        lines.extend(
            _emit_facet_coeff_eval(
                ir,
                scalar_type,
                side=1,
                cell_var="cell_m",
                lf_var="lf_m",
                q_var="q_m",
                indent=f"{b}    ",
            )
        )

    # Stage 3 (D): Scheduled DAG at facet quadrature point q
    dag_lines, expr_map = emit_scheduled_dag(
        ir.qpoint_graph,
        plan.scheduled_graph,
        scalar_type,
        q_expr="q",
        vertex_expr_fn=lambda v, r, side: f"Xv{'_m' if side == 1 else ''}_{v}_{r}",
        indent=f"{b}    ",
    )
    lines.extend(dag_lines)

    if is_scalar:
        assert ir.scalar_root is not None
        lines.append(f"{b}    facet_acc += {expr_map[ir.scalar_root]};")
        lines.append(f"{b}}}")
        lines.append("    }")
        lines.append(f"    const {ctype} blk_sum = cufc_block_reduce_sum(facet_acc, s_red);")
        lines.append("    if (threadIdx.x == 0) {")
        lines.append("        atomicAdd(&y[0], blk_sum);")
        lines.append("    }")
        lines.append("}")
        header = "\n\n".join(d for d in decls if d)
        return f"{header}\n\n" + "\n".join(lines) + "\n", (block, 1, 1), block, DofmapLayout.AOS

    # Stage 4 + 5: Integrate & scatter fluxes or diagonal/block-diagonal terms
    is_block_diag = ir.mode == "block_diagonal"
    out_bs = (bs_test * bs_test) if is_block_diag else bs_test

    if is_diag:
        for side in (0, 1) if is_interior else (0,):
            side_terms = [t for t in ir.diagonal_terms if t.side == side]
            if not side_terms:
                continue
            cell_v = "cell_m" if side == 1 else "cell_p"
            lf_v = "lf_m" if side == 1 else "lf_p"
            q_v = "q_m" if side == 1 else "q"

            lines.append(f"        for (int i = 0; i < {n_test}; ++i) {{")
            lines.append(f"            const int bdof = test_dofmap[{cell_v} * {n_test} + i];")
            for comp in range(out_bs):
                c_terms = [t for t in side_terms if t.component == comp]
                if not c_terms:
                    continue
                lines.append(f"            {ctype} acc_{side}_{comp} = {zero};")
                for t in c_terms:
                    w_expr = expr_map[t.node_id]
                    ba = (
                        f"c_test_fphi[({lf_v} * {n_qf} + {q_v}) * {n_test} + i]"
                        if t.test_deriv_axis is None
                        else f"c_test_fdphi[(({lf_v} * {tdim} + {t.test_deriv_axis}) * {n_qf} "
                        f"+ {q_v}) * {n_test} + i]"
                    )
                    bb = (
                        f"c_test_fphi[({lf_v} * {n_qf} + {q_v}) * {n_test} + i]"
                        if t.trial_deriv_axis is None
                        else f"c_test_fdphi[(({lf_v} * {tdim} + {t.trial_deriv_axis}) * {n_qf} "
                        f"+ {q_v}) * {n_test} + i]"
                    )
                    lines.append(
                        f"            acc_{side}_{comp} = fma({w_expr}, ({ba} * {bb}), "
                        f"acc_{side}_{comp});"
                    )
                if is_block_diag:
                    row_c = comp // bs_test
                    col_c = comp % bs_test
                    y_idx = f"bdof * {out_bs} + {comp}"
                    bc_cond = (
                        f"has_y_bc && (y_bc_mask[bdof * {bs_test} + {row_c}] "
                        f"|| y_bc_mask[bdof * {bs_test} + {col_c}])"
                    )
                else:
                    y_idx = f"bdof * {bs_test} + {comp}" if bs_test > 1 else "bdof"
                    bc_cond = f"has_y_bc && y_bc_mask[{y_idx}]"
                lines.append(
                    f"            if (!({bc_cond})) "
                    f"{{ atomicAdd(&y[{y_idx}], acc_{side}_{comp}); }}"
                )
            lines.append("        }")
    else:
        for side in (0, 1) if is_interior else (0,):
            side_fluxes = [f for f in ir.fluxes if f.side == side]
            if not side_fluxes:
                continue
            cell_v = "cell_m" if side == 1 else "cell_p"
            lf_v = "lf_m" if side == 1 else "lf_p"
            q_v = "q_m" if side == 1 else "q"

            lines.append(f"        for (int i = 0; i < {n_test}; ++i) {{")
            lines.append(f"            const int bdof = test_dofmap[{cell_v} * {n_test} + i];")
            for comp in range(bs_test):
                c_fluxes = [f for f in side_fluxes if f.component == comp]
                if not c_fluxes:
                    continue
                lines.append(f"            {ctype} acc_{side}_{comp} = {zero};")
                for f in c_fluxes:
                    f_expr = expr_map[f.node_id]
                    if f.deriv_axis is None:
                        b_expr = f"c_test_fphi[({lf_v} * {n_qf} + {q_v}) * {n_test} + i]"
                    else:
                        b_expr = (
                            f"c_test_fdphi[(({lf_v} * {tdim} + {f.deriv_axis}) * {n_qf} + {q_v}) "
                            f"* {n_test} + i]"
                        )
                    lines.append(
                        f"            acc_{side}_{comp} = fma({f_expr}, {b_expr}, "
                        f"acc_{side}_{comp});"
                    )
                gdof = f"bdof * {bs_test} + {comp}" if bs_test > 1 else "bdof"
                lines.append(
                    f"            if (!(has_y_bc && y_bc_mask[{gdof}])) "
                    f"{{ atomicAdd(&y[{gdof}], acc_{side}_{comp}); }}"
                )
            lines.append("        }")

    lines.append("    }")
    lines.append("}")
    header = "\n\n".join(d for d in decls if d)
    return f"{header}\n\n" + "\n".join(lines) + "\n", (block, 1, 1), block, DofmapLayout.AOS
