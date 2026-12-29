"""Low-level CUDA C++ expression, constant-table, and geometry code emitter."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import numpy.typing as npt

from cufem.cufc.ir.gpu_ir import KernelIR, QDataLayout
from cufem.cufc.ir.graph import OpKind, ScalarGraph, ScalarNode
from cufem.cufc.optimize.register_model import ScheduledGraph

ScalarTypeName = Literal["float32", "float64"]


def format_qdata_index(
    layout: QDataLayout,
    slot: int,
    q_expr: str,
    ent_expr: str,
    n_ent_expr: str,
    n_q: int,
) -> str:
    """Return a coalesced flat index into a cached quadrature-point buffer."""
    if layout == QDataLayout.CELL_SOA:
        return f"(({slot} * {n_q} + ({q_expr})) * {n_ent_expr} + ({ent_expr}))"
    return f"(({slot} * {n_ent_expr} + ({ent_expr})) * {n_q} + ({q_expr}))"


def cpp_scalar_type(scalar_type: ScalarTypeName) -> str:
    """Return the CUDA C++ scalar typename for ``scalar_type``."""
    if scalar_type == "float32":
        return "float"
    if scalar_type == "float64":
        return "double"
    raise ValueError(f"Unsupported scalar_type: {scalar_type!r}")


def format_literal(value: float, scalar_type: ScalarTypeName) -> str:
    """Format a floating-point literal with full precision for CUDA C++."""
    if scalar_type == "float32":
        return f"{repr(float(value))}f"
    return repr(float(value))


def emit_kernel_signature_params(ir: KernelIR, scalar_type: ScalarTypeName) -> list[str]:
    """Return the ordered CUDA kernel parameter declarations for ``ir``."""
    ctype = cpp_scalar_type(scalar_type)
    params: list[str] = []
    if ir.uses_active_cells:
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


def emit_constant_array(
    name: str,
    array: npt.NDArray[np.float64],
    scalar_type: ScalarTypeName,
    *,
    per_line: int = 8,
) -> str:
    """Emit a ``__constant__`` 1D flattened read-only table for Basix basis/quadrature data."""
    ctype = cpp_scalar_type(scalar_type)
    flat = np.ascontiguousarray(array, dtype=np.float64).ravel()
    if flat.size == 0:
        return ""
    items = [format_literal(float(v), scalar_type) for v in flat]
    lines: list[str] = [f"__constant__ {ctype} {name}[{flat.size}] = {{"]
    for i in range(0, len(items), per_line):
        chunk = ", ".join(items[i : i + per_line])
        comma = "," if i + per_line < len(items) else ""
        lines.append(f"    {chunk}{comma}")
    lines.append("};")
    return "\n".join(lines)


def emit_block_reduce_sum_helper(
    scalar_type: ScalarTypeName,
    block_threads: int,
) -> tuple[str, int]:
    """Emit a ``__device__`` block-wide sum reduction helper ``cufc_block_reduce_sum``.

    Returns ``(cuda_source, smem_scalars)`` where ``smem_scalars`` is the required
    ``__shared__`` array length (in elements of ``scalar_type``) passed as ``s_red``.
    Uses a fast 2-level warp-shuffle reduction when ``block_threads`` is a multiple of 32
    and an exact shared-memory binary-tree reduction otherwise (avoiding partial-warp
    shuffle undefined behavior).
    """
    ctype = cpp_scalar_type(scalar_type)
    zero = format_literal(0.0, scalar_type)
    if block_threads <= 1:
        src = "\n".join(
            [
                f"static __device__ __forceinline__ {ctype} cufc_block_reduce_sum("
                f"{ctype} val, {ctype}* s_red) {{",
                "    (void)s_red;",
                "    return val;",
                "}",
            ]
        )
        return src, 1

    if block_threads % 32 == 0:
        num_warps = block_threads // 32
        src = "\n".join(
            [
                f"static __device__ __forceinline__ {ctype} cufc_block_reduce_sum("
                f"{ctype} val, {ctype}* s_red) {{",
                "    const int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x "
                "+ threadIdx.x;",
                "    const int lane = tid & 31;",
                "    const int warp = tid >> 5;",
                "    #pragma unroll",
                "    for (int off = 16; off > 0; off >>= 1) {",
                "        val += __shfl_down_sync(0xffffffffu, val, off);",
                "    }",
                "    if (lane == 0) s_red[warp] = val;",
                "    __syncthreads();",
                f"    {ctype} total = {zero};",
                "    if (warp == 0) {",
                f"        total = (lane < {num_warps}) ? s_red[lane] : {zero};",
                "        #pragma unroll",
                "        for (int off = 16; off > 0; off >>= 1) {",
                "            total += __shfl_down_sync(0xffffffffu, total, off);",
                "        }",
                "    }",
                "    return total;",
                "}",
            ]
        )
        return src, num_warps

    init_stride = 1 << ((block_threads - 1).bit_length() - 1)
    src = "\n".join(
        [
            f"static __device__ __forceinline__ {ctype} cufc_block_reduce_sum("
            f"{ctype} val, {ctype}* s_red) {{",
            "    const int tid = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x "
            "+ threadIdx.x;",
            "    s_red[tid] = val;",
            "    __syncthreads();",
            f"    for (int stride = {init_stride}; stride > 0; stride >>= 1) {{",
            f"        if (tid < stride && tid + stride < {block_threads}) {{",
            "            s_red[tid] += s_red[tid + stride];",
            "        }",
            "        __syncthreads();",
            "    }",
            "    return s_red[0];",
            "}",
        ]
    )
    return src, block_threads


def emit_geometry_computation(
    ir: KernelIR,
    scalar_type: ScalarTypeName,
    *,
    coord_load_expr: str,
    q_expr: str,
    indent: str = "    ",
    include_spatial_coord: bool = True,
    include_jacobian: bool = True,
) -> list[str]:
    """Emit CUDA statements computing ``J_{r}_{c}``, ``K_{r}_{c}``, ``detJ``, and ``x_phys``.

    Parameters
    ----------
    coord_load_expr:
        Format template taking ``(a, r)`` (local coord node index, spatial dim) and returning
        a C++ expression for coordinate ``X[a, r]`` (e.g. ``"s_coords[{a} * {gdim} + {r}]"``).
    q_expr:
        C++ expression for the quadrature point index (``"0"`` for affine Jacobians).
    include_spatial_coord:
        Whether to emit ``x_phys_r`` (always varies with ``q`` even on affine simplices).
    include_jacobian:
        Whether to emit ``J``, ``detJ``, and ``K = J^{-1}``.
    """
    ctype = cpp_scalar_type(scalar_type)
    tdim = ir.tdim
    gdim = ir.gdim
    n_coord = ir.coord_table.scalar_num_dofs
    geom = ir.geometry
    lines: list[str] = []

    if include_spatial_coord and geom.needs_spatial_coord:
        for r in range(gdim):
            terms = [
                f"c_coord_val[({q_expr}) * {n_coord} + {a}] * "
                f"{coord_load_expr.format(a=a, r=r, gdim=gdim)}"
                for a in range(n_coord)
            ]
            lines.append(f"{indent}const {ctype} x_phys_{r} = {' + '.join(terms)};")

    if not include_jacobian or not (
        geom.needs_jacobian or geom.needs_jacobian_inv or geom.needs_jacobian_det
    ):
        return lines

    if gdim != tdim:
        raise NotImplementedError(
            f"Embedded manifold Jacobians (gdim={gdim} != tdim={tdim}) are not yet implemented."
        )

    # Compute J_{r}_{c} = sum_a dphi_coord[c, q, a] * X[a, r]
    if geom.is_affine:
        # On affine P1 simplices, dphi_coord is constant across q: read directly as literals!
        dphi = ir.coord_table.derivatives  # (tdim, n_q, n_coord)
        for r in range(gdim):
            for c in range(tdim):
                terms = []
                for a in range(n_coord):
                    coeff = float(dphi[c, 0, a])
                    if abs(coeff) < 1e-14:
                        continue
                    x_expr = coord_load_expr.format(a=a, r=r, gdim=gdim)
                    if abs(coeff - 1.0) < 1e-14:
                        terms.append(x_expr)
                    elif abs(coeff + 1.0) < 1e-14:
                        terms.append(f"(-{x_expr})")
                    else:
                        terms.append(f"({format_literal(coeff, scalar_type)} * {x_expr})")
                rhs = " + ".join(terms) if terms else format_literal(0.0, scalar_type)
                lines.append(f"{indent}const {ctype} J_{r}_{c} = {rhs};")
    else:
        nq = ir.quadrature.num_points
        for r in range(gdim):
            for c in range(tdim):
                lines.append(f"{indent}{ctype} J_{r}_{c} = {format_literal(0.0, scalar_type)};")
                for a in range(n_coord):
                    lines.append(
                        f"{indent}J_{r}_{c} = fma("
                        f"c_coord_dphi[({c} * {nq} + ({q_expr})) * {n_coord} + {a}], "
                        f"{coord_load_expr.format(a=a, r=r, gdim=gdim)}, J_{r}_{c});"
                    )

    if not (geom.needs_jacobian_inv or geom.needs_jacobian_det):
        return lines

    one = format_literal(1.0, scalar_type)
    if tdim == 1:
        lines.append(f"{indent}const {ctype} detJ = J_0_0;")
        if geom.needs_jacobian_inv:
            lines.append(f"{indent}const {ctype} K_0_0 = {one} / detJ;")
    elif tdim == 2:
        lines.append(f"{indent}const {ctype} detJ = J_0_0 * J_1_1 - J_0_1 * J_1_0;")
        if geom.needs_jacobian_inv:
            lines.append(f"{indent}const {ctype} inv_detJ = {one} / detJ;")
            lines.append(f"{indent}const {ctype} K_0_0 = J_1_1 * inv_detJ;")
            lines.append(f"{indent}const {ctype} K_0_1 = -J_0_1 * inv_detJ;")
            lines.append(f"{indent}const {ctype} K_1_0 = -J_1_0 * inv_detJ;")
            lines.append(f"{indent}const {ctype} K_1_1 = J_0_0 * inv_detJ;")
    elif tdim == 3:
        lines.append(f"{indent}const {ctype} c00 = J_1_1 * J_2_2 - J_1_2 * J_2_1;")
        lines.append(f"{indent}const {ctype} c01 = J_1_2 * J_2_0 - J_1_0 * J_2_2;")
        lines.append(f"{indent}const {ctype} c02 = J_1_0 * J_2_1 - J_1_1 * J_2_0;")
        lines.append(
            f"{indent}const {ctype} detJ = J_0_0 * c00 + J_0_1 * c01 + J_0_2 * c02;"
        )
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


def _terminal_expr(
    node: ScalarNode,
    scalar_type: ScalarTypeName,
    q_expr: str,
    quad_weight_expr: str | None = None,
    vertex_expr_fn: Callable[[int, int, int], str] | None = None,
    qdata_load_expr: Callable[[int], str] | None = None,
) -> str:
    sfx = "_m" if node.side == 1 else ""
    if node.op == OpKind.LITERAL:
        assert node.value is not None
        return format_literal(node.value, scalar_type)
    if node.op == OpKind.CONSTANT:
        c_idx, flat = int(node.meta[0]), int(node.meta[1])
        return f"constants[{c_idx} + {flat}]" if flat else f"constants[{c_idx}]"
    if node.op == OpKind.QUAD_WEIGHT:
        return quad_weight_expr if quad_weight_expr is not None else f"c_quad_w[{q_expr}]"
    if node.op == OpKind.JACOBIAN:
        r, c = int(node.meta[0]), int(node.meta[1])
        return f"J{sfx}_{r}_{c}"
    if node.op == OpKind.JACOBIAN_INV:
        r, c = int(node.meta[0]), int(node.meta[1])
        return f"K{sfx}_{r}_{c}"
    if node.op == OpKind.JACOBIAN_DET:
        return f"detJ{sfx}"
    if node.op == OpKind.SPATIAL_COORD:
        comp = int(node.meta[0])
        return f"x_phys{sfx}_{comp}"
    if node.op == OpKind.REF_NORMAL:
        axis = int(node.meta[0])
        return f"ref_n{sfx}_{axis}"
    if node.op == OpKind.CELL_FACET_JAC:
        r, c = int(node.meta[0]), int(node.meta[1])
        return f"cfj{sfx}_{r}_{c}"
    if node.op == OpKind.CELL_VERTEX:
        v_idx, comp = int(node.meta[0]), int(node.meta[1])
        if vertex_expr_fn is None:
            raise RuntimeError("CELL_VERTEX terminal emitted without vertex_expr_fn.")
        return vertex_expr_fn(v_idx, comp, node.side)
    if node.op == OpKind.COEFF_VAL:
        c_idx, comp = int(node.meta[0]), int(node.meta[1])
        return f"w{c_idx}{sfx}_val_{comp}"
    if node.op == OpKind.COEFF_GRAD:
        c_idx, comp, axis = int(node.meta[0]), int(node.meta[1]), int(node.meta[2])
        return f"w{c_idx}{sfx}_grad_{comp}_{axis}"
    if node.op == OpKind.QDATA_LOAD:
        slot = int(node.meta[0])
        if qdata_load_expr is None:
            raise RuntimeError("QDATA_LOAD terminal emitted without qdata_load_expr.")
        return qdata_load_expr(slot)
    raise ValueError(f"Unexpected terminal op in qpoint_graph: {node.op}")


def _op_expr(node: ScalarNode, arg_exprs: list[str], scalar_type: ScalarTypeName) -> str:
    f_sfx = "f" if scalar_type == "float32" else ""
    op = node.op
    if op == OpKind.ADD:
        return f"({arg_exprs[0]} + {arg_exprs[1]})"
    if op == OpKind.SUB:
        return f"({arg_exprs[0]} - {arg_exprs[1]})"
    if op == OpKind.MUL:
        return f"({arg_exprs[0]} * {arg_exprs[1]})"
    if op == OpKind.DIV:
        return f"({arg_exprs[0]} / {arg_exprs[1]})"
    if op == OpKind.NEG:
        return f"(-{arg_exprs[0]})"
    if op == OpKind.POW:
        return f"pow{f_sfx}({arg_exprs[0]}, {arg_exprs[1]})"
    if op == OpKind.ABS:
        return f"fabs{f_sfx}({arg_exprs[0]})"
    if op == OpKind.SQRT:
        return f"sqrt{f_sfx}({arg_exprs[0]})"
    if op == OpKind.SIN:
        return f"sin{f_sfx}({arg_exprs[0]})"
    if op == OpKind.COS:
        return f"cos{f_sfx}({arg_exprs[0]})"
    if op == OpKind.TAN:
        return f"tan{f_sfx}({arg_exprs[0]})"
    if op == OpKind.EXP:
        return f"exp{f_sfx}({arg_exprs[0]})"
    if op == OpKind.LOG:
        return f"log{f_sfx}({arg_exprs[0]})"
    if op == OpKind.MIN:
        return f"fmin{f_sfx}({arg_exprs[0]}, {arg_exprs[1]})"
    if op == OpKind.MAX:
        return f"fmax{f_sfx}({arg_exprs[0]}, {arg_exprs[1]})"
    if op == OpKind.EQ:
        return f"({arg_exprs[0]} == {arg_exprs[1]})"
    if op == OpKind.NE:
        return f"({arg_exprs[0]} != {arg_exprs[1]})"
    if op == OpKind.LT:
        return f"({arg_exprs[0]} < {arg_exprs[1]})"
    if op == OpKind.LE:
        return f"({arg_exprs[0]} <= {arg_exprs[1]})"
    if op == OpKind.GT:
        return f"({arg_exprs[0]} > {arg_exprs[1]})"
    if op == OpKind.GE:
        return f"({arg_exprs[0]} >= {arg_exprs[1]})"
    if op == OpKind.COND:
        return f"(({arg_exprs[0]}) ? ({arg_exprs[1]}) : ({arg_exprs[2]}))"
    raise NotImplementedError(f"Unsupported OpKind in CUDA emitter: {op}")


def emit_scheduled_dag(
    graph: ScalarGraph,
    scheduled: ScheduledGraph,
    scalar_type: ScalarTypeName,
    *,
    q_expr: str,
    quad_weight_expr: str | None = None,
    vertex_expr_fn: Callable[[int, int, int], str] | None = None,
    qdata_load_expr: Callable[[int], str] | None = None,
    indent: str = "        ",
    root_sinks: dict[int, list[str]] | None = None,
) -> tuple[list[str], dict[int, str]]:
    """Emit CUDA C++ statements for a register-scheduled ``ScalarGraph``.

    Nodes in ``scheduled.rematerialized_nodes`` are inlined at their use sites instead of
    occupying persistent temporary registers. When ``root_sinks`` maps a root ``node_id``
    to format strings containing ``{expr}``, those sink statements (e.g. ``__shared__``
    stores) are emitted immediately when the root is produced so its register can be freed
    before subsequent roots are evaluated.

    Returns ``(statements, expr_map)`` where ``expr_map[node_id]`` is the C++ variable name
    or inline expression for every node in ``scheduled.order``.
    """
    ctype = cpp_scalar_type(scalar_type)
    remat = scheduled.rematerialized_nodes
    expr_map: dict[int, str] = {}
    lines: list[str] = []

    for nid in scheduled.order:
        node = graph.node(nid)
        if node.is_terminal:
            expr_map[nid] = _terminal_expr(
                node, scalar_type, q_expr, quad_weight_expr, vertex_expr_fn, qdata_load_expr
            )
            if root_sinks and nid in root_sinks:
                for tmpl in root_sinks[nid]:
                    lines.append(f"{indent}{tmpl.format(expr=expr_map[nid])}")
            continue

        arg_exprs = [expr_map[c] for c in node.args]
        rhs = _op_expr(node, arg_exprs, scalar_type)
        if nid in remat:
            expr_map[nid] = rhs
        else:
            var = f"t_{nid}"
            lines.append(f"{indent}const {ctype} {var} = {rhs};")
            expr_map[nid] = var
        if root_sinks and nid in root_sinks:
            for tmpl in root_sinks[nid]:
                lines.append(f"{indent}{tmpl.format(expr=expr_map[nid])}")

    return lines, expr_map
