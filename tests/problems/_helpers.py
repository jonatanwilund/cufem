"""Shared mesh, DOF-map, exact quadrature error, and assertion helpers for PDE problem tests."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import basix
import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest

from cufem.cufc.frontend import build_quadrature_rule, tabulate_element
from cufem.cufc.ir.graph import OpKind
from cufem.petsc.vec_interop import petsc_scalar_type
from cufem.runtime.operator import MatrixFreeOperator


def skip_unless_float64() -> None:
    """Skip FP64-accuracy problem checks if PETSc was compiled in single precision."""
    if petsc_scalar_type() != "float64":
        pytest.skip("Problem accuracy check requires float64 PETSc.")


def rect_mesh(
    nx: int,
    ny: int,
    cell_type: Literal["triangle", "quadrilateral"],
    *,
    lx: float = 1.0,
    ly: float = 1.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    """Structured 2D rectangle mesh on [0, lx] x [0, ly] with Basix vertex ordering."""
    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, ly, ny + 1, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])

    def vid(i: int, j: int) -> int:
        return i * (ny + 1) + j

    cells: list[list[int]] = []
    if cell_type == "triangle":
        for i in range(nx):
            for j in range(ny):
                v00, v10 = vid(i, j), vid(i + 1, j)
                v01, v11 = vid(i, j + 1), vid(i + 1, j + 1)
                cells.append([v00, v10, v11])
                cells.append([v00, v11, v01])
    else:
        # Basix quadrilateral vertex ordering: (0,0), (1,0), (0,1), (1,1)
        for i in range(nx):
            for j in range(ny):
                cells.append([vid(i, j), vid(i + 1, j), vid(i, j + 1), vid(i + 1, j + 1)])

    return coords, np.asarray(cells, dtype=np.int32)


def box_mesh(
    nx: int,
    ny: int,
    nz: int,
    cell_type: Literal["tetrahedron", "hexahedron"],
    *,
    lx: float = 1.0,
    ly: float = 1.0,
    lz: float = 1.0,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    """Structured 3D box mesh on [0, lx] x [0, ly] x [0, lz] with positive-detJ orientation."""
    xs = np.linspace(0.0, lx, nx + 1, dtype=np.float64)
    ys = np.linspace(0.0, ly, ny + 1, dtype=np.float64)
    zs = np.linspace(0.0, lz, nz + 1, dtype=np.float64)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells: list[list[int]] = []
    if cell_type == "tetrahedron":
        # Standard 6-tet Kuhn triangulation with positive orientation
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    v000 = vid(i, j, k)
                    v100 = vid(i + 1, j, k)
                    v010 = vid(i, j + 1, k)
                    v110 = vid(i + 1, j + 1, k)
                    v001 = vid(i, j, k + 1)
                    v101 = vid(i + 1, j, k + 1)
                    v011 = vid(i, j + 1, k + 1)
                    v111 = vid(i + 1, j + 1, k + 1)
                    for tet in (
                        [v000, v100, v110, v111],
                        [v000, v110, v010, v111],
                        [v000, v010, v011, v111],
                        [v000, v011, v001, v111],
                        [v000, v001, v101, v111],
                        [v000, v101, v100, v111],
                    ):
                        # Ensure positive Jacobian determinant
                        p = coords[tet]
                        jac = np.column_stack([p[1] - p[0], p[2] - p[0], p[3] - p[0]])
                        if float(np.linalg.det(jac)) < 0.0:
                            tet[2], tet[3] = tet[3], tet[2]
                        cells.append(tet)
    else:
        # Basix hexahedron vertex ordering: z-outer, y-mid, x-inner
        for i in range(nx):
            for j in range(ny):
                for k in range(nz):
                    cells.append(
                        [
                            vid(i, j, k),
                            vid(i + 1, j, k),
                            vid(i, j + 1, k),
                            vid(i + 1, j + 1, k),
                            vid(i, j, k + 1),
                            vid(i + 1, j, k + 1),
                            vid(i, j + 1, k + 1),
                            vid(i + 1, j + 1, k + 1),
                        ]
                    )

    return coords, np.asarray(cells, dtype=np.int32)


def build_element_dofmap(
    coords: npt.NDArray[np.float64],
    coord_dofmap: npt.NDArray[np.int32],
    be_p: basix.finite_element.FiniteElement,
    *,
    discontinuous: bool = False,
    coord_degree: int = 1,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Build C0 or DG scalar DOF map matching the exact dual-point ordering of ``be_p``."""
    be_c = basix.ufl.element("Lagrange", be_p.cell_type.name, coord_degree).basix_element
    ref_pts = np.asarray(be_p.points, dtype=np.float64)
    phi_c = np.asarray(be_c.tabulate(0, ref_pts), dtype=np.float64)[0, :, :, 0]

    n_cells = coord_dofmap.shape[0]
    ndof = be_p.dim

    if discontinuous:
        dofmap = np.arange(n_cells * ndof, dtype=np.int32).reshape(n_cells, ndof)
        phys_all = np.einsum("qa,cad->cqd", phi_c, coords[coord_dofmap])
        return dofmap, phys_all.reshape(n_cells * ndof, coords.shape[1])

    point_to_dof: dict[tuple[int, ...], int] = {}
    dof_coords_list: list[npt.NDArray[np.float64]] = []
    dofmap = np.empty((n_cells, ndof), dtype=np.int32)

    for c in range(n_cells):
        phys = phi_c @ coords[coord_dofmap[c]]
        for i in range(ndof):
            key = tuple(int(round(v * 1e9)) for v in phys[i])
            dof = point_to_dof.get(key)
            if dof is None:
                dof = len(dof_coords_list)
                point_to_dof[key] = dof
                dof_coords_list.append(phys[i])
            dofmap[c, i] = dof

    return dofmap, np.asarray(dof_coords_list, dtype=np.float64)


def extract_facets(
    coord_dm: npt.NDArray[np.int32],
    cell_type_name: str,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Classify all mesh facets into exterior (N_ext, 2) and interior (N_int, 4) lists."""
    ct = basix.CellType[cell_type_name]
    tdim = len(basix.topology(ct)) - 1
    ftop = basix.topology(ct)[tdim - 1]
    facet_map: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for c in range(coord_dm.shape[0]):
        verts = coord_dm[c]
        for lf, local_verts in enumerate(ftop):
            key = tuple(sorted(int(verts[lv]) for lv in local_verts))
            facet_map.setdefault(key, []).append((c, lf))

    ext_list: list[list[int]] = []
    int_list: list[list[int]] = []
    for entries in facet_map.values():
        if len(entries) == 1:
            c, lf = entries[0]
            ext_list.append([c, lf])
        elif len(entries) == 2:
            (cp, lfp), (cm, lfm) = entries
            int_list.append([cp, lfp, cm, lfm])
    return (
        np.asarray(ext_list, dtype=np.int32),
        np.asarray(int_list, dtype=np.int32) if int_list else np.zeros((0, 4), dtype=np.int32),
    )


def select_boundary_dofs(
    dof_coords: npt.NDArray[np.float64],
    predicate: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]],
    *,
    block_size: int = 1,
    components: tuple[int, ...] | None = None,
) -> npt.NDArray[np.int32]:
    """Return global DOF indices where ``predicate(dof_coords)`` is True."""
    node_ids = np.flatnonzero(predicate(dof_coords)).astype(np.int32)
    if block_size == 1:
        return node_ids
    comps = components if components is not None else tuple(range(block_size))
    return np.sort(np.concatenate([node_ids * block_size + c for c in comps]).astype(np.int32))


def full_box_boundary_predicate(
    bounds: tuple[tuple[float, float], ...],
    tol: float = 1e-11,
) -> Callable[[npt.NDArray[np.float64]], npt.NDArray[np.bool_]]:
    """Return a predicate selecting all points on the boundary of an axis-aligned box."""

    def _pred(pts: npt.NDArray[np.float64]) -> npt.NDArray[np.bool_]:
        mask = np.zeros(pts.shape[0], dtype=bool)
        for d, (lo, hi) in enumerate(bounds):
            mask |= (np.abs(pts[:, d] - lo) < tol) | (np.abs(pts[:, d] - hi) < tol)
        return mask

    return _pred


def compute_l2_h1_errors(
    coords: npt.NDArray[np.float64],
    coord_dm: npt.NDArray[np.int32],
    dofmap: npt.NDArray[np.int32],
    el_p: Any,
    u_num: npt.NDArray[np.float64],
    u_exact_fn: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]],
    *,
    grad_exact_fn: Callable[[npt.NDArray[np.float64]], npt.NDArray[np.float64]] | None = None,
    block_size: int = 1,
    quad_degree: int | None = None,
) -> tuple[float, float | None]:
    """Compute exact-quadrature L2 (and optional H1 semi-norm) errors on GPU/CPU solution."""
    be_p = el_p.basix_element
    ct = be_p.cell_type
    gdim = coords.shape[1]
    q_deg = quad_degree if quad_degree is not None else max(2 * be_p.degree + 3, 5)
    q = build_quadrature_rule(ct, q_deg)
    el_c = basix.ufl.element("Lagrange", ct.name, 1)
    tab_p = tabulate_element(el_p, q, extract_tp=False)
    tab_c = tabulate_element(el_c, q, extract_tp=False)

    # Physical coordinates at all (cell, q): shape (C, Q, gdim)
    X_cell = coords[coord_dm]  # (C, n_c, gdim)
    x_phys = np.einsum("qa,cad->cqd", tab_c.values, X_cell)

    # Jacobians J[c, q, r, s] = sum_a dphi_c[s, q, a] * X[c, a, r]
    J = np.einsum("sqa,car->cqrs", tab_c.derivatives, X_cell)
    detJ = np.abs(np.linalg.det(J))  # (C, Q)
    w_det = detJ * q.weights[None, :]  # (C, Q)

    n_cells = coord_dm.shape[0]
    n_q = q.num_points
    pts_flat = x_phys.reshape(n_cells * n_q, gdim)

    if block_size == 1:
        u_cell = u_num[dofmap]  # (C, n_d)
        uh_q = np.einsum("qi,ci->cq", tab_p.values, u_cell)
        ue_q = u_exact_fn(pts_flat).reshape(n_cells, n_q)
        l2_sq = float(np.sum(w_det * (uh_q - ue_q) ** 2))

        h1_semi: float | None = None
        if grad_exact_fn is not None:
            K = np.linalg.inv(J)  # (C, Q, tdim, gdim) -> K[c,q,s,r] = dxi_s / dx_r
            grad_ref = np.einsum("sqi,ci->cqs", tab_p.derivatives, u_cell)
            grad_uh = np.einsum("cqsr,cqs->cqr", K, grad_ref)
            grad_ue = grad_exact_fn(pts_flat).reshape(n_cells, n_q, gdim)
            h1_semi = float(np.sqrt(np.sum(w_det * np.sum((grad_uh - grad_ue) ** 2, axis=-1))))
        return float(np.sqrt(l2_sq)), h1_semi

    # Vector field: u_num has shape (n_nodes * bs,)
    u_nodal = u_num.reshape(-1, block_size)
    u_cell = u_nodal[dofmap]  # (C, n_d, bs)
    uh_q = np.einsum("qi,cib->cqb", tab_p.values, u_cell)
    ue_q = u_exact_fn(pts_flat).reshape(n_cells, n_q, block_size)
    l2_sq = float(np.sum(w_det * np.sum((uh_q - ue_q) ** 2, axis=-1)))

    h1_semi = None
    if grad_exact_fn is not None:
        K = np.linalg.inv(J)
        grad_ref = np.einsum("sqi,cib->cqbs", tab_p.derivatives, u_cell)
        grad_uh = np.einsum("cqsr,cqbs->cqbr", K, grad_ref)
        grad_ue = grad_exact_fn(pts_flat).reshape(n_cells, n_q, block_size, gdim)
        h1_semi = float(np.sqrt(np.sum(w_det * np.sum((grad_uh - grad_ue) ** 2, axis=(-1, -2)))))
    return float(np.sqrt(l2_sq)), h1_semi


def compute_divergence_l2(
    coords: npt.NDArray[np.float64],
    coord_dm: npt.NDArray[np.int32],
    dofmap: npt.NDArray[np.int32],
    el_p: Any,
    u_num: npt.NDArray[np.float64],
    *,
    quad_degree: int | None = None,
) -> float:
    """Compute ||div(u_h)||_{L2} for a 2D/3D vector field."""
    be_p = el_p.basix_element
    ct = be_p.cell_type
    gdim = coords.shape[1]
    q_deg = quad_degree if quad_degree is not None else max(2 * be_p.degree + 2, 4)
    q = build_quadrature_rule(ct, q_deg)
    el_c = basix.ufl.element("Lagrange", ct.name, 1)
    tab_p = tabulate_element(el_p, q, extract_tp=False)
    tab_c = tabulate_element(el_c, q, extract_tp=False)

    X_cell = coords[coord_dm]
    J = np.einsum("sqa,car->cqrs", tab_c.derivatives, X_cell)
    detJ = np.abs(np.linalg.det(J))
    K = np.linalg.inv(J)
    w_det = detJ * q.weights[None, :]

    u_cell = u_num.reshape(-1, gdim)[dofmap]  # (C, n_d, gdim)
    grad_ref = np.einsum("sqi,cib->cqbs", tab_p.derivatives, u_cell)
    grad_phys = np.einsum("cqsr,cqbs->cqbr", K, grad_ref)
    div_uh = np.einsum("cqrr->cq", grad_phys)
    return float(np.sqrt(np.sum(w_det * div_uh * div_uh)))


_TRIG_OPS = {OpKind.SIN, OpKind.COS, OpKind.TAN}


def assert_zero_spills(*ops: MatrixFreeOperator | None) -> None:
    """Assert zero register spills across primary & facet stages.

    Note: NVIDIA libdevice FP64 ``sin``/``cos``/``tan`` internally allocates a fixed 40 B
    Payne-Hanek range-reduction stack frame (not a register spill). Any operator without
    trig ops must have strictly 0 B local memory; operators calling trig ops allow <= 40 B.
    """
    for op in ops:
        if op is None:
            continue
        for sub in (op, *op.extra_operators):
            has_trig = any(n.op in _TRIG_OPS for n in sub.ir.qpoint_graph.nodes)
            max_local = 40 if has_trig else 0
            assert sub.compiled.stats.local_size_bytes <= max_local, (
                f"Register spill detected in {sub.ir.name}: {sub.compiled.stats.summary()}"
            )


def convergence_rates(hs: list[float], errs: list[float]) -> list[float]:
    """Compute pairwise convergence orders log(e_i / e_{i+1}) / log(h_i / h_{i+1})."""
    return [
        float(np.log(errs[i] / errs[i + 1]) / np.log(hs[i] / hs[i + 1])) for i in range(len(hs) - 1)
    ]
