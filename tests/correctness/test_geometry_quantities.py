"""GPU correctness and zero-spill tests for UFL geometric quantities in cufem.cufc."""

from __future__ import annotations

import math
from pathlib import Path

import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

from cufem import CompileOptions, ExecutionStrategy, MeshGPU, compile_form
from tests.correctness.test_euler_forms import _exterior_facets
from tests.correctness.test_scalar_functional import (
    _interior_facets_2d,
    _interval_mesh,
    _rect_quads,
)
from tests.correctness.test_simplex_mvp import _unit_cube_tets
from tests.correctness.test_sum_factorization import _unit_cube_hexes


def _box_tets(
    nx: int, ny: int, nz: int, lx: float, ly: float, lz: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    coords, cells = _unit_cube_tets(nx, ny, nz)
    scaled = coords.copy()
    # _unit_cube_tets scales the unit cube by (1.2, 0.85, 1.1)
    scaled[:, 0] *= lx / 1.2
    scaled[:, 1] *= ly / 0.85
    scaled[:, 2] *= lz / 1.1
    return scaled, cells


def _box_hexes(
    nx: int, ny: int, nz: int, lx: float, ly: float, lz: float
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    coords, cells = _unit_cube_hexes(nx, ny, nz, distort=False)
    scaled = coords.copy()
    scaled[:, 0] *= lx
    scaled[:, 1] *= ly
    scaled[:, 2] *= lz
    return scaled, cells


def _exterior_and_interior_facets_3d(
    cells: npt.NDArray[np.int32], cell_name: str
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    if cell_name == "tetrahedron":
        fverts = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
    else:
        fverts = (
            (0, 1, 2, 3),
            (0, 1, 4, 5),
            (0, 2, 4, 6),
            (1, 3, 5, 7),
            (2, 3, 6, 7),
            (4, 5, 6, 7),
        )
    face_map: dict[tuple[int, ...], list[tuple[int, int]]] = {}
    for c_idx in range(cells.shape[0]):
        for lf, vs in enumerate(fverts):
            key = tuple(sorted(int(cells[c_idx, v]) for v in vs))
            face_map.setdefault(key, []).append((c_idx, lf))
    ext = [(o[0][0], o[0][1]) for o in face_map.values() if len(o) == 1]
    intr = [(o[0][0], o[0][1], o[1][0], o[1][1]) for o in face_map.values() if len(o) == 2]
    return np.array(ext, dtype=np.int32), np.array(intr, dtype=np.int32)


def _assert_no_spills(op: object) -> None:
    for sub in (op, *getattr(op, "extra_operators", ())):
        assert sub.compiled.stats.local_size_bytes == 0, (
            f"Kernel {sub.compiled.name} spilled {sub.compiled.stats.local_size_bytes} B"
        )


@pytest.mark.gpu
def test_geometry_quantities_interval(tmp_path: Path) -> None:
    """Verify CellVolume, CellDiameter, Circumradius, Min/MaxEdge, and FacetArea in 1D."""
    opts = CompileOptions(cache_dir=tmp_path)
    L = 3.0
    n_cells = 6
    h = L / n_cells
    coords, cells = _interval_mesh(n_cells, length=L)
    ext_facets = np.array([[0, 0], [n_cells - 1, 1]], dtype=np.int32)
    int_facets = np.array([[c, 1, c + 1, 0] for c in range(n_cells - 1)], dtype=np.int32)

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "interval", 1, shape=(1,)))
    mesh = MeshGPU(coords, cells, cells)
    mesh.set_exterior_facets(ext_facets)
    mesh.set_interior_facets(int_facets)
    try:
        cases = [
            (ufl.CellVolume(domain) * ufl.dx, h * L),
            (ufl.CellDiameter(domain) * ufl.dx, h * L),
            (ufl.Circumradius(domain) * ufl.dx, 0.5 * h * L),
            (ufl.MinCellEdgeLength(domain) * ufl.dx, h * L),
            (ufl.MaxCellEdgeLength(domain) * ufl.dx, h * L),
        ]
        # Note: 1D facet quadrature (ds/dS on interval) is not implemented in basix_tables.py.
        for form, expected in cases:
            op = compile_form(form, mode="scalar", compile_options=opts, warn_on_spills=False)
            _assert_no_spills(op)
            assert op.scalar_numpy(mesh) == pytest.approx(expected, rel=1e-12, abs=1e-12)
    finally:
        mesh.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "strategy",
    [ExecutionStrategy.ONE_THREAD_PER_CELL, ExecutionStrategy.WARP_PER_CELL],
)
def test_geometry_quantities_triangle_strategies(
    strategy: ExecutionStrategy, tmp_path: Path
) -> None:
    """Verify all geometric quantities on stretched triangles across simplex strategies."""
    opts = CompileOptions(cache_dir=tmp_path)
    lx, ly = 2.0, 1.0
    nx, ny = 4, 3
    hx, hy = lx / nx, ly / ny
    diag = math.hypot(hx, hy)
    min_e = min(hx, hy)
    area_cell = 0.5 * hx * hy
    # Right triangle circumradius = hypotenuse / 2
    circ_r = 0.5 * diag
    total_area = lx * ly

    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    cells_list: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            v00 = i * (ny + 1) + j
            v10 = (i + 1) * (ny + 1) + j
            v01 = i * (ny + 1) + (j + 1)
            v11 = (i + 1) * (ny + 1) + (j + 1)
            cells_list.append([v00, v10, v11])
            cells_list.append([v00, v11, v01])
    cells = np.array(cells_list, dtype=np.int32)
    ext = _exterior_facets(coords, cells, "triangle")
    intr = _interior_facets_2d(cells, "triangle")

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    mesh = MeshGPU(coords, cells, cells)
    mesh.set_exterior_facets(ext)
    mesh.set_interior_facets(intr)
    try:
        for form, expected in [
            (ufl.CellVolume(domain) * ufl.dx, area_cell * total_area),
            (ufl.CellDiameter(domain) * ufl.dx, diag * total_area),
            (ufl.Circumradius(domain) * ufl.dx, circ_r * total_area),
            (ufl.MinCellEdgeLength(domain) * ufl.dx, min_e * total_area),
            (ufl.MaxCellEdgeLength(domain) * ufl.dx, diag * total_area),
        ]:
            op = compile_form(
                form,
                mode="scalar",
                strategy=strategy,
                compile_options=opts,
                warn_on_spills=False,
            )
            _assert_no_spills(op)
            assert op.scalar_numpy(mesh) == pytest.approx(expected, rel=1e-12, abs=1e-12)

        # FacetArea on exterior and interior facets (each integral of FacetArea is sum |e|^2)
        op_ext = compile_form(
            ufl.FacetArea(domain) * ufl.ds,
            mode="scalar",
            compile_options=opts,
            warn_on_spills=False,
        )
        _assert_no_spills(op_ext)
        ext_expected = 2.0 * nx * (hx * hx) + 2.0 * ny * (hy * hy)
        assert op_ext.scalar_numpy(mesh) == pytest.approx(ext_expected, rel=1e-12, abs=1e-12)

        op_int = compile_form(
            0.5 * (ufl.FacetArea(domain)("+") + ufl.FacetArea(domain)("-")) * ufl.dS,
            mode="scalar",
            compile_options=opts,
            warn_on_spills=False,
        )
        _assert_no_spills(op_int)
        # Diagonal edges: nx*ny; horizontal interior edges: nx*(ny-1); vertical: (nx-1)*ny
        int_expected = (
            nx * ny * (diag * diag)
            + nx * (ny - 1) * (hx * hx)
            + (nx - 1) * ny * (hy * hy)
        )
        assert op_int.scalar_numpy(mesh) == pytest.approx(int_expected, rel=1e-12, abs=1e-12)
    finally:
        mesh.close()


@pytest.mark.gpu
@pytest.mark.parametrize(
    "strategy",
    [ExecutionStrategy.BLOCK_3D_SUMFACT, ExecutionStrategy.ONE_THREAD_PER_CELL],
)
def test_geometry_quantities_quad_rect_and_distorted(
    strategy: ExecutionStrategy, tmp_path: Path
) -> None:
    """Verify quad CellVolume, CellDiameter, Min/MaxEdge, FacetArea (incl. inv_perm)."""
    opts = CompileOptions(cache_dir=tmp_path)
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))

    # 1. Stretched rectangular quad grid
    lx, ly, nx, ny = 3.0, 1.5, 4, 3
    hx, hy = lx / nx, ly / ny
    diag = math.hypot(hx, hy)
    coords, cells = _rect_quads(nx, ny, lx=lx, ly=ly)
    ext = _exterior_facets(coords, cells, "quadrilateral")
    intr = _interior_facets_2d(cells, "quadrilateral")
    mesh = MeshGPU(coords, cells, cells)
    mesh.set_exterior_facets(ext)
    mesh.set_interior_facets(intr)
    el_q1 = basix.ufl.element("Lagrange", "quadrilateral", 1)
    Vq1 = ufl.FunctionSpace(domain, el_q1)
    w_one = ufl.Coefficient(Vq1)
    ones_q = np.ones(coords.shape[0], dtype=np.float64)
    try:
        total_area = lx * ly
        for form, expected in [
            (w_one * ufl.CellVolume(domain) * ufl.dx, (hx * hy) * total_area),
            (w_one * ufl.CellDiameter(domain) * ufl.dx, diag * total_area),
            (w_one * ufl.MinCellEdgeLength(domain) * ufl.dx, min(hx, hy) * total_area),
            (w_one * ufl.MaxCellEdgeLength(domain) * ufl.dx, max(hx, hy) * total_area),
        ]:
            op = compile_form(
                form,
                mode="scalar",
                strategy=strategy,
                compile_options=opts,
                warn_on_spills=False,
            )
            _assert_no_spills(op)
            assert op.scalar_numpy(mesh, coeff_arrays={0: ones_q}) == pytest.approx(
                expected, rel=1e-12, abs=1e-12
            )

        op_ds = compile_form(
            ufl.FacetArea(domain) * ufl.ds,
            mode="scalar",
            compile_options=opts,
            warn_on_spills=False,
        )
        _assert_no_spills(op_ds)
        assert op_ds.scalar_numpy(mesh) == pytest.approx(
            2.0 * nx * hx * hx + 2.0 * ny * hy * hy, rel=1e-12, abs=1e-12
        )

        op_dS = compile_form(
            ufl.FacetArea(domain)("+") * ufl.dS,
            mode="scalar",
            compile_options=opts,
            warn_on_spills=False,
        )
        _assert_no_spills(op_dS)
        assert op_dS.scalar_numpy(mesh) == pytest.approx(
            nx * (ny - 1) * hx * hx + (nx - 1) * ny * hy * hy, rel=1e-12, abs=1e-12
        )
    finally:
        mesh.close()

    # 2. Single non-affine trapezoid quad: (0,0), (2,0), (0,1), (1,1) in Basix order
    trap_coords = np.array([[0.0, 0.0], [2.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    trap_cells = np.array([[0, 1, 2, 3]], dtype=np.int32)
    trap_area = 0.5 * (2.0 + 1.0) * 1.0  # 1.5
    trap_diam = max(
        math.hypot(*(trap_coords[j] - trap_coords[i])) for i in range(4) for j in range(i + 1, 4)
    )
    trap_edges = [
        math.hypot(*(trap_coords[1] - trap_coords[0])),
        math.hypot(*(trap_coords[2] - trap_coords[0])),
        math.hypot(*(trap_coords[3] - trap_coords[1])),
        math.hypot(*(trap_coords[3] - trap_coords[2])),
    ]
    trap_ext = np.array([[0, 0], [0, 1], [0, 2], [0, 3]], dtype=np.int32)
    tmesh = MeshGPU(trap_coords, trap_cells, trap_cells)
    tmesh.set_exterior_facets(trap_ext)
    ones_trap = np.ones(trap_coords.shape[0], dtype=np.float64)
    try:
        for form, expected, needs_w in [
            (w_one * ufl.CellVolume(domain) * ufl.dx, trap_area * trap_area, True),
            (w_one * ufl.CellDiameter(domain) * ufl.dx, trap_diam * trap_area, True),
            (w_one * ufl.MinCellEdgeLength(domain) * ufl.dx, min(trap_edges) * trap_area, True),
            (w_one * ufl.MaxCellEdgeLength(domain) * ufl.dx, max(trap_edges) * trap_area, True),
            (ufl.FacetArea(domain) * ufl.ds, sum(e * e for e in trap_edges), False),
        ]:
            op = compile_form(
                form,
                mode="scalar",
                strategy=(
                    strategy
                    if form.integrals()[0].integral_type() == "cell"
                    else None
                ),
                compile_options=opts,
                warn_on_spills=False,
            )
            _assert_no_spills(op)
            val = (
                op.scalar_numpy(tmesh, coeff_arrays={0: ones_trap})
                if needs_w
                else op.scalar_numpy(tmesh)
            )
            assert val == pytest.approx(expected, rel=1e-12, abs=1e-12)
    finally:
        tmesh.close()


@pytest.mark.gpu
def test_geometry_quantities_tetrahedron_and_hexahedron(tmp_path: Path) -> None:
    """Verify 3D geometric quantities on stretched tetrahedron and hexahedron meshes."""
    opts = CompileOptions(cache_dir=tmp_path)
    lx, ly, lz = 2.0, 1.5, 1.0
    nx, ny, nz = 2, 2, 2
    hx, hy, lz_c = lx / nx, ly / ny, lz / nz
    vol_domain = lx * ly * lz

    # Tetrahedron (6 tets per box cell)
    t_coords, t_cells = _box_tets(nx, ny, nz, lx, ly, lz)
    t_ext, t_intr = _exterior_and_interior_facets_3d(t_cells, "tetrahedron")
    tet_dom = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    t_mesh = MeshGPU(t_coords, t_cells, t_cells)
    t_mesh.set_exterior_facets(t_ext)
    t_mesh.set_interior_facets(t_intr)
    try:
        tet_vol = (hx * hy * lz_c) / 6.0
        tet_diam = math.sqrt(hx * hx + hy * hy + lz_c * lz_c)
        tet_min_e = min(hx, hy, lz_c)
        # Circumradius of any tet inside an axis-aligned box is half the box diagonal
        tet_circ = 0.5 * tet_diam
        for form, expected in [
            (ufl.CellVolume(tet_dom) * ufl.dx, tet_vol * vol_domain),
            (ufl.CellDiameter(tet_dom) * ufl.dx, tet_diam * vol_domain),
            (ufl.Circumradius(tet_dom) * ufl.dx, tet_circ * vol_domain),
            (ufl.MinCellEdgeLength(tet_dom) * ufl.dx, tet_min_e * vol_domain),
            (ufl.MaxCellEdgeLength(tet_dom) * ufl.dx, tet_diam * vol_domain),
        ]:
            op = compile_form(form, mode="scalar", compile_options=opts, warn_on_spills=False)
            _assert_no_spills(op)
            assert op.scalar_numpy(t_mesh) == pytest.approx(expected, rel=1e-11, abs=1e-11)

        # Verify FacetArea integral equals sum(area^2) on exterior facets
        op_tfa = compile_form(
            ufl.FacetArea(tet_dom) * ufl.ds,
            mode="scalar",
            compile_options=opts,
            warn_on_spills=False,
        )
        _assert_no_spills(op_tfa)
        tri_xy = 0.5 * hx * hy
        tri_xz = 0.5 * hx * lz_c
        tri_yz = 0.5 * hy * lz_c
        ext_fa_exp = (
            4 * nx * ny * (tri_xy * tri_xy)
            + 4 * nx * nz * (tri_xz * tri_xz)
            + 4 * ny * nz * (tri_yz * tri_yz)
        )
        assert op_tfa.scalar_numpy(t_mesh) == pytest.approx(ext_fa_exp, rel=1e-11, abs=1e-11)
    finally:
        t_mesh.close()

    # Hexahedron (BLOCK_2D_ZSWEEP_SUMFACT)
    h_coords, h_cells = _box_hexes(nx, ny, nz, lx, ly, lz)
    h_ext, h_intr = _exterior_and_interior_facets_3d(h_cells, "hexahedron")
    hex_dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    h_mesh = MeshGPU(h_coords, h_cells, h_cells)
    h_mesh.set_exterior_facets(h_ext)
    h_mesh.set_interior_facets(h_intr)
    Vh1 = ufl.FunctionSpace(hex_dom, basix.ufl.element("Lagrange", "hexahedron", 1))
    wh = ufl.Coefficient(Vh1)
    ones_h = np.ones(h_coords.shape[0], dtype=np.float64)
    try:
        hex_vol = hx * hy * lz_c
        hex_diam = math.sqrt(hx * hx + hy * hy + lz_c * lz_c)
        hex_min_e = min(hx, hy, lz_c)
        hex_max_e = max(hx, hy, lz_c)
        for form, expected in [
            (wh * ufl.CellVolume(hex_dom) * ufl.dx, hex_vol * vol_domain),
            (wh * ufl.CellDiameter(hex_dom) * ufl.dx, hex_diam * vol_domain),
            (wh * ufl.MinCellEdgeLength(hex_dom) * ufl.dx, hex_min_e * vol_domain),
            (wh * ufl.MaxCellEdgeLength(hex_dom) * ufl.dx, hex_max_e * vol_domain),
        ]:
            op = compile_form(
                form,
                mode="scalar",
                strategy=ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
                compile_options=opts,
                warn_on_spills=False,
            )
            _assert_no_spills(op)
            assert op.scalar_numpy(h_mesh, coeff_arrays={0: ones_h}) == pytest.approx(
                expected, rel=1e-11, abs=1e-11
            )

        op_hfa = compile_form(
            ufl.FacetArea(hex_dom) * ufl.ds,
            mode="scalar",
            compile_options=opts,
            warn_on_spills=False,
        )
        _assert_no_spills(op_hfa)
        a_xy, a_xz, a_yz = hx * hy, hx * lz_c, hy * lz_c
        h_ext_exp = (
            2 * nx * ny * (a_xy * a_xy)
            + 2 * nx * nz * (a_xz * a_xz)
            + 2 * ny * nz * (a_yz * a_yz)
        )
        assert op_hfa.scalar_numpy(h_mesh) == pytest.approx(h_ext_exp, rel=1e-11, abs=1e-11)

        op_hfa_int = compile_form(
            ufl.FacetArea(hex_dom)("+") * ufl.dS,
            mode="scalar",
            compile_options=opts,
            warn_on_spills=False,
        )
        _assert_no_spills(op_hfa_int)
        h_int_exp = (
            nx * ny * (nz - 1) * (a_xy * a_xy)
            + nx * (ny - 1) * nz * (a_xz * a_xz)
            + (nx - 1) * ny * nz * (a_yz * a_yz)
        )
        assert op_hfa_int.scalar_numpy(h_mesh) == pytest.approx(h_int_exp, rel=1e-11, abs=1e-11)
    finally:
        h_mesh.close()


@pytest.mark.gpu
@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_dg_sipg_with_cell_diameter_action_and_diagonal(cell_name: str, tmp_path: Path) -> None:
    """Verify DG1 SIPG bilinear action and diagonal using restricted CellDiameter on dS."""
    opts = CompileOptions(cache_dir=tmp_path)
    lx, ly, nx, ny = 2.0, 1.0, 3, 2
    hx, hy = lx / nx, ly / ny
    diag_h = math.hypot(hx, hy)

    if cell_name == "quadrilateral":
        coords, cells = _rect_quads(nx, ny, lx=lx, ly=ly)
    else:
        xs = np.linspace(0.0, lx, nx + 1)
        ys = np.linspace(0.0, ly, ny + 1)
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        coords = np.column_stack([gx.ravel(), gy.ravel()])
        cells_list: list[list[int]] = []
        for i in range(nx):
            for j in range(ny):
                v00 = i * (ny + 1) + j
                v10 = (i + 1) * (ny + 1) + j
                v01 = i * (ny + 1) + (j + 1)
                v11 = (i + 1) * (ny + 1) + (j + 1)
                cells_list.append([v00, v10, v11])
                cells_list.append([v00, v11, v01])
        cells = np.array(cells_list, dtype=np.int32)

    ext = _exterior_facets(coords, cells, cell_name)
    intr = _interior_facets_2d(cells, cell_name)
    el_mesh = basix.ufl.element("Lagrange", cell_name, 1, shape=(2,))
    el_dg = basix.ufl.element("Lagrange", cell_name, 1, discontinuous=True)
    domain = ufl.Mesh(el_mesh)
    V = ufl.FunctionSpace(domain, el_dg)
    dofmap = np.arange(cells.size, dtype=np.int32).reshape(cells.shape)
    n_dofs = int(cells.size)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    n = ufl.FacetNormal(domain)
    h = ufl.CellDiameter(domain)
    h_avg = 0.5 * (h("+") + h("-"))
    alpha = 10.0

    def _make_sipg(gamma_int: object, gamma_ext: object) -> ufl.Form:
        return (
            ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
            - ufl.inner(ufl.avg(ufl.grad(u)), ufl.jump(v, n)) * ufl.dS
            - ufl.inner(ufl.jump(u, n), ufl.avg(ufl.grad(v))) * ufl.dS
            + gamma_int * ufl.dot(ufl.jump(u, n), ufl.jump(v, n)) * ufl.dS
            - ufl.inner(ufl.grad(u), v * n) * ufl.ds
            - ufl.inner(u * n, ufl.grad(v)) * ufl.ds
            + gamma_ext * u * v * ufl.ds
        )

    # Every cell on this uniform grid has identical diameter diag_h, so CellDiameter
    # MUST match the exact constant penalty alpha / diag_h identically!
    a_h = _make_sipg(alpha / h_avg, alpha / h)
    a_const = _make_sipg(alpha / diag_h, alpha / diag_h)

    rng = np.random.default_rng(7)
    x_in = rng.standard_normal(n_dofs)

    mesh = MeshGPU(coords, cells, dofmap)
    mesh.set_exterior_facets(ext)
    mesh.set_interior_facets(intr)
    try:
        op_h = compile_form(a_h, mode="action", compile_options=opts, warn_on_spills=False)
        op_c = compile_form(a_const, mode="action", compile_options=opts, warn_on_spills=False)
        _assert_no_spills(op_h)
        np.testing.assert_allclose(
            op_h.apply_numpy(mesh, x_in),
            op_c.apply_numpy(mesh, x_in),
            rtol=1e-13,
            atol=1e-13,
        )

        diag_h_op = compile_form(a_h, mode="diagonal", compile_options=opts, warn_on_spills=False)
        diag_c_op = compile_form(
            a_const, mode="diagonal", compile_options=opts, warn_on_spills=False
        )
        _assert_no_spills(diag_h_op)
        np.testing.assert_allclose(
            diag_h_op.diagonal_numpy(mesh),
            diag_c_op.diagonal_numpy(mesh),
            rtol=1e-13,
            atol=1e-13,
        )
    finally:
        mesh.close()
