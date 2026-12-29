"""Comprehensive GPU correctness tests for rank-0 UFL scalar functionals (mode='scalar')."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

from cufem import (
    CompileOptions,
    ExecutionStrategy,
    MeshGPU,
    autotune_form,
    benchmark_operator,
    compile_form,
)
from cufem.cufc.jit.nvrtc_backend import from_device, to_device
from tests.correctness.test_euler_forms import _exterior_facets
from tests.correctness.test_simplex_mvp import (
    _unit_cube_tets,
    _unit_square_quads,
    _unit_square_triangles,
)
from tests.correctness.test_sum_factorization import _build_element_dofmap, _unit_cube_hexes


def _interval_mesh(
    n_cells: int, length: float = 2.5
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    xs = np.linspace(0.0, length, n_cells + 1, dtype=np.float64)
    coords = xs[:, None]
    cells = np.column_stack([np.arange(n_cells), np.arange(1, n_cells + 1)]).astype(np.int32)
    return coords, cells


def _rect_quads(
    nx: int, ny: int, lx: float = 1.0, ly: float = 1.0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            v00 = i * (ny + 1) + j
            v10 = (i + 1) * (ny + 1) + j
            v01 = i * (ny + 1) + (j + 1)
            v11 = (i + 1) * (ny + 1) + (j + 1)
            cells.append([v00, v10, v01, v11])
    return coords, np.array(cells, dtype=np.int32)


def _interior_facets_2d(cells: np.ndarray, cell_name: str) -> np.ndarray:
    """Return all interior facets ``(c_p, lf_p, c_m, lf_m)`` of a 2D mesh."""
    if cell_name == "triangle":
        fverts = ((1, 2), (0, 2), (0, 1))
    else:
        fverts = ((0, 1), (0, 2), (1, 3), (2, 3))

    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c_idx in range(cells.shape[0]):
        for f_id, (v0, v1) in enumerate(fverts):
            a, b = int(cells[c_idx, v0]), int(cells[c_idx, v1])
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((c_idx, f_id))

    interior = [
        (owners[0][0], owners[0][1], owners[1][0], owners[1][1])
        for owners in edge_map.values()
        if len(owners) == 2
    ]
    return np.array(interior, dtype=np.int32)


def test_scalar_mode_validation() -> None:
    """Validate rank checks and helpful error messages for mode='scalar'."""
    el_mesh = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "triangle", 1)
    domain = ufl.Mesh(el_mesh)
    V = ufl.FunctionSpace(domain, el_u)
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    w = ufl.Coefficient(V)
    opts = CompileOptions()

    # Rank-0 passed to mode="action" should hint mode="scalar"
    with pytest.raises(ValueError, match="mode='scalar'"):
        compile_form(w * ufl.dx, mode="action", compile_options=opts)

    # Rank-1 / Rank-2 passed to mode="scalar" should raise ValueError
    with pytest.raises(ValueError, match="rank-0"):
        compile_form(v * ufl.dx, mode="scalar", compile_options=opts)
    with pytest.raises(ValueError, match="rank-0"):
        compile_form(u * v * ufl.dx, mode="scalar", compile_options=opts)

    # scalar_numpy on a non-scalar operator should raise ValueError
    op_res = compile_form(v * ufl.dx, mode="residual", compile_options=opts)
    coords, cells = _unit_square_triangles(2, 2)
    mesh = MeshGPU(coords, cells, cells)
    try:
        with pytest.raises(ValueError, match="mode='scalar'"):
            op_res.scalar_numpy(mesh)
    finally:
        mesh.close()


@pytest.mark.parametrize("n_cells", [1, 7, 31, 33, 127, 129])
def test_scalar_1d_interval_and_non_multiple_of_32_counts(
    n_cells: int) -> None:
    """Zero-coeff 1D length and coordinate integrals across edge-case cell counts."""
    L = 2.5
    coords, cells = _interval_mesh(n_cells, length=L)
    el_mesh = basix.ufl.element("Lagrange", "interval", 1, shape=(1,))
    domain = ufl.Mesh(el_mesh)
    x = ufl.SpatialCoordinate(domain)

    dx_q = ufl.dx(domain=domain, metadata={"quadrature_degree": 4})
    form_len = ufl.as_ufl(1.0) * dx_q
    form_x2 = (x[0] ** 2) * dx_q

    opts = CompileOptions()
    op_len = compile_form(form_len, mode="scalar", compile_options=opts)
    op_x2 = compile_form(form_x2, mode="scalar", compile_options=opts)

    assert op_len.compiled.stats.local_size_bytes == 0
    assert op_x2.compiled.stats.local_size_bytes == 0

    mesh = MeshGPU(coords, cells, cells)
    try:
        val_len = op_len.scalar_numpy(mesh)
        val_x2 = op_x2.scalar_numpy(mesh)
        assert val_len == pytest.approx(L, rel=1e-13)
        assert val_x2 == pytest.approx(L**3 / 3.0, rel=1e-13)
    finally:
        mesh.close()


@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral", "tetrahedron", "hexahedron"])
def test_scalar_geometry_volume_and_spatial_coordinate(cell_name: str) -> None:
    """Zero-coefficient domain measure and spatial-coordinate integrals in 2D and 3D."""
    if cell_name == "triangle":
        coords, cells = _unit_square_triangles(5, 4)
        gdim = 2
        # Triangles come from linear transform of [0,1]^2: x'=1.3x+0.15y, y'=0.05x'+0.9y
        # det(diag/shear) = 1.3 * 0.9 = 1.17
        expected_vol = 1.17
    elif cell_name == "quadrilateral":
        coords, cells = _unit_square_quads(5, 4)
        gdim = 2
        # Non-affine boundary distortion only on y=1 edge (0.06*sin(pi*x)*1):
        # exact area = 1 + int_0^1 0.06*sin(pi*x) dx = 1 + 0.12/pi
        expected_vol = 1.0 + 0.12 / np.pi
    elif cell_name == "tetrahedron":
        coords, cells = _unit_cube_tets(3, 3, 2)
        gdim = 3
        expected_vol = 1.2 * 0.85 * 1.1
    else:
        coords, cells = _unit_cube_hexes(3, 3, 2, distort=False)
        gdim = 3
        expected_vol = 1.0

    el_mesh = basix.ufl.element("Lagrange", cell_name, 1, shape=(gdim,))
    domain = ufl.Mesh(el_mesh)
    x = ufl.SpatialCoordinate(domain)
    dx_q = ufl.dx(domain=domain, metadata={"quadrature_degree": 4})

    form_vol = ufl.as_ufl(1.0) * dx_q
    form_coord = sum(x[d] for d in range(gdim)) * dx_q

    opts = CompileOptions()
    op_vol = compile_form(form_vol, mode="scalar", compile_options=opts)
    op_coord = compile_form(form_coord, mode="scalar", compile_options=opts)
    assert op_vol.compiled.stats.local_size_bytes == 0
    assert op_coord.compiled.stats.local_size_bytes == 0

    mesh = MeshGPU(coords, cells, cells)
    try:
        vol = op_vol.scalar_numpy(mesh)
        if cell_name == "quadrilateral":
            # Piecewise bilinear boundary approximates sin(pi*x) to O(h^2); compare to shoelace
            # boundary integral on the exact discrete polygon!
            top_x = coords[(np.arange(6)) * 5 + 4, 0]
            top_y = coords[(np.arange(6)) * 5 + 4, 1]
            exact_discrete_vol = float(np.trapezoid(top_y, top_x))
            assert vol == pytest.approx(exact_discrete_vol, rel=1e-12)
        else:
            assert vol == pytest.approx(expected_vol, rel=1e-12)

        if cell_name == "hexahedron":
            # int_{[0,1]^3} (x + y + z) dx = 3 * 0.5 = 1.5
            assert op_coord.scalar_numpy(mesh) == pytest.approx(1.5, rel=1e-13)
    finally:
        mesh.close()


@pytest.mark.parametrize(
    "strategy",
    [
        ExecutionStrategy.ONE_THREAD_PER_CELL,
        ExecutionStrategy.WARP_PER_CELL,
        ExecutionStrategy.BLOCK_PER_CELL_SIMPLEX,
    ],
)
@pytest.mark.parametrize("scalar_type", ["float64", "float32"])
def test_scalar_simplex_all_strategies_and_precisions(
    strategy: ExecutionStrategy,
    scalar_type: Literal["float32", "float64"],
) -> None:
    """Verify H1 energy + constants + mixed DG0*P2 across all 3 simplex strategies & precisions."""
    coords, cells = _rect_quads(5, 3, lx=2.0, ly=1.5)
    # Split each quad into 2 triangles (30 cells, not a multiple of 32)
    tri_cells = np.empty((cells.shape[0] * 2, 3), dtype=np.int32)
    tri_cells[0::2] = cells[:, [0, 1, 3]]
    tri_cells[1::2] = cells[:, [0, 3, 2]]

    el_mesh = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "triangle", 2)
    el_k = basix.ufl.element("DG", "triangle", 0)
    domain = ufl.Mesh(el_mesh)
    V_u = ufl.FunctionSpace(domain, el_u)
    V_k = ufl.FunctionSpace(domain, el_k)

    u = ufl.Coefficient(V_u)
    kappa = ufl.Coefficient(V_k)
    alpha = ufl.Constant(domain)
    dx_q = ufl.dx(metadata={"quadrature_degree": 4})

    # u(x, y) = 1 + 2x - 3y + x^2 - xy + 0.5 y^2 (exact in P2!)
    # grad u = (2 + 2x - y, -3 - x + y)
    form = (kappa * ufl.inner(ufl.grad(u), ufl.grad(u)) + alpha * u * u) * dx_q

    opts = CompileOptions()
    op = compile_form(
        form,
        mode="scalar",
        scalar_type=scalar_type,
        strategy=strategy,
        compile_options=opts,
    )
    assert op.compiled.stats.local_size_bytes == 0

    dofmap_u, dof_coords_u = _build_element_dofmap(coords, tri_cells, el_u.basix_element)
    dofmap_k = np.arange(tri_cells.shape[0], dtype=np.int32)[:, None]

    xs, ys = dof_coords_u[:, 0], dof_coords_u[:, 1]
    u_arr = 1.0 + 2.0 * xs - 3.0 * ys + xs**2 - xs * ys + 0.5 * ys**2
    k_val = 2.25
    k_arr = np.full(tri_cells.shape[0], k_val, dtype=np.float64)
    alpha_val = 0.75

    # Exact analytical integral over [0, 2] x [0, 1.5] via high-order Gauss-Legendre on the box
    gx, wx = np.polynomial.legendre.leggauss(8)
    px = 1.0 * (gx + 1.0)
    wpx = 1.0 * wx
    py = 0.75 * (gx + 1.0)
    wpy = 0.75 * wx
    XX, YY = np.meshgrid(px, py, indexing="ij")
    WW = np.outer(wpx, wpy)
    uu = 1.0 + 2.0 * XX - 3.0 * YY + XX**2 - XX * YY + 0.5 * YY**2
    dux = 2.0 + 2.0 * XX - YY
    duy = -3.0 - XX + YY
    expected = float(np.sum(WW * (k_val * (dux**2 + duy**2) + alpha_val * uu**2)))

    mesh = MeshGPU(coords, tri_cells, dofmap_u, scalar_type=scalar_type)
    mesh.register_coeff_dofmap(0, dofmap_u)
    mesh.register_coeff_dofmap(1, dofmap_k)
    try:
        val = op.scalar_numpy(mesh, coeff_arrays={0: u_arr, 1: k_arr}, constants=[alpha_val])
        rtol = 1e-12 if scalar_type == "float64" else 1e-5
        assert val == pytest.approx(expected, rel=rtol)

        # Also check apply_numpy returns shape (1,)
        arr_out = op.apply_numpy(mesh, coeff_arrays={0: u_arr, 1: k_arr}, constants=[alpha_val])
        assert arr_out.shape == (1,)
        assert float(arr_out[0]) == pytest.approx(expected, rel=rtol)
    finally:
        mesh.close()


@pytest.mark.parametrize("degree", [1, 2, 3])
@pytest.mark.parametrize(
    "strategy",
    [
        ExecutionStrategy.ONE_THREAD_PER_CELL,
        ExecutionStrategy.WARP_PER_CELL,
        ExecutionStrategy.BLOCK_3D_SUMFACT,
    ],
)
def test_scalar_quad_sumfact_and_direct_strategies(
    degree: int,
    strategy: ExecutionStrategy,
) -> None:
    """Verify 2D quad scalar functionals (incl. non-multiple-of-32 block sizes in sum-fact)."""
    # 7 x 5 = 35 cells (non-multiple of block size and of 32)
    coords, cells = _rect_quads(7, 5, lx=1.5, ly=2.0)
    el_mesh = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "quadrilateral", degree, shape=(2,))
    domain = ufl.Mesh(el_mesh)
    V = ufl.FunctionSpace(domain, el_u)

    u = ufl.Coefficient(V)
    dx_q = ufl.dx(metadata={"quadrature_degree": 2 * degree})
    form = (ufl.inner(u, u) + ufl.inner(ufl.grad(u), ufl.grad(u))) * dx_q

    opts = CompileOptions()
    op = compile_form(form, mode="scalar", strategy=strategy, compile_options=opts)
    assert op.compiled.stats.local_size_bytes == 0

    dofmap, dof_coords = _build_element_dofmap(coords, cells, el_u.basix_element)
    xs, ys = dof_coords[:, 0], dof_coords[:, 1]
    u_vec = np.empty((dof_coords.shape[0], 2), dtype=np.float64)
    # Exact polynomial of degree <= `degree`
    u_vec[:, 0] = 0.5 + 1.2 * xs - 0.7 * ys + (0.3 * xs * ys if degree >= 1 else 0.0)
    u_vec[:, 1] = -0.4 + 0.8 * ys + (0.25 * xs**2 if degree >= 2 else 0.0)

    gx, wx = np.polynomial.legendre.leggauss(8)
    px, wpx = 0.75 * (gx + 1.0), 0.75 * wx
    py, wpy = 1.0 * (gx + 1.0), 1.0 * wx
    XX, YY = np.meshgrid(px, py, indexing="ij")
    WW = np.outer(wpx, wpy)
    u0 = 0.5 + 1.2 * XX - 0.7 * YY + 0.3 * XX * YY
    u1 = -0.4 + 0.8 * YY + (0.25 * XX**2 if degree >= 2 else 0.0)
    du0x = 1.2 + 0.3 * YY
    du0y = -0.7 + 0.3 * XX
    du1x = 0.5 * XX if degree >= 2 else np.zeros_like(XX)
    du1y = np.full_like(YY, 0.8)
    expected = float(np.sum(WW * (u0**2 + u1**2 + du0x**2 + du0y**2 + du1x**2 + du1y**2)))

    mesh = MeshGPU(coords, cells, dofmap, block_size=2)
    mesh.register_coeff_dofmap(0, dofmap)
    try:
        val = op.scalar_numpy(mesh, coeff_arrays={0: u_vec.ravel()})
        assert val == pytest.approx(expected, rel=1e-12)
    finally:
        mesh.close()


@pytest.mark.parametrize("degree", [1, 2])
@pytest.mark.parametrize(
    "strategy",
    [
        ExecutionStrategy.ONE_THREAD_PER_CELL,
        ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
    ],
)
def test_scalar_3d_hex_zsweep_and_direct(
    degree: int,
    strategy: ExecutionStrategy,
) -> None:
    """Verify 3D hexahedron scalar functionals on both z-sweep sum-fact and 1TPC."""
    coords, cells = _unit_cube_hexes(3, 2, 2, distort=False)
    el_mesh = basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,))
    el_u = basix.ufl.element("Lagrange", "hexahedron", degree)
    domain = ufl.Mesh(el_mesh)
    V = ufl.FunctionSpace(domain, el_u)

    u = ufl.Coefficient(V)
    dx_q = ufl.dx(metadata={"quadrature_degree": 2 * degree})
    form = (u * u + ufl.inner(ufl.grad(u), ufl.grad(u))) * dx_q

    opts = CompileOptions()
    op = compile_form(form, mode="scalar", strategy=strategy, compile_options=opts)
    assert op.compiled.stats.local_size_bytes == 0

    dofmap, dof_coords = _build_element_dofmap(coords, cells, el_u.basix_element)
    xs, ys, zs = dof_coords[:, 0], dof_coords[:, 1], dof_coords[:, 2]
    u_arr = 1.0 + 0.5 * xs - 0.7 * ys + 1.1 * zs + (0.4 * xs * zs if degree >= 1 else 0.0)
    if degree >= 2:
        u_arr = u_arr + 0.3 * ys**2

    gx, wx = np.polynomial.legendre.leggauss(6)
    p = 0.5 * (gx + 1.0)
    w = 0.5 * wx
    XX, YY, ZZ = np.meshgrid(p, p, p, indexing="ij")
    WW = np.einsum("i,j,k->ijk", w, w, w)
    uu = 1.0 + 0.5 * XX - 0.7 * YY + 1.1 * ZZ + 0.4 * XX * ZZ + (0.3 * YY**2 if degree >= 2 else 0)
    dux = 0.5 + 0.4 * ZZ
    duy = -0.7 + (0.6 * YY if degree >= 2 else 0.0)
    duz = 1.1 + 0.4 * XX
    expected = float(np.sum(WW * (uu**2 + dux**2 + duy**2 + duz**2)))

    mesh = MeshGPU(coords, cells, dofmap)
    mesh.register_coeff_dofmap(0, dofmap)
    try:
        val = op.scalar_numpy(mesh, coeff_arrays={0: u_arr})
        assert val == pytest.approx(expected, rel=1e-12)
    finally:
        mesh.close()


def test_scalar_ignores_mesh_bc_dofs() -> None:
    """MeshGPU with bc_dofs set must NOT zero boundary values during scalar integration."""
    coords, cells = _rect_quads(4, 4, lx=1.0, ly=1.0)
    el_mesh = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "quadrilateral", 1)
    domain = ufl.Mesh(el_mesh)
    V = ufl.FunctionSpace(domain, el_u)
    u = ufl.Coefficient(V)
    form = (u * u) * ufl.dx(metadata={"quadrature_degree": 2})

    opts = CompileOptions()
    op = compile_form(form, mode="scalar", compile_options=opts)

    bc_dofs = np.where(
        (coords[:, 0] < 1e-12)
        | (coords[:, 0] > 1.0 - 1e-12)
        | (coords[:, 1] < 1e-12)
        | (coords[:, 1] > 1.0 - 1e-12)
    )[0].astype(np.int32)
    assert bc_dofs.size > 0

    mesh = MeshGPU(coords, cells, cells, bc_dofs=bc_dofs)
    mesh.register_coeff_dofmap(0, cells)
    u_arr = np.full(coords.shape[0], 3.0, dtype=np.float64)
    try:
        # int_{[0,1]^2} 3^2 dx = 9.0 even though all boundary DOFs are in bc_dofs!
        assert op.scalar_numpy(mesh, coeff_arrays={0: u_arr}) == pytest.approx(9.0, rel=1e-13)

        # Also test via BoundOperator
        d_u = to_device(u_arr, device=mesh.device, stream=mesh.stream)
        d_y = mesh.device.allocate(8, stream=mesh.stream)
        try:
            bound = op.bind(mesh, coeff_buffers={0: d_u})
            bound.launch(mesh.stream, y_ptr=d_y)
            val = float(from_device(d_y, (1,), np.float64, stream=mesh.stream)[0])
            assert val == pytest.approx(9.0, rel=1e-13)
        finally:
            d_u.close()
            d_y.close()
    finally:
        mesh.close()


@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_scalar_facets_gauss_divergence_and_multi_integral(
    cell_name: str) -> None:
    """Verify ds (Gauss divergence theorem), dS (DG jump norm), and combined dx + ds + dS."""
    coords, q_cells = _rect_quads(5, 4, lx=2.0, ly=1.5)
    if cell_name == "triangle":
        cells = np.empty((q_cells.shape[0] * 2, 3), dtype=np.int32)
        cells[0::2] = q_cells[:, [0, 1, 3]]
        cells[1::2] = q_cells[:, [0, 3, 2]]
    else:
        cells = q_cells

    ext_facets = _exterior_facets(coords, cells, cell_name)
    int_facets = _interior_facets_2d(cells, cell_name)

    el_mesh = basix.ufl.element("Lagrange", cell_name, 1, shape=(2,))
    el_vec = basix.ufl.element("Lagrange", cell_name, 2, shape=(2,))
    el_dg = basix.ufl.element("DG", cell_name, 0)
    domain = ufl.Mesh(el_mesh)
    V_vec = ufl.FunctionSpace(domain, el_vec)
    V_dg = ufl.FunctionSpace(domain, el_dg)

    F = ufl.Coefficient(V_vec)
    q_dg = ufl.Coefficient(V_dg)
    n = ufl.FacetNormal(domain)

    dx_q = ufl.dx(domain=domain, metadata={"quadrature_degree": 4})
    ds_q = ufl.ds(domain=domain, metadata={"quadrature_degree": 4})
    dS_q = ufl.dS(domain=domain, metadata={"quadrature_degree": 4})

    # 1. Exterior perimeter: int_{dOmega} 1 ds = 2 * (2.0 + 1.5) = 7.0
    form_perim = ufl.as_ufl(1.0) * ds_q
    # 2. Gauss divergence theorem: int_Omega div(F) dx == int_{dOmega} dot(F, n) ds
    form_div = ufl.div(F) * dx_q
    form_flux = ufl.dot(F, n) * ds_q
    # 3. Interior facet jump: int_{Gamma_I} (q('+') - q('-'))^2 dS
    form_jump = (ufl.jump(q_dg) ** 2) * dS_q
    # 4. Combined multi-integral: dx + ds + dS
    form_combined = ufl.div(F) * dx_q + ufl.dot(F, n) * ds_q + (ufl.jump(q_dg) ** 2) * dS_q

    opts = CompileOptions()
    op_perim = compile_form(form_perim, mode="scalar", compile_options=opts)
    op_div = compile_form(form_div, mode="scalar", compile_options=opts)
    op_flux = compile_form(form_flux, mode="scalar", compile_options=opts)
    op_jump = compile_form(form_jump, mode="scalar", compile_options=opts)
    op_comb = compile_form(form_combined, mode="scalar", compile_options=opts)

    for op in (op_perim, op_div, op_flux, op_jump, op_comb):
        assert op.compiled.stats.local_size_bytes == 0
        assert all(sub.compiled.stats.local_size_bytes == 0 for sub in op.extra_operators)

    dofmap_vec, dof_coords_vec = _build_element_dofmap(coords, cells, el_vec.basix_element)
    dofmap_dg = np.arange(cells.shape[0], dtype=np.int32)[:, None]

    # F(x, y) = (x^2 + 2xy - 1, 3y^2 - xy + 2)
    xs, ys = dof_coords_vec[:, 0], dof_coords_vec[:, 1]
    F_arr = np.column_stack([xs**2 + 2.0 * xs * ys - 1.0, 3.0 * ys**2 - xs * ys + 2.0]).ravel()

    # Cellwise constant q_dg: 1.0 for cell centroid x < 1.0 else 3.0 -> jump^2 = 4.0 across x=1.0
    centroids_x = np.mean(coords[cells, 0], axis=1)
    q_arr = np.where(centroids_x < 1.0, 1.0, 3.0)
    # Wait: on 5x4 mesh of [0, 2] x [0, 1.5], cell width is 0.4 so x=1.0 cuts cell column 2!
    # Pick threshold x=0.8 (exact grid line i=2) so jump is strictly along the vertical line x=0.8!
    q_arr = np.where(centroids_x < 0.8, 1.0, 3.0)
    expected_jump = 4.0 * 1.5  # (3 - 1)^2 * ly

    idx_F = op_comb.form_spec.coefficients.index(F)
    idx_q = op_comb.form_spec.coefficients.index(q_dg)

    mesh = MeshGPU(coords, cells, dofmap_vec, block_size=2)
    mesh.set_exterior_facets(ext_facets)
    mesh.set_interior_facets(int_facets)
    mesh.register_coeff_dofmap(idx_F, dofmap_vec)
    mesh.register_coeff_dofmap(idx_q, dofmap_dg)
    try:
        assert op_perim.scalar_numpy(mesh) == pytest.approx(7.0, rel=1e-12)
        f_dm = {
            layout: mesh.get_coeff_dofmap(idx_F, layout)
            for layout in {op_div.dofmap_layout, op_flux.dofmap_layout}
        }
        q_dm = {op_jump.dofmap_layout: mesh.get_coeff_dofmap(idx_q, op_jump.dofmap_layout)}

        val_div = op_div.scalar_numpy(mesh, coeff_arrays={0: F_arr}, coeff_dofmaps={0: f_dm})
        val_flux = op_flux.scalar_numpy(mesh, coeff_arrays={0: F_arr}, coeff_dofmaps={0: f_dm})
        assert val_flux == pytest.approx(val_div, rel=1e-12)

        val_jump = op_jump.scalar_numpy(mesh, coeff_arrays={0: q_arr}, coeff_dofmaps={0: q_dm})
        assert val_jump == pytest.approx(expected_jump, rel=1e-12)

        val_comb = op_comb.scalar_numpy(mesh, coeff_arrays={idx_F: F_arr, idx_q: q_arr})
        assert val_comb == pytest.approx(val_div + val_flux + val_jump, rel=1e-12)
    finally:
        mesh.close()


def test_scalar_bound_operator_benchmark_and_autotune(tmp_path: Path) -> None:
    """Verify BoundOperator dynamic updates, device-buffer scalar_numpy, benchmark & autotune."""
    coords, cells = _rect_quads(6, 6, lx=1.0, ly=1.0)
    el_mesh = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "quadrilateral", 1)
    domain = ufl.Mesh(el_mesh)
    V = ufl.FunctionSpace(domain, el_u)
    u = ufl.Coefficient(V)
    form = (u * u) * ufl.dx(metadata={"quadrature_degree": 2})

    opts = CompileOptions()
    op = compile_form(form, mode="scalar", compile_options=opts)
    mesh = MeshGPU(coords, cells, cells)
    mesh.register_coeff_dofmap(0, cells)

    u1 = np.full(coords.shape[0], 2.0, dtype=np.float64)
    u2 = np.full(coords.shape[0], 5.0, dtype=np.float64)
    d_u1 = to_device(u1, device=mesh.device, stream=mesh.stream)
    d_u2 = to_device(u2, device=mesh.device, stream=mesh.stream)
    d_y = mesh.device.allocate(8, stream=mesh.stream)
    try:
        # Device-buffer scalar_numpy
        assert op.scalar_numpy(mesh, coeff_buffers={0: d_u1}) == pytest.approx(4.0, rel=1e-13)

        # BoundOperator with dynamic coefficient slot
        bound = op.bind(mesh, dynamic_coeff_indices=(0,))
        bound.launch(mesh.stream, y_ptr=d_y, coeff_ptrs={0: d_u1})
        assert float(from_device(d_y, (1,), np.float64, stream=mesh.stream)[0]) == pytest.approx(
            4.0, rel=1e-13
        )
        bound.launch(mesh.stream, y_ptr=d_y, coeff_ptrs={0: d_u2})
        assert float(from_device(d_y, (1,), np.float64, stream=mesh.stream)[0]) == pytest.approx(
            25.0, rel=1e-13
        )

        # benchmark_operator
        report = benchmark_operator(op, mesh, warmup=1, repeats=3, coeff_buffers={0: d_u1})
        assert report.median_us > 0.0

        # autotune_form
        tune_res = autotune_form(
            form,
            mesh,
            mode="scalar",
            warmup=1,
            repeats=2,
            coeff_buffers={0: d_u1},
            cache_dir=tmp_path / "tune_cache",
            use_cache=False,
        )
        assert tune_res.best_operator.scalar_numpy(mesh, coeff_buffers={0: d_u2}) == pytest.approx(
            25.0, rel=1e-13
        )
    finally:
        d_u1.close()
        d_u2.close()
        d_y.close()
        mesh.close()
