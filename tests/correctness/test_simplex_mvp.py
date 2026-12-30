"""Step 4 GPU correctness tests: UFL -> CUDA kernels verified against independent FEM assembly."""

from __future__ import annotations

from typing import Literal

import basix
import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

from cufem import CompileOptions, MeshGPU, compile_form
from cufem.cufc.frontend import build_quadrature_rule, tabulate_element


def _unit_square_triangles(
    nx: int, ny: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    # Mild non-trivial affine stretch so Jacobians are non-identity
    coords[:, 0] = 1.3 * coords[:, 0] + 0.15 * coords[:, 1]
    coords[:, 1] = 0.05 * coords[:, 0] + 0.9 * coords[:, 1]
    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            v00 = i * (ny + 1) + j
            v10 = (i + 1) * (ny + 1) + j
            v01 = i * (ny + 1) + (j + 1)
            v11 = (i + 1) * (ny + 1) + (j + 1)
            cells.append([v00, v10, v11])
            cells.append([v00, v11, v01])
    return coords, np.array(cells, dtype=np.int32)


def _unit_cube_tets(
    nx: int, ny: int, nz: int
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    coords[:, 0] *= 1.2
    coords[:, 1] *= 0.85
    coords[:, 2] *= 1.1

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                v0 = vid(i, j, k)
                v1 = vid(i + 1, j, k)
                v2 = vid(i, j + 1, k)
                v3 = vid(i + 1, j + 1, k)
                v4 = vid(i, j, k + 1)
                v5 = vid(i + 1, j, k + 1)
                v6 = vid(i, j + 1, k + 1)
                v7 = vid(i + 1, j + 1, k + 1)
                # Kuhn triangulation of cube into 6 positively oriented tetrahedra
                cells.extend(
                    [
                        [v0, v1, v3, v7],
                        [v0, v3, v2, v7],
                        [v0, v2, v6, v7],
                        [v0, v6, v4, v7],
                        [v0, v4, v5, v7],
                        [v0, v5, v1, v7],
                    ]
                )
    return coords, np.array(cells, dtype=np.int32)


def _unit_square_quads(nx: int, ny: int) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    # Nonlinear smooth distortion so quads are genuinely non-affine!
    coords[:, 0] += 0.08 * np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])
    coords[:, 1] += 0.06 * np.sin(np.pi * coords[:, 0]) * coords[:, 1]
    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            v00 = i * (ny + 1) + j
            v10 = (i + 1) * (ny + 1) + j
            v01 = i * (ny + 1) + (j + 1)
            v11 = (i + 1) * (ny + 1) + (j + 1)
            # Basix quad vertex order: (0,0), (1,0), (0,1), (1,1)
            cells.append([v00, v10, v01, v11])
    return coords, np.array(cells, dtype=np.int32)


def _build_lagrange_dofmap(
    coords: npt.NDArray[np.float64],
    coord_dofmap: npt.NDArray[np.int32],
    cell_type: basix.CellType,
    degree: int,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Build a continuous C0 Lagrange DOF map for arbitrary degree using Basix dual points."""
    be_p = basix.ufl.element("Lagrange", cell_type.name, degree).basix_element
    be_1 = basix.ufl.element("Lagrange", cell_type.name, 1).basix_element
    # Map reference DOF points of P_degree to physical space via P1 coordinate basis
    ref_pts = np.asarray(be_p.points, dtype=np.float64)
    phi_coord = np.asarray(be_1.tabulate(0, ref_pts), dtype=np.float64)[0, :, :, 0]  # (ndof_p, n_v)

    point_to_dof: dict[tuple[int, ...], int] = {}
    dof_coords_list: list[npt.NDArray[np.float64]] = []
    n_cells = coord_dofmap.shape[0]
    ndof_p = be_p.dim
    dofmap = np.empty((n_cells, ndof_p), dtype=np.int32)

    for c in range(n_cells):
        cell_verts = coords[coord_dofmap[c]]  # (n_v, gdim)
        phys_pts = phi_coord @ cell_verts  # (ndof_p, gdim)
        for i in range(ndof_p):
            key = tuple(int(round(val * 1e9)) for val in phys_pts[i])
            dof = point_to_dof.get(key)
            if dof is None:
                dof = len(dof_coords_list)
                point_to_dof[key] = dof
                dof_coords_list.append(phys_pts[i])
            dofmap[c, i] = dof

    return dofmap, np.array(dof_coords_list, dtype=np.float64)


def _assemble_scalar_reference(
    coords: npt.NDArray[np.float64],
    coord_dofmap: npt.NDArray[np.int32],
    dofmap: npt.NDArray[np.int32],
    cell_type: basix.CellType,
    degree: int,
    *,
    kappa_vals: npt.NDArray[np.float64],
    alpha: float,
    quad_degree: int,
) -> npt.NDArray[np.float64]:
    """Independent dense NumPy FEM assembly of a(u, v) = int (kappa grad(u).grad(v) + alpha u v)."""
    q = build_quadrature_rule(cell_type, quad_degree)
    el_p = basix.ufl.element("Lagrange", cell_type.name, degree)
    el_c = basix.ufl.element("Lagrange", cell_type.name, 1)
    tab_p = tabulate_element(el_p, q)
    tab_c = tabulate_element(el_c, q)

    n_dofs = int(dofmap.max()) + 1
    A = np.zeros((n_dofs, n_dofs), dtype=np.float64)
    n_q = q.num_points

    for c in range(coord_dofmap.shape[0]):
        X = coords[coord_dofmap[c]]  # (n_v, gdim)
        dofs = dofmap[c]
        k_loc = kappa_vals[dofs]
        Ae = np.zeros((tab_p.scalar_num_dofs, tab_p.scalar_num_dofs), dtype=np.float64)
        for iq in range(n_q):
            # J[r, col] = sum_a X[a, r] * dphi_c[col, iq, a]
            J = X.T @ tab_c.derivatives[:, iq, :].T  # (gdim, tdim)
            detJ = abs(float(np.linalg.det(J)))
            K = np.linalg.inv(J)  # (tdim, gdim)
            w = float(q.weights[iq]) * detJ
            phi = tab_p.values[iq]  # (ndof,)
            dphi_ref = tab_p.derivatives[:, iq, :]  # (tdim, ndof)
            grad_phys = K.T @ dphi_ref  # (gdim, ndof)
            kappa_q = float(phi @ k_loc)
            Ae += w * (kappa_q * (grad_phys.T @ grad_phys) + alpha * np.outer(phi, phi))
        A[np.ix_(dofs, dofs)] += Ae
    return A


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("cell_name", "degree"),
    [
        ("triangle", 1),
        ("triangle", 2),
        ("triangle", 3),
        ("tetrahedron", 1),
        ("tetrahedron", 2),
        ("tetrahedron", 3),
        ("quadrilateral", 1),
        ("quadrilateral", 2),
    ],
)
@pytest.mark.parametrize("scalar_type", ["float64", "float32"])
def test_variable_poisson_action_and_diagonal(
    cell_name: str,
    degree: int,
    scalar_type: Literal["float32", "float64"],
) -> None:
    if cell_name == "triangle":
        coords, coord_dm = _unit_square_triangles(4, 4)
        ct = basix.CellType.triangle
        gdim = 2
    elif cell_name == "tetrahedron":
        coords, coord_dm = _unit_cube_tets(2, 2, 2)
        ct = basix.CellType.tetrahedron
        gdim = 3
    else:
        coords, coord_dm = _unit_square_quads(4, 3)
        ct = basix.CellType.quadrilateral
        gdim = 2

    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree)
    n_dofs = dof_coords.shape[0]

    domain = ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", cell_name, degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    kappa = ufl.Coefficient(V)
    alpha = ufl.Constant(domain)
    a = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * ufl.dx

    opts = CompileOptions()
    op_act = compile_form(a, mode="action", scalar_type=scalar_type, compile_options=opts)
    op_diag = compile_form(a, mode="diagonal", scalar_type=scalar_type, compile_options=opts)

    # Critical goal of cufc: zero local-memory register spills!
    assert op_act.compiled.stats.local_size_bytes == 0, op_act.compiled.stats.summary()
    assert op_diag.compiled.stats.local_size_bytes == 0, op_diag.compiled.stats.summary()

    rng = np.random.default_rng(123)
    x_vec = rng.standard_normal(n_dofs)
    kappa_vec = 1.5 + 0.4 * np.sin(dof_coords[:, 0]) * np.cos(dof_coords[:, 1])
    alpha_val = 0.75

    A_ref = _assemble_scalar_reference(
        coords,
        coord_dm,
        dofmap,
        ct,
        degree,
        kappa_vals=kappa_vec,
        alpha=alpha_val,
        quad_degree=op_act.ir.quadrature.degree,
    )
    y_ref = A_ref @ x_vec
    diag_ref = np.diag(A_ref)

    # Identify kappa's reduced coefficient index in each compiled operator
    act_idx = op_act.form_spec.action_coefficient_index
    assert act_idx is not None
    kappa_act_idx = 1 - act_idx

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type=scalar_type) as mesh:
        y_gpu = op_act.apply_numpy(
            mesh,
            x_vec,
            coeff_arrays={kappa_act_idx: kappa_vec},
            constants=[alpha_val],
        )
        diag_gpu = op_diag.diagonal_numpy(
            mesh,
            coeff_arrays={0: kappa_vec},
            constants=[alpha_val],
        )

    rtol = 1e-11 if scalar_type == "float64" else 2e-4
    atol = 1e-12 if scalar_type == "float64" else 2e-4
    np.testing.assert_allclose(y_gpu, y_ref, rtol=rtol, atol=atol)
    np.testing.assert_allclose(diag_gpu, diag_ref, rtol=rtol, atol=atol)


@pytest.mark.gpu
def test_dirichlet_bc_symmetry_and_identity() -> None:
    coords, coord_dm = _unit_square_triangles(5, 5)
    ct = basix.CellType.triangle
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=2)
    n_dofs = dof_coords.shape[0]

    # Mark boundary DOFs (approx min/max x or y)
    bc_dofs = np.where(
        (dof_coords[:, 0] < 1e-6)
        | (dof_coords[:, 1] < 1e-6)
        | (dof_coords[:, 0] > dof_coords[:, 0].max() - 1e-6)
    )[0].astype(np.int32)
    assert len(bc_dofs) > 0

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    opts = CompileOptions()
    op_act = compile_form(a, mode="action", scalar_type="float64", compile_options=opts)
    op_diag = compile_form(a, mode="diagonal", scalar_type="float64", compile_options=opts)

    A_ref = _assemble_scalar_reference(
        coords,
        coord_dm,
        dofmap,
        ct,
        2,
        kappa_vals=np.ones(n_dofs),
        alpha=0.0,
        quad_degree=op_act.ir.quadrature.degree,
    )
    # Apply symmetric Dirichlet elimination on A_ref
    A_bc = A_ref.copy()
    A_bc[bc_dofs, :] = 0.0
    A_bc[:, bc_dofs] = 0.0
    A_bc[bc_dofs, bc_dofs] = 1.0

    rng = np.random.default_rng(99)
    x = rng.standard_normal(n_dofs)
    z = rng.standard_normal(n_dofs)

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc_dofs) as mesh:
        Ax = op_act.apply_numpy(mesh, x)
        Az = op_act.apply_numpy(mesh, z)
        diag_bc = op_diag.diagonal_numpy(mesh)

    np.testing.assert_allclose(Ax, A_bc @ x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.dot(Ax, z), np.dot(x, Az), rtol=1e-12)
    np.testing.assert_allclose(diag_bc, np.diag(A_bc), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(diag_bc[bc_dofs], 1.0, atol=1e-14)


@pytest.mark.gpu
def test_3d_vector_linear_elasticity_action_and_diagonal() -> None:
    coords, coord_dm = _unit_cube_tets(2, 2, 2)
    ct = basix.CellType.tetrahedron
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=1)
    n_scalar = dof_coords.shape[0]
    bs = 3
    n_total = n_scalar * bs

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    mu = ufl.Constant(domain)
    lam = ufl.Constant(domain)
    eps_u = ufl.sym(ufl.grad(u))
    eps_v = ufl.sym(ufl.grad(v))
    sigma_u = 2.0 * mu * eps_u + lam * ufl.tr(eps_u) * ufl.Identity(3)
    a = ufl.inner(sigma_u, eps_v) * ufl.dx

    opts = CompileOptions()
    op_act = compile_form(a, mode="action", scalar_type="float64", compile_options=opts)
    op_diag = compile_form(a, mode="diagonal", scalar_type="float64", compile_options=opts)
    assert op_act.compiled.stats.local_size_bytes == 0
    assert op_diag.compiled.stats.local_size_bytes == 0

    mu_val, lam_val = 1.3, 2.7
    # Independent reference assembly for 3D linear elasticity
    q = build_quadrature_rule(ct, op_act.ir.quadrature.degree)
    tab = tabulate_element(basix.ufl.element("Lagrange", "tetrahedron", 1), q)
    A_ref = np.zeros((n_total, n_total), dtype=np.float64)
    for c in range(coord_dm.shape[0]):
        X = coords[coord_dm[c]]
        dofs = dofmap[c]
        J = X.T @ tab.derivatives[:, 0, :].T
        detJ = abs(float(np.linalg.det(J)))
        K = np.linalg.inv(J)
        w = float(np.sum(q.weights)) * detJ
        grad_phi = K.T @ tab.derivatives[:, 0, :]  # (3, 4)
        for i in range(4):
            for ci in range(3):
                row = dofs[i] * 3 + ci
                gi = grad_phi[:, i]
                ev = np.zeros((3, 3))
                ev[ci, :] += 0.5 * gi
                ev[:, ci] += 0.5 * gi
                for j in range(4):
                    for cj in range(3):
                        col = dofs[j] * 3 + cj
                        gj = grad_phi[:, j]
                        eu = np.zeros((3, 3))
                        eu[cj, :] += 0.5 * gj
                        eu[:, cj] += 0.5 * gj
                        sig = 2.0 * mu_val * eu + lam_val * np.trace(eu) * np.eye(3)
                        A_ref[row, col] += w * float(np.sum(sig * ev))

    rng = np.random.default_rng(7)
    x = rng.standard_normal(n_total)
    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_scalar, block_size=bs) as mesh:
        y_gpu = op_act.apply_numpy(mesh, x, constants=[mu_val, lam_val])
        d_gpu = op_diag.diagonal_numpy(mesh, constants=[mu_val, lam_val])

    np.testing.assert_allclose(y_gpu, A_ref @ x, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(d_gpu, np.diag(A_ref), rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_nonsymmetric_adjoint_action_consistency() -> None:
    coords, coord_dm = _unit_square_triangles(4, 4)
    ct = basix.CellType.triangle
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=2)
    n_dofs = dof_coords.shape[0]

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    b = ufl.as_vector([1.2, -0.7])
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.dot(b, ufl.grad(u)) * v) * ufl.dx

    opts = CompileOptions()
    op = compile_form(a, mode="action", scalar_type="float64", compile_options=opts)
    op_T = compile_form(a, mode="adjoint_action", scalar_type="float64", compile_options=opts)

    rng = np.random.default_rng(31)
    x = rng.standard_normal(n_dofs)
    y = rng.standard_normal(n_dofs)

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs) as mesh:
        Ax = op.apply_numpy(mesh, x)
        ATy = op_T.apply_numpy(mesh, y)

    # Non-symmetric: Ax != ATx, but <Ax, y> == <x, A^T y> to machine precision!
    np.testing.assert_allclose(np.dot(Ax, y), np.dot(x, ATy), rtol=1e-12)
