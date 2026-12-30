"""Step 6 GPU correctness & MMS convergence tests for two-way sum factorization (quad/hex)."""

from __future__ import annotations

import basix
import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

from cufem import CompileOptions, ExecutionStrategy, MeshGPU, compile_form
from cufem.cufc.frontend import build_quadrature_rule, tabulate_element
from tests.correctness.test_simplex_mvp import _unit_square_quads


def _unit_cube_hexes(
    nx: int, ny: int, nz: int, *, distort: bool = True
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])
    if distort:
        coords[:, 0] += 0.05 * np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])
        coords[:, 1] += 0.04 * np.sin(np.pi * coords[:, 1]) * np.sin(np.pi * coords[:, 2])
        coords[:, 2] += 0.06 * coords[:, 0] * np.sin(np.pi * coords[:, 2])

    def vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                # Basix hex vertices: (0,0,0),(1,0,0),(0,1,0),(1,1,0), then z=1 layer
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
    return coords, np.array(cells, dtype=np.int32)


def _build_element_dofmap(
    coords: npt.NDArray[np.float64],
    coord_dofmap: npt.NDArray[np.int32],
    be_p: basix.finite_element.FiniteElement,
    coord_degree: int = 1,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.float64]]:
    """Build C0 DOF map matching the exact dual-point ordering of ``be_p``."""
    be_c = basix.ufl.element("Lagrange", be_p.cell_type.name, coord_degree).basix_element
    ref_pts = np.asarray(be_p.points, dtype=np.float64)
    phi_c = np.asarray(be_c.tabulate(0, ref_pts), dtype=np.float64)[0, :, :, 0]

    point_to_dof: dict[tuple[int, ...], int] = {}
    dof_coords_list: list[npt.NDArray[np.float64]] = []
    n_cells = coord_dofmap.shape[0]
    ndof = be_p.dim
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

    return dofmap, np.array(dof_coords_list, dtype=np.float64)


def _reference_poisson_action_and_diag(
    coords: npt.NDArray[np.float64],
    coord_dofmap: npt.NDArray[np.int32],
    dofmap: npt.NDArray[np.int32],
    el_p: object,
    coord_degree: int,
    *,
    x_vec: npt.NDArray[np.float64],
    kappa_vec: npt.NDArray[np.float64],
    alpha: float,
    quad_degree: int,
    quad_rule: str,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Fast independent NumPy reference for matrix-free action y = A x and diag(A)."""
    be_p = el_p.basix_element  # type: ignore[attr-defined]
    ct = be_p.cell_type
    q = build_quadrature_rule(ct, quad_degree, quad_rule)
    el_c = basix.ufl.element("Lagrange", ct.name, coord_degree)
    tab_p = tabulate_element(el_p, q, extract_tp=False)
    tab_c = tabulate_element(el_c, q, extract_tp=False)

    n_dofs = len(x_vec)
    y = np.zeros(n_dofs, dtype=np.float64)
    diag = np.zeros(n_dofs, dtype=np.float64)
    phi = tab_p.values  # (nq, ndof)
    dphi = tab_p.derivatives  # (tdim, nq, ndof)
    dphi_c = tab_c.derivatives  # (tdim, nq, n_c)
    tdim = dphi.shape[0]

    for c in range(coord_dofmap.shape[0]):
        X = coords[coord_dofmap[c]]  # (n_c, gdim)
        dofs = dofmap[c]
        u_loc = x_vec[dofs]
        k_loc = kappa_vec[dofs]

        # J[q, r, col] = sum_a X[a, r] * dphi_c[col, q, a]
        J = np.einsum("ar,cqa->qrc", X, dphi_c)  # (nq, gdim, tdim)
        detJ = np.abs(np.linalg.det(J))  # (nq,)
        K = np.linalg.inv(J)  # (nq, tdim, gdim)
        w = q.weights * detJ  # (nq,)

        u_q = phi @ u_loc  # (nq,)
        k_q = phi @ k_loc  # (nq,)
        gu_ref = np.einsum("dqi,i->qd", dphi, u_loc)  # (nq, tdim)
        # Physical grad: K^T @ gu_ref -> pullback: G = K @ K^T -> f_grad = w * k_q * (G @ gu_ref)
        G = np.einsum("qdr,qer->qde", K, K)  # (nq, tdim, tdim)
        f_val = w * alpha * u_q  # (nq,)
        f_grad = (w * k_q)[:, None] * np.einsum("qde,qe->qd", G, gu_ref)  # (nq, tdim)

        y_loc = phi.T @ f_val + np.einsum("dqi,qd->i", dphi, f_grad)
        y[dofs] += y_loc

        # Diagonal: sum_q [ w * alpha * phi^2 + w * k_q * sum_{d,e} G_{de} dphi_d dphi_e ]
        d_loc = (w * alpha) @ (phi * phi)
        for d in range(tdim):
            for e in range(tdim):
                d_loc += (w * k_q * G[:, d, e]) @ (dphi[d] * dphi[e])
        diag[dofs] += d_loc

    return y, diag


@pytest.mark.gpu
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 7])
@pytest.mark.parametrize("use_tp_element", [False, True])
@pytest.mark.parametrize("quad_mode", ["gl", "gll_collocated"])
def test_2d_quad_sum_factorization_p1_to_p7(
    degree: int,
    use_tp_element: bool,
    quad_mode: str,
) -> None:
    # Keep parametrized runtime fast: test both std & TP on p=1..4, and TP on p=5..7
    if degree >= 5 and not use_tp_element:
        pytest.skip("Standard-element permutation already covered across p=1..4")

    coords, coord_dm = _unit_square_quads(3, 3)
    ct = basix.CellType.quadrilateral
    if use_tp_element:
        be_p = basix.create_tp_element(
            basix.ElementFamily.P, ct, degree, basix.LagrangeVariant.gll_warped
        )
        el_p = basix.ufl.wrap_element(be_p)
    else:
        el_p = basix.ufl.element(
            "Lagrange", "quadrilateral", degree, lagrange_variant=basix.LagrangeVariant.gll_warped
        )
        be_p = el_p.basix_element

    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be_p, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    kappa = ufl.Coefficient(V)
    alpha = ufl.Constant(domain)

    if quad_mode == "gll_collocated":
        dx_m = ufl.dx(
            metadata={"quadrature_degree": max(2 * degree - 1, 1), "quadrature_rule": "gll"}
        )
    else:
        dx_m = ufl.dx(metadata={"quadrature_degree": 2 * degree, "quadrature_rule": "gl"})

    a = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * dx_m
    opts = CompileOptions()
    op_act = compile_form(
        a,
        mode="action",
        scalar_type="float64",
        strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
        compile_options=opts,
    )
    op_diag = compile_form(
        a,
        mode="diagonal",
        scalar_type="float64",
        strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
        compile_options=opts,
    )

    assert op_act.sum_factorization is not None
    assert op_diag.sum_factorization is not None
    assert op_act.sum_factorization.test_is_collocated_identity == (quad_mode == "gll_collocated")
    assert op_act.compiled.stats.local_size_bytes == 0, op_act.compiled.stats.summary()
    assert op_diag.compiled.stats.local_size_bytes == 0, op_diag.compiled.stats.summary()

    rng = np.random.default_rng(100 + degree)
    x_vec = rng.standard_normal(n_dofs)
    kappa_vec = 1.4 + 0.3 * np.sin(dof_coords[:, 0]) * np.cos(dof_coords[:, 1])
    alpha_val = 0.6

    y_ref, d_ref = _reference_poisson_action_and_diag(
        coords,
        coord_dm,
        dofmap,
        el_p,
        1,
        x_vec=x_vec,
        kappa_vec=kappa_vec,
        alpha=alpha_val,
        quad_degree=op_act.ir.quadrature.degree,
        quad_rule=op_act.ir.quadrature.rule_name,
    )

    act_idx = op_act.form_spec.action_coefficient_index
    assert act_idx is not None
    kappa_idx = 1 - act_idx

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        y_gpu = op_act.apply_numpy(
            mesh, x_vec, coeff_arrays={kappa_idx: kappa_vec}, constants=[alpha_val]
        )
        d_gpu = op_diag.diagonal_numpy(mesh, coeff_arrays={0: kappa_vec}, constants=[alpha_val])

    np.testing.assert_allclose(y_gpu, y_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(d_gpu, d_ref, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("degree", "use_tp_element", "quad_mode"),
    [
        (1, False, "gl"),
        (1, True, "gll_collocated"),
        (2, False, "gl"),
        (2, True, "gll_collocated"),
        (3, False, "gl"),
        (3, True, "gll_collocated"),
        (4, False, "gl"),
        (4, True, "gll_collocated"),
        (5, True, "gl"),
        (5, True, "gll_collocated"),
        (6, True, "gl"),
        (6, True, "gll_collocated"),
        (7, True, "gll_collocated"),
    ],
)
def test_3d_hex_sum_factorization_p1_to_p7(
    degree: int,
    use_tp_element: bool,
    quad_mode: str,
) -> None:
    nc = 2 if degree <= 4 else 1
    coords, coord_dm = _unit_cube_hexes(nc, nc, nc, distort=True)
    ct = basix.CellType.hexahedron
    if use_tp_element:
        be_p = basix.create_tp_element(
            basix.ElementFamily.P, ct, degree, basix.LagrangeVariant.gll_warped
        )
        el_p = basix.ufl.wrap_element(be_p)
    else:
        el_p = basix.ufl.element(
            "Lagrange", "hexahedron", degree, lagrange_variant=basix.LagrangeVariant.gll_warped
        )
        be_p = el_p.basix_element

    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be_p, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    alpha = ufl.Constant(domain)

    if quad_mode == "gll_collocated":
        dx_m = ufl.dx(
            metadata={"quadrature_degree": max(2 * degree - 1, 1), "quadrature_rule": "gll"}
        )
    else:
        dx_m = ufl.dx(metadata={"quadrature_degree": 2 * degree, "quadrature_rule": "gl"})

    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * dx_m
    opts = CompileOptions()
    sf_strat = ExecutionStrategy.BLOCK_3D_SUMFACT if degree == 1 else None
    op_act = compile_form(
        a, mode="action", scalar_type="float64", strategy=sf_strat, compile_options=opts
    )
    op_diag = compile_form(
        a, mode="diagonal", scalar_type="float64", strategy=sf_strat, compile_options=opts
    )

    assert op_act.sum_factorization is not None
    assert op_diag.sum_factorization is not None
    assert op_act.sum_factorization.test_is_collocated_identity == (quad_mode == "gll_collocated")
    assert op_act.compiled.stats.local_size_bytes == 0, op_act.compiled.stats.summary()
    assert op_diag.compiled.stats.local_size_bytes == 0, op_diag.compiled.stats.summary()

    rng = np.random.default_rng(200 + degree)
    x_vec = rng.standard_normal(n_dofs)
    alpha_val = 0.35

    y_ref, d_ref = _reference_poisson_action_and_diag(
        coords,
        coord_dm,
        dofmap,
        el_p,
        1,
        x_vec=x_vec,
        kappa_vec=np.ones(n_dofs),
        alpha=alpha_val,
        quad_degree=op_act.ir.quadrature.degree,
        quad_rule=op_act.ir.quadrature.rule_name,
    )

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        y_gpu = op_act.apply_numpy(mesh, x_vec, constants=[alpha_val])
        d_gpu = op_diag.diagonal_numpy(mesh, constants=[alpha_val])

    np.testing.assert_allclose(y_gpu, y_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(d_gpu, d_ref, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
def test_curved_quadratic_isoparametric_hex() -> None:
    """Verify 1D-factorized curved geometry (coord_degree=2, P_c=3) on a curved 3D hex mesh."""
    coords_lin, dm_lin = _unit_cube_hexes(2, 2, 2, distort=False)
    be_c2 = basix.ufl.element("Lagrange", "hexahedron", 2).basix_element
    dm_c2, coords_c2 = _build_element_dofmap(coords_lin, dm_lin, be_c2, coord_degree=1)
    # Apply smooth quadratic curvature to all Q2 coordinate nodes (including edge/face midpoints!)
    coords_c2[:, 0] += 0.08 * coords_c2[:, 1] * (1.0 - coords_c2[:, 1])
    coords_c2[:, 1] += 0.07 * coords_c2[:, 2] * (1.0 - coords_c2[:, 2])
    coords_c2[:, 2] += 0.06 * coords_c2[:, 0] * (1.0 - coords_c2[:, 0])

    el_p = basix.ufl.element("Lagrange", "hexahedron", 2)
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(metadata={"quadrature_degree": 6})

    opts = CompileOptions()
    op_act = compile_form(a, mode="action", scalar_type="float64", compile_options=opts)
    op_diag = compile_form(a, mode="diagonal", scalar_type="float64", compile_options=opts)
    assert op_act.sum_factorization is not None
    assert op_act.sum_factorization.coord_tp.dof_permutation is not None
    assert op_act.compiled.stats.local_size_bytes == 0

    n_dofs = coords_c2.shape[0]
    x_vec = np.random.default_rng(55).standard_normal(n_dofs)
    y_ref, d_ref = _reference_poisson_action_and_diag(
        coords_c2,
        dm_c2,
        dm_c2,
        el_p,
        2,
        x_vec=x_vec,
        kappa_vec=np.ones(n_dofs),
        alpha=0.0,
        quad_degree=op_act.ir.quadrature.degree,
        quad_rule=op_act.ir.quadrature.rule_name,
    )

    with MeshGPU(coords_c2, dm_c2, dm_c2, num_dofs=n_dofs) as mesh:
        y_gpu = op_act.apply_numpy(mesh, x_vec)
        d_gpu = op_diag.diagonal_numpy(mesh)

    np.testing.assert_allclose(y_gpu, y_ref, rtol=1e-11, atol=1e-11)
    np.testing.assert_allclose(d_gpu, d_ref, rtol=1e-11, atol=1e-11)


@pytest.mark.gpu
@pytest.mark.petsc
def test_3d_hex_q3_mms_convergence_petsc_cg() -> None:
    """Verify optimal O(h^(p+1)) = O(h^4) convergence on 3D Q3 hex Poisson via PETSc MatShell."""
    PETSc = pytest.importorskip("petsc4py.PETSc")
    from cufem.petsc import MatShell

    degree = 3
    ct = basix.CellType.hexahedron
    be_p = basix.create_tp_element(
        basix.ElementFamily.P, ct, degree, basix.LagrangeVariant.gll_warped
    )
    el_p = basix.ufl.wrap_element(be_p)
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, el_p)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    # RHS form L(v) = int f * v dx where u_exact = sin(pi x) sin(pi y) sin(pi z), f = 3 pi^2 u
    f_coeff = ufl.Coefficient(V)
    L_form = (f_coeff * v) * ufl.dx

    opts = CompileOptions()
    op_rhs = compile_form(L_form, mode="residual", scalar_type="float64", compile_options=opts)

    errors: list[float] = []
    for nc in (2, 4):
        coords, coord_dm = _unit_cube_hexes(nc, nc, nc, distort=False)
        dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be_p, coord_degree=1)
        n_dofs = dof_coords.shape[0]

        xc, yc, zc = dof_coords[:, 0], dof_coords[:, 1], dof_coords[:, 2]
        u_exact = np.sin(np.pi * xc) * np.sin(np.pi * yc) * np.sin(np.pi * zc)
        f_nodal = 3.0 * (np.pi**2) * u_exact

        tol = 1e-6
        bc_dofs = np.where(
            (xc <= tol)
            | (xc >= 1.0 - tol)
            | (yc <= tol)
            | (yc >= 1.0 - tol)
            | (zc <= tol)
            | (zc >= 1.0 - tol)
        )[0].astype(np.int32)

        with (
            MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc_dofs) as mesh,
            MatShell(a, mesh, compile_options=opts) as shell,
        ):
            # Assemble RHS on GPU via cufc residual kernel!
            b_np = op_rhs.apply_numpy(mesh, coeff_arrays={0: f_nodal})
            b_np[bc_dofs] = 0.0

            u_gpu, b_gpu = shell.create_vecs()
            b_gpu.setArray(b_np)
            u_gpu.zeroEntries()

            ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            ksp.setOperators(shell.mat)
            ksp.setType(PETSc.KSP.Type.CG)
            ksp.getPC().setType(PETSc.PC.Type.JACOBI)
            ksp.setTolerances(rtol=1e-12, atol=1e-14, max_it=500)
            ksp.setUp()
            ksp.solve(b_gpu, u_gpu)
            assert ksp.getConvergedReason() > 0

            u_sol = u_gpu.getArray(readonly=True)
            err = float(np.max(np.abs(u_sol - u_exact)))
            errors.append(err)

            ksp.destroy()
            u_gpu.destroy()
            b_gpu.destroy()

    rate = float(np.log2(errors[0] / errors[1]))
    assert rate > 3.7, f"Expected Q3 O(h^4) convergence, got rate={rate:.2f} (errors={errors})"


@pytest.mark.gpu
@pytest.mark.parametrize("degree", [2, 3])
@pytest.mark.parametrize("use_gll", [False, True])
@pytest.mark.parametrize("mode", ["action", "residual", "diagonal", "block_diagonal"])
def test_2d_quad_vector_batched_with_dg0_matches_direct(
    degree: int,
    use_gll: bool,
    mode: str,
) -> None:
    """PR 1a: 2D quad batched sum-fact with DG0 coeff matches direct kernel across modes."""
    rng = np.random.default_rng(100 + degree * 17 + (3 if use_gll else 0))
    coords, coord_dm = _unit_square_quads(3, 2)
    if use_gll:
        be_p = basix.create_tp_element(
            basix.ElementFamily.P,
            basix.CellType.quadrilateral,
            degree,
            basix.LagrangeVariant.gll_warped,
        )
        el_p = basix.ufl.blocked_element(basix.ufl.wrap_element(be_p), shape=(4,))
        q_deg = 2 * degree - 1
        q_rule = "gll"
    else:
        el_p = basix.ufl.element("Lagrange", "quadrilateral", degree, shape=(4,))
        be_p = basix.ufl.element("Lagrange", "quadrilateral", degree).basix_element
        q_deg = 2 * degree
        q_rule = "default"

    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be_p, coord_degree=1)
    n_nodes = dof_coords.shape[0]
    n_cells = coord_dm.shape[0]
    n_dofs = n_nodes * 4
    dg0_dm = np.arange(n_cells, dtype=np.int32)[:, None]

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, el_p)
    V_eps = ufl.FunctionSpace(domain, basix.ufl.element("DG", "quadrilateral", 0))
    dxq = ufl.dx(metadata={"quadrature_degree": q_deg, "quadrature_rule": q_rule})

    u_coeff = ufl.Coefficient(V)
    eps_coeff = ufl.Coefficient(V_eps)
    v = ufl.TestFunction(V)
    du = ufl.TrialFunction(V)
    form_res = (
        ufl.inner(u_coeff, v)
        + eps_coeff * ufl.inner(ufl.grad(u_coeff), ufl.grad(v))
        + 0.2 * ufl.dot(u_coeff, u_coeff) * ufl.inner(u_coeff, v)
    ) * dxq
    form_jac = ufl.derivative(form_res, u_coeff, du)

    u_arr = rng.uniform(0.5, 1.5, size=n_dofs).astype(np.float64)
    eps_arr = rng.uniform(0.05, 0.25, size=n_cells).astype(np.float64)
    dx_arr = rng.normal(size=n_dofs).astype(np.float64)

    opts = CompileOptions()
    ref_strat = ExecutionStrategy.WARP_PER_CELL

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, block_size=4) as mesh:
        if mode == "residual":
            form = form_res
            op_sf = compile_form(
                form,
                mode="residual",
                scalar_type="float64",
                compile_options=opts,
                strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
                warn_on_spills=False,
            )
            op_ref = compile_form(
                form,
                mode="residual",
                scalar_type="float64",
                compile_options=opts,
                strategy=ref_strat,
                warn_on_spills=False,
            )
            u_idx = next(i for i, c in enumerate(op_sf.form_spec.coefficients) if c == u_coeff)
            e_idx = next(i for i, c in enumerate(op_sf.form_spec.coefficients) if c == eps_coeff)
            mesh.register_coeff_dofmap(e_idx, dg0_dm)
            y_sf = op_sf.apply_numpy(mesh, coeff_arrays={u_idx: u_arr, e_idx: eps_arr})
            y_ref = op_ref.apply_numpy(mesh, coeff_arrays={u_idx: u_arr, e_idx: eps_arr})
        elif mode == "action":
            act_dx = ufl.Coefficient(V)
            form = ufl.action(form_jac, act_dx)
            op_sf = compile_form(
                form,
                mode="action",
                action_coefficient=act_dx,
                scalar_type="float64",
                compile_options=opts,
                strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
                warn_on_spills=False,
            )
            op_ref = compile_form(
                form,
                mode="action",
                action_coefficient=act_dx,
                scalar_type="float64",
                compile_options=opts,
                strategy=ref_strat,
                warn_on_spills=False,
            )
            u_idx = next(i for i, c in enumerate(op_sf.form_spec.coefficients) if c == u_coeff)
            e_idx = next(i for i, c in enumerate(op_sf.form_spec.coefficients) if c == eps_coeff)
            mesh.register_coeff_dofmap(e_idx, dg0_dm)
            y_sf = op_sf.apply_numpy(mesh, x=dx_arr, coeff_arrays={u_idx: u_arr, e_idx: eps_arr})
            y_ref = op_ref.apply_numpy(mesh, x=dx_arr, coeff_arrays={u_idx: u_arr, e_idx: eps_arr})
        else:
            op_sf = compile_form(
                form_jac,
                mode=mode,
                scalar_type="float64",
                compile_options=opts,  # type: ignore[arg-type]
                strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
                warn_on_spills=False,
            )
            op_ref = compile_form(
                form_jac,
                mode=mode,
                scalar_type="float64",
                compile_options=opts,  # type: ignore[arg-type]
                strategy=ref_strat,
                warn_on_spills=False,
            )
            u_idx = next(i for i, c in enumerate(op_sf.form_spec.coefficients) if c == u_coeff)
            e_idx = next(i for i, c in enumerate(op_sf.form_spec.coefficients) if c == eps_coeff)
            mesh.register_coeff_dofmap(e_idx, dg0_dm)
            y_sf = op_sf.apply_numpy(mesh, coeff_arrays={u_idx: u_arr, e_idx: eps_arr})
            y_ref = op_ref.apply_numpy(mesh, coeff_arrays={u_idx: u_arr, e_idx: eps_arr})

    np.testing.assert_allclose(y_sf, y_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_2d_quad_dg0_only_sync_and_3d_hex_vector_dg0_matches_direct() -> None:
    """PR 1a: DG0-only 2D quad (s_coords sync edge case) and 3D hex vector + DG0 match ref."""
    rng = np.random.default_rng(77)
    opts = CompileOptions()

    # 1. 2D quad with ONLY a DG0 coefficient (forces explicit s_coords barrier before Stage 3)
    coords2, cdm2 = _unit_square_quads(3, 3)
    el2 = basix.ufl.element("Lagrange", "quadrilateral", 2, shape=(2,))
    be2 = basix.ufl.element("Lagrange", "quadrilateral", 2).basix_element
    dm2, dc2 = _build_element_dofmap(coords2, cdm2, be2, coord_degree=1)
    n2 = dc2.shape[0] * 2
    dg0_2 = np.arange(cdm2.shape[0], dtype=np.int32)[:, None]
    dom2 = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V2 = ufl.FunctionSpace(dom2, el2)
    Ve2 = ufl.FunctionSpace(dom2, basix.ufl.element("DG", "quadrilateral", 0))
    eps2 = ufl.Coefficient(Ve2)
    form2 = (
        eps2 * ufl.inner(ufl.grad(ufl.TrialFunction(V2)), ufl.grad(ufl.TestFunction(V2))) * ufl.dx
    )
    eps2_arr = rng.uniform(0.2, 1.3, size=cdm2.shape[0]).astype(np.float64)
    x2_arr = rng.normal(size=n2).astype(np.float64)

    with MeshGPU(coords2, cdm2, dm2, num_dofs=n2, block_size=2) as mesh2:
        op_sf2 = compile_form(
            form2,
            mode="action",
            scalar_type="float64",
            compile_options=opts,
            strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
            warn_on_spills=False,
        )
        op_ref2 = compile_form(
            form2,
            mode="action",
            scalar_type="float64",
            compile_options=opts,
            strategy=ExecutionStrategy.ONE_THREAD_PER_CELL,
            warn_on_spills=False,
        )
        e2_idx = next(i for i, c in enumerate(op_sf2.form_spec.coefficients) if c == eps2)
        mesh2.register_coeff_dofmap(e2_idx, dg0_2)
        y_sf2 = op_sf2.apply_numpy(mesh2, x=x2_arr, coeff_arrays={e2_idx: eps2_arr})
        y_ref2 = op_ref2.apply_numpy(mesh2, x=x2_arr, coeff_arrays={e2_idx: eps2_arr})
    np.testing.assert_allclose(y_sf2, y_ref2, rtol=1e-12, atol=1e-12)

    # 2. 3D hex Q2 vector (bs=3) with DG0 coefficient
    coords3, cdm3 = _unit_cube_hexes(2, 2, 2, distort=True)
    el3 = basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,))
    be3 = basix.ufl.element("Lagrange", "hexahedron", 2).basix_element
    dm3, dc3 = _build_element_dofmap(coords3, cdm3, be3, coord_degree=1)
    n3 = dc3.shape[0] * 3
    dg0_3 = np.arange(cdm3.shape[0], dtype=np.int32)[:, None]
    dom3 = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V3 = ufl.FunctionSpace(dom3, el3)
    Ve3 = ufl.FunctionSpace(dom3, basix.ufl.element("DG", "hexahedron", 0))
    eps3 = ufl.Coefficient(Ve3)
    form3 = (
        ufl.inner(ufl.TrialFunction(V3), ufl.TestFunction(V3))
        + eps3 * ufl.inner(ufl.grad(ufl.TrialFunction(V3)), ufl.grad(ufl.TestFunction(V3)))
    ) * ufl.dx(metadata={"quadrature_degree": 4})
    eps3_arr = rng.uniform(0.1, 0.9, size=cdm3.shape[0]).astype(np.float64)
    x3_arr = rng.normal(size=n3).astype(np.float64)

    with MeshGPU(coords3, cdm3, dm3, num_dofs=n3, block_size=3) as mesh3:
        op_sf3 = compile_form(
            form3,
            mode="action",
            scalar_type="float64",
            compile_options=opts,
            strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
            warn_on_spills=False,
        )
        op_ref3 = compile_form(
            form3,
            mode="action",
            scalar_type="float64",
            compile_options=opts,
            strategy=ExecutionStrategy.WARP_PER_CELL,
            warn_on_spills=False,
        )
        e3_idx = next(i for i, c in enumerate(op_sf3.form_spec.coefficients) if c == eps3)
        mesh3.register_coeff_dofmap(e3_idx, dg0_3)
        y_sf3 = op_sf3.apply_numpy(mesh3, x=x3_arr, coeff_arrays={e3_idx: eps3_arr})
        y_ref3 = op_ref3.apply_numpy(mesh3, x=x3_arr, coeff_arrays={e3_idx: eps3_arr})
    np.testing.assert_allclose(y_sf3, y_ref3, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("degree", "block_size", "scalar_type", "form_kind"),
    [
        (2, 3, "float64", "elasticity"),
        (2, 3, "float32", "elasticity"),
        (3, 3, "float64", "elasticity"),
        (3, 3, "float32", "elasticity"),
        (2, 5, "float64", "coupled"),
        (3, 5, "float64", "coupled"),
        (3, 5, "float32", "coupled"),
        (3, 3, "float64", "neohookean"),
    ],
)
def test_3d_hex_high_order_block_diagonal_zero_spills_and_parity(
    degree: int,
    block_size: int,
    scalar_type: str,
    form_kind: str,
) -> None:
    """Verify 3D Q2/Q3 vector block_diagonal has 0 B spills and matches exact action probing."""
    coords, cdm = _unit_cube_hexes(2, 2, 2, distort=True)
    el = basix.ufl.element("Lagrange", "hexahedron", degree, shape=(block_size,))
    be = basix.ufl.element("Lagrange", "hexahedron", degree).basix_element
    dofmap, pts = _build_element_dofmap(coords, cdm, be, coord_degree=1)
    n_nodes = pts.shape[0]
    n_dofs = n_nodes * block_size
    dtype = np.float64 if scalar_type == "float64" else np.float32

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    u_state: ufl.Coefficient | None = None
    if form_kind == "elasticity":
        eps = ufl.sym(ufl.grad(u))
        sigma = 2.0 * eps + 1.25 * ufl.tr(eps) * ufl.Identity(3)
        a = ufl.inner(sigma, ufl.grad(v)) * ufl.dx
    elif form_kind == "coupled":
        a = (
            ufl.inner(ufl.grad(u), ufl.grad(v))
            + ufl.inner(u, v)
            + 0.1 * u[0] * v[block_size - 1]
            + 0.1 * ufl.dot(ufl.grad(u[0]), ufl.grad(v[1]))
        ) * ufl.dx
    else:
        u_state = ufl.Coefficient(V)
        F_def = ufl.variable(ufl.Identity(3) + ufl.grad(u_state))
        Jdet = ufl.det(F_def)
        C = F_def.T * F_def
        psi = 0.5 * (ufl.tr(C) - 3.0) - ufl.ln(Jdet) + 0.5 * (ufl.ln(Jdet) ** 2)
        res = ufl.inner(ufl.diff(psi, F_def), ufl.grad(v)) * ufl.dx(
            metadata={"quadrature_degree": 2 * degree + 2}
        )
        a = ufl.derivative(res, u_state, u)

    opts = CompileOptions()
    op_bd = compile_form(
        a,
        mode="block_diagonal",
        scalar_type=scalar_type,  # type: ignore[arg-type]
        compile_options=opts,
        warn_on_spills=True,
    )
    op_act = compile_form(
        a,
        mode="action",
        scalar_type=scalar_type,  # type: ignore[arg-type]
        compile_options=opts,
        warn_on_spills=False,
    )
    assert op_bd.compiled.stats.local_size_bytes == 0, (
        f"{form_kind} Q{degree} bs={block_size} {scalar_type}: "
        f"local_size_bytes={op_bd.compiled.stats.local_size_bytes}, "
        f"regs={op_bd.compiled.stats.num_regs}"
    )

    coeffs: dict[int, npt.NDArray[np.floating]] | None = None
    if u_state is not None:
        u_idx = next(i for i, c in enumerate(op_bd.form_spec.coefficients) if c == u_state)
        u_arr = (
            (0.05 * np.sin(np.pi * pts[:, 0:1]) + 0.03 * pts[:, 1:2])
            .repeat(block_size, axis=1)
            .ravel()
            .astype(dtype)
        )
        coeffs = {u_idx: u_arr}

    # Sample corner, edge, face, and interior nodes
    dist_center = np.linalg.norm(pts - 0.5, axis=1)
    sample_nodes = sorted(
        {
            0,
            n_nodes - 1,
            int(np.argmin(dist_center)),
            n_nodes // 4,
            n_nodes // 2,
            (3 * n_nodes) // 4,
        }
    )

    with MeshGPU(
        coords,
        cdm,
        dofmap,
        num_dofs=n_nodes,
        block_size=block_size,
        scalar_type=scalar_type,  # type: ignore[arg-type]
    ) as mesh:
        bd_all = op_bd.apply_numpy(mesh, coeff_arrays=coeffs).reshape(
            n_nodes, block_size, block_size
        )
        act_coeffs = None
        if u_state is not None:
            act_u_idx = next(i for i, c in enumerate(op_act.form_spec.coefficients) if c == u_state)
            act_coeffs = {act_u_idx: coeffs[u_idx]}  # type: ignore[index]

        rtol = 1e-11 if scalar_type == "float64" else 1e-4
        atol = 1e-11 if scalar_type == "float64" else 1e-4
        for node in sample_nodes:
            ref_blk = np.empty((block_size, block_size), dtype=dtype)
            for col in range(block_size):
                e_vec = np.zeros(n_dofs, dtype=dtype)
                e_vec[node * block_size + col] = dtype(1.0)
                y_col = op_act.apply_numpy(mesh, x=e_vec, coeff_arrays=act_coeffs)
                ref_blk[:, col] = y_col[node * block_size : (node + 1) * block_size]
            np.testing.assert_allclose(bd_all[node], ref_blk, rtol=rtol, atol=atol)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("degree", "block_size", "scalar_type", "form_kind"),
    [
        (2, 1, "float64", "mass"),
        (2, 1, "float32", "mass"),
        (3, 3, "float64", "mass"),
        (2, 3, "float64", "grad"),
        (3, 3, "float32", "grad"),
        (2, 1, "float64", "mixed"),
        (2, 3, "float32", "mixed"),
    ],
)
def test_3d_hex_residual_and_pure_value_zero_spills_and_parity(
    degree: int,
    block_size: int,
    scalar_type: str,
    form_kind: str,
) -> None:
    """Verify 3D fused-z, pure-value, and mixed Stage 4 paths match 1TPC with 0 B spills."""
    coords, cdm = _unit_cube_hexes(2, 2, 2, distort=True)
    el = basix.ufl.element("Lagrange", "hexahedron", degree, shape=(block_size,))
    be = basix.ufl.element("Lagrange", "hexahedron", degree).basix_element
    dofmap, pts = _build_element_dofmap(coords, cdm, be, coord_degree=1)
    n_nodes = pts.shape[0]
    n_dofs = n_nodes * block_size
    dtype = np.float64 if scalar_type == "float64" else np.float32

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(dom, el)
    w, v = ufl.Coefficient(V), ufl.TestFunction(V)
    dx = ufl.dx(metadata={"quadrature_degree": 2 * degree})
    if form_kind == "mass":
        F = ufl.inner(w, v) * dx
    elif form_kind == "grad":
        F = ufl.inner(ufl.grad(w), ufl.grad(v)) * dx
    else:
        F = (ufl.inner(ufl.grad(w), ufl.grad(v)) + 0.7 * ufl.inner(w, v)) * dx

    op_sf = compile_form(
        F,
        mode="residual",
        scalar_type=scalar_type,  # type: ignore[arg-type]
        strategy=ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
        warn_on_spills=True,
    )
    assert op_sf.compiled.stats.local_size_bytes == 0, op_sf.compiled.stats.summary()
    if form_kind == "grad" and block_size > 1:
        assert "tx_z_" in op_sf.source
    if form_kind == "mass":
        assert "s_2d_1[" in op_sf.source and "s_2d_2[" not in op_sf.source

    op_ref = compile_form(
        F,
        mode="residual",
        scalar_type=scalar_type,  # type: ignore[arg-type]
        strategy=ExecutionStrategy.ONE_THREAD_PER_CELL,
        warn_on_spills=False,
    )

    rng = np.random.default_rng(700 + degree * 10 + block_size)
    w_arr = rng.standard_normal(n_dofs).astype(dtype)
    with MeshGPU(
        coords,
        cdm,
        dofmap,
        num_dofs=n_nodes,
        block_size=block_size,
        scalar_type=scalar_type,  # type: ignore[arg-type]
    ) as mesh:
        y_sf = op_sf.apply_numpy(mesh, coeff_arrays={0: w_arr})
        y_ref = op_ref.apply_numpy(mesh, coeff_arrays={0: w_arr})

    rtol = 1e-11 if scalar_type == "float64" else 1e-4
    atol = 1e-11 if scalar_type == "float64" else 1e-4
    np.testing.assert_allclose(y_sf, y_ref, rtol=rtol, atol=atol)
