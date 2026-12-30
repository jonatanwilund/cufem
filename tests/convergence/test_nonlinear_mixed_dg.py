"""Step 8 GPU tests: Nonlinear SNES, 3D Neo-Hookean, Stokes MatNest, Robin ds, and SIPG DG."""

from __future__ import annotations

import basix
import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU, compile_form  # noqa: E402
from cufem.petsc import BlockMatShell, MatShell, SNESProblem  # noqa: E402
from tests.correctness.test_petsc_matshell import _boundary_dofs_box  # noqa: E402
from tests.correctness.test_simplex_mvp import (  # noqa: E402
    _build_lagrange_dofmap,
    _unit_cube_tets,
    _unit_square_triangles,
)


def _extract_mesh_facets(
    coord_dm: npt.NDArray[np.int32],
    cell_type: basix.CellType,
) -> tuple[npt.NDArray[np.int32], npt.NDArray[np.int32]]:
    """Classify all mesh facets into exterior (N_ext, 2) and interior (N_int, 4) entity lists."""
    tdim = len(basix.topology(cell_type)) - 1
    ftop = basix.topology(cell_type)[tdim - 1]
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
    return np.array(ext_list, dtype=np.int32), np.array(int_list, dtype=np.int32)


def _check_taylor_order2(prob: SNESProblem, u0_np: np.ndarray, du_np: np.ndarray) -> float:
    """Verify ||F(u + h du) - F(u) - h J(u) du|| = O(h^2) on GPU."""
    u0 = prob.create_vec()
    uh = prob.create_vec()
    du = prob.create_vec()
    f0 = prob.create_vec()
    fh = prob.create_vec()
    jdu = prob.create_vec()
    try:
        u0.setArray(u0_np)
        du.setArray(du_np)
        prob.evaluate_residual(u0, f0)
        prob.evaluate_jacobian_action(u0, du, jdu)
        f0_np = f0.getArray(readonly=True).copy()
        jdu_np = jdu.getArray(readonly=True).copy()

        errs: list[float] = []
        hs = [1e-2, 5e-3, 2.5e-3]
        for h in hs:
            uh.setArray(u0_np + h * du_np)
            prob.evaluate_residual(uh, fh)
            rem = fh.getArray(readonly=True) - f0_np - h * jdu_np
            errs.append(float(np.linalg.norm(rem)))
        rate = float(np.log2(errs[0] / errs[1]))
        rate2 = float(np.log2(errs[1] / errs[2]))
        return min(rate, rate2)
    finally:
        for vec in (u0, uh, du, f0, fh, jdu):
            vec.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_nonlinear_plaplacian_taylor_and_snes_solve() -> None:
    """Verify exact GPU Jacobian (2nd-order Taylor) and full Newton-Krylov SNES solve."""
    coords, coord_dm = _unit_square_triangles(5, 5)
    ct = basix.CellType.triangle
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=2)
    n_dofs = dof_coords.shape[0]
    bc_dofs = _boundary_dofs_box(dof_coords)

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 2))
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    eps = ufl.Constant(domain)
    # Regularized p-Laplacian (p=4): F(u; v) = int (eps + |grad u|^2) grad(u).grad(v) - 1*v dx
    grad_u = ufl.grad(u)
    F = ((eps + ufl.inner(grad_u, grad_u)) * ufl.inner(grad_u, ufl.grad(v)) - 2.0 * v) * ufl.dx

    g_bc = 0.25 * dof_coords[:, 0] + 0.1 * dof_coords[:, 1]
    opts = CompileOptions()

    with (
        MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc_dofs) as mesh,
        SNESProblem(F, u, mesh, g_bc=g_bc, constants=[0.5], compile_options=opts) as prob,
    ):
        assert prob.residual_op.compiled.stats.local_size_bytes == 0
        assert prob.jac_action_op.compiled.stats.local_size_bytes == 0
        assert prob.jac_diag_op.compiled.stats.local_size_bytes == 0

        # 1. Exact 2nd-order Taylor verification of matrix-free GPU Jacobian
        #    (tangent perturbation du vanishes on Dirichlet BC DOFs)
        rng = np.random.default_rng(12)
        u0 = rng.standard_normal(n_dofs)
        u0[bc_dofs] = g_bc[bc_dofs]
        du = rng.standard_normal(n_dofs)
        du[bc_dofs] = 0.0
        rate = _check_taylor_order2(prob, u0, du)
        assert rate > 1.95, f"Expected 2nd-order Taylor convergence, got {rate:.3f}"

        # 2. Full GPU-resident Newton-Krylov SNES solve (newtonls + CG + Jacobi)
        snes = prob.snes
        snes.setType(PETSc.SNES.Type.NEWTONLS)
        snes.setTolerances(rtol=1e-10, atol=1e-11, max_it=30)
        ksp = snes.getKSP()
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        ksp.setTolerances(rtol=1e-9, max_it=400)

        u_sol = prob.create_vec()
        u_sol.setArray(g_bc)
        snes.solve(None, u_sol)
        assert snes.getConvergedReason() > 0, f"SNES failed: {snes.getConvergedReason()}"
        assert snes.getIterationNumber() <= 10

        # Verify residual norm and Dirichlet BCs
        r_check = prob.create_vec()
        prob.evaluate_residual(u_sol, r_check)
        assert r_check.norm() < 1e-9
        sol_np = u_sol.getArray(readonly=True)
        np.testing.assert_allclose(sol_np[bc_dofs], g_bc[bc_dofs], atol=1e-12)

        r_check.destroy()
        u_sol.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_3d_neohookean_hyperelasticity_taylor() -> None:
    """Verify exact GPU Jacobian on 3D finite-strain Neo-Hookean hyperelasticity."""
    coords, coord_dm = _unit_cube_tets(2, 2, 2)
    ct = basix.CellType.tetrahedron
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=1)
    n_scalar = dof_coords.shape[0]
    bs = 3
    n_total = n_scalar * bs

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    mu = ufl.Constant(domain)
    lam = ufl.Constant(domain)

    # Compressible Neo-Hookean stored energy Psi(F)
    I_mat = ufl.Identity(3)
    F_def = I_mat + ufl.grad(u)
    C_mat = F_def.T * F_def
    Ic = ufl.tr(C_mat)
    J_det = ufl.det(F_def)
    psi = (mu / 2.0) * (Ic - 3.0) - mu * ufl.ln(J_det) + (lam / 2.0) * (ufl.ln(J_det) ** 2)
    F_res = ufl.derivative(psi * ufl.dx, u, v)

    with (
        MeshGPU(coords, coord_dm, dofmap, num_dofs=n_scalar, block_size=bs) as mesh,
        SNESProblem(
            F_res,
            u,
            mesh,
            constants=[1.2, 2.5],
            compile_options=CompileOptions(warn_on_spills=False),
        ) as prob,
    ):
        rng = np.random.default_rng(44)
        # Small physical displacement so det(I + grad u) > 0 everywhere
        u0 = 0.05 * rng.standard_normal(n_total)
        du = 0.05 * rng.standard_normal(n_total)
        rate = _check_taylor_order2(prob, u0, du)
        assert rate > 1.95, f"Expected 2nd-order Taylor for 3D Neo-Hookean, got {rate:.3f}"


@pytest.mark.gpu
@pytest.mark.petsc
def test_taylor_hood_stokes_matnest() -> None:
    """Verify mixed P2-P1 Taylor-Hood Stokes compiled into a GPU-resident PETSc MatNest."""
    # Use exact unit-square triangulation so _boundary_dofs_box selects 100% of dOmega
    xs = np.linspace(0.0, 1.0, 5)
    gx, gy = np.meshgrid(xs, xs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()])
    _, coord_dm = _unit_square_triangles(4, 4)
    ct = basix.CellType.triangle
    dm_u, coords_u = _build_lagrange_dofmap(coords, coord_dm, ct, degree=2)
    dm_p, coords_p = _build_lagrange_dofmap(coords, coord_dm, ct, degree=1)
    n_u_scalar = coords_u.shape[0]
    n_p = coords_p.shape[0]
    bc_u_scalar = _boundary_dofs_box(coords_u)
    # Apply Dirichlet velocity BCs to both components (vx, vy)
    bc_u = np.concatenate([bc_u_scalar * 2, bc_u_scalar * 2 + 1]).astype(np.int32)

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    el_u = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,))
    el_p = basix.ufl.element("Lagrange", "triangle", 1)
    W = ufl.FunctionSpace(domain, basix.ufl.mixed_element([el_u, el_p]))
    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) - p * ufl.div(v) - q * ufl.div(u)) * ufl.dx

    opts = CompileOptions()
    with (
        MeshGPU(coords, coord_dm, dm_u, num_dofs=n_u_scalar, block_size=2, bc_dofs=bc_u) as mesh_u,
        MeshGPU(coords, coord_dm, dm_p, num_dofs=n_p, block_size=1) as mesh_p,
        BlockMatShell(a, [mesh_u, mesh_p], compile_options=opts) as blk,
    ):
        assert blk.sub_shells[0][0] is not None
        assert blk.sub_shells[0][1] is not None
        assert blk.sub_shells[1][0] is not None
        assert blk.sub_shells[1][1] is None
        assert len(blk.get_fieldsplit_is()) == 2

        # Verify symmetry of the entire mixed saddle-point MatNest on GPU: <A z1, z2> == <z1, A z2>
        z1 = blk.create_nest_vec()
        z2 = blk.create_nest_vec()
        y1 = blk.create_nest_vec()
        y2 = blk.create_nest_vec()

        rng = np.random.default_rng(88)
        for v_nest in (z1, z2):
            subs = v_nest.getNestSubVecs()
            subs[0].setArray(rng.standard_normal(mesh_u.total_dofs))
            subs[1].setArray(rng.standard_normal(mesh_p.total_dofs))

        blk.mat.mult(z1, y1)
        blk.mat.mult(z2, y2)
        np.testing.assert_allclose(y1.dot(z2), z1.dot(y2), rtol=1e-12)

        # Verify constant pressure mode has zero gradient coupling into interior velocity DOFs
        z_const_p = blk.create_nest_vec()
        subs_cp = z_const_p.getNestSubVecs()
        subs_cp[0].set(0.0)
        subs_cp[1].set(1.0)
        blk.mat.mult(z_const_p, y1)
        y1_u = y1.getNestSubVecs()[0].getArray(readonly=True)
        np.testing.assert_allclose(y1_u, 0.0, atol=1e-12)

        for v_nest in (z1, z2, y1, y2, z_const_p):
            v_nest.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_robin_exterior_facet_and_sipg_dg_poisson() -> None:
    """Verify ds (Robin BC) and dS + ds + dx (SIPG DG Poisson) on GPU."""
    # 1. Exact exterior facet Robin integral check: int_{dOmega} 3.0 * u * v ds on unit square
    coords_sq = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], dtype=np.float64)
    dm_sq = np.array([[0, 1, 3], [0, 3, 2]], dtype=np.int32)
    ext_sq, _ = _extract_mesh_facets(dm_sq, basix.CellType.triangle)
    assert ext_sq.shape[0] == 4  # 4 boundary edges of unit square, total perimeter = 4.0

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V1 = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1))
    u1, v1 = ufl.TrialFunction(V1), ufl.TestFunction(V1)
    a_robin = (3.0 * u1 * v1) * ufl.ds
    opts = CompileOptions()
    op_robin = compile_form(a_robin, mode="action", compile_options=opts)

    with MeshGPU(coords_sq, dm_sq, dm_sq, num_dofs=4) as mesh_sq:
        mesh_sq.set_exterior_facets(ext_sq)
        ones = np.ones(4, dtype=np.float64)
        y_rob = op_robin.apply_numpy(mesh_sq, ones)
        # int_{dOmega} 3.0 * 1 * 1 ds = 3.0 * perimeter(4.0) = 12.0
        np.testing.assert_allclose(np.sum(y_rob), 12.0, rtol=1e-12)

    # 2. Full Symmetric Interior Penalty Galerkin (SIPG) DG1 Poisson: dx + dS + ds!
    coords, coord_dm = _unit_square_triangles(4, 4)
    ext_f, int_f = _extract_mesh_facets(coord_dm, basix.CellType.triangle)
    n_cells = coord_dm.shape[0]
    # DG1 has 3 disjoint DOFs per triangle
    dg_dm = np.arange(n_cells * 3, dtype=np.int32).reshape(n_cells, 3)
    n_dg_dofs = n_cells * 3

    V_dg = ufl.FunctionSpace(dom, basix.ufl.element("DG", "triangle", 1))
    ud, vd = ufl.TrialFunction(V_dg), ufl.TestFunction(V_dg)
    n = ufl.FacetNormal(dom)
    gamma = ufl.Constant(dom)  # Penalty parameter
    # SIPG bilinear form for -Delta u = 0 with Nitsche weak Dirichlet BCs on ds
    a_sipg = (
        ufl.inner(ufl.grad(ud), ufl.grad(vd)) * ufl.dx
        - ufl.inner(ufl.avg(ufl.grad(ud)), ufl.jump(vd, n)) * ufl.dS
        - ufl.inner(ufl.jump(ud, n), ufl.avg(ufl.grad(vd))) * ufl.dS
        + gamma * ufl.inner(ufl.jump(ud), ufl.jump(vd)) * ufl.dS
        - ufl.inner(ufl.grad(ud), n) * vd * ufl.ds
        - ufl.inner(ufl.grad(vd), n) * ud * ufl.ds
        + gamma * ud * vd * ufl.ds
    )
    # Exact linear solution u_exact = 1.0 + 2.0 x - 3.0 y (harmonic: -Delta u = 0!)
    # Nitsche RHS L(v) = int_{ds} (-grad(v).n * g + gamma * g * v) ds
    g_coeff = ufl.Coefficient(V_dg)
    L_sipg = (-ufl.inner(ufl.grad(vd), n) * g_coeff + gamma * g_coeff * vd) * ufl.ds

    # Physical coordinates of every DG1 DOF (3 vertices per cell)
    dg_coords = coords[coord_dm].reshape(n_dg_dofs, 2)
    u_exact = 1.0 + 2.0 * dg_coords[:, 0] - 3.0 * dg_coords[:, 1]
    gamma_val = 40.0

    op_rhs = compile_form(L_sipg, mode="residual", compile_options=opts)

    with (
        MeshGPU(coords, coord_dm, dg_dm, num_dofs=n_dg_dofs) as mesh_dg,
        MatShell(
            a_sipg,
            mesh_dg,
            constants=[gamma_val],
            compile_diagonal=False,
            compile_options=opts,
        ) as shell_dg,
    ):
        mesh_dg.set_exterior_facets(ext_f)
        mesh_dg.set_interior_facets(int_f)

        # Verify SIPG symmetry: <A x, y> == <x, A y>
        x_v, y_v = shell_dg.create_vecs()
        z_v = shell_dg.create_vecs()[0]
        rng = np.random.default_rng(101)
        x_v.setArray(rng.standard_normal(n_dg_dofs))
        z_v.setArray(rng.standard_normal(n_dg_dofs))
        shell_dg.mat.mult(x_v, y_v)
        lhs = y_v.dot(z_v)
        shell_dg.mat.mult(z_v, y_v)
        rhs = x_v.dot(y_v)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-12)

        # Solve SIPG system on GPU with PETSc CG -> must recover exact linear u_exact!
        b_np = op_rhs.apply_numpy(mesh_dg, coeff_arrays={0: u_exact}, constants=[gamma_val])
        b_v = shell_dg.create_vecs()[0]
        b_v.setArray(b_np)
        x_v.zeroEntries()

        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp.setOperators(shell_dg.mat)
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.getPC().setType(PETSc.PC.Type.NONE)
        ksp.setTolerances(rtol=1e-12, atol=1e-13, max_it=1000)
        ksp.setUp()
        ksp.solve(b_v, x_v)
        assert ksp.getConvergedReason() > 0, f"SIPG CG failed: {ksp.getConvergedReason()}"

        u_sol = x_v.getArray(readonly=True)
        np.testing.assert_allclose(u_sol, u_exact, rtol=1e-9, atol=1e-9)

        ksp.destroy()
        x_v.destroy()
        y_v.destroy()
        z_v.destroy()
        b_v.destroy()
