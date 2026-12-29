"""GPU-resident PETSc TS (TSProblem) correctness, convergence & IMEX tests."""

from __future__ import annotations

from pathlib import Path

import basix.ufl
import numpy as np
import pytest
import ufl

from cufem import CompileOptions, MeshGPU
from cufem.petsc import TSProblem
from tests.correctness.test_euler_forms import _extract_ext_and_int_facets, _has_petsc_cuda
from tests.correctness.test_simplex_mvp import _unit_square_triangles

pytestmark = pytest.mark.skipif(
    not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable"
)


def _rect_mesh(
    nx: int,
    ny: int,
    cell_name: str,
    *,
    lx: float = 1.0,
    ly: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Axis-aligned structured [0, lx] x [0, ly] mesh (exact boundary coordinates)."""
    xs = np.linspace(0.0, lx, nx + 1)
    ys = np.linspace(0.0, ly, ny + 1)
    gx, gy = np.meshgrid(xs, ys, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel()]).astype(np.float64)
    cells: list[list[int]] = []
    for i in range(nx):
        for j in range(ny):
            v00 = i * (ny + 1) + j
            v10 = (i + 1) * (ny + 1) + j
            v01 = i * (ny + 1) + (j + 1)
            v11 = (i + 1) * (ny + 1) + (j + 1)
            if cell_name == "triangle":
                cells.append([v00, v10, v11])
                cells.append([v00, v11, v01])
            else:
                cells.append([v00, v10, v01, v11])
    return coords, np.array(cells, dtype=np.int32)


def test_ts_nonlinear_dae_ijacobian_taylor_and_block_diagonal() -> None:
    """Exact shifted IJacobian Taylor check & multi-vector (u, u_dot) BlockJacobiPC."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _unit_square_triangles(4, 3)
    ext_f, _ = _extract_ext_and_int_facets(cells, "triangle")
    n_nodes = coords.shape[0]
    n_dofs = n_nodes * 2

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    u = ufl.Coefficient(V)
    udot = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    t_c = ufl.Constant(dom)
    kappa = ufl.Constant(dom)

    # Nonlinear mass matrix (1 + 0.5 |u|^2) * udot -> IJacobian depends on BOTH u and udot!
    coupling = ufl.as_vector([u[0] * u[1], -u[0] * u[0] + 0.5 * u[1]])
    F = (
        (
            (1.0 + 0.5 * ufl.inner(u, u)) * ufl.inner(udot, v)
            + kappa * ufl.inner(ufl.grad(u), ufl.grad(v))
            + (1.0 + t_c) * ufl.inner(coupling, v)
        )
        * ufl.dx(metadata={"quadrature_degree": 4})
        + (2.0 * ufl.inner(u, v)) * ufl.ds(metadata={"quadrature_degree": 3})
    )

    opts = CompileOptions()
    with MeshGPU(coords, cells, cells, block_size=2) as mesh:
        mesh.set_exterior_facets(ext_f)
        with TSProblem(
            F,
            u,
            udot,
            mesh,
            time_constant=t_c,
            constants={kappa: 0.35},
            compile_options=opts,
        ) as prob:
            pc = PETSc.PC().create(PETSc.COMM_SELF)
            pc.setOperators(prob.jac_mat, prob.jac_mat)
            bj = prob.attach_block_jacobi(pc)

            for op in (prob.ifunction_op, prob.ijac_action_op, prob.ijac_diag_op, bj.block_diag_op):
                for sub in (op, *op.extra_operators):
                    assert sub.compiled.stats.local_size_bytes == 0

            rng = np.random.default_rng(17)
            u_np = rng.standard_normal(n_dofs)
            ud_np = rng.standard_normal(n_dofs)
            dx_np = rng.standard_normal(n_dofs)

            u_v = prob.create_vec()
            ud_v = prob.create_vec()
            dx_v = prob.create_vec()
            f0_v = prob.create_vec()
            f1_v = prob.create_vec()
            jdx_v = prob.create_vec()
            diag_v = prob.create_vec()
            u_p = prob.create_vec()
            ud_p = prob.create_vec()

            try:
                u_v.setArray(u_np)
                ud_v.setArray(ud_np)
                dx_v.setArray(dx_np)

                # 1. Second-order Taylor check across two (t, shift) pairs
                for t_val, shift_val in ((0.25, 1.5), (1.3, 7.25)):
                    dx_v.setArray(dx_np)
                    prob.evaluate_ifunction(t_val, u_v, ud_v, f0_v)
                    prob.evaluate_ijacobian_action(t_val, u_v, ud_v, shift_val, dx_v, jdx_v)
                    f0_arr = f0_v.getArray(readonly=True).copy()
                    jdx_arr = jdx_v.getArray(readonly=True).copy()

                    errs = []
                    for eps_h in (1e-3, 5e-4, 2.5e-4):
                        u_p.setArray(u_np + eps_h * dx_np)
                        ud_p.setArray(ud_np + eps_h * shift_val * dx_np)
                        prob.evaluate_ifunction(t_val, u_p, ud_p, f1_v)
                        f1_arr = f1_v.getArray(readonly=True).copy()
                        errs.append(float(np.linalg.norm(f1_arr - f0_arr - eps_h * jdx_arr)))
                    assert errs[0] / errs[1] > 3.8
                    assert errs[1] / errs[2] > 3.8

                    # 2. Verify scalar diagonal & BlockJacobiPC inverse refresh for each shift
                    prob.jac_mat.getDiagonal(diag_v)
                    diag_np = diag_v.getArray(readonly=True).copy()
                    pc.setUp()
                    # Check pc.apply(col_block_e) recovers exact inverse of nodal 2x2 block
                    for node_i in (0, 5, n_nodes - 1):
                        blk_ref = np.zeros((2, 2))
                        for c in range(2):
                            e_arr = np.zeros(n_dofs)
                            e_arr[node_i * 2 + c] = 1.0
                            dx_v.setArray(e_arr)
                            prob.jac_mat.mult(dx_v, jdx_v)
                            col = jdx_v.getArray(readonly=True).copy()
                            np.testing.assert_allclose(
                                diag_np[node_i * 2 + c], col[node_i * 2 + c], rtol=1e-12, atol=1e-12
                            )
                            blk_ref[:, c] = col[node_i * 2 : node_i * 2 + 2]
                        # Apply block Jacobi to e_{node_i, c} -> must equal (blk_ref^{-1})[:, c]
                        blk_inv_ref = np.linalg.inv(blk_ref)
                        for c in range(2):
                            e_arr = np.zeros(n_dofs)
                            e_arr[node_i * 2 + c] = 1.0
                            dx_v.setArray(e_arr)
                            pc.apply(dx_v, jdx_v)
                            out = jdx_v.getArray(readonly=True).copy()
                            np.testing.assert_allclose(
                                out[node_i * 2 : node_i * 2 + 2],
                                blk_inv_ref[:, c],
                                rtol=1e-12,
                                atol=1e-12,
                            )
            finally:
                pc.destroy()
                for vec in (u_v, ud_v, dx_v, f0_v, f1_v, jdx_v, diag_v, u_p, ud_p):
                    vec.destroy()


@pytest.mark.parametrize(
    ("cell_name", "ts_type", "bdf_order"),
    [
        ("triangle", "bdf", 2),
        ("triangle", "cn", 2),
        ("triangle", "beuler", 1),
        ("triangle", "rosw", 2),
        ("triangle", "arkimex", 2),
        ("quadrilateral", "bdf", 2),
    ],
)
def test_ts_heat_equation_integrators_and_temporal_order(
    cell_name: str, ts_type: str, bdf_order: int) -> None:
    """2D heat equation with time_constant forcing across BDF2/CN/BEULER/ROSW/ARKIMEX."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    # Exact solution: u(x, y, t) = exp(-alpha * t) * sin(pi x) * sin(pi y)
    # du/dt - nu * Delta(u) = (2 * nu * pi^2 - alpha) * u_exact(x, y, t)
    nu = 0.05
    alpha = 0.8
    t_end = 0.4

    coords, cells = _rect_mesh(12, 12, cell_name)
    x_c, y_c = coords[:, 0], coords[:, 1]
    bc_dofs = np.where(
        (x_c < 1e-12) | (x_c > 1.0 - 1e-12) | (y_c < 1e-12) | (y_c > 1.0 - 1e-12)
    )[0].astype(np.int32)

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_name, 1))
    u = ufl.Coefficient(V)
    udot = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    t_c = ufl.Constant(dom)
    x_ufl = ufl.SpatialCoordinate(dom)

    src_coeff = 2.0 * nu * np.pi * np.pi - alpha
    f_rhs = (
        src_coeff * ufl.exp(-alpha * t_c) * ufl.sin(np.pi * x_ufl[0]) * ufl.sin(np.pi * x_ufl[1])
    )
    F = (udot * v + nu * ufl.inner(ufl.grad(u), ufl.grad(v)) - f_rhs * v) * ufl.dx(
        metadata={"quadrature_degree": 4}
    )

    u0 = np.sin(np.pi * x_c) * np.sin(np.pi * y_c)
    u0[bc_dofs] = 0.0
    u_exact_end = np.exp(-alpha * t_end) * u0

    opts = CompileOptions()
    with (
        MeshGPU(coords, cells, cells, bc_dofs=bc_dofs) as mesh,
        TSProblem(
            F,
            u,
            udot,
            mesh,
            time_constant=t_c,
            ts_type=ts_type,
            bdf_order=bdf_order,
            adapt_type="none",
            compile_options=opts,
        ) as prob,
    ):
        ksp = prob.ksp
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=300)
        prob.snes.setTolerances(rtol=1e-10, atol=1e-12, max_it=15)

        u_vec = prob.create_vec()
        try:
            u_vec.setArray(u0)
            prob.ts.setTime(0.0)
            prob.ts.setMaxTime(t_end)
            prob.ts.setTimeStep(0.04)
            prob.ts.solve(u_vec)
            assert prob.ts.getConvergedReason() > 0
            u_num = u_vec.getArray(readonly=True).copy()
            err = float(np.linalg.norm(u_num - u_exact_end) / np.linalg.norm(u_exact_end))
            # Spatial P1 error on 12x12 is ~1e-2; temporal error should be well below 3e-2
            tol = 4e-2 if ts_type == "beuler" else 2.5e-2
            assert err < tol, f"{ts_type} ({cell_name}) relative L2 error too large: {err:.3e}"
        finally:
            u_vec.destroy()

    # Verify O(dt^2) temporal convergence for BDF2 and CN using a spatially exact linear mode
    if cell_name == "triangle" and ts_type in ("bdf", "cn"):
        # Spatially constant (zero-gradient) ODE mode on Neumann domain: u'(t) = -2 u(t)
        # P1 space reproduces constants EXACTLY -> pure temporal error!
        F_ode = (udot * v + 2.0 * u * v) * ufl.dx
        errs_t: list[float] = []
        with MeshGPU(coords, cells, cells) as mesh_n:
            for dt_val in (0.05, 0.025, 0.0125):
                with TSProblem(
                    F_ode,
                    u,
                    udot,
                    mesh_n,
                    ts_type=ts_type,
                    bdf_order=2,
                    adapt_type="none",
                    compile_options=opts,
                ) as prob_n:
                    prob_n.ksp.setType(PETSc.KSP.Type.CG)
                    prob_n.ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                    prob_n.ksp.setTolerances(rtol=1e-12, atol=1e-14, max_it=200)
                    prob_n.snes.setTolerances(rtol=1e-11, atol=1e-13, max_it=10)
                    u_v = prob_n.create_vec()
                    try:
                        u_v.set(1.0)
                        prob_n.ts.setTime(0.0)
                        prob_n.ts.setMaxTime(1.0)
                        prob_n.ts.setTimeStep(dt_val)
                        prob_n.ts.solve(u_v)
                        val = float(np.mean(u_v.getArray(readonly=True)))
                        errs_t.append(abs(val - np.exp(-2.0)))
                    finally:
                        u_v.destroy()
        rate = np.log2(errs_t[1] / errs_t[2])
        assert rate > 1.85, f"Expected O(dt^2) for {ts_type}, got rate={rate:.2f} ({errs_t})"


def test_ts_imex_split_arkimex() -> None:
    """IMEX ARKIMEX splitting with identity mass (DG0 normalized by cell volume)."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    # Uniform 4x4 quad mesh -> each DG0 cell has area A_K = 1/16 -> dividing by A_K gives M = I!
    # Stiff implicit decay + explicit linear forcing: u_t + 5*u = 2*u + (3 + 0.5*t)
    # Exact ODE: u_t + 3*u = 3 + 0.5*t, u(0) = 1.0 -> u(t) = (17/18) + (1/6)*t + (1/18)*exp(-3*t)
    coords, cells = _rect_mesh(4, 4, "quadrilateral")
    n_cells = cells.shape[0]
    dg0_dm = np.arange(n_cells, dtype=np.int32)[:, None]
    inv_area = float(n_cells)
    t_end = 0.5

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("DG", "quadrilateral", 0))
    u = ufl.Coefficient(V)
    udot = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    t_c = ufl.Constant(dom)

    F_imp = inv_area * (udot + 5.0 * u) * v * ufl.dx
    G_exp = inv_area * (2.0 * u + 3.0 + 0.5 * t_c) * v * ufl.dx

    u_exact_end = 17.0 / 18.0 + (1.0 / 6.0) * t_end + (1.0 / 18.0) * np.exp(-3.0 * t_end)

    opts = CompileOptions()
    with (
        MeshGPU(coords, cells, dg0_dm, num_dofs=n_cells) as mesh,
        TSProblem(
            F_imp,
            u,
            udot,
            mesh,
            rhs_form=G_exp,
            time_constant=t_c,
            ts_type="arkimex",
            adapt_type="none",
            compile_options=opts,
        ) as prob,
    ):
        prob.ksp.setType(PETSc.KSP.Type.CG)
        prob.ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        prob.ksp.setTolerances(rtol=1e-12, atol=1e-14, max_it=50)
        prob.snes.setTolerances(rtol=1e-11, atol=1e-13, max_it=10)

        u_vec = prob.create_vec()
        try:
            u_vec.set(1.0)
            prob.ts.setTime(0.0)
            prob.ts.setMaxTime(t_end)
            prob.ts.setTimeStep(0.025)
            prob.ts.solve(u_vec)
            assert prob.ts.getConvergedReason() > 0
            u_num = u_vec.getArray(readonly=True).copy()
            np.testing.assert_allclose(u_num, u_exact_end, rtol=1e-5, atol=1e-6)
        finally:
            u_vec.destroy()


def test_ts_coupled_weak_euler_bdf2_and_bjacobi() -> None:
    """End-to-end 2D weak-BC Euler Sod shock-tube driven by TSProblem + BlockJacobiPC."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    gamma = 1.4
    nx, ny = 24, 4
    coords, cells = _rect_mesh(nx, ny, "triangle", lx=1.0, ly=0.2)
    ext_f, _ = _extract_ext_and_int_facets(cells, "triangle")
    n_nodes = coords.shape[0]
    n_cells = cells.shape[0]
    h_min = 1.0 / nx

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V_U = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1, shape=(4,)))
    V_eps = ufl.FunctionSpace(dom, basix.ufl.element("DG", "triangle", 0))

    U = ufl.Coefficient(V_U)
    U_dot = ufl.Coefficient(V_U)
    U_b = ufl.Coefficient(V_U)
    eps_c = ufl.Coefficient(V_eps)
    W = ufl.TestFunction(V_U)
    lam_c = ufl.Constant(dom)
    n = ufl.FacetNormal(dom)

    def euler_flux(q: ufl.Coefficient) -> ufl.tensors.ListTensor:
        rho, mx, my, E = q[0], q[1], q[2], q[3]
        uv, vv = mx / rho, my / rho
        p = (gamma - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho)
        return ufl.as_matrix(
            [
                [mx, my],
                [mx * uv + p, mx * vv],
                [my * uv, my * vv + p],
                [(E + p) * uv, (E + p) * vv],
            ]
        )

    F_u = euler_flux(U)
    F_b = euler_flux(U_b)
    p_u = (gamma - 1.0) * (U[3] - 0.5 * (U[1] * U[1] + U[2] * U[2]) / U[0])
    Fn_wall = ufl.as_vector([0.0, p_u * n[0], p_u * n[1], 0.0])
    Fn_far = 0.5 * (F_u * n + F_b * n) + 0.5 * lam_c * (U - U_b)
    Fn_bc = ufl.as_vector(
        [ufl.conditional(ufl.gt(abs(n[1]), 0.5), Fn_wall[k], Fn_far[k]) for k in range(4)]
    )

    dx_q = ufl.dx(metadata={"quadrature_degree": 3})
    ds_q = ufl.ds(metadata={"quadrature_degree": 3})
    F_euler = (
        ufl.inner(U_dot, W)
        - ufl.inner(F_u, ufl.grad(W))
        + eps_c * ufl.inner(ufl.grad(U), ufl.grad(W))
    ) * dx_q + ufl.inner(Fn_bc, W) * ds_q

    x_c = coords[:, 0]
    rho0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.125, 0.5625))
    p0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.1, 0.55))
    U0 = np.column_stack([rho0, np.zeros(n_nodes), np.zeros(n_nodes), p0 / (gamma - 1.0)])
    dg0_dm = np.arange(n_cells, dtype=np.int32)[:, None]
    eps0 = np.full(n_cells, 0.5 * h_min * np.sqrt(gamma), dtype=np.float64)

    opts = CompileOptions()
    with MeshGPU(coords, cells, cells, block_size=4) as mesh:
        mesh.set_exterior_facets(ext_f)
        with TSProblem(
            F_euler,
            U,
            U_dot,
            mesh,
            coeff_arrays={U_b: U0.ravel(), eps_c: eps0},
            coeff_dofmaps={eps_c: dg0_dm},
            constants={lam_c: float(np.sqrt(gamma))},
            ts_type="bdf",
            bdf_order=2,
            adapt_type="none",
            compile_options=opts,
        ) as prob:
            prob.snes.setTolerances(rtol=1e-7, atol=1e-10, max_it=15)
            prob.snes.setUseEW(True)
            prob.ksp.setType(PETSc.KSP.Type.BCGS)
            prob.ksp.setTolerances(rtol=1e-4, atol=1e-12, max_it=100)
            bj = prob.attach_block_jacobi(prob.ksp.getPC())

            for op in (prob.ifunction_op, prob.ijac_action_op, prob.ijac_diag_op, bj.block_diag_op):
                for sub in (op, *op.extra_operators):
                    assert sub.compiled.stats.local_size_bytes == 0

            u_vec = prob.create_vec()
            try:
                u_vec.setArray(U0.ravel())
                prob.ts.setTime(0.0)
                prob.ts.setMaxTime(0.1)
                prob.ts.setTimeStep(1.0 * h_min / float(np.sqrt(gamma)))
                prob.ts.solve(u_vec)
                assert prob.ts.getConvergedReason() > 0

                U_end = u_vec.getArray(readonly=True).reshape(n_nodes, 4).copy()
                rho = U_end[:, 0]
                u_v = U_end[:, 1] / rho
                v_v = U_end[:, 2] / rho
                p = (gamma - 1.0) * (U_end[:, 3] - 0.5 * rho * (u_v * u_v + v_v * v_v))
                assert float(np.min(rho)) > 0.1
                assert float(np.min(p)) > 0.08
                # Shock & contact wave must have moved right (positive x-momentum at x=0.55)
                mid = np.argmin(np.abs(coords[:, 0] - 0.55) + np.abs(coords[:, 1] - 0.1))
                assert u_v[mid] > 0.4
            finally:
                u_vec.destroy()


@pytest.mark.gpu
def test_ts_autotune_multi_integral_quad_and_cache(tmp_path: Path) -> None:
    """TSProblem(autotune=True) tunes multi-integral Q1 forms with DG0 coeffs & caches."""
    PETSc = pytest.importorskip("petsc4py.PETSc")

    nx, ny = 8, 4
    coords, cells = _rect_mesh(nx, ny, "quadrilateral", lx=1.0, ly=0.2)
    ext_facets, _ = _extract_ext_and_int_facets(cells, "quadrilateral")
    n_nodes, n_cells = coords.shape[0], cells.shape[0]
    gamma = 1.4

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V_U = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(4,)))
    V_eps = ufl.FunctionSpace(domain, basix.ufl.element("DG", "quadrilateral", 0))
    U = ufl.Coefficient(V_U)
    U_dot = ufl.Coefficient(V_U)
    U_b = ufl.Coefficient(V_U)
    eps_c = ufl.Coefficient(V_eps)
    lam_c = ufl.Constant(domain)
    W = ufl.TestFunction(V_U)
    n_vec = ufl.FacetNormal(domain)

    def _flux(q: ufl.Coefficient) -> ufl.tensors.ListTensor:
        r, mx, my, E = q[0], q[1], q[2], q[3]
        ux, uy = mx / r, my / r
        p = (gamma - 1.0) * (E - 0.5 * (mx * mx + my * my) / r)
        return ufl.as_matrix(
            [
                [mx, my],
                [mx * ux + p, mx * uy],
                [my * ux, my * uy + p],
                [(E + p) * ux, (E + p) * uy],
            ]
        )

    F_u = _flux(U)
    F_b = _flux(U_b)
    p_u = (gamma - 1.0) * (U[3] - 0.5 * (U[1] * U[1] + U[2] * U[2]) / U[0])
    Fn_wall = ufl.as_vector([0.0, p_u * n_vec[0], p_u * n_vec[1], 0.0])
    Fn_far = 0.5 * (F_u * n_vec + F_b * n_vec) + 0.5 * lam_c * (U - U_b)
    is_wall = ufl.gt(abs(n_vec[1]), 0.5)
    Fn_bc = ufl.as_vector([ufl.conditional(is_wall, Fn_wall[k], Fn_far[k]) for k in range(4)])

    dx_q = ufl.dx(metadata={"quadrature_degree": 2})
    ds_q = ufl.ds(metadata={"quadrature_degree": 2})
    F_euler = (
        ufl.inner(U_dot, W)
        - ufl.inner(F_u, ufl.grad(W))
        + eps_c * ufl.inner(ufl.grad(U), ufl.grad(W))
    ) * dx_q + ufl.inner(Fn_bc, W) * ds_q

    rho0 = np.where(coords[:, 0] < 0.5, 1.0, 0.125)
    p0 = np.where(coords[:, 0] < 0.5, 1.0, 0.1)
    U0 = np.column_stack([rho0, np.zeros(n_nodes), np.zeros(n_nodes), p0 / (gamma - 1.0)])
    dg0_dm = np.arange(n_cells, dtype=np.int32)[:, None]
    eps0 = np.full(n_cells, 1e-2, dtype=np.float64)
    opts = CompileOptions(cache_dir=tmp_path, use_cache=True)

    with MeshGPU(coords, cells, cells, block_size=4, scalar_type="float64") as mesh:
        mesh.set_exterior_facets(ext_facets)

        # First call tunes and caches both ifunction and ijac_action
        with TSProblem(
            F_euler,
            U,
            U_dot,
            mesh,
            coeff_arrays={U_b: U0.ravel(), eps_c: eps0},
            coeff_dofmaps={eps_c: dg0_dm},
            constants={lam_c: float(np.sqrt(gamma))},
            compile_options=opts,
            warn_on_spills=False,
            autotune=True,
        ) as prob_tuned:
            assert not prob_tuned.autotune_results["ifunction"].from_cache
            assert not prob_tuned.autotune_results["ijac_action"].from_cache
            assert prob_tuned.ifunction_op.compiled.stats.local_size_bytes == 0
            assert prob_tuned.ijac_action_op.compiled.stats.local_size_bytes == 0

            u_vec = prob_tuned.create_vec()
            try:
                u_vec.setArray(U0.ravel())
                prob_tuned.ts.setTime(0.0)
                prob_tuned.ts.setMaxSteps(2)
                prob_tuned.ts.setTimeStep(5e-3)
                prob_tuned.ksp.setType(PETSc.KSP.Type.BCGS)
                prob_tuned.ts.solve(u_vec)
                assert prob_tuned.ts.getConvergedReason() > 0
                sol_tuned = u_vec.getArray(readonly=True).copy()
            finally:
                u_vec.destroy()

        # Second call hits disk autotune cache immediately and matches baseline numerics
        with TSProblem(
            F_euler,
            U,
            U_dot,
            mesh,
            coeff_arrays={U_b: U0.ravel(), eps_c: eps0},
            coeff_dofmaps={eps_c: dg0_dm},
            constants={lam_c: float(np.sqrt(gamma))},
            compile_options=opts,
            warn_on_spills=False,
            autotune=True,
        ) as prob_cached:
            assert prob_cached.autotune_results["ifunction"].from_cache
            assert prob_cached.autotune_results["ijac_action"].from_cache
            u_vec = prob_cached.create_vec()
            try:
                u_vec.setArray(U0.ravel())
                prob_cached.ts.setTime(0.0)
                prob_cached.ts.setMaxSteps(2)
                prob_cached.ts.setTimeStep(5e-3)
                prob_cached.ksp.setType(PETSc.KSP.Type.BCGS)
                prob_cached.ts.solve(u_vec)
                sol_cached = u_vec.getArray(readonly=True).copy()
            finally:
                u_vec.destroy()

        with TSProblem(
            F_euler,
            U,
            U_dot,
            mesh,
            coeff_arrays={U_b: U0.ravel(), eps_c: eps0},
            coeff_dofmaps={eps_c: dg0_dm},
            constants={lam_c: float(np.sqrt(gamma))},
            compile_options=opts,
            warn_on_spills=False,
            autotune=False,
        ) as prob_base:
            u_vec = prob_base.create_vec()
            try:
                u_vec.setArray(U0.ravel())
                prob_base.ts.setTime(0.0)
                prob_base.ts.setMaxSteps(2)
                prob_base.ts.setTimeStep(5e-3)
                prob_base.ksp.setType(PETSc.KSP.Type.BCGS)
                prob_base.ts.solve(u_vec)
                sol_base = u_vec.getArray(readonly=True).copy()
            finally:
                u_vec.destroy()

        np.testing.assert_allclose(sol_tuned, sol_base, rtol=1e-10, atol=1e-11)
        np.testing.assert_allclose(sol_cached, sol_base, rtol=1e-10, atol=1e-11)
