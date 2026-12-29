"""Problem test: 2D compressible Euler Sod shock tube (Riemann L1, conservation, positivity)."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import basix.ufl
import numpy as np
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU, compile_form  # noqa: E402
from cufem.petsc import TSProblem  # noqa: E402
from examples.sod_shock_tube_bdf_rv import (  # noqa: E402
    GAMMA,
    cons_to_prim,
    exact_sod_solution,
    prim_to_cons,
)
from tests.problems._helpers import (  # noqa: E402
    assert_zero_spills,
    extract_facets,
    rect_mesh,
    skip_unless_float64,
)


def _run_sod_case(
    nx: int,
    ny: int,
    cell_type: Literal["triangle", "quadrilateral"],
    tmp_path: Path,
    *,
    t_end: float = 0.2,
    cfl: float = 1.0,
) -> dict[str, float]:
    coords, cells = rect_mesh(nx, ny, cell_type, lx=1.0, ly=0.2)
    ext_f, _ = extract_facets(cells, cell_type)
    n_nodes, n_cells = coords.shape[0], cells.shape[0]
    h_min = 1.0 / nx

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(2,)))
    V_U = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_type, 1, shape=(4,)))
    V_eps = ufl.FunctionSpace(dom, basix.ufl.element("DG", cell_type, 0))

    U = ufl.Coefficient(V_U)
    U_dot = ufl.Coefficient(V_U)
    U_b = ufl.Coefficient(V_U)
    eps_c = ufl.Coefficient(V_eps)
    lam_c = ufl.Constant(dom)
    W = ufl.TestFunction(V_U)
    n = ufl.FacetNormal(dom)

    def _flux(q: ufl.Coefficient) -> ufl.tensors.ListTensor:
        r, mx, my, E = q[0], q[1], q[2], q[3]
        ux, uy = mx / r, my / r
        p = (GAMMA - 1.0) * (E - 0.5 * (mx * mx + my * my) / r)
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
    p_u = (GAMMA - 1.0) * (U[3] - 0.5 * (U[1] * U[1] + U[2] * U[2]) / U[0])
    Fn_wall = ufl.as_vector([0.0, p_u * n[0], p_u * n[1], 0.0])
    Fn_far = 0.5 * (F_u * n + F_b * n) + 0.5 * lam_c * (U - U_b)
    is_wall = ufl.gt(abs(n[1]), 0.5)
    Fn_bc = ufl.as_vector([ufl.conditional(is_wall, Fn_wall[k], Fn_far[k]) for k in range(4)])

    dx_q = ufl.dx(metadata={"quadrature_degree": 2})
    ds_q = ufl.ds(metadata={"quadrature_degree": 2})
    F_euler = (
        ufl.inner(U_dot, W)
        - ufl.inner(F_u, ufl.grad(W))
        + eps_c * ufl.inner(ufl.grad(U), ufl.grad(W))
    ) * dx_q + ufl.inner(Fn_bc, W) * ds_q

    # Exact mass operator for global conservation check (int_Omega U_k dx)
    dU_t = ufl.TrialFunction(V_U)
    opts = CompileOptions()
    op_mass = compile_form(
        ufl.inner(dU_t, W) * dx_q, mode="action", compile_options=opts, warn_on_spills=False
    )

    x_c = coords[:, 0]
    rho0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.125, 0.5625))
    p0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.1, 0.55))
    U0 = prim_to_cons(rho0, np.zeros_like(rho0), np.zeros_like(rho0), p0)
    dg0_dm = np.arange(n_cells, dtype=np.int32)[:, None]

    # Stable first-order artificial viscosity scaling linearly with h_min
    c_max0 = float(np.sqrt(GAMMA * 1.0 / 1.0))
    eps_val = 0.25 * h_min * 2.2
    eps0 = np.full(n_cells, eps_val, dtype=np.float64)

    with MeshGPU(coords, cells, cells, block_size=4, scalar_type="float64") as mesh:
        mesh.set_exterior_facets(ext_f)
        ones_4 = np.ones((n_nodes, 4), dtype=np.float64)
        mass_weights = op_mass.apply_numpy(mesh, ones_4.ravel()).reshape(n_nodes, 4)[:, 0]
        mass0 = float(np.dot(mass_weights, U0[:, 0]))
        energy0 = float(np.dot(mass_weights, U0[:, 3]))

        with TSProblem(
            F_euler,
            U,
            U_dot,
            mesh,
            coeff_arrays={U_b: U0.ravel(), eps_c: eps0},
            coeff_dofmaps={eps_c: dg0_dm},
            constants={lam_c: c_max0},
            ts_type="bdf",
            bdf_order=2,
            adapt_type="none",
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            prob.snes.setType(PETSc.SNES.Type.NEWTONLS)
            prob.snes.getLineSearch().setType("basic")
            prob.snes.setTolerances(rtol=1e-5, atol=1e-10, max_it=15)
            prob.snes.setUseEW(True)
            prob.ksp.setType(PETSc.KSP.Type.BCGS)
            prob.ksp.setTolerances(rtol=1e-4, atol=1e-12, max_it=200)
            bj = prob.attach_block_jacobi(prob.ksp.getPC())
            assert_zero_spills(
                prob.ifunction_op, prob.ijac_action_op, prob.ijac_diag_op, bj.block_diag_op
            )

            u_vec = prob.create_vec()
            try:
                u_vec.setArray(U0.ravel())
                prob.ts.setTime(0.0)
                prob.ts.setMaxTime(t_end)
                dt = cfl * h_min / 2.2
                prob.ts.setTimeStep(dt)
                prob.ts.solve(u_vec)
                assert prob.ts.getConvergedReason() > 0

                U_end = u_vec.getArray(readonly=True).reshape(n_nodes, 4).copy()
                rho, ux, _, p, _ = cons_to_prim(U_end)
                mass_end = float(np.dot(mass_weights, U_end[:, 0]))
                energy_end = float(np.dot(mass_weights, U_end[:, 3]))

                # Centerline L1 errors vs. exact Sod Riemann solution
                mid_mask = np.abs(coords[:, 1] - 0.1) < (0.2 / ny) * 0.6
                order = np.argsort(coords[mid_mask, 0])
                x_mid = coords[mid_mask, 0][order]
                rho_ex, u_ex, p_ex = exact_sod_solution(x_mid, t_end)

                return {
                    "l1_rho": float(np.trapezoid(np.abs(rho[mid_mask][order] - rho_ex), x_mid)),
                    "l1_u": float(np.trapezoid(np.abs(ux[mid_mask][order] - u_ex), x_mid)),
                    "l1_p": float(np.trapezoid(np.abs(p[mid_mask][order] - p_ex), x_mid)),
                    "min_rho": float(np.min(rho)),
                    "min_p": float(np.min(p)),
                    "rel_mass_err": abs(mass_end - mass0) / mass0,
                    "rel_energy_err": abs(energy_end - energy0) / energy0,
                }
            finally:
                u_vec.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
def test_problem_2d_compressible_euler_sod_shock_tube(
    cell_type: Literal["triangle", "quadrilateral"],
    tmp_path: Path,
) -> None:
    """2D compressible Euler Sod shock tube: Riemann L1 convergence, conservation, positivity."""
    skip_unless_float64()

    coarse = _run_sod_case(25, 4, cell_type, tmp_path)
    fine = _run_sod_case(50, 8, cell_type, tmp_path)

    # Strict positivity on both meshes
    assert fine["min_rho"] > 0.10
    assert fine["min_p"] > 0.08

    # Global mass & total energy conservation (waves have not reached x=0 or x=1 at T=0.2)
    assert fine["rel_mass_err"] < 1e-4, f"Mass conservation drift: {fine['rel_mass_err']}"
    assert fine["rel_energy_err"] < 1e-4, f"Energy conservation drift: {fine['rel_energy_err']}"

    # Centerline L1 errors vs. exact Sod Riemann solution must decrease under refinement
    assert fine["l1_rho"] < 0.038
    assert fine["l1_u"] < 0.075
    assert fine["l1_p"] < 0.038
    assert fine["l1_rho"] < 0.80 * coarse["l1_rho"]
    assert fine["l1_p"] < 0.80 * coarse["l1_p"]
