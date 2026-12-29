"""Problem test: 2D transient nonlinear viscous Burgers (space-time MMS & energy decay)."""

from __future__ import annotations

from typing import Literal

import basix.ufl
import numpy as np
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU  # noqa: E402
from cufem.petsc import TSProblem  # noqa: E402
from tests.problems._helpers import (  # noqa: E402
    assert_zero_spills,
    build_element_dofmap,
    compute_l2_h1_errors,
    convergence_rates,
    full_box_boundary_predicate,
    rect_mesh,
    select_boundary_dofs,
    skip_unless_float64,
)


def _burgers_mms_exact(pts: np.ndarray, t: float) -> np.ndarray:
    s = np.exp(-t) * np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1])
    return np.column_stack([s, 0.5 * s])


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
def test_problem_2d_viscous_burgers_spatial_mms(
    cell_type: Literal["triangle", "quadrilateral"],
) -> None:
    """2D nonlinear viscous Burgers via TSProblem(BDF2, time_constant): O(h^2) spatial MMS."""
    skip_unless_float64()

    nu = 0.05
    t_end = 0.25
    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(2,)))
    el_vec = basix.ufl.element("Lagrange", cell_type, 1, shape=(2,))
    el_sc = basix.ufl.element("Lagrange", cell_type, 1)
    V = ufl.FunctionSpace(dom, el_vec)

    u = ufl.Coefficient(V)
    u_dot = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)
    t_c = ufl.Constant(dom)

    s_ex = ufl.exp(-t_c) * ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1])
    u_ex = ufl.as_vector([s_ex, 0.5 * s_ex])
    u_ex_t = -u_ex
    f_src = u_ex_t + ufl.dot(ufl.grad(u_ex), u_ex) - nu * ufl.div(ufl.grad(u_ex))

    dx_q = ufl.dx(metadata={"quadrature_degree": 4})
    F_burgers = (
        ufl.inner(u_dot, v)
        + ufl.inner(ufl.dot(ufl.grad(u), u), v)
        + nu * ufl.inner(ufl.grad(u), ufl.grad(v))
        - ufl.inner(f_src, v)
    ) * dx_q

    opts = CompileOptions()
    hs: list[float] = []
    l2_errs: list[float] = []

    for n_grid in (6, 12, 24):
        coords, cells = rect_mesh(n_grid, n_grid, cell_type)
        dofmap, dof_coords = build_element_dofmap(coords, cells, el_sc.basix_element)
        bc_dofs = select_boundary_dofs(
            dof_coords, full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0))), block_size=2
        )

        with (
            MeshGPU(
                coords, cells, dofmap, num_dofs=dof_coords.shape[0], block_size=2, bc_dofs=bc_dofs
            ) as mesh,
            TSProblem(
                F_burgers,
                u,
                u_dot,
                mesh,
                time_constant=t_c,
                ts_type="bdf",
                bdf_order=2,
                adapt_type="none",
                compile_options=opts,
                warn_on_spills=False,
            ) as prob,
        ):
            assert_zero_spills(prob.ifunction_op, prob.ijac_action_op, prob.ijac_diag_op)
            prob.snes.setTolerances(rtol=1e-10, atol=1e-12, max_it=15)
            prob.ksp.setType(PETSc.KSP.Type.GMRES)
            prob.ksp.getPC().setType(PETSc.PC.Type.JACOBI)
            prob.ksp.setTolerances(rtol=1e-10, atol=1e-13, max_it=500)

            u_vec = prob.create_vec()
            try:
                u0 = _burgers_mms_exact(dof_coords, 0.0).ravel()
                u0[bc_dofs] = 0.0
                u_vec.setArray(u0)

                prob.ts.setTime(0.0)
                prob.ts.setMaxTime(t_end)
                # Fine dt so spatial error cleanly dominates at all mesh levels
                prob.ts.setTimeStep(t_end / 20.0)
                prob.ts.solve(u_vec)
                assert prob.ts.getConvergedReason() > 0

                u_sol = u_vec.getArray(readonly=True).copy()
                l2, _ = compute_l2_h1_errors(
                    coords,
                    cells,
                    dofmap,
                    el_sc,
                    u_sol,
                    lambda pts: _burgers_mms_exact(pts, t_end),
                    block_size=2,
                )
                hs.append(1.0 / n_grid)
                l2_errs.append(l2)
            finally:
                u_vec.destroy()

    rates = convergence_rates(hs, l2_errs)
    assert rates[-1] > 1.85, f"Expected 2D Burgers spatial L2 rate ~2.0, got {rates}"


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
@pytest.mark.parametrize("ts_type", ["bdf", "cn"])
def test_problem_2d_viscous_burgers_temporal_order_and_energy_decay(
    ts_type: Literal["bdf", "cn"],
) -> None:
    """Verify O(dt^2) temporal convergence (BDF2 & CN) and unforced kinetic energy dissipation."""
    skip_unless_float64()

    nu = 0.05
    t_end = 0.4
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    el_vec = basix.ufl.element("Lagrange", "quadrilateral", 2, shape=(2,))
    el_sc = basix.ufl.element("Lagrange", "quadrilateral", 2)
    V = ufl.FunctionSpace(dom, el_vec)

    u = ufl.Coefficient(V)
    u_dot = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)
    t_c = ufl.Constant(dom)

    # Spatially biquadratic (exact in Q2!) and nonlinearly decaying in time -> isolates O(dt^2)
    poly = 16.0 * x[0] * (1.0 - x[0]) * x[1] * (1.0 - x[1])
    u_ex = ufl.as_vector([ufl.exp(-2.0 * t_c) * poly, 0.5 * ufl.exp(-2.0 * t_c) * poly])
    u_ex_t = -2.0 * u_ex
    f_src = u_ex_t + ufl.dot(ufl.grad(u_ex), u_ex) - nu * ufl.div(ufl.grad(u_ex))

    dx_q = ufl.dx(metadata={"quadrature_degree": 6})
    F_forced = (
        ufl.inner(u_dot, v)
        + ufl.inner(ufl.dot(ufl.grad(u), u), v)
        + nu * ufl.inner(ufl.grad(u), ufl.grad(v))
        - ufl.inner(f_src, v)
    ) * dx_q

    def u_exact_poly(pts: np.ndarray, t: float) -> np.ndarray:
        p = 16.0 * pts[:, 0] * (1.0 - pts[:, 0]) * pts[:, 1] * (1.0 - pts[:, 1])
        s = np.exp(-2.0 * t) * p
        return np.column_stack([s, 0.5 * s])

    coords, cells = rect_mesh(6, 6, "quadrilateral")
    dofmap, dof_coords = build_element_dofmap(coords, cells, el_sc.basix_element)
    bc_dofs = select_boundary_dofs(
        dof_coords, full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0))), block_size=2
    )
    opts = CompileOptions()

    dts = [t_end / 4.0, t_end / 8.0, t_end / 16.0]
    t_errs: list[float] = []
    with MeshGPU(
        coords, cells, dofmap, num_dofs=dof_coords.shape[0], block_size=2, bc_dofs=bc_dofs
    ) as mesh:
        with TSProblem(
            F_forced,
            u,
            u_dot,
            mesh,
            time_constant=t_c,
            ts_type=ts_type,
            bdf_order=2,
            adapt_type="none",
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            assert_zero_spills(prob.ifunction_op, prob.ijac_action_op, prob.ijac_diag_op)
            prob.snes.setTolerances(rtol=1e-11, atol=1e-13, max_it=15)
            prob.ksp.setType(PETSc.KSP.Type.GMRES)
            prob.ksp.getPC().setType(PETSc.PC.Type.JACOBI)
            prob.ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=500)

            u_vec = prob.create_vec()
            try:
                for dt in dts:
                    u0 = u_exact_poly(dof_coords, 0.0).ravel()
                    u0[bc_dofs] = 0.0
                    u_vec.setArray(u0)
                    prob.ts.setStepNumber(0)
                    prob.ts.setTime(0.0)
                    prob.ts.setMaxTime(t_end)
                    prob.ts.setTimeStep(dt)
                    prob.ts.solve(u_vec)
                    assert prob.ts.getConvergedReason() > 0

                    u_sol = u_vec.getArray(readonly=True).copy()
                    l2, _ = compute_l2_h1_errors(
                        coords,
                        cells,
                        dofmap,
                        el_sc,
                        u_sol,
                        lambda pts: u_exact_poly(pts, t_end),
                        block_size=2,
                    )
                    t_errs.append(l2)
            finally:
                u_vec.destroy()

        # Part 2: Unforced (f = 0) kinetic energy must strictly dissipate under viscosity
        if ts_type == "cn":
            F_free = (
                ufl.inner(u_dot, v)
                + ufl.inner(ufl.dot(ufl.grad(u), u), v)
                + nu * ufl.inner(ufl.grad(u), ufl.grad(v))
            ) * dx_q
            with TSProblem(
                F_free,
                u,
                u_dot,
                mesh,
                ts_type="cn",
                adapt_type="none",
                compile_options=opts,
                warn_on_spills=False,
            ) as prob_free:
                assert_zero_spills(
                    prob_free.ifunction_op, prob_free.ijac_action_op, prob_free.ijac_diag_op
                )
                prob_free.snes.setTolerances(rtol=1e-10, atol=1e-12, max_it=15)
                prob_free.ksp.setType(PETSc.KSP.Type.GMRES)
                prob_free.ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                u_vec = prob_free.create_vec()
                try:
                    u0 = u_exact_poly(dof_coords, 0.0).ravel()
                    u0[bc_dofs] = 0.0
                    u_vec.setArray(u0)
                    zero_fn = lambda pts: np.zeros((pts.shape[0], 2))  # noqa: E731
                    e0, _ = compute_l2_h1_errors(
                        coords, cells, dofmap, el_sc, u0, zero_fn, block_size=2
                    )
                    prob_free.ts.setTime(0.0)
                    prob_free.ts.setMaxTime(0.2)
                    prob_free.ts.setTimeStep(0.05)
                    prob_free.ts.solve(u_vec)
                    assert prob_free.ts.getConvergedReason() > 0
                    u1 = u_vec.getArray(readonly=True).copy()
                    e1, _ = compute_l2_h1_errors(
                        coords, cells, dofmap, el_sc, u1, zero_fn, block_size=2
                    )
                    # Kinetic energy E = 0.5 ||u||_{L2}^2 must strictly dissipate under viscosity
                    assert 0.0 < e1 * e1 < 0.75 * e0 * e0
                finally:
                    u_vec.destroy()

    rates = convergence_rates(dts, t_errs)
    assert rates[-1] > 1.85, f"Expected {ts_type} temporal rate ~2.0, got {rates}"
