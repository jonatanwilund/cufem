"""Problem test: 2D advection-dominated SUPG convection-diffusion."""

from __future__ import annotations

from typing import Literal

import basix.ufl
import numpy as np
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU, compile_form  # noqa: E402
from cufem.petsc import MatShell  # noqa: E402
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


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
def test_problem_2d_supg_convection_diffusion_mms_and_adjoint(
    cell_type: Literal["triangle", "quadrilateral"],
) -> None:
    """Advection-dominated SUPG convection-diffusion: MMS O(h^2) + transpose consistency."""
    skip_unless_float64()

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(2,)))
    el = basix.ufl.element("Lagrange", cell_type, 1)
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)

    nu = 1e-3
    beta = ufl.as_vector([1.0, 0.5])
    beta_norm = float(np.hypot(1.0, 0.5))
    tau_c = ufl.Constant(dom)

    u_ex = ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1])
    f_rhs = -nu * ufl.div(ufl.grad(u_ex)) + ufl.dot(beta, ufl.grad(u_ex))

    dx_q = ufl.dx(metadata={"quadrature_degree": 4})
    # SUPG stabilization (for P1/Q1, Lap(u) vanishes on affine elements)
    a_supg = (
        nu * ufl.inner(ufl.grad(u), ufl.grad(v))
        + ufl.dot(beta, ufl.grad(u)) * v
        + tau_c * ufl.dot(beta, ufl.grad(u)) * ufl.dot(beta, ufl.grad(v))
    ) * dx_q
    L_supg = (f_rhs * v + tau_c * f_rhs * ufl.dot(beta, ufl.grad(v))) * dx_q

    def u_exact_np(pts: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1])

    opts = CompileOptions()
    op_rhs = compile_form(L_supg, mode="residual", compile_options=opts, warn_on_spills=False)
    assert_zero_spills(op_rhs)

    hs: list[float] = []
    l2_errs: list[float] = []
    for n_grid in (8, 16, 32):
        h = 1.0 / n_grid
        pe_h = beta_norm * h / (2.0 * nu)
        tau_val = (h / (2.0 * beta_norm)) * min(1.0, pe_h / 3.0)

        coords, cells = rect_mesh(n_grid, n_grid, cell_type)
        dofmap, dof_coords = build_element_dofmap(coords, cells, el.basix_element)
        bc_dofs = select_boundary_dofs(
            dof_coords, full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0)))
        )

        with (
            MeshGPU(coords, cells, dofmap, num_dofs=dof_coords.shape[0], bc_dofs=bc_dofs) as mesh,
            MatShell(
                a_supg,
                mesh,
                constants=[tau_val],
                compile_options=CompileOptions(warn_on_spills=False),
            ) as shell,
        ):
            assert_zero_spills(shell.action_op, shell.diagonal_op)

            # Verify exact nonsymmetric transpose <A x, y> == <x, A^T y> on coarse mesh
            if n_grid == 8:
                rng = np.random.default_rng(71)
                vx, vy = shell.create_vecs()
                ax, aty = shell.create_vecs()
                try:
                    vx.setArray(rng.standard_normal(mesh.total_dofs))
                    vy.setArray(rng.standard_normal(mesh.total_dofs))
                    shell.mat.mult(vx, ax)
                    shell.mat.multTranspose(vy, aty)
                    np.testing.assert_allclose(ax.dot(vy), vx.dot(aty), rtol=1e-12)
                    assert_zero_spills(shell.adjoint_op)
                finally:
                    for vec in (vx, vy, ax, aty):
                        vec.destroy()

            x_vec, b_vec = shell.create_vecs()
            ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            try:
                b_arr = op_rhs.apply_numpy(mesh, constants=[tau_val])
                b_arr[bc_dofs] = 0.0
                b_vec.setArray(b_arr)

                ksp.setOperators(shell.mat)
                ksp.setType(PETSc.KSP.Type.GMRES)
                ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=1500)
                ksp.solve(b_vec, x_vec)
                assert ksp.getConvergedReason() > 0

                u_sol = x_vec.getArray(readonly=True).copy()
                l2, _ = compute_l2_h1_errors(coords, cells, dofmap, el, u_sol, u_exact_np)
                hs.append(h)
                l2_errs.append(l2)
            finally:
                ksp.destroy()
                b_vec.destroy()
                x_vec.destroy()

    rates = convergence_rates(hs, l2_errs)
    assert rates[-1] > 1.85, f"Expected SUPG L2 rate ~2.0, got {rates}"


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
def test_problem_2d_supg_suppresses_boundary_layer_oscillations() -> None:
    """High-Peclet outflow boundary layer: SUPG eliminates severe Galerkin oscillations."""
    skip_unless_float64()

    n_grid = 24
    h = 1.0 / n_grid
    nu = 2e-3  # Pe_h = h / (2 * nu) ~ 10.4 >> 1
    tau_supg = h / 2.0

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    el = basix.ufl.element("Lagrange", "quadrilateral", 1)
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    beta = ufl.as_vector([1.0, 0.0])
    tau_c = ufl.Constant(dom)

    dx_q = ufl.dx(metadata={"quadrature_degree": 2})
    a = (
        nu * ufl.inner(ufl.grad(u), ufl.grad(v))
        + ufl.dot(beta, ufl.grad(u)) * v
        + tau_c * ufl.dot(beta, ufl.grad(u)) * ufl.dot(beta, ufl.grad(v))
    ) * dx_q
    # Unit forcing f = 1 with u = 0 on boundary -> exact interior ramp u ~ x with sharp layer at x=1
    L = (1.0 * v + tau_c * 1.0 * ufl.dot(beta, ufl.grad(v))) * dx_q

    coords, cells = rect_mesh(n_grid, n_grid, "quadrilateral")
    dofmap, dof_coords = build_element_dofmap(coords, cells, el.basix_element)
    bc_dofs = select_boundary_dofs(
        dof_coords, full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0)))
    )

    opts = CompileOptions()
    op_rhs = compile_form(L, mode="residual", compile_options=opts, warn_on_spills=False)

    sols: dict[str, np.ndarray] = {}
    with (
        MeshGPU(coords, cells, dofmap, num_dofs=dof_coords.shape[0], bc_dofs=bc_dofs) as mesh,
        MatShell(
            a, mesh, constants=[0.0], compile_options=CompileOptions(warn_on_spills=False)
        ) as shell,
    ):
        assert_zero_spills(shell.action_op, shell.diagonal_op)
        for label, tau_val in (("galerkin", 0.0), ("supg", tau_supg)):
            shell.set_constants([tau_val])
            x_vec, b_vec = shell.create_vecs()
            ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            try:
                b_arr = op_rhs.apply_numpy(mesh, constants=[tau_val])
                b_arr[bc_dofs] = 0.0
                b_vec.setArray(b_arr)
                ksp.setOperators(shell.mat)
                ksp.setType(PETSc.KSP.Type.GMRES)
                ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                ksp.setTolerances(rtol=1e-10, atol=1e-12, max_it=2000)
                ksp.solve(b_vec, x_vec)
                assert ksp.getConvergedReason() > 0
                sols[label] = x_vec.getArray(readonly=True).copy()
            finally:
                ksp.destroy()
                b_vec.destroy()
                x_vec.destroy()

    # Unstabilized Galerkin exhibits large overshoot > 1.25 / undershoot < -0.25 at Pe_h ~ 10
    assert float(np.max(sols["galerkin"])) > 1.2
    # SUPG stays cleanly bounded in [0, 1] (within tiny ~1e-2 discrete tolerance)
    assert float(np.min(sols["supg"])) > -0.02
    assert float(np.max(sols["supg"])) < 1.02
