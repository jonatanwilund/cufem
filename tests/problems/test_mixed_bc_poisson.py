"""Problem test: 2D/3D Poisson-Helmholtz with mixed Dirichlet, Neumann, and Robin BCs."""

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
    box_mesh,
    build_element_dofmap,
    compute_l2_h1_errors,
    convergence_rates,
    extract_facets,
    rect_mesh,
    select_boundary_dofs,
    skip_unless_float64,
)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
@pytest.mark.parametrize(
    ("cell_type", "degree"),
    [
        ("triangle", 1),
        ("triangle", 2),
        ("quadrilateral", 1),
        ("quadrilateral", 2),
    ],
)
def test_problem_2d_mixed_bc_poisson_helmholtz_mms(
    cell_type: Literal["triangle", "quadrilateral"],
    degree: int,
) -> None:
    """2D variable-coeff Poisson-Helmholtz with simultaneous Dirichlet, Neumann, and Robin BCs."""
    skip_unless_float64()

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(2,)))
    el = basix.ufl.element("Lagrange", cell_type, degree)
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)
    n = ufl.FacetNormal(dom)

    kappa = 1.0 + 0.4 * x[0] + 0.3 * x[1] * x[1]
    alpha = 0.5
    beta = 2.5
    u_ex = ufl.sin(np.pi * x[0]) * ufl.cos(0.7 * np.pi * x[1]) + 0.5 * x[0] * x[0]
    grad_u_ex = ufl.grad(u_ex)
    f_rhs = -ufl.div(kappa * grad_u_ex) + alpha * u_ex

    # Boundary partitioning:
    #   x=0 or y=0: strong inhomogeneous Dirichlet u = u_ex
    #   x=1 (n_x > 0.5): weak Neumann flux kappa * grad(u).n = g_N
    #   y=1 (n_y > 0.5): weak Robin BC kappa * grad(u).n + beta * u = g_R
    is_neumann = ufl.gt(n[0], 0.5)
    is_robin = ufl.gt(n[1], 0.5)
    g_n = ufl.dot(kappa * grad_u_ex, n)
    g_r = g_n + beta * u_ex

    q_deg = max(2 * degree + 2, 4)
    dx_q = ufl.dx(metadata={"quadrature_degree": q_deg})
    ds_q = ufl.ds(metadata={"quadrature_degree": q_deg})

    a = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * dx_q + ufl.conditional(
        is_robin, beta * u * v, 0.0
    ) * ds_q
    L = (
        f_rhs * v * dx_q
        + ufl.conditional(is_neumann, g_n * v, ufl.conditional(is_robin, g_r * v, 0.0)) * ds_q
    )

    def u_exact_np(pts: np.ndarray) -> np.ndarray:
        return np.sin(np.pi * pts[:, 0]) * np.cos(0.7 * np.pi * pts[:, 1]) + 0.5 * pts[:, 0] ** 2

    def grad_exact_np(pts: np.ndarray) -> np.ndarray:
        gx = np.pi * np.cos(np.pi * pts[:, 0]) * np.cos(0.7 * np.pi * pts[:, 1]) + pts[:, 0]
        gy = -0.7 * np.pi * np.sin(np.pi * pts[:, 0]) * np.sin(0.7 * np.pi * pts[:, 1])
        return np.column_stack([gx, gy])

    opts = CompileOptions()
    op_rhs = compile_form(L, mode="residual", compile_options=opts, warn_on_spills=False)
    assert_zero_spills(op_rhs)

    ns = [6, 12, 24] if degree == 1 else [4, 8, 16]
    hs: list[float] = []
    l2_errs: list[float] = []
    h1_errs: list[float] = []

    for n_grid in ns:
        coords, cells = rect_mesh(n_grid, n_grid, cell_type)
        ext_f, _ = extract_facets(cells, cell_type)
        dofmap, dof_coords = build_element_dofmap(coords, cells, el.basix_element)
        bc_dofs = select_boundary_dofs(
            dof_coords,
            lambda pts: (np.abs(pts[:, 0]) < 1e-11) | (np.abs(pts[:, 1]) < 1e-11),
        )
        g_bc = u_exact_np(dof_coords)

        with MeshGPU(coords, cells, dofmap, num_dofs=dof_coords.shape[0], bc_dofs=bc_dofs) as mesh:
            mesh.set_exterior_facets(ext_f)
            with MatShell(a, mesh, compile_options=CompileOptions(warn_on_spills=False)) as shell:
                assert_zero_spills(shell.action_op, shell.diagonal_op)
                b_raw = op_rhs.apply_numpy(mesh)
                x_vec, b_vec = shell.create_vecs()
                g_vec = x_vec.duplicate()
                ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                try:
                    b_vec.setArray(b_raw)
                    g_vec.setArray(g_bc)
                    shell.lift_rhs(b_vec, g_vec)
                    ksp.setOperators(shell.mat)
                    ksp.setType(PETSc.KSP.Type.CG)
                    ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                    ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=2000)
                    ksp.solve(b_vec, x_vec)
                    assert ksp.getConvergedReason() > 0

                    u_sol = x_vec.getArray(readonly=True).copy()
                    np.testing.assert_allclose(u_sol[bc_dofs], g_bc[bc_dofs], atol=1e-12)
                    l2, h1 = compute_l2_h1_errors(
                        coords, cells, dofmap, el, u_sol, u_exact_np, grad_exact_fn=grad_exact_np
                    )
                    assert h1 is not None
                    hs.append(1.0 / n_grid)
                    l2_errs.append(l2)
                    h1_errs.append(h1)
                finally:
                    ksp.destroy()
                    g_vec.destroy()
                    b_vec.destroy()
                    x_vec.destroy()

    l2_rates = convergence_rates(hs, l2_errs)
    h1_rates = convergence_rates(hs, h1_errs)
    assert l2_rates[-1] > (degree + 1) - 0.12, f"Expected L2 rate ~{degree + 1}, got {l2_rates}"
    assert h1_rates[-1] > degree - 0.12, f"Expected H1 rate ~{degree}, got {h1_rates}"


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
def test_problem_3d_hex_q2_mixed_bc_poisson_mms() -> None:
    """3D Q2 hexahedral Poisson with strong Dirichlet + weak Robin/Neumann BCs."""
    skip_unless_float64()

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    el = basix.ufl.element("Lagrange", "hexahedron", 2)
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)
    n = ufl.FacetNormal(dom)

    beta = 1.5
    u_ex = ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1]) * ufl.cos(0.5 * np.pi * x[2]) + 0.2 * x[2]
    f_rhs = -ufl.div(ufl.grad(u_ex))
    is_robin = ufl.gt(n[2], 0.5)  # top face z = 1
    g_r = ufl.dot(ufl.grad(u_ex), n) + beta * u_ex

    dx_q = ufl.dx(metadata={"quadrature_degree": 6})
    ds_q = ufl.ds(metadata={"quadrature_degree": 6})
    a = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_q
        + ufl.conditional(is_robin, beta * u * v, 0.0) * ds_q
    )
    L = f_rhs * v * dx_q + ufl.conditional(is_robin, g_r * v, 0.0) * ds_q

    def u_exact_np(pts: np.ndarray) -> np.ndarray:
        return (
            np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]) * np.cos(0.5 * np.pi * pts[:, 2])
            + 0.2 * pts[:, 2]
        )

    opts = CompileOptions()
    op_rhs = compile_form(L, mode="residual", compile_options=opts, warn_on_spills=False)
    assert_zero_spills(op_rhs)

    hs: list[float] = []
    l2_errs: list[float] = []
    for n_grid in (2, 4):
        coords, cells = box_mesh(n_grid, n_grid, n_grid, "hexahedron")
        ext_f, _ = extract_facets(cells, "hexahedron")
        dofmap, dof_coords = build_element_dofmap(coords, cells, el.basix_element)
        # Dirichlet on all faces except z = 1 (which carries Robin BC)
        bc_dofs = select_boundary_dofs(
            dof_coords,
            lambda pts: (
                (np.abs(pts[:, 0]) < 1e-11)
                | (np.abs(pts[:, 0] - 1.0) < 1e-11)
                | (np.abs(pts[:, 1]) < 1e-11)
                | (np.abs(pts[:, 1] - 1.0) < 1e-11)
                | (np.abs(pts[:, 2]) < 1e-11)
            ),
        )
        g_bc = u_exact_np(dof_coords)

        with MeshGPU(coords, cells, dofmap, num_dofs=dof_coords.shape[0], bc_dofs=bc_dofs) as mesh:
            mesh.set_exterior_facets(ext_f)
            with MatShell(a, mesh, compile_options=CompileOptions(warn_on_spills=False)) as shell:
                assert_zero_spills(shell.action_op, shell.diagonal_op)
                x_vec, b_vec = shell.create_vecs()
                g_vec = x_vec.duplicate()
                ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                try:
                    b_vec.setArray(op_rhs.apply_numpy(mesh))
                    g_vec.setArray(g_bc)
                    shell.lift_rhs(b_vec, g_vec)
                    ksp.setOperators(shell.mat)
                    ksp.setType(PETSc.KSP.Type.CG)
                    ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                    ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=1500)
                    ksp.solve(b_vec, x_vec)
                    assert ksp.getConvergedReason() > 0

                    u_sol = x_vec.getArray(readonly=True).copy()
                    l2, _ = compute_l2_h1_errors(coords, cells, dofmap, el, u_sol, u_exact_np)
                    hs.append(1.0 / n_grid)
                    l2_errs.append(l2)
                finally:
                    ksp.destroy()
                    g_vec.destroy()
                    b_vec.destroy()
                    x_vec.destroy()

    rates = convergence_rates(hs, l2_errs)
    assert rates[-1] > 2.85, f"Expected 3D Q2 L2 rate ~3.0, got {rates}"
