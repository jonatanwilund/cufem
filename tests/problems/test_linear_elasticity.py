"""Problem test: 3D isotropic linear elasticity (tet P1 Block-Jacobi & hex Q2 p-multigrid)."""

from __future__ import annotations

import basix.ufl
import numpy as np
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU, compile_form  # noqa: E402
from cufem.petsc import MatShell, PMultigrid  # noqa: E402
from tests.problems._helpers import (  # noqa: E402
    assert_zero_spills,
    box_mesh,
    build_element_dofmap,
    compute_l2_h1_errors,
    convergence_rates,
    full_box_boundary_predicate,
    select_boundary_dofs,
    skip_unless_float64,
)


def _elasticity_forms(
    cell_type: str, degree: int, mu: float = 1.0, lam: float = 1.5
) -> tuple[ufl.Form, ufl.Form, object]:
    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(3,)))
    el = basix.ufl.element("Lagrange", cell_type, degree, shape=(3,))
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)

    def sigma(w: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        eps = ufl.sym(ufl.grad(w))
        return 2.0 * mu * eps + lam * ufl.tr(eps) * ufl.Identity(3)

    s0, s1, s2 = ufl.sin(np.pi * x[0]), ufl.sin(np.pi * x[1]), ufl.sin(np.pi * x[2])
    u_ex = ufl.as_vector(
        [
            s0 * s1 * s2,
            0.5 * (1.0 + x[0]) * s0 * s1 * s2,
            0.3 * (1.0 + x[1]) * s0 * s1 * s2,
        ]
    )
    f_rhs = -ufl.div(sigma(u_ex))

    dx_q = ufl.dx(metadata={"quadrature_degree": max(2 * degree + 2, 4)})
    a = ufl.inner(sigma(u), ufl.grad(v)) * dx_q
    L = ufl.inner(f_rhs, v) * dx_q
    return a, L, el


def _u_exact_3d(pts: np.ndarray) -> np.ndarray:
    s0 = np.sin(np.pi * pts[:, 0])
    s1 = np.sin(np.pi * pts[:, 1])
    s2 = np.sin(np.pi * pts[:, 2])
    return np.column_stack(
        [
            s0 * s1 * s2,
            0.5 * (1.0 + pts[:, 0]) * s0 * s1 * s2,
            0.3 * (1.0 + pts[:, 1]) * s0 * s1 * s2,
        ]
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
def test_problem_3d_tet_linear_elasticity_block_jacobi_mms() -> None:
    """3D P1 tetrahedral linear elasticity solved with CG + BlockJacobiPC."""
    skip_unless_float64()

    a, L, el = _elasticity_forms("tetrahedron", degree=1)
    el_scalar = basix.ufl.element("Lagrange", "tetrahedron", 1)
    opts = CompileOptions()
    op_rhs = compile_form(L, mode="residual", compile_options=opts, warn_on_spills=False)
    assert_zero_spills(op_rhs)

    hs: list[float] = []
    l2_errs: list[float] = []
    for n_grid in (4, 8):
        coords, cells = box_mesh(n_grid, n_grid, n_grid, "tetrahedron")
        dofmap, dof_coords = build_element_dofmap(coords, cells, el_scalar.basix_element)
        bc_dofs = select_boundary_dofs(
            dof_coords,
            full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
            block_size=3,
        )
        with (
            MeshGPU(
                coords, cells, dofmap, num_dofs=dof_coords.shape[0], block_size=3, bc_dofs=bc_dofs
            ) as mesh,
            MatShell(a, mesh, compile_options=CompileOptions(warn_on_spills=False)) as shell,
        ):
            x_vec, b_vec = shell.create_vecs()
            ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            try:
                b_vec.setArray(op_rhs.apply_numpy(mesh))
                # Homogeneous Dirichlet BC: zero constrained RHS entries
                b_arr = b_vec.getArray(readonly=True).copy()
                b_arr[bc_dofs] = 0.0
                b_vec.setArray(b_arr)

                ksp.setOperators(shell.mat)
                ksp.setType(PETSc.KSP.Type.CG)
                bj = shell.attach_block_jacobi(ksp.getPC())
                assert_zero_spills(shell.action_op, shell.diagonal_op, bj.block_diag_op)
                ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=1000)
                ksp.solve(b_vec, x_vec)
                assert ksp.getConvergedReason() > 0

                u_sol = x_vec.getArray(readonly=True).copy()
                np.testing.assert_allclose(u_sol[bc_dofs], 0.0, atol=1e-12)
                l2, _ = compute_l2_h1_errors(
                    coords, cells, dofmap, el_scalar, u_sol, _u_exact_3d, block_size=3
                )
                hs.append(1.0 / n_grid)
                l2_errs.append(l2)
            finally:
                ksp.destroy()
                b_vec.destroy()
                x_vec.destroy()

    rates = convergence_rates(hs, l2_errs)
    assert rates[-1] > 1.85, f"Expected 3D tet P1 elasticity L2 rate ~2.0, got {rates}"


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
def test_problem_3d_hex_q2_linear_elasticity_pmultigrid_mms() -> None:
    """3D Q2 hexahedral linear elasticity solved via matrix-free GPU p-multigrid (Q2 -> Q1)."""
    skip_unless_float64()

    a2, L2, _ = _elasticity_forms("hexahedron", degree=2)
    a1, _, _ = _elasticity_forms("hexahedron", degree=1)
    el1 = basix.ufl.element("Lagrange", "hexahedron", 1)
    el2 = basix.ufl.element("Lagrange", "hexahedron", 2)
    opts = CompileOptions()
    op_rhs = compile_form(L2, mode="residual", compile_options=opts, warn_on_spills=False)
    assert_zero_spills(op_rhs)

    hs: list[float] = []
    l2_errs: list[float] = []
    for n_grid in (2, 4):
        coords, cells = box_mesh(n_grid, n_grid, n_grid, "hexahedron")
        dm1, dc1 = build_element_dofmap(coords, cells, el1.basix_element)
        dm2, dc2 = build_element_dofmap(coords, cells, el2.basix_element)
        pred = full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0)))
        bc1 = select_boundary_dofs(dc1, pred, block_size=3)
        bc2 = select_boundary_dofs(dc2, pred, block_size=3)

        with (
            MeshGPU(coords, cells, dm1, num_dofs=dc1.shape[0], block_size=3, bc_dofs=bc1) as m1,
            MeshGPU(coords, cells, dm2, num_dofs=dc2.shape[0], block_size=3, bc_dofs=bc2) as m2,
            PMultigrid(
                [(a1, m1, el1), (a2, m2, el2)],
                smoother_its=3,
                compile_options=opts,
            ) as pmg,
        ):
            for sh in pmg.level_shells:
                assert_zero_spills(sh.action_op, sh.diagonal_op)
            x_vec, b_vec = pmg.fine_shell.create_vecs()
            ksp = pmg.create_ksp(rtol=1e-11, max_it=500)
            try:
                b_arr = op_rhs.apply_numpy(m2)
                b_arr[bc2] = 0.0
                b_vec.setArray(b_arr)

                ksp.solve(b_vec, x_vec)
                assert ksp.getConvergedReason() > 0

                u_sol = x_vec.getArray(readonly=True).copy()
                l2, _ = compute_l2_h1_errors(
                    coords, cells, dm2, el2, u_sol, _u_exact_3d, block_size=3
                )
                hs.append(1.0 / n_grid)
                l2_errs.append(l2)
            finally:
                ksp.destroy()
                b_vec.destroy()
                x_vec.destroy()

    rates = convergence_rates(hs, l2_errs)
    assert rates[-1] > 2.85, f"Expected 3D hex Q2 elasticity L2 rate ~3.0, got {rates}"
