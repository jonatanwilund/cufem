"""Problem test: 3D finite-strain compressible Neo-Hookean hyperelasticity (full SNES solve)."""

from __future__ import annotations

from typing import Literal

import basix.ufl
import numpy as np
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU  # noqa: E402
from cufem.petsc import SNESProblem  # noqa: E402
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


def _u_exact_neohookean(pts: np.ndarray) -> np.ndarray:
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    amp = 0.08
    return amp * np.column_stack(
        [
            x * (1.0 - x) * np.sin(np.pi * y) * np.sin(np.pi * z),
            y * (1.0 - y) * np.sin(np.pi * x) * np.sin(np.pi * z),
            z * (1.0 - z) * np.sin(np.pi * x) * np.sin(np.pi * y),
        ]
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
@pytest.mark.parametrize("cell_type", ["tetrahedron", "hexahedron"])
def test_problem_3d_neohookean_hyperelasticity_snes_mms(
    cell_type: Literal["tetrahedron", "hexahedron"],
) -> None:
    """3D finite-strain Neo-Hookean hyperelasticity: full Newton-Krylov SNES + Block-Jacobi."""
    skip_unless_float64()

    mu, lam = 1.2, 2.5
    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(3,)))
    el_vec = basix.ufl.element("Lagrange", cell_type, 1, shape=(3,))
    el_sc = basix.ufl.element("Lagrange", cell_type, 1)
    V = ufl.FunctionSpace(dom, el_vec)
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)

    I3 = ufl.Identity(3)

    def piola1(F_mat: ufl.core.expr.Expr) -> ufl.core.expr.Expr:
        J = ufl.det(F_mat)
        FinvT = ufl.inv(F_mat).T
        return mu * (F_mat - FinvT) + lam * ufl.ln(J) * FinvT

    # Manufactured finite-strain displacement (homogeneous Dirichlet on all 6 faces)
    amp = 0.08
    u_ex = amp * ufl.as_vector(
        [
            x[0] * (1.0 - x[0]) * ufl.sin(np.pi * x[1]) * ufl.sin(np.pi * x[2]),
            x[1] * (1.0 - x[1]) * ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[2]),
            x[2] * (1.0 - x[2]) * ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1]),
        ]
    )
    F_ex = I3 + ufl.grad(u_ex)
    body_force = -ufl.div(piola1(F_ex))

    F_def = I3 + ufl.grad(u)
    dx_q = ufl.dx(metadata={"quadrature_degree": 3})
    F_res = (ufl.inner(piola1(F_def), ufl.grad(v)) - ufl.inner(body_force, v)) * dx_q

    hs: list[float] = []
    l2_errs: list[float] = []

    for n_grid in (3, 6):
        coords, cells = box_mesh(n_grid, n_grid, n_grid, cell_type)
        dofmap, dof_coords = build_element_dofmap(coords, cells, el_sc.basix_element)
        bc_dofs = select_boundary_dofs(
            dof_coords,
            full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0), (0.0, 1.0))),
            block_size=3,
        )

        with (
            MeshGPU(
                coords, cells, dofmap, num_dofs=dof_coords.shape[0], block_size=3, bc_dofs=bc_dofs
            ) as mesh,
            SNESProblem(
                F_res, u, mesh, compile_options=CompileOptions(warn_on_spills=False)
            ) as prob,
        ):
            prob.snes.setType(PETSc.SNES.Type.NEWTONLS)
            prob.snes.setTolerances(rtol=1e-10, atol=1e-12, max_it=20)
            ksp = prob.snes.getKSP()
            ksp.setType(PETSc.KSP.Type.CG)
            ksp.setTolerances(rtol=1e-9, atol=1e-13, max_it=1000)
            bj = prob.attach_block_jacobi(ksp.getPC())
            assert_zero_spills(prob.residual_op, prob.jac_action_op, prob.jac_diag_op)
            # 3D Neo-Hookean 4th-order tangent block_diagonal (54 roots) stays nearly spill-free
            assert bj.block_diag_op.compiled.stats.local_size_bytes <= 128

            u_vec = prob.create_vec()
            r_vec = prob.create_vec()
            try:
                u_vec.set(0.0)
                prob.snes.solve(None, u_vec)
                assert prob.snes.getConvergedReason() > 0
                assert prob.snes.getIterationNumber() <= 8

                prob.evaluate_residual(u_vec, r_vec)
                assert r_vec.norm() < 1e-10

                u_sol = u_vec.getArray(readonly=True).copy()
                np.testing.assert_allclose(u_sol[bc_dofs], 0.0, atol=1e-12)
                l2, _ = compute_l2_h1_errors(
                    coords, cells, dofmap, el_sc, u_sol, _u_exact_neohookean, block_size=3
                )
                hs.append(1.0 / n_grid)
                l2_errs.append(l2)
            finally:
                u_vec.destroy()
                r_vec.destroy()

    rates = convergence_rates(hs, l2_errs)
    assert rates[-1] > 1.85, f"Expected 3D Neo-Hookean L2 rate ~2.0, got {rates}"
