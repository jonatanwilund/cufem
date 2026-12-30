"""Problem test: 2D Symmetric Interior Penalty Discontinuous Galerkin (SIPG) Poisson."""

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
    extract_facets,
    rect_mesh,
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
def test_problem_2d_sipg_dg_poisson_mms(
    cell_type: Literal["triangle", "quadrilateral"],
    degree: int,
) -> None:
    """2D SIPG DG Poisson (dx + dS + ds) with non-atomic DG scatter and MMS convergence."""
    skip_unless_float64()

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(2,)))
    el = basix.ufl.element("DG", cell_type, degree)
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)
    n = ufl.FacetNormal(dom)
    gamma_c = ufl.Constant(dom)  # Penalty alpha / h

    u_ex = ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1]) + 0.3 * x[0] * x[0] * x[1]
    f_rhs = -ufl.div(ufl.grad(u_ex))

    q_deg = max(2 * degree + 2, 4)
    dx_q = ufl.dx(metadata={"quadrature_degree": q_deg})
    dS_q = ufl.dS(metadata={"quadrature_degree": q_deg})
    ds_q = ufl.ds(metadata={"quadrature_degree": q_deg})

    # Full SIPG bilinear form across volume (dx), interior facets (dS), and Nitsche boundary (ds)
    a_sipg = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_q
        - ufl.inner(ufl.avg(ufl.grad(u)), ufl.jump(v, n)) * dS_q
        - ufl.inner(ufl.jump(u, n), ufl.avg(ufl.grad(v))) * dS_q
        + gamma_c * ufl.inner(ufl.jump(u), ufl.jump(v)) * dS_q
        - ufl.dot(ufl.grad(u), n) * v * ds_q
        - ufl.dot(ufl.grad(v), n) * u * ds_q
        + gamma_c * u * v * ds_q
    )
    L_sipg = f_rhs * v * dx_q + (-ufl.dot(ufl.grad(v), n) * u_ex + gamma_c * u_ex * v) * ds_q

    def u_exact_np(pts: np.ndarray) -> np.ndarray:
        return (
            np.sin(np.pi * pts[:, 0]) * np.sin(np.pi * pts[:, 1]) + 0.3 * pts[:, 0] ** 2 * pts[:, 1]
        )

    opts = CompileOptions()
    op_rhs = compile_form(L_sipg, mode="residual", compile_options=opts, warn_on_spills=False)
    assert_zero_spills(op_rhs)

    ns = [4, 8, 16] if degree == 1 else [3, 6, 12]
    hs: list[float] = []
    l2_errs: list[float] = []

    for n_grid in ns:
        h = 1.0 / n_grid
        # Coercive SIPG penalty scaling as C * p*(p+1) / h
        gamma_val = 12.0 * degree * (degree + 1) / h
        coords, cells = rect_mesh(n_grid, n_grid, cell_type)
        ext_f, int_f = extract_facets(cells, cell_type)
        dofmap, dof_coords = build_element_dofmap(
            coords, cells, el.basix_element, discontinuous=True
        )

        with MeshGPU(coords, cells, dofmap, num_dofs=dof_coords.shape[0]) as mesh:
            mesh.set_exterior_facets(ext_f)
            mesh.set_interior_facets(int_f)
            with MatShell(
                a_sipg,
                mesh,
                constants=[gamma_val],
                compile_options=CompileOptions(warn_on_spills=False),
            ) as shell:
                assert_zero_spills(shell.action_op, shell.diagonal_op)
                x_vec, b_vec = shell.create_vecs()
                ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                try:
                    b_vec.setArray(op_rhs.apply_numpy(mesh, constants=[gamma_val]))
                    ksp.setOperators(shell.mat)
                    ksp.setType(PETSc.KSP.Type.CG)
                    ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                    ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=4000)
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
    assert rates[-1] > (degree + 1) - 0.15, (
        f"Expected SIPG DG{degree} L2 rate ~{degree + 1}, got {rates}"
    )
