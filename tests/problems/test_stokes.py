"""Problem test: 2D incompressible Taylor-Hood Stokes via MatNest + PCFIELDSPLIT."""

from __future__ import annotations

from typing import Literal

import basix.ufl
import numpy as np
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU, compile_form  # noqa: E402
from cufem.petsc import BlockMatShell, MatShell  # noqa: E402
from tests.problems._helpers import (  # noqa: E402
    assert_zero_spills,
    build_element_dofmap,
    compute_divergence_l2,
    compute_l2_h1_errors,
    convergence_rates,
    full_box_boundary_predicate,
    rect_mesh,
    select_boundary_dofs,
    skip_unless_float64,
)


def _u_exact_stokes(pts: np.ndarray) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    sx, cx = np.sin(np.pi * x), np.cos(np.pi * x)
    sy, cy = np.sin(np.pi * y), np.cos(np.pi * y)
    ux = 2.0 * np.pi * sx * sx * sy * cy
    uy = -2.0 * np.pi * sx * cx * sy * sy
    return np.column_stack([ux, uy])


def _p_exact_stokes(pts: np.ndarray) -> np.ndarray:
    return np.cos(np.pi * pts[:, 0]) * np.cos(np.pi * pts[:, 1])


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.problem
@pytest.mark.parametrize("cell_type", ["triangle", "quadrilateral"])
def test_problem_2d_taylor_hood_stokes_mms(
    cell_type: Literal["triangle", "quadrilateral"],
) -> None:
    """2D Taylor-Hood (P2-P1 / Q2-Q1) Stokes on GPU with MatNest + MINRES + PCFIELDSPLIT."""
    skip_unless_float64()

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(2,)))
    el_u = basix.ufl.element("Lagrange", cell_type, 2, shape=(2,))
    el_u_sc = basix.ufl.element("Lagrange", cell_type, 2)
    el_p = basix.ufl.element("Lagrange", cell_type, 1)
    W = ufl.FunctionSpace(dom, basix.ufl.mixed_element([el_u, el_p]))
    V_u = ufl.FunctionSpace(dom, el_u)
    V_p = ufl.FunctionSpace(dom, el_p)

    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)
    x = ufl.SpatialCoordinate(dom)

    # Exact stream-function MMS: psi = sin^2(pi x) sin^2(pi y) -> div(u) == 0, u == 0 on dOmega
    sx, cx = ufl.sin(np.pi * x[0]), ufl.cos(np.pi * x[0])
    sy, cy = ufl.sin(np.pi * x[1]), ufl.cos(np.pi * x[1])
    u_ex = ufl.as_vector([2.0 * np.pi * sx * sx * sy * cy, -2.0 * np.pi * sx * cx * sy * sy])
    p_ex = cx * cy
    f_rhs = -ufl.div(ufl.grad(u_ex)) + ufl.grad(p_ex)

    dx_q = ufl.dx(metadata={"quadrature_degree": 6})
    a_stokes = (ufl.inner(ufl.grad(u), ufl.grad(v)) - p * ufl.div(v) - q * ufl.div(u)) * dx_q

    v_u = ufl.TestFunction(V_u)
    L_u = ufl.inner(f_rhs, v_u) * dx_q
    p_tr, q_te = ufl.TrialFunction(V_p), ufl.TestFunction(V_p)
    a_mp = (p_tr * q_te) * dx_q

    opts = CompileOptions()
    op_rhs_u = compile_form(L_u, mode="residual", compile_options=opts, warn_on_spills=False)
    assert_zero_spills(op_rhs_u)

    hs: list[float] = []
    u_l2_errs: list[float] = []
    p_l2_errs: list[float] = []
    div_errs: list[float] = []

    for n_grid in (4, 8, 16):
        coords, cells = rect_mesh(n_grid, n_grid, cell_type)
        dm_u, dc_u = build_element_dofmap(coords, cells, el_u_sc.basix_element)
        dm_p, dc_p = build_element_dofmap(coords, cells, el_p.basix_element)
        bc_u = select_boundary_dofs(
            dc_u, full_box_boundary_predicate(((0.0, 1.0), (0.0, 1.0))), block_size=2
        )

        with (
            MeshGPU(coords, cells, dm_u, num_dofs=dc_u.shape[0], block_size=2, bc_dofs=bc_u) as m_u,
            MeshGPU(coords, cells, dm_p, num_dofs=dc_p.shape[0], block_size=1) as m_p,
            BlockMatShell(
                a_stokes, [m_u, m_p], compile_options=CompileOptions(warn_on_spills=False)
            ) as blk,
            MatShell(a_mp, m_p, compile_options=CompileOptions(warn_on_spills=False)) as mp_shell,
        ):
            for row in blk.sub_shells:
                for sh in row:
                    if sh is not None:
                        assert_zero_spills(sh.action_op, sh.diagonal_op)
            assert_zero_spills(mp_shell.action_op, mp_shell.diagonal_op)

            # Symmetric positive-definite block-diagonal preconditioner P = diag(A_uu, M_p)
            a_uu_shell = blk.sub_shells[0][0]
            assert a_uu_shell is not None
            p_mat = PETSc.Mat().createNest(
                [[a_uu_shell.mat, None], [None, mp_shell.mat]], comm=PETSc.COMM_SELF
            )
            p_mat.setVecType(PETSc.Vec.Type.CUDA)
            p_mat.setUp()

            # Constant pressure nullspace vector z_null = [0, 1] / ||[0, 1]||
            z_null = blk.create_nest_vec()
            z_null.getNestSubVecs()[0].set(0.0)
            z_null.getNestSubVecs()[1].set(1.0)
            z_null.normalize()
            nullspace = PETSc.NullSpace().create(constant=False, vectors=[z_null])
            blk.mat.setNullSpace(nullspace)

            b_nest = blk.create_nest_vec()
            x_nest = blk.create_nest_vec()
            ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
            try:
                b_u_arr = op_rhs_u.apply_numpy(m_u)
                b_u_arr[bc_u] = 0.0
                b_nest.getNestSubVecs()[0].setArray(b_u_arr)
                b_nest.getNestSubVecs()[1].set(0.0)
                nullspace.remove(b_nest)

                ksp.setOperators(blk.mat, p_mat)
                ksp.setType(PETSc.KSP.Type.MINRES)
                ksp.setTolerances(rtol=1e-10, atol=1e-13, max_it=800)

                pc = ksp.getPC()
                pc.setType(PETSc.PC.Type.FIELDSPLIT)
                pc.setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
                is_u, is_p = blk.get_fieldsplit_is()
                pc.setFieldSplitIS(("u", is_u), ("p", is_p))
                pc.setUp()
                sub_ksps = pc.getFieldSplitSubKSP()
                sub_ksps[0].setType(PETSc.KSP.Type.CG)
                sub_ksps[0].getPC().setType(PETSc.PC.Type.JACOBI)
                sub_ksps[0].setTolerances(rtol=1e-4, max_it=200)
                sub_ksps[1].setType(PETSc.KSP.Type.CG)
                sub_ksps[1].getPC().setType(PETSc.PC.Type.JACOBI)
                sub_ksps[1].setTolerances(rtol=1e-4, max_it=50)

                ksp.solve(b_nest, x_nest)
                assert ksp.getConvergedReason() > 0

                u_sol = x_nest.getNestSubVecs()[0].getArray(readonly=True).copy()
                p_sol = x_nest.getNestSubVecs()[1].getArray(readonly=True).copy()
                # Shift pressure to zero mean via exact L2 integration (int_Omega p dx = 0)
                ones_p = np.ones(m_p.total_dofs, dtype=np.float64)
                p_mean = float(np.dot(p_sol, mp_shell.action_op.apply_numpy(m_p, ones_p)))
                p_sol -= p_mean

                u_l2, _ = compute_l2_h1_errors(
                    coords, cells, dm_u, el_u_sc, u_sol, _u_exact_stokes, block_size=2
                )
                p_l2, _ = compute_l2_h1_errors(coords, cells, dm_p, el_p, p_sol, _p_exact_stokes)
                div_l2 = compute_divergence_l2(coords, cells, dm_u, el_u_sc, u_sol)

                hs.append(1.0 / n_grid)
                u_l2_errs.append(u_l2)
                p_l2_errs.append(p_l2)
                div_errs.append(div_l2)
            finally:
                ksp.destroy()
                b_nest.destroy()
                x_nest.destroy()
                nullspace.destroy()
                z_null.destroy()
                p_mat.destroy()

    u_rates = convergence_rates(hs, u_l2_errs)
    p_rates = convergence_rates(hs, p_l2_errs)
    div_rates = convergence_rates(hs, div_errs)
    assert u_rates[-1] > 2.85, f"Expected Stokes velocity L2 rate ~3.0, got {u_rates}"
    assert p_rates[-1] > 1.85, f"Expected Stokes pressure L2 rate ~2.0, got {p_rates}"
    assert div_rates[-1] > 1.80, f"Expected Stokes ||div u_h|| rate ~2.0, got {div_rates}"
    # Relative divergence ||div u_h||_{L2} / ||u||_{H1} is < 1% (||u||_{H1} ~ 22 for this stream fn)
    assert div_errs[-1] < 0.15
