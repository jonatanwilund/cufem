"""End-to-end equivalence tests comparing cufem.dolfinx against live DOLFINx assembly.

Skipped automatically when ``dolfinx`` is not installed; run explicitly in a DOLFINx
environment via ``pytest -v -m dolfinx tests/correctness/test_dolfinx_equivalence.py``.
"""

from __future__ import annotations

import basix.ufl
import numpy as np
import pytest
import ufl

dolfinx = pytest.importorskip("dolfinx")
MPI = pytest.importorskip("mpi4py.MPI")
PETSc = pytest.importorskip("petsc4py.PETSc")

from dolfinx import fem, mesh  # noqa: E402
from dolfinx.fem import petsc as fem_petsc  # noqa: E402

import cufem.dolfinx as cdx  # noqa: E402
from cufem import CompileOptions  # noqa: E402
from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel, to_device  # noqa: E402


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_equivalence_poisson_subdomains_and_inhomogeneous_bcs() -> None:
    """Compare cufem.dolfinx.LinearProblem vs dolfinx.fem.petsc.LinearProblem to 1e-10."""
    msh = mesh.create_unit_square(MPI.COMM_SELF, 12, 12, mesh.CellType.quadrilateral)
    V = fem.functionspace(msh, ("Lagrange", 2))
    W0 = fem.functionspace(msh, ("DG", 0))

    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    left_cells = mesh.locate_entities(msh, tdim, lambda x: x[0] <= 0.5 + 1e-12)
    all_cells = np.arange(msh.topology.index_map(tdim).size_local, dtype=np.int32)
    c_vals = np.full(all_cells.size, 2, dtype=np.int32)
    c_vals[left_cells] = 1
    cell_tags = mesh.meshtags(msh, tdim, all_cells, c_vals)

    robin_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 0.0))
    neum_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 1.0))
    f_idx = np.concatenate([robin_facets, neum_facets]).astype(np.int32)
    f_val = np.concatenate(
        [
            np.full(robin_facets.size, 10, dtype=np.int32),
            np.full(neum_facets.size, 20, dtype=np.int32),
        ]
    )
    order = np.argsort(f_idx)
    facet_tags = mesh.meshtags(msh, fdim, f_idx[order], f_val[order])

    kappa = fem.Function(W0)
    kappa.interpolate(lambda x: 1.0 + 0.5 * x[0] + 0.25 * x[1])
    beta = fem.Constant(msh, np.array([0.3, -0.2], dtype=np.float64))
    alpha = fem.Constant(msh, 1.5)

    dx = ufl.Measure("dx", domain=msh, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)

    a = (
        kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(1)
        + 2.0 * kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(2)
        + ufl.dot(beta, ufl.grad(u)) * v * dx
        + alpha * u * v * ds(10)
    )
    L = (1.0 + x[0] * x[1]) * v * dx + 0.5 * v * ds(20)

    dir_facets = mesh.locate_entities_boundary(
        msh, fdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
    )
    dir_dofs = fem.locate_dofs_topological(V, fdim, dir_facets)
    u_D = fem.Function(V)
    u_D.interpolate(lambda x: 1.0 + 0.5 * x[0] - 0.3 * x[1] ** 2)
    bcs = [fem.dirichletbc(u_D, dir_dofs)]

    # Reference DOLFINx direct solve
    ref_prob = fem_petsc.LinearProblem(
        a,
        L,
        bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="ref_poisson_",
    )
    u_ref = ref_prob.solve()

    # GPU matrix-free cufem.dolfinx solve
    u_gpu = fem.Function(V)
    opts = CompileOptions()
    with cdx.LinearProblem(
        a,
        L,
        bcs=bcs,
        u=u_gpu,
        petsc_options={"ksp_type": "gmres", "ksp_rtol": 1e-12, "ksp_atol": 1e-14},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        prob.solve()
        assert prob.ksp.getConvergedReason() > 0

    np.testing.assert_allclose(u_gpu.x.array, u_ref.x.array, rtol=1e-10, atol=1e-10)

    # Compare rank-0 scalar functional assembly
    J = (ufl.inner(ufl.grad(u_gpu), ufl.grad(u_gpu)) + u_gpu * u_gpu) * dx(1) + u_gpu * ds(10)
    j_ref = float(fem.assemble_scalar(fem.form(J)))
    j_gpu = cdx.assemble_scalar(J, compile_options=opts, warn_on_spills=False)
    assert j_gpu == pytest.approx(j_ref, rel=1e-12)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_equivalence_vector_subspace_bc_and_dg_sipg() -> None:
    """Compare vector elasticity with V.sub(i) BC and SIPG DG (dS) vs DOLFINx reference."""
    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 8, 8, mesh.CellType.triangle)
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    # Part A: 2D P2 vector elasticity with V.sub(1) subspace BC + BlockJacobiPC
    V = fem.functionspace(msh, ("Lagrange", 2, (2,)))
    left = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0.0))
    bottom = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 0.0))
    dofs_left = fem.locate_dofs_topological(V, fdim, left)
    dofs_bot_y = fem.locate_dofs_topological(V.sub(1), fdim, bottom)
    bcs = [
        fem.dirichletbc(np.array([0.1, 0.0], dtype=np.float64), dofs_left, V),
        fem.dirichletbc(np.float64(0.0), dofs_bot_y, V.sub(1)),
    ]

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    eps = lambda w: ufl.sym(ufl.grad(w))  # noqa: E731
    sigma = lambda w: 2.0 * eps(w) + 1.5 * ufl.tr(eps(w)) * ufl.Identity(2)  # noqa: E731
    a = ufl.inner(sigma(u), ufl.grad(v)) * ufl.dx
    L = ufl.inner(ufl.as_vector([0.0, -1.0]), v) * ufl.dx

    u_ref = fem_petsc.LinearProblem(
        a,
        L,
        bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="ref_elas_",
    ).solve()

    u_gpu = fem.Function(V)
    with cdx.LinearProblem(
        a,
        L,
        bcs=bcs,
        u=u_gpu,
        petsc_options={"ksp_type": "cg", "ksp_rtol": 1e-12, "ksp_atol": 1e-14},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        prob.shell.attach_block_jacobi(prob.ksp.getPC())
        prob.solve()
        assert prob.ksp.getConvergedReason() > 0

    np.testing.assert_allclose(u_gpu.x.array, u_ref.x.array, rtol=1e-10, atol=1e-10)

    # Part B: 2D DG1 SIPG Poisson (dx + dS + ds) with native ufl.CellDiameter penalty
    Vdg = fem.functionspace(msh, ("DG", 1))
    ud, vd = ufl.TrialFunction(Vdg), ufl.TestFunction(Vdg)
    n = ufl.FacetNormal(msh)
    h = ufl.CellDiameter(msh)
    h_avg = 0.5 * (h("+") + h("-"))
    gamma_int = 10.0 / h_avg
    gamma_ext = 10.0 / h

    a_dg = (
        ufl.inner(ufl.grad(ud), ufl.grad(vd)) * ufl.dx
        - ufl.inner(ufl.avg(ufl.grad(ud)), ufl.jump(vd, n)) * ufl.dS
        - ufl.inner(ufl.jump(ud, n), ufl.avg(ufl.grad(vd))) * ufl.dS
        + gamma_int * ufl.dot(ufl.jump(ud, n), ufl.jump(vd, n)) * ufl.dS
        - ufl.inner(ufl.grad(ud), vd * n) * ufl.ds
        - ufl.inner(ud * n, ufl.grad(vd)) * ufl.ds
        + gamma_ext * ud * vd * ufl.ds
    )
    L_dg = 1.0 * vd * ufl.dx

    u_dg_ref = fem_petsc.LinearProblem(
        a_dg,
        L_dg,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="ref_dg_",
    ).solve()

    u_dg_gpu = fem.Function(Vdg)
    with cdx.LinearProblem(
        a_dg,
        L_dg,
        u=u_dg_gpu,
        petsc_options={"ksp_type": "cg", "ksp_rtol": 1e-12, "ksp_atol": 1e-14},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob_dg:
        prob_dg.solve()
        assert prob_dg.ksp.getConvergedReason() > 0

    np.testing.assert_allclose(u_dg_gpu.x.array, u_dg_ref.x.array, rtol=1e-10, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_equivalence_snes_ts_and_pmultigrid() -> None:
    """Verify snes_problem, ts_problem (BDF2 + GPU bc_updater), and 3D Q1->Q2 p_multigrid."""
    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 6, 6, mesh.CellType.quadrilateral)
    V = fem.functionspace(msh, ("Lagrange", 1))
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    bdry_facets = mesh.locate_entities_boundary(
        msh,
        fdim,
        lambda x: (
            np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
        ),
    )
    bc_dofs = fem.locate_dofs_topological(V, fdim, bdry_facets)

    # Part A: Nonlinear p-Laplacian via cdx.snes_problem (exact linear solution u = 1 + 2x - y)
    u_nl = fem.Function(V)
    v = ufl.TestFunction(V)
    u_D = fem.Function(V)
    u_D.interpolate(lambda x: 1.0 + 2.0 * x[0] - x[1])
    bcs_nl = [fem.dirichletbc(u_D, bc_dofs)]

    F_nl = (
        (1.0 + ufl.inner(ufl.grad(u_nl), ufl.grad(u_nl)))
        * ufl.inner(ufl.grad(u_nl), ufl.grad(v))
        * ufl.dx
    )
    with cdx.snes_problem(
        F_nl, u_nl, bcs=bcs_nl, compile_options=opts, warn_on_spills=False
    ) as prob:
        u_vec = cdx.function_to_cuda_vec(u_nl)
        prob.apply_bc_to_vec(u_vec)
        prob.snes.setTolerances(rtol=1e-11, atol=1e-12)
        prob.snes.solve(None, u_vec)
        assert prob.snes.getConvergedReason() > 0
        cdx.cuda_vec_to_function(u_vec, u_nl)
        u_vec.destroy()

    np.testing.assert_allclose(u_nl.x.array, u_D.x.array, rtol=1e-10, atol=1e-10)

    # Part B: Transient heat equation via cdx.ts_problem (u(x, y, t) = t + x + 2y)
    u_t = fem.Function(V)
    udot_t = fem.Function(V)
    t_c = fem.Constant(msh, 0.0)
    nu_c = fem.Constant(msh, 0.5)
    F_ts = (udot_t * v + nu_c * ufl.inner(ufl.grad(u_t), ufl.grad(v)) - 1.0 * v) * ufl.dx

    u_t.interpolate(lambda x: x[0] + 2.0 * x[1])
    bcs_t0 = [fem.dirichletbc(u_t, bc_dofs)]

    bc_src = """
extern "C" __global__ void test_dx_real_time_bc(
    int n, double t, const double* __restrict__ base, double* __restrict__ g
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = t + base[i];
}
""".lstrip()
    ker = compile_cuda_kernel(bc_src, "test_dx_real_time_bc", warn_on_spills=False)
    n_tot = u_t.x.array.size

    with cdx.mesh_from_dolfinx(V, bcs=bcs_t0) as ts_mesh:
        d_base = to_device(
            np.ascontiguousarray(u_t.x.array, dtype=np.float64),
            device=ts_mesh.device,
            stream=ts_mesh.stream,
        )
        ts_mesh.stream.sync()

        def _updater(t_val: float, d_g: object, stream: object) -> None:
            ker.launch(
                stream, (n_tot + 255) // 256, 256, np.int32(n_tot), np.float64(t_val), d_base, d_g
            )

        with cdx.ts_problem(
            F_ts,
            u_t,
            udot_t,
            bcs=bcs_t0,
            mesh_gpu=ts_mesh,
            time_constant=t_c,
            bc_updater=_updater,
            ts_type="bdf",
            bdf_order=2,
            compile_options=opts,
            warn_on_spills=False,
        ) as tprob:
            u_vec = cdx.function_to_cuda_vec(u_t)
            tprob.ts.setTime(0.0)
            tprob.ts.setTimeStep(0.05)
            tprob.ts.setMaxTime(0.2)
            tprob.ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)
            tprob.ts.solve(u_vec)
            cdx.cuda_vec_to_function(u_vec, u_t)
            u_vec.destroy()
        d_base.close()

    pts = V.tabulate_dof_coordinates()
    expected_t = 0.2 + pts[:, 0] + 2.0 * pts[:, 1]
    np.testing.assert_allclose(u_t.x.array, expected_t, rtol=1e-10, atol=1e-10)

    # Part C: 3D Q2 hex Poisson with cdx.p_multigrid (Q1 -> Q2) vs DOLFINx direct solve
    msh3 = mesh.create_unit_cube(MPI.COMM_SELF, 4, 4, 4, mesh.CellType.hexahedron)
    V_q1 = fem.functionspace(msh3, ("Lagrange", 1))
    V_q2 = fem.functionspace(msh3, ("Lagrange", 2))
    msh3.topology.create_connectivity(2, 3)

    def _cube_bd(x: np.ndarray) -> np.ndarray:
        return (
            np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
            | np.isclose(x[2], 0.0)
            | np.isclose(x[2], 1.0)
        )

    bd_f3 = mesh.locate_entities_boundary(msh3, 2, _cube_bd)
    a_levels = []
    bcs_levels = []
    for V_l in (V_q1, V_q2):
        ul, vl = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
        a_levels.append(ufl.inner(ufl.grad(ul), ufl.grad(vl)) * ufl.dx)
        dofs_l = fem.locate_dofs_topological(V_l, 2, bd_f3)
        bcs_levels.append([fem.dirichletbc(np.float64(0.0), dofs_l, V_l)])

    vf3 = ufl.TestFunction(V_q2)
    L3 = 1.0 * vf3 * ufl.dx
    u3_ref = fem_petsc.LinearProblem(
        a_levels[-1],
        L3,
        bcs=bcs_levels[-1],
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="ref_pmg3d_",
    ).solve()

    with cdx.p_multigrid(
        a_levels,
        [V_q1, V_q2],
        bcs=bcs_levels,
        compile_options=opts,
    ) as pmg:
        b_vec = cdx.assemble_vector(
            L3, mesh_gpu=pmg.fine_shell.mesh, zero_bc_dofs=True, compile_options=opts
        )
        x_vec, _ = pmg.fine_shell.create_vecs()
        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp.setOperators(pmg.fine_shell.mat)
        ksp.setType("cg")
        ksp.setTolerances(rtol=1e-11, atol=1e-14)
        pmg.configure_pc(ksp.getPC())
        ksp.solve(b_vec, x_vec)
        assert ksp.getConvergedReason() > 0
        u3_gpu = fem.Function(V_q2)
        cdx.cuda_vec_to_function(x_vec, u3_gpu)
        ksp.destroy()
        x_vec.destroy()
        b_vec.destroy()

    np.testing.assert_allclose(u3_gpu.x.array, u3_ref.x.array, rtol=1e-9, atol=1e-9)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_equivalence_stokes_block() -> None:
    """Verify Q2-Q1 Stokes block_mat_shell (Poiseuille) with MINRES + PCFIELDSPLIT."""
    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 6, 6, mesh.CellType.quadrilateral)
    msh.topology.create_connectivity(1, 2)

    V_u = fem.functionspace(msh, ("Lagrange", 2, (2,)))
    V_p = fem.functionspace(msh, ("Lagrange", 1))
    W = ufl.FunctionSpace(
        msh.ufl_domain(),
        basix.ufl.mixed_element([V_u.ufl_element(), V_p.ufl_element()]),
    )
    u_m, p_m = ufl.TrialFunctions(W)
    v_m, q_m = ufl.TestFunctions(W)
    a_stokes = (
        ufl.inner(ufl.grad(u_m), ufl.grad(v_m)) - p_m * ufl.div(v_m) - q_m * ufl.div(u_m)
    ) * ufl.dx

    u_bd_f = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: (
            np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
        ),
    )
    u_bc_dofs = fem.locate_dofs_topological(V_u, 1, u_bd_f)
    u_in = fem.Function(V_u)
    u_in.interpolate(lambda x: np.vstack([4.0 * x[1] * (1.0 - x[1]), np.zeros_like(x[0])]))

    p_bc_dofs = np.array([0], dtype=np.int32)
    bcs_u = [fem.dirichletbc(u_in, u_bc_dofs)]
    bcs_p = [fem.dirichletbc(np.float64(0.0), p_bc_dofs, V_p)]

    p_tr, q_te = ufl.TrialFunction(V_p), ufl.TestFunction(V_p)
    a_pmass = p_tr * q_te * ufl.dx

    with (
        cdx.block_mat_shell(
            a_stokes,
            [V_u, V_p],
            bcs=[bcs_u, bcs_p],
            compile_options=opts,
            warn_on_spills=False,
        ) as bshell,
        cdx.mat_shell(a_pmass, bcs=bcs_p, compile_options=opts, warn_on_spills=False) as pm_sh,
    ):
        b_nest = bshell.create_nest_vec()
        x_nest = bshell.create_nest_vec()
        b_nest.set(0.0)
        bshell.lift_rhs(b_nest)
        P_nest = PETSc.Mat().createNest(
            [[bshell.sub_shells[0][0].mat, None], [None, pm_sh.mat]],  # type: ignore[union-attr]
            comm=PETSc.COMM_SELF,
        )
        P_nest.setVecType(PETSc.Vec.Type.CUDA)
        P_nest.setUp()

        ksp_s = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp_s.setOperators(bshell.mat, P_nest)
        ksp_s.setType("minres")
        ksp_s.setTolerances(rtol=1e-10, max_it=400)
        pc_s = ksp_s.getPC()
        pc_s.setType("fieldsplit")
        is_u, is_p = bshell.get_fieldsplit_is()
        pc_s.setFieldSplitIS(("u", is_u), ("p", is_p))
        pc_s.setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
        pc_s.setUp()
        sub_ksps = pc_s.getFieldSplitSubKSP()
        sub_ksps[0].setType("cg")
        sub_ksps[0].getPC().setType("jacobi")
        sub_ksps[0].setTolerances(rtol=1e-6)
        sub_ksps[1].setType("cg")
        sub_ksps[1].getPC().setType("jacobi")
        sub_ksps[1].setTolerances(rtol=1e-6)

        ksp_s.solve(b_nest, x_nest)
        assert ksp_s.getConvergedReason() > 0
        u_sol, _ = x_nest.getNestSubVecs()
        np.testing.assert_allclose(u_sol.getArray(), u_in.x.array, rtol=1e-8, atol=1e-8)

        ksp_s.destroy()
        P_nest.destroy()
        b_nest.destroy()
        x_nest.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_geometry_quantities_equivalence() -> None:
    """Compare cufem.dolfinx.assemble_scalar vs DOLFINx CPU for geometric quantities."""
    opts = CompileOptions()

    for cell_type in (
        mesh.CellType.triangle,
        mesh.CellType.quadrilateral,
        mesh.CellType.tetrahedron,
        mesh.CellType.hexahedron,
    ):
        if cell_type in (mesh.CellType.triangle, mesh.CellType.quadrilateral):
            msh = mesh.create_rectangle(MPI.COMM_SELF, [(0.0, 0.0), (2.0, 1.0)], [4, 3], cell_type)
        else:
            msh = mesh.create_box(
                MPI.COMM_SELF, [(0.0, 0.0, 0.0), (2.0, 1.5, 1.0)], [2, 2, 2], cell_type
            )
        V = fem.functionspace(msh, ("Lagrange", 1))
        forms = [
            ufl.CellDiameter(msh) * ufl.dx,
            ufl.MinCellEdgeLength(msh) * ufl.dx,
            ufl.MaxCellEdgeLength(msh) * ufl.dx,
        ]
        if cell_type in (mesh.CellType.triangle, mesh.CellType.tetrahedron):
            forms.extend(
                [
                    ufl.CellVolume(msh) * ufl.dx,
                    ufl.Circumradius(msh) * ufl.dx,
                    ufl.FacetArea(msh) * ufl.ds,
                    ufl.FacetArea(msh)("+") * ufl.dS,
                ]
            )
        for J in forms:
            ref = float(fem.assemble_scalar(fem.form(J)))
            gpu = cdx.assemble_scalar(J, V=V, compile_options=opts, warn_on_spills=False)
            assert gpu == pytest.approx(ref, rel=1e-11, abs=1e-11)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_linear_problem_dynamic_updates() -> None:
    """Verify zero-reallocation LinearProblem updates and warm_start=True."""
    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 10, 10, mesh.CellType.quadrilateral)
    V = fem.functionspace(msh, ("Lagrange", 2))
    msh.topology.create_connectivity(1, 2)
    bdry = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: (
            np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
        ),
    )
    bc_dofs = fem.locate_dofs_topological(V, 1, bdry)

    kappa = fem.Function(V)
    rhs_f = fem.Function(V)
    c_scale = fem.Constant(msh, 1.0)
    c_rhs = fem.Constant(msh, 1.0)
    g_fun = fem.Function(V)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (c_scale * kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    L = (c_rhs * rhs_f + kappa * 0.1) * v * ufl.dx
    bcs = [fem.dirichletbc(g_fun, bc_dofs)]

    # Set step 0 data
    kappa.interpolate(lambda x: 1.0 + 0.5 * x[0])
    rhs_f.interpolate(lambda x: 1.0 + x[1])
    g_fun.interpolate(lambda x: 0.2 * x[0] + 0.1 * x[1])

    u_gpu = fem.Function(V)
    with cdx.LinearProblem(
        a,
        L,
        bcs=bcs,
        u=u_gpu,
        petsc_options={"ksp_type": "cg", "ksp_rtol": 1e-12, "ksp_atol": 1e-14},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        n_shell_bufs = len(prob.shell._owned_buffers)
        n_rhs_bufs = len(prob._owned_rhs_bufs)

        for step in range(3):
            if step == 1:
                c_scale.value = 2.5
                c_rhs.value = -0.7
                kappa.interpolate(lambda x: 1.5 + 0.8 * x[1])
                rhs_f.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))
                g_fun.interpolate(lambda x: 0.5 - 0.3 * x[0] * x[1])
                prob.update_constants()
                prob.update_coefficients()
                prob.update_bcs()
            elif step == 2:
                # Tiny perturbation -> warm_start should require far fewer iterations
                c_rhs.value = -0.71
                prob.update_constants()

            u_ref = fem_petsc.LinearProblem(
                a,
                L,
                bcs=bcs,
                petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                petsc_options_prefix=f"ref_dyn_{step}_",
            ).solve()

            prob.solve(warm_start=(step == 2))
            its_used = int(prob.ksp.getIterationNumber())
            assert prob.ksp.getConvergedReason() > 0
            np.testing.assert_allclose(u_gpu.x.array, u_ref.x.array, rtol=1e-10, atol=1e-10)
            assert len(prob.shell._owned_buffers) == n_shell_bufs
            assert len(prob._owned_rhs_bufs) == n_rhs_bufs

            if step == 2:
                warm_its = its_used
                prob.solve(warm_start=False)
                cold_its = int(prob.ksp.getIterationNumber())
                assert warm_its < cold_its


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_nonlinear_problem_continuation() -> None:
    """Verify NonlinearProblem with RHS-only constant, updates, and zero reallocation."""
    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 8, 8, mesh.CellType.quadrilateral)
    V = fem.functionspace(msh, ("Lagrange", 1))
    msh.topology.create_connectivity(1, 2)
    bdry = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: (
            np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
        ),
    )
    bc_dofs = fem.locate_dofs_topological(V, 1, bdry)

    u = fem.Function(V)
    v = ufl.TestFunction(V)
    alpha = fem.Constant(msh, 1.0)  # Appears in both F and dF/du
    lam = fem.Constant(msh, 2.0)  # RHS-only constant dropped by ufl.derivative(F, u)!
    f_src = fem.Function(V)
    f_src.interpolate(lambda x: 1.0 + 0.5 * x[0] * x[1])
    g_bc = fem.Function(V)
    g_bc.interpolate(lambda x: 0.3 * x[0] + 0.2 * x[1])
    bcs = [fem.dirichletbc(g_bc, bc_dofs)]

    F = (1.0 + alpha * u * u) * ufl.inner(
        ufl.grad(u), ufl.grad(v)
    ) * ufl.dx - lam * f_src * v * ufl.dx

    with cdx.NonlinearProblem(
        F,
        u,
        bcs=bcs,
        petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        n_owned = len(prob.problem._owned_buffers)
        for step, (a_val, l_val, s_f, s_g) in enumerate(
            [(1.0, 2.0, 1.0, 1.0), (3.0, 0.5, 2.0, -0.5), (0.2, 4.0, -1.0, 0.25)]
        ):
            if step > 0:
                alpha.value = a_val
                lam.value = l_val
                f_src.interpolate(lambda x, s=s_f: s * (1.0 + 0.5 * x[0] * x[1]))
                g_bc.interpolate(lambda x, s=s_g: s * (0.3 * x[0] + 0.2 * x[1]))
                prob.update_constants()
                prob.update_coefficients()
                prob.update_bcs()

            prob.solve()
            assert prob.snes.getConvergedReason() > 0
            assert len(prob.problem._owned_buffers) == n_owned

            # Verify DOLFINx CPU residual norm on interior DOFs is zero
            r_ref = fem.assemble_vector(fem.form(F))
            r_arr = np.asarray(r_ref.array, dtype=np.float64)
            r_arr[bc_dofs] = 0.0
            assert np.linalg.norm(r_arr) < 1e-10
            np.testing.assert_allclose(u.x.array[bc_dofs], g_bc.x.array[bc_dofs], atol=1e-12)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_nonlinear_problem_block_jacobi() -> None:
    """Verify NonlinearProblem.attach_block_jacobi() on a coupled 2D vector nonlinear PDE."""
    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 6, 6, mesh.CellType.triangle)
    V = fem.functionspace(msh, ("Lagrange", 1, (2,)))
    msh.topology.create_connectivity(1, 2)
    bdry = mesh.locate_entities_boundary(
        msh,
        1,
        lambda x: (
            np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
        ),
    )
    bc_dofs = fem.locate_dofs_topological(V, 1, bdry)

    u = fem.Function(V)
    v = ufl.TestFunction(V)
    alpha = fem.Constant(msh, 0.5)
    lam = fem.Constant(msh, 1.5)  # RHS-only constant
    bcs = [fem.dirichletbc(np.array([0.0, 0.0], dtype=np.float64), bc_dofs, V)]

    F = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        + alpha * ufl.inner(u, u) * ufl.inner(u, v) * ufl.dx
        - lam * ufl.inner(ufl.as_vector([1.0, -0.5]), v) * ufl.dx
    )
    with cdx.NonlinearProblem(
        F,
        u,
        bcs=bcs,
        petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        prob.attach_block_jacobi()
        prob.solve()
        assert prob.snes.getConvergedReason() > 0

        r_ref = fem.assemble_vector(fem.form(F))
        r_arr = np.asarray(r_ref.array, dtype=np.float64).reshape(-1, 2)
        r_arr[bc_dofs] = 0.0
        assert np.linalg.norm(r_arr) < 1e-10


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_bc_dof_set_changes() -> None:
    """Reassigning prob.bcs rebuilds GPU BC masks for LinearProblem and NonlinearProblem."""
    from dolfinx import fem, mesh
    from dolfinx.fem import petsc as fem_petsc

    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 8, 8, mesh.CellType.quadrilateral)
    msh.topology.create_connectivity(1, 2)
    V = fem.functionspace(msh, ("Lagrange", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    L = (1.0 + x[0] - 0.5 * x[1]) * v * ufl.dx

    f_x0 = mesh.locate_entities_boundary(msh, 1, lambda p: np.isclose(p[0], 0.0))
    f_x1 = mesh.locate_entities_boundary(msh, 1, lambda p: np.isclose(p[0], 1.0))
    f_y0 = mesh.locate_entities_boundary(msh, 1, lambda p: np.isclose(p[1], 0.0))
    u_D = fem.Function(V)
    u_D.interpolate(lambda p: 0.5 + 0.3 * p[0] - 0.2 * p[1])
    bc_x0 = fem.dirichletbc(u_D, fem.locate_dofs_topological(V, 1, f_x0))
    bc_x1 = fem.dirichletbc(u_D, fem.locate_dofs_topological(V, 1, f_x1))
    bc_y0 = fem.dirichletbc(u_D, fem.locate_dofs_topological(V, 1, f_y0))

    uh = fem.Function(V)
    with cdx.LinearProblem(
        a,
        L,
        bcs=[bc_x0],
        u=uh,
        petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-12},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        for idx, new_bcs in enumerate(([bc_x0], [bc_x0, bc_x1], [], [bc_y0])):
            if idx > 0:
                prob.bcs = new_bcs
            prob.solve()
            assert prob.ksp.getConvergedReason() > 0
            u_ref = fem_petsc.LinearProblem(
                a,
                L,
                bcs=new_bcs,
                petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
                petsc_options_prefix=f"ref_bc_lp_{idx}_",
            ).solve()
            np.testing.assert_allclose(uh.x.array, u_ref.x.array, rtol=1e-9, atol=1e-9)

    w = fem.Function(V)
    F = (
        ufl.inner(ufl.grad(w), ufl.grad(v)) * ufl.dx
        + (w + 0.2 * w**3) * v * ufl.dx
        - (1.0 + x[0]) * v * ufl.dx
    )
    with cdx.NonlinearProblem(
        F,
        w,
        bcs=[bc_x0],
        petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        for new_bcs, active_dofs in (
            ([bc_x0], fem.locate_dofs_topological(V, 1, f_x0)),
            ([bc_x0, bc_x1], fem.locate_dofs_topological(V, 1, np.concatenate([f_x0, f_x1]))),
            ([], np.empty(0, dtype=np.int32)),
        ):
            prob.bcs = new_bcs
            prob.solve()
            assert prob.snes.getConvergedReason() > 0
            r_arr = np.asarray(fem.assemble_vector(fem.form(F)).array, dtype=np.float64)
            if active_dofs.size > 0:
                r_arr[active_dofs] = 0.0
                np.testing.assert_allclose(
                    w.x.array[active_dofs], u_D.x.array[active_dofs], atol=1e-11
                )
            assert np.linalg.norm(r_arr) < 1e-10


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_nested_nonlinear_problem() -> None:
    """Nested NonlinearProblem (Q2 x Q1) verifies Taylor O(h^2), set_update, and BC changes."""
    from dolfinx import fem, mesh

    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 8, 8, mesh.CellType.quadrilateral)
    msh.topology.create_connectivity(1, 2)
    V0 = fem.functionspace(msh, ("Lagrange", 2))
    V1 = fem.functionspace(msh, ("Lagrange", 1))
    u0, u1 = fem.Function(V0), fem.Function(V1)
    v0, v1 = ufl.TestFunction(V0), ufl.TestFunction(V1)
    alpha = fem.Constant(msh, 0.8)
    x = ufl.SpatialCoordinate(msh)
    f0 = 1.0 + 0.5 * x[0]
    f1 = 0.5 - 0.3 * x[1]

    F0 = (ufl.inner(ufl.grad(u0), ufl.grad(v0)) + alpha * u0**3 * v0 + u1 * v0 - f0 * v0) * ufl.dx
    F1 = (ufl.inner(ufl.grad(u1), ufl.grad(v1)) + (1.0 + u0**2) * u1 * v1 - f1 * v1) * ufl.dx

    bdry = mesh.locate_entities_boundary(
        msh, 1, lambda p: np.isclose(p[0], 0.0) | np.isclose(p[0], 1.0)
    )
    f_all = mesh.locate_entities_boundary(
        msh, 1, lambda p: np.isclose(p[0], 0.0) | np.isclose(p[0], 1.0) | np.isclose(p[1], 0.0)
    )
    d0 = fem.locate_dofs_topological(V0, 1, bdry)
    d1 = fem.locate_dofs_topological(V1, 1, bdry)
    d0_all = fem.locate_dofs_topological(V0, 1, f_all)
    g0 = fem.Function(V0)
    g0.interpolate(lambda p: 0.2 + 0.1 * p[1])
    g1 = fem.Function(V1)
    g1.interpolate(lambda p: -0.1 + 0.15 * p[0])
    bc0 = fem.dirichletbc(g0, d0)
    bc1 = fem.dirichletbc(g1, d1)
    bc0_all = fem.dirichletbc(g0, d0_all)

    # 1. Exact Jacobian Taylor remainder O(h^2) on BlockSNESProblem
    with cdx.block_snes_problem(
        [F0, F1], [u0, u1], bcs=[bc0, bc1], compile_options=opts, warn_on_spills=False
    ) as bprob:
        rng = np.random.default_rng(7)
        u_vec = bprob.create_nest_vec()
        d_vec = bprob.create_nest_vec()
        f_base = bprob.create_nest_vec()
        f_pert = bprob.create_nest_vec()
        jd_vec = bprob.create_nest_vec()
        u_pert = bprob.create_nest_vec()
        for sub_u, sub_d in zip(u_vec.getNestSubVecs(), d_vec.getNestSubVecs(), strict=True):
            n = sub_u.getLocalSize()
            sub_u.setArray(0.3 + 0.1 * rng.standard_normal(n))
            sub_d.setArray(rng.standard_normal(n))
        bprob.apply_bc_to_vec(u_vec)
        for sub_d, dof_arr in zip(d_vec.getNestSubVecs(), (d0, d1), strict=True):
            arr = sub_d.getArray().copy()
            arr[dof_arr] = 0.0
            sub_d.setArray(arr)
        bprob.evaluate_residual(u_vec, f_base)
        bprob.evaluate_jacobian_action(u_vec, d_vec, jd_vec)
        errs = []
        for h in (1e-2, 5e-3):
            u_vec.copy(u_pert)
            u_pert.axpy(h, d_vec)
            bprob.evaluate_residual(u_pert, f_pert)
            f_pert.axpy(-1.0, f_base)
            f_pert.axpy(-h, jd_vec)
            errs.append(float(f_pert.norm()))
        assert errs[0] / errs[1] > 3.7, f"Expected O(h^2) Taylor ratio ~4, got {errs}"
        for vec in (u_vec, d_vec, f_base, f_pert, jd_vec, u_pert):
            vec.destroy()

    # 2. Nested NonlinearProblem: flat BCs, set_update, update_constants, and BC change
    update_its: list[int] = []
    with cdx.NonlinearProblem(
        [F0, F1],
        [u0, u1],
        bcs=[bc0, bc1],
        petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        prob.set_update(lambda _snes, it: update_its.append(it))
        prob.solve()
        assert prob.snes.getConvergedReason() > 0
        assert len(update_its) >= 2
        for Fi, di in ((F0, d0), (F1, d1)):
            r_arr = np.asarray(fem.assemble_vector(fem.form(Fi)).array, dtype=np.float64)
            r_arr[di] = 0.0
            assert np.linalg.norm(r_arr) < 1e-9

        alpha.value = 1.6
        prob.update_constants()
        prob.bcs = [bc0_all, bc1]
        prob.solve()
        assert prob.snes.getConvergedReason() > 0
        for Fi, di in ((F0, d0_all), (F1, d1)):
            r_arr = np.asarray(fem.assemble_vector(fem.form(Fi)).array, dtype=np.float64)
            r_arr[di] = 0.0
            assert np.linalg.norm(r_arr) < 1e-9


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_discontinuous_geometry() -> None:
    """DOLFINx 0.12 discontinuous curved coordinate element matches DOLFINx LU reference."""
    from dolfinx import fem, mesh
    from dolfinx.fem import petsc as fem_petsc

    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 8, 8, mesh.CellType.quadrilateral)
    cmap_dg = fem.coordinate_element(mesh.CellType.quadrilateral, 2, discontinuous=True)
    msh_dg = fem.interpolate_geometry(msh, cmap_dg)
    gx = msh_dg.geometry.x
    px = gx[:, 0].copy()
    py = gx[:, 1].copy()
    gx[:, 0] = px + 0.04 * np.sin(np.pi * px) * np.sin(np.pi * py)
    gx[:, 1] = py + 0.03 * np.sin(np.pi * px) * np.sin(np.pi * py)
    msh_dg.topology.create_connectivity(1, 2)

    V = fem.functionspace(msh_dg, ("Lagrange", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh_dg)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    L = (1.0 + x[0] * x[1]) * v * ufl.dx
    bdry = mesh.locate_entities_boundary(
        msh_dg, 1, lambda p: np.isclose(p[0], 0.0) | np.isclose(p[0], 1.0)
    )
    u_D = fem.Function(V)
    u_D.interpolate(lambda p: 0.5 + 0.2 * p[1])
    bcs = [fem.dirichletbc(u_D, fem.locate_dofs_topological(V, 1, bdry))]

    uh = fem.Function(V)
    with cdx.LinearProblem(
        a,
        L,
        bcs=bcs,
        u=uh,
        petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-12},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        prob.solve()
        assert prob.ksp.getConvergedReason() > 0

    u_ref = fem_petsc.LinearProblem(
        a,
        L,
        bcs=bcs,
        petsc_options={"ksp_type": "preonly", "pc_type": "lu"},
        petsc_options_prefix="ref_dg_geom_",
    ).solve()
    rel_err = np.linalg.norm(uh.x.array - u_ref.x.array) / np.linalg.norm(u_ref.x.array)
    assert rel_err < 1e-10

    J = (ufl.inner(ufl.grad(uh), ufl.grad(uh)) + uh * uh) * ufl.dx
    j_gpu = cdx.assemble_scalar(J, compile_options=opts, warn_on_spills=False)
    j_ref = float(fem.assemble_scalar(fem.form(J)))
    assert abs(j_gpu - j_ref) / abs(j_ref) < 1e-11


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_equivalence_ufl_variable_and_diff() -> None:
    """Verify scalar and nested tensor ufl.variable/ufl.diff forms match DOLFINx LU."""
    opts = CompileOptions()
    msh = mesh.create_unit_square(MPI.COMM_SELF, 6, 6, mesh.CellType.quadrilateral)
    msh.topology.create_connectivity(1, 2)
    bdry = mesh.locate_entities_boundary(
        msh,
        1,
        lambda p: (
            np.isclose(p[0], 0.0)
            | np.isclose(p[0], 1.0)
            | np.isclose(p[1], 0.0)
            | np.isclose(p[1], 1.0)
        ),
    )

    # Part A: Scalar double-well potential differentiated via ufl.variable / ufl.diff
    V = fem.functionspace(msh, ("Lagrange", 1))
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    bc_dofs_s = fem.locate_dofs_topological(V, 1, bdry)
    bcs_s = [fem.dirichletbc(np.float64(0.0), bc_dofs_s, V)]

    def _scalar_form(w: fem.Function) -> ufl.Form:
        w_var = ufl.variable(w)
        pot = 2.0 * w_var**2 * (1.0 - w_var) ** 2
        return (
            ufl.inner(ufl.grad(w), ufl.grad(v)) + ufl.diff(pot, w_var) * v - (1.0 + x[0]) * v
        ) * ufl.dx

    u_gpu = fem.Function(V)
    u_ref = fem.Function(V)
    with cdx.NonlinearProblem(
        _scalar_form(u_gpu),
        u_gpu,
        bcs=bcs_s,
        petsc_options={
            "snes_rtol": 1e-11,
            "snes_atol": 1e-13,
            "ksp_type": "gmres",
            "ksp_rtol": 1e-11,
        },
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        prob.solve()
        assert prob.snes.getConvergedReason() > 0
        assert prob.problem.residual_op.compiled.stats.local_size_bytes == 0
        assert prob.problem.jac_action_op.compiled.stats.local_size_bytes == 0

    ref_s = fem_petsc.NonlinearProblem(
        _scalar_form(u_ref),
        u_ref,
        bcs=bcs_s,
        petsc_options={
            "snes_rtol": 1e-11,
            "snes_atol": 1e-13,
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
        petsc_options_prefix="ref_var_scalar_",
    )
    ref_s.solve()
    assert ref_s.solver.getConvergedReason() > 0
    np.testing.assert_allclose(u_gpu.x.array, u_ref.x.array, rtol=1e-10, atol=1e-10)

    # Part B: Nested tensor Neo-Hookean constitutive law P = ufl.diff(psi, F_var)
    Vv = fem.functionspace(msh, ("Lagrange", 1, (2,)))
    vv = ufl.TestFunction(Vv)
    bc_dofs_v = fem.locate_dofs_topological(Vv, 1, bdry)
    bcs_v = [fem.dirichletbc(np.zeros(2, dtype=np.float64), bc_dofs_v, Vv)]
    mu, lam = 1.0, 1.5
    body = fem.Constant(msh, np.array([0.2, -0.3], dtype=np.float64))

    def _neohookean_form(w: fem.Function) -> ufl.Form:
        F_var = ufl.variable(ufl.Identity(2) + ufl.grad(w))
        C_var = ufl.variable(F_var.T * F_var)
        Ic_var = ufl.variable(ufl.tr(C_var))
        J_var = ufl.variable(ufl.det(F_var))
        psi = (mu / 2.0) * (Ic_var - 2.0) - mu * ufl.ln(J_var) + (lam / 2.0) * ufl.ln(J_var) ** 2
        P_var = ufl.diff(psi, F_var)
        dx_q = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": 4})
        return (ufl.inner(P_var, ufl.grad(vv)) - ufl.dot(body, vv)) * dx_q

    w_gpu = fem.Function(Vv)
    w_ref = fem.Function(Vv)
    with cdx.NonlinearProblem(
        _neohookean_form(w_gpu),
        w_gpu,
        bcs=bcs_v,
        petsc_options={
            "snes_rtol": 1e-11,
            "snes_atol": 1e-13,
            "ksp_type": "cg",
            "ksp_rtol": 1e-11,
        },
        compile_options=opts,
        warn_on_spills=False,
    ) as prob_v:
        prob_v.attach_block_jacobi()
        prob_v.solve()
        assert prob_v.snes.getConvergedReason() > 0
        assert prob_v.problem.residual_op.compiled.stats.local_size_bytes == 0
        assert prob_v.problem.jac_action_op.compiled.stats.local_size_bytes == 0

    ref_v = fem_petsc.NonlinearProblem(
        _neohookean_form(w_ref),
        w_ref,
        bcs=bcs_v,
        petsc_options={
            "snes_rtol": 1e-11,
            "snes_atol": 1e-13,
            "ksp_type": "preonly",
            "pc_type": "lu",
        },
        petsc_options_prefix="ref_var_tensor_",
    )
    ref_v.solve()
    assert ref_v.solver.getConvergedReason() > 0
    np.testing.assert_allclose(w_gpu.x.array, w_ref.x.array, rtol=1e-10, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_scalable_pmultigrid_gamg_and_coeffs() -> None:
    """Verify assembled MATAIJCUSPARSE + PCGAMG coarse h-independence and coeff forwarding."""
    opts = CompileOptions()

    # Part A: 3D Q2 Poisson h-independence (n=4 vs n=8) with variable DG0 coeff & Constant
    its_by_n: dict[int, int] = {}
    for n in (4, 8):
        msh3 = mesh.create_unit_cube(MPI.COMM_SELF, n, n, n, mesh.CellType.hexahedron)
        msh3.topology.create_connectivity(2, 3)
        W0 = fem.functionspace(msh3, ("DG", 0))
        kappa = fem.Function(W0)
        kappa.interpolate(lambda x: 1.0 + 0.5 * x[0] + 0.25 * x[1])
        alpha_c = fem.Constant(msh3, np.float64(0.2))
        bd_f = mesh.locate_entities_boundary(
            msh3,
            2,
            lambda x: (
                np.isclose(x[0], 0.0)
                | np.isclose(x[0], 1.0)
                | np.isclose(x[1], 0.0)
                | np.isclose(x[1], 1.0)
                | np.isclose(x[2], 0.0)
                | np.isclose(x[2], 1.0)
            ),
        )
        V1 = fem.functionspace(msh3, ("Lagrange", 1))
        V2 = fem.functionspace(msh3, ("Lagrange", 2))
        a_levels = []
        bcs_levels = []
        for V_l in (V1, V2):
            ul, vl = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
            a_levels.append(
                (kappa * ufl.inner(ufl.grad(ul), ufl.grad(vl)) + alpha_c * ul * vl) * ufl.dx
            )
            dofs_l = fem.locate_dofs_topological(V_l, 2, bd_f)
            bcs_levels.append([fem.dirichletbc(np.float64(0.0), dofs_l, V_l)])
        L2 = 1.0 * ufl.TestFunction(V2) * ufl.dx

        u_ref = fem_petsc.LinearProblem(
            a_levels[-1],
            L2,
            bcs=bcs_levels[-1],
            petsc_options={"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1e-12},
            petsc_options_prefix=f"ref_pmg_gamg_{n}_",
        ).solve()

        with cdx.p_multigrid(
            a_levels,
            [V1, V2],
            bcs=bcs_levels,
            assemble_coarse=True,
            coarse_pc_type="gamg",
            compile_options=opts,
            warn_on_spills=False,
        ) as pmg:
            assert "cusparse" in str(pmg.coarse_mat.getType()).lower()
            b_vec = cdx.assemble_vector(
                L2, mesh_gpu=pmg.fine_shell.mesh, zero_bc_dofs=True, compile_options=opts
            )
            x_vec, _ = pmg.fine_shell.create_vecs()
            ksp = pmg.create_ksp(ksp_type="cg", rtol=1e-10, atol=1e-13, max_it=100)
            try:
                ksp.solve(b_vec, x_vec)
                assert ksp.getConvergedReason() > 0
                its_by_n[n] = int(ksp.getIterationNumber())
                u_gpu = fem.Function(V2)
                cdx.cuda_vec_to_function(x_vec, u_gpu)
            finally:
                ksp.destroy()
                x_vec.destroy()
                b_vec.destroy()

        np.testing.assert_allclose(u_gpu.x.array, u_ref.x.array, rtol=1e-9, atol=1e-10)

    assert its_by_n[8] <= its_by_n[4] + 3, (
        f"Expected h-independent CG+PMG+GAMG iterations, got n=4:{its_by_n[4]}, n=8:{its_by_n[8]}"
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_examples_pmg_mode() -> None:
    """Verify --pc pmg across poisson (non-SPD), linear_elasticity (BlockJacobi), and stokes."""
    import examples.linear_elasticity as ex_elast
    import examples.poisson as ex_pois
    import examples.stokes as ex_stokes

    opts = CompileOptions()

    r_p = ex_pois.run(
        dim=2, n=8, degree=2, backend="both", pc="pmg", compile_options=opts, warn_on_spills=False
    )
    assert r_p["cufem"]["converged_reason"] > 0
    assert r_p["rel_err"] < 1e-10

    r_e = ex_elast.run(
        n=3, degree=2, backend="both", pc="pmg", compile_options=opts, warn_on_spills=False
    )
    assert r_e["cufem"]["converged_reason"] > 0
    assert r_e["rel_err"] < 1e-10
    assert r_e["energy_rel_err"] < 1e-10

    r_s = ex_stokes.run(
        dim=2, n=8, degree=2, backend="both", pc="pmg", compile_options=opts, warn_on_spills=False
    )
    assert r_s["cufem"]["converged_reason"] > 0
    assert r_s["u_rel_err"] < 1e-8
    assert r_s["p_rel_err"] < 1e-7


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_pmg_coarse_near_nullspace_bc_zeroing_and_matrix_free() -> None:
    """Verify clamped BC DOFs are zeroed in near-nullspace modes and matrix-free PMG keeps them."""
    import examples.linear_elasticity as ex_elast

    opts = CompileOptions()
    prob = ex_elast.build_problem(n=2, degree=2)
    msh = prob["msh"]
    V2 = prob["V"]
    mu, lam = prob["mu"], prob["lam"]
    clamp_facets, fdim = prob["clamp_facets"], prob["fdim"]
    V1 = fem.functionspace(msh, ("Lagrange", 1, (3,)))
    u1, v1 = ufl.TrialFunction(V1), ufl.TestFunction(V1)
    a1 = ufl.inner(ex_elast._stress(u1, mu, lam), ufl.grad(v1)) * ufl.dx
    clamp_dofs = fem.locate_dofs_topological(V1, fdim, clamp_facets)
    bcs1 = [fem.dirichletbc(np.zeros(3, dtype=np.float64), clamp_dofs, V1)]
    a_levels = [a1, prob["a"]]
    bcs_levels = [bcs1, prob["bcs"]]

    n_owned = int(V1.dofmap.index_map.size_local) * int(V1.dofmap.bs)
    owned_bc = cdx.extract_bcs(V1, bcs1, dtype=np.float64).owned_dofs
    assert owned_bc.size > 0

    rbm = ex_elast._rigid_body_modes_3d(V1)
    assert any(np.any(fn.x.array[owned_bc] != 0.0) for fn in rbm)
    rbm_orig = [np.array(fn.x.array[:n_owned], copy=True) for fn in rbm]

    # 1. Matrix-free coarse PMG attaches near-nullspace with zeroed clamped BC DOFs
    with cdx.p_multigrid(
        a_levels,
        [V1, V2],
        bcs=bcs_levels,
        assemble_coarse=False,
        coarse_near_nullspace=rbm,
        compile_options=opts,
        warn_on_spills=False,
    ) as pmg:
        ns_mf = pmg.coarse_mat.getNearNullSpace()
        assert ns_mf is not None
        vecs_mf = ns_mf.getVecs()
        assert len(vecs_mf) == 6
        for v in vecs_mf:
            arr = v.getArray(readonly=True)
            assert np.all(arr[owned_bc] == 0.0)

    # Caller's input modes must not be mutated
    for fn, orig in zip(rbm, rbm_orig, strict=True):
        np.testing.assert_array_equal(fn.x.array[:n_owned], orig)

    # 2. Assembled coarse matrix zeroes clamped BC DOFs on near-nullspace
    A_c = cdx.assemble_coarse_matrix(a1, bcs=bcs1, near_nullspace=rbm)
    try:
        ns_asm = A_c.getNearNullSpace()
        assert ns_asm is not None
        vecs_asm = ns_asm.getVecs()
        assert len(vecs_asm) == 6
        for v in vecs_asm:
            arr = v.getArray(readonly=True)
            assert np.all(arr[owned_bc] == 0.0)
    finally:
        A_c.destroy()

    # 3. Example helper zeroes clamped BC DOFs when bcs are passed
    rbm_clamped = ex_elast._rigid_body_modes_3d(V1, bcs=bcs1)
    assert len(rbm_clamped) == 6
    for fn in rbm_clamped:
        assert np.all(fn.x.array[owned_bc] == 0.0)
