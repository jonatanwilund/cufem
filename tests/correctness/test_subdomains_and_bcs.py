"""GPU correctness tests for Milestone 1: subdomain-tagged integrals and unified Dirichlet BCs."""

from __future__ import annotations

import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

from cufem import (
    CapturedOperatorGraph,
    CompileOptions,
    ExecutionStrategy,
    MeshGPU,
    benchmark_operator,
    compile_cuda_kernel,
    compile_form,
)
from cufem.cufc.jit.nvrtc_backend import from_device, to_device
from cufem.petsc import BlockMatShell, MatShell, SNESProblem, TSProblem
from tests.correctness.test_euler_forms import _has_petsc_cuda
from tests.correctness.test_scalar_functional import _interior_facets_2d, _rect_quads
from tests.correctness.test_sum_factorization import _build_element_dofmap, _unit_cube_hexes


def _box_triangles(
    nx: int, ny: int, lx: float = 1.0, ly: float = 1.0
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.int32]]:
    coords, q_cells = _rect_quads(nx, ny, lx=lx, ly=ly)
    tri = np.empty((q_cells.shape[0] * 2, 3), dtype=np.int32)
    tri[0::2] = q_cells[:, [0, 1, 3]]
    tri[1::2] = q_cells[:, [0, 3, 2]]
    return coords, tri


def _tagged_box_exterior_facets(
    coords: npt.NDArray[np.float64],
    cells: npt.NDArray[np.int32],
    cell_name: str,
    lx: float = 1.0,
    ly: float = 1.0,
) -> dict[int, npt.NDArray[np.int32]]:
    """Classify exterior facets of [0, lx] x [0, ly] into 1=left, 2=right, 3=bottom, 4=top."""
    fverts = (
        ((1, 2), (0, 2), (0, 1)) if cell_name == "triangle" else ((0, 1), (0, 2), (1, 3), (2, 3))
    )
    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c_idx in range(cells.shape[0]):
        for lf, (v0, v1) in enumerate(fverts):
            a, b = int(cells[c_idx, v0]), int(cells[c_idx, v1])
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((c_idx, lf))

    tags: dict[int, list[tuple[int, int]]] = {1: [], 2: [], 3: [], 4: []}
    for (a, b), owners in edge_map.items():
        if len(owners) != 1:
            continue
        mid = 0.5 * (coords[a] + coords[b])
        if mid[0] < 1e-12:
            tags[1].append(owners[0])
        elif mid[0] > lx - 1e-12:
            tags[2].append(owners[0])
        elif mid[1] < 1e-12:
            tags[3].append(owners[0])
        else:
            tags[4].append(owners[0])
    return {k: np.array(v, dtype=np.int32) for k, v in tags.items()}


def test_subdomain_validation_and_empty_subdomain() -> None:
    """Unregistered subdomain tags raise ValueError; empty registered tags cleanly skip."""
    coords, cells = _box_triangles(4, 4)
    el_m = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "triangle", 1)
    dom = ufl.Mesh(el_m)
    V = ufl.FunctionSpace(dom, el_u)
    u = ufl.Coefficient(V)
    opts = CompileOptions()

    op_cell = compile_form(u * ufl.dx(5), mode="scalar", compile_options=opts)
    op_ext = compile_form(u * ufl.ds(7), mode="scalar", compile_options=opts)

    mesh = MeshGPU(coords, cells, cells)
    u_arr = np.ones(coords.shape[0], dtype=np.float64)
    try:
        with pytest.raises(ValueError, match="Cell subdomain tag 5"):
            op_cell.scalar_numpy(mesh, coeff_arrays={0: u_arr})
        with pytest.raises(ValueError, match="Exterior facet subdomain tag 7"):
            op_ext.scalar_numpy(mesh, coeff_arrays={0: u_arr})

        # Registering empty subdomains (e.g. an MPI rank with 0 entities on that tag) works cleanly
        mesh.set_cell_subdomain(5, np.empty(0, dtype=np.int32))
        mesh.set_exterior_facet_subdomain(7, np.empty((0, 2), dtype=np.int32))
        assert op_cell.scalar_numpy(mesh, coeff_arrays={0: u_arr}) == pytest.approx(0.0, abs=1e-15)
        assert op_ext.scalar_numpy(mesh, coeff_arrays={0: u_arr}) == pytest.approx(0.0, abs=1e-15)
    finally:
        mesh.close()


@pytest.mark.parametrize(
    ("cell_name", "strategy"),
    [
        ("triangle", ExecutionStrategy.ONE_THREAD_PER_CELL),
        ("triangle", ExecutionStrategy.WARP_PER_CELL),
        ("triangle", ExecutionStrategy.BLOCK_PER_CELL_SIMPLEX),
        ("quadrilateral", ExecutionStrategy.ONE_THREAD_PER_CELL),
        ("quadrilateral", ExecutionStrategy.BLOCK_3D_SUMFACT),
        ("hexahedron", ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT),
    ],
)
def test_cell_subdomains_all_strategies_and_additive_semantics(
    cell_name: str,
    strategy: ExecutionStrategy,
) -> None:
    """Verify dx(1), dx(2), dx((1, 2)), and additive dx + 2*dx(1) across all 5 strategies."""
    if cell_name == "triangle":
        coords, cells = _box_triangles(6, 4)
        gdim, deg = 2, 2
    elif cell_name == "quadrilateral":
        coords, cells = _rect_quads(6, 4)
        gdim, deg = 2, 2
    else:
        coords, cells = _unit_cube_hexes(4, 2, 2, distort=False)
        gdim, deg = 3, 1

    centroids_x = np.mean(coords[cells, 0], axis=1)
    cells_left = np.where(centroids_x < 0.5)[0].astype(np.int32)
    cells_right = np.where(centroids_x >= 0.5)[0].astype(np.int32)
    assert cells_left.size > 0 and cells_right.size > 0

    el_m = basix.ufl.element("Lagrange", cell_name, 1, shape=(gdim,))
    el_u = basix.ufl.element("Lagrange", cell_name, deg)
    dom = ufl.Mesh(el_m)
    V = ufl.FunctionSpace(dom, el_u)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    w = ufl.Coefficient(V)
    dx_all = ufl.dx(domain=dom, metadata={"quadrature_degree": 2 * deg})
    dx_1 = ufl.dx(domain=dom, subdomain_id=1, metadata={"quadrature_degree": 2 * deg})
    dx_2 = ufl.dx(domain=dom, subdomain_id=2, metadata={"quadrature_degree": 2 * deg})
    dx_12 = ufl.dx(domain=dom, subdomain_id=(1, 2), metadata={"quadrature_degree": 2 * deg})

    # Piecewise diffusivity: 1.0 everywhere + 2.0 extra on left => 3.0 on left, 1.0 on right
    a_additive = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_all + 2.0 * ufl.inner(
        ufl.grad(u), ufl.grad(v)
    ) * dx_1
    a_disjoint = 3.0 * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_1 + ufl.inner(
        ufl.grad(u), ufl.grad(v)
    ) * dx_2
    a_tuple = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_12
    a_full = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_all

    # Scalar functional with additive semantics: int 1 dx + 2 * int_{left} 1 dx = 1.0 + 2*0.5 = 2.0
    j_add = ufl.as_ufl(1.0) * dx_all + ufl.as_ufl(2.0) * dx_1
    j_coeff = (w * w) * dx_1

    opts = CompileOptions()
    op_add = compile_form(a_additive, mode="action", strategy=strategy, compile_options=opts)
    op_disj = compile_form(a_disjoint, mode="action", strategy=strategy, compile_options=opts)
    op_tup = compile_form(a_tuple, mode="action", strategy=strategy, compile_options=opts)
    op_full = compile_form(a_full, mode="action", strategy=strategy, compile_options=opts)
    op_diag_add = compile_form(a_additive, mode="diagonal", strategy=strategy, compile_options=opts)
    op_diag_disj = compile_form(
        a_disjoint, mode="diagonal", strategy=strategy, compile_options=opts
    )
    op_j_add = compile_form(j_add, mode="scalar", compile_options=opts)
    op_j_coeff = compile_form(j_coeff, mode="scalar", strategy=strategy, compile_options=opts)

    for op in (op_add, op_disj, op_tup, op_diag_add, op_diag_disj, op_j_add, op_j_coeff):
        assert op.compiled.stats.local_size_bytes == 0
        assert all(sub.compiled.stats.local_size_bytes == 0 for sub in op.extra_operators)

    dofmap, dof_coords = _build_element_dofmap(coords, cells, el_u.basix_element)
    rng = np.random.default_rng(123)
    x_vec = rng.standard_normal(dof_coords.shape[0])

    mesh = MeshGPU(coords, cells, dofmap)
    mesh.set_cell_subdomains({1: cells_left, 2: cells_right})
    try:
        y_add = op_add.apply_numpy(mesh, x_vec)
        y_disj = op_disj.apply_numpy(mesh, x_vec)
        np.testing.assert_allclose(y_add, y_disj, rtol=1e-12, atol=1e-12)

        y_tup = op_tup.apply_numpy(mesh, x_vec)
        y_full = op_full.apply_numpy(mesh, x_vec)
        np.testing.assert_allclose(y_tup, y_full, rtol=1e-12, atol=1e-12)

        d_add = op_diag_add.diagonal_numpy(mesh)
        d_disj = op_diag_disj.diagonal_numpy(mesh)
        np.testing.assert_allclose(d_add, d_disj, rtol=1e-12, atol=1e-12)

        assert op_j_add.scalar_numpy(mesh) == pytest.approx(2.0, rel=1e-12)

        # w(x) = 1 + 2x on left half x in [0, 0.5]: int_0^{0.5} (1+2x)^2 dx = 7/6
        w_arr = 1.0 + 2.0 * dof_coords[:, 0]
        assert op_j_coeff.scalar_numpy(mesh, coeff_arrays={0: w_arr}) == pytest.approx(
            7.0 / 6.0, rel=1e-12
        )

        # Verify BoundOperator + CapturedOperatorGraph + benchmark_operator on multi-tag op_disj
        d_x = to_device(x_vec, device=mesh.device, stream=mesh.stream)
        d_y = mesh.device.allocate(x_vec.nbytes, stream=mesh.stream)
        try:
            bound = op_disj.bind(mesh)
            bound.launch(mesh.stream, x_ptr=d_x, y_ptr=d_y)
            y_bound = from_device(d_y, x_vec.shape, np.float64, stream=mesh.stream)
            np.testing.assert_allclose(y_bound, y_disj, rtol=1e-12, atol=1e-12)

            with CapturedOperatorGraph(op_disj, mesh, d_x, d_y) as graph:
                graph.launch(mesh.stream)
                y_graph = from_device(d_y, x_vec.shape, np.float64, stream=mesh.stream)
            np.testing.assert_allclose(y_graph, y_disj, rtol=1e-12, atol=1e-12)

            rep = benchmark_operator(op_disj, mesh, warmup=1, repeats=3)
            assert rep.median_us > 0.0 and rep.achieved_gflops > 0.0
        finally:
            d_x.close()
            d_y.close()
    finally:
        mesh.close()


@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_facet_subdomains_exterior_and_interior(cell_name: str) -> None:
    """Verify per-wall ds(k), tuple ds((1, 3)), and midline interior interface dS(1)."""
    lx, ly = 2.0, 1.5
    coords, cells = (
        _box_triangles(6, 4, lx=lx, ly=ly)
        if cell_name == "triangle"
        else _rect_quads(6, 4, lx=lx, ly=ly)
    )
    wall_facets = _tagged_box_exterior_facets(coords, cells, cell_name, lx=lx, ly=ly)
    all_int = _interior_facets_2d(cells, cell_name)

    # Select interior facets lying strictly on the vertical midline x = 1.0
    centroids_x = np.mean(coords[cells, 0], axis=1)
    mid_int = np.array(
        [
            row
            for row in all_int
            if (centroids_x[row[0]] < 1.0) != (centroids_x[row[2]] < 1.0)
        ],
        dtype=np.int32,
    )
    assert mid_int.shape[0] == 4

    el_m = basix.ufl.element("Lagrange", cell_name, 1, shape=(2,))
    el_vec = basix.ufl.element("Lagrange", cell_name, 2, shape=(2,))
    el_dg = basix.ufl.element("DG", cell_name, 0)
    dom = ufl.Mesh(el_m)
    V_vec = ufl.FunctionSpace(dom, el_vec)
    V_dg = ufl.FunctionSpace(dom, el_dg)

    F = ufl.Coefficient(V_vec)
    q_dg = ufl.Coefficient(V_dg)
    n = ufl.FacetNormal(dom)

    dx_q = ufl.dx(domain=dom, metadata={"quadrature_degree": 4})
    opts = CompileOptions()

    op_div = compile_form(ufl.div(F) * dx_q, mode="scalar", compile_options=opts)
    ops_wall = {
        k: compile_form(
            ufl.dot(F, n) * ufl.ds(domain=dom, subdomain_id=k, metadata={"quadrature_degree": 4}),
            mode="scalar",
            compile_options=opts,
        )
        for k in (1, 2, 3, 4)
    }
    op_w13 = compile_form(
        ufl.dot(F, n) * ufl.ds(domain=dom, subdomain_id=(1, 3), metadata={"quadrature_degree": 4}),
        mode="scalar",
        compile_options=opts,
    )
    op_jump = compile_form(
        (ufl.jump(q_dg) ** 2)
        * ufl.dS(domain=dom, subdomain_id=1, metadata={"quadrature_degree": 2}),
        mode="scalar",
        compile_options=opts,
    )

    dofmap_vec, dof_coords_vec = _build_element_dofmap(coords, cells, el_vec.basix_element)
    dofmap_dg = np.arange(cells.shape[0], dtype=np.int32)[:, None]

    xs, ys = dof_coords_vec[:, 0], dof_coords_vec[:, 1]
    F_arr = np.column_stack([xs**2 + 2.0 * xs * ys - 1.0, 3.0 * ys**2 - xs * ys + 2.0]).ravel()
    q_arr = np.where(centroids_x < 1.0, 1.0, 4.0)  # jump = 3 -> jump^2 * ly = 9 * 1.5 = 13.5

    mesh = MeshGPU(coords, cells, dofmap_vec, block_size=2)
    mesh.set_exterior_facet_subdomains(wall_facets)
    mesh.set_interior_facet_subdomain(1, mid_int)
    mesh.register_coeff_dofmap(0, dofmap_vec)
    try:
        div_val = op_div.scalar_numpy(mesh, coeff_arrays={0: F_arr})
        wall_vals = {
            k: op.scalar_numpy(mesh, coeff_arrays={0: F_arr}) for k, op in ops_wall.items()
        }
        assert sum(wall_vals.values()) == pytest.approx(div_val, rel=1e-12)
        assert op_w13.scalar_numpy(mesh, coeff_arrays={0: F_arr}) == pytest.approx(
            wall_vals[1] + wall_vals[3], rel=1e-12
        )

        # Register DG0 dofmap for op_jump
        mesh.register_coeff_dofmap(0, dofmap_dg)
        assert op_jump.scalar_numpy(mesh, coeff_arrays={0: q_arr}) == pytest.approx(
            9.0 * ly, rel=1e-12
        )
    finally:
        mesh.close()


@pytest.mark.skipif(not _has_petsc_cuda(), reason="Requires CUDA-enabled petsc4py")
def test_mesh_bc_values_and_robin_neumann_dirichlet_ksp() -> None:
    """Solve 2D Poisson with Dirichlet (x=0, y=0), Robin (x=1), and Neumann (y=1)."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _rect_quads(8, 8)
    wall_facets = _tagged_box_exterior_facets(coords, cells, "quadrilateral")

    el_m = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "quadrilateral", 2)
    dom = ufl.Mesh(el_m)
    V = ufl.FunctionSpace(dom, el_u)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)
    n = ufl.FacetNormal(dom)

    # Exact polynomial u_ex = 1 + 2x - 3y + x^2 - 0.5 y^2 (exact in Q2!)
    # -Delta u_ex = -2 + 1 = -1
    u_ex_ufl = 1.0 + 2.0 * x[0] - 3.0 * x[1] + x[0] ** 2 - 0.5 * x[1] ** 2
    f_rhs = -ufl.div(ufl.grad(u_ex_ufl))
    alpha = 2.5
    g_robin = ufl.dot(ufl.grad(u_ex_ufl), n) + alpha * u_ex_ufl
    g_neum = ufl.dot(ufl.grad(u_ex_ufl), n)

    dx_q = ufl.dx(domain=dom, metadata={"quadrature_degree": 4})
    ds_right = ufl.ds(domain=dom, subdomain_id=2, metadata={"quadrature_degree": 4})
    ds_top = ufl.ds(domain=dom, subdomain_id=4, metadata={"quadrature_degree": 4})

    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_q + alpha * u * v * ds_right
    L = f_rhs * v * dx_q + g_robin * v * ds_right + g_neum * v * ds_top

    dofmap, dof_coords = _build_element_dofmap(coords, cells, el_u.basix_element)
    xs, ys = dof_coords[:, 0], dof_coords[:, 1]
    u_exact = 1.0 + 2.0 * xs - 3.0 * ys + xs**2 - 0.5 * ys**2

    # Strong Dirichlet BCs on left (x=0) and bottom (y=0) ONLY
    bc_dofs = np.where((xs < 1e-12) | (ys < 1e-12))[0].astype(np.int32)
    bc_vals_compact = u_exact[bc_dofs]

    opts = CompileOptions()
    mesh = MeshGPU(coords, cells, dofmap, bc_dofs=bc_dofs, bc_values=bc_vals_compact)
    mesh.set_exterior_facet_subdomains(wall_facets)
    try:
        op_L = compile_form(L, mode="residual", compile_options=opts)
        b_np = op_L.apply_numpy(mesh)

        with MatShell(a, mesh, compile_options=opts) as shell:
            x_vec, b_vec = shell.create_vecs()
            try:
                b_vec.setArray(b_np)
                # Lift directly from mesh.d_bc_values (g=None!)
                shell.lift_rhs(b_vec)

                ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                ksp.setOperators(shell.mat)
                ksp.setType(PETSc.KSP.Type.CG)
                ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                ksp.setTolerances(rtol=1e-12, atol=1e-14, max_it=500)
                ksp.solve(b_vec, x_vec)
                assert ksp.getConvergedReason() > 0
                ksp.destroy()

                u_sol = x_vec.getArray(readonly=True).copy()
                np.testing.assert_allclose(u_sol, u_exact, rtol=1e-10, atol=1e-10)

                # Also verify compact NumPy g in lift_rhs gives identical result
                b_vec.setArray(b_np)
                shell.lift_rhs(b_vec, bc_vals_compact)
                x_vec.set(0.0)
                ksp2 = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                ksp2.setOperators(shell.mat)
                ksp2.setType(PETSc.KSP.Type.CG)
                ksp2.getPC().setType(PETSc.PC.Type.JACOBI)
                ksp2.setTolerances(rtol=1e-12, atol=1e-14, max_it=500)
                ksp2.solve(b_vec, x_vec)
                assert ksp2.getConvergedReason() > 0
                ksp2.destroy()
                np.testing.assert_allclose(
                    x_vec.getArray(readonly=True), u_exact, rtol=1e-10, atol=1e-10
                )
            finally:
                x_vec.destroy()
                b_vec.destroy()
    finally:
        mesh.close()


@pytest.mark.skipif(not _has_petsc_cuda(), reason="Requires CUDA-enabled petsc4py")
def test_block_matshell_inhomogeneous_stokes_lift_rhs() -> None:
    """Solve 2D Q2-Q1 Stokes Poiseuille flow with inhomogeneous BCs via MatNest lift_rhs."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _rect_quads(6, 6)
    el_m = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    el_v = basix.ufl.element("Lagrange", "quadrilateral", 2, shape=(2,))
    el_p = basix.ufl.element("Lagrange", "quadrilateral", 1)
    dom = ufl.Mesh(el_m)
    W = ufl.FunctionSpace(dom, basix.ufl.mixed_element([el_v, el_p]))

    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)
    dx_q = ufl.dx(domain=dom, metadata={"quadrature_degree": 4})

    # Exact Poiseuille solution: u = (y*(1-y), 0), p = 2 - 2*x => -Delta u + grad p = 0, div u = 0!
    a = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) - p * ufl.div(v) - q * ufl.div(u)
    ) * dx_q
    V_p = ufl.FunctionSpace(dom, el_p)
    p_tr, q_te = ufl.TrialFunction(V_p), ufl.TestFunction(V_p)
    a_mp = (p_tr * q_te) * dx_q

    dm_v, coords_v = _build_element_dofmap(coords, cells, el_v.basix_element)
    dm_p, coords_p = _build_element_dofmap(coords, cells, el_p.basix_element)

    # All boundary velocity DOFs (both x and y components)
    bnd_v_nodes = np.where(
        (coords_v[:, 0] < 1e-12)
        | (coords_v[:, 0] > 1.0 - 1e-12)
        | (coords_v[:, 1] < 1e-12)
        | (coords_v[:, 1] > 1.0 - 1e-12)
    )[0]
    bc_dofs_v = np.column_stack([2 * bnd_v_nodes, 2 * bnd_v_nodes + 1]).ravel().astype(np.int32)
    u_exact = np.column_stack(
        [coords_v[:, 1] * (1.0 - coords_v[:, 1]), np.zeros(coords_v.shape[0])]
    )
    p_exact = 2.0 - 2.0 * coords_p[:, 0]

    mesh_v = MeshGPU(
        coords, cells, dm_v, block_size=2, bc_dofs=bc_dofs_v, bc_values=u_exact.ravel()[bc_dofs_v]
    )
    mesh_p = MeshGPU(coords, cells, dm_p)
    opts = CompileOptions()
    try:
        with (
            BlockMatShell(a, [mesh_v, mesh_p], compile_options=opts) as block_mat,
            MatShell(a_mp, mesh_p, compile_options=opts) as mp_shell,
        ):
            x_nest = block_mat.create_nest_vec()
            x_ex_nest = block_mat.create_nest_vec()
            r_nest = block_mat.create_nest_vec()
            b_nest = block_mat.create_nest_vec()
            a_uu = block_mat.sub_shells[0][0]
            assert a_uu is not None
            p_mat = PETSc.Mat().createNest(
                [[a_uu.mat, None], [None, mp_shell.mat]], comm=PETSc.COMM_SELF
            )
            p_mat.setVecType(PETSc.Vec.Type.CUDA)
            p_mat.setUp()
            try:
                b_nest.set(0.0)
                block_mat.lift_rhs(b_nest)

                # 1. Direct algebraic check: A_nest * x_exact == b_lifted to machine precision
                xu_ex, xp_ex = x_ex_nest.getNestSubVecs()
                xu_ex.setArray(u_exact.ravel())
                xp_ex.setArray(p_exact)
                block_mat.mat.mult(x_ex_nest, r_nest)
                r_nest.axpy(-1.0, b_nest)
                assert r_nest.norm() < 1e-11

                # 2. Full GPU MINRES + PCFIELDSPLIT solve with constant-pressure nullspace
                null_vec = block_mat.create_nest_vec()
                nu, np_v = null_vec.getNestSubVecs()
                nu.set(0.0)
                np_v.set(1.0)
                null_vec.normalize()
                nsp = PETSc.NullSpace().create(
                    constant=False, vectors=[null_vec], comm=PETSc.COMM_SELF
                )
                block_mat.mat.setNullSpace(nsp)
                nsp.remove(b_nest)

                ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                ksp.setOperators(block_mat.mat, p_mat)
                ksp.setType(PETSc.KSP.Type.MINRES)
                pc = ksp.getPC()
                pc.setType(PETSc.PC.Type.FIELDSPLIT)
                pc.setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
                is_u, is_p = block_mat.get_fieldsplit_is()
                pc.setFieldSplitIS(("u", is_u), ("p", is_p))
                ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=400)
                pc.setUp()
                for sub_ksp in pc.getFieldSplitSubKSP():
                    sub_ksp.setType(PETSc.KSP.Type.CG)
                    sub_ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                    sub_ksp.setTolerances(rtol=1e-4, max_it=100)
                ksp.solve(b_nest, x_nest)
                assert ksp.getConvergedReason() > 0
                ksp.destroy()
                nsp.destroy()
                null_vec.destroy()

                u_sub, p_sub = x_nest.getNestSubVecs()
                u_sol = u_sub.getArray(readonly=True).copy()
                p_sol = p_sub.getArray(readonly=True).copy()
                np.testing.assert_allclose(u_sol, u_exact.ravel(), rtol=1e-9, atol=1e-9)
                np.testing.assert_allclose(
                    p_sol - np.mean(p_sol), p_exact - np.mean(p_exact), rtol=1e-9, atol=1e-9
                )
            finally:
                p_mat.destroy()
                x_nest.destroy()
                x_ex_nest.destroy()
                r_nest.destroy()
                b_nest.destroy()
    finally:
        mesh_v.close()
        mesh_p.close()


@pytest.mark.skipif(not _has_petsc_cuda(), reason="Requires CUDA-enabled petsc4py")
def test_snes_mesh_bc_values_and_dynamic_update() -> None:
    """Verify SNESProblem inherits mesh.d_bc_values and supports update_g_bc."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _rect_quads(6, 6)
    el_m = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "quadrilateral", 1)
    dom = ufl.Mesh(el_m)
    V = ufl.FunctionSpace(dom, el_u)
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    dx_q = ufl.dx(domain=dom, metadata={"quadrature_degree": 3})

    # Nonlinear diffusion -div((1 + u^2) grad u) = 0; any constant u = c is an exact solution!
    F_form = (1.0 + u * u) * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_q

    bc_dofs = np.where(
        (coords[:, 0] < 1e-12)
        | (coords[:, 0] > 1.0 - 1e-12)
        | (coords[:, 1] < 1e-12)
        | (coords[:, 1] > 1.0 - 1e-12)
    )[0].astype(np.int32)

    mesh = MeshGPU(
        coords,
        cells,
        cells,
        bc_dofs=bc_dofs,
        bc_values=np.full(bc_dofs.size, 2.5, dtype=np.float64),
    )
    opts = CompileOptions()
    try:
        with SNESProblem(F_form, u, mesh, compile_options=opts) as prob:
            prob.snes.setTolerances(rtol=1e-11, atol=1e-12, max_it=20)
            prob.snes.getKSP().setType(PETSc.KSP.Type.CG)
            prob.snes.getKSP().getPC().setType(PETSc.PC.Type.JACOBI)
            u_vec = prob.create_vec()
            try:
                # 1. Solve using mesh.d_bc_values (g = 2.5)
                u_vec.set(0.0)
                prob.apply_bc_to_vec(u_vec)
                prob.snes.solve(None, u_vec)
                assert prob.snes.getConvergedReason() > 0
                np.testing.assert_allclose(u_vec.getArray(readonly=True), 2.5, rtol=1e-10)

                # 2. Update BCs in-place (compact array) to g = -1.75 and re-solve
                prob.update_g_bc(np.full(bc_dofs.size, -1.75, dtype=np.float64))
                prob.apply_bc_to_vec(u_vec)
                prob.snes.solve(None, u_vec)
                assert prob.snes.getConvergedReason() > 0
                np.testing.assert_allclose(u_vec.getArray(readonly=True), -1.75, rtol=1e-10)
            finally:
                u_vec.destroy()
    finally:
        mesh.close()


@pytest.mark.skipif(not _has_petsc_cuda(), reason="Requires CUDA-enabled petsc4py")
@pytest.mark.parametrize("mode", ["host_fn", "gpu_updater"])
def test_ts_time_dependent_dirichlet_bcs_host_and_100pct_gpu(
    mode: str) -> None:
    """Verify time-dependent Dirichlet BCs u(x,y,t) = (1 + t^2)*(x + 2y) with BDF2 & CN."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _rect_quads(6, 6)
    el_m = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    el_u = basix.ufl.element("Lagrange", "quadrilateral", 1)
    dom = ufl.Mesh(el_m)
    V = ufl.FunctionSpace(dom, el_u)
    u = ufl.Coefficient(V)
    u_dot = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(dom)
    t_c = ufl.Constant(dom)

    # Exact solution: u(x,y,t) = (1 + t^2)*(x + 2y) is linear in (x,y) => exact in Q1!
    # u_t - Delta u = 2*t*(x + 2y)
    f_src = 2.0 * t_c * (x[0] + 2.0 * x[1])
    dx_q = ufl.dx(domain=dom, metadata={"quadrature_degree": 3})
    ifunc = (u_dot * v + ufl.inner(ufl.grad(u), ufl.grad(v)) - f_src * v) * dx_q

    bc_dofs = np.where(
        (coords[:, 0] < 1e-12)
        | (coords[:, 0] > 1.0 - 1e-12)
        | (coords[:, 1] < 1e-12)
        | (coords[:, 1] > 1.0 - 1e-12)
    )[0].astype(np.int32)
    base_spatial = (coords[:, 0] + 2.0 * coords[:, 1]).astype(np.float64)
    base_bc = base_spatial[bc_dofs]

    mesh = MeshGPU(coords, cells, cells, bc_dofs=bc_dofs)
    opts = CompileOptions()

    d_base_bc = to_device(base_bc, device=mesh.device, stream=mesh.stream)
    gpu_bc_ker = compile_cuda_kernel(
        """
        extern "C" __global__ void __launch_bounds__(256)
        eval_time_bc(
            int n_bc,
            double t,
            const int* __restrict__ bc_idx,
            const double* __restrict__ base_bc,
            double* __restrict__ d_g_bc
        ) {
            const int k = blockIdx.x * blockDim.x + threadIdx.x;
            if (k < n_bc) {
                d_g_bc[bc_idx[k]] = (1.0 + t * t) * base_bc[k];
            }
        }
        """,
        "eval_time_bc",
        device_id=mesh.device_id,
        block_size=256,
        warn_on_spills=False,
    )

    def _host_fn(t: float) -> npt.NDArray[np.float64]:
        return (1.0 + t * t) * base_bc

    def _gpu_updater(t: float, d_g_bc: object, stream: object) -> None:
        grid = (bc_dofs.size + 255) // 256
        gpu_bc_ker.launch(
            stream,
            grid,
            256,
            np.int32(bc_dofs.size),
            np.float64(t),
            mesh.d_bc_indices,
            d_base_bc,
            d_g_bc,
        )

    try:
        # CN is exact for quadratic-in-time u(t) = (1 + t^2)*(x + 2y)!
        kwargs = {"g_bc_fn": _host_fn} if mode == "host_fn" else {"bc_updater": _gpu_updater}
        with TSProblem(
            ifunc,
            u,
            u_dot,
            mesh,
            time_constant=t_c,
            ts_type="cn",
            adapt_type="none",
            compile_options=opts,
            **kwargs,  # type: ignore[arg-type]
        ) as prob:
            prob.snes.setTolerances(rtol=1e-12, atol=1e-13, max_it=10)
            prob.ksp.setType(PETSc.KSP.Type.CG)
            prob.ksp.getPC().setType(PETSc.PC.Type.JACOBI)
            prob.ksp.setTolerances(rtol=1e-12, atol=1e-14, max_it=200)

            u_vec = prob.create_vec()
            try:
                u_vec.setArray(base_spatial)  # u(x,y,0) = 1 * (x + 2y)
                prob.ts.setTime(0.0)
                prob.ts.setMaxTime(1.0)
                prob.ts.setTimeStep(0.1)
                prob.ts.solve(u_vec)
                assert prob.ts.getConvergedReason() > 0

                u_exact_T = 2.0 * base_spatial  # (1 + 1^2) * (x + 2y)
                np.testing.assert_allclose(
                    u_vec.getArray(readonly=True), u_exact_T, rtol=1e-10, atol=1e-10
                )
            finally:
                u_vec.destroy()
    finally:
        d_base_bc.close()
        mesh.close()
