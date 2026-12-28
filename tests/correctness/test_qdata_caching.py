"""GPU correctness tests for automatic Jacobian qdata DAG caching."""

from __future__ import annotations

from pathlib import Path

import basix.ufl
import numpy as np
import pytest
import ufl

from cufem import CompileOptions, MeshGPU, compile_form
from cufem.cufc.frontend import prepare_jacobian_action_form
from cufem.petsc import SNESProblem, TSProblem
from tests.correctness.test_euler_forms import _has_petsc_cuda
from tests.correctness.test_simplex_mvp import (
    _unit_cube_tets,
    _unit_square_quads,
    _unit_square_triangles,
)
from tests.correctness.test_sum_factorization import _build_element_dofmap, _unit_cube_hexes


def _make_mesh_and_dofmap(
    cell_name: str, degree: int, block_size: int = 1
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, ufl.FunctionSpace]:
    if cell_name == "triangle":
        coords, cells = _unit_square_triangles(4, 3)
        gdim = 2
    elif cell_name == "quadrilateral":
        coords, cells = _unit_square_quads(4, 3)
        gdim = 2
    elif cell_name == "tetrahedron":
        coords, cells = _unit_cube_tets(2, 2, 2)
        gdim = 3
    else:
        coords, cells = _unit_cube_hexes(2, 2, 2, distort=True)
        gdim = 3

    el_s = basix.ufl.element("Lagrange", cell_name, degree)
    el = (
        el_s
        if block_size == 1
        else basix.ufl.blocked_element(el_s, shape=(block_size,))
    )
    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(gdim,)))
    V = ufl.FunctionSpace(dom, el)
    dofmap, dof_coords = _build_element_dofmap(coords, cells, el_s.basix_element)
    return coords, cells, dofmap, dof_coords, V


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("cell_name", "degree"),
    [
        ("triangle", 1),
        ("triangle", 3),
        ("quadrilateral", 2),
        ("quadrilateral", 3),
        ("tetrahedron", 1),
        ("hexahedron", 2),
    ],
)
def test_qdata_caching_matches_direct_across_elements(
    cell_name: str, degree: int, tmp_path: Path
) -> None:
    """cache_jacobian_data=True matches False to ~1e-12 with 0 B register spills."""
    coords, cells, dofmap, dof_coords, V = _make_mesh_and_dofmap(cell_name, degree)
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    F = (
        ufl.exp(0.25 * u) * ufl.inner(ufl.grad(u), ufl.grad(v))
        + (u + 0.3 * u * u * u) * v
    ) * ufl.dx(metadata={"quadrature_degree": 2 * degree})

    jac_action, dx_c = prepare_jacobian_action_form(F, u)
    opts = CompileOptions(cache_dir=tmp_path / "cache")
    op_ref = compile_form(
        jac_action,
        mode="action",
        action_coefficient=dx_c,
        compile_options=opts,
        cache_jacobian_data=False,
        warn_on_spills=False,
    )
    op_qd = compile_form(
        jac_action,
        mode="action",
        action_coefficient=dx_c,
        compile_options=opts,
        cache_jacobian_data=True,
        warn_on_spills=False,
    )

    assert op_qd.qdata_setup_op is not None
    assert op_qd.num_qdata_slots > 0
    assert op_qd.compiled.stats.local_size_bytes == 0
    assert op_qd.qdata_setup_op.compiled.stats.local_size_bytes == 0

    n_dofs = dof_coords.shape[0]
    rng = np.random.default_rng(42)
    u_arr = 0.2 * rng.standard_normal(n_dofs)
    dx_arr = rng.standard_normal(n_dofs)

    with MeshGPU(coords, cells, dofmap) as mesh:
        # Infer which reduced index is u (non-action coeff)
        u_idx = 0
        y_ref = op_ref.apply_numpy(mesh, x=dx_arr, coeff_arrays={u_idx: u_arr})
        y_qd = op_qd.apply_numpy(mesh, x=dx_arr, coeff_arrays={u_idx: u_arr})
        np.testing.assert_allclose(y_qd, y_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
def test_qdata_caching_subdomains_and_mixed_facets(tmp_path: Path) -> None:
    """Subdomain-tagged cell integrals dx(1)+dx(2) and mixed dx+ds match uncached exactly."""
    coords, cells, dofmap, dof_coords, V = _make_mesh_and_dofmap("quadrilateral", 2)
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    F = (
        ufl.exp(0.2 * u) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(1)
        + (2.0 + u * u) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(2)
        + (1.0 + 0.5 * u) * u * v * ufl.ds
    )
    jac_action, dx_c = prepare_jacobian_action_form(F, u)
    opts = CompileOptions(cache_dir=tmp_path / "cache")
    op_ref = compile_form(
        jac_action,
        mode="action",
        action_coefficient=dx_c,
        compile_options=opts,
        cache_jacobian_data=False,
        warn_on_spills=False,
    )
    op_qd = compile_form(
        jac_action,
        mode="action",
        action_coefficient=dx_c,
        compile_options=opts,
        cache_jacobian_data=True,
        warn_on_spills=False,
    )

    assert any(sub.num_qdata_slots > 0 for sub in (op_qd, *op_qd.extra_operators))
    n_cells = cells.shape[0]
    n_dofs = dof_coords.shape[0]
    rng = np.random.default_rng(13)
    u_arr = 0.25 * rng.standard_normal(n_dofs)
    dx_arr = rng.standard_normal(n_dofs)

    # Exterior facets of 4x3 quad mesh
    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    fverts = ((0, 1), (0, 2), (1, 3), (2, 3))
    for c_idx in range(n_cells):
        for f_id, (v0, v1) in enumerate(fverts):
            a, b = int(cells[c_idx, v0]), int(cells[c_idx, v1])
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((c_idx, f_id))
    ext_facets = np.array(
        [owners[0] for owners in edge_map.values() if len(owners) == 1], dtype=np.int32
    )
    sub1 = np.arange(0, n_cells // 2, dtype=np.int32)
    sub2 = np.arange(n_cells // 2, n_cells, dtype=np.int32)

    with MeshGPU(coords, cells, dofmap) as mesh:
        mesh.set_cell_subdomains({1: sub1, 2: sub2})
        mesh.set_exterior_facets(ext_facets)
        y_ref = op_ref.apply_numpy(mesh, x=dx_arr, coeff_arrays={0: u_arr})
        y_qd = op_qd.apply_numpy(mesh, x=dx_arr, coeff_arrays={0: u_arr})
        np.testing.assert_allclose(y_qd, y_ref, rtol=1e-12, atol=1e-12)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.skipif(not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable")
def test_snes_qdata_caching_and_dirty_invalidation(tmp_path: Path) -> None:
    """SNESProblem qdata caching stays exact across u, coeff, and constant updates."""
    coords, cells, dofmap, dof_coords, V = _make_mesh_and_dofmap("triangle", 2)
    u = ufl.Coefficient(V)
    kappa = ufl.Coefficient(V)
    alpha = ufl.Constant(V.ufl_domain())
    v = ufl.TestFunction(V)
    F = (
        kappa * ufl.exp(0.2 * u) * ufl.inner(ufl.grad(u), ufl.grad(v))
        + alpha * u * v
    ) * ufl.dx(metadata={"quadrature_degree": 4})

    n_dofs = dof_coords.shape[0]
    rng = np.random.default_rng(99)
    k0 = 1.0 + 0.3 * rng.random(n_dofs)
    k1 = 2.0 + 0.5 * rng.random(n_dofs)
    u0 = 0.2 * rng.standard_normal(n_dofs)
    u1 = 0.3 * rng.standard_normal(n_dofs)
    dx_np = rng.standard_normal(n_dofs)

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    with (
        MeshGPU(coords, cells, dofmap) as mesh,
        SNESProblem(
            F,
            u,
            mesh,
            coeff_arrays={kappa: k0},
            constants={alpha: 1.5},
            compile_options=opts,
            cache_jacobian_data=False,
            warn_on_spills=False,
        ) as p_ref,
        SNESProblem(
            F,
            u,
            mesh,
            coeff_arrays={kappa: k0},
            constants={alpha: 1.5},
            compile_options=opts,
            cache_jacobian_data=True,
            warn_on_spills=False,
        ) as p_qd,
    ):
        assert p_qd.jac_action_op.qdata_setup_op is not None
        uv = p_qd.create_vec()
        dv = p_qd.create_vec()
        yr = p_ref.create_vec()
        yq = p_qd.create_vec()
        try:
            dv.setArray(dx_np)
            # 1. Initial state
            uv.setArray(u0)
            p_ref.evaluate_jacobian_action(uv, dv, yr)
            p_qd.evaluate_jacobian_action(uv, dv, yq)
            np.testing.assert_allclose(
                yq.getArray(readonly=True), yr.getArray(readonly=True), rtol=1e-12, atol=1e-12
            )

            # 2. Mutate auxiliary coefficient (must mark qdata dirty and refresh lazily)
            p_ref.update_coefficient(kappa, k1)
            p_qd.update_coefficient(kappa, k1)
            p_ref.jac_mat.mult(dv, yr)
            p_qd.jac_mat.mult(dv, yq)
            np.testing.assert_allclose(
                yq.getArray(readonly=True), yr.getArray(readonly=True), rtol=1e-12, atol=1e-12
            )

            # 3. Mutate constant (must mark qdata dirty and refresh lazily)
            p_ref.update_constants({alpha: 4.25})
            p_qd.update_constants({alpha: 4.25})
            p_ref.jac_mat.mult(dv, yr)
            p_qd.jac_mat.mult(dv, yq)
            np.testing.assert_allclose(
                yq.getArray(readonly=True), yr.getArray(readonly=True), rtol=1e-12, atol=1e-12
            )

            # 4. Update Newton iterate u
            uv.setArray(u1)
            p_ref.evaluate_jacobian_action(uv, dv, yr)
            p_qd.evaluate_jacobian_action(uv, dv, yq)
            np.testing.assert_allclose(
                yq.getArray(readonly=True), yr.getArray(readonly=True), rtol=1e-12, atol=1e-12
            )
        finally:
            for vv in (uv, dv, yr, yq):
                vv.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.skipif(not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable")
def test_ts_qdata_caching_shift_and_bdf_history(tmp_path: Path) -> None:
    """TSProblem qdata caching matches uncached across shifts and TSBDF steps."""
    coords, cells, dofmap, dof_coords, V = _make_mesh_and_dofmap("quadrilateral", 2)
    u = ufl.Coefficient(V)
    udot = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    # Nonlinear mass & diffusion so both u and udot enter qdata
    F = (
        (1.0 + 0.3 * u * u) * udot * v
        + ufl.exp(0.2 * u) * ufl.inner(ufl.grad(u), ufl.grad(v))
    ) * ufl.dx(metadata={"quadrature_degree": 4})

    n_dofs = dof_coords.shape[0]
    rng = np.random.default_rng(7)
    u_init = 0.2 * np.sin(np.pi * dof_coords[:, 0]) * np.sin(np.pi * dof_coords[:, 1])
    dx_np = rng.standard_normal(n_dofs)

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    with (
        MeshGPU(coords, cells, dofmap) as mesh,
        TSProblem(
            F,
            u,
            udot,
            mesh,
            ts_type="bdf",
            bdf_order=2,
            compile_options=opts,
            cache_jacobian_data=False,
            warn_on_spills=False,
        ) as p_ref,
        TSProblem(
            F,
            u,
            udot,
            mesh,
            ts_type="bdf",
            bdf_order=2,
            compile_options=opts,
            cache_jacobian_data=True,
            warn_on_spills=False,
        ) as p_qd,
    ):
        assert p_qd.ijac_action_op.qdata_setup_op is not None
        uv_r, uv_q = p_ref.create_vec(), p_qd.create_vec()
        ud_v, dx_v = p_qd.create_vec(), p_qd.create_vec()
        yr, yq = p_ref.create_vec(), p_qd.create_vec()
        try:
            uv_r.setArray(u_init)
            uv_q.setArray(u_init)
            ud_v.setArray(0.1 * rng.standard_normal(n_dofs))
            dx_v.setArray(dx_np)

            for sh in (1.0, 12.5):
                p_ref.evaluate_ijacobian_action(0.0, uv_r, ud_v, sh, dx_v, yr)
                p_qd.evaluate_ijacobian_action(0.0, uv_q, ud_v, sh, dx_v, yq)
                np.testing.assert_allclose(
                    yq.getArray(readonly=True), yr.getArray(readonly=True), rtol=1e-12, atol=1e-12
                )

            # Run 4 TSBDF(2) steps and verify identical solution & SNES/KSP counts
            for p in (p_ref, p_qd):
                p.snes.setTolerances(rtol=1e-10, atol=1e-12)
                p.ksp.setType("gmres")
                p.ksp.setTolerances(rtol=1e-11, atol=1e-13)
                p.ts.setTime(0.0)
                p.ts.setTimeStep(0.02)
                p.ts.setMaxSteps(4)
                p.ts.setMaxTime(1.0)
            p_ref.ts.solve(uv_r)
            p_qd.ts.solve(uv_q)
            assert p_qd.ts.getStepNumber() == 4
            np.testing.assert_allclose(
                uv_q.getArray(readonly=True), uv_r.getArray(readonly=True), rtol=1e-10, atol=1e-11
            )
            assert p_qd.ts.getSNESIterations() == p_ref.ts.getSNESIterations()
        finally:
            for vv in (uv_r, uv_q, ud_v, dx_v, yr, yq):
                vv.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_qdata_caching_nonlinear_and_ts(tmp_path: Path) -> None:
    """cufem.dolfinx NonlinearProblem and ts_problem forward cache_jacobian_data cleanly."""
    dfem = pytest.importorskip("dolfinx.fem")
    dmesh = pytest.importorskip("dolfinx.mesh")
    mpi = pytest.importorskip("mpi4py.MPI")
    import cufem.dolfinx as cdx

    comm = mpi.COMM_SELF
    msh = dmesh.create_unit_square(comm, 6, 6, dmesh.CellType.quadrilateral)
    V = dfem.functionspace(msh, ("Lagrange", 2))
    fdim = msh.topology.dim - 1
    msh.topology.create_connectivity(fdim, msh.topology.dim)
    bf = dmesh.locate_entities_boundary(msh, fdim, lambda x: np.full(x.shape[1], True))
    bdofs = dfem.locate_dofs_topological(V, fdim, bf)
    bcs = [dfem.dirichletbc(np.float64(0.0), bdofs, V)]

    u_ref, u_qd = dfem.Function(V), dfem.Function(V)
    v = ufl.TestFunction(V)
    F_ref = ((1.0 + u_ref * u_ref) * ufl.inner(ufl.grad(u_ref), ufl.grad(v)) - 1.0 * v) * ufl.dx
    F_qd = ((1.0 + u_qd * u_qd) * ufl.inner(ufl.grad(u_qd), ufl.grad(v)) - 1.0 * v) * ufl.dx
    opts = CompileOptions(cache_dir=tmp_path / "cache")

    with (
        cdx.NonlinearProblem(
            F_ref,
            u_ref,
            bcs=bcs,
            petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "snes_rtol": 1e-10},
            compile_options=opts,
            cache_jacobian_data=False,
            warn_on_spills=False,
        ) as p_ref,
        cdx.NonlinearProblem(
            F_qd,
            u_qd,
            bcs=bcs,
            petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "snes_rtol": 1e-10},
            compile_options=opts,
            cache_jacobian_data=True,
            warn_on_spills=False,
        ) as p_qd,
    ):
        assert p_qd.problem.jac_action_op.qdata_setup_op is not None
        p_ref.solve()
        p_qd.solve()
        np.testing.assert_allclose(u_qd.x.array, u_ref.x.array, rtol=1e-9, atol=1e-10)

    u_t, udot_t = dfem.Function(V), dfem.Function(V)
    F_ts = (udot_t * v + (1.0 + u_t * u_t) * ufl.inner(ufl.grad(u_t), ufl.grad(v)) - v) * ufl.dx
    with cdx.ts_problem(
        F_ts,
        u_t,
        udot_t,
        bcs=bcs,
        compile_options=opts,
        cache_jacobian_data=True,
        warn_on_spills=False,
    ) as tsp:
        assert tsp.ijac_action_op.qdata_setup_op is not None
        uv = tsp.create_vec()
        try:
            uv.set(0.0)
            tsp.ksp.setType("gmres")
            tsp.ksp.getPC().setType("jacobi")
            tsp.snes.setTolerances(rtol=1e-8)
            tsp.ts.setTimeStep(0.05)
            tsp.ts.setMaxSteps(2)
            tsp.ts.solve(uv)
            assert tsp.ts.getStepNumber() == 2
        finally:
            uv.destroy()
