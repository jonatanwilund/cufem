"""Regression tests: Euler forms, sub-warp simplices, BoundOperator, state bumps & BlockJacobi."""

from __future__ import annotations

import basix.ufl
import numpy as np
import pytest
import ufl

from cufem import CompileOptions, ExecutionStrategy, MeshGPU, compile_form
from cufem.cufc.jit.nvrtc_backend import from_device, to_device
from cufem.petsc import MatShell, SNESProblem
from tests.correctness.test_simplex_mvp import _unit_square_quads, _unit_square_triangles
from tests.correctness.test_sum_factorization import _build_element_dofmap


def _has_petsc_cuda() -> bool:
    try:
        from petsc4py import PETSc  # type: ignore[import-untyped]

        v = PETSc.Vec().create(comm=PETSc.COMM_SELF)
        v.setType(PETSc.Vec.Type.CUDA)
        v.setSizes(4)
        v.setUp()
        v.destroy()
        return True
    except Exception:
        return False


def _exterior_facets(
    coords: np.ndarray,
    cells: np.ndarray,
    cell_name: str,
) -> np.ndarray:
    """Return all exterior (boundary) facets ``(cell_idx, local_facet_id)`` of a 2D mesh."""
    if cell_name == "triangle":
        fverts = ((1, 2), (0, 2), (0, 1))
    else:
        fverts = ((0, 1), (0, 2), (1, 3), (2, 3))

    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c_idx in range(cells.shape[0]):
        for f_id, (v0, v1) in enumerate(fverts):
            a, b = int(cells[c_idx, v0]), int(cells[c_idx, v1])
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((c_idx, f_id))

    ext = [owners[0] for owners in edge_map.values() if len(owners) == 1]
    return np.array(ext, dtype=np.int32)


@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_euler_div_listtensor_and_ibp_equivalence(cell_name: str) -> None:
    """ufl.div(as_matrix(...)) matches manual divergence & IBP+ds on tri/quad with 0 spills."""
    if cell_name == "triangle":
        coords, cells = _unit_square_triangles(4, 3)
    else:
        coords, cells = _unit_square_quads(4, 3)

    el_u = basix.ufl.element("Lagrange", cell_name, 1, shape=(4,))
    el_eps = basix.ufl.element("DG", cell_name, 0)
    el_mesh = basix.ufl.element("Lagrange", cell_name, 1, shape=(2,))
    domain = ufl.Mesh(el_mesh)
    V_U = ufl.FunctionSpace(domain, el_u)
    V_eps = ufl.FunctionSpace(domain, el_eps)

    U = ufl.Coefficient(V_U)
    eps = ufl.Coefficient(V_eps)
    W = ufl.TestFunction(V_U)
    n = ufl.FacetNormal(domain)

    gamma = 1.4
    rho, mx, my, E = U[0], U[1], U[2], U[3]
    u_vel, v_vel = mx / rho, my / rho
    p = (gamma - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho)
    F_euler = ufl.as_matrix(
        [
            [mx, my],
            [mx * u_vel + p, mx * v_vel],
            [my * u_vel, my * v_vel + p],
            [(E + p) * u_vel, (E + p) * v_vel],
        ]
    )
    divF_manual = ufl.as_vector(
        [ufl.grad(F_euler[i, 0])[0] + ufl.grad(F_euler[i, 1])[1] for i in range(4)]
    )

    dx_q = ufl.dx(metadata={"quadrature_degree": 4})
    ds_q = ufl.ds(metadata={"quadrature_degree": 4})

    L_div = (ufl.inner(ufl.div(F_euler), W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))) * dx_q
    L_manual = (ufl.inner(divF_manual, W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))) * dx_q

    F_poly = ufl.as_matrix(
        [
            [mx, my],
            [mx * mx + rho, mx * my],
            [my * mx, my * my + rho],
            [E * mx, E * my],
        ]
    )
    L_poly_strong = ufl.inner(ufl.div(F_poly), W) * dx_q
    L_poly_ibp = -ufl.inner(F_poly, ufl.grad(W)) * dx_q + ufl.inner(F_poly * n, W) * ds_q

    opts = CompileOptions()
    op_div = compile_form(L_div, mode="residual", compile_options=opts)
    op_man = compile_form(L_manual, mode="residual", compile_options=opts)
    op_ps = compile_form(L_poly_strong, mode="residual", compile_options=opts)
    op_pi = compile_form(L_poly_ibp, mode="residual", compile_options=opts)

    for op in (op_div, op_man, op_ps, op_pi):
        assert op.compiled.stats.local_size_bytes == 0
        assert all(sub.compiled.stats.local_size_bytes == 0 for sub in op.extra_operators)

    dofmap, dof_coords = _build_element_dofmap(coords, cells, el_u.basix_element)
    n_nodes = dof_coords.shape[0]
    n_cells = cells.shape[0]

    rng = np.random.default_rng(7)
    U_host = np.empty((n_nodes, 4), dtype=np.float64)
    U_host[:, 0] = 1.0 + 0.2 * dof_coords[:, 0] + 0.1 * rng.random(n_nodes)
    U_host[:, 1] = 0.3 * np.sin(np.pi * dof_coords[:, 0]) + 0.05 * rng.standard_normal(n_nodes)
    U_host[:, 2] = 0.2 * np.cos(np.pi * dof_coords[:, 1]) + 0.05 * rng.standard_normal(n_nodes)
    U_host[:, 3] = 2.5 + 0.3 * dof_coords[:, 1] + 0.1 * rng.random(n_nodes)
    U_flat = U_host.ravel()
    eps_host = (0.01 + 0.02 * rng.random(n_cells)).astype(np.float64)

    dg0_dofmap = np.arange(n_cells, dtype=np.int32)[:, None]
    ext_facets = _exterior_facets(coords, cells, cell_name)

    with MeshGPU(coords, cells, dofmap, block_size=4) as mesh:
        mesh.register_coeff_dofmap(1, dg0_dofmap)
        mesh.set_exterior_facets(ext_facets)

        r_div = op_div.apply_numpy(mesh, coeff_arrays={0: U_flat, 1: eps_host})
        r_man = op_man.apply_numpy(mesh, coeff_arrays={0: U_flat, 1: eps_host})
        np.testing.assert_allclose(r_div, r_man, rtol=1e-13, atol=1e-13)

        r_ps = op_ps.apply_numpy(mesh, coeff_arrays={0: U_flat})
        r_pi = op_pi.apply_numpy(mesh, coeff_arrays={0: U_flat})
        np.testing.assert_allclose(r_ps, r_pi, rtol=1e-12, atol=1e-12)


def test_subwarp_and_one_thread_per_cell_agreement() -> None:
    """Sub-warp cooperative sizes (4, 8, 16, 32) match 1-thread/cell on partial-warp meshes."""
    # 5x3 grid = 30 triangles (not a multiple of 32 -> tests partial-warp __syncwarp safety!)
    coords, cells = _unit_square_triangles(5, 3)
    el = basix.ufl.element("Lagrange", "triangle", 1, shape=(2,))
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (
        2.0 * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v)))
        + 3.0 * ufl.div(u) * ufl.div(v)
        + ufl.inner(u, v)
    ) * ufl.dx(metadata={"quadrature_degree": 3})

    opts = CompileOptions()
    op_1t = compile_form(
        a, mode="action", strategy=ExecutionStrategy.ONE_THREAD_PER_CELL, compile_options=opts
    )
    rng = np.random.default_rng(11)
    x = rng.standard_normal(coords.shape[0] * 2)

    with MeshGPU(coords, cells, cells, block_size=2) as mesh:
        y_ref = op_1t.apply_numpy(mesh, x)
        for sw in (4, 8, 16, 32):
            op_sw = compile_form(
                a,
                mode="action",
                strategy=ExecutionStrategy.WARP_PER_CELL,
                subwarp_size=sw,
                compile_options=opts,
            )
            assert op_sw.block_dim[0] == sw
            assert op_sw.compiled.stats.local_size_bytes == 0
            y_sw = op_sw.apply_numpy(mesh, x)
            np.testing.assert_allclose(y_sw, y_ref, rtol=1e-13, atol=1e-13)


def test_bound_operator_matches_apply_device() -> None:
    """BoundOperator zero-allocation launch matches apply_device to 1e-14 (Buffer & uint64)."""
    coords, cells = _unit_square_triangles(4, 4)
    bc_nodes = np.arange(0, 5)
    bc_dofs = np.concatenate([bc_nodes * 2, bc_nodes * 2 + 1]).astype(np.int32)
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (2.0 * ufl.inner(ufl.sym(ufl.grad(u)), ufl.sym(ufl.grad(v))) + ufl.inner(u, v)) * ufl.dx

    opts = CompileOptions()
    op = compile_form(a, mode="action", compile_options=opts)

    rng = np.random.default_rng(19)
    x_host = rng.standard_normal(coords.shape[0] * 2)
    with MeshGPU(coords, cells, cells, block_size=2, bc_dofs=bc_dofs) as mesh:
        y_ref = op.apply_numpy(mesh, x_host)
        bound = op.bind(mesh)
        d_x = to_device(x_host, device=mesh.device, stream=mesh.stream)
        d_y = to_device(np.zeros_like(x_host), device=mesh.device, stream=mesh.stream)
        try:
            # Launch with Buffer objects
            bound.launch(mesh.stream, x_ptr=d_x, y_ptr=d_y, zero_output=True)
            y_buf = from_device(d_y, x_host.shape, np.float64, stream=mesh.stream)
            np.testing.assert_allclose(y_buf, y_ref, rtol=1e-14, atol=1e-14)

            # Launch with raw integer device pointers
            bound.launch(
                mesh.stream, x_ptr=int(d_x.handle), y_ptr=int(d_y.handle), zero_output=True
            )
            y_ptr = from_device(d_y, x_host.shape, np.float64, stream=mesh.stream)
            np.testing.assert_allclose(y_ptr, y_ref, rtol=1e-14, atol=1e-14)
        finally:
            d_x.close()
            d_y.close()


@pytest.mark.skipif(not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable")
@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_block_diagonal_and_block_jacobi_pc(cell_name: str) -> None:
    """mode='block_diagonal' matches exact column probing and BlockJacobiPC solves cleanly."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = (
        _unit_square_triangles(5, 5) if cell_name == "triangle" else _unit_square_quads(5, 5)
    )
    n_nodes = coords.shape[0]
    bc_nodes = np.arange(0, 6)
    bc_dofs = np.concatenate([bc_nodes * 2, bc_nodes * 2 + 1]).astype(np.int32)

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_name, 1, shape=(2,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    eps = lambda w: ufl.sym(ufl.grad(w))  # noqa: E731
    a = (2.0 * ufl.inner(eps(u), eps(v)) + 15.0 * ufl.div(u) * ufl.div(v)) * ufl.dx

    opts = CompileOptions()
    op_act = compile_form(a, mode="action", compile_options=opts)
    op_bd = compile_form(a, mode="block_diagonal", compile_options=opts)
    assert op_bd.compiled.stats.local_size_bytes == 0

    with MeshGPU(coords, cells, cells, block_size=2, bc_dofs=bc_dofs) as mesh:
        blocks = op_bd.apply_numpy(mesh).reshape(n_nodes, 2, 2)
        for i in range(12):
            for c in range(2):
                e = np.zeros(n_nodes * 2)
                e[i * 2 + c] = 1.0
                col = op_act.apply_numpy(mesh, e)
                np.testing.assert_allclose(blocks[i, :, c], col[i * 2 : i * 2 + 2], atol=1e-12)

        with MatShell(a, mesh, compile_options=opts) as sh:
            x, b = sh.create_vecs()
            sol = x.duplicate()
            rng = np.random.default_rng(23)
            x_ex = rng.standard_normal(n_nodes * 2)
            x_ex[bc_dofs] = 0.0
            x.setArray(x_ex)
            sh.mat.mult(x, b)

            ksp = PETSc.KSP().create(PETSc.COMM_SELF)
            ksp.setOperators(sh.mat)
            ksp.setType(PETSc.KSP.Type.CG)
            ksp.setTolerances(rtol=1e-10, max_it=400)
            sh.attach_block_jacobi(ksp.getPC())
            ksp.solve(b, sol)
            assert ksp.getConvergedReason() > 0
            np.testing.assert_allclose(sol.getArray(readonly=True), x_ex, rtol=1e-8, atol=1e-9)
            ksp.destroy()
            x.destroy()
            b.destroy()
            sol.destroy()


@pytest.mark.gpu
@pytest.mark.parametrize("scalar_type", ["float64", "float32"])
@pytest.mark.parametrize("block_size", [1, 2, 3, 4, 5])
def test_block_jacobi_invert_zero_spills_and_accuracy(
    scalar_type: str, block_size: int
) -> None:
    """BlockJacobiPC invert/apply kernels have 0 B spills and match np.linalg.inv exactly."""
    from cufem.cufc.jit.introspection import _import_cuda_core
    from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel, from_device, to_device
    from cufem.petsc.block_jacobi import _generate_block_jacobi_kernels, _invert_block_size

    st: str = scalar_type
    dtype = np.float64 if st == "float64" else np.float32
    inv_tpb = _invert_block_size(block_size, st)  # type: ignore[arg-type]
    src = _generate_block_jacobi_kernels(block_size, st)  # type: ignore[arg-type]
    opts = CompileOptions()
    inv_ker = compile_cuda_kernel(
        src,
        f"cufc_invert_nodal_blocks_b{block_size}",
        options=opts,
        device_id=0,
        block_size=inv_tpb,
        warn_on_spills=True,
    )
    app_ker = compile_cuda_kernel(
        src,
        f"cufc_apply_nodal_blocks_b{block_size}",
        options=opts,
        device_id=0,
        block_size=256,
        warn_on_spills=True,
    )
    assert inv_ker.stats.local_size_bytes == 0
    assert app_ker.stats.local_size_bytes == 0

    cc = _import_cuda_core()
    dev = cc.Device(0)
    dev.set_current()
    stream = cc.LEGACY_DEFAULT_STREAM
    rng = np.random.default_rng(100 + block_size)
    n_good = 64
    n_total = n_good + 1
    mats = rng.standard_normal((n_total, block_size, block_size)).astype(dtype)
    for r in range(block_size):
        mats[:n_good, r, r] += dtype(block_size + 2.0)
    # Last block is singular (zero column/row) to verify safe diagonal inverse fallback
    mats[-1] = dtype(0.0)
    if block_size >= 2:
        mats[-1, 0, 0] = dtype(4.0)
    else:
        mats[-1, 0, 0] = dtype(0.0)

    flat = np.ascontiguousarray(mats.reshape(-1))
    d_blocks = to_device(flat, device=dev, stream=stream)
    try:
        cfg = inv_ker.get_launch_config((n_total + inv_tpb - 1) // inv_tpb, inv_tpb)
        cc.launch(stream, cfg, inv_ker.kernel, np.int32(n_total), d_blocks)
        got = from_device(d_blocks, flat.shape, dtype, stream=stream).reshape(
            n_total, block_size, block_size
        )
    finally:
        d_blocks.close()

    ref = np.linalg.inv(mats[:n_good].astype(np.float64)).astype(dtype)
    tol = 1e-12 if st == "float64" else 1e-5
    np.testing.assert_allclose(got[:n_good], ref, rtol=tol, atol=tol)
    if block_size >= 2:
        exp_sing = np.zeros((block_size, block_size), dtype=dtype)
        exp_sing[0, 0] = dtype(0.25)
        for r in range(1, block_size):
            exp_sing[r, r] = dtype(1.0)
        np.testing.assert_allclose(got[-1], exp_sing, rtol=tol, atol=tol)
    else:
        np.testing.assert_allclose(got[-1], np.array([[1.0]], dtype=dtype), rtol=tol, atol=tol)


@pytest.mark.skipif(not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable")
def test_snes_state_invalidation_refreshes_pc_diagonal() -> None:
    """SNESProblem bumps Mat state on Newton/coeff/const updates so PCJACOBI refreshes."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _unit_square_triangles(4, 4)
    n_nodes = coords.shape[0]
    bc_dofs = np.where(
        (coords[:, 0] < 1e-10)
        | (coords[:, 0] > 1.3 * 1.0 + 0.15 * coords[:, 1] - 1e-6)
        | (coords[:, 1] < 1e-10)
    )[0].astype(np.int32)
    if bc_dofs.size == 0:
        bc_dofs = np.arange(0, 5, dtype=np.int32)

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1))
    u = ufl.Coefficient(V)
    f_rhs = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    c_val = ufl.Constant(dom)
    F = (
        (1.0 + c_val * ufl.inner(ufl.grad(u), ufl.grad(u))) * ufl.inner(ufl.grad(u), ufl.grad(v))
        - f_rhs * v
    ) * ufl.dx

    opts = CompileOptions()
    with (
        MeshGPU(coords, cells, cells, bc_dofs=bc_dofs) as mesh,
        SNESProblem(
            F,
            u,
            mesh,
            coeff_arrays={1: np.ones(n_nodes)},
            constants=[2.0],
            compile_options=opts,
        ) as prob,
    ):
        s0 = prob.jac_mat.stateGet()
        prob.update_coefficient(1, np.full(n_nodes, 2.0))
        s1 = prob.jac_mat.stateGet()
        prob.update_constants([3.0])
        s2 = prob.jac_mat.stateGet()
        assert s1 > s0 and s2 > s1

        # Count how many times PETSc calls getDiagonal during a multi-iteration Newton solve
        diag_calls = 0
        orig_diag = prob._jac_diagonal

        def _counting_diag(d_vec: object) -> None:
            nonlocal diag_calls
            diag_calls += 1
            orig_diag(d_vec)

        prob._jac_diagonal = _counting_diag  # type: ignore[method-assign]
        snes = prob.snes
        snes.setTolerances(rtol=1e-9, max_it=15)
        ksp = snes.getKSP()
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.getPC().setType(PETSc.PC.Type.JACOBI)

        u_vec = prob.create_vec()
        u_vec.set(0.0)
        snes.solve(None, u_vec)
        n_newt = snes.getIterationNumber()
        u_vec.destroy()
        assert n_newt >= 2
        assert diag_calls >= n_newt, (
            f"Expected PCJACOBI to refresh diagonal on each Newton step "
            f"(n_newt={n_newt}, diag_calls={diag_calls})."
        )


def _extract_ext_and_int_facets(
    cells: np.ndarray,
    cell_name: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(exterior_facets, interior_facets)`` for a 2D tri/quad mesh."""
    if cell_name == "triangle":
        fverts = ((1, 2), (0, 2), (0, 1))
    else:
        fverts = ((0, 1), (0, 2), (1, 3), (2, 3))

    edge_map: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for c_idx in range(cells.shape[0]):
        for f_id, (v0, v1) in enumerate(fverts):
            a, b = int(cells[c_idx, v0]), int(cells[c_idx, v1])
            key = (a, b) if a < b else (b, a)
            edge_map.setdefault(key, []).append((c_idx, f_id))

    ext: list[tuple[int, int]] = []
    intr: list[tuple[int, int, int, int]] = []
    for owners in edge_map.values():
        if len(owners) == 1:
            ext.append(owners[0])
        elif len(owners) == 2:
            (c0, f0), (c1, f1) = owners
            intr.append((c0, f0, c1, f1))
    return (
        np.array(ext, dtype=np.int32).reshape(-1, 2),
        np.array(intr, dtype=np.int32).reshape(-1, 4),
    )


@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_facet_diagonal_exterior_robin_and_interior_sipg(
    cell_name: str) -> None:
    """Verify ds (Robin) and dx+dS+ds (SIPG DG1) mode='diagonal' vs exact column probing."""
    if cell_name == "triangle":
        coords, cells = _unit_square_triangles(3, 3)
    else:
        coords, cells = _unit_square_quads(3, 3)
    ext_f, int_f = _extract_ext_and_int_facets(cells, cell_name)
    opts = CompileOptions()

    # 1. CG1 Robin: dx + ds
    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_name, 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a_rob = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + (4.5 * u * v) * ufl.ds
    op_act = compile_form(a_rob, mode="action", compile_options=opts)
    op_diag = compile_form(a_rob, mode="diagonal", compile_options=opts)
    for sub in (op_diag, *op_diag.extra_operators):
        assert sub.compiled.stats.local_size_bytes == 0

    n_nodes = coords.shape[0]
    with MeshGPU(coords, cells, cells, num_dofs=n_nodes) as mesh:
        mesh.set_exterior_facets(ext_f)
        d = op_diag.apply_numpy(mesh)
        for i in range(n_nodes):
            e = np.zeros(n_nodes)
            e[i] = 1.0
            col = op_act.apply_numpy(mesh, e)
            np.testing.assert_allclose(d[i], col[i], rtol=1e-12, atol=1e-12)

    # 2. SIPG DG1: dx + dS + ds (triangle)
    if cell_name == "triangle":
        n_cells = cells.shape[0]
        dg_dm = np.arange(n_cells * 3, dtype=np.int32).reshape(n_cells, 3)
        n_dg = n_cells * 3
        V_dg = ufl.FunctionSpace(dom, basix.ufl.element("DG", "triangle", 1))
        ud, vd = ufl.TrialFunction(V_dg), ufl.TestFunction(V_dg)
        n = ufl.FacetNormal(dom)
        gamma = ufl.Constant(dom)
        a_sipg = (
            ufl.inner(ufl.grad(ud), ufl.grad(vd)) * ufl.dx
            - ufl.inner(ufl.avg(ufl.grad(ud)), ufl.jump(vd, n)) * ufl.dS
            - ufl.inner(ufl.jump(ud, n), ufl.avg(ufl.grad(vd))) * ufl.dS
            + gamma * ufl.inner(ufl.jump(ud), ufl.jump(vd)) * ufl.dS
            - ufl.inner(ufl.grad(ud), n) * vd * ufl.ds
            - ufl.inner(ufl.grad(vd), n) * ud * ufl.ds
            + gamma * ud * vd * ufl.ds
        )
        op_s_act = compile_form(a_sipg, mode="action", compile_options=opts)
        op_s_diag = compile_form(a_sipg, mode="diagonal", compile_options=opts)
        for sub in (op_s_diag, *op_s_diag.extra_operators):
            assert sub.compiled.stats.local_size_bytes == 0

        with MeshGPU(coords, cells, dg_dm, num_dofs=n_dg) as mesh_dg:
            mesh_dg.set_exterior_facets(ext_f)
            mesh_dg.set_interior_facets(int_f)
            d_dg = op_s_diag.apply_numpy(mesh_dg, constants=[40.0])
            for i in range(0, n_dg, 3):
                e = np.zeros(n_dg)
                e[i] = 1.0
                col = op_s_act.apply_numpy(mesh_dg, e, constants=[40.0])
                np.testing.assert_allclose(d_dg[i], col[i], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("cell_name", ["triangle", "quadrilateral"])
def test_euler_weak_bc_facet_block_diagonal_and_eigenvalues(
    cell_name: str) -> None:
    """Weak-BC Euler (dx IBP + ds Lax-Friedrichs & slip wall): exact block_diag + positive eigs."""
    nx, ny = 8, 2
    if cell_name == "triangle":
        coords, cells = _unit_square_triangles(nx, ny)
    else:
        coords, cells = _unit_square_quads(nx, ny)
    # Map to [0, 1] x [0, 0.2] Sod tube geometry
    coords[:, 1] *= 0.2
    ext_f, _ = _extract_ext_and_int_facets(cells, cell_name)
    n_nodes = coords.shape[0]
    n_cells = cells.shape[0]

    dom = ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(2,)))
    V_U = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_name, 1, shape=(4,)))
    V_eps = ufl.FunctionSpace(dom, basix.ufl.element("DG", cell_name, 0))
    U = ufl.Coefficient(V_U)
    U_b = ufl.Coefficient(V_U)
    eps = ufl.Coefficient(V_eps)
    W = ufl.TestFunction(V_U)
    dU = ufl.TrialFunction(V_U)
    dt_c = ufl.Constant(dom)
    lam_c = ufl.Constant(dom)
    n = ufl.FacetNormal(dom)

    gamma = 1.4

    def euler_flux(q: ufl.Coefficient) -> ufl.tensors.ListTensor:
        rho, mx, my, E = q[0], q[1], q[2], q[3]
        u_v, v_v = mx / rho, my / rho
        p = (gamma - 1.0) * (E - 0.5 * (mx * mx + my * my) / rho)
        return ufl.as_matrix(
            [
                [mx, my],
                [mx * u_v + p, mx * v_v],
                [my * u_v, my * v_v + p],
                [(E + p) * u_v, (E + p) * v_v],
            ]
        )

    F_u = euler_flux(U)
    F_b = euler_flux(U_b)
    p_u = (gamma - 1.0) * (U[3] - 0.5 * (U[1] * U[1] + U[2] * U[2]) / U[0])
    Fn_wall = ufl.as_vector([0.0, p_u * n[0], p_u * n[1], 0.0])
    Fn_far = 0.5 * (F_u * n + F_b * n) + 0.5 * lam_c * (U - U_b)
    is_wall = ufl.gt(abs(n[1]), 0.5)
    Fn_bc = ufl.as_vector([ufl.conditional(is_wall, Fn_wall[k], Fn_far[k]) for k in range(4)])

    dx_q = ufl.dx(metadata={"quadrature_degree": 3})
    ds_q = ufl.ds(metadata={"quadrature_degree": 3})
    R = (
        (ufl.inner(U, W) - dt_c * ufl.inner(F_u, ufl.grad(W))
         + dt_c * eps * ufl.inner(ufl.grad(U), ufl.grad(W))) * dx_q
        + dt_c * ufl.inner(Fn_bc, W) * ds_q
    )
    J = ufl.derivative(R, U, dU)

    opts = CompileOptions()
    op_act = compile_form(J, mode="action", compile_options=opts)
    op_diag = compile_form(J, mode="diagonal", compile_options=opts)
    op_bdiag = compile_form(J, mode="block_diagonal", compile_options=opts)
    for op in (op_act, op_diag, op_bdiag):
        for sub in (op, *op.extra_operators):
            assert sub.compiled.stats.local_size_bytes == 0

    # Sod shock-tube state at CFL = 2.0 (aggressive!)
    U_host = np.zeros((n_nodes, 4), dtype=np.float64)
    left = coords[:, 0] < 0.5
    U_host[left, 0] = 1.0
    U_host[left, 3] = 1.0 / (gamma - 1.0)
    U_host[~left, 0] = 0.125
    U_host[~left, 3] = 0.1 / (gamma - 1.0)
    U_flat = U_host.ravel()
    eps_host = np.full(n_cells, 1e-4, dtype=np.float64)
    dg0_dm = np.arange(n_cells, dtype=np.int32)[:, None]

    # Map U, eps by each operator's reduced `form_spec.coefficients` (U_b vanishes in dR/dU)
    diag_c_arrs: dict[int, np.ndarray] = {}
    for idx, c_obj in enumerate(op_diag.form_spec.coefficients):
        if c_obj == U:
            diag_c_arrs[idx] = U_flat
        elif c_obj == eps:
            diag_c_arrs[idx] = eps_host

    act_c_arrs: dict[int, np.ndarray] = {}
    for idx, c_obj in enumerate(op_act.form_spec.coefficients):
        if c_obj == U:
            act_c_arrs[idx] = U_flat
        elif c_obj == eps:
            act_c_arrs[idx] = eps_host

    eps_idx = next(i for i, c_obj in enumerate(op_diag.form_spec.coefficients) if c_obj == eps)
    assert op_bdiag.form_spec.coefficients[eps_idx] == eps
    assert op_act.form_spec.coefficients[eps_idx] == eps

    # CFL = 2.0: dt = 2.0 * dx / c_max (c_max = sqrt(1.4) ~ 1.183)
    c_max = np.sqrt(gamma)
    dt_val = 2.0 * (1.0 / nx) / c_max
    consts = [dt_val, c_max]

    with MeshGPU(coords, cells, cells, block_size=4) as mesh:
        mesh.set_exterior_facets(ext_f)
        mesh.register_coeff_dofmap(eps_idx, dg0_dm)

        # Match diagonal and 4x4 block_diagonal against exact column probing on boundary & interior
        d = op_diag.apply_numpy(mesh, coeff_arrays=diag_c_arrs, constants=consts)
        blocks = op_bdiag.apply_numpy(mesh, coeff_arrays=diag_c_arrs, constants=consts).reshape(
            n_nodes, 4, 4
        )
        probe_nodes = sorted({0, nx, n_nodes - 1, n_nodes // 2})
        for i in probe_nodes:
            for c in range(4):
                e = np.zeros(n_nodes * 4)
                e[i * 4 + c] = 1.0
                col = op_act.apply_numpy(mesh, e, coeff_arrays=act_c_arrs, constants=consts)
                np.testing.assert_allclose(d[i * 4 + c], col[i * 4 + c], rtol=1e-12, atol=1e-12)
                np.testing.assert_allclose(
                    blocks[i, :, c], col[i * 4 : i * 4 + 4], rtol=1e-12, atol=1e-12
                )

        # Mathematical guarantee: weak Lax-Friedrichs cancels the unbalanced boundary flux,
        # so EVERY 4x4 nodal block across the entire mesh has strictly positive real eigenvalues!
        min_re_eig = min(float(np.min(np.linalg.eigvals(blocks[i]).real)) for i in range(n_nodes))
        max_cond = max(float(np.linalg.cond(blocks[i])) for i in range(n_nodes))
        assert min_re_eig > 0.0, f"Non-positive boundary block eigenvalue: {min_re_eig}"
        assert max_cond < 100.0, f"Ill-conditioned nodal block: max_cond={max_cond}"
