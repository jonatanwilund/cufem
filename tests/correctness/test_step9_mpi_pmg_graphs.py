"""Step 9 tests: CUDA Graph capture, GPU p-multigrid (PCMG), and 2-rank MPI overlap."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import basix.ufl
import cuda.core as cc
import numpy as np
import pytest
import ufl

from cufem import CapturedOperatorGraph, CompileOptions, MeshGPU, compile_form
from cufem.cufc.jit.nvrtc_backend import from_device, to_device
from cufem.petsc import (
    MatShell,
    PMultigrid,
    PTransferMat,
    create_cuda_vec,
)
from tests.correctness.test_simplex_mvp import _unit_square_quads
from tests.correctness.test_sum_factorization import _build_element_dofmap, _unit_cube_hexes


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


def _find_mpirun() -> str | None:
    try:
        import petsc4py  # type: ignore[import-untyped]

        cfg = petsc4py.get_config()
        petsc_dir = cfg.get("PETSC_DIR") or os.environ.get("PETSC_DIR")
        petsc_arch = cfg.get("PETSC_ARCH") or os.environ.get("PETSC_ARCH", "")
        if petsc_dir:
            candidate = Path(petsc_dir) / petsc_arch / "bin" / "mpirun"
            if candidate.exists():
                return str(candidate)
    except Exception:
        pass
    return shutil.which("mpirun")


pytestmark = pytest.mark.skipif(not _has_petsc_cuda(), reason="CUDA-enabled petsc4py unavailable")


# ---------------------------------------------------------------------------
# 1. CUDA Graph capture and replay
# ---------------------------------------------------------------------------


def test_cuda_graph_capture_and_replay(tmp_path: Path) -> None:
    """CapturedOperatorGraph reproduces multi-kernel operator (cell + ds + BC) across replays."""
    coords, cells = _unit_square_quads(6, 6)
    el = basix.ufl.element("Lagrange", "quadrilateral", 2, basix.LagrangeVariant.gll_warped)
    dofmap, dof_coords = _build_element_dofmap(coords, cells, el.basix_element)

    # Dirichlet on x = 0, Robin on x = 1
    bc_dofs = np.where(dof_coords[:, 0] < 1e-10)[0].astype(np.int32)
    mesh_el = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    domain = ufl.Mesh(mesh_el)
    V = ufl.FunctionSpace(domain, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + 2.5 * ufl.inner(u, v) * ufl.ds

    # Exterior facets on x = 1 (Basix quad facets: 0:y=0, 1:x=0, 2:x=1, 3:y=1)
    ext_facets: list[tuple[int, int]] = []
    facet_verts = ((0, 1), (0, 2), (1, 3), (2, 3))
    for c_idx in range(cells.shape[0]):
        for f_id, (v0, v1) in enumerate(facet_verts):
            if coords[cells[c_idx, v0], 0] > 1.0 - 1e-10 and (
                coords[cells[c_idx, v1], 0] > 1.0 - 1e-10
            ):
                ext_facets.append((c_idx, f_id))
    ext_arr = np.array(ext_facets, dtype=np.int32)

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    op = compile_form(a, mode="action", compile_options=opts)
    assert op.compiled.stats.local_size_bytes == 0
    assert all(sub.compiled.stats.local_size_bytes == 0 for sub in op.extra_operators)

    with MeshGPU(coords, cells, dofmap, bc_dofs=bc_dofs) as mesh:
        mesh.set_exterior_facets(ext_arr)
        n = mesh.total_dofs
        rng = np.random.default_rng(42)
        x1 = rng.standard_normal(n).astype(np.float64)
        x2 = rng.standard_normal(n).astype(np.float64)

        d_x = to_device(x1, device=mesh.device, stream=mesh.stream)
        d_y_graph = to_device(np.zeros(n, dtype=np.float64), device=mesh.device, stream=mesh.stream)
        d_y_ref = to_device(np.zeros(n, dtype=np.float64), device=mesh.device, stream=mesh.stream)

        try:
            with CapturedOperatorGraph(op, mesh, d_x, d_y_graph) as graph:
                for x_host in (x1, x2):
                    # Copy new input into fixed d_x buffer, replay captured graph
                    h_buf = cc.Buffer.from_handle(x_host.ctypes.data, x_host.nbytes, owner=x_host)
                    d_x.copy_from(h_buf, stream=mesh.stream)
                    graph.launch(mesh.stream)
                    mesh.stream.sync()

                    # Compare against standard eager apply_device
                    op.apply_device(mesh, d_x, d_y_ref, stream=mesh.stream)
                    mesh.stream.sync()

                    y_g = from_device(d_y_graph, (n,), np.float64, stream=mesh.stream)
                    y_r = from_device(d_y_ref, (n,), np.float64, stream=mesh.stream)
                    np.testing.assert_allclose(y_g, y_r, rtol=1e-13, atol=1e-13)
        finally:
            d_x.close()
            d_y_graph.close()
            d_y_ref.close()


# ---------------------------------------------------------------------------
# 2. GPU p-Multigrid prolongation/restriction & PETSc PCMG V-cycle solve
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("with_bc", [False, True])
def test_p_transfer_exact_polynomial_and_adjoint(dim: int, with_bc: bool, tmp_path: Path) -> None:
    """Verify exact polynomial reproduction and exact <P u_c, v_f> == <u_c, P^T v_f>."""
    if dim == 2:
        coords, cells = _unit_square_quads(4, 3)
        cell_name = "quadrilateral"
    else:
        coords, cells = _unit_cube_hexes(2, 2, 2, distort=True)
        cell_name = "hexahedron"

    el_c = basix.ufl.element("Lagrange", cell_name, 1, basix.LagrangeVariant.gll_warped)
    el_f = basix.ufl.element("Lagrange", cell_name, 3, basix.LagrangeVariant.gll_warped)
    dm_c, pts_c = _build_element_dofmap(coords, cells, el_c.basix_element)
    dm_f, pts_f = _build_element_dofmap(coords, cells, el_f.basix_element)

    def _bdry_dofs(pts: np.ndarray) -> np.ndarray | None:
        if not with_bc:
            return None
        mask = np.any((pts < 1e-10) | (pts > 1.0 - 1e-10), axis=1)
        return np.where(mask)[0].astype(np.int32)

    bc_c = _bdry_dofs(pts_c)
    bc_f = _bdry_dofs(pts_f)

    opts = CompileOptions(cache_dir=tmp_path / "cache")
    with (
        MeshGPU(coords, cells, dm_c, bc_dofs=bc_c) as mesh_c,
        MeshGPU(coords, cells, dm_f, bc_dofs=bc_f) as mesh_f,
        PTransferMat(el_c, el_f, mesh_c, mesh_f, compile_options=opts) as transfer,
    ):
        assert transfer.prolong_kernel.stats.local_size_bytes == 0
        assert transfer.restrict_kernel.stats.local_size_bytes == 0

        xc = create_cuda_vec(mesh_c.total_dofs)
        xf = create_cuda_vec(mesh_f.total_dofs)
        yf = create_cuda_vec(mesh_f.total_dofs)
        yc = create_cuda_vec(mesh_c.total_dofs)
        try:
            # Exact polynomial reproduction when with_bc=False: linear poly is exact in P1 and P3
            if not with_bc:
                if dim == 2:
                    poly_c = 1.0 + 2.0 * pts_c[:, 0] - 3.0 * pts_c[:, 1]
                    poly_f = 1.0 + 2.0 * pts_f[:, 0] - 3.0 * pts_f[:, 1]
                else:
                    poly_c = 1.0 + 2.0 * pts_c[:, 0] - 3.0 * pts_c[:, 1] + 4.0 * pts_c[:, 2]
                    poly_f = 1.0 + 2.0 * pts_f[:, 0] - 3.0 * pts_f[:, 1] + 4.0 * pts_f[:, 2]
                xc.setArray(poly_c)
                transfer.mat.mult(xc, yf)
                np.testing.assert_allclose(
                    yf.getArray(readonly=True), poly_f, rtol=1e-13, atol=1e-13
                )

            # Exact discrete adjointness: <P u_c, v_f> == <u_c, P^T v_f>
            rng = np.random.default_rng(100 + dim * 10 + int(with_bc))
            xc.setArray(rng.standard_normal(mesh_c.total_dofs))
            xf.setArray(rng.standard_normal(mesh_f.total_dofs))
            transfer.mat.mult(xc, yf)
            transfer.mat.multTranspose(xf, yc)
            lhs = float(yf.dot(xf))
            rhs = float(xc.dot(yc))
            np.testing.assert_allclose(lhs, rhs, rtol=1e-13, atol=1e-13)
        finally:
            xc.destroy()
            xf.destroy()
            yf.destroy()
            yc.destroy()


def test_gpu_pmultigrid_pcmg_solve_2d_3levels(tmp_path: Path) -> None:
    """3-level GPU p-multigrid (p=1 -> p=2 -> p=4) outperforms flat Jacobi CG on Q4 Poisson."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _unit_square_quads(8, 8)
    mesh_el = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    domain = ufl.Mesh(mesh_el)

    degrees = (1, 2, 4)
    levels: list[tuple[ufl.Form, MeshGPU, object]] = []
    fine_pts: np.ndarray | None = None
    fine_bc: np.ndarray | None = None

    for p in degrees:
        el = basix.ufl.element("Lagrange", "quadrilateral", p, basix.LagrangeVariant.gll_warped)
        dm, pts = _build_element_dofmap(coords, cells, el.basix_element)
        bc_mask = np.any((pts < 1e-10) | (pts > 1.0 - 1e-10), axis=1)
        bc_dofs = np.where(bc_mask)[0].astype(np.int32)
        V = ufl.FunctionSpace(domain, el)
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        mesh_gpu = MeshGPU(coords, cells, dm, bc_dofs=bc_dofs)
        levels.append((a, mesh_gpu, el))
        if p == degrees[-1]:
            fine_pts = pts
            fine_bc = bc_dofs

    assert fine_pts is not None and fine_bc is not None
    opts = CompileOptions(cache_dir=tmp_path / "cache")

    try:
        with PMultigrid(levels, smoother_its=2, compile_options=opts) as pmg:
            # Build exact fine-level RHS b = A_fine * u_exact (homogeneous BCs)
            u_exact_np = np.sin(np.pi * fine_pts[:, 0]) * np.sin(np.pi * fine_pts[:, 1])
            u_exact_np[fine_bc] = 0.0

            u_exact, b = pmg.fine_shell.create_vecs()
            x_pmg = u_exact.duplicate()
            x_jac = u_exact.duplicate()
            try:
                u_exact.setArray(u_exact_np)
                pmg.fine_shell.mat.mult(u_exact, b)

                # Solve with 3-level GPU PCMG
                ksp_pmg = pmg.create_ksp(rtol=1e-10, max_it=100)
                ksp_pmg.solve(b, x_pmg)
                it_pmg = ksp_pmg.getIterationNumber()
                reason_pmg = ksp_pmg.getConvergedReason()
                ksp_pmg.destroy()

                assert reason_pmg > 0, f"PCMG failed to converge (reason={reason_pmg})"
                np.testing.assert_allclose(
                    x_pmg.getArray(readonly=True), u_exact_np, rtol=1e-8, atol=1e-9
                )

                # Compare against flat CG + Jacobi on the exact same fine operator
                ksp_jac = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                ksp_jac.setOperators(pmg.fine_shell.mat)
                ksp_jac.setType(PETSc.KSP.Type.CG)
                ksp_jac.getPC().setType(PETSc.PC.Type.JACOBI)
                ksp_jac.setTolerances(rtol=1e-10, atol=1e-13, max_it=500)
                ksp_jac.solve(b, x_jac)
                it_jac = ksp_jac.getIterationNumber()
                ksp_jac.destroy()

                assert it_pmg < it_jac // 3, (
                    f"Expected 3-level p-multigrid ({it_pmg} iters) to drastically beat "
                    f"flat Jacobi ({it_jac} iters)."
                )
            finally:
                u_exact.destroy()
                b.destroy()
                x_pmg.destroy()
                x_jac.destroy()
    finally:
        for _, m, _ in levels:
            m.close()


def test_gpu_pmultigrid_pcmg_solve_3d_hex(tmp_path: Path) -> None:
    """2-level 3D hex GPU p-multigrid (p=1 -> p=3) beats flat Jacobi CG on Q3 Poisson."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _unit_cube_hexes(4, 4, 4, distort=True)
    mesh_el = basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,))
    domain = ufl.Mesh(mesh_el)

    levels: list[tuple[ufl.Form, MeshGPU, object]] = []
    fine_pts: np.ndarray | None = None
    fine_bc: np.ndarray | None = None

    for p in (1, 3):
        el = basix.ufl.element("Lagrange", "hexahedron", p, basix.LagrangeVariant.gll_warped)
        dm, pts = _build_element_dofmap(coords, cells, el.basix_element)
        bc_mask = np.any((pts < 1e-10) | (pts > 1.0 - 1e-10), axis=1)
        bc_dofs = np.where(bc_mask)[0].astype(np.int32)
        V = ufl.FunctionSpace(domain, el)
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        levels.append((a, MeshGPU(coords, cells, dm, bc_dofs=bc_dofs), el))
        if p == 3:
            fine_pts = pts
            fine_bc = bc_dofs

    assert fine_pts is not None and fine_bc is not None
    opts = CompileOptions(cache_dir=tmp_path / "cache")

    try:
        with PMultigrid(levels, smoother_its=2, compile_options=opts) as pmg:
            u_exact_np = (
                np.sin(np.pi * fine_pts[:, 0])
                * np.sin(np.pi * fine_pts[:, 1])
                * np.sin(np.pi * fine_pts[:, 2])
            )
            u_exact_np[fine_bc] = 0.0

            u_exact, b = pmg.fine_shell.create_vecs()
            x_pmg = u_exact.duplicate()
            x_jac = u_exact.duplicate()
            try:
                u_exact.setArray(u_exact_np)
                pmg.fine_shell.mat.mult(u_exact, b)

                ksp_pmg = pmg.create_ksp(rtol=1e-10, max_it=100)
                ksp_pmg.solve(b, x_pmg)
                it_pmg = ksp_pmg.getIterationNumber()
                reason_pmg = ksp_pmg.getConvergedReason()
                ksp_pmg.destroy()

                assert reason_pmg > 0, f"3D PCMG failed (reason={reason_pmg})"
                np.testing.assert_allclose(
                    x_pmg.getArray(readonly=True), u_exact_np, rtol=1e-8, atol=1e-9
                )

                ksp_jac = PETSc.KSP().create(comm=PETSc.COMM_SELF)
                ksp_jac.setOperators(pmg.fine_shell.mat)
                ksp_jac.setType(PETSc.KSP.Type.CG)
                ksp_jac.getPC().setType(PETSc.PC.Type.JACOBI)
                ksp_jac.setTolerances(rtol=1e-10, atol=1e-13, max_it=500)
                ksp_jac.solve(b, x_jac)
                it_jac = ksp_jac.getIterationNumber()
                ksp_jac.destroy()

                assert it_pmg < it_jac // 2, (
                    f"Expected 3D hex p-multigrid ({it_pmg} iters) to beat flat Jacobi ({it_jac})."
                )
            finally:
                u_exact.destroy()
                b.destroy()
                x_pmg.destroy()
                x_jac.destroy()
    finally:
        for _, m, _ in levels:
            m.close()


def test_gpu_pmultigrid_options_fine_shell_and_block_jacobi(tmp_path: Path) -> None:
    """Verify fine_shell reuse, BlockJacobiPC smoother, W-cycle, FGMRES, and options cleanup."""
    from petsc4py import PETSc  # type: ignore[import-untyped]

    coords, cells = _unit_square_quads(4, 4)
    mesh_el = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    domain = ufl.Mesh(mesh_el)

    levels: list[tuple[ufl.Form, MeshGPU, object]] = []
    fine_bc: np.ndarray | None = None
    for p in (1, 2):
        el = basix.ufl.element(
            "Lagrange", "quadrilateral", p, basix.LagrangeVariant.gll_warped, shape=(2,)
        )
        dm, pts = _build_element_dofmap(coords, cells, el.basix_element)
        sc_bc = np.where(np.any((pts < 1e-10) | (pts > 1.0 - 1e-10), axis=1))[0]
        bc_dofs = np.sort(np.concatenate([2 * sc_bc, 2 * sc_bc + 1])).astype(np.int32)
        V = ufl.FunctionSpace(domain, el)
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        eps_u = ufl.sym(ufl.grad(u))
        eps_v = ufl.sym(ufl.grad(v))
        a = (2.0 * ufl.inner(eps_u, eps_v) + ufl.div(u) * ufl.div(v)) * ufl.dx
        levels.append(
            (
                a,
                MeshGPU(coords, cells, dm, num_dofs=pts.shape[0], block_size=2, bc_dofs=bc_dofs),
                el,
            )
        )
        if p == 2:
            fine_bc = bc_dofs

    assert fine_bc is not None
    opts = CompileOptions(cache_dir=tmp_path / "cache")
    try:
        with (
            MatShell(levels[-1][0], levels[-1][1], compile_options=opts) as shared_fine,
            PMultigrid(
                levels,
                fine_shell=shared_fine,
                smoother_its=2,
                smoother_type="gmres",
                smoother_pc_type="block_jacobi",
                cycle_type="w",
                petsc_options={"pc_mg_smoothup": 2},
                compile_options=opts,
            ) as pmg,
        ):
            assert pmg.fine_shell is shared_fine
            u_exact, b = shared_fine.create_vecs()
            x_sol = u_exact.duplicate()
            try:
                rng = np.random.default_rng(42)
                arr = rng.standard_normal(u_exact.getLocalSize())
                arr[fine_bc] = 0.0
                u_exact.setArray(arr)
                shared_fine.mat.mult(u_exact, b)

                ksp = pmg.create_ksp(ksp_type="fgmres", rtol=1e-10, max_it=100)
                ksp.solve(b, x_sol)
                assert ksp.getConvergedReason() > 0
                applied_keys = list(pmg._applied_option_keys)
                assert applied_keys
                ksp.destroy()
                np.testing.assert_allclose(
                    x_sol.getArray(readonly=True), arr, rtol=1e-8, atol=1e-9
                )
            finally:
                u_exact.destroy()
                b.destroy()
                x_sol.destroy()
        # Options cleaned up (PMultigrid exited while MatShell exited too)
        petsc_opts = PETSc.Options()
        for k in applied_keys:
            assert k not in petsc_opts
    finally:
        for _, m, _ in levels:
            m.close()


# ---------------------------------------------------------------------------
# 3. Distributed MPI MatShell via PETSc VecScatter (2 ranks)
# ---------------------------------------------------------------------------


def test_distributed_mpi_2ranks_matshell_solve(tmp_path: Path) -> None:
    """Real 2-rank MPI GPU MatShell matches serial on mult/multAdd/multT/diag/lift_rhs/CG."""
    mpirun = _find_mpirun()
    if mpirun is None:
        pytest.skip("mpirun not found")

    worker = tmp_path / "mpi_matshell_worker.py"
    worker.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            import sys
            from pathlib import Path

            import basix.ufl
            import numpy as np
            import ufl
            from petsc4py import PETSc

            from cufem import CompileOptions, MeshGPU
            from cufem.petsc import MatShell, resolve_device_id
            from tests.correctness.test_simplex_mvp import _unit_square_quads
            from tests.correctness.test_sum_factorization import _build_element_dofmap


            def main() -> None:
                comm = PETSc.COMM_WORLD
                rank = comm.getRank()
                size = comm.getSize()
                assert size == 2, f"Expected 2 MPI ranks, got {size}"

                nx, ny = 10, 6
                coords, cells = _unit_square_quads(nx, ny)
                el = basix.ufl.element(
                    "Lagrange", "quadrilateral", 2, basix.LagrangeVariant.gll_warped
                )
                dofmap, dof_coords = _build_element_dofmap(coords, cells, el.basix_element)
                n_global_dofs = dof_coords.shape[0]
                bc_mask_global = np.any(
                    (dof_coords < 1e-10) | (dof_coords > 1.0 - 1e-10), axis=1
                )
                bc_global = np.where(bc_mask_global)[0].astype(np.int32)
                g_global = 1.0 + 0.5 * dof_coords[:, 0] - 0.3 * dof_coords[:, 1]

                mesh_el = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
                domain = ufl.Mesh(mesh_el)
                V = ufl.FunctionSpace(domain, el)
                u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
                a = (
                    ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
                    + 0.5 * ufl.inner(u, v) * ufl.dx
                )

                # Partition cells into left half (rank 0) and right half (rank 1)
                cell_cx = coords[cells, 0].mean(axis=1)
                r0_cells = np.where(cell_cx < 0.5)[0]
                r1_cells = np.where(cell_cx >= 0.5)[0]
                my_cells = r0_cells if rank == 0 else r1_cells

                # Split global DOF ownership so BOTH ranks have ghosts on the x=0.5 seam!
                r0_dofs_set = set(dofmap[r0_cells].ravel().tolist())
                r1_dofs_set = set(dofmap[r1_cells].ravel().tolist())
                shared_dofs = sorted(r0_dofs_set & r1_dofs_set)
                r0_only = sorted(r0_dofs_set - r1_dofs_set)
                r1_only = sorted(r1_dofs_set - r0_dofs_set)

                r0_owned_orig = r0_only + shared_dofs[0::2]
                r1_owned_orig = r1_only + shared_dofs[1::2]

                perm_to_petsc = np.empty(n_global_dofs, dtype=np.int64)
                for idx, orig in enumerate(r0_owned_orig):
                    perm_to_petsc[orig] = idx
                offset1 = len(r0_owned_orig)
                for idx, orig in enumerate(r1_owned_orig):
                    perm_to_petsc[orig] = offset1 + idx

                my_owned_orig = r0_owned_orig if rank == 0 else r1_owned_orig
                my_all_orig = sorted(set(dofmap[my_cells].ravel().tolist()))
                my_owned_set = set(my_owned_orig)
                my_ghost_orig = [d for d in my_all_orig if d not in my_owned_set]
                assert len(my_ghost_orig) > 0

                local_orig = my_owned_orig + my_ghost_orig
                orig_to_local = {orig: loc for loc, orig in enumerate(local_orig)}
                local_dofmap = np.vectorize(orig_to_local.__getitem__)(
                    dofmap[my_cells]
                ).astype(np.int32)
                global_dof_indices = perm_to_petsc[local_orig]

                local_bc = np.array(
                    [i for i, orig in enumerate(local_orig) if bc_mask_global[orig]],
                    dtype=np.int32,
                )
                local_g = g_global[local_orig]

                cache_dir = Path(sys.argv[1]) / f"rank{rank}"
                opts = CompileOptions(cache_dir=cache_dir)
                dev_id = resolve_device_id(comm)

                with (
                    MeshGPU(
                        coords,
                        cells[my_cells],
                        local_dofmap,
                        num_dofs=len(local_orig),
                        num_owned_cells=len(my_cells),
                        num_owned_dofs=len(my_owned_orig),
                        global_dof_indices=global_dof_indices,
                        bc_dofs=local_bc,
                        bc_values=local_g,
                        device_id=dev_id,
                    ) as dist_mesh,
                    MatShell(a, dist_mesh, comm=comm, compile_options=opts) as dist_shell,
                ):
                    u_exact_orig = (
                        np.sin(np.pi * dof_coords[:, 0]) * np.sin(np.pi * dof_coords[:, 1])
                    )
                    u_exact_orig[bc_global] = g_global[bc_global]
                    v_add_orig = np.cos(2.0 * np.pi * dof_coords[:, 0]) + 0.25 * dof_coords[:, 1]

                    with MeshGPU(
                        coords,
                        cells,
                        dofmap,
                        bc_dofs=bc_global,
                        bc_values=g_global,
                        device_id=dev_id,
                    ) as serial_mesh:
                        with MatShell(a, serial_mesh, compile_options=opts) as ser_shell:
                            sx, sy = ser_shell.create_vecs()
                            sv, sya = ser_shell.create_vecs()
                            syt, sd = ser_shell.create_vecs()
                            sb = ser_shell.create_vecs()[1]
                            sx.setArray(u_exact_orig)
                            sv.setArray(v_add_orig)
                            ser_shell.mat.mult(sx, sy)
                            ser_shell.mat.multAdd(sx, sv, sya)
                            ser_shell.mat.multTranspose(sx, syt)
                            ser_shell.mat.getDiagonal(sd)
                            sb.set(0.5)
                            ser_shell.lift_rhs(sb)
                            y_ref = sy.getArray(readonly=True).copy()
                            ya_ref = sya.getArray(readonly=True).copy()
                            yt_ref = syt.getArray(readonly=True).copy()
                            d_ref = sd.getArray(readonly=True).copy()
                            b_ref = sb.getArray(readonly=True).copy()
                            for obj in (sx, sy, sv, sya, syt, sd, sb):
                                obj.destroy()

                    dx, dy = dist_shell.create_vecs()
                    dv, dya = dist_shell.create_vecs()
                    dyt, dd = dist_shell.create_vecs()
                    db = dist_shell.create_vecs()[1]
                    dx.setArray(u_exact_orig[my_owned_orig])
                    dv.setArray(v_add_orig[my_owned_orig])
                    dist_shell.mat.mult(dx, dy)
                    dist_shell.mat.multAdd(dx, dv, dya)
                    dist_shell.mat.multTranspose(dx, dyt)
                    dist_shell.mat.getDiagonal(dd)
                    db.set(0.5)
                    dist_shell.lift_rhs(db)

                    np.testing.assert_allclose(
                        dy.getArray(readonly=True), y_ref[my_owned_orig], rtol=1e-12, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        dya.getArray(readonly=True), ya_ref[my_owned_orig], rtol=1e-12, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        dyt.getArray(readonly=True), yt_ref[my_owned_orig], rtol=1e-12, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        dd.getArray(readonly=True), d_ref[my_owned_orig], rtol=1e-12, atol=1e-12
                    )
                    np.testing.assert_allclose(
                        db.getArray(readonly=True), b_ref[my_owned_orig], rtol=1e-12, atol=1e-12
                    )

                    # Full distributed PETSc GPU CG + Jacobi solve: A x_sol = dy
                    x_sol = dx.duplicate()
                    ksp = PETSc.KSP().create(comm=comm)
                    ksp.setOperators(dist_shell.mat)
                    ksp.setType(PETSc.KSP.Type.CG)
                    ksp.getPC().setType(PETSc.PC.Type.JACOBI)
                    ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=300)
                    ksp.solve(dy, x_sol)
                    assert ksp.getConvergedReason() > 0, (
                        f"Rank {rank}: KSP failed with reason {ksp.getConvergedReason()}"
                    )
                    np.testing.assert_allclose(
                        x_sol.getArray(readonly=True),
                        u_exact_orig[my_owned_orig],
                        rtol=1e-9,
                        atol=1e-10,
                    )
                    ksp.destroy()
                    x_sol.destroy()
                    for obj in (dx, dy, dv, dya, dyt, dd, db):
                        obj.destroy()


            if __name__ == "__main__":
                main()
            """
        )
    )

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [mpirun, "-n", "2", sys.executable, str(worker), str(tmp_path / "mpi_cache")],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"2-rank MPI test failed (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
