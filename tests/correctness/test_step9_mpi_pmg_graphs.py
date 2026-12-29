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


def test_cuda_graph_capture_and_replay() -> None:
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

    opts = CompileOptions()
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
def test_p_transfer_exact_polynomial_and_adjoint(dim: int, with_bc: bool) -> None:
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

    opts = CompileOptions()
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


def test_gpu_pmultigrid_pcmg_solve_2d_3levels() -> None:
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
    opts = CompileOptions()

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


def test_gpu_pmultigrid_pcmg_solve_3d_hex() -> None:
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
    opts = CompileOptions()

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


def test_gpu_pmultigrid_options_fine_shell_and_block_jacobi() -> None:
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
    opts = CompileOptions()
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

                opts = CompileOptions()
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


def _unit_interval_cells(n: int) -> tuple[np.ndarray, np.ndarray]:
    coords = np.linspace(0.0, 1.0, n + 1, dtype=np.float64)[:, None]
    cells = np.column_stack([np.arange(n), np.arange(1, n + 1)]).astype(np.int32)
    return coords, cells


def _expand_bc_dofs(scalar_bc: np.ndarray | None, block_size: int) -> np.ndarray | None:
    if scalar_bc is None or block_size == 1:
        return scalar_bc
    offs = np.arange(block_size, dtype=np.int32)[None, :]
    return (scalar_bc[:, None] * block_size + offs).ravel()


@pytest.mark.parametrize(
    ("cell_name", "p_c", "p_f", "block_size", "with_bc"),
    [
        ("interval", 1, 2, 1, False),
        ("interval", 1, 3, 1, True),
        ("quadrilateral", 1, 2, 1, False),
        ("quadrilateral", 1, 3, 1, True),
        ("quadrilateral", 2, 3, 1, False),
        ("quadrilateral", 1, 3, 3, True),
        ("hexahedron", 1, 2, 1, False),
        ("hexahedron", 1, 3, 1, True),
        ("hexahedron", 2, 3, 1, False),
        ("hexahedron", 1, 2, 3, True),
        ("hexahedron", 1, 3, 3, False),
        ("hexahedron", 2, 3, 3, True),
        ("triangle", 1, 2, 1, True),
        ("tetrahedron", 1, 2, 1, True),
    ],
)
def test_p_transfer_sumfact_all_dims_and_vector(
    cell_name: str, p_c: int, p_f: int, block_size: int, with_bc: bool
) -> None:
    """Verify exact polynomial repro, adjointness, and 0 B spills across dims/orders/bs."""
    from tests.correctness.test_simplex_mvp import _unit_cube_tets, _unit_square_triangles

    if cell_name == "interval":
        coords, cells = _unit_interval_cells(6)
    elif cell_name == "quadrilateral":
        coords, cells = _unit_square_quads(4, 3)
    elif cell_name == "hexahedron":
        coords, cells = _unit_cube_hexes(2, 2, 2, distort=True)
    elif cell_name == "triangle":
        coords, cells = _unit_square_triangles(3, 3)
    else:
        coords, cells = _unit_cube_tets(2, 2, 2)

    from cufem.cufc.frontend.basix_tables import extract_basix_element

    variant = (
        basix.LagrangeVariant.gll_warped
        if cell_name in ("quadrilateral", "hexahedron")
        else basix.LagrangeVariant.equispaced
    )
    shape = (block_size,) if block_size > 1 else ()
    el_c = basix.ufl.element("Lagrange", cell_name, p_c, variant, shape=shape)
    el_f = basix.ufl.element("Lagrange", cell_name, p_f, variant, shape=shape)
    be_c, _, _ = extract_basix_element(el_c)
    be_f, _, _ = extract_basix_element(el_f)
    dm_c, pts_c = _build_element_dofmap(coords, cells, be_c)
    dm_f, pts_f = _build_element_dofmap(coords, cells, be_f)

    def _bdry(pts: np.ndarray) -> np.ndarray | None:
        if not with_bc:
            return None
        mask = np.any((pts < 1e-10) | (pts > 1.0 - 1e-10), axis=1)
        return _expand_bc_dofs(np.where(mask)[0].astype(np.int32), block_size)

    opts = CompileOptions()
    with (
        MeshGPU(coords, cells, dm_c, block_size=block_size, bc_dofs=_bdry(pts_c)) as mesh_c,
        MeshGPU(coords, cells, dm_f, block_size=block_size, bc_dofs=_bdry(pts_f)) as mesh_f,
        PTransferMat(el_c, el_f, mesh_c, mesh_f, compile_options=opts) as transfer,
    ):
        assert transfer.prolong_kernel.stats.local_size_bytes == 0
        assert transfer.restrict_kernel.stats.local_size_bytes == 0

        xc = create_cuda_vec(mesh_c.total_dofs)
        xf = create_cuda_vec(mesh_f.total_dofs)
        yf = create_cuda_vec(mesh_f.total_dofs)
        yc = create_cuda_vec(mesh_c.total_dofs)
        try:
            if not with_bc:
                dim = coords.shape[1]
                weights = np.array([2.0, -3.0, 4.0][:dim], dtype=np.float64)
                pc_vals = np.empty((pts_c.shape[0], block_size), dtype=np.float64)
                pf_vals = np.empty((pts_f.shape[0], block_size), dtype=np.float64)
                for comp in range(block_size):
                    pc_vals[:, comp] = (1.0 + comp * 0.5) + pts_c @ (weights * (1.0 + 0.25 * comp))
                    pf_vals[:, comp] = (1.0 + comp * 0.5) + pts_f @ (weights * (1.0 + 0.25 * comp))
                xc.setArray(pc_vals.ravel())
                transfer.mat.mult(xc, yf)
                np.testing.assert_allclose(
                    yf.getArray(readonly=True), pf_vals.ravel(), rtol=1e-12, atol=1e-12
                )

            rng = np.random.default_rng(700 + p_c * 13 + p_f * 7 + block_size + int(with_bc))
            xc.setArray(rng.standard_normal(mesh_c.total_dofs))
            xf.setArray(rng.standard_normal(mesh_f.total_dofs))
            transfer.mat.mult(xc, yf)
            transfer.mat.multTranspose(xf, yc)
            lhs = float(yf.dot(xf))
            rhs = float(xc.dot(yc))
            np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12)
        finally:
            xc.destroy()
            xf.destroy()
            yf.destroy()
            yc.destroy()


@pytest.mark.parametrize(
    ("cell_name", "p_c", "p_f", "block_size"),
    [
        ("interval", 1, 2, 1),
        ("quadrilateral", 1, 3, 1),
        ("quadrilateral", 1, 3, 3),
        ("hexahedron", 1, 2, 1),
        ("hexahedron", 1, 3, 1),
        ("hexahedron", 2, 3, 1),
        ("hexahedron", 1, 3, 3),
        ("hexahedron", 2, 3, 3),
        ("triangle", 1, 2, 1),
    ],
)
def test_p_transfer_float32_adjoint_and_zero_spills(
    cell_name: str, p_c: int, p_f: int, block_size: int
) -> None:
    """Verify float32 P/R kernels compile with 0 B spills and preserve adjointness."""
    import basix

    from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel
    from cufem.cufc.optimize.strategy import DofmapLayout
    from cufem.petsc.pmultigrid import _extract_tp_transfer_1d, _generate_p_transfer_source
    from tests.correctness.test_simplex_mvp import _unit_square_triangles

    if cell_name == "interval":
        coords, cells = _unit_interval_cells(6)
    elif cell_name == "quadrilateral":
        coords, cells = _unit_square_quads(4, 3)
    elif cell_name == "hexahedron":
        coords, cells = _unit_cube_hexes(2, 2, 2, distort=True)
    else:
        coords, cells = _unit_square_triangles(3, 3)

    variant = (
        basix.LagrangeVariant.gll_warped
        if cell_name in ("quadrilateral", "hexahedron")
        else basix.LagrangeVariant.equispaced
    )
    be_c = basix.ufl.element("Lagrange", cell_name, p_c, variant).basix_element
    be_f = basix.ufl.element("Lagrange", cell_name, p_f, variant).basix_element
    dm_c, pts_c = _build_element_dofmap(coords, cells, be_c)
    dm_f, pts_f = _build_element_dofmap(coords, cells, be_f)
    interp = np.asarray(basix.compute_interpolation_operator(be_c, be_f), dtype=np.float64)
    tp_data = _extract_tp_transfer_1d(be_c, be_f, interp)
    tag = f"f32_p{p_c}_to_p{p_f}_{cell_name}_bs{block_size}"
    src, block_threads, cpb = _generate_p_transfer_source(
        interp, block_size, "float32", tag, tp_data=tp_data
    )

    opts = CompileOptions()
    k_p = compile_cuda_kernel(
        src, f"cufc_p_prolong_{tag}", options=opts, block_size=block_threads, warn_on_spills=True
    )
    k_r = compile_cuda_kernel(
        src, f"cufc_p_restrict_{tag}", options=opts, block_size=block_threads, warn_on_spills=True
    )
    assert k_p.stats.local_size_bytes == 0
    assert k_r.stats.local_size_bytes == 0

    counts = np.bincount(dm_f.ravel(), minlength=pts_f.shape[0]).astype(np.float64)
    inv_mult = np.where(counts > 0, 1.0 / counts, 0.0).astype(np.float32)

    with (
        MeshGPU(coords, cells, dm_c, block_size=block_size, scalar_type="float32") as mesh_c,
        MeshGPU(coords, cells, dm_f, block_size=block_size, scalar_type="float32") as mesh_f,
    ):
        d_inv = to_device(inv_mult, device=mesh_f.device, stream=mesh_f.stream)
        rng = np.random.default_rng(900 + p_c * 17 + p_f * 5 + block_size)
        xc_host = rng.standard_normal(mesh_c.total_dofs).astype(np.float32)
        xf_host = rng.standard_normal(mesh_f.total_dofs).astype(np.float32)
        dim = coords.shape[1]
        weights = np.array([2.0, -3.0, 4.0][:dim], dtype=np.float64)
        pc_vals = np.empty((pts_c.shape[0], block_size), dtype=np.float32)
        pf_vals = np.empty((pts_f.shape[0], block_size), dtype=np.float32)
        for comp in range(block_size):
            pc_vals[:, comp] = (
                (1.0 + comp * 0.5) + pts_c @ (weights * (1.0 + 0.25 * comp))
            ).astype(np.float32)
            pf_vals[:, comp] = (
                (1.0 + comp * 0.5) + pts_f @ (weights * (1.0 + 0.25 * comp))
            ).astype(np.float32)

        d_xc = to_device(pc_vals.ravel(), device=mesh_f.device, stream=mesh_f.stream)
        d_xf = to_device(xf_host, device=mesh_f.device, stream=mesh_f.stream)
        d_yf = to_device(
            np.zeros(mesh_f.total_dofs, dtype=np.float32),
            device=mesh_f.device,
            stream=mesh_f.stream,
        )
        d_yc = to_device(
            np.zeros(mesh_c.total_dofs, dtype=np.float32),
            device=mesh_f.device,
            stream=mesh_f.stream,
        )
        try:
            n_cells = mesh_f.num_cells
            grid = (n_cells + cpb - 1) // cpb
            k_p.launch(
                mesh_f.stream,
                grid,
                block_threads,
                np.int32(n_cells),
                mesh_c.get_test_dofmap(DofmapLayout.SOA),
                mesh_f.get_test_dofmap(DofmapLayout.SOA),
                d_inv,
                np.uint64(0),
                np.uint64(0),
                d_xc,
                d_yf,
            )
            yf_poly = from_device(d_yf, (mesh_f.total_dofs,), np.float32, stream=mesh_f.stream)
            np.testing.assert_allclose(yf_poly, pf_vals.ravel(), rtol=1e-5, atol=1e-5)

            d_xc.close()
            d_xc = to_device(xc_host, device=mesh_f.device, stream=mesh_f.stream)
            d_yf.fill(0, stream=mesh_f.stream)
            d_yc.fill(0, stream=mesh_f.stream)
            k_p.launch(
                mesh_f.stream,
                grid,
                block_threads,
                np.int32(n_cells),
                mesh_c.get_test_dofmap(DofmapLayout.SOA),
                mesh_f.get_test_dofmap(DofmapLayout.SOA),
                d_inv,
                np.uint64(0),
                np.uint64(0),
                d_xc,
                d_yf,
            )
            k_r.launch(
                mesh_f.stream,
                grid,
                block_threads,
                np.int32(n_cells),
                mesh_c.get_test_dofmap(DofmapLayout.SOA),
                mesh_f.get_test_dofmap(DofmapLayout.SOA),
                d_inv,
                np.uint64(0),
                np.uint64(0),
                d_xf,
                d_yc,
            )
            mesh_f.stream.sync()
            yf_np = from_device(d_yf, (mesh_f.total_dofs,), np.float32, stream=mesh_f.stream)
            yc_np = from_device(d_yc, (mesh_c.total_dofs,), np.float32, stream=mesh_f.stream)
            lhs = float(np.dot(yf_np.astype(np.float64), xf_host.astype(np.float64)))
            rhs = float(np.dot(xc_host.astype(np.float64), yc_np.astype(np.float64)))
            np.testing.assert_allclose(lhs, rhs, rtol=1e-5, atol=1e-5)
        finally:
            d_inv.close()
            d_xc.close()
            d_xf.close()
            d_yf.close()
            d_yc.close()


def test_mpi_p_transfer_empty_cell_rank_and_vector(tmp_path: Path) -> None:
    """2-rank MPI PTransferMat test: balanced Q1->Q3 vector hex + degenerate 0-cell rank."""
    mpirun = _find_mpirun()
    if mpirun is None:
        pytest.skip("mpirun not found")

    worker = tmp_path / "mpi_p_transfer_worker.py"
    worker.write_text(
        textwrap.dedent(
            """
            from __future__ import annotations

            import basix
            import basix.ufl
            import numpy as np
            from petsc4py import PETSc

            from cufem import CompileOptions, MeshGPU
            from cufem.petsc import PTransferMat
            from cufem.petsc.vec_interop import resolve_device_id
            from tests.correctness.test_sum_factorization import (
                _build_element_dofmap,
                _unit_cube_hexes,
            )


            def _partition_level(
                coords: np.ndarray,
                cells: np.ndarray,
                dofmap: np.ndarray,
                pts: np.ndarray,
                r0_cells: np.ndarray,
                r1_cells: np.ndarray,
                rank: int,
                block_size: int,
                dev_id: int,
            ) -> tuple[MeshGPU, np.ndarray]:
                n_global = pts.shape[0]
                my_cells = r0_cells if rank == 0 else r1_cells
                r0_set = set(dofmap[r0_cells].ravel().tolist()) if len(r0_cells) else set()
                r1_set = set(dofmap[r1_cells].ravel().tolist()) if len(r1_cells) else set()
                shared = sorted(r0_set & r1_set)
                r0_only = sorted(r0_set - r1_set)
                r1_only = sorted(r1_set - r0_set)
                r0_owned = r0_only + shared[0::2]
                r1_owned = r1_only + shared[1::2]

                perm = np.empty(n_global, dtype=np.int64)
                for i, g in enumerate(r0_owned):
                    perm[g] = i
                off = len(r0_owned)
                for i, g in enumerate(r1_owned):
                    perm[g] = off + i

                my_owned = r0_owned if rank == 0 else r1_owned
                my_all = (
                    sorted(set(dofmap[my_cells].ravel().tolist())) if len(my_cells) else []
                )
                owned_set = set(my_owned)
                my_ghost = [d for d in my_all if d not in owned_set]
                local_orig = my_owned + my_ghost
                orig_to_loc = {o: i for i, o in enumerate(local_orig)}
                if len(my_cells) > 0:
                    local_dm = np.array(
                        [[orig_to_loc[int(v)] for v in row] for row in dofmap[my_cells]],
                        dtype=np.int32,
                    )
                else:
                    local_dm = np.empty((0, dofmap.shape[1]), dtype=np.int32)
                g_idx = (
                    perm[local_orig] if local_orig else np.empty(0, dtype=np.int64)
                )
                bdry_global = np.any((pts < 1e-10) | (pts > 1.0 - 1e-10), axis=1)
                bc_scalar = np.array(
                    [i for i, o in enumerate(local_orig) if bdry_global[o]], dtype=np.int32
                )
                bc_dofs = (
                    (bc_scalar[:, None] * block_size + np.arange(block_size, dtype=np.int32))
                    .ravel()
                    if bc_scalar.size > 0
                    else None
                )
                my_cell_arr = (
                    cells[my_cells]
                    if len(my_cells) > 0
                    else np.empty((0, cells.shape[1]), np.int32)
                )
                m = MeshGPU(
                    coords,
                    my_cell_arr,
                    local_dm,
                    block_size=block_size,
                    num_dofs=len(local_orig),
                    num_owned_cells=len(my_cells),
                    num_owned_dofs=len(my_owned),
                    global_dof_indices=g_idx,
                    bc_dofs=bc_dofs,
                    device_id=dev_id,
                )
                return m, np.array(my_owned, dtype=np.int32)


            def main() -> None:
                comm = PETSc.COMM_WORLD
                rank = comm.getRank()
                assert comm.getSize() == 2
                dev_id = resolve_device_id(comm)
                opts = CompileOptions()

                coords, cells = _unit_cube_hexes(4, 2, 2, distort=True)
                bs = 3
                el_c = basix.ufl.element(
                    "Lagrange", "hexahedron", 1, basix.LagrangeVariant.gll_warped, shape=(bs,)
                )
                el_f = basix.ufl.element(
                    "Lagrange", "hexahedron", 3, basix.LagrangeVariant.gll_warped, shape=(bs,)
                )
                dm_c, pts_c = _build_element_dofmap(
                    coords, cells, el_c.sub_elements[0].basix_element
                )
                dm_f, pts_f = _build_element_dofmap(
                    coords, cells, el_f.sub_elements[0].basix_element
                )
                cx = coords[cells, 0].mean(axis=1)
                splits = [
                    ("balanced", np.where(cx < 0.5)[0], np.where(cx >= 0.5)[0]),
                    ("empty_r1", np.arange(len(cells)), np.empty(0, dtype=np.int64)),
                ]
                for label, r0_cells, r1_cells in splits:
                    mesh_c, own_c = _partition_level(
                        coords, cells, dm_c, pts_c, r0_cells, r1_cells, rank, bs, dev_id
                    )
                    mesh_f, own_f = _partition_level(
                        coords, cells, dm_f, pts_f, r0_cells, r1_cells, rank, bs, dev_id
                    )
                    with (
                        mesh_c,
                        mesh_f,
                        PTransferMat(el_c, el_f, mesh_c, mesh_f, comm=comm, compile_options=opts)
                        as transfer,
                    ):
                        assert transfer.prolong_kernel.stats.local_size_bytes == 0
                        assert transfer.restrict_kernel.stats.local_size_bytes == 0
                        xc = transfer.mat.createVecRight()
                        xf = transfer.mat.createVecLeft()
                        yf = transfer.mat.createVecLeft()
                        yc = transfer.mat.createVecRight()
                        try:
                            rng = np.random.default_rng(1234 if label == "balanced" else 5678)
                            xc_full = rng.standard_normal((pts_c.shape[0], bs))
                            xf_full = rng.standard_normal((pts_f.shape[0], bs))
                            xc.setArray(xc_full[own_c].ravel() if len(own_c) else np.empty(0))
                            xf.setArray(xf_full[own_f].ravel() if len(own_f) else np.empty(0))
                            transfer.mat.mult(xc, yf)
                            transfer.mat.multTranspose(xf, yc)
                            lhs = float(yf.dot(xf))
                            rhs = float(xc.dot(yc))
                            np.testing.assert_allclose(lhs, rhs, rtol=1e-12, atol=1e-12)
                        finally:
                            xc.destroy()
                            xf.destroy()
                            yf.destroy()
                            yc.destroy()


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
        [mpirun, "-n", "2", sys.executable, str(worker)],
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, (
        f"2-rank MPI PTransferMat test failed (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
