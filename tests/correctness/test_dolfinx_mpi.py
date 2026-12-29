"""Live 2-rank MPI equivalence tests for cufem.dolfinx and unified cufem.petsc solvers.

Skipped automatically when ``dolfinx`` or ``mpirun`` is unavailable; executes real
``mpirun -n 2`` subprocesses inheriting the active environment.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("mpi4py.MPI")
pytest.importorskip("petsc4py.PETSc")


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


def _run_mpi_worker(tmp_path: Path, name: str, script: str) -> None:
    mpirun = _find_mpirun()
    if mpirun is None:
        pytest.skip("mpirun not found")

    worker = tmp_path / f"{name}.py"
    worker.write_text(textwrap.dedent(script))

    env = os.environ.copy()
    env["PYTHONPATH"] = str(Path.cwd()) + (
        os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else ""
    )
    proc = subprocess.run(
        [mpirun, "-n", "2", sys.executable, str(worker), str(tmp_path / f"{name}_cache")],
        capture_output=True,
        text=True,
        env=env,
        timeout=180,
        check=False,
    )
    assert proc.returncode == 0, (
        f"2-rank MPI DOLFINx test {name!r} failed (rc={proc.returncode}).\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_mpi_linear_problem_and_updates(tmp_path: Path) -> None:
    """2-rank LinearProblem with MeshTags, DG0 coeff, localized x=0 BC, updates & warm_start."""
    _run_mpi_worker(
        tmp_path,
        "mpi_linear",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, la, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        msh = mesh.create_unit_square(comm, 12, 8, mesh.CellType.quadrilateral)
        tdim = msh.topology.dim
        fdim = tdim - 1
        msh.topology.create_connectivity(fdim, tdim)

        V = fem.functionspace(msh, ("Lagrange", 2))
        W0 = fem.functionspace(msh, ("DG", 0))
        n_owned = int(V.dofmap.index_map.size_local)

        n_owned_cells = int(msh.topology.index_map(tdim).size_local)
        all_cells = np.arange(n_owned_cells, dtype=np.int32)
        left_cells = mesh.locate_entities(msh, tdim, lambda x: x[0] <= 0.5 + 1e-12)
        left_cells = left_cells[left_cells < n_owned_cells]
        c_vals = np.full(all_cells.size, 2, dtype=np.int32)
        c_vals[left_cells] = 1
        cell_tags = mesh.meshtags(msh, tdim, all_cells, c_vals)

        robin_f = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 0.0))
        neum_f = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 1.0))
        f_idx = np.concatenate([robin_f, neum_f]).astype(np.int32)
        f_val = np.concatenate(
            [
                np.full(robin_f.size, 10, dtype=np.int32),
                np.full(neum_f.size, 20, dtype=np.int32),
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

        # Localized BC on x=0 only: guarantees at least one rank may have 0 local BC DOFs
        dir_f = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0.0))
        dir_dofs = fem.locate_dofs_topological(V, fdim, dir_f)
        has_zero_bc_rank = comm.allreduce(int(dir_dofs.size == 0), op=MPI.MAX)
        assert has_zero_bc_rank in (0, 1)

        u_D = fem.Function(V)
        u_D.interpolate(lambda x: 1.0 - 0.3 * x[1] ** 2)
        bcs = [fem.dirichletbc(u_D, dir_dofs)]

        u_gpu = fem.Function(V)
        with cdx.LinearProblem(
            a,
            L,
            bcs=bcs,
            u=u_gpu,
            petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-12},
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            from cufem.cufc.jit.introspection import _import_cuda_core
            from cufem.petsc import cuda_pointer_device_id

            dev_id = prob.mesh_gpu.device_id
            assert cuda_pointer_device_id(int(prob.mesh_gpu.d_coords.handle)) == dev_id
            assert prob.shell._row_halo is not None
            for vec_obj in (prob.x_vec, prob.b_vec, prob.shell._row_halo.x_local):
                vh = vec_obj.getCUDAHandle("r")
                try:
                    assert cuda_pointer_device_id(int(vh)) == dev_id
                finally:
                    vec_obj.restoreCUDAHandle(vh, "r")
            num_gpus = int(_import_cuda_core().system.get_num_devices())
            if num_gpus >= 2:
                all_devs = comm.allgather(dev_id)
                assert len(set(all_devs)) == min(comm.size, num_gpus), (
                    f"Expected distinct GPUs: {all_devs}"
                )
            n_shell_bufs = len(prob.shell._owned_buffers)
            for step in range(3):
                if step == 1:
                    alpha.value = 2.2
                    beta.value = np.array([-0.15, 0.25], dtype=np.float64)
                    kappa.interpolate(lambda x: 1.4 + 0.6 * x[1])
                    u_D.interpolate(lambda x: 0.7 + 0.2 * x[1])
                    prob.update_constants()
                    prob.update_coefficients()
                    prob.update_bcs()
                elif step == 2:
                    alpha.value = 2.21
                    prob.update_constants()

                prob.solve(warm_start=(step == 2))
                its = int(prob.ksp.getIterationNumber())
                assert prob.ksp.getConvergedReason() > 0
                assert len(prob.shell._owned_buffers) == n_shell_bufs

                ref_prob = fem_petsc.LinearProblem(
                    a,
                    L,
                    bcs=bcs,
                    petsc_options={
                        "ksp_type": "gmres",
                        "pc_type": "jacobi",
                        "ksp_rtol": 1e-13,
                        "ksp_atol": 1e-14,
                    },
                    petsc_options_prefix=f"ref_mpi_lin_{step}_",
                )
                u_ref = ref_prob.solve()
                diff = u_gpu.x.array[:n_owned] - u_ref.x.array[:n_owned]
                ref_own = u_ref.x.array[:n_owned]
                rel_err = np.sqrt(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM)) / max(
                    np.sqrt(comm.allreduce(float(np.dot(ref_own, ref_own)), op=MPI.SUM)), 1e-30
                )
                assert rel_err < 1e-9, f"Step {step} rel_err={rel_err:.3e}"

                if step == 2:
                    warm_its = its
                    prob.solve(warm_start=False)
                    cold_its = int(prob.ksp.getIterationNumber())
                    assert warm_its < cold_its

        # Verify assemble_scalar and assemble_vector (both zero_bc_dofs modes)
        J = (ufl.inner(ufl.grad(u_gpu), ufl.grad(u_gpu)) + u_gpu * u_gpu) * dx(1) + u_gpu * ds(10)
        j_gpu = cdx.assemble_scalar(J, compile_options=opts, warn_on_spills=False)
        j_ref = comm.allreduce(float(fem.assemble_scalar(fem.form(J))), op=MPI.SUM)
        assert abs(j_gpu - j_ref) / max(abs(j_ref), 1.0) < 1e-11

        with cdx.mesh_from_dolfinx(V, bcs=bcs, facet_tags=facet_tags) as mg:
            b_raw = cdx.assemble_vector(
                L, mesh_gpu=mg, zero_bc_dofs=False, compile_options=opts, warn_on_spills=False
            )
            b_z = cdx.assemble_vector(
                L, mesh_gpu=mg, zero_bc_dofs=True, compile_options=opts, warn_on_spills=False
            )
            b_ref = fem.assemble_vector(fem.form(L))
            b_ref.scatter_reverse(la.InsertMode.add)
            np.testing.assert_allclose(
                b_raw.getArray(readonly=True), b_ref.array[:n_owned], rtol=1e-12, atol=1e-12
            )
            owned_bc = dir_dofs[dir_dofs < n_owned]
            expected_z = b_ref.array[:n_owned].copy()
            expected_z[owned_bc] = 0.0
            np.testing.assert_allclose(
                b_z.getArray(readonly=True), expected_z, rtol=1e-12, atol=1e-12
            )
            b_raw.destroy()
            b_z.destroy()

        # Verify GPU-native vec_stride_minmax across 2 MPI ranks
        from cufem.petsc import create_cuda_vec, vec_stride_minmax

        n_mm_nodes = 137 + comm.rank * 53
        mm_bs = 4
        mm_vec = create_cuda_vec(n_mm_nodes * mm_bs, comm=comm, block_size=mm_bs)
        rng = np.random.default_rng(100 + comm.rank)
        mm_arr = rng.standard_normal((n_mm_nodes, mm_bs)) + (comm.rank * 10.0)
        mm_vec.setArray(mm_arr.ravel())
        mm_vec.norm()
        mm_mins, mm_maxs = vec_stride_minmax(mm_vec, block_size=mm_bs)
        exp_mins = np.array([mm_vec.strideMin(c)[1] for c in range(mm_bs)], dtype=np.float64)
        exp_maxs = np.array([mm_vec.strideMax(c)[1] for c in range(mm_bs)], dtype=np.float64)
        np.testing.assert_array_equal(mm_mins, exp_mins)
        np.testing.assert_array_equal(mm_maxs, exp_maxs)
        mm_vec.destroy()
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_mpi_dg_sipg_shared_facet_and_guard(tmp_path: Path) -> None:
    """2-rank DG1 SIPG (dx+dS+ds) matches DOLFINx under shared_facet; GhostMode.none raises."""
    _run_mpi_worker(
        tmp_path,
        "mpi_dg_sipg",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, la, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        def _build_sipg(msh):
            Vdg = fem.functionspace(msh, ("DG", 1))
            ud, vd = ufl.TrialFunction(Vdg), ufl.TestFunction(Vdg)
            n = ufl.FacetNormal(msh)
            h = ufl.CellDiameter(msh)
            h_avg = 0.5 * (h("+") + h("-"))
            a = (
                ufl.inner(ufl.grad(ud), ufl.grad(vd)) * ufl.dx
                - ufl.inner(ufl.avg(ufl.grad(ud)), ufl.jump(vd, n)) * ufl.dS
                - ufl.inner(ufl.jump(ud, n), ufl.avg(ufl.grad(vd))) * ufl.dS
                + (10.0 / h_avg) * ufl.dot(ufl.jump(ud, n), ufl.jump(vd, n)) * ufl.dS
                - ufl.inner(ufl.grad(ud), vd * n) * ufl.ds
                - ufl.inner(ud * n, ufl.grad(vd)) * ufl.ds
                + (10.0 / h) * ud * vd * ufl.ds
            )
            L = 1.0 * vd * ufl.dx
            return Vdg, a, L

        # GhostMode.none must raise ValueError for dS under multi-rank MPI
        msh_none = mesh.create_unit_square(
            comm, 6, 6, mesh.CellType.triangle, ghost_mode=mesh.GhostMode.none
        )
        _, a_none, L_none = _build_sipg(msh_none)
        raised = False
        try:
            with cdx.LinearProblem(a_none, L_none, compile_options=opts, warn_on_spills=False):
                pass
        except ValueError as exc:
            assert "GhostMode.shared_facet" in str(exc)
            raised = True
        assert raised, "Expected ValueError for dS with GhostMode.none under MPI"

        # GhostMode.shared_facet must match DOLFINx reference exactly
        msh = mesh.create_unit_square(
            comm, 6, 6, mesh.CellType.triangle, ghost_mode=mesh.GhostMode.shared_facet
        )
        Vdg, a_dg, L_dg = _build_sipg(msh)
        n_owned = int(Vdg.dofmap.index_map.size_local)

        u_ref = fem_petsc.LinearProblem(
            a_dg,
            L_dg,
            petsc_options={
                "ksp_type": "cg",
                "pc_type": "jacobi",
                "ksp_rtol": 1e-13,
                "ksp_atol": 1e-14,
            },
            petsc_options_prefix="ref_mpi_dg_",
        ).solve()

        u_gpu = fem.Function(Vdg)
        with cdx.LinearProblem(
            a_dg,
            L_dg,
            u=u_gpu,
            petsc_options={"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-12},
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            prob.solve()
            assert prob.ksp.getConvergedReason() > 0

        diff = u_gpu.x.array[:n_owned] - u_ref.x.array[:n_owned]
        ref_own = u_ref.x.array[:n_owned]
        rel_err = np.sqrt(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM)) / max(
            np.sqrt(comm.allreduce(float(np.dot(ref_own, ref_own)), op=MPI.SUM)), 1e-30
        )
        assert rel_err < 1e-9, f"DG SIPG MPI rel_err={rel_err:.3e}"
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_mpi_nonlinear_problem(tmp_path: Path) -> None:
    """2-rank NonlinearProblem continuation (RHS-only constant) + vector BlockJacobiPC."""
    _run_mpi_worker(
        tmp_path,
        "mpi_nonlinear",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, la, mesh
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        msh = mesh.create_unit_square(comm, 8, 8, mesh.CellType.quadrilateral)
        msh.topology.create_connectivity(1, 2)
        bdry = mesh.locate_entities_boundary(
            msh,
            1,
            lambda x: np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0),
        )

        # Part A: Scalar nonlinear continuation with RHS-only constant
        V = fem.functionspace(msh, ("Lagrange", 1))
        n_owned = int(V.dofmap.index_map.size_local)
        bc_dofs = fem.locate_dofs_topological(V, 1, bdry)
        u = fem.Function(V)
        v = ufl.TestFunction(V)
        alpha = fem.Constant(msh, 1.0)
        lam = fem.Constant(msh, 2.0)  # RHS-only constant dropped by ufl.derivative(F, u)
        f_src = fem.Function(V)
        f_src.interpolate(lambda x: 1.0 + 0.5 * x[0] * x[1])
        g_bc = fem.Function(V)
        g_bc.interpolate(lambda x: 0.3 * x[0] + 0.2 * x[1])
        bcs = [fem.dirichletbc(g_bc, bc_dofs)]

        F = (
            (1.0 + alpha * u * u) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
            - lam * f_src * v * ufl.dx
        )
        with cdx.NonlinearProblem(
            F,
            u,
            bcs=bcs,
            petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            for step, (a_val, l_val, s_f, s_g) in enumerate(
                [(1.0, 2.0, 1.0, 1.0), (2.5, 0.7, 1.5, -0.4)]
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

                r_ref = fem.assemble_vector(fem.form(F))
                r_ref.scatter_reverse(la.InsertMode.add)
                r_arr = np.asarray(r_ref.array[:n_owned], dtype=np.float64).copy()
                owned_bc = bc_dofs[bc_dofs < n_owned]
                r_arr[owned_bc] = 0.0
                r_norm = np.sqrt(comm.allreduce(float(np.dot(r_arr, r_arr)), op=MPI.SUM))
                assert r_norm < 1e-10, f"Step {step} residual norm={r_norm:.3e}"
                np.testing.assert_allclose(
                    u.x.array[owned_bc], g_bc.x.array[owned_bc], atol=1e-12
                )

        # Part B: 2D vector NonlinearProblem with distributed BlockJacobiPC
        Vv = fem.functionspace(msh, ("Lagrange", 1, (2,)))
        n_owned_v = int(Vv.dofmap.index_map.size_local)
        bc_v = fem.locate_dofs_topological(Vv, 1, bdry)
        uv = fem.Function(Vv)
        vv = ufl.TestFunction(Vv)
        bcs_v = [fem.dirichletbc(np.array([0.0, 0.0], dtype=np.float64), bc_v, Vv)]
        Fv = (
            ufl.inner(ufl.grad(uv), ufl.grad(vv)) * ufl.dx
            + 0.5 * ufl.inner(uv, uv) * ufl.inner(uv, vv) * ufl.dx
            - 1.5 * ufl.inner(ufl.as_vector([1.0, -0.5]), vv) * ufl.dx
        )
        with cdx.NonlinearProblem(
            Fv,
            uv,
            bcs=bcs_v,
            petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
            compile_options=opts,
            warn_on_spills=False,
        ) as prob_v:
            prob_v.attach_block_jacobi()
            prob_v.solve()
            assert prob_v.snes.getConvergedReason() > 0

            rv = fem.assemble_vector(fem.form(Fv))
            rv.scatter_reverse(la.InsertMode.add)
            rv_arr = np.asarray(rv.array[: 2 * n_owned_v], dtype=np.float64).reshape(-1, 2).copy()
            owned_bcv = bc_v[bc_v < n_owned_v]
            rv_arr[owned_bcv] = 0.0
            rv_norm = np.sqrt(comm.allreduce(float(np.sum(rv_arr * rv_arr)), op=MPI.SUM))
            assert rv_norm < 1e-10, f"Vector SNES residual norm={rv_norm:.3e}"
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_mpi_ts_pmultigrid_and_stokes(tmp_path: Path) -> None:
    """2-rank TS (BDF2 + GPU bc_updater), 3D p_multigrid, and 2D Stokes block_mat_shell."""
    _run_mpi_worker(
        tmp_path,
        "mpi_ts_pmg_stokes",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import basix.ufl
        import numpy as np
        import ufl
        from dolfinx import fem, la, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI
        from petsc4py import PETSc

        import cufem.dolfinx as cdx
        from cufem import CompileOptions
        from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel, to_device

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        # Part A: Transient BDF2 with 100% GPU bc_updater (exact u = t + x + 2y)
        msh = mesh.create_unit_square(comm, 6, 6, mesh.CellType.quadrilateral)
        msh.topology.create_connectivity(1, 2)
        V = fem.functionspace(msh, ("Lagrange", 1))
        n_owned = int(V.dofmap.index_map.size_local)
        bdry = mesh.locate_entities_boundary(
            msh,
            1,
            lambda x: np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0),
        )
        bc_dofs = fem.locate_dofs_topological(V, 1, bdry)
        u_t = fem.Function(V)
        udot_t = fem.Function(V)
        v = ufl.TestFunction(V)
        t_c = fem.Constant(msh, 0.0)
        nu_c = fem.Constant(msh, 0.5)
        F_ts = (udot_t * v + nu_c * ufl.inner(ufl.grad(u_t), ufl.grad(v)) - 1.0 * v) * ufl.dx
        u_t.interpolate(lambda x: x[0] + 2.0 * x[1])
        bcs_t0 = [fem.dirichletbc(u_t, bc_dofs)]

        bc_src = (
            'extern "C" __global__ void test_mpi_time_bc('
            "int n, double t, const double* __restrict__ base, double* __restrict__ g) {"
            "int i = blockIdx.x * blockDim.x + threadIdx.x; "
            "if (i < n) g[i] = t + base[i]; }"
        )
        ker = compile_cuda_kernel(bc_src, "test_mpi_time_bc", warn_on_spills=False)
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
                    stream,
                    (n_tot + 255) // 256,
                    256,
                    np.int32(n_tot),
                    np.float64(t_val),
                    d_base,
                    d_g,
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

        pts = V.tabulate_dof_coordinates()[:n_owned]
        expected_t = 0.2 + pts[:, 0] + 2.0 * pts[:, 1]
        np.testing.assert_allclose(u_t.x.array[:n_owned], expected_t, rtol=1e-10, atol=1e-10)

        # Part B: 3D Q1->Q2 p_multigrid + exact distributed PTransferMat adjointness
        msh3 = mesh.create_unit_cube(comm, 4, 4, 4, mesh.CellType.hexahedron)
        msh3.topology.create_connectivity(2, 3)
        V_q1 = fem.functionspace(msh3, ("Lagrange", 1))
        V_q2 = fem.functionspace(msh3, ("Lagrange", 2))
        n_q2 = int(V_q2.dofmap.index_map.size_local)
        bd_f3 = mesh.locate_entities_boundary(
            msh3,
            2,
            lambda x: np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
            | np.isclose(x[2], 0.0)
            | np.isclose(x[2], 1.0),
        )
        a_levels = []
        bcs_levels = []
        for V_l in (V_q1, V_q2):
            ul, vl = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
            a_levels.append(ufl.inner(ufl.grad(ul), ufl.grad(vl)) * ufl.dx)
            dofs_l = fem.locate_dofs_topological(V_l, 2, bd_f3)
            bcs_levels.append([fem.dirichletbc(np.float64(0.0), dofs_l, V_l)])
        L3 = 1.0 * ufl.TestFunction(V_q2) * ufl.dx
        u3_ref = fem_petsc.LinearProblem(
            a_levels[-1],
            L3,
            bcs=bcs_levels[-1],
            petsc_options={
                "ksp_type": "cg",
                "pc_type": "jacobi",
                "ksp_rtol": 1e-13,
                "ksp_atol": 1e-14,
            },
            petsc_options_prefix="ref_mpi_pmg3d_",
        ).solve()

        with cdx.p_multigrid(
            a_levels, [V_q1, V_q2], bcs=bcs_levels, compile_options=opts
        ) as pmg:
            # Verify exact distributed discrete adjointness: <P u_c, v_f> == <u_c, P^T v_f>
            tr = pmg.transfers[0]
            xc = pmg.level_shells[0].create_vecs()[0]
            xf = pmg.fine_shell.create_vecs()[0]
            yf = xf.duplicate()
            yc = xc.duplicate()
            rng = np.random.default_rng(17 + comm.rank)
            xc.setArray(rng.standard_normal(xc.getLocalSize()))
            xf.setArray(rng.standard_normal(xf.getLocalSize()))
            tr.mat.mult(xc, yf)
            tr.mat.multTranspose(xf, yc)
            assert np.isclose(float(yf.dot(xf)), float(xc.dot(yc)), rtol=1e-12, atol=1e-12)
            for vtmp in (xc, xf, yf, yc):
                vtmp.destroy()

            b_vec = cdx.assemble_vector(
                L3, mesh_gpu=pmg.fine_shell.mesh, zero_bc_dofs=True, compile_options=opts
            )
            x_vec, _ = pmg.fine_shell.create_vecs()
            ksp = PETSc.KSP().create(comm=comm)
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

        diff3 = u3_gpu.x.array[:n_q2] - u3_ref.x.array[:n_q2]
        ref3 = u3_ref.x.array[:n_q2]
        rel3 = np.sqrt(comm.allreduce(float(np.dot(diff3, diff3)), op=MPI.SUM)) / max(
            np.sqrt(comm.allreduce(float(np.dot(ref3, ref3)), op=MPI.SUM)), 1e-30
        )
        assert rel3 < 1e-9, f"3D p_multigrid MPI rel_err={rel3:.3e}"

        # Part C: 2D Q2-Q1 Stokes block_mat_shell (Poiseuille) under 2-rank MPI
        V_u = fem.functionspace(msh, ("Lagrange", 2, (2,)))
        V_p = fem.functionspace(msh, ("Lagrange", 1))
        W = ufl.FunctionSpace(
            msh.ufl_domain(),
            basix.ufl.mixed_element([V_u.ufl_element(), V_p.ufl_element()]),
        )
        u_m, p_m = ufl.TrialFunctions(W)
        v_m, q_m = ufl.TestFunctions(W)
        a_stokes = (
            ufl.inner(ufl.grad(u_m), ufl.grad(v_m))
            - p_m * ufl.div(v_m)
            - q_m * ufl.div(u_m)
        ) * ufl.dx
        u_bc_dofs = fem.locate_dofs_topological(V_u, 1, bdry)
        u_in = fem.Function(V_u)
        u_in.interpolate(lambda x: np.vstack([4.0 * x[1] * (1.0 - x[1]), np.zeros_like(x[0])]))
        bcs_u = [fem.dirichletbc(u_in, u_bc_dofs)]

        # Pin pressure only on rank 0 global DOF 0 so rank 1 has 0 pressure BCs!
        p_bc_dofs = np.array([0], dtype=np.int32) if comm.rank == 0 else np.empty(0, dtype=np.int32)
        bcs_p = [fem.dirichletbc(np.float64(0.0), p_bc_dofs, V_p)] if p_bc_dofs.size > 0 else []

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
            cdx.mat_shell(
                a_pmass, bcs=bcs_p, compile_options=opts, warn_on_spills=False
            ) as pm_sh,
        ):
            b_nest = bshell.create_nest_vec()
            x_nest = bshell.create_nest_vec()
            b_nest.set(0.0)
            bshell.lift_rhs(b_nest)
            P_nest = PETSc.Mat().createNest(
                [[bshell.sub_shells[0][0].mat, None], [None, pm_sh.mat]],
                comm=comm,
            )
            P_nest.setVecType(PETSc.Vec.Type.CUDA)
            P_nest.setUp()

            ksp_s = PETSc.KSP().create(comm=comm)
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
            n_u_own = 2 * int(V_u.dofmap.index_map.size_local)
            np.testing.assert_allclose(
                u_sol.getArray(readonly=True), u_in.x.array[:n_u_own], rtol=1e-8, atol=1e-8
            )
            ksp_s.destroy()
            P_nest.destroy()
            b_nest.destroy()
            x_nest.destroy()
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_dolfinx_mpi_bc_change_and_nested_nonlinear(tmp_path: Path) -> None:
    """2-rank MPI LinearProblem BC DOF-set change and nested NonlinearProblem (Q2 x Q1)."""
    _run_mpi_worker(
        tmp_path,
        "mpi_bc_and_nested",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, la, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        msh = mesh.create_unit_square(comm, 10, 6, mesh.CellType.quadrilateral)
        msh.topology.create_connectivity(1, 2)
        V0 = fem.functionspace(msh, ("Lagrange", 2))
        V1 = fem.functionspace(msh, ("Lagrange", 1))
        n0_own = int(V0.dofmap.index_map.size_local)
        n1_own = int(V1.dofmap.index_map.size_local)

        # 1. Localized BC change (only x=0 rank changes local BC set)
        u, v = ufl.TrialFunction(V0), ufl.TestFunction(V0)
        x = ufl.SpatialCoordinate(msh)
        a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
        L = (1.0 + x[0]) * v * ufl.dx
        f_x0 = mesh.locate_entities_boundary(msh, 1, lambda p: np.isclose(p[0], 0.0))
        d_x0 = fem.locate_dofs_topological(V0, 1, f_x0)
        u_D = fem.Function(V0)
        u_D.interpolate(lambda p: 0.4 + 0.2 * p[1])
        bc_x0 = fem.dirichletbc(u_D, d_x0)

        uh = fem.Function(V0)
        with cdx.LinearProblem(
            a,
            L,
            bcs=[],
            u=uh,
            petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-12},
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            prob.solve()
            prob.bcs = [bc_x0]
            prob.solve()
            assert prob.ksp.getConvergedReason() > 0

        u_ref = fem_petsc.LinearProblem(
            a,
            L,
            bcs=[bc_x0],
            petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-13},
            petsc_options_prefix="ref_mpi_bc_chg_",
        ).solve()
        diff = uh.x.array[:n0_own] - u_ref.x.array[:n0_own]
        ref_own = u_ref.x.array[:n0_own]
        rel_err = np.sqrt(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM)) / np.sqrt(
            comm.allreduce(float(np.dot(ref_own, ref_own)), op=MPI.SUM)
        )
        assert rel_err < 1e-9, f"MPI BC change rel_err={rel_err:.3e}"

        # 2. Nested 2-field NonlinearProblem (Q2 x Q1) on 2 GPUs with PCFIELDSPLIT
        u0, u1 = fem.Function(V0), fem.Function(V1)
        v0, v1 = ufl.TestFunction(V0), ufl.TestFunction(V1)
        alpha = fem.Constant(msh, 0.7)
        F0 = (
            ufl.inner(ufl.grad(u0), ufl.grad(v0)) + alpha * u0**3 * v0 + u1 * v0 - (1.0 + x[0]) * v0
        ) * ufl.dx
        F1 = (
            ufl.inner(ufl.grad(u1), ufl.grad(v1)) + (1.0 + u0**2) * u1 * v1 - 0.5 * v1
        ) * ufl.dx
        f_lr = mesh.locate_entities_boundary(
            msh, 1, lambda p: np.isclose(p[0], 0.0) | np.isclose(p[0], 1.0)
        )
        d0 = fem.locate_dofs_topological(V0, 1, f_lr)
        d1 = fem.locate_dofs_topological(V1, 1, f_lr)
        g0 = fem.Function(V0)
        g0.interpolate(lambda p: 0.2 + 0.1 * p[1])
        g1 = fem.Function(V1)
        g1.interpolate(lambda p: -0.1 + 0.1 * p[0])
        bc0 = fem.dirichletbc(g0, d0)
        bc1 = fem.dirichletbc(g1, d1)

        with cdx.NonlinearProblem(
            [F0, F1],
            [u0, u1],
            bcs=[bc0, bc1],
            petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            prob.solve()
            assert prob.snes.getConvergedReason() > 0

        for Fi, di, n_own in ((F0, d0, n0_own), (F1, d1, n1_own)):
            r_vec = fem.assemble_vector(fem.form(Fi))
            r_vec.scatter_reverse(la.InsertMode.add)
            r_own = np.asarray(r_vec.array[:n_own], dtype=np.float64).copy()
            d_own = di[di < n_own]
            r_own[d_own] = 0.0
            norm_sq = comm.allreduce(float(np.dot(r_own, r_own)), op=MPI.SUM)
            assert np.sqrt(norm_sq) < 1e-9
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
def test_mpi_compiled_evaluators_and_sync_device(tmp_path: Path) -> None:
    """Verify 2-GPU CompiledVector, CompiledScalar, and sync_device_to_function."""
    _run_mpi_worker(
        tmp_path,
        "mpi_compiled_evaluators",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, la, mesh
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        msh = mesh.create_unit_square(comm, 8, 8, mesh.CellType.triangle)
        V = fem.functionspace(msh, ("Lagrange", 1))
        W0 = fem.functionspace(msh, ("DG", 0))
        n_own = int(V.dofmap.index_map.size_local)
        n_cells = int(msh.topology.index_map(2).size_local)
        n_w0_tot = n_cells + int(W0.dofmap.index_map.num_ghosts)

        u = fem.Function(V)
        u.interpolate(lambda x: 1.0 + x[0] - 0.5 * x[1])
        u_vec = cdx.function_to_cuda_vec(u)
        alpha = fem.Constant(msh, np.float64(2.0))

        v = ufl.TestFunction(V)
        q = ufl.TestFunction(W0)
        L = alpha * u * v * ufl.dx
        L_dg0 = (alpha * u / ufl.CellVolume(msh)) * q * ufl.dx(metadata={"quadrature_degree": 1})
        J = alpha * u * u * ufl.dx
        eps = fem.Function(W0)

        with (
            cdx.mesh_from_dolfinx(V) as mesh_v,
            cdx.mesh_from_dolfinx(W0) as mesh_w0,
            cdx.CompiledVector(
                L, mesh_gpu=mesh_v, compile_options=opts, warn_on_spills=False
            ) as ev_v,
            cdx.CompiledVector(
                L_dg0, mesh_gpu=mesh_w0, compile_options=opts, warn_on_spills=False
            ) as ev_w0,
            cdx.CompiledScalar(
                J, mesh_gpu=mesh_v, compile_options=opts, warn_on_spills=False
            ) as ev_j,
        ):
            b_vec = ev_v.create_vec()
            d_eps = mesh_w0.device.allocate(n_w0_tot * 8, stream=mesh_w0.stream)
            try:
                ev_v.assemble(b_vec, coeffs={u: u_vec}, constants={alpha: 2.0})
                ref_b = fem.assemble_vector(fem.form(L))
                ref_b.scatter_reverse(la.InsertMode.add)
                np.testing.assert_allclose(
                    b_vec.getArray(readonly=True), ref_b.array[:n_own], rtol=1e-12
                )

                ev_w0.assemble(d_eps, coeffs={u: u_vec}, constants={alpha: 2.0})
                cdx.sync_device_to_function(d_eps, eps)
                ref_dg0 = np.asarray(
                    fem.assemble_vector(fem.form(L_dg0)).array[:n_cells], dtype=np.float64
                )
                np.testing.assert_allclose(eps.x.array[:n_cells], ref_dg0, rtol=1e-12)

                val = ev_j.evaluate(coeffs={u: u_vec}, constants={alpha: 2.0})
                ref_j = float(comm.allreduce(fem.assemble_scalar(fem.form(J)), op=MPI.SUM))
                np.testing.assert_allclose(val, ref_j, rtol=1e-12)
            finally:
                d_eps.close()
                b_vec.destroy()
                u_vec.destroy()
        """,
    )


@pytest.mark.dolfinx
@pytest.mark.gpu
@pytest.mark.petsc
def test_mpi_tier1_nullspace_and_pform(tmp_path: Path) -> None:
    """Verify 2-GPU shared cold-cache mpi_compile_guard, nullspace LinearProblem, and TS P_form."""
    _run_mpi_worker(
        tmp_path,
        "mpi_tier1_nullspace_and_pform",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        # Deliberately share a single cold cache directory across both ranks.
        opts = CompileOptions()

        msh = mesh.create_unit_square(comm, 12, 12, mesh.CellType.triangle)
        V = fem.functionspace(msh, ("Lagrange", 1))
        u_t, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        x_sp = ufl.SpatialCoordinate(msh)

        # 1. Pure-Neumann LinearProblem with constant nullspace and P=P_form
        a_neu = ufl.inner(ufl.grad(u_t), ufl.grad(v)) * ufl.dx
        P_neu = (ufl.inner(ufl.grad(u_t), ufl.grad(v)) + 0.1 * u_t * v) * ufl.dx
        L_neu = ufl.cos(np.pi * x_sp[0]) * v * ufl.dx
        u_sol = fem.Function(V)
        with cdx.LinearProblem(
            a_neu,
            L_neu,
            u=u_sol,
            P=P_neu,
            petsc_options={"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-10},
            compile_options=opts,
            warn_on_spills=False,
        ) as lp:
            lp.set_nullspace(constant=True)
            lp.solve()
            assert lp.p_shell is not None
            assert lp.ksp.getConvergedReason() > 0
            u_mean = cdx.assemble_scalar(u_sol * ufl.dx, compile_options=opts, warn_on_spills=False)
            assert abs(u_mean) < 1e-7

        # 2. 2-GPU ts_problem with P_form + shift_constant and public prob.shift
        u_ts = fem.Function(V)
        ud_ts = fem.Function(V)
        shift_c = fem.Constant(msh, np.float64(1.0))
        F_ts = (ud_ts * v + 0.1 * ufl.inner(ufl.grad(u_ts), ufl.grad(v))) * ufl.dx
        P_ts = shift_c * u_t * v * ufl.dx
        with cdx.ts_problem(
            F_ts,
            u_ts,
            ud_ts,
            P_form=P_ts,
            shift_constant=shift_c,
            ts_type="bdf",
            bdf_order=1,
            adapt_type="none",
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            assert prob.p_mat is not None
            assert prob.shift_constant is shift_c
            u_vec = prob.create_vec()
            try:
                u_vec.set(0.5)
                prob.ts.setTime(0.0)
                prob.ts.setTimeStep(0.05)
                prob.ts.setMaxTime(0.1)
                prob.ts.solve(u_vec)
                assert prob.ts.getConvergedReason() > 0
                assert np.isclose(prob.shift, 20.0, rtol=1e-12)
                # Constant solution is preserved under pure Neumann BCs
                _, u_min = u_vec.min()
                _, u_max = u_vec.max()
                assert abs(float(u_min) - 0.5) < 1e-10
                assert abs(float(u_max) - 0.5) < 1e-10
            finally:
                u_vec.destroy()
        """,
    )


@pytest.mark.dolfinx
@pytest.mark.gpu
@pytest.mark.petsc
def test_mpi_scalable_pmultigrid_and_stokes(tmp_path: Path) -> None:
    """Verify 2-GPU MPI assembled p=1 MATAIJCUSPARSE+PCGAMG PMultigrid and Stokes fieldsplit."""
    _run_mpi_worker(
        tmp_path,
        "mpi_scalable_pmultigrid_and_stokes",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        import examples.stokes as ex_stokes
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        # Part A: 3D Q1->Q2 Poisson with assembled mpiaijcusparse + PCGAMG
        msh3 = mesh.create_unit_cube(comm, 4, 4, 4, mesh.CellType.hexahedron)
        msh3.topology.create_connectivity(2, 3)
        V1 = fem.functionspace(msh3, ("Lagrange", 1))
        V2 = fem.functionspace(msh3, ("Lagrange", 2))
        n_q2 = int(V2.dofmap.index_map.size_local)
        bd_f3 = mesh.locate_entities_boundary(
            msh3,
            2,
            lambda x: np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0)
            | np.isclose(x[2], 0.0)
            | np.isclose(x[2], 1.0),
        )
        a_levels = []
        bcs_levels = []
        for V_l in (V1, V2):
            ul, vl = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
            a_levels.append(ufl.inner(ufl.grad(ul), ufl.grad(vl)) * ufl.dx)
            dofs_l = fem.locate_dofs_topological(V_l, 2, bd_f3)
            bcs_levels.append([fem.dirichletbc(np.float64(0.0), dofs_l, V_l)])
        L3 = 1.0 * ufl.TestFunction(V2) * ufl.dx
        u3_ref = fem_petsc.LinearProblem(
            a_levels[-1],
            L3,
            bcs=bcs_levels[-1],
            petsc_options={"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1e-12},
            petsc_options_prefix="ref_mpi_pmg_gamg_",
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
                L3, mesh_gpu=pmg.fine_shell.mesh, zero_bc_dofs=True, compile_options=opts
            )
            x_vec, _ = pmg.fine_shell.create_vecs()
            ksp = pmg.create_ksp(ksp_type="cg", rtol=1e-11, atol=1e-14, max_it=100)
            try:
                ksp.solve(b_vec, x_vec)
                assert ksp.getConvergedReason() > 0
                u3_gpu = fem.Function(V2)
                cdx.cuda_vec_to_function(x_vec, u3_gpu)
            finally:
                ksp.destroy()
                x_vec.destroy()
                b_vec.destroy()

        diff3 = u3_gpu.x.array[:n_q2] - u3_ref.x.array[:n_q2]
        ref3 = u3_ref.x.array[:n_q2]
        rel3 = np.sqrt(comm.allreduce(float(np.dot(diff3, diff3)), op=MPI.SUM)) / max(
            np.sqrt(comm.allreduce(float(np.dot(ref3, ref3)), op=MPI.SUM)), 1e-30
        )
        assert rel3 < 1e-9, f"MPI scalable PMG rel_err={rel3:.3e}"

        # Part B: 2D Taylor-Hood Stokes with PMultigrid+PCGAMG on FieldSplit velocity block
        r_s = ex_stokes.run(
            dim=2,
            n=8,
            degree=2,
            backend="both",
            pc="pmg",
            compile_options=opts,
            warn_on_spills=False,
        )
        assert r_s["cufem"]["converged_reason"] > 0
        assert r_s["u_rel_err"] < 1e-8
        assert r_s["p_rel_err"] < 1e-7
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_mpi_cubin_broadcast_and_overlap_parity(tmp_path: Path) -> None:
    """2-rank in-memory CUBIN broadcast and double-overlapped MatShell/SNES/TS parity."""
    _run_mpi_worker(
        tmp_path,
        "mpi_overlap_cubin",
        """
        from __future__ import annotations

        import sys
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI
        from petsc4py import PETSc

        import cufem.dolfinx as cdx
        from cufem import CompileOptions
        from cufem.cufc.jit.nvrtc_backend import clear_kernel_cache, compile_cuda_kernel
        from cufem.petsc import get_petsc_stream, resolve_device_id
        from cufem.petsc.vec_interop import mpi_compile_guard

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        cache_root = Path(sys.argv[1]) / f"r{comm.rank}"
        opts_bcast = CompileOptions(cache_dir=cache_root)
        opts = CompileOptions()

        # Part A: rank-0 compiles and broadcasts CUBIN bytes to rank 1 with empty separate caches
        clear_kernel_cache()
        dev_id = resolve_device_id(comm)
        tiny_src = '''
        extern "C" __global__ void cufc_bcast_probe(int n, double* x) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) x[i] += 1.0;
        }
        '''
        ker = mpi_compile_guard(
            comm,
            lambda: compile_cuda_kernel(
                tiny_src,
                "cufc_bcast_probe",
                options=opts_bcast,
                device_id=dev_id,
                block_size=64,
                warn_on_spills=False,
            ),
        )
        if comm.rank == 0:
            assert not ker.from_cache
        else:
            assert ker.from_cache

        # Part B: Overlapped MatShell (mult + multAdd), SNES (qdata on/off), TS (BDF2)
        msh = mesh.create_unit_square(comm, 12, 12, mesh.CellType.quadrilateral)
        tdim = msh.topology.dim
        fdim = tdim - 1
        msh.topology.create_connectivity(fdim, tdim)
        n_owned_cells = int(msh.topology.index_map(tdim).size_local)
        all_cells = np.arange(n_owned_cells, dtype=np.int32)
        all_tags = mesh.meshtags(msh, tdim, all_cells, np.ones(n_owned_cells, dtype=np.int32))
        dx_all = ufl.Measure("dx", domain=msh, subdomain_data=all_tags)

        V = fem.functionspace(msh, ("Lagrange", 2))
        n_owned = int(V.dofmap.index_map.size_local)
        bdry = mesh.locate_entities_boundary(
            msh,
            fdim,
            lambda x: np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0),
        )
        bc_dofs = fem.locate_dofs_topological(V, fdim, bdry)
        bcs = [fem.dirichletbc(np.float64(0.0), bc_dofs, V)]

        # 1. MatShell mult & multAdd vs PETSc assembled reference
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        x = ufl.SpatialCoordinate(msh)
        a = (
            (1.0 + 0.5 * x[0] * x[1]) * ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v
        ) * ufl.dx
        A_ref = fem_petsc.assemble_matrix(fem.form(a), bcs=bcs)
        A_ref.assemble()
        rng = np.random.default_rng(42 + comm.rank)
        x_arr = rng.standard_normal(n_owned)
        y0_arr = rng.standard_normal(n_owned)

        x_ref = A_ref.createVecRight()
        y_ref = A_ref.createVecLeft()
        y_add_ref = A_ref.createVecLeft()
        x_ref.setArray(x_arr)
        y_add_ref.setArray(y0_arr)
        A_ref.mult(x_ref, y_ref)
        A_ref.multAdd(x_ref, y_add_ref, y_add_ref)

        with cdx.mat_shell(a, bcs=bcs, compile_options=opts, warn_on_spills=False) as sh:
            assert sh.mesh.stream is get_petsc_stream()
            assert sh._row_halo is not None and sh._row_halo.can_overlap
            assert sh._use_overlap
            x_g, y_g = sh.create_vecs()
            y_add_g = sh.create_vecs()[1]
            x_g.setArray(x_arr)
            y_add_g.setArray(y0_arr)
            sh.mat.mult(x_g, y_g)
            sh.mat.multAdd(x_g, y_add_g, y_add_g)
            np.testing.assert_allclose(
                y_g.getArray(readonly=True), y_ref.getArray(readonly=True), rtol=1e-11, atol=1e-12
            )
            np.testing.assert_allclose(
                y_add_g.getArray(readonly=True),
                y_add_ref.getArray(readonly=True),
                rtol=1e-11,
                atol=1e-12,
            )
            x_g.destroy()
            y_g.destroy()
            y_add_g.destroy()
        x_ref.destroy()
        y_ref.destroy()
        y_add_ref.destroy()
        A_ref.destroy()

        # 2. SNESProblem: overlapped (qdata False/True) vs non-overlapped dx(1)
        def _solve_snes(meas, cache_qd: bool) -> np.ndarray:
            uh = fem.Function(V)
            f_src = 2.0 + ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1])
            F_nl = ((1.0 + uh * uh) * ufl.inner(ufl.grad(uh), ufl.grad(v)) - f_src * v) * meas
            with cdx.NonlinearProblem(
                F_nl,
                uh,
                bcs=bcs,
                petsc_options={
                    "snes_type": "newtonls",
                    "snes_rtol": 1e-11,
                    "ksp_type": "cg",
                    "pc_type": "jacobi",
                    "ksp_rtol": 1e-12,
                },
                cache_jacobian_data=cache_qd,
                compile_options=opts,
                warn_on_spills=False,
            ) as prob:
                expect_ov = meas is ufl.dx
                assert prob.problem._use_overlap is expect_ov
                prob.solve()
                assert prob.snes.getConvergedReason() > 0
            return uh.x.array[:n_owned].copy()

        s_ref = _solve_snes(dx_all(1), False)
        for cache_qd in (False, True):
            s_ov = _solve_snes(ufl.dx, cache_qd)
            diff = s_ov - s_ref
            rel = np.sqrt(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM)) / max(
                np.sqrt(comm.allreduce(float(np.dot(s_ref, s_ref)), op=MPI.SUM)), 1e-30
            )
            assert rel < 1e-10, f"SNES overlap (qdata={cache_qd}) rel_err={rel:.3e}"

        # 3. TSProblem BDF2: overlapped (qdata=True) vs non-overlapped dx(1)
        def _solve_ts(meas, cache_qd: bool) -> np.ndarray:
            uh = fem.Function(V)
            udot = fem.Function(V)
            uh.interpolate(lambda xx: np.sin(np.pi * xx[0]) * np.sin(np.pi * xx[1]))
            F_ts = (
                udot * v
                + (0.05 + 0.02 * uh * uh) * ufl.inner(ufl.grad(uh), ufl.grad(v))
            ) * meas
            with cdx.ts_problem(
                F_ts,
                uh,
                udot,
                bcs=bcs,
                ts_type="bdf",
                bdf_order=2,
                adapt_type="none",
                cache_jacobian_data=cache_qd,
                compile_options=opts,
                warn_on_spills=False,
            ) as tsp:
                assert tsp._use_overlap is (meas is ufl.dx)
                tsp.snes.setTolerances(rtol=1e-11, atol=1e-14)
                ksp = tsp.snes.getKSP()
                ksp.setType("gmres")
                ksp.getPC().setType("jacobi")
                ksp.setTolerances(rtol=1e-12, atol=1e-14)
                u_vec = tsp.create_vec()
                cdx.function_to_cuda_vec(uh, u_vec)
                tsp.ts.setTime(0.0)
                tsp.ts.setTimeStep(0.02)
                tsp.ts.setMaxSteps(5)
                tsp.ts.solve(u_vec)
                cdx.cuda_vec_to_function(u_vec, uh)
                u_vec.destroy()
            return uh.x.array[:n_owned].copy()

        t_ref = _solve_ts(dx_all(1), False)
        t_ov = _solve_ts(ufl.dx, True)
        diff_t = t_ov - t_ref
        rel_t = np.sqrt(comm.allreduce(float(np.dot(diff_t, diff_t)), op=MPI.SUM)) / max(
            np.sqrt(comm.allreduce(float(np.dot(t_ref, t_ref)), op=MPI.SUM)), 1e-30
        )
        assert rel_t < 1e-10, f"TS BDF2 overlap (qdata=True) rel_err={rel_t:.3e}"
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_mpi_cross_space_coeff_dofmaps_shared_facet(tmp_path: Path) -> None:
    """2-rank cross-space DG0/Q1 coeff_dofmaps with GhostMode.shared_facet across all wrappers."""
    _run_mpi_worker(
        tmp_path,
        "mpi_cross_space_shared_facet",
        """
        from __future__ import annotations

        import basix.ufl
        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI
        from petsc4py import PETSc

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        msh = mesh.create_unit_square(
            comm,
            8,
            8,
            mesh.CellType.quadrilateral,
            ghost_mode=mesh.GhostMode.shared_facet,
        )
        tdim = msh.topology.dim
        fdim = tdim - 1
        msh.topology.create_connectivity(fdim, tdim)
        n_ghost_cells = int(msh.topology.index_map(tdim).num_ghosts)
        assert comm.allreduce(n_ghost_cells, op=MPI.SUM) > 0

        V2 = fem.functionspace(msh, ("Lagrange", 2))
        V1 = fem.functionspace(msh, ("Lagrange", 1))
        DG0 = fem.functionspace(msh, ("DG", 0))
        n2 = int(V2.dofmap.index_map.size_local)
        n1 = int(V1.dofmap.index_map.size_local)

        bdry = mesh.locate_entities_boundary(
            msh,
            fdim,
            lambda x: np.isclose(x[0], 0.0)
            | np.isclose(x[0], 1.0)
            | np.isclose(x[1], 0.0)
            | np.isclose(x[1], 1.0),
        )
        bc_dofs_2 = fem.locate_dofs_topological(V2, fdim, bdry)
        bc_dofs_1 = fem.locate_dofs_topological(V1, fdim, bdry)
        bcs_2 = [fem.dirichletbc(np.float64(0.0), bc_dofs_2, V2)]

        kappa = fem.Function(DG0)
        kappa.interpolate(lambda x: 1.5 + 0.7 * x[0] + 0.4 * x[1])
        kappa.x.scatter_forward()

        beta = fem.Function(V1)
        beta.interpolate(lambda x: 0.3 + 0.5 * x[0] - 0.2 * x[1])
        beta.x.scatter_forward()

        def _rel_err(a_own: np.ndarray, b_own: np.ndarray) -> float:
            d = a_own - b_own
            num = np.sqrt(comm.allreduce(float(np.dot(d, d)), op=MPI.SUM))
            den = max(np.sqrt(comm.allreduce(float(np.dot(b_own, b_own)), op=MPI.SUM)), 1e-30)
            return float(num / den)

        # Bilinear form with dx + dS so extracted coeff_dofmaps contain ghost cells
        u2, v2 = ufl.TrialFunction(V2), ufl.TestFunction(V2)
        u1, v1 = ufl.TrialFunction(V1), ufl.TestFunction(V1)
        a = (
            kappa * ufl.inner(ufl.grad(u2), ufl.grad(v2)) + (1.0 + beta) * u2 * v2
        ) * ufl.dx + 0.1 * ufl.avg(kappa) * ufl.jump(u2) * ufl.jump(v2) * ufl.dS
        x_coord = ufl.SpatialCoordinate(msh)
        f_expr = 1.0 + ufl.sin(np.pi * x_coord[0]) * ufl.cos(np.pi * x_coord[1])
        L = (
            kappa * f_expr * v2 + beta * v2
        ) * ufl.dx + 0.05 * ufl.avg(kappa) * ufl.avg(v2) * ufl.dS

        rng = np.random.default_rng(100 + comm.rank)
        x2_arr = rng.standard_normal(n2)
        x1_arr = rng.standard_normal(n1)

        # 1. MatShell
        A_ref = fem_petsc.assemble_matrix(fem.form(a), bcs=bcs_2)
        A_ref.assemble()
        x_ref = A_ref.createVecRight()
        y_ref = A_ref.createVecLeft()
        x_ref.setArray(x2_arr)
        A_ref.mult(x_ref, y_ref)
        with cdx.mat_shell(a, bcs=bcs_2, compile_options=opts, warn_on_spills=False) as sh:
            x_g, y_g = sh.create_vecs()
            x_g.setArray(x2_arr)
            sh.mat.mult(x_g, y_g)
            assert _rel_err(y_g.getArray(readonly=True), y_ref.getArray(readonly=True)) < 1e-10
            x_g.destroy()
            y_g.destroy()

        # 2. CompiledVector (evaluators.py)
        b_ref = fem_petsc.assemble_vector(fem.form(L))
        b_ref.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        b_ref.ghostUpdate(addv=PETSc.InsertMode.INSERT_VALUES, mode=PETSc.ScatterMode.FORWARD)
        with cdx.CompiledVector(L, compile_options=opts, warn_on_spills=False) as cv:
            b_cv = cv.create_vec()
            cv.assemble(b_cv)
            assert _rel_err(b_cv.getArray(readonly=True), b_ref.getArray(readonly=True)) < 1e-10
            b_cv.destroy()

        # 3. LinearProblem (dolfinx/solvers.py:_upload_op_bindings)
        uh_lp = fem.Function(V2)
        with cdx.LinearProblem(
            a,
            L,
            bcs=bcs_2,
            u=uh_lp,
            petsc_options={"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-12},
            compile_options=opts,
            warn_on_spills=False,
        ) as lp:
            lp.solve()
            assert lp.ksp.getConvergedReason() > 0
        b_ref_lp = fem_petsc.assemble_vector(fem.form(L))
        fem_petsc.apply_lifting(b_ref_lp, [fem.form(a)], [bcs_2])
        b_ref_lp.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(b_ref_lp, bcs_2)
        ksp_ref = PETSc.KSP().create(comm)
        ksp_ref.setOperators(A_ref)
        ksp_ref.setType("cg")
        ksp_ref.getPC().setType("jacobi")
        ksp_ref.setTolerances(rtol=1e-12)
        sol_ref = A_ref.createVecLeft()
        ksp_ref.solve(b_ref_lp, sol_ref)
        assert _rel_err(uh_lp.x.array[:n2], sol_ref.getArray(readonly=True)) < 1e-10
        ksp_ref.destroy()
        sol_ref.destroy()
        b_ref_lp.destroy()
        b_ref.destroy()
        x_ref.destroy()
        y_ref.destroy()
        A_ref.destroy()

        # 4. SNESProblem (residual + Jacobian mult)
        uh_s = fem.Function(V2)
        uh_s.interpolate(lambda x: np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))
        uh_s.x.scatter_forward()
        F_s = (
            kappa * (1.0 + 0.2 * uh_s * uh_s) * ufl.inner(ufl.grad(uh_s), ufl.grad(v2))
            + beta * uh_s * v2
            - f_expr * v2
        ) * ufl.dx + 0.1 * ufl.avg(kappa) * ufl.jump(uh_s) * ufl.jump(v2) * ufl.dS
        J_s = ufl.derivative(F_s, uh_s, u2)
        r_s_ref = fem_petsc.assemble_vector(fem.form(F_s))
        r_s_ref.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(r_s_ref, bcs_2, uh_s.x.petsc_vec, alpha=-1.0)
        J_s_ref = fem_petsc.assemble_matrix(fem.form(J_s), bcs=bcs_2)
        J_s_ref.assemble()
        dx_ref = J_s_ref.createVecRight()
        jy_ref = J_s_ref.createVecLeft()
        dx_ref.setArray(x2_arr)
        J_s_ref.mult(dx_ref, jy_ref)
        with cdx.snes_problem(
            F_s, uh_s, bcs=bcs_2, compile_options=opts, warn_on_spills=False
        ) as sp:
            u_g = sp.create_vec()
            r_g = sp.create_vec()
            dx_g = sp.create_vec()
            jy_g = sp.create_vec()
            cdx.function_to_cuda_vec(uh_s, u_g)
            sp._eval_residual(sp.snes, u_g, r_g)
            assert _rel_err(r_g.getArray(readonly=True), r_s_ref.getArray(readonly=True)) < 1e-10
            sp._update_jacobian(sp.snes, u_g, sp.jac_mat, sp.jac_mat)
            dx_g.setArray(x2_arr)
            sp.jac_mat.mult(dx_g, jy_g)
            assert _rel_err(jy_g.getArray(readonly=True), jy_ref.getArray(readonly=True)) < 1e-10
            u_g.destroy()
            r_g.destroy()
            dx_g.destroy()
            jy_g.destroy()
        r_s_ref.destroy()
        J_s_ref.destroy()
        dx_ref.destroy()
        jy_ref.destroy()

        # 5. TSProblem (IFunction + IJacobian mult with shift=2.5)
        uh_t = fem.Function(V2)
        ud_t = fem.Function(V2)
        uh_t.interpolate(lambda x: 0.4 * np.sin(np.pi * x[0]) * np.sin(np.pi * x[1]))
        ud_t.interpolate(lambda x: 0.2 * np.cos(np.pi * x[0]) * np.sin(np.pi * x[1]))
        uh_t.x.scatter_forward()
        ud_t.x.scatter_forward()
        shift = 2.5
        F_t = (
            ud_t * v2
            + kappa * ufl.inner(ufl.grad(uh_t), ufl.grad(v2))
            + beta * uh_t * v2
        ) * ufl.dx + 0.1 * ufl.avg(kappa) * ufl.jump(uh_t) * ufl.jump(v2) * ufl.dS
        J_t = ufl.derivative(F_t, uh_t, u2) + (
            fem.Constant(msh, shift) * ufl.derivative(F_t, ud_t, u2)
        )
        r_t_ref = fem_petsc.assemble_vector(fem.form(F_t))
        r_t_ref.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(r_t_ref, bcs_2, uh_t.x.petsc_vec, alpha=-1.0)
        J_t_ref = fem_petsc.assemble_matrix(fem.form(J_t), bcs=bcs_2)
        J_t_ref.assemble()
        dx_tr = J_t_ref.createVecRight()
        jy_tr = J_t_ref.createVecLeft()
        dx_tr.setArray(x2_arr)
        J_t_ref.mult(dx_tr, jy_tr)
        with cdx.ts_problem(
            F_t, uh_t, ud_t, bcs=bcs_2, compile_options=opts, warn_on_spills=False
        ) as tsp:
            u_g = tsp.create_vec()
            ud_g = tsp.create_vec()
            r_g = tsp.create_vec()
            dx_g = tsp.create_vec()
            jy_g = tsp.create_vec()
            cdx.function_to_cuda_vec(uh_t, u_g)
            cdx.function_to_cuda_vec(ud_t, ud_g)
            tsp._eval_ifunction(tsp.ts, 0.0, u_g, ud_g, r_g)
            assert _rel_err(r_g.getArray(readonly=True), r_t_ref.getArray(readonly=True)) < 1e-10
            tsp._update_ijacobian(tsp.ts, 0.0, u_g, ud_g, shift, tsp._ijac_mat, tsp._ijac_mat)
            dx_g.setArray(x2_arr)
            tsp._ijac_mat.mult(dx_g, jy_g)
            assert _rel_err(jy_g.getArray(readonly=True), jy_tr.getArray(readonly=True)) < 1e-10
            u_g.destroy()
            ud_g.destroy()
            r_g.destroy()
            dx_g.destroy()
            jy_g.destroy()
        r_t_ref.destroy()
        J_t_ref.destroy()
        dx_tr.destroy()
        jy_tr.destroy()

        # 6. BlockSNESProblem (2-block V2, V1 with DG0 kappa + dS)
        w2 = fem.Function(V2)
        w1 = fem.Function(V1)
        w2.interpolate(lambda x: 0.3 * x[0] + 0.2 * x[1])
        w1.interpolate(lambda x: -0.1 * x[0] + 0.4 * x[1])
        w2.x.scatter_forward()
        w1.x.scatter_forward()
        F0 = (
            kappa * ufl.inner(ufl.grad(w2), ufl.grad(v2)) + w1 * v2 - f_expr * v2
        ) * ufl.dx + 0.05 * ufl.avg(kappa) * ufl.jump(w2) * ufl.jump(v2) * ufl.dS
        F1 = (
            kappa * ufl.inner(ufl.grad(w1), ufl.grad(v1)) + (w2 + beta * w1) * v1
        ) * ufl.dx + 0.05 * ufl.avg(kappa) * ufl.jump(w1) * ufl.jump(v1) * ufl.dS
        r0_ref = fem_petsc.assemble_vector(fem.form(F0))
        r0_ref.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        fem_petsc.set_bc(r0_ref, bcs_2, w2.x.petsc_vec, alpha=-1.0)
        r1_ref = fem_petsc.assemble_vector(fem.form(F1))
        r1_ref.ghostUpdate(addv=PETSc.InsertMode.ADD_VALUES, mode=PETSc.ScatterMode.REVERSE)
        J00_ref = fem_petsc.assemble_matrix(fem.form(ufl.derivative(F0, w2, u2)), bcs=bcs_2)
        J00_ref.assemble()
        J01_ref = fem_petsc.assemble_matrix(fem.form(ufl.derivative(F0, w1, u1)), bcs=bcs_2)
        J01_ref.assemble()
        J10_ref = fem_petsc.assemble_matrix(fem.form(ufl.derivative(F1, w2, u2)), bcs=bcs_2)
        J10_ref.assemble()
        J11_ref = fem_petsc.assemble_matrix(fem.form(ufl.derivative(F1, w1, u1)))
        J11_ref.assemble()
        v2_ref = J00_ref.createVecRight()
        v1_ref = J11_ref.createVecRight()
        v2_ref.setArray(x2_arr)
        v1_ref.setArray(x1_arr)
        t0a = J00_ref.createVecLeft()
        t0b = J00_ref.createVecLeft()
        t1a = J11_ref.createVecLeft()
        t1b = J11_ref.createVecLeft()
        J00_ref.mult(v2_ref, t0a)
        J01_ref.mult(v1_ref, t0b)
        J10_ref.mult(v2_ref, t1a)
        J11_ref.mult(v1_ref, t1b)
        y0_exp = t0a.getArray(readonly=True) + t0b.getArray(readonly=True)
        y1_exp = t1a.getArray(readonly=True) + t1b.getArray(readonly=True)
        with cdx.block_snes_problem(
            [F0, F1], [w2, w1], bcs=bcs_2, compile_options=opts, warn_on_spills=False
        ) as bsp:
            u_nest = bsp.create_nest_vec()
            r_nest = bsp.create_nest_vec()
            dx_nest = bsp.create_nest_vec()
            jy_nest = bsp.create_nest_vec()
            u_sub = u_nest.getNestSubVecs()
            cdx.function_to_cuda_vec(w2, u_sub[0])
            cdx.function_to_cuda_vec(w1, u_sub[1])
            bsp._eval_residual(bsp.snes, u_nest, r_nest)
            r_sub = r_nest.getNestSubVecs()
            assert (
                _rel_err(r_sub[0].getArray(readonly=True), r0_ref.getArray(readonly=True)) < 1e-10
            )
            assert (
                _rel_err(r_sub[1].getArray(readonly=True), r1_ref.getArray(readonly=True)) < 1e-10
            )
            bsp._update_jacobian(bsp.snes, u_nest, bsp.jac_mat, bsp.jac_mat)
            dx_sub = dx_nest.getNestSubVecs()
            dx_sub[0].setArray(x2_arr)
            dx_sub[1].setArray(x1_arr)
            bsp.jac_mat.mult(dx_nest, jy_nest)
            jy_sub = jy_nest.getNestSubVecs()
            assert _rel_err(jy_sub[0].getArray(readonly=True), y0_exp) < 1e-10
            assert _rel_err(jy_sub[1].getArray(readonly=True), y1_exp) < 1e-10
            u_nest.destroy()
            r_nest.destroy()
            dx_nest.destroy()
            jy_nest.destroy()
        for obj in (
            r0_ref, r1_ref,
            J00_ref, J01_ref, J10_ref, J11_ref, v2_ref, v1_ref, t0a, t0b, t1a, t1b,
        ):
            obj.destroy()

        # 7. BlockMatShell + lift_rhs (2-block V2, V1 with DG0 kappa + dS + non-zero BC)
        g2_func = fem.Function(V2)
        g2_func.interpolate(lambda x: 0.75 + 0.5 * x[0] - 0.25 * x[1])
        g2_func.x.scatter_forward()
        bcs_nz = [fem.dirichletbc(g2_func, bc_dofs_2)]
        bcs_1_nz = [fem.dirichletbc(np.float64(0.0), bc_dofs_1, V1)]
        W_blk = ufl.FunctionSpace(
            msh.ufl_domain(),
            basix.ufl.mixed_element([V2.ufl_element(), V1.ufl_element()]),
        )
        uw2, uw1 = ufl.TrialFunctions(W_blk)
        vw2, vw1 = ufl.TestFunctions(W_blk)
        a_blk = (
            kappa * ufl.inner(ufl.grad(uw2), ufl.grad(vw2))
            + beta * uw1 * vw2
            + beta * uw2 * vw1
            + kappa * ufl.inner(ufl.grad(uw1), ufl.grad(vw1))
        ) * ufl.dx + (
            0.05 * ufl.avg(kappa) * ufl.jump(uw2) * ufl.jump(vw2)
            + 0.05 * ufl.avg(kappa) * ufl.jump(uw1) * ufl.jump(vw1)
        ) * ufl.dS
        a_00 = (kappa * ufl.inner(ufl.grad(u2), ufl.grad(v2))) * ufl.dx + (
            0.05 * ufl.avg(kappa) * ufl.jump(u2) * ufl.jump(v2)
        ) * ufl.dS
        a_10 = (beta * u2 * v1) * ufl.dx
        A00_raw = fem_petsc.assemble_matrix(fem.form(a_00))
        A00_raw.assemble()
        A10_raw = fem_petsc.assemble_matrix(fem.form(a_10))
        A10_raw.assemble()
        g_bc_vec = A00_raw.createVecRight()
        g_bc_arr = np.zeros(n2, dtype=np.float64)
        owned_bc2 = bc_dofs_2[bc_dofs_2 < n2]
        g_bc_arr[owned_bc2] = g2_func.x.array[owned_bc2]
        g_bc_vec.setArray(g_bc_arr)
        l0 = A00_raw.createVecLeft()
        l1 = A10_raw.createVecLeft()
        A00_raw.mult(g_bc_vec, l0)
        A10_raw.mult(g_bc_vec, l1)
        b0_exp = -l0.getArray(readonly=True).copy()
        b0_exp[owned_bc2] = g2_func.x.array[owned_bc2]
        b1_exp = -l1.getArray(readonly=True).copy()
        owned_bc1 = bc_dofs_1[bc_dofs_1 < n1]
        b1_exp[owned_bc1] = 0.0

        with cdx.block_mat_shell(
            a_blk,
            [V2, V1],
            bcs=[bcs_nz, bcs_1_nz],
            compile_options=opts,
            warn_on_spills=False,
        ) as bsh:
            b_nest = bsh.create_nest_vec()
            b_nest.zeroEntries()
            bsh.lift_rhs(b_nest)
            b_sub = b_nest.getNestSubVecs()
            assert _rel_err(b_sub[0].getArray(readonly=True), b0_exp) < 1e-10
            assert _rel_err(b_sub[1].getArray(readonly=True), b1_exp) < 1e-10
            b_nest.destroy()
        for obj in (A00_raw, A10_raw, g_bc_vec, l0, l1):
            obj.destroy()
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
def test_mpi_vec_stride_minmax_nan_inf_and_empty_rank(tmp_path: Path) -> None:
    """2-rank vec_stride_minmax parity with empty rank, all-NaN rank, and mixed Inf/NaN."""
    _run_mpi_worker(
        tmp_path,
        "mpi_vec_stride_minmax",
        """
        from __future__ import annotations

        import numpy as np
        from mpi4py import MPI

        from cufem.petsc import create_cuda_vec, petsc_scalar_type, vec_stride_minmax

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        rank = comm.rank
        dtype = np.float32 if petsc_scalar_type() == "float32" else np.float64

        for bs in (4, 9):
            # 1. Normal split across ranks
            rng = np.random.default_rng(10 + rank + bs)
            n_loc = 300 if rank == 0 else 257
            arr = rng.standard_normal((n_loc, bs)).astype(dtype)
            v = create_cuda_vec(n_loc * bs, comm=comm, block_size=bs)
            try:
                v.setArray(arr.ravel())
                v.norm()
                mins, maxs = vec_stride_minmax(v, block_size=bs)
                lmin = arr.min(axis=0).astype(np.float64)
                lmax = arr.max(axis=0).astype(np.float64)
                gmin = np.empty(bs, dtype=np.float64)
                gmax = np.empty(bs, dtype=np.float64)
                comm.Allreduce(lmin, gmin, op=MPI.MIN)
                comm.Allreduce(lmax, gmax, op=MPI.MAX)
                np.testing.assert_array_equal(mins, gmin)
                np.testing.assert_array_equal(maxs, gmax)
            finally:
                v.destroy()

            # 2. Empty rank (rank 0 empty, then rank 1 empty)
            for empty_rank in (0, 1):
                n_e = 0 if rank == empty_rank else 128
                arr_e = np.linspace(-3.0, 5.0, n_e * bs, dtype=dtype).reshape(n_e, bs)
                v_e = create_cuda_vec(n_e * bs, comm=comm, block_size=bs)
                try:
                    v_e.setArray(arr_e.ravel())
                    v_e.norm()
                    mins_e, maxs_e = vec_stride_minmax(v_e, block_size=bs)
                    if rank != empty_rank:
                        exp_min = arr_e.min(axis=0).astype(np.float64)
                        exp_max = arr_e.max(axis=0).astype(np.float64)
                    else:
                        exp_min = np.empty(bs, dtype=np.float64)
                        exp_max = np.empty(bs, dtype=np.float64)
                    comm.Bcast(exp_min, root=1 - empty_rank)
                    comm.Bcast(exp_max, root=1 - empty_rank)
                    np.testing.assert_array_equal(mins_e, exp_min)
                    np.testing.assert_array_equal(maxs_e, exp_max)
                finally:
                    v_e.destroy()

            # 3. One rank all-NaN, other finite (both directions)
            for nan_rank in (0, 1):
                n_n = 64
                if rank == nan_rank:
                    arr_n = np.full((n_n, bs), np.nan, dtype=dtype)
                else:
                    arr_n = np.ones((n_n, bs), dtype=dtype)
                v_n = create_cuda_vec(n_n * bs, comm=comm, block_size=bs)
                try:
                    v_n.setArray(arr_n.ravel())
                    v_n.norm()
                    mins_n, maxs_n = vec_stride_minmax(v_n, block_size=bs)
                    assert np.all(np.isnan(mins_n))
                    assert np.all(np.isnan(maxs_n))
                finally:
                    v_n.destroy()

            # 4. Mixed NaN, +-inf, finite across ranks
            arr_m = np.full((64, bs), 2.0 + rank, dtype=dtype)
            if rank == 0:
                arr_m[10, 1] = dtype(np.nan)
                arr_m[20, 0] = dtype(-np.inf)
            else:
                arr_m[5, 0] = dtype(np.inf)
                arr_m[7, 2] = dtype(-42.5)
            v_m = create_cuda_vec(64 * bs, comm=comm, block_size=bs)
            try:
                v_m.setArray(arr_m.ravel())
                v_m.norm()
                mins_m, maxs_m = vec_stride_minmax(v_m, block_size=bs)
                assert np.isneginf(mins_m[0]) and np.isposinf(maxs_m[0])
                assert np.isnan(mins_m[1]) and np.isnan(maxs_m[1])
                assert mins_m[2] == -42.5 and maxs_m[2] == 3.0
                for c in range(3, bs):
                    assert mins_m[c] == 2.0 and maxs_m[c] == 3.0
            finally:
                v_m.destroy()
        """,
    )


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
def test_mpi_overlap_zero_bc_and_ts_matscale(tmp_path: Path) -> None:
    """2-rank overlap with 0 BC DOFs on one rank plus TSProblem MatScale (incl. 0.0)."""
    _run_mpi_worker(
        tmp_path,
        "mpi_overlap_zero_bc_scale",
        """
        from __future__ import annotations

        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        msh = mesh.create_unit_square(comm, 12, 12, mesh.CellType.quadrilateral)
        tdim = msh.topology.dim
        fdim = tdim - 1
        msh.topology.create_connectivity(fdim, tdim)
        n_owned_cells = int(msh.topology.index_map(tdim).size_local)
        all_cells = np.arange(n_owned_cells, dtype=np.int32)
        all_tags = mesh.meshtags(msh, tdim, all_cells, np.ones(n_owned_cells, dtype=np.int32))
        dx_all = ufl.Measure("dx", domain=msh, subdomain_data=all_tags)

        V = fem.functionspace(msh, ("Lagrange", 2))
        n_owned = int(V.dofmap.index_map.size_local)

        # Pick a single owned DOF on rank 0 so rank 1 has strictly 0 BC DOFs
        bc_dofs = np.array([0], dtype=np.int32) if comm.rank == 0 else np.empty(0, dtype=np.int32)
        assert sorted(comm.allgather(int(bc_dofs.size))) == [0, 1]
        bcs = [fem.dirichletbc(np.float64(0.25), bc_dofs, V)]

        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        x = ufl.SpatialCoordinate(msh)
        a = ((1.0 + 0.3 * x[0]) * ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
        A_ref = fem_petsc.assemble_matrix(fem.form(a), bcs=bcs)
        A_ref.assemble()
        rng = np.random.default_rng(77 + comm.rank)
        x_arr = rng.standard_normal(n_owned)
        y0_arr = rng.standard_normal(n_owned)
        x_ref = A_ref.createVecRight()
        y_ref = A_ref.createVecLeft()
        ya_ref = A_ref.createVecLeft()
        x_ref.setArray(x_arr)
        ya_ref.setArray(y0_arr)
        A_ref.mult(x_ref, y_ref)
        A_ref.multAdd(x_ref, ya_ref, ya_ref)

        with cdx.mat_shell(a, bcs=bcs, compile_options=opts, warn_on_spills=False) as sh:
            assert sh._use_overlap
            x_g, y_g = sh.create_vecs()
            ya_g = sh.create_vecs()[1]
            x_g.setArray(x_arr)
            ya_g.setArray(y0_arr)
            sh.mat.mult(x_g, y_g)
            sh.mat.multAdd(x_g, ya_g, ya_g)
            np.testing.assert_allclose(
                y_g.getArray(readonly=True), y_ref.getArray(readonly=True), rtol=1e-11, atol=1e-12
            )
            np.testing.assert_allclose(
                ya_g.getArray(readonly=True), ya_ref.getArray(readonly=True), rtol=1e-11, atol=1e-12
            )
            x_g.destroy()
            y_g.destroy()
            ya_g.destroy()
        x_ref.destroy()
        y_ref.destroy()
        ya_ref.destroy()
        A_ref.destroy()

        # Overlapped SNES solve with 0 BC DOFs on rank 1
        def _solve_snes(meas) -> np.ndarray:
            uh = fem.Function(V)
            f_src = 1.0 + ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1])
            F_nl = (
                (1.0 + 0.2 * uh * uh) * ufl.inner(ufl.grad(uh), ufl.grad(v))
                + uh * v
                - f_src * v
            ) * meas
            with cdx.NonlinearProblem(
                F_nl,
                uh,
                bcs=bcs,
                petsc_options={
                    "snes_type": "newtonls",
                    "snes_rtol": 1e-11,
                    "ksp_type": "cg",
                    "pc_type": "jacobi",
                    "ksp_rtol": 1e-12,
                },
                compile_options=opts,
                warn_on_spills=False,
            ) as prob:
                assert prob.problem._use_overlap is (meas is ufl.dx)
                prob.solve()
                assert prob.snes.getConvergedReason() > 0
            return uh.x.array[:n_owned].copy()

        s_ref = _solve_snes(dx_all(1))
        s_ov = _solve_snes(ufl.dx)
        diff_s = s_ov - s_ref
        rel_s = np.sqrt(comm.allreduce(float(np.dot(diff_s, diff_s)), op=MPI.SUM)) / max(
            np.sqrt(comm.allreduce(float(np.dot(s_ref, s_ref)), op=MPI.SUM)), 1e-30
        )
        assert rel_s < 1e-10, f"SNES zero-BC overlap rel_err={rel_s:.3e}"

        # Overlapped TSProblem BDF2 + MatScale (including scale=0.0 with BlockJacobiPC)
        def _solve_ts(meas, check_scale: bool = False) -> np.ndarray:
            uh = fem.Function(V)
            udot = fem.Function(V)
            uh.interpolate(lambda xx: np.sin(np.pi * xx[0]) * np.sin(np.pi * xx[1]))
            F_ts = (
                udot * v + (0.05 + 0.02 * uh * uh) * ufl.inner(ufl.grad(uh), ufl.grad(v))
            ) * meas
            with cdx.ts_problem(
                F_ts,
                uh,
                udot,
                bcs=bcs,
                ts_type="bdf",
                bdf_order=2,
                adapt_type="none",
                compile_options=opts,
                warn_on_spills=False,
            ) as tsp:
                assert tsp._use_overlap is (meas is ufl.dx)
                tsp.snes.setTolerances(rtol=1e-11, atol=1e-14)
                ksp = tsp.snes.getKSP()
                ksp.setType("gmres")
                ksp.getPC().setType("jacobi")
                ksp.setTolerances(rtol=1e-12, atol=1e-14)
                u_vec = tsp.create_vec()
                cdx.function_to_cuda_vec(uh, u_vec)
                tsp.ts.setTime(0.0)
                tsp.ts.setTimeStep(0.02)
                tsp.ts.setMaxSteps(3)
                tsp.ts.solve(u_vec)
                cdx.cuda_vec_to_function(u_vec, uh)
                if check_scale:
                    dx_v = tsp.create_vec()
                    y0_v = tsp.create_vec()
                    ys_v = tsp.create_vec()
                    dx_v.setArray(x_arr)
                    J = tsp._ijac_mat
                    J.mult(dx_v, y0_v)
                    y0 = y0_v.getArray(readonly=True).copy()

                    J.scale(3.5)
                    J.mult(dx_v, ys_v)
                    np.testing.assert_allclose(
                        ys_v.getArray(readonly=True), 3.5 * y0, rtol=1e-11, atol=1e-12
                    )

                    J.scale(-2.0)
                    J.mult(dx_v, ys_v)
                    np.testing.assert_allclose(
                        ys_v.getArray(readonly=True), -7.0 * y0, rtol=1e-11, atol=1e-12
                    )

                    bj = tsp.attach_block_jacobi(tsp.snes.getKSP().getPC())
                    J.scale(0.0)
                    assert bj._inv_scale == 0.0
                    ys_v.set(123.0)
                    J.mult(dx_v, ys_v)
                    np.testing.assert_array_equal(ys_v.getArray(readonly=True), 0.0)

                    # Guard against custom-space dynamic coefficients under overlap
                    from cufem.petsc import create_cuda_vec

                    bad_vec = create_cuda_vec(
                        n_owned + 1, global_size=None, comm=comm, block_size=1
                    )
                    try:
                        b_int, b_bnd = tsp._get_bound_ijac_overlap()
                        try:
                            tsp._halo.execute_overlapped(
                                b_int,
                                b_bnd,
                                ys_v,
                                dyn_global_vecs={0: bad_vec},
                            )
                            raise AssertionError(
                                "Expected ValueError for mismatched dyn_global_vecs"
                            )
                        except ValueError as exc:
                            assert "dyn_global_vecs" in str(exc), str(exc)
                    finally:
                        bad_vec.destroy()

                    dx_v.destroy()
                    y0_v.destroy()
                    ys_v.destroy()
                u_vec.destroy()
            return uh.x.array[:n_owned].copy()

        t_ref = _solve_ts(dx_all(1))
        t_ov = _solve_ts(ufl.dx, check_scale=True)
        diff_t = t_ov - t_ref
        rel_t = np.sqrt(comm.allreduce(float(np.dot(diff_t, diff_t)), op=MPI.SUM)) / max(
            np.sqrt(comm.allreduce(float(np.dot(t_ref, t_ref)), op=MPI.SUM)), 1e-30
        )
        assert rel_t < 1e-10, f"TS zero-BC overlap rel_err={rel_t:.3e}"
        """,
    )


@pytest.mark.dolfinx
@pytest.mark.gpu
@pytest.mark.petsc
def test_mpi_pmultigrid_petsc_options(tmp_path: Path) -> None:
    """Verify 2-GPU MPI PMultigrid applies mg_levels/mg_coarse petsc_options without clobber."""
    _run_mpi_worker(
        tmp_path,
        "mpi_pmultigrid_petsc_options",
        """
        from __future__ import annotations

        import shutil
        import tempfile
        from pathlib import Path

        import numpy as np
        import ufl
        from dolfinx import fem, mesh
        from dolfinx.fem import petsc as fem_petsc
        from mpi4py import MPI
        from petsc4py import PETSc

        import cufem.dolfinx as cdx
        from cufem import CompileOptions

        comm = MPI.COMM_WORLD
        assert comm.size == 2
        opts = CompileOptions()

        msh = mesh.create_box(
            comm,
            [np.array([0.0, 0.0, 0.0]), np.array([4.0, 1.0, 1.0])],
            [8, 2, 2],
            mesh.CellType.hexahedron,
        )
        fdim = 2
        msh.topology.create_connectivity(fdim, 3)
        V1 = fem.functionspace(msh, ("Lagrange", 1, (3,)))
        V2 = fem.functionspace(msh, ("Lagrange", 2, (3,)))
        n_owned = int(V2.dofmap.index_map.size_local) * int(V2.dofmap.bs)

        def _elast(V: fem.FunctionSpace) -> ufl.Form:
            u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
            eps = ufl.sym(ufl.grad(u))
            sigma = 2.0 * eps + 1.25 * ufl.tr(eps) * ufl.Identity(3)
            return ufl.inner(sigma, ufl.grad(v)) * ufl.dx

        a1, a2 = _elast(V1), _elast(V2)
        L2 = (
            ufl.inner(
                fem.Constant(msh, np.array([0.0, 0.0, -0.05], dtype=np.float64)),
                ufl.TestFunction(V2),
            )
            * ufl.dx
        )
        cf = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0.0))
        u_zero = np.zeros(3, dtype=np.float64)
        bcs1 = [fem.dirichletbc(u_zero, fem.locate_dofs_topological(V1, fdim, cf), V1)]
        bcs2 = [fem.dirichletbc(u_zero, fem.locate_dofs_topological(V2, fdim, cf), V2)]

        rbm = []
        for k in range(3):
            fn = fem.Function(V1)

            def _trans(x: np.ndarray, _k: int = k) -> np.ndarray:
                out = np.zeros((3, x.shape[1]), dtype=np.float64)
                out[_k] = 1.0
                return out

            fn.interpolate(_trans)
            rbm.append(fn)
        for expr in (
            lambda x: np.vstack([np.zeros_like(x[0]), -x[2], x[1]]),
            lambda x: np.vstack([x[2], np.zeros_like(x[0]), -x[0]]),
            lambda x: np.vstack([-x[1], x[0], np.zeros_like(x[0])]),
        ):
            fn = fem.Function(V1)
            fn.interpolate(expr)
            rbm.append(fn)
        for bc in bcs1:
            dr, _ = bc.dof_indices()
            for fn in rbm:
                fn.x.array[dr] = 0.0
        for fn in rbm:
            fn.x.scatter_forward()

        u_ref = fem_petsc.LinearProblem(
            a2,
            L2,
            bcs=bcs2,
            petsc_options={"ksp_type": "cg", "pc_type": "gamg", "ksp_rtol": 1e-12},
            petsc_options_prefix="ref_pmg_opts_",
        ).solve()

        prefix = "mpi_pmg_opts_"
        petsc_opts = PETSc.Options()
        # Omit pc_type so LinearProblem sets mpi_pmg_opts_pc_type = "jacobi"
        with cdx.LinearProblem(
            a2,
            L2,
            bcs=bcs2,
            petsc_options={"ksp_type": "cg", "ksp_rtol": 1e-10, "ksp_atol": 1e-13},
            petsc_options_prefix=prefix,
            compile_options=opts,
            warn_on_spills=False,
        ) as prob:
            with cdx.p_multigrid(
                [a1, a2],
                [V1, V2],
                bcs=[bcs1, bcs2],
                fine_shell=prob.shell,
                assemble_coarse=True,
                smoother_pc_type="block_jacobi",
                coarse_pc_type="gamg",
                coarse_near_nullspace=rbm,
                petsc_options={
                    "mg_levels_ksp_max_it": 3,
                    "mg_coarse_mg_levels_ksp_max_it": 1,
                    "mg_coarse_pc_gamg_threshold": 0.03,
                    "mg_coarse_pc_gamg_coarse_eq_limit": 50,
                },
                compile_options=opts,
                warn_on_spills=False,
            ) as pmg:
                pc = prob.ksp.getPC()
                pmg.configure_pc(pc)
                # Assertions BEFORE solve
                assert str(pc.getType()).lower() == "mg"
                assert int(pc.getMGSmoother(1).getTolerances()[3]) == 3, (
                    pc.getMGSmoother(1).getTolerances()
                )
                assert str(pc.getMGSmoother(1).getPC().getType()).lower() == "python"
                assert str(pc.getMGCoarseSolve().getPC().getType()).lower() == "gamg"

                u_gpu = prob.solve()
                # Assertions AFTER solve
                assert str(pc.getType()).lower() == "mg"
                assert int(pc.getMGSmoother(1).getTolerances()[3]) == 3, (
                    pc.getMGSmoother(1).getTolerances()
                )
                assert str(pc.getMGSmoother(1).getPC().getType()).lower() == "python"
                assert str(pc.getMGCoarseSolve().getPC().getType()).lower() == "gamg"
                assert prob.ksp.getConvergedReason() > 0
                assert prob.ksp.getIterationNumber() <= 35, prob.ksp.getIterationNumber()

                vdir = tempfile.mkdtemp(prefix="cufem_pmg_view_") if comm.rank == 0 else None
                vdir = comm.bcast(vdir, root=0)
                vpath = str(Path(vdir) / "kspview.txt")
                try:
                    viewer = PETSc.Viewer().createASCII(vpath, comm=comm)
                    prob.ksp.view(viewer)
                    viewer.destroy()
                    comm.Barrier()
                    if comm.rank == 0:
                        vtxt = Path(vpath).read_text()
                        coarse_idx = vtxt.find("Coarse grid solver -- level 0")
                        assert coarse_idx >= 0, "Missing coarse GAMG section in ksp.view()"
                        coarse_txt = vtxt[coarse_idx:]
                        assert "0.03" in coarse_txt, coarse_txt[:800]
                        assert "maximum iterations=1" in coarse_txt, coarse_txt[:1500]
                finally:
                    comm.Barrier()
                    if comm.rank == 0 and vdir is not None:
                        shutil.rmtree(vdir, ignore_errors=True)

            # Confirm pmg.destroy() cleaned up all applied option keys (including GAMG defaults)
            for k in (
                f"{prefix}mg_levels_ksp_max_it",
                f"{prefix}mg_coarse_mg_levels_ksp_max_it",
                f"{prefix}mg_coarse_pc_gamg_threshold",
                f"{prefix}mg_coarse_pc_gamg_coarse_eq_limit",
                f"{prefix}mg_coarse_pc_gamg_process_eq_limit",
            ):
                assert k not in petsc_opts, f"Stale PETSc option remained: {k}"

            diff = u_gpu.x.array[:n_owned] - u_ref.x.array[:n_owned]
            ref = u_ref.x.array[:n_owned]
            rel_err = np.sqrt(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM)) / max(
                np.sqrt(comm.allreduce(float(np.dot(ref, ref)), op=MPI.SUM)), 1e-30
            )
            assert rel_err < 1e-8, f"PMultigrid petsc_options MPI rel_err={rel_err:.3e}"
        """,
    )
