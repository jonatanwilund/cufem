"""Canonical 3D PMultigrid linear elasticity scaling benchmark (MPI + GH200/CUDA).

Matches the cantilevered 3D linear elasticity setup (``[0, 4] x [0, 1] x [0, 1]``,
``[4n, n, n]`` hexes, vector ``Lagrange(p, (3,))``, ``mu=1.0, lam=1.25``, clamped at
``x=0``, end shear traction on ``x=4``, BC-zeroed rigid-body near-nullspace, and
2-level ``[Q1, Qp]`` ``PMultigrid`` with assembled ``PCGAMG`` coarse solve).

Examples:
    # Single-GPU Q3 n=32 baseline with component split and kernel stats
    python benchmarks/pmg_elasticity_scaling.py --n 32 --degree 3 --split --kernel-stats

    # 4-GPU strong-scaling run with JSON output
    mpirun -n 4 python benchmarks/pmg_elasticity_scaling.py \
        --n 32 --degree 3 --split --kernel-stats --json out.json

    # Alternate Krylov/PC for mixed-precision comparisons
    mpirun -n 4 python benchmarks/pmg_elasticity_scaling.py --n 32 --degree 3 --ksp fgmres
"""

from __future__ import annotations

import argparse
import contextlib
import json
import socket
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import dolfinx
import numpy as np
import ufl
from dolfinx import fem, mesh
from mpi4py import MPI

import cufem
import cufem.dolfinx as cdx
from cufem.cufc.jit.introspection import KernelStats, get_device_info
from cufem.petsc.vec_interop import _import_petsc


def _stress(w: Any, mu: float, lam: float) -> Any:
    eps = ufl.sym(ufl.grad(w))
    return 2.0 * mu * eps + lam * ufl.tr(eps) * ufl.Identity(3)


def _rigid_body_modes_3d(V: Any, bcs: list[Any] | None = None) -> list[Any]:
    modes = []
    for k in range(3):
        fn = fem.Function(V)

        def _trans(x: Any, _k: int = k) -> Any:
            out = np.zeros((3, x.shape[1]), dtype=np.float64)
            out[_k] = 1.0
            return out

        fn.interpolate(_trans)
        modes.append(fn)
    rot_specs = (
        lambda x: np.vstack([np.zeros_like(x[0]), -x[2], x[1]]),
        lambda x: np.vstack([x[2], np.zeros_like(x[0]), -x[0]]),
        lambda x: np.vstack([-x[1], x[0], np.zeros_like(x[0])]),
    )
    for fn_expr in rot_specs:
        fn = fem.Function(V)
        fn.interpolate(fn_expr)
        modes.append(fn)
    if bcs:
        for bc in bcs:
            dofs_raw, _ = bc.dof_indices()
            for fn in modes:
                fn.x.array[dofs_raw] = 0.0
        for fn in modes:
            fn.x.scatter_forward()
    return modes


def _build_problem(n: int, degree: int) -> dict[str, Any]:
    length = 4.0
    width = 1.0
    msh = mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0, 0.0]), np.array([length, width, width])],
        [4 * n, n, n],
        mesh.CellType.hexahedron,
    )
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("Lagrange", degree, (3,)))
    mu = 1.0
    lam = 1.25

    end_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], length))
    end_vals = np.full(end_facets.size, 1, dtype=np.int32)
    order = np.argsort(end_facets)
    facet_tags = mesh.meshtags(msh, fdim, end_facets[order].astype(np.int32), end_vals[order])
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

    f_body = fem.Constant(msh, np.array([0.0, 0.0, -0.05], dtype=np.float64))
    t_end = fem.Constant(msh, np.array([0.0, 0.0, -0.02], dtype=np.float64))

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(_stress(u, mu, lam), ufl.grad(v)) * ufl.dx
    L = ufl.inner(f_body, v) * ufl.dx + ufl.inner(t_end, v) * ds(1)

    clamp_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0.0))
    clamp_dofs = fem.locate_dofs_topological(V, fdim, clamp_facets)
    u_zero = np.zeros(3, dtype=np.float64)
    bcs = [fem.dirichletbc(u_zero, clamp_dofs, V)]

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local) * int(V.dofmap.bs), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "a": a,
        "L": L,
        "bcs": bcs,
        "clamp_facets": clamp_facets,
        "fdim": fdim,
        "mu": mu,
        "lam": lam,
        "degree": degree,
        "n_cells": n_cells,
        "n_dofs": n_dofs,
    }


def _sync_time(fn: Callable[[], None], dev: Any, comm: Any) -> float:
    dev.sync()
    comm.Barrier()
    t0 = time.perf_counter()
    fn()
    dev.sync()
    comm.Barrier()
    dt = time.perf_counter() - t0
    return float(comm.allreduce(dt, op=MPI.MAX))


def _bench_component(
    fn: Callable[[], None],
    dev: Any,
    comm: Any,
    *,
    warmup: int = 2,
    repeats: int = 5,
) -> float:
    for _ in range(warmup):
        fn()
    dev.sync()
    comm.Barrier()
    samples_ms = [_sync_time(fn, dev, comm) * 1e3 for _ in range(repeats)]
    return float(statistics.median(samples_ms))


def _stats_dict(label: str, stats: KernelStats) -> dict[str, Any]:
    return {
        "label": label,
        "name": stats.name,
        "block_size": int(stats.block_size),
        "num_regs": int(stats.num_regs),
        "shared_size_bytes": int(stats.shared_size_bytes),
        "local_size_bytes": int(stats.local_size_bytes),
        "theoretical_occupancy": float(stats.theoretical_occupancy),
    }


def _collect_kernel_stats(prob: Any, pmg: Any | None) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    records.append(_stats_dict("fine_action", prob.shell.action_op.compiled.stats))
    bj = prob.shell._block_jacobi_pc
    if bj is not None:
        records.append(_stats_dict("block_diag_asm", bj.block_diag_op.compiled.stats))
        records.append(_stats_dict("block_diag_inv", bj._invert_ker.stats))
        records.append(_stats_dict("block_diag_apply", bj._apply_ker.stats))
    if pmg is not None and pmg.transfers:
        tr = pmg.transfers[-1]
        records.append(_stats_dict("p_prolong", tr.prolong_kernel.stats))
        records.append(_stats_dict("p_restrict", tr.restrict_kernel.stats))
    return records


def _run_split(
    prob: Any,
    pmg: Any | None,
    dev: Any,
    comm: Any,
) -> dict[str, float]:
    x_f, y_f = prob.shell.create_vecs()
    x_c = y_c = None
    try:
        x_f.set(1.0)
        fine_mm = _bench_component(lambda: prob.shell.mat.mult(x_f, y_f), dev, comm)
        if pmg is not None:
            pc = prob.ksp.getPC()
            smoother = pc.getMGSmoother(1)
            smoother_pc = smoother.getPC()
            coarse_ksp = pc.getMGCoarseSolve()
            x_c, y_c = pmg.coarse_mat.createVecs()
            x_c.set(1.0)

            def _run_sm() -> None:
                y_f.zeroEntries()
                smoother.solve(x_f, y_f)

            def _run_gamg() -> None:
                y_c.zeroEntries()
                coarse_ksp.solve(x_c, y_c)

            fine_bj = _bench_component(lambda: smoother_pc.apply(x_f, y_f), dev, comm)
            fine_sm = _bench_component(_run_sm, dev, comm)
            r_ms = _bench_component(
                lambda: pmg.transfers[-1].mat.multTranspose(x_f, y_c), dev, comm
            )
            p_ms = _bench_component(lambda: pmg.transfers[-1].mat.mult(x_c, y_f), dev, comm)
            gamg_ms = _bench_component(_run_gamg, dev, comm)
            recon = 2.0 * fine_mm + 2.0 * fine_sm + r_ms + p_ms + gamg_ms
            return {
                "fine_mm_ms": fine_mm,
                "fine_bj_ms": fine_bj,
                "fine_sm_ms": fine_sm,
                "r_ms": r_ms,
                "p_ms": p_ms,
                "gamg_ms": gamg_ms,
                "recon_ms": recon,
            }
        pc = prob.ksp.getPC()
        fine_bj = _bench_component(lambda: pc.apply(x_f, y_f), dev, comm)
        return {
            "fine_mm_ms": fine_mm,
            "fine_bj_ms": fine_bj,
            "recon_ms": fine_mm + fine_bj,
        }
    finally:
        x_f.destroy()
        y_f.destroy()
        if x_c is not None:
            x_c.destroy()
        if y_c is not None:
            y_c.destroy()


def _print_markdown(payload: dict[str, Any]) -> None:
    s = payload["summary"]
    print(
        "| Case | DOFs | GPUs | KSP/PC | Its | Reason | Build (s) | Solve (s) | ms/iter | MDOFs/s |"
    )
    print("|---|---:|---:|---|---:|---:|---:|---:|---:|---:|")
    print(
        f"| `{s['case']}` | {s['dofs']:,} | {s['gpus']} | `{s['ksp_pc']}` "
        f"| {s['its']} | {s['reason']} | {s['build_s']:.3f} | {s['solve_s']:.4f} "
        f"| {s['ms_per_iter']:.3f} | {s['mdofs_s']:.2f} |"
    )

    split = payload.get("split")
    if split is not None:
        print()
        if "gamg_ms" in split:
            recon = max(split["recon_ms"], 1e-12)
            fine_pct = 100.0 * (2.0 * split["fine_mm_ms"] + 2.0 * split["fine_sm_ms"]) / recon
            xfer_pct = 100.0 * (split["r_ms"] + split["p_ms"]) / recon
            gamg_pct = 100.0 * split["gamg_ms"] / recon
            print(
                "| fine_mm (ms) | fine_bj (ms) | fine_sm (ms) | R (ms) | P (ms) "
                "| gamg (ms) | recon (ms) | fine% / xfer% / gamg% |"
            )
            print("|---:|---:|---:|---:|---:|---:|---:|---|")
            print(
                f"| {split['fine_mm_ms']:.3f} | {split['fine_bj_ms']:.3f} "
                f"| {split['fine_sm_ms']:.3f} | {split['r_ms']:.3f} | {split['p_ms']:.3f} "
                f"| {split['gamg_ms']:.3f} | {split['recon_ms']:.3f} "
                f"| {fine_pct:.1f}% / {xfer_pct:.1f}% / {gamg_pct:.1f}% |"
            )
        else:
            print("| fine_mm (ms) | fine_bj (ms) | recon (ms) |")
            print("|---:|---:|---:|")
            print(
                f"| {split['fine_mm_ms']:.3f} | {split['fine_bj_ms']:.3f} "
                f"| {split['recon_ms']:.3f} |"
            )

    kstats = payload.get("kernel_stats")
    if kstats:
        print()
        print("| Kernel | Symbol | Block | Regs | Shared (B) | Local (B) | Occ (%) |")
        print("|---|---|---:|---:|---:|---:|---:|")
        for k in kstats:
            print(
                f"| `{k['label']}` | `{k['name']}` | {k['block_size']} | {k['num_regs']} "
                f"| {k['shared_size_bytes']:,} | {k['local_size_bytes']} "
                f"| {k['theoretical_occupancy'] * 100.0:.1f} |"
            )


def run(args: argparse.Namespace) -> None:
    if args.pc == "pmg" and args.degree < 2:
        raise ValueError("p-multigrid (--pc pmg) requires --degree >= 2.")
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1.")
    if args.warmup < 0:
        raise ValueError("--warmup must be >= 0.")

    comm = MPI.COMM_WORLD
    rank = comm.rank
    PETSc = _import_petsc()

    problem = _build_problem(args.n, args.degree)
    u_gpu = fem.Function(problem["V"], name="u")
    ksp_opts: dict[str, Any] = {
        "ksp_type": args.ksp,
        "ksp_rtol": args.rtol,
        "ksp_atol": args.atol,
        "ksp_max_it": args.max_it,
    }

    pmg: Any | None = None
    with contextlib.ExitStack() as stack:
        t_build0 = time.perf_counter()
        prob = stack.enter_context(
            cdx.LinearProblem(
                problem["a"],
                problem["L"],
                bcs=problem["bcs"],
                u=u_gpu,
                petsc_options=ksp_opts,
                warn_on_spills=True,
            )
        )
        dev = prob.shell.mesh.device
        if args.pc == "block_jacobi":
            prob.shell.attach_block_jacobi(prob.ksp.getPC())
        else:
            msh = problem["msh"]
            mu, lam = problem["mu"], problem["lam"]
            clamp_facets, fdim = problem["clamp_facets"], problem["fdim"]
            V_c = fem.functionspace(msh, ("Lagrange", 1, (3,)))
            uc, vc = ufl.TrialFunction(V_c), ufl.TestFunction(V_c)
            a_c = ufl.inner(_stress(uc, mu, lam), ufl.grad(vc)) * ufl.dx
            dofs_c = fem.locate_dofs_topological(V_c, fdim, clamp_facets)
            bcs_c = [fem.dirichletbc(np.zeros(3, dtype=np.float64), dofs_c, V_c)]
            rbm = _rigid_body_modes_3d(V_c, bcs=bcs_c)
            pmg = stack.enter_context(
                cdx.p_multigrid(
                    [a_c, problem["a"]],
                    [V_c, problem["V"]],
                    bcs=[bcs_c, problem["bcs"]],
                    fine_shell=prob.shell,
                    assemble_coarse=True,
                    smoother_its=args.smoother_its,
                    smoother_pc_type="block_jacobi",
                    coarse_pc_type="gamg",
                    coarse_near_nullspace=rbm,
                    warn_on_spills=True,
                )
            )
            pmg.configure_pc(prob.ksp.getPC())
        prob.ksp.setUp()
        dev.sync()
        comm.Barrier()
        build_s = float(comm.allreduce(time.perf_counter() - t_build0, op=MPI.MAX))

        # Warmup (first prob.solve() populates lifted b_vec on GPU)
        if args.warmup >= 1:
            prob.solve()
            for _ in range(args.warmup - 1):
                prob.x_vec.zeroEntries()
                prob.ksp.solve(prob.b_vec, prob.x_vec)
            dev.sync()
            comm.Barrier()

        # Clean timed end-to-end solves (no per-component syncs)
        solve_times: list[float] = []
        for _ in range(args.repeats):
            if args.warmup >= 1:

                def _solve_once() -> None:
                    prob.x_vec.zeroEntries()
                    prob.ksp.solve(prob.b_vec, prob.x_vec)

                solve_times.append(_sync_time(_solve_once, dev, comm))
            else:
                solve_times.append(_sync_time(prob.solve, dev, comm))

        solve_s = float(statistics.median(solve_times))
        its = int(prob.ksp.getIterationNumber())
        reason = int(prob.ksp.getConvergedReason())
        n_dofs = int(problem["n_dofs"])
        ms_per_iter = (solve_s / max(its, 1)) * 1e3
        mdofs_s = (n_dofs / max(solve_s, 1e-12)) / 1e6

        split = _run_split(prob, pmg, dev, comm) if args.split else None
        kstats = _collect_kernel_stats(prob, pmg) if (args.kernel_stats and rank == 0) else None
        dev_id = int(prob.shell.mesh.device_id)

    if rank == 0:
        dev_info = get_device_info(dev_id)
        petsc_ver = ".".join(str(x) for x in PETSc.Sys.getVersion())
        pc_label = f"pmg(s{args.smoother_its})" if args.pc == "pmg" else "block_jacobi"
        payload: dict[str, Any] = {
            "meta": {
                "cufem_version": cufem.__version__,
                "hostname": socket.gethostname(),
                "device_name": dev_info.name,
                "device_arch": f"sm_{dev_info.arch}",
                "petsc_version": petsc_ver,
                "dolfinx_version": dolfinx.__version__,
            },
            "config": {
                "n": args.n,
                "degree": args.degree,
                "n_cells": int(problem["n_cells"]),
                "pc": args.pc,
                "ksp": args.ksp,
                "smoother_its": args.smoother_its,
                "rtol": args.rtol,
                "atol": args.atol,
                "max_it": args.max_it,
                "warmup": args.warmup,
                "repeats": args.repeats,
            },
            "summary": {
                "case": f"Q{args.degree} n={args.n}",
                "dofs": n_dofs,
                "gpus": int(comm.size),
                "ksp_pc": f"{args.ksp}/{pc_label}",
                "its": its,
                "reason": reason,
                "build_s": build_s,
                "solve_s": solve_s,
                "solve_times_s": solve_times,
                "ms_per_iter": ms_per_iter,
                "mdofs_s": mdofs_s,
            },
            "split": split,
            "kernel_stats": kstats,
        }
        _print_markdown(payload)
        if args.json:
            out_path = Path(args.json)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Canonical 3D cantilevered linear elasticity PMultigrid scaling benchmark."
    )
    parser.add_argument("--n", type=int, default=32, help="Mesh parameter ([4n, n, n] hexes)")
    parser.add_argument("--degree", type=int, default=3, help="Polynomial degree (Q_p)")
    parser.add_argument(
        "--pc",
        choices=["pmg", "block_jacobi"],
        default="pmg",
        help="Preconditioner type",
    )
    parser.add_argument(
        "--ksp",
        choices=["cg", "fcg", "fgmres"],
        default="cg",
        help="Outer Krylov solver",
    )
    parser.add_argument("--smoother-its", type=int, default=2, help="PMG Chebyshev smoother iters")
    parser.add_argument("--rtol", type=float, default=1e-8, help="Relative Krylov tolerance")
    parser.add_argument("--atol", type=float, default=1e-12, help="Absolute Krylov tolerance")
    parser.add_argument("--max-it", type=int, default=500, help="Maximum Krylov iterations")
    parser.add_argument("--warmup", type=int, default=1, help="Warmup solves before timing")
    parser.add_argument("--repeats", type=int, default=3, help="Timed solves (median reported)")
    parser.add_argument(
        "--split",
        action="store_true",
        help="Run a separate GPU-synced component split pass after timed solves",
    )
    parser.add_argument(
        "--kernel-stats",
        action="store_true",
        help="Print kernel regs/smem/local/occupancy stats on rank 0",
    )
    parser.add_argument(
        "--json",
        type=str,
        default=None,
        metavar="PATH",
        help="Write structured JSON results on rank 0",
    )
    run(parser.parse_args())


if __name__ == "__main__":
    main()
