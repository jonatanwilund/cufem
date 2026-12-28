"""2D SIPG Discontinuous Galerkin Poisson example (cufem vs. DOLFINx).

Demonstrates discontinuous Galerkin spaces (``DG``), interior facet integrals (``dS``)
with ``GhostMode.shared_facet`` for multi-GPU MPI, Nitsche exterior boundary enforcement
(``ds``), cell-local ``CellDiameter`` penalty scaling, non-atomic DG scatter, and
optional ADIOS2 VTX output.

Examples:
    # 2D DG2 quadrilateral SIPG solve on GPU (default)
    python examples/sipg_dg_poisson.py --n 16 --degree 2

    # Compare cufem GPU vs. plain DOLFINx
    python examples/sipg_dg_poisson.py --n 12 --degree 2 --backend both

    # Multi-GPU MPI comparison (uses GhostMode.shared_facet automatically)
    mpirun -n 2 python examples/sipg_dg_poisson.py --n 12 --degree 2 --backend both
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import ufl
from dolfinx import fem, io, mesh
from mpi4py import MPI


def _rel_and_max_error(comm: Any, V: Any, u_a: Any, u_b: Any) -> tuple[float, float]:
    n_owned = int(V.dofmap.index_map.size_local) * int(V.dofmap.bs)
    diff = u_a.x.array[:n_owned] - u_b.x.array[:n_owned]
    ref = u_b.x.array[:n_owned]
    local_max = float(np.max(np.abs(diff))) if n_owned > 0 else 0.0
    max_err = float(comm.allreduce(local_max, op=MPI.MAX))
    diff_sq = float(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM))
    ref_sq = float(comm.allreduce(float(np.dot(ref, ref)), op=MPI.SUM))
    rel_err = float(np.sqrt(diff_sq) / max(np.sqrt(ref_sq), 1e-30))
    return rel_err, max_err


def build_problem(
    n: int = 16,
    degree: int = 2,
    cell_type: str = "quadrilateral",
) -> dict[str, Any]:
    """Construct the shared 2D SIPG DG Poisson problem with shared-facet ghosts."""
    ct_map = {
        "quadrilateral": mesh.CellType.quadrilateral,
        "triangle": mesh.CellType.triangle,
    }
    if cell_type not in ct_map:
        raise ValueError(f"Invalid cell_type={cell_type!r}; use quadrilateral or triangle.")

    msh = mesh.create_unit_square(
        MPI.COMM_WORLD, n, n, ct_map[cell_type], ghost_mode=mesh.GhostMode.shared_facet
    )
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("DG", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    normal = ufl.FacetNormal(msh)
    h = ufl.CellDiameter(msh)
    alpha = fem.Constant(msh, np.float64(12.0 * degree * (degree + 1)))

    u_ex = ufl.sin(np.pi * x[0]) * ufl.sin(np.pi * x[1]) + 0.3 * x[0] * x[0] * x[1]
    f_rhs = -ufl.div(ufl.grad(u_ex))

    q_deg = max(2 * degree + 2, 4)
    dx_q = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": q_deg})
    dS_q = ufl.Measure("dS", domain=msh, metadata={"quadrature_degree": q_deg})
    ds_q = ufl.Measure("ds", domain=msh, metadata={"quadrature_degree": q_deg})

    a_sipg = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_q
        - ufl.inner(ufl.avg(ufl.grad(u)), ufl.jump(v, normal)) * dS_q
        - ufl.inner(ufl.jump(u, normal), ufl.avg(ufl.grad(v))) * dS_q
        + (alpha / ufl.avg(h)) * ufl.inner(ufl.jump(u), ufl.jump(v)) * dS_q
        - ufl.dot(ufl.grad(u), normal) * v * ds_q
        - ufl.dot(ufl.grad(v), normal) * u * ds_q
        + (alpha / h) * u * v * ds_q
    )
    L_sipg = (
        f_rhs * v * dx_q
        + (-ufl.dot(ufl.grad(v), normal) * u_ex + (alpha / h) * u_ex * v) * ds_q
    )

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "a": a_sipg,
        "L": L_sipg,
        "u_ex": u_ex,
        "dx_q": dx_q,
        "degree": degree,
        "cell_type": cell_type,
        "n_cells": n_cells,
        "n_dofs": n_dofs,
    }


def solve_cufem(
    problem: dict[str, Any],
    *,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Solve 2D SIPG DG Poisson GPU-resident via ``cufem.dolfinx.LinearProblem``."""
    import cufem.dolfinx as cdx

    u_gpu = fem.Function(problem["V"], name="u")
    t0 = time.perf_counter()
    with cdx.LinearProblem(
        problem["a"],
        problem["L"],
        bcs=[],
        u=u_gpu,
        petsc_options={
            "ksp_type": "cg",
            "pc_type": "jacobi",
            "ksp_rtol": 1e-12,
            "ksp_atol": 1e-14,
            "ksp_max_it": 4000,
        },
        compile_options=compile_options,
        warn_on_spills=warn_on_spills,
    ) as prob:
        t_compile = time.perf_counter() - t0
        t1 = time.perf_counter()
        prob.solve()
        t_solve = time.perf_counter() - t1
        its = int(prob.ksp.getIterationNumber())
        reason = int(prob.ksp.getConvergedReason())

    err_sq = float(
        cdx.assemble_scalar(
            (u_gpu - problem["u_ex"]) ** 2 * problem["dx_q"],
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    )
    return u_gpu, {
        "time_s": t_solve,
        "compile_s": t_compile,
        "its": its,
        "converged_reason": reason,
        "l2_exact_err": float(np.sqrt(max(err_sq, 0.0))),
    }


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Solve the exact same SIPG problem on CPU via ``dolfinx.fem.petsc.LinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    comm = problem["msh"].comm
    ref_opts: dict[str, Any] = (
        {"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-13, "ksp_max_it": 4000}
        if comm.size > 1
        else {"ksp_type": "preonly", "pc_type": "lu"}
    )
    t0 = time.perf_counter()
    ref_prob = fem_petsc.LinearProblem(
        problem["a"],
        problem["L"],
        bcs=[],
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_sipg_",
    )
    u_ref = ref_prob.solve()
    t_solve = time.perf_counter() - t0
    u_ref.name = "u"
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    err_loc = float(
        fem.assemble_scalar(fem.form((u_ref - problem["u_ex"]) ** 2 * problem["dx_q"]))
    )
    err_sq = float(comm.allreduce(err_loc, op=MPI.SUM))
    return u_ref, {
        "time_s": t_solve,
        "its": its,
        "converged_reason": reason,
        "l2_exact_err": float(np.sqrt(max(err_sq, 0.0))),
    }


def run(
    *,
    n: int = 16,
    degree: int = 2,
    cell_type: str = "quadrilateral",
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 2D SIPG DG Poisson example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, degree=degree, cell_type=cell_type)
    comm = problem["msh"].comm

    cufem_info: dict[str, Any] | None = None
    dolfinx_info: dict[str, Any] | None = None
    u_gpu = u_ref = None

    if backend in ("cufem", "both"):
        u_gpu, cufem_info = solve_cufem(
            problem, compile_options=compile_options, warn_on_spills=warn_on_spills
        )
    if backend in ("dolfinx", "both"):
        u_ref, dolfinx_info = solve_dolfinx(problem)

    rel_err: float | None = None
    max_err: float | None = None
    speedup: float | None = None
    if cufem_info is not None and dolfinx_info is not None:
        rel_err, max_err = _rel_and_max_error(comm, problem["V"], u_gpu, u_ref)
        speedup = dolfinx_info["time_s"] / max(cufem_info["time_s"], 1e-12)

    if output:
        u_out = u_gpu if u_gpu is not None else u_ref
        with io.VTXWriter(comm, output, [u_out], engine="BP4") as vtx:
            vtx.write(0.0)

    return {
        "name": "sipg_dg_poisson",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "degree": problem["degree"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "rel_err": rel_err,
        "max_err": max_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2D SIPG DG Poisson (cufem vs. DOLFINx)")
    parser.add_argument("--n", type=int, default=16, help="Mesh subdivisions per axis")
    parser.add_argument("--degree", type=int, default=2, help="DG polynomial degree")
    parser.add_argument(
        "--cell-type",
        choices=("quadrilateral", "triangle"),
        default="quadrilateral",
    )
    parser.add_argument(
        "--backend",
        choices=("cufem", "dolfinx", "both"),
        default="cufem",
        help="Solver backend to run",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional ADIOS2 VTX (.bp) output directory for the solution",
    )
    args = parser.parse_args()

    res = run(
        n=args.n,
        degree=args.degree,
        cell_type=args.cell_type,
        backend=args.backend,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"sipg_dg_poisson ({comm.size} rank(s)) | 2D {res['cell_type']} "
            f"DG{res['degree']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, CG its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"L2_ex={ci['l2_exact_err']:.3e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "CG+Jacobi" if comm.size > 1 else "LU"
            print(
                f"  dolfinx: {label}, reason={di['converged_reason']}, its={di['its']}, "
                f"solve={di['time_s']:.4f}s, L2_ex={di['l2_exact_err']:.3e}"
            )
        if res["rel_err"] is not None:
            print(
                f"  compare: rel_err={res['rel_err']:.3e}, max_err={res['max_err']:.3e}, "
                f"speedup={res['speedup']:.2f}x"
            )
        if args.output:
            print(f"  output:  {args.output}")

    if res["cufem"] is not None and res["cufem"]["converged_reason"] <= 0:
        raise SystemExit(f"cufem solve failed: reason={res['cufem']['converged_reason']}")
    if res["dolfinx"] is not None and res["dolfinx"]["converged_reason"] <= 0:
        raise SystemExit(f"dolfinx solve failed: reason={res['dolfinx']['converged_reason']}")
    if res["rel_err"] is not None and res["rel_err"] > 1e-9:
        raise SystemExit(f"Verification failed: rel_err={res['rel_err']:.3e}")


if __name__ == "__main__":
    main()
