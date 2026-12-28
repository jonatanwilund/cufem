"""2D real-valued indefinite Helmholtz example with shifted-Laplacian P (cufem vs. DOLFINx).

Demonstrates solving an indefinite PDE ``(-Delta - k^2) u = f`` with a separate positive
definite preconditioner form ``P = (grad(u), grad(v)) + k^2 (u, v)``, ``MINRES``,
inhomogeneous Dirichlet + homogeneous Neumann BCs, and optional ADIOS2 VTX output.

Examples:
    # 2D Q2 real Helmholtz solve on GPU (default)
    python examples/helmholtz.py --n 24 --k 5.0

    # Compare cufem GPU vs. plain DOLFINx
    python examples/helmholtz.py --n 16 --k 5.0 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/helmholtz.py --n 16 --k 5.0 --backend both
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
    n: int = 24,
    degree: int = 2,
    k: float = 5.0,
    cell_type: str = "quadrilateral",
) -> dict[str, Any]:
    """Construct the shared 2D real-valued Helmholtz standing-wave problem."""
    ct_map = {
        "quadrilateral": mesh.CellType.quadrilateral,
        "triangle": mesh.CellType.triangle,
    }
    if cell_type not in ct_map:
        raise ValueError(f"Invalid cell_type={cell_type!r}; use quadrilateral or triangle.")

    msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n, ct_map[cell_type])
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("Lagrange", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)
    k_c = fem.Constant(msh, np.float64(k))

    # u_ex = cos(k x) cos(pi y) satisfies (-Delta - k^2) u_ex = pi^2 u_ex
    # and homogeneous Neumann du/dy = 0 on y = 0 and y = 1.
    u_ex = ufl.cos(k_c * x[0]) * ufl.cos(np.pi * x[1])
    f_rhs = (np.pi**2) * u_ex

    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) - (k_c**2) * u * v) * ufl.dx
    P = (ufl.inner(ufl.grad(u), ufl.grad(v)) + (k_c**2) * u * v) * ufl.dx
    L = f_rhs * v * ufl.dx

    dir_facets = mesh.locate_entities_boundary(
        msh, fdim, lambda p: np.isclose(p[0], 0.0) | np.isclose(p[0], 1.0)
    )
    dir_dofs = fem.locate_dofs_topological(V, fdim, dir_facets)
    u_D = fem.Function(V)
    u_D.interpolate(lambda p: np.cos(k * p[0]) * np.cos(np.pi * p[1]))
    bcs = [fem.dirichletbc(u_D, dir_dofs)]

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "a": a,
        "P": P,
        "L": L,
        "u_ex": u_ex,
        "bcs": bcs,
        "k": k,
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
    """Solve real Helmholtz GPU-resident using ``LinearProblem(..., P=P)``."""
    import cufem.dolfinx as cdx

    u_gpu = fem.Function(problem["V"], name="u")
    t0 = time.perf_counter()
    with cdx.LinearProblem(
        problem["a"],
        problem["L"],
        P=problem["P"],
        bcs=problem["bcs"],
        u=u_gpu,
        petsc_options={
            "ksp_type": "minres",
            "pc_type": "jacobi",
            "ksp_rtol": 1e-12,
            "ksp_atol": 1e-14,
            "ksp_max_it": 2000,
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
            (u_gpu - problem["u_ex"]) ** 2 * ufl.dx,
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
    """Solve the exact same Helmholtz problem on CPU via ``dolfinx.fem.petsc.LinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    comm = problem["msh"].comm
    ref_opts: dict[str, Any] = (
        {"ksp_type": "minres", "pc_type": "jacobi", "ksp_rtol": 1e-13, "ksp_max_it": 2000}
        if comm.size > 1
        else {"ksp_type": "preonly", "pc_type": "lu"}
    )
    t0 = time.perf_counter()
    # Serial preonly+lu must factor A itself (passing P would make LU factor P instead of A).
    p_form = problem["P"] if comm.size > 1 else None
    ref_prob = fem_petsc.LinearProblem(
        problem["a"],
        problem["L"],
        P=p_form,
        bcs=problem["bcs"],
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_helm_",
    )
    u_ref = ref_prob.solve()
    t_solve = time.perf_counter() - t0
    u_ref.name = "u"
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    err_loc = float(fem.assemble_scalar(fem.form((u_ref - problem["u_ex"]) ** 2 * ufl.dx)))
    err_sq = float(comm.allreduce(err_loc, op=MPI.SUM))
    return u_ref, {
        "time_s": t_solve,
        "its": its,
        "converged_reason": reason,
        "l2_exact_err": float(np.sqrt(max(err_sq, 0.0))),
    }


def run(
    *,
    n: int = 24,
    degree: int = 2,
    k: float = 5.0,
    cell_type: str = "quadrilateral",
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 2D real-valued Helmholtz example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, degree=degree, k=k, cell_type=cell_type)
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
        "name": "helmholtz",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "degree": problem["degree"],
        "k": problem["k"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "rel_err": rel_err,
        "max_err": max_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D real-valued indefinite Helmholtz (cufem vs. DOLFINx)"
    )
    parser.add_argument("--n", type=int, default=24, help="Mesh subdivisions per axis")
    parser.add_argument("--degree", type=int, default=2, help="Lagrange polynomial degree")
    parser.add_argument("--k", type=float, default=5.0, help="Wavenumber k")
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
        k=args.k,
        cell_type=args.cell_type,
        backend=args.backend,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"helmholtz ({comm.size} rank(s)) | 2D {res['cell_type']} "
            f"p={res['degree']} k={res['k']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, MINRES its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"L2_ex={ci['l2_exact_err']:.3e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "MINRES+Jacobi" if comm.size > 1 else "LU"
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
