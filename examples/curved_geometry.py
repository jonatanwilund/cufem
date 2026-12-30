"""2D curved isoparametric quarter-annulus Poisson example (cufem vs. DOLFINx).

Demonstrates quadratic curved mesh geometry constructed via DOLFINx 0.12's
``fem.interpolate_geometry`` (both continuous and ``--discontinuous`` coordinate
elements), variable-coefficient elliptic solve on GPU, scalar energy functional,
and optional ADIOS2 VTX output.

Examples:
    # Curved Q2 quarter-annulus solve on GPU (default)
    python examples/curved_geometry.py --n 16

    # Compare cufem GPU vs. plain DOLFINx
    python examples/curved_geometry.py --n 12 --backend both

    # Discontinuous quadratic coordinate element (DOLFINx 0.12)
    python examples/curved_geometry.py --n 12 --discontinuous --backend both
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
    discontinuous: bool = False,
) -> dict[str, Any]:
    """Construct the curved quarter-annulus variable-coefficient Poisson problem."""
    ct_map = {
        "quadrilateral": mesh.CellType.quadrilateral,
        "triangle": mesh.CellType.triangle,
    }
    if cell_type not in ct_map:
        raise ValueError(f"Invalid cell_type={cell_type!r}; use quadrilateral or triangle.")

    ct = ct_map[cell_type]
    msh0 = mesh.create_unit_square(MPI.COMM_WORLD, n, n, ct)
    cmap = fem.coordinate_element(ct, 2, discontinuous=discontinuous)
    msh = fem.interpolate_geometry(msh0, cmap)

    # Map [0, 1]^2 -> quarter annulus r in [1, 2], theta in [0, pi/2]
    gx = msh.geometry.x
    px = gx[:, 0].copy()
    py = gx[:, 1].copy()
    r = 1.0 + px
    theta = 0.5 * np.pi * py
    gx[:, 0] = r * np.cos(theta)
    gx[:, 1] = r * np.sin(theta)

    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("Lagrange", degree))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)

    a = ((1.0 + x[0] ** 2 + x[1] ** 2) * ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    L = (1.0 + x[0] * x[1]) * v * ufl.dx

    # Inhomogeneous Dirichlet BCs on inner (r=1) and outer (r=2) curved arcs
    arc_facets = mesh.locate_entities_boundary(
        msh,
        fdim,
        lambda p: (
            np.isclose(p[0] ** 2 + p[1] ** 2, 1.0, atol=1e-6)
            | np.isclose(p[0] ** 2 + p[1] ** 2, 4.0, atol=1e-6)
        ),
    )
    arc_dofs = fem.locate_dofs_topological(V, fdim, arc_facets)
    u_D = fem.Function(V)
    u_D.interpolate(lambda p: 0.5 * (p[0] ** 2 + p[1] ** 2) + 0.2 * p[0])
    bcs = [fem.dirichletbc(u_D, arc_dofs)]

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "a": a,
        "L": L,
        "bcs": bcs,
        "degree": degree,
        "cell_type": cell_type,
        "discontinuous": discontinuous,
        "n_cells": n_cells,
        "n_dofs": n_dofs,
    }


def _functional(u_sol: Any) -> ufl.Form:
    return (ufl.inner(ufl.grad(u_sol), ufl.grad(u_sol)) + u_sol * u_sol) * ufl.dx


def solve_cufem(
    problem: dict[str, Any],
    *,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Solve curved-geometry Poisson GPU-resident via ``cufem.dolfinx.LinearProblem``."""
    import cufem.dolfinx as cdx

    u_gpu = fem.Function(problem["V"], name="u")
    t0 = time.perf_counter()
    with cdx.LinearProblem(
        problem["a"],
        problem["L"],
        bcs=problem["bcs"],
        u=u_gpu,
        petsc_options={
            "ksp_type": "cg",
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

    j_gpu = float(
        cdx.assemble_scalar(
            _functional(u_gpu),
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    )
    return u_gpu, {
        "time_s": t_solve,
        "compile_s": t_compile,
        "its": its,
        "converged_reason": reason,
        "scalar": j_gpu,
    }


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Solve the exact same curved-geometry problem via ``dolfinx.fem.petsc.LinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    comm = problem["msh"].comm
    ref_opts: dict[str, Any] = (
        {"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-13, "ksp_max_it": 2000}
        if comm.size > 1
        else {"ksp_type": "preonly", "pc_type": "lu"}
    )
    t0 = time.perf_counter()
    ref_prob = fem_petsc.LinearProblem(
        problem["a"],
        problem["L"],
        bcs=problem["bcs"],
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_curved_",
    )
    u_ref = ref_prob.solve()
    t_solve = time.perf_counter() - t0
    u_ref.name = "u"
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    j_loc = float(fem.assemble_scalar(fem.form(_functional(u_ref))))
    j_ref = float(comm.allreduce(j_loc, op=MPI.SUM))
    return u_ref, {
        "time_s": t_solve,
        "its": its,
        "converged_reason": reason,
        "scalar": j_ref,
    }


def run(
    *,
    n: int = 16,
    degree: int = 2,
    cell_type: str = "quadrilateral",
    discontinuous: bool = False,
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 2D curved-geometry quarter-annulus example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, degree=degree, cell_type=cell_type, discontinuous=discontinuous)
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
    scalar_rel_err: float | None = None
    speedup: float | None = None
    if cufem_info is not None and dolfinx_info is not None:
        rel_err, max_err = _rel_and_max_error(comm, problem["V"], u_gpu, u_ref)
        j_gpu = cufem_info["scalar"]
        j_ref = dolfinx_info["scalar"]
        scalar_rel_err = abs(j_gpu - j_ref) / max(abs(j_ref), 1.0)
        speedup = dolfinx_info["time_s"] / max(cufem_info["time_s"], 1e-12)

    if output:
        if discontinuous:
            raise ValueError("ADIOS2 VTX output requires a continuous coordinate element.")
        u_out = u_gpu if u_gpu is not None else u_ref
        with io.VTXWriter(comm, output, [u_out], engine="BP4") as vtx:
            vtx.write(0.0)

    return {
        "name": "curved_geometry",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "degree": problem["degree"],
        "cell_type": problem["cell_type"],
        "discontinuous": problem["discontinuous"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "rel_err": rel_err,
        "max_err": max_err,
        "scalar_rel_err": scalar_rel_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D curved quarter-annulus Poisson (cufem vs. DOLFINx)"
    )
    parser.add_argument("--n", type=int, default=16, help="Mesh subdivisions per axis")
    parser.add_argument("--degree", type=int, default=2, help="Lagrange polynomial degree")
    parser.add_argument(
        "--cell-type",
        choices=("quadrilateral", "triangle"),
        default="quadrilateral",
    )
    parser.add_argument(
        "--discontinuous",
        action="store_true",
        help="Use a DOLFINx 0.12 discontinuous quadratic coordinate element",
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
        help="Optional ADIOS2 VTX (.bp) output directory (continuous geometry only)",
    )
    args = parser.parse_args()

    res = run(
        n=args.n,
        degree=args.degree,
        cell_type=args.cell_type,
        discontinuous=args.discontinuous,
        backend=args.backend,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        geom = "DG2-geom" if res["discontinuous"] else "CG2-geom"
        print(
            f"curved_geometry ({comm.size} rank(s)) | 2D {res['cell_type']} {geom} "
            f"p={res['degree']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, CG its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"J={ci['scalar']:.12e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "CG+Jacobi" if comm.size > 1 else "LU"
            print(
                f"  dolfinx: {label}, reason={di['converged_reason']}, its={di['its']}, "
                f"solve={di['time_s']:.4f}s, J={di['scalar']:.12e}"
            )
        if res["rel_err"] is not None:
            print(
                f"  compare: rel_err={res['rel_err']:.3e}, max_err={res['max_err']:.3e}, "
                f"scalar_rel_err={res['scalar_rel_err']:.3e}, speedup={res['speedup']:.2f}x"
            )
        if args.output:
            print(f"  output:  {args.output}")

    if res["cufem"] is not None and res["cufem"]["converged_reason"] <= 0:
        raise SystemExit(f"cufem solve failed: reason={res['cufem']['converged_reason']}")
    if res["dolfinx"] is not None and res["dolfinx"]["converged_reason"] <= 0:
        raise SystemExit(f"dolfinx solve failed: reason={res['dolfinx']['converged_reason']}")
    if res["rel_err"] is not None and res["rel_err"] > 1e-10:
        raise SystemExit(f"Verification failed: rel_err={res['rel_err']:.3e}")
    if res["scalar_rel_err"] is not None and res["scalar_rel_err"] > 1e-10:
        raise SystemExit(f"Scalar functional mismatch: scalar_rel_err={res['scalar_rel_err']:.3e}")


if __name__ == "__main__":
    main()
