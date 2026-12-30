"""3D finite-strain compressible Neo-Hookean hyperelasticity example (cufem vs. DOLFINx).

Demonstrates automatic UFL differentiation of a nonlinear strain energy functional,
load-stepping continuation with zero-reallocation ``update_constants()``, PETSc ``SNES``
with nodal ``BlockJacobiPC`` on GPU, and optional ADIOS2 VTX output.

Examples:
    # 3D Neo-Hookean beam on GPU (default)
    python examples/hyperelasticity.py --n 4 --steps 4

    # Compare cufem GPU (SNES + BlockJacobiPC) vs. plain DOLFINx
    python examples/hyperelasticity.py --n 3 --steps 3 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/hyperelasticity.py --n 3 --steps 3 --backend both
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


def _make_residual(
    u: Any,
    msh: Any,
    load_scale: Any,
    body_force: Any,
    mu: float,
    lam: float,
    degree: int,
) -> ufl.Form:
    v = ufl.TestFunction(u.function_space)
    F_def = ufl.Identity(3) + ufl.grad(u)
    C = F_def.T * F_def
    Ic = ufl.tr(C)
    J = ufl.det(F_def)
    psi = (mu / 2.0) * (Ic - 3.0) - mu * ufl.ln(J) + (lam / 2.0) * (ufl.ln(J) ** 2)
    dx_q = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": max(2 * degree + 2, 4)})
    pi_total = (psi - load_scale * ufl.dot(body_force, u)) * dx_q
    return ufl.derivative(pi_total, u, v)


def build_problem(
    n: int = 4,
    degree: int = 1,
    steps: int = 4,
    cell_type: str = "hexahedron",
) -> dict[str, Any]:
    """Construct the shared 3D Neo-Hookean hyperelasticity beam problem."""
    ct_map = {
        "hexahedron": mesh.CellType.hexahedron,
        "tetrahedron": mesh.CellType.tetrahedron,
    }
    if cell_type not in ct_map:
        raise ValueError(f"Invalid cell_type={cell_type!r}; use hexahedron or tetrahedron.")

    msh = mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0, 0.0]), np.array([2.0, 1.0, 1.0])],
        [2 * n, n, n],
        ct_map[cell_type],
    )
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("Lagrange", degree, (3,)))
    clamp_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[0], 0.0))
    clamp_dofs = fem.locate_dofs_topological(V, fdim, clamp_facets)
    bcs = [fem.dirichletbc(np.zeros(3, dtype=np.float64), clamp_dofs, V)]

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local) * int(V.dofmap.bs), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "bcs": bcs,
        "mu": 1.0,
        "lam": 1.25,
        "degree": degree,
        "steps": steps,
        "cell_type": cell_type,
        "n_cells": n_cells,
        "n_dofs": n_dofs,
    }


def solve_cufem(
    problem: dict[str, Any],
    *,
    compile_options: Any | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Solve 3D Neo-Hookean load-stepping continuation via ``cufem.dolfinx.NonlinearProblem``."""
    import cufem.dolfinx as cdx

    msh = problem["msh"]
    u_gpu = fem.Function(problem["V"], name="u")
    load_scale = fem.Constant(msh, np.float64(0.0))
    body_force = fem.Constant(msh, np.array([0.0, 0.0, -0.35], dtype=np.float64))
    F_res = _make_residual(
        u_gpu, msh, load_scale, body_force, problem["mu"], problem["lam"], problem["degree"]
    )

    steps = int(problem["steps"])
    t0 = time.perf_counter()
    with cdx.NonlinearProblem(
        F_res,
        u_gpu,
        bcs=problem["bcs"],
        solver=cdx.Newton("newtonls", rtol=1e-10, atol=1e-12, max_it=25),
        linear_solver=cdx.Krylov("cg", rtol=1e-10, max_it=1000),
        pc=cdx.BlockJacobi(),
        compile_options=compile_options,
    ) as prob:
        t_compile = time.perf_counter() - t0
        total_its = 0
        reason = 0
        converged = False
        dry_run = False
        prob.sync_to_device()
        t1 = time.perf_counter()
        for step in range(1, steps + 1):
            load_scale.value = np.float64(step / steps)
            prob.update_constants()
            prob.solve(sync=False, check_convergence=False)
            assert prob.result is not None
            total_its += prob.result.iterations
            reason = prob.result.reason
            converged = prob.result.converged
            dry_run = prob.result.dry_run
            if not prob.result.converged:
                break
        prob.sync_to_host()
        t_solve = time.perf_counter() - t1

    return u_gpu, {
        "time_s": t_solve,
        "compile_s": t_compile,
        "its": total_its,
        "converged_reason": reason,
        "converged": converged,
        "dry_run": dry_run,
    }


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Solve the exact same load-stepping problem via ``dolfinx.fem.petsc.NonlinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    msh = problem["msh"]
    comm = msh.comm
    u_ref = fem.Function(problem["V"], name="u")
    load_scale = fem.Constant(msh, np.float64(0.0))
    body_force = fem.Constant(msh, np.array([0.0, 0.0, -0.35], dtype=np.float64))
    F_res = _make_residual(
        u_ref, msh, load_scale, body_force, problem["mu"], problem["lam"], problem["degree"]
    )

    ref_opts: dict[str, Any] = {
        "snes_type": "newtonls",
        "snes_rtol": 1e-10,
        "snes_atol": 1e-12,
        "snes_max_it": 25,
    }
    if comm.size > 1:
        ref_opts.update(
            {"ksp_type": "cg", "pc_type": "bjacobi", "ksp_rtol": 1e-11, "ksp_max_it": 1000}
        )
    else:
        ref_opts.update({"ksp_type": "preonly", "pc_type": "lu"})

    ref_prob = fem_petsc.NonlinearProblem(
        F_res,
        u_ref,
        bcs=problem["bcs"],
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_hyper_",
    )
    steps = int(problem["steps"])
    total_its = 0
    reason = 0
    t0 = time.perf_counter()
    for step in range(1, steps + 1):
        load_scale.value = np.float64(step / steps)
        ref_prob.solve()
        total_its += int(ref_prob.solver.getIterationNumber())
        reason = int(ref_prob.solver.getConvergedReason())
        if reason <= 0:
            break
    t_solve = time.perf_counter() - t0

    return u_ref, {
        "time_s": t_solve,
        "its": total_its,
        "converged_reason": reason,
    }


def run(
    *,
    n: int = 4,
    degree: int = 1,
    steps: int = 4,
    cell_type: str = "hexahedron",
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
) -> dict[str, Any]:
    """Build and solve the 3D Neo-Hookean hyperelasticity example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, degree=degree, steps=steps, cell_type=cell_type)
    comm = problem["msh"].comm

    cufem_info: dict[str, Any] | None = None
    dolfinx_info: dict[str, Any] | None = None
    u_gpu = None
    u_ref = None

    if backend in ("cufem", "both"):
        u_gpu, cufem_info = solve_cufem(problem, compile_options=compile_options)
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
        "name": "hyperelasticity",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "degree": problem["degree"],
        "steps": problem["steps"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "rel_err": rel_err,
        "max_err": max_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3D Neo-Hookean hyperelasticity beam (cufem vs. DOLFINx)"
    )
    parser.add_argument("--n", type=int, default=4, help="Subdivisions along beam thickness")
    parser.add_argument("--degree", type=int, default=1, help="Lagrange polynomial degree")
    parser.add_argument("--steps", type=int, default=4, help="Load continuation steps")
    parser.add_argument(
        "--cell-type",
        choices=("hexahedron", "tetrahedron"),
        default="hexahedron",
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
        help="Optional ADIOS2 VTX (.bp) output directory for displacement",
    )
    args = parser.parse_args()

    res = run(
        n=args.n,
        degree=args.degree,
        steps=args.steps,
        cell_type=args.cell_type,
        backend=args.backend,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"hyperelasticity ({comm.size} rank(s)) | 3D {res['cell_type']} "
            f"p={res['degree']} steps={res['steps']} "
            f"({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, Newton its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "CG+BJacobi" if comm.size > 1 else "LU"
            print(
                f"  dolfinx: {label}, reason={di['converged_reason']}, "
                f"Newton its={di['its']}, solve={di['time_s']:.4f}s"
            )
        if res["rel_err"] is not None:
            print(
                f"  compare: rel_err={res['rel_err']:.3e}, max_err={res['max_err']:.3e}, "
                f"speedup={res['speedup']:.2f}x"
            )
        if args.output:
            print(f"  output:  {args.output}")

    if res["cufem"] is not None and not res["cufem"].get(
        "converged", res["cufem"]["converged_reason"] > 0
    ):
        raise SystemExit(f"cufem solve failed: reason={res['cufem']['converged_reason']}")
    if res["dolfinx"] is not None and res["dolfinx"]["converged_reason"] <= 0:
        raise SystemExit(f"dolfinx solve failed: reason={res['dolfinx']['converged_reason']}")
    if res["rel_err"] is not None and res["rel_err"] > 1e-9:
        raise SystemExit(f"Verification failed: rel_err={res['rel_err']:.3e}")


if __name__ == "__main__":
    main()
