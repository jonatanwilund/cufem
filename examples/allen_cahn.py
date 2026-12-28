"""2D transient nonlinear Allen-Cahn example (cufem TSProblem vs. DOLFINx).

Demonstrates GPU-resident PETSc ``TS`` (Backward Euler via ``cufem.dolfinx.ts_problem``),
``P_form`` + ``shift_constant``, double-well free energy differentiation via
``ufl.variable`` / ``ufl.diff``, free-energy dissipation tracking, and optional VTX output.

Examples:
    # GPU solve with cufem TSProblem (default)
    python examples/allen_cahn.py --n 32 --steps 5

    # Compare cufem GPU TSProblem vs. plain DOLFINx Backward Euler
    python examples/allen_cahn.py --n 16 --steps 4 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/allen_cahn.py --n 16 --steps 4 --backend both
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import ufl
from dolfinx import fem, io, mesh
from mpi4py import MPI


def _init_u(x: np.ndarray) -> np.ndarray:
    return 0.25 * np.cos(2.0 * np.pi * x[0]) * np.cos(2.0 * np.pi * x[1]) + 0.1 * np.sin(
        3.0 * np.pi * x[0]
    )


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


def _free_energy(comm: Any, u: Any, eps: float) -> float:
    e_form = (0.5 * eps**2 * ufl.inner(ufl.grad(u), ufl.grad(u)) + 0.25 * (u**2 - 1.0) ** 2) * (
        ufl.dx
    )
    e_loc = float(fem.assemble_scalar(fem.form(e_form)))
    return float(comm.allreduce(e_loc, op=MPI.SUM))


def build_problem(
    n: int = 32,
    steps: int = 5,
    dt: float = 0.01,
    eps: float = 0.05,
    cell_type: str = "quadrilateral",
) -> dict[str, Any]:
    """Construct the shared 2D Allen-Cahn mesh and function space."""
    ct_map = {
        "quadrilateral": mesh.CellType.quadrilateral,
        "triangle": mesh.CellType.triangle,
    }
    if cell_type not in ct_map:
        raise ValueError(f"Invalid cell_type={cell_type!r}; use quadrilateral or triangle.")

    msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n, ct_map[cell_type])
    V = fem.functionspace(msh, ("Lagrange", 1))

    comm = msh.comm
    tdim = msh.topology.dim
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "steps": steps,
        "dt": dt,
        "eps": eps,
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
    """Solve Allen-Cahn GPU-resident via ``cufem.dolfinx.ts_problem`` (Backward Euler)."""
    import cufem.dolfinx as cdx

    msh = problem["msh"]
    V = problem["V"]
    comm = msh.comm
    eps = float(problem["eps"])
    dt = float(problem["dt"])
    steps = int(problem["steps"])

    u_gpu = fem.Function(V, name="u")
    u_dot = fem.Function(V)
    u_gpu.interpolate(_init_u)
    u_gpu.x.scatter_forward()
    e_init = _free_energy(comm, u_gpu, eps)

    v = ufl.TestFunction(V)
    u_tr = ufl.TrialFunction(V)
    u_var = ufl.variable(u_gpu)
    dfdu = ufl.diff(0.25 * (u_var**2 - 1.0) ** 2, u_var)
    shift_c = fem.Constant(msh, np.float64(1.0 / dt))

    F_ifunc = (u_dot * v + eps**2 * ufl.inner(ufl.grad(u_gpu), ufl.grad(v)) + dfdu * v) * ufl.dx
    P_form = (shift_c * u_tr * v + eps**2 * ufl.inner(ufl.grad(u_tr), ufl.grad(v))) * ufl.dx

    t0 = time.perf_counter()
    with cdx.ts_problem(
        F_ifunc,
        u_gpu,
        u_dot,
        P_form=P_form,
        shift_constant=shift_c,
        bcs=[],
        ts_type="beuler",
        adapt_type="none",
        compile_options=compile_options,
        warn_on_spills=warn_on_spills,
    ) as prob:
        prob.snes.setTolerances(rtol=1e-11, atol=1e-13, max_it=25)
        prob.ksp.setType("gmres")
        prob.ksp.getPC().setType("jacobi")
        prob.ksp.setTolerances(rtol=1e-11, max_it=500)
        prob.ts.setTime(0.0)
        prob.ts.setTimeStep(dt)
        prob.ts.setMaxSteps(steps)
        prob.ts.setMaxTime(1e30)
        u_vec = prob.create_vec()
        t_compile = time.perf_counter() - t0
        try:
            cdx.function_to_cuda_vec(u_gpu, u_vec)
            t1 = time.perf_counter()
            prob.ts.solve(u_vec)
            t_solve = time.perf_counter() - t1
            cdx.cuda_vec_to_function(u_vec, u_gpu, scatter_forward=True)
            reason = int(prob.ts.getConvergedReason())
            n_steps = int(prob.ts.getStepNumber())
        finally:
            u_vec.destroy()

    e_final = _free_energy(comm, u_gpu, eps)
    return u_gpu, {
        "time_s": t_solve,
        "compile_s": t_compile,
        "its": n_steps,
        "converged_reason": reason,
        "energy_init": e_init,
        "energy_final": e_final,
    }


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Solve the exact same Backward Euler Allen-Cahn problem on CPU via DOLFINx."""
    from dolfinx.fem import petsc as fem_petsc

    msh = problem["msh"]
    V = problem["V"]
    comm = msh.comm
    eps = float(problem["eps"])
    dt = float(problem["dt"])
    steps = int(problem["steps"])

    u_ref = fem.Function(V, name="u")
    u_prev = fem.Function(V)
    u_ref.interpolate(_init_u)
    u_ref.x.scatter_forward()
    u_prev.x.array[:] = u_ref.x.array
    e_init = _free_energy(comm, u_ref, eps)

    v = ufl.TestFunction(V)
    u_var = ufl.variable(u_ref)
    dfdu = ufl.diff(0.25 * (u_var**2 - 1.0) ** 2, u_var)
    F_be = (
        (u_ref - u_prev) / dt * v
        + eps**2 * ufl.inner(ufl.grad(u_ref), ufl.grad(v))
        + dfdu * v
    ) * ufl.dx

    ref_opts: dict[str, Any] = {
        "snes_type": "newtonls",
        "snes_rtol": 1e-11,
        "snes_atol": 1e-13,
        "snes_max_it": 25,
    }
    if comm.size > 1:
        ref_opts.update(
            {"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-12, "ksp_max_it": 500}
        )
    else:
        ref_opts.update({"ksp_type": "preonly", "pc_type": "lu"})

    ref_prob = fem_petsc.NonlinearProblem(
        F_be,
        u_ref,
        bcs=[],
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_ac_",
    )
    reason = 0
    total_its = 0
    t0 = time.perf_counter()
    for _ in range(steps):
        ref_prob.solve()
        total_its += int(ref_prob.solver.getIterationNumber())
        reason = int(ref_prob.solver.getConvergedReason())
        if reason <= 0:
            break
        u_prev.x.array[:] = u_ref.x.array
        u_prev.x.scatter_forward()
    t_solve = time.perf_counter() - t0

    e_final = _free_energy(comm, u_ref, eps)
    return u_ref, {
        "time_s": t_solve,
        "its": total_its,
        "converged_reason": reason,
        "energy_init": e_init,
        "energy_final": e_final,
    }


def run(
    *,
    n: int = 32,
    steps: int = 5,
    dt: float = 0.01,
    eps: float = 0.05,
    cell_type: str = "quadrilateral",
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 2D transient Allen-Cahn example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, steps=steps, dt=dt, eps=eps, cell_type=cell_type)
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
            vtx.write(steps * dt)

    return {
        "name": "allen_cahn",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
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
        description="2D transient Allen-Cahn (cufem TSProblem vs. DOLFINx)"
    )
    parser.add_argument("--n", type=int, default=32, help="Mesh subdivisions per axis")
    parser.add_argument("--steps", type=int, default=5, help="Number of Backward Euler steps")
    parser.add_argument("--dt", type=float, default=0.01, help="Time step size")
    parser.add_argument("--eps", type=float, default=0.05, help="Interface thickness parameter")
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
        help="Optional ADIOS2 VTX (.bp) output directory for final state",
    )
    args = parser.parse_args()

    res = run(
        n=args.n,
        steps=args.steps,
        dt=args.dt,
        eps=args.eps,
        cell_type=args.cell_type,
        backend=args.backend,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"allen_cahn ({comm.size} rank(s)) | 2D {res['cell_type']} "
            f"steps={res['steps']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, TS steps={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"E: {ci['energy_init']:.4e} -> {ci['energy_final']:.4e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "GMRES+Jacobi" if comm.size > 1 else "LU"
            print(
                f"  dolfinx: {label}, reason={di['converged_reason']}, "
                f"Newton its={di['its']}, solve={di['time_s']:.4f}s, "
                f"E: {di['energy_init']:.4e} -> {di['energy_final']:.4e}"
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
    if res["rel_err"] is not None and res["rel_err"] > 1e-8:
        raise SystemExit(f"Verification failed: rel_err={res['rel_err']:.3e}")


if __name__ == "__main__":
    main()
