"""2D Cahn-Hilliard phase separation example (cufem vs. DOLFINx).

Demonstrates a nonlinear, time-dependent 2-field blocked system ``[c, mu]`` solved with
``cufem.dolfinx.NonlinearProblem([F0, F1], [c, mu])`` (``BlockSNESProblem`` / ``MatNest``)
using a ``theta``-method time discretization, automatic differentiation of the double-well
free energy via ``ufl.variable`` / ``ufl.diff``, mass/energy diagnostics, and optional
ADIOS2 VTX time-series output.

Examples:
    # GPU solve with cufem (default)
    python examples/cahn_hilliard.py --n 32 --steps 5

    # Compare cufem GPU vs. plain DOLFINx
    python examples/cahn_hilliard.py --n 16 --steps 4 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/cahn_hilliard.py --n 16 --steps 4 --backend both

    # Save concentration time series to VTX (.bp)
    python examples/cahn_hilliard.py --n 32 --steps 20 --output output/cahn_hilliard.bp
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import ufl
from dolfinx import fem, io, mesh
from mpi4py import MPI


def _init_c(x: np.ndarray) -> np.ndarray:
    return 0.63 + 0.02 * (
        np.cos(2.0 * np.pi * x[0]) * np.cos(2.0 * np.pi * x[1])
        + 0.5 * np.sin(4.0 * np.pi * x[0]) * np.cos(2.0 * np.pi * x[1])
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


def _make_forms(
    c: Any,
    mu: Any,
    c_prev: Any,
    mu_prev: Any,
    *,
    dt: float,
    theta: float,
    lmbda: float,
    mobility: float,
) -> tuple[ufl.Form, ufl.Form]:
    q = ufl.TestFunction(c.function_space)
    v = ufl.TestFunction(mu.function_space)
    c_var = ufl.variable(c)
    free_energy = 100.0 * c_var**2 * (1.0 - c_var) ** 2
    dfdc = ufl.diff(free_energy, c_var)
    mu_mid = (1.0 - theta) * mu_prev + theta * mu
    F0 = ((c - c_prev) / dt * q + mobility * ufl.inner(ufl.grad(mu_mid), ufl.grad(q))) * ufl.dx
    F1 = (mu * v - dfdc * v - lmbda * ufl.inner(ufl.grad(c), ufl.grad(v))) * ufl.dx
    return F0, F1


def _mass_and_energy(comm: Any, c: Any, lmbda: float) -> tuple[float, float]:
    m_loc = float(fem.assemble_scalar(fem.form(c * ufl.dx)))
    e_form = 100.0 * c**2 * (1.0 - c) ** 2 + 0.5 * lmbda * ufl.inner(ufl.grad(c), ufl.grad(c))
    e_loc = float(fem.assemble_scalar(fem.form(e_form * ufl.dx)))
    return float(comm.allreduce(m_loc, op=MPI.SUM)), float(comm.allreduce(e_loc, op=MPI.SUM))


def build_problem(
    n: int = 32,
    steps: int = 5,
    dt: float = 5e-6,
    theta: float = 0.5,
    lmbda: float = 1e-2,
    mobility: float = 1.0,
    cell_type: str = "quadrilateral",
) -> dict[str, Any]:
    """Construct the shared 2D Cahn-Hilliard mesh and function spaces."""
    ct_map = {
        "quadrilateral": mesh.CellType.quadrilateral,
        "triangle": mesh.CellType.triangle,
    }
    if cell_type not in ct_map:
        raise ValueError(f"Invalid cell_type={cell_type!r}; use quadrilateral or triangle.")

    msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n, ct_map[cell_type])
    V_c = fem.functionspace(msh, ("Lagrange", 1))
    V_mu = fem.functionspace(msh, ("Lagrange", 1))

    comm = msh.comm
    tdim = msh.topology.dim
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_c = int(comm.allreduce(int(V_c.dofmap.index_map.size_local), op=MPI.SUM))
    n_mu = int(comm.allreduce(int(V_mu.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V_c": V_c,
        "V_mu": V_mu,
        "steps": steps,
        "dt": dt,
        "theta": theta,
        "lmbda": lmbda,
        "mobility": mobility,
        "cell_type": cell_type,
        "n_cells": n_cells,
        "n_dofs": n_c + n_mu,
    }


def solve_cufem(
    problem: dict[str, Any],
    *,
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Solve Cahn-Hilliard GPU-resident via nested ``cufem.dolfinx.NonlinearProblem``."""
    import cufem.dolfinx as cdx

    comm = problem["msh"].comm
    c = fem.Function(problem["V_c"], name="c")
    mu = fem.Function(problem["V_mu"], name="mu")
    c_prev = fem.Function(problem["V_c"])
    mu_prev = fem.Function(problem["V_mu"])

    c.interpolate(_init_c)
    c.x.scatter_forward()
    mu.x.array[:] = 0.0
    c_prev.x.array[:] = c.x.array
    mu_prev.x.array[:] = 0.0

    m0, e0 = _mass_and_energy(comm, c, problem["lmbda"])
    F0, F1 = _make_forms(
        c,
        mu,
        c_prev,
        mu_prev,
        dt=problem["dt"],
        theta=problem["theta"],
        lmbda=problem["lmbda"],
        mobility=problem["mobility"],
    )

    vtx = io.VTXWriter(comm, output, [c], engine="BP4") if output else None
    t0 = time.perf_counter()
    try:
        if vtx is not None:
            vtx.write(0.0)
        with cdx.NonlinearProblem(
            [F0, F1],
            [c, mu],
            bcs=[],
            petsc_options={
                "snes_type": "newtonls",
                "snes_rtol": 1e-10,
                "snes_atol": 1e-12,
                "snes_max_it": 25,
                "ksp_type": "gmres",
                "ksp_rtol": 1e-10,
                "ksp_max_it": 500,
                "pc_type": "fieldsplit",
                "pc_fieldsplit_type": "multiplicative",
                "fieldsplit_0_pc_type": "jacobi",
                "fieldsplit_1_pc_type": "jacobi",
            },
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        ) as prob:
            t_compile = time.perf_counter() - t0
            total_its = 0
            reason = 0
            t1 = time.perf_counter()
            for step in range(1, int(problem["steps"]) + 1):
                prob.solve()
                total_its += int(prob.snes.getIterationNumber())
                reason = int(prob.snes.getConvergedReason())
                if reason <= 0:
                    break
                c_prev.x.array[:] = c.x.array
                mu_prev.x.array[:] = mu.x.array
                c_prev.x.scatter_forward()
                mu_prev.x.scatter_forward()
                prob.update_coefficients()
                if vtx is not None:
                    vtx.write(step * problem["dt"])
            t_solve = time.perf_counter() - t1
    finally:
        if vtx is not None:
            vtx.close()

    m1, e1 = _mass_and_energy(comm, c, problem["lmbda"])
    return (
        c,
        mu,
        {
            "time_s": t_solve,
            "compile_s": t_compile,
            "its": total_its,
            "converged_reason": reason,
            "mass_drift": abs(m1 - m0) / max(abs(m0), 1e-30),
            "energy_init": e0,
            "energy_final": e1,
        },
    )


def solve_dolfinx(
    problem: dict[str, Any],
    *,
    output: str | None = None,
) -> tuple[Any, Any, dict[str, Any]]:
    """Solve Cahn-Hilliard on CPU via blocked ``dolfinx.fem.petsc.NonlinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    comm = problem["msh"].comm
    c = fem.Function(problem["V_c"], name="c")
    mu = fem.Function(problem["V_mu"], name="mu")
    c_prev = fem.Function(problem["V_c"])
    mu_prev = fem.Function(problem["V_mu"])

    c.interpolate(_init_c)
    c.x.scatter_forward()
    mu.x.array[:] = 0.0
    c_prev.x.array[:] = c.x.array
    mu_prev.x.array[:] = 0.0

    m0, e0 = _mass_and_energy(comm, c, problem["lmbda"])
    F0, F1 = _make_forms(
        c,
        mu,
        c_prev,
        mu_prev,
        dt=problem["dt"],
        theta=problem["theta"],
        lmbda=problem["lmbda"],
        mobility=problem["mobility"],
    )

    ref_opts: dict[str, Any] = {
        "snes_type": "newtonls",
        "snes_rtol": 1e-10,
        "snes_atol": 1e-12,
        "snes_max_it": 25,
    }
    if comm.size > 1:
        ref_opts.update(
            {"ksp_type": "gmres", "pc_type": "bjacobi", "ksp_rtol": 1e-11, "ksp_max_it": 500}
        )
    else:
        ref_opts.update({"ksp_type": "preonly", "pc_type": "lu"})

    ref_prob = fem_petsc.NonlinearProblem(
        [F0, F1],
        [c, mu],
        bcs=[],
        kind="mpi",
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_ch_",
    )
    vtx = io.VTXWriter(comm, output, [c], engine="BP4") if output else None
    total_its = 0
    reason = 0
    t0 = time.perf_counter()
    try:
        if vtx is not None:
            vtx.write(0.0)
        for step in range(1, int(problem["steps"]) + 1):
            ref_prob.solve()
            total_its += int(ref_prob.solver.getIterationNumber())
            reason = int(ref_prob.solver.getConvergedReason())
            if reason <= 0:
                break
            c_prev.x.array[:] = c.x.array
            mu_prev.x.array[:] = mu.x.array
            c_prev.x.scatter_forward()
            mu_prev.x.scatter_forward()
            if vtx is not None:
                vtx.write(step * problem["dt"])
    finally:
        if vtx is not None:
            vtx.close()
    t_solve = time.perf_counter() - t0

    m1, e1 = _mass_and_energy(comm, c, problem["lmbda"])
    return (
        c,
        mu,
        {
            "time_s": t_solve,
            "its": total_its,
            "converged_reason": reason,
            "mass_drift": abs(m1 - m0) / max(abs(m0), 1e-30),
            "energy_init": e0,
            "energy_final": e1,
        },
    )


def run(
    *,
    n: int = 32,
    steps: int = 5,
    dt: float = 5e-6,
    theta: float = 0.5,
    lmbda: float = 1e-2,
    mobility: float = 1.0,
    cell_type: str = "quadrilateral",
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 2D Cahn-Hilliard example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(
        n=n,
        steps=steps,
        dt=dt,
        theta=theta,
        lmbda=lmbda,
        mobility=mobility,
        cell_type=cell_type,
    )
    comm = problem["msh"].comm

    cufem_info: dict[str, Any] | None = None
    dolfinx_info: dict[str, Any] | None = None
    c_gpu = mu_gpu = None
    c_ref = mu_ref = None

    if backend in ("cufem", "both"):
        c_gpu, mu_gpu, cufem_info = solve_cufem(
            problem,
            output=output,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    if backend in ("dolfinx", "both"):
        c_ref, mu_ref, dolfinx_info = solve_dolfinx(
            problem,
            output=output if backend == "dolfinx" else None,
        )

    c_rel_err: float | None = None
    mu_rel_err: float | None = None
    rel_err: float | None = None
    max_err: float | None = None
    speedup: float | None = None
    if cufem_info is not None and dolfinx_info is not None:
        c_rel_err, c_max = _rel_and_max_error(comm, problem["V_c"], c_gpu, c_ref)
        mu_rel_err, mu_max = _rel_and_max_error(comm, problem["V_mu"], mu_gpu, mu_ref)
        rel_err = max(c_rel_err, mu_rel_err)
        max_err = max(c_max, mu_max)
        speedup = dolfinx_info["time_s"] / max(cufem_info["time_s"], 1e-12)

    return {
        "name": "cahn_hilliard",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "steps": problem["steps"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "c_rel_err": c_rel_err,
        "mu_rel_err": mu_rel_err,
        "rel_err": rel_err,
        "max_err": max_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D Cahn-Hilliard phase separation (cufem vs. DOLFINx)"
    )
    parser.add_argument("--n", type=int, default=32, help="Mesh subdivisions per axis")
    parser.add_argument("--steps", type=int, default=5, help="Number of time steps")
    parser.add_argument("--dt", type=float, default=5e-6, help="Time step size")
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
        help="Optional ADIOS2 VTX (.bp) output directory for concentration c",
    )
    args = parser.parse_args()

    res = run(
        n=args.n,
        steps=args.steps,
        dt=args.dt,
        cell_type=args.cell_type,
        backend=args.backend,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"cahn_hilliard ({comm.size} rank(s)) | 2D {res['cell_type']} "
            f"steps={res['steps']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, Newton its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"|dM/M0|={ci['mass_drift']:.2e}, "
                f"E: {ci['energy_init']:.4e} -> {ci['energy_final']:.4e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "GMRES+BJacobi" if comm.size > 1 else "LU"
            print(
                f"  dolfinx: {label}, reason={di['converged_reason']}, "
                f"Newton its={di['its']}, solve={di['time_s']:.4f}s, "
                f"|dM/M0|={di['mass_drift']:.2e}, "
                f"E: {di['energy_init']:.4e} -> {di['energy_final']:.4e}"
            )
        if res["rel_err"] is not None:
            print(
                f"  compare: c_rel_err={res['c_rel_err']:.3e}, "
                f"mu_rel_err={res['mu_rel_err']:.3e}, speedup={res['speedup']:.2f}x"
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
