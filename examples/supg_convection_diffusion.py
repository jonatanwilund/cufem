"""2D advection-dominated SUPG convection-diffusion example (cufem vs. DOLFINx).

Demonstrates pure-UFL Streamline-Upwind Petrov-Galerkin (SUPG) stabilization using
``CellDiameter`` and ``min_value``, non-symmetric ``GMRES`` solves, reusable
``cufem.dolfinx.CompiledScalar`` evaluation for the L2 norm, and optional VTX output.

Note: ``cufem.cufc`` currently lowers first-order spatial derivatives only, so the
strong-form diffusion term ``-nu * div(grad(u))`` is omitted from the SUPG residual.
This formulation is exact for affine P1/Q1 elements; for ``--degree >= 2`` or curved
meshes the strong-form Laplacian stabilization term is omitted.

Examples:
    # 2D Q1 SUPG boundary-layer solve on GPU (default)
    python examples/supg_convection_diffusion.py --n 32

    # Compare cufem GPU vs. plain DOLFINx
    python examples/supg_convection_diffusion.py --n 16 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/supg_convection_diffusion.py --n 16 --backend both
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
    n: int = 32,
    degree: int = 1,
    nu: float = 1e-3,
    cell_type: str = "quadrilateral",
) -> dict[str, Any]:
    """Construct the shared 2D SUPG boundary-layer convection-diffusion problem."""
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

    angle = np.pi / 6.0
    beta = fem.Constant(msh, np.array([np.cos(angle), np.sin(angle)], dtype=np.float64))
    nu_c = fem.Constant(msh, np.float64(nu))
    f_rhs = fem.Constant(msh, np.float64(0.0))

    beta_norm = ufl.sqrt(ufl.dot(beta, beta))
    h = ufl.CellDiameter(msh)
    pe_h = beta_norm * h / (2.0 * nu_c)
    tau = (h / (2.0 * beta_norm)) * ufl.min_value(1.0, pe_h / 3.0)

    q_deg = max(2 * degree + 2, 4)
    dx_q = ufl.Measure("dx", domain=msh, metadata={"quadrature_degree": q_deg})
    conv_u = ufl.dot(beta, ufl.grad(u))
    conv_v = ufl.dot(beta, ufl.grad(v))
    # Note: cufc lowers first-order spatial derivatives only, so -nu * div(grad(u)) is omitted
    # here (exact for affine P1/Q1; higher degrees omit the strong-form Laplacian term).
    a = (nu_c * ufl.inner(ufl.grad(u), ufl.grad(v)) + conv_u * v + tau * conv_u * conv_v) * dx_q
    L = (f_rhs * v + tau * f_rhs * conv_v) * dx_q

    # Inflow u = 1 on x=0 or y=0; outflow u = 0 on x=1 or y=1
    all_bfacets = mesh.locate_entities_boundary(
        msh,
        fdim,
        lambda p: (
            np.isclose(p[0], 0.0)
            | np.isclose(p[0], 1.0)
            | np.isclose(p[1], 0.0)
            | np.isclose(p[1], 1.0)
        ),
    )
    bc_dofs = fem.locate_dofs_topological(V, fdim, all_bfacets)
    u_D = fem.Function(V)
    u_D.interpolate(lambda p: np.where(np.isclose(p[0], 1.0) | np.isclose(p[1], 1.0), 0.0, 1.0))
    bcs = [fem.dirichletbc(u_D, bc_dofs)]

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "a": a,
        "L": L,
        "bcs": bcs,
        "nu": nu,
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
    """Solve SUPG convection-diffusion GPU-resident via ``cufem.dolfinx``."""
    import cufem.dolfinx as cdx

    u_gpu = fem.Function(problem["V"], name="u")
    t0 = time.perf_counter()
    with cdx.LinearProblem(
        problem["a"],
        problem["L"],
        bcs=problem["bcs"],
        u=u_gpu,
        petsc_options={
            "ksp_type": "gmres",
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

    with cdx.CompiledScalar(
        u_gpu * u_gpu * ufl.dx,
        compile_options=compile_options,
        warn_on_spills=warn_on_spills,
    ) as l2_eval:
        l2_sq = float(l2_eval.evaluate())

    return u_gpu, {
        "time_s": t_solve,
        "compile_s": t_compile,
        "its": its,
        "converged_reason": reason,
        "l2_norm": float(np.sqrt(max(l2_sq, 0.0))),
    }


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Solve the exact same SUPG problem on CPU via ``dolfinx.fem.petsc.LinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    comm = problem["msh"].comm
    ref_opts: dict[str, Any] = (
        {"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-13, "ksp_max_it": 2000}
        if comm.size > 1
        else {"ksp_type": "preonly", "pc_type": "lu"}
    )
    t0 = time.perf_counter()
    ref_prob = fem_petsc.LinearProblem(
        problem["a"],
        problem["L"],
        bcs=problem["bcs"],
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_supg_",
    )
    u_ref = ref_prob.solve()
    t_solve = time.perf_counter() - t0
    u_ref.name = "u"
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    l2_loc = float(fem.assemble_scalar(fem.form(u_ref * u_ref * ufl.dx)))
    l2_sq = float(comm.allreduce(l2_loc, op=MPI.SUM))
    return u_ref, {
        "time_s": t_solve,
        "its": its,
        "converged_reason": reason,
        "l2_norm": float(np.sqrt(max(l2_sq, 0.0))),
    }


def run(
    *,
    n: int = 32,
    degree: int = 1,
    nu: float = 1e-3,
    cell_type: str = "quadrilateral",
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 2D SUPG convection-diffusion example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, degree=degree, nu=nu, cell_type=cell_type)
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
        n_gpu = cufem_info["l2_norm"]
        n_ref = dolfinx_info["l2_norm"]
        scalar_rel_err = abs(n_gpu - n_ref) / max(abs(n_ref), 1.0)
        speedup = dolfinx_info["time_s"] / max(cufem_info["time_s"], 1e-12)

    if output:
        u_out = u_gpu if u_gpu is not None else u_ref
        with io.VTXWriter(comm, output, [u_out], engine="BP4") as vtx:
            vtx.write(0.0)

    return {
        "name": "supg_convection_diffusion",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "degree": problem["degree"],
        "nu": problem["nu"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "rel_err": rel_err,
        "max_err": max_err,
        "scalar_rel_err": scalar_rel_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2D SUPG convection-diffusion (cufem vs. DOLFINx)")
    parser.add_argument("--n", type=int, default=32, help="Mesh subdivisions per axis")
    parser.add_argument(
        "--degree",
        type=int,
        default=1,
        help="Lagrange polynomial degree (strong-form -nu*div(grad(u)) omitted; exact for P1/Q1)",
    )
    parser.add_argument("--nu", type=float, default=1e-3, help="Diffusivity coefficient")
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
        nu=args.nu,
        cell_type=args.cell_type,
        backend=args.backend,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"supg_convection_diffusion ({comm.size} rank(s)) | 2D {res['cell_type']} "
            f"p={res['degree']} nu={res['nu']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, GMRES its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"||u||_L2={ci['l2_norm']:.12e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "GMRES+Jacobi" if comm.size > 1 else "LU"
            print(
                f"  dolfinx: {label}, reason={di['converged_reason']}, its={di['its']}, "
                f"solve={di['time_s']:.4f}s, ||u||_L2={di['l2_norm']:.12e}"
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
        raise SystemExit(f"L2 norm mismatch: scalar_rel_err={res['scalar_rel_err']:.3e}")


if __name__ == "__main__":
    main()
