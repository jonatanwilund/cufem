"""DOLFINx + cufem GPU-resident matrix-free advection-diffusion-reaction example.

Demonstrates idiomatic DOLFINx problem setup (Mesh, FunctionSpace, MeshTags, cross-space
DG0 Function coefficient, vector/scalar Constant, inhomogeneous DirichletBC, scalar
functional, and ADIOS2 VTX output) solved with either ``cufem.dolfinx.LinearProblem``,
plain ``dolfinx.fem.petsc.LinearProblem``, or both for side-by-side comparison.

Examples:
    # GPU solve with cufem (default)
    python examples/poisson.py --n 32

    # Compare cufem GPU vs. plain DOLFINx on the exact same discrete problem
    python examples/poisson.py --n 16 --backend both

    # Multi-GPU MPI comparison (1 rank per GPU)
    mpirun -n 2 python examples/poisson.py --n 16 --backend both

    # 3D Q2 hexahedral solve with VTX (.bp) output
    python examples/poisson.py --dim 3 --n 12 --output output/poisson_3d.bp
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import ufl
from dolfinx import fem, io, mesh
from mpi4py import MPI


def _create_mesh(dim: int, n: int, cell_type_name: str) -> Any:
    if dim == 2:
        ct_map = {
            "quadrilateral": mesh.CellType.quadrilateral,
            "triangle": mesh.CellType.triangle,
        }
        if cell_type_name not in ct_map:
            raise ValueError(
                f"Invalid 2D cell_type={cell_type_name!r}; use quadrilateral/triangle."
            )
        return mesh.create_unit_square(MPI.COMM_WORLD, n, n, ct_map[cell_type_name])
    ct_map3 = {
        "hexahedron": mesh.CellType.hexahedron,
        "tetrahedron": mesh.CellType.tetrahedron,
    }
    if cell_type_name not in ct_map3:
        raise ValueError(f"Invalid 3D cell_type={cell_type_name!r}; use hexahedron/tetrahedron.")
    return mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, ct_map3[cell_type_name])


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
    dim: int = 2,
    n: int = 32,
    degree: int = 2,
    cell_type: str | None = None,
) -> dict[str, Any]:
    """Construct the shared DOLFINx advection-diffusion-reaction problem."""
    ct_name = cell_type or ("quadrilateral" if dim == 2 else "hexahedron")
    msh = _create_mesh(dim, n, ct_name)
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("Lagrange", degree))
    W0 = fem.functionspace(msh, ("DG", 0))

    # Tag cells into two subdomains: x <= 0.5 (tag 1) and x > 0.5 (tag 2)
    n_local_cells = int(msh.topology.index_map(tdim).size_local)
    all_cells = np.arange(n_local_cells, dtype=np.int32)
    left_cells = mesh.locate_entities(msh, tdim, lambda x: x[0] <= 0.5 + 1e-12)
    left_cells = left_cells[left_cells < n_local_cells]
    cell_vals = np.full(all_cells.size, 2, dtype=np.int32)
    cell_vals[left_cells] = 1
    cell_tags = mesh.meshtags(msh, tdim, all_cells, cell_vals)

    # Tag exterior facets: y=0 Robin (tag 10), y=1 Neumann (tag 20)
    robin_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 0.0))
    neum_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 1.0))
    f_idx = np.concatenate([robin_facets, neum_facets]).astype(np.int32)
    f_vals = np.concatenate(
        [
            np.full(robin_facets.size, 10, dtype=np.int32),
            np.full(neum_facets.size, 20, dtype=np.int32),
        ]
    )
    order = np.argsort(f_idx)
    facet_tags = mesh.meshtags(msh, fdim, f_idx[order], f_vals[order])

    # Cross-space DG0 diffusivity and vector/scalar DOLFINx Constants
    kappa = fem.Function(W0)
    kappa.interpolate(lambda x: 1.0 + 0.5 * x[0] + 0.25 * x[1])
    wind = np.array([0.3, -0.2] if dim == 2 else [0.3, -0.2, 0.1], dtype=np.float64)
    beta = fem.Constant(msh, wind)
    robin_alpha = fem.Constant(msh, np.float64(1.5))

    dx = ufl.Measure("dx", domain=msh, subdomain_data=cell_tags)
    ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    x = ufl.SpatialCoordinate(msh)

    a = (
        kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(1)
        + 2.0 * kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(2)
        + ufl.dot(beta, ufl.grad(u)) * v * dx
        + robin_alpha * u * v * ds(10)
    )
    L = (1.0 + x[0] * x[1]) * v * dx + 0.5 * v * ds(20)

    # Inhomogeneous Dirichlet BC on x = 0 and x = 1
    dir_facets = mesh.locate_entities_boundary(
        msh, fdim, lambda x: np.isclose(x[0], 0.0) | np.isclose(x[0], 1.0)
    )
    dir_dofs = fem.locate_dofs_topological(V, fdim, dir_facets)
    u_D = fem.Function(V)
    u_D.interpolate(lambda x: 1.0 + 0.5 * x[0] - 0.3 * x[1] ** 2)
    bcs = [fem.dirichletbc(u_D, dir_dofs)]

    comm = msh.comm
    n_cells = int(comm.allreduce(n_local_cells, op=MPI.SUM))
    n_dofs = int(comm.allreduce(int(V.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V": V,
        "a": a,
        "L": L,
        "dx": dx,
        "ds": ds,
        "bcs": bcs,
        "cell_tags": cell_tags,
        "facet_tags": facet_tags,
        "kappa": kappa,
        "beta": beta,
        "robin_alpha": robin_alpha,
        "dir_facets": dir_facets,
        "fdim": fdim,
        "dim": dim,
        "degree": degree,
        "cell_type": ct_name,
        "n_cells": n_cells,
        "n_dofs": n_dofs,
    }


def _functional(u_sol: Any, dx: Any, ds: Any) -> ufl.Form:
    return (ufl.inner(ufl.grad(u_sol), ufl.grad(u_sol)) + u_sol * u_sol) * dx(1) + u_sol * ds(10)


def solve_cufem(
    problem: dict[str, Any],
    *,
    pc: str = "jacobi",
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Solve the problem GPU-resident using ``cufem.dolfinx.LinearProblem``."""
    import contextlib

    import cufem.dolfinx as cdx

    if pc not in ("jacobi", "pmg"):
        raise ValueError(f"Invalid pc={pc!r}; choose 'jacobi' or 'pmg'.")
    degree = int(problem["degree"])
    if pc == "pmg" and degree < 2:
        raise ValueError("p-multigrid (--pc pmg) requires --degree >= 2.")

    V = problem["V"]
    u_gpu = fem.Function(V, name="u")
    ksp_opts: dict[str, Any] = (
        {"ksp_type": "fgmres", "ksp_rtol": 1e-12, "ksp_max_it": 500}
        if pc == "pmg"
        else {"ksp_type": "bcgs", "pc_type": "jacobi", "ksp_rtol": 1e-12, "ksp_max_it": 2000}
    )
    t0 = time.perf_counter()
    with (
        contextlib.ExitStack() as stack,
        cdx.LinearProblem(
            problem["a"],
            problem["L"],
            bcs=problem["bcs"],
            u=u_gpu,
            petsc_options=ksp_opts,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        ) as prob,
    ):
        if pc == "pmg":
            msh = problem["msh"]
            dx, ds = problem["dx"], problem["ds"]
            kappa, beta, robin_alpha = problem["kappa"], problem["beta"], problem["robin_alpha"]
            dir_facets, fdim = problem["dir_facets"], problem["fdim"]
            degrees = [1, degree] if degree <= 3 else [1, 2, degree]
            spaces = []
            a_levels = []
            bcs_levels = []
            for p_lvl in degrees:
                if p_lvl == degree:
                    V_l = V
                    a_l = problem["a"]
                    bcs_l = problem["bcs"]
                else:
                    V_l = fem.functionspace(msh, ("Lagrange", p_lvl))
                    ul, vl = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
                    a_l = (
                        kappa * ufl.inner(ufl.grad(ul), ufl.grad(vl)) * dx(1)
                        + 2.0 * kappa * ufl.inner(ufl.grad(ul), ufl.grad(vl)) * dx(2)
                        + ufl.dot(beta, ufl.grad(ul)) * vl * dx
                        + robin_alpha * ul * vl * ds(10)
                    )
                    dofs_l = fem.locate_dofs_topological(V_l, fdim, dir_facets)
                    bcs_l = [fem.dirichletbc(np.float64(0.0), dofs_l, V_l)]
                spaces.append(V_l)
                a_levels.append(a_l)
                bcs_levels.append(bcs_l)
            pmg = stack.enter_context(
                cdx.p_multigrid(
                    a_levels,
                    spaces,
                    bcs=bcs_levels,
                    cell_tags=problem["cell_tags"],
                    facet_tags=problem["facet_tags"],
                    fine_shell=prob.shell,
                    assemble_coarse=True,
                    smoother_type="gmres",
                    coarse_pc_type="gamg",
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                )
            )
            pmg.configure_pc(prob.ksp.getPC())
        t_compile = time.perf_counter() - t0
        t1 = time.perf_counter()
        prob.solve()
        t_solve = time.perf_counter() - t1
        its = int(prob.ksp.getIterationNumber())
        reason = int(prob.ksp.getConvergedReason())

    j_gpu = float(
        cdx.assemble_scalar(
            _functional(u_gpu, problem["dx"], problem["ds"]),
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
        "pc": pc,
    }


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Solve the exact same problem on CPU using ``dolfinx.fem.petsc.LinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    comm = problem["msh"].comm
    ref_opts: dict[str, Any] = (
        {"ksp_type": "bcgs", "pc_type": "jacobi", "ksp_rtol": 1e-13, "ksp_max_it": 2000}
        if comm.size > 1
        else {"ksp_type": "preonly", "pc_type": "lu"}
    )
    t0 = time.perf_counter()
    ref_prob = fem_petsc.LinearProblem(
        problem["a"],
        problem["L"],
        bcs=problem["bcs"],
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_poisson_",
    )
    u_ref = ref_prob.solve()
    t_solve = time.perf_counter() - t0
    u_ref.name = "u"
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    j_local = float(fem.assemble_scalar(fem.form(_functional(u_ref, problem["dx"], problem["ds"]))))
    j_ref = float(comm.allreduce(j_local, op=MPI.SUM))
    return u_ref, {
        "time_s": t_solve,
        "its": its,
        "converged_reason": reason,
        "scalar": j_ref,
    }


def run(
    *,
    dim: int = 2,
    n: int = 32,
    degree: int = 2,
    cell_type: str | None = None,
    backend: str = "cufem",
    pc: str = "jacobi",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the Poisson advection-diffusion-reaction example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(dim=dim, n=n, degree=degree, cell_type=cell_type)
    comm = problem["msh"].comm

    cufem_info: dict[str, Any] | None = None
    dolfinx_info: dict[str, Any] | None = None
    u_gpu = None
    u_ref = None

    if backend in ("cufem", "both"):
        u_gpu, cufem_info = solve_cufem(
            problem, pc=pc, compile_options=compile_options, warn_on_spills=warn_on_spills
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
        u_out = u_gpu if u_gpu is not None else u_ref
        with io.VTXWriter(comm, output, [u_out], engine="BP4") as vtx:
            vtx.write(0.0)

    return {
        "name": "poisson",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "dim": problem["dim"],
        "degree": problem["degree"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "rel_err": rel_err,
        "max_err": max_err,
        "scalar_rel_err": scalar_rel_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Advection-diffusion-reaction example (cufem vs. DOLFINx)"
    )
    parser.add_argument("--dim", type=int, choices=(2, 3), default=2)
    parser.add_argument("--n", type=int, default=32, help="Mesh subdivisions per axis")
    parser.add_argument("--degree", type=int, default=2, help="Lagrange polynomial degree")
    parser.add_argument(
        "--cell-type",
        type=str,
        default=None,
        help="quadrilateral|triangle (2D) or hexahedron|tetrahedron (3D)",
    )
    parser.add_argument(
        "--backend",
        choices=("cufem", "dolfinx", "both"),
        default="cufem",
        help="Solver backend to run",
    )
    parser.add_argument(
        "--pc",
        choices=("jacobi", "pmg"),
        default="jacobi",
        help="cufem preconditioner ('jacobi' or scalable 'pmg' p-multigrid with PCGAMG coarse)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional ADIOS2 VTX (.bp) output directory for the solution",
    )
    args = parser.parse_args()

    res = run(
        dim=args.dim,
        n=args.n,
        degree=args.degree,
        cell_type=args.cell_type,
        backend=args.backend,
        pc=args.pc,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"poisson ({comm.size} rank(s)) | {res['dim']}D {res['cell_type']} "
            f"p={res['degree']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            ksp_label = "FGMRES+PMG" if ci.get("pc") == "pmg" else "BCGS"
            print(
                f"  cufem:   reason={ci['converged_reason']}, {ksp_label} its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, J={ci['scalar']:.12e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "BCGS+Jacobi" if comm.size > 1 else "LU"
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
