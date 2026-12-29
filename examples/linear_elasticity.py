"""3D linear elasticity cantilevered beam example (cufem vs. DOLFINx).

Demonstrates vector Lagrange elements, isotropic Lamé elasticity, body force + end shear
traction via ``MeshTags``, clamped Dirichlet BC, nodal ``BlockJacobiPC`` preconditioning
on GPU, elastic strain energy assembly, and optional ADIOS2 VTX output.

Examples:
    # 3D Q2 hexahedral cantilevered beam on GPU (default)
    python examples/linear_elasticity.py --n 6

    # Compare cufem GPU (CG + BlockJacobiPC) vs. plain DOLFINx
    python examples/linear_elasticity.py --n 4 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/linear_elasticity.py --n 4 --backend both

    # Export displacement field to VTX (.bp)
    python examples/linear_elasticity.py --n 6 --output output/elasticity.bp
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


def _stress(w: Any, mu: float, lam: float) -> Any:
    eps = ufl.sym(ufl.grad(w))
    return 2.0 * mu * eps + lam * ufl.tr(eps) * ufl.Identity(3)


def build_problem(
    n: int = 6,
    degree: int = 2,
    cell_type: str = "hexahedron",
) -> dict[str, Any]:
    """Construct the shared 3D cantilevered linear elasticity problem."""
    ct_map = {
        "hexahedron": mesh.CellType.hexahedron,
        "tetrahedron": mesh.CellType.tetrahedron,
    }
    if cell_type not in ct_map:
        raise ValueError(f"Invalid cell_type={cell_type!r}; use hexahedron or tetrahedron.")

    length = 4.0
    width = 1.0
    msh = mesh.create_box(
        MPI.COMM_WORLD,
        [np.array([0.0, 0.0, 0.0]), np.array([length, width, width])],
        [4 * n, n, n],
        ct_map[cell_type],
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
    n_dofs = int(
        comm.allreduce(int(V.dofmap.index_map.size_local) * int(V.dofmap.bs), op=MPI.SUM)
    )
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
        "cell_type": cell_type,
        "n_cells": n_cells,
        "n_dofs": n_dofs,
    }


def _energy_form(u_sol: Any, mu: float, lam: float) -> ufl.Form:
    return 0.5 * ufl.inner(_stress(u_sol, mu, lam), ufl.grad(u_sol)) * ufl.dx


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


def solve_cufem(
    problem: dict[str, Any],
    *,
    pc: str = "block_jacobi",
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Solve 3D linear elasticity GPU-resident using CG + BlockJacobiPC, Jacobi, or PMG."""
    import contextlib

    import cufem.dolfinx as cdx

    if pc not in ("block_jacobi", "jacobi", "pmg"):
        raise ValueError(f"Invalid pc={pc!r}; choose 'block_jacobi', 'jacobi', or 'pmg'.")
    degree = int(problem["degree"])
    if pc == "pmg" and degree < 2:
        raise ValueError("p-multigrid (--pc pmg) requires --degree >= 2.")

    u_gpu = fem.Function(problem["V"], name="u")
    ksp_opts: dict[str, Any] = {
        "ksp_type": "cg",
        "ksp_rtol": 1e-12,
        "ksp_atol": 1e-14,
        "ksp_max_it": 2000,
    }
    if pc == "jacobi":
        ksp_opts["pc_type"] = "jacobi"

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
        if pc == "block_jacobi":
            prob.shell.attach_block_jacobi(prob.ksp.getPC())
        elif pc == "pmg":
            msh = problem["msh"]
            mu, lam = problem["mu"], problem["lam"]
            clamp_facets, fdim = problem["clamp_facets"], problem["fdim"]
            degrees = [1, degree] if degree <= 3 else [1, 2, degree]
            spaces = []
            a_levels = []
            bcs_levels = []
            u_zero = np.zeros(3, dtype=np.float64)
            for p_lvl in degrees:
                if p_lvl == degree:
                    V_l = problem["V"]
                    a_l = problem["a"]
                    bcs_l = problem["bcs"]
                else:
                    V_l = fem.functionspace(msh, ("Lagrange", p_lvl, (3,)))
                    ul, vl = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
                    a_l = ufl.inner(_stress(ul, mu, lam), ufl.grad(vl)) * ufl.dx
                    dofs_l = fem.locate_dofs_topological(V_l, fdim, clamp_facets)
                    bcs_l = [fem.dirichletbc(u_zero, dofs_l, V_l)]
                spaces.append(V_l)
                a_levels.append(a_l)
                bcs_levels.append(bcs_l)
            rbm = _rigid_body_modes_3d(spaces[0], bcs=bcs_levels[0])
            pmg = stack.enter_context(
                cdx.p_multigrid(
                    a_levels,
                    spaces,
                    bcs=bcs_levels,
                    fine_shell=prob.shell,
                    assemble_coarse=True,
                    smoother_pc_type="block_jacobi",
                    coarse_pc_type="gamg",
                    coarse_near_nullspace=rbm,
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

    energy = float(
        cdx.assemble_scalar(
            _energy_form(u_gpu, problem["mu"], problem["lam"]),
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    )
    return u_gpu, {
        "time_s": t_solve,
        "compile_s": t_compile,
        "its": its,
        "converged_reason": reason,
        "energy": energy,
        "pc": pc,
    }


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, dict[str, Any]]:
    """Solve the exact same problem on CPU using ``dolfinx.fem.petsc.LinearProblem``."""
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
        petsc_options_prefix="dolfinx_elast_",
    )
    u_ref = ref_prob.solve()
    t_solve = time.perf_counter() - t0
    u_ref.name = "u"
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    e_local = float(
        fem.assemble_scalar(fem.form(_energy_form(u_ref, problem["mu"], problem["lam"])))
    )
    energy = float(comm.allreduce(e_local, op=MPI.SUM))
    return u_ref, {
        "time_s": t_solve,
        "its": its,
        "converged_reason": reason,
        "energy": energy,
    }


def run(
    *,
    n: int = 6,
    degree: int = 2,
    cell_type: str = "hexahedron",
    backend: str = "cufem",
    pc: str = "block_jacobi",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 3D linear elasticity example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, degree=degree, cell_type=cell_type)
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
    energy_rel_err: float | None = None
    speedup: float | None = None
    if cufem_info is not None and dolfinx_info is not None:
        rel_err, max_err = _rel_and_max_error(comm, problem["V"], u_gpu, u_ref)
        e_gpu = cufem_info["energy"]
        e_ref = dolfinx_info["energy"]
        energy_rel_err = abs(e_gpu - e_ref) / max(abs(e_ref), 1e-30)
        speedup = dolfinx_info["time_s"] / max(cufem_info["time_s"], 1e-12)

    if output:
        u_out = u_gpu if u_gpu is not None else u_ref
        with io.VTXWriter(comm, output, [u_out], engine="BP4") as vtx:
            vtx.write(0.0)

    return {
        "name": "linear_elasticity",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "degree": problem["degree"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "rel_err": rel_err,
        "max_err": max_err,
        "energy_rel_err": energy_rel_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="3D linear elasticity cantilevered beam (cufem vs. DOLFINx)"
    )
    parser.add_argument("--n", type=int, default=6, help="Subdivisions along beam thickness")
    parser.add_argument("--degree", type=int, default=2, help="Lagrange polynomial degree")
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
        "--pc",
        choices=("block_jacobi", "jacobi", "pmg"),
        default="block_jacobi",
        help="cufem preconditioner ('block_jacobi', 'jacobi', or scalable 'pmg' with PCGAMG)",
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
        cell_type=args.cell_type,
        backend=args.backend,
        pc=args.pc,
        output=args.output,
    )
    comm = MPI.COMM_WORLD
    if comm.rank == 0:
        print(
            f"linear_elasticity ({comm.size} rank(s)) | 3D {res['cell_type']} "
            f"p={res['degree']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, CG+{ci.get('pc', 'block_jacobi')} "
                f"its={ci['its']}, compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"E={ci['energy']:.12e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            label = "CG+Jacobi" if comm.size > 1 else "LU"
            print(
                f"  dolfinx: {label}, reason={di['converged_reason']}, its={di['its']}, "
                f"solve={di['time_s']:.4f}s, E={di['energy']:.12e}"
            )
        if res["rel_err"] is not None:
            print(
                f"  compare: rel_err={res['rel_err']:.3e}, max_err={res['max_err']:.3e}, "
                f"energy_rel_err={res['energy_rel_err']:.3e}, speedup={res['speedup']:.2f}x"
            )
        if args.output:
            print(f"  output:  {args.output}")

    if res["cufem"] is not None and res["cufem"]["converged_reason"] <= 0:
        raise SystemExit(f"cufem solve failed: reason={res['cufem']['converged_reason']}")
    if res["dolfinx"] is not None and res["dolfinx"]["converged_reason"] <= 0:
        raise SystemExit(f"dolfinx solve failed: reason={res['dolfinx']['converged_reason']}")
    if res["rel_err"] is not None and res["rel_err"] > 1e-10:
        raise SystemExit(f"Verification failed: rel_err={res['rel_err']:.3e}")
    if res["energy_rel_err"] is not None and res["energy_rel_err"] > 1e-10:
        raise SystemExit(f"Energy mismatch: energy_rel_err={res['energy_rel_err']:.3e}")


if __name__ == "__main__":
    main()
