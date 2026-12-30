"""Taylor-Hood incompressible Stokes lid-driven cavity example (cufem vs. DOLFINx).

Demonstrates mixed saddle-point ``BlockMatShell`` (``MatNest``) with a pressure mass-matrix
Schur preconditioner ``P``, exact constant-pressure ``MatNullSpace``, ``MINRES`` +
``PCFIELDSPLIT`` on GPU, and comparison against nested ``dolfinx.fem.petsc.LinearProblem``.

Examples:
    # 2D Q2/Q1 lid-driven cavity on GPU (default)
    python examples/stokes.py --n 16

    # Compare cufem GPU vs. plain DOLFINx
    python examples/stokes.py --n 12 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/stokes.py --n 12 --backend both

    # Export velocity (output/stokes.bp) and pressure (output/stokes_p.bp)
    python examples/stokes.py --n 16 --output output/stokes.bp
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

import basix.ufl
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


def _zero_mean_pressure_error(comm: Any, V_p: Any, p_a: Any, p_b: Any) -> tuple[float, float]:
    vol_local = float(fem.assemble_scalar(fem.form(1.0 * ufl.dx(domain=V_p.mesh))))
    vol = float(comm.allreduce(vol_local, op=MPI.SUM))
    mean_a = (
        float(comm.allreduce(float(fem.assemble_scalar(fem.form(p_a * ufl.dx))), op=MPI.SUM)) / vol
    )
    mean_b = (
        float(comm.allreduce(float(fem.assemble_scalar(fem.form(p_b * ufl.dx))), op=MPI.SUM)) / vol
    )
    n_owned = int(V_p.dofmap.index_map.size_local)
    pa = p_a.x.array[:n_owned] - mean_a
    pb = p_b.x.array[:n_owned] - mean_b
    diff = pa - pb
    local_max = float(np.max(np.abs(diff))) if n_owned > 0 else 0.0
    max_err = float(comm.allreduce(local_max, op=MPI.MAX))
    diff_sq = float(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM))
    ref_sq = float(comm.allreduce(float(np.dot(pb, pb)), op=MPI.SUM))
    rel_err = float(np.sqrt(diff_sq) / max(np.sqrt(ref_sq), 1e-30))
    return rel_err, max_err


def build_problem(
    dim: int = 2,
    n: int = 16,
    degree: int = 2,
    cell_type: str | None = None,
) -> dict[str, Any]:
    """Construct the shared Taylor-Hood regularized lid-driven cavity Stokes problem."""
    if degree < 2:
        raise ValueError("Taylor-Hood Stokes requires velocity degree >= 2.")
    if dim == 2:
        ct_name = cell_type or "quadrilateral"
        ct_map = {
            "quadrilateral": mesh.CellType.quadrilateral,
            "triangle": mesh.CellType.triangle,
        }
        if ct_name not in ct_map:
            raise ValueError(f"Invalid 2D cell_type={ct_name!r}; use quadrilateral or triangle.")
        msh = mesh.create_unit_square(MPI.COMM_WORLD, n, n, ct_map[ct_name])
    else:
        ct_name = cell_type or "hexahedron"
        ct_map3 = {
            "hexahedron": mesh.CellType.hexahedron,
            "tetrahedron": mesh.CellType.tetrahedron,
        }
        if ct_name not in ct_map3:
            raise ValueError(f"Invalid 3D cell_type={ct_name!r}; use hexahedron or tetrahedron.")
        msh = mesh.create_unit_cube(MPI.COMM_WORLD, n, n, n, ct_map3[ct_name])

    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V_u = fem.functionspace(msh, ("Lagrange", degree, (dim,)))
    V_p = fem.functionspace(msh, ("Lagrange", degree - 1))

    # Smooth lid velocity on y = 1 (zero at corners/edges -> exact pressure nullspace)
    lid_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: np.isclose(x[1], 1.0))
    wall_facets = mesh.locate_entities_boundary(msh, fdim, lambda x: ~np.isclose(x[1], 1.0))
    lid_dofs = fem.locate_dofs_topological(V_u, fdim, lid_facets)
    wall_dofs = fem.locate_dofs_topological(V_u, fdim, wall_facets)

    u_lid = fem.Function(V_u)
    if dim == 2:
        u_lid.interpolate(
            lambda x: np.vstack([16.0 * x[0] ** 2 * (1.0 - x[0]) ** 2, np.zeros_like(x[0])])
        )
    else:
        u_lid.interpolate(
            lambda x: np.vstack(
                [
                    256.0 * x[0] ** 2 * (1.0 - x[0]) ** 2 * x[2] ** 2 * (1.0 - x[2]) ** 2,
                    np.zeros_like(x[0]),
                    np.zeros_like(x[0]),
                ]
            )
        )

    bcs_u = [
        fem.dirichletbc(u_lid, lid_dofs),
        fem.dirichletbc(np.zeros(dim, dtype=np.float64), wall_dofs, V_u),
    ]

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_u_dofs = int(
        comm.allreduce(int(V_u.dofmap.index_map.size_local) * int(V_u.dofmap.bs), op=MPI.SUM)
    )
    n_p_dofs = int(comm.allreduce(int(V_p.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V_u": V_u,
        "V_p": V_p,
        "bcs_u": bcs_u,
        "lid_facets": lid_facets,
        "wall_facets": wall_facets,
        "fdim": fdim,
        "dim": dim,
        "degree": degree,
        "cell_type": ct_name,
        "n_cells": n_cells,
        "n_u_dofs": n_u_dofs,
        "n_p_dofs": n_p_dofs,
        "n_dofs": n_u_dofs + n_p_dofs,
    }


def solve_cufem(
    problem: dict[str, Any],
    *,
    pc: str = "jacobi",
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Solve Stokes GPU-resident via ``BlockMatShell`` + ``MINRES`` + ``PCFIELDSPLIT``."""
    import contextlib

    from petsc4py import PETSc

    import cufem.dolfinx as cdx
    from cufem.petsc import set_pc_jacobi_fix_diagonal

    if pc not in ("jacobi", "pmg"):
        raise ValueError(f"Invalid pc={pc!r}; choose 'jacobi' or 'pmg'.")

    msh = problem["msh"]
    V_u = problem["V_u"]
    V_p = problem["V_p"]
    comm = msh.comm
    dim = int(problem["dim"])
    degree = int(problem["degree"])

    W = ufl.FunctionSpace(
        msh.ufl_domain(),
        basix.ufl.mixed_element([V_u.ufl_element(), V_p.ufl_element()]),
    )
    u_m, p_m = ufl.TrialFunctions(W)
    v_m, q_m = ufl.TestFunctions(W)
    a_stokes = (
        ufl.inner(ufl.grad(u_m), ufl.grad(v_m)) - p_m * ufl.div(v_m) - q_m * ufl.div(u_m)
    ) * ufl.dx
    P_stokes = (ufl.inner(ufl.grad(u_m), ufl.grad(v_m)) + p_m * q_m) * ufl.dx

    u_gpu = fem.Function(V_u, name="u")
    p_gpu = fem.Function(V_p, name="p")

    t0 = time.perf_counter()
    with (
        contextlib.ExitStack() as stack,
        cdx.block_mat_shell(
            a_stokes,
            [V_u, V_p],
            P=P_stokes,
            bcs=[problem["bcs_u"], []],
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        ) as bshell,
    ):
        ns_vec = bshell.create_nest_vec()
        b_nest = bshell.create_nest_vec()
        x_nest = bshell.create_nest_vec()
        ksp = PETSc.KSP().create(comm=comm)
        try:
            u_ns, p_ns = ns_vec.getNestSubVecs()
            u_ns.set(0.0)
            p_ns.set(1.0)
            ns_vec.normalize()
            ns = bshell.set_nullspace([ns_vec], transpose=True)

            ksp.setOperators(bshell.mat, bshell.p_mat)
            ksp.setType("minres")
            ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=500)
            ksp_pc = ksp.getPC()
            ksp_pc.setType("fieldsplit")
            is_u, is_p = bshell.get_fieldsplit_is()
            ksp_pc.setFieldSplitIS(("u", is_u), ("p", is_p))
            ksp_pc.setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
            if pc == "pmg":
                assert bshell.p_shell is not None
                u_fine_shell = bshell.p_shell.sub_shells[0][0]
                assert u_fine_shell is not None
                all_bdry = np.concatenate([problem["lid_facets"], problem["wall_facets"]])
                fdim = problem["fdim"]
                u_zero = np.zeros(dim, dtype=np.float64)
                degrees = [1, degree] if degree <= 3 else [1, 2, degree]
                u_spaces = []
                a_u_levels = []
                bcs_u_levels = []
                for p_lvl in degrees:
                    V_l = (
                        V_u
                        if p_lvl == degree
                        else fem.functionspace(msh, ("Lagrange", p_lvl, (dim,)))
                    )
                    ul, vl = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
                    a_u_levels.append(ufl.inner(ufl.grad(ul), ufl.grad(vl)) * ufl.dx)
                    dofs_l = fem.locate_dofs_topological(V_l, fdim, all_bdry)
                    bcs_u_levels.append([fem.dirichletbc(u_zero, dofs_l, V_l)])
                    u_spaces.append(V_l)
                pmg_u = stack.enter_context(
                    cdx.p_multigrid(
                        a_u_levels,
                        u_spaces,
                        bcs=bcs_u_levels,
                        fine_shell=u_fine_shell,
                        assemble_coarse=True,
                        coarse_pc_type="gamg",
                        compile_options=compile_options,
                        warn_on_spills=warn_on_spills,
                    )
                )
                pmg_u.attach_to_fieldsplit(ksp_pc, split=0, sub_ksp_type="preonly")
                _, sub_p = ksp_pc.getFieldSplitSubKSP()
            else:
                ksp_pc.setUp()
                sub_u, sub_p = ksp_pc.getFieldSplitSubKSP()
                sub_u.setType("cg")
                sub_u.getPC().setType("jacobi")
                set_pc_jacobi_fix_diagonal(sub_u.getPC(), False)
                sub_u.setTolerances(rtol=1e-7)
            sub_p.setType("cg")
            sub_p.getPC().setType("jacobi")
            set_pc_jacobi_fix_diagonal(sub_p.getPC(), False)
            sub_p.setTolerances(rtol=1e-7)
            t_compile = time.perf_counter() - t0

            t1 = time.perf_counter()
            b_nest.set(0.0)
            bshell.lift_rhs(b_nest)
            ns.remove(b_nest)
            x_nest.set(0.0)
            ksp.solve(b_nest, x_nest)
            t_solve = time.perf_counter() - t1
            its = int(ksp.getIterationNumber())
            reason = int(ksp.getConvergedReason())

            u_sol, p_sol = x_nest.getNestSubVecs()
            cdx.cuda_vec_to_function(u_sol, u_gpu, scatter_forward=True)
            cdx.cuda_vec_to_function(p_sol, p_gpu, scatter_forward=True)
        finally:
            ksp.destroy()
            ns_vec.destroy()
            b_nest.destroy()
            x_nest.destroy()

    return (
        u_gpu,
        p_gpu,
        {
            "time_s": t_solve,
            "compile_s": t_compile,
            "its": its,
            "converged_reason": reason,
            "pc": pc,
        },
    )


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    """Solve Stokes on CPU via nested ``dolfinx.fem.petsc.LinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc
    from petsc4py import PETSc

    msh = problem["msh"]
    V_u = problem["V_u"]
    V_p = problem["V_p"]
    comm = msh.comm

    u, p = ufl.TrialFunction(V_u), ufl.TrialFunction(V_p)
    v, q = ufl.TestFunction(V_u), ufl.TestFunction(V_p)
    a00 = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    a01 = -p * ufl.div(v) * ufl.dx
    a10 = -q * ufl.div(u) * ufl.dx
    a_pmass = p * q * ufl.dx

    f0 = fem.Constant(msh, np.zeros(problem["dim"], dtype=np.float64))
    f1 = fem.Constant(msh, np.float64(0.0))
    L0 = ufl.inner(f0, v) * ufl.dx
    L1 = f1 * q * ufl.dx

    u_ref = fem.Function(V_u, name="u")
    p_ref = fem.Function(V_p, name="p")

    ref_opts = {
        "ksp_type": "minres",
        "ksp_rtol": 1e-11,
        "ksp_atol": 1e-13,
        "ksp_max_it": 500,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "fieldsplit_u_0_ksp_type": "cg",
        "fieldsplit_u_0_pc_type": "jacobi",
        "fieldsplit_u_0_ksp_rtol": 1e-7,
        "fieldsplit_p_1_ksp_type": "cg",
        "fieldsplit_p_1_pc_type": "jacobi",
        "fieldsplit_p_1_ksp_rtol": 1e-7,
    }
    t0 = time.perf_counter()
    ref_prob = fem_petsc.LinearProblem(
        [[a00, a01], [a10, None]],
        [L0, L1],
        P=[[a00, None], [None, a_pmass]],
        bcs=problem["bcs_u"],
        u=[u_ref, p_ref],
        kind="nest",
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_stokes_",
    )
    u_ns_tmp = u_ref.x.petsc_vec.duplicate()
    p_ns_tmp = p_ref.x.petsc_vec.duplicate()
    ns_vec = PETSc.Vec().createNest([u_ns_tmp, p_ns_tmp], comm=comm)
    u_ns_tmp.destroy()
    p_ns_tmp.destroy()
    ns = None
    try:
        u_ns, p_ns = ns_vec.getNestSubVecs()
        u_ns.set(0.0)
        p_ns.set(1.0)
        ns_vec.normalize()
        ns = PETSc.NullSpace().create(constant=False, vectors=[ns_vec], comm=comm)
        ref_prob.A.setNullSpace(ns)
        ref_prob.A.setTransposeNullSpace(ns)
        ref_prob.solve()
    finally:
        ns_vec.destroy()
        if ns is not None:
            ns.destroy()
    t_solve = time.perf_counter() - t0
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    return (
        u_ref,
        p_ref,
        {
            "time_s": t_solve,
            "its": its,
            "converged_reason": reason,
        },
    )


def run(
    *,
    dim: int = 2,
    n: int = 16,
    degree: int = 2,
    cell_type: str | None = None,
    backend: str = "cufem",
    pc: str = "jacobi",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the Taylor-Hood Stokes lid-driven cavity example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(dim=dim, n=n, degree=degree, cell_type=cell_type)
    comm = problem["msh"].comm

    cufem_info: dict[str, Any] | None = None
    dolfinx_info: dict[str, Any] | None = None
    u_gpu = p_gpu = None
    u_ref = p_ref = None

    if backend in ("cufem", "both"):
        u_gpu, p_gpu, cufem_info = solve_cufem(
            problem, pc=pc, compile_options=compile_options, warn_on_spills=warn_on_spills
        )
    if backend in ("dolfinx", "both"):
        u_ref, p_ref, dolfinx_info = solve_dolfinx(problem)

    u_rel_err: float | None = None
    p_rel_err: float | None = None
    rel_err: float | None = None
    max_err: float | None = None
    speedup: float | None = None
    if cufem_info is not None and dolfinx_info is not None:
        u_rel_err, u_max = _rel_and_max_error(comm, problem["V_u"], u_gpu, u_ref)
        p_rel_err, p_max = _zero_mean_pressure_error(comm, problem["V_p"], p_gpu, p_ref)
        rel_err = max(u_rel_err, p_rel_err)
        max_err = max(u_max, p_max)
        speedup = dolfinx_info["time_s"] / max(cufem_info["time_s"], 1e-12)

    if output:
        u_out = u_gpu if u_gpu is not None else u_ref
        p_out = p_gpu if p_gpu is not None else p_ref
        out_path = Path(output)
        p_path = out_path.with_name(f"{out_path.stem}_p{out_path.suffix}")
        with io.VTXWriter(comm, str(out_path), [u_out], engine="BP4") as vtx:
            vtx.write(0.0)
        with io.VTXWriter(comm, str(p_path), [p_out], engine="BP4") as vtx_p:
            vtx_p.write(0.0)

    return {
        "name": "stokes",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "dim": problem["dim"],
        "degree": problem["degree"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "u_rel_err": u_rel_err,
        "p_rel_err": p_rel_err,
        "rel_err": rel_err,
        "max_err": max_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Taylor-Hood Stokes lid-driven cavity (cufem vs. DOLFINx)"
    )
    parser.add_argument("--dim", type=int, choices=(2, 3), default=2)
    parser.add_argument("--n", type=int, default=16, help="Mesh subdivisions per axis")
    parser.add_argument(
        "--degree", type=int, default=2, help="Velocity degree (pressure uses degree - 1)"
    )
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
        help="cufem velocity-block preconditioner ('jacobi' or scalable 'pmg' with PCGAMG)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional ADIOS2 VTX (.bp) output path for velocity (pressure adds _p)",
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
            f"stokes ({comm.size} rank(s)) | {res['dim']}D {res['cell_type']} "
            f"Q{res['degree']}/Q{res['degree'] - 1} "
            f"({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, MINRES+{ci.get('pc', 'jacobi')} "
                f"its={ci['its']}, compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            print(
                f"  dolfinx: MINRES+FieldSplit, reason={di['converged_reason']}, "
                f"its={di['its']}, solve={di['time_s']:.4f}s"
            )
        if res["rel_err"] is not None:
            print(
                f"  compare: u_rel_err={res['u_rel_err']:.3e}, p_rel_err={res['p_rel_err']:.3e}, "
                f"speedup={res['speedup']:.2f}x"
            )
        if args.output:
            print(f"  output:  {args.output}")

    if res["cufem"] is not None and res["cufem"]["converged_reason"] <= 0:
        raise SystemExit(f"cufem solve failed: reason={res['cufem']['converged_reason']}")
    if res["dolfinx"] is not None and res["dolfinx"]["converged_reason"] <= 0:
        raise SystemExit(f"dolfinx solve failed: reason={res['dolfinx']['converged_reason']}")
    if res["u_rel_err"] is not None and res["u_rel_err"] > 1e-8:
        raise SystemExit(f"Velocity mismatch: u_rel_err={res['u_rel_err']:.3e}")
    if res["p_rel_err"] is not None and res["p_rel_err"] > 1e-7:
        raise SystemExit(f"Pressure mismatch: p_rel_err={res['p_rel_err']:.3e}")


if __name__ == "__main__":
    main()
