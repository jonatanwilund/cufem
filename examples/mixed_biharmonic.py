"""2D clamped mixed biharmonic example (Ciarlet-Raviart, cufem vs. DOLFINx).

Solves the fourth-order biharmonic equation ``Delta^2 u = f`` with clamped BCs
(``u = 0, du/dn = 0`` on the boundary) by introducing ``w = -Delta u`` as a symmetric
2-field ``BlockMatShell`` (``MatNest``) solved with ``MINRES`` + ``PCFIELDSPLIT`` using
the block-diagonal SPD preconditioner ``P = diag(M, K)``.

Examples:
    # 2D Q2 mixed biharmonic solve on GPU (default)
    python examples/mixed_biharmonic.py --n 12 --degree 2

    # Compare cufem GPU vs. plain DOLFINx
    python examples/mixed_biharmonic.py --n 8 --degree 2 --backend both

    # Multi-GPU MPI comparison
    mpirun -n 2 python examples/mixed_biharmonic.py --n 8 --degree 2 --backend both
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


def build_problem(
    n: int = 12,
    degree: int = 2,
    cell_type: str = "quadrilateral",
) -> dict[str, Any]:
    """Construct the shared 2D clamped Ciarlet-Raviart mixed biharmonic problem."""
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

    V_w = fem.functionspace(msh, ("Lagrange", degree))
    V_u = fem.functionspace(msh, ("Lagrange", degree))

    x = ufl.SpatialCoordinate(msh)
    # Clamped exact solution: u = 0 and du/dn = 0 on boundary of [0, 1]^2
    u_ex = (ufl.sin(np.pi * x[0]) ** 2) * (ufl.sin(np.pi * x[1]) ** 2)
    w_ex = -ufl.div(ufl.grad(u_ex))
    f_rhs = -ufl.div(ufl.grad(w_ex))

    bdry_facets = mesh.locate_entities_boundary(
        msh,
        fdim,
        lambda p: (
            np.isclose(p[0], 0.0)
            | np.isclose(p[0], 1.0)
            | np.isclose(p[1], 0.0)
            | np.isclose(p[1], 1.0)
        ),
    )
    u_dofs = fem.locate_dofs_topological(V_u, fdim, bdry_facets)
    bcs_u = [fem.dirichletbc(np.float64(0.0), u_dofs, V_u)]

    comm = msh.comm
    n_cells = int(comm.allreduce(int(msh.topology.index_map(tdim).size_local), op=MPI.SUM))
    n_w = int(comm.allreduce(int(V_w.dofmap.index_map.size_local), op=MPI.SUM))
    n_u = int(comm.allreduce(int(V_u.dofmap.index_map.size_local), op=MPI.SUM))
    return {
        "msh": msh,
        "V_w": V_w,
        "V_u": V_u,
        "u_ex": u_ex,
        "f_rhs": f_rhs,
        "bcs_u": bcs_u,
        "degree": degree,
        "cell_type": cell_type,
        "n_cells": n_cells,
        "n_dofs": n_w + n_u,
    }


def solve_cufem(
    problem: dict[str, Any],
    *,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> tuple[Any, Any, dict[str, Any]]:
    """Solve mixed biharmonic GPU-resident via ``BlockMatShell`` + ``MINRES``."""
    from petsc4py import PETSc

    import cufem.dolfinx as cdx

    msh = problem["msh"]
    V_w = problem["V_w"]
    V_u = problem["V_u"]
    comm = msh.comm

    W = ufl.FunctionSpace(
        msh.ufl_domain(),
        basix.ufl.mixed_element([V_w.ufl_element(), V_u.ufl_element()]),
    )
    w_m, u_m = ufl.TrialFunctions(W)
    q_m, v_m = ufl.TestFunctions(W)
    a_mix = (
        w_m * q_m
        - ufl.inner(ufl.grad(u_m), ufl.grad(q_m))
        - ufl.inner(ufl.grad(w_m), ufl.grad(v_m))
    ) * ufl.dx
    P_mix = (w_m * q_m + ufl.inner(ufl.grad(u_m), ufl.grad(v_m))) * ufl.dx
    L_u = -problem["f_rhs"] * ufl.TestFunction(V_u) * ufl.dx

    w_gpu = fem.Function(V_w, name="w")
    u_gpu = fem.Function(V_u, name="u")

    t0 = time.perf_counter()
    with cdx.block_mat_shell(
        a_mix,
        [V_w, V_u],
        P=P_mix,
        bcs=[[], problem["bcs_u"]],
        compile_options=compile_options,
        warn_on_spills=warn_on_spills,
    ) as bshell:
        b_nest = bshell.create_nest_vec()
        x_nest = bshell.create_nest_vec()
        ksp = PETSc.KSP().create(comm=comm)
        try:
            ksp.setOperators(bshell.mat, bshell.p_mat)
            ksp.setType("minres")
            ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=1500)
            pc = ksp.getPC()
            pc.setType("fieldsplit")
            is_w, is_u = bshell.get_fieldsplit_is()
            pc.setFieldSplitIS(("w", is_w), ("u", is_u))
            pc.setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
            pc.setUp()
            sub_w, sub_u = pc.getFieldSplitSubKSP()
            sub_w.setType("cg")
            sub_w.getPC().setType("jacobi")
            sub_w.setTolerances(rtol=1e-7)
            sub_u.setType("cg")
            sub_u.getPC().setType("jacobi")
            sub_u.setTolerances(rtol=1e-7)

            b_w, b_u = b_nest.getNestSubVecs()
            b_w.set(0.0)
            cdx.assemble_vector(
                L_u,
                out=b_u,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            )
            t_compile = time.perf_counter() - t0

            t1 = time.perf_counter()
            bshell.lift_rhs(b_nest)
            x_nest.set(0.0)
            ksp.solve(b_nest, x_nest)
            t_solve = time.perf_counter() - t1
            its = int(ksp.getIterationNumber())
            reason = int(ksp.getConvergedReason())

            w_sol, u_sol = x_nest.getNestSubVecs()
            cdx.cuda_vec_to_function(w_sol, w_gpu, scatter_forward=True)
            cdx.cuda_vec_to_function(u_sol, u_gpu, scatter_forward=True)
        finally:
            ksp.destroy()
            b_nest.destroy()
            x_nest.destroy()

    err_sq = float(
        cdx.assemble_scalar(
            (u_gpu - problem["u_ex"]) ** 2 * ufl.dx,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    )
    return (
        w_gpu,
        u_gpu,
        {
            "time_s": t_solve,
            "compile_s": t_compile,
            "its": its,
            "converged_reason": reason,
            "u_l2_exact_err": float(np.sqrt(max(err_sq, 0.0))),
        },
    )


def solve_dolfinx(problem: dict[str, Any]) -> tuple[Any, Any, dict[str, Any]]:
    """Solve mixed biharmonic on CPU via nested ``dolfinx.fem.petsc.LinearProblem``."""
    from dolfinx.fem import petsc as fem_petsc

    msh = problem["msh"]
    V_w = problem["V_w"]
    V_u = problem["V_u"]
    comm = msh.comm

    w, u = ufl.TrialFunction(V_w), ufl.TrialFunction(V_u)
    q, v = ufl.TestFunction(V_w), ufl.TestFunction(V_u)
    a00 = w * q * ufl.dx
    a01 = -ufl.inner(ufl.grad(u), ufl.grad(q)) * ufl.dx
    a10 = -ufl.inner(ufl.grad(w), ufl.grad(v)) * ufl.dx
    a11_p = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    zero_c = fem.Constant(msh, np.float64(0.0))
    a11 = zero_c * u * v * ufl.dx
    L0 = zero_c * q * ufl.dx
    L1 = -problem["f_rhs"] * v * ufl.dx

    w_ref = fem.Function(V_w, name="w")
    u_ref = fem.Function(V_u, name="u")

    ref_opts = {
        "ksp_type": "minres",
        "ksp_rtol": 1e-11,
        "ksp_atol": 1e-13,
        "ksp_max_it": 1500,
        "pc_type": "fieldsplit",
        "pc_fieldsplit_type": "additive",
        "fieldsplit_w_0_ksp_type": "cg",
        "fieldsplit_w_0_pc_type": "jacobi",
        "fieldsplit_w_0_ksp_rtol": 1e-7,
        "fieldsplit_u_1_ksp_type": "cg",
        "fieldsplit_u_1_pc_type": "jacobi",
        "fieldsplit_u_1_ksp_rtol": 1e-7,
    }
    t0 = time.perf_counter()
    ref_prob = fem_petsc.LinearProblem(
        [[a00, a01], [a10, a11]],
        [L0, L1],
        P=[[a00, None], [None, a11_p]],
        bcs=problem["bcs_u"],
        u=[w_ref, u_ref],
        kind="nest",
        petsc_options=ref_opts,
        petsc_options_prefix="dolfinx_biharm_",
    )
    ref_prob.solve()
    t_solve = time.perf_counter() - t0
    its = int(ref_prob.solver.getIterationNumber())
    reason = int(ref_prob.solver.getConvergedReason())

    err_loc = float(fem.assemble_scalar(fem.form((u_ref - problem["u_ex"]) ** 2 * ufl.dx)))
    err_sq = float(comm.allreduce(err_loc, op=MPI.SUM))
    return (
        w_ref,
        u_ref,
        {
            "time_s": t_solve,
            "its": its,
            "converged_reason": reason,
            "u_l2_exact_err": float(np.sqrt(max(err_sq, 0.0))),
        },
    )


def run(
    *,
    n: int = 12,
    degree: int = 2,
    cell_type: str = "quadrilateral",
    backend: str = "cufem",
    output: str | None = None,
    compile_options: Any | None = None,
    warn_on_spills: bool = True,
) -> dict[str, Any]:
    """Build and solve the 2D mixed biharmonic example."""
    if backend not in ("cufem", "dolfinx", "both"):
        raise ValueError(f"Invalid backend={backend!r}; choose 'cufem', 'dolfinx', or 'both'.")

    problem = build_problem(n=n, degree=degree, cell_type=cell_type)
    comm = problem["msh"].comm

    cufem_info: dict[str, Any] | None = None
    dolfinx_info: dict[str, Any] | None = None
    w_gpu = u_gpu = None
    w_ref = u_ref = None

    if backend in ("cufem", "both"):
        w_gpu, u_gpu, cufem_info = solve_cufem(
            problem, compile_options=compile_options, warn_on_spills=warn_on_spills
        )
    if backend in ("dolfinx", "both"):
        w_ref, u_ref, dolfinx_info = solve_dolfinx(problem)

    w_rel_err: float | None = None
    u_rel_err: float | None = None
    rel_err: float | None = None
    max_err: float | None = None
    speedup: float | None = None
    if cufem_info is not None and dolfinx_info is not None:
        w_rel_err, w_max = _rel_and_max_error(comm, problem["V_w"], w_gpu, w_ref)
        u_rel_err, u_max = _rel_and_max_error(comm, problem["V_u"], u_gpu, u_ref)
        rel_err = max(w_rel_err, u_rel_err)
        max_err = max(w_max, u_max)
        speedup = dolfinx_info["time_s"] / max(cufem_info["time_s"], 1e-12)

    if output:
        u_out = u_gpu if u_gpu is not None else u_ref
        w_out = w_gpu if w_gpu is not None else w_ref
        out_path = Path(output)
        with io.VTXWriter(comm, str(out_path), [u_out, w_out], engine="BP4") as vtx:
            vtx.write(0.0)

    return {
        "name": "mixed_biharmonic",
        "dofs": problem["n_dofs"],
        "cells": problem["n_cells"],
        "degree": problem["degree"],
        "cell_type": problem["cell_type"],
        "cufem": cufem_info,
        "dolfinx": dolfinx_info,
        "w_rel_err": w_rel_err,
        "u_rel_err": u_rel_err,
        "rel_err": rel_err,
        "max_err": max_err,
        "speedup": speedup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2D clamped mixed biharmonic (cufem vs. DOLFINx)")
    parser.add_argument("--n", type=int, default=12, help="Mesh subdivisions per axis")
    parser.add_argument("--degree", type=int, default=2, help="Lagrange polynomial degree")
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
        help="Optional ADIOS2 VTX (.bp) output directory for (u, w)",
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
            f"mixed_biharmonic ({comm.size} rank(s)) | 2D {res['cell_type']} "
            f"p={res['degree']} ({res['cells']} cells, {res['dofs']} DOFs)"
        )
        if res["cufem"] is not None:
            ci = res["cufem"]
            print(
                f"  cufem:   reason={ci['converged_reason']}, MINRES its={ci['its']}, "
                f"compile={ci['compile_s']:.3f}s, solve={ci['time_s']:.4f}s, "
                f"u_L2_ex={ci['u_l2_exact_err']:.3e}"
            )
        if res["dolfinx"] is not None:
            di = res["dolfinx"]
            print(
                f"  dolfinx: MINRES+FieldSplit, reason={di['converged_reason']}, "
                f"its={di['its']}, solve={di['time_s']:.4f}s, "
                f"u_L2_ex={di['u_l2_exact_err']:.3e}"
            )
        if res["rel_err"] is not None:
            print(
                f"  compare: u_rel_err={res['u_rel_err']:.3e}, w_rel_err={res['w_rel_err']:.3e}, "
                f"speedup={res['speedup']:.2f}x"
            )
        if args.output:
            print(f"  output:  {args.output}")

    if res["cufem"] is not None and res["cufem"]["converged_reason"] <= 0:
        raise SystemExit(f"cufem solve failed: reason={res['cufem']['converged_reason']}")
    if res["dolfinx"] is not None and res["dolfinx"]["converged_reason"] <= 0:
        raise SystemExit(f"dolfinx solve failed: reason={res['dolfinx']['converged_reason']}")
    if res["rel_err"] is not None and res["rel_err"] > 1e-7:
        raise SystemExit(f"Verification failed: rel_err={res['rel_err']:.3e}")


if __name__ == "__main__":
    main()
