"""DOLFINx + cufem GPU-resident matrix-free advection-diffusion-reaction example.

Demonstrates idiomatic DOLFINx problem setup (Mesh, FunctionSpace, MeshTags, cross-space
DG0 Function coefficient, vector/scalar Constant, inhomogeneous DirichletBC, and optional
XDMF export) solved 100% GPU-resident with ``cufem.dolfinx.LinearProblem`` and
``cufem.dolfinx.assemble_scalar``.

Examples:
    # 2D Q2 quadrilateral solve verified against dolfinx.fem.petsc (LU)
    python examples/dolfinx_poisson_gpu.py --n 16 --verify

    # 3D Q2 hexahedral solve with XDMF output
    python examples/dolfinx_poisson_gpu.py --dim 3 --n 12 --output poisson_3d.xdmf
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import ufl
from dolfinx import fem, io, mesh
from mpi4py import MPI

import cufem.dolfinx as cdx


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


def main() -> None:
    parser = argparse.ArgumentParser(description="DOLFINx + cufem GPU matrix-free PDE example")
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
        "--verify",
        action="store_true",
        help="Compare GPU solution and scalar functional against dolfinx.fem.petsc (LU)",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional XDMF output file path for the converged DOLFINx Function",
    )
    args = parser.parse_args()

    cell_type_name = args.cell_type or ("quadrilateral" if args.dim == 2 else "hexahedron")
    msh = _create_mesh(args.dim, args.n, cell_type_name)
    tdim = msh.topology.dim
    fdim = tdim - 1
    msh.topology.create_connectivity(fdim, tdim)

    V = fem.functionspace(msh, ("Lagrange", args.degree))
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
    wind = np.array([0.3, -0.2] if args.dim == 2 else [0.3, -0.2, 0.1], dtype=np.float64)
    beta = fem.Constant(msh, wind)
    robin_alpha = fem.Constant(msh, 1.5)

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

    n_owned_dofs = int(V.dofmap.index_map.size_local)
    n_owned_cells = int(msh.topology.index_map(tdim).size_local)
    comm = msh.comm
    n_dofs = int(comm.allreduce(n_owned_dofs, op=MPI.SUM))
    n_cells = int(comm.allreduce(n_owned_cells, op=MPI.SUM))
    if comm.rank == 0:
        print(
            f"DOLFINx + cufem GPU ({comm.size} rank(s)) | {args.dim}D {cell_type_name} "
            f"p={args.degree} ({n_cells} cells, {n_dofs} DOFs)"
        )

    u_gpu = fem.Function(V, name="u_gpu")
    t0 = time.perf_counter()
    with cdx.LinearProblem(
        a,
        L,
        bcs=bcs,
        u=u_gpu,
        petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-12},
    ) as prob:
        t_compile = time.perf_counter() - t0
        t1 = time.perf_counter()
        prob.solve()
        t_solve = time.perf_counter() - t1
        its = prob.ksp.getIterationNumber()
        reason = prob.ksp.getConvergedReason()

    J = (ufl.inner(ufl.grad(u_gpu), ufl.grad(u_gpu)) + u_gpu * u_gpu) * dx(1) + u_gpu * ds(10)
    j_gpu = cdx.assemble_scalar(J)
    if comm.rank == 0:
        print(
            f"GPU solve: reason={reason}, GMRES its={its}, compile={t_compile:.3f}s, "
            f"solve={t_solve:.4f}s, J={j_gpu:.12e}"
        )

    if args.verify:
        from dolfinx.fem import petsc as fem_petsc

        ref_opts: dict[str, Any] = (
            {"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-13}
            if comm.size > 1
            else {"ksp_type": "preonly", "pc_type": "lu"}
        )
        t2 = time.perf_counter()
        ref_prob = fem_petsc.LinearProblem(
            a,
            L,
            bcs=bcs,
            petsc_options=ref_opts,
            petsc_options_prefix="dolfinx_ref_",
        )
        u_ref = ref_prob.solve()
        t_ref = time.perf_counter() - t2
        j_ref_local = float(fem.assemble_scalar(fem.form(J)))
        j_ref = float(comm.allreduce(j_ref_local, op=MPI.SUM))

        diff = u_gpu.x.array[:n_owned_dofs] - u_ref.x.array[:n_owned_dofs]
        ref_own = u_ref.x.array[:n_owned_dofs]
        local_max = float(np.max(np.abs(diff))) if n_owned_dofs > 0 else 0.0
        max_err = float(comm.allreduce(local_max, op=MPI.MAX))
        diff_sq = float(comm.allreduce(float(np.dot(diff, diff)), op=MPI.SUM))
        ref_sq = float(comm.allreduce(float(np.dot(ref_own, ref_own)), op=MPI.SUM))
        rel_err = float(np.sqrt(diff_sq) / max(np.sqrt(ref_sq), 1e-30))
        scalar_err = abs(j_gpu - j_ref) / max(abs(j_ref), 1.0)
        if comm.rank == 0:
            label = "DOLFINx GMRES+Jacobi" if comm.size > 1 else "DOLFINx LU"
            print(
                f"Verify vs {label} ({t_ref:.4f}s): max_err={max_err:.3e}, "
                f"rel_err={rel_err:.3e}, scalar_rel_err={scalar_err:.3e}"
            )
        if rel_err > 1e-10:
            raise SystemExit(f"Verification failed: rel_err={rel_err:.3e}")
        if scalar_err > 1e-10:
            raise SystemExit(f"Scalar functional mismatch: scalar_rel_err={scalar_err:.3e}")

    if args.output:
        with io.XDMFFile(msh.comm, args.output, "w") as xdmf:
            xdmf.write_mesh(msh)
            xdmf.write_function(u_gpu)
        if comm.rank == 0:
            print(f"Wrote solution to {args.output}")


if __name__ == "__main__":
    main()
