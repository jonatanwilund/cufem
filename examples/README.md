# `cufem` Examples

This directory contains standalone, idiomatic DOLFINx + `cufem` examples. Each standardized comparison example defines its mesh, function spaces, UFL forms, and boundary conditions **once**, lazy-imports `cufem.dolfinx` only for GPU runs, supports `--backend cufem|dolfinx|both`, and exports ADIOS2 VTX (`.bp`) output via `--output`.

## Catalog

| Script | Physics & Formulation | Key `cufem.dolfinx` / PETSc Features |
| :--- | :--- | :--- |
| [poisson.py](poisson.py) | 2D/3D advection-diffusion-reaction | `MeshTags` (`dx`/`ds`), cross-space `DG0` coefficient, vector/scalar `Constant`, inhomogeneous `DirichletBC`, `LinearProblem`, `--pc jacobi\|pmg` (auto-derived `PMG` + `Smoother(method="gmres")` + `PCGAMG`), `assemble_scalar` |
| [linear_elasticity.py](linear_elasticity.py) | 3D cantilevered beam (isotropic Lamé) | Vector Lagrange elements, `ds` end traction, `CG` + `--pc block_jacobi\|jacobi\|pmg` (`BlockJacobi` smoother + `coarse_near_nullspace="rigid_body"` + `PCGAMG`), elastic strain energy |
| [hyperelasticity.py](hyperelasticity.py) | 3D finite-strain Neo-Hookean beam | Automatic `ufl.derivative`, GPU-resident load-stepping continuation (`sync=False`), `NonlinearProblem` (`Newton` + `Krylov` + `BlockJacobi`), `update_constants()` |
| [stokes.py](stokes.py) | 2D/3D Taylor–Hood lid-driven cavity | Blocked `LinearProblem([[a00, a01], [a10, None]], ...)` (`MatNest`), pressure mass-matrix `P`, declarative `Nullspace(constant_blocks=(False, True), transpose=True)`, `MINRES` + `FieldSplit` + `--pc jacobi\|pmg` |
| [cahn_hilliard.py](cahn_hilliard.py) | 2D transient phase separation (`[c, mu]`) | Blocked nested `NonlinearProblem([F0, F1], [c, mu])`, GPU-resident `sync=False` loop + GPU→GPU `update_coefficients({c_prev: prob.solution_vec(0), ...})`, `FieldSplit`, double-well `ufl.variable`/`ufl.diff`, mass/energy diagnostics |
| [sipg_dg_poisson.py](sipg_dg_poisson.py) | 2D SIPG Discontinuous Galerkin Poisson | `DG` space, `dS` interior facets (`GhostMode.shared_facet`), Nitsche `ds` BCs, `CellDiameter` penalty, `LinearProblem` |
| [supg_convection_diffusion.py](supg_convection_diffusion.py) | 2D advection-dominated SUPG boundary layer | Pure-UFL SUPG stabilization (`CellDiameter`, `min_value`), `LinearProblem(solver="gmres")`, reusable `CompiledScalar` |
| [allen_cahn.py](allen_cahn.py) | 2D transient nonlinear Allen–Cahn | `TransientProblem` (`TimeMethod("beuler")`), `P` + `shift_constant`, `ufl.variable`/`ufl.diff`, free-energy decay |
| [mixed_biharmonic.py](mixed_biharmonic.py) | 2D clamped mixed biharmonic (Ciarlet–Raviart) | Symmetric blocked `LinearProblem` (`MatNest`), `P = diag(M, K)`, `MINRES` + `FieldSplit`, `assemble_scalar` |
| [helmholtz.py](helmholtz.py) | 2D real-valued indefinite Helmholtz | Indefinite `(-Delta - k^2) u = f` with shifted-Laplacian `P`, `LinearProblem(solver="minres")`, mixed Dirichlet/Neumann BCs |
| [curved_geometry.py](curved_geometry.py) | 2D curved quarter-annulus Poisson | DOLFINx 0.12 `fem.interpolate_geometry` (continuous & `--discontinuous`), `LinearProblem`, `assemble_scalar` |
| [sod_shock_tube_bdf_rv.py](sod_shock_tube_bdf_rv.py) | 2D compressible Euler Sod shock tube | GPU-native `TransientProblem` (`BDF(2)`), pure-UFL residual viscosity, `P` + `shift_constant`, `set_pre_step`/`set_post_step`/`set_monitor`, `kernel_stats()`, weak Lax–Friedrichs / slip-wall BCs |
| [run_all.py](run_all.py) | Summary runner for all comparison examples | Runs all 11 standardized examples and prints accuracy & timing table |

## Common Usage

```bash
# Run any standardized example on GPU (default)
python examples/stokes.py --n 16

# Run CPU-only plain DOLFINx (works without CUDA)
python examples/stokes.py --n 16 --backend dolfinx

# Compare cufem GPU vs. plain DOLFINx on the exact same discrete problem
python examples/stokes.py --n 12 --backend both

# Multi-GPU MPI comparison (1 rank per GPU)
OMP_NUM_THREADS=1 mpirun -n 2 python examples/poisson.py --n 16 --backend both

# Run the full comparison suite (add --quick for coarse meshes)
python examples/run_all.py --quick
```

> **Note:** On multi-rank MPI runs, plain DOLFINx baselines use PETSc Krylov solvers (`gmres`/`cg`/`minres` + `jacobi`/`bjacobi`/`fieldsplit`) instead of serial `lu`.
