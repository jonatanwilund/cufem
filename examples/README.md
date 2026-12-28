# `cufem` Examples

This directory contains standalone, idiomatic DOLFINx + `cufem` examples. Each standardized comparison example defines its mesh, function spaces, UFL forms, and boundary conditions **once**, lazy-imports `cufem.dolfinx` only for GPU runs, supports `--backend cufem|dolfinx|both`, and exports ADIOS2 VTX (`.bp`) output via `--output`.

## Catalog

| Script | Physics & Formulation | Key `cufem.dolfinx` / PETSc Features |
| :--- | :--- | :--- |
| [poisson.py](poisson.py) | 2D/3D advection-diffusion-reaction | `MeshTags` (`dx`/`ds`), cross-space `DG0` coefficient, vector/scalar `Constant`, inhomogeneous `DirichletBC`, `LinearProblem`, `--pc jacobi\|pmg` (`FGMRES`+`PCGAMG`), `assemble_scalar` |
| [linear_elasticity.py](linear_elasticity.py) | 3D cantilevered beam (isotropic Lamé) | Vector Lagrange elements, `ds` end traction, `CG` + `--pc block_jacobi\|jacobi\|pmg` (`BlockJacobiPC` smoother + rigid-body near-nullspace + `PCGAMG`), elastic strain energy |
| [hyperelasticity.py](hyperelasticity.py) | 3D finite-strain Neo-Hookean beam | Automatic `ufl.derivative`, load-stepping continuation, `NonlinearProblem` (`SNES`), `update_constants()`, `BlockJacobiPC` |
| [stokes.py](stokes.py) | 2D/3D Taylor–Hood lid-driven cavity | Mixed `block_mat_shell` (`MatNest`), pressure mass-matrix `P`, constant-pressure `MatNullSpace`, `MINRES` + `PCFIELDSPLIT` + `--pc jacobi\|pmg` |
| [cahn_hilliard.py](cahn_hilliard.py) | 2D transient phase separation (`[c, mu]`) | Blocked nested `NonlinearProblem` (`BlockSNESProblem`), `theta`-method, double-well `ufl.variable`/`ufl.diff`, mass/energy diagnostics |
| [sipg_dg_poisson.py](sipg_dg_poisson.py) | 2D SIPG Discontinuous Galerkin Poisson | `DG` space, `dS` interior facets (`GhostMode.shared_facet`), Nitsche `ds` BCs, `CellDiameter` penalty |
| [supg_convection_diffusion.py](supg_convection_diffusion.py) | 2D advection-dominated SUPG boundary layer | Pure-UFL SUPG stabilization (`CellDiameter`, `min_value`), `GMRES`, reusable `CompiledScalar` |
| [allen_cahn.py](allen_cahn.py) | 2D transient nonlinear Allen–Cahn | `ts_problem` (`TSBEULER`), `P_form` + `shift_constant`, `ufl.variable`/`ufl.diff`, free-energy decay |
| [mixed_biharmonic.py](mixed_biharmonic.py) | 2D clamped mixed biharmonic (Ciarlet–Raviart) | Symmetric `block_mat_shell` (`MatNest`), `P = diag(M, K)`, `MINRES` + `PCFIELDSPLIT`, `assemble_vector` |
| [helmholtz.py](helmholtz.py) | 2D real-valued indefinite Helmholtz | Indefinite `(-Delta - k^2) u = f` with shifted-Laplacian `P`, `MINRES`, mixed Dirichlet/Neumann BCs |
| [curved_geometry.py](curved_geometry.py) | 2D curved quarter-annulus Poisson | DOLFINx 0.12 `fem.interpolate_geometry` (continuous & `--discontinuous`), `assemble_scalar` |
| [sod_shock_tube_bdf_rv.py](sod_shock_tube_bdf_rv.py) | 2D compressible Euler Sod shock tube | GPU-native `ts_problem` (`TSBDF2`), pure-UFL residual viscosity, `P_form` + `shift_constant`, weak Lax–Friedrichs / slip-wall BCs |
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
