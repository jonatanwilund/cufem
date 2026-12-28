# `cufem` Examples

This directory contains standalone, idiomatic DOLFINx + `cufem` examples. Each standardized comparison example defines its mesh, function spaces, UFL forms, and boundary conditions **once**, lazy-imports `cufem.dolfinx` only for GPU runs, supports `--backend cufem|dolfinx|both`, and exports ADIOS2 VTX (`.bp`) output via `--output`.

## Catalog

| Script | Physics & Formulation | Key `cufem.dolfinx` / PETSc Features |
| :--- | :--- | :--- |
| [poisson.py](poisson.py) | 2D/3D advection-diffusion-reaction | `MeshTags` (`dx`/`ds`), cross-space `DG0` coefficient, vector/scalar `Constant`, inhomogeneous `DirichletBC`, `LinearProblem`, `assemble_scalar` |
| [linear_elasticity.py](linear_elasticity.py) | 3D cantilevered beam (isotropic Lamé) | Vector Lagrange elements, `ds` end traction, `CG` + nodal `BlockJacobiPC`, elastic strain energy |
| [hyperelasticity.py](hyperelasticity.py) | 3D finite-strain Neo-Hookean beam | Automatic `ufl.derivative`, load-stepping continuation, `NonlinearProblem` (`SNES`), `update_constants()`, `BlockJacobiPC` |
| [stokes.py](stokes.py) | 2D/3D Taylor–Hood lid-driven cavity | Mixed `block_mat_shell` (`MatNest`), pressure mass-matrix `P`, constant-pressure `MatNullSpace`, `MINRES` + `PCFIELDSPLIT` |
| [cahn_hilliard.py](cahn_hilliard.py) | 2D transient phase separation (`[c, mu]`) | Blocked nested `NonlinearProblem` (`BlockSNESProblem`), `theta`-method, double-well `ufl.variable`/`ufl.diff`, mass/energy diagnostics |
| [sod_shock_tube_bdf_rv.py](sod_shock_tube_bdf_rv.py) | 2D compressible Euler Sod shock tube | GPU-native `ts_problem` (`TSBDF2`), pure-UFL residual viscosity, `P_form` + `shift_constant`, weak Lax–Friedrichs / slip-wall BCs |
| [run_all.py](run_all.py) | Summary runner for all comparison examples | Runs `poisson`–`cahn_hilliard` and prints accuracy & timing table |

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
