# cufem — CUDA Finite Element Method (powered by `cufc`)

**cufem** is a GPU-resident, matrix-free finite element library powered by its internal CUDA Form Compiler (**`cufem.cufc`**), translating [UFL](https://github.com/FEniCS/ufl) variational forms into register-aware, GPU-optimized CUDA kernels for **PETSc (`VECCUDA`)**.

## Mission, Scope & Non-Goals

**Mission:** Build a Python-native, UFL-driven GPU finite element library that pairs DOLFINx's variational ergonomics with frontier matrix-free GPU throughput and multi-GPU scalability—matching or exceeding C++/CUDA libraries (`libCEED`, `deal.II`, `MFEM`, `NekRS`) on target workloads while keeping both the user API and codebase dramatically simpler.

- **Architecture split:** DOLFINx (`0.12+`) serves as the optional first-class frontend for meshes, MPI partitioning, function spaces, UFL forms, BCs, and I/O; **`cufem`** executes form compilation, matrix-free operators, preconditioning, and linear/nonlinear/transient solves natively on GPUs.
- **Core scope:**
  - *Tier 1 (production core):* Matrix-free Lagrange and DG operators on simplices and tensor-product cells (straight & curved), subdomain/facet integrals (`dx`/`ds`/`dS`), coupled mixed/block systems, nonlinear (`SNES`) and transient (`TS`) solvers, GPU preconditioners (`BlockJacobiPC`, `PMultigrid`, `PCFIELDSPLIT`), and multi-GPU MPI.
  - *Tier 2 (planned FEM breadth):* Mixed-precision preconditioning, multi-field `BlockTSProblem`, Piola-mapped $H(\text{div})$/$H(\text{curl})$ elements, complex scalars, and periodic/MPC constraints.
- **Explicit non-goals:** GPU mesh generation or file I/O, hanging-node AMR / constraint graphs, and general high-order GPU sparse matrix assembly (sparse `MATAIJ` assembly is strictly reserved for low-order coarse grids or small preconditioner blocks).
- **Performance discipline:** Stay pure Python + NVRTC by default; consider a small optional compiled C callback shim only if GPU strong-scaling benchmarks show Python callback latency is the limiting bottleneck.

## Key Features

- **Register-Aware UFL → CUDA Compilation (`cufem.cufc`)**: Lowers UFL forms (linear `action`, `adjoint`, `residual`, `diagonal`, `block_diagonal`, rank-0 `scalar` functionals with GPU block reductions, exact `ufl.derivative` Jacobians, geometric quantities `CellDiameter`/`CellVolume`/`FacetArea`/`Circumradius`/`MinCellEdgeLength`/`MaxCellEdgeLength`, and multi-integral / subdomain-tagged `dx(tag)` + `ds(tag)` + `dS(tag)` forms) into fused, self-contained CUDA C++ kernels with `0 B` register spills and opt-in automatic Jacobian linearization caching (`cache_jacobian_data=True`).
- **Multi-Strategy Code Generation**:
  - **Tensor-product cells (`quadrilateral`, `hexahedron`)**: Two-way sum factorization (`BLOCK_3D_SUMFACT`, `BLOCK_2D_ZSWEEP_SUMFACT` for $p=1\dots 7$ with compact block-planar 3D `__shared__` slabs, bank-conflict padding, staged 1D `qz`-loop tables, and collocated GLL fast paths) **and** direct low-order kernels (`ONE_THREAD_PER_CELL`, sub-warp `WARP_PER_CELL`) automatically compared by an occupancy-, warp-efficiency-, multi-batch-, FLOP-, and barrier-aware cost model.
  - **Simplices (`triangle`, `tetrahedron`)**: Coalesced SoA `ONE_THREAD_PER_CELL`, sub-warp cooperative `WARP_PER_CELL` (`__syncwarp()`), and `BLOCK_PER_CELL_SIMPLEX`.
  - **Facet integrals (`ds`, `dS`)**: Weak boundary conditions, Lax–Friedrichs / slip-wall fluxes, and interior-penalty DG forms, including diagonal and $b \times b$ block-diagonal extraction.
- **Empirical GPU Auto-Tuning & Caching (`cufem.profiling`)**: `autotune_form()` (and `TSProblem(..., autotune=True)`) compiles and benchmarks eligible strategies and launch bounds on the target GPU, rejects spilling kernels, broadcasts the winning config from rank 0 under MPI (`comm=`), and caches cubins both in-process (`clear_kernel_cache()`) and on disk (`CUFEM_CACHE_DIR`, default `~/.cache/cufem`).
- **Optional DOLFINx Adapter (`cufem.dolfinx`)**: Zero-boilerplate ingestion of DOLFINx `Mesh`, `FunctionSpace`, `Function`, `Constant`, `MeshTags`, and `DirichletBC` directly into GPU-resident, MPI-ready `LinearProblem` (single-field & blocked `MatNest`), `NonlinearProblem` (single-field & blocked `MatNest`), `TransientProblem`, `mat_shell`, `block_mat_shell`, `assemble_vector`, `CompiledVector`, `assemble_scalar`, and `CompiledScalar`, configured with typed solver/PC/nullspace dataclasses (`Krylov`, `Newton`, `BDF`, `TimeMethod`, `Smoother`, `BlockJacobi`, `PMG`, `FieldSplit`, `Nullspace`), `SolveResult`/`ConvergenceError`, GPU-resident `sync=False`, zero-reallocation `update_coefficients()`/`update_constants()`/`update_bcs()`, `.kernel_stats()`, and idempotent `.close()`. Also includes an explicit opt-in CPU-only **`dry_run`** pre-flight mode (`CUFEM_DEVICE=dry_run` or `device="dry_run"`) backed by pure-Python `cufem.cufc.generate_form_sources()` for validating scripts on laptops with no GPU, `cuda-core`, or `petsc4py` (see [docs/dolfinx.md](docs/dolfinx.md)).
- **Full GPU-Resident PETSc Stack (`cufem.petsc`)**:
  - Typed configs & diagnostics (`config.py`, `result.py`): `Krylov`, `Newton`, `BDF`, `TimeMethod`, `Smoother`, `BlockJacobi`, `PMG`, `FieldSplit`, `Nullspace`, `SolveResult`, and `ConvergenceError`
  - `MatShell` (linear `KSP` matvec, transpose, diagonal, GPU inhomogeneous `lift_rhs`, `set_nullspace()`/`set_near_nullspace()`, unified host/GPU `update_coefficient`/`update_constants`, `mark_coefficients_dirty()`, unified serial + multi-GPU MPI via ghost-only double-overlapped `VecScatter` and rank-0 CUBIN-broadcasting `mpi_compile_guard`)
  - `SNESProblem` & `BlockSNESProblem` (single-field and nested `MatNest`/`PCFIELDSPLIT` nonlinear Newton–Krylov `SNES` with optional `P`/`p_mat`, `set_update`, dynamic GPU BC DOF-set updates, and multi-GPU MPI)
  - `TSProblem` (implicit & IMEX PETSc `TS`: `bdf`, `cn`, `beuler`, `rosw`, `arkimex`, `dirk`, optional `P`/`p_mat`, public `shift`/`shift_constant`, GPU-resident time-dependent Dirichlet BCs via `bc_updater` / `g_bc_fn`, and multi-GPU MPI)
  - `BlockJacobiPC` (coupled nodal $b \times b$ block-diagonal preconditioner with MPI block-halo assembly)
  - `BlockMatShell` (mixed-space `MatNest` / `PCFIELDSPLIT` accepting list-of-lists or mixed UFL forms, optional `P`/`p_shell`, `set_nullspace()`/`set_near_nullspace()`, and MPI-collective GPU `lift_rhs`)
  - `PMultigrid` (scalable $p$-multigrid with sum-factorized SoA `PTransferMat`, optional `MATAIJCUSPARSE` + `PCGAMG` coarse solves, `BlockJacobiPC` smoothers, non-SPD `FGMRES`/`GMRES`, `fine_shell` reuse, and `PCFIELDSPLIT` integration)
- **Standalone CUDA Graph Replay (`cufem.runtime`)**: `CapturedOperatorGraph` records multi-stage operators for single-launch CUDA Graph replay (standalone runtime primitive, not wired into active `cufem.petsc` MPI hot paths).

## Installation (`uv`)

Choose the CUDA extra matching your NVIDIA driver / CUDA major version (`cu12` or `cu13`):

```bash
# CUDA 12 (--inexact preserves locally built CUDA-enabled petsc4py)
uv sync --extra cu12 --inexact

# CUDA 13
uv sync --extra cu13 --inexact
```

To link against a local CUDA-enabled PETSc installation:

```bash
PETSC_DIR=/path/to/petsc PETSC_ARCH=arch-linux-c-opt \
  uv pip install --no-build-isolation --no-binary=petsc4py "petsc4py==<PETSC_VERSION>"
```

On HPC clusters using environment modules (flat prefix PETSc without `PETSC_ARCH`), make sure the module's `libstdc++.so.6` precedes `/lib64` in `LD_LIBRARY_PATH`, and optionally set `CUFEM_CACHE_DIR` to fast project/scratch storage so NVRTC cubins and auto-tune results persist across jobs.

### DOLFINx + CUDA PETSc via Spack

[`spack/spack.yaml`](spack/spack.yaml) describes the portable dependency set. Load the compiler/MPI/CUDA toolchain for your system before using Spack, and set `SPACK_ROOT` to your own Spack checkout. Configure a writable install tree and cache in your user/site Spack configuration (for example, with `spack config edit config`); keep those machine- and user-specific paths out of the repository. Set `cuda_arch` in a local profile when your target requires it.

```bash
export SPACK_ROOT=/path/to/your/spack
source "$SPACK_ROOT/share/spack/setup-env.sh"
spack env activate ./spack
spack concretize -f
spack spec -Il
spack install

pip install "cuda-core[cu12]"  # choose cu12 or cu13 to match the CUDA stack
pip install --no-deps -e .
```

Configure a writable Spack install tree, cache, and any site-specific externals or `cuda_arch` in your user/local Spack configuration outside the repository.

See [docs/dolfinx.md](docs/dolfinx.md) for `cuda_arch` options (ADIOS2/`VTXWriter` and HDF5 are both enabled by default) and manual `.venv` build notes.

### CPU-Only Pre-Flight (`dry_run`) via `uv`

Researchers on laptops/workstations without an NVIDIA GPU, `cuda-core`, or `petsc4py` can validate `v0.5.0` `cufem.dolfinx` scripts (solver/PC compatibility, DOLFINx extraction, PMG derivation, and full pure-Python `cufc` CUDA C++ codegen up to NVRTC) using the PETSc-free `fenics-dolfinx` wheels on TestPyPI (`Requires-Python >= 3.11`; verified on Python 3.13 / macOS arm64 with `fenics-dolfinx==0.12.0`):

```bash
uv venv --python 3.13
uv pip install --extra-index-url https://test.pypi.org/simple/ \
  --index-strategy unsafe-best-match fenics-dolfinx
uv pip install --no-deps -e .

# Run scripts in explicit opt-in dry_run mode (macOS with Homebrew OpenMPI: add DYLD_LIBRARY_PATH=/opt/homebrew/lib)
CUFEM_DEVICE=dry_run uv run --no-sync python examples/run_all.py --backend cufem --quick
```

See [docs/dolfinx.md](docs/dolfinx.md#6-cpu-only-pre-flight-dry_run-mode) for platform MPI notes (Linux `mpich`, macOS Apple Silicon `openmpi`, Windows `impi-rt`), `dry_run_report()`, and what `dry_run` does and does not validate.

## Quickstart

### 1. Matrix-Free Linear Operator & Auto-Tuning

```python
import basix.ufl
import ufl
from cufem import MeshGPU, autotune_form, compile_form
from cufem.petsc import MatShell

domain = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "quadrilateral", 2))
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx

# Analytical cost-model compile (zero tuning overhead)
op = compile_form(a, mode="action")

# Rank-0 scalar functionals (energy, L2/H1 norms, fluxes, multi-integral dx + ds + dS)
w = ufl.Coefficient(V)
J_op = compile_form((ufl.inner(ufl.grad(w), ufl.grad(w)) + w * w) * ufl.dx, mode="scalar")
# energy = J_op.scalar_numpy(mesh, coeff_arrays={0: w_arr})  # or coeff_buffers={0: d_w}

# Or empirically race strategies/launch configs on your GPU (cached on disk)
with MeshGPU(coords, coord_dofmap, test_dofmap, num_dofs=n_dofs) as mesh:
    tuned = autotune_form(a, mesh, mode="action")
    print(tuned.summary())

    # Wrap directly as a GPU-resident PETSc MatShell (VECCUDA)
    with MatShell(a, mesh) as shell:
        A = shell.mat  # Ready for PETSc KSP + PCJACOBI / Chebyshev / PCMG
```

### 2. GPU-Resident Implicit Time Stepping (`TSProblem`)

```python
from cufem.petsc import BlockJacobi, BDF, TSProblem

# Define DAE residual F(t, u, u_dot; v) = 0 in UFL
with TSProblem(
    ifunction_form,
    u,
    u_dot,
    mesh,
    P=p_form,                # Optional distinct preconditioner form
    method=BDF(2),
    pc=BlockJacobi(),        # Optional nodal b x b block-Jacobi PC
    autotune=True,           # Empirically tunes & caches IFunction + IJacobian on target GPU
) as prob:
    u_vec = prob.create_vec()
    # ... set initial condition on u_vec ...
    prob.ts.solve(u_vec)
```

## Examples & Benchmarks

### 2D Compressible Euler Sod Shock Tube (DOLFINx + GPU PETSc `TS=BDF2` + VTX)

Run [examples/sod_shock_tube_bdf_rv.py](examples/sod_shock_tube_bdf_rv.py) with weak Lax–Friedrichs / slip-wall BCs and ADIOS2 VTX (`.bp`) output:

```bash
# Default 200x40 P1 triangle mesh (writes output/sod_bdf_rv.bp unless --save-every 0)
python examples/sod_shock_tube_bdf_rv.py --save-every 0

# Multi-GPU MPI solve on a Q1 quadrilateral mesh
mpirun -n 2 python examples/sod_shock_tube_bdf_rv.py \
  --cell-type quadrilateral --nx 400 --ny 80 --save-every 0
```

### DOLFINx + `cufem` GPU Examples (`cufem.dolfinx`)

See [examples/README.md](examples/README.md) for the full catalog of 11 standardized `--backend cufem|dolfinx|both` examples (`poisson`, `linear_elasticity`, `hyperelasticity`, `stokes`, `cahn_hilliard`, `sipg_dg_poisson`, `supg_convection_diffusion`, `allen_cahn`, `mixed_biharmonic`, `helmholtz`, `curved_geometry`) plus `run_all.py` (requires `dolfinx` + `mpi4py` + CUDA `petsc4py` in the same environment, see [docs/dolfinx.md](docs/dolfinx.md)):

```bash
# 2D Q2 advection-diffusion with MeshTags, DG0 coeff, & vector Constant, compared vs. DOLFINx
python examples/poisson.py --n 16 --backend both

# Multi-rank MPI GPU solve (uses PETSc VecScatter halos + MPI_COMM_WORLD)
OMP_NUM_THREADS=1 mpirun -n 2 python examples/poisson.py --n 16 --backend both

# Run all standardized examples side-by-side against plain DOLFINx
python examples/run_all.py --quick
```

### Benchmarks (`CEED` & 3D `PMultigrid` Scaling)

```bash
uv run python benchmarks/ceed_bp.py
mpirun -n 4 python benchmarks/pmg_elasticity_scaling.py --n 32 --degree 3 --split --kernel-stats
```

## Development & Verification

```bash
uv run pytest
uv run ruff check src tests benchmarks examples
uv run mypy src

# Verify zero GPU memory errors (omit API error probes from UCX/MPI startup)
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1 \
  uv run pytest -q tests/correctness/test_ts.py
```

## Documentation

- [Architecture & Package Layout](docs/architecture.md)
- [FFCx vs. cufc](docs/ffcx.md)
- [UFL Symbolic Pipeline](docs/ufl.md)
- [CUDA Matrix-Free Strategies](docs/cuda.md)
- [PETSc MatShell, SNES & TS Integration](docs/petsc_matshell.md)
- [DOLFINx Adapter Layer (`cufem.dolfinx`)](docs/dolfinx.md)
- [Testing, Telemetry & Auto-Tuning](docs/testing_and_profiling.md)
- [CUDA & PETSc CLI Profiling Guide](docs/profiling.md)

## Citing

If you use `cufem` in your research, please cite it using [CITATION.cff](CITATION.cff) (authoritative release version metadata) or the following BibTeX entry:

```bibtex
@software{wilund_cufem,
  author  = {Wilund, Jonatan},
  title   = {cufem: GPU-resident matrix-free finite element library powered by the cufc CUDA Form Compiler},
  url     = {https://github.com/jonatanwilund/cufem},
  year    = {2026}
}
```

## License

`cufem` is licensed under the [MIT License](LICENSE).
