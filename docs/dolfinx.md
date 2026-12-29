# DOLFINx Adapter Layer (`cufem.dolfinx`)

**`cufem.dolfinx`** is an optional, zero-boilerplate adapter layer that lets DOLFINx users keep their standard problem setup (`dolfinx.mesh.Mesh`, `dolfinx.fem.FunctionSpace`, `dolfinx.fem.Function`, `dolfinx.fem.Constant`, `dolfinx.mesh.MeshTags`, `dolfinx.fem.DirichletBC`, and `VTXWriter`/`XDMFFile` I/O) while running matrix-free assembly and PETSc `KSP` / `SNES` / `TS` / `PCMG` / `PCFIELDSPLIT` solves **100% GPU-resident** via `cufem` + PETSc `VECCUDA`.

`dolfinx` is strictly optional: importing `cufem` never imports `dolfinx`, and `cufem.cufc` remains completely independent of DOLFINx.

---

## 1. Quickstart: Linear Solve (`LinearProblem`)

```python
from mpi4py import MPI
import numpy as np
import ufl
from dolfinx import fem, io, mesh
import cufem.dolfinx as cdx

msh = mesh.create_unit_square(MPI.COMM_SELF, 64, 64, mesh.CellType.quadrilateral)
V = fem.functionspace(msh, ("Lagrange", 2))
W0 = fem.functionspace(msh, ("DG", 0))

# Cross-space DG0 coefficient and vector/scalar DOLFINx Constants are extracted automatically
kappa = fem.Function(W0)
kappa.interpolate(lambda x: 1.0 + 0.5 * x[0])
beta = fem.Constant(msh, np.array([0.3, -0.2], dtype=np.float64))

# Standard DOLFINx MeshTags attached via ufl.Measure(..., subdomain_data=...) are auto-discovered
dx = ufl.Measure("dx", domain=msh, subdomain_data=cell_tags)
ds = ufl.Measure("ds", domain=msh, subdomain_data=facet_tags)

u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) * dx(1) + ufl.dot(beta, ufl.grad(u)) * v * ufl.dx + 2.0 * u * v * ds(10)
L = f * v * ufl.dx + g_N * v * ds(20)
bcs = [fem.dirichletbc(u_D, dirichlet_dofs)]

uh = fem.Function(V)
with cdx.LinearProblem(
    a,
    L,
    bcs=bcs,
    u=uh,
    petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-11},
) as prob:
    prob.solve()  # 100% GPU-resident lifting + Krylov solve; copies result into uh + scatter_forward()

    # Zero-reallocation continuation / parameter sweeps (also supports warm_start=True)
    beta.value = np.array([0.5, -0.1], dtype=np.float64)
    kappa.interpolate(lambda x: 2.0 + 0.5 * x[0])
    prob.update_constants()
    prob.update_coefficients()
    prob.update_bcs()
    prob.solve(warm_start=True)

# Rank-0 GPU scalar functional evaluation (supports dx, ds, dS, MeshTags, and MPI allreduce)
energy = cdx.assemble_scalar(ufl.inner(ufl.grad(uh), ufl.grad(uh)) * ufl.dx)

# Write directly using standard DOLFINx I/O
with io.VTXWriter(msh.comm, "solution.bp", [uh]) as vtx:
    vtx.write(0.0)
```

---

## 2. Nonlinear (`NonlinearProblem` / `snes_problem`) and Time-Dependent (`ts_problem`) Solves

### Nonlinear Newton–Krylov (`NonlinearProblem` & `SNES`)

```python
u = fem.Function(V)
v = ufl.TestFunction(V)
alpha = fem.Constant(msh, 1.0)
lam = fem.Constant(msh, 2.0)  # RHS-only constant handled automatically via per-operator constant tables
F = (1.0 + alpha * u * u) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx - lam * f * v * ufl.dx

with cdx.NonlinearProblem(
    F,
    u,
    bcs=bcs,
    petsc_options={"snes_rtol": 1e-11, "snes_atol": 1e-12, "ksp_rtol": 1e-10},
) as prob:
    # Optional for coupled vector PDEs: prob.attach_block_jacobi()
    prob.solve()

    # Zero-reallocation continuation updates
    alpha.value = 3.0
    lam.value = 0.5
    prob.update_constants()
    prob.update_coefficients()
    prob.update_bcs()
    prob.solve()
```

For lower-level control over the PETSc `SNES` object and `VECCUDA` vectors, `cdx.snes_problem(F, u, bcs=bcs)` returns the underlying `SNESProblem` directly (with per-operator constant mapping via `info.constants_map`).

### Implicit & IMEX Time Integration (`TS`)

```python
u, u_dot = fem.Function(V), fem.Function(V)
t_const = fem.Constant(msh, 0.0)
nu = fem.Constant(msh, 0.05)
F = (u_dot * v + nu * ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx

# For 100% GPU-resident time-dependent Dirichlet BCs, pass bc_updater(t, d_g_bc, stream)
with cdx.ts_problem(
    F,
    u,
    u_dot,
    bcs=bcs,
    time_constant=t_const,
    bc_updater=my_gpu_bc_kernel,  # Optional zero-host-sync GPU BC updater
    ts_type="bdf",
    bdf_order=2,
) as prob:
    u_vec = cdx.function_to_cuda_vec(u)
    prob.ts.solve(u_vec)
    cdx.cuda_vec_to_function(u_vec, u)
    u_vec.destroy()
```

---

## 3. Composable Builders & Preconditioners

| Helper | Returns | Purpose |
| --- | --- | --- |
| `mesh_from_dolfinx(V, ...)` | `MeshGPU` | Converts DOLFINx `Mesh` (`(N, 3) -> (N, gdim)`), owned-cell `dofmap`, exterior/interior facets, `MeshTags`, and `DirichletBC`s (`dolfinx.fem.set_bc`). |
| `mat_shell(a, bcs=...)` | `MatShell` | GPU matrix-free linear operator with auto-extracted `Function` coefficients, cross-space `coeff_dofmaps`, `Constant`s, and `MeshTags`. |
| `assemble_vector(L, ...)` | `PETSc.Vec` (`VECCUDA`) | GPU assembly of rank-1 linear form `L(v)` (unmasked by default to match `dolfinx.fem.assemble_vector`). |
| `CompiledVector(L, ...)` | Context manager | Reusable GPU-resident assembler for `L(v)` accepting live `VECCUDA`, `Function`, or raw `Buffer` coefficients/targets and in-place `Constant` updates (serial & MPI). |
| `assemble_scalar(J, ...)` | `float` | GPU `mode="scalar"` reduction across `dx`/`ds`/`dS` + `MeshTags` with `MPI_SUM` across ranks. |
| `CompiledScalar(J, ...)` | Context manager | Reusable GPU-resident rank-0 scalar functional evaluator accepting live `VECCUDA`, `Function`, or raw `Buffer` coefficients and in-place `Constant` updates (with `MPI_SUM`). |
| `LinearProblem(a, L, ...)` | Context manager | End-to-end GPU linear solve with optional preconditioner form `P`, `set_nullspace()`/`set_near_nullspace()`, automatic `lift_rhs`, isolated PETSc options prefix, `warm_start=True`, zero-reallocation `update_coefficients()`/`update_constants()`/`update_bcs()`, and `cuda_vec_to_function`. |
| `NonlinearProblem(F, u, ...)` | Context manager | End-to-end single-field (`SNESProblem`, optional `P`, `cache_jacobian_data=True`) or nested multi-field (`BlockSNESProblem` with `MatNest`/`PCFIELDSPLIT`) GPU nonlinear solve, with `set_update()`, per-operator constants, `update_coefficients()`/`update_constants()`, and mutable `.bcs` / `update_bcs()` supporting BC DOF-set changes. |
| `block_snes_problem(F, u, ...)` | `BlockSNESProblem` | Lower-level nested multi-field nonlinear Newton–Krylov solver with automatic cross-space state DOF maps and flat or per-block BC routing. |
| `block_mat_shell(a, spaces, bcs=...)` | `BlockMatShell` | Mixed-space PETSc `MatNest` (e.g., Taylor–Hood Stokes) with optional `P` preconditioner blocks for `PCFIELDSPLIT` and `coeff_arrays`/`coeff_dofmaps` forwarding in `lift_rhs()`. |
| `assemble_coarse_matrix(a_coarse, ...)` | `PETSc.Mat` | Assembles a $p=1$ coarse bilinear form on CPU via DOLFINx and converts it to GPU-resident `MATAIJCUSPARSE` (with optional near-nullspace, zeroing clamped Dirichlet BC DOFs before orthonormalization) for `PMultigrid`. |
| `p_multigrid(a_levels, spaces, bcs=...)` | `PMultigrid` | GPU $p$-multigrid V/W-cycle hierarchy from coarse-to-fine DOLFINx spaces, forwarding per-level coefficients/constants, optional `fine_shell` reuse, opt-in `assemble_coarse=True` (`PCGAMG`/`PCHYPRE`/direct coarse; `PCGAMG` applies GPU-tuned defaults `mg_coarse_pc_gamg_threshold=0.02`, `process_eq_limit=1000`, `coarse_eq_limit=500`, overridable via `petsc_options`), `smoother_pc_type="block_jacobi"`, and `coarse_near_nullspace` (BC DOFs zeroed before orthonormalization; when `assemble_coarse=False` and `coarse_mat=None`, attaches to the coarse `MatShell` or raises `ValueError` if unsupported for `coarse_pc_type`). |
| `snes_problem(F, u, bcs=...)` | `SNESProblem` | Nonlinear Newton–Krylov solver with exact symbolic `ufl.derivative` Jacobians, optional `P_form` preconditioner operator (`p_mat`), `cache_jacobian_data=True`, and per-operator constant tables on GPU (serial & multi-GPU MPI). |
| `ts_problem(F, u, u_dot, ...)` | `TSProblem` | Implicit/IMEX PETSc `TS` with live `time_constant`, public `shift`/`shift_constant`, optional `P_form` preconditioner operator (`p_mat`), `cache_jacobian_data=True`, and GPU `bc_updater` (serial & multi-GPU MPI). |
| `function_to_cuda_vec` / `cuda_vec_to_function` | `PETSc.Vec` / `Function` | Explicit host↔GPU transfers at setup and I/O boundaries (with `u.x.scatter_forward()`). |
| `sync_bcs_to_gpu` / `sync_function_to_device` / `sync_device_to_function` | `None` / `Function` | Push updated DOLFINx `DirichletBC`s or auxiliary `Function`s to GPU, or copy a raw GPU `Buffer` back into a `Function` (with `scatter_forward()`). |

---

## 4. Element Support, DOF Ordering & MPI Notes

- **Supported elements**: All identity-mapped scalar, vector, and tensor Lagrange (`CG`) and Discontinuous Galerkin (`DG`) elements on `interval`, `triangle`, `quadrilateral`, `tetrahedron`, and `hexahedron` (including curved isoparametric and DOLFINx 0.12 discontinuous `fem.interpolate_geometry` meshes). Because DOLFINx applies entity-orientation DOF permutations directly to `V.dofmap.list` for higher-order Lagrange elements at `FunctionSpace` construction time, `V.dofmap.list` maps directly onto `cufem.cufc`'s reference Basix tables with zero runtime permutation overhead.
- **Explicit guards**: Non-identity Piola elements ($H(\text{div})$ Raviart–Thomas/BDM, $H(\text{curl})$ Nédélec) and monolithic `MixedElement` spaces raise clear `NotImplementedError`s (use separate `[V, Q]` spaces with `block_mat_shell`).
- **MPI**: Every `cufem.dolfinx` builder (`LinearProblem`, `NonlinearProblem`, `mat_shell`, `assemble_vector`, `assemble_scalar`, `snes_problem`, `ts_problem`, `block_mat_shell`, `p_multigrid`) supports both serial (`MPI.COMM_SELF`) and multi-rank MPI (`MPI.COMM_WORLD`) natively via PETSc's GPU-aware `VecScatter` (`HaloExchange`).
  - **Device selection**: `device_id` defaults to `None` across all builders, resolving via `resolve_device_id(comm, device_id)` (queries PETSc's active `DeviceContext` CUDA device first, falling back to `local_rank % num_gpus` under multi-rank MPI or `cuCtxGetDevice()` in serial; pass an explicit `int` to override).
  - **Interior facets (`dS`) under MPI**: Multi-rank DG/interior-facet forms require a mesh created with `dolfinx.mesh.GhostMode.shared_facet` so seam facets can read neighbor ghost cells (otherwise `mesh_from_dolfinx` raises `ValueError`).
  - **Cross-space coefficients & localized BCs**: `extract_form_data` and `update_coefficients()` call `c.x.scatter_forward()` on auxiliary functions under MPI, and `lift_rhs()` is MPI-collective across all ranks even when some ranks have zero local Dirichlet BC DOFs.
  - **Multi-GPU & multi-node launch model**: Run **1 MPI rank per GPU** (`ntasks == total GPUs`), allocate proportional CPU cores per rank on the GPU's local NUMA domain, and set `OMP_NUM_THREADS=1` during the GPU solve loop. Single-node and multi-node runs use the exact same code path:
    ```bash
    # Single-node workstation (e.g., 4 GPUs)
    OMP_NUM_THREADS=1 mpirun -n 4 python sim.py
    # Multi-node Slurm cluster (4 GPUs per node; pass --nodes=M as needed)
    OMP_NUM_THREADS=1 srun --ntasks-per-node=4 --cpus-per-task=<cores_per_gpu> --gpus-per-node=4 python sim.py
    ```
    For multi-node runs, `mpi_compile_guard` automatically broadcasts rank-0 compiled CUBIN bytes in memory to all ranks (no shared `CUFEM_CACHE_DIR` required for NVRTC reuse across nodes; setting `CUFEM_CACHE_DIR` persists cubins across separate jobs).
- **Verification**: Run live serial and 2-rank MPI equivalence tests in any DOLFINx environment via:
  ```bash
  pytest -v -m dolfinx tests/correctness/test_dolfinx_equivalence.py tests/correctness/test_dolfinx_mpi.py
  ```
- **Examples**: See [examples/README.md](../examples/README.md) for all 11 standardized serial & MPI `--backend cufem|dolfinx|both` examples ([poisson.py](../examples/poisson.py), [linear_elasticity.py](../examples/linear_elasticity.py), [hyperelasticity.py](../examples/hyperelasticity.py), [stokes.py](../examples/stokes.py), [cahn_hilliard.py](../examples/cahn_hilliard.py), [sipg_dg_poisson.py](../examples/sipg_dg_poisson.py), [supg_convection_diffusion.py](../examples/supg_convection_diffusion.py), [allen_cahn.py](../examples/allen_cahn.py), [mixed_biharmonic.py](../examples/mixed_biharmonic.py), [helmholtz.py](../examples/helmholtz.py), [curved_geometry.py](../examples/curved_geometry.py)), plus [run_all.py](../examples/run_all.py) and the GPU-native [sod_shock_tube_bdf_rv.py](../examples/sod_shock_tube_bdf_rv.py).

---

## 5. Installing DOLFINx Alongside `cufem` + CUDA PETSc

Because `dolfinx`, `basix`, `mpi4py`, and CUDA-enabled `petsc4py` must share the **same MPI library and nanobind ABI** in one Python environment, avoid mixing `apt`/`conda` CPU-only DOLFINx packages with a separately built CUDA `libpetsc.so`. Two clean options:

1. **Spack (recommended for native workstations & HPC)**: Use the portable environment template [spack/spack.yaml](../spack/spack.yaml) so Spack builds `basix`, `dolfinx`, `mpi4py`, and CUDA-enabled `petsc4py` in a single unified dependency graph:
   ```bash
   spack env create cufem-env spack/spack.yaml
   spack env activate cufem-env
   # Optional (recommended when CUDA is already installed, e.g., on HPC):
   # spack external find cuda
   spack concretize -f && spack install

   pip install "cuda-core[cu12]"   # or "cuda-core[cu13]" on CUDA 13 systems
   pip install --no-deps -e .      # preserves Spack's ABI-matched basix/dolfinx/petsc4py
   ```
   `spack/spack.yaml` stays portable without a hardcoded `cuda_arch`; when targeting a specific GPU architecture, add `cuda_arch=` (e.g., `80` A100, `86` RTX 30xx, `89` RTX 40xx / L40, or `90` H100 / GH200) in your local Spack environment or profile. Both HDF5 (`XDMFFile` / `VTKHDFFile`) and ADIOS2 (`VTXWriter`) are enabled by default in `spack/spack.yaml`.
2. **Native source build into `.venv`** (workstations with an existing CUDA PETSc at `$PETSC_PREFIX`):
   - Build `basix` (C++ & Python) and `dolfinx` (C++ & Python) with the **same** `nanobind` version (e.g., `nanobind>=2.0,<3.0` — note that PyPI `fenics-basix` wheels use nanobind's `abi3` stable ABI and cannot share type registries with non-stable `dolfinx`).
   - Build `mpi4py` with `LDSHARED="$PETSC_PREFIX/bin/mpicc -shared -L$PETSC_PREFIX/lib -Wl,-rpath,$PETSC_PREFIX/lib"` so `-lmpi` links PETSc's MPICH rather than a system OpenMPI in `/usr/lib`.
   - Pass `-DPython3_EXECUTABLE="$PWD/.venv/bin/python"` to CMake when configuring C++ `dolfinx`, and use `.venv/bin/python` / `uv run --no-sync` afterward so `uv` does not overwrite the matching local `basix` build.

