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
    solver="gmres",
    pc="jacobi",
    rtol=1e-11,
) as prob:
    prob.solve()  # 100% GPU-resident lifting + Krylov solve; populates prob.result & copies into uh

    # Zero-reallocation continuation / parameter sweeps (also supports warm_start=True, sync=False)
    beta.value = np.array([0.5, -0.1], dtype=np.float64)
    kappa.interpolate(lambda x: 2.0 + 0.5 * x[0])
    prob.update_constants()
    prob.update_coefficients()
    prob.update_bcs()
    prob.solve(warm_start=True)

# Blocked/mixed linear solve (e.g., Taylor-Hood Stokes with declarative Nullspace & PMG)
with cdx.LinearProblem(
    [[a00, a01], [a10, None]],
    [None, None],
    P=[[a00, None], [None, a_pmass]],
    bcs=[bcs_u, []],
    u=[uh, ph],
    solver="minres",
    pc=cdx.FieldSplit(
        kind="additive",
        blocks={"u": cdx.PMG(coarse="gamg"), "p": cdx.Krylov("cg", pc="jacobi", rtol=1e-7)},
    ),
    nullspace=cdx.Nullspace(constant_blocks=(False, True), transpose=True),
    rtol=1e-11,
) as stokes_prob:
    stokes_prob.solve()

# Rank-0 GPU scalar functional evaluation (supports dx, ds, dS, MeshTags, and MPI allreduce)
energy = cdx.assemble_scalar(ufl.inner(ufl.grad(uh), ufl.grad(uh)) * ufl.dx)

# Write directly using standard DOLFINx I/O
with io.VTXWriter(msh.comm, "solution.bp", [uh]) as vtx:
    vtx.write(0.0)
```

---

## 2. Nonlinear (`NonlinearProblem`) and Time-Dependent (`TransientProblem`) Solves

### Nonlinear Newton–Krylov (`NonlinearProblem` — single-field & blocked)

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
    solver=cdx.Newton("newtonls", rtol=1e-11, atol=1e-12, max_it=25),
    linear_solver=cdx.Krylov("cg", rtol=1e-10),
    pc=cdx.BlockJacobi(),  # Or "jacobi" / PMG(...)
) as prob:
    prob.solve()

    # Zero-reallocation continuation updates (sync=False skips both entry H->D and exit D->H)
    alpha.value = 3.0
    lam.value = 0.5
    prob.update_constants()
    prob.update_coefficients()
    prob.update_bcs()
    prob.solve(sync=False)
    prob.sync_to_host()
```

For coupled multi-field nonlinear problems (e.g., Cahn–Hilliard), pass lists `[F0, F1], [c, mu]` and `pc=cdx.FieldSplit(...)` directly to `NonlinearProblem`. Live GPU sub-vectors are accessed via `prob.solution_vec(block)` and can be passed directly into `prob.update_coefficients({c_prev: prob.solution_vec(0)})` with zero host round trips.

### Implicit & IMEX Time Integration (`TransientProblem`)

```python
u, u_dot = fem.Function(V), fem.Function(V)
t_const = fem.Constant(msh, 0.0)
nu = fem.Constant(msh, 0.05)
F = (u_dot * v + nu * ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx

# For 100% GPU-resident time-dependent Dirichlet BCs, pass bc_updater(t, d_g_bc, stream)
with cdx.TransientProblem(
    F,
    u,
    u_dot,
    bcs=bcs,
    time_constant=t_const,
    bc_updater=my_gpu_bc_kernel,  # Optional zero-host-sync GPU BC updater
    method=cdx.BDF(2, adapt="none"),
    solver=cdx.Newton("newtonls", rtol=1e-10, atol=1e-12),
    linear_solver=cdx.Krylov("gmres", rtol=1e-10),
    pc="jacobi",
) as prob:
    prob.solve(t0=0.0, t_end=1.0, dt=0.01)  # Populates prob.result; raises ConvergenceError on failure
```

Callbacks can be passed at construction (`pre_step=`, `post_step=`, `monitor=`) or registered post-construction via `prob.set_pre_step(...)`, `prob.set_post_step(...)`, and `prob.set_monitor(...)` (useful when callbacks capture `prob.coefficient_buffer(...)`).

---

## 3. Composable Builders, Configs & Preconditioners

| Helper / Config | Returns | Purpose |
| --- | --- | --- |
| `LinearProblem(a, L, ...)` | Context manager | End-to-end single-field or blocked (`MatNest`) GPU linear solve with optional `P`, declarative `nullspace=`/`near_nullspace=`, typed `solver=`/`pc=`, auto-derived `PMG` (including inside `FieldSplit` blocks), `warm_start=True`, `sync=False`, `assemble_rhs=False`, `SolveResult`/`ConvergenceError`, `.solution_vec(block=None)`, `.kernel_stats()`, and idempotent `.close()`. |
| `NonlinearProblem(F, u, ...)` | Context manager | End-to-end single-field (`SNESProblem`, optional `P`, `cache_jacobian_data=True`) or blocked (`BlockSNESProblem` with `MatNest`/`FieldSplit`) GPU nonlinear solve, typed `solver=Newton(...)`/`linear_solver=Krylov(...)`/`pc=`, `sync=False`, `.solution_vec(block=None)`, `.coefficient_buffer()`, `mark_coefficients_dirty()`, `.kernel_stats()`, and idempotent `.close()`. |
| `TransientProblem(F, u, u_dot, ...)` | Context manager | End-to-end implicit/IMEX PETSc `TS` (`method=BDF(2)` / `TimeMethod(...)`), optional `G=`, `P=`, `shift_constant=`, `time_constant=`, `bc_updater=`, constructor or setter `pre_step`/`post_step`/`monitor`, `sync=False`, `.solution_vec()`, `.coefficient_buffer()`, `.kernel_stats()`, and idempotent `.close()`. |
| `Krylov`, `Newton`, `BDF`, `TimeMethod`, `Smoother`, `BlockJacobi`, `PMG`, `FieldSplit`, `Nullspace` | Frozen dataclasses | Re-exported typed configs from `cufem.petsc` with fail-fast compatibility checks (`validate=True`) and `petsc_options` escape hatch (always applied last). |
| `SolveResult`, `ConvergenceError` | Dataclass / Exception | Structured solve telemetry (`converged`, `reason`, `iterations`, `solve_time`, `compile_time`, `residual_norm`, `linear_iterations`, `nonlinear_iterations`, `final_time`, `h2d_bytes`, `d2h_bytes`); `err.result` attached on failure. |
| `mesh_from_dolfinx(V, ...)` | `MeshGPU` | Converts DOLFINx `Mesh` (`(N, 3) -> (N, gdim)`), owned-cell `dofmap`, exterior/interior facets, `MeshTags`, and `DirichletBC`s (`dolfinx.fem.set_bc`). |
| `mat_shell(a, bcs=...)` | `MatShell` | Low-level GPU matrix-free linear operator with auto-extracted `Function` coefficients, cross-space `coeff_dofmaps`, `Constant`s, and `MeshTags`. |
| `block_mat_shell(a, spaces, bcs=...)` | `BlockMatShell` | Low-level mixed-space PETSc `MatNest` accepting list-of-lists or mixed UFL forms with optional `P` blocks. |
| `assemble_vector(L, ...)` | `PETSc.Vec` (`VECCUDA`) | GPU assembly of rank-1 linear form `L(v)` (unmasked by default to match `dolfinx.fem.assemble_vector`). |
| `CompiledVector(L, ...)` | Context manager | Reusable GPU-resident assembler for `L(v)` with unified `update_constants()`/`update_coefficients()`, `apply_bc_mask=False`, `.kernel_stats()`, and idempotent `.close()`. |
| `assemble_scalar(J, ...)` | `float` | GPU `mode="scalar"` reduction across `dx`/`ds`/`dS` + `MeshTags` with `MPI_SUM` across ranks. |
| `CompiledScalar(J, ...)` | Context manager | Reusable GPU-resident rank-0 scalar functional evaluator with unified `update_constants()`/`update_coefficients()`, `.kernel_stats()`, and idempotent `.close()`. |
| `assemble_coarse_matrix(a_coarse, ...)` | `PETSc.Mat` | Assembles a $p=1$ coarse bilinear form on CPU via DOLFINx and converts it to GPU-resident `MATAIJCUSPARSE` (zeroing clamped Dirichlet BC DOFs before orthonormalizing any near-nullspace) for `PMultigrid`. |
| `function_to_cuda_vec` / `cuda_vec_to_function` | `PETSc.Vec` / `Function` | Explicit host↔GPU transfers at setup and I/O boundaries (with `u.x.scatter_forward()`). |
| `sync_bcs_to_gpu` / `sync_function_to_device` / `sync_device_to_function` | `None` / `Function` | Push updated DOLFINx `DirichletBC`s or auxiliary `Function`s to GPU, or copy a raw GPU `Buffer` back into a `Function` (with `scatter_forward()`). |

---

## 3.5 Migrating from `v0.4.x` to `v0.5.0`

| `v0.4.x` | `v0.5.0` |
| --- | --- |
| `cdx.p_multigrid(a_levels, spaces, ...)` | `cdx.LinearProblem(a, L, ..., pc=cdx.PMG(...))` |
| `cdx.snes_problem(F, u, ...)` / `cdx.block_snes_problem(...)` | `cdx.NonlinearProblem(F, u, ...)` (single-field or `[F0, F1], [u0, u1]`) |
| `cdx.ts_problem(F, u, u_dot, ...)` | `cdx.TransientProblem(F, u, u_dot, ..., method=cdx.BDF(2))` |
| `cdx.block_mat_shell` + manual `KSP` / `MatNullSpace` | `cdx.LinearProblem([[a00, a01], [a10, None]], ..., pc=cdx.FieldSplit(...), nullspace=cdx.Nullspace(...))` |
| `P_form=...` (`SNESProblem`, `TSProblem`) | `P=...` everywhere |
| `options_prefix=...` | `petsc_options_prefix=...` |
| `warn_on_spills=...` / `max_regs_32bit=...` wrapper kwargs | `compile_options=CompileOptions(warn_on_spills=..., max_regs_32bit=...)` |
| `sync_constants()` / `sync_coefficients()` / `update_coefficient_device()` | `update_constants()` / `update_coefficients()` (accepts host arrays, `Function`s, or live GPU buffers/vecs) |
| `prob.attach_block_jacobi()` | `pc=cdx.BlockJacobi()` |
| `obj.destroy()` on `cufem` objects | `obj.close()` (idempotent; prefer `with ... as ...:`) |
| `prob.shell._block_jacobi_pc` / `op.compiled.stats` scraping | `prob.kernel_stats()` and `prob.result` (`SolveResult`) |

---

## 4. Element Support, DOF Ordering & MPI Notes

- **Supported elements**: All identity-mapped scalar, vector, and tensor Lagrange (`CG`) and Discontinuous Galerkin (`DG`) elements on `interval`, `triangle`, `quadrilateral`, `tetrahedron`, and `hexahedron` (including curved isoparametric and DOLFINx 0.12 discontinuous `fem.interpolate_geometry` meshes). Because DOLFINx applies entity-orientation DOF permutations directly to `V.dofmap.list` for higher-order Lagrange elements at `FunctionSpace` construction time, `V.dofmap.list` maps directly onto `cufem.cufc`'s reference Basix tables with zero runtime permutation overhead.
- **Explicit guards**: Non-identity Piola elements ($H(\text{div})$ Raviart–Thomas/BDM, $H(\text{curl})$ Nédélec) and monolithic `MixedElement` spaces raise clear `NotImplementedError`s (use separate `[V, Q]` spaces with `block_mat_shell`).
- **MPI**: Every `cufem.dolfinx` builder (`LinearProblem`, `NonlinearProblem`, `TransientProblem`, `mat_shell`, `block_mat_shell`, `assemble_vector`, `CompiledVector`, `assemble_scalar`, `CompiledScalar`) supports both serial (`MPI.COMM_SELF`) and multi-rank MPI (`MPI.COMM_WORLD`) natively via PETSc's GPU-aware `VecScatter` (`HaloExchange`).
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

---

## 6. CPU-Only Pre-Flight (`dry_run`) Mode

For checking `v0.5.0` `cufem.dolfinx` scripts on CPU-only laptops or workstations (**no NVIDIA GPU, no `cuda-core`, and no `petsc4py`**), `cufem` provides an explicit opt-in **`dry_run`** mode backed by the pure-Python `cufem.cufc.generate_form_sources()` pipeline.

### Installing a PETSc-free `uv` environment

Upstream `fenics-dolfinx` wheels on TestPyPI ship without PETSc (`has_petsc == False`, `has_adios2 == False`, `Requires-Python >= 3.11`). Verified on macOS Apple Silicon / Python `3.13.3` with `fenics-dolfinx==0.12.0`, `fenics-basix==0.12.0`, `fenics-ffcx==0.12.0`, `fenics-ufl==2026.3.0`, `mpi4py==4.1.2`, and `numpy==2.6.0`:

```bash
uv venv --python 3.13
uv pip install --extra-index-url https://test.pypi.org/simple/ \
  --index-strategy unsafe-best-match fenics-dolfinx
uv pip install --no-deps -e .
```

- **Platform MPI notes:**
  - **macOS Apple Silicon:** The TestPyPI `fenics-dolfinx` wheel dynamically links `@rpath/libmpi.40.dylib` (OpenMPI). Install `brew install open-mpi` and prefix runs with `DYLD_LIBRARY_PATH=/opt/homebrew/lib` if your loader does not search `/opt/homebrew/lib` automatically.
  - **Linux:** Ensure the matching MPI runtime (e.g., `mpich`) is installed on the system library path.
  - **Windows:** Ensure Intel MPI runtime (`impi-rt`) is available as required by the upstream wheel.

### Opt-in precedence & usage

`dry_run` is **never** a silent fallback. Mode resolution follows strict precedence:
1. Explicit `device="cuda" | "dry_run"` keyword argument (`mesh_from_dolfinx`, `LinearProblem`, `NonlinearProblem`, `TransientProblem`, `CompiledVector`, `CompiledScalar`, `assemble_vector`, `assemble_scalar`).
2. `mesh_gpu` cross-check/inheritance (`DryRunMesh` inherits `"dry_run"` when `device is None`; passing a `DryRunMesh` with `device="cuda"` or a `MeshGPU` with `device="dry_run"` raises `ValueError`).
3. `CUFEM_DEVICE` environment variable (`"cuda"` or `"dry_run"`; any other value raises `ValueError`).
4. Default: `"cuda"` (so a broken CUDA/PETSc setup on an HPC GPU node always fails fast).

```bash
# Validate any v0.5.0 script unmodified via environment variable
CUFEM_DEVICE=dry_run uv run --no-sync python examples/run_all.py --backend cufem --quick
CUFEM_DEVICE=dry_run uv run --no-sync python examples/poisson.py --pc pmg --backend cufem
CUFEM_DEVICE=dry_run uv run --no-sync python examples/linear_elasticity.py --pc pmg --backend cufem
CUFEM_DEVICE=dry_run uv run --no-sync python examples/stokes.py --pc pmg --backend cufem
CUFEM_DEVICE=dry_run uv run --no-sync python examples/sod_shock_tube_bdf_rv.py --save-every 0
```

Programmatically, inspect the generated kernels and CUDA C++ source via `prob.dry_run_report()` (raises `RuntimeError` in `"cuda"` mode):

```python
with cdx.LinearProblem(a, L, bcs=bcs, solver="fgmres", pc=cdx.PMG(), device="dry_run") as prob:
    assert prob.is_dry_run
    report = prob.dry_run_report()
    print(report.summary())           # strategy, dofmap layout, block_dim, smem, est. regs
    cuda_src = report.sources["action"]
    prob.solve()                      # returns u unchanged; SolveResult(converged=True, reason=0, dry_run=True)
    assert prob.kernel_stats() == {}  # no NVRTC/ptxas stats in dry_run
```

### What `dry_run` validates vs. does not validate

- **Validated:**
  - All `v0.5.0` API rules, duplicate-knob checks, solver/PC compatibility (`CG`/`MINRES` + `FieldSplit`/`PMG`), nonlinear auto-PMG guards, and `GhostMode.shared_facet` checks for `dS` under MPI.
  - Real DOLFINx extraction (`extract_form_data`, `extract_bcs`, BC index bounds, exterior/interior facets, `register_meshtags`, `pack_form_constants`).
  - Real `PMG` auto-derivation (coarse `FunctionSpace`s, `ufl.replace` coarse forms, Basix `entity_dofs` coarse BC projection, `"rigid_body"` / `"constant"` near-nullspace construction, and Basix prolongation/restriction kernel generation).
  - Full pure-Python `cufc` pipeline (`analyze_form` → IR lowering → `qdata_split` when `cache_jacobian_data=True` → `LaunchPlan` selection with default SM limits → CUDA C++ source generation) for every operator kernel (`action`, `residual`, `diagonal`, `block_diagonal` + `BlockJacobiPC` inversion, `CompiledVector`, `CompiledScalar`).
  - Control-flow & state-update validation across loops (`update_constants`, `update_coefficients`, `update_bcs`, `mark_coefficients_dirty`, `sync_to_device`/`sync_to_host`, `DryRunVec`/`DryRunBuffer` sizes, idempotent `.close()`).
  - GPU-only low-level factories (`mat_shell()`, `block_mat_shell()`) and raw PETSc escape hatches (`.ksp`, `.snes`, `.ts`, `get_fieldsplit_is()`) fail fast with a clear `RuntimeError`.
- **Not validated (requires a real HPC GPU environment):**
  - NVRTC / `ptxas` compilation errors, exact hardware register counts, local-memory spills, and occupancy.
  - GPU VRAM capacity, multi-GPU device mismatches, and CUDA stream/race correctness.
  - Numerical PDE convergence, conditioning, accuracy, or PETSc runtime option validity (no solves are performed; `DryRunVec.min()`/`.max()` return `(0, 0.0)` and `CompiledScalar.evaluate()` returns `0.0`).
  - Runtime bodies of `TransientProblem` hooks (`pre_step`, `post_step`, `monitor`) and `NonlinearProblem.set_update()` (validated as callable/`None`, stored, not invoked).
  - ADIOS2 / `VTXWriter` I/O when the TestPyPI wheel ships with `has_adios2 == False` (use `--save-every 0` in examples).

