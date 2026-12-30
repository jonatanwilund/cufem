# PETSc `MatShell`, `SNES`, and `TS` Integration

This document details how **`cufem.petsc`** connects compiled CUDA kernels (from `cufem.cufc`) to **PETSc (`VECCUDA`)**, keeps linear (`KSP`), nonlinear (`SNES`), and time-dependent (`TS`) solves strictly GPU-resident, enforces boundary conditions, and provides GPU matrix-free preconditioners.

---

## 1. Zero-Copy GPU Interop (`cufem.petsc.vec_interop`)

The #1 performance trap in GPU PETSc applications is triggering hidden host–device copies during Krylov or Newton iterations. `cufem.petsc` enforces a strict **GPU-resident contract**:

1. **Always use `VECCUDA` vectors**:
   - `create_cuda_vec(n, comm=..., block_size=...)` creates `PETSc.Vec.Type.CUDA` vectors, and every `cufem` `MatPython` shell sets `mat.setVecType(PETSc.Vec.Type.CUDA)`.
   - `petsc_scalar_type()` detects whether PETSc was built in `float64` or `float32` and validates `MeshGPU.scalar_type` matches.
2. **Zero-copy device pointer extraction (`getCUDAHandle`)**:
   - Never calls `vec.getArray()` on the solve hot path.
   - Uses `petsc4py`'s `vec.getCUDAHandle("r")` / `vec.getCUDAHandle("w")` / `vec.getCUDAHandle("rw")` (paired with `restoreCUDAHandle`), which returns raw device pointers without copying and keeps PETSc's internal `PetscOffloadMask` (`PETSC_OFFLOAD_GPU`) synchronized.
   - **Important for PETSc `TS` (`TSBDF`)**: Use read-only `"r"` handles whenever a callback only inspects a vector — `"rw"` increments PETSc's vector state and can cause `TSBDF` to detect a spurious solution discontinuity and restart its BDF history.
   - **Important for PETSc `PCJACOBI`**: PETSc enables `PCJacobiSetFixDiagonal(..., PETSC_TRUE)` by default, which copies the diagonal vector GPU→CPU during every `PCSetUp` and back CPU→GPU on the first `PCApply`. `cufem` disables it automatically (`pc_jacobi_fixdiagonal=false` in `TSProblem`, `PMultigrid`, and `cufem.dolfinx` solvers, plus the public `set_pc_jacobi_fix_diagonal(pc, False)` helper in `cufem.petsc` for custom `KSP` setups). On rare problems with exact zero diagonals on active DOFs (e.g., unused subdomain DOFs or degenerate saddle-point blocks without a `P` form), PETSc's `VecReciprocal` leaves `0.0` entries as `0.0` rather than substituting `1.0`, which can stall convergence; opt back in with `petsc_options={"pc_jacobi_fixdiagonal": True}` or `set_pc_jacobi_fix_diagonal(pc, True)` (or pass a positive-definite `P` form).
   - **GPU-native strided extrema (`vec_stride_minmax`)**: PETSc's `VecStrideMin`/`VecStrideMax` copy the entire `VECCUDA` vector from GPU to CPU on every call. `vec_stride_minmax(vec, block_size=..., stream=...)` (exported from `cufem.petsc`) runs a single cached CUDA block-reduction kernel over a read-only `"r"` handle (so `TSBDF` vector state is never perturbed), propagates `NaN` across both reduction loops and shared-memory trees (cleared via `clear_kernel_cache()`), copies only the tiny partial block extrema (`<= 2 * 256 * block_size` scalars) to host, and performs `MPI.Allreduce` when `comm.size > 1` (including empty `n_local == 0` ranks).
3. **Minimal Python dispatch overhead (`BoundOperator`)**:
   - Every PETSc wrapper binds its `MatrixFreeOperator` via `op.bind(mesh, ...)` (`BoundOperator` in [operator.py](../src/cufem/runtime/operator.py)), pre-packing constant launch configs, dofmap pointers, and static coefficient pointers once so each `MatMult` / `IFunction` call only updates `x`/`y`/dynamic state pointers and invokes `cuda.core.launch()`.
4. **CUDA stream consistency**:
   - `get_petsc_stream()` aligns `cufem` kernel launches with PETSc's active CUDA stream so `MatMult` and PETSc's `VecAXPY`/`VecDot` kernels execute in order without cross-stream races.
5. **Multi-GPU device selection & MPI compile safety**:
   - `resolve_device_id(comm)` queries PETSc's active `DeviceContext` CUDA device first (falling back to `local_rank % num_gpus` under multi-rank MPI or `cuCtxGetDevice()` in serial), and `verify_cuda_vec_device()` rejects mismatched `VECCUDA` pointers immediately.
   - `mpi_compile_guard(comm, fn)` runs compilation on rank 0 first and broadcasts compiled CUBIN bytes (or error messages) to all ranks, populating each rank's in-memory cache without N-rank cold-cache storms or requiring a shared filesystem across nodes.

---

## 2. Implemented PETSc Wrappers (`cufem.petsc`)

| Class | Module | PETSc Object | Purpose |
| --- | --- | --- | --- |
| **`MatShell`** | `cufem.petsc.matshell` | `Mat` (`MATPYTHON`, `VECCUDA`) | Linear matrix-free operator (serial & multi-GPU MPI via `HaloExchange`): `mult`, `multAdd`, lazy `multTranspose` (`ufl.adjoint`), exact `getDiagonal`, `set_nullspace()`/`set_near_nullspace()`, unified `update_coefficient()`/`update_constants()`, `mark_coefficients_dirty()`, `.kernel_stats()`, idempotent `.close()`, plus MPI-collective `lift_rhs()` for inhomogeneous Dirichlet BCs. |
| **`SNESProblem`** | `cufem.petsc.snes` | `SNES` + Jacobian `Mat` | Nonlinear Newton–Krylov solver (serial & multi-GPU MPI) compiling residual `F(u; v)`, exact Jacobian action `ufl.action(ufl.derivative(F, u), dx)`, exact Jacobian diagonal, optional `P` (`p_mat`), and opt-in `cache_jacobian_data=True` on GPU (`set_update`, `refresh_bcs`, `.kernel_stats()`, idempotent `.close()`). |
| **`BlockSNESProblem`** | `cufem.petsc.block_snes` | `SNES` + `MatNest` | Nested multi-field nonlinear Newton–Krylov solver (serial & multi-GPU MPI) compiling per-block residuals, exact Jacobian blocks, and diagonal-block diagonals into `MatNest`/`VECNEST` for `PCFIELDSPLIT` (`set_update`, `refresh_bcs`, `get_coefficient_buffer()`, `.kernel_stats()`, idempotent `.close()`). |
| **`TSProblem`** | `cufem.petsc.ts` | `TS` + shifted `IJacobian` `Mat` | Implicit & IMEX time integrator (serial & multi-GPU MPI) compiling `IFunction` $F(t, u, \dot{u}; v)$, exact shifted `IJacobian` $(\partial F/\partial u + \sigma\,\partial F/\partial \dot{u})\,\delta u$, shifted diagonal, optional `P` (`p_mat`) and `RHSFunction` $G(t, u; v)$. Supports typed `method=BDF(...)`/`TimeMethod(...)`, `solver=Newton(...)`, `linear_solver=Krylov(...)`, `pc=`, public `shift`/`shift_constant`, `autotune=True`, `cache_jacobian_data=True`, `refresh_bcs()`, `.kernel_stats()`, idempotent `.close()`, and GPU-resident time-dependent BCs (`bc_updater` / `g_bc_fn`). |
| **`BlockJacobiPC`** | `cufem.petsc.block_jacobi` | `PC` (`PCPYTHON`) | Matrix-free coupled nodal $b \times b$ block-diagonal preconditioner (assembles via `0 B`-spill 3D compact diagonal staging incl. `bs > 3`, inverts $b \times b$ nodal blocks in `__shared__` memory via Gauss–Jordan with `0 B` spills, incl. `dx`/`ds`/`dS`; MPI block-halo assembly with zero comm in `PCApply`). |
| **`BlockMatShell`** | `cufem.petsc.block_matshell` | `MatNest` | Mixed-space block operator (e.g., Taylor–Hood Stokes) compiled from list-of-lists `[[a00, a01], [a10, None]]` or `ufl.extract_blocks(a)` for `PCFIELDSPLIT`, with optional `P` (`p_shell`), `set_nullspace()`/`set_near_nullspace()`, `mark_coefficients_dirty()`, `.kernel_stats()`, idempotent `.close()`, and MPI-collective `lift_rhs()` forwarding `coeff_arrays`/`coeff_dofmaps`. |
| **`PMultigrid` / `PTransferMat`** | `cufem.petsc.pmultigrid` | `PCMG` + transfer `Mat`s | GPU $p$-multigrid hierarchy (serial & multi-GPU MPI) with sum-factorized SoA `P`/`R` kernels on 2D quads & 3D hexes (SoA 1TPC fallback for simplices/1D, `0 B` spills with `CompileOptions(warn_on_spills=True)`), globally exact inverse-multiplicity weighting, optional assembled `MATAIJCUSPARSE` coarse operator (`PCGAMG`/`PCHYPRE`/direct), `fine_shell` reuse, configurable smoothers (incl. `BlockJacobiPC`), non-SPD outer KSPs, `.kernel_stats()`, idempotent `.close()`, and `attach_to_fieldsplit()`. |
| **`config` / `result`** | `cufem.petsc.{config,result}` | Python dataclasses | Typed solver/PC/nullspace configs (`Krylov`, `Newton`, `BDF`, `TimeMethod`, `Smoother`, `BlockJacobi`, `PMG`, `FieldSplit`, `Nullspace`) with fail-fast compatibility validation (`validate=True`), `petsc_options` always applied last, `SolveResult` (including `dry_run: bool = False`), and `ConvergenceError`. |
| **`HaloExchange`** | `cufem.petsc._halo` | `PETSc.Scatter` (`PetscSF`) | Internal zero-copy GPU global (`VECMPICUDA`) ↔ local (`VECSEQCUDA`) halo exchange shared across all wrappers when `comm.size > 1` (zero overhead in serial), with MPI-collective double-overlapped ghost-only `execute_overlapped()` using a low-priority `CU_STREAM_NON_BLOCKING` interior compute stream, a high-priority `CU_STREAM_NON_BLOCKING` boundary pack/kernel stream (so boundary work preempts interior SMs), and reusable non-timing CUDA events for cell-everywhere `MatShell`, `SNESProblem`, and `TSProblem`. |

> **Note on CPU-only `dry_run` mode:** `cufem.petsc` config and result dataclasses import cleanly with neither `petsc4py` nor `cuda-core` installed. However, all live PETSc wrappers (`MatShell`, `BlockMatShell`, `SNESProblem`, `BlockSNESProblem`, `TSProblem`, `BlockJacobiPC`, `PMultigrid`) and raw PETSc escape hatches (`.ksp`, `.snes`, `.ts`, `get_fieldsplit_is()`, `mat_shell()`, `block_mat_shell()`) require PETSc/CUDA and fail fast in `dry_run` mode. See [dolfinx.md](./dolfinx.md#6-cpu-only-pre-flight-dry_run-mode).

---

## 3. Matrix-Free Boundary Conditions on the GPU

### Strong Dirichlet BCs (`MeshGPU(..., bc_dofs=..., bc_values=...)`)
Enforced symmetrically inside the fused CUDA kernels via a 1-byte device mask (`d_bc_mask`) and compact 1D index helpers over `d_bc_indices` / `d_owned_bc_indices` (`O(num_bc_dofs)` threads instead of scanning all `total_dofs`). `MeshGPU.set_bcs()` validates `0 <= bc_idx < total_dofs` and raises `ValueError` on negative or out-of-bounds indices. Shared SNES/TS/BlockSNES BC residual helpers live in `cufem.petsc._bc`.
1. **In `MATOP_MULT` ($y = \tilde{A} x$)**: Action coefficient gather masks `x_eff[dof] = is_bc ? 0.0 : x[dof]`, scatter skips constrained rows, and a compact 1D helper over `d_bc_indices` / `d_owned_bc_indices` sets `y[bc_dof] = x[bc_dof]` (or `+=` for `multAdd`, preserving symmetry for CG).
2. **In `MATOP_GET_DIAGONAL` / `block_diagonal`**: Sets constrained diagonal entries to `1.0` (or the $b \times b$ identity block) via `O(num_bc_dofs)` threads.
3. **In `SNES` / `TS` residuals**: Enforces `r[bc_dof] = u[bc_dof] - g[bc_dof]` on GPU over `d_owned_bc_indices` (with `update_g_bc` / `update_g_bc_device` and `bc_updater(t, d_g_bc, stream)` for 100% GPU-resident time-dependent BCs).

### Weak Boundary Conditions (`ufl.ds`)
Alternatively, BCs (e.g., Lax–Friedrichs far-field and slip-wall Euler fluxes in [examples/sod_shock_tube_bdf_rv.py](../examples/sod_shock_tube_bdf_rv.py)) can be formulated directly via `ufl.ds` (and subdomain-tagged `ufl.ds(tag)`) surface integrals. `cufem.cufc` compiles `ds` (and interior `dS`) integrals automatically for residuals, Jacobian actions, scalar functionals, scalar diagonals, and $b \times b$ block diagonals — avoiding any strong-BC masking artifacts on coupled hyperbolic systems.

---

## 4. `TSProblem` (Implicit & IMEX Time Integration)

`TSProblem` implements PETSc's standard DAE interface $F(t, u, \dot{u}; v) = G(t, u; v)$:

```python
from cufem.petsc import BDF, BlockJacobi, TSProblem

with TSProblem(
    ifunction_form,
    state=u,
    state_dot=u_dot,
    mesh=mesh,
    time_constant=t_const,          # Optional UFL Constant auto-updated at each TS stage
    coeff_arrays={eps: eps0},       # Static/updated GPU auxiliary coefficients
    coeff_dofmaps={eps: dg0_dm},    # Optional non-matching spaces (e.g., DG0 viscosity)
    constants={lam: lam0},          # UFL Constant table synced to GPU
    method=BDF(2, adapt="none"),
    pc=BlockJacobi(),               # Optional nodal b×b block Jacobi
    autotune=True,                  # Empirically tunes & caches IFunction + IJacobian
) as prob:
    u_vec = prob.create_vec()
    prob.ts.solve(u_vec)
```

Key design points:
- **Live shift & scale**: PETSc passes the stage shift $\sigma$ into `IJacobian`; `TSProblem` updates its internal shift `ufl.Constant` on GPU without recompiling. `_TSJacContext.scale()` also supports PETSc `MatScale` (used by fully-implicit `ARKIMEX`).
- **Dynamic auxiliary coefficients**: Update GPU auxiliary buffers between steps via unified `prob.update_coefficient(...)` (accepting host arrays or live GPU buffers/`VECCUDA` vectors) or `prob.update_constants(...)` with zero host–device round trips, and call `prob.mark_coefficients_dirty()` after in-place writes to a raw `get_coefficient_buffer()` handle; `stateIncrease()` propagates to nested sub-mats and `p_mat`, and cached `BlockJacobiPC` / `qdata` buffers are invalidated automatically using read-only `"r"` `VECCUDA` handles so `TSBDF` history is never perturbed.
- **Isolated options prefix**: Every `TSProblem` gets a unique `petsc_options_prefix` so multiple problems in one process never collide in PETSc's global options database.

---

## 5. GPU-Resident Preconditioning Options

1. **Point-Jacobi & Chebyshev (`PCJACOBI` / `PCKSP` + `KSPCHEBYSHEV`)**: Available out of the box via `MATOP_GET_DIAGONAL`.
2. **Separate Preconditioner Form (`P`) & Nullspaces**: Pass `P=` consistently across `LinearProblem`, `NonlinearProblem`, `TransientProblem`, `block_mat_shell`, `SNESProblem`, and `TSProblem` to bind a distinct preconditioner `Mat` (`p_mat`) — e.g. `P = shift_c * inner(TrialFunction(V), v) * dx` with `shift_constant=shift_c` on `TSProblem`/`TransientProblem` (reading `prob.shift` / `prob.shift_constant`), as used in [examples/sod_shock_tube_bdf_rv.py](../examples/sod_shock_tube_bdf_rv.py). `MatShell`, `BlockMatShell`, and `LinearProblem` also provide `set_nullspace()` / `set_near_nullspace()` (plus declarative `nullspace=` / `near_nullspace=` kwargs on `LinearProblem`), and `MatShell.update_constants()` accepts either keyed `{ufl.Constant: value}` mappings or flat positional arrays.
3. **Nodal Block-Jacobi (`BlockJacobiPC`)**: Exact $b \times b$ nodal diagonal block inversion on GPU for coupled vector systems (`pc=BlockJacobi()`).
4. **Scalable $p$-Multigrid (`PMultigrid`)**: Polynomial hierarchy $p \to \dots \to 1$ with sum-factorized SoA `PTransferMat` kernels (2D quad & 3D hex, `0 B` spills), optional `fine_shell` reuse, configurable smoothers (`smoother_type`, `smoother_pc_type="block_jacobi"`), V/W cycles, non-SPD `create_ksp(ksp_type="fgmres")`, `attach_to_fieldsplit()` for `BlockMatShell`/`PCFIELDSPLIT` blocks, and optional GPU-resident assembled $p=1$ coarse matrices (`coarse_mat` as `MATAIJCUSPARSE` with `PCGAMG`/`PCHYPRE`/direct solves and `set_coarse_near_nullspace()`). When `coarse_pc_type="gamg"`, `PMultigrid` applies GPU-tuned `PCGAMG` defaults (`mg_coarse_pc_gamg_threshold=0.02`, `mg_coarse_pc_gamg_process_eq_limit=1000`, `mg_coarse_pc_gamg_coarse_eq_limit=500`), all overridable via `petsc_options={...}`.
5. **Field-Split (`BlockMatShell` + `PCFIELDSPLIT`)**: Block operators via `ufl.extract_blocks` + PETSc `MatNest`.

---

## 6. PETSc Profiling Integration

`MatShell`, `SNESProblem`, and `TSProblem` report exact analytical kernel FLOPs across primary and facet stages to PETSc (`PetscLogGpuFlops`) and work seamlessly with `-log_view`, `-log_view_gpu_time`, and NVIDIA Nsight Systems (`nsys`). See [profiling.md](./profiling.md) for CLI workflows.
