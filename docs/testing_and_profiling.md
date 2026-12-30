# Testing, Built-In Telemetry, and Empirical GPU Auto-Tuning

This document describes **`cufem`**'s automated verification suite, built-in compile-time and runtime profiling telemetry, CEED benchmark suite, and persistent multi-strategy GPU auto-tuner.

*(For manual CLI profiling with `ncu`, `nsys`, `compute-sanitizer`, and PETSc `-log_view`, see [profiling.md](./profiling.md).)*

---

## 1. Automated Test Suite (`tests/`)

The test suite (**443 passed, 6 skipped** on GH200) covers unit, GPU correctness, convergence, end-to-end PDE problem verification, and live serial & 2-rank MPI DOLFINx equivalence tests:

### Unit Tests (`tests/unit/`, CPU-runnable + JIT/auto-tuner GPU tests)
- **[test_frontend.py](../tests/unit/test_frontend.py)**: UFL lowering (`action`, `adjoint`, `derivative`, `extract_blocks`), Basix tabulation, tensor-product DOF permutations, GLL collocation detection, and 1D TP `PTransferMat` factorization/codegen (`test_p_transfer_tp_factorization_and_codegen`).
- **[test_ir_and_register_model.py](../tests/unit/test_ir_and_register_model.py)**: Scalar DAG construction, `COND` folding, register-pressure scheduler & rematerialization, unified strategy selection across simplices & quads/hexes (warp-lane efficiency, multi-batch sweep cliffs, `Q1` direct/sub-warp vs. `Q2+`/`H1+` sum-factorization), 3D block-planar compact `P × P × Q` slab accounting & staged `__shared__` 1D table parity (`slab_slice_3d`), explicit `strategy_override` validation, and `use_active_cells` cell-subset codegen across tensor & simplex kernels.
- **[test_jit_smoke.py](../tests/unit/test_jit_smoke.py)**: NVRTC compilation, disk cubin caching (`CUFEM_CACHE_DIR`), in-process kernel cache & `clear_kernel_cache()`, PEP 561 `py.typed` marker, `analyze_form(..., complex_mode=True)` guard, and `cuFuncGetAttribute` introspection smoke tests.
- **[test_qdata_split.py](../tests/unit/test_qdata_split.py)**: Exact Edmonds–Karp min-vertex-cut `qdata` splitting, `QDataLayout` selection, `scalar_bytes` propagation on `KernelIR`, and reciprocal-CSE safe-range folding.
- **[test_telemetry_and_autotune.py](../tests/unit/test_telemetry_and_autotune.py)**: `benchmark_operator()` / `ProfileReport` JSON export, multi-strategy `autotune_form()` racing `ONE_THREAD_PER_CELL` vs. `WARP_PER_CELL` vs. `BLOCK_3D_SUMFACT` on distorted (non-affine) `Q1` quads and 3D hexes, spill rejection, and disk cache hits.

### GPU Correctness, Integration & Convergence Tests (`tests/correctness/`, `tests/convergence/`)
- **[test_simplex_mvp.py](../tests/correctness/test_simplex_mvp.py)**: 2D/3D simplex operators (`triangle`, `tetrahedron`, $P_1\text{–}P_3$, FP64 & FP32), exact reference comparison, and MMS convergence.
- **[test_sum_factorization.py](../tests/correctness/test_sum_factorization.py)**: 2D quad and 3D hex two-way sum factorization across $p = 1 \dots 7$ (GL & collocated GLL, standard & TP Basix elements), curved isoparametric $Q_2$ hexes, $Q_3$ MMS convergence with PETSc CG, and 3D `Q2`/`Q3` vector (`bs=3`, `bs=5`, FP64/FP32, linear elasticity, coupled, Neo-Hookean) `block_diagonal` zero-spill parity tests.
- **[test_petsc_matshell.py](../tests/correctness/test_petsc_matshell.py)**: `MatShell` (`MatComputeOperator` entry-by-entry check, `multAdd`, `multTranspose`, `getDiagonal`, BC symmetry, GPU CG/GMRES solves, and strict `CpuToGpu == 0` / `GpuToCpu == 0` transfer checks).
- **[test_nonlinear_mixed_dg.py](../tests/convergence/test_nonlinear_mixed_dg.py)**: Nonlinear `SNESProblem` (Taylor remainder $\mathcal{O}(h^2)$ check + Newton solve), mixed-space `BlockMatShell` (`MatNest` / `PCFIELDSPLIT`), exterior (`ds`) Neumann/Robin BCs, and interior (`dS`) SIPG Discontinuous Galerkin convergence.
- **[test_ts.py](../tests/correctness/test_ts.py)**: `TSProblem` across `bdf`, `cn`, `beuler`, `rosw`, `arkimex` (fully implicit and IMEX), temporal convergence order, coupled weak-BC Euler with `BlockJacobiPC`, and `TSProblem(..., autotune=True)` on multi-integral `Q1` forms with DG0 coefficients.
- **[test_euler_forms.py](../tests/correctness/test_euler_forms.py)**: Weak Euler `ds` fluxes, scalar diagonal, and $4 \times 4$ nodal block-diagonal verification.
- **[test_scalar_functional.py](../tests/correctness/test_scalar_functional.py)**: Rank-0 `mode="scalar"` functionals across all 5 strategies, cell types, `dx`/`ds`/`dS`, `BoundOperator`, and `autotune_form`.
- **[test_subdomains_and_bcs.py](../tests/correctness/test_subdomains_and_bcs.py)**: Additive subdomain-tagged `dx(tag)`/`ds(tag)`/`dS(tag)` integrals and unified inhomogeneous / 100% GPU-resident time-dependent Dirichlet BCs across `MatShell`, `BlockMatShell`, `SNESProblem`, and `TSProblem`.
- **[test_geometry_quantities.py](../tests/correctness/test_geometry_quantities.py)**: `CellDiameter`, `CellVolume`, `FacetArea`, `Circumradius`, `MinCellEdgeLength`, and `MaxCellEdgeLength` across all 5 cell types (including distorted non-affine trapezoid quads, `BLOCK_3D_SUMFACT` / `BLOCK_2D_ZSWEEP_SUMFACT` inverse vertex permutations, `WARP_PER_CELL`, DG1 SIPG action/diagonal with restricted `CellDiameter('+')`/`('-')`, and `0 B` spill checks).
- **[test_dolfinx_adapter.py](../tests/correctness/test_dolfinx_adapter.py)**, **[test_dolfinx_equivalence.py](../tests/correctness/test_dolfinx_equivalence.py)**, **[test_dolfinx_mpi.py](../tests/correctness/test_dolfinx_mpi.py)** & **[test_examples_equivalence.py](../tests/correctness/test_examples_equivalence.py)**: `cufem.dolfinx` adapter verification (`LinearProblem`, single-field and nested `BlockSNESProblem` `NonlinearProblem`, `TransientProblem`, `CompiledVector`/`CompiledScalar`, `P` + `shift_constant`, `set_nullspace()`/`set_near_nullspace()`, dynamic BC DOF-set updates, `mesh_from_dolfinx`, `MeshTags`, `DirichletBC`, vector `Constant`s, cross-space `coeff_dofmaps`, `SNES`, `TS`, `BlockMatShell`, `PMultigrid`, `MeshGPU` owned/ghost BC safety, `resolve_device_id`, and DOLFINx 0.12 discontinuous geometry via `fem.interpolate_geometry`), live serial `@pytest.mark.dolfinx` equivalence tests comparing directly against `dolfinx.fem.petsc` (including all standardized examples), and live `mpirun -n 2` MPI tests (`LinearProblem` with localized BCs/`update_*`/`warm_start`, DG1 SIPG `dx+dS+ds` under `GhostMode.shared_facet` + `GhostMode.none` guard, `NonlinearProblem` continuation + vector `BlockJacobiPC`, nested `BlockSNESProblem`, `TSProblem` `BDF2`, 3D `PMultigrid` adjointness + `petsc_options`, 2D Stokes `BlockMatShell`, MPI nullspace/`P` verification, `vec_stride_minmax` NaN/Inf/empty-rank MPI checks, and multi-node in-memory CUBIN broadcast + double-overlapped `MatShell`/`SNESProblem`/`TSProblem` parity).
- **[test_step9_mpi_pmg_graphs.py](../tests/correctness/test_step9_mpi_pmg_graphs.py)**: `PMultigrid` ($p$-multigrid V/W-cycles, `fine_shell` reuse, `BlockJacobiPC` smoothers, `FGMRES`/`GMRES` non-SPD solves, `petsc_options` cleanup), sum-factorized `PTransferMat` adjoint/polynomial/zero-spill tests (1D/2D/3D, `bs=1`/`bs=3`, FP64/FP32, 2-rank MPI balanced & 0-cell rank), 2-rank MPI `MatShell`, and standalone `CapturedOperatorGraph` CUDA Graph replay.
- **[test_qdata_caching.py](../tests/correctness/test_qdata_caching.py)**: `cache_jacobian_data=True` GPU parity across `MatShell`, `SNESProblem`, `TSProblem`, `float32`, vector `block_size=3`, cross-space DG0 coefficients, and DOLFINx nonlinear/TS numerical parity.

### End-to-End PDE Problem Verification Suite (`tests/problems/`, `@pytest.mark.problem`)
Eight canonical PDE suites (24 parametrized cases) verifying full UFL → GPU PETSc solve accuracy (MMS $L^2$/$H^1$/temporal rates, invariants, and spill checks):
- **[test_mixed_bc_poisson.py](../tests/problems/test_mixed_bc_poisson.py)**: 2D/3D variable-coefficient Poisson–Helmholtz with simultaneous Dirichlet, Neumann, and Robin BCs.
- **[test_linear_elasticity.py](../tests/problems/test_linear_elasticity.py)**: 3D linear elasticity on tets (`BlockJacobiPC`) and $Q_2$ hexes (`PMultigrid`).
- **[test_neohookean.py](../tests/problems/test_neohookean.py)**: 3D finite-strain Neo-Hookean hyperelasticity full `SNESProblem` + `BlockJacobiPC` solve on tets and hexes.
- **[test_stokes.py](../tests/problems/test_stokes.py)**: 2D Taylor–Hood ($P_2\text{–}P_1$ & $Q_2\text{–}Q_1$) incompressible Stokes via `BlockMatShell` (`MatNest`) + `MINRES` + `PCFIELDSPLIT`.
- **[test_supg_convection_diffusion.py](../tests/problems/test_supg_convection_diffusion.py)**: 2D advection-dominated SUPG convection–diffusion MMS, `MatMultTranspose`, and boundary-layer oscillation suppression.
- **[test_sipg_dg_poisson.py](../tests/problems/test_sipg_dg_poisson.py)**: 2D SIPG Discontinuous Galerkin Poisson (`dx + dS + ds`) for $\text{DG}_1$/$\text{DG}_2$ on triangles and quads.
- **[test_nonlinear_transient.py](../tests/problems/test_nonlinear_transient.py)**: 2D transient nonlinear viscous Burgers (`TSProblem` `BDF2`/`CN`, `time_constant`, spatial/temporal convergence, energy dissipation).
- **[test_compressible_euler_sod.py](../tests/problems/test_compressible_euler_sod.py)**: 2D compressible Euler Sod shock tube on triangles and quads (exact Riemann $L^1$ convergence, mass/energy conservation, positivity).

### Running Tests & Memory Safety Checks

```bash
uv run pytest                  # Full suite (including tests/problems/)
uv run pytest -m problem       # End-to-end PDE problem suite only
uv run pytest -m "not problem" # Fast unit + operator tests only
uv run ruff check src tests benchmarks examples
uv run mypy src

# Verify zero GPU memory errors (ignore UCX/MPI startup cuCtxSetFlags API probe)
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1 \
  uv run pytest -q tests/problems/
```

**Persistent disk CUBIN cache:** The test suite shares `$CUFEM_CACHE_DIR` (defaults to `$XDG_CACHE_HOME/cufem` or `~/.cache/cufem`), storing content-addressed CUBINs keyed by SHA-256 hash (including CUDA/NVRTC version) with atomic writes, while cache-contract tests isolate via `tmp_path`. To run a cold-cache smoke check against a clean directory:

```bash
CUFEM_CACHE_DIR=$(mktemp -d) uv run pytest -q tests/unit/test_jit_smoke.py
```

---

## 2. Built-In Compiler Telemetry & Profiling

### 2.1 Compile-Time Resource Introspection (`cufem.cufc.jit.introspection`)
Immediately after NVRTC loads a kernel, `inspect_kernel()` queries the CUDA Driver API and attaches a `KernelStats` object to `op.compiled.stats`:
- `num_regs` (`CU_FUNC_ATTRIBUTE_NUM_REGS`)
- `local_size_bytes` (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` — spill detector; warns when `> 0`)
- `shared_size_bytes` (`CU_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES`)
- `const_size_bytes` (`CU_FUNC_ATTRIBUTE_CONST_SIZE_BYTES`)
- `max_active_blocks_per_sm` & `theoretical_occupancy` (`cuOccupancyMaxActiveBlocksPerMultiprocessor`)

### 2.2 Runtime Benchmarking & Roofline Report (`cufem.profiling.telemetry`)
`benchmark_operator(op, mesh, ...)` measures GPU performance using deferred `cuda.core.Event` pairs (avoiding per-iteration host sync distortion) and returns a `ProfileReport`:

```python
from cufem import benchmark_operator

rep = benchmark_operator(op, mesh, warmup=3, repeats=20)
print(rep.summary())
json_str = rep.to_json()
```

Reports:
- Timing stats: `min_us`, `median_us`, `p95_us`, `max_us`
- Throughput: `gdofs_per_sec`, `achieved_gflops`, `achieved_bandwidth_gbs`, `bandwidth_efficiency_pct`, `arithmetic_intensity`
- Supports `action`, `residual`, `diagonal`, `block_diagonal`, and `scalar` modes, multi-integral operators (`dx + ds + dS`), and pre-populated GPU `coeff_buffers` / `coeff_dofmaps` / `constants_buffer`.
- Optional NVTX markers via `nvtx_range(...)` ([nvtx.py](../src/cufem/profiling/nvtx.py)).

---

## 3. Benchmarks (`benchmarks/`)

- **[benchmarks/ceed_bp.py](../benchmarks/ceed_bp.py)**: Standard CEED Bake-Off Problems (`BP1`–`BP6`: scalar/vector mass and diffusion across polynomial degrees on 3D hexes) reporting GDOFs/s, bandwidth efficiency, register usage, and spill counts:
  ```bash
  uv run python benchmarks/ceed_bp.py
  ```
- **[benchmarks/pmg_elasticity_scaling.py](../benchmarks/pmg_elasticity_scaling.py)**: Canonical MPI-capable 3D cantilevered linear elasticity strong-scaling benchmark (`PMultigrid` `[Q1, Qp]` + `PCGAMG` or `BlockJacobiPC`, `cg`/`fcg`/`fgmres`) with optional post-solve `--split`, `--kernel-stats`, and `--json` export:
  ```bash
  mpirun -n 4 python benchmarks/pmg_elasticity_scaling.py --n 32 --degree 3 --split --kernel-stats
  ```

---

## 4. Multi-Strategy Empirical Auto-Tuner (`cufem.profiling.autotune`)

`autotune_form()` empirically races eligible kernel strategies and launch parameters directly on the target GPU and caches the winner on disk:

### Search Space (`_generate_candidate_configs`)
- **Tensor-product cells (`quadrilateral`, `hexahedron`)**:
  - Sum-factorization (`BLOCK_3D_SUMFACT` / `BLOCK_2D_ZSWEEP_SUMFACT`): sweeps `cells_per_block` across `32..256` threads/block, `min_blocks_per_sm ∈ {1, 2}`, plus a `64`-register-capped variant.
  - When $\max(n_q, n_{\text{dof}}) \le 32$ (e.g., $Q_1$, $Q_2$, $H_1$): **also races** `ONE_THREAD_PER_CELL` (`128`, `256` threads/block) and sub-warp `WARP_PER_CELL` (`128`, `256` threads/block, plus a `128`-reg-capped variant to catch the 128-reg occupancy cliff).
- **Simplices (`triangle`, `tetrahedron`)**:
  - Races `ONE_THREAD_PER_CELL` (`64`, `128`, `256`) against sub-warp `WARP_PER_CELL` across matching sub-warp widths.

### Execution & Caching Flow
1. Computes a SHA-256 cache key across all integral IR graphs, cell type, degree, quadrature, `scalar_type`, and GPU `sm_arch`.
2. On a cache miss: compiles each candidate via NVRTC (reusing the cubin cache), skips configs exceeding per-block shared memory, benchmarks via `benchmark_operator()`, filters out spilling configs (`local_size_bytes > 0` across all sub-integrals when `reject_spills=True`), and picks the lowest `median_us` winner.
3. Persists the winning `TuneConfig` atomically to `$CUFEM_CACHE_DIR/autotune/sm_<arch>/<key>.json` (default `~/.cache/cufem`).
4. On a cache hit: reloads the cached cubin directly (`benchmark_on_cache_hit=False` in `TSProblem(autotune=True)` for near-instant startup).
5. Under MPI (`comm=` passed): runs tuning on rank 0 first and broadcasts the winning `TuneConfig` (or error) to all ranks so multi-rank runs avoid cache races and pick identical strategies.
