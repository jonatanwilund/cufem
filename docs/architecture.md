# `cufem` Architecture & Package Layout

This document describes the architecture, module layout, and implemented capabilities of the **`cufem`** (CUDA Finite Element Method) Python package and its internal **`cufem.cufc`** (CUDA Form Compiler) subpackage. For deeper background on individual layers, see [ffcx.md](./ffcx.md), [ufl.md](./ufl.md), [cuda.md](./cuda.md), [petsc_matshell.md](./petsc_matshell.md), [dolfinx.md](./dolfinx.md), [testing_and_profiling.md](./testing_and_profiling.md), and [profiling.md](./profiling.md).

---

## 1. End-to-End Compilation & Execution Pipeline

```text
User UFL Form (a(u, v), F(u; v), F(t, u, u_dot; v), or J(u)) + MeshGPU
  │
  ▼  Stage 1: Symbolic Frontend (cufem.cufc.frontend)
     • Uses UFL: ufl.action, ufl.derivative, ufl.adjoint, ufl.extract_blocks
     • Calls ufl.algorithms.compute_form_data(...)
     • Extracts Basix elements, 1D/ND tables (get_tensor_product_representation + DOF
       permutation), facet tables, and quadrature rules (including collocated GLL detection)
  │
  ▼  Stage 2: GPU-Aware IR (cufem.cufc.ir)
     • Lowers each integral (dx, ds, dS) into fused stages: G (Gather) → B (Eval) → D (Physics) → B^T (Int) → G^T (Scatter)
     • Builds CSE/simplified scalar DAG (COND folding, piecewise vs. varying classification)
     • Plans two-way sum factorization (quad/hex) and exact rank-2 → rank-1 diagonal / b×b block-diagonal extraction
  │
  ▼  Stage 3: Register-Aware Optimization & Strategy Selection (cufem.cufc.optimize)
     • Estimates live register peak & triggers budget-aware scheduling / rematerialization
     • Unified cost model compares ONE_THREAD_PER_CELL, WARP_PER_CELL (sub-warp),
       BLOCK_PER_CELL_SIMPLEX, BLOCK_3D_SUMFACT, and BLOCK_2D_ZSWEEP_SUMFACT using
       occupancy, lane efficiency, basis FLOP speedup, and __syncthreads() barrier cost
     • Inserts +1 shared-memory bank-conflict padding on even tensor-product strides
  │
  ▼  Stage 4: CUDA C++ Codegen (cufem.cufc.codegen)
     • Emits self-contained extern "C" __global__ CUDA C++ kernels with __launch_bounds__
     • Emits __constant__ Basix tables, __shared__ staging, symmetric BC masking,
       warp-shuffle / shared-memory block reductions (mode="scalar"), and
       atomicAdd / non-atomic DG scatter across cell and facet (ds/dS) kernels
  │
  ▼  Stage 5: JIT Compilation, Introspection & Auto-Tuning (cufem.cufc.jit / cufem.profiling)
     • Compiles via cuda.core / NVRTC with in-process + persistent disk cubin cache (CUFEM_CACHE_DIR)
     • Deadlock-safe mpi_compile_guard(comm, fn) broadcasts rank-0 CUBIN bytes across MPI ranks
     • Queries cuFuncGetAttribute (NUM_REGS, LOCAL_SIZE_BYTES, SHARED_SIZE_BYTES, occupancy)
     • autotune_form() empirically races eligible strategies/launch configs on target GPU
       (rank-0-first with MPI broadcast), rejects spills, and caches per (form, sm_arch, dtype)
  │
  ▼  Stage 6: Runtime & PETSc GPU-Resident Solvers (cufem.runtime / cufem.petsc)
     • MeshGPU holds layout-matched SoA/AoS dofmaps, coords, exterior/interior facets,
       subdomain-tagged entity sets (dx/ds/dS), and Dirichlet BC masks/values
     • BoundOperator pre-packs CUDA launch args for minimal Python dispatch overhead
     • CapturedOperatorGraph records multi-stage operators as CUDA Graphs (standalone runtime primitive; not wired into active petsc/ MPI hot paths)
     • Zero-copy VECCUDA wrappers (unified serial & multi-GPU MPI via PETSc VecScatter):
       MatShell (KSP), SNESProblem (SNES), BlockSNESProblem (MatNest SNES), TSProblem (TS),
       BlockJacobiPC, BlockMatShell (MatNest), PMultigrid (PCMG)
```

---

## 2. Package Layout & Acyclic Dependency DAG

`cufem` enforces a strict 5-layer acyclic dependency DAG (verified in CI): lower layers must never import from higher layers, `cufc`/`runtime`/`profiling` never import `petsc4py` or `dolfinx`, and `petsc` never imports `dolfinx`:

```text
cufem.cufc (pure UFL -> CUDA compiler)
   ▲
cufem.runtime (MeshGPU, MatrixFreeOperator, BoundOperator, CUDA Graphs)
   ▲
cufem.profiling (telemetry, NVTX, empirical GPU autotuner)
   ▲
cufem.petsc (MatShell, SNESProblem, BlockSNESProblem, TSProblem, BlockJacobiPC, BlockMatShell, PMultigrid, MPI)
   ▲
cufem.dolfinx (optional DOLFINx Mesh / FunctionSpace / MeshTags / DirichletBC adapter)
```

```text
cufem/
├── pyproject.toml                  # Package name: "cufem"
├── README.md
├── docs/                           # Design, profiling, and integration guides
├── src/cufem/
│   ├── __init__.py                 # Top-level API: compile_form, autotune_form, MeshGPU, ...
│   ├── py.typed                    # PEP 561 typing marker
│   ├── cufc/                       # Pure CUDA Form Compiler (zero upward imports)
│   │   ├── __init__.py             # Compiler primitives: analyze_form, lower_integral_to_ir, ...
│   │   ├── frontend/
│   │   │   ├── ufl_analysis.py     # compute_form_data, action/derivative/adjoint/extract_blocks
│   │   │   └── basix_tables.py     # 1D & ND Basix tabulation, extract_tp_1d_factors, facet tables, GLL detection
│   │   ├── ir/
│   │   │   ├── gpu_ir.py           # Fused G → B → D → B^T → G^T KernelIR dataclasses (+ QDataLayout)
│   │   │   ├── graph.py            # Scalar DAG builder, geometric lowering, COND folding, reciprocal CSE
│   │   │   ├── qdata_split.py      # Exact min-vertex-cut frozen-coefficient Jacobian qdata splitter
│   │   │   ├── sum_factorization.py# 2D/3D TP planner, compute_sumfact_smem, 48 KB guard, compact 3D diag staging
│   │   │   └── diagonal.py         # Exact scalar diagonal & b×b nodal block-diagonal IR
│   │   ├── optimize/
│   │   │   ├── register_model.py   # Live-range analysis, register estimator, rematerialization
│   │   │   └── strategy.py         # Unified multi-strategy cost model & LaunchPlan builder
│   │   ├── codegen/
│   │   │   ├── cuda_emitter.py     # CUDA C++ expressions, affine & non-affine geometry
│   │   │   ├── kernel_tensor.py    # Sum-factorized quad/hex kernels (2D & 3D z-sweep)
│   │   │   ├── kernel_simplex.py   # Direct 1-thread/cell, sub-warp, and block-per-cell kernels
│   │   │   └── kernel_facets.py    # Exterior (ds) and interior (dS) facet kernels
│   │   ├── pipeline.py             # Pure-Python generate_form_sources() & GeneratedKernel (stops before NVRTC)
│   │   └── jit/
│   │       ├── nvrtc_backend.py    # cuda.core NVRTC + in-process/disk cubin cache + clear_kernel_cache
│   │       └── introspection.py    # cuFuncGetAttribute + occupancy + spill warnings
│   ├── runtime/
│   │   ├── mesh_gpu.py             # Device-resident SoA/AoS dofmaps, coords, facets, BC masks/values
│   │   ├── operator.py             # MatrixFreeOperator, BoundOperator, compile_form()
│   │   └── cuda_graph.py           # Standalone CapturedOperatorGraph for CUDA Graph replay
│   ├── profiling/
│   │   ├── telemetry.py            # CUDA-event benchmarking, GDOFs/s, roofline ProfileReport
│   │   ├── nvtx.py                 # Optional NVTX range helpers
│   │   └── autotune.py             # Multi-strategy empirical GPU auto-tuner (MPI broadcast + disk cache)
│   ├── petsc/
│   │   ├── _bc.py                  # Shared SNES/TS/BlockSNES GPU Dirichlet BC residual helpers
│   │   ├── _constants.py           # Shared per-operator GPU constant buffer table (MatShell/SNES/TS)
│   │   ├── _halo.py                # Shared GPU PETSc VecScatter halo exchange (MPI)
│   │   ├── config.py               # Typed Krylov/Newton/BDF/PMG/FieldSplit/Nullspace configs + validation
│   │   ├── result.py               # SolveResult telemetry dataclass & ConvergenceError exception
│   │   ├── vec_interop.py          # Zero-copy VECCUDA handles, vec_stride_minmax, device resolution, mpi_compile_guard
│   │   ├── matshell.py             # MatShell (KSP: mult, transpose, diagonal, lift_rhs, set_nullspace, update_*)
│   │   ├── snes.py                 # SNESProblem (GPU Newton-Krylov SNES + P, serial & MPI)
│   │   ├── block_snes.py           # BlockSNESProblem (nested MatNest/PCFIELDSPLIT SNES, serial & MPI)
│   │   ├── ts.py                   # TSProblem (implicit/IMEX TS + P + shift_constant, serial & MPI)
│   │   ├── block_jacobi.py         # BlockJacobiPC (0 B spill shmem Gauss-Jordan b×b PC, serial & MPI)
│   │   ├── block_matshell.py       # BlockMatShell (mixed MatNest/PCFIELDSPLIT + P + coeff forwarding)
│   │   └── pmultigrid.py           # PMultigrid & sum-fact SoA PTransferMat (GPU-tuned PCGAMG defaults, serial & MPI)
│   └── dolfinx/                    # Optional DOLFINx adapter (zero import impact on cufem core)
│       ├── _dry_run.py             # Explicit opt-in CPU-only dry_run handles, report & codegen orchestration
│       ├── _pmg.py                 # Auto-derived PMG hierarchy, per-component BC projection, rigid-body modes
│       ├── mesh.py                 # mesh_from_dolfinx, facets, MeshTags, DirichletBC extraction
│       ├── vectors.py              # function_to_cuda_vec, cuda_vec_to_function, sync_device_to_function
│       ├── forms.py                # Auto-discovery of Function coeffs, dofmaps, Constants, MeshTags
│       ├── evaluators.py           # CompiledVector, CompiledScalar reusable GPU evaluators
│       └── solvers.py              # LinearProblem, NonlinearProblem, TransientProblem, mat_shell, block_mat_shell
├── tests/
│   ├── unit/                       # Frontend, IR, register scheduler, strategy, JIT, autotune
│   ├── correctness/                # Simplices, sum-fact p=1..7, PETSc KSP/TS, Euler weak BCs,
│   │                               # subdomains/BCs, scalar mode, p-multigrid, MPI overlap, CUDA Graphs
│   ├── convergence/                # Nonlinear SNES, mixed MatNest/FieldSplit, ds/dS SIPG DG
│   └── problems/                   # 8 canonical end-to-end PDE problem verification suites
├── benchmarks/
│   ├── ceed_bp.py                  # CEED BP1–BP6 GPU throughput & roofline benchmarks
│   └── pmg_elasticity_scaling.py   # MPI 3D PMultigrid linear elasticity strong-scaling benchmark
├── spack/
│   └── spack.yaml                  # Portable Spack env (DOLFINx 0.11+ / 0.12 + CUDA PETSc)
└── examples/
    ├── README.md                   # Catalog of standardized DOLFINx vs. cufem examples
    ├── run_all.py                  # Summary runner comparing cufem vs. plain DOLFINx
    ├── poisson.py                  # 2D/3D advection-diffusion-reaction (MeshTags, DG0, VTX)
    ├── linear_elasticity.py        # 3D cantilevered beam (CG + BlockJacobiPC)
    ├── hyperelasticity.py          # 3D Neo-Hookean beam (SNES continuation + BlockJacobiPC)
    ├── stokes.py                   # 2D/3D Taylor-Hood lid-driven cavity (MatNest + MINRES)
    ├── cahn_hilliard.py            # 2D blocked [c, mu] phase separation (BlockSNESProblem)
    ├── sipg_dg_poisson.py          # 2D SIPG DG Poisson (dS + ds, GhostMode.shared_facet)
    ├── supg_convection_diffusion.py # 2D SUPG boundary layer (CellDiameter, CompiledScalar)
    ├── allen_cahn.py               # 2D transient Allen-Cahn (TransientProblem TSBEULER + P)
    ├── mixed_biharmonic.py         # 2D clamped mixed biharmonic (MatNest + MINRES)
    ├── helmholtz.py                # 2D real indefinite Helmholtz (shifted-Laplacian P)
    ├── curved_geometry.py          # 2D curved quarter-annulus (DOLFINx 0.12 interpolate_geometry)
    └── sod_shock_tube_bdf_rv.py    # DOLFINx + GPU 2D compressible Euler Sod shock tube (TS + RV + VTX)
```

---

## 3. Key Architectural Decisions

1. **Standalone compiler (`cufem.cufc`) reusing `ufl` + `basix`, NOT an `ufcx.h` plugin**:
   - Enables full kernel fusion ($G^T B^T D B G$), strategy-matched `dofmap` layouts (SoA vs. AoS), in-kernel BC masking, and direct PETSc `VECCUDA` integration without CPU stack-array or single-cell ABI constraints.
   - Keeping `cufem.cufc` acyclic ensures it can be split into a standalone PyPI distribution later if needed with minimal friction.
2. **`ufl.action` + `ufl.derivative` as first-class primitives**:
   - Compiles rank-1 actions directly for linear `MatMult`, transpose `MatMultTranspose`, nonlinear residuals, exact Newton Jacobians, and exact shifted TS Jacobians ($\partial F/\partial u + \sigma\,\partial F/\partial \dot{u}$), plus exact rank-1 diagonal and $b \times b$ nodal block-diagonal extraction across `dx`, `ds`, and `dS`.
3. **Register-pressure-first optimization**:
   - Explicitly bounds register usage via live-range scheduling, rematerialization, shared-memory staging, and `__launch_bounds__`, backed by post-JIT `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` spill detection.
4. **Unified multi-strategy selection + empirical auto-tuning**:
   - **High-order quads/hexes ($p \ge 2$) & 3D hexes**: Two-way sum factorization (`BLOCK_3D_SUMFACT` / `BLOCK_2D_ZSWEEP_SUMFACT`, $\mathcal{O}(p^{d+1})$) with collocated GLL fast paths and automatic Basix DOF permutation.
   - **Low-order cells ($P_1$ tri/tet, $Q_1$ quad, low-order vector systems)**: Direct `ONE_THREAD_PER_CELL` (SoA coalesced, zero barriers) and sub-warp `WARP_PER_CELL` (`__syncwarp()`, zero `__syncthreads()`) compete directly against sum factorization in both `select_launch_plan()` and `autotune_form()`.
   - **High-order simplices**: Sub-warp `WARP_PER_CELL` and `BLOCK_PER_CELL_SIMPLEX`.
5. **Fast Python-native NVRTC JIT (`cuda.core`) + `BoundOperator`**:
   - Zero host C++ compiler required at runtime; pre-packed kernel launch arguments in `BoundOperator` minimize per-call Python overhead. `CapturedOperatorGraph` provides standalone multi-stage CUDA Graph replay in `cufem.runtime` (not wired into active `cufem.petsc` MPI hot paths).
6. **Hardware `atomicAdd` by default** (preserving mesh spatial locality) with non-atomic writes for DG spaces.

---

## 4. Implementation Status & Future Extensions

### Implemented (`v0.5.0`: 443 Passed / 6 Skipped on GH200; Live 2-Rank MPI DOLFINx 0.12 + `compute-sanitizer`)
- Cell (`dx`), exterior facet (`ds`), and interior facet (`dS`) integrals — including DOLFINx-compatible additive subdomain tags `dx(tag)`, `ds(tag)`, `dS(tag)` and tuple tags, scalar/vector/tensor `ufl.Constant`s, cross-space coefficient DOF maps, and UFL geometric quantities (`CellDiameter`, `CellVolume`, `FacetArea`, `Circumradius`, `MinCellEdgeLength`, `MaxCellEdgeLength`, including non-affine quads/hexes and restricted `dS` usage) — on `interval`, `triangle`, `quadrilateral`, `tetrahedron`, `hexahedron` (FP64 & FP32, affine, curved/non-affine, and DOLFINx 0.12 discontinuous geometry), including rank-0 `mode="scalar"` functionals (`op.scalar_numpy(...)`, `BoundOperator`, `autotune_form`) with built-in GPU block reductions.
- Optional **`cufem.dolfinx`** adapter layer (`mesh_from_dolfinx`, unified single-field and blocked `LinearProblem` with `P`/declarative `Nullspace`/auto-derived `PMG`/`warm_start`/`sync=False`, unified single-field and nested `NonlinearProblem` with `P`/`BlockJacobi`/`FieldSplit`/`sync=False`, `TransientProblem` with `BDF`/`TimeMethod`/`P`/`shift_constant`/callbacks/`sync=False`, `CompiledVector`, `CompiledScalar`, `mat_shell`, `block_mat_shell`, `assemble_vector`, `assemble_scalar`, `assemble_coarse_matrix`, typed configs & `SolveResult`/`ConvergenceError`, `.kernel_stats()`, idempotent `.close()`, explicit `Function` ↔ `VECCUDA`/raw `Buffer` transfers, and explicit opt-in CPU-only `dry_run` pre-flight mode backed by `cufem.cufc.generate_form_sources()` with zero `cuda-core`/`petsc4py` dependency — all serial & multi-GPU MPI; see [dolfinx.md](./dolfinx.md)).
- Unified GPU Dirichlet BC storage (`MeshGPU(..., bc_dofs=..., bc_values=...)`, bounds-checked via `0 <= bc_idx < total_dofs`, owned/ghost-aware via `d_owned_bc_indices`) with compact `O(num_bc_dofs)` / `O(num_owned_bc_dofs)` BC enforcement helpers (shared SNES/TS/BlockSNES residual glue in `cufem.petsc._bc`), zero-host-sync `set_bc_values_device` / `apply_bc_values`, MPI-collective `MatShell.lift_rhs` / `BlockMatShell.lift_rhs` (forwarding `coeff_arrays`/`coeff_dofmaps`), `SNESProblem.update_g_bc`, and 100% GPU-resident time-dependent BCs (`bc_updater` / `g_bc_fn`) in `TSProblem`.
- Two-way sum factorization for $p = 1 \dots 7$ (2D quads & 3D hexes, GL & collocated GLL), warp-lane-efficiency & multi-batch cost model (`strategy.py`), 3D block-planar natural-thread-order layout with compact `P × P × Q` slabs (FP64 `P % 4 == 0` multi-cell `+P` pad via `slab_slice_3d`), Stage 4 barrier fusion, block-level `__shared__` 1D table staging for `qz`-loop `tx`/`ty` reads (`shared_table_specs_3d`, eliminating `LDC` serialization with 0 extra barriers), unified `compute_sumfact_smem` + 48 KB static `__shared__` guard (`STATIC_SMEM_LIMIT_BYTES`), compact 3D `block_diagonal` staging (`s_out_q` + `s_y`, `0 B` spills including `bs > 3`), `0 B`-spill `BlockJacobiPC` (shared-memory Gauss–Jordan), sum-factorized SoA `PTransferMat` (2D quad & 3D hex, `0 B` spills), direct 1-thread/cell and sub-warp cooperative execution on all cell types, and opt-in automatic Jacobian linearization caching (`cache_jacobian_data=True` via exact Edmonds–Karp min-vertex-cut DAG splitting in `cufem.cufc.ir.qdata_split`).
- PEP 561 `py.typed` marker, hardened in-process & disk JIT kernel/CUBIN cache (`clear_kernel_cache()`, `record_compiled_cubins()`, `preload_cubin_cache()`, stats keyed on `(block_size, dynamic_shared_bytes)`, NVRTC/CUDA version in cache key, explicit `cache_dir` isolation, corrupt-`.cubin` atomic recompile recovery), deadlock-safe rank-0 CUBIN-broadcasting `mpi_compile_guard(comm, fn)`, unified `MeshGPU.bind_stream()` stream ownership, interior/boundary cell split with double-overlapped `HaloExchange.execute_overlapped()` (low-priority interior stream, high-priority boundary pack/kernel stream, and reusable `CU_EVENT_DISABLE_TIMING` events across `MatShell`, `SNESProblem`, and `TSProblem`), register-budget scheduler with rematerialization, `cuFuncGetAttribute` introspection, CUDA-event roofline telemetry (`benchmark_operator`), and persistent multi-strategy `autotune_form()` with MPI rank-0 broadcast.
- Full GPU-resident PETSc stack (unified serial & multi-GPU MPI via `HaloExchange`): `MatShell` (`set_nullspace`/`set_near_nullspace`), `SNESProblem` (`P`), `BlockSNESProblem`, `TSProblem` (`P`, public `shift`/`shift_constant`, `autotune=True`), `BlockJacobiPC`, `BlockMatShell` (`P`, `set_nullspace`/`set_near_nullspace`), `PMultigrid` (GPU-tuned `PCGAMG` defaults, sum-factorized SoA `PTransferMat`), typed configs/results (`config.py`, `result.py`), and NaN-safe `vec_stride_minmax`. `CapturedOperatorGraph` lives in `cufem.runtime` as a standalone CUDA Graph replay primitive.
- End-to-end 2D compressible Euler Sod shock-tube example (`examples/sod_shock_tube_bdf_rv.py`, DOLFINx + VTX) and CEED `BP1`–`BP6` benchmark driver (`benchmarks/ceed_bp.py`).

### Potential Future Extensions
- Optional thin C/C++ PETSc `MatShell` callback shim for eliminating the remaining ~10–15 μs Python callback overhead on tiny meshes.
- $H(\text{div})$ (Raviart–Thomas) and $H(\text{curl})$ (Nédélec) covariant/contravariant Piola pullbacks.
- ILP-based DAG instruction scheduling for very large 3D nonlinear constitutive laws (e.g., compressible Navier–Stokes / hyperelasticity).
- Optional mesh coloring for bit-deterministic scatter and Tensor Core (DMMA/TF32) backends for very high polynomial orders ($p \ge 7$).
