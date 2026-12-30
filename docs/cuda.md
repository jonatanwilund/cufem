# CUDA Programming Models & Optimization Strategies for Matrix-Free FEM

This document explains the NVIDIA CUDA hardware model, the five execution strategies implemented in **`cufc`**, and how **`cufc`** prevents register spilling and selects optimal kernels across GPU architectures.

---

## 1. Why Matrix-Free FEM Wins on GPUs (Roofline Reality)

Modern NVIDIA GPUs (Ampere A100, Hopper H100, Blackwell B200, RTX 30/40/50 series) have a high **compute-to-memory-bandwidth ratio**:
- Typical FP64 machine balance on datacenter GPUs (A100/H100): **~5–15 FLOPs/byte** (higher in FP32).
- **Assembled SpMV ($y = Ax$ with CSR)**: Loads matrix values + column indices + `x`, achieving only **~0.15–0.25 FLOPs/byte** → permanently memory-bandwidth bound.
- **Matrix-free operator action ($y = \sum_e G_e^T B^T D_e B G_e x$)**:
  - Reads only global vector `x`, writes `y`, and reads compact mesh/geometric data.
  - With **sum factorization** on higher-order tensor-product elements ($p \ge 2$), arithmetic intensity rises to **~3–15+ FLOPs/byte** while using orders of magnitude less GPU VRAM.
  - Even at low order ($P_1$/$Q_1$), on-the-fly Jacobian recomputation avoids streaming hundreds of megabytes of cached quadrature-point data on large meshes (e.g., beating precomputed $Q$-data approaches on H100 at 2M+ DOFs).

---

## 2. CUDA Memory Hierarchy & Placement in `cufc`

| Memory Space | Scope | Latency | Best Use in `cufc` |
| --- | --- | --- | --- |
| **Registers** | Per-thread | ~1 cycle | Loop indices, active scalar temporaries, $z$-sweep columns in 3D sum factorization, quadrature-point physics ($D$). **Never dynamically indexed arrays.** |
| **Local Memory (`lmem`)** | Per-thread (spill) | L1/L2/HBM (~30–400 cycles) | **Avoid (`0 B` target).** Register spilling destination; flagged automatically via `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`. |
| **Shared Memory (`__shared__`)** | Per-thread-block | ~20–30 cycles (bank-conflict-free) | Cell DOF vectors ($u_e$, $v_e$), 2D padded slabs (`s[m1][m1+1]`), 3D compact `P × P × Q` block-planar slabs (FP64 `+P` multi-cell pad when `P % 4 == 0`), block-staged 1D `qz`-loop basis/derivative tables (eliminating thread-varying `LDC`), and cell coordinates. |
| **Constant Memory (`__constant__`)** | Grid-wide (read-only) | ~1–4 cycles (uniform warp broadcast) | Deduplicated 1D/ND Basix basis & derivative tables (used directly for warp-uniform `ULDC` reads in Stage 1/5 and `qz` loops), quadrature weights, DOF permutation tables. |
| **Read-Only Cache (`const __restrict__`)** | Grid-wide | L1/Tex cache | Strategy-matched `dofmap` (SoA or AoS), input vector `x`, UFL `Constant` buffer. |
| **Global Memory (HBM)** | Grid-wide | ~200–400 cycles | PETSc `VECCUDA` vectors `x`/`y`, mesh coordinates, DOF maps, auxiliary coefficients. |

---

## 3. Preventing Register Spilling (Core Design Goal)

Why register spilling happens in CPU-style FEM kernels (like FFCx) and how `cufc` prevents it:

1. **Occupancy vs. Register Budget**:
   - An SM has 65,536 32-bit registers allocated in 256-register warp granules.
   - To maintain 50% occupancy (1,024 threads/SM), each thread gets **≤ 64 32-bit registers** (32 FP64 `double`s). Crossing a register threshold (e.g., 64 → 68 or 128 → 136) causes a discrete occupancy cliff; exceeding 255 forces spilling to local memory.
2. **Implemented Protections in `cufc`**:
   - **Zero dynamically indexed thread-local arrays**: Indexed element/quadrature staging always lives in `__shared__` memory; register-only `ONE_THREAD_PER_CELL` unrolls all local DOF/coord variables into explicit scalar registers.
   - **Register-budget-aware DAG scheduler & rematerialization** ([register_model.py](../src/cufem/cufc/optimize/register_model.py)): Tracks live scalar ranges across the quadrature-point physics DAG and rematerializes cheap intermediates instead of hoarding them across high-pressure regions.
   - **Explicit `__launch_bounds__(threads_per_block, min_blocks_per_sm)`** emitted on every kernel.
   - **Post-JIT driver introspection** ([introspection.py](../src/cufem/cufc/jit/introspection.py)): Queries `CU_FUNC_ATTRIBUTE_NUM_REGS`, `LOCAL_SIZE_BYTES`, `SHARED_SIZE_BYTES`, and theoretical occupancy immediately after NVRTC compilation and warns (or rejects candidates during auto-tuning) on any spill (`LOCAL_SIZE_BYTES > 0`, noting NVIDIA's fixed 40 B `libdevice` frame for FP64 `sin`/`cos`/`tan`).
   - **Zero-spill specialized kernels**: `BlockJacobiPC` inverts $b \times b$ nodal blocks in `__shared__` memory via Gauss–Jordan (`0 B` spills); `PTransferMat` uses cooperative sum-factorized SoA `P`/`R` kernels on 2D quads and 3D hexes (`0 B` spills); and 3D `block_diagonal` assembly eagerly sinks unique quadrature-point roots into compact `s_out_q` and accumulates on-the-fly into thread-private `s_y` (`0 B` spills across `Q2`/`Q3` `bs=3` & `bs=5`, including `Q3` `bs=3` Neo-Hookean, without hitting CUDA's 64 KB `__constant__` limit).

---

## 4. Implemented Execution Strategies (`ExecutionStrategy`)

No single thread-to-cell mapping is optimal for every cell type, degree, and PDE system. `cufc` implements **five strategies** in [strategy.py](../src/cufem/cufc/optimize/strategy.py), [kernel_simplex.py](../src/cufem/cufc/codegen/kernel_simplex.py), and [kernel_tensor.py](../src/cufem/cufc/codegen/kernel_tensor.py):

| `ExecutionStrategy` | Dofmap Layout | Codegen Module | Target Regime |
| --- | --- | --- | --- |
| **`ONE_THREAD_PER_CELL`** | SoA (`dof * N + cell`) | `kernel_simplex.py` | Low- and moderate-order scalar/vector cells ($P_1\text{–}P_2$ tri, $P_1\text{–}P_3$ scalar tet, $Q_1$ scalar/vector quad): 128 threads/block, **0 shared memory, 0 barriers**, 100% active lanes, coalesced SoA loads. |
| **`WARP_PER_CELL`** | AoS (`cell * n_dofs + dof`) | `kernel_simplex.py` | Sub-warp cooperative (`tpc ∈ {4, 8, 16, 32}`, packed to 128 threads/block): **only 2 `__syncwarp()` barriers total, zero `__syncthreads()`**. Used for high-register simplices where 1-thread/cell would spill (e.g., $P_3$ vector triangles/tets). |
| **`BLOCK_PER_CELL_SIMPLEX`** | AoS | `kernel_simplex.py` | High-order simplices where $\max(n_q, n_{\text{dof}}) > 32$ ($P_4+$ tets). |
| **`BLOCK_3D_SUMFACT`** | AoS | `kernel_tensor.py` | 2D quads ($p \ge 2$, `+1` odd inner pad) and 3D hexes ($p = 1\dots 7$): `(m1, m1, K)` thread blocks with compact `P × P × Q` block-planar natural-thread-order slabs, fused Stage 4 barriers, and block-level `__shared__` 1D tables for `tx`/`ty` reads inside `qz`. |
| **`BLOCK_2D_ZSWEEP_SUMFACT`** | AoS | `kernel_tensor.py` | High-order 3D hexes ($m_1 \ge 4$, $p = 3\dots 7$): 2D `(m1, m1, K)` thread slice sweeping over $z$ in registers — $z$-contractions have zero `__syncthreads()`, dropping 3D cost from $\mathcal{O}(p^6)$ to $\mathcal{O}(p^4)$. |

### Unified Analytical Cost Model vs. Empirical Auto-Tuning
- **Analytical cost model (`select_launch_plan`)**: Scores **`ONE_THREAD_PER_CELL`**, **`WARP_PER_CELL`**, and sum-factorization strategies on a unified throughput metric combining a **saturating SM occupancy curve** (`occ / (occ + 0.125)`), **warp-lane efficiency** ($\eta_{\text{warp}} = \frac{\text{tpc}\cdot\text{cpb}}{\lceil (\text{tpc}\cdot\text{cpb})/32\rceil \cdot 32}$), **explicit multi-batch sweep cost** (`n_batches = ceil(bs / batch_size)` so raising `cpb` avoids `batch_size` collapse cliffs), live-range-aware register estimates with the hardware **255-register spill ceiling**, cooperative AoS/shared-memory overhead (`0.45`), sum-factorization basis FLOP speedup ($(p_1 q_1)/(p_1+q_1)$ in 2D, identity bonus for collocated GLL), and batched `__syncthreads()` barrier weighting (`0.06`, accounting for DG0 omission and component batching). This ensures $P_1\text{–}P_2$/$Q_1$ systems prefer zero-barrier `ONE_THREAD_PER_CELL`, $Q_2+$ systems prefer sum factorization, and `WARP_PER_CELL` is reserved for high-register simplices that would spill in 1-thread/cell.
- **Empirical auto-tuning (`autotune_form`)**: Because optimal choices depend on exact `ptxas` register allocation and GPU microarchitecture (e.g., consumer RTX vs. Hopper H100), `autotune_form()` empirically compiles, spill-filters, and benchmarks all eligible strategies and launch configs directly on the target GPU and caches the measured winner on disk.

---

## 5. Key CUDA Techniques Used in `cufc`

1. **Full Kernel Fusion ($G^T B^T D B G$ in one launch)**: Eliminates global E-vector/Q-vector traffic and intermediate kernel launches.
2. **Hardware `atomicAdd` for CG + Non-Atomic Scatter for DG**: Preserves mesh locality (Hilbert/Morton ordering) without graph-coloring overhead; DG test spaces emit direct stores.
3. **Strategy-Matched Coalesced Dofmaps**: `MeshGPU` lazily uploads SoA dofmaps for `ONE_THREAD_PER_CELL` and AoS dofmaps for cooperative/sum-factorized kernels.
4. **Shared-Memory Layout, `LDC` Staging & 48 KB Guard**: 2D quad kernels pad even inner dimensions by `+1` (`s[m1][m1 + 1]`). 3D hex kernels use a **block-planar natural-thread-order layout** (`tid = local_cell * M*M + ty * M + tx`), compact `P × P × Q` 3D slabs with FP64 multi-cell `+P` padding when `P % 4 == 0` (`slab_slice_3d`, eliminating `STS`/`LDS` bank conflicts and reducing `M=5` FP64 excessive wavefronts), **fused Stage 4 barriers** (`7→4` barriers/`qz` for pure-gradient `fuse_z` and `4→3` for pure-value write-through), and **block-level `__shared__` staging of 1D `B`/`D` tables** (`shared_table_specs_3d`, 0 extra barriers, eliminating thread-varying `LDC` serialization while keeping warp-uniform `qz` reads on `ULDC`; `is_diagonal` kernels retain `M³` slabs and `__constant__` tables to protect `255`-register `block_diagonal` forms). `compute_sumfact_smem` (shared between `strategy.py` and `kernel_tensor.py`) enforces `STATIC_SMEM_LIMIT_BYTES = 49152` (48 KB); 3D high-order `diagonal`/`block_diagonal` forms stage compact `(s_y, s_out_q)` buffers (`compute_3d_diag_smem_scalars`), and forms exceeding 48 KB at `cells_per_block=1` fall back cleanly to direct/cooperative kernels.
5. **DG0 Cell-Constant Fast Path & Batched Sum-Factorization**: Value-only DG0 (`P = 1`, basis `= 1`) coefficients bypass shared-memory staging, 1D constant tables, 3D slabs, and barriers entirely (loaded straight into registers in both tensor-product and cooperative simplex kernels). Multi-component quad/hex fields fuse `coeff_dofmap` loads once per node and batch components across shared-memory scratch slices (without shrinking `cells_per_block`) to slash `__syncthreads()` barriers by ~4× on 4-component systems.
6. **CUDA Streams & Standalone CUDA Graphs**: All launches accept a `cuda.core.Stream` matching PETSc's stream; `CapturedOperatorGraph` ([cuda_graph.py](../src/cufem/runtime/cuda_graph.py)) provides standalone CUDA Graph replay for multi-stage (`dx` + `ds` + BC) operators (not wired into active `cufem.petsc` MPI hot paths).
7. **Non-Affine & Curved Geometry**: Both `kernel_tensor.py` (1D-factorized isoparametric geometry) and `kernel_simplex.py` / `cuda_emitter.py` (unrolled per-qpoint Jacobians) handle arbitrary distorted/curved elements cleanly.
8. **Opt-In Jacobian Linearization Caching (`cache_jacobian_data=True`)**: For nonlinear/variable-coefficient cell `action` operators (e.g., high-order Euler or hyperelasticity Newton–Krylov Jacobians), `cufem.cufc.ir.qdata_split` computes an exact Edmonds–Karp minimum-cardinality vertex cut on the frozen-coefficient sub-DAG (strictly excluding action-dependent and boolean comparison nodes, leaving straight-sided mesh geometry on-the-fly). It emits a lean `qdata_setup` kernel writing only the minimal scalar slots per quadrature point (`CELL_SOA` for `ONE_THREAD_PER_CELL`, `QPOINT_SOA` for cooperative/sum-factorized kernels) and a slim `action` kernel reading those slots via `QDATA_LOAD` — shrinking register pressure and allowing high-order simplices to drop from cooperative sub-warp back to zero-barrier `ONE_THREAD_PER_CELL`.

---

## 6. Python-to-CUDA JIT Stack

`cufem.cufc` uses NVIDIA's official **`cuda.core` + `cuda.bindings`** stack ([nvrtc_backend.py](../src/cufem/cufc/jit/nvrtc_backend.py)):
- Emits zero-dependency CUDA C++ compiled in-process via NVRTC (supports both CUDA 12 via `uv sync --extra cu12 --inexact` and CUDA 13 via `uv sync --extra cu13 --inexact`).
- Caches compiled cubins atomically on disk under `$CUFEM_CACHE_DIR` (default `$XDG_CACHE_HOME/cufem` or `~/.cache/cufem`): SHA-256 keys include NVRTC/CUDA toolkit version, explicit `cache_dir` is honored without memory-cache bypass, `KernelStats` re-inspects when `(block_size, dynamic_shared_bytes)` differs, and corrupt `.cubin` files automatically trigger recompile and atomic overwrite.
- Exposes exact driver attributes (`NUM_REGS`, `LOCAL_SIZE_BYTES`, `SHARED_SIZE_BYTES`, occupancy) immediately after compilation.
