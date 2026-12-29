# FFCx Compilation Pipeline: What `cufc` Can Reuse vs. Rewrite

This document analyzes how modern **FFCx** (FEniCS Form Compiler X) compiles UFL variational forms into C kernels, why its CPU-oriented code generation struggles on GPUs, and why **`cufem.cufc`** reuses `ufl` and `basix` directly while implementing its own pure-Python GPU compiler stages (with zero runtime dependency on `ffcx` or `nvcc`).

---

## 1. How Modern FFCx Compiles a UFL Form

FFCx transforms high-level UFL forms into C kernels conforming to the `ufcx.h` ABI via five sequential stages (orchestrated in `ffcx/compiler.py`):

```text
UFL Form
  │
  ▼  1. ffcx.analysis (analyze_ufl_objects)
Analyzed UFLData (compute_form_data, quadrature rules, Basix elements)
  │
  ▼  2. ffcx.ir.representation (compute_ir)
        └─ ffcx.ir.integral (compute_integral_ir)
IntermediateIntegralIR (scalar DAG, Basix tables, argument factorization,
                        dependency status, SumFactorisationPlan)
  │
  ▼  3. ffcx.ir.analysis / optimization
ExpressionGraph (CSE/value numbering, inactive/piecewise/varying tagging,
                 optional Jacobian-product cancellation)
  │
  ▼  4. ffcx.codegeneration (language backend: "C", "numba", or custom module)
        └─ ffcx.codegeneration.C.integrals / integral_generator.py
Target language AST / statements (loops, stack arrays, scalar math)
  │
  ▼  5. ffcx.formatting + JIT (CFFI / C compiler)
ufcx_integral C struct + tabulate_tensor(A, w, c, coords, ...)
```

### Deep Dive into `compute_integral_ir` (`ffcx/ir/integral.py`)
For each `(quadrature_rule, integrand)` pair, latest FFCx performs:
1. **Quadrature weight handling**: Replaces `QuadratureWeight` terminals with `1.0` (`replace_quadratureweight`), folding weights into element tables or quadrature factors.
2. **Scalar graph construction (`build_scalar_graph`)**: Lowers tensor expressions into a scalar Directed Acyclic Graph (DAG) with common subexpression elimination (CSE) via `ffcx/ir/analysis/valuenumbering.py`.
3. **Element table construction (`build_optimized_tables` in `ffcx/ir/elementtables.py`)**:
   - Evaluates basis functions and derivatives at quadrature points using **Basix**.
   - Deduplicates tables within `(table_rtol=1e-6, table_atol=1e-9)`.
   - Clamps near `-1, 0, 1` entries and classifies tables as `"zeros"`, `"ones"`, `"quadrature"`, `"uniform"`, `"piecewise"`, or `"varying"`.
   - For tensor-product cells (quads/hexes) with `sum_factorization=True` (default in latest FFCx), constructs **1D factorized basis tables** per coordinate direction.
   - Generates permuted tables for interior-facet and mixed-dimensional integrals (`needs_facet_permutations`).
4. **Argument factorization (`compute_argument_factorization`)**:
   - Factors test/trial basis evaluations out of the integrand so shared quadrature-point expressions are computed once per quadrature point rather than once per `(i, j)` basis pair.
   - Supports **`part="diagonal"`** (`TensorPart.diagonal`) natively for rank-2 bilinear forms with identical test/trial spaces—turning the output into a rank-1 local diagonal vector!
5. **Sum factorization planning (`SumFactorisationPlan` in `ffcx/ir/sumfactorisation.py`)**:
   - Enabled by default for cell integrals on tensor-product elements/rules (quadrilaterals and hexahedra). **Sum factorization is FFCx's responsibility in the FEniCSx stack** (Basix supplies the 1D tensor-product elements/tables; DOLFINx's core assembler does not perform sum factorization itself).
   - Plans direction-by-direction contractions ($x \to y \to z$) on **argument** blocks (`block_contributions`), dropping bilinear assembly complexity from $\mathcal{O}(p^{3d})$ to $\mathcal{O}(p^{2d+1})$.
   - Preserves element DOF ordering and expects tensor-product DOF ordering via `basix.create_tp_element(...)` (with 1D factors from `get_tensor_product_representation()`).
   - Batches contractions to stay under `sum_factorization_stack_limit` (default: **262,144 bytes = 256 KiB** on the CPU stack).
   - **Critical gap for matrix-free `ufl.action(a, x)`**: Because `ufl.action` turns the trial function into a `Coefficient` `x`, and FFCx's `SumFactorisationPlan` targets **argument** contractions (`B^T` / `B^T ... B`) rather than forward coefficient evaluation inside the scalar graph, `cufc` must explicitly implement GPU sum factorization in **both** directions—forward `Coefficient` interpolation ($B x$) and adjoint `Argument` integration ($B^T$)—to truly achieve $\mathcal{O}(p^{d+1})$ complexity!
6. **Dependency classification (`analyse_dependencies`)**:
   - Tags every DAG node as `"inactive"`, `"piecewise"` (constant across quadrature points on a cell, e.g., affine Jacobian $J^{-1}$), or `"varying"` (depends on quadrature point index).
7. **Pluggable language backends**:
   - FFCx's `language` option accepts `"C"`, `"numba"`, or a **Python module path**, allowing custom code generators to consume `IntermediateIntegralIR` directly.

---

## 2. Why FFCx's Generated Code Underperforms on GPUs

Even if you compile FFCx-generated C code as `__device__` functions (as early GPU assembly prototypes and parts of `cuda-dolfinx` explored), fundamental architectural mismatches arise:

1. **Single-Cell CPU Kernel Abstraction (`tabulate_tensor`)**:
   - FFCx emits a serial function for *one cell at a time* expecting the caller (DOLFINx) to loop over cells on a CPU core.
   - On a GPU, running one thread per cell for high-order or complex forms starves parallelism across quadrature points/DOFs, destroys memory coalescing (each thread gathers scattered cell DOFs independently), and blows past register limits.
2. **Massive Thread-Local Stack Arrays → Local-Memory Register Spilling**:
   - FFCx assumes large L1/L2 CPU caches and a 256 KiB stack (`sum_factorization_stack_limit = 262144`).
   - On an NVIDIA GPU, a thread has at most **255 32-bit registers** (and to maintain ≥50% occupancy, typically only **32–64 registers**, i.e. 16–32 `double`s!). Any thread-private array indexed dynamically or exceeding register capacity spills directly to **local memory (DRAM-backed)**, collapsing performance.
3. **Aggressive Scalar CSE Without Register-Lifetime Awareness**:
   - FFCx's value numbering (`valuenumbering.py`) maximizes flop sharing by caching every reused scalar expression in a temporary variable.
   - On CPUs with out-of-order execution and register renaming + fast L1 stack, this is great. On GPUs, long live ranges dramatically inflate register pressure. Often it is **much faster to recompute** a cheap expression (rematerialization, e.g., affine metrics or simple algebra) than to hold it in registers across a quadrature loop or spill it.
4. **No Cooperation Across Threads (Shared Memory / Warp Shuffles)**:
   - FFCx has no notion of thread blocks, warps, `__shared__` memory, cooperative loads of cell coordinates/DOFs, or parallel reductions across quadrature points.
   - Sum-factorization temporaries on a GPU belong in **shared memory** (cooperatively computed by a warp or thread block), not in per-thread private stack arrays.
5. **Element-Matrix Assembly vs. Fused Matrix-Free Operator Action**:
   - Even for rank-1 forms (`ufl.action`), FFCx separates DOF gather/scatter (handled by DOLFINx's assembler) from local integration (`tabulate_tensor`).
   - High-performance GPU matrix-free engines (libCEED `cuda-gen`, deal.II) **fuse** gather ($G$), basis evaluation ($B$), quadrature-point physics ($D$), test-function integration ($B^T$), and scatter ($G^T$) into a **single CUDA kernel** so intermediate E-vectors and Q-vectors never touch HBM global memory.
6. **Memory Layout Assumptions**:
   - FFCx's `tabulate_tensor` expects packed per-cell contiguous coordinate/coefficient buffers (`w`, `coords`). On GPUs, reading cell data directly from global vectors/coordinate arrays in coalesced **Structure-of-Arrays (SoA)** or cooperative block loads avoids allocating and copying intermediate per-cell staging buffers in global memory.

---

## 3. Lessons from Related GPU Form Compilers

| Project | Approach | Key Takeaway for `cufc` |
| --- | --- | --- |
| **`cuda-dolfinx`** (`bpachev/cuda-dolfinx`) | Extends FEniCSx for GPU assembly (matrices & vectors) into PETSc GPU solvers; compiles/adapts FFCx kernels for CUDA. | Proves clean UFL/DOLFINx/PETSc GPU interoperability, but focuses primarily on *assembled* sparse matrices/vectors rather than register-tuned matrix-free kernels. |
| **Firedrake / TSFC / Loopy** | Lowers UFL → GEM (tensor IR) → Impero → Loopy (loop-nest DSL) → CUDA. | Shows that aggressive loop unrolling and unscheduled local element arrays cause severe GPU **register spilling**; interleaving accumulation and controlling tile sizes/live ranges is essential. |
| **libCEED (`/gpu/cuda/gen`)** | Decomposes matrix-free operator as $G^T B^T D B G$ and JIT-compiles a **single fused CUDA kernel** via NVRTC specialized to $(p, q)$. | Gold-standard execution model for GPU matrix-free FEM: fuse gather + sum-factorized basis + physics + scatter using shared memory + registers. |
| **deal.II GPU Matrix-Free** (Kronbichler & Ljungkvist) | Thread-block-per-cell (or multi-cell-per-block) sum factorization in shared memory + FP64 `atomicAdd` scatter. | Demonstrates near-roofline throughput on GPUs across $p = 1 \dots 8$ without needing mesh coloring on modern NVIDIA GPUs. |

---

## 4. Concrete Split: Reuse vs. Rewrite for `cufc`

### What `cufc` SHOULD Reuse Directly
1. **UFL (`ufl`)**: Full symbolic frontend, `ufl.action`, `ufl.derivative`, `compute_form_data`, `apply_algebra_lowering`, `apply_derivatives`, `apply_function_pullbacks`, `apply_geometry_lowering`, `apply_restrictions`, and degree estimation.
2. **Basix (`basix`)**: Reference finite element definitions, quadrature rules (especially **GLL / Gauss–Legendre tensor-product rules**), tensor-product elements (`basix.create_tp_element`) and their 1D factor representations (`get_tensor_product_representation()`), 1D/ND basis tabulations, and entity/facet DOF permutations. *(Note: if a user passes a standard non-TP Basix element on a quad/hex, `cufc` should map its DOF permutation to lexicographic tensor-product ordering during gather/scatter so sum factorization still applies seamlessly.)*
3. **Conceptual FFCx IR ideas adopted (re-implemented in pure Python, zero `ffcx` runtime dependency)**:
   - Form metadata, quadrature rule selection, and element extraction via `ufl` + `basix` directly (`cufem.cufc.frontend`).
   - Basix table tabulation, zero/one clamping, and 1D tensor-product basis extraction (`extract_tp_1d_factors` in `basix_tables.py`).
   - Scalar expression graph with CSE (`graph.py`), exact rank-1 diagonal / $b \times b$ block-diagonal extraction (`diagonal.py`), and `piecewise` vs. `varying` classification.

### What `cufc` MUST Rewrite from Scratch
1. **GPU-Oriented Intermediate Representation (GPU-IR)**:
   - Explicitly separates the **five fused stages**: Gather ($G$) → Evaluation ($B$) → Quadrature-point Physics ($D$) → Integration ($B^T$) → Scatter ($G^T$).
   - Explicitly annotates **memory spaces** (`register`, `shared`, `constant`, `global`) and **parallel axes** (`cell`, `quad_point` / `(qx, qy, qz)`, `dof` / `(ix, iy, iz)`, `component`).
2. **Register-Pressure-Aware Graph Scheduler**:
   - Replaces FFCx's greedy CPU CSE with a **register-budget-aware scheduler** (Sethi–Ullman / live-range minimizing topological sort + selective **rematerialization** of cheap piecewise/varying terms when register estimates exceed target limits).
3. **GPU Sum-Factorization & Simplex Code Generators**:
   - **Tensor-product cells (quad/hex)**: Cooperative thread-block / multi-cell-per-block sum factorization staged in `__shared__` memory (3D thread blocks or 2D thread blocks sweeping over the $z$-direction in registers) for **both** forward `Coefficient` evaluation ($B x$) and backward `Argument` integration ($B^T$), using Basix's 1D $q \times (p+1)$ tables.
   - **Simplex cells (tri/tet)**: Dedicated low-order (1 thread/cell or warp-cooperative) and higher-order (thread-block/warp quadrature-parallel) kernels with shared-memory basis tables.
4. **Fused Gather/Scatter & Boundary Condition Lowering**:
   - Directly emits global-to-local coalesced reads, entity permutation handling, Dirichlet DOF masking, and `atomicAdd` (or colored non-atomic) global scatter inside the CUDA kernel—eliminating the `ufcx_integral` single-cell wrapper overhead.
5. **CUDA Backend, NVRTC JIT, & Built-in Profiler/Auto-Tuner**:
   - Emits clean CUDA C++ with `__launch_bounds__`, `#pragma unroll`, `__restrict__`, `__ldg`, and `__constant__` tables.
   - Compiles in-process via `cuda.core` / `NVRTC` (no `nvcc` required at runtime), inspects `CU_FUNC_ATTRIBUTE_NUM_REGS` and `CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES` immediately after compilation, caches cubins atomically under `$CUFEM_CACHE_DIR`, and auto-tunes kernel parameters per GPU architecture.

---

## 5. Why Not Just Write an FFCx `language="cufc"` Plugin?

FFCx's pluggable `language` hook (`options={"language": "..."}`) is useful for generating alternative **single-cell** languages (like Numba), because FFCx's driver still assumes the `ufcx.h` ABI (`tabulate_tensor` called per cell from C/C++).

For `cufem.cufc`, **building a standalone pure-Python package on top of `ufl`, `basix`, and `cuda.core` (NVRTC)** is much cleaner than forcing a GPU-fused matrix-free kernel through `ufcx_integral`:
- `cufc` needs control over the **entire fused kernel signature** (global PETSc `VECCUDA` pointers, DOF maps, mesh coordinates, coefficient arrays, cell lists, BC masks, stream).
- `cufc` needs to transform bilinear forms $a(u, v)$ automatically into:
  1. Matrix-free action kernel (`ufl.action(a, x)`),
  2. Diagonal kernel (`part="diagonal"`),
  3. Transpose action kernel (`ufl.action(ufl.adjoint(a), x)`),
  and bind them all to a PETSc `MatShell`.
- Keeping `cufc` independent of `ufcx.h` avoids fighting CPU-centric assumptions (like 256 KiB stack budgets and per-cell packed staging buffers) while still staying 100% compatible with DOLFINx meshes, `FunctionSpace`s, and `petsc4py` vectors.
