# External CUDA & PETSc CLI Debugging and Profiling Guide

This guide covers **external NVIDIA and PETSc CLI workflows** (`compute-sanitizer`, `cuobjdump`/`nvdisasm`, `CUDA_LAUNCH_BLOCKING`, `-log_view`, `nsys`, and `ncu`) tailored to `cufem`'s pure-Python NVRTC kernels and PETSc `VECCUDA` solvers.

*(For the automated test suite, built-in Python telemetry `inspect_kernel()` / `benchmark_operator()`, CEED benchmarks, and `autotune_form()`, see [testing_and_profiling.md](./testing_and_profiling.md). For PETSc zero-copy `VECCUDA` interop, see [petsc_matshell.md](./petsc_matshell.md).)*

---

## 1. NVRTC Compilation Options & Inspecting Cached CUBINs

`cufem` compiles CUDA C++ kernels in-process via `cuda.core` / NVRTC (no `nvcc` required) and stores content-addressed `.cubin` files under `$CUFEM_CACHE_DIR/sm_<arch>/` (default `$XDG_CACHE_HOME/cufem` or `~/.cache/cufem`).

- `CompileOptions(lineinfo=True)` (default) embeds line mapping for `nsys`, `ncu`, and `compute-sanitizer` with negligible runtime overhead.
- Never benchmark with `CompileOptions(debug=True)` (disables device optimizations).
- Pass `compile_options=CompileOptions(warn_on_spills=True)` (default) so `inspect_kernel()` prints register counts and flags any `LOCAL_SIZE_BYTES > 0`.

To inspect SASS instructions (e.g., `LDL`/`STL` spill instructions or load widths) of any compiled kernel cached in `$CUFEM_CACHE_DIR`:

```bash
cuobjdump --dump-sass "$CUFEM_CACHE_DIR"/sm_90/cufc_action_hexahedron_p3_*.cubin > sass.txt
# or annotated disassembly:
nvdisasm -c "$CUFEM_CACHE_DIR"/sm_90/cufc_block_diagonal_hexahedron_p3_*.cubin
```

---

## 2. Correctness, Memory & Race Safety (`compute-sanitizer`)

Run `compute-sanitizer` whenever editing CUDA codegen (`src/cufem/cufc/codegen/`), runtime GPU buffers/launches, or PETSc CUDA interop. Always pass `--report-api-errors no` so benign UCX/MPI startup probes do not cause false positives:

```bash
# Out-of-bounds and misaligned global/shared/local accesses
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1 \
  uv run pytest -q tests/correctness/test_sum_factorization.py

# Shared-memory data races (required when changing __shared__ layouts or barriers)
compute-sanitizer --tool racecheck --report-api-errors no --error-exitcode 1 \
  uv run pytest -q tests/correctness/test_step9_mpi_pmg_graphs.py -k "p_transfer and not empty_cell_rank"

# Uninitialized global memory or invalid barrier synchronization
compute-sanitizer --tool initcheck --report-api-errors no --error-exitcode 1 \
  uv run pytest -q <affected-test-file>
compute-sanitizer --tool synccheck --report-api-errors no --error-exitcode 1 \
  uv run pytest -q <affected-test-file>
```

Under MPI, run `compute-sanitizer` per rank (and optionally log separately):

```bash
mpirun -n 2 compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1 \
  --log-file sanitizer.%q{OMPI_COMM_WORLD_RANK}.log python3 my_mpi_script.py
```

*(For MPICH/Slurm, substitute `%q{PMI_RANK}` or `%q{SLURM_PROCID}`.)*

To pinpoint asynchronous kernel launch failures, force synchronous execution:

```bash
CUDA_LAUNCH_BLOCKING=1 uv run pytest -q <failing-test-file>
```

---

## 3. PETSc `-log_view` & Zero-Copy Verification

`MatShell`, `SNESProblem`, and `TSProblem` log exact analytical GPU FLOPs to PETSc (`PetscLogGpuFlops`). Call `petsc4py.init(["-log_view"])` **before** importing `dolfinx` or `PETSc` (or pass `-log_view` on the command line for scripts that initialize PETSc from `sys.argv`):

- **`-log_view`**: Prints call counts, wall times, flop rates, and **GPU↔CPU transfer counts/bytes** (`CpuToGpu`, `GpuToCpu`). Confirm both stay `0` on `KSP`/`SNES`/`TS` hot paths.
- **`-log_view_gpu_time`**: Enables GPU-side event timings inside `-log_view`. Because it inserts stream events and synchronizes, use it only for per-stage attribution — disable it for wall-clock benchmarks and `ncu`.

---

## 4. Timeline Profiling: NVIDIA Nsight Systems (`nsys`)

PETSc automatically emits NVTX ranges (`KSPSolve`, `MatMult`, `PCApply`, `VecDot`, etc.) when run under `nsys profile`:

```bash
nsys profile \
  --trace=cuda,nvtx,mpi,osrt \
  --stats=true \
  -o cufem_timeline \
  mpirun -n 2 python examples/linear_elasticity.py --n 16 --degree 2 --pc pmg
```

*(Add custom Python sub-ranges via `cufem.nvtx_range("name")`.)*

In `nsys-ui`, check for:
- Unexpected H2D/D2H `cudaMemcpy` calls inside solver loops.
- GPU idle gaps from Python callback overhead or synchronous barriers.
- MPI stalls (`MPI_Allreduce`, `VecScatter`) dominating multi-GPU strong scaling.

---

## 5. Kernel-Level Profiling: NVIDIA Nsight Compute (`ncu`)

Filter by `cufc_` kernel name and skip warmup launches to keep collection fast:

```bash
ncu --set full \
  -k "regex:cufc_action_" \
  --launch-skip 2 \
  --launch-count 5 \
  -o cufem_ncu \
  python examples/linear_elasticity.py --n 16 --degree 3 --pc pmg
```

Key sections in `ncu-ui` (or `--print-summary per-kernel`):
- **GPU Speed of Light & Roofline**: DRAM vs. L1/L2 vs. compute bottlenecks.
- **Memory Workload Analysis**: Coalescing, shared-memory bank conflicts, and local-memory traffic (spills).
- **Launch Statistics & Occupancy**: Registers/thread, shared memory/block, theoretical vs. achieved occupancy.
- **Warp State Statistics**: Dominant stalls (*Long Scoreboard*, *Barrier*, *LG Throttle*, *Short Scoreboard*).
- **Source / SASS View** (requires `lineinfo=True`): Exact lines responsible for stalls or register pressure.

---

## 6. Practical Workflow Checklist

1. **Validate correctness & safety**: Run `compute-sanitizer` (`memcheck` + `racecheck` when touching shared memory/barriers) with `--report-api-errors no --error-exitcode 1`.
2. **Verify zero unintended copies**: Confirm `CpuToGpu == 0` and `GpuToCpu == 0` in `-log_view`.
3. **Check timeline bottlenecks**: Run `nsys profile` to separate kernel time, Python overhead, and MPI halo/collective stalls.
4. **Tune the kernel**: Inspect `prob.kernel_stats()` / `prob.result` (`SolveResult`) / `nvdisasm` / `ncu --set full` and keep `CompileOptions(warn_on_spills=True)` enabled.
5. **Re-benchmark cleanly**: Measure final wall time without `debug=True`, `CUDA_LAUNCH_BLOCKING`, or `-log_view_gpu_time`.
