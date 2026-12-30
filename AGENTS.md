# AGENTS.md — Guidelines for AI Agents Working on `cufem`

This repository contains **`cufem`** (CUDA Finite Element Method), a GPU-resident, matrix-free finite element library powered by its internal CUDA Form Compiler (**`cufem.cufc`**).

> **Mission & Non-Goals (see `README.md`):** Match or exceed frontier matrix-free GPU FEM throughput and multi-GPU scalability with a Python-native, UFL-driven API using DOLFINx (`0.12+`) as the optional frontend. Stay pure Python + NVRTC by default, and keep out of scope: GPU mesh generation/I/O, hanging-node AMR/constraint graphs, and general high-order GPU sparse matrix assembly.

---

## 1. Architecture & Codebase Invariants

- **Strict acyclic layering**:
  ```text
  cufem.cufc (pure UFL -> CUDA compiler: frontend, ir, optimize, codegen, jit)
     ▲
  cufem.runtime (MeshGPU, MatrixFreeOperator, BoundOperator, CapturedOperatorGraph)
     ▲
  cufem.profiling (telemetry, nvtx, autotune)
     ▲
  cufem.petsc (MatShell, BlockMatShell, SNESProblem, BlockSNESProblem, TSProblem, BlockJacobiPC, PMultigrid)
     ▲
  cufem.dolfinx (optional adapter layer)
  ```
  - **Strict 5-layer DAG** (enforced in CI): lower layers must never import from higher layers, `cufc`/`runtime`/`profiling` must never import `petsc4py` or `dolfinx`, and `petsc` must never import `dolfinx`.
- **Keep the codebase lean**: Do not add legacy aliases, compatibility shims, or unused fallback paths unless explicitly requested. Keep library additions general-purpose FEM abstractions rather than problem-specific helpers.
- **Reuse shared `petsc/` helpers**: Put shared solver-wrapper glue in internal `petsc/` helpers (`_constants.py`, `_bc.py`, `_halo.py`) and reuse `BoundOperator` (`cufem.runtime`) rather than duplicating it across `MatShell`/`SNESProblem`/`TSProblem`/`BlockSNESProblem`.
- **Thin `dolfinx/` boundary**: Keep `cufem.dolfinx` as thin translation glue; setup-time CPU assembly (e.g., `assemble_coarse_matrix`) is allowed only outside `KSP`/`SNES`/`TS` hot paths.
- **Standalone `examples/`**: Keep `examples/*.py` self-contained single-file scripts — do not extract `examples/_common.py` or move CLI/comparison harness code into `src/cufem/`.
- **GPU-resident contract**:
  - Never call `vec.getArray()` or trigger hidden host–device copies on PETSc `KSP`/`SNES`/`TS` hot paths; use zero-copy `VECCUDA` handles (`getCUDAHandle("r"|"w"|"rw")`) and align kernel launches with PETSc's active CUDA stream.
  - Inside PETSc `TS` callbacks (e.g., `post_step`), always use read-only `"r"` handles for inspection so `TSBDF` does not see spurious vector-state increments and restart its history.
- **Register-pressure discipline**:
  - Target `0 B` local-memory register spills (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`, noting NVIDIA's fixed 40 B `libdevice` stack frame for FP64 `sin`/`cos`/`tan`).
  - Measure-first GPU tuning: A/B benchmark CUDA micro-optimizations on GPU and revert regressions or noise; keep `warn_on_spills=True` enabled.
- **Multi-GPU & MPI safety**:
  - Always pass `device_id=mesh.device_id` to `compile_form` / `compile_cuda_kernel` so non-zero MPI ranks under shared `CUDA_VISIBLE_DEVICES` do not switch their active context back to GPU 0.
  - Wrap JIT/form compilation with `mpi_compile_guard(comm, ...)` under MPI to prevent N-rank cold-cache storms and deadlocks.

---

## 2. Environment & `uv` Workflow

- Run Python tools through `uv run ...` (it uses inexact syncing by default, so locally installed `petsc4py` is preserved).
- **Pass `--inexact` when running `uv sync`**: unlike `uv run`, `uv sync` defaults to `--exact` and will uninstall the locally built CUDA-enabled `petsc4py` wheel from `.venv`. Always use:
  ```bash
  uv sync --extra cu12 --inexact   # or --extra cu13 on CUDA 13 systems
  ```
- Disk cache path is configured via `CUFEM_CACHE_DIR` (defaults to `$XDG_CACHE_HOME/cufem` or `~/.cache/cufem`).
- For unified DOLFINx + CUDA-enabled PETSc environments (same MPI & nanobind ABI), prefer Spack via `spack/spack.yaml` (see `docs/dolfinx.md`).

---

## 3. Verification Checklist (Required Before Committing)

1. **Lint & format**:
   ```bash
   uv run ruff format --check src tests benchmarks examples
   uv run ruff check src tests benchmarks examples
   ```
   - Run `uv run ruff format src tests benchmarks examples` to auto-format.
2. **Static type checking** (`disallow_untyped_defs = true`):
   ```bash
   uv run mypy src
   ```
3. **Automated tests**:
   ```bash
   uv run pytest -q
   ```
   - Use `uv run pytest -q --tb=short -m "not problem"` (or targeted test files) for fast inner-loop iteration; always run the full suite (including `tests/problems/`) before committing.
   - Add targeted unit and GPU correctness tests for every new feature or bug fix.
   - MPI changes require ghost-cell (`GhostMode.shared_facet`) and degenerate-rank (0 BC / 0 cell) tests; caching/optimization paths require numerical parity assertions rather than smoke-only checks.
4. **GPU memory & race safety** (required whenever editing CUDA codegen in `src/cufem/cufc/codegen/`, runtime GPU memory/launch logic, or PETSc CUDA interop):
   ```bash
   compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1 \
     uv run pytest -q <affected-test-file>
   ```
   - Also run `--tool racecheck` when modifying `__shared__` memory layouts, barriers, or block reductions.
   - Keep `--report-api-errors no` so benign UCX/MPI startup probes do not cause false positives.
5. **Documentation sync**: Update affected `docs/*.md` / `README.md` files (including test counts) in the same change before committing — see Section 4.

---

## 4. Documentation Updates

Whenever code changes alter public APIs, CLI flags, supported UFL/FEM features, kernel strategies, package layout, or test suites, update the relevant documentation in the same change before committing:

- `README.md` — key features, installation, quickstart snippets, example commands.
- `docs/architecture.md` — pipeline stages, package tree, architectural decisions, implementation status & test counts.
- `docs/petsc_matshell.md` — PETSc wrappers, BC handling, preconditioners, `TS`/`SNES` usage.
- `docs/dolfinx.md` — DOLFINx adapter builders, `CompiledVector`/`CompiledScalar`, MPI notes.
- `docs/testing_and_profiling.md` — test suites, telemetry, auto-tuner behavior.
- `docs/cuda.md`, `docs/ufl.md`, `docs/profiling.md` — when kernel strategies, UFL lowering, or profiling workflows change.

---

## 5. Versioning & Git Hygiene

- **Bump package version where applicable**: Before committing user-facing features, breaking API/structural changes, or bug fixes, update `version` in `pyproject.toml`, `src/cufem/__init__.py`, and `CITATION.cff` following SemVer (`0.minor.0` for new features or breaking changes while `0.x`, `0.minor.patch` for fixes/tweaks) and refresh `uv.lock` (`uv sync --extra cu12 --inexact` or `uv lock`) so the lockfile stays consistent. Skip bumping for purely internal doc/chore edits unless releasing.
- **Use `git mv`** when relocating files so git preserves rename history.
- **Respect `.gitignore`**: Never force-add (`git add -f`) or commit ignored local scratch/experiment files.
