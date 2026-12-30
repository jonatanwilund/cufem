# Contributing to `cufem`

Thank you for your interest in contributing to **`cufem`**. This guide covers the development setup, branching workflow, architectural invariants, and verification checklist.

---

## 1. Development Environment

Use `uv` for local Python tooling (pass `--inexact` with `uv sync` so locally built CUDA-enabled `petsc4py` wheels are preserved):

```bash
uv sync --extra cu12 --inexact   # or --extra cu13 on CUDA 13 systems
```

For a unified DOLFINx + MPI + CUDA-enabled PETSc environment (matching MPI and nanobind ABI), use the portable Spack manifest in [`spack/spack.yaml`](spack/spack.yaml) (see [`docs/dolfinx.md`](docs/dolfinx.md)).

Configure disk caching via `CUFEM_CACHE_DIR` (defaults to `$XDG_CACHE_HOME/cufem` or `~/.cache/cufem`).

---

## 2. Branching & Pull Request Workflow

`cufem` uses **GitHub Flow**:

1. Keep `main` clean and green — do not commit directly to `main`.
2. Create a short-lived, descriptive branch from `main`:
   - `feat/<short-name>`, `fix/<short-name>`, `docs/<short-name>`, `refactor/<short-name>`.
3. Use Conventional Commit prefixes (`feat:`, `fix:`, `docs:`, `refactor:`, `test:`, `chore:`).
4. Open a Pull Request against `main`, complete the PR checklist, and squash- or rebase-merge once checks pass.
5. Tag releases with annotated SemVer tags (e.g., `v0.4.0`) and keep `version` synchronized across `pyproject.toml`, `src/cufem/__init__.py`, `CITATION.cff`, and `uv.lock`.

---

## 3. Core Design Principles

- **Strict acyclic 5-layer DAG**: `cufc` → `runtime` → `profiling` → `petsc` → `dolfinx` (enforced in CI): lower layers must never import from higher layers, `cufc`/`runtime`/`profiling` must never import `petsc4py` or `dolfinx`, and `petsc` must never import `dolfinx`.
- **General-purpose FEM abstractions**: Library additions should work broadly across FEM problems rather than adding problem-specific helpers. Keep the codebase lean without unused shims or aliases.
- **GPU-resident PETSc contract**: Avoid `vec.getArray()` and unintended host–device copies on hot paths; use zero-copy `VECCUDA` handles (`getCUDAHandle("r"|"w"|"rw")`) and read-only `"r"` handles in `TS` inspection callbacks.
- **Register-pressure discipline**: Target `0 B` local-memory spills (`CU_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES == 0`, noting NVIDIA's fixed 40 B `libdevice` stack frame for FP64 `sin`/`cos`/`tan`).
- **Multi-GPU & MPI safety**: Always pass `device_id=mesh.device_id` when compiling kernels and wrap JIT/form compilation with `mpi_compile_guard(comm, ...)`.

---

## 4. Verification Checklist

Run these checks before opening or merging a PR:

```bash
# Lint & format check (run `uv run ruff format ...` to auto-format)
uv run ruff format --check src tests benchmarks examples
uv run ruff check src tests benchmarks examples
uv run mypy src

# CPU-only unit tests (mirrors GitHub Actions CI)
uv run pytest -q --tb=short tests/unit/ -m "not gpu and not petsc and not dolfinx"

# Full GPU / MPI suite (required before merging on CUDA hardware)
uv run pytest -q --tb=short
```

When modifying CUDA codegen (`src/cufem/cufc/codegen/`), runtime GPU memory/launch logic, or PETSc CUDA interop, also run:

```bash
compute-sanitizer --tool memcheck --report-api-errors no --error-exitcode 1 \
  uv run pytest -q <affected-test-file>
```

Update the relevant docs (`README.md`, `docs/`) in the same PR whenever public APIs, supported features, CLI flags, or test suites change.
