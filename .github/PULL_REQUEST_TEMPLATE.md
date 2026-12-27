## Summary

<!-- Describe what this PR changes and why. -->

## Verification

- [ ] `uv run ruff check src tests benchmarks examples`
- [ ] `uv run mypy src`
- [ ] CPU unit tests (`uv run pytest -q --tb=short tests/unit/ -m "not gpu and not petsc and not dolfinx"`)
- [ ] GPU / MPI `pytest` (+ `compute-sanitizer` when touching CUDA codegen, runtime GPU memory/launch logic, or PETSc CUDA interop) — paste summary below if applicable
- [ ] Relevant documentation updated (`README.md`, `docs/`)

<!-- GPU / MPI / sanitizer verification notes (optional) -->

## Related Issues

<!-- e.g., Closes #12 -->
