"""Structured solve telemetry and convergence exceptions for PETSc solvers."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class SolveResult:
    """Lightweight per-solve outcome and telemetry snapshot."""

    converged: bool
    reason: int
    iterations: int
    solve_time: float
    compile_time: float = 0.0
    residual_norm: float | None = None
    linear_iterations: int | None = None
    nonlinear_iterations: int | None = None
    final_time: float | None = None
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    dry_run: bool = False

    def raise_for_status(self) -> None:
        """Raise :class:`ConvergenceError` if the solver did not converge."""
        if not self.converged:
            raise ConvergenceError(self)


class ConvergenceError(RuntimeError):
    """Raised when a PETSc KSP/SNES/TS solve terminates with ``reason <= 0``."""

    def __init__(self, result: SolveResult, message: str | None = None) -> None:
        self.result: SolveResult = result
        if message is None:
            parts = [
                f"Solve did not converge (reason={result.reason}, iterations={result.iterations}"
            ]
            if result.residual_norm is not None:
                parts.append(f", residual_norm={result.residual_norm:.3e}")
            parts.append(").")
            message = "".join(parts)
        super().__init__(message)
