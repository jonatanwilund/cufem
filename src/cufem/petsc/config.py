"""Typed solver, preconditioner, and nullspace configs with fail-fast validation."""

from __future__ import annotations

import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from cufem.petsc.vec_interop import _import_petsc

SPARSE_ONLY_PCS: frozenset[str] = frozenset(
    {
        "lu",
        "ilu",
        "cholesky",
        "icc",
        "gamg",
        "hypre",
        "sor",
        "asm",
        "gasm",
        "bjacobi",
        "pbjacobi",
    }
)
NONSYMMETRIC_KRYLOV_SMOOTHERS: frozenset[str] = frozenset(
    {"gmres", "fgmres", "bcgs", "ibcgs", "bicg", "tfqmr", "cgs"}
)

_UNSET: Any = object()


@dataclass(frozen=True, slots=True)
class Nullspace:
    """Declarative PETSc nullspace or near-nullspace specification."""

    vectors: tuple[Any, ...] = ()
    constant: bool = False
    constant_blocks: tuple[bool, ...] | None = None
    mode: Literal["rigid_body", "constant"] | None = None
    transpose: bool = False


@dataclass(frozen=True, slots=True)
class BlockJacobi:
    """GPU-resident nodal ``b x b`` Point-Block Jacobi preconditioner config."""


@dataclass(frozen=True, slots=True)
class Smoother:
    """Level smoother configuration for :class:`PMG`."""

    method: str = "chebyshev"
    pc: str | BlockJacobi = "jacobi"
    steps: int = 2
    petsc_options: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Krylov:
    """PETSc ``KSP`` Krylov solver configuration."""

    method: str = "cg"
    rtol: float | None = None
    atol: float | None = None
    divtol: float | None = None
    max_it: int | None = None
    pc: PCConfig | str | None = None
    petsc_options: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class PMG:
    """GPU-resident ``p``-multigrid (PETSc ``PCMG``) configuration."""

    degrees: Literal["auto"] | Sequence[int] = "auto"
    smoother: str | Smoother = "chebyshev"
    coarse: str | Krylov = "gamg"
    coarse_mat_type: str = "aijcusparse"
    coarse_near_nullspace: Literal["rigid_body", "constant"] | Nullspace | Sequence[Any] | None = (
        None
    )
    cycle: Literal["v", "w"] = "v"
    mg_type: Literal["multiplicative", "additive", "full", "kaskade"] = "multiplicative"
    levels: Sequence[tuple[Any, Any]] | None = None
    bcs: Sequence[Sequence[Any] | None] | None = None
    coarse_mat: Any | None = None
    petsc_options: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class FieldSplit:
    """PETSc ``PCFIELDSPLIT`` block-preconditioner configuration."""

    kind: Literal["additive", "multiplicative", "symmetric_multiplicative", "schur"] = "additive"
    blocks: Sequence[str | PCConfig | Krylov] | Mapping[str, str | PCConfig | Krylov] = ()
    schur_fact_type: Literal["diag", "lower", "upper", "full"] | None = None
    petsc_options: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class Newton:
    """PETSc ``SNES`` nonlinear solver configuration."""

    method: str = "newtonls"
    line_search: str | None = None
    rtol: float | None = None
    atol: float | None = None
    stol: float | None = None
    max_it: int | None = None
    eisenstat_walker: bool | None = None
    petsc_options: Mapping[str, Any] | None = None


@dataclass(frozen=True, slots=True)
class TimeMethod:
    """PETSc ``TS`` time-integration configuration."""

    method: str = "bdf"
    order: int | None = None
    adapt: str = "none"
    petsc_options: Mapping[str, Any] | None = None


def BDF(  # noqa: N802
    order: int = 2,
    *,
    adapt: str = "none",
    petsc_options: Mapping[str, Any] | None = None,
) -> TimeMethod:
    """Convenience constructor for PETSc ``TSBDF`` time integration."""
    if not (1 <= order <= 6):
        raise ValueError(f"BDF order must be in [1, 6], got {order}.")
    return TimeMethod(method="bdf", order=order, adapt=adapt, petsc_options=petsc_options)


PCConfig = BlockJacobi | PMG | FieldSplit
NullspaceSpec = Literal["constant", "rigid_body"] | Nullspace | Sequence[Any]


def normalize_nullspace(spec: NullspaceSpec | None) -> Nullspace | None:
    """Normalize a string shorthand, sequence, or :class:`Nullspace` into ``Nullspace | None``."""
    if spec is None:
        return None
    if isinstance(spec, Nullspace):
        return spec
    if isinstance(spec, str):
        key = spec.lower()
        if key == "constant":
            return Nullspace(constant=True, mode="constant")
        if key == "rigid_body":
            return Nullspace(mode="rigid_body")
        raise ValueError(
            f"Unknown nullspace mode {spec!r}; expected 'constant', 'rigid_body', "
            "a sequence of Functions/Vecs, or Nullspace(...)."
        )
    if isinstance(spec, Sequence) and not isinstance(spec, (bytes, bytearray)):
        return Nullspace(vectors=tuple(spec))
    raise TypeError(
        f"Unsupported nullspace spec type {type(spec).__name__}; expected None, "
        "'constant', 'rigid_body', Nullspace, or a sequence of Functions/Vecs."
    )


def normalize_smoother(spec: str | Smoother) -> Smoother:
    """Normalize a smoother shorthand string or :class:`Smoother` config."""
    if isinstance(spec, Smoother):
        if spec.steps < 1:
            raise ValueError(f"Smoother steps must be >= 1, got {spec.steps}.")
        return spec
    if not isinstance(spec, str):
        raise TypeError(f"Expected smoother str or Smoother, got {type(spec).__name__}.")
    low = spec.lower()
    if low == "block_jacobi":
        return Smoother(method="chebyshev", pc=BlockJacobi())
    if low == "jacobi":
        return Smoother(method="chebyshev", pc="jacobi")
    return Smoother(method=low)


def normalize_pmg_coarse(
    spec: str | Krylov,
) -> tuple[str, str, float | None, int | None, Mapping[str, Any] | None, bool]:
    """Return ``(ksp_type, pc_type, rtol, max_it, petsc_options, needs_assembled_matrix)``."""
    if isinstance(spec, str):
        pc_type = spec.lower()
        needs_mat = pc_type in SPARSE_ONLY_PCS
        ksp_type = "preonly" if pc_type in ("gamg", "hypre", "lu", "cholesky") else "cg"
        return ksp_type, pc_type, None, None, None, needs_mat
    if isinstance(spec, Krylov):
        if isinstance(spec.pc, str):
            pc_type = spec.pc.lower()
        elif isinstance(spec.pc, BlockJacobi):
            pc_type = "block_jacobi"
        elif spec.pc is None:
            pc_type = "none"
        else:
            raise ValueError(
                f"Unsupported PMG coarse PC config {spec.pc!r}; expected str, BlockJacobi, or None."
            )
        needs_mat = pc_type in SPARSE_ONLY_PCS
        return spec.method.lower(), pc_type, spec.rtol, spec.max_it, spec.petsc_options, needs_mat
    raise TypeError(f"Expected PMG coarse str or Krylov, got {type(spec).__name__}.")


def normalize_newton(spec: str | Newton) -> Newton:
    """Normalize a nonlinear solver shorthand string or :class:`Newton` config."""
    if isinstance(spec, Newton):
        return spec
    if not isinstance(spec, str):
        raise TypeError(f"Expected Newton or str, got {type(spec).__name__}.")
    return Newton(method=spec.lower())


def resolve_newton(
    solver: str | Newton,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    max_it: int | None = None,
) -> Newton:
    """Merge top-level Newton kwargs with a :class:`Newton` config, rejecting duplicates."""
    if isinstance(solver, str):
        return Newton(method=solver.lower(), rtol=rtol, atol=atol, max_it=max_it)
    if not isinstance(solver, Newton):
        raise TypeError(f"Expected Newton or str, got {type(solver).__name__}.")
    if rtol is not None and solver.rtol is not None:
        raise ValueError(
            "Specify `rtol` either inside Newton(...) or as a top-level kwarg, not both."
        )
    if atol is not None and solver.atol is not None:
        raise ValueError(
            "Specify `atol` either inside Newton(...) or as a top-level kwarg, not both."
        )
    if max_it is not None and solver.max_it is not None:
        raise ValueError(
            "Specify `max_it` either inside Newton(...) or as a top-level kwarg, not both."
        )
    return Newton(
        method=solver.method.lower(),
        line_search=solver.line_search,
        rtol=solver.rtol if solver.rtol is not None else rtol,
        atol=solver.atol if solver.atol is not None else atol,
        stol=solver.stol,
        max_it=solver.max_it if solver.max_it is not None else max_it,
        eisenstat_walker=solver.eisenstat_walker,
        petsc_options=solver.petsc_options,
    )


def normalize_time_method(spec: str | TimeMethod) -> TimeMethod:
    """Normalize a time-stepping shorthand (e.g. ``'bdf2'``, ``'beuler'``) to ``TimeMethod``."""
    if isinstance(spec, TimeMethod):
        if spec.method.lower() == "bdf" and spec.order is not None and not (1 <= spec.order <= 6):
            raise ValueError(f"BDF order must be in [1, 6], got {spec.order}.")
        return spec
    if not isinstance(spec, str):
        raise TypeError(f"Expected TimeMethod or str, got {type(spec).__name__}.")
    low = spec.lower()
    if low == "bdf":
        return BDF(2)
    if low.startswith("bdf") and low[3:].isdigit():
        return BDF(int(low[3:]))
    return TimeMethod(method=low)


def resolve_krylov_and_pc(
    solver: str | Krylov,
    pc: Any = _UNSET,
    *,
    rtol: float | None = None,
    atol: float | None = None,
    max_it: int | None = None,
    default_pc: PCConfig | str | None = "jacobi",
) -> tuple[Krylov, PCConfig | str | None]:
    """Merge top-level Krylov/PC kwargs with a :class:`Krylov` config, rejecting duplicates."""
    if isinstance(solver, str):
        effective_pc: PCConfig | str | None = default_pc if pc is _UNSET else pc
        return (
            Krylov(method=solver.lower(), rtol=rtol, atol=atol, max_it=max_it, pc=effective_pc),
            effective_pc,
        )
    if not isinstance(solver, Krylov):
        raise TypeError(f"Expected Krylov or str, got {type(solver).__name__}.")

    if rtol is not None and solver.rtol is not None:
        raise ValueError(
            "Specify `rtol` either inside Krylov(...) or as a top-level kwarg, not both."
        )
    if atol is not None and solver.atol is not None:
        raise ValueError(
            "Specify `atol` either inside Krylov(...) or as a top-level kwarg, not both."
        )
    if max_it is not None and solver.max_it is not None:
        raise ValueError(
            "Specify `max_it` either inside Krylov(...) or as a top-level kwarg, not both."
        )
    if pc is not _UNSET and solver.pc is not None:
        raise ValueError(
            "Specify `pc` either inside Krylov(...) or as a top-level kwarg, not both."
        )

    if pc is not _UNSET:
        resolved_pc: PCConfig | str | None = pc
    elif solver.pc is not None:
        resolved_pc = solver.pc
    else:
        resolved_pc = default_pc

    resolved = Krylov(
        method=solver.method.lower(),
        rtol=solver.rtol if solver.rtol is not None else rtol,
        atol=solver.atol if solver.atol is not None else atol,
        divtol=solver.divtol,
        max_it=solver.max_it if solver.max_it is not None else max_it,
        pc=resolved_pc,
        petsc_options=solver.petsc_options,
    )
    return resolved, resolved_pc


def _check_sparse_only_pc(pc_name: str, *, context: str) -> None:
    low = pc_name.lower()
    if low in SPARSE_ONLY_PCS:
        raise ValueError(
            f"PETSc PC {pc_name!r} requires an assembled sparse matrix and cannot be applied "
            f"directly to a matrix-free MATPYTHON operator ({context}). "
            "Use 'jacobi', 'block_jacobi', PMG(...), or 'none'/'python' instead."
        )


def validate_solver_pc_compatibility(
    krylov: Krylov,
    pc: PCConfig | str | None,
    *,
    is_matrix_free: bool = True,
    petsc_options: Mapping[str, Any] | None = None,
) -> None:
    """Validate Krylov/PC compatibility, failing fast on provably broken configs."""
    ksp_low = krylov.method.lower()

    # Check raw petsc_options pc_type override if matrix-free and not wrapped in PMG/FieldSplit
    if is_matrix_free and petsc_options and "pc_type" in petsc_options:
        raw_pc = str(petsc_options["pc_type"]).lower()
        if raw_pc not in ("mg", "fieldsplit", "none", "python", "jacobi", "shell"):
            _check_sparse_only_pc(raw_pc, context="petsc_options['pc_type']")

    if pc is None:
        return

    if isinstance(pc, str):
        low = pc.lower()
        if low in ("none", "python", "jacobi", "block_jacobi"):
            return
        if is_matrix_free:
            _check_sparse_only_pc(low, context="pc")
        return

    if isinstance(pc, BlockJacobi):
        return

    if isinstance(pc, PMG):
        if pc.cycle.lower() not in ("v", "w"):
            raise ValueError(f"Unsupported PMG cycle={pc.cycle!r}; expected 'v' or 'w'.")
        if pc.mg_type.lower() not in ("multiplicative", "additive", "full", "kaskade"):
            raise ValueError(
                f"Unsupported PMG mg_type={pc.mg_type!r}; expected "
                "'multiplicative', 'additive', 'full', or 'kaskade'."
            )
        sm = normalize_smoother(pc.smoother)
        sm_low = sm.method.lower()
        if ksp_low == "cg" and sm_low in NONSYMMETRIC_KRYLOV_SMOOTHERS:
            raise ValueError(
                f"Non-symmetric PMG smoother {sm.method!r} is incompatible with CG. "
                "Use solver='fgmres' (or 'gmres') or a symmetric smoother such as 'chebyshev'."
            )
        normalize_pmg_coarse(pc.coarse)
        return

    if isinstance(pc, FieldSplit):
        valid_kinds = ("additive", "multiplicative", "symmetric_multiplicative", "schur")
        if pc.kind.lower() not in valid_kinds:
            raise ValueError(
                f"Unsupported FieldSplit kind={pc.kind!r}; expected one of {valid_kinds}."
            )
        block_items = pc.blocks.values() if isinstance(pc.blocks, Mapping) else pc.blocks
        kind_low = pc.kind.lower()
        if ksp_low == "cg" and kind_low == "multiplicative":
            raise ValueError(
                "FieldSplit(kind='multiplicative') is non-symmetric and incompatible with CG. "
                "Use 'additive', 'symmetric_multiplicative', or switch solver to 'fgmres'/'gmres'."
            )
        if ksp_low == "minres" and kind_low == "multiplicative":
            warnings.warn(
                "FieldSplit(kind='multiplicative') is generally non-symmetric; "
                "MINRES expects a symmetric positive-definite preconditioner. "
                "Consider kind='additive' or solver='fgmres'.",
                UserWarning,
                stacklevel=2,
            )
        for idx, blk in enumerate(block_items):
            if isinstance(blk, Krylov):
                sub_method = blk.method.lower()
                if ksp_low == "cg" and sub_method != "preonly":
                    raise ValueError(
                        f"Iterative FieldSplit sub-solver {blk.method!r} (block {idx}) is "
                        "incompatible with CG (non-stationary PC). Use solver='fcg' or 'fgmres', "
                        "or switch the sub-block to a stationary preconditioner."
                    )
                if blk.pc is not None and not isinstance(blk.pc, (PMG, FieldSplit)):
                    validate_solver_pc_compatibility(blk, blk.pc, is_matrix_free=is_matrix_free)
            elif isinstance(blk, str):
                low_b = blk.lower()
                if is_matrix_free and low_b not in ("none", "python", "jacobi", "block_jacobi"):
                    _check_sparse_only_pc(low_b, context=f"FieldSplit block {idx}")
            elif isinstance(blk, PMG):
                # MINRES + additive PMG with symmetric smoother is allowed; validate PMG itself
                validate_solver_pc_compatibility(
                    Krylov(method="preonly"), blk, is_matrix_free=is_matrix_free
                )
        return

    raise TypeError(f"Unsupported PC config type {type(pc).__name__}.")


def apply_petsc_options_dict(
    prefix: str,
    options: Mapping[str, Any] | None,
    tracked_keys: list[str],
) -> None:
    """Write ``{prefix}{key}: val`` entries into ``PETSc.Options()`` and track newly set keys."""
    if not options:
        return
    PETSc = _import_petsc()
    opts = PETSc.Options()
    for key, val in options.items():
        full_key = f"{prefix}{key}"
        if full_key not in tracked_keys:
            tracked_keys.append(full_key)
        opts[full_key] = "" if (val is None or val is True) else str(val)


def clear_petsc_options_keys(tracked_keys: list[str]) -> None:
    """Remove previously tracked keys from global ``PETSc.Options()``."""
    if not tracked_keys:
        return
    PETSc = _import_petsc()
    opts = PETSc.Options()
    for key in tracked_keys:
        if key in opts:
            del opts[key]
    tracked_keys.clear()
