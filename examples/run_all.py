"""Run the standardized DOLFINx-vs-cufem examples and print a comparison table.

Examples:
    # Run all examples comparing cufem GPU vs. plain DOLFINx
    python examples/run_all.py

    # Fast coarse-mesh smoke check
    python examples/run_all.py --quick

    # Multi-GPU MPI check on a subset
    mpirun -n 2 python examples/run_all.py --quick --only poisson stokes cahn_hilliard
"""

from __future__ import annotations

import argparse
import importlib
import sys
from pathlib import Path
from typing import Any

from mpi4py import MPI

_EXAMPLES_DIR = Path(__file__).resolve().parent

_SPECS: dict[str, dict[str, Any]] = {
    "poisson": {
        "default": {"dim": 2, "n": 32, "degree": 2},
        "quick": {"dim": 2, "n": 8, "degree": 2},
        "tol": 1e-8,
    },
    "linear_elasticity": {
        "default": {"n": 6, "degree": 2},
        "quick": {"n": 3, "degree": 1},
        "tol": 1e-8,
    },
    "hyperelasticity": {
        "default": {"n": 4, "degree": 1, "steps": 4},
        "quick": {"n": 2, "degree": 1, "steps": 2},
        "tol": 1e-8,
    },
    "stokes": {
        "default": {"dim": 2, "n": 16, "degree": 2},
        "quick": {"dim": 2, "n": 6, "degree": 2},
        "tol": 1e-7,
    },
    "cahn_hilliard": {
        "default": {"n": 32, "steps": 5, "dt": 5e-6},
        "quick": {"n": 8, "steps": 3, "dt": 5e-6},
        "tol": 1e-8,
    },
    "sipg_dg_poisson": {
        "default": {"n": 16, "degree": 2},
        "quick": {"n": 6, "degree": 2},
        "tol": 1e-8,
    },
    "supg_convection_diffusion": {
        "default": {"n": 32, "degree": 1, "nu": 1e-3},
        "quick": {"n": 8, "degree": 1, "nu": 1e-3},
        "tol": 1e-9,
    },
    "allen_cahn": {
        "default": {"n": 32, "steps": 5, "dt": 0.01},
        "quick": {"n": 8, "steps": 3, "dt": 0.01},
        "tol": 1e-8,
    },
    "mixed_biharmonic": {
        "default": {"n": 12, "degree": 2},
        "quick": {"n": 6, "degree": 2},
        "tol": 1e-7,
    },
    "helmholtz": {
        "default": {"n": 24, "degree": 2, "k": 5.0},
        "quick": {"n": 8, "degree": 2, "k": 5.0},
        "tol": 1e-9,
    },
    "curved_geometry": {
        "default": {"n": 16, "degree": 2},
        "quick": {"n": 6, "degree": 2},
        "tol": 1e-9,
    },
}


def _fmt_float(val: float | None, fmt: str) -> str:
    return "-" if val is None else format(val, fmt)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run standardized DOLFINx-vs-cufem examples and summarize results"
    )
    parser.add_argument(
        "--backend",
        choices=("cufem", "dolfinx", "both"),
        default="both",
        help="Solver backend to run for each example",
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Use coarse resolutions for fast verification",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        choices=tuple(_SPECS.keys()),
        default=None,
        help="Optional subset of examples to run",
    )
    args = parser.parse_args()

    if str(_EXAMPLES_DIR) not in sys.path:
        sys.path.insert(0, str(_EXAMPLES_DIR))

    selected = list(args.only) if args.only else list(_SPECS.keys())
    mode = "quick" if args.quick else "default"
    comm = MPI.COMM_WORLD

    rows: list[tuple[str, int, str, str, str, str, str]] = []
    any_failed = False

    for name in selected:
        spec = _SPECS[name]
        mod = importlib.import_module(name)
        kwargs = dict(spec[mode])
        kwargs["backend"] = args.backend
        res: dict[str, Any] = mod.run(**kwargs)

        ok = True
        is_dry_run = bool(res["cufem"] is not None and res["cufem"].get("dry_run", False))
        if res["cufem"] is not None and not res["cufem"].get(
            "converged", res["cufem"]["converged_reason"] > 0
        ):
            ok = False
        if res["dolfinx"] is not None and res["dolfinx"]["converged_reason"] <= 0:
            ok = False
        if res["rel_err"] is not None and res["rel_err"] > float(spec["tol"]):
            ok = False
        if not ok:
            any_failed = True

        status = ("DRY-RUN" if is_dry_run else "PASS") if ok else "FAIL"
        di_t = res["dolfinx"]["time_s"] if res["dolfinx"] is not None else None
        ci_t = res["cufem"]["time_s"] if res["cufem"] is not None else None
        rows.append(
            (
                name,
                int(res["dofs"]),
                _fmt_float(res["rel_err"], ".2e"),
                _fmt_float(di_t, ".4f"),
                _fmt_float(ci_t, ".4f"),
                "-" if res["speedup"] is None else f"{res['speedup']:.2f}x",
                status,
            )
        )

    if comm.rank == 0:
        header = (
            f"{'Example':<25} | {'DOFs':>8} | {'Rel Err':>9} | {'DOLFINx (s)':>11} | "
            f"{'cufem (s)':>9} | {'Speedup':>7} | Status"
        )
        print(f"Summary ({comm.size} rank(s), backend={args.backend}, mode={mode}):")
        print(header)
        print("-" * len(header))
        for name, dofs, err_s, di_s, ci_s, spd_s, status in rows:
            print(
                f"{name:<25} | {dofs:>8d} | {err_s:>9} | {di_s:>11} | "
                f"{ci_s:>9} | {spd_s:>7} | {status}"
            )

    if any_failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
