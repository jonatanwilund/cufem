"""End-to-end equivalence tests exercising standardized examples against plain DOLFINx.

Skipped automatically when ``dolfinx``, ``mpi4py``, or ``petsc4py`` is unavailable.
Run explicitly in a DOLFINx + CUDA PETSc environment via:
    pytest -v tests/correctness/test_examples_equivalence.py
"""

from __future__ import annotations

from pathlib import Path

import pytest

pytest.importorskip("dolfinx")
pytest.importorskip("mpi4py.MPI")
pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions  # noqa: E402
from examples import (  # noqa: E402
    cahn_hilliard,
    hyperelasticity,
    linear_elasticity,
    poisson,
    stokes,
)


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_poisson_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = poisson.run(
        dim=2, n=8, degree=2, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-10
    assert res["scalar_rel_err"] < 1e-10


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_linear_elasticity_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = linear_elasticity.run(
        n=3, degree=1, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-10
    assert res["energy_rel_err"] < 1e-10


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_hyperelasticity_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = hyperelasticity.run(
        n=2, degree=1, steps=2, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-9


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_stokes_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = stokes.run(
        dim=2, n=6, degree=2, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["u_rel_err"] < 1e-8
    assert res["p_rel_err"] < 1e-7


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_cahn_hilliard_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = cahn_hilliard.run(
        n=8, steps=3, dt=5e-6, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-8
