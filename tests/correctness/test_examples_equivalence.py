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
    allen_cahn,
    cahn_hilliard,
    curved_geometry,
    helmholtz,
    hyperelasticity,
    linear_elasticity,
    mixed_biharmonic,
    poisson,
    sipg_dg_poisson,
    stokes,
    supg_convection_diffusion,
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


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_sipg_dg_poisson_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = sipg_dg_poisson.run(
        n=6, degree=2, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-8


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_supg_convection_diffusion_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = supg_convection_diffusion.run(
        n=8, degree=1, nu=1e-3, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-9
    assert res["scalar_rel_err"] < 1e-10


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_allen_cahn_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = allen_cahn.run(
        n=8, steps=3, dt=0.01, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-8
    assert res["cufem"]["energy_final"] <= res["cufem"]["energy_init"]


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_mixed_biharmonic_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = mixed_biharmonic.run(
        n=6, degree=2, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-7


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
def test_example_helmholtz_equivalence(tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = helmholtz.run(
        n=8, degree=2, k=5.0, backend="both", compile_options=opts, warn_on_spills=False
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-9


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.dolfinx
@pytest.mark.problem
@pytest.mark.parametrize("discontinuous", [False, True])
def test_example_curved_geometry_equivalence(discontinuous: bool, tmp_path: Path) -> None:
    opts = CompileOptions(cache_dir=tmp_path)
    res = curved_geometry.run(
        n=6,
        degree=2,
        discontinuous=discontinuous,
        backend="both",
        compile_options=opts,
        warn_on_spills=False,
    )
    assert res["cufem"]["converged_reason"] > 0
    assert res["dolfinx"]["converged_reason"] > 0
    assert res["rel_err"] < 1e-9
    assert res["scalar_rel_err"] < 1e-10
