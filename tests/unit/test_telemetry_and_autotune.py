"""Tests for built-in GPU profiling telemetry, NVTX markers, and persistent auto-tuner."""

from __future__ import annotations

import json
from pathlib import Path

import basix
import basix.ufl
import numpy as np
import pytest
import ufl

from cufem import (
    CompileOptions,
    MeshGPU,
    TuneConfig,
    autotune_form,
    benchmark_operator,
    compile_form,
    nvtx_range,
)
from tests.correctness.test_sum_factorization import _build_element_dofmap, _unit_cube_hexes


def test_nvtx_range_noop_or_active() -> None:
    with nvtx_range("cufc.test.range", color="green"):
        x = 1 + 1
    assert x == 2


@pytest.mark.gpu
def test_benchmark_operator_telemetry_and_json(tmp_path: Path) -> None:
    coords, coord_dm = _unit_cube_hexes(3, 3, 3, distort=True)
    ct = basix.CellType.hexahedron
    be = basix.create_tp_element(basix.ElementFamily.P, ct, 3, basix.LagrangeVariant.gll_warped)
    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(dom, basix.ufl.wrap_element(be))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(
        metadata={"quadrature_degree": 5, "quadrature_rule": "gll"}
    )

    op = compile_form(
        a, mode="action", scalar_type="float64", compile_options=CompileOptions(cache_dir=tmp_path)
    )
    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        rep = benchmark_operator(op, mesh, warmup=2, repeats=10)

    assert rep.repeats == 10
    assert 0.0 < rep.min_us <= rep.median_us <= rep.p95_us <= rep.max_us
    assert rep.gdofs_per_sec > 0.0
    assert rep.achieved_gflops > 0.0
    assert rep.achieved_bandwidth_gbs > 0.0
    assert rep.peak_bandwidth_gbs > 0.0
    assert rep.kernel_stats.local_size_bytes == 0
    assert "GDOFs/s" in rep.summary()

    parsed = json.loads(rep.to_json())
    assert parsed["kernel_name"] == op.ir.name
    assert parsed["kernel_stats"]["local_size_bytes"] == 0


@pytest.mark.gpu
def test_autotune_form_searches_caches_and_preserves_numerics(tmp_path: Path) -> None:
    coords, coord_dm = _unit_cube_hexes(3, 3, 3, distort=True)
    ct = basix.CellType.hexahedron
    be = basix.create_tp_element(basix.ElementFamily.P, ct, 2, basix.LagrangeVariant.gll_warped)
    dofmap, dof_coords = _build_element_dofmap(coords, coord_dm, be, coord_degree=1)
    n_dofs = dof_coords.shape[0]

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(dom, basix.ufl.wrap_element(be))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx(
        metadata={"quadrature_degree": 3, "quadrature_rule": "gll"}
    )

    configs = [
        TuneConfig(cells_per_block=2, min_blocks_per_sm=2),
        TuneConfig(cells_per_block=4, min_blocks_per_sm=2),
        TuneConfig(cells_per_block=8, min_blocks_per_sm=2),
    ]

    with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, scalar_type="float64") as mesh:
        # First call benchmarks all 3 configs and writes cache
        res1 = autotune_form(
            a,
            mesh,
            mode="action",
            configs=configs,
            warmup=1,
            repeats=5,
            cache_dir=tmp_path,
            use_cache=True,
        )
        assert not res1.from_cache
        assert len(res1.trials) == 3
        assert res1.best_config in configs
        assert res1.best_report.kernel_stats.local_size_bytes == 0
        assert "Winner:" in res1.summary()

        # Second call hits disk cache immediately
        res2 = autotune_form(
            a,
            mesh,
            mode="action",
            configs=configs,
            warmup=1,
            repeats=5,
            cache_dir=tmp_path,
            use_cache=True,
        )
        assert res2.from_cache
        assert res2.best_config == res1.best_config
        assert res2.cache_key == res1.cache_key

        # Auto-tuned operator matches baseline compile_form numerically to machine precision
        base_op = compile_form(a, mode="action", compile_options=CompileOptions(cache_dir=tmp_path))
        x = np.random.default_rng(19).standard_normal(n_dofs)
        np.testing.assert_allclose(
            res2.best_operator.apply_numpy(mesh, x),
            base_op.apply_numpy(mesh, x),
            rtol=1e-12,
            atol=1e-12,
        )


@pytest.mark.gpu
def test_autotune_races_all_strategies_on_distorted_q1_quad(tmp_path: Path) -> None:
    from cufem.cufc.frontend import analyze_form
    from cufem.cufc.ir import lower_integral_to_ir
    from cufem.cufc.jit.introspection import get_device_info
    from cufem.cufc.optimize.strategy import ExecutionStrategy
    from cufem.profiling.autotune import _generate_candidate_configs
    from tests.correctness.test_simplex_mvp import _unit_square_quads

    coords, cells = _unit_square_quads(6, 6)
    # Distort interior vertices so the quad Jacobian is genuinely non-affine
    coords = coords.copy()
    coords[:, 0] += 0.04 * np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])
    coords[:, 1] += 0.03 * np.sin(np.pi * coords[:, 0]) * np.sin(np.pi * coords[:, 1])

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "quadrilateral", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx(metadata={"quadrature_degree": 2})

    ir = lower_integral_to_ir(analyze_form(a, mode="action"))
    cand_strats = {
        c.strategy for c in _generate_candidate_configs(ir, get_device_info(0), "float64")
    }
    assert ExecutionStrategy.ONE_THREAD_PER_CELL.value in cand_strats
    assert ExecutionStrategy.WARP_PER_CELL.value in cand_strats
    assert ExecutionStrategy.BLOCK_3D_SUMFACT.value in cand_strats

    n_dofs = coords.shape[0]
    x = np.random.default_rng(41).standard_normal(n_dofs)
    with MeshGPU(coords, cells, cells, num_dofs=n_dofs, scalar_type="float64") as mesh:
        # Verify all 3 strategies agree to machine precision on non-affine Q1 quads
        ref_op = compile_form(
            a,
            mode="action",
            strategy=ExecutionStrategy.BLOCK_3D_SUMFACT,
            compile_options=CompileOptions(cache_dir=tmp_path),
        )
        y_ref = ref_op.apply_numpy(mesh, x)
        for strat in (ExecutionStrategy.ONE_THREAD_PER_CELL, ExecutionStrategy.WARP_PER_CELL):
            op_s = compile_form(
                a,
                mode="action",
                strategy=strat,
                compile_options=CompileOptions(cache_dir=tmp_path),
            )
            assert op_s.compiled.stats.local_size_bytes == 0
            np.testing.assert_allclose(op_s.apply_numpy(mesh, x), y_ref, rtol=1e-12, atol=1e-12)

        # Auto-tune across all 3 strategies, verify spill-free winner & fast cache hit
        res1 = autotune_form(
            a,
            mesh,
            mode="action",
            warmup=1,
            repeats=5,
            cache_dir=tmp_path,
            use_cache=True,
        )
        assert not res1.from_cache
        assert res1.best_config.strategy in cand_strats
        assert res1.best_report.kernel_stats.local_size_bytes == 0
        np.testing.assert_allclose(
            res1.best_operator.apply_numpy(mesh, x), y_ref, rtol=1e-12, atol=1e-12
        )

        res2 = autotune_form(
            a,
            mesh,
            mode="action",
            warmup=1,
            repeats=5,
            cache_dir=tmp_path,
            use_cache=True,
            benchmark_on_cache_hit=False,
        )
        assert res2.from_cache
        assert res2.best_config == res1.best_config
        np.testing.assert_allclose(
            res2.best_operator.apply_numpy(mesh, x), y_ref, rtol=1e-12, atol=1e-12
        )
