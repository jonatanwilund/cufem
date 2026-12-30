"""CPU unit tests for PR 1 compiler & runtime foundations."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import basix.ufl
import numpy as np
import pytest
import ufl

import cufem.runtime.operator as op_mod
from cufem.cufc.jit.nvrtc_backend import CompileOptions, _compute_cache_key
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import BoundOperator, MatrixFreeOperator, compile_form


class _FakeBuffer:
    def __init__(self, label: str) -> None:
        self.label = label
        self.close_calls = 0
        self.fill_calls = 0

    def close(self) -> None:
        self.close_calls += 1

    def fill(self, value: int, stream: Any | None = None) -> None:
        self.fill_calls += 1


class _DummyMesh:
    def __init__(self) -> None:
        self.scalar_type = "float64"
        self.dtype = np.dtype(np.float64)
        self.block_size = 1
        self.num_cells = 4
        self.num_scalar_dofs = 9
        self.total_dofs = 9
        self.num_bc_dofs = 2
        self.stream = SimpleNamespace(handle=0)
        self.d_coords = _FakeBuffer("coords")
        self.d_bc_mask = _FakeBuffer("bc_mask")
        self.d_bc_indices = _FakeBuffer("bc_indices")

    def get_test_dofmap(self, layout: DofmapLayout) -> _FakeBuffer:
        return _FakeBuffer(f"test_dm_{layout.name}")

    def get_coord_dofmap(self, layout: DofmapLayout) -> _FakeBuffer:
        return _FakeBuffer(f"coord_dm_{layout.name}")

    def get_coeff_dofmap(self, coeff_idx: int, layout: DofmapLayout) -> _FakeBuffer:
        return _FakeBuffer(f"coeff_dm_{coeff_idx}_{layout.name}")


def _make_dummy_operator(mode: str = "action") -> MatrixFreeOperator:
    op = object.__new__(MatrixFreeOperator)
    op.scalar_type = "float64"
    op.dofmap_layout = DofmapLayout.SOA
    op.cells_per_block = 4
    op.block_dim = (4, 1, 1)
    op.extra_operators = ()
    op.qdata_setup_op = None
    op.num_qdata_slots = 0
    op.compiled = SimpleNamespace(
        kernel=object(),
        launch=lambda *args, **kwargs: None,
        get_launch_config=lambda grid, block: (grid, block),
    )
    op.ir = SimpleNamespace(
        mode=mode,
        coeff_evals=(),
        num_constants=0,
        num_qdata_slots=0,
        subdomain_id="everywhere",
        integral_type="cell",
        use_active_cells=False,
    )
    return op


def test_compile_options_defaults_and_cache_key_invariance() -> None:
    opts = CompileOptions()
    assert opts.max_regs_32bit == 64
    assert opts.warn_on_spills is True
    assert opts.max_register_count is None

    k_base = _compute_cache_key("src", "ker", "90", opts, "1.0", "13.0")
    k_warn = _compute_cache_key(
        "src", "ker", "90", CompileOptions(warn_on_spills=False), "1.0", "13.0"
    )
    k_sched = _compute_cache_key(
        "src", "ker", "90", CompileOptions(max_regs_32bit=48), "1.0", "13.0"
    )
    k_cap = _compute_cache_key(
        "src", "ker", "90", CompileOptions(max_register_count=96), "1.0", "13.0"
    )
    assert k_base == k_warn
    assert k_base == k_sched
    assert k_base != k_cap


def test_compile_form_resolves_compile_options(monkeypatch: pytest.MonkeyPatch) -> None:
    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 1))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    form = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    captured: list[dict[str, Any]] = []

    def _fake_compile(*args: Any, **kwargs: Any) -> Any:
        captured.append(kwargs)
        return _make_dummy_operator("action")

    monkeypatch.setattr(op_mod, "_compile_single_integral", _fake_compile)

    custom_opts = CompileOptions(max_regs_32bit=48, warn_on_spills=False)
    compile_form(form, mode="action", compile_options=custom_opts)
    assert captured[-1]["max_regs_32bit"] == 48
    assert captured[-1]["warn_on_spills"] is False
    assert captured[-1]["compile_options"] is custom_opts

    # Explicit kwargs override CompileOptions fields
    compile_form(
        form,
        mode="action",
        compile_options=custom_opts,
        max_regs_32bit=96,
        warn_on_spills=True,
    )
    assert captured[-1]["max_regs_32bit"] == 96
    assert captured[-1]["warn_on_spills"] is True


def test_apply_bc_mask_does_not_mutate_mesh_and_zeros_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mesh = _DummyMesh()
    sentinel_mask = mesh.d_bc_mask
    d_y = _FakeBuffer("y")
    d_x = _FakeBuffer("x")
    op = _make_dummy_operator("action")

    tail_on = op._build_kernel_args_tail(mesh, d_y, d_x=d_x, use_test_bc_mask=True)  # type: ignore[arg-type]
    assert tail_on[4] is sentinel_mask
    assert tail_on[5] is sentinel_mask

    tail_off = op._build_kernel_args_tail(mesh, d_y, d_x=d_x, use_test_bc_mask=False)  # type: ignore[arg-type]
    assert tail_off[4] == np.uint64(0)
    assert tail_off[5] == np.uint64(0)
    assert mesh.d_bc_mask is sentinel_mask

    # BoundOperator._build_stages_for_batches respects apply_bc_mask
    placeholder = np.uint64(0)
    batches = [(4, [np.int32(4)])]
    stages_on = BoundOperator._build_stages_for_batches(
        op,
        batches,
        mesh,  # type: ignore[arg-type]
        cbufs={},
        cdms={},
        constants_buffer=None,
        trial_mesh=None,
        trial_bc_mask=None,
        apply_bc_mask=True,
        dyn_set=set(),
        placeholder=placeholder,
        d_qdata=None,
    )
    assert stages_on[0].args[5] is sentinel_mask
    assert stages_on[0].args[6] is sentinel_mask

    stages_off = BoundOperator._build_stages_for_batches(
        op,
        batches,
        mesh,  # type: ignore[arg-type]
        cbufs={},
        cdms={},
        constants_buffer=None,
        trial_mesh=None,
        trial_bc_mask=None,
        apply_bc_mask=False,
        dyn_set=set(),
        placeholder=placeholder,
        d_qdata=None,
    )
    assert stages_off[0].args[5] == np.uint64(0)
    assert stages_off[0].args[6] == np.uint64(0)
    assert mesh.d_bc_mask is sentinel_mask

    # apply_device(..., apply_bc_mask=False) skips BC identity helper and preserves d_bc_mask
    helper_called = False

    def _fail_if_called(kind: str) -> Any:
        nonlocal helper_called
        helper_called = True
        raise AssertionError(f"BC helper {kind!r} should not be called when apply_bc_mask=False")

    monkeypatch.setattr(
        MatrixFreeOperator,
        "_get_bc_helper",
        lambda self, kind: _fail_if_called(kind),
    )
    launched_args: list[tuple[Any, ...]] = []
    op.compiled = SimpleNamespace(
        kernel=object(),
        launch=lambda *args, **kwargs: launched_args.append(args),
        get_launch_config=lambda grid, block: (grid, block),
    )
    op.apply_device(
        mesh,  # type: ignore[arg-type]
        d_x,
        d_y,
        zero_output=True,
        apply_bc_identity=True,
        apply_bc_mask=False,
    )
    assert mesh.d_bc_mask is sentinel_mask
    assert not helper_called
    assert len(launched_args) == 1
    assert launched_args[0][8] == np.uint64(0)
    assert launched_args[0][9] == np.uint64(0)


def test_bound_operator_close_is_idempotent_and_context_managed() -> None:
    qd_buf = _FakeBuffer("qdata")
    bop = object.__new__(BoundOperator)
    bop._closed = False
    bop._qdata_buffers = [qd_buf]
    bop._qdata_setup_stages = [object()]  # type: ignore[list-item]

    with bop as entered:
        assert entered is bop
    assert qd_buf.close_calls == 1
    assert bop._qdata_buffers == []
    assert bop._qdata_setup_stages == []

    # Subsequent manual close() is a no-op
    bop.close()
    assert qd_buf.close_calls == 1


def test_mesh_gpu_close_is_idempotent() -> None:
    m = object.__new__(MeshGPU)
    m._closed = False
    m.d_coords = _FakeBuffer("coords")
    bc_idx = _FakeBuffer("bc_indices")
    m.d_bc_indices = bc_idx
    m.d_owned_bc_indices = bc_idx
    m.d_bc_mask = _FakeBuffer("bc_mask")
    m.d_bc_values = _FakeBuffer("bc_values")
    m._d_bc_compact = _FakeBuffer("bc_compact")
    m.d_exterior_facets = _FakeBuffer("ext_facets")
    m.d_interior_facets = _FakeBuffer("int_facets")
    m._d_interior_qmaps = {1: _FakeBuffer("int_qmap")}
    m._cell_subdomains = {1: (4, _FakeBuffer("cell_sd"))}
    m._exterior_facet_subdomains = {1: (2, _FakeBuffer("ext_sd"))}
    m._interior_facet_subdomains = {1: (2, _FakeBuffer("int_sd"), np.empty((0, 4), dtype=np.int32))}
    m._d_interior_subdomain_qmaps = {(1, 1): _FakeBuffer("int_sd_qmap")}
    m._d_coord_dofmaps = {DofmapLayout.SOA: _FakeBuffer("cdm")}
    m._d_test_dofmaps = {DofmapLayout.SOA: _FakeBuffer("tdm")}
    int_buf = _FakeBuffer("split_int")
    bnd_buf = _FakeBuffer("split_bnd")
    m._overlap_split = (
        2,
        int_buf,
        2,
        bnd_buf,
        np.empty(0, dtype=np.int32),
        np.empty(0, dtype=np.int32),
    )
    all_buf = _FakeBuffer("all_cells")
    m._d_all_cells = all_buf
    m._d_coeff_dofmaps = {(0, DofmapLayout.SOA): _FakeBuffer("coeff_dm")}
    stream_buf = _FakeBuffer("stream")
    m._owns_stream = True
    m.stream = stream_buf

    tracked = [
        m.d_coords,
        bc_idx,
        m.d_bc_mask,
        m.d_bc_values,
        m._d_bc_compact,
        m.d_exterior_facets,
        m.d_interior_facets,
        *m._d_interior_qmaps.values(),
        m._cell_subdomains[1][1],
        m._exterior_facet_subdomains[1][1],
        m._interior_facet_subdomains[1][1],
        *m._d_interior_subdomain_qmaps.values(),
        *m._d_coord_dofmaps.values(),
        *m._d_test_dofmaps.values(),
        int_buf,
        bnd_buf,
        all_buf,
        *m._d_coeff_dofmaps.values(),
        stream_buf,
    ]

    m.close()
    m.close()
    for buf in tracked:
        assert buf is not None
        assert buf.close_calls == 1, f"{buf.label} closed {buf.close_calls} times"
