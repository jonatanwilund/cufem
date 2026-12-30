"""CPU unit tests for PR 2: cufem.petsc configs, SolveResult, validation, .close(), and stats."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import pytest

import cufem.petsc as cpetsc
from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.block_snes import BlockSNESProblem
from cufem.petsc.config import (
    BDF,
    PMG,
    BlockJacobi,
    FieldSplit,
    Krylov,
    Newton,
    Nullspace,
    Smoother,
    TimeMethod,
    normalize_newton,
    normalize_nullspace,
    normalize_pmg_coarse,
    normalize_smoother,
    normalize_time_method,
    resolve_krylov_and_pc,
    validate_solver_pc_compatibility,
)
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid, PTransferMat
from cufem.petsc.result import ConvergenceError, SolveResult
from cufem.petsc.snes import SNESProblem
from cufem.petsc.ts import TSProblem


class _TrackedObj:
    def __init__(self, label: str = "obj") -> None:
        self.label = label
        self.destroy_calls = 0
        self.close_calls = 0
        self.state_increases = 0
        self.invalidations = 0

    def destroy(self) -> None:
        self.destroy_calls += 1

    def close(self) -> None:
        self.close_calls += 1

    def stateIncrease(self) -> None:  # noqa: N802
        self.state_increases += 1

    def invalidate(self) -> None:
        self.invalidations += 1


def _fake_op(name: str, *, qdata: bool = False, extra: tuple[Any, ...] = ()) -> Any:
    return SimpleNamespace(
        compiled=SimpleNamespace(stats=SimpleNamespace(name=name)),
        qdata_setup_op=(
            SimpleNamespace(compiled=SimpleNamespace(stats=SimpleNamespace(name=f"{name}_qd")))
            if qdata
            else None
        ),
        extra_operators=extra,
    )


def test_solve_result_and_convergence_error() -> None:
    ok = SolveResult(converged=True, reason=2, iterations=12, solve_time=0.05, compile_time=0.4)
    ok.raise_for_status()
    assert ok.h2d_bytes == 0
    assert ok.d2h_bytes == 0

    bad = SolveResult(
        converged=False,
        reason=-3,
        iterations=500,
        solve_time=1.2,
        residual_norm=3.14e-2,
    )
    with pytest.raises(ConvergenceError, match="reason=-3") as exc_info:
        bad.raise_for_status()
    assert exc_info.value.result is bad


def test_config_normalization_helpers() -> None:
    assert normalize_nullspace(None) is None
    assert normalize_nullspace("constant") == Nullspace(constant=True, mode="constant")
    assert normalize_nullspace("rigid_body") == Nullspace(mode="rigid_body")
    ns_cfg = Nullspace(constant_blocks=(False, True), transpose=True)
    assert normalize_nullspace(ns_cfg) is ns_cfg
    assert normalize_nullspace(["v0", "v1"]) == Nullspace(vectors=("v0", "v1"))
    with pytest.raises(ValueError, match="Unknown nullspace"):
        normalize_nullspace("bogus")  # type: ignore[arg-type]

    assert normalize_smoother("block_jacobi") == Smoother(method="chebyshev", pc=BlockJacobi())
    assert normalize_smoother("jacobi") == Smoother(method="chebyshev", pc="jacobi")
    assert normalize_smoother("gmres") == Smoother(method="gmres")
    with pytest.raises(ValueError, match="steps must be >= 1"):
        normalize_smoother(Smoother(steps=0))

    assert normalize_pmg_coarse("gamg") == ("preonly", "gamg", None, None, None, True)
    assert normalize_pmg_coarse("jacobi") == ("cg", "jacobi", None, None, None, False)
    assert normalize_pmg_coarse(Krylov("fgmres", rtol=1e-6, max_it=50, pc=BlockJacobi())) == (
        "fgmres",
        "block_jacobi",
        1e-6,
        50,
        None,
        False,
    )

    assert normalize_newton("newtontr") == Newton(method="newtontr")
    assert normalize_time_method("bdf2") == BDF(2)
    assert normalize_time_method("bdf") == BDF(2)
    assert normalize_time_method("bdf3") == BDF(3)
    assert normalize_time_method("beuler") == TimeMethod(method="beuler")
    with pytest.raises(ValueError, match="BDF order"):
        BDF(order=7)


def test_resolve_krylov_and_pc_duplicate_checks_and_explicit_none() -> None:
    k, pc = resolve_krylov_and_pc("cg", default_pc="jacobi")
    assert k.method == "cg" and pc == "jacobi"

    # Explicit pc=None and pc="none" must NOT revert to default_pc
    k_none, pc_none = resolve_krylov_and_pc("cg", pc=None, default_pc="jacobi")
    assert pc_none is None and k_none.pc is None
    k_str_none, pc_str_none = resolve_krylov_and_pc("cg", pc="none", default_pc="jacobi")
    assert pc_str_none == "none" and k_str_none.pc == "none"

    with pytest.raises(ValueError, match="rtol"):
        resolve_krylov_and_pc(Krylov("cg", rtol=1e-8), rtol=1e-10)
    with pytest.raises(ValueError, match="atol"):
        resolve_krylov_and_pc(Krylov("cg", atol=1e-12), atol=1e-14)
    with pytest.raises(ValueError, match="max_it"):
        resolve_krylov_and_pc(Krylov("cg", max_it=100), max_it=200)
    with pytest.raises(ValueError, match="pc"):
        resolve_krylov_and_pc(Krylov("cg", pc="jacobi"), pc="block_jacobi")


def test_validate_solver_pc_compatibility() -> None:
    # Custom PCPYTHON / no-PC prototyping passes under validate=True
    for pc_ok in (None, "none", "python", "jacobi", "block_jacobi", BlockJacobi()):
        validate_solver_pc_compatibility(Krylov("cg"), pc_ok, is_matrix_free=True)

    # Sparse-only PCs directly on MATPYTHON fail fast
    for bad_pc in ("lu", "ilu", "cholesky", "gamg", "hypre", "bjacobi", "pbjacobi"):
        with pytest.raises(ValueError, match="assembled sparse matrix"):
            validate_solver_pc_compatibility(Krylov("cg"), bad_pc, is_matrix_free=True)
    with pytest.raises(ValueError, match="petsc_options"):
        validate_solver_pc_compatibility(
            Krylov("cg"), "jacobi", is_matrix_free=True, petsc_options={"pc_type": "lu"}
        )

    # CG + non-symmetric PMG smoother fails fast
    with pytest.raises(ValueError, match="Non-symmetric PMG smoother"):
        validate_solver_pc_compatibility(Krylov("cg"), PMG(smoother="gmres"))
    validate_solver_pc_compatibility(Krylov("fgmres"), PMG(smoother="gmres"))
    validate_solver_pc_compatibility(Krylov("cg"), PMG(smoother="block_jacobi"))

    # CG + iterative or multiplicative FieldSplit fails fast
    with pytest.raises(ValueError, match="Iterative FieldSplit"):
        validate_solver_pc_compatibility(
            Krylov("cg"),
            FieldSplit("additive", blocks=[Krylov("cg", pc="jacobi", rtol=1e-7), "jacobi"]),
        )
    with pytest.raises(ValueError, match="multiplicative"):
        validate_solver_pc_compatibility(
            Krylov("cg"), FieldSplit("multiplicative", blocks=["jacobi", "jacobi"])
        )

    # MINRES + additive FieldSplit with SPD iterative sub-KSPs (stokes.py) passes cleanly
    validate_solver_pc_compatibility(
        Krylov("minres"),
        FieldSplit(
            "additive",
            blocks={"u": PMG(degrees="auto"), "p": Krylov("cg", pc="jacobi", rtol=1e-7)},
        ),
    )

    # MINRES + multiplicative FieldSplit emits UserWarning
    with pytest.warns(UserWarning, match="non-symmetric"):
        validate_solver_pc_compatibility(
            Krylov("minres"), FieldSplit("multiplicative", blocks=["jacobi", "jacobi"])
        )


def test_petsc_exports_and_dag_isolation() -> None:
    expected = {
        "BDF",
        "BlockJacobi",
        "ConvergenceError",
        "FieldSplit",
        "Krylov",
        "Newton",
        "Nullspace",
        "PMG",
        "Smoother",
        "SolveResult",
        "TimeMethod",
    }
    assert expected.issubset(set(cpetsc.__all__))
    for name in expected:
        assert hasattr(cpetsc, name)

    # Importing cufem.petsc must never import dolfinx (strict 5-layer DAG)
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, cufem.petsc; "
            "assert not any(m == 'dolfinx' or m.startswith('dolfinx.') for m in sys.modules)",
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0


def test_mark_coefficients_dirty_and_state_increase() -> None:
    # MatShell
    sh = object.__new__(MatShell)
    sh._mat = _TrackedObj("mat")
    sh._block_jacobi_pc = _TrackedObj("bj")
    sh.mark_coefficients_dirty()
    assert sh._mat.state_increases == 1
    assert sh._block_jacobi_pc.invalidations == 1

    # BlockMatShell propagates to sub_shells, p_shell, and top-level _mat
    sub00 = object.__new__(MatShell)
    sub00._mat = _TrackedObj("sub00")
    sub00._block_jacobi_pc = None
    psub00 = object.__new__(MatShell)
    psub00._mat = _TrackedObj("psub00")
    psub00._block_jacobi_pc = None
    pblk = object.__new__(BlockMatShell)
    pblk.sub_shells = [[psub00]]
    pblk.p_shell = None
    pblk._mat = _TrackedObj("p_nest")
    blk = object.__new__(BlockMatShell)
    blk.sub_shells = [[sub00, None], [None, None]]
    blk.p_shell = pblk
    blk._mat = _TrackedObj("nest")
    blk.mark_coefficients_dirty()
    assert sub00._mat.state_increases == 1
    assert psub00._mat.state_increases == 1
    assert pblk._mat.state_increases == 1
    assert blk._mat.state_increases == 1

    # SNESProblem
    sp = object.__new__(SNESProblem)
    sp._qdata_dirty = False
    sp._block_jacobi_pc = _TrackedObj("snes_bj")
    sp._jac_mat = _TrackedObj("jac")
    sp._p_mat = _TrackedObj("p_mat")
    sp.mark_coefficients_dirty()
    assert sp._qdata_dirty is True
    assert sp._block_jacobi_pc.invalidations == 1
    assert sp._jac_mat.state_increases == 1
    assert sp._p_mat.state_increases == 1

    # BlockSNESProblem
    bsp = object.__new__(BlockSNESProblem)
    s00 = _TrackedObj("j00")
    s10 = _TrackedObj("j10")
    bsp._jac_sub_mats = [[s00, None], [s10, None]]
    bsp._jac_mat = _TrackedObj("j_nest")
    bsp.mark_coefficients_dirty()
    assert s00.state_increases == 1
    assert s10.state_increases == 1
    assert bsp._jac_mat.state_increases == 1

    # TSProblem
    tp = object.__new__(TSProblem)
    tp._qdata_dirty = False
    tp._block_jacobi_pc = _TrackedObj("ts_bj")
    tp._ijac_mat = _TrackedObj("ijac")
    tp._p_mat = _TrackedObj("ts_p")
    tp.mark_coefficients_dirty()
    assert tp._qdata_dirty is True
    assert tp._block_jacobi_pc.invalidations == 1
    assert tp._ijac_mat.state_increases == 1
    assert tp._p_mat.state_increases == 1


def test_petsc_classes_idempotent_close_and_kernel_stats() -> None:
    # BlockJacobiPC
    bj = object.__new__(BlockJacobiPC)
    bj._closed = False
    bj._block_scatter = _TrackedObj()
    bj._blocks_owned_vec = _TrackedObj()
    bj._blocks_local_vec = _TrackedObj()
    bj._d_blocks = _TrackedObj()
    bj.block_diag_op = _fake_op("bdiag")
    bj._invert_ker = SimpleNamespace(stats=SimpleNamespace(name="inv"))
    bj._apply_ker = SimpleNamespace(stats=SimpleNamespace(name="app"))
    assert set(bj.kernel_stats()) == {"block_diag_asm", "block_diag_inv", "block_diag_apply"}
    bj_refs = (bj._block_scatter, bj._blocks_owned_vec, bj._blocks_local_vec, bj._d_blocks)
    bj.close()
    bj.close()
    assert bj_refs[0].destroy_calls == 1
    assert bj_refs[1].destroy_calls == 1
    assert bj_refs[2].destroy_calls == 1
    assert bj_refs[3].close_calls == 1

    # MatShell
    ms = object.__new__(MatShell)
    ms._closed = False
    ms.action_op = _fake_op("act", extra=(_fake_op("act_ds"),))
    ms.diagonal_op = _fake_op("diag")
    ms.adjoint_op = None
    ms._block_jacobi_pc = bj
    ms._bound_action_int = _TrackedObj()
    ms._bound_action_bnd = None
    ms._row_halo = _TrackedObj()
    ms._col_halo = ms._row_halo
    ms._nullspaces = [_TrackedObj()]
    ms._const_table = _TrackedObj()
    ms._mat = _TrackedObj()
    ms._owned_buffers = [_TrackedObj()]
    ms._owned_meshes = [_TrackedObj()]
    ms_stats = ms.kernel_stats()
    assert "action" in ms_stats and "action_extra_0" in ms_stats and "diagonal" in ms_stats
    assert "block_diag_inv" in ms_stats
    ms_mat, ms_halo, ms_const, ms_ns, ms_buf, ms_mesh = (
        ms._mat,
        ms._row_halo,
        ms._const_table,
        ms._nullspaces[0],
        ms._owned_buffers[0],
        ms._owned_meshes[0],
    )
    ms.close()
    ms.close()
    assert ms_mat.destroy_calls == 1
    assert ms_halo.close_calls == 1
    assert ms_const.close_calls == 1
    assert ms_ns.destroy_calls == 1
    assert ms_buf.close_calls == 1
    assert ms_mesh.close_calls == 1

    # PTransferMat & PMultigrid
    tr = object.__new__(PTransferMat)
    tr._closed = False
    tr._coarse_halo = _TrackedObj()
    tr._fine_halo = _TrackedObj()
    tr._mat = _TrackedObj()
    tr._d_inv_mult = _TrackedObj()
    tr.prolong_kernel = SimpleNamespace(stats=SimpleNamespace(name="P"))
    tr.restrict_kernel = SimpleNamespace(stats=SimpleNamespace(name="R"))
    assert set(tr.kernel_stats()) == {"prolong", "restrict"}
    pmg = object.__new__(PMultigrid)
    pmg._closed = False
    pmg._applied_option_keys = []
    pmg._nullspaces = [_TrackedObj()]
    pmg.level_shells = [None, None]
    pmg.transfers = [tr]
    pmg._owned_shells = []
    pmg._owns_coarse_mat = True
    pmg._coarse_mat = _TrackedObj()
    pmg._owned_meshes = [_TrackedObj()]
    assert set(pmg.kernel_stats()) == {"transfer_0_prolong", "transfer_0_restrict"}
    tr_mat, c_mat, pmg_mesh = tr._mat, pmg._coarse_mat, pmg._owned_meshes[0]
    pmg.close()
    pmg.close()
    assert tr_mat.destroy_calls == 1
    assert c_mat.destroy_calls == 1
    assert pmg_mesh.close_calls == 1

    # SNESProblem kernel_stats + idempotent close
    sp = object.__new__(SNESProblem)
    sp._closed = False
    sp.residual_op = _fake_op("res")
    sp.jac_action_op = _fake_op("jac", qdata=True)
    sp.jac_diag_op = _fake_op("diag")
    sp.p_action_op = None
    sp.p_diag_op = None
    sp._block_jacobi_pc = None
    sp._bound_res_int = None
    sp._bound_res_bnd = None
    sp._bound_jac = None
    sp._bound_jac_int = None
    sp._bound_jac_bnd = None
    sp._snes = _TrackedObj()
    sp._p_mat = None
    sp._jac_mat = _TrackedObj()
    sp._r_vec = _TrackedObj()
    sp._u_jac_vec = _TrackedObj()
    sp._halo = None
    sp._const_table = None
    sp._bc_state = _TrackedObj()
    sp._owned_buffers = []
    sp._owned_meshes = []
    assert "jac_action_qdata_setup" in sp.kernel_stats()
    sp_snes = sp._snes
    sp.close()
    sp.close()
    assert sp_snes.destroy_calls == 1

    # TSProblem kernel_stats + idempotent close
    tp = object.__new__(TSProblem)
    tp._closed = False
    tp.ifunction_op = _fake_op("ifunc")
    tp.ijac_action_op = _fake_op("ijac", qdata=True)
    tp.ijac_diag_op = _fake_op("idiag")
    tp.rhs_op = None
    tp.ijac_p_action_op = None
    tp.ijac_p_diag_op = None
    tp._block_jacobi_pc = None
    for attr in (
        "_bound_ifunc_int",
        "_bound_ifunc_bnd",
        "_bound_ijac",
        "_bound_ijac_int",
        "_bound_ijac_bnd",
    ):
        setattr(tp, attr, None)
    tp._owns_prefix = False
    tp._set_option_keys = []
    tp._ts = _TrackedObj()
    tp._p_mat = None
    tp._ijac_mat = _TrackedObj()
    tp._f_vec = _TrackedObj()
    tp._g_vec = None
    tp._u_jac_vec = _TrackedObj()
    tp._udot_jac_vec = _TrackedObj()
    tp._halo = None
    tp._const_table = _TrackedObj()
    tp._bc_state = _TrackedObj()
    tp._owned_buffers = []
    tp._owned_meshes = []
    assert "ijac_action_qdata_setup" in tp.kernel_stats()
    tp_ts = tp._ts
    tp.close()
    tp.close()
    assert tp_ts.destroy_calls == 1


def test_petsc_vec_not_misclassified_as_cuda_buffer(monkeypatch: Any) -> None:
    """PETSc Vec objects expose .handle and .size (elements); never treat as cuda.core.Buffer."""
    from contextlib import contextmanager

    import numpy as np

    from cufem.petsc import vec_interop

    class _FakePetscCudaVec:
        handle = 1234
        size = 81  # element count, NOT 648 bytes

        def getType(self) -> str:
            return "seqcuda"

        def getLocalSize(self) -> int:
            return 81

        def getCUDAHandle(self, mode: str) -> int:
            return 0xDEAD

        def restoreCUDAHandle(self, handle: int, mode: str) -> None:
            return None

    class _FakeBuf:
        def __init__(self, size: int) -> None:
            self.handle = 0xBEEF
            self.size = size
            self.copied_from: Any = None

        def copy_from(self, src: Any, *, stream: Any) -> None:
            self.copied_from = src

    vec = _FakePetscCudaVec()
    assert vec_interop.is_petsc_cuda_vec(vec) is True
    assert vec_interop.is_cuda_buffer(vec) is False

    src_buf = _FakeBuf(648)
    dst_buf = _FakeBuf(648)
    used_petsc_ctx = {"called": False}

    @contextmanager
    def _fake_petsc_vec_buffer(v: Any, mode: str) -> Any:
        used_petsc_ctx["called"] = True
        assert v is vec
        assert mode == "r"
        yield src_buf

    monkeypatch.setattr(vec_interop, "petsc_vec_buffer", _fake_petsc_vec_buffer)
    vec_interop.copy_value_to_device_buffer(
        dst_buf, vec, dtype=np.float64, stream=None, label="coeff"
    )
    assert used_petsc_ctx["called"] is True
    assert dst_buf.copied_from is src_buf
