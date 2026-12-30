"""CPU-only unit tests for PR 4: NonlinearProblem, TransientProblem, and factory pruning."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import basix.ufl
import numpy as np
import pytest
import ufl

import cufem.dolfinx as cdx
from cufem.dolfinx import solvers as sol_mod
from cufem.petsc import config as cfg_mod
from tests.problems._helpers import build_element_dofmap, rect_mesh


class _FakeIndexMap:
    def __init__(self, size_local: int, num_ghosts: int = 0) -> None:
        self.size_local = int(size_local)
        self.num_ghosts = int(num_ghosts)
        self.local_range = (0, int(size_local))
        self.ghosts = np.arange(int(size_local), int(size_local) + int(num_ghosts), dtype=np.int64)


class _FakeComm:
    def __init__(self, size: int = 1) -> None:
        self.size = int(size)
        self.rank = 0


class _FakeTopology:
    def __init__(self, tdim: int, n_owned_cells: int) -> None:
        self.dim = int(tdim)
        self._imap = _FakeIndexMap(n_owned_cells)

    def index_map(self, dim: int) -> _FakeIndexMap:
        return self._imap


class _FakeGeometry:
    def __init__(self, gdim: int) -> None:
        self.dim = int(gdim)


class _FakeMesh:
    def __init__(self, gdim: int, tdim: int, n_owned_cells: int, *, comm_size: int = 1) -> None:
        self.geometry = _FakeGeometry(gdim)
        self.topology = _FakeTopology(tdim, n_owned_cells)
        self.comm = _FakeComm(size=comm_size)


class _FakeDofMap:
    def __init__(self, dm_list: np.ndarray, bs: int, size_local: int, num_ghosts: int = 0) -> None:
        self.list = np.asarray(dm_list, dtype=np.int32)
        self.bs = int(bs)
        self.index_map = _FakeIndexMap(size_local, num_ghosts)


class _FakeSpace(ufl.FunctionSpace):
    def __init__(
        self,
        dom: ufl.Mesh,
        el: Any,
        msh: _FakeMesh,
        dm: np.ndarray,
        *,
        bs: int = 1,
        num_ghosts: int = 0,
    ) -> None:
        super().__init__(dom, el)
        self.mesh = msh
        n_total = int(dm.max()) + 1 if dm.size > 0 else 0
        self.dofmap = _FakeDofMap(dm, bs, size_local=n_total - num_ghosts, num_ghosts=num_ghosts)


class _FakeVecObj:
    def __init__(self, size: int) -> None:
        self.array = np.zeros(size, dtype=np.float64)

    def scatter_forward(self) -> None:
        return None


class _FakeFunction(ufl.Coefficient):
    def __init__(self, V: _FakeSpace) -> None:
        super().__init__(V)
        self.function_space = V
        n_tot = (V.dofmap.index_map.size_local + V.dofmap.index_map.num_ghosts) * V.dofmap.bs
        self.x = _FakeVecObj(n_tot)


def _make_space_2d(
    nx: int = 1,
    ny: int = 1,
    degree: int = 1,
    *,
    comm_size: int = 1,
    num_ghosts: int = 0,
) -> _FakeSpace:
    coords, cells = rect_mesh(nx, ny, "quadrilateral")
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    el = basix.ufl.element("Lagrange", "quadrilateral", degree)
    dm, _ = build_element_dofmap(coords, cells, el.basix_element)
    msh = _FakeMesh(2, 2, cells.shape[0], comm_size=comm_size)
    return _FakeSpace(dom, el, msh, dm, bs=1, num_ghosts=num_ghosts)


def test_pr4_exports_and_factory_pruning() -> None:
    assert hasattr(cdx, "TransientProblem")
    for removed in ("snes_problem", "block_snes_problem", "ts_problem"):
        assert not hasattr(cdx, removed), f"Legacy factory {removed} should be removed"
    for cls in (cdx.LinearProblem, cdx.NonlinearProblem, cdx.TransientProblem):
        assert hasattr(cls, "close")
        assert not hasattr(cls, "destroy")
        assert hasattr(cls, "solution_vec")
        assert hasattr(cls, "kernel_stats")
    for cls in (cdx.NonlinearProblem, cdx.TransientProblem):
        assert hasattr(cls, "coefficient_buffer")
        assert hasattr(cls, "mark_coefficients_dirty")
        assert hasattr(cls, "update_coefficients")


def test_resolve_newton_duplicate_knobs() -> None:
    n = cfg_mod.resolve_newton("newtonls", rtol=1e-8, atol=1e-10, max_it=20)
    assert n.method == "newtonls"
    assert n.rtol == 1e-8
    assert n.atol == 1e-10
    assert n.max_it == 20

    n2 = cfg_mod.resolve_newton(cdx.Newton("newtontr", rtol=1e-7), atol=1e-11, max_it=15)
    assert n2.method == "newtontr"
    assert n2.rtol == 1e-7
    assert n2.atol == 1e-11
    assert n2.max_it == 15

    with pytest.raises(ValueError, match="rtol"):
        cfg_mod.resolve_newton(cdx.Newton(rtol=1e-8), rtol=1e-9)
    with pytest.raises(ValueError, match="atol"):
        cfg_mod.resolve_newton(cdx.Newton(atol=1e-10), atol=1e-12)
    with pytest.raises(ValueError, match="max_it"):
        cfg_mod.resolve_newton(cdx.Newton(max_it=10), max_it=20)


def test_nonlinear_and_transient_fail_fast_guards() -> None:
    V = _make_space_2d()
    u = _FakeFunction(V)
    u_dot = _FakeFunction(V)
    c_fine = _FakeFunction(V)
    v = ufl.TestFunction(V)
    F = (1.0 + u * u) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    F_ts = (u_dot * v + (1.0 + u * u) * ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx
    P_fine = (1.0 + c_fine * c_fine) * ufl.inner(ufl.TrialFunction(V), v) * ufl.dx

    # Single-field NonlinearProblem guards
    with pytest.raises(ValueError, match="`J=` is only supported for blocked"):
        cdx.NonlinearProblem(F, u, J=[[None]])
    with pytest.raises(ValueError, match="FieldSplit"):
        cdx.NonlinearProblem(F, u, pc=cdx.FieldSplit())
    with pytest.raises(ValueError, match="rtol"):
        cdx.NonlinearProblem(F, u, solver=cdx.Newton(rtol=1e-8), rtol=1e-10)
    with pytest.raises(ValueError, match="pc"):
        cdx.NonlinearProblem(F, u, linear_solver=cdx.Krylov("gmres", pc="jacobi"), pc="none")
    with pytest.raises(ValueError, match="requires an assembled sparse matrix"):
        cdx.NonlinearProblem(F, u, linear_solver="cg", pc="gamg")
    with pytest.raises(ValueError, match=r"P=.*PMG\(levels="):
        cdx.NonlinearProblem(F, u, pc=cdx.PMG())
    with pytest.raises(ValueError, match=r"P=.*PMG\(levels="):
        cdx.NonlinearProblem(F, u, P=P_fine, pc=cdx.PMG())

    # Blocked NonlinearProblem guards
    u0, u1 = _FakeFunction(V), _FakeFunction(V)
    F0 = ufl.inner(ufl.grad(u0), ufl.grad(v)) * ufl.dx + u1 * v * ufl.dx
    F1 = ufl.inner(ufl.grad(u1), ufl.grad(v)) * ufl.dx + u0 * v * ufl.dx
    with pytest.raises(ValueError, match="`P=` is not supported for blocked"):
        cdx.NonlinearProblem([F0, F1], [u0, u1], P=P_fine)
    with pytest.raises(ValueError, match="`cache_jacobian_data=True`"):
        cdx.NonlinearProblem([F0, F1], [u0, u1], cache_jacobian_data=True)
    with pytest.raises(ValueError, match="`mesh_gpu` is not supported for blocked"):
        cdx.NonlinearProblem([F0, F1], [u0, u1], mesh_gpu=object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="wrap it inside FieldSplit"):
        cdx.NonlinearProblem([F0, F1], [u0, u1], pc=cdx.PMG())
    with pytest.raises(ValueError, match="wrap it inside FieldSplit"):
        cdx.NonlinearProblem([F0, F1], [u0, u1], pc=cdx.BlockJacobi())
    with pytest.raises(NotImplementedError, match="BlockJacobi inside blocked"):
        cdx.NonlinearProblem(
            [F0, F1], [u0, u1], pc=cdx.FieldSplit(blocks=["block_jacobi", "jacobi"])
        )
    with pytest.raises(ValueError, match=r"P=.*PMG\(levels="):
        cdx.NonlinearProblem(
            [F0 + u0**3 * v * ufl.dx, F1],
            [u0, u1],
            pc=cdx.FieldSplit(blocks=[cdx.PMG(), "jacobi"]),
        )

    # TransientProblem guards
    with pytest.raises(NotImplementedError, match="BlockTSProblem"):
        cdx.TransientProblem([F_ts], [u], [u_dot])
    with pytest.raises(ValueError, match="FieldSplit"):
        cdx.TransientProblem(F_ts, u, u_dot, pc=cdx.FieldSplit())
    with pytest.raises(ValueError, match=r"P=.*PMG\(levels="):
        cdx.TransientProblem(F_ts, u, u_dot, pc=cdx.PMG())


def _install_fake_nl_ts_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reason: int = 2,
    snes_its: int = 3,
    ksp_its: int = 11,
    ts_steps: int = 4,
    ts_time: float = 0.2,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "options": {},
        "snes_setup_called": False,
        "ts_setup_called": False,
        "h2d_calls": 0,
        "d2h_calls": 0,
        "bc_apply_calls": 0,
        "dirty_calls": 0,
        "updated_coeffs": [],
        "prob_closed": 0,
        "pre_step_cb": None,
        "post_step_cb": None,
        "monitor_cb": None,
        "scatter_calls": 0,
    }

    class _FakeOptions(dict[str, Any]):
        pass

    opts_store = _FakeOptions()
    state["options"] = opts_store

    class _FakePC:
        def __init__(self) -> None:
            self._type = "jacobi"

        def setType(self, t: str) -> None:
            self._type = t

        def getType(self) -> str:
            return self._type

        def setUp(self) -> None:
            return None

        def setFromOptions(self) -> None:
            return None

        def setFieldSplitIS(self, *args: Any) -> None:
            return None

        def setFieldSplitType(self, t: Any) -> None:
            return None

        def getFieldSplitSubKSP(self) -> list[Any]:
            return []

    class _FakeKSP:
        def __init__(self) -> None:
            self._pc = _FakePC()

        def getPC(self) -> _FakePC:
            return self._pc

    class _FakeSNES:
        def __init__(self) -> None:
            self._ksp = _FakeKSP()
            self._prefix = ""

        def setOptionsPrefix(self, p: str) -> None:
            self._prefix = p

        def setUseEW(self, flag: bool) -> None:
            return None

        def setFromOptions(self) -> None:
            return None

        def setUp(self) -> None:
            state["snes_setup_called"] = True

        def getKSP(self) -> _FakeKSP:
            return self._ksp

        def solve(self, b: Any, x: Any) -> None:
            return None

        def getConvergedReason(self) -> int:
            return reason

        def getIterationNumber(self) -> int:
            return snes_its

        def getLinearSolveIterations(self) -> int:
            return ksp_its

        def getFunctionNorm(self) -> float:
            return 1e-12 if reason > 0 else 2.5

    class _FakeTS:
        def __init__(self) -> None:
            self._time = 0.0
            self._dt = 0.05
            self._max_time = 1.0
            self._max_steps = 10

        def setFromOptions(self) -> None:
            return None

        def setUp(self) -> None:
            state["ts_setup_called"] = True

        def setTime(self, t: float) -> None:
            self._time = float(t)

        def getTime(self) -> float:
            return ts_time

        def setTimeStep(self, dt: float) -> None:
            self._dt = float(dt)

        def setMaxTime(self, t: float) -> None:
            self._max_time = float(t)

        def setMaxSteps(self, n: int) -> None:
            self._max_steps = int(n)

        def setExactFinalTime(self, mode: Any) -> None:
            return None

        def setPreStep(self, cb: Any) -> None:
            state["pre_step_cb"] = cb

        def setPostStep(self, cb: Any) -> None:
            state["post_step_cb"] = cb

        def setMonitor(self, cb: Any) -> None:
            state["monitor_cb"] = cb

        def solve(self, x: Any) -> None:
            return None

        def getConvergedReason(self) -> int:
            return reason

        def getStepNumber(self) -> int:
            return ts_steps

        def getSNESIterations(self) -> int:
            return snes_its

        def getKSPIterations(self) -> int:
            return ksp_its

    class _FakeVec:
        def __init__(self, size: int = 4) -> None:
            self._size = size
            self._sub: list[_FakeVec] = []

        def getCUDAHandle(self, mode: str = "r") -> int:
            return 1

        def getType(self) -> str:
            return "seqcuda"

        def getLocalSize(self) -> int:
            return self._size

        def getNestSubVecs(self) -> list[_FakeVec]:
            if not self._sub:
                self._sub = [_FakeVec(2), _FakeVec(2)]
            return self._sub

        def destroy(self) -> None:
            return None

    class _FakeStream:
        def sync(self) -> None:
            return None

    class _FakeMeshGPU:
        def __init__(self) -> None:
            self.dtype = np.dtype(np.float64)
            self.device_id = 0
            self.num_bc_dofs = 0

        def close(self) -> None:
            return None

    class _FakeSNESProblem:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.snes = _FakeSNES()
            self._halo = None
            self._halos = [None, None]
            self._coeff_bufs_by_obj: dict[Any, Any] = {}
            self.p_mat = object()
            self.buf_sentinel = object()

        def create_vec(self) -> _FakeVec:
            return _FakeVec(4)

        def create_nest_vec(self) -> _FakeVec:
            return _FakeVec(4)

        def get_fieldsplit_is(self) -> tuple[object, object]:
            return (object(), object())

        def apply_bc_to_vec(self, vec: Any, *, t: float | None = None) -> None:
            state["bc_apply_calls"] += 1

        def get_coefficient_buffer(self, coeff: Any) -> Any:
            return self.buf_sentinel

        def mark_coefficients_dirty(self) -> None:
            state["dirty_calls"] += 1

        def update_coefficient(self, coeff: Any, val: Any, *, sync: bool = True) -> None:
            state["updated_coeffs"].append((coeff, val))

        def kernel_stats(self) -> dict[str, Any]:
            return {"res": SimpleNamespace(num_regs=16)}

        def close(self) -> None:
            state["prob_closed"] += 1

    class _FakeTSProblem(_FakeSNESProblem):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.ts = _FakeTS()
            self.ksp = self.snes.getKSP()
            self.shift = 20.0
            self.shift_constant = object()
            self._set_option_keys: list[str] = []

    class _FakeScatter:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            return None

        def global_to_local(self, vec: Any) -> _FakeVec:
            state["scatter_calls"] += 1
            return _FakeVec(6)

        def close(self) -> None:
            return None

    fake_petsc = SimpleNamespace(
        COMM_SELF=None,
        Options=lambda: opts_store,
        PC=SimpleNamespace(
            CompositeType=SimpleNamespace(
                ADDITIVE=0,
                MULTIPLICATIVE=1,
                SYMMETRIC_MULTIPLICATIVE=2,
                SCHUR=3,
            )
        ),
        TS=SimpleNamespace(ExactFinalTime=SimpleNamespace(MATCHSTEP=0, STEPOVER=1, INTERPOLATE=2)),
    )

    monkeypatch.setattr(sol_mod, "_import_petsc", lambda: fake_petsc)
    monkeypatch.setattr(cfg_mod, "_import_petsc", lambda: fake_petsc)
    monkeypatch.setattr(sol_mod, "petsc_scalar_type", lambda: "float64")
    monkeypatch.setattr(sol_mod, "get_petsc_stream", lambda: _FakeStream())
    monkeypatch.setattr(sol_mod, "mesh_for_extracted_forms", lambda *a, **kw: _FakeMeshGPU())
    monkeypatch.setattr(sol_mod, "SNESProblem", _FakeSNESProblem)
    monkeypatch.setattr(sol_mod, "BlockSNESProblem", _FakeSNESProblem)
    monkeypatch.setattr(sol_mod, "TSProblem", _FakeTSProblem)
    monkeypatch.setattr(sol_mod, "ForwardScatter", _FakeScatter)
    monkeypatch.setattr(
        sol_mod,
        "function_to_cuda_vec",
        lambda fn, vec=None: state.__setitem__("h2d_calls", state["h2d_calls"] + 1),
    )
    monkeypatch.setattr(
        sol_mod,
        "cuda_vec_to_function",
        lambda vec, fn, scatter_forward=True: state.__setitem__(
            "d2h_calls", state["d2h_calls"] + 1
        ),
    )
    return state


def test_nonlinear_problem_blocked_sync_telemetry_and_gpu_update(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    V_dist = _make_space_2d(comm_size=2, num_ghosts=2)
    u0, u1 = _FakeFunction(V_dist), _FakeFunction(V_dist)
    c_prev = _FakeFunction(V_dist)
    v = ufl.TestFunction(V_dist)
    F0 = (ufl.inner(ufl.grad(u0), ufl.grad(v)) + (u0 - c_prev) * v + u1 * v) * ufl.dx
    F1 = (ufl.inner(ufl.grad(u1), ufl.grad(v)) + u0 * v) * ufl.dx

    state = _install_fake_nl_ts_env(monkeypatch, reason=2, snes_its=3, ksp_its=11)
    with cdx.NonlinearProblem(
        [F0, F1],
        [u0, u1],
        solver=cdx.Newton(rtol=1e-9),
        linear_solver="gmres",
        pc=cdx.FieldSplit(kind="multiplicative", blocks=["jacobi", "jacobi"]),
        petsc_options={"snes_rtol": 1e-12},
        petsc_options_prefix="t_nlp_",
    ) as prob:
        prob.problem._coeff_bufs_by_obj[c_prev] = object()
        assert not state["snes_setup_called"]
        assert state["options"]["t_nlp_snes_rtol"] == "1e-12"
        assert state["options"]["t_nlp_fieldsplit_0_pc_jacobi_fixdiagonal"] == "false"
        assert state["options"]["t_nlp_fieldsplit_1_pc_jacobi_fixdiagonal"] == "false"

        prob.solve(sync=True)
        assert prob.result is not None and prob.result.converged
        assert prob.result.iterations == 3
        assert prob.result.nonlinear_iterations == 3
        assert prob.result.linear_iterations == 11
        assert prob.result.h2d_bytes > 0 and prob.result.d2h_bytes > 0

        # sync=False skips H->D and D->H while still calling apply_bc_to_vec
        bc_before = state["bc_apply_calls"]
        h2d_before, d2h_before = state["h2d_calls"], state["d2h_calls"]
        prob.solve(sync=False)
        assert state["bc_apply_calls"] == bc_before + 1
        assert state["h2d_calls"] == h2d_before
        assert state["d2h_calls"] == d2h_before
        assert prob.result.h2d_bytes == 0 and prob.result.d2h_bytes == 0

        # GPU->GPU coefficient update triggers MPI ForwardScatter on owned vec
        src_vec = prob.solution_vec(0)
        assert src_vec is not prob.solution_vec(1)
        prob.update_coefficients({c_prev: src_vec})
        assert state["scatter_calls"] == 1
        assert len(state["updated_coeffs"]) == 1
        assert prob.coefficient_buffer(c_prev) is prob.problem.buf_sentinel
        prob.mark_coefficients_dirty()
        assert state["dirty_calls"] == 1
        assert "res" in prob.kernel_stats()

    prob.close()
    assert state["prob_closed"] == 1
    assert "t_nlp_snes_rtol" not in state["options"]


def test_transient_problem_hooks_sync_and_convergence_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    V = _make_space_2d()
    u, u_dot = _FakeFunction(V), _FakeFunction(V)
    v = ufl.TestFunction(V)
    F = (u_dot * v + ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx

    state = _install_fake_nl_ts_env(
        monkeypatch, reason=2, snes_its=5, ksp_its=19, ts_steps=4, ts_time=0.2
    )
    cb_pre = lambda ts: None  # noqa: E731
    cb_post = lambda ts: None  # noqa: E731
    cb_mon = lambda ts, i, t, x: None  # noqa: E731

    with cdx.TransientProblem(
        F,
        u,
        u_dot,
        method="bdf2",
        pre_step=cb_pre,
        petsc_options={"ksp_rtol": 1e-6},
        petsc_options_prefix="t_tp_",
    ) as prob:
        assert not state["ts_setup_called"]
        assert state["pre_step_cb"] is cb_pre
        assert state["options"]["t_tp_pc_jacobi_fixdiagonal"] == "false"
        assert state["options"]["t_tp_ksp_rtol"] == "1e-06"

        prob.set_post_step(cb_post)
        prob.set_monitor(cb_mon)
        assert state["post_step_cb"] is cb_post
        assert state["monitor_cb"] is cb_mon

        with pytest.raises(ValueError, match="t_end"):
            prob.solve()

        prob.solve(t0=0.0, t_end=0.2, dt=0.05, sync=False)
        assert state["h2d_calls"] == 0 and state["d2h_calls"] == 0
        assert prob.result is not None and prob.result.converged
        assert prob.result.iterations == 4
        assert prob.result.nonlinear_iterations == 5
        assert prob.result.linear_iterations == 19
        assert prob.result.final_time == pytest.approx(0.2)
        assert prob.result.h2d_bytes == 0 and prob.result.d2h_bytes == 0
        assert prob.solution_vec() is prob.u_vec
        with pytest.raises(ValueError, match="must be None"):
            prob.solution_vec(0)

    prob.close()
    assert state["prob_closed"] == 1
    assert "t_tp_ksp_rtol" not in state["options"]

    # ConvergenceError populates prob.result before raising
    _install_fake_nl_ts_env(monkeypatch, reason=-3, snes_its=2, ksp_its=8, ts_steps=1, ts_time=0.05)
    with cdx.TransientProblem(F, u, u_dot, method="bdf1") as prob_fail:
        with pytest.raises(cdx.ConvergenceError) as exc_info:
            prob_fail.solve(dt=0.05, max_steps=2)
        assert prob_fail.result is not None
        assert not prob_fail.result.converged
        assert exc_info.value.result is prob_fail.result
        prob_fail.solve(dt=0.05, max_steps=2, check_convergence=False)
