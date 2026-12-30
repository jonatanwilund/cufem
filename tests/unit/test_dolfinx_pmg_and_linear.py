"""CPU-only unit tests for PR 3: auto-derived PMG helpers, LinearProblem, and evaluators."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import basix.ufl
import numpy as np
import pytest
import ufl

import cufem.dolfinx as cdx
from cufem.dolfinx import _pmg
from cufem.dolfinx import evaluators as ev_mod
from cufem.dolfinx import solvers as sol_mod
from cufem.petsc import config as cfg_mod
from tests.problems._helpers import build_element_dofmap, rect_mesh


class _FakeIndexMap:
    def __init__(self, size_local: int, num_ghosts: int = 0) -> None:
        self.size_local = int(size_local)
        self.num_ghosts = int(num_ghosts)


class _FakeComm:
    def __init__(self, size: int = 1, rank: int = 0) -> None:
        self.size = int(size)
        self.rank = int(rank)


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
    def __init__(
        self,
        dm_list: np.ndarray,
        bs: int,
        size_local: int,
        num_ghosts: int = 0,
    ) -> None:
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
        coords: np.ndarray,
        *,
        bs: int = 1,
        num_ghosts: int = 0,
        ghost_fill_indices: tuple[int, ...] = (),
    ) -> None:
        super().__init__(dom, el)
        self.mesh = msh
        n_total = int(dm.max()) + 1 if dm.size > 0 else 0
        self.dofmap = _FakeDofMap(dm, bs, size_local=n_total - num_ghosts, num_ghosts=num_ghosts)
        self._coords = coords
        self.scatter_calls = 0
        self._ghost_fill_indices = ghost_fill_indices

    def tabulate_dof_coordinates(self) -> np.ndarray:
        out = np.zeros((self._coords.shape[0], 3), dtype=np.float64)
        out[:, : self._coords.shape[1]] = self._coords
        return out

    def scatter_forward_array(self, mask: np.ndarray) -> np.ndarray:
        self.scatter_calls += 1
        out = np.array(mask, dtype=bool, copy=True)
        for idx in self._ghost_fill_indices:
            out[idx] = True
        return out


class _FakeBC:
    def __init__(self, dofs: np.ndarray) -> None:
        self._dofs = np.asarray(dofs, dtype=np.int32).ravel()
        self.g = 0.0

    def dof_indices(self) -> tuple[np.ndarray, int]:
        return self._dofs, int(self._dofs.size)

    def set(self, arr: np.ndarray) -> None:
        arr[self._dofs] = 0.0


def _make_fake_space_2d(
    nx: int,
    ny: int,
    degree: int,
    *,
    shape: tuple[int, ...] = (),
    comm_size: int = 1,
    num_ghosts: int = 0,
    ghost_fill_indices: tuple[int, ...] = (),
) -> tuple[_FakeSpace, np.ndarray, np.ndarray]:
    coords, cells = rect_mesh(nx, ny, "quadrilateral")
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    el_sc = basix.ufl.element("Lagrange", "quadrilateral", degree)
    dm, dof_coords = build_element_dofmap(coords, cells, el_sc.basix_element)
    el = basix.ufl.element("Lagrange", "quadrilateral", degree, shape=shape) if shape else el_sc
    bs = int(np.prod(shape)) if shape else 1
    msh = _FakeMesh(2, 2, cells.shape[0], comm_size=comm_size)
    return (
        _FakeSpace(
            dom,
            el,
            msh,
            dm,
            dof_coords,
            bs=bs,
            num_ghosts=num_ghosts,
            ghost_fill_indices=ghost_fill_indices,
        ),
        coords,
        cells,
    )


def _make_fake_space_3d(nx: int, ny: int, nz: int, degree: int, shape: tuple[int, ...] = ()) -> Any:
    xs = np.linspace(0.0, 1.0, nx + 1)
    ys = np.linspace(0.0, 1.0, ny + 1)
    zs = np.linspace(0.0, 1.0, nz + 1)
    gx, gy, gz = np.meshgrid(xs, ys, zs, indexing="ij")
    coords = np.column_stack([gx.ravel(), gy.ravel(), gz.ravel()])

    def _vid(i: int, j: int, k: int) -> int:
        return (i * (ny + 1) + j) * (nz + 1) + k

    cells = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                cells.append(
                    [
                        _vid(i, j, k),
                        _vid(i + 1, j, k),
                        _vid(i, j + 1, k),
                        _vid(i + 1, j + 1, k),
                        _vid(i, j, k + 1),
                        _vid(i + 1, j, k + 1),
                        _vid(i, j + 1, k + 1),
                        _vid(i + 1, j + 1, k + 1),
                    ]
                )
    cells_arr = np.asarray(cells, dtype=np.int32)
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 1, shape=(3,)))
    el_sc = basix.ufl.element("Lagrange", "hexahedron", degree)
    dm, dof_coords = build_element_dofmap(coords, cells_arr, el_sc.basix_element)
    el = basix.ufl.element("Lagrange", "hexahedron", degree, shape=shape) if shape else el_sc
    bs = int(np.prod(shape)) if shape else 1
    msh = _FakeMesh(3, 3, cells_arr.shape[0])
    return _FakeSpace(dom, el, msh, dm, dof_coords, bs=bs)


def test_exports_and_removed_legacy_symbols() -> None:
    """PR 3 exports all 11 petsc configs/results and removes p_multigrid."""
    for name in (
        "Krylov",
        "Newton",
        "BDF",
        "TimeMethod",
        "Smoother",
        "BlockJacobi",
        "PMG",
        "FieldSplit",
        "Nullspace",
        "SolveResult",
        "ConvergenceError",
        "assemble_coarse_matrix",
    ):
        assert hasattr(cdx, name), f"Missing export {name}"
    assert not hasattr(cdx, "p_multigrid")
    assert not hasattr(cdx.CompiledVector, "sync_constants")
    assert not hasattr(cdx.CompiledVector, "sync_coefficients")
    assert not hasattr(cdx.CompiledScalar, "sync_constants")
    assert not hasattr(cdx.CompiledScalar, "sync_coefficients")


def test_resolve_pmg_degrees() -> None:
    assert _pmg._resolve_pmg_degrees(2, "auto") == (1, 2)
    assert _pmg._resolve_pmg_degrees(3, "auto") == (1, 3)
    assert _pmg._resolve_pmg_degrees(4, "auto") == (1, 2, 4)
    assert _pmg._resolve_pmg_degrees(5, (1, 3, 5)) == (1, 3, 5)
    with pytest.raises(ValueError, match="degree >= 2"):
        _pmg._resolve_pmg_degrees(1, "auto")
    with pytest.raises(ValueError, match="at least 2"):
        _pmg._resolve_pmg_degrees(3, (3,))
    with pytest.raises(ValueError, match="strictly increasing"):
        _pmg._resolve_pmg_degrees(4, (1, 3, 3, 4))
    with pytest.raises(ValueError, match="must match"):
        _pmg._resolve_pmg_degrees(4, (1, 2, 3))


def test_derive_coarse_element_and_form() -> None:
    V_fine, _, _ = _make_fake_space_2d(2, 2, 3, shape=(2,))
    V_coarse, _, _ = _make_fake_space_2d(2, 2, 1, shape=(2,))
    el_c = _pmg.derive_coarse_element(V_fine, 1)
    assert el_c.reference_value_shape == (2,)
    assert el_c.sub_elements[0].basix_element.degree == 1
    assert (
        el_c.sub_elements[0].basix_element.lagrange_variant
        == V_fine.ufl_element().sub_elements[0].basix_element.lagrange_variant
    )

    u, v = ufl.TrialFunction(V_fine), ufl.TestFunction(V_fine)
    kappa = ufl.Constant(V_fine.ufl_domain())
    a_fine = kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    a_coarse = _pmg.derive_coarse_form(a_fine, V_coarse)
    args = a_coarse.arguments()
    assert len(args) == 2
    assert args[0].ufl_function_space() is V_coarse
    assert args[1].ufl_function_space() is V_coarse
    assert a_coarse.constants() == a_fine.constants()

    with pytest.raises(ValueError, match="bilinear form"):
        _pmg.derive_coarse_form(ufl.dot(ufl.as_vector([1.0, 0.0]), v) * ufl.dx, V_coarse)


def test_project_coarse_bc_dofs_clamped_q2_q3_and_roller_mpi() -> None:
    # 1. Empty BCs short-circuit
    V_q2, _, _ = _make_fake_space_2d(2, 2, 2)
    V_q1, _, _ = _make_fake_space_2d(2, 2, 1)
    assert _pmg.project_coarse_bc_dofs(V_q2, V_q1, []).size == 0

    # 2. Clamped Q2 -> Q1 matches exact boundary vertices
    pts_f = V_q2._coords
    bd_f = (
        (pts_f[:, 0] < 1e-12)
        | (pts_f[:, 0] > 1.0 - 1e-12)
        | (pts_f[:, 1] < 1e-12)
        | (pts_f[:, 1] > 1.0 - 1e-12)
    )
    proj = _pmg.project_coarse_bc_dofs(V_q2, V_q1, [_FakeBC(np.flatnonzero(bd_f))])
    pts_c = V_q1._coords
    bd_c = np.flatnonzero(
        (pts_c[:, 0] < 1e-12)
        | (pts_c[:, 0] > 1.0 - 1e-12)
        | (pts_c[:, 1] < 1e-12)
        | (pts_c[:, 1] > 1.0 - 1e-12)
    )
    np.testing.assert_array_equal(proj, bd_c)

    # 3. Clamped Q3 -> Q2: interior edge DOFs touching boundary corners remain FREE
    V_q3, _, _ = _make_fake_space_2d(2, 2, 3)
    pts_3 = V_q3._coords
    bd_3 = (
        (pts_3[:, 0] < 1e-12)
        | (pts_3[:, 0] > 1.0 - 1e-12)
        | (pts_3[:, 1] < 1e-12)
        | (pts_3[:, 1] > 1.0 - 1e-12)
    )
    proj_2 = _pmg.project_coarse_bc_dofs(V_q3, V_q2, [_FakeBC(np.flatnonzero(bd_3))])
    pts_2 = V_q2._coords
    bd_2 = np.flatnonzero(
        (pts_2[:, 0] < 1e-12)
        | (pts_2[:, 0] > 1.0 - 1e-12)
        | (pts_2[:, 1] < 1e-12)
        | (pts_2[:, 1] > 1.0 - 1e-12)
    )
    np.testing.assert_array_equal(proj_2, bd_2)

    # 4. Vector Q2 -> Q1 roller BC (u_y = 0 on y = 0, u_x free)
    V_v2, _, _ = _make_fake_space_2d(2, 2, 2, shape=(2,))
    V_v1, _, _ = _make_fake_space_2d(2, 2, 1, shape=(2,))
    y0_nodes_f = np.flatnonzero(V_v2._coords[:, 1] < 1e-12)
    roller_dofs_f = 2 * y0_nodes_f + 1
    proj_v = _pmg.project_coarse_bc_dofs(V_v2, V_v1, [_FakeBC(roller_dofs_f)])
    y0_nodes_c = np.flatnonzero(V_v1._coords[:, 1] < 1e-12)
    np.testing.assert_array_equal(proj_v, 2 * y0_nodes_c + 1)
    assert np.all(proj_v % 2 == 1)

    # 5. Simulated MPI ghost sync runs even when rank has 0 local BC DOFs
    corner_idx = int(np.flatnonzero((pts_f[:, 0] < 1e-12) & (pts_f[:, 1] < 1e-12))[0])
    V_f_mpi, _, _ = _make_fake_space_2d(2, 2, 2, comm_size=2, ghost_fill_indices=(corner_idx,))
    V_c_mpi, _, _ = _make_fake_space_2d(2, 2, 1, comm_size=2)
    proj_mpi = _pmg.project_coarse_bc_dofs(V_f_mpi, V_c_mpi, [_FakeBC(np.empty(0, dtype=np.int32))])
    assert V_f_mpi.scatter_calls == 1
    assert V_c_mpi.scatter_calls == 1
    assert proj_mpi.size == 1


def test_build_rigid_body_modes() -> None:
    V_2d, _, _ = _make_fake_space_2d(2, 2, 1, shape=(2,))
    modes_2d = _pmg.build_rigid_body_modes(V_2d)
    assert len(modes_2d) == 3
    mat_2d = np.vstack([m.x.array for m in modes_2d])
    assert np.linalg.matrix_rank(mat_2d) == 3
    pts2 = V_2d._coords
    np.testing.assert_allclose(modes_2d[2].x.array[0::2], -pts2[:, 1])
    np.testing.assert_allclose(modes_2d[2].x.array[1::2], pts2[:, 0])

    V_3d = _make_fake_space_3d(1, 1, 1, 1, shape=(3,))
    modes_3d = _pmg.build_rigid_body_modes(V_3d)
    assert len(modes_3d) == 6
    mat_3d = np.vstack([m.x.array for m in modes_3d])
    assert np.linalg.matrix_rank(mat_3d) == 6

    V_sc, _, _ = _make_fake_space_2d(1, 1, 1)
    with pytest.raises(ValueError, match="rigid_body"):
        _pmg.build_rigid_body_modes(V_sc)

    V_bad, _, _ = _make_fake_space_2d(1, 1, 1, shape=(3,))
    with pytest.raises(ValueError, match="rigid_body"):
        _pmg.build_rigid_body_modes(V_bad)


def _install_fake_linear_env(
    monkeypatch: pytest.MonkeyPatch,
    *,
    reason: int = 2,
    iterations: int = 7,
) -> dict[str, Any]:
    state: dict[str, Any] = {
        "options": {},
        "ksp_setup_called": False,
        "ns_remove_calls": 0,
        "h2d_calls": 0,
        "d2h_calls": 0,
        "init_nonzero": None,
        "rhs_calls": 0,
        "solve_calls": 0,
        "last_apply_bc_mask": None,
        "shell_closed": 0,
    }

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
            self._prefix = ""

        def create(self, comm: Any = None) -> _FakeKSP:
            return self

        def setOperators(self, A: Any, P: Any) -> None:
            return None

        def setOptionsPrefix(self, p: str) -> None:
            self._prefix = p

        def setFromOptions(self) -> None:
            return None

        def setUp(self) -> None:
            state["ksp_setup_called"] = True

        def getPC(self) -> _FakePC:
            return self._pc

        def setInitialGuessNonzero(self, flag: bool) -> None:
            state["init_nonzero"] = bool(flag)

        def solve(self, b: Any, x: Any) -> None:
            state["solve_calls"] += 1

        def getConvergedReason(self) -> int:
            return reason

        def getIterationNumber(self) -> int:
            return iterations

        def getResidualNorm(self) -> float:
            return 1e-12 if reason > 0 else 1.5

        def destroy(self) -> None:
            return None

    class _FakeVec:
        def __init__(self, size: int = 4) -> None:
            self._size = size
            self._destroyed = False

        def set(self, val: float) -> None:
            return None

        def getLocalSize(self) -> int:
            return self._size

        def getNestSubVecs(self) -> list[_FakeVec]:
            return [_FakeVec(2), _FakeVec(2)]

        def duplicate(self) -> _FakeVec:
            return _FakeVec(self._size)

        def copy(self, dst: _FakeVec) -> None:
            return None

        def destroy(self) -> None:
            self._destroyed = True

    class _FakeNS:
        def remove(self, b: Any) -> None:
            state["ns_remove_calls"] += 1

    class _FakeOptions(dict[str, Any]):
        pass

    opts_store = _FakeOptions()
    state["options"] = opts_store

    fake_petsc = SimpleNamespace(
        COMM_SELF=None,
        KSP=_FakeKSP,
        Options=lambda: opts_store,
        PC=SimpleNamespace(
            CompositeType=SimpleNamespace(
                ADDITIVE=0,
                MULTIPLICATIVE=1,
                SYMMETRIC_MULTIPLICATIVE=2,
                SCHUR=3,
            )
        ),
    )

    class _FakeStream:
        def sync(self) -> None:
            return None

    class _FakeMeshGPU:
        def __init__(self) -> None:
            self.dtype = np.dtype(np.float64)
            self.device_id = 0
            self.d_bc_mask = None
            self.d_bc_values = None
            self.num_bc_dofs = 0

        def close(self) -> None:
            return None

    class _FakeShell:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.mat = object()
            self.p_mat = self.mat
            self.p_shell = None
            self._row_halo = None
            self._coeff_bufs_by_obj: dict[Any, Any] = {}
            self._constants_buffer = None
            self.sub_shells = [[None, None], [None, None]]

        def create_vecs(self) -> tuple[_FakeVec, _FakeVec]:
            return _FakeVec(), _FakeVec()

        def create_nest_vec(self) -> _FakeVec:
            return _FakeVec()

        def get_fieldsplit_is(self) -> tuple[object, object]:
            return (object(), object())

        def set_nullspace(self, *args: Any, **kwargs: Any) -> _FakeNS:
            return _FakeNS()

        def set_near_nullspace(self, *args: Any, **kwargs: Any) -> _FakeNS:
            return _FakeNS()

        def mark_coefficients_dirty(self) -> None:
            return None

        def kernel_stats(self) -> dict[str, Any]:
            return {}

        def close(self) -> None:
            state["shell_closed"] += 1

    class _FakeOp:
        def __init__(self) -> None:
            self.form_spec = SimpleNamespace(coefficients=(), constants=())

        def apply_device(self, *args: Any, **kwargs: Any) -> None:
            state["rhs_calls"] += 1
            state["last_apply_bc_mask"] = kwargs.get("apply_bc_mask")

    monkeypatch.setattr(sol_mod, "_import_petsc", lambda: fake_petsc)
    monkeypatch.setattr(cfg_mod, "_import_petsc", lambda: fake_petsc)
    monkeypatch.setattr(sol_mod, "petsc_scalar_type", lambda: "float64")
    monkeypatch.setattr(sol_mod, "get_petsc_stream", lambda: _FakeStream())
    monkeypatch.setattr(sol_mod, "mesh_for_extracted_forms", lambda *a, **kw: _FakeMeshGPU())
    monkeypatch.setattr(sol_mod, "MatShell", _FakeShell)
    monkeypatch.setattr(sol_mod, "BlockMatShell", _FakeShell)
    monkeypatch.setattr(sol_mod, "compile_form", lambda *a, **kw: _FakeOp())
    monkeypatch.setattr(
        sol_mod,
        "petsc_vec_buffer",
        lambda v, mode="r": __import__("contextlib").nullcontext(object()),
    )

    def _fake_fn_to_vec(fn: Any, vec: Any = None) -> None:
        state["h2d_calls"] += 1

    def _fake_vec_to_fn(vec: Any, fn: Any, scatter_forward: bool = True) -> None:
        state["d2h_calls"] += 1

    monkeypatch.setattr(sol_mod, "function_to_cuda_vec", _fake_fn_to_vec)
    monkeypatch.setattr(sol_mod, "cuda_vec_to_function", _fake_vec_to_fn)
    return state


def test_linear_problem_validation_and_guards() -> None:
    V, _, _ = _make_fake_space_2d(1, 1, 1)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = 1.0 * v * ufl.dx

    # Duplicate-knob check
    with pytest.raises(ValueError, match="rtol"):
        cdx.LinearProblem(a, L, solver=cdx.Krylov("cg", rtol=1e-8), rtol=1e-10)

    # CG + iterative FieldSplit rejected
    with pytest.raises(ValueError, match="incompatible with CG"):
        cdx.LinearProblem(
            [[a, None], [None, a]],
            [L, L],
            solver="cg",
            pc=cdx.FieldSplit(blocks=[cdx.Krylov("cg", pc="jacobi"), "jacobi"]),
        )

    # FieldSplit on single-field rejected
    with pytest.raises(ValueError, match="only valid for blocked"):
        cdx.LinearProblem(a, L, pc=cdx.FieldSplit())

    # PMG directly on blocked rejected
    with pytest.raises(ValueError, match="wrap it inside FieldSplit"):
        cdx.LinearProblem([[a, None], [None, a]], [L, L], pc=cdx.PMG())

    # mesh_gpu on blocked rejected
    with pytest.raises(ValueError, match="mesh_gpu is not supported"):
        cdx.LinearProblem([[a, None], [None, a]], [L, L], mesh_gpu=object())  # type: ignore[arg-type]


def test_linear_problem_solve_semantics_nullspace_and_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    V, _, _ = _make_fake_space_2d(1, 1, 1)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    L = 1.0 * v * ufl.dx
    uh = _pmg._ModeFunction(V, np.zeros(4, dtype=np.float64))

    state = _install_fake_linear_env(monkeypatch, reason=2, iterations=5)
    with cdx.LinearProblem(
        a,
        L,
        u=uh,
        solver="cg",
        pc="jacobi",
        rtol=1e-8,
        nullspace="constant",
        petsc_options={"ksp_rtol": 1e-12},
        petsc_options_prefix="t_lp_",
    ) as prob:
        # No eager ksp.setUp(), petsc_options applied last
        assert not state["ksp_setup_called"]
        assert state["options"]["t_lp_ksp_rtol"] == "1e-12"
        assert state["options"]["t_lp_pc_jacobi_fixdiagonal"] == "false"

        # Normal solve calls assemble_rhs + nullspace.remove + sync
        prob.solve()
        assert state["rhs_calls"] == 1
        assert state["last_apply_bc_mask"] is False
        assert state["ns_remove_calls"] == 1
        assert state["d2h_calls"] == 1
        assert prob.result is not None and prob.result.converged
        assert prob.result.d2h_bytes == 4 * 8

        # sync=False, warm_start=True, assemble_rhs=False skips H->D, D->H, and RHS reassembly
        prob.solve(warm_start=True, sync=False, assemble_rhs=False)
        assert state["rhs_calls"] == 1
        assert state["ns_remove_calls"] == 1
        assert state["h2d_calls"] == 0
        assert state["d2h_calls"] == 1
        assert state["init_nonzero"] is True
        assert prob.result.h2d_bytes == 0
        assert prob.result.d2h_bytes == 0

        # solution_vec(block=...)
        assert prob.solution_vec() is prob.x_vec
        with pytest.raises(ValueError, match="must be None"):
            prob.solution_vec(0)

    # Idempotent close
    prob.close()
    assert state["shell_closed"] == 1
    assert "t_lp_ksp_rtol" not in state["options"]

    # ConvergenceError populates prob.result before raising and attaches err.result
    _install_fake_linear_env(monkeypatch, reason=-4, iterations=12)
    with cdx.LinearProblem(a, L, u=uh, solver="cg", pc="jacobi") as prob_fail:
        with pytest.raises(cdx.ConvergenceError) as exc_info:
            prob_fail.solve()
        assert prob_fail.result is not None
        assert not prob_fail.result.converged
        assert exc_info.value.result is prob_fail.result
        # check_convergence=False suppresses raising
        prob_fail.solve(check_convergence=False)


def test_compiled_vector_apply_bc_mask_no_mutation_and_idempotent_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    V, _, _ = _make_fake_space_2d(1, 1, 1)
    v = ufl.TestFunction(V)
    L = 1.0 * v * ufl.dx

    sentinel_mask = object()
    recorded: dict[str, Any] = {"apply_bc_mask": None, "closed": 0}

    class _FakeStream:
        def sync(self) -> None:
            return None

    class _FakeMeshGPU:
        dtype = np.dtype(np.float64)
        scalar_type = "float64"
        device_id = 0
        num_owned_total_dofs = 4
        total_dofs = 4
        block_size = 1
        d_bc_mask = sentinel_mask

        def close(self) -> None:
            recorded["closed"] += 1

    class _FakeOp:
        form_spec = SimpleNamespace(coefficients=(), constants=())

        def apply_device(self, mesh_gpu: Any, *args: Any, **kwargs: Any) -> None:
            assert mesh_gpu.d_bc_mask is sentinel_mask
            recorded["apply_bc_mask"] = kwargs.get("apply_bc_mask")

    class _FakeVec:
        def getCUDAHandle(self, mode: str = "r") -> int:
            return 1

        def getLocalSize(self) -> int:
            return 4

        def getType(self) -> str:
            return "seqcuda"

    monkeypatch.setattr(ev_mod, "get_petsc_stream", lambda: _FakeStream())
    monkeypatch.setattr(ev_mod, "compile_form", lambda *a, **kw: _FakeOp())
    monkeypatch.setattr(ev_mod, "validate_cuda_vec", lambda vec: None)
    monkeypatch.setattr(
        ev_mod,
        "petsc_vec_buffer",
        lambda v, mode="r": __import__("contextlib").nullcontext(object()),
    )

    mg = _FakeMeshGPU()
    with cdx.CompiledVector(L, mesh_gpu=mg) as ev:  # type: ignore[arg-type]
        ev.assemble(_FakeVec(), zero_bc_dofs=False)
        assert recorded["apply_bc_mask"] is False
        assert mg.d_bc_mask is sentinel_mask
        ev.assemble(_FakeVec(), zero_bc_dofs=True)
        assert recorded["apply_bc_mask"] is True
        assert mg.d_bc_mask is sentinel_mask
        ev.update_constants(None)
        ev.update_coefficients(None)
    ev.close()
    assert recorded["closed"] == 0  # externally owned mesh_gpu is not closed


def test_linear_problem_kernel_stats_dedupes_shared_pmg_fine_shell() -> None:
    """Shared fine-level PMG shells are reported once via LinearProblem.kernel_stats()."""
    from cufem.petsc.pmultigrid import PMultigrid

    class _FakeShell:
        def __init__(self, stats: dict[str, Any]) -> None:
            self._stats = stats

        def kernel_stats(self) -> dict[str, Any]:
            return dict(self._stats)

    class _FakeTransfer:
        def __init__(self, tag: str) -> None:
            self._tag = tag

        def kernel_stats(self) -> dict[str, Any]:
            return {"prolong": f"{self._tag}_p", "restrict": f"{self._tag}_r"}

    def _make_pmg(shells: list[Any], transfers: list[Any]) -> PMultigrid:
        p = object.__new__(PMultigrid)
        p.level_shells = shells
        p.transfers = transfers
        return p

    fine = _FakeShell({"action": "fine_a", "block_diag_asm": "fine_bj"})
    mid = _FakeShell({"action": "mid_a"})
    pmg_2 = _make_pmg([None, fine], [_FakeTransfer("t0")])
    pmg_3 = _make_pmg([None, mid, fine], [_FakeTransfer("t0"), _FakeTransfer("t1")])

    # Standalone PMG still reports all non-None level shells
    assert set(pmg_2.kernel_stats()) == {
        "level_1_action",
        "level_1_block_diag_asm",
        "transfer_0_prolong",
        "transfer_0_restrict",
    }

    # Single-field 2-level LinearProblem: fine shell once, no pmg_level_1_*
    lp2 = object.__new__(cdx.LinearProblem)
    lp2._is_blocked = False
    lp2.shell = fine  # type: ignore[assignment]
    lp2.p_shell = None
    lp2.rhs_op = None
    lp2._rhs_ops = []
    lp2._pmg = pmg_2
    lp2._fieldsplit_pmgs = {}
    assert set(lp2.kernel_stats()) == {
        "action",
        "block_diag_asm",
        "pmg_transfer_0_prolong",
        "pmg_transfer_0_restrict",
    }

    # Single-field 3-level LinearProblem: keeps intermediate level_1, excludes shared level_2
    lp3 = object.__new__(cdx.LinearProblem)
    lp3._is_blocked = False
    lp3.shell = fine  # type: ignore[assignment]
    lp3.p_shell = None
    lp3.rhs_op = None
    lp3._rhs_ops = []
    lp3._pmg = pmg_3
    lp3._fieldsplit_pmgs = {}
    assert set(lp3.kernel_stats()) == {
        "action",
        "block_diag_asm",
        "pmg_level_1_action",
        "pmg_transfer_0_prolong",
        "pmg_transfer_0_restrict",
        "pmg_transfer_1_prolong",
        "pmg_transfer_1_restrict",
    }

    # Blocked LinearProblem: excludes shared diagonal sub-shell from fieldsplit_0_pmg_*
    class _FakeBlockShell:
        def __init__(self, u_sh: Any) -> None:
            self.sub_shells = [[u_sh, None], [None, None]]
            self.p_shell = None

        def kernel_stats(self) -> dict[str, Any]:
            return {"block_00_action": "u_a", "block_00_block_diag_asm": "u_bj"}

    lp_blk = object.__new__(cdx.LinearProblem)
    lp_blk._is_blocked = True
    lp_blk.shell = _FakeBlockShell(fine)  # type: ignore[assignment]
    lp_blk.p_shell = None
    lp_blk.rhs_op = None
    lp_blk._rhs_ops = []
    lp_blk._pmg = None
    lp_blk._fieldsplit_pmgs = {0: pmg_2}
    assert set(lp_blk.kernel_stats()) == {
        "block_00_action",
        "block_00_block_diag_asm",
        "fieldsplit_0_pmg_transfer_0_prolong",
        "fieldsplit_0_pmg_transfer_0_restrict",
    }
