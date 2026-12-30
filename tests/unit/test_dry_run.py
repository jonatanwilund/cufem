"""CPU-only unit tests for cufc.generate_form_sources() and cufem.dolfinx dry_run mode."""

from __future__ import annotations

import subprocess
import sys
from typing import Any

import basix.ufl
import numpy as np
import pytest
import ufl

import cufem
import cufem.dolfinx as cdx
from cufem.cufc import generate_form_sources
from cufem.dolfinx._dry_run import (
    DryRunBuffer,
    DryRunMesh,
    DryRunReport,
    DryRunVec,
    resolve_device_mode,
)
from cufem.petsc.result import SolveResult
from tests.problems._helpers import build_element_dofmap, rect_mesh


class _FakeIndexMap:
    def __init__(self, size_local: int, num_ghosts: int = 0) -> None:
        self.size_local = int(size_local)
        self.num_ghosts = int(num_ghosts)
        self.local_range = (0, int(size_local))
        self.ghosts = np.arange(size_local, size_local + num_ghosts, dtype=np.int64)


class _FakeComm:
    def __init__(self, size: int = 1, rank: int = 0) -> None:
        self.size = int(size)
        self.rank = int(rank)

    def allreduce(self, val: int) -> int:
        return int(val)


class _FakeLinks:
    def __init__(self, data: list[list[int]]) -> None:
        self._data = data

    def links(self, idx: int) -> np.ndarray:
        return np.asarray(self._data[idx], dtype=np.int32)


class _FakeTopology:
    def __init__(
        self,
        tdim: int,
        n_owned_cells: int,
        *,
        n_ghost_cells: int = 0,
        facet_to_cell: list[list[int]] | None = None,
        cell_to_facet: list[list[int]] | None = None,
    ) -> None:
        self.dim = int(tdim)
        self._cell_imap = _FakeIndexMap(n_owned_cells, n_ghost_cells)
        self._facet_imap = _FakeIndexMap(len(facet_to_cell) if facet_to_cell else 0, 0)
        self._f_to_c = _FakeLinks(facet_to_cell or [])
        self._c_to_f = _FakeLinks(cell_to_facet or [])

    def index_map(self, dim: int) -> _FakeIndexMap:
        return self._cell_imap if dim == self.dim else self._facet_imap

    def create_entities(self, dim: int) -> None:
        del dim

    def create_connectivity(self, d0: int, d1: int) -> None:
        del d0, d1

    def connectivity(self, d0: int, d1: int) -> _FakeLinks:
        return self._f_to_c if d0 < d1 else self._c_to_f


class _FakeGeometry:
    def __init__(self, coords: np.ndarray, coord_dofmap: np.ndarray) -> None:
        self.dim = int(coords.shape[1])
        self.x = np.zeros((coords.shape[0], 3), dtype=coords.dtype)
        self.x[:, : self.dim] = coords
        self.dofmap = np.asarray(coord_dofmap, dtype=np.int32)


class _FakeMesh:
    def __init__(
        self,
        coords: np.ndarray,
        coord_dofmap: np.ndarray,
        tdim: int,
        *,
        comm_size: int = 1,
        n_ghost_cells: int = 0,
        facet_to_cell: list[list[int]] | None = None,
        cell_to_facet: list[list[int]] | None = None,
    ) -> None:
        self.geometry = _FakeGeometry(coords, coord_dofmap)
        n_owned = int(coord_dofmap.shape[0]) - n_ghost_cells
        self.topology = _FakeTopology(
            tdim,
            n_owned,
            n_ghost_cells=n_ghost_cells,
            facet_to_cell=facet_to_cell,
            cell_to_facet=cell_to_facet,
        )
        self.comm = _FakeComm(size=comm_size)


class _FakeDofMap:
    def __init__(self, dm_list: np.ndarray, bs: int, n_scalar_dofs: int) -> None:
        self.list = np.asarray(dm_list, dtype=np.int32)
        self.bs = int(bs)
        self.index_map = _FakeIndexMap(n_scalar_dofs, 0)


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
    ) -> None:
        super().__init__(dom, el)
        self.mesh = msh
        n_scalar = int(dm.max()) + 1 if dm.size > 0 else 0
        self.dofmap = _FakeDofMap(dm, bs, n_scalar)
        self._coords = coords

    def tabulate_dof_coordinates(self) -> np.ndarray:
        out = np.zeros((self._coords.shape[0], 3), dtype=np.float64)
        out[:, : self._coords.shape[1]] = self._coords
        return out


class _FakeVec:
    def __init__(self, array: np.ndarray) -> None:
        self.array = np.asarray(array, dtype=np.float64)

    def scatter_forward(self) -> None:
        return None


class _FakeFunction(ufl.Coefficient):
    def __init__(self, V: _FakeSpace, array: np.ndarray | None = None) -> None:
        super().__init__(V)
        self.function_space = V
        n_total = int(V.dofmap.index_map.size_local) * int(V.dofmap.bs)
        self.x = _FakeVec(np.zeros(n_total, dtype=np.float64) if array is None else array)


class _FakeConstant(ufl.Constant):
    def __init__(self, domain: ufl.Mesh, value: Any) -> None:
        arr = np.asarray(value, dtype=np.float64)
        super().__init__(domain, shape=arr.shape)
        self.value = arr


class _FakeBC:
    def __init__(self, V: _FakeSpace, dofs: list[int], val: float = 0.0) -> None:
        self.function_space = V
        self._dofs = np.asarray(dofs, dtype=np.int32)
        self.g = val

    def dof_indices(self) -> tuple[np.ndarray, int]:
        return self._dofs, int(self._dofs.size)

    def set(self, arr: np.ndarray) -> None:
        if self._dofs.size > 0:
            arr[self._dofs] = self.g


class _FakeMeshTags:
    def __init__(self, dim: int, values: dict[int, list[int]]) -> None:
        self.dim = int(dim)
        self._map = {int(k): np.asarray(v, dtype=np.int32) for k, v in values.items()}
        self.values = np.asarray(sorted(self._map.keys()), dtype=np.int32)

    def find(self, tag: int) -> np.ndarray:
        return self._map.get(int(tag), np.empty(0, dtype=np.int32))


def _make_quad_space(
    nx: int = 2,
    ny: int = 2,
    degree: int = 1,
    *,
    bs: int = 1,
    discontinuous: bool = False,
    comm_size: int = 1,
    n_ghost_cells: int = 0,
    domain: ufl.Mesh | None = None,
) -> tuple[ufl.Mesh, _FakeSpace]:
    coords, conn = rect_mesh(nx, ny, cell_type="quadrilateral")
    g_el = basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,))
    dom = domain if domain is not None else ufl.Mesh(g_el)
    f_to_c = [[0], [0, 1]] if conn.shape[0] >= 2 else [[0]]
    c_to_f = [[0, 1]] + ([[1]] * (conn.shape[0] - 1))
    msh = _FakeMesh(
        coords,
        conn,
        2,
        comm_size=comm_size,
        n_ghost_cells=n_ghost_cells,
        facet_to_cell=f_to_c,
        cell_to_facet=c_to_f,
    )
    if degree == 1 and not discontinuous:
        dm = conn.copy()
        dof_coords = coords
    else:
        el_s = basix.ufl.element("Lagrange", "quadrilateral", degree, discontinuous=discontinuous)
        dm, dof_coords = build_element_dofmap(coords, conn, el_s.basix_element)
    el = basix.ufl.element(
        "Lagrange",
        "quadrilateral",
        degree,
        discontinuous=discontinuous,
        shape=(bs,) if bs > 1 else (),
    )
    return dom, _FakeSpace(dom, el, msh, dm, dof_coords, bs=bs)


def _block_optional_deps(monkeypatch: pytest.MonkeyPatch) -> None:
    """Block petsc4py and cuda imports in the current process for strict isolation checks."""

    class _Blocker:
        def find_spec(self, fullname: str, path: Any, target: Any = None) -> Any:
            if fullname.split(".")[0] in ("petsc4py", "cuda"):
                raise ImportError(f"Blocked optional dependency '{fullname}'")
            return None

    blocker = _Blocker()
    monkeypatch.setattr(sys, "meta_path", [blocker, *sys.meta_path])
    for name in list(sys.modules):
        if name.split(".")[0] in ("petsc4py", "cuda"):
            monkeypatch.delitem(sys.modules, name, raising=False)


def test_import_isolation_without_petsc_or_cuda() -> None:
    code = """
import sys
class _Blocker:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in ("petsc4py", "cuda", "dolfinx", "mpi4py"):
            raise ImportError(f"Blocked {fullname}")
        return None
sys.meta_path.insert(0, _Blocker())
import cufem
import cufem.petsc
import cufem.dolfinx
from cufem.cufc import generate_form_sources
assert callable(generate_form_sources)
assert cufem.dolfinx.SolveResult(True, 0, 0, 0.0, dry_run=True).dry_run is True
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"stdout={proc.stdout}\nstderr={proc.stderr}"


def test_generate_form_sources_all_modes_without_cuda(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_optional_deps(monkeypatch)
    dom, V = _make_quad_space(degree=2)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    w = ufl.Coefficient(V)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx
    L = w * v * ufl.dx
    J = (ufl.inner(ufl.grad(w), ufl.grad(w)) + w * w) * ufl.dx
    a_facet = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx + u * v * ufl.ds + u("+") * v("-") * ufl.dS
    )

    for form, mode in (
        (a, "action"),
        (a, "diagonal"),
        (L, "residual"),
        (J, "scalar"),
    ):
        gks = generate_form_sources(form, mode=mode, device_info=None)
        assert len(gks) == 1
        assert "__global__" in gks[0].source
        assert gks[0].name

    gks_qd = generate_form_sources(a, mode="action", device_info=None, cache_jacobian_data=True)
    assert len(gks_qd) == 1
    assert gks_qd[0].qdata_setup is None or "__global__" in gks_qd[0].qdata_setup.source

    gks_multi = generate_form_sources(a_facet, mode="action", device_info=None)
    assert len(gks_multi) == 3
    assert {g.integral_type for g in gks_multi} == {"cell", "exterior_facet", "interior_facet"}

    _, Vv = _make_quad_space(degree=1, bs=2)
    uv, vv = ufl.TrialFunction(Vv), ufl.TestFunction(Vv)
    av = ufl.inner(ufl.grad(uv), ufl.grad(vv)) * ufl.dx
    gks_bd = generate_form_sources(av, mode="block_diagonal", device_info=None)
    assert len(gks_bd) == 1
    assert "__global__" in gks_bd[0].source
    assert hasattr(cufem, "generate_form_sources")


def test_device_resolution_precedence_and_fail_fast(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("CUFEM_DEVICE", raising=False)
    assert resolve_device_mode() == "cuda"
    assert resolve_device_mode("dry_run") == "dry_run"

    monkeypatch.setenv("CUFEM_DEVICE", "dry_run")
    assert resolve_device_mode() == "dry_run"
    assert resolve_device_mode("cuda") == "cuda"

    dry_mesh = DryRunMesh(
        np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]]),
        np.array([[0, 1, 2, 3]], dtype=np.int32),
        np.array([[0, 1, 2, 3]], dtype=np.int32),
    )
    monkeypatch.delenv("CUFEM_DEVICE", raising=False)
    assert resolve_device_mode(mesh_gpu=dry_mesh) == "dry_run"

    with pytest.raises(ValueError, match="DryRunMesh"):
        resolve_device_mode("cuda", mesh_gpu=dry_mesh)
    with pytest.raises(ValueError, match="MeshGPU"):
        resolve_device_mode("dry_run", mesh_gpu=object())
    with pytest.raises(ValueError, match="Invalid device"):
        resolve_device_mode("cpu")  # type: ignore[arg-type]

    monkeypatch.setenv("CUFEM_DEVICE", "dryrun")
    with pytest.raises(ValueError, match="Invalid CUFEM_DEVICE"):
        resolve_device_mode()

    monkeypatch.setenv("CUFEM_DEVICE", "dry_run")
    dom, V = _make_quad_space(degree=1)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    with pytest.raises(RuntimeError, match="mat_shell\\(\\)"):
        cdx.mat_shell(a)
    with pytest.raises(RuntimeError, match="block_mat_shell\\(\\)"):
        cdx.block_mat_shell([[a]], [V])


def test_mesh_from_dolfinx_dry_run_validations(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_optional_deps(monkeypatch)
    dom, V = _make_quad_space(degree=1)
    bc = _FakeBC(V, [0], val=1.0)
    with cdx.mesh_from_dolfinx(
        V,
        bcs=[bc],
        include_exterior_facets=True,
        include_interior_facets=True,
        cell_tags=_FakeMeshTags(2, {1: [0, 1]}),
        facet_tags=_FakeMeshTags(1, {10: [0]}),
        required_cell_tags=(1,),
        required_exterior_facet_tags=(10,),
        device="dry_run",
    ) as mesh_dr:
        assert isinstance(mesh_dr, DryRunMesh)
        assert mesh_dr.is_dry_run is True
        assert mesh_dr.num_bc_dofs == 1
        assert mesh_dr.num_exterior_facets >= 1
        with pytest.raises(RuntimeError, match="dry_run mode"):
            _ = mesh_dr.d_coords
        with pytest.raises(RuntimeError, match="dry_run mode"):
            _ = mesh_dr.d_bc_mask
        with pytest.raises(RuntimeError, match="dry_run mode"):
            _ = mesh_dr.stream
    mesh_dr.close()  # idempotent

    # Missing MeshTags still fails fast in dry_run
    with pytest.raises(ValueError, match="no cell_tags"):
        cdx.mesh_from_dolfinx(V, required_cell_tags=(99,), device="dry_run")

    # MPI dS without GhostMode.shared_facet still fails fast in dry_run
    _, V_mpi = _make_quad_space(degree=1, comm_size=2, n_ghost_cells=0)
    with pytest.raises(ValueError, match="GhostMode.shared_facet"):
        cdx.mesh_from_dolfinx(V_mpi, include_interior_facets=True, device="dry_run")


def test_linear_problem_single_and_blocked_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_optional_deps(monkeypatch)
    dom, V2 = _make_quad_space(degree=2)
    _, V1 = _make_quad_space(degree=1, domain=dom)
    u2, v2 = ufl.TrialFunction(V2), ufl.TestFunction(V2)
    u1, v1 = ufl.TrialFunction(V1), ufl.TestFunction(V1)
    alpha = _FakeConstant(dom, 2.0)
    kappa = _FakeFunction(V1, np.ones(V1.dofmap.index_map.size_local))
    uh = _FakeFunction(V2)
    bc = _FakeBC(V2, [0], val=1.0)

    a2 = alpha * kappa * ufl.inner(ufl.grad(u2), ufl.grad(v2)) * ufl.dx + u2 * v2 * ufl.dx
    L2 = v2 * ufl.dx
    a1 = alpha * ufl.inner(ufl.grad(u1), ufl.grad(v1)) * ufl.dx + u1 * v1 * ufl.dx

    with cdx.LinearProblem(
        a2,
        L2,
        bcs=[bc],
        u=uh,
        solver="fgmres",
        pc=cdx.PMG(levels=[(a1, V1), (a2, V2)], coarse="gamg", coarse_near_nullspace="constant"),
        device="dry_run",
    ) as prob:
        assert prob.is_dry_run is True
        assert prob.kernel_stats() == {}
        report = prob.dry_run_report()
        assert isinstance(report, DryRunReport)
        assert "action" in report.kernels
        assert "rhs" in report.kernels
        assert "pmg_transfer_0_1" in report.kernels
        assert "__global__" in report.sources["action"]
        assert "DryRunReport(LinearProblem" in report.summary()

        with pytest.raises(RuntimeError, match="LinearProblem.ksp"):
            _ = prob.ksp

        prob.update_constants({alpha: 3.0})
        prob.update_constants()
        prob.update_coefficients({kappa: np.full(kappa.x.array.size, 2.0)})
        prob.update_bcs([bc])
        prob.mark_coefficients_dirty()
        assert prob.sync_to_device() == 0
        assert prob.sync_to_host() == 0
        assert isinstance(prob.assemble_rhs(), DryRunVec)
        out_u = prob.solve(warm_start=True, sync=False)
        assert out_u is uh
        assert prob.result == SolveResult(
            converged=True,
            reason=0,
            iterations=0,
            solve_time=0.0,
            compile_time=prob.result.compile_time if prob.result else 0.0,
            residual_norm=0.0,
            linear_iterations=0,
            h2d_bytes=0,
            d2h_bytes=0,
            dry_run=True,
        )
        with pytest.raises(KeyError, match="Constant"):
            prob.update_constants({_FakeConstant(dom, 1.0): 2.0})
    prob.close()  # idempotent

    # Vector linear elasticity with BlockJacobi + rigid_body near-nullspace
    _, Vvec = _make_quad_space(degree=1, bs=2)
    uv, vv = ufl.TrialFunction(Vvec), ufl.TestFunction(Vvec)
    uh_v = _FakeFunction(Vvec)
    a_el = ufl.inner(ufl.sym(ufl.grad(uv)), ufl.sym(ufl.grad(vv))) * ufl.dx
    L_el = ufl.dot(ufl.as_vector([0.0, -1.0]), vv) * ufl.dx
    with cdx.LinearProblem(
        a_el,
        L_el,
        u=uh_v,
        solver="cg",
        pc=cdx.BlockJacobi(),
        near_nullspace="rigid_body",
        device="dry_run",
    ) as prob_el:
        rep_el = prob_el.dry_run_report()
        assert "fine_block_jacobi_invert" in rep_el.kernels
        assert prob_el.solve() is uh_v

    # Blocked LinearProblem (Stokes-like MatNest + FieldSplit + Nullspace)
    _, Vu = _make_quad_space(degree=2, bs=2, domain=dom)
    _, Vp = _make_quad_space(degree=1, bs=1, domain=dom)
    u_tr, p_tr = ufl.TrialFunction(Vu), ufl.TrialFunction(Vp)
    v_te, q_te = ufl.TestFunction(Vu), ufl.TestFunction(Vp)
    a00 = ufl.inner(ufl.grad(u_tr), ufl.grad(v_te)) * ufl.dx
    a01 = -p_tr * ufl.div(v_te) * ufl.dx
    a10 = -q_te * ufl.div(u_tr) * ufl.dx
    a_pm = p_tr * q_te * ufl.dx
    u_sol, p_sol = _FakeFunction(Vu), _FakeFunction(Vp)
    with cdx.LinearProblem(
        [[a00, a01], [a10, None]],
        [None, None],
        P=[[a00, None], [None, a_pm]],
        bcs=[[_FakeBC(Vu, [0, 1])], []],
        u=[u_sol, p_sol],
        solver="minres",
        pc=cdx.FieldSplit(
            kind="additive",
            blocks={"u": cdx.BlockJacobi(), "p": cdx.Krylov("cg", pc="jacobi", rtol=1e-7)},
        ),
        nullspace=cdx.Nullspace(constant_blocks=(False, True), transpose=True),
        device="dry_run",
    ) as prob_st:
        assert isinstance(prob_st.solution_vec(0), DryRunVec)
        assert isinstance(prob_st.solution_vec(1), DryRunVec)
        assert "fieldsplit_0_block_jacobi_invert" in prob_st.dry_run_report().kernels
        assert prob_st.solve() == [u_sol, p_sol]


def test_nonlinear_problem_single_and_blocked_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_optional_deps(monkeypatch)
    dom, V = _make_quad_space(degree=1)
    u = _FakeFunction(V)
    v = ufl.TestFunction(V)
    lam = _FakeConstant(dom, 1.0)
    aux = _FakeFunction(V)
    F = (1.0 + lam * u * u) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx - aux * v * ufl.dx

    with cdx.NonlinearProblem(
        F,
        u,
        solver=cdx.Newton("newtonls", rtol=1e-10),
        linear_solver=cdx.Krylov("cg", rtol=1e-9),
        pc=cdx.BlockJacobi(),
        cache_jacobian_data=True,
        device="dry_run",
    ) as prob:
        assert prob.is_dry_run is True
        assert prob.kernel_stats() == {}
        assert "residual" in prob.dry_run_report().kernels
        assert "jacobian_action" in prob.dry_run_report().kernels
        assert isinstance(prob.coefficient_buffer(aux), DryRunBuffer)
        called = False

        def _upd(snes: Any, it: int) -> None:
            nonlocal called
            called = True

        prob.set_update(_upd)
        with pytest.raises(TypeError, match="callable"):
            prob.set_update("bad")  # type: ignore[arg-type]
        with pytest.raises(RuntimeError, match="NonlinearProblem.snes"):
            _ = prob.snes
        with pytest.raises(RuntimeError, match="NonlinearProblem.ksp"):
            _ = prob.ksp
        prob.update_constants({lam: 2.0})
        prob.update_coefficients({aux: prob.solution_vec()})
        assert prob.solve(sync=False) is u
        assert called is False
        assert prob.result is not None and prob.result.dry_run is True
        assert prob.result.nonlinear_iterations == 0

    # Blocked Cahn-Hilliard-style GPU-resident loop
    c, mu = _FakeFunction(V), _FakeFunction(V)
    c_prev, mu_prev = _FakeFunction(V), _FakeFunction(V)
    q, v = ufl.TestFunction(V), ufl.TestFunction(V)
    F0 = (c - c_prev) * q * ufl.dx + 1e-3 * ufl.inner(ufl.grad(mu), ufl.grad(q)) * ufl.dx
    F1 = (
        mu * v * ufl.dx
        - (c**3 - c) * v * ufl.dx
        - 1e-2 * ufl.inner(ufl.grad(c), ufl.grad(v)) * ufl.dx
    )

    with cdx.NonlinearProblem(
        [F0, F1],
        [c, mu],
        bcs=[],
        solver=cdx.Newton("newtonls", rtol=1e-10),
        linear_solver=cdx.Krylov("gmres", rtol=1e-10),
        pc=cdx.FieldSplit(kind="multiplicative", blocks=["jacobi", "jacobi"]),
        device="dry_run",
    ) as prob_b:
        with pytest.raises(RuntimeError, match="get_fieldsplit_is"):
            prob_b.get_fieldsplit_is()
        assert prob_b.sync_to_device() == 0
        for _ in range(2):
            prob_b.solve(sync=False)
            prob_b.update_coefficients(
                {c_prev: prob_b.solution_vec(0), mu_prev: prob_b.solution_vec(1)}
            )
        assert prob_b.sync_to_host() == 0
        assert prob_b.result is not None and prob_b.result.dry_run is True


def test_transient_and_evaluators_sod_workflow_dry_run(monkeypatch: pytest.MonkeyPatch) -> None:
    _block_optional_deps(monkeypatch)
    dom, V_U = _make_quad_space(degree=1, bs=4)
    _, V_eps = _make_quad_space(degree=0, bs=1, discontinuous=True, domain=dom)
    U = _FakeFunction(V_U)
    U_dot = _FakeFunction(V_U)
    eps = _FakeFunction(V_eps)
    U_prev = _FakeFunction(V_U)
    lam_bc = _FakeConstant(dom, 1.2)
    shift_c = _FakeConstant(dom, 1.0)
    W = ufl.TestFunction(V_U)
    q_dg0 = ufl.TestFunction(V_eps)

    F_if = (
        ufl.inner(U_dot, W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))
    ) * ufl.dx + lam_bc * ufl.inner(U, W) * ufl.ds
    P_form = shift_c * ufl.inner(ufl.TrialFunction(V_U), W) * ufl.dx
    vol = ufl.CellVolume(dom)

    hook_called = False

    def _hook(*args: Any) -> None:
        nonlocal hook_called
        hook_called = True

    with (
        cdx.mesh_from_dolfinx(V_U, include_exterior_facets=True, device="dry_run") as m_u,
        cdx.mesh_from_dolfinx(V_eps, device="dry_run") as m_eps,
        cdx.TransientProblem(
            F_if,
            U,
            U_dot,
            P=P_form,
            shift_constant=shift_c,
            mesh_gpu=m_u,
            method=cdx.BDF(2, adapt="none"),
            solver=cdx.Newton("newtonls", rtol=1e-3, max_it=20, eisenstat_walker=True),
            linear_solver=cdx.Krylov("bcgs", rtol=1e-3),
            pc="jacobi",
        ) as prob,
        cdx.CompiledVector((vol / vol) * q_dg0 * ufl.dx, mesh_gpu=m_eps) as hk_eval,
        cdx.CompiledVector((U_prev[0] / vol) * q_dg0 * ufl.dx, mesh_gpu=m_eps) as eps_eval,
        cdx.CompiledScalar(U[0] * ufl.dx, mesh_gpu=m_u) as mass_eval,
    ):
        assert prob.is_dry_run is True
        assert hk_eval.is_dry_run is True
        assert mass_eval.is_dry_run is True
        assert prob.kernel_stats() == {}
        assert prob.shift == 1.0
        assert prob.shift_constant is shift_c
        assert "ifunction" in prob.dry_run_report().kernels
        assert "ijacobian_action" in prob.dry_run_report().kernels
        assert "p_action" in prob.dry_run_report().kernels

        for attr in ("ts", "snes", "ksp"):
            with pytest.raises(RuntimeError, match=f"TransientProblem.{attr}"):
                getattr(prob, attr)

        u_vec = prob.solution_vec()
        u_prev_vec = u_vec.duplicate()
        u_vec.copy(u_prev_vec)
        u_prev_vec.axpy(-1.0, u_vec)
        u_prev_vec.scale(0.5)
        u_prev_vec.zeroEntries()
        dg0_vec = hk_eval.create_vec()
        d_eps = prob.coefficient_buffer(eps)

        hk_eval.assemble(dg0_vec)
        _, h_min = dg0_vec.min()
        assert h_min == 0.0
        eps_eval.assemble(d_eps, coeffs={U_prev: u_vec})
        prob.mark_coefficients_dirty()
        assert mass_eval.evaluate(coeffs={U: u_vec}) == 0.0

        prob.set_pre_step(_hook)
        prob.set_post_step(_hook)
        prob.set_monitor(_hook)
        # dt=0.0 matches Sod when DryRunVec.min() returns (0, 0.0)
        assert prob.solve(t0=0.0, t_end=0.2, dt=0.0, exact_final_time=None, sync=False) is U
        assert hook_called is False
        assert prob.result is not None
        assert prob.result.converged is True
        assert prob.result.reason == 0
        assert prob.result.dry_run is True
        assert prob.result.final_time == 0.0

        # Mismatched DryRunVec/DryRunBuffer sizes fail fast
        with pytest.raises(ValueError, match="size"):
            hk_eval.assemble(u_vec)
        with pytest.raises(ValueError, match="DryRunBuffer"):
            eps_eval.assemble(DryRunBuffer(4, np.float64))

        u_prev_vec.destroy()
        dg0_vec.destroy()


def test_dry_run_report_raises_in_cuda_mode() -> None:
    lp = object.__new__(cdx.LinearProblem)
    lp._dry_run = False
    lp._dry_run_report = None
    with pytest.raises(RuntimeError, match="only available in dry_run mode"):
        lp.dry_run_report()
