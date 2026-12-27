"""GPU correctness and integration tests for the cufem.dolfinx adapter layer.

Uses exact-fidelity structural DOLFINx fakes (matching DOLFINx 0.9-0.11 Python object
protocols) so every adapter code path drives real cufem CUDA compilation, MeshGPU,
and PETSc VECCUDA solves even in environments without DOLFINx installed.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import basix.ufl
import numpy as np
import numpy.typing as npt
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

import cufem.dolfinx as cdx  # noqa: E402
from cufem import CompileOptions, MeshGPU  # noqa: E402
from cufem.petsc import MatShell, TSProblem  # noqa: E402
from tests.problems._helpers import (  # noqa: E402
    build_element_dofmap,
    extract_facets,
    rect_mesh,
    skip_unless_float64,
)

# ---------------------------------------------------------------------------
# Faithful DOLFINx structural test doubles (matching DOLFINx 0.9-0.11 API)
# ---------------------------------------------------------------------------


class FakeIndexMap:
    def __init__(
        self, size_local: int, num_ghosts: int = 0, local_start: int = 0, ghosts: Any = None
    ) -> None:
        self.size_local = int(size_local)
        self.num_ghosts = int(num_ghosts)
        self.local_range = (int(local_start), int(local_start) + int(size_local))
        self.ghosts = (
            np.asarray(ghosts, dtype=np.int64)
            if ghosts is not None
            else np.empty(0, dtype=np.int64)
        )


class FakeAdjacencyList:
    def __init__(self, adj: list[list[int]]) -> None:
        self._adj = [np.asarray(row, dtype=np.int32) for row in adj]
        offsets = [0]
        flat: list[int] = []
        for row in adj:
            flat.extend(int(x) for x in row)
            offsets.append(len(flat))
        self.array = np.asarray(flat, dtype=np.int32)
        self.offsets = np.asarray(offsets, dtype=np.int32)

    def links(self, idx: int) -> npt.NDArray[np.int32]:
        return self._adj[int(idx)]


class FakeTopology:
    def __init__(
        self,
        tdim: int,
        n_owned_cells: int,
        f_to_c: FakeAdjacencyList,
        c_to_f: FakeAdjacencyList,
        n_owned_facets: int,
    ) -> None:
        self.dim = tdim
        self._imaps = {
            tdim: FakeIndexMap(n_owned_cells),
            tdim - 1: FakeIndexMap(n_owned_facets),
        }
        self._conns = {
            (tdim - 1, tdim): f_to_c,
            (tdim, tdim - 1): c_to_f,
        }

    def create_entities(self, dim: int) -> None:
        return None

    def create_connectivity(self, d0: int, d1: int) -> None:
        return None

    def connectivity(self, d0: int, d1: int) -> FakeAdjacencyList:
        return self._conns[(d0, d1)]

    def index_map(self, dim: int) -> FakeIndexMap:
        return self._imaps[dim]


class FakeGeometry:
    def __init__(self, coords_2d_or_3d: npt.NDArray[np.float64], dofmap: npt.NDArray[np.int32]):
        self.dim = int(coords_2d_or_3d.shape[1])
        # DOLFINx always stores geometry.x as (N, 3), padding unused axes with zeros
        x3 = np.zeros((coords_2d_or_3d.shape[0], 3), dtype=coords_2d_or_3d.dtype)
        x3[:, : self.dim] = coords_2d_or_3d
        self.x = x3
        self.dofmap = np.asarray(dofmap, dtype=np.int32)


class FakeMesh:
    def __init__(
        self,
        coords: npt.NDArray[np.float64],
        cells: npt.NDArray[np.int32],
        cell_type: str,
        *,
        comm: Any | None = None,
        extra_ghost_cells: int = 0,
    ) -> None:
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        tdim = 2 if cell_type in ("triangle", "quadrilateral") else 3
        gdim = int(coords.shape[1])
        self._ufl_domain = ufl.Mesh(basix.ufl.element("Lagrange", cell_type, 1, shape=(gdim,)))

        n_owned_cells = int(cells.shape[0])
        geom_dm = (
            np.vstack([cells, cells[:extra_ghost_cells]]) if extra_ghost_cells > 0 else cells
        )
        self.geometry = FakeGeometry(coords, geom_dm)

        # Build exact facet topology from cell vertices
        ext_f, int_f = extract_facets(cells, cell_type)
        n_facets_per_cell = 3 if cell_type == "triangle" else 4
        c_to_f_rows: list[list[int]] = [[-1] * n_facets_per_cell for _ in range(n_owned_cells)]
        f_to_c_rows: list[list[int]] = []
        self._facet_midpoints: list[npt.NDArray[np.float64]] = []
        self._ext_facet_ids: list[int] = []
        self._int_facet_ids: list[int] = []

        # Helper to compute physical midpoint of a cell's local facet
        cell_b = (
            basix.CellType.triangle if cell_type == "triangle" else basix.CellType.quadrilateral
        )
        facet_verts = basix.cell.sub_entity_connectivity(cell_b)[tdim - 1]

        for c, lf in ext_f:
            fid = len(f_to_c_rows)
            f_to_c_rows.append([int(c)])
            c_to_f_rows[int(c)][int(lf)] = fid
            vids = cells[int(c), facet_verts[int(lf)][0]]
            self._facet_midpoints.append(coords[vids].mean(axis=0))
            self._ext_facet_ids.append(fid)

        for cp, lfp, cm, lfm in int_f:
            fid = len(f_to_c_rows)
            f_to_c_rows.append([int(cp), int(cm)])
            c_to_f_rows[int(cp)][int(lfp)] = fid
            c_to_f_rows[int(cm)][int(lfm)] = fid
            vids = cells[int(cp), facet_verts[int(lfp)][0]]
            self._facet_midpoints.append(coords[vids].mean(axis=0))
            self._int_facet_ids.append(fid)

        self.facet_midpoints = np.asarray(self._facet_midpoints, dtype=np.float64)
        self.cell_midpoints = coords[cells].mean(axis=1)
        self.topology = FakeTopology(
            tdim=tdim,
            n_owned_cells=n_owned_cells,
            f_to_c=FakeAdjacencyList(f_to_c_rows),
            c_to_f=FakeAdjacencyList(c_to_f_rows),
            n_owned_facets=len(f_to_c_rows),
        )

    def ufl_domain(self) -> ufl.Mesh:
        return self._ufl_domain


class FakeDofMap:
    def __init__(self, dm_list: npt.NDArray[np.int32], bs: int, n_owned_blocks: int) -> None:
        self.list = np.asarray(dm_list, dtype=np.int32)
        self.bs = int(bs)
        self.index_map = FakeIndexMap(n_owned_blocks)


class FakeFunctionSpace(ufl.FunctionSpace):
    def __init__(
        self,
        msh: FakeMesh,
        element: Any,
        dofmap: npt.NDArray[np.int32],
        dof_coords: npt.NDArray[np.float64],
        *,
        bs: int = 1,
        extra_ghost_cells: int = 0,
    ) -> None:
        super().__init__(msh.ufl_domain(), element)
        self.mesh = msh
        n_blocks = int(dofmap.max()) + 1 if dofmap.size > 0 else 0
        dm_full = (
            np.vstack([dofmap, dofmap[:extra_ghost_cells]]) if extra_ghost_cells > 0 else dofmap
        )
        self.dofmap = FakeDofMap(dm_full, bs=bs, n_owned_blocks=n_blocks)
        self._dof_coords = dof_coords

    def tabulate_dof_coordinates(self) -> npt.NDArray[np.float64]:
        out = np.zeros((self._dof_coords.shape[0], 3), dtype=np.float64)
        out[:, : self._dof_coords.shape[1]] = self._dof_coords
        return out


class FakeVector:
    def __init__(self, size: int, dtype: Any = np.float64) -> None:
        self.array = np.zeros(size, dtype=dtype)
        self.scatter_forward_calls = 0

    def scatter_forward(self) -> None:
        self.scatter_forward_calls += 1


class FakeFunction(ufl.Coefficient):
    def __init__(self, V: FakeFunctionSpace, dtype: Any = np.float64) -> None:
        super().__init__(V)
        self.function_space = V
        n_dofs = V.dofmap.index_map.size_local * V.dofmap.bs
        self.x = FakeVector(n_dofs, dtype=dtype)

    def interpolate(self, fn: Any) -> None:
        pts = self.function_space._dof_coords
        vals = np.asarray(fn(pts.T), dtype=self.x.array.dtype)
        if self.function_space.dofmap.bs == 1:
            self.x.array[:] = vals.ravel()
        else:
            # vals has shape (bs, n_nodes) -> interleaved (n_nodes * bs,)
            self.x.array[:] = vals.T.ravel()


class FakeConstant(ufl.Constant):
    def __init__(self, msh: FakeMesh, value: Any) -> None:
        arr = np.asarray(value, dtype=np.float64)
        super().__init__(msh.ufl_domain(), shape=arr.shape)
        self.value = arr


class FakeMeshTags:
    def __init__(self, dim: int, indices: npt.NDArray[np.int32], values: npt.NDArray[np.int32]):
        self.dim = int(dim)
        self.indices = np.asarray(indices, dtype=np.int32)
        self.values = np.asarray(values, dtype=np.int32)

    def find(self, tag: int) -> npt.NDArray[np.int32]:
        return self.indices[self.values == int(tag)]


class FakeDirichletBC:
    def __init__(self, value: Any, dofs: npt.NDArray[np.int32]) -> None:
        self.g = value
        self._dofs = np.asarray(dofs, dtype=np.int32).ravel()

    def dof_indices(self) -> tuple[npt.NDArray[np.int32], int]:
        return self._dofs, int(self._dofs.size)


class FakeMPIComm:
    def __init__(self, size: int = 2) -> None:
        self.size = size
        self.rank = 0

    def allreduce(self, val: float) -> float:
        return float(val) * self.size

    def bcast(self, obj: Any, root: int = 0) -> Any:
        return obj


def _make_space(
    msh: FakeMesh,
    cell_type: str,
    degree: int,
    *,
    discontinuous: bool = False,
    shape: tuple[int, ...] = (),
    extra_ghost_cells: int = 0,
) -> FakeFunctionSpace:
    gdim = msh.geometry.dim
    coords = msh.geometry.x[:, :gdim]
    n_cells = msh.topology.index_map(msh.topology.dim).size_local
    cells = msh.geometry.dofmap[:n_cells]
    el_sc = basix.ufl.element("Lagrange", cell_type, degree, discontinuous=discontinuous)
    dm, dof_coords = build_element_dofmap(coords, cells, el_sc.basix_element)
    el = (
        basix.ufl.element("Lagrange", cell_type, degree, shape=shape, discontinuous=discontinuous)
        if shape
        else el_sc
    )
    bs = int(np.prod(shape)) if shape else 1
    return FakeFunctionSpace(msh, el, dm, dof_coords, bs=bs, extra_ghost_cells=extra_ghost_cells)


# ---------------------------------------------------------------------------
# Prerequisite Core Tests (Vector Constants & MatShell coeff_dofmaps)
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.petsc
def test_vector_and_scalar_constants_flat_offsets(tmp_path: Path) -> None:
    """Verify vector + scalar ufl.Constants do not collide in MatShell or TSProblem."""
    skip_unless_float64()
    coords, cells = rect_mesh(6, 6, "quadrilateral")
    el_q1 = basix.ufl.element("Lagrange", "quadrilateral", 1)
    dm, _ = build_element_dofmap(coords, cells, el_q1.basix_element)
    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, el_q1)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    beta_c = ufl.Constant(dom, shape=(2,))
    sigma_c = ufl.Constant(dom)
    beta_val = np.array([1.7, -0.6], dtype=np.float64)
    sigma_val = 2.3

    a_const = (ufl.dot(beta_c, ufl.grad(u)) * v + sigma_c * u * v) * ufl.dx
    a_lit = (
        (beta_val[0] * ufl.grad(u)[0] + beta_val[1] * ufl.grad(u)[1]) * v + sigma_val * u * v
    ) * ufl.dx

    opts = CompileOptions(cache_dir=tmp_path)
    rng = np.random.default_rng(7)
    x_np = rng.standard_normal(int(dm.max()) + 1)

    with (
        MeshGPU(coords, cells, dm) as mesh,
        MatShell(
            a_const,
            mesh,
            constants=np.array([beta_val[0], beta_val[1], sigma_val]),
            compile_options=opts,
            warn_on_spills=False,
        ) as sh_c,
        MatShell(a_lit, mesh, compile_options=opts, warn_on_spills=False) as sh_l,
    ):
        x_v, y_c = sh_c.create_vecs()
        _, y_l = sh_l.create_vecs()
        x_v.setArray(x_np)
        sh_c.mat.mult(x_v, y_c)
        sh_l.mat.mult(x_v, y_l)
        np.testing.assert_allclose(y_c.getArray(), y_l.getArray(), rtol=1e-13, atol=1e-13)

        # Also check TSProblem _ConstantTable with vector + scalar constants
        u_st, udot_st = ufl.Coefficient(V), ufl.Coefficient(V)
        F_ts = (udot_st * v + ufl.dot(beta_c, ufl.grad(u_st)) * v + sigma_c * u_st * v) * ufl.dx
        with TSProblem(
            F_ts,
            u_st,
            udot_st,
            mesh,
            constants={beta_c: beta_val, sigma_c: sigma_val},
            compile_options=opts,
            warn_on_spills=False,
        ) as ts_p:
            u_v = ts_p.create_vec()
            udot_v = ts_p.create_vec()
            f_v = ts_p.create_vec()
            u_v.setArray(x_np)
            udot_v.set(0.0)
            ts_p._eval_ifunction(ts_p.ts, 0.0, u_v, udot_v, f_v)
            np.testing.assert_allclose(f_v.getArray(), y_l.getArray(), rtol=1e-13, atol=1e-13)
            u_v.destroy()
            udot_v.destroy()
            f_v.destroy()

        x_v.destroy()
        y_c.destroy()
        y_l.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_matshell_cross_space_coeff_dofmaps(tmp_path: Path) -> None:
    """Verify MatShell with a DG0 coefficient on a CG2 space (mult, multTranspose, diagonal)."""
    skip_unless_float64()
    coords, cells = rect_mesh(6, 6, "quadrilateral")
    el_q2 = basix.ufl.element("Lagrange", "quadrilateral", 2)
    el_dg0 = basix.ufl.element("Lagrange", "quadrilateral", 0, discontinuous=True)
    dm_q2, _ = build_element_dofmap(coords, cells, el_q2.basix_element)
    dm_dg0, cell_pts = build_element_dofmap(coords, cells, el_dg0.basix_element)

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, el_q2)
    W0 = ufl.FunctionSpace(dom, el_dg0)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    kappa = ufl.Coefficient(W0)
    kappa_vals = 1.0 + 2.5 * cell_pts[:, 0] + 0.7 * cell_pts[:, 1]

    a = kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    opts = CompileOptions(cache_dir=tmp_path)
    rng = np.random.default_rng(13)
    n_dofs = int(dm_q2.max()) + 1
    x_np = rng.standard_normal(n_dofs)

    with (
        MeshGPU(coords, cells, dm_q2) as mesh,
        MatShell(
            a,
            mesh,
            coeff_arrays={kappa: kappa_vals},
            coeff_dofmaps={kappa: dm_dg0},
            compile_options=opts,
            warn_on_spills=False,
        ) as shell,
    ):
        x_v, y_v = shell.create_vecs()
        yt_v, d_v = shell.create_vecs()
        x_v.setArray(x_np)
        shell.mat.mult(x_v, y_v)
        shell.mat.multTranspose(x_v, yt_v)
        shell.mat.getDiagonal(d_v)
        # Symmetric bilinear form -> A x == A^T x
        np.testing.assert_allclose(y_v.getArray(), yt_v.getArray(), rtol=1e-13, atol=1e-13)
        # Diagonal must be strictly positive and match column probing on a sample DOF
        d_arr = d_v.getArray().copy()
        assert np.all(d_arr > 0.0)
        e0 = np.zeros(n_dofs)
        probe_dof = n_dofs // 2
        e0[probe_dof] = 1.0
        x_v.setArray(e0)
        shell.mat.mult(x_v, y_v)
        assert y_v.getArray()[probe_dof] == pytest.approx(d_arr[probe_dof], rel=1e-13)
        x_v.destroy()
        y_v.destroy()
        yt_v.destroy()
        d_v.destroy()


# ---------------------------------------------------------------------------
# cufem.dolfinx Adapter Tests
# ---------------------------------------------------------------------------


@pytest.mark.gpu
def test_mesh_from_dolfinx_geometry_facets_meshtags_and_guards() -> None:
    """Check 3D->gdim slicing, owned-cell slicing, facets, MeshTags, and element guards."""
    coords, cells = rect_mesh(4, 4, "triangle")
    msh = FakeMesh(coords, cells, "triangle", extra_ghost_cells=2)
    V = _make_space(msh, "triangle", 2, extra_ghost_cells=2)

    n_owned_cells = cells.shape[0]
    c_tags = FakeMeshTags(
        2,
        np.arange(n_owned_cells, dtype=np.int32),
        np.where(msh.cell_midpoints[:, 0] < 0.5, 1, 2).astype(np.int32),
    )
    f_ids = np.arange(msh.facet_midpoints.shape[0], dtype=np.int32)
    f_vals = np.where(msh.facet_midpoints[:, 0] < 1e-12, 10, 20).astype(np.int32)
    f_tags = FakeMeshTags(1, f_ids, f_vals)

    with cdx.mesh_from_dolfinx(
        V,
        cell_tags=c_tags,
        facet_tags=f_tags,
        include_exterior_facets=True,
        include_interior_facets=True,
        required_cell_tags=(1, 2, 99),  # 99 empty on this rank -> registered as 0 entities
        required_exterior_facet_tags=(10, 88),
    ) as mgpu:
        assert mgpu.gdim == 2
        assert mgpu.num_cells == n_owned_cells  # Ghost cells excluded
        assert mgpu.num_exterior_facets == 16
        assert mgpu.num_interior_facets > 0
        assert mgpu.get_cell_subdomain(1)[0] + mgpu.get_cell_subdomain(2)[0] == n_owned_cells
        assert mgpu.get_cell_subdomain(99)[0] == 0
        assert mgpu.get_exterior_facet_subdomain(10)[0] == 4
        assert mgpu.get_exterior_facet_subdomain(88)[0] == 0

    # Guard against unsupported Piola H(div) element (RT1)
    rt_el = basix.ufl.element("RT", "triangle", 1)
    V_rt = FakeFunctionSpace(msh, rt_el, np.zeros((n_owned_cells, 3), dtype=np.int32), coords)
    with pytest.raises(NotImplementedError, match="Piola"):
        cdx.mesh_from_dolfinx(V_rt)

    # Guard against monolithic MixedElement
    p1 = basix.ufl.element("Lagrange", "triangle", 1)
    V_mix = FakeFunctionSpace(
        msh,
        basix.ufl.mixed_element([p1, p1]),
        np.zeros((n_owned_cells, 6), dtype=np.int32),
        coords,
    )
    with pytest.raises(NotImplementedError, match="block_mat_shell"):
        cdx.mesh_from_dolfinx(V_mix)


@pytest.mark.gpu
@pytest.mark.petsc
def test_dolfinx_linear_problem_mixed_bcs_subdomains_dg0_and_vector_constant(
    tmp_path: Path,
) -> None:
    """End-to-end LinearProblem with MeshTags, inhomogeneous BCs, DG0 coeff, & vector Constant."""
    skip_unless_float64()
    coords, cells = rect_mesh(10, 10, "quadrilateral")
    msh = FakeMesh(coords, cells, "quadrilateral")
    V = _make_space(msh, "quadrilateral", 2)
    W0 = _make_space(msh, "quadrilateral", 0, discontinuous=True)

    # Cell tags: left (1), right (2); Facet tags: x=0/1 Dirichlet, y=0 Robin(10), y=1 Neu(20)
    n_cells = cells.shape[0]
    cell_tags = FakeMeshTags(
        2,
        np.arange(n_cells, dtype=np.int32),
        np.where(msh.cell_midpoints[:, 0] < 0.5, 1, 2).astype(np.int32),
    )
    ext_ids = np.asarray(msh._ext_facet_ids, dtype=np.int32)
    ext_mids = msh.facet_midpoints[ext_ids]
    f_vals = np.full(ext_ids.size, 30, dtype=np.int32)
    f_vals[ext_mids[:, 1] < 1e-12] = 10
    f_vals[ext_mids[:, 1] > 1.0 - 1e-12] = 20
    facet_tags = FakeMeshTags(1, ext_ids, f_vals)

    # Manufactured quadratic solution u_ex(x, y) = 1 + 2x - 0.5y + x*y + 0.3*x^2 - 0.2*y^2
    # (exact in Q2!)
    dom = msh.ufl_domain()
    x = ufl.SpatialCoordinate(dom)
    u_ex = 1.0 + 2.0 * x[0] - 0.5 * x[1] + x[0] * x[1] + 0.3 * x[0] ** 2 - 0.2 * x[1] ** 2

    kappa = FakeFunction(W0)
    kappa.x.array[:] = 1.5  # piecewise constant in DG0 so Q2 is exact
    beta = FakeConstant(msh, [0.4, -0.3])
    sigma = FakeConstant(msh, 1.2)
    robin_alpha = FakeConstant(msh, 2.0)

    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx_t = ufl.Measure("dx", domain=dom, subdomain_data=cell_tags)
    ds_t = ufl.Measure("ds", domain=dom, subdomain_data=facet_tags)
    n = ufl.FacetNormal(dom)

    # Additive dx(1) + dx(2) covers full domain; ds(10) Robin; ds(20) Neumann
    a = (
        (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.dot(beta, ufl.grad(u)) * v) * dx_t(1)
        + (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.dot(beta, ufl.grad(u)) * v) * dx_t(2)
        + sigma * u * v * ufl.dx
        + robin_alpha * u * v * ds_t(10)
    )
    f_vol = -ufl.div(1.5 * ufl.grad(u_ex)) + ufl.dot(beta, ufl.grad(u_ex)) + sigma * u_ex
    g_robin = 1.5 * ufl.dot(ufl.grad(u_ex), n) + robin_alpha * u_ex
    g_neum = 1.5 * ufl.dot(ufl.grad(u_ex), n)
    L = f_vol * v * ufl.dx + g_robin * v * ds_t(10) + g_neum * v * ds_t(20)

    # Inhomogeneous Dirichlet BC on x = 0 and x = 1
    dof_pts = V._dof_coords
    bc_dofs = np.where((dof_pts[:, 0] < 1e-12) | (dof_pts[:, 0] > 1.0 - 1e-12))[0].astype(np.int32)
    u_D = FakeFunction(V)
    u_D.interpolate(
        lambda p: 1.0 + 2.0 * p[0] - 0.5 * p[1] + p[0] * p[1] + 0.3 * p[0] ** 2 - 0.2 * p[1] ** 2
    )
    bcs = [FakeDirichletBC(u_D, bc_dofs)]

    uh = FakeFunction(V)
    opts = CompileOptions(cache_dir=tmp_path)
    with cdx.LinearProblem(
        a,
        L,
        bcs=bcs,
        u=uh,
        petsc_options={"ksp_type": "gmres", "ksp_rtol": 1e-12, "ksp_atol": 1e-14},
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        sol = prob.solve()
        assert sol is uh
        assert prob.ksp.getConvergedReason() > 0

    assert uh.x.scatter_forward_calls == 1
    np.testing.assert_allclose(uh.x.array, u_D.x.array, rtol=1e-10, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.petsc
def test_dolfinx_assemble_vector_and_scalar(tmp_path: Path) -> None:
    """Verify assemble_vector and assemble_scalar (including MeshTags and MPI allreduce)."""
    skip_unless_float64()
    coords, cells = rect_mesh(8, 8, "quadrilateral")
    msh = FakeMesh(coords, cells, "quadrilateral")
    V = _make_space(msh, "quadrilateral", 1)
    dom = msh.ufl_domain()

    c_tags = FakeMeshTags(
        2,
        np.arange(cells.shape[0], dtype=np.int32),
        np.where(msh.cell_midpoints[:, 0] < 0.5, 1, 2).astype(np.int32),
    )
    dx_t = ufl.Measure("dx", domain=dom, subdomain_data=c_tags)

    w = FakeFunction(V)
    w.interpolate(lambda p: 2.0 * p[0] + 3.0 * p[1])
    opts = CompileOptions(cache_dir=tmp_path)

    # Integral of (2x + 3y) over x in [0, 0.5], y in [0, 1] is 0.5*(0.5) + 0.5*(1.5) = 1.0
    J = w * dx_t(1)
    val = cdx.assemble_scalar(J, compile_options=opts, warn_on_spills=False)
    assert val == pytest.approx(1.0, rel=1e-12)

    # Simulated 2-rank MPI allreduce
    msh_mpi = FakeMesh(coords, cells, "quadrilateral", comm=FakeMPIComm(size=2))
    V_mpi = _make_space(msh_mpi, "quadrilateral", 1)
    w_mpi = FakeFunction(V_mpi)
    w_mpi.interpolate(lambda p: 2.0 * p[0] + 3.0 * p[1])
    J_mpi = w_mpi * ufl.dx
    val_mpi = cdx.assemble_scalar(J_mpi, compile_options=opts, warn_on_spills=False)
    # Single unit square integral of (2x + 3y) = 1.0 + 1.5 = 2.5 -> x2 ranks = 5.0
    assert val_mpi == pytest.approx(5.0, rel=1e-12)

    # assemble_vector sum of nodal entries == integral of 1 = area = 1.0
    v = ufl.TestFunction(V)
    L_one = 1.0 * v * ufl.dx
    b_vec = cdx.assemble_vector(L_one, compile_options=opts, warn_on_spills=False)
    try:
        assert float(np.sum(b_vec.getArray())) == pytest.approx(1.0, rel=1e-12)
    finally:
        b_vec.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_dolfinx_snes_and_ts_problems(tmp_path: Path) -> None:
    """Verify snes_problem (nonlinear p-Laplacian) and ts_problem (heat + GPU bc_updater)."""
    skip_unless_float64()
    coords, cells = rect_mesh(6, 6, "quadrilateral")
    msh = FakeMesh(coords, cells, "quadrilateral")
    V = _make_space(msh, "quadrilateral", 1)
    opts = CompileOptions(cache_dir=tmp_path)

    dof_pts = V._dof_coords
    bdry = (
        (dof_pts[:, 0] < 1e-12)
        | (dof_pts[:, 0] > 1.0 - 1e-12)
        | (dof_pts[:, 1] < 1e-12)
        | (dof_pts[:, 1] > 1.0 - 1e-12)
    )
    bc_dofs = np.where(bdry)[0].astype(np.int32)

    # --- 1. Nonlinear SNES with inhomogeneous Dirichlet BC (exact u = 1 + 2x - y) ---
    u_nl = FakeFunction(V)
    v = ufl.TestFunction(V)
    u_D = FakeFunction(V)
    u_D.interpolate(lambda p: 1.0 + 2.0 * p[0] - p[1])
    bcs = [FakeDirichletBC(u_D, bc_dofs)]

    # (1 + |grad u|^2) * grad(u) has zero divergence for linear u_ex -> exact solution!
    F_nl = (1.0 + ufl.inner(ufl.grad(u_nl), ufl.grad(u_nl))) * ufl.inner(
        ufl.grad(u_nl), ufl.grad(v)
    ) * ufl.dx
    with cdx.snes_problem(F_nl, u_nl, bcs=bcs, compile_options=opts, warn_on_spills=False) as prob:
        u_vec = cdx.function_to_cuda_vec(u_nl)
        prob.apply_bc_to_vec(u_vec)
        prob.snes.setTolerances(rtol=1e-11, atol=1e-12)
        prob.snes.solve(None, u_vec)
        assert prob.snes.getConvergedReason() > 0
        cdx.cuda_vec_to_function(u_vec, u_nl)
        u_vec.destroy()

    np.testing.assert_allclose(u_nl.x.array, u_D.x.array, rtol=1e-10, atol=1e-10)

    # --- 2. Transient TS with time_constant + 100% GPU bc_updater (u(x,y,t) = t + x + 2y) ---
    u_t = FakeFunction(V)
    udot_t = FakeFunction(V)
    t_c = FakeConstant(msh, 0.0)
    nu_c = FakeConstant(msh, 0.5)
    # du/dt - nu * lap(u) = 1 for u = t + x + 2y
    F_ts = (udot_t * v + nu_c * ufl.inner(ufl.grad(u_t), ufl.grad(v)) - 1.0 * v) * ufl.dx

    u_t.interpolate(lambda p: p[0] + 2.0 * p[1])
    bcs_t0 = [FakeDirichletBC(u_t, bc_dofs)]

    # Compile a tiny GPU kernel to set g_bc[i] = t + x_i + 2 y_i with 0 host copies per stage
    from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel, to_device

    src = """
extern "C" __global__ void test_dx_time_bc(
    int n, double t, const double* __restrict__ base, double* __restrict__ g
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) g[i] = t + base[i];
}
""".lstrip()
    ker = compile_cuda_kernel(src, "test_dx_time_bc", warn_on_spills=False)
    n_tot = u_t.x.array.size
    with cdx.mesh_from_dolfinx(V, bcs=bcs_t0) as ts_mesh:
        d_base = to_device(
            np.ascontiguousarray(u_t.x.array, dtype=np.float64),
            device=ts_mesh.device,
            stream=ts_mesh.stream,
        )
        ts_mesh.stream.sync()

        def _updater(t_val: float, d_g: Any, stream: Any) -> None:
            ker.launch(
                stream, (n_tot + 255) // 256, 256, np.int32(n_tot), np.float64(t_val), d_base, d_g
            )

        with cdx.ts_problem(
            F_ts,
            u_t,
            udot_t,
            bcs=bcs_t0,
            mesh_gpu=ts_mesh,
            time_constant=t_c,
            bc_updater=_updater,
            ts_type="bdf",
            bdf_order=2,
            compile_options=opts,
            warn_on_spills=False,
        ) as tprob:
            u_vec = cdx.function_to_cuda_vec(u_t)
            tprob.ts.setTime(0.0)
            tprob.ts.setTimeStep(0.05)
            tprob.ts.setMaxTime(0.2)
            tprob.ts.setExactFinalTime(PETSc.TS.ExactFinalTime.MATCHSTEP)
            tprob.ts.solve(u_vec)
            cdx.cuda_vec_to_function(u_vec, u_t)
            u_vec.destroy()
        d_base.close()

    expected_t = 0.2 + dof_pts[:, 0] + 2.0 * dof_pts[:, 1]
    np.testing.assert_allclose(u_t.x.array, expected_t, rtol=1e-10, atol=1e-10)


@pytest.mark.gpu
@pytest.mark.petsc
def test_dolfinx_block_mat_shell_and_p_multigrid(tmp_path: Path) -> None:
    """Verify block_mat_shell (Q2-Q1 Stokes) and p_multigrid (Q1->Q2 Poisson)."""
    skip_unless_float64()
    coords, cells = rect_mesh(6, 6, "quadrilateral")
    msh = FakeMesh(coords, cells, "quadrilateral")
    V_q1 = _make_space(msh, "quadrilateral", 1)
    V_q2 = _make_space(msh, "quadrilateral", 2)
    V_u = _make_space(msh, "quadrilateral", 2, shape=(2,))
    dom = msh.ufl_domain()
    opts = CompileOptions(cache_dir=tmp_path)

    # --- 1. p_multigrid Q1 -> Q2 Poisson ---
    a_levels = []
    bcs_levels = []
    for V_l in (V_q1, V_q2):
        u_l, v_l = ufl.TrialFunction(V_l), ufl.TestFunction(V_l)
        a_levels.append(ufl.inner(ufl.grad(u_l), ufl.grad(v_l)) * ufl.dx)
        pts = V_l._dof_coords
        bd = (
            (pts[:, 0] < 1e-12)
            | (pts[:, 0] > 1.0 - 1e-12)
            | (pts[:, 1] < 1e-12)
            | (pts[:, 1] > 1.0 - 1e-12)
        )
        bcs_levels.append([FakeDirichletBC(0.0, np.where(bd)[0].astype(np.int32))])

    with cdx.p_multigrid(
        a_levels,
        [V_q1, V_q2],
        bcs=bcs_levels,
        compile_options=opts,
    ) as pmg:
        v_f = ufl.TestFunction(V_q2)
        b_vec = cdx.assemble_vector(
            1.0 * v_f * ufl.dx,
            mesh_gpu=pmg.fine_shell.mesh,
            zero_bc_dofs=True,
            compile_options=opts,
        )
        x_vec, _ = pmg.fine_shell.create_vecs()
        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp.setOperators(pmg.fine_shell.mat)
        ksp.setType("cg")
        ksp.setTolerances(rtol=1e-10)
        pmg.configure_pc(ksp.getPC())
        ksp.solve(b_vec, x_vec)
        assert ksp.getConvergedReason() > 0
        assert ksp.getIterationNumber() <= 15
        ksp.destroy()
        x_vec.destroy()
        b_vec.destroy()

    # --- 2. block_mat_shell Q2-Q1 Stokes Poiseuille (exact velocity & pressure!) ---
    W = ufl.FunctionSpace(dom, basix.ufl.mixed_element([V_u.ufl_element(), V_q1.ufl_element()]))
    u_m, p_m = ufl.TrialFunctions(W)
    v_m, q_m = ufl.TestFunctions(W)
    a_stokes = (
        ufl.inner(ufl.grad(u_m), ufl.grad(v_m)) - p_m * ufl.div(v_m) - q_m * ufl.div(u_m)
    ) * ufl.dx

    u_pts = V_u._dof_coords
    u_bd = (
        (u_pts[:, 0] < 1e-12)
        | (u_pts[:, 0] > 1.0 - 1e-12)
        | (u_pts[:, 1] < 1e-12)
        | (u_pts[:, 1] > 1.0 - 1e-12)
    )
    u_bc_nodes = np.where(u_bd)[0]
    u_bc_dofs = np.concatenate([2 * u_bc_nodes, 2 * u_bc_nodes + 1]).astype(np.int32)
    u_in = FakeFunction(V_u)
    u_in.interpolate(lambda p: np.vstack([4.0 * p[1] * (1.0 - p[1]), np.zeros_like(p[0])]))

    p_bc = FakeDirichletBC(0.0, np.array([0], dtype=np.int32))
    p_tr, q_te = ufl.TrialFunction(V_q1), ufl.TestFunction(V_q1)
    a_pmass = p_tr * q_te * ufl.dx
    with (
        cdx.block_mat_shell(
            a_stokes,
            [V_u, V_q1],
            bcs=[[FakeDirichletBC(u_in, u_bc_dofs)], [p_bc]],
            compile_options=opts,
            warn_on_spills=False,
        ) as bshell,
        cdx.mat_shell(a_pmass, bcs=[p_bc], compile_options=opts, warn_on_spills=False) as pm_sh,
    ):
        b_nest = bshell.create_nest_vec()
        x_nest = bshell.create_nest_vec()
        b_nest.set(0.0)
        bshell.lift_rhs(b_nest)
        P_nest = PETSc.Mat().createNest(
            [[bshell.sub_shells[0][0].mat, None], [None, pm_sh.mat]],  # type: ignore[union-attr]
            comm=PETSc.COMM_SELF,
        )
        P_nest.setVecType(PETSc.Vec.Type.CUDA)
        P_nest.setUp()
        ksp_s = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp_s.setOperators(bshell.mat, P_nest)
        ksp_s.setType("minres")
        ksp_s.setTolerances(rtol=1e-10, max_it=400)
        pc_s = ksp_s.getPC()
        pc_s.setType("fieldsplit")
        is_u, is_p = bshell.get_fieldsplit_is()
        pc_s.setFieldSplitIS(("u", is_u), ("p", is_p))
        pc_s.setFieldSplitType(PETSc.PC.CompositeType.ADDITIVE)
        pc_s.setUp()
        sub_ksps = pc_s.getFieldSplitSubKSP()
        sub_ksps[0].setType("cg")
        sub_ksps[0].getPC().setType("jacobi")
        sub_ksps[0].setTolerances(rtol=1e-6)
        sub_ksps[1].setType("cg")
        sub_ksps[1].getPC().setType("jacobi")
        sub_ksps[1].setTolerances(rtol=1e-6)
        ksp_s.solve(b_nest, x_nest)
        assert ksp_s.getConvergedReason() > 0
        u_sol, _ = x_nest.getNestSubVecs()
        np.testing.assert_allclose(u_sol.getArray(), u_in.x.array, rtol=1e-8, atol=1e-8)
        ksp_s.destroy()
        P_nest.destroy()
        b_nest.destroy()
        x_nest.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_meshgpu_owned_ghost_metadata_and_resolve_device_id() -> None:
    """Verify MeshGPU owned/ghost BC safety and resolve_device_id/comm_size helpers."""
    from cufem.cufc.jit.nvrtc_backend import from_device, to_device
    from cufem.petsc import comm_size, create_cuda_vec, resolve_device_id, verify_cuda_vec_device

    skip_unless_float64()
    coords, cells = rect_mesh(2, 2, "quadrilateral")
    el_q1 = basix.ufl.element("Lagrange", "quadrilateral", 1)
    dm, _ = build_element_dofmap(coords, cells, el_q1.basix_element)
    n_local = int(dm.max()) + 1
    n_owned = n_local - 2  # Pretend last 2 DOFs are ghosts
    # Include both owned and ghost BC DOFs
    bc_dofs = np.array([0, 2, n_owned, n_owned + 1], dtype=np.int32)
    bc_vals = np.arange(n_local, dtype=np.float64) + 10.0
    global_idx = np.arange(n_local, dtype=np.int64)

    with MeshGPU(
        coords,
        cells,
        dm,
        num_dofs=n_local,
        num_owned_cells=cells.shape[0],
        num_owned_dofs=n_owned,
        global_dof_indices=global_idx,
        bc_dofs=bc_dofs,
        bc_values=bc_vals,
    ) as mgpu:
        assert mgpu.num_cells == cells.shape[0]
        assert mgpu.num_total_cells == cells.shape[0]
        assert mgpu.num_owned_scalar_dofs == n_owned
        assert mgpu.num_owned_total_dofs == n_owned
        assert mgpu.num_bc_dofs == 4
        assert mgpu.num_owned_bc_dofs == 2

        # owned_only=True must write strictly inside an owned-length buffer without OOB
        d_owned = to_device(
            np.zeros(n_owned, dtype=np.float64), device=mgpu.device, stream=mgpu.stream
        )
        try:
            mgpu.apply_bc_values(d_owned, owned_only=True, stream=mgpu.stream)
            mgpu.stream.sync()
            out = from_device(d_owned, (n_owned,), np.float64, stream=mgpu.stream)
            expected = np.zeros(n_owned, dtype=np.float64)
            expected[0] = bc_vals[0]
            expected[2] = bc_vals[2]
            np.testing.assert_array_equal(out, expected)
        finally:
            d_owned.close()

    assert comm_size(None) == 1
    assert comm_size(PETSc.COMM_SELF) == 1
    assert comm_size(FakeMPIComm(size=2)) == 2
    resolved = resolve_device_id(PETSc.COMM_SELF, None)
    assert resolved >= 0
    assert resolve_device_id(PETSc.COMM_SELF, 2) == 2
    test_vec = create_cuda_vec(4, comm=PETSc.COMM_SELF)
    try:
        verify_cuda_vec_device(test_vec, resolved, label="test_vec")
        with pytest.raises(RuntimeError, match="CUDA device mismatch"):
            verify_cuda_vec_device(test_vec, resolved + 1, label="test_vec")
    finally:
        test_vec.destroy()
    assert not hasattr(cdx, "distributed_mat_shell")


@pytest.mark.gpu
@pytest.mark.petsc
def test_compiled_vector_scalar_and_sync_device_to_function(tmp_path: Path) -> None:
    """Verify reusable CompiledVector/CompiledScalar and sync_device_to_function."""
    from dolfinx import fem, mesh
    from mpi4py import MPI

    msh = mesh.create_unit_square(MPI.COMM_SELF, 6, 6, mesh.CellType.quadrilateral)
    V = fem.functionspace(msh, ("Lagrange", 1))
    W0 = fem.functionspace(msh, ("DG", 0))

    u = fem.Function(V)
    u.interpolate(lambda x: 1.0 + 2.0 * x[0] - x[1])
    u_vec = cdx.function_to_cuda_vec(u)
    alpha = fem.Constant(msh, np.float64(1.5))

    v = ufl.TestFunction(V)
    q = ufl.TestFunction(W0)
    f_bd = mesh.locate_entities_boundary(msh, 1, lambda x: np.isclose(x[0], 0.0))
    bc = fem.dirichletbc(np.float64(0.0), fem.locate_dofs_topological(V, 1, f_bd), V)

    L = alpha * u * v * ufl.dx
    L_dg0 = alpha * u * q * ufl.dx(metadata={"quadrature_degree": 2})
    J = alpha * u * u * ufl.dx
    eps = fem.Function(W0)
    opts = CompileOptions(cache_dir=tmp_path / "cufc_cache")

    with (
        cdx.mesh_from_dolfinx(V, bcs=[bc]) as mesh_v,
        cdx.mesh_from_dolfinx(W0) as mesh_w0,
        cdx.CompiledVector(L, mesh_gpu=mesh_v, compile_options=opts, warn_on_spills=False) as ev_v,
        cdx.CompiledVector(
            L_dg0, mesh_gpu=mesh_w0, compile_options=opts, warn_on_spills=False
        ) as ev_w0,
        cdx.CompiledScalar(J, mesh_gpu=mesh_v, compile_options=opts, warn_on_spills=False) as ev_j,
    ):
        b_vec = ev_v.create_vec()
        d_eps = mesh_w0.device.allocate(W0.dofmap.index_map.size_local * 8, stream=mesh_w0.stream)
        try:
            for a_val in (1.5, 3.0):
                alpha.value = np.float64(a_val)
                u.interpolate(lambda x, s=a_val: s + 0.5 * x[0] + x[1])
                cdx.function_to_cuda_vec(u, u_vec)

                ev_v.assemble(b_vec, coeffs={u: u_vec}, constants={alpha: a_val})
                ref_b = np.asarray(fem.assemble_vector(fem.form(L)).array, dtype=np.float64)
                np.testing.assert_allclose(b_vec.getArray(readonly=True), ref_b, rtol=1e-12)

                ev_v.assemble(
                    b_vec, coeffs={u: u_vec}, constants={alpha: a_val}, zero_bc_dofs=True
                )
                bc_dofs, _ = bc.dof_indices()
                np.testing.assert_allclose(b_vec.getArray(readonly=True)[bc_dofs], 0.0, atol=1e-14)

                # Cross-space DG0 assembly into raw GPU Buffer + sync_device_to_function
                ev_w0.assemble(d_eps, coeffs={u: u_vec}, constants={alpha: a_val})
                cdx.sync_device_to_function(d_eps, eps)
                ref_dg0 = np.asarray(fem.assemble_vector(fem.form(L_dg0)).array, dtype=np.float64)
                np.testing.assert_allclose(eps.x.array, ref_dg0, rtol=1e-12)

                # Function coefficient path
                ev_w0.assemble(eps, coeffs={u: u}, constants={alpha: a_val})
                np.testing.assert_allclose(eps.x.array, ref_dg0, rtol=1e-12)

                val = ev_j.evaluate(coeffs={u: u_vec}, constants={alpha: a_val})
                ref_j = float(fem.assemble_scalar(fem.form(J)))
                np.testing.assert_allclose(val, ref_j, rtol=1e-12)
        finally:
            d_eps.close()
            b_vec.destroy()
            u_vec.destroy()


@pytest.mark.dolfinx
@pytest.mark.gpu
@pytest.mark.petsc
def test_tier1_nullspace_constants_and_pform(tmp_path: Path) -> None:
    """Verify keyed MatShell constants, nullspaces, P/P_form, shift_constant, and Block P."""
    import numpy as np
    import ufl
    from dolfinx import fem, mesh
    from mpi4py import MPI

    import cufem.dolfinx as cdx
    from cufem import CompileOptions

    opts = CompileOptions(cache_dir=tmp_path, use_cache=True)
    msh = mesh.create_unit_square(MPI.COMM_SELF, 8, 8, mesh.CellType.triangle)
    V = fem.functionspace(msh, ("Lagrange", 1))
    u_t, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    # 1. Keyed MatShell.update_constants({c: val})
    c1 = fem.Constant(msh, np.float64(2.0))
    c2 = fem.Constant(msh, np.float64(3.0))
    a_c = (c1 * ufl.inner(ufl.grad(u_t), ufl.grad(v)) + c2 * u_t * v) * ufl.dx
    with cdx.mat_shell(a_c, compile_options=opts, warn_on_spills=False) as sh:
        x, y = sh.create_vecs()
        d1, d2 = sh.create_vecs()
        try:
            x.set(1.5)
            sh.mat.mult(x, y)
            np.testing.assert_allclose(y.sum(), 3.0 * 1.5, rtol=1e-12)
            sh.update_constants({c2: np.float64(5.0)})
            sh.mat.mult(x, y)
            np.testing.assert_allclose(y.sum(), 5.0 * 1.5, rtol=1e-12)
            sh.mat.getDiagonal(d1)
            sh.update_constants({c1: np.float64(4.0)})
            sh.mat.getDiagonal(d2)
            assert float(d2.sum()) > float(d1.sum())
        finally:
            x.destroy()
            y.destroy()
            d1.destroy()
            d2.destroy()

    # 2. Pure-Neumann LinearProblem with constant nullspace and P=P_form
    x_sp = ufl.SpatialCoordinate(msh)
    a_neu = ufl.inner(ufl.grad(u_t), ufl.grad(v)) * ufl.dx
    P_neu = (ufl.inner(ufl.grad(u_t), ufl.grad(v)) + 0.1 * u_t * v) * ufl.dx
    L_neu = ufl.cos(np.pi * x_sp[0]) * v * ufl.dx
    u_sol = fem.Function(V)
    with cdx.LinearProblem(
        a_neu,
        L_neu,
        u=u_sol,
        P=P_neu,
        petsc_options={"ksp_type": "cg", "pc_type": "jacobi", "ksp_rtol": 1e-10},
        compile_options=opts,
        warn_on_spills=False,
    ) as lp:
        lp.set_nullspace(constant=True)
        lp.solve()
        assert lp.p_shell is not None
        assert lp.ksp.getConvergedReason() > 0
        # Zero-mean check via constant mode orthogonalization
        u_mean = cdx.assemble_scalar(u_sol * ufl.dx, compile_options=opts, warn_on_spills=False)
        assert abs(u_mean) < 1e-7

    # 3. Single-field NonlinearProblem with P=P_form
    u_nl = fem.Function(V)
    f_rhs = fem.Constant(msh, np.float64(1.0))
    bcs_nl = [
        fem.dirichletbc(
            np.float64(0.0),
            fem.locate_dofs_topological(
                V,
                1,
                mesh.locate_entities_boundary(
                    msh,
                    1,
                    lambda x: np.isclose(x[0], 0.0)
                    | np.isclose(x[0], 1.0)
                    | np.isclose(x[1], 0.0)
                    | np.isclose(x[1], 1.0),
                ),
            ),
            V,
        )
    ]
    F_nl = (
        ufl.inner(ufl.grad(u_nl), ufl.grad(v)) + 0.25 * u_nl**3 * v - f_rhs * v
    ) * ufl.dx
    alpha_p = fem.Constant(msh, np.float64(1.0))
    P_nl = (alpha_p * ufl.inner(ufl.grad(u_t), ufl.grad(v)) + u_t * v) * ufl.dx
    with cdx.NonlinearProblem(
        F_nl,
        u_nl,
        P=P_nl,
        bcs=bcs_nl,
        petsc_options={"ksp_type": "cg", "pc_type": "jacobi", "snes_rtol": 1e-8},
        compile_options=opts,
        warn_on_spills=False,
    ) as nlp:
        assert nlp.problem.p_mat is not None
        nlp.solve()
        assert nlp.snes.getConvergedReason() > 0
        alpha_p.value = 1.5
        nlp.update_constants()
        nlp.solve()
        assert nlp.snes.getConvergedReason() > 0

    # 4. ts_problem with P_form + shift_constant and public prob.shift
    u_ts = fem.Function(V)
    ud_ts = fem.Function(V)
    shift_c = fem.Constant(msh, np.float64(1.0))
    F_ts = (ud_ts * v + 0.1 * ufl.inner(ufl.grad(u_ts), ufl.grad(v))) * ufl.dx
    P_ts = shift_c * u_t * v * ufl.dx
    with cdx.ts_problem(
        F_ts,
        u_ts,
        ud_ts,
        P_form=P_ts,
        shift_constant=shift_c,
        bcs=bcs_nl,
        ts_type="bdf",
        bdf_order=1,
        adapt_type="none",
        compile_options=opts,
        warn_on_spills=False,
    ) as prob:
        assert prob.p_mat is not None
        assert prob.shift_constant is shift_c
        u_vec = prob.create_vec()
        try:
            u_vec.set(0.5)
            prob.ts.setTime(0.0)
            prob.ts.setTimeStep(0.05)
            prob.ts.setMaxTime(0.1)
            prob.ts.solve(u_vec)
            assert prob.ts.getConvergedReason() > 0
            assert np.isclose(prob.shift, 20.0, rtol=1e-12)
        finally:
            u_vec.destroy()

    # 5. block_mat_shell(..., P=P_form)
    import basix.ufl

    Q = fem.functionspace(msh, ("Lagrange", 1))
    W_mix = ufl.FunctionSpace(
        msh.ufl_domain(), basix.ufl.mixed_element([V.ufl_element(), Q.ufl_element()])
    )
    u_b, p_b = ufl.TrialFunctions(W_mix)
    v_b, q_b = ufl.TestFunctions(W_mix)
    a_blk = (
        ufl.inner(ufl.grad(u_b), ufl.grad(v_b)) + p_b * v_b + u_b * q_b
    ) * ufl.dx
    P_blk = (ufl.inner(ufl.grad(u_b), ufl.grad(v_b)) + p_b * q_b) * ufl.dx
    with cdx.block_mat_shell(
        a_blk, [V, Q], P=P_blk, compile_options=opts, warn_on_spills=False
    ) as bsh:
        assert bsh.p_shell is not None
        assert bsh.p_mat is bsh.p_shell.mat
        x_b, y_b = bsh.create_nest_vec(), bsh.create_nest_vec()
        try:
            x_b.set(1.0)
            bsh.p_mat.mult(x_b, y_b)
            assert float(y_b.norm()) > 0.0
        finally:
            x_b.destroy()
            y_b.destroy()
