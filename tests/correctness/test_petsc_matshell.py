"""Step 5 end-to-end GPU-resident PETSc MatShell (VECCUDA) correctness tests."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import basix
import basix.ufl
import numpy as np
import pytest
import ufl

PETSc = pytest.importorskip("petsc4py.PETSc")

from cufem import CompileOptions, MeshGPU  # noqa: E402
from cufem.petsc import MatShell, create_cuda_vec  # noqa: E402
from tests.correctness.test_simplex_mvp import (  # noqa: E402
    _assemble_scalar_reference,
    _build_lagrange_dofmap,
    _unit_cube_tets,
    _unit_square_triangles,
)


def _boundary_dofs_box(dof_coords: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    mins = dof_coords.min(axis=0)
    maxs = dof_coords.max(axis=0)
    on_bdry = np.zeros(dof_coords.shape[0], dtype=bool)
    for d in range(dof_coords.shape[1]):
        on_bdry |= (dof_coords[:, d] <= mins[d] + tol) | (dof_coords[:, d] >= maxs[d] - tol)
    return np.where(on_bdry)[0].astype(np.int32)


@pytest.mark.gpu
@pytest.mark.petsc
def test_matshell_materialize_multadd_and_diagonal() -> None:
    coords, coord_dm = _unit_square_triangles(3, 3)
    ct = basix.CellType.triangle
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=2)
    n_dofs = dof_coords.shape[0]
    bc_dofs = _boundary_dofs_box(dof_coords)

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    kappa = ufl.Coefficient(V)
    alpha = ufl.Constant(domain)
    a = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * ufl.dx

    kappa_vec = 1.2 + 0.3 * dof_coords[:, 0]
    alpha_val = 0.5
    opts = CompileOptions()

    with (
        MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc_dofs) as mesh,
        MatShell(
            a,
            mesh,
            coeff_arrays={0: kappa_vec},
            constants=[alpha_val],
            compile_options=opts,
        ) as shell,
    ):
        A_ref = _assemble_scalar_reference(
            coords,
            coord_dm,
            dofmap,
            ct,
            2,
            kappa_vals=kappa_vec,
            alpha=alpha_val,
            quad_degree=shell.action_op.ir.quadrature.degree,
        )
        A_bc = A_ref.copy()
        A_bc[bc_dofs, :] = 0.0
        A_bc[:, bc_dofs] = 0.0
        A_bc[bc_dofs, bc_dofs] = 1.0

        # 1. Materialize MatShell column-by-column via PETSc MatMult into dense array
        x_e, y_e = shell.create_vecs()
        A_mat = np.zeros((n_dofs, n_dofs), dtype=np.float64)
        for col in range(n_dofs):
            x_e.zeroEntries()
            x_e.setValue(col, 1.0)
            x_e.assemble()
            shell.mat.mult(x_e, y_e)
            A_mat[:, col] = y_e.getArray(readonly=True)
        np.testing.assert_allclose(A_mat, A_bc, rtol=1e-12, atol=1e-12)

        # 2. Verify MATOP_GET_DIAGONAL on VECCUDA
        d_vec = create_cuda_vec(n_dofs)
        shell.mat.getDiagonal(d_vec)
        np.testing.assert_allclose(d_vec.getArray(readonly=True), np.diag(A_bc), rtol=1e-12)

        # 3. Verify MATOP_MULT_ADD (both out-of-place and in-place v == y)
        rng = np.random.default_rng(11)
        x_np = rng.standard_normal(n_dofs)
        v_np = rng.standard_normal(n_dofs)
        x_e.setArray(x_np)
        v_vec = create_cuda_vec(n_dofs)
        v_vec.setArray(v_np)
        shell.mat.multAdd(x_e, v_vec, y_e)
        np.testing.assert_allclose(y_e.getArray(readonly=True), A_bc @ x_np + v_np, rtol=1e-12)

        shell.mat.multAdd(x_e, v_vec, v_vec)
        np.testing.assert_allclose(v_vec.getArray(readonly=True), A_bc @ x_np + v_np, rtol=1e-12)

        # 4. Verify CPU vector guard rejects non-CUDA vectors cleanly
        cpu_vec = PETSc.Vec().createSeq(n_dofs)
        with pytest.raises(PETSc.Error) as exc_info:
            shell.mat.mult(cpu_vec, y_e)
        assert isinstance(exc_info.value.__cause__, TypeError)
        assert "VECCUDA" in str(exc_info.value.__cause__)

        cpu_vec.destroy()
        v_vec.destroy()
        d_vec.destroy()
        x_e.destroy()
        y_e.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
@pytest.mark.parametrize("pc_mode", ["jacobi", "chebyshev_jacobi"])
def test_gpu_resident_cg_solve_with_inhomogeneous_dirichlet_lifting(pc_mode: str,
) -> None:
    coords, coord_dm = _unit_cube_tets(3, 3, 3)
    ct = basix.CellType.tetrahedron
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=2)
    n_dofs = dof_coords.shape[0]
    bc_dofs = _boundary_dofs_box(dof_coords)

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "tetrahedron", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    opts = CompileOptions()
    with (
        MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc_dofs) as mesh,
        MatShell(a, mesh, compile_options=opts) as shell,
    ):
        A_ref = _assemble_scalar_reference(
            coords,
            coord_dm,
            dofmap,
            ct,
            2,
            kappa_vals=np.ones(n_dofs),
            alpha=0.0,
            quad_degree=shell.action_op.ir.quadrature.degree,
        )
        # Manufactured quadratic solution u_exact = x^2 + 2 y^2 - 0.5 z^2 + x*y + 1
        # (lies strictly in P2, so discrete FEM solution matches u_exact up to solver tol!)
        x_c, y_c, z_c = dof_coords[:, 0], dof_coords[:, 1], dof_coords[:, 2]
        u_exact = x_c**2 + 2.0 * y_c**2 - 0.5 * z_c**2 + x_c * y_c + 1.0
        b_raw = A_ref @ u_exact

        u_gpu, b_gpu = shell.create_vecs()
        g_gpu = create_cuda_vec(n_dofs)
        b_gpu.setArray(b_raw)
        g_gpu.setArray(u_exact)

        # Lift inhomogeneous Dirichlet BCs completely on GPU!
        shell.lift_rhs(b_gpu, g_gpu)

        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp.setOperators(shell.mat)
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.setTolerances(rtol=1e-11, atol=1e-13, max_it=500)
        pc = ksp.getPC()
        if pc_mode == "jacobi":
            pc.setType(PETSc.PC.Type.JACOBI)
        else:
            pc.setType(PETSc.PC.Type.KSP)
            sub_ksp = pc.getKSP()
            sub_ksp.setType(PETSc.KSP.Type.CHEBYSHEV)
            sub_ksp.setTolerances(max_it=3)
            sub_ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        ksp.setUp()

        u_gpu.zeroEntries()
        ksp.solve(b_gpu, u_gpu)
        assert ksp.getConvergedReason() > 0, f"KSP failed: {ksp.getConvergedReason()}"

        u_sol = u_gpu.getArray(readonly=True)
        np.testing.assert_allclose(u_sol, u_exact, rtol=1e-9, atol=1e-9)

        ksp.destroy()
        u_gpu.destroy()
        b_gpu.destroy()
        g_gpu.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_nonsymmetric_gmres_and_transpose() -> None:
    coords, coord_dm = _unit_square_triangles(5, 5)
    ct = basix.CellType.triangle
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, ct, degree=2)
    n_dofs = dof_coords.shape[0]
    bc_dofs = _boundary_dofs_box(dof_coords)

    domain = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    vel = ufl.as_vector([1.5, -0.8])
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.dot(vel, ufl.grad(u)) * v) * ufl.dx

    opts = CompileOptions()
    with (
        MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc_dofs) as mesh,
        MatShell(a, mesh, compile_options=opts) as shell,
    ):
        x_gpu, y_gpu = shell.create_vecs()
        z_gpu = create_cuda_vec(n_dofs)
        rng = np.random.default_rng(77)
        x_np = rng.standard_normal(n_dofs)
        z_np = rng.standard_normal(n_dofs)
        x_gpu.setArray(x_np)
        z_gpu.setArray(z_np)

        # Verify lazy MATOP_MULT_TRANSPOSE: <A x, z> == <x, A^T z>
        shell.mat.mult(x_gpu, y_gpu)
        lhs = y_gpu.dot(z_gpu)
        shell.mat.multTranspose(z_gpu, y_gpu)
        rhs = x_gpu.dot(y_gpu)
        np.testing.assert_allclose(lhs, rhs, rtol=1e-12)

        # Solve A u = A x_true via GMRES + Jacobi on GPU
        b_gpu = create_cuda_vec(n_dofs)
        shell.mat.mult(x_gpu, b_gpu)

        ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
        ksp.setOperators(shell.mat)
        ksp.setType(PETSc.KSP.Type.GMRES)
        ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        ksp.setTolerances(rtol=1e-13, atol=1e-14, max_it=500)
        ksp.setUp()
        y_gpu.zeroEntries()
        ksp.solve(b_gpu, y_gpu)
        assert ksp.getConvergedReason() > 0
        np.testing.assert_allclose(y_gpu.getArray(readonly=True), x_np, rtol=1e-9, atol=1e-9)

        ksp.destroy()
        b_gpu.destroy()
        x_gpu.destroy()
        y_gpu.destroy()
        z_gpu.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_zero_host_device_transfers_during_kspsolve() -> None:
    """Run PETSc CG+Jacobi with -log_view and verify zero CpuToGpu/GpuToCpu copies in KSPSolve."""
    script = """
import basix, basix.ufl, numpy as np, ufl
import petsc4py
petsc4py.init(["test", "-log_view"])
from petsc4py import PETSc
from cufem import CompileOptions, MeshGPU
from cufem.petsc import MatShell
from tests.correctness.test_simplex_mvp import _build_lagrange_dofmap, _unit_square_triangles

coords, coord_dm = _unit_square_triangles(6, 6)
dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, basix.CellType.triangle, 2)
n_dofs = dof_coords.shape[0]
mins, maxs = dof_coords.min(axis=0), dof_coords.max(axis=0)
bc = np.where(
    (dof_coords[:, 0] <= mins[0] + 1e-6) | (dof_coords[:, 0] >= maxs[0] - 1e-6) |
    (dof_coords[:, 1] <= mins[1] + 1e-6) | (dof_coords[:, 1] >= maxs[1] - 1e-6)
)[0].astype(np.int32)

dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 2))
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc) as mesh, \\
     MatShell(a, mesh, compile_options=CompileOptions()) as shell:
    x, b = shell.create_vecs()
    b.set(1.0)
    x.set(0.0)
    ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
    ksp.setOperators(shell.mat)
    ksp.setType(PETSc.KSP.Type.CG)
    ksp.getPC().setType(PETSc.PC.Type.JACOBI)
    ksp.setTolerances(rtol=1e-10, max_it=200)
    ksp.setUp()
    # Warm up so device vectors are already on GPU before timed solve stage
    ksp.solve(b, x)
    stage = PETSc.Log.Stage("GPU_SOLVE_ONLY")
    stage.push()
    x.set(0.0)
    ksp.solve(b, x)
    stage.pop()
    assert ksp.getConvergedReason() > 0
    ksp.destroy(); x.destroy(); b.destroy()
"""
    import os

    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    out = res.stdout
    # Locate the GPU_SOLVE_ONLY stage section and verify MatMult has 0 CpuToGpu and 0 GpuToCpu
    marker = "Event Stage 1: GPU_SOLVE_ONLY"
    assert marker in out, out
    stage_text = out.split(marker, 1)[1]
    matmult_lines = [ln for ln in stage_text.splitlines() if ln.strip().startswith("MatMult ")]
    assert matmult_lines, stage_text
    # Trailing -log_view columns: CpuToGpu_Count, CpuToGpu_Size, GpuToCpu_Count, GpuToCpu_Size, %F
    tokens = matmult_lines[0].split()
    # Columns near the end: count_c2g, size_c2g, count_g2c, size_g2c, pct_gpu
    c2g_count = int(tokens[-5])
    g2c_count = int(tokens[-3])
    assert c2g_count == 0, f"Unexpected CpuToGpu copies in MatMult: {matmult_lines[0]}"
    assert g2c_count == 0, f"Unexpected GpuToCpu copies in MatMult: {matmult_lines[0]}"


@pytest.mark.gpu
@pytest.mark.petsc
def test_zero_host_device_transfers_pc_jacobi_setup() -> None:
    """Verify PCJACOBI setup/apply has 0 host-device copies with fixdiagonal=False."""
    import os

    script = """
import basix, basix.ufl, numpy as np, ufl
import petsc4py
petsc4py.init(["test", "-log_view"])
from petsc4py import PETSc
from cufem import CompileOptions, MeshGPU
from cufem.petsc import MatShell, set_pc_jacobi_fix_diagonal
from tests.correctness.test_simplex_mvp import _build_lagrange_dofmap, _unit_square_triangles

coords, coord_dm = _unit_square_triangles(6, 6)
dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, basix.CellType.triangle, 2)
n_dofs = dof_coords.shape[0]
mins, maxs = dof_coords.min(axis=0), dof_coords.max(axis=0)
bc = np.where(
    (dof_coords[:, 0] <= mins[0] + 1e-6) | (dof_coords[:, 0] >= maxs[0] - 1e-6) |
    (dof_coords[:, 1] <= mins[1] + 1e-6) | (dof_coords[:, 1] >= maxs[1] - 1e-6)
)[0].astype(np.int32)

dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 2))
u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

with MeshGPU(coords, coord_dm, dofmap, num_dofs=n_dofs, bc_dofs=bc) as mesh, \\
     MatShell(a, mesh, compile_options=CompileOptions()) as shell:
    x, b = shell.create_vecs()
    b.set(1.0)
    x.set(0.0)
    ksp = PETSc.KSP().create(comm=PETSc.COMM_SELF)
    ksp.setOperators(shell.mat)
    ksp.setType(PETSc.KSP.Type.CG)
    pc = ksp.getPC()
    pc.setType(PETSc.PC.Type.JACOBI)
    set_pc_jacobi_fix_diagonal(pc, False)
    ksp.setTolerances(rtol=1e-10, max_it=200)
    ksp.setUp()
    ksp.solve(b, x)
    stage = PETSc.Log.Stage("GPU_SOLVE_ONLY")
    stage.push()
    shell.mat.stateIncrease()
    x.set(0.0)
    ksp.solve(b, x)
    stage.pop()
    assert ksp.getConvergedReason() > 0
    ksp.destroy(); x.destroy(); b.destroy()
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    out = res.stdout
    marker = "Event Stage 1: GPU_SOLVE_ONLY"
    assert marker in out, out
    stage_text = out.split(marker, 1)[1]
    for ev_name, check_c2g, check_g2c in (("PCSetUp", False, True), ("PCApply", True, False)):
        lines = [ln for ln in stage_text.splitlines() if ln.strip().startswith(f"{ev_name} ")]
        assert lines, f"Missing {ev_name} in stage:\n{stage_text}"
        tokens = lines[0].split()
        c2g_count = int(tokens[-5])
        g2c_count = int(tokens[-3])
        if check_c2g:
            assert c2g_count == 0, f"Unexpected CpuToGpu copies in {ev_name}: {lines[0]}"
        if check_g2c:
            assert g2c_count == 0, f"Unexpected GpuToCpu copies in {ev_name}: {lines[0]}"


@pytest.mark.gpu
@pytest.mark.petsc
def test_vec_stride_minmax_parity() -> None:
    """Verify GPU vec_stride_minmax matches PETSc strideMin/strideMax with 0 spills & read-only."""
    from cufem.petsc import create_cuda_vec, petsc_scalar_type, vec_stride_minmax
    from cufem.petsc.vec_interop import _STRIDE_MINMAX_KERNELS

    rng = np.random.default_rng(12345)
    scalar_type = petsc_scalar_type()
    dtype = np.float32 if scalar_type == "float32" else np.float64

    for bs in (1, 2, 4, 9):
        for n_nodes in (1, 17, 1000, 100_000):
            data = rng.standard_normal((n_nodes, bs)).astype(dtype)
            # Inject sharp negative/positive extremes at non-aligned indices
            data[0, 0] = dtype(-1234.5)
            data[-1, -1] = dtype(9876.25)
            vec = create_cuda_vec(n_nodes * bs, block_size=bs)
            try:
                vec.setArray(data.ravel())
                # Trigger GPU upload cleanly before testing read-only state preservation
                vec.norm()
                state_before = int(vec.stateGet())

                mins_inferred, maxs_inferred = vec_stride_minmax(vec)
                mins_explicit, maxs_explicit = vec_stride_minmax(vec, block_size=bs)
                assert int(vec.stateGet()) == state_before

                np.testing.assert_array_equal(mins_inferred, mins_explicit)
                np.testing.assert_array_equal(maxs_inferred, maxs_explicit)

                exp_mins = np.array([vec.strideMin(c)[1] for c in range(bs)], dtype=np.float64)
                exp_maxs = np.array([vec.strideMax(c)[1] for c in range(bs)], dtype=np.float64)
                np.testing.assert_array_equal(mins_inferred, exp_mins)
                np.testing.assert_array_equal(maxs_inferred, exp_maxs)
            finally:
                vec.destroy()

    # Zero-local-size edge case
    vec_empty = create_cuda_vec(0, block_size=4)
    try:
        mins_e, maxs_e = vec_stride_minmax(vec_empty, block_size=4)
        assert mins_e.shape == (4,) and maxs_e.shape == (4,)
        assert np.all(np.isposinf(mins_e))
        assert np.all(np.isneginf(maxs_e))
    finally:
        vec_empty.destroy()

    # Check compiled kernel has 0 B local-memory register spills
    matched = [k for (_, st), k in _STRIDE_MINMAX_KERNELS.items() if st == scalar_type]
    assert matched, "Expected cached cufc_vec_stride_minmax kernel"
    for ker in matched:
        assert int(ker.stats.local_size_bytes) == 0, (
            f"Unexpected local-memory spill in cufc_vec_stride_minmax: "
            f"{ker.stats.local_size_bytes} B"
        )


@pytest.mark.gpu
@pytest.mark.petsc
def test_vec_stride_minmax_zero_petsc_d2h_transfers() -> None:
    """Verify vec_stride_minmax performs zero PETSc VecCUDACopyFrom transfers."""
    import os

    script = """
import numpy as np
import petsc4py
petsc4py.init(["test", "-log_view"])
from petsc4py import PETSc
from cufem.petsc import create_cuda_vec, vec_stride_minmax

n_nodes, bs = 10000, 4
vec = create_cuda_vec(n_nodes * bs, block_size=bs)
data = np.linspace(-5.0, 7.5, n_nodes * bs, dtype=PETSc.ScalarType)
vec.setArray(data)
# Warmup compile + push vector to GPU
vec.scale(1.0)
vec_stride_minmax(vec, block_size=bs)

stage = PETSc.Log.Stage("STRIDE_MINMAX_ONLY")
stage.push()
mins, maxs = vec_stride_minmax(vec, block_size=bs)
stage.pop()

np.testing.assert_allclose(mins[0], data[0::bs].min(), rtol=1e-6, atol=1e-6)
np.testing.assert_allclose(maxs[-1], data[bs-1::bs].max(), rtol=1e-6, atol=1e-6)
vec.destroy()
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(Path(__file__).resolve().parents[2])
    res = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        check=True,
        env=env,
    )
    out = res.stdout
    marker = "Event Stage 1: STRIDE_MINMAX_ONLY"
    assert marker in out, out
    stage_text = out.split(marker, 1)[1]
    assert "VecCUDACopyFrom" not in stage_text, (
        f"Unexpected VecCUDACopyFrom in STRIDE_MINMAX_ONLY:\n{stage_text}"
    )


@pytest.mark.gpu
@pytest.mark.petsc
def test_compact_bc_helpers_and_refresh() -> None:
    """Verify compact O(num_bc_dofs) BC helpers (mult, multAdd, diag, BlockJacobi, refresh_bcs)."""
    from cufem.petsc import BlockJacobiPC, SNESProblem

    opts = CompileOptions()
    coords, coord_dm = _unit_square_triangles(4, 4)
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, basix.CellType.triangle, 1)
    n_sc = dof_coords.shape[0]
    bs = 2
    n_tot = n_sc * bs

    left_nodes = np.where(dof_coords[:, 0] <= 1e-6)[0].astype(np.int32)
    right_nodes = np.where(dof_coords[:, 0] >= 1.0 - 1e-6)[0].astype(np.int32)
    bc_left = np.sort(np.concatenate([left_nodes * bs, left_nodes * bs + 1])).astype(np.int32)
    bc_both_scalar = np.sort(np.concatenate([left_nodes, right_nodes])).astype(np.int32)

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    V_s = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1))
    V_v = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1, shape=(bs,)))

    # 1. Scalar MatShell mult + multAdd (cufc_add_bc_identity) + getDiagonal
    u_s, v_s = ufl.TrialFunction(V_s), ufl.TestFunction(V_s)
    a_s = (ufl.inner(ufl.grad(u_s), ufl.grad(v_s)) + u_s * v_s) * ufl.dx
    with (
        MeshGPU(coords, coord_dm, dofmap, num_dofs=n_sc, bc_dofs=left_nodes) as mesh_s,
        MatShell(a_s, mesh_s, compile_options=opts, warn_on_spills=False) as shell,
    ):
        x, y = shell.create_vecs()
        y2 = shell.create_vecs()[0]
        rng = np.random.default_rng(7)
        x_np = rng.standard_normal(n_sc)
        y0_np = rng.standard_normal(n_sc)
        x.setArray(x_np)
        shell.mat.mult(x, y)
        y2.setArray(y0_np)
        shell.mat.multAdd(x, y2, y2)
        d = shell.mat.getDiagonal()

        y_np = y.getArray(readonly=True)
        y2_np = y2.getArray(readonly=True)
        d_np = d.getArray(readonly=True)
        np.testing.assert_allclose(y_np[left_nodes], x_np[left_nodes], rtol=1e-13, atol=1e-13)
        np.testing.assert_allclose(
            y2_np[left_nodes], y0_np[left_nodes] + x_np[left_nodes], rtol=1e-13, atol=1e-13
        )
        np.testing.assert_allclose(d_np[left_nodes], 1.0, rtol=1e-13, atol=1e-13)
        x.destroy()
        y.destroy()
        y2.destroy()
        d.destroy()

    # 2. Vector BlockJacobiPC (cufc_apply_bc_block_diagonal_eye) with bs=2
    u_v, v_v = ufl.TrialFunction(V_v), ufl.TestFunction(V_v)
    a_v = (ufl.inner(ufl.grad(u_v), ufl.grad(v_v)) + u_v[0] * v_v[1] + ufl.inner(u_v, v_v)) * ufl.dx
    with (
        MeshGPU(
            coords, coord_dm, dofmap, num_dofs=n_sc, block_size=bs, bc_dofs=bc_left
        ) as mesh_v,
        MatShell(a_v, mesh_v, compile_options=opts, warn_on_spills=False) as shell_v,
    ):
        bj = BlockJacobiPC(a_v, mesh_v, compile_options=opts, warn_on_spills=False)
        pc_v = PETSc.PC().create(comm=PETSc.COMM_SELF)
        x_v, y_v = shell_v.create_vecs()
        try:
            pc_v.setOperators(shell_v.mat)
            bj.attach(pc_v)
            pc_v.setUp()
            x_v_np = np.arange(1, n_tot + 1, dtype=np.float64)
            x_v.setArray(x_v_np)
            pc_v.apply(x_v, y_v)
            np.testing.assert_allclose(
                y_v.getArray(readonly=True)[bc_left], x_v_np[bc_left], rtol=1e-12, atol=1e-12
            )
        finally:
            x_v.destroy()
            y_v.destroy()
            pc_v.destroy()
            bj.destroy()

    # 3. SNESProblem.refresh_bcs() changing BC count (left -> both -> empty)
    w = ufl.Coefficient(V_s)
    F = (ufl.inner(ufl.grad(w), ufl.grad(v_s)) + (w + 0.1 * w**3) * v_s - 1.0 * v_s) * ufl.dx
    g_left = np.full(n_sc, 0.5, dtype=np.float64)
    with (
        MeshGPU(
            coords, coord_dm, dofmap, num_dofs=n_sc, bc_dofs=left_nodes, bc_values=g_left
        ) as mesh_r,
        SNESProblem(F, w, mesh_r, compile_options=opts, warn_on_spills=False) as prob,
    ):
        prob.snes.setTolerances(rtol=1e-11, atol=1e-12, max_it=20)
        u_sol = prob.create_vec()
        prob.snes.solve(None, u_sol)
        assert prob.snes.getConvergedReason() > 0
        np.testing.assert_allclose(
            u_sol.getArray(readonly=True)[left_nodes], 0.5, rtol=1e-10, atol=1e-10
        )

        g_both = np.full(n_sc, 1.25, dtype=np.float64)
        mesh_r.set_bcs(bc_both_scalar, bc_values=g_both)
        prob.refresh_bcs()
        u_sol.set(0.0)
        prob.snes.solve(None, u_sol)
        assert prob.snes.getConvergedReason() > 0
        np.testing.assert_allclose(
            u_sol.getArray(readonly=True)[right_nodes], 1.25, rtol=1e-10, atol=1e-10
        )

        # Transition to empty BCs (0 BC DOFs)
        mesh_r.set_bcs(None)
        prob.refresh_bcs()
        u_sol.set(0.0)
        prob.snes.solve(None, u_sol)
        assert prob.snes.getConvergedReason() > 0
        u_sol.destroy()


@pytest.mark.gpu
@pytest.mark.petsc
def test_vec_stride_minmax_nan_inf_and_cache_clear() -> None:
    """Verify NaN/Inf propagation in vec_stride_minmax and clear_kernel_cache() cleanup."""
    from cufem.cufc.jit import clear_kernel_cache
    from cufem.petsc import create_cuda_vec, petsc_scalar_type, vec_stride_minmax
    from cufem.petsc.vec_interop import _STRIDE_MINMAX_KERNELS

    scalar_type = petsc_scalar_type()
    dtype = np.float32 if scalar_type == "float32" else np.float64
    rng = np.random.default_rng(7)

    for bs in (1, 4, 9):
        n_nodes = 513
        # 1. Single NaN in one component + +-inf in component 0
        data = rng.standard_normal((n_nodes, bs)).astype(dtype)
        c_nan = min(1, bs - 1)
        data[260, c_nan] = dtype(np.nan)
        if bs > 1:
            data[3, 0] = dtype(-np.inf)
            data[511, 0] = dtype(np.inf)
        vec = create_cuda_vec(n_nodes * bs, block_size=bs)
        try:
            vec.setArray(data.ravel())
            vec.norm()
            mins, maxs = vec_stride_minmax(vec, block_size=bs)
            assert np.isnan(mins[c_nan]) and np.isnan(maxs[c_nan])
            if bs > 1:
                assert np.isneginf(mins[0]) and np.isposinf(maxs[0])
            for c in range(bs):
                if c == c_nan or (bs > 1 and c == 0):
                    continue
                np.testing.assert_array_equal(mins[c], np.float64(data[:, c].min()))
                np.testing.assert_array_equal(maxs[c], np.float64(data[:, c].max()))

            # 2. All-NaN vector must return (NaN, NaN), never (+inf, -inf)
            all_nan = np.full((n_nodes, bs), np.nan, dtype=dtype)
            vec.setArray(all_nan.ravel())
            vec.norm()
            mins_n, maxs_n = vec_stride_minmax(vec, block_size=bs)
            assert np.all(np.isnan(mins_n))
            assert np.all(np.isnan(maxs_n))
        finally:
            vec.destroy()

    # 3. clear_kernel_cache() clears _STRIDE_MINMAX_KERNELS and repopulates cleanly
    assert _STRIDE_MINMAX_KERNELS
    clear_kernel_cache()
    assert len(_STRIDE_MINMAX_KERNELS) == 0

    vec_sm = create_cuda_vec(16, block_size=4)
    try:
        vec_sm.setArray(np.arange(16, dtype=dtype))
        vec_sm.norm()
        mins_s, maxs_s = vec_stride_minmax(vec_sm, block_size=4)
        np.testing.assert_array_equal(mins_s, [0.0, 1.0, 2.0, 3.0])
        np.testing.assert_array_equal(maxs_s, [12.0, 13.0, 14.0, 15.0])
    finally:
        vec_sm.destroy()
    matched = [k for (_, st), k in _STRIDE_MINMAX_KERNELS.items() if st == scalar_type]
    assert matched
    for ker in matched:
        assert int(ker.stats.local_size_bytes) == 0


@pytest.mark.gpu
def test_mesh_gpu_set_bcs_bounds_validation() -> None:
    """Verify MeshGPU.set_bcs() rejects negative, OOB, and non-integer BC indices."""
    coords, coord_dm = _unit_square_triangles(2, 2)
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, basix.CellType.triangle, 1)
    n_sc = dof_coords.shape[0]
    bs = 2
    n_tot = n_sc * bs
    valid_bcs = np.array([0, 2, n_tot - 1], dtype=np.int32)

    with MeshGPU(
        coords, coord_dm, dofmap, num_dofs=n_sc, block_size=bs, bc_dofs=valid_bcs
    ) as mesh:
        for bad_bcs in (
            np.array([-1], dtype=np.int32),
            np.array([n_tot], dtype=np.int32),
            np.array([0, n_tot + 5], dtype=np.int64),
            np.array([0.5], dtype=np.float64),
        ):
            with pytest.raises(ValueError):
                mesh.set_bcs(bad_bcs)
            # Existing valid BCs must remain intact after failed validation.
            assert mesh.num_bc_dofs == valid_bcs.size
            assert mesh._host_bc_dofs is not None
            np.testing.assert_array_equal(mesh._host_bc_dofs, valid_bcs)

        mesh.set_bcs([])
        assert mesh.num_bc_dofs == 0
        assert mesh.d_bc_mask is None


@pytest.mark.gpu
def test_matshell_rectangular_lift_rhs_raises() -> None:
    """Verify MatShell.lift_rhs rejects rectangular operators (trial_mesh is not mesh)."""
    coords, coord_dm = _unit_square_triangles(2, 2)
    dm2, c2 = _build_lagrange_dofmap(coords, coord_dm, basix.CellType.triangle, 2)
    dm1, c1 = _build_lagrange_dofmap(coords, coord_dm, basix.CellType.triangle, 1)
    cell = "triangle"
    msh_ufl = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    V2 = ufl.FunctionSpace(msh_ufl, basix.ufl.element("Lagrange", cell, 2))
    V1 = ufl.FunctionSpace(msh_ufl, basix.ufl.element("Lagrange", cell, 1))
    u1, v2 = ufl.TrialFunction(V1), ufl.TestFunction(V2)
    a_rect = u1 * v2 * ufl.dx

    opts = CompileOptions(use_cache=True)
    with (
        MeshGPU(coords, coord_dm, dm2, num_dofs=c2.shape[0]) as m2,
        MeshGPU(coords, coord_dm, dm1, num_dofs=c1.shape[0]) as m1,
        MatShell(a_rect, m2, trial_mesh=m1, compile_diagonal=False, compile_options=opts) as sh,
    ):
        _, b = sh.create_vecs()
        try:
            with pytest.raises(ValueError, match="square operator"):
                sh.lift_rhs(b)
        finally:
            b.destroy()


@pytest.mark.gpu
def test_block_snes_mismatched_device_id_raises() -> None:
    """Verify BlockSNESProblem rejects meshes residing on different CUDA devices."""
    from types import SimpleNamespace

    from cufem.petsc.block_snes import BlockSNESProblem
    from cufem.petsc.vec_interop import petsc_scalar_type

    st = petsc_scalar_type()
    cell = "triangle"
    msh_ufl = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    V = ufl.FunctionSpace(msh_ufl, basix.ufl.element("Lagrange", cell, 1))
    u0, u1 = ufl.Coefficient(V), ufl.Coefficient(V)
    v0, v1 = ufl.TestFunction(V), ufl.TestFunction(V)
    m0 = SimpleNamespace(scalar_type=st, device_id=0)
    m1 = SimpleNamespace(scalar_type=st, device_id=1)

    with pytest.raises(ValueError, match="same CUDA device"):
        BlockSNESProblem([u0 * v0 * ufl.dx, u1 * v1 * ufl.dx], [u0, u1], [m0, m1])  # type: ignore[list-item]


@pytest.mark.gpu
def test_snes_and_ts_prebound_p_form_with_coeff_and_const() -> None:
    """Verify pre-bound P_form matches Jacobian action/diag with coeff, const, and owned_meshes."""
    from cufem.petsc.snes import SNESProblem
    from cufem.petsc.ts import TSProblem

    coords, coord_dm = _unit_square_triangles(3, 3)
    dofmap, dof_coords = _build_lagrange_dofmap(coords, coord_dm, basix.CellType.triangle, 1)
    n_sc = dof_coords.shape[0]
    bc = np.flatnonzero(np.isclose(dof_coords[:, 0], 0.0)).astype(np.int32)
    g_vals = np.zeros(n_sc, dtype=np.float64)

    cell = "triangle"
    msh_ufl = ufl.Mesh(basix.ufl.element("Lagrange", cell, 1, shape=(2,)))
    V = ufl.FunctionSpace(msh_ufl, basix.ufl.element("Lagrange", cell, 1))
    u, udot, kappa = ufl.Coefficient(V), ufl.Coefficient(V), ufl.Coefficient(V)
    ut, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    alpha = ufl.Constant(msh_ufl)
    shift_c = ufl.Constant(msh_ufl)

    rng = np.random.default_rng(42)
    kappa_np = 1.0 + 0.5 * rng.random(n_sc)
    u_np = rng.standard_normal(n_sc)
    ud_np = rng.standard_normal(n_sc)
    dx_np = rng.standard_normal(n_sc)
    opts = CompileOptions(use_cache=True)

    F_snes = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * ufl.dx
    P_snes = (kappa * ufl.inner(ufl.grad(ut), ufl.grad(v)) + alpha * ut * v) * ufl.dx
    mesh_s = MeshGPU(coords, coord_dm, dofmap, num_dofs=n_sc, bc_dofs=bc, bc_values=g_vals)
    with SNESProblem(
        F_snes,
        u,
        mesh_s,
        P_form=P_snes,
        coeff_arrays={kappa: kappa_np},
        constants={alpha: 2.0},
        compile_options=opts,
        warn_on_spills=False,
        owned_meshes=(mesh_s,),
    ) as prob:
        uv, dxv, yj, yp, dj, dp = (prob.create_vec() for _ in range(6))
        try:
            uv.setArray(u_np)
            dxv.setArray(dx_np)
            prob._update_jacobian(prob.snes, uv, prob.jac_mat, prob.p_mat)
            prob.jac_mat.mult(dxv, yj)
            prob.p_mat.mult(dxv, yp)
            prob.jac_mat.getDiagonal(dj)
            prob.p_mat.getDiagonal(dp)
            np.testing.assert_allclose(yp.getArray(readonly=True), yj.getArray(readonly=True))
            np.testing.assert_allclose(dp.getArray(readonly=True), dj.getArray(readonly=True))
            assert prob._bound_p is not None and prob._bound_p_diag is not None
            # Update coeff + constant and verify pre-bound P_form stays synchronized.
            prob.update_coefficient(kappa, kappa_np * 1.7)
            prob.update_constants({alpha: 3.5})
            prob.jac_mat.mult(dxv, yj)
            prob.p_mat.mult(dxv, yp)
            np.testing.assert_allclose(yp.getArray(readonly=True), yj.getArray(readonly=True))
        finally:
            for vec in (uv, dxv, yj, yp, dj, dp):
                vec.destroy()
    assert mesh_s._closed

    F_ts = (
        udot * v + kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v
    ) * ufl.dx
    P_ts = (
        shift_c * ut * v + kappa * ufl.inner(ufl.grad(ut), ufl.grad(v)) + alpha * ut * v
    ) * ufl.dx
    mesh_t = MeshGPU(coords, coord_dm, dofmap, num_dofs=n_sc, bc_dofs=bc, bc_values=g_vals)
    with TSProblem(
        F_ts,
        u,
        udot,
        mesh_t,
        P_form=P_ts,
        shift_constant=shift_c,
        coeff_arrays={kappa: kappa_np},
        constants={alpha: 2.0},
        compile_options=opts,
        warn_on_spills=False,
        owned_meshes=(mesh_t,),
    ) as prob:
        uv, udv, dxv, yj, yp, dj, dp = (prob.create_vec() for _ in range(7))
        try:
            uv.setArray(u_np)
            udv.setArray(ud_np)
            dxv.setArray(dx_np)
            prob._update_ijacobian(prob.ts, 0.0, uv, udv, 4.0, prob.jac_mat, prob.p_mat)
            prob.jac_mat.mult(dxv, yj)
            prob.p_mat.mult(dxv, yp)
            prob.jac_mat.getDiagonal(dj)
            prob.p_mat.getDiagonal(dp)
            np.testing.assert_allclose(yp.getArray(readonly=True), yj.getArray(readonly=True))
            np.testing.assert_allclose(dp.getArray(readonly=True), dj.getArray(readonly=True))
            assert prob._bound_p is not None and prob._bound_p_diag is not None
        finally:
            for vec in (uv, udv, dxv, yj, yp, dj, dp):
                vec.destroy()
    assert mesh_t._closed
