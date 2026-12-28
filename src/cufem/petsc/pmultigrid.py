"""Matrix-free GPU p-multigrid (PETSc PCMG) with exact Basix prolongation/restriction."""

from __future__ import annotations

from typing import Any

import basix
import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName, cpp_scalar_type, emit_constant_array
from cufem.cufc.frontend.basix_tables import extract_basix_element
from cufem.cufc.jit.nvrtc_backend import CompileOptions, compile_cuda_kernel, to_device
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.petsc._halo import HaloExchange
from cufem.petsc.matshell import MatShell
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    get_petsc_stream,
    mpi_compile_guard,
    petsc_scalar_type,
    petsc_vec_buffer,
    set_pc_jacobi_fix_diagonal,
)
from cufem.runtime.mesh_gpu import MeshGPU


def _generate_p_transfer_source(
    interp_matrix: npt.NDArray[np.float64],
    block_size: int,
    scalar_type: ScalarTypeName,
    tag: str,
) -> str:
    """Emit spill-free GPU prolongation (P) and exact-adjoint restriction (P^T) kernels.

    Uses inverse fine-DOF multiplicity ``inv_mult[i] = 1 / count(cells containing i)`` so:
      - ``P u_c`` reproduces ``P_loc u_c`` identically on continuous C0 functions, and
      - ``<P u_c, v_f> == <u_c, P^T v_f>`` holds to machine precision!
    """
    n_f, n_c = interp_matrix.shape
    ctype = cpp_scalar_type(scalar_type)
    zero = "0.0f" if scalar_type == "float32" else "0.0"
    p_decl = emit_constant_array("c_P", interp_matrix, scalar_type)
    if interp_matrix.nbytes > 32768:
        p_decl = p_decl.replace("__constant__ ", "__device__ const ", 1)

    return f"""{p_decl}

extern "C" __global__ void __launch_bounds__(128, 2)
cufc_p_prolong_{tag}(
    int num_cells,
    const int* __restrict__ coarse_dofmap,
    const int* __restrict__ fine_dofmap,
    const {ctype}* __restrict__ inv_mult,
    const unsigned char* __restrict__ coarse_bc_mask,
    const unsigned char* __restrict__ fine_bc_mask,
    const {ctype}* __restrict__ u_coarse,
    {ctype}* __restrict__ u_fine
) {{
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= num_cells) return;
    const bool has_c_bc = (coarse_bc_mask != nullptr);
    const bool has_f_bc = (fine_bc_mask != nullptr);

    for (int i = 0; i < {n_f}; ++i) {{
        const int fdof_base = fine_dofmap[cell * {n_f} + i];
        const {ctype} scale = inv_mult[fdof_base];
        for (int comp = 0; comp < {block_size}; ++comp) {{
            const int fdof = ({block_size} > 1) ? (fdof_base * {block_size} + comp) : fdof_base;
            if (has_f_bc && fine_bc_mask[fdof]) continue;
            {ctype} acc = {zero};
            for (int j = 0; j < {n_c}; ++j) {{
                const int cdof_base = coarse_dofmap[cell * {n_c} + j];
                const int cdof = ({block_size} > 1) ? (cdof_base * {block_size} + comp) : cdof_base;
                const {ctype} uc = (has_c_bc && coarse_bc_mask[cdof]) ? {zero} : u_coarse[cdof];
                acc = fma(c_P[i * {n_c} + j], uc, acc);
            }}
            atomicAdd(&u_fine[fdof], scale * acc);
        }}
    }}
}}

extern "C" __global__ void __launch_bounds__(128, 2)
cufc_p_restrict_{tag}(
    int num_cells,
    const int* __restrict__ coarse_dofmap,
    const int* __restrict__ fine_dofmap,
    const {ctype}* __restrict__ inv_mult,
    const unsigned char* __restrict__ coarse_bc_mask,
    const unsigned char* __restrict__ fine_bc_mask,
    const {ctype}* __restrict__ v_fine,
    {ctype}* __restrict__ v_coarse
) {{
    const int cell = blockIdx.x * blockDim.x + threadIdx.x;
    if (cell >= num_cells) return;
    const bool has_c_bc = (coarse_bc_mask != nullptr);
    const bool has_f_bc = (fine_bc_mask != nullptr);

    for (int j = 0; j < {n_c}; ++j) {{
        const int cdof_base = coarse_dofmap[cell * {n_c} + j];
        for (int comp = 0; comp < {block_size}; ++comp) {{
            const int cdof = ({block_size} > 1) ? (cdof_base * {block_size} + comp) : cdof_base;
            if (has_c_bc && coarse_bc_mask[cdof]) continue;
            {ctype} acc = {zero};
            for (int i = 0; i < {n_f}; ++i) {{
                const int fdof_base = fine_dofmap[cell * {n_f} + i];
                const int fdof = ({block_size} > 1) ? (fdof_base * {block_size} + comp) : fdof_base;
                const {ctype} vf = (has_f_bc && fine_bc_mask[fdof])
                    ? {zero} : (inv_mult[fdof_base] * v_fine[fdof]);
                acc = fma(c_P[i * {n_c} + j], vf, acc);
            }}
            atomicAdd(&v_coarse[cdof], acc);
        }}
    }}
}}
"""


class _PTransferContext:
    def __init__(self, owner: PTransferMat) -> None:
        self._owner = owner

    def mult(self, mat: Any, x_coarse: Any, y_fine: Any) -> None:
        self._owner._prolong(x_coarse, y_fine)

    def multTranspose(self, mat: Any, x_fine: Any, y_coarse: Any) -> None:  # noqa: N802
        self._owner._restrict(x_fine, y_coarse)


class PTransferMat:
    """GPU-resident matrix-free prolongation ``P`` and exact-adjoint restriction ``P^T``."""

    def __init__(
        self,
        coarse_element: Any,
        fine_element: Any,
        coarse_mesh: MeshGPU,
        fine_mesh: MeshGPU,
        *,
        comm: Any | None = None,
        compile_options: CompileOptions | None = None,
    ) -> None:
        PETSc = _import_petsc()
        scalar_type = petsc_scalar_type()
        self.coarse_mesh = coarse_mesh
        self.fine_mesh = fine_mesh
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self._stream = get_petsc_stream()

        be_c, bs_c, _ = extract_basix_element(coarse_element)
        be_f, bs_f, _ = extract_basix_element(fine_element)
        if bs_c != bs_f:
            raise ValueError(f"Block size mismatch between coarse ({bs_c}) and fine ({bs_f}).")
        if coarse_mesh.num_cells != fine_mesh.num_cells:
            raise ValueError("p-multigrid transfer requires identical cell count across levels.")

        interp = np.asarray(basix.compute_interpolation_operator(be_c, be_f), dtype=np.float64)
        # Note: Basix returns shape (ndof_fine, ndof_coarse) when mapping coarse -> fine
        if interp.shape != (be_f.dim, be_c.dim):
            raise RuntimeError(
                f"Unexpected Basix interpolation matrix shape {interp.shape}, "
                f"expected {(be_f.dim, be_c.dim)}."
            )

        tag = f"p{be_c.degree}_to_p{be_f.degree}_{be_c.cell_type.name}"
        src = _generate_p_transfer_source(interp, bs_c, scalar_type, tag)
        self.prolong_kernel = mpi_compile_guard(
            self.comm,
            lambda: compile_cuda_kernel(
                src,
                f"cufc_p_prolong_{tag}",
                options=compile_options,
                device_id=fine_mesh.device_id,
                block_size=128,
                warn_on_spills=False,
            ),
        )
        self.restrict_kernel = mpi_compile_guard(
            self.comm,
            lambda: compile_cuda_kernel(
                src,
                f"cufc_p_restrict_{tag}",
                options=compile_options,
                device_id=fine_mesh.device_id,
                block_size=128,
                warn_on_spills=False,
            ),
        )

        is_dist = comm_size(self.comm) > 1
        self._coarse_halo: HaloExchange | None = (
            HaloExchange(coarse_mesh, self.comm, stream=self._stream) if is_dist else None
        )
        self._fine_halo: HaloExchange | None = (
            HaloExchange(fine_mesh, self.comm, stream=self._stream) if is_dist else None
        )

        # Precompute globally exact inverse multiplicity 1 / count(cells sharing fine scalar DOF)
        counts = np.bincount(
            fine_mesh._host_test_dofmap[: fine_mesh.num_cells].ravel(),
            minlength=fine_mesh.num_scalar_dofs,
        ).astype(np.float64)
        if self._fine_halo is not None:
            g_cnt, l_cnt, sc_cnt = self._fine_halo.create_block_scatter(1)
            try:
                l_cnt.setArray(counts.astype(fine_mesh.dtype))
                g_cnt.zeroEntries()
                sc_cnt.scatter(
                    l_cnt, g_cnt, PETSc.InsertMode.ADD_VALUES, PETSc.ScatterMode.REVERSE
                )
                c_owned = np.asarray(g_cnt.getArray(readonly=True), dtype=np.float64)
                inv_owned = np.where(c_owned > 0, 1.0 / c_owned, 0.0).astype(fine_mesh.dtype)
                g_cnt.setArray(inv_owned)
                sc_cnt.scatter(
                    g_cnt, l_cnt, PETSc.InsertMode.INSERT_VALUES, PETSc.ScatterMode.FORWARD
                )
                inv_mult = np.array(
                    l_cnt.getArray(readonly=True), dtype=fine_mesh.dtype, copy=True
                )
            finally:
                sc_cnt.destroy()
                g_cnt.destroy()
                l_cnt.destroy()
        else:
            inv_mult = np.where(counts > 0, 1.0 / counts, 0.0).astype(fine_mesh.dtype)
        self._d_inv_mult = to_device(inv_mult, device=fine_mesh.device, stream=self._stream)

        self._ctx = _PTransferContext(self)
        self._mat = PETSc.Mat().createPython(
            ((fine_mesh.num_owned_total_dofs, None), (coarse_mesh.num_owned_total_dofs, None)),
            comm=self.comm,
        )
        self._mat.setPythonContext(self._ctx)
        self._mat.setVecType(PETSc.Vec.Type.CUDA)
        self._mat.setUp()
        self._destroyed = False

    @property
    def mat(self) -> Any:
        return self._mat

    def _launch_transfer(self, kernel: Any, x_vec: Any, y_vec: Any) -> None:
        n_cells = self.fine_mesh.num_cells
        if n_cells == 0:
            with petsc_vec_buffer(y_vec, "w") as d_y:
                d_y.fill(0, stream=self._stream)
            return
        grid = (n_cells + 127) // 128
        c_bc: Any = (
            self.coarse_mesh.d_bc_mask if self.coarse_mesh.d_bc_mask is not None else np.uint64(0)
        )
        f_bc: Any = (
            self.fine_mesh.d_bc_mask if self.fine_mesh.d_bc_mask is not None else np.uint64(0)
        )
        with petsc_vec_buffer(x_vec, "r") as d_x, petsc_vec_buffer(y_vec, "w") as d_y:
            d_y.fill(0, stream=self._stream)
            kernel.launch(
                self._stream,
                grid,
                128,
                np.int32(n_cells),
                self.coarse_mesh.get_test_dofmap(DofmapLayout.AOS),
                self.fine_mesh.get_test_dofmap(DofmapLayout.AOS),
                self._d_inv_mult,
                c_bc,
                f_bc,
                d_x,
                d_y,
            )

    def _prolong(self, x_coarse: Any, y_fine: Any) -> None:
        if self._coarse_halo is not None and self._fine_halo is not None:
            xc_loc = self._coarse_halo.global_to_local(x_coarse)
            self._launch_transfer(self.prolong_kernel, xc_loc, self._fine_halo.y_local)
            self._fine_halo.local_to_global_add(
                self._fine_halo.y_local, y_fine, zero_output=True
            )
            return
        self._launch_transfer(self.prolong_kernel, x_coarse, y_fine)

    def _restrict(self, x_fine: Any, y_coarse: Any) -> None:
        if self._coarse_halo is not None and self._fine_halo is not None:
            xf_loc = self._fine_halo.global_to_local(x_fine)
            self._launch_transfer(self.restrict_kernel, xf_loc, self._coarse_halo.y_local)
            self._coarse_halo.local_to_global_add(
                self._coarse_halo.y_local, y_coarse, zero_output=True
            )
            return
        self._launch_transfer(self.restrict_kernel, x_fine, y_coarse)

    def destroy(self) -> None:
        if self._destroyed:
            return
        if self._coarse_halo is not None:
            self._coarse_halo.destroy()
            self._coarse_halo = None
        if self._fine_halo is not None:
            self._fine_halo.destroy()
            self._fine_halo = None
        self._mat.destroy()
        self._d_inv_mult.close()
        self._destroyed = True

    def __enter__(self) -> PTransferMat:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


class PMultigrid:
    """100% GPU-resident matrix-free p-multigrid hierarchy wired to PETSc ``PCMG``.

    Parameters
    ----------
    levels:
        Sequence of ``(form, mesh, ufl_element)`` tuples ordered **coarsest to finest**
        (e.g., ``p=1``, ``p=2``, ``p=4``).
    """

    def __init__(
        self,
        levels: list[tuple[ufl.Form, MeshGPU, Any]],
        *,
        comm: Any | None = None,
        smoother_its: int = 2,
        coarse_max_it: int = 100,
        compile_options: CompileOptions | None = None,
    ) -> None:
        PETSc = _import_petsc()
        if len(levels) < 2:
            raise ValueError("PMultigrid requires at least 2 polynomial levels.")
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self.smoother_its = smoother_its
        self.coarse_max_it = coarse_max_it

        self.level_shells: list[MatShell] = [
            MatShell(
                form,
                mesh,
                comm=self.comm,
                compile_diagonal=True,
                compile_options=compile_options,
            )
            for form, mesh, _ in levels
        ]
        self.transfers: list[PTransferMat] = [
            PTransferMat(
                levels[i][2],
                levels[i + 1][2],
                levels[i][1],
                levels[i + 1][1],
                comm=self.comm,
                compile_options=compile_options,
            )
            for i in range(len(levels) - 1)
        ]
        self._destroyed = False

    @property
    def fine_shell(self) -> MatShell:
        return self.level_shells[-1]

    def configure_pc(self, pc: Any) -> None:
        """Configure a PETSc ``PC`` as a matrix-free GPU ``PCMG`` V-cycle preconditioner."""
        PETSc = _import_petsc()
        n_levels = len(self.level_shells)
        pc.setType(PETSc.PC.Type.MG)
        pc.setMGLevels(n_levels)
        pc.setMGType(PETSc.PC.MGType.MULTIPLICATIVE)

        for lvl in range(1, n_levels):
            pc.setMGInterpolation(lvl, self.transfers[lvl - 1].mat)
            pc.setMGRestriction(lvl, self.transfers[lvl - 1].mat)
            smoother = pc.getMGSmoother(lvl)
            smoother.setOperators(self.level_shells[lvl].mat)
            smoother.setType(PETSc.KSP.Type.CHEBYSHEV)
            smoother.setTolerances(max_it=self.smoother_its)
            smoother.getPC().setType(PETSc.PC.Type.JACOBI)
            set_pc_jacobi_fix_diagonal(smoother.getPC(), False)

        coarse_ksp = pc.getMGCoarseSolve()
        coarse_ksp.setOperators(self.level_shells[0].mat)
        coarse_ksp.setType(PETSc.KSP.Type.CG)
        coarse_ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        set_pc_jacobi_fix_diagonal(coarse_ksp.getPC(), False)
        coarse_ksp.setTolerances(rtol=1e-6, max_it=self.coarse_max_it)

    def create_ksp(self, *, rtol: float = 1e-10, max_it: int = 200) -> Any:
        """Build a GPU-resident PETSc CG KSP preconditioned by this p-multigrid hierarchy."""
        PETSc = _import_petsc()
        ksp = PETSc.KSP().create(comm=self.comm)
        ksp.setOperators(self.fine_shell.mat)
        ksp.setType(PETSc.KSP.Type.CG)
        ksp.setTolerances(rtol=rtol, atol=1e-13, max_it=max_it)
        self.configure_pc(ksp.getPC())
        return ksp

    def destroy(self) -> None:
        if self._destroyed:
            return
        for tr in self.transfers:
            tr.destroy()
        for sh in self.level_shells:
            sh.destroy()
        self._destroyed = True

    def __enter__(self) -> PMultigrid:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
