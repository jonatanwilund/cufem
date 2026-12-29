"""GPU-resident p-multigrid (PETSc PCMG) with exact Basix prolongation/restriction."""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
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
    orthonormalize_cuda_vecs,
    petsc_scalar_type,
    petsc_vec_buffer,
    set_pc_jacobi_fix_diagonal,
)
from cufem.runtime.mesh_gpu import MeshGPU

_PMG_PREFIX_COUNTER = itertools.count(1)
_CPU_ONLY_MAT_TYPES = frozenset(
    {"seqaij", "mpiaij", "aij", "seqbaij", "mpibaij", "baij", "seqsbaij", "mpisbaij", "sbaij"}
)
_DEFAULT_GPU_GAMG_OPTIONS: dict[str, Any] = {
    "mg_coarse_pc_gamg_threshold": 0.02,
    "mg_coarse_pc_gamg_process_eq_limit": 1000,
    "mg_coarse_pc_gamg_coarse_eq_limit": 500,
}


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
    """GPU-resident p-multigrid hierarchy wired to PETSc ``PCMG``.

    Supports pure matrix-free coarse solves as well as optional GPU-resident assembled
    sparse ``p=1`` coarse operators (e.g., ``MATAIJCUSPARSE`` with ``PCGAMG``),
    reusable ``fine_shell`` operators (e.g., from ``LinearProblem`` or ``BlockMatShell``),
    per-level coefficients/constants, configurable smoothers (including ``BlockJacobiPC``),
    and non-SPD outer Krylov solvers.

    Parameters
    ----------
    levels:
        Sequence of ``(form, mesh, ufl_element)`` tuples ordered **coarsest to finest**
        (e.g., ``p=1``, ``p=2``, ``p=4``).
    coarse_mat:
        Optional pre-assembled GPU-compatible PETSc ``Mat`` (e.g., ``MATAIJCUSPARSE``)
        replacing the coarsest level matrix-free ``MatShell``.
    fine_shell:
        Optional existing ``MatShell`` to reuse on the finest level without recompiling.
    """

    def __init__(
        self,
        levels: Sequence[tuple[ufl.Form, MeshGPU, Any]],
        *,
        comm: Any | None = None,
        coarse_mat: Any | None = None,
        owns_coarse_mat: bool = False,
        fine_shell: MatShell | None = None,
        owns_fine_shell: bool = False,
        level_coeff_arrays: Sequence[Mapping[Any, npt.NDArray[Any]] | None] | None = None,
        level_coeff_dofmaps: Sequence[Mapping[Any, npt.NDArray[np.int32]] | None] | None = None,
        level_constants: (
            Sequence[Mapping[Any, Any] | npt.NDArray[Any] | Sequence[float] | None] | None
        ) = None,
        smoother_its: int = 2,
        smoother_type: str = "chebyshev",
        smoother_pc_type: str = "jacobi",
        coarse_ksp_type: str | None = None,
        coarse_pc_type: str | None = None,
        coarse_rtol: float = 1e-6,
        coarse_max_it: int = 100,
        cycle_type: str = "v",
        mg_type: str = "multiplicative",
        options_prefix: str | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        owned_meshes: Sequence[MeshGPU] = (),
    ) -> None:
        PETSc = _import_petsc()
        n_levels = len(levels)
        if n_levels < 2:
            raise ValueError("PMultigrid requires at least 2 polynomial levels.")
        for label, seq in (
            ("level_coeff_arrays", level_coeff_arrays),
            ("level_coeff_dofmaps", level_coeff_dofmaps),
            ("level_constants", level_constants),
        ):
            if seq is not None and len(seq) != n_levels:
                raise ValueError(f"Expected {n_levels} entries for {label}, got {len(seq)}.")

        if cycle_type.lower() not in ("v", "w"):
            raise ValueError(f"Unsupported cycle_type={cycle_type!r}; expected 'v' or 'w'.")
        if mg_type.lower() not in ("multiplicative", "additive", "full", "kaskade"):
            raise ValueError(
                f"Unsupported mg_type={mg_type!r}; expected "
                "'multiplicative', 'additive', 'full', or 'kaskade'."
            )

        if coarse_mat is not None:
            m_type = str(coarse_mat.getType()).lower()
            if m_type in _CPU_ONLY_MAT_TYPES:
                raise ValueError(
                    f"coarse_mat has CPU-only PETSc type {m_type!r}, which cannot interoperate "
                    "with GPU PTransferMat. Convert it first via coarse_mat.convert('aijcusparse')."
                )
            nrows, ncols = coarse_mat.getLocalSize()
            expected_c = levels[0][1].num_owned_total_dofs
            if int(nrows) != expected_c or int(ncols) != expected_c:
                raise ValueError(
                    f"coarse_mat local size ({nrows}, {ncols}) does not match coarse mesh "
                    f"owned DOF count ({expected_c})."
                )

        if fine_shell is not None:
            fine_mesh = levels[-1][1]
            if (
                fine_shell.mesh.num_owned_total_dofs != fine_mesh.num_owned_total_dofs
                or fine_shell.mesh.block_size != fine_mesh.block_size
            ):
                raise ValueError(
                    "fine_shell mesh does not match finest level mesh dimensions/block_size."
                )

        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self._coarse_mat = coarse_mat
        self._owns_coarse_mat = owns_coarse_mat
        self.smoother_its = smoother_its
        self.smoother_type = smoother_type
        self.smoother_pc_type = smoother_pc_type
        self.coarse_ksp_type = coarse_ksp_type
        self.coarse_pc_type = coarse_pc_type
        self.coarse_rtol = coarse_rtol
        self.coarse_max_it = coarse_max_it
        self.cycle_type = cycle_type.lower()
        self.mg_type = mg_type.lower()
        self._options_prefix = options_prefix
        self._petsc_options: dict[str, Any] = dict(petsc_options) if petsc_options else {}
        self._applied_option_keys: list[str] = []
        self._nullspaces: list[Any] = []
        self.level_shells: list[MatShell | None] = []
        self._owned_shells: list[MatShell] = []
        self._owned_meshes: list[MeshGPU] = list(owned_meshes)
        self.transfers: list[PTransferMat] = []
        self._destroyed = False

        try:
            for idx, (form, mesh, _) in enumerate(levels):
                if idx == 0 and coarse_mat is not None:
                    self.level_shells.append(None)
                    continue
                if idx == n_levels - 1 and fine_shell is not None:
                    self.level_shells.append(fine_shell)
                    if owns_fine_shell:
                        self._owned_shells.append(fine_shell)
                    continue
                c_arr = level_coeff_arrays[idx] if level_coeff_arrays is not None else None
                c_dm = level_coeff_dofmaps[idx] if level_coeff_dofmaps is not None else None
                consts = level_constants[idx] if level_constants is not None else None
                sh = MatShell(
                    form,
                    mesh,
                    comm=self.comm,
                    coeff_arrays=c_arr or None,
                    coeff_dofmaps=c_dm or None,
                    constants=consts if consts is not None else None,
                    compile_diagonal=True,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                )
                self.level_shells.append(sh)
                self._owned_shells.append(sh)

            finest = self.level_shells[-1]
            assert finest is not None
            self._fine_shell: MatShell = finest

            for i in range(n_levels - 1):
                self.transfers.append(
                    PTransferMat(
                        levels[i][2],
                        levels[i + 1][2],
                        levels[i][1],
                        levels[i + 1][1],
                        comm=self.comm,
                        compile_options=compile_options,
                    )
                )
        except Exception:
            self.destroy()
            raise

    @property
    def fine_shell(self) -> MatShell:
        return self._fine_shell

    @property
    def coarse_mat(self) -> Any:
        """Return the coarsest-level PETSc ``Mat`` (assembled or matrix-free)."""
        if self._coarse_mat is not None:
            return self._coarse_mat
        sh0 = self.level_shells[0]
        assert sh0 is not None
        return sh0.mat

    def set_coarse_near_nullspace(
        self,
        vecs: Sequence[Any],
        *,
        constant: bool = False,
    ) -> Any:
        """Attach an orthonormalized near-nullspace (e.g., rigid-body modes) to the coarse mat."""
        PETSc = _import_petsc()
        ortho = orthonormalize_cuda_vecs(vecs)
        try:
            ns = PETSc.NullSpace().create(constant=constant, vectors=ortho, comm=self.comm)
        finally:
            for v in ortho:
                v.destroy()
        self.coarse_mat.setNearNullSpace(ns)
        self._nullspaces.append(ns)
        return ns

    def configure_pc(self, pc: Any) -> None:
        """Configure a PETSc ``PC`` as a GPU ``PCMG`` hierarchy preconditioner."""
        PETSc = _import_petsc()
        n_levels = len(self.level_shells)
        mg_type_map = {
            "multiplicative": PETSc.PC.MGType.MULTIPLICATIVE,
            "additive": PETSc.PC.MGType.ADDITIVE,
            "full": PETSc.PC.MGType.FULL,
            "kaskade": PETSc.PC.MGType.KASKADE,
        }
        cycle_map = {
            "v": PETSc.PC.MGCycleType.V,
            "w": PETSc.PC.MGCycleType.W,
        }

        c_pc = (
            self.coarse_pc_type
            if self.coarse_pc_type is not None
            else ("gamg" if self._coarse_mat is not None else "jacobi")
        )
        c_ksp = (
            self.coarse_ksp_type
            if self.coarse_ksp_type is not None
            else ("preonly" if c_pc.lower() in ("gamg", "hypre", "lu", "cholesky") else "cg")
        )
        has_options = bool(self._petsc_options) or c_pc.lower() == "gamg"

        if self._options_prefix is not None:
            pc.setOptionsPrefix(self._options_prefix)
        prefix = pc.getOptionsPrefix() or ""
        if has_options and prefix == "":
            prefix = f"cufem_pmg_{next(_PMG_PREFIX_COUNTER)}_"
            pc.setOptionsPrefix(prefix)
        pc.setType(PETSc.PC.Type.MG)
        pc.setMGLevels(n_levels)
        pc.setMGType(mg_type_map[self.mg_type])
        pc.setMGCycleType(cycle_map[self.cycle_type])

        for lvl in range(1, n_levels):
            pc.setMGInterpolation(lvl, self.transfers[lvl - 1].mat)
            pc.setMGRestriction(lvl, self.transfers[lvl - 1].mat)
            sh = self.level_shells[lvl]
            assert sh is not None
            smoother = pc.getMGSmoother(lvl)
            smoother.setOperators(sh.mat, sh.mat)
            smoother.setType(self.smoother_type)
            smoother.setTolerances(max_it=self.smoother_its)
            smoother_pc = smoother.getPC()
            if self.smoother_pc_type.lower() == "block_jacobi" and sh.mesh.block_size > 1:
                sh.attach_block_jacobi(smoother_pc)
            else:
                spc = (
                    "jacobi"
                    if self.smoother_pc_type.lower() == "block_jacobi"
                    else self.smoother_pc_type
                )
                smoother_pc.setType(spc)
                if spc.lower() == "jacobi":
                    set_pc_jacobi_fix_diagonal(smoother_pc, False)

        coarse_ksp = pc.getMGCoarseSolve()
        coarse_ksp.setOperators(self.coarse_mat, self.coarse_mat)
        coarse_ksp.setType(c_ksp)
        coarse_pc = coarse_ksp.getPC()
        sh0 = self.level_shells[0]
        if c_pc.lower() == "block_jacobi":
            if sh0 is not None and sh0.mesh.block_size > 1:
                sh0.attach_block_jacobi(coarse_pc)
            else:
                coarse_pc.setType("pbjacobi" if self._coarse_mat is not None else "jacobi")
                if self._coarse_mat is None:
                    set_pc_jacobi_fix_diagonal(coarse_pc, False)
        else:
            coarse_pc.setType(c_pc)
            if c_pc.lower() == "jacobi":
                set_pc_jacobi_fix_diagonal(coarse_pc, False)
            elif c_pc.lower() == "lu" and comm_size(self.comm) > 1:
                coarse_pc.setFactorSolverType("mumps")
        if c_ksp.lower() != "preonly":
            coarse_ksp.setTolerances(rtol=self.coarse_rtol, max_it=self.coarse_max_it)

        opts = PETSc.Options()
        pc_type_key = f"{prefix}pc_type"
        if prefix and pc_type_key in opts and str(opts[pc_type_key]).lower() != "mg":
            opts[pc_type_key] = "mg"

        if has_options:
            if c_pc.lower() == "gamg":
                for key, val in _DEFAULT_GPU_GAMG_OPTIONS.items():
                    if key in self._petsc_options:
                        continue
                    full_key = f"{prefix}{key}"
                    if full_key in opts:
                        continue
                    if full_key not in self._applied_option_keys:
                        self._applied_option_keys.append(full_key)
                    opts[full_key] = str(val)
            for key, val in self._petsc_options.items():
                if key == "pc_type" and str(val).lower() != "mg":
                    raise ValueError(
                        f"PMultigrid.configure_pc requires pc_type='mg', got {val!r}."
                    )
                full_key = f"{prefix}{key}"
                if full_key not in self._applied_option_keys:
                    self._applied_option_keys.append(full_key)
                opts[full_key] = "" if (val is None or val is True) else str(val)
            pc.setFromOptions()
            for lvl in range(1, n_levels):
                smoother = pc.getMGSmoother(lvl)
                smoother.setFromOptions()
                smoother.getPC().setFromOptions()
            coarse_ksp = pc.getMGCoarseSolve()
            coarse_ksp.setFromOptions()
            coarse_ksp.getPC().setFromOptions()

    def attach_to_fieldsplit(
        self,
        pc: Any,
        split: int = 0,
        *,
        sub_ksp_type: str = "preonly",
        rtol: float | None = None,
        max_it: int | None = None,
    ) -> Any:
        """Attach this ``PMultigrid`` PC to a ``PCFIELDSPLIT`` diagonal sub-block."""
        pc.setUp()
        sub_ksps = pc.getFieldSplitSubKSP()
        if not (0 <= split < len(sub_ksps)):
            raise IndexError(
                f"split index {split} out of range for PCFIELDSPLIT with {len(sub_ksps)} splits."
            )
        sub_ksp = sub_ksps[split]
        sub_ksp.setType(sub_ksp_type)
        if sub_ksp_type.lower() != "preonly" and (rtol is not None or max_it is not None):
            tol_kw: dict[str, Any] = {}
            if rtol is not None:
                tol_kw["rtol"] = rtol
            if max_it is not None:
                tol_kw["max_it"] = max_it
            sub_ksp.setTolerances(**tol_kw)
        self.configure_pc(sub_ksp.getPC())
        return sub_ksp

    def create_ksp(
        self,
        *,
        ksp_type: str = "cg",
        rtol: float = 1e-10,
        atol: float = 1e-13,
        max_it: int = 200,
    ) -> Any:
        """Build a GPU-resident PETSc ``KSP`` preconditioned by this p-multigrid hierarchy."""
        PETSc = _import_petsc()
        ksp = PETSc.KSP().create(comm=self.comm)
        ksp.setOperators(self.fine_shell.mat, self.fine_shell.mat)
        ksp.setType(ksp_type)
        ksp.setTolerances(rtol=rtol, atol=atol, max_it=max_it)
        self.configure_pc(ksp.getPC())
        return ksp

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        if self._applied_option_keys:
            PETSc = _import_petsc()
            opts = PETSc.Options()
            for k in self._applied_option_keys:
                if k in opts:
                    del opts[k]
            self._applied_option_keys.clear()
        for ns in self._nullspaces:
            ns.destroy()
        self._nullspaces.clear()
        for tr in self.transfers:
            tr.destroy()
        self.transfers.clear()
        for sh in self._owned_shells:
            sh.destroy()
        self._owned_shells.clear()
        if self._owns_coarse_mat and self._coarse_mat is not None:
            self._coarse_mat.destroy()
            self._coarse_mat = None
        for m in self._owned_meshes:
            m.close()
        self._owned_meshes.clear()

    def __enter__(self) -> PMultigrid:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()
