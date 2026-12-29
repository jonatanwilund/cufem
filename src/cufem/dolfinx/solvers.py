"""High-level GPU-resident matrix-free assembly and PETSc solver builders for DOLFINx."""

from __future__ import annotations

import itertools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, to_device
from cufem.dolfinx.evaluators import CompiledScalar, CompiledVector
from cufem.dolfinx.forms import (
    ExtractedFormData,
    extract_form_data,
    merge_mesh_requirements,
    mesh_for_extracted_forms,
    pack_form_constants,
)
from cufem.dolfinx.mesh import extract_bcs, mesh_from_dolfinx
from cufem.dolfinx.vectors import (
    cuda_vec_to_function,
    function_to_cuda_vec,
)
from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.block_snes import BlockSNESProblem
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid
from cufem.petsc.snes import SNESProblem
from cufem.petsc.ts import TSProblem
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    mpi_compile_guard,
    orthonormalize_cuda_vecs,
    petsc_scalar_type,
    petsc_vec_buffer,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator, compile_form

_LP_PREFIX_COUNTER = itertools.count(1)
_NLP_PREFIX_COUNTER = itertools.count(1)


def _upload_op_bindings(
    op: MatrixFreeOperator,
    mesh_gpu: MeshGPU,
    info: ExtractedFormData,
    stream: Any,
) -> tuple[dict[int, Any], dict[int, Any], Any | None, list[Any]]:
    owned: list[Any] = []
    cbufs: dict[int, Any] = {}
    cdms: dict[int, Any] = {}
    for red_idx, c_obj in enumerate(op.form_spec.coefficients):
        if c_obj in info.coeff_arrays:
            buf = to_device(
                np.asarray(info.coeff_arrays[c_obj], dtype=mesh_gpu.dtype),
                device=mesh_gpu.device,
                stream=stream,
            )
            owned.append(buf)
            cbufs[red_idx] = buf
        if c_obj in info.coeff_dofmaps:
            dm_pair = mesh_gpu.upload_dofmap_pair(info.coeff_dofmaps[c_obj], stream=stream)
            owned.extend(dm_pair.values())
            cdms[red_idx] = dm_pair

    const_buf: Any | None = None
    if op.form_spec.constants:
        c_flat = pack_form_constants(
            op.form_spec.constants,
            dtype=mesh_gpu.dtype,
            overrides=info.constants_map,
        )
        if c_flat is not None:
            const_buf = to_device(c_flat, device=mesh_gpu.device, stream=stream)
            owned.append(const_buf)

    return cbufs, cdms, const_buf, owned


def mat_shell(
    a: ufl.Form,
    *,
    bcs: Sequence[Any] | None = None,
    mesh_gpu: MeshGPU | None = None,
    trial_mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    compile_diagonal: bool = True,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    device_id: int | None = None,
) -> MatShell:
    """Build a GPU-resident ``MatShell`` directly from a DOLFINx UFL bilinear form."""
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    info = extract_form_data(a, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype)
    V = info.function_space
    comm = getattr(V.mesh, "comm", None)

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = mesh_for_extracted_forms(V, info, bcs=bcs, scalar_type=st, device_id=device_id)
        owned_meshes.append(mesh_gpu)

    if trial_mesh_gpu is None and info.trial_space is not None and info.trial_space is not V:
        trial_mesh_gpu = mesh_from_dolfinx(
            info.trial_space,
            scalar_type=st,
            device_id=device_id,
        )
        owned_meshes.append(trial_mesh_gpu)

    try:
        shell = MatShell(
            a,
            mesh_gpu,
            comm=comm,
            trial_mesh=trial_mesh_gpu,
            coeff_arrays=info.coeff_arrays or None,
            coeff_dofmaps=info.coeff_dofmaps or None,
            constants=info.constants_map or None,
            compile_diagonal=compile_diagonal,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            owned_meshes=owned_meshes,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    return shell


def assemble_vector(
    L: ufl.Form,
    *,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    out: Any | None = None,
    zero_bc_dofs: bool = False,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    device_id: int | None = None,
) -> Any:
    """Assemble a DOLFINx rank-1 linear form ``L(v)`` on GPU into a PETSc ``VECCUDA``."""
    with CompiledVector(
        L,
        mesh_gpu=mesh_gpu,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        max_regs_32bit=max_regs_32bit,
        compile_options=compile_options,
        warn_on_spills=warn_on_spills,
        device_id=device_id,
    ) as ev:
        return ev.assemble(out=out, zero_bc_dofs=zero_bc_dofs)


def assemble_scalar(
    J: ufl.Form,
    *,
    V: Any | None = None,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    device_id: int | None = None,
) -> float:
    """Evaluate a DOLFINx rank-0 scalar functional on GPU (with MPI sum reduction)."""
    with CompiledScalar(
        J,
        V=V,
        mesh_gpu=mesh_gpu,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        max_regs_32bit=max_regs_32bit,
        compile_options=compile_options,
        warn_on_spills=warn_on_spills,
        device_id=device_id,
    ) as ev:
        return ev.evaluate()


class LinearProblem:
    """DOLFINx-idiomatic context manager for GPU-resident matrix-free linear solves.

    Compiles ``a(u, v)`` into a GPU ``MatShell`` and ``L(v)`` into a GPU RHS operator,
    applies inhomogeneous Dirichlet lifting ``b <- b - A_raw * g_bc; b[bc] = g[bc]``
    directly on GPU, solves ``A x = b`` via PETSc ``KSP`` on ``VECCUDA``, and copies
    the converged solution back into the DOLFINx ``Function`` ``u``.
    """

    def __init__(
        self,
        a: ufl.Form,
        L: ufl.Form,
        *,
        P: ufl.Form | None = None,
        bcs: Sequence[Any] | None = None,
        u: Any | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        petsc_options_prefix: str | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        mesh_gpu: MeshGPU | None = None,
        compile_diagonal: bool = True,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        device_id: int | None = None,
    ) -> None:
        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64

        self.a = a
        self.L = L
        self._bcs: list[Any] = list(bcs) if bcs is not None else []
        self._info_a = extract_form_data(
            a, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
        )
        self._info_L = extract_form_data(
            L,
            V=self._info_a.function_space,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            dtype=np_dtype,
        )
        self.V = self._info_a.function_space
        comm = getattr(self.V.mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

        if u is None:
            import dolfinx.fem as dfem

            self.u: Any = dfem.Function(self.V)
        else:
            self.u = u

        self._owns_mesh = mesh_gpu is None
        if mesh_gpu is None:
            self.mesh_gpu = mesh_for_extracted_forms(
                self.V,
                self._info_a,
                self._info_L,
                bcs=self.bcs,
                scalar_type=st,
                device_id=device_id,
            )
        else:
            self.mesh_gpu = mesh_gpu

        self._owned_rhs_bufs: list[Any] = []
        self._bc_dofs = extract_bcs(self.V, self.bcs, dtype=np_dtype).local_dofs
        self._all_coeff_objs: tuple[Any, ...] = tuple(
            dict.fromkeys((*self._info_a.coeff_arrays.keys(), *self._info_L.coeff_arrays.keys()))
        )
        self._rhs_coeff_bufs_by_obj: dict[ufl.Coefficient, Any] = {}
        self._destroyed = False
        self._prefix = (
            petsc_options_prefix
            if petsc_options_prefix is not None
            else f"cufem_lp_{next(_LP_PREFIX_COUNTER)}_"
        )
        self._applied_option_keys: list[str] = []

        try:
            self._info_p: ExtractedFormData | None = (
                extract_form_data(
                    P, V=self.V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
                )
                if P is not None
                else None
            )
            self.shell = MatShell(
                a,
                self.mesh_gpu,
                comm=self.comm,
                coeff_arrays=self._info_a.coeff_arrays or None,
                coeff_dofmaps=self._info_a.coeff_dofmaps or None,
                constants=self._info_a.constants_map or None,
                compile_diagonal=compile_diagonal,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            )
            self.p_shell: MatShell | None = (
                MatShell(
                    P,
                    self.mesh_gpu,
                    comm=self.comm,
                    coeff_arrays=self._info_p.coeff_arrays or None,
                    coeff_dofmaps=self._info_p.coeff_dofmaps or None,
                    constants=self._info_p.constants_map or None,
                    compile_diagonal=compile_diagonal,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                )
                if (P is not None and self._info_p is not None)
                else None
            )
            self._nullspace: Any | None = None
            self.rhs_op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    L,
                    mode="residual",
                    scalar_type=st,
                    device_id=self.mesh_gpu.device_id,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                ),
            )
            self._stream = get_petsc_stream()
            (
                self._rhs_cbufs,
                self._rhs_cdms,
                self._rhs_const_buf,
                self._owned_rhs_bufs,
            ) = _upload_op_bindings(self.rhs_op, self.mesh_gpu, self._info_L, self._stream)
            self._rhs_coeff_bufs_by_obj = {
                self.rhs_op.form_spec.coefficients[idx]: buf
                for idx, buf in self._rhs_cbufs.items()
            }

            self.x_vec, self.b_vec = self.shell.create_vecs()

            self.ksp = PETSc.KSP().create(comm=self.comm)
            p_mat = self.p_shell.mat if self.p_shell is not None else self.shell.mat
            self.ksp.setOperators(self.shell.mat, p_mat)
            self.ksp.setOptionsPrefix(self._prefix)

            opts = PETSc.Options()
            effective_opts: dict[str, Any] = dict(petsc_options) if petsc_options else {}
            if "pc_type" not in effective_opts:
                effective_opts["pc_type"] = "jacobi"
            if (
                str(effective_opts.get("pc_type", "")).lower() == "jacobi"
                and "pc_jacobi_fixdiagonal" not in effective_opts
            ):
                effective_opts["pc_jacobi_fixdiagonal"] = "false"
            for key, val in effective_opts.items():
                full_key = f"{self._prefix}{key}"
                self._applied_option_keys.append(full_key)
                if val is None or val is True:
                    opts[full_key] = ""
                else:
                    opts[full_key] = str(val)
            self.ksp.setFromOptions()
        except Exception:
            self.destroy()
            raise

    def update_coefficients(self, coeffs: Sequence[Any] | None = None) -> None:
        """Re-upload DOLFINx ``Function`` coefficients in-place on GPU (zero reallocation)."""
        targets = self._all_coeff_objs if coeffs is None else tuple(coeffs)
        is_dist = comm_size(self.comm) > 1
        cc = _import_cuda_core()
        for c in targets:
            if is_dist and hasattr(c.x, "scatter_forward"):
                c.x.scatter_forward()
            arr = np.ascontiguousarray(c.x.array, dtype=self.mesh_gpu.dtype)
            if c in self.shell._coeff_bufs_by_obj:
                self.shell.update_coefficient(c, arr, sync=False)
            if self.p_shell is not None and c in self.p_shell._coeff_bufs_by_obj:
                self.p_shell.update_coefficient(c, arr, sync=False)
            rhs_buf = self._rhs_coeff_bufs_by_obj.get(c)
            if rhs_buf is not None:
                if arr.nbytes != rhs_buf.size:
                    raise ValueError(
                        f"RHS coefficient array size ({arr.nbytes} bytes) does not match "
                        f"GPU buffer ({rhs_buf.size} bytes)."
                    )
                hbuf = cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
                rhs_buf.copy_from(hbuf, stream=self._stream)
        self._stream.sync()

    def update_constants(self) -> None:
        """Re-pack DOLFINx/UFL ``Constant`` values in-place on GPU (zero reallocation)."""
        if self.shell._constants_buffer is not None:
            c_a = pack_form_constants(self.a.constants(), dtype=self.mesh_gpu.dtype)
            assert c_a is not None
            self.shell.update_constants(c_a, sync=False)
        if self.p_shell is not None and self.p_shell._constants_buffer is not None:
            assert self.p_shell.form is not None
            c_p = pack_form_constants(self.p_shell.form.constants(), dtype=self.mesh_gpu.dtype)
            assert c_p is not None
            self.p_shell.update_constants(c_p, sync=False)
        if self._rhs_const_buf is not None:
            c_L = pack_form_constants(
                self.rhs_op.form_spec.constants, dtype=self.mesh_gpu.dtype
            )
            assert c_L is not None
            if c_L.nbytes != self._rhs_const_buf.size:
                raise ValueError(
                    f"RHS constants size ({c_L.nbytes} bytes) does not match "
                    f"GPU buffer ({self._rhs_const_buf.size} bytes)."
                )
            cc = _import_cuda_core()
            hbuf = cc.Buffer.from_handle(c_L.ctypes.data, c_L.nbytes, owner=c_L)
            self._rhs_const_buf.copy_from(hbuf, stream=self._stream)
        self._stream.sync()

    @property
    def bcs(self) -> list[Any]:
        return self._bcs

    @bcs.setter
    def bcs(self, value: Sequence[Any]) -> None:
        self.update_bcs(value)

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Update Dirichlet BC values in-place, or rebuild GPU BC masks if DOFs changed."""
        if bcs is not None:
            self._bcs = list(bcs)
        bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
        local_changed = not np.array_equal(bc_data.local_dofs, self._bc_dofs)
        halo = self.shell._row_halo
        any_changed = halo.allreduce_any(local_changed) if halo is not None else local_changed
        if any_changed:
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
                stream=self._stream,
            )
            self.shell.refresh_bcs()
            if self.p_shell is not None:
                self.p_shell.refresh_bcs()
            self._stream.sync()
            return
        if bc_data.values is not None and self.mesh_gpu.num_bc_dofs > 0:
            self.mesh_gpu.set_bc_values(bc_data.values, stream=self._stream)
            self._stream.sync()

    def solve(self, *, warm_start: bool = False) -> Any:
        """Assemble RHS, apply GPU Dirichlet lifting, solve on GPU, and populate ``self.u``."""
        halo = self.shell._row_halo
        saved_mask = self.mesh_gpu.d_bc_mask
        self.mesh_gpu.d_bc_mask = None
        try:
            if halo is not None:
                with petsc_vec_buffer(halo.y_local, "w") as d_loc:
                    self.rhs_op.apply_device(
                        self.mesh_gpu,
                        None,
                        d_loc,
                        stream=self._stream,
                        coeff_buffers=self._rhs_cbufs or None,
                        coeff_dofmaps=self._rhs_cdms or None,
                        constants_buffer=self._rhs_const_buf,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
                halo.local_to_global_add(halo.y_local, self.b_vec, zero_output=True)
            else:
                with petsc_vec_buffer(self.b_vec, "w") as d_b:
                    self.rhs_op.apply_device(
                        self.mesh_gpu,
                        None,
                        d_b,
                        stream=self._stream,
                        coeff_buffers=self._rhs_cbufs or None,
                        coeff_dofmaps=self._rhs_cdms or None,
                        constants_buffer=self._rhs_const_buf,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
        finally:
            self.mesh_gpu.d_bc_mask = saved_mask

        if self.bcs:
            if self.mesh_gpu.d_bc_mask is not None and self.mesh_gpu.d_bc_values is None:
                self.shell.lift_rhs(
                    self.b_vec, np.zeros(self.mesh_gpu.num_bc_dofs, dtype=self.mesh_gpu.dtype)
                )
            else:
                self.shell.lift_rhs(self.b_vec)

        if warm_start:
            function_to_cuda_vec(self.u, self.x_vec)
            self.ksp.setInitialGuessNonzero(True)
        else:
            self.x_vec.set(0.0)
            self.ksp.setInitialGuessNonzero(False)
        if self._nullspace is not None:
            self._nullspace.remove(self.b_vec)
        self.ksp.solve(self.b_vec, self.x_vec)
        cuda_vec_to_function(self.x_vec, self.u, scatter_forward=True)
        return self.u

    def destroy(self) -> None:
        """Release PETSc KSP/Vecs, GPU buffers, and internally owned ``MeshGPU``."""
        if self._destroyed:
            return
        self._destroyed = True
        PETSc = _import_petsc()
        opts = PETSc.Options()
        for k in self._applied_option_keys:
            if k in opts:
                del opts[k]
        self._applied_option_keys.clear()
        for attr in ("ksp", "x_vec", "b_vec"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.destroy()
        p_shell = getattr(self, "p_shell", None)
        if p_shell is not None:
            p_shell.destroy()
        shell = getattr(self, "shell", None)
        if shell is not None:
            shell.destroy()
        for buf in self._owned_rhs_bufs:
            buf.close()
        self._owned_rhs_bufs.clear()
        if self._owns_mesh and hasattr(self, "mesh_gpu"):
            self.mesh_gpu.close()

    def set_nullspace(
        self,
        functions: Sequence[Any] = (),
        *,
        constant: bool = False,
        transpose: bool = False,
    ) -> Any:
        """Attach a PETSc ``MatNullSpace`` (and remove it from RHS inside ``solve()``)."""
        vecs = [function_to_cuda_vec(fn) for fn in functions]
        try:
            ns = self.shell.set_nullspace(vecs, constant=constant, transpose=transpose)
        finally:
            for v in vecs:
                v.destroy()
        self._nullspace = ns
        return ns

    def set_near_nullspace(self, functions: Sequence[Any], *, constant: bool = False) -> Any:
        """Attach a PETSc near-nullspace (e.g. rigid-body modes for AMG)."""
        vecs = [function_to_cuda_vec(fn) for fn in functions]
        try:
            return self.shell.set_near_nullspace(vecs, constant=constant)
        finally:
            for v in vecs:
                v.destroy()

    def __enter__(self) -> LinearProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


def _route_block_bcs(
    spaces: Sequence[Any],
    bcs: Sequence[Any] | None,
) -> list[list[Any]]:
    """Route either per-block ``[[bc0], [bc1]]`` or flat ``[bc0, bc1, ...]`` BCs to blocks."""
    n_blocks = len(spaces)
    if bcs is None or len(bcs) == 0:
        return [[] for _ in range(n_blocks)]
    if isinstance(bcs[0], Sequence) and not isinstance(bcs[0], (str, bytes)):
        if len(bcs) != n_blocks:
            raise ValueError(f"Expected {n_blocks} per-block BC lists, got {len(bcs)}.")
        return [list(blk) if blk is not None else [] for blk in bcs]
    routed: list[list[Any]] = [[] for _ in range(n_blocks)]
    for bc in bcs:
        bc_v = bc.function_space
        matched = False
        for i, V_i in enumerate(spaces):
            if V_i is bc_v or V_i == bc_v or (hasattr(V_i, "contains") and V_i.contains(bc_v)):
                routed[i].append(bc)
                matched = True
                break
        if not matched:
            raise ValueError(f"DirichletBC on {bc_v!r} does not match any block space.")
    return routed


class NonlinearProblem:
    """DOLFINx-idiomatic context manager for single-field or nested GPU nonlinear solves.

    Single-field: ``NonlinearProblem(F, u, bcs=...)`` wraps ``SNESProblem`` (default
    ``pc_type="jacobi"``).

    Nested multi-field: ``NonlinearProblem([F0, F1, ...], [u0, u1, ...], bcs=...)`` wraps
    ``BlockSNESProblem`` (``MatNest`` + ``VECNEST``, default ``pc_type="fieldsplit"`` with
    per-field ``PCJACOBI``).
    """

    def __init__(
        self,
        F: ufl.Form | Sequence[ufl.Form],
        u: Any | Sequence[Any],
        *,
        J: Sequence[Sequence[ufl.Form | None]] | None = None,
        P: ufl.Form | None = None,
        bcs: Sequence[Any] | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        petsc_options_prefix: str | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        mesh_gpu: MeshGPU | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        cache_jacobian_data: bool = False,
        device_id: int | None = None,
    ) -> None:
        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64

        self._is_nested = isinstance(F, Sequence) and not isinstance(F, (str, bytes))
        self._destroyed = False
        self._prefix = (
            petsc_options_prefix
            if petsc_options_prefix is not None
            else f"cufem_nlp_{next(_NLP_PREFIX_COUNTER)}_"
        )
        self._applied_option_keys: list[str] = []
        self._stream = get_petsc_stream()
        self.F: Any = F
        self.u: Any = u

        if self._is_nested:
            assert isinstance(F, Sequence) and isinstance(u, Sequence)
            F_list = list(F)
            u_list = list(u)
            if len(F_list) == 0 or len(F_list) != len(u_list):
                raise ValueError(
                    "Nested NonlinearProblem expects non-empty matching sequences F and u."
                )
            spaces = [ui.function_space for ui in u_list]
            self.V: Any = spaces
            comm = getattr(spaces[0].mesh, "comm", None)
            self.comm = comm if comm is not None else PETSc.COMM_SELF
            self._bcs_per_block = _route_block_bcs(spaces, bcs)
            self._bcs: list[Any] = [bc for blk in self._bcs_per_block for bc in blk]

            infos = [
                extract_form_data(
                    Fi,
                    V=spaces[i],
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    exclude_coefficients=tuple(u_list),
                    dtype=np_dtype,
                )
                for i, Fi in enumerate(F_list)
            ]
            self._meshes: list[MeshGPU] = []
            self._bc_dofs_per_block: list[npt.NDArray[np.int32]] = [
                extract_bcs(spaces[i], self._bcs_per_block[i], dtype=np_dtype).local_dofs
                for i in range(len(spaces))
            ]
            self._owns_mesh = True
            self._all_coeff_objs: tuple[Any, ...] = tuple(
                dict.fromkeys(c for inf in infos for c in inf.coeff_arrays)
            )
            self._all_consts_map: dict[ufl.Constant, Any] = {}
            for inf in infos:
                self._all_consts_map.update(inf.constants_map)

            coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
            coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
            for inf in infos:
                coeff_arrays.update(inf.coeff_arrays)
                coeff_dofmaps.update(inf.coeff_dofmaps)

            try:
                for i, V_i in enumerate(spaces):
                    m_i = mesh_for_extracted_forms(
                        V_i,
                        *infos,
                        bcs=self._bcs_per_block[i],
                        scalar_type=st,
                        device_id=device_id,
                    )
                    self._meshes.append(m_i)
                self.mesh_gpu: Any = self._meshes[0]
                self.problem: Any = BlockSNESProblem(
                    F_list,
                    u_list,
                    self._meshes,
                    jacobian_forms=J,
                    comm=self.comm,
                    coeff_arrays=coeff_arrays or None,
                    coeff_dofmaps=coeff_dofmaps or None,
                    constants=self._all_consts_map or None,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                )
                self.snes = self.problem.snes
                self.u_vec = self.problem.create_nest_vec()

                self.snes.setOptionsPrefix(self._prefix)
                opts = PETSc.Options()
                effective_opts: dict[str, Any] = dict(petsc_options) if petsc_options else {}
                pc = self.snes.getKSP().getPC()
                if "pc_type" not in effective_opts:
                    effective_opts["pc_type"] = "fieldsplit"
                if effective_opts.get("pc_type") == "fieldsplit":
                    pc.setType("fieldsplit")
                    field_iss = self.problem.get_fieldsplit_is()
                    pc.setFieldSplitIS(
                        *((str(i), is_i) for i, is_i in enumerate(field_iss))
                    )
                    for i in range(len(field_iss)):
                        sub_key = f"fieldsplit_{i}_pc_type"
                        if sub_key not in effective_opts:
                            effective_opts[sub_key] = "jacobi"
                        fix_key = f"fieldsplit_{i}_pc_jacobi_fixdiagonal"
                        if (
                            str(effective_opts.get(sub_key, "")).lower() == "jacobi"
                            and fix_key not in effective_opts
                        ):
                            effective_opts[fix_key] = "false"
                for key, val in effective_opts.items():
                    full_key = f"{self._prefix}{key}"
                    self._applied_option_keys.append(full_key)
                    opts[full_key] = "" if (val is None or val is True) else str(val)
                self.snes.setFromOptions()
            except Exception:
                self.destroy()
                raise
            return

        assert isinstance(F, ufl.Form)
        assert not isinstance(u, Sequence)
        u_single: Any = u
        self.V = u_single.function_space
        self._bcs = list(bcs) if bcs is not None else []
        comm = getattr(self.V.mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

        self._info = extract_form_data(
            F,
            V=self.V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u_single,),
            dtype=np_dtype,
        )
        extracted_single = [self._info]
        constants_single: dict[ufl.Constant, Any] = dict(self._info.constants_map)
        if P is not None:
            info_p = extract_form_data(
                P,
                V=self.V,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                exclude_coefficients=(u_single,),
                dtype=np_dtype,
            )
            extracted_single.append(info_p)
            constants_single.update(info_p.constants_map)
        self._single_consts_map: dict[ufl.Constant, Any] = constants_single
        self._bc_dofs = extract_bcs(self.V, self._bcs, dtype=np_dtype).local_dofs
        self._owns_mesh = mesh_gpu is None
        self._meshes = []
        if mesh_gpu is None:
            self.mesh_gpu = mesh_for_extracted_forms(
                self.V,
                *extracted_single,
                bcs=self._bcs,
                scalar_type=st,
                device_id=device_id,
            )
        else:
            self.mesh_gpu = mesh_gpu

        try:
            self.problem = SNESProblem(
                F,
                u_single,
                self.mesh_gpu,
                comm=self.comm,
                P_form=P,
                coeff_arrays=self._info.coeff_arrays or None,
                coeff_dofmaps=self._info.coeff_dofmaps or None,
                constants=constants_single or None,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
                cache_jacobian_data=cache_jacobian_data,
            )
            self.snes = self.problem.snes
            self.u_vec = self.problem.create_vec()

            self.snes.setOptionsPrefix(self._prefix)
            opts = PETSc.Options()
            effective_opts = dict(petsc_options) if petsc_options else {}
            if "pc_type" not in effective_opts:
                effective_opts["pc_type"] = "jacobi"
            if (
                str(effective_opts.get("pc_type", "")).lower() == "jacobi"
                and "pc_jacobi_fixdiagonal" not in effective_opts
            ):
                effective_opts["pc_jacobi_fixdiagonal"] = "false"
            for key, val in effective_opts.items():
                full_key = f"{self._prefix}{key}"
                self._applied_option_keys.append(full_key)
                opts[full_key] = "" if (val is None or val is True) else str(val)
            self.snes.setFromOptions()
        except Exception:
            self.destroy()
            raise

    @property
    def bcs(self) -> list[Any]:
        return self._bcs

    @bcs.setter
    def bcs(self, value: Sequence[Any]) -> None:
        self.update_bcs(value)

    def get_fieldsplit_is(self) -> tuple[Any, ...]:
        """Return PETSc ``IS`` tuple for ``PCFIELDSPLIT`` (nested problems only)."""
        if not self._is_nested:
            raise TypeError("get_fieldsplit_is() is only available for nested NonlinearProblem.")
        return tuple(self.problem.get_fieldsplit_is())

    def set_update(self, callback: Callable[[Any, int], None] | None) -> None:
        """Register a PETSc ``SNESSetUpdate`` callback invoked before each Newton iteration."""
        self.problem.set_update(callback)

    def attach_block_jacobi(self) -> BlockJacobiPC:
        """Lazily compile & attach a GPU Point-Block Jacobi PC to the SNES KSP."""
        if self._is_nested:
            raise TypeError("Use PCFIELDSPLIT for nested NonlinearProblem.")
        bj: BlockJacobiPC = self.problem.attach_block_jacobi(self.snes.getKSP().getPC())
        return bj

    def update_coefficients(self, coeffs: Sequence[Any] | None = None) -> None:
        """Re-upload auxiliary DOLFINx ``Function`` coefficients in-place on GPU."""
        targets: tuple[Any, ...] = (
            self._all_coeff_objs
            if self._is_nested
            else tuple(self._info.coeff_arrays.keys())
        )
        if coeffs is not None:
            targets = tuple(coeffs)
        is_dist = comm_size(self.comm) > 1
        for c in targets:
            if c in self.problem._coeff_bufs_by_obj:
                if is_dist and hasattr(c.x, "scatter_forward"):
                    c.x.scatter_forward()
                arr = np.ascontiguousarray(c.x.array, dtype=self.mesh_gpu.dtype)
                self.problem.update_coefficient(c, arr, sync=False)
        self._stream.sync()

    def update_constants(self) -> None:
        """Re-upload DOLFINx/UFL ``Constant`` values in-place across residual/Jacobian."""
        cmap = self._all_consts_map if self._is_nested else self._single_consts_map
        if not cmap:
            return
        updated = {
            c: np.asarray(getattr(c, "value"), dtype=self.mesh_gpu.dtype).ravel()  # noqa: B009
            for c in cmap
        }
        self.problem.update_constants(updated, sync=True)

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Update Dirichlet BC values in-place, or rebuild GPU BC masks if DOFs changed."""
        if self._is_nested:
            if bcs is not None:
                self._bcs_per_block = _route_block_bcs(self.V, bcs)
                self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
            bc_datas = [
                extract_bcs(self.V[i], self._bcs_per_block[i], dtype=self._meshes[i].dtype)
                for i in range(len(self.V))
            ]
            local_changed = any(
                not np.array_equal(bc_datas[i].local_dofs, self._bc_dofs_per_block[i])
                for i in range(len(self.V))
            )
            halos = self.problem._halos
            any_changed = (
                halos[0].allreduce_any(local_changed) if halos[0] is not None else local_changed
            )
            if any_changed:
                for i, bc_data in enumerate(bc_datas):
                    self._bc_dofs_per_block[i] = bc_data.local_dofs
                    self._meshes[i].set_bcs(
                        bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                        bc_data.values,
                        stream=self._stream,
                    )
                self.problem.refresh_bcs()
                for i, bc_data in enumerate(bc_datas):
                    if bc_data.values is not None:
                        self.problem._bc_states[i].sync_mesh_values(bc_data.values)
                self._stream.sync()
                return
            for i, bc_data in enumerate(bc_datas):
                if bc_data.values is not None and self._meshes[i].num_bc_dofs > 0:
                    self._meshes[i].set_bc_values(bc_data.values, stream=self._stream)
                    self.problem._bc_states[i].sync_mesh_values(bc_data.values)
            self._stream.sync()
            return

        if bcs is not None:
            self._bcs = list(bcs)
        bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
        local_changed = not np.array_equal(bc_data.local_dofs, self._bc_dofs)
        halo = self.problem._halo
        any_changed = halo.allreduce_any(local_changed) if halo is not None else local_changed
        if any_changed:
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
                stream=self._stream,
            )
            self.problem.refresh_bcs()
            if bc_data.values is not None:
                self.problem._bc_state.sync_mesh_values(bc_data.values)
            self._stream.sync()
            return
        if bc_data.values is not None and self.mesh_gpu.num_bc_dofs > 0:
            self.mesh_gpu.set_bc_values(bc_data.values, stream=self._stream)
            self.problem._bc_state.sync_mesh_values(bc_data.values)
            self._stream.sync()

    def solve(self) -> Any:
        """Solve ``F(u; v) = 0`` on GPU starting from ``self.u`` and return updated ``self.u``."""
        if self._is_nested:
            sub_vecs = self.u_vec.getNestSubVecs()
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                function_to_cuda_vec(ui, vi)
            self.problem.apply_bc_to_vec(self.u_vec)
            self.snes.solve(None, self.u_vec)
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                cuda_vec_to_function(vi, ui, scatter_forward=True)
            return self.u
        function_to_cuda_vec(self.u, self.u_vec)
        self.problem.apply_bc_to_vec(self.u_vec)
        self.snes.solve(None, self.u_vec)
        cuda_vec_to_function(self.u_vec, self.u, scatter_forward=True)
        return self.u

    def destroy(self) -> None:
        """Release PETSc SNES/Vecs, GPU buffers, and internally owned ``MeshGPU``."""
        if self._destroyed:
            return
        self._destroyed = True
        PETSc = _import_petsc()
        opts = PETSc.Options()
        for k in self._applied_option_keys:
            if k in opts:
                del opts[k]
        self._applied_option_keys.clear()
        u_vec = getattr(self, "u_vec", None)
        if u_vec is not None:
            u_vec.destroy()
        prob = getattr(self, "problem", None)
        if prob is not None:
            prob.destroy()
        if self._is_nested:
            for m in self._meshes:
                m.close()
            self._meshes.clear()
        elif self._owns_mesh and hasattr(self, "mesh_gpu"):
            self.mesh_gpu.close()

    def __enter__(self) -> NonlinearProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


def block_snes_problem(
    F: Sequence[ufl.Form],
    u: Sequence[Any],
    *,
    J: Sequence[Sequence[ufl.Form | None]] | None = None,
    bcs: Sequence[Any] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    device_id: int | None = None,
) -> BlockSNESProblem:
    """Build a GPU-resident nested ``BlockSNESProblem`` from DOLFINx residual forms."""
    if len(F) == 0 or len(F) != len(u):
        raise ValueError("F and u must be non-empty sequences of equal length.")
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    spaces = [ui.function_space for ui in u]
    comm = getattr(spaces[0].mesh, "comm", None)
    bcs_per_block = _route_block_bcs(spaces, bcs)

    infos = [
        extract_form_data(
            Fi,
            V=spaces[i],
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=tuple(u),
            dtype=np_dtype,
        )
        for i, Fi in enumerate(F)
    ]
    coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
    coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
    constants_map: dict[ufl.Constant, Any] = {}
    for inf in infos:
        coeff_arrays.update(inf.coeff_arrays)
        coeff_dofmaps.update(inf.coeff_dofmaps)
        constants_map.update(inf.constants_map)

    meshes: list[MeshGPU] = []
    try:
        for i, V_i in enumerate(spaces):
            m_i = mesh_for_extracted_forms(
                V_i, *infos, bcs=bcs_per_block[i], scalar_type=st, device_id=device_id
            )
            meshes.append(m_i)
        prob = BlockSNESProblem(
            F,
            u,
            meshes,
            jacobian_forms=J,
            comm=comm,
            coeff_arrays=coeff_arrays or None,
            coeff_dofmaps=coeff_dofmaps or None,
            constants=constants_map or None,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            owned_meshes=meshes,
        )
    except Exception:
        for m in meshes:
            m.close()
        raise

    return prob

def block_mat_shell(
    a: ufl.Form,
    spaces: Sequence[Any],
    *,
    P: ufl.Form | None = None,
    bcs: Sequence[Sequence[Any] | None] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    device_id: int | None = None,
) -> BlockMatShell:
    """Build a GPU-resident mixed-space ``BlockMatShell`` (PETSc ``MatNest``) from DOLFINx."""
    if not spaces:
        raise ValueError("spaces must be a non-empty sequence of DOLFINx FunctionSpaces.")
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    comm = getattr(spaces[0].mesh, "comm", None)

    if bcs is not None and len(bcs) != len(spaces):
        raise ValueError(f"Expected {len(spaces)} per-block BC lists, got {len(bcs)}.")

    info = extract_form_data(
        a, V=spaces[0], cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
    )
    infos = [info]
    if P is not None:
        info_p = extract_form_data(
            P, V=spaces[0], cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
        )
        infos.append(info_p)

    coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
    coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
    constants_map: dict[ufl.Constant, Any] = {}
    for inf in infos:
        coeff_arrays.update(inf.coeff_arrays)
        coeff_dofmaps.update(inf.coeff_dofmaps)
        constants_map.update(inf.constants_map)

    _, _, _, needs_int, _, _, int_sd = merge_mesh_requirements(*infos)
    topology = spaces[0].mesh.topology
    tdim = int(topology.dim)
    cell_imap = topology.index_map(tdim)
    n_owned_cells = int(cell_imap.size_local)
    n_ghost_cells = int(cell_imap.num_ghosts)
    n_slice_cells = (n_owned_cells + n_ghost_cells) if (needs_int or int_sd) else n_owned_cells
    for c_obj in coeff_arrays:
        if c_obj in coeff_dofmaps:
            continue
        V_c = getattr(c_obj, "function_space", None)
        if V_c is not None and any(V_c is not V_i for V_i in spaces):
            coeff_dofmaps[c_obj] = np.ascontiguousarray(
                V_c.dofmap.list[:n_slice_cells], dtype=np.int32
            )

    meshes: list[MeshGPU] = []
    try:
        for i, V_i in enumerate(spaces):
            bcs_i = bcs[i] if bcs is not None else None
            m_i = mesh_for_extracted_forms(
                V_i, *infos, bcs=bcs_i, scalar_type=st, device_id=device_id
            )
            meshes.append(m_i)

        bshell = BlockMatShell(
            a,
            meshes,
            comm=comm,
            coeff_arrays=coeff_arrays or None,
            coeff_dofmaps=coeff_dofmaps or None,
            constants=constants_map or None,
            P_form=P,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            owned_meshes=meshes,
        )
    except Exception:
        for m in meshes:
            m.close()
        raise

    return bshell


def snes_problem(
    F: ufl.Form,
    u: Any,
    *,
    P_form: ufl.Form | None = None,
    bcs: Sequence[Any] | None = None,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    cache_jacobian_data: bool = False,
    device_id: int | None = None,
) -> SNESProblem:
    """Build a GPU-resident nonlinear ``SNESProblem`` directly from a DOLFINx residual form."""
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    V = u.function_space
    comm = getattr(V.mesh, "comm", None)

    info = extract_form_data(
        F,
        V=V,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        exclude_coefficients=(u,),
        dtype=np_dtype,
    )
    extracted_list = [info]
    constants_map: dict[ufl.Constant, Any] = dict(info.constants_map)
    if P_form is not None:
        info_p = extract_form_data(
            P_form,
            V=V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u,),
            dtype=np_dtype,
        )
        extracted_list.append(info_p)
        constants_map.update(info_p.constants_map)

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = mesh_for_extracted_forms(
            V, *extracted_list, bcs=bcs, scalar_type=st, device_id=device_id
        )
        owned_meshes.append(mesh_gpu)

    orig_coeffs = F.coefficients()
    coeff_arrays_idx: dict[int, npt.NDArray[Any]] = {}
    coeff_dms_idx: dict[int, npt.NDArray[Any]] = {}
    for orig_idx, c_obj in enumerate(orig_coeffs):
        if c_obj in info.coeff_arrays:
            coeff_arrays_idx[orig_idx] = info.coeff_arrays[c_obj]
        if c_obj in info.coeff_dofmaps:
            coeff_dms_idx[orig_idx] = info.coeff_dofmaps[c_obj]

    try:
        prob = SNESProblem(
            F,
            u,
            mesh_gpu,
            comm=comm,
            P_form=P_form,
            coeff_arrays=coeff_arrays_idx or None,
            coeff_dofmaps=coeff_dms_idx or None,
            constants=constants_map or None,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            cache_jacobian_data=cache_jacobian_data,
            owned_meshes=owned_meshes,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    return prob


def ts_problem(
    ifunction_form: ufl.Form,
    u: Any,
    u_dot: Any,
    *,
    rhs_form: ufl.Form | None = None,
    P_form: ufl.Form | None = None,
    shift_constant: ufl.Constant | None = None,
    time_constant: ufl.Constant | None = None,
    bcs: Sequence[Any] | None = None,
    g_bc_fn: Callable[[float], npt.NDArray[Any]] | None = None,
    bc_updater: Callable[[float, Any, Any], None] | None = None,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    ts_type: str = "bdf",
    bdf_order: int = 2,
    adapt_type: str = "none",
    options_prefix: str | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    autotune: bool = False,
    cache_jacobian_data: bool = False,
    device_id: int | None = None,
) -> TSProblem:
    """Build a GPU-resident implicit/IMEX ``TSProblem`` directly from DOLFINx forms."""
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    V = u.function_space
    comm = getattr(V.mesh, "comm", None)

    info_if = extract_form_data(
        ifunction_form,
        V=V,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        exclude_coefficients=(u, u_dot),
        dtype=np_dtype,
    )
    extracted_list = [info_if]
    coeff_arrays: dict[Any, npt.NDArray[Any]] = dict(info_if.coeff_arrays)
    coeff_dofmaps: dict[Any, npt.NDArray[Any]] = dict(info_if.coeff_dofmaps)
    constants_map: dict[ufl.Constant, Any] = dict(info_if.constants_map)

    if rhs_form is not None:
        info_rhs = extract_form_data(
            rhs_form,
            V=V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u, u_dot),
            dtype=np_dtype,
        )
        extracted_list.append(info_rhs)
        coeff_arrays.update(info_rhs.coeff_arrays)
        coeff_dofmaps.update(info_rhs.coeff_dofmaps)
        constants_map.update(info_rhs.constants_map)

    if P_form is not None:
        info_p = extract_form_data(
            P_form,
            V=V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u, u_dot),
            dtype=np_dtype,
        )
        extracted_list.append(info_p)
        coeff_arrays.update(info_p.coeff_arrays)
        coeff_dofmaps.update(info_p.coeff_dofmaps)
        constants_map.update(info_p.constants_map)

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = mesh_for_extracted_forms(
            V, *extracted_list, bcs=bcs, scalar_type=st, device_id=device_id
        )
        owned_meshes.append(mesh_gpu)

    try:
        prob = TSProblem(
            ifunction_form,
            u,
            u_dot,
            mesh_gpu,
            rhs_form=rhs_form,
            P_form=P_form,
            shift_constant=shift_constant,
            time_constant=time_constant,
            comm=comm,
            g_bc_fn=g_bc_fn,
            bc_updater=bc_updater,
            coeff_arrays=coeff_arrays or None,
            coeff_dofmaps=coeff_dofmaps or None,
            constants=constants_map or None,
            ts_type=ts_type,
            bdf_order=bdf_order,
            adapt_type=adapt_type,
            options_prefix=options_prefix,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            autotune=autotune,
            cache_jacobian_data=cache_jacobian_data,
            owned_meshes=owned_meshes,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    return prob


def _near_nullspace_to_cuda_vecs(
    near_nullspace: Sequence[Any],
    bcs: Sequence[Any] | None = None,
) -> list[Any]:
    """Upload near-nullspace modes to GPU vecs, zeroing owned BC DOFs without mutating inputs."""
    if not near_nullspace:
        return []
    if not bcs:
        return [function_to_cuda_vec(fn) for fn in near_nullspace]

    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    V = near_nullspace[0].function_space
    owned_bc = extract_bcs(V, bcs, dtype=np_dtype).owned_dofs
    if owned_bc.size == 0:
        return [function_to_cuda_vec(fn) for fn in near_nullspace]

    bs = int(V.dofmap.bs)
    n_owned = int(V.dofmap.index_map.size_local) * bs
    comm = getattr(V.mesh, "comm", None)
    cc = _import_cuda_core()
    stream = get_petsc_stream()
    vecs: list[Any] = []
    try:
        for fn in near_nullspace:
            host = np.array(fn.x.array[:n_owned], dtype=np_dtype, copy=True)
            host[owned_bc] = 0.0
            vec = create_cuda_vec(n_owned, comm=comm, block_size=bs)
            vecs.append(vec)
            hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
            with petsc_vec_buffer(vec, "w") as d_vec:
                d_vec.copy_from(hbuf, stream=stream)
        stream.sync()
    except Exception:
        for v in vecs:
            v.destroy()
        raise
    return vecs


def assemble_coarse_matrix(
    a_coarse: ufl.Form,
    *,
    bcs: Sequence[Any] | None = None,
    mat_type: str = "aijcusparse",
    diagonal: float = 1.0,
    near_nullspace: Sequence[Any] | None = None,
) -> Any:
    """Assemble a coarse-level bilinear form on CPU via DOLFINx and convert to GPU PETSc ``Mat``.

    Produces a PETSc ``MATAIJCUSPARSE`` (serial ``seqaijcusparse`` or MPI ``mpiaijcusparse``)
    matrix with symmetric Dirichlet BC elimination matching ``MatShell`` and ``PTransferMat``,
    ready for GPU-resident ``PCGAMG`` / ``PCHYPRE`` / direct coarse solves inside ``PMultigrid``.
    """
    from dolfinx import fem
    from dolfinx.fem import petsc as fem_petsc

    PETSc = _import_petsc()
    a_compiled = fem.form(a_coarse)
    bc_list = list(bcs) if bcs is not None else []
    A = fem_petsc.assemble_matrix(a_compiled, bcs=bc_list, diag=diagonal)
    A.assemble()
    bs = int(A.getBlockSize())
    if mat_type:
        A.convert(mat_type)
        if bs > 1 and int(A.getBlockSize()) != bs:
            A.setBlockSize(bs)

    if near_nullspace:
        raw_vecs = _near_nullspace_to_cuda_vecs(near_nullspace, bcs=bc_list)
        ortho: list[Any] = []
        ns: Any | None = None
        try:
            ortho = orthonormalize_cuda_vecs(raw_vecs)
            if ortho:
                comm = A.getComm()
                ns = PETSc.NullSpace().create(constant=False, vectors=ortho, comm=comm)
                A.setNearNullSpace(ns)
        finally:
            if ns is not None:
                ns.destroy()
            for v in ortho:
                v.destroy()
            for v in raw_vecs:
                v.destroy()

    return A


def p_multigrid(
    a_levels: Sequence[ufl.Form],
    spaces: Sequence[Any],
    *,
    bcs: Sequence[Sequence[Any] | None] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    assemble_coarse: bool = False,
    coarse_mat: Any | None = None,
    coarse_mat_type: str = "aijcusparse",
    coarse_near_nullspace: Sequence[Any] | None = None,
    fine_shell: MatShell | None = None,
    owns_fine_shell: bool = False,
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
    device_id: int | None = None,
) -> PMultigrid:
    """Build a GPU ``PMultigrid`` hierarchy from coarse-to-fine DOLFINx spaces.

    By default (``assemble_coarse=False``), all levels remain pure matrix-free. Set
    ``assemble_coarse=True`` to assemble the coarsest ``p=1`` operator into a GPU-resident
    ``MATAIJCUSPARSE`` matrix via :func:`assemble_coarse_matrix` (defaulting the coarse
    solver to ``preonly`` + ``PCGAMG``).
    """
    n_levels = len(a_levels)
    if n_levels < 2 or n_levels != len(spaces):
        raise ValueError("p_multigrid requires at least 2 matching (a_levels, spaces) entries.")
    if bcs is not None and len(bcs) != len(spaces):
        raise ValueError(f"Expected {len(spaces)} per-level BC lists, got {len(bcs)}.")

    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    comm = getattr(spaces[-1].mesh, "comm", None)

    owned_meshes: list[MeshGPU] = []
    levels: list[tuple[ufl.Form, MeshGPU, Any]] = []
    level_coeff_arrays: list[dict[Any, npt.NDArray[Any]] | None] = []
    level_coeff_dofmaps: list[dict[Any, npt.NDArray[np.int32]] | None] = []
    level_constants: list[dict[Any, Any] | None] = []
    assembled_coarse: Any | None = None
    pmg: PMultigrid | None = None

    try:
        for lvl, (a_l, V_l) in enumerate(zip(a_levels, spaces, strict=True)):
            bcs_l = bcs[lvl] if bcs is not None else None
            if lvl == n_levels - 1 and fine_shell is not None:
                m_l = fine_shell.mesh
                level_coeff_arrays.append(None)
                level_coeff_dofmaps.append(None)
                level_constants.append(None)
            else:
                info_l = extract_form_data(
                    a_l, V=V_l, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
                )
                m_l = mesh_for_extracted_forms(
                    V_l, info_l, bcs=bcs_l, scalar_type=st, device_id=device_id
                )
                owned_meshes.append(m_l)
                level_coeff_arrays.append(info_l.coeff_arrays or None)
                level_coeff_dofmaps.append(info_l.coeff_dofmaps or None)
                level_constants.append(info_l.constants_map or None)
            levels.append((a_l, m_l, V_l.ufl_element()))

        owns_coarse = False
        effective_coarse = coarse_mat
        if assemble_coarse and effective_coarse is None:
            assembled_coarse = assemble_coarse_matrix(
                a_levels[0],
                bcs=bcs[0] if bcs is not None else None,
                mat_type=coarse_mat_type,
                near_nullspace=coarse_near_nullspace,
            )
            effective_coarse = assembled_coarse
            owns_coarse = True

        pmg = PMultigrid(
            levels,
            comm=comm,
            coarse_mat=effective_coarse,
            owns_coarse_mat=owns_coarse,
            fine_shell=fine_shell,
            owns_fine_shell=owns_fine_shell,
            level_coeff_arrays=level_coeff_arrays,
            level_coeff_dofmaps=level_coeff_dofmaps,
            level_constants=level_constants,
            smoother_its=smoother_its,
            smoother_type=smoother_type,
            smoother_pc_type=smoother_pc_type,
            coarse_ksp_type=coarse_ksp_type,
            coarse_pc_type=coarse_pc_type,
            coarse_rtol=coarse_rtol,
            coarse_max_it=coarse_max_it,
            cycle_type=cycle_type,
            mg_type=mg_type,
            options_prefix=options_prefix,
            petsc_options=petsc_options,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            owned_meshes=owned_meshes,
        )
        # Ownership of assembled_coarse and owned_meshes transferred to pmg
        assembled_coarse = None

        if coarse_near_nullspace and not owns_coarse:
            raw_vecs = _near_nullspace_to_cuda_vecs(
                coarse_near_nullspace, bcs=bcs[0] if bcs is not None else None
            )
            try:
                pmg.set_coarse_near_nullspace(raw_vecs)
            finally:
                for v in raw_vecs:
                    v.destroy()
    except Exception:
        if pmg is not None:
            pmg.destroy()
        else:
            if assembled_coarse is not None:
                assembled_coarse.destroy()
            for m in owned_meshes:
                m.close()
        raise

    return pmg
