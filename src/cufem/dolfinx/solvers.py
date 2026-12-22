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
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.dolfinx.forms import (
    ExtractedFormData,
    extract_form_data,
    merge_mesh_requirements,
    pack_form_constants,
)
from cufem.dolfinx.mesh import extract_bcs, mesh_from_dolfinx
from cufem.dolfinx.vectors import (
    cuda_vec_to_function,
    function_to_cuda_vec,
)
from cufem.petsc._halo import HaloExchange
from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid
from cufem.petsc.snes import SNESProblem
from cufem.petsc.ts import TSProblem
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator, compile_form

_LP_PREFIX_COUNTER = itertools.count(1)
_NLP_PREFIX_COUNTER = itertools.count(1)


def _attach_owned_meshes(wrapper: Any, owned_meshes: list[MeshGPU]) -> None:
    if not owned_meshes:
        return
    orig_destroy = wrapper.destroy

    def _destroy_with_meshes() -> None:
        try:
            orig_destroy()
        finally:
            for m in owned_meshes:
                m.close()

    wrapper.destroy = _destroy_with_meshes
    wrapper._cufem_owned_meshes = owned_meshes


def _mesh_for_extracted(
    V: Any,
    *extracted: ExtractedFormData,
    bcs: Sequence[Any] | None = None,
    scalar_type: str | None = None,
    device_id: int | None = None,
) -> MeshGPU:
    (
        cell_tags,
        facet_tags,
        needs_ext,
        needs_int,
        cell_sd,
        ext_sd,
        int_sd,
    ) = merge_mesh_requirements(*extracted)
    st = scalar_type if scalar_type is not None else petsc_scalar_type()
    return mesh_from_dolfinx(
        V,
        bcs=bcs,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        include_exterior_facets=needs_ext,
        include_interior_facets=needs_int,
        required_cell_tags=cell_sd,
        required_exterior_facet_tags=ext_sd,
        required_interior_facet_tags=int_sd,
        scalar_type=st,  # type: ignore[arg-type]
        device_id=device_id,
    )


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
            dm_aos = np.ascontiguousarray(info.coeff_dofmaps[c_obj], dtype=np.int32)
            dm_soa = np.ascontiguousarray(dm_aos.T)
            b_aos = to_device(dm_aos, device=mesh_gpu.device, stream=stream)
            b_soa = to_device(dm_soa, device=mesh_gpu.device, stream=stream)
            owned.extend((b_aos, b_soa))
            cdms[red_idx] = {DofmapLayout.AOS: b_aos, DofmapLayout.SOA: b_soa}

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
        mesh_gpu = _mesh_for_extracted(V, info, bcs=bcs, scalar_type=st, device_id=device_id)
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
            constants=info.constants_flat,
            compile_diagonal=compile_diagonal,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    _attach_owned_meshes(shell, owned_meshes)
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
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    info = extract_form_data(L, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype)
    V = info.function_space
    comm = getattr(V.mesh, "comm", None)
    is_dist = comm_size(comm) > 1

    owns_mesh = mesh_gpu is None
    if mesh_gpu is None:
        mesh_gpu = _mesh_for_extracted(V, info, scalar_type=st, device_id=device_id)

    try:
        op = compile_form(
            L,
            mode="residual",
            scalar_type=st,
            device_id=mesh_gpu.device_id,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
        stream = get_petsc_stream()
        halo = HaloExchange(mesh_gpu, comm, stream=stream) if is_dist else None
        cbufs, cdms, const_buf, owned_bufs = _upload_op_bindings(op, mesh_gpu, info, stream)
        try:
            if out is None:
                out = (
                    halo.create_global_vec()
                    if halo is not None
                    else create_cuda_vec(
                        mesh_gpu.num_owned_total_dofs,
                        comm=comm,
                        block_size=mesh_gpu.block_size,
                    )
                )
            else:
                validate_cuda_vec(out)

            saved_mask = mesh_gpu.d_bc_mask
            if not zero_bc_dofs:
                mesh_gpu.d_bc_mask = None
            try:
                if halo is not None:
                    with petsc_vec_buffer(halo.y_local, "w") as d_loc:
                        op.apply_device(
                            mesh_gpu,
                            None,
                            d_loc,
                            stream=stream,
                            coeff_buffers=cbufs or None,
                            coeff_dofmaps=cdms or None,
                            constants_buffer=const_buf,
                            zero_output=True,
                            apply_bc_identity=False,
                        )
                    halo.local_to_global_add(halo.y_local, out, zero_output=True)
                else:
                    with petsc_vec_buffer(out, "w") as d_out:
                        op.apply_device(
                            mesh_gpu,
                            None,
                            d_out,
                            stream=stream,
                            coeff_buffers=cbufs or None,
                            coeff_dofmaps=cdms or None,
                            constants_buffer=const_buf,
                            zero_output=True,
                            apply_bc_identity=False,
                        )
            finally:
                mesh_gpu.d_bc_mask = saved_mask

            if (
                halo is not None
                and zero_bc_dofs
                and mesh_gpu.d_bc_mask is not None
                and mesh_gpu.num_owned_total_dofs > 0
            ):
                n_own = mesh_gpu.num_owned_total_dofs
                d_zeros = mesh_gpu.device.allocate(n_own * mesh_gpu.dtype.itemsize, stream=stream)
                try:
                    d_zeros.fill(0, stream=stream)
                    with petsc_vec_buffer(out, "rw") as d_out:
                        mesh_gpu.apply_bc_values(
                            d_out, d_values=d_zeros, owned_only=True, stream=stream
                        )
                finally:
                    d_zeros.close()
            stream.sync()
        finally:
            if halo is not None:
                halo.destroy()
            for b in owned_bufs:
                b.close()
    finally:
        if owns_mesh:
            mesh_gpu.close()

    return out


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
    scalar_type = "float64"
    if mesh_gpu is not None:
        scalar_type = mesh_gpu.scalar_type
    elif V is not None and np.dtype(V.mesh.geometry.x.dtype) == np.float32:
        scalar_type = "float32"

    np_dtype = np.float32 if scalar_type == "float32" else np.float64
    info = extract_form_data(J, V=V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype)
    space = info.function_space

    owns_mesh = mesh_gpu is None
    if mesh_gpu is None:
        mesh_gpu = _mesh_for_extracted(space, info, scalar_type=scalar_type, device_id=device_id)

    try:
        op = compile_form(
            J,
            mode="scalar",
            scalar_type=mesh_gpu.scalar_type,
            device_id=mesh_gpu.device_id,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
        cbufs, cdms, const_buf, owned_bufs = _upload_op_bindings(
            op, mesh_gpu, info, mesh_gpu.stream
        )
        try:
            local_val = op.scalar_numpy(
                mesh_gpu,
                coeff_buffers=cbufs or None,
                coeff_dofmaps=cdms or None,
                constants_buffer=const_buf,
            )
        finally:
            for b in owned_bufs:
                b.close()
    finally:
        if owns_mesh:
            mesh_gpu.close()

    comm = getattr(space.mesh, "comm", None)
    if comm is not None and comm_size(comm) > 1 and hasattr(comm, "allreduce"):
        return float(comm.allreduce(local_val))
    return float(local_val)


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
        self.bcs = list(bcs) if bcs is not None else []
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
            self.mesh_gpu = _mesh_for_extracted(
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
            self.shell = MatShell(
                a,
                self.mesh_gpu,
                comm=self.comm,
                coeff_arrays=self._info_a.coeff_arrays or None,
                coeff_dofmaps=self._info_a.coeff_dofmaps or None,
                constants=self._info_a.constants_flat,
                compile_diagonal=compile_diagonal,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            )
            self.rhs_op = compile_form(
                L,
                mode="residual",
                scalar_type=st,
                device_id=self.mesh_gpu.device_id,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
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
            self.ksp.setOperators(self.shell.mat)
            self.ksp.setOptionsPrefix(self._prefix)

            opts = PETSc.Options()
            effective_opts: dict[str, Any] = dict(petsc_options) if petsc_options else {}
            if "pc_type" not in effective_opts:
                effective_opts["pc_type"] = "jacobi"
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

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Re-evaluate Dirichlet BC values in-place on GPU (DOF set must remain unchanged)."""
        if bcs is not None:
            self.bcs = list(bcs)
        bc_data = extract_bcs(self.V, self.bcs, dtype=self.mesh_gpu.dtype)
        if not np.array_equal(bc_data.local_dofs, self._bc_dofs):
            raise ValueError(
                "BC DOF set changed; construct a new LinearProblem when constrained DOFs change."
            )
        if bc_data.values is not None:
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
        shell = getattr(self, "shell", None)
        if shell is not None:
            shell.destroy()
        for buf in self._owned_rhs_bufs:
            buf.close()
        self._owned_rhs_bufs.clear()
        if self._owns_mesh and hasattr(self, "mesh_gpu"):
            self.mesh_gpu.close()

    def __enter__(self) -> LinearProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


class NonlinearProblem:
    """DOLFINx-idiomatic context manager for GPU-resident matrix-free nonlinear solves.

    Compiles the residual ``F(u; v)``, exact Jacobian action ``J(u) * dx``, and Jacobian
    diagonal ``diag(J(u))`` via ``SNESProblem``, applies isolated PETSc options (defaulting
    ``pc_type="jacobi"``), enforces Dirichlet BCs on GPU, and synchronizes ``self.u``.
    """

    def __init__(
        self,
        F: ufl.Form,
        u: Any,
        *,
        bcs: Sequence[Any] | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        petsc_options_prefix: str | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        mesh_gpu: MeshGPU | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        device_id: int | None = None,
    ) -> None:
        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64

        self.F = F
        self.u = u
        self.V = u.function_space
        self.bcs = list(bcs) if bcs is not None else []
        comm = getattr(self.V.mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

        self._info = extract_form_data(
            F,
            V=self.V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u,),
            dtype=np_dtype,
        )
        self._bc_dofs = extract_bcs(self.V, self.bcs, dtype=np_dtype).local_dofs
        self._owns_mesh = mesh_gpu is None
        if mesh_gpu is None:
            self.mesh_gpu = _mesh_for_extracted(
                self.V,
                self._info,
                bcs=self.bcs,
                scalar_type=st,
                device_id=device_id,
            )
        else:
            self.mesh_gpu = mesh_gpu

        self._destroyed = False
        self._prefix = (
            petsc_options_prefix
            if petsc_options_prefix is not None
            else f"cufem_nlp_{next(_NLP_PREFIX_COUNTER)}_"
        )
        self._applied_option_keys: list[str] = []

        try:
            self.problem = SNESProblem(
                F,
                u,
                self.mesh_gpu,
                comm=self.comm,
                coeff_arrays=self._info.coeff_arrays or None,
                coeff_dofmaps=self._info.coeff_dofmaps or None,
                constants=self._info.constants_map or None,
                max_regs_32bit=max_regs_32bit,
                compile_options=compile_options,
                warn_on_spills=warn_on_spills,
            )
            self.snes = self.problem.snes
            self.u_vec = self.problem.create_vec()
            self._stream = get_petsc_stream()

            self.snes.setOptionsPrefix(self._prefix)
            opts = PETSc.Options()
            effective_opts: dict[str, Any] = dict(petsc_options) if petsc_options else {}
            if "pc_type" not in effective_opts:
                effective_opts["pc_type"] = "jacobi"
            for key, val in effective_opts.items():
                full_key = f"{self._prefix}{key}"
                self._applied_option_keys.append(full_key)
                if val is None or val is True:
                    opts[full_key] = ""
                else:
                    opts[full_key] = str(val)
            self.snes.setFromOptions()
        except Exception:
            self.destroy()
            raise

    def attach_block_jacobi(self) -> BlockJacobiPC:
        """Lazily compile & attach a GPU Point-Block Jacobi PC to the SNES KSP."""
        return self.problem.attach_block_jacobi(self.snes.getKSP().getPC())

    def update_coefficients(self, coeffs: Sequence[Any] | None = None) -> None:
        """Re-upload auxiliary DOLFINx ``Function`` coefficients in-place on GPU."""
        targets: tuple[Any, ...] = (
            tuple(self._info.coeff_arrays.keys()) if coeffs is None else tuple(coeffs)
        )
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
        if not self._info.constants_map:
            return
        updated = {
            c: np.asarray(getattr(c, "value"), dtype=self.mesh_gpu.dtype).ravel()  # noqa: B009
            for c in self._info.constants_map
        }
        self.problem.update_constants(updated, sync=True)

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Re-evaluate Dirichlet BC values in-place on GPU (DOF set must remain unchanged)."""
        if bcs is not None:
            self.bcs = list(bcs)
        bc_data = extract_bcs(self.V, self.bcs, dtype=self.mesh_gpu.dtype)
        if not np.array_equal(bc_data.local_dofs, self._bc_dofs):
            raise ValueError(
                "BC DOF set changed; construct a new NonlinearProblem when constrained DOFs change."
            )
        if bc_data.values is not None:
            self.mesh_gpu.set_bc_values(bc_data.values, stream=self._stream)
            if self.problem._d_g_bc is not None:
                self.problem.update_g_bc(bc_data.values, sync=False)
            else:
                self.problem._bc_res_g = self.mesh_gpu.d_bc_values
            self._stream.sync()

    def solve(self) -> Any:
        """Solve ``F(u; v) = 0`` on GPU starting from ``self.u`` and return updated ``self.u``."""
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
        if self._owns_mesh and hasattr(self, "mesh_gpu"):
            self.mesh_gpu.close()

    def __enter__(self) -> NonlinearProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


def block_mat_shell(
    a: ufl.Form,
    spaces: Sequence[Any],
    *,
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

    meshes: list[MeshGPU] = []
    try:
        for i, V_i in enumerate(spaces):
            bcs_i = bcs[i] if bcs is not None else None
            m_i = _mesh_for_extracted(V_i, info, bcs=bcs_i, scalar_type=st, device_id=device_id)
            meshes.append(m_i)

        bshell = BlockMatShell(
            a,
            meshes,
            comm=comm,
            constants=info.constants_flat,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    except Exception:
        for m in meshes:
            m.close()
        raise

    _attach_owned_meshes(bshell, meshes)
    return bshell


def snes_problem(
    F: ufl.Form,
    u: Any,
    *,
    bcs: Sequence[Any] | None = None,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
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

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = _mesh_for_extracted(V, info, bcs=bcs, scalar_type=st, device_id=device_id)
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
            coeff_arrays=coeff_arrays_idx or None,
            coeff_dofmaps=coeff_dms_idx or None,
            constants=info.constants_map or None,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    _attach_owned_meshes(prob, owned_meshes)
    return prob


def ts_problem(
    ifunction_form: ufl.Form,
    u: Any,
    u_dot: Any,
    *,
    rhs_form: ufl.Form | None = None,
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

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = _mesh_for_extracted(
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
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    _attach_owned_meshes(prob, owned_meshes)
    return prob


def p_multigrid(
    a_levels: Sequence[ufl.Form],
    spaces: Sequence[Any],
    *,
    bcs: Sequence[Sequence[Any] | None] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    smoother_its: int = 2,
    coarse_max_it: int = 100,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
) -> PMultigrid:
    """Build a GPU matrix-free ``PMultigrid`` hierarchy from coarse-to-fine DOLFINx spaces."""
    if len(a_levels) < 2 or len(a_levels) != len(spaces):
        raise ValueError("p_multigrid requires at least 2 matching (a_levels, spaces) entries.")
    if bcs is not None and len(bcs) != len(spaces):
        raise ValueError(f"Expected {len(spaces)} per-level BC lists, got {len(bcs)}.")

    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    comm = getattr(spaces[-1].mesh, "comm", None)

    meshes: list[MeshGPU] = []
    levels: list[tuple[ufl.Form, MeshGPU, Any]] = []
    try:
        for lvl, (a_l, V_l) in enumerate(zip(a_levels, spaces, strict=True)):
            info_l = extract_form_data(
                a_l, V=V_l, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
            )
            bcs_l = bcs[lvl] if bcs is not None else None
            m_l = _mesh_for_extracted(V_l, info_l, bcs=bcs_l, scalar_type=st, device_id=device_id)
            meshes.append(m_l)
            levels.append((a_l, m_l, V_l.ufl_element()))
        pmg = PMultigrid(
            levels,
            comm=comm,
            smoother_its=smoother_its,
            coarse_max_it=coarse_max_it,
            compile_options=compile_options,
        )
    except Exception:
        for m in meshes:
            m.close()
        raise

    _attach_owned_meshes(pmg, meshes)
    return pmg
