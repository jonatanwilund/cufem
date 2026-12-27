"""Reusable GPU-resident matrix-free form evaluators for DOLFINx."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, from_device, to_device
from cufem.cufc.optimize.strategy import DofmapLayout
from cufem.dolfinx.forms import (
    ExtractedFormData,
    extract_form_data,
    merge_mesh_requirements,
    pack_form_constants,
)
from cufem.dolfinx.mesh import mesh_from_dolfinx
from cufem.dolfinx.vectors import cuda_vec_to_function, sync_function_to_device
from cufem.petsc._halo import HaloExchange
from cufem.petsc.vec_interop import (
    _import_petsc,
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    mpi_compile_guard,
    petsc_scalar_type,
    petsc_vec_buffer,
    validate_cuda_vec,
    verify_cuda_vec_device,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator, compile_form


def _is_petsc_cuda_vec(obj: Any) -> bool:
    return hasattr(obj, "getCUDAHandle") and hasattr(obj, "getLocalSize")


def _is_dolfinx_function(obj: Any) -> bool:
    return hasattr(obj, "x") and hasattr(obj, "function_space")


def _is_cuda_buffer(obj: Any) -> bool:
    return hasattr(obj, "handle") and hasattr(obj, "size")


def _mesh_for_extracted_form(
    V: Any,
    info: ExtractedFormData,
    *,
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
    ) = merge_mesh_requirements(info)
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


class _CoeffScatter:
    """Lazy GPU-resident PETSc ``VecScatter`` for a distributed coefficient space."""

    def __init__(self, V_c: Any, comm: Any, device: Any, device_id: int, stream: Any) -> None:
        PETSc = _import_petsc()
        imap = V_c.dofmap.index_map
        bs = int(V_c.dofmap.bs)
        n_owned_sc = int(imap.size_local)
        n_local_sc = n_owned_sc + int(imap.num_ghosts)
        self.n_owned = n_owned_sc * bs
        self.n_local = n_local_sc * bs
        self.stream = stream

        r_start, r_end = imap.local_range
        owned_g = np.arange(int(r_start), int(r_end), dtype=np.int64)
        ghost_g = np.asarray(imap.ghosts, dtype=np.int64)
        scalar_g = np.concatenate([owned_g, ghost_g])
        if bs == 1:
            g_idx = np.ascontiguousarray(scalar_g, dtype=PETSc.IntType)
        else:
            g_idx = np.empty(scalar_g.size * bs, dtype=PETSc.IntType)
            for comp in range(bs):
                g_idx[comp::bs] = scalar_g * bs + comp

        device.set_current()
        self.global_template = create_cuda_vec(
            self.n_owned, global_size=None, comm=comm, block_size=bs
        )
        self.local_vec = create_cuda_vec(self.n_local, comm=PETSc.COMM_SELF, block_size=bs)
        verify_cuda_vec_device(self.global_template, device_id, label="_CoeffScatter.global")
        verify_cuda_vec_device(self.local_vec, device_id, label="_CoeffScatter.local")

        is_from = PETSc.IS().createGeneral(g_idx, comm=PETSc.COMM_SELF)
        is_to = PETSc.IS().createStride(self.n_local, 0, 1, comm=PETSc.COMM_SELF)
        self.scatter = PETSc.Scatter().create(self.global_template, is_from, self.local_vec, is_to)
        is_from.destroy()
        is_to.destroy()
        self._destroyed = False

    def global_to_local(self, x_global: Any) -> Any:
        PETSc = _import_petsc()
        self.scatter.scatter(
            x_global, self.local_vec, PETSc.InsertMode.INSERT_VALUES, PETSc.ScatterMode.FORWARD
        )
        return self.local_vec

    def destroy(self) -> None:
        if self._destroyed:
            return
        self.scatter.destroy()
        self.global_template.destroy()
        self.local_vec.destroy()
        self._destroyed = True


class _CompiledFormBase:
    """Shared state and binding management for reusable DOLFINx GPU form evaluators."""

    def __init__(
        self,
        form: ufl.Form,
        *,
        mode: str,
        V: Any | None = None,
        bcs: Sequence[Any] | None = None,
        mesh_gpu: MeshGPU | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        scalar_type: str | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        device_id: int | None = None,
    ) -> None:
        if scalar_type is not None:
            st = scalar_type
        elif mesh_gpu is not None:
            st = mesh_gpu.scalar_type
        elif mode == "residual":
            st = petsc_scalar_type()
        else:
            st = (
                "float32"
                if (V is not None and np.dtype(V.mesh.geometry.x.dtype) == np.float32)
                else "float64"
            )

        np_dtype = np.float32 if st == "float32" else np.float64
        info = extract_form_data(
            form, V=V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
        )
        self.V = info.function_space
        self.comm = getattr(self.V.mesh, "comm", None)
        self._is_dist = comm_size(self.comm) > 1
        self._destroyed = False

        self._owns_mesh = mesh_gpu is None
        if mesh_gpu is None:
            mesh_gpu = _mesh_for_extracted_form(
                self.V, info, bcs=bcs, scalar_type=st, device_id=device_id
            )
        self.mesh_gpu: MeshGPU = mesh_gpu

        self._owned_bufs: list[Any] = []
        self._coeff_scatters: dict[int, _CoeffScatter] = {}
        try:
            self.op: MatrixFreeOperator = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    form,
                    mode=mode,  # type: ignore[arg-type]
                    scalar_type=self.mesh_gpu.scalar_type,
                    device_id=self.mesh_gpu.device_id,
                    max_regs_32bit=max_regs_32bit,
                    compile_options=compile_options,
                    warn_on_spills=warn_on_spills,
                ),
            )
            if mode == "residual":
                self._stream: Any = get_petsc_stream()
            else:
                try:
                    self._stream = get_petsc_stream()
                except Exception:
                    self._stream = self.mesh_gpu.stream

            self._d_coeff_bufs: dict[int, Any] = {}
            self._d_coeff_dofmaps: dict[int, Any] = {}
            self._coeff_to_idx: dict[Any, int] = {}
            self._coeff_objs: tuple[Any, ...] = tuple(self.op.form_spec.coefficients)
            for red_idx, c_obj in enumerate(self._coeff_objs):
                self._coeff_to_idx[c_obj] = red_idx
                if c_obj in info.coeff_arrays:
                    buf = to_device(
                        np.asarray(info.coeff_arrays[c_obj], dtype=self.mesh_gpu.dtype),
                        device=self.mesh_gpu.device,
                        stream=self._stream,
                    )
                    self._owned_bufs.append(buf)
                    self._d_coeff_bufs[red_idx] = buf
                if c_obj in info.coeff_dofmaps:
                    dm_aos = np.ascontiguousarray(info.coeff_dofmaps[c_obj], dtype=np.int32)
                    dm_soa = np.ascontiguousarray(dm_aos.T)
                    b_aos = to_device(dm_aos, device=self.mesh_gpu.device, stream=self._stream)
                    b_soa = to_device(dm_soa, device=self.mesh_gpu.device, stream=self._stream)
                    self._owned_bufs.extend((b_aos, b_soa))
                    self._d_coeff_dofmaps[red_idx] = {
                        DofmapLayout.AOS: b_aos,
                        DofmapLayout.SOA: b_soa,
                    }

            self._const_objs: tuple[Any, ...] = tuple(self.op.form_spec.constants)
            self._const_set: set[Any] = set(self._const_objs)
            self._constants_map: dict[Any, npt.NDArray[Any]] = dict(info.constants_map)
            self._const_host: npt.NDArray[Any] | None = None
            self._const_host_buf: Any | None = None
            self._d_constants: Any | None = None
            if self._const_objs:
                c_flat = pack_form_constants(
                    self._const_objs, dtype=self.mesh_gpu.dtype, overrides=self._constants_map
                )
                if c_flat is not None:
                    cc = _import_cuda_core()
                    self._const_host = np.ascontiguousarray(c_flat, dtype=self.mesh_gpu.dtype)
                    self._const_host_buf = cc.Buffer.from_handle(
                        self._const_host.ctypes.data,
                        self._const_host.nbytes,
                        owner=self._const_host,
                    )
                    self._d_constants = to_device(
                        self._const_host, device=self.mesh_gpu.device, stream=self._stream
                    )
                    self._owned_bufs.append(self._d_constants)
        except Exception:
            for b in self._owned_bufs:
                b.close()
            self._owned_bufs.clear()
            if self._owns_mesh:
                self.mesh_gpu.close()
            raise

    def _resolve_coeff_idx(self, coeff: Any) -> int:
        if coeff in self._coeff_to_idx:
            return self._coeff_to_idx[coeff]
        for idx, c_obj in enumerate(self._coeff_objs):
            if c_obj == coeff:
                return idx
        raise KeyError(f"Coefficient {coeff!r} is not part of the compiled form.")

    def _upload_constants_host(self) -> None:
        if self._d_constants is None or self._const_host is None or self._const_host_buf is None:
            return
        c_flat = pack_form_constants(
            self._const_objs, dtype=self.mesh_gpu.dtype, overrides=self._constants_map
        )
        if c_flat is None:
            return
        self._const_host[:] = c_flat
        self._d_constants.copy_from(self._const_host_buf, stream=self._stream)
        self._stream.sync()

    def update_constants(self, values: Mapping[Any, Any]) -> None:
        """Update one or more UFL/DOLFINx ``Constant`` values in place on the GPU."""
        for k, v in values.items():
            if k not in self._const_set:
                raise KeyError(f"Constant {k!r} is not part of the compiled form.")
            self._constants_map[k] = np.asarray(v, dtype=self.mesh_gpu.dtype).ravel()
        self._upload_constants_host()

    def sync_constants(self) -> None:
        """Re-read ``.value`` from all form ``Constant`` objects and upload to GPU."""
        for c_obj in self._const_objs:
            if hasattr(c_obj, "value"):
                self._constants_map[c_obj] = np.asarray(
                    c_obj.value, dtype=self.mesh_gpu.dtype
                ).ravel()
        self._upload_constants_host()

    def sync_coefficients(self, coeffs: Iterable[Any] | None = None) -> None:
        """Copy host ``Function.x.array`` data into the evaluator's GPU coefficient buffers."""
        targets = self._coeff_objs if coeffs is None else tuple(coeffs)
        for c_obj in targets:
            idx = self._resolve_coeff_idx(c_obj)
            if _is_dolfinx_function(c_obj) and idx in self._d_coeff_bufs:
                sync_function_to_device(
                    c_obj,
                    self._d_coeff_bufs[idx],
                    dtype=self.mesh_gpu.dtype,
                    stream=self._stream,
                )

    @contextmanager
    def _bind_coeffs(self, coeffs: Mapping[Any, Any] | None) -> Iterator[dict[int, Any]]:
        cbufs = dict(self._d_coeff_bufs)
        if not coeffs:
            yield cbufs
            return

        with ExitStack() as stack:
            for c_obj, val in coeffs.items():
                idx = self._resolve_coeff_idx(c_obj)
                if _is_petsc_cuda_vec(val):
                    validate_cuda_vec(val)
                    V_c = getattr(c_obj, "function_space", None)
                    vec_src = val
                    if self._is_dist and V_c is not None:
                        imap = V_c.dofmap.index_map
                        bs = int(V_c.dofmap.bs)
                        n_owned = int(imap.size_local) * bs
                        n_local = (int(imap.size_local) + int(imap.num_ghosts)) * bs
                        v_size = int(val.getLocalSize())
                        if v_size == n_owned and n_local != n_owned:
                            scatter = self._coeff_scatters.get(idx)
                            if scatter is None:
                                scatter = _CoeffScatter(
                                    V_c,
                                    self.comm,
                                    self.mesh_gpu.device,
                                    self.mesh_gpu.device_id,
                                    self._stream,
                                )
                                self._coeff_scatters[idx] = scatter
                            vec_src = scatter.global_to_local(val)
                        elif v_size not in (n_owned, n_local):
                            raise ValueError(
                                f"PETSc Vec local size ({v_size}) does not match coefficient "
                                f"owned ({n_owned}) or local ({n_local}) DOF count."
                            )
                    cbufs[idx] = stack.enter_context(petsc_vec_buffer(vec_src, "r"))
                elif _is_dolfinx_function(val):
                    if idx not in self._d_coeff_bufs:
                        raise ValueError(f"Coefficient {c_obj!r} has no backing GPU buffer.")
                    sync_function_to_device(
                        val,
                        self._d_coeff_bufs[idx],
                        dtype=self.mesh_gpu.dtype,
                        stream=self._stream,
                    )
                elif _is_cuda_buffer(val):
                    cbufs[idx] = val
                else:
                    raise TypeError(
                        f"Unsupported coefficient value type {type(val).__name__}; expected "
                        "PETSc VECCUDA, DOLFINx Function, or cuda.core.Buffer."
                    )
            yield cbufs

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        for sc in self._coeff_scatters.values():
            sc.destroy()
        self._coeff_scatters.clear()
        for b in self._owned_bufs:
            b.close()
        self._owned_bufs.clear()
        if self._owns_mesh:
            self.mesh_gpu.close()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_: object) -> None:
        self.destroy()


class CompiledVector(_CompiledFormBase):
    """Reusable GPU-resident assembler for a DOLFINx rank-1 UFL linear form ``L(v)``."""

    def __init__(
        self,
        L: ufl.Form,
        *,
        bcs: Sequence[Any] | None = None,
        mesh_gpu: MeshGPU | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        device_id: int | None = None,
    ) -> None:
        super().__init__(
            L,
            mode="residual",
            bcs=bcs,
            mesh_gpu=mesh_gpu,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            device_id=device_id,
        )
        self._halo: HaloExchange | None = (
            HaloExchange(self.mesh_gpu, self.comm, stream=self._stream) if self._is_dist else None
        )
        self._tmp_global: Any | None = None
        self._d_zeros: Any | None = None

    def create_vec(self) -> Any:
        """Allocate a distributed PETSc ``VECCUDA`` compatible with this linear form."""
        if self._halo is not None:
            return self._halo.create_global_vec()
        return create_cuda_vec(
            self.mesh_gpu.num_owned_total_dofs,
            comm=self.comm,
            block_size=self.mesh_gpu.block_size,
        )

    def _ensure_tmp_global(self) -> Any:
        if self._tmp_global is None:
            self._tmp_global = self.create_vec()
        return self._tmp_global

    def _assemble_into_petsc_vec(
        self,
        out: Any,
        cbufs: dict[int, Any],
        *,
        zero_output: bool,
        zero_bc_dofs: bool,
    ) -> None:
        validate_cuda_vec(out)
        n_own = self.mesh_gpu.num_owned_total_dofs
        if int(out.getLocalSize()) != n_own:
            raise ValueError(
                f"Output PETSc Vec local size ({out.getLocalSize()}) does not match "
                f"owned DOF count ({n_own})."
            )

        saved_mask = self.mesh_gpu.d_bc_mask
        if not zero_bc_dofs or self._halo is not None:
            self.mesh_gpu.d_bc_mask = None
        try:
            if self._halo is not None:
                with petsc_vec_buffer(self._halo.y_local, "w") as d_loc:
                    self.op.apply_device(
                        self.mesh_gpu,
                        None,
                        d_loc,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=self._d_coeff_dofmaps or None,
                        constants_buffer=self._d_constants,
                        zero_output=True,
                        apply_bc_identity=False,
                    )
                self._halo.local_to_global_add(self._halo.y_local, out, zero_output=zero_output)
            else:
                with petsc_vec_buffer(out, "w" if zero_output else "rw") as d_out:
                    self.op.apply_device(
                        self.mesh_gpu,
                        None,
                        d_out,
                        stream=self._stream,
                        coeff_buffers=cbufs or None,
                        coeff_dofmaps=self._d_coeff_dofmaps or None,
                        constants_buffer=self._d_constants,
                        zero_output=zero_output,
                        apply_bc_identity=False,
                    )
        finally:
            self.mesh_gpu.d_bc_mask = saved_mask

        if (
            self._halo is not None
            and zero_bc_dofs
            and self.mesh_gpu.d_bc_mask is not None
            and n_own > 0
        ):
            if self._d_zeros is None:
                self._d_zeros = self.mesh_gpu.device.allocate(
                    n_own * self.mesh_gpu.dtype.itemsize, stream=self._stream
                )
                self._d_zeros.fill(0, stream=self._stream)
            with petsc_vec_buffer(out, "rw") as d_out:
                self.mesh_gpu.apply_bc_values(
                    d_out, d_values=self._d_zeros, owned_only=True, stream=self._stream
                )
        self._stream.sync()

    def _assemble_into_buffer(
        self,
        out_buf: Any,
        cbufs: dict[int, Any],
        *,
        zero_output: bool,
        zero_bc_dofs: bool,
    ) -> None:
        itemsize = self.mesh_gpu.dtype.itemsize
        n_own = self.mesh_gpu.num_owned_total_dofs
        n_tot = self.mesh_gpu.total_dofs
        owned_bytes = n_own * itemsize
        total_bytes = n_tot * itemsize
        buf_bytes = int(out_buf.size)

        if self._halo is None:
            if buf_bytes not in (owned_bytes, total_bytes):
                raise ValueError(
                    f"Output GPU buffer size ({buf_bytes} B) does not match "
                    f"owned ({owned_bytes} B) or local ({total_bytes} B) DOF bytes."
                )
            saved_mask = self.mesh_gpu.d_bc_mask
            if not zero_bc_dofs:
                self.mesh_gpu.d_bc_mask = None
            try:
                self.op.apply_device(
                    self.mesh_gpu,
                    None,
                    out_buf,
                    stream=self._stream,
                    coeff_buffers=cbufs or None,
                    coeff_dofmaps=self._d_coeff_dofmaps or None,
                    constants_buffer=self._d_constants,
                    zero_output=zero_output,
                    apply_bc_identity=False,
                )
            finally:
                self.mesh_gpu.d_bc_mask = saved_mask
            self._stream.sync()
            return

        if not zero_output:
            raise ValueError(
                "MPI assembly into a raw GPU Buffer requires zero_output=True "
                "(use a PETSc VECCUDA for accumulation)."
            )
        if buf_bytes not in (owned_bytes, total_bytes):
            raise ValueError(
                f"Output GPU buffer size ({buf_bytes} B) does not match "
                f"owned ({owned_bytes} B) or local ({total_bytes} B) DOF bytes."
            )

        tmp_g = self._ensure_tmp_global()
        self._assemble_into_petsc_vec(
            tmp_g, cbufs, zero_output=True, zero_bc_dofs=zero_bc_dofs
        )
        if buf_bytes == owned_bytes:
            with petsc_vec_buffer(tmp_g, "r") as d_tmp:
                out_buf.copy_from(d_tmp, stream=self._stream)
        else:
            self._halo.global_to_local(tmp_g, self._halo.y_local)
            with petsc_vec_buffer(self._halo.y_local, "r") as d_loc:
                out_buf.copy_from(d_loc, stream=self._stream)
        self._stream.sync()

    def assemble(
        self,
        out: Any | None = None,
        *,
        coeffs: Mapping[Any, Any] | None = None,
        constants: Mapping[Any, Any] | None = None,
        zero_output: bool = True,
        zero_bc_dofs: bool = False,
    ) -> Any:
        """Assemble ``L(v)`` on GPU into a ``VECCUDA``, ``Function``, or ``cuda.core.Buffer``.

        Args:
            out: Optional target (allocates a new ``VECCUDA`` when ``None``).
            coeffs: Optional mapping ``{ufl_coeff: VECCUDA | dolfinx.Function | Buffer}``.
            constants: Optional mapping ``{ufl_constant: value}`` updated in place on GPU.
            zero_output: Zero ``out`` before assembly (``False`` accumulates into ``out``).
            zero_bc_dofs: Apply zero mask at Dirichlet BC DOFs (default ``False``).
        """
        if constants is not None:
            self.update_constants(constants)

        with self._bind_coeffs(coeffs) as cbufs:
            if out is None:
                vec = self.create_vec()
                self._assemble_into_petsc_vec(
                    vec, cbufs, zero_output=True, zero_bc_dofs=zero_bc_dofs
                )
                return vec
            if _is_petsc_cuda_vec(out):
                self._assemble_into_petsc_vec(
                    out, cbufs, zero_output=zero_output, zero_bc_dofs=zero_bc_dofs
                )
                return out
            if _is_dolfinx_function(out):
                if not zero_output:
                    raise ValueError(
                        "Assembling into a DOLFINx Function requires zero_output=True."
                    )
                vec = self._ensure_tmp_global()
                self._assemble_into_petsc_vec(
                    vec, cbufs, zero_output=True, zero_bc_dofs=zero_bc_dofs
                )
                return cuda_vec_to_function(vec, out)
            if _is_cuda_buffer(out):
                self._assemble_into_buffer(
                    out, cbufs, zero_output=zero_output, zero_bc_dofs=zero_bc_dofs
                )
                return out
            raise TypeError(
                f"Unsupported output target type {type(out).__name__}; expected "
                "None, PETSc VECCUDA, DOLFINx Function, or cuda.core.Buffer."
            )

    def destroy(self) -> None:
        if self._destroyed:
            return
        if self._tmp_global is not None:
            self._tmp_global.destroy()
            self._tmp_global = None
        if self._d_zeros is not None:
            self._d_zeros.close()
            self._d_zeros = None
        if self._halo is not None:
            self._halo.destroy()
            self._halo = None
        super().destroy()

    def __enter__(self) -> CompiledVector:
        return self


class CompiledScalar(_CompiledFormBase):
    """Reusable GPU-resident evaluator for a DOLFINx rank-0 UFL scalar functional."""

    def __init__(
        self,
        J: ufl.Form,
        *,
        V: Any | None = None,
        mesh_gpu: MeshGPU | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        scalar_type: str | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        device_id: int | None = None,
    ) -> None:
        super().__init__(
            J,
            mode="scalar",
            V=V,
            mesh_gpu=mesh_gpu,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            scalar_type=scalar_type,
            max_regs_32bit=max_regs_32bit,
            compile_options=compile_options,
            warn_on_spills=warn_on_spills,
            device_id=device_id,
        )
        self._d_scalar: Any = self.mesh_gpu.device.allocate(
            self.mesh_gpu.dtype.itemsize, stream=self._stream
        )
        self._owned_bufs.append(self._d_scalar)

    def evaluate(
        self,
        *,
        coeffs: Mapping[Any, Any] | None = None,
        constants: Mapping[Any, Any] | None = None,
    ) -> float:
        """Evaluate ``J`` on GPU (with ``MPI_SUM`` reduction across ranks)."""
        if constants is not None:
            self.update_constants(constants)

        with self._bind_coeffs(coeffs) as cbufs:
            self.op.apply_device(
                self.mesh_gpu,
                None,
                self._d_scalar,
                stream=self._stream,
                coeff_buffers=cbufs or None,
                coeff_dofmaps=self._d_coeff_dofmaps or None,
                constants_buffer=self._d_constants,
                zero_output=True,
            )
            local_val = float(
                from_device(self._d_scalar, (1,), self.mesh_gpu.dtype, stream=self._stream)[0]
            )

        if self._is_dist and self.comm is not None and hasattr(self.comm, "allreduce"):
            return float(self.comm.allreduce(local_val))
        return local_val

    def __enter__(self) -> CompiledScalar:
        return self
