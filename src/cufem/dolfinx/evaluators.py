"""Reusable GPU-resident matrix-free form evaluators for DOLFINx."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import ExitStack, contextmanager
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import KernelStats, _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, from_device, to_device
from cufem.dolfinx._dry_run import (
    DeviceMode,
    DryRunBuffer,
    DryRunMesh,
    DryRunReport,
    DryRunVec,
    dry_run_compile_form,
    is_dry_run_buffer,
    is_dry_run_vec,
    resolve_device_mode,
)
from cufem.dolfinx.forms import (
    extract_form_data,
    mesh_for_extracted_forms,
    pack_form_constants,
)
from cufem.dolfinx.vectors import cuda_vec_to_function, sync_function_to_device
from cufem.petsc._halo import ForwardScatter, HaloExchange
from cufem.petsc.vec_interop import (
    collect_operator_kernel_stats,
    comm_size,
    copy_value_to_device_buffer,
    create_cuda_vec,
    get_petsc_stream,
    is_cuda_buffer,
    is_petsc_cuda_vec,
    mpi_compile_guard,
    petsc_scalar_type,
    petsc_vec_buffer,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import compile_form


def _is_dolfinx_function(obj: Any) -> bool:
    return hasattr(obj, "x") and hasattr(obj, "function_space")


def _validate_dry_run_coeff_value(
    c_obj: Any,
    val: Any,
    expected_nbytes: int,
    dtype: np.dtype[Any],
    *,
    label: str = "coefficient",
) -> None:
    if is_dry_run_vec(val):
        actual = val.local_size * val.dtype.itemsize
        V_c = getattr(c_obj, "function_space", None)
        if V_c is not None:
            imap = V_c.dofmap.index_map
            bs = int(V_c.dofmap.bs)
            owned_bytes = int(imap.size_local) * bs * dtype.itemsize
            local_bytes = (int(imap.size_local) + int(imap.num_ghosts)) * bs * dtype.itemsize
            if actual not in (owned_bytes, local_bytes):
                raise ValueError(
                    f"{label} DryRunVec size ({actual} bytes) does not match coefficient "
                    f"owned ({owned_bytes} bytes) or local ({local_bytes} bytes) size."
                )
            return
        if actual != expected_nbytes:
            raise ValueError(
                f"{label} DryRunVec size ({actual} bytes) does not match "
                f"target buffer ({expected_nbytes} bytes)."
            )
        return
    if is_dry_run_buffer(val):
        if int(val.size) != expected_nbytes:
            raise ValueError(
                f"{label} DryRunBuffer size ({int(val.size)} bytes) does not match "
                f"target buffer ({expected_nbytes} bytes)."
            )
        return
    if _is_dolfinx_function(val):
        arr = np.ascontiguousarray(val.x.array, dtype=dtype)
    else:
        arr = np.ascontiguousarray(val, dtype=dtype)
    if arr.nbytes != expected_nbytes:
        raise ValueError(
            f"{label} array size ({arr.nbytes} bytes) does not match "
            f"target buffer ({expected_nbytes} bytes)."
        )


class _CompiledFormBase:
    """Shared state and binding management for reusable DOLFINx GPU form evaluators."""

    def __init__(
        self,
        form: ufl.Form,
        *,
        mode: str,
        V: Any | None = None,
        bcs: Sequence[Any] | None = None,
        mesh_gpu: MeshGPU | DryRunMesh | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        scalar_type: str | None = None,
        compile_options: CompileOptions | None = None,
        device_id: int | None = None,
        device: DeviceMode | None = None,
    ) -> None:
        resolved_mode = resolve_device_mode(device, mesh_gpu=mesh_gpu)
        self._dry_run: bool = resolved_mode == "dry_run"
        self._dry_run_report: DryRunReport | None = None

        if scalar_type is not None:
            st = scalar_type
        elif mesh_gpu is not None:
            st = mesh_gpu.scalar_type
        elif mode == "residual" and not self._dry_run:
            st = petsc_scalar_type()
        else:
            st = (
                "float32"
                if (V is not None and np.dtype(V.mesh.geometry.x.dtype) == np.float32)
                else "float64"
            )

        self._mode = mode
        self._compile_options: CompileOptions = compile_options or CompileOptions()
        np_dtype = np.float32 if st == "float32" else np.float64
        info = extract_form_data(
            form, V=V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
        )
        self.V = info.function_space
        if scalar_type is None and mesh_gpu is None and self._dry_run:
            st = "float32" if np.dtype(self.V.mesh.geometry.x.dtype) == np.float32 else "float64"
            np_dtype = np.float32 if st == "float32" else np.float64
        self.comm = getattr(self.V.mesh, "comm", None)
        self._is_dist = comm_size(self.comm) > 1
        self._closed = False

        self._owns_mesh = mesh_gpu is None
        if mesh_gpu is None:
            mesh_gpu = mesh_for_extracted_forms(
                self.V,
                info,
                bcs=bcs,
                scalar_type=st,
                device_id=device_id,
                device=resolved_mode,
            )
        self.mesh_gpu: Any = mesh_gpu

        self._owned_bufs: list[Any] = []
        self._coeff_scatters: dict[int, ForwardScatter] = {}

        self.op: Any = None
        self._stream: Any = None
        self._d_coeff_bufs: dict[int, Any] = {}
        self._d_coeff_dofmaps: dict[int, Any] = {}
        self._coeff_to_idx: dict[Any, int] = {}
        self._coeff_objs: tuple[Any, ...] = ()
        self._const_objs: tuple[Any, ...] = ()
        self._const_set: set[Any] = set()
        self._constants_map: dict[Any, npt.NDArray[Any]] = dict(info.constants_map)
        self._const_host: npt.NDArray[Any] | None = None
        self._const_host_buf: Any | None = None
        self._d_constants: Any | None = None

        if self._dry_run:
            try:
                kernels, sources, spec = dry_run_compile_form(
                    mode,
                    form,
                    mode=mode,  # type: ignore[arg-type]
                    scalar_type=self.mesh_gpu.scalar_type,
                    compile_options=self._compile_options,
                )
                self._dry_run_report = DryRunReport(
                    problem_type=type(self).__name__,
                    scalar_type=self.mesh_gpu.scalar_type,
                    kernels=kernels,
                    sources=sources,
                )
                self._coeff_objs = tuple(spec.coefficients)
                for red_idx, c_obj in enumerate(self._coeff_objs):
                    self._coeff_to_idx[c_obj] = red_idx
                    if c_obj in info.coeff_arrays:
                        arr = np.asarray(info.coeff_arrays[c_obj], dtype=self.mesh_gpu.dtype)
                        self._d_coeff_bufs[red_idx] = DryRunBuffer(
                            arr.nbytes, self.mesh_gpu.dtype, label=f"coeff[{red_idx}]"
                        )
                        self._owned_bufs.append(self._d_coeff_bufs[red_idx])
                self._const_objs = tuple(spec.constants)
                self._const_set = set(self._const_objs)
                if self._const_objs:
                    pack_form_constants(
                        self._const_objs, dtype=self.mesh_gpu.dtype, overrides=self._constants_map
                    )
            except Exception:
                for b in self._owned_bufs:
                    b.close()
                self._owned_bufs.clear()
                if self._owns_mesh:
                    self.mesh_gpu.close()
                raise
            return

        try:
            self.op = mpi_compile_guard(
                self.comm,
                lambda: compile_form(
                    form,
                    mode=mode,  # type: ignore[arg-type]
                    scalar_type=self.mesh_gpu.scalar_type,
                    device_id=self.mesh_gpu.device_id,
                    compile_options=self._compile_options,
                ),
            )
            if mode == "residual":
                self._stream = get_petsc_stream()
            else:
                try:
                    self._stream = get_petsc_stream()
                except Exception:
                    self._stream = self.mesh_gpu.stream

            self._coeff_objs = tuple(self.op.form_spec.coefficients)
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
                    assert isinstance(self.mesh_gpu, MeshGPU)
                    dm_pair = self.mesh_gpu.upload_dofmap_pair(
                        info.coeff_dofmaps[c_obj], stream=self._stream
                    )
                    self._owned_bufs.extend(dm_pair.values())
                    self._d_coeff_dofmaps[red_idx] = dm_pair

            self._const_objs = tuple(self.op.form_spec.constants)
            self._const_set = set(self._const_objs)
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

    def _get_or_create_coeff_scatter(self, idx: int, c_obj: Any, val: Any) -> Any:
        V_c = getattr(c_obj, "function_space", None)
        if not self._is_dist or V_c is None:
            return val
        imap = V_c.dofmap.index_map
        bs = int(V_c.dofmap.bs)
        n_owned = int(imap.size_local) * bs
        n_local = (int(imap.size_local) + int(imap.num_ghosts)) * bs
        v_size = int(val.getLocalSize())
        if v_size == n_owned and n_local != n_owned:
            scatter = self._coeff_scatters.get(idx)
            if scatter is None:
                r_start, r_end = imap.local_range
                scalar_g = np.concatenate(
                    [
                        np.arange(int(r_start), int(r_end), dtype=np.int64),
                        np.asarray(imap.ghosts, dtype=np.int64),
                    ]
                )
                scatter = ForwardScatter(
                    scalar_g,
                    int(imap.size_local),
                    bs,
                    self.comm,
                    self.mesh_gpu.device_id,
                )
                self._coeff_scatters[idx] = scatter
            return scatter.global_to_local(val)
        if v_size not in (n_owned, n_local):
            raise ValueError(
                f"PETSc Vec local size ({v_size}) does not match coefficient "
                f"owned ({n_owned}) or local ({n_local}) DOF count."
            )
        return val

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

    def update_constants(self, values: Mapping[Any, Any] | None = None) -> None:
        """Update form ``Constant`` values in place on GPU (or re-read all when ``None``)."""
        if values is None:
            for c_obj in self._const_objs:
                if hasattr(c_obj, "value"):
                    self._constants_map[c_obj] = np.asarray(
                        c_obj.value, dtype=self.mesh_gpu.dtype
                    ).ravel()
        else:
            for k, v in values.items():
                if k not in self._const_set:
                    raise KeyError(f"Constant {k!r} is not part of the compiled form.")
                self._constants_map[k] = np.asarray(v, dtype=self.mesh_gpu.dtype).ravel()
        if getattr(self, "_dry_run", False):
            if self._const_objs:
                pack_form_constants(
                    self._const_objs, dtype=self.mesh_gpu.dtype, overrides=self._constants_map
                )
            return
        self._upload_constants_host()

    def update_coefficients(
        self,
        values: Mapping[Any, Any] | Iterable[Any] | None = None,
    ) -> None:
        """Update GPU coefficient buffers from host arrays, ``Function``s, or GPU buffers."""
        if getattr(self, "_dry_run", False):
            if values is None:
                for c_obj in self._coeff_objs:
                    idx = self._resolve_coeff_idx(c_obj)
                    if _is_dolfinx_function(c_obj) and idx in self._d_coeff_bufs:
                        _validate_dry_run_coeff_value(
                            c_obj,
                            c_obj,
                            int(self._d_coeff_bufs[idx].size),
                            self.mesh_gpu.dtype,
                            label=f"coefficient[{idx}]",
                        )
                return
            if isinstance(values, Mapping):
                for c_obj, val in values.items():
                    idx = self._resolve_coeff_idx(c_obj)
                    if idx not in self._d_coeff_bufs:
                        raise ValueError(f"Coefficient {c_obj!r} has no backing GPU buffer.")
                    _validate_dry_run_coeff_value(
                        c_obj,
                        val,
                        int(self._d_coeff_bufs[idx].size),
                        self.mesh_gpu.dtype,
                        label=f"coefficient[{idx}]",
                    )
                return
            for c_obj in values:
                idx = self._resolve_coeff_idx(c_obj)
                if _is_dolfinx_function(c_obj) and idx in self._d_coeff_bufs:
                    _validate_dry_run_coeff_value(
                        c_obj,
                        c_obj,
                        int(self._d_coeff_bufs[idx].size),
                        self.mesh_gpu.dtype,
                        label=f"coefficient[{idx}]",
                    )
            return

        if values is None:
            for c_obj in self._coeff_objs:
                idx = self._resolve_coeff_idx(c_obj)
                if _is_dolfinx_function(c_obj) and idx in self._d_coeff_bufs:
                    sync_function_to_device(
                        c_obj,
                        self._d_coeff_bufs[idx],
                        dtype=self.mesh_gpu.dtype,
                        stream=self._stream,
                    )
            self._stream.sync()
            return

        if isinstance(values, Mapping):
            for c_obj, val in values.items():
                idx = self._resolve_coeff_idx(c_obj)
                if idx not in self._d_coeff_bufs:
                    raise ValueError(f"Coefficient {c_obj!r} has no backing GPU buffer.")
                dst = self._d_coeff_bufs[idx]
                if _is_dolfinx_function(val):
                    sync_function_to_device(
                        val,
                        dst,
                        dtype=self.mesh_gpu.dtype,
                        stream=self._stream,
                    )
                elif is_petsc_cuda_vec(val):
                    validate_cuda_vec(val)
                    vec_src = self._get_or_create_coeff_scatter(idx, c_obj, val)
                    copy_value_to_device_buffer(
                        dst,
                        vec_src,
                        dtype=self.mesh_gpu.dtype,
                        stream=self._stream,
                        label=f"coefficient[{idx}]",
                    )
                else:
                    copy_value_to_device_buffer(
                        dst,
                        val,
                        dtype=self.mesh_gpu.dtype,
                        stream=self._stream,
                        label=f"coefficient[{idx}]",
                    )
            self._stream.sync()
            return

        for c_obj in values:
            idx = self._resolve_coeff_idx(c_obj)
            if _is_dolfinx_function(c_obj) and idx in self._d_coeff_bufs:
                sync_function_to_device(
                    c_obj,
                    self._d_coeff_bufs[idx],
                    dtype=self.mesh_gpu.dtype,
                    stream=self._stream,
                )
        self._stream.sync()

    @contextmanager
    def _bind_coeffs(self, coeffs: Mapping[Any, Any] | None) -> Iterator[dict[int, Any]]:
        cbufs = dict(self._d_coeff_bufs)
        if not coeffs:
            yield cbufs
            return

        with ExitStack() as stack:
            for c_obj, val in coeffs.items():
                idx = self._resolve_coeff_idx(c_obj)
                if is_petsc_cuda_vec(val):
                    validate_cuda_vec(val)
                    vec_src = self._get_or_create_coeff_scatter(idx, c_obj, val)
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
                elif is_cuda_buffer(val):
                    cbufs[idx] = val
                else:
                    raise TypeError(
                        f"Unsupported coefficient value type {type(val).__name__}; expected "
                        "PETSc VECCUDA, DOLFINx Function, or cuda.core.Buffer."
                    )
            yield cbufs

    @property
    def is_dry_run(self) -> bool:
        """Return True if this evaluator was constructed in ``dry_run`` mode."""
        return bool(getattr(self, "_dry_run", False))

    def dry_run_report(self) -> DryRunReport:
        """Return the :class:`DryRunReport` (only available in ``dry_run`` mode)."""
        if not self.is_dry_run or self._dry_run_report is None:
            raise RuntimeError(
                f"{type(self).__name__}.dry_run_report() is only available in dry_run mode."
            )
        return self._dry_run_report

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` for this evaluator's CUDA kernels."""
        if self.is_dry_run:
            return {}
        return collect_operator_kernel_stats(self._mode, self.op)

    def close(self) -> None:
        """Idempotently release GPU buffers, MPI scatters, and internally owned ``MeshGPU``."""
        if self._closed:
            return
        self._closed = True
        for sc in self._coeff_scatters.values():
            sc.close()
        self._coeff_scatters.clear()
        for b in self._owned_bufs:
            b.close()
        self._owned_bufs.clear()
        if self._owns_mesh:
            self.mesh_gpu.close()

    def __enter__(self) -> Any:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class CompiledVector(_CompiledFormBase):
    """Reusable GPU-resident assembler for a DOLFINx rank-1 UFL linear form ``L(v)``."""

    def __init__(
        self,
        L: ufl.Form,
        *,
        bcs: Sequence[Any] | None = None,
        mesh_gpu: MeshGPU | DryRunMesh | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        compile_options: CompileOptions | None = None,
        device_id: int | None = None,
        device: DeviceMode | None = None,
    ) -> None:
        super().__init__(
            L,
            mode="residual",
            bcs=bcs,
            mesh_gpu=mesh_gpu,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            compile_options=compile_options,
            device_id=device_id,
            device=device,
        )
        self._halo: HaloExchange | None = (
            HaloExchange(self.mesh_gpu, self.comm, stream=self._stream)
            if (self._is_dist and not self._dry_run)
            else None
        )
        self._tmp_global: Any | None = None
        self._d_zeros: Any | None = None

    def create_vec(self) -> Any:
        """Allocate a distributed PETSc ``VECCUDA`` (or ``DryRunVec`` in ``dry_run`` mode)."""
        if self.is_dry_run:
            return DryRunVec(
                self.mesh_gpu.num_owned_total_dofs,
                block_size=self.mesh_gpu.block_size,
                dtype=self.mesh_gpu.dtype,
            )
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
                    apply_bc_mask=False,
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
                    apply_bc_mask=zero_bc_dofs,
                )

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
                apply_bc_mask=zero_bc_dofs,
            )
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
        self._assemble_into_petsc_vec(tmp_g, cbufs, zero_output=True, zero_bc_dofs=zero_bc_dofs)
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

        if self.is_dry_run:
            if coeffs:
                for c_obj, val in coeffs.items():
                    idx = self._resolve_coeff_idx(c_obj)
                    if idx not in self._d_coeff_bufs:
                        raise ValueError(f"Coefficient {c_obj!r} has no backing GPU buffer.")
                    _validate_dry_run_coeff_value(
                        c_obj,
                        val,
                        int(self._d_coeff_bufs[idx].size),
                        self.mesh_gpu.dtype,
                        label=f"coefficient[{idx}]",
                    )
            if out is None:
                return self.create_vec()
            if is_dry_run_vec(out):
                n_own = self.mesh_gpu.num_owned_total_dofs
                if int(out.getLocalSize()) != n_own:
                    raise ValueError(
                        f"Output DryRunVec local size ({out.getLocalSize()}) does not match "
                        f"owned DOF count ({n_own})."
                    )
                return out
            if _is_dolfinx_function(out):
                if not zero_output:
                    raise ValueError(
                        "Assembling into a DOLFINx Function requires zero_output=True."
                    )
                return out
            if is_dry_run_buffer(out):
                if self._is_dist and not zero_output:
                    raise ValueError(
                        "MPI assembly into a raw GPU Buffer requires zero_output=True "
                        "(use a PETSc VECCUDA for accumulation)."
                    )
                itemsize = self.mesh_gpu.dtype.itemsize
                owned_bytes = self.mesh_gpu.num_owned_total_dofs * itemsize
                total_bytes = self.mesh_gpu.total_dofs * itemsize
                if int(out.size) not in (owned_bytes, total_bytes):
                    raise ValueError(
                        f"Output DryRunBuffer size ({int(out.size)} B) does not match "
                        f"owned ({owned_bytes} B) or local ({total_bytes} B) DOF bytes."
                    )
                return out
            raise TypeError(
                f"Unsupported output target type {type(out).__name__}; expected "
                "None, DryRunVec, DOLFINx Function, or DryRunBuffer."
            )

        with self._bind_coeffs(coeffs) as cbufs:
            if out is None:
                vec = self.create_vec()
                self._assemble_into_petsc_vec(
                    vec, cbufs, zero_output=True, zero_bc_dofs=zero_bc_dofs
                )
                return vec
            if is_petsc_cuda_vec(out):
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
            if is_cuda_buffer(out):
                self._assemble_into_buffer(
                    out, cbufs, zero_output=zero_output, zero_bc_dofs=zero_bc_dofs
                )
                return out
            raise TypeError(
                f"Unsupported output target type {type(out).__name__}; expected "
                "None, PETSc VECCUDA, DOLFINx Function, or cuda.core.Buffer."
            )

    def close(self) -> None:
        if self._closed:
            return
        if self._tmp_global is not None:
            self._tmp_global.destroy()
            self._tmp_global = None
        if self._d_zeros is not None:
            self._d_zeros.close()
            self._d_zeros = None
        if self._halo is not None:
            self._halo.close()
            self._halo = None
        super().close()

    def __enter__(self) -> CompiledVector:
        return self


class CompiledScalar(_CompiledFormBase):
    """Reusable GPU-resident evaluator for a DOLFINx rank-0 UFL scalar functional."""

    def __init__(
        self,
        J: ufl.Form,
        *,
        V: Any | None = None,
        mesh_gpu: MeshGPU | DryRunMesh | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        scalar_type: str | None = None,
        compile_options: CompileOptions | None = None,
        device_id: int | None = None,
        device: DeviceMode | None = None,
    ) -> None:
        super().__init__(
            J,
            mode="scalar",
            V=V,
            mesh_gpu=mesh_gpu,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            scalar_type=scalar_type,
            compile_options=compile_options,
            device_id=device_id,
            device=device,
        )
        if self._dry_run:
            self._d_scalar: Any = DryRunBuffer(
                self.mesh_gpu.dtype.itemsize, self.mesh_gpu.dtype, label="scalar"
            )
            self._owned_bufs.append(self._d_scalar)
            return
        self._d_scalar = self.mesh_gpu.device.allocate(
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

        if self.is_dry_run:
            if coeffs:
                for c_obj, val in coeffs.items():
                    idx = self._resolve_coeff_idx(c_obj)
                    if idx not in self._d_coeff_bufs:
                        raise ValueError(f"Coefficient {c_obj!r} has no backing GPU buffer.")
                    _validate_dry_run_coeff_value(
                        c_obj,
                        val,
                        int(self._d_coeff_bufs[idx].size),
                        self.mesh_gpu.dtype,
                        label=f"coefficient[{idx}]",
                    )
            return 0.0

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
