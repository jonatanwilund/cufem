"""Unified GPU-resident PETSc VecScatter halo exchange with double-overlapped compute."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np

from cufem.cufc.jit.introspection import _import_cuda_core, _import_cuda_driver
from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel, to_device
from cufem.petsc._bc import apply_owned_bc_diagonal, apply_owned_bc_identity
from cufem.petsc.vec_interop import (
    _import_petsc,
    create_cuda_vec,
    get_petsc_stream,
    mpi_compile_guard,
    petsc_scalar_itemsize,
    petsc_scalar_type,
    verify_cuda_vec_device,
)
from cufem.runtime.mesh_gpu import MeshGPU

_OVERLAP_HELPERS_SRC = """
extern "C" __global__ void __launch_bounds__(256)
cufc_gather_indexed(
    int n,
    const int* __restrict__ idx,
    const {ctype}* __restrict__ src,
    {ctype}* __restrict__ dst
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        const int k = idx[i];
        dst[k] = src[k];
    }}
}}

extern "C" __global__ void __launch_bounds__(256)
cufc_add_and_zero_indexed(
    int n,
    const int* __restrict__ idx,
    {ctype}* __restrict__ src_to_zero,
    {ctype}* __restrict__ dst
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        const int k = idx[i];
        dst[k] += src_to_zero[k];
        src_to_zero[k] = {zero};
    }}
}}
""".lstrip()


def _check_cu(err: Any, label: str) -> None:
    if int(err) != 0:
        raise RuntimeError(f"{label} failed: {err}")


def _expand_dofs(scalar_dofs: Any, block_size: int) -> Any:
    if block_size == 1 or scalar_dofs.size == 0:
        return np.ascontiguousarray(scalar_dofs, dtype=np.int32)
    out = np.empty(scalar_dofs.size * block_size, dtype=np.int32)
    for comp in range(block_size):
        out[comp::block_size] = scalar_dofs * block_size + comp
    return out


def _expand_global_indices(scalar_global_idx: Any, entries_per_node: int) -> Any:
    PETSc = _import_petsc()
    if entries_per_node == 1:
        return np.ascontiguousarray(scalar_global_idx, dtype=PETSc.IntType)
    g_exp = np.empty(scalar_global_idx.size * entries_per_node, dtype=PETSc.IntType)
    for comp in range(entries_per_node):
        g_exp[comp::entries_per_node] = scalar_global_idx * entries_per_node + comp
    return g_exp


def _create_global_to_local_scatter(g_vec: Any, l_vec: Any, g_idx: Any) -> Any:
    PETSc = _import_petsc()
    is_from = PETSc.IS().createGeneral(g_idx, comm=PETSc.COMM_SELF)
    is_to = PETSc.IS().createStride(int(g_idx.size), 0, 1, comm=PETSc.COMM_SELF)
    try:
        return PETSc.Scatter().create(g_vec, is_from, l_vec, is_to)
    finally:
        is_from.destroy()
        is_to.destroy()


class ForwardScatter:
    """Lightweight GPU-resident forward PETSc ``VecScatter`` for auxiliary coefficient spaces."""

    def __init__(
        self,
        scalar_global_indices: Any,
        num_owned_scalar: int,
        block_size: int,
        comm: Any,
        device_id: int,
    ) -> None:
        PETSc = _import_petsc()
        cc = _import_cuda_core()
        self.n_owned = int(num_owned_scalar) * int(block_size)
        self.n_local = int(scalar_global_indices.size) * int(block_size)
        g_idx = _expand_global_indices(scalar_global_indices, int(block_size))
        cc.Device(device_id).set_current()
        self.global_template = create_cuda_vec(
            self.n_owned, global_size=None, comm=comm, block_size=int(block_size)
        )
        self.local_vec = create_cuda_vec(
            self.n_local, comm=PETSc.COMM_SELF, block_size=int(block_size)
        )
        verify_cuda_vec_device(self.global_template, device_id, label="ForwardScatter.global")
        verify_cuda_vec_device(self.local_vec, device_id, label="ForwardScatter.local")
        self.scatter = _create_global_to_local_scatter(
            self.global_template, self.local_vec, g_idx
        )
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


class HaloExchange:
    """Zero-copy GPU global (``VECMPICUDA``) <-> local (``VECSEQCUDA``) PETSc ``Scatter``.

    Shared by ``MatShell``, ``SNESProblem``, ``TSProblem``, ``BlockJacobiPC``,
    ``BlockMatShell``, and ``PTransferMat`` whenever ``comm.size > 1``. When every rank
    has both interior and boundary cells plus ghost DOFs, provides ``execute_overlapped``
    to overlap ghost-only forward/reverse ``PetscSF`` communication on PETSc's stream
    with the interior-cell GPU kernel on a dedicated ``CU_STREAM_NON_BLOCKING`` stream.
    """

    def __init__(
        self,
        mesh: MeshGPU,
        comm: Any,
        *,
        stream: Any | None = None,
    ) -> None:
        PETSc = _import_petsc()
        if mesh.global_dof_indices is None:
            raise ValueError(
                "Multi-rank MPI execution requires MeshGPU(..., global_dof_indices=..., "
                "num_owned_dofs=...). Use cufem.dolfinx.mesh_from_dolfinx() or pass them "
                "explicitly when constructing MeshGPU."
            )
        if mesh.global_dof_indices.size != mesh.num_scalar_dofs:
            raise ValueError(
                f"global_dof_indices length ({mesh.global_dof_indices.size}) does not match "
                f"mesh.num_scalar_dofs ({mesh.num_scalar_dofs})."
            )

        self.mesh = mesh
        self.comm = comm
        self.stream = stream if stream is not None else get_petsc_stream()
        mesh.device.set_current()
        mesh.bind_stream(self.stream)
        self.block_size = mesh.block_size
        self.num_owned_scalar_dofs = mesh.num_owned_scalar_dofs
        self.num_local_scalar_dofs = mesh.num_scalar_dofs
        self.num_owned_dofs = mesh.num_owned_total_dofs
        self.num_local_dofs = mesh.total_dofs
        self._itemsize = petsc_scalar_itemsize()
        self._scalar_global_idx = np.ascontiguousarray(
            mesh.global_dof_indices, dtype=PETSc.IntType
        )
        self._cc = _import_cuda_core()
        self._cudrv = _import_cuda_driver()

        # Build block-expanded global DOF indices for VECCUDA scatter
        g_idx = self._expand_global_indices(self.block_size)
        self.global_template = create_cuda_vec(
            self.num_owned_dofs, global_size=None, comm=comm, block_size=self.block_size
        )
        self.x_local = create_cuda_vec(
            self.num_local_dofs, comm=PETSc.COMM_SELF, block_size=self.block_size
        )
        self.y_local = create_cuda_vec(
            self.num_local_dofs, comm=PETSc.COMM_SELF, block_size=self.block_size
        )
        verify_cuda_vec_device(
            self.global_template, mesh.device_id, label="HaloExchange.global_template"
        )
        verify_cuda_vec_device(self.x_local, mesh.device_id, label="HaloExchange.x_local")
        verify_cuda_vec_device(self.y_local, mesh.device_id, label="HaloExchange.y_local")

        self.scatter = _create_global_to_local_scatter(self.global_template, self.x_local, g_idx)

        # Setup double-overlapped ghost-only path (MPI-collective decision!)
        self._n_ghost = self.num_local_dofs - self.num_owned_dofs
        self._n_owned_bytes = self.num_owned_dofs * self._itemsize
        self._n_ghost_bytes = self._n_ghost * self._itemsize
        n_int, d_int, n_bnd, d_bnd, _, bnd_own_sc = mesh.get_interior_boundary_split()
        local_ok = self._n_ghost > 0 and n_int > 0 and n_bnd > 0
        self.can_overlap: bool = not self.allreduce_any(not local_ok)

        self.interior_subset: tuple[int, Any] | None = (
            (n_int, d_int) if (self.can_overlap and d_int is not None) else None
        )
        self.boundary_subset: tuple[int, Any] | None = (
            (n_bnd, d_bnd) if (self.can_overlap and d_bnd is not None) else None
        )
        self._raw_compute_stream: Any | None = None
        self.compute_stream: Any | None = None
        self._raw_bnd_stream: Any | None = None
        self._bnd_stream: Any | None = None
        self._ev_in: Any | None = None
        self._ev_int: Any | None = None
        self._ev_fwd: Any | None = None
        self._ev_bnd: Any | None = None
        self._x_ghost: Any | None = None
        self._y_ghost: Any | None = None
        self._y_bnd_local: Any | None = None
        self._y_halo_accum: Any | None = None
        self._extra_x_locals: list[Any] = []
        self._ghost_scatter: Any | None = None
        self._d_bnd_owned_dofs: Any | None = None
        self._d_recv_owned_dofs: Any | None = None
        self._n_bnd_owned: int = 0
        self._n_recv_owned: int = 0
        self._gather_ker: Any | None = None
        self._add_zero_ker: Any | None = None
        self._gather_cfg: Any | None = None
        self._add_bnd_cfg: Any | None = None
        self._add_recv_cfg: Any | None = None

        if self.can_overlap:
            err, least_prio, greatest_prio = self._cudrv.cuCtxGetStreamPriorityRange()
            if int(err) != 0:
                least_prio, greatest_prio = 0, 0
            err, raw_s = self._cudrv.cuStreamCreateWithPriority(
                1, int(least_prio)
            )  # CU_STREAM_NON_BLOCKING, lowest priority for interior kernel
            _check_cu(err, "cuStreamCreateWithPriority(compute)")
            self._raw_compute_stream = raw_s
            self.compute_stream = self._cc.Stream.from_handle(int(raw_s))

            err, raw_bnd = self._cudrv.cuStreamCreateWithPriority(
                1, int(greatest_prio)
            )  # CU_STREAM_NON_BLOCKING, highest priority for boundary pack/kernel
            _check_cu(err, "cuStreamCreateWithPriority(bnd)")
            self._raw_bnd_stream = raw_bnd
            self._bnd_stream = self._cc.Stream.from_handle(int(raw_bnd))

            for ev_attr in ("_ev_in", "_ev_int", "_ev_fwd", "_ev_bnd"):
                err, raw_ev = self._cudrv.cuEventCreate(2)  # CU_EVENT_DISABLE_TIMING
                _check_cu(err, f"cuEventCreate({ev_attr})")
                setattr(self, ev_attr, raw_ev)

            self._x_ghost = create_cuda_vec(
                self._n_ghost, comm=PETSc.COMM_SELF, block_size=self.block_size
            )
            self._y_ghost = create_cuda_vec(
                self._n_ghost, comm=PETSc.COMM_SELF, block_size=self.block_size
            )
            self._y_bnd_local = create_cuda_vec(
                self.num_local_dofs, comm=PETSc.COMM_SELF, block_size=self.block_size
            )
            verify_cuda_vec_device(
                self._y_bnd_local, mesh.device_id, label="HaloExchange._y_bnd_local"
            )
            self._y_bnd_local.zeroEntries()
            self._y_halo_accum = self.global_template.duplicate()
            self._y_halo_accum.zeroEntries()

            g_ghost_idx = g_idx[self.num_owned_dofs :]
            is_gf = PETSc.IS().createGeneral(g_ghost_idx, comm=PETSc.COMM_SELF)
            is_gt = PETSc.IS().createStride(self._n_ghost, 0, 1, comm=PETSc.COMM_SELF)
            self._ghost_scatter = PETSc.Scatter().create(
                self.global_template, is_gf, self._x_ghost, is_gt
            )
            is_gf.destroy()
            is_gt.destroy()

            # Discover exact owned DOFs receiving reverse-scatter contributions from remote ranks
            self._y_ghost.set(1.0)
            self._y_halo_accum.zeroEntries()
            self._ghost_scatter.scatter(
                self._y_ghost,
                self._y_halo_accum,
                PETSc.InsertMode.ADD_VALUES,
                PETSc.ScatterMode.REVERSE,
            )
            recv_arr = self._y_halo_accum.getArray(readonly=True)
            try:
                recv_owned = np.flatnonzero(recv_arr != 0.0).astype(np.int32)
            finally:
                del recv_arr
            self._y_halo_accum.zeroEntries()
            self._y_ghost.zeroEntries()

            bnd_owned = _expand_dofs(bnd_own_sc, self.block_size)
            self._n_bnd_owned = int(bnd_owned.size)
            self._n_recv_owned = int(recv_owned.size)
            if self._n_bnd_owned > 0:
                self._d_bnd_owned_dofs = to_device(
                    bnd_owned, device=mesh.device, stream=self.stream
                )
            if self._n_recv_owned > 0:
                self._d_recv_owned_dofs = to_device(
                    recv_owned, device=mesh.device, stream=self.stream
                )

            st = petsc_scalar_type()
            ctype = "float" if st == "float32" else "double"
            zero = "0.0f" if st == "float32" else "0.0"
            src = _OVERLAP_HELPERS_SRC.format(ctype=ctype, zero=zero)
            self._gather_ker = mpi_compile_guard(
                comm,
                lambda: compile_cuda_kernel(
                    src,
                    "cufc_gather_indexed",
                    device_id=mesh.device_id,
                    block_size=256,
                    warn_on_spills=False,
                ),
            )
            self._add_zero_ker = mpi_compile_guard(
                comm,
                lambda: compile_cuda_kernel(
                    src,
                    "cufc_add_and_zero_indexed",
                    device_id=mesh.device_id,
                    block_size=256,
                    warn_on_spills=False,
                ),
            )
            if self._n_bnd_owned > 0:
                g_cfg = (self._n_bnd_owned + 255) // 256
                self._gather_cfg = self._gather_ker.get_launch_config(g_cfg, 256)
                self._add_bnd_cfg = self._add_zero_ker.get_launch_config(g_cfg, 256)
            if self._n_recv_owned > 0:
                r_cfg = (self._n_recv_owned + 255) // 256
                self._add_recv_cfg = self._add_zero_ker.get_launch_config(r_cfg, 256)

        self._destroyed = False

    def _expand_global_indices(self, entries_per_node: int) -> Any:
        return _expand_global_indices(self._scalar_global_idx, entries_per_node)

    def _get_extra_local(self, idx: int) -> Any:
        while len(self._extra_x_locals) <= idx:
            self._extra_x_locals.append(self.x_local.duplicate())
        return self._extra_x_locals[idx]

    def bind_overlap_pair(
        self,
        op: Any,
        *,
        coeff_buffers: Mapping[int, Any] | None = None,
        coeff_dofmaps: Mapping[int, Any] | None = None,
        constants_buffer: Any | None = None,
        dynamic_coeff_indices: tuple[int, ...] = (),
    ) -> tuple[Any, Any]:
        """Bind interior/boundary ``BoundOperator`` pair for overlapped halo execution."""
        assert self.interior_subset is not None
        assert self.boundary_subset is not None
        owned_nbytes = self.num_owned_dofs * op.dtype.itemsize
        b_int = op.bind(
            self.mesh,
            coeff_buffers=coeff_buffers,
            coeff_dofmaps=coeff_dofmaps,
            constants_buffer=constants_buffer,
            apply_bc_identity=False,
            dynamic_coeff_indices=dynamic_coeff_indices,
            y_nbytes=owned_nbytes,
            stream=self.stream,
            cell_subset=self.interior_subset,
        )
        b_bnd = op.bind(
            self.mesh,
            coeff_buffers=coeff_buffers,
            coeff_dofmaps=coeff_dofmaps,
            constants_buffer=constants_buffer,
            apply_bc_identity=False,
            dynamic_coeff_indices=dynamic_coeff_indices,
            stream=self.stream,
            cell_subset=self.boundary_subset,
        )
        return b_int, b_bnd

    def create_global_vec(self) -> Any:
        """Allocate a distributed owned ``VECMPICUDA`` vector compatible with this halo."""
        return self.global_template.duplicate()

    def create_local_vec(self) -> Any:
        """Allocate a sequential owned+ghost ``VECSEQCUDA`` vector compatible with this halo."""
        return self.x_local.duplicate()

    def global_to_local(self, x_global: Any, dst_local: Any | None = None) -> Any:
        """Forward-scatter ``x_global`` (``VECMPICUDA``) into ``dst_local`` (``VECSEQCUDA``)."""
        PETSc = _import_petsc()
        dst = self.x_local if dst_local is None else dst_local
        self.scatter.scatter(
            x_global, dst, PETSc.InsertMode.INSERT_VALUES, PETSc.ScatterMode.FORWARD
        )
        return dst

    def local_to_global_add(
        self, src_local: Any, y_global: Any, *, zero_output: bool = True
    ) -> None:
        """Reverse-scatter-add ``src_local`` (``VECSEQCUDA``) into ``y_global``."""
        PETSc = _import_petsc()
        if zero_output:
            y_global.zeroEntries()
        self.scatter.scatter(
            src_local, y_global, PETSc.InsertMode.ADD_VALUES, PETSc.ScatterMode.REVERSE
        )

    def _pack_bnd_local_from_ghost(
        self, g_vec: Any, loc_vec: Any, bnd_stream: Any, bnd_h: Any
    ) -> None:
        """Populate boundary owned + ghost DOFs of ``loc_vec`` from ``g_vec`` and ``_x_ghost``."""
        assert self._x_ghost is not None
        hg = g_vec.getCUDAHandle("r")
        hxg = self._x_ghost.getCUDAHandle("r")
        hl = loc_vec.getCUDAHandle("w")
        try:
            (err,) = self._cudrv.cuMemcpyDtoDAsync(
                int(hl) + self._n_owned_bytes,
                int(hxg),
                self._n_ghost_bytes,
                bnd_h,
            )
            _check_cu(err, "cuMemcpyDtoDAsync(ghost->local)")
            if self._gather_cfg is not None:
                assert self._gather_ker is not None
                self._cc.launch(
                    bnd_stream,
                    self._gather_cfg,
                    self._gather_ker.kernel,
                    np.int32(self._n_bnd_owned),
                    self._d_bnd_owned_dofs,
                    np.uint64(int(hg)),
                    np.uint64(int(hl)),
                )
        finally:
            loc_vec.restoreCUDAHandle(hl, "w")
            self._x_ghost.restoreCUDAHandle(hxg, "r")
            g_vec.restoreCUDAHandle(hg, "r")

    def execute_overlapped(
        self,
        bound_int: Any,
        bound_bnd: Any,
        y_global: Any,
        *,
        zero_output: bool = True,
        x_global: Any | None = None,
        dyn_global_vecs: Mapping[int, Any] | None = None,
        static_local_vecs: Mapping[int, Any] | None = None,
    ) -> None:
        """Execute interior cells on ``compute_stream`` overlapped with ghost MPI communication."""
        assert self.can_overlap
        assert self.compute_stream is not None
        assert self._bnd_stream is not None
        assert self._raw_compute_stream is not None
        assert self._raw_bnd_stream is not None
        assert self._ev_in is not None
        assert self._ev_int is not None
        assert self._ev_fwd is not None
        assert self._ev_bnd is not None
        assert self._ghost_scatter is not None
        assert self._x_ghost is not None
        assert self._y_ghost is not None
        assert self._y_bnd_local is not None
        assert self._y_halo_accum is not None
        PETSc = _import_petsc()

        dyn_items: list[tuple[int, Any]] = (
            list(dyn_global_vecs.items()) if dyn_global_vecs else []
        )
        if dyn_items:
            expected_global = self.global_template.getSize()
            for cidx, gvec in dyn_items:
                if gvec.getLocalSize() != self.num_owned_dofs or gvec.getSize() != expected_global:
                    raise ValueError(
                        f"execute_overlapped() requires every dyn_global_vecs entry to match the "
                        f"halo DOF space (coeff {cidx}: local_size={gvec.getLocalSize()}, "
                        f"global_size={gvec.getSize()}, expected local_size={self.num_owned_dofs}, "
                        f"global_size={expected_global}, mesh.total_dofs={self.mesh.total_dofs})."
                    )
        static_items: list[tuple[int, Any]] = (
            list(static_local_vecs.items()) if static_local_vecs else []
        )
        # Assign primary forward-scatter vector (x_global for MatMult, else first dyn coeff)
        n_scatters = (1 if x_global is not None else 0) + len(dyn_items)
        while len(self._extra_x_locals) < max(0, n_scatters - 1):
            self._extra_x_locals.append(self.x_local.duplicate())

        scatter_items: list[tuple[str, int, Any, Any]] = []
        slot_idx = 0
        if x_global is not None:
            scatter_items.append(("x", -1, x_global, self.x_local))
            slot_idx = 1
        for cidx, gvec in dyn_items:
            loc_target = self.x_local if slot_idx == 0 else self._extra_x_locals[slot_idx - 1]
            scatter_items.append(("c", cidx, gvec, loc_target))
            slot_idx += 1

        stream_h = int(self.stream.handle)
        cstream_h = int(self._raw_compute_stream)
        bnd_h = int(self._raw_bnd_stream)
        cudrv = self._cudrv
        y_mode = "w" if zero_output else "rw"

        (err,) = cudrv.cuEventRecord(self._ev_in, stream_h)
        _check_cu(err, "cuEventRecord(ev_in)")
        # 1. Start non-blocking forward ghost scatter for the primary vector on PETSc's stream
        if scatter_items:
            _, _, v0_g, _ = scatter_items[0]
            self._ghost_scatter.begin(
                v0_g, self._x_ghost, PETSc.InsertMode.INSERT_VALUES, PETSc.ScatterMode.FORWARD
            )

        # 2. Launch interior-cell kernel on the low-priority non-blocking compute stream
        (err,) = cudrv.cuStreamWaitEvent(cstream_h, self._ev_in, 0)
        _check_cu(err, "cuStreamWaitEvent(compute, ev_in)")
        held_reads: list[tuple[Any, Any]] = []
        bnd_dirty = False
        halo_accum_dirty = False
        hy_g = y_global.getCUDAHandle(y_mode)
        try:
            hx_g_ptr: int | None = None
            if x_global is not None:
                hx_g = x_global.getCUDAHandle("r")
                held_reads.append((x_global, hx_g))
                hx_g_ptr = int(hx_g)
            int_cptrs: dict[int, int] = {}
            for cidx, gvec in dyn_items:
                hc = gvec.getCUDAHandle("r")
                held_reads.append((gvec, hc))
                int_cptrs[cidx] = int(hc)
            for cidx, lvec in static_items:
                hs = lvec.getCUDAHandle("r")
                held_reads.append((lvec, hs))
                int_cptrs[cidx] = int(hs)

            bound_int.launch(
                self.compute_stream,
                x_ptr=hx_g_ptr,
                y_ptr=int(hy_g),
                coeff_ptrs=int_cptrs or None,
                zero_output=zero_output,
            )
            (err,) = cudrv.cuEventRecord(self._ev_int, cstream_h)
            _check_cu(err, "cuEventRecord(ev_int)")

            # 3. Complete forward scatter(s) and pack boundary local vec(s) on high-prio bnd stream
            x_loc_ptr: int | None = None
            bnd_cptrs: dict[int, int] = {}
            bnd_held: list[tuple[Any, Any]] = []
            try:
                if scatter_items:
                    _, _, v0_g, v0_loc = scatter_items[0]
                    self._ghost_scatter.end(
                        v0_g,
                        self._x_ghost,
                        PETSc.InsertMode.INSERT_VALUES,
                        PETSc.ScatterMode.FORWARD,
                    )
                    (err,) = cudrv.cuEventRecord(self._ev_fwd, stream_h)
                    _check_cu(err, "cuEventRecord(ev_fwd)")
                    (err,) = cudrv.cuStreamWaitEvent(bnd_h, self._ev_fwd, 0)
                    _check_cu(err, "cuStreamWaitEvent(bnd, ev_fwd)")
                    self._pack_bnd_local_from_ghost(v0_g, v0_loc, self._bnd_stream, bnd_h)
                    for _kind_i, _cidx_i, vi_g, vi_loc in scatter_items[1:]:
                        # Ensure previous _x_ghost copy completes before overwriting _x_ghost
                        (err,) = cudrv.cuEventRecord(self._ev_bnd, bnd_h)
                        _check_cu(err, "cuEventRecord(ev_bnd_pack)")
                        (err,) = cudrv.cuStreamWaitEvent(stream_h, self._ev_bnd, 0)
                        _check_cu(err, "cuStreamWaitEvent(stream, ev_bnd_pack)")
                        self._ghost_scatter.scatter(
                            vi_g,
                            self._x_ghost,
                            PETSc.InsertMode.INSERT_VALUES,
                            PETSc.ScatterMode.FORWARD,
                        )
                        (err,) = cudrv.cuEventRecord(self._ev_fwd, stream_h)
                        _check_cu(err, "cuEventRecord(ev_fwd_i)")
                        (err,) = cudrv.cuStreamWaitEvent(bnd_h, self._ev_fwd, 0)
                        _check_cu(err, "cuStreamWaitEvent(bnd, ev_fwd_i)")
                        self._pack_bnd_local_from_ghost(vi_g, vi_loc, self._bnd_stream, bnd_h)
                    for kind_i, cidx_i, _, vi_loc in scatter_items:
                        hl_i = vi_loc.getCUDAHandle("r")
                        bnd_held.append((vi_loc, hl_i))
                        if kind_i == "x":
                            x_loc_ptr = int(hl_i)
                        else:
                            bnd_cptrs[cidx_i] = int(hl_i)
                else:
                    (err,) = cudrv.cuStreamWaitEvent(bnd_h, self._ev_in, 0)
                    _check_cu(err, "cuStreamWaitEvent(bnd, ev_in)")
                for cidx, lvec in static_items:
                    bnd_cptrs[cidx] = int(
                        next(h for v, h in held_reads if v is lvec)
                    )

                # 4. Launch tiny boundary-cell kernel on high-priority stream (preempts interior!)
                hy_loc = self._y_bnd_local.getCUDAHandle("rw")
                try:
                    bnd_dirty = True
                    bound_bnd.launch(
                        self._bnd_stream,
                        x_ptr=x_loc_ptr,
                        y_ptr=int(hy_loc),
                        coeff_ptrs=bnd_cptrs or None,
                        zero_output=False,
                    )
                    hy_g_out = self._y_ghost.getCUDAHandle("w")
                    try:
                        (err,) = cudrv.cuMemcpyDtoDAsync(
                            int(hy_g_out),
                            int(hy_loc) + self._n_owned_bytes,
                            self._n_ghost_bytes,
                            bnd_h,
                        )
                        _check_cu(err, "cuMemcpyDtoDAsync(local->ghost)")
                        (err,) = cudrv.cuMemsetD8Async(
                            int(hy_loc) + self._n_owned_bytes,
                            0,
                            self._n_ghost_bytes,
                            bnd_h,
                        )
                        _check_cu(err, "cuMemsetD8Async(_y_bnd_local ghost)")
                    finally:
                        self._y_ghost.restoreCUDAHandle(hy_g_out, "w")
                finally:
                    self._y_bnd_local.restoreCUDAHandle(hy_loc, "rw")
            finally:
                for vec_i, h_i in reversed(bnd_held):
                    vec_i.restoreCUDAHandle(h_i, "r")

            # 5. Reverse ghost scatter on PETSc stream (STILL overlapped with interior!)
            (err,) = cudrv.cuEventRecord(self._ev_bnd, bnd_h)
            _check_cu(err, "cuEventRecord(ev_bnd)")
            (err,) = cudrv.cuStreamWaitEvent(stream_h, self._ev_bnd, 0)
            _check_cu(err, "cuStreamWaitEvent(stream, ev_bnd)")
            halo_accum_dirty = True
            self._ghost_scatter.scatter(
                self._y_ghost,
                self._y_halo_accum,
                PETSc.InsertMode.ADD_VALUES,
                PETSc.ScatterMode.REVERSE,
            )

            # 6. Wait for interior kernel, then merge boundary-owned + recv-owned into y_global
            (err,) = cudrv.cuStreamWaitEvent(stream_h, self._ev_int, 0)
            _check_cu(err, "cuStreamWaitEvent(stream, ev_int)")
            if self._add_bnd_cfg is not None:
                assert self._add_zero_ker is not None
                hy_loc = self._y_bnd_local.getCUDAHandle("rw")
                try:
                    self._cc.launch(
                        self.stream,
                        self._add_bnd_cfg,
                        self._add_zero_ker.kernel,
                        np.int32(self._n_bnd_owned),
                        self._d_bnd_owned_dofs,
                        np.uint64(int(hy_loc)),
                        np.uint64(int(hy_g)),
                    )
                finally:
                    self._y_bnd_local.restoreCUDAHandle(hy_loc, "rw")
            bnd_dirty = False
            if self._add_recv_cfg is not None:
                assert self._add_zero_ker is not None
                hy_acc = self._y_halo_accum.getCUDAHandle("rw")
                try:
                    self._cc.launch(
                        self.stream,
                        self._add_recv_cfg,
                        self._add_zero_ker.kernel,
                        np.int32(self._n_recv_owned),
                        self._d_recv_owned_dofs,
                        np.uint64(int(hy_acc)),
                        np.uint64(int(hy_g)),
                    )
                finally:
                    self._y_halo_accum.restoreCUDAHandle(hy_acc, "rw")
            halo_accum_dirty = False
        except BaseException:
            if bnd_dirty:
                try:
                    self._bnd_stream.sync()
                    self.stream.sync()
                    self._y_bnd_local.zeroEntries()
                except Exception:
                    pass
            if halo_accum_dirty:
                try:
                    self.stream.sync()
                    self._y_halo_accum.zeroEntries()
                except Exception:
                    pass
            raise
        finally:
            for vec_r, h_r in reversed(held_reads):
                vec_r.restoreCUDAHandle(h_r, "r")
            y_global.restoreCUDAHandle(hy_g, y_mode)

    def create_block_scatter(self, block_entries: int) -> tuple[Any, Any, Any]:
        """Create ``(global_vec, local_vec, scatter)`` with ``block_entries`` scalars per node."""
        PETSc = _import_petsc()
        n_owned = self.num_owned_scalar_dofs * block_entries
        n_local = self.num_local_scalar_dofs * block_entries
        g_vec = create_cuda_vec(n_owned, global_size=None, comm=self.comm, block_size=block_entries)
        l_vec = create_cuda_vec(n_local, comm=PETSc.COMM_SELF, block_size=block_entries)
        g_idx = self._expand_global_indices(block_entries)
        scatter = _create_global_to_local_scatter(g_vec, l_vec, g_idx)
        return g_vec, l_vec, scatter

    def allreduce_any(self, flag: bool) -> bool:
        """Collective logical-OR across ``self.comm`` (supports ``PETSc.Comm`` or ``MPI.Comm``)."""
        if hasattr(self.comm, "tompi4py"):
            return bool(self.comm.tompi4py().allreduce(int(bool(flag))))
        if hasattr(self.comm, "allreduce"):
            return bool(self.comm.allreduce(int(bool(flag))))
        PETSc = _import_petsc()
        v = PETSc.Vec().create(comm=self.comm)
        v.setType(PETSc.Vec.Type.STANDARD)
        v.setSizes((1, None))
        v.setUp()
        v.set(1.0 if flag else 0.0)
        res = float(v.norm(PETSc.NormType.NORM_INFINITY)) > 0.0
        v.destroy()
        return res

    def destroy(self) -> None:
        if self._destroyed:
            return
        self.mesh.device.set_current()
        for s in (self.stream, self.compute_stream, self._bnd_stream):
            if s is not None:
                s.sync()
        destroy_errors: list[str] = []
        if self._ghost_scatter is not None:
            self._ghost_scatter.destroy()
            self._ghost_scatter = None
        for attr in ("_x_ghost", "_y_ghost", "_y_bnd_local", "_y_halo_accum"):
            v = getattr(self, attr)
            if v is not None:
                v.destroy()
                setattr(self, attr, None)
        for v in self._extra_x_locals:
            v.destroy()
        self._extra_x_locals.clear()
        for attr in ("_d_bnd_owned_dofs", "_d_recv_owned_dofs"):
            b = getattr(self, attr)
            if b is not None:
                b.close()
                setattr(self, attr, None)
        for ev_attr in ("_ev_in", "_ev_int", "_ev_fwd", "_ev_bnd"):
            raw_ev = getattr(self, ev_attr)
            if raw_ev is not None:
                (err,) = self._cudrv.cuEventDestroy(raw_ev)
                if int(err) != 0:
                    destroy_errors.append(f"cuEventDestroy({ev_attr}) failed: {err}")
                setattr(self, ev_attr, None)
        if self._raw_bnd_stream is not None:
            (err,) = self._cudrv.cuStreamDestroy(self._raw_bnd_stream)
            if int(err) != 0:
                destroy_errors.append(f"cuStreamDestroy(bnd) failed: {err}")
            self._raw_bnd_stream = None
            self._bnd_stream = None
        if self._raw_compute_stream is not None:
            (err,) = self._cudrv.cuStreamDestroy(self._raw_compute_stream)
            if int(err) != 0:
                destroy_errors.append(f"cuStreamDestroy(compute) failed: {err}")
            self._raw_compute_stream = None
            self.compute_stream = None
        self.scatter.destroy()
        self.global_template.destroy()
        self.x_local.destroy()
        self.y_local.destroy()
        self._destroyed = True
        if destroy_errors:
            raise RuntimeError("; ".join(destroy_errors))


def _apply_bc_tail(
    bc_tail: Literal["identity_set", "identity_add", "diagonal"] | None,
    mesh: MeshGPU | None,
    bc_op: Any | None,
    x_vec: Any | None,
    y_vec: Any,
    stream: Any,
) -> None:
    if bc_tail is None or mesh is None or bc_op is None:
        return
    if bc_tail == "diagonal":
        apply_owned_bc_diagonal(mesh, bc_op, y_vec, stream)
    else:
        assert x_vec is not None
        apply_owned_bc_identity(mesh, bc_op, x_vec, y_vec, stream, add=(bc_tail == "identity_add"))


def launch_bound_op(
    stream: Any,
    y_vec: Any,
    *,
    bound_getter: Callable[[], Any],
    halo: HaloExchange | None = None,
    col_halo: HaloExchange | None = None,
    overlap_getter: Callable[[], tuple[Any, Any]] | None = None,
    x_vec: Any | None = None,
    dyn_global_vecs: Mapping[int, Any] | None = None,
    static_local_vecs: Mapping[int, Any] | None = None,
    zero_output: bool = True,
    bc_tail: Literal["identity_set", "identity_add", "diagonal"] | None = None,
    mesh: MeshGPU | None = None,
    bc_op: Any | None = None,
) -> None:
    """Dispatch a bound operator across overlapped MPI, standard MPI, or serial paths."""
    if overlap_getter is not None and halo is not None:
        b_int, b_bnd = overlap_getter()
        halo.execute_overlapped(
            b_int,
            b_bnd,
            y_vec,
            zero_output=zero_output,
            x_global=x_vec,
            dyn_global_vecs=dyn_global_vecs,
            static_local_vecs=static_local_vecs,
        )
        _apply_bc_tail(bc_tail, mesh, bc_op, x_vec, y_vec, stream)
        return

    bound = bound_getter()
    held_reads: list[tuple[Any, Any]] = []
    if halo is not None:
        x_loc = (col_halo or halo).global_to_local(x_vec) if x_vec is not None else None
        slot_idx = 1 if x_vec is not None else 0
        scattered_dyn: list[tuple[int, Any]] = []
        if dyn_global_vecs:
            for cidx, gvec in dyn_global_vecs.items():
                loc_target = halo.x_local if slot_idx == 0 else halo._get_extra_local(slot_idx - 1)
                halo.global_to_local(gvec, loc_target)
                scattered_dyn.append((cidx, loc_target))
                slot_idx += 1
        y_loc = halo.y_local
        hy = y_loc.getCUDAHandle("w")
        try:
            x_ptr: int | None = None
            if x_loc is not None:
                hx = x_loc.getCUDAHandle("r")
                held_reads.append((x_loc, hx))
                x_ptr = int(hx)
            cptrs: dict[int, int] = {}
            for cidx, lvec in scattered_dyn:
                hc = lvec.getCUDAHandle("r")
                held_reads.append((lvec, hc))
                cptrs[cidx] = int(hc)
            if static_local_vecs:
                for cidx, lvec in static_local_vecs.items():
                    hs = lvec.getCUDAHandle("r")
                    held_reads.append((lvec, hs))
                    cptrs[cidx] = int(hs)
            bound.launch(
                stream, x_ptr=x_ptr, y_ptr=int(hy), coeff_ptrs=cptrs or None, zero_output=True
            )
        finally:
            for v_r, h_r in reversed(held_reads):
                v_r.restoreCUDAHandle(h_r, "r")
            y_loc.restoreCUDAHandle(hy, "w")
        halo.local_to_global_add(y_loc, y_vec, zero_output=zero_output)
        _apply_bc_tail(bc_tail, mesh, bc_op, x_vec, y_vec, stream)
        return

    y_mode = "w" if zero_output else "rw"
    hy = y_vec.getCUDAHandle(y_mode)
    try:
        x_ptr = None
        if x_vec is not None:
            hx = x_vec.getCUDAHandle("r")
            held_reads.append((x_vec, hx))
            x_ptr = int(hx)
        cptrs = {}
        if dyn_global_vecs:
            for cidx, gvec in dyn_global_vecs.items():
                hc = gvec.getCUDAHandle("r")
                held_reads.append((gvec, hc))
                cptrs[cidx] = int(hc)
        if static_local_vecs:
            for cidx, lvec in static_local_vecs.items():
                hs = lvec.getCUDAHandle("r")
                held_reads.append((lvec, hs))
                cptrs[cidx] = int(hs)
        bound.launch(
            stream, x_ptr=x_ptr, y_ptr=int(hy), coeff_ptrs=cptrs or None, zero_output=zero_output
        )
    finally:
        for v_r, h_r in reversed(held_reads):
            v_r.restoreCUDAHandle(h_r, "r")
        y_vec.restoreCUDAHandle(hy, y_mode)
