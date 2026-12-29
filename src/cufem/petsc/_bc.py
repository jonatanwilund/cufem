"""Shared GPU Dirichlet BC kernels, residual state, and RHS-lift helpers for PETSc wrappers."""

from __future__ import annotations

from typing import Any

import numpy as np
import numpy.typing as npt

from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel
from cufem.petsc.vec_interop import mpi_compile_guard, petsc_vec_buffer
from cufem.runtime.mesh_gpu import MeshGPU

_SNES_BC_RESIDUAL_KERNEL = """
extern "C" __global__ void __launch_bounds__(256)
cufc_apply_snes_bc_residual(
    int n_bc,
    const int* __restrict__ bc_indices,
    const {ctype}* __restrict__ u,
    const {ctype}* __restrict__ g,
    {ctype}* __restrict__ r
) {{
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k < n_bc) {{
        const int i = bc_indices[k];
        const {ctype} gval = (g != nullptr) ? g[i] : static_cast<{ctype}>(0);
        r[i] = u[i] - gval;
    }}
}}
""".lstrip()

_EXTRACT_BC_ONLY_KERNEL = """
extern "C" __global__ void __launch_bounds__(256)
cufc_extract_bc_only(
    int n,
    const unsigned char* __restrict__ bc_mask,
    const {ctype}* __restrict__ g,
    {ctype}* __restrict__ g_bc
) {{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {{
        g_bc[i] = bc_mask[i] ? g[i] : static_cast<{ctype}>(0);
    }}
}}
""".lstrip()


def compile_snes_bc_residual_kernel(comm: Any, device_id: int, scalar_type: str) -> Any:
    """Compile ``cufc_apply_snes_bc_residual`` under ``mpi_compile_guard``."""
    ctype = "float" if scalar_type == "float32" else "double"
    return mpi_compile_guard(
        comm,
        lambda: compile_cuda_kernel(
            _SNES_BC_RESIDUAL_KERNEL.format(ctype=ctype),
            "cufc_apply_snes_bc_residual",
            device_id=device_id,
            block_size=256,
            warn_on_spills=False,
        ),
    )


def compile_extract_bc_kernel(comm: Any, device_id: int, scalar_type: str) -> Any:
    """Compile ``cufc_extract_bc_only`` under ``mpi_compile_guard``."""
    ctype = "float" if scalar_type == "float32" else "double"
    return mpi_compile_guard(
        comm,
        lambda: compile_cuda_kernel(
            _EXTRACT_BC_ONLY_KERNEL.format(ctype=ctype),
            "cufc_extract_bc_only",
            device_id=device_id,
            block_size=256,
            warn_on_spills=False,
        ),
    )


def apply_owned_bc_identity(
    mesh: MeshGPU,
    op: Any,
    x_vec: Any,
    y_vec: Any,
    stream: Any,
    *,
    add: bool = False,
) -> None:
    """Apply ``y[bc] = x[bc]`` (or ``+=``) on owned Dirichlet BC DOFs."""
    if (
        mesh.d_bc_mask is None
        or mesh.d_owned_bc_indices is None
        or mesh.num_owned_bc_dofs == 0
    ):
        return
    n = mesh.num_owned_bc_dofs
    ker = op._get_bc_helper("add" if add else "set")
    grid = (n + 255) // 256
    with petsc_vec_buffer(x_vec, "r") as d_x, petsc_vec_buffer(y_vec, "rw") as d_y:
        ker.launch(stream, grid, 256, np.int32(n), mesh.d_owned_bc_indices, d_x, d_y)


def apply_owned_bc_diagonal(
    mesh: MeshGPU,
    op: Any,
    d_vec: Any,
    stream: Any,
) -> None:
    """Set ``d[bc] = 1`` on owned Dirichlet BC DOFs."""
    if (
        mesh.d_bc_mask is None
        or mesh.d_owned_bc_indices is None
        or mesh.num_owned_bc_dofs == 0
    ):
        return
    n = mesh.num_owned_bc_dofs
    ker = op._get_bc_helper("diagonal")
    grid = (n + 255) // 256
    with petsc_vec_buffer(d_vec, "rw") as d_owned:
        ker.launch(stream, grid, 256, np.int32(n), mesh.d_owned_bc_indices, d_owned)


def extract_bc_for_lift(
    mesh: MeshGPU,
    halo: Any | None,
    g_source: Any | None,
    extract_kernel: Any,
    stream: Any,
) -> tuple[Any | None, Any, list[Any], list[Any]]:
    """Extract ``g_bc`` (zero on interior, ``g`` on BC DOFs) for serial or MPI RHS lifting.

    Returns ``(g_bc_owned, g_bc_action_input, owned_petsc_vecs, owned_bufs)``.
    """
    is_petsc = g_source is not None and hasattr(g_source, "getCUDAHandle")
    if halo is not None:
        g_bc_owned = halo.create_global_vec()
        g_bc_loc = halo.create_local_vec()
        n_owned = mesh.num_owned_total_dofs
        grid = (n_owned + 255) // 256
        if mesh.d_bc_mask is not None and g_source is not None and n_owned > 0:
            with petsc_vec_buffer(g_bc_owned, "w") as d_g_bc:
                if is_petsc:
                    with petsc_vec_buffer(g_source, "r") as d_g:
                        extract_kernel.launch(
                            stream, grid, 256, np.int32(n_owned), mesh.d_bc_mask, d_g, d_g_bc
                        )
                else:
                    extract_kernel.launch(
                        stream, grid, 256, np.int32(n_owned), mesh.d_bc_mask, g_source, d_g_bc
                    )
        else:
            g_bc_owned.zeroEntries()
        halo.global_to_local(g_bc_owned, g_bc_loc)
        return g_bc_owned, g_bc_loc, [g_bc_owned, g_bc_loc], []

    n = mesh.total_dofs
    d_g_bc = mesh.device.allocate(n * mesh.dtype.itemsize, stream=stream)
    grid = (n + 255) // 256
    if mesh.d_bc_mask is not None and g_source is not None and n > 0:
        if is_petsc:
            with petsc_vec_buffer(g_source, "r") as d_g:
                extract_kernel.launch(
                    stream, grid, 256, np.int32(n), mesh.d_bc_mask, d_g, d_g_bc
                )
        else:
            extract_kernel.launch(
                stream, grid, 256, np.int32(n), mesh.d_bc_mask, g_source, d_g_bc
            )
    else:
        d_g_bc.fill(0, stream=stream)
    return d_g_bc, d_g_bc, [], [d_g_bc]


class _BCResidualState:
    """Per-mesh Dirichlet BC value buffer and ``r[bc] = u[bc] - g[bc]`` launch state."""

    def __init__(
        self,
        mesh: MeshGPU,
        stream: Any,
        kernel: Any,
        *,
        g_bc: npt.NDArray[Any] | None = None,
        allocate_owned: bool = False,
    ) -> None:
        self.mesh = mesh
        self._stream = stream
        self._kernel = kernel
        self._cc = _import_cuda_core()
        self.d_g_bc: Any | None = None
        self._d_g_bc_compact: Any | None = None
        self._bc_res_g: Any = mesh.d_bc_values if mesh.d_bc_values is not None else np.uint64(0)
        self._n_bc = np.int32(0)
        self._cfg: Any | None = None
        self.refresh()
        if g_bc is not None:
            self.update_g_bc(g_bc, sync=False)
        elif allocate_owned:
            self.ensure_owned_g_bc()

    def ensure_owned_g_bc(self) -> Any:
        """Lazily allocate a zero-initialized device BC value buffer of length ``total_dofs``."""
        if self.d_g_bc is None:
            self.d_g_bc = self.mesh.device.allocate(
                self.mesh.total_dofs * self.mesh.dtype.itemsize, stream=self._stream
            )
            self.d_g_bc.fill(0, stream=self._stream)
        self._bc_res_g = self.d_g_bc
        return self.d_g_bc

    def update_g_bc(self, g_bc: npt.NDArray[Any], *, sync: bool = True) -> None:
        """Update Dirichlet BC values ``g`` on GPU (compact, owned, or full local length)."""
        mesh = self.mesh
        arr = np.ascontiguousarray(g_bc, dtype=mesh.dtype).ravel()
        dst = self.ensure_owned_g_bc()
        if arr.size == mesh.total_dofs:
            hbuf = self._cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
            dst.copy_from(hbuf, stream=self._stream)
        elif arr.size == mesh.num_owned_total_dofs:
            if arr.nbytes > 0:
                sub = self._cc.Buffer.from_handle(int(dst.handle), arr.nbytes)
                try:
                    hbuf = self._cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
                    sub.copy_from(hbuf, stream=self._stream)
                finally:
                    sub.close()
        elif arr.size == mesh.num_bc_dofs and mesh.d_bc_indices is not None:
            if self._d_g_bc_compact is None:
                self._d_g_bc_compact = mesh.device.allocate(
                    mesh.num_bc_dofs * mesh.dtype.itemsize, stream=self._stream
                )
            hbuf = self._cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
            self._d_g_bc_compact.copy_from(hbuf, stream=self._stream)
            ker = mesh._get_bc_value_kernel("scatter")
            grid = (mesh.num_bc_dofs + 255) // 256
            ker.launch(
                self._stream,
                grid,
                256,
                np.int32(mesh.num_bc_dofs),
                mesh.d_bc_indices,
                self._d_g_bc_compact,
                dst,
            )
        else:
            raise ValueError(
                f"g_bc length {arr.size} must match num_bc_dofs={mesh.num_bc_dofs}, "
                f"num_owned_total_dofs={mesh.num_owned_total_dofs}, "
                f"or total_dofs={mesh.total_dofs}."
            )
        if sync:
            self._stream.sync()

    def update_g_bc_device(self, d_g_bc: Any, *, compact: bool = False) -> None:
        """Update Dirichlet BC values GPU-to-GPU (zero host sync)."""
        dst = self.ensure_owned_g_bc()
        if compact:
            if self.mesh.d_bc_indices is None or self.mesh.num_bc_dofs == 0:
                raise ValueError("Compact update_g_bc_device requires bc_dofs on MeshGPU.")
            ker = self.mesh._get_bc_value_kernel("scatter")
            grid = (self.mesh.num_bc_dofs + 255) // 256
            ker.launch(
                self._stream,
                grid,
                256,
                np.int32(self.mesh.num_bc_dofs),
                self.mesh.d_bc_indices,
                d_g_bc,
                dst,
            )
        else:
            dst.copy_from(d_g_bc, stream=self._stream)

    def apply_to_vec(self, u_vec: Any, *, owned_only: bool) -> None:
        """Enforce ``u[bc] = g[bc]`` in-place on a PETSc ``VECCUDA`` vector."""
        if self.mesh.d_bc_mask is None:
            return
        vals = self.d_g_bc if self.d_g_bc is not None else self.mesh.d_bc_values
        if vals is None:
            return
        with petsc_vec_buffer(u_vec, "rw") as d_u:
            self.mesh.apply_bc_values(
                d_u, d_values=vals, owned_only=owned_only, stream=self._stream
            )

    def apply_residual(self, u_vec: Any, f_vec: Any) -> None:
        """Launch ``f[bc] = u[bc] - g[bc]`` on owned BC DOFs of PETSc ``VECCUDA`` vectors."""
        if self._cfg is None:
            return
        hu = u_vec.getCUDAHandle("r")
        hf = f_vec.getCUDAHandle("rw")
        try:
            self.apply_residual_ptrs(int(hu), int(hf))
        finally:
            f_vec.restoreCUDAHandle(hf, "rw")
            u_vec.restoreCUDAHandle(hu, "r")

    def apply_residual_ptrs(self, u_ptr: int, f_ptr: int) -> None:
        """Launch ``f[bc] = u[bc] - g[bc]`` using raw device pointers."""
        if self._cfg is None:
            return
        self._cc.launch(
            self._stream,
            self._cfg,
            self._kernel.kernel,
            self._n_bc,
            self.mesh.d_owned_bc_indices,
            np.uint64(u_ptr),
            self._bc_res_g,
            np.uint64(f_ptr),
        )

    def refresh(self) -> None:
        """Rebuild cached BC kernel launch config and reset compact staging buffer."""
        n_bc = self.mesh.num_owned_bc_dofs
        self._n_bc = np.int32(n_bc)
        self._cfg = (
            self._kernel.get_launch_config((n_bc + 255) // 256, 256)
            if self.mesh.d_bc_mask is not None
            and self.mesh.d_owned_bc_indices is not None
            and n_bc > 0
            else None
        )
        if self.d_g_bc is None:
            self._bc_res_g = (
                self.mesh.d_bc_values if self.mesh.d_bc_values is not None else np.uint64(0)
            )
        if self._d_g_bc_compact is not None:
            self._d_g_bc_compact.close()
            self._d_g_bc_compact = None

    def sync_mesh_values(self, values: npt.NDArray[Any] | None = None) -> None:
        """Keep owned BC buffer or ``mesh.d_bc_values`` pointer aligned after BC updates."""
        if self.d_g_bc is not None and values is not None:
            self.update_g_bc(values, sync=False)
        elif self.d_g_bc is None:
            self._bc_res_g = (
                self.mesh.d_bc_values if self.mesh.d_bc_values is not None else np.uint64(0)
            )

    def destroy(self) -> None:
        if self.d_g_bc is not None:
            self.d_g_bc.close()
            self.d_g_bc = None
        if self._d_g_bc_compact is not None:
            self._d_g_bc_compact.close()
            self._d_g_bc_compact = None
