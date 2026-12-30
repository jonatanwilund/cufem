"""Explicit host <-> GPU vector and BC transfers for DOLFINx Functions."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.dolfinx._dry_run import (
    DryRunMesh,
    is_dry_run_buffer,
    is_dry_run_mesh,
    is_dry_run_vec,
)
from cufem.dolfinx.mesh import extract_bcs
from cufem.petsc.vec_interop import (
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU


def _owned_dof_count(V: Any) -> int:
    return int(V.dofmap.index_map.size_local) * int(V.dofmap.bs)


def function_to_cuda_vec(
    u: Any,
    vec: Any | None = None,
    *,
    comm: Any | None = None,
) -> Any:
    """Copy a DOLFINx ``Function``'s owned DOFs into a GPU-resident PETSc ``VECCUDA``.

    If ``vec`` is omitted, allocates a compatible ``VECCUDA`` (``VECSEQCUDA`` in serial or
    ``VECMPICUDA`` under MPI) with matching block size. In ``dry_run`` mode, validates sizes
    against a :class:`DryRunVec` without touching PETSc or CUDA.
    """
    V = u.function_space
    bs = int(V.dofmap.bs)
    n_owned = _owned_dof_count(V)

    if is_dry_run_vec(vec):
        if int(vec.getLocalSize()) != n_owned:
            raise ValueError(
                f"DryRunVec local size {vec.getLocalSize()} does not match "
                f"Function owned DOF count {n_owned}."
            )
        return vec

    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64

    if vec is None:
        use_comm = comm if comm is not None else getattr(V.mesh, "comm", None)
        vec = create_cuda_vec(n_owned, comm=use_comm, block_size=bs)
    else:
        validate_cuda_vec(vec)
        if int(vec.getLocalSize()) != n_owned:
            raise ValueError(
                f"PETSc Vec local size {vec.getLocalSize()} does not match "
                f"Function owned DOF count {n_owned}."
            )

    host = np.ascontiguousarray(u.x.array[:n_owned], dtype=np_dtype)
    cc = _import_cuda_core()
    stream = get_petsc_stream()
    hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
    with petsc_vec_buffer(vec, "w") as d_vec:
        d_vec.copy_from(hbuf, stream=stream)
    stream.sync()
    return vec


def cuda_vec_to_function(
    vec: Any,
    u: Any,
    *,
    scatter_forward: bool = True,
) -> Any:
    """Copy a GPU-resident PETSc ``VECCUDA`` back into a DOLFINx ``Function``.

    Updates ``u.x.array[:n_owned]`` and calls ``u.x.scatter_forward()`` by default so ``u``
    is immediately consistent across MPI ghosts and ready for DOLFINx VTX/XDMF I/O or norms.
    In ``dry_run`` mode, validates sizes against a :class:`DryRunVec` and returns ``u``.
    """
    V = u.function_space
    n_owned = _owned_dof_count(V)
    if is_dry_run_vec(vec):
        if int(vec.getLocalSize()) != n_owned:
            raise ValueError(
                f"DryRunVec local size {vec.getLocalSize()} does not match "
                f"Function owned DOF count {n_owned}."
            )
        return u

    validate_cuda_vec(vec)
    if int(vec.getLocalSize()) != n_owned:
        raise ValueError(
            f"PETSc Vec local size {vec.getLocalSize()} does not match "
            f"Function owned DOF count {n_owned}."
        )

    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    host = np.empty(n_owned, dtype=np_dtype)

    cc = _import_cuda_core()
    stream = get_petsc_stream()
    hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
    with petsc_vec_buffer(vec, "r") as d_vec:
        hbuf.copy_from(d_vec, stream=stream)
    stream.sync()

    u.x.array[:n_owned] = host
    if scatter_forward and hasattr(u.x, "scatter_forward"):
        u.x.scatter_forward()
    return u


def sync_bcs_to_gpu(
    mesh_gpu: MeshGPU | DryRunMesh,
    V: Any,
    bcs: Sequence[Any],
    *,
    stream: Any | None = None,
) -> None:
    """Re-evaluate DOLFINx ``DirichletBC`` values and upload them to ``mesh_gpu.d_bc_values``."""
    bc_data = extract_bcs(V, bcs, dtype=mesh_gpu.dtype)
    if bc_data.values is not None:
        if is_dry_run_mesh(mesh_gpu):
            mesh_gpu.set_bc_values(bc_data.values)
        else:
            mesh_gpu.set_bc_values(bc_data.values, stream=stream)


def sync_function_to_device(
    u: Any,
    d_buf: Any,
    *,
    dtype: Any = np.float64,
    stream: Any | None = None,
) -> None:
    """Copy a DOLFINx ``Function``'s local DOF array into an existing GPU ``Buffer``."""
    if is_dry_run_buffer(d_buf):
        host = np.ascontiguousarray(u.x.array, dtype=np.dtype(dtype))
        if host.nbytes != int(d_buf.size):
            raise ValueError(
                f"Function array size ({host.nbytes} B) does not match "
                f"DryRunBuffer size ({int(d_buf.size)} B)."
            )
        return
    comm = getattr(getattr(getattr(u, "function_space", None), "mesh", None), "comm", None)
    if comm_size(comm) > 1 and hasattr(u.x, "scatter_forward"):
        u.x.scatter_forward()
    host = np.ascontiguousarray(u.x.array, dtype=np.dtype(dtype))
    cc = _import_cuda_core()
    active_stream = stream if stream is not None else get_petsc_stream()
    hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
    d_buf.copy_from(hbuf, stream=active_stream)
    if stream is None:
        active_stream.sync()


def sync_device_to_function(
    d_buf: Any,
    u: Any,
    *,
    dtype: Any | None = None,
    stream: Any | None = None,
    scatter_forward: bool = True,
) -> Any:
    """Copy a GPU ``Buffer`` back into a DOLFINx ``Function``'s host array."""
    np_dtype = np.dtype(dtype if dtype is not None else u.x.array.dtype)
    V = u.function_space
    n_owned = _owned_dof_count(V)
    n_total = int(u.x.array.size)
    raw_bytes = int(d_buf.size)
    if raw_bytes % np_dtype.itemsize != 0:
        raise ValueError(
            f"GPU buffer byte size ({raw_bytes}) is not divisible by dtype size "
            f"({np_dtype.itemsize})."
        )
    buf_elems = raw_bytes // np_dtype.itemsize
    if buf_elems not in (n_owned, n_total):
        raise ValueError(
            f"GPU buffer length ({buf_elems}) does not match Function owned ({n_owned}) "
            f"or local ({n_total}) DOF count."
        )

    if is_dry_run_buffer(d_buf):
        return u

    if buf_elems > 0:
        host = np.empty(buf_elems, dtype=np_dtype)
        cc = _import_cuda_core()
        active_stream = stream if stream is not None else get_petsc_stream()
        hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
        hbuf.copy_from(d_buf, stream=active_stream)
        active_stream.sync()

        comm = getattr(getattr(V, "mesh", None), "comm", None)
        if scatter_forward and comm_size(comm) > 1 and hasattr(u.x, "scatter_forward"):
            u.x.array[:n_owned] = host[:n_owned]
            u.x.scatter_forward()
        elif buf_elems == n_total:
            u.x.array[:] = host
        else:
            u.x.array[:n_owned] = host
    return u
