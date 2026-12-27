"""Unified GPU-resident PETSc VecScatter halo exchange for MPI-parallel solvers."""

from __future__ import annotations

from typing import Any

import numpy as np

from cufem.petsc.vec_interop import (
    _import_petsc,
    create_cuda_vec,
    get_petsc_stream,
    verify_cuda_vec_device,
)
from cufem.runtime.mesh_gpu import MeshGPU


class HaloExchange:
    """Zero-copy GPU global (``VECMPICUDA``) <-> local (``VECSEQCUDA``) PETSc ``Scatter``.

    Shared by ``MatShell``, ``SNESProblem``, ``TSProblem``, ``BlockJacobiPC``,
    ``BlockMatShell``, and ``PTransferMat`` whenever ``comm.size > 1``. All MPI
    communication is delegated directly to PETSc's GPU-aware ``PetscSF`` / ``VecScatter``.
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
        self.block_size = mesh.block_size
        self.num_owned_scalar_dofs = mesh.num_owned_scalar_dofs
        self.num_local_scalar_dofs = mesh.num_scalar_dofs
        self.num_owned_dofs = mesh.num_owned_total_dofs
        self.num_local_dofs = mesh.total_dofs
        self._scalar_global_idx = np.ascontiguousarray(
            mesh.global_dof_indices, dtype=PETSc.IntType
        )

        # Build block-expanded global DOF indices for VECCUDA scatter
        mesh.device.set_current()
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

        is_from = PETSc.IS().createGeneral(g_idx, comm=PETSc.COMM_SELF)
        is_to = PETSc.IS().createStride(self.num_local_dofs, 0, 1, comm=PETSc.COMM_SELF)
        self.scatter = PETSc.Scatter().create(self.global_template, is_from, self.x_local, is_to)
        is_from.destroy()
        is_to.destroy()
        self._destroyed = False

    def _expand_global_indices(self, entries_per_node: int) -> Any:
        PETSc = _import_petsc()
        if entries_per_node == 1:
            return self._scalar_global_idx
        g_exp = np.empty(self._scalar_global_idx.size * entries_per_node, dtype=PETSc.IntType)
        for comp in range(entries_per_node):
            g_exp[comp::entries_per_node] = self._scalar_global_idx * entries_per_node + comp
        return g_exp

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

    def create_block_scatter(self, block_entries: int) -> tuple[Any, Any, Any]:
        """Create ``(global_vec, local_vec, scatter)`` with ``block_entries`` scalars per node."""
        PETSc = _import_petsc()
        n_owned = self.num_owned_scalar_dofs * block_entries
        n_local = self.num_local_scalar_dofs * block_entries
        g_vec = create_cuda_vec(n_owned, global_size=None, comm=self.comm, block_size=block_entries)
        l_vec = create_cuda_vec(n_local, comm=PETSc.COMM_SELF, block_size=block_entries)
        g_idx = self._expand_global_indices(block_entries)
        is_from = PETSc.IS().createGeneral(g_idx, comm=PETSc.COMM_SELF)
        is_to = PETSc.IS().createStride(n_local, 0, 1, comm=PETSc.COMM_SELF)
        scatter = PETSc.Scatter().create(g_vec, is_from, l_vec, is_to)
        is_from.destroy()
        is_to.destroy()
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
        self.scatter.destroy()
        self.global_template.destroy()
        self.x_local.destroy()
        self.y_local.destroy()
        self._destroyed = True
