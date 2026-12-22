"""GPU-resident PETSc MatShell, MatNest, SNES, TS, MPI halo exchange, and p-multigrid."""

from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid, PTransferMat
from cufem.petsc.snes import SNESProblem
from cufem.petsc.ts import TSProblem
from cufem.petsc.vec_interop import (
    comm_size,
    create_cuda_vec,
    get_petsc_stream,
    petsc_scalar_type,
    petsc_vec_buffer,
    resolve_device_id,
)

__all__ = [
    "BlockJacobiPC",
    "BlockMatShell",
    "MatShell",
    "PMultigrid",
    "PTransferMat",
    "SNESProblem",
    "TSProblem",
    "comm_size",
    "create_cuda_vec",
    "get_petsc_stream",
    "petsc_scalar_type",
    "petsc_vec_buffer",
    "resolve_device_id",
]
