"""Optional DOLFINx adapter layer for GPU-resident matrix-free FEM solves with cufem."""

from cufem.dolfinx.evaluators import (
    CompiledScalar,
    CompiledVector,
)
from cufem.dolfinx.forms import (
    ExtractedFormData,
    extract_form_data,
    pack_form_constants,
)
from cufem.dolfinx.mesh import (
    BCData,
    extract_bcs,
    extract_exterior_facets,
    extract_interior_facets,
    mesh_from_dolfinx,
    register_meshtags,
)
from cufem.dolfinx.solvers import (
    LinearProblem,
    NonlinearProblem,
    assemble_coarse_matrix,
    assemble_scalar,
    assemble_vector,
    block_mat_shell,
    block_snes_problem,
    mat_shell,
    p_multigrid,
    snes_problem,
    ts_problem,
)
from cufem.dolfinx.vectors import (
    cuda_vec_to_function,
    function_to_cuda_vec,
    sync_bcs_to_gpu,
    sync_device_to_function,
    sync_function_to_device,
)

__all__ = [
    "BCData",
    "CompiledScalar",
    "CompiledVector",
    "ExtractedFormData",
    "LinearProblem",
    "NonlinearProblem",
    "assemble_coarse_matrix",
    "assemble_scalar",
    "assemble_vector",
    "block_mat_shell",
    "block_snes_problem",
    "cuda_vec_to_function",
    "extract_bcs",
    "extract_exterior_facets",
    "extract_form_data",
    "extract_interior_facets",
    "function_to_cuda_vec",
    "mat_shell",
    "mesh_from_dolfinx",
    "p_multigrid",
    "pack_form_constants",
    "register_meshtags",
    "snes_problem",
    "sync_bcs_to_gpu",
    "sync_device_to_function",
    "sync_function_to_device",
    "ts_problem",
]
