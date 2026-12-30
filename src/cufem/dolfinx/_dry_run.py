"""CPU-only pre-flight (dry_run) handles, device resolution, and cufc codegen orchestration."""

from __future__ import annotations

import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal, TypeGuard

import basix
import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.frontend.basix_tables import extract_basix_element
from cufem.cufc.frontend.ufl_analysis import FormMode, FormSpec
from cufem.cufc.jit.nvrtc_backend import CompileOptions
from cufem.cufc.pipeline import GeneratedKernel, generate_form_sources
from cufem.petsc.block_jacobi import _generate_block_jacobi_kernels, _invert_block_size
from cufem.petsc.config import (
    PMG,
    BlockJacobi,
    normalize_nullspace,
    normalize_pmg_coarse,
    normalize_smoother,
)
from cufem.petsc.pmultigrid import _extract_tp_transfer_1d, _generate_p_transfer_source
from cufem.runtime.mesh_gpu import MeshGPU

DeviceMode = Literal["cuda", "dry_run"]

_VALID_DEVICE_MODES = ("cuda", "dry_run")


def is_dry_run_mesh(obj: Any) -> TypeGuard[DryRunMesh]:
    """Return True if ``obj`` is a :class:`DryRunMesh`."""
    return isinstance(obj, DryRunMesh)


def is_dry_run_vec(obj: Any) -> TypeGuard[DryRunVec]:
    """Return True if ``obj`` is a :class:`DryRunVec`."""
    return isinstance(obj, DryRunVec)


def is_dry_run_buffer(obj: Any) -> TypeGuard[DryRunBuffer]:
    """Return True if ``obj`` is a :class:`DryRunBuffer`."""
    return isinstance(obj, DryRunBuffer)


def resolve_device_mode(
    device: DeviceMode | None = None,
    *,
    mesh_gpu: Any | None = None,
) -> DeviceMode:
    """Resolve execution mode from ``device=``, ``mesh_gpu=``, ``CUFEM_DEVICE``, or ``'cuda'``.

    Explicit opt-in only: invalid ``device`` or ``CUFEM_DEVICE`` values raise ``ValueError``
    immediately and never silently fall back to ``'dry_run'``.
    """
    explicit: DeviceMode | None = None
    if device is not None:
        if not isinstance(device, str):
            raise ValueError(f"Invalid device={device!r}; expected 'cuda', 'dry_run', or None.")
        norm = device.strip().lower()
        if norm not in _VALID_DEVICE_MODES:
            raise ValueError(f"Invalid device={device!r}; expected 'cuda', 'dry_run', or None.")
        explicit = "dry_run" if norm == "dry_run" else "cuda"

    if mesh_gpu is not None:
        mesh_is_dry = isinstance(mesh_gpu, DryRunMesh)
        if mesh_is_dry and explicit == "cuda":
            raise ValueError("Cannot pass a dry_run mesh (DryRunMesh) when device='cuda'.")
        if (not mesh_is_dry) and explicit == "dry_run":
            raise ValueError("Cannot pass a CUDA MeshGPU when device='dry_run'.")
        if explicit is None and mesh_is_dry:
            return "dry_run"

    if explicit is not None:
        return explicit

    env_val = os.environ.get("CUFEM_DEVICE")
    if env_val is not None and env_val.strip() != "":
        norm_env = env_val.strip().lower()
        if norm_env not in _VALID_DEVICE_MODES:
            raise ValueError(f"Invalid CUFEM_DEVICE={env_val!r}; expected 'cuda' or 'dry_run'.")
        return "dry_run" if norm_env == "dry_run" else "cuda"

    return "cuda"


def assert_cuda_mode(caller: str, device: DeviceMode | None = None) -> None:
    """Fail fast if a GPU-only low-level factory is called in ``dry_run`` mode."""
    mode = resolve_device_mode(device)
    if mode == "dry_run":
        raise RuntimeError(
            f"{caller}() returns a live PETSc/CUDA object and is not available in dry_run mode. "
            "Use LinearProblem, NonlinearProblem, TransientProblem, CompiledVector, "
            "or CompiledScalar for dry_run pre-flight checks."
        )


def _numpy_scalar_dtype(scalar_type: ScalarTypeName) -> np.dtype[Any]:
    return np.dtype(np.float32 if scalar_type == "float32" else np.float64)


class DryRunMesh:
    """Lightweight host-validated mesh stand-in returned in ``dry_run`` mode (zero CUDA)."""

    is_dry_run: bool = True

    def __init__(
        self,
        coords: npt.NDArray[Any],
        coord_dofmap: npt.NDArray[np.integer[Any]],
        test_dofmap: npt.NDArray[np.integer[Any]],
        *,
        num_dofs: int | None = None,
        num_owned_cells: int | None = None,
        num_owned_dofs: int | None = None,
        global_dof_indices: npt.NDArray[np.integer[Any]] | None = None,
        block_size: int = 1,
        bc_dofs: npt.NDArray[np.integer[Any]] | None = None,
        bc_values: npt.NDArray[Any] | None = None,
        scalar_type: ScalarTypeName = "float64",
        device_id: int = 0,
    ) -> None:
        self.device_id = int(device_id)
        self.scalar_type: ScalarTypeName = scalar_type
        self.dtype = _numpy_scalar_dtype(scalar_type)
        self.block_size = int(block_size)

        coords_arr = np.ascontiguousarray(coords, dtype=self.dtype)
        if coords_arr.ndim != 2:
            raise ValueError(
                f"coords must be 2D (num_vertices, gdim), got shape {coords_arr.shape}."
            )
        coord_dm = np.ascontiguousarray(coord_dofmap, dtype=np.int32)
        test_dm = np.ascontiguousarray(test_dofmap, dtype=np.int32)
        if coord_dm.ndim != 2 or test_dm.ndim != 2:
            raise ValueError("coord_dofmap and test_dofmap must be 2D (num_cells, ndofs_per_cell).")
        if coord_dm.shape[0] != test_dm.shape[0]:
            raise ValueError(
                f"Cell count mismatch: coord_dofmap has {coord_dm.shape[0]}, "
                f"test_dofmap has {test_dm.shape[0]}."
            )

        self.num_total_cells = int(test_dm.shape[0])
        if num_owned_cells is not None:
            owned_c = int(num_owned_cells)
            if owned_c < 0 or owned_c > self.num_total_cells:
                raise ValueError(
                    f"num_owned_cells={owned_c} out of range [0, {self.num_total_cells}]."
                )
            self.num_cells = owned_c
        else:
            self.num_cells = self.num_total_cells

        self.gdim = int(coords_arr.shape[1])
        self.num_scalar_dofs = (
            int(num_dofs)
            if num_dofs is not None
            else (int(test_dm.max()) + 1 if test_dm.size > 0 else 0)
        )
        self.total_dofs = self.num_scalar_dofs * self.block_size
        if num_owned_dofs is not None:
            owned_d = int(num_owned_dofs)
            if owned_d < 0 or owned_d > self.num_scalar_dofs:
                raise ValueError(
                    f"num_owned_dofs={owned_d} out of range [0, {self.num_scalar_dofs}]."
                )
            self.num_owned_scalar_dofs = owned_d
        else:
            self.num_owned_scalar_dofs = self.num_scalar_dofs
        self.num_owned_total_dofs = self.num_owned_scalar_dofs * self.block_size

        if global_dof_indices is not None:
            g_arr = np.ascontiguousarray(global_dof_indices, dtype=np.int64).ravel()
            if g_arr.size != self.num_scalar_dofs:
                raise ValueError(
                    f"global_dof_indices length {g_arr.size} must match "
                    f"num_scalar_dofs={self.num_scalar_dofs}."
                )
            self.global_dof_indices: npt.NDArray[np.int64] | None = g_arr
        else:
            self.global_dof_indices = None

        self.num_exterior_facets: int = 0
        self.num_interior_facets: int = 0
        self._cell_subdomains: dict[int, int] = {}
        self._exterior_facet_subdomains: dict[int, int] = {}
        self._interior_facet_subdomains: dict[int, int] = {}

        self._host_bc_dofs: npt.NDArray[np.int32] | None = None
        self.num_bc_dofs: int = 0
        self.num_owned_bc_dofs: int = 0
        self._closed = False
        self.set_bcs(bc_dofs, bc_values)

    @property
    def d_coords(self) -> Any:
        raise RuntimeError("DryRunMesh.d_coords is not available in dry_run mode (requires CUDA).")

    @property
    def d_bc_mask(self) -> Any:
        raise RuntimeError("DryRunMesh.d_bc_mask is not available in dry_run mode (requires CUDA).")

    @property
    def d_bc_values(self) -> Any:
        raise RuntimeError(
            "DryRunMesh.d_bc_values is not available in dry_run mode (requires CUDA)."
        )

    @property
    def device(self) -> Any:
        raise RuntimeError("DryRunMesh.device is not available in dry_run mode (requires CUDA).")

    @property
    def stream(self) -> Any:
        raise RuntimeError("DryRunMesh.stream is not available in dry_run mode (requires CUDA).")

    def set_bcs(
        self,
        bc_dofs: npt.NDArray[np.integer[Any]] | None,
        bc_values: npt.NDArray[Any] | None = None,
        *,
        stream: Any | None = None,
    ) -> None:
        del stream
        bc_idx: npt.NDArray[np.int32] | None = None
        if bc_dofs is not None:
            raw_idx = np.asarray(bc_dofs).ravel()
            if raw_idx.size > 0:
                if not np.issubdtype(raw_idx.dtype, np.integer):
                    raise ValueError(f"bc_dofs must have integer dtype, got {raw_idx.dtype}.")
                min_idx = int(raw_idx.min())
                max_idx = int(raw_idx.max())
                if min_idx < 0 or max_idx >= self.total_dofs:
                    raise ValueError(
                        f"bc_dofs indices must lie in [0, {self.total_dofs}), "
                        f"got range [{min_idx}, {max_idx}]."
                    )
                bc_idx = np.ascontiguousarray(raw_idx, dtype=np.int32)

        self._host_bc_dofs = bc_idx
        self.num_bc_dofs = int(bc_idx.size) if bc_idx is not None else 0
        if bc_idx is None:
            self.num_owned_bc_dofs = 0
        elif self.num_owned_total_dofs == self.total_dofs:
            self.num_owned_bc_dofs = self.num_bc_dofs
        else:
            self.num_owned_bc_dofs = int(np.count_nonzero(bc_idx < self.num_owned_total_dofs))

        if bc_values is not None and self.num_bc_dofs > 0:
            self.set_bc_values(bc_values)

    def set_bc_values(
        self,
        bc_values: npt.NDArray[Any],
        *,
        stream: Any | None = None,
    ) -> None:
        del stream
        if self._host_bc_dofs is None or self.num_bc_dofs == 0:
            return
        vals = np.ascontiguousarray(bc_values, dtype=self.dtype).ravel()
        if vals.size not in (self.num_bc_dofs, self.total_dofs):
            raise ValueError(
                f"bc_values length ({vals.size}) must match num_bc_dofs ({self.num_bc_dofs}) "
                f"or total_dofs ({self.total_dofs})."
            )

    def set_exterior_facets(self, facets: npt.NDArray[np.integer[Any]]) -> None:
        arr = np.asarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"exterior_facets must have shape (N, 2), got {arr.shape}.")
        self.num_exterior_facets = int(arr.shape[0])

    def set_interior_facets(self, facets: npt.NDArray[np.integer[Any]]) -> None:
        arr = np.asarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"interior_facets must have shape (N, 4), got {arr.shape}.")
        self.num_interior_facets = int(arr.shape[0])

    def set_cell_subdomain(self, tag: int, cells: npt.NDArray[np.integer[Any]]) -> None:
        arr = np.asarray(cells, dtype=np.int32).ravel()
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= self.num_cells):
            raise ValueError(f"Cell subdomain {tag} indices must lie in [0, {self.num_cells}).")
        self._cell_subdomains[int(tag)] = int(arr.size)

    def set_exterior_facet_subdomain(self, tag: int, facets: npt.NDArray[np.integer[Any]]) -> None:
        arr = np.asarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Exterior facet subdomain {tag} must have shape (N, 2).")
        self._exterior_facet_subdomains[int(tag)] = int(arr.shape[0])

    def set_interior_facet_subdomain(self, tag: int, facets: npt.NDArray[np.integer[Any]]) -> None:
        arr = np.asarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"Interior facet subdomain {tag} must have shape (N, 4).")
        self._interior_facet_subdomains[int(tag)] = int(arr.shape[0])

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> DryRunMesh:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


class DryRunBuffer:
    """Lightweight device-buffer stand-in validating byte sizes in ``dry_run`` mode."""

    is_dry_run: bool = True

    def __init__(self, size: int, dtype: Any = np.float64, *, label: str = "buffer") -> None:
        self.size: int = int(size)
        self.dtype: np.dtype[Any] = np.dtype(dtype)
        self.label: str = label
        self._closed = False

    def close(self) -> None:
        self._closed = True


class DryRunVec:
    """Lightweight PETSc ``VECCUDA`` stand-in for validating ``dry_run`` control flow."""

    is_dry_run: bool = True

    def __init__(
        self,
        local_size: int,
        *,
        block_size: int = 1,
        dtype: Any = np.float64,
        sub_vecs: Sequence[DryRunVec] | None = None,
    ) -> None:
        self.sub_vecs: tuple[DryRunVec, ...] | None = (
            tuple(sub_vecs) if sub_vecs is not None else None
        )
        if self.sub_vecs is not None:
            self.local_size: int = sum(v.local_size for v in self.sub_vecs)
        else:
            self.local_size = int(local_size)
        self.block_size: int = int(block_size)
        self.dtype: np.dtype[Any] = np.dtype(dtype)
        self._destroyed = False

    def getLocalSize(self) -> int:  # noqa: N802
        return self.local_size

    def getBlockSize(self) -> int:  # noqa: N802
        return self.block_size

    def getNestSubVecs(self) -> tuple[DryRunVec, ...]:  # noqa: N802
        if self.sub_vecs is None:
            raise TypeError("DryRunVec is not a nested vector.")
        return self.sub_vecs

    def duplicate(self) -> DryRunVec:
        if self.sub_vecs is not None:
            return DryRunVec(
                self.local_size,
                block_size=self.block_size,
                dtype=self.dtype,
                sub_vecs=[sv.duplicate() for sv in self.sub_vecs],
            )
        return DryRunVec(self.local_size, block_size=self.block_size, dtype=self.dtype)

    def copy(self, result: DryRunVec) -> None:
        if not isinstance(result, DryRunVec):
            raise TypeError(f"DryRunVec.copy() expects DryRunVec, got {type(result).__name__}.")
        if (self.sub_vecs is None) != (result.sub_vecs is None):
            raise ValueError("Cannot copy between nested and non-nested DryRunVec.")
        if self.sub_vecs is not None and result.sub_vecs is not None:
            if len(self.sub_vecs) != len(result.sub_vecs):
                raise ValueError(
                    f"Nested block count mismatch: {len(self.sub_vecs)} vs {len(result.sub_vecs)}."
                )
            for src_s, dst_s in zip(self.sub_vecs, result.sub_vecs, strict=True):
                src_s.copy(dst_s)
            return
        if self.local_size != result.local_size:
            raise ValueError(f"DryRunVec size mismatch: {self.local_size} vs {result.local_size}.")

    def zeroEntries(self) -> None:  # noqa: N802
        return None

    def set(self, value: float) -> None:
        del value

    def scale(self, alpha: float) -> None:
        del alpha

    def axpy(self, alpha: float, x: DryRunVec) -> None:
        del alpha
        if not isinstance(x, DryRunVec):
            raise TypeError(f"DryRunVec.axpy() expects DryRunVec, got {type(x).__name__}.")
        if self.local_size != x.local_size:
            raise ValueError(f"DryRunVec size mismatch: {self.local_size} vs {x.local_size}.")

    def min(self) -> tuple[int, float]:
        return 0, 0.0

    def max(self) -> tuple[int, float]:
        return 0, 0.0

    def getCUDAHandle(self, *args: Any, **kwargs: Any) -> Any:  # noqa: N802
        del args, kwargs
        raise RuntimeError("DryRunVec has no CUDA handle in dry_run mode (requires PETSc/CUDA).")

    def destroy(self) -> None:
        if self._destroyed:
            return
        self._destroyed = True
        if self.sub_vecs is not None:
            for sv in self.sub_vecs:
                sv.destroy()


@dataclass(frozen=True, slots=True)
class DryRunKernelSummary:
    """Static pre-flight metadata for one CUDA kernel generated in ``dry_run`` mode."""

    label: str
    name: str
    mode: str
    integral_type: str
    strategy: str
    dofmap_layout: str
    block_dim: tuple[int, int, int]
    cells_per_block: int
    shared_memory_bytes: int
    estimated_regs_32bit: int | None
    scalar_type: str


@dataclass(frozen=True, slots=True)
class DryRunReport:
    """Aggregated pre-flight validation report returned by ``prob.dry_run_report()``."""

    problem_type: str
    scalar_type: str
    kernels: dict[str, DryRunKernelSummary]
    sources: dict[str, str]

    def summary(self) -> str:
        """Return a concise multi-line table of validated kernels and launch plans."""
        lines = [
            f"DryRunReport({self.problem_type}, scalar={self.scalar_type}, "
            f"kernels={len(self.kernels)})"
        ]
        for label, ks in self.kernels.items():
            regs = f"{ks.estimated_regs_32bit}r" if ks.estimated_regs_32bit is not None else "n/a"
            lines.append(
                f"  - {label}: name={ks.name} mode={ks.mode} itg={ks.integral_type} "
                f"strategy={ks.strategy} layout={ks.dofmap_layout} "
                f"block={ks.block_dim} cpb={ks.cells_per_block} "
                f"smem={ks.shared_memory_bytes}B est_regs={regs}"
            )
        return "\n".join(lines)


def _record_generated_kernel(
    label: str,
    gk: GeneratedKernel,
    kernels: dict[str, DryRunKernelSummary],
    sources: dict[str, str],
) -> None:
    est_regs: int | None = None
    if gk.plan.scheduled_graph is not None:
        est_regs = int(gk.plan.scheduled_graph.estimated_regs_32bit)
    kernels[label] = DryRunKernelSummary(
        label=label,
        name=gk.name,
        mode=str(gk.mode),
        integral_type=gk.integral_type,
        strategy=gk.plan.strategy.value,
        dofmap_layout=gk.dofmap_layout.value,
        block_dim=gk.block_dim,
        cells_per_block=gk.cells_per_block,
        shared_memory_bytes=int(gk.plan.shared_memory_bytes),
        estimated_regs_32bit=est_regs,
        scalar_type=gk.scalar_type,
    )
    sources[label] = gk.source
    if gk.qdata_setup is not None:
        _record_generated_kernel(f"{label}_qdata_setup", gk.qdata_setup, kernels, sources)


def dry_run_compile_form(
    label_prefix: str,
    form: ufl.Form,
    *,
    mode: FormMode,
    scalar_type: ScalarTypeName,
    compile_options: CompileOptions | None = None,
    cache_jacobian_data: bool = False,
    action_coefficient: ufl.Coefficient | None = None,
) -> tuple[dict[str, DryRunKernelSummary], dict[str, str], FormSpec]:
    """Run ``generate_form_sources()`` with ``device_info=None`` and collect report entries."""
    gks = generate_form_sources(
        form,
        mode=mode,
        action_coefficient=action_coefficient,
        scalar_type=scalar_type,
        device_info=None,
        compile_options=compile_options,
        cache_jacobian_data=cache_jacobian_data,
    )
    kernels: dict[str, DryRunKernelSummary] = {}
    sources: dict[str, str] = {}
    for idx, gk in enumerate(gks):
        label = label_prefix if idx == 0 else f"{label_prefix}_extra_{idx - 1}"
        _record_generated_kernel(label, gk, kernels, sources)
    return kernels, sources, gks[0].form_spec


def dry_run_compile_block_jacobi(
    label_prefix: str,
    form: ufl.Form,
    block_size: int,
    *,
    scalar_type: ScalarTypeName,
    compile_options: CompileOptions | None = None,
) -> tuple[dict[str, DryRunKernelSummary], dict[str, str]]:
    """Validate ``block_diagonal`` form codegen and ``BlockJacobiPC`` inversion kernel."""
    kernels, sources, _ = dry_run_compile_form(
        f"{label_prefix}_block_diag",
        form,
        mode="block_diagonal",
        scalar_type=scalar_type,
        compile_options=compile_options,
    )
    inv_tpb = _invert_block_size(block_size, scalar_type)
    inv_src = _generate_block_jacobi_kernels(block_size, scalar_type)
    inv_label = f"{label_prefix}_block_jacobi_invert"
    itemsize = 4 if scalar_type == "float32" else 8
    smem_bytes = (2 * block_size * block_size * inv_tpb * itemsize) if block_size > 1 else 0
    kernels[inv_label] = DryRunKernelSummary(
        label=inv_label,
        name=f"cufc_invert_nodal_blocks_b{block_size}",
        mode="block_jacobi_invert",
        integral_type="dof",
        strategy="nodal_gauss_jordan",
        dofmap_layout="aos",
        block_dim=(inv_tpb, 1, 1),
        cells_per_block=inv_tpb,
        shared_memory_bytes=smem_bytes,
        estimated_regs_32bit=None,
        scalar_type=scalar_type,
    )
    sources[inv_label] = inv_src
    return kernels, sources


def dry_run_validate_pmg(
    label_prefix: str,
    a_fine: ufl.Form,
    V_fine: Any,
    fine_bcs: Sequence[Any] | None,
    pmg_cfg: PMG,
    *,
    scalar_type: ScalarTypeName,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    compile_options: CompileOptions | None = None,
    skip_fine_form: bool = False,
) -> tuple[dict[str, DryRunKernelSummary], dict[str, str]]:
    """Validate an auto-derived or explicit ``PMG`` hierarchy without PETSc or CUDA."""
    from cufem.dolfinx._pmg import (
        _resolve_pmg_degrees,
        build_rigid_body_modes,
        derive_coarse_form,
        derive_coarse_space,
        make_coarse_homogeneous_bcs,
        project_coarse_bc_dofs,
    )
    from cufem.dolfinx.forms import extract_form_data, mesh_for_extracted_forms

    np_dtype = _numpy_scalar_dtype(scalar_type)
    fine_bc_list = list(fine_bcs) if fine_bcs is not None else []
    kernels: dict[str, DryRunKernelSummary] = {}
    sources: dict[str, str] = {}

    if pmg_cfg.levels is not None:
        if len(pmg_cfg.levels) < 2:
            raise ValueError("PMG(levels=...) requires at least 2 (form, space) entries.")
        a_levels = [lvl_form for lvl_form, _ in pmg_cfg.levels]
        spaces = [lvl_space for _, lvl_space in pmg_cfg.levels]
        if pmg_cfg.bcs is not None:
            if len(pmg_cfg.bcs) != len(spaces):
                raise ValueError(
                    f"Expected {len(spaces)} per-level BC lists in PMG(bcs=...), "
                    f"got {len(pmg_cfg.bcs)}."
                )
            bcs_levels: list[list[Any]] = [list(b) if b is not None else [] for b in pmg_cfg.bcs]
        else:
            bcs_levels = []
            for V_c in spaces[:-1]:
                c_dofs = project_coarse_bc_dofs(V_fine, V_c, fine_bc_list)
                bcs_levels.append(make_coarse_homogeneous_bcs(V_c, c_dofs, dtype=np_dtype))
            bcs_levels.append(fine_bc_list)
    else:
        be_f, _, _ = extract_basix_element(V_fine.ufl_element())
        degrees = _resolve_pmg_degrees(int(be_f.degree), pmg_cfg.degrees)
        a_levels = []
        spaces = []
        bcs_levels = []
        for deg in degrees[:-1]:
            V_c = derive_coarse_space(V_fine, deg)
            a_c = derive_coarse_form(a_fine, V_c)
            c_dofs = project_coarse_bc_dofs(V_fine, V_c, fine_bc_list)
            bcs_c = make_coarse_homogeneous_bcs(V_c, c_dofs, dtype=np_dtype)
            a_levels.append(a_c)
            spaces.append(V_c)
            bcs_levels.append(bcs_c)
        a_levels.append(a_fine)
        spaces.append(V_fine)
        bcs_levels.append(fine_bc_list)

    sm = normalize_smoother(pmg_cfg.smoother)
    normalize_pmg_coarse(pmg_cfg.coarse)
    nns_cfg = normalize_nullspace(pmg_cfg.coarse_near_nullspace)
    if nns_cfg is not None and nns_cfg.mode == "rigid_body":
        build_rigid_body_modes(spaces[0], dtype=np_dtype)

    n_levels = len(a_levels)
    is_bj_smoother = isinstance(sm.pc, BlockJacobi) or (
        isinstance(sm.pc, str) and sm.pc.lower() == "block_jacobi"
    )
    needs_diag = (not is_bj_smoother) and (
        str(sm.pc).lower() not in ("none", "python") if isinstance(sm.pc, str) else True
    )

    for lvl, (a_l, V_l) in enumerate(zip(a_levels, spaces, strict=True)):
        bcs_l = bcs_levels[lvl]
        if lvl == n_levels - 1 and skip_fine_form:
            continue
        info_l = extract_form_data(
            a_l, V=V_l, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
        )
        with mesh_for_extracted_forms(
            V_l, info_l, bcs=bcs_l, scalar_type=scalar_type, device="dry_run"
        ):
            k_a, s_a, _ = dry_run_compile_form(
                f"{label_prefix}_level_{lvl}_action",
                a_l,
                mode="action",
                scalar_type=scalar_type,
                compile_options=compile_options,
            )
            kernels.update(k_a)
            sources.update(s_a)
            if lvl > 0:
                if is_bj_smoother:
                    k_bj, s_bj = dry_run_compile_block_jacobi(
                        f"{label_prefix}_level_{lvl}",
                        a_l,
                        int(V_l.dofmap.bs),
                        scalar_type=scalar_type,
                        compile_options=compile_options,
                    )
                    kernels.update(k_bj)
                    sources.update(s_bj)
                elif needs_diag:
                    k_d, s_d, _ = dry_run_compile_form(
                        f"{label_prefix}_level_{lvl}_diag",
                        a_l,
                        mode="diagonal",
                        scalar_type=scalar_type,
                        compile_options=compile_options,
                    )
                    kernels.update(k_d)
                    sources.update(s_d)

    for lvl in range(n_levels - 1):
        V_c, V_f = spaces[lvl], spaces[lvl + 1]
        be_c, _, _ = extract_basix_element(V_c.ufl_element())
        be_f, _, _ = extract_basix_element(V_f.ufl_element())
        interp = np.asarray(basix.compute_interpolation_operator(be_c, be_f), dtype=np.float64)
        tp_data = _extract_tp_transfer_1d(be_c, be_f, interp)
        tag = f"dryrun_{lvl}_{lvl + 1}"
        src, block_threads, cpb = _generate_p_transfer_source(
            interp,
            int(V_f.dofmap.bs),
            scalar_type,
            tag,
            tp_data=tp_data,
        )
        t_label = f"{label_prefix}_transfer_{lvl}_{lvl + 1}"
        kernels[t_label] = DryRunKernelSummary(
            label=t_label,
            name=f"cufc_p_prolong_{tag}",
            mode="p_transfer",
            integral_type="cell",
            strategy="tp_sumfact_transfer" if tp_data is not None else "dense_transfer",
            dofmap_layout="soa",
            block_dim=(block_threads, 1, 1),
            cells_per_block=cpb,
            shared_memory_bytes=0,
            estimated_regs_32bit=None,
            scalar_type=scalar_type,
        )
        sources[t_label] = src

    return kernels, sources


def dry_run_validate_host_coeff(
    value: Any,
    expected_nbytes: int,
    dtype: np.dtype[Any],
    *,
    label: str = "coefficient",
) -> None:
    """Validate coefficient size/type against ``expected_nbytes`` without CUDA copies."""
    if isinstance(value, DryRunVec):
        actual = value.local_size * value.dtype.itemsize
        if actual != expected_nbytes:
            raise ValueError(
                f"{label} DryRunVec size ({actual} bytes) does not match "
                f"target buffer ({expected_nbytes} bytes)."
            )
        return
    if isinstance(value, DryRunBuffer):
        if value.size != expected_nbytes:
            raise ValueError(
                f"{label} DryRunBuffer size ({value.size} bytes) does not match "
                f"target buffer ({expected_nbytes} bytes)."
            )
        return
    if hasattr(value, "x") and hasattr(value.x, "array"):
        arr = np.ascontiguousarray(value.x.array, dtype=dtype)
    else:
        arr = np.ascontiguousarray(value, dtype=dtype)
    if arr.nbytes != expected_nbytes:
        raise ValueError(
            f"{label} array size ({arr.nbytes} bytes) does not match "
            f"target buffer ({expected_nbytes} bytes)."
        )


def validate_mesh_type(mesh_gpu: Any, *, mode: DeviceMode) -> MeshGPU | DryRunMesh:
    """Verify ``mesh_gpu`` matches the resolved device mode."""
    if mode == "dry_run" and not isinstance(mesh_gpu, DryRunMesh):
        raise ValueError("Expected DryRunMesh in dry_run mode.")
    if mode == "cuda" and isinstance(mesh_gpu, DryRunMesh):
        raise ValueError("Cannot use DryRunMesh in cuda mode.")
    return mesh_gpu  # type: ignore[no-any-return]
