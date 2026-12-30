"""GPU-resident mesh geometry, layout-matched DOF maps, and Dirichlet BC masks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.codegen.kernel_simplex import generate_bc_identity_source
from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import compile_cuda_kernel, to_device
from cufem.cufc.optimize.strategy import DofmapLayout


def _numpy_scalar_dtype(scalar_type: ScalarTypeName) -> np.dtype[Any]:
    return np.dtype(np.float32 if scalar_type == "float32" else np.float64)


class MeshGPU:
    """Device-resident mesh and DOF-map container for matrix-free CUDA kernels.

    Stores vertex coordinates, coordinate connectivity, test/coefficient DOF maps (lazily
    formatted in either AoS or SoA to guarantee coalesced GPU loads), and an optional
    per-DOF Dirichlet boundary-condition mask.
    """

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
        stream: Any | None = None,
    ) -> None:
        cc = _import_cuda_core()
        self.device_id = device_id
        self.device: Any = cc.Device(device_id)
        self.device.set_current()
        if stream is not None:
            self.stream: Any = stream
            self._owns_stream = False
        else:
            self.stream = self.device.create_stream()
            self._owns_stream = True

        self.scalar_type: ScalarTypeName = scalar_type
        self.dtype = _numpy_scalar_dtype(scalar_type)
        self.block_size = block_size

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

        self._host_coord_dofmap = coord_dm
        self._host_test_dofmap = test_dm
        self._host_coeff_dofmaps: dict[int, npt.NDArray[np.int32]] = {}

        self.d_coords: Any = to_device(coords_arr, device=self.device, stream=self.stream)
        self._d_coord_dofmaps: dict[DofmapLayout, Any] = {}
        self._d_test_dofmaps: dict[DofmapLayout, Any] = {}
        self._d_coeff_dofmaps: dict[tuple[int, DofmapLayout], Any] = {}

        # Optional exterior (ds) and interior (dS) facet entity lists on GPU
        self._host_coords = coords_arr
        self._host_exterior_facets: npt.NDArray[np.int32] | None = None
        self._host_interior_facets: npt.NDArray[np.int32] | None = None
        self.num_exterior_facets: int = 0
        self.num_interior_facets: int = 0
        self.d_exterior_facets: Any | None = None
        self.d_interior_facets: Any | None = None
        self._d_interior_qmaps: dict[int, Any] = {}

        # Optional subdomain-tagged cell, exterior facet, and interior facet entity lists
        self._cell_subdomains: dict[int, tuple[int, Any | None]] = {}
        self._exterior_facet_subdomains: dict[int, tuple[int, Any | None]] = {}
        self._interior_facet_subdomains: dict[
            int, tuple[int, Any | None, npt.NDArray[np.int32]]
        ] = {}
        self._d_interior_subdomain_qmaps: dict[tuple[int, int], Any] = {}
        self._overlap_split: (
            tuple[
                int,
                Any | None,
                int,
                Any | None,
                npt.NDArray[np.int32],
                npt.NDArray[np.int32],
            ]
            | None
        ) = None
        self._d_all_cells: Any | None = None

        self._host_bc_dofs: npt.NDArray[np.int32] | None = None
        self.num_bc_dofs: int = 0
        self.num_owned_bc_dofs: int = 0
        self.d_bc_indices: Any | None = None
        self.d_owned_bc_indices: Any | None = None
        self.d_bc_mask: Any | None = None
        self.d_bc_values: Any | None = None
        self._d_bc_compact: Any | None = None
        self._bc_scatter_kernel: Any | None = None
        self._bc_apply_kernel: Any | None = None
        self.set_bcs(bc_dofs, bc_values, stream=self.stream)
        self.stream.sync()
        self._closed = False

    def set_bcs(
        self,
        bc_dofs: npt.NDArray[np.integer[Any]] | None,
        bc_values: npt.NDArray[Any] | None = None,
        *,
        stream: Any | None = None,
    ) -> None:
        """Replace Dirichlet BC DOF indices and optional values on GPU."""
        active_stream = stream if stream is not None else self.stream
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

        if self.d_owned_bc_indices is not None and self.d_owned_bc_indices is not self.d_bc_indices:
            self.d_owned_bc_indices.close()
        if self.d_bc_indices is not None:
            self.d_bc_indices.close()
        if self.d_bc_mask is not None:
            self.d_bc_mask.close()
        if self.d_bc_values is not None:
            self.d_bc_values.close()
        if self._d_bc_compact is not None:
            self._d_bc_compact.close()

        self._host_bc_dofs = None
        self.num_bc_dofs = 0
        self.num_owned_bc_dofs = 0
        self.d_bc_indices = None
        self.d_owned_bc_indices = None
        self.d_bc_mask = None
        self.d_bc_values = None
        self._d_bc_compact = None

        if bc_idx is not None:
            self._host_bc_dofs = bc_idx
            self.num_bc_dofs = int(bc_idx.size)
            self.d_bc_indices = to_device(bc_idx, device=self.device, stream=active_stream)
            if self.num_owned_total_dofs == self.total_dofs:
                self.num_owned_bc_dofs = self.num_bc_dofs
                self.d_owned_bc_indices = self.d_bc_indices
            else:
                owned_idx = bc_idx[bc_idx < self.num_owned_total_dofs]
                self.num_owned_bc_dofs = int(owned_idx.size)
                self.d_owned_bc_indices = (
                    to_device(owned_idx, device=self.device, stream=active_stream)
                    if owned_idx.size > 0
                    else None
                )
            mask = np.zeros(self.total_dofs, dtype=np.uint8)
            mask[bc_idx.astype(np.int64)] = 1
            self.d_bc_mask = to_device(mask, device=self.device, stream=active_stream)

        if bc_values is not None and self.num_bc_dofs > 0:
            self.set_bc_values(bc_values, stream=active_stream)
        if stream is None:
            active_stream.sync()

    def register_coeff_dofmap(
        self,
        coeff_index: int,
        dofmap: npt.NDArray[np.integer[Any]],
    ) -> None:
        """Register a custom DOF map for a coefficient living on a different function space."""
        dm = np.ascontiguousarray(dofmap, dtype=np.int32)
        if dm.ndim != 2 or dm.shape[0] not in (self.num_cells, self.num_total_cells):
            raise ValueError(
                f"Coefficient {coeff_index} dofmap must have {self.num_cells} or "
                f"{self.num_total_cells} rows, got shape {dm.shape}."
            )
        self._host_coeff_dofmaps[coeff_index] = dm
        for layout in (DofmapLayout.AOS, DofmapLayout.SOA):
            buf = self._d_coeff_dofmaps.pop((coeff_index, layout), None)
            if buf is not None:
                buf.close()

    def _upload_dofmap(self, dm_aos: npt.NDArray[np.int32], layout: DofmapLayout) -> Any:
        # SOA is used strictly by cell kernels iterating 0..num_cells-1; AOS holds all rows
        # (owned + optional ghost cells) so dS interior-facet kernels can index ghost cells.
        arr = (
            dm_aos
            if layout == DofmapLayout.AOS
            else np.ascontiguousarray(dm_aos[: self.num_cells].T)
        )
        buf = to_device(arr, device=self.device, stream=self.stream)
        self.stream.sync()
        return buf

    def upload_dofmap_pair(
        self,
        dofmap: npt.NDArray[np.integer[Any]],
        *,
        stream: Any | None = None,
    ) -> dict[DofmapLayout, Any]:
        """Upload a 2D cell dofmap as AoS (all rows) and SoA (owned cells only)."""
        active_stream = stream if stream is not None else self.stream
        dm_aos = np.ascontiguousarray(dofmap, dtype=np.int32)
        if dm_aos.ndim != 2 or dm_aos.shape[0] not in (self.num_cells, self.num_total_cells):
            raise ValueError(
                f"Dofmap must be 2D with {self.num_cells} or {self.num_total_cells} rows, "
                f"got shape {dm_aos.shape}."
            )
        dm_soa = np.ascontiguousarray(dm_aos[: self.num_cells].T)
        b_aos = to_device(dm_aos, device=self.device, stream=active_stream)
        b_soa = to_device(dm_soa, device=self.device, stream=active_stream)
        return {DofmapLayout.AOS: b_aos, DofmapLayout.SOA: b_soa}

    def get_coord_dofmap(self, layout: DofmapLayout) -> Any:
        """Return device buffer for ``coord_dofmap`` in the requested ``DofmapLayout``."""
        if layout not in self._d_coord_dofmaps:
            self._d_coord_dofmaps[layout] = self._upload_dofmap(self._host_coord_dofmap, layout)
        return self._d_coord_dofmaps[layout]

    def get_test_dofmap(self, layout: DofmapLayout) -> Any:
        """Return device buffer for ``test_dofmap`` in the requested ``DofmapLayout``."""
        if layout not in self._d_test_dofmaps:
            self._d_test_dofmaps[layout] = self._upload_dofmap(self._host_test_dofmap, layout)
        return self._d_test_dofmaps[layout]

    def get_coeff_dofmap(self, coeff_index: int, layout: DofmapLayout) -> Any:
        """Return device buffer for coefficient ``coeff_index`` (defaults to ``test_dofmap``)."""
        if coeff_index not in self._host_coeff_dofmaps:
            return self.get_test_dofmap(layout)
        key = (coeff_index, layout)
        if key not in self._d_coeff_dofmaps:
            self._d_coeff_dofmaps[key] = self._upload_dofmap(
                self._host_coeff_dofmaps[coeff_index], layout
            )
        return self._d_coeff_dofmaps[key]

    def set_exterior_facets(self, facets: npt.NDArray[np.integer[Any]]) -> None:
        """Upload exterior facet entities of shape ``(num_facets, 2)`` = ``(cell, local_facet)``."""
        arr = np.ascontiguousarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(f"Exterior facets must have shape (N, 2), got {arr.shape}.")
        if self.d_exterior_facets is not None:
            self.d_exterior_facets.close()
        self._host_exterior_facets = arr
        self.num_exterior_facets = int(arr.shape[0])
        self.d_exterior_facets = (
            to_device(arr, device=self.device, stream=self.stream)
            if self.num_exterior_facets > 0
            else None
        )
        self.stream.sync()

    def set_interior_facets(self, facets: npt.NDArray[np.integer[Any]]) -> None:
        """Upload interior facet entities of shape ``(N, 4)`` = ``(cell_p, lf_p, cell_m, lf_m)``."""
        arr = np.ascontiguousarray(facets, dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(f"Interior facets must have shape (N, 4), got {arr.shape}.")
        if self.d_interior_facets is not None:
            self.d_interior_facets.close()
        for qbuf in self._d_interior_qmaps.values():
            qbuf.close()
        self._d_interior_qmaps.clear()
        self._host_interior_facets = arr
        self.num_interior_facets = int(arr.shape[0])
        self.d_interior_facets = (
            to_device(arr, device=self.device, stream=self.stream)
            if self.num_interior_facets > 0
            else None
        )
        self.stream.sync()

    def _get_bc_value_kernel(self, kind: str) -> Any:
        src = generate_bc_identity_source(self.scalar_type)
        if kind == "scatter":
            if self._bc_scatter_kernel is None:
                self._bc_scatter_kernel = compile_cuda_kernel(
                    src,
                    "cufc_scatter_bc_values",
                    device_id=self.device_id,
                    block_size=256,
                    warn_on_spills=False,
                )
            return self._bc_scatter_kernel
        if self._bc_apply_kernel is None:
            self._bc_apply_kernel = compile_cuda_kernel(
                src,
                "cufc_apply_bc_values",
                device_id=self.device_id,
                block_size=256,
                warn_on_spills=False,
            )
        return self._bc_apply_kernel

    def set_bc_values(
        self,
        values: npt.NDArray[Any],
        *,
        stream: Any | None = None,
    ) -> None:
        """Upload Dirichlet BC values to GPU (compact ``(num_bc_dofs,)`` or full length)."""
        if self.d_bc_mask is None or self.d_bc_indices is None or self.num_bc_dofs == 0:
            raise ValueError("Cannot set bc_values on a MeshGPU without bc_dofs.")
        arr = np.ascontiguousarray(values, dtype=self.dtype).ravel()
        active_stream = stream if stream is not None else self.stream
        cc = _import_cuda_core()

        if self.d_bc_values is None:
            self.d_bc_values = self.device.allocate(
                self.total_dofs * self.dtype.itemsize, stream=active_stream
            )
            self.d_bc_values.fill(0, stream=active_stream)

        if arr.size == self.total_dofs:
            hbuf = cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
            self.d_bc_values.copy_from(hbuf, stream=active_stream)
        elif arr.size == self.num_bc_dofs:
            if self._d_bc_compact is None:
                self._d_bc_compact = self.device.allocate(
                    self.num_bc_dofs * self.dtype.itemsize, stream=active_stream
                )
            hbuf = cc.Buffer.from_handle(arr.ctypes.data, arr.nbytes, owner=arr)
            self._d_bc_compact.copy_from(hbuf, stream=active_stream)
            ker = self._get_bc_value_kernel("scatter")
            grid = (self.num_bc_dofs + 255) // 256
            ker.launch(
                active_stream,
                grid,
                256,
                np.int32(self.num_bc_dofs),
                self.d_bc_indices,
                self._d_bc_compact,
                self.d_bc_values,
            )
        else:
            raise ValueError(
                f"bc_values length {arr.size} must match either num_bc_dofs={self.num_bc_dofs} "
                f"or total_dofs={self.total_dofs}."
            )
        if stream is None:
            active_stream.sync()

    def set_bc_values_device(
        self,
        d_values: Any,
        *,
        compact: bool = False,
        stream: Any | None = None,
    ) -> None:
        """Update ``d_bc_values`` directly on GPU (zero host synchronization)."""
        if self.d_bc_mask is None or self.d_bc_indices is None or self.num_bc_dofs == 0:
            raise ValueError("Cannot set bc_values on a MeshGPU without bc_dofs.")
        active_stream = stream if stream is not None else self.stream
        if self.d_bc_values is None:
            self.d_bc_values = self.device.allocate(
                self.total_dofs * self.dtype.itemsize, stream=active_stream
            )
            self.d_bc_values.fill(0, stream=active_stream)

        if compact:
            ker = self._get_bc_value_kernel("scatter")
            grid = (self.num_bc_dofs + 255) // 256
            ker.launch(
                active_stream,
                grid,
                256,
                np.int32(self.num_bc_dofs),
                self.d_bc_indices,
                d_values,
                self.d_bc_values,
            )
        else:
            self.d_bc_values.copy_from(d_values, stream=active_stream)

    def apply_bc_values(
        self,
        d_u: Any,
        *,
        d_values: Any | None = None,
        owned_only: bool = False,
        stream: Any | None = None,
    ) -> None:
        """Set ``d_u[bc] = vals[bc]`` in-place on GPU using ``O(num_bc_dofs)`` threads."""
        n_bc = self.num_owned_bc_dofs if owned_only else self.num_bc_dofs
        indices = self.d_owned_bc_indices if owned_only else self.d_bc_indices
        if indices is None or n_bc == 0:
            return
        vals = d_values if d_values is not None else self.d_bc_values
        if vals is None:
            raise ValueError("No bc_values available; call set_bc_values() or pass d_values.")
        active_stream = stream if stream is not None else self.stream
        ker = self._get_bc_value_kernel("apply")
        grid = (n_bc + 255) // 256
        ker.launch(
            active_stream,
            grid,
            256,
            np.int32(n_bc),
            indices,
            vals,
            d_u,
        )

    def set_cell_subdomain(self, tag: int, cells: npt.NDArray[np.integer[Any]]) -> None:
        """Register cell indices (1D ``int32``) for subdomain integral ``dx(tag)``."""
        arr = np.ascontiguousarray(cells, dtype=np.int32).ravel()
        if arr.size > 0 and (int(arr.min()) < 0 or int(arr.max()) >= self.num_cells):
            raise ValueError(
                f"Cell subdomain {tag} has out-of-range indices for num_cells={self.num_cells}."
            )
        prev = self._cell_subdomains.pop(int(tag), None)
        if prev is not None and prev[1] is not None:
            prev[1].close()
        buf = to_device(arr, device=self.device, stream=self.stream) if arr.size > 0 else None
        self._cell_subdomains[int(tag)] = (int(arr.size), buf)
        self.stream.sync()

    def set_cell_subdomains(self, subdomains: Mapping[int, npt.NDArray[np.integer[Any]]]) -> None:
        """Register multiple tagged cell subdomains at once."""
        for tag, cells in subdomains.items():
            self.set_cell_subdomain(int(tag), cells)

    def get_cell_subdomain(self, tag: int) -> tuple[int, Any | None]:
        """Return ``(num_cells, d_cell_indices)`` for cell subdomain ``tag``."""
        key = int(tag)
        if key not in self._cell_subdomains:
            raise ValueError(
                f"Cell subdomain tag {key} is not registered on MeshGPU. "
                f"Call mesh.set_cell_subdomain({key}, cells)."
            )
        return self._cell_subdomains[key]

    def set_exterior_facet_subdomain(self, tag: int, facets: npt.NDArray[np.integer[Any]]) -> None:
        """Register exterior facets of shape ``(N, 2)`` ``(cell, local_facet)`` for ``ds(tag)``."""
        arr = np.ascontiguousarray(facets, dtype=np.int32)
        if arr.size == 0:
            arr = np.empty((0, 2), dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 2:
            raise ValueError(
                f"Exterior facet subdomain {tag} must have shape (N, 2), got {arr.shape}."
            )
        prev = self._exterior_facet_subdomains.pop(int(tag), None)
        if prev is not None and prev[1] is not None:
            prev[1].close()
        n_ent = int(arr.shape[0])
        buf = to_device(arr, device=self.device, stream=self.stream) if n_ent > 0 else None
        self._exterior_facet_subdomains[int(tag)] = (n_ent, buf)
        self.stream.sync()

    def set_exterior_facet_subdomains(
        self, subdomains: Mapping[int, npt.NDArray[np.integer[Any]]]
    ) -> None:
        """Register multiple tagged exterior facet subdomains at once."""
        for tag, facets in subdomains.items():
            self.set_exterior_facet_subdomain(int(tag), facets)

    def get_exterior_facet_subdomain(self, tag: int) -> tuple[int, Any | None]:
        """Return ``(num_facets, d_facets)`` for exterior facet subdomain ``tag``."""
        key = int(tag)
        if key not in self._exterior_facet_subdomains:
            raise ValueError(
                f"Exterior facet subdomain tag {key} is not registered on MeshGPU. "
                f"Call mesh.set_exterior_facet_subdomain({key}, facets)."
            )
        return self._exterior_facet_subdomains[key]

    def set_interior_facet_subdomain(self, tag: int, facets: npt.NDArray[np.integer[Any]]) -> None:
        """Register interior facets of shape ``(N, 4)`` for ``dS(tag)``."""
        arr = np.ascontiguousarray(facets, dtype=np.int32)
        if arr.size == 0:
            arr = np.empty((0, 4), dtype=np.int32)
        if arr.ndim != 2 or arr.shape[1] != 4:
            raise ValueError(
                f"Interior facet subdomain {tag} must have shape (N, 4), got {arr.shape}."
            )
        key = int(tag)
        prev = self._interior_facet_subdomains.pop(key, None)
        if prev is not None and prev[1] is not None:
            prev[1].close()
        stale_qkeys = [qk for qk in self._d_interior_subdomain_qmaps if qk[0] == key]
        for qk in stale_qkeys:
            self._d_interior_subdomain_qmaps.pop(qk).close()
        n_ent = int(arr.shape[0])
        buf = to_device(arr, device=self.device, stream=self.stream) if n_ent > 0 else None
        self._interior_facet_subdomains[key] = (n_ent, buf, arr)
        self.stream.sync()

    def set_interior_facet_subdomains(
        self, subdomains: Mapping[int, npt.NDArray[np.integer[Any]]]
    ) -> None:
        """Register multiple tagged interior facet subdomains at once."""
        for tag, facets in subdomains.items():
            self.set_interior_facet_subdomain(int(tag), facets)

    def get_interior_facet_subdomain(self, tag: int) -> tuple[int, Any | None]:
        """Return ``(num_facets, d_facets)`` for interior facet subdomain ``tag``."""
        key = int(tag)
        if key not in self._interior_facet_subdomains:
            raise ValueError(
                f"Interior facet subdomain tag {key} is not registered on MeshGPU. "
                f"Call mesh.set_interior_facet_subdomain({key}, facets)."
            )
        n_ent, buf, _ = self._interior_facet_subdomains[key]
        return n_ent, buf

    def _compute_interior_qmap(
        self, facets_arr: npt.NDArray[np.int32], facet_coord_table: Any
    ) -> Any:
        n_qf = int(facet_coord_table.values.shape[1])
        phi = facet_coord_table.values  # (n_facets, n_qf, n_coord)
        n_facets = int(facets_arr.shape[0])
        qmap = np.empty((n_facets, n_qf), dtype=np.int32)
        coords64 = np.asarray(self._host_coords, dtype=np.float64)
        for fid in range(n_facets):
            cp, lfp, cm, lfm = facets_arr[fid]
            xp = phi[lfp] @ coords64[self._host_coord_dofmap[cp]]  # (n_qf, gdim)
            xm = phi[lfm] @ coords64[self._host_coord_dofmap[cm]]  # (n_qf, gdim)
            dists = np.linalg.norm(xp[:, None, :] - xm[None, :, :], axis=-1)
            qmap[fid] = np.argmin(dists, axis=1).astype(np.int32)
        buf = to_device(qmap, device=self.device, stream=self.stream)
        self.stream.sync()
        return buf

    def get_interior_facet_qmap(self, facet_coord_table: Any, *, tag: int | None = None) -> Any:
        """Return (and cache) GPU ``q_map_minus`` aligning '-' qpoints to '+' physical points."""
        n_qf = int(facet_coord_table.values.shape[1])
        if tag is not None:
            tkey = int(tag)
            qkey = (tkey, n_qf)
            if qkey in self._d_interior_subdomain_qmaps:
                return self._d_interior_subdomain_qmaps[qkey]
            if tkey not in self._interior_facet_subdomains:
                raise ValueError(
                    f"Interior facet subdomain tag {tkey} is not registered on MeshGPU; "
                    f"call set_interior_facet_subdomain({tkey}, facets)."
                )
            n_ent, _, facets_arr = self._interior_facet_subdomains[tkey]
            if n_ent == 0:
                raise ValueError(f"Interior facet subdomain tag {tkey} is empty.")
            buf = self._compute_interior_qmap(facets_arr, facet_coord_table)
            self._d_interior_subdomain_qmaps[qkey] = buf
            return buf

        if n_qf in self._d_interior_qmaps:
            return self._d_interior_qmaps[n_qf]
        if self._host_interior_facets is None or self.num_interior_facets == 0:
            raise ValueError(
                "No interior facets registered on MeshGPU; call set_interior_facets()."
            )
        buf = self._compute_interior_qmap(self._host_interior_facets, facet_coord_table)
        self._d_interior_qmaps[n_qf] = buf
        return buf

    def bind_stream(self, stream: Any) -> None:
        """Bind this ``MeshGPU`` to an external stream (e.g., PETSc's active CUDA stream)."""
        if stream is self.stream:
            return
        self.stream.sync()
        if self._owns_stream:
            self.stream.close()
        self.stream = stream
        self._owns_stream = False

    def get_all_cell_ids(self) -> Any | None:
        """Return lazy cached GPU buffer ``[0, 1, ..., num_cells - 1]`` (``int32``)."""
        if self.num_cells == 0:
            return None
        if self._d_all_cells is None:
            all_ids = np.arange(self.num_cells, dtype=np.int32)
            self._d_all_cells = to_device(all_ids, device=self.device, stream=self.stream)
        return self._d_all_cells

    def get_interior_boundary_split(
        self,
    ) -> tuple[
        int,
        Any | None,
        int,
        Any | None,
        npt.NDArray[np.int32],
        npt.NDArray[np.int32],
    ]:
        """Split owned cells into interior (zero ghost DOFs) and boundary (≥1 ghost DOF).

        Returns ``(n_int, d_int_cells, n_bnd, d_bnd_cells, bnd_sc_dofs, bnd_owned_sc_dofs)``
        and caches both host index arrays and GPU cell-list buffers until ``close()``.
        """
        if self._overlap_split is not None:
            return self._overlap_split
        dm = self._host_test_dofmap[: self.num_cells]
        if dm.shape[0] == 0:
            empty_i32 = np.empty(0, dtype=np.int32)
            self._overlap_split = (0, None, 0, None, empty_i32, empty_i32)
            return self._overlap_split
        is_bnd = np.any(dm >= self.num_owned_scalar_dofs, axis=1)
        int_cells = np.flatnonzero(~is_bnd).astype(np.int32)
        bnd_cells = np.flatnonzero(is_bnd).astype(np.int32)
        n_int = int(int_cells.size)
        n_bnd = int(bnd_cells.size)
        if n_bnd > 0:
            bnd_sc_dofs = np.unique(dm[bnd_cells].ravel()).astype(np.int32)
            bnd_owned_sc_dofs = bnd_sc_dofs[bnd_sc_dofs < self.num_owned_scalar_dofs]
            d_bnd = to_device(bnd_cells, device=self.device, stream=self.stream)
        else:
            bnd_sc_dofs = np.empty(0, dtype=np.int32)
            bnd_owned_sc_dofs = bnd_sc_dofs
            d_bnd = None
        d_int = to_device(int_cells, device=self.device, stream=self.stream) if n_int > 0 else None
        self._overlap_split = (n_int, d_int, n_bnd, d_bnd, bnd_sc_dofs, bnd_owned_sc_dofs)
        return self._overlap_split

    def close(self) -> None:
        """Idempotently release all device buffers owned by this ``MeshGPU``."""
        if self._closed:
            return
        self._closed = True
        self.d_coords.close()
        if self.d_owned_bc_indices is not None and self.d_owned_bc_indices is not self.d_bc_indices:
            self.d_owned_bc_indices.close()
        if self.d_bc_indices is not None:
            self.d_bc_indices.close()
        if self.d_bc_mask is not None:
            self.d_bc_mask.close()
        if self.d_bc_values is not None:
            self.d_bc_values.close()
        if self._d_bc_compact is not None:
            self._d_bc_compact.close()
        self.d_owned_bc_indices = None
        self.d_bc_indices = None
        self.d_bc_mask = None
        self.d_bc_values = None
        self._d_bc_compact = None
        if self.d_exterior_facets is not None:
            self.d_exterior_facets.close()
            self.d_exterior_facets = None
        if self.d_interior_facets is not None:
            self.d_interior_facets.close()
            self.d_interior_facets = None
        for qbuf in self._d_interior_qmaps.values():
            qbuf.close()
        self._d_interior_qmaps.clear()
        for _, buf in self._cell_subdomains.values():
            if buf is not None:
                buf.close()
        self._cell_subdomains.clear()
        for _, buf in self._exterior_facet_subdomains.values():
            if buf is not None:
                buf.close()
        self._exterior_facet_subdomains.clear()
        for _, buf, _ in self._interior_facet_subdomains.values():
            if buf is not None:
                buf.close()
        self._interior_facet_subdomains.clear()
        for qbuf in self._d_interior_subdomain_qmaps.values():
            qbuf.close()
        self._d_interior_subdomain_qmaps.clear()
        for buf in self._d_coord_dofmaps.values():
            buf.close()
        self._d_coord_dofmaps.clear()
        for buf in self._d_test_dofmaps.values():
            buf.close()
        self._d_test_dofmaps.clear()
        if self._overlap_split is not None:
            _, d_int, _, d_bnd, _, _ = self._overlap_split
            if d_int is not None:
                d_int.close()
            if d_bnd is not None:
                d_bnd.close()
            self._overlap_split = None
        if self._d_all_cells is not None:
            self._d_all_cells.close()
            self._d_all_cells = None
        for buf in self._d_coeff_dofmaps.values():
            buf.close()
        self._d_coeff_dofmaps.clear()
        if self._owns_stream:
            self.stream.close()

    def __enter__(self) -> MeshGPU:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
