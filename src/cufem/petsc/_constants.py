"""Shared per-operator GPU constant buffer table for PETSc nonlinear/TS solvers."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import to_device
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator


def _const_flat_size(c_obj: ufl.Constant) -> int:
    return math.prod(int(s) for s in c_obj.ufl_shape)


class _ConstantTable:
    """Maps UFL ``Constant`` objects to per-operator persistent GPU constant buffers.

    Handles scalar, vector, and tensor user constants, an optional ``time_constant``
    (updated automatically on each PETSc ``TS`` stage), and the internal shift constant
    ``a`` in ``dF/du + a * dF/du_dot`` without fragile positional index assumptions across
    differentiated forms.
    """

    def __init__(self, mesh: MeshGPU, stream: Any) -> None:
        self._mesh = mesh
        self._stream = stream
        self._dtype = mesh.dtype
        self._cc = _import_cuda_core()
        self._values: dict[ufl.Constant, npt.NDArray[Any]] = {}
        # Each entry: (op_constants_tuple, host_arr, host_buf, gpu_buf)
        self._entries: dict[
            int, tuple[tuple[ufl.Constant, ...], npt.NDArray[Any], Any, Any]
        ] = {}
        # Reverse index: ufl.Constant -> list of (entry_key, offset, size)
        self._slots: dict[ufl.Constant, list[tuple[int, int, int]]] = {}

    def _normalize_value(self, const_obj: ufl.Constant, value: Any) -> npt.NDArray[Any]:
        arr = np.array(value, dtype=self._dtype, copy=True).ravel()
        expected = _const_flat_size(const_obj)
        if arr.size != expected:
            raise ValueError(
                f"Constant {const_obj!r} with shape {const_obj.ufl_shape} expects "
                f"{expected} scalar value(s), got {arr.size}."
            )
        return arr

    def set_initial(self, const_obj: ufl.Constant, value: Any) -> None:
        self._values[const_obj] = self._normalize_value(const_obj, value)

    def register_operator(self, op: MatrixFreeOperator) -> Any | None:
        """Allocate and populate a persistent GPU constants buffer for ``op`` (if needed)."""
        op_consts = op.form_spec.constants
        if not op_consts:
            return None
        key = id(op)
        if key in self._entries:
            return self._entries[key][3]

        total_size = sum(_const_flat_size(c) for c in op_consts)
        host = np.empty(total_size, dtype=self._dtype)
        offset = 0
        slot_specs: list[tuple[ufl.Constant, int, int]] = []
        for c_obj in op_consts:
            if c_obj not in self._values:
                raise ValueError(
                    f"Missing initial value for UFL Constant {c_obj!r} required by compiled form."
                )
            sz = _const_flat_size(c_obj)
            host[offset : offset + sz] = self._values[c_obj]
            slot_specs.append((c_obj, offset, sz))
            offset += sz

        hbuf = self._cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
        gbuf = to_device(host, device=self._mesh.device, stream=self._stream)
        self._entries[key] = (op_consts, host, hbuf, gbuf)
        for c_obj, off, sz in slot_specs:
            self._slots.setdefault(c_obj, []).append((key, off, sz))
        return gbuf

    def set_value(self, const_obj: ufl.Constant, value: Any, *, sync: bool = False) -> bool:
        """Update one UFL ``Constant`` across all registered GPU buffers if it changed."""
        arr = self._normalize_value(const_obj, value)
        prev = self._values.get(const_obj)
        if prev is not None and np.array_equal(prev, arr):
            return False
        self._values[const_obj] = arr
        targets = self._slots.get(const_obj)
        if not targets:
            return True
        for key, off, sz in targets:
            _, host, hbuf, gbuf = self._entries[key]
            host[off : off + sz] = arr
            gbuf.copy_from(hbuf, stream=self._stream)
        if sync:
            self._stream.sync()
        return True

    def update_many(self, updates: Mapping[ufl.Constant, Any], *, sync: bool = True) -> bool:
        """Batch-update multiple constants and push each dirty operator buffer once."""
        dirty_keys: set[int] = set()
        changed = False
        for c_obj, val in updates.items():
            arr = self._normalize_value(c_obj, val)
            prev = self._values.get(c_obj)
            if prev is not None and np.array_equal(prev, arr):
                continue
            self._values[c_obj] = arr
            changed = True
            for key, off, sz in self._slots.get(c_obj, ()):
                self._entries[key][1][off : off + sz] = arr
                dirty_keys.add(key)
        for key in dirty_keys:
            _, _, hbuf, gbuf = self._entries[key]
            gbuf.copy_from(hbuf, stream=self._stream)
        if sync and dirty_keys:
            self._stream.sync()
        return changed

    def destroy(self) -> None:
        for _, _, _, gbuf in self._entries.values():
            gbuf.close()
        self._entries.clear()
        self._slots.clear()
