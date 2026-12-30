"""CUDA Graph capture and replay for low-overhead multi-kernel operator launches."""

from __future__ import annotations

from typing import Any

from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator


class CapturedOperatorGraph:
    """Capture a ``MatrixFreeOperator.apply_device`` launch sequence into a CUDA Graph.

    Eliminates per-kernel CPU/Python launch overhead when replaying multi-kernel operators
    (e.g., cell + facet integrals + BC identity) on fixed device buffers.
    """

    def __init__(
        self,
        op: MatrixFreeOperator,
        mesh: MeshGPU,
        d_x: Any | None,
        d_y: Any,
        *,
        coeff_buffers: dict[int, Any] | None = None,
        constants_buffer: Any | None = None,
        zero_output: bool = True,
        trial_mesh: MeshGPU | None = None,
        trial_bc_mask: Any | None = None,
        apply_bc_identity: bool = True,
        apply_bc_mask: bool = True,
    ) -> None:
        self.op = op
        self.mesh = mesh
        self._capture_stream = mesh.device.create_stream()

        # Pre-warm any lazy BC helpers and dofmap uploads BEFORE stream capture begins!
        op.apply_device(
            mesh,
            d_x,
            d_y,
            stream=self._capture_stream,
            coeff_buffers=coeff_buffers,
            constants_buffer=constants_buffer,
            zero_output=zero_output,
            trial_mesh=trial_mesh,
            trial_bc_mask=trial_bc_mask,
            apply_bc_identity=apply_bc_identity,
            apply_bc_mask=apply_bc_mask,
        )
        self._capture_stream.sync()

        self._builder = self._capture_stream.create_graph_builder()
        self._builder.begin_building()
        try:
            op.apply_device(
                mesh,
                d_x,
                d_y,
                stream=self._builder.stream,
                coeff_buffers=coeff_buffers,
                constants_buffer=constants_buffer,
                zero_output=zero_output,
                trial_mesh=trial_mesh,
                trial_bc_mask=trial_bc_mask,
                apply_bc_identity=apply_bc_identity,
                apply_bc_mask=apply_bc_mask,
            )
            self._graph = self._builder.end_building().complete()
        except Exception:
            self._builder.close()
            self._capture_stream.close()
            raise
        self._closed = False

    def launch(self, stream: Any | None = None) -> None:
        """Replay the captured CUDA Graph on ``stream`` (defaults to ``mesh.stream``)."""
        target = stream if stream is not None else self.mesh.stream
        self._graph.launch(target)

    def close(self) -> None:
        if self._closed:
            return
        self._graph.close()
        self._builder.close()
        self._capture_stream.close()
        self._closed = True

    def __enter__(self) -> CapturedOperatorGraph:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
