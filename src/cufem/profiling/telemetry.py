"""Built-in CUDA-event benchmarking, roofline telemetry, and JSON reporting."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import numpy.typing as npt

from cufem.cufc.jit.introspection import KernelStats, _import_cuda_core, get_device_info
from cufem.cufc.jit.nvrtc_backend import to_device
from cufem.profiling.nvtx import nvtx_range
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator


@dataclass(frozen=True, slots=True)
class ProfileReport:
    """Comprehensive GPU performance and resource report for a compiled operator."""

    kernel_name: str
    arch: str
    scalar_type: str
    num_cells: int
    total_dofs: int
    repeats: int
    block_dim: tuple[int, int, int]
    cells_per_block: int
    min_us: float
    median_us: float
    p95_us: float
    max_us: float
    gdofs_per_sec: float
    achieved_gflops: float
    achieved_bandwidth_gbs: float
    peak_bandwidth_gbs: float
    bandwidth_efficiency_pct: float
    arithmetic_intensity: float
    kernel_stats: KernelStats

    def to_dict(self) -> dict[str, Any]:
        """Serialize this report into a JSON-compatible dictionary."""
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        """Serialize this report to formatted JSON for CI performance tracking."""
        return json.dumps(self.to_dict(), indent=indent)

    def summary(self) -> str:
        """Format a readable multi-line performance & resource summary."""
        ks = self.kernel_stats
        spill_tag = " [SPILL!]" if ks.has_register_spills else ""
        return (
            f"{self.kernel_name} ({self.scalar_type}, sm_{self.arch}, "
            f"cells={self.num_cells}, dofs={self.total_dofs})\n"
            f"  Time (us):  min={self.min_us:.1f}  median={self.median_us:.1f}  "
            f"p95={self.p95_us:.1f}  max={self.max_us:.1f}  (n={self.repeats})\n"
            f"  Throughput: {self.gdofs_per_sec:.3f} GDOFs/s | "
            f"{self.achieved_gflops:.1f} GFLOP/s | "
            f"{self.achieved_bandwidth_gbs:.1f} GB/s "
            f"({self.bandwidth_efficiency_pct:.1f}% of {self.peak_bandwidth_gbs:.1f} GB/s peak, "
            f"AI={self.arithmetic_intensity:.2f} FLOPs/B)\n"
            f"  Resources:  block={self.block_dim} (K={self.cells_per_block}) | "
            f"regs={ks.num_regs}, local={ks.local_size_bytes}B{spill_tag}, "
            f"smem={ks.shared_size_bytes}B, "
            f"occ={ks.theoretical_occupancy * 100.0:.1f}% ({ks.max_active_blocks_per_sm} blks/SM)"
        )


def benchmark_operator(
    op: MatrixFreeOperator,
    mesh: MeshGPU,
    *,
    warmup: int = 3,
    repeats: int = 20,
    coeff_arrays: dict[int, npt.NDArray[Any]] | None = None,
    coeff_buffers: dict[int, Any] | None = None,
    coeff_dofmaps: dict[int, Any] | None = None,
    constants: npt.NDArray[Any] | list[float] | None = None,
    constants_buffer: Any | None = None,
    zero_output: bool = True,
) -> ProfileReport:
    """Measure GPU kernel runtime, GDOFs/s, GFLOP/s, and bandwidth using CUDA events.

    Uses deferred synchronization (recording all start/stop ``cuda.core.Event`` pairs on the
    stream before a single sync) so host launch latency does not distort device timings.
    """
    if repeats <= 0:
        raise ValueError(f"repeats must be >= 1, got {repeats}.")

    cc = _import_cuda_core()
    dev = mesh.device
    stream = mesh.stream
    dev_info = get_device_info(mesh.device_id)

    owned: list[Any] = []
    events: list[tuple[Any, Any]] = []
    try:
        d_x = None
        if op.ir.mode == "action":
            x_host = np.ones(mesh.total_dofs, dtype=op.dtype)
            d_x = to_device(x_host, device=dev, stream=stream)
            owned.append(d_x)

        if op.ir.mode == "scalar":
            y_len = 1
        elif op.ir.mode == "block_diagonal":
            assert op.ir.test_table is not None
            y_len = mesh.total_dofs * op.ir.test_table.block_size
        else:
            y_len = mesh.total_dofs
        d_y = dev.allocate(y_len * op.dtype.itemsize, stream=stream)
        owned.append(d_y)

        c_bufs: dict[int, Any] = dict(coeff_buffers) if coeff_buffers else {}
        if coeff_arrays:
            for idx, arr in coeff_arrays.items():
                if idx not in c_bufs:
                    cb = to_device(np.asarray(arr, dtype=op.dtype), device=dev, stream=stream)
                    c_bufs[idx] = cb
                    owned.append(cb)

        # Auto-fill any remaining non-action coefficients across all integrals with ones
        for sub in (op, *op.extra_operators):
            for ce in sub.ir.coeff_evals:
                if not ce.is_action_coeff and ce.coeff_index not in c_bufs:
                    n_vals = max(mesh.total_dofs, mesh.num_cells * ce.num_components)
                    cb = to_device(np.ones(n_vals, dtype=op.dtype), device=dev, stream=stream)
                    c_bufs[ce.coeff_index] = cb
                    owned.append(cb)

        const_buf = constants_buffer
        n_consts = max(
            len(op.form_spec.constants),
            max((sub.ir.num_constants for sub in (op, *op.extra_operators)), default=0),
        )
        if const_buf is None and n_consts > 0:
            c_arr = (
                np.asarray(constants, dtype=op.dtype)
                if constants is not None
                else np.ones(n_consts, dtype=op.dtype)
            )
            const_buf = to_device(c_arr, device=dev, stream=stream)
            owned.append(const_buf)

        # Warm-up launches (stabilize GPU clocks and caches)
        for _ in range(warmup):
            op.apply_device(
                mesh,
                d_x,
                d_y,
                stream=stream,
                coeff_buffers=c_bufs,
                coeff_dofmaps=coeff_dofmaps,
                constants_buffer=const_buf,
                zero_output=zero_output,
            )
        stream.sync()

        ev_opts = cc.EventOptions(timing_enabled=True)
        with nvtx_range(f"cufc.benchmark:{op.ir.name}"):
            for _ in range(repeats):
                e_start = stream.record(options=ev_opts)
                op.apply_device(
                    mesh,
                    d_x,
                    d_y,
                    stream=stream,
                    coeff_buffers=c_bufs,
                    coeff_dofmaps=coeff_dofmaps,
                    constants_buffer=const_buf,
                    zero_output=zero_output,
                )
                e_end = stream.record(options=ev_opts)
                events.append((e_start, e_end))
        stream.sync()

        times_us = np.array([(e1 - e0) * 1000.0 for e0, e1 in events], dtype=np.float64)
        min_us = float(np.min(times_us))
        median_us = float(np.median(times_us))
        p95_us = float(np.percentile(times_us, 95))
        max_us = float(np.max(times_us))

        median_s = max(median_us * 1e-6, 1e-12)
        gdofs_per_sec = mesh.total_dofs / (median_s * 1e9)
        total_flops = 0
        total_bytes = 0
        for sub in (op, *op.extra_operators):
            n_ent = sum(n for n, _ in sub._resolve_entity_batches(mesh))
            total_flops += n_ent * sub.ir.flops_per_cell
            total_bytes += n_ent * sub.ir.min_bytes_per_cell
        achieved_gflops = total_flops / (median_s * 1e9)
        achieved_bw = total_bytes / (median_s * 1e9)
        peak_bw = dev_info.peak_memory_bandwidth_gbs
        bw_eff = (100.0 * achieved_bw / peak_bw) if peak_bw > 0.0 else 0.0

        return ProfileReport(
            kernel_name=op.ir.name,
            arch=dev_info.arch,
            scalar_type=op.scalar_type,
            num_cells=mesh.num_cells,
            total_dofs=mesh.total_dofs,
            repeats=repeats,
            block_dim=op.block_dim,
            cells_per_block=op.cells_per_block,
            min_us=min_us,
            median_us=median_us,
            p95_us=p95_us,
            max_us=max_us,
            gdofs_per_sec=gdofs_per_sec,
            achieved_gflops=achieved_gflops,
            achieved_bandwidth_gbs=achieved_bw,
            peak_bandwidth_gbs=peak_bw,
            bandwidth_efficiency_pct=bw_eff,
            arithmetic_intensity=op.ir.arithmetic_intensity,
            kernel_stats=op.compiled.stats,
        )
    finally:
        for e0, e1 in events:
            e0.close()
            e1.close()
        for buf in owned:
            buf.close()
