"""Compile-time GPU kernel auto-tuner with spill filtering and persistent disk caching."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy.typing as npt
import ufl

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.frontend.ufl_analysis import FormMode, FormSpec, analyze_form
from cufem.cufc.ir.gpu_ir import KernelIR, lower_integral_to_ir
from cufem.cufc.ir.sum_factorization import plan_sum_factorization
from cufem.cufc.jit.introspection import DeviceInfo, get_device_info
from cufem.cufc.jit.nvrtc_backend import CompileOptions, _write_bytes_atomic, default_cache_dir
from cufem.cufc.optimize.strategy import ExecutionStrategy, _next_pow2_subwarp, select_launch_plan
from cufem.profiling.telemetry import ProfileReport, benchmark_operator
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator, compile_form


@dataclass(frozen=True, slots=True)
class TuneConfig:
    """Single tunable launch/register configuration candidate."""

    cells_per_block: int | None = None
    min_blocks_per_sm: int = 2
    max_regs_32bit: int = 64
    max_register_count: int | None = None
    strategy: str | None = None
    subwarp_size: int | None = None


@dataclass(frozen=True, slots=True)
class TuneTrial:
    """Outcome of compiling and benchmarking one ``TuneConfig`` candidate."""

    config: TuneConfig
    report: ProfileReport | None
    skipped_reason: str | None = None


@dataclass(slots=True)
class TuneResult:
    """Result of ``autotune_form()`` containing the winning operator and trial leaderboard."""

    best_operator: MatrixFreeOperator
    best_config: TuneConfig
    best_report: ProfileReport
    trials: tuple[TuneTrial, ...]
    from_cache: bool
    cache_key: str

    def summary(self) -> str:
        """Format a compact leaderboard of all benchmarked auto-tune trials."""
        rep = self.best_report
        lines = [
            f"Auto-tune '{self.best_operator.ir.name}' "
            f"(sm_{rep.arch}, {rep.scalar_type}, "
            f"cached={self.from_cache}):",
            f"  Winner: {self.best_config} -> {rep.gdofs_per_sec:.3f} GDOFs/s "
            f"({rep.median_us:.1f} us, "
            f"regs={rep.kernel_stats.num_regs}, "
            f"local={rep.kernel_stats.local_size_bytes}B)",
        ]
        for t in self.trials:
            if t.report is None:
                lines.append(f"    [skip] {t.config}: {t.skipped_reason}")
            else:
                ks = t.report.kernel_stats
                spill = " SPILL" if ks.has_register_spills else ""
                strat = t.config.strategy or "auto"
                sw = f" sw={t.config.subwarp_size}" if t.config.subwarp_size else ""
                lines.append(
                    f"    [ok]   {strat:<22s} K={t.report.cells_per_block:<3d}{sw} "
                    f"minB={t.config.min_blocks_per_sm} "
                    f"cap={str(t.config.max_register_count):<4s} | "
                    f"regs={ks.num_regs:<3d} local={ks.local_size_bytes:<4d}B{spill} "
                    f"occ={ks.theoretical_occupancy * 100.0:4.1f}% | "
                    f"{t.report.median_us:7.1f} us | {t.report.gdofs_per_sec:6.3f} GDOFs/s"
                )
        return "\n".join(lines)


def _compute_tune_key(
    irs: list[KernelIR],
    scalar_type: ScalarTypeName,
    arch: str,
) -> str:
    integral_sigs = [
        {
            "name": ir.name,
            "integral_type": ir.integral_type,
            "subdomain_id": ir.subdomain_id,
            "mode": ir.mode,
            "cell_type": ir.cell_type.name,
            "degree": 0 if ir.test_table is None else ir.test_table.degree,
            "block_size": 1 if ir.test_table is None else ir.test_table.block_size,
            "q_deg": ir.quadrature.degree,
            "q_rule": ir.quadrature.rule_name,
            "graph": [(int(n.op), n.args, n.value, repr(n.meta)) for n in ir.qpoint_graph.nodes],
            "roots": ir.output_roots,
        }
        for ir in irs
    ]
    payload = {
        "v": 2,
        "scalar_type": scalar_type,
        "arch": arch,
        "integrals": integral_sigs,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()


def _resolve_coeff_map(
    spec: FormSpec,
    mapping: Mapping[Any, Any] | None,
) -> dict[int, Any] | None:
    if not mapping:
        return None
    coeff_to_idx = {c: i for i, c in enumerate(spec.coefficients)}
    resolved: dict[int, Any] = {}
    for key, val in mapping.items():
        if isinstance(key, int):
            resolved[key] = val
        elif key in coeff_to_idx:
            resolved[coeff_to_idx[key]] = val
    return resolved


def _generate_candidate_configs(
    ir: KernelIR,
    dev_info: DeviceInfo,
    scalar_type: ScalarTypeName,
) -> list[TuneConfig]:
    """Build a pruned, architecture-aware multi-strategy search space for ``ir``."""
    scalar_bits = 32 if scalar_type == "float32" else 64
    plan = select_launch_plan(ir, scalar_bits=scalar_bits, device_info=dev_info)
    sf = plan_sum_factorization(ir)

    candidates: list[TuneConfig] = []
    n_q = ir.quadrature.num_points
    n_dofs = 1 if ir.test_table is None else ir.test_table.scalar_num_dofs

    if sf is not None:
        # 1. Sum-factorization candidates (BLOCK_3D_SUMFACT or BLOCK_2D_ZSWEEP_SUMFACT)
        sf_strat = (
            ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT.value
            if (sf.dim == 3 and sf.m1d > 3)
            else ExecutionStrategy.BLOCK_3D_SUMFACT.value
        )
        tpc = sf.threads_per_cell
        k_all = [k for k in (1, 2, 4, 8, 16, 32) if k * tpc <= 256 and k <= 64]
        if not k_all:
            k_all = [1]
        # Keep up to 4 well-spaced K values covering 32..256 threads/block
        k_choices = [k for k in k_all if k * tpc >= 32] or k_all[-2:]
        if len(k_choices) > 4:
            k_choices = k_choices[-4:]
        for k in k_choices:
            for min_b in (1, 2):
                candidates.append(
                    TuneConfig(
                        cells_per_block=k,
                        min_blocks_per_sm=min_b,
                        max_regs_32bit=64,
                        strategy=sf_strat,
                    )
                )
        mid_k = k_choices[len(k_choices) // 2]
        candidates.append(
            TuneConfig(
                cells_per_block=mid_k,
                min_blocks_per_sm=2,
                max_regs_32bit=64,
                max_register_count=64,
                strategy=sf_strat,
            )
        )

        # 2. On low-order tensor-product cells (max(n_q, n_dofs) <= 32), also race
        # direct 1-thread/cell and sub-warp cooperative strategies empirically!
        if max(n_q, n_dofs) <= 32:
            for block_sz in (128, 256):
                candidates.append(
                    TuneConfig(
                        cells_per_block=block_sz,
                        min_blocks_per_sm=2,
                        strategy=ExecutionStrategy.ONE_THREAD_PER_CELL.value,
                    )
                )
            sw = _next_pow2_subwarp(max(n_q, n_dofs))
            for total_t in (128, 256):
                k_sw = max(1, total_t // sw)
                if k_sw * sw <= 256:
                    candidates.append(
                        TuneConfig(
                            cells_per_block=k_sw,
                            min_blocks_per_sm=2,
                            strategy=ExecutionStrategy.WARP_PER_CELL.value,
                            subwarp_size=sw,
                        )
                    )
            # Also try a 128-reg capped sub-warp variant to catch the 128->136 reg occupancy cliff
            k_128 = max(1, 128 // sw)
            candidates.append(
                TuneConfig(
                    cells_per_block=k_128,
                    min_blocks_per_sm=2,
                    max_register_count=128,
                    strategy=ExecutionStrategy.WARP_PER_CELL.value,
                    subwarp_size=sw,
                )
            )
    elif plan.strategy in (
        ExecutionStrategy.ONE_THREAD_PER_CELL,
        ExecutionStrategy.WARP_PER_CELL,
    ):
        # Race 1-thread/cell vs. sub-warp cooperative execution empirically on simplices
        for block_sz in (64, 128, 256):
            candidates.append(
                TuneConfig(
                    cells_per_block=block_sz,
                    min_blocks_per_sm=2,
                    strategy=ExecutionStrategy.ONE_THREAD_PER_CELL.value,
                )
            )
        sw_default = plan.block_dim[0] if plan.strategy == ExecutionStrategy.WARP_PER_CELL else 8
        sw_sizes = {sw_default, _next_pow2_subwarp(max(n_q, n_dofs))}
        for sw in sorted(sw_sizes):
            for k in (max(1, 64 // sw), max(1, 128 // sw)):
                if k * sw <= 256:
                    candidates.append(
                        TuneConfig(
                            cells_per_block=k,
                            min_blocks_per_sm=2,
                            strategy=ExecutionStrategy.WARP_PER_CELL.value,
                            subwarp_size=sw,
                        )
                    )
    else:
        for min_b in (1, 2):
            candidates.append(
                TuneConfig(
                    cells_per_block=1,
                    min_blocks_per_sm=min_b,
                    strategy=plan.strategy.value,
                )
            )

    # Deduplicate preserving order
    return list(dict.fromkeys(candidates))


def autotune_form(
    form: ufl.Form,
    mesh: MeshGPU,
    *,
    mode: FormMode = "action",
    action_coefficient: ufl.Coefficient | None = None,
    scalar_type: ScalarTypeName | None = None,
    configs: list[TuneConfig] | None = None,
    warmup: int = 2,
    repeats: int = 10,
    reject_spills: bool = True,
    use_cache: bool = True,
    benchmark_on_cache_hit: bool = True,
    cache_dir: Path | None = None,
    comm: Any | None = None,
    coeff_arrays: Mapping[Any, npt.NDArray[Any]] | None = None,
    coeff_buffers: Mapping[Any, Any] | None = None,
    coeff_dofmaps: Mapping[Any, Any] | None = None,
    constants: npt.NDArray[Any] | list[float] | None = None,
    constants_buffer: Any | None = None,
    kernel_name: str | None = None,
) -> TuneResult:
    """Auto-tune CUDA launch & register parameters for ``form`` on ``mesh``.

    Evaluates candidate ``TuneConfig`` variants across eligible execution strategies,
    prioritizes zero-spill kernels (``local_size_bytes == 0``), selects the
    highest-throughput (lowest median GPU time) configuration, and persists the winner
    in ``<cache_dir>/autotune/``.
    """
    stype: ScalarTypeName = scalar_type if scalar_type is not None else mesh.scalar_type
    scalar_bits = 32 if stype == "float32" else 64
    dev_info = get_device_info(mesh.device_id)

    spec = analyze_form(form, mode=mode, action_coefficient=action_coefficient)
    irs = [
        lower_integral_to_ir(
            spec,
            integral_index=idx,
            name=kernel_name if idx == 0 else None,
            scalar_bytes=scalar_bits // 8,
        )
        for idx in range(len(spec.integrals))
    ]
    ir = irs[0]
    tune_key = _compute_tune_key(irs, stype, dev_info.arch)

    resolved_arrays = _resolve_coeff_map(spec, coeff_arrays)
    resolved_bufs = _resolve_coeff_map(spec, coeff_buffers)
    resolved_dms = _resolve_coeff_map(spec, coeff_dofmaps)

    root = cache_dir if cache_dir is not None else default_cache_dir()
    tune_file = root / "autotune" / f"sm_{dev_info.arch}" / f"{tune_key[:16]}.json"

    mpi_raw = comm.tompi4py() if (comm is not None and hasattr(comm, "tompi4py")) else comm
    mpi_comm = mpi_raw if (mpi_raw is not None and int(getattr(mpi_raw, "size", 1)) > 1) else None
    is_non_root_mpi = mpi_comm is not None and int(mpi_comm.rank) != 0
    if mpi_comm is not None and use_cache and is_non_root_mpi:
        err_msg = mpi_comm.bcast(None, root=0)
        if err_msg is not None:
            raise RuntimeError(f"Rank 0 autotune failed: {err_msg}")

    if use_cache and tune_file.is_file():
        if mpi_comm is not None and not is_non_root_mpi:
            mpi_comm.bcast(None, root=0)
        saved = json.loads(tune_file.read_text(encoding="utf-8"))
        best_cfg = TuneConfig(**saved["best_config"])
        copts = CompileOptions(
            max_register_count=best_cfg.max_register_count,
            cache_dir=root,
            use_cache=True,
        )
        best_op = compile_form(
            form,
            mode=mode,
            action_coefficient=action_coefficient,
            scalar_type=stype,
            device_id=mesh.device_id,
            max_regs_32bit=best_cfg.max_regs_32bit,
            cells_per_block=best_cfg.cells_per_block,
            min_blocks_per_sm=best_cfg.min_blocks_per_sm,
            strategy=(
                ExecutionStrategy(best_cfg.strategy) if best_cfg.strategy is not None else None
            ),
            subwarp_size=best_cfg.subwarp_size,
            compile_options=copts,
            warn_on_spills=False,
            kernel_name=kernel_name,
        )
        if benchmark_on_cache_hit:
            report = benchmark_operator(
                best_op,
                mesh,
                warmup=warmup,
                repeats=repeats,
                coeff_arrays=resolved_arrays,
                coeff_buffers=resolved_bufs,
                coeff_dofmaps=resolved_dms,
                constants=constants,
                constants_buffer=constants_buffer,
            )
        else:
            saved_us = float(saved.get("median_us", 0.0))
            saved_gdofs = float(saved.get("gdofs_per_sec", 0.0))
            report = ProfileReport(
                kernel_name=best_op.ir.name,
                arch=dev_info.arch,
                scalar_type=stype,
                num_cells=mesh.num_cells,
                total_dofs=mesh.total_dofs,
                repeats=0,
                block_dim=best_op.block_dim,
                cells_per_block=best_op.cells_per_block,
                min_us=saved_us,
                median_us=saved_us,
                p95_us=saved_us,
                max_us=saved_us,
                gdofs_per_sec=saved_gdofs,
                achieved_gflops=0.0,
                achieved_bandwidth_gbs=0.0,
                peak_bandwidth_gbs=dev_info.peak_memory_bandwidth_gbs,
                bandwidth_efficiency_pct=0.0,
                arithmetic_intensity=0.0,
                kernel_stats=best_op.compiled.stats,
            )
        return TuneResult(
            best_operator=best_op,
            best_config=best_cfg,
            best_report=report,
            trials=(TuneTrial(config=best_cfg, report=report),),
            from_cache=True,
            cache_key=tune_key,
        )

    search_space = (
        configs
        if configs is not None
        else _generate_candidate_configs(ir, dev_info, stype)
    )

    trials: list[TuneTrial] = []
    valid_runs: list[tuple[TuneConfig, MatrixFreeOperator, ProfileReport]] = []

    for cfg in search_space:
        copts = CompileOptions(
            max_register_count=cfg.max_register_count,
            cache_dir=root,
            use_cache=True,
        )
        try:
            op = compile_form(
                form,
                mode=mode,
                action_coefficient=action_coefficient,
                scalar_type=stype,
                device_id=mesh.device_id,
                max_regs_32bit=cfg.max_regs_32bit,
                cells_per_block=cfg.cells_per_block,
                min_blocks_per_sm=cfg.min_blocks_per_sm,
                strategy=ExecutionStrategy(cfg.strategy) if cfg.strategy is not None else None,
                subwarp_size=cfg.subwarp_size,
                compile_options=copts,
                warn_on_spills=False,
                kernel_name=kernel_name,
            )
            if any(
                sub.compiled.stats.shared_size_bytes > dev_info.max_shared_memory_per_block
                for sub in (op, *op.extra_operators)
            ):
                trials.append(TuneTrial(cfg, None, "exceeds shared memory per block"))
                continue
            rep = benchmark_operator(
                op,
                mesh,
                warmup=warmup,
                repeats=repeats,
                coeff_arrays=resolved_arrays,
                coeff_buffers=resolved_bufs,
                coeff_dofmaps=resolved_dms,
                constants=constants,
                constants_buffer=constants_buffer,
            )
        except Exception as exc:
            trials.append(TuneTrial(cfg, None, str(exc)))
            continue

        trials.append(TuneTrial(cfg, rep))
        valid_runs.append((cfg, op, rep))

    if not valid_runs:
        reasons = "; ".join(f"{t.config}: {t.skipped_reason}" for t in trials)
        raise RuntimeError(f"All auto-tune candidates failed for '{ir.name}': {reasons}")

    # Prefer zero-spill candidates if any exist and reject_spills=True
    pool = valid_runs
    if reject_spills:
        spill_free = [
            r
            for r in valid_runs
            if all(
                not sub.compiled.stats.has_register_spills
                for sub in (r[1], *r[1].extra_operators)
            )
        ]
        if spill_free:
            pool = spill_free

    best_cfg, best_op, best_rep = min(pool, key=lambda item: item[2].median_us)

    if use_cache:
        record = {
            "cache_key": tune_key,
            "arch": dev_info.arch,
            "scalar_type": stype,
            "best_config": asdict(best_cfg),
            "median_us": best_rep.median_us,
            "gdofs_per_sec": best_rep.gdofs_per_sec,
        }
        _write_bytes_atomic(tune_file, json.dumps(record, indent=2).encode("utf-8"))
        if mpi_comm is not None and not is_non_root_mpi:
            mpi_comm.bcast(None, root=0)

    return TuneResult(
        best_operator=best_op,
        best_config=best_cfg,
        best_report=best_rep,
        trials=tuple(trials),
        from_cache=False,
        cache_key=tune_key,
    )
