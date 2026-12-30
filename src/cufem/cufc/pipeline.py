"""Pure-Python UFL -> IR -> LaunchPlan -> CUDA C++ source generation pipeline (no NVRTC)."""

from __future__ import annotations

from dataclasses import dataclass, replace

import ufl

from cufem.cufc.codegen.cuda_emitter import ScalarTypeName
from cufem.cufc.codegen.kernel_facets import generate_facet_cuda_source
from cufem.cufc.codegen.kernel_simplex import generate_simplex_cuda_source
from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source
from cufem.cufc.frontend.ufl_analysis import FormMode, FormSpec, SubdomainId, analyze_form
from cufem.cufc.ir.gpu_ir import KernelIR, QDataLayout, lower_integral_to_ir
from cufem.cufc.ir.qdata_split import split_jacobian_qdata, with_qdata_layout
from cufem.cufc.ir.sum_factorization import SumFactPlan, plan_sum_factorization
from cufem.cufc.jit.introspection import DeviceInfo
from cufem.cufc.jit.nvrtc_backend import CompileOptions
from cufem.cufc.optimize.strategy import (
    DofmapLayout,
    ExecutionStrategy,
    LaunchPlan,
    select_launch_plan,
)


@dataclass(frozen=True, slots=True)
class GeneratedKernel:
    """Pure-Python generated CUDA C++ kernel artifact produced prior to NVRTC compilation."""

    name: str
    mode: FormMode
    integral_type: str
    subdomain_id: SubdomainId
    scalar_type: ScalarTypeName
    form_spec: FormSpec
    ir: KernelIR
    plan: LaunchPlan
    block_dim: tuple[int, int, int]
    cells_per_block: int
    dofmap_layout: DofmapLayout
    source: str
    sum_factorization: SumFactPlan | None = None
    qdata_setup: GeneratedKernel | None = None
    num_qdata_slots: int = 0
    qdata_layout: QDataLayout | None = None


def _generate_ir_source(
    spec: FormSpec,
    ir: KernelIR,
    *,
    scalar_type: ScalarTypeName,
    device_info: DeviceInfo | None,
    max_regs_32bit: int,
    cells_per_block: int | None,
    min_blocks_per_sm: int | None,
    strategy: ExecutionStrategy | None,
    subwarp_size: int | None,
    plan_override: LaunchPlan | None = None,
) -> GeneratedKernel:
    scalar_bits = 32 if scalar_type == "float32" else 64
    plan = (
        plan_override
        if plan_override is not None
        else select_launch_plan(
            ir,
            scalar_bits=scalar_bits,
            device_info=device_info,
            max_regs_32bit=max_regs_32bit,
            strategy_override=strategy,
            subwarp_size_override=subwarp_size,
        )
    )
    sf_plan: SumFactPlan | None = None
    if ir.integral_type in ("exterior_facet", "interior_facet"):
        source, actual_block, actual_cpb, actual_layout = generate_facet_cuda_source(
            ir,
            plan,
            scalar_type=scalar_type,
        )
    else:
        if plan.strategy in (
            ExecutionStrategy.BLOCK_3D_SUMFACT,
            ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
        ):
            sf_plan = plan_sum_factorization(ir)
            if sf_plan is None:
                raise ValueError(
                    f"Strategy {plan.strategy.value!r} requires a tensor-product element "
                    f"compatible with sum-factorization (cell={ir.cell_type.name})."
                )
            source, actual_block, actual_cpb, actual_layout = generate_tensor_cuda_source(
                ir,
                sf_plan,
                plan,
                scalar_type=scalar_type,
                cells_per_block_override=cells_per_block,
                min_blocks_per_sm_override=min_blocks_per_sm,
            )
        else:
            source, actual_block, actual_cpb, actual_layout = generate_simplex_cuda_source(
                ir,
                plan,
                scalar_type=scalar_type,
                cells_per_block_override=cells_per_block,
                min_blocks_per_sm_override=min_blocks_per_sm,
            )
    return GeneratedKernel(
        name=ir.name,
        mode=ir.mode,
        integral_type=ir.integral_type,
        subdomain_id=ir.subdomain_id,
        scalar_type=scalar_type,
        form_spec=spec,
        ir=ir,
        plan=plan,
        block_dim=actual_block,
        cells_per_block=actual_cpb,
        dofmap_layout=actual_layout,
        source=source,
        sum_factorization=sf_plan,
        num_qdata_slots=ir.num_qdata_slots,
        qdata_layout=ir.qdata_layout if ir.num_qdata_slots > 0 else None,
    )


def _generate_single_integral_source(
    spec: FormSpec,
    integral_index: int,
    *,
    scalar_type: ScalarTypeName,
    device_info: DeviceInfo | None,
    max_regs_32bit: int,
    cells_per_block: int | None,
    min_blocks_per_sm: int | None,
    strategy: ExecutionStrategy | None,
    subwarp_size: int | None,
    kernel_name: str | None,
    cache_jacobian_data: bool = False,
    use_active_cells: bool = False,
) -> GeneratedKernel:
    scalar_bits = 32 if scalar_type == "float32" else 64
    ir = lower_integral_to_ir(
        spec,
        integral_index=integral_index,
        name=kernel_name,
        scalar_bytes=scalar_bits // 8,
    )
    if use_active_cells and ir.integral_type == "cell" and ir.subdomain_id == "everywhere":
        ir = replace(ir, name=f"{ir.name}_sub", use_active_cells=True)
    if cache_jacobian_data and ir.mode == "action" and ir.integral_type == "cell":
        split = split_jacobian_qdata(ir)
        if split is not None:
            action_plan = select_launch_plan(
                split.action_ir,
                scalar_bits=scalar_bits,
                device_info=device_info,
                max_regs_32bit=max_regs_32bit,
                strategy_override=strategy,
                subwarp_size_override=subwarp_size,
            )
            qd_layout = (
                QDataLayout.CELL_SOA
                if action_plan.strategy == ExecutionStrategy.ONE_THREAD_PER_CELL
                else QDataLayout.QPOINT_SOA
            )
            split = with_qdata_layout(split, qd_layout)
            setup_gk = _generate_ir_source(
                spec,
                split.setup_ir,
                scalar_type=scalar_type,
                device_info=device_info,
                max_regs_32bit=max_regs_32bit,
                cells_per_block=None,
                min_blocks_per_sm=None,
                strategy=None,
                subwarp_size=None,
            )
            action_gk = _generate_ir_source(
                spec,
                split.action_ir,
                scalar_type=scalar_type,
                device_info=device_info,
                max_regs_32bit=max_regs_32bit,
                cells_per_block=cells_per_block,
                min_blocks_per_sm=min_blocks_per_sm,
                strategy=strategy,
                subwarp_size=subwarp_size,
                plan_override=action_plan,
            )
            return replace(action_gk, qdata_setup=setup_gk)

    return _generate_ir_source(
        spec,
        ir,
        scalar_type=scalar_type,
        device_info=device_info,
        max_regs_32bit=max_regs_32bit,
        cells_per_block=cells_per_block,
        min_blocks_per_sm=min_blocks_per_sm,
        strategy=strategy,
        subwarp_size=subwarp_size,
    )


def generate_form_sources(
    form: ufl.Form,
    *,
    mode: FormMode = "action",
    action_coefficient: ufl.Coefficient | None = None,
    scalar_type: ScalarTypeName = "float64",
    device_info: DeviceInfo | None = None,
    max_regs_32bit: int | None = None,
    cells_per_block: int | None = None,
    min_blocks_per_sm: int | None = None,
    strategy: ExecutionStrategy | None = None,
    subwarp_size: int | None = None,
    compile_options: CompileOptions | None = None,
    kernel_name: str | None = None,
    cache_jacobian_data: bool = False,
    use_active_cells: bool = False,
) -> tuple[GeneratedKernel, ...]:
    """Run the full pure-Python ``cufc`` pipeline up to CUDA C++ source generation (no NVRTC).

    When ``device_info`` is ``None``, hardware-independent default SM limits are used so this
    function runs cleanly on CPU-only machines with no ``cuda-core`` package or NVIDIA GPU.
    """
    opts = compile_options or CompileOptions()
    effective_max_regs = opts.max_regs_32bit if max_regs_32bit is None else max_regs_32bit
    spec = analyze_form(form, mode=mode, action_coefficient=action_coefficient)
    return tuple(
        _generate_single_integral_source(
            spec,
            idx,
            scalar_type=scalar_type,
            device_info=device_info,
            max_regs_32bit=effective_max_regs,
            cells_per_block=cells_per_block,
            min_blocks_per_sm=min_blocks_per_sm,
            strategy=strategy,
            subwarp_size=subwarp_size,
            kernel_name=kernel_name if idx == 0 else None,
            cache_jacobian_data=cache_jacobian_data,
            use_active_cells=use_active_cells,
        )
        for idx in range(len(spec.integrals))
    )
