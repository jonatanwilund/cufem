"""High-level GPU-resident matrix-free assembly and PETSc solver builders for DOLFINx."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import KernelStats, _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, to_device
from cufem.dolfinx._dry_run import (
    DeviceMode,
    DryRunBuffer,
    DryRunKernelSummary,
    DryRunMesh,
    DryRunReport,
    DryRunVec,
    assert_cuda_mode,
    dry_run_compile_block_jacobi,
    dry_run_compile_form,
    dry_run_validate_pmg,
    resolve_device_mode,
)
from cufem.dolfinx._pmg import (
    _near_nullspace_to_cuda_vecs,
    assemble_coarse_matrix,
    build_pmg_for_space,
    build_rigid_body_modes,
)
from cufem.dolfinx.evaluators import (
    CompiledScalar,
    CompiledVector,
    _validate_dry_run_coeff_value,
)
from cufem.dolfinx.forms import (
    ExtractedFormData,
    extract_form_data,
    merge_mesh_requirements,
    mesh_for_extracted_forms,
    pack_form_constants,
)
from cufem.dolfinx.mesh import extract_bcs, mesh_from_dolfinx
from cufem.dolfinx.vectors import (
    cuda_vec_to_function,
    function_to_cuda_vec,
)
from cufem.petsc._halo import ForwardScatter, HaloExchange
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.block_snes import BlockSNESProblem
from cufem.petsc.config import (
    _UNSET,
    PMG,
    BlockJacobi,
    FieldSplit,
    Krylov,
    Newton,
    NullspaceSpec,
    PCConfig,
    TimeMethod,
    apply_petsc_options_dict,
    clear_petsc_options_keys,
    normalize_newton,
    normalize_nullspace,
    normalize_smoother,
    normalize_time_method,
    resolve_krylov_and_pc,
    resolve_newton,
    validate_solver_pc_compatibility,
)
from cufem.petsc.matshell import MatShell
from cufem.petsc.pmultigrid import PMultigrid
from cufem.petsc.result import SolveResult
from cufem.petsc.snes import SNESProblem
from cufem.petsc.ts import TSProblem
from cufem.petsc.vec_interop import (
    _import_petsc,
    collect_operator_kernel_stats,
    comm_size,
    copy_value_to_device_buffer,
    get_petsc_stream,
    is_petsc_cuda_vec,
    mpi_compile_guard,
    orthonormalize_cuda_vecs,
    petsc_scalar_type,
    petsc_vec_buffer,
    validate_cuda_vec,
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator, compile_form

__all__ = [
    "LinearProblem",
    "NonlinearProblem",
    "TransientProblem",
    "assemble_coarse_matrix",
    "assemble_scalar",
    "assemble_vector",
    "block_mat_shell",
    "mat_shell",
]

_LP_PREFIX_COUNTER = itertools.count(1)
_NLP_PREFIX_COUNTER = itertools.count(1)
_TP_PREFIX_COUNTER = itertools.count(1)


def _upload_op_bindings(
    op: MatrixFreeOperator,
    mesh_gpu: MeshGPU,
    info: ExtractedFormData,
    stream: Any,
) -> tuple[dict[int, Any], dict[int, Any], Any | None, list[Any]]:
    owned: list[Any] = []
    cbufs: dict[int, Any] = {}
    cdms: dict[int, Any] = {}
    for red_idx, c_obj in enumerate(op.form_spec.coefficients):
        if c_obj in info.coeff_arrays:
            buf = to_device(
                np.asarray(info.coeff_arrays[c_obj], dtype=mesh_gpu.dtype),
                device=mesh_gpu.device,
                stream=stream,
            )
            owned.append(buf)
            cbufs[red_idx] = buf
        if c_obj in info.coeff_dofmaps:
            dm_pair = mesh_gpu.upload_dofmap_pair(info.coeff_dofmaps[c_obj], stream=stream)
            owned.extend(dm_pair.values())
            cdms[red_idx] = dm_pair

    const_buf: Any | None = None
    if op.form_spec.constants:
        c_flat = pack_form_constants(
            op.form_spec.constants,
            dtype=mesh_gpu.dtype,
            overrides=info.constants_map,
        )
        if c_flat is not None:
            const_buf = to_device(c_flat, device=mesh_gpu.device, stream=stream)
            owned.append(const_buf)

    return cbufs, cdms, const_buf, owned


def mat_shell(
    a: ufl.Form,
    *,
    bcs: Sequence[Any] | None = None,
    mesh_gpu: MeshGPU | None = None,
    trial_mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    compile_diagonal: bool = True,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
) -> MatShell:
    """Build a GPU-resident ``MatShell`` directly from a DOLFINx UFL bilinear form."""
    assert_cuda_mode("mat_shell")
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    info = extract_form_data(a, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype)
    V = info.function_space
    comm = getattr(V.mesh, "comm", None)

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = mesh_for_extracted_forms(V, info, bcs=bcs, scalar_type=st, device_id=device_id)
        owned_meshes.append(mesh_gpu)

    if trial_mesh_gpu is None and info.trial_space is not None and info.trial_space is not V:
        trial_mesh_gpu = mesh_from_dolfinx(
            info.trial_space,
            scalar_type=st,
            device_id=device_id,
        )
        owned_meshes.append(trial_mesh_gpu)

    try:
        shell = MatShell(
            a,
            mesh_gpu,
            comm=comm,
            trial_mesh=trial_mesh_gpu,
            coeff_arrays=info.coeff_arrays or None,
            coeff_dofmaps=info.coeff_dofmaps or None,
            constants=info.constants_map or None,
            compile_diagonal=compile_diagonal,
            compile_options=compile_options or CompileOptions(),
            owned_meshes=owned_meshes,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    return shell


def assemble_vector(
    L: ufl.Form,
    *,
    mesh_gpu: MeshGPU | DryRunMesh | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    out: Any | None = None,
    zero_bc_dofs: bool = False,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
    device: DeviceMode | None = None,
) -> Any:
    """Assemble a DOLFINx rank-1 linear form ``L(v)`` on GPU into a PETSc ``VECCUDA``."""
    with CompiledVector(
        L,
        mesh_gpu=mesh_gpu,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        compile_options=compile_options,
        device_id=device_id,
        device=device,
    ) as ev:
        return ev.assemble(out=out, zero_bc_dofs=zero_bc_dofs)


def assemble_scalar(
    J: ufl.Form,
    *,
    V: Any | None = None,
    mesh_gpu: MeshGPU | DryRunMesh | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
    device: DeviceMode | None = None,
) -> float:
    """Evaluate a DOLFINx rank-0 scalar functional on GPU (with MPI sum reduction)."""
    with CompiledScalar(
        J,
        V=V,
        mesh_gpu=mesh_gpu,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        compile_options=compile_options,
        device_id=device_id,
        device=device,
    ) as ev:
        return ev.evaluate()


def _needs_scalar_diagonal(
    pc_cfg: PCConfig | str | None,
    petsc_options: Mapping[str, Any] | None,
) -> bool:
    if petsc_options and "pc_type" in petsc_options:
        raw = str(petsc_options["pc_type"]).lower()
        if raw == "jacobi":
            return True
        if raw in ("none", "python", "shell"):
            return False
    if pc_cfg is None:
        return False
    if isinstance(pc_cfg, str):
        return pc_cfg.lower() not in ("none", "python", "block_jacobi")
    if isinstance(pc_cfg, BlockJacobi):
        return False
    if isinstance(pc_cfg, PMG):
        sm = normalize_smoother(pc_cfg.smoother)
        if isinstance(sm.pc, BlockJacobi):
            return False
        if str(sm.pc).lower() in ("block_jacobi", "none", "python"):
            return False
    return True


def _disable_jacobi_fixdiag(opts: dict[str, Any]) -> None:
    if str(opts.get("pc_type", "")).lower() == "jacobi" and "pc_jacobi_fixdiagonal" not in opts:
        opts["pc_jacobi_fixdiagonal"] = "false"
    for key in list(opts.keys()):
        if (
            key.startswith("fieldsplit_")
            and key.endswith("_pc_type")
            and str(opts[key]).lower() == "jacobi"
        ):
            fix_key = key[: -len("_pc_type")] + "_pc_jacobi_fixdiagonal"
            if fix_key not in opts:
                opts[fix_key] = "false"


def _infer_block_spaces(
    a_blocks: list[list[ufl.Form | None]],
    L_blocks: list[ufl.Form | None],
    P_blocks: list[list[ufl.Form | None]] | None,
    u: Sequence[Any] | None,
) -> list[Any]:
    n = len(a_blocks)
    if u is not None:
        if len(u) != n:
            raise ValueError(f"Expected {n} solution Functions in `u`, got {len(u)}.")
        return [ui.function_space for ui in u]

    spaces: list[Any | None] = [None] * n
    for i in range(n):
        for j in range(n):
            f = a_blocks[i][j]
            if f is None:
                continue
            args = f.arguments()
            for arg in args:
                sp = arg.ufl_function_space()
                if arg.number() == 0 and spaces[i] is None:
                    spaces[i] = sp
                elif arg.number() == 1 and spaces[j] is None:
                    spaces[j] = sp
    if P_blocks is not None:
        for i in range(n):
            for j in range(n):
                f = P_blocks[i][j]
                if f is None:
                    continue
                for arg in f.arguments():
                    sp = arg.ufl_function_space()
                    if arg.number() == 0 and spaces[i] is None:
                        spaces[i] = sp
                    elif arg.number() == 1 and spaces[j] is None:
                        spaces[j] = sp
    for i in range(n):
        f = L_blocks[i]
        if f is not None and spaces[i] is None:
            args = f.arguments()
            if args:
                spaces[i] = args[0].ufl_function_space()
    for i, sp in enumerate(spaces):
        if sp is None:
            raise ValueError(
                f"Could not infer FunctionSpace for block {i}; pass `u=[u0, u1, ...]`."
            )
    return spaces


def _is_dolfinx_function(obj: Any) -> bool:
    return hasattr(obj, "x") and hasattr(obj, "function_space")


def _function_owned_nbytes(fn: Any, itemsize: int) -> int:
    V = fn.function_space
    return int(V.dofmap.index_map.size_local) * int(V.dofmap.bs) * itemsize


def _apply_krylov_opts(
    prefix: str,
    krylov: Krylov,
    tracked_keys: list[str],
) -> None:
    k_opts: dict[str, Any] = {"ksp_type": krylov.method.lower()}
    if krylov.rtol is not None:
        k_opts["ksp_rtol"] = krylov.rtol
    if krylov.atol is not None:
        k_opts["ksp_atol"] = krylov.atol
    if krylov.divtol is not None:
        k_opts["ksp_divtol"] = krylov.divtol
    if krylov.max_it is not None:
        k_opts["ksp_max_it"] = krylov.max_it
    if krylov.petsc_options:
        k_opts.update(krylov.petsc_options)
    apply_petsc_options_dict(prefix, k_opts, tracked_keys)


def _apply_newton_opts(
    prefix: str,
    newton: Newton,
    snes: Any,
    tracked_keys: list[str],
) -> None:
    n_opts: dict[str, Any] = {"snes_type": newton.method.lower()}
    if newton.line_search is not None:
        n_opts["snes_linesearch_type"] = newton.line_search
    if newton.rtol is not None:
        n_opts["snes_rtol"] = newton.rtol
    if newton.atol is not None:
        n_opts["snes_atol"] = newton.atol
    if newton.stol is not None:
        n_opts["snes_stol"] = newton.stol
    if newton.max_it is not None:
        n_opts["snes_max_it"] = newton.max_it
    if newton.petsc_options:
        n_opts.update(newton.petsc_options)
    apply_petsc_options_dict(prefix, n_opts, tracked_keys)
    if newton.eisenstat_walker is not None:
        snes.setUseEW(bool(newton.eisenstat_walker))


def _validate_nonlinear_pmg_form(
    form: ufl.Form,
    V: Any,
    state_coeffs: Sequence[Any],
    pmg_cfg: PMG,
    *,
    context: str,
) -> None:
    if pmg_cfg.levels is not None:
        return
    state_set = set(state_coeffs)
    for c in form.coefficients():
        if c in state_set:
            raise ValueError(
                f"Auto-derived PMG on {context} cannot coarsen a Jacobian/preconditioner form "
                f"that depends on fine-space state coefficient {c!r}. Supply a state-independent "
                "`P=...` form or pass explicit `PMG(levels=...)`."
            )
        c_space = getattr(c, "function_space", None)
        if c_space is not None and c_space == V:
            raise ValueError(
                f"Auto-derived PMG on {context} cannot coarsen a form referencing fine-space "
                f"Coefficient {c!r}. Supply a form independent of fine-space coefficients via "
                "`P=...` or pass explicit `PMG(levels=...)`."
            )


def _scatter_coeff_vec_if_needed(
    scatters: dict[Any, ForwardScatter],
    c_obj: Any,
    val: Any,
    comm: Any,
    device_id: int,
) -> Any:
    if comm_size(comm) <= 1 or not is_petsc_cuda_vec(val):
        return val
    validate_cuda_vec(val)
    V_c = getattr(c_obj, "function_space", None)
    if V_c is None:
        return val
    imap = V_c.dofmap.index_map
    bs = int(V_c.dofmap.bs)
    n_owned = int(imap.size_local) * bs
    n_local = (int(imap.size_local) + int(imap.num_ghosts)) * bs
    v_size = int(val.getLocalSize())
    if v_size == n_owned and n_local != n_owned:
        scatter = scatters.get(c_obj)
        if scatter is None:
            r_start, r_end = imap.local_range
            scalar_g = np.concatenate(
                [
                    np.arange(int(r_start), int(r_end), dtype=np.int64),
                    np.asarray(imap.ghosts, dtype=np.int64),
                ]
            )
            scatter = ForwardScatter(scalar_g, int(imap.size_local), bs, comm, device_id)
            scatters[c_obj] = scatter
        return scatter.global_to_local(val)
    if v_size not in (n_owned, n_local):
        raise ValueError(
            f"PETSc Vec local size ({v_size}) does not match coefficient "
            f"owned ({n_owned}) or local ({n_local}) DOF count."
        )
    return val


def _refresh_pmg_options(pc_obj: Any, pmg: PMultigrid) -> None:
    if str(pc_obj.getType()).lower() != "mg":
        return
    for lvl in range(1, len(pmg.level_shells)):
        sm_ksp = pc_obj.getMGSmoother(lvl)
        sm_ksp.setFromOptions()
        sm_ksp.getPC().setFromOptions()
    c_ksp = pc_obj.getMGCoarseSolve()
    c_ksp.setFromOptions()
    c_ksp.getPC().setFromOptions()


def _resolve_exact_final_time(PETSc: Any, name: str) -> Any:
    mapping = {
        "matchstep": PETSc.TS.ExactFinalTime.MATCHSTEP,
        "stepover": PETSc.TS.ExactFinalTime.STEPOVER,
        "interpolate": PETSc.TS.ExactFinalTime.INTERPOLATE,
    }
    low = name.lower()
    if low not in mapping:
        raise ValueError(
            f"Unsupported exact_final_time={name!r}; expected 'matchstep', 'stepover', "
            "or 'interpolate'."
        )
    return mapping[low]


def _validate_exact_final_time_name(name: str) -> None:
    if name.lower() not in ("matchstep", "stepover", "interpolate"):
        raise ValueError(
            f"Unsupported exact_final_time={name!r}; expected 'matchstep', 'stepover', "
            "or 'interpolate'."
        )


def _infer_dry_run_scalar_type(V: Any) -> str:
    x_dtype = np.dtype(V.mesh.geometry.x.dtype)
    return "float32" if x_dtype == np.float32 else "float64"


def _dry_run_coeff_buf(arr: npt.NDArray[Any], dtype: np.dtype[Any], label: str) -> DryRunBuffer:
    return DryRunBuffer(np.asarray(arr, dtype=dtype).nbytes, dtype, label=label)


def _validate_callback(callback: Any, *, name: str) -> None:
    if callback is not None and not callable(callback):
        raise TypeError(f"{name} callback must be callable or None, got {type(callback).__name__}.")


def _dry_run_validate_fieldsplit_config(
    pc_cfg: FieldSplit,
    n_blocks: int,
) -> list[tuple[str, Any]]:
    if isinstance(pc_cfg.blocks, Mapping):
        if len(pc_cfg.blocks) != n_blocks:
            raise ValueError(
                f"FieldSplit.blocks mapping has {len(pc_cfg.blocks)} entries, expected {n_blocks}."
            )
        return list(pc_cfg.blocks.items())
    if len(pc_cfg.blocks) == 0:
        return [(str(i), "jacobi") for i in range(n_blocks)]
    if len(pc_cfg.blocks) != n_blocks:
        raise ValueError(
            f"FieldSplit.blocks sequence has {len(pc_cfg.blocks)} entries, expected {n_blocks}."
        )
    return [(str(i), spec) for i, spec in enumerate(pc_cfg.blocks)]


class LinearProblem:
    """Unified GPU-resident matrix-free linear solver for single-field and blocked PDEs.

    Single-field: ``LinearProblem(a, L, bcs=..., solver="cg", pc="jacobi")``
    Blocked: ``LinearProblem([[a00, a01], [a10, None]], [L0, L1], bcs=..., pc=FieldSplit(...))``
    """

    def __init__(
        self,
        a: ufl.Form | Sequence[Sequence[ufl.Form | None]],
        L: ufl.Form | Sequence[ufl.Form | None] | None,
        *,
        P: ufl.Form | Sequence[Sequence[ufl.Form | None]] | None = None,
        bcs: Sequence[Any] | None = None,
        u: Any | Sequence[Any] | None = None,
        solver: str | Krylov = "cg",
        pc: PCConfig | str | None = _UNSET,
        rtol: float | None = None,
        atol: float | None = None,
        max_it: int | None = None,
        nullspace: NullspaceSpec | None = None,
        near_nullspace: NullspaceSpec | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        petsc_options_prefix: str | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        mesh_gpu: MeshGPU | DryRunMesh | None = None,
        compile_options: CompileOptions | None = None,
        validate: bool = True,
        device_id: int | None = None,
        device: DeviceMode | None = None,
    ) -> None:
        t_compile_start = time.perf_counter()
        self._is_blocked = isinstance(a, Sequence) and not isinstance(a, (str, bytes))
        default_pc: PCConfig | str | None = FieldSplit() if self._is_blocked else "jacobi"
        self._krylov, self._pc_cfg = resolve_krylov_and_pc(
            solver,
            pc,
            rtol=rtol,
            atol=atol,
            max_it=max_it,
            default_pc=default_pc,
        )

        # Fail-fast shape & mode validation BEFORE PETSc / CUDA initialization
        a_blocks: list[list[ufl.Form | None]] | None = None
        L_blocks: list[ufl.Form | None] | None = None
        P_blocks: list[list[ufl.Form | None]] | None = None
        if self._is_blocked:
            if mesh_gpu is not None:
                raise ValueError(
                    "mesh_gpu is not supported for blocked LinearProblem; pass None so "
                    "per-block MeshGPU instances are constructed automatically."
                )
            if isinstance(self._pc_cfg, (PMG, BlockJacobi)) or (
                isinstance(self._pc_cfg, str) and self._pc_cfg.lower() == "block_jacobi"
            ):
                raise ValueError(
                    f"PC {self._pc_cfg!r} cannot be applied directly to a blocked LinearProblem; "
                    "wrap it inside FieldSplit(blocks=[...])."
                )
            a_blocks = [list(row) for row in a]  # type: ignore[union-attr]
            n_blk = len(a_blocks)
            if n_blk == 0 or any(len(row) != n_blk for row in a_blocks):
                raise ValueError(
                    "Blocked LinearProblem requires a non-empty square nested sequence for `a`."
                )
            if L is None:
                L_blocks = [None] * n_blk
            elif isinstance(L, Sequence) and not isinstance(L, (str, bytes)):
                L_blocks = list(L)
                if len(L_blocks) != n_blk:
                    raise ValueError(
                        f"Blocked LinearProblem expected {n_blk} entries in `L`, "
                        f"got {len(L_blocks)}."
                    )
            else:
                raise ValueError("Blocked LinearProblem requires `L` to be a sequence or None.")
            if P is not None:
                if not isinstance(P, Sequence) or isinstance(P, (str, bytes)):
                    raise ValueError(
                        "Blocked LinearProblem requires `P` to be a nested sequence or None."
                    )
                P_blocks = [list(row) for row in P]
                if len(P_blocks) != n_blk or any(len(row) != n_blk for row in P_blocks):
                    raise ValueError(
                        f"Blocked LinearProblem requires a {n_blk}x{n_blk} nested sequence for `P`."
                    )
            if u is not None and (not isinstance(u, Sequence) or isinstance(u, (str, bytes))):
                raise ValueError("Blocked LinearProblem requires `u` to be a sequence or None.")
        else:
            if isinstance(self._pc_cfg, FieldSplit):
                raise ValueError(
                    "FieldSplit preconditioner is only valid for blocked LinearProblem."
                )
            if L is not None and isinstance(L, Sequence) and not isinstance(L, (str, bytes)):
                raise ValueError("Single-field LinearProblem requires `L` to be a Form or None.")
            if P is not None and isinstance(P, Sequence) and not isinstance(P, (str, bytes)):
                raise ValueError("Single-field LinearProblem requires `P` to be a Form or None.")

        if validate:
            validate_solver_pc_compatibility(
                self._krylov,
                self._pc_cfg,
                is_matrix_free=True,
                petsc_options=petsc_options,
            )

        ns_spec = normalize_nullspace(nullspace)
        nns_spec = normalize_nullspace(near_nullspace)

        resolved_mode = resolve_device_mode(device, mesh_gpu=mesh_gpu)
        self._dry_run: bool = resolved_mode == "dry_run"
        self._dry_run_report: DryRunReport | None = None
        self._dry_run_coeff_bufs: dict[Any, list[DryRunBuffer]] = {}
        self._dry_run_const_objs: tuple[Any, ...] = ()
        self._dry_run_const_set: set[Any] = set()
        self._dry_run_const_map: dict[Any, npt.NDArray[Any]] = {}
        self._ksp: Any = None
        copts = compile_options or CompileOptions()

        self.a: Any = a
        self.L: Any = L
        self.P: Any = P
        self._compile_options = copts
        self._petsc_options: dict[str, Any] = dict(petsc_options) if petsc_options else {}
        self._prefix = (
            petsc_options_prefix
            if petsc_options_prefix is not None
            else f"cufem_lp_{next(_LP_PREFIX_COUNTER)}_"
        )
        self._applied_option_keys: list[str] = []
        self._closed = False
        self._nullspace: Any | None = None
        self._pmg: PMultigrid | None = None
        self._fieldsplit_pmgs: dict[int, PMultigrid] = {}
        self._pending_fieldsplit_sub_pcs: list[tuple[int, str, str, Any]] = []
        self._fieldsplit_sub_pcs_attached = False
        self._owned_rhs_bufs: list[Any] = []
        self._owned_row_halos: list[HaloExchange] = []
        self._coeff_scatters: dict[Any, ForwardScatter] = {}
        self._meshes: list[Any] = []
        self._owns_mesh = False
        self.p_shell: MatShell | None = None
        self.shell: Any = None
        self.rhs_op: MatrixFreeOperator | None = None
        self._rhs_ops: list[MatrixFreeOperator | None] = []
        self._rhs_bindings: list[tuple[dict[int, Any], dict[int, Any], Any | None]] = []
        self._rhs_coeff_bufs_by_obj: dict[ufl.Coefficient, list[Any]] = {}
        self._rhs_const_entries: list[tuple[MatrixFreeOperator, Any]] = []
        self._rhs_row_halos: list[HaloExchange | None] = []
        self._bcs_per_block: list[list[Any]] = []
        self._bc_dofs_per_block: list[npt.NDArray[np.int32]] = []
        self.result: SolveResult | None = None

        if self._dry_run:
            if self._is_blocked:
                assert a_blocks is not None and L_blocks is not None
                self._init_blocked_dry_run(
                    copts=copts,
                    a_blocks=a_blocks,
                    L_blocks=L_blocks,
                    P_blocks=P_blocks,
                    bcs=bcs,
                    u=u,
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                )
            else:
                self._init_single_dry_run(
                    copts=copts,
                    a=a,  # type: ignore[arg-type]
                    L=L,  # type: ignore[arg-type]
                    P=P,  # type: ignore[arg-type]
                    bcs=bcs,
                    u=u,
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    mesh_gpu=mesh_gpu,
                )
            try:
                if ns_spec is not None:
                    self.set_nullspace(ns_spec)
                if nns_spec is not None:
                    self.set_near_nullspace(nns_spec)
            except Exception:
                self.close()
                raise
            self._compile_time: float = time.perf_counter() - t_compile_start
            return

        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64

        if self._is_blocked:
            assert a_blocks is not None and L_blocks is not None
            self._init_blocked(
                PETSc=PETSc,
                st=st,
                np_dtype=np_dtype,
                copts=copts,
                a_blocks=a_blocks,
                L_blocks=L_blocks,
                P_blocks=P_blocks,
                bcs=bcs,
                u=u,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                device_id=device_id,
            )
        else:
            self._init_single(
                PETSc=PETSc,
                st=st,
                np_dtype=np_dtype,
                copts=copts,
                a=a,  # type: ignore[arg-type]
                L=L,  # type: ignore[arg-type]
                P=P,  # type: ignore[arg-type]
                bcs=bcs,
                u=u,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                mesh_gpu=mesh_gpu,  # type: ignore[arg-type]
                device_id=device_id,
            )

        try:
            if ns_spec is not None:
                self.set_nullspace(ns_spec)
            if nns_spec is not None:
                self.set_near_nullspace(nns_spec)
        except Exception:
            self.close()
            raise

        self._compile_time = time.perf_counter() - t_compile_start

    def _init_single_dry_run(
        self,
        *,
        copts: CompileOptions,
        a: ufl.Form,
        L: ufl.Form | None,
        P: ufl.Form | None,
        bcs: Sequence[Any] | None,
        u: Any | None,
        cell_tags: Any | None,
        facet_tags: Any | None,
        mesh_gpu: MeshGPU | DryRunMesh | None,
    ) -> None:
        self._bcs: list[Any] = list(bcs) if bcs is not None else []
        self._info_a = extract_form_data(a, cell_tags=cell_tags, facet_tags=facet_tags)
        self.V: Any = self._info_a.function_space
        self.comm = getattr(self.V.mesh, "comm", None)
        st = mesh_gpu.scalar_type if mesh_gpu is not None else _infer_dry_run_scalar_type(self.V)
        np_dtype = np.float32 if st == "float32" else np.float64
        if np_dtype != np.float64:
            self._info_a = extract_form_data(
                a, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
            )
        self._info_L: ExtractedFormData | None = (
            extract_form_data(
                L, V=self.V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
            )
            if L is not None
            else None
        )
        self._info_p: ExtractedFormData | None = (
            extract_form_data(
                P, V=self.V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
            )
            if P is not None
            else None
        )
        if u is None:
            import dolfinx.fem as dfem

            self.u: Any = dfem.Function(self.V)
        else:
            self.u = u

        extracted = [self._info_a]
        if self._info_L is not None:
            extracted.append(self._info_L)
        if self._info_p is not None:
            extracted.append(self._info_p)

        self._owns_mesh = mesh_gpu is None
        self.mesh_gpu: Any = (
            mesh_for_extracted_forms(
                self.V, *extracted, bcs=self._bcs, scalar_type=st, device="dry_run"
            )
            if mesh_gpu is None
            else mesh_gpu
        )
        self._bc_dofs = extract_bcs(self.V, self._bcs, dtype=np_dtype).local_dofs

        coeff_map: dict[Any, npt.NDArray[Any]] = dict(self._info_a.coeff_arrays)
        if self._info_L is not None:
            coeff_map.update(self._info_L.coeff_arrays)
        if self._info_p is not None:
            coeff_map.update(self._info_p.coeff_arrays)
        self._all_coeff_objs: tuple[Any, ...] = tuple(coeff_map.keys())
        for c_obj, arr in coeff_map.items():
            buf = _dry_run_coeff_buf(arr, self.mesh_gpu.dtype, label=repr(c_obj))
            self._dry_run_coeff_bufs.setdefault(c_obj, []).append(buf)
            self._owned_rhs_bufs.append(buf)

        const_map: dict[Any, npt.NDArray[Any]] = dict(self._info_a.constants_map)
        if self._info_L is not None:
            const_map.update(self._info_L.constants_map)
        if self._info_p is not None:
            const_map.update(self._info_p.constants_map)
        self._dry_run_const_objs = tuple(const_map.keys())
        self._dry_run_const_set = set(self._dry_run_const_objs)
        self._dry_run_const_map = dict(const_map)

        kernels: dict[str, DryRunKernelSummary] = {}
        sources: dict[str, str] = {}
        compile_diag = _needs_scalar_diagonal(self._pc_cfg, self._petsc_options)
        st_name: Any = self.mesh_gpu.scalar_type
        try:
            ka, sa, _ = dry_run_compile_form(
                "action", a, mode="action", scalar_type=st_name, compile_options=copts
            )
            kernels.update(ka)
            sources.update(sa)
            if compile_diag:
                kd, sd, _ = dry_run_compile_form(
                    "diagonal", a, mode="diagonal", scalar_type=st_name, compile_options=copts
                )
                kernels.update(kd)
                sources.update(sd)
            if P is not None:
                kp, sp, _ = dry_run_compile_form(
                    "p_action", P, mode="action", scalar_type=st_name, compile_options=copts
                )
                kernels.update(kp)
                sources.update(sp)
                if compile_diag:
                    kpd, spd, _ = dry_run_compile_form(
                        "p_diagonal", P, mode="diagonal", scalar_type=st_name, compile_options=copts
                    )
                    kernels.update(kpd)
                    sources.update(spd)
            if L is not None:
                kl, sl, _ = dry_run_compile_form(
                    "rhs", L, mode="residual", scalar_type=st_name, compile_options=copts
                )
                kernels.update(kl)
                sources.update(sl)

            pc_cfg = self._pc_cfg
            target_form = P if P is not None else a
            if isinstance(pc_cfg, BlockJacobi) or (
                isinstance(pc_cfg, str) and pc_cfg.lower() == "block_jacobi"
            ):
                kbj, sbj = dry_run_compile_block_jacobi(
                    "p" if P is not None else "fine",
                    target_form,
                    self.mesh_gpu.block_size,
                    scalar_type=st_name,
                    compile_options=copts,
                )
                kernels.update(kbj)
                sources.update(sbj)
            elif isinstance(pc_cfg, PMG):
                kpmg, spmg = dry_run_validate_pmg(
                    "pmg",
                    target_form,
                    self.V,
                    self._bcs,
                    pc_cfg,
                    scalar_type=st_name,
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    compile_options=copts,
                    skip_fine_form=True,
                )
                kernels.update(kpmg)
                sources.update(spmg)

            self.x_vec: Any = DryRunVec(
                self.mesh_gpu.num_owned_total_dofs,
                block_size=self.mesh_gpu.block_size,
                dtype=self.mesh_gpu.dtype,
            )
            self.b_vec: Any = self.x_vec.duplicate()
            self._dry_run_report = DryRunReport(
                problem_type="LinearProblem",
                scalar_type=self.mesh_gpu.scalar_type,
                kernels=kernels,
                sources=sources,
            )
        except Exception:
            self.close()
            raise

    def _init_blocked_dry_run(
        self,
        *,
        copts: CompileOptions,
        a_blocks: list[list[ufl.Form | None]],
        L_blocks: list[ufl.Form | None],
        P_blocks: list[list[ufl.Form | None]] | None,
        bcs: Sequence[Any] | None,
        u: Sequence[Any] | None,
        cell_tags: Any | None,
        facet_tags: Any | None,
    ) -> None:
        spaces = _infer_block_spaces(a_blocks, L_blocks, P_blocks, u)
        self.V = spaces
        n_blocks = len(spaces)
        self.comm = getattr(spaces[0].mesh, "comm", None)
        st = _infer_dry_run_scalar_type(spaces[0])
        np_dtype = np.float32 if st == "float32" else np.float64

        if u is None:
            import dolfinx.fem as dfem

            self.u = [dfem.Function(V_i) for V_i in spaces]
        else:
            self.u = list(u)

        self._bcs_per_block = _route_block_bcs(spaces, bcs)
        self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
        self._bc_dofs_per_block = [
            extract_bcs(spaces[i], self._bcs_per_block[i], dtype=np_dtype).local_dofs
            for i in range(n_blocks)
        ]

        all_infos: list[ExtractedFormData] = []
        coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
        constants_map: dict[ufl.Constant, Any] = {}
        for i in range(n_blocks):
            for j in range(n_blocks):
                f_ij = a_blocks[i][j]
                if f_ij is not None:
                    inf = extract_form_data(
                        f_ij,
                        V=spaces[i],
                        cell_tags=cell_tags,
                        facet_tags=facet_tags,
                        dtype=np_dtype,
                    )
                    all_infos.append(inf)
                    coeff_arrays.update(inf.coeff_arrays)
                    constants_map.update(inf.constants_map)
                if P_blocks is not None and P_blocks[i][j] is not None:
                    inf_p = extract_form_data(
                        P_blocks[i][j],  # type: ignore[arg-type]
                        V=spaces[i],
                        cell_tags=cell_tags,
                        facet_tags=facet_tags,
                        dtype=np_dtype,
                    )
                    all_infos.append(inf_p)
                    coeff_arrays.update(inf_p.coeff_arrays)
                    constants_map.update(inf_p.constants_map)
            L_i = L_blocks[i]
            if L_i is not None:
                inf_L = extract_form_data(
                    L_i, V=spaces[i], cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
                )
                all_infos.append(inf_L)
                coeff_arrays.update(inf_L.coeff_arrays)
                constants_map.update(inf_L.constants_map)

        self._all_coeff_objs = tuple(coeff_arrays.keys())
        self._dry_run_const_objs = tuple(constants_map.keys())
        self._dry_run_const_set = set(self._dry_run_const_objs)
        self._dry_run_const_map = dict(constants_map)
        self._owns_mesh = True

        kernels: dict[str, DryRunKernelSummary] = {}
        sources: dict[str, str] = {}
        st_name: Any = st
        try:
            for i, V_i in enumerate(spaces):
                m_i = mesh_for_extracted_forms(
                    V_i, *all_infos, bcs=self._bcs_per_block[i], scalar_type=st, device="dry_run"
                )
                self._meshes.append(m_i)
            self.mesh_gpu = self._meshes[0]

            for c_obj, arr in coeff_arrays.items():
                buf = _dry_run_coeff_buf(arr, self.mesh_gpu.dtype, label=repr(c_obj))
                self._dry_run_coeff_bufs.setdefault(c_obj, []).append(buf)
                self._owned_rhs_bufs.append(buf)

            for i in range(n_blocks):
                for j in range(n_blocks):
                    f_ij = a_blocks[i][j]
                    if f_ij is not None:
                        kij, sij, _ = dry_run_compile_form(
                            f"block_{i}_{j}_action",
                            f_ij,
                            mode="action",
                            scalar_type=st_name,
                            compile_options=copts,
                        )
                        kernels.update(kij)
                        sources.update(sij)
                        if i == j:
                            kd, sd, _ = dry_run_compile_form(
                                f"block_{i}_{j}_diag",
                                f_ij,
                                mode="diagonal",
                                scalar_type=st_name,
                                compile_options=copts,
                            )
                            kernels.update(kd)
                            sources.update(sd)
                    if P_blocks is not None and P_blocks[i][j] is not None:
                        p_ij = P_blocks[i][j]
                        assert p_ij is not None
                        kp, sp, _ = dry_run_compile_form(
                            f"p_block_{i}_{j}_action",
                            p_ij,
                            mode="action",
                            scalar_type=st_name,
                            compile_options=copts,
                        )
                        kernels.update(kp)
                        sources.update(sp)
                        if i == j:
                            kpd, spd, _ = dry_run_compile_form(
                                f"p_block_{i}_{j}_diag",
                                p_ij,
                                mode="diagonal",
                                scalar_type=st_name,
                                compile_options=copts,
                            )
                            kernels.update(kpd)
                            sources.update(spd)
                L_i = L_blocks[i]
                if L_i is not None:
                    kl, sl, _ = dry_run_compile_form(
                        f"rhs_{i}",
                        L_i,
                        mode="residual",
                        scalar_type=st_name,
                        compile_options=copts,
                    )
                    kernels.update(kl)
                    sources.update(sl)

            pc_cfg = self._pc_cfg
            if isinstance(pc_cfg, FieldSplit):
                block_entries = _dry_run_validate_fieldsplit_config(pc_cfg, n_blocks)
                for idx, (name, blk_spec) in enumerate(block_entries):
                    if isinstance(blk_spec, Krylov):
                        sub_pc: Any = "none" if blk_spec.pc is None else blk_spec.pc
                    elif isinstance(blk_spec, (PMG, BlockJacobi, str)):
                        sub_pc = blk_spec
                    else:
                        raise TypeError(
                            f"Unsupported FieldSplit block spec type {type(blk_spec).__name__}."
                        )
                    diag_form = (
                        P_blocks[idx][idx]
                        if (P_blocks is not None and P_blocks[idx][idx] is not None)
                        else a_blocks[idx][idx]
                    )
                    if isinstance(sub_pc, BlockJacobi) or (
                        isinstance(sub_pc, str) and sub_pc.lower() == "block_jacobi"
                    ):
                        if diag_form is None:
                            raise ValueError(
                                f"FieldSplit block {idx} ({name!r}) has no diagonal operator "
                                "for BlockJacobi."
                            )
                        kbj, sbj = dry_run_compile_block_jacobi(
                            f"fieldsplit_{idx}",
                            diag_form,
                            self._meshes[idx].block_size,
                            scalar_type=st_name,
                            compile_options=copts,
                        )
                        kernels.update(kbj)
                        sources.update(sbj)
                    elif isinstance(sub_pc, PMG):
                        if diag_form is None:
                            raise ValueError(
                                f"FieldSplit block {idx} ({name!r}) has no diagonal form/shell "
                                "for PMG."
                            )
                        kpmg, spmg = dry_run_validate_pmg(
                            f"fieldsplit_{idx}_pmg",
                            diag_form,
                            spaces[idx],
                            self._bcs_per_block[idx],
                            sub_pc,
                            scalar_type=st_name,
                            cell_tags=cell_tags,
                            facet_tags=facet_tags,
                            compile_options=copts,
                            skip_fine_form=True,
                        )
                        kernels.update(kpmg)
                        sources.update(spmg)
                    elif not isinstance(sub_pc, str):
                        raise TypeError(
                            f"Unsupported FieldSplit sub-PC type {type(sub_pc).__name__}."
                        )

            sub_vecs = [
                DryRunVec(
                    m_i.num_owned_total_dofs,
                    block_size=m_i.block_size,
                    dtype=m_i.dtype,
                )
                for m_i in self._meshes
            ]
            self.x_vec = DryRunVec(0, dtype=self.mesh_gpu.dtype, sub_vecs=sub_vecs)
            self.b_vec = self.x_vec.duplicate()
            self._dry_run_report = DryRunReport(
                problem_type="LinearProblem[blocked]",
                scalar_type=self.mesh_gpu.scalar_type,
                kernels=kernels,
                sources=sources,
            )
        except Exception:
            self.close()
            raise

    def _init_single(
        self,
        *,
        PETSc: Any,
        st: str,
        np_dtype: Any,
        copts: CompileOptions,
        a: ufl.Form,
        L: ufl.Form | None,
        P: ufl.Form | None,
        bcs: Sequence[Any] | None,
        u: Any | None,
        cell_tags: Any | None,
        facet_tags: Any | None,
        mesh_gpu: MeshGPU | None,
        device_id: int | None,
    ) -> None:
        self._bcs = list(bcs) if bcs is not None else []
        self._info_a = extract_form_data(
            a, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
        )
        self.V = self._info_a.function_space
        comm = getattr(self.V.mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

        self._info_L = (
            extract_form_data(
                L, V=self.V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
            )
            if L is not None
            else None
        )
        self._info_p = (
            extract_form_data(
                P, V=self.V, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
            )
            if P is not None
            else None
        )

        if u is None:
            import dolfinx.fem as dfem

            self.u = dfem.Function(self.V)
        else:
            self.u = u

        extracted = [self._info_a]
        if self._info_L is not None:
            extracted.append(self._info_L)
        if self._info_p is not None:
            extracted.append(self._info_p)

        self._owns_mesh = mesh_gpu is None
        if mesh_gpu is None:
            self.mesh_gpu = mesh_for_extracted_forms(
                self.V,
                *extracted,
                bcs=self._bcs,
                scalar_type=st,
                device_id=device_id,
            )
        else:
            self.mesh_gpu = mesh_gpu

        self._bc_dofs = extract_bcs(self.V, self._bcs, dtype=np_dtype).local_dofs
        coeff_keys: list[Any] = list(self._info_a.coeff_arrays.keys())
        if self._info_L is not None:
            coeff_keys.extend(self._info_L.coeff_arrays.keys())
        if self._info_p is not None:
            coeff_keys.extend(self._info_p.coeff_arrays.keys())
        self._all_coeff_objs = tuple(dict.fromkeys(coeff_keys))

        compile_diag = _needs_scalar_diagonal(self._pc_cfg, self._petsc_options)

        try:
            self.shell = MatShell(
                a,
                self.mesh_gpu,
                comm=self.comm,
                coeff_arrays=self._info_a.coeff_arrays or None,
                coeff_dofmaps=self._info_a.coeff_dofmaps or None,
                constants=self._info_a.constants_map or None,
                compile_diagonal=compile_diag,
                compile_options=copts,
            )
            self.p_shell = (
                MatShell(
                    P,
                    self.mesh_gpu,
                    comm=self.comm,
                    coeff_arrays=self._info_p.coeff_arrays or None,
                    coeff_dofmaps=self._info_p.coeff_dofmaps or None,
                    constants=self._info_p.constants_map or None,
                    compile_diagonal=compile_diag,
                    compile_options=copts,
                )
                if (P is not None and self._info_p is not None)
                else None
            )
            self._stream = get_petsc_stream()
            if L is not None and self._info_L is not None:
                self.rhs_op = mpi_compile_guard(
                    self.comm,
                    lambda: compile_form(
                        L,
                        mode="residual",
                        scalar_type=st,  # type: ignore[arg-type]
                        device_id=self.mesh_gpu.device_id,
                        compile_options=copts,
                    ),
                )
                cbufs, cdms, const_buf, owned = _upload_op_bindings(
                    self.rhs_op, self.mesh_gpu, self._info_L, self._stream
                )
                self._owned_rhs_bufs.extend(owned)
                self._rhs_bindings = [(cbufs, cdms, const_buf)]
                for idx, buf in cbufs.items():
                    c_obj = self.rhs_op.form_spec.coefficients[idx]
                    self._rhs_coeff_bufs_by_obj.setdefault(c_obj, []).append(buf)
                if const_buf is not None:
                    self._rhs_const_entries.append((self.rhs_op, const_buf))
                self._rhs_cbufs = cbufs
                self._rhs_cdms = cdms
                self._rhs_const_buf = const_buf
            else:
                self._rhs_cbufs = {}
                self._rhs_cdms = {}
                self._rhs_const_buf = None

            self.x_vec, self.b_vec = self.shell.create_vecs()

            self.ksp = PETSc.KSP().create(comm=self.comm)
            p_mat = self.p_shell.mat if self.p_shell is not None else self.shell.mat
            self.ksp.setOperators(self.shell.mat, p_mat)
            self.ksp.setOptionsPrefix(self._prefix)

            _apply_krylov_opts(self._prefix, self._krylov, self._applied_option_keys)

            pc_obj = self.ksp.getPC()
            pc_cfg = self._pc_cfg
            if isinstance(pc_cfg, str):
                pc_low = pc_cfg.lower()
                if pc_low == "jacobi":
                    apply_petsc_options_dict(
                        self._prefix,
                        {"pc_type": "jacobi", "pc_jacobi_fixdiagonal": "false"},
                        self._applied_option_keys,
                    )
                elif pc_low == "block_jacobi":
                    (self.p_shell or self.shell).attach_block_jacobi(pc_obj)
                elif pc_low == "none":
                    pc_obj.setType("none")
                elif pc_low == "python":
                    pc_obj.setType("python")
                else:
                    apply_petsc_options_dict(
                        self._prefix, {"pc_type": pc_low}, self._applied_option_keys
                    )
            elif pc_cfg is None:
                pc_obj.setType("none")
            elif isinstance(pc_cfg, BlockJacobi):
                (self.p_shell or self.shell).attach_block_jacobi(pc_obj)
            elif isinstance(pc_cfg, PMG):
                self._pmg = build_pmg_for_space(
                    P if P is not None else a,
                    self.V,
                    self._bcs,
                    pc_cfg,
                    fine_shell=(self.p_shell or self.shell),
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    compile_options=copts,
                    device_id=self.mesh_gpu.device_id,
                )
                self._pmg.configure_pc(pc_obj)

            # Apply raw user petsc_options LAST so escape hatches always win
            if self._petsc_options:
                user_opts = dict(self._petsc_options)
                _disable_jacobi_fixdiag(user_opts)
                apply_petsc_options_dict(self._prefix, user_opts, self._applied_option_keys)
            self.ksp.setFromOptions()
            if (
                self._pmg is not None
                and self._petsc_options
                and str(pc_obj.getType()).lower() == "mg"
            ):
                for lvl in range(1, len(self._pmg.level_shells)):
                    sm_ksp = pc_obj.getMGSmoother(lvl)
                    sm_ksp.setFromOptions()
                    sm_ksp.getPC().setFromOptions()
                c_ksp = pc_obj.getMGCoarseSolve()
                c_ksp.setFromOptions()
                c_ksp.getPC().setFromOptions()
        except Exception:
            self.close()
            raise

    def _init_blocked(
        self,
        *,
        PETSc: Any,
        st: str,
        np_dtype: Any,
        copts: CompileOptions,
        a_blocks: list[list[ufl.Form | None]],
        L_blocks: list[ufl.Form | None],
        P_blocks: list[list[ufl.Form | None]] | None,
        bcs: Sequence[Any] | None,
        u: Sequence[Any] | None,
        cell_tags: Any | None,
        facet_tags: Any | None,
        device_id: int | None,
    ) -> None:
        spaces = _infer_block_spaces(a_blocks, L_blocks, P_blocks, u)
        self.V = spaces
        n_blocks = len(spaces)
        comm = getattr(spaces[0].mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

        if u is None:
            import dolfinx.fem as dfem

            self.u = [dfem.Function(V_i) for V_i in spaces]
        else:
            self.u = list(u)

        self._bcs_per_block = _route_block_bcs(spaces, bcs)
        self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
        self._bc_dofs_per_block = [
            extract_bcs(spaces[i], self._bcs_per_block[i], dtype=np_dtype).local_dofs
            for i in range(n_blocks)
        ]

        all_infos: list[ExtractedFormData] = []
        L_infos: list[ExtractedFormData | None] = []
        coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
        coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
        constants_map: dict[ufl.Constant, Any] = {}

        for i in range(n_blocks):
            for j in range(n_blocks):
                f_ij = a_blocks[i][j]
                if f_ij is not None:
                    inf = extract_form_data(
                        f_ij,
                        V=spaces[i],
                        cell_tags=cell_tags,
                        facet_tags=facet_tags,
                        dtype=np_dtype,
                    )
                    all_infos.append(inf)
                    coeff_arrays.update(inf.coeff_arrays)
                    coeff_dofmaps.update(inf.coeff_dofmaps)
                    constants_map.update(inf.constants_map)
                if P_blocks is not None and P_blocks[i][j] is not None:
                    inf_p = extract_form_data(
                        P_blocks[i][j],  # type: ignore[arg-type]
                        V=spaces[i],
                        cell_tags=cell_tags,
                        facet_tags=facet_tags,
                        dtype=np_dtype,
                    )
                    all_infos.append(inf_p)
                    coeff_arrays.update(inf_p.coeff_arrays)
                    coeff_dofmaps.update(inf_p.coeff_dofmaps)
                    constants_map.update(inf_p.constants_map)
            L_i = L_blocks[i]
            if L_i is not None:
                inf_L = extract_form_data(
                    L_i,
                    V=spaces[i],
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    dtype=np_dtype,
                )
                all_infos.append(inf_L)
                L_infos.append(inf_L)
                coeff_arrays.update(inf_L.coeff_arrays)
                coeff_dofmaps.update(inf_L.coeff_dofmaps)
                constants_map.update(inf_L.constants_map)
            else:
                L_infos.append(None)

        _, _, _, needs_int, _, _, int_sd = merge_mesh_requirements(*all_infos)
        topology = spaces[0].mesh.topology
        tdim = int(topology.dim)
        cell_imap = topology.index_map(tdim)
        n_owned_cells = int(cell_imap.size_local)
        n_ghost_cells = int(cell_imap.num_ghosts)
        n_slice_cells = (n_owned_cells + n_ghost_cells) if (needs_int or int_sd) else n_owned_cells
        for c_obj in coeff_arrays:
            if c_obj in coeff_dofmaps:
                continue
            V_c = getattr(c_obj, "function_space", None)
            if V_c is not None and any(V_c is not V_i for V_i in spaces):
                coeff_dofmaps[c_obj] = np.ascontiguousarray(
                    V_c.dofmap.list[:n_slice_cells], dtype=np.int32
                )

        self._all_coeff_objs = tuple(coeff_arrays.keys())
        self._owns_mesh = True
        self._stream = get_petsc_stream()

        try:
            for i, V_i in enumerate(spaces):
                m_i = mesh_for_extracted_forms(
                    V_i,
                    *all_infos,
                    bcs=self._bcs_per_block[i],
                    scalar_type=st,
                    device_id=device_id,
                )
                self._meshes.append(m_i)
            self.mesh_gpu = self._meshes[0]

            self.shell = BlockMatShell(
                a_blocks,
                self._meshes,
                comm=self.comm,
                coeff_arrays=coeff_arrays or None,
                coeff_dofmaps=coeff_dofmaps or None,
                constants=constants_map or None,
                P=P_blocks,
                compile_options=copts,
            )

            is_dist = comm_size(self.comm) > 1
            for i in range(n_blocks):
                row_halo: HaloExchange | None = None
                for j in range(n_blocks):
                    sh = self.shell.sub_shells[i][j]
                    if sh is not None and sh._row_halo is not None:
                        row_halo = sh._row_halo
                        break
                L_i = L_blocks[i]
                inf_l: ExtractedFormData | None = L_infos[i]
                if L_i is None or inf_l is None:
                    self._rhs_ops.append(None)
                    self._rhs_bindings.append(({}, {}, None))
                    self._rhs_row_halos.append(row_halo)
                    continue
                op_i = mpi_compile_guard(
                    self.comm,
                    lambda f=L_i, dev_i=self._meshes[i].device_id: compile_form(  # type: ignore[misc]
                        f,
                        mode="residual",
                        scalar_type=st,  # type: ignore[arg-type]
                        device_id=dev_i,
                        compile_options=copts,
                    ),
                )
                self._rhs_ops.append(op_i)
                cbufs, cdms, const_buf, owned = _upload_op_bindings(
                    op_i, self._meshes[i], inf_l, self._stream
                )
                self._owned_rhs_bufs.extend(owned)
                self._rhs_bindings.append((cbufs, cdms, const_buf))
                for idx, buf in cbufs.items():
                    c_obj = op_i.form_spec.coefficients[idx]
                    self._rhs_coeff_bufs_by_obj.setdefault(c_obj, []).append(buf)
                if const_buf is not None:
                    self._rhs_const_entries.append((op_i, const_buf))
                if is_dist and row_halo is None:
                    row_halo = HaloExchange(self._meshes[i], self.comm, stream=self._stream)
                    self._owned_row_halos.append(row_halo)
                self._rhs_row_halos.append(row_halo)

            self.x_vec = self.shell.create_nest_vec()
            self.b_vec = self.shell.create_nest_vec()

            self.ksp = PETSc.KSP().create(comm=self.comm)
            self.ksp.setOperators(self.shell.mat, self.shell.p_mat)
            self.ksp.setOptionsPrefix(self._prefix)

            _apply_krylov_opts(self._prefix, self._krylov, self._applied_option_keys)

            pc_obj = self.ksp.getPC()
            pc_cfg = self._pc_cfg
            if isinstance(pc_cfg, FieldSplit):
                pc_obj.setType("fieldsplit")
                field_iss = self.shell.get_fieldsplit_is()
                if isinstance(pc_cfg.blocks, Mapping):
                    if len(pc_cfg.blocks) != n_blocks:
                        raise ValueError(
                            f"FieldSplit.blocks mapping has {len(pc_cfg.blocks)} entries, "
                            f"expected {n_blocks}."
                        )
                    block_entries = list(pc_cfg.blocks.items())
                elif len(pc_cfg.blocks) == 0:
                    block_entries = [(str(i), "jacobi") for i in range(n_blocks)]
                else:
                    if len(pc_cfg.blocks) != n_blocks:
                        raise ValueError(
                            f"FieldSplit.blocks sequence has {len(pc_cfg.blocks)} entries, "
                            f"expected {n_blocks}."
                        )
                    block_entries = [(str(i), spec) for i, spec in enumerate(pc_cfg.blocks)]

                pc_obj.setFieldSplitIS(
                    *((name, field_iss[i]) for i, (name, _) in enumerate(block_entries))
                )
                kind_map = {
                    "additive": PETSc.PC.CompositeType.ADDITIVE,
                    "multiplicative": PETSc.PC.CompositeType.MULTIPLICATIVE,
                    "symmetric_multiplicative": PETSc.PC.CompositeType.SYMMETRIC_MULTIPLICATIVE,
                    "schur": PETSc.PC.CompositeType.SCHUR,
                }
                pc_obj.setFieldSplitType(kind_map[pc_cfg.kind.lower()])
                fs_opts: dict[str, Any] = {}
                if pc_cfg.schur_fact_type is not None:
                    fs_opts["pc_fieldsplit_schur_fact_type"] = pc_cfg.schur_fact_type
                if pc_cfg.petsc_options:
                    fs_opts.update(pc_cfg.petsc_options)
                apply_petsc_options_dict(self._prefix, fs_opts, self._applied_option_keys)

                for idx, (name, blk_spec) in enumerate(block_entries):
                    sub_prefix = f"{self._prefix}fieldsplit_{name}_"
                    if isinstance(blk_spec, Krylov):
                        sub_ksp = blk_spec.method.lower()
                        sub_pc: Any = "none" if blk_spec.pc is None else blk_spec.pc
                        _apply_krylov_opts(sub_prefix, blk_spec, self._applied_option_keys)
                    elif isinstance(blk_spec, (PMG, BlockJacobi, str)):
                        sub_ksp = "preonly"
                        sub_pc = blk_spec
                        apply_petsc_options_dict(
                            sub_prefix, {"ksp_type": sub_ksp}, self._applied_option_keys
                        )
                    else:
                        raise TypeError(
                            f"Unsupported FieldSplit block spec type {type(blk_spec).__name__}."
                        )

                    if isinstance(sub_pc, str):
                        spc_low = sub_pc.lower()
                        if spc_low == "block_jacobi":
                            diag_sh = self._get_block_diag_shell(idx)
                            if diag_sh is None:
                                raise ValueError(
                                    f"FieldSplit block {idx} ({name!r}) has no diagonal operator "
                                    "for BlockJacobi."
                                )
                            self._pending_fieldsplit_sub_pcs.append(
                                (idx, name, "block_jacobi", diag_sh)
                            )
                        else:
                            sub_pc_opts: dict[str, Any] = {"pc_type": spc_low}
                            if spc_low == "jacobi":
                                sub_pc_opts["pc_jacobi_fixdiagonal"] = "false"
                            apply_petsc_options_dict(
                                sub_prefix, sub_pc_opts, self._applied_option_keys
                            )
                    elif isinstance(sub_pc, BlockJacobi):
                        diag_sh = self._get_block_diag_shell(idx)
                        if diag_sh is None:
                            raise ValueError(
                                f"FieldSplit block {idx} ({name!r}) has no diagonal operator "
                                "for BlockJacobi."
                            )
                        self._pending_fieldsplit_sub_pcs.append(
                            (idx, name, "block_jacobi", diag_sh)
                        )
                    elif isinstance(sub_pc, PMG):
                        diag_form = (
                            P_blocks[idx][idx]
                            if (P_blocks is not None and P_blocks[idx][idx] is not None)
                            else a_blocks[idx][idx]
                        )
                        diag_sh = self._get_block_diag_shell(idx)
                        if diag_form is None or diag_sh is None:
                            raise ValueError(
                                f"FieldSplit block {idx} ({name!r}) has no diagonal form/shell "
                                "for PMG."
                            )
                        pmg_i = build_pmg_for_space(
                            diag_form,
                            spaces[idx],
                            self._bcs_per_block[idx],
                            sub_pc,
                            fine_shell=diag_sh,
                            cell_tags=cell_tags,
                            facet_tags=facet_tags,
                            compile_options=copts,
                            device_id=self._meshes[idx].device_id,
                        )
                        self._fieldsplit_pmgs[idx] = pmg_i
                        self._pending_fieldsplit_sub_pcs.append((idx, name, "pmg", pmg_i))
                    else:
                        raise TypeError(
                            f"Unsupported FieldSplit sub-PC type {type(sub_pc).__name__}."
                        )
            elif pc_cfg is None or (isinstance(pc_cfg, str) and pc_cfg.lower() == "none"):
                pc_obj.setType("none")
            elif isinstance(pc_cfg, str) and pc_cfg.lower() == "python":
                pc_obj.setType("python")
            elif isinstance(pc_cfg, str):
                pc_low = pc_cfg.lower()
                sub_opts: dict[str, Any] = {"pc_type": pc_low}
                if pc_low == "jacobi":
                    sub_opts["pc_jacobi_fixdiagonal"] = "false"
                apply_petsc_options_dict(self._prefix, sub_opts, self._applied_option_keys)

            # Apply raw user petsc_options LAST so escape hatches always win
            if self._petsc_options:
                user_opts = dict(self._petsc_options)
                _disable_jacobi_fixdiag(user_opts)
                apply_petsc_options_dict(self._prefix, user_opts, self._applied_option_keys)
            self.ksp.setFromOptions()
        except Exception:
            self.close()
            raise

    def _get_block_diag_shell(self, idx: int) -> MatShell | None:
        if self.shell.p_shell is not None:
            sh: MatShell | None = self.shell.p_shell.sub_shells[idx][idx]
            if sh is not None:
                return sh
        sh_a: MatShell | None = self.shell.sub_shells[idx][idx]
        return sh_a

    def _ensure_fieldsplit_sub_pcs(self) -> None:
        if not self._pending_fieldsplit_sub_pcs or self._fieldsplit_sub_pcs_attached:
            return
        self._fieldsplit_sub_pcs_attached = True
        pc_obj = self.ksp.getPC()
        if str(pc_obj.getType()).lower() != "fieldsplit":
            return
        pc_obj.setUp()
        sub_ksps = pc_obj.getFieldSplitSubKSP()
        for idx, _name, kind, obj in self._pending_fieldsplit_sub_pcs:
            sub_ksp = sub_ksps[idx]
            sub_pc = sub_ksp.getPC()
            if kind == "block_jacobi":
                obj.attach_block_jacobi(sub_pc)
            elif kind == "pmg":
                obj.configure_pc(sub_pc)
            if self._petsc_options:
                user_opts = dict(self._petsc_options)
                _disable_jacobi_fixdiag(user_opts)
                apply_petsc_options_dict(self._prefix, user_opts, self._applied_option_keys)
            sub_ksp.setFromOptions()
            sub_pc.setFromOptions()
            if kind == "pmg" and str(sub_pc.getType()).lower() == "mg":
                for lvl in range(1, len(obj.level_shells)):
                    sm_ksp = sub_pc.getMGSmoother(lvl)
                    sm_ksp.setFromOptions()
                    sm_ksp.getPC().setFromOptions()
                c_ksp = sub_pc.getMGCoarseSolve()
                c_ksp.setFromOptions()
                c_ksp.getPC().setFromOptions()

    @property
    def ksp(self) -> Any:
        if getattr(self, "_dry_run", False):
            raise RuntimeError(
                "LinearProblem.ksp is not available in dry_run mode (requires PETSc/CUDA)."
            )
        return self._ksp

    @ksp.setter
    def ksp(self, value: Any) -> None:
        self._ksp = value

    @property
    def is_dry_run(self) -> bool:
        """Return True if this solver was constructed in ``dry_run`` mode."""
        return bool(getattr(self, "_dry_run", False))

    def dry_run_report(self) -> DryRunReport:
        """Return the :class:`DryRunReport` (only available in ``dry_run`` mode)."""
        if not self.is_dry_run or self._dry_run_report is None:
            raise RuntimeError("LinearProblem.dry_run_report() is only available in dry_run mode.")
        return self._dry_run_report

    @property
    def pmg(self) -> PMultigrid | None:
        """Return the single-field :class:`PMultigrid` instance, if configured."""
        return self._pmg

    @property
    def fieldsplit_pmgs(self) -> dict[int, PMultigrid]:
        """Return per-block :class:`PMultigrid` instances attached inside ``FieldSplit``."""
        return dict(self._fieldsplit_pmgs)

    @property
    def bcs(self) -> list[Any]:
        return self._bcs

    @bcs.setter
    def bcs(self, value: Sequence[Any]) -> None:
        self.update_bcs(value)

    def mark_coefficients_dirty(self) -> None:
        """Notify PETSc operators and preconditioners that GPU coefficients changed."""
        if getattr(self, "_dry_run", False):
            return
        self.shell.mark_coefficients_dirty()
        if self.p_shell is not None:
            self.p_shell.mark_coefficients_dirty()

    def update_coefficients(
        self,
        values: Mapping[Any, Any] | Iterable[Any] | None = None,
    ) -> None:
        """Update coefficients in-place on GPU from host arrays, ``Function``s, or GPU buffers."""
        if getattr(self, "_dry_run", False):
            if values is None:
                pairs_dr: list[tuple[Any, Any]] = [(c, c) for c in self._all_coeff_objs]
            elif isinstance(values, Mapping):
                pairs_dr = list(values.items())
            else:
                pairs_dr = [(c, c) for c in values]
            for c, val in pairs_dr:
                bufs = self._dry_run_coeff_bufs.get(c, ())
                if not bufs:
                    continue
                _validate_dry_run_coeff_value(
                    c, val, int(bufs[0].size), self.mesh_gpu.dtype, label="coefficient"
                )
            return

        is_dist = comm_size(self.comm) > 1
        if values is None:
            pairs: list[tuple[Any, Any]] = [(c, c) for c in self._all_coeff_objs]
        elif isinstance(values, Mapping):
            pairs = list(values.items())
        else:
            pairs = [(c, c) for c in values]

        for c, val in pairs:
            if _is_dolfinx_function(val):
                if is_dist and hasattr(val.x, "scatter_forward"):
                    val.x.scatter_forward()
                upload_val: Any = np.ascontiguousarray(val.x.array, dtype=self.mesh_gpu.dtype)
            else:
                upload_val = _scatter_coeff_vec_if_needed(
                    self._coeff_scatters, c, val, self.comm, self.mesh_gpu.device_id
                )

            if self._is_blocked:
                self.shell.update_coefficients({c: upload_val}, sync=False)
            else:
                if c in self.shell._coeff_bufs_by_obj:
                    self.shell.update_coefficient(c, upload_val, sync=False)
                if self.p_shell is not None and c in self.p_shell._coeff_bufs_by_obj:
                    self.p_shell.update_coefficient(c, upload_val, sync=False)

            for rhs_buf in self._rhs_coeff_bufs_by_obj.get(c, ()):
                copy_value_to_device_buffer(
                    rhs_buf,
                    upload_val,
                    dtype=self.mesh_gpu.dtype,
                    stream=self._stream,
                    label="RHS coefficient",
                )
        self._stream.sync()

    def update_constants(self, values: Mapping[Any, Any] | None = None) -> None:
        """Update UFL/DOLFINx ``Constant`` values in-place on GPU across all operators."""
        if getattr(self, "_dry_run", False):
            if values is None:
                for c in self._dry_run_const_objs:
                    if hasattr(c, "value"):
                        self._dry_run_const_map[c] = np.asarray(
                            c.value, dtype=self.mesh_gpu.dtype
                        ).ravel()
            else:
                for k, v in values.items():
                    if k not in self._dry_run_const_set:
                        raise KeyError(f"Constant {k!r} is not part of the compiled form.")
                    self._dry_run_const_map[k] = np.asarray(v, dtype=self.mesh_gpu.dtype).ravel()
            if self._dry_run_const_objs:
                pack_form_constants(
                    self._dry_run_const_objs,
                    dtype=self.mesh_gpu.dtype,
                    overrides=self._dry_run_const_map,
                )
            return

        if self._is_blocked:
            if values is None:
                c_map: dict[Any, Any] = {}
                for row in self.shell.sub_shells:
                    for sh in row:
                        if sh is None or sh._const_table is None:
                            continue
                        for c in sh.action_op.form_spec.constants:
                            if hasattr(c, "value"):
                                c_map[c] = np.asarray(c.value, dtype=self.mesh_gpu.dtype).ravel()
                if self.shell.p_shell is not None:
                    for row in self.shell.p_shell.sub_shells:
                        for sh in row:
                            if sh is None or sh._const_table is None:
                                continue
                            for c in sh.action_op.form_spec.constants:
                                if hasattr(c, "value"):
                                    c_map[c] = np.asarray(
                                        c.value, dtype=self.mesh_gpu.dtype
                                    ).ravel()
            else:
                c_map = {
                    k: np.asarray(v, dtype=self.mesh_gpu.dtype).ravel() for k, v in values.items()
                }
            if c_map:
                self.shell.update_constants(c_map, sync=False)
            for op_i, const_buf in self._rhs_const_entries:
                overrides = c_map if values is not None else None
                c_L = pack_form_constants(
                    op_i.form_spec.constants,
                    dtype=self.mesh_gpu.dtype,
                    overrides=overrides,
                )
                if c_L is not None:
                    copy_value_to_device_buffer(
                        const_buf,
                        c_L,
                        dtype=self.mesh_gpu.dtype,
                        stream=self._stream,
                        label="RHS constants",
                    )
            self._stream.sync()
            return

        overrides_s = (
            {k: np.asarray(v, dtype=self.mesh_gpu.dtype).ravel() for k, v in values.items()}
            if values is not None
            else None
        )
        if self.shell._constants_buffer is not None:
            c_a = pack_form_constants(
                self.a.constants(),
                dtype=self.mesh_gpu.dtype,
                overrides=overrides_s,
            )
            assert c_a is not None
            self.shell.update_constants(c_a, sync=False)
        if self.p_shell is not None and self.p_shell._constants_buffer is not None:
            assert self.p_shell.form is not None
            c_p = pack_form_constants(
                self.p_shell.form.constants(),
                dtype=self.mesh_gpu.dtype,
                overrides=overrides_s,
            )
            assert c_p is not None
            self.p_shell.update_constants(c_p, sync=False)
        for op_i, const_buf in self._rhs_const_entries:
            c_L = pack_form_constants(
                op_i.form_spec.constants,
                dtype=self.mesh_gpu.dtype,
                overrides=overrides_s,
            )
            if c_L is not None:
                copy_value_to_device_buffer(
                    const_buf,
                    c_L,
                    dtype=self.mesh_gpu.dtype,
                    stream=self._stream,
                    label="RHS constants",
                )
        self._stream.sync()

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Update Dirichlet BC values in-place, or rebuild GPU BC masks if DOFs changed."""
        if getattr(self, "_dry_run", False):
            if self._is_blocked:
                if bcs is not None:
                    self._bcs_per_block = _route_block_bcs(self.V, bcs)
                    self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
                for i in range(len(self.V)):
                    bc_data = extract_bcs(
                        self.V[i], self._bcs_per_block[i], dtype=self._meshes[i].dtype
                    )
                    self._bc_dofs_per_block[i] = bc_data.local_dofs
                    self._meshes[i].set_bcs(
                        bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                        bc_data.values,
                    )
                return
            if bcs is not None:
                self._bcs = list(bcs)
            bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
            )
            return

        if self._is_blocked:
            if bcs is not None:
                self._bcs_per_block = _route_block_bcs(self.V, bcs)
                self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
            bc_datas = [
                extract_bcs(self.V[i], self._bcs_per_block[i], dtype=self._meshes[i].dtype)
                for i in range(len(self.V))
            ]
            local_changed = any(
                not np.array_equal(bc_datas[i].local_dofs, self._bc_dofs_per_block[i])
                for i in range(len(self.V))
            )
            halo0 = next((h for h in self._rhs_row_halos if h is not None), None)
            any_changed = halo0.allreduce_any(local_changed) if halo0 is not None else local_changed
            if any_changed:
                for i, bc_data in enumerate(bc_datas):
                    self._bc_dofs_per_block[i] = bc_data.local_dofs
                    self._meshes[i].set_bcs(
                        bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                        bc_data.values,
                        stream=self._stream,
                    )
                self.shell.refresh_bcs()
                self._stream.sync()
                return
            for i, bc_data in enumerate(bc_datas):
                if bc_data.values is not None and self._meshes[i].num_bc_dofs > 0:
                    self._meshes[i].set_bc_values(bc_data.values, stream=self._stream)
            self.shell.mark_coefficients_dirty()
            self._stream.sync()
            return

        if bcs is not None:
            self._bcs = list(bcs)
        bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
        local_changed = not np.array_equal(bc_data.local_dofs, self._bc_dofs)
        halo = self.shell._row_halo
        any_changed = halo.allreduce_any(local_changed) if halo is not None else local_changed
        if any_changed:
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
                stream=self._stream,
            )
            self.shell.refresh_bcs()
            if self.p_shell is not None:
                self.p_shell.refresh_bcs()
            self._stream.sync()
            return
        if bc_data.values is not None and self.mesh_gpu.num_bc_dofs > 0:
            self.mesh_gpu.set_bc_values(bc_data.values, stream=self._stream)
            self.mark_coefficients_dirty()
            self._stream.sync()

    def assemble_rhs(self, *, lift: bool = True) -> Any:
        """Assemble RHS on GPU, apply Dirichlet lifting, and remove attached nullspace."""
        if getattr(self, "_dry_run", False):
            del lift
            return self.b_vec
        if self._is_blocked:
            b_subs = self.b_vec.getNestSubVecs()
            for i, op_i in enumerate(self._rhs_ops):
                if op_i is None:
                    b_subs[i].set(0.0)
                    continue
                cbufs, cdms, const_buf = self._rhs_bindings[i]
                row_halo = self._rhs_row_halos[i]
                if row_halo is not None:
                    with petsc_vec_buffer(row_halo.y_local, "w") as d_loc:
                        op_i.apply_device(
                            self._meshes[i],
                            None,
                            d_loc,
                            stream=self._stream,
                            coeff_buffers=cbufs or None,
                            coeff_dofmaps=cdms or None,
                            constants_buffer=const_buf,
                            zero_output=True,
                            apply_bc_identity=False,
                            apply_bc_mask=False,
                        )
                    row_halo.local_to_global_add(row_halo.y_local, b_subs[i], zero_output=True)
                else:
                    with petsc_vec_buffer(b_subs[i], "w") as d_bi:
                        op_i.apply_device(
                            self._meshes[i],
                            None,
                            d_bi,
                            stream=self._stream,
                            coeff_buffers=cbufs or None,
                            coeff_dofmaps=cdms or None,
                            constants_buffer=const_buf,
                            zero_output=True,
                            apply_bc_identity=False,
                            apply_bc_mask=False,
                        )
            if lift and any(self._bcs_per_block):
                self.shell.lift_rhs(self.b_vec)
        else:
            if self.rhs_op is None:
                self.b_vec.set(0.0)
            else:
                halo = self.shell._row_halo
                if halo is not None:
                    with petsc_vec_buffer(halo.y_local, "w") as d_loc:
                        self.rhs_op.apply_device(
                            self.mesh_gpu,
                            None,
                            d_loc,
                            stream=self._stream,
                            coeff_buffers=self._rhs_cbufs or None,
                            coeff_dofmaps=self._rhs_cdms or None,
                            constants_buffer=self._rhs_const_buf,
                            zero_output=True,
                            apply_bc_identity=False,
                            apply_bc_mask=False,
                        )
                    halo.local_to_global_add(halo.y_local, self.b_vec, zero_output=True)
                else:
                    with petsc_vec_buffer(self.b_vec, "w") as d_b:
                        self.rhs_op.apply_device(
                            self.mesh_gpu,
                            None,
                            d_b,
                            stream=self._stream,
                            coeff_buffers=self._rhs_cbufs or None,
                            coeff_dofmaps=self._rhs_cdms or None,
                            constants_buffer=self._rhs_const_buf,
                            zero_output=True,
                            apply_bc_identity=False,
                            apply_bc_mask=False,
                        )
            if lift and self._bcs:
                if self.mesh_gpu.d_bc_mask is not None and self.mesh_gpu.d_bc_values is None:
                    self.shell.lift_rhs(
                        self.b_vec, np.zeros(self.mesh_gpu.num_bc_dofs, dtype=self.mesh_gpu.dtype)
                    )
                else:
                    self.shell.lift_rhs(self.b_vec)

        if self._nullspace is not None:
            self._nullspace.remove(self.b_vec)
        return self.b_vec

    def sync_to_device(self) -> int:
        """Upload host ``self.u`` into live GPU ``self.x_vec``, returning bytes transferred."""
        if getattr(self, "_dry_run", False):
            return 0
        itemsize = self.mesh_gpu.dtype.itemsize
        if self._is_blocked:
            sub_vecs = self.x_vec.getNestSubVecs()
            total = 0
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                function_to_cuda_vec(ui, vi)
                total += _function_owned_nbytes(ui, itemsize)
            return total
        function_to_cuda_vec(self.u, self.x_vec)
        return _function_owned_nbytes(self.u, itemsize)

    def sync_to_host(self) -> int:
        """Download live GPU ``self.x_vec`` into host ``self.u``, returning bytes transferred."""
        if getattr(self, "_dry_run", False):
            return 0
        itemsize = self.mesh_gpu.dtype.itemsize
        if self._is_blocked:
            sub_vecs = self.x_vec.getNestSubVecs()
            total = 0
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                cuda_vec_to_function(vi, ui, scatter_forward=True)
                total += _function_owned_nbytes(ui, itemsize)
            return total
        cuda_vec_to_function(self.x_vec, self.u, scatter_forward=True)
        return _function_owned_nbytes(self.u, itemsize)

    def solution_vec(self, block: int | None = None) -> Any:
        """Return the live GPU PETSc solution vector (or sub-vector for ``block``)."""
        if self._is_blocked:
            if block is None:
                return self.x_vec
            return self.x_vec.getNestSubVecs()[block]
        if block is not None:
            raise ValueError("`block` must be None for single-field LinearProblem.")
        return self.x_vec

    def solve(
        self,
        *,
        warm_start: bool = False,
        sync: bool = True,
        assemble_rhs: bool = True,
        check_convergence: bool = True,
    ) -> Any:
        """Solve ``A x = b`` on GPU and return ``self.u`` (populating ``self.result``)."""
        if assemble_rhs:
            self.assemble_rhs(lift=True)

        if getattr(self, "_dry_run", False):
            self.result = SolveResult(
                converged=True,
                reason=0,
                iterations=0,
                solve_time=0.0,
                compile_time=self._compile_time,
                residual_norm=0.0,
                linear_iterations=0,
                h2d_bytes=0,
                d2h_bytes=0,
                dry_run=True,
            )
            if check_convergence:
                self.result.raise_for_status()
            return self.u

        h2d_bytes = 0
        d2h_bytes = 0
        if warm_start:
            if sync:
                h2d_bytes = self.sync_to_device()
            self.ksp.setInitialGuessNonzero(True)
        else:
            self.x_vec.set(0.0)
            self.ksp.setInitialGuessNonzero(False)

        self._ensure_fieldsplit_sub_pcs()

        t0 = time.perf_counter()
        self.ksp.solve(self.b_vec, self.x_vec)
        solve_time = time.perf_counter() - t0

        reason = int(self.ksp.getConvergedReason())
        iterations = int(self.ksp.getIterationNumber())
        residual_norm: float | None
        try:
            residual_norm = float(self.ksp.getResidualNorm())
        except Exception:
            residual_norm = None

        if sync:
            d2h_bytes = self.sync_to_host()

        self.result = SolveResult(
            converged=reason > 0,
            reason=reason,
            iterations=iterations,
            solve_time=solve_time,
            compile_time=self._compile_time,
            residual_norm=residual_norm,
            linear_iterations=iterations,
            h2d_bytes=h2d_bytes,
            d2h_bytes=d2h_bytes,
        )
        if check_convergence:
            self.result.raise_for_status()
        return self.u

    def _build_constant_block_nullspace_vecs(
        self,
        constant_blocks: Sequence[bool],
    ) -> list[Any]:
        n_blocks = len(self.V)
        if len(constant_blocks) != n_blocks:
            raise ValueError(
                f"constant_blocks has {len(constant_blocks)} entries, expected {n_blocks}."
            )
        cc = _import_cuda_core()
        np_dtype = self.mesh_gpu.dtype
        raw_vecs: list[Any] = []
        try:
            for i, flag in enumerate(constant_blocks):
                if not flag:
                    continue
                nv = self.shell.create_nest_vec()
                raw_vecs.append(nv)
                nv.set(0.0)
                sub = nv.getNestSubVecs()[i]
                owned_bc = extract_bcs(self.V[i], self._bcs_per_block[i], dtype=np_dtype).owned_dofs
                if owned_bc.size > 0:
                    n_own = int(sub.getLocalSize())
                    host = np.ones(n_own, dtype=np_dtype)
                    host[owned_bc] = 0.0
                    hbuf = cc.Buffer.from_handle(host.ctypes.data, host.nbytes, owner=host)
                    with petsc_vec_buffer(sub, "w") as d_sub:
                        d_sub.copy_from(hbuf, stream=self._stream)
                    self._stream.sync()
                else:
                    sub.set(1.0)
        except Exception:
            for v in raw_vecs:
                v.destroy()
            raise
        return raw_vecs

    def _resolve_nullspace_vecs(
        self,
        spec: NullspaceSpec | None,
        *,
        constant: bool = False,
        constant_blocks: Sequence[bool] | None = None,
        transpose: bool = False,
    ) -> tuple[list[Any], bool, bool]:
        cfg = normalize_nullspace(spec)
        eff_constant = bool(
            constant or (cfg is not None and (cfg.constant or cfg.mode == "constant"))
        )
        eff_transpose = bool(transpose or (cfg is not None and cfg.transpose))
        eff_cblocks = (
            tuple(constant_blocks)
            if constant_blocks is not None
            else (cfg.constant_blocks if cfg is not None else None)
        )
        mode = cfg.mode if cfg is not None else None
        raw_items = list(cfg.vectors) if cfg is not None else []

        if self._is_blocked:
            if mode == "rigid_body":
                raise ValueError(
                    "Built-in 'rigid_body' nullspace is only supported for single-field "
                    "vector LinearProblem; pass explicit mode vectors for blocked systems."
                )
            vecs: list[Any] = []
            try:
                if eff_cblocks is not None:
                    vecs.extend(self._build_constant_block_nullspace_vecs(eff_cblocks))
                    eff_constant = False
                for item in raw_items:
                    if is_petsc_cuda_vec(item) or hasattr(item, "getNestSubVecs"):
                        v = item.duplicate()
                        item.copy(v)
                        vecs.append(v)
                    elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                        if len(item) != len(self.V):
                            raise ValueError(
                                f"Expected {len(self.V)} per-block Functions in nullspace mode, "
                                f"got {len(item)}."
                            )
                        nv = self.shell.create_nest_vec()
                        vecs.append(nv)
                        for fn, sub in zip(item, nv.getNestSubVecs(), strict=True):
                            if fn is None:
                                sub.set(0.0)
                            else:
                                function_to_cuda_vec(fn, sub)
                    else:
                        raise TypeError(
                            f"Unsupported blocked nullspace vector type {type(item).__name__}."
                        )
                if vecs:
                    ortho = orthonormalize_cuda_vecs(vecs)
                    for v in vecs:
                        v.destroy()
                    return ortho, eff_constant, eff_transpose
                return [], eff_constant, eff_transpose
            except Exception:
                for v in vecs:
                    v.destroy()
                raise

        # Single-field
        if eff_cblocks is not None:
            if len(eff_cblocks) != 1:
                raise ValueError(
                    f"Single-field LinearProblem expects 1 entry in constant_blocks, "
                    f"got {len(eff_cblocks)}."
                )
            eff_constant = bool(eff_cblocks[0])
        if mode == "rigid_body":
            modes = build_rigid_body_modes(self.V, dtype=self.mesh_gpu.dtype)
            raw_vecs = _near_nullspace_to_cuda_vecs(modes, bcs=self._bcs)
            try:
                ortho = orthonormalize_cuda_vecs(raw_vecs)
                return ortho, False, eff_transpose
            finally:
                for v in raw_vecs:
                    v.destroy()
        if raw_items:
            raw_vecs = _near_nullspace_to_cuda_vecs(raw_items, bcs=self._bcs)
            try:
                ortho = orthonormalize_cuda_vecs(raw_vecs)
                return ortho, eff_constant, eff_transpose
            finally:
                for v in raw_vecs:
                    v.destroy()
        return [], eff_constant, eff_transpose

    def _validate_nullspace_dry_run(
        self,
        spec: NullspaceSpec | None,
        *,
        constant: bool = False,
        constant_blocks: Sequence[bool] | None = None,
    ) -> None:
        cfg = normalize_nullspace(spec)
        eff_cblocks = (
            tuple(constant_blocks)
            if constant_blocks is not None
            else (cfg.constant_blocks if cfg is not None else None)
        )
        mode = cfg.mode if cfg is not None else None
        raw_items = list(cfg.vectors) if cfg is not None else []
        if self._is_blocked:
            if mode == "rigid_body":
                raise ValueError(
                    "Built-in 'rigid_body' nullspace is only supported for single-field "
                    "vector LinearProblem; pass explicit mode vectors for blocked systems."
                )
            if eff_cblocks is not None and len(eff_cblocks) != len(self.V):
                raise ValueError(
                    f"constant_blocks has {len(eff_cblocks)} entries, expected {len(self.V)}."
                )
            for item in raw_items:
                if (
                    isinstance(item, Sequence)
                    and not isinstance(item, (str, bytes))
                    and len(item) != len(self.V)
                ):
                    raise ValueError(
                        f"Expected {len(self.V)} per-block Functions in nullspace mode, "
                        f"got {len(item)}."
                    )
            return
        if eff_cblocks is not None and len(eff_cblocks) != 1:
            raise ValueError(
                f"Single-field LinearProblem expects 1 entry in constant_blocks, "
                f"got {len(eff_cblocks)}."
            )
        if mode == "rigid_body":
            build_rigid_body_modes(self.V, dtype=self.mesh_gpu.dtype)

    def set_nullspace(
        self,
        spec: NullspaceSpec | None = None,
        *,
        constant: bool = False,
        constant_blocks: Sequence[bool] | None = None,
        transpose: bool = False,
    ) -> Any:
        """Attach a PETSc ``MatNullSpace`` (and remove it from RHS in ``assemble_rhs()``)."""
        if getattr(self, "_dry_run", False):
            self._validate_nullspace_dry_run(
                spec, constant=constant, constant_blocks=constant_blocks
            )
            return None
        vecs, eff_const, eff_trans = self._resolve_nullspace_vecs(
            spec,
            constant=constant,
            constant_blocks=constant_blocks,
            transpose=transpose,
        )
        try:
            ns = self.shell.set_nullspace(vecs, constant=eff_const, transpose=eff_trans)
        finally:
            for v in vecs:
                v.destroy()
        self._nullspace = ns
        return ns

    def set_near_nullspace(
        self,
        spec: NullspaceSpec | None = None,
        *,
        constant: bool = False,
    ) -> Any:
        """Attach a PETSc near-nullspace (e.g. rigid-body modes for AMG)."""
        if getattr(self, "_dry_run", False):
            self._validate_nullspace_dry_run(spec, constant=constant)
            return None
        vecs, eff_const, _ = self._resolve_nullspace_vecs(spec, constant=constant)
        try:
            ns = self.shell.set_near_nullspace(vecs, constant=eff_const)
            if not self._is_blocked and self.p_shell is not None:
                self.p_shell.set_near_nullspace(vecs, constant=eff_const)
            return ns
        finally:
            for v in vecs:
                v.destroy()

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` across operator, RHS, and PMG kernels."""
        if getattr(self, "_dry_run", False):
            return {}
        stats: dict[str, KernelStats] = dict(self.shell.kernel_stats())
        if not self._is_blocked and self.p_shell is not None:
            for k, v in self.p_shell.kernel_stats().items():
                stats[f"p_{k}"] = v
        if self.rhs_op is not None:
            stats.update(collect_operator_kernel_stats("rhs", self.rhs_op))
        for i, op_i in enumerate(self._rhs_ops):
            if op_i is not None:
                stats.update(collect_operator_kernel_stats(f"rhs_{i}", op_i))
        if self._pmg is not None:
            for k, v in self._pmg.kernel_stats(exclude_shells=(self.shell, self.p_shell)).items():
                stats[f"pmg_{k}"] = v
        for idx, pmg_i in self._fieldsplit_pmgs.items():
            diag_sh = self._get_block_diag_shell(idx)
            for k, v in pmg_i.kernel_stats(exclude_shells=(diag_sh,)).items():
                stats[f"fieldsplit_{idx}_pmg_{k}"] = v
        return stats

    def close(self) -> None:
        """Idempotently release PETSc KSP/Vecs, PMG hierarchies, GPU buffers, and owned meshes."""
        if self._closed:
            return
        self._closed = True
        clear_petsc_options_keys(self._applied_option_keys)
        for attr in ("_ksp", "x_vec", "b_vec"):
            obj = getattr(self, attr, None)
            if obj is not None:
                obj.destroy()
        if self._pmg is not None:
            self._pmg.close()
            self._pmg = None
        for pmg_i in self._fieldsplit_pmgs.values():
            pmg_i.close()
        self._fieldsplit_pmgs.clear()
        p_shell = getattr(self, "p_shell", None)
        if p_shell is not None:
            p_shell.close()
            self.p_shell = None
        shell = getattr(self, "shell", None)
        if shell is not None:
            shell.close()
        for sc in self._coeff_scatters.values():
            sc.close()
        self._coeff_scatters.clear()
        for h in self._owned_row_halos:
            h.close()
        self._owned_row_halos.clear()
        for buf in self._owned_rhs_bufs:
            buf.close()
        self._owned_rhs_bufs.clear()
        for m in self._meshes:
            m.close()
        self._meshes.clear()
        if not self._is_blocked and self._owns_mesh and hasattr(self, "mesh_gpu"):
            self.mesh_gpu.close()

    def __enter__(self) -> LinearProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _route_block_bcs(
    spaces: Sequence[Any],
    bcs: Sequence[Any] | None,
) -> list[list[Any]]:
    """Route either per-block ``[[bc0], [bc1]]`` or flat ``[bc0, bc1, ...]`` BCs to blocks."""
    n_blocks = len(spaces)
    if bcs is None or len(bcs) == 0:
        return [[] for _ in range(n_blocks)]
    if isinstance(bcs[0], Sequence) and not isinstance(bcs[0], (str, bytes)):
        if len(bcs) != n_blocks:
            raise ValueError(f"Expected {n_blocks} per-block BC lists, got {len(bcs)}.")
        return [list(blk) if blk is not None else [] for blk in bcs]
    routed: list[list[Any]] = [[] for _ in range(n_blocks)]
    for bc in bcs:
        bc_v = bc.function_space
        matched = False
        for i, V_i in enumerate(spaces):
            if V_i is bc_v or V_i == bc_v or (hasattr(V_i, "contains") and V_i.contains(bc_v)):
                routed[i].append(bc)
                matched = True
                break
        if not matched:
            raise ValueError(f"DirichletBC on {bc_v!r} does not match any block space.")
    return routed


class NonlinearProblem:
    """DOLFINx-idiomatic context manager for single-field or blocked GPU nonlinear solves.

    Single-field: ``NonlinearProblem(F, u, bcs=..., solver="newtonls", linear_solver="gmres")``
    Blocked: ``NonlinearProblem([F0, F1], [u0, u1], bcs=..., pc=FieldSplit(...))``
    """

    def __init__(
        self,
        F: ufl.Form | Sequence[ufl.Form],
        u: Any | Sequence[Any],
        *,
        J: Sequence[Sequence[ufl.Form | None]] | None = None,
        P: ufl.Form | None = None,
        bcs: Sequence[Any] | None = None,
        solver: str | Newton = "newtonls",
        linear_solver: str | Krylov = "gmres",
        pc: PCConfig | str | None = _UNSET,
        rtol: float | None = None,
        atol: float | None = None,
        max_it: int | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        petsc_options_prefix: str | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        mesh_gpu: MeshGPU | DryRunMesh | None = None,
        compile_options: CompileOptions | None = None,
        cache_jacobian_data: bool = False,
        validate: bool = True,
        device_id: int | None = None,
        device: DeviceMode | None = None,
    ) -> None:
        t_compile_start = time.perf_counter()
        self._is_nested = isinstance(F, Sequence) and not isinstance(F, (str, bytes))
        self._newton = resolve_newton(solver, rtol=rtol, atol=atol, max_it=max_it)
        default_pc: PCConfig | str | None = FieldSplit() if self._is_nested else "jacobi"
        self._krylov, self._pc_cfg = resolve_krylov_and_pc(linear_solver, pc, default_pc=default_pc)

        # Fail-fast validation BEFORE any PETSc / CUDA initialization
        if self._is_nested:
            if not isinstance(u, Sequence) or isinstance(u, (str, bytes)):
                raise ValueError(
                    "Nested NonlinearProblem expects non-empty matching sequences F and u."
                )
            F_list = list(F)  # type: ignore[arg-type]
            u_list = list(u)
            if len(F_list) == 0 or len(F_list) != len(u_list):
                raise ValueError(
                    "Nested NonlinearProblem expects non-empty matching sequences F and u."
                )
            if P is not None:
                raise ValueError(
                    "`P=` is not supported for blocked NonlinearProblem; pass custom Jacobian "
                    "blocks via `J=[[...]]` or configure `FieldSplit`."
                )
            if cache_jacobian_data:
                raise ValueError(
                    "`cache_jacobian_data=True` is only supported for single-field "
                    "NonlinearProblem."
                )
            if mesh_gpu is not None:
                raise ValueError(
                    "`mesh_gpu` is not supported for blocked NonlinearProblem; per-block "
                    "MeshGPU instances are constructed automatically."
                )
            if isinstance(self._pc_cfg, (PMG, BlockJacobi)) or (
                isinstance(self._pc_cfg, str) and self._pc_cfg.lower() == "block_jacobi"
            ):
                raise ValueError(
                    f"PC {self._pc_cfg!r} cannot be applied directly to a blocked "
                    "NonlinearProblem; wrap it inside FieldSplit(blocks=[...])."
                )
            if isinstance(self._pc_cfg, FieldSplit):
                block_iter = (
                    list(self._pc_cfg.blocks.values())
                    if isinstance(self._pc_cfg.blocks, Mapping)
                    else list(self._pc_cfg.blocks)
                )
                for idx, blk_spec in enumerate(block_iter):
                    sub_pc = blk_spec.pc if isinstance(blk_spec, Krylov) else blk_spec
                    if isinstance(sub_pc, BlockJacobi) or (
                        isinstance(sub_pc, str) and sub_pc.lower() == "block_jacobi"
                    ):
                        raise NotImplementedError(
                            "Per-block BlockJacobi inside blocked NonlinearProblem FieldSplit "
                            "is not yet supported."
                        )
                    if isinstance(sub_pc, PMG):
                        j_ii = J[idx][idx] if (J is not None and idx < len(J)) else None
                        diag_form: ufl.Form = (
                            j_ii if j_ii is not None else ufl.derivative(F_list[idx], u_list[idx])
                        )
                        _validate_nonlinear_pmg_form(
                            diag_form,
                            u_list[idx].function_space,
                            tuple(u_list),
                            sub_pc,
                            context=f"NonlinearProblem FieldSplit block {idx}",
                        )
        else:
            if isinstance(u, Sequence) and not isinstance(u, (str, bytes)):
                raise ValueError("Single-field NonlinearProblem expects a single Function `u`.")
            if J is not None:
                raise ValueError(
                    "`J=` is only supported for blocked NonlinearProblem; single-field "
                    "NonlinearProblem differentiates `F` automatically (use `P=` for a custom "
                    "preconditioner form)."
                )
            if isinstance(self._pc_cfg, FieldSplit):
                raise ValueError(
                    "FieldSplit preconditioner is only valid for blocked NonlinearProblem."
                )
            if isinstance(self._pc_cfg, PMG):
                target_form = (
                    P if P is not None else ufl.derivative(F, u)  # type: ignore[arg-type]
                )
                _validate_nonlinear_pmg_form(
                    target_form,
                    u.function_space,
                    (u,),
                    self._pc_cfg,
                    context="NonlinearProblem",
                )

        if validate:
            validate_solver_pc_compatibility(
                self._krylov,
                self._pc_cfg,
                is_matrix_free=True,
                petsc_options=petsc_options,
            )

        resolved_mode = resolve_device_mode(device, mesh_gpu=mesh_gpu)
        self._dry_run: bool = resolved_mode == "dry_run"
        self._dry_run_report: DryRunReport | None = None
        self._dry_run_coeff_bufs: dict[Any, DryRunBuffer] = {}
        self._dry_run_const_objs: tuple[Any, ...] = ()
        self._dry_run_const_set: set[Any] = set()
        self._dry_run_const_map: dict[Any, npt.NDArray[Any]] = {}
        self._snes: Any = None
        self._update_cb: Callable[[Any, int], None] | None = None
        copts = compile_options or CompileOptions()

        self._closed = False
        self._prefix = (
            petsc_options_prefix
            if petsc_options_prefix is not None
            else f"cufem_nlp_{next(_NLP_PREFIX_COUNTER)}_"
        )
        self._petsc_options: dict[str, Any] = dict(petsc_options) if petsc_options else {}
        self._applied_option_keys: list[str] = []
        self._coeff_scatters: dict[Any, ForwardScatter] = {}
        self._pmg: PMultigrid | None = None
        self._fieldsplit_pmgs: dict[int, PMultigrid] = {}
        self._pending_fieldsplit_sub_pcs: list[tuple[int, str, str, Any]] = []
        self._fieldsplit_sub_pcs_attached = False
        self.result: SolveResult | None = None
        self.F: Any = F
        self.u: Any = u
        self.P: ufl.Form | None = P
        self._compile_options = copts
        self.problem: Any = None
        self._meshes: list[Any] = []
        self._owns_mesh = False
        self._stream: Any = None

        if self._dry_run:
            self._init_dry_run(
                F=F,
                u=u,
                J=J,
                P=P,
                bcs=bcs,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                mesh_gpu=mesh_gpu,
                copts=copts,
                cache_jacobian_data=cache_jacobian_data,
            )
            self._compile_time: float = time.perf_counter() - t_compile_start
            return

        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64
        self._stream = get_petsc_stream()

        if self._is_nested:
            assert isinstance(F, Sequence) and isinstance(u, Sequence)
            F_list = list(F)
            u_list = list(u)
            spaces = [ui.function_space for ui in u_list]
            self.V: Any = spaces
            n_blocks = len(spaces)
            comm = getattr(spaces[0].mesh, "comm", None)
            self.comm = comm if comm is not None else PETSc.COMM_SELF
            self._bcs_per_block = _route_block_bcs(spaces, bcs)
            self._bcs: list[Any] = [bc for blk in self._bcs_per_block for bc in blk]

            infos = [
                extract_form_data(
                    Fi,
                    V=spaces[i],
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    exclude_coefficients=tuple(u_list),
                    dtype=np_dtype,
                )
                for i, Fi in enumerate(F_list)
            ]
            self._meshes = []
            self._bc_dofs_per_block = [
                extract_bcs(spaces[i], self._bcs_per_block[i], dtype=np_dtype).local_dofs
                for i in range(n_blocks)
            ]
            self._owns_mesh = True
            self._all_coeff_objs = tuple(
                dict.fromkeys(c for inf in infos for c in inf.coeff_arrays)
            )
            self._all_consts_map = {}
            for inf in infos:
                self._all_consts_map.update(inf.constants_map)

            coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
            coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
            for inf in infos:
                coeff_arrays.update(inf.coeff_arrays)
                coeff_dofmaps.update(inf.coeff_dofmaps)

            try:
                for i, V_i in enumerate(spaces):
                    m_i = mesh_for_extracted_forms(
                        V_i,
                        *infos,
                        bcs=self._bcs_per_block[i],
                        scalar_type=st,
                        device_id=device_id,
                    )
                    self._meshes.append(m_i)
                self.mesh_gpu = self._meshes[0]
                self.problem = BlockSNESProblem(
                    F_list,
                    u_list,
                    self._meshes,
                    jacobian_forms=J,
                    comm=self.comm,
                    coeff_arrays=coeff_arrays or None,
                    coeff_dofmaps=coeff_dofmaps or None,
                    constants=self._all_consts_map or None,
                    compile_options=copts,
                )
                self.snes = self.problem.snes
                self.u_vec = self.problem.create_nest_vec()

                self.snes.setOptionsPrefix(self._prefix)
                _apply_newton_opts(self._prefix, self._newton, self.snes, self._applied_option_keys)
                _apply_krylov_opts(self._prefix, self._krylov, self._applied_option_keys)

                pc_obj = self.snes.getKSP().getPC()
                pc_cfg = self._pc_cfg
                if isinstance(pc_cfg, FieldSplit):
                    pc_obj.setType("fieldsplit")
                    field_iss = self.problem.get_fieldsplit_is()
                    if isinstance(pc_cfg.blocks, Mapping):
                        if len(pc_cfg.blocks) != n_blocks:
                            raise ValueError(
                                f"FieldSplit.blocks mapping has {len(pc_cfg.blocks)} entries, "
                                f"expected {n_blocks}."
                            )
                        block_entries = list(pc_cfg.blocks.items())
                    elif len(pc_cfg.blocks) == 0:
                        block_entries = [(str(i), "jacobi") for i in range(n_blocks)]
                    else:
                        if len(pc_cfg.blocks) != n_blocks:
                            raise ValueError(
                                f"FieldSplit.blocks sequence has {len(pc_cfg.blocks)} entries, "
                                f"expected {n_blocks}."
                            )
                        block_entries = [(str(i), spec) for i, spec in enumerate(pc_cfg.blocks)]

                    pc_obj.setFieldSplitIS(
                        *((name, field_iss[i]) for i, (name, _) in enumerate(block_entries))
                    )
                    kind_map = {
                        "additive": PETSc.PC.CompositeType.ADDITIVE,
                        "multiplicative": PETSc.PC.CompositeType.MULTIPLICATIVE,
                        "symmetric_multiplicative": PETSc.PC.CompositeType.SYMMETRIC_MULTIPLICATIVE,
                        "schur": PETSc.PC.CompositeType.SCHUR,
                    }
                    pc_obj.setFieldSplitType(kind_map[pc_cfg.kind.lower()])
                    fs_opts: dict[str, Any] = {}
                    if pc_cfg.schur_fact_type is not None:
                        fs_opts["pc_fieldsplit_schur_fact_type"] = pc_cfg.schur_fact_type
                    if pc_cfg.petsc_options:
                        fs_opts.update(pc_cfg.petsc_options)
                    apply_petsc_options_dict(self._prefix, fs_opts, self._applied_option_keys)

                    for idx, (name, blk_spec) in enumerate(block_entries):
                        sub_prefix = f"{self._prefix}fieldsplit_{name}_"
                        if isinstance(blk_spec, Krylov):
                            blk_pc: Any = "none" if blk_spec.pc is None else blk_spec.pc
                            _apply_krylov_opts(sub_prefix, blk_spec, self._applied_option_keys)
                        elif isinstance(blk_spec, (PMG, BlockJacobi, str)):
                            blk_pc = blk_spec
                            apply_petsc_options_dict(
                                sub_prefix, {"ksp_type": "preonly"}, self._applied_option_keys
                            )
                        else:
                            raise TypeError(
                                f"Unsupported FieldSplit block spec type {type(blk_spec).__name__}."
                            )

                        if isinstance(blk_pc, str):
                            spc_low = blk_pc.lower()
                            sub_pc_opts: dict[str, Any] = {"pc_type": spc_low}
                            if spc_low == "jacobi":
                                sub_pc_opts["pc_jacobi_fixdiagonal"] = "false"
                            apply_petsc_options_dict(
                                sub_prefix, sub_pc_opts, self._applied_option_keys
                            )
                        elif isinstance(blk_pc, PMG):
                            j_ii = J[idx][idx] if J is not None else None
                            diag_form_b: ufl.Form = (
                                j_ii
                                if j_ii is not None
                                else ufl.derivative(F_list[idx], u_list[idx])
                            )
                            pmg_i = build_pmg_for_space(
                                diag_form_b,
                                spaces[idx],
                                self._bcs_per_block[idx],
                                blk_pc,
                                fine_shell=None,
                                cell_tags=cell_tags,
                                facet_tags=facet_tags,
                                compile_options=copts,
                                device_id=self._meshes[idx].device_id,
                            )
                            self._fieldsplit_pmgs[idx] = pmg_i
                            self._pending_fieldsplit_sub_pcs.append((idx, name, "pmg", pmg_i))
                        else:
                            raise TypeError(
                                f"Unsupported FieldSplit sub-PC type {type(blk_pc).__name__}."
                            )
                elif pc_cfg is None or (isinstance(pc_cfg, str) and pc_cfg.lower() == "none"):
                    pc_obj.setType("none")
                elif isinstance(pc_cfg, str) and pc_cfg.lower() == "python":
                    pc_obj.setType("python")
                elif isinstance(pc_cfg, str):
                    pc_low = pc_cfg.lower()
                    sub_opts: dict[str, Any] = {"pc_type": pc_low}
                    if pc_low == "jacobi":
                        sub_opts["pc_jacobi_fixdiagonal"] = "false"
                    apply_petsc_options_dict(self._prefix, sub_opts, self._applied_option_keys)

                # Apply raw user petsc_options LAST so escape hatches always win
                if self._petsc_options:
                    user_opts = dict(self._petsc_options)
                    _disable_jacobi_fixdiag(user_opts)
                    apply_petsc_options_dict(self._prefix, user_opts, self._applied_option_keys)
                self.snes.setFromOptions()
            except Exception:
                self.close()
                raise
            self._compile_time = time.perf_counter() - t_compile_start
            return

        assert isinstance(F, ufl.Form)
        assert not isinstance(u, Sequence)
        u_single: Any = u
        self.V = u_single.function_space
        self._bcs = list(bcs) if bcs is not None else []
        comm = getattr(self.V.mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

        self._info = extract_form_data(
            F,
            V=self.V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u_single,),
            dtype=np_dtype,
        )
        extracted_single = [self._info]
        constants_single: dict[ufl.Constant, Any] = dict(self._info.constants_map)
        if P is not None:
            info_p = extract_form_data(
                P,
                V=self.V,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                exclude_coefficients=(u_single,),
                dtype=np_dtype,
            )
            extracted_single.append(info_p)
            constants_single.update(info_p.constants_map)
        self._single_consts_map: dict[ufl.Constant, Any] = constants_single
        self._all_coeff_objs = tuple(self._info.coeff_arrays.keys())
        self._bc_dofs = extract_bcs(self.V, self._bcs, dtype=np_dtype).local_dofs
        self._owns_mesh = mesh_gpu is None
        self._meshes = []
        if mesh_gpu is None:
            self.mesh_gpu = mesh_for_extracted_forms(
                self.V,
                *extracted_single,
                bcs=self._bcs,
                scalar_type=st,
                device_id=device_id,
            )
        else:
            self.mesh_gpu = mesh_gpu

        try:
            self.problem = SNESProblem(
                F,
                u_single,
                self.mesh_gpu,
                comm=self.comm,
                P=P,
                coeff_arrays=self._info.coeff_arrays or None,
                coeff_dofmaps=self._info.coeff_dofmaps or None,
                constants=constants_single or None,
                compile_options=copts,
                cache_jacobian_data=cache_jacobian_data,
            )
            self.snes = self.problem.snes
            self.u_vec = self.problem.create_vec()

            self.snes.setOptionsPrefix(self._prefix)
            _apply_newton_opts(self._prefix, self._newton, self.snes, self._applied_option_keys)
            _apply_krylov_opts(self._prefix, self._krylov, self._applied_option_keys)

            pc_obj = self.snes.getKSP().getPC()
            pc_cfg = self._pc_cfg
            if isinstance(pc_cfg, str):
                pc_low = pc_cfg.lower()
                if pc_low == "jacobi":
                    apply_petsc_options_dict(
                        self._prefix,
                        {"pc_type": "jacobi", "pc_jacobi_fixdiagonal": "false"},
                        self._applied_option_keys,
                    )
                elif pc_low == "block_jacobi":
                    self.problem.attach_block_jacobi(pc_obj)
                elif pc_low == "none":
                    pc_obj.setType("none")
                elif pc_low == "python":
                    pc_obj.setType("python")
                else:
                    apply_petsc_options_dict(
                        self._prefix, {"pc_type": pc_low}, self._applied_option_keys
                    )
            elif pc_cfg is None:
                pc_obj.setType("none")
            elif isinstance(pc_cfg, BlockJacobi):
                self.problem.attach_block_jacobi(pc_obj)
            elif isinstance(pc_cfg, PMG):
                self._pmg = build_pmg_for_space(
                    P if P is not None else ufl.derivative(F, u_single),
                    self.V,
                    self._bcs,
                    pc_cfg,
                    fine_shell=None,
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    compile_options=copts,
                    device_id=self.mesh_gpu.device_id,
                )
                self._pmg.configure_pc(pc_obj)

            # Apply raw user petsc_options LAST so escape hatches always win
            if self._petsc_options:
                user_opts = dict(self._petsc_options)
                _disable_jacobi_fixdiag(user_opts)
                apply_petsc_options_dict(self._prefix, user_opts, self._applied_option_keys)
            self.snes.setFromOptions()
            if self._pmg is not None and self._petsc_options:
                _refresh_pmg_options(pc_obj, self._pmg)
        except Exception:
            self.close()
            raise
        self._compile_time = time.perf_counter() - t_compile_start

    def _init_dry_run(
        self,
        *,
        F: ufl.Form | Sequence[ufl.Form],
        u: Any | Sequence[Any],
        J: Sequence[Sequence[ufl.Form | None]] | None,
        P: ufl.Form | None,
        bcs: Sequence[Any] | None,
        cell_tags: Any | None,
        facet_tags: Any | None,
        mesh_gpu: MeshGPU | DryRunMesh | None,
        copts: CompileOptions,
        cache_jacobian_data: bool,
    ) -> None:
        kernels: dict[str, DryRunKernelSummary] = {}
        sources: dict[str, str] = {}
        compile_diag = _needs_scalar_diagonal(self._pc_cfg, self._petsc_options)

        if self._is_nested:
            assert isinstance(F, Sequence) and isinstance(u, Sequence)
            F_list = list(F)
            u_list = list(u)
            spaces = [ui.function_space for ui in u_list]
            self.V = spaces
            n_blocks = len(spaces)
            self.comm = getattr(spaces[0].mesh, "comm", None)
            st = _infer_dry_run_scalar_type(spaces[0])
            np_dtype = np.float32 if st == "float32" else np.float64
            st_name: Any = st
            self._bcs_per_block = _route_block_bcs(spaces, bcs)
            self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
            self._bc_dofs_per_block = [
                extract_bcs(spaces[i], self._bcs_per_block[i], dtype=np_dtype).local_dofs
                for i in range(n_blocks)
            ]
            infos = [
                extract_form_data(
                    Fi,
                    V=spaces[i],
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    exclude_coefficients=tuple(u_list),
                    dtype=np_dtype,
                )
                for i, Fi in enumerate(F_list)
            ]
            coeff_arrays: dict[Any, npt.NDArray[Any]] = {}
            constants_map: dict[Any, Any] = {}
            for inf in infos:
                coeff_arrays.update(inf.coeff_arrays)
                constants_map.update(inf.constants_map)
            self._all_coeff_objs = tuple(coeff_arrays.keys())
            self._all_consts_map = constants_map
            self._dry_run_const_objs = tuple(constants_map.keys())
            self._dry_run_const_set = set(self._dry_run_const_objs)
            self._dry_run_const_map = dict(constants_map)
            self._owns_mesh = True

            try:
                for i, V_i in enumerate(spaces):
                    m_i = mesh_for_extracted_forms(
                        V_i, *infos, bcs=self._bcs_per_block[i], scalar_type=st, device="dry_run"
                    )
                    self._meshes.append(m_i)
                self.mesh_gpu = self._meshes[0]
                for c_obj, arr in coeff_arrays.items():
                    self._dry_run_coeff_bufs[c_obj] = _dry_run_coeff_buf(
                        arr, self.mesh_gpu.dtype, label=repr(c_obj)
                    )

                for i, F_i in enumerate(F_list):
                    kr, sr, _ = dry_run_compile_form(
                        f"residual_{i}",
                        F_i,
                        mode="residual",
                        scalar_type=st_name,
                        compile_options=copts,
                    )
                    kernels.update(kr)
                    sources.update(sr)
                    for j in range(n_blocks):
                        j_ij = J[i][j] if J is not None else None
                        jac_form: ufl.Form = (
                            j_ij if j_ij is not None else ufl.derivative(F_i, u_list[j])
                        )
                        kj, sj, _ = dry_run_compile_form(
                            f"jacobian_{i}_{j}_action",
                            jac_form,
                            mode="action",
                            scalar_type=st_name,
                            compile_options=copts,
                        )
                        kernels.update(kj)
                        sources.update(sj)
                        if i == j:
                            kd, sd, _ = dry_run_compile_form(
                                f"jacobian_{i}_{j}_diag",
                                jac_form,
                                mode="diagonal",
                                scalar_type=st_name,
                                compile_options=copts,
                            )
                            kernels.update(kd)
                            sources.update(sd)

                pc_cfg = self._pc_cfg
                if isinstance(pc_cfg, FieldSplit):
                    block_entries = _dry_run_validate_fieldsplit_config(pc_cfg, n_blocks)
                    for idx, (_name, blk_spec) in enumerate(block_entries):
                        blk_pc: Any = (
                            ("none" if blk_spec.pc is None else blk_spec.pc)
                            if isinstance(blk_spec, Krylov)
                            else blk_spec
                        )
                        if isinstance(blk_pc, PMG):
                            j_ii = J[idx][idx] if J is not None else None
                            diag_form_b: ufl.Form = (
                                j_ii
                                if j_ii is not None
                                else ufl.derivative(F_list[idx], u_list[idx])
                            )
                            kpmg, spmg = dry_run_validate_pmg(
                                f"fieldsplit_{idx}_pmg",
                                diag_form_b,
                                spaces[idx],
                                self._bcs_per_block[idx],
                                blk_pc,
                                scalar_type=st_name,
                                cell_tags=cell_tags,
                                facet_tags=facet_tags,
                                compile_options=copts,
                            )
                            kernels.update(kpmg)
                            sources.update(spmg)
                        elif not isinstance(blk_pc, str):
                            raise TypeError(
                                f"Unsupported FieldSplit sub-PC type {type(blk_pc).__name__}."
                            )

                sub_vecs = [
                    DryRunVec(m_i.num_owned_total_dofs, block_size=m_i.block_size, dtype=m_i.dtype)
                    for m_i in self._meshes
                ]
                self.u_vec = DryRunVec(0, dtype=self.mesh_gpu.dtype, sub_vecs=sub_vecs)
                self._dry_run_report = DryRunReport(
                    problem_type="NonlinearProblem[blocked]",
                    scalar_type=self.mesh_gpu.scalar_type,
                    kernels=kernels,
                    sources=sources,
                )
            except Exception:
                self.close()
                raise
            return

        assert isinstance(F, ufl.Form)
        assert not isinstance(u, Sequence)
        u_single: Any = u
        self.V = u_single.function_space
        self._bcs = list(bcs) if bcs is not None else []
        self.comm = getattr(self.V.mesh, "comm", None)
        st = mesh_gpu.scalar_type if mesh_gpu is not None else _infer_dry_run_scalar_type(self.V)
        np_dtype = np.float32 if st == "float32" else np.float64
        st_name = st

        self._info = extract_form_data(
            F,
            V=self.V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u_single,),
            dtype=np_dtype,
        )
        extracted_single = [self._info]
        constants_single: dict[ufl.Constant, Any] = dict(self._info.constants_map)
        if P is not None:
            info_p = extract_form_data(
                P,
                V=self.V,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                exclude_coefficients=(u_single,),
                dtype=np_dtype,
            )
            extracted_single.append(info_p)
            constants_single.update(info_p.constants_map)
        self._single_consts_map = constants_single
        self._dry_run_const_objs = tuple(constants_single.keys())
        self._dry_run_const_set = set(self._dry_run_const_objs)
        self._dry_run_const_map = dict(constants_single)
        self._all_coeff_objs = tuple(self._info.coeff_arrays.keys())
        self._bc_dofs = extract_bcs(self.V, self._bcs, dtype=np_dtype).local_dofs
        self._owns_mesh = mesh_gpu is None
        self.mesh_gpu = (
            mesh_for_extracted_forms(
                self.V, *extracted_single, bcs=self._bcs, scalar_type=st, device="dry_run"
            )
            if mesh_gpu is None
            else mesh_gpu
        )
        for c_obj, arr in self._info.coeff_arrays.items():
            self._dry_run_coeff_bufs[c_obj] = _dry_run_coeff_buf(
                arr, self.mesh_gpu.dtype, label=repr(c_obj)
            )

        try:
            kr, sr, _ = dry_run_compile_form(
                "residual", F, mode="residual", scalar_type=st_name, compile_options=copts
            )
            kernels.update(kr)
            sources.update(sr)
            jac_form_s = ufl.derivative(F, u_single)
            kj, sj, _ = dry_run_compile_form(
                "jacobian_action",
                jac_form_s,
                mode="action",
                scalar_type=st_name,
                compile_options=copts,
                cache_jacobian_data=cache_jacobian_data,
            )
            kernels.update(kj)
            sources.update(sj)
            if compile_diag:
                kd, sd, _ = dry_run_compile_form(
                    "jacobian_diag",
                    jac_form_s,
                    mode="diagonal",
                    scalar_type=st_name,
                    compile_options=copts,
                )
                kernels.update(kd)
                sources.update(sd)
            if P is not None:
                kp, sp, _ = dry_run_compile_form(
                    "p_action",
                    P,
                    mode="action",
                    scalar_type=st_name,
                    compile_options=copts,
                    cache_jacobian_data=cache_jacobian_data,
                )
                kernels.update(kp)
                sources.update(sp)
                if compile_diag:
                    kpd, spd, _ = dry_run_compile_form(
                        "p_diag", P, mode="diagonal", scalar_type=st_name, compile_options=copts
                    )
                    kernels.update(kpd)
                    sources.update(spd)
            target_form = P if P is not None else jac_form_s
            if isinstance(self._pc_cfg, BlockJacobi) or (
                isinstance(self._pc_cfg, str) and self._pc_cfg.lower() == "block_jacobi"
            ):
                kbj, sbj = dry_run_compile_block_jacobi(
                    "p" if P is not None else "jacobian",
                    target_form,
                    self.mesh_gpu.block_size,
                    scalar_type=st_name,
                    compile_options=copts,
                )
                kernels.update(kbj)
                sources.update(sbj)
            elif isinstance(self._pc_cfg, PMG):
                kpmg, spmg = dry_run_validate_pmg(
                    "pmg",
                    target_form,
                    self.V,
                    self._bcs,
                    self._pc_cfg,
                    scalar_type=st_name,
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    compile_options=copts,
                )
                kernels.update(kpmg)
                sources.update(spmg)

            self.u_vec = DryRunVec(
                self.mesh_gpu.num_owned_total_dofs,
                block_size=self.mesh_gpu.block_size,
                dtype=self.mesh_gpu.dtype,
            )
            self._dry_run_report = DryRunReport(
                problem_type="NonlinearProblem",
                scalar_type=self.mesh_gpu.scalar_type,
                kernels=kernels,
                sources=sources,
            )
        except Exception:
            self.close()
            raise

    def _ensure_fieldsplit_sub_pcs(self) -> None:
        if not self._pending_fieldsplit_sub_pcs or self._fieldsplit_sub_pcs_attached:
            return
        self._fieldsplit_sub_pcs_attached = True
        pc_obj = self.snes.getKSP().getPC()
        if str(pc_obj.getType()).lower() != "fieldsplit":
            return
        pc_obj.setUp()
        sub_ksps = pc_obj.getFieldSplitSubKSP()
        for idx, _name, kind, obj in self._pending_fieldsplit_sub_pcs:
            sub_ksp = sub_ksps[idx]
            sub_pc = sub_ksp.getPC()
            if kind == "pmg":
                obj.configure_pc(sub_pc)
            if self._petsc_options:
                user_opts = dict(self._petsc_options)
                _disable_jacobi_fixdiag(user_opts)
                apply_petsc_options_dict(self._prefix, user_opts, self._applied_option_keys)
            sub_ksp.setFromOptions()
            sub_pc.setFromOptions()
            if kind == "pmg":
                _refresh_pmg_options(sub_pc, obj)

    @property
    def snes(self) -> Any:
        if getattr(self, "_dry_run", False):
            raise RuntimeError(
                "NonlinearProblem.snes is not available in dry_run mode (requires PETSc/CUDA)."
            )
        return self._snes

    @snes.setter
    def snes(self, value: Any) -> None:
        self._snes = value

    @property
    def ksp(self) -> Any:
        if getattr(self, "_dry_run", False):
            raise RuntimeError(
                "NonlinearProblem.ksp is not available in dry_run mode (requires PETSc/CUDA)."
            )
        return self.snes.getKSP()

    @property
    def is_dry_run(self) -> bool:
        """Return True if this solver was constructed in ``dry_run`` mode."""
        return bool(getattr(self, "_dry_run", False))

    def dry_run_report(self) -> DryRunReport:
        """Return the :class:`DryRunReport` (only available in ``dry_run`` mode)."""
        if not self.is_dry_run or self._dry_run_report is None:
            raise RuntimeError(
                "NonlinearProblem.dry_run_report() is only available in dry_run mode."
            )
        return self._dry_run_report

    @property
    def pmg(self) -> PMultigrid | None:
        """Return the single-field :class:`PMultigrid` instance, if configured."""
        return self._pmg

    @property
    def fieldsplit_pmgs(self) -> dict[int, PMultigrid]:
        """Return per-block :class:`PMultigrid` instances attached inside ``FieldSplit``."""
        return dict(self._fieldsplit_pmgs)

    @property
    def bcs(self) -> list[Any]:
        return self._bcs

    @bcs.setter
    def bcs(self, value: Sequence[Any]) -> None:
        self.update_bcs(value)

    def solution_vec(self, block: int | None = None) -> Any:
        """Return the live GPU PETSc solution vector (or sub-vector for ``block``)."""
        if self._is_nested:
            if block is None:
                return self.u_vec
            return self.u_vec.getNestSubVecs()[block]
        if block is not None:
            raise ValueError("`block` must be None for single-field NonlinearProblem.")
        return self.u_vec

    def coefficient_buffer(self, coeff: Any) -> Any:
        """Return the persistent GPU ``Buffer`` backing auxiliary coefficient ``coeff``."""
        if getattr(self, "_dry_run", False):
            if coeff not in self._dry_run_coeff_bufs:
                raise KeyError(f"Coefficient {coeff!r} has no backing dry_run buffer.")
            return self._dry_run_coeff_bufs[coeff]
        return self.problem.get_coefficient_buffer(coeff)

    def sync_to_device(self) -> int:
        """Upload host ``self.u`` into live GPU ``self.u_vec``, returning bytes transferred."""
        if getattr(self, "_dry_run", False):
            return 0
        itemsize = self.mesh_gpu.dtype.itemsize
        if self._is_nested:
            sub_vecs = self.u_vec.getNestSubVecs()
            total = 0
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                function_to_cuda_vec(ui, vi)
                total += _function_owned_nbytes(ui, itemsize)
            return total
        function_to_cuda_vec(self.u, self.u_vec)
        return _function_owned_nbytes(self.u, itemsize)

    def sync_to_host(self) -> int:
        """Download live GPU ``self.u_vec`` into host ``self.u``, returning bytes transferred."""
        if getattr(self, "_dry_run", False):
            return 0
        itemsize = self.mesh_gpu.dtype.itemsize
        if self._is_nested:
            sub_vecs = self.u_vec.getNestSubVecs()
            total = 0
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                cuda_vec_to_function(vi, ui, scatter_forward=True)
                total += _function_owned_nbytes(ui, itemsize)
            return total
        cuda_vec_to_function(self.u_vec, self.u, scatter_forward=True)
        return _function_owned_nbytes(self.u, itemsize)

    def mark_coefficients_dirty(self) -> None:
        """Notify PETSc Jacobian/PC operators that GPU coefficients changed."""
        if getattr(self, "_dry_run", False):
            return
        self.problem.mark_coefficients_dirty()

    def get_fieldsplit_is(self) -> tuple[Any, ...]:
        """Return PETSc ``IS`` tuple for ``PCFIELDSPLIT`` (nested problems only)."""
        if not self._is_nested:
            raise TypeError("get_fieldsplit_is() is only available for nested NonlinearProblem.")
        if getattr(self, "_dry_run", False):
            raise RuntimeError(
                "NonlinearProblem.get_fieldsplit_is() is not available in dry_run mode "
                "(requires PETSc/CUDA)."
            )
        return tuple(self.problem.get_fieldsplit_is())

    def set_update(self, callback: Callable[[Any, int], None] | None) -> None:
        """Register a PETSc ``SNESSetUpdate`` callback invoked before each Newton iteration."""
        _validate_callback(callback, name="set_update")
        if getattr(self, "_dry_run", False):
            self._update_cb = callback
            return
        self.problem.set_update(callback)

    def update_coefficients(
        self,
        values: Mapping[Any, Any] | Iterable[Any] | None = None,
    ) -> None:
        """Update auxiliary coefficients in-place on GPU (host arrays, Functions, or GPU vecs)."""
        if getattr(self, "_dry_run", False):
            if values is None:
                pairs_dr: list[tuple[Any, Any]] = [(c, c) for c in self._all_coeff_objs]
            elif isinstance(values, Mapping):
                pairs_dr = list(values.items())
            else:
                pairs_dr = [(c, c) for c in values]
            for c, val in pairs_dr:
                buf = self._dry_run_coeff_bufs.get(c)
                if buf is None:
                    continue
                _validate_dry_run_coeff_value(
                    c, val, int(buf.size), self.mesh_gpu.dtype, label="coefficient"
                )
            return

        is_dist = comm_size(self.comm) > 1
        if values is None:
            pairs: list[tuple[Any, Any]] = [(c, c) for c in self._all_coeff_objs]
        elif isinstance(values, Mapping):
            pairs = list(values.items())
        else:
            pairs = [(c, c) for c in values]

        for c, val in pairs:
            if c not in self.problem._coeff_bufs_by_obj:
                continue
            if _is_dolfinx_function(val):
                if is_dist and hasattr(val.x, "scatter_forward"):
                    val.x.scatter_forward()
                upload_val: Any = np.ascontiguousarray(val.x.array, dtype=self.mesh_gpu.dtype)
            else:
                upload_val = _scatter_coeff_vec_if_needed(
                    self._coeff_scatters, c, val, self.comm, self.mesh_gpu.device_id
                )
            self.problem.update_coefficient(c, upload_val, sync=False)
        self._stream.sync()

    def update_constants(self, values: Mapping[Any, Any] | None = None) -> None:
        """Update DOLFINx/UFL ``Constant`` values in-place across residual/Jacobian."""
        if getattr(self, "_dry_run", False):
            if values is None:
                for c in self._dry_run_const_objs:
                    if hasattr(c, "value"):
                        self._dry_run_const_map[c] = np.asarray(
                            c.value, dtype=self.mesh_gpu.dtype
                        ).ravel()
            else:
                for k, v in values.items():
                    if k not in self._dry_run_const_set:
                        raise KeyError(f"Constant {k!r} is not part of the compiled form.")
                    self._dry_run_const_map[k] = np.asarray(v, dtype=self.mesh_gpu.dtype).ravel()
            if self._dry_run_const_objs:
                pack_form_constants(
                    self._dry_run_const_objs,
                    dtype=self.mesh_gpu.dtype,
                    overrides=self._dry_run_const_map,
                )
            return

        cmap = self._all_consts_map if self._is_nested else self._single_consts_map
        if not cmap and values is None:
            return
        if values is None:
            updated = {
                c: np.asarray(getattr(c, "value"), dtype=self.mesh_gpu.dtype).ravel()  # noqa: B009
                for c in cmap
            }
        else:
            updated = {
                k: np.asarray(v, dtype=self.mesh_gpu.dtype).ravel() for k, v in values.items()
            }
        self.problem.update_constants(updated, sync=True)

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Update Dirichlet BC values in-place, or rebuild GPU BC masks if DOFs changed."""
        if getattr(self, "_dry_run", False):
            if self._is_nested:
                if bcs is not None:
                    self._bcs_per_block = _route_block_bcs(self.V, bcs)
                    self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
                for i in range(len(self.V)):
                    bc_data = extract_bcs(
                        self.V[i], self._bcs_per_block[i], dtype=self._meshes[i].dtype
                    )
                    self._bc_dofs_per_block[i] = bc_data.local_dofs
                    self._meshes[i].set_bcs(
                        bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                        bc_data.values,
                    )
                return
            if bcs is not None:
                self._bcs = list(bcs)
            bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
            )
            return

        if self._is_nested:
            if bcs is not None:
                self._bcs_per_block = _route_block_bcs(self.V, bcs)
                self._bcs = [bc for blk in self._bcs_per_block for bc in blk]
            bc_datas = [
                extract_bcs(self.V[i], self._bcs_per_block[i], dtype=self._meshes[i].dtype)
                for i in range(len(self.V))
            ]
            local_changed = any(
                not np.array_equal(bc_datas[i].local_dofs, self._bc_dofs_per_block[i])
                for i in range(len(self.V))
            )
            halos = self.problem._halos
            any_changed = (
                halos[0].allreduce_any(local_changed) if halos[0] is not None else local_changed
            )
            if any_changed:
                for i, bc_data in enumerate(bc_datas):
                    self._bc_dofs_per_block[i] = bc_data.local_dofs
                    self._meshes[i].set_bcs(
                        bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                        bc_data.values,
                        stream=self._stream,
                    )
                self.problem.refresh_bcs()
                for i, bc_data in enumerate(bc_datas):
                    if bc_data.values is not None:
                        self.problem._bc_states[i].sync_mesh_values(bc_data.values)
                self._stream.sync()
                return
            for i, bc_data in enumerate(bc_datas):
                if bc_data.values is not None and self._meshes[i].num_bc_dofs > 0:
                    self._meshes[i].set_bc_values(bc_data.values, stream=self._stream)
                    self.problem._bc_states[i].sync_mesh_values(bc_data.values)
            self.problem.mark_coefficients_dirty()
            self._stream.sync()
            return

        if bcs is not None:
            self._bcs = list(bcs)
        bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
        local_changed = not np.array_equal(bc_data.local_dofs, self._bc_dofs)
        halo = self.problem._halo
        any_changed = halo.allreduce_any(local_changed) if halo is not None else local_changed
        if any_changed:
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
                stream=self._stream,
            )
            self.problem.refresh_bcs()
            if bc_data.values is not None:
                self.problem._bc_state.sync_mesh_values(bc_data.values)
            self._stream.sync()
            return
        if bc_data.values is not None and self.mesh_gpu.num_bc_dofs > 0:
            self.mesh_gpu.set_bc_values(bc_data.values, stream=self._stream)
            self.problem._bc_state.sync_mesh_values(bc_data.values)
            self.problem.mark_coefficients_dirty()
            self._stream.sync()

    def solve(
        self,
        *,
        sync: bool = True,
        check_convergence: bool = True,
    ) -> Any:
        """Solve ``F(u; v) = 0`` on GPU and return ``self.u`` (populating ``self.result``)."""
        if getattr(self, "_dry_run", False):
            self.result = SolveResult(
                converged=True,
                reason=0,
                iterations=0,
                solve_time=0.0,
                compile_time=self._compile_time,
                residual_norm=0.0,
                linear_iterations=0,
                nonlinear_iterations=0,
                h2d_bytes=0,
                d2h_bytes=0,
                dry_run=True,
            )
            if check_convergence:
                self.result.raise_for_status()
            return self.u

        h2d_bytes = self.sync_to_device() if sync else 0
        self.problem.apply_bc_to_vec(self.u_vec)
        self._ensure_fieldsplit_sub_pcs()

        t0 = time.perf_counter()
        self.snes.solve(None, self.u_vec)
        solve_time = time.perf_counter() - t0

        reason = int(self.snes.getConvergedReason())
        iterations = int(self.snes.getIterationNumber())
        linear_iterations = int(self.snes.getLinearSolveIterations())
        residual_norm: float | None
        try:
            residual_norm = float(self.snes.getFunctionNorm())
        except Exception:
            residual_norm = None

        d2h_bytes = self.sync_to_host() if sync else 0

        self.result = SolveResult(
            converged=reason > 0,
            reason=reason,
            iterations=iterations,
            solve_time=solve_time,
            compile_time=self._compile_time,
            residual_norm=residual_norm,
            linear_iterations=linear_iterations,
            nonlinear_iterations=iterations,
            h2d_bytes=h2d_bytes,
            d2h_bytes=d2h_bytes,
        )
        if check_convergence:
            self.result.raise_for_status()
        return self.u

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` across SNES and PMG kernels."""
        if getattr(self, "_dry_run", False):
            return {}
        stats: dict[str, KernelStats] = dict(self.problem.kernel_stats())
        if self._pmg is not None:
            for k, v in self._pmg.kernel_stats().items():
                stats[f"pmg_{k}"] = v
        for idx, pmg_i in self._fieldsplit_pmgs.items():
            for k, v in pmg_i.kernel_stats().items():
                stats[f"fieldsplit_{idx}_pmg_{k}"] = v
        return stats

    def close(self) -> None:
        """Idempotently release PETSc SNES/Vecs, PMGs, scatters, buffers, and owned meshes."""
        if self._closed:
            return
        self._closed = True
        clear_petsc_options_keys(self._applied_option_keys)
        for sc in self._coeff_scatters.values():
            sc.close()
        self._coeff_scatters.clear()
        if self._pmg is not None:
            self._pmg.close()
            self._pmg = None
        for pmg_i in self._fieldsplit_pmgs.values():
            pmg_i.close()
        self._fieldsplit_pmgs.clear()
        u_vec = getattr(self, "u_vec", None)
        if u_vec is not None:
            u_vec.destroy()
        prob = getattr(self, "problem", None)
        if prob is not None:
            prob.close()
        if self._is_nested:
            for m in self._meshes:
                m.close()
            self._meshes.clear()
        elif self._owns_mesh and hasattr(self, "mesh_gpu"):
            self.mesh_gpu.close()

    def __enter__(self) -> NonlinearProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def block_mat_shell(
    a: ufl.Form | Sequence[Sequence[ufl.Form | None]],
    spaces: Sequence[Any],
    *,
    P: ufl.Form | Sequence[Sequence[ufl.Form | None]] | None = None,
    bcs: Sequence[Any] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
) -> BlockMatShell:
    """Build a GPU-resident mixed-space ``BlockMatShell`` (PETSc ``MatNest``) from DOLFINx."""
    assert_cuda_mode("block_mat_shell")
    if not spaces:
        raise ValueError("spaces must be a non-empty sequence of DOLFINx FunctionSpaces.")
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    comm = getattr(spaces[0].mesh, "comm", None)

    bcs_per_block = _route_block_bcs(spaces, bcs)
    infos: list[ExtractedFormData] = []
    if isinstance(a, Sequence) and not isinstance(a, (str, bytes)):
        for i, row in enumerate(a):
            for f_ij in row:
                if f_ij is not None:
                    infos.append(
                        extract_form_data(
                            f_ij,
                            V=spaces[i],
                            cell_tags=cell_tags,
                            facet_tags=facet_tags,
                            dtype=np_dtype,
                        )
                    )
    else:
        infos.append(
            extract_form_data(
                a, V=spaces[0], cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
            )
        )
    if P is not None:
        if isinstance(P, Sequence) and not isinstance(P, (str, bytes)):
            for i, row in enumerate(P):
                for f_ij in row:
                    if f_ij is not None:
                        infos.append(
                            extract_form_data(
                                f_ij,
                                V=spaces[i],
                                cell_tags=cell_tags,
                                facet_tags=facet_tags,
                                dtype=np_dtype,
                            )
                        )
        else:
            infos.append(
                extract_form_data(
                    P, V=spaces[0], cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
                )
            )

    coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
    coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
    constants_map: dict[ufl.Constant, Any] = {}
    for inf in infos:
        coeff_arrays.update(inf.coeff_arrays)
        coeff_dofmaps.update(inf.coeff_dofmaps)
        constants_map.update(inf.constants_map)

    _, _, _, needs_int, _, _, int_sd = merge_mesh_requirements(*infos)
    topology = spaces[0].mesh.topology
    tdim = int(topology.dim)
    cell_imap = topology.index_map(tdim)
    n_owned_cells = int(cell_imap.size_local)
    n_ghost_cells = int(cell_imap.num_ghosts)
    n_slice_cells = (n_owned_cells + n_ghost_cells) if (needs_int or int_sd) else n_owned_cells
    for c_obj in coeff_arrays:
        if c_obj in coeff_dofmaps:
            continue
        V_c = getattr(c_obj, "function_space", None)
        if V_c is not None and any(V_c is not V_i for V_i in spaces):
            coeff_dofmaps[c_obj] = np.ascontiguousarray(
                V_c.dofmap.list[:n_slice_cells], dtype=np.int32
            )

    meshes: list[MeshGPU] = []
    try:
        for i, V_i in enumerate(spaces):
            m_i = mesh_for_extracted_forms(
                V_i, *infos, bcs=bcs_per_block[i], scalar_type=st, device_id=device_id
            )
            meshes.append(m_i)

        bshell = BlockMatShell(
            a,
            meshes,
            comm=comm,
            coeff_arrays=coeff_arrays or None,
            coeff_dofmaps=coeff_dofmaps or None,
            constants=constants_map or None,
            P=P,
            compile_options=compile_options or CompileOptions(),
            owned_meshes=meshes,
        )
    except Exception:
        for m in meshes:
            m.close()
        raise

    return bshell


class TransientProblem:
    """DOLFINx-idiomatic context manager for GPU-resident implicit/IMEX PETSc ``TS`` solves.

    Solves ``F(t, u, u_dot; v) = G(t, u; v)`` on GPU using ``TSProblem`` with typed
    time-integration/Newton/Krylov/PC configs, ``SolveResult`` telemetry, and optional
    post-construction ``pre_step``/``post_step``/``monitor`` callbacks.
    """

    def __init__(
        self,
        F: ufl.Form | Sequence[ufl.Form],
        u: Any | Sequence[Any],
        u_dot: Any | Sequence[Any],
        *,
        G: ufl.Form | None = None,
        P: ufl.Form | None = None,
        shift_constant: ufl.Constant | None = None,
        time_constant: ufl.Constant | None = None,
        bcs: Sequence[Any] | None = None,
        g_bc_fn: Callable[[float], npt.NDArray[Any]] | None = None,
        bc_updater: Callable[[float, Any, Any], None] | None = None,
        method: str | TimeMethod = "bdf2",
        solver: str | Newton = "newtonls",
        linear_solver: str | Krylov = "gmres",
        pc: PCConfig | str | None = _UNSET,
        pre_step: Callable[[Any], None] | None = None,
        post_step: Callable[[Any], None] | None = None,
        monitor: Callable[[Any, int, float, Any], None] | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        petsc_options_prefix: str | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        mesh_gpu: MeshGPU | DryRunMesh | None = None,
        compile_options: CompileOptions | None = None,
        autotune: bool = False,
        cache_jacobian_data: bool = False,
        validate: bool = True,
        device_id: int | None = None,
        device: DeviceMode | None = None,
    ) -> None:
        t_compile_start = time.perf_counter()

        # Fail-fast validation BEFORE any PETSc / CUDA initialization
        if (
            (isinstance(F, Sequence) and not isinstance(F, (str, bytes)))
            or (isinstance(u, Sequence) and not isinstance(u, (str, bytes)))
            or (isinstance(u_dot, Sequence) and not isinstance(u_dot, (str, bytes)))
        ):
            raise NotImplementedError(
                "Blocked/multi-field TransientProblem (BlockTSProblem) is not yet implemented; "
                "use single-field TransientProblem or time-step a blocked NonlinearProblem."
            )

        self._method = normalize_time_method(method)
        self._newton = normalize_newton(solver)
        self._krylov, self._pc_cfg = resolve_krylov_and_pc(linear_solver, pc, default_pc="jacobi")
        if isinstance(self._pc_cfg, FieldSplit):
            raise ValueError(
                "FieldSplit preconditioner is not supported for single-field TransientProblem."
            )
        if validate:
            validate_solver_pc_compatibility(
                self._krylov,
                self._pc_cfg,
                is_matrix_free=True,
                petsc_options=petsc_options,
            )
        assert isinstance(F, ufl.Form)
        if isinstance(self._pc_cfg, PMG):
            if P is not None:
                _validate_nonlinear_pmg_form(
                    P,
                    u.function_space,
                    (u, u_dot),
                    self._pc_cfg,
                    context="TransientProblem",
                )
            else:
                du = ufl.TrialFunction(u.function_space)
                shifted_jac = ufl.derivative(F, u, du) + ufl.derivative(F, u_dot, du)
                _validate_nonlinear_pmg_form(
                    shifted_jac,
                    u.function_space,
                    (u, u_dot),
                    self._pc_cfg,
                    context="TransientProblem",
                )

        resolved_mode = resolve_device_mode(device, mesh_gpu=mesh_gpu)
        self._dry_run: bool = resolved_mode == "dry_run"
        self._dry_run_report: DryRunReport | None = None
        self._dry_run_coeff_bufs: dict[Any, DryRunBuffer] = {}
        self._dry_run_const_objs: tuple[Any, ...] = ()
        self._dry_run_const_set: set[Any] = set()
        self._dry_run_const_map: dict[Any, npt.NDArray[Any]] = {}
        self._ts: Any = None
        self._snes: Any = None
        self._ksp: Any = None
        self._shift: float = 1.0
        self._shift_const: ufl.Constant | None = None
        self._pre_step_cb: Callable[[Any], None] | None = None
        self._post_step_cb: Callable[[Any], None] | None = None
        self._monitor_cb: Callable[[Any, int, float, Any], None] | None = None
        copts = compile_options or CompileOptions()

        self.F: ufl.Form = F
        self.G: ufl.Form | None = G
        self.P: ufl.Form | None = P
        self.u: Any = u
        self.u_dot: Any = u_dot
        self.V: Any = u.function_space
        self._bcs: list[Any] = list(bcs) if bcs is not None else []
        self._closed = False
        self._prefix = (
            petsc_options_prefix
            if petsc_options_prefix is not None
            else f"cufem_tp_{next(_TP_PREFIX_COUNTER)}_"
        )
        self._petsc_options: dict[str, Any] = dict(petsc_options) if petsc_options else {}
        self._applied_option_keys: list[str] = []
        self._coeff_scatters: dict[Any, ForwardScatter] = {}
        self._pmg: PMultigrid | None = None
        self.result: SolveResult | None = None
        self._compile_options = copts
        self.problem: Any = None

        if self._dry_run:
            self.comm = getattr(self.V.mesh, "comm", None)
            self._init_dry_run(
                F=F,
                u=u,
                u_dot=u_dot,
                G=G,
                P=P,
                shift_constant=shift_constant,
                time_constant=time_constant,
                pre_step=pre_step,
                post_step=post_step,
                monitor=monitor,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                mesh_gpu=mesh_gpu,
                copts=copts,
                cache_jacobian_data=cache_jacobian_data,
            )
            self._compile_time: float = time.perf_counter() - t_compile_start
            return

        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64
        comm = getattr(self.V.mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF
        self._stream = get_petsc_stream()

        info_if = extract_form_data(
            F,
            V=self.V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u, u_dot),
            dtype=np_dtype,
        )
        extracted_list = [info_if]
        coeff_arrays: dict[Any, npt.NDArray[Any]] = dict(info_if.coeff_arrays)
        coeff_dofmaps: dict[Any, npt.NDArray[Any]] = dict(info_if.coeff_dofmaps)
        constants_map: dict[ufl.Constant, Any] = dict(info_if.constants_map)

        if G is not None:
            info_rhs = extract_form_data(
                G,
                V=self.V,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                exclude_coefficients=(u, u_dot),
                dtype=np_dtype,
            )
            extracted_list.append(info_rhs)
            coeff_arrays.update(info_rhs.coeff_arrays)
            coeff_dofmaps.update(info_rhs.coeff_dofmaps)
            constants_map.update(info_rhs.constants_map)

        if P is not None:
            info_p = extract_form_data(
                P,
                V=self.V,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                exclude_coefficients=(u, u_dot),
                dtype=np_dtype,
            )
            extracted_list.append(info_p)
            coeff_arrays.update(info_p.coeff_arrays)
            coeff_dofmaps.update(info_p.coeff_dofmaps)
            constants_map.update(info_p.constants_map)

        self._all_coeff_objs: tuple[Any, ...] = tuple(coeff_arrays.keys())
        self._consts_map: dict[ufl.Constant, Any] = constants_map
        self._bc_dofs = extract_bcs(self.V, self._bcs, dtype=np_dtype).local_dofs
        self._owns_mesh = mesh_gpu is None
        if mesh_gpu is None:
            self.mesh_gpu = mesh_for_extracted_forms(
                self.V,
                *extracted_list,
                bcs=self._bcs,
                scalar_type=st,
                device_id=device_id,
            )
        else:
            self.mesh_gpu = mesh_gpu

        try:
            self.problem = TSProblem(
                F,
                u,
                u_dot,
                self.mesh_gpu,
                rhs_form=G,
                P=P,
                shift_constant=shift_constant,
                time_constant=time_constant,
                comm=self.comm,
                g_bc_fn=g_bc_fn,
                bc_updater=bc_updater,
                coeff_arrays=coeff_arrays or None,
                coeff_dofmaps=coeff_dofmaps or None,
                constants=constants_map or None,
                ts_type=self._method.method,
                bdf_order=self._method.order if self._method.order is not None else 2,
                adapt_type=self._method.adapt,
                petsc_options_prefix=self._prefix,
                compile_options=copts,
                autotune=autotune,
                cache_jacobian_data=cache_jacobian_data,
            )
            # Track option keys set by TSProblem so close() cleans up everything uniformly
            for key in self.problem._set_option_keys:
                if key not in self._applied_option_keys:
                    self._applied_option_keys.append(key)
            self.problem._set_option_keys.clear()

            self.ts = self.problem.ts
            self.snes = self.problem.snes
            self.ksp = self.problem.ksp
            self.u_vec = self.problem.create_vec()

            if self._method.petsc_options:
                apply_petsc_options_dict(
                    self._prefix, self._method.petsc_options, self._applied_option_keys
                )
            _apply_newton_opts(self._prefix, self._newton, self.snes, self._applied_option_keys)
            _apply_krylov_opts(self._prefix, self._krylov, self._applied_option_keys)

            pc_obj = self.ksp.getPC()
            pc_cfg = self._pc_cfg
            if isinstance(pc_cfg, str):
                pc_low = pc_cfg.lower()
                if pc_low == "jacobi":
                    apply_petsc_options_dict(
                        self._prefix,
                        {"pc_type": "jacobi", "pc_jacobi_fixdiagonal": "false"},
                        self._applied_option_keys,
                    )
                elif pc_low == "block_jacobi":
                    self.problem.attach_block_jacobi(pc_obj)
                elif pc_low == "none":
                    pc_obj.setType("none")
                elif pc_low == "python":
                    pc_obj.setType("python")
                else:
                    apply_petsc_options_dict(
                        self._prefix, {"pc_type": pc_low}, self._applied_option_keys
                    )
            elif pc_cfg is None:
                pc_obj.setType("none")
            elif isinstance(pc_cfg, BlockJacobi):
                self.problem.attach_block_jacobi(pc_obj)
            elif isinstance(pc_cfg, PMG):
                du = ufl.TrialFunction(self.V)
                pmg_form = (
                    P if P is not None else ufl.derivative(F, u, du) + ufl.derivative(F, u_dot, du)
                )
                self._pmg = build_pmg_for_space(
                    pmg_form,
                    self.V,
                    self._bcs,
                    pc_cfg,
                    fine_shell=None,
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    compile_options=copts,
                    device_id=self.mesh_gpu.device_id,
                )
                self._pmg.configure_pc(pc_obj)

            # Apply raw user petsc_options LAST so escape hatches always win
            if self._petsc_options:
                user_opts = dict(self._petsc_options)
                _disable_jacobi_fixdiag(user_opts)
                apply_petsc_options_dict(self._prefix, user_opts, self._applied_option_keys)
            self.ts.setFromOptions()
            if self._pmg is not None and self._petsc_options:
                _refresh_pmg_options(pc_obj, self._pmg)

            if pre_step is not None:
                self.set_pre_step(pre_step)
            if post_step is not None:
                self.set_post_step(post_step)
            if monitor is not None:
                self.set_monitor(monitor)
        except Exception:
            self.close()
            raise

        self._compile_time = time.perf_counter() - t_compile_start

    def _init_dry_run(
        self,
        *,
        F: ufl.Form,
        u: Any,
        u_dot: Any,
        G: ufl.Form | None,
        P: ufl.Form | None,
        shift_constant: ufl.Constant | None,
        time_constant: ufl.Constant | None,
        pre_step: Callable[[Any], None] | None,
        post_step: Callable[[Any], None] | None,
        monitor: Callable[[Any, int, float, Any], None] | None,
        cell_tags: Any | None,
        facet_tags: Any | None,
        mesh_gpu: MeshGPU | DryRunMesh | None,
        copts: CompileOptions,
        cache_jacobian_data: bool,
    ) -> None:
        st = mesh_gpu.scalar_type if mesh_gpu is not None else _infer_dry_run_scalar_type(self.V)
        np_dtype = np.float32 if st == "float32" else np.float64
        st_name: Any = st

        info_if = extract_form_data(
            F,
            V=self.V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u, u_dot),
            dtype=np_dtype,
        )
        extracted_list = [info_if]
        coeff_arrays: dict[Any, npt.NDArray[Any]] = dict(info_if.coeff_arrays)
        constants_map: dict[ufl.Constant, Any] = dict(info_if.constants_map)

        if G is not None:
            info_rhs = extract_form_data(
                G,
                V=self.V,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                exclude_coefficients=(u, u_dot),
                dtype=np_dtype,
            )
            extracted_list.append(info_rhs)
            coeff_arrays.update(info_rhs.coeff_arrays)
            constants_map.update(info_rhs.constants_map)

        if P is not None:
            info_p = extract_form_data(
                P,
                V=self.V,
                cell_tags=cell_tags,
                facet_tags=facet_tags,
                exclude_coefficients=(u, u_dot),
                dtype=np_dtype,
            )
            extracted_list.append(info_p)
            coeff_arrays.update(info_p.coeff_arrays)
            constants_map.update(info_p.constants_map)

        self._all_coeff_objs = tuple(coeff_arrays.keys())
        self._consts_map = constants_map
        self._dry_run_const_objs = tuple(constants_map.keys())
        self._dry_run_const_set = set(self._dry_run_const_objs)
        self._dry_run_const_map = dict(constants_map)
        self._bc_dofs = extract_bcs(self.V, self._bcs, dtype=np_dtype).local_dofs
        self._owns_mesh = mesh_gpu is None
        self.mesh_gpu = (
            mesh_for_extracted_forms(
                self.V, *extracted_list, bcs=self._bcs, scalar_type=st, device="dry_run"
            )
            if mesh_gpu is None
            else mesh_gpu
        )
        for c_obj, arr in coeff_arrays.items():
            self._dry_run_coeff_bufs[c_obj] = _dry_run_coeff_buf(
                arr, self.mesh_gpu.dtype, label=repr(c_obj)
            )

        domains = F.ufl_domains()
        if not domains:
            raise ValueError("ifunction_form has no UFL domain.")
        self._shift_const = (
            shift_constant if shift_constant is not None else ufl.Constant(domains[0])
        )
        self._shift = 1.0
        if time_constant is not None and time_constant not in self._dry_run_const_set:
            self._dry_run_const_set.add(time_constant)
        if self._shift_const not in self._dry_run_const_set:
            self._dry_run_const_set.add(self._shift_const)

        kernels: dict[str, DryRunKernelSummary] = {}
        sources: dict[str, str] = {}
        compile_diag = _needs_scalar_diagonal(self._pc_cfg, self._petsc_options)
        try:
            kif, sif, _ = dry_run_compile_form(
                "ifunction", F, mode="residual", scalar_type=st_name, compile_options=copts
            )
            kernels.update(kif)
            sources.update(sif)

            d_u = ufl.TrialFunction(self.V)
            ijac_form = ufl.derivative(F, u, d_u) + self._shift_const * ufl.derivative(
                F, u_dot, d_u
            )
            kij, sij, _ = dry_run_compile_form(
                "ijacobian_action",
                ijac_form,
                mode="action",
                scalar_type=st_name,
                compile_options=copts,
                cache_jacobian_data=cache_jacobian_data,
            )
            kernels.update(kij)
            sources.update(sij)
            if compile_diag:
                kijd, sijd, _ = dry_run_compile_form(
                    "ijacobian_diag",
                    ijac_form,
                    mode="diagonal",
                    scalar_type=st_name,
                    compile_options=copts,
                )
                kernels.update(kijd)
                sources.update(sijd)

            if G is not None:
                kg, sg, _ = dry_run_compile_form(
                    "rhs", G, mode="residual", scalar_type=st_name, compile_options=copts
                )
                kernels.update(kg)
                sources.update(sg)

            if P is not None:
                kp, sp, _ = dry_run_compile_form(
                    "p_action",
                    P,
                    mode="action",
                    scalar_type=st_name,
                    compile_options=copts,
                    cache_jacobian_data=cache_jacobian_data,
                )
                kernels.update(kp)
                sources.update(sp)
                if compile_diag:
                    kpd, spd, _ = dry_run_compile_form(
                        "p_diag", P, mode="diagonal", scalar_type=st_name, compile_options=copts
                    )
                    kernels.update(kpd)
                    sources.update(spd)

            target_form = P if P is not None else ijac_form
            if isinstance(self._pc_cfg, BlockJacobi) or (
                isinstance(self._pc_cfg, str) and self._pc_cfg.lower() == "block_jacobi"
            ):
                kbj, sbj = dry_run_compile_block_jacobi(
                    "p" if P is not None else "ijacobian",
                    target_form,
                    self.mesh_gpu.block_size,
                    scalar_type=st_name,
                    compile_options=copts,
                )
                kernels.update(kbj)
                sources.update(sbj)
            elif isinstance(self._pc_cfg, PMG):
                kpmg, spmg = dry_run_validate_pmg(
                    "pmg",
                    target_form,
                    self.V,
                    self._bcs,
                    self._pc_cfg,
                    scalar_type=st_name,
                    cell_tags=cell_tags,
                    facet_tags=facet_tags,
                    compile_options=copts,
                )
                kernels.update(kpmg)
                sources.update(spmg)

            self.u_vec = DryRunVec(
                self.mesh_gpu.num_owned_total_dofs,
                block_size=self.mesh_gpu.block_size,
                dtype=self.mesh_gpu.dtype,
            )
            if pre_step is not None:
                self.set_pre_step(pre_step)
            if post_step is not None:
                self.set_post_step(post_step)
            if monitor is not None:
                self.set_monitor(monitor)

            self._dry_run_report = DryRunReport(
                problem_type="TransientProblem",
                scalar_type=self.mesh_gpu.scalar_type,
                kernels=kernels,
                sources=sources,
            )
        except Exception:
            self.close()
            raise

    @property
    def ts(self) -> Any:
        if getattr(self, "_dry_run", False):
            raise RuntimeError(
                "TransientProblem.ts is not available in dry_run mode (requires PETSc/CUDA)."
            )
        return self._ts

    @ts.setter
    def ts(self, value: Any) -> None:
        self._ts = value

    @property
    def snes(self) -> Any:
        if getattr(self, "_dry_run", False):
            raise RuntimeError(
                "TransientProblem.snes is not available in dry_run mode (requires PETSc/CUDA)."
            )
        return self._snes

    @snes.setter
    def snes(self, value: Any) -> None:
        self._snes = value

    @property
    def ksp(self) -> Any:
        if getattr(self, "_dry_run", False):
            raise RuntimeError(
                "TransientProblem.ksp is not available in dry_run mode (requires PETSc/CUDA)."
            )
        return self._ksp

    @ksp.setter
    def ksp(self, value: Any) -> None:
        self._ksp = value

    @property
    def is_dry_run(self) -> bool:
        """Return True if this solver was constructed in ``dry_run`` mode."""
        return bool(getattr(self, "_dry_run", False))

    def dry_run_report(self) -> DryRunReport:
        """Return the :class:`DryRunReport` (only available in ``dry_run`` mode)."""
        if not self.is_dry_run or self._dry_run_report is None:
            raise RuntimeError(
                "TransientProblem.dry_run_report() is only available in dry_run mode."
            )
        return self._dry_run_report

    @property
    def shift(self) -> float:
        """Return the latest PETSc ``TS`` shift ``a`` in ``dF/du + a * dF/du_dot``."""
        if getattr(self, "_dry_run", False):
            return float(self._shift)
        return float(self.problem.shift)

    @property
    def shift_constant(self) -> ufl.Constant:
        """Return the UFL ``Constant`` bound to PETSc's ``TS`` shift."""
        if getattr(self, "_dry_run", False):
            assert self._shift_const is not None
            return self._shift_const
        sc: ufl.Constant = self.problem.shift_constant
        return sc

    @property
    def pmg(self) -> PMultigrid | None:
        """Return the :class:`PMultigrid` instance, if configured."""
        return self._pmg

    @property
    def bcs(self) -> list[Any]:
        return self._bcs

    @bcs.setter
    def bcs(self, value: Sequence[Any]) -> None:
        self.update_bcs(value)

    def set_pre_step(self, callback: Callable[[Any], None] | None) -> None:
        """Register a PETSc ``TSSetPreStep`` callback."""
        _validate_callback(callback, name="set_pre_step")
        if getattr(self, "_dry_run", False):
            self._pre_step_cb = callback
            return
        self.ts.setPreStep(callback)

    def set_post_step(self, callback: Callable[[Any], None] | None) -> None:
        """Register a PETSc ``TSSetPostStep`` callback."""
        _validate_callback(callback, name="set_post_step")
        if getattr(self, "_dry_run", False):
            self._post_step_cb = callback
            return
        self.ts.setPostStep(callback)

    def set_monitor(self, callback: Callable[[Any, int, float, Any], None] | None) -> None:
        """Register a PETSc ``TSMonitorSet`` callback."""
        _validate_callback(callback, name="set_monitor")
        if getattr(self, "_dry_run", False):
            self._monitor_cb = callback
            return
        self.ts.setMonitor(callback)

    def solution_vec(self, block: int | None = None) -> Any:
        """Return the live GPU PETSc solution vector."""
        if block is not None:
            raise ValueError("`block` must be None for single-field TransientProblem.")
        return self.u_vec

    def coefficient_buffer(self, coeff: Any) -> Any:
        """Return the persistent GPU ``Buffer`` backing auxiliary coefficient ``coeff``."""
        if getattr(self, "_dry_run", False):
            if coeff not in self._dry_run_coeff_bufs:
                raise KeyError(f"Coefficient {coeff!r} has no backing dry_run buffer.")
            return self._dry_run_coeff_bufs[coeff]
        return self.problem.get_coefficient_buffer(coeff)

    def sync_to_device(self) -> int:
        """Upload host ``self.u`` into live GPU ``self.u_vec``, returning bytes transferred."""
        if getattr(self, "_dry_run", False):
            return 0
        itemsize = self.mesh_gpu.dtype.itemsize
        function_to_cuda_vec(self.u, self.u_vec)
        return _function_owned_nbytes(self.u, itemsize)

    def sync_to_host(self) -> int:
        """Download live GPU ``self.u_vec`` into host ``self.u``, returning bytes transferred."""
        if getattr(self, "_dry_run", False):
            return 0
        itemsize = self.mesh_gpu.dtype.itemsize
        cuda_vec_to_function(self.u_vec, self.u, scatter_forward=True)
        return _function_owned_nbytes(self.u, itemsize)

    def mark_coefficients_dirty(self) -> None:
        """Notify PETSc IJacobian/PC operators that GPU coefficients changed."""
        if getattr(self, "_dry_run", False):
            return
        self.problem.mark_coefficients_dirty()

    def update_coefficients(
        self,
        values: Mapping[Any, Any] | Iterable[Any] | None = None,
    ) -> None:
        """Update auxiliary coefficients in-place on GPU (host arrays, Functions, or GPU vecs)."""
        if getattr(self, "_dry_run", False):
            if values is None:
                pairs_dr: list[tuple[Any, Any]] = [(c, c) for c in self._all_coeff_objs]
            elif isinstance(values, Mapping):
                pairs_dr = list(values.items())
            else:
                pairs_dr = [(c, c) for c in values]
            for c, val in pairs_dr:
                buf = self._dry_run_coeff_bufs.get(c)
                if buf is None:
                    continue
                _validate_dry_run_coeff_value(
                    c, val, int(buf.size), self.mesh_gpu.dtype, label="coefficient"
                )
            return

        is_dist = comm_size(self.comm) > 1
        if values is None:
            pairs: list[tuple[Any, Any]] = [(c, c) for c in self._all_coeff_objs]
        elif isinstance(values, Mapping):
            pairs = list(values.items())
        else:
            pairs = [(c, c) for c in values]

        for c, val in pairs:
            if c not in self.problem._coeff_bufs_by_obj:
                continue
            if _is_dolfinx_function(val):
                if is_dist and hasattr(val.x, "scatter_forward"):
                    val.x.scatter_forward()
                upload_val: Any = np.ascontiguousarray(val.x.array, dtype=self.mesh_gpu.dtype)
            else:
                upload_val = _scatter_coeff_vec_if_needed(
                    self._coeff_scatters, c, val, self.comm, self.mesh_gpu.device_id
                )
            self.problem.update_coefficient(c, upload_val, sync=False)
        self._stream.sync()

    def update_constants(self, values: Mapping[Any, Any] | None = None) -> None:
        """Update DOLFINx/UFL ``Constant`` values in-place across all compiled TS operators."""
        if getattr(self, "_dry_run", False):
            if values is None:
                for c in self._dry_run_const_objs:
                    if hasattr(c, "value"):
                        self._dry_run_const_map[c] = np.asarray(
                            c.value, dtype=self.mesh_gpu.dtype
                        ).ravel()
            else:
                for k, v in values.items():
                    if k not in self._dry_run_const_set:
                        raise KeyError(f"Constant {k!r} is not part of the compiled form.")
                    self._dry_run_const_map[k] = np.asarray(v, dtype=self.mesh_gpu.dtype).ravel()
            if self._dry_run_const_objs:
                pack_form_constants(
                    self._dry_run_const_objs,
                    dtype=self.mesh_gpu.dtype,
                    overrides=self._dry_run_const_map,
                )
            return

        if values is None:
            if not self._consts_map:
                return
            updated = {
                c: np.asarray(getattr(c, "value"), dtype=self.mesh_gpu.dtype).ravel()  # noqa: B009
                for c in self._consts_map
            }
        else:
            updated = {
                k: np.asarray(v, dtype=self.mesh_gpu.dtype).ravel() for k, v in values.items()
            }
        self.problem.update_constants(updated, sync=True)

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Update Dirichlet BC values in-place, or rebuild GPU BC masks if DOFs changed."""
        if getattr(self, "_dry_run", False):
            if bcs is not None:
                self._bcs = list(bcs)
            bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
            )
            return

        if bcs is not None:
            self._bcs = list(bcs)
        bc_data = extract_bcs(self.V, self._bcs, dtype=self.mesh_gpu.dtype)
        local_changed = not np.array_equal(bc_data.local_dofs, self._bc_dofs)
        halo = self.problem._halo
        any_changed = halo.allreduce_any(local_changed) if halo is not None else local_changed
        if any_changed:
            self._bc_dofs = bc_data.local_dofs
            self.mesh_gpu.set_bcs(
                bc_data.local_dofs if bc_data.local_dofs.size > 0 else None,
                bc_data.values,
                stream=self._stream,
            )
            self.problem.refresh_bcs()
            if bc_data.values is not None:
                self.problem._bc_state.sync_mesh_values(bc_data.values)
            self._stream.sync()
            return
        if bc_data.values is not None and self.mesh_gpu.num_bc_dofs > 0:
            self.mesh_gpu.set_bc_values(bc_data.values, stream=self._stream)
            self.problem._bc_state.sync_mesh_values(bc_data.values)
            self.problem.mark_coefficients_dirty()
            self._stream.sync()

    def solve(
        self,
        *,
        t0: float | None = None,
        t_end: float | None = None,
        dt: float | None = None,
        max_steps: int | None = None,
        exact_final_time: str | None = "matchstep",
        sync: bool = True,
        check_convergence: bool = True,
    ) -> Any:
        """Integrate forward in time on GPU and return ``self.u`` (populating ``self.result``)."""
        if t_end is None and max_steps is None:
            raise ValueError("Specify at least one of `t_end` or `max_steps`.")

        if getattr(self, "_dry_run", False):
            if dt is not None and float(dt) < 0.0:
                raise ValueError(f"Time step dt must be non-negative, got {dt}.")
            if exact_final_time is not None:
                _validate_exact_final_time_name(exact_final_time)
            t_final = float(t0) if t0 is not None else 0.0
            self.result = SolveResult(
                converged=True,
                reason=0,
                iterations=0,
                solve_time=0.0,
                compile_time=self._compile_time,
                residual_norm=0.0,
                linear_iterations=0,
                nonlinear_iterations=0,
                final_time=t_final,
                h2d_bytes=0,
                d2h_bytes=0,
                dry_run=True,
            )
            if check_convergence:
                self.result.raise_for_status()
            return self.u

        PETSc = _import_petsc()
        if t0 is not None:
            self.ts.setTime(float(t0))
        t_start = float(t0) if t0 is not None else float(self.ts.getTime())
        if dt is not None:
            self.ts.setTimeStep(float(dt))
        if t_end is not None:
            self.ts.setMaxTime(float(t_end))
            if max_steps is None:
                self.ts.setMaxSteps(10**9)
        if max_steps is not None:
            self.ts.setMaxSteps(int(max_steps))
            if t_end is None:
                self.ts.setMaxTime(1e30)
        if exact_final_time is not None:
            self.ts.setExactFinalTime(_resolve_exact_final_time(PETSc, exact_final_time))

        h2d_bytes = self.sync_to_device() if sync else 0
        self.problem.apply_bc_to_vec(self.u_vec, t=t_start)

        t_wall0 = time.perf_counter()
        self.ts.solve(self.u_vec)
        solve_time = time.perf_counter() - t_wall0

        reason = int(self.ts.getConvergedReason())
        iterations = int(self.ts.getStepNumber())
        nonlinear_iterations = int(self.ts.getSNESIterations())
        linear_iterations = int(self.ts.getKSPIterations())
        final_time = float(self.ts.getTime())
        residual_norm: float | None
        try:
            residual_norm = float(self.snes.getFunctionNorm())
        except Exception:
            residual_norm = None

        d2h_bytes = self.sync_to_host() if sync else 0

        self.result = SolveResult(
            converged=reason > 0,
            reason=reason,
            iterations=iterations,
            solve_time=solve_time,
            compile_time=self._compile_time,
            residual_norm=residual_norm,
            linear_iterations=linear_iterations,
            nonlinear_iterations=nonlinear_iterations,
            final_time=final_time,
            h2d_bytes=h2d_bytes,
            d2h_bytes=d2h_bytes,
        )
        if check_convergence:
            self.result.raise_for_status()
        return self.u

    def kernel_stats(self) -> dict[str, KernelStats]:
        """Return compiled ``KernelStats`` across TS and PMG kernels."""
        if getattr(self, "_dry_run", False):
            return {}
        stats: dict[str, KernelStats] = dict(self.problem.kernel_stats())
        if self._pmg is not None:
            for k, v in self._pmg.kernel_stats().items():
                stats[f"pmg_{k}"] = v
        return stats

    def close(self) -> None:
        """Idempotently release PETSc TS/Vecs, PMG, scatters, buffers, and owned ``MeshGPU``."""
        if self._closed:
            return
        self._closed = True
        clear_petsc_options_keys(self._applied_option_keys)
        for sc in self._coeff_scatters.values():
            sc.close()
        self._coeff_scatters.clear()
        if self._pmg is not None:
            self._pmg.close()
            self._pmg = None
        u_vec = getattr(self, "u_vec", None)
        if u_vec is not None:
            u_vec.destroy()
        prob = getattr(self, "problem", None)
        if prob is not None:
            prob.close()
        if self._owns_mesh and hasattr(self, "mesh_gpu"):
            self.mesh_gpu.close()

    def __enter__(self) -> TransientProblem:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()
