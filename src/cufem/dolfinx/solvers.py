"""High-level GPU-resident matrix-free assembly and PETSc solver builders for DOLFINx."""

from __future__ import annotations

import itertools
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np
import numpy.typing as npt
import ufl

from cufem.cufc.jit.introspection import KernelStats, _import_cuda_core
from cufem.cufc.jit.nvrtc_backend import CompileOptions, to_device
from cufem.dolfinx._pmg import (
    _near_nullspace_to_cuda_vecs,
    assemble_coarse_matrix,
    build_pmg_for_space,
    build_rigid_body_modes,
)
from cufem.dolfinx.evaluators import CompiledScalar, CompiledVector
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
from cufem.petsc._halo import HaloExchange
from cufem.petsc.block_jacobi import BlockJacobiPC
from cufem.petsc.block_matshell import BlockMatShell
from cufem.petsc.block_snes import BlockSNESProblem
from cufem.petsc.config import (
    _UNSET,
    PMG,
    BlockJacobi,
    FieldSplit,
    Krylov,
    NullspaceSpec,
    PCConfig,
    apply_petsc_options_dict,
    clear_petsc_options_keys,
    normalize_nullspace,
    normalize_smoother,
    resolve_krylov_and_pc,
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
)
from cufem.runtime.mesh_gpu import MeshGPU
from cufem.runtime.operator import MatrixFreeOperator, compile_form

__all__ = [
    "LinearProblem",
    "NonlinearProblem",
    "assemble_coarse_matrix",
    "assemble_scalar",
    "assemble_vector",
    "block_mat_shell",
    "block_snes_problem",
    "mat_shell",
    "snes_problem",
    "ts_problem",
]

_LP_PREFIX_COUNTER = itertools.count(1)
_NLP_PREFIX_COUNTER = itertools.count(1)


def _merge_compile_options(
    compile_options: CompileOptions | None,
    max_regs_32bit: int,
    warn_on_spills: bool,
) -> CompileOptions:
    base = compile_options or CompileOptions()
    return replace(base, max_regs_32bit=max_regs_32bit, warn_on_spills=warn_on_spills)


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
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    out: Any | None = None,
    zero_bc_dofs: bool = False,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
) -> Any:
    """Assemble a DOLFINx rank-1 linear form ``L(v)`` on GPU into a PETSc ``VECCUDA``."""
    with CompiledVector(
        L,
        mesh_gpu=mesh_gpu,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        compile_options=compile_options,
        device_id=device_id,
    ) as ev:
        return ev.assemble(out=out, zero_bc_dofs=zero_bc_dofs)


def assemble_scalar(
    J: ufl.Form,
    *,
    V: Any | None = None,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    compile_options: CompileOptions | None = None,
    device_id: int | None = None,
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
        mesh_gpu: MeshGPU | None = None,
        compile_options: CompileOptions | None = None,
        validate: bool = True,
        device_id: int | None = None,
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

        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64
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
        self._meshes: list[MeshGPU] = []
        self._owns_mesh = False
        self.p_shell: MatShell | None = None
        self.rhs_op: MatrixFreeOperator | None = None
        self._rhs_ops: list[MatrixFreeOperator | None] = []
        self._rhs_bindings: list[tuple[dict[int, Any], dict[int, Any], Any | None]] = []
        self._rhs_coeff_bufs_by_obj: dict[ufl.Coefficient, list[Any]] = {}
        self._rhs_const_entries: list[tuple[MatrixFreeOperator, Any]] = []
        self._rhs_row_halos: list[HaloExchange | None] = []
        self._bcs_per_block: list[list[Any]] = []
        self._bc_dofs_per_block: list[npt.NDArray[np.int32]] = []
        self.result: SolveResult | None = None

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
                mesh_gpu=mesh_gpu,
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

        self._compile_time: float = time.perf_counter() - t_compile_start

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
        self._bcs: list[Any] = list(bcs) if bcs is not None else []
        self._info_a = extract_form_data(
            a, cell_tags=cell_tags, facet_tags=facet_tags, dtype=np_dtype
        )
        self.V: Any = self._info_a.function_space
        comm = getattr(self.V.mesh, "comm", None)
        self.comm = comm if comm is not None else PETSc.COMM_SELF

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
        self._all_coeff_objs: tuple[Any, ...] = tuple(dict.fromkeys(coeff_keys))

        compile_diag = _needs_scalar_diagonal(self._pc_cfg, self._petsc_options)

        try:
            self.shell: Any = MatShell(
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
        self.shell.mark_coefficients_dirty()
        if self.p_shell is not None:
            self.p_shell.mark_coefficients_dirty()

    def update_coefficients(
        self,
        values: Mapping[Any, Any] | Iterable[Any] | None = None,
    ) -> None:
        """Update coefficients in-place on GPU from host arrays, ``Function``s, or GPU buffers."""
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
                upload_val = val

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

    def set_nullspace(
        self,
        spec: NullspaceSpec | None = None,
        *,
        constant: bool = False,
        constant_blocks: Sequence[bool] | None = None,
        transpose: bool = False,
    ) -> Any:
        """Attach a PETSc ``MatNullSpace`` (and remove it from RHS in ``assemble_rhs()``)."""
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
            for k, v in self._pmg.kernel_stats().items():
                stats[f"pmg_{k}"] = v
        for idx, pmg_i in self._fieldsplit_pmgs.items():
            for k, v in pmg_i.kernel_stats().items():
                stats[f"fieldsplit_{idx}_pmg_{k}"] = v
        return stats

    def close(self) -> None:
        """Idempotently release PETSc KSP/Vecs, PMG hierarchies, GPU buffers, and owned meshes."""
        if self._closed:
            return
        self._closed = True
        clear_petsc_options_keys(self._applied_option_keys)
        for attr in ("ksp", "x_vec", "b_vec"):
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
    """DOLFINx-idiomatic context manager for single-field or nested GPU nonlinear solves.

    Single-field: ``NonlinearProblem(F, u, bcs=...)`` wraps ``SNESProblem`` (default
    ``pc_type="jacobi"``).

    Nested multi-field: ``NonlinearProblem([F0, F1, ...], [u0, u1, ...], bcs=...)`` wraps
    ``BlockSNESProblem`` (``MatNest`` + ``VECNEST``, default ``pc_type="fieldsplit"`` with
    per-field ``PCJACOBI``).
    """

    def __init__(
        self,
        F: ufl.Form | Sequence[ufl.Form],
        u: Any | Sequence[Any],
        *,
        J: Sequence[Sequence[ufl.Form | None]] | None = None,
        P: ufl.Form | None = None,
        bcs: Sequence[Any] | None = None,
        petsc_options: Mapping[str, Any] | None = None,
        petsc_options_prefix: str | None = None,
        cell_tags: Any | None = None,
        facet_tags: Any | None = None,
        mesh_gpu: MeshGPU | None = None,
        max_regs_32bit: int = 64,
        compile_options: CompileOptions | None = None,
        warn_on_spills: bool = True,
        cache_jacobian_data: bool = False,
        device_id: int | None = None,
    ) -> None:
        PETSc = _import_petsc()
        st = petsc_scalar_type()
        np_dtype = np.float32 if st == "float32" else np.float64

        self._is_nested = isinstance(F, Sequence) and not isinstance(F, (str, bytes))
        self._destroyed = False
        self._prefix = (
            petsc_options_prefix
            if petsc_options_prefix is not None
            else f"cufem_nlp_{next(_NLP_PREFIX_COUNTER)}_"
        )
        self._applied_option_keys: list[str] = []
        self._stream = get_petsc_stream()
        self.F: Any = F
        self.u: Any = u

        if self._is_nested:
            assert isinstance(F, Sequence) and isinstance(u, Sequence)
            F_list = list(F)
            u_list = list(u)
            if len(F_list) == 0 or len(F_list) != len(u_list):
                raise ValueError(
                    "Nested NonlinearProblem expects non-empty matching sequences F and u."
                )
            spaces = [ui.function_space for ui in u_list]
            self.V: Any = spaces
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
            self._meshes: list[MeshGPU] = []
            self._bc_dofs_per_block: list[npt.NDArray[np.int32]] = [
                extract_bcs(spaces[i], self._bcs_per_block[i], dtype=np_dtype).local_dofs
                for i in range(len(spaces))
            ]
            self._owns_mesh = True
            self._all_coeff_objs: tuple[Any, ...] = tuple(
                dict.fromkeys(c for inf in infos for c in inf.coeff_arrays)
            )
            self._all_consts_map: dict[ufl.Constant, Any] = {}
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
                self.mesh_gpu: Any = self._meshes[0]
                self.problem: Any = BlockSNESProblem(
                    F_list,
                    u_list,
                    self._meshes,
                    jacobian_forms=J,
                    comm=self.comm,
                    coeff_arrays=coeff_arrays or None,
                    coeff_dofmaps=coeff_dofmaps or None,
                    constants=self._all_consts_map or None,
                    compile_options=_merge_compile_options(
                        compile_options, max_regs_32bit, warn_on_spills
                    ),
                )
                self.snes = self.problem.snes
                self.u_vec = self.problem.create_nest_vec()

                self.snes.setOptionsPrefix(self._prefix)
                opts = PETSc.Options()
                effective_opts: dict[str, Any] = dict(petsc_options) if petsc_options else {}
                pc = self.snes.getKSP().getPC()
                if "pc_type" not in effective_opts:
                    effective_opts["pc_type"] = "fieldsplit"
                if effective_opts.get("pc_type") == "fieldsplit":
                    pc.setType("fieldsplit")
                    field_iss = self.problem.get_fieldsplit_is()
                    pc.setFieldSplitIS(*((str(i), is_i) for i, is_i in enumerate(field_iss)))
                    for i in range(len(field_iss)):
                        sub_key = f"fieldsplit_{i}_pc_type"
                        if sub_key not in effective_opts:
                            effective_opts[sub_key] = "jacobi"
                        fix_key = f"fieldsplit_{i}_pc_jacobi_fixdiagonal"
                        if (
                            str(effective_opts.get(sub_key, "")).lower() == "jacobi"
                            and fix_key not in effective_opts
                        ):
                            effective_opts[fix_key] = "false"
                for key, val in effective_opts.items():
                    full_key = f"{self._prefix}{key}"
                    self._applied_option_keys.append(full_key)
                    opts[full_key] = "" if (val is None or val is True) else str(val)
                self.snes.setFromOptions()
            except Exception:
                self.destroy()
                raise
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
                compile_options=_merge_compile_options(
                    compile_options, max_regs_32bit, warn_on_spills
                ),
                cache_jacobian_data=cache_jacobian_data,
            )
            self.snes = self.problem.snes
            self.u_vec = self.problem.create_vec()

            self.snes.setOptionsPrefix(self._prefix)
            opts = PETSc.Options()
            effective_opts = dict(petsc_options) if petsc_options else {}
            if "pc_type" not in effective_opts:
                effective_opts["pc_type"] = "jacobi"
            if (
                str(effective_opts.get("pc_type", "")).lower() == "jacobi"
                and "pc_jacobi_fixdiagonal" not in effective_opts
            ):
                effective_opts["pc_jacobi_fixdiagonal"] = "false"
            for key, val in effective_opts.items():
                full_key = f"{self._prefix}{key}"
                self._applied_option_keys.append(full_key)
                opts[full_key] = "" if (val is None or val is True) else str(val)
            self.snes.setFromOptions()
        except Exception:
            self.destroy()
            raise

    @property
    def bcs(self) -> list[Any]:
        return self._bcs

    @bcs.setter
    def bcs(self, value: Sequence[Any]) -> None:
        self.update_bcs(value)

    def get_fieldsplit_is(self) -> tuple[Any, ...]:
        """Return PETSc ``IS`` tuple for ``PCFIELDSPLIT`` (nested problems only)."""
        if not self._is_nested:
            raise TypeError("get_fieldsplit_is() is only available for nested NonlinearProblem.")
        return tuple(self.problem.get_fieldsplit_is())

    def set_update(self, callback: Callable[[Any, int], None] | None) -> None:
        """Register a PETSc ``SNESSetUpdate`` callback invoked before each Newton iteration."""
        self.problem.set_update(callback)

    def attach_block_jacobi(self) -> BlockJacobiPC:
        """Lazily compile & attach a GPU Point-Block Jacobi PC to the SNES KSP."""
        if self._is_nested:
            raise TypeError("Use PCFIELDSPLIT for nested NonlinearProblem.")
        bj: BlockJacobiPC = self.problem.attach_block_jacobi(self.snes.getKSP().getPC())
        return bj

    def update_coefficients(self, coeffs: Sequence[Any] | None = None) -> None:
        """Re-upload auxiliary DOLFINx ``Function`` coefficients in-place on GPU."""
        targets: tuple[Any, ...] = (
            self._all_coeff_objs if self._is_nested else tuple(self._info.coeff_arrays.keys())
        )
        if coeffs is not None:
            targets = tuple(coeffs)
        is_dist = comm_size(self.comm) > 1
        for c in targets:
            if c in self.problem._coeff_bufs_by_obj:
                if is_dist and hasattr(c.x, "scatter_forward"):
                    c.x.scatter_forward()
                arr = np.ascontiguousarray(c.x.array, dtype=self.mesh_gpu.dtype)
                self.problem.update_coefficient(c, arr, sync=False)
        self._stream.sync()

    def update_constants(self) -> None:
        """Re-upload DOLFINx/UFL ``Constant`` values in-place across residual/Jacobian."""
        cmap = self._all_consts_map if self._is_nested else self._single_consts_map
        if not cmap:
            return
        updated = {
            c: np.asarray(getattr(c, "value"), dtype=self.mesh_gpu.dtype).ravel()  # noqa: B009
            for c in cmap
        }
        self.problem.update_constants(updated, sync=True)

    def update_bcs(self, bcs: Sequence[Any] | None = None) -> None:
        """Update Dirichlet BC values in-place, or rebuild GPU BC masks if DOFs changed."""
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
            self._stream.sync()

    def solve(self) -> Any:
        """Solve ``F(u; v) = 0`` on GPU starting from ``self.u`` and return updated ``self.u``."""
        if self._is_nested:
            sub_vecs = self.u_vec.getNestSubVecs()
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                function_to_cuda_vec(ui, vi)
            self.problem.apply_bc_to_vec(self.u_vec)
            self.snes.solve(None, self.u_vec)
            for ui, vi in zip(self.u, sub_vecs, strict=True):
                cuda_vec_to_function(vi, ui, scatter_forward=True)
            return self.u
        function_to_cuda_vec(self.u, self.u_vec)
        self.problem.apply_bc_to_vec(self.u_vec)
        self.snes.solve(None, self.u_vec)
        cuda_vec_to_function(self.u_vec, self.u, scatter_forward=True)
        return self.u

    def destroy(self) -> None:
        """Release PETSc SNES/Vecs, GPU buffers, and internally owned ``MeshGPU``."""
        if self._destroyed:
            return
        self._destroyed = True
        PETSc = _import_petsc()
        opts = PETSc.Options()
        for k in self._applied_option_keys:
            if k in opts:
                del opts[k]
        self._applied_option_keys.clear()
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
        self.destroy()


def block_snes_problem(
    F: Sequence[ufl.Form],
    u: Sequence[Any],
    *,
    J: Sequence[Sequence[ufl.Form | None]] | None = None,
    bcs: Sequence[Any] | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    device_id: int | None = None,
) -> BlockSNESProblem:
    """Build a GPU-resident nested ``BlockSNESProblem`` from DOLFINx residual forms."""
    if len(F) == 0 or len(F) != len(u):
        raise ValueError("F and u must be non-empty sequences of equal length.")
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    spaces = [ui.function_space for ui in u]
    comm = getattr(spaces[0].mesh, "comm", None)
    bcs_per_block = _route_block_bcs(spaces, bcs)

    infos = [
        extract_form_data(
            Fi,
            V=spaces[i],
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=tuple(u),
            dtype=np_dtype,
        )
        for i, Fi in enumerate(F)
    ]
    coeff_arrays: dict[ufl.Coefficient, npt.NDArray[Any]] = {}
    coeff_dofmaps: dict[ufl.Coefficient, npt.NDArray[np.int32]] = {}
    constants_map: dict[ufl.Constant, Any] = {}
    for inf in infos:
        coeff_arrays.update(inf.coeff_arrays)
        coeff_dofmaps.update(inf.coeff_dofmaps)
        constants_map.update(inf.constants_map)

    meshes: list[MeshGPU] = []
    try:
        for i, V_i in enumerate(spaces):
            m_i = mesh_for_extracted_forms(
                V_i, *infos, bcs=bcs_per_block[i], scalar_type=st, device_id=device_id
            )
            meshes.append(m_i)
        prob = BlockSNESProblem(
            F,
            u,
            meshes,
            jacobian_forms=J,
            comm=comm,
            coeff_arrays=coeff_arrays or None,
            coeff_dofmaps=coeff_dofmaps or None,
            constants=constants_map or None,
            compile_options=_merge_compile_options(compile_options, max_regs_32bit, warn_on_spills),
            owned_meshes=meshes,
        )
    except Exception:
        for m in meshes:
            m.close()
        raise

    return prob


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


def snes_problem(
    F: ufl.Form,
    u: Any,
    *,
    P_form: ufl.Form | None = None,
    bcs: Sequence[Any] | None = None,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    cache_jacobian_data: bool = False,
    device_id: int | None = None,
) -> SNESProblem:
    """Build a GPU-resident nonlinear ``SNESProblem`` directly from a DOLFINx residual form."""
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    V = u.function_space
    comm = getattr(V.mesh, "comm", None)

    info = extract_form_data(
        F,
        V=V,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        exclude_coefficients=(u,),
        dtype=np_dtype,
    )
    extracted_list = [info]
    constants_map: dict[ufl.Constant, Any] = dict(info.constants_map)
    if P_form is not None:
        info_p = extract_form_data(
            P_form,
            V=V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u,),
            dtype=np_dtype,
        )
        extracted_list.append(info_p)
        constants_map.update(info_p.constants_map)

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = mesh_for_extracted_forms(
            V, *extracted_list, bcs=bcs, scalar_type=st, device_id=device_id
        )
        owned_meshes.append(mesh_gpu)

    orig_coeffs = F.coefficients()
    coeff_arrays_idx: dict[int, npt.NDArray[Any]] = {}
    coeff_dms_idx: dict[int, npt.NDArray[Any]] = {}
    for orig_idx, c_obj in enumerate(orig_coeffs):
        if c_obj in info.coeff_arrays:
            coeff_arrays_idx[orig_idx] = info.coeff_arrays[c_obj]
        if c_obj in info.coeff_dofmaps:
            coeff_dms_idx[orig_idx] = info.coeff_dofmaps[c_obj]

    try:
        prob = SNESProblem(
            F,
            u,
            mesh_gpu,
            comm=comm,
            P=P_form,
            coeff_arrays=coeff_arrays_idx or None,
            coeff_dofmaps=coeff_dms_idx or None,
            constants=constants_map or None,
            compile_options=_merge_compile_options(compile_options, max_regs_32bit, warn_on_spills),
            cache_jacobian_data=cache_jacobian_data,
            owned_meshes=owned_meshes,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    return prob


def ts_problem(
    ifunction_form: ufl.Form,
    u: Any,
    u_dot: Any,
    *,
    rhs_form: ufl.Form | None = None,
    P_form: ufl.Form | None = None,
    shift_constant: ufl.Constant | None = None,
    time_constant: ufl.Constant | None = None,
    bcs: Sequence[Any] | None = None,
    g_bc_fn: Callable[[float], npt.NDArray[Any]] | None = None,
    bc_updater: Callable[[float, Any, Any], None] | None = None,
    mesh_gpu: MeshGPU | None = None,
    cell_tags: Any | None = None,
    facet_tags: Any | None = None,
    ts_type: str = "bdf",
    bdf_order: int = 2,
    adapt_type: str = "none",
    options_prefix: str | None = None,
    max_regs_32bit: int = 64,
    compile_options: CompileOptions | None = None,
    warn_on_spills: bool = True,
    autotune: bool = False,
    cache_jacobian_data: bool = False,
    device_id: int | None = None,
) -> TSProblem:
    """Build a GPU-resident implicit/IMEX ``TSProblem`` directly from DOLFINx forms."""
    st = petsc_scalar_type()
    np_dtype = np.float32 if st == "float32" else np.float64
    V = u.function_space
    comm = getattr(V.mesh, "comm", None)

    info_if = extract_form_data(
        ifunction_form,
        V=V,
        cell_tags=cell_tags,
        facet_tags=facet_tags,
        exclude_coefficients=(u, u_dot),
        dtype=np_dtype,
    )
    extracted_list = [info_if]
    coeff_arrays: dict[Any, npt.NDArray[Any]] = dict(info_if.coeff_arrays)
    coeff_dofmaps: dict[Any, npt.NDArray[Any]] = dict(info_if.coeff_dofmaps)
    constants_map: dict[ufl.Constant, Any] = dict(info_if.constants_map)

    if rhs_form is not None:
        info_rhs = extract_form_data(
            rhs_form,
            V=V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u, u_dot),
            dtype=np_dtype,
        )
        extracted_list.append(info_rhs)
        coeff_arrays.update(info_rhs.coeff_arrays)
        coeff_dofmaps.update(info_rhs.coeff_dofmaps)
        constants_map.update(info_rhs.constants_map)

    if P_form is not None:
        info_p = extract_form_data(
            P_form,
            V=V,
            cell_tags=cell_tags,
            facet_tags=facet_tags,
            exclude_coefficients=(u, u_dot),
            dtype=np_dtype,
        )
        extracted_list.append(info_p)
        coeff_arrays.update(info_p.coeff_arrays)
        coeff_dofmaps.update(info_p.coeff_dofmaps)
        constants_map.update(info_p.constants_map)

    owned_meshes: list[MeshGPU] = []
    if mesh_gpu is None:
        mesh_gpu = mesh_for_extracted_forms(
            V, *extracted_list, bcs=bcs, scalar_type=st, device_id=device_id
        )
        owned_meshes.append(mesh_gpu)

    try:
        prob = TSProblem(
            ifunction_form,
            u,
            u_dot,
            mesh_gpu,
            rhs_form=rhs_form,
            P=P_form,
            shift_constant=shift_constant,
            time_constant=time_constant,
            comm=comm,
            g_bc_fn=g_bc_fn,
            bc_updater=bc_updater,
            coeff_arrays=coeff_arrays or None,
            coeff_dofmaps=coeff_dofmaps or None,
            constants=constants_map or None,
            ts_type=ts_type,
            bdf_order=bdf_order,
            adapt_type=adapt_type,
            petsc_options_prefix=options_prefix,
            compile_options=_merge_compile_options(compile_options, max_regs_32bit, warn_on_spills),
            autotune=autotune,
            cache_jacobian_data=cache_jacobian_data,
            owned_meshes=owned_meshes,
        )
    except Exception:
        for m in owned_meshes:
            m.close()
        raise

    return prob
