"""2D Compressible Euler Sod Shock-Tube (DOLFINx + pure-UFL RV + cufem GPU + PETSc TS + VTX).

Solves the 2D compressible Euler equations on Omega = (0, 1) x (0, 0.2) across 1 or more GPUs
with zero custom CUDA C++: both first-order and residual-based artificial viscosity (RV) are
written directly in UFL and evaluated via ``cufem.dolfinx.CompiledVector`` / ``CompiledScalar``:

    dU/dt + div(F(U)) = 0,   U = (rho, rho*u, rho*v, E)^T,   gamma = 1.4

Examples:
    python examples/sod_shock_tube_bdf_rv.py
    mpirun -n 2 python examples/sod_shock_tube_bdf_rv.py --nx 400 --ny 80 --save-every 0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

GAMMA = 1.4
_C_VISC = 0.1
_C_RV = 0.5
_Q_DEG = 2


def prim_to_cons(
    rho: npt.NDArray[np.float64],
    u: npt.NDArray[np.float64],
    v: npt.NDArray[np.float64],
    p: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    mx = rho * u
    my = rho * v
    E = p / (GAMMA - 1.0) + 0.5 * rho * (u * u + v * v)
    return np.column_stack([rho, mx, my, E]).astype(np.float64)


def cons_to_prim(
    U: npt.NDArray[np.float64],
) -> tuple[
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
    npt.NDArray[np.float64],
]:
    """Convert conservative ``U (n, 4)`` to ``(rho, u, v, p, c)``."""
    rho = U[:, 0]
    u = U[:, 1] / rho
    v = U[:, 2] / rho
    p = (GAMMA - 1.0) * (U[:, 3] - 0.5 * (U[:, 1] * u + U[:, 2] * v))
    c = np.sqrt(np.maximum(GAMMA * p / rho, 1e-16))
    return rho, u, v, p, c


def exact_sod_solution(
    x: npt.NDArray[np.float64],
    t: float,
    *,
    x0: float = 0.5,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """Return exact ``(rho, u, p)`` of the 1D Sod shock-tube problem at time ``t``."""
    rho_l, u_l, p_l = 1.0, 0.0, 1.0
    rho_r, u_r, p_r = 0.125, 0.0, 0.1
    c_l = np.sqrt(GAMMA * p_l / rho_l)
    c_r = np.sqrt(GAMMA * p_r / rho_r)
    g1 = (GAMMA - 1.0) / (2.0 * GAMMA)
    g2 = (GAMMA + 1.0) / (2.0 * GAMMA)

    p_star = 0.3
    for _ in range(50):
        f_l = (2.0 * c_l / (GAMMA - 1.0)) * ((p_star / p_l) ** g1 - 1.0)
        df_l = (1.0 / (rho_l * c_l)) * (p_star / p_l) ** (-g2)
        A_r = 2.0 / ((GAMMA + 1.0) * rho_r)
        B_r = ((GAMMA - 1.0) / (GAMMA + 1.0)) * p_r
        s_r = np.sqrt(A_r / (p_star + B_r))
        f_r = (p_star - p_r) * s_r
        df_r = s_r * (1.0 - 0.5 * (p_star - p_r) / (p_star + B_r))
        dp = -(f_l + f_r + u_r - u_l) / (df_l + df_r)
        p_star += dp
        if abs(dp) < 1e-13:
            break

    u_star = 0.5 * (u_l + u_r) + 0.5 * (
        (p_star - p_r) * np.sqrt((2.0 / ((GAMMA + 1.0) * rho_r)) / (p_star + B_r))
        - (2.0 * c_l / (GAMMA - 1.0)) * ((p_star / p_l) ** g1 - 1.0)
    )
    rho_star_l = rho_l * (p_star / p_l) ** (1.0 / GAMMA)
    rho_star_r = rho_r * (
        (p_star / p_r + (GAMMA - 1.0) / (GAMMA + 1.0))
        / (((GAMMA - 1.0) / (GAMMA + 1.0)) * (p_star / p_r) + 1.0)
    )
    c_star_l = c_l * (p_star / p_l) ** g1
    s_head = u_l - c_l
    s_tail = u_star - c_star_l
    s_shock = u_r + c_r * np.sqrt(g2 * (p_star / p_r) + g1)

    xi = (x - x0) / max(t, 1e-15)
    rho, u, p = np.empty_like(x), np.empty_like(x), np.empty_like(x)
    for i, s in enumerate(xi):
        if s <= s_head:
            rho[i], u[i], p[i] = rho_l, u_l, p_l
        elif s <= s_tail:
            u[i] = (2.0 / (GAMMA + 1.0)) * (c_l + 0.5 * (GAMMA - 1.0) * u_l + s)
            c_fan = (2.0 / (GAMMA + 1.0)) * (c_l + 0.5 * (GAMMA - 1.0) * (u_l - s))
            rho[i] = rho_l * (c_fan / c_l) ** (2.0 / (GAMMA - 1.0))
            p[i] = p_l * (c_fan / c_l) ** (2.0 * GAMMA / (GAMMA - 1.0))
        elif s <= u_star:
            rho[i], u[i], p[i] = rho_star_l, u_star, p_star
        elif s <= s_shock:
            rho[i], u[i], p[i] = rho_star_r, u_star, p_star
        else:
            rho[i], u[i], p[i] = rho_r, u_r, p_r
    return rho, u, p


def run_sod_simulation(
    *,
    nx: int = 200,
    ny: int = 40,
    cell_type: Literal["triangle", "quadrilateral"] = "triangle",
    t_end: float = 0.2,
    cfl: float = 1.414,
    save_every: int = 10,
    out_path: Path = Path("output/sod_bdf_rv.bp"),
) -> None:
    import dolfinx.fem as dfem
    import dolfinx.io as dio
    import dolfinx.mesh as dmesh
    import ufl
    from mpi4py import MPI
    from petsc4py import PETSc  # type: ignore[import-untyped]

    import cufem.dolfinx as cdx

    comm = MPI.COMM_WORLD
    rank, n_ranks = int(comm.rank), int(comm.size)

    def _r0_print(*args: Any, **kwargs: Any) -> None:
        if rank == 0:
            print(*args, **kwargs)

    # Distributed DOLFINx mesh and function spaces
    if cell_type == "triangle":
        msh = dmesh.create_rectangle(
            comm,
            [[0.0, 0.0], [1.0, 0.2]],
            [nx, ny],
            cell_type=dmesh.CellType.triangle,
            diagonal=dmesh.DiagonalType.left_right,
        )
    else:
        msh = dmesh.create_rectangle(
            comm,
            [[0.0, 0.0], [1.0, 0.2]],
            [nx, ny],
            cell_type=dmesh.CellType.quadrilateral,
        )

    V_U = dfem.functionspace(msh, ("Lagrange", 1, (4,)))
    V_eps = dfem.functionspace(msh, ("DG", 0))

    n_cells = int(msh.topology.index_map(2).size_local)
    n_owned_nodes = int(V_U.dofmap.index_map.size_local)
    n_local_nodes = n_owned_nodes + int(V_U.dofmap.index_map.num_ghosts)
    dof_coords = np.ascontiguousarray(V_U.tabulate_dof_coordinates()[:, :2], dtype=np.float64)
    n_cells_global = int(comm.allreduce(n_cells, op=MPI.SUM))
    n_nodes_global = int(comm.allreduce(n_owned_nodes, op=MPI.SUM))
    n_dofs_global = n_nodes_global * 4

    # Initial condition on local (owned + ghost) nodes
    x_c = dof_coords[:, 0]
    rho0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.125, 0.5625))
    p0 = np.where(x_c < 0.5 - 1e-12, 1.0, np.where(x_c > 0.5 + 1e-12, 0.1, 0.55))
    U0_local = prim_to_cons(rho0, np.zeros_like(rho0), np.zeros_like(rho0), p0)
    U0_owned = U0_local[:n_owned_nodes]

    # Weak Euler formulation: IBP volume flux + Lax-Friedrichs far-field & slip-wall BCs
    def _euler_flux(q: Any) -> Any:
        rho_q, mx_q, my_q, E_q = q[0], q[1], q[2], q[3]
        u_q, v_q = mx_q / rho_q, my_q / rho_q
        p_q = (GAMMA - 1.0) * (E_q - 0.5 * (mx_q * mx_q + my_q * my_q) / rho_q)
        return ufl.as_matrix(
            [
                [mx_q, my_q],
                [mx_q * u_q + p_q, mx_q * v_q],
                [my_q * u_q, my_q * v_q + p_q],
                [(E_q + p_q) * u_q, (E_q + p_q) * v_q],
            ]
        )

    U = dfem.Function(V_U)
    U_dot = dfem.Function(V_U)
    U_b = dfem.Function(V_U)
    U_b.x.array[:] = U0_local.ravel()
    eps_coeff = dfem.Function(V_eps, name="epsilon")
    lam_bc = dfem.Constant(msh, np.float64(np.sqrt(GAMMA)))
    W = ufl.TestFunction(V_U)
    n = ufl.FacetNormal(msh)

    F_flux = _euler_flux(U)
    F_b = _euler_flux(U_b)
    p_u = (GAMMA - 1.0) * (U[3] - 0.5 * (U[1] * U[1] + U[2] * U[2]) / U[0])
    Fn_wall = ufl.as_vector([0.0, p_u * n[0], p_u * n[1], 0.0])
    Fn_far = 0.5 * (F_flux * n + F_b * n) + 0.5 * lam_bc * (U - U_b)
    Fn_bc = ufl.as_vector(
        [ufl.conditional(ufl.gt(abs(n[1]), 0.5), Fn_wall[k], Fn_far[k]) for k in range(4)]
    )

    dx_q = ufl.dx(metadata={"quadrature_degree": _Q_DEG})
    ds_q = ufl.ds(metadata={"quadrature_degree": _Q_DEG})
    ifunction_form = (
        ufl.inner(U_dot, W)
        - ufl.inner(F_flux, ufl.grad(W))
        + eps_coeff * ufl.inner(ufl.grad(U), ufl.grad(W))
    ) * dx_q + ufl.inner(Fn_bc, W) * ds_q

    # Pure-UFL lagged residual viscosity & wave-speed diagnostics projected to DG0
    U_prev = dfem.Function(V_U)
    U_dot_prev = dfem.Function(V_U)
    rv_params = dfem.Constant(msh, np.array([1.0, 1.0, 1.0, 0.0], dtype=np.float64))

    vol = ufl.CellVolume(msh)
    h_K = ufl.sqrt(2.0 * vol) if cell_type == "triangle" else ufl.sqrt(vol)
    rho_p, mx_p, my_p, E_p = U_prev[0], U_prev[1], U_prev[2], U_prev[3]
    ux_p, uy_p = mx_p / rho_p, my_p / rho_p
    p_p = (GAMMA - 1.0) * (E_p - 0.5 * (mx_p * ux_p + my_p * uy_p))
    c_p = ufl.sqrt(GAMMA * ufl.max_value(p_p / rho_p, 1e-16))
    lam_p = ufl.sqrt(ux_p * ux_p + uy_p * uy_p) + c_p
    eps_low = _C_VISC * h_K * lam_p

    res = U_dot_prev + ufl.div(_euler_flux(U_prev))
    max_res = ufl.max_value(
        ufl.max_value(abs(res[0]) / rv_params[0], abs(res[1]) / rv_params[1]),
        ufl.max_value(abs(res[2]) / rv_params[1], abs(res[3]) / rv_params[2]),
    )
    eps_rv = _C_RV * h_K * h_K * max_res
    eps_expr = ufl.conditional(ufl.gt(rv_params[3], 0.5), ufl.min_value(eps_low, eps_rv), eps_low)

    q_dg0 = ufl.TestFunction(V_eps)
    dx1 = ufl.dx(metadata={"quadrature_degree": 1})

    # Consistent mass-diagonal preconditioner form: shift * M
    shift_c = dfem.Constant(msh, np.float64(1.0))
    P_form = shift_c * ufl.inner(ufl.TrialFunction(V_U), W) * dx_q

    _r0_print(
        f"Sod Shock-Tube ({n_ranks} GPU{'s' if n_ranks != 1 else ''}, DOLFINx + UFL RV + VTX | "
        f"BDF2 + BCGS + mass-Jacobi) | {cell_type} {nx}x{ny} "
        f"({n_cells_global} cells, {n_nodes_global} nodes, {n_dofs_global} DOFs)"
    )

    t0_compile = time.perf_counter()
    with (
        cdx.mesh_from_dolfinx(V_U, include_exterior_facets=True) as mesh,
        cdx.mesh_from_dolfinx(V_eps) as mesh_eps,
        cdx.ts_problem(
            ifunction_form,
            U,
            U_dot,
            P_form=P_form,
            shift_constant=shift_c,
            mesh_gpu=mesh,
            ts_type="bdf",
            bdf_order=2,
            adapt_type="none",
            warn_on_spills=False,
        ) as prob,
        cdx.CompiledVector(
            (h_K / vol) * q_dg0 * dx1, mesh_gpu=mesh_eps, warn_on_spills=False
        ) as hk_eval,
        cdx.CompiledVector(
            (lam_p / vol) * q_dg0 * dx1, mesh_gpu=mesh_eps, warn_on_spills=False
        ) as lam_eval,
        cdx.CompiledVector(
            (p_p / vol) * q_dg0 * dx1, mesh_gpu=mesh_eps, warn_on_spills=False
        ) as p_eval,
        cdx.CompiledVector(
            (eps_expr / vol) * q_dg0 * dx1, mesh_gpu=mesh_eps, warn_on_spills=False
        ) as eps_eval,
        cdx.CompiledScalar(U[0] * dx_q, mesh_gpu=mesh, warn_on_spills=False) as mass_eval,
        cdx.CompiledScalar(U[3] * dx_q, mesh_gpu=mesh, warn_on_spills=False) as energy_eval,
    ):
        ts, snes, ksp = prob.ts, prob.snes, prob.ksp
        snes.setType(PETSc.SNES.Type.NEWTONLS)
        snes.getLineSearch().setType("basic")
        snes.setTolerances(rtol=1e-3, atol=1e-11, max_it=20)
        snes.setUseEW(True)
        ksp.setType("bcgs")
        ksp.setTolerances(rtol=1e-3, atol=1e-12, max_it=120)
        ksp.getPC().setType(PETSc.PC.Type.JACOBI)
        from cufem.petsc import set_pc_jacobi_fix_diagonal

        set_pc_jacobi_fix_diagonal(ksp.getPC(), False)

        def _op_stat(op: Any) -> str:
            s = f"{op.compiled.stats.num_regs}r/{op.compiled.stats.local_size_bytes}B"
            if op.extra_operators:
                es = op.extra_operators[0].compiled.stats
                s += f"+ds:{es.num_regs}r/{es.local_size_bytes}B"
            return s

        _r0_print(
            f"Compiled GPU kernels in {time.perf_counter() - t0_compile:.2f}s | "
            f"ifunc: {_op_stat(prob.ifunction_op)}, ijac: {_op_stat(prob.ijac_action_op)}, "
            f"diag: {_op_stat(prob.ijac_p_diag_op or prob.ijac_diag_op)}, "
            f"eps: {_op_stat(eps_eval.op)}"
        )

        # Persistent GPU vectors and live viscosity coefficient buffer
        u_vec = prob.create_vec()
        u_vec.setArray(U0_owned.ravel())
        u_prev_vec = prob.create_vec()
        u_vec.copy(u_prev_vec)
        du_dt_vec = prob.create_vec()
        du_dt_vec.zeroEntries()
        dg0_vec = hk_eval.create_vec()
        d_eps = prob.get_coefficient_buffer(eps_coeff)

        hk_eval.assemble(dg0_vec)
        _, h_min = dg0_vec.min()
        h_min = float(h_min)

        # Optional ADIOS2 VTXWriter (.bp) storing P1 fields + DG0 artificial viscosity
        vtx: Any | None = None
        rho_fn = p_fn = E_fn = mach_fn = vel_fn = None
        if save_every > 0:
            if rank == 0:
                out_path.parent.mkdir(parents=True, exist_ok=True)
            if n_ranks > 1:
                comm.barrier()
            V_s = dfem.functionspace(msh, ("Lagrange", 1))
            V_v = dfem.functionspace(msh, ("Lagrange", 1, (2,)))
            rho_fn = dfem.Function(V_s, name="density")
            p_fn = dfem.Function(V_s, name="pressure")
            E_fn = dfem.Function(V_s, name="energy")
            mach_fn = dfem.Function(V_s, name="mach")
            vel_fn = dfem.Function(V_v, name="velocity")
            if rho_fn.x.array.size != n_local_nodes or vel_fn.x.array.size != n_local_nodes * 2:
                raise RuntimeError("VTX output spaces do not match V_U local node layout.")
            vtx = dio.VTXWriter(
                comm,
                out_path,
                [rho_fn, p_fn, E_fn, mach_fn, vel_fn, eps_coeff],
                engine="BPFile",
                mesh_policy=dio.VTXMeshPolicy.reuse,
            )

        def _update_viscosity(vec: Any, use_rv: bool) -> tuple[float, float, float]:
            _, min_rho = vec.strideMin(0)
            _, max_rho = vec.strideMax(0)
            _, min_mx = vec.strideMin(1)
            _, max_mx = vec.strideMax(1)
            _, min_my = vec.strideMin(2)
            _, max_my = vec.strideMax(2)
            _, min_E = vec.strideMin(3)
            _, max_E = vec.strideMax(3)

            norm_rho = max(0.5 * (max_rho - min_rho), 1e-8 * max(abs(max_rho), 1.0))
            norm_mom = max(
                0.5 * max(max_mx - min_mx, max_my - min_my),
                1e-8 * max(abs(max_mx), abs(min_mx), abs(max_my), abs(min_my), 1.0),
            )
            norm_E = max(0.5 * (max_E - min_E), 1e-8 * max(abs(max_E), 1.0))

            lam_eval.assemble(dg0_vec, coeffs={U_prev: vec})
            _, max_speed = dg0_vec.max()
            p_eval.assemble(dg0_vec, coeffs={U_prev: vec})
            _, min_p = dg0_vec.min()
            eps_eval.assemble(
                d_eps,
                coeffs={U_prev: vec, U_dot_prev: du_dt_vec},
                constants={rv_params: (norm_rho, norm_mom, norm_E, 1.0 if use_rv else 0.0)},
            )
            prob.jac_mat.stateIncrease()
            return float(max_speed), float(min_rho), float(min_p)

        state: dict[str, float | int] = {
            "t_prev": 0.0,
            "min_rho": 0.125,
            "min_p": 0.1,
            "prev_snes": 0,
            "prev_ksp": 0,
            "io_s": 0.0,
            "n_writes": 0,
        }

        def _save_snapshot(t_val: float, vec: Any) -> None:
            assert (
                vtx is not None
                and rho_fn is not None
                and p_fn is not None
                and E_fn is not None
                and mach_fn is not None
                and vel_fn is not None
            )
            t_io0 = time.perf_counter()
            cdx.cuda_vec_to_function(vec, U)
            cdx.sync_device_to_function(d_eps, eps_coeff)
            rho, ux, uy, p, c = cons_to_prim(U.x.array.reshape(n_local_nodes, 4))
            rho_fn.x.array[:] = rho
            p_fn.x.array[:] = p
            E_fn.x.array[:] = U.x.array[3::4]
            mach_fn.x.array[:] = np.sqrt(ux * ux + uy * uy) / c
            vel_fn.x.array[0::2] = ux
            vel_fn.x.array[1::2] = uy
            vtx.write(t_val)
            state["io_s"] = float(state["io_s"]) + (time.perf_counter() - t_io0)
            state["n_writes"] = int(state["n_writes"]) + 1

        def _pre_step(ts_obj: Any) -> None:
            step_num = ts_obj.getStepNumber()
            max_speed, min_rho, min_p = _update_viscosity(
                ts_obj.getSolution(), use_rv=(step_num > 0)
            )
            if min_rho <= 0.0 or min_p <= 0.0:
                raise RuntimeError(
                    f"Positivity violated before step {step_num + 1}: "
                    f"min(rho)={min_rho}, min(p)={min_p}"
                )
            state["min_rho"], state["min_p"] = min_rho, min_p
            t_now = float(ts_obj.getTime())
            state["t_prev"] = t_now
            ts_obj.setTimeStep(min(cfl * h_min / max_speed, max(t_end - t_now, 1e-12)))
            prob.update_constants({lam_bc: max_speed})

        def _post_step(ts_obj: Any) -> None:
            dt_taken = max(float(ts_obj.getTime()) - float(state["t_prev"]), 1e-15)
            u_sol = ts_obj.getSolution()
            u_sol.copy(du_dt_vec)
            du_dt_vec.axpy(-1.0, u_prev_vec)
            du_dt_vec.scale(1.0 / dt_taken)
            u_sol.copy(u_prev_vec)

        def _monitor(ts_obj: Any, step_idx: int, t_val: float, vec: Any) -> None:
            if save_every <= 0:
                return
            if step_idx == 0:
                _update_viscosity(vec, use_rv=False)
                _save_snapshot(0.0, vec)
                return
            if step_idx % save_every == 0 or t_val >= t_end - 1e-12:
                if t_val >= t_end - 1e-12:
                    _, min_rho, min_p = _update_viscosity(vec, use_rv=True)
                    state["min_rho"], state["min_p"] = min_rho, min_p
                _save_snapshot(t_val, vec)
                cur_snes = int(ts_obj.getSNESIterations())
                cur_ksp = int(ts_obj.getKSPIterations())
                d_snes, d_ksp = cur_snes - int(state["prev_snes"]), cur_ksp - int(state["prev_ksp"])
                state["prev_snes"], state["prev_ksp"] = cur_snes, cur_ksp
                _r0_print(
                    f"  step={step_idx:4d}  t={t_val:.5f}  dt={float(ts_obj.getTimeStep()):.2e}  "
                    f"SNES+={d_snes:2d} (KSP+={d_ksp:3d})  "
                    f"min(rho)={float(state['min_rho']):.4f}  min(p)={float(state['min_p']):.4f}"
                )

        ts.setPreStep(_pre_step)
        ts.setPostStep(_post_step)
        if save_every > 0:
            ts.setMonitor(_monitor)
        ts.setTime(0.0)
        ts.setMaxTime(t_end)
        ts.setTimeStep(cfl * h_min / float(np.sqrt(GAMMA)))

        mass0 = mass_eval.evaluate(coeffs={U: u_vec})
        energy0 = energy_eval.evaluate(coeffs={U: u_vec})

        if n_ranks > 1:
            comm.barrier()
        t_start = time.perf_counter()
        try:
            ts.solve(u_vec)
            reason = ts.getConvergedReason()
            if reason <= 0:
                raise RuntimeError(
                    f"PETSc TS failed at step {ts.getStepNumber()} "
                    f"(t={ts.getTime():.5f}, reason={reason})"
                )
            if n_ranks > 1:
                comm.barrier()
            io_s = float(state["io_s"])
            elapsed = max((time.perf_counter() - t_start) - io_s, 1e-9)
            t_curr = float(ts.getTime())
            steps_taken = int(ts.getStepNumber())
            mdof_steps_s = (n_dofs_global * steps_taken) / (elapsed * 1e6)

            massT = mass_eval.evaluate(coeffs={U: u_vec})
            energyT = energy_eval.evaluate(coeffs={U: u_vec})
            rel_dm = abs(massT - mass0) / max(abs(mass0), 1e-30)
            rel_dE = abs(energyT - energy0) / max(abs(energy0), 1e-30)

            U_owned = u_vec.getArray(readonly=True).reshape(n_owned_nodes, 4).copy()
            owned_coords = dof_coords[:n_owned_nodes]
            mid_y = np.abs(owned_coords[:, 1] - 0.1) < (0.2 / ny) * 0.6
            local_line = (owned_coords[mid_y, 0], U_owned[mid_y])
            gathered = comm.gather(local_line, root=0) if n_ranks > 1 else [local_line]

            if rank == 0:
                assert gathered is not None
                x_all = np.concatenate([g[0] for g in gathered])
                U_all = np.concatenate([g[1] for g in gathered], axis=0)
                order = np.argsort(x_all)
                x_line = x_all[order]
                rho_num, u_num, _, p_num, _ = cons_to_prim(U_all[order])
                rho_ex, u_ex, p_ex = exact_sod_solution(x_line, t_curr)

                l1_rho = float(np.trapezoid(np.abs(rho_num - rho_ex), x_line))
                l1_u = float(np.trapezoid(np.abs(u_num - u_ex), x_line))
                l1_p = float(np.trapezoid(np.abs(p_num - p_ex), x_line))

                io_note = (
                    f" | VTX I/O: {io_s:.2f}s ({int(state['n_writes'])} steps)"
                    if save_every > 0
                    else ""
                )
                print(
                    f"\nDone in {elapsed:.3f}s ({steps_taken} steps, "
                    f"{int(ts.getSNESIterations())} Newton its, "
                    f"{int(ts.getKSPIterations())} BCGS its | "
                    f"{elapsed * 1e3 / max(steps_taken, 1):.2f} ms/step, "
                    f"{mdof_steps_s:.2f} MDoF-steps/s{io_note})."
                )
                print(
                    f"Centerline L1 error vs. exact Sod Riemann solution at T={t_curr:.4f}: "
                    f"rho={l1_rho:.4e}, u={l1_u:.4e}, p={l1_p:.4e}"
                )
                print(
                    f"Conservation (GPU mode='scalar'): |dM/M0|={rel_dm:.2e}, |dE/E0|={rel_dE:.2e}"
                )
                if save_every > 0:
                    print(f"ParaView VTX output written to: {out_path.resolve()}")
        finally:
            if vtx is not None:
                vtx.close()
            for v in (u_vec, u_prev_vec, du_dt_vec, dg0_vec):
                v.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D Sod shock-tube Euler solver (DOLFINx + pure-UFL RV + PETSc TS + VTX)."
    )
    parser.add_argument("--nx", type=int, default=200, help="Cells in x (default: 200)")
    parser.add_argument("--ny", type=int, default=40, help="Cells in y (default: 40)")
    parser.add_argument(
        "--cell-type",
        choices=("triangle", "quadrilateral"),
        default="triangle",
        help="Element shape (default: triangle)",
    )
    parser.add_argument("--t-end", type=float, default=0.2, help="Final time T (default: 0.2)")
    parser.add_argument("--cfl", type=float, default=1.414, help="CFL number (default: 1.414)")
    parser.add_argument(
        "--save-every",
        type=int,
        default=10,
        help="Write VTX snapshot every N steps, or 0 to disable (default: 10)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("output/sod_bdf_rv.bp"),
        help="VTX .bp output directory (default: output/sod_bdf_rv.bp)",
    )
    args = parser.parse_args()
    run_sod_simulation(
        nx=args.nx,
        ny=args.ny,
        cell_type=args.cell_type,
        t_end=args.t_end,
        cfl=args.cfl,
        save_every=args.save_every,
        out_path=args.out,
    )


if __name__ == "__main__":
    main()
