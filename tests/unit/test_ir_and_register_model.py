"""Pure-CPU unit and numerical-correctness tests for cufem.cufc.ir and cufem.cufc.optimize."""

from __future__ import annotations

import math
from typing import Any

import basix
import basix.ufl
import numpy as np
import pytest
import ufl

from cufem.cufc.frontend import analyze_form, prepare_jacobian_action_form
from cufem.cufc.ir import DependencyKind, OpKind, ScalarGraph, lower_integral_to_ir
from cufem.cufc.optimize import (
    DofmapLayout,
    ExecutionStrategy,
    schedule_graph,
    select_launch_plan,
)


def _eval_graph(
    graph: ScalarGraph,
    roots: tuple[int, ...],
    env: dict[tuple[OpKind, tuple[Any, ...]], float],
) -> tuple[float, ...]:
    """Reference interpreter for ScalarGraph to verify mathematical accuracy of IR lowering."""
    vals: dict[int, float] = {}
    for node in graph.nodes:
        if node.op == OpKind.LITERAL:
            assert node.value is not None
            vals[node.id] = node.value
        elif node.is_terminal:
            vals[node.id] = env[(node.op, node.meta)]
        else:
            a = [vals[c] for c in node.args]
            if node.op == OpKind.ADD:
                vals[node.id] = a[0] + a[1]
            elif node.op == OpKind.SUB:
                vals[node.id] = a[0] - a[1]
            elif node.op == OpKind.MUL:
                vals[node.id] = a[0] * a[1]
            elif node.op == OpKind.DIV:
                vals[node.id] = a[0] / a[1]
            elif node.op == OpKind.NEG:
                vals[node.id] = -a[0]
            elif node.op == OpKind.POW:
                vals[node.id] = a[0] ** a[1]
            elif node.op == OpKind.ABS:
                vals[node.id] = abs(a[0])
            elif node.op == OpKind.SQRT:
                vals[node.id] = math.sqrt(a[0])
            elif node.op == OpKind.SIN:
                vals[node.id] = math.sin(a[0])
            elif node.op == OpKind.COS:
                vals[node.id] = math.cos(a[0])
            elif node.op == OpKind.EXP:
                vals[node.id] = math.exp(a[0])
            elif node.op == OpKind.LOG:
                vals[node.id] = math.log(a[0])
            elif node.op == OpKind.COND:
                vals[node.id] = a[1] if a[0] != 0.0 else a[2]
            elif node.op == OpKind.GT:
                vals[node.id] = 1.0 if a[0] > a[1] else 0.0
            else:
                raise NotImplementedError(node.op)
    return tuple(vals[r] for r in roots)


def _domain(cell_name: str, coord_degree: int = 1) -> ufl.Mesh:
    gdim = {"interval": 1, "triangle": 2, "quadrilateral": 2, "tetrahedron": 3, "hexahedron": 3}[
        cell_name
    ]
    return ufl.Mesh(basix.ufl.element("Lagrange", cell_name, coord_degree, shape=(gdim,)))


def test_poisson_action_ir_and_exact_flux_numerics() -> None:
    domain = _domain("tetrahedron")
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "tetrahedron", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    kappa = ufl.Coefficient(V)
    alpha = ufl.Constant(domain)
    a = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * ufl.dx

    spec = analyze_form(a, mode="action")
    ir = lower_integral_to_ir(spec)

    assert ir.mode == "action"
    assert ir.geometry.is_affine
    assert ir.geometry.needs_jacobian_inv
    assert ir.geometry.needs_jacobian_det
    assert len(ir.coeff_evals) == 2
    assert len(ir.fluxes) == 4  # 1 value flux + 3 reference-gradient fluxes
    assert ir.flops_per_cell > 0
    assert ir.arithmetic_intensity > 0.0

    # No unfactored arguments remain
    assert not ir.qpoint_graph.find_terminals(OpKind.ARG_VAL)
    assert not ir.qpoint_graph.find_terminals(OpKind.ARG_GRAD)

    # Verify dependency tagging: JacobianInv/Det are PIECEWISE on affine tet
    for n in ir.qpoint_graph.find_terminals(OpKind.JACOBIAN_INV):
        assert n.dep == DependencyKind.PIECEWISE
    for n in ir.qpoint_graph.find_terminals(OpKind.JACOBIAN_DET):
        assert n.dep == DependencyKind.PIECEWISE

    # Numerical check of fluxes against analytical formula:
    # F_val = w * |detJ| * alpha * x_val
    # F_grad_d = w * |detJ| * kappa * (K @ K^T @ grad_x)[d]
    rng = np.random.default_rng(7)
    J = np.array([[2.0, 0.3, -0.1], [0.1, 1.5, 0.2], [0.0, -0.2, 1.8]])
    K = np.linalg.inv(J)
    detJ = float(np.linalg.det(J))
    w_q = 0.25
    alpha_val = 1.7
    kappa_val = 3.2
    x_val = 0.9
    grad_x_ref = rng.standard_normal(3)

    act_idx = spec.action_coefficient_index
    assert act_idx is not None
    kappa_idx = 1 - act_idx

    env: dict[tuple[OpKind, tuple[Any, ...]], float] = {
        (OpKind.QUAD_WEIGHT, ()): w_q,
        (OpKind.JACOBIAN_DET, ()): detJ,
        (OpKind.CONSTANT, (0, 0)): alpha_val,
        (OpKind.COEFF_VAL, (kappa_idx, 0)): kappa_val,
        (OpKind.COEFF_VAL, (act_idx, 0)): x_val,
    }
    for r in range(3):
        env[(OpKind.COEFF_GRAD, (act_idx, 0, r))] = float(grad_x_ref[r])
        for c in range(3):
            env[(OpKind.JACOBIAN_INV, (r, c))] = float(K[r, c])

    flux_vals = _eval_graph(ir.qpoint_graph, ir.output_roots, env)
    flux_by_axis = {f.deriv_axis: val for f, val in zip(ir.fluxes, flux_vals, strict=True)}

    expected_f_val = w_q * abs(detJ) * alpha_val * x_val
    # Physical grad(x) = K^T @ grad_x_ref, then pullback to ref grad(v): K @ grad_x_phys
    expected_f_grad = w_q * abs(detJ) * kappa_val * (K @ (K.T @ grad_x_ref))

    np.testing.assert_allclose(flux_by_axis[None], expected_f_val, rtol=1e-13)
    for d in range(3):
        np.testing.assert_allclose(flux_by_axis[d], expected_f_grad[d], rtol=1e-13)


def test_poisson_diagonal_ir_merges_symmetric_weights() -> None:
    domain = _domain("hexahedron")
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "hexahedron", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    spec = analyze_form(a, mode="diagonal")
    ir = lower_integral_to_ir(spec)

    assert ir.mode == "diagonal"
    assert len(ir.fluxes) == 0
    # 3D symmetric 3x3 metric tensor has 6 upper-triangular pairs: (0,0)..(2,2)
    assert len(ir.diagonal_terms) == 6
    pairs = [(t.test_deriv_axis, t.trial_deriv_axis) for t in ir.diagonal_terms]
    assert pairs == [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]

    # Check numerical values: W_{d, d} = w * |detJ| * (K @ K^T)_{d, d},
    # and off-diagonal merged weight W_{d, d'} = 2 * w * |detJ| * (K @ K^T)_{d, d'}.
    J = np.array([[1.4, 0.2, 0.0], [0.1, 1.1, -0.3], [0.05, 0.1, 0.9]])
    K = np.linalg.inv(J)
    G = K @ K.T
    detJ = float(np.linalg.det(J))
    w_q = 0.125
    env: dict[tuple[OpKind, tuple[Any, ...]], float] = {
        (OpKind.QUAD_WEIGHT, ()): w_q,
        (OpKind.JACOBIAN_DET, ()): detJ,
    }
    for r in range(3):
        for c in range(3):
            env[(OpKind.JACOBIAN_INV, (r, c))] = float(K[r, c])

    weights = _eval_graph(ir.qpoint_graph, ir.output_roots, env)
    for term, w_val in zip(ir.diagonal_terms, weights, strict=True):
        assert term.test_deriv_axis is not None and term.trial_deriv_axis is not None
        factor = 1.0 if term.test_deriv_axis == term.trial_deriv_axis else 2.0
        expected = factor * w_q * abs(detJ) * G[term.test_deriv_axis, term.trial_deriv_axis]
        np.testing.assert_allclose(w_val, expected, rtol=1e-13)


def test_nonlinear_plaplacian_jacobian_and_elasticity_ir() -> None:
    domain = _domain("triangle")
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 2))
    v = ufl.TestFunction(V)
    u_st = ufl.Coefficient(V)
    eps = ufl.Constant(domain)
    grad_u = ufl.grad(u_st)
    F = (eps + ufl.inner(grad_u, grad_u)) * ufl.inner(grad_u, ufl.grad(v)) * ufl.dx
    J_act, dx_c = prepare_jacobian_action_form(F, u_st)
    spec = analyze_form(J_act, mode="action", action_coefficient=dx_c)
    ir = lower_integral_to_ir(spec)

    assert len(ir.fluxes) == 2  # 2D gradient fluxes
    assert len(ir.coeff_evals) == 2
    assert ir.geometry.can_precompute_qdata

    # 3D vector linear elasticity
    dom3 = _domain("tetrahedron")
    V_vec = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    u3, v3 = ufl.TrialFunction(V_vec), ufl.TestFunction(V_vec)
    sym_grad = lambda w: ufl.sym(ufl.grad(w))  # noqa: E731
    a_el = ufl.inner(sym_grad(u3), sym_grad(v3)) * ufl.dx
    ir_el = lower_integral_to_ir(analyze_form(a_el, mode="action"))
    assert len(ir_el.fluxes) == 9  # 3 components x 3 reference derivative axes
    assert ir_el.test_table.block_size == 3


def test_register_scheduler_rematerializes_under_tight_budget() -> None:
    # Build a FEM-like DAG where 5 shared terminals produce 15 pairwise products
    # (analogous to 3D Jacobian/metric tensor entries) reused both early and late.
    g = ScalarGraph()
    ts = [g.terminal(OpKind.JACOBIAN_INV, (0, i), DependencyKind.PIECEWISE) for i in range(5)]
    cheaps = [g.op(OpKind.MUL, ts[i], ts[j]) for i in range(5) for j in range(i, 5)]
    acc = g.literal(0.0)
    for ch in cheaps:
        acc = g.op(OpKind.ADD, acc, ch)
    for ch in cheaps:
        acc = g.op(OpKind.ADD, acc, g.op(OpKind.MUL, ch, ch))

    sched_loose = schedule_graph(g, (acc,), scalar_bits=64, max_regs_32bit=128)
    sched_tight = schedule_graph(g, (acc,), scalar_bits=64, max_regs_32bit=32)

    assert len(sched_loose.order) > 0
    assert sched_tight.peak_live_scalars < sched_loose.peak_live_scalars
    assert len(sched_tight.rematerialized_nodes) > 0
    assert sched_tight.estimated_regs_32bit <= 32
    assert not sched_tight.spills_predicted


@pytest.mark.parametrize(
    ("cell_name", "degree", "block_size", "expected_strategy", "expected_layout"),
    [
        ("triangle", 1, 1, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("tetrahedron", 1, 1, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("tetrahedron", 3, 1, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("tetrahedron", 3, 3, ExecutionStrategy.WARP_PER_CELL, DofmapLayout.AOS),
        ("tetrahedron", 4, 1, ExecutionStrategy.BLOCK_PER_CELL_SIMPLEX, DofmapLayout.AOS),
        ("quadrilateral", 1, 1, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("quadrilateral", 2, 1, ExecutionStrategy.BLOCK_3D_SUMFACT, DofmapLayout.AOS),
        ("quadrilateral", 3, 1, ExecutionStrategy.BLOCK_3D_SUMFACT, DofmapLayout.AOS),
        ("hexahedron", 1, 1, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("hexahedron", 4, 1, ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT, DofmapLayout.AOS),
    ],
)
def test_launch_strategy_selection(
    cell_name: str,
    degree: int,
    block_size: int,
    expected_strategy: ExecutionStrategy,
    expected_layout: DofmapLayout,
) -> None:
    domain = _domain(cell_name)
    shape = (block_size,) if block_size > 1 else ()
    el = basix.ufl.element("Lagrange", cell_name, degree, shape=shape)
    V = ufl.FunctionSpace(domain, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    ir = lower_integral_to_ir(analyze_form(a, mode="action"))
    plan = select_launch_plan(ir, scalar_bits=64)

    assert plan.strategy == expected_strategy
    assert plan.dofmap_layout == expected_layout
    assert plan.threads_per_block > 0
    assert plan.cells_per_block >= 1
    assert plan.min_blocks_per_sm >= 1
    assert not plan.scheduled_graph.spills_predicted

    # Verify +1 bank-conflict padding on even tensor-product inner dimensions
    if expected_strategy in (
        ExecutionStrategy.BLOCK_3D_SUMFACT,
        ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
    ):
        assert plan.shared_memory_bytes > 0
        assert plan.shared_pad_stride % 2 == 1 or plan.shared_pad_stride == 1


def test_launch_plan_detects_collocated_gll() -> None:
    domain = _domain("hexahedron")
    be = basix.create_tp_element(
        basix.ElementFamily.P,
        basix.CellType.hexahedron,
        4,
        basix.LagrangeVariant.gll_warped,
    )
    V = ufl.FunctionSpace(domain, basix.ufl.wrap_element(be))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx_gll = ufl.dx(metadata={"quadrature_degree": 7, "quadrature_rule": "gll"})
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_gll

    ir = lower_integral_to_ir(analyze_form(a, mode="action"))
    plan = select_launch_plan(ir, scalar_bits=64)
    assert plan.strategy == ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT
    assert plan.use_collocated_gll


def test_launch_strategy_q1_vector_system_and_overrides() -> None:
    domain = _domain("quadrilateral")
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(4,)))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    w1, w2, w3 = ufl.Coefficient(V), ufl.Coefficient(V), ufl.Coefficient(V)
    a = (
        ufl.inner(ufl.grad(u), ufl.grad(v))
        + (ufl.inner(w1, w2) + ufl.inner(w2, w3)) * ufl.inner(u, v)
    ) * ufl.dx(metadata={"quadrature_degree": 2})

    ir = lower_integral_to_ir(analyze_form(a, mode="action"))
    # Multi-coefficient Q1 vector system prefers zero-barrier 1-thread/cell over cooperative/sumfact
    plan_auto = select_launch_plan(ir, scalar_bits=64)
    assert plan_auto.strategy == ExecutionStrategy.ONE_THREAD_PER_CELL
    assert plan_auto.dofmap_layout == DofmapLayout.SOA

    # Explicit overrides work across both direct and sum-factorization strategies
    for strat in (
        ExecutionStrategy.ONE_THREAD_PER_CELL,
        ExecutionStrategy.WARP_PER_CELL,
        ExecutionStrategy.BLOCK_3D_SUMFACT,
    ):
        plan_ov = select_launch_plan(ir, scalar_bits=64, strategy_override=strat)
        assert plan_ov.strategy == strat

    # Forcing sum-factorization on a simplex must raise ValueError
    tri_dom = _domain("triangle")
    V_tri = ufl.FunctionSpace(tri_dom, basix.ufl.element("Lagrange", "triangle", 1))
    ut, vt = ufl.TrialFunction(V_tri), ufl.TestFunction(V_tri)
    ir_tri = lower_integral_to_ir(
        analyze_form(ufl.inner(ufl.grad(ut), ufl.grad(vt)) * ufl.dx, mode="action")
    )
    with pytest.raises(ValueError, match="non-tensor-product"):
        select_launch_plan(ir_tri, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT)


def test_build_scalar_graph_unwraps_unstripped_variables() -> None:
    """build_scalar_graph unwraps unstripped scalar/tensor Variable nodes directly."""
    from ufl.algorithms import compute_form_data, strip_variables
    from ufl.classes import Variable
    from ufl.corealg.traversal import unique_pre_traversal

    from cufem.cufc.ir.graph import build_scalar_graph

    dom = _domain("quadrilateral")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "quadrilateral", 1))
    Vv = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    c, v = ufl.Coefficient(V), ufl.TestFunction(V)
    u, vv = ufl.Coefficient(Vv), ufl.TestFunction(Vv)

    c_var = ufl.variable(c)
    form_scalar = ufl.diff(100.0 * c_var**2 * (1.0 - c_var) ** 2, c_var) * v * ufl.dx

    F_mat = ufl.variable(ufl.Identity(2) + ufl.grad(u))
    C = ufl.variable(F_mat.T * F_mat)
    psi = 0.5 * (ufl.tr(C) - 2.0) - ufl.ln(ufl.det(F_mat))
    form_tensor = ufl.inner(ufl.diff(psi, F_mat), ufl.grad(vv)) * ufl.dx

    for form in (form_scalar, form_tensor):
        # FormSpec provides coefficient/constant tables; feed raw unstripped integrand directly
        spec = analyze_form(form, mode="residual")
        fd = compute_form_data(
            form,
            do_apply_function_pullbacks=True,
            do_apply_integral_scaling=True,
            do_apply_geometry_lowering=True,
            preserve_geometry_types=(ufl.Jacobian, ufl.JacobianInverse, ufl.JacobianDeterminant),
            do_apply_default_restrictions=True,
            do_apply_restrictions=True,
            do_estimate_degrees=True,
            do_append_everywhere_integrals=False,
            do_replace_functions=False,
        )
        raw_integrand = fd.integral_data[0].integrals[0].integrand()
        assert any(isinstance(n, Variable) for n in unique_pre_traversal(raw_integrand))

        g_unstripped, root_unstripped = build_scalar_graph(raw_integrand, spec)
        g_stripped, root_stripped = build_scalar_graph(strip_variables(raw_integrand), spec)
        assert root_unstripped == root_stripped
        assert len(g_unstripped.nodes) == len(g_stripped.nodes)


def test_launch_strategy_multicomponent_euler_sm86_and_sm90() -> None:
    """Recalibrated cost model picks fast strategies across Ampere (sm_86) and Hopper (sm_90)."""
    from cufem.cufc.jit.introspection import DeviceInfo

    gh200 = DeviceInfo(
        0,
        "GH200",
        "90",
        (9, 0),
        132,
        32,
        1024,
        2048,
        65536,
        65536,
        49152,
        232448,
        233472,
        65536,
        1980000,
        2619000,
        5120,
    )
    rtx3090 = DeviceInfo(
        0,
        "RTX3090",
        "86",
        (8, 6),
        82,
        32,
        1024,
        1536,
        65536,
        65536,
        49152,
        101376,
        102400,
        65536,
        1695000,
        9751000,
        384,
    )

    def _make_euler_irs(cell_name: str, degree: int) -> tuple[Any, Any]:
        dom = _domain(cell_name)
        V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_name, degree, shape=(4,)))
        V_eps = ufl.FunctionSpace(dom, basix.ufl.element("DG", cell_name, 0))
        U, U_dot = ufl.Coefficient(V), ufl.Coefficient(V)
        eps = ufl.Coefficient(V_eps)
        W, dU, dx_c = ufl.TestFunction(V), ufl.TrialFunction(V), ufl.Coefficient(V)
        shift = ufl.Constant(dom)

        rho, mx, my, E = U[0], U[1], U[2], U[3]
        inv_rho = 1.0 / rho
        ux, uy = mx * inv_rho, my * inv_rho
        ke = 0.5 * (ux * ux + uy * uy)
        p = 0.4 * (E - rho * ke)
        Ep = E + p
        g = ufl.grad(U)
        dUdx, dUdy = g[:, 0], g[:, 1]
        div_rel = (dUdx[1] - ux * dUdx[0]) * inv_rho + (dUdy[2] - uy * dUdy[0]) * inv_rho
        dpdx = 0.4 * (dUdx[3] - ux * dUdx[1] - uy * dUdx[2] + ke * dUdx[0])
        dpdy = 0.4 * (dUdy[3] - ux * dUdy[1] - uy * dUdy[2] + ke * dUdy[0])
        divF = ufl.as_vector(
            [
                dUdx[1] + dUdy[2],
                mx * div_rel + ux * dUdx[1] + uy * dUdy[1] + dpdx,
                my * div_rel + ux * dUdx[2] + uy * dUdy[2] + dpdy,
                Ep * div_rel + ux * (dUdx[3] + dpdx) + uy * (dUdy[3] + dpdy),
            ]
        )
        dxq = ufl.dx(metadata={"quadrature_degree": 2 * degree})
        F = (ufl.inner(U_dot + divF, W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))) * dxq
        J_act = ufl.action(ufl.derivative(F, U, dU) + shift * ufl.derivative(F, U_dot, dU), dx_c)
        return (
            lower_integral_to_ir(analyze_form(F, mode="residual")),
            lower_integral_to_ir(analyze_form(J_act, mode="action", action_coefficient=dx_c)),
        )

    expected = [
        ("triangle", 1, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("triangle", 2, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("triangle", 3, ExecutionStrategy.WARP_PER_CELL, DofmapLayout.AOS),
        ("quadrilateral", 1, ExecutionStrategy.ONE_THREAD_PER_CELL, DofmapLayout.SOA),
        ("quadrilateral", 2, ExecutionStrategy.BLOCK_3D_SUMFACT, DofmapLayout.AOS),
        ("quadrilateral", 3, ExecutionStrategy.BLOCK_3D_SUMFACT, DofmapLayout.AOS),
    ]
    for dev in (gh200, rtx3090):
        for cell_name, deg, exp_strat, exp_layout in expected:
            ir_f, ir_j = _make_euler_irs(cell_name, deg)
            for ir in (ir_f, ir_j):
                plan = select_launch_plan(ir, scalar_bits=64, device_info=dev)
                assert plan.strategy == exp_strat
                assert plan.dofmap_layout == exp_layout

        # 3D Tet P3 vector (bs=3) stays on WARP_PER_CELL to avoid heavy spilling
        tet_dom = _domain("tetrahedron")
        V_tet = ufl.FunctionSpace(
            tet_dom, basix.ufl.element("Lagrange", "tetrahedron", 3, shape=(3,))
        )
        u_t, v_t = ufl.TrialFunction(V_tet), ufl.TestFunction(V_tet)
        ir_tet = lower_integral_to_ir(
            analyze_form(ufl.inner(ufl.grad(u_t), ufl.grad(v_t)) * ufl.dx, mode="action")
        )
        plan_tet = select_launch_plan(ir_tet, scalar_bits=64, device_info=dev)
        assert plan_tet.strategy == ExecutionStrategy.WARP_PER_CELL
        assert plan_tet.dofmap_layout == DofmapLayout.AOS


def test_eager_root_sinks_and_neohookean_tet_block_diagonal_strategy() -> None:
    """Eager root sinking lowers multi-root peak live count and avoids heavy 1tpc spilling."""
    from cufem.cufc.jit.introspection import DeviceInfo

    gh200 = DeviceInfo(
        0,
        "GH200",
        "90",
        (9, 0),
        132,
        32,
        1024,
        2048,
        65536,
        65536,
        49152,
        232448,
        233472,
        65536,
        1980000,
        2619000,
        5120,
    )
    rtx3090 = DeviceInfo(
        0,
        "RTX3090",
        "86",
        (8, 6),
        82,
        32,
        1024,
        1536,
        65536,
        65536,
        49152,
        101376,
        102400,
        65536,
        1695000,
        9751000,
        384,
    )

    dom = _domain("tetrahedron")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    u, v, du = ufl.Coefficient(V), ufl.TestFunction(V), ufl.TrialFunction(V)
    I3 = ufl.Identity(3)
    F_def = I3 + ufl.grad(u)
    J_det = ufl.det(F_def)
    FinvT = ufl.inv(F_def).T
    P1 = 1.2 * (F_def - FinvT) + 2.5 * ufl.ln(J_det) * FinvT
    F_res = ufl.inner(P1, ufl.grad(v)) * ufl.dx(metadata={"quadrature_degree": 3})
    J_form = ufl.derivative(F_res, u, du)
    ir = lower_integral_to_ir(analyze_form(J_form, mode="block_diagonal"))

    sched_pinned = schedule_graph(
        ir.qpoint_graph, ir.output_roots, scalar_bits=64, max_regs_32bit=64, eager_root_sinks=False
    )
    sched_eager = schedule_graph(
        ir.qpoint_graph, ir.output_roots, scalar_bits=64, max_regs_32bit=64, eager_root_sinks=True
    )
    assert sched_eager.peak_live_scalars < sched_pinned.peak_live_scalars

    for dev in (None, gh200, rtx3090):
        plan = select_launch_plan(ir, scalar_bits=64, device_info=dev)
        assert plan.strategy == ExecutionStrategy.WARP_PER_CELL
        assert plan.dofmap_layout == DofmapLayout.AOS


def test_tensor_and_simplex_dg0_fast_path_and_batched_barriers() -> None:
    """PR 1a: DG0 direct register load, fused dofmaps, and batched barriers preserve cpb."""
    from cufem.cufc.codegen.kernel_simplex import generate_simplex_cuda_source
    from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source
    from cufem.cufc.ir.sum_factorization import plan_sum_factorization

    # 1. 2D quad Q3 Euler IJacobian: 4-comp dU, 4-comp U, DG0 eps
    dom2 = _domain("quadrilateral")
    V2 = ufl.FunctionSpace(dom2, basix.ufl.element("Lagrange", "quadrilateral", 3, shape=(4,)))
    V_eps2 = ufl.FunctionSpace(dom2, basix.ufl.element("DG", "quadrilateral", 0))
    U, U_dot = ufl.Coefficient(V2), ufl.Coefficient(V2)
    eps = ufl.Coefficient(V_eps2)
    W, dU, dx_c = ufl.TestFunction(V2), ufl.TrialFunction(V2), ufl.Coefficient(V2)
    shift = ufl.Constant(dom2)

    rho, mx, my, E = U[0], U[1], U[2], U[3]
    inv_rho = 1.0 / rho
    ux, uy = mx * inv_rho, my * inv_rho
    ke = 0.5 * (ux * ux + uy * uy)
    p = 0.4 * (E - rho * ke)
    Ep = E + p
    g = ufl.grad(U)
    dUdx, dUdy = g[:, 0], g[:, 1]
    div_rel = (dUdx[1] - ux * dUdx[0]) * inv_rho + (dUdy[2] - uy * dUdy[0]) * inv_rho
    dpdx = 0.4 * (dUdx[3] - ux * dUdx[1] - uy * dUdx[2] + ke * dUdx[0])
    dpdy = 0.4 * (dUdy[3] - ux * dUdy[1] - uy * dUdy[2] + ke * dUdy[0])
    divF = ufl.as_vector(
        [
            dUdx[1] + dUdy[2],
            mx * div_rel + ux * dUdx[1] + uy * dUdy[1] + dpdx,
            my * div_rel + ux * dUdx[2] + uy * dUdy[2] + dpdy,
            Ep * div_rel + ux * (dUdx[3] + dpdx) + uy * (dUdy[3] + dpdy),
        ]
    )
    dxq = ufl.dx(metadata={"quadrature_degree": 6})
    F = (ufl.inner(U_dot + divF, W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))) * dxq
    J_act = ufl.action(ufl.derivative(F, U, dU) + shift * ufl.derivative(F, U_dot, dU), dx_c)
    ir_j = lower_integral_to_ir(analyze_form(J_act, mode="action", action_coefficient=dx_c))
    sf_j = plan_sum_factorization(ir_j)
    assert sf_j is not None
    eps_cp = next(cp for cp in sf_j.coeff_plans if all(n == 1 for n in cp.tp.num_dofs_1d))
    assert eps_cp.is_cell_constant

    plan_j = select_launch_plan(ir_j, scalar_bits=64)
    assert plan_j.strategy == ExecutionStrategy.BLOCK_3D_SUMFACT
    src_j, block_j, cpb_j, _ = generate_tensor_cuda_source(ir_j, sf_j, plan_j)
    assert cpb_j == 8
    assert block_j == (4, 4, 8)
    assert src_j.count("__syncthreads();") <= 10
    assert f"c_dof_{eps_cp.coeff_index} = active ? coeff_dofmap_{eps_cp.coeff_index}[cell]" in src_j
    assert f"c_u{eps_cp.coeff_index}_B" not in src_j
    # Fused dofmap loads: 1 load per 4-component batch for both U and dU
    for cp in sf_j.coeff_plans:
        if not cp.is_cell_constant:
            assert src_j.count(f"coeff_dofmap_{cp.coeff_index}[") == 1

    # 2. 2D quad with ONLY a DG0 coefficient still syncs s_coords before Stage 3
    u2, v2 = ufl.TrialFunction(V2), ufl.TestFunction(V2)
    ir_dg0_only = lower_integral_to_ir(
        analyze_form(eps * ufl.inner(ufl.grad(u2), ufl.grad(v2)) * dxq, mode="diagonal")
    )
    sf_dg0 = plan_sum_factorization(ir_dg0_only)
    assert sf_dg0 is not None
    plan_dg0 = select_launch_plan(
        ir_dg0_only, scalar_bits=64, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
    )
    src_dg0, _, _, _ = generate_tensor_cuda_source(ir_dg0_only, sf_dg0, plan_dg0)
    # Must contain a barrier between s_coords load and Stage 3 geometry evaluation
    s_coords_pos = src_dg0.find("s_coords[")
    detj_pos = src_dg0.find("const double detJ")
    sync_pos = src_dg0.find("__syncthreads();", s_coords_pos)
    assert 0 <= s_coords_pos < sync_pos < detj_pos

    # 3. 3D hex with DG0 coefficient allocates no 3D slab for DG0 and loads before qz loop
    dom3 = _domain("hexahedron")
    V3 = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)))
    V_eps3 = ufl.FunctionSpace(dom3, basix.ufl.element("DG", "hexahedron", 0))
    u3, v3, eps3 = ufl.TrialFunction(V3), ufl.TestFunction(V3), ufl.Coefficient(V_eps3)
    ir_h = lower_integral_to_ir(
        analyze_form(
            eps3
            * ufl.inner(ufl.grad(u3), ufl.grad(v3))
            * ufl.dx(metadata={"quadrature_degree": 4}),
            mode="action",
        )
    )
    sf_h = plan_sum_factorization(ir_h)
    assert sf_h is not None
    eps_h = next(cp for cp in sf_h.coeff_plans if cp.is_cell_constant)
    plan_h = select_launch_plan(ir_h, scalar_bits=64)
    src_h, _, _, _ = generate_tensor_cuda_source(ir_h, sf_h, plan_h)
    assert f"s_c{eps_h.coeff_index}_0_bz" not in src_h
    assert src_h.find(f"c_dof_{eps_h.coeff_index}") < src_h.find("for (int qz = 0;")

    # 4. Simplex WARP_PER_CELL with DG0 coefficient skips s_u shared-memory staging
    dom_tri = _domain("triangle")
    Vt = ufl.FunctionSpace(dom_tri, basix.ufl.element("Lagrange", "triangle", 2))
    V_epst = ufl.FunctionSpace(dom_tri, basix.ufl.element("DG", "triangle", 0))
    ut, vt, epst = ufl.TrialFunction(Vt), ufl.TestFunction(Vt), ufl.Coefficient(V_epst)
    ir_t = lower_integral_to_ir(
        analyze_form(epst * ufl.inner(ufl.grad(ut), ufl.grad(vt)) * ufl.dx, mode="action")
    )
    eps_t_idx = next(ce.coeff_index for ce in ir_t.coeff_evals if ce.table.scalar_num_dofs == 1)
    plan_t = select_launch_plan(
        ir_t, scalar_bits=64, strategy_override=ExecutionStrategy.WARP_PER_CELL
    )
    src_t, _, _, _ = generate_simplex_cuda_source(ir_t, plan_t)
    assert f"s_u{eps_t_idx}" not in src_t
    assert f"c_dof_{eps_t_idx} = coeff_dofmap_{eps_t_idx}[cell];" in src_t


def test_use_active_cells_codegen_tensor_and_simplex() -> None:
    """KernelIR.use_active_cells adds cell-subset indirection without altering default kernels."""
    from dataclasses import replace

    from cufem.cufc.codegen.kernel_simplex import generate_simplex_cuda_source
    from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source
    from cufem.cufc.ir.qdata_split import split_jacobian_qdata
    from cufem.cufc.ir.sum_factorization import plan_sum_factorization

    for cell_name, degree, is_tensor in (
        ("quadrilateral", 2, True),
        ("triangle", 2, False),
    ):
        dom = _domain(cell_name)
        V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", cell_name, degree))
        u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
        w = ufl.Coefficient(V)
        form = (1.0 + w * w) * ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
        ir_default = lower_integral_to_ir(analyze_form(form, mode="action"))
        assert not ir_default.use_active_cells
        assert not ir_default.uses_active_cells

        ir_sub = replace(ir_default, name=f"{ir_default.name}_sub", use_active_cells=True)
        assert ir_sub.use_active_cells
        assert ir_sub.uses_active_cells

        # split_jacobian_qdata must propagate use_active_cells to both setup and action IRs
        split = split_jacobian_qdata(ir_sub)
        if split is not None:
            assert split.setup_ir.use_active_cells and split.setup_ir.uses_active_cells
            assert split.action_ir.use_active_cells and split.action_ir.uses_active_cells

        if is_tensor:
            sf_def = plan_sum_factorization(ir_default)
            sf_sub = plan_sum_factorization(ir_sub)
            assert sf_def is not None and sf_sub is not None
            plan_def = select_launch_plan(
                ir_default, scalar_bits=64, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
            )
            plan_sub = select_launch_plan(
                ir_sub, scalar_bits=64, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
            )
            src_def, _, _, _ = generate_tensor_cuda_source(ir_default, sf_def, plan_def)
            src_sub, _, _, _ = generate_tensor_cuda_source(ir_sub, sf_sub, plan_sub)
        else:
            for strat in (ExecutionStrategy.ONE_THREAD_PER_CELL, ExecutionStrategy.WARP_PER_CELL):
                plan_def = select_launch_plan(ir_default, scalar_bits=64, strategy_override=strat)
                plan_sub = select_launch_plan(ir_sub, scalar_bits=64, strategy_override=strat)
                src_def, _, _, _ = generate_simplex_cuda_source(ir_default, plan_def)
                src_sub, _, _, _ = generate_simplex_cuda_source(ir_sub, plan_sub)
                assert "active_cells" not in src_def
                assert "const int* __restrict__ active_cells" in src_sub
                assert "active_cells[" in src_sub
            continue

        assert "active_cells" not in src_def
        assert "const int* __restrict__ active_cells" in src_sub
        assert "active_cells[" in src_sub


def test_unified_3d_slab_count_smem_guard_and_dg0_1tpc() -> None:
    """strategy.py matches emitted 3D smem, enforces 48 KB limit, and skips DG0 fma in 1TPC."""
    import re

    import pytest

    from cufem.cufc.codegen.kernel_simplex import generate_simplex_cuda_source
    from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source
    from cufem.cufc.ir.sum_factorization import STATIC_SMEM_LIMIT_BYTES, plan_sum_factorization

    # 1. 3D hex action with both grad (deriv_axis=0,1,2) and value (deriv_axis=None) -> 2 out slabs
    dom3 = _domain("hexahedron")
    V3 = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 2))
    u3, v3 = ufl.TrialFunction(V3), ufl.TestFunction(V3)
    a3 = (ufl.inner(ufl.grad(u3), ufl.grad(v3)) + u3 * v3) * ufl.dx(
        metadata={"quadrature_degree": 4}
    )
    ir3 = lower_integral_to_ir(analyze_form(a3, mode="action"), scalar_bytes=8)
    sf3 = plan_sum_factorization(ir3)
    assert sf3 is not None
    plan3 = select_launch_plan(
        ir3, scalar_bits=64, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
    )
    src3, _, cpb3, _ = generate_tensor_cuda_source(ir3, sf3, plan3, scalar_type="float64")
    m = re.search(r"__shared__\s+double\s+smem\[(\d+)\];", src3)
    assert m is not None
    assert int(m.group(1)) * 8 == plan3.shared_memory_bytes

    # 2. 3D hex diagonal mode also matches plan.shared_memory_bytes exactly
    ir3_d = lower_integral_to_ir(analyze_form(a3, mode="diagonal"), scalar_bytes=8)
    sf3_d = plan_sum_factorization(ir3_d)
    assert sf3_d is not None
    plan3_d = select_launch_plan(
        ir3_d, scalar_bits=64, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
    )
    src3_d, _, _, _ = generate_tensor_cuda_source(ir3_d, sf3_d, plan3_d, scalar_type="float64")
    md = re.search(r"__shared__\s+double\s+smem\[(\d+)\];", src3_d)
    assert md is not None
    assert int(md.group(1)) * 8 == plan3_d.shared_memory_bytes

    # 3. 48 KB static __shared__ guard raises on override exceeding STATIC_SMEM_LIMIT_BYTES
    with pytest.raises(ValueError, match=str(STATIC_SMEM_LIMIT_BYTES)):
        generate_tensor_cuda_source(
            ir3, sf3, plan3, scalar_type="float64", cells_per_block_override=cpb3 + 100
        )

    # 4. High-order vector 3D hex (>48 KB even for 1 cell) falls back cleanly from sum-fact
    V3_big = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 5, shape=(7,)))
    ub, vb = ufl.TrialFunction(V3_big), ufl.TestFunction(V3_big)
    ab = (ufl.inner(ufl.grad(ub), ufl.grad(vb)) + ufl.inner(ub, vb)) * ufl.dx(
        metadata={"quadrature_degree": 10}
    )
    ir_big = lower_integral_to_ir(analyze_form(ab, mode="action"), scalar_bytes=8)
    plan_big = select_launch_plan(ir_big, scalar_bits=64)
    assert plan_big.strategy not in (
        ExecutionStrategy.BLOCK_3D_SUMFACT,
        ExecutionStrategy.BLOCK_2D_ZSWEEP_SUMFACT,
    )

    # 5. 1TPC DG0 skips c_coeff{ci}_phi table and redundant fma inside the q loop
    dom_tri = _domain("triangle")
    Vt = ufl.FunctionSpace(dom_tri, basix.ufl.element("Lagrange", "triangle", 1))
    Ve = ufl.FunctionSpace(dom_tri, basix.ufl.element("DG", "triangle", 0))
    ut, vt, eps = ufl.TrialFunction(Vt), ufl.TestFunction(Vt), ufl.Coefficient(Ve)
    ir_t = lower_integral_to_ir(
        analyze_form(eps * ufl.inner(ufl.grad(ut), ufl.grad(vt)) * ufl.dx, mode="action")
    )
    eps_idx = next(ce.coeff_index for ce in ir_t.coeff_evals if ce.table.scalar_num_dofs == 1)
    plan_t = select_launch_plan(
        ir_t, scalar_bits=64, strategy_override=ExecutionStrategy.ONE_THREAD_PER_CELL
    )
    src_t, _, _, _ = generate_simplex_cuda_source(ir_t, plan_t)
    assert f"c_coeff{eps_idx}_phi" not in src_t
    assert f"c_dof_{eps_idx} = coeff_dofmap_{eps_idx}[cell];" in src_t
    assert f"u_{eps_idx}_0_0" not in src_t

    # 6. 3D non-collocated vector hex Stage 1 fuses coeff_dofmap loads to P=3 (once per z-layer)
    V3_vec = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)))
    uv3, vv3 = ufl.TrialFunction(V3_vec), ufl.TestFunction(V3_vec)
    av3 = ufl.inner(ufl.grad(uv3), ufl.grad(vv3)) * ufl.dx(metadata={"quadrature_degree": 5})
    ir_v3 = lower_integral_to_ir(analyze_form(av3, mode="action"), scalar_bytes=8)
    sf_v3 = plan_sum_factorization(ir_v3)
    assert sf_v3 is not None
    assert not sf_v3.coeff_plans[0].is_collocated_identity
    plan_v3 = select_launch_plan(
        ir_v3, scalar_bits=64, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
    )
    src_v3, _, _, _ = generate_tensor_cuda_source(ir_v3, sf_v3, plan_v3, scalar_type="float64")
    assert src_v3.count("coeff_dofmap_0[") == 3
    for iz in range(3):
        assert f"const int bdof_{iz} = coeff_dofmap_0[" in src_v3


def test_sumfact_cost_model_warp_efficiency_and_batch_cliffs() -> None:
    """Cost model prefers warp-multiple blocks and avoids batch_size collapse cliffs."""
    import re

    from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source
    from cufem.cufc.ir.sum_factorization import (
        STATIC_SMEM_LIMIT_BYTES,
        compute_sumfact_smem,
        plan_sum_factorization,
    )
    from cufem.cufc.jit.introspection import DeviceInfo

    gh200 = DeviceInfo(
        device_id=0,
        name="NVIDIA GH200 120GB",
        arch="90",
        compute_capability=(9, 0),
        multiprocessor_count=132,
        warp_size=32,
        max_threads_per_block=1024,
        max_threads_per_multiprocessor=2048,
        max_registers_per_block=65536,
        max_registers_per_multiprocessor=65536,
        max_shared_memory_per_block=49152,
        max_shared_memory_per_block_optin=232448,
        max_shared_memory_per_multiprocessor=233472,
        total_constant_memory=65536,
        clock_rate_khz=1980000,
        memory_clock_rate_khz=2619000,
        memory_bus_width_bits=6144,
    )
    dom3 = _domain("hexahedron")

    def _stress(w: ufl.Argument) -> ufl.core.expr.Expr:
        eps = ufl.sym(ufl.grad(w))
        return 2.0 * eps + 1.25 * ufl.tr(eps) * ufl.Identity(3)

    # 1. Warp-lane efficiency: Q2 Poisson FP64 & Q2 elasticity FP32 pick warp multiples
    V_q2 = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 2))
    u, v = ufl.TrialFunction(V_q2), ufl.TestFunction(V_q2)
    ir_bp3 = lower_integral_to_ir(
        analyze_form(ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx, mode="action"),
        scalar_bytes=8,
    )
    plan_bp3 = select_launch_plan(ir_bp3, scalar_bits=64, device_info=gh200)
    assert plan_bp3.threads_per_block % 32 == 0

    V_q2v = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)))
    uv, vv = ufl.TrialFunction(V_q2v), ufl.TestFunction(V_q2v)
    ir_el32 = lower_integral_to_ir(
        analyze_form(ufl.inner(_stress(uv), ufl.grad(vv)) * ufl.dx, mode="action"),
        scalar_bytes=4,
    )
    plan_el32 = select_launch_plan(ir_el32, scalar_bits=32, device_info=gh200)
    assert plan_el32.threads_per_block % 32 == 0

    # Q3 Poisson FP32 stays near-full 4-warp block (cpb=5, 125/128 lanes) instead of doubling
    V_q3 = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 3))
    u3, v3 = ufl.TrialFunction(V_q3), ufl.TestFunction(V_q3)
    ir_q3p = lower_integral_to_ir(
        analyze_form(ufl.inner(ufl.grad(u3), ufl.grad(v3)) * ufl.dx, mode="action"),
        scalar_bytes=4,
    )
    plan_q3p = select_launch_plan(ir_q3p, scalar_bits=32, device_info=gh200)
    assert plan_q3p.cells_per_block == 5

    # 2. Multi-batch sweep cost avoids batch_size=3 -> 1 and 5 -> 1 collapse cliffs
    batch_cases = [
        (
            ufl.inner(uv, vv) * ufl.dx,
            64,
            3,
        ),  # BP2 Q2 vector mass FP64
        (
            ufl.inner(_stress(uv), ufl.grad(vv)) * ufl.dx,
            64,
            3,
        ),  # Elast Q2 default FP64
        (
            ufl.inner(_stress(uv), ufl.grad(vv)) * ufl.dx,
            32,
            3,
        ),  # Elast Q2 default FP32
        (
            ufl.inner(_stress(uv), ufl.grad(vv)) * ufl.dx(metadata={"quadrature_degree": 4}),
            64,
            3,
        ),  # Elast Q2 qdeg=4 FP64
    ]
    for form, sbits, min_batch in batch_cases:
        ir_c = lower_integral_to_ir(analyze_form(form, mode="action"), scalar_bytes=sbits // 8)
        sf_c = plan_sum_factorization(ir_c)
        assert sf_c is not None
        plan_c = select_launch_plan(ir_c, scalar_bits=sbits, device_info=gh200)
        lay_c = compute_sumfact_smem(
            ir_c,
            sf_c,
            scalar_bytes=sbits // 8,
            cells_per_block_override=plan_c.cells_per_block,
        )
        assert lay_c.batch_size >= min_batch
        st = "float32" if sbits == 32 else "float64"
        ctype = "float" if sbits == 32 else "double"
        src_c, bdim_c, cpb_c, _ = generate_tensor_cuda_source(ir_c, sf_c, plan_c, scalar_type=st)
        assert cpb_c == plan_c.cells_per_block
        assert bdim_c == plan_c.block_dim
        m = re.search(rf"__shared__\s+{ctype}\s+smem\[(\d+)\];", src_c)
        assert m is not None
        assert int(m.group(1)) * (sbits // 8) == plan_c.shared_memory_bytes
        assert plan_c.shared_memory_bytes <= STATIC_SMEM_LIMIT_BYTES

    # 3. High block_size (bs=5) Q2 and Q3 remain valid, full-batch, and within 48 KB smem
    for deg, qdeg in ((2, 4), (3, 6)):
        V5 = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", deg, shape=(5,)))
        u5, v5 = ufl.TrialFunction(V5), ufl.TestFunction(V5)
        f5 = (ufl.inner(ufl.grad(u5), ufl.grad(v5)) + 0.5 * ufl.inner(u5, v5)) * ufl.dx(
            metadata={"quadrature_degree": qdeg}
        )
        for sbits in (64, 32):
            ir5 = lower_integral_to_ir(analyze_form(f5, mode="action"), scalar_bytes=sbits // 8)
            sf5 = plan_sum_factorization(ir5)
            assert sf5 is not None
            plan5 = select_launch_plan(ir5, scalar_bits=sbits, device_info=gh200)
            lay5 = compute_sumfact_smem(
                ir5,
                sf5,
                scalar_bytes=sbits // 8,
                cells_per_block_override=plan5.cells_per_block,
            )
            assert lay5.batch_size >= 4
            assert plan5.shared_memory_bytes <= STATIC_SMEM_LIMIT_BYTES


def test_3d_block_planar_smem_accounting_and_indexing() -> None:
    """3D hex kernels use compact block-planar smem + staged 1D tables matching model exactly."""
    import re

    from cufem.cufc.codegen.kernel_tensor import generate_tensor_cuda_source
    from cufem.cufc.ir.qdata_split import split_jacobian_qdata
    from cufem.cufc.ir.sum_factorization import (
        compute_sumfact_smem,
        plan_sum_factorization,
        slab_slice_3d,
    )

    assert slab_slice_3d(4, 1, 8) == 16
    assert slab_slice_3d(4, 2, 8) == 20
    assert slab_slice_3d(4, 2, 4) == 16

    dom3 = _domain("hexahedron")
    dom3_q2 = ufl.Mesh(basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)))
    V1 = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 2))
    V1_curved = ufl.FunctionSpace(dom3_q2, basix.ufl.element("Lagrange", "hexahedron", 2))
    V3 = ufl.FunctionSpace(dom3, basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,)))
    u1, v1, w1 = ufl.TrialFunction(V1), ufl.TestFunction(V1), ufl.Coefficient(V1)
    uc, vc = ufl.TrialFunction(V1_curved), ufl.TestFunction(V1_curved)
    u3, v3, w3 = ufl.TrialFunction(V3), ufl.TestFunction(V3), ufl.Coefficient(V3)
    dx_gl = ufl.dx(metadata={"quadrature_degree": 4})

    # Collocated GLL element
    be_gll = basix.create_tp_element(
        basix.ElementFamily.P, basix.CellType.hexahedron, 2, basix.LagrangeVariant.gll_warped
    )
    Vg = ufl.FunctionSpace(dom3, basix.ufl.wrap_element(be_gll))
    ug, vg = ufl.TrialFunction(Vg), ufl.TestFunction(Vg)
    dx_gll = ufl.dx(metadata={"quadrature_degree": 3, "quadrature_rule": "gll"})

    forms_modes: list[tuple[ufl.Form, str]] = [
        (u1 * v1 * dx_gl, "action"),
        (ufl.inner(ufl.grad(u1), ufl.grad(v1)) * dx_gl, "action"),
        (ufl.inner(ufl.grad(uc), ufl.grad(vc)) * dx_gl, "action"),
        ((ufl.inner(ufl.grad(u1), ufl.grad(v1)) + u1 * v1) * dx_gl, "action"),
        (ufl.inner(ufl.grad(w1), ufl.grad(v1)) * dx_gl, "residual"),
        (ufl.inner(ufl.grad(u1), ufl.grad(v1)) * dx_gl, "diagonal"),
        (ufl.inner(ufl.grad(u3), ufl.grad(v3)) * dx_gl, "block_diagonal"),
        (ufl.inner(ufl.grad(w1), ufl.grad(w1)) * dx_gl, "scalar"),
        (ufl.inner(ufl.grad(ug), ufl.grad(vg)) * dx_gll, "action"),
        (ufl.inner(ufl.grad(w3), ufl.grad(v3)) * dx_gl, "residual"),
    ]

    for form, mode in forms_modes:
        for sbits, st, ctype in ((64, "float64", "double"), (32, "float32", "float")):
            ir = lower_integral_to_ir(analyze_form(form, mode=mode), scalar_bytes=sbits // 8)
            sf = plan_sum_factorization(ir)
            assert sf is not None
            plan = select_launch_plan(
                ir, scalar_bits=sbits, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
            )
            lay = compute_sumfact_smem(
                ir,
                sf,
                scalar_bytes=sbits // 8,
                cells_per_block_override=plan.cells_per_block,
            )
            assert lay.slice_scalars == sf.m1d * sf.m1d
            expected_slab = (
                sf.m1d**3
                if sf.is_diagonal
                else slab_slice_3d(sf.p1d_test, lay.cells_per_block, sbits // 8)
                * max(sf.p1d_test, sf.q1d)
            )
            assert lay.slab_scalars == expected_slab
            if sf.is_diagonal:
                assert lay.table_scalars == 0
            else:
                assert lay.table_scalars > 0

            src, _, _, _ = generate_tensor_cuda_source(ir, sf, plan, scalar_type=st)
            m = re.search(rf"__shared__\s+{ctype}\s+smem\[(\d+)\];", src)
            assert m is not None
            emitted_scalars = int(m.group(1))
            if mode == "scalar":
                m_red = re.search(rf"__shared__\s+{ctype}\s+s_red\[(\d+)\];", src)
                assert m_red is not None
                emitted_scalars += int(m_red.group(1))
            assert emitted_scalars * (sbits // 8) == plan.shared_memory_bytes
            assert "const int cell_base = local_cell *" in src
            assert "const int tid = cell_base + ty *" in src
            assert "tx * pad_M" not in src
            assert "s_cell" not in src
            if not sf.is_diagonal:
                assert "s_t0_B" in src

    # Also verify qdata_setup mode in 3D matches exact block-planar accounting
    F_nl = (1.0 + ufl.inner(ufl.grad(w1), ufl.grad(w1))) * ufl.inner(ufl.grad(w1), ufl.grad(v1))
    ir_nl = lower_integral_to_ir(
        analyze_form(ufl.derivative(F_nl * dx_gl, w1, u1), mode="action"), scalar_bytes=8
    )
    split = split_jacobian_qdata(ir_nl)
    assert split is not None
    sf_s = plan_sum_factorization(split.setup_ir)
    assert sf_s is not None
    plan_s = select_launch_plan(
        split.setup_ir, scalar_bits=64, strategy_override=ExecutionStrategy.BLOCK_3D_SUMFACT
    )
    src_s, _, _, _ = generate_tensor_cuda_source(
        split.setup_ir, sf_s, plan_s, scalar_type="float64"
    )
    ms = re.search(r"__shared__\s+double\s+smem\[(\d+)\];", src_s)
    assert ms is not None
    assert int(ms.group(1)) * 8 == plan_s.shared_memory_bytes
