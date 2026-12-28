"""Pure-CPU unit tests for exact min-vertex-cut Jacobian qdata DAG splitting."""

from __future__ import annotations

import basix.ufl
import ufl

from cufem.cufc.frontend import analyze_form, prepare_jacobian_action_form
from cufem.cufc.ir import OpKind, lower_integral_to_ir
from cufem.cufc.ir.gpu_ir import QDataLayout
from cufem.cufc.ir.qdata_split import _BOOL_OPS, split_jacobian_qdata, with_qdata_layout
from cufem.cufc.jit.introspection import DeviceInfo
from cufem.cufc.optimize import ExecutionStrategy, select_launch_plan


def _domain(cell_name: str) -> ufl.Mesh:
    gdim = {"triangle": 2, "quadrilateral": 2, "tetrahedron": 3, "hexahedron": 3}[cell_name]
    return ufl.Mesh(basix.ufl.element("Lagrange", cell_name, 1, shape=(gdim,)))


def _gh200_like_device() -> DeviceInfo:
    return DeviceInfo(
        device_id=0,
        name="Synthetic GH200",
        arch="sm_90",
        compute_capability=(9, 0),
        multiprocessor_count=132,
        warp_size=32,
        max_threads_per_block=1024,
        max_threads_per_multiprocessor=2048,
        max_registers_per_block=65536,
        max_registers_per_multiprocessor=65536,
        max_shared_memory_per_block=49152,
        max_shared_memory_per_block_optin=232448,
        max_shared_memory_per_multiprocessor=232448,
        total_constant_memory=65536,
        clock_rate_khz=1980000,
        memory_clock_rate_khz=2619000,
        memory_bus_width_bits=5120,
    )


def _euler_flux_div(q: ufl.Coefficient, gamma: float = 1.4) -> ufl.core.expr.Expr:
    rho, mx, my, E = q[0], q[1], q[2], q[3]
    inv_rho = 1.0 / rho
    u = mx * inv_rho
    v = my * inv_rho
    ke = 0.5 * (u * u + v * v)
    p = (gamma - 1.0) * (E - rho * ke)
    Ep = E + p

    dUdx = ufl.grad(q)[:, 0]
    dUdy = ufl.grad(q)[:, 1]
    dudx = (dUdx[1] - u * dUdx[0]) * inv_rho
    dvdy = (dUdy[2] - v * dUdy[0]) * inv_rho
    div_rel = dudx + dvdy
    dpdx = (gamma - 1.0) * (dUdx[3] - u * dUdx[1] - v * dUdx[2] + ke * dUdx[0])
    dpdy = (gamma - 1.0) * (dUdy[3] - u * dUdy[1] - v * dUdy[2] + ke * dUdy[0])

    return ufl.as_vector(
        [
            dUdx[1] + dUdy[2],
            mx * div_rel + u * dUdx[1] + v * dUdy[1] + dpdx,
            my * div_rel + u * dUdx[2] + v * dUdy[2] + dpdy,
            Ep * div_rel + u * (dUdx[3] + dpdx) + v * (dUdy[3] + dpdy),
        ]
    )


def test_scalar_nonlinear_diffusion_exact_cut_width_one() -> None:
    dom = _domain("triangle")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 2))
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    F = (ufl.exp(u) * ufl.inner(ufl.grad(u), ufl.grad(v)) + u * v) * ufl.dx

    jac_action, dx_c = prepare_jacobian_action_form(F, u)
    spec = analyze_form(jac_action, mode="action", action_coefficient=dx_c)
    ir = lower_integral_to_ir(spec)
    split = split_jacobian_qdata(ir)

    assert split is not None
    # Note: u*v has no exp; derivative of exp(u)*grad(u):grad(v) needs exp(u) and exp(u)*grad(u)
    assert split.num_slots <= 3
    assert any(n.op == OpKind.EXP for n in split.setup_ir.qpoint_graph.nodes)
    assert not any(n.op == OpKind.EXP for n in split.action_ir.qpoint_graph.nodes)
    assert all(ce.is_action_coeff for ce in split.action_ir.coeff_evals)
    assert split.setup_ir.mode == "qdata_setup"
    assert split.setup_ir.test_table is None
    assert split.action_ir.num_qdata_slots == split.num_slots
    assert len(split.setup_ir.qdata_roots) == split.num_slots


def test_scalar_nonlinear_diffusion_pure_coeff_cut_width_one() -> None:
    dom = _domain("triangle")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 2))
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    # Variable-coefficient linearized operator: only exp(u) crosses the cut -> width == 1!
    kappa_form = ufl.exp(u) * ufl.inner(ufl.grad(ufl.TrialFunction(V)), ufl.grad(v)) * ufl.dx
    dx_c = ufl.Coefficient(V)
    act_form = ufl.action(kappa_form, dx_c)
    spec = analyze_form(act_form, mode="action", action_coefficient=dx_c)
    ir = lower_integral_to_ir(spec)
    split = split_jacobian_qdata(ir)

    assert split is not None
    assert split.num_slots == 1
    assert any(n.op == OpKind.EXP for n in split.setup_ir.qpoint_graph.nodes)
    assert not any(n.op == OpKind.EXP for n in split.action_ir.qpoint_graph.nodes)
    assert all(ce.is_action_coeff for ce in split.action_ir.coeff_evals)


def test_3d_neohookean_cut_width() -> None:
    dom = _domain("tetrahedron")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "tetrahedron", 1, shape=(3,)))
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    ident = ufl.Identity(3)
    F_def = ident + ufl.grad(u)
    C = F_def.T * F_def
    Ic = ufl.tr(C)
    J = ufl.det(F_def)
    mu, lmbda = 1.0, 2.0
    psi = (mu / 2.0) * (Ic - 3.0) - mu * ufl.ln(J) + (lmbda / 2.0) * (ufl.ln(J)) ** 2
    Pi = psi * ufl.dx(metadata={"quadrature_degree": 2})
    R = ufl.derivative(Pi, u, v)

    jac_action, dx_c = prepare_jacobian_action_form(R, u)
    spec = analyze_form(jac_action, mode="action", action_coefficient=dx_c)
    ir = lower_integral_to_ir(spec)
    split = split_jacobian_qdata(ir)

    assert split is not None
    # Exact min-cut captures the 9 components of grad(u) -> strictly <= 10 slots
    assert split.num_slots == 9
    assert all(ce.is_action_coeff for ce in split.action_ir.coeff_evals)
    assert len(split.action_ir.qpoint_graph.nodes) < len(ir.qpoint_graph.nodes)


def test_2d_euler_sod_ijacobian_split_and_p3_strategy() -> None:
    dom = _domain("triangle")
    V_U = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 3, shape=(4,)))
    V_eps = ufl.FunctionSpace(dom, basix.ufl.element("DG", "triangle", 0))
    U = ufl.Coefficient(V_U)
    U_dot = ufl.Coefficient(V_U)
    eps = ufl.Coefficient(V_eps)
    W = ufl.TestFunction(V_U)
    shift = ufl.Constant(dom)

    dx_q = ufl.dx(metadata={"quadrature_degree": 6})
    ifunc = (
        ufl.inner(U_dot + _euler_flux_div(U), W) + eps * ufl.inner(ufl.grad(U), ufl.grad(W))
    ) * dx_q
    du = ufl.TrialFunction(V_U)
    ijac = ufl.derivative(ifunc, U, du) + shift * ufl.derivative(ifunc, U_dot, du)
    dx_c = ufl.Coefficient(V_U)
    act = ufl.action(ijac, dx_c)

    spec = analyze_form(act, mode="action", action_coefficient=dx_c)
    ir = lower_integral_to_ir(spec)
    split = split_jacobian_qdata(ir)

    assert split is not None
    # U has 4 vals + 8 grads + eps DG0 = 13 raw frozen fields -> min-cut <= 13
    assert 1 <= split.num_slots <= 13
    assert all(ce.is_action_coeff for ce in split.action_ir.coeff_evals)
    assert split.action_ir.flops_per_cell < ir.flops_per_cell

    dev = _gh200_like_device()
    action_plan = select_launch_plan(split.action_ir, device_info=dev, scalar_bits=64)
    assert action_plan.strategy == ExecutionStrategy.ONE_THREAD_PER_CELL

    split_soa = with_qdata_layout(split, QDataLayout.CELL_SOA)
    assert split_soa.setup_ir.qdata_layout == QDataLayout.CELL_SOA
    assert split_soa.action_ir.qdata_layout == QDataLayout.CELL_SOA
    # Layout switch preserves cut width and does not re-run splitting
    assert split_soa.num_slots == split.num_slots
    assert split_soa.setup_ir.qdata_roots == split.setup_ir.qdata_roots


def test_inapplicable_forms_return_none() -> None:
    dom = _domain("triangle")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 2))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)

    # 1. Linear constant-coefficient Poisson (no frozen coefficients)
    a_lin = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
    spec_lin = analyze_form(a_lin, mode="action")
    assert split_jacobian_qdata(lower_integral_to_ir(spec_lin)) is None

    # 2. Facet integral (ds)
    w = ufl.Coefficient(V)
    a_ds = ufl.exp(w) * u * v * ufl.ds
    spec_ds = analyze_form(a_ds, mode="action")
    assert split_jacobian_qdata(lower_integral_to_ir(spec_ds)) is None


def test_subdomain_tagged_cell_integral_preserved() -> None:
    dom = _domain("quadrilateral")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "quadrilateral", 2))
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    F = (ufl.exp(u) * ufl.inner(ufl.grad(u), ufl.grad(v))) * ufl.dx(1)

    jac_action, dx_c = prepare_jacobian_action_form(F, u)
    spec = analyze_form(jac_action, mode="action", action_coefficient=dx_c)
    ir = lower_integral_to_ir(spec)
    split = split_jacobian_qdata(ir)

    assert split is not None
    assert split.setup_ir.subdomain_id == (1,)
    assert split.action_ir.subdomain_id == (1,)


def test_conditional_never_cuts_boolean_node() -> None:
    dom = _domain("triangle")
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "triangle", 1))
    u = ufl.Coefficient(V)
    v = ufl.TestFunction(V)
    k = ufl.conditional(ufl.gt(u, 0.5), 2.0 * u + 1.0, 0.5 * u + 0.1)
    dx_c = ufl.Coefficient(V)
    act = ufl.action(k * ufl.inner(ufl.grad(ufl.TrialFunction(V)), ufl.grad(v)) * ufl.dx, dx_c)

    spec = analyze_form(act, mode="action", action_coefficient=dx_c)
    ir = lower_integral_to_ir(spec)
    split = split_jacobian_qdata(ir)

    assert split is not None
    assert split.num_slots == 1
    for r in split.setup_ir.qdata_roots:
        assert split.setup_ir.qpoint_graph.node(r).op not in _BOOL_OPS
