"""Pure-CPU unit tests for cufem.cufc.frontend (UFL analysis & Basix tabulation)."""

from __future__ import annotations

import basix
import basix.ufl
import numpy as np
import pytest
import ufl

from cufem.cufc.frontend import (
    analyze_form,
    build_quadrature_rule,
    extract_basix_element,
    extract_block_forms,
    prepare_action_form,
    prepare_adjoint_action_form,
    prepare_jacobian_action_form,
    tabulate_element,
)


def _make_domain(cell_name: str, coord_degree: int = 1) -> ufl.Mesh:
    gdim = {
        "interval": 1,
        "triangle": 2,
        "quadrilateral": 2,
        "tetrahedron": 3,
        "hexahedron": 3,
    }[cell_name]
    coord_el = basix.ufl.element("Lagrange", cell_name, coord_degree, shape=(gdim,))
    return ufl.Mesh(coord_el)


@pytest.mark.parametrize(
    ("cell_name", "coord_degree", "expected_affine"),
    [
        ("interval", 1, True),
        ("triangle", 1, True),
        ("triangle", 2, False),
        ("quadrilateral", 1, False),
        ("tetrahedron", 1, True),
        ("tetrahedron", 2, False),
        ("hexahedron", 1, False),
    ],
)
def test_analyze_poisson_action_and_affine_detection(
    cell_name: str,
    coord_degree: int,
    expected_affine: bool,
) -> None:
    domain = _make_domain(cell_name, coord_degree=coord_degree)
    el = basix.ufl.element("Lagrange", cell_name, 2)
    V = ufl.FunctionSpace(domain, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    kappa = ufl.Coefficient(V)
    alpha = ufl.Constant(domain)
    a = (kappa * ufl.inner(ufl.grad(u), ufl.grad(v)) + alpha * u * v) * ufl.dx

    spec = analyze_form(a, mode="action")
    assert spec.mode == "action"
    assert spec.rank == 1
    assert spec.cell_name == cell_name
    assert spec.is_affine is expected_affine
    assert len(spec.arguments) == 1
    assert len(spec.coefficients) == 2
    assert len(spec.constants) == 1
    assert spec.action_coefficient is not None
    assert spec.action_coefficient_index is not None
    assert spec.coefficients[spec.action_coefficient_index] == spec.action_coefficient
    assert len(spec.integrals) == 1
    assert spec.integrals[0].integral_type == "cell"
    assert spec.integrals[0].quadrature_degree >= 2


def test_prepare_adjoint_and_jacobian_action() -> None:
    domain = _make_domain("triangle")
    el = basix.ufl.element("Lagrange", "triangle", 2)
    V = ufl.FunctionSpace(domain, el)
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    V_vec = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "triangle", 1, shape=(2,)))
    b_vec = ufl.Coefficient(V_vec)

    # Non-symmetric advection-diffusion bilinear form
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) + ufl.dot(b_vec, ufl.grad(u)) * v) * ufl.dx
    adj_form, adj_x = prepare_adjoint_action_form(a)
    adj_spec = analyze_form(adj_form, mode="action", action_coefficient=adj_x)
    assert adj_spec.rank == 1
    assert adj_spec.action_coefficient == adj_x
    assert adj_spec.action_coefficient_index is not None

    # Nonlinear p-Laplacian residual F(u_state; v)
    u_state = ufl.Coefficient(V)
    eps = ufl.Constant(domain)
    grad_u = ufl.grad(u_state)
    F = ((eps + ufl.inner(grad_u, grad_u)) * ufl.inner(grad_u, ufl.grad(v))) * ufl.dx
    J_action, dx_coeff = prepare_jacobian_action_form(F, u_state)
    j_spec = analyze_form(J_action, mode="action", action_coefficient=dx_coeff)
    assert j_spec.rank == 1
    assert j_spec.action_coefficient == dx_coeff
    assert j_spec.action_coefficient_index is not None
    assert u_state in j_spec.coefficients
    assert dx_coeff in j_spec.coefficients


def test_diagonal_mode_validation() -> None:
    domain = _make_domain("hexahedron")
    V2 = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "hexahedron", 2))
    V1 = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "hexahedron", 1))
    u, v = ufl.TrialFunction(V2), ufl.TestFunction(V2)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx

    diag_spec = analyze_form(a, mode="diagonal")
    assert diag_spec.mode == "diagonal"
    assert diag_spec.rank == 2

    # Mismatched test/trial spaces must fail cleanly
    a_rect = ufl.inner(ufl.TrialFunction(V1), ufl.TestFunction(V2)) * ufl.dx
    with pytest.raises(ValueError, match="identical test and trial"):
        analyze_form(a_rect, mode="diagonal")

    # Non-bilinear form must fail cleanly
    with pytest.raises(ValueError, match="bilinear"):
        prepare_action_form(ufl.TestFunction(V2) * ufl.dx)


def test_quadrature_metadata_and_facets() -> None:
    domain = _make_domain("quadrilateral")
    V = ufl.FunctionSpace(domain, basix.ufl.element("Lagrange", "quadrilateral", 3))
    u, v = ufl.TrialFunction(V), ufl.TestFunction(V)
    dx_gll = ufl.dx(metadata={"quadrature_degree": 5, "quadrature_rule": "gll"})
    a = (
        ufl.inner(ufl.grad(u), ufl.grad(v)) * dx_gll
        + u * v * ufl.ds
        + ufl.inner(ufl.jump(u), ufl.jump(v)) * ufl.dS
    )
    spec = analyze_form(a, mode="action")
    by_type = {ig.integral_type: ig for ig in spec.integrals}
    assert set(by_type) == {"cell", "exterior_facet", "interior_facet"}
    assert by_type["cell"].quadrature_degree == 5
    assert by_type["cell"].quadrature_rule == "gll"


def test_extract_block_forms_stokes() -> None:
    domain = _make_domain("triangle")
    el_u = basix.ufl.element("Lagrange", "triangle", 2, shape=(2,))
    el_p = basix.ufl.element("Lagrange", "triangle", 1)
    W = ufl.FunctionSpace(domain, basix.ufl.mixed_element([el_u, el_p]))
    u, p = ufl.TrialFunctions(W)
    v, q = ufl.TestFunctions(W)
    a = (ufl.inner(ufl.grad(u), ufl.grad(v)) - p * ufl.div(v) - q * ufl.div(u)) * ufl.dx

    blocks = extract_block_forms(a)
    assert len(blocks) == 2
    assert len(blocks[0]) == 2
    assert blocks[0][0] is not None
    assert blocks[0][1] is not None
    assert blocks[1][0] is not None
    assert blocks[1][1] is None

    with pytest.raises(TypeError, match="mixed element"):
        extract_basix_element(W.ufl_element())


@pytest.mark.parametrize(
    ("cell_type", "expected_vol"),
    [
        (basix.CellType.interval, 1.0),
        (basix.CellType.triangle, 0.5),
        (basix.CellType.quadrilateral, 1.0),
        (basix.CellType.tetrahedron, 1.0 / 6.0),
        (basix.CellType.hexahedron, 1.0),
    ],
)
def test_quadrature_rule_exact_volume_and_monomial(
    cell_type: basix.CellType,
    expected_vol: float,
) -> None:
    q = build_quadrature_rule(cell_type, degree=4)
    np.testing.assert_allclose(np.sum(q.weights), expected_vol, rtol=1e-13)
    # Integrate x_0^2 over reference cell
    expected_x2 = {
        basix.CellType.interval: 1.0 / 3.0,
        basix.CellType.triangle: 1.0 / 12.0,
        basix.CellType.quadrilateral: 1.0 / 3.0,
        basix.CellType.tetrahedron: 1.0 / 60.0,
        basix.CellType.hexahedron: 1.0 / 3.0,
    }[cell_type]
    val = float(np.dot(q.weights, q.points[:, 0] ** 2))
    np.testing.assert_allclose(val, expected_x2, rtol=1e-13)


@pytest.mark.parametrize("cell_type", [basix.CellType.triangle, basix.CellType.tetrahedron])
@pytest.mark.parametrize("degree", [1, 2, 3, 4])
def test_simplex_tabulation_partition_of_unity(cell_type: basix.CellType, degree: int) -> None:
    q = build_quadrature_rule(cell_type, degree=2 * degree)
    el = basix.ufl.element("Lagrange", cell_type.name, degree)
    tab = tabulate_element(el, q)
    assert tab.tensor_product is None
    assert tab.block_size == 1
    np.testing.assert_allclose(np.sum(tab.values, axis=1), 1.0, atol=1e-13)
    np.testing.assert_allclose(np.sum(tab.derivatives, axis=2), 0.0, atol=1e-12)


@pytest.mark.parametrize("cell_type", [basix.CellType.quadrilateral, basix.CellType.hexahedron])
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
@pytest.mark.parametrize("use_tp_element", [True, False])
def test_tensor_product_kronecker_and_dof_permutation(
    cell_type: basix.CellType,
    degree: int,
    use_tp_element: bool,
) -> None:
    dim = 2 if cell_type == basix.CellType.quadrilateral else 3
    q = build_quadrature_rule(cell_type, degree=2 * degree, rule_name="default")
    assert q.is_tensor_product

    if use_tp_element:
        be = basix.create_tp_element(
            basix.ElementFamily.P, cell_type, degree, basix.LagrangeVariant.gll_warped
        )
        el = basix.ufl.wrap_element(be)
    else:
        el = basix.ufl.element(
            "Lagrange", cell_type.name, degree, lagrange_variant=basix.LagrangeVariant.gll_warped
        )

    tab = tabulate_element(el, q)
    assert tab.tensor_product is not None
    tp = tab.tensor_product
    assert tp.dim == dim
    if use_tp_element:
        assert tp.dof_permutation is None
    elif degree >= 2:
        # Standard Basix quad/hex degree >= 2 uses entity ordering, so permutation is required
        assert tp.dof_permutation is not None

    # Verify Kronecker product matches ND values AND every partial derivative
    perm = tp.dof_permutation
    vals_ordered = tab.values[:, perm] if perm is not None else tab.values
    kron_v = tp.basis_1d[0]
    for ax in range(1, dim):
        kron_v = np.kron(kron_v, tp.basis_1d[ax])
    np.testing.assert_allclose(vals_ordered, kron_v, atol=1e-12)

    for deriv_ax in range(dim):
        deriv_ordered = (
            tab.derivatives[deriv_ax][:, perm] if perm is not None else tab.derivatives[deriv_ax]
        )
        kron_d = tp.deriv_1d[0] if deriv_ax == 0 else tp.basis_1d[0]
        for ax in range(1, dim):
            factor = tp.deriv_1d[ax] if deriv_ax == ax else tp.basis_1d[ax]
            kron_d = np.kron(kron_d, factor)
        np.testing.assert_allclose(deriv_ordered, kron_d, atol=1e-11)


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6])
def test_gll_collocated_identity_detection(degree: int) -> None:
    be = basix.create_tp_element(
        basix.ElementFamily.P,
        basix.CellType.hexahedron,
        degree,
        basix.LagrangeVariant.gll_warped,
    )
    el = basix.ufl.wrap_element(be)

    # Collocated GLL quadrature (n_q1d == degree + 1 -> exactness 2*degree - 1)
    q_col = build_quadrature_rule(
        basix.CellType.hexahedron, degree=max(2 * degree - 1, 1), rule_name="gll"
    )
    tab_col = tabulate_element(el, q_col)
    assert tab_col.tensor_product is not None
    assert tab_col.tensor_product.is_collocated_identity

    # Over-integrated Gauss-Legendre rule must NOT be marked collocated identity
    q_over = build_quadrature_rule(
        basix.CellType.hexahedron, degree=2 * degree + 2, rule_name="gl"
    )
    tab_over = tabulate_element(el, q_over)
    assert tab_over.tensor_product is not None
    assert not tab_over.tensor_product.is_collocated_identity


def test_blocked_vector_element_tabulation() -> None:
    q = build_quadrature_rule(basix.CellType.hexahedron, degree=4)
    el_vec = basix.ufl.element("Lagrange", "hexahedron", 2, shape=(3,))
    tab = tabulate_element(el_vec, q)
    assert tab.block_size == 3
    assert tab.value_shape == (3,)
    assert tab.scalar_num_dofs == 27
    assert tab.num_dofs == 81
    assert tab.tensor_product is not None
    assert tab.tensor_product.num_dofs_1d == (3, 3, 3)


def test_ufl_variable_and_diff_stripping_and_lowering() -> None:
    """ufl.variable / ufl.diff forms strip Variable nodes cleanly and lower across all modes."""
    from ufl.classes import Variable
    from ufl.corealg.traversal import unique_pre_traversal

    from cufem.cufc.ir.gpu_ir import lower_integral_to_ir

    dom = ufl.Mesh(basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    V = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "quadrilateral", 1))
    Vv = ufl.FunctionSpace(dom, basix.ufl.element("Lagrange", "quadrilateral", 1, shape=(2,)))
    c, v = ufl.Coefficient(V), ufl.TestFunction(V)
    u, vv = ufl.Coefficient(Vv), ufl.TestFunction(Vv)

    # 1. Scalar variable + ufl.diff (e.g., Cahn-Hilliard double-well potential)
    c_var = ufl.variable(c)
    f_ch = ufl.diff(100.0 * c_var**2 * (1.0 - c_var) ** 2, c_var) * v * ufl.dx

    # 2. Vector variable + ufl.diff (p-Laplacian)
    g = ufl.variable(ufl.grad(c))
    f_plap = ufl.dot(ufl.diff((1.0 + ufl.dot(g, g)) ** 1.5, g), ufl.grad(v)) * ufl.dx

    # 3. Nested 2nd-order tensor variables (Neo-Hookean F -> C -> Ic, J -> psi -> P)
    F_mat = ufl.variable(ufl.Identity(2) + ufl.grad(u))
    C = ufl.variable(F_mat.T * F_mat)
    Ic = ufl.variable(ufl.tr(C))
    Jdet = ufl.variable(ufl.det(F_mat))
    psi = 0.5 * (Ic - 2.0) - ufl.ln(Jdet) + 0.5 * ufl.ln(Jdet) ** 2
    f_nh = ufl.inner(ufl.diff(psi, F_mat), ufl.grad(vv)) * ufl.dx

    # 4. Plain variable (no diff) and grad(variable(c))
    w = ufl.variable(c * c)
    f_plain = (w * v + ufl.dot(ufl.grad(ufl.variable(c)), ufl.grad(v))) * ufl.dx

    # 5. Restricted variable on dS and ds
    f_facet = (
        ufl.avg(ufl.diff(c_var**3, c_var)) * ufl.jump(v) * ufl.dS
        + ufl.diff(c_var**2, c_var) * v * ufl.ds
    )

    cases = [
        (f_ch, "residual"),
        (ufl.derivative(f_ch, c), "action"),
        (ufl.derivative(f_ch, c), "diagonal"),
        (f_plap, "residual"),
        (ufl.derivative(f_plap, c), "action"),
        (f_nh, "residual"),
        (ufl.derivative(f_nh, u), "action"),
        (ufl.derivative(f_nh, u), "block_diagonal"),
        (psi * ufl.dx, "scalar"),
        (f_plain, "residual"),
        (f_facet, "residual"),
    ]
    for form, mode in cases:
        spec = analyze_form(form, mode=mode)
        for idx, itg in enumerate(spec.integrals):
            assert not any(isinstance(n, Variable) for n in unique_pre_traversal(itg.integrand))
            ir = lower_integral_to_ir(spec, integral_index=idx)
            assert len(ir.qpoint_graph.nodes) > 0

    # Strip-variable numerical equivalence vs analytic derivative for scalar double-well
    from cufem.cufc.ir.graph import OpKind, ScalarGraph

    def _eval_graph(graph: ScalarGraph, root: int, c_val: float) -> float:
        vals: dict[int, float] = {}
        for node in graph.nodes:
            if node.op == OpKind.LITERAL:
                assert node.value is not None
                vals[node.id] = float(node.value)
            elif node.op in (OpKind.QUAD_WEIGHT, OpKind.JACOBIAN_DET):
                vals[node.id] = 1.0
            elif node.op == OpKind.COEFF_VAL:
                vals[node.id] = c_val
            elif node.op == OpKind.ADD:
                vals[node.id] = vals[node.args[0]] + vals[node.args[1]]
            elif node.op == OpKind.SUB:
                vals[node.id] = vals[node.args[0]] - vals[node.args[1]]
            elif node.op == OpKind.MUL:
                vals[node.id] = vals[node.args[0]] * vals[node.args[1]]
            elif node.op == OpKind.NEG:
                vals[node.id] = -vals[node.args[0]]
            elif node.op == OpKind.ABS:
                vals[node.id] = abs(vals[node.args[0]])
            elif node.op == OpKind.POW:
                vals[node.id] = vals[node.args[0]] ** vals[node.args[1]]
            else:
                raise AssertionError(f"Unexpected op {node.op}")
        return vals[root]

    ir_var = lower_integral_to_ir(analyze_form(f_ch, mode="residual"))
    for c_sample in (0.0, 0.25, 0.5, 0.63, 1.0):
        got = _eval_graph(ir_var.qpoint_graph, ir_var.fluxes[0].node_id, c_sample)
        expected = 200.0 * c_sample * (1.0 - c_sample) * (1.0 - 2.0 * c_sample)
        assert got == pytest.approx(expected, abs=1e-12)


def test_p_transfer_tp_factorization_and_codegen() -> None:
    """Verify 1D TP transfer extraction and sum-fact vs SoA 1TPC CUDA codegen."""
    from cufem.petsc.pmultigrid import _extract_tp_transfer_1d, _generate_p_transfer_source

    for cell_name, dim in (("quadrilateral", 2), ("hexahedron", 3)):
        for variant in (basix.LagrangeVariant.equispaced, basix.LagrangeVariant.gll_warped):
            for p_c, p_f in ((1, 2), (1, 3), (2, 3)):
                el_c = basix.ufl.element("Lagrange", cell_name, p_c, variant)
                el_f = basix.ufl.element("Lagrange", cell_name, p_f, variant)
                be_c, be_f = el_c.basix_element, el_f.basix_element
                interp = np.asarray(
                    basix.compute_interpolation_operator(be_c, be_f), dtype=np.float64
                )
                tp = _extract_tp_transfer_1d(be_c, be_f, interp)
                assert tp is not None
                assert tp.dim == dim
                assert tp.m_c == p_c + 1
                assert tp.m_f == p_f + 1
                assert tp.isotropic

                for stype, fma_tok, zero_tok, one_tok in (
                    ("float64", "fma(", "0.0", "1.0"),
                    ("float32", "fmaf(", "0.0f", "1.0f"),
                ):
                    src, block_threads, cpb = _generate_p_transfer_source(
                        interp, 3, stype, f"p{p_c}_p{p_f}_{cell_name}", tp_data=tp
                    )
                    assert "__shared__" in src
                    assert "c_I0" in src
                    assert fma_tok in src
                    assert f"== {one_tok}" in src
                    assert f"? {zero_tok}" in src
                    assert block_threads % cpb == 0
                    # Shared memory estimate must stay within 48 KB static limit
                    sbytes = 4 if stype == "float32" else 8
                    if dim == 2:
                        smem_bytes = max(tp.m_c**2, tp.m_c * tp.m_f) * cpb * sbytes
                    else:
                        smem_bytes = (
                            (tp.m_c * tp.m_f * tp.m_f + tp.m_c * tp.m_f * tp.m_c) * cpb * sbytes
                        )
                    assert smem_bytes <= 49152

        # Coarsening (p=2 -> p=1) fails m_c <= m_f check and falls back cleanly
        el_hi = basix.ufl.element("Lagrange", cell_name, 2, basix.LagrangeVariant.gll_warped)
        el_lo = basix.ufl.element("Lagrange", cell_name, 1, basix.LagrangeVariant.gll_warped)
        interp_rev = np.asarray(
            basix.compute_interpolation_operator(el_hi.basix_element, el_lo.basix_element),
            dtype=np.float64,
        )
        assert _extract_tp_transfer_1d(el_hi.basix_element, el_lo.basix_element, interp_rev) is None

    for cell_name in ("interval", "triangle", "tetrahedron"):
        el_c = basix.ufl.element("Lagrange", cell_name, 1)
        el_f = basix.ufl.element("Lagrange", cell_name, 2)
        interp = np.asarray(
            basix.compute_interpolation_operator(el_c.basix_element, el_f.basix_element),
            dtype=np.float64,
        )
        assert _extract_tp_transfer_1d(el_c.basix_element, el_f.basix_element, interp) is None
        src_f64, bt, cpb = _generate_p_transfer_source(interp, 1, "float64", f"p1_p2_{cell_name}")
        assert "__shared__" not in src_f64
        assert "* num_cells + cell" in src_f64
        assert bt == 128 and cpb == 128
        src_f32, _, _ = _generate_p_transfer_source(interp, 1, "float32", f"p1_p2_{cell_name}")
        assert "fmaf(" in src_f32
        assert "== 1.0f" in src_f32
        assert "? 0.0f" in src_f32
