# UFL Internals and Symbolic Transformations for Matrix-Free GPU FEM

This document explains how the **Unified Form Language (UFL)** represents variational forms, what preprocessing algorithms it provides, and how `cufem.cufc` leverages UFL's symbolic transformations (`ufl.action`, `ufl.derivative`, `ufl.adjoint`, `compute_form_data`, etc.) for matrix-free GPU-resident solves.

---

## 1. How UFL Represents a Variational Form

A UFL `Form` is a sum of `Integral` objects over mesh domains (`dx` for cells, `ds` for exterior facets, `dS` for interior facets):

```python
a = ufl.inner(ufl.grad(u), ufl.grad(v)) * ufl.dx
```

Every integrand is an immutable **expression tree (DAG)** whose leaves (`Terminal` nodes) fall into four categories:
1. **`Argument`** (basis functions):
   - `TestFunction(V)` → `Argument(V, number=0)`
   - `TrialFunction(V)` → `Argument(V, number=1)`
   - The **arity** (rank) of a form is the number of distinct `Argument`s:
     - Rank 0: Functional (scalar output)
     - Rank 1: Linear form (vector output — **the core target of matrix-free GPU evaluation**)
     - Rank 2: Bilinear form (matrix — in `cufc`, converted to rank-1 action or rank-1 diagonal!)
2. **`Coefficient`**: Discrete finite element functions (e.g., current solution $u_k$, velocity field, spatially varying material parameter, or the input vector $x$ in a matrix-free matvec $y = A x$).
3. **`Constant`**: Spatially uniform parameters (e.g., $\Delta t$, viscosity $\nu$, penalty parameter $\alpha$) — ideal candidates for CUDA **kernel arguments** or **`__constant__` memory**.
4. **`GeometricQuantity`**: `SpatialCoordinate`, `FacetNormal`, `CellDiameter`, `CellVolume`, `FacetArea`, `Circumradius`, `MinCellEdgeLength`, `MaxCellEdgeLength`, `Jacobian`, `JacobianInverse`, `JacobianDeterminant`, `CellFacetJacobian`, `ReferenceNormal`, `ReferenceCellVolume`, `ReferenceFacetVolume`, `CellVertices`, and `CellEdgeVectors`.
   - On `interval`, `triangle`, `quadrilateral`, `tetrahedron`, and `hexahedron` across `dx`, `ds`, and `dS` (including restricted `h('+')` / `h('-')` in DG SIPG forms), `cufem.cufc` lowers `CellVertices` and `CellEdgeVectors` to `OpKind.CELL_VERTEX` terminals (`s_coords` with inverse `dof_permutation` mapping in sum-factorized quad/hex kernels; per-facet register preload `Xv_{v}_{r}` / `Xv_m_{v}_{r}` in facet kernels) and lowers `ReferenceCellVolume` / `ReferenceFacetVolume` directly to scalar literals.
   - Because UFL leaves `CellVolume` and `FacetArea` unlowered on non-affine `quadrilateral` and `hexahedron` cells, `graph.py` lowers them directly: exact planar diagonal cross-product area for quads, `|det J|` for hexes, and `||J · CFJ||` / `||(J · CFJ[:,0]) × (J · CFJ[:,1])||` for quad/hex `FacetArea`.

---

## 2. UFL Methods Critical to Matrix-Free GPU Solves

### 2.1 `ufl.action(form, coefficient)` — Bilinear Form → Matrix-Free Matvec
For any linear PDE defined by a bilinear form $a(u, v)$:
```python
x = ufl.Coefficient(V)
L_action = ufl.action(a, x)  # Replaces TrialFunction u with Coefficient x
```
- **What UFL does internally (`compute_form_action`)**: Replaces the highest-numbered `Argument` (the trial function) with the given `Coefficient` (defaulting to a new `Coefficient` on the trial function space if omitted), reducing a rank-2 form to a **rank-1 linear form** $L(v; x) = a(x, v)$.
- **Why this is huge for `cufc`**:
  - Users write completely standard FEniCSx UFL (`a = inner(grad(u), grad(v)) * dx`).
  - `cufc` never has to assemble an $N_{\text{dof}} \times N_{\text{dof}}$ element matrix $A_e$! Instead, `cufc` compiles the **rank-1 form** `ufl.action(a, x)`, reducing both memory footprint ($\mathcal{O}(p^d)$ instead of $\mathcal{O}(p^{2d})$) and sum-factorization FLOP complexity ($\mathcal{O}(p^{d+1})$ instead of $\mathcal{O}(p^{2d+1})$).

### 2.2 `ufl.derivative(F, u, du)` + `ufl.action` — Matrix-Free Nonlinear Jacobians (SNES)
For nonlinear PDEs with residual $F(u; v) = 0$:
```python
du = ufl.TrialFunction(V)
J = ufl.derivative(F, u, du)          # Symbolic Gâteaux derivative (rank-2)
J_action = ufl.action(J, dx_coeff)    # Exact Jacobian-vector product J(u) * dx (rank-1!)
```
- **Why this beats finite-difference Jacobian-free Newton-Krylov (JFNK / `MatCreateSNESMF`)**:
  - **Exact derivative to machine precision**: No finite-difference step-size ($\epsilon$) cancellation error, which is critical in FP32/mixed-precision GPU solves and stiff/ill-conditioned nonlinear problems.
  - **Algebraic simplification before codegen**: UFL's symbolic differentiation + lowering simplifies constant factors and zero derivatives before CUDA code generation.
  - **Reuses the exact same compiler pipeline**: Both the residual $F(u; v)$ and the Jacobian action $J(u; v, \delta u)$ are rank-1 forms!

### 2.3 `ufl.adjoint(a)` — Transpose Operator (`MATOP_MULT_TRANSPOSE`)
For non-symmetric operators (e.g., advection-diffusion, stabilized Navier–Stokes) used with BiCGSTAB, LSQR, or adjoint/optimization solves:
```python
a_T = ufl.adjoint(a)
L_T_action = ufl.action(a_T, x)
```
`cufc` can automatically derive and JIT-compile `MATOP_MULT_TRANSPOSE` on demand from the same user bilinear form `a`.

### 2.4 Extracting the Operator Diagonal (`MATOP_GET_DIAGONAL`)
Matrix-free preconditioners (Jacobi, Chebyshev smoothers, $p$-multigrid) require the diagonal vector $d_i = a(\phi_i, \phi_i)$:
- Given bilinear form `a(u, v)` with identical test and trial spaces, FFCx's `part="diagonal"` (or an equivalent diagonal-contraction pass in `cufc`) sets test index $i = j$ during argument factorization, turning the rank-2 contraction into a **rank-1 diagonal kernel**!
- Note: Unlike `ufl.action` (which is a pure UFL transformation), diagonal assembly cannot be written purely via `ufl.action`; it is handled at the IR level by restricting the bilinear contraction to $i = j$ (and for tensor-product elements, contracting squared 1D basis values $(B_{q,i})^2$ via sum factorization in $\mathcal{O}(p^{d+1})$!).

### 2.5 `ufl.lhs(F)` / `ufl.rhs(F)` and `ufl.extract_blocks(form)`
- **`ufl.lhs` / `ufl.rhs`**: Allows users to pass a single residual equation `F = a - L` and let `cufc` extract the bilinear operator and RHS vector form automatically.
- **`ufl.extract_blocks`**: Splits mixed-element forms (e.g., Taylor–Hood Stokes $(u, p)$) into block sub-forms $A_{00}, A_{01}, A_{10}, A_{11}$. On GPUs, compiling block sub-forms separately (or fusing blocks carefully) prevents register explosion when different fields have different polynomial orders (e.g., $P_2$ velocity + $P_1$ pressure).

---

## 3. UFL's Built-In Compiler Preprocessing Pipeline

`cufc` should **not** parse raw high-level UFL operators (`inner`, `grad`, `div`, `curl`, `det`, `inv`, `sym`, `tr`, `Derivative`, etc.) directly. Instead, `cufc` should call **`ufl.algorithms.compute_form_data(form, ...)`**, which executes a battle-tested sequence of symbolic passes:

| Stage | UFL Algorithm | What It Produces for `cufc` |
| --- | --- | --- |
| 1 | `apply_algebra_lowering` | Expands compound tensor ops (`inner`, `dot`, `cross`, `outer`, `det`, `inv`, `sym`, `skew`, `tr`, `cofac`) into primitive arithmetic and Einstein index sums (`IndexSum`, `Indexed`, `ComponentTensor`). |
| 2 | `apply_derivatives` | Pushes `Grad`, `Div`, `Curl`, `CoefficientDerivative`, and `VariableDerivative` all the way down to terminal nodes using exact chain/product rules. |
| 3 | `apply_function_pullbacks` | Transforms physical-space `Argument` and `Coefficient` evaluations into reference-cell elements + Piola/covariant/contravariant pullbacks (essential for $H(\text{div})$ Raviart–Thomas and $H(\text{curl})$ Nédélec elements, as well as vector/tensor Lagrange). |
| 4 | `apply_geometry_lowering` | Expresses geometric quantities (`FacetNormal`, `CellVolume`, `JacobianInverse`, `JacobianDeterminant`) in terms of the mesh coordinate `Jacobian` $J = \partial x / \partial \hat{x}$. |
| 5 | `apply_restrictions` | Propagates `+` and `-` side restrictions on interior facets (`dS`) down to terminals. |
| 6 | `apply_integral_scaling` | Multiplies each integrand by $|\det J|$ (or facet surface measure) so quadrature weights integrate directly on the reference cell. |
| 7 | `estimate_total_polynomial_degree` | Estimates the polynomial degree of each integrand to choose exact (or user-overridden) quadrature rules. |

- **`ufl.variable` / `ufl.diff` handling**: `apply_derivatives` inside `compute_form_data()` expands `VariableDerivative` nodes, leaving `ufl.classes.Variable(expr, Label(k))` wrappers in the integrand. `analyze_form()` strips those wrappers afterward via `ufl.algorithms.strip_variables()` (removing auto-incrementing `Label(k)` counters for canonical `IntegralSpec`s), and `_UFLScalarLowerer` in `graph.py` also unwraps `Variable` defensively (mirroring FFCx's `ValueNumberer.variable()`), letting `ScalarGraph` hash-consing deduplicate shared subexpressions.

### Crucial `compute_form_data` Options for `cufc`
When invoking `compute_form_data` for GPU compilation, pay special attention to:
- `do_apply_function_pullbacks=True`
- `do_apply_geometry_lowering=True`
- `do_apply_default_restrictions=True`
- `do_apply_integral_scaling=True`
- `do_apply_restrictions=True`
- **`preserve_geometry_types`**: Setting `preserve_geometry_types=(ufl.Jacobian,)` (or keeping `JacobianInverse` and `JacobianDeterminant` symbolic!) lets `cufc` choose between:
  - **Recomputing $J, J^{-1}, |\det J|$ on the fly** from cell vertex coordinates (minimal global memory traffic, great for affine simplices/hexes or low-order geometry), vs.
  - **Loading precomputed geometric factors ($G_{ij} = |\det J| J^{-T} J^{-1}$)** from GPU global memory (much lower register pressure & FLOPs for curved high-order meshes or repeated Krylov iterations!).

---

## 4. Separating Linear vs. Nonlinear & Quadrature-Point Data ($D$)

A major optimization enabled by inspecting the preprocessed UFL graph is recognizing what is **constant across Krylov iterations**:

1. **Affine vs. Non-Affine Geometry**:
   - UFL/Basix tells us whether the mesh coordinate element is degree 1 on a simplex (strictly affine: $J$ is constant across all quadrature points in the cell!) vs. bilinear/trilinear hex or curved high-order geometry ($J(\hat{x}_q)$ varies per quadrature point).
   - For affine cells, `J_inv` and `detJ` are **piecewise** (computed once per cell, held in shared memory or 10 registers, not recomputed per quadrature point!).
2. **Precomputable Quadrature-Point Coefficients (libCEED-style $Q$-data)**:
   - For linear PDEs solved over 50–500 Krylov iterations (or a Newton step where $J(u_k)$ is solved over 20–100 Krylov iterations), `cache_jacobian_data=True` (`cufem.cufc.ir.qdata_split`) automatically computes an exact Edmonds–Karp min-vertex-cut separating frozen-coefficient subexpressions from the action coefficient `x`, caches them once per quadrature point, and streams them during `MatMult`.
   - Tradeoff: On GPUs, streaming precomputed $Q$-data (e.g., a symmetric $3 \times 3$ tensor = 6 doubles/qpoint) vs. recomputing from coordinates is a classic bandwidth-vs-compute tradeoff that depends on polynomial degree $p$, coordinate degree $p_g$, and complexity of the constitutive law (e.g., hyperelasticity / Neo-Hookean tangent strongly favors precomputing $Q$-data or caching state at quadrature points!).
   - Because UFL explicitly distinguishes `x` (the action coefficient) from frozen coefficients and geometry, `cufc` can **automatically detect** which subexpressions of the DAG are invariant across `MatMult` calls!

---

## 5. UFL Edge Cases `cufc` Must Account For

1. **Quadrature degree overrides**: Users often specify `dx(metadata={"quadrature_degree": q, "quadrature_rule": "GLL"})` for spectral element / mass-lumping / collocated GLL methods ($q = p+1$, where basis evaluation matrix $B = I$!). `cufc` must honor integral metadata and detect the **collocated GLL identity shortcut** ($B = I$), which eliminates an entire interpolation stage!
2. **Mixed-element spaces**: `ufl.MixedElement` / `ufl.split(u)` introduces multiple finite element tables and DOF offsets per cell. `cufc` should handle both fused mixed kernels (for small systems like elasticity/vector fields) and block-extracted kernels via `ufl.extract_blocks`.
3. **Exterior (`ds`) and interior (`dS`) facet integrals**: Require cell-local facet indices, facet-restricted quadrature rules, and (for `dS` in 3D with $p \ge 2$) **DOF/facet permutations** from Basix/DOLFINx so `+` and `-` sides agree on shared facet orientations.
4. **Conditionals (`ufl.conditional`) and math intrinsics (`sin`, `exp`, `sqrt`, `abs`, `pow`)**: Must map cleanly to CUDA device math (`sqrt`, `rsqrt`, `fma`, `pow`, ternary `?:` to avoid warp divergence where possible).
5. **Complex-valued forms**: UFL supports `ufl.conj` / complex scalars; `cufc` should target real FP64 and FP32 first, with a clean scalar-type abstraction (`double` / `float` / `cuDoubleComplex`) for future complex support.
6. **Reciprocal CSE safe range**: `ScalarGraph.op` lowers `a / b` to `a * (1.0 / b)` so repeated divisions share one reciprocal. Literal `1.0 / c` is constant-folded only when `c` is normal and finite in the target precision; scale subnormal or extreme denominators near `1e-308`/`1e308` (FP64) or `1e-38`/`1e38` (FP32) to avoid overflow or underflow in `1.0 / b`.
7. **First-order spatial derivative scope**: `cufem.cufc` currently lowers first-order spatial derivatives (`grad`, `div`, `curl`) only. Second-order spatial derivatives (such as `div(grad(u))`) are not lowered and raise `NotImplementedError` in `graph.py`; integrate by parts or rewrite in mixed form (see [mixed_biharmonic.py](../examples/mixed_biharmonic.py) and [supg_convection_diffusion.py](../examples/supg_convection_diffusion.py)).
