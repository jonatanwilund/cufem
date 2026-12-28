"""Register-pressure estimation, Sethi-Ullman DAG scheduling, and rematerialization."""

from __future__ import annotations

from dataclasses import dataclass

from cufem.cufc.ir.graph import OpKind, ScalarGraph

_CHEAP_REMATERIALIZE_OPS: frozenset[OpKind] = frozenset(
    {
        OpKind.ADD,
        OpKind.SUB,
        OpKind.MUL,
        OpKind.NEG,
        OpKind.ABS,
    }
)


@dataclass(frozen=True, slots=True)
class ScheduledGraph:
    """Register-aware execution schedule for a ``ScalarGraph``."""

    order: tuple[int, ...]
    roots: tuple[int, ...]
    rematerialized_nodes: frozenset[int]
    peak_live_scalars: int
    regs_per_scalar: int
    baseline_regs_32bit: int
    estimated_regs_32bit: int
    max_regs_32bit: int
    spills_predicted: bool


def _compute_strahler_weights(graph: ScalarGraph) -> dict[int, int]:
    """Compute Sethi-Ullman / Strahler register-need weights bottom-up on the DAG."""
    weights: dict[int, int] = {}
    for node in graph.nodes:
        if node.is_terminal or not node.args:
            weights[node.id] = 1
        else:
            child_w = sorted((weights[c] for c in node.args), reverse=True)
            best = child_w[0]
            for rank, w in enumerate(child_w):
                best = max(best, w + rank)
            weights[node.id] = best
    return weights


def _sethi_ullman_order(graph: ScalarGraph, roots: tuple[int, ...]) -> tuple[int, ...]:
    """Produce a topological evaluation order that prioritizes heaviest subtrees first."""
    weights = _compute_strahler_weights(graph)
    visited: set[int] = set()
    order: list[int] = []

    def _visit(nid: int) -> None:
        if nid in visited:
            return
        visited.add(nid)
        node = graph.node(nid)
        # Visit children from highest register demand to lowest (Sethi-Ullman heuristic).
        for child_id in sorted(node.args, key=lambda c: (-weights[c], c)):
            _visit(child_id)
        order.append(nid)

    for r in sorted(roots, key=lambda rid: (-weights[rid], rid)):
        _visit(r)

    return tuple(order)


def _simulate_liveness(
    graph: ScalarGraph,
    order: tuple[int, ...],
    roots: tuple[int, ...],
    rematerialized: frozenset[int],
    *,
    eager_root_sinks: bool = False,
) -> tuple[int, dict[int, int]]:
    """Simulate scalar register liveness along ``order``.

    Returns ``(peak_live_scalars, live_spans)`` where ``live_spans[nid]`` is the distance
    in scheduled steps between definition and last use for non-terminal, non-rematerialized
    materialized nodes.
    """
    root_set = set(roots)
    # Count remaining uses among materialized instructions (skipping literals & remat nodes).
    # For rematerialized nodes, their leaf dependencies remain live until their consumers finish.
    pos_map = {nid: idx for idx, nid in enumerate(order)}

    def _is_free_constant(nid: int) -> bool:
        return graph.node(nid).op in (OpKind.LITERAL, OpKind.CONSTANT)

    def _effective_inputs(nid: int) -> set[int]:
        """Collect nearest materialized/terminal inputs feeding ``nid`` through remat nodes."""
        deps: set[int] = set()
        stack = list(graph.node(nid).args)
        seen: set[int] = set()
        while stack:
            c = stack.pop()
            if c in seen:
                continue
            seen.add(c)
            if c in rematerialized:
                stack.extend(graph.node(c).args)
            elif not _is_free_constant(c):
                deps.add(c)
        return deps

    last_use: dict[int, int] = {}
    for step_idx, nid in enumerate(order):
        if nid in rematerialized:
            continue
        for inp in _effective_inputs(nid):
            last_use[inp] = max(last_use.get(inp, step_idx), step_idx)

    # Roots stay live until the end of the block unless sunk eagerly to __shared__.
    if not eager_root_sinks:
        end_step = len(order)
        for r in root_set:
            if not _is_free_constant(r):
                last_use[r] = end_step

    live: set[int] = set()
    peak = 0
    spans: dict[int, int] = {}

    for step_idx, nid in enumerate(order):
        node = graph.node(nid)
        if nid in rematerialized or _is_free_constant(nid):
            continue

        # Define nid (terminals occupy registers only while live after first load/def).
        live.add(nid)
        if len(live) > peak:
            peak = len(live)

        # Release inputs whose last use was this step.
        for inp in _effective_inputs(nid):
            if last_use.get(inp, -1) <= step_idx and (eager_root_sinks or inp not in root_set):
                live.discard(inp)
        if eager_root_sinks and nid in root_set and last_use.get(nid, -1) <= step_idx:
            live.discard(nid)

        if not node.is_terminal and nid not in root_set:
            spans[nid] = max(0, last_use.get(nid, step_idx) - pos_map[nid])

    return peak, spans


def schedule_graph(
    graph: ScalarGraph,
    roots: tuple[int, ...],
    *,
    scalar_bits: int = 64,
    max_regs_32bit: int = 64,
    baseline_regs_32bit: int = 16,
    eager_root_sinks: bool = False,
) -> ScheduledGraph:
    """Schedule a ``ScalarGraph`` to minimize GPU register pressure and avoid spilling.

    Parameters
    ----------
    graph:
        Pruned quadrature-point ``ScalarGraph``.
    roots:
        Output root node IDs (test fluxes or diagonal weights).
    scalar_bits:
        ``64`` for FP64 (2 × 32-bit CUDA registers per scalar) or ``32`` for FP32 (1 reg).
    max_regs_32bit:
        Target per-thread 32-bit register budget (e.g., 64 for >=50% occupancy on modern SMs).
    baseline_regs_32bit:
        Reserve for loop indices, pointer bases, thread IDs, and predicates.
    eager_root_sinks:
        When ``True``, treat output roots as freed immediately after their last in-DAG use
        (matching cooperative kernels that sink each root directly to ``__shared__``).
    """
    if scalar_bits not in (32, 64):
        raise ValueError(f"scalar_bits must be 32 or 64, got {scalar_bits}.")

    regs_per_scalar = 2 if scalar_bits == 64 else 1
    order = _sethi_ullman_order(graph, roots)
    root_set = set(roots)

    rematerialized: set[int] = set()
    peak_live, spans = _simulate_liveness(
        graph,
        order,
        roots,
        frozenset(rematerialized),
        eager_root_sinks=eager_root_sinks,
    )
    best_peak = peak_live
    best_remat: frozenset[int] = frozenset()
    est_regs = baseline_regs_32bit + best_peak * regs_per_scalar

    # If over budget, iteratively rematerialize cheap long-span intermediate nodes whose
    # operands are inexpensive (terminals or already-live cheap ops). Allow neutral steps
    # (trial_peak <= peak_live) so keeping a shared terminal live unlocks net reductions
    # across multiple consumers, then commit the lowest-peak prefix.
    rejected: set[int] = set()
    while est_regs > max_regs_32bit:
        candidates = [
            (span, nid)
            for nid, span in spans.items()
            if nid not in rematerialized
            and nid not in rejected
            and nid not in root_set
            and span > 1
            and graph.node(nid).op in _CHEAP_REMATERIALIZE_OPS
            and all(
                graph.node(c).is_terminal or c in rematerialized
                for c in graph.node(nid).args
            )
        ]
        if not candidates:
            break
        candidates.sort(reverse=True)
        _, best_nid = candidates[0]
        trial_remat = frozenset(rematerialized | {best_nid})
        trial_peak, trial_spans = _simulate_liveness(
            graph,
            order,
            roots,
            trial_remat,
            eager_root_sinks=eager_root_sinks,
        )
        if trial_peak <= best_peak + 1:
            rematerialized.add(best_nid)
            peak_live = trial_peak
            spans = trial_spans
            if trial_peak < best_peak:
                best_peak = trial_peak
                best_remat = trial_remat
                est_regs = baseline_regs_32bit + best_peak * regs_per_scalar
        else:
            rejected.add(best_nid)

    return ScheduledGraph(
        order=order,
        roots=roots,
        rematerialized_nodes=best_remat,
        peak_live_scalars=best_peak,
        regs_per_scalar=regs_per_scalar,
        baseline_regs_32bit=baseline_regs_32bit,
        estimated_regs_32bit=est_regs,
        max_regs_32bit=max_regs_32bit,
        spills_predicted=(est_regs > 255),
    )
