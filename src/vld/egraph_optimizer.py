r"""Proof-Carrying Boolean / ANF / Piecewise-Affine Circuit Optimizer (`vld.egraph_optimizer`).

Wires `vld.compiler.ProofProducingEGraph` into an end-to-end, strictly zero-float
circuit optimizer that accepts multi-output Boolean, Algebraic Normal Form (ANF),
or Q16.16 piecewise-affine `CircuitIR` graphs, executes equality saturation with
sound algebraic & Boolean rewrite rules (distributivity/factoring, absorption,
constant folding, XOR/AND cancellation, MUX collapse, De Morgan, Q16 ternary
multiplier elimination, and associative-commutative canonicalization), performs
DAG-aware common-subexpression (CSE) extraction, and emits a cryptographically
sealed `vld.egraph-circuit-proof.v1` rewrite proof certificate independently
verified by `vld.independent_audit.verify_circuit_optimization_certificate_standalone`
without trusting the e-graph.

Governing Equations:
1. **Algebraic Normal Form ($\mathbb{F}_2$ Zhegalkin Polynomial):**
   $$f_k(x_0, \dots, x_{n-1}) = \bigoplus_{S \subseteq \{0,\dots,n-1\}} c_{k,S} \prod_{i \in S} x_i.$$
2. **Equivalence Class Soundness:**
   $$\forall k,\; \pi_k = (e_k^{(0)} \xrightarrow{r_0} e_k^{(1)} \xrightarrow{r_1} \dots \xrightarrow{r_{L_k - 1}} e_k^{(L_k)})
     \implies \forall x:\; \llbracket e_k^{(0)} \rrbracket(x) = \llbracket e_k^{(L_k)} \rrbracket(x).$$
3. **Global DAG-Aware CSE Cost Objective:**
   $$C_{\text{DAG}}(E_1, \dots, E_m) = \sum_{u \in \bigcup_{k=1}^m \operatorname{Sub}(E_k)} w(\operatorname{op}(u)),$$
   where every shared subexpression $u$ is counted once across all outputs.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from vld.canonical import canonical_bytes, canonical_json, domain_digest
from vld.compiler import (
    IntentExpr,
    IntentionCompilerError,
    ProofProducingEGraph,
    RewriteProofStep,
)
from vld.independent_audit import (
    IndependentAuditError,
    verify_circuit_optimization_certificate_standalone,
)

CIRCUIT_PROOF_SCHEMA: str = "vld.egraph-circuit-proof.v1"
CAPABILITY_ENVELOPE_SCHEMA: str = "vl.capability-envelope.v1"

_I32_MIN: int = -(1 << 31)
_I32_MAX: int = (1 << 31) - 1

_GATE_OPS: frozenset[str] = frozenset(
    {
        "b_not",
        "b_and",
        "b_or",
        "b_xor",
        "b_mux",
        "q16_neg",
        "q16_add",
        "q16_mul_const",
        "q16_relu",
        "q16_step",
        "affine_mod",
        "affine_chain",
        "iterate_affine",
        "closed_orbit_jump",
    }
)

_GATE_WEIGHT: Mapping[str, int] = {
    "b_const": 0,
    "b_var": 0,
    "q16_const": 0,
    "q16_var": 0,
    "var": 0,
    "b_not": 1,
    "b_and": 2,
    "b_or": 2,
    "b_xor": 3,
    "b_mux": 4,
    "q16_neg": 1,
    "q16_add": 2,
    "q16_relu": 2,
    "q16_mul_const": 5,
    "q16_step": 3,
}

_AC_OPS: frozenset[str] = frozenset({"b_and", "b_or", "b_xor"})

StepEdge = tuple[IntentExpr, IntentExpr, str]


class CircuitOptimizerError(IntentionCompilerError):
    """Raised when circuit construction, optimization, evaluation, or proof verification fails."""


def _i32_clamp(x: int) -> int:
    if x > _I32_MAX:
        return _I32_MAX
    if x < _I32_MIN:
        return _I32_MIN
    return x


def _q16_mul_tie_even(a: int, b: int) -> int:
    prod = a * b
    neg = prod < 0
    ap = -prod if neg else prod
    q = ap >> 16
    rem = ap & 0xFFFF
    if rem > 0x8000 or (rem == 0x8000 and (q & 1) == 1):
        q += 1
    return _i32_clamp(-q if neg else q)


def evaluate_circuit_expr(expr: IntentExpr, env: Mapping[str, int]) -> int:
    """Strictly zero-float exact evaluator for Boolean/ANF and Q16.16 `IntentExpr` circuits."""
    memo: dict[str, int] = {}

    def _ev(node: IntentExpr) -> int:
        dg = node.expr_digest
        if dg in memo:
            return memo[dg]
        op = node.op
        par = node.params
        if op == "b_const":
            res = int(par["value"])
        elif op == "b_var":
            name = str(par["name"])
            if name not in env:
                raise CircuitOptimizerError(f"Missing Boolean input binding {name!r}.")
            v = env[name]
            if type(v) is not int or v not in (0, 1):
                raise CircuitOptimizerError(f"Boolean input {name!r} must be 0 or 1, got {v!r}.")
            res = v
        elif op == "b_not":
            res = 1 - _ev(node.args[0])
        elif op == "b_and":
            res = _ev(node.args[0]) & _ev(node.args[1])
        elif op == "b_or":
            res = _ev(node.args[0]) | _ev(node.args[1])
        elif op == "b_xor":
            res = _ev(node.args[0]) ^ _ev(node.args[1])
        elif op == "b_mux":
            sel = _ev(node.args[0])
            res = _ev(node.args[1]) if sel == 1 else _ev(node.args[2])
        elif op == "q16_const":
            res = int(par["value_q16"])
        elif op == "q16_var":
            name = str(par["name"])
            if name not in env:
                raise CircuitOptimizerError(f"Missing Q16 input binding {name!r}.")
            v = env[name]
            if type(v) is not int or v < _I32_MIN or v > _I32_MAX:
                raise CircuitOptimizerError(f"Q16 input {name!r} out of int32 range: {v!r}.")
            res = v
        elif op == "q16_neg":
            res = _i32_clamp(-_ev(node.args[0]))
        elif op == "q16_add":
            res = _i32_clamp(_ev(node.args[0]) + _ev(node.args[1]))
        elif op == "q16_mul_const":
            res = _q16_mul_tie_even(int(par["weight_q16"]), _ev(node.args[0]))
        elif op == "q16_relu":
            v = _ev(node.args[0])
            res = max(0, v)
        else:
            raise CircuitOptimizerError(f"Unsupported circuit op {op!r}.")
        memo[dg] = res
        return res

    return _ev(expr)


def compute_circuit_metrics(outputs: Mapping[str, IntentExpr]) -> dict[str, Any]:
    """Compute exact tree & shared-DAG gate/node counts matching `independent_audit`."""
    tree_nodes = 0
    tree_gates = 0
    max_depth = 0
    seen_all: dict[str, str] = {}
    op_counts: dict[str, int] = {}

    def _walk(node: IntentExpr) -> int:
        nonlocal tree_nodes, tree_gates
        op = node.op
        tree_nodes += 1
        if op in _GATE_OPS:
            tree_gates += 1
        dg = node.expr_digest
        if dg not in seen_all:
            seen_all[dg] = op
            if op in _GATE_OPS:
                op_counts[op] = op_counts.get(op, 0) + 1
        if not node.args:
            return 0
        child_depths = [_walk(ch) for ch in node.args]
        return (1 if op in _GATE_OPS else 0) + max(child_depths)

    for out_name in sorted(outputs.keys()):
        d = _walk(outputs[out_name])
        max_depth = max(max_depth, d)

    dag_nodes = len(seen_all)
    dag_gates = sum(1 for op in seen_all.values() if op in _GATE_OPS)
    return {
        "dag_gates": dag_gates,
        "dag_nodes": dag_nodes,
        "max_depth": max_depth,
        "op_histogram": dict(sorted(op_counts.items())),
        "tree_gates": tree_gates,
        "tree_nodes": tree_nodes,
    }


def _balanced_binary_expr(op: str, items: Sequence[IntentExpr]) -> IntentExpr:
    if not items:
        raise CircuitOptimizerError(f"Cannot build {op!r} over empty sequence.")
    if len(items) == 1:
        return items[0]
    mid = len(items) // 2
    return IntentExpr(op, (_balanced_binary_expr(op, items[:mid]), _balanced_binary_expr(op, items[mid:])), {})


def anf_monomials_to_expr(
    monomials: Sequence[Sequence[int]],
    input_names: Sequence[str],
) -> IntentExpr:
    """Compile GF(2) ANF monomials `XOR_S prod_{i in S} x_i` into an `IntentExpr`."""
    if not monomials:
        return IntentExpr.b_const(0)
    terms: list[IntentExpr] = []
    for subset in monomials:
        if not subset:
            terms.append(IntentExpr.b_const(1))
        else:
            lits = [IntentExpr.b_var(input_names[int(i)]) for i in subset]
            terms.append(_balanced_binary_expr("b_and", lits))
    return _balanced_binary_expr("b_xor", terms)


def boolean_ast_to_expr(ast_node: Mapping[str, Any], input_names: Sequence[str]) -> IntentExpr:
    """Convert a `tempsynth` Boolean AST dict (`and`/`or`/`xor`/`not`/`var`/`const`) to `IntentExpr`."""
    op = str(ast_node.get("op", ""))
    if op == "const":
        return IntentExpr.b_const(int(ast_node["value"]))
    if op == "var":
        idx = int(ast_node["index"])
        return IntentExpr.b_var(input_names[idx])
    if op == "not":
        return IntentExpr.b_not(boolean_ast_to_expr(ast_node["arg"], input_names))
    if op == "and":
        return IntentExpr.b_and(
            boolean_ast_to_expr(ast_node["left"], input_names),
            boolean_ast_to_expr(ast_node["right"], input_names),
        )
    if op == "or":
        return IntentExpr.b_or(
            boolean_ast_to_expr(ast_node["left"], input_names),
            boolean_ast_to_expr(ast_node["right"], input_names),
        )
    if op == "xor":
        return IntentExpr.b_xor(
            boolean_ast_to_expr(ast_node["left"], input_names),
            boolean_ast_to_expr(ast_node["right"], input_names),
        )
    raise CircuitOptimizerError(f"Unsupported Boolean AST op {op!r}.")


def truth_table_to_sop_expr(
    active_assignments: Sequence[Sequence[int]],
    input_names: Sequence[str],
) -> IntentExpr:
    """Build a canonical Sum-of-Products Boolean `IntentExpr` from active input bit rows."""
    n = len(input_names)
    if not active_assignments:
        return IntentExpr.b_const(0)
    minterms: list[IntentExpr] = []
    for row in active_assignments:
        if len(row) != n:
            raise CircuitOptimizerError(f"Row length {len(row)} != input count {n}.")
        lits: list[IntentExpr] = []
        for idx, bit in enumerate(row):
            var_e = IntentExpr.b_var(input_names[idx])
            lits.append(var_e if int(bit) == 1 else IntentExpr.b_not(var_e))
        term = lits[-1]
        for lit in reversed(lits[:-1]):
            term = IntentExpr.b_and(lit, term)
        minterms.append(term)
    expr = minterms[-1]
    for mt in reversed(minterms[:-1]):
        expr = IntentExpr.b_or(mt, expr)
    return expr


def truth_table_to_anf_expr(
    truth_values: Sequence[int],
    input_names: Sequence[str],
) -> IntentExpr:
    """Compute exact GF(2) Algebraic Normal Form (Mobius transform) from a 2^n truth vector."""
    n = len(input_names)
    expected = 1 << n
    if len(truth_values) != expected:
        raise CircuitOptimizerError(f"Truth vector length {len(truth_values)} != 2^{n} ({expected}).")
    coeffs = [int(v) & 1 for v in truth_values]
    for bit in range(n):
        step = 1 << bit
        for mask in range(expected):
            if mask & step:
                coeffs[mask] ^= coeffs[mask ^ step]
    monomials: list[tuple[int, ...]] = []
    for mask, c in enumerate(coeffs):
        if c:
            subset = tuple(i for i in range(n) if (mask >> (n - 1 - i)) & 1)
            monomials.append(subset)
    return anf_monomials_to_expr(monomials, input_names)


@dataclass(frozen=True, slots=True)
class CircuitIR:
    """Multi-output Boolean, ANF, or Q16.16 piecewise-affine circuit intermediate representation."""

    circuit_id: str
    inputs: tuple[str, ...]
    outputs: Mapping[str, IntentExpr]
    circuit_kind: str = "boolean_anf"

    def __post_init__(self) -> None:
        if not isinstance(self.circuit_id, str) or not self.circuit_id.strip():
            raise CircuitOptimizerError("circuit_id must be non-empty.")
        if not self.inputs or len(set(self.inputs)) != len(self.inputs):
            raise CircuitOptimizerError("inputs must be non-empty and unique.")
        if not isinstance(self.outputs, Mapping) or not self.outputs:
            raise CircuitOptimizerError("outputs must be a non-empty mapping.")
        norm_outs: dict[str, IntentExpr] = {}
        for k in sorted(self.outputs.keys()):
            v = self.outputs[k]
            if not isinstance(k, str) or not k.strip() or not isinstance(v, IntentExpr):
                raise CircuitOptimizerError(f"Invalid circuit output entry {k!r}.")
            norm_outs[k] = v
        object.__setattr__(self, "inputs", tuple(self.inputs))
        object.__setattr__(self, "outputs", norm_outs)

    def evaluate(self, env: Mapping[str, int]) -> dict[str, int]:
        return {k: evaluate_circuit_expr(expr, env) for k, expr in self.outputs.items()}

    def metrics(self) -> dict[str, Any]:
        return compute_circuit_metrics(self.outputs)

    def to_dict(self) -> dict[str, Any]:
        return {
            "circuit_id": self.circuit_id,
            "circuit_kind": self.circuit_kind,
            "inputs": list(self.inputs),
            "outputs": {k: v.to_dict() for k, v in sorted(self.outputs.items())},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CircuitIR:
        outs = {str(k): IntentExpr.from_dict(v) for k, v in dict(data["outputs"]).items()}
        return cls(
            circuit_id=str(data["circuit_id"]),
            inputs=tuple(str(x) for x in data["inputs"]),
            outputs=outs,
            circuit_kind=str(data.get("circuit_kind", "boolean_anf")),
        )


@dataclass(frozen=True, slots=True)
class CircuitOptimizationCertificate:
    """Independently verifiable proof-carrying optimization bundle (`vld.egraph-circuit-proof.v1`)."""

    circuit_id: str
    circuit_kind: str
    inputs: tuple[str, ...]
    source_outputs: Mapping[str, IntentExpr]
    optimized_outputs: Mapping[str, IntentExpr]
    proof_chains: Mapping[str, tuple[RewriteProofStep, ...]]
    pre_metrics: Mapping[str, Any]
    post_metrics: Mapping[str, Any]
    egraph_nodes_explored: int
    saturation_rewrites_added: int
    cse_shared_gate_nodes: int
    certificate_digest: str
    schema: str = CIRCUIT_PROOF_SCHEMA

    def optimized_circuit(self) -> CircuitIR:
        return CircuitIR(
            circuit_id=f"{self.circuit_id}.opt",
            inputs=self.inputs,
            outputs=dict(self.optimized_outputs),
            circuit_kind=self.circuit_kind,
        )

    @property
    def total_proof_steps(self) -> int:
        return sum(len(steps) for steps in self.proof_chains.values())

    def to_dict(self) -> dict[str, Any]:
        return {
            "certificate_digest": self.certificate_digest,
            "circuit_id": self.circuit_id,
            "circuit_kind": self.circuit_kind,
            "cse_shared_gate_nodes": self.cse_shared_gate_nodes,
            "egraph_nodes_explored": self.egraph_nodes_explored,
            "inputs": list(self.inputs),
            "optimized_outputs": {k: v.to_dict() for k, v in sorted(self.optimized_outputs.items())},
            "post_metrics": dict(self.post_metrics),
            "pre_metrics": dict(self.pre_metrics),
            "proof_chains": {
                k: [s.to_dict() for s in self.proof_chains[k]]
                for k in sorted(self.proof_chains.keys())
            },
            "saturation_rewrites_added": self.saturation_rewrites_added,
            "schema": self.schema,
            "source_outputs": {k: v.to_dict() for k, v in sorted(self.source_outputs.items())},
        }


# ============================================================================
# Direct-Lifting Proof-Producing AC Rewriting, Factoring & CSE Extractor
# ============================================================================


def _expr_sort_key(expr: IntentExpr) -> tuple[int, str, str]:
    """Deterministic human-readable canonical ordering for AC leaves (enables global CSE)."""
    op = expr.op
    if op == "b_const":
        return (0, str(expr.params.get("value", 0)), expr.expr_digest)
    if op == "b_var":
        return (1, str(expr.params.get("name", "")), expr.expr_digest)
    if op == "b_not" and len(expr.args) == 1 and expr.args[0].op == "b_var":
        return (2, str(expr.args[0].params.get("name", "")), expr.expr_digest)
    if op == "q16_const":
        return (0, str(expr.params.get("value_q16", 0)), expr.expr_digest)
    if op == "q16_var":
        return (1, str(expr.params.get("name", "")), expr.expr_digest)
    return (3, op, expr.expr_digest)


def _is_negation_pair(a: IntentExpr, b: IntentExpr) -> bool:
    return (a.op == "b_not" and a.args[0].expr_digest == b.expr_digest) or (
        b.op == "b_not" and b.args[0].expr_digest == a.expr_digest
    )


def _record_edge(
    egraph: ProofProducingEGraph,
    steps: list[StepEdge],
    lhs: IntentExpr,
    rhs: IntentExpr,
    rule: str,
) -> IntentExpr:
    if lhs.expr_digest == rhs.expr_digest:
        return lhs
    egraph.union_with_rule(lhs, rhs, rule)
    steps.append((lhs, rhs, rule))
    return rhs


def _lift_steps(
    egraph: ProofProducingEGraph,
    steps: list[StepEdge],
    parent: IntentExpr,
    child_idx: int,
    child_steps: Sequence[StepEdge],
) -> IntentExpr:
    """Lift a proven child step sequence into `parent` in O(|child_steps|) with zero BFS."""
    cur = parent
    for _, c_rhs, c_rule in child_steps:
        args = list(cur.args)
        args[child_idx] = c_rhs
        nxt = IntentExpr(cur.op, tuple(args), dict(cur.params))
        cur = _record_edge(egraph, steps, cur, nxt, f"congruence:{c_rule}")
    return cur


def _flatten_right_comb(
    egraph: ProofProducingEGraph,
    expr: IntentExpr,
    op: str,
) -> tuple[IntentExpr, list[StepEdge]]:
    """Rewrite an `op`-tree into a right-associated spine via elementary `bool_assoc`."""
    steps: list[StepEdge] = []
    cur = expr
    if cur.op != op:
        return cur, steps
    while cur.op == op and cur.args[0].op == op:
        a, b = cur.args[0].args
        c = cur.args[1]
        nxt = IntentExpr(op, (a, IntentExpr(op, (b, c), {})), {})
        cur = _record_edge(egraph, steps, cur, nxt, "bool_assoc")
    if cur.op == op and cur.args[1].op == op:
        _, r_steps = _flatten_right_comb(egraph, cur.args[1], op)
        cur = _lift_steps(egraph, steps, cur, 1, r_steps)
    return cur, steps


def _spine_leaves(expr: IntentExpr, op: str) -> list[IntentExpr]:
    leaves: list[IntentExpr] = []
    cur = expr
    while cur.op == op:
        leaves.append(cur.args[0])
        cur = cur.args[1]
    leaves.append(cur)
    return leaves


def _swap_spine_head(
    egraph: ProofProducingEGraph,
    expr: IntentExpr,
    op: str,
) -> tuple[IntentExpr, list[StepEdge]]:
    steps: list[StepEdge] = []
    a = expr.args[0]
    rest = expr.args[1]
    if rest.op != op:
        nxt = IntentExpr(op, (rest, a), {})
        return _record_edge(egraph, steps, expr, nxt, "bool_commute"), steps
    b, tail = rest.args
    s1 = _record_edge(egraph, steps, expr, IntentExpr(op, (IntentExpr(op, (a, b), {}), tail), {}), "bool_assoc")
    s2 = _record_edge(
        egraph, steps, s1, IntentExpr(op, (IntentExpr(op, (b, a), {}), tail), {}), "congruence:bool_commute"
    )
    s3 = _record_edge(egraph, steps, s2, IntentExpr(op, (b, IntentExpr(op, (a, tail), {})), {}), "bool_assoc")
    return s3, steps


def _swap_spine_at(
    egraph: ProofProducingEGraph,
    expr: IntentExpr,
    op: str,
    idx: int,
) -> tuple[IntentExpr, list[StepEdge]]:
    if idx == 0:
        return _swap_spine_head(egraph, expr, op)
    steps: list[StepEdge] = []
    _, sub_steps = _swap_spine_at(egraph, expr.args[1], op, idx - 1)
    cur = _lift_steps(egraph, steps, expr, 1, sub_steps)
    return cur, steps


def _move_spine_leaf_to(
    egraph: ProofProducingEGraph,
    expr: IntentExpr,
    op: str,
    src_idx: int,
    dst_idx: int,
) -> tuple[IntentExpr, list[StepEdge]]:
    steps: list[StepEdge] = []
    cur = expr
    pos = src_idx
    while pos > dst_idx:
        cur, sw_steps = _swap_spine_at(egraph, cur, op, pos - 1)
        steps.extend(sw_steps)
        pos -= 1
    return cur, steps


def _rewrite_adjacent_pair_at(
    egraph: ProofProducingEGraph,
    expr: IntentExpr,
    op: str,
    idx: int,
    pair_rewriter: Any,
) -> tuple[IntentExpr, list[StepEdge]]:
    """Group leaves `idx` and `idx + 1` in-place on right-comb spine, apply `pair_rewriter`, and lift."""
    steps: list[StepEdge] = []
    if idx > 0:
        _, sub_steps = _rewrite_adjacent_pair_at(egraph, expr.args[1], op, idx - 1, pair_rewriter)
        cur = _lift_steps(egraph, steps, expr, 1, sub_steps)
        return cur, steps

    # Now idx == 0: `expr = a op rest`
    rest = expr.args[1]
    if rest.op != op:
        # Only 2 leaves left: rewrite `expr` directly
        new_pair, p_steps = pair_rewriter(expr)
        steps.extend(p_steps)
        return new_pair, steps

    # `expr = a op (b op tail)` -> group `(a op b) op tail` in 1 step!
    a = expr.args[0]
    b, tail = rest.args
    grouped = _record_edge(
        egraph, steps, expr, IntentExpr(op, (IntentExpr(op, (a, b), {}), tail), {}), "bool_assoc"
    )
    _, p_steps = pair_rewriter(grouped.args[0])
    cur = _lift_steps(egraph, steps, grouped, 0, p_steps)
    # Apply local fold if `cur.args[0]` became a constant (e.g. `0 | tail -> tail`)
    cur2, loc_steps = _local_simplify_once(egraph, cur)
    steps.extend(loc_steps)
    return cur2, steps


def _pull_and_factor_to_front(
    egraph: ProofProducingEGraph,
    term: IntentExpr,
    factor: IntentExpr,
) -> tuple[IntentExpr | None, list[StepEdge]]:
    if term.op != "b_and":
        return None, []
    cur, steps = _flatten_right_comb(egraph, term, "b_and")
    leaves = _spine_leaves(cur, "b_and")
    f_dg = factor.expr_digest
    for idx, lf in enumerate(leaves):
        if lf.expr_digest == f_dg:
            if idx > 0:
                cur, mv = _move_spine_leaf_to(egraph, cur, "b_and", idx, 0)
                steps.extend(mv)
            return cur, steps
    return None, []


def _and_factor_set(expr: IntentExpr) -> list[IntentExpr]:
    if expr.op != "b_and":
        return []
    out: list[IntentExpr] = []
    stack = [expr]
    while stack:
        node = stack.pop()
        if node.op == "b_and":
            stack.append(node.args[1])
            stack.append(node.args[0])
        else:
            out.append(node)
    return out


def _local_simplify_once(
    egraph: ProofProducingEGraph,
    expr: IntentExpr,
) -> tuple[IntentExpr, list[StepEdge]]:
    """Apply one local sound rewrite on `expr`, returning `(new_expr, step_edges)`."""
    steps: list[StepEdge] = []
    op = expr.op
    par = expr.params
    if op == "b_not":
        ch = expr.args[0]
        if ch.op == "b_const":
            nxt = IntentExpr.b_const(1 - int(ch.params["value"]))
            return _record_edge(egraph, steps, expr, nxt, "bool_const_fold_not"), steps
        if ch.op == "b_not":
            return _record_edge(egraph, steps, expr, ch.args[0], "bool_double_not"), steps
        if ch.op == "b_or" and ch.args[0].op == "b_not" and ch.args[1].op == "b_not":
            s1 = _record_edge(
                egraph,
                steps,
                expr,
                IntentExpr.b_and(IntentExpr.b_not(ch.args[0]), IntentExpr.b_not(ch.args[1])),
                "bool_demorgan_not_or",
            )
            _, st0 = _local_simplify_once(egraph, s1.args[0])
            s2 = _lift_steps(egraph, steps, s1, 0, st0)
            _, st1 = _local_simplify_once(egraph, s2.args[1])
            s3 = _lift_steps(egraph, steps, s2, 1, st1)
            return s3, steps
        if ch.op == "b_and" and ch.args[0].op == "b_not" and ch.args[1].op == "b_not":
            s1 = _record_edge(
                egraph,
                steps,
                expr,
                IntentExpr.b_or(IntentExpr.b_not(ch.args[0]), IntentExpr.b_not(ch.args[1])),
                "bool_demorgan_not_and",
            )
            _, st0 = _local_simplify_once(egraph, s1.args[0])
            s2 = _lift_steps(egraph, steps, s1, 0, st0)
            _, st1 = _local_simplify_once(egraph, s2.args[1])
            s3 = _lift_steps(egraph, steps, s2, 1, st1)
            return s3, steps
        return expr, steps

    if op == "b_and":
        a, b = expr.args
        va = a.params.get("value") if a.op == "b_const" else None
        vb = b.params.get("value") if b.op == "b_const" else None
        if va == 0 or vb == 0:
            return _record_edge(egraph, steps, expr, IntentExpr.b_const(0), "bool_const_fold_and"), steps
        if va == 1:
            return _record_edge(egraph, steps, expr, b, "bool_const_fold_and"), steps
        if vb == 1:
            return _record_edge(egraph, steps, expr, a, "bool_const_fold_and"), steps
        if a.expr_digest == b.expr_digest:
            return _record_edge(egraph, steps, expr, a, "bool_and_idemp"), steps
        if _is_negation_pair(a, b):
            return _record_edge(egraph, steps, expr, IntentExpr.b_const(0), "bool_and_complement"), steps
        for x, other in ((a, b), (b, a)):
            if other.op == "b_or":
                o0, o1 = other.args
                if o0.expr_digest == x.expr_digest or o1.expr_digest == x.expr_digest:
                    return _record_edge(egraph, steps, expr, x, "bool_and_absorb"), steps
                for neg_p, rem in ((o0, o1), (o1, o0)):
                    if _is_negation_pair(x, neg_p):
                        return _record_edge(
                            egraph, steps, expr, IntentExpr.b_and(x, rem), "bool_and_complement_absorb"
                        ), steps
        return expr, steps

    if op == "b_or":
        a, b = expr.args
        va = a.params.get("value") if a.op == "b_const" else None
        vb = b.params.get("value") if b.op == "b_const" else None
        if va == 1 or vb == 1:
            return _record_edge(egraph, steps, expr, IntentExpr.b_const(1), "bool_const_fold_or"), steps
        if va == 0:
            return _record_edge(egraph, steps, expr, b, "bool_const_fold_or"), steps
        if vb == 0:
            return _record_edge(egraph, steps, expr, a, "bool_const_fold_or"), steps
        if a.expr_digest == b.expr_digest:
            return _record_edge(egraph, steps, expr, a, "bool_or_idemp"), steps
        if _is_negation_pair(a, b):
            return _record_edge(egraph, steps, expr, IntentExpr.b_const(1), "bool_or_complement"), steps
        for x, other in ((a, b), (b, a)):
            if other.op == "b_and":
                o0, o1 = other.args
                if o0.expr_digest == x.expr_digest or o1.expr_digest == x.expr_digest:
                    return _record_edge(egraph, steps, expr, x, "bool_or_absorb"), steps
                for neg_p, rem in ((o0, o1), (o1, o0)):
                    if _is_negation_pair(x, neg_p):
                        return _record_edge(
                            egraph, steps, expr, IntentExpr.b_or(x, rem), "bool_or_complement_absorb"
                        ), steps
        if a.op == "b_and" and b.op == "b_and":
            for i in (0, 1):
                for j in (0, 1):
                    if (
                        a.args[1 - i].op == "b_not"
                        and b.args[1 - j].op == "b_not"
                        and a.args[1 - i].args[0].expr_digest == b.args[j].expr_digest
                        and b.args[1 - j].args[0].expr_digest == a.args[i].expr_digest
                    ):
                        x_e, y_e = a.args[i], b.args[j]
                        if _expr_sort_key(x_e) > _expr_sort_key(y_e):
                            x_e, y_e = y_e, x_e
                        return _record_edge(egraph, steps, expr, IntentExpr.b_xor(x_e, y_e), "bool_xor_to_and_or"), steps
            for pos_and, neg_and in ((a, b), (b, a)):
                if neg_and.args[0].op == "b_not" and neg_and.args[1].op == "b_not":
                    nx, ny = neg_and.args[0].args[0], neg_and.args[1].args[0]
                    p0, p1 = pos_and.args
                    if (p0.expr_digest == nx.expr_digest and p1.expr_digest == ny.expr_digest) or (
                        p0.expr_digest == ny.expr_digest and p1.expr_digest == nx.expr_digest
                    ):
                        x_e, y_e = (p0, p1) if _expr_sort_key(p0) <= _expr_sort_key(p1) else (p1, p0)
                        return _record_edge(
                            egraph, steps, expr, IntentExpr.b_not(IntentExpr.b_xor(x_e, y_e)), "bool_xnor_to_not_xor"
                        ), steps
        return expr, steps

    if op == "b_xor":
        a, b = expr.args
        va = a.params.get("value") if a.op == "b_const" else None
        vb = b.params.get("value") if b.op == "b_const" else None
        if va == 0:
            return _record_edge(egraph, steps, expr, b, "bool_const_fold_xor"), steps
        if vb == 0:
            return _record_edge(egraph, steps, expr, a, "bool_const_fold_xor"), steps
        if va == 1 and vb == 1:
            return _record_edge(egraph, steps, expr, IntentExpr.b_const(0), "bool_const_fold_xor"), steps
        if va == 1:
            return _record_edge(egraph, steps, expr, IntentExpr.b_not(b), "bool_xor_one_to_not"), steps
        if vb == 1:
            return _record_edge(egraph, steps, expr, IntentExpr.b_not(a), "bool_xor_one_to_not"), steps
        if a.expr_digest == b.expr_digest:
            return _record_edge(egraph, steps, expr, IntentExpr.b_const(0), "bool_xor_cancel"), steps
        if _is_negation_pair(a, b):
            return _record_edge(egraph, steps, expr, IntentExpr.b_const(1), "bool_xor_complement"), steps
        return expr, steps

    if op == "b_mux":
        sel, hi, lo = expr.args
        vs = sel.params.get("value") if sel.op == "b_const" else None
        vh = hi.params.get("value") if hi.op == "b_const" else None
        vl = lo.params.get("value") if lo.op == "b_const" else None
        if vs == 1:
            return _record_edge(egraph, steps, expr, hi, "bool_mux_const_sel"), steps
        if vs == 0:
            return _record_edge(egraph, steps, expr, lo, "bool_mux_const_sel"), steps
        if hi.expr_digest == lo.expr_digest:
            return _record_edge(egraph, steps, expr, hi, "bool_mux_same_branch"), steps
        if vh == 1 and vl == 0:
            return _record_edge(egraph, steps, expr, sel, "bool_mux_to_gate"), steps
        if vh == 0 and vl == 1:
            return _record_edge(egraph, steps, expr, IntentExpr.b_not(sel), "bool_mux_to_gate"), steps
        if vh == 1:
            return _record_edge(egraph, steps, expr, IntentExpr.b_or(sel, lo), "bool_mux_to_gate"), steps
        if vl == 0:
            return _record_edge(egraph, steps, expr, IntentExpr.b_and(sel, hi), "bool_mux_to_gate"), steps
        if vh == 0:
            return _record_edge(
                egraph, steps, expr, IntentExpr.b_and(IntentExpr.b_not(sel), lo), "bool_mux_to_gate"
            ), steps
        if vl == 1:
            return _record_edge(
                egraph, steps, expr, IntentExpr.b_or(IntentExpr.b_not(sel), hi), "bool_mux_to_gate"
            ), steps
        return expr, steps

    if op == "q16_mul_const":
        w = par.get("weight_q16")
        if type(w) is int:
            if w == 65536:
                return _record_edge(egraph, steps, expr, expr.args[0], "q16_ternary_mul_pos"), steps
            if w == -65536:
                return _record_edge(egraph, steps, expr, IntentExpr.q16_neg(expr.args[0]), "q16_ternary_mul_neg"), steps
            if w == 0:
                return _record_edge(egraph, steps, expr, IntentExpr.q16_const(0), "q16_ternary_mul_zero"), steps
            if expr.args[0].op == "q16_const":
                c0 = int(expr.args[0].params["value_q16"])
                nxt = IntentExpr.q16_const(_q16_mul_tie_even(w, c0))
                return _record_edge(egraph, steps, expr, nxt, "q16_const_fold_mul"), steps
        return expr, steps

    if op == "q16_add":
        a, b = expr.args
        va = a.params.get("value_q16") if a.op == "q16_const" else None
        vb = b.params.get("value_q16") if b.op == "q16_const" else None
        if vb == 0:
            return _record_edge(egraph, steps, expr, a, "q16_add_zero_right"), steps
        if va == 0:
            return _record_edge(egraph, steps, expr, b, "q16_add_zero_left"), steps
        if type(va) is int and type(vb) is int:
            return _record_edge(egraph, steps, expr, IntentExpr.q16_const(_i32_clamp(va + vb)), "q16_const_fold_add"), steps
        if _expr_sort_key(a) > _expr_sort_key(b):
            return _record_edge(egraph, steps, expr, IntentExpr.q16_add(b, a), "q16_add_commute"), steps
        return expr, steps

    if op == "q16_neg":
        ch = expr.args[0]
        if ch.op == "q16_const":
            c0 = int(ch.params["value_q16"])
            return _record_edge(egraph, steps, expr, IntentExpr.q16_const(_i32_clamp(-c0)), "q16_const_fold_neg"), steps
        if ch.op == "q16_neg" and ch.args[0].op == "q16_relu":
            return _record_edge(egraph, steps, expr, ch.args[0], "q16_double_neg_relu"), steps
        return expr, steps

    if op == "q16_relu":
        ch = expr.args[0]
        if ch.op == "q16_relu":
            return _record_edge(egraph, steps, expr, ch, "q16_relu_idempotent"), steps
        if ch.op == "q16_const":
            c0 = int(ch.params["value_q16"])
            return _record_edge(egraph, steps, expr, IntentExpr.q16_const(max(0, c0)), "q16_const_fold_relu"), steps
        if ch.op == "q16_neg" and ch.args[0].op == "q16_relu":
            return _record_edge(egraph, steps, expr, IntentExpr.q16_const(0), "q16_neg_relu_zero"), steps
        if ch.op == "q16_add" and ch.args[0].op == "q16_relu" and ch.args[1].op == "q16_relu":
            return _record_edge(egraph, steps, expr, ch, "q16_relu_sum_relu"), steps
        return expr, steps

    return expr, steps


class EGraphCircuitOptimizer:
    """Proof-carrying Boolean / ANF / Q16.16 circuit optimizer backed by `ProofProducingEGraph`."""

    def __init__(
        self,
        *,
        max_factor_passes: int = 8,
        max_saturation_rounds: int = 4,
        max_ac_leaves: int = 64,
        max_egraph_nodes: int = 2048,
    ) -> None:
        self.max_factor_passes = int(max_factor_passes)
        self.max_saturation_rounds = int(max_saturation_rounds)
        self.max_ac_leaves = int(max_ac_leaves)
        self.max_egraph_nodes = int(max_egraph_nodes)

    def _simplify_expr(
        self,
        egraph: ProofProducingEGraph,
        expr: IntentExpr,
        memo: dict[str, tuple[IntentExpr, tuple[StepEdge, ...]]],
    ) -> tuple[IntentExpr, list[StepEdge]]:
        start_dg = egraph.add_expr(expr)
        if start_dg in memo:
            cached_e, cached_steps = memo[start_dg]
            return cached_e, list(cached_steps)

        steps: list[StepEdge] = []
        cur = expr
        # 1. Bottom-up simplify children first
        for idx in range(len(cur.args)):
            ch = cur.args[idx]
            simp_ch, ch_steps = self._simplify_expr(egraph, ch, memo)
            if simp_ch.expr_digest != ch.expr_digest:
                cur = _lift_steps(egraph, steps, cur, idx, ch_steps)

        # 2. Local fixpoint rewrite
        for _ in range(8):
            nxt, loc_steps = _local_simplify_once(egraph, cur)
            if nxt.expr_digest == cur.expr_digest:
                break
            steps.extend(loc_steps)
            cur = nxt
            for idx in range(len(cur.args)):
                ch = cur.args[idx]
                simp_ch, ch_steps = self._simplify_expr(egraph, ch, memo)
                if simp_ch.expr_digest != ch.expr_digest:
                    cur = _lift_steps(egraph, steps, cur, idx, ch_steps)

        # 3. Associative-commutative spine simplification & factoring
        if cur.op in _AC_OPS:
            cur, ac_steps = self._simplify_ac_spine(egraph, cur, memo)
            steps.extend(ac_steps)

        memo[start_dg] = (cur, tuple(steps))
        memo[cur.expr_digest] = (cur, ())
        return cur, steps

    def _simplify_ac_spine(
        self,
        egraph: ProofProducingEGraph,
        expr: IntentExpr,
        memo: dict[str, tuple[IntentExpr, tuple[StepEdge, ...]]],
    ) -> tuple[IntentExpr, list[StepEdge]]:
        op = expr.op
        cur, steps = _flatten_right_comb(egraph, expr, op)
        leaves = _spine_leaves(cur, op)
        if len(leaves) > self.max_ac_leaves:
            return expr, []

        reduced = False
        loop_budget = max(self.max_factor_passes * 8, len(leaves) * 3)
        for _ in range(loop_budget):
            if cur.op != op:
                cur2, rest_steps = self._simplify_expr(egraph, cur, memo)
                steps.extend(rest_steps)
                return cur2, steps
            cur, fl_steps = _flatten_right_comb(egraph, cur, op)
            steps.extend(fl_steps)
            leaves = _spine_leaves(cur, op)
            k = len(leaves)
            if k < 2:
                return cur, steps

            # (a) Constant leaf anywhere in spine -> fold in place with neighbor!
            const_idx = next((i for i, lf in enumerate(leaves) if lf.op == "b_const"), None)
            if const_idx is not None:
                pair_pos = const_idx if const_idx < k - 1 else k - 2
                cur, p_steps = _rewrite_adjacent_pair_at(
                    egraph, cur, op, pair_pos, lambda p: _local_simplify_once(egraph, p)
                )
                steps.extend(p_steps)
                reduced = True
                continue

            # (b) Identical or complementary leaf pairs -> pick closest pair and reduce in place!
            best_pair: tuple[int, int] | None = None
            for i in range(k):
                for j in range(i + 1, k):
                    if (
                        leaves[i].expr_digest == leaves[j].expr_digest
                        or _is_negation_pair(leaves[i], leaves[j])
                    ) and (best_pair is None or (j - i) < (best_pair[1] - best_pair[0])):
                        best_pair = (i, j)
            if best_pair is not None:
                i, j = best_pair
                if j > i + 1:
                    cur, mv = _move_spine_leaf_to(egraph, cur, op, j, i + 1)
                    steps.extend(mv)
                cur, p_steps = _rewrite_adjacent_pair_at(
                    egraph, cur, op, i, lambda p: _local_simplify_once(egraph, p)
                )
                steps.extend(p_steps)
                reduced = True
                continue

            # (c) Absorption / complement absorption on b_or
            if op == "b_or":
                absorb_hit: tuple[int, int, IntentExpr] | None = None
                for i in range(k):
                    x = leaves[i]
                    for j in range(k):
                        if i == j or leaves[j].op != "b_and":
                            continue
                        f_list = _and_factor_set(leaves[j])
                        f_dgs = {f.expr_digest for f in f_list}
                        if x.expr_digest in f_dgs:
                            absorb_hit = (i, j, x)
                            break
                        neg_f = next((f for f in f_list if _is_negation_pair(x, f)), None)
                        if neg_f is not None:
                            absorb_hit = (i, j, neg_f)
                            break
                    if absorb_hit is not None:
                        break
                if absorb_hit is not None:
                    i, j, target_f = absorb_hit
                    lo_idx, hi_idx = (i, j) if i < j else (j, i)
                    and_is_right = i < j
                    if hi_idx > lo_idx + 1:
                        cur, mv = _move_spine_leaf_to(egraph, cur, op, hi_idx, lo_idx + 1)
                        steps.extend(mv)

                    def _do_absorb(pair_node: IntentExpr, tf: IntentExpr = target_f, rhs_and: bool = and_is_right) -> tuple[IntentExpr, list[StepEdge]]:
                        ps: list[StepEdge] = []
                        and_slot = 1 if rhs_and else 0
                        pulled, pull_s = _pull_and_factor_to_front(egraph, pair_node.args[and_slot], tf)
                        if pulled is None:
                            return pair_node, ps
                        pn = _lift_steps(egraph, ps, pair_node, and_slot, pull_s)
                        pn2, loc_s = _local_simplify_once(egraph, pn)
                        ps.extend(loc_s)
                        return pn2, ps

                    cur, p_steps = _rewrite_adjacent_pair_at(egraph, cur, op, lo_idx, _do_absorb)
                    steps.extend(p_steps)
                    reduced = True
                    continue

            # (d) Factoring common literals in b_or (SOP) and b_xor (ANF)
            if op in ("b_or", "b_xor"):
                factor_rule = "bool_factor_and_over_or" if op == "b_or" else "bool_factor_and_over_xor"
                term_factors: list[list[IntentExpr]] = [_and_factor_set(lf) for lf in leaves]
                chosen_factor: IntentExpr | None = None
                chosen_pair: tuple[int, int] | None = None

                # Priority 1: closest 1-literal complement resolution pair in b_or (Quine-McCluskey!)
                if op == "b_or":
                    for i in range(k):
                        if len(term_factors[i]) < 2:
                            continue
                        fi_map = {f.expr_digest: f for f in term_factors[i]}
                        for j in range(i + 1, k):
                            if len(term_factors[j]) != len(term_factors[i]):
                                continue
                            fj_map = {f.expr_digest: f for f in term_factors[j]}
                            common_dgs = sorted(set(fi_map) & set(fj_map))
                            if len(common_dgs) == len(fi_map) - 1:
                                diff_i = next(fi_map[d] for d in fi_map if d not in fj_map)
                                diff_j = next(fj_map[d] for d in fj_map if d not in fi_map)
                                if _is_negation_pair(diff_i, diff_j) and (
                                    chosen_pair is None or (j - i) < (chosen_pair[1] - chosen_pair[0])
                                ):
                                    chosen_factor = fi_map[common_dgs[0]]
                                    chosen_pair = (i, j)

                # Priority 2: most frequent common factor across `b_and` terms (closest pair!)
                if chosen_factor is None:
                    freq: dict[str, tuple[int, IntentExpr, list[int]]] = {}
                    for idx, flist in enumerate(term_factors):
                        seen_in_term: set[str] = set()
                        for f in flist:
                            dg = f.expr_digest
                            if dg in seen_in_term:
                                continue
                            seen_in_term.add(dg)
                            if dg not in freq:
                                freq[dg] = (1, f, [idx])
                            else:
                                cnt, fe, idxs = freq[dg]
                                freq[dg] = (cnt + 1, fe, idxs + [idx])
                    best = max(
                        (v for v in freq.values() if v[0] >= 2),
                        key=lambda item: (item[0], -egraph.ast_size(item[1]), item[1].expr_digest),
                        default=None,
                    )
                    if best is not None:
                        _, chosen_factor, idxs = best
                        # Pick closest consecutive pair in sorted `idxs`!
                        chosen_pair = min(
                            ((idxs[m], idxs[m + 1]) for m in range(len(idxs) - 1)),
                            key=lambda p: p[1] - p[0],
                        )

                if chosen_factor is not None and chosen_pair is not None:
                    i, j = chosen_pair
                    if j > i + 1:
                        cur, mv = _move_spine_leaf_to(egraph, cur, op, j, i + 1)
                        steps.extend(mv)

                    def _do_factor(
                        pair_node: IntentExpr,
                        cf: IntentExpr = chosen_factor,
                        f_rule: str = factor_rule,
                        outer_op: str = op,
                    ) -> tuple[IntentExpr, list[StepEdge]]:
                        ps: list[StepEdge] = []
                        p0, p0_s = _pull_and_factor_to_front(egraph, pair_node.args[0], cf)
                        p1, p1_s = _pull_and_factor_to_front(egraph, pair_node.args[1], cf)
                        if p0 is None or p1 is None:
                            return pair_node, ps
                        pn = _lift_steps(egraph, ps, pair_node, 0, p0_s)
                        pn = _lift_steps(egraph, ps, pn, 1, p1_s)
                        factored = _record_edge(
                            egraph,
                            ps,
                            pn,
                            IntentExpr.b_and(cf, IntentExpr(outer_op, (p0.args[1], p1.args[1]), {})),
                            f_rule,
                        )
                        _, in_s = self._simplify_expr(egraph, factored.args[1], memo)
                        f2 = _lift_steps(egraph, ps, factored, 1, in_s)
                        f3, loc_s = _local_simplify_once(egraph, f2)
                        ps.extend(loc_s)
                        return f3, ps

                    cur, p_steps = _rewrite_adjacent_pair_at(egraph, cur, op, i, _do_factor)
                    steps.extend(p_steps)
                    reduced = True
                    continue

                # Priority 3: pairwise XOR / XNOR recognition in `b_or`
                if op == "b_or":
                    xor_pair: tuple[int, int] | None = None
                    for i in range(k):
                        if leaves[i].op != "b_and":
                            continue
                        for j in range(i + 1, k):
                            if leaves[j].op != "b_and":
                                continue
                            cand = IntentExpr.b_or(leaves[i], leaves[j])
                            test_eg = ProofProducingEGraph()
                            simp_c, _ = _local_simplify_once(test_eg, cand)
                            if simp_c.expr_digest != cand.expr_digest and (
                                xor_pair is None or (j - i) < (xor_pair[1] - xor_pair[0])
                            ):
                                xor_pair = (i, j)
                    if xor_pair is not None:
                        i, j = xor_pair
                        if j > i + 1:
                            cur, mv = _move_spine_leaf_to(egraph, cur, op, j, i + 1)
                            steps.extend(mv)
                        cur, p_steps = _rewrite_adjacent_pair_at(
                            egraph, cur, op, i, lambda p: _local_simplify_once(egraph, p)
                        )
                        steps.extend(p_steps)
                        reduced = True
                        continue

            break

        # If NO algebraic reduction fired on an AC tree, preserve the original
        # parenthesization so shared multi-fanout subexpressions (e.g. half-adder `a ^ b`
        # inside `(a ^ b) ^ cin`) are NEVER broken apart; only canonicalize small leaf
        # pairs (`ast_size <= 5`) to enable CSE without lifting commutes through deep carry chains.
        if not reduced:
            if (
                len(leaves) == 2
                and egraph.ast_size(expr) <= 5
                and _expr_sort_key(expr.args[1]) < _expr_sort_key(expr.args[0])
            ):
                swapped = IntentExpr(op, (expr.args[1], expr.args[0]), {})
                sw_steps: list[StepEdge] = []
                return _record_edge(egraph, sw_steps, expr, swapped, "bool_commute"), sw_steps
            return expr, []

        # Final canonical leaf sort on reduced spine for maximal global CSE across outputs!
        if cur.op == op:
            cur, fl_steps = _flatten_right_comb(egraph, cur, op)
            steps.extend(fl_steps)
            leaves = _spine_leaves(cur, op)
            if 2 <= len(leaves) <= self.max_ac_leaves:
                order = list(leaves)
                for idx in range(1, len(order)):
                    pos = idx
                    while pos > 0 and _expr_sort_key(order[pos]) < _expr_sort_key(order[pos - 1]):
                        cur, sw = _swap_spine_at(egraph, cur, op, pos - 1)
                        steps.extend(sw)
                        order[pos - 1], order[pos] = order[pos], order[pos - 1]
                        pos -= 1
        return cur, steps

    @staticmethod
    def _subexpr_digests(expr: IntentExpr) -> set[str]:
        out: set[str] = set()
        stack = [expr]
        while stack:
            node = stack.pop()
            dg = node.expr_digest
            if dg not in out:
                out.add(dg)
                stack.extend(node.args)
        return out

    @staticmethod
    def _marginal_cse_cost(expr: IntentExpr, shared_digests: set[str]) -> tuple[int, int, int, str]:
        """Cost tuple `(marginal_weighted_cost, unique_dag_gates, tree_gates, digest)` preferring CSE reuse."""
        seen_local: set[str] = set()
        marginal_weight = 0
        unique_gates = 0
        tree_gates = 0

        def _walk(node: IntentExpr) -> None:
            nonlocal marginal_weight, unique_gates, tree_gates
            if node.op in _GATE_OPS:
                tree_gates += 1
            dg = node.expr_digest
            if dg in seen_local:
                return
            seen_local.add(dg)
            if node.op in _GATE_OPS:
                unique_gates += 1
                if dg not in shared_digests:
                    marginal_weight += _GATE_WEIGHT.get(node.op, 2)
            for ch in node.args:
                _walk(ch)

        _walk(expr)
        return (marginal_weight, unique_gates, tree_gates, expr.expr_digest)

    def optimize(self, circuit: CircuitIR) -> CircuitOptimizationCertificate:
        """Optimize `circuit` via `ProofProducingEGraph` and emit a standalone-verified certificate."""
        egraph = ProofProducingEGraph()
        for expr in circuit.outputs.values():
            egraph.add_expr(expr)

        # Pass 1: Proof-producing bottom-up simplification + AC factoring + canonicalization
        memo: dict[str, tuple[IntentExpr, tuple[StepEdge, ...]]] = {}
        simplified_roots: dict[str, IntentExpr] = {}
        out_names = sorted(circuit.outputs.keys())
        for out_name in out_names:
            simplified_roots[out_name], _ = self._simplify_expr(egraph, circuit.outputs[out_name], memo)

        # Pass 2: Full congruence-closed equality saturation inside a focused ProofProducingEGraph
        sat_graph = ProofProducingEGraph()
        for simp in simplified_roots.values():
            sat_graph.add_expr(simp)
        sat_rewrites = sat_graph.saturate(
            max_rounds=self.max_saturation_rounds,
            max_nodes=self.max_egraph_nodes,
        )
        for dg, edges in sat_graph._proof_adj.items():
            lhs_e = sat_graph._expr_by_digest[dg]
            for nbr_dg, rule_id in edges:
                if dg < nbr_dg:
                    egraph.union_with_rule(lhs_e, sat_graph._expr_by_digest[nbr_dg], rule_id)

        # Pass 3: Multi-output DAG-aware CSE extraction across saturated e-classes (2 coordinate-descent sweeps)
        chosen: dict[str, IntentExpr] = {}
        shared_pool: set[str] = set()
        for out_name in out_names:
            cands = sat_graph.equivalent_expressions(simplified_roots[out_name])
            best = min(cands, key=lambda e: self._marginal_cse_cost(e, shared_pool))
            chosen[out_name] = best
            shared_pool.update(self._subexpr_digests(best))

        for out_name in out_names:
            other_pool: set[str] = set()
            for other in out_names:
                if other != out_name:
                    other_pool.update(self._subexpr_digests(chosen[other]))
            cands = sat_graph.equivalent_expressions(simplified_roots[out_name])
            chosen[out_name] = min(cands, key=lambda e: self._marginal_cse_cost(e, other_pool))

        # Guard: select strictly lowest (dag_gates, tree_gates) among extracted, simplified, and source
        pre_metrics = compute_circuit_metrics(circuit.outputs)
        simp_metrics = compute_circuit_metrics(simplified_roots)
        post_metrics = compute_circuit_metrics(chosen)
        candidates_final = [
            (post_metrics, chosen),
            (simp_metrics, simplified_roots),
            (pre_metrics, dict(circuit.outputs)),
        ]
        post_metrics, chosen = min(
            candidates_final,
            key=lambda item: (item[0]["dag_gates"], item[0]["tree_gates"], item[0]["max_depth"]),
        )

        # Pass 4: Extract shortest constructive proof chains (Pass 5 verifies entire certificate standalone)
        proof_chains: dict[str, tuple[RewriteProofStep, ...]] = {}
        for out_name in out_names:
            proof_chains[out_name] = egraph.extract_proof_chain(
                circuit.outputs[out_name],
                chosen[out_name],
                verify=False,
            )

        # Count shared gate nodes used across >= 2 outputs (true multi-output CSE reuse)
        gate_users: dict[str, set[str]] = {}
        for out_name in out_names:
            seen_out: set[str] = set()
            stack = [chosen[out_name]]
            while stack:
                node = stack.pop()
                dg = node.expr_digest
                if dg in seen_out:
                    continue
                seen_out.add(dg)
                if node.op in _GATE_OPS:
                    gate_users.setdefault(dg, set()).add(out_name)
                stack.extend(node.args)
        cse_shared_gate_nodes = sum(1 for users in gate_users.values() if len(users) >= 2)

        unsigned_body = {
            "circuit_id": circuit.circuit_id,
            "circuit_kind": circuit.circuit_kind,
            "cse_shared_gate_nodes": cse_shared_gate_nodes,
            "egraph_nodes_explored": len(egraph._expr_by_digest),
            "inputs": list(circuit.inputs),
            "optimized_outputs": {k: chosen[k].to_dict() for k in out_names},
            "post_metrics": post_metrics,
            "pre_metrics": pre_metrics,
            "proof_chains": {
                k: [s.to_dict() for s in proof_chains[k]]
                for k in out_names
            },
            "saturation_rewrites_added": sat_rewrites,
            "schema": CIRCUIT_PROOF_SCHEMA,
            "source_outputs": {k: circuit.outputs[k].to_dict() for k in out_names},
        }
        cert_digest = domain_digest(CIRCUIT_PROOF_SCHEMA, unsigned_body)

        cert = CircuitOptimizationCertificate(
            circuit_id=circuit.circuit_id,
            circuit_kind=circuit.circuit_kind,
            inputs=circuit.inputs,
            source_outputs=dict(circuit.outputs),
            optimized_outputs=chosen,
            proof_chains=proof_chains,
            pre_metrics=pre_metrics,
            post_metrics=post_metrics,
            egraph_nodes_explored=len(egraph._expr_by_digest),
            saturation_rewrites_added=sat_rewrites,
            cse_shared_gate_nodes=cse_shared_gate_nodes,
            certificate_digest=cert_digest,
        )

        # Pass 5: Mandatory fail-closed zero-import standalone proof verification!
        try:
            verify_circuit_optimization_certificate_standalone(cert.to_dict())
        except IndependentAuditError as exc:
            raise CircuitOptimizerError(f"Emitted circuit proof failed standalone verification: {exc}") from exc

        return cert


# ============================================================================
# Unified Capability Protocol Entrypoint & Envelope Exporter
# ============================================================================


def capability_optimize_circuit(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Executable entrypoint for `vld.egraph-silicon-optimizer` (`vl.capability-envelope.v1`)."""
    if not isinstance(payload, Mapping) or "circuit" not in payload:
        raise CircuitOptimizerError("Capability payload must provide 'circuit' object.")
    circuit = CircuitIR.from_dict(payload["circuit"])
    max_passes = int(payload.get("max_factor_passes", 8))
    max_rounds = int(payload.get("max_saturation_rounds", 4))
    opt = EGraphCircuitOptimizer(max_factor_passes=max_passes, max_saturation_rounds=max_rounds)
    cert = opt.optimize(circuit)
    cert_dict = cert.to_dict()
    return {
        "audit_status": "VERIFIED",
        "certificate": cert_dict,
        "certificate_digest": cert.certificate_digest,
        "circuit_id": cert.circuit_id,
        "cse_shared_gate_nodes": cert.cse_shared_gate_nodes,
        "post_dag_gates": cert.post_metrics["dag_gates"],
        "post_tree_gates": cert.post_metrics["tree_gates"],
        "pre_dag_gates": cert.pre_metrics["dag_gates"],
        "pre_tree_gates": cert.pre_metrics["tree_gates"],
        "total_proof_steps": cert.total_proof_steps,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def build_egraph_optimizer_capability_envelope(
    repo_root: str | Path,
    *,
    source_revision: str,
    verification_evidence: Mapping[str, Any],
) -> dict[str, Any]:
    """Build a sealed 15-key `vl.capability-envelope.v1` manifest for `vld.egraph-silicon-optimizer`."""
    root = Path(repo_root).resolve()
    opt_rel = "src/vld/egraph_optimizer.py"
    audit_rel = "src/vld/independent_audit.py"
    opt_path = root.joinpath(opt_rel)
    audit_path = root.joinpath(audit_rel)
    if not opt_path.is_file() or not audit_path.is_file():
        raise CircuitOptimizerError(f"Expected optimizer and audit modules under {root}.")

    envelope: dict[str, Any] = {
        "compatibility": {
            "envelope_schema": CAPABILITY_ENVELOPE_SCHEMA,
            "platforms": ["windows", "linux", "macos"],
            "python": ">=3.11",
        },
        "dependencies": [],
        "executable_artifacts": [
            {
                "entrypoint": "vld.egraph_optimizer:capability_optimize_circuit",
                "id": "vld-egraph-silicon-optimizer",
                "kind": "python_callable",
                "path": opt_rel,
                "pythonpath": ["src"],
                "sha256": _file_sha256(opt_path),
                "size_bytes": opt_path.stat().st_size,
            },
            {
                "entrypoint": "vld.independent_audit:verify_circuit_optimization_certificate_standalone",
                "id": "vld-standalone-proof-verifier",
                "kind": "python_callable",
                "path": audit_rel,
                "pythonpath": ["src"],
                "sha256": _file_sha256(audit_path),
                "size_bytes": audit_path.stat().st_size,
            },
        ],
        "identity": "vld.egraph-silicon-optimizer",
        "input_contract": {
            "additional_properties": False,
            "properties": {
                "circuit": {
                    "required": ["circuit_id", "inputs", "outputs"],
                    "type": "object",
                },
                "max_factor_passes": {"minimum": 1, "type": "integer"},
                "max_saturation_rounds": {"minimum": 1, "type": "integer"},
            },
            "required": ["circuit"],
            "type": "object",
        },
        "intention": {
            "description": "Optimize multi-output Boolean, ANF, and zero-float Q16.16 piecewise-affine circuits via ProofProducingEGraph equality saturation and emit independently verifiable rewrite proof certificates.",
            "domain": "formal-circuit-optimization",
            "operations": [
                "egraph_boolean_anf_optimize",
                "egraph_q16_optimize",
                "emit_verified_rewrite_proof",
            ],
            "tags": ["egraph", "boolean", "anf", "q16", "proof-carrying", "silicon"],
        },
        "invariants": [
            {
                "field": "audit_status",
                "id": "standalone_proof_verified",
                "op": "eq",
                "value": "VERIFIED",
            },
            {
                "field": "certificate_digest",
                "id": "certificate_digest_sha256",
                "op": "sha256_hex",
            },
            {
                "field": "post_dag_gates",
                "id": "non_increasing_dag_gates",
                "op": "field_le_field",
                "other_field": "pre_dag_gates",
            },
        ],
        "output_contract": {
            "required": [
                "circuit_id",
                "audit_status",
                "certificate_digest",
                "pre_dag_gates",
                "post_dag_gates",
                "pre_tree_gates",
                "post_tree_gates",
                "cse_shared_gate_nodes",
                "total_proof_steps",
                "certificate",
            ],
            "type": "object",
        },
        "provenance": {
            "digest_algorithm": "sha256",
            "producer": "vld.egraph_optimizer",
            "source_repository": "Virtual-Layer-Dynamics-main",
            "source_revision": source_revision,
        },
        "resource_requirements": {
            "deterministic": True,
            "max_memory_bytes": 67108864,
            "max_wall_seconds": 30,
            "network_policy": "none",
            "requires_gpu": False,
        },
        "schema": CAPABILITY_ENVELOPE_SCHEMA,
        "source_repository": "Virtual-Layer-Dynamics-main",
        "source_revision": source_revision,
        "verification_evidence": dict(verification_evidence),
        "version": "1.0.0",
    }
    env_sha = hashlib.sha256(canonical_bytes(envelope)).hexdigest()
    envelope["provenance"]["envelope_sha256"] = env_sha
    return envelope


def export_egraph_optimizer_capability_manifest(
    repo_root: str | Path,
    *,
    source_revision: str,
    verification_evidence: Mapping[str, Any],
) -> Path:
    """Write LF-only `capabilities/vld.egraph-silicon-optimizer.capability.json`."""
    root = Path(repo_root).resolve()
    envelope = build_egraph_optimizer_capability_envelope(
        root,
        source_revision=source_revision,
        verification_evidence=verification_evidence,
    )
    out_path = root.joinpath("capabilities", "vld.egraph-silicon-optimizer.capability.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _ = canonical_json(envelope)
    pretty = json.dumps(envelope, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"
    out_path.write_text(pretty, encoding="utf-8", newline="\n")
    return out_path


__all__ = [
    "CAPABILITY_ENVELOPE_SCHEMA",
    "CIRCUIT_PROOF_SCHEMA",
    "CircuitIR",
    "CircuitOptimizationCertificate",
    "CircuitOptimizerError",
    "EGraphCircuitOptimizer",
    "anf_monomials_to_expr",
    "boolean_ast_to_expr",
    "build_egraph_optimizer_capability_envelope",
    "capability_optimize_circuit",
    "compute_circuit_metrics",
    "evaluate_circuit_expr",
    "export_egraph_optimizer_capability_manifest",
    "truth_table_to_anf_expr",
    "truth_table_to_sop_expr",
]
