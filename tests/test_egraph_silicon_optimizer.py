"""Comprehensive unit, equivalence, adversarial & capability tests for `vld.egraph_optimizer`."""

from __future__ import annotations

import ast
import copy
import itertools
import json
import sys
from pathlib import Path

import pytest

from vld.compiler import IntentExpr, ProofProducingEGraph
from vld.egraph_optimizer import (
    CIRCUIT_PROOF_SCHEMA,
    CircuitIR,
    EGraphCircuitOptimizer,
    anf_monomials_to_expr,
    boolean_ast_to_expr,
    capability_optimize_circuit,
    evaluate_circuit_expr,
    truth_table_to_anf_expr,
    truth_table_to_sop_expr,
)
from vld.independent_audit import (
    IndependentAuditError,
    verify_circuit_optimization_certificate_standalone,
    verify_rewrite_proof_chain_standalone,
)


def _check_exhaustive_boolean_equiv(src: CircuitIR, opt: CircuitIR) -> None:
    assert src.inputs == opt.inputs
    assert set(src.outputs.keys()) == set(opt.outputs.keys())
    for bits in itertools.product((0, 1), repeat=len(src.inputs)):
        env = dict(zip(src.inputs, bits))
        assert src.evaluate(env) == opt.evaluate(env), f"Mismatch at {env}"


def test_egraph_optimizer_strict_zero_float_ast_purity() -> None:
    path = Path(__file__).resolve().parents[1] / "src" / "vld" / "egraph_optimizer.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename="egraph_optimizer.py")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (float, complex)):
            pytest.fail(f"egraph_optimizer.py:{node.lineno} contains float literal {node.value!r}")
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
            pytest.fail(f"egraph_optimizer.py:{node.lineno} contains true division '/'")
        if isinstance(node, ast.Name) and node.id == "float":
            pytest.fail(f"egraph_optimizer.py:{node.lineno} references float")


def test_boolean_algebra_rules_factoring_absorption_cancellation_and_proof() -> None:
    a, b, c, d = (IntentExpr.b_var(n) for n in ("a", "b", "c", "d"))
    # 1. Distributivity + complement resolution: (a & b & c) | (a & b & ~c) -> a & b
    res_expr = IntentExpr.b_or(
        IntentExpr.b_and(a, IntentExpr.b_and(b, c)),
        IntentExpr.b_and(a, IntentExpr.b_and(b, IntentExpr.b_not(c))),
    )
    # 2. Absorption + constant folding: a | (a & (b | 0)) -> a
    abs_expr = IntentExpr.b_or(a, IntentExpr.b_and(a, IntentExpr.b_or(b, IntentExpr.b_const(0))))
    # 3. XOR cancellation + ANF factoring: ((a & b) ^ (a & c)) ^ (a & c) -> a & b
    xor_expr = IntentExpr.b_xor(
        IntentExpr.b_xor(IntentExpr.b_and(a, b), IntentExpr.b_and(a, c)),
        IntentExpr.b_and(a, c),
    )
    # 4. MUX simplification: mux(d, mux(1, a & b, c), a & b) -> a & b
    mux_expr = IntentExpr.b_mux(
        d,
        IntentExpr.b_mux(IntentExpr.b_const(1), IntentExpr.b_and(a, b), c),
        IntentExpr.b_and(a, b),
    )
    # 5. XOR recognition from AND/OR: (a & ~b) | (~a & b) -> a ^ b
    xor_rec_expr = IntentExpr.b_or(
        IntentExpr.b_and(a, IntentExpr.b_not(b)),
        IntentExpr.b_and(IntentExpr.b_not(a), b),
    )

    circuit = CircuitIR(
        circuit_id="boolean_identities_suite",
        inputs=("a", "b", "c", "d"),
        outputs={
            "y_abs": abs_expr,
            "y_mux": mux_expr,
            "y_res": res_expr,
            "y_xor": xor_expr,
            "y_xor_rec": xor_rec_expr,
        },
    )
    cert = EGraphCircuitOptimizer().optimize(circuit)
    assert cert.schema == CIRCUIT_PROOF_SCHEMA
    assert cert.post_metrics["dag_gates"] < cert.pre_metrics["dag_gates"]
    assert cert.post_metrics["tree_gates"] < cert.pre_metrics["tree_gates"]
    assert cert.total_proof_steps > 0
    # Shared `a & b` across y_res, y_xor, y_mux!
    assert cert.cse_shared_gate_nodes >= 1
    assert cert.optimized_outputs["y_abs"] == a
    assert cert.optimized_outputs["y_res"] == IntentExpr.b_and(a, b)
    assert cert.optimized_outputs["y_xor"] == IntentExpr.b_and(a, b)
    assert cert.optimized_outputs["y_mux"] == IntentExpr.b_and(a, b)
    assert cert.optimized_outputs["y_xor_rec"] == IntentExpr.b_xor(a, b)

    # Exhaustive 2^4 truth-table check AND standalone zero-import proof verification
    _check_exhaustive_boolean_equiv(circuit, cert.optimized_circuit())
    audit = verify_circuit_optimization_certificate_standalone(cert.to_dict())
    assert audit["status"] == "VERIFIED"
    assert audit["outputs_verified"] == 5
    assert audit["post_dag_gates"] == 2  # ONLY (a & b) and (a ^ b) across all 5 outputs!


def test_anf_and_sop_multi_output_cse_sharing_and_truth_table_reduction() -> None:
    # 2-bit full-adder sum & carry built from naive SOP minterms + ANF conversion
    inputs = ("a", "b", "cin")
    sum_rows = [
        (0, 0, 1),
        (0, 1, 0),
        (1, 0, 0),
        (1, 1, 1),
    ]
    cout_rows = [
        (0, 1, 1),
        (1, 0, 1),
        (1, 1, 0),
        (1, 1, 1),
    ]
    # Also test boolean_ast_to_expr and anf_monomials_to_expr / truth_table_to_anf_expr
    anf_cout = truth_table_to_anf_expr([0, 0, 0, 1, 0, 1, 1, 1], inputs)
    ast_redundant = {
        "op": "or",
        "left": {"op": "and", "left": {"op": "var", "index": 0}, "right": {"op": "var", "index": 1}},
        "right": {
            "op": "and",
            "left": {"op": "var", "index": 1},
            "right": {"op": "and", "left": {"op": "var", "index": 0}, "right": {"op": "var", "index": 2}},
        },
    }
    circuit = CircuitIR(
        circuit_id="full_adder_sop_anf",
        inputs=inputs,
        outputs={
            "ab_ast": boolean_ast_to_expr(ast_redundant, inputs),
            "cout_anf": anf_cout,
            "cout_sop": truth_table_to_sop_expr(cout_rows, inputs),
            "sum_anf": anf_monomials_to_expr([(0,), (1,), (2,)], inputs),
            "sum_sop": truth_table_to_sop_expr(sum_rows, inputs),
        },
    )
    cert = EGraphCircuitOptimizer().optimize(circuit)
    _check_exhaustive_boolean_equiv(circuit, cert.optimized_circuit())
    assert cert.post_metrics["dag_gates"] < cert.pre_metrics["dag_gates"]
    assert cert.post_metrics["tree_gates"] < cert.pre_metrics["tree_gates"]
    assert cert.cse_shared_gate_nodes >= 1
    audit = verify_circuit_optimization_certificate_standalone(cert.to_dict())
    assert audit["status"] == "VERIFIED"


def test_q16_piecewise_affine_egraph_optimization_and_int32_min_soundness() -> None:
    x = IntentExpr.q16_var("x")
    y = IntentExpr.q16_var("y")
    # Complex redundant Q16.16 expression:
    # ReLU(ReLU(1*x + 0) + ReLU(0*y + ReLU(neg(ReLU(y))))) + (-1)*(neg(ReLU(x)))?
    # Keep every step universally sound over ALL signed int32!
    e_redundant = IntentExpr.q16_add(
        IntentExpr.q16_relu(
            IntentExpr.q16_add(
                IntentExpr.q16_relu(IntentExpr.q16_add(IntentExpr.q16_mul_const(x, weight_q16=65536), IntentExpr.q16_const(0))),
                IntentExpr.q16_relu(IntentExpr.q16_neg(IntentExpr.q16_relu(y))),
            )
        ),
        IntentExpr.q16_mul_const(y, weight_q16=0),
    )
    e_const = IntentExpr.q16_add(
        IntentExpr.q16_mul_const(IntentExpr.q16_const(3 * 65536), weight_q16=2 * 65536),
        IntentExpr.q16_relu(IntentExpr.q16_const(-5 * 65536)),
    )
    e_dneg = IntentExpr.q16_neg(IntentExpr.q16_neg(IntentExpr.q16_relu(x)))

    circuit = CircuitIR(
        circuit_id="q16_pwl_opt",
        inputs=("x", "y"),
        outputs={"c": e_const, "dneg": e_dneg, "main": e_redundant},
        circuit_kind="piecewise_affine_q16",
    )
    cert = EGraphCircuitOptimizer().optimize(circuit)
    assert cert.post_metrics["dag_gates"] < cert.pre_metrics["dag_gates"]
    assert cert.optimized_outputs["c"] == IntentExpr.q16_const(6 * 65536)
    assert cert.optimized_outputs["dneg"] == IntentExpr.q16_relu(x)
    assert cert.optimized_outputs["main"] == IntentExpr.q16_relu(x)
    assert cert.post_metrics["dag_gates"] == 1  # ONLY ONE shared q16_relu(x) across all 3 outputs!

    # Test extreme int32 boundaries including INT32_MIN and INT32_MAX!
    boundaries = (-(1 << 31), -(1 << 31) + 1, -65536, -1, 0, 1, 65536, (1 << 31) - 1)
    for vx in boundaries:
        for vy in (-(1 << 31), 0, 65536, (1 << 31) - 1):
            env = {"x": vx, "y": vy}
            assert circuit.evaluate(env) == cert.optimized_circuit().evaluate(env)

    # Confirm standalone verifier REJECTS unsound double-negation on arbitrary non-ReLU q16_var
    # (because -(-2^31) saturates to 2^31-1, then -(2^31-1) = -(2^31-1) != -2^31!)
    bad_lhs = IntentExpr.q16_neg(IntentExpr.q16_neg(x)).to_dict()
    bad_rhs = x.to_dict()
    eg = ProofProducingEGraph()
    eg.add_expr(IntentExpr.q16_neg(IntentExpr.q16_neg(x)))
    eg.saturate()
    assert x not in eg.equivalent_expressions(IntentExpr.q16_neg(IntentExpr.q16_neg(x)))
    with pytest.raises(IndependentAuditError):
        from vld.canonical import domain_digest

        forged_step = {
            "lhs_expr": bad_lhs,
            "rhs_expr": bad_rhs,
            "rule_id": "q16_double_neg_relu",
            "step_digest": domain_digest(
                "vld.rewrite-proof-step.v1",
                {"lhs_expr": bad_lhs, "rhs_expr": bad_rhs, "rule_id": "q16_double_neg_relu", "step_index": 0},
            ),
            "step_index": 0,
        }
        verify_rewrite_proof_chain_standalone(bad_lhs, bad_rhs, [forged_step])


def test_adversarial_circuit_proof_tampering_rejected_fail_closed() -> None:
    a, b = IntentExpr.b_var("a"), IntentExpr.b_var("b")
    circuit = CircuitIR(
        circuit_id="tamper_target",
        inputs=("a", "b"),
        outputs={"out": IntentExpr.b_or(IntentExpr.b_and(a, b), IntentExpr.b_and(a, IntentExpr.b_not(b)))},
    )
    cert_dict = EGraphCircuitOptimizer().optimize(circuit).to_dict()
    assert verify_circuit_optimization_certificate_standalone(cert_dict)["status"] == "VERIFIED"

    # 1. Tampered rule_id
    t1 = copy.deepcopy(cert_dict)
    t1["proof_chains"]["out"][0]["rule_id"] = "bool_xor_cancel"
    with pytest.raises(IndependentAuditError):
        verify_circuit_optimization_certificate_standalone(t1)

    # 2. Dropped step
    t2 = copy.deepcopy(cert_dict)
    t2["proof_chains"]["out"] = t2["proof_chains"]["out"][:-1]
    with pytest.raises(IndependentAuditError):
        verify_circuit_optimization_certificate_standalone(t2)

    # 3. Tampered post_metrics lie
    t3 = copy.deepcopy(cert_dict)
    t3["post_metrics"]["dag_gates"] = 999
    with pytest.raises(IndependentAuditError):
        verify_circuit_optimization_certificate_standalone(t3)

    # 4. Tampered certificate_digest
    t4 = copy.deepcopy(cert_dict)
    t4["certificate_digest"] = "0" * 64
    with pytest.raises(IndependentAuditError):
        verify_circuit_optimization_certificate_standalone(t4)

    # 5. Unsound rewrite claiming (a & b) == a even with freshly recomputed digests!
    from vld.canonical import domain_digest

    lhs_u = IntentExpr.b_and(a, b).to_dict()
    rhs_u = a.to_dict()
    forged_step = {
        "lhs_expr": lhs_u,
        "rhs_expr": rhs_u,
        "rule_id": "bool_and_idemp",
        "step_digest": domain_digest(
            "vld.rewrite-proof-step.v1",
            {"lhs_expr": lhs_u, "rhs_expr": rhs_u, "rule_id": "bool_and_idemp", "step_index": 0},
        ),
        "step_index": 0,
    }
    with pytest.raises(IndependentAuditError, match="unsound or invalid rewrite"):
        verify_rewrite_proof_chain_standalone(lhs_u, rhs_u, [forged_step])


def test_real_hidden_mode_protocol_sop_egraph_compression_and_capability_entrypoint() -> None:
    # Load real hidden_mode_protocol.interpreter.json if sibling Intelligent-Emulation-main exists
    vle_root = Path(__file__).resolve().parents[2]
    art_path = vle_root / "Intelligent-Emulation-main" / "capabilities" / "artifacts" / "hidden_mode_protocol.interpreter.json"
    if not art_path.is_file():
        pytest.skip("Sibling Intelligent-Emulation-main artifact not present")

    doc = json.loads(art_path.read_text(encoding="utf-8"))
    spec = doc["model_spec"]
    states = list(spec["states"])
    alphabet = list(spec["alphabet"])
    outputs_vocab = sorted({spec["transitions"][s][a]["output"] for s in states for a in alphabet})
    state_to_idx = {s: i for i, s in enumerate(states)}
    sym_to_idx = {a: i for i, a in enumerate(alphabet)}
    out_to_idx = {o: i for i, o in enumerate(outputs_vocab)}

    in_names = ("s2", "s1", "s0", "a2", "a1", "a0")
    active_by_bit: dict[str, list[tuple[int, ...]]] = {
        k: [] for k in ("ns2", "ns1", "ns0", "o2", "o1", "o0")
    }
    for s in states:
        si = state_to_idx[s]
        for a in alphabet:
            ai = sym_to_idx[a]
            cell = spec["transitions"][s][a]
            nsi = state_to_idx[cell["next_state"]]
            oi = out_to_idx[cell["output"]]
            row = ((si >> 2) & 1, (si >> 1) & 1, si & 1, (ai >> 2) & 1, (ai >> 1) & 1, ai & 1)
            if (nsi >> 2) & 1:
                active_by_bit["ns2"].append(row)
            if (nsi >> 1) & 1:
                active_by_bit["ns1"].append(row)
            if nsi & 1:
                active_by_bit["ns0"].append(row)
            if (oi >> 2) & 1:
                active_by_bit["o2"].append(row)
            if (oi >> 1) & 1:
                active_by_bit["o1"].append(row)
            if oi & 1:
                active_by_bit["o0"].append(row)

    circuit = CircuitIR(
        circuit_id="hidden_mode_protocol_mealy",
        inputs=in_names,
        outputs={k: truth_table_to_sop_expr(rows, in_names) for k, rows in active_by_bit.items()},
    )
    res = capability_optimize_circuit({"circuit": circuit.to_dict()})
    assert res["audit_status"] == "VERIFIED"
    assert res["post_dag_gates"] < res["pre_dag_gates"]
    assert res["post_tree_gates"] < res["pre_tree_gates"]
    assert res["total_proof_steps"] > 0

    opt_circuit = CircuitIR.from_dict(
        {
            "circuit_id": "hidden_mode_protocol_mealy.opt",
            "inputs": list(in_names),
            "outputs": res["certificate"]["optimized_outputs"],
        }
    )
    # Exhaustive 2^6 = 64 equivalence check (all valid + don't-care bit combinations exact!)
    _check_exhaustive_boolean_equiv(circuit, opt_circuit)

    # Verify evaluate_circuit_expr directly on every valid (state, sym) transition
    for s in states:
        si = state_to_idx[s]
        for a in alphabet:
            ai = sym_to_idx[a]
            env = {
                "s2": (si >> 2) & 1,
                "s1": (si >> 1) & 1,
                "s0": si & 1,
                "a2": (ai >> 2) & 1,
                "a1": (ai >> 1) & 1,
                "a0": ai & 1,
            }
            got = opt_circuit.evaluate(env)
            ns_idx = (got["ns2"] << 2) | (got["ns1"] << 1) | got["ns0"]
            o_idx = (got["o2"] << 2) | (got["o1"] << 1) | got["o0"]
            cell = spec["transitions"][s][a]
            assert states[ns_idx] == cell["next_state"]
            assert outputs_vocab[o_idx] == cell["output"]
            # Sanity check direct evaluate_circuit_expr
            assert evaluate_circuit_expr(opt_circuit.outputs["ns0"], env) == got["ns0"]


def test_capability_manifest_validates_with_vl_capability_resolver() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    manifest = repo_root / "capabilities" / "vld.egraph-silicon-optimizer.capability.json"
    if not manifest.is_file():
        pytest.skip("Capability manifest not exported yet")
    vl_py = repo_root.parent / "The Virtual Layer" / "python"
    if not vl_py.is_dir():
        pytest.skip("Sibling The Virtual Layer not present")
    if str(vl_py) not in sys.path:
        sys.path.insert(0, str(vl_py))

    from vl.capability_protocol import CapabilityResolver, verify_execution_receipt

    resolver = CapabilityResolver(verify_artifacts=True, strict_keys=True)
    discovered = resolver.discover([repo_root], strict=True)
    assert any(c.identity == "vld.egraph-silicon-optimizer" for c in discovered)
    assert not resolver.rejected_manifests

    a, b = IntentExpr.b_var("a"), IntentExpr.b_var("b")
    c = CircuitIR(
        circuit_id="cap_smoke",
        inputs=("a", "b"),
        outputs={"y": IntentExpr.b_or(IntentExpr.b_and(a, b), IntentExpr.b_and(a, IntentExpr.b_not(b)))},
    )
    receipt = resolver.execute("vld.egraph-silicon-optimizer", {"circuit": c.to_dict()})
    assert verify_execution_receipt(receipt) is True
    assert receipt.output["audit_status"] == "VERIFIED"
    assert receipt.output["post_dag_gates"] == 0
    assert receipt.output["pre_dag_gates"] == 4
