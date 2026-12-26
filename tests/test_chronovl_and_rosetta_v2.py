"""Comprehensive CI & adversarial verification suite for `vld.chronovl` (Project ChronoVL +
Chrono-Rosetta v2 + ProofProducingEGraph Q16 zero-`$mul` optimization).

Tests:
  1. Pillar 1: Poly-Algebraic Time-Warp (GF(2), Z + Kronecker Cyclotomic Guard, Z_256 2-adic PIR,
     Tropical + Karp eigenvalue, Non-Abelian S_3 cascade) + O(1) conservation unreachability proof.
  2. Frontier 2: Read-Only Passive FileVisor Discovery (0 calls to step()) with Prune-Before-Validate Tropical.
  3. Pillar 2: Nonlinear Poincare S-Matrix on Takahashi-Satsuma Box-Ball System (uKdV) + Light-Cone Fallback.
  4. Frontier 1: Zero-Prior Turing-Complete Rule 110 Spatiotemporal Ether Crystal (14-cell / period-7) +
     Burgers charge conservation + inelastic phase-gated circuit time-warp (0-bit error!).
  5. Pillar 3: Poincare Micro-Clock + D(pi)=0 Bisimulation Quotient Tower + O(1) invariant unreachability +
     Hierarchical A* optimal control synthesis.
  6. Pillar 4: E-CPU Associative Monoid Prefix-Scan (FSM + Z_65536 affine + Tropical Kadane DP) +
     O(log P) chained live mid-stream edits across non-power-of-two worker counts (P=7, P=13, P=64).
  7. Chrono-Rosetta v2 Gates 1–4:
     - Gate 1: Triangular Nested Loop (M=350 micro-parity + M=100,000 -> 25B cycles exact!)
     - Gate 2: Acyclic-MUL Polynomial Koopman (N=10M exact) vs Cyclic-MUL & SUB-doubling refusal!
     - Gate 3: 2-Pass RAM-Streaming LOAD + Live STORE Edit -> Aligned Incremental Segment Tree!
     - Gate 4: Aliasing RAM LOAD+STORE statically refused!
  8. ProofProducingEGraph Q16 ternary multiplier elimination + standalone rewrite proof audit!
"""
from __future__ import annotations

import sys
from fractions import Fraction
from pathlib import Path

import pytest

# ChronoVL is an optional numerical test family. Keep the default package and
# stdlib-only CI genuinely dependency-free; accelerated CI installs [numerics].
np = pytest.importorskip("numpy", reason="ChronoVL tests require the optional numerics extra")
pytest.importorskip("sympy", reason="ChronoVL tests require the optional numerics extra")

VLD_SRC = Path(__file__).resolve().parents[1] / "src"
if str(VLD_SRC) not in sys.path:
    sys.path.insert(0, str(VLD_SRC))

from vld.chronovl import (
    ChronoRosettaV2,
    ChronoVMv2,
    ECPUMonoidCompiler,
    EtherCrystalRenormalizer,
    PoincareSMatrixEngine,
    VirtualLayerNavigator,
    analyze_acyclic_mul_polynomiality,
    check_spectral_bit_bound,
    discover_virtual_layers,
    passive_discover_virtual_layers,
    prove_reachability_invariants,
    rule110_step_ring,
    time_warp_state,
)
from vld.compiler import IntentExpr, ProofProducingEGraph
from vld.independent_audit import verify_rewrite_proof_chain_standalone

# ==============================================================================
# 1. Poly-Algebraic Time-Warp + Kronecker Guard + Passive FileVisor Discovery
# ==============================================================================


class _HeterogeneousScrambledMachine:
    """14 scrambled channels hiding Z_AFFINE (unipotent shear), Z_256, GF(2) parity nibbles, and Tropical."""

    def __init__(self, seed: int = 73):
        self.D = 14
        rng = np.random.default_rng(seed)
        self.perm = rng.permutation(self.D).tolist()
        self.inv_perm = [0] * self.D
        for idx, p in enumerate(self.perm):
            self.inv_perm[p] = idx

    def sample_state(self, rng) -> list[int]:
        raw = [
            int(rng.integers(-20, 20)),
            int(rng.integers(-20, 20)),
            int(rng.integers(-20, 20)),
            int(rng.integers(0, 256)),
            int(rng.integers(0, 256)),
            int(rng.integers(0, 256)),
            int(rng.integers(0, 256)),
            int(rng.integers(-30, 30)),
            int(rng.integers(-30, 30)),
            int(rng.integers(-30, 30)),
            int(rng.integers(-30, 30)),
            int(rng.integers(0, 256)),
            int(rng.integers(0, 256)),
            int(rng.integers(0, 256)),
        ]
        return [raw[self.inv_perm[i]] for i in range(self.D)]

    def step(self, s: list[int]) -> list[int]:
        r = [int(s[self.perm[i]]) for i in range(self.D)]
        # [0,1,2]: unipotent mass-conserving Z shear (mass r0+r1+r2 invariant!)
        n0, n1, n2 = r[0] + r[1], r[1] + 1, r[2] - r[1] - 1
        # [3,4]: non-invertible Z_256 affine engine (even coefficients!)
        n3 = (6 * r[3] + 4 * r[4] + 11) % 256
        n4 = (2 * r[3] + 5 * r[4] + 3) % 256
        # [5,6]: GF(2) nibble-rotate parity-conserving bytes
        def rol4(v: int) -> int:
            lo, hi = v & 0xF, (v >> 4) & 0xF
            return ((((hi >> 1) | (hi << 3)) & 0xF) << 4) | (((lo << 1) | (lo >> 3)) & 0xF)
        n5, n6 = rol4(r[5]), rol4(r[6])
        # [7,8,9,10]: 4-ch Tropical (max,+) pipeline with Karp eigenvalue 13/3
        n7 = max(r[7] + 3, r[9] + 5)
        n8 = max(r[7] + 4, r[8] + 2)
        n9 = max(r[8] + 4, r[10] + 1)
        n10 = max(r[9] + 2, r[10] + 3)
        # [11,12,13]: 24-bit GF(2) LFSR-like linear bit mixer
        n11 = ((r[11] << 1) ^ (r[12] >> 7)) & 0xFF
        n12 = ((r[12] << 1) ^ (r[13] >> 7)) & 0xFF
        n13 = ((r[13] << 1) ^ ((r[11] >> 7) ^ ((r[11] >> 5) & 1))) & 0xFF
        nxt = [n0, n1, n2, n3, n4, n5, n6, n7, n8, n9, n10, n11, n12, n13]
        return [nxt[self.inv_perm[i]] for i in range(self.D)]


def test_pillar1_poly_algebra_active_passive_and_kronecker_guard() -> None:
    # Exact Kronecker Cyclotomic Guard certifies unipotent 3x3 Jordan block safely for T=10^12
    J3 = np.array([[1, 1, 0], [0, 1, 1], [0, 0, 1]], dtype=object)
    safe_j, _, _ = check_spectral_bit_bound(J3, 10**12)
    assert safe_j is True
    # Exponential matrix (rho=2) is properly refused for T=10^12
    Exp2 = np.array([[2, 0], [0, 1]], dtype=object)
    safe_e, _, _ = check_spectral_bit_bound(Exp2, 10**12)
    assert safe_e is False

    mach = _HeterogeneousScrambledMachine(seed=73)
    _, fibers, (_x_obs, _y_obs) = discover_virtual_layers(mach, n_probes=10, n_bursts=35, burst_len=3, seed=73)
    algs = {f["algebra"] for f in fibers}
    assert {"Z_AFFINE", "Z_256_AFFINE", "GF2_BITWISE_AFFINE", "TROPICAL_MAX_PLUS"}.issubset(algs)
    trop_f = next(f for f in fibers if f["algebra"] == "TROPICAL_MAX_PLUS")
    assert trop_f["karp_eigenvalue"] == Fraction(13, 3)

    # Verify 0-bit exact match at T=2,000 AND T=10^12 conservation law preservation
    rng = np.random.default_rng(999)
    s0 = mach.sample_state(rng)
    cur = list(s0)
    for _ in range(2_000):
        cur = mach.step(cur)
    warped = time_warp_state(fibers, s0, 2_000)
    assert warped == cur

    warped_1e12 = time_warp_state(fibers, s0, 10**12)
    ok_inv, viols = prove_reachability_invariants(fibers, s0, warped_1e12)
    assert ok_inv and not viols

    # Tampered target violating Z conservation proved unreachable in O(1)
    tampered = list(warped)
    tampered[mach.perm[0]] += 1
    ok_tamp, viols_tamp = prove_reachability_invariants(fibers, s0, tampered)
    assert not ok_tamp and len(viols_tamp) >= 1

    # Frontier 2: Strictly read-only Passive FileVisor Discovery (0 calls to step())
    # Generate passive dataset of 160 random transitions
    X_pass, Y_pass = [], []
    for _ in range(160):
        sx = mach.sample_state(rng)
        X_pass.append(sx)
        Y_pass.append(mach.step(sx))
    _, pass_fibers = passive_discover_virtual_layers(X_pass, Y_pass, val_frac=0.25)
    assert all(f["algebra"] != "UNKNOWN" for f in pass_fibers)
    assert time_warp_state(pass_fibers, s0, 2_000) == cur


# ==============================================================================
# 2. Pillar 2: Poincare S-Matrix on Box-Ball System (uKdV) + Multi-Cluster Fallback
# ==============================================================================


def _bbs_step(tape: np.ndarray) -> np.ndarray:
    out = np.zeros_like(tape)
    carry = 0
    for i in range(len(tape)):
        if tape[i] == 1:
            carry += 1
        elif carry > 0:
            out[i] = 1
            carry -= 1
    return out


def test_pillar2_poincare_smatrix_bbs_exact_zero_bit_error() -> None:
    eng = PoincareSMatrixEngine(_bbs_step)
    # 3 solitons of masses 4, 2, 1 colliding (including simultaneous/multi-body fallback check)
    init = [0, 1, 2, 3, 18, 19, 32]
    T = 80
    warped = eng.time_warp_execute(init, T)
    # Brute-force reference
    tape = np.zeros(500, dtype=np.uint8)
    for x in init:
        tape[x] = 1
    for _ in range(T):
        tape = _bbs_step(tape)
    ref = [int(i) for i in np.flatnonzero(tape)]
    assert warped == ref
    assert eng.stats["steps_skipped"] > 0


# ==============================================================================
# 3. Frontier 1: Zero-Prior Turing-Complete Rule 110 Ether Crystal Time-Warp
# ==============================================================================


def test_frontier1_rule110_ether_crystal_and_reaction_time_warp() -> None:
    ren = EtherCrystalRenormalizer(rule110_step_ring)
    ether = ren.discover_ether(seed=73)
    assert ether["px"] == 14
    assert ether["shift_left"] == 4
    assert ether["pt_shift"] == 1

    # Extract certified elementary gliders from random Rule 110 noise (0 hardcoded templates!)
    for s_idx in range(4):
        rng = np.random.default_rng(73 + s_idx)
        tape = rng.integers(0, 2, size=900, dtype=np.uint8)
        for _ in range(320):
            tape = rule110_step_ring(tape)
        _, defs = ren.parse_defects(tape, t=0, min_run=28)
        for d in defs:
            ren.certify_glider(d)
    assert len(ren.zoo) >= 2

    # Build a clean live Rule 110 tape with two discovered gliders and verify 0-bit match vs brute force
    gliders = list(ren.zoo.values())
    g_a = next((g for g in gliders if g["velocity"] > 0), gliders[0])
    g_b = next((g for g in gliders if g["velocity"] < g_a["velocity"]), gliders[-1])
    L = 700
    t_init = ren.make_ether(L, t=0, phi=0)
    _, _, phi_mid = ren.place_glider(t_init, g_a, 140, t=0, phi_L=0)
    ren.place_glider(t_init, g_b, 380, t=0, phi_L=phi_mid)

    T = 180
    warped_tape, stats = ren.time_warp(t_init, T, phi_L0=0)
    bf = t_init.copy()
    for t_step in range(1, T + 1):
        bf = rule110_step_ring(bf)
        bf[0] = ren.ether_bit(t_step, 0, 0)
        bf[-1] = ren.ether_bit(t_step, L - 1, (phi_mid + g_b["burgers"]) % ren.px)
    assert np.array_equal(warped_tape[20:-20], bf[20:-20])
    assert stats["steps_skipped"] > 0


# ==============================================================================
# 4. Pillar 3: Bisimulation Quotient Tower & Hierarchical A* Control Synthesis
# ==============================================================================


class _PipelinedMicroCPU:
    """Scrambled 5-ch pipelined micro-CPU: 4-cycle clock x 256 chaotic noise x 8 modes x 16x16 regs."""

    def __init__(self):
        self.D = 5
        self.n_actions = 4

    def sample_state(self, rng) -> list[int]:
        clk = int(rng.integers(0, 4))
        noise = int(rng.integers(0, 256))
        mode = int(rng.integers(0, 8))
        r0 = int(rng.integers(0, 16))
        # Preserve cross-action parity bit (r0 ^ r1) & 1 == 0
        r1 = (int(rng.integers(0, 8)) << 1) | (r0 & 1)
        return [noise, r0, clk, mode, r1]

    def step(self, s: list[int], action: int) -> list[int]:
        noise, r0, clk, mode, r1 = s
        n_noise = (noise * 137 + 29 + (r0 ^ mode) + action * 17) & 0xFF
        n_clk = (clk + 1) & 3
        if clk != 3:
            return [n_noise, r0, n_clk, mode, r1]
        # Commit at end of 4-cycle pipeline!
        if action == 0:
            n_mode = (mode + 1) & 7
            n_r0, n_r1 = r0, r1
        elif action == 1:
            n_mode = (mode - 1) & 7
            n_r0, n_r1 = r0, r1
        elif action == 2:
            n_mode = mode
            n_r0 = (r0 + (1 if mode >= 4 else 2)) & 15
            n_r1 = (r1 + (1 if mode >= 4 else 2)) & 15
        else:
            n_mode = mode
            n_r0 = (r0 + 2) & 15
            n_r1 = (r1 - 2) & 15
        return [n_noise, n_r0, n_clk, n_mode, n_r1]


def test_pillar3_bisimulation_quotient_tower_and_o1_unreachability() -> None:
    cpu = _PipelinedMicroCPU()
    nav = VirtualLayerNavigator(cpu, goal_channels=[1, 3, 4])
    tower = nav.discover_virtual_tower(n_probes=30, seed=73)
    assert tower["tau"] == 4
    assert tower["micro_clock_ch"] == 2
    assert tower["S1_commutation_defect"] == 0
    assert 0 in tower["noise_channels_quotiented"]
    assert tower["n_gf2_action_invariants"] >= 1

    # Reachable target solved & live-verified at micro-level
    s0 = [99, 0, 2, 0, 0]
    goal_ok = {1: 5, 3: 5, 4: 5}
    plan = nav.navigate_hierarchical(s0, goal_ok)
    assert plan["reachable"] is True and plan["verified_live_micro"] is True

    # Impossible parity target proved unreachable in 0 expansions!
    goal_bad = {1: 5, 3: 5, 4: 4}
    refuted = nav.navigate_hierarchical(s0, goal_bad)
    assert refuted["reachable"] is False
    assert refuted["proved_by_invariants"] is True
    assert refuted["states_expanded_S1"] == 0


# ==============================================================================
# 5. Pillar 4: E-CPU Monoid Prefix-Scan + O(log P) Live Segment-Tree Edits
# ==============================================================================


class _SerialStreamEngine:
    def __init__(self):
        self.D = 5
        self.alphabet = list(range(16))

    def sample_state(self, rng) -> list[int]:
        return [
            int(rng.integers(0, 12)),
            int(rng.integers(0, 65536)),
            int(rng.integers(-20, 20)),
            int(rng.integers(-20, 20)),
            int(rng.integers(-10, 10)),
        ]

    def step(self, s: list[int], sym: int) -> list[int]:
        q, h, cur, best, anc = s
        if sym % 4 == 0:
            nq = (q + 1 + (sym // 4)) % 12
        elif sym % 4 == 1:
            nq = (q * 5 + sym) % 12 if q < 8 else (11 - q)
        elif sym % 4 == 2:
            nq = 0 if (q == 11 and sym == 2) else ((q ^ 3) % 12)
        else:
            nq = (q + 7) % 12 if (q & 1) else ((q + 2) % 12)
        nh = (2 * h + 17 + sym) & 0xFFFF
        w = sym - 7
        ncur = max(cur + w, anc + w)
        nbest = max(best, ncur)
        return [nq, nh, ncur, nbest, anc]


def test_pillar4_ecpu_monoid_prefix_scan_and_chained_live_edits() -> None:
    eng = _SerialStreamEngine()
    comp = ECPUMonoidCompiler(eng)
    fibers = comp.discover_and_compile(n_probes=12, seed=73)
    kinds = {f["kind"] for f in fibers}
    assert "FSM" in kinds and "TROP" in kinds and "AFF_MOD(Z_65536)" in kinds

    rng = np.random.default_rng(123)
    s0 = [0, 0, 0, 0, 0]
    stream = [int(x) for x in rng.integers(0, 16, size=512)]
    for n_workers in (7, 13, 64):
        ctx = comp.parallel_prefix_scan_execute(s0, stream, n_workers=n_workers)
        cur = list(s0)
        for t, sym in enumerate(stream):
            cur = eng.step(cur, sym)
            assert ctx["full_trace"][t + 1] == cur

        # Chained live 1-byte mid-stream edits including pos 0 and pos T-1!
        stream_mut = list(stream)
        for pos, new_sym in [(0, 15), (len(stream) // 2, 3), (len(stream) - 1, 11)]:
            stream_mut[pos] = new_sym
            upd = comp.live_edit_incremental(ctx, s0, pos, new_sym)
            ref = list(s0)
            for sym in stream_mut:
                ref = eng.step(ref, sym)
            assert upd["final_state"] == ref


# ==============================================================================
# 6. Chrono-Rosetta v2 All 4 Gates + Adversarial SUB-Doubling Refusal
# ==============================================================================


def _build_triangular_nested(M: int) -> list[tuple]:
    return [
        ("MOVI", 0, 0), ("MOVI", 2, 0), ("MOVI", 4, 0x53), ("MOVI", 7, M),
        ("MOVI", 1, 0), ("ADDI", 3, 0, 1),
        ("ADD", 2, 2, 0), ("ADD", 2, 2, 1), ("ADDI", 2, 2, 1),
        ("ADDI", 1, 1, 1), ("BLT", 1, 3, 6),
        ("ROL4_PAIR", 4, 4), ("ADDI", 0, 0, 1), ("BLT", 0, 7, 4), ("HALT",),
    ]


def _build_acyclic_mul(N: int) -> list[tuple]:
    return [
        ("MOVI", 0, 0), ("MOVI", 2, 0), ("MOVI", 7, N),
        ("MUL", 1, 0, 0), ("MULI", 3, 0, 3), ("ADD", 2, 2, 1), ("ADD", 2, 2, 3),
        ("ADDI", 2, 2, 1), ("ADDI", 0, 0, 1), ("BLT", 0, 7, 3), ("HALT",),
    ]


def _build_ram_two_pass(N_ram: int, edit_addr: int, edit_val: int) -> list[tuple]:
    return [
        ("MOVI", 0, 0), ("MOVI", 1, 0), ("MOVI", 2, 0), ("MOVI", 3, 0),
        ("MOVI", 4, 0), ("MOVI", 5, 0), ("MOVI", 7, N_ram),
        ("LOAD", 6, 0), ("FSM12", 1, 1, 6),
        ("ADD", 2, 2, 2), ("ADDI", 2, 2, 17), ("ADD", 2, 2, 6), ("MOD65536", 2, 2),
        ("ADDI", 6, 6, -7), ("ADD", 3, 3, 6), ("ADD", 6, 5, 6), ("MAX", 3, 3, 6), ("MAX", 4, 4, 3),
        ("ADDI", 0, 0, 1), ("BLT", 0, 7, 7),
        ("MOVI", 0, N_ram + 1), ("LOAD", 6, 0), ("BEQI", 6, 1, 35),
        ("MOVI", 6, 1), ("STORE", 0, 6),
        ("MOVI", 0, edit_addr), ("MOVI", 6, edit_val), ("STORE", 0, 6),
        ("MOVI", 0, 0), ("MOVI", 1, 0), ("MOVI", 2, 0), ("MOVI", 3, 0),
        ("MOVI", 4, 0), ("MOVI", 5, 0), ("JMP", 7), ("HALT",),
    ]


def test_chrono_rosetta_v2_all_four_gates_and_sub_doubling_refusal() -> None:
    # Gate 1: Triangular Nested Loop (M=200 micro-parity + M=100,000 -> 25B cycles exact!)
    p1 = _build_triangular_nested(200)
    gt1 = ChronoVMv2(p1).run_brute_force()
    sr1 = ChronoRosettaV2(ChronoVMv2(p1), warmup_iters=4).run_accelerated()
    assert gt1["regs"] == sr1["regs"] and gt1["cycles"] == sr1["total_cycles"]
    assert any("RECURSIVE_RG_SCALE2" in w["tier"] for w in sr1["warp_log"])

    M = 100_000
    sr1_big = ChronoRosettaV2(ChronoVMv2(_build_triangular_nested(M)), warmup_iters=4).run_accelerated()
    assert sr1_big["regs"][2] == (M * M * (M + 1)) // 2
    assert sr1_big["total_cycles"] == 4 + 5 * M + 5 * (M * (M + 1) // 2) + 1

    # Gate 2: Acyclic-MUL Polynomial vs Cyclic-MUL & SUB-doubling refusal
    p2 = _build_acyclic_mul(10_000)
    gt2 = ChronoVMv2(p2).run_brute_force()
    sr2 = ChronoRosettaV2(ChronoVMv2(p2), warmup_iters=6).run_accelerated()
    assert gt2["regs"] == sr2["regs"] and gt2["cycles"] == sr2["total_cycles"]
    N10 = 10_000_000
    sr2_big = ChronoRosettaV2(ChronoVMv2(_build_acyclic_mul(N10)), warmup_iters=6).run_accelerated()
    assert sr2_big["regs"][2] == (N10 - 1) * N10 * (2 * N10 - 1) // 6 + 3 * (N10 - 1) * N10 // 2 + N10

    p_cyc = [
        ("MOVI", 0, 0), ("MOVI", 1, 3), ("MOVI", 7, 100),
        ("MUL", 1, 1, 1), ("MOD256", 1, 1), ("ADDI", 0, 0, 1), ("BLT", 0, 7, 3), ("HALT",),
    ]
    gt_c = ChronoVMv2(p_cyc).run_brute_force()
    sr_c = ChronoRosettaV2(ChronoVMv2(p_cyc), warmup_iters=6).run_accelerated()
    assert sr_c["cycles_warped"] == 0 and gt_c["regs"] == sr_c["regs"] and gt_c["cycles"] == sr_c["total_cycles"]

    # Hardening test: SUB-based doubling (`tmp = 0 - x; x = x - tmp` = `2x`) AND
    # oscillating negation (`MULI r, r, -1` and `SUB r, 0, r`) MUST all be refused!
    ok_sub, _, _ = analyze_acyclic_mul_polynomiality([("MOVI", 2, 0), ("SUB", 3, 2, 1), ("SUB", 1, 1, 3)])
    assert ok_sub is False
    ok_neg_muli, _, _ = analyze_acyclic_mul_polynomiality([("MULI", 0, 0, -1), ("ADDI", 1, 1, 1)])
    assert ok_neg_muli is False
    ok_neg_sub, _, _ = analyze_acyclic_mul_polynomiality([("MOVI", 1, 0), ("SUB", 0, 1, 0), ("MUL", 2, 0, 0)])
    assert ok_neg_sub is False

    # End-to-end execution of (-1)^k oscillating loop MUST match brute-force with 0 crash
    prog_neg = [
        ("MOVI", 0, 1), ("MOVI", 1, 0), ("MOVI", 2, 50),
        ("MULI", 0, 0, -1), ("ADDI", 1, 1, 1), ("BLT", 1, 2, 3), ("HALT",),
    ]
    bf_neg = ChronoVMv2(prog_neg).run_brute_force()
    acc_neg = ChronoRosettaV2(ChronoVMv2(prog_neg)).run_accelerated()
    assert bf_neg["regs"] == acc_neg["regs"] and bf_neg["cycles"] == acc_neg["total_cycles"]

    # Hardening test: Outer loop with delayed MOD256 wrap MUST NOT silently miscompute via Scale-2 RG!
    prog_outer_mod = [
        ("MOVI", 0, 0), ("MOVI", 1, 60), ("MOVI", 2, 0), ("MOVI", 3, 0),
        ("MOVI", 4, 0), ("ADDI", 5, 0, 10),
        ("ADD", 2, 2, 4), ("ADDI", 4, 4, 1), ("BLT", 4, 5, 6),
        ("ADDI", 3, 3, 10), ("MOD256", 3, 3), ("ADD", 7, 7, 3),
        ("ADDI", 0, 0, 1), ("BLT", 0, 1, 4), ("HALT",),
    ]
    bf_om = ChronoVMv2(prog_outer_mod).run_brute_force()
    acc_om = ChronoRosettaV2(ChronoVMv2(prog_outer_mod)).run_accelerated()
    assert bf_om["regs"] == acc_om["regs"] and bf_om["cycles"] == acc_om["total_cycles"]

    # Hardening test: RAM wrap (end_a > len(ram)) and out-of-alphabet RAM values (> 15) MUST match brute-force
    prog_ram_wrap = [
        ("MOVI", 0, 0), ("MOVI", 1, 80),
        ("LOAD", 2, 0), ("ADD", 3, 3, 2), ("MOD65536", 3, 3), ("ADDI", 0, 0, 1), ("BLT", 0, 1, 2), ("HALT",),
    ]
    ram_64 = [(i * 3) % 16 for i in range(64)]
    bf_rw = ChronoVMv2(prog_ram_wrap, ram_init=ram_64).run_brute_force()
    acc_rw = ChronoRosettaV2(ChronoVMv2(prog_ram_wrap, ram_init=ram_64)).run_accelerated()
    assert bf_rw["regs"] == acc_rw["regs"] and bf_rw["cycles"] == acc_rw["total_cycles"]

    prog_ram_big = [
        ("MOVI", 0, 0), ("MOVI", 1, 50),
        ("LOAD", 2, 0), ("ADD", 3, 3, 2), ("MOD65536", 3, 3), ("ADDI", 0, 0, 1), ("BLT", 0, 1, 2), ("HALT",),
    ]
    bf_rb = ChronoVMv2(prog_ram_big, ram_init=[20] * 64).run_brute_force()
    acc_rb = ChronoRosettaV2(ChronoVMv2(prog_ram_big, ram_init=[20] * 64)).run_accelerated()
    assert bf_rb["regs"] == acc_rb["regs"] and bf_rb["cycles"] == acc_rb["total_cycles"]

    # Gate 3: 2-Pass RAM-Streaming LOAD + Live STORE Edit -> Aligned Incremental Segment Tree
    rng = np.random.default_rng(4242)
    N_ram = 2048
    ram = [int(x) for x in rng.integers(0, 16, size=N_ram)] + [0, 0]
    p3 = _build_ram_two_pass(N_ram, 513, (ram[513] + 7) % 16)
    gt3 = ChronoVMv2(p3, ram_init=ram).run_brute_force()
    sr3 = ChronoRosettaV2(ChronoVMv2(p3, ram_init=ram), warmup_iters=6).run_accelerated()
    assert gt3["regs"] == sr3["regs"] and gt3["cycles"] == sr3["total_cycles"]
    assert len(sr3["warp_log"]) == 2
    assert "FULL_ECPU_SCAN" in sr3["warp_log"][0]["mode"]
    assert "INCREMENTAL_SEGTREE(dirty_chunks=1," in sr3["warp_log"][1]["mode"]

    # Gate 4: Aliasing RAM LOAD+STORE inside same loop MUST be statically refused
    p_al = [
        ("MOVI", 0, 0), ("MOVI", 7, 100), ("LOAD", 1, 0), ("ADDI", 1, 1, 1),
        ("STORE", 0, 1), ("ADDI", 0, 0, 1), ("BLT", 0, 7, 2), ("HALT",),
    ]
    gt_a = ChronoVMv2(p_al, ram_init=[0] * 128).run_brute_force()
    sr_a = ChronoRosettaV2(ChronoVMv2(p_al, ram_init=[0] * 128), warmup_iters=6).run_accelerated()
    assert sr_a["cycles_warped"] == 0 and gt_a["regs"] == sr_a["regs"] and gt_a["cycles"] == sr_a["total_cycles"]


def test_proof_producing_egraph_q16_zero_mul_and_standalone_audit() -> None:
    x0 = IntentExpr("q16_lit", (), {"lane": 0})
    x1 = IntentExpr("q16_lit", (), {"lane": 1})
    x2 = IntentExpr("q16_lit", (), {"lane": 2})
    m0 = IntentExpr("q16_mul_const", (x0,), {"weight_q16": 65536})
    m1 = IntentExpr("q16_mul_const", (x1,), {"weight_q16": -65536})
    m2 = IntentExpr("q16_mul_const", (x2,), {"weight_q16": 0})
    src = IntentExpr(
        "q16_relu",
        (IntentExpr("q16_relu", (IntentExpr("q16_add", (IntentExpr("q16_add", (m0, m1), {}), m2), {}),), {}),),
        {},
    )
    eg = ProofProducingEGraph()
    eg.add_expr(src)
    assert eg.saturate(max_rounds=10) > 0
    best = min(
        eg.equivalent_expressions(src),
        key=lambda e: (str(e.to_dict()).count("q16_mul_const"), str(e.to_dict()).count("q16_add"), str(e.to_dict()).count("q16_relu")),
    )
    assert "q16_mul_const" not in str(best.to_dict())
    steps = eg.extract_proof_chain(src, best)
    assert len(steps) >= 4
    verdict = verify_rewrite_proof_chain_standalone(src.to_dict(), best.to_dict(), [s.to_dict() for s in steps])
    assert verdict["status"] == "VERIFIED"

    # Strict zero-float guard in standalone audit: float weight_q16=0.0 MUST be rejected
    from vld.compiler import RewriteProofStep
    from vld.independent_audit import IndependentAuditError, ed25519_verify_standalone

    bad_src = IntentExpr("q16_mul_const", (x0,), {"weight_q16": 0.0})
    bad_tgt = IntentExpr("q16_const", (), {"value_q16": 0})
    bad_step = RewriteProofStep(0, "q16_ternary_mul_zero", bad_src.to_dict(), bad_tgt.to_dict())
    with pytest.raises(IndependentAuditError):
        verify_rewrite_proof_chain_standalone(bad_src.to_dict(), bad_tgt.to_dict(), [bad_step.to_dict()])

    # ProofProducingEGraph itself MUST NOT coerce float/bool weight_q16 or value_q16 via int()
    for bad_e in (
        IntentExpr("q16_mul_const", (x0,), {"weight_q16": 0.5}),
        IntentExpr("q16_mul_const", (x0,), {"weight_q16": 0.0}),
        IntentExpr("q16_mul_const", (x0,), {"weight_q16": False}),
        IntentExpr("q16_add", (x0, IntentExpr("q16_const", (), {"value_q16": 0.5})), {}),
        IntentExpr("q16_add", (x0, IntentExpr("q16_const", (), {"value_q16": False})), {}),
    ):
        eg_bad = ProofProducingEGraph()
        eg_bad.add_expr(bad_e)
        assert eg_bad.saturate(max_rounds=4) == 0
        assert eg_bad.equivalent_expressions(bad_e) == (bad_e,)

    # Adversarial non-str / non-bytes inputs to ed25519_verify_standalone MUST return False fail-closed
    class _FakeLen:
        def __len__(self) -> int:
            return 64

        def __add__(self, _other: object) -> str:
            return "0" * 192

    for bad_args in (
        (None, b"msg", "0" * 128),
        (123, b"msg", "0" * 128),
        (b"0" * 64, b"msg", b"0" * 128),
        ("0" * 64, "str-msg", "0" * 128),
        ("0" * 64, memoryview(b"msg"), "0" * 128),
        (_FakeLen(), b"msg", "0" * 128),
    ):
        assert ed25519_verify_standalone(*bad_args) is False  # type: ignore[arg-type]


def test_chrono_rosetta_v2_adversarial_horizon_dirty_ram_and_rg_coupling() -> None:
    # 1. Dirty out-of-alphabet STORE at target_end (= end_a - 1) MUST fail closed (no KeyError),
    #    and a subsequent repairing STORE MUST still refresh the dirty chunk cleanly!
    prog_ram_dirty = [
        ("MOVI", 0, 0),
        ("MOVI", 1, 40),
        ("MOVI", 2, 0),
        ("LOAD", 3, 0),
        ("FSM12", 2, 2, 3),
        ("ADDI", 0, 0, 1),
        ("BLT", 0, 1, 3),
        ("BEQI", 4, 2, 19),
        ("BEQI", 4, 1, 14),
        ("MOVI", 4, 1),
        ("MOVI", 6, 39),
        ("MOVI", 7, 999),
        ("STORE", 6, 7),
        ("JMP", 0),
        ("MOVI", 4, 2),
        ("MOVI", 6, 39),
        ("MOVI", 7, 5),
        ("STORE", 6, 7),
        ("JMP", 0),
        ("HALT",),
    ]
    ram_init = [i % 16 for i in range(64)]
    bf_d = ChronoVMv2(prog_ram_dirty, ram_init=list(ram_init)).run_brute_force()
    acc_d = ChronoRosettaV2(ChronoVMv2(prog_ram_dirty, ram_init=list(ram_init))).run_accelerated()
    assert acc_d["regs"] == bf_d["regs"] and acc_d["total_cycles"] == bf_d["cycles"]

    # 2. Cubic ACYCLIC_POLY d(k) = k(k-1)(k-2) + k - 10 (collinear on k=0,1,2) MUST NOT warp past exit
    prog_cubic = [
        ("ADDI", 1, 0, -1),
        ("ADDI", 2, 0, -2),
        ("MUL", 3, 0, 1),
        ("MUL", 3, 3, 2),
        ("ADD", 3, 3, 0),
        ("ADDI", 0, 0, 1),
        ("BLT", 3, 4, 0),
        ("HALT",),
    ]
    init_cubic = [-6, 0, 0, 0, 10, 0, 0, 0]
    bf_c = ChronoVMv2(prog_cubic, init_regs=list(init_cubic)).run_brute_force()
    acc_c = ChronoRosettaV2(ChronoVMv2(prog_cubic, init_regs=list(init_cubic))).run_accelerated()
    assert acc_c["regs"] == bf_c["regs"] and acc_c["total_cycles"] == bf_c["cycles"]

    # 3. Z_256_AFFINE wrap-around side exit (BEQI r0, 5 after 255->0 wrap) MUST NOT be skipped
    prog_wrap = [
        ("ADDI", 0, 0, 1),
        ("MOD256", 0, 0),
        ("ADDI", 1, 1, 1),
        ("BEQI", 0, 5, 5),
        ("BLTI", 1, 100, 0),
        ("HALT",),
    ]
    init_wrap = [244, 0, 0, 0, 0, 0, 0, 0]
    bf_w = ChronoVMv2(prog_wrap, init_regs=list(init_wrap)).run_brute_force()
    acc_w = ChronoRosettaV2(ChronoVMv2(prog_wrap, init_regs=list(init_wrap))).run_accelerated()
    assert acc_w["regs"] == bf_w["regs"] and acc_w["total_cycles"] == bf_w["cycles"]

    # 4. Multi-branch POLY_ALGEBRA with clean Z_AFFINE side-exit BEQI + back-edge BLTI warps cleanly!
    prog_multi_br = [
        ("ADDI", 0, 0, 1),
        ("ADDI", 1, 1, 2),
        ("BEQI", 0, 42, 4),
        ("BLTI", 0, 100, 0),
        ("HALT",),
    ]
    bf_m = ChronoVMv2(prog_multi_br).run_brute_force()
    acc_m = ChronoRosettaV2(ChronoVMv2(prog_multi_br)).run_accelerated()
    assert acc_m["regs"] == bf_m["regs"] and acc_m["total_cycles"] == bf_m["cycles"]
    assert acc_m["cycles_warped"] > 0

    # 5. _outer_body_is_clean_rg MUST reject outer ROL4_PAIR r4 read as ins[1] of inner BLT(4, 2, 1)
    prog_rol_inner = [
        ("MOVI", 2, 200),
        ("ADDI", 2, 2, -1),
        ("ADDI", 5, 5, 1),
        ("BLT", 4, 2, 1),
        ("ROL4_PAIR", 4, 4),
        ("ADDI", 0, 0, 1),
        ("BLT", 0, 1, 0),
        ("HALT",),
    ]
    init_ri = [0, 30, 0, 0, 0x11, 0, 0, 0]
    vm_ri = ChronoVMv2(prog_rol_inner, init_regs=list(init_ri))
    ros_ri = ChronoRosettaV2(vm_ri)
    acc_ri = ros_ri.run_accelerated()
    bf_ri = ChronoVMv2(prog_rol_inner, init_regs=list(init_ri)).run_brute_force()
    assert acc_ri["regs"] == bf_ri["regs"] and acc_ri["total_cycles"] == bf_ri["cycles"]
    assert ros_ri._outer_body_is_clean_rg(0, 6) is False
