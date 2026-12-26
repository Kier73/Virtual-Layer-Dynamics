"""Project Chrono-Rosetta v2 (`vld.chronovl.chrono_rosetta_v2`):

  - Tier 1: Poly-Algebraic Return Map (Z, Z_256, GF(2), Tropical) + Multi-Guard Solver
  - Tier 2: Statically Certified Acyclic-MUL Polynomial Koopman + Recursive Scale-2 RG
            (Triangular Nested Loops)
  - Tier 3: RAM-Streaming Linear-Stride LOAD -> Aligned E-CPU Monoid Segment Tree +
            FileVisor Write-Barrier

Hardening improvement over initial Agent Improv draft:
  - `analyze_acyclic_mul_polynomiality` also flags `SUB` self-overlap (`SUB r, x, y` where
    `deps[x] & deps[y]` is non-empty, preventing `tmp = 0 - x; x = x - tmp` = `2x` doubling bypass).
"""
from __future__ import annotations

import math
import time
from collections import defaultdict

import numpy as np

from .poly_algebra import (
    NEG_INF,
    check_spectral_bit_bound,
    exact_affine_pow,
    exact_z_fit_affine,
    exact_z_nullspace,
    find_weak_components,
    gf2_affine_pow,
    gf2_fit_affine,
    gf2_nullspace,
    monoid_compose,
    pack_bits_to_channels,
    tarjan_scc,
    trop_matmul,
    trop_matvec,
    unpack_channels_to_bits,
    z2k_fit_affine_exact,
)

# ==============================================================================
# 1. BYTECODE VM WITH FILEVISOR RAM WRITE-BARRIER
# ==============================================================================


class ChronoVMv2:
    def __init__(
        self,
        program: list[tuple],
        init_regs: list[int] | None = None,
        ram_init: list[int] | None = None,
        ram_size: int = 64,
    ):
        self.prog = list(program)
        self.regs = list(init_regs) if init_regs is not None else [0] * 8
        self.ram = list(ram_init) if ram_init is not None else [0] * ram_size
        self.pc = 0
        self.cycles = 0
        self.halted = False
        self.dirty_ram_writes: list[int] = []

    def step_instr(self) -> tuple[int, tuple, bool | None]:
        if self.halted or self.pc < 0 or self.pc >= len(self.prog):
            self.halted = True
            return self.pc, ("HALT",), None
        pc0, ins, r = self.pc, self.prog[self.pc], self.regs
        op, taken, next_pc = ins[0], None, pc0 + 1

        if op == "MOVI":
            r[ins[1]] = int(ins[2])
        elif op == "MOV":
            r[ins[1]] = r[ins[2]]
        elif op == "ADD":
            r[ins[1]] = r[ins[2]] + r[ins[3]]
        elif op == "SUB":
            r[ins[1]] = r[ins[2]] - r[ins[3]]
        elif op == "ADDI":
            r[ins[1]] = r[ins[2]] + int(ins[3])
        elif op == "MUL":
            r[ins[1]] = r[ins[2]] * r[ins[3]]
        elif op == "MULI":
            r[ins[1]] = r[ins[2]] * int(ins[3])
        elif op == "MAX":
            r[ins[1]] = max(r[ins[2]], r[ins[3]])
        elif op == "MAXI":
            r[ins[1]] = max(r[ins[2]], int(ins[3]))
        elif op == "XOR":
            r[ins[1]] = r[ins[2]] ^ r[ins[3]]
        elif op == "XORI":
            r[ins[1]] = r[ins[2]] ^ int(ins[3])
        elif op == "ANDI":
            r[ins[1]] = r[ins[2]] & int(ins[3])
        elif op == "MOD256":
            r[ins[1]] = r[ins[2]] & 0xFF
        elif op == "MOD65536":
            r[ins[1]] = r[ins[2]] & 0xFFFF
        elif op == "ROL4_PAIR":
            v = r[ins[2]] & 0xFF
            lo, hi = v & 0xF, (v >> 4) & 0xF
            r[ins[1]] = ((((hi >> 1) | (hi << 3)) & 0xF) << 4) | (((lo << 1) | (lo >> 3)) & 0xF)
        elif op == "FSM12":
            q, sym = r[ins[2]] % 12, r[ins[3]] & 0xF
            if sym % 4 == 0:
                r[ins[1]] = (q + 1 + (sym // 4)) % 12
            elif sym % 4 == 1:
                r[ins[1]] = (q * 5 + sym) % 12 if q < 8 else (11 - q)
            elif sym % 4 == 2:
                r[ins[1]] = 0 if (q == 11 and sym == 2) else ((q ^ 3) % 12)
            else:
                r[ins[1]] = (q + 7) % 12 if (q & 1) else ((q + 2) % 12)
        elif op == "LOAD":
            r[ins[1]] = self.ram[r[ins[2]] % len(self.ram)]
        elif op == "STORE":
            addr = r[ins[1]] % len(self.ram)
            self.ram[addr] = r[ins[2]]
            self.dirty_ram_writes.append(addr)
        elif op == "BLT":
            taken = r[ins[1]] < r[ins[2]]
            if taken:
                next_pc = int(ins[3])
        elif op == "BLTI":
            taken = r[ins[1]] < int(ins[2])
            if taken:
                next_pc = int(ins[3])
        elif op == "BNE":
            taken = r[ins[1]] != r[ins[2]]
            if taken:
                next_pc = int(ins[3])
        elif op == "BEQI":
            taken = r[ins[1]] == int(ins[2])
            if taken:
                next_pc = int(ins[3])
        elif op == "JMP":
            taken, next_pc = True, int(ins[1])
        elif op == "HALT":
            self.halted, next_pc = True, pc0
        else:
            raise ValueError(f"Unknown opcode: {op}")

        self.pc = next_pc
        self.cycles += 1
        return pc0, ins, taken

    def run_brute_force(self, max_cycles: int = 10_000_000) -> dict:
        t0 = time.perf_counter()
        while not self.halted and self.cycles < max_cycles:
            self.step_instr()
        return {
            "regs": list(self.regs),
            "cycles": self.cycles,
            "halted": self.halted,
            "ms": (time.perf_counter() - t0) * 1000,
        }


# ==============================================================================
# 2. EXACT INTEGER NEWTON-GREGORY LIFTING & ACYCLIC-MUL THEOREM
# ==============================================================================


def newton_gregory_coeffs(seq: list[int]) -> list[int]:
    cur, coeffs = [int(v) for v in seq], []
    while cur:
        coeffs.append(cur[0])
        cur = [cur[i + 1] - cur[i] for i in range(len(cur) - 1)]
    return coeffs


def eval_newton_gregory(coeffs: list[int], k: int) -> int:
    return sum(c * math.comb(k, m) for m, c in enumerate(coeffs) if c != 0)


def analyze_acyclic_mul_polynomiality(instrs: list[tuple]) -> tuple[bool, int, set[int]]:
    """Static Acyclic-MUL Polynomiality Certificate:
    Certifies that a straight-line basic block with MUL produces exact integer polynomials
    in iteration index k (refusing cyclic MUL such as x' = x*x, doubling x' = 2*x via ADD/SUB,
    and oscillating negation x' = -x via `MULI r, r, -1` or `SUB r, 0, r` since (-1)^k is non-polynomial),
    and returns the exact static upper bound on polynomial degree.
    """
    if not all(ins[0] in {"MOV", "MOVI", "ADD", "SUB", "ADDI", "MUL", "MULI"} for ins in instrs):
        return False, -1, set()
    deps = {r: {r} for r in range(8)}
    written: set[int] = set()

    for ins in instrs:
        op, rd = ins[0], ins[1]
        written.add(rd)
        if op == "MOVI":
            deps[rd] = set()
        elif op in ("MOV", "ADDI"):
            deps[rd] = set(deps[ins[2]])
        elif op in ("ADD", "SUB", "MUL"):
            deps[rd] = deps[ins[2]] | deps[ins[3]]
        elif op == "MULI":
            deps[rd] = set() if int(ins[3]) == 0 else set(deps[ins[2]])

    edges = [(j, i) for i in range(8) for j in deps[i]]
    sccs = tarjan_scc(range(8), edges)

    # Topological SCC evaluation: reject any multi-register cycle (len > 1), and for each
    # singleton register r track exact signed linear self-coefficient `coeff[x]` on initial r,
    # nonlinearity flag `nonlin[x]`, and non-r polynomial degree `other_deg[x]` (-1 = exact 0).
    # A scalar recurrence r' = c * r + p(k) is polynomial in k iff !nonlin[r] and c in {0, +1}.
    reg_deg = {r: 0 for r in range(8)}
    for comp in sccs:
        if len(comp) > 1:
            return False, -1, written
        r = comp[0]
        if r not in written:
            continue
        coeff = {j: (1 if j == r else 0) for j in range(8)}
        nonlin = {j: False for j in range(8)}
        other_deg = {j: (-1 if j == r else reg_deg[j]) for j in range(8)}

        for ins in instrs:
            op, rd = ins[0], ins[1]
            if op == "MOVI":
                coeff[rd] = 0
                nonlin[rd] = False
                other_deg[rd] = -1 if int(ins[2]) == 0 else 0
            elif op == "MOV":
                ra = ins[2]
                coeff[rd], nonlin[rd], other_deg[rd] = coeff[ra], nonlin[ra], other_deg[ra]
            elif op == "ADDI":
                ra, imm = ins[2], int(ins[3])
                coeff[rd], nonlin[rd] = coeff[ra], nonlin[ra]
                other_deg[rd] = other_deg[ra] if imm == 0 else max(0, other_deg[ra])
            elif op == "ADD":
                ra, rb = ins[2], ins[3]
                coeff[rd] = coeff[ra] + coeff[rb]
                nonlin[rd] = nonlin[ra] or nonlin[rb]
                other_deg[rd] = max(other_deg[ra], other_deg[rb])
            elif op == "SUB":
                ra, rb = ins[2], ins[3]
                coeff[rd] = coeff[ra] - coeff[rb]
                nonlin[rd] = nonlin[ra] or nonlin[rb]
                other_deg[rd] = max(other_deg[ra], other_deg[rb])
            elif op == "MULI":
                ra, imm = ins[2], int(ins[3])
                if imm == 0:
                    coeff[rd], nonlin[rd], other_deg[rd] = 0, False, -1
                else:
                    coeff[rd] = coeff[ra] * imm
                    nonlin[rd] = nonlin[ra]
                    other_deg[rd] = other_deg[ra]
            elif op == "MUL":
                ra, rb = ins[2], ins[3]
                if nonlin[ra] or nonlin[rb] or (coeff[ra] != 0 and coeff[rb] != 0):
                    coeff[rd], nonlin[rd], other_deg[rd] = 0, True, 0
                elif coeff[ra] != 0:
                    if other_deg[rb] < 0:
                        coeff[rd], nonlin[rd], other_deg[rd] = 0, False, -1
                    else:
                        coeff[rd], nonlin[rd], other_deg[rd] = 0, True, 0
                elif coeff[rb] != 0:
                    if other_deg[ra] < 0:
                        coeff[rd], nonlin[rd], other_deg[rd] = 0, False, -1
                    else:
                        coeff[rd], nonlin[rd], other_deg[rd] = 0, True, 0
                else:
                    coeff[rd] = 0
                    nonlin[rd] = False
                    other_deg[rd] = -1 if (other_deg[ra] < 0 or other_deg[rb] < 0) else (other_deg[ra] + other_deg[rb])

        if nonlin[r] or coeff[r] not in (0, 1):
            return False, -1, written
        if coeff[r] == 1:
            reg_deg[r] = 0 if other_deg[r] < 0 else (other_deg[r] + 1)
        else:
            reg_deg[r] = max(0, other_deg[r])
    return True, max(reg_deg.values()), written


# ==============================================================================
# 3. ALIGNED E-CPU RAM MONOID SEGMENT TREE WITH ARBITRARY RANGE QUERIES
# ==============================================================================


class MonoidEl:
    def __init__(self, kind: str, data):
        self.kind, self.data = kind, data

    @staticmethod
    def compose(r: MonoidEl, l: MonoidEl) -> MonoidEl:
        if r.kind == "FSM":
            return MonoidEl("FSM", monoid_compose(r.data, l.data))
        if r.kind == "AFF_MOD":
            (Mr, cr, mod), (Ml, cl, _) = r.data, l.data
            return MonoidEl("AFF_MOD", ((Mr @ Ml) % mod, (Mr @ cl + cr) % mod, mod))
        if r.kind == "TROP":
            return MonoidEl("TROP", trop_matmul(r.data, l.data))
        raise ValueError(r.kind)

    def apply(self, x: list[int]) -> list[int]:
        if self.kind == "FSM":
            return [self.data[x[0]]]
        if self.kind == "AFF_MOD":
            M, c, mod = self.data
            return [int(v) for v in ((M @ (np.array(x, dtype=np.int64) % mod) + c) % mod)]
        if self.kind == "TROP":
            return [int(v) for v in trop_matvec(self.data, np.array(x, dtype=object))]
        raise ValueError(self.kind)


class AlignedMonoidSegmentTree:
    """Address-0-aligned Segment Tree supporting O(log P) arbitrary sub-range queries & dirty-chunk updates."""

    def __init__(self, leaves: list[MonoidEl]):
        self.P, self.size = len(leaves), 1
        while self.size < self.P:
            self.size <<= 1
        self.tree: list[MonoidEl | None] = [None] * (2 * self.size)
        for i, m in enumerate(leaves):
            self.tree[self.size + i] = m
        for i in range(self.size - 1, 0, -1):
            self.tree[i] = self._merge(self.tree[2 * i], self.tree[2 * i + 1])

    @staticmethod
    def _merge(l: MonoidEl | None, r: MonoidEl | None) -> MonoidEl | None:
        return r if l is None else (l if r is None else MonoidEl.compose(r, l))

    def update_leaf(self, idx: int, m: MonoidEl) -> int:
        pos, merges = self.size + idx, 0
        self.tree[pos] = m
        pos >>= 1
        while pos >= 1:
            self.tree[pos] = self._merge(self.tree[2 * pos], self.tree[2 * pos + 1])
            pos >>= 1
            merges += 1
        return merges

    def range_query(self, lo_chunk: int, hi_chunk_excl: int) -> MonoidEl | None:
        if lo_chunk >= hi_chunk_excl:
            return None
        l, r = self.size + lo_chunk, self.size + hi_chunk_excl - 1
        acc_l, acc_r = None, None
        while l <= r:
            if l & 1:
                acc_l = self._merge(acc_l, self.tree[l])
                l += 1
            if not (r & 1):
                acc_r = self._merge(self.tree[r], acc_r)
                r -= 1
            l >>= 1
            r >>= 1
        return self._merge(acc_l, acc_r)


class RAMStreamingVirtualLayer:
    def __init__(
        self,
        pc_hdr: int,
        ptr_reg: int,
        val_reg: int,
        limit_reg: int,
        block_cycles: int,
        fibers: list[dict],
        n_workers: int = 64,
    ):
        self.pc_hdr, self.ptr_reg, self.val_reg, self.limit_reg = pc_hdr, ptr_reg, val_reg, limit_reg
        self.block_cycles, self.fibers, self.n_workers = block_cycles, fibers, n_workers
        self.aligned_cache: dict[int, dict] = {}

    def _reduce_slice(self, fiber: dict, vals: list[int]) -> MonoidEl | None:
        if not vals:
            return None
        phi = fiber["phi"]
        acc = phi[vals[0]]
        for v in vals[1:]:
            acc = MonoidEl.compose(phi[v], acc)
        return acc

    def execute_to_penultimate(self, vm: ChronoVMv2) -> dict | None:
        start_a, end_a = vm.regs[self.ptr_reg], vm.regs[self.limit_reg]
        target_end = end_a - 1
        N_warp = target_end - start_a
        # Fail-closed bounds & alphabet guard: refuse wrap-around RAM access (`end_a > len(ram)`)
        # or out-of-alphabet RAM values rather than truncating or raising KeyError.
        if N_warp < 2 or start_a < 0 or end_a > len(vm.ram):
            return None

        if end_a not in self.aligned_cache:
            ram_domain = set(vm.ram[0:end_a])
            if any(any(v not in f["phi"] for v in ram_domain) for f in self.fibers):
                return None
            cs = max(1, (end_a + self.n_workers - 1) // self.n_workers)
            n_chunks = (end_a + cs - 1) // cs
            chunks = [vm.ram[p * cs : min(end_a, (p + 1) * cs)] for p in range(n_chunks)]
            trees = [AlignedMonoidSegmentTree([self._reduce_slice(f, ch) for ch in chunks]) for f in self.fibers]
            self.aligned_cache[end_a] = {
                "cs": cs,
                "n_chunks": n_chunks,
                "trees": trees,
                "dirty_cursor": len(vm.dirty_ram_writes),
            }
            mode = f"FULL_ECPU_SCAN(P={n_chunks}, cs={cs})"
        else:
            entry = self.aligned_cache[end_a]
            cs, trees = entry["cs"], entry["trees"]
            new_writes = vm.dirty_ram_writes[entry["dirty_cursor"] :]
            dirty_chunks = sorted({addr // cs for addr in new_writes if 0 <= addr < end_a})
            # Fail-closed alphabet validation BEFORE updating leaves or advancing dirty_cursor:
            # validate both the requested execution slice AND every dirty chunk that will be reduced.
            domain_to_check = set(vm.ram[start_a:target_end])
            for p_idx in dirty_chunks:
                domain_to_check.update(vm.ram[p_idx * cs : min(end_a, (p_idx + 1) * cs)])
            if any(any(v not in f["phi"] for v in domain_to_check) for f in self.fibers):
                return None
            merges = 0
            for p_idx in dirty_chunks:
                ch = vm.ram[p_idx * cs : min(end_a, (p_idx + 1) * cs)]
                for f, tree in zip(self.fibers, trees):
                    merges += tree.update_leaf(p_idx, self._reduce_slice(f, ch))
            entry["dirty_cursor"] = len(vm.dirty_ram_writes)
            mode = (
                f"INCREMENTAL_SEGTREE(dirty_chunks={len(dirty_chunks)}, "
                f"merges_per_fiber={merges // max(1, len(self.fibers))})"
            )

        entry = self.aligned_cache[end_a]
        cs, trees = entry["cs"], entry["trees"]
        first_c = (start_a + cs - 1) // cs
        last_c = target_end // cs
        out_regs = list(vm.regs)
        for f, tree in zip(self.fibers, trees):
            if first_c >= last_c:
                total_m = self._reduce_slice(f, vm.ram[start_a:target_end])
            else:
                m_head = self._reduce_slice(f, vm.ram[start_a : first_c * cs])
                m_mid = tree.range_query(first_c, last_c)
                m_tail = self._reduce_slice(f, vm.ram[last_c * cs : target_end])
                total_m = AlignedMonoidSegmentTree._merge(
                    AlignedMonoidSegmentTree._merge(m_head, m_mid), m_tail
                )
            if total_m is not None:
                for ch, val in zip(f["comp"], total_m.apply([int(vm.regs[i]) for i in f["comp"]])):
                    out_regs[ch] = val
        out_regs[self.ptr_reg] = target_end
        vm.regs = out_regs
        vm.cycles += N_warp * self.block_cycles
        return {"N_warped": N_warp, "cycles_warped": N_warp * self.block_cycles, "mode": mode}


# ==============================================================================
# 4. UNIFIED 3-TIER SELF-RENORMALIZING VM (`ChronoRosettaV2`)
# ==============================================================================


class ChronoRosettaV2:
    def __init__(self, vm: ChronoVMv2, warmup_iters: int = 6):
        self.vm = vm
        self.warmup_iters = warmup_iters
        self.compiled_loops: dict[int, dict | None] = {}
        self.warp_log: list[dict] = []
        self.total_cycles_warped = 0

    def _compile_ram_streaming_loop(
        self, pc_hdr: int, b_ins: list[tuple[int, tuple]], b_brs: list[tuple]
    ) -> RAMStreamingVirtualLayer | None:
        ops = [ins[0] for _, ins in b_ins]
        if "STORE" in ops or "MUL" in ops or ops.count("LOAD") != 1 or len(b_brs) != 1:
            return None
        _, ins_b, warm_taken, _ = b_brs[0]
        if ins_b[0] != "BLT" or not warm_taken or int(ins_b[3]) != pc_hdr:
            return None
        ptr_reg, lim_reg = ins_b[1], ins_b[2]
        load_ins = next(ins for _, ins in b_ins if ins[0] == "LOAD")
        val_reg, load_ptr = load_ins[1], load_ins[2]
        if load_ptr != ptr_reg:
            return None

        arith = [ins for _, ins in b_ins if ins[0] not in ("LOAD", "BLT", "BLTI", "BNE", "BEQI", "JMP")]

        def step_sym(regs_in: list[int], sym_val: int) -> list[int]:
            r = list(regs_in)
            r[val_reg] = sym_val
            tmp = ChronoVMv2(arith + [("HALT",)], init_regs=r)
            for _ in range(len(arith)):
                tmp.step_instr()
            return list(tmp.regs)

        rng = np.random.default_rng(73)
        for _ in range(5):
            r_t = [int(x) for x in rng.integers(0, 16, size=8)]
            r_n = step_sym(r_t, int(rng.integers(0, 16)))
            if r_n[ptr_reg] != r_t[ptr_reg] + 1 or r_n[lim_reg] != r_t[lim_reg]:
                return None

        ctrl = {ptr_reg, lim_reg, val_reg}
        state_chs = [c for c in range(8) if c not in ctrl]
        alphabet = list(range(16))
        probes = [[int(x) for x in rng.integers(0, 64, size=8)] for _ in range(18)]
        edges: set[tuple[int, int]] = set()
        modified: set[int] = set()
        for s in probes[:8]:
            for sym in alphabet[:6]:
                base = step_sym(s, sym)
                for c in state_chs:
                    if base[c] != s[c]:
                        modified.add(c)
                for j in state_chs:
                    for s2 in probes[:4]:
                        if s2[j] != s[j]:
                            sp_s = list(s)
                            sp_s[j] = s2[j]
                            out = step_sym(sp_s, sym)
                            for i in state_chs:
                                if out[i] != base[i]:
                                    edges.add((j, i))

        active_nodes = set(modified)
        changed = True
        while changed:
            changed = False
            for u, v in edges:
                if v in active_nodes and u not in active_nodes:
                    active_nodes.add(u)
                    changed = True
        active_edges = [(u, v) for (u, v) in edges if u in active_nodes and v in active_nodes]

        fibers = []
        for comp in find_weak_components(sorted(active_nodes), sorted(active_edges)):
            d, lifted = len(comp), None
            # 1. FSM Monoid
            if d == 1:
                c0, q_set, fr, tmpl = comp[0], {0}, [0], list(probes[0])
                while fr and len(q_set) <= 32:
                    q = fr.pop()
                    for sym in alphabet:
                        st = list(tmpl)
                        st[c0] = q
                        nq = step_sym(st, sym)[c0]
                        if nq not in q_set:
                            q_set.add(nq)
                            fr.append(nq)
                if len(q_set) <= 32 and sorted(q_set) == list(range(len(q_set))):
                    Q, phi, ok = len(q_set), {}, True
                    for sym in alphabet:
                        fm = []
                        for q in range(Q):
                            s1, s2 = list(tmpl), list(probes[1])
                            s1[c0] = s2[c0] = q
                            nq = step_sym(s1, sym)[c0]
                            if step_sym(s2, sym)[c0] != nq:
                                ok = False
                                break
                            fm.append(nq)
                        if not ok:
                            break
                        phi[sym] = MonoidEl("FSM", tuple(fm))
                    if ok:
                        lifted = {"comp": comp, "kind": "FSM", "Q": Q, "phi": phi}

            # 2. Tropical (max, +) Monoid via Two-Scale Impulse Probing
            if lifted is None:
                base_s = list(probes[0])
                for c in comp:
                    base_s[c] = 0
                M1, M2 = 100_000, 200_000
                extra = []
                for _ in range(12):
                    st = list(base_s)
                    for c in comp:
                        st[c] = int(rng.integers(-50, 50))
                    extra.append(st)
                phi_t, ok_t = {}, True
                for sym in alphabet:
                    A_s = np.full((d, d), NEG_INF, dtype=object)
                    for j in range(d):
                        s1, s2 = list(base_s), list(base_s)
                        s1[comp[j]], s2[comp[j]] = M1, M2
                        y1 = [step_sym(s1, sym)[c] for c in comp]
                        y2 = [step_sym(s2, sym)[c] for c in comp]
                        for i in range(d):
                            diff = y2[i] - y1[i]
                            if diff == M2 - M1:
                                A_s[i, j] = y2[i] - M2
                            elif diff != 0:
                                ok_t = False
                                break
                        if not ok_t:
                            break
                    if not ok_t or any(
                        [int(v) for v in trop_matvec(A_s, np.array([st[c] for c in comp], dtype=object))]
                        != [step_sym(st, sym)[c] for c in comp]
                        for st in extra
                    ):
                        ok_t = False
                        break
                    phi_t[sym] = MonoidEl("TROP", A_s)
                if ok_t:
                    lifted = {"comp": comp, "kind": "TROP", "dim": d, "phi": phi_t}

            # 3. Modular Affine Monoid over Z_65536 via 2-adic Local-PIR
            if lifted is None:
                X_m = np.array([[int(rng.integers(0, 65536)) for _ in comp] for _ in range(20)], dtype=np.int64)
                phi_a, ok_a = {}, True
                for sym in alphabet:
                    Y_rows = []
                    for row in X_m:
                        st = list(probes[0])
                        for ci, val in zip(comp, row):
                            st[ci] = int(val)
                        Y_rows.append([step_sym(st, sym)[ci] for ci in comp])
                    Y_m = np.array(Y_rows, dtype=np.int64)
                    if np.any(Y_m < 0) or np.any(Y_m >= 65536):
                        ok_a = False
                        break
                    ok_s, Ms, cs, _ = z2k_fit_affine_exact(X_m, Y_m, bits=16)
                    if not ok_s:
                        ok_a = False
                        break
                    phi_a[sym] = MonoidEl("AFF_MOD", (Ms, cs, 65536))
                if ok_a:
                    lifted = {"comp": comp, "kind": "AFF_MOD(Z_65536)", "dim": d, "phi": phi_a}

            if lifted is None:
                return None
            fibers.append(lifted)
        return RAMStreamingVirtualLayer(pc_hdr, ptr_reg, val_reg, lim_reg, len(b_ins), fibers, n_workers=64)

    def _compile_loop(
        self, pc_hdr: int, b_ins: list[tuple[int, tuple]], b_brs: list[tuple], regs_sample: list[int]
    ) -> dict | None:
        ops = [ins[0] for _, ins in b_ins]
        if "STORE" in ops or "HALT" in ops:
            return None
        if "LOAD" in ops:
            ram_vl = self._compile_ram_streaming_loop(pc_hdr, b_ins, b_brs)
            return {"kind": "RAM_STREAM", "vl": ram_vl} if ram_vl is not None else None

        arith = [ins for _, ins in b_ins if ins[0] not in ("BLT", "BLTI", "BNE", "BEQI", "JMP")]
        if "MUL" in ops or "MULI" in ops:
            ok_p, max_deg, _ = analyze_acyclic_mul_polynomiality(arith)
            if not ok_p:
                return None
            return {
                "kind": "ACYCLIC_POLY",
                "pc_hdr": pc_hdr,
                "arith": arith,
                "block_cycles": len(b_ins),
                "b_ins": b_ins,
                "b_brs": b_brs,
                "max_deg": max_deg,
            }

        def body_step(regs_in: list[int]) -> list[int]:
            tmp = ChronoVMv2(arith + [("HALT",)], init_regs=list(regs_in))
            for _ in range(len(arith)):
                tmp.step_instr()
            return list(tmp.regs)

        rng = np.random.default_rng(73)
        samples = [list(regs_sample)] + [[int(x) for x in rng.integers(0, 120, size=8)] for _ in range(14)]
        edges: set[tuple[int, int]] = set()
        modified: set[int] = set()
        for s in samples:
            base = body_step(s)
            for i in range(8):
                if base[i] != s[i]:
                    modified.add(i)
            for j in range(8):
                for delta in (1, 2, 7, 16):
                    sp_s = list(s)
                    sp_s[j] += delta
                    out = body_step(sp_s)
                    for i in range(8):
                        if out[i] != base[i]:
                            edges.add((j, i))
        X_obs, Y_obs = [], []
        for _ in range(28):
            s = [int(x) for x in rng.integers(0, 120, size=8)]
            for _ in range(3):
                sn = body_step(s)
                X_obs.append(s)
                Y_obs.append(sn)
                s = sn

        fibers = []
        for comp in find_weak_components(range(8), sorted(edges)):
            if all(c not in modified for c in comp):
                fibers.append({"algebra": "CONST", "comp": comp})
                continue
            X_c = np.array([[row[i] for i in comp] for row in X_obs], dtype=object)
            Y_c = np.array([[row[i] for i in comp] for row in Y_obs], dtype=object)
            lifted = None
            ok_z, Mz, cz, _, _ = exact_z_fit_affine(X_c, Y_c)
            if ok_z and check_spectral_bit_bound(Mz, 10**12)[0]:
                lifted = {
                    "algebra": "Z_AFFINE",
                    "comp": comp,
                    "M": Mz,
                    "c": cz,
                    "invariants": exact_z_nullspace(Y_c - X_c),
                }
            if lifted is None and all(
                0 <= int(Y_c[t, j]) <= 255 for t in range(len(Y_c)) for j in range(len(comp))
            ):
                Xb = np.array([[int(rng.integers(0, 256)) for _ in range(8)] for _ in range(35)], dtype=np.int64)
                Yb = np.array([[body_step(row.tolist())[i] for i in comp] for row in Xb], dtype=np.int64)
                Xbc = Xb[:, comp]
                ok_m, Mm, cm, _ = z2k_fit_affine_exact(Xbc, Yb, bits=8)
                if ok_m:
                    lifted = {"algebra": "Z_256_AFFINE", "comp": comp, "M": Mm, "c": cm}
                else:
                    Bx, By = unpack_channels_to_bits(Xbc, 8), unpack_channels_to_bits(Yb, 8)
                    ok_g, Mg, cg, _, _ = gf2_fit_affine(Bx, By)
                    if ok_g:
                        lifted = {
                            "algebra": "GF2_BITWISE_AFFINE",
                            "comp": comp,
                            "M": Mg,
                            "c": cg,
                            "invariants": gf2_nullspace(By ^ Bx),
                        }
            if lifted is None:
                return None
            fibers.append(lifted)
        return {
            "kind": "POLY_ALGEBRA",
            "pc_hdr": pc_hdr,
            "fibers": fibers,
            "block_cycles": len(b_ins),
            "b_ins": b_ins,
            "b_brs": b_brs,
        }

    def _eval_poly_algebra(self, spec: dict, regs0: list[int], k: int) -> list[int]:
        out = list(regs0)
        for f in spec["fibers"]:
            alg, comp = f["algebra"], f["comp"]
            x0 = [int(regs0[i]) for i in comp]
            if alg == "CONST":
                vals = x0
            elif alg == "Z_AFFINE":
                Mp, cp = exact_affine_pow(f["M"], f["c"], k, mod=None)
                vals = [
                    int(cp[i]) + sum(int(Mp[i, j]) * x0[j] for j in range(len(comp))) for i in range(len(comp))
                ]
            elif alg == "Z_256_AFFINE":
                Mp, cp = exact_affine_pow(f["M"], f["c"], k, mod=256)
                vals = [
                    (int(cp[i]) + sum(int(Mp[i, j]) * x0[j] for j in range(len(comp)))) % 256
                    for i in range(len(comp))
                ]
            elif alg == "GF2_BITWISE_AFFINE":
                b0 = unpack_channels_to_bits(np.array([x0], dtype=np.int64), 8)[0]
                Mp, cp = gf2_affine_pow(f["M"], f["c"], k)
                vals = pack_bits_to_channels(((Mp @ b0) ^ cp) & 1, len(comp), 8)
            else:
                raise ValueError(alg)
            for ch, v in zip(comp, vals):
                out[ch] = v
        return out

    def _solve_horizon(self, eval_regs_fn, spec: dict) -> int | None:
        b_ins = spec["b_ins"]
        b_brs = spec["b_brs"]
        kind = spec["kind"]
        reg_to_fiber = (
            {ch: f for f in spec["fibers"] for ch in f["comp"]}
            if kind == "POLY_ALGEBRA"
            else {}
        )
        horizons: list[int] = []
        for pc_b, ins_b, warm_taken, step_pos in b_brs:
            op = ins_b[0]
            if op not in ("BLT", "BLTI", "BEQI"):
                return None

            # Backward dependency cone of branch operands through prefix b_ins[:step_pos].
            live: set[int] = {ins_b[1]} if op in ("BLTI", "BEQI") else {ins_b[1], ins_b[2]}
            allowed_prefix_ops = (
                {"MOV", "MOVI", "ADD", "SUB", "ADDI"}
                if kind == "POLY_ALGEBRA"
                else {"MOV", "MOVI", "ADD", "SUB", "ADDI", "MUL", "MULI"}
            )
            for _, p_ins in reversed(b_ins[:step_pos]):
                p_op = p_ins[0]
                if p_op in ("BLT", "BLTI", "BNE", "BEQI", "JMP", "HALT"):
                    continue
                rd = p_ins[1]
                if rd in live:
                    if p_op not in allowed_prefix_ops:
                        return None
                    live.remove(rd)
                    if p_op in ("MOV", "ADDI", "MULI"):
                        live.add(p_ins[2])
                    elif p_op in ("ADD", "SUB", "MUL"):
                        live.add(p_ins[2])
                        live.add(p_ins[3])

            # Certify algebraic horizon order so collinearity on 0..check_max proves global affinity.
            if kind == "POLY_ALGEBRA":
                z_fibers_used: dict[int, int] = {}
                for r_dep in live:
                    f = reg_to_fiber.get(r_dep)
                    if f is None or f["algebra"] not in ("CONST", "Z_AFFINE"):
                        # Refuse modular Z_256_AFFINE / GF2_BITWISE_AFFINE wrap-around registers!
                        return None
                    if f["algebra"] == "Z_AFFINE":
                        z_fibers_used[id(f)] = len(f["comp"])
                # Cayley-Hamilton bound: homogeneous block size <= sum(dim) + 1; +2 covers affine test
                check_max = max(2, sum(z_fibers_used.values()) + 2)
            elif kind == "ACYCLIC_POLY":
                reg_deg = {r: int(spec["max_deg"]) for r in range(8)}
                for _, p_ins in b_ins[:step_pos]:
                    p_op = p_ins[0]
                    if p_op == "MOVI":
                        reg_deg[p_ins[1]] = 0
                    elif p_op in ("MOV", "ADDI", "MULI"):
                        reg_deg[p_ins[1]] = reg_deg[p_ins[2]]
                    elif p_op in ("ADD", "SUB"):
                        reg_deg[p_ins[1]] = max(reg_deg[p_ins[2]], reg_deg[p_ins[3]])
                    elif p_op == "MUL":
                        reg_deg[p_ins[1]] = reg_deg[p_ins[2]] + reg_deg[p_ins[3]]
                d_deg = (
                    reg_deg[ins_b[1]]
                    if op in ("BLTI", "BEQI")
                    else max(reg_deg[ins_b[1]], reg_deg[ins_b[2]])
                )
                if d_deg > 16:
                    return None
                # Fundamental Theorem of Algebra: degree <= d_deg polynomial is affine iff collinear on 0..d_deg
                check_max = max(2, d_deg)
            else:
                return None

            def eval_diff(
                k: int,
                *,
                _pc_b: int = pc_b,
                _step_pos: int = step_pos,
                _ins_b: tuple = ins_b,
                _op: str = op,
            ) -> int | None:
                tmp = ChronoVMv2(self.vm.prog, init_regs=eval_regs_fn(k))
                tmp.pc = b_ins[0][0]
                for _ in range(_step_pos):
                    tmp.step_instr()
                if tmp.pc != _pc_b:
                    return None
                return int(tmp.regs[_ins_b[1]]) - (
                    int(_ins_b[2]) if _op in ("BLTI", "BEQI") else int(tmp.regs[_ins_b[2]])
                )

            diffs: list[int] = []
            for k_probe in range(check_max + 1):
                dk = eval_diff(k_probe)
                if dk is None:
                    return None
                diffs.append(dk)

            d0 = diffs[0]
            slope = diffs[1] - d0
            if not all(diffs[k] == d0 + k * slope for k in range(2, check_max + 1)):
                return None

            if op in ("BLT", "BLTI") and warm_taken and slope > 0:
                horizons.append(max(0, (-d0 + slope - 1) // slope))
            elif op == "BEQI" and not warm_taken:
                if d0 == 0:
                    horizons.append(0)
                elif slope != 0 and (-d0) % slope == 0 and (-d0) // slope >= 0:
                    horizons.append((-d0) // slope)
                # Else: proven globally affine and never 0 for any k >= 0; does not cap finite horizons
            else:
                return None
        return min(horizons) if horizons else None

    def _outer_body_is_clean_rg(self, pc_outer: int, pc_back: int) -> bool:
        inner_pcs: set[int] = set()
        inner_read_regs: set[int] = set()
        for ipc, sp in self.compiled_loops.items():
            if sp is not None and pc_outer < ipc < pc_back and sp["kind"] in ("POLY_ALGEBRA", "ACYCLIC_POLY"):
                if sp["kind"] == "POLY_ALGEBRA" and any(
                    f["algebra"] not in ("CONST", "Z_AFFINE", "GF2_BITWISE_AFFINE") for f in sp["fibers"]
                ):
                    return False
                for p, ins in sp["b_ins"]:
                    inner_pcs.add(p)
                    op = ins[0]
                    if op in ("MOV", "ADDI", "MULI", "MAXI", "XORI", "ANDI", "MOD256", "MOD65536", "ROL4_PAIR"):
                        inner_read_regs.add(ins[2])
                    elif op in ("ADD", "SUB", "MUL", "MAX", "XOR", "FSM12"):
                        inner_read_regs.add(ins[2])
                        inner_read_regs.add(ins[3])
                    elif op in ("BLT", "BNE"):
                        inner_read_regs.add(ins[1])
                        inner_read_regs.add(ins[2])
                    elif op in ("BLTI", "BEQI"):
                        inner_read_regs.add(ins[1])
        if not inner_pcs:
            return False

        # Strict polynomial-safe whitelist for outer instructions (rejects MOD256/MOD65536/MAX/MAXI/ANDI/XOR/FSM12/MULI!)
        outer_poly_ins: list[tuple] = []
        rol_regs: set[int] = set()
        poly_reads: set[int] = set()
        for pc in range(pc_outer, pc_back):
            if pc in inner_pcs:
                continue
            ins = self.vm.prog[pc]
            op = ins[0]
            if op == "ROL4_PAIR":
                if ins[1] != ins[2]:
                    return False
                rol_regs.add(ins[1])
            elif op in ("MOV", "MOVI", "ADD", "SUB", "ADDI"):
                outer_poly_ins.append(ins)
                if op in ("MOV", "ADDI"):
                    poly_reads.add(ins[2])
                elif op in ("ADD", "SUB"):
                    poly_reads.add(ins[2])
                    poly_reads.add(ins[3])
            else:
                return False
        # Periodic ROL4_PAIR registers must stay decoupled from polynomial registers
        if rol_regs & (poly_reads | inner_read_regs):
            return False
        if outer_poly_ins:
            ok_poly, _, _ = analyze_acyclic_mul_polynomiality(outer_poly_ins)
            if not ok_poly:
                return False
        return True

    def run_accelerated(self, max_micro_steps: int = 2_000_000) -> dict:
        t0 = time.perf_counter()
        hdr_hits: dict[int, int] = {}
        outer_hist: dict[int, list[tuple[list[int], int]]] = defaultdict(list)
        outer_meta: dict[int, tuple[int, tuple]] = {}
        trace_pcs: list[int] = []
        trace_ins: list[tuple[int, tuple]] = []
        trace_brs: list[tuple] = []
        micro_steps = 0

        while not self.vm.halted and micro_steps < max_micro_steps:
            pc_now = self.vm.pc

            # Tier 1 / 2 / 3 Inner Loop Dispatch
            if pc_now in self.compiled_loops and self.compiled_loops[pc_now] is not None:
                spec = self.compiled_loops[pc_now]
                assert spec is not None
                kind = spec["kind"]
                if kind == "RAM_STREAM":
                    res = spec["vl"].execute_to_penultimate(self.vm)
                    if res is not None:
                        self.total_cycles_warped += res["cycles_warped"]
                        self.warp_log.append({"pc_hdr": pc_now, "tier": "RAM_ECPU_MONOID", **res})
                        trace_pcs.clear()
                        trace_ins.clear()
                        trace_brs.clear()
                        self.vm.step_instr()
                        micro_steps += 1
                        continue
                elif kind == "POLY_ALGEBRA":
                    k_flip = self._solve_horizon(
                        lambda k, _spec=spec: self._eval_poly_algebra(_spec, self.vm.regs, k),
                        spec,
                    )
                    if k_flip is not None and k_flip >= 2:
                        self.vm.regs = self._eval_poly_algebra(spec, self.vm.regs, k_flip)
                        self.vm.cycles += k_flip * spec["block_cycles"]
                        self.total_cycles_warped += k_flip * spec["block_cycles"]
                        self.warp_log.append({"pc_hdr": pc_now, "tier": "POLY_ALGEBRA", "k_warped": k_flip})
                        trace_pcs.clear()
                        trace_ins.clear()
                        trace_brs.clear()
                        self.vm.step_instr()
                        micro_steps += 1
                        continue
                elif kind == "ACYCLIC_POLY":
                    deg, arith = spec["max_deg"], spec["arith"]
                    seq, cur_r = [list(self.vm.regs)], list(self.vm.regs)
                    for _ in range(deg + 2):
                        tmp = ChronoVMv2(arith + [("HALT",)], init_regs=cur_r)
                        for _ in range(len(arith)):
                            tmp.step_instr()
                        cur_r = list(tmp.regs)
                        seq.append(cur_r)
                    ng = [newton_gregory_coeffs([seq[t][r] for t in range(deg + 3)]) for r in range(8)]
                    if not all(ng[r][deg + 1] == 0 and ng[r][deg + 2] == 0 for r in range(8)):
                        self.compiled_loops[pc_now] = None
                    else:
                        def eval_ng(k: int, _ng: list[list[int]] = ng, _deg: int = deg) -> list[int]:
                            return [eval_newton_gregory(_ng[r][: _deg + 1], k) for r in range(8)]
                        k_flip = self._solve_horizon(eval_ng, spec)
                        if k_flip is not None and k_flip >= 2:
                            self.vm.regs = eval_ng(k_flip)
                            self.vm.cycles += k_flip * spec["block_cycles"]
                            self.total_cycles_warped += k_flip * spec["block_cycles"]
                            self.warp_log.append(
                                {"pc_hdr": pc_now, "tier": f"ACYCLIC_MUL_POLY(deg={deg})", "k_warped": k_flip}
                            )
                            trace_pcs.clear()
                            trace_ins.clear()
                            trace_brs.clear()
                            self.vm.step_instr()
                            micro_steps += 1
                            continue

            # Recursive Scale-2 RG Outer Loop Dispatch (Statically Certified!)
            if pc_now in outer_meta and len(outer_hist[pc_now]) >= 7:
                pc_back, ins_ob = outer_meta[pc_now]
                if self._outer_body_is_clean_rg(pc_now, pc_back) and ins_ob[0] == "BLT":
                    hist = outer_hist[pc_now][-7:]
                    regs_seq, cyc_seq = [h[0] for h in hist], [h[1] for h in hist]
                    cyc_ng = newton_gregory_coeffs(cyc_seq)
                    if cyc_ng[5] == 0 and cyc_ng[6] == 0:
                        models: list[tuple[str, object]] = []
                        ok_all = True
                        for r_i in range(8):
                            rs = [row[r_i] for row in regs_seq]
                            ng = newton_gregory_coeffs(rs)
                            if ng[5] == 0 and ng[6] == 0:
                                models.append(("POLY", ng[:5]))
                            else:
                                per = next(
                                    (p for p in range(1, 5) if all(rs[t] == rs[t + p] for t in range(len(rs) - p))),
                                    None,
                                )
                                if per is not None:
                                    models.append(("PERIODIC", (per, rs[:per])))
                                else:
                                    ok_all = False
                                    break
                        ra, rb = ins_ob[1], ins_ob[2]
                        if ok_all and models[ra][0] == "POLY" and models[rb][0] == "POLY":
                            ca, cb = models[ra][1], models[rb][1]
                            if ca[1] > 0 and all(x == 0 for x in ca[2:]) and all(x == 0 for x in cb[1:]):
                                rem = (regs_seq[6][rb] - regs_seq[6][ra]) // ca[1] - 1
                                if rem >= 2:
                                    kt = 6 + rem
                                    self.vm.regs = [
                                        eval_newton_gregory(d, kt) if k == "POLY" else d[1][kt % d[0]]
                                        for k, d in models
                                    ]
                                    new_cyc = eval_newton_gregory(cyc_ng[:5], kt)
                                    dc = new_cyc - self.vm.cycles
                                    self.vm.cycles = new_cyc
                                    self.total_cycles_warped += dc
                                    deg_max = max(
                                        max((d for d, v in enumerate(m[1]) if v != 0), default=0)
                                        for m in models
                                        if m[0] == "POLY"
                                    )
                                    self.warp_log.append(
                                        {
                                            "pc_hdr": pc_now,
                                            "tier": f"RECURSIVE_RG_SCALE2(deg={deg_max})",
                                            "outer_iters_warped": rem,
                                            "cycles_warped": dc,
                                        }
                                    )
                                    outer_hist[pc_now].clear()
                                    trace_pcs.clear()
                                    trace_ins.clear()
                                    trace_brs.clear()
                                    self.vm.step_instr()
                                    micro_steps += 1
                                    continue

            pc0, ins0, tak0 = self.vm.step_instr()
            micro_steps += 1
            trace_pcs.append(pc0)
            trace_ins.append((pc0, ins0))
            if tak0 is not None and ins0[0] != "JMP":
                trace_brs.append((pc0, ins0, tak0, len(trace_pcs) - 1))

            if tak0 and self.vm.pc < pc0:
                pc_hdr = self.vm.pc
                enclosed = any(pc_hdr < ipc < pc0 for ipc, sp in self.compiled_loops.items() if sp is not None)
                if enclosed:
                    outer_hist[pc_hdr].append((list(self.vm.regs), self.vm.cycles))
                    outer_meta[pc_hdr] = (pc0, ins0)
                elif pc_hdr not in self.compiled_loops:
                    hdr_hits[pc_hdr] = hdr_hits.get(pc_hdr, 0) + 1
                    if hdr_hits[pc_hdr] >= self.warmup_iters and pc_hdr in trace_pcs:
                        idx_s = len(trace_pcs) - 1 - trace_pcs[::-1].index(pc_hdr)
                        b_ins = trace_ins[idx_s:]
                        b_brs = [(p, i, tk, pos - idx_s) for (p, i, tk, pos) in trace_brs if pos >= idx_s]
                        self.compiled_loops[pc_hdr] = self._compile_loop(
                            pc_hdr, b_ins, b_brs, list(self.vm.regs)
                        )
                        trace_pcs.clear()
                        trace_ins.clear()
                        trace_brs.clear()
                else:
                    trace_pcs.clear()
                    trace_ins.clear()
                    trace_brs.clear()

        return {
            "regs": list(self.vm.regs),
            "total_cycles": self.vm.cycles,
            "micro_steps": micro_steps,
            "cycles_warped": self.total_cycles_warped,
            "halted": self.vm.halted,
            "ms": (time.perf_counter() - t0) * 1000,
            "warp_log": self.warp_log,
        }
