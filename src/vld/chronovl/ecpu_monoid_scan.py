"""ChronoVL Pillar 4: Autonomous E-CPU Associative Monoid Lifting, Parallel Prefix-Scan
& O(log P) Live-Edit Segment Tree (FSM, Aff(Z_{2^k}), and Tropical DP via Two-Scale Impulse Probing).
"""
from __future__ import annotations

import numpy as np

from .poly_algebra import (
    NEG_INF,
    find_weak_components,
    monoid_compose,
    trop_matmul,
    trop_matvec,
    z2k_fit_affine_exact,
)


class MonoidElement:
    def __init__(self, kind: str, data):
        self.kind, self.data = kind, data

    @staticmethod
    def compose(right: "MonoidElement", left: "MonoidElement") -> "MonoidElement":
        k = right.kind
        if k == "FSM":
            return MonoidElement("FSM", monoid_compose(right.data, left.data))
        if k == "AFF_MOD":
            (Mr, cr, mod), (Ml, cl, _) = right.data, left.data
            return MonoidElement("AFF_MOD", ((Mr @ Ml) % mod, (Mr @ cl + cr) % mod, mod))
        if k == "TROP":
            return MonoidElement("TROP", trop_matmul(right.data, left.data))
        raise ValueError(k)

    def apply(self, x: list[int]) -> list[int]:
        if self.kind == "FSM":
            return [self.data[x[0]]]
        if self.kind == "AFF_MOD":
            M, c, mod = self.data
            return [int(v) for v in ((M @ (np.array(x, dtype=np.int64) % mod) + c) % mod)]
        if self.kind == "TROP":
            return [int(v) for v in trop_matvec(self.data, np.array(x, dtype=object))]
        raise ValueError(self.kind)


class MonoidSegmentTree:
    def __init__(self, leaves: list[MonoidElement]):
        self.P, self.size = len(leaves), 1
        while self.size < self.P:
            self.size <<= 1
        self.tree: list[MonoidElement | None] = [None] * (2 * self.size)
        for i, m in enumerate(leaves):
            self.tree[self.size + i] = m
        for i in range(self.size - 1, 0, -1):
            self.tree[i] = self._merge(self.tree[2 * i], self.tree[2 * i + 1])

    @staticmethod
    def _merge(l: MonoidElement | None, r: MonoidElement | None) -> MonoidElement | None:
        return r if l is None else (l if r is None else MonoidElement.compose(r, l))

    def total_transfer(self) -> MonoidElement:
        assert self.tree[1] is not None
        return self.tree[1]

    def update_leaf(self, idx: int, m: MonoidElement) -> int:
        pos, merges = self.size + idx, 0
        self.tree[pos] = m
        pos >>= 1
        while pos >= 1:
            self.tree[pos] = self._merge(self.tree[2 * pos], self.tree[2 * pos + 1])
            pos >>= 1
            merges += 1
        return merges

    def prefix_transfer(self, chunk_idx: int) -> MonoidElement | None:
        if chunk_idx <= 0:
            return None
        l, r, acc_l, acc_r = self.size, self.size + chunk_idx - 1, None, None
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


class ECPUMonoidCompiler:
    def __init__(self, stream_machine):
        self.machine = stream_machine
        self.D = stream_machine.D
        self.alphabet = list(stream_machine.alphabet)
        self.fibers: list[dict] = []

    def discover_and_compile(self, n_probes: int = 12, seed: int = 73) -> list[dict]:
        rng = np.random.default_rng(seed)
        samples = [self.machine.sample_state(rng) for _ in range(n_probes)]
        edges: set[tuple[int, int]] = set()
        for s in samples[:8]:
            for sym in self.alphabet[: min(8, len(self.alphabet))]:
                base = self.machine.step(s, sym)
                for j in range(self.D):
                    for s2 in samples[:5]:
                        if s2[j] != s[j]:
                            sp_s = list(s)
                            sp_s[j] = s2[j]
                            out = self.machine.step(sp_s, sym)
                            edges.update((j, i) for i in range(self.D) if out[i] != base[i])
        self.fibers = [self._compile_fiber(c, rng) for c in find_weak_components(range(self.D), sorted(edges))]
        return self.fibers

    def _compile_fiber(self, comp: list[int], rng) -> dict:
        d = len(comp)
        probes = [self.machine.sample_state(rng) for _ in range(25)]
        obs = {tuple(s[i] for i in comp) for s in probes} | {
            tuple(self.machine.step(s, sym)[i] for i in comp) for s in probes for sym in self.alphabet
        }

        # 1. Exact Finite-State Transformation Monoid
        if d == 1 and len(obs) <= 32:
            q_set, tmpl = {v[0] for v in obs}, probes[0]
            fr = list(q_set)
            while fr and len(q_set) <= 64:
                q = fr.pop()
                for sym in self.alphabet:
                    st = list(tmpl)
                    st[comp[0]] = q
                    nq = self.machine.step(st, sym)[comp[0]]
                    if nq not in q_set:
                        q_set.add(nq)
                        fr.append(nq)
            if len(q_set) <= 64 and sorted(q_set) == list(range(len(q_set))):
                Q, phi, ok = len(q_set), {}, True
                for sym in self.alphabet:
                    fmap = []
                    for q in range(Q):
                        s1, s2 = list(tmpl), list(probes[1])
                        s1[comp[0]] = s2[comp[0]] = q
                        nq = self.machine.step(s1, sym)[comp[0]]
                        if self.machine.step(s2, sym)[comp[0]] != nq:
                            ok = False
                            break
                        fmap.append(nq)
                    if not ok:
                        break
                    phi[sym] = MonoidElement("FSM", tuple(fmap))
                if ok:
                    maps = [phi[s].data for s in self.alphabet]
                    return {
                        "comp": comp,
                        "kind": "FSM",
                        "Q": Q,
                        "abelian": all(monoid_compose(a, b) == monoid_compose(b, a) for a in maps for b in maps),
                        "phi": phi,
                    }

        # 2. Exact Tropical (max, +) Monoid via Two-Scale Tropical Impulse Probing
        base_s = list(probes[0])
        for ch in comp:
            base_s[ch] = 0
        M1, M2 = 100_000, 200_000
        extra = []
        for _ in range(15):
            st = list(base_s)
            for ch in comp:
                st[ch] = int(rng.integers(-100, 100))
            extra.append(st)
        all_ver = probes + extra
        phi_t, ok_t = {}, True
        for sym in self.alphabet:
            A_sym = np.full((d, d), NEG_INF, dtype=object)
            for j in range(d):
                s1, s2 = list(base_s), list(base_s)
                s1[comp[j]], s2[comp[j]] = M1, M2
                y1 = [int(self.machine.step(s1, sym)[c]) for c in comp]
                y2 = [int(self.machine.step(s2, sym)[c]) for c in comp]
                for i in range(d):
                    diff = y2[i] - y1[i]
                    if diff == M2 - M1:
                        A_sym[i, j] = y2[i] - M2
                    elif diff != 0:
                        ok_t = False
                        break
                if not ok_t:
                    break
            if not ok_t or any(
                [int(v) for v in trop_matvec(A_sym, np.array([int(st[c]) for c in comp], dtype=object))]
                != [int(self.machine.step(st, sym)[c]) for c in comp]
                for st in all_ver
            ):
                ok_t = False
                break
            phi_t[sym] = MonoidElement("TROP", A_sym)
        if ok_t:
            return {"comp": comp, "kind": "TROP", "dim": d, "phi": phi_t}

        # 3. Exact Modular Affine Monoid over Z_{256} / Z_{65536} via 2-adic Local-PIR
        for bits in (8, 16):
            mod = 1 << bits
            if not all(0 <= int(s[i]) < mod for s in probes for i in comp):
                continue
            X_m = np.array([[int(s[i]) for i in comp] for s in probes], dtype=np.int64)
            phi_a, ok_a = {}, True
            for sym in self.alphabet:
                Y_m = np.array([[int(self.machine.step(s, sym)[i]) for i in comp] for s in probes], dtype=np.int64)
                ok_s, Ms, cs, _ = z2k_fit_affine_exact(X_m, Y_m, bits=bits)
                if not ok_s:
                    ok_a = False
                    break
                phi_a[sym] = MonoidElement("AFF_MOD", (Ms, cs, mod))
            if ok_a:
                return {"comp": comp, "kind": f"AFF_MOD(Z_{mod})", "mod": mod, "dim": d, "phi": phi_a}
        raise RuntimeError(f"Could not lift fiber {comp}")

    def _reduce_chunk(self, fiber: dict, chunk: list[int]) -> MonoidElement:
        phi = fiber["phi"]
        acc = phi[chunk[0]]
        for sym in chunk[1:]:
            acc = MonoidElement.compose(phi[sym], acc)
        return acc

    def parallel_prefix_scan_execute(self, s0: list[int], stream: list[int], n_workers: int = 64) -> dict:
        T = len(stream)
        cs = (T + n_workers - 1) // n_workers
        chunks = [list(stream[p * cs : min(T, (p + 1) * cs)]) for p in range(n_workers) if p * cs < T]
        P = len(chunks)
        trees, b_states = [], [[0] * self.D for _ in range(P + 1)]
        b_states[0] = list(s0)
        for f in self.fibers:
            tree = MonoidSegmentTree([self._reduce_chunk(f, ch) for ch in chunks])
            trees.append(tree)
            x0 = [int(s0[i]) for i in f["comp"]]
            for p in range(1, P + 1):
                pref = tree.prefix_transfer(p)
                for ch_idx, val in zip(f["comp"], pref.apply(x0) if pref else x0):
                    b_states[p][ch_idx] = val
        trace: list[list[int] | None] = [None] * (T + 1)
        trace[0] = list(s0)
        for p, ch in enumerate(chunks):
            cur = list(b_states[p])
            for off, sym in enumerate(ch):
                nxt = [0] * self.D
                for f in self.fibers:
                    for ch_idx, val in zip(f["comp"], f["phi"][sym].apply([cur[i] for i in f["comp"]])):
                        nxt[ch_idx] = val
                cur = nxt
                trace[p * cs + off + 1] = cur
        return {
            "final_state": b_states[P],
            "boundary_states": b_states,
            "full_trace": trace,
            "trees": trees,
            "chunks": chunks,
            "chunk_size": cs,
            "P": P,
        }

    def live_edit_incremental(self, scan_ctx: dict, s0: list[int], edit_pos: int, new_sym: int) -> dict:
        cs = scan_ctx["chunk_size"]
        p_edit, loc = divmod(edit_pos, cs)
        scan_ctx["chunks"][p_edit][loc] = new_sym
        total_merges, final_s = 0, [0] * self.D
        for f, tree in zip(self.fibers, scan_ctx["trees"]):
            total_merges += tree.update_leaf(p_edit, self._reduce_chunk(f, scan_ctx["chunks"][p_edit]))
            for ch_idx, val in zip(f["comp"], tree.total_transfer().apply([int(s0[i]) for i in f["comp"]])):
                final_s[ch_idx] = val
        return {
            "final_state": final_s,
            "edited_chunk": p_edit,
            "chunk_len_recomputed": len(scan_ctx["chunks"][p_edit]),
            "tree_merges_per_fiber": total_merges // len(self.fibers),
        }
