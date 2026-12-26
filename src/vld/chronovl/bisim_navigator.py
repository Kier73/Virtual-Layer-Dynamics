"""ChronoVL Pillar 3: Autonomous Poincare-Section + D(pi)=0 Bisimulation Quotient Tower
& Zero-Backprop Hierarchical A* State-Space Navigator.
"""
from __future__ import annotations

import heapq
from collections import defaultdict, deque

import numpy as np

from .poly_algebra import exact_z_nullspace, gf2_nullspace, unpack_channels_to_bits


class VirtualLayerNavigator:
    def __init__(self, machine, goal_channels: list[int] | None = None):
        self.machine = machine
        self.D = machine.D
        self.n_actions = machine.n_actions
        self.goal_channels = list(goal_channels) if goal_channels is not None else list(range(self.D))
        self.micro_clock_ch: int | None = None
        self.tau = 1
        self.poincare_phase = 0
        self.active_channels: list[int] = list(range(self.D))
        self.noise_channels: list[int] = []
        self.coarse_channels: list[int] = []
        self.gf2_action_invariants = np.zeros((0, 0), dtype=np.uint8)
        self.z_action_invariants: list[list[int]] = []

    def macro_step(self, s_micro: list[int], action: int) -> list[int]:
        cur = list(s_micro)
        for _ in range(self.tau):
            cur = self.machine.step(cur, action)
        return cur

    def discover_virtual_tower(self, n_probes: int = 30, seed: int = 73) -> dict:
        rng = np.random.default_rng(seed)
        samples = [self.machine.sample_state(rng) for _ in range(n_probes)]
        clocks = []
        for ch in range(self.D):
            indep, periods = True, set()
            for s in samples[:10]:
                if len({self.machine.step(s, u)[ch] for u in range(self.n_actions)}) > 1:
                    indep = False
                    break
                cur, seen = list(s), []
                for k in range(1, 32):
                    cur = self.machine.step(cur, int(rng.integers(0, self.n_actions)))
                    seen.append(cur[ch])
                    if cur[ch] == s[ch] and k >= 2:
                        c2 = list(cur)
                        if all(
                            (c2 := self.machine.step(c2, int(rng.integers(0, self.n_actions))))[ch] == seen[j]
                            for j in range(k)
                        ):
                            periods.add(k)
                        break
            if indep and len(periods) == 1 and next(iter(periods)) > 1:
                clocks.append((ch, next(iter(periods))))
        if clocks:
            clocks.sort(key=lambda x: (x[1], x[0]))
            self.micro_clock_ch, self.tau = clocks[0]

        aligned = []
        for s in samples:
            cur = list(s)
            if self.micro_clock_ch is not None:
                for _ in range(self.tau + 1):
                    if cur[self.micro_clock_ch] == self.poincare_phase:
                        break
                    cur = self.machine.step(cur, 0)
            aligned.append(cur)

        edges: set[tuple[int, int]] = set()
        for s in aligned[:15]:
            for u in range(self.n_actions):
                base = self.macro_step(s, u)
                for j in range(self.D):
                    if j == self.micro_clock_ch:
                        continue
                    for s2 in aligned[:6]:
                        if s2[j] != s[j]:
                            sp_s = list(s)
                            sp_s[j] = s2[j]
                            out = self.macro_step(sp_s, u)
                            edges.update((j, i) for i in range(self.D) if out[i] != base[i])

        rev_adj: dict[int, set[int]] = defaultdict(set)
        for u, v in edges:
            rev_adj[v].add(u)
        rel = set(self.goal_channels) - {self.micro_clock_ch}
        st = list(rel)
        while st:
            for par in rev_adj[st.pop()]:
                if par != self.micro_clock_ch and par not in rel:
                    rel.add(par)
                    st.append(par)
        self.active_channels = sorted(rel)
        self.noise_channels = sorted(set(range(self.D)) - rel)

        defect_s1 = 0
        for s in aligned[:12]:
            for u in range(self.n_actions):
                bp = tuple(self.macro_step(s, u)[c] for c in self.active_channels)
                for s2 in aligned[12:17]:
                    sp_s = list(s)
                    for nc in self.noise_channels:
                        if nc != self.micro_clock_ch:
                            sp_s[nc] = s2[nc]
                    if tuple(self.macro_step(sp_s, u)[c] for c in self.active_channels) != bp:
                        defect_s1 += 1

        best_c: list[int] = []
        for ch in self.active_channels:
            cl, stk = {ch}, [ch]
            while stk:
                for par in rev_adj[stk.pop()]:
                    if par in rel and par not in cl:
                        cl.add(par)
                        stk.append(par)
            if 0 < len(cl) < len(self.active_channels) and (not best_c or len(cl) < len(best_c)):
                best_c = sorted(cl)
        self.coarse_channels = best_c

        dz, dg = [], []
        for s in aligned:
            cur = list(s)
            for _ in range(3):
                for u in range(self.n_actions):
                    nxt = self.macro_step(cur, u)
                    xs = [cur[c] for c in self.active_channels]
                    ys = [nxt[c] for c in self.active_channels]
                    dz.append([ys[k] - xs[k] for k in range(len(xs))])
                    dg.append(
                        unpack_channels_to_bits(np.array([xs], dtype=np.int64), 8)[0]
                        ^ unpack_channels_to_bits(np.array([ys], dtype=np.int64), 8)[0]
                    )
                cur = self.macro_step(cur, int(rng.integers(0, self.n_actions)))
        self.z_action_invariants = exact_z_nullspace(np.array(dz, dtype=object))
        all_b = unpack_channels_to_bits(
            np.array([[s[c] for c in self.active_channels] for s in aligned], dtype=np.int64), 8
        )
        vbits = [b for b in range(all_b.shape[1]) if len(set(all_b[:, b].tolist())) > 1]
        invs = []
        if vbits:
            for w in gf2_nullspace(np.array(dg, dtype=np.uint8)[:, vbits]):
                fw = np.zeros(all_b.shape[1], dtype=np.uint8)
                for idx_v, bp in enumerate(vbits):
                    fw[bp] = w[idx_v]
                invs.append(fw)
        self.gf2_action_invariants = (
            np.array(invs, dtype=np.uint8) if invs else np.zeros((0, all_b.shape[1]), dtype=np.uint8)
        )
        return {
            "micro_clock_ch": self.micro_clock_ch,
            "tau": self.tau,
            "active_channels_S1": self.active_channels,
            "noise_channels_quotiented": self.noise_channels,
            "S1_commutation_defect": defect_s1,
            "coarse_channels_S2": self.coarse_channels,
            "z_action_invariants": self.z_action_invariants,
            "n_gf2_action_invariants": len(self.gf2_action_invariants),
        }

    def check_invariants_compatible(self, s_start: list[int], goal_map: dict[int, int]):
        if not all(c in goal_map for c in self.active_channels):
            return True, []
        xs = [s_start[c] for c in self.active_channels]
        xt = [goal_map[c] for c in self.active_channels]
        viol: list[str] = []
        for w in self.z_action_invariants:
            if sum(w[k] * xs[k] for k in range(len(xs))) != sum(w[k] * xt[k] for k in range(len(xt))):
                viol.append(f"Z-ActionInvariant w={w}")
        if len(self.gf2_action_invariants) > 0:
            bs = unpack_channels_to_bits(np.array([xs], dtype=np.int64), 8)[0]
            bt = unpack_channels_to_bits(np.array([xt], dtype=np.int64), 8)[0]
            for w in self.gf2_action_invariants:
                if (int(np.sum(w * bs)) & 1) != (int(np.sum(w * bt)) & 1):
                    viol.append(f"GF2-ActionInvariant bits={np.where(w == 1)[0].tolist()}")
        return (len(viol) == 0), viol

    def _eval_s1(self, p1: tuple[int, ...], action: int, tmpl: list[int]) -> tuple[int, ...]:
        s = list(tmpl)
        if self.micro_clock_ch is not None:
            s[self.micro_clock_ch] = self.poincare_phase
        for ch, val in zip(self.active_channels, p1):
            s[ch] = val
        nxt = self.macro_step(s, action)
        return tuple(nxt[c] for c in self.active_channels)

    def navigate_hierarchical(
        self, s_start: list[int], goal_map: dict[int, int], max_expansions: int = 50_000
    ) -> dict:
        cur, pre = list(s_start), []
        if self.micro_clock_ch is not None:
            while cur[self.micro_clock_ch] != self.poincare_phase:
                cur = self.machine.step(cur, 0)
                pre.append(0)
        ok_inv, viol = self.check_invariants_compatible(cur, goal_map)
        if not ok_inv:
            return {
                "reachable": False,
                "proved_by_invariants": True,
                "violations": viol,
                "states_expanded_S1": 0,
            }
        s1_0 = tuple(cur[c] for c in self.active_channels)
        s1_g = tuple(goal_map[c] for c in self.active_channels)
        s2_dist: dict[tuple[int, ...], int] = {}
        exp_s2 = 0
        if self.coarse_channels:
            c_idx = [self.active_channels.index(c) for c in self.coarse_channels]
            p2 = lambda st: tuple(st[i] for i in c_idx)
            s2_0, s2_g = p2(s1_0), p2(s1_g)
            s2_rev: dict[tuple[int, ...], list[tuple[int, ...]]] = defaultdict(list)
            seen = {s2_0}
            q2 = deque([(s2_0, s1_0)])
            while q2:
                st2, r1 = q2.popleft()
                exp_s2 += 1
                for u in range(self.n_actions):
                    n1 = self._eval_s1(r1, u, cur)
                    n2 = p2(n1)
                    s2_rev[n2].append(st2)
                    if n2 not in seen:
                        seen.add(n2)
                        q2.append((n2, n1))
            if s2_g not in seen:
                return {
                    "reachable": False,
                    "proved_by_S2_quotient": True,
                    "states_expanded_S2": exp_s2,
                    "states_expanded_S1": 0,
                }
            s2_dist[s2_g] = 0
            rq = deque([s2_g])
            while rq:
                c2 = rq.popleft()
                for prv in s2_rev[c2]:
                    if prv not in s2_dist:
                        s2_dist[prv] = s2_dist[c2] + 1
                        rq.append(prv)

        h = (
            (lambda st: s2_dist.get(tuple(st[self.active_channels.index(c)] for c in self.coarse_channels), 10**9))
            if self.coarse_channels
            else (lambda st: 0)
        )
        pq: list[tuple[int, int, tuple[int, ...]]] = [(h(s1_0), 0, s1_0)]
        best_g = {s1_0: 0}
        parent: dict[tuple[int, ...], tuple[tuple[int, ...] | None, int | None]] = {s1_0: (None, None)}
        exp_s1 = 0
        found = False
        while pq and exp_s1 < max_expansions:
            _, g, c1 = heapq.heappop(pq)
            if g > best_g.get(c1, 10**9):
                continue
            if c1 == s1_g:
                found = True
                break
            exp_s1 += 1
            for u in range(self.n_actions):
                n1, ng = self._eval_s1(c1, u, cur), g + 1
                if ng < best_g.get(n1, 10**9):
                    best_g[n1] = ng
                    parent[n1] = (c1, u)
                    hv = h(n1)
                    if hv < 10**8:
                        heapq.heappush(pq, (ng + hv, ng, n1))
        if not found:
            return {"reachable": False, "states_expanded_S2": exp_s2, "states_expanded_S1": exp_s1}
        m_acts: list[int] = []
        node = s1_g
        while parent[node][0] is not None:
            prev_node, u_act = parent[node]
            assert prev_node is not None and u_act is not None
            node = prev_node
            m_acts.append(u_act)
        m_acts.reverse()
        u_micro = pre + [u for u in m_acts for _ in range(self.tau)]
        sim = list(s_start)
        for u in u_micro:
            sim = self.machine.step(sim, u)
        return {
            "reachable": True,
            "verified_live_micro": all(sim[c] == goal_map[c] for c in self.active_channels),
            "macro_steps": len(m_acts),
            "micro_steps": len(u_micro),
            "states_expanded_S2": exp_s2,
            "states_expanded_S1": exp_s1,
            "total_vl_expansions": exp_s2 + exp_s1,
            "micro_actions": u_micro,
        }
