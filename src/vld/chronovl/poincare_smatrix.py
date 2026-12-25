"""ChronoVL Pillar 2: Autonomous Poincare S-Matrix Renormalization Engine for 1D Vacuum CAs
(Takahashi-Satsuma Box-Ball / uKdV, finite-capacity BBS, etc.) with Light-Cone Multi-Cluster Fallback.
"""
from __future__ import annotations

import numpy as np


class PoincareSMatrixEngine:
    def __init__(self, micro_step_fn):
        self.micro_step = micro_step_fn
        self.species: dict[tuple[int, ...], dict] = {}
        self.s_matrix: dict[tuple[tuple[int, ...], tuple[int, ...]], dict] = {}
        self.stats = {
            "vacuum_leaps": 0,
            "steps_skipped": 0,
            "s_matrix_hits": 0,
            "micro_fallback_steps": 0,
            "micro_steps_run": 0,
        }

    def _run_local_micro(self, ones_sorted: list[int], steps: int = 1) -> list[int]:
        cur = sorted(ones_sorted)
        for _ in range(steps):
            if not cur:
                return []
            x0 = cur[0]
            buf = np.zeros((cur[-1] - x0) + max(16, 2 * len(cur) + 8), dtype=np.uint8)
            for x in cur:
                buf[x - x0] = 1
            self.stats["micro_steps_run"] += 1
            cur = [x0 + int(i) for i in np.flatnonzero(self.micro_step(buf))]
        return cur

    @staticmethod
    def segment_excitations(ones_sorted: list[int], min_gap: int = 1) -> list[tuple[int, tuple[int, ...]]]:
        if not ones_sorted:
            return []
        clusters, cur_start, cur_pts = [], ones_sorted[0], [ones_sorted[0]]
        for x in ones_sorted[1:]:
            if x - cur_pts[-1] > min_gap:
                clusters.append((cur_start, tuple(p - cur_start for p in cur_pts)))
                cur_start, cur_pts = x, [x]
            else:
                cur_pts.append(x)
        clusters.append((cur_start, tuple(p - cur_start for p in cur_pts)))
        return clusters

    def certify_species(self, pat: tuple[int, ...], check_steps: int = 4) -> dict | None:
        if pat in self.species:
            return self.species[pat]
        cur, v_obs = list(pat), None
        for _ in range(check_steps):
            nxt = self._run_local_micro(cur, 1)
            if len(nxt) != len(cur) or tuple(p - nxt[0] for p in nxt) != pat:
                return None
            v = nxt[0] - cur[0]
            if v_obs is None:
                v_obs = v
            elif v != v_obs:
                return None
            cur = nxt
        self.species[pat] = {"v": v_obs, "width": pat[-1] + 1, "mass": len(pat)}
        return self.species[pat]

    def learn_two_body_scattering(self, sp_fast: tuple[int, ...], sp_slow: tuple[int, ...]) -> dict:
        key = (sp_fast, sp_slow)
        if key in self.s_matrix:
            return self.s_matrix[key]
        info_f, info_s = self.certify_species(sp_fast), self.certify_species(sp_slow)
        assert info_f is not None and info_s is not None
        vf, vs = info_f["v"], info_s["v"]
        dv, wf, ws = vf - vs, info_f["width"], info_s["width"]
        base_sep, laws = max(wf, ws) + vf + 4, {}
        for r in range(dv):
            x_f0, x_s0 = 0, base_sep + r
            cur = sorted([x_f0 + p for p in sp_fast] + [x_s0 + p for p in sp_slow])
            found = None
            for t in range(1, int((base_sep + 6 * (wf + ws) + 20) // dv) + 21):
                cur = self._run_local_micro(cur, 1)
                cl = self.segment_excitations(cur, 1)
                if len(cl) == 2:
                    (xl, pl), (xr, pr) = cl
                    if xr - (xl + pl[-1]) >= max(len(pl), len(pr)) + 4:
                        il, ir = self.certify_species(pl), self.certify_species(pr)
                        if il and ir and ir["v"] > il["v"]:
                            chk = sorted(
                                [xl + 2 * il["v"] + p for p in pl] + [xr + 2 * ir["v"] + p for p in pr]
                            )
                            if self._run_local_micro(cur, 2) == chk:
                                found = (pl, pr, xl - (x_s0 + vs * t), xr - (x_f0 + vf * t))
                                break
            assert found is not None
            laws[r] = found
        uniq = set(laws.values())
        self.s_matrix[key] = {
            "phase_invariant": len(uniq) == 1,
            "dv": dv,
            "laws": laws,
            "canonical": next(iter(uniq)) if len(uniq) == 1 else None,
            "elastic": all((l[0] == sp_slow and l[1] == sp_fast) for l in uniq),
        }
        return self.s_matrix[key]

    def _partition_bit_clusters(self, ones_sorted: list[int]) -> list[list[int]]:
        if not ones_sorted:
            return []
        clusters, cur = [], [ones_sorted[0]]
        for x in ones_sorted[1:]:
            if x - cur[-1] > len(cur) + 2:
                clusters.append(cur)
                cur = [x]
            else:
                cur.append(x)
        clusters.append(cur)
        return clusters

    def _safe_pair_buf(self, pl: tuple[int, ...], pr: tuple[int, ...]) -> int:
        il, ir = self.species[pl], self.species[pr]
        return il["width"] + il["v"] + ir["width"] + 4

    def lift_tape_to_particles(self, ones_sorted: list[int]):
        particles = []
        for x, pat in self.segment_excitations(ones_sorted, 1):
            if self.certify_species(pat) is None:
                return False, []
            particles.append([x, pat])
        for i in range(len(particles) - 1):
            xl, pl = particles[i]
            xr, _ = particles[i + 1]
            if xr - (xl + pl[-1]) < self.species[pl]["v"] + self.species[pl]["width"] + 2:
                return False, []
        return True, particles

    def _multi_cluster_step(self, cur_ones: list[int]) -> list[int]:
        raw = self._partition_bit_clusters(cur_ones)
        out: list[int] = []
        for ci, cl in enumerate(raw):
            x0, pat = cl[0], tuple(p - cl[0] for p in cl)
            safe_r = (ci + 1 == len(raw)) or (raw[ci + 1][0] - cl[-1] > len(cl) + 2)
            if safe_r and len(self.segment_excitations(cl, 1)) == 1 and self.certify_species(pat) is not None:
                nx = x0 + self.species[pat]["v"]
                out.extend(nx + off for off in pat)
            else:
                out.extend(self._run_local_micro(cl, 1))
        out.sort()
        return out

    def time_warp_execute(self, ones_init: list[int], T_target: int) -> list[int]:
        t, cur_ones = 0, sorted(ones_init)
        while t < T_target:
            clean, particles = self.lift_tape_to_particles(cur_ones)
            if clean:
                break
            cur_ones = self._multi_cluster_step(cur_ones)
            self.stats["micro_fallback_steps"] += 1
            t += 1
        else:
            return cur_ones

        while t < T_target:
            particles.sort(key=lambda item: item[0])
            K = len(particles)
            earliest_dt, colliding = T_target - t, []
            for i in range(K - 1):
                xl, pl = particles[i]
                xr, pr = particles[i + 1]
                vl, vr = self.species[pl]["v"], self.species[pr]["v"]
                if vl > vr:
                    dt_s = max(0, ((xr - (xl + pl[-1])) - self._safe_pair_buf(pl, pr)) // (vl - vr))
                    if dt_s < earliest_dt:
                        earliest_dt, colliding = dt_s, [i]
                    elif dt_s == earliest_dt:
                        colliding.append(i)
            if earliest_dt > 0:
                for p in particles:
                    p[0] += self.species[p[1]]["v"] * earliest_dt
                t += earliest_dt
                self.stats["vacuum_leaps"] += 1
                self.stats["steps_skipped"] += earliest_dt
                continue

            used_s = False
            if len(colliding) == 1:
                idx = colliding[0]
                xl, pl = particles[idx]
                xr, pr = particles[idx + 1]
                il, ir = self.species[pl], self.species[pr]
                vl, vr, dv = il["v"], ir["v"], il["v"] - ir["v"]
                s_entry = self.learn_two_body_scattering(pl, pr)
                pat_so, pat_fo, dx_s, dx_f = s_entry["laws"][(xr - xl) % dv]
                ifo, iso = self.species[pat_fo], self.species[pat_so]
                rhs = (iso["width"] + iso["v"] + ifo["width"] + 4) + (xr + dx_s + pat_so[-1]) - (xl + dx_f)
                dt_fin = max(1, (rhs + dv - 1) // dv)
                isolated = t + dt_fin <= T_target
                if isolated and idx > 0:
                    xp, pp = particles[idx - 1]
                    ip = self.species[pp]
                    if (
                        min(
                            xl - (xp + pp[-1]),
                            (xr + vr * dt_fin + dx_s) - (xp + ip["v"] * dt_fin + pp[-1]),
                        )
                        < ip["v"] + ip["width"] + il["width"] + 6
                    ):
                        isolated = False
                if isolated and idx + 2 < K:
                    xn, pn = particles[idx + 2]
                    inxt = self.species[pn]
                    if (
                        min(
                            xn - (xr + pr[-1]),
                            (xn + inxt["v"] * dt_fin) - (xl + vl * dt_fin + dx_f + pat_fo[-1]),
                        )
                        < ifo["v"] + ifo["width"] + inxt["width"] + 6
                    ):
                        isolated = False
                if isolated:
                    for j in range(K - 1):
                        if j not in (idx - 1, idx, idx + 1):
                            xj, pj = particles[j]
                            xj2, pj2 = particles[j + 1]
                            vj, vj2 = self.species[pj]["v"], self.species[pj2]["v"]
                            if vj > vj2 and (xj2 + vj2 * dt_fin) - (
                                xj + vj * dt_fin + pj[-1]
                            ) <= self._safe_pair_buf(pj, pj2):
                                isolated = False
                                break
                if isolated:
                    for j in range(K):
                        if j not in (idx, idx + 1):
                            particles[j][0] += self.species[particles[j][1]]["v"] * dt_fin
                    particles[idx] = [xr + vr * dt_fin + dx_s, pat_so]
                    particles[idx + 1] = [xl + vl * dt_fin + dx_f, pat_fo]
                    t += dt_fin
                    self.stats["s_matrix_hits"] += 1
                    self.stats["steps_skipped"] += dt_fin
                    used_s = True

            if not used_s:
                cur_ones = sorted(x + off for x, pat in particles for off in pat)
                steps_loc = 0
                while t < T_target:
                    cur_ones = self._multi_cluster_step(cur_ones)
                    t += 1
                    steps_loc += 1
                    self.stats["micro_fallback_steps"] += 1
                    if steps_loc >= 2:
                        ok, lifted = self.lift_tape_to_particles(cur_ones)
                        if ok:
                            particles = lifted
                            app = [
                                m
                                for m in range(len(particles) - 1)
                                if self.species[particles[m][1]]["v"] > self.species[particles[m + 1][1]]["v"]
                                and (particles[m + 1][0] - (particles[m][0] + particles[m][1][-1]))
                                <= self._safe_pair_buf(particles[m][1], particles[m + 1][1])
                            ]
                            if len(app) == 0 or (len(app) == 1 and len(colliding) > 1):
                                break
                if t >= T_target:
                    return cur_ones
        return sorted(x + off for x, pat in particles for off in pat)
