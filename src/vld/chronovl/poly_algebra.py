"""ChronoVL Pillar 1 + Frontier 2: Exact Zero-Float Poly-Algebraic Causal Renormalization.

Supports BOTH Active Interventional Discovery AND Strictly Read-Only Passive `FileVisor` Discovery
across GF(2), Z (with Exact Kronecker Cyclotomic Guard), Z_{2^k} (Exact 2-adic Local-PIR),
Tropical (max, +) (Cuninghame-Green Residuation + Karp Eigenvalue), and Non-Abelian Cascades.
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
import sympy as sp

NEG_INF = -(10**30)


# --- 1. EXACT GF(2) SOLVER ---


def gf2_rref(A_in: np.ndarray) -> tuple[np.ndarray, list[int]]:
    A = (np.array(A_in, dtype=np.uint8) & 1).copy()
    m, n = A.shape
    pivots: list[int] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        piv = next((i for i in range(r, m) if A[i, c]), -1)
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(m):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    return A, pivots


def gf2_nullspace(A_in: np.ndarray) -> np.ndarray:
    R, pivots = gf2_rref(A_in)
    _, n = R.shape
    piv_set = set(pivots)
    basis = []
    for fc in (c for c in range(n) if c not in piv_set):
        v = np.zeros(n, dtype=np.uint8)
        v[fc] = 1
        for row_idx, pc in enumerate(pivots):
            if R[row_idx, fc]:
                v[pc] = 1
        basis.append(v)
    return np.array(basis, dtype=np.uint8) if basis else np.zeros((0, n), dtype=np.uint8)


def gf2_fit_affine(X: np.ndarray, Y: np.ndarray) -> tuple[bool, np.ndarray, np.ndarray, int, int]:
    T, d_in = X.shape
    d_out = Y.shape[1]
    A = np.hstack([X & 1, np.ones((T, 1), dtype=np.uint8), Y & 1]).copy()
    m, n_x = A.shape[0], d_in + 1
    pivots: list[int] = []
    r = 0
    for c in range(n_x):
        if r >= m:
            break
        piv = next((i for i in range(r, m) if A[i, c]), -1)
        if piv == -1:
            continue
        if piv != r:
            A[[r, piv]] = A[[piv, r]]
        for i in range(m):
            if i != r and A[i, c]:
                A[i] ^= A[r]
        pivots.append(c)
        r += 1
    inconsistent = bool(np.any(A[r:, n_x:] != 0))
    W = np.zeros((n_x, d_out), dtype=np.uint8)
    for row_idx, pc in enumerate(pivots):
        W[pc, :] = A[row_idx, n_x:]
    M, c = W[:d_in, :].T.copy(), W[d_in, :].copy()
    defect = int(np.sum((((X & 1) @ M.T + c) & 1) != (Y & 1)))
    return (not inconsistent and defect == 0), M, c, defect, len(pivots)


def gf2_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    return ((A.astype(np.int64) @ B.astype(np.int64)) & 1).astype(np.uint8)


def gf2_affine_pow(M: np.ndarray, c: np.ndarray, steps: int) -> tuple[np.ndarray, np.ndarray]:
    d = M.shape[0]
    H = np.zeros((d + 1, d + 1), dtype=np.uint8)
    H[:d, :d], H[:d, d], H[d, d] = M & 1, c & 1, 1
    res, base, k = np.eye(d + 1, dtype=np.uint8), H, int(steps)
    while k > 0:
        if k & 1:
            res = gf2_matmul(res, base)
        base = gf2_matmul(base, base)
        k >>= 1
    return res[:d, :d], res[:d, d]


# --- 2. EXACT Z SOLVER + KRONECKER CYCLOTOMIC BIT-COMPLEXITY GUARD ---


def exact_z_nullspace(A_int: np.ndarray) -> list[list[int]]:
    M = sp.Matrix([[int(v) for v in row] for row in A_int])
    basis: list[list[int]] = []
    for vec in M.nullspace():
        lcm_d = 1
        for v in vec:
            lcm_d = int(sp.ilcm(lcm_d, int(sp.fraction(v)[1])))
        ivec = [int(v * lcm_d) for v in vec]
        g = 0
        for x in ivec:
            g = int(sp.igcd(g, abs(x)))
        if g > 1:
            ivec = [x // g for x in ivec]
        for x in ivec:
            if x != 0:
                if x < 0:
                    ivec = [-y for y in ivec]
                break
        basis.append(ivec)
    return basis


def exact_z_fit_affine(X_int: np.ndarray, Y_int: np.ndarray):
    T, d_in = X_int.shape
    d_out = Y_int.shape[1]
    X_aug = sp.Matrix([[int(v) for v in row] + [1] for row in X_int])
    Y_mat = sp.Matrix([[int(v) for v in row] for row in Y_int])
    R, pivots = X_aug.row_join(Y_mat).rref()
    n_x = d_in + 1
    if any(p >= n_x for p in pivots):
        return False, None, None, -1, len(pivots)
    W = sp.zeros(n_x, d_out)
    for row_idx, pc in enumerate(pivots):
        for j in range(d_out):
            W[pc, j] = R[row_idx, n_x + j]
    if not all(sp.fraction(W[i, j])[1] == 1 for i in range(n_x) for j in range(d_out)):
        return False, None, None, -1, len(pivots)
    M = np.array([[int(W[i, j]) for i in range(d_in)] for j in range(d_out)], dtype=object)
    c = np.array([int(W[d_in, j]) for j in range(d_out)], dtype=object)
    defect = sum(
        1
        for t in range(T)
        for j in range(d_out)
        if int(c[j]) + sum(int(M[j, i]) * int(X_int[t, i]) for i in range(d_in)) != int(Y_int[t, j])
    )
    return (defect == 0), M, c, defect, len(pivots)


def check_spectral_bit_bound(M: np.ndarray, steps: int, max_bits: int = 100_000) -> tuple[bool, float, float]:
    """Exact Kronecker Theorem certification: rho(M) <= 1 iff charpoly factors into lam and cyclotomic Phi_n."""
    lam = sp.Symbol("lam")
    cp = sp.Matrix([[int(v) for v in row] for row in M]).charpoly(lam).as_expr()
    _, factors = sp.factor_list(cp, lam)
    if all(sp.Poly(fac, lam) == sp.Poly(lam, lam) or sp.Poly(fac, lam).is_cyclotomic for fac, _ in factors):
        return True, 1.0, 0.0
    Mf = np.array([[float(v) for v in row] for row in M], dtype=np.float64)
    rho = float(np.max(np.abs(np.linalg.eigvals(Mf))))
    est_bits = float(steps) * float(np.log2(max(rho, 1.0001)))
    return (est_bits <= max_bits), rho, est_bits


def exact_int_matmul(A: np.ndarray, B: np.ndarray, mod: int | None = None) -> np.ndarray:
    m, k, n = A.shape[0], A.shape[1], B.shape[1]
    C = np.empty((m, n), dtype=object)
    for i in range(m):
        for j in range(n):
            s = sum(int(A[i, p]) * int(B[p, j]) for p in range(k))
            C[i, j] = (s % mod) if mod is not None else s
    return C


def exact_affine_pow(M: np.ndarray, c: np.ndarray, steps: int, mod: int | None = None):
    if mod is None:
        safe, rho, est = check_spectral_bit_bound(M, steps)
        if not safe:
            raise OverflowError(
                f"Exponential Z growth (rho={rho:.4f}, ~{est:.2e} bits at T={steps}); pass mod=m."
            )
    d = M.shape[0]
    H = np.zeros((d + 1, d + 1), dtype=object)
    for i in range(d):
        for j in range(d):
            H[i, j] = (int(M[i, j]) % mod) if mod else int(M[i, j])
        H[i, d] = (int(c[i]) % mod) if mod else int(c[i])
    for j in range(d):
        H[d, j] = 0
    H[d, d] = 1
    res = np.array([[1 if i == j else 0 for j in range(d + 1)] for i in range(d + 1)], dtype=object)
    base, k = H, int(steps)
    while k > 0:
        if k & 1:
            res = exact_int_matmul(res, base, mod=mod)
        base = exact_int_matmul(base, base, mod=mod)
        k >>= 1
    return res[:d, :d], res[:d, d]


# --- 3. EXACT Z_{2^k} LOCAL-PIR 2-ADIC ELIMINATION SOLVER ---


def _v2(n: int, bits: int) -> int:
    n %= 1 << bits
    return bits if n == 0 else (n & -n).bit_length() - 1


def z2k_solve_linear(A_in: np.ndarray, Y_in: np.ndarray, bits: int = 8):
    mod = 1 << bits
    A = np.array(A_in, dtype=np.int64) % mod
    Y = np.array(Y_in, dtype=np.int64) % mod
    m, n = A.shape
    aug = np.hstack([A, Y]).copy()
    pivots: list[tuple[int, int, int]] = []
    r = 0
    for c in range(n):
        if r >= m:
            break
        best_i, best_e = -1, bits
        for i in range(r, m):
            e = _v2(int(aug[i, c]), bits)
            if e < best_e:
                best_e, best_i = e, i
                if best_e == 0:
                    break
        if best_i == -1:
            continue
        if best_i != r:
            aug[[r, best_i]] = aug[[best_i, r]]
        aug[r] = (aug[r] * pow(int(aug[r, c]) >> best_e, -1, mod)) % mod
        for i in range(r + 1, m):
            val = int(aug[i, c])
            if val != 0:
                aug[i] = (aug[i] - (val >> best_e) * aug[r]) % mod
        pivots.append((r, c, best_e))
        r += 1
    if np.any(aug[r:, n:] != 0):
        return False, None
    W = np.zeros((n, Y.shape[1]), dtype=np.int64)
    for row_idx, col_idx, e in reversed(pivots):
        rhs = (aug[row_idx, n:] - (aug[row_idx, col_idx + 1 : n] @ W[col_idx + 1 : n, :])) % mod
        if e > 0 and np.any((rhs & ((1 << e) - 1)) != 0):
            return False, None
        W[col_idx] = (rhs >> e) % mod
    return (False, None) if np.any(((A @ W) % mod) != Y) else (True, W)


def z2k_fit_affine_exact(X_int: np.ndarray, Y_int: np.ndarray, bits: int = 8):
    mod = 1 << bits
    X_aug = np.hstack([X_int.astype(np.int64) % mod, np.ones((X_int.shape[0], 1), dtype=np.int64)])
    ok, W = z2k_solve_linear(X_aug, Y_int.astype(np.int64) % mod, bits=bits)
    if not ok:
        return False, None, None, -1
    M, c = W[:-1, :].T.copy(), W[-1, :].copy()
    defect = int(np.sum(((X_int.astype(np.int64) @ M.T + c) % mod) != (Y_int.astype(np.int64) % mod)))
    return (defect == 0), M, c, defect


# --- 4. EXACT TROPICAL (MAX, +) RESIDUATION + PRUNING + KARP EIGENVALUE ---


def trop_matvec(A: np.ndarray, x: np.ndarray) -> np.ndarray:
    d = A.shape[0]
    return np.array(
        [
            max(
                (
                    int(A[i, j]) + int(x[j])
                    for j in range(d)
                    if int(A[i, j]) > NEG_INF // 2 and int(x[j]) > NEG_INF // 2
                ),
                default=NEG_INF,
            )
            for i in range(d)
        ],
        dtype=object,
    )


def trop_matmul(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    d = A.shape[0]
    C = np.full((d, d), NEG_INF, dtype=object)
    for i in range(d):
        for j in range(d):
            C[i, j] = max(
                (
                    int(A[i, k]) + int(B[k, j])
                    for k in range(d)
                    if int(A[i, k]) > NEG_INF // 2 and int(B[k, j]) > NEG_INF // 2
                ),
                default=NEG_INF,
            )
    return C


def trop_matpow(A: np.ndarray, steps: int) -> np.ndarray:
    d = A.shape[0]
    res = np.array([[0 if i == j else NEG_INF for j in range(d)] for i in range(d)], dtype=object)
    base, k = A.copy(), int(steps)
    while k > 0:
        if k & 1:
            res = trop_matmul(res, base)
        base = trop_matmul(base, base)
        k >>= 1
    return res


def _irredundant_tight_cover(tight_sets: list[set[int]]) -> list[int]:
    mandatory = set().union(*(ts for ts in tight_sets if len(ts) == 1)) if tight_sets else set()
    uncov = [t for t, ts in enumerate(tight_sets) if not (ts & mandatory)]
    chosen = set(mandatory)
    while uncov:
        cnts: dict[int, int] = {}
        for t in uncov:
            for j in tight_sets[t]:
                cnts[j] = cnts.get(j, 0) + 1
        best_j = max(cnts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
        chosen.add(best_j)
        uncov = [t for t in uncov if best_j not in tight_sets[t]]
    return sorted(chosen)


def tropical_fit_residuation(X_int: np.ndarray, Y_int: np.ndarray, prune_sparse: bool = True):
    T, d = X_int.shape
    A_hat = np.array(
        [[min(int(Y_int[t, i]) - int(X_int[t, j]) for t in range(T)) for j in range(d)] for i in range(d)],
        dtype=object,
    )
    defect = 0
    tight_sets: list[list[set[int]]] = [[set() for _ in range(T)] for _ in range(d)]
    for t in range(T):
        pred = trop_matvec(A_hat, X_int[t])
        for i in range(d):
            if int(pred[i]) != int(Y_int[t, i]):
                defect += 1
            else:
                tight_sets[i][t] = {
                    j for j in range(d) if int(A_hat[i, j]) + int(X_int[t, j]) == int(Y_int[t, i])
                }
    if defect > 0:
        return False, A_hat, defect
    if prune_sparse:
        A_sp = A_hat.copy()
        for i in range(d):
            chosen = set(_irredundant_tight_cover(tight_sets[i]))
            for j in range(d):
                if j not in chosen:
                    A_sp[i, j] = NEG_INF
        A_hat = A_sp
    return True, A_hat, 0


def tropical_karp_eigenvalue(A: np.ndarray) -> Fraction | None:
    d = A.shape[0]
    F = [[0] * d] + [[NEG_INF] * d for _ in range(d)]
    for k in range(1, d + 1):
        for v in range(d):
            F[k][v] = max(
                (
                    F[k - 1][u] + int(A[v, u])
                    for u in range(d)
                    if int(A[v, u]) > NEG_INF // 2 and F[k - 1][u] > NEG_INF // 2
                ),
                default=NEG_INF,
            )
    best_cycle: Fraction | None = None
    for v in range(d):
        if F[d][v] <= NEG_INF // 2:
            continue
        ratios = [Fraction(F[d][v] - F[k][v], d - k) for k in range(d) if F[k][v] > NEG_INF // 2]
        if ratios:
            mr = min(ratios)
            if best_cycle is None or mr > best_cycle:
                best_cycle = mr
    return best_cycle


# --- 5. CAUSAL SCC GRAPH, ACTIVE & PASSIVE DISCOVERY, TIME-WARP & PROOFS ---


def tarjan_scc(nodes, edges) -> list[list[int]]:
    adj: dict[int, list[int]] = {u: [] for u in nodes}
    for u, v in edges:
        adj[u].append(v)
    idx = 0
    indices: dict[int, int] = {}
    low: dict[int, int] = {}
    on_st: set[int] = set()
    st: list[int] = []
    sccs: list[list[int]] = []

    def sc(v: int) -> None:
        nonlocal idx
        indices[v] = low[v] = idx
        idx += 1
        st.append(v)
        on_st.add(v)
        for w in adj[v]:
            if w not in indices:
                sc(w)
                low[v] = min(low[v], low[w])
            elif w in on_st:
                low[v] = min(low[v], indices[w])
        if low[v] == indices[v]:
            comp = []
            while True:
                w = st.pop()
                on_st.remove(w)
                comp.append(w)
                if w == v:
                    break
            sccs.append(sorted(comp))

    for v in sorted(nodes):
        if v not in indices:
            sc(v)
    return list(reversed(sccs))


def find_weak_components(nodes, edges) -> list[list[int]]:
    adj: dict[int, set[int]] = {u: set() for u in nodes}
    for u, v in edges:
        adj[u].add(v)
        adj[v].add(u)
    seen: set[int] = set()
    comps: list[list[int]] = []
    for u in sorted(nodes):
        if u not in seen:
            comp, stack = [], [u]
            seen.add(u)
            while stack:
                x = stack.pop()
                comp.append(x)
                for y in adj[x]:
                    if y not in seen:
                        seen.add(y)
                        stack.append(y)
            comps.append(sorted(comp))
    return comps


def unpack_channels_to_bits(X: np.ndarray, bit_width: int = 8) -> np.ndarray:
    T, d = X.shape
    B = np.zeros((T, d * bit_width), dtype=np.uint8)
    for t in range(T):
        for j in range(d):
            v = int(X[t, j]) & ((1 << bit_width) - 1)
            for k in range(bit_width):
                B[t, j * bit_width + k] = (v >> k) & 1
    return B


def pack_bits_to_channels(b: np.ndarray, d: int, bit_width: int = 8) -> list[int]:
    return [sum((1 << k) for k in range(bit_width) if b[j * bit_width + k]) for j in range(d)]


def monoid_compose(f: tuple[int, ...], g: tuple[int, ...]) -> tuple[int, ...]:
    return tuple(f[g[i]] for i in range(len(f)))


def monoid_pow(f: tuple[int, ...], steps: int) -> tuple[int, ...]:
    res, base, k = tuple(range(len(f))), f, int(steps)
    while k > 0:
        if k & 1:
            res = monoid_compose(res, base)
        base = monoid_compose(base, base)
        k >>= 1
    return res


def discover_causal_graph(machine, n_probes: int = 12, seed: int = 73) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    D = machine.D
    edges: set[tuple[int, int]] = set()
    samples = [machine.sample_state(rng) for _ in range(n_probes)]
    for s in samples:
        base_out = machine.step(s)
        for j in range(D):
            for val_new in [s[j] + d for d in (1, 2, 3, 7, 16)] + [
                s2[j] for s2 in samples[:4] if s2[j] != s[j]
            ]:
                sp_s = list(s)
                sp_s[j] = val_new
                out_p = machine.step(sp_s)
                for i in range(D):
                    if out_p[i] != base_out[i]:
                        edges.add((j, i))
    return sorted(edges)


def lift_fiber(comp: list[int], parents: list[int], X_all, Y_all) -> dict:
    X_c = np.array([[row[i] for i in comp] for row in X_all], dtype=object)
    Y_c = np.array([[row[i] for i in comp] for row in Y_all], dtype=object)
    ext_parents = sorted(set(parents) - set(comp))
    is_byte = all(0 <= int(v) <= 255 for arr in (X_c, Y_c) for row in arr for v in row)
    if not ext_parents:
        ok_z, Mz, cz, _, _ = exact_z_fit_affine(X_c, Y_c)
        if ok_z:
            return {
                "algebra": "Z_AFFINE",
                "comp": comp,
                "parents": [],
                "M": Mz,
                "c": cz,
                "invariants": exact_z_nullspace(Y_c - X_c),
            }
        ok_t, At, _ = tropical_fit_residuation(X_c, Y_c, prune_sparse=True)
        if ok_t:
            return {
                "algebra": "TROPICAL_MAX_PLUS",
                "comp": comp,
                "parents": [],
                "A": At,
                "karp_eigenvalue": tropical_karp_eigenvalue(At),
            }
        if is_byte:
            ok_m, Mm, cm, _ = z2k_fit_affine_exact(X_c.astype(np.int64), Y_c.astype(np.int64), bits=8)
            if ok_m:
                return {"algebra": "Z_256_AFFINE", "comp": comp, "parents": [], "M": Mm, "c": cm, "mod": 256}
            Bx = unpack_channels_to_bits(X_c.astype(np.int64), 8)
            By = unpack_channels_to_bits(Y_c.astype(np.int64), 8)
            ok_g, Mg, cg, _, _ = gf2_fit_affine(Bx, By)
            if ok_g:
                return {
                    "algebra": "GF2_BITWISE_AFFINE",
                    "comp": comp,
                    "parents": [],
                    "M": Mg,
                    "c": cg,
                    "invariants": gf2_nullspace(By ^ Bx),
                }
    if ext_parents:
        X_p = [[int(row[p]) for p in ext_parents] for row in X_all]
        for mod_cand in (2, 3, 4, 8, None):
            table: dict = {}
            ok = True
            for t in range(len(X_all)):
                key = (
                    tuple(int(v) for v in X_c[t]),
                    tuple((v % mod_cand) if mod_cand else v for v in X_p[t]),
                )
                nxt = tuple(int(v) for v in Y_c[t])
                if key in table and table[key] != nxt:
                    ok = False
                    break
                table[key] = nxt
            if ok:
                states = sorted({k[0] for k in table})
                drivers = sorted({k[1] for k in table})
                s_idx = {s: i for i, s in enumerate(states)}
                gens = [
                    tuple(s_idx[table[(s, d)]] for s in states)
                    for d in drivers
                    if all((s, d) in table for s in states)
                ]
                sg, fr = set(gens), list(gens)
                while fr and len(sg) < 256:
                    f = fr.pop()
                    for g in gens:
                        for h in (monoid_compose(f, g), monoid_compose(g, f)):
                            if h not in sg:
                                sg.add(h)
                                fr.append(h)
                return {
                    "algebra": "CASCADE_FINITE_MONOID",
                    "comp": comp,
                    "parents": ext_parents,
                    "driver_mod": mod_cand,
                    "table": table,
                    "states": states,
                    "semigroup_order": len(sg),
                    "abelian": all(monoid_compose(a, b) == monoid_compose(b, a) for a in gens for b in gens),
                }
    return {"algebra": "UNKNOWN", "comp": comp, "parents": ext_parents}


def discover_virtual_layers(machine, n_probes: int = 12, n_bursts: int = 35, burst_len: int = 3, seed: int = 73):
    causal_edges = discover_causal_graph(machine, n_probes=n_probes, seed=seed)
    rng = np.random.default_rng(seed + 1000)
    X_obs, Y_obs = [], []
    for _ in range(n_bursts):
        s = machine.sample_state(rng)
        for _ in range(burst_len):
            sn = machine.step(s)
            X_obs.append(s)
            Y_obs.append(sn)
            s = sn
    fibers = []
    for wc in find_weak_components(range(machine.D), causal_edges):
        whole = lift_fiber(wc, wc, X_obs, Y_obs)
        if whole["algebra"] not in ("UNKNOWN", "CASCADE_FINITE_MONOID"):
            fibers.append(whole)
        else:
            wc_edges = [(u, v) for (u, v) in causal_edges if u in wc and v in wc]
            for comp in tarjan_scc(wc, wc_edges):
                fibers.append(lift_fiber(comp, sorted({u for (u, v) in wc_edges if v in comp}), X_obs, Y_obs))
    return causal_edges, fibers, (X_obs, Y_obs)


def passive_discover_virtual_layers(X_obs: list[list[int]], Y_obs: list[list[int]], val_frac: float = 0.25):
    """Frontier 2: Strictly read-only FileVisor discovery (0 calls to step()) with Prune-Before-Validate Tropical support."""
    N_tot = len(X_obs)
    if N_tot < 4:
        raise ValueError("passive_discover_virtual_layers requires at least 4 transition samples")
    split = max(2, min(N_tot - 1, int(N_tot * (1.0 - val_frac))))
    X_tr, Y_tr = np.array(X_obs[:split], dtype=object), np.array(Y_obs[:split], dtype=object)
    X_va, Y_va = np.array(X_obs[split:], dtype=object), np.array(Y_obs[split:], dtype=object)
    D = X_tr.shape[1]
    byte_chs = [
        j
        for j in range(D)
        if all(0 <= int(X_obs[t][j]) <= 255 and 0 <= int(Y_obs[t][j]) <= 255 for t in range(N_tot))
    ]
    Bx_tr = (
        unpack_channels_to_bits(X_tr[:, byte_chs].astype(np.int64), 8)
        if byte_chs
        else np.zeros((split, 0), dtype=np.uint8)
    )
    Bx_va = (
        unpack_channels_to_bits(X_va[:, byte_chs].astype(np.int64), 8)
        if byte_chs
        else np.zeros((N_tot - split, 0), dtype=np.uint8)
    )

    chan_info: dict[int, str] = {}
    edges: set[tuple[int, int]] = set()
    for i in range(D):
        yi_tr, yi_va, solved = Y_tr[:, i : i + 1], Y_va[:, i : i + 1], False
        ok_z, Mz, cz, _, _ = exact_z_fit_affine(X_tr, yi_tr)
        if ok_z and all(
            int(cz[0]) + sum(int(Mz[0, j]) * int(X_va[t, j]) for j in range(D)) == int(yi_va[t, 0])
            for t in range(len(X_va))
        ):
            pa = [j for j in range(D) if int(Mz[0, j]) != 0]
            chan_info[i] = "Z_AFFINE"
            edges.update((j, i) for j in pa)
            solved = True
        if not solved:
            a_row = [min(int(Y_tr[t, i]) - int(X_tr[t, j]) for t in range(split)) for j in range(D)]
            if all(max(a_row[j] + int(X_tr[t, j]) for j in range(D)) == int(Y_tr[t, i]) for t in range(split)):
                tight = [
                    {j for j in range(D) if a_row[j] + int(X_tr[t, j]) == int(Y_tr[t, i])}
                    for t in range(split)
                ]
                pa = _irredundant_tight_cover(tight)
                if pa and all(
                    max(a_row[j] + int(X_va[t, j]) for j in pa) == int(Y_va[t, i]) for t in range(len(X_va))
                ):
                    chan_info[i] = "TROPICAL_MAX_PLUS"
                    edges.update((j, i) for j in pa)
                    solved = True
        if not solved and i in byte_chs:
            Xb_tr, Xb_va = X_tr[:, byte_chs].astype(np.int64), X_va[:, byte_chs].astype(np.int64)
            ok_m, Mm, cm, _ = z2k_fit_affine_exact(Xb_tr, yi_tr.astype(np.int64), bits=8)
            if ok_m and np.array_equal((Xb_va @ Mm.T + cm) % 256, yi_va.astype(np.int64) % 256):
                pa = [byte_chs[k] for k in range(len(byte_chs)) if int(Mm[0, k]) != 0]
                chan_info[i] = "Z_256_AFFINE"
                edges.update((j, i) for j in pa)
                solved = True
        if not solved and i in byte_chs:
            ok_g, Mg, cg, _, _ = gf2_fit_affine(Bx_tr, unpack_channels_to_bits(yi_tr.astype(np.int64), 8))
            if ok_g and np.array_equal(
                ((Bx_va @ Mg.T) + cg) & 1, unpack_channels_to_bits(yi_va.astype(np.int64), 8)
            ):
                pa = sorted({byte_chs[col // 8] for r in range(8) for col in range(Mg.shape[1]) if Mg[r, col]})
                chan_info[i] = "GF2_BITWISE_AFFINE"
                edges.update((j, i) for j in pa)
                solved = True
        if not solved:
            chan_info[i] = "UNKNOWN"

    X_all, Y_all = np.array(X_obs, dtype=object), np.array(Y_obs, dtype=object)
    fibers = [lift_fiber(comp, comp, X_all, Y_all) for comp in find_weak_components(range(D), sorted(edges))]
    return sorted(edges), fibers


def time_warp_state(fibers: list[dict], s0: list[int], T: int) -> list[int]:
    D = sum(len(f["comp"]) for f in fibers)
    out = [0] * D
    by_ch = {ch: f for f in fibers for ch in f["comp"]}
    for f in fibers:
        alg, comp = f["algebra"], f["comp"]
        x0 = [int(s0[i]) for i in comp]
        if alg == "Z_AFFINE":
            Mp, cp = exact_affine_pow(f["M"], f["c"], T, mod=None)
            vals = [
                int(cp[i]) + sum(int(Mp[i, j]) * x0[j] for j in range(len(comp))) for i in range(len(comp))
            ]
        elif alg == "Z_256_AFFINE":
            Mp, cp = exact_affine_pow(f["M"], f["c"], T, mod=256)
            vals = [
                (int(cp[i]) + sum(int(Mp[i, j]) * x0[j] for j in range(len(comp)))) % 256
                for i in range(len(comp))
            ]
        elif alg == "GF2_BITWISE_AFFINE":
            b0 = unpack_channels_to_bits(np.array([x0], dtype=np.int64), 8)[0]
            Mp, cp = gf2_affine_pow(f["M"], f["c"], T)
            vals = pack_bits_to_channels(((Mp @ b0) ^ cp) & 1, len(comp), 8)
        elif alg == "TROPICAL_MAX_PLUS":
            vals = [int(v) for v in trop_matvec(trop_matpow(f["A"], T), np.array(x0, dtype=object))]
        elif alg == "CASCADE_FINITE_MONOID":
            pmod = f["driver_mod"]
            pf = by_ch[f["parents"][0]]
            p_loc = pf["comp"].index(f["parents"][0])
            seen: dict[tuple[int, ...], int] = {}
            seq: list[tuple[int, ...]] = []
            p_cur = [int(s0[i]) % pmod for i in pf["comp"]]
            Mp_m = np.array([[int(v) % pmod for v in row] for row in pf["M"]], dtype=np.int64)
            cp_m = np.array([int(v) % pmod for v in pf["c"]], dtype=np.int64)
            while tuple(p_cur) not in seen:
                seen[tuple(p_cur)] = len(seq)
                seq.append((p_cur[p_loc],))
                p_cur = [int(x) for x in ((Mp_m @ np.array(p_cur) + cp_m) % pmod)]
            pre, cyc = seen[tuple(p_cur)], len(seq) - seen[tuple(p_cur)]
            states = f["states"]
            s_idx = {st: i for i, st in enumerate(states)}
            tbl = f["table"]
            def smap(
                drv: tuple[int, ...],
                _s_idx: dict[tuple[int, ...], int] = s_idx,
                _tbl: dict[tuple[tuple[int, ...], tuple[int, ...]], tuple[int, ...]] = tbl,
                _states: list[tuple[int, ...]] = states,
            ) -> tuple[int, ...]:
                return tuple(_s_idx[_tbl[(st, drv)]] for st in _states)
            cur_st = s_idx[tuple(x0)]
            if T <= pre:
                for k in range(T):
                    cur_st = smap(seq[k])[cur_st]
            else:
                for k in range(pre):
                    cur_st = smap(seq[k])[cur_st]
                cmap = tuple(range(len(states)))
                for k in range(pre, pre + cyc):
                    cmap = monoid_compose(smap(seq[k]), cmap)
                q, r = divmod(T - pre, cyc)
                cur_st = monoid_pow(cmap, q)[cur_st]
                for k in range(r):
                    cur_st = smap(seq[pre + k])[cur_st]
            vals = list(states[cur_st])
        else:
            raise ValueError(f"Unsupported algebra {alg}")
        for ch, val in zip(comp, vals):
            out[ch] = val
    return out


def prove_reachability_invariants(fibers: list[dict], s_start: list[int], s_target: list[int]):
    violations: list[str] = []
    for idx, f in enumerate(fibers):
        comp = f["comp"]
        if f["algebra"] == "Z_AFFINE" and f.get("invariants"):
            for w in f["invariants"]:
                vs = sum(int(w[k]) * int(s_start[comp[k]]) for k in range(len(comp)))
                vt = sum(int(w[k]) * int(s_target[comp[k]]) for k in range(len(comp)))
                if vs != vt:
                    violations.append(f"Z-Conservation Fiber {idx} (w={w}, ch={comp}): {vs} != {vt}")
        elif f["algebra"] == "GF2_BITWISE_AFFINE" and len(f.get("invariants", [])) > 0:
            bs = unpack_channels_to_bits(np.array([[s_start[i] for i in comp]], dtype=np.int64), 8)[0]
            bt = unpack_channels_to_bits(np.array([[s_target[i] for i in comp]], dtype=np.int64), 8)[0]
            for w in f["invariants"]:
                if (int(np.sum(w * bs)) & 1) != (int(np.sum(w * bt)) & 1):
                    violations.append(
                        f"GF(2)-Parity Fiber {idx} (bits={np.where(w == 1)[0].tolist()}, ch={comp})"
                    )
    return (len(violations) == 0), violations
