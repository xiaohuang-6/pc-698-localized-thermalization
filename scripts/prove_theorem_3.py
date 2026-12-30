"""Theorem 3: Linear vanishing asymptotics of local 4-wave connectivity <p_4(Omega)>,
fixed-window vs physical Chirikov criterion, finite-N giant-component / band-escape scaling,
and a heuristic conjecture (NOT a proved theorem) on truncated 1D cut-barrier non-percolation.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.enforce_no_optimize()

import flint  # noqa: E402
import numpy as np  # noqa: E402
import sympy as sp  # noqa: E402

flint.ctx.dps = common.ARB_DPS


class UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def symbolic_asymptotics() -> dict:
    """Verify exact integral/tail identities for linear <p_4(Omega)> law and 1D cut-barrier cluster tail."""
    om, f0, A0, q_cut, N = sp.symbols("Omega f_0 A_0 q_cut N", positive=True)
    # 1. For smooth detuning density f(Delta) near 0: int_{-Omega}^{Omega} f(0) dDelta / Omega = 2 f(0).
    d_sym = sp.Symbol("Delta", real=True)
    val = sp.simplify(sp.integrate(f0 * A0, (d_sym, -om, om)) / om)
    assert val == 2 * f0 * A0

    # 2. Expected isolated-mode probability under Poisson local degree lambda = c_deg * Omega:
    c_deg = sp.Symbol("c_deg", positive=True)
    p_iso = sp.exp(-c_deg * om)
    series_iso = sp.series(p_iso, om, 0, 3).removeO()
    assert sp.simplify(series_iso - (1 - c_deg * om + c_deg**2 * om**2 / 2)) == 0

    # 3. Toy independent-block model (motivational for the heuristic conjecture ONLY):
    #    IF independent disjoint blocks of length L failed to contain any active edge with probability q > 0,
    #    then P(max cluster length >= M*L) <= (N/L)*(1-q)^M, giving M*L/N -> 0 as N -> inf.
    #    NOTE: Exact eigenmodes depend globally on all masses, so this independence does NOT hold strictly!
    L_blk, eps_val = sp.symbols("L epsilon", positive=True)
    char_frac = (L_blk * sp.log(N / L_blk) / (-sp.log(1 - eps_val))) / N
    assert sp.limit(char_frac, N, sp.oo) == 0

    # 4. Single-particle local-spectrum separation between a pure heavy block (m in [1.48, 1.50])
    #    and a pure light block (m in [0.50, 0.52]) at b=3.
    #    NOTE: Disjoint single-particle spectra do NOT rule out every 2<->2 cross-island match
    #    (e.g. w_H1 + w_L1 = w_H2 + w_L2); excluding those requires spatial overlap bounds across the barrier.
    b_val = sp.Integer(3)
    w_heavy_max = sp.sqrt((b_val + 4) / sp.Rational(148, 100))
    w_light_min = sp.sqrt(b_val / sp.Rational(52, 100))
    assert sp.simplify(w_light_min**2 - w_heavy_max**2) > 0

    return {
        "linear_slope_factor": str(val),
        "p_iso_taylor": str(series_iso),
        "toy_independent_block_max_cluster_over_N_limit": "0",
        "heavy_light_island_local_gap_sq": float(sp.N(w_light_min**2 - w_heavy_max**2)),
        "heavy_island_w_max": float(sp.N(w_heavy_max)),
        "light_island_w_min": float(sp.N(w_light_min)),
        "cut_barrier_status": "conjecture_only",
        "cut_barrier_gaps": [
            "Global eigenmodes depend on all N masses, so disjoint-block blocking events are not strictly independent.",
            "Disjoint single-particle heavy/light block spectra do not forbid cross-island 2<->2 frequency matches w_H1+w_L1=w_H2+w_L2 without also bounding global spatial overlap |A| across the barrier.",
        ],
        "sympy_identities_verified": 4,
    }


def analyze_4wave_network_small(n: int, b: float, dm: float, seed: int, omegas: list[float],
                                 g_vals: list[float], tau: float = 1e-6) -> dict:
    """Exact enumeration of 2<->2 quasi-resonances on N sites (no spatial pruning) for exact cross-check.

    Uses matrix-free fast overlap screening: for mode pairs (k1, k2) and (k3, k4), only pairs with spatial
    overlap sum_j |u_j^{k1} u_j^{k2}|^2 >= tau^2 can exceed |A| > tau.
    """
    masses = common.generate_masses(n, dm, seed)
    omega, u = common.harmonic_eigen(masses, b)
    k10 = max(1, n // 10)
    # Build weighted eigenvector matrix v_j^k = u_j^k / (sqrt(m_j) * omega_k^{1/2}).
    # Then A_fu(k1,k2,k3,k4) = 0.25 * sum_j v_j^{k1} v_j^{k2} v_j^{k3} v_j^{k4}!
    inv_sqw = 1.0 / np.sqrt(omega)
    inv_sqm = 1.0 / np.sqrt(masses)
    v = u * (inv_sqm[:, None] * inv_sqw[None, :])  # (N, N)
    # Precompute pair-sum arrays s_{a,b} = omega[a] + omega[b] for all a <= b (distinct pairs? Include a==b too!).
    pairs_a = []
    pairs_b = []
    pair_sum = []
    for a in range(n):
        for b_idx in range(a, n):
            pairs_a.append(a)
            pairs_b.append(b_idx)
            pair_sum.append(omega[a] + omega[b_idx])
    pairs_a = np.array(pairs_a, dtype=np.int32)
    pairs_b = np.array(pairs_b, dtype=np.int32)
    pair_sum = np.array(pair_sum, dtype=np.float64)
    order = np.argsort(pair_sum)
    pairs_a = pairs_a[order]
    pairs_b = pairs_b[order]
    pair_sum = pair_sum[order]
    # Precompute spatial pair products P[p, j] = v[j, a] * v[j, b] only for pairs with max|P| > 1e-8?
    # For N=64, len(pairs) = 2080, 2080 * 64 * 8 = 1 MB! Tiny!
    P = (v[:, pairs_a] * v[:, pairs_b]).T  # (M, N)
    M = len(pair_sum)

    # Scan with max_om = max(omegas) to collect ALL candidate 2<->2 quadruples (excluding trivial {a,b}=={c,d}).
    max_om = max(omegas)
    quad_dw = []
    quad_absA = []
    quad_k1 = []
    quad_k2 = []
    quad_k3 = []
    quad_k4 = []

    right = 0
    for i in range(M):
        if right < i + 1:
            right = i + 1
        limit = pair_sum[i] + max_om
        while right < M and pair_sum[right] < limit:
            right += 1
        if right <= i + 1:
            continue
        js = np.arange(i + 1, right)
        # Compute exact A_fu(a,b,c,d) = 0.25 * P[i] . P[js]
        ov = 0.25 * (P[js] @ P[i])
        # Exclude trivial identity pairs (already guaranteed since j > i and a<=b, c<=d).
        abs_ov = np.abs(ov)
        keep = abs_ov > tau
        if not np.any(keep):
            continue
        js_k = js[keep]
        abs_ov_k = abs_ov[keep]
        dw_k = pair_sum[js_k] - pair_sum[i]
        quad_dw.append(dw_k)
        quad_absA.append(abs_ov_k)
        quad_k1.append(np.full(len(js_k), pairs_a[i], dtype=np.int32))
        quad_k2.append(np.full(len(js_k), pairs_b[i], dtype=np.int32))
        quad_k3.append(pairs_a[js_k])
        quad_k4.append(pairs_b[js_k])

    if quad_dw:
        dw_arr = np.concatenate(quad_dw)
        A_arr = np.concatenate(quad_absA)
        k1_arr = np.concatenate(quad_k1)
        k2_arr = np.concatenate(quad_k2)
        k3_arr = np.concatenate(quad_k3)
        k4_arr = np.concatenate(quad_k4)
    else:
        dw_arr = np.empty(0)
        A_arr = np.empty(0)
        k1_arr = k2_arr = k3_arr = k4_arr = np.empty(0, dtype=np.int32)

    # Compute fixed-window proxy metrics for each Omega.
    om_results = []
    for Om in omegas:
        mask = dw_arr < Om
        # Unordered unique-quadruple connectivity proxy p4_unord(k):
        p4_vec = np.zeros(n, dtype=np.float64)
        uf = UnionFind(n)
        idx = np.nonzero(mask)[0]
        for q_idx in idx:
            a, b_i, c, d = int(k1_arr[q_idx]), int(k2_arr[q_idx]), int(k3_arr[q_idx]), int(k4_arr[q_idx])
            val = float(A_arr[q_idx])
            # Count unique modes (multiplicity-1 contribution to each participating mode's local sum).
            modes = {a, b_i, c, d}
            for m_id in modes:
                p4_vec[m_id] += val
            uf.union(a, b_i)
            uf.union(a, c)
            uf.union(a, d)
        max_comp = max(uf.size[uf.find(x)] for x in range(n))
        low_roots = {uf.find(x) for x in range(k10)}
        upper_reached = sum(1 for x in range(k10, n) if uf.find(x) in low_roots)
        n_iso = int(np.sum(p4_vec == 0.0))
        mean_p4 = float(np.mean(p4_vec))
        om_results.append({
            "Omega": Om,
            "n_quads": int(len(idx)),
            "p4_mean": mean_p4,
            "p4_mean_over_Omega": mean_p4 / Om,
            "frac_isolated": n_iso / n,
            "S_max_over_N": max_comp / n,
            "upper90_reachable_frac": upper_reached / (n - k10),
        })

    # Compute physical Chirikov metrics |dw| < g * |A_fu| (using exact mode-dependent coupling!).
    g_results = []
    for g in g_vals:
        mask = dw_arr < (g * A_arr)
        uf = UnionFind(n)
        deg = np.zeros(n, dtype=np.int32)
        idx = np.nonzero(mask)[0]
        for q_idx in idx:
            a, b_i, c, d = int(k1_arr[q_idx]), int(k2_arr[q_idx]), int(k3_arr[q_idx]), int(k4_arr[q_idx])
            for m_id in {a, b_i, c, d}:
                deg[m_id] += 1
            uf.union(a, b_i)
            uf.union(a, c)
            uf.union(a, d)
        max_comp = max(uf.size[uf.find(x)] for x in range(n))
        low_roots = {uf.find(x) for x in range(k10)}
        upper_reached = sum(1 for x in range(k10, n) if uf.find(x) in low_roots)
        g_results.append({
            "g": g,
            "n_chirikov_quads": int(len(idx)),
            "frac_isolated": int(np.sum(deg == 0)) / n,
            "S_max_over_N": max_comp / n,
            "upper90_reachable_frac": upper_reached / (n - k10),
        })

    return {
        "N": n,
        "b": b,
        "delta_m": dm,
        "seed": seed,
        "tau": tau,
        "omega_scan": om_results,
        "chirikov_scan": g_results,
    }


def main() -> None:
    sym = symbolic_asymptotics()
    omegas = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]
    g_vals = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1]

    # Exact Python enumeration on N=64 for dm=0.0, 0.4, 0.5, 0.6 and N=96 for dm=0.5 (plus N=128 in C++17!).
    runs = []
    for dm in [0.0, 0.4, 0.5, 0.6]:
        r = analyze_4wave_network_small(64, 3.0, dm, 300000 + int(dm * 1000) * 100 + 64, omegas, g_vals)
        runs.append(r)
    runs.append(analyze_4wave_network_small(96, 3.0, 0.5, 300000 + 50000 + 96, omegas, g_vals))

    # Extract linear slope constancy check for (b=3, dm=0.5, N=64 & N=96).
    r64_05 = [r for r in runs if r["N"] == 64 and r["delta_m"] == 0.5][0]
    r96_05 = [r for r in runs if r["N"] == 96 and r["delta_m"] == 0.5][0]
    r64_00 = [r for r in runs if r["N"] == 64 and r["delta_m"] == 0.0][0]
    slopes_05_64 = [x["p4_mean_over_Omega"] for x in r64_05["omega_scan"] if x["Omega"] <= 1e-2]
    slopes_05_96 = [x["p4_mean_over_Omega"] for x in r96_05["omega_scan"] if x["Omega"] <= 1e-2]
    slopes_00_64 = [x["p4_mean_over_Omega"] for x in r64_00["omega_scan"] if x["Omega"] <= 1e-2]

    # Verify N=64 localized exact 2<->2 numbers also match C++17 in verify.sh!
    # Quick exact check on N=32, dm=0.5 for bit-level C++17 cross-check.
    r32 = analyze_4wave_network_small(32, 3.0, 0.5, 303205, [1e-3, 1e-2], [1e-2, 1e-1])

    out = {
        "theorem": "T3_p4_asymptotics_chirikov_and_cut_barrier_conjecture",
        "symbolic": sym,
        "exact_python_scans": runs,
        "n32_crosscheck": r32,
        "linearity_and_size_summary": {
            "dm05_N64_p4_over_Omega_le_1e2": slopes_05_64,
            "dm05_N96_p4_over_Omega_le_1e2": slopes_05_96,
            "dm00_N64_p4_over_Omega_le_1e2": slopes_00_64,
            "dm05_N64_ratio_max_min": max(slopes_05_64) / min(slopes_05_64),
            "dm05_N96_ratio_N96_over_N64_at_1e3": (
                [x["p4_mean"] for x in r96_05["omega_scan"] if x["Omega"] == 1e-3][0]
                / [x["p4_mean"] for x in r64_05["omega_scan"] if x["Omega"] == 1e-3][0]
            ),
        },
        "verify_key_numbers": {
            "n32_p4_mean_Om1e2": [x["p4_mean"] for x in r32["omega_scan"] if x["Omega"] == 1e-2][0],
            "n32_S_max_Om1e2": [x["S_max_over_N"] for x in r32["omega_scan"] if x["Omega"] == 1e-2][0],
            "dm05_N96_p4_over_Om_1e3": [x["p4_mean_over_Omega"] for x in r96_05["omega_scan"] if x["Omega"] == 1e-3][0],
            "dm05_N96_S_max_1e4": [x["S_max_over_N"] for x in r96_05["omega_scan"] if x["Omega"] == 1e-4][0],
            "dm05_N96_S_max_1e2": [x["S_max_over_N"] for x in r96_05["omega_scan"] if x["Omega"] == 1e-2][0],
        },
    }
    common.write_json_deterministic(common.DATA_DIR / "results_t3.json", out)
    print(f"T3 OK | dm05 N96 p4/Om(1e-3)={out['verify_key_numbers']['dm05_N96_p4_over_Om_1e3']:.4f} "
          f"| S_max(1e-4)={out['verify_key_numbers']['dm05_N96_S_max_1e4']:.4f} "
          f"| S_max(1e-2)={out['verify_key_numbers']['dm05_N96_S_max_1e2']:.4f}")


if __name__ == "__main__":
    main()
