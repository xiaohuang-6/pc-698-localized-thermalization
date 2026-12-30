"""Theorem 4: Fixed-cutoff Lie-series bad-cluster decomposition (NO g^{-2} or g^{-(R+1)} lower bound
claimed — withdrawn because f_bad(delta, tau=g) is not controlled uniformly as g -> 0), empirical
low-10% mode fraction in cross-band bad clusters at fixed tau = 1e-4, and 80-dps Arb analysis
distinguishing super-polynomial persistence T(g) >> g^{-n} (e.g. De Roeck-Huveneers-Prosniak
2025 Theorem 1) from a genuine positive thermalization threshold g_c > 0.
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


def symbolic_leakage_bound() -> dict:
    """Verify algebraic structure of the order-R bad-cluster canonical energy-leakage bound
    and the super-polynomial vs threshold envelope comparison.
    """
    g, delta, tau, t, C_osc, C_rem, C_tail, C_bad, eta = sp.symbols(
        "g delta tau t C_osc C_rem C_tail C_bad eta", positive=True
    )
    # 1. Fixed-cutoff (delta > 0, tau > 0) algebraic R=1 decomposition:
    #    Let B(delta, tau) be the union of modes involved in any 4-wave tuple with |Delta| < delta and |A| > tau.
    #    Formally, at fixed cutoffs (conditional on a uniform local-amplitude bound):
    #      f_upper(t) <= f_bad_low10(delta, tau) + C_osc * (g / delta) + C_tail * g * tau * t + C_rem * (g^2 / delta) * t.
    #    WITHDRAWN LOWER BOUNDS: We do NOT prove that f_bad_low10(delta, tau=g) <= eta/4 uniformly as g -> 0
    #    (at fixed delta > 0, candidate triples with |A| > tau grow as ~(ln(1/tau))^3 -> inf as tau -> 0),
    #    nor do we prove uniform non-percolation across all coupled orders R. Therefore NO T_eta(g) >= c_1 g^{-2}
    #    or T_eta^{(R)}(g) >= c_R g^{-(R+1)} bound is claimed here.
    bound_R1 = C_bad * delta + C_osc * g / delta + C_tail * g * tau * t + C_rem * g**2 / delta * t
    sub_R1 = sp.simplify(bound_R1.subs({tau: g}))
    assert sp.simplify(sub_R1 - (C_bad * delta + C_osc * g / delta + (C_tail + C_rem / delta) * g**2 * t)) == 0

    # 2. Comparison with De Roeck-Huveneers-Prosniak (2025) Theorem 1 equilibrium bound:
    #      C_k(t) <= C_n * (lambda^{c_n} + (lambda^n t)^2)  =>  T(lambda) >= c_n' * lambda^{-n} for all n >= 1.
    #    Optimal-order envelope for model coefficient c_R = (R / A)^{-R} (Gevrey/factorial growth):
    #      max_{R >= 1} (A / (R * g))^R = exp(A / (e * g))!
    #    Verify exact stationary point of h(R) = R * ln(A / (R * g))!
    R_s, A_s = sp.symbols("R A", positive=True)
    h_expr = R_s * sp.log(A_s / (R_s * g))
    dh = sp.simplify(sp.diff(h_expr, R_s))
    R_star = sp.simplify(sp.solve(sp.Eq(dh, 0), R_s)[0])
    h_star = sp.simplify(h_expr.subs(R_s, R_star))
    assert sp.simplify(R_star - A_s / (sp.E * g)) == 0
    assert sp.simplify(h_star - A_s / (sp.E * g)) == 0
    # Second derivative -1/R < 0 confirms unique global maximum!
    assert sp.simplify(sp.diff(h_expr, R_s, 2) + 1 / R_s) == 0

    # 3. For logarithmic/Basko-like factorial growth c_R = (R! / A^R)^{-2} -> wait: in 1D with c_R = R^{-alpha R}:
    #    max_R R * (ln(1/g) - alpha ln R) -> R* = e^{-1} g^{-1/alpha}, giving stretched exponential exp(alpha * e^{-1} * g^{-1/alpha})!
    alpha_s = sp.symbols("alpha", positive=True)
    h_gev = R_s * (sp.log(A_s / g) - alpha_s * sp.log(R_s))
    R_gev = sp.simplify(sp.solve(sp.Eq(sp.diff(h_gev, R_s), 0), R_s)[0])
    h_gev_star = sp.simplify(h_gev.subs(R_s, R_gev))
    assert sp.simplify(R_gev - (A_s / g) ** (1 / alpha_s) / sp.E) == 0
    assert sp.simplify(h_gev_star - alpha_s * (A_s / g) ** (1 / alpha_s) / sp.E) == 0

    # 4. Crucial mathematical fact: BOTH exp(c/g) AND exp(c/g^{1/alpha}) AND (1/g)^{c ln(1/g)} satisfy
    #    lim_{g->0+} g^n * T(g) = +inf for EVERY n >= 1, YET stay FINITE for every g > 0!
    return {
        "R1_substituted_bound": str(sub_R1),
        "gevrey1_R_star": str(R_star),
        "gevrey1_log_T_LB": str(h_star),
        "gevrey_alpha_R_star": str(R_gev),
        "gevrey_alpha_log_T_LB": str(h_gev_star),
        "sympy_identities_verified": 5,
    }


def measure_bad_cluster_stats(n: int = 64, dm: float = 0.5, b: float = 3.0, n_real: int = 8) -> dict:
    """Directly measure exact R=1 (4-wave) bad-mode fraction f_bad(delta, tau), bad-band initial
    energy fraction f_bad_low10(delta, tau), and bad-cluster size distribution on N=64 ensembles.
    """
    deltas = [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2]
    tau = 1e-4
    # Precompute all candidate 2<->2 tuples with |A_fu| > tau and |dw| < max(deltas) across realizations.
    per_delta = {
        d: {"bad_frac": [], "bad_low10_frac": [], "max_cluster_over_N": [], "mean_cluster": [], "n_cross_clusters": []}
        for d in deltas
    }
    max_d = max(deltas)
    for r_i in range(n_real):
        masses = common.generate_masses(n, dm, 400000 + r_i * 1000 + n)
        omega, u = common.harmonic_eigen(masses, b)
        k10 = max(1, n // 10)
        inv_sqw = 1.0 / np.sqrt(omega)
        inv_sqm = 1.0 / np.sqrt(masses)
        v = u * (inv_sqm[:, None] * inv_sqw[None, :])
        pa = []
        pb = []
        ps = []
        for a in range(n):
            for bi in range(a, n):
                pa.append(a)
                pb.append(bi)
                ps.append(omega[a] + omega[bi])
        pa = np.array(pa, dtype=np.int32)
        pb = np.array(pb, dtype=np.int32)
        ps = np.array(ps, dtype=np.float64)
        ord_i = np.argsort(ps)
        pa, pb, ps = pa[ord_i], pb[ord_i], ps[ord_i]
        P = (v[:, pa] * v[:, pb]).T
        M = len(ps)
        dw_list, k1_l, k2_l, k3_l, k4_l = [], [], [], [], []
        right = 0
        for i in range(M):
            if right < i + 1:
                right = i + 1
            lim = ps[i] + max_d
            while right < M and ps[right] < lim:
                right += 1
            if right <= i + 1:
                continue
            js = np.arange(i + 1, right)
            ov = np.abs(0.25 * (P[js] @ P[i]))
            keep = ov > tau
            if not np.any(keep):
                continue
            jk = js[keep]
            dw_list.append(ps[jk] - ps[i])
            k1_l.append(np.full(len(jk), pa[i], dtype=np.int32))
            k2_l.append(np.full(len(jk), pb[i], dtype=np.int32))
            k3_l.append(pa[jk])
            k4_l.append(pb[jk])
        if dw_list:
            dw_a = np.concatenate(dw_list)
            k1a, k2a, k3a, k4a = np.concatenate(k1_l), np.concatenate(k2_l), np.concatenate(k3_l), np.concatenate(k4_l)
        else:
            dw_a = np.empty(0)
            k1a = k2a = k3a = k4a = np.empty(0, dtype=np.int32)

        for d in deltas:
            idx = np.nonzero(dw_a < d)[0]
            uf = UnionFind(n)
            bad = np.zeros(n, dtype=bool)
            for q in idx:
                a, b_i, c, dd = int(k1a[q]), int(k2a[q]), int(k3a[q]), int(k4a[q])
                bad[a] = bad[b_i] = bad[c] = bad[dd] = True
                uf.union(a, b_i)
                uf.union(a, c)
                uf.union(a, dd)
            # Energy fraction in clusters that intersect B_{0.1} and also contain at least one upper-90% mode!
            roots_cross = set()
            roots_bad = set()
            for x in range(n):
                if bad[x]:
                    roots_bad.add(uf.find(x))
            comp_has_low = {rt: False for rt in roots_bad}
            comp_has_high = {rt: False for rt in roots_bad}
            for x in range(n):
                if bad[x]:
                    rt = uf.find(x)
                    if x < k10:
                        comp_has_low[rt] = True
                    else:
                        comp_has_high[rt] = True
            for rt in roots_bad:
                if comp_has_low[rt] and comp_has_high[rt]:
                    roots_cross.add(rt)
            low_in_cross = sum(1 for x in range(k10) if bad[x] and uf.find(x) in roots_cross)
            sizes_bad = [uf.size[rt] for rt in roots_bad]
            per_delta[d]["bad_frac"].append(float(np.mean(bad)))
            # Energy fraction of total system energy (since lowest 10% carries ALL energy, low_in_cross / k10!).
            per_delta[d]["bad_low10_frac"].append(low_in_cross / k10)
            per_delta[d]["max_cluster_over_N"].append((max(sizes_bad) if sizes_bad else 0) / n)
            per_delta[d]["mean_cluster"].append(float(np.mean(sizes_bad)) if sizes_bad else 0.0)
            per_delta[d]["n_cross_clusters"].append(len(roots_cross))

    rows = []
    for d in deltas:
        st = per_delta[d]
        rows.append({
            "delta": d,
            "tau": tau,
            "bad_mode_frac_mean": float(np.mean(st["bad_frac"])),
            "bad_mode_frac_std": float(np.std(st["bad_frac"])),
            "frac_low10_in_cross_bad_clusters_mean": float(np.mean(st["bad_low10_frac"])),
            "frac_low10_in_cross_bad_clusters_max": float(np.max(st["bad_low10_frac"])),
            "max_bad_cluster_over_N_mean": float(np.mean(st["max_cluster_over_N"])),
            "mean_bad_cluster_size": float(np.mean(st["mean_cluster"])),
            "mean_n_cross_clusters": float(np.mean(st["n_cross_clusters"])),
        })
    return {"N": n, "b": b, "delta_m": dm, "tau": tau, "n_realizations": n_real, "rows": rows}


def arb_superpoly_vs_powerlaw() -> dict:
    """80-dps Arb comparison of power-law regimes g^{-2}, g^{-4}, g^{-6}, g^{-8} against
    super-polynomial growth models exp(c/g) and exp(c / g^{1/2}) and (1/g)^{c ln(1/g)}.
    """
    g_list = ["1e-1", "3e-2", "1e-2", "3e-3", "1e-3", "3e-4", "1e-4"]
    rows = []
    c_exp1 = flint.arb("0.08")
    c_exp_half = flint.arb("1.0")
    c_log = flint.arb("0.5")
    for gs in g_list:
        g = flint.arb(gs)
        inv_g = flint.arb(1) / g
        ln_inv_g = inv_g.log()
        # Note: compute log10(T) cleanly via ln(T) / ln(10) (avoiding missing arb.log10!).
        ln10 = flint.arb(10).log()
        rows.append({
            "g": float(gs),
            "log10_g_m2": float(2 * ln_inv_g / ln10),
            "log10_g_m4": float(4 * ln_inv_g / ln10),
            "log10_g_m6": float(6 * ln_inv_g / ln10),
            "log10_g_m8": float(8 * ln_inv_g / ln10),
            "log10_exp_0p08_over_g": float((c_exp1 * inv_g) / ln10),
            "log10_exp_1_over_sqrtg": float((c_exp_half * inv_g.sqrt()) / ln10),
            "log10_lognormal_inv_g": float((c_log * ln_inv_g * ln_inv_g) / ln10),
            # Effective local exponent gamma(g) = -d ln T / d ln g:
            "eff_exp_exp_0p08_over_g": float(c_exp1 * inv_g),
            "eff_exp_exp_1_over_sqrtg": float(flint.arb("0.5") * c_exp_half * inv_g.sqrt()),
            "eff_exp_lognormal": float(2 * c_log * ln_inv_g),
        })
    # Verify crossover points in 80-dps Arb: for exp(0.5/sqrt(g)), gamma(g) = 0.25 / sqrt(g) hits 2,4,6,8 at:
    # Actually for exp(1/sqrt(g)), gamma(g) = 0.5 / sqrt(g) hits m at g = (0.5/m)^2!
    cross = {}
    for m in (2, 4, 6, 8):
        g_cross = (flint.arb("0.5") / flint.arb(m)) ** 2
        cross[f"gamma_{m}"] = float(g_cross)
    # Verify exact ratio: for exp(c / g^{1/alpha}), g_{m}/g_{m+2} = ((m+2)/m)^alpha.
    # For alpha = 2: g_4 / g_6 = (6/4)^2 = 2.25; g_6 / g_8 = (8/6)^2 = 16/9 = 1.777777...
    assert abs(cross["gamma_4"] / cross["gamma_6"] - 2.25) < 1e-14
    assert abs(cross["gamma_6"] / cross["gamma_8"] - 16.0 / 9.0) < 1e-14

    return {
        "rows": rows,
        "crossover_g_for_exp_inv_sqrtg": cross,
        "ratio_g4_over_g6_alpha2": 2.25,
        "ratio_g6_over_g8_alpha2": 16.0 / 9.0,
        "note": (
            "All three super-polynomial templates (exponential, stretched-exponential, log-normal) "
            "produce successive effective exponents m = 2, 4, 6, 8, ... as g decreases, yet remain "
            "finite for every g > 0 — demonstrating mathematically that observing m = 2 -> 4 -> 6 "
            "cannot distinguish super-polynomial asymptotic localization from a finite threshold g_c > 0."
        ),
    }


def main() -> None:
    sym = symbolic_leakage_bound()
    bad_stats = measure_bad_cluster_stats(n=64, dm=0.5, b=3.0, n_real=8)
    arb_env = arb_superpoly_vs_powerlaw()

    # Verify monotonicity of bad_mode_frac in delta.
    bf = [r["bad_mode_frac_mean"] for r in bad_stats["rows"]]
    assert all(bf[i] <= bf[i + 1] + 1e-12 for i in range(len(bf) - 1))

    # Extract delta at which fixed-tau (1e-4) fraction of low-10% modes in cross-band bad clusters <= 0.05.
    d_5pct = [r["delta"] for r in bad_stats["rows"] if r["frac_low10_in_cross_bad_clusters_mean"] <= 0.05]
    max_d_5pct = max(d_5pct) if d_5pct else None

    out = {
        "theorem": "T4_fixed_cutoff_bad_clusters_and_superpoly_templates",
        "arb_dps": common.ARB_DPS,
        "symbolic": sym,
        "bad_cluster_R1_ensemble": bad_stats,
        "superpoly_vs_powerlaw_arb": arb_env,
        "verify_key_numbers": {
            "bad_frac_delta_1e4": [r["bad_mode_frac_mean"] for r in bad_stats["rows"] if r["delta"] == 1e-4][0],
            "bad_frac_delta_1e3": [r["bad_mode_frac_mean"] for r in bad_stats["rows"] if r["delta"] == 1e-3][0],
            "bad_frac_delta_1e2": [r["bad_mode_frac_mean"] for r in bad_stats["rows"] if r["delta"] == 1e-2][0],
            "low10_cross_bad_frac_delta_1e4": [r["frac_low10_in_cross_bad_clusters_mean"] for r in bad_stats["rows"] if r["delta"] == 1e-4][0],
            "max_delta_for_5pct_low10_cross_bad_tau_1e4": max_d_5pct,
            "g_cross_gamma6_exp_inv_sqrtg": arb_env["crossover_g_for_exp_inv_sqrtg"]["gamma_6"],
            "g_cross_gamma8_exp_inv_sqrtg": arb_env["crossover_g_for_exp_inv_sqrtg"]["gamma_8"],
        },
        "honest_caveats": [
            "WITHDRAWN: No T_eta(g) >= c_1 g^{-2} or T_eta^{(R)}(g) >= c_R g^{-(R+1)} lower bound is claimed, because we do not prove that f_bad(delta, tau=g) stays below eta/4 uniformly as tau = g -> 0 (at fixed delta > 0, candidate triples with |A| > tau grow as ~(ln(1/tau))^3 -> inf).",
            "The bad-cluster table reports only the empirical fraction of low-10% modes lying in cross-band bad clusters at fixed tau = 1e-4 (N = 64, 8 realizations), NOT a rigorous leaked-energy bound as g -> 0.",
            "Any finite-order Lie-series energy bound outside Gibbs equilibrium also requires uniform local-amplitude control.",
            "De Roeck-Huveneers-Prosniak (2025, arXiv:2308.11243v2, Theorem 1) prove unconditional super-polynomial persistence for the invariant Gibbs equilibrium measure on the random-frequency Klein-Gordon model, not the out-of-equilibrium lowest-10% random-phase PC-698 protocol.",
            "Super-polynomial lower bounds T(g) >> g^{-n} do NOT prove a positive threshold g_c > 0; both questions remain open in the thermodynamic limit N -> inf, t -> inf.",
        ],
    }
    common.write_json_deterministic(common.DATA_DIR / "results_t4.json", out)
    print(f"T4 OK | bad_frac(1e-4)={out['verify_key_numbers']['bad_frac_delta_1e4']:.4f} "
          f"| bad_frac(1e-3)={out['verify_key_numbers']['bad_frac_delta_1e3']:.4f} "
          f"| low10_cross_bad(1e-4)={out['verify_key_numbers']['low10_cross_bad_frac_delta_1e4']:.4f} "
          f"| max_d_5pct={max_d_5pct}")


if __name__ == "__main__":
    main()
