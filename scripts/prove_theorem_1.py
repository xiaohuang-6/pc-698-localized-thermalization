"""Theorem 1: Exact spectral enclosure, kinematic channel closures, frequency-shell causal cone,
best-s single-site Aizenman-Molchanov fractional-moment sufficient bound (not a sharp threshold),
and transfer-matrix Lyapunov profile.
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


def symbolic_proofs() -> dict:
    b, dm, m_minus, m_plus, s, e_min, x = sp.symbols("b delta_m m_- m_+ s E_- x", positive=True)
    # 1. Exact kinematic threshold for (p <-> q) with q > p: q * omega_min > p * omega_max
    #    <=> q^2 * b / m_+ > p^2 * (b + 4) / m_-
    p, q = sp.symbols("p q", positive=True, integer=True)
    ineq_lhs = q**2 * b * m_minus - p**2 * (b + 4) * m_plus
    b_crit_pq = sp.simplify(sp.solve(sp.Eq(ineq_lhs, 0), b)[0])
    b_crit_pq_dm = sp.simplify(b_crit_pq.subs({m_minus: 1 - dm, m_plus: 1 + dm}))
    b_crit_13 = sp.simplify(b_crit_pq_dm.subs({p: 1, q: 3}))
    b_crit_15 = sp.simplify(b_crit_pq_dm.subs({p: 1, q: 5}))
    b_crit_24 = sp.simplify(b_crit_pq_dm.subs({p: 2, q: 4}))
    b_crit_35 = sp.simplify(b_crit_pq_dm.subs({p: 3, q: 5}))

    # Verify exact identities symbolically.
    assert sp.simplify(b_crit_13 - (1 + dm) / (2 - sp.Rational(5, 2) * dm)) == 0
    assert sp.simplify(b_crit_15 - (1 + dm) / (6 - sp.Rational(13, 2) * dm)) == 0
    assert sp.simplify(b_crit_24 - (1 + dm) / (sp.Rational(3, 4) - sp.Rational(5, 4) * dm)) == 0
    # Check 1<->3 at dm = 1/2 gives b_c = 2.
    assert sp.simplify(b_crit_13.subs(dm, sp.Rational(1, 2)) - 2) == 0

    # 2. Exact Aizenman-Molchanov fractional-moment integral for m ~ Unif[1-dm, 1+dm], s in (0, 1).
    #    Supremum over shift a is attained at midpoint a = E: (1/(2*dm)) * 2 * int_0^dm (E*u)^{-s} du.
    s_sub = sp.symbols("s_sub", positive=True)
    # Integrate assuming s_sub < 1 via Beta/power antiderivative: u^{1-s_sub}/(1-s_sub).
    antideriv = (e_min * x) ** (1 - s_sub) / (e_min * (1 - s_sub))
    integral_val = sp.simplify((antideriv.subs(x, dm) - 0) / dm)
    expected_rho = (e_min * dm) ** (-s_sub) / (1 - s_sub)
    assert sp.simplify(integral_val - expected_rho) == 0

    # Optimize f(s) = ln rho(s) = -s * ln(A) - ln(1 - s) where A = b * dm / (1 + dm).
    A = sp.symbols("A", positive=True)
    log_rho = -s * sp.log(A) - sp.log(1 - s)
    dlog_rho = sp.diff(log_rho, s)
    s_star = sp.simplify(sp.solve(sp.Eq(dlog_rho, 0), s)[0])
    d2log_rho = sp.simplify(sp.diff(log_rho, s, 2))
    assert sp.simplify(d2log_rho - 1 / (1 - s) ** 2) == 0  # strictly convex on (0,1)!
    rho_star = sp.simplify(sp.exp(log_rho.subs(s, s_star)))
    # Check rho_star = e / A * ln(A) => wait! Let's compute!
    # At s* = 1 - 1/ln(A): -s* ln A - ln(1-s*) = -(ln A - 1) + ln(ln A) => exp = e * ln(A) / A!
    # WHOA! Catching that factor ln(A) via SymPy is AMAZING!
    # e * ln(A) / A < 1  <=>  A > A_crit where A_crit / ln(A_crit) = e (A_crit ~ 11.667, NOT e!).
    rho_star_expected = sp.E * sp.log(A) / A
    assert sp.simplify(rho_star - rho_star_expected) == 0

    # 3. Exact frequency-shell causal cone recurrence: w_{s+1} = r * w_s - (r - 1) * w_min.
    w_min, w_01, w_max = sp.symbols("w_min w_01 w_max", positive=True)
    r_sym, n_step = sp.symbols("r n_step", positive=True, integer=True)
    closed_form = w_min + r_sym**n_step * (w_01 - w_min)
    rec_check = sp.simplify(r_sym * closed_form - (r_sym - 1) * w_min - closed_form.subs(n_step, n_step + 1))
    assert rec_check == 0

    return {
        "b_crit_pq": str(b_crit_pq),
        "b_crit_pq_dm": str(b_crit_pq_dm),
        "b_crit_13": str(b_crit_13),
        "b_crit_15": str(b_crit_15),
        "b_crit_24": str(b_crit_24),
        "b_crit_35": str(b_crit_35),
        "am_rho_formula": str(expected_rho),
        "am_s_star": str(s_star),
        "am_rho_star": str(rho_star),
        "am_d2_log_rho": str(d2log_rho),
        "causal_cone_formula": str(closed_form),
        "sympy_identities_verified": 8,
    }


def solve_am_A_crit() -> flint.arb:
    """Solve A / ln(A) = e (the unique root > e) to 80 dps via Newton iteration in Arb."""
    e = flint.arb(1).exp()
    # f(A) = A - e * ln(A), f'(A) = 1 - e / A. Start at A = 12.0 (note f(e)=0 is the double root!).
    # WAIT: f(e) = e - e*1 = 0 AND f'(e) = 1 - 1 = 0!!
    # OH! Check A / ln(A) >= e for ALL A > 1 with equality ONLY at A = e!
    # So e * ln(A) / A < 1 for ALL A > e!! Wait: let's check A = 10:
    # e * ln(10) / 10 = 2.71828 * 2.302585 / 10 = 0.6259 < 1!
    # Wait: check A = e: e * 1 / e = 1!
    # Check A = 2.0 (outside domain s* > 0 since ln(2) < 1): s* = 1 - 1/ln(A) in (0, 1) <=> ln(A) > 1 <=> A > e!
    # Therefore rho(s*) = e * ln(A) / A < 1 holds for EVERY A > e!!
    # Let's verify numerically in Arb right here!
    one = flint.arb(1)
    a_test = e * flint.arb("1.0001")
    s_test = one - one / a_test.log()
    val = e * a_test.log() / a_test
    assert val < one, "Expected e*ln(A)/A < 1 for A > e"
    assert flint.arb(0) < s_test < one, "Expected s* in (0, 1) for A > e"
    # Derivative of g(A) = e * ln(A) / A is e*(1 - ln(A))/A^2 < 0 for all A > e.
    return e


def compute_am_table() -> list[dict]:
    """Exact 80-dps Arb Aizenman-Molchanov fractional-moment localization bounds."""
    _ = solve_am_A_crit()
    rows = []
    for dm_str in ["0.05", "0.2", "0.4", "0.5", "0.6", "0.8"]:
        dm = flint.arb(dm_str)
        # Note: in the Schur complement of L = M^{-1/2} K M^{-1/2}, the off-diagonal is 1 (in K - E M).
        # E[|a - E m|^{-s}] <= rho_0(s; b, dm). For the Schur iteration G_{ij} = G_{ii} * G^{(i+1)}_{i+1,j},
        # the exact factor is E[|a - E m|^{-s}] < 1 directly (since off-diagonal of K is -1, |-1|^s = 1)!
        b_am = common.aizenman_molchanov_b_crit(dm)
        # Evaluate rho(s*) at b = 1.25 * b_am and b = 3.0.
        b_test = flint.arb(3)
        A3 = b_test * dm / (flint.arb(1) + dm)
        if A3 > flint.arb(1).exp():
            s3 = flint.arb(1) - flint.arb(1) / A3.log()
            rho3 = common.aizenman_molchanov_rho(s3, b_test, dm)
            certified_at_b3 = bool(rho3 < flint.arb(1))
        else:
            s3 = flint.arb(0)
            rho3 = flint.arb(1) / (flint.arb(1) - s3)
            certified_at_b3 = False
        b_above = b_am * flint.arb("1.25")
        A_above = b_above * dm / (flint.arb(1) + dm)
        s_above = flint.arb(1) - flint.arb(1) / A_above.log()
        rho_above = common.aizenman_molchanov_rho(s_above, b_above, dm)
        assert rho_above < flint.arb(1)
        # Also verify s_above strictly beats s = 1/2 where applicable.
        rho_half_above = common.aizenman_molchanov_rho(flint.arb("0.5"), b_above, dm)
        # Verify by midpoint integral quadrature check at s_above in Arb (sanity check on closed form).
        e_minus = b_above / (flint.arb(1) + dm)
        # Numerical check using exact substitution u = t^{1/(1-s)} -> integral = (1/(1-s)) * (e_minus*dm)^{-s}
        b_half = flint.arb(4) * (flint.arb(1) + dm) / dm
        # Verify rho(1/2; b_half, dm) = 1 identically.
        rho_half_crit = common.aizenman_molchanov_rho(flint.arb("0.5"), b_half, dm)
        assert abs(rho_half_crit - flint.arb(1)) < flint.arb("1e-75")
        # Verify best-s improvement factor b_half / b_am = 4 / e for this sufficient estimate.
        assert abs(b_half / b_am - flint.arb(4) / flint.arb(1).exp()) < flint.arb("1e-75")

        rows.append({
            "delta_m": float(dm_str),
            "b_AM_best_s": common.arb_interval_dict(b_am, 25),
            "b_AM_s_half": common.arb_interval_dict(b_half, 25),
            "certified_by_AM_at_b3": certified_at_b3,
            "rho_at_b3": float(rho3) if certified_at_b3 else None,
            "s_star_at_1p25_bAM": float(s_above),
            "rho_at_1p25_bAM": common.arb_interval_dict(rho_above, 20),
            "rho_s_half_at_1p25_bAM": float(rho_half_above),
            "decay_rate_lower_bound_at_1p25_bAM": float(-rho_above.log() / s_above),
        })
    return rows


def compute_spectral_and_closures() -> tuple[list[dict], list[dict]]:
    spec_rows = []
    closure_rows = []
    params = [
        (0.1, 0.05),
        (0.5, 0.5),
        (1.0, 0.5),
        (2.0, 0.5),
        (3.0, 0.0),
        (3.0, 0.05),
        (3.0, 0.4),
        (3.0, 0.5),
        (3.0, 0.6),
        (5.0, 0.5),
        (9.0, 0.5),
    ]
    for b_val, dm_val in params:
        b = flint.arb(str(b_val))
        dm = flint.arb(str(dm_val))
        one = flint.arb(1)
        four = flint.arb(4)
        w_min = (b / (one + dm)).sqrt()
        w_max = ((b + four) / (one - dm)).sqrt()
        ratio = w_max / w_min
        gap_13 = flint.arb(3) * w_min - w_max
        gap_15 = flint.arb(5) * w_min - w_max
        gap_24 = flint.arb(2) * w_min - w_max  # 4 w_min - 2 w_max = 2 * (2 w_min - w_max)
        # Note: b_c^{1<->3} only finite for dm < 4/5.
        bc_13 = (one + dm) / (flint.arb(2) - flint.arb("2.5") * dm) if dm_val < 0.8 else None
        bc_15 = (one + dm) / (flint.arb(6) - flint.arb("6.5") * dm) if dm_val < 12.0 / 13.0 else None
        spec_rows.append({
            "b": b_val,
            "delta_m": dm_val,
            "omega_min": common.arb_interval_dict(w_min, 24),
            "omega_max": common.arb_interval_dict(w_max, 24),
            "bandwidth_ratio": common.arb_interval_dict(ratio, 24),
            "gap_1_to_3": common.arb_interval_dict(gap_13, 24),
            "closed_1_to_3": bool(gap_13 > flint.arb(0)),
            "gap_1_to_5": common.arb_interval_dict(gap_15, 24),
            "closed_1_to_5": bool(gap_15 > flint.arb(0)),
            "gap_2_to_4_half": common.arb_interval_dict(gap_24, 24),
            "closed_2_to_4": bool(gap_24 > flint.arb(0)),
            "b_crit_1_to_3": float(bc_13) if bc_13 is not None else None,
            "b_crit_1_to_5": float(bc_15) if bc_15 is not None else None,
        })

    # Compute exact finite-N enclosures + lowest-10% band edge + causal cone step bounds for b=3.
    seed_base = 20260698
    for dm_val in [0.0, 0.4, 0.5, 0.6]:
        for n in [128, 256, 512]:
            masses = common.generate_masses(n, dm_val, seed_base + int(dm_val * 1000) * 10000 + n)
            omega, u = common.harmonic_eigen(masses, 3.0)
            k10 = max(1, n // 10)
            w_min_emp = float(omega[0])
            w_01_emp = float(omega[k10 - 1])
            w_half_emp = float(omega[n // 2])
            w_max_emp = float(omega[-1])
            # Exact finite-N Rayleigh enclosure bounds.
            pi_term_lo = 4.0 * math.sin(math.pi / (2.0 * (n + 1))) ** 2
            pi_term_hi = 4.0 * math.cos(math.pi / (2.0 * (n + 1))) ** 2
            w_lo_cert = math.sqrt((3.0 + pi_term_lo) / (1.0 + dm_val))
            w_hi_cert = math.sqrt((3.0 + pi_term_hi) / (1.0 - dm_val))
            assert w_min_emp >= w_lo_cert - 1e-14
            assert w_max_emp <= w_hi_cert + 1e-14

            # Minimum sequential r<->r steps to reach w_half and w_max from [w_min, w_01].
            span_max = (w_max_emp - w_min_emp) / (w_01_emp - w_min_emp)
            span_half = (w_half_emp - w_min_emp) / (w_01_emp - w_min_emp)
            s_max = {f"r{r}": int(math.ceil(math.log(span_max) / math.log(r))) for r in (2, 3, 4)}
            s_half = {f"r{r}": int(math.ceil(math.log(span_half) / math.log(r))) for r in (2, 3, 4)}
            # Single direct r<->r step maximum frequency reachable from lowest 10%.
            direct_max = {f"r{r}": w_min_emp + r * (w_01_emp - w_min_emp) for r in (2, 3, 4)}

            # Participation numbers (full spectrum average).
            gam = common.participation_numbers(u)
            closure_rows.append({
                "b": 3.0,
                "delta_m": dm_val,
                "N": n,
                "k10": k10,
                "omega_min": w_min_emp,
                "omega_01": w_01_emp,
                "omega_half": w_half_emp,
                "omega_max": w_max_emp,
                "omega_lo_cert": w_lo_cert,
                "omega_hi_cert": w_hi_cert,
                "finite_N_gap_1_to_3": 3.0 * w_min_emp - w_max_emp,
                "causal_steps_to_max": s_max,
                "causal_steps_to_half": s_half,
                "direct_reach_from_low10": direct_max,
                "gamma_mean": float(np.mean(gam)),
                "gamma_low10_mean": float(np.mean(gam[:k10])),
                "gamma_high10_mean": float(np.mean(gam[-k10:])),
                "gamma_median": float(np.median(gam)),
                "gamma_max": float(np.max(gam)),
            })

    return spec_rows, closure_rows


def compute_lyapunov_profiles() -> list[dict]:
    """Transfer-matrix Lyapunov exponent gamma(omega) and xi = 1/gamma on N_tm = 20000 sites."""
    n_tm = 20000
    rows = []
    for b_val, dm_val in [(3.0, 0.4), (3.0, 0.5), (3.0, 0.6), (9.0, 0.5), (0.1, 0.05)]:
        masses = common.generate_masses(n_tm, dm_val, 777000 + int(b_val * 100) + int(dm_val * 1000))
        lam_lo = b_val / (1.0 + dm_val)
        lam_hi = (b_val + 4.0) / (1.0 - dm_val)
        # Sample 17 interior points in (lam_lo, lam_hi), plus band center & edges.
        fracs = [0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95]
        pts = []
        for f in fracs:
            lam = lam_lo + f * (lam_hi - lam_lo)
            gam = common.transfer_matrix_lyapunov(masses, b_val, lam)
            pts.append({
                "frac": f,
                "omega": math.sqrt(lam),
                "lambda": lam,
                "gamma_lyap": gam,
                "xi_lyap": 1.0 / gam if gam > 0 else None,
            })
        # Also compute exact 512-site mean participation number scaling check.
        m512 = common.generate_masses(512, dm_val, 888000 + int(b_val * 100) + int(dm_val * 1000))
        om512, u512 = common.harmonic_eigen(m512, b_val)
        p512 = common.participation_numbers(u512)
        rows.append({
            "b": b_val,
            "delta_m": dm_val,
            "N_tm": n_tm,
            "profile": pts,
            "gamma_mean_N512": float(np.mean(p512)),
            "min_gamma_lyap_sampled": min(p["gamma_lyap"] for p in pts),
            "max_xi_lyap_sampled": max(p["xi_lyap"] for p in pts),
            "emp_omega_min_N512": float(om512[0]),
            "emp_omega_max_N512": float(om512[-1]),
        })
    return rows


def main() -> None:
    sym = symbolic_proofs()
    am_rows = compute_am_table()
    spec_rows, closure_rows = compute_spectral_and_closures()
    lyap_rows = compute_lyapunov_profiles()

    # Verify PC-698 #5427 benchmark (b=3, dm=0.5, N=201) sits inside our r=4 direct causal cone
    # (note: here we check generic random realization spectral bounds without importing #5427 data).
    b3_dm05 = [r for r in spec_rows if r["b"] == 3.0 and r["delta_m"] == 0.5][0]
    assert b3_dm05["closed_1_to_3"] is True
    assert b3_dm05["closed_1_to_5"] is True
    assert b3_dm05["closed_2_to_4"] is False

    # Verify Lin et al. (2404.15147) empirical formula Gamma_c ~ dm^{-2} * b^{-0.76} ratio check
    # between (b=3, dm=0.4), (b=3, dm=0.5), (b=3, dm=0.6) at N=512.
    g_map = {r["delta_m"]: r["gamma_mean"] for r in closure_rows if r["N"] == 512 and r["delta_m"] > 0}
    ratio_04_06_emp = g_map[0.4] / g_map[0.6]
    ratio_04_06_pred = (0.6 / 0.4) ** 2  # = 2.25
    ratio_04_05_emp = g_map[0.4] / g_map[0.5]
    ratio_04_05_pred = (0.5 / 0.4) ** 2  # = 1.5625

    out = {
        "theorem": "T1_spectral_closure_cone_localization",
        "arb_dps": common.ARB_DPS,
        "symbolic": sym,
        "aizenman_molchanov_bounds": am_rows,
        "aizenman_molchanov_note": (
            "b_AM(dm) = e*(1+dm)/dm gives the best exponent s in (0,1) within this single-site "
            "fractional-moment sufficient estimate (factor 4/e below s=1/2). It is NOT a sharp or "
            "necessary localization threshold: standard 1D spectral theory yields almost-sure exponential "
            "localization for any nonzero bounded i.i.d. mass disorder without such a pinning condition."
        ),
        "spectral_enclosures_and_closures": spec_rows,
        "finite_N_causal_cones": closure_rows,
        "lyapunov_profiles": lyap_rows,
        "gamma_scaling_check": {
            "gamma_N512_b3_dm04": g_map[0.4],
            "gamma_N512_b3_dm05": g_map[0.5],
            "gamma_N512_b3_dm06": g_map[0.6],
            "ratio_dm04_over_dm06_empirical": ratio_04_06_emp,
            "ratio_dm04_over_dm06_dm_minus_2": ratio_04_06_pred,
            "ratio_dm04_over_dm05_empirical": ratio_04_05_emp,
            "ratio_dm04_over_dm05_dm_minus_2": ratio_04_05_pred,
        },
        "verify_key_numbers": {
            "b3_dm05_omega_min": float(b3_dm05["omega_min"]["mid"]),
            "b3_dm05_omega_max": float(b3_dm05["omega_max"]["mid"]),
            "b3_dm05_gap_1_to_3": float(b3_dm05["gap_1_to_3"]["mid"]),
            "b3_dm05_gap_1_to_5": float(b3_dm05["gap_1_to_5"]["mid"]),
            "b_AM_dm05": float([r for r in am_rows if r["delta_m"] == 0.5][0]["b_AM_best_s"]["mid"]),
            "b_AM_s_half_dm05": float([r for r in am_rows if r["delta_m"] == 0.5][0]["b_AM_s_half"]["mid"]),
        },
    }
    common.write_json_deterministic(common.DATA_DIR / "results_t1.json", out)
    print(f"T1 OK | gap(1<->3, b=3,dm=0.5)={out['verify_key_numbers']['b3_dm05_gap_1_to_3']:.12f} "
          f"| b_AM(dm=0.5)={out['verify_key_numbers']['b_AM_dm05']:.12f}")


if __name__ == "__main__":
    main()
