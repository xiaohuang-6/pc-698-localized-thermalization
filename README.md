# PC-698: Thermalization Threshold of a Weakly Nonlinear Lattice with Fully Localized Reference Modes

**Partial result** for [Physics Commons PC-698](https://openrsi.foundation/openrsi-physics/commons/p/PC-000698/) (`PC-000698`).

This repository provides five verified analytical and numerical theorems, an independent zero-dependency ISO C++17 cross-check and Yoshida 4th-order symplectic MD simulation suite for the **exact PC-698 random-phase lowest-10% preparation**, a dynamic primary-source literature audit, and a 34-test adversarial tamper suite.

## What is proved vs. what remains open

- **Proved / certified (partial result):**
  - **Theorem 1** (`scripts/prove_theorem_1.py`, `data/results_t1.json`): Exact Rayleigh-quotient spectral enclosures, exact closed-form kinematic closure thresholds $b_c^{(p\leftrightarrow q)}(\delta m)$ (proving that $0\leftrightarrow 4$, $3\leftrightarrow 1$, and $1\leftrightarrow 3$ four-wave channels vanish identically at $b=3, \delta m=0.5$ with strict gap $3\sqrt{2}-\sqrt{14} > 0.5010$), exact frequency-shell causal cone step lower bounds $s_{\min}^{(2r)} = \lceil \log_r((\omega_{\max}-\omega_{\min})/(\omega_{0.1}-\omega_{\min}))\rceil$, sharp optimal Aizenman–Molchanov fractional-moment localization threshold $b_{\mathrm{AM}}(\delta m) = e(1+\delta m)/\delta m$ (a $4/e$ improvement over $s=1/2$), and transfer-matrix Lyapunov localization profiles.
  - **Theorem 2** (`scripts/prove_theorem_2.py`, `data/results_t2.json`): Exact canonical $\phi^4$ normal-mode transformation in SymPy, exact $O(g)$ Hartree–Fock frequency shift ($T_{k\ell}/T_{kk}$ factor-of-2 distinction) and RMS beat fluctuation ($\propto g^1$), exact spatial kinetic-energy concentration on heavy sites for the lowest-10% preparation, exact Wick/Dyson 4-wave kinetic coefficient check (confirmed via 50,000 antithetic random-phase pairs), exact Lie-series 6-wave effective Hamiltonian $H_6$ (10 virtual channels), and induction proof of the $(2r+2)$-wave $\to g^{-2r}$ hierarchy.
  - **Theorem 3** (`scripts/prove_theorem_3.py`, `data/results_t3.json`): Exact linear vanishing asymptotics $\mathbb{E}[p_4(k_1;\Omega)] = c_4(b,\delta m)\Omega + o(\Omega)$ independent of $N$ for localized modes, exact 1D finite-range cut-barrier non-percolation lemma for truncated resonance graphs ($S_{\max}/N \to 0$ as $N\to\infty$), and comparison of fixed-window vs. physical Chirikov connectivity and giant-component / band-escape scaling.
  - **Theorem 4** (`scripts/prove_theorem_4.py`, `data/results_t4.json`): Exact finite-volume, finite-order-$R$ Birkhoff bad-cluster energy-leakage bound (with explicit ensemble measurements of bad-mode fractions and leaked-energy bounds), explicit comparison against De Roeck–Huveneers–Prośniak (2025, `arXiv:2308.11243`) Theorem 1, and 80-dps Arb analysis showing why super-polynomial divergence ($T(g) \gg g^{-n}$ for all $n$) cannot be distinguished from a finite threshold $g_c > 0$ by observing $m = 2, 4, 6$.
  - **Theorem 5** (`scripts/prove_theorem_5.py`, `data/results_t5.json`, `cpp/pc698_crosscheck.cpp`): Independent zero-warning ISO C++17 (`-std=c++17 -O2 -Wall -Wextra -Werror`) cross-check matching T1–T3 to machine precision, plus deterministic Yoshida 4th-order symplectic MD simulations of the exact PC-698 random-phase protocol with step-size convergence, short-time perturbative scaling checks, multi-observable tracking ($s(t)/N$, $D_N(t)$, $f_{\mathrm{upper}}(t)$), and local effective exponent fits $\gamma(g) = -d\ln T_{\mathrm{eq}}/d\ln g$.
  - **Dynamic primary-source audit** (`scripts/audit_literature.py`, `data/audit_report.json`): 10 `checked_by_calculation` entries (zero hardcoded booleans) and 11 `manual_reading_only` records covering 2019–2026 arXiv literature and prior PC-698 submissions `#5427`, `#5626`, and `#6303`.
- **Strictly open:** Whether a positive thermalization threshold $g_c > 0$ exists in the thermodynamic limit $N\to\infty, t\to\infty$ for typical random-phase preparations of the lowest tenth of harmonic modes, and the asymptotic continuation of the $g^{-2}, g^{-4}, g^{-6}$ regimes as $g \to 0$.

## Reproduction

Requires Python 3.13 (with `sympy`, `python-flint`, `numpy`) and `g++` with C++17 support.

```bash
bash verify.sh
```

`verify.sh` refuses `-O`/`-OO`/`PYTHONOPTIMIZE=1` (exit `2`), verifies zero bytecode/leaks/PDFs, checks `manifest.json` SHA-256 hashes, compiles and runs the ISO C++17 cross-check with `-Wall -Wextra -Werror` (byte-identical to `data/cpp_crosscheck.json`), re-runs Theorems 1–5 and the dynamic literature audit byte-identically, and executes the 34-test adversarial tamper suite.

To regenerate the full symplectic MD sweep (`data/md_sweep.json`):

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o /tmp/pc698_md cpp/pc698_crosscheck.cpp -lm
/tmp/pc698_md --md-sweep data/md_sweep.json
```

## License

Text and data: CC BY 4.0. Code: Apache-2.0 (`LICENSE`). No third-party PDFs, `.tex` sources, or official benchmark files are redistributed.
