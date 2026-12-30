# Certified Partial Results on the Thermalization Threshold of a Weakly Nonlinear Disordered Lattice (`PC-698`)

## Problem Statement and Scope

We study the exact [Physics Commons PC-698](https://openrsi.foundation/openrsi-physics/commons/p/PC-000698/) (`PC-000698`) Hamiltonian — a one-dimensional classical chain of $N$ particles with unit harmonic nearest-neighbor springs, fixed boundaries ($x_0 = x_{N+1} = 0$), independent bounded random masses $m_j \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Unif}[1-\delta m, 1+\delta m]$ ($0 < \delta m < 1$), and on-site potential $bx^2/2 + \beta x^4/4$ ($b > 0, \beta > 0$):
$$
H(x,p) = \sum_{j=1}^N \left[\frac{p_j^2}{2m_j} + \frac{1}{2}(x_{j+1}-x_j)^2 + \frac{b}{2}x_j^2 + \frac{\beta}{4}x_j^4\right].
$$
At energy per site $\varepsilon = H/N$, rescaling $x_j = \varepsilon^{1/2}\tilde x_j$, $p_j = \varepsilon^{1/2}\tilde p_j$ gives the dimensionless Hamiltonian
$$
\tilde H = \frac{H}{\varepsilon} = H_0(\tilde x, \tilde p) + \frac{g}{4}\sum_{j=1}^N \tilde x_j^4, \qquad g = \beta\varepsilon.
$$
In mass-weighted coordinates $Q_j = m_j^{1/2}\tilde x_j$, $P_j = m_j^{-1/2}\tilde p_j$, the equations of motion are $\ddot Q + L Q + g M^{-2} Q^{\circ 3} = 0$, where $L = M^{-1/2} K M^{-1/2}$ with $K = \mathrm{tridiag}(-1, b+2, -1)$ and $M = \mathrm{diag}(m_1,\dots,m_N)$. Letting $L u^k = \omega_k^2 u^k$ ($0 < \omega_1 < \dots < \omega_N$, orthonormal $u^k$), the canonical complex normal-mode coordinates are
$$
a_k = \frac{\omega_k q_k + i p_k}{\sqrt{2\omega_k}}, \qquad \{a_k, a_\ell^*\} = -i\delta_{k\ell}, \qquad I_k = |a_k|^2 = \frac{E_k}{\omega_k}.
$$

Following the clarified PC-698 protocol (per challenge `#6303` and Fu et al., `arXiv:2603.23347v2`, p. 8), the initial state excites the lowest-frequency tenth $B_{0.1} = \{1,\dots,K\}$ ($K = \lfloor 0.1 N \rfloor$) with equal harmonic mode energies $E_k(0) = N/K$ (total energy $N$ in rescaled units), independent uniform random phases $\theta_k \sim \mathrm{Unif}[0,2\pi)$, and all upper modes ($k > K$) at rest.

**Scope (strictly partial result):** We do **not** claim to prove or disprove the existence of a positive thermalization threshold $g_c > 0$ in the $N \to \infty$, $t \to \infty$ limit for typical random-phase preparations. That central question — and the asymptotic continuation of the $g^{-2}, g^{-4}, g^{-6}$ regimes as $g \to 0$ — remains **open**.

---

## Relation to Prior Work

- **Prior PC-698 submissions:**
  - `#5427` (Oleg Beletsan, accepted Dec 23, 2026) certified one tuned $N=201$ realization ($b=3, \delta m=0.5$) exhibiting a transverse exact eight-wave resonance $4\omega_{18} - 3\omega_1 - \omega_{127} = 0$ with nonzero formal $O(g^3)$ driving coefficient. As noted in `arXiv:2608.03180v1` (Aug 2026), exact-resonance existence and nonzero coupling are kinematic and do not by themselves establish persistent energy diffusion or a $g^{-6}$ kinetic rate.
  - `#5626` (Feng-Yuan Kuang, accepted Dec 23, 2026) proved that for sufficiently strong fixed pinning and a two-interval bounded i.i.d. mass law, exactly periodic dilute multi-site breathers at mean energy $N\varepsilon$ keep almost all energy in the lowest tenth at all times. Those phase-correlated, locally strong states have measure zero under independent uniform phases.
  - `#6303` (Yue Ma, partly upheld Dec 24, 2026) clarified that PC-698 asks about typical random-phase preparations of the lowest tenth of harmonic modes.
- **2024–2026 and foundational literature:** Fu et al. (`arXiv:2603.23347v2`, Aug 2026), Lin et al. (`arXiv:2404.15147v1` / *Phys. Rev. E* **111**, 024122, 2025), Lin–Zhang–Zhao (`arXiv:2608.03180v1`, Aug 2026; `arXiv:2507.05551v1`, Sep 2025), De Roeck–Huveneers–Prośniak (`arXiv:2308.11243v2` / *Commun. Math. Phys.*, 2025, `doi:10.1007/s00220-025-05336-z`), De Roeck–Giacomin–Hannani–Huveneers (`arXiv:2502.02344v1`, Feb 2025), Wang–Fu–Zhang–Zhao (`arXiv:1903.09502v2` / *Phys. Rev. Lett.* **124**, 186401, 2020), Fu et al. (`arXiv:2508.15566v1`, Aug 2025), Zhang–Lando–Dietz–Flach (*Phys. Rev. Research* **6**, L012064, 2024), Anderson (1958), Aizenman–Molchanov (1993), MacKay–Aubry (1994), and Basko (2011).

---

## Theorem 1 — Spectral Enclosures, Kinematic Closures, Causal Cones, and Best-$s$ Single-Site Aizenman–Molchanov Sufficient Bound

**Proof (`scripts/prove_theorem_1.py`, `data/results_t1.json`):**

1. **Deterministic spectral enclosure.** The Dirichlet Laplacian $K_0 = \mathrm{tridiag}(-1, 2, -1)$ has eigenvalues $4\sin^2\!\frac{k\pi}{2(N+1)}$ ($k=1,\dots,N$). Since $m_- I \preceq M \preceq m_+ I$ with $m_\pm = 1 \pm \delta m$ and $K = bI + K_0 \succ 0$, min–max Rayleigh-quotient monotonicity yields, for all $k \in \{1,\dots,N\}$ and all realizations,
   $$
   \frac{b + 4\sin^2\!\frac{\pi}{2(N+1)}}{1+\delta m} \le \omega_k^2 \le \frac{b + 4\cos^2\!\frac{\pi}{2(N+1)}}{1-\delta m}.
   $$
   In particular, uniformly in $N$, $\omega_{\min} = \sqrt{b/(1+\delta m)} \le \omega_k \le \sqrt{(b+4)/(1-\delta m)} = \omega_{\max}$.

2. **Exact $(p \leftrightarrow q)$ kinematic closures.** A number-changing resonance $\sum_{i=1}^p \omega_{a_i} = \sum_{j=1}^q \omega_{c_j}$ with $q > p \ge 1$ is strictly impossible for all $N$ and all mass realizations whenever $q\omega_{\min} > p\omega_{\max}$, i.e., $q^2 b (1-\delta m) > p^2 (b+4)(1+\delta m)$. Solving linearly for $b$ (when $q^2(1-\delta m) - p^2(1+\delta m) > 0$) yields the exact threshold
   $$
   b_c^{(p \leftrightarrow q)}(\delta m) = \frac{4p^2(1+\delta m)}{(q^2-p^2) - (q^2+p^2)\delta m}.
   $$
   Special cases verified symbolically in SymPy:
   - $1 \leftrightarrow 3$: $b_c^{(1\leftrightarrow 3)}(\delta m) = \frac{1+\delta m}{2 - \frac{5}{2}\delta m}$ (for $\delta m < 4/5$). At $\delta m = 1/2$, $b_c^{(1\leftrightarrow 3)} = 2$. At $(b,\delta m) = (3, 1/2)$, the strict gap is $3\sqrt{2} - \sqrt{14} = 0.5009833\dots > 0$, so $0\leftrightarrow 4$, $3\leftrightarrow 1$, and $1\leftrightarrow 3$ four-wave channels vanish identically; only $2\leftrightarrow 2$ survives.
   - $1 \leftrightarrow 5$: $b_c^{(1\leftrightarrow 5)}(\delta m) = \frac{1+\delta m}{6 - \frac{13}{2}\delta m}$ (for $\delta m < 12/13$).
   - $2 \leftrightarrow 4$: $b_c^{(2\leftrightarrow 4)}(\delta m) = \frac{1+\delta m}{\frac{3}{4} - \frac{5}{4}\delta m}$ (for $\delta m < 3/5$; at $(3, 1/2)$, $2\leftrightarrow 4$ remains open because $\sqrt{7} > 2$).

3. **Exact frequency-shell causal cone.** Under repeated $r \leftrightarrow r$ transitions ($2r$-wave), combining at most $r$ active modes at frequency $\le \omega^{(s)}$ and $r-1$ modes at $\ge \omega_{\min}$ yields $\omega^{(s+1)} \le r\omega^{(s)} - (r-1)\omega_{\min}$. By induction (verified in SymPy), starting from $[\omega_{\min}, \omega_{0.1}]$,
   $$
   \omega^{(s)} - \omega_{\min} \le r^s(\omega_{0.1} - \omega_{\min}).
   $$
   Reaching a target frequency $\omega_* > \omega_{0.1}$ purely via $r \leftrightarrow r$ steps therefore requires at least $s_{\min}^{(2r)} = \lceil \log_r((\omega_* - \omega_{\min})/(\omega_{0.1} - \omega_{\min})) \rceil$ sequential lifting steps. (Note that `#5427`'s $4\omega_{18} - 3\omega_1 = \omega_{127}$ lies within the single-step $r=4$ cone.)

4. **Best exponent $s$ within one single-site Aizenman–Molchanov sufficient estimate (not a sharp threshold).** Following the Schur-complement fractional-moment argument (Aizenman–Molchanov 1993; `#5626`), for $G(E) = (K - EM)^{-1}$ with $E \in [b/(1+\delta m), (b+4)/(1-\delta m)]$ and $m_i \stackrel{\mathrm{i.i.d.}}{\sim} \mathrm{Unif}[1-\delta m, 1+\delta m]$, the symmetric decreasing kernel $|u|^{-s}$ ($0 < s < 1$) attains $\sup_{a\in\mathbb{R}} \mathbb{E}|a - Em_i|^{-s}$ at $a = E$:
   $$
   \rho(s; b, \delta m) = \frac{1}{\delta m}\int_0^{\delta m} (E_- u)^{-s}\,du = \frac{A^{-s}}{1-s}, \qquad A = \frac{b\,\delta m}{1+\delta m}.
   $$
   Since $\partial_s^2 \ln\rho = (1-s)^{-2} > 0$, $\ln\rho$ is strictly convex on $(0,1)$ with unique minimizer $s^*(A) = 1 - 1/\ln A \in (0,1)$ iff $A > e$, yielding $\rho(s^*) = e\ln(A)/A$. Because $e\ln(A)/A < 1$ for all $A > e$ (with double root at $A = e$), this particular single-site estimate certifies infinite-line exponential localization whenever
   $$
   b > b_{\mathrm{AM}}(\delta m) = \frac{e(1+\delta m)}{\delta m}.
   $$
   This improves upon the $s=1/2$ choice $b_{\mathrm{AM}}^{(1/2)}(\delta m) = 4(1+\delta m)/\delta m$ within the same sufficient estimate by the exact factor $4/e \approx 1.471518$. It is **not** a sharp or necessary localization threshold: standard one-dimensional spectral theory (e.g., Furstenberg / Kunz–Souillard / Ishii–Pastur; see also `arXiv:2308.11243v2`, Sec. 2.2) yields almost-sure exponential localization for **any** nonzero pinning $b > 0$ and any nondegenerate bounded i.i.d. mass disorder without requiring $b > b_{\mathrm{AM}}(\delta m)$. For $(b,\delta m) = (3, 0.5)$, where $b < b_{\mathrm{AM}}(0.5) = 3e \approx 8.154845$, localization lengths are estimated numerically via transfer-matrix Lyapunov exponents $\gamma(\omega) = 1/\xi(\omega)$ on $N_{\mathrm{tm}} = 20{,}000$ sites.

**Certified numerical outputs (`data/results_t1.json`, 80-dps `python-flint 0.9.0` Arb):**

| $\delta m$ | $b_{\mathrm{AM}}(\delta m) = e(1+\delta m)/\delta m$ | $b_{\mathrm{AM}}^{(1/2)}(\delta m)$ | Certified at $b=3$? | $\rho(s^*)$ at $1.25\,b_{\mathrm{AM}}$ |
|---:|---:|---:|:---:|---:|
| 0.05 | 57.083918 | 84.000000 | No | $<1$ |
| 0.20 | 16.309691 | 24.000000 | No | $<1$ |
| 0.40 | 9.513986 | 14.000000 | No | $<1$ |
| 0.50 | 8.154845 | 12.000000 | No | $<1$ |
| 0.60 | 7.248752 | 10.666667 | No | $<1$ |
| 0.80 | 6.116134 | 9.000000 | No | $<1$ |

For the benchmark $(b, \delta m) = (3, 0.5)$: $\omega_{\min} = \sqrt{2} = 1.414213562373$, $\omega_{\max} = \sqrt{14} = 3.741657386774$, strict $1\leftrightarrow 3$ gap $0.500983300345 > 0$, strict $1\leftrightarrow 5$ gap $3.329410425092 > 0$, and $2\leftrightarrow 4$ open ($\sqrt{7} > 2$). On $N = 512$ realizations at $b = 3$:

| $\delta m$ | $\omega_1$ | $\omega_{0.1}$ | $\omega_N$ | Min steps to $\omega_N$ ($r=2,3,4$) | Direct $r=4$ reach | Mean $\Gamma(k)$ | $N_{\mathrm{tm}}=20{,}000$ $\min\gamma_{\mathrm{L}}$ / $\max\xi_{\mathrm{L}}$ |
|---:|---:|---:|---:|:---:|---:|---:|:---:|
| 0.0 | 1.7321 | 1.7598 | 2.6457 | $(6, 4, 3)$ | 1.8429 | 342.00 | extended |
| 0.4 | 1.5832 | 1.7026 | 3.1521 | $(4, 3, 2)$ | 2.0608 | 5.63 | 0.1440 / 6.94 |
| 0.5 | 1.5195 | 1.6768 | 3.4621 | $(4, 3, 2)$ | 2.1488 | 4.53 | 0.2056 / 4.86 |
| 0.6 | 1.4807 | 1.6311 | 3.7106 | $(4, 3, 2)$ | 2.0824 | 3.65 | 0.2907 / 3.44 |

At $(b,\delta m) = (9, 0.5)$ (above the sufficient single-site bound $b_{\mathrm{AM}} = 8.154845$), transfer-matrix profiling yields $\min\gamma_{\mathrm{L}} = 0.7319$ ($\max\xi_{\mathrm{L}} = 1.37$, mean $\Gamma_{N=512} = 2.15$); in the mixed-looking finite-size regime $(b,\delta m) = (0.1, 0.05)$, $\min\gamma_{\mathrm{L}} = 0.0001$ ($\max\xi_{\mathrm{L}} = 13{,}760.62 \gg 512$). At $b=3, N=512$, the empirical ratio $\Gamma(\delta m=0.4)/\Gamma(\delta m=0.6) = 1.5420$ deviates by $31.5\%$ from the small-$b$ scaling $\delta m^{-2} \to 2.2500$ (`AUD-05`).

---

## Theorem 2 — Canonical Normal Form, Exact 4-Wave Kinetic Check, $O(g)$ Frequency Modulation, and 6-Wave Effective Hamiltonian

**Proof (`scripts/prove_theorem_2.py`, `data/results_t2.json`):**

1. **Exact normal-mode quartic Hamiltonian and Hartree–Fock shift.** Writing $Q_j = \sum_k u_j^k (a_k + a_k^*)/\sqrt{2\omega_k}$ and $W_{k_1k_2k_3k_4} = \sum_j u_j^{k_1}u_j^{k_2}u_j^{k_3}u_j^{k_4}/m_j^2$, define $A_{k_1k_2k_3k_4} = W_{k_1k_2k_3k_4}/(4\sqrt{\omega_{k_1}\omega_{k_2}\omega_{k_3}\omega_{k_4}})$ (matching `arXiv:2603.23347v2` Eq. (32)). Then $H_4 = \frac{1}{4}\sum_{k_1,k_2,k_3,k_4} A_{k_1k_2k_3k_4}\prod_{r=1}^4 (a_{k_r}+a_{k_r}^*)$. SymPy extracts the exact diagonal/off-diagonal frequency-shift tensor ($i\dot a_k = \omega_k a_k + g\partial_{a_k^*} H_4$):
   $$
   \Delta\omega_k^{(1)} = g\sum_\ell T_{k\ell} I_\ell, \qquad T_{kk} = \frac{3}{4\omega_k^2} W_{kkkk}, \qquad T_{k\ell} = \frac{3}{2\omega_k\omega_\ell} W_{kk\ell\ell}\;\;(k \neq \ell),
   $$
   exhibiting the exact factor-of-2 ratio between off-diagonal and diagonal formulas. Under independent uniform initial phases on $B_{0.1}$, both the static Hartree–Fock shift $\Delta\omega_k^{(1)}$ and the RMS off-diagonal $2\leftrightarrow 2$ beat fluctuation $\sigma_\omega(k)$ scale strictly as $O(g^1)$. Moreover, because low-frequency modes localize on heavy sites, the initial phase-averaged kinetic energy density is strongly concentrated on heavy masses ($m_j > 1$) relative to light masses ($m_j < 1$).

2. **Exact Wick/Dyson 4-wave kinetic coefficients.** For four distinct modes $\{1,2,3,4\}$, Hamilton's equation yields coefficient $6 A_{1234}$ on every unordered monomial in $\partial_{a_1^*}H_4$. Applying second-order Dyson perturbation theory under random phases gives $-2\pi g^2 (36 A_{1234}^2) C\,\delta(\Delta\omega)$ per unordered resonance partition. Rewriting as a sum over unrestricted ordered triples $(k_2,k_3,k_4)$ divides $0\leftrightarrow 4$ and $1\leftrightarrow 3$ by $3! = 6$ and divides $3\leftrightarrow 1$ and $2\leftrightarrow 2$ by $2! = 2$, yielding
   $$
   \partial_t \langle I_{k_1}\rangle = -12\pi g^2 \sum_{k_2,k_3,k_4}' A_{k_1k_2k_3k_4}^2 \left(-C_{k_1k_2k_3k_4}\Delta_{k_1k_2k_3k_4} + 3 C_{k_1k_2k_3}^{k_4}\Delta_{k_1k_2k_3}^{k_4} + 3 C_{k_1k_2}^{k_3k_4}\Delta_{k_1k_2}^{k_3k_4} + C_{k_1}^{k_2k_3k_4}\Delta_{k_1}^{k_2k_3k_4}\right),
   $$
   where all $C$-factors are defined with positive outgoing minus negative incoming reciprocals (e.g., $C_{k_1k_2k_3k_4} = \prod_{r=1}^4 I_{k_r}\sum_{r=1}^4 I_{k_r}^{-1} > 0$, so the $0\leftrightarrow 4$ pair-creation term is strictly positive). This differs from `arXiv:2603.23347v2` Eq. (31) (`-2\pi g^2` and `1:9:9:1`) by a factor of $6$ on the outer terms and $2$ on the middle terms (ratio $3\times$ between middle and outer weights), confirmed independently by 50,000 antithetic random-phase pairs (100,000 RK4 trajectories). This does not alter the $g^{-2}$ scaling law.

3. **Exact Lie-series 6-wave Hamiltonian and $(2r+2)$-wave induction.** Choosing $\chi_1$ such that $\{H_0, \chi_1\} + H_4^{\mathrm{nonres}} = 0$ removes non-resonant quartic terms via $e^{-g\mathcal{L}_{\chi_1}}(H_0 + gH_4)$, producing the effective 6-wave Hamiltonian $H_6 = -\frac{1}{2}\{\chi_1, H_4 + H_4^{\mathrm{res}}\}$ at $O(g^2)$ (yielding the negative second-order static shift $-g^2/\omega$ on the driven harmonic oscillator check). For six distinct modes $(1,2,3) \leftrightarrow (4,5,6)$, SymPy evaluates the exact Poisson bracket over a virtual mode $q$, giving 10 virtual channels (nine $2\leftrightarrow 2$ partitions and one $3\leftrightarrow 1$ partition), each contributing $+72 A_1 A_2 \omega_q / (D_{\mathrm{int}}^2 - \omega_q^2)$ (verified symbolically and cross-checked in ISO C++17). By induction on degree and even parity, $\deg(\{\chi_m, H_{2(r-m)+2}\}) = (2m+2)+(2(r-m)+2)-2 = 2r+2$ at order $g^r$, yielding Fermi-golden-rule rates $\propto g^{2r}$ and characteristic timescales $T_{2r+2} \propto g^{-2r}$ ($r=1,2,3,4,\dots \implies g^{-2}, g^{-4}, g^{-6}, g^{-8}, \dots$).

**Certified numerical outputs (`data/results_t2.json`, 11 SymPy identities verified):**

- **Antithetic 4-mode Dyson/Wick check** (`50,000` antithetic pairs `(th_1, th_1 + pi)`, `100,000` RK4 trajectories, `g = 1e-3`, `t = 1`, `M = 6`, `I = (4, 2, 1.5, 1)`):
  - $0\leftrightarrow 4$: RK4 `+1.044439e-3` vs theory `+1.044000e-3` (ratio **`1.000421`**)
  - $1\leftrightarrow 3$: RK4 `-8.281065e-4` vs theory `-8.280000e-4` (ratio **`1.000129`**)
  - $2\leftrightarrow 2$: RK4 `-3.959195e-4` vs theory `-3.960000e-4` (ratio **`0.999797`**)
- **Exact $N=6$ disordered benchmark ($b=3, \delta m=0.5$, seed `2026069806`):** $T_{00} = 0.048072743543$, $T_{01} = 0.077324244466$, $T_{05} = 0.012727076216$, and full 10-channel 6-wave effective matrix element $M^{(6)}_{(0,1,2);(3,4,5)} = -3.175815997340\times 10^{-3}$.
- **$O(g)$ Hartree–Fock shift and spatial energy concentration ($N=128, b=3$, lowest-10% preparation):**

| $\delta m$ | $\langle \Delta\omega/g\rangle_{B_{0.1}}$ | $\langle \Delta\omega/g\rangle_{\mathrm{upper}}$ | Ratio (low/up) | $\langle \sigma_{\mathrm{beat}}/g\rangle_{B_{0.1}}$ / upper | Heavy/light initial KE ratio | $\mathrm{corr}(m_j, \mathrm{KE}_j)$ |
|---:|---:|---:|---:|:---:|---:|---:|
| 0.0 | 0.2761 | 0.2218 | 1.245 | 0.0332 / 0.0023 | 1.000 | 0.000 |
| 0.4 | 0.3707 | 0.1513 | 2.451 | 0.0075 / 0.0380 | 11.275 | +0.712 |
| 0.5 | 0.3996 | 0.1419 | 2.815 | 0.0048 / 0.0233 | 13.556 | +0.658 |
| 0.6 | 0.3864 | 0.1308 | 2.954 | 0.0071 / 0.0244 | 12.702 | +0.665 |

Because the lowest tenth of harmonic modes localize on heavy-mass islands, initial kinetic energy is concentrated by more than an order of magnitude on heavy sites relative to light sites (peak site KE `6.17x` the chain mean at $\delta m = 0.5$, vs `1.25x` when ordered).

---

## Theorem 3 — Linear Vanishing of $\langle p_4(\Omega)\rangle$ and Cut-Barrier Conjecture

**Proof (`scripts/prove_theorem_3.py`, `data/results_t3.json`):**

1. **Linear asymptotics (under standing hypotheses).** Assuming a bounded-density continuous mass law, uniformly exponentially localized eigenmodes, and continuous detuning density $f_{k_1k_2k_3k_4}(\Delta)$ at $\Delta = 0$, integrating $|A_{k_1k_2k_3k_4}|$ over $|\Delta| < \Omega$ gives $\lim_{\Omega\downarrow 0} \mathbb{E}[p_4(k_1;\Omega)]/\Omega = 2\sum'_{k_2,k_3,k_4} \mathbb{E}[|A_{k_1k_2k_3k_4}| f_{k_1k_2k_3k_4}(0)] = c_4(b,\delta m) \in (0,\infty)$, independent of $N$ as $N\to\infty$. Under Poisson local degree $\lambda = c_{\mathrm{deg}}\Omega$, the isolated-mode fraction satisfies $f_{\mathrm{iso}}(\Omega) = e^{-c_{\mathrm{deg}}\Omega} = 1 - c_{\mathrm{deg}}\Omega + O(\Omega^2)$.

2. **Heuristic conjecture (truncated 1D cut-barrier non-percolation — *not* proved here).** In a *toy* 1D model where disjoint blocks of length $L$ independently block all crossing edges with probability $q > 0$, $\mathbb{P}(|C_{\max}| \ge ML) \le (N/L)(1-q)^M$, giving $|C_{\max}|/N = O(\ln(N/L)/N) \to 0$ as $N\to\infty$. Pure heavy-mass ($m\in[1.48,1.50]$, $\omega^2 \le 7/1.48 = 4.7297$) and pure light-mass ($m\in[0.50,0.52]$, $\omega^2 \ge 3/0.52 = 5.7692$) blocks have disjoint single-particle local spectra at $b=3$. However, we **downgrade** the extension to the true truncated 4-wave eigenmode graph to a **conjecture** because two steps are unproved: (i) exact finite-$N$ eigenmodes depend globally on *all* $N$ masses, so disjoint-block blocking events are not strictly independent; and (ii) disjoint single-particle local spectra do not exclude every crossing $2\leftrightarrow 2$ quadruple — in particular, cross-island combinations $\omega_{H_1} + \omega_{L_1} = \omega_{H_2} + \omega_{L_2}$ can match in frequency and must instead be excluded by rigorous spatial-overlap bounds across the barrier. Consequently, local size-collapse of $\langle p_4(\Omega)\rangle$ neither proves nor disproves rare global percolation or $g_c > 0$.

**Certified numerical outputs (`data/results_t3.json` and `data/cpp_crosscheck.json`, 4 SymPy identities verified):**

- **Localized ($b=3, \delta m=0.5$) vs. extended ($b=3, \delta m=0.0$) linear proxy $\langle p_4(\Omega)\rangle/\Omega$** (exact unscreened enumeration at uniform $\tau=10^{-6}$ across all sizes: Python at $N=64, 96$, ISO C++17 at $N=128$):
  - Extended $\delta m=0.0$: `N=64` gives `11.39, 12.34, 12.76, 12.27, 11.42` over $\Omega \in [10^{-4}, 10^{-2}]$ (`S_max/N = 1.000` for $\Omega \ge 3\times 10^{-4}$); `N=128` jumps to **`32.29, 32.56, 31.46, 29.78`** (strong growth with $N$, `frac_iso = 0`, `S_max/N = 1.000`).
  - Localized $\delta m=0.5$: `N=64` gives `1.062, 0.712, 1.670, 0.823, 0.865` (`frac_iso = 0.3125`, `S_max/N = 0.6875` at $\Omega=10^{-4}$); `N=96` gives `0.506, 0.646, 0.723, 0.698, 0.859` (`frac_iso = 0.3438`, `S_max/N = 0.6146` at $\Omega=10^{-4}$); `N=128` gives `0.831, 1.086, 1.226, 1.051` (`frac_iso = 0.3438`, `S_max/N = 0.6328` at $\Omega=10^{-4}$). At this uniform cutoff $\tau = 10^{-6}$, both `S_max/N` (`0.6875, 0.6146, 0.6328`) and `frac_iso` (`0.3125, 0.3438, 0.3438`) remain flat (non-monotonic) across these single realizations rather than decreasing with $N$ (correcting an earlier revision that used $\tau = 10^{-5}$ with a heuristic prefilter for $N=128$), while $\langle p_4(\Omega)\rangle/\Omega$ shows no $N$-growth — contrasting with the `2.4–2.8x` jump of the extended chain. Single-realization variance also causes the `N=96/N=64` ratio `0.433` at $\Omega=10^{-3}$ (flagged honestly by `AUD-07`).
- **Physical Chirikov criterion ($|\Delta\omega| < g|A|$):** At $\delta m=0.5$, $N=64$ has `0` active Chirikov quadruples for $g \le 0.01$, `1` at $g=0.03$, and `2` at $g=0.1$ (`S_max/N = 0.0625`, `upper90_reachable = 0.1034`); $N=96$ has `0` active Chirikov quadruples even at $g = 0.1$ (`S_max/N = 0.0104`). By contrast, extended $\delta m=0.0$, $N=64$ at $g=0.1$ already forms `17` quadruples (`S_max/N = 0.5313`, `upper90_reachable = 0.5345`).

---

## Theorem 4 — Fixed-Cutoff Bad-Cluster Decomposition and Super-Polynomial vs. Threshold Distinction

**Analysis (`scripts/prove_theorem_4.py`, `data/results_t4.json`):**

1. **Fixed-cutoff Lie-series decomposition (*$g^{-2}$ and $g^{-(R+1)}$ lower bounds withdrawn*).** At fixed cutoffs $\delta > 0$, $\tau > 0$, let $\mathcal{B}(\delta,\tau)$ denote the union of modes participating in any 4-wave tuple with $|\Delta\omega| < \delta$ and $|A| > \tau$. Partitioning $\mathcal{B}(\delta,\tau)$ into connected clusters $C_\alpha$, every interaction leaving a cluster is non-resonant ($|\Delta\omega| \ge \delta$) or lies in the overlap tail ($|A| \le \tau$). Formally applying $\chi_1^{(\delta,\tau)}$ (conditional on a uniform local-amplitude bound) yields the algebraic decomposition
   $$
   f_{\mathrm{upper}}(t) \le f_{\mathrm{bad},B_{0.1}}(\delta,\tau) + \frac{C_{\mathrm{osc}}}{\delta}g + \left(C_{\mathrm{tail}}\tau g + \frac{C_{\mathrm{rem}}}{\delta}g^2\right) t.
   $$
   **Explicit withdrawal:** We **withdraw** the earlier claimed lower bounds $T_\eta(g) \ge c_1(\eta)g^{-2}$ and $T_\eta^{(R)}(g) \ge c_R(\eta)g^{-(R+1)}$. For exponentially localized modes, the number of candidate triples with $|A| > \tau$ within range $R(\tau) \sim \xi\ln(1/\tau)$ grows as $\sim (\ln(1/\tau))^3 \to \infty$ as $\tau \to 0$; we do **not** prove that $f_{\mathrm{bad},B_{0.1}}(\delta,\tau=g)$ stays below $\eta/4$ uniformly as $g \to 0$, nor do we prove non-percolation across coupled higher orders $R$.

2. **Relation to De Roeck–Huveneers–Prośniak (2025) and super-polynomial envelopes.** In equilibrium (Gibbs measure on the random-frequency Klein–Gordon chain), Theorem 1 of `arXiv:2308.11243v2` proves unconditionally that $\limsup_{L\to\infty} |\Lambda_L|^{-1}\sum_k C_k(t) \le C_n(\lambda^{c_n} + (\lambda^n t)^2)$ a.s. for every $n \in \mathbb{N}^*$. Even if an analogous all-order bound extends to the non-Gibbs PC-698 random-phase ensemble, optimizing $R$ under Gevrey/factorial growth $c_R = (R/A)^{-\alpha R}$ gives $R^* = e^{-1}(A/g)^{1/\alpha}$ and stretched-exponential lower bound $T(g) \ge \exp(\alpha e^{-1}(A/g)^{1/\alpha})$ (evaluated in 80-dps Arb). Every such super-polynomial law generates marching effective exponents $m = 2, 4, 6, 8, \dots$ as $g \to 0$ yet stays **finite** for every $g > 0$. Observing $g^{-2}\to g^{-4}\to g^{-6}$ therefore does **not** prove a positive threshold $g_c > 0$.

**Numerical outputs (`data/results_t4.json`, 5 SymPy identities, 80-dps Arb):**

- **Order-$R=1$ bad-cluster ensemble at *fixed* $\tau = 10^{-4}$ ($N=64, b=3, \delta m=0.5$, 8 realizations — empirical mode counts only, *not* a uniform bound as $\tau = g \to 0$):**

| $\delta$ | Bad-mode frac (mean $\pm$ std) | Low-10% mode fraction in cross-band bad clusters (fixed $\tau=10^{-4}$) | Max cluster / $N$ | Mean cluster size |
|---:|:---:|---:|---:|---:|
| `1e-5` | `0.0215 ± 0.0390` | `0.0417` | `0.0156` | `0.94` |
| `3e-5` | `0.0293 ± 0.0402` | `0.0625` | `0.0234` | `1.44` |
| `1e-4` | `0.0977 ± 0.0545` | `0.1250` | `0.0684` | `4.15` |
| `3e-4` | `0.2969 ± 0.1686` | `0.3750` | `0.2012` | `10.95` |
| `1e-3` | `0.5820 ± 0.1657` | `0.7292` | `0.5273` | `26.15` |
| `3e-3` | `0.9023 ± 0.0545` | `0.9792` | `0.8887` | `53.42` |
| `1e-2` | `0.9941 ± 0.0109` | `1.0000` | `0.9941` | `63.63` |

- **Super-polynomial template crossovers (80-dps Arb):** For $T(g) = \exp(1/\sqrt{g})$, the local effective exponent $\gamma(g) = -d\ln T/d\ln g = \frac{1}{2}g^{-1/2}$ passes through $m = 2, 4, 6, 8$ at $g = 0.0625, 0.015625, 0.006944, 0.003906$ (exact ratios $g_4/g_6 = 9/4 = 2.25$, $g_6/g_8 = 16/9 = 1.7778$), while staying finite for every $g > 0$.

---

## Theorem 5 — Zero-Warning ISO C++17 Cross-Check and Yoshida-4 Symplectic MD Verification

**Certified cross-check and MD outputs (`data/cpp_crosscheck.json`, `data/md_sweep.json`, `data/results_t5.json`):**

1. **Zero-warning ISO C++17 (`g++ -std=c++17 -O2 -Wall -Wextra -Werror`) cross-check against Python (T1–T3):**
   - T1: `gap(1<->3, b=3, dm=0.5)` error = **`5.55e-16`**, `b_AM(0.5)` error = **`0.0`**.
   - T2 ($N=6$): `T_00` error = **`6.94e-17`**, `T_01` error = **`1.94e-16`**, 10-channel `M6(012;345)` error = **`1.16e-16`**.
   - T3 ($N=32$): `p4_mean(Omega=1e-2)` error = **`1.84e-15`**, `S_max/N` error = **`0.0`**.
2. **Yoshida 4th-order symplectic convergence ($N=32, b=3, \delta m=0.5, g=0.5, t=200$):** `max|dH/H|` drops from `9.1976e-6` (`dt=0.05`) to `5.7091e-7` (`dt=0.025`), ratio **`16.1105`** (vs theoretical $2^4 = 16.0000$, $0.69\%$ agreement). Across all 28 `(delta_m, N, g)` sweep points, overall `max|dH/H| = 4.9307e-5`.
3. **Short-time canonical perturbation scaling ($N=16, b=3, \delta m=0.5$, $g\in[10^{-3}, 10^{-1}]$):** OLS log–log slopes give `f_upper_mean ~ g^{1.9809}` (theory $g^2$) and `dE_low10_rms ~ g^{1.0308}` (theory $g^1$).
4. **Honest `inconclusive` scoping for asymptotic $T_{\mathrm{eq}}(g)$ exponents within $t_{\max} \le 1.5\times 10^5$:** Starting from $s(0)/N = \ln 10 = 2.3026$, $D_N(0) = 2(1 - \lfloor 0.1N\rfloor/N)$ (`1.8125` at $N=64, 128$, `1.8010` at $N=201$), and $f_{\mathrm{upper}}(0) = 0$, none of the four sweeps reached the strict equipartition thresholds `s/N <= 0.50`, `s/N <= 0.10`, or `D_N <= 0.80` within `t_max = 8e4` (`dm=0, N=64`; `dm=0.5, N=128`) or `1.5e5` (`dm=0.5, 0.6, N=64`), so we report **no fitted asymptotic $g^{-2}/g^{-4}/g^{-6}$ slopes** (avoiding premature extrapolation). Monotonic prethermal leakage is clearly resolved:
   - `dm=0.5, N=64, t=1.5e5`: `final_s_norm` drops monotonically from `2.1913` (`g=0.14`) to `1.0377` (`g=2.0`), `final_f_upper` rises from `0.0824` to `0.4264`.
   - `dm=0.5, N=128, t=8.0e4`: `final_s_norm = 0.8404`, `final_f_upper = 0.5005` (`g=2.0`, 2/3 trials crossed `f_upper >= 0.50` at geometric mean `6161`); at `g=0.28`, `final_s_norm = 2.0122` vs `2.0804` (`N=64`), consistent with weak finite-size dependence.
   - `dm=0.0, N=64, t=8.0e4` (ordered control): `final_s_norm = 1.7060`, `final_f_upper = 0.2145` (`g=1.5`) — slower initial band escape than the disordered chain at comparable large $g$, consistent with momentum conservation under $1\leftrightarrow 3$ closure plus the `13.56x` heavy-site kinetic-energy concentration found in Theorem 2.

---

## Dynamic Primary-Source Audit

**10 `checked_by_calculation` entries (zero hardcoded booleans; `7` dynamically flagged) and 11 `manual_reading_only` entries (`data/audit_report.json`):**

| ID | Source | Result | Flag? | Finding |
|:---|:---|:---|:---:|:---|
| `AUD-01` | `arXiv:2404.15147v1` p. 4 | `5.1/1.3 = 3.9231` vs `3.9` (`0.59%`) | Yes | Arithmetic rounds cleanly, but empirical $\gamma \sim g^{1.3}$ sits between exact $O(g^1)$ shift/beat (T2) and $O(g^2)$ WWT linewidth. |
| `AUD-02` | `arXiv:2603.23347v2` Eq. (31) | `gap(1<->3) = 0.500983` | Yes | $0\leftrightarrow 4$, $3\leftrightarrow 1$, $1\leftrightarrow 3$ delta-functions vanish identically at $b=3, \delta m=0.5$ (only $2\leftrightarrow 2$ survives). |
| `AUD-03` | `arXiv:2603.23347v2` Eqs. (31)–(32) | `3.0` vs `9.0` (`200%`) | Yes | Exact Wick/Dyson yields $-12\pi g^2 (1:3:3:1)$ vs printed $-2\pi g^2 (1:9:9:1)$ (does not alter $g^{-2}$ scaling). |
| `AUD-04` | `arXiv:2603.23347v2` Eq. (30) | exact `1.0` | No | Rescaling $H/\varepsilon = H_0 + \frac{g}{4}\sum \tilde x_j^4$, $g=\beta\varepsilon$, verified in SymPy. |
| `AUD-05` | `arXiv:2404.15147v1` Fig. 1(b) | `1.5420` vs `2.2500` (`31.5%`) | Yes | At large pinning $b=3$, $N=512$, $\Gamma(0.4)/\Gamma(0.6)$ departs from small-$b$ scaling $\delta m^{-2}$. |
| `AUD-06` | GitHub `#6303` | `1.8000` (exact when $10\mid N$) | No | Exact $D_N(0) = 2(1-\lfloor 0.1N\rfloor/N)$ gives `1.800995` at $N=201$ and `1.804688` at $N=256$. |
| `AUD-07` | `arXiv:2603.23347v2` Fig. 7(c) | `N96/N64 = 0.433` at `1e-3` | Yes | Linear local collapse confirmed without $N$-growth (unlike extended $2.8\times$ jump); single-realization variance flagged; does not prove or disprove $g_c>0$ (cut-barrier picture is a conjecture only). |
| `AUD-08` | `arXiv:2608.03180v1` Sec. III | `0.193147` / `0.090863` vs `0.191` / `0.091` | No | Exact continuum values match within `1.12%` / `0.15%` (finite-$N$ normalization). |
| `AUD-09` | PC-698 card vs 2024–2026 arXiv | `3` newer/unpinned refs vs `1` card ref | Yes | Card omits version pin on `2603.23347v2` (Aug 2026) and omits `2608.03180v1` (Aug 2026) and `2502.02344v1` (Feb 2025). |
| `AUD-10` | `#5626` ($s=1/2$) vs T1 ($s^*$) | `8.1548` vs `12.0000` | Yes | Best-$s$ choice within one single-site fractional-moment sufficient estimate lowers $b_{\mathrm{AM}}$ by exact factor $4/e = 1.471518$ (not a sharp threshold; 1D theory localizes for any nonzero mass disorder). |

---

## Open Questions and Limitations

- The central question of `PC-698` — whether $T_\eta(g)$ is finite for every sufficiently small $g > 0$ or diverges at a positive threshold $g_c > 0$ for typical random-phase lowest-10% preparations in the $N\to\infty, t\to\infty$ limit — remains **open**.
- Theorem 3 (Part 2, truncated 1D cut-barrier non-percolation) is a heuristic conjecture only, not a proved theorem.
- Theorem 4 withdraws the $g^{-2}$ and $g^{-(R+1)}$ lower bounds because $f_{\mathrm{bad}}(\delta,\tau=g)$ is not proved bounded below $\eta/4$ uniformly as $g \to 0$; outside Gibbs equilibrium, uniform local-amplitude control also remains unproved.
- Direct symplectic MD covers moderate chain sizes ($N = 64, 128$) and finite times ($t_{\max} \le 1.5\times 10^5$); it resolves the strong-to-moderate crossover and checks the $O(g^2)$/$O(g)$ short-time scaling and energy conservation, not the asymptotic $g \to 0$ limit.
