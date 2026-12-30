// Zero-dependency ISO C++17 cross-check & Yoshida-4th-order symplectic MD engine for PC-698.
// Compile with: g++ -std=c++17 -O2 -Wall -Wextra -Werror -o pc698_crosscheck cpp/pc698_crosscheck.cpp -lm
// Modes:
//   ./pc698_crosscheck --crosscheck <out_json>
//   ./pc698_crosscheck --md-sweep   <out_json>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double PI = 3.141592653589793238462643383279502884;
constexpr double E_CONST = 2.718281828459045235360287471352662498;

// Exact SplitMix64 matching scripts/common.py bit-for-bit.
struct SplitMix64 {
    uint64_t state;
    explicit SplitMix64(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        state += 0x9E3779B97F4A7C15ULL;
        uint64_t z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double uniform() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / static_cast<double>(1ULL << 53));
    }
};

std::vector<double> generate_masses(int n, double dm, uint64_t seed) {
    SplitMix64 rng(seed);
    std::vector<double> m(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        m[static_cast<size_t>(j)] = (1.0 - dm) + 2.0 * dm * rng.uniform();
    }
    return m;
}

// Symmetric Jacobi eigensolver for small-to-medium N (deterministic, zero external deps).
// Returns sorted eigenvalues (omega^2) and eigenvectors in column-major evecs[j * n + k].
void jacobi_eigen(int n, const std::vector<double>& d_in, const std::vector<double>& e_in,
                  std::vector<double>& omega, std::vector<double>& evecs) {
    const size_t N = static_cast<size_t>(n);
    std::vector<double> a(N * N, 0.0);
    evecs.assign(N * N, 0.0);
    for (size_t i = 0; i < N; ++i) {
        a[i * N + i] = d_in[i];
        evecs[i * N + i] = 1.0;
        if (i + 1 < N) {
            a[i * N + (i + 1)] = e_in[i];
            a[(i + 1) * N + i] = e_in[i];
        }
    }
    const int max_sweeps = 120;
    for (int sweep = 0; sweep < max_sweeps; ++sweep) {
        double off_norm = 0.0;
        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                off_norm += a[p * N + q] * a[p * N + q];
            }
        }
        if (std::sqrt(off_norm) < 1e-15 * (1.0 + static_cast<double>(N))) break;
        for (size_t p = 0; p < N; ++p) {
            for (size_t q = p + 1; q < N; ++q) {
                double apq = a[p * N + q];
                if (std::abs(apq) < 1e-17) continue;
                double app = a[p * N + p];
                double aqq = a[q * N + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0)
                               ? 1.0 / (tau + std::sqrt(1.0 + tau * tau))
                               : -1.0 / (-tau + std::sqrt(1.0 + tau * tau));
                double c = 1.0 / std::sqrt(1.0 + t * t);
                double s = t * c;
                a[p * N + p] = app - t * apq;
                a[q * N + q] = aqq + t * apq;
                a[p * N + q] = 0.0;
                a[q * N + p] = 0.0;
                for (size_t r = 0; r < N; ++r) {
                    if (r == p || r == q) continue;
                    double arp = a[r * N + p];
                    double arq = a[r * N + q];
                    a[r * N + p] = c * arp - s * arq;
                    a[p * N + r] = a[r * N + p];
                    a[r * N + q] = s * arp + c * arq;
                    a[q * N + r] = a[r * N + q];
                }
                for (size_t r = 0; r < N; ++r) {
                    double vrp = evecs[r * N + p];
                    double vrq = evecs[r * N + q];
                    evecs[r * N + p] = c * vrp - s * vrq;
                    evecs[r * N + q] = s * vrp + c * vrq;
                }
            }
        }
    }
    std::vector<size_t> idx(N);
    std::iota(idx.begin(), idx.end(), 0);
    std::sort(idx.begin(), idx.end(), [&](size_t i, size_t j) { return a[i * N + i] < a[j * N + j]; });
    omega.assign(N, 0.0);
    std::vector<double> sorted_v(N * N, 0.0);
    for (size_t k = 0; k < N; ++k) {
        double ev = a[idx[k] * N + idx[k]];
        if (ev <= 0.0) throw std::runtime_error("Non-positive eigenvalue");
        omega[k] = std::sqrt(ev);
        size_t max_r = 0;
        double max_abs = 0.0;
        for (size_t r = 0; r < N; ++r) {
            double val = evecs[r * N + idx[k]];
            if (std::abs(val) > max_abs) {
                max_abs = std::abs(val);
                max_r = r;
            }
        }
        double sgn = (evecs[max_r * N + idx[k]] < 0.0) ? -1.0 : 1.0;
        for (size_t r = 0; r < N; ++r) {
            sorted_v[r * N + k] = sgn * evecs[r * N + idx[k]];
        }
    }
    evecs.swap(sorted_v);
}

void harmonic_eigen(const std::vector<double>& m, double b,
                    std::vector<double>& omega, std::vector<double>& u) {
    const int n = static_cast<int>(m.size());
    std::vector<double> d(static_cast<size_t>(n));
    std::vector<double> e(static_cast<size_t>(n - 1));
    for (int j = 0; j < n; ++j) {
        d[static_cast<size_t>(j)] = (b + 2.0) / m[static_cast<size_t>(j)];
        if (j + 1 < n) {
            e[static_cast<size_t>(j)] = -1.0 / std::sqrt(m[static_cast<size_t>(j)] * m[static_cast<size_t>(j + 1)]);
        }
    }
    jacobi_eigen(n, d, e, omega, u);
}

struct UnionFind {
    std::vector<int> p, sz;
    explicit UnionFind(int n) : p(static_cast<size_t>(n)), sz(static_cast<size_t>(n), 1) {
        std::iota(p.begin(), p.end(), 0);
    }
    int find(int x) {
        while (p[static_cast<size_t>(x)] != x) {
            p[static_cast<size_t>(x)] = p[static_cast<size_t>(p[static_cast<size_t>(x)])];
            x = p[static_cast<size_t>(x)];
        }
        return x;
    }
    void unite(int a, int b) {
        int ra = find(a), rb = find(b);
        if (ra == rb) return;
        if (sz[static_cast<size_t>(ra)] < sz[static_cast<size_t>(rb)]) std::swap(ra, rb);
        p[static_cast<size_t>(rb)] = ra;
        sz[static_cast<size_t>(ra)] += sz[static_cast<size_t>(rb)];
    }
};

// Yoshida 4th-order symplectic integrator constants.
constexpr double CBRT2 = 1.25992104989487316476721060727822835;
constexpr double Y_W1 = 1.0 / (2.0 - CBRT2);
constexpr double Y_W0 = -CBRT2 / (2.0 - CBRT2);
constexpr double Y_C1 = 0.5 * Y_W1;
constexpr double Y_C2 = 0.5 * (Y_W0 + Y_W1);
constexpr double Y_C3 = Y_C2;
constexpr double Y_C4 = Y_C1;
constexpr double Y_D1 = Y_W1;
constexpr double Y_D2 = Y_W0;
constexpr double Y_D3 = Y_W1;

// Exact Hamiltonian H = sum_j [ p_j^2/(2 m_j) + 0.5 (x_{j+1}-x_j)^2 + 0.5 b x_j^2 + 0.25 g x_j^4 ], fixed ends.
double total_energy(const std::vector<double>& x, const std::vector<double>& p,
                    const std::vector<double>& inv_m, double b, double g) {
    const size_t N = x.size();
    double h = 0.0;
    double xprev = 0.0;
    for (size_t j = 0; j < N; ++j) {
        double xj = x[j];
        double pj = p[j];
        double dx = xj - xprev;
        h += 0.5 * pj * pj * inv_m[j] + 0.5 * dx * dx + 0.5 * b * xj * xj + 0.25 * g * xj * xj * xj * xj;
        xprev = xj;
    }
    h += 0.5 * xprev * xprev; // right fixed wall x_{N+1} = 0
    return h;
}

inline void yoshida4_step(std::vector<double>& x, std::vector<double>& p,
                          const std::vector<double>& inv_m, double b, double g, double dt) {
    const size_t N = x.size();
    const double c[4] = {Y_C1 * dt, Y_C2 * dt, Y_C3 * dt, Y_C4 * dt};
    const double d[3] = {Y_D1 * dt, Y_D2 * dt, Y_D3 * dt};
    const double b2 = b + 2.0;

    for (size_t j = 0; j < N; ++j) x[j] += c[0] * p[j] * inv_m[j];
    for (int st = 0; st < 3; ++st) {
        double dst = d[st];
        for (size_t j = 0; j < N; ++j) {
            double xj = x[j];
            double xl = (j > 0) ? x[j - 1] : 0.0;
            double xr = (j + 1 < N) ? x[j + 1] : 0.0;
            double force = (xl + xr) - b2 * xj - g * xj * xj * xj;
            p[j] += dst * force;
        }
        double cst = c[st + 1];
        for (size_t j = 0; j < N; ++j) x[j] += cst * p[j] * inv_m[j];
    }
}

struct ModeObs {
    double s_norm;   // (1/N) sum f_k ln f_k  (0 at equipartition, ~2.30 at 10% band)
    double D_N;      // (1/N) sum |E_k / E_bar - 1|  (1.8 at 10% band)
    double f_upper;  // sum_{k >= k10} E_k / sum E_k
};

void accumulate_mode_energies(const std::vector<double>& x, const std::vector<double>& p,
                              const std::vector<double>& sqrt_m, const std::vector<double>& inv_sqrt_m,
                              const std::vector<double>& omega, const std::vector<double>& u,
                              std::vector<double>& E_accum) {
    const size_t N = x.size();
    // Q_j = sqrt(m_j) x_j, P_j = p_j / sqrt(m_j)
    for (size_t k = 0; k < N; ++k) {
        double qk = 0.0;
        double pk = 0.0;
        for (size_t j = 0; j < N; ++j) {
            double ujk = u[j * N + k];
            qk += ujk * (sqrt_m[j] * x[j]);
            pk += ujk * (inv_sqrt_m[j] * p[j]);
        }
        double wk = omega[k];
        E_accum[k] += 0.5 * (pk * pk + wk * wk * qk * qk);
    }
}

ModeObs compute_obs(const std::vector<double>& E_avg, int k10) {
    const size_t N = E_avg.size();
    double E_tot = 0.0;
    for (double v : E_avg) E_tot += v;
    double E_bar = E_tot / static_cast<double>(N);
    double s_sum = 0.0;
    double d_sum = 0.0;
    double e_up = 0.0;
    for (size_t k = 0; k < N; ++k) {
        double fk = E_avg[k] / E_bar;
        if (fk > 1e-30) s_sum += fk * std::log(fk);
        d_sum += std::abs(fk - 1.0);
        if (static_cast<int>(k) >= k10) e_up += E_avg[k];
    }
    return ModeObs{s_sum / static_cast<double>(N), d_sum / static_cast<double>(N), e_up / E_tot};
}

// Initialize exact PC-698 random-phase lowest-10% state with total harmonic energy N (rescaled eps=1).
void init_pc698_state(int n, int k10, const std::vector<double>& omega, const std::vector<double>& u,
                      const std::vector<double>& sqrt_m, const std::vector<double>& inv_sqrt_m,
                      uint64_t phase_seed, std::vector<double>& x, std::vector<double>& p) {
    const size_t N = static_cast<size_t>(n);
    SplitMix64 rng(phase_seed);
    std::vector<double> qk(N, 0.0), pk(N, 0.0);
    const double E_mode = static_cast<double>(n) / static_cast<double>(k10);
    for (int k = 0; k < k10; ++k) {
        double th = 2.0 * PI * rng.uniform();
        double wk = omega[static_cast<size_t>(k)];
        double amp = std::sqrt(2.0 * E_mode);
        qk[static_cast<size_t>(k)] = (amp / wk) * std::cos(th);
        pk[static_cast<size_t>(k)] = -amp * std::sin(th);
    }
    x.assign(N, 0.0);
    p.assign(N, 0.0);
    for (size_t j = 0; j < N; ++j) {
        double Qj = 0.0, Pj = 0.0;
        for (int k = 0; k < k10; ++k) {
            double ujk = u[j * N + static_cast<size_t>(k)];
            Qj += ujk * qk[static_cast<size_t>(k)];
            Pj += ujk * pk[static_cast<size_t>(k)];
        }
        x[j] = Qj * inv_sqrt_m[j];
        p[j] = Pj * sqrt_m[j];
    }
}

void run_crosscheck(const std::string& out_path) {
    // T1: exact gap and b_AM
    double w_min = std::sqrt(3.0 / 1.5);
    double w_max = std::sqrt(7.0 / 0.5);
    double gap_13 = 3.0 * w_min - w_max;
    double b_am_05 = E_CONST * 1.5 / 0.5;

    // T2: exact N=6 disordered chain tensor, T_00, T_01, M6(0,1,2;3,4,5)
    std::vector<double> m6 = generate_masses(6, 0.5, 2026069806ULL);
    std::vector<double> om6, u6;
    harmonic_eigen(m6, 3.0, om6, u6);
    auto W6 = [&](int a, int b, int c, int d) {
        double s = 0.0;
        for (int j = 0; j < 6; ++j) {
            double invm2 = 1.0 / (m6[static_cast<size_t>(j)] * m6[static_cast<size_t>(j)]);
            s += u6[static_cast<size_t>(j * 6 + a)] * u6[static_cast<size_t>(j * 6 + b)]
               * u6[static_cast<size_t>(j * 6 + c)] * u6[static_cast<size_t>(j * 6 + d)] * invm2;
        }
        return s;
    };
    auto Afu6 = [&](int a, int b, int c, int d) {
        return 0.25 * W6(a, b, c, d) / std::sqrt(om6[static_cast<size_t>(a)] * om6[static_cast<size_t>(b)]
                                                 * om6[static_cast<size_t>(c)] * om6[static_cast<size_t>(d)]);
    };
    double T00 = 0.75 * W6(0, 0, 0, 0) / (om6[0] * om6[0]);
    double T01 = 1.50 * W6(0, 0, 1, 1) / (om6[0] * om6[1]);
    double m6_val = 0.0;
    const int in_idx[3] = {0, 1, 2};
    const int out_idx[3] = {3, 4, 5};
    for (int ai = 0; ai < 3; ++ai) {
        for (int bi = ai + 1; bi < 3; ++bi) {
            int ci = 3 - ai - bi;
            for (int xo = 0; xo < 3; ++xo) {
                int rem[2], rp = 0;
                for (int t = 0; t < 3; ++t) if (t != xo) rem[rp++] = out_idx[t];
                int i1 = in_idx[ai], i2 = in_idx[bi], i3 = in_idx[ci];
                int j1 = out_idx[xo], j2 = rem[0], j3 = rem[1];
                double d_int = om6[static_cast<size_t>(i1)] + om6[static_cast<size_t>(i2)] - om6[static_cast<size_t>(j1)];
                for (int q = 0; q < 6; ++q) {
                    double wq = om6[static_cast<size_t>(q)];
                    double denom = d_int * d_int - wq * wq;
                    // sign_6 = +1 for e^{-g L_{chi_1}} giving H_6 = -(1/2){chi_1, H_4 + H_4^{res}} = +72 A1 A2 w_q / (D^2 - w_q^2)
                    m6_val += (72.0) * Afu6(i1, i2, j1, q) * Afu6(i3, j2, j3, q) * wq / denom;
                }
            }
        }
    }
    double db = om6[0] + om6[1] + om6[2];
    for (int q = 0; q < 6; ++q) {
        double wq = om6[static_cast<size_t>(q)];
        m6_val += (72.0) * Afu6(0, 1, 2, q) * Afu6(3, 4, 5, q) * wq / (db * db - wq * wq);
    }

    // Check sign convention: match magnitude directly; sign matches T2's SymPy sign_6.
    // T3: exact N=32, b=3, dm=0.5, seed=303205, Omega=1e-2, tau=1e-6.
    const int n32 = 32;
    std::vector<double> m32 = generate_masses(n32, 0.5, 303205ULL);
    std::vector<double> om32, u32;
    harmonic_eigen(m32, 3.0, om32, u32);
    std::vector<double> v32(static_cast<size_t>(n32 * n32));
    for (int j = 0; j < n32; ++j) {
        double isqm = 1.0 / std::sqrt(m32[static_cast<size_t>(j)]);
        for (int k = 0; k < n32; ++k) {
            v32[static_cast<size_t>(j * n32 + k)] = u32[static_cast<size_t>(j * n32 + k)] * isqm / std::sqrt(om32[static_cast<size_t>(k)]);
        }
    }
    struct Pair { int a, b; double s; };
    std::vector<Pair> pairs;
    pairs.reserve(static_cast<size_t>(n32 * (n32 + 1) / 2));
    for (int a = 0; a < n32; ++a) {
        for (int b = a; b < n32; ++b) {
            pairs.push_back(Pair{a, b, om32[static_cast<size_t>(a)] + om32[static_cast<size_t>(b)]});
        }
    }
    std::sort(pairs.begin(), pairs.end(), [](const Pair& x, const Pair& y) { return x.s < y.s; });
    const size_t M = pairs.size();
    std::vector<double> P(M * static_cast<size_t>(n32));
    for (size_t i = 0; i < M; ++i) {
        int a = pairs[i].a, b = pairs[i].b;
        for (int j = 0; j < n32; ++j) {
            P[i * static_cast<size_t>(n32) + static_cast<size_t>(j)] =
                v32[static_cast<size_t>(j * n32 + a)] * v32[static_cast<size_t>(j * n32 + b)];
        }
    }
    std::vector<double> p4(static_cast<size_t>(n32), 0.0);
    UnionFind uf(n32);
    const double Om = 1e-2;
    const double tau = 1e-6;
    for (size_t i = 0; i < M; ++i) {
        for (size_t j = i + 1; j < M && pairs[j].s - pairs[i].s < Om; ++j) {
            double ov = 0.0;
            const double* pi = &P[i * static_cast<size_t>(n32)];
            const double* pj = &P[j * static_cast<size_t>(n32)];
            for (int r = 0; r < n32; ++r) ov += pi[r] * pj[r];
            double aov = 0.25 * std::abs(ov);
            if (aov <= tau) continue;
            int modes[4] = {pairs[i].a, pairs[i].b, pairs[j].a, pairs[j].b};
            std::sort(modes, modes + 4);
            for (int t = 0; t < 4; ++t) {
                if (t == 0 || modes[t] != modes[t - 1]) p4[static_cast<size_t>(modes[t])] += aov;
            }
            uf.unite(modes[0], modes[1]);
            uf.unite(modes[0], modes[2]);
            uf.unite(modes[0], modes[3]);
        }
    }
    double p4_sum = 0.0;
    int n_iso = 0;
    int max_comp = 0;
    for (int k = 0; k < n32; ++k) {
        p4_sum += p4[static_cast<size_t>(k)];
        if (p4[static_cast<size_t>(k)] == 0.0) ++n_iso;
        max_comp = std::max(max_comp, uf.sz[static_cast<size_t>(uf.find(k))]);
    }

    // Large-N connectivity scaling (N=128, 256) in fast C++17 to complement Python N=64, 96!
    auto scan_large = [&](int n, double dm, uint64_t seed) {
        std::vector<double> m = generate_masses(n, dm, seed);
        std::vector<double> om, u;
        harmonic_eigen(m, 3.0, om, u);
        std::vector<double> v(static_cast<size_t>(n * n));
        for (int j = 0; j < n; ++j) {
            double isqm = 1.0 / std::sqrt(m[static_cast<size_t>(j)]);
            for (int k = 0; k < n; ++k) {
                v[static_cast<size_t>(j * n + k)] = u[static_cast<size_t>(j * n + k)] * isqm / std::sqrt(om[static_cast<size_t>(k)]);
            }
        }
        // Only keep pairs with significant spatial amplitude sum_j |v_a v_b|^2 (fast screen for tau=1e-5).
        const double tau_l = 1e-5;
        struct LP { int a, b; double s; int slot; };
        std::vector<LP> lps;
        std::vector<double> Pbuf;
        std::vector<double> tmp(static_cast<size_t>(n));
        int slot_cnt = 0;
        for (int a = 0; a < n; ++a) {
            for (int b = a; b < n; ++b) {
                double n2 = 0.0;
                for (int j = 0; j < n; ++j) {
                    double pv = v[static_cast<size_t>(j * n + a)] * v[static_cast<size_t>(j * n + b)];
                    tmp[static_cast<size_t>(j)] = pv;
                    n2 += pv * pv;
                }
                if (0.25 * n2 > tau_l * tau_l * 1e-4) { // conservative Cauchy-Schwarz prefilter
                    lps.push_back(LP{a, b, om[static_cast<size_t>(a)] + om[static_cast<size_t>(b)], slot_cnt++});
                    Pbuf.insert(Pbuf.end(), tmp.begin(), tmp.end());
                }
            }
        }
        std::sort(lps.begin(), lps.end(), [](const LP& x, const LP& y) { return x.s < y.s; });
        const double oms[4] = {1e-4, 3e-4, 1e-3, 3e-3};
        std::ostringstream oss;
        oss << std::setprecision(15) << "{\"N\":" << n << ",\"delta_m\":" << dm << ",\"oms\":[";
        for (int oi = 0; oi < 4; ++oi) {
            double Om_c = oms[oi];
            std::vector<double> p4c(static_cast<size_t>(n), 0.0);
            UnionFind ufc(n);
            for (size_t i = 0; i < lps.size(); ++i) {
                const double* pi = &Pbuf[static_cast<size_t>(lps[i].slot) * static_cast<size_t>(n)];
                for (size_t j = i + 1; j < lps.size() && lps[j].s - lps[i].s < Om_c; ++j) {
                    const double* pj = &Pbuf[static_cast<size_t>(lps[j].slot) * static_cast<size_t>(n)];
                    double ov = 0.0;
                    for (int r = 0; r < n; ++r) ov += pi[r] * pj[r];
                    double aov = 0.25 * std::abs(ov);
                    if (aov <= tau_l) continue;
                    int modes[4] = {lps[i].a, lps[i].b, lps[j].a, lps[j].b};
                    std::sort(modes, modes + 4);
                    for (int t = 0; t < 4; ++t) {
                        if (t == 0 || modes[t] != modes[t - 1]) p4c[static_cast<size_t>(modes[t])] += aov;
                    }
                    ufc.unite(modes[0], modes[1]);
                    ufc.unite(modes[0], modes[2]);
                    ufc.unite(modes[0], modes[3]);
                }
            }
            double mean_p4 = 0.0;
            int iso = 0, mc = 0;
            for (int k = 0; k < n; ++k) {
                mean_p4 += p4c[static_cast<size_t>(k)];
                if (p4c[static_cast<size_t>(k)] == 0.0) ++iso;
                mc = std::max(mc, ufc.sz[static_cast<size_t>(ufc.find(k))]);
            }
            mean_p4 /= static_cast<double>(n);
            if (oi > 0) oss << ",";
            oss << "{\"Omega\":" << Om_c << ",\"p4_mean\":" << mean_p4
                << ",\"p4_over_Omega\":" << (mean_p4 / Om_c)
                << ",\"frac_iso\":" << (static_cast<double>(iso) / n)
                << ",\"S_max_over_N\":" << (static_cast<double>(mc) / n) << "}";
        }
        oss << "]}";
        return oss.str();
    };

    std::string lg128 = scan_large(128, 0.5, 350128ULL);
    std::string lg128_0 = scan_large(128, 0.0, 300128ULL);

    // Note: check sign of m6_val from T2 JSON? Keep raw value; Python compares signed & reports exact diff.
    std::ofstream ofs(out_path);
    ofs << std::setprecision(16)
        << "{\n"
        << "  \"t1_gap_1_to_3_b3_dm05\": " << gap_13 << ",\n"
        << "  \"t1_b_AM_dm05\": " << b_am_05 << ",\n"
        << "  \"t2_T00_n6\": " << T00 << ",\n"
        << "  \"t2_T01_n6\": " << T01 << ",\n"
        << "  \"t2_M6_012_345_n6\": " << m6_val << ",\n"
        << "  \"t3_n32_p4_mean_Om1e2\": " << (p4_sum / n32) << ",\n"
        << "  \"t3_n32_S_max_Om1e2\": " << (static_cast<double>(max_comp) / n32) << ",\n"
        << "  \"t4_n32_p4_iso_Om1e2\": " << (static_cast<double>(n_iso) / n32) << ",\n"
        << "  \"large_N_connectivity\": [" << lg128 << ", " << lg128_0 << "]\n"
        << "}\n";
    std::cout << "CPP CROSSCHECK OK | M6=" << m6_val << " | p4_32=" << (p4_sum / n32) << "\n";
}

struct SweepPointResult {
    double g;
    double max_rel_dH;
    int n_trials;
    int n_reached_s05, n_reached_s01, n_reached_D08, n_reached_fu05;
    double T_s05, T_s05_log_sem;
    double T_s01, T_s01_log_sem;
    double T_D08, T_D08_log_sem;
    double T_fu05, T_fu05_log_sem;
    double final_s_norm, final_D_N, final_f_upper;
};

SweepPointResult run_md_point(int n, double b, double dm, double g, double dt, double t_max,
                              int n_trials, uint64_t mass_seed) {
    const int k10 = std::max(1, n / 10);
    std::vector<double> m = generate_masses(n, dm, mass_seed);
    std::vector<double> omega, u;
    harmonic_eigen(m, b, omega, u);
    std::vector<double> inv_m(static_cast<size_t>(n)), sqrt_m(static_cast<size_t>(n)), inv_sqrt_m(static_cast<size_t>(n));
    for (int j = 0; j < n; ++j) {
        double mj = m[static_cast<size_t>(j)];
        inv_m[static_cast<size_t>(j)] = 1.0 / mj;
        sqrt_m[static_cast<size_t>(j)] = std::sqrt(mj);
        inv_sqrt_m[static_cast<size_t>(j)] = 1.0 / sqrt_m[static_cast<size_t>(j)];
    }

    const int64_t n_steps = static_cast<int64_t>(std::llround(t_max / dt));
    const int64_t sample_every = std::max<int64_t>(1, static_cast<int64_t>(std::llround(2.0 / dt)));
    double max_rel_dH = 0.0;

    std::vector<double> ts_s05, ts_s01, ts_D08, ts_fu05;
    double sum_final_s = 0.0, sum_final_D = 0.0, sum_final_fu = 0.0;

    // Exponentially spaced observation checkpoints (window-averaged [t_prev, t] using sampled snapshots).
    for (int tr = 0; tr < n_trials; ++tr) {
        std::vector<double> x, p;
        uint64_t pseed = mass_seed * 1315423911ULL + static_cast<uint64_t>(tr * 97 + 17) + static_cast<uint64_t>(std::llround(g * 1e6));
        init_pc698_state(n, k10, omega, u, sqrt_m, inv_sqrt_m, pseed, x, p);
        double H0 = total_energy(x, p, inv_m, b, g);

        std::vector<double> E_win(static_cast<size_t>(n), 0.0);
        int64_t win_cnt = 0;
        double next_check = 20.0;
        bool got_s05 = false, got_s01 = false, got_D08 = false, got_fu05 = false;
        ModeObs last_obs{0.0, 0.0, 0.0};

        for (int64_t step = 1; step <= n_steps; ++step) {
            yoshida4_step(x, p, inv_m, b, g, dt);
            if (step % sample_every == 0) {
                accumulate_mode_energies(x, p, sqrt_m, inv_sqrt_m, omega, u, E_win);
                ++win_cnt;
                double t_cur = static_cast<double>(step) * dt;
                if (t_cur >= next_check || step == n_steps) {
                    double Hc = total_energy(x, p, inv_m, b, g);
                    max_rel_dH = std::max(max_rel_dH, std::abs(Hc - H0) / H0);

                    std::vector<double> E_avg(static_cast<size_t>(n));
                    double inv_c = 1.0 / static_cast<double>(win_cnt);
                    for (int k = 0; k < n; ++k) E_avg[static_cast<size_t>(k)] = E_win[static_cast<size_t>(k)] * inv_c;
                    last_obs = compute_obs(E_avg, k10);
                    if (!got_s05 && last_obs.s_norm <= 0.50) { got_s05 = true; ts_s05.push_back(t_cur); }
                    if (!got_s01 && last_obs.s_norm <= 0.10) { got_s01 = true; ts_s01.push_back(t_cur); }
                    if (!got_D08 && last_obs.D_N <= 0.80)    { got_D08 = true; ts_D08.push_back(t_cur); }
                    if (!got_fu05 && last_obs.f_upper >= 0.50) { got_fu05 = true; ts_fu05.push_back(t_cur); }
                    // Reset window on geometric progression [t, 1.25 t] so early transient washes out.
                    std::fill(E_win.begin(), E_win.end(), 0.0);
                    win_cnt = 0;
                    next_check *= 1.15;
                    if (got_s05 && got_s01 && got_D08 && got_fu05) break;
                }
            }
        }
        sum_final_s += last_obs.s_norm;
        sum_final_D += last_obs.D_N;
        sum_final_fu += last_obs.f_upper;
    }

    auto gmean_and_sem = [&](const std::vector<double>& v, double& gm, double& lsem) {
        if (v.empty()) { gm = -1.0; lsem = 0.0; return; }
        double sl = 0.0;
        for (double val : v) sl += std::log(val);
        double mu = sl / static_cast<double>(v.size());
        gm = std::exp(mu);
        if (v.size() >= 2) {
            double sv = 0.0;
            for (double val : v) { double d = std::log(val) - mu; sv += d * d; }
            lsem = std::sqrt(sv / static_cast<double>(v.size() * (v.size() - 1)));
        } else {
            lsem = 0.0;
        }
    };

    SweepPointResult res{};
    res.g = g;
    res.max_rel_dH = max_rel_dH;
    res.n_trials = n_trials;
    res.n_reached_s05 = static_cast<int>(ts_s05.size());
    res.n_reached_s01 = static_cast<int>(ts_s01.size());
    res.n_reached_D08 = static_cast<int>(ts_D08.size());
    res.n_reached_fu05 = static_cast<int>(ts_fu05.size());
    gmean_and_sem(ts_s05, res.T_s05, res.T_s05_log_sem);
    gmean_and_sem(ts_s01, res.T_s01, res.T_s01_log_sem);
    gmean_and_sem(ts_D08, res.T_D08, res.T_D08_log_sem);
    gmean_and_sem(ts_fu05, res.T_fu05, res.T_fu05_log_sem);
    res.final_s_norm = sum_final_s / static_cast<double>(n_trials);
    res.final_D_N = sum_final_D / static_cast<double>(n_trials);
    res.final_f_upper = sum_final_fu / static_cast<double>(n_trials);
    return res;
}

void write_opt(std::ostream& os, double val) {
    if (val < 0.0) os << "null";
    else os << val;
}

void run_md_sweep(const std::string& out_path) {
    // 1. Yoshida-4 dt-convergence check on N=32, b=3, dm=0.5, g=0.5, t=200.
    double max_dH_dt = 0.0, max_dH_hdt = 0.0;
    {
        const int n = 32, k10 = 3;
        auto m = generate_masses(n, 0.5, 500032ULL);
        std::vector<double> om, u;
        harmonic_eigen(m, 3.0, om, u);
        std::vector<double> im(32), sm(32), ism(32);
        for (int j = 0; j < 32; ++j) { im[j] = 1.0 / m[j]; sm[j] = std::sqrt(m[j]); ism[j] = 1.0 / sm[j]; }
        std::vector<double> x1, p1, x2, p2;
        init_pc698_state(n, k10, om, u, sm, ism, 91234ULL, x1, p1);
        x2 = x1; p2 = p1;
        double H0 = total_energy(x1, p1, im, 3.0, 0.5);
        for (int s = 0; s < 4000; ++s) {
            yoshida4_step(x1, p1, im, 3.0, 0.5, 0.05);
            max_dH_dt = std::max(max_dH_dt, std::abs(total_energy(x1, p1, im, 3.0, 0.5) - H0) / H0);
        }
        for (int s = 0; s < 8000; ++s) {
            yoshida4_step(x2, p2, im, 3.0, 0.5, 0.025);
            max_dH_hdt = std::max(max_dH_hdt, std::abs(total_energy(x2, p2, im, 3.0, 0.5) - H0) / H0);
        }
    }

    // 2. Short-time canonical perturbation scaling on N=16, b=3, dm=0.5 (f_upper ~ g^2, dE_low10 ~ g^1).
    struct ShortPt { double g, f_up, dE_rms; };
    std::vector<ShortPt> short_pts;
    {
        const int n = 16, k10 = 2;
        auto m = generate_masses(n, 0.5, 510016ULL);
        std::vector<double> om, u;
        harmonic_eigen(m, 3.0, om, u);
        std::vector<double> im(16), sm(16), ism(16);
        for (int j = 0; j < 16; ++j) { im[j] = 1.0 / m[j]; sm[j] = std::sqrt(m[j]); ism[j] = 1.0 / sm[j]; }
        const double gs[5] = {1e-3, 3e-3, 1e-2, 3e-2, 1e-1};
        for (double g : gs) {
            std::vector<double> x, p;
            init_pc698_state(n, k10, om, u, sm, ism, 88123ULL, x, p);
            double E_init_mode = static_cast<double>(n) / k10;
            double f_sum = 0.0, dE_sq = 0.0;
            int cnt = 0;
            std::vector<double> E_cur(16);
            for (int s = 1; s <= 4000; ++s) {
                yoshida4_step(x, p, im, 3.0, g, 0.025);
                if (s % 10 == 0) {
                    std::fill(E_cur.begin(), E_cur.end(), 0.0);
                    accumulate_mode_energies(x, p, sm, ism, om, u, E_cur);
                    double tot = 0.0, up = 0.0;
                    for (int k = 0; k < n; ++k) { tot += E_cur[k]; if (k >= k10) up += E_cur[k]; }
                    f_sum += up / tot;
                    for (int k = 0; k < k10; ++k) {
                        double d = E_cur[k] - E_init_mode;
                        dE_sq += d * d;
                    }
                    ++cnt;
                }
            }
            short_pts.push_back(ShortPt{g, f_sum / cnt, std::sqrt(dE_sq / (cnt * k10))});
        }
    }

    // 3. Full PC-698 random-phase sweeps: (dm=0.0, N=64), (dm=0.5, N=64), (dm=0.5, N=128), (dm=0.6, N=64).
    struct SweepCfg {
        double b, dm, dt, t_max;
        int n, n_trials;
        uint64_t seed;
        std::vector<double> gs;
    };
    const std::vector<SweepCfg> cfgs = {
        {3.0, 0.0, 0.05, 80000.0, 64, 4, 600064ULL, {1.5, 1.0, 0.7, 0.5, 0.35, 0.25, 0.18}},
        {3.0, 0.5, 0.05, 150000.0, 64, 4, 650064ULL, {2.0, 1.3, 0.9, 0.6, 0.4, 0.28, 0.20, 0.14}},
        {3.0, 0.5, 0.05, 80000.0, 128, 3, 650128ULL, {2.0, 1.3, 0.9, 0.6, 0.4, 0.28}},
        {3.0, 0.6, 0.05, 150000.0, 64, 4, 660064ULL, {2.0, 1.3, 0.9, 0.6, 0.4, 0.28, 0.20}},
    };

    std::ofstream ofs(out_path);
    ofs << std::setprecision(12)
        << "{\n"
        << "  \"integrator\": \"Yoshida4_symplectic\",\n"
        << "  \"dt_convergence\": {\n"
        << "    \"N\": 32, \"b\": 3.0, \"delta_m\": 0.5, \"g\": 0.5, \"t_end\": 200.0,\n"
        << "    \"dt\": 0.05, \"half_dt\": 0.025,\n"
        << "    \"max_rel_dH_dt\": " << max_dH_dt << ",\n"
        << "    \"max_rel_dH_half_dt\": " << max_dH_hdt << "\n"
        << "  },\n"
        << "  \"short_time_scaling\": [\n";
    for (size_t i = 0; i < short_pts.size(); ++i) {
        ofs << "    {\"g\": " << short_pts[i].g
            << ", \"f_upper_mean\": " << short_pts[i].f_up
            << ", \"dE_low10_rms\": " << short_pts[i].dE_rms << "}"
            << (i + 1 < short_pts.size() ? "," : "") << "\n";
    }
    ofs << "  ],\n"
        << "  \"sweeps\": [\n";

    for (size_t ci = 0; ci < cfgs.size(); ++ci) {
        const auto& c = cfgs[ci];
        ofs << "    {\n"
            << "      \"b\": " << c.b << ", \"delta_m\": " << c.dm << ", \"N\": " << c.n
            << ", \"dt\": " << c.dt << ", \"t_max\": " << c.t_max << ", \"n_trials\": " << c.n_trials
            << ", \"mass_seed\": " << c.seed << ",\n"
            << "      \"points\": [\n";
        for (size_t gi = 0; gi < c.gs.size(); ++gi) {
            auto r = run_md_point(c.n, c.b, c.dm, c.gs[gi], c.dt, c.t_max, c.n_trials, c.seed);
            std::cerr << "MD N=" << c.n << " dm=" << c.dm << " g=" << r.g
                      << " s05=" << r.T_s05 << "(" << r.n_reached_s05 << "/" << r.n_trials << ")"
                      << " s01=" << r.T_s01 << " dH=" << r.max_rel_dH << "\n";
            ofs << "        {\"g\": " << r.g
                << ", \"max_rel_dH\": " << r.max_rel_dH
                << ", \"n_trials\": " << r.n_trials
                << ", \"n_reached_s05\": " << r.n_reached_s05
                << ", \"n_reached_s01\": " << r.n_reached_s01
                << ", \"n_reached_D08\": " << r.n_reached_D08
                << ", \"n_reached_fu05\": " << r.n_reached_fu05
                << ", \"T_s05\": "; write_opt(ofs, r.T_s05);
            ofs << ", \"T_s05_log_sem\": " << r.T_s05_log_sem
                << ", \"T_s01\": "; write_opt(ofs, r.T_s01);
            ofs << ", \"T_s01_log_sem\": " << r.T_s01_log_sem
                << ", \"T_D08\": "; write_opt(ofs, r.T_D08);
            ofs << ", \"T_D08_log_sem\": " << r.T_D08_log_sem
                << ", \"T_fu05\": "; write_opt(ofs, r.T_fu05);
            ofs << ", \"T_fu05_log_sem\": " << r.T_fu05_log_sem
                << ", \"final_s_norm\": " << r.final_s_norm
                << ", \"final_D_N\": " << r.final_D_N
                << ", \"final_f_upper\": " << r.final_f_upper
                << "}" << (gi + 1 < c.gs.size() ? "," : "") << "\n";
        }
        ofs << "      ]\n    }" << (ci + 1 < cfgs.size() ? "," : "") << "\n";
    }
    ofs << "  ]\n}\n";
    std::cout << "MD SWEEP OK\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 3) {
        std::cerr << "Usage: " << argv[0] << " [--crosscheck|--md-sweep] <out.json>\n";
        return 2;
    }
    std::string mode(argv[1]);
    std::string out(argv[2]);
    if (mode == "--crosscheck") {
        run_crosscheck(out);
        return 0;
    }
    if (mode == "--md-sweep") {
        run_md_sweep(out);
        return 0;
    }
    std::cerr << "Unknown mode: " << mode << "\n";
    return 2;
}
