"""Shared utilities, strict optimization guard, and exact Arb/eigenhelpers for PC-698."""

from __future__ import annotations

import json
import math
import os
import sys
from pathlib import Path
from typing import Any

# Refuse Python optimization flags (-O, -OO, PYTHONOPTIMIZE) unconditionally.
def enforce_no_optimize() -> None:
    if (not __debug__) or (sys.flags.optimize != 0) or (os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0")):
        sys.stderr.write("ERROR: Optimization flags (-O / -OO / PYTHONOPTIMIZE) are forbidden (exit 2).\n")
        sys.exit(2)


enforce_no_optimize()

import flint  # noqa: E402
import numpy as np  # noqa: E402

ARB_DPS = 80
flint.ctx.dps = ARB_DPS

REPO_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"


def arb(val: Any) -> flint.arb:
    return flint.arb(val)


def arb_str(x: flint.arb, digits: int = 30) -> str:
    return x.str(digits, radius=False)


def arb_interval_dict(x: flint.arb, digits: int = 30) -> dict[str, Any]:
    lo = x.lower()
    hi = x.upper()
    return {
        "mid": x.str(digits, radius=False),
        "lower": lo.str(digits, radius=False),
        "upper": hi.str(digits, radius=False),
        "radius": float(abs(x.rad())),
    }


def write_json_deterministic(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True) + "\n"
    path.write_text(text, encoding="utf-8")


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def splitmix64_next(state: int) -> tuple[int, int]:
    """Deterministic 64-bit SplitMix64 generator matching the C++17 implementation bit-for-bit."""
    mask = (1 << 64) - 1
    state = (state + 0x9E3779B97F4A7C15) & mask
    z = state
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & mask
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & mask
    z = z ^ (z >> 31)
    return state, z


def splitmix64_uniform(state: int) -> tuple[int, float]:
    """Uniform double in [0, 1) using top 53 bits, matching C++17 bit-for-bit."""
    state, z = splitmix64_next(state)
    return state, (z >> 11) * (1.0 / (1 << 53))


def generate_masses(n: int, dm: float, seed: int) -> np.ndarray:
    """i.i.d. masses m_j ~ Unif[1 - dm, 1 + dm] using exact SplitMix64 stream."""
    masses = np.empty(n, dtype=np.float64)
    st = seed & ((1 << 64) - 1)
    for j in range(n):
        st, u = splitmix64_uniform(st)
        masses[j] = (1.0 - dm) + 2.0 * dm * u
    return masses


def harmonic_eigen(masses: np.ndarray, b: float) -> tuple[np.ndarray, np.ndarray]:
    """Return sorted eigenfrequencies omega (N,) and orthonormal mass-weighted modes u (N, N), u[:, k].

    Operator: L = M^{-1/2} K M^{-1/2}, K = tridiag(-1, b + 2, -1), fixed ends (x_0 = x_{N+1} = 0).
    Sign convention: largest-magnitude entry of each eigenvector u[:, k] is positive.
    """
    n = len(masses)
    inv_sqrt_m = 1.0 / np.sqrt(masses)
    diag = (b + 2.0) / masses
    off = -inv_sqrt_m[:-1] * inv_sqrt_m[1:]
    # Build symmetric tridiagonal matrix for exact numpy eigh.
    mat = np.diag(diag) + np.diag(off, 1) + np.diag(off, -1)
    evals, evecs = np.linalg.eigh(mat)
    assert np.all(evals > 0.0), "Non-positive harmonic eigenvalue encountered"
    omega = np.sqrt(evals)
    # Deterministic sign convention for reproducibility.
    for k in range(n):
        idx = int(np.argmax(np.abs(evecs[:, k])))
        if evecs[idx, k] < 0.0:
            evecs[:, k] = -evecs[:, k]
    return omega, evecs


def participation_numbers(u: np.ndarray) -> np.ndarray:
    """Gamma(k) = (sum_j u_j^2)^2 / sum_j u_j^4 for columns of u."""
    num = np.sum(u * u, axis=0) ** 2
    den = np.sum(u ** 4, axis=0)
    return num / den


def aizenman_molchanov_rho(s: flint.arb, b: flint.arb, dm: flint.arb) -> flint.arb:
    """Exact closed-form supremum over a in R and E in [E_-, E_+] of E[|a - E m|^{-s}] for m ~ Unif[1-dm, 1+dm]."""
    one = flint.arb(1)
    e_minus = b / (one + dm)
    return (one / (one - s)) * (one / (e_minus * dm)) ** s


def aizenman_molchanov_b_crit(dm: flint.arb) -> flint.arb:
    """Best-s pinning bound b_AM(dm) = e * (1 + dm) / dm for one single-site fractional-moment sufficient estimate.

    Not a sharp or necessary threshold: standard 1D spectral theory gives a.s. exponential localization
    for any nonzero bounded i.i.d. mass disorder without requiring b > b_AM(dm).
    """
    one = flint.arb(1)
    return flint.arb(1).exp() * (one + dm) / dm


def transfer_matrix_lyapunov(masses: np.ndarray, b: float, lam: float) -> float:
    """Finite-chain Furstenberg Lyapunov exponent gamma(lam) for K q = lam M q, fixed spring=1.

    Recurrence: q_{j+1} = (b + 2 - lam * m_j) q_j - q_{j-1}.
    Returns (1/N) * sum_{j} ln ||v_j|| in exact log-rescaled transfer matrix evolution.
    """
    n = len(masses)
    v0, v1 = 1.0, 0.0
    log_sum = 0.0
    for j in range(n):
        c = (b + 2.0) - lam * masses[j]
        nxt = c * v0 - v1
        v1 = v0
        v0 = nxt
        norm = math.hypot(v0, v1)
        log_sum += math.log(norm)
        inv = 1.0 / norm
        v0 *= inv
        v1 *= inv
    return log_sum / n


def assert_close(a: float, b: float, tol: float, label: str) -> None:
    diff = abs(a - b)
    if not (diff <= tol):
        raise AssertionError(f"{label}: |{a} - {b}| = {diff} > {tol}")
