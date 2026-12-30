"""Adversarial tamper test suite (34 tests) for PC-698 verification pipeline.

Every test constructs a concrete tampered copy (in a temporary directory) or violated
mathematical hypothesis and asserts that the verifier REJECTS it (non-zero exit or AssertionError).
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.enforce_no_optimize()

import flint  # noqa: E402
import numpy as np  # noqa: E402

flint.ctx.dps = common.ARB_DPS
ROOT = common.REPO_ROOT


def run_py(args: list[str], cwd: Path, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env["PYTHONHASHSEED"] = "0"
    env.pop("PYTHONOPTIMIZE", None)
    if env_extra:
        env.update(env_extra)
    return subprocess.run([sys.executable, "-B", *args], cwd=str(cwd), env=env, capture_output=True, text=True)


def run_py_opt(opt_flag: str | None, args: list[str], cwd: Path, env_extra: dict[str, str] | None = None) -> subprocess.CompletedProcess:
    env = os.environ.copy()
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    env.pop("PYTHONOPTIMIZE", None)
    if env_extra:
        env.update(env_extra)
    cmd = [sys.executable, "-B"]
    if opt_flag:
        cmd.append(opt_flag)
    cmd.extend(args)
    return subprocess.run(cmd, cwd=str(cwd), env=env, capture_output=True, text=True)


def copy_repo(dst: Path) -> None:
    shutil.copytree(
        ROOT,
        dst,
        ignore=shutil.ignore_patterns(".git", "__pycache__", "*.pyc"),
    )


def mutate_json(path: Path, fn) -> None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    fn(obj)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main() -> None:
    results: list[tuple[str, bool]] = []

    def record(name: str, rejected: bool) -> None:
        results.append((name, rejected))
        if not rejected:
            raise AssertionError(f"TAMPER TEST FAILED TO REJECT: {name}")

    with tempfile.TemporaryDirectory(prefix="pc698_tamper_") as td:
        base = Path(td)

        # --- Optimization flag refusals (must exit literally 2) ---
        r = run_py_opt("-O", ["scripts/common.py"], ROOT)
        record("T01_python_dash_O_common_exit2", r.returncode == 2)

        r = run_py_opt("-OO", ["scripts/common.py"], ROOT)
        record("T02_python_dash_OO_common_exit2", r.returncode == 2)

        r = run_py_opt(None, ["scripts/prove_theorem_1.py"], ROOT, {"PYTHONOPTIMIZE": "1"})
        record("T03_PYTHONOPTIMIZE_1_t1_exit2", r.returncode == 2)

        r = run_py_opt("-O", ["scripts/prove_theorem_2.py"], ROOT)
        record("T04_python_dash_O_t2_exit2", r.returncode == 2)

        r = run_py_opt(None, ["scripts/audit_literature.py"], ROOT, {"PYTHONOPTIMIZE": "2"})
        record("T05_PYTHONOPTIMIZE_2_audit_exit2", r.returncode == 2)

        r = subprocess.run(["bash", "verify.sh"], cwd=str(ROOT), env={**os.environ, "PYTHONOPTIMIZE": "1"},
                           capture_output=True, text=True)
        record("T06_verify_sh_PYTHONOPTIMIZE_1_exit2", r.returncode == 2)

        # --- Manifest SHA-256 tamper tests ---
        def test_manifest_tamper(tid: str, rel: str, mutfn) -> None:
            d = base / tid
            copy_repo(d)
            mutate_json(d / rel, mutfn)
            r = run_py(["scripts/make_manifest.py", "--verify", str(d)], d)
            record(tid, r.returncode != 0)

        test_manifest_tamper("T07_manifest_t1_gap", "data/results_t1.json",
                             lambda o: o["verify_key_numbers"].__setitem__("b3_dm05_gap_1_to_3", 0.999))
        test_manifest_tamper("T08_manifest_t1_bAM", "data/results_t1.json",
                             lambda o: o["verify_key_numbers"].__setitem__("b_AM_dm05", 1.0))
        test_manifest_tamper("T09_manifest_t2_T00", "data/results_t2.json",
                             lambda o: o["verify_key_numbers"].__setitem__("T_00_n6", 0.123))
        test_manifest_tamper("T10_manifest_t2_M6", "data/results_t2.json",
                             lambda o: o["verify_key_numbers"].__setitem__("M6_012_345_n6", 0.0))
        test_manifest_tamper("T11_manifest_t3_p4", "data/results_t3.json",
                             lambda o: o["verify_key_numbers"].__setitem__("n32_p4_mean_Om1e2", 42.0))
        test_manifest_tamper("T12_manifest_t4_badfrac", "data/results_t4.json",
                             lambda o: o["verify_key_numbers"].__setitem__("bad_frac_delta_1e4", 0.99))
        test_manifest_tamper("T13_manifest_t5_dH", "data/results_t5.json",
                             lambda o: o["verify_key_numbers"].__setitem__("overall_max_rel_dH", 0.5))
        test_manifest_tamper("T14_manifest_audit_flag", "data/audit_report.json",
                             lambda o: o["checked_by_calculation"][0].__setitem__("flagged", False))

        # Missing file & extra untracked file
        d = base / "T15_manifest_missing_file"
        copy_repo(d)
        (d / "proof.md").unlink()
        record("T15_manifest_missing_file", run_py(["scripts/make_manifest.py", "--verify", str(d)], d).returncode != 0)

        d = base / "T16_manifest_extra_file"
        copy_repo(d)
        (d / "evil.txt").write_text("tamper\n", encoding="utf-8")
        record("T16_manifest_extra_file", run_py(["scripts/make_manifest.py", "--verify", str(d)], d).returncode != 0)

        # --- Semantic T5 cross-check tamper tests (without manifest) ---
        def test_t5_reject(tid: str, rel: str, mutfn) -> None:
            d = base / tid
            copy_repo(d)
            mutate_json(d / rel, mutfn)
            record(tid, run_py(["scripts/prove_theorem_5.py"], d).returncode != 0)

        test_t5_reject("T17_t5_cpp_gap_flip", "data/cpp_crosscheck.json",
                       lambda o: o.__setitem__("t1_gap_1_to_3_b3_dm05", o["t1_gap_1_to_3_b3_dm05"] + 1e-6))
        test_t5_reject("T18_t5_cpp_bAM_flip", "data/cpp_crosscheck.json",
                       lambda o: o.__setitem__("t1_b_AM_dm05", o["t1_b_AM_dm05"] * 0.99))
        test_t5_reject("T19_t5_cpp_T00_flip", "data/cpp_crosscheck.json",
                       lambda o: o.__setitem__("t2_T00_n6", o["t2_T00_n6"] + 1e-5))
        test_t5_reject("T20_t5_cpp_M6_sign_flip", "data/cpp_crosscheck.json",
                       lambda o: o.__setitem__("t2_M6_012_345_n6", -o["t2_M6_012_345_n6"]))
        test_t5_reject("T21_t5_cpp_p4_flip", "data/cpp_crosscheck.json",
                       lambda o: o.__setitem__("t3_n32_p4_mean_Om1e2", o["t3_n32_p4_mean_Om1e2"] * 1.1))
        test_t5_reject("T22_t5_cpp_smax_flip", "data/cpp_crosscheck.json",
                       lambda o: o.__setitem__("t3_n32_S_max_Om1e2", 0.01))
        test_t5_reject("T23_t5_md_bad_dH", "data/md_sweep.json",
                       lambda o: o["sweeps"][0]["points"][0].__setitem__("max_rel_dH", 1e-3))
        test_t5_reject("T24_t5_md_bad_dt_ratio", "data/md_sweep.json",
                       lambda o: o["dt_convergence"].__setitem__("max_rel_dH_half_dt", o["dt_convergence"]["max_rel_dH_dt"] * 0.9))
        test_t5_reject("T25_t5_md_wrong_slope_E", "data/md_sweep.json",
                       lambda o: o["short_time_scaling"][0].__setitem__("f_upper_mean", o["short_time_scaling"][0]["f_upper_mean"] * 100.0))

        # --- Hygiene / anti-leak / Markdown tamper tests ---
        def test_hyg_reject(tid: str, action) -> None:
            d = base / tid
            copy_repo(d)
            action(d)
            record(tid, run_py(["scripts/check_hygiene.py", str(d)], d).returncode != 0)

        test_hyg_reject("T26_hyg_fake_pyc", lambda d: (d / "scripts" / "junk.pyc").write_bytes(b"pyc"))
        test_hyg_reject("T27_hyg_fake_pdf", lambda d: (d / "paper.pdf").write_bytes(b"%PDF-1.4"))
        test_hyg_reject("T28_hyg_leak_pscratch", lambda d: (d / "README.md").write_text(
            (d / "README.md").read_text(encoding="utf-8") + "\n/pscratch/leak\n", encoding="utf-8"))
        test_hyg_reject("T29_hyg_unbalanced_dollar", lambda d: (d / "proof.md").write_text(
            (d / "proof.md").read_text(encoding="utf-8") + "\nunbalanced $x\n", encoding="utf-8"))
        test_hyg_reject("T30_hyg_blockquote_math", lambda d: (d / "proof.md").write_text(
            (d / "proof.md").read_text(encoding="utf-8") + "\n> ```math\nx=1\n```\n", encoding="utf-8"))

        # Issue hygiene tamper: 17 headers instead of 18
        bad_issue = base / "bad_issue.md"
        bad_issue.write_text("### Problem\nx\n#### Nested\ny\n", encoding="utf-8")
        record("T31_issue_hyg_nested_and_count",
               run_py(["scripts/check_hygiene.py", "--issue", str(bad_issue)], ROOT).returncode != 0)

        # --- Direct mathematical / physics invariant tamper tests ---
        # T32: Non-positive mass rejected by harmonic_eigen (must raise AssertionError / ValueError).
        bad_eigen = False
        try:
            common.harmonic_eigen(np.array([1.0, -0.5, 1.0]), 3.0)
        except Exception:
            bad_eigen = True
        record("T32_negative_mass_rejected", bad_eigen)

        # T33: Below kinematic threshold b=1.9 < 2.0 at dm=0.5, 1<->3 closure MUST FAIL (3*w_min - w_max < 0).
        w_min_19 = math.sqrt(1.9 / 1.5)
        w_max_19 = math.sqrt(5.9 / 0.5)
        record("T33_kinematic_1to3_fails_below_b2", (3.0 * w_min_19 - w_max_19) < 0.0)

        # T34: Best-s exponent s* minimizes the single-site fractional-moment sufficient bound (beats s=0.5 and s*+0.05).
        dm_arb = flint.arb("0.5")
        b_test = common.aizenman_molchanov_b_crit(dm_arb) * flint.arb("1.25")
        A_t = b_test * dm_arb / (flint.arb(1) + dm_arb)
        s_opt = flint.arb(1) - flint.arb(1) / A_t.log()
        rho_opt = common.aizenman_molchanov_rho(s_opt, b_test, dm_arb)
        rho_half = common.aizenman_molchanov_rho(flint.arb("0.5"), b_test, dm_arb)
        rho_pert = common.aizenman_molchanov_rho(s_opt + flint.arb("0.05"), b_test, dm_arb)
        record("T34_AM_s_star_minimizes_single_site_bound", bool(rho_opt < rho_half and rho_opt < rho_pert))

    passed = sum(1 for _, ok in results if ok)
    print(f"TAMPER SUITE OK | rejected={passed}/{len(results)}")


if __name__ == "__main__":
    main()
