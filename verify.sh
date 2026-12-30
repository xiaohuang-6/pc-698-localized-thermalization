#!/usr/bin/env bash
set -euo pipefail

# Refuse Python optimization flags (-O / -OO / PYTHONOPTIMIZE) unconditionally with literal exit 2.
if [[ "${PYTHONOPTIMIZE:-}" != "" && "${PYTHONOPTIMIZE:-}" != "0" ]]; then
  echo "ERROR: PYTHONOPTIMIZE is forbidden (exit 2)." >&2
  exit 2
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$REPO_ROOT"

export PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "=== 1. Hygiene & Anti-Leak Check ==="
python3 -B scripts/check_hygiene.py "$REPO_ROOT"

echo "=== 2. Manifest SHA-256 Verification ==="
python3 -B scripts/make_manifest.py --verify "$REPO_ROOT"

echo "=== 3. Zero-Warning ISO C++17 Compile & Cross-Check ==="
TMP_BIN="$(mktemp -t pc698_cc_XXXXXX)"
TMP_CPP_JSON="$(mktemp -t pc698_cc_json_XXXXXX.json)"
trap 'rm -f "$TMP_BIN" "$TMP_CPP_JSON"' EXIT
g++ -std=c++17 -O2 -Wall -Wextra -Werror -o "$TMP_BIN" cpp/pc698_crosscheck.cpp -lm
"$TMP_BIN" --crosscheck "$TMP_CPP_JSON"
diff -u data/cpp_crosscheck.json "$TMP_CPP_JSON"
echo "CPP_JSON_BYTE_IDENTICAL=PASS"

echo "=== 4. Recompute Theorems 1-5 & Dynamic Literature Audit (Byte-Identical Check) ==="
TMP_DATA="$(mktemp -d -t pc698_repro_XXXXXX)"
trap 'rm -rf "$TMP_BIN" "$TMP_CPP_JSON" "$TMP_DATA"' EXIT
cp -a data/md_sweep.json data/cpp_crosscheck.json "$TMP_DATA/"
# Run verification into isolated temp comparison by backing up data/ hashes first.
python3 -B -c '
import hashlib, json, pathlib
d = pathlib.Path("data")
h = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.json"))}
pathlib.Path("'"$TMP_DATA"'/orig_hashes.json").write_text(json.dumps(h, sort_keys=True))
'
python3 -B scripts/prove_theorem_1.py
python3 -B scripts/prove_theorem_2.py
python3 -B scripts/prove_theorem_3.py
python3 -B scripts/prove_theorem_4.py
python3 -B scripts/prove_theorem_5.py
python3 -B scripts/audit_literature.py

python3 -B -c '
import hashlib, json, pathlib, sys
d = pathlib.Path("data")
orig = json.loads(pathlib.Path("'"$TMP_DATA"'/orig_hashes.json").read_text())
cur = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(d.glob("*.json"))}
if orig != cur:
    for k in sorted(set(orig) | set(cur)):
        if orig.get(k) != cur.get(k):
            print(f"DRIFT: {k} {orig.get(k)} != {cur.get(k)}", file=sys.stderr)
    sys.exit(1)
print(f"DATA_REPRO_BYTE_IDENTICAL=PASS ({len(cur)} files)")
'

echo "=== 5. Adversarial Tamper Suite (34 Tests) ==="
python3 -B scripts/test_tamper.py

echo "=== 6. Final Manifest & Hygiene Check ==="
python3 -B scripts/check_hygiene.py "$REPO_ROOT"
python3 -B scripts/make_manifest.py --verify "$REPO_ROOT"
echo "VERIFY_ALL=PASS"
