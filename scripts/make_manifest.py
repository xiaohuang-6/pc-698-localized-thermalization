"""Build or verify SHA-256 manifest.json deterministically."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.enforce_no_optimize()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def tracked_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        parts = rel.parts
        if ".git" in parts or "__pycache__" in parts:
            continue
        if p.name == "manifest.json":
            continue
        if p.is_file():
            files.append(p)
    return files


def build_manifest(root: Path) -> dict:
    entries = {}
    for p in tracked_files(root):
        rel_str = p.relative_to(root).as_posix()
        entries[rel_str] = sha256_file(p)
    return {"schema": "pc698-sha256-manifest-v1", "files": entries}


def verify_manifest(root: Path, manifest_path: Path) -> tuple[bool, list[str]]:
    if not manifest_path.exists():
        return False, ["manifest.json missing"]
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = m.get("files", {})
    actual_paths = {p.relative_to(root).as_posix(): p for p in tracked_files(root)}
    errors: list[str] = []
    for rel, h_exp in sorted(expected.items()):
        if rel not in actual_paths:
            errors.append(f"MISSING: {rel}")
            continue
        h_act = sha256_file(actual_paths[rel])
        if h_act != h_exp:
            errors.append(f"HASH_MISMATCH: {rel} ({h_act[:12]} != {h_exp[:12]})")
    for rel in sorted(actual_paths):
        if rel not in expected:
            errors.append(f"UNTRACKED_EXTRA: {rel}")
    return (len(errors) == 0), errors


def main() -> None:
    root = common.REPO_ROOT
    mpath = root / "manifest.json"
    if len(sys.argv) >= 2 and sys.argv[1] == "--build":
        obj = build_manifest(root)
        common.write_json_deterministic(mpath, obj)
        print(f"MANIFEST BUILT | files={len(obj['files'])}")
        return
    if len(sys.argv) >= 2 and sys.argv[1] == "--verify":
        target_root = Path(sys.argv[2]).resolve() if len(sys.argv) >= 3 else root
        ok, errs = verify_manifest(target_root, target_root / "manifest.json")
        if not ok:
            for e in errs:
                print(e, file=sys.stderr)
            sys.exit(1)
        m = json.loads((target_root / "manifest.json").read_text(encoding="utf-8"))
        print(f"MANIFEST OK | files={len(m['files'])}")
        return
    print("Usage: make_manifest.py [--build | --verify [root]]", file=sys.stderr)
    sys.exit(2)


if __name__ == "__main__":
    main()
