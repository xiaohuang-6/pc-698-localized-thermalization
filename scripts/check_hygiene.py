"""Hygiene, anti-leak, zero-bytecode, zero-PDF, and Markdown math/structure checker for PC-698."""

from __future__ import annotations

import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402

common.enforce_no_optimize()

LEAK_PATTERNS = [
    r"/pscratch",
    r"/global/",
    r"xhuang6",
    r"xiao\.huang@alumni\.emory\.edu",
    r"answer_keys",
    r"OPENPHYSICS-BENCH CANARY",
    r"gho_[A-Za-z0-9]{20,}",
    r"ghp_[A-Za-z0-9]{20,}",
]

FORBIDDEN_EXTS = {".pdf", ".tex", ".pyc", ".pyo", ".png", ".jpg", ".jpeg", ".o", ".so", ".a"}


def check_math_delimiters(text: str, fname: str) -> list[str]:
    """Check balanced $$ and $ delimiters outside fenced code blocks and inline backticks."""
    errs: list[str] = []
    # Strip fenced code blocks.
    no_fence = re.sub(r"```.*?```", "", text, flags=re.S)
    # Strip inline backtick code spans.
    no_code = re.sub(r"`[^`\n]*`", "", no_fence)
    # Strip escaped dollar signs.
    no_esc = no_code.replace(r"\$", "")
    dd_count = len(re.findall(r"\$\$", no_esc))
    if dd_count % 2 != 0:
        errs.append(f"{fname}: unbalanced $$ count ({dd_count})")
    no_dd = no_esc.replace("$$", "")
    s_count = no_dd.count("$")
    if s_count % 2 != 0:
        errs.append(f"{fname}: unbalanced $ count ({s_count})")
    return errs


def check_markdown_structure(text: str, fname: str, is_issue: bool = False) -> list[str]:
    errs: list[str] = []
    in_fence = False
    for i, line in enumerate(text.splitlines(), 1):
        if line.strip().startswith("```"):
            in_fence = not in_fence
        if re.match(r"^\s*>\s*```math", line):
            errs.append(f"{fname}:{i}: forbidden blockquote math fence (> ```math)")
        if is_issue and (not in_fence) and re.match(r"^####\s+", line):
            errs.append(f"{fname}:{i}: forbidden nested #### header in issue body")
        if is_issue and (not in_fence) and re.match(r"^#{1,2}\s+", line):
            errs.append(f"{fname}:{i}: unexpected H1/H2 header in issue body")
    if is_issue:
        headers = [l for l in text.splitlines() if re.match(r"^###\s+", l)]
        if len(headers) != 18:
            errs.append(f"{fname}: expected exactly 18 '### ' headers, got {len(headers)}")
    return errs


def audit_tree(root: Path) -> tuple[int, int, list[str]]:
    errs: list[str] = []
    pyc_count = 0
    leak_hits = 0
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if ".git" in rel.parts:
            continue
        if p.is_file():
            if p.suffix.lower() in {".pyc", ".pyo"} or "__pycache__" in rel.parts:
                pyc_count += 1
                errs.append(f"BYTECODE: {rel}")
            elif p.suffix.lower() in FORBIDDEN_EXTS:
                errs.append(f"FORBIDDEN_EXT: {rel}")
            # Scan text files for leak patterns (skip self pattern definition in check_hygiene.py & test_tamper.py).
            if rel.as_posix() not in {"scripts/check_hygiene.py", "scripts/test_tamper.py"}:
                try:
                    txt = p.read_text(encoding="utf-8")
                except UnicodeDecodeError:
                    errs.append(f"NON_UTF8_FILE: {rel}")
                    continue
                for pat in LEAK_PATTERNS:
                    if re.search(pat, txt):
                        leak_hits += 1
                        errs.append(f"LEAK_HIT({pat}): {rel}")
                if p.suffix.lower() == ".md":
                    errs.extend(check_math_delimiters(txt, rel.as_posix()))
                    errs.extend(check_markdown_structure(txt, rel.as_posix(), is_issue=False))
    return pyc_count, leak_hits, errs


def main() -> None:
    target = Path(sys.argv[1]).resolve() if len(sys.argv) >= 2 and sys.argv[1] != "--issue" else common.REPO_ROOT
    if len(sys.argv) >= 3 and sys.argv[1] == "--issue":
        ipath = Path(sys.argv[2]).resolve()
        txt = ipath.read_text(encoding="utf-8")
        errs = check_math_delimiters(txt, ipath.name) + check_markdown_structure(txt, ipath.name, is_issue=True)
        for pat in LEAK_PATTERNS:
            if re.search(pat, txt):
                errs.append(f"LEAK_HIT({pat}): {ipath.name}")
        if errs:
            for e in errs:
                print(e, file=sys.stderr)
            sys.exit(1)
        print(f"ISSUE_HYGIENE OK | {ipath.name}")
        return

    pyc_count, leak_hits, errs = audit_tree(target)
    if errs:
        for e in errs:
            print(e, file=sys.stderr)
        sys.exit(1)
    print(f"HYGIENE OK | PYC_COUNT={pyc_count} | LEAK_HITS={leak_hits}")


if __name__ == "__main__":
    main()
