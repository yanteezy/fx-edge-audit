"""Lint the research vault: frontmatter, allowed types/statuses, broken wikilinks.

Usage: python src/vault_lint.py [vault_root]
Exit code 1 if any frontmatter error is found. Broken links are reported, not fatal:
notes for later phases are linked before they exist.
"""
import re
import sys
from pathlib import Path

import yaml

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "docs"
REQUIRED = {"type", "status", "tags", "created", "updated", "sources"}
TYPES = {"concept", "trade-review", "entry-type", "exit-type", "parameter", "method", "journal", "analysis",
         "pattern", "decision", "situation", "source", "session", "playbook-setup"}
STATUSES = {"draft", "reviewed", "hypothesis", "confirmed", "rejected", "insufficient_oos"}
LINK = re.compile(r"!?\[\[([^\]|#]+)")


def frontmatter(text):
    if not text.startswith("---"):
        return None
    end = text.find("\n---", 3)
    return yaml.safe_load(text[3:end]) if end > 0 else None


def check(path, names):
    errors, broken = [], set()
    text = path.read_text(encoding="utf-8")
    try:
        fm = frontmatter(text)
    except yaml.YAMLError as e:
        return [f"YAML error: {e}".splitlines()[0]], broken
    if fm is None:
        errors.append("no frontmatter")
    else:
        if fm.get("type") == "playbook-setup":
            missing = {"type", "status", "setup_id", "n_trades", "p_win", "expected_r"} - fm.keys()
        else:
            missing = REQUIRED - fm.keys()
        if missing:
            errors.append(f"missing keys: {sorted(missing)}")
        if fm.get("type") not in TYPES:
            errors.append(f"bad type: {fm.get('type')}")
        if fm.get("status") not in STATUSES:
            errors.append(f"bad status: {fm.get('status')}")
    body = re.sub(r"```.*?```", "", text, flags=re.S)  # links inside code blocks are examples
    for target in LINK.findall(body):
        t = target.strip()
        if t and t != "..." and Path(t).name.lower() not in names:
            broken.add(t)
    return errors, broken


def main():
    names = {p.stem.lower() for p in ROOT.rglob("*.md")} | {p.name.lower() for p in ROOT.rglob("*") if p.is_file()}
    names |= {p.name.lower() for p in ROOT.rglob("*") if p.is_dir()}
    bad, links = 0, {}
    for p in sorted(ROOT.rglob("*.md")):
        if "Templates" in p.parts or ".obsidian" in p.parts or p.name == "CLAUDE.md":
            continue
        errors, broken = check(p, names)
        rel = p.relative_to(ROOT)
        for e in errors:
            bad += 1
            print(f"ERROR {rel}: {e}")
        for b in broken:
            links.setdefault(b, []).append(rel.name)
    print(f"\n{bad} frontmatter errors; {len(links)} missing link targets:")
    for t, srcs in sorted(links.items()):
        print(f"  [[{t}]] <- {len(srcs)} notes ({', '.join(sorted(srcs)[:3])}{'…' if len(srcs) > 3 else ''})")
    return 1 if bad else 0


if __name__ == "__main__":
    # self-check of the link regex
    assert LINK.findall("a [[X|y]] ![[Z.base]] [[W#h]]") == ["X", "Z.base", "W"]
    sys.exit(main())
