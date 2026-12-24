"""Inventory YouTube links in .txt files under a folder -> data/video/manifest.csv (merges, never drops rows).

Usage: python src/video_links.py "path/to/videos"
Playlists are listed as source_type=youtube, kind=playlist and NOT expanded.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data" / "video" / "manifest.csv"
COLS = ["id", "source_type", "kind", "url", "path", "source_txt", "course", "note", "status", "access_method"]
URL = re.compile(r"https?://(?:www\.|m\.)?(?:youtube\.com/(?:watch\?[^\s]*v=|shorts/|live/|playlist\?[^\s]*list=)|youtu\.be/)"
                 r"[\w\-]+[^\s]*", re.I)


def normalise(u: str) -> tuple[str, str, str]:
    """(kind, id, canonical url)."""
    m = re.search(r"[?&]list=([\w\-]+)", u)
    if "playlist" in u and m:
        return "playlist", m.group(1), f"https://www.youtube.com/playlist?list={m.group(1)}"
    m = re.search(r"(?:v=|youtu\.be/|shorts/|live/)([\w\-]{11})", u)
    if not m:
        raise ValueError(f"no video id in {u}")
    return "video", m.group(1), f"https://www.youtube.com/watch?v={m.group(1)}"


def scan(folder: Path) -> pd.DataFrame:
    rows = []
    for txt in sorted(folder.rglob("*.txt")):
        lines = txt.read_text(encoding="utf-8-sig", errors="replace").splitlines()
        for i, line in enumerate(lines, 1):
            for u in URL.findall(line):
                kind, vid, url = normalise(u)
                prev = [x for x in lines[max(0, i - 2):i - 1] if not URL.search(x)]  # a title line above the link, not another link
                ctx = " ".join(s.strip() for s in [*prev, line.replace(u, "")] if s.strip())
                rows.append({"id": vid, "source_type": "youtube", "kind": kind, "url": url, "path": "",
                             "source_txt": f"{txt.relative_to(folder.parent).as_posix()}:{i}",
                             "course": txt.parent.relative_to(folder.parent).as_posix(), "note": ctx,
                             "status": "needs_user" if kind == "playlist" else "pending_access_decision",
                             "access_method": ""})
    for f in sorted(folder.rglob("*")):
        if f.suffix.lower() in {".mp4", ".mkv", ".mov", ".webm", ".avi"}:
            rows.append({"id": f.stem, "source_type": "local", "kind": "video", "url": "",
                         "path": f.relative_to(folder.parent).as_posix(), "source_txt": "",
                         "course": f.parent.relative_to(folder.parent).as_posix(), "note": "",
                         "status": "pending", "access_method": "local"})
    return pd.DataFrame(rows, columns=COLS)


def _self_check():
    assert normalise("https://youtu.be/abcdefghijk")[2] == "https://www.youtube.com/watch?v=abcdefghijk"
    assert normalise("https://www.youtube.com/shorts/abcdefghijk?feature=x")[1] == "abcdefghijk"
    assert normalise("https://youtube.com/watch?t=5&v=abcdefghijk")[1] == "abcdefghijk"
    assert normalise("https://www.youtube.com/playlist?list=PL123")[0] == "playlist"


if __name__ == "__main__":
    _self_check()
    new = scan(Path(sys.argv[1]))
    old = pd.read_csv(MANIFEST, dtype=str).fillna("") if MANIFEST.exists() else pd.DataFrame(columns=COLS)
    key = lambda d: d["source_type"] + ":" + d["id"]
    dup = new[key(new).isin(set(key(old))) | key(new).duplicated()]
    m = pd.concat([old, new[~key(new).isin(set(key(old))) & ~key(new).duplicated()]], ignore_index=True)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(MANIFEST, index=False)
    print(f"found {len(new)} ({(new.source_type == 'youtube').sum()} youtube, {(new.kind == 'playlist').sum()} playlists), "
          f"duplicates skipped {len(dup)}, manifest rows {len(m)} -> {MANIFEST}")
