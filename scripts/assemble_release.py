#!/usr/bin/env python3
"""Merge the saved outputs of notebooks 01-07 into ONE release folder (-> one private Kaggle Dataset).

Every attached notebook output that holds data_synth/ or data_synth_stress/ is merged (copied) into
  <out>/data_synth/...           lama/ sd15/ anytext/ textdiffuser/ tsroie/ sd15_textdemo/ splits/ qa/ manifest_*.jsonl ...
  <out>/data_synth_stress/...    <gen>/test_qf{70,50}/ + stress_manifest.json
  <out>/RELEASE.json             release name, source notebook + version of every folder, git commit, file counts
  <out>/SHA256SUMS               (scripts/data_checksums.py make)
A file present in two notebooks must be byte-identical (e.g. splits/findit2_clean_*.txt from nb01 and nb06), else STOP.
Excluded: ocr_cache/ (OCR intermediates, only needed to re-run nb01) unless --with-ocr-cache.

  python scripts/assemble_release.py --name difdl-synth-v2 --out /kaggle/working/difdl-synth-v2 \
      --expect nb01-prep=1 nb02-lama=1 nb03-anytext=1 nb04-sd15=1 nb05-jpeg=4 nb06-tsroie=1 nb07-textdiffuser=1
(the versions are typed by hand from docs/DATA_SYNTH.md: Kaggle does not expose the input version inside the session)
"""

from __future__ import annotations

import argparse
import filecmp
import json
import shutil
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from data_checksums import make as make_sums

ROOTS = ("data_synth", "data_synth_stress")
EXCLUDE_DIRS = {"ocr_cache", "_tmp"}


def find_sources(inp: Path) -> dict[str, list[Path]]:
    """{notebook slug: [its data_synth / data_synth_stress dirs]} (slug = folder just above the root)."""
    out = {}
    for name in ROOTS:
        for d in sorted(inp.rglob(name)):
            if d.is_dir() and d.parent.name not in ROOTS:
                out.setdefault(d.parent.name, []).append(d)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="release name, e.g. difdl-synth-v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--expect", nargs="+", required=True, help="slug=version for every notebook that must be attached")
    ap.add_argument("--with-ocr-cache", action="store_true")
    args = ap.parse_args()
    expect = dict(x.split("=", 1) for x in args.expect)
    excl = EXCLUDE_DIRS - ({"ocr_cache"} if args.with_ocr_cache else set())

    src = find_sources(args.input_root)
    missing, unexpected = sorted(set(expect) - set(src)), sorted(set(src) - set(expect))
    if missing or unexpected:
        raise SystemExit(f"[STOP] attached notebook outputs {sorted(src)} != expected {sorted(expect)}.\n"
                         f"       missing (Add Input them): {missing}\n       unexpected (remove or add to --expect): {unexpected}")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"[STOP] {args.out} is not empty - a release is built once, into an empty folder")

    origin, conflicts, per_src = {}, [], Counter()
    for slug, dirs in src.items():
        for d in dirs:
            for f in sorted(p for p in d.rglob("*") if p.is_file()):
                rel_in = f.relative_to(d)
                if set(rel_in.parts[:-1]) & excl:
                    continue
                rel = Path(d.name) / rel_in
                dst = args.out / rel
                if dst.exists():
                    if not filecmp.cmp(f, dst, shallow=False):
                        conflicts.append(f"{rel}: {origin[rel]} != {slug}")
                    continue
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst)
                origin[rel] = slug
                per_src[slug] += 1
    if conflicts:
        raise SystemExit("[STOP] same file, different content in two notebooks:\n  " + "\n  ".join(conflicts[:20]))

    folders = Counter()
    for rel, slug in origin.items():
        folders[(("/".join(rel.parts[:2])), slug)] += 1
    try:
        commit = subprocess.run(["git", "-C", str(Path(__file__).parent), "log", "-1", "--format=%h"],
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = "?"
    release = {"name": args.name, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M"),
               "assembled_with_commit": commit,
               "sources": {s: {"kaggle": f"mitepiccagole/{s}", "version": int(v) if v.isdigit() else v,
                               "files": per_src[s]} for s, v in sorted(expect.items())},
               "folders": {f"{k}": {"from": s, "files": n} for (k, s), n in sorted(folders.items())},
               "excluded_dirs": sorted(excl), "docs": "docs/DATA_SYNTH.md (rules of use), docs/TEAM_NOTES.md"}
    (args.out / "RELEASE.json").write_text(json.dumps(release, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(release["sources"], indent=1))
    for (k, s), n in sorted(folders.items()):
        print(f"   {k:40s} {n:7d} files  <- {s}")
    make_sums(args.out, 8)


if __name__ == "__main__":
    main()
