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
import time
from concurrent.futures import ThreadPoolExecutor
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


def _covers(full, part) -> bool:
    """True if `full` equals `part` except where `part` is empty ({} / [] / None / "")."""
    if part in ({}, [], None, ""):
        return True
    if isinstance(full, dict) and isinstance(part, dict):
        return set(part) <= set(full) and all(_covers(full[k], v) for k, v in part.items())
    return full == part


def fuller_json(a: Path, b: Path):
    """Two different copies of a JSON summary (e.g. splits/split_summary.json: nb01 has tsroie = {},
    nb06 has the T-SROIE counts). 'old' / 'new' = which copy contains the other; None = real conflict."""
    if a.suffix != ".json":
        return None
    try:
        ja, jb = (json.loads(x.read_text(encoding="utf-8")) for x in (a, b))
    except (OSError, ValueError):
        return None
    if _covers(ja, jb):
        return "old"
    if _covers(jb, ja):
        return "new"
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="release name, e.g. difdl-synth-v2")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--expect", nargs="+", required=True, help="slug=version for every notebook that must be attached")
    ap.add_argument("--with-ocr-cache", action="store_true")
    ap.add_argument("--workers", type=int, default=16)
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

    # 1) plan (cheap, serial): first notebook (sorted slug order) that has a path is its origin
    origin, srcpath, plan, dups, per_src = {}, {}, [], [], Counter()
    for slug in sorted(src):
        for d in src[slug]:
            for f in sorted(p for p in d.rglob("*") if p.is_file()):
                rel_in = f.relative_to(d)
                if set(rel_in.parts[:-1]) & excl:
                    continue
                rel = Path(d.name) / rel_in
                if rel in origin:
                    dups.append((f, rel, slug))
                    continue
                origin[rel], srcpath[rel] = slug, f
                plan.append((f, args.out / rel))
                per_src[slug] += 1
    print(f"[plan] {len(plan)} files to copy, {len(dups)} duplicates to compare "
          f"({', '.join(f'{s}={n}' for s, n in sorted(per_src.items()))})", flush=True)

    # 2) a file present in two notebooks must be byte-identical - checked BEFORE copying (fail fast)
    def differs(job):
        f, rel, slug = job
        return None if filecmp.cmp(f, srcpath[rel], shallow=False) else job
    with ThreadPoolExecutor(args.workers) as ex:
        diff = [j for j in ex.map(differs, dups) if j]
    conflicts, resolved = [], []
    for f, rel, slug in diff:
        kept = fuller_json(srcpath[rel], f)
        if kept is None:
            conflicts.append(f"{rel}: {origin[rel]} != {slug}")
            continue
        if kept == "new":
            srcpath[rel] = f
            plan = [(f if d == args.out / rel else x, d) for x, d in plan]
            per_src[origin[rel]] -= 1
            per_src[slug] += 1
            origin[rel], other = slug, origin[rel]
        else:
            other = slug
        resolved.append({"file": rel.as_posix(), "kept_from": origin[rel], "other": other,
                         "rule": "JSON identical except fields that are empty in the other copy"})
        print(f"[resolved] {rel.as_posix()}: kept {origin[rel]} (fills empty fields of {other})", flush=True)
    if conflicts:
        raise SystemExit("[STOP] same file, different content in two notebooks:\n  " + "\n  ".join(conflicts[:20]))

    # 3) copy in parallel: /kaggle/input is network-backed, many small files -> threads help a lot
    for dst in {dst.parent for _, dst in plan}:
        dst.mkdir(parents=True, exist_ok=True)
    t0, done = time.time(), 0
    with ThreadPoolExecutor(args.workers) as ex:
        for _ in ex.map(lambda job: shutil.copy2(*job), plan):
            done += 1
            if done % 2000 == 0 or done == len(plan):
                el = time.time() - t0
                print(f"  copied {done}/{len(plan)}  {el/60:.1f} min  ETA {el/done*(len(plan)-done)/60:.1f} min", flush=True)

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
               "excluded_dirs": sorted(excl), "resolved_duplicates": resolved, "docs": "docs/DATA_SYNTH.md (rules of use), docs/TEAM_NOTES.md"}
    (args.out / "RELEASE.json").write_text(json.dumps(release, indent=1, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(release["sources"], indent=1))
    for (k, s), n in sorted(folders.items()):
        print(f"   {k:40s} {n:7d} files  <- {s}")
    print(f"[hash] SHA256SUMS ...", flush=True)
    make_sums(args.out, 8)


if __name__ == "__main__":
    main()
