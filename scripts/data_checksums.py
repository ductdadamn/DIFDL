#!/usr/bin/env python3
"""SHA-256 checksums for a released dataset folder (make once, verify on every machine that uses it).

  python scripts/data_checksums.py make   <root>     # writes <root>/SHA256SUMS (+ <root>/SHA256SUMS.stats.json)
  python scripts/data_checksums.py verify <root>     # exit 1 on any missing / extra / changed file

SHA256SUMS uses the coreutils format ("<hash>  <relative/path>", sorted, '/' separators), so on Linux
`cd <root> && sha256sum -c --quiet SHA256SUMS` gives the same answer without this script.
The stats file (file count + bytes per top-level folder) is for a quick look; `verify` only trusts SHA256SUMS.
Stdlib only (Python 3.8+).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SUMS = "SHA256SUMS"
SKIP = {SUMS, SUMS + ".stats.json"}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def list_files(root: Path) -> list[str]:
    out = []
    for dp, dns, fns in os.walk(root):
        dns[:] = sorted(d for d in dns if not d.startswith("."))
        for fn in fns:
            rel = (Path(dp) / fn).relative_to(root).as_posix()
            if rel not in SKIP and not fn.startswith("."):
                out.append(rel)
    return sorted(out)


def hash_all(root: Path, rels: list[str], workers: int) -> dict[str, str]:
    done, res = 0, {}
    with ThreadPoolExecutor(workers) as ex:
        for rel, h in zip(rels, ex.map(lambda r: sha256(root / r), rels)):
            res[rel] = h
            done += 1
            if done % 2000 == 0:
                print(f"  hashed {done}/{len(rels)}", flush=True)
    return res


def read_sums(path: Path) -> dict[str, str]:
    out = {}
    for ln in path.read_text(encoding="utf-8").splitlines():
        if ln.strip():
            h, rel = ln.split("  ", 1)
            out[rel] = h
    return out


def make(root: Path, workers: int):
    rels = list_files(root)
    if not rels:
        raise SystemExit(f"[ERROR] no files under {root}")
    sums = hash_all(root, rels, workers)
    (root / SUMS).write_text("".join(f"{sums[r]}  {r}\n" for r in rels), encoding="utf-8")
    stats = defaultdict(lambda: {"files": 0, "bytes": 0})
    for r in rels:
        top = "/".join(r.split("/")[:2]) if "/" in r else "."
        stats[top]["files"] += 1
        stats[top]["bytes"] += (root / r).stat().st_size
    total = {"files": len(rels), "bytes": sum(v["bytes"] for v in stats.values())}
    (root / (SUMS + ".stats.json")).write_text(json.dumps({"total": total, "by_folder": dict(sorted(stats.items()))},
                                                          indent=1), encoding="utf-8")
    print(f"[OK] {len(rels)} files, {total['bytes'] / 2**30:.2f} GB -> {root / SUMS}")
    for k, v in sorted(stats.items()):
        print(f"   {k:40s} {v['files']:7d} files  {v['bytes'] / 2**20:9.1f} MB")


def verify(root: Path, workers: int) -> int:
    if not (root / SUMS).exists():
        raise SystemExit(f"[ERROR] {root / SUMS} not found - wrong folder, or the release was not made with `make`")
    want = read_sums(root / SUMS)
    have = set(list_files(root))
    missing = sorted(set(want) - have)
    extra = sorted(have - set(want))
    got = hash_all(root, sorted(set(want) & have), workers)
    changed = sorted(r for r, h in got.items() if h != want[r])
    for name, items in (("MISSING", missing), ("EXTRA", extra), ("CHANGED", changed)):
        for r in items[:20]:
            print(f"[{name}] {r}")
        if len(items) > 20:
            print(f"[{name}] ... {len(items) - 20} more")
    if missing or extra or changed:
        print(f"[FAIL] {len(missing)} missing, {len(extra)} extra, {len(changed)} changed (of {len(want)} listed)")
        return 1
    print(f"[OK] all {len(want)} files match {root / SUMS}")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "verify"])
    ap.add_argument("root", type=Path)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    root = args.root.resolve()
    if args.mode == "make":
        make(root, args.workers)
    else:
        sys.exit(verify(root, args.workers))


if __name__ == "__main__":
    main()
