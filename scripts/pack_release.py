#!/usr/bin/env python3
"""Pack a VERIFIED release folder (output of nb08-release) into a few .tar files -> one private Kaggle Dataset.

Why: Kaggle could not create a Dataset from nb08's output (19k loose files -> repeated 502). A Dataset made of
a handful of large files is created reliably and downloads much faster. The release itself does NOT change:
the tars hold the exact bytes of nb08-release Version 1, checked against its SHA256SUMS before AND after packing.

  python scripts/pack_release.py --src auto --out /kaggle/working/difdl-synth-v2-tar \
      --release-sha 25e3441fa3981f29866ab34ffd9e0f8180e1ede27a63184791daf04de634b4e7

Output (<out>/):
  difdl-synth-v2.data_synth.tar          difdl-synth-v2/{RELEASE.json,SHA256SUMS,SHA256SUMS.stats.json,data_synth/...}
  difdl-synth-v2.data_synth_stress.tar   difdl-synth-v2/data_synth_stress/...
  RELEASE.json, SHA256SUMS, SHA256SUMS.stats.json   loose copies (to read without unpacking)
  TARS.sha256                            sha256 of each tar (coreutils format)
  PACK.json                              source path, release sha, tar sizes / member counts
Tars are uncompressed (PNG/JPG are already compressed) and deterministic (sorted, mtime 0, uid/gid 0), so packing
the same release twice gives byte-identical tars. Unpack:  for t in *.tar; do tar -xf "$t" -C <dir>; done
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
import tarfile
from pathlib import Path

from data_checksums import SUMS, read_sums, sha256, verify

META = ["RELEASE.json", SUMS, SUMS + ".stats.json"]


def find_src(inp: Path) -> Path:
    cands = sorted({p.parent for p in inp.rglob(SUMS) if (p.parent / "RELEASE.json").exists()})
    if len(cands) != 1:
        raise SystemExit(f"[STOP] expected exactly 1 release folder (with RELEASE.json + {SUMS}) under {inp}, "
                         f"found {len(cands)}: {[str(c) for c in cands]}")
    return cands[0]


def add(tf: tarfile.TarFile, path: Path, arcname: str):
    ti = tarfile.TarInfo(arcname)
    ti.size, ti.mtime, ti.mode, ti.uid, ti.gid, ti.uname, ti.gname = path.stat().st_size, 0, 0o644, 0, 0, "", ""
    with open(path, "rb") as f:
        tf.addfile(ti, f)


def check_tar(tar: Path, want: dict[str, str], prefix: str) -> dict[str, str]:
    """Re-read the tar and hash every member -> {rel: sha256}."""
    got = {}
    with tarfile.open(tar, "r:") as tf:
        for m in tf:
            if not m.isfile():
                continue
            rel = m.name[len(prefix):]
            h = hashlib.sha256()
            f = tf.extractfile(m)
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
            got[rel] = h.hexdigest()
    return got


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default="auto", help="release folder, or 'auto' = the one under --input-root")
    ap.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--release-sha", required=True, help="sha256 of RELEASE.json of the release to pack (DATA_SYNTH.md)")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    src = find_src(args.input_root) if args.src == "auto" else Path(args.src)
    name = json.loads((src / "RELEASE.json").read_text(encoding="utf-8"))["name"]
    print(f"[src] {src}  (release '{name}')", flush=True)

    # 1) it is the right release, and it is intact
    rs = sha256(src / "RELEASE.json")
    if rs != args.release_sha:
        raise SystemExit(f"[STOP] RELEASE.json sha256 {rs} != expected {args.release_sha}: wrong notebook version attached")
    want = read_sums(src / SUMS)
    if want.get("RELEASE.json") != rs:
        raise SystemExit("[STOP] RELEASE.json does not match its own SHA256SUMS line")
    if verify(src, args.workers):
        raise SystemExit("[STOP] source release does not match its SHA256SUMS - not packing")
    if args.out.exists() and any(args.out.iterdir()):
        raise SystemExit(f"[STOP] {args.out} is not empty")
    args.out.mkdir(parents=True, exist_ok=True)

    # 2) pack: one tar per top-level data folder, meta files go into the first one
    prefix = f"{name}/"
    groups = {}
    for rel in sorted(want):
        top = rel.split("/")[0]
        groups.setdefault(top if "/" in rel else "data_synth", []).append(rel)
    pack, tars = {"release": name, "release_json_sha256": rs, "source": str(src), "tars": {}}, []
    for top, rels in sorted(groups.items()):
        tar = args.out / f"{name}.{top}.tar"
        members = (META if top == "data_synth" else []) + [r for r in rels if r not in META]
        with tarfile.open(tar, "w", format=tarfile.GNU_FORMAT) as tf:
            for i, rel in enumerate(members, 1):
                add(tf, src / rel, prefix + rel)
                if i % 4000 == 0:
                    print(f"  {tar.name}: {i}/{len(members)}", flush=True)
        tars.append(tar)
        pack["tars"][tar.name] = {"members": len(members), "bytes": tar.stat().st_size}
        print(f"[tar] {tar.name}: {len(members)} files, {tar.stat().st_size / 2**20:.1f} MB", flush=True)

    # 3) self-check: every file of SHA256SUMS is in exactly one tar, with the same hash
    got = {}
    for tar in tars:
        g = check_tar(tar, want, prefix)
        dup = set(g) & set(got) - set(META)
        if dup:
            raise SystemExit(f"[STOP] files in two tars: {sorted(dup)[:5]}")
        got.update(g)
    missing = sorted(set(want) - set(got))
    changed = sorted(r for r in want if r in got and got[r] != want[r])
    extra = sorted(set(got) - set(want) - set(META))
    if missing or changed or extra:
        raise SystemExit(f"[FAIL] tar check: {len(missing)} missing, {len(changed)} changed, {len(extra)} extra "
                         f"e.g. {(missing + changed + extra)[:5]}")
    print(f"[OK] tars hold all {len(want)} files of {SUMS}, hashes match", flush=True)

    for m in META:
        shutil.copy2(src / m, args.out / m)
    with open(args.out / "TARS.sha256", "w", encoding="utf-8", newline="\n") as f:   # LF, for `sha256sum -c`
        f.write("".join(f"{sha256(t)}  {t.name}\n" for t in tars))
    (args.out / "PACK.json").write_text(json.dumps(pack, indent=1), encoding="utf-8")
    print((args.out / "TARS.sha256").read_text(encoding="utf-8"), end="")
    print(f"[OK] packed -> {args.out}")


if __name__ == "__main__":
    sys.exit(main())
