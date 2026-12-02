#!/usr/bin/env python3
"""Did the text editor actually write `new_text`? OCR read-back on the edited box (AnyText and TD-2, same rows).

Runs PaddleOCR (venv_ocr, same det/rec models as nb01) on a strip around the edited box of
  images/<id>.png   -> compared with new_text   (edit success)
  pristine/<id>.png -> compared with orig_text  (OCR baseline: how often OCR itself is wrong on these strips)
Score: exact match after NFKC + upper-case + removing spaces, and character error rate (CER).
Reported per op (replacement / insertion; insertion has no orig_text). A failed edit is still a forgery (the box was
regenerated, the GT stays correct) - the rate goes to the report (Test Set 2 description / Limitations).
Writes <out>/qa/<gen>_ocr.jsonl and <gen>_ocr_summary.json.

  /tmp/venv_ocr/bin/python scripts/ocr_text_check.py --gen-dir <...>/textdiffuser/test \
      --manifest <...>/manifest_textdiffuser.jsonl --gen textdiffuser --out /kaggle/working/data_synth
"""

from __future__ import annotations

import argparse
import json
import tempfile
import unicodedata
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from synth_common import read_jsonl, to_crop_coords, write_jsonl

PAD_X, PAD_Y = 12, 6


def norm(s: str) -> str:
    return "".join(unicodedata.normalize("NFKC", s).upper().split())


def cer(pred: str, ref: str) -> float:
    a, b = norm(pred), norm(ref)
    if not b:
        return float(bool(a))
    d = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        prev, d[0] = d[0], i
        for j, cb in enumerate(b, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (ca != cb))
    return d[len(b)] / len(b)


def read_strip(ocr, img_path: Path, box, tmp: Path) -> str:
    x0, y0, x1, y1 = box
    with Image.open(img_path) as im:
        im = im.convert("RGB")
        c = im.crop((max(0, x0 - PAD_X), max(0, y0 - PAD_Y), min(im.width, x1 + PAD_X), min(im.height, y1 + PAD_Y)))
    c = c.resize((c.width * 2, c.height * 2), Image.Resampling.BICUBIC)  # receipt text is ~15-20 px high
    c.save(tmp)
    items = sorted(ocr(tmp), key=lambda r: r["box"][0])
    return " ".join(r["text"] for r in items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen-dir", type=Path, required=True, help="<gen>/test holding images/ and pristine/")
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--gen", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--tag", default="", help="suffix for the output files (e.g. a sweep config)")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backend", choices=["paddle", "dummy"], default="paddle")
    args = ap.parse_args()

    rows = [e for e in read_jsonl(args.manifest) if e["gen"] == args.gen
            and (args.gen_dir / "images" / f"{e['id']}.png").exists()]
    if args.limit:
        rows = rows[:args.limit]
    if not rows:
        raise SystemExit(f"[ERROR] no generated {args.gen} image of {args.manifest} under {args.gen_dir}")
    if args.backend == "paddle":
        from select_edit_regions import ocr_paddle_factory
        ocr = ocr_paddle_factory(device=args.device)
    else:
        def ocr(p):
            return [{"box": [0, 0, 1, 1], "text": "DUMMY", "score": 1.0}]

    recs, tmp = [], Path(tempfile.mkdtemp()) / "strip.png"
    for i, e in enumerate(rows, 1):
        box = to_crop_coords(e["boxes"], e["crop"])[0]
        got = read_strip(ocr, args.gen_dir / "images" / f"{e['id']}.png", box, tmp)
        r = {"id": e["id"], "op": e["op"], "new_text": e["new_text"], "read": got,
             "exact": norm(got) == norm(e["new_text"]), "cer": round(cer(got, e["new_text"]), 4)}
        if e["op"] == "replacement" and e.get("orig_text"):
            orig = " ".join(e["orig_text"])
            base = read_strip(ocr, args.gen_dir / "pristine" / f"{e['id']}.png", box, tmp)
            r.update({"orig_text": orig, "read_pristine": base, "pristine_exact": norm(base) == norm(orig),
                      "pristine_cer": round(cer(base, orig), 4)})
        recs.append(r)
        if i % 25 == 0 or i == len(rows):
            print(f"  {i}/{len(rows)}", flush=True)

    summ = {"gen": args.gen, "tag": args.tag, "n": len(recs), "by_op": {}}
    by = defaultdict(list)
    for r in recs:
        by[r["op"]].append(r); by["all"].append(r)
    for op, rs in by.items():
        s = {"n": len(rs), "exact_rate": round(float(np.mean([r["exact"] for r in rs])), 3),
             "mean_cer": round(float(np.mean([r["cer"] for r in rs])), 3),
             "cer_le_0.2_rate": round(float(np.mean([r["cer"] <= 0.2 for r in rs])), 3)}
        base = [r for r in rs if "pristine_exact" in r]
        if base:
            s["ocr_baseline_on_pristine"] = {"exact_rate": round(float(np.mean([r["pristine_exact"] for r in base])), 3),
                                             "mean_cer": round(float(np.mean([r["pristine_cer"] for r in base])), 3)}
        summ["by_op"][op] = s
    sfx = f"_{args.tag}" if args.tag else ""
    (args.out / "qa").mkdir(parents=True, exist_ok=True)
    write_jsonl(recs, args.out / "qa" / f"{args.gen}_ocr{sfx}.jsonl")
    (args.out / "qa" / f"{args.gen}_ocr{sfx}_summary.json").write_text(json.dumps(summ, indent=2), encoding="utf-8")
    print(json.dumps(summ, indent=1))
    for r in recs[:12]:
        print(f"   {r['id']}: want {r['new_text']!r} read {r['read']!r} cer={r['cer']}")


if __name__ == "__main__":
    main()
