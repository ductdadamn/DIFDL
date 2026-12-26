import csv
import json
import os
import sys
import shutil
import sqlite3
import tempfile
import hashlib
import importlib.util
from pathlib import Path
from datetime import datetime

import numpy as np
from PIL import Image

import mef_v4_final_campaign as c
import mef_v4_official_runner as b

R = Path.cwd()
O = R / "runs/mef_v4_streaming_recovery"
OLD = R / "runs/mef_v4_final_campaign"
D = R / "runs/mef_photo_test_v1/data"

O.mkdir(parents=True, exist_ok=True)

spec = importlib.util.spec_from_file_location(
    "common_evaluator", b.E
)
ev = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ev)


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def write_csv(path, rows):
    require(bool(rows), "Empty results")
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def check_space():
    free = shutil.disk_usage(O).free
    require(free >= 1024**3, "Less than 1 GiB free")


def main():
    import torch
    from mef_v4_campaign import Net
    from run_mef_v3_factorial import check_sources, gate

    check_space()
    check_sources()

    require(
        b.sha(b.E) ==
        "17058efea7f131daf99259c4ed527aea08985716e9d37d6181f75e7145030052",
        "Evaluator hash mismatch"
    )

    require(
        b.sha(R / "scripts/mef_v4_campaign.py") ==
        "bb967abcd4078faa8dfbd2ad27cdb2e55be83a23494fcac13babec73ebd20e3b",
        "Architecture hash mismatch"
    )

    protocol = json.loads(
        (D / "protocol.json").read_text()
    )

    require(
        b.sha(D / "manifest.csv") == protocol["manifest_sha"],
        "Manifest hash mismatch"
    )

    require(
        b.sha(D / "inventory.csv") == protocol["inventory_sha"],
        "Inventory hash mismatch"
    )

    raw = b.read(D / "manifest.csv")
    inv = b.read(D / "inventory.csv")

    require(len(raw) == len(inv) == 11850,
            "Unexpected benchmark size")

    print("Verifying benchmark integrity", flush=True)

    for r, v in zip(raw, inv):
        require(r["id"] == v["id"], "Inventory ID mismatch")
        require(
            b.sha(r["image"]) == v["image_sha256"],
            "Image hash mismatch"
        )
        if r["mask"]:
            require(
                b.sha(r["mask"]) == v["mask_sha256"],
                "Mask hash mismatch"
            )

    records = [
        r for r in ev.read_records(D / "manifest.csv")
        if r["split"] == "test"
    ]

    require(len(records) == 11850, "Test count mismatch")

    config = {
        "manifest": b.sha(D / "manifest.csv"),
        "evaluator": b.sha(b.E),
        "architecture": b.sha(R / "scripts/mef_v4_campaign.py"),
        "original_runner": b.sha(c.__file__),
        "official_runner": b.sha(b.__file__),
        "recovery_runner": b.sha(__file__),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "pixel_threshold": 0.5,
        "image_threshold": 0.5,
        "top_percent": 0.1,
        "checkpoints": [list(x) for x in b.CK]
    }

    db = sqlite3.connect(O / "metrics.sqlite")
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("PRAGMA synchronous=FULL")

    db.execute(
        "CREATE TABLE IF NOT EXISTS metadata "
        "(key TEXT PRIMARY KEY, value TEXT)"
    )
    db.execute(
        "CREATE TABLE IF NOT EXISTS metrics "
        "(model TEXT, id TEXT, payload TEXT, origin TEXT, "
        "PRIMARY KEY(model,id))"
    )

    cfg = json.dumps(config, sort_keys=True)
    old_cfg = db.execute(
        "SELECT value FROM metadata WHERE key='config'"
    ).fetchone()

    if old_cfg:
        require(old_cfg[0] == cfg, "Recovery configuration changed")
    else:
        db.execute(
            "INSERT INTO metadata VALUES (?,?)",
            ("config", cfg)
        )
        db.commit()

    device = torch.device("cuda")

    for arm, seed, epoch, h in b.CK:
        name = f"{arm}_seed{seed}"
        ck = (
            R / "runs/mef_v4_campaign_fixed/confirm"
            / name / f"best_epoch{epoch}.pt"
        )

        require(b.sha(ck) == h, "Checkpoint hash mismatch")

        previous = OLD / name
        metadata = previous / "infer_run.json"

        if metadata.exists():
            expected = dict(
                checkpoint=h,
                protocol=b.sha(D / "protocol.json"),
                runner=b.sha(c.__file__),
                torch=torch.__version__
            )
            require(
                json.loads(metadata.read_text())["config"]
                == expected,
                "Previous prediction provenance mismatch"
            )
        else:
            require(
                not list(previous.glob("*.npy")),
                "Unbound previous predictions"
            )

        done = {
            x[0] for x in db.execute(
                "SELECT id FROM metrics WHERE model=?", (name,)
            )
        }

        require(
            done <= {r["id"] for r in records},
            "Unexpected cached record"
        )

        print(name, "already scored", len(done), flush=True)
        model = None

        with tempfile.TemporaryDirectory(dir=O) as td:
            scratch = Path(td)

            with torch.no_grad():
                for i, r in enumerate(records, 1):
                    if r["id"] in done:
                        continue

                    if datetime.now().hour >= 17:
                        db.commit()
                        print("Time cutoff; resume required", flush=True)
                        raise SystemExit(75)

                    if i % 100 == 0:
                        check_space()

                    old = previous / (r["id"] + ".npy")

                    if old.is_file():
                        scored = ev.score_records(
                            [r], previous, name,
                            0.5, "topk", 0.1
                        )[0]
                        origin = "reused"
                    else:
                        if model is None:
                            model = Net(arm, False).to(device).eval()
                            state = torch.load(
                                ck, map_location="cpu",
                                weights_only=True
                            )
                            require(
                                state["epoch"] == epoch,
                                "Checkpoint epoch mismatch"
                            )
                            model.load_state_dict(
                                state["model"], strict=True
                            )
                            del state

                        with Image.open(r["image"]) as im:
                            p = gate.predict(
                                model, im.convert("RGB"), device
                            )

                        temp = scratch / (r["id"] + ".npy")
                        np.save(temp, p, allow_pickle=False)

                        scored = ev.score_records(
                            [r], scratch, name,
                            0.5, "topk", 0.1
                        )[0]

                        temp.unlink()
                        del p
                        origin = "new"

                    db.execute(
                        "INSERT INTO metrics VALUES (?,?,?,?)",
                        (
                            name, r["id"],
                            json.dumps(scored, allow_nan=False),
                            origin
                        )
                    )

                    if i % 50 == 0:
                        db.commit()

                    if i % 200 == 0:
                        print(name, i, len(records), flush=True)

        db.commit()

        count = db.execute(
            "SELECT COUNT(*) FROM metrics WHERE model=?",
            (name,)
        ).fetchone()[0]

        require(count == len(records), "Incomplete model")

        if model is not None:
            del model
            torch.cuda.empty_cache()

        print(name, "COMPLETE", count, flush=True)

    rows = [
        json.loads(x[0]) for x in db.execute(
            "SELECT payload FROM metrics ORDER BY model,id"
        )
    ]

    require(len(rows) == 71100, "Incomplete final evaluation")

    dest = O / "photo_eval"
    dest.mkdir(exist_ok=True)

    write_csv(dest / "per_image.csv", rows)

    summaries = ev.summarize(
        rows,
        image_threshold=0.5,
        allow_unbound_controls=False,
        bootstrap_iters=0
    )

    write_csv(dest / "summary.csv", summaries)

    b.dump(dest / "run.json", config)

    c.compare(
        dest / "per_image.csv",
        R / "runs/team_photo_final/eval/per_image.csv",
        O / "photo_paired.csv"
    )

    c.compare(
        b.O / "test_eval/per_image.csv",
        b.Z / "all4_eval_top01/per_image.csv",
        O / "official_paired.csv"
    )

    counts = db.execute(
        "SELECT model,origin,COUNT(*) FROM metrics "
        "GROUP BY model,origin"
    ).fetchall()

    db.close()

    b.dump(O / "status.json", {
        "complete": True,
        "records": len(rows),
        "prediction_counts": counts,
        "scope": "official paired and photometric",
        "independent_benchmark": "pending",
        "metric_protocol": "original common evaluator",
        "existing_maps_deleted": False,
        "new_maps_retained": False
    })

    import zipfile

    target = R / "runs/MEF_V4_STREAMING_FINAL_UPLOAD.zip"
    temp = target.with_suffix(".tmp")

    with zipfile.ZipFile(
        temp, "w", zipfile.ZIP_DEFLATED
    ) as z:
        for f in O.rglob("*"):
            if f.is_file() and f.suffix in (
                ".csv", ".json", ".md"
            ):
                z.write(f, f.relative_to(R))

        z.write(
            Path(__file__),
            "source/mef_v4_streaming_recovery.py"
        )

    os.replace(temp, target)

    print("CAMPAIGN COMPLETE", target, flush=True)


if __name__ == "__main__":
    main()
