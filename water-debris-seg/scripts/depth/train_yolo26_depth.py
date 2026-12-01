#!/usr/bin/env python3
"""D01 fine-tuning: one released YOLO26-depth model (n..x) fine-tuned on one D01 source (README D2-D5, D12).

As ablation 11 (train_yolo26.py): 50 epochs, imgsz 640, batch 16, seed 0, deterministic, Ultralytics 8.4.173 defaults
(depth loss dlog 1.0 / dgrad 0.5 / dlam 1.0), the TEST split (day test) as Ultralytics' val set, so best.pt = epoch
with the best Ultralytics depth fitness on it (D4: optimistic, labelled); Ultralytics' post-training calibration is
also fitted on it. Dataset: data/water_debris/depth_d01/<source>.yaml (prepare_depth_dataset.py; max_depth 20).
After training: eval_depth.py (fine-tuned arm: shipped calibration + D12 refit on test_day) for best.pt and last.pt
on test_day and test_night. Writes eval_outputs/water_debris_depth/ablations/D01_rgb/sources/finetune/d01_<source>_<model>_<job>.json.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
ABL = REPO / "eval_outputs/water_debris_depth/ablations"
CKPT = REPO / "data/water_debris/checkpoints/yolo/depth"
K = {"pohang": "1814.506142073043,1814.506142073043,1026.197713069134,524.7984412358129",
     "multiaqua": "1365.43274,1365.43274,1094.44934,624.207886"}


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(1 << 20), b""): h.update(c)
    return h.hexdigest()


def curve(results_csv: Path) -> dict:
    rows = list(csv.DictReader(open(results_csv)))
    rows = [{k.strip(): v for k, v in r.items()} for r in rows]
    fit = next((k for k in rows[0] if "delta1" in k), None)   # Ultralytics depth fitness = metrics/delta1 (median-aligned)
    vals = [float(r[fit]) for r in rows] if fit else []
    best = int(max(range(len(vals)), key=lambda i: vals[i])) + 1 if vals else None
    return {"fitness_column": fit, "per_epoch": rows, "epochs_run": len(rows), "selected_epoch": best}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["pohang", "multiaqua"], required=True)
    ap.add_argument("--model", required=True, help="yolo26{n,s,m,l,x}-depth")
    ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fraction", type=float, default=1.0); ap.add_argument("--name", default=None)
    # schedule and data layout (defaults: Ultralytics 3.0 warm-up epochs / close mosaic 10)
    ap.add_argument("--warmup-epochs", type=float, default=3.0); ap.add_argument("--close-mosaic", type=int, default=10)
    ap.add_argument("--data-dir", default="data/water_debris/depth_d01", help="dataset root, relative to the repo")
    ap.add_argument("--ablation", default="D01_rgb", help="output folder under eval_outputs/water_debris_depth/ablations")
    ap.add_argument("--prefix", default="d01", help="run / result file prefix")
    # optimiser (defaults = Ultralytics defaults; optimizer=auto ignores lr0 and momentum)
    ap.add_argument("--optimizer", default="auto"); ap.add_argument("--lr0", type=float, default=0.01)
    ap.add_argument("--momentum", type=float, default=0.937, help="SGD momentum / Adam beta1 (auto uses 0.9)")
    ap.add_argument("--freeze", type=int, default=None, help="freeze the first N layers (11 = YOLO26 backbone)")
    # optimizer=auto also sets warmup_bias_lr = 0.0 (trainer.build_optimizer); an explicit optimizer keeps the default
    # 0.1, so pass 0.0 to reproduce optimizer=auto's AdamW warm-up
    ap.add_argument("--warmup-bias-lr", type=float, default=0.1)
    # learning-rate schedule (Ultralytics default lrf 0.01 = linear decay to 0.01 x lr0) and scorer range / bands
    ap.add_argument("--lrf", type=float, default=0.01, help="final lr = lrf x lr0 (1.0 = constant after warm-up)")
    ap.add_argument("--max-depth", type=float, default=20.0, help="scorer max depth (dataset yaml sets Ultralytics' own)")
    ap.add_argument("--bands", default=None, help="scorer band edges, e.g. 0,20,40,60,80,100 (default: scorer default)")
    a = ap.parse_args()
    DATA = REPO / a.data_dir; OUT = ABL / a.ablation / "sources/finetune"
    from ultralytics import YOLO, settings
    settings.update({"wandb": True})
    job = os.environ.get("SLURM_JOB_ID", "local")
    name = a.name or f"{a.prefix}_{a.source}_{a.model}"
    data_yaml = DATA / f"{a.source}.yaml"
    runs = ABL / a.ablation / "runs"; runs.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    os.chdir(runs)
    os.environ.setdefault("WANDB_RUN_GROUP", "depth_D01")
    w0 = CKPT / f"{a.model}.pt"
    model = YOLO(str(w0)); wb = {}

    def keep_wandb_url(trainer) -> None:
        import wandb
        wb["url"] = wandb.run.url if wandb.run else None
    model.add_callback("on_train_start", keep_wandb_url)
    model.train(data=str(data_yaml), epochs=a.epochs, patience=a.epochs, imgsz=a.imgsz, batch=a.batch, seed=a.seed,
                deterministic=True, device=0, project="water-debris-seg", name=name, exist_ok=True,
                fraction=a.fraction, plots=True, warmup_epochs=a.warmup_epochs, close_mosaic=a.close_mosaic,
                optimizer=a.optimizer, lr0=a.lr0, momentum=a.momentum, freeze=a.freeze,
                warmup_bias_lr=a.warmup_bias_lr, lrf=a.lrf)
    actual = Path(model.trainer.save_dir).resolve()
    res = {"source": a.source, "model": a.model, "job": job, "run_dir": str(actual), "data_yaml": str(data_yaml),
           "data_yaml_sha256": sha(data_yaml), "pretrained": str(w0), "pretrained_sha256": sha(w0),
           "selection": "best.pt = epoch with the best Ultralytics depth fitness (delta1, median-aligned) on the day TEST split (D4)",
           "train_args": {k: v for k, v in vars(model.trainer.args).items() if isinstance(v, (int, float, str, bool, type(None)))},
           "wandb_train_run": wb.get("url"), "curve": curve(actual / "results.csv"), "scores": {}}
    for ck in ("best", "last"):
        w = actual / "weights" / f"{ck}.pt"
        res[ck] = {"weights": str(w), "sha256": sha(w)}
        for split in ("test_day", "test_night"):
            pref = OUT / f"ft_{a.source}_{a.model}_{ck}_{split}_{job}"
            subprocess.run([sys.executable, str(REPO / "water-debris-seg/scripts/depth/eval_depth.py"), "--data", str(DATA / a.source),
                            "--split", split, "--weights", str(w), "--arm", "fine-tuned", "--K", K[a.source],
                            "--refit-split", "test_day", "--device", "0", "--out", str(pref),
                            "--max-depth", str(a.max_depth)] + (["--bands", a.bands] if a.bands else []), check=True)
            res["scores"][f"{ck}_{split}"] = str(pref) + ".json"
    from ultralytics.utils.torch_utils import get_flops, get_num_params
    net = YOLO(str(actual / "weights" / "best.pt")).model
    res.update(params=int(get_num_params(net)), gflops=float(get_flops(net, a.imgsz)))
    res["cli_args"] = vars(a)
    dst = OUT / f"{a.prefix}_{a.source}_{a.model}_{job}.json"
    dst.write_text(json.dumps(res, indent=2))
    print("done", name, "best epoch", res["curve"]["selected_epoch"], "->", dst, flush=True)
    try:   # final scorer numbers (F, AbsRel, SILog, absErrRel) into the W&B run summary; the json above is the record
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from wandb_scores import push
        print("W&B summary updated:", len(push(res)), "keys", flush=True)
    except Exception as e:
        print("W&B summary update failed (scores are in the json):", repr(e), flush=True)


if __name__ == "__main__":
    main()
