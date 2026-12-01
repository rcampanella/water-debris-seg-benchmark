#!/usr/bin/env python3
"""Write the final scorer numbers (eval_depth.py, fine-tuned arm, refit variant) into a training run's W&B summary.

Ultralytics logs only its own per-epoch val metrics (delta1, abs_rel, silog, ...); F-Score and the KITTI absolute
metrics come from eval_depth.py after training. This adds them to the run summary under
  final/<best|last>/<test_day|test_night>/<F|AbsRel|SILog|absErrorRel|n_images>  and  final/best_epoch.

Values are the scorer's per-split means; a NaN SILog mean caused only by 1-point regions (sqrt of a fp-negative
variance; exact value 0) is recomputed with those set to 0.0, as compare_d02.py does. Uses the W&B public API
(summary update only; the run's history and state are untouched).

  python wandb_scores.py <run summary json> [...]    # backfill (e.g. sources/finetune/d02_*_<job>.json)
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

KEYS = (("relative", "F"), ("relative", "AbsRel"), ("absolute", "SILog"), ("absolute", "absErrorRel"))
VARIANT = "refit"


def split_scores(score_json: str) -> dict:
    s = json.load(open(score_json))
    var = s["variants"][VARIANT]["all"]
    out = {k: float(var[fam][k]["mean"]) for fam, k in KEYS}
    if not math.isfinite(out["SILog"]):
        vals = []
        for line in open(score_json[:-5] + ".jsonl"):
            r = json.loads(line)
            if r["variant"] != VARIANT or r["all"] is None: continue
            v = r["all"]["absolute"]["SILog"]
            if not math.isfinite(v):
                assert r["all"]["n"] == 1, (score_json, r["name"], r["all"]["n"])
                v = 0.0
            vals.append(v)
        out["SILog"] = sum(vals) / len(vals)
    out["n_images"] = sum(1 for line in open(score_json[:-5] + ".jsonl")
                          if (r := json.loads(line))["variant"] == VARIANT and r["all"] is not None)
    assert all(math.isfinite(v) for v in out.values()), (score_json, out)
    return out


def summary_for(res: dict) -> dict:
    d = {"final/best_epoch": res["curve"]["selected_epoch"], "final/variant": VARIANT,
         "final/max_depth": res["cli_args"].get("max_depth")}
    for key, path in res["scores"].items():
        ck, split = key.split("_", 1)
        for k, v in split_scores(path).items():
            d[f"final/{ck}/{split}/{k}"] = v
    return d


def push(res: dict) -> dict:
    import wandb
    url = res.get("wandb_train_run")
    assert url and "/runs/" in url, url
    entity, project, _, rid = url.rstrip("/").split("/")[-4:]
    d = summary_for(res)
    run = wandb.Api().run(f"{entity}/{project}/{rid}")
    for k, v in d.items():
        run.summary[k] = v
    run.update()   # public-API runs persist summary edits only via update()
    return d


if __name__ == "__main__":
    for p in sys.argv[1:]:
        res = json.load(open(p))
        d = push(res)
        print(Path(p).name, "->", res["wandb_train_run"])
        for k, v in d.items():
            print(f"  {k} = {v:.4f}" if isinstance(v, float) else f"  {k} = {v}")
