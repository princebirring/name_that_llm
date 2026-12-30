"""Offline step of PRI-13: refit the PB115 head on pool features and compare it with the
shipped head on the replay CV (PR #9) and on the panel subset. CPU only.

    python scripts/refit_evaluate.py --features DIR_WITH_queue_npz --rows rows_meta.csv \\
        --pb115-dir <ntl-prefixb-full-115> --train-csv train.csv --out result.json [--seeds 100]

rows_meta.csv (id, model, prompt_cluster, part) is written by the Kaggle notebook (part = pool | panel).
Kill rule: fewer than 60% of paired draws (replay seeds, default regime) won by the refit head.
This scores the head alone, not the full fork blend.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refit import assemble, evaluate, head  # noqa: E402


def _clean(o):
    """Strict-JSON copy of o: numpy values to Python, NaN/inf (e.g. CIs not computed) to null."""
    if hasattr(o, "tolist"):
        o = o.tolist()
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--pb115-dir", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    a = ap.parse_args()
    labels = sorted(pd.read_csv(a.train_csv, usecols=["model"]).model.unique())
    X_tr, y_tr, _ = head.load_train_pb115(a.pb115_dir, a.train_csv, labels)
    meta = pd.read_csv(a.rows, dtype={"id": str})
    ids, X = assemble.load_queues(a.features)
    frame = assemble.build_frame(meta, ids, X)
    part = meta.set_index("id").loc[ids, "part"].to_numpy()
    pool, panel = frame[part == "pool"].reset_index(drop=True), frame[part == "panel"].reset_index(drop=True)
    res = {"n_pool": len(pool), "n_panel": len(panel), "limitation": "head alone, not the full fork blend"}
    res["replay"] = evaluate.run_compare(pool, X_tr, y_tr, labels, n_seeds=a.seeds)
    if len(panel):
        res["panel"] = evaluate.panel_eval(panel, pool, X_tr, y_tr, labels)
    Path(a.out).write_text(json.dumps(_clean(res), indent=2, allow_nan=False) + "\n")
    print(json.dumps(res["replay"]["kill"]), "accept:", res["replay"]["accept"])


if __name__ == "__main__":
    main()
