"""Turn PRI-13 refit-session output into the Kaggle dataset the submission kernel loads.

    python tools/build_head_dataset.py --queues <dir with queue_*.npz> [<dir> ...] \
        --rows-meta rows_meta.csv --train-csv train.csv --out refit_head_dataset/

queue_*.npz (refit/driver.py): ids, X (n, 115). rows_meta.csv (kernel working dir): id, model,
prompt_cluster, part. Only `part == pool` rows are written; the 2,000 `panel` rows are the
evaluation holdout and stay out unless --include-panel is given. Upload the output folder as
Kaggle dataset `pbirring/ntl-refit-head` (private) and attach it to kaggle_refit_submit.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "refit_submit"))
import refit_head_rt as rt  # noqa: E402


def collect(queue_dirs):
    ids, xs = [], []
    files = sorted(p for d in queue_dirs for p in Path(d).glob("**/queue_*.npz"))
    if not files:
        raise SystemExit("no queue_*.npz found")
    for p in files:
        with np.load(p, allow_pickle=False) as z:
            ids.append(z["ids"].astype(str))
            xs.append(z["X"].astype(np.float64))
    return np.concatenate(ids), np.vstack(xs), [p.name for p in files]


def build(queue_dirs, rows_meta, labels, include_panel=False):
    ids, X, files = collect(queue_dirs)
    meta = pd.read_csv(rows_meta, dtype={"id": str}).drop_duplicates("id").set_index("id")
    missing = [i for i in ids if i not in meta.index]
    if missing:
        raise SystemExit(f"{len(missing)} queue ids missing from rows_meta, e.g. {missing[:3]}")
    part = meta.loc[ids, "part"].to_numpy()
    keep = ~pd.Series(ids).duplicated().to_numpy()                       # a row read twice counts once
    if not include_panel:
        keep &= part == "pool"
    ids, X, part = ids[keep], X[keep], part[keep]
    l2i = {l: i for i, l in enumerate(labels)}
    unknown = set(meta.loc[ids, "model"]) - set(l2i)
    if unknown:
        raise SystemExit(f"labels not in train.csv: {sorted(unknown)}")
    y = meta.loc[ids, "model"].map(l2i).to_numpy(dtype=np.int64)
    return ids, X, y, part, files


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--queues", nargs="+", required=True)
    ap.add_argument("--rows-meta", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--include-panel", action="store_true")
    a = ap.parse_args(argv)
    labels = sorted(pd.read_csv(a.train_csv, usecols=["model"]).model.unique())
    ids, X, y, part, files = build(a.queues, a.rows_meta, labels, a.include_panel)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / rt.ROWS, ids=ids.astype("U"), X=X, y=y)
    meta = {"format": rt.FORMAT, "n_rows": int(len(ids)), "n_features": rt.N_FEATURES, "labels": labels,
            "rows_sha256": rt.rows_sha256(ids, X, y), "sessions": files, "include_panel": bool(a.include_panel),
            "n_panel_rows": int((part == "panel").sum()), "class_counts": np.bincount(y, minlength=18).tolist()}
    (out / rt.META).write_text(json.dumps(meta, indent=1))
    rt.load_rows(out, labels)                                            # round-trip validation
    print(f"wrote {out}: {len(ids)} rows, {len(files)} queue files, panel rows {meta['n_panel_rows']}")


if __name__ == "__main__":
    main()
