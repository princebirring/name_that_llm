"""Runtime for the refit PB115 head (PRI-13 -> leaderboard check).

Runs inside the Kaggle kernel (written next to the fork's modules as refit_head_rt.py) and
inside tests. Numpy and the standard library only. The head itself is NOT re-implemented:
`predict_with_fallback` calls the fork's own `predict_pb115` (LR C=0.025 + 3 LightGBM seeds,
0.55/0.45) on the 2,699 train rows stacked with the pool rows read from the dataset, so every
hyperparameter is the shipped one and only the training rows differ.

Dataset layout (a Kaggle dataset the user uploads; built by tools/build_head_dataset.py):
    refit_rows.npz         ids (str), X (n, 115) float64, y (n,) int64 index into `labels`
    refit_head_meta.json   format, n_rows, n_features, labels (18, sorted), rows_sha256, sessions
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np

FORMAT = "ntl-refit-head-v1"
N_FEATURES = 115
ROWS, META = "refit_rows.npz", "refit_head_meta.json"
CANDIDATE_DIRS = (
    "/kaggle/input/datasets/pbirring/ntl-refit-head",
    "/kaggle/input/ntl-refit-head",
)
REPORT = os.environ.get("NTL_REFIT_REPORT", "/kaggle/working/refit_head_report.json")


def find_head_dir(explicit="", input_root="/kaggle/input"):
    """First directory holding both dataset files: explicit path, known mounts, then a glob."""
    def ok(c):
        return bool(c) and (Path(c) / ROWS).is_file() and (Path(c) / META).is_file()

    for c in ([explicit] if explicit else []) + list(CANDIDATE_DIRS):
        if ok(c):
            return str(c)
    root = Path(input_root)                       # last resort: walking /kaggle/input is slow, so only on a miss
    if root.is_dir():
        for p in sorted(root.glob(f"**/{META}")):
            if ok(p.parent):
                return str(p.parent)
    return ""


def rows_sha256(ids, X, y):
    h = hashlib.sha256()
    h.update("\n".join(map(str, ids)).encode())
    h.update(np.ascontiguousarray(X, dtype="<f8").tobytes())
    h.update(np.ascontiguousarray(y, dtype="<i8").tobytes())
    return h.hexdigest()


def load_rows(head_dir, labels=None):
    """Validated (ids, X, y, meta). Raises ValueError with the failing check."""
    d = Path(head_dir)
    meta = json.loads((d / META).read_text())
    if meta.get("format") != FORMAT:
        raise ValueError(f"unknown head dataset format {meta.get('format')!r}")
    with np.load(d / ROWS, allow_pickle=False) as z:
        ids, X, y = z["ids"].astype(str), z["X"], z["y"]
    n = len(ids)
    if X.shape != (n, N_FEATURES) or y.shape != (n,) or meta.get("n_rows") != n or n == 0:
        raise ValueError(f"shape mismatch: ids {n}, X {X.shape}, y {y.shape}, meta n_rows {meta.get('n_rows')}")
    if not np.isfinite(X).all():
        raise ValueError("non-finite feature values")
    if len(set(ids.tolist())) != n:
        raise ValueError("duplicate ids in head dataset")
    if labels is not None:
        if list(meta.get("labels", [])) != list(labels):
            raise ValueError("head dataset label order differs from the competition labels")
        if y.min() < 0 or y.max() >= len(labels):
            raise ValueError("label index out of range")
    if rows_sha256(ids, X, y) != meta.get("rows_sha256"):
        raise ValueError("rows_sha256 mismatch: dataset files are corrupt or were edited")
    return ids, X.astype(np.float64), y.astype(np.int64), meta


def preflight(labels, train_ids=(), test_ids=(), head_dir="", report=None):
    """Fail-fast check run at notebook start. Refuses pool rows that are test ids (leak)."""
    d = find_head_dir(head_dir)
    if not d:
        raise FileNotFoundError(f"no refit head dataset ({ROWS} + {META}) under /kaggle/input; attach the dataset "
                                "or set USE_REFIT_HEAD = False")
    ids, X, y, meta = load_rows(d, labels)
    leak = set(ids.tolist()) & set(map(str, test_ids))
    if leak:
        raise ValueError(f"{len(leak)} head-dataset ids are test ids, e.g. {sorted(leak)[:3]}")
    dup_train = len(set(ids.tolist()) & set(map(str, train_ids)))
    info = {"head_dir": d, "n_pool": int(len(ids)), "rows_sha256": meta["rows_sha256"],
            "ids_also_in_train": dup_train, "class_counts": np.bincount(y, minlength=len(labels)).tolist(),
            "sessions": meta.get("sessions", [])}
    if dup_train:
        print(f"REFIT HEAD WARNING: {dup_train} pool ids also appear in train.csv (rows would count twice)", flush=True)
    print("REFIT HEAD preflight ok:", json.dumps({k: v for k, v in info.items() if k != "class_counts"}), flush=True)
    return info


def _write_report(**kw):
    try:
        Path(REPORT).parent.mkdir(parents=True, exist_ok=True)
        Path(REPORT).write_text(json.dumps(kw, indent=1))
    except Exception as exc:  # never let reporting break the submission
        print("REFIT HEAD report not written:", repr(exc)[:160], flush=True)


def predict_with_fallback(X_tr, y, X_te, classes, shipped_predict, head_dir=""):
    """Refit head: fit the shipped head on train + pool rows. Any failure falls back to the shipped
    fit on train only (loudly, and recorded in the report), so a valid submission is still written."""
    t0 = time.time()
    try:
        d = find_head_dir(head_dir or os.environ.get("NTL_REFIT_HEAD_DIR", ""))
        if not d:
            raise FileNotFoundError("refit head dataset not mounted")
        ids, Xp, yp, meta = load_rows(d)
        if Xp.shape[1] != np.asarray(X_tr).shape[1] or yp.max() >= classes:
            raise ValueError("pool rows do not match the train matrix or class count")
        ll = shipped_predict(np.vstack([X_tr, Xp]), np.concatenate([np.asarray(y), yp]), X_te, classes)
        _write_report(used=True, fallback=False, n_train=int(len(X_tr)), n_pool=int(len(ids)),
                      rows_sha256=meta["rows_sha256"], seconds=round(time.time() - t0, 1))
        print(f"REFIT HEAD used: {len(X_tr)} train + {len(ids)} pool rows, {time.time() - t0:.0f} s", flush=True)
        return ll
    except Exception as exc:
        print("REFIT HEAD FALLBACK to the shipped PB115 head:", repr(exc)[:300], flush=True)
        _write_report(used=False, fallback=True, error=repr(exc)[:300], n_train=int(len(X_tr)))
        return shipped_predict(X_tr, y, X_te, classes)
