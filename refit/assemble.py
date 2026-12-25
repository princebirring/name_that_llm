"""Join queue dumps (queue_XXX.npz: ids, X) with labels into the frame run_compare expects."""
from __future__ import annotations

import glob
import numpy as np
import pandas as pd

from .evaluate import feature_cols


def load_queues(folder):
    ids, xs = [], []
    for p in sorted(glob.glob(f"{folder}/queue_*.npz")):
        with np.load(p, allow_pickle=False) as z:
            ids.append(z["ids"].astype(str))
            xs.append(z["X"].astype(np.float64))
    if not ids:
        raise FileNotFoundError(f"no queue_*.npz in {folder}")
    ids, X = np.concatenate(ids), np.vstack(xs)
    if len(set(ids.tolist())) != len(ids) or not np.isfinite(X).all() or X.shape[1] != 115:
        raise ValueError("duplicate ids, non-finite values or wrong width in queue dumps")
    return ids, X


def build_frame(rows, ids, X):
    """rows: id, model, prompt_cluster. Returns id, prompt_id, y, f0..f114 in `ids` order."""
    r = rows.set_index(rows["id"].astype(str)).loc[ids]
    df = pd.DataFrame(X, columns=feature_cols())
    df.insert(0, "y", r["model"].to_numpy())
    df.insert(0, "prompt_id", r["prompt_cluster"].to_numpy())
    df.insert(0, "id", ids)
    return df
