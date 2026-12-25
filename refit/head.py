"""PB115 head: identical hyperparameters to `predict_pb115` in the fork (v1_stage.py)."""
from __future__ import annotations

import numpy as np

LR_C = 0.025
LGB_SEEDS = (42, 1042, 2042)
W_LR, W_LGB = 0.55, 0.45
LGB_PARAMS = dict(objective="multiclass", n_estimators=220, learning_rate=0.03, num_leaves=15,
                  min_child_samples=25, subsample=0.8, colsample_bytree=0.7, reg_alpha=1.0,
                  reg_lambda=5.0, verbose=-1, n_jobs=4)


def fit_head(X, y, n_classes=18):
    """Returns predict_proba(X_new) -> (n, 18) clipped as in the fork."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    import lightgbm as lgb

    sc = StandardScaler().fit(X)
    Xs = sc.transform(X)
    lr = LogisticRegression(C=LR_C, max_iter=1000).fit(Xs, y)
    gbms = [lgb.LGBMClassifier(num_class=n_classes, random_state=s, **LGB_PARAMS).fit(Xs, y) for s in LGB_SEEDS]

    def predict_proba(Xn):
        Z = sc.transform(Xn)
        p = W_LR * lr.predict_proba(Z) + W_LGB * np.mean([g.predict_proba(Z) for g in gbms], axis=0)
        return np.clip(p, 1e-8, 1.0)
    return predict_proba


def load_train_pb115(pb_dir, train_csv, labels):
    """The 2,699 train rows x 115 columns the shipped head is fitted on (same code path as
    `fit_and_predict_pb115`). Returns X, y (label index), ids."""
    import json
    from pathlib import Path
    import pandas as pd

    pb = Path(pb_dir)
    spec = json.loads((pb / "spec.json").read_text())
    tr = pd.read_csv(train_csv, dtype={"id": str})
    ids = tr["id"].tolist()
    feats = {t: pd.read_csv(pb / f"{t}_features.csv", dtype={"id": str}).set_index("id").loc[ids] for t in ("flash", "glm53")}
    F = pd.concat([feats[t].add_prefix(f"{t}:") for t in ("flash", "glm53")], axis=1).reindex(ids)
    for c in spec["diff_features"]:
        F[f"d:{c}"] = F[f"flash:{c}"] - F[f"glm53:{c}"]
    x54 = F[spec["features_54"]].to_numpy(np.float64)
    x61 = pd.read_parquet(pb / "paired_token_features.parquet").loc[ids][spec["features_61"]].to_numpy(np.float64)
    X = np.hstack([x54, x61])
    assert X.shape == (len(ids), 115) and np.isfinite(X).all()
    l2i = {l: i for i, l in enumerate(labels)}
    return X, tr["model"].map(l2i).to_numpy(dtype=np.int64), ids
