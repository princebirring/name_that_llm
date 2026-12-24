"""Prompt clusters and the frozen holdout panel."""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import norm_key


def _h(s: str) -> str:
    return hashlib.sha1(s.encode()).hexdigest()[:12]


def assign_clusters(df: pd.DataFrame, seed: int = 42, rows_per_cluster: int = 50) -> pd.Series:
    """Prompt text if present; else the pool's prompt key; else MiniBatchKMeans on
    passage TF-IDF (k ~ rows/50)."""
    cluster = pd.Series("", index=df.index, dtype=object)
    has_text = df["prompt_text"].str.strip() != ""
    cluster[has_text] = ["pt:" + _h(norm_key(t)) for t in df.loc[has_text, "prompt_text"]]
    has_key = ~has_text & (df["prompt_key"] != "")
    cluster[has_key] = df.loc[has_key, "prompt_key"]
    rest = cluster == ""
    n = int(rest.sum())
    if n:
        k = max(1, min(n, round(n / rows_per_cluster)))
        vec = TfidfVectorizer(max_features=50000, sublinear_tf=True, stop_words="english",
                              min_df=2 if n > 100 else 1, dtype=np.float32)
        X = vec.fit_transform(df.loc[rest, "text"])
        dim = min(128, X.shape[1] - 1, n - 1)
        if dim >= 2:
            X = normalize(TruncatedSVD(dim, random_state=seed).fit_transform(X))
        km = MiniBatchKMeans(n_clusters=k, random_state=seed, batch_size=4096, n_init=3, max_iter=100)
        lab = km.fit_predict(X)
        cluster[rest] = ["km:%05d" % i for i in lab]
    return cluster


def is_prompt_based(cluster: pd.Series) -> pd.Series:
    return ~cluster.str.startswith("km:")


def select_panel_clusters(cand: pd.DataFrame, n_clusters: int = 400, per_label: int = 200,
                          min_cluster_rows: int = 4) -> list[str]:
    """`cand` has columns prompt_cluster, model, weight (candidate rows eligible for the
    panel). Returns the chosen prompt_cluster ids (sorted). Clusters score by the mean
    within-label percentile rank of the row fidelity weight."""
    cand = cand.copy()
    cand["pct"] = cand.groupby("model")["weight"].rank(pct=True, method="average")
    sizes = cand.groupby("prompt_cluster").size()
    ok = sizes[sizes >= min_cluster_rows].index
    cand = cand[cand["prompt_cluster"].isin(ok)]
    overall = cand.groupby("prompt_cluster")["pct"].mean()
    by_label = cand.groupby(["model", "prompt_cluster"])["pct"].mean()
    counts = cand.groupby(["prompt_cluster", "model"]).size().unstack(fill_value=0)
    chosen: list[str] = []
    have = pd.Series(0, index=counts.columns, dtype=int)
    chosen_set = set()
    for label in have.index[np.argsort([counts[l].sum() for l in have.index], kind="stable")]:
        if label not in by_label.index.get_level_values(0):
            continue
        order = by_label[label].reset_index().sort_values(["pct", "prompt_cluster"], ascending=[False, True])
        for c in order["prompt_cluster"]:
            if have[label] >= per_label:
                break
            if c in chosen_set:
                continue
            chosen.append(c)
            chosen_set.add(c)
            have = have + counts.loc[c]
    if len(chosen) < n_clusters:
        rest = overall.drop(index=list(chosen_set)).reset_index()
        rest.columns = ["prompt_cluster", "pct"]
        rest = rest.sort_values(["pct", "prompt_cluster"], ascending=[False, True])
        chosen += list(rest["prompt_cluster"].iloc[: n_clusters - len(chosen)])
    return sorted(chosen)
