"""Row selection for the PRI-13 feature runs (CPU side).

Pool rows are drawn as whole prompt clusters, balanced over the 18 labels, so the
replay CV can group by prompt. The panel subset is drawn the same way and is used
for evaluation only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def sample_balanced(df, n_rows, seed=0, label_col="model", group_col="prompt_cluster"):
    """Whole clusters, round-robin over labels, until each label has ~n_rows/n_labels rows.

    Clusters are shuffled per label; a cluster is added only while the label is under
    its quota, so quotas are met within one cluster of rows. Returns a frame copy.
    """
    rng = np.random.default_rng(seed)
    labels = sorted(df[label_col].unique())
    quota = {l: n_rows // len(labels) for l in labels}
    for l in labels[: n_rows - sum(quota.values())]:
        quota[l] += 1
    # cap by availability, hand the slack to labels that still have rows
    avail = df[label_col].value_counts().to_dict()
    slack = 0
    for l in labels:
        if quota[l] > avail[l]:
            slack += quota[l] - avail[l]
            quota[l] = avail[l]
    while slack:
        room = [l for l in labels if quota[l] < avail[l]]
        if not room:
            break
        for l in room:
            if slack and quota[l] < avail[l]:
                quota[l] += 1
                slack -= 1
    keep = []
    for l in labels:
        sub = df[df[label_col] == l]
        clusters = np.array(sub[group_col].unique().tolist(), dtype=object)
        rng.shuffle(clusters)
        got = 0
        by_c = sub.groupby(group_col).indices
        for c in clusters:
            if got >= quota[l]:
                break
            idx = by_c[c]
            keep.append(sub.index[idx])
            got += len(idx)
    out = df.loc[np.concatenate(keep)]
    return out.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def priority_order(df, seed=0, group_col="prompt_cluster"):
    """Reading order: shuffled, so every queue is a mix of labels (not label-sorted)
    and whole clusters stay close together (a cluster is never split over > 2 queues)."""
    rng = np.random.default_rng(seed)
    groups = np.array(df[group_col].unique().tolist(), dtype=object)
    rng.shuffle(groups)
    rank = {g: i for i, g in enumerate(groups)}
    return df.assign(_r=df[group_col].map(rank)).sort_values(["_r", "id"], kind="stable").drop(columns="_r").reset_index(drop=True)
