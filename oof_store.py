"""Leak-free OOF tracking store (PRI-10).

One parquet per member (<store>/<member>.parquet) plus <member>.meta.json:

parquet columns: id, prompt_id, fold, y, then 18 log-prob columns `lp_<label>` in label order.
meta.json: member, config + config_hash, labels, leak_free, n_rows, fold_file_hash,
           model_seeds, replay_seeds, grouped_ba (full-group OOF), replay_ba per regime,
           per_class_recall, confusion (rows=true, cols=pred, label order), notes.

Rules (docs/DETAILED_PLAN.md 3.5): folds must be prompt-disjoint; rows must be real OOF
(`leak_free=True`); a member trained on all of train (public adapters) can be stored but
is flagged and kept out of the leaderboard and of `load_members` unless asked.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

import replay_cv as rc

PREFIX = "lp_"


def config_hash(config):
    return hashlib.sha256(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()[:16]


def fold_hash(ids, folds):
    h = hashlib.sha256()
    for i, f in sorted(zip(map(str, ids), map(int, folds))):
        h.update(f"{i}:{f};".encode())
    return h.hexdigest()[:16]


def lp_cols(labels):
    return [PREFIX + l for l in labels]


def validate_oof(df, labels, tol=1e-2):
    cols = lp_cols(labels)
    missing = [c for c in ["id", "prompt_id", "fold", "y", *cols] if c not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    if df["id"].duplicated().any():
        raise ValueError("duplicate ids")
    if not set(df["y"]) <= set(labels):
        raise ValueError("y has labels outside the label list")
    lp = df[cols].to_numpy(dtype=float)
    if not np.isfinite(lp).all():
        raise ValueError("non-finite log-probs")
    s = np.exp(lp).sum(1)
    if np.abs(s - 1).max() > tol:
        raise ValueError(f"probabilities do not sum to 1 (max dev {np.abs(s - 1).max():.3g})")
    rc.assert_prompt_disjoint(df["prompt_id"].values, df["fold"].values)


def per_class_and_confusion(y, yhat, labels):
    idx = {l: i for i, l in enumerate(labels)}
    cm = np.zeros((len(labels), len(labels)), dtype=int)
    for t, p in zip(y, yhat):
        cm[idx[t], idx[p]] += 1
    recall = cm.diagonal() / np.maximum(cm.sum(1), 1)
    return dict(zip(labels, recall.tolist())), cm


def write_member(store, member, df, labels, config, leak_free, model_seeds=(0,), replay_seeds=range(30),
                 regimes=tuple(rc.REGIMES), notes=""):
    """Validate, score (grouped + replay) and write one member. Returns the meta dict."""
    labels, seeds = list(labels), [int(x) for x in replay_seeds]
    validate_oof(df, labels)
    if not leak_free:
        notes = (notes + " NOT leak free: excluded from leaderboard and stacking.").strip()
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    df = df[["id", "prompt_id", "fold", "y", *lp_cols(labels)]].reset_index(drop=True)
    lp = df[lp_cols(labels)].to_numpy()
    yhat = np.asarray(labels)[lp.argmax(1)]
    recall, cm = per_class_and_confusion(df["y"], yhat, labels)
    meta = {
        "member": member, "config": config, "config_hash": config_hash(config), "labels": labels,
        "leak_free": bool(leak_free), "n_rows": len(df), "fold_file_hash": fold_hash(df["id"], df["fold"]),
        "model_seeds": list(model_seeds), "replay_seeds": [min(seeds), max(seeds), len(seeds)],
        "grouped_ba": rc.balanced_accuracy(df["y"], yhat),
        "per_class_recall": recall, "confusion": cm.tolist(), "notes": notes,
        "replay_ba": {},
    }
    oof = df
    cand = rc.sum_logprob_candidate([lp_cols(labels)], labels)
    fold_sets = [df["fold"].to_numpy()]  # score on the folds the member was trained with
    for regime in regimes:
        s = rc.summarize(rc.replay(cand, oof, fold_sets, regime, seeds=seeds))
        meta["replay_ba"][regime] = {"pooled_mean": s["pooled_mean"], "pooled_sd": s["pooled_sd"]}
    df.to_parquet(store / f"{member}.parquet", index=False)
    (store / f"{member}.meta.json").write_text(json.dumps(meta, indent=2))
    return meta


def read_member(store, member):
    store = Path(store)
    return pd.read_parquet(store / f"{member}.parquet"), json.loads((store / f"{member}.meta.json").read_text())


def members(store):
    return sorted(p.name[: -len(".meta.json")] for p in Path(store).glob("*.meta.json"))


def leaderboard(store, include_leaky=False, regime="default"):
    """Members ranked by replay BA (default regime), with grouped BA alongside."""
    rows = []
    for m in members(store):
        meta = json.loads((Path(store) / f"{m}.meta.json").read_text())
        if not meta["leak_free"] and not include_leaky:
            continue
        r = meta["replay_ba"]
        rows.append({"member": m, "leak_free": meta["leak_free"], "grouped_ba": meta["grouped_ba"],
                     **{f"replay_{k}": r[k]["pooled_mean"] for k in r}, "config_hash": meta["config_hash"], "n_rows": meta["n_rows"]})
    out = pd.DataFrame(rows)
    return out.sort_values(f"replay_{regime}", ascending=False).reset_index(drop=True) if len(out) else out


def load_members(store, names=None, include_leaky=False):
    """Aligned member frames for stacking. Refuses leaky members and mismatched folds/labels."""
    names = names or members(store)
    frames, metas = {}, {}
    for n in names:
        df, meta = read_member(store, n)
        if not meta["leak_free"] and not include_leaky:
            raise ValueError(f"member {n} is not leak free")
        frames[n], metas[n] = df.set_index("id"), meta
    ref = names[0]
    for n in names[1:]:
        if metas[n]["labels"] != metas[ref]["labels"]:
            raise ValueError(f"{n}: label order differs from {ref}")
        if metas[n]["fold_file_hash"] != metas[ref]["fold_file_hash"]:
            raise ValueError(f"{n}: folds differ from {ref}")
        frames[n] = frames[n].reindex(frames[ref].index)
        if frames[n]["y"].isna().any():
            raise ValueError(f"{n}: ids differ from {ref}")
    return frames, metas


def error_overlap(store, names=None):
    """Pairwise share of rows both members get wrong, and Jaccard of their error sets."""
    frames, metas = load_members(store, names, include_leaky=True)
    labels = metas[next(iter(metas))]["labels"]
    wrong = {}
    for n, df in frames.items():
        pred = np.asarray(labels)[df[lp_cols(labels)].to_numpy().argmax(1)]
        wrong[n] = pred != df["y"].to_numpy()
    ns = list(frames)
    both = pd.DataFrame(index=ns, columns=ns, dtype=float)
    jac = both.copy()
    for a in ns:
        for b in ns:
            inter = (wrong[a] & wrong[b]).sum()
            both.loc[a, b] = inter / len(wrong[a])
            jac.loc[a, b] = inter / max((wrong[a] | wrong[b]).sum(), 1)
    return {"both_wrong": both, "jaccard": jac}
