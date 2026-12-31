"""Triangle specialist (PRI-16): dataset, class-capped sampling, top-2 re-rank candidate.

Scope (docs/BEAT_THE_LEADERS_PLAN.md step 6): the specialist never adds an 18-class head.
It only reorders the shipped pipeline's top-2 labels when both are in the triangle and the
pipeline margin is small. Training data is the licence-clean pool (PRI-12), never train rows.
It is judged by the Tier 1 gate on train rows (replay_cv.accept); pool/panel numbers are diagnostics.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import replay_cv as rc

TRIANGLE = ["glm-5.3", "glm-5.3-flash", "claude-fable-5"]
SP_PREFIX = "sp_"


# ---------------------------------------------------------------- training data
def build_triangle_dataset(pool, labels=TRIANGLE, cap_per_class=3000, seed=0, min_chars=1):
    """Pool rows of the triangle classes, at most `cap_per_class` per class (random, seeded),
    so a small class is never swamped. Returns id, text, model, label (index into `labels`),
    weight (balanced class weight, inverse frequency, mean 1 over rows)."""
    need = ["id", "text", "model"]
    missing = [c for c in need if c not in pool.columns]
    if missing:
        raise ValueError(f"pool missing columns {missing}")
    d = pool[pool["model"].isin(labels) & (pool["text"].str.len() >= min_chars)]
    if d["id"].duplicated().any():
        raise ValueError("duplicate ids in pool")
    absent = [l for l in labels if l not in set(d["model"])]
    if absent:
        raise ValueError(f"no pool rows for {absent}")
    parts = [g.sample(n=min(len(g), cap_per_class), random_state=seed) for _, g in d.groupby("model")]
    out = pd.concat(parts).sample(frac=1.0, random_state=seed).reset_index(drop=True)
    out["label"] = out["model"].map({l: i for i, l in enumerate(labels)})
    out["weight"] = balanced_weights(out["label"].to_numpy(), len(labels))
    return out[["id", "text", "model", "label", "weight"]]


def balanced_weights(y, n_classes):
    """Per-row inverse-frequency weights, scaled to mean 1."""
    cnt = np.bincount(y, minlength=n_classes).astype(float)
    w = len(y) / (n_classes * np.maximum(cnt, 1))
    return w[y]


def pair_dataset(ds, a, b, labels=TRIANGLE):
    """Binary view (a vs b) of a triangle dataset, label 1 = a. For a pairwise head if chosen."""
    ia, ib = labels.index(a), labels.index(b)
    d = ds[ds["label"].isin([ia, ib])].copy()
    d["label"] = (d["label"] == ia).astype(int)
    d["weight"] = balanced_weights(d["label"].to_numpy(), 2)
    return d.reset_index(drop=True)


def assert_no_overlap(pool_ids, eval_ids):
    """Specialist training ids must not contain any competition train id."""
    both = set(map(str, pool_ids)) & set(map(str, eval_ids))
    if both:
        raise AssertionError(f"{len(both)} ids in both specialist training pool and eval set")


# ---------------------------------------------------------------- re-rank
def top2(p):
    """Indices (first, second) of the two largest columns per row, and the margin p1 - p2."""
    o = np.argsort(-p, axis=1)[:, :2]
    r = np.arange(len(p))
    return o[:, 0], o[:, 1], p[r, o[:, 0]] - p[r, o[:, 1]]


def _softmax(x):
    e = np.exp(x - x.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


def rerank_proba(lp, sp, labels, tri=TRIANGLE, tau=0.3, w=0.5):
    """lp: (n,18) stack log-probs in `labels` order; sp: (n,len(tri)) specialist log-probs/logits over
    the triangle. A row is touched only if both stack top-2 labels are in the triangle and p1-p2 < tau.
    Then the triangle part becomes mass * ((1-w) * stack_within + w * specialist_within), so the
    triangle's total mass is unchanged and a row never leaves the family. Returns (n,18) probs."""
    labels = list(labels)
    p = np.exp(lp - np.logaddexp.reduce(lp, axis=1, keepdims=True))
    ti = [labels.index(t) for t in tri]
    f, s, m = top2(p)
    touch = np.isin(f, ti) & np.isin(s, ti) & (m < tau)
    out = p.copy()
    if touch.any():
        pt = p[np.ix_(touch, ti)]
        mass = pt.sum(1, keepdims=True)
        blend = (1 - w) * pt / mass + w * _softmax(sp[touch])
        out[np.ix_(touch, ti)] = mass * blend
    return out


def rerank_predict(lp, sp, labels, tri=TRIANGLE, tau=0.3, w=0.5):
    return np.asarray(labels)[rerank_proba(lp, sp, labels, tri, tau, w).argmax(1)]


def sp_cols(tri=TRIANGLE):
    return [SP_PREFIX + t for t in tri]


def tune_rerank(fit_df, labels, lp_cols, tri=TRIANGLE, taus=(0.1, 0.2, 0.3, 0.5), ws=(0.25, 0.5, 0.75, 1.0)):
    """Grid-search (tau, w) on the fit folds by balanced accuracy; (0, 0) = no re-rank is the floor."""
    lp, sp = fit_df[lp_cols].to_numpy(), fit_df[sp_cols(tri)].to_numpy()
    best = (rc.balanced_accuracy(fit_df["y"], np.asarray(labels)[lp.argmax(1)]), 0.0, 0.0)
    for tau in taus:
        for w in ws:
            ba = rc.balanced_accuracy(fit_df["y"], rerank_predict(lp, sp, labels, tri, tau, w))
            if ba > best[0] + 1e-9:
                best = (ba, tau, w)
    return best[1], best[2]


def baseline_candidate(labels, lp_cols):
    labels = np.asarray(labels)
    return lambda sample, fit_df: labels[sample[lp_cols].to_numpy().argmax(1)]


def rerank_candidate(labels, lp_cols, tri=TRIANGLE):
    """Candidate for replay_cv: tau and w are tuned on the other folds only (fit_df)."""
    def cand(sample, fit_df):
        tau, w = tune_rerank(fit_df, labels, lp_cols, tri)
        return rerank_predict(sample[lp_cols].to_numpy(), sample[sp_cols(tri)].to_numpy(), labels, tri, tau, w)
    return cand


# ---------------------------------------------------------------- evaluation
def evaluate_rerank(oof, labels, lp_cols, tri=TRIANGLE, regimes=rc.GATE_REGIMES, seeds=range(30), n_boot=300,
                    train_ids=None, fold_sets=None):
    """Paired baseline vs re-rank on replay CV, judged by the Tier 1 gate (replay_cv.accept).
    `oof` needs id, prompt_id, fold, y, lp cols, sp cols; `fold_sets` defaults to the store's `fold`
    column (one set). `train_ids` turns on the guard that every scored row is a train.csv row.
    The triangle's recall gain and the A2 numbers stay in the output as diagnostics."""
    fold_sets = fold_sets if fold_sets is not None else [oof["fold"].to_numpy()]
    base, rr = baseline_candidate(labels, lp_cols), rerank_candidate(labels, lp_cols, tri)
    results = {r: rc.compare(base, rr, oof, fold_sets, r, seeds, n_boot=n_boot, train_ids=train_ids) for r in regimes}
    ok, checks = rc.accept(results, targets=tri) if all(r in results for r in rc.GATE_REGIMES) else (None, {})
    cls = {c: {"delta": v} for c, v in results["default"]["recall_delta"].items()}
    tri_d = float(np.mean([cls[t]["delta"] for t in tri if t in cls]))
    oth = [v["delta"] for c, v in cls.items() if c not in tri]
    out = {"compare": results, "accepted": ok, "checks": checks, "accepted_a1_a3": ok, "per_class": cls,
           "triangle_recall_delta": tri_d, "other_recall_delta_mean": float(np.mean(oth)),
           "other_recall_delta_min": float(np.min(oth))}
    d = results["default"]
    out["a2_pass"] = bool(d["mean"] >= 0.005 and tri_d >= 0.02)  # diagnostic: dBA at the gate bar and triangle recall +2 pts
    out["a4_pass"] = bool(out["other_recall_delta_min"] >= -0.01)
    return out
