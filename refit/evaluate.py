"""Replay-CV comparison of the current PB115 head (A, fitted on train only) and the
refit head (B, train + pool rows from the other folds), plus the 60% kill rule.

Scores the head alone (18-class balanced accuracy on the 115 features), not the full
fork blend: pool rows have no base logits.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import replay_cv as rc
from .head import fit_head

KILL_MIN_WIN_FRAC = 0.60


def feature_cols(n=115):
    return [f"f{i}" for i in range(n)]


def kill_decision(wins, draws, min_frac=KILL_MIN_WIN_FRAC):
    """wins/draws < min_frac -> kill. Ties are not wins."""
    frac = wins / draws
    return {"wins": int(wins), "draws": int(draws), "win_frac": frac, "kill": bool(frac < min_frac)}


def make_candidates(X_tr, y_tr, labels, cols):
    labels = np.asarray(labels)
    l2i = {l: i for i, l in enumerate(labels)}
    base = fit_head(X_tr, y_tr, len(labels))
    cache = {}

    def cand_a(sample, fit_df):
        return labels[base(sample[cols].to_numpy(np.float64)).argmax(1)]

    def cand_b(sample, fit_df):
        key = (len(fit_df), int(fit_df.index[0]), int(fit_df.index[-1]), int(fit_df.index.values.sum()))
        if key not in cache:
            X = np.vstack([X_tr, fit_df[cols].to_numpy(np.float64)])
            y = np.concatenate([y_tr, fit_df["y"].map(l2i).to_numpy()])
            cache[key] = fit_head(X, y, len(labels))
        return labels[cache[key](sample[cols].to_numpy(np.float64)).argmax(1)]
    return cand_a, cand_b, base, cache


def run_compare(oof, X_tr, y_tr, labels, n_seeds=100, n_sets=10, n_boot=200, regimes=("default", "k1", "k3")):
    """oof: id, prompt_id, y (label str), f0..f114. Returns dict with per-regime compare()
    output, accept() verdict and the kill decision on the default regime."""
    cols = feature_cols()
    folds = rc.make_fold_sets(oof, n_sets=n_sets)
    cand_a, cand_b, _, _ = make_candidates(X_tr, y_tr, labels, cols)
    out = {}
    for r in regimes:
        out[r] = rc.compare(cand_a, cand_b, oof, folds, regime=r, seeds=range(n_seeds), n_boot=n_boot if r == "default" else 0)
    ok, checks = rc.accept(out)
    d = out["default"]
    out["accept"], out["checks"] = ok, checks
    out["kill"] = kill_decision(round(d["p_pos"] * n_seeds), n_seeds)
    return out


def panel_eval(panel, pool_oof, X_tr, y_tr, labels, n_boot=200, seed=0):
    """A and B scored on the panel (B fitted on train + all pool rows). BA and a prompt-
    cluster bootstrap CI of the difference. The panel is never fitted on."""
    cols = feature_cols()
    labels = np.asarray(labels)
    l2i = {l: i for i, l in enumerate(labels)}
    a = fit_head(X_tr, y_tr, len(labels))
    b = fit_head(np.vstack([X_tr, pool_oof[cols].to_numpy(np.float64)]),
                 np.concatenate([y_tr, pool_oof["y"].map(l2i).to_numpy()]), len(labels))
    Xp = panel[cols].to_numpy(np.float64)
    ya, yb = labels[a(Xp).argmax(1)], labels[b(Xp).argmax(1)]
    y = panel["y"].to_numpy()
    codes, uniq = pd.factorize(panel["prompt_id"])
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        w = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        diffs.append(rc._weighted_ba(y, yb, w) - rc._weighted_ba(y, ya, w))
    return {"ba_a": rc.balanced_accuracy(y, ya), "ba_b": rc.balanced_accuracy(y, yb),
            "ci95_diff": tuple(np.percentile(diffs, [2.5, 97.5])), "n": len(panel)}
