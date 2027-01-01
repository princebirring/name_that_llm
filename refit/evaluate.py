"""PB115 refit head: diagnostics on the pool distribution, and the Tier 1 gate port.

`run_compare` and `panel_eval` score the head alone on POOL rows (diagnostic, pool distribution;
the public test follows the train distribution). They do not decide anything: the 60%-wins kill
rule below is kept only to reproduce the recorded PRI-13 numbers. Promotion is decided by
`gate_refit_head`: the head goes through the fork's integration rule on a base's 18-class
log-probs (max-cover 0.30, hybrid_alpha 0.20, temperature match, 25% change cap) and is scored
on held-out competition train rows only (docs/REPLAY_CV.md). Pool rows appear in fit_df only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

import replay_cv as rc
from scipy.special import log_softmax

import oof_store as st
from .head import fit_head

KILL_MIN_WIN_FRAC = 0.60   # DIAGNOSTIC ONLY (pool distribution); superseded by replay_cv.accept
DIAGNOSTIC_NOTE = "diagnostic, pool distribution: does not decide promotion (see docs/REPLAY_CV.md, Tier 1 gate)"

# The fork's PB115 integration rule (kaggle_fork v1_stage: --max-cover, --hybrid-alpha, --marg-w,
# --marg-href, --max-changed; W and entropy_ref from ll_model.json).
INTEGRATION = {"select_classes": ("glm-5.3", "glm-5.3-flash"), "max_cover": 0.30, "hybrid_alpha": 0.20,
               "marg_w": 1.2, "marg_href": 0.90, "W": 1.5, "entropy_ref": 0.5692304418233374, "max_changed": 0.25}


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
    """DIAGNOSTIC, pool distribution. oof: id, prompt_id, y (label str), f0..f114 (pool rows).
    Returns per-regime compare() output and the 60%-wins number on the default regime."""
    cols = feature_cols()
    folds = rc.make_fold_sets(oof, n_sets=n_sets)
    cand_a, cand_b, _, _ = make_candidates(X_tr, y_tr, labels, cols)
    out = {}
    for r in regimes:
        out[r] = rc.compare(cand_a, cand_b, oof, folds, regime=r, seeds=range(n_seeds), n_boot=n_boot if r == "default" else 0)
    d = out["default"]
    out["distribution"] = "pool"
    out["diagnostic"] = DIAGNOSTIC_NOTE
    out["kill"] = kill_decision(round(d["p_pos"] * n_seeds), n_seeds)  # diagnostic only
    return out


def panel_eval(panel, pool_oof, X_tr, y_tr, labels, n_boot=200, seed=0):
    """DIAGNOSTIC, pool distribution. A and B scored on the panel (B fitted on train + all pool rows).
    BA and a prompt-cluster bootstrap CI of the difference. The panel is never fitted on."""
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
            "ci95_diff": tuple(np.percentile(diffs, [2.5, 97.5])), "n": len(panel),
            "distribution": "pool", "diagnostic": DIAGNOSTIC_NOTE}


# ---------------------------------------------------------------- Tier 1 gate port
def match_temperature(z, h_ref):
    """T' with mean entropy of log_softmax(T' z) equal to h_ref (as in the fork's v1_stage)."""
    def ent(x):
        return float(-(np.exp(x) * x).sum(1).mean())
    lo, hi = 1e-3, 1e3
    if ent(log_softmax(z * hi, 1)) > h_ref or ent(log_softmax(z * lo, 1)) < h_ref:
        raise ValueError("entropy_ref out of reach")
    for _ in range(100):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if ent(log_softmax(z * mid, 1)) > h_ref else (lo, mid)
    return float(np.sqrt(lo * hi))


def marginal_logodds(ll_18, labels):
    """GLM vs non-GLM log-odds update (the fork's marginal_logodds)."""
    g53, gf = labels.index("glm-5.3"), labels.index("glm-5.3-flash")
    non = np.ones(len(labels), dtype=bool)
    non[[g53, gf]] = False
    p18 = np.clip(np.exp(ll_18), 1e-8, 1.0)
    p_other = np.clip(p18[:, non].sum(1), 1e-8, 1.0)
    prior = np.log(1.0 / float(non.sum()))
    out = np.zeros_like(ll_18)
    out[:, g53] = np.log(p18[:, g53]) - (np.log(p_other) + prior)
    out[:, gf] = np.log(p18[:, gf]) - (np.log(p_other) + prior)
    return out


def apply_head_rule(lp, head_predict, X, labels, cfg=INTEGRATION):
    """The fork's PB115 integration on one sample. lp: (n,18) base log-probs, X: (n,115) head features,
    head_predict: X_sel -> (m,18) probabilities. Returns (final labels, info). Rows are queued by
    base mass on the GLM pair, the top max_cover share is read, the hybrid delta is added to the
    base log-probs of those rows, and the whole stage is dropped when it changes more than
    max_changed of the rows (or the temperature cannot be matched)."""
    labels = list(labels)
    zl = log_softmax(lp, 1)
    before = zl.argmax(1)
    n_sel = int(cfg["max_cover"] * len(zl))
    info = {"n_sel": n_sel, "changed": 0.0, "dropped": None}
    if n_sel == 0:
        info["dropped"] = "no_rows"
        return np.asarray(labels)[before], info
    idx = [labels.index(c) for c in cfg["select_classes"]]
    order = np.argsort(-np.exp(zl[:, idx]).sum(1), kind="stable")
    sel = order[:n_sel]
    ll = np.log(np.clip(head_predict(X[sel]), 1e-8, 1.0))
    alpha = cfg["hybrid_alpha"]
    try:
        tp18 = match_temperature(zl, cfg["entropy_ref"])
        w18 = cfg["W"] / tp18
        if alpha > 0:
            w3 = cfg["marg_w"] / match_temperature(zl, cfg["marg_href"])
            delta = (1 - alpha) * w18 * ll + alpha * w3 * marginal_logodds(ll, labels)
        else:
            delta = w18 * ll
    except ValueError:
        info["dropped"] = "temperature_out_of_reach"
        return np.asarray(labels)[before], info
    post = zl.copy()
    post[sel] = zl[sel] + delta
    after = post.argmax(1)
    info["changed"] = float((before != after).mean())
    if info["changed"] > cfg["max_changed"]:
        info["dropped"] = "change_cap"
        return np.asarray(labels)[before], info
    return np.asarray(labels)[after], info


def head_through_rule_candidate(labels, lp_cols, cols, cfg=INTEGRATION, cache=None):
    """Replay candidate: PB115 head fitted on fit_df (other-fold train rows + any pool rows appended
    by the harness), taken through the integration rule on the sample's base log-probs."""
    labels = list(labels)
    l2i = {l: i for i, l in enumerate(labels)}
    cache = {} if cache is None else cache

    def get_head(fit_df):
        key = int(pd.util.hash_pandas_object(fit_df["id"], index=False).sum()), len(fit_df)
        if key not in cache:
            cache[key] = fit_head(fit_df[cols].to_numpy(np.float64), fit_df["y"].map(l2i).to_numpy(), len(labels))
        return cache[key]

    def cand(sample, fit_df):
        head = get_head(fit_df)
        yhat, _ = apply_head_rule(sample[lp_cols].to_numpy(np.float64), head, sample[cols].to_numpy(np.float64), labels, cfg)
        return yhat
    return cand, get_head


def head_alone_ba(oof, get_head, folds, labels, cols):
    """Reported only, never decides: head-alone 18-class BA on held-out train rows."""
    labels = np.asarray(labels)
    ba = []
    for f in np.unique(folds):
        held, fit_df = oof[folds == f], oof[folds != f]
        ba.append(rc.balanced_accuracy(held["y"], labels[get_head(fit_df)(held[cols].to_numpy(np.float64)).argmax(1)]))
    return {"per_fold": [float(b) for b in ba], "mean": float(np.mean(ba))}


def gate_refit_head(oof, pool, labels, train_ids, train_csv=None, seeds=range(30), n_boot=1000, n_sets=1,
                    cfg=INTEGRATION, use_pool=True):
    """Tier 1 gate for the refit head through the integration rule on a base.
    oof: id, prompt_id, y, lp_<label> (base log-probs), f0..f114 for competition train rows, scored.
    pool: same f columns for pool rows (fit_df only, never scored); ignored if use_pool is False
    (the shipped head: train rows only). Base = the base's own argmax."""
    cols = feature_cols()
    lp_cols = st.lp_cols(labels)
    folds = rc.make_fold_sets(oof, n_sets=n_sets)
    cand, get_head = head_through_rule_candidate(labels, lp_cols, cols, cfg)
    base = lambda sample, fit_df: np.asarray(labels)[sample[lp_cols].to_numpy().argmax(1)]  # noqa: E731
    extra = pool[["id", "prompt_id", "y", *cols]] if (use_pool and pool is not None) else None
    targets = list(cfg["select_classes"])
    def fitted(fd):  # head for the fit rows of a fold, with the pool rows appended as the harness does
        return get_head(fd if extra is None else pd.concat([fd, extra], ignore_index=True))
    alone = head_alone_ba(oof, fitted, folds[0], labels, cols)
    alone["note"] = "head alone, on held-out train rows; reported only, never decides"
    res = rc.gate(base, cand, oof, folds, targets, train_ids, train_csv=train_csv, seeds=seeds, n_boot=n_boot,
                  fit_extra=extra, extra={"head_alone_ba_heldout_train": alone})
    res["integration_rule"] = {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}
    return res
