"""Prompt-grouped replay CV harness (PRI-9, docs/DETAILED_PLAN.md section 3).

Folds are StratifiedGroupKFold on prompt_id, so no prompt is ever on both sides of
a split. Scoring is done on *replay samples*: each held-out prompt is subsampled to
k = 1-3 passages (test-like) and the sample is pushed through a candidate pipeline,
including any post-processing that depends on the sample composition.

Input frame ("oof") needs one row per passage with at least:
    prompt_id, y (label string), plus whatever columns the candidate reads
    (typically member log-prob columns).
A candidate is a function  candidate(sample, fit_df) -> array of predicted labels.
`fit_df` holds only rows from the other folds (fit stackers, bias, etc. there);
anything depending on test composition (grouping, centring) must use `sample` only.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REGIMES = {
    "default": ([1, 2, 3], [0.2, 0.6, 0.2]),
    "k1": ([1], [1.0]),
    "k3": ([1, 2, 3, 4], [0.1, 0.2, 0.3, 0.4]),
}
_REGIME_IDS = {name: i for i, name in enumerate(REGIMES)}  # stable, unlike hash()
PUBLIC_FRAC = 0.4


# ---------------------------------------------------------------- folds
def assert_prompt_disjoint(prompt_ids, folds):
    """Raise if any prompt_id appears in more than one fold."""
    df = pd.DataFrame({"p": np.asarray(prompt_ids), "f": np.asarray(folds)})
    nf = df.groupby("p")["f"].nunique()
    bad = nf[nf > 1]
    if len(bad):
        raise AssertionError(f"{len(bad)} prompt_ids span several folds, e.g. {list(bad.index[:3])}")
    for f in df["f"].unique():
        tr = set(df.loc[df["f"] != f, "p"])
        va = set(df.loc[df["f"] == f, "p"])
        if tr & va:
            raise AssertionError(f"prompt_id in both train and validation of fold {f}")


def make_folds(df, n_splits=5, seed=42, label_col="y", group_col="prompt_id"):
    """StratifiedGroupKFold(shuffle) fold id per row; asserts prompt-disjointness."""
    folds = np.full(len(df), -1, dtype=int)
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for f, (_, va) in enumerate(sgkf.split(df, df[label_col], groups=df[group_col])):
        folds[va] = f
    assert (folds >= 0).all()
    assert_prompt_disjoint(df[group_col].values, folds)
    return folds


def make_fold_sets(df, n_sets=10, n_splits=5, seed=42, **kw):
    """Canonical folds first (seed), then n_sets-1 alternative assignments for downstream steps."""
    return [make_folds(df, n_splits, seed + i, **kw) for i in range(n_sets)]


def save_fold_file(df, folds, path, id_col="id"):
    pd.DataFrame({id_col: df[id_col].values, "prompt_id": df["prompt_id"].values, "fold": folds}).to_csv(path, index=False)


def load_fold_file(df, path, id_col="id"):
    ff = pd.read_csv(path, dtype={id_col: str})
    m = ff.set_index(id_col)["fold"].reindex(df[id_col].astype(str))
    assert m.notna().all(), "fold file does not cover all rows"
    folds = m.values.astype(int)
    assert_prompt_disjoint(df["prompt_id"].values, folds)
    return folds


# ---------------------------------------------------------------- metric
def balanced_accuracy(y_true, y_pred):
    """Macro recall over classes present in y_true (as Kaggle does on a subset)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    if len(y_true) == 0:
        return np.nan
    classes = np.unique(y_true)
    return float(np.mean([(y_pred[y_true == c] == c).mean() for c in classes]))


# ---------------------------------------------------------------- sampling
def draw_sample(held, rng, regime, w, label_col="y", group_col="prompt_id"):
    """Positional indices into `held`: k passages per prompt, drawn without replacement
    with probability proportional to the seed's class weights w (dict label -> weight)."""
    ks, pk = REGIMES[regime]
    picked = []
    for _, idx in held.groupby(group_col).indices.items():
        k = min(int(rng.choice(ks, p=pk)), len(idx))
        p = held[label_col].iloc[idx].map(w).to_numpy(dtype=float)
        p = p / p.sum()
        picked.extend(rng.choice(idx, size=k, replace=False, p=p))
    return np.sort(np.array(picked, dtype=int))


def iter_replay_samples(oof, fold_sets, regime, seeds=range(30), alpha=2.0, label_col="y"):
    """Deterministic stream of (seed, fold, fit_df, sample, is_public). Candidates are
    compared on identical streams (paired). Seeds are replay seeds, not model seeds."""
    labels = sorted(oof[label_col].unique())
    for seed in seeds:
        rng = np.random.default_rng([int(seed), _REGIME_IDS[regime]])
        w = dict(zip(labels, rng.dirichlet(alpha * np.ones(len(labels)))))  # class-mix shift
        folds = fold_sets[seed % len(fold_sets)]
        for f in np.unique(folds):
            held = oof[folds == f].reset_index(drop=True)
            fit_df = oof[folds != f]
            sample = held.iloc[draw_sample(held, rng, regime, w, label_col)].reset_index(drop=True)
            is_pub = rng.random(len(sample)) < PUBLIC_FRAC
            yield seed, int(f), fit_df, sample, is_pub


# ---------------------------------------------------------------- replay
def replay(candidate, oof, fold_sets, regime="default", seeds=range(30), alpha=2.0, label_col="y"):
    """Run candidate end-to-end on every replay sample. Returns a per-row frame:
    seed, fold, id/prompt_id/y, yhat, is_pub (for pooled / per-fold / public / private BA)."""
    _require(oof, ["id", "prompt_id", label_col], "replay (oof)")
    parts = []
    for seed, f, fit_df, sample, is_pub in iter_replay_samples(oof, fold_sets, regime, seeds, alpha, label_col):
        yhat = np.asarray(candidate(sample, fit_df))
        assert len(yhat) == len(sample), "candidate must return one label per sample row"
        keep = [c for c in ("id", "prompt_id", label_col) if c in sample.columns]
        part = sample[keep].copy()
        part["yhat"], part["is_pub"] = yhat, is_pub
        part["seed"], part["fold"] = seed, f
        parts.append(part)
    return pd.concat(parts, ignore_index=True).rename(columns={label_col: "y"})


def _ba_by_seed(res, mask=None):
    r = res if mask is None else res[mask]
    return r.groupby("seed").apply(lambda g: balanced_accuracy(g["y"], g["yhat"]), include_groups=False)


def summarize(res):
    """Two views (DETAILED_PLAN 3.4): per-fold mean over seeds, and pooled (decision metric:
    5 folds pooled within a seed, then averaged over seeds). Also public/private parts."""
    ba_fold = res.groupby(["seed", "fold"]).apply(lambda g: balanced_accuracy(g["y"], g["yhat"]), include_groups=False)
    per_fold = ba_fold.groupby("fold").agg(["mean", "std"])
    pooled = _ba_by_seed(res)
    pub, priv = _ba_by_seed(res, res["is_pub"]), _ba_by_seed(res, ~res["is_pub"])
    return {
        "per_fold": per_fold, "fold_mean": per_fold["mean"].mean(), "fold_sd": per_fold["mean"].std(),
        "pooled_mean": pooled.mean(), "pooled_sd": pooled.std(),
        "public_mean": pub.mean(), "private_mean": priv.mean(),
        "rows_per_seed": len(res) / res["seed"].nunique(),
    }


# ---------------------------------------------------------------- paired comparison
def _require(df, cols, what):
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"{what}: missing required column(s) {missing}; found {list(df.columns)}")


def _weighted_ba(y, yhat, w):
    cls = np.unique(y[w > 0])
    return float(np.mean([w[(y == c) & (yhat == c)].sum() / w[y == c].sum() for c in cls]))


def prompt_bootstrap_ci(res_a, res_b, n_boot=1000, seed=0):
    """95% CI of mean paired dBA (b - a) resampling prompts (the unit of independence)."""
    need = ["seed", "fold", "id", "prompt_id", "y", "yhat"]
    _require(res_a, need, "prompt_bootstrap_ci (res_a)")
    _require(res_b, need, "prompt_bootstrap_ci (res_b)")
    a = res_a.sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    b = res_b.sort_values(["seed", "fold", "id"]).reset_index(drop=True)
    assert (a[["seed", "id"]].values == b[["seed", "id"]].values).all(), "samples are not paired"
    codes, uniq = pd.factorize(a["prompt_id"])
    rng = np.random.default_rng(seed)
    seed_idx = [np.where(a["seed"].values == s)[0] for s in a["seed"].unique()]
    y, ya, yb = a["y"].to_numpy(), a["yhat"].to_numpy(), b["yhat"].to_numpy()
    out = []
    for _ in range(n_boot):
        pw = np.bincount(rng.integers(0, len(uniq), len(uniq)), minlength=len(uniq))[codes].astype(float)
        d = [_weighted_ba(y[i], yb[i], pw[i]) - _weighted_ba(y[i], ya[i], pw[i]) for i in seed_idx if pw[i].sum() > 0]
        out.append(np.mean(d))
    return tuple(np.percentile(out, [2.5, 97.5]))


def compare(cand_a, cand_b, oof, fold_sets, regime="default", seeds=range(30), alpha=2.0, n_boot=1000):
    """Paired a vs b on identical samples. dBA = pooled BA(b) - pooled BA(a) per seed."""
    ra = replay(cand_a, oof, fold_sets, regime, seeds, alpha)
    rb = replay(cand_b, oof, fold_sets, regime, seeds, alpha)
    d = _ba_by_seed(rb) - _ba_by_seed(ra)
    lo, hi = prompt_bootstrap_ci(ra, rb, n_boot) if n_boot else (np.nan, np.nan)
    return {"regime": regime, "ba_a": _ba_by_seed(ra).mean(), "ba_b": _ba_by_seed(rb).mean(),
            "mean": float(d.mean()), "p_pos": float((d > 0).mean()), "ci95": (lo, hi)}


def accept(results, lb_delta=None):
    """Acceptance rule 3.6 (accuracy parts). `results` maps regime -> compare() output
    and must contain default, k1 and k3. Runtime budget is checked by the caller."""
    for r in ("default", "k1", "k3"):
        if r not in results:
            raise ValueError(f"accept: results is missing regime '{r}'; have {list(results)}")
        miss = [k for k in ("mean", "p_pos", "ci95") if k not in results[r]]
        if miss:
            raise ValueError(f"accept: results['{r}'] is missing key(s) {miss}")
    d, k1, k3 = results["default"], results["k1"], results["k3"]
    checks = {
        "default_mean_pos": d["mean"] > 0,
        "default_p_pos_ge_80": d["p_pos"] >= 0.8,
        "default_ci_lo_gt_-0.001": d["ci95"][0] > -0.001,
        "k1_not_worse": k1["mean"] >= -0.002,
        "k3_not_worse": k3["mean"] >= -0.002,
    }
    if lb_delta is not None:
        checks["lb_drop_le_0.015"] = lb_delta >= -0.015
    return all(checks.values()), checks


# ---------------------------------------------------------------- calibration
def oof_lb_gap(oof_ba, lb, lo=0.01, hi=0.04):
    """Expected OOF-LB gap check (PRI-9): OOF sits ~0.01-0.04 above public LB."""
    gap = oof_ba - lb
    return gap, lo <= gap <= hi


# ---------------------------------------------------------------- helper candidates
def sum_logprob_candidate(cols, labels, weights=None):
    """Plain weighted sum of member log-prob blocks. cols: list of per-member column lists
    (each in `labels` order). Dropping a member = removing it from cols."""
    labels = np.asarray(labels)
    ws = weights or [1.0] * len(cols)

    def cand(sample, fit_df):
        s = sum(w * sample[c].to_numpy() for w, c in zip(ws, cols))
        return labels[s.argmax(1)]
    return cand


def dump_json(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=2, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))
