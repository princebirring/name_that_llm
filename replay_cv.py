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

import hashlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

REGIMES = {
    "default": ([1, 2, 3], [0.2, 0.6, 0.2]),
    "k1": ([1], [1.0]),
    "k3": ([1, 2, 3, 4], [0.1, 0.2, 0.3, 0.4]),
    # k as `default`, equal class weights: the hidden test is probably near-balanced and Dirichlet(2)
    # alone would penalise balancing steps (docs/REPLAY_CV.md, Tier 1 gate).
    "balanced": ([1, 2, 3], [0.2, 0.6, 0.2]),
}
EQUAL_WEIGHT_REGIMES = frozenset({"balanced"})
GATE_REGIMES = ("default", "balanced", "k1", "k3")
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
def class_weights(labels, regime, rng, alpha=2.0):
    """Per-seed class weights (dict label -> weight). Equal for `balanced`, Dirichlet(alpha) otherwise.
    `balanced` draws nothing from rng, so the other regimes' streams are unchanged."""
    labels = list(labels)
    if regime in EQUAL_WEIGHT_REGIMES:
        return {l: 1.0 / len(labels) for l in labels}
    return dict(zip(labels, rng.dirichlet(alpha * np.ones(len(labels)))))


def assert_scored_in_train(scored_ids, train_ids, what="scored rows"):
    """Gate guard: only competition train.csv rows may be scored. Pool and panel rows may sit in
    fit_df (fit_extra) only. Raises AssertionError listing a few offending ids."""
    train_ids = set(map(str, train_ids))
    bad = [i for i in map(str, scored_ids) if i not in train_ids]
    if bad:
        raise AssertionError(f"{what}: {len(bad)} row id(s) are not in train.csv, e.g. {bad[:3]}")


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


def iter_replay_samples(oof, fold_sets, regime, seeds=range(30), alpha=2.0, label_col="y",
                        train_ids=None, fit_extra=None):
    """Deterministic stream of (seed, fold, fit_df, sample, is_public). Candidates are
    compared on identical streams (paired). Seeds are replay seeds, not model seeds.

    train_ids: ids of competition train.csv. When given, every scored row (all of `oof`, and each
    sample) must be in it, else AssertionError (gate guard).
    fit_extra: rows (e.g. pool) appended to every fit_df and never scored; ids must not overlap `oof`."""
    if train_ids is not None:
        assert_scored_in_train(oof["id"], train_ids, "scored stream")
    if fit_extra is not None and len(fit_extra):
        clash = set(fit_extra["id"].astype(str)) & set(oof["id"].astype(str))
        if clash:
            raise AssertionError(f"fit_extra overlaps the scored frame ({len(clash)} ids)")
    labels = sorted(oof[label_col].unique())
    for seed in seeds:
        rng = np.random.default_rng([int(seed), _REGIME_IDS[regime]])
        w = class_weights(labels, regime, rng, alpha)  # class-mix shift
        folds = fold_sets[seed % len(fold_sets)]
        for f in np.unique(folds):
            held = oof[folds == f].reset_index(drop=True)
            fit_df = oof[folds != f]
            if fit_extra is not None and len(fit_extra):
                fit_df = pd.concat([fit_df, fit_extra], ignore_index=True)
            sample = held.iloc[draw_sample(held, rng, regime, w, label_col)].reset_index(drop=True)
            if train_ids is not None:
                assert_scored_in_train(sample["id"], train_ids, "scored sample")
            is_pub = rng.random(len(sample)) < PUBLIC_FRAC
            yield seed, int(f), fit_df, sample, is_pub


# ---------------------------------------------------------------- replay
def replay(candidate, oof, fold_sets, regime="default", seeds=range(30), alpha=2.0, label_col="y",
           train_ids=None, fit_extra=None):
    """Run candidate end-to-end on every replay sample. Returns a per-row frame:
    seed, fold, id/prompt_id/y, yhat, is_pub (for pooled / per-fold / public / private BA)."""
    _require(oof, ["id", "prompt_id", label_col], "replay (oof)")
    parts = []
    for seed, f, fit_df, sample, is_pub in iter_replay_samples(oof, fold_sets, regime, seeds, alpha, label_col,
                                                                train_ids, fit_extra):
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


def recall_by_class(res):
    """Pooled per-class recall of a replay result (all seeds, folds)."""
    return {c: float((g["yhat"] == c).mean()) for c, g in res.groupby("y")}


def compare(cand_a, cand_b, oof, fold_sets, regime="default", seeds=range(30), alpha=2.0, n_boot=1000,
            train_ids=None, fit_extra=None):
    """Paired a vs b on identical samples. dBA = pooled BA(b) - pooled BA(a) per seed.
    Also returns per-class recall deltas (b - a) for the collateral rule."""
    ra = replay(cand_a, oof, fold_sets, regime, seeds, alpha, train_ids=train_ids, fit_extra=fit_extra)
    rb = replay(cand_b, oof, fold_sets, regime, seeds, alpha, train_ids=train_ids, fit_extra=fit_extra)
    d = _ba_by_seed(rb) - _ba_by_seed(ra)
    lo, hi = prompt_bootstrap_ci(ra, rb, n_boot) if n_boot else (np.nan, np.nan)
    qa, qb = recall_by_class(ra), recall_by_class(rb)
    return {"regime": regime, "ba_a": _ba_by_seed(ra).mean(), "ba_b": _ba_by_seed(rb).mean(),
            "mean": float(d.mean()), "p_pos": float((d > 0).mean()), "ci95": (lo, hi),
            "recall_delta": {c: qb[c] - qa[c] for c in qa}}


# ---------------------------------------------------------------- the gate (docs/REPLAY_CV.md)
GATE = {
    "default_min_mean": 0.005,       # rule 1: paired mean dBA
    "default_min_p_pos": 0.80,       # rule 1: share of seeds with dBA > 0
    "balanced_min_mean": 0.003,      # rule 2
    "k_min_mean": -0.002,            # rule 3: k1 and k3
    "max_collateral_loss": 0.01,     # rule 4: recall of any non-target label
}


def accept(results, targets, lb_delta=None):
    """Tier 1 accept rule, rules 1 to 4 (rule 5, runtime and gain per added minute, is recorded by the caller).

    `results` maps regime -> compare() output and must hold default, balanced, k1, k3; the default
    entry also needs `recall_delta` and a computed bootstrap CI. `targets` lists the labels the change
    is meant to affect (empty for a global change: then every label counts as collateral).
      1. default: mean dBA >= +0.005, CI95 lower bound > 0, positive in >= 80% of seeds.
      2. balanced: mean dBA >= +0.003.
      3. k1 and k3: mean dBA >= -0.002.
      4. no label outside `targets` loses more than 1 pt of recall (default regime).
    Head-alone BA never enters here. Returns (accepted, checks)."""
    for r in GATE_REGIMES:
        if r not in results:
            raise ValueError(f"accept: results is missing regime '{r}'; have {list(results)}")
        miss = [k for k in ("mean", "p_pos", "ci95") if k not in results[r]]
        if miss:
            raise ValueError(f"accept: results['{r}'] is missing key(s) {miss}")
    d, bal, k1, k3 = (results[r] for r in GATE_REGIMES)
    if "recall_delta" not in d:
        raise ValueError("accept: results['default'] is missing 'recall_delta' (rule 4)")
    if not np.isfinite(d["ci95"][0]):
        raise ValueError("accept: the default regime needs a bootstrap CI (n_boot > 0)")
    outside = {c: v for c, v in d["recall_delta"].items() if c not in set(targets)}
    worst = min(outside.values()) if outside else 0.0
    checks = {
        "default_mean_ge_0.005": bool(d["mean"] >= GATE["default_min_mean"]),
        "default_ci_lo_gt_0": bool(d["ci95"][0] > 0),
        "default_p_pos_ge_80": bool(d["p_pos"] >= GATE["default_min_p_pos"]),
        "balanced_mean_ge_0.003": bool(bal["mean"] >= GATE["balanced_min_mean"]),
        "k1_mean_ge_-0.002": bool(k1["mean"] >= GATE["k_min_mean"]),
        "k3_mean_ge_-0.002": bool(k3["mean"] >= GATE["k_min_mean"]),
        "collateral_recall_loss_le_1pt": bool(worst >= -GATE["max_collateral_loss"]),
    }
    if lb_delta is not None:
        checks["lb_drop_le_0.015"] = bool(lb_delta >= -0.015)
    return all(checks.values()), checks


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fold_set_hash(ids, fold_sets):
    """Hash of the id -> fold assignment of every fold set (same recipe as oof_store.fold_hash)."""
    h = hashlib.sha256()
    for k, folds in enumerate(fold_sets):
        h.update(f"set{k};".encode())
        for i, f in sorted(zip(map(str, ids), map(int, folds))):
            h.update(f"{i}:{f};".encode())
    return h.hexdigest()[:16]


def git_commit(repo=None):
    """HEAD commit of the repo holding this file, with '+dirty' if the tree has uncommitted changes."""
    repo = str(repo or Path(__file__).resolve().parent)
    try:
        sha = subprocess.run(["git", "-C", repo, "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", repo, "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("+dirty" if dirty else "")
    except Exception:
        return "unknown"


def provenance(oof, fold_sets, train_csv, seeds, n_boot, fit_extra=None):
    """What a result JSON must record: seeds, fold-file hash, train.csv hash and commit."""
    seeds = list(seeds)
    contiguous = seeds == list(range(seeds[0], seeds[0] + len(seeds)))
    return {
        "seeds": {"start": seeds[0], "stop": seeds[-1] + 1, "n": len(seeds)} if contiguous else seeds,
        "n_boot": n_boot, "n_fold_sets": len(fold_sets), "fold_hash": fold_set_hash(oof["id"], fold_sets),
        "train_csv_sha256": file_sha256(train_csv) if train_csv else None,
        "n_scored_rows": int(len(oof)), "n_fit_extra_rows": int(0 if fit_extra is None else len(fit_extra)),
        "commit": git_commit(),
    }


def gate(base, cand, oof, fold_sets, targets, train_ids, train_csv=None, seeds=range(30), n_boot=1000,
         fit_extra=None, extra=None, regimes=GATE_REGIMES):
    """Score `cand` against `base` through the decision on competition train rows only.

    base, cand: candidate functions fn(sample, fit_df) -> labels that already include the integration
    rule the change will use in the submission. Returns a JSON-ready dict: per-regime compare output,
    accept verdict and checks, provenance (seeds, fold-set hash, train.csv sha256, commit) and runtime.
    `extra` (e.g. head-alone BA) is stored under 'reported_only' and never decides."""
    t0 = time.time()
    seeds = list(seeds)
    res = {r: compare(base, cand, oof, fold_sets, r, seeds, n_boot=n_boot if r == "default" else 0,
                      train_ids=train_ids, fit_extra=fit_extra) for r in regimes}
    ok, checks = accept(res, targets)
    return {
        "tier": 1, "accepted": bool(ok), "checks": checks, "targets": list(targets), "gate": dict(GATE),
        "regimes": res,
        "provenance": provenance(oof, fold_sets, train_csv, seeds, n_boot, fit_extra),
        "runtime_s": round(time.time() - t0, 1),
        "reported_only": extra or {},
    }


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
