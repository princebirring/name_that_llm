"""Class-balance replay (plan ntl-train-cv-gate, section 3 #2): compare the Sinkhorn class-balance
settings of the re-base lineage on proxy_stack OOF, train.csv rows only, through the decision.

    python scripts/class_balance_replay.py --train-csv train.csv --store STORE --seeds 100 \
        --out docs/gate_results/class_balance_replay.json [--view per_fold|pooled|large]

The step is `decide_scores` of the notebook's infer.py (kaggle_rebase/): P = softmax of the blend;
target = (1 - rho) * mean(P) + rho * train class prior; 100 Sinkhorn column/row rescalings give Q;
score = (1 - s) log P + s log Q. Settings (s = --sinkhorn, rho = --sinkhorn_target_mix):
  A 0.75 / 1.0 (published), B 0.30 / 0.35 (the weaker earlier setting), C no balancing (s = 0).
The step is test-composition dependent, so it runs on the replay sample only (the prior is the class
count of the other folds). Default view: one sample per fold, as in the gate. `--view pooled`: the five
fold samples of a seed are concatenated before the step (about 5x the rows); `--view large`: 4,000 rows
drawn with replacement from all train OOF rows at the regime's class shares (test-sized). The OOF rows
are out-of-fold, so both stay leak free.
Regimes: balanced; Dirichlet alpha 2 (gate default) and alpha 5 (k 1 to 3); k1; k3.
"""
import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import oof_store as st  # noqa: E402
import replay_cv as rc  # noqa: E402

SETTINGS = {"A": (0.75, 1.0), "B": (0.30, 0.35), "C": (0.0, 0.35)}
REGIME_SPECS = {  # name -> (replay regime, Dirichlet alpha)
    "balanced": ("balanced", 2.0), "alpha2": ("default", 2.0), "alpha5": ("default", 5.0),
    "k1": ("k1", 2.0), "k3": ("k3", 2.0),
}


def sinkhorn_scores(P, prior, strength, rho, iters=100):
    """infer.py decide_scores, verbatim apart from taking the prior as an argument."""
    Q = P.copy()
    marg = np.clip(P.mean(0), 1e-6, None)
    marg /= marg.sum()
    target = np.clip((1.0 - rho) * marg + rho * prior, 1e-6, None)
    target /= target.sum()
    for _ in range(iters):
        Q *= (len(Q) * target[None, :]) / np.clip(Q.sum(0, keepdims=True), 1e-12, None)
        Q /= np.clip(Q.sum(1, keepdims=True), 1e-12, None)
    return (1 - strength) * np.log(P + 1e-12) + strength * np.log(Q + 1e-12)


def make_decider(labels, lpc, strength, rho, y_col="y"):
    labels = np.asarray(labels)
    idx = {l: i for i, l in enumerate(labels)}

    def prior_of(ys):
        c = np.bincount([idx[v] for v in ys], minlength=len(labels)).astype(float) + 1.0
        return c / c.sum()

    def decide(sample, prior_ys):
        z = sample[lpc].to_numpy()
        P = np.exp(z - z.max(1, keepdims=True))
        P /= P.sum(1, keepdims=True)
        if strength == 0.0:
            return labels[np.log(P + 1e-12).argmax(1)]
        return labels[sinkhorn_scores(P, prior_of(prior_ys), strength, rho).argmax(1)]

    return decide


def replay_perfold(decide, oof, fold_sets, regime, alpha, seeds, train_ids):
    return rc.replay(lambda sample, fit_df: decide(sample, fit_df["y"]), oof, fold_sets, regime, seeds, alpha,
                     train_ids=train_ids)


def replay_pooled(decide, oof, fold_sets, regime, alpha, seeds, train_ids):
    """Concatenate the fold samples of a seed, apply the decision once. Same sample stream as per-fold."""
    parts, cur, buf = [], None, []

    def flush():
        if not buf:
            return
        s = pd.concat([b[0] for b in buf], ignore_index=True)
        pub = np.concatenate([b[1] for b in buf])
        yhat = np.asarray(decide(s, oof["y"]))
        part = s[["id", "prompt_id", "y"]].copy()
        part["yhat"], part["is_pub"], part["seed"] = yhat, pub, buf[0][3]
        part["fold"] = np.concatenate([np.full(len(b[0]), b[2]) for b in buf])
        parts.append(part)

    for seed, f, fit_df, sample, is_pub in rc.iter_replay_samples(oof, fold_sets, regime, seeds, alpha,
                                                                    train_ids=train_ids):
        if cur is not None and seed != cur:
            flush()
            buf.clear()
        cur = seed
        buf.append((sample, is_pub, f, seed))
    flush()
    return pd.concat(parts, ignore_index=True)


def replay_large(decide, oof, fold_sets, regime, alpha, seeds, train_ids, n_rows=4000):
    """Test-sized sample: n_rows drawn with replacement from all train OOF rows, class share = the seed's
    class weights (equal for `balanced`). Isolates the sample-size effect of the Sinkhorn step; k1/k3 do
    not apply. Rows repeat, so the prompt bootstrap CI is a little narrow."""
    rc.assert_scored_in_train(oof["id"], train_ids, "scored stream")
    y = oof["y"].to_numpy()
    labels = sorted(set(y))
    counts = pd.Series(y).value_counts()
    parts = []
    for seed in seeds:
        rng = np.random.default_rng([int(seed), 99, rc._REGIME_IDS[regime]])
        w = rc.class_weights(labels, regime, rng, alpha)
        p = np.array([w[c] / counts[c] for c in y])
        i = np.sort(rng.choice(len(oof), size=n_rows, replace=True, p=p / p.sum()))
        s = oof.iloc[i].reset_index(drop=True)
        part = s[["id", "prompt_id", "y"]].copy()
        part["yhat"], part["is_pub"] = np.asarray(decide(s, oof["y"])), rng.random(n_rows) < rc.PUBLIC_FRAC
        part["seed"], part["fold"] = seed, 0
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def ba_by_seed(res):
    return rc._ba_by_seed(res)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--base", default="proxy_stack")
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--view", choices=("per_fold", "pooled", "large"), default="per_fold")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    t0 = time.time()
    df, meta = st.read_member(a.store, a.base)
    if not meta["leak_free"]:
        raise SystemExit("base is not leak free")
    labels, lpc = meta["labels"], st.lp_cols(meta["labels"])
    oof = df.copy()
    oof["id"] = oof["id"].astype(str)
    train_ids = pd.read_csv(a.train_csv, usecols=["id"], dtype={"id": str})["id"]
    fold_sets = rc.make_fold_sets(oof, n_sets=10)
    seeds = list(range(a.seeds))
    run = {"per_fold": replay_perfold, "pooled": replay_pooled, "large": replay_large}[a.view]
    deciders = {k: make_decider(labels, lpc, s, r) for k, (s, r) in SETTINGS.items()}
    out = {"view": a.view, "settings": {k: {"sinkhorn": s, "target_mix": r}
           for k, (s, r) in SETTINGS.items()}, "regimes": {}}
    for name, (regime, alpha) in REGIME_SPECS.items():
        if a.view == "large" and regime in ("k1", "k3"):
            continue
        res = {k: run(d, oof, fold_sets, regime, alpha, seeds, train_ids) for k, d in deciders.items()}
        ba = {k: ba_by_seed(r) for k, r in res.items()}
        entry = {"regime": regime, "alpha": alpha if regime == "default" else None,
                 "rows_per_seed": float(len(res["A"]) / len(seeds)),
                 "ba": {k: float(v.mean()) for k, v in ba.items()},
                 "ba_seed_sd": {k: float(v.std()) for k, v in ba.items()},
                 "ba_private": {k: float(rc._ba_by_seed(r, ~r["is_pub"]).mean()) for k, r in res.items()},
                 "diffs": {}}
        for x, y in (("C", "A"), ("C", "B"), ("B", "A")):  # dBA = BA(y) - BA(x)
            d = ba[y] - ba[x]
            lo, hi = rc.prompt_bootstrap_ci(res[x], res[y], a.n_boot)
            entry["diffs"][f"{y}-{x}"] = {"mean": float(d.mean()), "ci95": [float(lo), float(hi)],
                                          "p_pos": float((d > 0).mean()), "seed_se": float(d.std() / np.sqrt(len(d)))}
        out["regimes"][name] = entry
        print(name, {k: round(v, 4) for k, v in entry["ba"].items()},
              {k: round(v["mean"], 4) for k, v in entry["diffs"].items()}, flush=True)
    out["spread"] = {k: {n: out["regimes"][n]["ba"][k] - out["regimes"]["balanced"]["ba"][k]
                         for n in out["regimes"] if n != "balanced"} for k in SETTINGS}
    out["provenance"] = rc.provenance(oof, fold_sets, a.train_csv, seeds, a.n_boot)
    out["runtime_s"] = round(time.time() - t0, 1)
    if a.out:
        rc.dump_json(a.out, out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
