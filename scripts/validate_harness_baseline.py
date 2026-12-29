"""Harness validation on the PR #1 baseline (char+word TF-IDF + LR, public LB 0.321).

Builds leak-free OOF log-probs on the canonical prompt-grouped folds, replays them in
the three regimes and checks the OOF-LB gap. CPU only.
usage: python scripts/validate_harness_baseline.py /path/to/train.csv [out_dir]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, make_pipeline

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_cv as rc  # noqa: E402

PUBLIC_LB = 0.321  # PR #1 baseline, same pipeline


def pipe():
    feats = FeatureUnion([
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2, max_features=300000)),
        ("word", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=200000)),
    ])
    return make_pipeline(feats, LogisticRegression(C=10, max_iter=1000))


def main(train_path, out_dir="."):
    df = pd.read_csv(train_path)
    labels = sorted(df["model"].unique())
    df = df.rename(columns={"model": "y"})
    folds = rc.make_folds(df)
    lp = np.zeros((len(df), len(labels)))
    for f in range(5):
        tr, va = folds != f, folds == f
        m = pipe().fit(df.loc[tr, "text"], df.loc[tr, "y"])
        assert list(m.classes_) == labels
        lp[va] = m.predict_log_proba(df.loc[va, "text"])
        print("fold", f, "acc", (np.asarray(labels)[lp[va].argmax(1)] == df.loc[va, "y"]).mean(), flush=True)
    cols = [f"lp_{l}" for l in labels]
    oof = pd.concat([df[["id", "prompt_id", "y"]], pd.DataFrame(lp, columns=cols)], axis=1)
    oof.to_parquet(Path(out_dir) / "baseline_oof.parquet", index=False)
    full_ba = rc.balanced_accuracy(oof["y"], np.asarray(labels)[lp.argmax(1)])
    cand = rc.sum_logprob_candidate([cols], labels)
    fold_sets = rc.make_fold_sets(oof)
    out = {"full_group_oof_ba": full_ba, "public_lb": PUBLIC_LB}
    for regime in rc.REGIMES:
        s = rc.summarize(rc.replay(cand, oof, fold_sets, regime))
        out[regime] = {k: float(s[k]) for k in ("pooled_mean", "pooled_sd", "fold_mean", "fold_sd", "public_mean", "private_mean")}
        gap, ok = rc.oof_lb_gap(s["pooled_mean"], PUBLIC_LB)
        out[regime].update(gap_vs_lb=gap, gap_in_0_01_0_04=ok)
    gap, ok = rc.oof_lb_gap(full_ba, PUBLIC_LB)
    out["full_group_gap"] = {"gap": gap, "in_range": ok}
    rc.dump_json(Path(out_dir) / "baseline_validation.json", out)
    print(pd.json_normalize(out).T.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:3])
