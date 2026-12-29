"""Bound the Kimi drop effect when no leak-free Kimi votes exist (see docs/KIMI_DROP.md).

    python scripts/kimi_drop_bounds.py --stack-oof stack_oof.npz --train-csv train.csv --out docs/kimi_drop_bounds.json

stack_oof.npz is the public final-stack OOF (dataset tbn12321/ntl-stack-oof v2, CC0): lp (2699, 18), y, folds, ids, labels.
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import kimi_drop_test as kd  # noqa: E402
import oof_store as st  # noqa: E402
import replay_cv as rc  # noqa: E402


def load(stack_oof, train_csv):
    z = np.load(stack_oof, allow_pickle=False)
    labels = z["labels"].astype(str).tolist()
    tr = pd.read_csv(train_csv, usecols=["id", "prompt_id", "model"], dtype={"id": str}).set_index("id").loc[z["ids"].astype(str)]
    lp = z["lp"].astype(np.float64)
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    df = pd.DataFrame(lp, columns=st.lp_cols(labels))
    df.insert(0, "id", z["ids"].astype(str))
    df.insert(1, "prompt_id", tr["prompt_id"].to_numpy())
    df.insert(2, "y", np.asarray(labels)[z["y"]])
    assert (df["y"].to_numpy() == tr["model"].to_numpy()).all()
    return df, labels


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stack-oof", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--boot", type=int, default=200)
    ap.add_argument("--out", default="")
    a = ap.parse_args()
    df, labels = load(a.stack_oof, a.train_csv)
    res = kd.run_bounds(df, labels, n_seeds=a.seeds, n_boot=a.boot)
    for mode, r in res.items():
        for reg, x in r.items():
            print(f"{mode:5s} {reg:8s} BA drop {x['ba_a'] if False else x['ba_b']:.4f}  vote {x['ba_a']:.4f}  dBA(drop - vote) {x['mean']:+.4f}  "
                  f"seeds drop>vote {x['p_pos']:.2f}  CI95 {x['ci95']}")
    if a.out:
        rc.dump_json(a.out, res)


if __name__ == "__main__":
    main()
