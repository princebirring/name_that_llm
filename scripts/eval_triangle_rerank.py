"""Score the triangle top-2 re-rank on an OOF store member through the Tier 1 gate (PRI-16).

Usage: python scripts/eval_triangle_rerank.py STORE MEMBER SPECIALIST_SCORES.parquet [OUT.json] [glm_triangle|claude_5way] [TRAIN_CSV]
SPECIALIST_SCORES: parquet with id + sp_<triangle label> logits for competition train rows,
produced by the TPU kernel (kernels/triangle_specialist). The verdict is replay_cv.accept (docs/REPLAY_CV.md):
default dBA >= +0.005 with prompt-bootstrap CI lower > 0 and positive in >= 80% of seeds, balanced >= +0.003,
k1 and k3 >= -0.002, no label outside the group losing more than 1 pt of recall. With TRAIN_CSV the guard
that every scored row is a train.csv row is on and the result JSON records the train.csv hash.
Folds are the store member's own fold column (the released stack folds). For the generic entry point
(any candidate, canonical folds) use scripts/gate_eval.py.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

import oof_store as st
import replay_cv as rc
import specialist as sp
from step0_group_confusion import GROUPS

SEEDS = range(30)
N_BOOT = 1000


def merge_scores(df, s, tri):
    """Attach specialist scores to the OOF frame. ids are cast to str on both sides: the score file
    stores str ids, while an OOF parquet may hold int64 ids, which would raise a pandas merge error."""
    cols = sp.sp_cols(tri)
    df = df.assign(id=df["id"].astype(str))
    s = s[["id", *cols]].assign(id=lambda x: x["id"].astype(str))
    out = df.merge(s, on="id", how="left")
    if out[cols].isna().any().any():
        raise SystemExit("specialist scores do not cover all OOF ids")
    return out


def main(store, member, scores, out=None, group="glm_triangle", train_csv=None):
    tri = GROUPS[group]
    df, meta = st.read_member(store, member)
    labels = meta["labels"]
    s = pd.read_parquet(scores)
    df = merge_scores(df, s, tri)
    train_ids = pd.read_csv(train_csv, usecols=["id"], dtype={"id": str})["id"] if train_csv else None
    fold_sets = [df["fold"].to_numpy()]
    res = sp.evaluate_rerank(df, labels, st.lp_cols(labels), tri=tri, seeds=SEEDS, n_boot=N_BOOT,
                             train_ids=train_ids, fold_sets=fold_sets)
    res["provenance"] = rc.provenance(df, fold_sets, train_csv, SEEDS, N_BOOT)
    res["tier"] = 1
    for r, d in res["compare"].items():
        print(f"{r:9s} dBA {d['mean']:+.4f} p_pos {d['p_pos']:.2f} ci95 ({d['ci95'][0]:+.4f}, {d['ci95'][1]:+.4f})")
    print(f"triangle recall delta {res['triangle_recall_delta']:+.4f}, other mean {res['other_recall_delta_mean']:+.4f}, other min {res['other_recall_delta_min']:+.4f}")
    print("GATE", "PASS" if res["accepted"] else "FAIL", res["checks"])
    if out:
        rc.dump_json(out, res)


if __name__ == "__main__":
    main(*sys.argv[1:7])
