"""Score the triangle top-2 re-rank on an OOF store member (PRI-16).

Usage: python scripts/eval_triangle_rerank.py STORE MEMBER SPECIALIST_SCORES.parquet [OUT.json] [glm_triangle|claude_5way]
SPECIALIST_SCORES: parquet with id + sp_<triangle label> logits for competition train rows,
produced by the TPU kernel (kernels/triangle_specialist). Kill rule: stop if the triangle recall
gain is under +2 pts or the stack gain is under +0.003.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import pandas as pd

import oof_store as st
import replay_cv as rc
import specialist as sp
from step0_group_confusion import GROUPS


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


def main(store, member, scores, out=None, group="glm_triangle"):
    tri = GROUPS[group]
    df, meta = st.read_member(store, member)
    labels = meta["labels"]
    s = pd.read_parquet(scores)
    df = merge_scores(df, s, tri)
    res = sp.evaluate_rerank(df, labels, st.lp_cols(labels), tri=tri, n_boot=1000)
    d = res["compare"]["default"]
    print(f"default dBA {d['mean']:+.4f} p_pos {d['p_pos']:.2f} ci95 {d['ci95']}")
    print(f"triangle recall delta {res['triangle_recall_delta']:+.4f}, other mean {res['other_recall_delta_mean']:+.4f}, other min {res['other_recall_delta_min']:+.4f}")
    print("A1+A3 accepted:", res["accepted_a1_a3"], res["checks"])
    print("A2 (dBA >= +0.003 and within-group BA >= +2 pts):", res["a2_pass"], "| A4 (other recall drop <= 1 pt):", res["a4_pass"])
    print("KILL (A2 failed)" if not res["a2_pass"] else "A2 passed")
    if out:
        rc.dump_json(out, res)


if __name__ == "__main__":
    main(*sys.argv[1:6])
