"""Harness validation on a released public pipeline's OOF (tbn12321/ntl-stack-oof v2, CC0).

README of that dataset: OOF BA 0.797 on the 5-fold prompt-grouped OOF, public LB 0.758.
We replay its OOF through the harness and check the OOF-LB gap is in 0.01-0.04.
CPU only. usage: python scripts/validate_harness_public_stack.py train.csv stack_oof.npz [out.json]
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import replay_cv as rc  # noqa: E402

PUBLIC_LB = 0.758


def main(train_path, npz_path, out="public_stack_validation.json"):
    tr = pd.read_csv(train_path)
    z = np.load(npz_path, allow_pickle=False)
    labels = [str(x) for x in z["labels"]]
    assert labels == sorted(tr["model"].unique())
    ids = [str(i) for i in z["ids"]]
    tr = tr.set_index("id").loc[ids].reset_index()
    lp = z["lp"].astype(np.float32)
    assert (np.asarray(labels)[z["y"]] == tr["model"].values).all()
    cols = [f"lp_{l}" for l in labels]
    oof = pd.concat([tr[["id", "prompt_id"]].assign(y=tr["model"].values), pd.DataFrame(lp, columns=cols)], axis=1)
    rc.assert_prompt_disjoint(oof["prompt_id"], z["folds"])  # the released folds themselves
    folds = rc.make_fold_sets(oof)
    full = rc.balanced_accuracy(oof["y"], np.asarray(labels)[lp.argmax(1)])
    cand = rc.sum_logprob_candidate([cols], labels)
    res = {"public_lb": PUBLIC_LB, "full_group_oof_ba": full, "full_group_gap": rc.oof_lb_gap(full, PUBLIC_LB)}
    for regime in rc.REGIMES:
        s = rc.summarize(rc.replay(cand, oof, folds, regime))
        res[regime] = {"pooled_mean": s["pooled_mean"], "pooled_sd": s["pooled_sd"], "fold_mean": s["fold_mean"],
                       "fold_sd": s["fold_sd"], "gap": rc.oof_lb_gap(s["pooled_mean"], PUBLIC_LB)}
    rc.dump_json(out, res)
    print(pd.json_normalize(res).T.to_string())


if __name__ == "__main__":
    main(*sys.argv[1:4])
