"""PRI-16 step 0: load tbn12321/ntl-stack-oof into the OOF store as `proxy_stack` and report,
per sibling group, the BA points lost to within-group confusion.

points(group) = sum over group labels c of (within-group error share of class c) / 18,
i.e. the BA that would be recovered if every within-group mistake became correct.
usage: python scripts/step0_group_confusion.py train.csv stack_oof.npz STORE [OUT.json]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

import oof_store as st
import replay_cv as rc

GROUPS = {
    "glm_triangle": ["glm-5.3", "glm-5.3-flash", "claude-fable-5"],
    "claude_5way": ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5"],
    "gpt_5way_kimi": ["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "kimi-k3"],
    "gemini_flash": ["gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash"],
}


def group_points(cm, labels, group):
    idx = [labels.index(g) for g in group]
    n = cm.sum(1)
    within = sum((cm[i, idx].sum() - cm[i, i]) / n[i] for i in idx)
    total_err = sum((n[i] - cm[i, i]) / n[i] for i in idx)
    return within / len(labels), total_err / len(labels)


def load_proxy(train_csv, npz, store):
    tr = pd.read_csv(train_csv)
    z = np.load(npz, allow_pickle=False)
    labels = [str(x) for x in z["labels"]]
    assert labels == sorted(tr["model"].unique())
    tr = tr.set_index("id").loc[[str(i) for i in z["ids"]]].reset_index()
    lp = z["lp"].astype(np.float64)
    lp = lp - np.logaddexp.reduce(lp, axis=1, keepdims=True)  # undo float16 rounding drift
    df = pd.concat([tr[["id", "prompt_id"]].assign(y=tr["model"].values), pd.DataFrame(lp, columns=st.lp_cols(labels))], axis=1)
    df["fold"] = rc.make_folds(df)  # canonical harness folds (seed 42)
    meta = st.write_member(store, "proxy_stack", df, labels, {"source": "tbn12321/ntl-stack-oof v2 (CC0)", "norm": "logsumexp"},
                           leak_free=True, notes="Public stack OOF, released folds differ from harness folds; OOF values are out-of-fold either way.")
    return labels, meta


def main(train_csv, npz, store, out=None):
    labels, meta = load_proxy(train_csv, npz, store)
    cm = np.array(meta["confusion"])
    print(f"proxy_stack grouped BA {meta['grouped_ba']:.4f}, replay default {meta['replay_ba']['default']['pooled_mean']:.4f}")
    rows = {}
    for g, members in GROUPS.items():
        w, t = group_points(cm, labels, members)
        sub = [labels.index(m) for m in members]
        rows[g] = {"labels": members, "ba_points_within_group": 100 * w, "ba_points_all_errors": 100 * t,
                   "within_share_of_errors": w / t if t else 0,
                   "confusion": pd.DataFrame(cm[np.ix_(sub, sub)], index=members, columns=members).to_dict()}
        print(f"{g:15s} within-group loss {100 * w:5.2f} BA pts  (all errors of these labels {100 * t:5.2f})")
    for g in ("glm_triangle", "claude_5way"):
        print(f"\n{g} confusion (rows true, cols predicted, group columns only)")
        print(pd.DataFrame(rows[g]["confusion"]).T.to_string())
    pc = meta["per_class_recall"]
    print("\nper-class recall:", {k: round(v, 3) for k, v in pc.items()})
    if out:
        rc.dump_json(out, {"grouped_ba": meta["grouped_ba"], "replay": meta["replay_ba"], "groups": rows, "per_class_recall": pc})


if __name__ == "__main__":
    main(*sys.argv[1:5])
