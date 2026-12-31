"""Offline step of PRI-13: refit the PB115 head on pool features. CPU only.

    python scripts/refit_evaluate.py --features DIR_WITH_queue_npz --rows rows_meta.csv \\
        --pb115-dir <ntl-prefixb-full-115> --train-csv train.csv --out result.json [--seeds 100] \\
        [--store STORE --base proxy_stack --gate-out gate.json]

rows_meta.csv (id, model, prompt_cluster, part) is written by the Kaggle notebook (part = pool | panel).

Two kinds of output:
  * `replay` and `panel`: DIAGNOSTIC, pool distribution, head alone. They do not decide promotion
    (the public test follows the train distribution). The old 60%-wins rule is kept only to
    reproduce the recorded PRI-13 numbers.
  * with --store: the Tier 1 gate (docs/REPLAY_CV.md). The head goes through the fork's integration rule
    (max-cover 0.30, hybrid_alpha 0.20, temperature, 25% change cap) on the base member's log-probs
    and is scored on held-out competition train rows only; pool rows are fit_df only. Exit code 1 on FAIL.
"""
import argparse
import json
import math
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from refit import assemble, evaluate, head  # noqa: E402


def _clean(o):
    """Strict-JSON copy of o: numpy values to Python, NaN/inf (e.g. CIs not computed) to null."""
    if hasattr(o, "tolist"):
        o = o.tolist()
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, float) and not math.isfinite(o):
        return None
    return o


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--rows", required=True)
    ap.add_argument("--pb115-dir", required=True)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seeds", type=int, default=100)
    ap.add_argument("--store")
    ap.add_argument("--base", default="proxy_stack")
    ap.add_argument("--gate-out")
    ap.add_argument("--gate-seeds", type=int, default=30)
    ap.add_argument("--gate-sets", type=int, default=1, help="number of fold sets in the gate (1 = released-stack folds)")
    ap.add_argument("--no-pool", action="store_true", help="gate the shipped head (train rows only) instead of the refit head, as a reference")
    ap.add_argument("--gate-only", action="store_true", help="skip the pool-distribution diagnostics")
    a = ap.parse_args()
    labels = sorted(pd.read_csv(a.train_csv, usecols=["model"]).model.unique())
    X_tr, y_tr, _ = head.load_train_pb115(a.pb115_dir, a.train_csv, labels)
    meta = pd.read_csv(a.rows, dtype={"id": str})
    ids, X = assemble.load_queues(a.features)
    frame = assemble.build_frame(meta, ids, X)
    part = meta.set_index("id").loc[ids, "part"].to_numpy()
    pool, panel = frame[part == "pool"].reset_index(drop=True), frame[part == "panel"].reset_index(drop=True)
    res = {"n_pool": len(pool), "n_panel": len(panel), "limitation": "head alone, not the full fork blend",
           "diagnostic": evaluate.DIAGNOSTIC_NOTE}
    if not a.gate_only:
        res["replay"] = evaluate.run_compare(pool, X_tr, y_tr, labels, n_seeds=a.seeds)
        if len(panel):
            res["panel"] = evaluate.panel_eval(panel, pool, X_tr, y_tr, labels)
        Path(a.out).write_text(json.dumps(_clean(res), indent=2, allow_nan=False) + "\n")
        print("diagnostic (pool distribution):", json.dumps(res["replay"]["kill"]))
    if a.store:
        import oof_store as st
        import replay_cv as rc
        base, bmeta = st.read_member(a.store, a.base)
        assert bmeta["labels"] == labels, "base member labels differ from train.csv"
        base = base.assign(id=base["id"].astype(str))
        feats = pd.DataFrame(X_tr, columns=evaluate.feature_cols()).assign(id=pd.read_csv(a.train_csv, usecols=["id"], dtype={"id": str})["id"].values)
        oof = base.merge(feats, on="id", how="left")
        assert oof[evaluate.feature_cols()].notna().all().all(), "train features do not cover the base rows"
        train_ids = feats["id"]
        g = evaluate.gate_refit_head(oof, pool, labels, train_ids, a.train_csv, seeds=range(a.gate_seeds), n_sets=a.gate_sets,
                                    use_pool=not a.no_pool)
        g["candidate"] = ("pb115_shipped_head" if a.no_pool else "pb115_refit_head") + "_through_integration_rule"
        g["base"] = a.base
        for r, d in g["regimes"].items():
            print(f"{r:9s} dBA {d['mean']:+.4f}  p_pos {d['p_pos']:.2f}  ci95 {d['ci95']}")
        print("GATE", "PASS" if g["accepted"] else "FAIL", g["checks"])
        Path(a.gate_out or "refit_gate.json").write_text(json.dumps(_clean(g), indent=2, allow_nan=False) + "\n")
        return 0 if g["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main() or 0)
