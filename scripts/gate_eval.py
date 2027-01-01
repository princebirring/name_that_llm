"""Generic Tier 1 gate: score a candidate against a base on competition train rows (docs/REPLAY_CV.md).

    python scripts/gate_eval.py --train-csv train.csv --store STORE --base proxy_stack \
        --candidate member:NAME | py:path/to/candidate.py | triangle:SPECIALIST_SCORES.parquet \
        [--targets labelA,labelB | all | none] [--seeds 30] [--folds store|canonical] [--out result.json]
(use `--folds store` to reproduce the recorded trust-check numbers; the default `canonical` gives slightly different ones)

Candidates (always taken through the decision, never head-alone):
  member:NAME   another leak-free OOF store member, scored by argmax of its log-probs against the base.
                Targets default to `all` (a whole-pipeline swap has no non-target labels).
  triangle:F    the GLM-triangle top-2 re-rank (specialist.rerank_candidate) on the base's log-probs;
                F holds id + sp_<label> logits for train rows. Targets default to the triangle.
  py:FILE       FILE defines build(oof, labels, lp_cols, fold_sets) -> dict with `candidate`
                (fn(sample, fit_df) -> labels, built on the base's 18-class log-probs and carrying the
                integration rule the change will use in the submission), optional `base` (default argmax),
                `targets` (labels the change may touch), `fit_extra` (pool/panel rows: fit_df only, never
                scored) and `reported_only` (e.g. head-alone BA; never decides).

Scored rows are train.csv rows only; the run raises if any is not. Seeds: 30 to screen, 100 for the
final pick. Folds: `canonical` = make_fold_sets(n_sets=10) (set 0 is the released-stack fold,
make_folds(seed=42)); `store` = the member's own fold column only.
The result JSON records seeds, fold hash, train.csv hash and commit.
"""
import argparse
import importlib.util
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import oof_store as st  # noqa: E402
import replay_cv as rc  # noqa: E402
import specialist as sp  # noqa: E402
from step0_group_confusion import GROUPS  # noqa: E402


def load_hook(path):
    spec = importlib.util.spec_from_file_location("gate_candidate_hook", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.build


def build_spec(kind, arg, store, base_member, targets_arg, folds):
    """Returns (oof, labels, fold_sets, spec) where spec has base, candidate, targets, fit_extra, reported_only."""
    base_df, meta = st.read_member(store, base_member)
    if not meta["leak_free"]:
        raise SystemExit(f"base member {base_member} is not leak free")
    labels = meta["labels"]
    lpc = st.lp_cols(labels)
    oof = base_df.copy()
    oof["id"] = oof["id"].astype(str)
    if kind == "member":
        frames, _ = st.load_members(store, [base_member, arg])
        other = frames[arg].reset_index()
        other["id"] = other["id"].astype(str)
        oof = oof.merge(other[["id", *lpc]].rename(columns={c: "cand_" + c for c in lpc}), on="id", how="left")
        cand_cols = ["cand_" + c for c in lpc]
        spec = {"candidate": rc.sum_logprob_candidate([cand_cols], labels), "targets": list(labels)}
    elif kind == "triangle":
        from eval_triangle_rerank import merge_scores
        tri = GROUPS["glm_triangle"]
        oof = merge_scores(oof, pd.read_parquet(arg), tri)
        spec = {"candidate": sp.rerank_candidate(labels, lpc, tri), "targets": list(tri)}
    elif kind == "py":
        spec = {"hook": load_hook(arg)}
    else:
        raise SystemExit(f"unknown candidate kind {kind!r}")
    fold_sets = [oof["fold"].to_numpy()] if folds == "store" else rc.make_fold_sets(oof, n_sets=10)
    if kind == "py":
        spec = {**spec["hook"](oof, labels, lpc, fold_sets)}
        if "candidate" not in spec:
            raise SystemExit("build() must return a dict with a 'candidate'")
        spec.setdefault("targets", [])
    spec.setdefault("base", sp.baseline_candidate(labels, lpc))
    if targets_arg:
        spec["targets"] = list(labels) if targets_arg == "all" else ([] if targets_arg == "none" else targets_arg.split(","))
    unknown = set(spec["targets"]) - set(labels)
    if unknown:
        raise SystemExit(f"unknown target labels {sorted(unknown)}")
    return oof, labels, fold_sets, spec


def run(train_csv, store, base, candidate, targets=None, seeds=30, folds="canonical", n_boot=1000, out=None):
    kind, _, arg = candidate.partition(":")
    train_ids = pd.read_csv(train_csv, usecols=["id"], dtype={"id": str})["id"]
    oof, labels, fold_sets, spec = build_spec(kind, arg, store, base, targets, folds)
    res = rc.gate(spec["base"], spec["candidate"], oof, fold_sets, spec["targets"], train_ids, train_csv=train_csv,
                  seeds=range(seeds), n_boot=n_boot, fit_extra=spec.get("fit_extra"), extra=spec.get("reported_only"))
    res["base"], res["candidate"] = base, candidate
    for r, d in res["regimes"].items():
        ci = d["ci95"]
        print(f"{r:9s} dBA {d['mean']:+.4f}  p_pos {d['p_pos']:.2f}" + (f"  ci95 ({ci[0]:+.4f}, {ci[1]:+.4f})" if np.isfinite(ci[0]) else ""))
    worst = min((v for c, v in res["regimes"]["default"]["recall_delta"].items() if c not in set(res["targets"])), default=0.0)
    print(f"worst non-target recall delta {worst:+.4f}")
    print("GATE", "PASS" if res["accepted"] else "FAIL", res["checks"])
    if out:
        rc.dump_json(out, res)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train-csv", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--base", default="proxy_stack")
    ap.add_argument("--candidate", required=True)
    ap.add_argument("--targets", default=None)
    ap.add_argument("--seeds", type=int, default=30)
    ap.add_argument("--folds", choices=("canonical", "store"), default="canonical")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    res = run(a.train_csv, a.store, a.base, a.candidate, a.targets, a.seeds, a.folds, a.n_boot, a.out)
    return 0 if res["accepted"] else 1


if __name__ == "__main__":
    sys.exit(main())
