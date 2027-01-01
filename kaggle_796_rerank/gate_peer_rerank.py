"""Tier 1 gate candidate: the peer adjustment of kaggle_796_rerank on proxy_stack (docs/REPLAY_CV.md).

    python scripts/gate_eval.py --train-csv train.csv --store STORE --base proxy_stack \
        --candidate py:kaggle_796_rerank/gate_peer_rerank.py --folds store --seeds 30 --targets all

What is measured: `group66.rethink`, the peer adjustment, run on the base's 18 log-probs with the replay sample's own prompt
ids as the groups. The module code is read from the notebook cells (`%%writefile rival66.py` / `group66.py`), so the file
scored is the file that ships.

What is NOT measured (proxy_stack has no such columns): the Writer's six-author log-likelihoods, the switch penalty
0.65 (PARAM66 c) and the Writer reading rule (complete six-author reads only). The Writer term and the penalty are absent here.
PEER_RERANK_MODE=all (default) adjusts every reply, as the peer's own CPU audit does; PEER_RERANK_MODE=uncertain adjusts only
replies whose top probability is below 0.97 (the replies the Writer would read in the pipeline) but still lets every reply
send evidence.
"""
import json
import os
import types
from pathlib import Path

import numpy as np

NB = Path(__file__).resolve().parent / "0-796-rerank-peer.ipynb"


def _module(name):
    for c in json.load(open(NB))["cells"]:
        s = "".join(c["source"])
        if s.startswith(f"%%writefile {name}.py"):
            mod = types.ModuleType(name)
            exec(compile(s.split("\n", 1)[1], name, "exec"), mod.__dict__)
            return mod
    raise SystemExit(f"{name}.py cell not found in {NB}")


def build(oof, labels, lp_cols, fold_sets):
    import sys
    riv = _module("rival66")
    sys.modules["rival66"] = riv
    grp = _module("group66")
    labels = np.asarray(labels)
    mode = os.environ.get("PEER_RERANK_MODE", "all")
    assert mode in ("all", "uncertain")

    def cand(sample, fit_df):
        z = sample[lp_cols].to_numpy(dtype=float)
        z = z - np.log(np.exp(z - z.max(1, keepdims=True)).sum(1, keepdims=True)) - z.max(1, keepdims=True)
        g = sample["prompt_id"].to_numpy()
        read = np.ones(len(z), bool) if mode == "all" else np.exp(z.max(1)) < 0.97
        out, _, _ = grp.rethink(z, g, read)          # strength 1.10, sharp 1.55, soft 0.955 as PARAM66
        return labels[out.argmax(1)]

    return {"candidate": cand, "targets": [], "reported_only": {"mode": mode, "writer_term": "absent (not in proxy store)"}}
