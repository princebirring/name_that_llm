"""Diagnostic only (not the Tier 1 gate): the peer adjustment on the full proxy_stack OOF with true prompt ids as groups.

The per-fold replay samples hold ~60 replies, below the module's own evidence threshold (its reliability is 0, so it
changes nothing). This runs it once over all 2,699 train rows (about 18 replies per prompt), as the peer's replay did.
No Writer term, no switch penalty: proxy_stack has none. Prompt bootstrap over the 150 prompts.

    python kaggle_796_rerank/diag_full_oof.py TRAIN_CSV STORE OUT.json
"""
import json, sys, types
from pathlib import Path
import numpy as np, pandas as pd

here = Path(__file__).resolve().parent
sys.path.insert(0, str(here.parent))
import oof_store as st  # noqa: E402
import replay_cv as rc  # noqa: E402

def module(name):
    for c in json.load(open(here / "0-796-rerank-peer.ipynb"))["cells"]:
        s = "".join(c["source"])
        if s.startswith(f"%%writefile {name}.py"):
            m = types.ModuleType(name); exec(s.split("\n", 1)[1], m.__dict__); sys.modules[name] = m; return m

module("rival66"); grp = module("group66")
train_csv, store, out = sys.argv[1:4]
df, meta = st.read_member(store, "proxy_stack"); labels = np.asarray(meta["labels"]); L = st.lp_cols(meta["labels"])
assert set(df["id"].astype(str)) <= set(pd.read_csv(train_csv, usecols=["id"], dtype={"id": str})["id"])
z = df[L].to_numpy(float); z = z - z.max(1, keepdims=True); z = z - np.log(np.exp(z).sum(1, keepdims=True))
g = df["prompt_id"].to_numpy(); y = pd.Index(labels).get_indexer(df["y"])
res = {}
for mode in ("all", "uncertain"):
    read = np.ones(len(z), bool) if mode == "all" else np.exp(z.max(1)) < 0.97
    adj, rel, info = grp.rethink(z, g, read)
    a, b = z.argmax(1), adj.argmax(1)
    ba = lambda p, idx=slice(None): rc.balanced_accuracy(y[idx], p[idx])
    prompts = np.unique(g); rng = np.random.default_rng(0); by = {p: np.flatnonzero(g == p) for p in prompts}
    d = []
    for _ in range(1000):
        idx = np.concatenate([by[p] for p in rng.choice(prompts, len(prompts))]); d.append(ba(b, idx) - ba(a, idx))
    res[mode] = dict(reliability=rel, info=dict(zip(("pairs", "same", "chance", "seen"), info)), changed=int((a != b).sum()),
                     fixed=int(((a != y) & (b == y)).sum()), broken=int(((a == y) & (b != y)).sum()),
                     ba_base=float(ba(a)), ba_peer=float(ba(b)), dBA=float(ba(b) - ba(a)), ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    print(mode, json.dumps(res[mode]))
json.dump(res, open(out, "w"), indent=1)
