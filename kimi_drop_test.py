"""Kimi drop test (PRI-27): replay-CV change from removing the Kimi-K3 vote from the final blend.

In the G0 fork the Kimi stage is not a member of the base blend. It is a late vote
(`kimi_plan.update`): for the close calls it reads, the original top two classes (plus
`kimi-k3` when it is the third class and the GLM contrast cache exists) are re-scored as
`scores + delta`, with `delta = 0.08 * probe + shift`, and the argmax wins. Dropping Kimi
therefore means "keep the argmax of the pre-Kimi scores", and the replay candidate for the
full blend has to rerun that vote on every replay sample.

Inputs
    store + base member : OOF store member (PRI-10) holding the pre-Kimi scores
                          (`decision_scores` output, log-softmaxed; softmax keeps every
                          difference the vote uses).
    kimi votes parquet  : one row per id with
                              id, kd_<label> x 18   delta = 0.08*probe + shift
                              kimi_read             bool, row was in the Kimi queue
                              kimi_contrast         bool, paired GLM contrast available
                              kimi_locked           bool, optional, GLM-protected row
                              text                  optional, enables the typography filter
                          plus `<name>.meta.json` with `"leak_free": true`. The released
                          probe and contrast weights were fitted on all of train.csv, so a
                          store built from them is optimistic for the *full* blend and the
                          test refuses it unless `allow_leaky=True`.

Not replayed: the fork's cap (`changes > 25% of reads or 8% of n` aborts the stage); the
replay would need the full test size, and a cap hit means "no Kimi" anyway.

Decision rule (`drop_verdict`): dBA = BA(drop) - BA(full), paired on 100 replay seeds.
Drop if the default-regime mean >= -0.001, its prompt-bootstrap 95% CI lower bound
> -0.002, and k1 and k3 means >= -0.002 (the harness's own tolerance in `accept`).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

import oof_store as st
import replay_cv as rc

PROFILE_TOTAL_S = 20161.0
KIMI_STAGE_S = 3603.0
GLM_FIRST = "glm-"

MEAN_TOL = -0.001
CI_LO_TOL = -0.002
K_TOL = -0.002


def kd_cols(labels):
    return ["kd_" + l for l in labels]


def can_write(label, text):
    """Typography filter, verbatim from the fork's kimi_plan.can_write."""
    if " — " in text and label not in {"claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"}:
        return False
    if "—" in text and label.startswith("gemini-"):
        return False
    if label.startswith(("glm-", "claude-")) and any(c in text for c in "’‘“”"):
        return False
    return True


def kimi_vote(scores, delta, read, contrast, locked, labels, texts=None):
    """Port of `kimi_plan.update` (minus the cap and shape guards) over a whole sample.
    scores/delta: (n, 18); read/contrast/locked: bool (n,). Returns predicted label index."""
    labels = list(labels)
    k = labels.index("kimi-k3")
    glm = np.array([l.startswith(GLM_FIRST) for l in labels])
    order = np.argsort(-scores, axis=1, kind="stable")
    cur = order[:, 0].copy()
    out = cur.copy()
    for i in np.flatnonzero(read):
        a, b = order[i, :2]
        if locked[i] or glm[a]:
            continue
        options = [a, b]
        if contrast[i] and k not in options and order[i, 2] == k:
            options.append(k)
        valid = [j for j in options if j == a or (not glm[j] and (texts is None or can_write(labels[j], texts[i])))]
        out[i] = valid[int(np.argmax(scores[i, valid] + delta[i, valid]))]
    return out


def load_inputs(store, base, votes_path, allow_leaky=False):
    """oof frame (id, prompt_id, y, lp_*, kd_*, flags[, text]) and the label list."""
    df, meta = st.read_member(store, base)
    labels = meta["labels"]
    if not meta["leak_free"]:
        raise ValueError(f"base member {base} is not leak free")
    votes_path = Path(votes_path)
    vmeta_path = votes_path.with_suffix(".meta.json")
    vmeta = json.loads(vmeta_path.read_text()) if vmeta_path.exists() else {}
    if not vmeta.get("leak_free", False) and not allow_leaky:
        raise ValueError(f"{votes_path.name}: not marked leak_free in {vmeta_path.name}; the released Kimi probe was "
                         "fitted on all of train, so its train-row votes are optimistic. Pass allow_leaky only to "
                         "inspect the plumbing.")
    kv = pd.read_parquet(votes_path)
    need = ["id", "kimi_read", "kimi_contrast", *kd_cols(labels)]
    missing = [c for c in need if c not in kv.columns]
    if missing:
        raise ValueError(f"votes file misses columns {missing}")
    if not kv["id"].is_unique:
        raise ValueError("votes file has duplicate ids")
    keep = need + [c for c in ("kimi_locked", "text") if c in kv.columns]
    oof = df.merge(kv[keep], on="id", how="left", validate="one_to_one")
    if oof["kimi_read"].isna().any():
        raise ValueError(f"{int(oof['kimi_read'].isna().sum())} store rows have no Kimi vote row")
    for c in ("kimi_read", "kimi_contrast", "kimi_locked"):
        if c in oof.columns:
            oof[c] = oof[c].astype(bool)
    return oof, labels


def make_candidates(labels):
    """(full, drop): replay candidates. `full` reruns the Kimi vote on the sample."""
    labels = list(labels)
    lp, kd = st.lp_cols(labels), kd_cols(labels)
    arr = np.asarray(labels)

    def drop(sample, fit_df):
        return arr[sample[lp].to_numpy().argmax(1)]

    def full(sample, fit_df):
        locked = sample["kimi_locked"].to_numpy() if "kimi_locked" in sample else np.zeros(len(sample), bool)
        texts = sample["text"].tolist() if "text" in sample else None
        idx = kimi_vote(sample[lp].to_numpy(), sample[kd].to_numpy(), sample["kimi_read"].to_numpy(),
                        sample["kimi_contrast"].to_numpy(), locked, labels, texts)
        return arr[idx]
    return full, drop


def drop_verdict(results):
    """results: regime -> rc.compare(full, drop). Returns (drop_ok, checks)."""
    d, k1, k3 = results["default"], results["k1"], results["k3"]
    checks = {
        "default_mean_ge_-0.001": d["mean"] >= MEAN_TOL,
        "default_ci_lo_gt_-0.002": bool(d["ci95"][0] > CI_LO_TOL),
        "k1_not_worse": k1["mean"] >= K_TOL,
        "k3_not_worse": k3["mean"] >= K_TOL,
    }
    return all(checks.values()), checks


def run_drop_test(oof, labels, n_seeds=100, n_sets=10, n_boot=1000, regimes=("default", "k1", "k3")):
    full, drop = make_candidates(labels)
    folds = rc.make_fold_sets(oof, n_sets=n_sets)
    res = {r: rc.compare(full, drop, oof, folds, regime=r, seeds=range(n_seeds), n_boot=n_boot if r == "default" else 0)
           for r in regimes}
    ok, checks = drop_verdict(res)
    res["drop_ok"], res["checks"] = ok, checks
    res["n_seeds"], res["n_rows"] = n_seeds, len(oof)
    res["read_frac"] = float(oof["kimi_read"].mean())
    res["frees_s"] = KIMI_STAGE_S if ok else 0.0
    res["profile_frac"] = KIMI_STAGE_S / PROFILE_TOTAL_S
    return res


# ---------------------------------------------------------------- bounds without Kimi votes
READ_FRAC = 260 / 4000     # texts the Kimi stage reads (PRI-11 profile: 260 of 4,000 rows in 3,603 s)
FLIP_CAP = 0.25            # kimi_plan.update aborts the whole vote when it changes more than 25% of its reads


def oracle_candidates(labels, mode, read_frac=READ_FRAC, flip_cap=FLIP_CAP):
    """Replay candidates for the largest effect the Kimi vote could have, with no Kimi data.

    Rows are read in order of smallest top-2 gap (the vote only acts on close calls), at most
    `read_frac` of the sample. Among the reads at most `flip_cap` of them may change (the fork's cap).
    mode 'best'  : every allowed flip moves the row to its true label when that is the runner-up;
    mode 'worst' : every allowed flip moves a correct top-1 row to the runner-up.
    The oracle peeks at the label only to decide which allowed flip is made, never to choose the reads.
    Returns (bound, drop) where `bound` replaces the Kimi vote and `drop` keeps the top-1 class."""
    labels = list(labels)
    lp = st.lp_cols(labels)
    arr = np.asarray(labels)

    def drop(sample, fit_df):
        return arr[sample[lp].to_numpy().argmax(1)]

    def bound(sample, fit_df):
        z = sample[lp].to_numpy()
        order = np.argsort(-z, axis=1, kind="stable")
        top, second = order[:, 0], order[:, 1]
        gap = z[np.arange(len(z)), top] - z[np.arange(len(z)), second]
        n_read = int(np.ceil(read_frac * len(z)))
        reads = np.argsort(gap, kind="stable")[:n_read]
        y = sample["y"].map({l: i for i, l in enumerate(labels)}).to_numpy()
        if mode == "best":
            ok = reads[(top[reads] != y[reads]) & (second[reads] == y[reads])]
        elif mode == "worst":
            ok = reads[top[reads] == y[reads]]
        else:
            raise ValueError(mode)
        out = top.copy()
        flips = ok[: int(flip_cap * n_read)]
        out[flips] = second[flips]
        return arr[out]
    return bound, drop


def run_bounds(oof, labels, n_seeds=100, n_sets=10, n_boot=200, **kw):
    """Paired 100-seed replay of drop vs the best-case and worst-case Kimi vote. dBA = BA(drop) - BA(bound):
    negative for 'best' (most Kimi could be worth), positive for 'worst' (most it could cost)."""
    folds = rc.make_fold_sets(oof, n_sets=n_sets)
    out = {}
    for mode in ("best", "worst"):
        bound, drop = oracle_candidates(labels, mode, **kw)
        out[mode] = {r: rc.compare(bound, drop, oof, folds, regime=r, seeds=range(n_seeds),
                                   n_boot=n_boot if r == "default" else 0) for r in ("default", "k1", "k3")}
    return out
