import numpy as np
import pandas as pd
import pytest

import oof_store as st
import replay_cv as rc
import specialist as sp
from test_oof_store import LABELS, make

LAB = ["glm-5.3", "glm-5.3-flash", "claude-fable-5"] + [f"x{i:02d}" for i in range(15)]


def pool(n_big=500, n_small=40):
    rows = []
    for m in LAB:
        k = n_small if m == "claude-fable-5" else n_big
        rows += [{"id": f"{m}-{i}", "text": f"t{i}", "model": m} for i in range(k)]
    return pd.DataFrame(rows)


def test_cap_and_balance():
    ds = sp.build_triangle_dataset(pool(), cap_per_class=100, seed=1)
    assert ds["model"].value_counts().to_dict() == {"glm-5.3": 100, "glm-5.3-flash": 100, "claude-fable-5": 40}
    w = ds.groupby("label")["weight"].sum()
    assert np.allclose(w, w.iloc[0])  # equal total weight per class
    assert set(ds["model"]) == set(sp.TRIANGLE)
    assert ds.equals(sp.build_triangle_dataset(pool(), cap_per_class=100, seed=1))


def test_pair_and_overlap():
    ds = sp.build_triangle_dataset(pool(), cap_per_class=50)
    p = sp.pair_dataset(ds, "glm-5.3", "glm-5.3-flash")
    assert set(p["label"]) == {0, 1} and len(p) == 100
    with pytest.raises(AssertionError):
        sp.assert_no_overlap(ds["id"], [ds["id"].iloc[0]])


def synth(bump):
    """Pipeline confuses the 3 triangle labels (m00..m02); specialist logits carry `bump` signal."""
    rng = np.random.default_rng(0)
    df = make(seed=1, strength=3.0, n_prompts=80)
    lp = df[st.lp_cols(LABELS)].to_numpy().copy()
    yi = df["y"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    tri = yi < 3
    lp[np.arange(len(df))[tri], yi[tri]] -= 2.5  # truth drops, a sibling rises
    lp[np.arange(len(df))[tri], (yi[tri] + 1) % 3] += 2.0
    lp = lp - np.log(np.exp(lp).sum(1, keepdims=True))
    df[st.lp_cols(LABELS)] = lp
    spl = rng.normal(size=(len(df), 3))
    spl[np.arange(len(df))[tri], yi[tri]] += bump
    tri_names = LABELS[:3]
    for j, t in enumerate(tri_names):
        df[sp.SP_PREFIX + t] = spl[:, j]
    df["fold"] = rc.make_folds(df)
    return df, tri_names


def test_rerank_gains_with_signal_and_no_harm_without():
    for bump, expect_gain in ((6.0, True), (0.0, False)):
        df, tri = synth(bump)
        res = sp.evaluate_rerank(df, LABELS, st.lp_cols(LABELS), tri=tri, regimes=("default",), seeds=range(6), n_boot=0)
        if expect_gain:
            assert res["triangle_recall_delta"] > 0.1
            assert res["other_recall_delta_min"] > -0.02
        else:
            assert res["triangle_recall_delta"] > -0.03  # tuning floor: re-rank off when useless


def test_untouched_rows_when_outside_triangle():
    df, tri = synth(6.0)
    lp, s = df[st.lp_cols(LABELS)].to_numpy(), df[[sp.SP_PREFIX + t for t in tri]].to_numpy()
    base = np.asarray(LABELS)[lp.argmax(1)]
    out = sp.rerank_predict(lp, s, LABELS, tri, tau=99, w=1.0)
    first_in = np.isin(base, tri)
    assert (out[~first_in] == base[~first_in]).all()


def test_mass_preserved_in_triangle():
    df, tri = synth(6.0)
    lp, s = df[st.lp_cols(LABELS)].to_numpy(), df[[sp.SP_PREFIX + t for t in tri]].to_numpy()
    p = np.exp(lp)
    q = sp.rerank_proba(lp, s, LABELS, tri, tau=0.5, w=1.0)
    assert np.allclose(q.sum(1), 1)
    assert np.allclose(q[:, :3].sum(1), p[:, :3].sum(1))
    assert np.allclose(q[:, 3:], p[:, 3:])


def test_merge_scores_casts_ids_to_str():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
    from eval_triangle_rerank import merge_scores
    tri = sp.TRIANGLE
    df = pd.DataFrame({"id": [1, 2, 3], "y": ["a", "b", "c"]})  # int64 ids, as an OOF parquet may store them
    s = pd.DataFrame({"id": ["1", "2", "3"], **{c: [0.1, 0.2, 0.3] for c in sp.sp_cols(tri)}})  # str ids, as the kernel writes
    out = merge_scores(df, s, tri)
    assert len(out) == 3 and out[sp.sp_cols(tri)].notna().all().all()
    with pytest.raises(SystemExit):
        merge_scores(df, s.iloc[:2], tri)


def test_trainer_class_weights_zero_count_guard(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    import importlib.util
    from pathlib import Path
    monkeypatch.setenv("SMOKE", "1"); monkeypatch.setenv("GROUP", "triangle"); monkeypatch.setenv("OUT", str(tmp_path))
    spec = importlib.util.spec_from_file_location("trainer", Path(__file__).resolve().parents[1] / "kernels" / "specialist_train.py")
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    w = mod.class_weights([100, 0, 50])
    assert np.isfinite(w).all() and w[1] > 0
    assert np.allclose(mod.class_weights([30, 30, 30]), 1.0)


def test_rerank_is_judged_by_the_tier1_gate_and_guarded():
    df, tri = synth(6.0)
    lpc = st.lp_cols(LABELS)
    res = sp.evaluate_rerank(df, LABELS, lpc, tri=tri, seeds=range(6), n_boot=20, train_ids=set(df["id"]))
    assert set(res["compare"]) == {"default", "balanced", "k1", "k3"}
    assert "collateral_recall_loss_le_1pt" in res["checks"] and res["accepted"] == res["accepted_a1_a3"]
    assert res["accepted"] is True, res["checks"]          # a strong specialist clears the gate
    df0, tri0 = synth(0.0)
    res0 = sp.evaluate_rerank(df0, LABELS, lpc, tri=tri0, seeds=range(6), n_boot=20, train_ids=set(df0["id"]))
    assert res0["accepted"] is False                       # no signal: no promotion
    with pytest.raises(AssertionError, match="not in train.csv"):
        sp.evaluate_rerank(df, LABELS, lpc, tri=tri, seeds=range(1), n_boot=0, train_ids=set(df["id"].iloc[1:]))
