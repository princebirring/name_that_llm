import numpy as np
import pandas as pd
import pytest

from refit import assemble, driver, sampling
from refit.evaluate import kill_decision, feature_cols


def _pool(n_clusters=120, per=5, labels=("a", "b", "c")):
    rows = []
    for c in range(n_clusters):
        for j in range(per):
            rows.append({"id": f"{c}-{j}", "text": "t", "model": labels[c % len(labels)], "prompt_cluster": f"p{c}"})
    return pd.DataFrame(rows)


def test_sample_balanced_whole_clusters_and_balance():
    df = _pool()
    s = sampling.sample_balanced(df, 150, seed=1)
    assert len(s) == 150
    assert s["model"].value_counts().tolist() == [50, 50, 50]
    full = df.groupby("prompt_cluster").size()
    got = s.groupby("prompt_cluster").size()
    assert (got.to_numpy() == full.loc[got.index].to_numpy()).all()
    assert s["id"].is_unique


def test_sample_balanced_deterministic_and_availability_cap():
    df = _pool(n_clusters=30)  # 50 rows per label
    a, b = sampling.sample_balanced(df, 120, seed=3), sampling.sample_balanced(df, 120, seed=3)
    assert a["id"].tolist() == b["id"].tolist()
    assert len(sampling.sample_balanced(df, 1000, seed=0)) == len(df)


def test_priority_order_keeps_clusters_contiguous():
    o = sampling.priority_order(_pool(), seed=2)
    runs = (o["prompt_cluster"] != o["prompt_cluster"].shift()).sum()
    assert runs == o["prompt_cluster"].nunique()


def test_fake_logits_order_matches_mass_order():
    labels = ["glm-5.3", "glm-5.3-flash", "x"]
    z = driver.fake_logits(50, labels)
    from scipy.special import log_softmax
    zl = log_softmax(z, 1)
    mass = np.exp(zl[:, :2]).sum(1)
    assert (np.argsort(-mass, kind="stable") == np.arange(50)).all()


def test_next_frame_skips_done():
    rows = pd.DataFrame({"id": [str(i) for i in range(10)], "text": "t"})
    f = driver.next_frame(rows, {"0", "1", "5"}, n=4)
    assert f["id"].tolist() == ["2", "3", "4", "6"]


def test_queue_roundtrip_and_validation(tmp_path):
    np.savez(tmp_path / "queue_000.npz", ids=np.array(["a", "b"]), X=np.ones((2, 115)))
    np.savez(tmp_path / "queue_001.npz", ids=np.array(["c"]), X=np.zeros((1, 115)))
    ids, X = assemble.load_queues(tmp_path)
    assert ids.tolist() == ["a", "b", "c"] and X.shape == (3, 115)
    assert driver.done_ids_in(tmp_path) == {"a", "b", "c"}
    rows = pd.DataFrame({"id": ["c", "b", "a"], "model": ["m1", "m2", "m3"], "prompt_cluster": ["x", "y", "z"]})
    df = assemble.build_frame(rows, ids, X)
    assert df["y"].tolist() == ["m3", "m2", "m1"] and list(df.columns[3:5]) == ["f0", "f1"]
    np.savez(tmp_path / "queue_002.npz", ids=np.array(["a"]), X=np.ones((1, 115)))
    with pytest.raises(ValueError):
        assemble.load_queues(tmp_path)


def test_kill_rule_boundary():
    assert kill_decision(59, 100)["kill"] is True
    assert kill_decision(60, 100)["kill"] is False
    assert kill_decision(0, 10)["win_frac"] == 0


def test_compare_pipeline_runs_on_synthetic_features():
    pytest.importorskip("lightgbm")
    from refit import evaluate
    rng = np.random.default_rng(0)
    labels = ["a", "b", "c"]
    n = 360
    y = rng.integers(0, 3, n)
    X = rng.normal(size=(n, 115)); X[:, 0] += y * 2.0
    df = pd.DataFrame(X, columns=feature_cols()); df.insert(0, "y", np.array(labels)[y])
    df.insert(0, "prompt_id", [f"p{i // 3}" for i in range(n)]); df.insert(0, "id", [str(i) for i in range(n)])
    Xt = rng.normal(size=(60, 115)); yt = rng.integers(0, 3, 60); Xt[:, 0] += yt * 2.0
    from refit import head
    p = head.fit_head(Xt, yt, 3)(X)
    assert p.shape == (n, 3) and (p.argmax(1) == y).mean() > 0.6
    res = evaluate.run_compare(df, Xt, yt, labels, n_seeds=3, n_sets=2, n_boot=0, regimes=("default", "k1", "k3"))
    assert res["kill"]["draws"] == 3 and res["distribution"] == "pool" and "accept" not in res


def test_notebook_builder_covers_v1_modules(tmp_path, monkeypatch):
    import json, subprocess, sys
    from pathlib import Path
    root = Path(__file__).resolve().parent.parent
    if not (root / "kaggle_fork" / "ntl_fork_who_wrote_it.ipynb").exists():
        pytest.skip("fork notebook not present")
    subprocess.run([sys.executable, str(root / "tools" / "build_refit_notebook.py")], check=True, capture_output=True)
    nb = json.loads((root / "kaggle_refit" / "ntl_refit_features.ipynb").read_text())
    text = "\n".join("".join(c["source"]) for c in nb["cells"])
    for needle in ("FAST_COMMIT = False", "dump_wrapper", "paired_reader.py", "v1_stage.py", "driver.main("):
        assert needle in text
    assert "--max-cover" in text
    assert "bicl_worker.py" not in text   # the base readers are not run


def test_dump_wrapper_loads_object_ids_with_explicit_allow_pickle_false(tmp_path, monkeypatch):
    """Regression for PRI-13 session 1: the fork does np.load(..., allow_pickle=False)['ids'] on an
    object-dtype ids array; the wrapper must make that work and dump the matrix."""
    import sys
    from refit import dump_wrapper

    logits = tmp_path / "final_logits.npz"
    np.savez(logits, ids=np.array(["1", "2"], dtype=object), labels=np.array(["a", "b"]), z=np.zeros((2, 2)))
    stage = tmp_path / "fake_stage.py"
    stage.write_text(
        "import sys, numpy as np\n"
        "def predict_pb115(*a): raise AssertionError('should be replaced')\n"
        "def main():\n"
        "    with np.load(sys.argv[1], allow_pickle=False) as f:\n"
        "        assert f['ids'].astype(str).tolist() == ['1', '2']\n"
        "    print(predict_pb115(None, None, np.ones((2, 115)), 3).shape)\n"
    )
    dump = tmp_path / "xt.npy"
    monkeypatch.setenv("REFIT_DUMP", str(dump))
    real = np.load
    monkeypatch.setattr(sys, "argv", ["dump_wrapper.py", str(stage), str(logits)])
    try:
        dump_wrapper.main()
    finally:
        np.load = real
    assert np.load(dump).shape == (2, 115)


def test_run_queue_end_to_end_with_stage_like_fork(tmp_path):
    """run_queue -> dump_wrapper -> stage that mirrors v1_stage's final-logits check and report."""
    stage = tmp_path / "fake_stage.py"
    stage.write_text(
        "import argparse, json, numpy as np, pandas as pd\n"
        "def predict_pb115(*a): raise AssertionError\n"
        "def main():\n"
        "    ap = argparse.ArgumentParser()\n"
        "    for k in ('--test-csv','--final-logits','--report','--out','--max-cover'): ap.add_argument(k)\n"
        "    a = ap.parse_args()\n"
        "    ids = pd.read_csv(a.test_csv, dtype={'id': str}).id.tolist()\n"
        "    with np.load(a.final_logits, allow_pickle=False) as f:\n"
        "        assert f['ids'].astype(str).tolist() == ids\n"
        "    n = 2\n"
        "    predict_pb115(None, None, np.ones((n, 115)), 18)\n"
        "    json.dump({'status': 'paired_complete', 'n_selected': n}, open(a.report, 'w'))\n"
    )
    labels = [f"m{i}" for i in range(16)] + ["glm-5.3", "glm-5.3-flash"]
    frame = pd.DataFrame({"id": ["7", "8", "9"], "text": "t"})
    import os
    res = driver.run_queue(frame, labels, [str(stage)], dict(os.environ, PYTHONPATH=os.getcwd()),
                           tmp_path / "work", tmp_path, 0)
    assert res["rows"] == 2
    assert driver.done_ids_in(tmp_path) == {"7", "8"}


def test_result_json_is_strict_and_nan_becomes_null(tmp_path):
    import json
    import math
    import sys
    from pathlib import Path

    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
    from refit_evaluate import _clean

    out = json.dumps(_clean({"ci95": (float("nan"), math.inf), "a": np.float64(1.5), "v": np.arange(2)}), allow_nan=False)
    assert json.loads(out) == {"ci95": [None, None], "a": 1.5, "v": [0, 1]}
    committed = Path(__file__).resolve().parent.parent / "docs" / "refit_final_result.json"
    json.loads(committed.read_text(), parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))


# ---------------------------------------------------------------- Tier 1 gate port
def _labels18():
    return ["claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
            "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "glm-5.3",
            "glm-5.3-flash", "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
            "kimi-k3", "qwen3.8-max"]


def test_head_rule_reads_only_max_cover_of_rows_and_keeps_the_rest():
    from refit import evaluate
    labels = _labels18()
    rng = np.random.default_rng(0)
    n = 40
    lp = np.log(rng.dirichlet(np.ones(18) * 0.3, n))
    seen = {}

    def head(X):
        seen["n"] = len(X)
        p = np.full((len(X), 18), 1e-3); p[:, 9] = 0.9
        return p / p.sum(1, keepdims=True)
    cfg = {**evaluate.INTEGRATION, "max_changed": 1.0}
    yhat, info = evaluate.apply_head_rule(lp, head, np.zeros((n, 115)), labels, cfg)
    assert seen["n"] == int(0.30 * n) == info["n_sel"]
    base = np.asarray(labels)[lp.argmax(1)]
    glm_mass = np.exp(lp[:, [9, 10]]).sum(1)
    read = np.argsort(-glm_mass, kind="stable")[: info["n_sel"]]
    unread = np.setdiff1d(np.arange(n), read)
    assert (yhat[unread] == base[unread]).all()


def test_head_rule_change_cap_drops_the_stage():
    from refit import evaluate
    labels = _labels18()
    rng = np.random.default_rng(1)
    n = 40
    lp = np.log(rng.dirichlet(np.ones(18) * 0.3, n))

    def head(X):
        p = np.full((len(X), 18), 1e-6); p[:, 10] = 1.0
        return p / p.sum(1, keepdims=True)
    yhat, info = evaluate.apply_head_rule(lp, head, np.zeros((n, 115)), labels, {**evaluate.INTEGRATION, "max_changed": 0.0})
    assert (yhat == np.asarray(labels)[lp.argmax(1)]).all()   # a cap of 0 leaves every base label
    free, finfo = evaluate.apply_head_rule(lp, head, np.zeros((n, 115)), labels, {**evaluate.INTEGRATION, "max_changed": 1.0})
    assert finfo["dropped"] is None and finfo["changed"] > 0 and (free != yhat).any()  # the head does move rows
    assert info["dropped"] == "change_cap"


def test_gate_refit_head_runs_and_never_scores_pool_rows():
    pytest.importorskip("lightgbm")
    from refit import evaluate
    labels = _labels18()
    rng = np.random.default_rng(0)
    n_p, per = 40, 18
    rows = [(f"t{p}-{j}", f"p{p}", labels[j]) for p in range(n_p) for j in range(per)]
    oof = pd.DataFrame(rows, columns=["id", "prompt_id", "y"])
    yi = oof["y"].map({l: i for i, l in enumerate(labels)}).to_numpy()
    z = rng.normal(size=(len(oof), 18)); z[np.arange(len(oof)), yi] += 1.5
    for j, l in enumerate(labels):
        oof["lp_" + l] = z[:, j] - np.log(np.exp(z).sum(1))
    X = rng.normal(size=(len(oof), 115)); X[:, 0] += yi
    oof = pd.concat([oof, pd.DataFrame(X, columns=feature_cols())], axis=1)
    pool = oof.iloc[:100][["id", "prompt_id", "y", *feature_cols()]].assign(id=lambda d: "pool-" + d["id"], prompt_id=lambda d: "pool-" + d["prompt_id"])
    res = evaluate.gate_refit_head(oof, pool, labels, oof["id"], None, seeds=range(2), n_boot=0 + 5)
    assert set(res["regimes"]) == {"default", "balanced", "k1", "k3"} and res["provenance"]["n_fit_extra_rows"] == 100
    assert res["targets"] == ["glm-5.3", "glm-5.3-flash"] and "head_alone_ba_heldout_train" in res["reported_only"]
    assert res["integration_rule"]["max_cover"] == 0.30 and res["integration_rule"]["hybrid_alpha"] == 0.20
    with pytest.raises(AssertionError, match="not in train.csv"):  # a pool row in the scored stream
        evaluate.gate_refit_head(pd.concat([oof, pool.iloc[:3].assign(**{"lp_" + l: 0.0 for l in labels})], ignore_index=True),
                                 None, labels, oof["id"], None, seeds=range(1), n_boot=0 + 5)
