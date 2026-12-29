import json
import types

import numpy as np
import pandas as pd
import pytest

import kimi_drop_test as kd
import oof_store as st
import replay_cv as rc
from tools import fork_modules as fm  # noqa: F401  (tools/ is importable as a namespace package)

LABELS = sorted(["gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra", "gemini-3.1-pro-preview",
                 "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash", "claude-fable-5", "claude-opus-4-6",
                 "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5", "qwen3.8-max", "glm-5.3", "glm-5.3-flash",
                 "kimi-k3"])
L = len(LABELS)


def fork_kimi_plan():
    src = fm.module_source("kimi_plan.py")
    mod = types.ModuleType("fork_kimi_plan")
    exec(compile(src, "kimi_plan.py", "exec"), mod.__dict__)
    return mod


def synth(seed=0, n_prompts=70, strength=1.0):
    rng = np.random.default_rng(seed)
    rows = [{"id": f"{p}-{j}", "prompt_id": f"p{p}", "y": lab, "yi": j} for p in range(n_prompts) for j, lab in enumerate(LABELS)]
    df = pd.DataFrame(rows)
    z = rng.normal(size=(len(df), L))
    z[np.arange(len(df)), df["yi"]] += strength
    z = z - np.log(np.exp(z).sum(1, keepdims=True))
    return pd.concat([df, pd.DataFrame(z, columns=st.lp_cols(LABELS))], axis=1).drop(columns="yi")


def votes_for(df, mode, seed=1):
    """mode: 'none' (zero delta), 'good' (pushes toward the truth), 'bad' (pushes away)."""
    rng = np.random.default_rng(seed)
    n = len(df)
    yi = df["y"].map({l: i for i, l in enumerate(LABELS)}).to_numpy()
    d = np.zeros((n, L))
    if mode != "none":
        sign = 1.0 if mode == "good" else -1.0
        d[np.arange(n), yi] = sign * 3.0
    read = rng.random(n) < 0.5
    out = pd.DataFrame(d, columns=kd.kd_cols(LABELS))
    out.insert(0, "id", df["id"].to_numpy())
    out["kimi_read"], out["kimi_contrast"] = read, rng.random(n) < 0.3
    return out


def setup(tmp_path, mode, leak_free=True):
    base = synth()
    base["fold"] = rc.make_folds(base)
    st.write_member(tmp_path, "blend", base, LABELS, {"n": "blend"}, True, replay_seeds=range(3))
    v = votes_for(base, mode)
    p = tmp_path / "kimi_votes.parquet"
    v.to_parquet(p, index=False)
    p.with_suffix(".meta.json").write_text(json.dumps({"leak_free": leak_free}))
    return p


def test_vote_matches_fork_update():
    plan = fork_kimi_plan()
    rng = np.random.default_rng(3)
    n = 400
    scores = rng.normal(size=(n, L)) * 3
    probe = rng.normal(size=(n, L))
    texts = [rng.choice(["plain text", "a — b", "he said “hi”", "x — y “q”"]) for _ in range(n)]
    current = scores.argmax(1)
    locked = rng.random(n) < 0.1
    selected = np.sort(rng.choice(n, 120, replace=False))
    k = LABELS.index("kimi-k3")
    order = np.argsort(-scores, axis=1, kind="stable")
    contrast = (order[selected, 2] == k) | (rng.random(len(selected)) < 0.2)
    shift = np.zeros((len(selected), L))
    shift[contrast, k] = rng.normal(size=int(contrast.sum())) * 2
    frame = pd.DataFrame({"id": [str(i) for i in range(n)], "text": texts})
    want = plan.update(frame, LABELS, scores, current, locked, selected, probe[selected], shift, contrast)

    delta = np.zeros((n, L))
    delta[selected] = plan.PROBE_WEIGHT * probe[selected] + shift
    read = np.zeros(n, bool)
    read[selected] = True
    con = np.zeros(n, bool)
    con[selected] = contrast
    got = kd.kimi_vote(scores, delta, read, con, locked, LABELS, texts)
    assert (got == want).all()
    assert (want != current).any(), "fixture must exercise at least one flip"


def test_zero_delta_is_exactly_a_tie(tmp_path):
    p = setup(tmp_path, "none")
    oof, labels = kd.load_inputs(tmp_path, "blend", p)
    res = kd.run_drop_test(oof, labels, n_seeds=6, n_sets=3, n_boot=20)
    assert res["default"]["mean"] == 0.0 and res["k1"]["mean"] == 0.0
    assert res["drop_ok"] and res["frees_s"] == kd.KIMI_STAGE_S


def test_informative_votes_block_the_drop(tmp_path):
    p = setup(tmp_path, "good")
    oof, labels = kd.load_inputs(tmp_path, "blend", p)
    res = kd.run_drop_test(oof, labels, n_seeds=8, n_sets=3, n_boot=30)
    assert res["default"]["mean"] < -0.01 and not res["drop_ok"] and res["frees_s"] == 0.0


def test_harmful_votes_favour_the_drop(tmp_path):
    p = setup(tmp_path, "bad")
    oof, labels = kd.load_inputs(tmp_path, "blend", p)
    res = kd.run_drop_test(oof, labels, n_seeds=8, n_sets=3, n_boot=30)
    assert res["default"]["mean"] > 0.01 and res["drop_ok"]


def test_leaky_votes_refused(tmp_path):
    p = setup(tmp_path, "good", leak_free=False)
    with pytest.raises(ValueError, match="leak_free"):
        kd.load_inputs(tmp_path, "blend", p)
    kd.load_inputs(tmp_path, "blend", p, allow_leaky=True)


def test_missing_vote_rows_refused(tmp_path):
    p = setup(tmp_path, "good")
    v = pd.read_parquet(p).iloc[:-5]
    v.to_parquet(p, index=False)
    with pytest.raises(ValueError, match="no Kimi vote row"):
        kd.load_inputs(tmp_path, "blend", p)


def test_verdict_thresholds():
    ok = {"default": {"mean": -0.0005, "ci95": (-0.0015, 0.0)}, "k1": {"mean": -0.001}, "k3": {"mean": 0.0}}
    assert kd.drop_verdict(ok)[0]
    bad = {**ok, "default": {"mean": -0.0005, "ci95": (-0.003, 0.0)}}
    assert not kd.drop_verdict(bad)[0]


def test_oracle_bounds_bracket_the_drop_and_respect_the_caps():
    base = synth(n_prompts=80, strength=1.0)
    folds = rc.make_fold_sets(base, n_sets=2)
    res = kd.run_bounds(base, LABELS, n_seeds=6, n_sets=2, n_boot=0, read_frac=0.5, flip_cap=0.5)
    assert res["best"]["default"]["mean"] < 0 < res["worst"]["default"]["mean"]
    # the cap: with flip_cap=0 nothing may change, whatever the mode
    best, drop = kd.oracle_candidates(LABELS, "best", flip_cap=0.0)
    held = base.iloc[:200].reset_index(drop=True)
    assert (best(held, None) == drop(held, None)).all()
    # at most flip_cap * read_frac of the rows can change
    best, drop = kd.oracle_candidates(LABELS, "best", read_frac=0.1, flip_cap=0.25)
    changed = (best(held, None) != drop(held, None)).mean()
    assert changed <= np.floor(0.25 * np.ceil(0.1 * 200)) / 200 + 1e-9
    with pytest.raises(ValueError):
        kd.oracle_candidates(LABELS, "nope")[0](held, None)
