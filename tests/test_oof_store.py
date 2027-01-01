import json

import numpy as np
import pandas as pd
import pytest

import oof_store as st
import replay_cv as rc

L = 18
LABELS = [f"m{i:02d}" for i in range(L)]


def make(seed=0, strength=1.0, n_prompts=60):
    rng = np.random.default_rng(seed)
    rows = [{"id": f"{p}-{j}", "prompt_id": f"p{p}", "y": lab, "yi": j} for p in range(n_prompts) for j, lab in enumerate(LABELS)]
    df = pd.DataFrame(rows)
    z = rng.normal(size=(len(df), L))
    z[np.arange(len(df)), df["yi"]] += strength
    z = z - np.log(np.exp(z).sum(1, keepdims=True))
    df = pd.concat([df, pd.DataFrame(z, columns=st.lp_cols(LABELS))], axis=1)
    return df.drop(columns="yi")


@pytest.fixture(scope="module")
def base():
    df = make()
    df["fold"] = rc.make_folds(df)
    return df


def member(base, seed, strength):
    d = make(seed, strength)
    d["fold"] = base["fold"].values
    return d


def write(store, name, df, leak_free=True, **kw):
    return st.write_member(store, name, df, LABELS, {"name": name}, leak_free, replay_seeds=range(4), **kw)


def test_write_read_roundtrip_and_meta(tmp_path, base):
    meta = write(tmp_path, "a", member(base, 1, 1.5))
    df, m2 = st.read_member(tmp_path, "a")
    assert list(df.columns)[:4] == ["id", "prompt_id", "fold", "y"]
    assert list(df.columns)[4:] == st.lp_cols(LABELS)
    assert m2["config_hash"] == st.config_hash({"name": "a"}) == meta["config_hash"]
    assert set(m2["replay_ba"]) == {"default", "balanced", "k1", "k3"}
    assert m2["grouped_ba"] > 0.3 and len(m2["confusion"]) == L and len(m2["per_class_recall"]) == L
    assert m2["leak_free"] is True
    json.loads((tmp_path / "a.meta.json").read_text())


def test_rejects_leaky_folds(tmp_path, base):
    d = member(base, 1, 1.0)
    d["fold"] = np.random.default_rng(0).integers(0, 5, len(d))
    with pytest.raises(AssertionError):
        write(tmp_path, "bad", d)


@pytest.mark.parametrize("break_it", ["cols", "dup", "norm", "label"])
def test_rejects_malformed(tmp_path, base, break_it):
    d = member(base, 1, 1.0)
    if break_it == "cols":
        d = d.drop(columns=[st.lp_cols(LABELS)[0]])
    elif break_it == "dup":
        d.loc[1, "id"] = d.loc[0, "id"]
    elif break_it == "norm":
        d[st.lp_cols(LABELS)[0]] += 1.0
    else:
        d.loc[0, "y"] = "zzz"
    with pytest.raises(ValueError):
        write(tmp_path, "bad", d)


def test_leaderboard_excludes_leaky_and_ranks(tmp_path, base):
    write(tmp_path, "weak", member(base, 1, 0.5))
    write(tmp_path, "strong", member(base, 2, 2.0))
    write(tmp_path, "public_adapter", member(base, 3, 3.0), leak_free=False)
    lb = st.leaderboard(tmp_path)
    assert list(lb["member"]) == ["strong", "weak"]
    assert {"grouped_ba", "replay_default", "replay_k1", "replay_k3"} <= set(lb.columns)
    assert "public_adapter" in set(st.leaderboard(tmp_path, include_leaky=True)["member"])


def test_load_members_refuses_leaky_and_misaligned(tmp_path, base):
    write(tmp_path, "a", member(base, 1, 1.0))
    write(tmp_path, "leaky", member(base, 2, 1.0), leak_free=False)
    with pytest.raises(ValueError, match="not leak free"):
        st.load_members(tmp_path, ["a", "leaky"])
    other = base.copy()
    other["fold"] = (base["fold"] + 1) % 5  # still prompt-disjoint, different folds
    d = make(5, 1.0)
    d["fold"] = other["fold"].values
    write(tmp_path, "b", d)
    with pytest.raises(ValueError, match="folds differ"):
        st.load_members(tmp_path, ["a", "b"])


def test_error_overlap(tmp_path, base):
    write(tmp_path, "a", member(base, 1, 1.0))
    write(tmp_path, "b", member(base, 2, 1.0))
    ov = st.error_overlap(tmp_path)
    assert ov["jaccard"].loc["a", "a"] == pytest.approx(1.0)
    assert 0 < ov["jaccard"].loc["a", "b"] < 1
    assert ov["both_wrong"].loc["a", "b"] == pytest.approx(ov["both_wrong"].loc["b", "a"])
