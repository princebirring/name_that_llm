import numpy as np
import pandas as pd
import pytest

import replay_cv as rc

L = 18
LABELS = [f"m{i:02d}" for i in range(L)]


def synth(n_prompts=150, per=18, seed=0, strengths=(1.0, 1.0)):
    """18 passages per prompt, one per label. Two members with independent noise."""
    rng = np.random.default_rng(seed)
    rows = []
    for p in range(n_prompts):
        for j, lab in enumerate(LABELS):
            rows.append({"id": f"{p}-{j}", "prompt_id": f"p{p}", "y": lab, "yi": j})
    df = pd.DataFrame(rows)
    for m, s in enumerate(strengths):
        z = rng.normal(size=(len(df), L))
        z[np.arange(len(df)), df["yi"]] += s
        z = z - np.log(np.exp(z).sum(1, keepdims=True))
        for j in range(L):
            df[f"m{m}_{j}"] = z[:, j]
    return df


def cols(m):
    return [f"m{m}_{j}" for j in range(L)]


@pytest.fixture(scope="module")
def oof():
    return synth()


@pytest.fixture(scope="module")
def fold_sets(oof):
    return rc.make_fold_sets(oof, n_sets=3)


def test_folds_prompt_disjoint_and_stratified(oof, fold_sets):
    for folds in fold_sets:
        rc.assert_prompt_disjoint(oof["prompt_id"], folds)
        assert set(folds) == set(range(5))
        counts = pd.crosstab(folds, oof["y"])
        assert counts.min().min() > 0


def test_assert_catches_random_kfold_leak(oof):
    folds = np.random.default_rng(0).integers(0, 5, len(oof))
    with pytest.raises(AssertionError):
        rc.assert_prompt_disjoint(oof["prompt_id"], folds)


def test_fold_file_roundtrip(oof, fold_sets, tmp_path):
    f = tmp_path / "folds.csv"
    rc.save_fold_file(oof, fold_sets[0], f)
    assert (rc.load_fold_file(oof, f) == fold_sets[0]).all()


def test_balanced_accuracy_ignores_absent_classes():
    assert rc.balanced_accuracy(["a", "a", "b"], ["a", "b", "b"]) == pytest.approx(0.75)
    assert rc.balanced_accuracy(["a"], ["a"]) == 1.0


@pytest.mark.parametrize("regime,lo,hi", [("k1", 1.0, 1.0), ("default", 1.9, 2.1), ("k3", 2.8, 3.2)])
def test_sample_sizes_follow_regime(oof, fold_sets, regime, lo, hi):
    ks = []
    for _, f, fit_df, sample, _ in rc.iter_replay_samples(oof, fold_sets, regime, seeds=range(3)):
        assert not set(fit_df["prompt_id"]) & set(sample["prompt_id"])  # prompt-disjoint
        ks.extend(sample.groupby("prompt_id").size())
    assert lo <= np.mean(ks) <= hi
    assert max(ks) <= (1 if regime == "k1" else 4)


def test_default_has_about_20pct_singletons(oof, fold_sets):
    ks = []
    for _, _, _, sample, _ in rc.iter_replay_samples(oof, fold_sets, "default", seeds=range(5)):
        ks.extend(sample.groupby("prompt_id").size())
    assert 0.15 < np.mean(np.array(ks) == 1) < 0.25


def test_samples_deterministic_and_paired(oof, fold_sets):
    a = [s["id"].tolist() for *_, s, _ in rc.iter_replay_samples(oof, fold_sets, "default", seeds=range(2))]
    b = [s["id"].tolist() for *_, s, _ in rc.iter_replay_samples(oof, fold_sets, "default", seeds=range(2))]
    assert a == b


def test_class_mix_shifts_between_seeds(oof, fold_sets):
    mixes = []
    for seed in range(3):
        ys = pd.concat([s["y"] for sd, _, _, s, _ in rc.iter_replay_samples(oof, fold_sets, "k1", seeds=[seed])])
        mixes.append(ys.value_counts(normalize=True).reindex(LABELS).fillna(0).values)
    assert np.abs(mixes[0] - mixes[1]).max() > 0.02


def test_public_private_split_about_40_60(oof, fold_sets):
    pub = np.concatenate([p for *_, p in rc.iter_replay_samples(oof, fold_sets, "default", seeds=range(5))])
    assert 0.35 < pub.mean() < 0.45


def test_replay_end_to_end_and_summary(oof, fold_sets):
    cand = rc.sum_logprob_candidate([cols(0), cols(1)], LABELS)
    res = rc.replay(cand, oof, fold_sets, "default", seeds=range(4))
    s = rc.summarize(res)
    assert 0.3 < s["pooled_mean"] < 1.0
    assert len(s["per_fold"]) == 5
    assert s["rows_per_seed"] > 100


def test_candidate_gets_only_other_folds_for_fit(oof, fold_sets):
    seen = []

    def cand(sample, fit_df):
        assert not set(sample["prompt_id"]) & set(fit_df["prompt_id"])
        seen.append(len(fit_df))
        return np.array([LABELS[0]] * len(sample))

    rc.replay(cand, oof, fold_sets, "k1", seeds=range(2))
    assert len(seen) == 10


def test_harness_reproduces_known_removal(oof, fold_sets):
    """Dropping an informative member must show as a clear paired loss (the 'GLM off' check)."""
    both = rc.sum_logprob_candidate([cols(0), cols(1)], LABELS)
    one = rc.sum_logprob_candidate([cols(0)], LABELS)
    r = rc.compare(both, one, oof, fold_sets, "default", seeds=range(8), n_boot=30)
    assert r["mean"] < -0.03
    assert r["p_pos"] == 0.0
    assert r["ci95"][1] < 0


def test_no_change_is_not_accepted(oof, fold_sets):
    c = rc.sum_logprob_candidate([cols(0), cols(1)], LABELS)
    res = {k: rc.compare(c, c, oof, fold_sets, k, seeds=range(4), n_boot=20) for k in rc.REGIMES}
    ok, checks = rc.accept(res)
    assert not ok and not checks["default_mean_pos"]


def test_improvement_is_accepted(oof, fold_sets):
    one = rc.sum_logprob_candidate([cols(0)], LABELS)
    both = rc.sum_logprob_candidate([cols(0), cols(1)], LABELS)
    res = {k: rc.compare(one, both, oof, fold_sets, k, seeds=range(10), n_boot=30) for k in rc.REGIMES}
    ok, checks = rc.accept(res, lb_delta=0.002)
    assert ok, checks
    assert not rc.accept(res, lb_delta=-0.02)[0]


def test_group_step_only_sees_sample(oof, fold_sets):
    """A test-time step (class-bias centring) lives in the candidate and uses only the sample."""
    def centred(sample, fit_df):
        s = sum(sample[cols(m)].to_numpy() for m in (0, 1))
        s = s - s.mean(0, keepdims=True)
        return np.asarray(LABELS)[s.argmax(1)]
    r = rc.replay(centred, oof, fold_sets, "default", seeds=range(3))
    assert len(r) > 0


def test_oof_lb_gap():
    assert rc.oof_lb_gap(0.797, 0.758)[1]
    assert not rc.oof_lb_gap(0.80, 0.80)[1]
    assert not rc.oof_lb_gap(0.90, 0.80)[1]


def test_n_boot_default_is_1000():
    import inspect
    assert inspect.signature(rc.compare).parameters["n_boot"].default == 1000
    assert inspect.signature(rc.prompt_bootstrap_ci).parameters["n_boot"].default == 1000


def test_missing_id_column_raises_clear_error(oof, fold_sets):
    cand = rc.sum_logprob_candidate([cols(0)], LABELS)
    with pytest.raises(ValueError, match=r"\['id'\]"):
        rc.replay(cand, oof.drop(columns="id"), fold_sets, "k1", seeds=range(1))
    res = rc.replay(cand, oof, fold_sets, "k1", seeds=range(2))
    with pytest.raises(ValueError, match=r"\['id'\]"):
        rc.prompt_bootstrap_ci(res.drop(columns="id"), res, n_boot=2)
    with pytest.raises(ValueError, match="res_b"):
        rc.prompt_bootstrap_ci(res, res.drop(columns="prompt_id"), n_boot=2)


def test_accept_rejects_incomplete_results():
    with pytest.raises(ValueError, match="k3"):
        rc.accept({"default": {"mean": 0, "p_pos": 0, "ci95": (0, 0)}, "k1": {"mean": 0, "p_pos": 0, "ci95": (0, 0)}})
    ok = {"mean": 0, "p_pos": 0, "ci95": (0, 0)}
    with pytest.raises(ValueError, match="ci95"):
        rc.accept({"default": {"mean": 0, "p_pos": 0}, "k1": ok, "k3": ok})
