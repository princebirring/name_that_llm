"""Tests with small synthetic fixtures (no downloads, no real data)."""
import json
import os
import random
import string

import numpy as np
import pandas as pd
import pytest

from pool import build, filters, load, verify
from pool.clusters import assign_clusters, select_panel_clusters
from pool.config import LABELS
from pool.similarity import RefIndex, max_sims
from pool.text import has_markdown, is_refusal, norm_key, normalise

N_TOPICS = 40


def make_vocab(rng, n=60):
    return ["".join(rng.choice(string.ascii_lowercase) for _ in range(rng.randint(5, 9))) for _ in range(n)]


def passage(rng, vocab, n=70):
    return " ".join(rng.choice(vocab) for _ in range(n)) + "."


def make_data(root, seed=0):
    rng = random.Random(seed)
    vocabs = [make_vocab(rng) for _ in range(N_TOPICS + 14)]
    for d in ("train", "pool", "claude", "prompts"):
        os.makedirs(os.path.join(root, d), exist_ok=True)
    # train: 12 prompts x 18 labels
    train_rows, train_text = [], {}
    for p in range(12):
        for m in LABELS:
            t = passage(rng, vocabs[N_TOPICS + p % 14])
            train_rows.append({"id": f"t{p}_{m}", "prompt_id": f"tp{p}", "text": t, "model": m})
            train_text[(p, m)] = t
    pd.DataFrame(train_rows).to_csv(os.path.join(root, "train", "train.csv"), index=False)
    tprompts = [" ".join(vocabs[N_TOPICS + p % 14][:12]) for p in range(12)]
    pd.DataFrame({"prompt_id": [f"tp{p}" for p in range(12)], "inferred_prompt": tprompts}) \
        .to_csv(os.path.join(root, "prompts", "train_prompts_reconstructed.csv"), index=False)

    rows, prompts = [], []
    lic = ["CC BY 4.0", "CC BY-SA 4.0", "CC0-1.0", "Attribution 4.0 International (CC BY 4.0)"]
    def add(i, text, model, topic, **kw):
        r = dict(id=f"ntlop_{i:05d}", text=text, model=model, lab="x", prompt_group="g", source_dataset=f"o/src{topic % 4}",
                 source_file="f.csv", source_license=lic[topic % 4], n_words=70.0, prompt_canon=f"pc{topic}",
                 flag_kb_proxy=False, flag_gemini37_routing_risk=False, flag_near_train_prompt=False,
                 flag_train_prompt_regen=False, flag_kb_proxy_after_ruling=False, gen_reasoning="default",
                 also_in="", w=1.0 + (topic % 7) / 10)
        r.update(kw)
        rows.append(r)
    i = 0
    for tp in range(N_TOPICS):
        prompts.append({"prompt_canon": f"pc{tp}", "prompt_text": " ".join(vocabs[tp][:10]), "panel_labels": 18, "passages": 18})
        for m in LABELS:
            kw = {}
            if m == "kimi-k3":
                kw["gen_reasoning"] = ["high", "low", "unknown"][tp % 3]
            add(i, passage(rng, vocabs[tp]), m, tp, **kw)
            i += 1
    # special rows -----------------------------------------------------------
    base = passage(rng, vocabs[0])
    sp = {}
    def special(name, text, model="gpt-5.5", topic=1, **kw):
        nonlocal i
        sp[name] = f"ntlop_{i:05d}"
        add(i, text, model, topic, **kw)
        i += 1
    t0 = train_text[(0, "gpt-5.5")]
    special("exact_train", t0)
    special("exact_train_norm", "  " + t0.upper().replace(".", "!") + " ")
    special("prefix", " ".join(t0.split()[:30]) + " " + passage(rng, vocabs[3], 40))
    words = t0.split(); words[10] = "zzzzz"
    special("near_dup", " ".join(words))
    special("flag_near", passage(rng, vocabs[2]), flag_near_train_prompt=True)
    special("regen", passage(rng, vocabs[2]), prompt_group="x:train_regen:1")
    special("prompt_sim", passage(rng, vocabs[4]), topic=5, prompt_canon="pcX")
    prompts.append({"prompt_canon": "pcX", "prompt_text": tprompts[3], "panel_labels": 1, "passages": 1})
    special("unknown_label", passage(rng, vocabs[6]), model="gpt-9")
    special("gem_dash", passage(rng, vocabs[7]) .replace(" ", " — ", 1), model="gemini-3.8-flash")
    special("gem_paren", "(" + passage(rng, vocabs[7]) + ")", model="gemini-3.6-flash")
    special("reroute", passage(rng, vocabs[8]), model="gemini-3.7-flash", flag_gemini37_routing_risk=True)
    special("newline", passage(rng, vocabs[9]).replace(" ", "\n", 1))
    special("markdown", "**" + passage(rng, vocabs[10]) + "**")
    special("refusal", "I'm sorry, but I can't help with that. " + passage(rng, vocabs[11], 50))
    special("short", "too short here")
    special("long", passage(rng, vocabs[12], 300))
    special("kimi_low", passage(rng, vocabs[13]), model="kimi-k3", gen_reasoning="low")
    dup = passage(rng, vocabs[14])
    special("dup_a", dup, topic=14, w=1.0)
    special("dup_b", dup.upper(), topic=14, w=2.0)
    special("unknown_lic", passage(rng, vocabs[15]), topic=15, source_license="Custom licence", source_dataset="o/unk")
    special("proxy_after", passage(rng, vocabs[16]), topic=16, flag_kb_proxy_after_ruling=True)
    special("no_prompt", passage(rng, vocabs[17]), prompt_canon="")
    special("proxy_src", passage(rng, vocabs[18]), topic=18, source_dataset="o/proxy")
    special("dup_of_proxy", passage(rng, vocabs[19]), topic=19, also_in="o/src3;o/proxy")
    special("unreviewed", passage(rng, vocabs[22]), topic=22, source_dataset="o/unreviewed")
    special("agg_none", passage(rng, vocabs[23]), topic=23, source_dataset="o/agg")
    special("two_lic_strings", passage(rng, vocabs[24]), topic=24, source_license="Attribution 4.0 International (CC BY 4.0)")
    pool = pd.DataFrame(rows)
    origins = [(f"o/src{k}", "keep", "non_proxy_api", "") for k in range(4)] + [
        ("o/unk", "keep", "non_proxy_api", ""), ("o/proxy", "remove", "kaggle_benchmarks_proxy", "proxy"),
        ("o/agg", "remove", "none_stated", "none_stated"), ("kaanefekeles/ntl-claude-api-generations", "keep", "non_proxy_api", "")]
    pd.DataFrame([dict(source=s, kaggle_licence="", decision=d, origin=o, origin_class=c, origin_evidence="fixture")
                  for s, d, o, c in origins]).to_csv(os.path.join(root, "origins.csv"), index=False)
    pool.to_parquet(os.path.join(root, "pool", "ntl_open_pool.parquet"))
    pd.DataFrame(prompts).to_parquet(os.path.join(root, "pool", "prompts.parquet"))
    # claude 24k: replay (+ one with same text as a pool row), one new, one already in the pool
    crow = lambda k, text, ptype, pid: dict(id=k, model="claude-opus-5", text=text, prompt_id=pid, prompt_type=ptype,
                                            prompt="p", api_settings="{}")
    cl = pd.DataFrame([crow("c1", passage(rng, vocabs[20]), "train_prompt_replay", "tp1"),
                       crow("c2", passage(rng, vocabs[21]), "new_prompt", "n1"),
                       crow("c3", pool.loc[pool.id == "ntlop_00000", "text"].iloc[0], "new_prompt", "n2"),
                       crow("c4", train_text[(1, "claude-opus-5")].replace("a", "b", 1), "new_prompt", "n3")])
    cl.to_parquet(os.path.join(root, "claude", "claude_generations.parquet"))
    return sp


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    root = str(tmp_path_factory.mktemp("raw"))
    return root, make_data(root)


def run_build(root, out, tmp, seed=42):
    args = build.parse(["--data-dir", root, "--out", str(out), "--report-dir", str(tmp), "--seed", str(seed),
                        "--jobs", "1", "--origins", os.path.join(root, "origins.csv"), "--panel-clusters", "6", "--panel-per-label", "2"])
    return build.run(args)


@pytest.fixture(scope="module")
def built(data, tmp_path_factory):
    root, sp = data
    out = tmp_path_factory.mktemp("out")
    rep = tmp_path_factory.mktemp("rep")
    stats = run_build(root, out, rep)
    log = pd.read_parquet(out / "exclusion_log.parquet").set_index("id")
    return root, sp, out, stats, log


# ---- unit tests -------------------------------------------------------------------
def test_normalise_and_keys():
    assert normalise("a\u0065\u0301  b\n c") == "a\u00e9 b c"
    assert norm_key("Hello,  WORLD!!") == norm_key("hello world")


def test_markdown_refusal_detectors():
    assert has_markdown("a **b** c") and has_markdown("# Title") and not has_markdown("plain text; fine")
    assert is_refusal("I'm sorry, I can't do that.") and not is_refusal("The sorry state of things.")


def test_similarity_identical_and_unrelated():
    rng = random.Random(1)
    a, b = passage(rng, make_vocab(rng)), passage(rng, make_vocab(rng))
    idx = RefIndex([a, b])
    mx, arg, pg = max_sims(idx, [a, b, passage(rng, make_vocab(rng))], np.array([0, 1]), n_jobs=1)
    assert mx[0] > 0.99 and mx[1] > 0.99 and mx[2] < 0.3
    assert list(arg[:2]) == [0, 1] and pg.shape == (3, 2)


def test_clusters_prompt_and_kmeans():
    rng = random.Random(2)
    vs = [make_vocab(rng) for _ in range(3)]
    df = pd.DataFrame({"text": [passage(rng, vs[i % 3]) for i in range(120)],
                       "prompt_text": ["pa"] * 4 + [""] * 116, "prompt_key": [""] * 4 + ["k1"] * 4 + [""] * 112})
    c = assign_clusters(df, 42, rows_per_cluster=40)
    assert c.iloc[0].startswith("pt:") and c.iloc[5] == "k1" and c.iloc[10].startswith("km:")
    assert c.equals(assign_clusters(df, 42, rows_per_cluster=40))


def test_select_panel_clusters_quota_and_determinism():
    rows = [(f"c{c}", m, 1 + c / 100 + k / 1000) for c in range(30) for m in LABELS[:3] for k in range(2)]
    cand = pd.DataFrame(rows, columns=["prompt_cluster", "model", "weight"])
    a = select_panel_clusters(cand, 5, 8, min_cluster_rows=2)
    assert a == select_panel_clusters(cand, 5, 8, min_cluster_rows=2)
    assert len(a) >= 4 and "c29" in a  # best-weighted clusters first


# ---- filters: one assertion per reason ----------------------------------------------
@pytest.mark.parametrize("name,reason", [
    ("exact_train", "exact_train_text"), ("exact_train_norm", "exact_train_text"), ("prefix", "train_prefix150"),
    ("near_dup", "near_dup_train"), ("flag_near", "flag_near_train_prompt"), ("regen", "train_regen"),
    ("prompt_sim", "train_prompt_sim"), ("unknown_label", "unknown_label"), ("gem_dash", "gemini_emdash"),
    ("gem_paren", "gemini_parens"), ("reroute", "gemini37_reroute"), ("newline", "line_break"),
    ("proxy_src", "source_proxy"), ("dup_of_proxy", "dup_of_proxy_source"), ("unreviewed", "source_origin_unconfirmed"),
    ("agg_none", "source_origin_unconfirmed"), ("markdown", "markdown"), ("refusal", "refusal"), ("short", "length"), ("long", "length"),
])
def test_each_reason(built, name, reason):
    _, sp, _, _, log = built
    assert log.loc[sp[name], "reason"] == reason


def test_exact_duplicate_keeps_best_weight(built):
    _, sp, out, _, log = built
    assert log.loc[sp["dup_a"], "reason"] == "exact_dup_pool"
    assert sp["dup_b"] not in log.index


def test_claude_handling(built):
    _, _, out, stats, log = built
    assert log.loc["claude24k:c1", "reason"] == "claude24k_train_replay"
    assert "claude24k:c3" not in log.index and stats["claude_already_in_pool"] == 1
    full = pd.read_parquet(out / "pool_full.parquet")
    assert "claude24k:c2" in set(full["id"]) and "claude24k:c3" not in set(full["id"])
    assert log.loc["claude24k:c4", "reason"] in ("near_dup_train", "train_passage_sim", "train_prefix150")


def test_kimi_weighted_not_dropped(built):
    _, sp, out, _, log = built
    assert sp["kimi_low"] not in log.index  # no drop for reasoning alone
    full = pd.read_parquet(out / "pool_full.parquet").set_index("id")
    k = full[full["model"] == "kimi-k3"]
    assert {"high", "low", "unknown"} <= set(k["gen_reasoning"])
    base = {"high": 1.0, "low": 0.25, "unknown": 0.25}
    pool = pd.read_parquet(os.path.join(built[0], "pool", "ntl_open_pool.parquet")).set_index("id")
    for rid, row in k.iterrows():
        if rid in pool.index and row["gen_reasoning"] in base:
            assert row["weight"] == pytest.approx(pool.loc[rid, "w"] * base[row["gen_reasoning"]], rel=1e-5)
    assert k["flags"][k["gen_reasoning"] == "unknown"].str.contains("kimi_reasoning_unknown").all()


def test_kimi_panel_only_high_default(built):
    panel = pd.read_parquet(built[2] / "holdout_panel.parquet")
    assert set(panel.loc[panel["model"] == "kimi-k3", "gen_reasoning"]) <= {"high", "default"}


def test_kimi_strict_override_drops():
    df = pd.DataFrame({"model": ["kimi-k3"] * 4, "gen_reasoning": ["high", "low", "unknown", "default"],
                       "text": ["x"] * 4, "n_words": [50] * 4, "flag_gemini37_routing_risk": [False] * 4})
    assert not filters.fidelity_masks(df)["kimi_reasoning"].any()
    assert list(filters.fidelity_masks(df, kimi_keep=("high",))["kimi_reasoning"]) == [False, True, False, True]


# ---- variants, panel, determinism ------------------------------------------------------
def test_variants_and_panel(built):
    root, sp, out, stats, _ = built
    full, clean, panel = (pd.read_parquet(out / f"{n}.parquet") for n in ("pool_full", "pool_clean", "holdout_panel"))
    assert list(full.columns) == ["id", "text", "model", "source", "source_license", "prompt_cluster", "weight",
                                  "gen_reasoning", "flags"]
    assert set(clean["id"]) <= set(full["id"]) and len(clean) < len(full)
    assert sp["unknown_lic"] in set(full["id"]) and sp["unknown_lic"] not in set(clean["id"])
    assert sp["proxy_after"] in set(full["id"]) and sp["proxy_after"] not in set(clean["id"])
    assert set(clean["source_license"]) <= {"CC0", "CC BY", "MIT", "Apache-2.0"}
    assert "CC BY-SA" in set(full["source_license"])  # kept in full with its licence column
    assert len(panel) > 0 and panel["model"].nunique() == 18
    for v in (full, clean):
        assert not set(v["id"]) & set(panel["id"])
        assert not {norm_key(t) for t in v["text"]} & {norm_key(t) for t in panel["text"]}
        assert not set(v["prompt_cluster"]) & set(panel["prompt_cluster"])
    assert set(panel["model"]) <= set(LABELS) and set(full["model"]) <= set(LABELS)
    assert len(full["prompt_cluster"].unique()) > 1


def test_fold_check_below_threshold(built):
    stats = built[3]
    for rows in stats["fold_check"].values():
        assert all(r["max"] < 0.3 for r in rows)


def test_verify_passes_and_detects_leak(built, tmp_path):
    root, sp, out, _, _ = built
    assert verify.check(root, str(out), jobs=1, origins_path=os.path.join(root, "origins.csv")) == []
    # inject a train text into a copy of the full pool -> verify must fail
    import shutil
    bad = tmp_path / "bad"
    shutil.copytree(out, bad)
    full = pd.read_parquet(bad / "pool_full.parquet")
    tr = pd.read_csv(os.path.join(root, "train", "train.csv"))
    full.loc[0, "text"] = tr["text"].iloc[0]
    full.to_parquet(bad / "pool_full.parquet")
    assert any("pool_full" in e for e in verify.check(root, str(bad), jobs=1, origins_path=os.path.join(root, "origins.csv")))


def test_determinism_same_seed(data, built, tmp_path):
    root, _ = data
    out2 = tmp_path / "o2"
    run_build(root, out2, tmp_path / "r2")
    m1 = json.load(open(built[2] / "manifest.json"))
    m2 = json.load(open(out2 / "manifest.json"))
    assert m1 == m2 and len(m1) >= 6


def test_licence_normalisation_and_csv(built):
    assert load.normalise_licence("Attribution 4.0 International (CC BY 4.0)") == "CC BY"
    assert load.normalise_licence("CC-BY-SA-4.0") == "CC BY-SA"
    assert load.normalise_licence("weird") == "unknown"
    assert "unverified" in load.normalise_licence("CC BY 4.0 (stated in the dataset README; Kaggle licence field unset)")
    out = built[2]
    lic = pd.read_csv(out / "licences.csv")
    full = pd.read_parquet(out / "pool_full.parquet")
    assert set(full["source"]) <= set(lic.loc[lic["rows_in_full"] > 0, "source"])
    assert lic["rows_in_full"].sum() == len(full)


def test_unique_ids_qualifies_bare_ids():
    ids = pd.Series(["ntlop_1", "0", "0"])
    src = pd.Series(["a/x", "a/y", "a/z"])
    out = load.unique_ids(ids, src)
    assert out.is_unique and out.iloc[0] == "ntlop_1"


def test_clean_has_no_sharealike_or_noncommercial(built):
    out = built[2]
    full, clean, panel = (pd.read_parquet(out / f"{n}.parquet") for n in ("pool_full", "pool_clean", "holdout_panel"))
    assert not clean["source_license"].str.contains("SA|NC|unknown|unverified", case=False).any()
    assert (full["source_license"] == "CC BY-SA").any()
    assert set(panel["source_license"]) <= {"CC0", "CC BY", "MIT", "Apache-2.0", "CC BY-SA"}
    assert (panel["source_license"] == "CC BY-SA").any()  # evaluation-only panel may hold share-alike text


def test_no_rows_from_removed_sources(built):
    out = built[2]
    for n in ("pool_full", "pool_clean", "holdout_panel"):
        src = set(pd.read_parquet(out / f"{n}.parquet")["source"])
        assert not src & {"o/proxy", "o/unreviewed", "o/agg"}


def test_licences_csv_one_row_per_source_with_origin(built):
    out = built[2]
    lic = pd.read_csv(out / "licences.csv", keep_default_na=False)
    assert lic["source"].is_unique
    assert {"origin", "origin_evidence", "origin_decision", "pool_licence_strings"} <= set(lic.columns)
    row = lic[lic["source"] == "o/src0"].iloc[0]
    assert " ; " in row["pool_licence_strings"]  # two licence strings, one row
    assert lic.loc[lic["source"] == "o/proxy", "rows_in_full"].iloc[0] == 0
