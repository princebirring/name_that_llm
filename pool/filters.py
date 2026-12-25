"""Leak exclusions and fidelity filters. Each returns boolean masks; `assign_reasons`
combines them with first-match-wins precedence (config.REASONS)."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import LABELS, MAX_WORDS, MIN_WORDS, PREFIX_CHARS, REASONS
from .text import EM_DASH, has_line_break, has_markdown, is_refusal, norm_key


def add_keys(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["key"] = [norm_key(t) for t in df["text"]]
    df["prefix"] = df["key"].str.slice(0, PREFIX_CHARS)
    df["n_words"] = df["text"].str.split().str.len()
    return df


def leak_masks(df: pd.DataFrame, train_keys: set, train_prefixes: set, replay_keys: set,
               pool_sims: dict) -> dict[str, np.ndarray]:
    """`pool_sims`: max_train (max cosine to any train passage), max_prompt (to any
    reconstructed prompt, NaN when the row has no prompt text), thresholds."""
    m = {}
    m["unknown_label"] = ~df["model"].isin(LABELS)
    m["flag_near_train_prompt"] = df["flag_near_train_prompt"].to_numpy()
    m["train_regen"] = df["flag_regen_name"].to_numpy()
    m["claude24k_train_replay"] = (df["claude_replay"] | df["key"].isin(replay_keys)).to_numpy()
    m["exact_train_text"] = df["key"].isin(train_keys).to_numpy()
    m["train_prefix150"] = df["prefix"].isin(train_prefixes).to_numpy()
    m["near_dup_train"] = pool_sims["max_train"] >= pool_sims["near_dup_thr"]
    mp = pool_sims["max_prompt"]
    m["train_prompt_sim"] = np.where(np.isnan(mp), False, mp >= pool_sims["prompt_thr"])
    m["train_passage_sim"] = pool_sims["max_train"] >= pool_sims["passage_thr"]
    return m


def origin_masks(df: pd.DataFrame, origins: pd.DataFrame) -> dict[str, np.ndarray]:
    """Source-level origin review. Sources absent from `origins` count as unconfirmed.
    `source_proxy`: page says Kaggle Benchmarks proxy (or mixed). `source_origin_unconfirmed`: page names no
    route, is an aggregator, or is unreadable. `dup_of_proxy_source`: row of a kept source whose text is also
    listed (`also_in`) under a proxy source."""
    info = origins.set_index("source")
    dec = df["source"].map(info["decision"]).fillna("unreviewed")
    cls = df["source"].map(info["origin_class"]).fillna("")
    removed = dec != "keep"
    m = {}
    m["source_proxy"] = (removed & (cls == "proxy")).to_numpy()
    m["source_origin_unconfirmed"] = (removed & (cls != "proxy")).to_numpy()
    proxy_sources = set(info.index[(info["decision"] != "keep") & (info["origin_class"] == "proxy")])
    if "also_in" in df and proxy_sources:
        m["dup_of_proxy_source"] = np.fromiter(
            (bool(a) and not proxy_sources.isdisjoint(a.split(";")) for a in df["also_in"]), bool, len(df))
    else:
        m["dup_of_proxy_source"] = np.zeros(len(df), bool)
    return m


def fidelity_masks(df: pd.DataFrame, kimi_keep=None, kimi_unknown=("unknown", "")) -> dict[str, np.ndarray]:
    m = {}
    model = df["model"]
    reasoning = df["gen_reasoning"].str.strip().str.lower()
    is_kimi = model.eq("kimi-k3")
    if kimi_keep is None:  # default: weight by reasoning setting, drop nothing
        m["kimi_reasoning"] = np.zeros(len(df), bool)
    else:  # strict override, e.g. ("high",)
        keep = reasoning.isin(set(kimi_keep)) | reasoning.isin(set(kimi_unknown))
        m["kimi_reasoning"] = (is_kimi & ~keep).to_numpy()
    is_gem = model.str.startswith("gemini")
    m["gemini_emdash"] = (is_gem & df["text"].str.contains(EM_DASH, regex=False)).to_numpy()
    m["gemini_parens"] = (is_gem & df["text"].str.contains(r"[()]", regex=True)).to_numpy()
    m["gemini37_reroute"] = (model.eq("gemini-3.7-flash") & df["flag_gemini37_routing_risk"]).to_numpy()
    m["line_break"] = np.fromiter((has_line_break(t) for t in df["text"]), bool, len(df))
    m["markdown"] = np.fromiter((has_markdown(t) for t in df["text"]), bool, len(df))
    m["refusal"] = np.fromiter((is_refusal(t) for t in df["text"]), bool, len(df))
    m["length"] = ((df["n_words"] < MIN_WORDS) | (df["n_words"] > MAX_WORDS)).to_numpy()
    return m


def assign_reasons(masks: dict[str, np.ndarray], n: int, dup_mask: np.ndarray | None = None) -> np.ndarray:
    """First-match-wins reason per row ('' if kept). `exact_dup_pool` is slotted by REASONS order."""
    reason = np.full(n, "", dtype=object)
    allm = dict(masks)
    if dup_mask is not None:
        allm["exact_dup_pool"] = dup_mask
    for r in REASONS:
        if r in allm:
            sel = allm[r] & (reason == "")
            reason[sel] = r
    return reason


def exact_dup_mask(df: pd.DataFrame, alive: np.ndarray) -> np.ndarray:
    """Among rows still alive, mark all but the best (highest weight, then lowest id)
    per normalised text. `df` must have a unique index."""
    sub = df.loc[alive, ["key", "weight", "id"]].copy()
    sub["neg_w"] = -sub["weight"].astype(float)
    sub = sub.sort_values(["key", "neg_w", "id"], kind="mergesort")
    dup = sub.duplicated("key", keep="first").to_numpy()
    out = np.zeros(len(df), bool)
    out[df.index.get_indexer(sub.index[dup])] = True
    return out
