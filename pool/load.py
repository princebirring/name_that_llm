"""Loading of the raw inputs into one common frame."""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from .config import LABELS

COMMON = ["id", "text", "model", "source", "also_in", "licence_raw", "prompt_key", "prompt_text", "weight",
          "gen_reasoning", "flag_near_train_prompt", "flag_kb_proxy", "flag_kb_proxy_after_ruling",
          "flag_gemini37_routing_risk", "flag_regen_name", "claude_replay"]

CLAUDE_SOURCE = "kaanefekeles/ntl-claude-api-generations"
CLAUDE_LICENCE = "CC0-1.0"

LICENCE_MAP = {
    "attribution 4.0 international (cc by 4.0)": "CC BY",
    "cc by 4.0": "CC BY",
    "cc by-sa 4.0": "CC BY-SA",
    "cc-by-sa-4.0": "CC BY-SA",
    "cc0-1.0": "CC0",
    "cc0": "CC0",
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
}
README_STATED = "cc by 4.0 (stated in the dataset readme; kaggle licence field unset)"


def normalise_licence(raw: str, accept_readme: bool = False) -> str:
    k = (raw or "").strip().lower()
    if k in LICENCE_MAP:
        return LICENCE_MAP[k]
    if k == README_STATED:
        return "CC BY" if accept_readme else "CC BY (README-stated, unverified)"
    if "creative commons" in k and "sharealike" in k:
        return "CC BY-SA"
    return "unknown"


def load_train(data_dir: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(data_dir, "train", "train.csv"))


def load_train_prompts(data_dir: str) -> list[str]:
    df = pd.read_csv(os.path.join(data_dir, "prompts", "train_prompts_reconstructed.csv"))
    return [str(x) for x in df["inferred_prompt"].dropna()]


def _bool(s: pd.Series) -> pd.Series:
    return s.fillna(False).astype(bool)


def unique_ids(ids: pd.Series, sources: pd.Series) -> pd.Series:
    """Open Pool v23 reuses bare integer ids across two sources; qualify those with the source."""
    bare = ~ids.str.startswith("ntlop_")
    return ids.where(~bare, sources + ":" + ids)


def load_pool(data_dir: str) -> pd.DataFrame:
    d = os.path.join(data_dir, "pool")
    p = pd.read_parquet(os.path.join(d, "ntl_open_pool.parquet"))
    pr = pd.read_parquet(os.path.join(d, "prompts.parquet"), columns=["prompt_canon", "prompt_text"])
    ptext = dict(zip(pr["prompt_canon"], pr["prompt_text"].fillna("")))
    canon = p["prompt_canon"].fillna("").astype(str)
    out = pd.DataFrame({
        "id": unique_ids(p["id"].astype(str), p["source_dataset"].astype(str)),
        "text": p["text"].astype(str),
        "model": p["model"].astype(str),
        "source": p["source_dataset"].astype(str),
        "also_in": p["also_in"].fillna("").astype(str) if "also_in" in p else "",
        "licence_raw": p["source_license"].fillna("").astype(str),
        "prompt_key": np.where(canon != "", "pool:" + canon, ""),
        "prompt_text": canon.map(ptext).fillna(""),
        "weight": p["w"].astype("float32") if "w" in p else np.float32(1.0),
        "gen_reasoning": p["gen_reasoning"].fillna("").astype(str).str.strip(),
        "flag_near_train_prompt": _bool(p["flag_near_train_prompt"]),
        "flag_kb_proxy": _bool(p["flag_kb_proxy"]),
        "flag_kb_proxy_after_ruling": _bool(p["flag_kb_proxy_after_ruling"]),
        "flag_gemini37_routing_risk": _bool(p["flag_gemini37_routing_risk"]),
    })
    regen = (p["source_dataset"].astype(str) + " " + p["source_file"].astype(str) + " "
             + p["prompt_group"].fillna("").astype(str))
    out["flag_regen_name"] = (_bool(p["flag_train_prompt_regen"])
                              | regen.str.contains(r"train_regen|halo-train|matched-passages-four-models",
                                                   case=False, regex=True))
    out["claude_replay"] = False
    return out[COMMON]


def load_claude(data_dir: str) -> pd.DataFrame:
    c = pd.read_parquet(os.path.join(data_dir, "claude", "claude_generations.parquet"))

    def reasoning(s):
        try:
            cfg = json.loads(s) if isinstance(s, str) and s else {}
        except ValueError:
            return "unknown"
        eff = (cfg.get("output_config") or {}).get("effort")
        return eff if eff else "default"

    out = pd.DataFrame({
        "id": "claude24k:" + c["id"].astype(str),
        "text": c["text"].astype(str),
        "model": c["model"].astype(str),
        "source": CLAUDE_SOURCE,
        "also_in": "",
        "licence_raw": CLAUDE_LICENCE,
        "prompt_key": "claude24k:" + c["prompt_id"].astype(str),
        "prompt_text": c["prompt"].fillna("").astype(str),
        "weight": np.float32(1.0),
        "gen_reasoning": c["api_settings"].map(reasoning),
        "flag_near_train_prompt": False,
        "flag_kb_proxy": False,
        "flag_kb_proxy_after_ruling": False,
        "flag_gemini37_routing_risk": False,
        "flag_regen_name": False,
        "claude_replay": c["prompt_type"].astype(str).eq("train_prompt_replay"),
    })
    return out[COMMON]


def load_origins(path: str) -> pd.DataFrame:
    """Per-source origin review (pool/origins.csv): decision, origin, evidence, Kaggle-page licence."""
    o = pd.read_csv(path, keep_default_na=False)
    assert o["source"].is_unique, "origins.csv must list each source once"
    return o


def source_licences(pool_strings: dict, origins: pd.DataFrame, accept_readme: bool = False) -> dict:
    """One licence per source. The Kaggle page field is authoritative when it names a known licence;
    otherwise fall back to the pool string (README-stated licences stay 'unverified')."""
    kag = dict(zip(origins["source"], origins["kaggle_licence"]))
    out = {}
    for src, raws in pool_strings.items():
        k = normalise_licence(kag.get(src, ""), accept_readme)
        if k != "unknown":
            out[src] = k
            continue
        cands = sorted({normalise_licence(r, accept_readme) for r in raws})
        out[src] = cands[0] if len(cands) == 1 else "unknown"
    return out
