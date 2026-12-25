"""Constants shared across the pool builder."""

LABELS = [
    "gpt-5.5", "gpt-5.6-luna", "gpt-5.6-sol", "gpt-5.6-terra", "gpt-6-astra",
    "gemini-3.1-pro-preview", "gemini-3.6-flash", "gemini-3.7-flash", "gemini-3.8-flash",
    "claude-fable-5", "claude-opus-4-6", "claude-opus-4-8", "claude-opus-5", "claude-sonnet-5",
    "qwen3.8-max", "glm-5.3", "glm-5.3-flash", "kimi-k3",
]

MIN_WORDS, MAX_WORDS = 40, 250
PREFIX_CHARS = 150
# licence-clean = no share-alike, no non-commercial. Anything else (incl. CC BY-SA) is excluded.
CLEAN_LICENCES = ["CC0", "CC BY", "MIT", "Apache-2.0"]
# the holdout panel is evaluation-only, so share-alike text is acceptable there
PANEL_LICENCES = CLEAN_LICENCES + ["CC BY-SA"]

OUT_COLUMNS = ["id", "text", "model", "source", "source_license", "prompt_cluster",
               "weight", "gen_reasoning", "flags"]

# Reason codes, in precedence order (first match wins).
REASONS = [
    "unknown_label",
    "source_proxy",
    "source_origin_unconfirmed",
    "dup_of_proxy_source",
    "flag_near_train_prompt",
    "train_regen",
    "claude24k_train_replay",
    "exact_train_text",
    "train_prefix150",
    "near_dup_train",
    "train_prompt_sim",
    "train_passage_sim",
    "exact_dup_pool",
    "kimi_reasoning",
    "gemini_emdash",
    "gemini_parens",
    "gemini37_reroute",
    "line_break",
    "markdown",
    "refusal",
    "length",
]

# kimi-k3 rows are weighted by reasoning setting instead of dropped (multiplies the pool's `w`).
KIMI_WEIGHTS = {"high": 1.0, "default": 0.5, "off": 0.5}
KIMI_WEIGHT_OTHER = 0.25  # unknown, blank, low, other, ...
KIMI_PANEL_OK = ("high", "default")

LEAK_REASONS = REASONS[: REASONS.index("train_passage_sim") + 1]
