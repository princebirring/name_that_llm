# G0 inputs (PRI-26)

Detail table (owner, last updated, size, mirror plan). Licence facts follow the audit in `../README.md` (PRI-29), which wins on any conflict. Licence-risk inputs (share-alike, no licence, unverified model licences) are listed in the README; none are dropped.

Notebook: fork of `areebbb/0-769-who-wrote-it` (source unchanged), private kernel `pbirring/ntl-fork-who-wrote-it`, source in `kaggle_fork/` (`ntl_fork_who_wrote_it.ipynb`). Data below was read with the Kaggle CLI on 2026-12-24. "Version" for datasets is the last-updated date (the CLI does not expose a dataset version number; the notebook attaches the latest version); models are pinned version numbers.

Public datasets and models attached by reference in `kernel-metadata.json` mount read-only in our private kernel with internet off (checked by Groot with a public dataset and model). Mirror to a private dataset only if the source may be deleted. `Mirror?` says what we would do; nothing is mirrored yet.

## Datasets

| Dataset | Last updated | Size GB | Licence | Mirror? |
|---|---|---|---|---|
| `teddybrown414/glm53-user-prefix-likelihood-ntl-train` | 2026-11-23 | 0.01 | Attribution 4.0 International (CC BY 4.0) | Yes if needed (small, permissive) |
| `lightningv08/ntl-olmo2-native24-final-inference-assets` | 2026-12-12 | 92.88 | other | No: licence not stated (flag) |
| `siddhantrajhans/name-that-llm-pipeline-code` | 2026-12-12 | 0.01 | apache-2.0 | Yes if needed (small, permissive) |
| `siddhantrajhans/name-that-llm-pipeline-weights` | 2026-12-12 | 3.51 | apache-2.0 | Optional (permissive) |
| `sanpier/ntl-classlm-gpt4` | 2026-12-11 | 0.12 | apache-2.0 | Yes if needed (small, permissive) |
| `nuridudak/ntl-q14-lora-v4` | 2026-10-26 | 0.17 | other | No: licence not stated (flag) |
| `lumibee/ntl-prefixb-full-115` | 2026-11-24 | 0.00 | CC0-1.0 | Yes if needed (small, permissive) |
| `nishantdahal/ntl-handwriting-blend` | 2026-10-23 | 0.00 | CC-BY-SA-4.0 | No: share-alike (risk, see README) |
| `dhruvtibarewal/nlm-l24-adapters-v5` | 2026-10-25 | 2.32 | MIT | Optional (permissive) |
| `stupidxie/ntl-v24-assets` | 2026-12-04 | 3.91 | CC0-1.0 | Optional (permissive) |
| `nischaydnk/ntl-27b-adapters-pub` | 2026-11-09 | 0.65 | CC0-1.0 | Optional (permissive) |
| `nischaydnk/ntl-27b-nf4-shard1` | 2026-11-08 | 3.40 | apache-2.0 | Optional (permissive) |
| `nischaydnk/ntl-27b-nf4-shard2` | 2026-11-08 | 3.87 | apache-2.0 | Optional (permissive) |
| `nischaydnk/ntl-27b-nf4-shard3` | 2026-11-08 | 3.88 | apache-2.0 | Optional (permissive) |
| `nischaydnk/ntl-27b-nf4-shard4` | 2026-11-08 | 3.09 | apache-2.0 | Optional (permissive) |
| `harshitakumari256/ntl-atlas-bundle` | 2026-10-24 | 0.48 | CC-BY-SA-4.0 | No: share-alike (risk, see README) |
| `jinghengwu/ntl-flash-iq3xxs-segs` | 2026-11-01 | 117.38 | unknown | No: licence not stated (flag) |
| `jinghengwu/ntl-glm53-iq3xxs-segs-a` | 2026-11-01 | 144.72 | unknown | No: licence not stated (flag) |
| `jinghengwu/ntl-glm53-iq3xxs-segs-b` | 2026-11-01 | 132.72 | unknown | No: licence not stated (flag) |
| `takasuh168/qwen38-27b-nf4-name-that-llm` | 2026-11-01 | 16.86 | unknown | No: licence not stated (flag) |

`nishantdahal/ntl-handwriting-blend` lists size 0 in the CLI but the notebook reads about 1.3 GB from it (DeBERTa and LoRA files); check at mount time. `nuridudak/ntl-q14-lora-v4` has licence "other" with no text, so it is flagged and never mirrored. `lightningv08/ntl-olmo2-native24-final-inference-assets` (92.9 GB, "other") and the `jinghengwu` IQ3 GLM segments (unknown licence) stay public inputs.

## Models (Kaggle Models mounts)

| Model instance | Version | Licence | Size GB |
|---|---|---|---|
| `andy2709/kimi-k3-int3-t4` p0-p7 (PyTorch) | 1 (p7: 2) | Other (see description); terms unverified (RISK) | ~162 per part (p0) |
| `rameshln/ntl-glm53-int4-store` int4-g64 p1-p6 (PyTorch) | 1 | Other (see description); GLM-5.3 terms unverified (RISK) | ~63 per part (p1) |
| `alexchilton/llama-3-1-8b-base` default | 1 | Other (Llama licence) | 16.1 |
| `jagatkiran/microsoft-phi-4` nyxkrage-uploaded | 1 | Other (see description) | 29.3 |
| `mistral-ai/mistral-small-24b` base-2501 | 1 | Apache 2.0 | 94.3 |
| `qwen-lm/qwen-3` 4b-base, 8b-base, 14b-base | 1 | Apache 2.0 | 16.4 (8b) |
| `qwen-lm/qwen-3-embedding` 8b | 1 | Apache 2.0 | 15.2 |
| `qwen-lm/qwen2.5` 14b | 1 | Apache 2.0 | 29.6 |

The kernel also attaches kernel source `estopadilla/ntl-glm-prefix-ab` (licence not exposed by the Kaggle CLI; Apache 2.0 assumed, see README) and the competition `name-that-llm`. No `jamesliebel` mirrors are referenced by this notebook (checked by grep), so the Nov 30 emptying does not apply.
