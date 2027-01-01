# Re-base inputs audit (equal class balance / ATLAS Pair Decisions V9)

Survey date 2026-12-29 (the quota reading was taken at 19:40 that day). The 12 mirrors were uploaded afterwards, on 2026-12-30; sections on inputs, licences and runtime describe the 2026-12-29 state, the mirror table the 2026-12-30 uploads. Read-only survey with the Kaggle CLI (`datasets list/files/metadata`, `models get/instances get/versions files`, `kernels pull -m`, `competitions pages list`, `quota`) and anonymous HTTP checks. Notebook metadata of `harshitakumari256/ntl-equal-class-balance-0-783` and `dennis6886/name-that-llm-atlas-pair-decisions` was compared: **dataset, model and kernel source lists are identical (only the order differs)**. Sizes are exact file-byte sums from the Kaggle file listings (the dataset list view shows a different "size", about 0.85 x for compressed items, so use these). Nothing was run on the hidden test and nothing submitted.

## Summary

- **Default for scored submissions: keep the original public attachments in `kernel-metadata.json`.** The rules require external data to be publicly available and equally accessible, so a private mirror is a disaster-recovery fallback only, not an input of record. Whether a scored submission may ever depend on a mirror is open question 1.
- Inputs: **23 datasets, 22 model instances (8 model pages), 1 kernel source**, plus the competition. Total **2348.33 GB = 2.35 TB** (563.81 GB datasets, 1784.52 GB models; the kernel source adds about 0.76 GB of outputs).
- All 31 dataset/model pages and the kernel are **public**, listed and readable anonymously. Only qwen-lm (3 model pages) is an official, stable owner. Everything else is a single third-party account, so any of them can be deleted or made private; no dataset is owned by dennis6886, and two (`ntl-flash-pair-archive`, `ntl-atlas-bundle`) are owned by harshitakumari256.
- Mirrorable (third-party, licence allows copy, fits disk and Kaggle quota, under 25 GB): 13 datasets, 39.5 GB. **12 are mirrored** (26.7 GB, private under pbirring, see the mirror table); the 13th (`chesteryuan/mistral-small-24b-base-2501-nf4`, 12.8 GB) and the Gemma NF4 model (18 GB) were not mirrored because uploads stalled (see Part 3). Not mirrorable at all: Kimi K3 (1,189 GB), GLM int4 store (434 GB), the three jinghengwu GGUF sets (395 GB), OLMo assets (107 GB), phi-4 (29 GB) and the qwen-lm models (stable, no need).
- **Licence flags:** 10 datasets with an unclear or missing licence or share-alike (see table), phi-4 copy labelled MSRLA, GLM-5.3 terms unread, Kimi K3 non-OSI. None of those 10 was mirrored. Two mirrored sources are only **provisionally** cleared: the four `nischaydnk/ntl-27b-nf4-shard*` datasets (about 15.1 GB) state Apache 2.0 but their pages have an empty description and name no upstream base model (rechecked 2026-12-31, still empty), so the upstream licence is unverified; and the upstream data of `sanpier/ntl-classlm-gpt4` was not checked. These five mirrors are marked provisional in the mirror table; the licence basis is the stated Kaggle licence only.
- **Rules flag:** the competition says external data must be "publicly available and equally accessible to all participants" and the code page says "Freely & publicly available external data is allowed, including pre-trained models". A **private** mirror is not publicly accessible; use it only as a fallback, and decide with the team before a submission depends on a private mirror (open question 1).
- **Scores (public) from later runs:** the equal class balance notebook at 0.75 / 1.0 scored **0.783**; the 0.30 / 0.35 variant scored **0.780**. Hidden-data reruns do not bill the weekly quota (see Quota).
- **Runtime:** see the runtime section. Public logs are the 3-row preview run (560 s and 854 s), not the scored run, so real per-stage times are not public.
- **Quota:** hidden-data reruns did **not** bill the weekly GPU quota: `kaggle quota` read 19.44 h used before and after the reruns (updated after later runs; the survey-time reading below, 17.43 h, predates them).

## Part 1: input survey

Visibility check: anonymous `GET /api/v1/datasets/view/<ref>` (or `/models/<ref>/get`) returned 200 for every entry below (public). "Owner kind": **B-author** = owned by harshitakumari256 (notebook B author), otherwise third party. Neither notebook author dennis6886 owns any input. Downloads from the Kaggle listing.

### Datasets (23)

| # | Dataset | Title | Bytes | GB | Last updated (UTC) | Owner kind | Downloads |
|---|---|---|---|---|---|---|---|
| 1 | [teddybrown414/glm53-user-prefix-likelihood-ntl-train](https://www.kaggle.com/datasets/teddybrown414/glm53-user-prefix-likelihood-ntl-train) | GLM-5.3 User-Prefix Likelihood: NTL Train | 14,173,057 | 0.01 | 2026-11-23 | third party | 5718 |
| 2 | [chesteryuan/mistral-small-24b-base-2501-nf4](https://www.kaggle.com/datasets/chesteryuan/mistral-small-24b-base-2501-nf4) | Mistral Small 24B Base 2501 NF4 Prequant | 12,828,488,022 | 12.83 | 2026-12-23 | third party | 3824 |
| 3 | [lightningv08/ntl-olmo2-native24-final-inference-assets](https://www.kaggle.com/datasets/lightningv08/ntl-olmo2-native24-final-inference-assets) | Name That LLM Artifacts | 106,701,732,841 | 106.70 | 2026-12-12 | third party | 210688 |
| 4 | [siddhantrajhans/name-that-llm-pipeline-code](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code) | Name That LLM: pipeline code, configs, OOF | 48,822,145 | 0.05 | 2026-12-12 | third party | 31319 |
| 5 | [siddhantrajhans/name-that-llm-pipeline-weights](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-weights) | Name That LLM: pipeline reader weights | 3,835,158,872 | 3.84 | 2026-12-12 | third party | 4942 |
| 6 | [sanpier/ntl-classlm-gpt4](https://www.kaggle.com/datasets/sanpier/ntl-classlm-gpt4) | NTL Class-Tagged GPT Sibling LM | 132,199,627 | 0.13 | 2026-12-11 | third party | 4694 |
| 7 | [harshitakumari256/ntl-flash-pair-archive](https://www.kaggle.com/datasets/harshitakumari256/ntl-flash-pair-archive) | NTL flash pair archive | 476,936 | 0.00 | 2026-12-25 | B-author | 146 |
| 8 | [nuridudak/ntl-q14-lora-v4](https://www.kaggle.com/datasets/nuridudak/ntl-q14-lora-v4) | NTL Ours Qwen3-14B LoRA v4 | 179,686,820 | 0.18 | 2026-10-26 | third party | 3579 |
| 9 | [lumibee/ntl-prefixb-full-115](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115) | NTL PrefixB Full 115 | 2,737,537 | 0.00 | 2026-11-24 | third party | 7629 |
| 10 | [emilianoneosephiroth/ntl-qwen3-14b-pair-adapters](https://www.kaggle.com/datasets/emilianoneosephiroth/ntl-qwen3-14b-pair-adapters) | NTL Qwen3-14B pair reader adapters | 1,799,503,459 | 1.80 | 2026-12-24 | third party | 1874 |
| 11 | [nishantdahal/ntl-handwriting-blend](https://www.kaggle.com/datasets/nishantdahal/ntl-handwriting-blend) | NTL two-stage LoRA part two | 1,281,363,560 | 1.28 | 2026-10-23 | third party (collab: sggpls, pejophylo) | 19304 |
| 12 | [dhruvtibarewal/nlm-l24-adapters-v5](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5) | NTL Two-Stage LoRA24 Adapters (120k pool) | 2,591,835,972 | 2.59 | 2026-10-25 | third party | 37912 |
| 13 | [stupidxie/ntl-v24-assets](https://www.kaggle.com/datasets/stupidxie/ntl-v24-assets) | NTL v24 Clean e11b + Qwen3.8-Max Assets | 4,250,604,486 | 4.25 | 2026-12-04 | third party | 30574 |
| 14 | [nischaydnk/ntl-27b-adapters-pub](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-adapters-pub) | ntl-27b-adapters-pub | 701,332,038 | 0.70 | 2026-11-09 | third party | 4517 |
| 15 | [nischaydnk/ntl-27b-nf4-shard1](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard1) | ntl-27b-nf4-shard1 | 3,967,729,345 | 3.97 | 2026-11-08 | third party (collab: shikhageekachad) | 1543 |
| 16 | [nischaydnk/ntl-27b-nf4-shard2](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard2) | ntl-27b-nf4-shard2 | 3,973,498,935 | 3.97 | 2026-11-08 | third party (collab: shikhageekachad) | 1389 |
| 17 | [nischaydnk/ntl-27b-nf4-shard3](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard3) | ntl-27b-nf4-shard3 | 3,992,447,327 | 3.99 | 2026-11-08 | third party (collab: shikhageekachad) | 1413 |
| 18 | [nischaydnk/ntl-27b-nf4-shard4](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard4) | ntl-27b-nf4-shard4 | 3,177,373,561 | 3.18 | 2026-11-08 | third party (collab: shikhageekachad) | 1395 |
| 19 | [harshitakumari256/ntl-atlas-bundle](https://www.kaggle.com/datasets/harshitakumari256/ntl-atlas-bundle) | ntl-atlas-bundle | 518,827,851 | 0.52 | 2026-10-24 | B-author | 7195 |
| 20 | [jinghengwu/ntl-flash-iq3xxs-segs](https://www.kaggle.com/datasets/jinghengwu/ntl-flash-iq3xxs-segs) | ntl-flash-iq3xxs-segs | 117,614,748,000 | 117.61 | 2026-11-01 | third party | 5374 |
| 21 | [jinghengwu/ntl-glm53-iq3xxs-segs-a](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-a) | ntl-glm53-iq3xxs-segs-a | 145,071,845,248 | 145.07 | 2026-11-01 | third party | 5456 |
| 22 | [jinghengwu/ntl-glm53-iq3xxs-segs-b](https://www.kaggle.com/datasets/jinghengwu/ntl-glm53-iq3xxs-segs-b) | ntl-glm53-iq3xxs-segs-b | 133,012,209,216 | 133.01 | 2026-11-01 | third party | 5148 |
| 23 | [takasuh168/qwen38-27b-nf4-name-that-llm](https://www.kaggle.com/datasets/takasuh168/qwen38-27b-nf4-name-that-llm) | qwen38-27b-nf4-name-that-llm | 18,109,429,072 | 18.11 | 2026-11-01 | third party | 8716 |

Deletion risk is the same for every dataset below (a single third-party owner, so it can be deleted or made private at any time; qwen-lm models are the only stable owner), so it is stated once in "Likely to disappear vs stable" instead of per row. Notes: `lightningv08/...olmo2...` has 1,100 files (the CLI needs paging); `nishantdahal/ntl-handwriting-blend` shows size 0 in the list view but holds 1.28 GB; the list view "size" of the other items is smaller than the byte sums above.

### Model instances (22 on 8 model pages)

| Model page | Instance (framework/slug/version) | Bytes | GB | Files | Latest file date | Kaggle licence |
|---|---|---|---|---|---|---|
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p6/1 | 167,003,579,601 | 167.00 | 29 | 2026-11-25 | Other (specified in description) |
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p7/2 | 25,043,995,412 | 25.04 | 18 | 2026-11-25 | Other (specified in description) |
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p2/1 | 167,003,579,601 | 167.00 | 29 | 2026-11-25 | Other (specified in description) |
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p0/1 | 161,993,579,105 | 161.99 | 30 | 2026-11-25 | Other (specified in description) |
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p3/1 | 166,580,169,727 | 166.58 | 29 | 2026-11-25 | Other (specified in description) |
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p5/1 | 167,003,579,601 | 167.00 | 29 | 2026-11-25 | Other (specified in description) |
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p1/1 | 167,003,579,601 | 167.00 | 29 | 2026-11-25 | Other (specified in description) |
| [andy2709/kimi-k3-int3-t4](https://www.kaggle.com/models/andy2709/kimi-k3-int3-t4) | PyTorch/int3-t4-p4/1 | 167,003,579,601 | 167.00 | 29 | 2026-11-25 | Other (specified in description) |
| [alexchilton/llama-3-1-8b-base](https://www.kaggle.com/models/alexchilton/llama-3-1-8b-base) | Transformers/default/1 | 16,069,770,769 | 16.07 | 13 | 2026-10-24 | Other (specified in description) |
| [jagatkiran/microsoft-phi-4](https://www.kaggle.com/models/jagatkiran/microsoft-phi-4) | Transformers/nyxkrage-uploaded/1 | 29,324,277,872 | 29.32 | 18 | 2024-12-18 | Other (specified in description) |
| [rameshln/ntl-glm53-int4-store](https://www.kaggle.com/models/rameshln/ntl-glm53-int4-store) | PyTorch/int4-g64-p4/1 | 74,114,306,140 | 74.11 | 14 | 2026-11-18 | Other (specified in description) |
| [rameshln/ntl-glm53-int4-store](https://www.kaggle.com/models/rameshln/ntl-glm53-int4-store) | PyTorch/int4-g64-p3/1 | 74,133,443,676 | 74.13 | 14 | 2026-11-18 | Other (specified in description) |
| [rameshln/ntl-glm53-int4-store](https://www.kaggle.com/models/rameshln/ntl-glm53-int4-store) | PyTorch/int4-g64-p6/1 | 74,114,306,140 | 74.11 | 14 | 2026-11-17 | Other (specified in description) |
| [rameshln/ntl-glm53-int4-store](https://www.kaggle.com/models/rameshln/ntl-glm53-int4-store) | PyTorch/int4-g64-p1/1 | 63,238,314,652 | 63.24 | 22 | 2026-11-17 | Other (specified in description) |
| [rameshln/ntl-glm53-int4-store](https://www.kaggle.com/models/rameshln/ntl-glm53-int4-store) | PyTorch/int4-g64-p5/1 | 74,114,306,140 | 74.11 | 14 | 2026-11-18 | Other (specified in description) |
| [rameshln/ntl-glm53-int4-store](https://www.kaggle.com/models/rameshln/ntl-glm53-int4-store) | PyTorch/int4-g64-p2/1 | 74,114,306,140 | 74.11 | 14 | 2026-11-18 | Other (specified in description) |
| [naotaka1128/ntl-gemma4-31b-text-nf4](https://www.kaggle.com/models/naotaka1128/ntl-gemma4-31b-text-nf4) | Transformers/default/1 | 17,962,772,723 | 17.96 | 22 | 2026-12-24 | Apache 2.0 |
| [qwen-lm/qwen-3](https://www.kaggle.com/models/qwen-lm/qwen-3) | Transformers/14b-base/1 | 29,548,195,881 | 29.55 | 16 | 2025-04-28 | Apache 2.0 |
| [qwen-lm/qwen-3](https://www.kaggle.com/models/qwen-lm/qwen-3) | Transformers/8b-base/1 | 16,393,043,378 | 16.39 | 13 | 2025-04-28 | Apache 2.0 |
| [qwen-lm/qwen-3](https://www.kaggle.com/models/qwen-lm/qwen-3) | Transformers/4b-base/1 | 8,056,508,540 | 8.06 | 11 | 2025-04-28 | Apache 2.0 |
| [qwen-lm/qwen-3-embedding](https://www.kaggle.com/models/qwen-lm/qwen-3-embedding) | Transformers/8b/1 | 15,150,557,397 | 15.15 | 12 | 2025-06-06 | Apache 2.0 |
| [qwen-lm/qwen2.5](https://www.kaggle.com/models/qwen-lm/qwen2.5) | Transformers/14b/1 | 29,551,686,396 | 29.55 | 18 | 2024-11-14 | Apache 2.0 |

Model page totals (GB): andy2709/kimi-k3-int3-t4 1188.64, rameshln/ntl-glm53-int4-store 433.83, alexchilton/llama-3-1-8b-base 16.07, jagatkiran/microsoft-phi-4 29.32, naotaka1128/ntl-gemma4-31b-text-nf4 17.96, qwen-lm/qwen-3 54.00, qwen-lm/qwen-3-embedding 15.15, qwen-lm/qwen2.5 29.55.
Model pages were all public. Only `qwen-lm/*` is an official owner. Kaggle model pages have no "last updated" field in the CLI; the date column is the newest file creation date of the pinned version. The version pin matters: p7 of Kimi is version 2, all other instances version 1.

### Kernel source (1)

| Kernel | Owner | Last run | Visibility | Size | Licence |
|---|---|---|---|---|---|
| [estopadilla/ntl-glm-prefix-ab](https://www.kaggle.com/code/estopadilla/ntl-glm-prefix-ab) | José Padilla, third party (21 votes) | 2026-11-15 11:29 UTC | public (anonymous pull 200) | about 0.76 GB of outputs (13 MB features/scores/logs and the 744 MB `ntl-bin` per the PRI-29 audit; the CLI file listing returns stub sizes under 1 KB, so not independently re-measured) | not exposed by the CLI; Kaggle notebook default Apache 2.0 assumed |

Totals: datasets 563.81 GB (23), models 1,784.52 GB (22 instances), kernel about 0.76 GB, **about 2,349 GB**. Only about 39.5 GB (13 datasets) plus the 18 GB Gemma model is below 25 GB per item and permissively licensed; the rest is far beyond the 59 GB local disk and any Kaggle private quota.

### Likely to disappear vs stable

- **Stable:** `qwen-lm/qwen-3` (4b, 8b, 14b base), `qwen-lm/qwen-3-embedding`, `qwen-lm/qwen2.5` (official Qwen org pages, 98.7 GB, no mirror needed).
- **High risk (single individual owner, can delete or privatise any time):** all other datasets and models. Highest impact if lost: the Kimi K3 INT3 model (1,189 GB, nobody can re-create it on Kaggle quickly), the GLM int4 store (434 GB), the three jinghengwu GGUF sets (395 GB), the OLMo assets (107 GB), the stupidxie Bi-Cluster checkpoints (4.3 GB, which the readers need), the pipeline-weights and nischaydnk shards (about 19 GB). Precedent from our own README: the `jamesliebel` GLM mirrors were emptied on Nov 30.
- The Kaggle API lists no version history, so a deletion shows only as a 404/403 at mount time. Pinning versions (model instance version numbers above) protects against edits, not deletion.

## Part 2: licences

Competition rules (fetched with `competitions pages list --page-name rules`): section 2.6 External data and tools: external data and models are acceptable unless prohibited by the host, must be publicly available and equally accessible at no cost, or satisfy a "reasonable cost" test. Code Requirements page: GPU notebook at most 9 h, internet off, "Freely & publicly available external data is allowed, including pre-trained models", output `submission.parquet`. Winner licence: CC-BY 4.0 / an OSI-approved licence for the submission and source code (2.5.a.1); inputs or pretrained models "with an incompatible license" are exempt from that (2.5.a.3). Foundational rule 5.d: no private sharing of code or data outside the team. Data access/use licence of the competition data: CC BY-SA 4.0. No rule names a model whitelist.

"Allowed for competition use" below means use as an attached input in our notebook; it is a reading of the Kaggle metadata and cards, not legal advice.

### Datasets

| Dataset | Kaggle licence | Allowed (use) | Copy / mirror | Reasoning |
|---|---|---|---|---|
| teddybrown414/glm53-user-prefix-likelihood-ntl-train | Attribution 4.0 International (CC BY 4.0) | yes | yes | CC BY 4.0: copy allowed with attribution. |
| chesteryuan/mistral-small-24b-base-2501-nf4 | apache-2.0 | yes | yes | Apache 2.0; upstream mistralai/Mistral-Small-24B-Base-2501 is Apache 2.0 (HF card checked). |
| lightningv08/ntl-olmo2-native24-final-inference-assets | other | unclear | no (unclear) | Licence "other", no text; README on the page does not state terms. Contains derived model assets (OLMo-2 and others). Do not copy. |
| siddhantrajhans/name-that-llm-pipeline-code | apache-2.0 | yes | yes | Apache 2.0. |
| siddhantrajhans/name-that-llm-pipeline-weights | apache-2.0 | yes | yes | Apache 2.0 (calibration weights). |
| sanpier/ntl-classlm-gpt4 | apache-2.0 | yes | provisional | Apache 2.0 (stated); upstream data of the class LM not checked, so the mirror is provisional. |
| harshitakumari256/ntl-flash-pair-archive | CC-BY-SA-4.0 | unclear | no (unclear) | CC BY-SA 4.0 share-alike: a copy must carry the same licence; conflicts with a CC-BY winner licence plan. Tiny, so low cost, but flagged. Owned by the author of notebook B. |
| nuridudak/ntl-q14-lora-v4 | other | unclear | no (unclear) | Licence "other" with no text; staff did not answer the forum question (per kaggle_fork README). Do not copy. |
| lumibee/ntl-prefixb-full-115 | CC0-1.0 | yes | yes | CC0. |
| emilianoneosephiroth/ntl-qwen3-14b-pair-adapters | unknown | unclear | no (unclear) | Licence "unknown" (not set). Pair reader is not run by notebook B. Do not copy; consider removing it from the attached sources. |
| nishantdahal/ntl-handwriting-blend | CC-BY-SA-4.0 | unclear | no (unclear) | CC BY-SA 4.0 share-alike; Kaggle lists size 0 but 15 files / 1.28 GB are present. Do not copy. |
| dhruvtibarewal/nlm-l24-adapters-v5 | MIT | yes | yes | MIT. |
| stupidxie/ntl-v24-assets | CC0-1.0 | yes | yes | CC0. |
| nischaydnk/ntl-27b-adapters-pub | CC0-1.0 | yes | yes | CC0. |
| nischaydnk/ntl-27b-nf4-shard1 | apache-2.0 | yes | provisional | Apache 2.0 as stated; the page description is empty and the upstream base model of the 27B NF4 shards is not named (unverified). **Provisional**: use allowed on the stated licence, mirror marked provisional. |
| nischaydnk/ntl-27b-nf4-shard2 | apache-2.0 | yes | provisional | as shard1. |
| nischaydnk/ntl-27b-nf4-shard3 | apache-2.0 | yes | provisional | as shard1. |
| nischaydnk/ntl-27b-nf4-shard4 | apache-2.0 | yes | provisional | as shard1. |
| harshitakumari256/ntl-atlas-bundle | CC-BY-SA-4.0 | unclear | no (unclear) | CC BY-SA 4.0 share-alike (see flash-pair-archive). Owned by the author of notebook B. |
| jinghengwu/ntl-flash-iq3xxs-segs | unknown | unclear | no (unclear) | Licence "unknown"; contents are GLM/flash weights whose upstream (Z.AI GLM licence) applies. 117 GB, not copyable here anyway. |
| jinghengwu/ntl-glm53-iq3xxs-segs-a | unknown | unclear | no (unclear) | as above, 145 GB. |
| jinghengwu/ntl-glm53-iq3xxs-segs-b | unknown | unclear | no (unclear) | as above, 133 GB. |
| takasuh168/qwen38-27b-nf4-name-that-llm | unknown | unclear | no (unclear) | Licence "unknown". Upstream base not named. Do not copy. |

### Models

| Model page | Kaggle licence | Upstream licence | Allowed | Reasoning |
|---|---|---|---|---|
| andy2709/kimi-k3-int3-t4 | Other (specified in description): Kimi K3 License (text in description) | HF moonshotai/Kimi-K3 licence "other" (Kimi K3 License) | yes (use); copy: terms allow but impractical | The licence text pasted in the description grants use, copy, modify, distribute with notice kept; extra terms for "Model as a Service" businesses over 20 M USD revenue and for commercial products over 100 M users. Fine for competition use. Not an OSI licence, so winner obligations 2.5.a.3 (incompatible pretrained model exemption) would apply. 1,189 GB: cannot be mirrored. |
| rameshln/ntl-glm53-int4-store | Other (specified in description): GLM-5.3 License (Z.AI), LICENSE included unchanged | HF zai-org/GLM-5.3 licence "other" (glm-5.3) | unclear | Licence text was not read (it is the LICENSE file inside the instance, 74 GB parts). Terms of redistribution of a quantised derivative unverified. 434 GB: cannot be mirrored. |
| alexchilton/llama-3-1-8b-base | Other: Llama 3.1 Community License | meta-llama/Llama-3.1-8B, Llama 3.1 Community License | yes (use); copy only with conditions | Redistribution is allowed only with the licence and AUP included and "Built with Llama" naming; not OSI. Third-party copy already exists. Not mirrored here (conditions to honour, no need). |
| jagatkiran/microsoft-phi-4 | Other: description says "license: other, license_name: msrla" | HF microsoft/phi-4 is MIT | unclear | Uploader labels the copy MSRLA (a Microsoft research licence) while the upstream card says MIT; the upload is an old NyxKrage re-upload. Resolve before relying on it; not mirrored. |
| naotaka1128/ntl-gemma4-31b-text-nf4 | Apache 2.0 | HF google/gemma-4-31B licence apache-2.0 (checked), revision 5bbc2fb1c1b2 matches the uploader note | yes | Apache 2.0 upstream and on the Kaggle page; a quantised derivative is fine under Apache 2.0. |
| qwen-lm/qwen-3 | Apache 2.0 | Qwen3 base models Apache 2.0 (HF Qwen/Qwen3-14B-Base card checked) | yes | Official Qwen organisation page. |
| qwen-lm/qwen-3-embedding | Apache 2.0 | Apache 2.0 | yes | Official. |
| qwen-lm/qwen2.5 | Apache 2.0 (14B) | Qwen2.5-14B Apache 2.0 (page: all except 3B and 72B) | yes | Official. |

Kernel source `estopadilla/ntl-glm-prefix-ab`: licence not visible through the CLI; the outputs embed GLM-5.3 features and a segment runner, so the GLM-5.3 licence also applies. Unclear, not copied.

**Redistribution flags:** no input states "no redistribution". Share-alike (copy only under CC BY-SA 4.0): `nishantdahal/ntl-handwriting-blend`, `harshitakumari256/ntl-atlas-bundle`, `harshitakumari256/ntl-flash-pair-archive`. No licence text at all (copy not allowed by default): `nuridudak/ntl-q14-lora-v4`, `lightningv08/ntl-olmo2-native24-final-inference-assets`, `emilianoneosephiroth/ntl-qwen3-14b-pair-adapters`, `jinghengwu/*` (3), `takasuh168/qwen38-27b-nf4-name-that-llm`. Conditions on copying: Llama 3.1 Community License, Kimi K3 License, GLM-5.3 License.

## Part 3: mirror feasibility

**Kaggle limits.** The official docs pages (kaggle.com/docs/datasets, /models, /notebooks) are client-rendered and could not be read by the CLI, curl or a fetch tool, so the numbers below are not read from the primary source:

| Limit | Value | Status |
|---|---|---|
| Private dataset quota per account | 100 GB in older book sources, 200 GB in a docs snapshot found by search; staff say only private data is capped, public is not | **unverified**; the CLI has no quota command for storage, the account page in the browser shows usage |
| Size of one dataset | 100 to 200 GB by the same sources, measured uncompressed | **unverified**; public datasets of 117 to 145 GB exist (jinghengwu), so the per-dataset cap is at least that for those owners |
| Model instance size | Kimi K3 was split into 8 instances of 162 to 167 GB "because Kaggle limits instance size" (its own description) | observed, exact cap unknown |
| Notebook `/kaggle/working` output | about 20 GB in common knowledge | **unverified** here |
| pbirring private storage in use | about 0.16 GB before this work (`ntl-pri12-pool` 153 MB, `ntl-refit-head` 12 MB) plus the mirrors below | measured through `datasets list -m` |

**Local disk:** 59 GB free at the start (ceiling 25 GB per download set by the task; a zip plus its extracted copy needs about 2x, so the practical ceiling is about 25 GB per item). Fits locally: every item below 25 GB (13 datasets in the mirror list plus `naotaka1128` Gemma, 18 GB). Does not fit: Kimi K3 (1,189 GB), GLM int4 store (434 GB), jinghengwu x3 (395 GB), OLMo assets (107 GB), phi-4 (29 GB), Qwen3 14b-base and qwen2.5 14b (about 29.5 GB each), Llama 3.1 8B (16 GB fits but is not copied for licence conditions). These can only be pinned.

**Methods compared**

| Method | How | Pros | Cons | Verdict |
|---|---|---|---|---|
| (a) download, then `datasets create` / `models create` as private under pbirring | `kaggle datasets download --unzip`, sha256, `datasets create --dir-mode zip`, check the Kaggle file listing against the source listing | works today (12 datasets done), byte-exact check by name and size, no GPU quota, scriptable | limited by local disk (about 25 GB per item), slow (observed 4 to 30 MB/s each way), counts against private storage quota (unknown, 100 to 200 GB) | **recommended** for permissive items below 25 GB |
| (b) a Kaggle notebook attaches the input and re-saves it as a dataset | CPU notebook copies `/kaggle/input/...` to `/kaggle/working`, then "save output as dataset" | no local disk or bandwidth, fast | output cap (about 20 GB, unverified), the CLI cannot turn a kernel output into a dataset, so a browser step is needed; the notebook must stay private; not scriptable by us | not used; only useful for 20 to 25 GB items, none needed |
| (c) no mirror, pin versions only | keep the original attachment; record owner, version, hash | no storage, no licence question, only way for the big inputs | does not protect against deletion or going private; the Kaggle API shows no version history | **required** for everything over 25 GB or with unclear licence |

**Recommendation.** Mirror only the 13 permissive datasets (39.5 GB) and the Gemma NF4 model; pin all others. Done: 12 datasets (26.7 GB). Not done: `chesteryuan/mistral-small-24b-base-2501-nf4` and the Gemma NF4 model (naotaka1128), because the network stalled: one Mistral upload ran 3.5 h at about 11 kB/s and was killed, the retry downloaded 225 MB in 25 min,. They can be retried with the same script when the connection is healthy; nothing partial was created on Kaggle (`datasets list -m` shows no mistral mirror). Because the competition requires external data to be publicly accessible, keep the original attachments in `kernel-metadata.json` for any scored submission unless the team accepts a private-mirror risk; use the mirrors as a fallback if the original disappears (open question 1). A mirror also has to be re-checked against the source sha256 before use.

### Mirror status (pbirring, private, byte-identical)

Naming: `pbirring/ntl-mirror-<source slug without a leading "ntl-">`. Date is the upload date (UTC); it is later than the 2026-12-29 survey date above. Rows marked *provisional* have a stated permissive licence but an unverified upstream (nf4 shards) or unchecked upstream data (classlm-gpt4); treat them as fallbacks only. "Source version" is the source `lastUpdated` timestamp (the Kaggle CLI exposes no dataset version number). Verified by file count and byte sum against the Kaggle file listing of the mirror after upload, plus an anonymous API check (403 = private). Per-file sha256 is in `docs/rebase_inputs_sha256.txt`; the manifest hash below is the sha256 of that dataset's sorted `sha256  name` lines.

| Source | Mirror | Source version (lastUpdated) | Licence copied | Files | Bytes | Manifest sha256 | Date | Verified |
|---|---|---|---|---|---|---|---|---|
| [lumibee/ntl-prefixb-full-115](https://www.kaggle.com/datasets/lumibee/ntl-prefixb-full-115) | `pbirring/ntl-mirror-prefixb-full-115` | 2026-11-24T00:22:17.033000 | CC0-1.0 | 4 | 2,737,537 | `a7241cfe063791b3...` | 2026-12-30 | yes |
| [teddybrown414/glm53-user-prefix-likelihood-ntl-train](https://www.kaggle.com/datasets/teddybrown414/glm53-user-prefix-likelihood-ntl-train) | `pbirring/ntl-mirror-glm53-user-prefix-likelihood-ntl-train` | 2026-11-23T07:40:24.703000 | Attribution 4.0 International (CC BY 4.0) | 7 | 14,173,057 | `a12354dcbd595570...` | 2026-12-30 | yes |
| [siddhantrajhans/name-that-llm-pipeline-code](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-code) | `pbirring/ntl-mirror-name-that-llm-pipeline-code` | 2026-12-12T07:38:55.967000 | apache-2.0 | 108 | 48,822,145 | `f37562759c545a2a...` | 2026-12-30 | yes |
| [sanpier/ntl-classlm-gpt4](https://www.kaggle.com/datasets/sanpier/ntl-classlm-gpt4) | `pbirring/ntl-mirror-classlm-gpt4` (provisional) | 2026-12-11T01:56:19.967000 | apache-2.0 | 3 | 132,199,627 | `cd3d08b7a737971b...` | 2026-12-30 | yes |
| [nischaydnk/ntl-27b-adapters-pub](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-adapters-pub) | `pbirring/ntl-mirror-27b-adapters-pub` | 2026-11-09T18:06:33.700000 | CC0-1.0 | 6 | 701,332,038 | `5607eaa690033192...` | 2026-12-30 | yes |
| [dhruvtibarewal/nlm-l24-adapters-v5](https://www.kaggle.com/datasets/dhruvtibarewal/nlm-l24-adapters-v5) | `pbirring/ntl-mirror-nlm-l24-adapters-v5` | 2026-10-25T04:45:56.100000 | MIT | 54 | 2,591,835,972 | `ccb3c03589446e8c...` | 2026-12-30 | yes |
| [siddhantrajhans/name-that-llm-pipeline-weights](https://www.kaggle.com/datasets/siddhantrajhans/name-that-llm-pipeline-weights) | `pbirring/ntl-mirror-name-that-llm-pipeline-weights` | 2026-12-12T07:40:08.403000 | apache-2.0 | 16 | 3,835,158,872 | `9af0cbea57ac7946...` | 2026-12-30 | yes |
| [stupidxie/ntl-v24-assets](https://www.kaggle.com/datasets/stupidxie/ntl-v24-assets) | `pbirring/ntl-mirror-v24-assets` | 2026-12-04T09:35:03.260000 | CC0-1.0 | 46 | 4,250,604,486 | `4680ec8df16a686b...` | 2026-12-30 | yes |
| [nischaydnk/ntl-27b-nf4-shard1](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard1) | `pbirring/ntl-mirror-27b-nf4-shard1` (provisional) | 2026-11-08T12:10:26.697000 | apache-2.0 | 1 | 3,967,729,345 | `af4360a46913f685...` | 2026-12-30 | yes |
| [nischaydnk/ntl-27b-nf4-shard2](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard2) | `pbirring/ntl-mirror-27b-nf4-shard2` (provisional) | 2026-11-08T12:12:21.810000 | apache-2.0 | 1 | 3,973,498,935 | `b4d788c67faf9c4c...` | 2026-12-30 | yes |
| [nischaydnk/ntl-27b-nf4-shard3](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard3) | `pbirring/ntl-mirror-27b-nf4-shard3` (provisional) | 2026-11-08T12:17:49.750000 | apache-2.0 | 1 | 3,992,447,327 | `1bbbece021bc0d3e...` | 2026-12-30 | yes |
| [nischaydnk/ntl-27b-nf4-shard4](https://www.kaggle.com/datasets/nischaydnk/ntl-27b-nf4-shard4) | `pbirring/ntl-mirror-27b-nf4-shard4` (provisional) | 2026-11-08T12:23:07.177000 | apache-2.0 | 1 | 3,177,373,561 | `d72c1028a02cc12f...` | 2026-12-30 | yes |

Not mirrored: `chesteryuan/mistral-small-24b-base-2501-nf4`: transfer too slow on this network (about 11 kB/s measured on the upload; the retry downloaded 225 MB in 25 min); original stays attached; Apache 2.0, third-party, 12.83 GB (11.95 GiB). No partial dataset exists on pbirring (checked with `datasets list -m`). Not retried. `naotaka1128/ntl-gemma4-31b-text-nf4` (model, Apache 2.0, 18 GB): not attempted, same network reason.

Notes: (1) `sanpier/ntl-classlm-gpt4` also carries a `dataset-metadata.json` (678 B) that is Kaggle metadata, which the CLI cannot upload as a data file; the 3 data files match, and the hash manifest lists those 3 files only (`dataset-metadata.json` was removed from `rebase_inputs_sha256.txt`, which now has 248 lines). (2) Not mirrored and why: see the licence table (unclear/share-alike/unknown), size (over 25 GB), or stable owner (qwen-lm). (3) Content was never modified; files are uploaded as downloaded with `--dir-mode zip` (Kaggle unpacks to the same relative paths, confirmed by the listing match).

## Part 4: runtime and quota

### 9 h limit and the 8 h 30 stop (verified from the notebook source)

- Limit: Code Requirements page, "GPU Notebook <= 9 hours run-time", internet off (`competitions pages list --page-name "Code Requirements"`).
- Notebook B implements its own stop in the last code cell (cell 56, `guard()`): `LIMIT = 8*3600+30*60` = 30,600 s. `NOTEBOOK_STARTED = time.monotonic()` is set in cell 4 (the first code cell), so the 30 min of slack to 9 h also has to cover Kaggle boot and mount time before the first cell. `guard` starts `stage_worker.py` in a new process group; at the deadline it sends SIGKILL to the group, waits up to 6 s, then scans `*.ready` checkpoint files newest first (`sorted(..., reverse=True)`), re-validates each with `validate_submission` (id order, columns, labels) and restores the first valid one to `/kaggle/working/submission.parquet`. It prints a "Recovery report" with `limit`, `timeout`, `stage` and `seconds`, and cell 57 writes `variant-proof.json`. The ATLAS notebook A has the same guard (its cell 54).
- Stages kept (checkpoint tags written only after a stage completes, by `_ntl_checkpoint` in `stage_worker.py`): `00_cpu` (TF-IDF + LinearSVC fallback, 12 s), `01_base` (four Bi-Cluster readers + blend + sinkhorn), `02_glm`, `03_prefix`, `04_kimi`, `05_gpt`, `06_atlas`, `07_flash`, `08_sibling`. The newest tag wins, so a kill during `05_gpt` returns `04_kimi`. The pair reader is not run. The kill happens inside a stage, so work of the stage in progress is lost, and a kill before `01_base` would return the weak CPU fallback.
- Preview vs scored run: the notebook switches on `KAGGLE_IS_COMPETITION_RERUN` and on an exact match of the 3 public test rows. The public "Run" and "Commit" only run the preview branch.

### Stage timings: what exists and what does not

The public logs (`kaggle kernels logs`) of B (560 s, last stage `00_cpu`) and A (854 s) are the **3-row preview**; they contain no scored-run stage times. The only real timing in them is model load and a 53-row smoke test per large reader:

| Preview log item | B (equal class balance) | A (ATLAS V9) |
|---|---|---|
| Mounts verified | 27.7 s | n/a |
| Mistral 24B NF4: copy / load / smoke | 11.9 GiB in 47 s (263 MB/s) / 196 s / 244 s, 495 tok/s | load 176 s, smoke 228 s, 479 tok/s |
| Gemma-4 31B NF4: copy / load / smoke | 16.7 GiB in 108 s (159 MB/s) / 236 s / 284 s, 235 tok/s | load 519 s, smoke 570 s, 230 tok/s |
| Total session | 577 s | 854 s |

Gemma load differs by 2.2x between the two runs on the same notebook family, so host variance is large.

Best real evidence for the scored-run timeline comes from our own fork of the 0.769 notebook (same GLM, Kimi and flash code lineage), not from B itself: its hidden-test rerun finished at most 7 h 18 min after submission **including queue** (`kaggle_fork/docs/G0_RUN_NOTES.md`); the GLM stage is reached at about 3.1 h and takes about 4,100 to 5,000 s on a 4,000-row stand-in; Kimi takes about 1.0 h (`docs/RUNTIME.md`). The resulting estimate, **not measured for B**:

| Stage (checkpoint) | Estimated finish after start | Basis |
|---|---|---|
| mounts + CPU fallback (`00_cpu`) | under 1 min | preview log |
| four readers + sinkhorn (`01_base`) | about 3.1 to 3.6 h | fork reached GLM at 3.1 h with three readers; B adds Gemma 31B (about 0.2 to 0.5 h load alone) and drops the pair reader |
| GLM streamed + flash IQ3 (`02_glm`) | about 4.6 to 5.1 h | +4,100 to 5,000 s |
| prefix scores (`03_prefix`) | small | CPU/likelihood features from a dataset |
| Kimi review (`04_kimi`) | about 5.6 to 6.1 h | +about 1.0 h |
| GPT class LM, ATLAS, Flash, sibling (`05` to `08`) | about 6.5 to 8 h | fork total at most 7.3 h; B adds up to 6 replies per prompt and the Kimi paired review, so slack is smaller |

Margin: the 8 h 30 stop leaves about 0.5 to 2 h over this estimate (only 30 min at the high end, 8 h finish), and 9 h leaves 30 min more. The high end decides whether `07_flash` and `08_sibling` survive. Expected loser if the stop fires: `08_sibling`, then `07_flash`. Per-stage numbers for B itself are open (open question 3).

### Weekly GPU quota

- `kaggle quota` now (2026-12-29 19:40 local): GPU 17.43 h used, 12.57 h remaining, total 30.00 h, TPU 0 of 20 h, both refresh 2027-01-02 00:00 UTC. (the earlier reading in `docs/REBASE.md` was 62,295 s = 17.30 h, so another 0.13 h was billed to the account in between: a running or finished kernel of ours.) A full scored run is about 7 h, so about 5 h would remain after one run in this window; the next window starts 2027-01-02.
- Does a submission rerun (hidden-data scoring run) count against that quota? **Settled by later runs: no.** `kaggle quota` read 19.44 h used both before and after the hidden-data reruns, so the reruns did not bill the quota. The evidence below was gathered before those runs and is kept for context. Evidence found: a Kaggle forum thread "How to save GPU quota when making a submission" (kaggle.com/general/442990), seen only as a search-result summary because the page is client-rendered: submitting triggers two events, saving a new version (may count) and re-running that version to score (does not count). A bug thread (discussions/product-feedback/547904) says staff described the submission rerun and the saved version as two separate runs and one rerun kept consuming quota after scoring failed. A 2026 third-party guide says it is not stated. No primary Kaggle doc was readable, and our one earlier rerun (Dec 24) fell in the previous quota window, so it cannot be measured now. No GPU test notebook was run: it could only show that a normal save-and-run bills, which is already known, and cannot reproduce a rerun without a submission (not allowed here). Verification was done as planned: `kaggle quota` read before a submission started and after its scoring finished (delta 0.00 h).
- Also: the commit (save) run of notebook B is the 3-row preview (about 10 min), so a submission costs about 0.2 h of quota for the save plus nothing for the scoring rerun.

## Open questions

1. **Private mirror vs rules.** Competition rules require external data to be publicly available and equally accessible, and forbid private sharing outside the team. Are private mirrors acceptable as attached inputs for a scored submission? Decision for the team or a host question on the forum. Until answered, keep the original public attachments in the submission and treat the mirrors as a disaster-recovery fallback.
2. **Kaggle private storage quota** for pbirring is not verified from a primary source (docs not readable by the CLI). Check the account page in a browser; the 12 mirrors use 26.7 GB.
3. **Real per-stage timings of notebook B**: only a scored run (or an instrumented fork run on a stand-in) can give them; the stand-in route of `docs/RUNTIME.md` applies.
4. **Hidden-rerun quota billing**: resolved, no billing (19.44 h before and after).
5. **Unclear licences** to resolve or drop from the attached list: `nuridudak/ntl-q14-lora-v4`, `lightningv08/ntl-olmo2-native24-final-inference-assets`, `emilianoneosephiroth/ntl-qwen3-14b-pair-adapters` (not even run by notebook B), `jinghengwu/*`, `takasuh168/qwen38-27b-nf4-name-that-llm`, the three CC BY-SA sets, phi-4 (MSRLA label vs MIT upstream), GLM-5.3 licence text (not read), the `nischaydnk` 27B shards' upstream base model (still unverified; the page description is empty), the upstream data of `sanpier/ntl-classlm-gpt4`, kernel `estopadilla/ntl-glm-prefix-ab`.
6. **Version pins.** Which dataset versions did the 0.783 run use? The CLI shows no dataset version numbers; the mirrors fix the content as of their upload on 2026-12-30.
