# Kaggle fork: "0.769 | Who Wrote It?" (areebbb)

Base notebook for the Name That LLM hackathon (decision D1 in `docs/BEAT_THE_LEADERS_PLAN.md`).

- Source: https://www.kaggle.com/code/areebbb/0-769-who-wrote-it (Apache 2.0 per its credits; Kaggle notebooks default to Apache 2.0, no explicit licence field in metadata).
- Our fork: `pbirring/ntl-fork-who-wrote-it` (private), version 1, unchanged source.
- Files: `ntl_fork_who_wrote_it.ipynb` (source, outputs stripped by Kaggle pull), `kernel-metadata.json` (inputs, GPU, internet off).
- Why this one and not omerfarukmerey's 0.769 original: areebbb's version re-quantizes Mistral Small 24B at load time because Omer's precomputed NF4 copy is no longer available.
- Detail docs: [docs/G0_INPUTS.md](docs/G0_INPUTS.md) (every input with last-updated date, size, licence, mirror plan) and [docs/G0_RUN_NOTES.md](docs/G0_RUN_NOTES.md) (stage times, preview run, final result).

## Reproduction

| Item | Value |
|---|---|
| Submitted | 2026-12-24 17:54 UTC, submission ref 60405465 |
| Public score | **0.762** (published 0.769; within the ±0.002 to 0.006 rerun noise plus ~0.004 title error noted in PRI-4, but 0.007 low) |
| Runtime vs 9 h cap | Hidden-test rerun finished between 00:57 and 01:12 UTC, so at most 7 h 18 min including queue time. Exact in-session time is not exposed by the API; read it from the Kaggle submission page. |
| Cost | $0. Free Kaggle GPU quota only, one submission used. |

## Inputs and licences (all Kaggle licence fields, checked 2026-12-24; all files non-empty)

| Input | Licence | Note |
|---|---|---|
| teddybrown414/glm53-user-prefix-likelihood-ntl-train | CC BY 4.0 | train-derived GLM prefix scores |
| lightningv08/ntl-olmo2-native24-final-inference-assets | other | inference assets, 200k downloads |
| siddhantrajhans/name-that-llm-pipeline-code | Apache 2.0 | streamed GLM/Kimi readers |
| siddhantrajhans/name-that-llm-pipeline-weights | Apache 2.0 | calibration weights |
| sanpier/ntl-classlm-gpt4 | Apache 2.0 | class-tagged GPT LM |
| nuridudak/ntl-q14-lora-v4 | other | **unclear, staff have not answered (D762971)** |
| lumibee/ntl-prefixb-full-115 | CC0 | paired features |
| nishantdahal/ntl-handwriting-blend | CC BY-SA 4.0 | share-alike |
| dhruvtibarewal/nlm-l24-adapters-v5 | MIT | |
| stupidxie/ntl-v24-assets | CC0 | Bi-Cluster checkpoints |
| nischaydnk/ntl-27b-adapters-pub | CC0 | |
| nischaydnk/ntl-27b-nf4-shard1..4 | Apache 2.0 | |
| harshitakumari256/ntl-atlas-bundle | CC BY-SA 4.0 | share-alike |
| jinghengwu/ntl-flash-iq3xxs-segs, ntl-glm53-iq3xxs-segs-a/-b | unknown (set on Kaggle) | GLM weights, Z.AI GLM licence applies |
| takasuh168/qwen38-27b-nf4-name-that-llm | unknown | |
| Kernel source: estopadilla/ntl-glm-prefix-ab (`kernel_sources`) | Apache 2.0 assumed (Kaggle notebook default; the Kaggle CLI/API exposes no licence field, confirm on the kernel page) | public kernel; outputs: GLM-5.3 and flash features/scores CSV/NPZ/logs (13 MB) and `ntl-bin` (744 MB: segment runner, CUDA 13 libs, patch hash); GLM-5.3 model licence applies |
| Models: andy2709/kimi-k3-int3-t4 (8 parts), rameshln/ntl-glm53-int4-store, alexchilton/llama-3-1-8b-base, jagatkiran/microsoft-phi-4, mistral-ai/mistral-small-24b, qwen-lm/qwen-3 and qwen2.5 | model licences (Kimi K3, GLM, Llama, MIT, Apache 2.0, Qwen) | see each model card |

Audit notes:
- No jamesliebel GLM mirrors are used (emptied Nov 30); GLM comes from rameshln INT4 store and jinghengwu originals.
- Winners must license under CC-BY 4.0/OSI; inputs marked "other"/"unknown" and the share-alike items are the licence risk. Plan item PRI-24 keeps a licence-clean variant as a final pick.
- Validation claims: the adapters and feature sets here were trained by third parties, some on full train.csv, so no leaderboard-independent validation can be made from this notebook's own scores. Use replay CV on public OOFs, not these adapters.

## Licence risk inputs (audit: PRI-29; none dropped, keep/drop decided before finals)

| Risk | Inputs (exact slugs) |
|---|---|
| Share-alike (CC BY-SA 4.0) | nishantdahal/ntl-handwriting-blend; harshitakumari256/ntl-atlas-bundle |
| No licence stated ("other", no text) | nuridudak/ntl-q14-lora-v4; lightningv08/ntl-olmo2-native24-final-inference-assets |
| No licence ("unknown") | jinghengwu/ntl-flash-iq3xxs-segs; jinghengwu/ntl-glm53-iq3xxs-segs-a; jinghengwu/ntl-glm53-iq3xxs-segs-b; takasuh168/qwen38-27b-nf4-name-that-llm |
| Unverified model licences | Kimi K3 (andy2709/kimi-k3-int3-t4); GLM-5.3 (rameshln/ntl-glm53-int4-store); terms not yet read from the model cards |

All inputs remain attached in `kernel-metadata.json`. Licence-clean variant: PRI-24.
