# G0 run notes (PRI-26)

Fork of `areebbb/0-769-who-wrote-it` as private kernel `pbirring/ntl-fork-who-wrote-it` (2xT4, internet off). Source and metadata are in `kaggle_fork/` (`ntl_fork_who_wrote_it.ipynb`); the notebook is the upstream source unchanged, with outputs stripped. No G0 instrumentation cell was added, so the pushed source is exactly what was submitted. Inputs and licences are in `G0_INPUTS.md` and `../README.md`.

## Final result (PRI-29)

| Item | Result |
|---|---|
| Fork | `pbirring/ntl-fork-who-wrote-it` v1, private, source unchanged |
| Competition submission 60405465, 2026-12-24 17:54 UTC | Public score **0.762** (published 0.769). Acceptance needs at least 0.760: met |
| Hidden-test rerun | Done by 01:12 UTC on 2026-12-25, so at most 7 h 18 min including queue time, within the 9 h cap. Exact session time is not exposed by the API |
| Cost | $0, free quota, 1 submission used |

Earlier state (2026-12-24): preview run COMPLETE (689 s), submission PENDING.

## Wall time per stage (preview run, 3 visible rows)

Taken from the kernel log. Total session time was 689 s. In preview mode the notebook only runs a smoke test per reader on 53 train rows, so these times are load and smoke times, not full-test times.

| Stage | Seconds |
|---|---|
| Phi-4 + LoRA: load / smoke total | 88 / 131 |
| Qwen3-14B + LoRA: load / smoke total | 93 / 120 |
| Mistral Small 24B (NF4) + LoRA: load / smoke total | 331 / 368 |
| Notebook conversion at the end | about 4 |

Smoke accuracy on 53 train rows: Phi-4 0.849, Qwen3-14B 0.887, Mistral 0.887.

## Still open

- Full-run wall time per stage for the GLM, Kimi, OLMo, atlas and blend stages: not exposed by the API, not estimated here. Read the exact time from the Kaggle submission page.
- CUDA assert, mount-glob check and first-read timing are not instrumented.
- Remaining weekly GPU quota: not readable through the Kaggle CLI.
- Mirroring: nothing mirrored yet. Flagged no-licence inputs (`nuridudak/ntl-q14-lora-v4`, `lightningv08/...assets`, `jinghengwu/*`, `takasuh168/*`) are never mirrored.
