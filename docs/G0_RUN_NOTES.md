# G0 run notes (PRI-26)

Fork of `areebbb/0-769-who-wrote-it` as private kernel `pbirring/ntl-fork-who-wrote-it` (2xT4, internet off). Source and metadata are in `notebooks/g0_fork/`; the notebook is the upstream source unchanged, with outputs stripped. No G0 instrumentation cell was added, so the pushed source is exactly what was submitted. Inputs and licences are in `docs/G0_INPUTS.md`.

## State on 2026-12-24

| Item | Status |
|---|---|
| Fork | Done, one fork only (`pbirring/ntl-fork-who-wrote-it`) |
| Kernel status (`kaggle kernels status`) | COMPLETE (preview run) |
| Competition submission 60405465, 2026-12-24 17:54 UTC, "fork of areebbb 0.769 who-wrote-it, reproduce" | PENDING, no public score yet |
| Full GPU run | Not started. Needs about 9 h of quota; waiting for approval |

## Wall time per stage (preview run, 3 visible rows)

Taken from the kernel log. Total session time was 689 s. In preview mode the notebook only runs a smoke test per reader on 53 train rows, so these times are load and smoke times, not full-test times.

| Stage | Seconds |
|---|---|
| Phi-4 + LoRA: load / smoke total | 88 / 131 |
| Qwen3-14B + LoRA: load / smoke total | 93 / 120 |
| Mistral Small 24B (NF4) + LoRA: load / smoke total | 331 / 368 |
| Notebook conversion at the end | about 4 |

Smoke accuracy on 53 train rows: Phi-4 0.849, Qwen3-14B 0.887, Mistral 0.887.

## Pending

- Public score of submission 60405465 (still PENDING; the hidden-test rerun decides it). Acceptance needs at least 0.760.
- Full-run wall time per stage for the GLM, Kimi, OLMo, atlas and blend stages. These are unknown and are not estimated here. Acceptance needs 9 h or less on 2xT4.
- CUDA assert, mount-glob check and first-read timing are not instrumented; add them only if a full run is approved.
- Remaining weekly GPU quota: not readable through the Kaggle CLI, pending a check by the owner.
- Mirroring: nothing mirrored yet. Flagged no-licence inputs (`nuridudak/ntl-q14-lora-v4`, `lightningv08/...assets`, `jinghengwu/*`, `takasuh168/*`) are never mirrored.
