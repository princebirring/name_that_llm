# Runtime engineering, first pass (PRI-27)

Stacked on PR #8. Nothing in `kaggle_fork/` is edited; `tools/runtime_patch.py` writes a patched copy and aborts if any anchor does not match exactly.

## What is here

| Path | Purpose |
|---|---|
| `tools/runtime_patch.py --timing` | passive timing lines (`/kaggle/working/tlog.jsonl`, flushed per line, no GPU sync, never raises) inside the GLM stage: INT4 load, per layer, final head, store close, save; IQ3 flash per segment (model load vs scoring); token prep; features and fit |
| `tools/runtime_patch.py --guard` | clock guard before the GLM stage: skipped through the fork's own `V1_ENABLED = False` path if the notebook is past 6.0 h (`NTL_GLM_LATEST_START_H`). A normal run reaches GLM at about 3.1 h, so it never fires |
| `tools/tlog_report.py` | turns `tlog.jsonl` into the stage table |
| `tests/test_runtime_patch.py` | patched files still parse, patches only add lines, anchor mismatch aborts, helper never raises, guard decisions, report arithmetic |

Build: patch first, then PR #11's `tools/instrument_fork.py --standin 4000` on the result.

## Before: GLM stage from the PR #11 run (4,000-row stand-in, 2xT4)

| Part | Seconds | Note |
|---|---|---|
| INT4 pass (1,400 texts) | 1,022 | reads waited 1 s in total at 0.84 GB/s (433 GB read); dequantisation 458 s |
| IQ3 flash pass (6 segments, 1,243 texts) | 3,936 | segments took 706, 692, 653, 657, 667, 556 s; 78% of the stage |
| features and fit | 54 | |
| stage total | 5,013 | |

Kimi in the same log: read wait 3 s, dequantisation 3,027 s of about 3,500 s. Both big stages are compute-bound; the prefetching readers already hide the disk. Kaggle Models mounts or /tmp copies cannot recover much there.

## Startup and queue

`kaggle kernels push` at 17:19:36 UTC; `lastRunTime` 17:19:43 and status RUNNING on the first check. The CLI exposes no separate queue or boot timestamps; the kernel log's first line is at 7.7 s. Queue plus start-up is seconds on this account, and is not a lever.

## Skipped, and why

- Flash `--prefetch` (page-cache warm-up of the next IQ3 segment): wired in the fork but not passed on the paired path, and off by default; it changes memory behaviour on a 29 GB host. Decide after the per-segment load times from the timing run.
- Models mounts for the IQ3 GGUF segments and the Qwen3.8 NF4 base: Models with similar names exist (`yukitake93/ntl-glm53-iq3xxs-segs`, `naotaka1128/ntl-qwen38-27b-nf4-base`) but byte identity with the pinned files and any read-speed gain are unverified; a wrong file changes outputs.
- Copying GGUF segments to /tmp: 400 GB, far beyond the disk.
- Dequantisation, batching, fewer layers or rows: change model work, out of scope.
- Dropping members: needs the PR #9 replay harness.

## Replay CV

No model logic or output-affecting code changed (patches only add log lines and a guard that does not fire in a normal run), so replay CV is unchanged by construction. The timing run's submission is compared with the PR #11 run's.

## Timing run

Kernel `pbirring/ntl-fork-profile` version 3, started 2026-12-25 17:19 UTC. Results to follow in this file.
