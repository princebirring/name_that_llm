# Runtime engineering, first pass (PRI-27)

Stacked on PR #8. Nothing in `kaggle_fork/` is edited; `tools/runtime_patch.py` writes a patched copy and aborts if any anchor does not match exactly.

## What is here

| Path | Purpose |
|---|---|
| `tools/runtime_patch.py --timing` | passive timing lines (`/kaggle/working/tlog.jsonl`, flushed per line, no GPU sync, never raises) inside the GLM stage: INT4 load, per layer, final head, store close, save; IQ3 flash per segment (model load vs scoring); token prep; features and fit |
| `tools/runtime_patch.py --guard` | clock guard before the GLM stage: skipped through the fork's own `V1_ENABLED = False` path if the notebook is past 6.0 h (`NTL_GLM_LATEST_START_H`). A normal run reaches GLM at about 3.1 h, so it never fires. A second guard (`kimi`, 6.8 h, `NTL_KIMI_LATEST_START_H`) sits in front of the Kimi-K3 stage (about 1.0 h): past that time `USE_KIMI` is switched off for the stage and the fork's own `disabled` path is used. It is one added line, and a normal run reaches Kimi well before 6.8 h, so it never fires either |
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

`kaggle kernels push` at 17:19:36 UTC; `lastRunTime` 17:19:43 and status RUNNING on the first check. The CLI exposes no separate queue or boot timestamps; the kernel log's first line is at 7.7 s. Queue plus start-up is seconds on Kaggle, and is not a lever.

## Skipped, and why

- Flash `--prefetch` (page-cache warm-up of the next IQ3 segment): wired in the fork but not passed on the paired path, and off by default; it changes memory behaviour on a 29 GB host. Decide after the per-segment load times from the timing run.
- Models mounts for the IQ3 GGUF segments and the Qwen3.8 NF4 base: Models with similar names exist (`yukitake93/ntl-glm53-iq3xxs-segs`, `naotaka1128/ntl-qwen38-27b-nf4-base`) but byte identity with the pinned files and any read-speed gain are unverified; a wrong file changes outputs.
- Copying GGUF segments to /tmp: 400 GB, far beyond the disk.
- Dequantisation, batching, fewer layers or rows: change model work, out of scope.
- Dropping members: needs the PR #9 replay harness.

## Replay CV

No model logic or output-affecting code changed (patches only add log lines and a guard that does not fire in a normal run), so replay CV is unchanged by construction. The timing run's submission is compared with the PR #11 run's.

## Timing run

Kernel `pbirring/ntl-fork-profile` version 3, started 2026-12-25 17:19 UTC, status COMPLETE. It ran in the first quota window, so it does not use the team's quota for the next window. Files fetched with `kaggle kernels output --file-pattern` (tlog.jsonl, report.json, submission.parquet) and summarised with `tools/tlog_report.py`.

| Part | PR #11 run (s) | v3 timing run (s) |
|---|---|---|
| INT4 pass | 1,022 | 1,013 (layers 975, final head 26, embed 8) |
| IQ3 flash pass | 3,936 | 3,030 |
| features and fit | 54 | 48 |
| stage total | 5,013 | 4,093 |

INT4 detail: 78 layers, 431.5 GB read in 530 s of read time, reads waited 3.1 s in total, dequantisation 484 s, slowest layer 14.9 s. Reads are hidden; dequantisation is about half of the layer time.

Flash segments (call = model load + scoring):

| Segment | Load (s) | Score (s) | Call (s) |
|---|---|---|---|
| 1 (L0-8) | 141.7 | 402.9 | 544.6 |
| 2 (L8-16) | 50.6 | 473.5 | 524.1 |
| 3 (L16-24) | 45.0 | 451.4 | 496.4 |
| 4 (L24-32) | 47.2 | 455.5 | 502.7 |
| 5 (L32-40) | 48.4 | 466.9 | 515.3 |
| 6 (L40-45) | 32.7 | 408.5 | 441.2 |

Model load is 366 s of the 3,024 s of segment calls (12%); scoring is the rest. The first segment's load is about 3x the others (cold page cache). Prefetching the next segment could save at most about 230 s of the 366 s, so it is a smaller lever than it looked; it stays off.

The stage is 920 s (18%) shorter than in the PR #11 run, but this is a different run on a different host with no changed model logic, so most of the flash gap is likely host variance rather than the patch (the patch only adds log lines). Treat 4,093 s as the new baseline stage time, not as a saving.

Output check: the v3 submission.parquet (4,000 rows, columns id, model) is identical to the PR #11 run's (`DataFrame.equals` is true, 0 differing ids or labels). The report's GLM blend fields are unchanged in kind (1,243 selected, member mode `int4_512_flash_iq3_pb115`, 3.7% of rows changed).
