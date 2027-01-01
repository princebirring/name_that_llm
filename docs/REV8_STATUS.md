# Rev 8 status: re-base on the 0.783 lineage, what is dropped, what is added, next steps

Date: 2026-12-30. Author: Vivek. For review by Prince.
Scope: docs, plus one patched notebook copy under `kaggle_796/`. Strategy is unchanged from `docs/BEAT_THE_LEADERS_PLAN.md`
(fork a public stack, free compute only). This file supersedes the plan's §0.6 odds, §4.2 compute allocation, and the
status of §5 steps 1, 4, 5 and 6.

Evidence tags as in the plan: **[V]** read from a Kaggle page or our own run, **[R]** reported by others, **[I]** inferred.

## 1. What happened

Team submissions page, 2026-12-30 [V]:

| Submission | What | Public |
|---|---|---|
| `name-that-llm-baseline` v1, v2 | TF-IDF baselines | 0.299, 0.321 |
| `ntl-fork-who-wrote-it` v1 | fork of the 0.769 notebook (G0) | 0.762 |
| `ntl-refit-submit` v1 | refit head, Kimi kept | notebook timeout, no score |
| `ntl-refit-submit` v2 | refit head, Kimi dropped, stage guards | 0.761 |
| `ntl-rebase-equal-class-balance` v1 | `kaggle_rebase/` notebook (copy of harshitakumari256, "Equal Class Balance") | **0.783** |

- **Re-base run.** `kaggle_rebase/` was run on Kaggle (only the notebook `id` in
  `kernel-metadata.json` changed). The 3-row preview run took 14 min 34 s and succeeded; the submitted notebook scored 0.783, as the
  source notebook claims (its page shows Public 0.783, Best 0.783 from V1; versions V1 +2,178 lines, V2 +76 -35; we did not
  inspect that diff) [V].
- **Leaderboard, 2026-12-30 evening (public 40%)** [V]: #1 0.893, #10 0.852, #50 0.822. THE LLMINATI is at rank 1378 with 0.783
  among about 12,342 entries. The public code page lists at least 20 notebooks at 0.785 and one at 0.796.
- **GPU quota.** After the long scoring rerun, the quota page read 00:14 of 30 h, which equals the preview run.
  So the hidden-test rerun did not bill quota [V reading, I conclusion]. One reading; recheck after the next submission.
  This also matches the forum summary cited in `docs/rebase_inputs.md` (saving a version bills, the scoring rerun does not).

## 2. In progress: candidate B, the 0.796 notebook

`areebbb/0-796-six-replies-four-readers`, version 47 (Best Score 0.796 V47; V43 shows 0.785) [V]. Copy and diff notes in
`kaggle_796/README.md`.

- It is V43 (dennis6886's ATLAS Pair Decisions code, about 0.785) plus a last-stage writer model: Qwen3-14B base (NF4) with a
  class-tagged LoRA (originally `chelseathng/ntl-clm14-c1`, CC BY-SA 4.0). The author reports that on 392 held-out passages the writer
  corrected 27 answers and broke 6, and on 373 new ones 23 and 7, and says he expects much less on the leaderboard [R].
- The notebook limit is 8 h 45 min (the 0.783 notebook: 8 h 30) and the writer uses the time left, so a run lasts about
  8 h 41 min, with about 15 minutes to the 9 h cap [I from the code].
- **The adapter dataset was deleted on 2026-12-30**, so the notebook as published no longer runs (preview failed twice at the
  writer stage). We attach a public copy (`azzamradman/ntl-clm14-c1-copy`) and changed one cell so the notebook finds it
  (details in `kaggle_796/README.md`). The copy cannot be compared with the original, so its weights are unverified and the
  0.796 was measured with the original.
- Risks: the 0.796 is the best of 47 public readings (SE about 0.011), so the private score may be closer to 0.785; the thin
  runtime margin; a share-alike adapter of unknown training data that its author withdrew; unverified copy.
- Status: preview with the public copy passed on 2026-12-30 (3 min 31 s; `Writer model check: 28 of 36 replies read`).
  Submission and score: **pending** (status line in `kaggle_796/README.md`).

## 3. No longer required from the plan

| Plan item | Status | Reason |
|---|---|---|
| §5 step 1: fork and reproduce the 0.769 notebook (G0) | Done, superseded | Reproduced at 0.762; the re-base reached 0.783 |
| §5 step 4: Kimi drop and 7.5 h guard patches on the fork (`DROP_KIMI`, `tools/runtime_patch.py` use) | Stopped | v2 scored 0.761 against 0.762 (neutral). The 0.783 notebook has its own 8 h 30 guard with checkpoints, and keeps Kimi |
| §5 step 5: likelihood fusion refit (PRI-13: `kaggle_refit*`, `pbirring/ntl-refit-head`, `scripts/refit_evaluate.py`) | Stopped | On held-out train rows the gain is +0.005 (95% CI -0.009 to +0.019); public 0.761. See `docs/REFIT_RESULTS.md`. No more GPU sessions; keep the code as archive |
| §2.4 and §3.6: pool holdout panel as a veto/gate | No longer a gate | Panel and pool replay both scored pool-distribution rows and gave +0.12 for a change worth about 0 on the public score |
| §4.2: 30 to 40 T4 h reproducing, 27 T4 h dry runs | Reduce | Scoring reruns appear not to bill quota; previews cost about 15 minutes each |
| §4.2: 25 to 45 TPU h for specialists | Deferred, optional | No accepted offline evidence yet (see §5) |
| §0.6: odds (>= 0.80 private 7 to 10%, prize range <= 1%) | Outdated | The board moved: #10 is 0.852, not 0.835. Prize range is out of reach; realistic goal is 0.79 to 0.80 |
| Mirrors (`pbirring/ntl-mirror-*`) as inputs of scored runs | Not used | The rules require publicly accessible external data; mirrors stay a disaster-recovery fallback (`docs/rebase_inputs.md`) |

## 4. Added

1. **Re-base step (done).** Run the current best public lineage under our account. Done for 0.783; candidate B running.
2. **Daily public-notebook scan.** The public lineage moves daily (0.783 to 0.796 in two days). Open the competition Code tab
   sorted by score; before copying a notebook, read its diff, its time limit and its inputs.
3. **New acceptance rule for our own changes.** Replace "replay CV on pool rows plus panel veto" with: a paired gain on
   **held-out train rows grouped by `prompt_id`**, expected at least +0.01, before a submission is spent. A public reading
   alone does not accept a change (SE about 0.011).
4. **Final selection policy.** Select two finals explicitly before the freeze (the page shows 0/2 selected, so Kaggle would
   auto-pick the best public scores). Use two different lineages; at least one with a guard that leaves 30 minutes or more
   to the 9 h cap.
5. **Preview checks.** Read the preview log before every submit: `Exact public format preview: True`, mounts verified, and for
   candidate B the line `Writer model check: N of M replies read`. Note the model copy speed (the Gemma copy ran at
   43 MB/s on one host, against 159 MB/s earlier): a slow host is the usual cause of timeouts.
6. **Account split.** Scored runs use the account with the most quota left; `pbirring` keeps its remaining quota (12.6 h at the Dec 29 reading) for
   experiments.

## 5. Next steps

| When | Step | Owner |
|---|---|---|
| Dec 30 to 31 | Candidate B: submit the version whose preview passed, wait about 8.7 h plus queue; record score and total runtime in `kaggle_796/README.md` | Vivek |
| Dec 31 | Read the GPU quota after that run; repeat the "reruns are not billed" check | Vivek |
| Dec 31 to Jan 2 | If B scores 0.79 or more and finishes with margin, keep it as a final candidate; otherwise keep the 0.783 run. Optionally one more public variant (for example ATLAS Pair Decisions V9, claimed 0.785) for lineage diversity, not for +/-0.002 tweaks | Vivek, Prince |
| Jan 2 | Weekly quota reset (not a constraint any more) | |
| By Jan 5 | Prince reviews this PR; update the plan if the team disagrees | Prince |
| Jan 6 | G2 score and risk review (12:00 UTC). Entry and team-merger deadline 23:59 UTC [V] | Team |
| Jan 6 to 12 | Choose two finals (different lineages, one with 30 minutes or more of margin). Confirm both preview runs are clean. No new code unless it passes rule 3 of §4 | Team |
| Jan 13 23:59 UTC | Internal freeze; final deadline Jan 14 23:59 UTC | Team |

Optional, only with spare time: a within-family specialist (plan §5 step 6) stays the only lever aimed at the 15 BA points
lost within families (`docs/SPECIALISTS.md`, step 0). It must replace a slow reader or act as a top-2 reranker, and must pass
rule 3 of §4 offline first. Adding more readers to the stack remains negative per the plan's §1.3.

## 6. Open questions

1. Does the notebook, with the public copy of the adapter, reproduce 0.796? (Rerun noise is +/-0.002 to 0.006.)
2. Are scoring reruns really unbilled? One reading so far.
3. Is a CC BY-SA adapter, withdrawn by its author and used through a third-party copy with undocumented training data,
   acceptable for a final submission that may need an open-source release (rules §2.5)? The plan lists share-alike data as an
   open staff question (§2.1). If not, the same notebook without the writer stage is the ~0.785 version (V43).
4. Which two finals, and who decides at G2?

## 7. Reconciliation notes (added after merging the train-distribution gate and the input audit)

These notes only align this file with documents merged since it was written; the sections above are unchanged.

1. **Acceptance rule.** §4 item 3 asks for a paired gain on held-out train rows grouped by `prompt_id`, expected at least +0.01. The operational gate is `docs/REPLAY_CV.md` (Tier 1, `replay_cv.gate`): scored rows are `train.csv` rows only, and a change passes the default regime at paired mean dBA >= +0.005 with a prompt-bootstrap 95% CI lower bound > 0 and a gain in >= 80% of seeds, or the balanced regime at mean dBA >= +0.003. Use that gate as the definition of "accepted". The +0.01 figure is the size of gain worth planning around (about the resolution of 150 prompts), not a second threshold. Public score stays a veto only (reject if public delta < -2 SE), not a confirmation.
2. **Quota readings.** §1 cites a reading of 00:14 of 30 h after the scoring rerun. `docs/rebase_inputs.md` records 19.44 h used before and after the hidden-data reruns. Both say the reruns did not bill the quota; the absolute values differ because they are different readings.
3. **Inputs not covered by the audit.** `docs/rebase_inputs.md` surveyed the inputs of the 0.783 notebooks. Candidate B adds two more datasets: `chesteryuan/qwen3-14b-base-nf4-prequant` (not audited; licence to be read) and `azzamradman/ntl-clm14-c1-copy` (CC BY-SA 4.0 copy of a withdrawn dataset, upstream training data undocumented, see open question 3). The other inputs are identical to `kaggle_rebase/`. The shard mirrors and `sanpier/ntl-classlm-gpt4` mirror are provisional in the audit.
4. **Runtime margin.** The 8 h 45 min limit in candidate B starts at the first code cell (`NOTEBOOK_STARTED`), so the roughly 15 minutes to the 9 h cap must also cover Kaggle boot and mount time before that cell and the recovery step after a kill. Record the total session time of the first full run in `kaggle_796/README.md` and keep the 0.783 notebook (8 h 30 limit) as the lineage with more margin.
5. **Other public results.** The 0.30 / 0.35 class-balance variant (`kaggle_rebase_b/`) scored 0.780 on public, against 0.783 for the 0.75 / 1.0 run, within the public SE of about 0.011.
6. **Placeholder id.** `kaggle_796/kernel-metadata.json` keeps `<your-kaggle-username>` in `id`; it must be replaced before `kernels push`.
7. **Revision label.** `docs/BEAT_THE_LEADERS_PLAN.md` has two "Rev 8" history lines (this status update, 2026-12-30, and the Tier 1 gate change, 2026-12-31); both belong to the same plan revision.
