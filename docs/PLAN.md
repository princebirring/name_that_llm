# Name That LLM: Plan and Ticket Overview

Prepared for Vivek. Source: Linear project "Kaggle Hackathon - Name that LLM" (tickets PRI-2 to PRI-25), status as of Dec 21, 2026.

## 1. The competition in short

- **Task:** given a passage of text, name which of 18 LLMs wrote it. Metric is Balanced Accuracy over the 18 labels.
- **Format:** code competition. Submissions go through Kaggle Notebooks only, internet off, 9 hour limit, output `submission.parquet` with columns `id`, `model`. Scoring hardware is 2x T4 or 1x P100.
- **Data:** about 2,700 training passages (150 prompts, about 18 passages per prompt, one per model). Hidden test is about 4,000 passages from about 2,000 unseen prompts. Public leaderboard is about 40% of the test, the private 60% decides the ranking.
- **Deadlines:** entry and team merge close Jan 6, 2027, 6:59 PM ET. Final submissions: we treat Jan 13, 2027, 6:59 PM ET as hard (Kaggle's API says Jan 14).
- **Where the bar is (Dec 21):** #1 is 0.844, prize cutoff (#10) about 0.826, gold about 0.796, silver about 0.754, bronze about 0.753. Public notebooks reach about 0.756. Our targets: 0.835+ for a prize, 0.80 for gold, about 0.76 for a safe silver.

## 2. Key findings so far

- **Validation must be grouped by prompt.** Plain K-fold leaks nearly every validation prompt into training (each train prompt has about 18 sibling answers). We use StratifiedGroupKFold on `prompt_id`, and replay the test regime (1 to 3 passages per prompt, mean about 2), which correlates with the leaderboard at r of about 0.91 versus 0.13 for full-group CV.
- **Biggest lever is likelihood features from open-weight models** (GLM-5.3 and GLM-5.3-Flash): worth about 0.048 on the leaderboard.
- **Offline wins often lose on the leaderboard** (27 of 27 reported tests). Public leaderboard noise is about plus or minus 0.01, so we trust replay CV, not single leaderboard moves.
- **Runtime is a real risk.** The strongest public stacks take about 8.8 of 9 hours and fail on small slowdowns.
- **Public inputs can be traps:** some model mirrors were emptied and kernels using them are refused at submit, and some inputs have no stated licence.
- **Test structure is not official.** The 1 to 3 passages per prompt figure is a participant inference.

## Execution sequence (Vivek's order)

1. Define the baseline.
2. Improve on it using an encoder.
3. Add a weighted score.
4. Add eligible external datasets.
5. Run 5-fold CV and decide: logistic regression vs SGDClassifier, number of iterations, TF-IDF `max_features`.
6. Refine further with pretrained encoders.
7. Review, as we go, whether larger pretrained models can be used.

## 3. Plan by phase

| Phase | Dates | Goal | Tickets |
|---|---|---|---|
| M1: Day-1 checks and setup | by Dec 22 | Confirm rules, leaderboard, forum findings, test structure; Kaggle access and compute; first valid submission | PRI-2 to PRI-8 |
| M2: Foundations | Dec 25-26 | Trustworthy validation, offline notebook template with runtime profiling, clean external data | PRI-9 to PRI-12 |
| M3: Model members | by Jan 2 | Likelihood features, large LoRA readers, complementary encoders | PRI-13 to PRI-15 |
| M4: Specialists and first stack | by Jan 6 | Sibling-model specialists, first stacked ensemble, entry/merger checkpoint | PRI-16 to PRI-18 |
| M5: Polish | Jan 9-10 | Remaining specialists, calibration, robustness review | PRI-19 to PRI-22 |
| M6: Lock down | Jan 12-13 | 9 hour dry-run, pick 2 final submissions, reproducibility package | PRI-23, PRI-24 |

## 4. Ticket by ticket

### M1: Day-1 checks and setup (due Dec 21-22)

- **PRI-2 Confirm official rules, deadline, metric, split, hardware, external-data rules.** Open: needs a signed-in browser read of the Rules and Overview tabs.
- **PRI-3 Record current leaderboard and medal lines.** Done. Targets updated (see section 1).
- **PRI-4 Review December forum threads and top public notebooks.** Done. Findings above.
- **PRI-5 Verify test-set structure (k of 1 to 3 per prompt).** Done. No official figure, replay CV keeps k from 1 to 3.
- **PRI-6 Join the competition, accept rules, download official data.** Rules accepted and data downloads work; ticket still to be closed in Linear.
- **PRI-7 Kaggle CLI, GPU quota, compute inventory.** CLI authenticated, notebooks run on 2x T4. Still open: weekly GPU quota and the second MacBook as extra compute.
- **PRI-8 First valid baseline submission.** In Review (not yet Done): baseline verified. Char TF-IDF plus logistic regression scored 0.299; with your word-level analyzer (PR #1) it scores 0.321.

### M2: Foundations (Dec 25-26)

- **PRI-9 (P0) GroupKFold-by-prompt plus test-regime replay CV harness.** Group by `prompt_id` with StratifiedGroupKFold. Replay each held-out prompt at k of 1 to 3 (test-regime subsampling), run through the full inference path, and average across multiple random seeds per fold so Balanced Accuracy is not noisy on small validation slices. This is the foundation for every later decision.
- **PRI-10 Prompt-disjoint external holdout and leak-free OOF store.** One standard out-of-fold format for every model, so members can be stacked and compared.
- **Reported by Vivek, not yet verified (PR #4, branch `feat/tfidf-deberta-pipeline`):** deduplicated external datasets plus word/char TF-IDF plus metadata plus SGDClassifier raised 5-fold OOF Balanced Accuracy from 0.3156 to 0.4994, evaluated on original competition rows only. Proposal: plug it into the PRI-10 OOF store. (His review comment says PR #3; PR #3 is the detailed plan doc, his pipeline is PR #4.)
- **PRI-11 (P0) End-to-end offline notebook plus 9 hour runtime and VRAM profiling harness.** Per-member time and memory extrapolated to 4,000 rows, tolerant path handling, loud failures, output validation.
- **PRI-12 Curate external data (Open Pool, 482k passages).** Filter for host-style fidelity (length, no markdown, typography), dedupe against train, handle gemini-3.7-flash drift.

### M3: Model members (by Jan 2)

Priority order (Vivek), given 2x T4 and the 9 hour inference cap: (1) UltraBERT / DeBERTa encoders (PRI-15), (2) GLM-5.3 / Flash token likelihoods (PRI-13), then (3) heavy 14B-27B QLoRA readers (PRI-14).

- **PRI-13 White-box likelihoods from GLM-5.3 / GLM-5.3-Flash (115 token-level features) and Kimi-K3 features.** The single biggest known gain; quantized, layer-streamed to fit Kaggle GPUs. Check licences first.
- **PRI-14 Diverse large LoRA/QLoRA readers** (Qwen3.8-27B NF4, Qwen3-14B/8B, Qwen2.5-14B, Llama-3.1-8B). At least 4 readers across 3 backbones, trained per fold, each profiled for runtime.
- **PRI-15 Complementary encoders and classical members** (DeBERTa-v3-large, ModernBERT-large, UltraBERT, multi-view TF-IDF with LinearSVC). Cheap, diverse votes that reduce error overlap with the large readers. Vivek's CV suggestion (PRI-25) feeds the classical side.

### M4: Specialists and first stack (by Jan 6)

- **PRI-16 First sibling specialists.** Targets the GLM / GLM-Flash / claude-fable-5 cluster and the GPT-5.x siblings, where about half of all errors sit.
- **PRI-17 First regularized stacker and ensemble gate.** Logistic stacker on out-of-fold probabilities, tuned on replay CV, first public score of the combined system, gap to the prize line.
- **PRI-18 Entry and merger checkpoint (Jan 6, 6:59 PM ET).** Confirm entry, decide solo versus team merge, gate review of score, gap, risks.

### M5: Polish (Jan 9-10)

- **PRI-19 Remaining specialists** (Gemini Flash 3.6/3.7/3.8, GPT-5.6 and kimi-k3, Claude-mid, ATLAS pairwise review).
- **PRI-20 Calibration and Balanced Accuracy post-processing,** accepted only on replay CV, never on the public board alone. Hard one-per-model assignment has already been shown to hurt.
- **PRI-21 Prompt-group context at test time,** only if the rules allow using other test rows and the replay CV shows a gain.
- **PRI-22 Private-leaderboard robustness review.** Flag candidates that improve the public board but not replay CV; rank by robustness.

### M6: Lock down (Jan 12-13)

- **PRI-23 Full 9 hour offline dry-run at about 4,000 rows,** prune members with low gain per runtime.
- **PRI-24 Choose 2 final submissions, freeze, reproducibility package.** One robust blend and one higher-variance candidate. Winners must license submissions CC-BY 4.0 and code under an OSI licence allowing commercial use.

### Backlog

- **PRI-25 5-fold StratifiedGroupKFold CV for the TF-IDF baseline** (from Vivek's PR review). Report mean and standard deviation across folds.

## 5. Risks

- **9 hour limit:** the strongest public stacks are near it. Mitigated by PRI-11 profiling and PRI-23 dry-run.
- **Public leaderboard overfitting:** 60% of the test is private with a different model mix. Mitigated by replay CV and PRI-22.
- **Compute:** local Mac is an M2 with 16 GB and no NVIDIA GPU; Kaggle gives 2x T4 and a weekly quota not yet recorded. The second MacBook is not yet reachable.
- **Licences and mirrors:** some public inputs have no licence or were removed. Every input is checked before a submission.
- **Rule gaps:** deadline conflict (Jan 13 versus Jan 14) and test-time use of other test rows are unconfirmed (PRI-2, PRI-21).

## 6. Working setup

- Repository: https://github.com/princebirring/name_that_llm (PR #1 in review, vkkhosla added as reviewer on every PR).
- Work is split across specialist agents: architecture and specs, engineering, platform and CI, independent verification, and read-only audits. Each ticket gets its findings documented as a comment, and results are verified before a ticket is closed.

## 7. Where Vivek's input helps most

- Review PR #1 (word analyzer added, 0.299 to 0.321) and PRI-25 scope.
- Sanity-check the replay CV design (PRI-9), the foundation for everything else.
- Opinion on solo versus team merge before the Jan 6 checkpoint (PRI-18).
- Which of the M3 members (PRI-13 to PRI-15) to prioritise if compute runs short.
