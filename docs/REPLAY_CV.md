# Replay CV harness (PRI-9)

Code: `replay_cv.py`. Tests: `tests/test_replay_cv.py`. Design: `docs/DETAILED_PLAN.md` section 3.

- Folds: `StratifiedGroupKFold(5, shuffle, random_state=42)` on `prompt_id`, stratified on the label. `assert_prompt_disjoint` runs inside `make_folds` and `load_fold_file`. `make_fold_sets` gives the canonical folds plus 9 alternative assignments for downstream (stacker) fitting.
- Replay: each held-out prompt is cut to k passages (regimes `default` 1-3, mean 2; `k1`; `k3` 1-4, mean 3), drawn with per-seed Dirichlet(2) class weights, then split 40/60 public/private. Every fold is resampled with every seed (default 30), and candidates see identical samples (paired).
- Candidate: `fn(sample, fit_df) -> labels`. `fit_df` is only the other folds. Anything that depends on test composition (grouping, centring, Sinkhorn) must use `sample` only, so it is replayed end to end.
- `summarize`: per-fold mean/SD over seeds, and pooled BA (the decision metric), plus public/private.
- `compare` + `accept`: paired dBA, share of seeds with a gain, prompt-level bootstrap 95% CI (`n_boot=1000` by default), and the section 3.6 accuracy rule (runtime is checked by the caller).

## Validation (CPU, 2026-12-24)

Needs `train.csv` (competition data, not in the repo).

| Pipeline | Full-group OOF BA | Replay default (k~2) | Public LB | Gap (default) |
|---|---|---|---|---|
| tbn12321/ntl-stack-oof v2 (CC0): `scripts/validate_harness_public_stack.py` | 0.7969 | 0.7945 (seed SD 0.034) | 0.758 | **0.036, in 0.01-0.04** |
| PR #1 TF-IDF+LR: `scripts/validate_harness_baseline.py` | 0.3082 | 0.3158 | 0.321 | -0.005 |

Notes:
- Public-stack gaps for k1 (0.052) and k3 (0.035): k1 is outside the band but within one seed SD (0.037).
- The baseline sits within LB noise (SE about 0.011) of its public score, and its OOF is not optimistic because nothing was tuned on it. The 0.01-0.04 gap belongs to stacks tuned on their own OOF.
- The released stack OOF holds only the final output, so a member removal such as GLM off cannot be replayed from it. That check is covered on synthetic members in `test_harness_reproduces_known_removal`; the real one needs per-member OOF (PRI-10 store).
