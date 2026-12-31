# Replay CV harness (PRI-9)

Code: `replay_cv.py`. Tests: `tests/test_replay_cv.py`. Design: `docs/DETAILED_PLAN.md` section 3.

- Folds: `StratifiedGroupKFold(5, shuffle, random_state=42)` on `prompt_id`, stratified on the label. `assert_prompt_disjoint` runs inside `make_folds` and `load_fold_file`. `make_fold_sets` gives the canonical folds plus 9 alternative assignments for downstream (stacker) fitting.
- Replay: each held-out prompt is cut to k passages (regimes `default` 1-3, mean 2; `k1`; `k3` 1-4, mean 3; `balanced`, k as `default` with equal class weights), drawn with per-seed Dirichlet(2) class weights (all equal in `balanced`), then split 40/60 public/private. Every fold is resampled with every seed (default 30), and candidates see identical samples (paired).
- Candidate: `fn(sample, fit_df) -> labels`. `fit_df` is only the other folds. Anything that depends on test composition (grouping, centring, Sinkhorn) must use `sample` only, so it is replayed end to end.
- `summarize`: per-fold mean/SD over seeds, and pooled BA (the decision metric), plus public/private.
- `compare` + `accept`: paired dBA, share of seeds with a gain, prompt-level bootstrap 95% CI (`n_boot=1000` by default), per-class recall deltas, and the Tier 1 accept rule below (runtime is checked by the caller).

## Tier 1 promotion gate (train distribution)

Spec: `ntl-train-cv-gate` plan (Drax, 2026-12-29), section 1. Entry points: `replay_cv.gate` / `replay_cv.accept`, `scripts/gate_eval.py` (any candidate), `scripts/eval_triangle_rerank.py` (triangle re-rank), `scripts/refit_evaluate.py --store` (PB115 head). Tests: `tests/test_replay_cv.py`, `tests/test_refit.py`, `tests/test_specialist.py`.

**Applies to** any head, specialist, rerank, bias or class-balance change whose fitted parts never saw the scored train rows (pool-trained specialists, heads fitted in-fold, post-processing fitted in-fold). **Cannot judge** changes to the fork's own members (readers, Kimi probe, contrast weights): those were fitted on all of train.csv, so their train predictions are leaky. Those changes use the leaderboard (Tier 2), once per change.

Contract:

- **Scored rows are competition train.csv rows only** (2,699 rows, 150 prompts). `replay(..., train_ids=...)` raises `AssertionError` if any scored row id is not in train.csv. Pool and panel rows may enter only through `fit_extra` (appended to `fit_df`, never scored; overlap with the scored frame also raises). `replay_cv.gate` requires `train_ids`.
- **Base:** `proxy_stack` (tbn12321/ntl-stack-oof v2, CC0; grouped BA 0.7969, public 0.758) unless a leak-free train OOF of a stronger base exists. See "Base check" below.
- **Through the decision:** the candidate takes the base's 18-class log-probs and returns labels, using the same integration rule the change will use in the submission. For the PB115 head that is `refit.evaluate.apply_head_rule` (max-cover 0.30, hybrid_alpha 0.20, marg_w 1.2, W 1.5, entropy-matched temperature, stage dropped above 25% changed rows). Head-alone BA is stored under `reported_only` and never decides.
- **Folds:** `make_folds(seed=42)` (identical to the released stack's folds), `make_fold_sets(n_sets=10)`. **Seeds:** `range(30)` to screen, `range(100)` for the final pick. **Bootstrap:** `prompt_bootstrap_ci(seed=0, n_boot=1000)`.
- **Regimes:** `default` (k 1 to 3, Dirichlet alpha 2), `balanced` (k as default, equal class weights), `k1`, `k3`.

Accept rule (`replay_cv.accept(results, targets)`):

1. `default`: paired mean dBA >= +0.005, prompt-bootstrap 95% CI lower bound > 0, positive in >= 80% of seeds.
2. `balanced`: mean dBA >= +0.003.
3. `k1` and `k3`: mean dBA >= -0.002.
4. Collateral: no label outside the targeted group (`targets`) loses more than 1 pt of recall (default regime only, pooled over seeds; the balanced, k1 and k3 regimes are not checked for collateral). An empty `targets` means every label counts.
5. Runtime fits the stage budget, with gain per added minute recorded. Not computed by the harness; the result JSON carries `runtime_s` of the replay itself, the stage cost comes from the profile.

Why +0.005: with 150 prompts the harness resolves about +-0.01, and public cannot show less either, so smaller true gains should not consume submissions. A pass will usually not show on public; the leaderboard is a veto (reject if public delta < -2 SE for the change footprint), not a confirmation. No transfer factor from the proxy base to the fork has been measured: treat the CV delta as an upper bound.

The result JSON (`replay_cv.gate`) records: `accepted`, per-rule `checks`, per-regime compare output, and `provenance` = seeds, `n_boot`, fold-set hash (`fold_hash`), `train_csv_sha256`, scored and fit-extra row counts, git `commit` (`+dirty` if the tree had uncommitted changes), plus `runtime_s`.

### Score a candidate

```
python scripts/gate_eval.py --train-csv <train.csv> --store <oof store> --base proxy_stack \
    --candidate member:<store member> | triangle:<sp_scores_train.parquet> | py:<candidate.py> \
    [--targets labelA,labelB] --seeds 30 --folds store --out result.json   # --seeds 100 for the final pick
```

`--folds store` uses the member's own fold column (one fold set, the released-stack folds) and is the setting the recorded trust-check numbers use. The default `--folds canonical` cycles ten fold sets by seed and gives slightly different numbers (triangle final: default dBA -0.0007, CI -0.0026 to +0.0009, 20% of seeds positive, against -0.0003, CI -0.0022 to +0.0018, 23% with `--folds store`). Compare candidates only under the same `--folds` setting.

`py:` files define `build(oof, labels, lp_cols, fold_sets)` returning `{"candidate": fn(sample, fit_df) -> labels, "targets": [...], "fit_extra": pool_df, "reported_only": {...}}`; the function must contain the integration rule. The exit code is 0 on PASS and 1 on FAIL. The PB115 head has a ready-made entry: `python scripts/refit_evaluate.py --features <queue dir> --rows <rows_meta.csv> --pb115-dir <dir> --train-csv <train.csv> --store <store> --base proxy_stack --gate-only --gate-out gate.json`.

### Diagnostics only: pool replay and the panel

Replay on pool rows (`refit.evaluate.run_compare`) and the holdout panel (`panel_eval`) score the head alone on **pool-distribution** rows. The public test follows the train distribution (the shipped head scores BA 0.2393 on held-out train rows, 0.1217 on pool rows, 0.1336 on panel rows), so these numbers do not decide promotion. They are labelled `diagnostic: pool distribution` in the output, and the old 60%-wins rule is kept only to reproduce the recorded PRI-13 numbers (`docs/REFIT_RESULTS.md`).

### Trust checks (2026-12-31, CPU)

All on `proxy_stack` (tbn12321/ntl-stack-oof v2) with train.csv scored only, seeds 0-29, `n_boot=1000`. The last column is the expected verdict or the known number.

| Check | Gate | default dBA | CI95 | seeds > 0 | balanced dBA | k1 / k3 dBA | Expected / known |
|---|---|---|---|---|---|---|---|
| (a) PB115 refit head through the integration rule (pool rows in fit_df only) | FAIL | -0.0135 | -0.0224 to -0.0050 | 20% | -0.0106 | -0.0132 / -0.0143 | FAIL as required |
| (a, reference) shipped PB115 head (train only) through the same rule | FAIL | -0.0226 | -0.0302 to -0.0141 | 7% | -0.0192 | -0.0187 / -0.0190 | reference |
| (b) proxy_stack vs the TF-IDF+LR baseline (`member:proxy_stack`, base `tfidf_lr`) | PASS | +0.4787 | +0.4536 to +0.5032 | 100% | +0.4855 | +0.4927 / +0.4803 | must PASS: as required |
| (c) triangle v3 final (`ntl-sp-triangle-gpu`, 356/356 steps) | FAIL | -0.0003 | -0.0022 to +0.0018 | 23% | +0.0001 | -0.0002 / +0.0000 | known: -0.0003, -0.0022 to +0.0018, 23%: reproduced |
| (c) triangle partial (225/356 steps) | FAIL | -0.0013 | -0.0029 to +0.0000 | 0% | -0.0009 | -0.0009 / -0.0012 | known partial pilot -0.0013: reproduced |

Result JSONs (rerun on commit 0443111, identical numbers): `docs/gate_results/{refit_head_through_rule,shipped_head_through_rule,proxy_stack_vs_tfidf,triangle_final,triangle_partial}.json`. Each records seeds, fold hash, train.csv sha256 and commit. Inputs were the local copies of the OOF store member `proxy_stack`, the TPU score parquets and the PRI-13 feature queues; the commands are in the PR description.

Notes:

- (a) Both heads lose against the base argmax under the rule (for the refit head, nine non-GLM labels lose 1 to 3.4 pts of recall and GLM-Flash loses 6 pts), and the refit head is +0.009 better than the shipped head through the same rule, in line with the PRI-13 train-distribution gain (+0.005, CI -0.009 to +0.019). The rule's W and entropy_ref come from the fork's `ll_model.json` and are calibrated to the fork's final logits, not to proxy_stack's, so the absolute dBA of a head on this base is pessimistic; what the check shows is that the refit head does not clear +0.005 and fails rule 1 to 4. Head-alone BA on held-out train rows (reported only): 0.2427.
- (b) TF-IDF baseline OOF BA 0.3082 (same as `scripts/validate_harness_baseline.py`), built with `make_folds(seed=42)`, the same folds as the released stack (fold hash equal).
- (c) The default regime of the triangle runs is bit-for-bit what the pre-change script printed (-0.0003, CI -0.0022 to +0.0018, p_pos 0.23, `scripts/eval_triangle_rerank.py` at commit dc3b7b3 on `/tmp/ntl_store/proxy_stack`): the new `balanced` regime and the guard do not move the other regimes' sample streams. Both triangle runs FAIL the new gate.

### Base check: `stupidxie/ntl-e11b-audit-oofs`

The dataset holds a deployed-pipeline output, not a base we can replay:

- `e11b_oof_rows.parquet` has 24,557 rows from 4 regimes (`neu`, `shf`, `neu4k`, `shf4k`), each regime 10 to 20 draws of about 400 rows. These are final outputs after `post_v1` (belief propagation, Sinkhorn, typography filter) computed per draw, so the sample-composition steps are already baked in. Our replay draws its own samples and applies the candidate to base log-probs, which these rows cannot support. BA by regime: neu 0.8158, neu4k 0.8148, shf 0.8073, shf4k 0.8011 (self-reported pipeline LB 0.771).
- The README states that the six readers' per-fold OOFs and the pre-`post_v1` logits on the 2,699 train rows were deleted on 2026-12-14, so a leak-free per-row base log-prob matrix does not exist there, and the fold-wise training of the readers cannot be checked.
- The e11b lineage (public 0.771) is also below our re-base (0.783).

Decision: no leak-free train OOF of a stronger base is available, so the base stays `proxy_stack`. Checked by downloading the README and `e11b_oof_rows.parquet` (Kaggle CLI, one file at a time).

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
