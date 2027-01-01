# Class-balance replay (plan #2: hedge the two finals)

Code: `scripts/class_balance_replay.py`. Tests: `tests/test_class_balance_replay.py`. Results: `docs/gate_results/class_balance_replay_{per_fold,pooled,large}.json`. Built on the Tier 1 gate (`docs/REPLAY_CV.md`, PR 23).

## What was replayed

The re-base notebook (`kaggle_rebase/`, `infer.py` decoded from cell 18, `decide_scores`) turns the blended class probabilities P into a decision like this: target shares = `(1 - rho) * mean(P) + rho * train class prior`; 100 Sinkhorn column and row rescalings of P give Q; score = `(1 - s) log P + s log Q`. Here `s` is `--sinkhorn` and `rho` is `--sinkhorn_target_mix`.

| Setting | s / rho | Meaning |
|---|---|---|
| A | 0.75 / 1.0 | published (public 0.783) |
| B | 0.30 / 0.35 | the weaker earlier setting (same notebook without the change: public 0.780, twice) |
| C | 0 | no balancing |

The step depends on the test composition, so it runs on the replay sample only. Input: `proxy_stack` OOF, competition train.csv rows only (the guard raises otherwise), P = exp(lp) renormalised, prior = class counts of the other folds plus 1. Seeds `range(100)`, `make_fold_sets(n_sets=10)`, prompt-bootstrap 95% CI (seed 0). dBA is paired: all three settings see the same samples.

Regimes: `balanced` (equal class weights), Dirichlet alpha 2 (gate default) and alpha 5 (k 1 to 3), `k1`, `k3`.

Three sample-size views, because a Sinkhorn step fitted on 60 rows is not the same as on a 4,000-row test:

- **per_fold** (as in the gate): one sample per held-out fold, about 60 rows (k1: 30, k3: 90).
- **pooled**: the five fold samples of a seed are joined before the step, about 300 rows (OOF rows are out-of-fold, so no leak).
- **large** (main view, test-sized): 4,000 rows drawn with replacement from all train OOF rows at the regime's class shares. Alpha 2 and alpha 5 here set the class shares of the whole sample. k1 and k3 do not apply. Duplicated rows make the prompt-bootstrap CI somewhat too narrow, and this view used `n_boot=200` (the 1,000-draw run was too slow); the other two use 1,000.

## Results (BA, mean over 100 seeds)

Large (4,000 rows):

| Regime | A 0.75/1.0 | B 0.30/0.35 | C none | A - C (CI95) | B - C (CI95) | A - B (CI95) |
|---|---|---|---|---|---|---|
| balanced | 0.7954 | 0.7952 | 0.7954 | -0.0001 (-0.0047, +0.0044) | -0.0002 (-0.0020, +0.0018) | +0.0002 (-0.0038, +0.0037) |
| alpha 2 | 0.7582 | 0.7964 | 0.7971 | -0.0389 (-0.0450, -0.0323) | -0.0007 (-0.0034, +0.0019) | -0.0382 (-0.0434, -0.0324) |
| alpha 5 | 0.7731 | 0.7968 | 0.7969 | -0.0238 (-0.0310, -0.0172) | -0.0001 (-0.0028, +0.0029) | -0.0236 (-0.0301, -0.0185) |

BA spread across regimes (BA in the regime minus BA in `balanced`; how much each setting loses if the private mix is more unequal than assumed): A -0.037 (alpha 2), -0.022 (alpha 5); B +0.001, +0.002; C +0.002, +0.002. In `large`, B and C do not lose BA when the mix gets unequal, and A loses 2 to 4 pts.

Gate-style views (A - C, B - C, A - B; paired, CI95):

| View | Regime | A - C | B - C | A - B |
|---|---|---|---|---|
| per_fold (60 rows) | balanced | -0.0318 (-0.039, -0.025) | +0.0017 (-0.001, +0.005) | -0.0335 |
| | alpha 2 | -0.0443 (-0.053, -0.038) | +0.0026 (-0.002, +0.006) | -0.0469 |
| | alpha 5 | -0.0367 (-0.044, -0.030) | +0.0013 (-0.002, +0.005) | -0.0381 |
| | k1 / k3 | -0.0563 / -0.0405 | +0.0018 / +0.0005 | -0.0581 / -0.0410 |
| pooled (300 rows) | balanced | -0.0068 (-0.013, -0.001) | +0.0006 (-0.002, +0.003) | -0.0074 |
| | alpha 2 | -0.0335 (-0.041, -0.027) | +0.0019 (-0.002, +0.005) | -0.0354 |
| | alpha 5 | -0.0205 (-0.027, -0.014) | +0.0008 (-0.002, +0.004) | -0.0214 |
| | k1 / k3 | -0.0355 / -0.0341 | +0.0018 / -0.0001 | -0.0372 / -0.0339 |

In every view and regime, A is below B and C, with the CI excluding 0, except `large` + `balanced` where all three tie. B vs C stays within +-0.003 everywhere (all CIs contain 0). The loss of A shrinks as the sample grows (balanced: -0.032, -0.007, -0.000 at 60, 300 and 4,000 rows), because forcing equal shares on a small sample whose class counts are random is itself noise. The loss under unequal mixes does not shrink (-0.039 at 4,000 rows, alpha 2): that is the real cost of assuming equal shares.

## Reading and limits

- On `proxy_stack` the strong setting never wins: at best it ties (balanced, test-sized), and it loses 2 to 4 pts when the mix is unequal. The replay does not reproduce the +0.003 that the lineage saw on public. Not a contradiction: proxy_stack is not the fork. Its probabilities come from a stacker already calibrated on OOF, and its predicted class totals are already close to equal, so there is little for a prior step to fix; the fork's four-reader blend is a different base. **No transfer factor from proxy_stack to the fork was measured**, so read the sizes as direction and relative risk, not as predictions for the private score.
- The only positive evidence for A is the public 0.780 to 0.783 of one lineage, a diff of one run each, inside public noise (SE about 0.011 for a single score; a paired two-submission difference is smaller, about sqrt(f / 1,500) for footprint f, but still not resolved at 0.003).
- Class mix: public and private are random parts of one hidden test, so a private mix systematically different from public is unlikely; the real uncertainty is whether the whole test is near equal. The authors' own warning applies, and the alpha 2 and alpha 5 rows are the cost of being wrong.
- Fork-specific details not replayed: the second Sinkhorn pass of the optional pair stage (fixed 0.30 / 0.35, left out of the port, see `docs/REBASE.md`), later stages after `01_base`, and the real prior (full train.csv counts, near equal).
- Large view: rows repeat; CI slightly narrow; `n_boot=200`.
- Result JSONs record seeds, fold hash, train.csv sha256 and the base commit (`8b91bb8`; the new script itself was untracked when they ran).

## Recommendation for the finals

- **Final A: 0.75 / 1.0** (published setting). It is the only setting with a positive leaderboard reading and it is the upside bet if the private mix is near equal.
- **Final B: 0.30 / 0.35**, the same pipeline otherwise. On proxy_stack it is indistinguishable from no balancing in every regime (within +-0.003), it never loses when the mix is unequal, and it is the version the lineage read at 0.780 twice. It caps the downside if the private mix is unequal.
- Not recommended as the second final: C (no balancing). B tracks C within noise and has the lineage's own readings behind it.

Decision rule to use at submission time: if the fork's public readings of the two finals show A at or above B (differences are small, so only a drop of A below B by more than about 0.005 counts as informative), the hidden mix is probably not far from equal and A is the lead; otherwise lead with B. The finals pick is a team call. Uncertainty summary: the evidence favouring B in unequal mixes is strong on proxy_stack (CI excludes zero by a wide margin) but has no measured transfer to the fork; the evidence for A's upside rests on one public reading.
