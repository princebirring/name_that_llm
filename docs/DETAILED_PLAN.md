# Name That LLM: Detailed Technical Plan

Written for an in-depth review by Vivek (vkkhosla). It expands the high-level plan (`docs/PLAN.md`, PR #2) into a design with a spec for each ticket.
Source of truth: the Linear project "Kaggle Hackathon - Name that LLM" (PRI-2 to PRI-25), plus the Day-1 findings on PRI-3, PRI-4 and PRI-5. State as of 2026-12-24.

**Revision 2 (Dec 24)** aligns this plan with Vivek's review of PR #2 and with his PR #4. It changes four things:
- the execution order;
- seeds averaged per fold in replay CV;
- M3 priority: encoders and GLM likelihoods come before the large readers;
- the compute budget and Q1.

It also adds a leakage audit of PR #4's reported 0.4994 (§3.8). Section 13 lists every change.

**How to read the evidence tags.** Every factual claim carries one of these tags:

- **[V] Verified:** read from an official competition page, a Kaggle staff post, or our own measurement on Kaggle.
- **[P] Participant-reported:** a forum post or public notebook. It is not independently checked, and the thread is linked where it matters.
- **[I] Inferred:** our own estimate or design assumption. It must be measured before we rely on it.

Section 12 lists the assumptions we most want challenged.

---

## 0. Decisions in one page

0. **Execution order** (agreed with Vivek, Dec 23). Each step must beat the previous one on the same folds before the next starts:
   1. Baseline (done: PRI-8, public 0.321).
   2. Add an encoder (PRI-15).
   3. A weighted score of the members, using stacker A in §4.
   4. Add eligible external data (PRI-12; first result in PR #4, see §3.8).
   5. 5-fold CV to choose the classical model: LR vs SGDClassifier, iterations, TF-IDF `max_features` (PRI-25/PRI-15).
   6. Refine with pretrained encoders (DeBERTa-v3, UltraBERT) and add GLM-5.3/Flash likelihoods (PRI-13).
   7. Bigger models last. 14B–27B readers come only after G1, and only if budget remains (PRI-14).
1. **Validation is the product.** Every choice of model, weight or post-processing step is made on a *test-shaped replay CV*:
   - prompt-disjoint folds;
   - each held-out prompt subsampled to 1–3 passages;
   - unequal per-model counts;
   - a 40/60 public/private split.

   The public leaderboard is only a sanity check, because its noise (SD about 0.01 [P]) is larger than most real gains.
2. **Architecture: a staged, "anytime" pipeline** on 2×T4 within 9 h:
   1. Cheap readers and classical members.
   2. A regularized stacker.
   3. Targeted *offset fusions*: likelihood and specialist stages that may move only a few class columns, and only on contested rows.
   4. An optional late reader.
   5. Plain argmax with a fitted class bias.

   Each stage checkpoints a valid prediction. A time guard skips any stage that does not fit, so the run never times out.
3. **Train the cheap members ourselves; import the expensive ones.**
   - **Our own GPU hours go to:** classical + external data, encoders, and GLM/Kimi likelihood features. All are cheap enough to train per fold with several seeds (§5.1).
   - **Imported, not trained:** large LoRA readers (14B–27B), and only after G1. They come from the released pipeline in [767293](https://www.kaggle.com/competitions/name-that-llm/discussion/767293) (code, weights, OOF; 0.732 public [P]), on condition of leak-free OOF and clean licences.

   See Q1.
4. **Biggest known lever:** native likelihoods from the open-weight candidates (GLM-5.3, GLM-5.3-Flash, Kimi-K3). Switching off the GLM stage costs −0.048 on the public LB [P].
5. **Targets on the public LB:**
   - At least 0.835 for a prize. #10 was 0.826 on Dec 21 and rising [V].
   - At least 0.80 for gold.
   - Beating 0.756, the best public notebook [V], is the minimum bar for any of our own stacks.
6. **Gates:**
   - **G0, Dec 26:** the harness is trustworthy.
   - **G1, Jan 2:** each member earns its place.
   - **G2, Jan 6:** the go/no-go checkpoint, including the merger decision.
   - **G3, Jan 12:** a full 9 h dry-run passes.
   - **Freeze, Jan 13, 23:59 UTC:** our internal freeze, one day before the official deadline of Jan 14, 23:59 UTC, which is staff-confirmed [V].

---

## 1. Verified facts the design depends on

| Fact | Value | Tag | Source |
|---|---|---|---|
| Task | 18-way authorship of one passage, 40–250 words | V | Overview/Description |
| Metric | Balanced accuracy (mean per-class recall), K = 18 | V | Evaluation page |
| Train | 2,699 passages, 150 prompts; columns `id, prompt_id, text, model` | V | Data page, PRI-8 kernel log |
| Train layout | about 18 passages per prompt (one per model); p002 has 17 (claude-fable-5 missing) | P | public mirror (PRI-6 compare still open) |
| Test | about 4,000 passages; `id, text` only; prompts unseen in train | V | Data page |
| Test class mix | "number of test passages per model is not equal, and the mix differs between public and private" | V | Evaluation page |
| Public/private | 40% public (`leaderboardPercentage: 40`) | V | Kaggle competition API |
| Passages per test prompt (k) | not official. Groups are small, with a mean of about 2–3; full 18-groups are ruled out | P | PRI-5 |
| Submission | notebook only, internet off, ≤ 9 h (CPU or GPU), writes `submission.parquet` (`id, model`) | V | Code Requirements |
| Input path | `/kaggle/input/competitions/name-that-llm/test.csv` | V | Evaluation page + our kernel |
| Hardware seen in notebook | 2× T4 (15 GB each), 4 CPU, about 31 GB RAM, about 20 GB `/kaggle/working`, Python 3.13 | V | PRI-7 env check |
| Hidden-rerun hardware | same accelerator as the notebook setting | I | standard Kaggle behaviour; confirm via PRI-23 |
| Submissions | 5/day; choose 2 finals | V | Rules |
| Deadlines | entry + team merger Jan 6 2027 23:59 UTC; final Jan 14 2027 23:59 UTC | V | API + staff ([769696](https://www.kaggle.com/competitions/name-that-llm/discussion/769696)) |
| Test-set relationships | "Feel free to explore any relationships in the data" | V | staff, Nov 3 ([752084](https://www.kaggle.com/competitions/name-that-llm/discussion/752084)) |
| Private derived datasets | precomputed embeddings from train.csv in a private dataset attached to the notebook: allowed | V | staff, Dec 18 ([769763](https://www.kaggle.com/competitions/name-that-llm/discussion/769763)) |
| External data | public Kaggle datasets and public weights OK; own generated data OK "within reasonable cost" (≤ $5k); Benchmarks proxy not for training data | V | staff ([752084](https://www.kaggle.com/competitions/name-that-llm/discussion/752084)) |
| Winner licence | CC-BY 4.0 / OSI with commercial use | V | Rules §2.5 |
| Our baseline | char_wb + word TF-IDF + LR: public 0.321 (char-only 0.299) | V | PRI-8, PR #1 |
| Classical + external data | word/char TF-IDF + metadata + SGDClassifier, about 210k external rows: 5-fold OOF BA 0.4994 (vs 0.3156 without external data). No public LB score yet | reported, not yet verified | PR #4 (Vivek); audit in §3.8 |
| DeBERTa-v3-base alone; TF-IDF+LR / DeBERTa weighted ensemble | 5-fold BA 0.2530; 0.3467 | reported, not yet verified | PR #4 description |

---

## 2. Target architecture

### 2.1 Inference data flow (one offline notebook, 2×T4)

```
test.csv (≈4,000 rows)
  │
  ├─ S0  preflight: resolve inputs (both mount layouts), CUDA assert, timed model read,
  │       manifest check (every expected member present, non-empty)
  ├─ S1  prompt groups: Qwen3-Embedding-8B cosine + capped average linkage (groups 1..4 kept)
  ├─ S2  base members → per-member log-probs  L_m ∈ R^{N×18}
  │       ├ classical (required): word/char TF-IDF + metadata, SGD/LR trained with external
  │       │                       data (PR #4); fitted vectorizers shipped, not refit
  │       ├ encoders (required): UltraBERT-380M, DeBERTa-v3 (base → large), ModernBERT-large
  │       └ LoRA readers (optional, imported, after G1): Qwen3-14B (single + group reader),
  │                       Qwen3-8B, Qwen2.5-14B, Qwen3.8-27B first-32-layer
  ├─ S3  stacker → B ∈ R^{N×18}                        ── checkpoint P1 = argmax(B)
  ├─ S4  offset fusions, each on contested rows only:
  │       ├ GLM-5.3 / GLM-5.3-Flash likelihood + PB115 → cols {glm-5.3, glm-5.3-flash, claude-fable-5}
  │       ├ Kimi-K3 likelihood (+ layer probe)         → col  {kimi-k3}
  │       ├ ATLAS family contrasts (GPT, Claude, Gemini) → family cols
  │       └ GPT class-tagged LM specialist              → 4 GPT cols
  │                                                    ── checkpoint after each fusion
  ├─ S5  late full-depth Qwen3.8-27B NF4 reader: B += 0.2·L_27B   ── checkpoint
  └─ S6  decision: argmax(B/T + b) → submission.parquet → validate → done
```

The core is an **offset fusion** with this contract. Given fixed log-probs `B` and stage features `X`, the stage outputs

`log_softmax(B + X W)`.

- `W` is non-zero only in the stage's target columns.
- `W` is fit with L-BFGS on log-loss plus λ‖W‖² (λ around 0.003), using OOF rows whose top-2 or top-3 contains a target class.
- At inference the stage runs only on rows whose current top-2 or top-3 contains a target. This is what makes the expensive likelihood models affordable.

The design follows the released pipeline in [767293](https://www.kaggle.com/competitions/name-that-llm/discussion/767293) [P]. Our contribution is the validation and gating around it, plus the specialists that write-up lacks.

### 2.2 Training data flow (offline, Kaggle GPU sessions + local CPU)

```
train.csv ─┬─ src/data_prep.get_cv_splits → folds/sgkf5_seed42.parquet (prompt_id → fold)
           │
Open Pool + public sets ─ PRI-12 filter/dedupe → pool/filtered_vN.parquet (+ filter report)
           │
per member m, per fold f:  fit on train(folds≠f) [+ pool]  → predict fold f → OOF
per member m, full fit:    fit on all train [+ pool]       → test-time weights
           │
oof/<member>/<run>.parquet + meta.json  → stacker / fusions fit nested on OOF
           │
replay.py scores every candidate pipeline on test-shaped samples (§3)
```

### 2.3 Repository and notebook layout

**Revision 2:** this builds on Vivek's `src/` package from PR #4 instead of a new `ntl/` package. Existing modules keep their names, and new modules are added beside them. It also reuses `validate_submission.py` and `notebook/baseline.py` from PR #1. Gamora's first PR may adjust names.

```
src/                         # importable package; shipped to Kaggle as a private dataset "ntl-code"
  data_prep.py               # (PR #4) load_competition_data, seed_everything, get_cv_splits → becomes
                             #   the single fold implementation (add shuffle/seed + fold-file write/read)
  features.py                # (PR #4) meta features, fold TF-IDF builders
  models.py                  # (PR #4) train_tfidf_logreg, train_deberta; split per member as it grows
  ensemble.py                # (PR #4) blend_predictions → becomes stacker A (§4.1)
  labels.py                  # new: LABELS, the 18 official names in fixed order (Evaluation page)
  paths.py                   # new: resolve_input(name) tries both mount layouts; raises on missing/empty
  replay.py                  # new: test-shaped sampling + scoring (§3)
  metrics.py                 # new: balanced accuracy, per-class recall, confusion, paired deltas
  oof_store.py               # new: read/write/validate OOF + test prediction files (§2.4)
  external.py                # new: external-data loading + hygiene filters (§3.5 rule 4, PRI-12)
  fusion.py                  # new: offset fusion (fit/apply), contested-row selection
  decide.py                  # new: temperature, class bias, optional half-Sinkhorn
  budget.py                  # new: stage budgets, time guard, checkpointing, per-stage profile.json
  validate.py                # moved from validate_submission.py; checks against labels.LABELS
configs/
  pipeline.yaml              # stage order, budgets, members on/off, fusion λ, late weight
  members/<name>.yaml        # backbone, layers, LoRA r/alpha, max_len, data version, seed
notebooks/
  infer.ipynb                # thin: pip-free import of src from /kaggle/input/ntl-code, run pipeline.yaml
  train_<member>.ipynb       # Kaggle GPU training per member/fold; writes OOF + weights datasets
tests/                       # unit tests per module (CPU, synthetic data); run in CI (Groot)
```

**Config contract.** A pipeline run is fully determined by `(git_sha, pipeline.yaml, member config hashes, input dataset versions)`. The notebook prints all four and writes them to `run_manifest.json` next to the submission.

### 2.4 Interfaces

**OOF file.** Path: `oof/<member_id>/<run_id>.parquet`, one row per train passage.

| Column | Type | Notes |
|---|---|---|
| `id` | str | train id |
| `prompt_id` | str | |
| `fold` | int8 | from the fold file used |
| `y` | str | true label, one of `LABELS` |
| `lp_<label>` × 18 | float32 | log-probabilities in `LABELS` order; each row log-sum-exps to 0 (±1e-4) |

**Test prediction file.** `pred/<member_id>/<run_id>.parquet` has the same `lp_*` columns, keyed by `id`, with no `fold` or `y`.

**Sidecar `meta.json`:**

```json
{
  "member_id": "q14_reader", "run_id": "2026-12-28T10:00Z-a1b2c3",
  "git_sha": "…", "config_hash": "sha256:…", "fold_file": "sgkf5_seed42",
  "train_data": {"train_csv_sha256": "…", "pool_version": "filtered_v1"},
  "leak_free": true,               // false if any weight ever saw the held-out fold
  "licence": {"weights": "Apache-2.0", "data": ["CC0", "CC BY-SA 4.0"]},
  "scores": {"grouped_ba": 0.0, "replay_default": {"mean": 0.0, "sd": 0.0},
             "replay_k1": {...}, "replay_k3": {...}},
  "runtime": {"s_per_1k_rows_t4x2": 0.0, "peak_vram_gb": 0.0, "load_s": 0.0}
}
```

`src/oof_store.py` validates on write:

- shape and column order match;
- there are no NaNs;
- rows log-sum-exp to 0;
- `fold` matches the fold file;
- `leak_free` is set.

The stacker refuses any member with `leak_free: false`.

**Member interface (Python):**

```python
class Member(Protocol):
    meta: MemberMeta                                  # id, budget_s, needs_gpu, targets (for fusions)
    def fit(self, train_df, pool_df | None, fold: int | None) -> None: ...
    def predict_logprobs(self, df) -> np.ndarray:     # (N, 18), LABELS order
        ...
```

A fusion stage additionally exposes `features(df, rows) -> X` and `targets: list[str]`.

---

## 3. Replay CV design (PRI-9), in detail

### 3.1 Why

Train prompts carry about 18 sibling passages, but test prompts carry about 1–3 [P]. Two failure modes follow:

- **Random K-fold** leaks almost every validation prompt into training. One participant reports 98.7% of validation prompts leaking [P].
- **Full-group CV** rewards group tricks that do not transfer. Hungarian assignment gained +0.10 in CV but about 0 on the LB, and grouping by predicted prompt lost 0.027 [P, PRI-5].

The replay makes validation look like the test.

### 3.2 Fold scheme

- `StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)` on `groups=prompt_id`, stratified on `model`. With about 18 passages per prompt, each fold holds about 30 prompts and about 540 rows. PR #4's `get_cv_splits` currently calls `StratifiedGroupKFold(n_splits=5)` without shuffle, which is deterministic and prompt-disjoint. It gains `shuffle`/`seed` and writes the fold file, so every member uses the same folds.
- **Members train once per canonical fold file** (`sgkf5_seed42`), because GPU cost rules out retraining for each fold repeat.
- **Model-training seeds (Revision 2, per Vivek).** Stochastic members are trained with **3 seeds per fold** and their OOF log-probs are averaged:
  - classical SGD (seed only changes the SGD shuffle);
  - encoders;
  - specialists.

  This removes single-run noise from the comparison. Imported or expensive members (likelihood features, readers) use 1 seed, and their meta says so.
- **Downstream steps** (stacker, fusions, decision rule) are cheap, so they are evaluated with *nested* CV: weights are picked on 4 folds and scored on the 5th. This is repeated over R = 10 alternative fold assignments built from the same OOF. The canonical folds are only used to keep training leak-free, and the OOF rows can be regrouped freely for downstream fitting.

### 3.3 Sampling regimes

| Regime | k distribution per held-out prompt | Mean k | Purpose |
|---|---|---|---|
| `default` | P(1, 2, 3) = (0.20, 0.60, 0.20) | 2.0 | best guess of test [P] |
| `k1` | k = 1 always | 1.0 | lower bound: no group signal |
| `k3` | P(1, 2, 3, 4) = (0.10, 0.20, 0.30, 0.40) | 3.0 | upper bound: telemetry claim of "~3 per group" [P] |

Two more rules apply to the sampling:

- **Class-mix shift.** Each seed draws model weights `w ~ Dirichlet(α·1₁₈)` with α = 2. Within a prompt, the k passages are drawn without replacement with probability ∝ `w[model]`. This reproduces the "unequal and different public/private" counts [V].
- **Public/private split.** Each sample is split 40/60 at random by row, and BA is reported on the public part, the private part and the whole.

### 3.4 Pseudocode

```python
REGIMES = {"default": ([1,2,3], [.2,.6,.2]),
           "k1":      ([1],     [1.0]),
           "k3":      ([1,2,3,4], [.1,.2,.3,.4])}

def replay(candidate, oof: DataFrame, fold_sets, regime, seeds=range(30), alpha=2.0):
    """candidate: function(sample_df_with_member_logprobs, fit_df) -> hard labels.
       Everything that depends on test-set composition (grouping, centring, Sinkhorn,
       class bias, group reader context) must live inside candidate and see only `sample`.
       Every fold is resampled with every seed (Revision 2): 30 seeds x 5 folds per regime."""
    ks, pk = REGIMES[regime]
    out = []
    for seed in seeds:
        rng = np.random.default_rng([seed, hash(regime) & 0xFFFF])
        w = rng.dirichlet(alpha * np.ones(18))                 # class-mix shift
        folds = fold_sets[seed % len(fold_sets)]               # R=10 alternative assignments
        for f in folds.unique():
            fit_df  = oof[folds != f]                          # stacker / fusion / bias fit here only
            held    = oof[folds == f]
            sample  = []
            for pid, g in held.groupby("prompt_id"):
                k = min(rng.choice(ks, p=pk), len(g))
                p = w[g.y.map(LABEL_IDX)]; p = p / p.sum()
                sample.append(g.sample(n=k, weights=p, random_state=rng.integers(1<<31)))
            sample = pd.concat(sample)
            yhat   = candidate(sample, fit_df)
            pub    = rng.random(len(sample)) < 0.40
            out.append(dict(seed=seed, fold=f, n=len(sample), y=sample.y.values, yhat=yhat,
                            ba_fold=bal_acc(sample.y, yhat),
                            ba_pub=bal_acc(sample.y[pub], yhat[pub]),
                            ba_priv=bal_acc(sample.y[~pub], yhat[~pub])))
    return pd.DataFrame(out)

def pooled_ba(s):                      # one seed: pool the 5 folds' samples (~300 rows)
    return bal_acc(np.concatenate(s.y.values), np.concatenate(s.yhat.values))

def summarize(r):
    per_fold = r.groupby("fold").ba_fold.agg(["mean", "std"])           # seed-averaged per fold
    pooled   = r.groupby("seed").apply(pooled_ba)
    return dict(per_fold=per_fold,                                      # Vivek's view: mean over seeds, per fold
                fold_mean=per_fold["mean"].mean(), fold_sd=per_fold["mean"].std(),
                pooled_mean=pooled.mean(), pooled_sd=pooled.std())      # decision metric

def compare(cand_a, cand_b, **kw):     # paired: same seeds, folds, samples
    a, b = replay(cand_a, **kw), replay(cand_b, **kw)
    da = a.groupby("seed").apply(pooled_ba); db = b.groupby("seed").apply(pooled_ba)
    d = db - da
    return dict(mean=d.mean(), p_pos=(d > 0).mean(), ci95=bootstrap_ci(d))
```

**How seeds are averaged (Revision 2, per Vivek).** One fold holds about 30 prompts, so a single replay sample of one fold has only about 60 rows, and its balanced accuracy is high-variance. Every fold is therefore resampled with 30 seeds, and two views are reported:
- **Per fold:** the mean and SD over seeds, then the mean ± SD across the 5 folds. This shows whether one fold is an outlier.
- **Pooled (the decision metric):** within each seed, the 5 folds' samples are pooled, giving about 300 rows (comparable to a slice of the test), and BA is averaged over 30 seeds. Prompt-level bootstrap gives the confidence interval.

Replay seeds are separate from model-training seeds (§3.2), and both are recorded in the OOF meta.

### 3.5 Leakage rules (enforced by code, not convention)

1. **Prompt-disjoint folds.** No `prompt_id` may appear on both sides of a fold. The shared fold function asserts this and the unit test checks it.
2. **Leak-free OOF only.** A member's OOF rows come only from a model that never saw that fold, which the `leak_free` flag records. Public adapters trained on all of train.csv cannot supply OOF. They are either retrained per fold or used only as a late test-time member, with their weight fixed a priori and never tuned on OOF.
3. **Nested downstream fitting.** Stacker weights, fusion W, temperature, class bias and λ are all fit on `fit_df` and scored on `sample`.
4. **Pool hygiene** (PRI-12). These rows are dropped from the external data:
   - exact or near duplicates of train texts (MinHash Jaccard ≥ 0.8, not only an exact prefix);
   - rows whose prompt content similarity to any train prompt is ≥ 0.20. One team filtered 5.5% this way [P].

   Pool rows written for the same prompts as host train prompts inflated one team's CV (0.791 vs 0.737 LB) [P]. The reason is mechanical: if the external pool holds another answer to a held-out train prompt, the model has seen that prompt's topic with labels. This rule applies inside the fold loop, so external rows matching a *held-out fold's* prompts are removed for that fold, or removed globally.
5. **Test-dependent steps run inside `candidate`** on the sample only. This covers grouping, centring, Sinkhorn and the group reader.
6. **Paired comparisons.** Candidates are compared on identical seeds and samples.

### 3.6 Acceptance rule for any change

A change (new member, new weight, new post-processing step) is **accepted** only if all of the following hold:

- **Default regime:** paired mean ΔBA > 0, positive in ≥ 80% of seeds, and the 95% CI lower bound is above −0.001.
- **`k1` and `k3` regimes:** paired mean ΔBA ≥ −0.002 in both. It must not break the bounds.
- **Public LB, if read:** it does not drop by more than 0.015, which is about 1.5 SD of public noise [P]. The public LB is never used to *accept* a change, only to veto a gross failure.
- **Runtime:** it fits the stage budget (§5), with `gain / added_minutes` recorded.

### 3.7 Harness validation (definition of trust)

The harness is trusted when it reproduces a known public pipeline's OOF→LB gap in the expected 0.01–0.04 range. This uses the released 767293 OOF files (CV 0.761 vs LB 0.727 [P]) if their licence allows, or else our own TF-IDF baseline (PR #1, public 0.321 [V]).

Once we have at least 5 scored submissions of our own, we also report the Spearman correlation between replay-default BA and public LB. **Expectation [I]:** ρ ≥ 0.7. A claimed r = 0.91 for k ≈ 2 replay vs 0.13 for full groups is unverified [P].

### 3.8 Audit of PR #4's reported 0.4994 (read-only, Dec 24)

Drax checked the claim against §3.5 by reading the code in `notebooks/03_external_data_tfidf_sgd.ipynb` on branch `feat/tfidf-deberta-pipeline`. Nothing was rerun.

**What holds:**
- **Rule 1 (folds):** `StratifiedGroupKFold(n_splits=5)` on `prompt_id`, so the folds are prompt-disjoint. BA is computed only on original competition rows; external rows are never scored.
- **No vectorizer or scaler leakage.** In the SGD run the TF-IDF vocabulary and the StandardScaler are fit on external rows only (cell 18). In the LR run they are fit on the training fold plus external rows. Neither ever sees validation text.
- **Exact duplicates removed.** External rows whose first 150 characters match a train text are dropped, and external rows are deduplicated by the same prefix.
- **Same footing for both numbers.** The 0.3156 baseline and the 0.4994 result use the same fold scheme.

**What does not yet meet the plan's rules, so 0.4994 is likely optimistic by an unknown amount:**
1. **Rule 4, same-prompt answers.** Dedup is by exact 150-character prefix only. External passages written *for the same prompts as train* are kept unless their opening matches exactly. When a train prompt is in the validation fold, the model has still trained on other labelled answers to that prompt. The pool is known to contain such rows: the Open Pool v22 audit counted 2,309 near-train rows [P], and dataset names such as `nlm-matched-clean` suggest prompt matching [I]. The fix is the per-fold prompt-similarity filter in rule 4, applied before training.
2. **Single model seed, unconverged SGD.** `max_iter=25` raises a ConvergenceWarning in every fold, and only one seed per fold is run. The 0.47–0.53 spread across folds is about 6 points.
3. **Configuration chosen on the same OOF.** External cap 12,000/class, train weight 2.0, `alpha=2e-6` and `max_features` were picked with this OOF and not nested. This is mild optimism and expected at this stage.
4. **Full-group OOF, not replay.** For a per-row classifier with no group step this is an unbiased per-row estimate. It does not yet show the class-mix shift (Dirichlet) or the public/private split.
5. **No public LB reading.** Every forum report says external data that helped offline gave little or nothing on the LB (§9, R6) [P]. One public submission is cheap and settles the direction.
6. **Inputs still unchecked.** Licence and drift checks were not applied: the gemini-3.7-flash em-dash drift [P], and provenance per source for the winner licence (R5).

**Verdict:** the claim is mechanically sound on prompt-disjointness and vectorizer leakage, but it does not yet satisfy rule 4. The direction (external data helps the classical member a lot) is plausible and consistent with public pipelines, where an n-gram model trained on 190k pool rows reached about 0.50 [P]. The size of the gain is not yet established.

**To accept it as the classical member (PRI-15), all three checks are needed:**
- (a) rerun with the rule-4 per-fold prompt-similarity filter and 3 seeds, reporting BA before and after the filter;
- (b) one public LB submission of that run;
- (c) OOF written in the §2.4 format.

If the filter costs more than about 0.03 BA, the original gain was partly same-prompt leakage.

---

## 4. Stacker, fusion and calibration (PRI-17, PRI-20)

1. **Stacker A (default): weighted log-linear pool.** It computes `B = Σ_m a_m·L_m + c`, with `a_m ≥ 0` and a per-class bias `c ∈ R¹⁸`, fit by L-BFGS on OOF log-loss with an L2 penalty on `a`. That is only M + 18 parameters, which is the right size for 2,699 rows.
   - This is Vivek's step 3, the "weighted score". It starts from PR #4's `blend_predictions` (TF-IDF + DeBERTa, reported 0.3467).
   - It is used from the second member onward, so we never need a hand-set weight.
   - Weights are fit nested (4 folds fit, 1 fold scored), not on the full OOF.
2. **Stacker B (challenger): multinomial LR.** StandardScaler, then `LogisticRegression(C=0.1, class_weight="balanced")` on the concatenated member log-probs. The released pipeline used this and got 0.680 vs 0.6527 for a plain sum [P]; their C values from 0.02 to 2.0 lost. A or B is chosen by the §3.6 rule.
3. **Offset fusions:** as in §2.1. Each stage records its target columns, contested-row rule (top-2 or top-3), λ, and the share of rows it touched, which drives runtime.
4. **Temperature `T`:** one scalar, fit nested on log-loss.
5. **Balanced-accuracy decision:** the prediction is `argmax(B/T + b)`, with a per-class bias `b` fit to maximise replay-default BA. `b` is shrunk toward 0 by an L2 penalty chosen nested, and must also pass the `k1` and `k3` bounds.
6. **Sinkhorn: off by default.** Full Sinkhorn lost on the LB (0.720 vs 0.724 for none) and on Dirichlet-mix simulations [P]. Half-Sinkhorn is tested only through §3.6 with α = 2 mixes.
7. **Hard assignment (Hungarian, one-per-model per group): rejected a priori.** Several independent LB A/B tests show 0 or negative transfer [P, PRI-5]. It will not be built.
8. **Typography guardrails:** for example, "curly apostrophe → not Claude/GLM", where train shows 0% for those labels [P]. These are only allowed as soft features into a fusion, never as hard vetoes, because host cleaning and test drift are unverified.

---

## 5. Runtime budget (2×T4, 9 h = 32,400 s)

**Policy:**

- The hard internal cap is **8.0 h (28,800 s)** of wall time. That leaves 1 h of margin for the 4–11× model-read slowdowns [P] and the ~15% T4 speed variance [P].
- `src/budget.py` enforces each stage's budget. A stage starts only if `elapsed + stage_estimate ≤ stage_deadline`. Otherwise it is skipped, and the last checkpoint is the answer.
- Every stage logs its actual seconds to `profile.json`. PRI-11 replaces the estimates below with measurements at 4,000 rows.

| Stage | Members | Est. seconds @ 4,000 rows | Basis | Deadline (elapsed) | If late |
|---|---|---:|---|---:|---|
| S0 preflight | path/manifest/CUDA checks, timed 3 GiB read | 300 | I | 600 | abort with a valid TF-IDF-only submission |
| S1 prompt groups | Qwen3-Embedding-8B + clustering | 900 | I | 1,800 | no groups → group reader runs single-passage |
| S2a classical | word/char TF-IDF + metadata, SGD with external data (PR #4), fitted vectorizers loaded from a dataset; + stylometry (CPU, overlapped with GPU) | 300 | I (PR #4 fit took 693 s on 210k rows; at inference it only transforms 4,000 rows) | n/a | required |
| S2b encoders | UltraBERT-380M, DeBERTa-v3-large (× up to 3 seeds averaged), ModernBERT-large | 1,500 | I | 3,600 | drop seeds 2–3, then the slowest encoder |
| S2c readers (optional, imported) | q14 ×2 (single + group), q8, q25-14B, q38 first-32 | 6,500 | P (14B: 15–17 min, 27B-32L: 23 min per 2,699 rows) scaled ×1.5 | 11,000 | drop the slowest reader not yet run; if readers are out of scope after G1, these 6,500 s go to S4 (more GLM rows, Kimi on all contested rows) |
| S3 stacker | log-linear pool | 30 | I | n/a | required → **checkpoint P1** |
| S4a GLM fusion | GLM-5.3 int4 + Flash on contested rows (~40%), PB115 | 4,000 | P (int4 ≈ 1 s/row vs IQ3 5.48 s/row) | 16,000 | skip Flash, then skip stage |
| S4b Kimi fusion | Kimi-K3 INT3 or IQ2 on ~11% of rows, nearest label change first | 2,400 | P (≈2,400 s/pass) | 20,000 | partial (half of rows costs −0.0001 [P]) |
| S4c ATLAS | Qwen3-8B (+14B) family contrasts, ~79% of rows | 4,500 | P (cap 6,300) | 25,000 | skip 14B, then skip |
| S4d GPT specialist | Qwen3-4B LoRA, 4 tags on contested GPT rows | 900 | I | 26,500 | skip |
| S5 late reader | Qwen3.8-27B NF4 full depth, weight 0.2 | 3,000 | P (≈3,050–3,650 s) | 28,000 | skip |
| S6 decide + write + validate | | 60 | I | 28,800 | required |
| **Total (planned, with readers)** | | **≈ 24,400 (6.8 h)** | | | margin ≈ 1.2 h to the cap, 2.2 h to 9 h |
| **Total (without readers, the Revision 2 base case until G1)** | | **≈ 17,900 (5.0 h)** | | | margin ≈ 3 h to the cap |

**VRAM [I]:** each T4 has 15 GB.

- Readers run one per GPU, two in parallel where both fit, e.g. 14B NF4 at about 9 GB.
- Layer-streamed likelihood models (GLM, Kimi) take both GPUs one stage at a time.
- Peak VRAM per stage is part of PRI-11's report, and any stage over 14 GB per GPU fails the profile.

**Disk:** the Kimi INT3 build is 1.19 TB [P], which is far above 20 GB of working disk. It is streamed from the mounted input. PRI-11 must confirm streaming throughput on the rerun; otherwise we use the IQ2 slices.

**Training compute (the real bottleneck) [I]:** the Kaggle GPU quota is about 30 h/week (not yet recorded, PRI-7), with 12 h sessions. The local Mac has no CUDA [V]. One 14B LoRA stage-1 pass over about 190k pool rows likely needs more than one session. Training 4–5 readers × 5 folds ourselves is **not feasible** in 3 weeks.

### 5.1 Training compute allocation (Revision 2: encoders and likelihoods first)

| Work | Hardware | Est. cost | Basis | When |
|---|---|---:|---|---|
| Classical + external, 5 folds × 3 seeds + full fit | Kaggle CPU | ≈ 3 h CPU (no GPU quota) | PR #4: 693 s TF-IDF fit + ≈ 700 s per fold | Dec 26–28 |
| Hyperparameter sweep (LR vs SGD, iterations, `max_features`), Vivek step 5 | Kaggle CPU | ≈ 6–10 h CPU, about 12 configs on cached features | I | Dec 27–30 |
| UltraBERT-380M, 5 folds × 3 seeds | T4 | ≈ 5 GPU-h | I | Dec 27–29 |
| DeBERTa-v3-large, 5 folds × 3 seeds (base first as a smoke test) | T4 | ≈ 10 GPU-h | I | Dec 28–31 |
| GLM-5.3 + Flash train-side features (2,699 rows) | 2×T4 | ≈ 3 GPU-h | P (1 s/row int4, 2.9 s/row Flash) | Dec 29–31 |
| Kimi-K3 train-side features | 2×T4 | ≈ 1–2 GPU-h | P | Jan 1–2 |
| **Subtotal before G1** | | **≈ 19–20 GPU-h** | | fits one week of quota (≈ 30 h) |
| Own reader (at most one, only if G1 passes and Q1 says so) | 2×T4 | ≤ 20 GPU-h | I | Jan 2–6 |
| Specialists (GPT class-tagged Qwen3-4B, triangle fusion fit) | T4 | ≈ 4 GPU-h | I | Jan 3–8 |

Readers are **imported** (released weights + OOF, Q1), so their training cost is zero. The audit costs about 2 GPU-h: re-predict 2 folds to check `leak_free`.

**Effect of Revision 2.** Our own GPU spend before G1 drops from "most of the quota on readers" to about 20 GPU-h on cheap, per-fold, multi-seed members. That leaves the week of Jan 2 (about 30 h) for specialists, one optional reader, and repeat runs.

---

## 6. Phase and ticket specifications

Owners follow the team split:

- **Gamora:** app and model code.
- **Groot:** Kaggle packaging, notebooks infra, profiling, quotas.
- **Rocket Raccoon:** independent verification of each definition of done.
- **Drax:** specs and architecture review.
- **Prince:** decisions.

"DoD" means the definition of done; each item is a check that someone can run.

### Phase M2: Foundations (Dec 22–26)

#### PRI-9: Prompt-grouped folds + replay CV harness (P0). Owner: Gamora. Verify: Rocket.
- **Design:** §3. Modules are `src/data_prep.py` (folds, extended from PR #4), `src/replay.py`, `src/metrics.py` and `src/labels.py`.
- **Interfaces:**
  - `make_folds(train_df, n=5, seed=42) -> Series[prompt_id→fold]`
  - `replay(candidate, oof, fold_sets, regime, seeds) -> DataFrame`
  - `compare(a, b) -> dict`
- **Validation:** unit tests on synthetic data, then the harness-trust check in §3.7.
- **Compute:** CPU only, under 5 min for 30 seeds × 3 regimes on the TF-IDF member.
- **Dependencies:** PRI-5 (done) and PRI-6 (official data). It blocks PRI-10, 13, 14, 15 and 25.
- **Risks:**
  - The replay may not track the LB. Mitigation: report ρ vs LB from submission #5 on. If ρ < 0.5, revisit k and α before G2.
  - Too few rows per sample, making it noisy. Mitigation: pool folds within a seed and use 30 seeds.
- **DoD:**
  1. `pytest tests/cv` passes, including an assertion of prompt-disjoint folds and a test that sampled k follows the regime within ±0.05 of the target mean over 10k prompts.
  2. Running the TF-IDF baseline through `replay` prints mean/sd for all three regimes, public/private/all.
  3. The OOF→LB gap of a known pipeline lies in 0.01–0.04, or the deviation is explained in the PR.
  4. PRI-25 is implemented as the first consumer of the shared fold function; there is no second fold implementation. PR #4's notebooks switch to it as well.

#### PRI-25: 5-fold StratifiedGroupKFold for the TF-IDF baseline. Owner: Gamora.
- **Design:** the baseline gets `--cv` mode using the shared fold function (`src/data_prep.get_cv_splits`), reporting mean ± SD over 5 folds plus replay-default.
- **Revision 2:** this ticket also carries Vivek's step 5, a 5-fold CV that chooses the classical model.
  - **Grid:** LR vs SGDClassifier × iterations (SGD `max_iter` ∈ {25, 50, 100}, so the reported runs converge; LR `max_iter` ∈ {300, 1000}) × TF-IDF `max_features` ∈ {(35k, 60k), (40k, 60k), (75k, 100k)} for (word, char).
  - **Nesting:** TF-IDF matrices are cached per fold so the grid is cheap. The choice is made with an inner split of the training folds, or reported with the caveat that it was picked on the same OOF.
  - **Readout:** the selected config's OOF goes to the store.
- **Dependencies:** PRI-9's fold function. It can ship in the same PR or immediately after.
- **DoD:**
  1. A grid table (mean ± SD over 5 folds × 3 seeds, plus replay-default) appears in the PR.
  2. The chosen config and the reason are stated.
  3. A test covers fold disjointness.
  4. vkkhosla is the reviewer.

#### PRI-10: OOF store + external holdout panel. Owner: Gamora.
- **Design:** `src/oof_store.py` (§2.4), plus `members_board.py`, which builds a table of members with grouped, replay and per-class recall scores and the pairwise error-overlap matrix (Jaccard of error sets).
- **External holdout:** about 300 same-prompt panels from public sets, prompt-disjoint from both the train prompts and the pool used for training (filtered by PRI-12's similarity rule). It is frozen as `holdout/panel_v1.parquet` with its hash recorded.
- **Dependencies:** PRI-9 and PRI-12 (for the disjointness filter). It blocks PRI-17.
- **Risk:** the external panel is shifted, since host outputs were cleaned [P]. Mitigation: use it only as a second opinion for transfer; it never accepts a change alone.
- **DoD:**
  1. `store.write` rejects malformed OOF; this is tested with NaN rows, wrong column order, rows that don't sum to 1 and `leak_free=false`.
  2. The board renders for at least 2 members.
  3. The holdout is hashed and documented, with zero prompt overlap against train and pool (asserted).

#### PRI-11: Offline inference template + runtime/VRAM profiler (P0). Owner: Groot (Gamora for member hooks).
- **Design:**
  - `notebooks/infer.ipynb` imports `src` from the attached private dataset `ntl-code`, with no pip installs. Wheels come from an attached wheels dataset.
  - It runs `configs/pipeline.yaml` through `src/budget.py`.
  - S0 preflight includes the CUDA assert, both-layout glob, empty-input detection, a timed read, and copying weights to `/tmp` where that is faster [P: 4,884 → 2,866 s].
  - `profile.json` records wall time, peak VRAM and peak RAM per stage.
  - A **scale test** runs the pipeline on 4,000 rows built from train passages, because the public test.csv has 3 rows.
- **Dependencies:** PRI-8 (done). It blocks PRI-13 and PRI-23.
- **Risks:**
  - Read slowness varies by session [P]. Mitigation: S0 timing feeds the budgets.
  - Hard-coded paths. Mitigation: a grep check in CI for `/kaggle/input/` literals outside `paths.py`.
- **DoD:**
  1. The template runs offline on Kaggle to COMPLETE and writes a valid submission.
  2. `profile.json` exists for a 4,000-row scale run.
  3. Deleting one member's input makes the run fail loudly in S0, or skip with a logged reason if that member is optional. This is tested.
  4. A forced budget overrun of one stage yields the previous checkpoint's valid submission. This is tested.

#### PRI-12: External pool curation. Owner: Gamora.
- **Design:** `pool/build.py` takes the public sources (Open Pool v23 [P], Claude CC0 24k set [P], others) through these filters, in order:
  1. format: single paragraph, 40–250 words, no `**` or newlines;
  2. exact and near-duplicate removal against train (MinHash, Jaccard ≥ 0.8);
  3. prompt-similarity filter against train prompts (cosine ≥ 0.20 dropped);
  4. per-label typography match;
  5. gemini-3.7-flash drift filter: drop or down-weight rows with em dashes, since train has about 1% and drifted sets about 70% [P];
  6. Kimi rows restricted to "high" reasoning, which match the host best [P].

  The output is `pool/filtered_vN.parquet` plus `pool/report.md`, with per-label counts and typography stats vs train.
- **Licence gate:** every source's licence is recorded. Sources with no licence are excluded from the "licence-clean" pool variant.
- **Dependencies:** PRI-2 (generated-data rules; staff answers already cover public datasets [V]). It blocks PRI-14.
- **Validation:** a cheap proxy reader (TF-IDF SGD or Qwen3-0.6B LoRA) trained on the pool vs train-only, compared through §3.6.
- **Risk:** reweighting toward host style hurt in one leak-free test [P]. Mitigation: filters are accepted one at a time through replay.
- **DoD:**
  1. The report shows per-label typography within ±5 pp of train after filtering, or the exceptions are listed.
  2. The proxy-reader ablation passes §3.6 (not worse than train-only).
  3. Zero overlap with the holdout prompts is asserted.

### Phase M3: Members (Dec 26–Jan 2)

**Order (Revision 2, per Vivek):**
1. PRI-15: classical + external, then encoders.
2. PRI-13: GLM-5.3/Flash likelihoods, then Kimi.
3. PRI-14: large readers. These come only after G1 and, by default, are imported rather than trained.

PRI-15 and PRI-13 are on the critical path; PRI-14 is not.

#### PRI-13: Native likelihoods (GLM-5.3, GLM-5.3-Flash, PB115; Kimi-K3). Owner: Gamora (Groot mirrors weights).
- **Design:**
  - **Features:** layer-streamed int4 GLM-5.3 (≈1 s/row [P]) and IQ3 Flash. Per passage they produce the mean, tail mean, p10 and moments of the token log-probs, minus the same under a reference model.
  - **PB115:** 115 token features reduced to 3 columns by LR + GBM, trained per fold [P].
  - **Kimi-K3:** INT3 or IQ2 likelihood with GLM-5.3 as the reference, plus a layer-69 probe [P].
  - **Fusion:** as in §2.1, targeting `{glm-5.3, glm-5.3-flash, claude-fable-5}` and `{kimi-k3}`.
  - **Mirrors:** use only live mirrors, `tbn12321/*-mirror2` or the jinghengwu originals; the jamesliebel copies were emptied [P]. Run llama.cpp with `--seq-batch 4` or a post-Nov-25 build [P].
- **Compute:** precompute the train-side features once, about 2,699 rows × (1 + 2.9) s for GLM ≈ 3 h GPU. Test-side features are computed inside the notebook.
- **Dependencies:** PRI-9 and PRI-11. It blocks PRI-16 and PRI-17.
- **Risks:**
  - Weight or licence availability. Mitigation: record the licence first, as in the ticket's acceptance criteria.
  - Score corruption. Mitigation: a checksum test that re-scores 50 rows at batch 1 and checks a token-level correlation above 0.999.
  - Runtime. Mitigation: contested rows only, plus a budget guard.
- **DoD:**
  1. A licence and availability table for GLM-5.3, GLM-5.3-Flash and Kimi-K3.
  2. Leak-free OOF for the fusion stages.
  3. The replay shows a gain on recall for the three target classes, with no other class worse by more than 0.01.
  4. A profile at 4,000 rows within the S4a/S4b budgets.

#### PRI-14: LoRA readers (last in M3; after G1). Owner: Gamora.
- **Revision 2 scope:** the default is to import released readers, not to train them. Training one reader of our own is allowed only if G1 passes and budget remains (§5.1). Vivek's order puts bigger models last, and this follows it.
- **Design:**
  - **Recipe** [P]: the backbone is truncated to its first K layers. Six layers (25/40/55/70/85% depth + last) are mean-pooled with a softmax mix and fed to a linear head. LoRA r16/α32, label smoothing 0.05, max_len 384.
  - **Group reader:** reads up to 4 passages of a predicted prompt group, read twice in forward and reverse order [P: +0.024 LB].
  - **Two-stage training:** only for the late 27B. Stage-2 fine-tuning gave +0.04 CV but 0 to +0.02 on the LB [P].
  - **Reuse first:** if Q1 clears, import the released readers' weights and OOF (q14_seth, q38_mix, q25_v5e2, q14_gfl, q8_mix) as members after an OOF audit. Our own GPU time then goes to **one** new reader on a different backbone or data mix, to add diversity.
- **Compute [I]:** each new reader costs about 1–2 Kaggle sessions per fold for stage 1. Budget at most 25 GPU-h in total for new readers before G1.
- **Dependencies:** PRI-9, PRI-12, PRI-11 (for profiling) and G1. It feeds PRI-16 and PRI-17 but no longer blocks the first stack (Revision 2).
- **Risks:**
  - Leaky imported OOF. Mitigation: audit by re-predicting 2 folds ourselves, with tolerance |ΔBA| ≤ 0.01.
  - Quota exhaustion. Mitigation: the reuse-first rule.
- **DoD:**
  1. Imported readers are audited and in the OOF store with `leak_free=true`, or a documented decision to skip readers is recorded. The original ticket's target of at least 4 readers across at least 3 backbones applies only if import is chosen.
  2. An early/mid vs last-layer readout comparison table for at least 1 backbone.
  3. Each reader profiled at 4,000 rows.

#### PRI-15: Classical + external data, then encoders (first in M3). Owner: Gamora, building on Vivek's PR #4.
- **Design:**
  - **Classical member, first:** PR #4's word/char TF-IDF + metadata + SGDClassifier trained with external data.
    - Accept it only after the §3.8 checks: the rule-4 per-fold prompt filter, 3 seeds, one public LB reading, and OOF in the §2.4 format.
    - Then add stylometry features (punctuation rates, curly-quote and dash rates) and choose the model via the PRI-25 grid.
  - **Encoders, second:** UltraBERT-380M and DeBERTa-v3 (base as a smoke test, then large), with ModernBERT-large if time allows. Each runs 5 folds × 3 seeds, with OOF averaged over seeds. They are trained on train + filtered external rows (the same pool as the classical member), with external rows never scored.
  - **Weighted score:** after each new member, refit stacker A (§4.1) and record the paired replay delta. This is Vivek's steps 2–3.
  - **Keep rule:** encoders stay if they pass §3.6 in the stack. Vivek reports that DeBERTa is already useful in the blend (0.3156 → 0.3467 with DeBERTa-base) [reported]; the PRI-10 board records its error overlap.
- **Compute [I]:** see §5.1. Classical runs on CPU; encoders take about 15 GPU-h for 2 encoders × 5 folds × 3 seeds.
- **Dependencies:** PRI-9 (folds) and PRI-12 (filtered pool). The classical member can start on PR #4's pool and be re-run once PRI-12 lands. It blocks PRI-17.
- **DoD:**
  1. The classical + external member has leak-free OOF, 3 seeds, and a public LB reading. Its BA is reported before and after the rule-4 filter.
  2. At least 1 encoder has leak-free OOF averaged over 3 seeds.
  3. The paired replay delta of each addition to stacker A is recorded.
  4. Error-overlap and per-class recall are on the board.
  5. A runtime profile at 4,000 rows.

### Phase M4: Specialists, first stack, checkpoint (Jan 2–6)

#### PRI-16: GLM/Fable triangle + GPT class-tagged specialist. Owner: Gamora.
- **Design:**
  - **Triangle:** the PRI-13 fusion is the triangle specialist. This ticket adds its contested-row policy (top-3 holds a triangle class) and margin carry-over.
  - **GPT specialist:** a Qwen3-4B LoRA reads each passage under each "Model: <gpt-class>" tag. The 4 tags give 54 tag-difference features, fused into the 4 GPT columns on rows whose top-2 is GPT [P: 0.730 → 0.733].
- **Dependencies:** PRI-13 for the triangle; the GPT specialist needs only PRI-9 (PRI-14 optional). It blocks PRI-19.
- **DoD:**
  1. Both specialists have OOF.
  2. Replay shows a recall gain on the targeted classes, with no other class worse by more than 0.01.
  3. Runtime is within S4d.

#### PRI-17: First stacker + ensemble gate. Owner: Gamora.
- **Design:** §4, with stackers A and B compared. It produces the first full pipeline notebook and one public submission.
- **Gate:** the public score must beat **0.756**; otherwise it doesn't beat a public fork.
- **Dependencies:** PRI-10, PRI-13 and PRI-15 (PRI-14 optional since Revision 2). It blocks PRI-18, 20 and 21.
- **DoD:**
  1. Replay results for the stack in all three regimes.
  2. The public LB score is recorded, along with the gap to 0.826 and to 0.835.
  3. A ranked list of the next 3 priorities by expected gain per GPU-hour.

#### PRI-18: Jan 6 checkpoint (gate G2). Owner: Prince decides; Drax prepares the gate review.
- See §7, G2. **DoD:**
  1. Entry confirmed before Jan 6, 23:59 UTC.
  2. The solo vs merge decision recorded.
  3. A gate memo with score, gap, risks and the M5 plan.

### Phase M5: Polish (Jan 6–10)

#### PRI-19: Remaining specialists. Owner: Gamora.
- **Clusters:**
  - Gemini Flash 3.6/3.7/3.8;
  - GPT-5.6 siblings + kimi-k3;
  - Claude-mid (opus-4-8, sonnet-5, opus-4-6).
- **Tools:** ATLAS family contrasts with the Kimi margin carried in [P].
- Gemini 3.7/3.8 specialists and unmatched fresh API data were reported as null [P]. Each cluster therefore gets a specialist **or** a documented "not worth it" decision with its replay evidence.
- **DoD:**
  1. Each cluster has a decision record.
  2. Per-class recall deltas are recorded on replay.

#### PRI-20: Calibration + BA decision rule. Owner: Gamora.
- **Design:** §4 items 4–7. **DoD:**
  1. Each option (T, b, half-Sinkhorn) has an accept or reject result with §3.6 evidence across 30 seeds.
  2. The final rule is written into `pipeline.yaml` and the plan.

#### PRI-21: Prompt-group context at test time. Owner: Gamora.
- **The rules question is answered:** staff say "feel free to explore any relationships" [V]. The remaining blocker on PRI-2 is only a formality.
- **Scope:** a soft group reader (PRI-14) and group-level features only. Hard assignment is out of scope (§4.7).
- **Validation:** grouping must run inside `candidate` on replay samples. The clustering precision and recall on replay samples are reported, since k is small and singletons must not be forced into groups.
- **DoD:**
  1. A replay ablation in all 3 regimes.
  2. Kept only if it passes §3.6.

#### PRI-22: Private-LB robustness review. Owner: Rocket Raccoon (independent); Drax reviews.
- **Design:** for each candidate, report the following:
  - replay default, `k1` and `k3`;
  - the `ba_priv` distribution under α = 1, 2 and 5 class mixes;
  - external holdout BA;
  - public LB, where available;
  - per-class recall, and error overlap among members.

  Flag any candidate whose public LB rank disagrees with its replay rank by 2 or more places.
- **DoD:**
  1. A shortlist table of candidates with all of the metrics above.
  2. A robustness ranking with a stated rule, e.g. ranked by the replay `ba_priv` 10th percentile.

### Phase M6: Lock down (Jan 11–13)

#### PRI-23: Full 9 h dry-run + pruning (gate G3). Owner: Groot (Gamora prunes).
- **Design:** submit the exact candidate notebooks on Kaggle so the hidden rerun at full scale is the dry-run. Pruning ranks members by `replay gain / runtime minutes` and drops from the bottom until projected time is ≤ 7.5 h.
- **DoD:** see §7, G3.

#### PRI-24: Final 2 selections + reproducibility package. Owner: Prince selects; Groot packages.
- **Selection rule:**
  - **Pick 1:** the most robust candidate (top of PRI-22's ranking).
  - **Pick 2:** a different-lineage or higher-variance candidate, or the licence-clean variant if pick 1 uses an unresolved-licence input.
- **Package:** git tag, notebook versions, dataset versions, `run_manifest.json`, training notebooks, and a licence table. These are the winner's obligations [V].
- **DoD:**
  1. Both picks are shown as selected on Kaggle before Jan 13, 23:59 UTC.
  2. A tag such as `final-2027-01-13` exists and the archive is reproducible from the README.

---

## 7. Decision gates

| Gate | Date | Go if all hold | No-go action |
|---|---|---|---|
| **G0: harness trust** | Dec 26 | PRI-9 DoD 1–3 met; the OOF→LB gap of a known pipeline is 0.01–0.04 | Fix k/α or fold logic before any member work is judged |
| **G1: members** | Jan 2 | Classical + external member accepted (§3.8 checks done); at least 1 encoder passes §3.6 in the stack; GLM likelihood fusion working; profile total ≤ 7 h. G1 also decides whether imported readers enter (PRI-14) | Drop the members that failed; spend Jan 2–6 GPU on the best-gain stage only |
| **G2: checkpoint** (PRI-18) | Jan 6, 12:00 UTC (≥ 12 h before entry close) | See the bands below | See the bands below |
| **G3: dry-run** (PRI-23) | Jan 12, 12:00 UTC | Hidden rerun COMPLETE; wall ≤ 8.0 h (from the notebook's own log); manifest shows every member loaded; public score within ±0.006 of the same config's previous read (rerun spread [P]); output validated | Prune to ≤ 7.5 h projected and resubmit by Jan 13, 06:00 UTC; if that also fails, fall back to the last scored config that met these checks |
| **Freeze** | Jan 13, 23:59 UTC | Final picks selected | Kaggle auto-selects; avoid that |

**G2 bands.** The thresholds use public LB, cross-checked with replay-default BA. OOF sits about 0.03–0.04 above the LB [P].

- **Green: public ≥ 0.790 and replay improving.** Stay solo unless a merge brings a different-lineage member with measured low error overlap. Target gold or prize.
- **Amber: 0.756 ≤ public < 0.790.** Continue solo. Cut M5 scope to the two highest gain-per-hour items. Consider a merge only if the partner's public score is ≥ 0.80 and the combined submission count fits the merge cap (5/day × days elapsed [V]).
- **Red: public < 0.756, i.e. we do not beat a public fork.** Pivot. The base becomes the best licence-clean public pipeline, with our validated stages (fusions, specialists, decision rule) added as offset stages. Seriously evaluate a merge.

Merging is Prince's decision. Drax provides the memo.

---

## 8. Dependency graph (from Linear "blocks" relations)

```
PRI-5 ─┐
PRI-6 ─┼─► PRI-9 ─┬─► PRI-10 ─────────────┐
       │          ├─► PRI-13 ─┬─► PRI-16 ─┼─► PRI-19 ─┐
       │          ├─► PRI-14 ─┤           │           │
       │          └─► PRI-15 ─┘           ▼           ▼
PRI-2 ─► PRI-12 ─► PRI-14          PRI-17 ─┬─► PRI-20 ─► PRI-22 ─► PRI-23 ─► PRI-24
PRI-6/7 ─► PRI-8 ─► PRI-11 ─► PRI-13       ├─► PRI-21
                   PRI-11 ─────────────────┼──────────────────────► PRI-23
                                           └─► PRI-18
PRI-9 ─► PRI-25 (proposed: same fold module)
```

**Revision 2:** two changes to the Linear relations are proposed:
- PRI-14 → PRI-16/PRI-17 should become "related" rather than "blocks", because readers are optional and come after G1.
- PRI-15 should be due before PRI-13 (classical and encoders first).

Drax will not change the Linear relations until Prince agrees.

**Critical path (Revision 2):** PRI-9 → PRI-15 and PRI-13 → PRI-17 → G2 → PRI-20/22 → PRI-23 → PRI-24. PRI-11 is a second critical path into PRI-23.

---

## 9. Risk register

| # | Risk | Likelihood | Impact | Mitigation | Fallback |
|---|---|---|---|---|---|
| R1 | Training GPU quota too small for our own readers | Medium after Revision 2 [I] | High | Own training limited to classical, encoders and likelihood features (≈ 20 GPU-h, §5.1); readers imported (Q1); ≤ 20 GPU-h for one optional own reader | Stack classical + encoders + likelihood fusions only |
| R11 | External data inflates CV through same-prompt answers (PR #4 pattern) | Med [P] | High (wrong model choices) | Rule 4 per-fold prompt filter; before/after BA reported; one LB reading per external-data change | Drop the offending sources |
| R2 | Replay CV doesn't track the LB | Med | High | G0 check; ρ tracking from submission #5 | Widen regimes; weight `k1` more |
| R3 | 9 h timeout on the hidden rerun | Med [P] | High (zero score) | Anytime checkpoints, 8 h cap, G3 | Last scored config |
| R4 | Input mirror emptied or removed before the rerun | Med [P] | High | Manifest check in S0; mirror to our own private datasets where the licence allows | Optional members skip; required members fail loudly in a test run, not the final |
| R5 | Licence of a key input unresolved | Med [P] | Medium (prize eligibility) | Licence table; licence-clean variant kept as a final pick | Licence-clean pick (−0.006 to −0.017 public [P]) |
| R6 | Public-LB overfitting / private mix shift | High [P] | Medium | §3.6 rule; Dirichlet mixes; PRI-22 | Robust pick 1 |
| R7 | Leaky imported OOF inflates the stack | Med | High | `leak_free` flag + 2-fold re-prediction audit | Exclude that member from the stacker; at most a fixed late weight |
| R8 | Score corruption in likelihood tooling | Low–Med [P] | Medium | `--seq-batch 4`, 50-row checksum test | Disable that stage |
| R9 | Holiday staff absence | Certain [V] | Low | Rely on existing staff answers; no rule-dependent bets | n/a |
| R10 | Model-read slowness (4–11×) | Med [P] | Medium | S0 timing → budgets; copy to `/tmp` | Skip late stages |

---

## 10. Owners and verification

| Ticket | Owner | Verifier | Reviewer |
|---|---|---|---|
| PRI-9, 10, 12–17, 19–21, 25 | Gamora | Rocket Raccoon | Drax (architecture), Vivek (methodology) |
| PRI-11, 23 | Groot | Rocket Raccoon | Drax |
| PRI-22 | Rocket Raccoon | n/a | Drax |
| PRI-18, 24 | Prince (decision) | Rocket Raccoon (selection confirmed) | Drax memo |

Every PR in this repo has vkkhosla as reviewer.

---

## 11. What is verified vs inferred: summary

- **Verified:**
  - competition facts in §1;
  - the leaderboard lines (Dec 21);
  - staff rulings on deadline, external data, private embeddings and test-set relationships;
  - our baseline scores (0.299 and 0.321);
  - the notebook hardware.
- **Participant-reported (not checked):**
  - test k (1–3, mean about 2–3);
  - stage values (GLM −0.048, Kimi/ATLAS/GPT-LM about −0.007 to −0.009);
  - all per-row runtimes;
  - LB noise SD of about 0.01;
  - the replay r = 0.91 claim;
  - Sinkhorn and Hungarian transfer results;
  - the reader recipe and released-pipeline numbers;
  - mirror status.
- **Inferred (ours):**
  - budget figures for S0, S1, S2b, S4d and S6;
  - the 1.5× scaling of reader times;
  - training quota feasibility;
  - G2 band thresholds;
  - the §3.6 acceptance thresholds;
  - the Dirichlet α = 2 choice;
  - the k probability vectors.

---

## 12. Open questions and assumptions for Vivek to challenge

1. **Q1, reuse vs rebuild.** Revision 2 narrows this question. Our own members (classical + external, encoders, GLM/Kimi features) are trained by us, as Vivek's order sets out. What remains is the large readers. Should they be:
   - (a) imported from the released 767293 pipeline (weights + OOF; 0.732 public with int4 GLM and INT3 Kimi; 0.761 CV [P]), after a 2-fold leak audit and a licence check;
   - (b) one reader trained by us after G1 (≤ 20 GPU-h); or
   - (c) skipped, with the 6,500 s of runtime given to more likelihood coverage?

   **Drax recommends (a), with (c) as the fallback if the audit fails.** The decision is made at G1 on replay evidence.
2. **Q2, replay parameters.** Are k ∈ {1,2,3} with P = (.2, .6, .2), the `k1`/`k3` bounds, and Dirichlet α = 2 for class-mix shift the right test model? Is pooling 5 folds per seed with 30 seeds enough power to detect +0.003?
3. **Q3, acceptance rule.** Is "≥ 80% of seeds positive + CI lower bound > −0.001 + no break of the bounds" too strict or too loose, given the LB noise of about 0.01?
4. **Q4, stacker choice.** Log-linear pool (M + 18 params) as default vs multinomial LR (18M features, C = 0.1). Is nested CV on 2,699 rows enough to pick between them?
5. **Q5, class-bias decision.** Should per-class bias `b` for balanced accuracy be fit at all, given the unknown private mix? Or should we stay with argmax plus temperature?
6. **Q6, two-stage training.** Stage-2 fine-tuning on train helped CV (+0.04) but barely helped the LB [P]. Should all our readers stay stage-1 except the late 27B?
7. **Q7, group signal.** Is a soft group reader worth its runtime (S1 + group reader ≈ 25 min) for a +0.024 reported gain [P], when k may be 1 for a large share of test prompts?
8. **Q8, G2 thresholds.** Are green ≥ 0.790, amber ≥ 0.756 and red < 0.756 the right bands for the Jan 6 decision? Should the merge criteria be stricter?
9. **Q9, runtime cap.** Is 8.0 h with checkpointing too conservative? The released pipeline cut its likelihood stage off at 8.6 h [P].
10. **Q10, encoders: resolved (Revision 2).** They stay in scope and come first in M3 (Vivek). Each must still pass §3.6 in the stack.
11. **Q11, external data weight.** PR #4 weights train rows 2.0 and external rows 1.0, capped at 12,000 per class. Should the cap and the weight be tuned in the PRI-25 grid, or fixed to avoid selecting on OOF?
12. **Q12, seeds.** Is 3 model seeds per fold enough for encoders? Is 30 replay seeds per fold enough to resolve +0.003 (§3.4)?
13. **Assumption A1:** the hidden rerun uses the same accelerator and the same mounted inputs as the committed notebook version.
14. **Assumption A2:** host passages were cleaned, e.g. Gemini em dashes near 0% in train [P]. Fresh API data therefore needs style filtering before it can help.
15. **Assumption A3:** the train label distribution is uniform (150 per class [P]), so no prior correction is needed at train time; class shift is handled only at decision time.

---

## 13. Changelog

**Revision 2, Dec 24:** aligned with Vivek's review of PR #2 and with his PR #4.

| Section | Change |
|---|---|
| §0 | Added Vivek's execution order (step 0). Decision 3 now trains cheap members ourselves and imports large readers. |
| §1 | Added PR #4's reported scores (0.3156 → 0.4994 with external data; DeBERTa-base 0.2530; blend 0.3467), marked unverified. |
| §2.1, §2.3 | Classical and encoders are required members; readers are optional and imported. The layout builds on PR #4's `src/` instead of a new package. |
| §3.2, §3.4 | 3 model seeds per fold for stochastic members. Every fold is resampled with 30 replay seeds, with per-fold seed-averaged BA reported alongside the pooled metric. |
| §3.5 | Rule 4 sharpened: near-duplicate (not only prefix) removal and a per-fold same-prompt filter. |
| §3.8 | New: read-only leakage audit of PR #4's 0.4994, with acceptance checks. |
| §4 | Stacker A is Vivek's "weighted score" (from `blend_predictions`), fit nested. |
| §5, §5.1 | Encoders' runtime raised to 1,500 s; base case without readers is 5.0 h. New training-compute table: about 20 GPU-h before G1. |
| §6 | M3 order is PRI-15 → PRI-13 → PRI-14. PRI-25 carries the LR vs SGD / iterations / `max_features` grid. PRI-14 is optional and after G1. Dependencies updated. |
| §7 | G1 criteria now name the classical, encoder and GLM members. |
| §8 | Critical path now runs through PRI-15 and PRI-13; Linear relation changes proposed. |
| §9 | R1 lowered; R11 added (external-data same-prompt inflation). |
| §12 | Q1 narrowed to the large readers, with a recommendation. Q10 resolved. Q11 and Q12 added. |
