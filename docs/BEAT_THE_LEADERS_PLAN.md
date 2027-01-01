# Plan to reach 0.80+ on Name That LLM: data, weights, compute

Author: Drax (architecture). Date: 2026-12-24. Status: Revision 8. Decisions are in §7.

> **Rev 8 (2026-12-30):** status, targets and next steps changed after the re-base on the 0.783 lineage (public 0.783) and the stopped refit work. See `docs/REV8_STATUS.md`. It supersedes §0.6 (odds), §4.2 (compute allocation) and the status of §5 steps 1, 4, 5 and 6. Everything else stands.
Scope: docs only. This plan supersedes the *strategy* in `docs/DETAILED_PLAN.md` (build our own member ladder) but keeps its validation design (replay CV, leakage rules, gates). §8 lists what changes.

**Evidence tags.** Every factual claim carries one:
- **[V] verified:** official competition page, staff post, Kaggle API, vendor docs or model card, read on 2026-12-24.
- **[R] reported:** a participant or third party says so; not reproduced by us.
- **[I] inferred:** our own reasoning or arithmetic.

Discussion links: "D767293" means `https://www.kaggle.com/competitions/name-that-llm/discussion/767293`.

---

## 0. Answer in one page

1. **Where we stand.** Public 0.321, level with the official starter (0.322) [V]. The board on 2026-12-24 16:42 UTC [V]: #1 0.849, #10 (last prize) 0.835, gold line 0.803 (rank 32), silver line 0.768 (rank 567), 33 teams ≥ 0.80, 11,350 teams. The best public notebook scores 0.769 [V] and about 1,500 teams sit on forks of it [I].
2. **Where 0.80+ comes from.** Nobody above about 0.78 has published a method [R, all 229 topics read]. The public lineage explains 0.32 → 0.77: LoRA LLM readers trained on the community pool (to ~0.70), own-weight GLM-5.3/Flash likelihoods (+0.026 to +0.048, the largest single lever), then Kimi-K3 likelihoods, sibling "duels" and a GPT sibling model (each +0.007 to +0.009) [R]. The last 0.08 is unexplained. 63–75% of the remaining errors are a wrong sibling inside the right lab [R, D772127]; that is where the gap must be [I].
3. **Decision: fork the public 0.769 notebook as our base now, and spend our effort only on the within-family gap.** Building our own ladder from 0.32 cannot reach 0.77 by Jan 13; the public stack is allowed (public weights and datasets are fine, staff, D752084 [V]) and gives about +0.44 in days.
4. **More data is not the main lever.** It gave large gains early (+0.06 to +0.15 for cheap models), but every posted attempt at the 0.73–0.77 frontier was flat or negative on the LB, including a team's 44k first-party passages [R]. **Zero budget (team decision, 2026-12-24):** we use only free public data. That means Open Pool v23 plus the few free sets not already inside it, leak-filtered and licence-listed under PRI-12 (≈ 400–450k rows before the licence audit; 259k full and 199k licence-clean after it, PR #7). A frozen holdout panel of host-like public passages stands in for the first-party judge we no longer generate.
5. **Compute: free Kaggle quota only.** The binding constraint is the inference box anyway (Kaggle 2×T4, 9 h, internet off) [V].
   - **Team quota:** ~30 T4-h/week plus 20 TPU v5e-8 h/week [R].
   - **TPU** trains Qwen LoRA specialists ~14× faster than T4 [R].
   - **T4** runs rehearsals and computes likelihood features at the exact test-time builds.
   - **M2 and Kaggle CPU** build the data pool.
   - **Cash:** $0.
6. **Honest odds, zero budget [I].**
   - Fork reproduced at ≥ 0.765 public: ~80% (unchanged).
   - ≥ 0.78: ~30%.
   - ≥ 0.80 private: ~7–10%.
   - Prize range (≥ ~0.835): ≤ 1%.

   The money mostly bought measurement (a host-style judge) and training speed, not a known score lever, so the drop is modest. We compete as one Kaggle team, "THE LLMINATI" (D6), with the team's Kaggle quota (D5).

---

## 1. Where the 0.80+ scores come from

### 1.1 Score ladder of the public lineage (one-change LB ablations unless marked CV)

| Step | Score / gain | Runtime on 2×T4 | Source | Tag |
|---|---|---|---|---|
| Starter TF-IDF + LR | 0.322 | CPU, minutes | Official notebook; ours 0.321 | V |
| n-gram (TF-IDF char+word, SGD) on 190k pool rows | 0.50 OOF alone | < 30 s CPU at test | D767293, D769877 | R |
| One LoRA Qwen reader (8B–27B), two-stage: pool, then train.csv | 0.63–0.68 public alone | 14B: 15–17 min per 2.7k rows; 27B NF4: ~55–70 min per 4k rows | D754860, D769877, D767293 | R |
| Stack of 4–6 readers + n-gram, LR stacker (C 0.1, balanced) | ~0.695 public, 0.692 clean CV | ~4–5 h | D767293 | R |
| **GLM-5.3 + GLM-5.3-Flash own-weight likelihood fusion** | **+0.026 (first added) to +0.048 (switched off in the 0.744 notebook)**; CV +0.040 to +0.044 | ~2.5 h (IQ3 segments; int4 layer store ~1 s/row) | D767293, D769677, D772127 | R |
| Kimi-K3 likelihood (INT3 for T4, GLM as reference) + layer-69 probe | +0.007 to +0.009 | ~2 h for ~150 selected rows, ~71 min of it disk waits | D767293, D769677, D769877 | R |
| ATLAS per-label LoRA duels (GPT / Claude / Gemini families) | +0.007 to +0.009 | ≤ 6,300 s cap; 66 s in one run | D769677, D767293 | R |
| Class-tagged GPT sibling LM | +0.007 | ~9 min | D769677 | R |
| Late 27B reader, group reader, PB115 GLM head, Phi-4 / Mistral / "Bi-Cluster" readers, sibling odds | +0.002 to +0.024 each; 0.727 → 0.769 overall | fills the 9 h | D767293, D769877, notebook list | R |

Rerun noise on identical code is ±0.002 to 0.006 and public-LB standard error is ≈ 0.010–0.012 [R, D762099, D767293]. Treat any single |Δ| < 0.005 as noise.

### 1.2 Minimum sets and their cost

| Target | Minimum set | Evidence | Inference cost (2×T4) | Our cash cost |
|---|---|---|---|---|
| **0.70** | 4–6 public LoRA readers + n-gram + LR stacker | [R] D767293 | ~5 h | $0 (public weights) |
| **0.745** | 0.70 set + GLM-5.3/Flash likelihood fusion | [R] D767293, D769677 | ~7.5 h | $0 (public 117 GB + 145 GB GLM builds) |
| **0.77** | Public 0.769 notebook: above + Kimi INT3 + probe, ATLAS, GPT CLM, late 27B, Bi-Cluster / Phi-4 / Mistral readers | [V] scores, [R] composition | ~8.5–9 h, little slack | $0 |
| **0.80** | 0.77 + fixing ~20% of within-family errors (+0.03) | [I]: at 0.769, 23.1 pts of BA are lost; 63–75% (14.6–17.3 pts) are within-family [R D772127], so +0.031 needs 18–21% of them fixed | must fit in the same 9 h: something must be cut or sped up | $0 under the zero budget (free TPU/T4 quota, public data) |
| **0.835 (prize)** | 0.77 + fixing ~40–45% of within-family errors (+0.066) | [I]; no public evidence of any method that does this | — | unknown |

**What the top teams likely have that the public does not [I, from indirect evidence]:**
- Better own-weight likelihood engineering. Team #3 built the Kimi INT3-for-T4 weights; team #11 found a GLM scoring bug worth +0.010–0.012; team #12 published the Kimi probe [R].
- Host-faithful training data. A 27B reader went 0.596 → 0.711 on one fold when its generated data grew from 29k to 250k [R, D764822], and kimi-k3 only matches the host with reasoning on [R, D752766].
- Stronger within-family models. One team's own 27B reader reached 0.86 within Claude vs 0.78 for the public stack [R, D769877] — yet adding it to the stack cost −0.008 because of runtime and blending. The signal exists; integration is the problem [I].

### 1.3 What will not work (with numbers; all [R] unless marked)

- **Test-time grouping / Hungarian / prompt clustering / Sinkhorn.** LB 0.697 vs 0.710; 0.690 → 0.663; within-group Sinkhorn 0.651 vs 0.754. The hidden test has ~1–3 passages per prompt, so there is little structure to exploit (offline gain +0.000 at 1 per prompt, +0.007 at 3) [D767293, D769262, D769877, D772127].
- **Adding more readers to the strong stack.** −0.008 three times; Mistral/OLMo/Granite −0.004 to −0.010 [D769877, D768433]. Replacing is possible; stacking more is not.
- **Encoders on top of a strong stack.** "+0.00" [D769307]; DeBERTa removal at a 0.638 base only −0.005 [D754426]. This contradicts the M3 priority agreed in PR #3 for a build-from-scratch path; under the fork strategy encoders are low value [I].
- **More generic pool data or reweighting.** Reweighting −0.012 to −0.113; keeping the most host-like 30% −0.004; first-party 44k and 14.5k sets "add nothing" on top of the pool [D762094, D753779, D769877].
- **Likelihoods from non-label open models** (Gemma-4-12B, Qwen3.8-27B): −0.002 to −0.007. **GLM hidden-state probes:** −0.0096. **Pseudo-labelling:** ±0.001. **GBM stacker:** 0.646–0.655 vs LR 0.680. **Saerens EM / balanced counts:** −0.005 or worse [D767293, D770705, D772127].
- **Running label models at native precision on Kaggle.** GLM-5.3 is 753B, Kimi-K3 2.8T, Qwen3.8-Max 2.4T; only 1–3-bit builds streamed from disk run on 2×T4 [V model cards; R public builds].
- **The M2 MacBook as compute.** ~11 GB usable GPU memory; DeBERTa-large at ~1–3 samples/s; 27B does not fit [R/I, §4.1]. Debugging only.
- **Our own ladder from 0.32 (PR #3/PR #4 path) as the main line.** PR #4's TF-IDF+SGD at 0.4994 OOF equals the n-gram member already in the public stack (0.50) [R]. It stays useful as harness practice, not as a score lever [I].

---

## 2. More data: sources, rules, cost, design

### 2.1 Rules (exact)

| Rule | Text / ruling | Tag |
|---|---|---|
| External data | §2.6.a: "publicly available and equally accessible to use by all Participants … at no cost", or the §2.6.b Reasonableness Standard | V |
| Generated data | "Effectively 'buying' more training data via token spend beyond the value of a possible prize ($5k) would be considered unreasonable." Self-generated data "within reasonable cost" need **not** be published | V (staff, D752084, 2026-10-28/29) |
| Public community datasets and public LoRA weights | "fine to train on" / "fine to use", including proxy-made public datasets | V (D752084) |
| Benchmarks proxy | Not for generating training data | V (D752084) |
| Private sharing | Not allowed outside the team (§3.5.d) | V |
| Competition data | Never use a dataset that redistributes train.csv (§2.4.b), e.g. HF `sangramrout/name-that-llm-halo-train` | V rule; R card |
| Winner obligations | CC-BY 4.0 / OSI code; reproducible training + inference code, including how derived data was made (§2.5, §2.8, D769763). Incompatible-licence inputs are exempt from the open-source grant (§2.5.a.3) | V |
| Unanswered | CC BY-SA / non-commercial training data; removed datasets; post-ruling proxy rows. Staff away until early January | V (open threads) |

### 2.2 Public sources

| Source | Rows | Licence | Leak risk | Fidelity | Use |
|---|---|---|---|---|---|
| Open Pool v23 (`crtproduction/name-that-llm-open-pool`, 2026-12-18) | 482,593 from 87 sources; qwen3.8-max only 5,816, gemini-3.7-flash 11,584, others 18.8k–39k | CC BY-SA 4.0 field; per-row source licences | 2,309 rows flagged near a train prompt (mostly Claude); 22,941 post-ruling proxy rows | Host-vs-pool AUC ~0.79; TF-IDF recognises 23% of rows | **Main stage-1 corpus**, after filters in §2.5 [V/R] |
| Claude CC0 24k (`kaanefekeles`) | 24,153 | CC0 | **3,857 train-prompt replays** — drop | Settings chosen by pilot | Claude specialist data [V/R] |
| adisak 111k / Kimi high-low 4.5k | 111,480 / 4,516 | CC BY 4.0 | Low (prompt-overlap filtered) | Per-row settings logged | Already in Open Pool; use Kimi pairs to check reasoning setting [V/R] |
| c0nn1e Gemini 3.7/3.8 pairs | 8,748 | CC BY-SA 4.0 | Low | Em dashes 10–16% vs ~0 in host | Gemini specialist only after typography filter [V/R] |
| markbarney 597, prvsiyan `train_regen*` | 597 / 1,726 | CC BY | **High: written for train prompts** | — | Never in grouped CV [V/R] |
| HF `sangramrout/...halo-train` | 122,895 | — | **Contains official train text** | — | **Do not download** [R/I] |
| ~20 other community sets | 3k–135k | mixed | mostly low | mostly already inside Open Pool | No separate use [I] |

### 2.3 Generating our own passages: out of scope (zero budget)

The team ruled out all paid generation on 2026-12-24 (Revision 2). The research stays here because it explains what we give up.
- **Reachability [V, vendor docs 2026-12-24].** All 18 models are callable today. Real gemini-3.7 is on Vertex only, until 2027-01-28, and Gemini Flash prices double on 2027-01-01.
- **Cost [I].** About $61–565 per 1k passages per label, depending on reasoning settings. Z.ai's API terms forbid training on GLM output.
- **What we lose [I].** First, a private judge of fresh host-style passages, which tracked the LB where held-out community sources did not [R, D752199]. Second, extra data for the thinnest labels (qwen3.8-max 5,816 rows, gemini-3.7-flash 11,584). The evidence says more volume would not have moved the LB much [R, §1.3], so the loss is mostly in *measurement*, not in model strength.
- **Free generation is not a substitute [I].** On Kaggle 2×T4, label models generate far too slowly: GLM-5.3-Flash at 1–3 bits is "impractical" for generation [I, models research]. Free API tiers (e.g. Gemini 3.8 Flash at ~20 requests/day [R]) are too small and are excluded by the zero-API decision.

### 2.4 Recommendation: size and purpose (free sources only)

- **Training pool:** Open Pool v23 after the §2.5 filters, ≈ 400–450k rows [I]. Do not add other public sets: they are inside it already, except the Claude CC0 24k set (new-prompt rows only, ~20.3k) and adisak's Kimi high/low pairs (used to check the Kimi filter).
- **Licence list:** recorded per source from the pool's `source_license` column and each dataset's Kaggle licence field. Two variants:
  - *full*: all rows that pass the leak and fidelity filters.
  - *licence-clean*: CC0 / CC BY / CC BY-SA / MIT / Apache only, with no post-ruling Benchmarks-proxy rows.

  If staff later rule against share-alike or proxy rows, we switch variants without retraining the pipeline code.
- **Free judge, replacing the first-party set [I]:** a frozen **holdout panel** of ~400 pool prompts (≈ 5–7k passages).
  - Selection: the most host-faithful pool rows, scored by a train-only classifier (Open Pool fidelity weights), spread over all 18 labels.
  - Isolation: at least 0.3 cosine away from all train prompts, and removed from every training set.
  - It is a weaker judge than fresh first-party text, because held-out community sources once got the LB sign wrong [R]. So it is a *second* check only. A change needs a Tier 1 gate pass on train rows first (`docs/REPLAY_CV.md`); the panel is a diagnostic on pool-distribution rows and does not decide; the LB is a veto.

### 2.5 Leak-free split design (built under PRI-12)

1. **Global exclusions before any training.** These are simpler and stricter than per-fold filtering, and cost < 2% of rows [I]. They also remove the need for per-fold pools; per-fold prompt similarity is still *reported* as a check (PRI-12 AC).
   - Open Pool `flag_near_train_prompt`.
   - Claude-24k train-prompt replays (3,857).
   - `train_regen*` rows, and the markbarney 597-row set.
   - Exact or near-duplicate text of any train passage (normalised 150-char prefix + MinHash/TF-IDF cosine ≥ 0.8).
   - Any external passage with TF-IDF cosine ≥ 0.3 to any train passage of the same topic cluster, and any pool prompt with cosine ≥ 0.3 to a reconstructed train prompt.
2. **Fidelity filters.**
   - Keep kimi-k3 rows with `gen_reasoning == 'high'` (or unknown, weighted down).
   - Drop Gemini rows with em dashes or parentheses, and gemini-3.7 rows flagged as possible reroutes.
   - Drop text with line breaks, markdown, refusals, and lengths outside 40–250 words.
3. **Train CV:** StratifiedGroupKFold by `prompt_id`, scored on replay samples of 1–3 passages per prompt (DETAILED_PLAN §3). Random K-fold is badly pessimistic (0.11 vs 0.35) [R].
4. **Holdout panel:** as in §2.4, frozen and hashed.
5. **LB:** one submission per accepted change. Never select on the public LB alone (SE ≈ 0.011) [R].

---

## 3. Weights

| Model | Role | Size / licence | Fits 2×T4 | Fits M2 16 GB | How it gets into the notebook |
|---|---|---|---|---|---|
| GLM-5.3 (753B/40B) | Likelihood (label model) | FP8 756 GB; IQ1_S 217 GB; GLM-5.3 Licence (MIT-style) [V] | Only public 1–4-bit segment builds streamed from disk (IQ3 segs ~145 GB; int4 layer store) [R] | No | Attach public datasets [R]; too big for our 200 GB private quota |
| GLM-5.3-Flash (321B/18B) | Likelihood | FP8 328 GB; IQ3_XXS ~118–120 GB; MIT [V] | Public IQ3 segments [R] | No | Attach public dataset |
| Kimi-K3 (2.8T/104B) | Likelihood | MXFP4 1,561 GB; Kimi K3 Licence (attribution thresholds) [V] | Only the public INT3-for-T4 build (8 parts, ~1.19 TB) streamed [R] | No | Attach public parts; cannot mirror |
| Qwen3.8-Max open (2.4T/95B) | Likelihood for `qwen3.8-max` | Q1_0 397 GB; custom licence [V] | A public "v24 assets" input already carries Qwen3.8-Max likelihood [R] | No | Public input |
| Qwen3-8B / 14B, Qwen3.5-9B, Qwen3.8-27B | LoRA readers and specialists | 16–56 GB bf16; Apache-2.0 [V] | NF4 inference yes; 14B LoRA training ~7 h+ on 2×T4, 27B ~35 h [R] | 9B 4-bit inference only | Own adapters as private dataset (MB-scale) |
| DeBERTa-v3, ModernBERT, UltraBERT-380M | Encoders (optional, §1.3) | 0.4–1.7 GB; MIT / Apache-2.0 [V] | Yes | Slow | Private dataset; UltraBERT needs its modeling code shipped [V/I] |

**Kaggle limits [V/R].** 200 GB per dataset and 200 GB private storage quota; 50 top-level files; 20 GB writable `/kaggle/working`; 29 GB RAM; per-file limit not documented. Staff advice: mount weights as **Kaggle Models** and copy randomly-read files to /tmp to avoid cache stalls [V, D750924]. Disk read speed varies 20–264 MB/s between sessions [R]; this is the main runtime risk.

**Licence posture [V/I].** Public weights are allowed. Custom licences (GLM, Kimi, Qwen-Max, Gemma ToU) are exempt from the winner open-source grant under §2.5.a.3.

---

## 4. Compute plan (free only)

### 4.1 What we have

| Resource | Capacity | Good for | Limits | Tag |
|---|---|---|---|---|
| Kaggle GPU, 2×T4 | ~30 h/week (team quota); 12 h sessions | 9 h rehearsals; Kimi/GLM features at the *test-time* builds; inference of readers | No bf16/FA2; Saturday quota-reset queues; disk I/O variance | R (V staff for queues) |
| Kaggle TPU v5e-8 | 20 h/week (team quota); 9 h sessions | **LoRA training of specialists/readers: ~14× faster than 2×T4 for Qwen3-8B** | torch-xla/JAX friction; adapters must then run on T4 | R (D754657) |
| Kaggle CPU sessions | 4 cores, ~30 GB RAM, 12 h; no weekly GPU quota | Data pool build, n-gram members, stackers | Slow for anything neural | R |
| M2 MacBook, 16 GB | ~11 GB usable GPU memory | Data pool build (CPU), debugging, small checks | No 14B+ training; DeBERTa-large ~1–3 samples/s | R/I |

Whether scoring reruns of a submission count against the weekly GPU quota is **unknown** [U]; we assume they do not, but plan as if rehearsals do.

### 4.2 Allocation to Jan 13 (3 weeks)

The team's Kaggle quota (D5): ~90–100 T4-h and ~60–70 TPU-h to Jan 13 [I]. The weekly split is tracked in Linear PRI-28.

| Workload | Where | Hours | Tag |
|---|---|---|---|
| Reproduce and profile the 0.769 fork (3–4 full rehearsals) | 2×T4 | 30–40 | I |
| Final integration dry runs (3) | 2×T4 | 27 | I |
| Kimi/GLM features on 10–20k held-out pool rows at the test-time builds (fusion refit) | 2×T4 | 15–30 | I (scaled from ~2,400 s/pass and 1–3 s/row) |
| Sibling specialists: 3 families × Qwen3-8B/14B LoRA, two-stage, 1–3 seeds | TPU v5e-8 | 25–45 | I (14× speed-up [R]) |
| Data pool build (PRI-12) | M2 or Kaggle CPU | 2–6 CPU-h, no quota | I |
| **GPU total** | | **~70–100 T4-h + 25–45 TPU-h** | I |

Within this quota it fits only if rehearsals are trimmed to 2 before integration [I]. Dropped for lack of compute: own 27B reader (35 h on T4 [R]), the GLM FP8 ceiling study, and encoders beyond a smoke test.

### 4.3 What compute cannot fix [I]

The final notebook still runs on 2×T4 in 9 h with public 1–4-bit builds. Every fusion head must be trained on features from **the exact test-time build** (int4 vs IQ3 per-token correlation 0.96 [R]). That rule now also saves money: the feature work must run on Kaggle T4 anyway.

---

## 5. Ranked roadmap to Jan 13

Owners:
- **Gamora:** app code.
- **Groot:** infra and Kaggle quota.
- **Rocket Raccoon:** verification.
- **Drax:** specs, gates and the PRI-12 spec.
- **Star Lord:** coordination.
- **Vivek:** ML review.

Acceptance for any score change that can be fitted without train leakage (Tier 1): the train-distribution gate in `docs/REPLAY_CV.md` (default dBA ≥ +0.005 with bootstrap CI lower > 0 and positive in ≥ 80% of seeds; balanced ≥ +0.003; k1 and k3 ≥ −0.002; no non-target label loses > 1 pt recall), scored through the decision on held-out train rows. Pool replay and the holdout panel are diagnostics (pool distribution) and never decide. The LB is a veto, not a confirmation. Changes inside the fork's own members use the LB once per change (Tier 2).

| # | Step | Dates | Owner | Expected gain [I] | Kill criterion | Parallel with |
|---|---|---|---|---|---|---|
| 1 | **Fork and reproduce the public 0.769 notebook** (approved D1, in progress); mirror small inputs to private datasets; record wall time per stage | Dec 24–28 | Gamora; Groot (inputs, Kaggle Models mounts) | **0.321 → 0.760–0.770** (p ≈ 0.8) | Two runs over 9 h, or < 0.755: fall back to the 0.758 lineage (D771419 reproduced exactly) | 2, 3 |
| 2 | **Harness on the forked stack:** replay CV from public OOFs + per-stage time profile | Dec 26–29 | Gamora; Rocket verifies | 0 (enables every later step) | Harness cannot reproduce a known removal (e.g. GLM off ≈ −0.04) | 1, 3 |
| 3 | **PRI-12 leak-filtered public pool + holdout panel + licence list** | Dec 25–30 | Drax spec → Gamora (or a worker) code; Rocket verifies ACs | 0 directly; feeds 5–6 | Filters remove > 15% of rows: review thresholds before use | 1, 2 |
| 4 | **Runtime engineering.** First test: drop or replace Kimi-K3, which PRI-11 measured at 3,603 s for 260 rows (Vivek review). Then Kaggle Models mounts, /tmp copies, and dropping members with about 0 marginal gain, to free 1–2 h. Add a 7.5 h wall-clock guard and a missing-mount fallback in the harness runner, so slow disks or a deleted community mount skip optional late stages instead of hitting 9 h | Dec 29–Jan 4 | Gamora; Groot | +0.003 to +0.010 (Kimi on more rows; GLM full coverage) | < 45 min freed | 5, 6 |
| 5 | **Likelihood fusion refit on more rows** (10–20k pool rows at the test-time builds, Kaggle T4) | Dec 31–Jan 6 | Gamora; Groot (quota) | +0.002 to +0.012 | Tier 1 gate fails (`docs/REPLAY_CV.md`): default dBA < +0.005, CI lower ≤ 0, or positive in < 80% of seeds. The earlier 60%-wins rule on pool rows is retired | 4, 6 |
| 6 | **Sibling specialists** (Claude 5-way, GPT 5-way, Gemini 4-way, GLM/Fable) on the filtered pool, trained on TPU v5e-8; **swap in, do not add**: each specialist either replaces a slow reader (e.g. bicl_mistral, 29 min) or acts only as a top-2 sibling reranker, never as another 18-class head (Vivek review) | Dec 30–Jan 8 | Gamora | +0.000 to +0.020, very uncertain | Tier 1 gate fails (`docs/REPLAY_CV.md`): default dBA < +0.005, CI lower ≤ 0, positive in < 80% of seeds, balanced < +0.003, k1 or k3 < −0.002, or a non-target label loses > 1 pt recall. The panel's within-family gain is a diagnostic only | 4, 5 |
| 7 | **G2 score and risk review** (Jan 6 12:00 UTC) | Jan 5–6 | Drax; Rocket verifies; the team decides | Protects the score: decides which stages stay for the final week | — | — |
| 8 | Integration, 3 full dry runs ≤ 8 h, choose 2 finals (best + different-lineage) | Jan 9–13 | Gamora; Rocket verifies | Protects the score | Any dry run > 8.5 h: drop the last stage | — |

**Cumulative expectation [I].** Base 0.765 (fork) + 0.005 (runtime) + 0.006 (fusion) + 0.007 (specialists) ≈ **0.783 central, range 0.765–0.80**. ≥ 0.80 now needs every step at its upper bound.

**Gates.**
- G0, Dec 28: fork reproduced at ≥ 0.760.
- G1, Jan 2: harness trusted and pool and panel frozen.
- G2, Jan 6: score and risk review.
- G3, Jan 12: dry run ≤ 8 h.
- Freeze: Jan 13 23:59 UTC.

---

## 6. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Public inputs deleted or emptied before we submit (refused at submit) | Med [R] | Mirror small inputs now; for big builds, keep a fallback variant that skips the stage |
| Disk I/O variance pushes the run over 9 h | High [R: 20–264 MB/s] | Time guards per stage; 7.5 h wall-clock guard that skips optional late stages (step 4); target ≤ 8 h on slow sessions |
| Public/private shake-up (different class mix, SE ~0.01) | High [V/R] | Select on the Tier 1 train-distribution gate, not public LB or the panel |
| Free Kaggle quota too small (D5) | Med-high [I] | Use TPU for training; trim rehearsals; weekly budget in PRI-28 |
| Holdout panel misleads (community text ≠ host text) | Med [R] | Panel is a diagnostic only; the Tier 1 gate on train rows decides |
| Staff rule against CC BY-SA, non-commercial or post-ruling proxy rows | Low-med [V open question] | Licence-clean variant ready from PRI-12 |
| Agents cannot submit or accept rules on Kaggle | Certain [I] | Agents prepare notebooks; kernels run on Kaggle as team submissions (5 per day) |

---

## 7. Decisions

**Team decisions, 2026-12-24 to 2026-12-28 [V]:**

| # | Decision | Outcome |
|---|---|---|
| D1 | Fork the public 0.769 stack as base | **Approved**; Gamora is doing it |
| D2 | Budget | **Zero.** No money at all |
| D3 | Paid API generation | **No** |
| D4 | Rented GPUs, paid Colab, paid services | **No** |
| D5 | Compute | **The team's Kaggle quota**, for testing and submissions (~30 T4-h + 20 TPU-h per week, team submissions 5 per day). Second MacBook skipped |
| D6 | Team | **One Kaggle team, "THE LLMINATI"** (formed 2026-12-28). G2 on Jan 6 is the team's score and risk review |
| D7 | Encoder work | **Off the critical path** (agreed in the 2026-12-26 review). One zero-cost check: run the trained UltraBERT-380M 5-fold bundle (< 3 min on T4) in PRI-9 replay CV, only as a within-family tie-breaker for Claude, GPT and Gemini siblings. Keep it only if it passes the acceptance rule in §5 |

**Still open:** none.

**Agents can do alone:** everything in §5 except Kaggle submissions, which are team submissions (5 per day).

---

## 8. Changes to `docs/DETAILED_PLAN.md`

- **Kept:** replay CV, the acceptance rule, gates and freeze date.
- **Changed:**
  - **Base:** the forked public stack, not our own members.
  - **M3 order:** classical → encoders → GLM becomes fork → runtime → fusion refit → specialists. Encoders are optional.
  - **Rule 4:** the per-fold prompt filter becomes the global exclusion in §2.5.
  - **External holdout (PRI-10):** this is the §2.4 holdout panel.
- **PR #4** (TF-IDF+SGD) is off the critical path; its value is as harness practice.

## 9. Unknowns and how to resolve them

| Unknown | How to find out | Owner |
|---|---|---|
| What gets teams above 0.78 | Not public; within-family experiments meanwhile | Drax |
| "Bi-Cluster" readers | Read the 0.769 notebook code during step 1 | Gamora |
| Whether submission reruns use weekly GPU quota | Kaggle quota page after the first fork submission | Groot |
| Kaggle per-file limit, P100 status | Groot's compute check | Groot |

## 10. Changelog

- **Rev 1 (2026-12-24):** first version with paid options (API generation, rented GPUs, $1,500 cap).
- **Rev 2 (2026-12-24):** the team's zero-budget decision.
  - Generation, rented GPUs and paid Colab removed.
  - The first-party judge is replaced by a free holdout panel from public data.
  - Compute is Kaggle GPU + TPU quota and the M2 only.
  - The own 27B reader is dropped.
  - Odds lowered (§0).
  - D1–D4 recorded.
- **Rev 3 (2026-12-24):** D5 recorded (the team's Kaggle quota; second MacBook skipped). Linear board aligned: new tickets PRI-26 (fork), PRI-27 (runtime), PRI-28 (quota). PRI-14 and PRI-21 cancelled.
- **Rev 4 (2026-12-24):** D6 (team setup) recorded; G2 becomes a score and risk review. D7 (encoders) still open.
- **Rev 5 (2026-12-27):** the approving ML review folded in.
  - D7 decided: one UltraBERT tie-breaker check, then encoders are off the critical path.
  - Step 4 starts with a Kimi-K3 audit and adds a 7.5 h wall-clock guard and missing-mount fallback.
  - Step 6 specialists must replace a slow reader or act as top-2 rerankers.
  - Team setup reopened for a decision before Jan 6.
  - The PRI-12 pool is now 259k full / 199k licence-clean rows after the licence audit (PR #7).
- **Rev 6 (2026-12-28):** D6 updated: one Kaggle team, "THE LLMINATI". G2 is the team's score and risk review.
- **Rev 7 (2026-12-28):** wording tidied.
- **Rev 8 (2026-12-30):** re-based on the public 0.783 notebook (scored 0.783); refit and Kimi-drop work stopped; second candidate 0.796 notebook running; replay-on-pool acceptance gate replaced by held-out train rows; two-lineage finals policy. Details in `docs/REV8_STATUS.md`.
- **Rev 8 (2026-12-31):** train-distribution promotion gate (`docs/REPLAY_CV.md`, Tier 1). The step 5 and step 6 kill rules and the general acceptance rule change from pool replay / panel to the Tier 1 rule; pool replay and the panel are diagnostics.
