# Plan to reach 0.80+ on Name That LLM: data, weights, compute

Author: Drax (architecture). Date: 2026-12-24. Status: proposal for review (Vivek), decisions for Prince in §7.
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
4. **More data is not the main lever.** It gave large gains early (+0.06 to +0.15 for cheap models) but every posted attempt at the 0.73–0.77 frontier was flat or negative on the LB, including a team's 44k first-party passages [R]. We should generate a *small, host-matched* set (~36k passages, $150–1,200) mainly as a private judge and to train sibling specialists, not a big corpus.
5. **Compute.** The binding constraint is the inference box (Kaggle 2×T4, 9 h, internet off) [V], not training GPUs. Rented GPUs help with training specialists/readers and with extending likelihood-feature training sets; they do not let us run larger models at test time. Total cash: about **$400–1,700**; we ask for a **$1,500 cap** (§7).
6. **Honest odds [I].** Fork reproduced at ≥ 0.765 public: ~80%. ≥ 0.78: ~35%. ≥ 0.80 private: ~10–15% solo. Prize range (≥ ~0.835): ≤ 2%. The single highest-probability route to 0.80+ is a team merger with a ≥ 0.80 team before **Jan 6 23:59 UTC** [V deadline] — a Prince decision.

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
| **0.80** | 0.77 + fixing ~20% of within-family errors (+0.03) | [I]: at 0.769, 23.1 pts of BA are lost; 63–75% (14.6–17.3 pts) are within-family [R D772127], so +0.031 needs 18–21% of them fixed | must fit in the same 9 h: something must be cut or sped up | $200–1,500 (specialists, features, judge data) |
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
- **The M2 MacBook as compute.** ~11 GB usable GPU memory; DeBERTa-large at ~1–3 samples/s; 27B does not fit [R/I, §4.4]. Debugging only.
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

### 2.3 Generating our own passages

**Reachability [V, vendor docs 2026-12-24].** All 18 models are callable today. Traps:
- `gemini-3.7-flash`: the Gemini API silently answers with 3.8; real 3.7 is on **Vertex only, until 2027-01-28**.
- Gemini 3.6/3.7/3.8 Flash prices **double on 2027-01-01** — generate Gemini first.
- Thinking cannot be turned off for gpt-6-astra, all Gemini, claude-fable-5, glm-5.3, glm-5.3-flash, or kimi-k3 on Moonshot (off on Bedrock). Reasoning is billed as output.
- Claude API (2026-10-21 version) rejects `temperature`/`top_p`; diversity must come from prompts.
- New-account spend caps bind before rate limits: Anthropic Start $500/month, OpenAI Build $500/month, Gemini Tier 1 $10 per 10 min.

**Cost [I, from vendor list prices; 120 input + 250 output tokens per passage].** 100k passages per label for all 18 costs $8.7k with no reasoning, $15.1k with +200 reasoning tokens, $56.5k with +1,500; the batch/thinking-off floor is ~$6.1k. Per 1k passages per label (18k passages): **$61 floor, $151 low reasoning, $565 high reasoning.**

**Terms of service [V clause text; I risk].**
- OpenAI permits classifiers trained on outputs "if these models are not distributed" — conflicts with the winner open-source licence only if we win.
- Google, Anthropic: ban competing *models*; a classifier is low risk.
- **Z.ai's API terms ban using GLM output to train any external model.** Generate GLM text from the MIT-licensed open weights (self-host or a third-party host), never via the Z.ai API.
- Moonshot: vague "competitive" clause, medium risk; Bedrock route or open weights avoid it.

**How the host generated text [V official, R reverse-engineered].**
- Official: authentic single-paragraph completions, light cleanup only, 40–250 words, topics from philosophy to creative prose; gemini-3.7 generated before 2026-10-08.
- Community "host_exact" template (not confirmed): `{prompt}\n\nWrite a single paragraph of about {N} words, with no title or headings.`, no system prompt.
- The prompt bank matters more than the template (real vs regenerated AUC ~0.65; 31% of host passages use "we/our" vs 15% in the pool) [R D752199, D753779].
- Settings evidence: kimi-k3 high reasoning; Claude Fable low effort, Opus 4.8 adaptive + low, Opus 4.6/5 defaults; host Gemini has ~0 em dashes and parentheses while fresh Gemini has 10–26% [R].

### 2.4 Recommendation: size and purpose

- **Stage-1 corpus:** Open Pool v23 after §2.5 filters, ≈ 400–450k rows [I]. Do not add other public sets; they are inside it already.
- **First-party host-matched set ("judge + specialist set"):** 2,000 fresh prompts × 18 labels ≈ **36k passages**.
  - Split by prompt: **400 prompts (~7.2k passages) as a frozen private judge, never trained on**; 1,600 prompts (~28.8k) for sibling specialists and likelihood-fusion refits.
  - Cost: **$150–1,200** depending on reasoning settings [I, §2.3], plus ~$50 for a calibration pilot.
  - Why this size: 400 passages per label gives a BA standard error ≈ 0.005 on the judge [I], enough to see +0.01; scale beyond the pool has not moved the LB for anyone [R].
- **Calibration pilot first (Dec 27–28):** for each label, generate 40 reconstructed train prompts × 2–3 candidate settings; pick the setting a train-only classifier recognises best (method of D765509). These pilot rows replay train prompts and are **never** used for training.
- **Optional scale tier** (only if the pilot shows train-vs-ours AUC ≤ 0.70 for a family *and* the judge improves): up to +20k per sibling family (GPT-5.6 trio, Claude 5, Gemini 3.7/3.8). Cap all generation at **$3,000** total, well under the $5k line.

### 2.5 Leak-free split design

1. **Global exclusions before any training** (simpler and stricter than per-fold filtering; costs < 2% of rows [I]):
   Open Pool `flag_near_train_prompt`; Claude-24k replays; `train_regen*`; markbarney 597; any external passage with TF-IDF cosine ≥ 0.3 to any train passage; any text found in train. Variant flag: drop `flag_kb_proxy_after_ruling` rows (licence-clean variant).
2. **Fidelity filters:** keep kimi-k3 rows with `gen_reasoning == 'high'`; drop Gemini rows with em dashes or parentheses; drop gemini-3.7 rows flagged as possible reroutes.
3. **Train CV:** StratifiedGroupKFold by `prompt_id`; score on replay samples of 1–3 passages per prompt (DETAILED_PLAN §3). Random K-fold is badly pessimistic (0.11 vs 0.35) [R].
4. **Private judge:** first-party prompts, cosine < 0.3 to all train and pool prompts, frozen and hashed; a change is accepted only if it wins on both replay CV and the judge. A private fresh set tracked the LB where held-out community sources got the sign wrong twice [R, D752199].
5. **LB:** one submission per accepted change; never select on public LB alone (SE ≈ 0.011) [R].

---

## 3. Weights

| Model | Role | Size / licence | Fits 2×T4 | Fits M2 16 GB | Fits rented | How it gets into the notebook |
|---|---|---|---|---|---|---|
| GLM-5.3 (753B/40B) | Likelihood (label model) | FP8 756 GB; IQ1_S 217 GB; GLM-5.3 Licence (MIT-style) [V] | Only public 1–4-bit segment builds streamed from disk (IQ3 segs ~145 GB; int4 layer store) [R] | No | 8×H200 FP8 / Q4 GGUF [I] | Attach public datasets [R]; too big for our 200 GB private quota |
| GLM-5.3-Flash (321B/18B) | Likelihood | FP8 328 GB; IQ3_XXS ~118–120 GB; MIT [V] | Public IQ3 segments [R] | No | 4–8×H100/H200 | Attach public dataset |
| Kimi-K3 (2.8T/104B) | Likelihood | MXFP4 1,561 GB; Kimi K3 Licence (attribution thresholds) [V] | Only the public INT3-for-T4 build (8 parts, ~1.19 TB) streamed [R] | No | 8×B200/B300 [I] | Attach public parts; cannot mirror |
| Qwen3.8-Max open (2.4T/95B) | Possible likelihood for `qwen3.8-max` | Q1_0 397 GB; custom licence [V] | Like Kimi; a public "v24 assets" input already carries Qwen3.8-Max likelihood [R] | No | 8×H200 at 1-bit | Public input |
| Qwen3.8-27B / Qwen3-14B / Qwen3.5-9B | LoRA readers and specialists | 55.6 / ~28 / 19.3 GB bf16; Apache-2.0 [V] | NF4 inference yes; training 27B on T4 ~35 h [R] | 9B 4-bit only | A100/H100 LoRA | Own adapters as private dataset (MB-scale) |
| DeBERTa-v3, ModernBERT, UltraBERT-380M | Encoders (low priority, §1.3) | 0.4–1.7 GB; MIT / Apache-2.0 [V] | Yes (fp32 for DeBERTa; sdpa for ModernBERT/UltraBERT) | Slow | Yes | Private dataset; UltraBERT needs its modeling code shipped [V/I] |

**Kaggle limits [V/R].** 200 GB per dataset and 200 GB private quota per account; 50 top-level files; 20 GB writable `/kaggle/working`; 29 GB RAM; per-file limit not documented. Staff advice: mount weights as **Kaggle Models** and copy randomly-read files to /tmp to avoid cache stalls [V, D750924]. Disk read speed varies 20–264 MB/s between sessions [R], which is the main runtime risk.

**Licence posture [V/I].** Public weights are allowed. Custom licences (GLM, Kimi, Qwen-Max, Gemma ToU) are exempt from the winner open-source grant under §2.5.a.3. Licence work matters only if we place in the money.

---

## 4. Compute plan

### 4.1 Options (prices 2026-12-24)

| Option | GPU | $/GPU-h | Good for | Limits | Tag |
|---|---|---|---|---|---|
| Kaggle (free) | 2×T4 | 0 | Rehearsals of the 9 h notebook; Kimi/GLM features at the *test-time* quantisation; encoders | ~30 h/week per account, 12 h sessions, no bf16/FA2; Saturday quota-reset queues | R (V staff for queues) |
| Kaggle TPU | v5e-8 | 0 | Qwen-8B LoRA 14× faster than 2×T4 | 20 h/week; torch-xla friction | R |
| Colab Pro+ | H100 80 GB / RTX PRO 6000 96 GB / A100-80 | ~1.50–1.80 / 0.74–1.00 / 0.56–0.89 (at $49.99 per 600 CU) | 14–27B LoRA | Single GPU, 24 h sessions, availability poor since ~Nov 20. **Groot is verifying; his result overrides these numbers** | V plan price; R burn rates |
| Vast.ai | A100-80 / H100 / H200 / B200 | median 1.28 / 2.84 / 4.08 / 7.80 | LoRA; 8×H200 for GLM FP8 | Host reliability varies; 1–5 8-GPU offers seen | V (live API) |
| RunPod | A100-80 / H100 / H200 | community 1.39 / 2.69 / 3.59; secure 2.19 / 4.39 / 5.29 | Same; up to 8 per pod | Per-second billing | V |
| Lambda | 8×A100-80 / 8×H100 / 8×B200 | 3.19 / 4.59 / 7.69 | Large bursts | 8× nodes; no H200 listed | V |
| Together / Fireworks serverless | — | GLM-5.3 $1.26 / $0.70 (Flex) per M input; Flash $0.15; K3 $3.00 | Prompt log-probs via `echo` *if* supported per model (untested) | Precision differs from the T4 builds | V docs; per-model support unknown |
| DeepInfra serverless | — | GLM-5.3-Flash $0.15/$0.50 per M | Cheapest open-weight generation (GLM text without Z.ai ToS) | No prompt log-probs | V |
| MacBook M2 16 GB | 10-core GPU | 0 | Debugging, CPU data filtering | §1.3 | R/I |
| Second MacBook | — | 0 | Same as M2 if reachable | Reachability unknown; Groot checking | — |

### 4.2 Workload budget to Jan 13

| Workload | Where | GPU-hours | Cash | Tag |
|---|---|---|---|---|
| Reproduce and profile the 0.769 notebook (3–5 full rehearsals) | Kaggle 2×T4 | 30–45 | $0 | I |
| Kimi/GLM features on 20–30k held-out pool + first-party rows **at the same builds as test time** | Kaggle 2×T4 (multiple accounts) or 1–2×A100 with the same llama.cpp builds | 20–40 T4-h, or ~10 A100-h | $0–15 | I |
| Sibling specialists: 3 families × Qwen3-14B LoRA, two-stage, 3 seeds | Colab Pro+ or Vast/RunPod A100/H100 | 40–60 | $60–170 | I |
| One stronger 27B reader on filtered pool + first-party (replaces a weaker reader) | H100 80 GB | 15–25 | $45–75 | I (scaled from D764822, D769877) |
| GLM-5.3 FP8 ceiling study (what full precision would add; decides whether int4 store is worth it) | 8×H200 burst, 2–3 h, or Together `echo` test first ($1) | 16–24 | $1–110 | I |
| First-party generation (pilot + 36k) | Vendor APIs (Vertex for Gemini 3.7; open weights for GLM) | — | $200–1,250 | I |
| Colab Pro+ subscription (if Groot confirms availability) | — | — | $50 | V price |
| **Total** | | | **≈ $400–1,700** | I |

Rented GPUs must run with an auto-shutdown and a per-job dollar cap (Groot).

### 4.3 What rented compute cannot fix [I]

The final notebook still runs on 2×T4 in 9 h with public 1–4-bit builds. A feature computed at FP8 for training but IQ3 at test is shifted (int4 vs IQ3 per-token correlation 0.96 [R]). Every fusion head must be trained on features from **the exact test-time build**.

---

## 5. Ranked roadmap to Jan 13

Owners: **Gamora** app code, **Groot** infra/compute/accounts, **Rocket Raccoon** verification, **Drax** specs and gates, **Star Lord** Prince's channel, **Vivek** ML review.
Acceptance for any score change: paired replay-CV wins ≥ 70% of draws *and* judge improvement, then one LB reading (DETAILED_PLAN §3.6).

| # | Step | Dates | Owner | Expected gain [I] | Kill criterion | Parallel with |
|---|---|---|---|---|---|---|
| 1 | **Fork and reproduce the public 0.769 notebook**; mirror small inputs (adapters, features) to private datasets; record wall time per stage | Dec 25–28 | Gamora (run), Groot (inputs, Kaggle Models mounts) | **0.321 → 0.760–0.770** (p ≈ 0.8) | Two runs over 9 h or < 0.755 → fall back to the 0.758 lineage (D771419 reproduced exactly) | 2, 3 |
| 2 | **Harness on the forked stack:** replay CV from public OOFs + per-stage time profile | Dec 26–29 | Gamora; Rocket verifies | 0 (enables every later step) | Harness cannot reproduce a known removal (e.g. GLM off ≈ −0.04) | 1, 3 |
| 3 | **Calibration pilot + first-party judge/specialist set** (Gemini before Jan 1) | Dec 27–Jan 2 | Groot (keys, runners), Gamora (prompt bank, filters) | 0 directly; makes 4–6 measurable | Pilot train-vs-ours AUC > 0.85 for a family → no specialist data for that family | 1, 2 |
| 4 | **Runtime engineering:** Kaggle Models mounts, /tmp copies, drop members with ~0 marginal, to free 1–2 h | Dec 29–Jan 4 | Gamora; Groot | +0.003 to +0.010 (Kimi on more rows; GLM full coverage) | < 45 min freed | 5, 6 |
| 5 | **Likelihood fusion refit on more rows** (20–30k rows at test-time builds) | Dec 30–Jan 6 | Gamora; Groot (compute) | +0.002 to +0.015 | Paired wins < 60% | 4, 6 |
| 6 | **Sibling specialists** (Claude 5-way, GPT-5.6 trio + 5.5/6-astra, Gemini 4-way, GLM/Fable) trained off-Kaggle on filtered pool + first-party; **swap in, do not add** | Dec 30–Jan 8 | Gamora; Groot (GPUs) | +0.000 to +0.025, very uncertain | Within-family judge gain < +2 pts, or stack gain < +0.003 | 4, 5 |
| 7 | **G2 merger decision** (Jan 6 12:00 UTC): our level, candidate teams, submission-count rule | Jan 5–6 | Prince via Star Lord; Drax prepares facts | Only route with a meaningful chance of 0.80+ | — | — |
| 8 | Stronger 27B reader replacing a weaker reader | Jan 2–9 | Gamora | 0 to +0.010 | Stack gain < +0.003 at equal runtime | 6 |
| 9 | Integration, 3 full dry runs ≤ 8 h, choose 2 finals (best + different-lineage) | Jan 9–13 | Gamora; Rocket verifies | protects the score | Any dry run > 8.5 h → drop the last stage | — |

**Cumulative expectation [I].** Base 0.765 (fork) + 0.005 (runtime) + 0.008 (fusion) + 0.010 (specialists) + 0.003 (reader) ≈ **0.79 central, 0.77–0.81 range**. ≥ 0.80 needs steps 4–6 to land near their upper bounds at once.

**Gates.** G0 Dec 28: fork reproduced ≥ 0.760. G1 Jan 2: harness trusted, judge frozen, pilot done. G2 Jan 6: go/no-go + merger. G3 Jan 12: dry run ≤ 8 h. Freeze Jan 13 23:59 UTC.

---

## 6. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Public inputs deleted or emptied before we submit (refused at submit) | Med [R] | Mirror small inputs now; for big builds, keep a fallback variant that skips the stage |
| Disk I/O variance pushes the run over 9 h | High [R: 20–264 MB/s] | Time guards per stage; target ≤ 8 h on slow sessions |
| Public/private shake-up (different class mix, SE ~0.01) | High [V/R] | Select on replay CV + judge, not public LB |
| Generated data off-style → hurts | Med-high [R] | Pilot calibration; judge-gated; specialists only |
| Spend caps / account approval slow API generation | High [V] | Start with batch on existing accounts; Bedrock for Claude/Kimi if caps bind |
| Gemini prices double Jan 1; gemini-3.7 Vertex ends Jan 28 | Certain [V] | Gemini generation Dec 27–31 |
| Bots cannot submit or accept rules on Kaggle | Certain [I] | Prince/Vivek accounts submit; bots prepare notebooks |
| ToS (Z.ai, OpenAI distribution) | Low-med [V/I] | GLM text from open weights; licence review only if prize range |

---

## 7. Decisions for Prince (bots cannot make these)

| # | Decision | Recommendation |
|---|---|---|
| D1 | Strategy: fork the public 0.769 stack as base, instead of building our own ladder | **Yes.** The old ladder cannot reach 0.77 by Jan 13 |
| D2 | Budget cap for compute + API | **$1,500**, hard ceiling $3,000 (generation alone ≤ $3,000, under the $5k staff line) |
| D3 | API keys: which vendor accounts may be used (OpenAI, Anthropic or Bedrock, Google **Vertex**, DashScope, Moonshot or Bedrock) | Approve existing accounts; Vertex is required for real gemini-3.7. Keys stay out of the repo (Groot) |
| D4 | Rented GPU approval: provider (Vast or RunPod), max $/h (8×H200 bursts ≈ $35–42/h) | Approve with auto-shutdown and per-job cap |
| D5 | Kaggle accounts: whose GPU quota bots may use, who submits | Prince and Vivek submit; quota from all team accounts |
| D6 | Seek a team merger before Jan 6 23:59 UTC | Decide by Jan 5; Drax prepares the facts |
| D7 | Encoder work (PR #3 M3 priority, agreed with Vivek) | Drop to optional under the fork strategy (§1.3) — needs Vivek's agreement |

**Bots can do alone:** steps 1–2 and 4 design, all specs and filters, the prompt bank, data filtering on the Open Pool, analysis of public OOFs, verification. Anything needing Kaggle submission, paid APIs or rented GPUs waits for D2–D5.

---

## 8. Changes to `docs/DETAILED_PLAN.md`

- **Kept:** replay CV, leakage rules (rule 4 becomes the global exclusion in §2.5), acceptance rule, gates and freeze date.
- **Changed:** base is the forked public stack, not our own members. M3 order (classical → encoders → GLM) becomes: fork → runtime → fusion refit → specialists. Encoders optional.
- **Added:** first-party private judge (§2.4) as a second acceptance check.
- **PR #4** (TF-IDF+SGD) is off the critical path; its value is as harness practice.

## 9. Unknowns and how to resolve them

| Unknown | How to find out | Owner |
|---|---|---|
| What gets teams above 0.78 | Not public; watch forum after Jan 14; meanwhile within-family experiments | Drax |
| "Bi-Cluster" readers | Read the 0.769 notebook code during step 1 | Gamora |
| Per-model `echo` log-probs on Together/Fireworks | $1 test call | Groot |
| Kaggle per-file limit, P100 status, Colab availability | Groot's compute check | Groot |
| Host reasoning settings per label | Calibration pilot (step 3) | Gamora |
| Whether bots can reach the second MacBook | Groot | Groot |
