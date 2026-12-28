# Pool build report (PRI-12)

Aggregate numbers only; no train text. Regenerate with `python -m pool.build --data-dir <dir> --out <dir> --seed 42`.

## Headline

- Rows in: 487,320 (Open Pool 482,593 + Claude-24k new rows 4,727; 19,426 Claude rows already in the pool were skipped).
- Rows surviving steps 2-3: 265,196. **Total removal fraction: 45.58%** ⚠️ above the 15% flag level.
- `pool_full.parquet`: 259,347 rows
- `pool_clean.parquet`: 199,009 rows
- `holdout_panel.parquet`: 5,402 rows
- Holdout panel: 400 prompt clusters, sha256 `a1d1ca4760b00b8d609b5208eadc46438e110efcc6bb1c2d213bf276190dffdf`.
- Runtime 6.0 min (load 0.3, similarity 4.9, select + write 0.6). Peak RAM: main process 6.77 GB, worker processes 1.23 GB resident in total at the end of the similarity pass (jobs=6); sum 8.00 GB.

## Revision notes (licence audit, PRI-29 section B)

| output | before: rows / clusters / min per label | after: rows / clusters / min per label |
|---|---|---|
| pool_full | 459,103 / 50,256 / 5,436 | 259,347 / 40,282 / 3,707 |
| pool_clean | 419,554 / 49,515 / 5,141 | 199,009 / 33,871 / 1,345 |
| holdout_panel | 7,119 / 400 / 200 | 5,402 / 400 / 202 |

Changes: (1) `pool_clean` no longer contains CC BY-SA (was 98,831 rows); share-alike rows stay in `pool_full` and may appear in the evaluation-only panel. (2) Sources whose page does not name a non-proxy origin are removed from every output (see the origin review below). (3) `licences.csv` has one row per source: the previous version listed `prvsiyan/prvsiyans-extended-name-that-llm-dataset` twice because its rows carry two spellings of the same licence (4,317 rows `CC BY 4.0`, 266 rows `Attribution 4.0 International (CC BY 4.0)`) and the table was keyed on (source, licence string); the two groups share no text and no id, so no row was duplicated. The Kaggle page says CC BY 4.0. Panel selection is now a greedy cover that holds the 400-cluster budget.

## Input columns

Open Pool v23 (`ntl_open_pool.parquet`): `id`, `text`, `model`, `lab`, `prompt_group`, `source_dataset`, `source_file`, `source_license`, `origin_hint`, `n_words`, `also_in`, `n_sources`, `max_cos_train`, `max_sim_train_prompt`, `style_score`, `flag_kb_proxy`, `flag_gemini37_routing_risk`, `flag_near_train_prompt`, `flag_train_prompt_regen`, `prompt_canon`, `panel_labels`, `prompt_evidence`, `gen_reasoning`, `gen_reasoning_evidence`, `gen_reasoning_raw`, `gen_route`, `gen_served_model`, `gen_date`, `flag_kb_proxy_after_ruling`, `match_weight`, `w_both`, `src_w`, `panel_w`, `w`.

Claude-24k (`claude_generations.parquet`): `id`, `model`, `text`, `prompt_id`, `prompt_type`, `prompt`, `n_target`, `user_message`, `words`, `api_settings`, `api_model`, `stop_reason`, `input_tokens`, `output_tokens`, `stage`, `generated`.

Used: weight = pool `w` (Claude additions 1.0; kimi-k3 multiplied by reasoning setting: high x1.0, default/off x0.5, all others incl. unknown x0.25; nothing dropped for reasoning alone unless `--kimi-keep` is given); prompt = `prompt_canon` + `prompts.parquet:prompt_text` (Claude: `prompt`). Claude replays are marked by `prompt_type == train_prompt_replay`.

## Exclusions by reason

First-match-wins in the order shown. `standalone` = rows the rule would remove on its own.

| reason | removed (marginal) | standalone | % of rows in |
|---|---|---|---|
| unknown_label | 0 | 0 | 0.000 |
| source_proxy | 118,047 | 118,047 | 24.2 |
| source_origin_unconfirmed | 89,745 | 89,745 | 18.4 |
| dup_of_proxy_source | 0 | 104,425 | 0.000 |
| flag_near_train_prompt | 2,283 | 2,309 | 0.468 |
| train_regen | 0 | 0 | 0.000 |
| claude24k_train_replay | 4,304 | 5,069 | 0.883 |
| exact_train_text | 0 | 0 | 0.000 |
| train_prefix150 | 0 | 1 | 0.000 |
| near_dup_train | 0 | 0 | 0.000 |
| train_prompt_sim | 1,154 | 4,923 | 0.237 |
| train_passage_sim | 61 | 708 | 0.013 |
| exact_dup_pool | 0 | 0 | 0.000 |
| kimi_reasoning | 0 | 0 | 0.000 |
| gemini_emdash | 2,926 | 3,614 | 0.600 |
| gemini_parens | 647 | 1,261 | 0.133 |
| gemini37_reroute | 0 | 0 | 0.000 |
| line_break | 22 | 94 | 0.005 |
| markdown | 3 | 67 | 0.001 |
| refusal | 0 | 1 | 0.000 |
| length | 2,932 | 7,879 | 0.602 |

### Threshold sweep (rows with max cosine >= t, before precedence)

| rule | rows |
|---|---|
| passage_cos>=0.2 | 5,344 |
| passage_cos>=0.25 | 1,895 |
| passage_cos>=0.3 | 708 |
| passage_cos>=0.4 | 78 |
| passage_cos>=0.5 | 4 |
| passage_cos>=0.8 | 0 |
| prompt_cos>=0.2 | 11,422 |
| prompt_cos>=0.25 | 6,643 |
| prompt_cos>=0.3 | 4,923 |
| prompt_cos>=0.4 | 3,232 |
| prompt_cos>=0.5 | 2,558 |

Active thresholds: near-duplicate 0.8, prompt 0.3, passage 0.3 (CLI flags). Rows with prompt text: 298,720. Similarity = mean of word 1-2 and char 3-5 TF-IDF cosines (idf from the reference set).

### By label

| label | rows in | claude24k_train_replay | flag_near_train_prompt | gemini_emdash | gemini_parens | length | line_break | markdown | source_origin_unconfirmed | source_proxy | train_passage_sim | train_prompt_sim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5.5 | 23,994 | 0 | 0 | 0 | 0 | 113 | 0 | 0 | 3,031 | 9,523 | 0 | 17 |
| gpt-5.6-luna | 39,028 | 0 | 0 | 0 | 0 | 107 | 4 | 1 | 10,877 | 15,243 | 0 | 20 |
| gpt-5.6-sol | 33,115 | 0 | 0 | 0 | 0 | 93 | 0 | 0 | 11,907 | 9,242 | 0 | 15 |
| gpt-5.6-terra | 36,218 | 0 | 0 | 0 | 0 | 130 | 7 | 2 | 11,369 | 11,994 | 0 | 20 |
| gpt-6-astra | 31,277 | 0 | 0 | 0 | 0 | 50 | 4 | 0 | 12,463 | 7,124 | 0 | 17 |
| gemini-3.1-pro-preview | 19,294 | 0 | 0 | 528 | 120 | 68 | 0 | 0 | 2,280 | 5,553 | 0 | 20 |
| gemini-3.6-flash | 26,046 | 0 | 0 | 1,244 | 80 | 152 | 0 | 0 | 2,888 | 6,817 | 0 | 11 |
| gemini-3.7-flash | 11,584 | 0 | 0 | 1,062 | 211 | 58 | 0 | 0 | 672 | 967 | 0 | 12 |
| gemini-3.8-flash | 31,881 | 0 | 0 | 92 | 236 | 157 | 0 | 0 | 5,309 | 9,510 | 0 | 16 |
| claude-fable-5 | 32,283 | 941 | 459 | 0 | 0 | 226 | 0 | 0 | 4,273 | 3,878 | 20 | 182 |
| claude-opus-4-6 | 31,920 | 938 | 522 | 0 | 0 | 354 | 0 | 0 | 3,718 | 5,561 | 14 | 194 |
| claude-opus-4-8 | 33,713 | 948 | 492 | 0 | 0 | 207 | 0 | 0 | 4,040 | 5,727 | 14 | 202 |
| claude-opus-5 | 27,853 | 449 | 217 | 0 | 0 | 177 | 0 | 0 | 3,858 | 5,462 | 3 | 143 |
| claude-sonnet-5 | 35,838 | 1,028 | 548 | 0 | 0 | 332 | 0 | 0 | 4,926 | 6,989 | 10 | 198 |
| qwen3.8-max | 5,816 | 0 | 0 | 0 | 0 | 27 | 0 | 0 | 403 | 1,271 | 0 | 20 |
| glm-5.3 | 18,841 | 0 | 10 | 0 | 0 | 267 | 0 | 0 | 3,714 | 4,287 | 0 | 19 |
| glm-5.3-flash | 27,678 | 0 | 28 | 0 | 0 | 289 | 7 | 0 | 3,756 | 4,163 | 0 | 24 |
| kimi-k3 | 20,941 | 0 | 7 | 0 | 0 | 125 | 0 | 0 | 261 | 4,736 | 0 | 24 |

### By source (rows in / dropped / kept)

| source | in | dropped | full | clean | panel |
|---|---|---|---|---|---|
| adisak/name-that-llm-generated-passages-18-models | 103,033 | 3,504 | 99,529 | 99,529 | 0 |
| ystsuji/ntl-stage1-pool-union-meta | 50,103 | 50,103 | 0 | 0 | 0 |
| kaanefekeles/ntl-claude-api-generations | 25,365 | 7,102 | 17,905 | 17,905 | 358 |
| drjcfmd/ntl-generated-v2 | 20,400 | 469 | 17,971 | 0 | 1,848 |
| harshitkmr/ntl-google-gen-v1 | 17,798 | 221 | 17,527 | 17,527 | 50 |
| trnhip/ntl-api-gen | 16,818 | 16,818 | 0 | 0 | 0 |
| prvsiyan/name-that-llm-claude-paragraphs | 14,514 | 647 | 13,793 | 13,793 | 74 |
| abdullah1afify/ntl-generations | 14,314 | 14,314 | 0 | 0 | 0 |
| kilupy/ntl-claude-family-passages | 14,148 | 1 | 14,147 | 0 | 0 |
| elliotthankinson/ntl-exact-gens-v3 | 13,359 | 13,359 | 0 | 0 | 0 |
| markbarney/ntl-matched-passages-five-models-1k | 12,954 | 400 | 12,554 | 0 | 0 |
| arxitekton/ntl-claude-gen-v1 | 12,463 | 211 | 11,584 | 11,584 | 668 |
| willrice/name-that-llm-openrouter-harvest | 12,083 | 188 | 10,481 | 10,481 | 1,127 |
| darragh1walsh/ntl-kaggle-ai-gen-run-1 | 7,589 | 7,589 | 0 | 0 | 0 |
| kirderf/ntl-stage1-proxy | 7,562 | 7,562 | 0 | 0 | 0 |
| kiffaz210/ntl-glm53-nebius-gens | 7,323 | 223 | 7,030 | 7,030 | 70 |
| c0nn1e/ntl-gemini-37-38-flash-matched-pairs | 6,836 | 189 | 6,430 | 0 | 217 |
| tadeuhayashida/ntl-gen003-claude-panel | 5,927 | 12 | 5,915 | 0 | 0 |
| kirderf/ntl-proxy-gens | 5,461 | 5,461 | 0 | 0 | 0 |
| adurey/ntl-proxy-gen-20261031 | 4,742 | 4,742 | 0 | 0 | 0 |
| prvsiyan/prvsiyans-extended-name-that-llm-dataset | 4,583 | 443 | 4,140 | 4,140 | 0 |
| elliotthankinson/ntl-tells-v4 | 4,393 | 4,393 | 0 | 0 | 0 |
| vbandaru/ntl-extra-passages-w05 | 4,359 | 4,359 | 0 | 0 | 0 |
| lxdlxdlxd/ntl-synth-generations-v1 | 4,348 | 144 | 3,527 | 3,527 | 641 |
| aswathvanan/ntl-proxy-passages | 4,254 | 4,254 | 0 | 0 | 0 |
| davidpiln/ntl-vertex-gemini-gen | 4,187 | 213 | 3,910 | 3,910 | 64 |
| abhinavsaipodugu/ntl-proxy-gpt-gemini-passages | 3,914 | 3,914 | 0 | 0 | 0 |
| alessandrolair/ntl-kaggle-benchmarks-generated-passages | 3,701 | 3,701 | 0 | 0 | 0 |
| lucasboesen/ntl-free-proxy-generations | 3,674 | 3,674 | 0 | 0 | 0 |
| alperen5252525/ntl-vertex-gemini-proxy-gpt-generations | 3,573 | 3,573 | 0 | 0 | 0 |
| kilupy/ntl-18-model-corpus | 3,359 | 38 | 3,321 | 0 | 0 |
| arxitekton/ntl-claude-gen-v2 | 3,313 | 3,313 | 0 | 0 | 0 |
| coiland1/ntl-newauth-cg | 3,294 | 3,294 | 0 | 0 | 0 |
| parkjinsu1/ntl-kb-proxy-panels | 2,908 | 2,908 | 0 | 0 | 0 |
| pardheev/ntl-proxy-extra-passages | 2,819 | 2,819 | 0 | 0 | 0 |
| michaelsemenoff/ntl-pool-v3 | 2,800 | 2,800 | 0 | 0 | 0 |
| dedruck/ntl-proxy-gen | 2,560 | 2,560 | 0 | 0 | 0 |
| nischaydnk/ntl-topic-synthetic-18llms | 2,538 | 2,538 | 0 | 0 | 0 |
| michaelsemenoff/ntl-own-extra-v1 | 2,532 | 2,532 | 0 | 0 | 0 |
| seyitkaangunes/ntl-extra-api-passages | 2,314 | 42 | 2,045 | 2,045 | 227 |
| kenandemirci/ntl-glm-gemini-generations | 2,279 | 2,279 | 0 | 0 | 0 |
| adisak/kimi-k3-reasoning-passages | 2,248 | 17 | 2,231 | 2,231 | 0 |
| yutoab/ntl-free-proxy-thin-labels | 2,119 | 2,119 | 0 | 0 | 0 |
| mathleteutd/ntl-12-model-proxy-passages | 2,063 | 2,063 | 0 | 0 | 0 |
| vidhikishorwaghela/ntl-own-proxy-generations | 2,018 | 2,018 | 0 | 0 | 0 |
| zeminglii/ntl-own-exact-route-generations | 2,000 | 2,000 | 0 | 0 | 0 |
| zbigniewkirchner/ntl-extra-gpt-passages | 1,949 | 1,949 | 0 | 0 | 0 |
| dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks | 1,942 | 1,942 | 0 | 0 | 0 |
| philipvallen/ntl-pools | 1,628 | 1,628 | 0 | 0 | 0 |
| tadeuhayashida/ntl-claude-fable-5-generations | 1,609 | 23 | 1,559 | 1,559 | 27 |
| danielandresmiranda/ntl-openrouter-glm-kimi | 1,482 | 66 | 1,373 | 1,373 | 31 |
| bingli283/ntl-gen-pilot-v1 | 1,477 | 1,477 | 0 | 0 | 0 |
| trnhip/ntl-proxy-gen | 1,456 | 1,456 | 0 | 0 | 0 |
| chosunghwan/ntl-gemini-new-prompts | 1,440 | 64 | 1,376 | 1,376 | 0 |
| ghazarosbarseghyan91/ntl-host-gpt56-siblings | 1,182 | 1,182 | 0 | 0 | 0 |
| tongyuexiao/ntl-gemini-flash-37-38-collection | 1,048 | 1,048 | 0 | 0 | 0 |
| ankiteshtiwari/ntl-blocks-v1 | 1,027 | 1,027 | 0 | 0 | 0 |
| zitaoxu2002/ntl-proxy-passages-pre-ruling | 1,026 | 1,026 | 0 | 0 | 0 |
| carlosoponce/ntl-own-proxy-passages | 973 | 973 | 0 | 0 | 0 |
| ziyuzhou1207/ntl-zz-proxy-generations | 972 | 972 | 0 | 0 | 0 |
| dophuchung/ntl-proxy-generations | 963 | 963 | 0 | 0 | 0 |
| haileycheng/name-that-llm-same-prompt-passages | 899 | 899 | 0 | 0 | 0 |
| kaplinskiy/ntl-gpt-proxy-passages | 887 | 887 | 0 | 0 | 0 |
| illiadolenko/ntl-generated-corpus-v1 | 882 | 882 | 0 | 0 | 0 |
| jadkutbi/ntl-own-proxy-generations | 874 | 874 | 0 | 0 | 0 |
| simonrba/ntl-pool-extra | 737 | 737 | 0 | 0 | 0 |
| asiralabi/ntl-src | 715 | 715 | 0 | 0 | 0 |
| nuridudak/ntl-130k-clean-passages | 714 | 714 | 0 | 0 | 0 |
| prvsiyan/ntl-own-prompt-generations-v1 | 703 | 703 | 0 | 0 | 0 |
| earthmaker/ntl-own-prompt-generations | 698 | 698 | 0 | 0 | 0 |
| alperen5252525/ntl-public-passage-pool-v1 | 594 | 594 | 0 | 0 | 0 |
| aitahmednasser/ntl-kaggle-ai-gen | 593 | 593 | 0 | 0 | 0 |
| rainycloudss/ntl-free-proxy-fresh-prompts | 513 | 513 | 0 | 0 | 0 |
| keshavatearth/ntl-gpt-new-prompts-v1 | 496 | 496 | 0 | 0 | 0 |
| aniruduh9/ntl-hard-supplement | 495 | 495 | 0 | 0 | 0 |
| coltondowning/ntl-passages-non-claude-classes | 447 | 34 | 413 | 413 | 0 |
| hansamaqht/name-that-llm-glm-extra | 434 | 0 | 434 | 434 | 0 |
| beroli/ntl-benchmark-c2-generated-panels | 432 | 432 | 0 | 0 | 0 |
| beroli/ntl-benchmark-c1-generated-panels | 328 | 328 | 0 | 0 | 0 |
| coltondowning/ntl-panel-completion | 233 | 81 | 152 | 152 | 0 |
| nimithashreea/ntl-proxy-candidate-generations-20261110 | 218 | 218 | 0 | 0 | 0 |
| aridiosilva2/ntl-claude-api-passages-v2 | 112 | 112 | 0 | 0 | 0 |
| toanplam/ntl-fresh-generation-pilot-nov08 | 103 | 103 | 0 | 0 | 0 |
| tamerlanomralinov/ntl-matched-bench-gen-r1 | 50 | 50 | 0 | 0 | 0 |
| mrralphie/ntl-pool-b2m | 30 | 30 | 0 | 0 | 0 |
| dominicjamil/ntl-pools | 10 | 10 | 0 | 0 | 0 |
| swaroopmeher/ntl-public-data-sub1020 | 7 | 7 | 0 | 0 | 0 |

## Per-label counts

| label | pool_full.parquet | pool_clean.parquet | holdout_panel.parquet |
|---|---|---|---|
| gpt-5.5 | 11,075 | 9,618 | 235 |
| gpt-5.6-luna | 12,540 | 11,103 | 236 |
| gpt-5.6-sol | 11,624 | 10,192 | 234 |
| gpt-5.6-terra | 12,460 | 10,989 | 236 |
| gpt-6-astra | 11,386 | 9,948 | 233 |
| gemini-3.1-pro-preview | 10,499 | 9,548 | 226 |
| gemini-3.6-flash | 14,612 | 13,717 | 242 |
| gemini-3.7-flash | 8,400 | 4,362 | 202 |
| gemini-3.8-flash | 15,989 | 11,786 | 572 |
| claude-fable-5 | 21,935 | 15,641 | 369 |
| claude-opus-4-6 | 20,297 | 12,981 | 322 |
| claude-opus-4-8 | 21,758 | 13,931 | 325 |
| claude-opus-5 | 17,275 | 10,760 | 269 |
| claude-sonnet-5 | 21,480 | 13,947 | 327 |
| qwen3.8-max | 3,707 | 1,345 | 388 |
| glm-5.3 | 10,178 | 8,813 | 366 |
| glm-5.3-flash | 18,993 | 17,576 | 418 |
| kimi-k3 | 15,139 | 12,752 | 202 |

### Licences and clusters per output

| licence | pool_full.parquet | pool_clean.parquet | holdout_panel.parquet |
|---|---|---|---|
| CC BY | 180,105 | 180,105 | 2,979 |
| CC BY (README-stated, unverified) | 17,468 | 0 | 0 |
| CC BY-SA | 42,870 | 0 | 2,065 |
| CC0 | 18,904 | 18,904 | 358 |

| output | prompt clusters | min rows per label | thinnest label |
|---|---|---|---|
| pool_full.parquet | 40,282 | 3,707 | qwen3.8-max |
| pool_clean.parquet | 33,871 | 1,345 | qwen3.8-max |
| holdout_panel.parquet | 400 | 202 | gemini-3.7-flash |

`pool_clean` is licence-clean: CC0, CC BY, MIT or Apache-2.0 only. CC BY-SA and any other share-alike or non-commercial licence, unknown licences, README-only licences and post-ruling proxy rows are excluded. **The holdout panel is evaluation-only, so it may contain CC BY-SA rows** (never unknown or post-ruling-proxy rows). Both variants keep their rows' `source_license`; `pool_full` keeps the share-alike rows.

### Source origin review (Benchmarks-proxy ruling)

Staff ruled the Kaggle Benchmarks proxy is not training data. Every source's Kaggle page (title, subtitle, description, README) was read; the verdict and the deciding quote per source are in `origins.csv` and `licences.csv`. A source is kept only if its page names a non-proxy origin. Sources whose text came from the proxy, mixed proxy and other routes, compilations of such sources, pages that state no route, and pages that could not be read (403) are removed from `pool_full`, `pool_clean` and the panel. Rows of kept sources that are also listed under a proxy source (`also_in`) are removed as `dup_of_proxy_source`. Sources missing from `origins.csv` are removed as unconfirmed.

Removed sources: 63 (207,792 input rows); kept sources: 24.

| source | origin | rows_in_input |
|---|---|---|
| ystsuji/ntl-stage1-pool-union-meta | unreadable | 50,103 |
| trnhip/ntl-api-gen | none_stated | 16,818 |
| abdullah1afify/ntl-generations | kaggle_benchmarks_proxy | 14,314 |
| elliotthankinson/ntl-exact-gens-v3 | kaggle_benchmarks_proxy | 13,359 |
| darragh1walsh/ntl-kaggle-ai-gen-run-1 | kaggle_benchmarks_proxy | 7,589 |
| kirderf/ntl-stage1-proxy | kaggle_benchmarks_proxy | 7,562 |
| kirderf/ntl-proxy-gens | kaggle_benchmarks_proxy | 5,461 |
| adurey/ntl-proxy-gen-20261031 | kaggle_benchmarks_proxy | 4,742 |
| elliotthankinson/ntl-tells-v4 | kaggle_benchmarks_proxy | 4,393 |
| vbandaru/ntl-extra-passages-w05 | none_stated | 4,359 |
| aswathvanan/ntl-proxy-passages | kaggle_benchmarks_proxy | 4,254 |
| abhinavsaipodugu/ntl-proxy-gpt-gemini-passages | kaggle_benchmarks_proxy | 3,914 |
| alessandrolair/ntl-kaggle-benchmarks-generated-passages | kaggle_benchmarks_proxy | 3,701 |
| lucasboesen/ntl-free-proxy-generations | kaggle_benchmarks_proxy | 3,674 |
| alperen5252525/ntl-vertex-gemini-proxy-gpt-generations | kaggle_benchmarks_proxy | 3,573 |
| arxitekton/ntl-claude-gen-v2 | kaggle_benchmarks_proxy | 3,313 |
| coiland1/ntl-newauth-cg | none_stated | 3,294 |
| parkjinsu1/ntl-kb-proxy-panels | kaggle_benchmarks_proxy | 2,908 |
| pardheev/ntl-proxy-extra-passages | kaggle_benchmarks_proxy | 2,819 |
| michaelsemenoff/ntl-pool-v3 | aggregator_includes_proxy_or_unstated | 2,800 |
| dedruck/ntl-proxy-gen | kaggle_benchmarks_proxy | 2,560 |
| nischaydnk/ntl-topic-synthetic-18llms | none_stated | 2,538 |
| michaelsemenoff/ntl-own-extra-v1 | kaggle_benchmarks_proxy | 2,532 |
| kenandemirci/ntl-glm-gemini-generations | none_stated | 2,279 |
| yutoab/ntl-free-proxy-thin-labels | kaggle_benchmarks_proxy | 2,119 |
| mathleteutd/ntl-12-model-proxy-passages | kaggle_benchmarks_proxy | 2,063 |
| vidhikishorwaghela/ntl-own-proxy-generations | kaggle_benchmarks_proxy | 2,018 |
| zeminglii/ntl-own-exact-route-generations | kaggle_benchmarks_proxy | 2,000 |
| zbigniewkirchner/ntl-extra-gpt-passages | kaggle_benchmarks_proxy | 1,949 |
| dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks | kaggle_benchmarks_proxy | 1,942 |
| philipvallen/ntl-pools | none_stated | 1,628 |
| bingli283/ntl-gen-pilot-v1 | kaggle_benchmarks_proxy | 1,477 |
| trnhip/ntl-proxy-gen | kaggle_benchmarks_proxy | 1,456 |
| ghazarosbarseghyan91/ntl-host-gpt56-siblings | kaggle_benchmarks_proxy | 1,182 |
| tongyuexiao/ntl-gemini-flash-37-38-collection | aggregator_includes_proxy_or_unstated | 1,048 |
| ankiteshtiwari/ntl-blocks-v1 | none_stated | 1,027 |
| zitaoxu2002/ntl-proxy-passages-pre-ruling | kaggle_benchmarks_proxy | 1,026 |
| carlosoponce/ntl-own-proxy-passages | kaggle_benchmarks_proxy | 973 |
| ziyuzhou1207/ntl-zz-proxy-generations | kaggle_benchmarks_proxy | 972 |
| dophuchung/ntl-proxy-generations | kaggle_benchmarks_proxy | 963 |
| haileycheng/name-that-llm-same-prompt-passages | kaggle_benchmarks_proxy | 899 |
| kaplinskiy/ntl-gpt-proxy-passages | kaggle_benchmarks_proxy | 887 |
| illiadolenko/ntl-generated-corpus-v1 | unreadable | 882 |
| jadkutbi/ntl-own-proxy-generations | kaggle_benchmarks_proxy | 874 |
| simonrba/ntl-pool-extra | aggregator_includes_proxy_or_unstated | 737 |
| asiralabi/ntl-src | none_stated | 715 |
| nuridudak/ntl-130k-clean-passages | aggregator_includes_proxy_or_unstated | 714 |
| prvsiyan/ntl-own-prompt-generations-v1 | kaggle_benchmarks_proxy | 703 |
| earthmaker/ntl-own-prompt-generations | kaggle_benchmarks_proxy | 698 |
| alperen5252525/ntl-public-passage-pool-v1 | aggregator_includes_proxy_or_unstated | 594 |
| aitahmednasser/ntl-kaggle-ai-gen | kaggle_benchmarks_proxy | 593 |
| rainycloudss/ntl-free-proxy-fresh-prompts | kaggle_benchmarks_proxy | 513 |
| keshavatearth/ntl-gpt-new-prompts-v1 | kaggle_benchmarks_proxy | 496 |
| aniruduh9/ntl-hard-supplement | kaggle_benchmarks_proxy | 495 |
| beroli/ntl-benchmark-c2-generated-panels | kaggle_benchmarks_proxy | 432 |
| beroli/ntl-benchmark-c1-generated-panels | kaggle_benchmarks_proxy | 328 |
| nimithashreea/ntl-proxy-candidate-generations-20261110 | kaggle_benchmarks_proxy | 218 |
| aridiosilva2/ntl-claude-api-passages-v2 | unreadable | 112 |
| toanplam/ntl-fresh-generation-pilot-nov08 | kaggle_benchmarks_proxy | 103 |
| tamerlanomralinov/ntl-matched-bench-gen-r1 | unreadable | 50 |
| mrralphie/ntl-pool-b2m | aggregator_includes_proxy_or_unstated | 30 |
| dominicjamil/ntl-pools | none_stated | 10 |
| swaroopmeher/ntl-public-data-sub1020 | aggregator_includes_proxy_or_unstated | 7 |

Sources whose rows carry more than one licence string in the pool (one `licences.csv` row each; the Kaggle page licence is used): `prvsiyan/prvsiyans-extended-name-that-llm-dataset` (Attribution 4.0 International (CC BY 4.0) / CC BY 4.0).

Sources where the Kaggle page licence differs from the pool string: `tongyuexiao/ntl-gemini-flash-37-38-collection` pool ['CC BY'] -> page CC BY-SA.

### kimi-k3 by reasoning setting

Kimi rows kept: full 15,139, clean 12,752, panel 202. Weights multiply the pool's `w`; the panel takes only `high` and `default` kimi rows. Typography columns are the share of rows with the feature (mean words for the last), over all input rows of that setting, compared with train kimi-k3.

| gen_reasoning | rows_in | kept_full | kept_clean | panel | weight_x | emdash | curly | parens | semicolon | mean_words |
|---|---|---|---|---|---|---|---|---|---|---|
| low | 6,993 | 6,910 | 6,910 | 0 | 0.250 | 0.789 | 0.226 | 0.035 | 0.378 | 115.9 |
| default | 5,904 | 2,270 | 2,270 | 88 | 0.500 | 0.663 | 0.401 | 0.077 | 0.375 | 106.0 |
| high | 3,663 | 2,574 | 1,591 | 114 | 1.000 | 0.494 | 0.442 | 0.044 | 0.574 | 116.0 |
| unknown | 2,305 | 1,642 | 238 | 0 | 0.250 | 0.737 | 0.071 | 0.062 | 0.432 | 109.6 |
| off | 1,702 | 1,544 | 1,544 | 0 | 0.500 | 0.416 | 0.434 | 0.054 | 0.263 | 110.7 |
| other | 374 | 199 | 199 | 0 | 0.250 | 0.321 | 0.369 | 0.061 | 0.217 | 104.5 |

Train kimi-k3 (150 rows): em dash 0.520, curly quotes 0.373, parentheses 0.007, semicolons 0.613, mean words 107.4.

## Typography vs train

Share of rows containing the feature (mean words for the last table).

### em dash —

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.133 | 0.205 | 0.214 | 0.157 |
| gpt-5.6-luna | 0.367 | 0.411 | 0.419 | 0.356 |
| gpt-5.6-sol | 0.273 | 0.278 | 0.288 | 0.269 |
| gpt-5.6-terra | 0.227 | 0.294 | 0.302 | 0.305 |
| gpt-6-astra | 0.087 | 0.240 | 0.247 | 0.202 |
| gemini-3.1-pro-preview | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.6-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.7-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.8-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-fable-5 | 0.832 | 0.786 | 0.824 | 0.846 |
| claude-opus-4-6 | 0.753 | 0.712 | 0.741 | 0.885 |
| claude-opus-4-8 | 0.627 | 0.634 | 0.682 | 0.788 |
| claude-opus-5 | 0.813 | 0.797 | 0.844 | 0.911 |
| claude-sonnet-5 | 0.733 | 0.798 | 0.846 | 0.878 |
| qwen3.8-max | 0.033 | 0.060 | 0.068 | 0.067 |
| glm-5.3 | 0.820 | 0.762 | 0.762 | 0.811 |
| glm-5.3-flash | 0.793 | 0.774 | 0.774 | 0.844 |
| kimi-k3 | 0.520 | 0.676 | 0.680 | 0.688 |

### curly quotes

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.467 | 0.612 | 0.627 | 0.455 |
| gpt-5.6-luna | 0.547 | 0.638 | 0.655 | 0.513 |
| gpt-5.6-sol | 0.580 | 0.616 | 0.631 | 0.462 |
| gpt-5.6-terra | 0.480 | 0.623 | 0.640 | 0.521 |
| gpt-6-astra | 0.487 | 0.680 | 0.698 | 0.506 |
| gemini-3.1-pro-preview | 0.060 | 0.350 | 0.366 | 0.257 |
| gemini-3.6-flash | 0.193 | 0.374 | 0.384 | 0.302 |
| gemini-3.7-flash | 0.307 | 0.408 | 0.439 | 0.337 |
| gemini-3.8-flash | 0.260 | 0.403 | 0.417 | 0.383 |
| claude-fable-5 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-4-6 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-4-8 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-5 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-sonnet-5 | 0.000 | 0.006 | 0.006 | 0.000 |
| qwen3.8-max | 0.293 | 0.466 | 0.507 | 0.454 |
| glm-5.3 | 0.000 | 0.000 | 0.000 | 0.000 |
| glm-5.3-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| kimi-k3 | 0.373 | 0.294 | 0.312 | 0.218 |

### parentheses

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.000 | 0.026 | 0.026 | 0.000 |
| gpt-5.6-luna | 0.047 | 0.069 | 0.069 | 0.008 |
| gpt-5.6-sol | 0.013 | 0.032 | 0.033 | 0.004 |
| gpt-5.6-terra | 0.020 | 0.039 | 0.039 | 0.004 |
| gpt-6-astra | 0.013 | 0.031 | 0.030 | 0.004 |
| gemini-3.1-pro-preview | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.6-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.7-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.8-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-fable-5 | 0.027 | 0.056 | 0.034 | 0.011 |
| claude-opus-4-6 | 0.000 | 0.043 | 0.032 | 0.003 |
| claude-opus-4-8 | 0.013 | 0.040 | 0.029 | 0.006 |
| claude-opus-5 | 0.020 | 0.035 | 0.033 | 0.011 |
| claude-sonnet-5 | 0.007 | 0.066 | 0.039 | 0.015 |
| qwen3.8-max | 0.000 | 0.008 | 0.009 | 0.000 |
| glm-5.3 | 0.013 | 0.061 | 0.049 | 0.019 |
| glm-5.3-flash | 0.000 | 0.041 | 0.037 | 0.024 |
| kimi-k3 | 0.007 | 0.042 | 0.039 | 0.015 |

### semicolons

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.607 | 0.413 | 0.417 | 0.583 |
| gpt-5.6-luna | 0.427 | 0.371 | 0.366 | 0.475 |
| gpt-5.6-sol | 0.620 | 0.432 | 0.434 | 0.581 |
| gpt-5.6-terra | 0.520 | 0.417 | 0.418 | 0.559 |
| gpt-6-astra | 0.527 | 0.423 | 0.424 | 0.554 |
| gemini-3.1-pro-preview | 0.193 | 0.175 | 0.180 | 0.230 |
| gemini-3.6-flash | 0.227 | 0.173 | 0.176 | 0.227 |
| gemini-3.7-flash | 0.233 | 0.211 | 0.218 | 0.277 |
| gemini-3.8-flash | 0.280 | 0.205 | 0.197 | 0.357 |
| claude-fable-5 | 0.336 | 0.264 | 0.275 | 0.382 |
| claude-opus-4-6 | 0.153 | 0.119 | 0.121 | 0.177 |
| claude-opus-4-8 | 0.240 | 0.196 | 0.193 | 0.298 |
| claude-opus-5 | 0.540 | 0.401 | 0.407 | 0.532 |
| claude-sonnet-5 | 0.233 | 0.200 | 0.203 | 0.272 |
| qwen3.8-max | 0.393 | 0.360 | 0.343 | 0.448 |
| glm-5.3 | 0.340 | 0.311 | 0.313 | 0.366 |
| glm-5.3-flash | 0.480 | 0.299 | 0.297 | 0.395 |
| kimi-k3 | 0.613 | 0.425 | 0.409 | 0.559 |

### mean words

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 110.3 | 112.8 | 113.2 | 108.0 |
| gpt-5.6-luna | 115.4 | 112.8 | 113.2 | 113.7 |
| gpt-5.6-sol | 118.9 | 114.4 | 114.9 | 107.8 |
| gpt-5.6-terra | 113.3 | 113.3 | 113.6 | 112.3 |
| gpt-6-astra | 117.8 | 113.4 | 113.6 | 111.2 |
| gemini-3.1-pro-preview | 119.3 | 106.3 | 108.3 | 98.9 |
| gemini-3.6-flash | 111.2 | 103.1 | 104.2 | 95.7 |
| gemini-3.7-flash | 117.1 | 104.0 | 104.8 | 109.0 |
| gemini-3.8-flash | 100.7 | 104.0 | 105.8 | 101.1 |
| claude-fable-5 | 112.5 | 110.9 | 112.0 | 114.5 |
| claude-opus-4-6 | 115.1 | 111.5 | 112.1 | 117.3 |
| claude-opus-4-8 | 123.6 | 110.0 | 110.8 | 120.4 |
| claude-opus-5 | 123.4 | 111.6 | 112.1 | 118.4 |
| claude-sonnet-5 | 120.0 | 115.0 | 116.0 | 118.4 |
| qwen3.8-max | 108.3 | 110.6 | 113.6 | 110.3 |
| glm-5.3 | 110.3 | 115.1 | 116.0 | 115.6 |
| glm-5.3-flash | 119.2 | 114.1 | 114.4 | 114.7 |
| kimi-k3 | 107.4 | 113.6 | 114.0 | 116.3 |

## Per-fold check (5-fold StratifiedGroupKFold on train `prompt_id`, seed 42)

Max and 99.9th-percentile of each pool row's max cosine to the fold's held-out train passages. Must be < 0.3.

**pool_full**

| fold | n_heldout_train | rows | max | p99_9 |
|---|---|---|---|---|
| 0 | 539 | 259,347 | 0.28379 | 0.17202 |
| 1 | 540 | 259,347 | 0.29625 | 0.20289 |
| 2 | 540 | 259,347 | 0.29853 | 0.18996 |
| 3 | 540 | 259,347 | 0.29973 | 0.19318 |
| 4 | 540 | 259,347 | 0.29989 | 0.18351 |

**holdout_panel**

| fold | n_heldout_train | rows | max | p99_9 |
|---|---|---|---|---|
| 0 | 539 | 5,402 | 0.20576 | 0.19538 |
| 1 | 540 | 5,402 | 0.20990 | 0.18684 |
| 2 | 540 | 5,402 | 0.21216 | 0.19194 |
| 3 | 540 | 5,402 | 0.25300 | 0.20931 |
| 4 | 540 | 5,402 | 0.21923 | 0.20131 |

All fold maxima < 0.3: **True**.

## Notes

- `text` is stored as in the source; matching uses NFKC + casefold + alnum-only normalisation.
- Licences: see `licences.csv`. `clean` = CC0 / CC BY / MIT / Apache-2.0 (no CC BY-SA or other share-alike) and not `flag_kb_proxy_after_ruling`; unknown or README-only licences are excluded from clean.
