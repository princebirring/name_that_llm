# Pool build report (PRI-12)

Aggregate numbers only; no train text. Regenerate with `python -m pool.build --data-dir <dir> --out <dir> --seed 42`.

## Headline

- Rows in: 487,320 (Open Pool 482,593 + Claude-24k new rows 4,727; 19,426 Claude rows already in the pool were skipped).
- Rows surviving steps 2-3: 451,960. **Total removal fraction: 7.26%** (below the 15% flag level).
- `pool_full.parquet`: 443,802 rows
- `pool_clean.parquet`: 404,258 rows
- `holdout_panel.parquet`: 7,791 rows
- Holdout panel: 400 prompt clusters, sha256 `7ad806d8697ec42b48b930c7325d658ecbe260cbac2df8e00ce8a92326462255`.
- Runtime 7.2 min (load 0.3, similarity 5.6, select + write 0.8). Peak RAM: main process 6.71 GB, worker processes 1.66 GB resident in total at the end of the similarity pass (jobs=6); sum 8.37 GB.

## Input columns

Open Pool v23 (`ntl_open_pool.parquet`): `id`, `text`, `model`, `lab`, `prompt_group`, `source_dataset`, `source_file`, `source_license`, `origin_hint`, `n_words`, `also_in`, `n_sources`, `max_cos_train`, `max_sim_train_prompt`, `style_score`, `flag_kb_proxy`, `flag_gemini37_routing_risk`, `flag_near_train_prompt`, `flag_train_prompt_regen`, `prompt_canon`, `panel_labels`, `prompt_evidence`, `gen_reasoning`, `gen_reasoning_evidence`, `gen_reasoning_raw`, `gen_route`, `gen_served_model`, `gen_date`, `flag_kb_proxy_after_ruling`, `match_weight`, `w_both`, `src_w`, `panel_w`, `w`.

Claude-24k (`claude_generations.parquet`): `id`, `model`, `text`, `prompt_id`, `prompt_type`, `prompt`, `n_target`, `user_message`, `words`, `api_settings`, `api_model`, `stop_reason`, `input_tokens`, `output_tokens`, `stage`, `generated`.

Used: weight = pool `w` (Claude additions 1.0; kimi-k3 unknown reasoning x0.5); prompt = `prompt_canon` + `prompts.parquet:prompt_text` (Claude: `prompt`). Claude replays are marked by `prompt_type == train_prompt_replay`.

## Exclusions by reason

First-match-wins in the order shown. `standalone` = rows the rule would remove on its own.

| reason | removed (marginal) | standalone | % of rows in |
|---|---|---|---|
| unknown_label | 0 | 0 | 0.000 |
| flag_near_train_prompt | 2,309 | 2,309 | 0.474 |
| train_regen | 0 | 0 | 0.000 |
| claude24k_train_replay | 4,304 | 5,069 | 0.883 |
| exact_train_text | 0 | 0 | 0.000 |
| train_prefix150 | 0 | 1 | 0.000 |
| near_dup_train | 0 | 0 | 0.000 |
| train_prompt_sim | 1,336 | 4,923 | 0.274 |
| train_passage_sim | 110 | 708 | 0.023 |
| exact_dup_pool | 0 | 0 | 0.000 |
| kimi_reasoning | 14,964 | 14,973 | 3.071 |
| gemini_emdash | 3,601 | 3,614 | 0.739 |
| gemini_parens | 1,186 | 1,261 | 0.243 |
| gemini37_reroute | 0 | 0 | 0.000 |
| line_break | 63 | 94 | 0.013 |
| markdown | 50 | 67 | 0.010 |
| refusal | 1 | 1 | 0.000 |
| length | 7,436 | 7,879 | 1.526 |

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

| label | rows in | claude24k_train_replay | flag_near_train_prompt | gemini_emdash | gemini_parens | kimi_reasoning | length | line_break | markdown | refusal | train_passage_sim | train_prompt_sim |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gpt-5.5 | 23,994 | 0 | 0 | 0 | 0 | 0 | 408 | 0 | 1 | 0 | 1 | 29 |
| gpt-5.6-luna | 39,028 | 0 | 0 | 0 | 0 | 0 | 652 | 5 | 7 | 0 | 9 | 43 |
| gpt-5.6-sol | 33,115 | 0 | 0 | 0 | 0 | 0 | 553 | 0 | 0 | 0 | 9 | 44 |
| gpt-5.6-terra | 36,218 | 0 | 0 | 0 | 0 | 0 | 699 | 7 | 3 | 0 | 14 | 40 |
| gpt-6-astra | 31,277 | 0 | 0 | 0 | 0 | 0 | 287 | 4 | 5 | 0 | 10 | 45 |
| gemini-3.1-pro-preview | 19,294 | 0 | 10 | 687 | 251 | 0 | 269 | 3 | 1 | 1 | 0 | 22 |
| gemini-3.6-flash | 26,046 | 0 | 0 | 1,491 | 257 | 0 | 254 | 7 | 0 | 0 | 0 | 23 |
| gemini-3.7-flash | 11,584 | 0 | 0 | 1,062 | 232 | 0 | 72 | 0 | 0 | 0 | 2 | 12 |
| gemini-3.8-flash | 31,881 | 0 | 16 | 361 | 446 | 0 | 431 | 29 | 0 | 0 | 2 | 27 |
| claude-fable-5 | 32,283 | 941 | 459 | 0 | 0 | 0 | 388 | 0 | 1 | 0 | 20 | 188 |
| claude-opus-4-6 | 31,920 | 938 | 522 | 0 | 0 | 0 | 729 | 0 | 19 | 0 | 14 | 202 |
| claude-opus-4-8 | 33,713 | 948 | 492 | 0 | 0 | 0 | 394 | 0 | 3 | 0 | 15 | 212 |
| claude-opus-5 | 27,853 | 449 | 217 | 0 | 0 | 0 | 412 | 0 | 7 | 0 | 4 | 153 |
| claude-sonnet-5 | 35,838 | 1,028 | 548 | 0 | 0 | 0 | 642 | 1 | 3 | 0 | 10 | 207 |
| qwen3.8-max | 5,816 | 0 | 0 | 0 | 0 | 0 | 37 | 0 | 0 | 0 | 0 | 20 |
| glm-5.3 | 18,841 | 0 | 10 | 0 | 0 | 0 | 636 | 0 | 0 | 0 | 0 | 20 |
| glm-5.3-flash | 27,678 | 0 | 28 | 0 | 0 | 0 | 524 | 7 | 0 | 0 | 0 | 25 |
| kimi-k3 | 20,941 | 0 | 7 | 0 | 0 | 14,964 | 49 | 0 | 0 | 0 | 0 | 24 |

### By source (rows in / dropped / kept)

| source | in | dropped | full | clean | panel |
|---|---|---|---|---|---|
| adisak/name-that-llm-generated-passages-18-models | 103,033 | 10,378 | 92,655 | 92,655 | 0 |
| ystsuji/ntl-stage1-pool-union-meta | 50,103 | 1,049 | 48,693 | 48,693 | 361 |
| kaanefekeles/ntl-claude-api-generations | 25,365 | 7,102 | 18,080 | 18,080 | 183 |
| drjcfmd/ntl-generated-v2 | 20,400 | 469 | 19,131 | 19,131 | 752 |
| harshitkmr/ntl-google-gen-v1 | 17,798 | 221 | 17,558 | 17,558 | 19 |
| trnhip/ntl-api-gen | 16,818 | 281 | 16,319 | 16,319 | 218 |
| prvsiyan/name-that-llm-claude-paragraphs | 14,514 | 647 | 13,826 | 13,826 | 41 |
| abdullah1afify/ntl-generations | 14,314 | 338 | 13,345 | 9,626 | 466 |
| kilupy/ntl-claude-family-passages | 14,148 | 1 | 14,144 | 0 | 0 |
| elliotthankinson/ntl-exact-gens-v3 | 13,359 | 3,023 | 9,828 | 9,828 | 508 |
| markbarney/ntl-matched-passages-five-models-1k | 12,954 | 400 | 12,554 | 12,554 | 0 |
| arxitekton/ntl-claude-gen-v1 | 12,463 | 239 | 11,368 | 11,368 | 856 |
| willrice/name-that-llm-openrouter-harvest | 12,083 | 1,734 | 9,442 | 9,442 | 907 |
| darragh1walsh/ntl-kaggle-ai-gen-run-1 | 7,589 | 241 | 7,309 | 2,362 | 39 |
| kirderf/ntl-stage1-proxy | 7,562 | 590 | 6,972 | 6,972 | 0 |
| kiffaz210/ntl-glm53-nebius-gens | 7,323 | 223 | 7,040 | 7,040 | 60 |
| c0nn1e/ntl-gemini-37-38-flash-matched-pairs | 6,836 | 189 | 6,439 | 6,439 | 208 |
| tadeuhayashida/ntl-gen003-claude-panel | 5,927 | 12 | 5,865 | 5,865 | 50 |
| kirderf/ntl-proxy-gens | 5,461 | 1,049 | 4,412 | 4,412 | 0 |
| adurey/ntl-proxy-gen-20261031 | 4,742 | 91 | 4,651 | 0 | 0 |
| prvsiyan/prvsiyans-extended-name-that-llm-dataset | 4,583 | 443 | 4,139 | 4,139 | 1 |
| elliotthankinson/ntl-tells-v4 | 4,393 | 1,042 | 3,351 | 2,907 | 0 |
| vbandaru/ntl-extra-passages-w05 | 4,359 | 104 | 3,858 | 3,858 | 397 |
| lxdlxdlxd/ntl-synth-generations-v1 | 4,348 | 497 | 3,782 | 3,782 | 69 |
| aswathvanan/ntl-proxy-passages | 4,254 | 81 | 4,135 | 4,135 | 38 |
| davidpiln/ntl-vertex-gemini-gen | 4,187 | 213 | 3,955 | 3,955 | 19 |
| abhinavsaipodugu/ntl-proxy-gpt-gemini-passages | 3,914 | 65 | 3,519 | 3,519 | 330 |
| alessandrolair/ntl-kaggle-benchmarks-generated-passages | 3,701 | 90 | 3,565 | 3,565 | 46 |
| lucasboesen/ntl-free-proxy-generations | 3,674 | 143 | 3,422 | 3,422 | 109 |
| alperen5252525/ntl-vertex-gemini-proxy-gpt-generations | 3,573 | 103 | 3,156 | 3,156 | 314 |
| kilupy/ntl-18-model-corpus | 3,359 | 38 | 3,321 | 0 | 0 |
| arxitekton/ntl-claude-gen-v2 | 3,313 | 34 | 3,063 | 3,063 | 216 |
| coiland1/ntl-newauth-cg | 3,294 | 58 | 3,236 | 3,236 | 0 |
| parkjinsu1/ntl-kb-proxy-panels | 2,908 | 86 | 2,768 | 0 | 0 |
| pardheev/ntl-proxy-extra-passages | 2,819 | 38 | 2,749 | 2,749 | 32 |
| michaelsemenoff/ntl-pool-v3 | 2,800 | 76 | 2,629 | 2,629 | 89 |
| dedruck/ntl-proxy-gen | 2,560 | 42 | 2,318 | 2,318 | 200 |
| nischaydnk/ntl-topic-synthetic-18llms | 2,538 | 82 | 2,456 | 2,456 | 0 |
| michaelsemenoff/ntl-own-extra-v1 | 2,532 | 52 | 2,262 | 2,262 | 194 |
| seyitkaangunes/ntl-extra-api-passages | 2,314 | 42 | 2,080 | 2,080 | 192 |
| kenandemirci/ntl-glm-gemini-generations | 2,279 | 47 | 2,055 | 2,055 | 177 |
| adisak/kimi-k3-reasoning-passages | 2,248 | 2,248 | 0 | 0 | 0 |
| yutoab/ntl-free-proxy-thin-labels | 2,119 | 78 | 2,041 | 2,041 | 0 |
| mathleteutd/ntl-12-model-proxy-passages | 2,063 | 57 | 2,006 | 2,006 | 0 |
| vidhikishorwaghela/ntl-own-proxy-generations | 2,018 | 46 | 1,972 | 1,972 | 0 |
| zeminglii/ntl-own-exact-route-generations | 2,000 | 66 | 1,876 | 1,309 | 41 |
| zbigniewkirchner/ntl-extra-gpt-passages | 1,949 | 35 | 1,740 | 1,740 | 174 |
| dhananjayk2609/ntl-panel-gap-passages-kaggle-benchmarks | 1,942 | 77 | 1,828 | 0 | 0 |
| philipvallen/ntl-pools | 1,628 | 53 | 1,569 | 1,569 | 6 |
| tadeuhayashida/ntl-claude-fable-5-generations | 1,609 | 23 | 1,573 | 1,573 | 13 |
| danielandresmiranda/ntl-openrouter-glm-kimi | 1,482 | 380 | 1,080 | 1,080 | 22 |
| bingli283/ntl-gen-pilot-v1 | 1,477 | 15 | 1,447 | 1,447 | 15 |
| trnhip/ntl-proxy-gen | 1,456 | 30 | 1,424 | 1,424 | 2 |
| chosunghwan/ntl-gemini-new-prompts | 1,440 | 64 | 1,374 | 1,374 | 2 |
| ghazarosbarseghyan91/ntl-host-gpt56-siblings | 1,182 | 31 | 1,151 | 1,151 | 0 |
| tongyuexiao/ntl-gemini-flash-37-38-collection | 1,048 | 4 | 1,044 | 1,044 | 0 |
| ankiteshtiwari/ntl-blocks-v1 | 1,027 | 17 | 1,010 | 0 | 0 |
| zitaoxu2002/ntl-proxy-passages-pre-ruling | 1,026 | 28 | 997 | 997 | 1 |
| carlosoponce/ntl-own-proxy-passages | 973 | 42 | 929 | 929 | 2 |
| ziyuzhou1207/ntl-zz-proxy-generations | 972 | 22 | 950 | 950 | 0 |
| dophuchung/ntl-proxy-generations | 963 | 11 | 912 | 912 | 40 |
| haileycheng/name-that-llm-same-prompt-passages | 899 | 17 | 858 | 858 | 24 |
| kaplinskiy/ntl-gpt-proxy-passages | 887 | 4 | 804 | 804 | 79 |
| illiadolenko/ntl-generated-corpus-v1 | 882 | 13 | 790 | 790 | 79 |
| jadkutbi/ntl-own-proxy-generations | 874 | 18 | 783 | 783 | 73 |
| simonrba/ntl-pool-extra | 737 | 20 | 664 | 664 | 53 |
| asiralabi/ntl-src | 715 | 5 | 710 | 710 | 0 |
| nuridudak/ntl-130k-clean-passages | 714 | 15 | 699 | 699 | 0 |
| prvsiyan/ntl-own-prompt-generations-v1 | 703 | 16 | 687 | 687 | 0 |
| earthmaker/ntl-own-prompt-generations | 698 | 34 | 664 | 664 | 0 |
| alperen5252525/ntl-public-passage-pool-v1 | 594 | 14 | 531 | 531 | 49 |
| aitahmednasser/ntl-kaggle-ai-gen | 593 | 14 | 579 | 0 | 0 |
| rainycloudss/ntl-free-proxy-fresh-prompts | 513 | 8 | 482 | 482 | 23 |
| keshavatearth/ntl-gpt-new-prompts-v1 | 496 | 6 | 490 | 490 | 0 |
| aniruduh9/ntl-hard-supplement | 495 | 16 | 466 | 0 | 0 |
| coltondowning/ntl-passages-non-claude-classes | 447 | 34 | 413 | 413 | 0 |
| hansamaqht/name-that-llm-glm-extra | 434 | 0 | 434 | 434 | 0 |
| beroli/ntl-benchmark-c2-generated-panels | 432 | 18 | 414 | 0 | 0 |
| beroli/ntl-benchmark-c1-generated-panels | 328 | 10 | 318 | 0 | 0 |
| coltondowning/ntl-panel-completion | 233 | 81 | 152 | 152 | 0 |
| nimithashreea/ntl-proxy-candidate-generations-20261110 | 218 | 1 | 217 | 0 | 0 |
| aridiosilva2/ntl-claude-api-passages-v2 | 112 | 21 | 91 | 91 | 0 |
| toanplam/ntl-fresh-generation-pilot-nov08 | 103 | 2 | 101 | 0 | 0 |
| tamerlanomralinov/ntl-matched-bench-gen-r1 | 50 | 0 | 50 | 0 | 0 |
| mrralphie/ntl-pool-b2m | 30 | 2 | 26 | 26 | 2 |
| dominicjamil/ntl-pools | 10 | 10 | 0 | 0 | 0 |
| swaroopmeher/ntl-public-data-sub1020 | 7 | 1 | 6 | 6 | 0 |

## Per-label counts

| label | pool_full.parquet | pool_clean.parquet | holdout_panel.parquet |
|---|---|---|---|
| gpt-5.5 | 23,022 | 20,546 | 499 |
| gpt-5.6-luna | 37,564 | 34,833 | 711 |
| gpt-5.6-sol | 31,815 | 29,448 | 664 |
| gpt-5.6-terra | 34,732 | 32,384 | 694 |
| gpt-6-astra | 30,359 | 28,371 | 553 |
| gemini-3.1-pro-preview | 17,782 | 16,678 | 241 |
| gemini-3.6-flash | 23,552 | 21,621 | 416 |
| gemini-3.7-flash | 10,000 | 10,000 | 204 |
| gemini-3.8-flash | 29,908 | 27,509 | 614 |
| claude-fable-5 | 29,817 | 26,631 | 468 |
| claude-opus-4-6 | 29,163 | 24,823 | 324 |
| claude-opus-4-8 | 31,307 | 26,640 | 335 |
| claude-opus-5 | 26,330 | 22,829 | 275 |
| claude-sonnet-5 | 33,032 | 27,696 | 365 |
| qwen3.8-max | 5,500 | 5,205 | 259 |
| glm-5.3 | 17,728 | 17,445 | 447 |
| glm-5.3-flash | 26,590 | 26,293 | 504 |
| kimi-k3 | 5,601 | 5,306 | 218 |

Kimi-k3 curly-quote rate by `gen_reasoning` (filter-direction check; `high` > `low`):

| gen_reasoning | rows | curly |
|---|---|---|
| (blank) | 251.0 | 0.052 |
| default | 5,904.0 | 0.401 |
| high | 3,663.0 | 0.442 |
| low | 6,993.0 | 0.226 |
| off | 1,702.0 | 0.434 |
| other | 374.0 | 0.369 |
| unknown | 2,054.0 | 0.074 |

Reading: kimi-k3 `high`/`default`/`off` rows carry curly quotes at a rate close to the train rate (see typography below), while `unknown`/blank rows do not. The spec keeps only `high` plus `unknown` (weight x0.5); `--kimi-keep high,default,off` would widen it. Kimi `unknown` rows are never put in the panel.

## Typography vs train

Share of rows containing the feature (mean words for the last table).

### em dash —

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.133 | 0.168 | 0.174 | 0.108 |
| gpt-5.6-luna | 0.367 | 0.317 | 0.317 | 0.377 |
| gpt-5.6-sol | 0.273 | 0.224 | 0.227 | 0.256 |
| gpt-5.6-terra | 0.227 | 0.265 | 0.270 | 0.282 |
| gpt-6-astra | 0.087 | 0.182 | 0.181 | 0.168 |
| gemini-3.1-pro-preview | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.6-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.7-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.8-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-fable-5 | 0.832 | 0.779 | 0.806 | 0.833 |
| claude-opus-4-6 | 0.753 | 0.701 | 0.735 | 0.849 |
| claude-opus-4-8 | 0.627 | 0.618 | 0.652 | 0.758 |
| claude-opus-5 | 0.813 | 0.769 | 0.793 | 0.862 |
| claude-sonnet-5 | 0.733 | 0.763 | 0.795 | 0.852 |
| qwen3.8-max | 0.033 | 0.053 | 0.051 | 0.069 |
| glm-5.3 | 0.820 | 0.754 | 0.760 | 0.799 |
| glm-5.3-flash | 0.793 | 0.768 | 0.772 | 0.812 |
| kimi-k3 | 0.520 | 0.591 | 0.601 | 0.404 |

### curly quotes

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.467 | 0.611 | 0.611 | 0.491 |
| gpt-5.6-luna | 0.547 | 0.606 | 0.606 | 0.534 |
| gpt-5.6-sol | 0.580 | 0.584 | 0.585 | 0.518 |
| gpt-5.6-terra | 0.480 | 0.584 | 0.585 | 0.510 |
| gpt-6-astra | 0.487 | 0.631 | 0.629 | 0.580 |
| gemini-3.1-pro-preview | 0.060 | 0.314 | 0.316 | 0.212 |
| gemini-3.6-flash | 0.193 | 0.351 | 0.357 | 0.288 |
| gemini-3.7-flash | 0.307 | 0.399 | 0.399 | 0.319 |
| gemini-3.8-flash | 0.260 | 0.384 | 0.386 | 0.352 |
| claude-fable-5 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-4-6 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-4-8 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-opus-5 | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-sonnet-5 | 0.000 | 0.005 | 0.004 | 0.000 |
| qwen3.8-max | 0.293 | 0.491 | 0.504 | 0.409 |
| glm-5.3 | 0.000 | 0.000 | 0.000 | 0.000 |
| glm-5.3-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| kimi-k3 | 0.373 | 0.300 | 0.317 | 0.385 |

### parentheses

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.000 | 0.021 | 0.021 | 0.004 |
| gpt-5.6-luna | 0.047 | 0.057 | 0.057 | 0.013 |
| gpt-5.6-sol | 0.013 | 0.028 | 0.029 | 0.003 |
| gpt-5.6-terra | 0.020 | 0.034 | 0.035 | 0.014 |
| gpt-6-astra | 0.013 | 0.028 | 0.028 | 0.000 |
| gemini-3.1-pro-preview | 0.000 | 0.000 | 0.000 | 0.000 |
| gemini-3.6-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.7-flash | 0.007 | 0.000 | 0.000 | 0.000 |
| gemini-3.8-flash | 0.000 | 0.000 | 0.000 | 0.000 |
| claude-fable-5 | 0.027 | 0.062 | 0.052 | 0.009 |
| claude-opus-4-6 | 0.000 | 0.049 | 0.041 | 0.012 |
| claude-opus-4-8 | 0.013 | 0.042 | 0.034 | 0.006 |
| claude-opus-5 | 0.020 | 0.038 | 0.035 | 0.007 |
| claude-sonnet-5 | 0.007 | 0.069 | 0.055 | 0.014 |
| qwen3.8-max | 0.000 | 0.010 | 0.009 | 0.000 |
| glm-5.3 | 0.013 | 0.068 | 0.066 | 0.022 |
| glm-5.3-flash | 0.000 | 0.051 | 0.050 | 0.028 |
| kimi-k3 | 0.007 | 0.054 | 0.049 | 0.000 |

### semicolons

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 0.607 | 0.400 | 0.400 | 0.551 |
| gpt-5.6-luna | 0.427 | 0.361 | 0.358 | 0.494 |
| gpt-5.6-sol | 0.620 | 0.412 | 0.411 | 0.574 |
| gpt-5.6-terra | 0.520 | 0.415 | 0.412 | 0.585 |
| gpt-6-astra | 0.527 | 0.414 | 0.415 | 0.555 |
| gemini-3.1-pro-preview | 0.193 | 0.154 | 0.156 | 0.299 |
| gemini-3.6-flash | 0.227 | 0.177 | 0.175 | 0.337 |
| gemini-3.7-flash | 0.233 | 0.206 | 0.206 | 0.397 |
| gemini-3.8-flash | 0.280 | 0.208 | 0.205 | 0.425 |
| claude-fable-5 | 0.336 | 0.263 | 0.277 | 0.455 |
| claude-opus-4-6 | 0.153 | 0.122 | 0.128 | 0.182 |
| claude-opus-4-8 | 0.240 | 0.206 | 0.219 | 0.301 |
| claude-opus-5 | 0.540 | 0.405 | 0.411 | 0.495 |
| claude-sonnet-5 | 0.233 | 0.202 | 0.213 | 0.315 |
| qwen3.8-max | 0.393 | 0.354 | 0.368 | 0.456 |
| glm-5.3 | 0.340 | 0.300 | 0.304 | 0.407 |
| glm-5.3-flash | 0.480 | 0.290 | 0.292 | 0.456 |
| kimi-k3 | 0.613 | 0.506 | 0.525 | 0.844 |

### mean words

| label | train | pool_full | pool_clean | holdout_panel |
|---|---|---|---|---|
| gpt-5.5 | 110.3 | 113.2 | 112.1 | 109.2 |
| gpt-5.6-luna | 115.4 | 113.4 | 112.8 | 113.0 |
| gpt-5.6-sol | 118.9 | 114.5 | 114.0 | 115.2 |
| gpt-5.6-terra | 113.3 | 112.8 | 112.1 | 115.1 |
| gpt-6-astra | 117.8 | 114.8 | 114.0 | 116.6 |
| gemini-3.1-pro-preview | 119.3 | 106.5 | 106.7 | 107.6 |
| gemini-3.6-flash | 111.2 | 103.6 | 103.6 | 107.2 |
| gemini-3.7-flash | 117.1 | 102.5 | 102.5 | 126.3 |
| gemini-3.8-flash | 100.7 | 105.2 | 105.3 | 107.1 |
| claude-fable-5 | 112.5 | 111.1 | 112.1 | 112.5 |
| claude-opus-4-6 | 115.1 | 113.9 | 114.0 | 116.8 |
| claude-opus-4-8 | 123.6 | 112.8 | 113.4 | 117.0 |
| claude-opus-5 | 123.4 | 114.2 | 114.3 | 116.3 |
| claude-sonnet-5 | 120.0 | 117.9 | 117.4 | 113.5 |
| qwen3.8-max | 108.3 | 110.9 | 111.7 | 110.9 |
| glm-5.3 | 110.3 | 113.0 | 113.1 | 111.6 |
| glm-5.3-flash | 119.2 | 114.3 | 114.4 | 114.8 |
| kimi-k3 | 107.4 | 113.5 | 114.1 | 112.6 |

## Per-fold check (5-fold StratifiedGroupKFold on train `prompt_id`, seed 42)

Max and 99.9th-percentile of each pool row's max cosine to the fold's held-out train passages. Must be < 0.3.

**pool_full**

| fold | n_heldout_train | rows | max | p99_9 |
|---|---|---|---|---|
| 0 | 539 | 443,802 | 0.28379 | 0.17308 |
| 1 | 540 | 443,802 | 0.29625 | 0.20149 |
| 2 | 540 | 443,802 | 0.29853 | 0.19934 |
| 3 | 540 | 443,802 | 0.29973 | 0.20153 |
| 4 | 540 | 443,802 | 0.29989 | 0.18529 |

**holdout_panel**

| fold | n_heldout_train | rows | max | p99_9 |
|---|---|---|---|---|
| 0 | 539 | 7,791 | 0.22994 | 0.20107 |
| 1 | 540 | 7,791 | 0.29678 | 0.18353 |
| 2 | 540 | 7,791 | 0.27499 | 0.17259 |
| 3 | 540 | 7,791 | 0.20310 | 0.17738 |
| 4 | 540 | 7,791 | 0.29243 | 0.23453 |

All fold maxima < 0.3: **True**.

## Notes

- `text` is stored as in the source; matching uses NFKC + casefold + alnum-only normalisation.
- Licences: see `licences.csv`. `clean` = CC0 / CC BY / CC BY-SA / MIT / Apache-2.0 and not `flag_kb_proxy_after_ruling`; unknown or README-only licences are excluded from clean.
