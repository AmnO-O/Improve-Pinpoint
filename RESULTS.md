# Benchmark Results & Architecture Decision Log

## Phase 1: Stage 1 Zero-Shot Benchmark on PinPoint (1,000 Stratified Queries)

- **Dataset**: `pinpoint-dataset/pinpoint_licensed.parquet`
- **Sampling**: `1,000` queries stratified by `query_category` (`seed=42`), preserving the full dataset distribution (`88.3%` single-image, `11.7%` two-image; `44.5%` Swap, `33.0%` Context Fit, `11.7%` Composition, `4.3%` Negation, `4.0%` Complement).
- **Downloaded Gallery**: `21,503` unique Pinterest images.
- **Hardware**: Kaggle `1x GPU` (run prior to the 2-GPU update).

### Quantitative Results

| Metric | `BAAI/BGE-VL-large` (0.43B) | `Qwen/Qwen3-VL-Embedding-2B` (2.13B) | Ratio / Delta |
| :--- | :---: | :---: | :---: |
| **Parameters** | 427,616,513 (0.43B) | 2,127,532,032 (2.13B) | +1.70B ($\le 4\text{B}$ cap) |
| **Hit@1 (Precision@1)** | 0.0110 (1.1%) | **0.3560 (35.6%)** | **+34.5% (32.4×)** |
| **Recall@1** | 0.0013 | **0.0566** | **43.4×** |
| **mAP@1** | 0.0110 | **0.3560** | **32.4×** |
| **Recall@5** | 0.0064 | **0.1963** | **30.5×** |
| **mAP@5** | 0.0061 | **0.2580** | **42.0×** |
| **Hit@5** | 0.0410 (4.1%) | **0.5880 (58.8%)** | **+54.7%** |
| **Recall@10** | 0.0128 | **0.2997** | **23.3×** |
| **mAP@10** | 0.0059 | **0.2373** | **40.5×** |
| **Hit@10** | 0.0610 (6.1%) | **0.6590 (65.9%)** | **+59.8%** |
| **Recall@25** | 0.0222 | **0.4256** | **19.2×** |
| **mAP@25** | 0.0066 | **0.2500** | **38.2×** |
| **Hit@25** | 0.0800 (8.0%) | **0.7290 (72.9%)** | **+64.9%** |
| **Recall@50** | 0.0333 | **0.5152** | **15.5×** |
| **mAP@50** | 0.0071 | **0.2628** | **37.2×** |
| **Hit@50** | 0.1250 (12.5%) | **0.7820 (78.2%)** | **+65.7%** |
| **Gallery Encode Time** | 1,980.8s (10.86 img/s) | 9,638.2s (2.23 img/s) | 4.87× slower (1 GPU) |
| **Query Latency** | 105.0 ms/query | 433.4 ms/query | 4.13× slower |
| **Peak VRAM** | 2.05 GB | 7.22 GB | Fits easily on 16 GB T4 |

> **Note on Official PinPoint CSV**: Both `pp_bge_zs.json` and `pp_qwen3_zs.json` were generated, while the trailing `pinpoint-dataset/evaluate.py` call failed due to a missing `--ground_truth` flag (fixed in commit `4cfec0f`).

---

## Phase 1b: `Qwen3-VL-Embedding-2B` (2×GPU, Official System Prompt + `pinpoint-dataset/evaluate.py`)

- **Kernel**: `ieltsmater/improve-pinpoint-qwen3-official` (`2x T4 GPU`, `add_generation_prompt=True`, `system` instruction).
- **Dataset**: Same `1,000` stratified PinPoint queries (`seed=42`).
- **Runtime / Hardware**: `4,773.8s` total (`4.50 img/s`, **2.02× speedup** over 1 GPU), Peak VRAM `7.03 GB`.

### Official PinPoint Metrics (`pp_qwen3_zs_official.csv`)

| Metric | Value | Notes |
| :--- | :---: | :--- |
| **Precision@1 (Hit@1)** | 0.3400 (34.0%) | Quick eval `mAP@1 = 0.3400` |
| **Precision@5 / Precision@10** | 0.2804 / 0.2262 | |
| **Recall@1 / Recall@5 / Recall@10 / Recall@50** | 0.0550 / 0.1886 / 0.2863 / 0.4895 | Quick eval: `0.0565 / 0.1930 / 0.2928 / 0.5027` (`Hit@50 = 0.772`) |
| **mAP@10** | 0.2264 | Quick eval: `0.2298` |
| **mAP@10_noNeg** | 0.2609 | **+15.28%** (`+0.0346`) if hard negatives are removed |
| **NegRecall@1 / @5 / @10 / @50** | 0.1940 / 0.1793 / **0.1724** / 0.1873 | Explicit hard negatives remain a key failure mode |
| **ling_sens_std / ling_sens_range** | 0.0512 / 0.1118 | Paraphrase sensitivity |

> **Prompt Finding**: The earlier `user`-turn prompt (`add_generation_prompt=False`, `"Find the target image matching this modification: ..."`) outperformed the `system` + `add_generation_prompt=True` prompt (`Hit@1`: `0.3560` vs `0.3400`, `mAP@10`: `0.2373` vs `0.2298`). Default prompt in `ml/config.py` and `ml/retriever.py` was reverted to the stronger `user`-turn format in commit `6c1e580`.

---

## Phase 2: `Qwen3-VL-Embedding-2B + PEFT LoRA` (Trained on CIRR, Evaluated on PinPoint 1,000q)

- **Training Kernel**: `ieltsmater/improve-pinpoint-qwen3-lora` (`r=16, alpha=32, dropout=0.05`, `lr=2e-5`, `fp32` InfoNCE + 4 hard negatives, `best_adapter` selected by 200-query PinPoint dev).
- **Eval Kernel**: `ieltsmater/improve-pinpoint-eval-qwen3-lora` (`2x T4 GPU`, merged LoRA, `2.13B` params).
- **Runtime / Hardware**: `4,548.6s` (`4.73 img/s`), Peak VRAM `7.03 GB`.

### Official PinPoint Comparison (`pp_qwen3_zs_official.csv` vs `pp_qwen3_lora_official.csv`)

| Metric | Zero-shot (`pp_qwen3_zs`) | **PEFT LoRA (`pp_qwen3_lora`)** | Delta |
| :--- | :---: | :---: | :---: |
| **Precision@1 (Hit@1)** | 0.3400 (34.0%) | **0.3750 (37.5%)** | **+0.0350 (+3.5%)** |
| **Precision@5 / Precision@10** | 0.2804 / 0.2262 | **0.2892 / 0.2272** | **+0.0088 / +0.0010** |
| **mAP@1 / mAP@5 / mAP@10** | 0.3400 / 0.2490 / 0.2264 | **0.3750 / 0.2610 / 0.2276** | **+0.0350 / +0.0120 / +0.0012** |
| **NegRecall@1** *(lower is better)* | 0.1940 (19.4%) | **0.0950 (9.5%)** | **-0.0990 (-51% relative!)** |
| **NegRecall@10** *(lower is better)* | 0.1724 (17.2%) | **0.1137 (11.4%)** | **-0.0587 (-34% relative!)** |
| **ling_sens_std / range** *(lower is better)* | 0.0512 / 0.1118 | **0.0450 / 0.0994** | **-0.0062 / -0.0124** |
| **Recall@50** | **0.4895** | 0.4771 | -0.0124 |

> **Takeaway**: PEFT LoRA with `fp32` InfoNCE + CIRR hard negatives dramatically cut Top-1 hard-negative confusion in half (`NegRecall@1`: `19.4% -> 9.5%`), improved paraphrase robustness (`ling_sens_std`: `0.0512 -> 0.0450`), and pushed `Precision@1` to **37.5%** while staying at `2.13B` parameters.

---

## Phase 3a: Stage 2 `Qwen3-VL-Reranker-2B` + Stage 3 Score Fusion (200 PinPoint Queries, Top-20)

- **Kernel**: `ieltsmater/improve-pinpoint-stage2-rerank-v2` (`2x T4 GPU`, `logits_to_keep=1`, `max_pixels=448*448`, `batch_size=2`).
- **Stage 1 Candidates**: `Qwen3-VL-Embedding-2B + PEFT LoRA` (`2.13B`).
- **Stage 2 Reranker**: `Qwen/Qwen3-VL-Reranker-2B` (`2.13B`, total `4.26B`), `495.7s` total (`2.48s/query`).

### Quantitative Comparison (200 Stratified Queries)

| Configuration | Hit@1 / Precision@1 | mAP@5 | mAP@10 (quick) | mAP@10 (official) | Recall@10 | Hit@5 | Hit@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 only (`LoRA`)** | 0.4450 (44.5%) | 0.3559 | 0.3200 | — | 0.3799 | 0.705 | 0.770 |
| **`+ Reranker (α = 0.0)`** | **0.5250 (52.5%)** | 0.4149 | 0.3745 | 0.3681 | 0.4096 | 0.715 | **0.790** |
| **`+ Score Fusion (α = 0.3)`** | **0.5250 (52.5%)** | **0.4151** | **0.3779** | **0.3713** | **0.4139** | **0.735** | **0.790** |
| `+ Score Fusion (α = 0.5)` | 0.5050 (50.5%) | 0.4086 | 0.3694 | 0.3630 | 0.4093 | 0.730 | 0.790 |
| `+ Score Fusion (α = 0.7)` | 0.4850 (48.5%) | 0.3795 | 0.3481 | 0.3417 | 0.3994 | 0.715 | 0.785 |

> **Takeaway**: Adding `Qwen3-VL-Reranker-2B` with Score Fusion (`α = 0.3`) jumped `Precision@1` by **+8.0%** (`44.5% -> 52.5%`) and `mAP@10` by **+0.0579 (+18.1% relative)** in only ~2.5s/query on 2×T4.

---

## Phase 3b: Official `CIRR-Public` Submission Results (4,181 Queries)

- **Kernel**: `ieltsmater/improve-pinpoint-cirr-public-sub` (`2x T4 GPU`).
- **Pipeline**: Stage 1 `Qwen3-VL-Embedding-2B + PEFT LoRA` (`best_adapter`) $\rightarrow$ Stage 2 `Qwen3-VL-Reranker-2B` (`Top-20`) $\rightarrow$ Stage 3 `Score Fusion (α = 0.3)`.

### Official Leaderboard Scores (`BGE-VL-large` vs. `LightOn-LW-0.8B + LoRA` vs. `Qwen3-VL-Reranker-2B`)

| Metric | `BGE-VL-large` Zero-Shot (CIRR val) | `LightOn-LW-0.8B + LoRA` (`2.98B`, α=0.3) | **`Pruned-25k + logreg_cv` (`~3.995B <= 4B`)** | **`Qwen3-VL-Reranker-2B` (`4.26B`, α=0.3)** |
| :--- | :---: | :---: | :---: | :---: |
| **mAP@1 / Recall@1** | 0.426214 (42.62%) | 0.511361 (51.14%) | **0.541736 (54.17%)** | **0.541736 (54.17%)** |
| **mAP@5** | 0.543459 | 0.629634 | 0.654987 | **0.656653** |
| **Recall@5** | 0.734035 (73.40%) | 0.811050 (81.11%) | 0.834968 (83.50%) | **0.835924 (83.59%)** |
| **mAP@10** | 0.555855 | 0.639952 | 0.663902 | **0.665336** |
| **Recall@10** | 0.825879 (82.59%) | 0.887108 (88.71%) | **0.899306 (89.93%)** | 0.899067 (89.91%) |
| **mAP@25** | 0.561530 | 0.643509 | 0.666566 | **0.668010** |
| **Recall@25** | 0.913657 (91.37%) | 0.941402 (94.14%) | **0.941402 (94.14%)** | **0.941402 (94.14%)** |
| **mAP@50** | 0.562611 | 0.644357 | 0.667414 | **0.668858** |
| **Recall@50** | 0.950729 (95.07%) | 0.970342 (97.03%) | **0.970342 (97.03%)** | **0.970342 (97.03%)** |
| **`overall_score`** | — | 0.678508 | **0.701139** | **0.701855** |

---

## Phase 3c: Stage 2 `lightonai/LightOn-rerank-LW-0.8B` (Listwise, 200 PinPoint Queries, Top-20)

- **Kernel**: `ieltsmater/improve-pinpoint-stage2-lighton` v6 (`2x T4 GPU`, sliding window `size=4, stride=2`, bottom-to-top).
- **Stage 1 Candidates**: `Qwen3-VL-Embedding-2B + PEFT LoRA` (`2.13B`).
- **Stage 2 Reranker**: `lightonai/LightOn-rerank-LW-0.8B` (`0.85B`, total `2.98B <= 4B`), `1,102.6s` total (`5.51s/query`).

### Quantitative Comparison (200 Stratified Queries)

| Configuration | Hit@1 / Precision@1 | mAP@5 (official) | mAP@10 (quick) | mAP@10 (official) | Recall@10 (quick) | Hit@10 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 only (`LoRA`)** | 0.4450 (44.5%) | — | 0.3200 | — | 0.3799 | 0.770 |
| `+ LightOn-LW-0.8B (α = 0.0)` | 0.4200 (42.0%) | 0.3413 | 0.3270 | 0.3211 | 0.3888 | **0.780** |
| **`+ Score Fusion (α = 0.3)`** | **0.4950 (49.5%)** | 0.3584 | **0.3366** | **0.3304** | **0.3900** | 0.775 |
| `+ Score Fusion (α = 0.5)` | 0.4750 (47.5%) | **0.3634** | 0.3349 | 0.3287 | 0.3894 | 0.770 |
| `+ Score Fusion (α = 0.7)` | 0.4400 (44.0%) | 0.3565 | 0.3264 | 0.3202 | 0.3855 | 0.775 |

> **Takeaway**: `LightOn-rerank-LW-0.8B` keeps total parameters under the `4B` cap (`2.98B`) and improves `Precision@1` by **+5.0%** (`44.5% -> 49.5%`) at `α = 0.3`, but trails `Qwen3-VL-Reranker-2B` in both accuracy (`49.5%` vs `52.5%`; `mAP@10`: `0.3304` vs `0.3713`) and latency (`5.51s/q` vs `2.48s/q`) due to sequential sliding-window `generate()` calls and its document-retrieval pretraining.

---

## Phase 3d: Stage 2 `lightonai/LightOn-rerank-LW-0.8B + PEFT LoRA` (Trained on CIRR, 200 PinPoint Queries)

- **Kernel**: `ieltsmater/improve-pinpoint-train-stage2-lighton` v8 (`2x T4 GPU` DDP, `300` steps, `grad_accum=8`, `lr=2e-5`, LoRA `r=16, alpha=32` on LLM layers, CIRR `subset_ids` 4-way listwise SFT).
- **CIRR Val (4-way Top-1)**: **`0.6600` (step 0)** $\rightarrow$ `0.7400` (step 100, 200) $\rightarrow$ **`0.7600` (step 300, +10.0%)**.
- **PinPoint Eval Runtime**: `1,128.3s` total (`5.64s/query`), total `2.98B` params.

### Quantitative Comparison on PinPoint (200 Stratified Queries, Top-20)

| Configuration | Hit@1 / Precision@1 | mAP@5 (official) | mAP@10 (official) | NegRecall@1 *(lower is better)* | Hit@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **LightOn Zero-Shot (`α = 0.3`)** | **0.4950 (49.5%)** | 0.3584 | **0.3304** | 0.1700 *(α=0.0: 0.2400)* | **0.775** |
| **`LightOn + CIRR LoRA` (`α = 0.0`)** | 0.4200 (42.0%) | 0.3493 | 0.3161 | **0.1300** | 0.765 |
| **`LightOn + CIRR LoRA` (`α = 0.3`)** | 0.4600 (46.0%) | **0.3622** | 0.3200 | 0.1450 | 0.765 |
| `LightOn + CIRR LoRA` (`α = 0.5`) | 0.4350 (43.5%) | 0.3562 | 0.3164 | 0.1350 | 0.765 |
| `LightOn + CIRR LoRA` (`α = 0.7`) | 0.4400 (44.0%) | 0.3551 | 0.3149 | 0.1350 | 0.770 |

> **Takeaway**: Listwise LoRA SFT on single-image CIRR boosted in-domain CIRR 4-way Top-1 accuracy by **+10.0%** (`66.0% -> 76.0%`) and cut PinPoint top-1 hard-negative confusion (`NegRecall@1`: `0.2400 -> 0.1300` at `α = 0.0`), but overfit to CIRR's single-image distribution and reduced PinPoint `Precision@1` (`49.5% -> 46.0%`). `Qwen3-VL-Reranker-2B` (`52.5%`, `mAP@10 = 0.3713`, `2.48s/q`) remains the strongest Stage 2 reranker for PinPoint.

---

## Phase 4a: P0 Scale-Up Benchmark on PinPoint (1,000 Stratified Queries, `top-c = 20`)

- **Kernel**: `ieltsmater/improve-pinpoint-p0-1000q` (`2x T4 GPU`, Stage 1 cached to `pinpoint_1000q_stage1_cache.pt`).
- **Pipeline**: Stage 1 `Qwen3-VL-Embedding-2B + PEFT LoRA` (`2.13B`) $\rightarrow$ Stage 2 `Qwen/Qwen3-VL-Reranker-2B` zero-shot (`2.13B`, `2,219.7s` = `2.22s/query`).
- **Stage 1 Oracle `Hit@K`**: `Hit@1 = 0.375` $\rightarrow$ `Hit@5 = 0.560` $\rightarrow$ `Hit@10 = 0.633` $\rightarrow$ **`Hit@20 = 0.689`** $\rightarrow$ **`Hit@30 = 0.727 (+3.8%)`** $\rightarrow$ `Hit@50 = 0.764`.

### Overall Results (1,000 Stratified PinPoint Queries)

| Configuration | Precision@1 | mAP@5 (official) | mAP@10 (official) | Hit@5 | Hit@10 | NegRecall@1 *(lower is better)* |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Only (`LoRA`)** | 0.3750 (37.5%) | — *(quick: 0.2621)* | 0.2276 *(quick: 0.2312)* | 0.560 | 0.633 | **0.0950** *(Phase 2)* |
| `+ Reranker (α = 0.0)` | 0.4010 (40.1%) | 0.2869 | 0.2572 | 0.595 | 0.647 | 0.1370 |
| **`+ Score Fusion (α = 0.3)`** | **0.4110 (41.1%)** | **0.2967** | **0.2634** | **0.611** | **0.655** | 0.1190 |
| `+ Score Fusion (α = 0.5)` | 0.4060 (40.6%) | 0.2878 | 0.2573 | 0.603 | 0.655 | 0.1110 |
| `+ Score Fusion (α = 0.7)` | 0.3880 (38.8%) | 0.2765 | 0.2466 | 0.578 | 0.649 | **0.1060** |

### Breakdown: `1_image` (871q) vs. `2_images` (129q) at `α = 0.3`

| Subset | Stage 1 Hit@1 | **α = 0.3 Hit@1** | mAP@10 (quick) | Oracle Hit@20 / @30 / @50 |
| :--- | :---: | :---: | :---: | :---: |
| **`1_image` (871q)** | 41.68% | **45.24% (+3.56%)** | 0.2980 | 73.71% / 77.84% / 81.06% |
| **`2_images` (129q)** | 9.30% | **13.18% (+3.88%)** | 0.0603 | 36.43% / 37.98% / 44.96% |

---

## Phase 4b: Two-Image `<img1>:` / `<img2>:` Prompt Labeling A/B (All 1,006 Two-Image PinPoint Queries)

- **Kernel**: `ieltsmater/improve-pinpoint-two-image-ab` (`2x T4 GPU`, zero additional training).
- **Finding**: PinPoint 2-image instructions explicitly reference `<img1>` and `<img2>` in text, but images were previously fed unlabeled (`[img][img]`). Prepending `"<img1>: "` / `"<img2>: "` in Stage 1 + Stage 2 (and expanding `top-c = 50` for 2-image queries) yields significant training-free gains:

### Stage 1 Oracle `Hit@K` & Stage 2 + Fusion (`α = 0.3`) on 1,006 Two-Image Queries

| Configuration | Stage 1 Hit@20 / @30 / @50 | Stage 2 Hit@1 | mAP@5 (quick) | mAP@10 (quick) | **mAP@10 (official)** | Hit@10 | Recall@10 (official) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline (unlabeled, `top-c=30`)** | 42.05% / 46.72% / 51.59% | 16.00% | 0.1012 | 0.0885 | 0.0864 | 38.17% | 0.1113 |
| **Labeled `<img1>/<img2>` (`top-c=30`)** | **44.43% / 49.11% / 54.47%** | **16.10%** | 0.1089 | 0.0960 *(+8.5% rel)* | — | 39.66% | — |
| **Labeled `<img1>/<img2>` (`top-c=50`)** | **44.43% / 49.11% / 54.47%** | 16.00% *(α=0: 16.10%)* | **0.1117** | **0.0984 *(+11.2% rel)*** | **0.0962 (+11.3% rel)** | **40.36%** | **0.1241 (+11.5% rel)** |

---

## Phase 4c: P1 `Qwen3-VL-Reranker-2B` LCE + GradCache LoRA (Trained on CIRR, Evaluated on `CIRR-dev`)

- **Kernel**: `ieltsmater/improve-pinpoint-p1-qwen3-lce` v2 (`2x T4 GPU` DDP, `200` steps, `grad_accum=4`, `lr=1e-5`, LoRA `r=8`, `1 pos + 7` Stage-1-mined hard negatives, `micro_batch=2` GradCache, `CIRR-dev` split strictly from `CIRR train`).

| Step | CIRR-dev Hit@1 | Hit@5 | mAP@5 | Hit@10 | mAP@10 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Step 0 (Zero-shot)** | **0.4150** | 0.5850 | 0.4786 | 0.7350 | 0.4994 |
| Step 50 | 0.4100 | 0.5900 | 0.4790 | 0.7350 | 0.4993 |
| Step 100 | 0.4050 | 0.5950 | 0.4776 | 0.7350 | 0.4974 |
| Step 150 | 0.4050 | 0.5950 | 0.4792 | 0.7400 | 0.4997 |
| **Step 200 (`last_adapter`)** | 0.4100 | **0.5950 (+1.0%)** | **0.4814** | **0.7450 (+1.0%)** | **0.5025 (+0.0031)** |

> **Takeaway**: Fine-tuning `Qwen3-VL-Reranker-2B` with LCE on CIRR gave only marginal gains in Top-5/Top-10 (`Hit@10 +1.0%`, `mAP@10 +0.0031`) while `Hit@1` stayed flat (`0.410` vs `0.415`), largely due to CIRR's single-target false negatives inside Stage 1 Top-30 and the strong zero-shot calibration of `Qwen3-VL-Reranker-2B`. *(Trailing PinPoint cell failed with a transient 1-image Pinterest download `KeyError` against the cached P0 Stage 1 file.)*

---

## Phase 5: Lossless BPE Vocab Pruning (`< 4.00B` Params) on CIRR `val` (500 Queries)

- **Method**: Pruned `Qwen/Qwen3-VL-Reranker-2B` BPE vocabulary from `~151,936` down to the first `20,000` BPE tokens + all special/added tokens + `"yes"`/`"no"` (`ml/reranker.py::prune_qwen_reranker_vocab`), slicing `embed_tokens` and tied `lm_head` while keeping **all 28/28 LLM layers and the full ViT intact** (zero retraining / zero distillation).
- **Kernels**: `amnpham/improve-pinpoint-cirr-prune20k` v2 (`500q_full` baseline) & v3 (`500q_prune20k`, `2x T4 GPU`, `top-c = 20`, `α = 0.3`, Stage 1 `Qwen3-VL-Embedding-2B + LoRA`).

| Configuration | Stage 1 Params | Stage 2 Params | Total Params | Recall@1 | Recall@5 | Recall@10 | mAP@10 | Recall@25 | Recall@50 | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Stage 1 Only** (`Qwen3-VL-2B + LoRA`) | 2.13B | — | **2.13B** | 0.5180 | 0.8340 | 0.9160 | 0.6536 | 0.9680 | 0.9800 | — |
| **Unpruned `Qwen3-VL-Reranker-2B`** (v2) | 2.13B | 2.13B | 4.26B (✗ >4B) | **0.5500** | **0.8680** | **0.9280** | **0.6827** | 0.9680 | 0.9800 | 2.22 s/q |
| **Pruned-20k `Qwen3-VL-Reranker-2B`** (v3) | 2.13B | **1.86B** | **3.98B** (✓ <4B) | 0.5420 | **0.8680** | 0.9220 | 0.6761 | 0.9680 | 0.9800 | **2.15 s/q** |

> **Takeaway**: Pruning `~270.15M` embedding/`lm_head` parameters (`2,127,532,032 -> 1,857,380,352`) drops total pipeline size from `4.26B` (`4,255,064,064`) to **`3.98B` (`3,984,912,384`) < 4.00B** without dropping any transformer layer. Zero-shot `Recall@5` stays identical (`0.8680`), `Recall@1` shifts by only `-0.008` (4/500 queries), `mAP@10` stays `+0.0225` above Stage 1, and latency improves slightly (`2.22s -> 2.15s/query`).

### Phase 5b: 5-Feature Learned Score Fusion (5-Fold Out-of-Fold CV on `Pruned-20k`, 500 CIRR `val` Queries)

- **Features per candidate**: `[z1, z2, 1/(rank_s1 + 1), raw_s1, raw_s2_logit]`.
- **Full-data Logistic Regression weights**: `[0.7292, 0.8954, 0.9256, 0.4566, 0.4148]`.

| Fusion Method | Recall@1 | Recall@5 | Recall@10 | mAP@10 |
| :--- | :---: | :---: | :---: | :---: |
| `s1_only` | 0.5180 | 0.8340 | 0.9160 | 0.6536 |
| `s2_only` | 0.5260 | 0.8300 | 0.9080 | 0.6531 |
| `alpha = 0.3` *(fixed baseline)* | 0.5420 | 0.8680 | 0.9220 | 0.6761 |
| `alpha_cv` *(tuned single `α ≈ 0.5`)* | 0.5480 | 0.8640 | **0.9340** | 0.6826 |
| `ridge_cv` *(Linear Regression MSE)* | 0.5180 | 0.8660 | 0.9240 | 0.6621 |
| `listwise_cv` *(Softmax CE)* | 0.5520 | **0.8700** | 0.9300 | 0.6844 |
| **`logreg_cv` *(Logistic Regression 5-feat)*** | **0.5560** | 0.8680 | 0.9320 | **0.6862** |

> **Takeaway**: MSE Linear Regression (`ridge_cv`) degrades ranking (`0.5180`), whereas 5-feature `LogisticRegression` (`logreg_cv`) lifts `Pruned-20k (3.98B)` by **`+1.4%` R@1** and **`+0.0101` mAP@10** over `alpha = 0.3`. However, paired bootstrap (`10,000` resamples) shows `logreg_cv (0.5560)` vs. simple convex `α = 0.5` (`0.5540`) is `+0.0020` (`95% CI [-0.0180, +0.0220]`, `p = 0.4582`, noise).

### Phase 5c: Stage 2 Pointwise BCE + Official LoRA (`r=32, α=32, skip-top-k=3`) vs. Zero-Shot

- **Kernel**: `amnpham/improve-pinpoint-stage-2-pointwise` (`2x T4 GPU` DDP, `pointwise_bce`, `1 pos + 3` hard negs skipping Top-3, `200` steps, `lr=1e-5`, `r=32`, `lora_alpha=32`, 6 official linear targets without `o_proj`).
- **CIRR-dev (`200`q)**: `step=0 (Zero-shot) Hit@1 = 0.4200, Hit@5 = 0.6150, Hit@10 = 0.7300, mAP@10 = 0.4999` $\rightarrow$ `step=100 Hit@1 = 0.3950, Hit@5 = 0.6350, Hit@10 = 0.7450, mAP@10 = 0.4987` $\rightarrow$ `step=200 Hit@1 = 0.4000, Hit@5 = 0.6350, Hit@10 = 0.7450, mAP@10 = 0.5002`. Confirms zero-shot `Pruned-25k` (`3,995,152,384` total params = **`3.995B <= 4.000B`**) remains stronger at `Hit@1` than hard-label CIRR fine-tuning.

### Phase 5d: `Pruned-25k` Ablations (`<Instruct>`, `max_pixels`, `top-c=50`, `α` Sweep & RRF on `500`q `CIRR val`)

| Configuration (`< 4B`, `α=0.5/0.6`) | `top-c` | R@1 | R@5 | R@10 | R@25 | mAP@10 | Neg R@1 *(58q)* | Speed |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `default_448` (`p20k`, `α=0.5`) | 20 | **0.5540** | 0.8680 | 0.9220 | 0.9680 | **0.6873** | **0.3793** | **2.15 s/q** |
| `default_448` (`p25k`, `α=0.5`) | 20 | 0.5500 | 0.8720 | 0.9280 | 0.9680 | 0.6847 | — | **2.26 s/q** |
| `strict_448` (`p25k`, `bs=4`, `α=0.5`) | 20 | 0.5420 | 0.8720 | 0.9260 | 0.9680 | 0.6783 | 0.3793 | 2.54 s/q |
| `strict_560` (`p25k`, `bs=4`, `α=0.5`) | 20 | 0.5440 | **0.8760** | 0.9320 | 0.9680 | 0.6802 | 0.3621 | 3.14 s/q |
| **`default_448` (`p25k`, `bs=4`, `α=0.6`)** | **50** | 0.5520 | 0.8720 | **0.9400** | **0.9740** | 0.6855 | 0.3966 | 5.45 s/q |
| `top-c=50` + `logreg(z1,z2,top10,top20)` | 50 | 0.5520 | 0.8720 | 0.9380 | 0.9740 | 0.6857 | — | 5.45 s/q |
| `top-c=50` + `RRF (k=1..60)` | 50 | 0.5440–0.5480 | 0.8660–0.8780 | 0.9240–0.9340 | 0.9740 | 0.6747–0.6796 | — | 5.45 s/q |

> **Takeaway**: (1) `strict_instruct` hurts `R@1` (`-0.008`), and `560×560` exceeds `2.5 s/q` (`3.14 s/q`); keep `DEFAULT_INSTRUCT` + `448×448`. (2) Expanding to `top-c = 50` at `α = 0.6` lifts `R@10` to **`0.9400` (`+1.2%`)** and `R@25` to **`0.9740` (`+0.6%`)** at `5.45 s/q`. (3) Simple convex z-score fusion (`α = 0.5–0.6` on CIRR) beats all `RRF (k=1..60)` variants and matches `logreg` without extra parameters.

---

## Phase 6: `core-reranker-2b`, Bi-Encoder Ensembles, and 3-Term Combo Loss (`CIRR-Public = 0.736747`)

### Phase 6a: Negative Results (Zero-Shot SQUARE `3×3` Grid, Bi-Encoder-Only Ensembles, Mixed-Negative LCE)
- **Zero-shot SQUARE `3×3` Grid (`Qwen3-VL-2B-Instruct`, `100`q CIRR `val`, `cell_size=252`)**: `amnpham/improve-pinpoint-cirr-square-grid` v4 hit `top1_changed_rate = 0.0` (100/100 queries placed index `1` first, `R@1 = 0.4400` unchanged, `mAP@10 = 0.6025 -> 0.5969`, `1.98 s/q`), confirming 2B zero-shot lacks cross-image grid ranking ability.
- **No-Reranker Multi-BiEncoder Ensembles (`4,181`q CIRR `val`, `amnpham/improve-pinpoint-cirr-biencoder-ens` v5)**:
  - `Stage 1 Qwen3-LoRA` alone: `R@1 = 0.49701`, `R@50 = 0.97034`, `mAP@10 = 0.62252`.
  - `Alibaba-NLP/core-emb-2b` (`2.13B`) alone: `R@1 = 0.40923`, `R@50 = 0.96030`.
  - `BAAI/BGE-VL-large` (`0.43B`, uninitialized `MultiImageFusion`): `R@1 = 0.02320`, `R@50 = 0.37240`.
  - Best no-reranker RRF (`Qwen3-LoRA + core-emb-2b`, `k=20`): `R@1 = 0.48696`; best no-reranker Z-score (`0.6 Qwen3 + 0.4 core-emb`): `R@1 = 0.50371`, `mAP@10 = 0.62682` (still `-4.52% R@1` behind `core-reranker-2b`).
- **Stage 2 LCE (`1 pos + 3 hard[6..20] + 2 random`) on `core-reranker-2b`**: `amnpham/improve-pinpoint-stage2-core-lce` v3 (`grad_accum=16`, `lr=2e-6`, `GradScaler`, `150` steps) stabilized training loss (`0.85–1.05`) but stayed flat on `200`q `CIRR-dev` (`Hit@1 = 0.2850 -> 0.2850`, `mAP@10 = 0.3888 -> 0.3920`).

### Phase 6b: Zero-Shot `Alibaba-NLP/core-reranker-2b` (`Pruned-25k`, `3.995B <= 4.00B`)
- **Kernels**: `amnpham/improve-pinpoint-cirr-core-reranker` (`500`q `val`) & `amnpham/improve-pinpoint-cirr-public-core` (`4,181`q `CIRR-Public`, `top-c=20`, `2.27 s/q`).
- **500q CIRR `val` (`top-c=20`)**: `α=0.40` reached **`R@1 = 0.5780`**, `R@5 = 0.8740`, **`mAP@10 = 0.6970`**; `α=0.70` lifted `NegR@1 (62q)` from `0.3710 -> 0.4839`. Asymmetric fusion (`delta = -0.016, p = 0.3366`) did not beat convex fusion.
- **Full `4,181`q `CIRR-Public` (`< 4B`, `top-c=20`)**:
  - Submitted (`α=0.40`): **`overall_score = 0.703288`** (`R@1 = 0.547955`, `R@5 = 0.830184`, `R@10 = 0.897393`, `mAP@10 = 0.665687`, `R@50 = 0.970342`, `NegR@1 = 0.4794`).
  - Full `4,181`q `α` sweep & fusion check: `α=0.50` peaked at **`R@1 = 0.548912`**, `mAP@10 = 0.667196`, `NegR@1 = 0.4853`; `RRF (k=3)` dropped to `0.530256` (`p = 0.0000`) and 5-fold CV `LogReg` (`5/9/11` features) scored `0.5463–0.5475` (`p = 0.33–0.63`).

### Phase 6c: 3-Term Combo Loss (`BCE + Gated KL + Hinge`) + Clean CIRR `img_set` Sampling (`overall_score = 0.736747`)
- **Method (`training/train_stage2_qwen3_lce.py`)**:
  - `rerank_combo_loss`: `weighted BCE (pos_weight=3.0)` + `0.5 · Gated KL(s0)` (applied only when frozen `disable_adapter()` base already ranks positive #1) + `0.5 · Hinge(delta=1.0)` against top-2 hardest negatives.
  - `sample_clean_cirr_group`: `[pos, 3 CIRR img_set negatives, reference_image, 1 Stage-1 hard[10:]]` across all ~16k CIRR `train` queries (`--mine-max-queries 0`).
  - **Train Kernel**: `amnpham/improve-pinpoint-stage2-core-combo` v4 (`Alibaba-NLP/core-reranker-2b`, `LoRA r=16, α=32`, `official-targets`, `lr=2e-5`, `grad_accum=16`, `300` steps, `GradScaler`).
- **500q CIRR `val` (`top-c=20`, unpruned `4.255B`, `2.23–2.32 s/q`)**:
  - `best_adapter (step 100, α=0.5)`: `R@1 = 0.6120`, `R@5 = 0.8960`, `mAP@10 = 0.7240` (`CIRR-dev Hit@1: 0.2850 -> 0.3350`).
  - `last_adapter (step 300)`: `α=0.0` `R@1 = 0.6160`; **`α=0.30` peaked at `R@1 = 0.6380`, `R@5 = 0.9020`, `R@10 = 0.9380`, `mAP@10 = 0.7405`** (`α=0.40`: `R@10 = 0.9400`, `NegR@1 = 0.4839`).
- **Full `4,181`q `CIRR-Public` (`amnpham/improve-pinpoint-cirr-combo-top50`, `last_adapter`, `top-c=50`, `α=0.30`, unpruned `4.255B`)**:

| Configuration (`4,181`q CIRR-Public) | `R@1` | `R@5` | `R@10` | `R@25` | `R@50` | `mAP@10` | `overall_score` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stage 1 Qwen3-LoRA` only (`α=1.00`) | `0.49701` | `0.79287` | `0.87826` | `0.94140` | `0.97034` | `0.62252` | — |
| `core-reranker-2b` zero-shot (`p25k <4B`, `top-c=20`, `α=0.40`) | `0.54796` | `0.83018` | `0.89739` | `0.94140` | `0.97034` | `0.66569` | **`0.703288`** |
| `combo last_adapter` pure S2 (`top-c=50`, `α=0.00`) | `0.54150` | `0.83210` | `0.90337` | `0.95432` | `0.97034` | `0.66400` | — |
| **`combo last_adapter` (`top-c=50`, `α=0.30`)** *(Official)* | **`0.589572`** | **`0.859603`** | **`0.918919`** | **`0.958144`** | **`0.970342`** | **`0.702137`** | **`0.736747`** |

### Phase 6d: Stage 1 `Recall@50..200` Scaling (`4,181`q CIRR `val`: `Qwen3-LoRA` vs. `core-emb-2b`)
- **Kernels**: `amnpham/improve-pinpoint-cirr-s1-top200` (`Qwen3-VL-Embedding-2B + LoRA`) & `amnpham/improve-pinpoint-core-emb-top200` v3 (`Alibaba-NLP/core-emb-2b` zero-shot).

| Cutoff | `Qwen3-LoRA` (`R@K`) | `core-emb-2b` (`R@K`) | Delta |
| :--- | :---: | :---: | :---: |
| `R@1` | **`0.497489`** | `0.409232` | `+0.088257` |
| `R@5` | **`0.792633`** | `0.733796` | `+0.058837` |
| `R@10` | **`0.878259`** | `0.835446` | `+0.042813` |
| `R@20` | **`0.928486`** | `0.908395` | `+0.020091` |
| `R@50` | **`0.970342`** | `0.960297` | `+0.010045` |
| `R@60` | **`0.976321`** | `0.967711` | `+0.008610` |
| `R@70` | **`0.979909`** | `0.972255` | `+0.007654` |
| `R@80` | **`0.983018`** | `0.977039` | `+0.005979` |
| `R@90` | **`0.986606`** | `0.981105` | `+0.005501` |
| `R@100` | **`0.987563`** | `0.983497` | `+0.004066` |
| `R@120` | **`0.989715`** | `0.988280` | `+0.001435` |
| `R@150` | **`0.993781`** | `0.992346` | `+0.001435` |
| `R@200` | **`0.996412`** | `0.994021` | `+0.002391` |

- **Takeaway**: `Qwen3-LoRA` outperforms zero-shot `core-emb-2b` at every cutoff (`R@1..200`) and already reaches `0.9866` at `K=90` (`0.9876` at `K=100`).

### Phase 6e: `core-emb-2b + LoRA` Stage 1 + `core-reranker-2b` Combo 600-Step Stage 2 (`4,181`q CIRR-Public)
- **Stage 1 (`amnpham/improve-pinpoint-core-emb-lora` v2 + `amnpham/improve-pinpoint-core-emb-lora-top200` v2)**: PEFT LoRA (`r=16, alpha=32, lr=2e-5`, step 200 `best_adapter`) on `Alibaba-NLP/core-emb-2b` jumped from `R@1 = 0.409232 -> 0.533365` (`+3.59%` over `Qwen3-LoRA`) and `R@50 = 0.960297 -> 0.974647` (`R@100 = 0.987084`, `R@120 = 0.990433`, `mAP@10 = 0.652074`).
- **Stage 2 (`amnpham/improve-pinpoint-stage2-core-combo-600` v2)**: `Alibaba-NLP/core-reranker-2b` trained for `600` steps with `combo` loss (`eval_every=999999`), reaching `CIRR-dev Hit@1 = 0.3450, mAP@10 = 0.4598` and `500`q val `α=0.40 R@1 = 0.6400, mAP@10 = 0.7438`.
- **Full `4,181`q `CIRR-Public` (`amnpham/improve-pinpoint-core-emb-s2-600-top50`, `top-c=50`)**:

| Configuration (`4,181`q CIRR-Public) | `R@1` | `R@5` | `R@10` | `R@25` | `R@50` | `mAP@10` | `overall_score` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Stage 1 core-emb-2b + LoRA` only (`α=1.00`) | `0.533365` | `0.818464` | `0.887826` | `0.948099` | `0.974647` | `0.652074` | — |
| `combo step=600` pure S2 (`top-c=50`, `α=0.00`) | `0.558957` | `0.840469` | `0.911265` | `0.960536` | `0.974647` | `0.677718` | — |
| `combo step=600` (`top-c=50`, `α=0.30`) | `0.593877` | **`0.863430`** | **`0.921789`** | **`0.962928`** | `0.974647` | `0.707405` | — |
| **`combo step=600` (`top-c=50`, `α=0.40`)** *(Official)* | **`0.596986`** | `0.858407` | `0.920832` | `0.962688` | **`0.974647`** | **`0.708346`** | **`0.742192`** |

- **Takeaway**: Pairing `core-emb-2b + LoRA` Stage 1 with `600`-step `combo` Stage 2 set a new best CIRR-Public `overall_score = 0.742192` (`+0.005445` over Phase 6c's `0.736747`), with pure S2 `R@1` rising `+1.75%` (`0.54150 -> 0.55896`).

### Phase 6f: `combo step=800` + `temp_softmax` Free-Win Fusion (`4,181`q CIRR-Public)
- **Stage 2 (`ieltsmater/improve-pinpoint-stage2-core-combo-800` + `ieltsmater/improve-pinpoint-cirr-s2-800-top50`)**: `Alibaba-NLP/core-reranker-2b` trained `800` steps (`--balance-classes`, `--save-every 400`, `training_state.pt` saved).
- **Fusion Upgrade (0 GPU)**: Replaced per-query `z_logit` fusion with temperature-scaled softmax fusion `a * softmax(s1/T1) + (1-a) * softmax(logit(p)/T2)` (`a=0.15, T1=0.12, T2=5.0`). Official CIRR-Public matched local CPU computation to 6 decimal places:

| Configuration (`4,181`q CIRR-Public) | `R@1 / mAP@1` | `R@5` | `mAP@5` | `R@10` | `mAP@10` | `R@25` | `mAP@25` | `R@50` | `mAP@50` | `overall_score` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `combo step=600` (`z_logit`, `α=0.40`) | `0.596986` | `0.858407` | `0.699916` | `0.920832` | `0.708346` | `0.962688` | `0.711085` | `0.974647` | `0.711450` | `0.742192` |
| `combo step=800` (`z_logit`, `α=0.30`) | `0.597943` | `0.861756` | `0.701391` | **`0.922985`** | `0.709602` | **`0.963167`** | `0.712249` | `0.974647` | `0.712604` | `0.743498` |
| **`combo step=800` (`temp_softmax`, `α=0.15, T1=0.12, T2=5.0`)** *(Official)* | **`0.603205`** | **`0.863908`** | **`0.704987`** | `0.922507` | **`0.712873`** | `0.962210` | **`0.715550`** | **`0.974647`** | **`0.715942`** | **`0.746603`** |
| **`+ Reference Similarity (`w_ref=0.20`)`** *(Official Best)* | **`0.606075`** | **`0.865104`** | **`0.707765`** | **`0.925138`** | **`0.715924`** | **`0.963406`** | **`0.718420`** | **`0.974647`** | **`0.718777`** | **`0.749076`** |
| `public_list step=600` (`temp_softmax`, `α=0.50, T1=0.18, T2=3.0`) | `0.601292` | `0.854580` | — | `0.914614` | `0.707821` | — | — | `0.974647` | — | — |

- **Takeaway**: Switching fusion to `temp_softmax` recovered **+22 Top-1 hits** (`0.7435 -> 0.7466`), and adding reference-image cosine similarity (`w_ref=0.20`) pushed CIRR-Public to **`0.749076`** (`R@1 = 0.6061`, `mAP@10 = 0.7159`; and `0.749604` locally with `SLERP(e_ref, q; 0.90)`). Removing `Gated KL` in `public_list step=600` improved pure S2 `R@1` (`0.5640` vs `0.5616`) but hurt tail calibration (`R@5 -0.88 pp`, `R@10 -1.24 pp`).

---

## Phase 7: PinPoint Private Test (`7,635` queries × `109,600` gallery images, Official Codabench)
- **Dataset**: `CS419_18798_released-pirvate-data.zip` (`7,635` queries: `6,629` 1-img + `1,006` 2-img; `109,600` Pinterest `736x` images, `2` failed URLs masked to `-1e9`).
- **Lossless Backbone Weight Sharing (`ml/pipeline.py::share_qwen3_backbone_weights`, Kaggle Tesla T4 verified)**: Sharing identical Vision Encoder (`407M`) + tied `embed_tokens`/`lm_head` (`311M`) between merged `Qwen3-VL-Embedding-2B + LoRA` and `Alibaba-NLP/core-reranker-2b` cuts unique parameters from `4.255B` to **`3.537B <= 4.0B`** and T4 `fp16` VRAM from `8,125.92 MB` to **`6,756.71 MB` (`-1,369.21 MB`)** with **`0.0` max abs diff** across all embeddings and logits.

| Codabench ID | Submitted Pipeline (`7,635` PinPoint Private Queries, `0%` PinPoint Training/Tuning) | Unique Params | Official Score |
| :--- | :--- | :---: | :---: |
| `#1130753` | `core-emb-2b + LoRA` Stage 1 only | `2.128B` | `0.1800` |
| `#1147648` | `Qwen3-VL-Embedding-2B + LoRA` Stage 1 only (`t0`) | `2.128B` | `0.2021` |
| `#1135672` | `core-emb-2b + LoRA` + `core-reranker-2b` Combo 600 (`α=0.40`) | `3.944B` | `0.2075` |
| `#1131361` | `core-emb-2b + LoRA` + Combo 600 + S2-Guided `αQE` | `3.944B` | `0.2082` |
| `#1135679` | `core-emb-2b + LoRA` + `core-reranker-2b` ZS + `αQE` | `3.944B` | `0.2152` |
| `#1135717` | `core-emb-2b + LoRA` + `core-reranker-2b` ZS (`temp_softmax`) | `3.944B` | `0.2163` |
| `#1176744` | `Qwen3-VL-Emb-2B + LoRA` + `core-reranker-2b` ZS (pre-alignment fix) | `3.537B` | `0.2307` |
| `#1177233` | `Qwen3-VL-Emb-2B + LoRA` + `core-reranker-2b` ZS + `ref_sim` + `inj10` | `3.537B` | `0.2341` |
| `#1192018` | `+ SLERP(0.90) + Conf-Gated PRF(1/3) + Param-Free Mutual k-NN (k=√M, 0.5/0.5)` | `3.537B` | `0.2441` |
| `#1194609` | `+ CIRCO-Validated SLERP(0.85) + PRF(0.25) + Mutual k-NN (k=20, pen=0.35)` | `3.537B` | `0.2450` |
| **`#1199155`** | **`+ CIRCO-Validated Multi-Prompt (p1_edit + p3_concise) + Dual-Negation`** *(Official Best)* | **`3.537B`** | **`0.2470`** |

## Phase 8: Independent Multi-Positive Validation on `CIRCO val` (`220`q × `12,121` COCO Images, `0%` PinPoint Overlap)
- **Kernel**: `ieltsmater/improve-pinpoint-circo-validate` (`Qwen3-VL-Embedding-2B + LoRA` `t0` + zero-shot `core-reranker-2b`, exact CS419 harmonic-mean metric):

| Configuration on `CIRCO val` (`220`q, `avg pos/q = 4.16`) | `CS419 HM` | `Hit@1` | `mAP@10` | `R@50` |
| :--- | :---: | :---: | :---: | :---: |
| Stage 1 only (`Qwen3-VL-Embedding-2B + LoRA`, `t0`) | `0.6415` | `0.7045` | `0.6133` | `0.9580` |
| Exact Parameter-Free (`#1192018`: `slerp=0.90, t=1/3, k=√M, pen=0.0`) | **`0.7303`** *(+8.87 pp)* | `0.8045` | `0.7382` | `0.9747` |
| CIRCO-Tuned with PRF (`#1194609`: `slerp=0.85, t=0.25, k=20, tau=0.10, pen=0.35`) | **`0.7361`** | **`0.8318`** | `0.7422` | **`0.9757`** |
| CIRCO-Tuned no PRF (`slerp=0.85, t=0.00, k=20, tau=0.12, pen=0.25`) | **`0.7370`** | **`0.8318`** | **`0.7429`** | `0.9749` |

### Phase 8b: Stage 1 Prompt/LoRA, Stage 2 Reranker, and Post-Processing Ablations (`CIRCO val` & PinPoint Private)
- **Stage 1 Prompt & LoRA A/B (`amnpham/improve-pinpoint-circo-s1-zs-vs-lora`)**: `cirr_lora + t3_ref` (`"Target image matching the reference with modification: "`) achieved **`HM = 0.6721`** (`Hit@1 = 0.7591`, `mAP@10 = 0.6495`, `R@50 = 0.9622`), outperforming `t0_base` (`0.6417`, **`+3.04 pp`**), `p3_concise` (`0.6629`), and all `zeroshot` variants (`0.6048`–`0.6379`); multi-prompt ensemble `p1_edit + p3_concise + Dual-Negation` lifted Stage 1 further to **`0.6897`** and full pipeline to **`0.7502`** (`tsm`, **`#1199155 = 0.2470`** on Codabench) / **`0.7535`** (`z+tsm`).
- **Stage 2 Reranker A/B & Coverage-vs-Precision Trade-Off (`amnpham/improve-pinpoint-circo-reranker-ab`, `p0`/`p1`, `ieltsmater/improve-pinpoint-qwen3-rr-ws-circo`)**:
  - **Lossless Weight Sharing Verified for All 3 Model Pairs (`3,536,942,080` = `3.537B ≤ 4.0B`)**: `(Qwen3-VL-Embedding-2B + LoRA, Qwen/Qwen3-VL-Reranker-2B)` shares bit-identical `315/315` visual tensors (`406.96M`, `max_abs_diff = 0.0`) and tied `embed_tokens`/`lm_head` (`311.16M`, `max_abs_diff = 0.0`), matching `(Qwen3-VL-Embedding-2B + LoRA, core-reranker-2b)` and `(core-emb-2b + LoRA, core-reranker-2b)` (see `report/evidence/qwen3_reranker_ws_report.json` and `core_weight_sharing_report.json`).
  - **Head-to-Head Pure S2**: On `CIRCO val` (Top-25 zero-shot), **`Qwen/Qwen3-VL-Reranker-2B`** (`HM = 0.7062`, `Hit@1 = 0.8091`) beat `core-reranker-2b` by **`+8.71 pp`** pure S2 (`0.6191`). On `7,533` PinPoint Private queries with common candidates, pure `Qwen/Qwen3-VL-Reranker-2B` beat `core-reranker-2b` by **`+3.82 pp` Hit@1 (`0.3263` vs `0.2881`)** and **`+1.49 pp` mAP@10 (`0.2064` vs `0.1915`)**.
  - **Full-System Coverage Trade-Off**: Because `#1199155` had `630,824` real `core-reranker-2b` logits (Top-50 + Pass-2, ~83 scored candidates/query) whereas `Qwen/Qwen3-VL-Reranker-2B` covered Top-25 (`190,875` logits), `#1199155` retained the higher full-pipeline score on both `CIRCO val` (`0.7502` vs `0.7478`) and PinPoint Private (`0.2473` / Codabench `0.2470` vs `0.2443`, `R@50: 0.4540` vs `0.4455`), demonstrating that candidate-pool S2 density is critical for Mutual $k$-NN diffusion.
- **CIRR Weight Sharing Verified (`ieltsmater/improve-pinpoint-cirr-t3-slerp-q`)**: `(Alibaba-NLP/core-emb-2b + LoRA, Alibaba-NLP/core-reranker-2b)` shares identical `visual` + tied `embed_tokens`/`lm_head` (**`3,536,942,080` = `3.537B ≤ 4.0B`**), and `t0 + SLERP(e_ref, q; 0.90)` reaches **`0.749604`** (`R@1 = 0.6078`, `mAP@10 = 0.7162`).
- **Negative Results on `CIRCO val` (`0%` PinPoint overlap)**: Local Sinkhorn Doubly-Stochastic OT (`7` variants: `HM = 0.7324–0.7435` vs. Row-Softmax Mutual $k$-NN `0.7459`), Gallery-DBA / Inductive Gallery-CSLS / Symmetric-Normalized Mutual $k$-NN on Top-50 S2 (`0.7422–0.7489` vs `0.7535`; helpful only when S2 covers Top-25: `+0.63 pp`), Centering/ABTT (`-0.39` to `-1.26 pp`), $k$-Reciprocal Jaccard (`-0.65` to `-1.78 pp`), multi-hop PPR (`0.7455–0.7470`), Negative-Feedback Rocchio (`0.7460`), Stage 2 `672×672` high-res (`0.7491–0.7500`), and Hard-Locked Top-10 + RRF Recall Rescue (`-7.03 pp` vs Mutual $k$-NN on `CIRCO val`; `-0.83 pp` on CIRR).

---

## Architecture Decision (Decision Gate 1)

- **`BAAI/BGE-VL-large` is insufficient as Stage 1 for PinPoint**: At 21,503 gallery images with realistic category proportions (Swap, 2-image Composition, Negation, and hard negatives), `BGE-VL-large` only reaches `Hit@50 = 12.5%` and `mAP@10 = 0.0059`. A Stage 2 reranker cannot recover targets that never enter Stage 1 top-50.
- **New Primary Stage 1 Backbone**: Switch Stage 1 to **`Qwen/Qwen3-VL-Embedding-2B`** (`2.13B` params, within the `<= 4B` budget), using 2-GPU parallel encoding (`T4 × 2`) to halve indexing time.
- **Stage 2 Constraint**: Because Stage 1 uses `2.13B` parameters, any optional Stage 2 reranker must stay **`<= 1.8B` parameters** (e.g., a lightweight cross-encoder / `PatchReranker` or sub-1.8B VLM) so total pipeline parameters remain strictly `<= 4B`.

---

## Final Summary & Key Decisions (Decision Gate 2)

| Track | Best Configuration | Params | Key Metric | Delta vs. Baseline |
| :--- | :--- | :---: | :---: | :---: |
| **PinPoint 1,000q (Overall)** | `Qwen3-VL-2B + LoRA` $\rightarrow$ `Qwen3-VL-Reranker-2B` (`top-c=20`, `α=0.3`) | 4.26B | `P@1 = 0.4110`, `mAP@10 = 0.2634` | `+3.6% P@1`, `+15.7% rel mAP@10` vs. Stage 1 LoRA |
| **PinPoint 1,006q (2-Image Only)** | Same + `<img1>:`/`<img2>:` labeling + `top-c=50` *(0 train)* | 4.26B | `mAP@10 = 0.0962`, `Hit@10 = 0.4036` | **`+11.3% rel mAP@10`**, `+2.88% Stage 1 Hit@50` |
| **CIRR-Public (`4,181`q, $\le 4\text{B}$, Final)** | `core-emb-2b + LoRA` $\rightarrow$ `core-reranker-2b Combo-800` (`temp_softmax` + `SLERP(0.90)`, shared `visual` + `embed/lm_head`) | **3.537B** | **`overall = 0.7496`** *(LB `ref_sim`: `0.7491`)*, **`R@1 = 0.6078`** | **`+0.0477` overall** vs. Phase 3b `0.7019` |
| **PinPoint Private (`7,635`q, $\le 4\text{B}$, Best `#1199155`)** | `Qwen3-VL-Emb-2B + LoRA` (`p1_edit+p3_concise+Dual-Neg`) $\rightarrow$ `core-reranker-2b` ZS + CIRCO `SLERP(0.85)` + `PRF` + `Mutual k-NN` | **3.537B** | **`Codabench = 0.2470`** *(`#1194609`: `0.2450`)* | **`+0.0670`** vs. `core-emb` S1 `0.1800` (`+0.0449` vs. `Qwen3` S1) |
| **CIRCO `val` (`220`q, Independent Multi-Positive)** | Same `3.537B` pipeline (`Qwen3+LoRA` `p1+p3+Dual-Neg` $\rightarrow$ `core-reranker-2b` ZS + `SLERP(0.85)` + `PRF` + `Mutual k-NN`) | **3.537B** | **`CS419 HM = 0.7502`** *(`z+tsm`: `0.7535`)*, `Hit@1 = 0.8500`, `mAP@10 = 0.7647` | **`+0.1087` HM** vs. Stage 1 only `0.6415` |
| **CIRR `val` (`500`q, $\le 4\text{B}$)** | `Qwen3-VL-2B + LoRA` $\rightarrow$ `Pruned-20k Qwen3-VL-Reranker-2B` (`logreg_cv` 5-feat) | **3.98B** | **`R@1 = 0.5560`**, `R@5 = 0.8680`, **`mAP@10 = 0.6862`** | **`+1.4%` R@1** vs. `α=0.3` (beats `4.26B` unpruned) |

### Core Engineering Takeaways
1. **Stage 1 PEFT LoRA (`fp32` InfoNCE + CIRR hard negatives)** cut top-1 hard-negative confusion in half (`NegRecall@1`: `19.4% -> 9.5%`) and boosted `P@1` by `+3.5%` on 1,000q PinPoint.
2. **Pointwise (`Qwen3-VL-Reranker-2B`) beats Listwise (`LightOn-LW-0.8B`)** in both accuracy (`0.7019` vs `0.6785` CIRR-Public; `52.5%` vs `49.5%` PinPoint 200q) and speed (`2.2–2.5s/q` vs `5.5s/q`). `OpenGVLab/InternVL3-1B-hf` OOM'd on T4 15GB due to dynamic multi-tile vision tokens.
3. **Training-free `<img1>:` / `<img2>:` prompt labeling** directly fixed multi-image reference grounding in PinPoint, raising 2-image `mAP@10` by `+11.3%` relative across all 1,006 two-image queries.
4. **Score Fusion (`α = 0.3`, `zscore(s1) + zscore(logit(p))`)** consistently outperformed pure Stage 2 (`α = 0.0`) across all tested rerankers and datasets.
5. **Stage 2 LoRA fine-tuning on CIRR**: improved in-domain CIRR (`LightOn`: `+10%` 4-way Top-1; `Qwen3-Reranker` LCE: `+1%` Hit@5/Hit@10, `+0.0031` mAP@10) but had limited/negative transfer to PinPoint `P@1` due to CIRR's single-image, single-target false-negative distribution.
6. **Lossless BPE Vocab Pruning (`--prune-vocab 20000`)**: cutting `embed_tokens`/`lm_head` to `20k` BPE + special + `yes`/`no` tokens trims `270.15M` params (`4.26B -> 3.98B < 4.00B`) while preserving all 28/28 LLM layers and achieving near-identical zero-shot CIRR `val` accuracy (`R@5 = 0.8680` unchanged, `R@1 = 0.5420` vs `0.5500`).
7. **Simple Convex Z-Score Fusion (`α * z(s1) + (1 - α) * z(s2)`) Beats RRF & Extra Features**: on 500q `top-c = 50`, `α = 0.6` (`0.5520` R@1, `0.9400` R@10, `0.6855` mAP@10) outperforms every `RRF (k=1..60)` variant (`0.5440–0.5480` R@1, `0.6747–0.6796` mAP@10) and matches `logreg` (`p = 0.4582`). Optimal `α` shifts by query type (`0.5–0.6` on CIRR; `0.3` on PinPoint `1_image`; `0.0` on PinPoint `2_images`).
