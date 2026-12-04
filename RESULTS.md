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

> **Note on Official PinPoint CSV**: Both `pp_bge_zs.json` and `pp_qwen3_zs.json` were generated, while the trailing `pinpoint-dataset/evaluate.py` call failed due to a missing `--ground_truth` flag (fixed in commit `4cfec0f`). `NegRecall@10` and `ling_sens` will be recorded on the next run.

---

## Architecture Decision (Decision Gate 1)

- **`BAAI/BGE-VL-large` is insufficient as Stage 1 for PinPoint**: At 21,503 gallery images with realistic category proportions (Swap, 2-image Composition, Negation, and hard negatives), `BGE-VL-large` only reaches `Hit@50 = 12.5%` and `mAP@10 = 0.0059`. A Stage 2 reranker cannot recover targets that never enter Stage 1 top-50.
- **New Primary Stage 1 Backbone**: Switch Stage 1 to **`Qwen/Qwen3-VL-Embedding-2B`** (`2.13B` params, within the `<= 4B` budget), using 2-GPU parallel encoding (`T4 × 2`) to halve indexing time.
- **Stage 2 Constraint**: Because Stage 1 uses `2.13B` parameters, any optional Stage 2 reranker must stay **`<= 1.8B` parameters** (e.g., a lightweight cross-encoder / `PatchReranker` or sub-1.8B VLM) so total pipeline parameters remain strictly `<= 4B`.
