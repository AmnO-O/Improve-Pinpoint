# Improve-Pinpoint (CS419 — Information Retrieval)

Parameter-efficient two-stage **Composed Image Retrieval (CIR)** system built on the Qwen3-VL-2B family with **lossless backbone weight sharing (`3.537B ≤ 4.0B`)**, **Multi-Prompt Query TTA + Dual-Negation**, **SLERP Query Anchoring**, **Confidence-Gated Spherical Second Search**, and **1-Hop Mutual $k$-NN Markov Diffusion**.

- **Authors**: Dang Dinh Trung, Bui Nguyen Duc Trong, Bui Cong Vinh, Pham Huu Nam, Le Quoc Vi (HCMUS)
- **Final Report**: [report/report.pdf](report/report.pdf) ([LaTeX source](report/report.tex))
- **End-to-End Reproducibility Notebook (Kaggle / Colab / Local GPU)**: [reproduce_pipeline.ipynb](reproduce_pipeline.ipynb)
- **Full Benchmark & Ablation Log**: [RESULTS.md](RESULTS.md)

## Final Verified Results (`≤ 4.0B` Unique Parameters, `0%` PinPoint Training/Tuning)

| Benchmark | Final Pipeline | Unique Params | Official Score |
| :--- | :--- | :---: | :---: |
| **PinPoint Private (`7,635`q × `109,600` imgs)** | `Qwen3-VL-Embedding-2B + LoRA` (`p1_edit + p3_concise` + Dual-Negation) → `core-reranker-2b` ZS + CIRCO `SLERP(0.85)` + Spherical PRF + Mutual $k$-NN (`#1199155`) | **`3.537B`** | **`0.2470`** *(Codabench)* |
| **CIRR Public (`4,181`q × `2,297` imgs)** | `core-emb-2b + LoRA` → `core-reranker-2b` Combo-800 + `temp_softmax` (`α=0.15, T1=0.12, T2=5.0`) + `ref_sim(0.20)` / `SLERP(0.90)` | **`3.537B`** | **`0.7491`** *(LB)* / **`0.7496`** *(`SLERP`)* |
| **CIRCO `val` (`220`q × `12,121` COCO, `0%` PinPoint)** | Independent multi-positive validation of the exact `#1199155` PinPoint pipeline | **`3.537B`** | **`0.7502`** *(`tsm`)* / **`0.7535`** *(`z+tsm`)* |

### Lossless Backbone Weight Sharing (`4.255B → 3.537B ≤ 4.0B`, `diff = 0.0`)
After merging Stage 1 text-layer LoRA weights, Stage 1 and Stage 2 share byte-identical Vision Encoder (`315` tensors, `406.96M`) and tied `embed_tokens`/`lm_head` (`311.16M`) parameters (`718.12M` shared → `3,536,942,080` unique parameters, `-1,369.21 MB` Tesla T4 VRAM, `max_abs_diff = 0.0`). Hardware verification logs for all three Qwen3-VL-2B pairs are stored in `report/evidence/`:
- `report/evidence/weight_sharing_report.json` (`Qwen3-VL-Embedding-2B + LoRA` & `core-reranker-2b`)
- `report/evidence/core_weight_sharing_report.json` (`core-emb-2b + LoRA` & `core-reranker-2b`)
- `report/evidence/qwen3_reranker_ws_report.json` (`Qwen3-VL-Embedding-2B + LoRA` & `Qwen3-VL-Reranker-2B`)

---

## Project Structure

```text
Improve-Pinpoint/
├── ml/
│   ├── config.py                        # Model, Reranker, Indexer, and Training configs
│   ├── indexer.py                       # Stage 0: PoolerCache & EmbeddingCache (shard/merge)
│   ├── retriever.py                     # Stage 1: Qwen3VLRetriever (<img1>:/<img2>:), BGERetriever, VectorSearch
│   ├── reranker.py                      # Stage 2: Qwen3VLReranker (logits_to_keep=1, raw yes-no logits)
│   └── pipeline.py                      # Weight sharing, SLERP, Dual-Negation, Spherical PRF, Mutual k-NN, fusion
├── training/
│   ├── datasets/                        # cirr.py, pinpoint.py (eval-only)
│   ├── train_stage1_qwen3.py            # Stage 1 PEFT LoRA training on CIRR (fp32 InfoNCE + GradCache)
│   ├── train_stage2_qwen3_lce.py        # Stage 2 3-term combo LoRA training on CIRR (BCE + Top-2 Hinge + Gated KL)
│   ├── encode_pinpoint_private_s1.py    # 2-GPU Stage 1 gallery/query shard encoder for PinPoint Private
│   ├── encode_pinpoint_multiprompt.py   # 2-GPU Multi-Prompt (p1_edit + p3_concise) & Dual-Negation encoder
│   ├── rerank_pinpoint_private_s2.py    # 2-GPU Stage 2 reranker + Stage 3 SLERP/PRF/Mutual k-NN CLI (#1199155)
│   ├── predict_cirr_public.py           # CIRR Public inference & submission exporter
│   ├── evaluate.py                      # Recall@K, mAP@K, Hit@K, SubsetRecall@K
│   └── requirements-train.txt
├── tests/
│   ├── test_stage0_stage1.py            # Core Stage 0-3 & vocab/cache tests
│   └── test_optimal_patches.py          # Weight sharing, SLERP, Dual-Negation, PRF, Mutual k-NN, GradCache RNG tests
├── report/
│   ├── report.tex / report.pdf          # Final 12-page CS419 project report
│   ├── assets/                          # Figures (progression, Tesla T4 weight sharing, category breakdown)
│   └── evidence/                        # GPU weight-sharing & exact metric verification JSONs
└── RESULTS.md                           # Full chronological benchmark & ablation log
```

---

## Reproducibility Guide

> **Quick Start (Notebook):** Open [reproduce_pipeline.ipynb](reproduce_pipeline.ipynb) on Kaggle (`2× T4`), Colab, or a local GPU to run setup, unit tests, lossless weight-sharing verification, training, and submission export step-by-step.

### 1. Environment Setup & Unit Tests (`39/39` Passing)
```bash
pip install -r training/requirements-train.txt
python -m pytest tests -q
```

### 2. Verify Lossless Backbone Weight Sharing (`3.537B ≤ 4.0B`)
```python
from ml.retriever import Qwen3VLRetriever
from ml.reranker import load_stage2_reranker
from ml.pipeline import share_qwen3_backbone_weights

ret = Qwen3VLRetriever.from_pretrained("Qwen/Qwen3-VL-Embedding-2B", device="cuda:0", lora_adapter="/path/to/lora")
rer = load_stage2_reranker("Alibaba-NLP/core-reranker-2b", device="cuda:0")
stats = share_qwen3_backbone_weights(ret, rer, verify=True)
print(stats)  # after_params = 3,536,942,080 (3.537B <= 4.0B), shared_visual=True, shared_embed=True, shared_lm_head=True
```

### 3. Reproduce PinPoint Private Submission `#1199155 (0.2470)` End-to-End
All Stage 1/3 hyperparameters (`p1_edit + p3_concise`, `neg_weight=0.15`, `slerp_alpha=0.85`, `slerp_prf_t=0.25`, `k=20`, `temp_graph=0.10`, `missing_penalty=0.35`) were selected strictly on independent **CIRCO `val`**. Training requires a CUDA GPU with `≥ 15 GB` VRAM (tested on `2× Tesla T4`) and official CIRR at `--cirr-root` (`cirr/captions/cap.rc2.*.json`, `cirr/image_splits/split.rc2.*.json`, `train/`, `dev/`).

```bash
# Step A (CIRR-only Stage 1 LoRA training, 2x GPU; saves checkpoints/qwen3_s1_lora/{best,last}_adapter):
torchrun --nproc_per_node=2 -m training.train_stage1_qwen3 \
  --model-name Qwen/Qwen3-VL-Embedding-2B --cirr-root /path/to/cirr --output-dir checkpoints/qwen3_s1_lora

# Step B (Encode 109,600 PinPoint gallery images across 2 shards on 2x T4; --encode-queries on shard 0):
python -m training.encode_pinpoint_private_s1 --model-name Qwen/Qwen3-VL-Embedding-2B --data-dir /path/to/pinpoint_csvs \
  --lora-adapter checkpoints/qwen3_s1_lora/best_adapter --shard-idx 0 --num-shards 2 --encode-queries --out-file pp_qwen3_s1_part0.pt
python -m training.encode_pinpoint_private_s1 --model-name Qwen/Qwen3-VL-Embedding-2B --data-dir /path/to/pinpoint_csvs \
  --lora-adapter checkpoints/qwen3_s1_lora/best_adapter --shard-idx 1 --num-shards 2 --out-file pp_qwen3_s1_part1.pt

# Step C (Encode CIRCO-validated multi-prompt p1_edit + p3_concise & Dual-Negation phrases):
python -m training.encode_pinpoint_multiprompt --model-name Qwen/Qwen3-VL-Embedding-2B --data-dir /path/to/pinpoint_csvs \
  --lora-adapter checkpoints/qwen3_s1_lora/best_adapter --out-file pp_qwen3_multiprompt_q.pt

# Step D (Zero-shot Stage 2 core-reranker-2b + SLERP + Spherical Second Search + Mutual k-NN):
# Omit --s2-cache to run live GPU reranking (use --num-shards 2 --shard-idx 0/1 on Kaggle's 12h session limit),
# or pass precomputed Stage 2 shard caches to reproduce #1199155 byte-for-byte on CPU in ~60s:
python -m training.rerank_pinpoint_private_s2 \
  --data-dir /path/to/pinpoint_csvs \
  --s1-part0 pp_qwen3_s1_part0.pt --s1-part1 pp_qwen3_s1_part1.pt \
  --mp-cache pp_qwen3_multiprompt_q.pt \
  --s2-cache pp_s2_part0.pt pp_s2_part1.pt \
  --reranker-model Alibaba-NLP/core-reranker-2b \
  --second-search --slerp-alpha 0.85 --slerp-prf-t 0.25 --neg-weight 0.15 \
  --ref-weight 0.0 --mutual-knn-k 20 --vote-weight 1.0 --temp-graph 0.10 --missing-penalty 0.35 \
  --num-shards 1 --shard-idx 0 --out-file repro_1199155.pt --sub-zip repro_1199155.zip
```
Verified against Codabench `#1199155`: **byte-identical `submission.csv` (`7,635 / 7,635` rows identical)**. Note: `#1199155` merges Pass-1 (`t0` Top-50) and Pass-2 (newly surfaced Second-Search/multi-prompt candidates) Stage 2 caches (`630,824` logits, ~83 scored candidates/query); running Step D live once without `--s2-cache` scores single-pass Top-50 (`~381,750` pairs).

### 4. Reproduce CIRR Public (`0.7491` LB / `0.7496` SLERP)
```bash
# Train Stage 1 (core-emb-2b + LoRA) and Stage 2 (core-reranker-2b, 800-step 3-term combo loss) on CIRR:
torchrun --nproc_per_node=2 -m training.train_stage1_qwen3 \
  --model-name Alibaba-NLP/core-emb-2b --cirr-root /path/to/cirr --output-dir checkpoints/core_emb_lora
# (Optional: pre-mine Stage 1 hard negatives on 2 GPUs with --mine-only before torchrun)
torchrun --nproc_per_node=2 -m training.train_stage2_qwen3_lce \
  --stage1-model Alibaba-NLP/core-emb-2b --stage1-lora checkpoints/core_emb_lora/best_adapter \
  --model-name Alibaba-NLP/core-reranker-2b --cirr-root /path/to/cirr \
  --mine-max-queries 0 --num-negatives 5 --skip-top-k 10 \
  --lora-r 16 --lora-alpha 32 --official-targets --grad-accum 16 --lr 2e-5 \
  --steps 800 --loss-mode combo --clean-cirr-group --balance-classes --out-dir checkpoints/core_s2_combo800

# Run CIRR Public evaluation & submission export (Top-50, temp_softmax alpha=0.15, T1=0.12, T2=5.0):
# Use --slerp-alpha 0.90 for 0.7496 (or omit --slerp-alpha and add --ref-weight 0.20 for 0.7491 LB):
python -m training.predict_cirr_public \
  --public-source /path/to/cirr-public-data.zip --image-root /path/to/cirr \
  --model-name Alibaba-NLP/core-emb-2b --lora-adapter checkpoints/core_emb_lora/best_adapter --rerank \
  --reranker-model Alibaba-NLP/core-reranker-2b --reranker-lora checkpoints/core_s2_combo800/best_adapter \
  --top-c 50 --fusion-mode temp_softmax --alpha 0.15 --t1 0.12 --t2 5.0 --slerp-alpha 0.90 --out-dir outputs/cirr_public
```

### 5. Compile the Final LaTeX Report
```bash
cd report
pdflatex -interaction=nonstopmode report.tex
pdflatex -interaction=nonstopmode report.tex
```
