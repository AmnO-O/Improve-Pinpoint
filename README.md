# Improve-Pinpoint

Composed Image Retrieval (CIR) system built around a modular **Retrieve → Rerank → Score Fusion** pipeline, using **CIRR** for training/validation and **PinPoint** strictly for evaluation.

## Current Status

| Component | Status | Notes |
| :--- | :---: | :--- |
| **Stage 0 (`ml/indexer.py`)** | Ready | Offline gallery cache + 2-GPU sharded encoding (`training/encode_parallel.py`) |
| **Stage 1 (`ml/retriever.py`, `training/benchmark_stage1_pinpoint.py`)** | Active (Updated) | Primary Stage 1 switched to **`Qwen/Qwen3-VL-Embedding-2B`** (`2.13B`) after Phase 1 benchmark (see [RESULTS.md](RESULTS.md)); `BGE-VL-large` (`0.43B`) kept as baseline |
| **Evaluation (`training/evaluate.py`, `pinpoint-dataset/evaluate.py`)** | Ready | `mAP@K`, `Recall@K` (`K={1,5,10,25,50}`), `NegRecall@10`, `ling_sens` |
| **Stage 2 (`ml/reranker.py`, `training/train_stage2.py`)** | Planned | Must be `<= 1.8B` params so total pipeline stays `<= 4B` |
| **Web App (`backend/`, `frontend/`)** | Planned | Empty skeleton only; web server/UI is not runnable yet |

## Project Structure

```text
Improve-Pinpoint/
├── ml/                        # Shared core for training & inference
│   ├── config.py              # ModelConfig, IndexerConfig, TrainStage1Config, PipelineConfig
│   ├── indexer.py             # Stage 0: PoolerCache [N, 1024] & on-the-fly visual_projection
│   ├── retriever.py           # Stage 1: BGERetriever, MultiImageFusion, VectorSearch
│   ├── reranker.py            # Stage 2: (planned) VLM Reranker
│   └── pipeline.py            # End-to-end Stage 0 + Stage 1 retrieval orchestration
├── training/                  # Training & evaluation scripts
│   ├── datasets/              # CIRR & PinPoint (eval-only) dataloaders
│   ├── train_stage1.py        # Stage 1 trainer (InfoNCE + Hard Negatives, Warmup+Cosine, AMP)
│   ├── train_stage2.py        # Stage 2 trainer (planned)
│   ├── evaluate.py            # Recall@K, mAP@K, Hit@K, SubsetRecall@K
│   └── requirements-train.txt
├── pinpoint-dataset/          # Official PinPoint benchmark metadata, baselines & evaluate.py
├── notebooks/                 # Kaggle training notebooks
│   └── kaggle_stage0_stage1.ipynb
├── tests/                     # Unit tests
│   └── test_stage0_stage1.py
├── backend/                   # FastAPI server (planned — not implemented yet)
├── frontend/                  # Web UI (planned — not implemented yet)
└── checkpoints/               # Saved weights & caches (gitignored)
```

## Pipeline Architecture (Stage 0 & Stage 1)

```mermaid
flowchart LR
    subgraph Stage0["Stage 0 (Offline, 1 lần)"]
        G["Gallery N ảnh"] --> ViT["BGE-VL ViT-L/14 (frozen)"]
        ViT --> Cache["PoolerCache [N, 1024] fp16"]
    end

    subgraph Stage1["Stage 1 (Online + Fine-tune projection)"]
        Q["1-2 Ref Images + Instruction"] --> Ret["BGERetriever + MultiImageFusion"]
        Ret --> QE["Query Embedding [B, 768]"]
        Cache --> Proj["visual_projection + L2 Norm: G [N, 768]"]
        QE --> Search["VectorSearch (GPU top-C)"]
        Proj --> Search
        Search --> TopC["Top-C Candidates"]
    end
```

### Stage 0: Offline Pooler Cache (`ml/indexer.py`)
- Encodes gallery images once with `BAAI/BGE-VL-large` (`ViT-L/14`) into pre-projection `pooler_output [N, 1024]` (`float16`).
- Because Stage 1 (`policy="projection"`) only updates `visual_projection` (`1024 -> 768`) and `text_projection`, re-indexing after fine-tuning only projects cached `[N, 1024]` vectors on-the-fly instead of re-running ViT-L/14 over 100k+ images.

### Stage 1: BGE-VL Retriever & Vectorized Search (`ml/retriever.py`, `training/train_stage1.py`)
- **Query Encoding**: Supports 1–2 reference images via `MultiImageFusion` (`mean` or `attention` over valid `image_mask`) composed with text features before L2 normalization, across `composed`, `image`, and `text` modes.
- **Training**: InfoNCE contrastive loss with subset hard negatives, 5% linear warmup + cosine decay, and `fp16` AMP. PinPoint is strictly blocked from training.
- **Search**: `VectorSearch` computes vectorized inner-product similarity (`torch.topk` or `faiss.IndexFlatIP`) with tensor-based reference exclusion and optional subset whitelisting.

## Quick Start

### 1. Local Unit Tests
```bash
pip install -r training/requirements-train.txt
python -m pytest -v tests/test_stage0_stage1.py
```

### 2. Train & Evaluate on Kaggle (Stage 0 & Stage 1)
1. Upload or import `notebooks/kaggle_stage0_stage1.ipynb` on Kaggle.
2. Enable **Internet** and **GPU T4**, and attach the **CIRR** dataset as Input.
3. Run all cells to clone `Improve-Pinpoint`, build the Stage 0 pooler cache, run zero-shot baseline evaluation, fine-tune Stage 1, and compare before/after metrics.

### 3. Official PinPoint Evaluation
After generating predictions in PinPoint JSON format (`save_pinpoint_json` in `ml/pipeline.py`):
```bash
python pinpoint-dataset/evaluate.py --results your_results.json --output metrics.csv
```
