# Photo-Asset-Finder

Composed Image Retrieval (CIR) system built around a modular **Retrieve → Rerank → Score Fusion** pipeline.

## Project Structure

```text
Photo-Asset-Finder/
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
├── notebooks/                 # Kaggle training notebooks
│   └── kaggle_stage0_stage1.ipynb
├── tests/                     # Unit tests
│   └── test_stage0_stage1.py
├── backend/                   # FastAPI server (planned)
├── frontend/                  # Web UI (planned)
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

### Local Unit Tests
```bash
pip install -r training/requirements-train.txt
python -m pytest -v tests/test_stage0_stage1.py
```

### Train & Evaluate on Kaggle
1. Upload or import `notebooks/kaggle_stage0_stage1.ipynb` on Kaggle.
2. Enable **Internet** and **GPU T4**, and attach the **CIRR** dataset as Input.
3. Run all cells to clone this repo, build the Stage 0 pooler cache, run zero-shot baseline evaluation, fine-tune Stage 1, and compare before/after metrics.
