# Improve-Pinpoint

Composed Image Retrieval (CIR) system built around a modular **Retrieve → Rerank → Score Fusion** pipeline, using **CIRR** for training/validation and **PinPoint** strictly for evaluation.

See [RESULTS.md](RESULTS.md) for full benchmark metrics across Phase 1 and Phase 2.

## Current Status

| Component | Status | Notes |
| :--- | :---: | :--- |
| **Stage 0 (`ml/indexer.py`, `training/encode_parallel.py`)** | Ready | `EmbeddingCache` / `PoolerCache` (`fp16`) + 2-GPU shard & merge |
| **Stage 1 (`ml/retriever.py`, `training/train_stage1_qwen3.py`)** | Ready | `Qwen3-VL-Embedding-2B` (`2.13B`) + PEFT LoRA (`fp32` InfoNCE, `GradCache`) + `VectorSearch`; `BGE-VL-large` (`0.43B`) kept as baseline |
| **Stage 2 (`ml/reranker.py`, `training/rerank_pinpoint.py`)** | Ready | `Qwen3-VL-Reranker-2B` pointwise `sigmoid(yes - no)` reranking (2×GPU) |
| **Stage 3 (`ml/pipeline.py`)** | Ready | `fuse_and_rerank`: z-score fusion `α · z(stage1) + (1 - α) · z(logit(rerank))` |
| **Evaluation (`training/evaluate.py`, `pinpoint-dataset/evaluate.py`)** | Ready | `mAP@K`, `Recall@K` (`K ∈ {1,5,10,25,50}`), `NegRecall@10`, `ling_sens`, `SubsetRecall` |
| **Stage 2 LoRA (`training/train_stage2.py`)** | Planned | Empty placeholder (Stage 2 currently runs zero-shot) |
| **Web App (`backend/`, `frontend/`)** | Planned | Empty skeleton only; web server/UI is not implemented yet |

## Project Structure

```text
Improve-Pinpoint/
├── ml/                                  # Shared core for training & inference
│   ├── config.py                        # ModelConfig, Qwen3ModelConfig, RerankerConfig, IndexerConfig, TrainStage1Config
│   ├── indexer.py                       # Stage 0: PoolerCache & EmbeddingCache (shard/merge)
│   ├── retriever.py                     # Stage 1: Qwen3VLRetriever, BGERetriever, MultiImageFusion, VectorSearch
│   ├── reranker.py                      # Stage 2: Qwen3VLReranker (yes/no logit scoring)
│   └── pipeline.py                      # Stage 0-3 orchestration & fuse_and_rerank
├── training/                            # Training, benchmarking & evaluation
│   ├── datasets/                        # cirr.py, pinpoint.py (eval-only)
│   ├── benchmark_stage1_pinpoint.py     # Phase 1: BGE-VL-large vs Qwen3-VL-Embedding-2B (+LoRA)
│   ├── encode_parallel.py               # 2-GPU torchrun Stage 0 gallery cache builder
│   ├── train_stage1.py                  # BGE-VL projection trainer
│   ├── train_stage1_qwen3.py            # Qwen3-VL PEFT LoRA trainer (fp32 InfoNCE + GradCache + PinPoint dev)
│   ├── train_stage2.py                  # Stage 2 trainer (planned)
│   ├── rerank_pinpoint.py               # Stage 2 + Stage 3 evaluation runner (2×GPU)
│   ├── evaluate.py                      # Recall@K, mAP@K, Hit@K, SubsetRecall@K
│   └── requirements-train.txt
├── notebooks/                           # Kaggle notebooks
│   ├── kaggle_stage0_stage1.ipynb       # BGE-VL Stage 0-1 on CIRR
│   ├── kaggle_phase1_benchmark.ipynb    # PinPoint 1,000q Stage 1 benchmark
│   ├── kaggle_train_qwen3_lora.ipynb    # 2-GPU PEFT LoRA training on CIRR + PinPoint eval
│   └── kaggle_stage2_rerank.ipynb       # 2-GPU Stage 2 Reranker + Score Fusion eval
├── pinpoint-dataset/                    # Official PinPoint benchmark metadata, baselines & evaluate.py
├── tests/
│   └── test_stage0_stage1.py            # Unit tests (8 tests covering Stage 0-3)
├── backend/                             # FastAPI server (planned)
├── frontend/                            # Web UI (planned)
├── checkpoints/                         # Saved weights & caches (gitignored)
└── RESULTS.md                           # Recorded benchmark & ablation results
```

## Pipeline Architecture (Stage 0 → Stage 3)

```mermaid
flowchart LR
    subgraph Stage0["Stage 0 (Offline, 2xGPU)"]
        G["Gallery Images"] --> QG["Qwen3-VL-Embedding-2B (+LoRA)"]
        QG --> Cache["EmbeddingCache [N, D] fp16"]
    end

    subgraph Stage1["Stage 1 (Retrieval)"]
        Q["1-2 Ref Images + Instruction"] --> QQ["Qwen3VLRetriever"]
        QQ --> QE["Query [B, D]"]
        Cache --> VS["VectorSearch (Top-C)"]
        QE --> VS
    end

    subgraph Stage23["Stage 2 & 3 (Rerank + Score Fusion)"]
        VS --> RR["Qwen3VLReranker: sigmoid(yes - no)"]
        RR --> SF["fuse_and_rerank (alpha)"]
        VS --> SF
        SF --> OUT["Top-K = 50"]
    end
```

## Quick Start

### 1. Local Unit Tests
```bash
pip install -r training/requirements-train.txt
python -m pytest -v tests/test_stage0_stage1.py
```

### 2. Kaggle Workflows
- **Stage 1 Benchmark (1,000 stratified PinPoint queries)**: `notebooks/kaggle_phase1_benchmark.ipynb`
- **Stage 1 PEFT LoRA Training on CIRR (2×GPU `torchrun`)**: `notebooks/kaggle_train_qwen3_lora.ipynb`
- **Stage 2 + 3 Rerank Evaluation (2×GPU)**: `notebooks/kaggle_stage2_rerank.ipynb`

### 3. Official PinPoint Evaluation
```bash
python pinpoint-dataset/evaluate.py --results your_results.json --ground_truth pinpoint-dataset/pinpoint_licensed.parquet --output metrics.csv
```
