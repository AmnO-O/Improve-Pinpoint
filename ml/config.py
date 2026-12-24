"""Configuration dataclasses for Stage 0 (pooler cache) and Stage 1 (retriever)."""
from dataclasses import dataclass, field


DEFAULT_MODEL_NAME = "BAAI/BGE-VL-large"
DEFAULT_MODEL_REVISION = "7cd5a17978ca37a05a37f35b541e41e6cc50f9c3"
DEFAULT_QWEN3_MODEL_NAME = "Qwen/Qwen3-VL-Embedding-2B"
DEFAULT_QWEN3_RERANKER_NAME = "Qwen/Qwen3-VL-Reranker-2B"


@dataclass
class Qwen3ModelConfig:
    name: str = DEFAULT_QWEN3_MODEL_NAME
    embed_dim: int = 2048  # MRL supports 64..2048
    query_instruction: str = "Find the target image matching this modification: "
    gallery_instruction: str = "Represent this image for retrieval."
    use_system_prompt: bool = False
    add_generation_prompt: bool = False
    dtype: str = "float16"
    max_pixels: int | None = None


@dataclass
class RerankerConfig:
    name: str = DEFAULT_QWEN3_RERANKER_NAME
    system_prompt: str = (
        "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
        "Note that the answer can only be 'yes' or 'no'."
    )
    instruct: str = "Given reference image(s) and a modification instruction, judge if the candidate image is the target."
    top_c: int = 20
    top_c_two_image: int | None = None
    batch_size: int = 2
    fusion_alpha: float = 0.5
    dtype: str = "float16"
    lora_path: str | None = None
    label_multi_images: bool = False
    prune_vocab: int | None = None
    max_pixels: int = 448 * 448


@dataclass
class ModelConfig:
    name: str = DEFAULT_MODEL_NAME
    revision: str = DEFAULT_MODEL_REVISION
    fusion: str = "mean"  # "mean" or "attention"
    max_images: int = 2
    projection_dim: int = 768
    vision_hidden_dim: int = 1024
    logit_scale_init: float = 2.6592  # 1 / exp(2.6592) ~= 0.07


@dataclass
class IndexerConfig:
    cache_dir: str = "checkpoints/pooler_cache"
    batch_size: int = 32
    dtype: str = "float16"  # "float16" or "float32"
    use_faiss: bool = False


@dataclass
class TrainStage1Config:
    seed: int = 42
    device: str = "cuda"
    policy: str = "projection"  # "projection", "fusion", or "all"
    steps: int = 1500
    batch_size: int = 16
    hard_negatives: int = 4
    lr: float = 1e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.05
    temperature: float = 0.07
    learnable_temperature: bool = False
    grad_clip: float = 1.0
    amp: bool = True
    save_every: int = 250
    output: str = "checkpoints/retriever_stage1.pt"


@dataclass
class PipelineConfig:
    model: ModelConfig = field(default_factory=ModelConfig)
    indexer: IndexerConfig = field(default_factory=IndexerConfig)
    top_c: int = 50
    top_k: int = 50
    batch_size: int = 32
    mode: str = "composed"  # "composed", "image", or "text"
