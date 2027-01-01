"""Stage 1: BGE-VL-large query encoder, MultiImageFusion, and vectorized GPU search."""
import re
import torch
from torch import nn
from torch.nn import functional as F
from PIL import Image


class MultiImageFusion(nn.Module):
    """Fuse RAW projected image features [B, M, D] before text composition & L2 norm."""

    def __init__(self, dim, mode="mean", max_images=2):
        super().__init__()
        if mode not in {"mean", "attention"}:
            raise ValueError("fusion must be 'mean' or 'attention'")
        self.mode = mode
        self.max_images = max_images
        if mode == "attention":
            self.indicators = nn.Parameter(torch.zeros(max_images, dim))
            self.query = nn.Linear(dim, dim, bias=False)
            self.key = nn.Linear(dim, dim, bias=False)

    def forward(self, images, text, mask):
        if images.ndim != 3 or mask.shape != images.shape[:2] or mask.dtype != torch.bool:
            raise ValueError("Expected images [B, M, D] and bool mask [B, M]")
        if images.shape[1] > self.max_images or not mask.any(dim=1).all():
            raise ValueError("Each query needs 1..max_images valid reference images")
        images = images.masked_fill(~mask[..., None], 0)
        if self.mode == "mean":
            return images.sum(1) / mask.sum(1, keepdim=True)
        keys = self.key(images + self.indicators[:images.shape[1]])
        scores = (keys * self.query(text)[:, None]).sum(-1) / (images.shape[-1] ** 0.5)
        weights = scores.masked_fill(~mask, -torch.inf).softmax(-1)
        return (images * weights[..., None]).sum(1)


class BGERetriever(nn.Module):
    """BGE-VL-large adapter supporting 1-2 reference images and composed/image/text modes."""

    def __init__(self, backbone, processor, fusion="mean", max_images=2):
        super().__init__()
        self.backbone = backbone
        self.processor = processor
        self.fusion = MultiImageFusion(backbone.config.projection_dim, fusion, max_images=max_images)

    @classmethod
    def from_pretrained(cls, model_name, revision, device="cpu", fusion="mean", max_images=2):
        if not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
            raise ValueError("Set an immutable 40-character Hugging Face model revision")
        from transformers import AutoModel, CLIPProcessor
        model = AutoModel.from_pretrained(model_name, revision=revision, trust_remote_code=True)
        # Re-seed non-persistent position_ids left uninitialized by meta-device loading.
        for embeddings in (model.vision_model.embeddings, model.text_model.embeddings):
            if hasattr(embeddings, "position_ids"):
                embeddings.position_ids.copy_(
                    torch.arange(embeddings.position_ids.shape[-1]).expand_as(embeddings.position_ids)
                )
        processor = CLIPProcessor.from_pretrained(model_name, revision=revision)
        return cls(model, processor, fusion=fusion, max_images=max_images).to(device)

    @property
    def device(self):
        return next(self.parameters()).device

    def pixels(self, paths):
        images = []
        for path in paths:
            try:
                with Image.open(path) as image:
                    images.append(image.convert("RGB"))
            except Exception as exc:
                raise ValueError(f"Cannot read image: {path}") from exc
        return self.processor(images=images, return_tensors="pt")["pixel_values"].to(self.device)

    def tokens(self, instructions):
        encoded = self.processor(text=list(instructions), padding=True, return_tensors="pt")
        limit = self.backbone.config.text_config.max_position_embeddings
        if encoded["input_ids"].shape[1] > limit:
            raise ValueError(f"Instruction exceeds token limit {limit}")
        return {k: v.to(self.device) for k, v in encoded.items()}

    def encode_pooler(self, images):
        """Return pre-projection pooler_output [N, D_v] for Stage 0 gallery caching."""
        return self.backbone.vision_model(pixel_values=images, return_dict=True).pooler_output

    def encode_gallery(self, images):
        """Encode target/gallery images into normalized [N, D] embeddings."""
        return F.normalize(self.backbone.get_image_features(pixel_values=images), dim=-1)

    def encode_query(self, reference_images, instruction, image_mask=None, mode="composed"):
        if mode not in {"composed", "image", "text"}:
            raise ValueError("mode must be 'composed', 'image', or 'text'")
        text = None if mode == "image" else self.backbone.get_text_features(**instruction)
        if mode == "text":
            return F.normalize(text, dim=-1)
        if reference_images.ndim == 4:
            reference_images = reference_images[:, None]
        b, m = reference_images.shape[:2]
        if image_mask is None:
            image_mask = torch.ones(b, m, dtype=torch.bool, device=self.device)
        if image_mask.shape != (b, m) or image_mask.dtype != torch.bool or not image_mask.any(1).all():
            raise ValueError("Invalid image_mask")
        # Only run ViT on valid (non-padded) images.
        raw = self.backbone.get_image_features(pixel_values=reference_images[image_mask])
        features = raw.new_zeros(b, m, raw.shape[-1])
        features[image_mask] = raw
        fused = self.fusion(features, text if text is not None else features.mean(1), image_mask)
        return F.normalize(fused if text is None else fused + text, dim=-1)

    def query_from_records(self, records, gallery, mode="composed"):
        if mode not in {"composed", "image", "text"}:
            raise ValueError("mode must be 'composed', 'image', or 'text'")
        lengths = [len(q.reference_ids) for q in records]
        if not lengths or min(lengths) < 1 or max(lengths) > self.fusion.max_images:
            raise ValueError(f"Expected 1..{self.fusion.max_images} references per query")
        tokens = None if mode == "image" else self.tokens([q.instruction for q in records])
        if mode == "text":
            return self.encode_query(None, tokens, mode=mode)
        pixels = self.pixels([gallery[i] for q in records for i in q.reference_ids])
        padded = pixels.new_zeros(len(records), max(lengths), *pixels.shape[1:])
        mask = torch.zeros(len(records), max(lengths), dtype=torch.bool, device=self.device)
        offset = 0
        for row, n in enumerate(lengths):
            padded[row, :n] = pixels[offset:offset + n]
            mask[row, :n] = True
            offset += n
        return self.encode_query(padded, tokens, mask, mode)

    def configure_training(self, policy="projection"):
        if policy not in {"projection", "fusion", "all"}:
            raise ValueError("policy must be 'projection', 'fusion', or 'all'")
        for parameter in self.parameters():
            parameter.requires_grad_(policy == "all")
        if policy == "projection":
            for module in (self.backbone.visual_projection, self.backbone.text_projection):
                module.requires_grad_(True)
        if policy in {"projection", "fusion"}:
            self.fusion.requires_grad_(True)
        if not any(p.requires_grad for p in self.parameters()):
            raise ValueError("No trainable parameters for selected policy")


def last_token_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    """Pool the last non-padding token representation for left- or right-padded batches."""
    left_padded = attention_mask[:, -1].sum() == attention_mask.shape[0]
    if left_padded:
        return last_hidden_state[:, -1]
    seq_lens = attention_mask.sum(dim=1) - 1
    batch_idx = torch.arange(last_hidden_state.shape[0], device=last_hidden_state.device)
    return last_hidden_state[batch_idx, seq_lens]


class Qwen3VLRetriever(nn.Module):
    """Qwen3-VL-Embedding-2B retriever using official system+user chat template & MRL support."""

    def __init__(
        self,
        model,
        processor,
        embed_dim: int = 2048,
        query_instruction: str = "Find the target image matching this modification: ",
        gallery_instruction: str = "Represent this image for retrieval.",
        use_system_prompt: bool = False,
        add_generation_prompt: bool = False,
        label_multi_images: bool = False,
    ):
        super().__init__()
        self.model = model
        self.processor = processor
        self.embed_dim = embed_dim
        self.query_instruction = query_instruction
        self.gallery_instruction = gallery_instruction
        self.use_system_prompt = use_system_prompt
        self.add_generation_prompt = add_generation_prompt
        self.label_multi_images = label_multi_images

    @classmethod
    def from_pretrained(
        cls,
        model_name: str = "Qwen/Qwen3-VL-Embedding-2B",
        device: str = "cuda",
        embed_dim: int = 2048,
        query_instruction: str = "Find the target image matching this modification: ",
        gallery_instruction: str = "Represent this image for retrieval.",
        use_system_prompt: bool = False,
        add_generation_prompt: bool = False,
        lora_adapter: str | None = None,
        label_multi_images: bool = False,
        max_pixels: int | None = None,
    ):
        from transformers import AutoModel, AutoProcessor

        target_device = torch.device(device)
        dtype = torch.float16 if target_device.type == "cuda" else torch.float32
        if max_pixels is not None and max_pixels > 0:
            try:
                processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True, max_pixels=max_pixels)
            except TypeError:
                processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
            img_proc = getattr(processor, "image_processor", None)
            if img_proc is not None:
                if hasattr(img_proc, "max_pixels"):
                    img_proc.max_pixels = max_pixels
                if isinstance(getattr(img_proc, "size", None), dict) and "longest_edge" in img_proc.size:
                    img_proc.size["longest_edge"] = max_pixels
        else:
            processor = AutoProcessor.from_pretrained(model_name, trust_remote_code=True)
        if hasattr(processor, "tokenizer"):
            processor.tokenizer.padding_side = "left"
        model = AutoModel.from_pretrained(model_name, torch_dtype=dtype, trust_remote_code=True).to(target_device)
        if lora_adapter:
            from ml.pipeline import guard_peft_torchao
            from peft import PeftModel
            guard_peft_torchao()
            model = PeftModel.from_pretrained(model, str(lora_adapter)).merge_and_unload().to(target_device)
        return cls(
            model, processor, embed_dim=embed_dim,
            query_instruction=query_instruction, gallery_instruction=gallery_instruction,
            use_system_prompt=use_system_prompt, add_generation_prompt=add_generation_prompt,
            label_multi_images=label_multi_images,
        )

    @property
    def device(self):
        return next(self.model.parameters()).device

    def _encode_conversations(self, conversations, pil_images):
        texts = [
            self.processor.apply_chat_template(conv, tokenize=False, add_generation_prompt=self.add_generation_prompt)
            for conv in conversations
        ]
        flat_images = [img for imgs in pil_images for img in imgs]
        raw_inputs = self.processor(
            text=texts,
            images=flat_images if flat_images else None,
            padding=True,
            return_tensors="pt",
        )
        inputs = {k: v.to(self.device) if hasattr(v, "to") else v for k, v in raw_inputs.items()}
        with torch.inference_mode():
            outputs = self.model(**inputs, return_dict=True)
            hidden = getattr(outputs, "last_hidden_state", None)
            if hidden is None:
                hidden = outputs.hidden_states[-1]
            emb = last_token_pool(hidden, inputs["attention_mask"]).float()
            if self.embed_dim and self.embed_dim < emb.shape[-1]:
                emb = emb[:, :self.embed_dim]
            return F.normalize(emb, dim=-1)

    def encode_gallery_paths(self, paths, batch_size: int = 8):
        self.eval()
        chunks = []
        for start in range(0, len(paths), batch_size):
            batch_paths = paths[start:start + batch_size]
            convs, imgs = [], []
            for p in batch_paths:
                with Image.open(p) as im:
                    imgs.append([im.convert("RGB")])
                if self.use_system_prompt:
                    convs.append([
                        {"role": "system", "content": [{"type": "text", "text": self.gallery_instruction}]},
                        {"role": "user", "content": [{"type": "image"}]},
                    ])
                else:
                    convs.append([
                        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": self.gallery_instruction}]},
                    ])
            chunks.append(self._encode_conversations(convs, imgs).cpu())
        return torch.cat(chunks, dim=0)

    def encode_queries(self, records, gallery, batch_size: int = 8, mode: str = "composed"):
        if mode not in {"composed", "image", "text"}:
            raise ValueError("mode must be 'composed', 'image', or 'text'")
        self.eval()
        chunks = []
        for start in range(0, len(records), batch_size):
            batch = records[start:start + batch_size]
            convs, imgs = [], []
            for q in batch:
                q_imgs, content = [], []
                if mode != "text":
                    for idx, ref_id in enumerate(q.reference_ids, 1):
                        if self.label_multi_images and len(q.reference_ids) > 1:
                            content.append({"type": "text", "text": f"<img{idx}>: "})
                        with Image.open(gallery[ref_id]) as im:
                            q_imgs.append(im.convert("RGB"))
                        content.append({"type": "image"})
                if mode != "image":
                    txt = q.instruction if self.use_system_prompt else f"{self.query_instruction}{q.instruction}"
                    content.append({"type": "text", "text": txt})
                imgs.append(q_imgs)
                if self.use_system_prompt:
                    convs.append([
                        {"role": "system", "content": [{"type": "text", "text": self.query_instruction}]},
                        {"role": "user", "content": content},
                    ])
                else:
                    convs.append([{"role": "user", "content": content}])
            chunks.append(self._encode_conversations(convs, imgs).cpu())
        return torch.cat(chunks, dim=0)


class VectorSearch:
    """Vectorized GPU/CPU inner-product top-C search with tensor-based masking."""

    def __init__(self, ids, embeddings, use_faiss=False):
        if len(ids) != len(set(ids)) or len(ids) != len(embeddings) or not len(ids):
            raise ValueError("Gallery IDs must be nonempty, unique, and match embeddings")
        if embeddings.ndim != 2 or not torch.isfinite(embeddings).all():
            raise ValueError("Expected finite gallery embeddings [N, D]")
        order = sorted(range(len(ids)), key=lambda i: ids[i])
        self.ids = [ids[i] for i in order]
        self.id_to_col = {image_id: col for col, image_id in enumerate(self.ids)}
        self.embeddings = embeddings[order].detach()
        self.use_faiss = use_faiss
        self.index = None
        if use_faiss:
            import faiss
            self.index = faiss.IndexFlatIP(self.embeddings.shape[1])
            self.index.add(self.embeddings.float().cpu().numpy())

    def search(self, queries, k=50, exclude_ids=None, allowed_ids=None):
        if k < 1 or queries.ndim != 2 or queries.shape[1] != self.embeddings.shape[1]:
            raise ValueError("Invalid k or query dimensions")
        if not torch.isfinite(queries).all():
            raise ValueError("Nonfinite query embeddings")
        b = queries.shape[0]
        exclude_ids = [set() for _ in range(b)] if exclude_ids is None else exclude_ids
        allowed_ids = [None for _ in range(b)] if allowed_ids is None else allowed_ids
        if len(exclude_ids) != b or len(allowed_ids) != b:
            raise ValueError("Filter length must match batch size")

        if self.use_faiss and all(w is None for w in allowed_ids):
            extra = max((len(e) for e in exclude_ids), default=0)
            fetch_k = min(len(self.ids), k + extra)
            raw_scores, raw_cols = self.index.search(queries.detach().float().cpu().numpy(), fetch_k)
            results, result_scores = [], []
            for row in range(b):
                blocked = exclude_ids[row]
                picked_ids, picked_scores = [], []
                for score, col in zip(raw_scores[row].tolist(), raw_cols[row].tolist()):
                    if col < 0:
                        continue
                    item_id = self.ids[col]
                    if item_id not in blocked:
                        picked_ids.append(item_id)
                        picked_scores.append(float(score))
                        if len(picked_ids) == k:
                            break
                results.append(picked_ids)
                result_scores.append(picked_scores)
            return results, result_scores

        q = queries.detach().to(device=self.embeddings.device, dtype=self.embeddings.dtype)
        scores = (q @ self.embeddings.T).float()  # [B, N]

        for row, whitelist in enumerate(allowed_ids):
            if whitelist is not None:
                keep = torch.zeros(len(self.ids), dtype=torch.bool, device=scores.device)
                cols = [self.id_to_col[i] for i in whitelist if i in self.id_to_col]
                if cols:
                    keep[cols] = True
                scores[row].masked_fill_(~keep, -torch.inf)

        for row, blocked in enumerate(exclude_ids):
            if blocked:
                cols = [self.id_to_col[i] for i in blocked if i in self.id_to_col]
                if cols:
                    scores[row, cols] = -torch.inf

        top_k = min(k, len(self.ids))
        top_scores, top_cols = torch.topk(scores, top_k, dim=-1, largest=True, sorted=True)
        results, result_scores = [], []
        for row in range(b):
            row_ids, row_scores = [], []
            for score, col in zip(top_scores[row].tolist(), top_cols[row].tolist()):
                if score == float("-inf"):
                    continue
                row_ids.append(self.ids[col])
                row_scores.append(float(score))
            results.append(row_ids)
            result_scores.append(row_scores)
        return results, result_scores
